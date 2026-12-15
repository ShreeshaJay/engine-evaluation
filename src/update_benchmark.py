"""Synthetic partial/full/delete workloads with restoration and visibility bounds.

Run on the serving VM, separately from serving load. Updates never call an
embedding model. All original official products are restored between cases.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from facet_fields import synthetic_attributes
from serve import create_index
from freshness_bounds import write_bounds
from setup_retry import setup_retry


def sample(root,n=10000):
    paths=sorted((root/'inputs').glob('corpus-*.parquet'))
    frame=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)
    chosen=np.sort(np.random.default_rng(20261126).choice(len(frame),n,replace=False))
    selected=frame.iloc[chosen].astype(object).where(pd.notna(frame.iloc[chosen]),None).to_dict('records')
    vectors=np.empty((n,768),dtype=np.float32)
    base=0
    for path in paths:
        matrix=np.load(root/'embeddings'/path.with_suffix('.npy').name,mmap_mode='r')
        positions=np.flatnonzero((chosen>=base)&(chosen<base+len(matrix)))
        vectors[positions]=matrix[chosen[positions]-base]
        base+=len(matrix)
    return selected,vectors


def changed(row,revision):
    return {'id':row['id'],**synthetic_attributes(row['id'],revision),'color':f'__eng_synthetic_color_{revision}_{row["id"]}__','color_practical':'other:'}


def visibility(index,row,vector,deleted=False,deadline=60):
    start=time.perf_counter()
    lower=0.
    while time.perf_counter()-start<deadline:
        sent=time.perf_counter()-start
        f={'synthetic_value':{'gte':row['synthetic_value'],'lte':row['synthetic_value']},'synthetic_in_stock':row['synthetic_in_stock']}
        if row.get('color') is not None:
            f['color']=[row['color']]
        else:
            f['color_practical']=[row['color_practical']]
        hits=index.vector(vector,100,f)
        visible=any(d==row['id'] for d,s in hits)
        now=time.perf_counter()-start
        if visible!=deleted:
            return {'visibility_lower_ms':1000*lower,'visibility_upper_ms':1000*now,'censored':False}
        lower=sent
        time.sleep(.1)
    return {'visibility_lower_ms':1000*lower,'visibility_upper_ms':None,'censored':True}


def main(args):
    root=args.root
    original,vectors=sample(root)
    index=create_index(args.engine,args.endpoint,args.ef_search)
    folder=root/'results'
    marker=folder/(args.engine+'-update-in-progress.json')
    if marker.exists():
        raise RuntimeError('Interrupted mutation run needs explicit restoration before restart')
    if args.freshness_only:
        previous=folder/(args.engine+'-freshness.csv')
        assert previous.exists() and (folder/(args.engine+'-updates.json')).exists()
        assert 'arrival_seed' not in pd.read_csv(previous,nrows=1).columns, 'Do not silently replace an already jittered run'
        archive=folder/'archive'/(args.engine+'-visibility-before-arrival-jitter')
        archive.mkdir(parents=True,exist_ok=False)
        for suffix in ['-freshness.csv','-updates.json','-updates-restored.json']:
            source=folder/(args.engine+suffix)
            if source.exists(): (archive/source.name).write_bytes(source.read_bytes())
        (archive/'qualification.json').write_text(json.dumps({'status':'retained serial-immediate diagnostic; superseded for representative freshness reporting','reason':'Writes immediately after preceding visibility can phase-lock to a periodic refresh','replacement_arrival_seed':20261128}))
    marker.write_text(json.dumps({'documents':len(original),'seed':20261126,'synthetic':True}))
    rows=[]
    bulk=[]
    probes=np.random.default_rng(20261127).choice(len(original),100,replace=False)
    arrival_rng=np.random.default_rng(20261128)
    def setup(call):
        return setup_retry(call,folder/(args.engine+'-mutation-setup-retries.jsonl')) if args.engine=='pinecone' else call()
    def restore(indices=None):
        indices=np.arange(len(original)) if indices is None else np.asarray(indices)
        for start in range(0,len(indices),256):
            batch=indices[start:start+256]
            setup(lambda: index.upsert([original[i] for i in batch],vectors[batch]))
        check=visibility(index,original[indices[-1]],vectors[indices[-1]])
        if check['censored']:
            raise RuntimeError('Restoration visibility check timed out')
    try:
        for op_index,operation in enumerate(['patch','upsert','delete']):
            revision=100+op_index
            patches=[changed(r,revision) for r in original]
            full=[{**r,**p} for r,p in zip(original,patches)]
            if operation=='delete' and not args.freshness_only:
                for start in range(0,len(full),256):
                    setup(lambda: index.upsert(full[start:start+256],vectors[start:start+256]))
                assert not visibility(index,full[-1],vectors[-1])['censored']
            if not args.freshness_only:
                start=time.perf_counter()
                acknowledged=0
                failures=[]
                last_acknowledged=False
                for offset in range(0,len(original),256):
                    try:
                        if operation=='patch':
                            index.patch(patches[offset:offset+256])
                        elif operation=='upsert':
                            index.upsert(full[offset:offset+256],vectors[offset:offset+256])
                        else:
                            index.delete([r['id'] for r in original[offset:offset+256]])
                        acknowledged+=len(original[offset:offset+256])
                        last_acknowledged=True
                    except Exception as exc:
                        if args.engine!='pinecone' or type(exc).__name__!='ManagedHTTPError': raise
                        failures.append({'offset':offset,'documents':len(original[offset:offset+256]),'provider_status':exc.status})
                        last_acknowledged=False
                ack=time.perf_counter()-start
                probe=visibility(index,full[-1],vectors[-1],deleted=operation=='delete') if last_acknowledged else {'not_measured':'last batch was not acknowledged'}
                bulk.append({'engine':args.engine,'operation':operation,'documents':len(original),'batch_size':256,'ack_seconds':ack,'documents_per_second_ack':acknowledged/ack,'last_record_visibility':probe,'synthetic':True,'vector_reembedding':False,
                    'acknowledged_documents_lower_bound':acknowledged,'documents_in_unacknowledged_batches':len(original)-acknowledged,'failed_batches':failures,'measured_retries':0,'throughput_qualification':'Confirmed full-batch acknowledgments per total loop time; split upserts in failed batches may have partial success. All attempted batches and provider failures retained.'})
                print(json.dumps(bulk[-1]),flush=True)
                (folder/(args.engine+'-updates.json')).write_text(json.dumps(bulk,indent=2))
            restore()
            # Three independent repetitions on a fixed 100-product dev fixture.
            for repeat in range(3):
                for i in probes:
                    patch=changed(original[i],200+op_index*10+repeat)
                    full_row={**original[i],**patch}
                    if operation=='delete':
                        setup(lambda: index.upsert([full_row],vectors[i:i+1]))
                        assert not visibility(index,full_row,vectors[i])['censored']
                    # Waiting for the preceding probe can synchronize writes
                    # just after a refresh. A frozen independent pause samples
                    # different phases of a one-second refresh cycle. For a
                    # delete it must follow the setup insertion's visibility.
                    pause=float(arrival_rng.uniform(0,1))
                    time.sleep(pause)
                    start=time.perf_counter()
                    if operation=='patch':
                        index.patch([patch])
                    elif operation=='upsert':
                        index.upsert([full_row],vectors[i:i+1])
                    else:
                        index.delete([full_row['id']])
                    ack_ms=1000*(time.perf_counter()-start)
                    bound=visibility(index,full_row,vectors[i],deleted=operation=='delete')
                    bound.update(write_bounds(ack_ms,bound['visibility_lower_ms'],bound['visibility_upper_ms']))
                    rows.append({'engine':args.engine,'operation':operation,'repeat':repeat,'product_id':full_row['id'],'ack_ms':ack_ms,**bound,'synthetic':True,'poll_interval_ms':100,'deadline_ms':60000,'pre_write_pause_seconds':pause,'arrival_seed':20261128,'arrival_protocol':'isolated writes with uniform 0-1 second seeded pauses; not production traffic'})
                pd.DataFrame(rows).to_csv(folder/(args.engine+'-freshness.csv'),index=False)
                print(json.dumps({'engine':args.engine,'operation':operation,'repeat':repeat,'freshness_probes':100}),flush=True)
                restore(probes)
            if not args.freshness_only:
                (folder/(args.engine+'-updates.json')).write_text(json.dumps(bulk,indent=2))
    finally:
        restore()
        marker.unlink()
    (folder/(args.engine+'-updates-restored.json')).write_text(json.dumps({'restored':True,'documents':len(original),'synthetic':True}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--engine',required=True)
    parser.add_argument('--endpoint',required=True)
    parser.add_argument('--ef-search',type=int,default=100)
    parser.add_argument('--freshness-only',action='store_true',help='Repeat isolated visibility probes without replacing prior bulk-throughput evidence')
    main(parser.parse_args())
