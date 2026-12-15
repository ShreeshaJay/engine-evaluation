"""Fixed-candidate reranking quality and three serial latency repetitions.

Measures the incremental reranking stage, including engine fetch/API overhead.
First-stage candidates are replayed, not charged to incremental stage latency.
CPU reference uses the serving VM; never load this model on the laptop.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from serve import create_index
from retrieval_math import fuse
from msearch.metrics import query_metrics


def main(args):
    invocation_started=time.monotonic()
    root=args.root
    queries=pd.read_parquet(root/'inputs/queries.parquet')
    heldout=queries[queries.query_set.isin(['golden','short'])]
    selected=json.loads((root/'results'/f'{args.engine}-selected.json').read_text())
    raw=root/'results'/f'{args.engine}-branches.jsonl'
    branches={x['query_id']:x for x in map(json.loads,raw.read_text().splitlines())}
    frame=pd.concat([pd.read_parquet(p,columns=['id','text']) for p in sorted((root/'inputs').glob('corpus-*.parquet'))],ignore_index=True)
    texts=dict(zip(frame.id,frame.text))
    del frame
    qrels=pd.read_parquet(root/'inputs/qrels.parquet')
    judgments={str(q):dict(zip(g.product_id,g.grade)) for q,g in qrels.groupby('query_id')}
    index=create_index(args.engine,args.endpoint,selected['selected_ef_search'])
    model_manifest=json.loads((root/'models/cross-encoder/manifest.json').read_text())
    if args.location=='client':
        import onnxruntime as ort
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(root/'models/cross-encoder',local_files_only=True)
        options=ort.SessionOptions()
        options.intra_op_num_threads=4
        options.inter_op_num_threads=1
        runtime=ort.InferenceSession(str(root/'models/cross-encoder/model.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
        def rerank(query,ids,documents):
            inputs=tokenizer([query]*len(ids),documents,padding=True,truncation=True,max_length=512,return_tensors='np')
            scores=runtime.run(None,dict(inputs))[0].reshape(-1)
            return sorted(zip(ids,map(float,scores)),key=lambda p:(-p[1],p[0]))
        model=model_manifest['model']
    else:
        rerank=index.rerank
        model={'turbopuffer':'voyage/rerank-3-lite','pinecone':'bge-reranker-v2-m3'}.get(args.engine,model_manifest['model'])
    prefix=f'{args.engine}-rerank-{args.location}'
    physical_location='external CPU client on serving VM' if args.location=='client' else {'weaviate':'engine-orchestrated local CPU sidecar','milvus':'engine-orchestrated local CPU sidecar','pinecone':'vendor-hosted model','turbopuffer':'vendor-hosted model'}.get(args.engine,'inside engine process')
    output=root/'results'/(prefix+'.jsonl')
    signature={'engine':args.engine,'location':args.location,'model':model,'shared_model_manifest':model_manifest if args.engine not in {'turbopuffer','pinecone'} or args.location=='client' else None,'branch_sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),'fusion':'dev-selected linear','linear_weight':selected['linear_weight_lexical'],'threads':4 if args.location=='client' else 'engine/provider controlled','max_length':512 if args.location=='client' else 'registered model or hosted service policy','protocol':'fixed candidates; 50/100; three repeats; 10 dev-query warmups per depth/repeat'}
    signature['physical_location']=physical_location
    paced=args.engine=='pinecone' and args.location=='native'
    if paced:
        signature['minimum_request_start_interval_seconds']=1.1
        signature['pacing_scope']='Published 60/minute model limit; admission wait excluded from API latency, included in host time allocation; no request retries'
    config=root/'results'/(prefix+'-config.json')
    if output.exists() and (not config.exists() or json.loads(config.read_text())!=signature):
        raise RuntimeError('Rerank resume signature differs')
    config.write_text(json.dumps(signature,indent=2))
    records=[json.loads(line) for line in output.read_text().splitlines()] if output.exists() else []
    completed={(r['query_id'],r['depth'],r['repeat']) for r in records}
    events=root/'results'/(prefix+'-invocations.jsonl')
    def event(action,**fields):
        with events.open('a') as stream:
            stream.write(json.dumps(dict(action=action,utc=datetime.now(timezone.utc).isoformat(),
                retained_measurements=len(records),max_seconds=args.max_seconds,
                stop_before_unix=args.stop_before_unix,**fields))+'\n')
    event('start',resuming=bool(records),note='Incomplete depth/repeat blocks receive their declared warmup again; retained measured queries are not rerun')
    def check_deadline(phase,repeat,depth):
        if ((args.max_seconds is not None and time.monotonic()-invocation_started>=args.max_seconds)
                or (args.stop_before_unix is not None and time.time()>=args.stop_before_unix)):
            event('paused_before_request',phase=phase,repeat=repeat,depth=depth)
            print(json.dumps({'engine':args.engine,'paused':True,'reason':'invocation wall-time limit',
                              'retained_measurements':len(records),'resume_same_configuration':True}),flush=True)
            raise SystemExit(75)
    def candidates(qid,depth):
        b=branches[qid]
        return fuse([b['lexical'],b['vector']],'linear',selected['linear_weight_lexical'],100,depth)
    def metric(ids,qid):
        labels=judgments[qid]
        if not any(g>=3 for g in labels.values()):
            return None
        return query_metrics(ids,labels,[10],{0:0.,1:1.,2:2.,3:3.},3)
    warm=queries[queries.query_set=='dev_validate'].iloc[:10]
    previous_start=None
    def admission_wait():
        nonlocal previous_start
        if not paced: return 0.0
        started=time.perf_counter()
        if paced and previous_start is not None:
            delay=previous_start+1.1-started
            if delay>0: time.sleep(delay)
        previous_start=time.perf_counter()
        return 1000*(previous_start-started)
    with output.open('a') as stream:
        for repeat in range(3):
            for depth in ([50,100] if repeat%2==0 else [100,50]):
                if all((str(q),depth,repeat) in completed for q in heldout.query_id):
                    continue
                for q in warm.itertuples():
                    check_deadline('warmup',repeat,depth)
                    ids=[d for d,s in candidates(str(q.query_id),depth)]
                    admission_wait()
                    if paced: check_deadline('warmup',repeat,depth)
                    rerank(q.query,ids,[texts[d] for d in ids])
                for q in heldout.sample(frac=1,random_state=20261126+repeat).itertuples():
                    qid=str(q.query_id)
                    if (qid,depth,repeat) in completed:
                        continue
                    check_deadline('measured',repeat,depth)
                    before=candidates(qid,depth)
                    ids=[d for d,s in before]
                    documents=[texts[d] for d in ids]
                    usage_before=len(getattr(index,'usage',[]))
                    paced_wait_ms=admission_wait()
                    if paced: check_deadline('measured',repeat,depth)
                    start=time.perf_counter()
                    hits=rerank(q.query,ids,documents)
                    elapsed=1000*(time.perf_counter()-start)
                    assert len(hits)==len(ids) and {d for d,s in hits}==set(ids),'reranker changed candidate membership'
                    after=metric([d for d,s in hits],qid)
                    baseline=metric(ids,qid)
                    record={'engine':args.engine,'location':args.location,'model':model,'query_id':qid,'set':q.query_set,'depth':depth,'repeat':repeat,'added_ms':elapsed,'baseline_ndcg':None if baseline is None else baseline['ndcg@10'],'ndcg_at_10':None if after is None else after['ndcg@10'],'judged_at_10':None if after is None else after['judged@10'],'hits':hits[:10]}
                    records.append(record)
                    record['physical_location']=physical_location
                    if paced:
                        record['admission_wait_ms']=paced_wait_ms
                    if hasattr(index,'usage'):
                        record['provider_usage']=index.usage[usage_before:]
                        record['provider_performance']=getattr(index,'last_performance',{})
                        record['input_utf8_bytes_with_repeated_query']=sum(len(q.query.encode())+len(d.encode()) for d in documents)
                    stream.write(json.dumps(record)+'\n')
                    stream.flush()
                print(json.dumps({'engine':args.engine,'location':args.location,'depth':depth,'repeat':repeat,'complete':True}),flush=True)
                if args.checkpoint_blocks:
                    # Between blocks, before the next declared warmup; never
                    # overlap upload/hash work with a timed model request.
                    from checkpoint import main as checkpoint
                    checkpoint(root,'server',False)
    data=pd.DataFrame(records)
    data['ndcg_gain']=data.ndcg_at_10-data.baseline_ndcg
    summary=data.groupby(['engine','location','model','set','depth','repeat']).agg(queries=('query_id','count'),ndcg_at_10=('ndcg_at_10','mean'),judged_at_10=('judged_at_10','mean'),ndcg_gain=('ndcg_gain','mean'),added_mean_ms=('added_ms','mean'),added_p50_ms=('added_ms','median'),added_p95_ms=('added_ms',lambda x:np.percentile(x,95))).reset_index()
    summary.to_csv(root/'results'/(prefix+'.csv'),index=False)
    if hasattr(index,'usage'):
        (root/'results'/(prefix+'-usage.json')).write_text(json.dumps({
            'scope':'Measured requests across all invocations; warmup and uncertain responses remain in the durable meter',
            'records':[usage for record in records for usage in record.get('provider_usage',[])]}))
    print(summary.to_json(orient='records'),flush=True)
    event('complete')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--engine',required=True)
    parser.add_argument('--endpoint',required=True)
    parser.add_argument('--location',choices=['native','client'],required=True)
    parser.add_argument('--max-seconds',type=float,help='Pause with exit 75 before another model request; allow cloud checkpoint/renewal time outside this bound')
    parser.add_argument('--stop-before-unix',type=float,help='Absolute UTC epoch deadline; set at least 15 minutes before VM automatic deletion')
    parser.add_argument('--checkpoint-blocks',action='store_true',help='Checkpoint between completed depth/repeat blocks on the owned server')
    args=parser.parse_args()
    if args.max_seconds is not None and args.max_seconds<=0:
        parser.error('--max-seconds must be positive')
    main(args)
