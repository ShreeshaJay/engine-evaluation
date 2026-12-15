"""Ingest already-staged vectors, recording full-corpus active wall time.

Never include waiting for encoding or transfer in the ingestion measurement.
Resume is explicitly an invalid interrupted ingest measurement, retained in log.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from serve import create_index


def main(args):
    root=args.root
    shards=sorted((root/'inputs').glob('corpus-*.parquet'))
    assert len(shards)==25
    for shard in shards:
        if not (root/'embeddings'/shard.with_suffix('.npy').name).exists():
            raise RuntimeError('All vector shards must be staged before ingest starts')
    out=root/'results'
    out.mkdir(exist_ok=True)
    progress=out/(args.engine+'-ingest-progress.jsonl')
    if progress.exists():
        raise RuntimeError('Existing ingest progress: explicitly preserve failure and reset index before retry')
    index=create_index(args.engine,args.endpoint)
    index.initial_ingest=True
    start=time.perf_counter()
    if hasattr(index,'create'):
        index.create()
    count=0
    with progress.open('w') as stream:
        for shard in shards:
            frame=pd.read_parquet(shard)
            vectors=np.load(root/'embeddings'/shard.with_suffix('.npy').name,mmap_mode='r')
            assert len(frame)==len(vectors)
            # Parquet nullable strings can return pandas NaN instead of None.
            # Preserve missing metadata as JSON null, never an invalid NaN token.
            rows=frame.astype(object).where(pd.notna(frame),None).to_dict('records')
            for offset in range(0,len(rows),args.batch_size):
                index.upsert(rows[offset:offset+args.batch_size],vectors[offset:offset+args.batch_size])
                count+=len(rows[offset:offset+args.batch_size])
            index.ids.extend(frame.id.astype(str).tolist())
            index._id_set.update(frame.id.astype(str).tolist())
            record={'shard':shard.name,'count':count,'elapsed_seconds':time.perf_counter()-start}
            stream.write(json.dumps(record)+'\n')
            stream.flush()
            print(json.dumps(record),flush=True)
    ack=time.perf_counter()
    if hasattr(index,'refresh'):
        index.refresh()
    result={'engine':args.engine,'documents':count,'batch_size':args.batch_size,'ack_seconds':ack-start,'seconds_including_refresh':time.perf_counter()-start,'documents_per_second_ack':count/(ack-start),'index_config':index.config(),'usage':index.usage if hasattr(index,'usage') else None,'readiness_note':'Acknowledgement and explicit refresh where supported; ANN optimizer readiness checked separately before quality/latency.'}
    if args.engine=='opensearch':
        index.request('PUT','/eng-esci/_settings',{'index':{'refresh_interval':'1s'}})
        result['stats']=index.request('GET','/eng-esci/_stats/store,docs,segments')
    if hasattr(index,'readiness'):
        result['readiness']=index.readiness
    if hasattr(index,'ingest_backoffs'):
        result['ingest_backoffs']=index.ingest_backoffs
    (out/(args.engine+'-ingest.json')).write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in {'usage','stats'}},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--engine',required=True)
    parser.add_argument('--endpoint',required=True)
    parser.add_argument('--batch-size',type=int,default=256)
    main(parser.parse_args())
