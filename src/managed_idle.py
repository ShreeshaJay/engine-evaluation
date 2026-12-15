"""Observed cache state after idle, never described as forced cold.

Run alone, after stopping the load generator and serving wrapper. Provider
eviction is outside our control. Each event has one minute with no requests
from this experiment, one vector search, then an immediate same-query replay.
This diagnostic is from the serving VM and excludes wrapper overhead.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from serve import create_index


def main(args):
    root=args.root
    frame=pd.read_parquet(root/'inputs/queries.parquet')
    queries=frame[frame.query_set=='dev_validate'].sample(n=30,random_state=20261126)
    vectors=dict(zip(frame.query_id.astype(str),np.load(root/'embeddings/queries.npy')))
    selection=json.loads((root/'results'/(args.engine+'-selected.json')).read_text())
    index=create_index(args.engine,args.endpoint,selection['selected_ef_search'])
    output=root/'results'/(args.engine+'-idle.jsonl')
    records=[json.loads(x) for x in output.read_text().splitlines()] if output.exists() else []
    completed={(r['event'],r['phase']) for r in records}
    with output.open('a') as stream:
        for event,q in enumerate(queries.itertuples()):
            if all((event,p) in completed for p in ('after_idle','immediate_replay')): continue
            if any((event,p) in completed for p in ('after_idle','immediate_replay')):
                raise RuntimeError('Interrupted pair retained; archive it before repeating the event')
            print(json.dumps({'engine':args.engine,'event':event,'idle_seconds':args.idle_seconds,'status':'waiting_without_queries'}),flush=True)
            started=time.monotonic()
            while time.monotonic()-started<args.idle_seconds:
                time.sleep(max(0,min(5,args.idle_seconds-(time.monotonic()-started))))
            idle=time.monotonic()-started
            for phase in ('after_idle','immediate_replay'):
                begin=time.perf_counter()
                hits=index.vector(vectors[str(q.query_id)],100)
                elapsed=1000*(time.perf_counter()-begin)
                row={'engine':args.engine,'event':event,'repeat':event//10,'query_id':str(q.query_id),
                     'phase':phase,'idle_seconds':idle if phase=='after_idle' else 0,
                     'latency_ms':elapsed,'returned':len(hits),'performance':index.last_performance,
                     'utc':datetime.now(timezone.utc).isoformat(),'synthetic':False,
                     'scope':'direct vector request from serving VM; no forced cache eviction; no retries',
                     'provider_cache_state_exposed':args.engine=='turbopuffer'}
                row['search_configuration']=index.params()
                stream.write(json.dumps(row)+'\n')
                stream.flush()
                print(json.dumps(row),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--engine',choices=['turbopuffer','pinecone'],required=True)
    parser.add_argument('--endpoint',required=True)
    parser.add_argument('--idle-seconds',type=float,default=60)
    main(parser.parse_args())
