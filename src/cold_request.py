"""One post-restart query from the separate client; no warmup search."""
import os
import argparse
import json
from pathlib import Path
import time
import pandas as pd
import requests


def completed_events(rows):
    """Every measured attempt is terminal, including errors and timeouts."""
    events=[r['event'] for r in rows]
    if len(events)!=len(set(events)):
        raise RuntimeError('Duplicate cold events; inspect retained attempts before continuing')
    return events


def main(args):
    root=args.root
    output=root/'results'/(args.engine+'-cold.jsonl')
    previous=[json.loads(x) for x in output.read_text().splitlines()] if output.exists() else []
    completed=completed_events(previous)
    if args.list_completed:
        print(json.dumps(completed))
        return
    if args.event is None or args.state is None:
        raise ValueError('event and state required for a cold request')
    if args.event in completed:
        raise RuntimeError('Cold event already attempted; do not replay it')
    frame=pd.read_parquet(root/'inputs/queries.parquet')
    queries=frame[frame.query_set=='dev_validate'].sample(n=30,random_state=20261126)
    selection=json.loads((root/'results'/(args.engine+'-selected.json')).read_text())
    query_id=str(queries.iloc[args.event].query_id)
    payload={'query_id':query_id,'mode':'hybrid','depth':100,'fusion':'linear','weight':selection['linear_weight_lexical']}
    started=time.perf_counter()
    transport_error=None
    try:
        response=requests.post(f'http://{os.environ.get("ENGINE_EVAL_HOST", "127.0.0.1")}:8088/search',json=payload,timeout=120)
    except requests.RequestException as exc:
        response=None
        transport_error=type(exc).__name__
    elapsed=1000*(time.perf_counter()-started)
    result={'engine':args.engine,'cache_state':args.state,'event':args.event,'repeat':args.event//10,'query_id':query_id,'latency_ms':elapsed,'status':response.status_code if response is not None else 0,'transport_error':transport_error,'workload':'hybrid','synthetic':False,'connection':'new client HTTP connection','scope':'engine process cold; wrapper and optional lexical/facet sidecars warm','recall_target_met_validation':selection['recall_target_met_validation']}
    if args.engine=='lancedb': result['scope']='embedded engine and wrapper cold; exact facet sidecar rebuilt before readiness'
    if args.engine=='milvus': result['scope']='Milvus, MinIO and etcd cold; wrapper and facet/reranker sidecars warm'
    result['filesystem_scope']='Host-wide page-cache clearing can also evict shared input or sidecar file pages; process warmth does not imply file-cache warmth.' if args.state=='filesystem_cold' else 'No explicit filesystem-cache eviction.'
    result['success']=False
    if response is not None and response.status_code==200:
        try:
            data=response.json()
            result.update(hits=len(data['hits']),phase_ms=data['phase_ms'],success=True)
        except (ValueError,KeyError,TypeError) as exc:
            result['response_error']=type(exc).__name__
    with output.open('a') as stream:
        stream.write(json.dumps(result)+'\n')
    print(json.dumps(result),flush=True)
    # A failed measured request is a result, not a reason to repeat the event.
    # Preparation/readiness failures still stop the coordinating script.


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--engine',required=True)
    parser.add_argument('--state')
    parser.add_argument('--event',type=int)
    parser.add_argument('--list-completed',action='store_true')
    main(parser.parse_args())
