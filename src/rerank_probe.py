"""Verify fixed-candidate native reranking against the pinned CPU ONNX model."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import onnxruntime as ort
from transformers import AutoTokenizer
from serve import create_index
from retrieval_math import fuse


def main(args):
    root=args.root
    selected=json.loads((root/'results'/(args.engine+'-selected.json')).read_text())
    index=create_index(args.engine,args.endpoint,selected['selected_ef_search'])
    if args.engine=='opensearch':
        model_id=json.loads((root/'results/opensearch-reranker-registration.json').read_text())['model_id']
        if index.request('GET','/_plugins/_ml/models/'+model_id).get('model_state')!='DEPLOYED':
            task=index.request('POST','/_plugins/_ml/models/'+model_id+'/_deploy')['task_id']
            for attempt in range(120):
                state=index.request('GET','/_plugins/_ml/tasks/'+task)
                if state.get('state')=='COMPLETED': break
                if state.get('state') in {'FAILED','COMPLETED_WITH_ERROR'}: raise RuntimeError('Model redeployment failed')
                time.sleep(2)
            else: raise RuntimeError('Model redeployment timed out')
    queries=pd.read_parquet(root/'inputs/queries.parquet')
    queries=queries[queries.query_set=='dev_tune'].sample(n=3,random_state=20261126)
    branches={r['query_id']:r for r in map(json.loads,(root/'results'/(args.engine+'-branches.jsonl')).read_text().splitlines())}
    chosen={}
    for q in queries.itertuples():
        b=branches[str(q.query_id)]
        chosen[str(q.query_id)]=[d for d,s in fuse([b['lexical'],b['vector']],'linear',selected['linear_weight_lexical'],100,50)]
    wanted={d for ids in chosen.values() for d in ids}
    texts={}
    for path in sorted((root/'inputs').glob('corpus-*.parquet')):
        frame=pd.read_parquet(path,columns=['id','text'])
        part=frame[frame.id.isin(wanted)]
        texts.update(zip(part.id,part.text))
    model=root/'models/cross-encoder'
    tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
    options=ort.SessionOptions()
    options.intra_op_num_threads=4
    options.inter_op_num_threads=1
    runtime=ort.InferenceSession(str(model/'model.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
    rows=[]
    for q in queries.itertuples():
        ids=chosen[str(q.query_id)]
        documents=[texts[d] for d in ids]
        inputs=tokenizer([q.query]*len(ids),documents,padding=True,truncation=True,max_length=512,return_tensors='np')
        expected=dict(zip(ids,runtime.run(None,dict(inputs))[0].reshape(-1)))
        start=time.perf_counter()
        actual=index.rerank(q.query,ids,documents)
        assert len(actual)==len(ids) and {d for d,s in actual}==set(ids),'Native rerank changed candidate membership'
        error=max(abs(float(expected[d])-s) for d,s in actual)
        rows.append({'query_id':str(q.query_id),'candidates':len(ids),'max_abs_score_error':error,'native_seconds':time.perf_counter()-start})
    result={'engine':args.engine,'fixture':'three development queries with 50 replayed candidates; equivalence check, not test quality','rows':rows,'equivalent_at_1e_minus_3':all(r['max_abs_score_error']<.001 for r in rows)}
    (root/'results'/(args.engine+'-rerank-probe.json')).write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
    if not result['equivalent_at_1e_minus_3']:
        raise RuntimeError('Native and client rerank scores differ; inspect truncation and runtime before measuring')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--engine',required=True)
    parser.add_argument('--endpoint',required=True)
    main(parser.parse_args())
