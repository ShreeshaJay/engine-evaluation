"""Offline score-convention audit over returned development candidates.

This is neither ANN recall nor model inference. It compares API scores with
float32 dot products of the already frozen vectors, and checks ordering within
the same returned candidate set. No requests or held-out labels are used.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def main(args):
    queries=pd.read_parquet(args.raw/'inputs/queries.parquet')
    query_vectors=dict(zip(queries.query_id.astype(str),np.load(args.embeddings/'queries.npy')))
    selected=queries[queries.query_set=='dev_tune'].sort_values('query_id').head(100)
    qids=set(selected.query_id.astype(str))
    source=args.raw/'results'/(args.engine+'-branches.jsonl')
    branches={r['query_id']:r for r in map(json.loads,source.read_text(encoding='utf-8').splitlines()) if r['query_id'] in qids}
    assert set(branches)==qids
    needed={doc for b in branches.values() for doc,_ in b['vector']}
    vectors={}
    for shard in sorted((args.raw/'inputs').glob('corpus-*.parquet')):
        ids=pd.read_parquet(shard,columns=['id']).id
        positions=np.flatnonzero(ids.isin(needed).to_numpy())
        matrix=np.load(args.embeddings/shard.with_suffix('.npy').name,mmap_mode='r')
        vectors.update((str(ids.iloc[i]),np.array(matrix[i])) for i in positions)
    assert set(vectors)==needed
    differences=[]
    rows=[]
    for qid in sorted(qids):
        hits=branches[qid]['vector']
        ids=[d for d,_ in hits]
        observed=np.array([s for _,s in hits])
        scores=np.stack([vectors[d] for d in ids])@query_vectors[qid]
        error=np.abs(observed-scores)
        differences.extend(error.tolist())
        exact=sorted(zip(ids,scores),key=lambda x:(-x[1],x[0]))
        rows.append(dict(query_id=qid,returned=len(ids),absolute_error_mean=float(error.mean()),
                         absolute_error_max=float(error.max()),
                         same_set_top10_overlap=len(set(ids[:10])&{d for d,_ in exact[:10]})/10))
    report=dict(engine=args.engine,scope='100 development-tuning queries; only their returned candidates; no held-out labels or HTTP requests',
                returned_scores=len(differences),absolute_error_quantiles=dict(zip(['p50','p95','p99','max'],map(float,np.quantile(differences,[.5,.95,.99,1])))),
                same_set_top10_overlap_mean=float(np.mean([r['same_set_top10_overlap'] for r in rows])),
                note='Score approximation and near ties can change ordering. This does not measure whole-catalog ANN recall and does not change rankings in the benchmark.')
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/(args.engine+'-score-consistency.json')).write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    pd.DataFrame(rows).to_csv(args.output/(args.engine+'-score-consistency.csv'),index=False)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--embeddings',type=Path,required=True)
    parser.add_argument('--engine',required=True)
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args())
