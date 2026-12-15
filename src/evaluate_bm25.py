"""Frozen lexical baseline. No parameters are selected from evaluation results."""
import json
from pathlib import Path
import sys
import time
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from msearch.retrievers.bm25 import BM25Retriever
from msearch.metrics import query_metrics

root=Path('/data/engine-evaluation')
queries=pd.read_parquet(root/'inputs/queries.parquet')
qrels=pd.read_parquet(root/'inputs/qrels.parquet')
labels={str(qid):dict(zip(rows.product_id,rows.grade)) for qid,rows in qrels.groupby('query_id')}
retriever=BM25Retriever.load(root/'bm25')
start=time.monotonic()
run=retriever.search(dict(zip(queries.query_id.astype(str),queries['query'])),100)
rows=[]
for q in queries.itertuples():
    qid=str(q.query_id)
    judgments=labels[qid]
    if not any(g>=3 for g in judgments.values()):
        rows.append({'query_id':qid,'set':q.query_set,'excluded_no_exact':True})
        continue
    metrics=query_metrics(run.doc_ids(qid),judgments,[10],{0:0.,1:1.,2:2.,3:3.},3)
    rows.append({'query_id':qid,'set':q.query_set,'excluded_no_exact':False,**metrics})
result=pd.DataFrame(rows)
out=root/'results'
out.mkdir(exist_ok=True)
result.to_csv(out/'external-bm25-per-query.csv',index=False)
run.write_trec(out/'external-bm25.trec')
summary={'kind':'fixed external BM25 reference','config':retriever.config(),'seconds_batch':time.monotonic()-start,'note':'batch elapsed is not serving latency','groups':[]}
for name,group in result.groupby('set'):
    included=group[~group.excluded_no_exact]
    summary['groups'].append({'set':name,'queries':len(group),'excluded':int(group.excluded_no_exact.sum()),'ndcg@10':included['ndcg@10'].mean(),'judged@10':included['judged@10'].mean()})
(out/'external-bm25.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
