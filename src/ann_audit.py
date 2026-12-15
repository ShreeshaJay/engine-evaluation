"""Frozen-setting ANN audit: per-query recall, filter violations and tie sensitivity.

Never selects or changes search parameters. The 1e-6 score-boundary sensitivity
is supplementary; qualification continues to use strict ID recall@10.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from facet_reference import FacetReference
from serve import create_index
from retrieval_math import ordered,recall_at_k
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from msearch.significance import bootstrap_ci


def main(args):
    root=args.root
    selected=json.loads((root/'results'/(args.engine+'-selected.json')).read_text())
    index=create_index(args.engine,args.endpoint,selected['selected_ef_search'])
    shards=sorted((root/'inputs').glob('corpus-*.parquet'))
    frame=pd.concat([pd.read_parquet(p) for p in shards],ignore_index=True)
    oracle=FacetReference(frame)
    positions={str(d):i for i,d in enumerate(frame.id)}
    query_frame=pd.read_parquet(root/'inputs/queries.parquet')
    vectors=np.load(root/'embeddings/queries.npy')
    qvectors=dict(zip(query_frame.query_id.astype(str),vectors))
    rows=[]
    raw=[]
    wanted=set()
    for path in sorted((root/'references-confirmation').glob('*.json')):
        reference=json.loads(path.read_text())
        case=reference['case']
        mask=oracle.mask(case['filter'])
        for qid,split in zip(reference['query_ids'],reference['query_sets']):
            if split!='dev_validate': continue
            start=time.perf_counter()
            hits=ordered(index.vector(qvectors[qid],100,case['filter']))
            elapsed=1000*(time.perf_counter()-start)
            expected=reference['hits'][qid]
            violations=sum(d not in positions or not mask[positions[d]] for d,s in hits)
            row={'engine':args.engine,'case':case['name'],'query_id':qid,'synthetic':case['synthetic'],'selectivity':float(mask.mean()),'eligible':int(mask.sum()),'returned_depth':len(hits),'short_top10':len(hits)<min(10,int(mask.sum())),'filter_violations':violations,'strict_recall_at_10':recall_at_k(hits,expected,10),'single_client_ms':elapsed,'ef_search':selected['selected_ef_search'] if hasattr(index,'ef_search') else None}
            rows.append(row)
            raw.append({'query_id':qid,'case':case['name'],'top10':hits[:10],'exact_top10':expected[:10]})
            wanted.update(d for d,s in hits[:10])
    # Recompute candidate scores from canonical vectors, not provider scores.
    document_vectors={}
    for path in shards:
        ids=pd.read_parquet(path,columns=['id']).id
        matrix=np.load(root/'embeddings'/path.with_suffix('.npy').name,mmap_mode='r')
        keep=np.flatnonzero(ids.isin(wanted).to_numpy())
        document_vectors.update((str(ids.iloc[i]),np.asarray(matrix[i]).copy()) for i in keep)
    for row,record in zip(rows,raw):
        expected=record['exact_top10']
        if not expected:
            row['boundary_tolerance_recall_at_10']=None
            continue
        cutoff=expected[-1][1]
        query=qvectors[record['query_id']].astype(np.float64)
        qualifying=sum(float(query@document_vectors[d].astype(np.float64))>=cutoff-1e-6 for d,s in record['top10'] if d in document_vectors)
        row['boundary_tolerance_recall_at_10']=min(1.,qualifying/len(expected))
    output=root/'results'
    pd.DataFrame(rows).to_csv(output/(args.engine+'-ann-audit-per-query.csv'),index=False)
    with (output/(args.engine+'-ann-audit-hits.jsonl')).open('w') as stream:
        for record in raw: stream.write(json.dumps(record)+'\n')
    summary=[]
    for case,group in pd.DataFrame(rows).groupby('case'):
        values=group.strict_recall_at_10.dropna().to_numpy()
        low,high=bootstrap_ci(values,rounds=10000,seed=20261126)
        summary.append({'engine':args.engine,'case':case,'queries':len(group),'synthetic':bool(group.synthetic.iloc[0]),'selectivity':float(group.selectivity.iloc[0]),'strict_recall_at_10':float(values.mean()),'bootstrap_95_low':low,'bootstrap_95_high':high,'boundary_tolerance_recall_at_10':float(group.boundary_tolerance_recall_at_10.mean()),'boundary_tolerance':1e-6,'filter_violations':int(group.filter_violations.sum()),'short_top10':int(group.short_top10.sum()),'target_met_strict':bool(values.mean()>=.95)})
    pd.DataFrame(summary).to_csv(output/(args.engine+'-ann-audit.csv'),index=False)
    print(json.dumps({'engine':args.engine,'audit':summary,'note':'Frozen parameters; supplementary audit does not tune or replace the original confirmation'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--engine',required=True)
    parser.add_argument('--endpoint',required=True)
    main(parser.parse_args())
