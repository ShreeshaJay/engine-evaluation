"""Paired inference under the explicit ENG-017 hypothesis families.

Missing comparisons stay in Holm's denominator as p=1. Query identities must
match exactly. Cache numeric paired comparisons outside git so incremental
analysis never repeats completed 10,000-round computations unnecessarily.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from msearch.significance import bootstrap_ci,randomization_test,adjust

ENGINES=['opensearch','turbopuffer','weaviate','qdrant','postgres','lancedb','vespa','milvus','pinecone']
MODES=['lexical','vector','hybrid_rrf','hybrid_linear']
CONTRASTS=[('lexical','vector'),('lexical','hybrid_rrf'),('lexical','hybrid_linear'),('vector','hybrid_rrf'),('vector','hybrid_linear')]
SEED=20261126


def paired(a,b,cache):
    if a is None or b is None: return {'status':'not_measured','p_value':1.}
    if set(a.index)!=set(b.index): raise ValueError('Paired query identities differ')
    ids=sorted(a.index)
    av=a.loc[ids].to_numpy(dtype=float)
    bv=b.loc[ids].to_numpy(dtype=float)
    if not len(ids) or not np.isfinite(av).all() or not np.isfinite(bv).all():
        raise ValueError('Empty or non-finite paired metrics')
    signature=hashlib.sha256(json.dumps({'ids':ids,'a':av.tolist(),'b':bv.tolist(),'seed':SEED,'rounds':10000},sort_keys=True).encode()).hexdigest()
    target=cache/(signature+'.json')
    if target.exists(): return json.loads(target.read_text())
    diffs=bv-av
    low,high=bootstrap_ci(diffs,rounds=10000,seed=SEED)
    result={'status':'measured','queries':len(ids),'mean_a':float(av.mean()),'mean_b':float(bv.mean()),
            'difference_b_minus_a':float(diffs.mean()),'ci_95_low':low,'ci_95_high':high,
            'p_value':randomization_test(diffs,rounds=10000,seed=SEED),
            'bootstrap_rounds':10000,'randomization_rounds':10000,'seed':SEED}
    target.write_text(json.dumps(result,indent=2))
    return result


def correct(rows):
    families={}
    for row in rows: families.setdefault(row['family'],[]).append(row)
    for members in families.values():
        for row,p in zip(members,adjust([r['p_value'] for r in members],'holm')):
            row['p_holm']=p
            row['planned_family_size']=len(members)
            row['significant_05']=row['status']=='measured' and p<.05
    return rows


def main(args):
    cache=args.raw/'analysis-cache'
    cache.mkdir(parents=True,exist_ok=True)
    result=args.results
    quality={}
    for engine in ENGINES:
        path=result/(engine+'-quality-per-query.csv')
        if not path.exists(): continue
        frame=pd.read_csv(path,dtype={'query_id':str})
        if frame.duplicated(['set','mode','query_id']).any(): raise ValueError('Duplicate query metrics')
        quality[engine]=frame[~frame.excluded_no_exact]
    def get(engine,query_set,mode,metric):
        if engine not in quality: return None
        frame=quality[engine]
        frame=frame[(frame['set']==query_set)&(frame['mode']==mode)]
        expected=1000 if query_set=='golden' else 300
        if len(frame)!=expected: raise ValueError('Incomplete or changed Exact-query eligibility')
        return frame.set_index('query_id')[metric]
    rows=[]
    for query_set,metric in itertools.product(['golden','short'],['ndcg@10','judged@10']):
        for mode in MODES:
            for a,b in itertools.combinations(ENGINES,2):
                rows.append({'family':f'between-engines/{query_set}/{metric}','set':query_set,'metric':metric,
                             'a':a+'/'+mode,'b':b+'/'+mode,**paired(get(a,query_set,mode,metric),get(b,query_set,mode,metric),cache)})
        for engine in ENGINES:
            for a,b in CONTRASTS:
                rows.append({'family':f'within-engine/{query_set}/{metric}','set':query_set,'metric':metric,
                             'a':engine+'/'+a,'b':engine+'/'+b,**paired(get(engine,query_set,a,metric),get(engine,query_set,b,metric),cache)})
    pd.DataFrame(correct(rows)).to_csv(result/'quality-comparisons.csv',index=False)
    reranks={}
    for engine in ENGINES:
        location='client' if engine in {'qdrant','postgres','lancedb'} else 'native'
        path=args.raw/'results'/f'{engine}-rerank-{location}.jsonl'
        if not path.exists(): continue
        data=pd.DataFrame(json.loads(line) for line in path.read_text().splitlines())
        if len(data)!=7800:
            print(json.dumps({'engine':engine,'rerank_status':'incomplete','rows':len(data)}),flush=True)
            continue
        if data.duplicated(['set','query_id','depth','repeat']).any(): raise ValueError('Duplicate reranking records')
        data['query_id']=data.query_id.astype(str)
        data=data.groupby(['set','depth','query_id']).agg(baseline=('baseline_ndcg','mean'),reranked=('ndcg_at_10','mean'),repetitions=('repeat','count')).reset_index()
        assert (data.repetitions==3).all()
        reranks[engine]=data
        data.to_csv(result/(engine+'-rerank-per-query.csv'),index=False)
    rows=[]
    for query_set in ['golden','short']:
        for engine,depth in itertools.product(ENGINES,[50,100]):
            data=reranks.get(engine)
            a=b=None
            if data is not None:
                group=data[(data['set']==query_set)&(data.depth==depth)].set_index('query_id')
                assert len(group)==(1000 if query_set=='golden' else 300)
                a,b=group.baseline,group.reranked
            rows.append({'family':f'reranking/{query_set}/ndcg@10','engine':engine,'depth':depth,
                         'set':query_set,'metric':'ndcg@10',**paired(a,b,cache)})
    pd.DataFrame(correct(rows)).to_csv(result/'rerank-comparisons.csv',index=False)
    print(json.dumps({'measured_engines':list(quality),'complete_reranking_engines':list(reranks),'intervals':'Individual paired 95% percentile bootstrap, not simultaneous'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    parser.add_argument('--raw',type=Path,required=True)
    main(parser.parse_args())
