"""Freeze representative filters and exact cosine references on the CPU VM."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from facet_reference import FacetReference
from retrieval_math import exact_topk


def main(root,confirmation=False):
    frame=pd.concat([pd.read_parquet(p) for p in sorted((root/'inputs').glob('corpus-*.parquet'))],ignore_index=True)
    queries=pd.read_parquet(root/'inputs/queries.parquet')
    vectors=np.load(root/'embeddings/queries.npy')
    reference=FacetReference(frame)
    brand=frame.brand.value_counts().index[0]
    color=frame.color.value_counts().index[0]
    cases=[{'name':f'synthetic_lt_{bound}','filter':{'synthetic_value':{'gte':0,'lt':bound}},'synthetic':True} for bound in [100,1000,10000,50000]]
    cases.extend([{'name':'most_common_brand','filter':{'brand':[brand]},'synthetic':False},
                  {'name':'most_common_color','filter':{'color':[color]},'synthetic':False},
                  {'name':'brand_and_color','filter':{'brand':[brand],'color':[color]},'synthetic':False},
                  {'name':'brand_and_synthetic_range','filter':{'brand':[brand],'synthetic_value':{'lt':50000}},'synthetic':True},
                  {'name':'color_and_synthetic_range','filter':{'color':[color],'synthetic_value':{'lt':50000}},'synthetic':True}])
    for case in cases:
        mask=reference.mask(case['filter'])
        case.update({'eligible':int(mask.sum()),'selectivity':float(mask.mean())})
    (root/'inputs/filter-cases.json').write_text(json.dumps(cases,indent=2))
    tune=queries.index[queries.query_set=='dev_tune'].to_numpy()
    validate=queries.index[queries.query_set=='dev_validate'].to_numpy()
    rng=np.random.default_rng(20261126)
    tuning=rng.choice(tune,100,replace=False)
    initial_validation=rng.choice(validate,100,replace=False)
    validation=np.setdiff1d(validate,initial_validation) if confirmation else initial_validation
    selected=np.concatenate([tuning,validation])
    query_ids=queries.iloc[selected].query_id.astype(str).tolist()
    query_vectors=vectors[selected]
    outputs=root/('references-confirmation' if confirmation else 'references')
    outputs.mkdir(exist_ok=True)
    for case in [{'name':'unfiltered','filter':{},'synthetic':False},*cases]:
        target=outputs/(case['name']+'.json')
        if target.exists():
            continue
        start=time.perf_counter()
        mask=reference.mask(case['filter'])
        allowed=set(frame.id[mask]) if case['filter'] else None
        def shards():
            for p in sorted((root/'inputs').glob('corpus-*.parquet')):
                ids=pd.read_parquet(p,columns=['id']).id.tolist()
                yield ids,np.load(root/'embeddings'/p.with_suffix('.npy').name,mmap_mode='r')
        hits=exact_topk(shards(),query_vectors,k=100,allowed=allowed)
        result={'case':case,'query_ids':query_ids,'query_sets':queries.iloc[selected].query_set.tolist(),'hits':dict(zip(query_ids,hits)),'seconds':time.perf_counter()-start,'dtype':'float32','metric':'normalized dot product','tie_break':'ID ascending','query_selection_seed':20261126}
        target.write_text(json.dumps(result))
        print(json.dumps({'case':case['name'],'queries':len(query_ids),'seconds':result['seconds']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--confirmation',action='store_true',help='Use the remaining 200 dev-validation queries, disjoint from the initial ANN validation sample')
    args=parser.parse_args()
    main(args.root,args.confirmation)
