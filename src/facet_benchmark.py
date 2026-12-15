"""Interleaved facet correctness and incremental latency, three repetitions."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from serve import Pipeline


def normalized(result,field,engine):
    buckets=result[field]['values']['buckets'] if engine=='opensearch' else result[field]['buckets']
    if field=='synthetic_value':
        return [(b['from'],b['to'],b['doc_count']) for b in buckets]
    return [(b['key'],b['doc_count']) for b in buckets]


def main(args):
    pipeline=Pipeline(args.root,args.engine,args.endpoint,args.ef_search,reference=True)
    queries=pd.read_parquet(args.root/'inputs/queries.parquet')
    selected=queries[queries.query_set=='dev_validate'].sample(n=20,random_state=20261126)
    rows=[]
    for practical in [False,True]:
        fields=['brand_practical','color_practical'] if practical else ['brand','color']
        trials=[]
        for q in selected.itertuples():
            base={'synthetic_value':{'gte':0,'lt':50000}}
            available=pipeline.ref.facets(q.query,base,practical)
            multi={**base,**{field:[b['key'] for b in available[field]['buckets'][:2]] for field in fields}}
            trials.extend([(q,'range_only',base),(q,'multi_select_disjunctive',multi)])
        for q,filter_case,filters in trials:
            expected=pipeline.ref.facets(q.query,filters,practical)
            request={'query_id':str(q.query_id),'mode':'hybrid','filters':filters,'facets':True,'practical':practical}
            response=pipeline.search(request)
            for field in [*fields,'synthetic_value']:
                actual=normalized(response['facets'],field,args.engine)
                reference=normalized(expected,field,'reference')
                if actual!=reference:
                    (args.root/'results'/f'{args.engine}-facet-failure.json').write_text(json.dumps({'query_id':str(q.query_id),'practical':practical,'filter_case':filter_case,'filters':filters,'field':field,'actual':actual,'reference':reference},indent=2))
                    raise RuntimeError(f'Facet mismatch engine={args.engine} query_id={q.query_id} field={field}')
                if field!='synthetic_value':
                    assert response['facets'][field].get('missing_count')==expected[field]['missing_count'],f'Missing-value facet mismatch: {field}'
            # Compare to the SAME lexical-gated retrieval, with counting disabled.
            # Explicit lexical filter keeps the candidate universe invariant.
            from facet_reference import canonical_tokens
            baseline={**request,'facets':False,'filters':{**filters,'lexical_tokens':canonical_tokens(q.query)}}
            for repeat in range(3):
                timed={}
                order=[False,True] if repeat%2==0 else [True,False]
                for with_facets in order:
                    start=time.perf_counter()
                    pipeline.search(request if with_facets else baseline)
                    timed[with_facets]=1000*(time.perf_counter()-start)
                rows.append({'engine':args.engine,'query_id':q.query_id,'facet':'practical_top100' if practical else 'raw_high_cardinality','filter_case':filter_case,'repeat':repeat,'synthetic':True,'location':response['facet_location'],'correct':True,'missing_counts_checked':True,'without_facets_ms':timed[False],'with_facets_ms':timed[True],'added_ms':timed[True]-timed[False],'universe':'canonical lexical ANY with synthetic range; self facet filter removed'})
    frame=pd.DataFrame(rows)
    frame.to_csv(args.root/'results'/f'{args.engine}-facets.csv',index=False)
    print(frame.groupby('facet')[['with_facets_ms','added_ms']].median().to_json())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--engine',required=True)
    parser.add_argument('--endpoint',required=True)
    parser.add_argument('--ef-search',type=int,default=100)
    main(parser.parse_args())
