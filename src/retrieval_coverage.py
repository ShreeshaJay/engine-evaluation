"""Return-list coverage beside judged@10, whose denominator is returned hits."""
import argparse
import json
from pathlib import Path
import pandas as pd
from compare_results import ENGINES
from retrieval_math import fuse


def main(args):
    rows=[]
    for engine in ENGINES:
        branches=args.raw/'results'/(engine+'-branches.jsonl')
        metrics=args.results/(engine+'-quality-per-query.csv')
        selected=args.results/(engine+'-selected.json')
        if not all(p.exists() for p in [branches,metrics,selected]): continue
        settings=json.loads(selected.read_text())
        records={r['query_id']:r for r in map(json.loads,branches.read_text().splitlines())}
        data=pd.read_csv(metrics,dtype={'query_id':str})
        data=data[data['set'].isin(['golden','short'])]
        for entry in data.itertuples(index=False):
            b=records[entry.query_id]
            if entry.mode in {'lexical','vector'}: hits=b[entry.mode]
            else: hits=fuse([b['lexical'],b['vector']],'rrf' if entry.mode=='hybrid_rrf' else 'linear',settings['linear_weight_lexical'])
            rows.append({'engine':engine,'query_id':entry.query_id,'set':entry.set,'mode':entry.mode,'excluded_no_exact':entry.excluded_no_exact,'returned_at_10':min(10,len(hits)),'empty':not hits,'short':len(hits)<10})
    if not rows:
        print(json.dumps({'coverage_rows':0}))
        return
    frame=pd.DataFrame(rows)
    result=frame.groupby(['engine','set','mode']).agg(queries=('query_id','count'),excluded_no_exact=('excluded_no_exact','sum'),empty_queries=('empty','sum'),short_top10_queries=('short','sum'),mean_returned_at_10=('returned_at_10','mean'),minimum_returned_at_10=('returned_at_10','min')).reset_index()
    result['judged_at_10_denominator']='min(10,returned hits); empty result lists score zero'
    result.to_csv(args.results/'retrieval-coverage.csv',index=False)
    print(json.dumps({'coverage_rows':len(result)}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    parser.add_argument('--raw',type=Path,required=True)
    main(parser.parse_args())
