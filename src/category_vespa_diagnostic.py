"""Post-hoc read-only Vespa queries; preserve the frozen category measurements."""
import os
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import socket
import sys
import time

import numpy as np
import pandas as pd
import requests

CODE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(CODE/'src'),str(CODE/'adapters')]
from vespa_adapter import predicate, groups


def main(root,attempt,readiness_seconds):
    if socket.gethostname() != os.environ.get("ENGINE_EVAL_DEDICATED_HOST"):
        raise RuntimeError("Set ENGINE_EVAL_DEDICATED_HOST to the dedicated evaluation VM hostname")
    output=root/'results/vespa-diagnostics'/attempt
    output.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).read_bytes()
    (output/'runner.py').write_bytes(source)
    original=[json.loads(line) for line in (root/'results/vespa/category/measurements.jsonl').read_text().splitlines()]
    candidates=sorted((r for r in original if r['kind']=='filtered_ann' and r.get('short_return',0)),
                      key=lambda r:(-r['short_return'],r['case'],r['query_id']))
    selected=[]
    for row in candidates:
        if row['case'] not in {r['case'] for r in selected}:
            selected.append(row)
        if len(selected)==3:break
    assert len(selected)==3
    contract=json.loads((root/'cases.json').read_text())
    cases={c['name']:c for c in contract['cases']}
    refs=json.loads((root/'references.json').read_text())
    queries=pd.read_parquet(root/'inputs/queries.parquet',columns=['query_id'])
    query_positions={str(q):i for i,q in enumerate(queries.query_id)}
    vectors=np.load(root/'embeddings/queries.npy',mmap_mode='r')
    config=json.loads((root/'results/vespa/category/ingest.json').read_text())['config']
    session=requests.Session()
    deadline=time.monotonic()+840
    def request(body):
        assert time.monotonic()<deadline
        response=session.post('http://127.0.0.1:8080/search/',json=body,timeout=35)
        response.raise_for_status()
        return response.json()
    def counts():
        result=request({'yql':'select product_id from product where true | all(group(category_key) max(32) each(output(count())))',
                        'hits':0,'ranking':'unranked','timeout':'30s'})
        assert not result['root'].get('errors'), json.dumps(result['root']['errors'])[:300]
        assert result['root'].get('coverage',{}).get('coverage')==100, 'Incomplete query coverage during volume replay'
        observed=sorted(groups(result['root']))
        expected=sorted((b['key'],b['doc_count']) for b in refs['synthetic_update_expected']['restore']['category_key']['buckets'])
        assert observed==expected, 'Restored category counts differ'
        return result
    # Health can precede complete replay of a reopened persistent volume. Wait
    # for the exact restored counts before collecting any diagnostic variant.
    readiness=[]
    ready_deadline=time.monotonic()+readiness_seconds
    while True:
        try:
            before_counts=counts()
            break
        except (AssertionError,requests.RequestException) as error:
            readiness.append({'at_utc':datetime.now(timezone.utc).isoformat(),'error':str(error)[:300]})
            (output/'readiness-attempts.json').write_text(json.dumps(readiness,indent=2))
            if time.monotonic()>ready_deadline:raise
            time.sleep(3)
    (output/'counts-before.json').write_text(json.dumps(before_counts,indent=2))
    variants=[('original_before',{}),
              ('filter_first_disabled',{'ranking.matching.filterFirstThreshold':0.0}),
              ('filter_first_exploration_one',{'ranking.matching.filterFirstExploration':1.0}),
              ('exact_filtered',{}),('original_after',{})]
    observations=[]
    for row in selected:
        qid=row['query_id']; case=cases[row['case']]
        expected=refs['topk'][row['case']][contract['query_ids'].index(qid)]
        expected_ids={d for d,_ in expected}
        ordinal=contract['query_ids'].index(qid)
        for variant,params in variants:
            annotation='{totalTargetHits:100,hnsw.exploreAdditionalHits:'+str(config['explore_additional_hits'])
            if variant=='exact_filtered':annotation+=',approximate:false'
            annotation+='}'
            body={'yql':'select product_id from product where ('+annotation+'nearestNeighbor(vector,q)) and ('+predicate(case['filters'])+')',
                  'hits':100,'ranking':'dense','timeout':'30s','presentation.summary':'default',
                  'trace.level':6,'input.query(q)':vectors[query_positions[qid]].tolist(),**params}
            name=f'{len(observations):02d}-{variant}'
            observation={'case':row['case'],'frozen_query_ordinal':ordinal,'variant':variant,
                         'overrides':params,'original_returned':row['returned'],'original_short_return':row['short_return']}
            (output/(name+'-request.json')).write_text(json.dumps(body))
            try:
                result=request(body)
                (output/(name+'-response.json')).write_text(json.dumps(result,indent=2))
                tree=result['root']
                ids=[hit['fields']['product_id'] for hit in tree.get('children',[])]
                observation.update(returned=len(ids),duplicates=len(ids)-len(set(ids)),
                                   recall_at_100=len(set(ids)&expected_ids)/len(expected_ids),
                                   coverage=tree.get('coverage'),errors=tree.get('errors',[]))
            except Exception as error:
                observation['error']=str(error)[:300]
            observations.append(observation)
            print(json.dumps(observation),flush=True)
    (output/'counts-after.json').write_text(json.dumps(counts(),indent=2))
    result={'completed':True,'post_hoc':True,'not_a_latency_benchmark':True,
            'attempt':attempt,'readiness_deadline_seconds':readiness_seconds,
            'selection':'Three largest short returns from distinct cases, ties by case then query ID; selected after outcomes.',
            'state':'Restored category volume reopened; no product writes. Original category counts checked before and after.',
            'driver_difference':'Direct read-only HTTP with trace level 6 and 30-second server deadline; no comparison to frozen request latency.',
            'source_sha256':hashlib.sha256(source).hexdigest(),'config':config,
            'references_sha256':hashlib.sha256((root/'references.json').read_bytes()).hexdigest(),
            'observations':observations,'completed_utc':datetime.now(timezone.utc).isoformat()}
    (output/'diagnostic.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--attempt',choices=['short-return-v1','short-return-v2'],default='short-return-v1')
    parser.add_argument('--readiness-seconds',type=int,choices=[180,600],default=180)
    args=parser.parse_args()
    main(args.root,args.attempt,args.readiness_seconds)
