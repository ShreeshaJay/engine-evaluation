"""Build small dimension tables from verified per-engine artifacts.

Only top-level current results are read; invalid/failed archives stay excluded.
Keep per-run percentiles rather than averaging or pooling latency percentiles.
Missing dimensions are listed explicitly in coverage.csv, never filled with 0.
"""
import argparse
import json
from pathlib import Path
import pandas as pd
from compare_results import ENGINES


def flatten(record,prefix=''):
    output={}
    for name,value in record.items():
        name=prefix+name
        if isinstance(value,dict): output.update(flatten(value,name+'.'))
        elif isinstance(value,list): output[name]=json.dumps(value,separators=(',',':'))
        else: output[name]=value
    return output


def main(args):
    result=args.results
    raw=args.raw/'results'
    def find(name):
        return next((p for p in (result/name,raw/name) if p.exists()),None)
    def csvs(suffix,destination,heldout=False):
        frames=[]
        for engine in ENGINES:
            path=find(engine+suffix)
            if path is not None:
                data=pd.read_csv(path)
                if heldout: data=data[data['set'].isin(['golden','short'])]
                frames.append(data)
        if frames: pd.concat(frames,ignore_index=True).to_csv(result/destination,index=False)
    csvs('-quality.csv','retrieval-quality.csv',True)
    csvs('-recall.csv','approximate-search.csv')
    csvs('-ann-audit.csv','filtering.csv')
    csvs('-filtered-latency.csv','filtered-latency.csv')
    csvs('-facets.csv','faceting.csv')
    freshness=[]
    for engine in ENGINES:
        path=find(engine+'-freshness.csv')
        if path is None: continue
        data=pd.read_csv(path)
        for (operation,repeat),group in data.groupby(['operation','repeat']):
            values=group.write_to_searchable_upper_ms.dropna()
            freshness.append(dict(engine=engine,operation=operation,repeat=repeat,
                probes=len(group),censored=int(group.censored.sum()),synthetic=True,
                p50_observed_upper_ms=float(values.median()) if len(values) else None,
                p95_observed_upper_ms=float(values.quantile(.95)) if len(values) else None,
                first_poll_visible=int(group.first_poll_visible.sum()) if 'first_poll_visible' in group else None,
                median_visibility_bracket_width_ms=float((group.write_to_searchable_upper_ms-group.write_to_searchable_lower_ms).median()) if 'bounds_version' in group and len(values) else None,
                poll_interval_ms=int(group.poll_interval_ms.iloc[0]),
                arrival_protocol=group.arrival_protocol.iloc[0] if 'arrival_protocol' in group else 'legacy serial-immediate diagnostic; replacement pending',
                qualification='Upper-bound quantiles condition on observed visibility; censored probes counted separately. First-positive probes allow visibility before acknowledgment, with lower bound at write request start.'))
    if freshness: pd.DataFrame(freshness).to_csv(result/'freshness.csv',index=False)
    for dimension,folder in [('serving','performance-'),('update-contention','update-load-'),('transport-baseline','transport-')]:
        rows=[]
        for engine in ENGINES:
            for path in sorted((raw/(folder+engine)).glob('*.json')):
                data=json.loads(path.read_text())
                if 'latency_ms_successes' not in data: continue
                row=flatten(data)
                row['artifact']=folder+engine+'/'+path.name
                row['kind']='writes' if path.name.endswith('-writes.json') else 'queries'
                rows.append(row)
        if rows: pd.DataFrame(rows).to_csv(result/(dimension+'.csv'),index=False)
    for dimension,suffix in [('ingest','-ingest.json'),('updates','-updates.json'),('footprint','-footprint.json')]:
        rows=[]
        for engine in ENGINES:
            path=find(engine+suffix)
            if path is None: continue
            data=json.loads(path.read_text())
            for item in (data if isinstance(data,list) else [data]):
                row=flatten({k:v for k,v in item.items() if k not in {'usage','stats','current'}})
                row['artifact']=path.name
                rows.append(row)
        if rows: pd.DataFrame(rows).to_csv(result/(dimension+'.csv'),index=False)
    reranks=[]
    cold=[]
    operations=[]
    for engine in ENGINES:
        preparation_path=find(engine+'-cold-preparation.jsonl')
        preparations={}
        if preparation_path:
            for line in preparation_path.read_text().splitlines():
                item=json.loads(line)
                key=(item['event'],item['cache_state'])
                if key in preparations:
                    raise ValueError('Duplicate cold preparation requires explicit review: '+engine)
                preparations[key]=item
        for location in ['native','client']:
            path=find(f'{engine}-rerank-{location}.csv')
            if path: reranks.append(pd.read_csv(path))
        for suffix in ['-cold.jsonl','-idle.jsonl']:
            path=find(engine+suffix)
            if path:
                for line in path.read_text().splitlines():
                    item=json.loads(line)
                    if suffix=='-cold.jsonl':
                        preparation=preparations.get((item['event'],item['cache_state']))
                        item['preparation_matched']=preparation is not None
                        if preparation:
                            item['restart_to_health_seconds']=preparation['restart_to_health_seconds']
                            item['preparation_scope']=preparation['cold_scope']
                            item['preparation_search_issued']=preparation['search_issued']
                            item['readiness_protocol']=preparation.get('readiness_protocol','original engine-specific readiness')
                            item['preparation_timing_note']='Includes stopping, optional host cache clearing, restarting and readiness polling; precedes the separately timed first query. Readiness semantics differ by engine.'
                    cold.append(flatten(item))
        path=find(engine+'-operations-fixture.json')
        if path:
            data=json.loads(path.read_text())
            for entry in data.get('checks',[]):
                operations.append({'engine':engine,'artifact':path.name,'synthetic':True,'scale':'tiny synthetic capability fixture',**flatten(entry if isinstance(entry,dict) else {'check':entry})})
    if reranks: pd.concat(reranks,ignore_index=True).to_csv(result/'ranking.csv',index=False)
    if cold: pd.DataFrame(cold).to_csv(result/'cold-and-idle.csv',index=False)
    # An amended protocol never erases or pools its original failed attempt.
    original=args.raw/'results/cold-attempts/vespa-container-health-original'
    if (original/'vespa-cold.jsonl').exists():
        prep={x['event']:x for x in map(json.loads,(original/'vespa-cold-preparation.jsonl').read_text().splitlines())}
        attempts=[]
        for item in map(json.loads,(original/'vespa-cold.jsonl').read_text().splitlines()):
            item.update(readiness_protocol='original Vespa query-container-only health',
                        included_in_confirmation=False,
                        restart_to_health_seconds=prep[item['event']]['restart_to_health_seconds'])
            attempts.append(flatten(item))
        pd.DataFrame(attempts).to_csv(result/'cold-original-protocol-attempts.csv',index=False)
    if operations: pd.DataFrame(operations).to_csv(result/'operations.csv',index=False)
    evidence=json.loads((Path(__file__).resolve().parents[1]/'configs/capability-evidence.json').read_text())
    matrix=[]
    for row in evidence['entries']:
        observation=row.get('observation')
        matrix.append({**row,'checked_date':row.get('checked_date',evidence['checked_date']),
                       'observed_artifact_present':bool(observation and (args.results.parent/observation).exists()),
                       'evidence_scope':'Observed fixture plus documentation' if observation and (args.results.parent/observation).exists() else 'Documentation only; not performance evidence'})
    pd.DataFrame(matrix).to_csv(result/'capability-matrix.csv',index=False)
    coverage=[]
    dimensions={'retrieval':'-quality.csv','approximate_search':'-recall.csv','filter_audit':'-ann-audit.csv','facets':'-facets.csv',
                'ingest':'-ingest.json','updates':'-updates.json','freshness':'-freshness.csv','footprint':'-footprint.json','operations':'-operations-fixture.json'}
    for engine in ENGINES:
        for dimension,suffix in dimensions.items():
            coverage.append({'engine':engine,'dimension':dimension,'artifact_present':find(engine+suffix) is not None})
    pd.DataFrame(coverage).to_csv(result/'coverage.csv',index=False)
    print(json.dumps({'dimension_tables_written':True,'coverage':'Artifact presence is not a pass verdict. Inspect correctness flags, repeats and completeness before reporting.'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    parser.add_argument('--raw',type=Path,required=True)
    main(parser.parse_args())
