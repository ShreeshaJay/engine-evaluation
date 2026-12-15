"""List-price scenarios from complete repeated serving results and metered units.

Scaling arithmetic is not a capacity experiment. Missing measurements are not
zero cost. Provider charges use reported units; admission reservations stay in
the separate budget ledger. Query encoding, operations staff and TLS are outside
the measured pipeline and explicitly excluded from the scenarios.
"""
import argparse
import json
import math
from pathlib import Path
import sqlite3
import pandas as pd
from compare_results import ENGINES
from serving_objective import passes_serving_objective


def sustainable(points):
    """Require all three repeats, common blend/concurrency and recall gate."""
    rates={}
    for point in points:
        if point.get('phase')!='measured' or point.get('workload')!='blend' or point.get('concurrency')!=128:
            continue
        rates.setdefault(point['offered_qps'],[]).append(point)
    valid=[]
    for rate,group in rates.items():
        if len(group)!=3 or {r['repeat'] for r in group}!={0,1,2}: continue
        if all(r.get('recall_target_met_validation') and passes_serving_objective(r) for r in group):
            valid.append(rate)
    return max(valid) if valid else None


def unit_cost(provider,usage,prices,operation):
    """Return usage charge and egress bytes, excluding plan minimum/storage."""
    if provider=='pinecone':
        field='write_units' if operation=='write' else 'read_units'
        if field not in usage: raise ValueError('Missing provider units: '+field)
        price=prices['write_per_million_wu' if operation=='write' else 'read_per_million_ru']
        return usage[field]*price/1e6,usage.get('egress_bytes',0)
    query=usage.get('query',{}) if operation=='write' else usage
    amount=0
    if operation=='write':
        raw=usage['billable_logical_bytes_written']
        discount=min(.5,max(0,.2*(math.log10(max(raw,1)/1000)-1)))
        amount=max(10000,raw)*(1-discount)*prices['write_gb_upper']/1e9
    elif 'billable_logical_bytes_queried' not in query:
        raise ValueError('Missing turbopuffer query billing')
    amount+=query.get('billable_logical_bytes_queried',0)*prices['query_pb_upper']/1e15
    amount+=query.get('billable_logical_bytes_returned',0)*prices['returned_gb']/1e9
    return amount,0  # Returned bytes are already charged above, not twice.


def measured_unit_cost(db,engine,points,prices,operation='query'):
    cost=egress=requests=0
    for point in points:
        if 'started_unix' not in point or 'ended_unix' not in point:
            raise ValueError('No accounting window in serving measurement')
        # A client timeout does not cancel server-side branches. Such work may
        # finish outside this window and contaminate the next one. Do not price
        # a supposedly complete request from partial asynchronous accounting.
        for field, expected in [('status_counts', point.get('scheduled')),
                                ('warmup_status_counts', point.get('warmup_scheduled'))]:
            counts = point.get(field)
            if not counts or expected is None or sum(counts.values()) != expected:
                raise ValueError('Complete client arrival accounting required for usage pricing')
            if any(count for status, count in counts.items() if status != 'ok'):
                raise ValueError('Client failures or rejections make this usage window incomplete; pricing withheld')
        records=db.execute('SELECT operation,status,usage FROM requests WHERE provider=? AND started>=? AND started<=?',(engine,point['started_unix'],point['ended_unix'])).fetchall()
        accepted={'search','query'} if operation=='query' else {'write','update'}
        selected=[row for row in records if row[0] in accepted]
        if not selected: raise ValueError('No provider requests matched the measurement window')
        for _,status,usage in selected:
            if status not in {200,201,202,204}: raise ValueError('Incomplete/failed provider accounting window; inspect before costing')
            charged,returned=unit_cost(engine,json.loads(usage),prices,operation)
            cost+=charged
            egress+=returned
        requests+=point.get('scheduled_including_warmup',int((point['warmup_seconds']+point['measurement_seconds'])*point['offered_qps']))
    return cost/requests,egress/requests


def main(args):
    prices_path = args.results.parent / 'configs/prices.json'
    if not prices_path.is_file():
        prices_path = Path(__file__).resolve().parents[1] / 'configs/prices.json'
    prices=json.loads(prices_path.read_text())
    gcp=prices['gcp']
    hours=730
    seconds=hours*3600
    machine_month=hours*(gcp['n2_standard_8_per_hour']+250*gcp['pd_ssd_gib_hour']+gcp['external_ipv4_per_hour'])
    rows=[]
    missing=[]
    meter=args.raw/'results/managed-usage-backup.sqlite'
    db=sqlite3.connect('file:'+meter.as_posix()+'?mode=ro',uri=True) if meter.exists() else None
    for engine in ENGINES:
        folder=args.raw/'results'/('performance-'+engine)
        points=[json.loads(p.read_text()) for p in folder.glob('*.json') if p.name!='manifest.json']
        capacity=sustainable(points)
        managed=engine in {'pinecone','turbopuffer'}
        complete=[p for p in points if p.get('phase')=='measured' and p.get('workload')=='blend' and p.get('concurrency')==128 and p.get('offered_qps')==10]
        has_baseline=len(complete)==3 and {p['repeat'] for p in complete}=={0,1,2}
        managed_cost_only=managed and capacity is None and has_baseline
        if capacity is None and not managed_cost_only:
            status='unmeasured_or_incomplete'
            if has_baseline:
                status='measured_recall_gate_failed' if any(p.get('recall_target_met_validation') is False for p in complete) else 'measured_latency_or_error_gate_failed'
            missing.append({'engine':engine,'measurement_status':status,'reason':'No complete three-repeat passing blend rate at c128 and target recall'})
            continue
        common={'engine':engine,'hours_per_month':hours,'measured_passing_qps':capacity,'latency_objective':'p95 <=200 ms and errors <=1%, all three repeats','workload':'10% lexical,20% vector,30% hybrid,25% synthetic filtered hybrid,15% synthetic filtered hybrid+facets','synthetic':True,'updates_per_second':0,'reranking':False,'price_date':prices['checked_date'],'exclusions':'Query encoding, taxes, staff, load balancer and frontend-to-user egress; no HA throughput or latency measured'}
        if engine not in {'pinecone','turbopuffer'}:
            failed_rates=[]
            for tested in sorted({p.get('offered_qps') for p in points if p.get('offered_qps',0)>capacity}):
                repeated=[p for p in points if p.get('phase')=='measured' and p.get('workload')=='blend' and p.get('concurrency')==128 and p.get('offered_qps')==tested]
                if len(repeated)==3 and all(not passes_serving_objective(p) for p in repeated): failed_rates.append(tested)
            common['first_three_repeat_failing_qps']=min(failed_rates) if failed_rates else None
            common['coarse_grid_warning']='The maximum sustainable rate between tested passing/failing points is unknown; estimated host count can be substantially conservative.'
            for rate in [100,300,500]:
                nodes=math.ceil(rate/capacity)
                for scenario,multiplier in [('replicated_read_capacity',1),('two_pool_failover',2)]:
                    rows.append({**common,'scenario':scenario,'offered_qps':rate,'monthly_queries':rate*seconds,'nodes':nodes*multiplier,'monthly_usd':machine_month*nodes*multiplier,'infrastructure_usd':machine_month*nodes*multiplier,'service_usage_usd':0,'formula':'ceil(target QPS / largest three-repeat passing QPS) * pool multiplier * 730 * (n2-standard-8 + 250 GiB pd-ssd + IPv4)','capacity_qualification':'Unvalidated linear scale-out of complete read replicas, each with the full catalog and same sidecars. Largest tested passing rate is a conservative observed point, not maximum capacity. Two-pool case duplicates all capacity for failover; replication traffic/load balancing not priced.','sources':' | '.join(gcp['sources'])})
            continue
        if db is None:
            missing.append({'engine':engine,'reason':'Consistent managed usage backup missing'})
            continue
        group=complete if managed_cost_only else [p for p in points if p.get('phase')=='measured' and p.get('workload')=='blend' and p.get('concurrency')==128 and p.get('offered_qps')==capacity]
        try: per_query,egress_per_query=measured_unit_cost(db,engine,group,prices[engine])
        except (ValueError,KeyError) as exc:
            missing.append({'engine':engine,'reason':str(exc)})
            continue
        path=next((p for p in [args.results/(engine+'-ingest.json'),args.raw/'results'/(engine+'-ingest.json')] if p.exists()),None)
        if path is None: raise ValueError('Managed namespace storage evidence missing')
        ingest=json.loads(path.read_text())
        storage_bytes=ingest.get('managed_readiness',ingest.get('readiness',{})).get('reported_bytes')
        if storage_bytes is None:
            missing.append({'engine':engine,'reason':'Provider-reported namespace bytes missing from ingest artifact'})
            continue
        p=prices[engine]
        storage=storage_bytes/1e9*p.get('storage_gb_month',p.get('storage_gb_month_upper'))
        for rate in [100,300,500]:
            monthly_queries=rate*seconds
            egress=max(0,monthly_queries*egress_per_query/1e9-p.get('included_monthly_egress_gb',0))*p.get('egress_gb',0)
            service=max(p['monthly_minimum'],storage+per_query*monthly_queries+egress)
            clients=math.ceil(rate/capacity) if capacity else 1
            qualification='Managed service capacity is unvalidated at target QPS. Complete serving hosts, including exact facet mirrors where required, scale arithmetically from the observed end-to-end passing rate; this may overprovision client compute. API quotas, cache and shared service saturation may prevent linear scaling.'
            if managed_cost_only:
                qualification='No measured rate met the latency/recall gate. This is usage pricing plus one serving-host lower bound, not a capacity-feasible estimate. Actual client capacity/cost is unknown.'
            rows.append({**common,'scenario':'managed_usage_host_lower_bound' if managed_cost_only else 'managed_usage_plus_serving_hosts','offered_qps':rate,'monthly_queries':monthly_queries,'nodes':clients,'monthly_usd':service+clients*machine_month,'infrastructure_usd':clients*machine_month,'service_usage_usd':service,'per_query_usage_usd':per_query,'storage_gb':storage_bytes/1e9,'provider_egress_usd':egress,'formula':'max(plan minimum, reported storage * rate + measured usage/query * monthly queries + egress) + serving-host count * monthly host cost','capacity_qualification':qualification,'sources':' | '.join(p.get('sources',[p.get('source','')]))})
    if rows: pd.DataFrame(rows).to_csv(args.results/'monthly-cost.csv',index=False)
    (args.results/'cost-coverage.json').write_text(json.dumps({'missing':missing,'status':'Scenario arithmetic only; not a production quote or capacity claim'},indent=2))
    print(json.dumps({'scenarios':len(rows),'engines_without_scenario':len(missing)}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    parser.add_argument('--raw',type=Path,required=True)
    main(parser.parse_args())
