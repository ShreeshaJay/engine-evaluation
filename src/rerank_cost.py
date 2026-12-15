"""Incremental rerank-stage cost per 1,000 queries, with explicit allocation.

CPU amounts allocate the entire benchmark VM to elapsed serial stage time.
They are not marginal invoices or a demonstrated concurrent serving cost.
Turbopuffer does not expose token counts in the observed API response: retain
a clearly labelled UTF-8-byte token upper estimate instead of invented usage.
"""
import argparse
import json
from pathlib import Path
import pandas as pd
from compare_results import ENGINES
from cost_scenarios import unit_cost


def main(args):
    prices_path = args.results.parent / 'configs/prices.json'
    if not prices_path.is_file():
        prices_path = Path(__file__).resolve().parents[1] / 'configs/prices.json'
    prices=json.loads(prices_path.read_text())
    g=prices['gcp']
    hourly=g['n2_standard_8_per_hour']+250*g['pd_ssd_gib_hour']+g['external_ipv4_per_hour']
    rows=[]
    for engine in ENGINES:
        for location in ['native','client']:
            path=args.raw/'results'/f'{engine}-rerank-{location}.jsonl'
            if not path.exists(): continue
            records=[json.loads(line) for line in path.read_text().splitlines()]
            if len(records)!=7800 or len({(r['query_id'],r['depth'],r['repeat']) for r in records})!=7800: continue
            recovery_path=args.raw/'results'/f'{engine}-rerank-rate-limit-recovery.json'
            recovery=json.loads(recovery_path.read_text()) if recovery_path.exists() else None
            if recovery is not None:
                assert recovery['complete'] and recovery['original_prefix_preserved_byte_exact']
            failures=recovery['failed_attempts'] if recovery else []
            for r in records:
                r['host_time_allocation_usd']=(r['added_ms']+r.get('admission_wait_ms',0))/3_600_000*hourly
                usage=r.get('provider_usage',[])
                if engine=='pinecone' and location=='native':
                    assert usage and all('rerank_units' in u for u in usage)
                    r['model_usd']=sum(u['rerank_units'] for u in usage)*prices[engine]['bge_rerank_per_thousand_requests']/1000
                    r['database_read_usd']=0
                    r['basis']='Reported rerank units plus client-host API time and measured quota-admission wait; excludes first-stage search, warmup, checkpoint overhead and plan/storage floor'
                    matching=[f for f in failures if all(f[k]==r[k] for k in ['query_id','depth','repeat'])]
                    r['model_usd']+=sum(f['reserved_usd'] for f in matching)
                    r['rejected_prior_attempts']=len(matching)
                    if recovery:
                        r['basis']+='; includes conservative reservation for the explicit prior rejection, allocated to its query; failed-call duration was not captured, so its host-time allocation is unavailable; successful-call latency is conditional on success'
                elif engine=='turbopuffer' and location=='native':
                    assert usage
                    # Provider tokenization/framing is not exposed. UTF-8 byte
                    # length plus 256 framing tokens per candidate is a budget
                    # estimate, explicitly not a measured billing token count.
                    bound=r['input_utf8_bytes_with_repeated_query']+256*r['depth']
                    r['model_usd']=bound*prices[engine]['rerank_lite_million_input_tokens']/1e6
                    r['database_read_usd']=sum(unit_cost(engine,u,prices[engine],'query')[0] for u in usage)
                    r['basis']='Estimated token upper allowance (one token/UTF-8 byte + 256/candidate framing), reported database query bytes, full client-host time; invoice reconciliation pending'
                else:
                    r['model_usd']=0
                    r['database_read_usd']=0
                    r['basis']='Whole benchmark CPU VM allocated to elapsed serial stage time; not marginal cost or demonstrated concurrent capacity'
            frame=pd.DataFrame(records)
            for (query_set,depth,repeat),group in frame.groupby(['set','depth','repeat']):
                host=1000*group.host_time_allocation_usd.mean()
                model=1000*group.model_usd.mean()
                read=1000*group.database_read_usd.mean()
                rows.append({'engine':engine,'location':location,'physical_location':group.physical_location.iloc[0],'model':group.model.iloc[0],'set':query_set,'depth':depth,'repeat':repeat,'queries':len(group),'rejected_prior_attempts':int(group.rejected_prior_attempts.sum()) if 'rejected_prior_attempts' in group else 0,'per_thousand_usd':host+model+read,'host_time_allocation_per_thousand_usd':host,'model_per_thousand_usd':model,'database_read_per_thousand_usd':read,'cost_basis':group.basis.iloc[0],'price_date':prices['checked_date']})
    if rows: pd.DataFrame(rows).to_csv(args.results/'rerank-cost.csv',index=False)
    print(json.dumps({'rerank_cost_rows':len(rows)}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    parser.add_argument('--raw',type=Path,required=True)
    main(parser.parse_args())
