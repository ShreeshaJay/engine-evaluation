"""Separate-client open-loop screening and three-run serving measurements.

One common 10 QPS point for all workloads and 8/32/128 concurrency for the
blend. Rate screens bracket saturation; only repeated points are headline data.
The native service and optional sidecars must already run on the serving VM.
"""
import os
import argparse
import asyncio
import csv
import hashlib
import json
from pathlib import Path
import resource
import time
import aiohttp
import numpy as np
import pandas as pd
from open_loop import measure
from serving_objective import passes_serving_objective


def payloads(root):
    queries=pd.read_parquet(root/'inputs/queries.parquet')
    ids=queries[queries.query_set=='dev_validate'].query_id.astype(str).tolist()
    rng=np.random.default_rng(20261126)
    rng.shuffle(ids)
    workloads={}
    for name in ['lexical','vector','hybrid','filtered_hybrid','filtered_hybrid_facets']:
        items=[]
        for i,qid in enumerate(ids):
            p={'query_id':qid,'mode':name if name in {'lexical','vector'} else 'hybrid','depth':100,'workload':name}
            if name.startswith('filtered'):
                p['filters']={'synthetic_value':{'gte':0,'lt':[100,1000,10000,50000][i%4]}}
            if name.endswith('facets'):
                p.update(facets=True,practical=True)
            items.append(p)
        workloads[name]=items
    blend=[]
    choices=['lexical']*2+['vector']*4+['hybrid']*6+['filtered_hybrid']*5+['filtered_hybrid_facets']*3
    # Exact declared proportions in each 20-arrival block, shuffled once.
    for offset in range(0,600,20):
        order=list(choices)
        rng.shuffle(order)
        blend.extend(workloads[name][(offset+i)%len(ids)] for i,name in enumerate(order))
    workloads['blend']=blend
    return workloads


async def main(args):
    destination=args.root/'results'/('performance-'+args.engine)
    destination.mkdir(parents=True,exist_ok=True)
    workloads=payloads(args.root)
    signature={'engine':args.engine,'url':args.url,'payload_sha256':hashlib.sha256(json.dumps(workloads,sort_keys=True).encode()).hexdigest(),'warmup':60,'duration':120,'seed':20261126,'protocol':'screen-128; common10; bracket; v2; search-and-write-quiescence-between-points'}
    selection_path=args.root/'results'/(args.engine+'-selected.json')
    if not selection_path.exists():
        raise RuntimeError('Copy frozen ANN/fusion selection to the client before load testing')
    selection=json.loads(selection_path.read_text())
    for items in workloads.values():
        for item in items:
            item.update(fusion='linear',weight=selection['linear_weight_lexical'])
    signature['payload_sha256']=hashlib.sha256(json.dumps(workloads,sort_keys=True).encode()).hexdigest()
    signature['fusion']='dev-selected normalized linear'
    signature['quality_selection']=selection
    manifest=destination/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=signature:
        raise RuntimeError('Performance configuration changed; preserve old runs separately')
    manifest.write_text(json.dumps(signature,indent=2))
    scheduled=0
    for p in destination.glob('*.json'):
        if p.name!='manifest.json':
            scheduled+=json.loads(p.read_text()).get('scheduled_including_warmup',0)

    async def run(workload,qps,concurrency,repeat,phase):
        nonlocal scheduled
        stem=f'{phase}-{workload}-q{qps}-c{concurrency}-r{repeat}'
        target=destination/(stem+'.json')
        if target.exists():
            return json.loads(target.read_text())
        admitted=180*qps
        # Conservative full requests incl warmup. Managed branches/facets require
        # a lower cap computed from metered pilot usage before invoking this tool.
        if scheduled+admitted>args.max_requests:
            raise RuntimeError('Admitted request cap reached; re-estimate costs before continuing')
        async def quiesce():
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=150)) as session:
                async with session.post(args.url.removesuffix('/search')+'/drain',json={}) as response:
                    response.raise_for_status()
                    state=await response.json()
                    assert state.get('active_searches')==0 and state.get('active_writes')==0 and state.get('quiescent'), 'Server lacks search/write quiescence protocol'
        await quiesce()
        before=resource.getrusage(resource.RUSAGE_SELF)
        begin=time.monotonic()
        started_unix=time.time()
        rows,result=await measure(args.url,workloads[workload],qps,concurrency)
        ended_unix=time.time()
        after=resource.getrusage(resource.RUSAGE_SELF)
        result.update(engine=args.engine,workload=workload,repeat=repeat,phase=phase,synthetic=workload.startswith('filtered') or workload=='blend',scheduled_including_warmup=admitted,client_cpu_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,wall_seconds=time.monotonic()-begin,client_max_rss_kib=after.ru_maxrss)
        result['recall_target_met_validation']=selection['recall_target_met_validation']
        result['p99_low_precision']=result['scheduled']<10000
        result.update(started_unix=started_unix,ended_unix=ended_unix,
                      accounting_window='Includes warmup and completion of the final requests; provider meter timestamps use the serving host clock.')
        with (destination/(stem+'.csv')).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        target.write_text(json.dumps(result,indent=2))
        scheduled+=admitted
        print(json.dumps(result),flush=True)
        # The result is preserved before draining so a failed drain never erases
        # the attempted point. No later point starts over outstanding backend work.
        await quiesce()
        return result

    last_good=10
    first_bad=None
    for rate in [10,50,100,200,300]:
        s=await run('blend',rate,128,0,'screen')
        if passes_serving_objective(s):
            last_good=rate
        else:
            first_bad=rate
            break
    for repeat in range(3):
        for workload in workloads:
            await run(workload,10,128,repeat,'measured')
        for concurrency in [8,32]:
            await run('blend',10,concurrency,repeat,'measured')
        for rate in sorted({last_good,first_bad}-{None,10}):
            await run('blend',rate,128,repeat,'measured')
    print(json.dumps({'engine':args.engine,'complete':True,'scheduled_including_warmup':scheduled}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--engine',required=True)
    parser.add_argument('--url',default=f'http://{os.environ.get("ENGINE_EVAL_HOST", "127.0.0.1")}:8088/search')
    parser.add_argument('--max-requests',type=int,default=500000)
    asyncio.run(main(parser.parse_args()))
