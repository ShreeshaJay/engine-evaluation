"""Constant-arrival HTTP load; latency starts at intended arrival, not dispatch.

Run on the separate client VM. Queue saturation is an explicit rejection. A
request deadline includes queue delay. Warmup requests are excluded by arrival.
"""
import argparse
import asyncio
import csv
import json
from pathlib import Path
import time
import aiohttp
import numpy as np


async def measure(url, payloads, qps, concurrency, warmup=60, duration=120, deadline=5, queue_factor=2):
    if qps<=0 or concurrency<1 or not payloads:
        raise ValueError('invalid load parameters')
    total=int((warmup+duration)*qps)
    semaphore=asyncio.Semaphore(concurrency)
    pending=set()
    rows=[]
    warmup_counts={}
    def warmup_result(status):
        warmup_counts[status]=warmup_counts.get(status,0)+1
    clock=asyncio.get_running_loop().time
    start=clock()+.1
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=concurrency)) as session:
        async def request(i,scheduled):
            begin=None
            status='timeout'
            returned=0
            try:
                async with asyncio.timeout(max(.000001,deadline-(clock()-scheduled))):
                    async with semaphore:
                        begin=clock()
                        async with session.post(url,json=payloads[i%len(payloads)]) as response:
                            data=await response.read()
                            returned=len(data)
                            status='ok' if response.status==200 else 'http_'+str(response.status)
            except TimeoutError:
                pass
            except aiohttp.ClientError:
                status='transport_error'
            end=clock()
            if i/qps>=warmup:
                rows.append({'arrival':i/qps,'workload':payloads[i%len(payloads)].get('workload','unspecified'),'latency_ms':1000*(end-scheduled),'send_to_complete_ms':1000*(end-begin) if begin is not None else None,'queue_ms':1000*((begin or end)-scheduled),'status':status,'bytes':returned})
            else:
                warmup_result(status)

        for i in range(total):
            scheduled=start+i/qps
            # Some OS timers may wake early. Recheck against the same clock
            # used by asyncio deadlines; never dispatch before intended arrival.
            while scheduled>clock():
                await asyncio.sleep(scheduled-clock())
            if len(pending)>=concurrency*queue_factor:
                if i/qps>=warmup:
                    rows.append({'arrival':i/qps,'workload':payloads[i%len(payloads)].get('workload','unspecified'),'latency_ms':1000*(clock()-scheduled),'send_to_complete_ms':None,'queue_ms':0.,'status':'queue_rejected','bytes':0})
                else:
                    warmup_result('queue_rejected')
                continue
            task=asyncio.create_task(request(i,scheduled))
            pending.add(task)
            task.add_done_callback(pending.discard)
        await asyncio.gather(*pending)
    ok=[r['latency_ms'] for r in rows if r['status']=='ok']
    counts={key:sum(r['status']==key for r in rows) for key in sorted({r['status'] for r in rows})}
    summary={'offered_qps':qps,'concurrency':concurrency,'warmup_seconds':warmup,'measurement_seconds':duration,'deadline_seconds':deadline,'queue_bound':concurrency*queue_factor,'scheduled':len(rows),'status_counts':counts,'success_qps':len(ok)/duration,'error_fraction':1-len(ok)/len(rows) if rows else None,'latency_ms_successes':{f'p{p}':float(np.percentile(ok,p)) if ok else None for p in [50,95,99]},'latency_includes_queue':True,'latency_note':'Success quantiles conditional on success; timeouts/rejections reported separately, never hidden.'}
    summary['warmup_status_counts']=warmup_counts
    summary['warmup_scheduled']=sum(warmup_counts.values())
    summary['warmup_excluded_from_measured_statistics']=True
    return rows,summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--url',required=True)
    parser.add_argument('--payloads',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--qps',type=float,required=True)
    parser.add_argument('--concurrency',type=int,required=True)
    parser.add_argument('--warmup',type=float,default=60)
    parser.add_argument('--duration',type=float,default=120)
    args=parser.parse_args()
    rows,summary=asyncio.run(measure(args.url,json.loads(args.payloads.read_text()),args.qps,args.concurrency,args.warmup,args.duration))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.with_suffix('.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix('.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))
