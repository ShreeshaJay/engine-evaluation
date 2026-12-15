"""Separate-client query load during explicitly synthetic metadata updates.

Both streams are open loop. Native acknowledgements and serving-side mirror
propagation are inside the write API latency. Each rate has three 60+120s runs.
"""
import os
import argparse
import asyncio
import csv
import json
from pathlib import Path
import time
import aiohttp
import numpy as np
import pandas as pd
from facet_fields import synthetic_attributes
from open_loop import measure
from performance import payloads


async def main(args):
    root=args.root
    out=root/'results'/('update-load-'+args.engine)
    out.mkdir(parents=True,exist_ok=True)
    frame=pd.concat([pd.read_parquet(p) for p in sorted((root/'inputs').glob('corpus-*.parquet'))],ignore_index=True)
    rng=np.random.default_rng(20261126)
    chosen=np.sort(rng.choice(len(frame),10000,replace=False))
    columns=['id','color','color_practical','synthetic_value','synthetic_in_stock']
    selected=frame.iloc[chosen][columns]
    original=selected.astype(object).where(pd.notna(selected),None).to_dict('records')
    del frame,selected
    blend=payloads(root)['blend']
    selection=json.loads((root/'results'/(args.engine+'-selected.json')).read_text())
    for item in blend:
        item.update(fusion='linear',weight=selection['linear_weight_lexical'])
    query_id=blend[0]['query_id']
    write_url=args.url.removesuffix('/search')+'/patch'
    async def restore():
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=150)) as session:
            async with session.post(args.url.removesuffix('/search')+'/drain',json={}) as response:
                response.raise_for_status()
                assert (await response.json())['quiescent']
            for offset in range(0,len(original),256):
                for attempt in range(6):
                    async with session.post(write_url,json={'patches':original[offset:offset+256]}) as response:
                        result=await response.json()
                        if response.status==200:
                            break
                        if args.engine!='pinecone' or result.get('provider_status') not in {429,503} or attempt==5:
                            response.raise_for_status()
                        delay=min(30,max(2**attempt,float(result.get('retry_after',0))))
                        with (out/'restoration-retries.jsonl').open('a') as log:
                            log.write(json.dumps({'batch_offset':offset,'attempt':attempt+1,'provider_status':result['provider_status'],'delay_seconds':delay,'scope':'untimed idempotent restoration only','at_unix':time.time()})+'\n')
                    await asyncio.sleep(delay)
            # Query the engine's filtered search path, not a real-time document GET.
            for position in rng.choice(len(original),30,replace=False):
                row=original[position]
                filters={'synthetic_value':{'gte':row['synthetic_value'],'lte':row['synthetic_value']},'synthetic_in_stock':row['synthetic_in_stock']}
                if row['color'] is not None:
                    filters['color']=[row['color']]
                start=time.monotonic()
                while True:
                    async with session.post(args.url,json={'query_id':query_id,'mode':'vector','filters':filters,'depth':100,'k':100}) as response:
                        response.raise_for_status()
                        data=await response.json()
                    if row['id'] in {d for d,s in data['hits']}:
                        break
                    if time.monotonic()-start>60:
                        raise RuntimeError('Restoration search visibility timed out')
                    await asyncio.sleep(.1)
    def save(stem,rows,summary):
        with (out/(stem+'.csv')).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (out/(stem+'.json')).write_text(json.dumps(summary,indent=2))
    await restore()
    try:
        for update_rate in [10,100]:
            for repeat in range(3):
                stem=f'u{update_rate}-r{repeat}'
                if (out/(stem+'-queries.json')).exists() and (out/(stem+'-writes.json')).exists():
                    continue
                changes=[]
                for i in range(180*update_rate):
                    row=original[i%len(original)]
                    revision=1000+repeat*10+i//len(original)
                    patch={'id':row['id'],**synthetic_attributes(row['id'],revision),'color':f'__eng_synthetic_stream_{revision}__','color_practical':'other:'}
                    changes.append({'patches':[patch],'workload':'synthetic_partial_update'})
                started_unix=time.time()
                queries,writes=await asyncio.gather(measure(args.url,blend,10,128),measure(write_url,changes,update_rate,16))
                ended_unix=time.time()
                for kind,(rows,summary) in [('queries',queries),('writes',writes)]:
                    summary.update(started_unix=started_unix,ended_unix=ended_unix)
                    summary.update(engine=args.engine,repeat=repeat,update_offered_per_second=update_rate,query_offered_qps=10,synthetic=True,workload='declared blend during synthetic partial updates',vector_reembedding=False,write_location='engine then external facet mirror when required')
                    save(stem+'-'+kind,rows,summary)
                    print(json.dumps({'kind':kind,**summary}),flush=True)
                await restore()
    finally:
        await restore()
    (out/'restored.json').write_text(json.dumps({'acknowledged_restoration':10000,'search_verified_sample':30,'synthetic':True}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--engine',required=True)
    parser.add_argument('--url',default=f'http://{os.environ.get("ENGINE_EVAL_HOST", "127.0.0.1")}:8088/search')
    asyncio.run(main(parser.parse_args()))
