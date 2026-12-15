"""Separate-client HTTP wrapper diagnostic with no engine/provider requests."""
import os
import argparse
import asyncio
import csv
import json
from pathlib import Path
import resource
import time
from open_loop import measure


async def main(args):
    output=args.root/'results'/('transport-'+args.engine)
    output.mkdir(exist_ok=True,parents=True)
    signature=dict(engine=args.engine,url=args.url,qps=300,concurrency=128,warmup=10,duration=30,response_padding_bytes=4096)
    manifest=output/'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())==signature, 'Transport calibration configuration changed'
    manifest.write_text(json.dumps(signature,indent=2)+'\n')
    for repeat in range(3):
        target=output/f'repeat-{repeat}.json'
        if target.exists():
            continue
        before=resource.getrusage(resource.RUSAGE_SELF)
        start=time.monotonic()
        rows,result=await measure(args.url,[{'workload':'synthetic_transport','padding':'x'*128}],
                                  qps=300,concurrency=128,warmup=10,duration=30)
        after=resource.getrusage(resource.RUSAGE_SELF)
        result.update(engine=args.engine,repeat=repeat,synthetic=True,
                      response_padding_bytes=4096,engine_requests=0,
                      client_cpu_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,
                      wall_seconds=time.monotonic()-start,
                      scope='HTTP wrapper parsing/threading/serialization plus network and client; not engine latency; do not subtract percentiles')
        with target.with_suffix('.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        target.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--url',default=f'http://{os.environ.get("ENGINE_EVAL_HOST", "127.0.0.1")}:8088/diagnostic-echo')
    parser.add_argument('--engine',required=True)
    asyncio.run(main(parser.parse_args()))
