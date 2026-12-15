"""Check the same HTTP path used by the separate load generator."""
import os
import argparse
import json
from pathlib import Path
import time
import requests
from performance import payloads

parser=argparse.ArgumentParser()
parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
parser.add_argument('--url',default=f'http://{os.environ.get("ENGINE_EVAL_HOST", "127.0.0.1")}:8088/search')
args=parser.parse_args()
report=[]
for name,items in payloads(args.root).items():
    if name=='blend': continue
    start=time.perf_counter()
    response=requests.post(args.url,json=items[0],timeout=120)
    response.raise_for_status()
    result=response.json()
    report.append({'workload':name,'status':response.status_code,'hits':len(result['hits']),'facets':result['facets'] is not None,'seconds':time.perf_counter()-start,'synthetic':result['synthetic']})
print(json.dumps({'serving_contract':report,'performance_claim':False}),flush=True)
