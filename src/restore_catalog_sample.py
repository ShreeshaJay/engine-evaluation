"""Recover the seeded synthetic update subset after an interrupted mutation.

Stop the serving wrapper and any mutation process first. Rewrites the exact
original official records and canonical cached vectors; no model calls.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import numpy as np
from update_benchmark import sample,visibility
from serve import create_index


def main(args):
    if subprocess.run(['systemctl','is-active','--quiet','eng-eval-serving']).returncode==0:
        raise RuntimeError('Stop the serving wrapper before recovery')
    original,vectors=sample(args.root)
    selected=json.loads((args.root/'results'/(args.engine+'-selected.json')).read_text())
    index=create_index(args.engine,args.endpoint,selected['selected_ef_search'])
    for start in range(0,len(original),256):
        index.upsert(original[start:start+256],vectors[start:start+256])
    index.refresh()
    checked=np.random.default_rng(20261126).choice(len(original),30,replace=False)
    for i in checked:
        assert not visibility(index,original[i],vectors[i])['censored']
    output={'engine':args.engine,'utc':datetime.now(timezone.utc).isoformat(),
            'original_documents_rewritten':len(original),'search_verified_sample':len(checked),
            'seed':20261126,'synthetic_workload_recovery':True,'reembedding':False,
            'reason':args.reason,'restored':True}
    (args.root/'results'/(args.engine+'-explicit-restoration.json')).write_text(json.dumps(output,indent=2))
    marker=args.root/'results'/(args.engine+'-update-in-progress.json')
    if marker.exists(): marker.unlink()
    print(json.dumps(output),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--engine',required=True)
    parser.add_argument('--endpoint',required=True)
    parser.add_argument('--reason',required=True)
    main(parser.parse_args())
