"""Preserve study outputs and optional reusable model artifacts in private GCS.

Only explicit experiment subdirectories are eligible. Never visits credentials.
Run on the owned GCP VM using its short-lived metadata service token.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.parse import quote
import requests

import os
BUCKET = os.environ.get('ENGINE_EVAL_BUCKET')


def main(root,role,models):
    if (root/'managed-meter/usage.sqlite').exists():
        from export_managed_usage import main as export_usage
        # Regional clients have independent admitted meters. Keep their
        # backups separate when checkpoint prefixes are merged locally.
        output=root/'results' if role=='server' else root/'results'/(role+'-managed-meter')
        export_usage(root/'managed-meter',output)
    if not BUCKET: raise ValueError('Set ENGINE_EVAL_BUCKET for GCS transfers')
    token=requests.get('http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token',headers={'Metadata-Flavor':'Google'},timeout=10).json()['access_token']
    headers={'Authorization':'Bearer '+token}
    paths=['results','references','references-confirmation']+(['models/cross-encoder'] if models else [])
    manifest=[]
    for subdir in paths:
        for path in sorted((root/subdir).rglob('*')):
            if not path.is_file() or path.suffix in {'.part','.tmp'}:
                continue
            relative=path.relative_to(root).as_posix()
            name=f'checkpoints/{role}/{relative}'
            size=path.stat().st_size
            if size==0:
                # Empty failed-progress files contain no evidence. Zero-byte
                # resumable streams need a special finalization request; skip.
                continue
            # Freeze bytes before hashing: telemetry may append while this
            # runs. The object and its hash must refer to the same snapshot.
            with tempfile.TemporaryFile() as snapshot:
                remaining=size
                with path.open('rb') as source:
                    while remaining:
                        block=source.read(min(1024*1024,remaining))
                        if not block: break
                        snapshot.write(block)
                        remaining-=len(block)
                size=snapshot.tell()
                if path.suffix=='.jsonl' and size:
                    snapshot.seek(max(0,size-1024*1024))
                    tail_start=snapshot.tell()
                    tail=snapshot.read()
                    boundary=tail.rfind(b'\n')
                    if boundary<0:
                        raise RuntimeError('Cannot checkpoint an incomplete JSONL record')
                    size=tail_start+boundary+1
                    snapshot.truncate(size)
                if not size: continue
                snapshot.seek(0)
                digest=hashlib.sha256()
                for chunk in iter(lambda:snapshot.read(1024*1024),b''):
                    digest.update(chunk)
                sha=digest.hexdigest()
                current=requests.get(f'https://storage.googleapis.com/storage/v1/b/{BUCKET}/o/{quote(name,safe="")}',headers=headers,timeout=30)
                if current.ok and current.json().get('metadata',{}).get('sha256')==sha:
                    continue
                if current.status_code not in {200,404}:
                    current.raise_for_status()
                init=requests.post(f'https://storage.googleapis.com/upload/storage/v1/b/{BUCKET}/o',params={'uploadType':'resumable','name':name},headers=headers,json={'metadata':{'sha256':sha}},timeout=30)
                init.raise_for_status()
                snapshot.seek(0)
                response=requests.put(init.headers['Location'],headers={'Content-Length':str(size)},data=snapshot,timeout=300)
                response.raise_for_status()
                manifest.append({'path':relative,'bytes':size,'sha256':sha})
    print(json.dumps({'role':role,'uploaded_files':len(manifest),'uploaded_bytes':sum(x['bytes'] for x in manifest)}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--role',choices=['server','client','near-client'],required=True)
    parser.add_argument('--models',action='store_true')
    args=parser.parse_args()
    main(args.root,args.role,args.models)
