"""Fetch frozen quality settings from the owned private bucket on the load VM."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
import requests
from cloud_prepare import BUCKET

parser=argparse.ArgumentParser()
parser.add_argument('--engine',required=True)
parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
args=parser.parse_args()
if not BUCKET: raise ValueError("Set ENGINE_EVAL_BUCKET for GCS transfers")
token=requests.get('http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token',headers={'Metadata-Flavor':'Google'},timeout=10).json()['access_token']
headers={'Authorization':'Bearer '+token}
name='checkpoints/server/results/'+args.engine+'-selected.json'
response=requests.get(f'https://storage.googleapis.com/storage/v1/b/{BUCKET}/o/{quote(name,safe="")}',headers=headers,timeout=30)
response.raise_for_status()
metadata=response.json()
data=requests.get(metadata['mediaLink'],headers=headers,timeout=30)
data.raise_for_status()
assert hashlib.sha256(data.content).hexdigest()==metadata['metadata']['sha256']
target=args.root/'results'/(args.engine+'-selected.json')
target.parent.mkdir(exist_ok=True,parents=True)
target.write_bytes(data.content)
print(json.dumps({'engine':args.engine,'selection_downloaded_and_hash_verified':True,'recall_target_met_validation':data.json()['recall_target_met_validation']}))
