"""CPU VM preparation and authenticated downloads into its ephemeral disk."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import requests
import pandas as pd

import os
BUCKET = os.environ.get('ENGINE_EVAL_BUCKET')


def download(prefix, root):
    if not BUCKET: raise ValueError('Set ENGINE_EVAL_BUCKET for GCS transfers')
    token = requests.get('http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token', headers={'Metadata-Flavor':'Google'}, timeout=10).json()['access_token']
    headers = {'Authorization':'Bearer '+token}
    response = requests.get(f'https://storage.googleapis.com/storage/v1/b/{BUCKET}/o', params={'prefix':prefix},headers=headers,timeout=30)
    response.raise_for_status()
    for item in response.json().get('items',[]):
        name = item['name']
        target = root / name
        if not target.resolve().is_relative_to(root.resolve()):
            raise ValueError('unsafe object path')
        expected = item.get('metadata', {}).get('sha256')
        if not expected:
            raise ValueError('Cloud artifact lacks SHA-256 metadata; verify and stamp inputs before preparation')
        if target.exists() and target.stat().st_size == int(item['size']):
            digest = hashlib.sha256()
            with target.open('rb') as existing:
                for chunk in iter(lambda: existing.read(1024*1024), b''):
                    digest.update(chunk)
            if digest.hexdigest() == expected:
                continue
        target.parent.mkdir(parents=True,exist_ok=True)
        r = requests.get(item['mediaLink'],headers=headers,stream=True,timeout=120)
        r.raise_for_status()
        temporary = target.with_suffix(target.suffix+'.part')
        with temporary.open('wb') as stream:
            digest=hashlib.sha256()
            for chunk in r.iter_content(1024*1024):
                stream.write(chunk)
                digest.update(chunk)
        assert temporary.stat().st_size == int(item['size'])
        assert digest.hexdigest()==expected
        temporary.replace(target)
        print(json.dumps({'downloaded':name,'bytes':int(item['size'])}),flush=True)


def bm25(root):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from msearch.retrievers.bm25 import BM25Config, BM25Retriever
    target = root/'bm25'
    if (target/'msearch.json').exists():
        print('BM25 already built')
        return
    start = time.monotonic()
    frame = pd.concat([pd.read_parquet(p,columns=['id','text']) for p in sorted((root/'inputs').glob('corpus-*.parquet'))],ignore_index=True)
    assert len(frame) == 1215854 and frame.id.is_unique
    config = BM25Config(fields=('text',),k1=1.2,b=.75,stopwords=None,splitter=r'(?u)\b\w+\b')
    model = BM25Retriever.from_texts(frame.id.tolist(),frame.text.tolist(),config,show_progress=False)
    model.save(target)
    result = {'operation':'external_bm25_build','seconds':time.monotonic()-start,'config':model.config()}
    (root/'bm25-build.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['inputs','embeddings','bm25','query-inputs','query-vectors'])
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    args=parser.parse_args()
    if args.action == 'bm25':
        bm25(args.root)
    elif args.action == 'query-inputs':
        download('inputs/queries.parquet', args.root)
    elif args.action == 'query-vectors':
        download('embeddings/queries.npy', args.root)
    else:
        download(args.action+'/',args.root)
