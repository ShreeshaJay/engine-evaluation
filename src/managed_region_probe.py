"""Supplementary direct-vector latency, from equal-shaped regional clients.

This is a serial network diagnostic, not an open-loop capacity measurement.
Run the two clients sequentially with no competing study traffic. Both use
the same frozen 300 validation queries, vectors, depth and repetition order.
Each host has a separately admitted meter allocation; do not reuse the main
server's complete budget in an independent SQLite database.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import time

import numpy as np
import pandas as pd
import requests
from serve import create_index


def main(args):
    if not os.environ.get('TURBOPUFFER_API_KEY'):
        raise RuntimeError('Scoped turbopuffer credential is missing; regional probe not started')
    metadata = 'http://metadata.google.internal/computeMetadata/v1/instance/'
    headers = {'Metadata-Flavor': 'Google'}
    actual = {}
    for field in ['zone', 'machine-type']:
        response = requests.get(metadata + field, headers=headers, timeout=10)
        response.raise_for_status()
        actual[field] = response.text.rsplit('/', 1)[-1]
    assert actual['machine-type'] == 'n2-standard-4'
    assert actual['zone'].rsplit('-', 1)[0] == args.region
    frame = pd.read_parquet(args.root / 'inputs/queries.parquet')
    matrix = np.load(args.root / 'embeddings/queries.npy')
    vectors = dict(zip(frame.query_id.astype(str), matrix))
    queries = frame[frame.query_set == 'dev_validate'].sort_values('query_id')
    assert len(queries) == 300
    identifiers = queries.query_id.astype(str).tolist()
    selected = np.stack([vectors[q] for q in identifiers])
    signature = hashlib.sha256(('\n'.join(identifiers)).encode() + selected.tobytes()).hexdigest()
    target = args.root / 'results' / ('turbopuffer-region-' + args.region + '.jsonl')
    target.parent.mkdir(parents=True, exist_ok=True)
    assert not target.exists(), 'Retain an interrupted run and choose a new output root before retrying'
    selection = json.loads((args.root/'results/turbopuffer-selected.json').read_text())
    index = create_index('turbopuffer', args.endpoint, selection['selected_ef_search'])
    rows = []
    with target.open('x') as stream:
        for repeat in range(3):
            for warmup, qids in [(True, identifiers[:20]), (False, identifiers)]:
                for qid in qids:
                    start = time.perf_counter()
                    try:
                        hits = index.vector(vectors[qid], 100)
                        status, error = 'ok', None
                    except Exception as exc:
                        hits = []
                        status, error = 'error', type(exc).__name__
                    row = dict(engine='turbopuffer', region=args.region,
                               hostname=socket.gethostname(), machine_type=actual['machine-type'], zone=actual['zone'],
                               repeat=repeat, query_id=qid, warmup=warmup,
                               latency_ms=1000 * (time.perf_counter() - start),
                               returned=len(hits), status=status, error_type=error,
                               performance=index.last_performance if status == 'ok' else {},
                               utc=datetime.now(timezone.utc).isoformat(), synthetic=False,
                               query_vector_sha256=signature, depth=100,
                               search_configuration=index.params(),
                               scope='serial direct vector diagnostic; excludes common serving wrapper; no retries')
                    stream.write(json.dumps(row) + '\n')
                    stream.flush()
                    rows.append(row)
            print(json.dumps({'region': args.region, 'repeat': repeat, 'completed': True}), flush=True)
    summary = []
    for repeat in range(3):
        measured = [r for r in rows if r['repeat'] == repeat and not r['warmup']]
        good = [r['latency_ms'] for r in measured if r['status'] == 'ok']
        summary.append(dict(region=args.region, repeat=repeat, scheduled=len(measured),
                            successes=len(good), errors=len(measured)-len(good),
                            **dict(zip(['p50_ms', 'p95_ms', 'p99_ms'],
                                       np.quantile(good, [.5, .95, .99]).tolist() if good else [None]*3))))
    pd.DataFrame(summary).to_csv(target.with_suffix('.csv'), index=False)
    target.with_suffix('.json').write_text(json.dumps(dict(
        region=args.region, machine_type=actual['machine-type'], zone=actual['zone'], query_vector_sha256=signature,
        repeats=3, measured_per_repeat=300, warmup_per_repeat=20, search_configuration=index.params(),
        scope='Supplementary serial latency only; no capacity inference or RTT subtraction',
        quantiles_conditioned_on_success=True, results=summary), indent=2) + '\n')
    if any(row['status']!='ok' for row in rows):
        raise RuntimeError('Regional probe recorded request errors; inspect retained outcomes before further work')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/data/engine-evaluation'))
    parser.add_argument('--endpoint', default='https://gcp-us-east4.turbopuffer.com')
    parser.add_argument('--region', choices=['us-central1', 'us-east4'], required=True)
    main(parser.parse_args())
