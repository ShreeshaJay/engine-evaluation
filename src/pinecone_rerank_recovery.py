"""Preserve a rejected rerank attempt and close only after exact-prefix recovery.

No model call, pacing change, mutation, or measured-request retry is made here.
The existing benchmark resumes missing queries in a separately logged invocation.
"""
import os
import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import socket
import sqlite3

import pandas as pd


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(phase, root):
    if socket.gethostname() != os.environ.get("ENGINE_EVAL_DEDICATED_HOST"):
        raise RuntimeError("Set ENGINE_EVAL_DEDICATED_HOST to the dedicated evaluation VM hostname")
    results = root/'results'
    output = results/'pinecone-rerank-native.jsonl'
    config = results/'pinecone-rerank-native-config.json'
    proof_path = results/'pinecone-rerank-rate-limit-recovery.json'
    archive = results/'archive/pinecone-rerank-rate-limit-20261206'
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    db = sqlite3.connect(f'file:{root / "managed-meter/usage.sqlite"}?mode=ro', uri=True)
    requests = db.execute("SELECT id,started,status,charged FROM requests WHERE provider='pinecone' AND operation='rerank' ORDER BY id").fetchall()
    db.close()
    failures = [r for r in requests if r[2] != 200]
    assert len(failures) == 1 and failures[0][0] == 528345 and failures[0][2] == 429, 'Inspect any new rejection before continuing'
    if phase == 'before':
        assert not proof_path.exists() and not archive.exists()
        assert len(rows) == 4697 and digest(output) == '9e5959119ec5237ec7914f136c566ad5074afe4fff83b4446152307b03f83fd4'
        assert len(requests) == 4738
        queries = pd.read_parquet(root/'inputs/queries.parquet')
        heldout = queries[queries.query_set.isin(['golden', 'short'])].sample(frac=1, random_state=20261127)
        retained = [r['query_id'] for r in rows if r['repeat'] == 1 and r['depth'] == 50]
        assert retained == list(heldout.query_id.astype(str).iloc[:797])
        failed_query = heldout.iloc[797]
        window, peak = deque(), 0
        for _, started, _, _ in requests:
            while window and started-window[0] >= 60:
                window.popleft()
            window.append(started)
            peak = max(peak, len(window))
        archive.mkdir(parents=True)
        saved = []
        for name in ['pinecone-rerank-native.jsonl', 'pinecone-rerank-native-config.json', 'pinecone-rerank-native-invocations.jsonl', 'pinecone-final.log']:
            source = results/name
            shutil.copyfile(source, archive/name)
            saved.append({'path': name, 'bytes': source.stat().st_size, 'sha256': digest(source)})
        proof = {'complete': False, 'prepared_utc': datetime.now(timezone.utc).isoformat(),
                 'retained_measurements': len(rows), 'original_files': saved,
                 'maximum_meter_starts_in_half_open_60_seconds': peak,
                 'minimum_meter_start_gap_seconds': min(b[1]-a[1] for a,b in zip(requests,requests[1:])),
                 'failed_attempts': [{'request_id': failures[0][0], 'provider_status': 429,
                     'started_utc': datetime.fromtimestamp(failures[0][1],timezone.utc).isoformat(),
                     'query_id': str(failed_query.query_id), 'set': str(failed_query.query_set),
                     'depth': 50, 'repeat': 1, 'reserved_usd': failures[0][3],
                     'latency_ms': None, 'latency_note': 'Original fail-fast loop did not record failed-call duration; do not infer it.',
                     'identity_basis': 'Next deterministic held-out query after the verified 797-row block prefix.'}],
                 'protocol': 'Same model, candidates, source, and 1.1-second pacing; explicit new invocation after rejected call. Existing successful rows are never rerun.',
                 'qualification': 'Successful-call latency is conditional on success. One rejected measured attempt remains separate; one missing query is explicitly reattempted. No failure latency is available. External project activity and provider limiter state are not observed.'}
    else:
        proof = json.loads(proof_path.read_text())
        assert not proof['complete'] and len(rows) == 7800
        assert len({(r['query_id'],r['depth'],r['repeat']) for r in rows}) == 7800
        original = archive/output.name
        assert output.read_bytes().startswith(original.read_bytes())
        for item in proof['original_files']:
            retained = archive/item['path']
            assert retained.stat().st_size == item['bytes'] and digest(retained) == item['sha256']
        assert config.read_bytes() == (archive/config.name).read_bytes()
        successful = sum(r[2] == 200 for r in requests)
        assert successful == 7870, 'Expected 7800 measured calls and 70 warmups across the two invocations'
        failed = proof['failed_attempts'][0]
        assert sum(all(r[k] == failed[k] for k in ['query_id','depth','repeat']) for r in rows) == 1
        proof.update(complete=True, completed_utc=datetime.now(timezone.utc).isoformat(),
                     original_prefix_preserved_byte_exact=True, successful_measured_requests=7800,
                     rejected_measured_requests=1, measured_attempts=7801, successful_warmups=70,
                     total_provider_attempts=len(requests), original_config_preserved=True)
    proof_path.write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps({'phase': phase, 'complete': proof['complete'], 'retained_measurements': len(rows)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['before','after'], required=True)
    parser.add_argument('--root', type=Path, default=Path('/data/engine-evaluation'))
    args = parser.parse_args()
    main(args.phase, args.root)
