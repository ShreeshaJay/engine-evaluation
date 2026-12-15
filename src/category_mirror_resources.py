"""Complete the planned shared facet-mirror resource check on the idle cloud VM."""
import os
import argparse
import gc
import hashlib
import json
from pathlib import Path
import resource
import socket
import subprocess
import sys
import time

import pandas as pd
import pyarrow.parquet as pq

from facet_reference import FacetReference


def rss_bytes():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            return int(line.split()[1])*1024
    raise RuntimeError('RSS unavailable')


def main(root, phase):
    if socket.gethostname() != os.environ.get("ENGINE_EVAL_DEDICATED_HOST"):
        raise RuntimeError("Set ENGINE_EVAL_DEDICATED_HOST to the dedicated evaluation VM hostname")
    assert subprocess.run(['systemctl', 'is-active', '--quiet', 'cat-queue']).returncode != 0
    assert not subprocess.check_output(['docker', 'ps', '-q']).strip()
    assert subprocess.run(['systemctl', 'is-active', '--quiet', 'eng-eval-k3s']).returncode != 0
    for runtime in ['weaviate-baseline', 'weaviate-category']:
        verifier = root / 'runtime' / runtime / 'src/verify_kubernetes_stopped.py'
        if verifier.exists():
            subprocess.run([sys.executable, '-B', str(verifier)], check=True)
    output = root / 'results/facet-mirror-resources' / (phase+'.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    assert not output.exists(), 'Preserve previous observation'
    shards = sorted((root/'inputs').glob('corpus-*.parquet'))
    # Exclude category columns at read time for the baseline. Loading and then
    # dropping them could retain their allocations in the process RSS.
    columns = [name for name in pq.read_schema(shards[0]).names
               if phase=='category' or name not in {'category','category_key'}]
    frames = [pd.read_parquet(p,columns=columns) for p in shards]
    frame = pd.concat(frames, ignore_index=True)
    del frames
    gc.collect()
    before = rss_bytes()
    start = time.perf_counter()
    mirror = FacetReference(frame)
    factor_seconds = time.perf_counter()-start
    start = time.perf_counter()
    mirror.build_lexical()
    lexical_seconds = time.perf_counter()-start
    built = rss_bytes()
    # Same-value synthetic numeric patch initializes the lazy ID lookup in both
    # variants. It changes no category assignment or source data.
    start = time.perf_counter()
    mirror.apply_patches([{'id':str(frame.id.iloc[0]), 'synthetic_value':int(frame.synthetic_value.iloc[0])}])
    lazy_seconds = time.perf_counter()-start
    result = {
        'phase':phase, 'documents':len(frame), 'shared_by':['pinecone','milvus','lancedb'],
        'scope':'One fresh process per phase; in-memory facet mirror only, no engine or external BM25 sidecar. Input loading excluded from build timers.',
        'memory_interpretation':'RSS includes the dataframe, Python and allocator retention; differences are descriptive, not exact ownership. Array bytes exclude dictionary/string/object overhead. No persistent mirror file is built.',
        'factor_seconds':factor_seconds, 'lexical_seconds':lexical_seconds,
        'rss_before_build_bytes':before, 'rss_after_build_bytes':built,
        'same_value_synthetic_numeric_patch_lazy_lookup_seconds':lazy_seconds,
        'rss_after_lazy_lookup_bytes':rss_bytes(),
        'process_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'coded_array_bytes':{key:value.nbytes for key,value in mirror.codes.items()},
        'numeric_array_bytes':mirror.numeric.nbytes, 'stock_array_bytes':mirror.stock.nbytes,
        'lexical_posting_array_bytes':sum(value.nbytes for value in mirror.postings.values()),
        'lexical_terms':len(mirror.postings), 'lazy_id_lookup_entries':len(mirror._row_by_id),
        'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'mirror_source_sha256':hashlib.sha256(Path(sys.modules['facet_reference'].__file__).read_bytes()).hexdigest(),
    }
    output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--phase', choices=['baseline','category'], required=True)
    args=parser.parse_args()
    main(args.root,args.phase)
