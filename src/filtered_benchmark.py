"""Repeated serial filtered-vector latency on the restored post-mutation index.

The original tuning probes select effort; these three frozen-setting repeats
measure the ten filter strata without using latency or recall to retune. This
is not an open-loop capacity benchmark and is a different index state from
the initial warm serving measurements.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from retrieval_math import ordered, recall_at_k
from serve import create_index


def main(args):
    root = args.root
    selected = json.loads((root / 'results' / (args.engine + '-selected.json')).read_text())
    index = create_index(args.engine, args.endpoint, selected['selected_ef_search'])
    queries = pd.read_parquet(root / 'inputs/queries.parquet')
    vectors = dict(zip(queries.query_id.astype(str), np.load(root / 'embeddings/queries.npy')))
    refs = [json.loads(p.read_text()) for p in sorted((root / 'references-confirmation').glob('*.json'))]
    assert len(refs) == 10
    output = root / 'results' / (args.engine + '-filtered-latency.jsonl')
    assert not output.exists(), 'Archive interrupted measurements before starting a fresh three-repeat run'
    rows = []
    consecutive_errors = 0
    with output.open('x') as stream:
        for repeat in range(3):
            # Rotate strata and shuffle query order without changing membership.
            for ref in refs[repeat:] + refs[:repeat]:
                warm = [q for q, split in zip(ref['query_ids'], ref['query_sets']) if split == 'dev_tune'][:5]
                chosen = [q for q, split in zip(ref['query_ids'], ref['query_sets']) if split == 'dev_validate']
                assert len(chosen) == 200
                np.random.default_rng(20261126 + repeat).shuffle(chosen)
                for qid in warm + chosen:
                    is_warm = qid in warm
                    start = time.perf_counter()
                    error = None
                    try:
                        hits = ordered(index.vector(vectors[qid], 100, ref['case']['filter']))
                        status = 'ok'
                        consecutive_errors = 0
                    except Exception as exc:
                        hits, status, error = [], 'error', type(exc).__name__
                        consecutive_errors += 1
                    elapsed = 1000 * (time.perf_counter() - start)
                    row = dict(engine=args.engine, case=ref['case']['name'],
                               synthetic=ref['case']['synthetic'], repeat=repeat,
                               query_id=qid, warmup=is_warm, status=status,
                               error_type=error, latency_ms=elapsed,
                               returned=len(hits),
                               strict_recall_at_10=recall_at_k(hits, ref['hits'][qid], 10) if status == 'ok' else None,
                               state='restored_after_standalone_mutations',
                               search_control=selected.get('ann_search_control',
                                   'frozen adapter effort ' + str(selected['selected_ef_search'])))
                    stream.write(json.dumps(row) + '\n')
                    stream.flush()
                    rows.append(row)
                    if consecutive_errors >= 3:
                        raise RuntimeError('Three consecutive failures; raw attempts retained; no automatic retries')
                print(json.dumps(dict(engine=args.engine, case=ref['case']['name'], repeat=repeat, complete=True)), flush=True)
    frame = pd.DataFrame([r for r in rows if not r['warmup']])
    summaries = []
    for (case, repeat), group in frame.groupby(['case', 'repeat']):
        good = group[group.status == 'ok']
        summaries.append(dict(engine=args.engine, case=case, repeat=repeat,
                              synthetic=bool(group.synthetic.iloc[0]), requests=len(group),
                              successes=len(good), errors=len(group)-len(good),
                              p50_ms=float(good.latency_ms.median()) if len(good) else None,
                              p95_ms=float(good.latency_ms.quantile(.95)) if len(good) else None,
                              strict_recall_at_10=float(good.strict_recall_at_10.mean()) if len(good) else None,
                              state='restored_after_standalone_mutations',
                              scope='Serial frozen-setting diagnostic; conditional-success latency; no capacity inference'))
    pd.DataFrame(summaries).to_csv(output.with_suffix('.csv'), index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/data/engine-evaluation'))
    parser.add_argument('--engine', required=True)
    parser.add_argument('--endpoint', required=True)
    main(parser.parse_args())
