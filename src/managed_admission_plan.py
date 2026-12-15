"""Offline turbopuffer admission estimates using the actual durable meter.

No HTTP or model inference. Candidate text is read only to count UTF-8 bytes;
only aggregate costs and hashes are exported. These are conservative request
reservations, not provider invoices. Run after the frozen quality checkpoint.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
from managed_meter import Meter
from retrieval_math import fuse


@contextmanager
def offline_meter(config):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        config = {**config, 'turbopuffer': {'usage_cap_usd': 1000000}}
        (root / 'admission.json').write_text(json.dumps(config), encoding='utf-8')
        meter = Meter(root, 'turbopuffer')
        try:
            yield meter
        finally:
            meter.db.close()


def charge(meter, body, hint=None):
    request = meter.reserve('/v2/namespaces/offline/query', body, hint=hint)
    return meter.db.execute('SELECT charged FROM requests WHERE id=?', (request,)).fetchone()[0]


def workload_rates(meter, vector_fetch_size=100):
    single = charge(meter, {'top_k': 100, 'include_attributes': False})
    vector = charge(meter, {'top_k': max(100, vector_fetch_size), 'include_attributes': False})
    # Practical facets have at most 102 groups (top100, other, missing),
    # including the update stream's synthetic labels mapped to other.
    # The live adapter nevertheless requests top_k=1000; keep that bound.
    facets = 2 * charge(meter, {'group_by': ['synthetic_field'], 'top_k': 1000})
    facets += charge(meter, {'queries': [{'aggregate_by': {'count': ['Count']}} for _ in range(5)]})
    rates = dict(lexical=single, vector=vector, hybrid=single+vector,
                 filtered_hybrid=single+vector, filtered_hybrid_facets=single+vector+facets)
    rates['blend'] = sum(rates[k]*v for k, v in zip(rates, [.1, .2, .3, .25, .15]))
    return rates


def load_scenarios(rates):
    scenarios = []
    grid = [10, 50, 100, 200, 300]
    for failed in [*grid, None]:
        screens = grid if failed is None else grid[:grid.index(failed)+1]
        last_good = 10 if failed == 10 else grid[-1] if failed is None else grid[grid.index(failed)-1]
        extra = sorted({last_good, failed} - {None, 10})
        # 3 repeats, six workloads at 10 QPS, plus two blend concurrency points.
        common = 3*180*10
        requests = common*8 + 180*sum(screens) + 3*180*sum(extra)
        cost = common*(sum(rates.values()) + 2*rates['blend'])
        cost += (180*sum(screens) + 3*180*sum(extra))*rates['blend']
        scenarios.append(dict(first_failed_screen_qps=failed,
                              scheduled_including_warmup=requests,
                              request_reservation_usd=cost))
    return scenarios


def rerank_reservation(root, meter):
    branches_path = root/'results/turbopuffer-branches.jsonl'
    branches = {r['query_id']: r for r in map(json.loads, branches_path.read_text(encoding='utf-8').splitlines())}
    selection = json.loads((root/'results/turbopuffer-selected.json').read_text(encoding='utf-8'))
    queries = pd.read_parquet(root/'inputs/queries.parquet')
    heldout = queries[queries.query_set.isin(['golden', 'short'])]
    warmup = queries[queries.query_set == 'dev_validate'].iloc[:10]
    assert len(heldout) == 1300 and len(warmup) == 10
    frame = pd.concat([pd.read_parquet(p, columns=['id', 'text']) for p in sorted((root/'inputs').glob('corpus-*.parquet'))], ignore_index=True)
    assert len(frame) == 1215854 and frame.id.is_unique
    lengths = dict(zip(frame.id, frame.text.map(lambda s: len(s.encode('utf-8')))))
    total = 0.
    rows = 0
    for query in pd.concat([heldout, warmup]).itertuples():
        b = branches[str(query.query_id)]
        for depth in [50, 100]:
            ids = [d for d, _ in fuse([b['lexical'], b['vector']], 'linear', selection['linear_weight_lexical'], 100, depth)]
            bound = sum(len(query.query.encode('utf-8')) + lengths[d] + 256 for d in ids)
            body = {'top_k': len(ids), 'include_attributes': ['text'], 'rerank_by': {'model': 'voyage/rerank-3-lite'}}
            total += 3*charge(meter, body, {'rerank_input_byte_bound': bound})
            rows += 3
    return dict(requests_including_warmup=rows, request_reservation_usd=total,
                branch_sha256=hashlib.sha256(branches_path.read_bytes()).hexdigest(),
                input_bound='actual candidate UTF-8 bytes plus repeated query and 256 framing bytes per pair; $0.05/M byte-token upper bound')


def main(args):
    config = json.loads(args.admission.read_text(encoding='utf-8'))
    usage = json.loads((args.raw/'results/managed-usage-summary.json').read_text(encoding='utf-8'))
    used = usage['reserved_usd'].get('turbopuffer', 0)
    selection = json.loads((args.raw/'results/turbopuffer-selected.json').read_text(encoding='utf-8'))
    fetch_size = selection['index'].get('ann_fetch_size', 100)
    with offline_meter(config) as meter:
        rates = workload_rates(meter, fetch_size)
        rerank = rerank_reservation(args.raw, meter)
    scenarios = load_scenarios(rates)
    for scenario in scenarios:
        total = used + scenario['request_reservation_usd'] + rerank['request_reservation_usd'] + args.other_remaining_reserve
        scenario.update(total_main_meter_reservation_usd=total,
                        within_main_meter_cap=total <= config['turbopuffer']['usage_cap_usd'])
    report = dict(engine='turbopuffer', offline_only=True, usage_checkpoint_utc=usage['at_utc'],
                  ann_fetch_size=fetch_size,
                  existing_main_meter_reservation_usd=used,
                  main_meter_cap_usd=config['turbopuffer']['usage_cap_usd'],
                  other_remaining_reserve_usd=args.other_remaining_reserve,
                  other_reserve_scope='update load including restoration, standalone updates, ANN/filtered probes, network/idle diagnostics, probes and checkpoint overhead; separate regional meters and storage excluded',
                  workload_request_reservations_usd=rates, rerank=rerank, performance_scenarios=scenarios,
                  caveat='Conservative request reservations, not invoices. Actual meter remains authoritative and rejects requests beyond its cap. This planner never changes caps or sends requests.')
    args.output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--admission', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--other-remaining-reserve', type=float, default=12.)
    main(parser.parse_args())
