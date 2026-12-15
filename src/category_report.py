"""Produce aggregate category-extension evidence without product/query rows."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics


ENGINES = ['qdrant', 'opensearch', 'postgres', 'lancedb', 'milvus',
           'weaviate', 'vespa', 'turbopuffer', 'pinecone']


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else None


def distribution(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    # Nearest-rank p95, with its definition retained in the report.
    import math
    return {'n': len(values), 'min': values[0], 'median': statistics.median(values),
            'p95_nearest_rank': values[math.ceil(.95 * len(values)) - 1], 'max': values[-1]}


def report(root):
    refs = read(root / 'references.json')
    contract = read(root / 'cases.json')
    expected = None
    if refs and contract:
        expected = {'filtered_ann': len(contract['cases']) * len(contract['query_ids']),
                    'facets': 3 * len(refs['facet_cases']),
                    'paired_facet_work': 3 * len(refs['facet_cases']),
                    'synthetic_category_update': 2}
    result = {'generated_utc': datetime.now(timezone.utc).isoformat(),
              'scope': 'category-extension-20261211', 'expected_observations': expected,
              'interpretation': 'Frozen-vector ANN fidelity and metadata correctness; not semantic relevance or classifier accuracy. Serial serving-VM adapter timings, not capacity or client SLOs.',
              'facet_timing_interpretation': 'Three repetitions per frozen facet case are descriptive; they do not establish a tail-latency SLO. Keep negative paired differences rather than censoring timing variation.',
              'update_timing_interpretation': 'Visibility bounds after acknowledgment include observation calls and real external-mirror propagation, with expected counts prepared beforehand. They are not internal commit timestamps or evidence of multi-document atomicity.',
              'correctness_scope': 'The correctness flag covers filter eligibility, duplicate IDs, facet counts and update/restoration checks. Candidate completeness and ANN recall are separate outcomes.',
              'case_interpretation': 'The fixed query/category cross-product probes search mechanics; it is not a representative sample of meaningful shopping intents.',
              'component_scope': 'Paired extension builds omit external BM25 sidecars and rerankers. Native lexical fields and the facet serving mirrors remain where configured.',
              'config_interpretation': 'Archived config dictionaries are emitted by the shared adapters. PostgreSQL external_bm25=true declares the normal integration requirement; this category runner does not construct that component. The explicit extension component_scope defines what was deployed.',
              'reporter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'cleanup_included_in_measurement_completion': False, 'engines': {}}
    if contract:
        # Publish aggregate predicate coverage without copying product/query text
        # or the source label assignments into the repository.
        result['filter_plan'] = [{
            'name': case['name'], 'eligible_count': case['eligible_count'],
            'selectivity': case['selectivity'],
            'filter_dimensions': sorted(case['filters']),
            'category_keys': case['filters'].get('category_key', []),
        } for case in contract['cases']]
    if refs:
        query_ordinals = {}
        result['facet_plan'] = []
        for number, case in enumerate(refs['facet_cases']):
            query_id = case['query_id']
            if query_id is not None and query_id not in query_ordinals:
                query_ordinals[query_id] = len(query_ordinals) + 1
            expected_category = case['expected']['category_key']
            result['facet_plan'].append({
                'case': number, 'frozen_query_ordinal': query_ordinals.get(query_id),
                'lexical_predicate': case['text'] is not None, 'fields': case['fields'],
                'filter_dimensions': sorted(case['filters']),
                'category_facet_eligible_count': sum(b['doc_count'] for b in expected_category['buckets']) + expected_category['missing_count'],
                'category_buckets': len(expected_category['buckets'])})
    for engine in ENGINES:
        folder = root / 'results' / engine
        fixture = read(folder / 'fixture.json')
        item = {'fixture_passed': bool(fixture and fixture.get('passed')),
                'fixture_runner_sha256': fixture.get('runner_sha256') if fixture else None,
                'phases': {}, 'measurement_complete': False}
        for phase in ['baseline', 'category']:
            ingest = read(folder / phase / 'ingest.json')
            if ingest:
                item['phases'][phase] = {key: ingest.get(key) for key in
                    ['documents', 'observed_count', 'ack_seconds', 'ready_seconds',
                     'ingest_process_peak_rss_kib', 'readiness', 'native_readiness', 'category_metadata']}
                item['phases'][phase]['config'] = ingest.get('config')
                recovery = read(folder / phase / 'storage-capture-recovery.json')
                if recovery:
                    item['phases'][phase]['storage_capture_recovery'] = recovery
                for name in ['storage-bytes', 'allocated-storage-bytes']:
                    path = folder / phase / (name + '.txt')
                    status_path = folder / phase / (name + '.exit-code')
                    status = int(status_path.read_text()) if status_path.exists() else 0
                    item['phases'][phase][name.replace('-', '_') + '_scan_exit_code'] = status
                    if path.exists() and status == 0:
                        item['phases'][phase][name.replace('-', '_')] = int(path.read_text().split()[0])
        path = folder / 'category' / 'measurements.jsonl'
        rows = []
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    item['incomplete_jsonl_line'] = True
        counts = dict(Counter(row['kind'] for row in rows))
        item['observations'] = counts
        item['summary'] = read(folder / 'category' / 'summary.json')
        item['measurement_complete'] = bool(expected and counts == expected and item['summary']
                                             and len(item['phases']) == 2
                                             and not item.get('incomplete_jsonl_line'))
        item['correctness_checks_passed'] = bool(item['measurement_complete'] and
            item['fixture_passed'] and not any(item['summary'].get(key, 0) for key in
                ['errors', 'filter_violations', 'incorrect_counts_or_updates'])
            and not any(row.get('duplicates', 0) for row in rows))
        item['candidate_completeness'] = {
            'requests_with_short_return': sum(row.get('short_return', 0)>0 for row in rows),
            'missing_candidates': sum(row.get('short_return', 0) for row in rows),
        }
        groups = defaultdict(list)
        for row in rows:
            if row['kind'] == 'filtered_ann':
                groups[row['case']].append(row)
        item['filtered_ann_by_case'] = {case: {
            'observations': len(group), 'errors': sum(bool(r.get('error')) for r in group),
            'eligible': next((r.get('eligible') for r in group if 'eligible' in r), None),
            'ms': distribution(r.get('ms') for r in group),
            'recall_at_100': distribution(r.get('recall_at_100') for r in group),
            'boundary_score_recall_at_100_tolerance_1e_6': distribution(r.get('boundary_score_recall_at_100_tolerance_1e_6') for r in group),
            'filter_violations': sum(r.get('filter_violations', 0) for r in group),
            'duplicates': sum(r.get('duplicates', 0) for r in group),
            'short_returns': sum(r.get('short_return', 0) for r in group),
        } for case, group in groups.items()}
        facet_groups, paired_groups = defaultdict(list), defaultdict(list)
        for row in rows:
            if row['kind'] == 'facets':
                facet_groups[row['case']].append(row)
            elif row['kind'] == 'paired_facet_work':
                paired_groups[row['case']].append(row)
        item['facets_by_case'] = {str(case): {
            'observations': len(group), 'correct': sum(r.get('correct') is True for r in group),
            'errors': sum(bool(r.get('error')) for r in group),
            'ms': distribution(r.get('ms') for r in group),
        } for case, group in facet_groups.items()}
        item['paired_facet_work_by_case'] = {str(case): {
            'observations': len(group), 'correct': sum(r.get('correct') is True for r in group),
            'errors': sum(bool(r.get('error')) for r in group),
            **{name: distribution(r.get(name) for r in group) for name in
               ['without_facets_ms', 'with_facets_ms', 'added_ms']},
        } for case, group in paired_groups.items()}
        item['synthetic_updates'] = [row for row in rows if row['kind'] == 'synthetic_category_update']
        result['engines'][engine] = item
    result['completed_measurements'] = sum(e['measurement_complete'] for e in result['engines'].values())
    result['passed_correctness_checks'] = sum(e['correctness_checks_passed'] for e in result['engines'].values())
    result['shared_facet_mirror_resources'] = {phase: read(root / 'results/facet-mirror-resources' / (phase+'.json'))
                                             for phase in ['baseline','category']}
    diagnostic = read(root / 'results/postgres-diagnostics/short-return-v1/diagnostic.json')
    if diagnostic:
        result['postgres_post_hoc_diagnostic'] = {key: diagnostic.get(key) for key in
            ['completed', 'post_hoc', 'not_a_latency_benchmark', 'index_state',
             'selection', 'driver_difference', 'source_sha256', 'references_sha256',
             'server_version', 'vector_version', 'defaults']}
        result['postgres_post_hoc_diagnostic']['observations'] = [
            {key: row.get(key) for key in ['case_number', 'case', 'variant',
                'effective_settings', 'returned', 'recall_at_100', 'error']}
            for row in diagnostic['observations']]
    vespa_folder = root / 'results/vespa-diagnostics'
    vespa_diagnostic = (read(vespa_folder / 'short-return-v2/diagnostic.json')
                        or read(vespa_folder / 'short-return-v1/diagnostic.json'))
    if vespa_diagnostic:
        # The diagnostic summary contains aggregate counts and query ordinals;
        # full request vectors, returned IDs and traces stay in the raw archive.
        result['vespa_post_hoc_diagnostic'] = vespa_diagnostic
        result['vespa_post_hoc_diagnostic']['trace_verification'] = read(vespa_folder / 'trace-summary.json')
        if vespa_diagnostic.get('attempt') == 'short-return-v2':
            earlier = vespa_folder / 'short-return-v1'
            result['vespa_post_hoc_diagnostic']['earlier_setup_attempt'] = {
                'readiness_deadline_seconds': 180,
                'readiness_failed_polls': len(read(earlier / 'readiness-attempts.json') or []),
                'variant_requests_recorded': len(list(earlier.glob('*-request.json'))),
                'diagnostic_summary_present': (earlier / 'diagnostic.json').exists(),
                'raw_attempt_preserved': True}
    for name in ['manifest.json', 'cases.json', 'references.json']:
        path = root / name
        if path.exists():
            result[name.replace('.', '_') + '_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report(args.root), indent=2), encoding='utf-8')
