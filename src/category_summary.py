"""Render a compact, qualified report from aggregate category evidence."""
import argparse
import json
from pathlib import Path


def number(value, places=2):
    return 'unavailable' if value is None else f'{value:.{places}f}'


def search_settings(name, config):
    if name == 'pinecone':
        return 'top_k=100; internal effort opaque'
    if name == 'turbopuffer':
        return f"requested pool={config['ann_fetch_size']}; internal effort opaque"
    if name == 'vespa':
        return f"totalTargetHits=100; exploreAdditionalHits={config['explore_additional_hits']}"
    result = f"ef_search={config['ef_search']}"
    if name == 'lancedb':
        result += f"; nprobes={config['nprobes']}/{config['num_partitions']} partitions"
    if name == 'postgres':
        result += f"; {config['iterative_scan']}; scan limit={config['max_scan_tuples']}"
    if name == 'weaviate':
        result += f"; filter strategy={config['filter_strategy']}"
    return result


def render(data):
    assert data['completed_measurements'] == 9, 'Do not publish a partial run as complete'
    lines = ['# Category filtering, facets and synthetic updates', '',
        'This extension uses all 1,215,854 official ESCI US products and the supplied Qwen4 L1 assignments. '
        'The original document and query vectors are unchanged. Keep the input manifest '
        'and aggregate evidence. The original study is a separate experiment.', '',
        'Each configuration completed 600 filtered approximate nearest-neighbor (ANN) calls, 45 standalone facet calls, 45 paired facet comparisons and two synthetic update stages. '
        'These are related observations, not independent samples. The query/category cross-product tests mechanics; it does not reproduce shopping traffic. '
        'Metadata correctness means agreement with the supplied labels, not proof that those labels are semantically correct.', '',
        '## Metadata correctness and candidate completeness', '',
        '| Configuration | Request errors | Filter violations | Duplicate IDs | Short-return requests / 600 | Facet and update mismatches | Original assignments restored |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for name, engine in data['engines'].items():
        summary = engine['summary']
        restored = next((r.get('restored') for r in engine['synthetic_updates'] if r['stage']=='restore'), None)
        duplicates = sum(c['duplicates'] for c in engine['filtered_ann_by_case'].values())
        lines.append(f"| {name} | {summary['errors']} | {summary['filter_violations']} | {duplicates} | {engine['candidate_completeness']['requests_with_short_return']} | {summary['incorrect_counts_or_updates']} | {restored} |")
    lines += ['', 'A short return means fewer than `min(100, eligible products)` candidates arrived. '
        'It is possible to return only eligible products and still miss neighbors or fail to fill the candidate list. '
        'Empty eligible sets have no ANN recall score.', '',
        '## Filtered ANN fidelity', '',
        'The next table takes the lowest per-case median among the nonempty frozen filter cases, each with 20 queries. '
        'It exposes a weak case without treating the case mix as a traffic-weighted average. '
        'Strict recall uses exact top-100 ID overlap. The boundary check accepts eligible returned vectors within the fixed 1e-6 score tolerance of the exact cutoff. '
        'The two minima are calculated separately and can belong to different cases. '
        'The aggregate evidence identifies every predicate, its eligible count and its per-engine recall distribution. '
        'Both compare the configured search path with exact search over identical vectors; neither measures semantic relevance.', '',
        'Search-effort settings come from the original study and were not retuned on these category outcomes. '
        'The table describes their behavior under the new filters, not each engine\'s best achievable recall. '
        'The search controls have different meanings across implementations; their numeric values are not equivalent effort budgets. '
        'Full recorded configurations are in the aggregate evidence.', '',
        '| Configuration | Recorded search controls | Lowest case median: strict recall | Lowest case median: boundary score check |',
        '| --- | --- | ---: | ---: |']
    for name, engine in data['engines'].items():
        cases = engine['filtered_ann_by_case'].values()
        strict = [c['recall_at_100']['median'] for c in cases if c['recall_at_100']]
        boundary = [c['boundary_score_recall_at_100_tolerance_1e_6']['median'] for c in cases if c['boundary_score_recall_at_100_tolerance_1e_6']]
        settings = search_settings(name, engine['phases']['category']['config'])
        lines.append(f'| {name} | {settings} | {number(min(strict) if strict else None,3)} | {number(min(boundary) if boundary else None,3)} |')
    lines += ['', 'The PostgreSQL and '
        'Vespa investigations are reported separately. '
        'They selected short-return cases after seeing the outcomes, varied specific controls, and used exact references. '
        'Vespa replayed its retained transaction log before the diagnostic; physical graph identity with the frozen run is not established. '
        'Its three selected category cases share one query, and one requested override was not reflected in the effective trace. '
        'These qualified diagnostics do not replace the frozen measurements or establish an optimized latency comparison.', '',
        '## Full-result category facets', '',
        'The global case counts all 22 category states across the catalog. Other cases combine lexical ANY matching with category, brand and color selections. '
        'Each disjunctive facet removes only its own selection. Counts cover the full eligible set, not the ANN candidate list.', '',
        '| Configuration | Facet implementation | Global category facet median, ms (3 calls) |',
        '| --- | --- | ---: |']
    for name, engine in data['engines'].items():
        timing = engine['facets_by_case']['0']['ms']
        lines.append(f"| {name} | {engine['summary']['facet_implementation']} | {number(timing['median'] if timing else None)} |")
    lines += ['', 'Pinecone, Milvus and LanceDB use the shared exact serving-side mirror, an in-memory copy of the metadata and word-match information used for counting. These are configured service measurements, '
        'not claims that those engines provide native facets. Per-case timings and paired added work are in the aggregate evidence, including negative timing differences. '
        'Three repetitions do not support a tail-latency guarantee.', '',
        '## Synthetic category updates', '',
        'Each stage changes 66 disposable engine records. Reassignment changes both the display label and typed category key; restoration puts back the supplied pair. '
        'The source CSV is read-only. Visibility intervals start after acknowledgment and include observation work and, where applicable, mirror propagation. '
        'They are not exact internal commit times or evidence of multi-record atomicity.', '',
        'A window starting at zero means the first observation cycle passed. Its upper endpoint includes all validation requests; '
        'it does not establish a delay of that length. These upper endpoints alone cannot rank propagation speed.', '',
        '| Configuration | Synthetic reassignment ack, ms | Observed visibility interval, ms | Synthetic restoration ack, ms | Observed visibility interval, ms |',
        '| --- | ---: | --- | ---: | --- |']
    for name, engine in data['engines'].items():
        stages = {r['stage']:r for r in engine['synthetic_updates']}
        cells = []
        for stage in ['reassign','restore']:
            row = stages[stage]
            cells += [number(row.get('ack_ms')), f"[{number(row.get('visibility_lower_ms'))}, {number(row.get('visibility_upper_ms'))}]" ]
        lines.append('| '+name+' | '+' | '.join(cells)+' |')
    lines += ['', '## Paired builds and footprint', '',
        'Each engine received one fresh baseline and one category build on the same cloud VM session. '
        'The build time includes the configured ingestion driver and readiness checks. These single pairs are exploratory: background work and index layout can vary. '
        'A smaller category build does not establish that adding metadata reduces storage.', '',
        '| Configuration | Baseline ready, s | Category ready, s | Storage measure | Baseline, GiB | Category, GiB |',
        '| --- | ---: | ---: | --- | ---: | ---: |']
    for name, engine in data['engines'].items():
        phases = engine['phases']
        managed = name in {'pinecone','turbopuffer'}
        sizes = []
        for phase in ['baseline','category']:
            value = (phases[phase].get('readiness') or {}).get('reported_bytes') if managed else phases[phase].get('storage_bytes')
            sizes.append(number(value/2**30 if value is not None else None,3))
        lines.append(f"| {name} | {number(phases['baseline']['ready_seconds'])} | {number(phases['category']['ready_seconds'])} | {'Provider logical bytes' if managed else 'Filesystem apparent bytes'} | {' | '.join(sizes)} |")
    lines += ['', 'Provider logical bytes and filesystem bytes measure different things and must not be compared as equivalent storage footprints. '
        'The native volume boundaries also differ: object stores, WAL, caches and isolated orchestration state may be included. Use these totals within each paired deployment, not as a cross-engine index-size ranking. '
        'The aggregate evidence also retains allocated-byte scans and their exit codes. Milvus baseline allocated bytes and its container-memory snapshot are unavailable '
        'after a live temporary-file race; the completed ingestion was preserved and not repeated.', '',
        'These builds omit rerankers and the external BM25 sidecar. Engine volumes and ingestion RSS exclude the in-memory facet mirror. '
        'The shared mirror was measured separately in two fresh processes after engine runs finished. '
        'Both constructed the same lexical postings and initialized the lazy product-ID lookup with a same-value synthetic numeric patch. '
        'The source data was unchanged.', '',
        '| Shared mirror phase | Factorization, s | Lexical postings, s | Process RSS after build, MiB | Process RSS after lazy update lookup, MiB |',
        '| --- | ---: | ---: | ---: | ---: |']
    for phase, resource in data['shared_facet_mirror_resources'].items():
        assert resource, 'Shared mirror resource check is required'
        lines.append(f"| {phase} | {number(resource['factor_seconds'])} | {number(resource['lexical_seconds'])} | "
                     f"{number(resource['rss_after_build_bytes']/2**20)} | {number(resource['rss_after_lazy_lookup_bytes']/2**20)} |")
    lines += ['', 'RSS includes the input dataframe, Python and allocator retention; these single-process observations do not assign every byte to an index. '
        'Array sizes and initial RSS are retained in `shared_facet_mirror_resources` in the aggregate evidence. '
        'This shared implementation serves the configured Pinecone, Milvus and LanceDB paths; it is not three independent native-engine measurements.', '',
        '## Placement and limits', '',
        'The serving VM was an Intel Cascade Lake `n2-standard-8` with 32 GiB RAM and 250 GiB pd-ssd in GCP `us-central1-a`. '
        'Pinecone was in GCP `us-central1`; Turbopuffer was in `gcp-us-east4`. Timers ran on the serving VM. '
        'Managed measurements include their network path; native calls and facet mirrors are colocated. '
        'Harness dataframes and correctness work also share the VM, so excluding oracle computation from a timer does not isolate cache or memory effects. '
        'These serial timings are not remote-client SLOs, open-loop throughput measurements or an inherent relevance ranking of engines.', '',
        'Keep separate records of recovery, archival and cleanup.', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(render(json.loads(args.input.read_text())),encoding='utf-8')
