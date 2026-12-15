"""Mechanical completeness audit, separate from scientific interpretation.

A complete measurement may fail its correctness or latency target. This audit
does not turn artifact presence into a favorable verdict, or treat unsupported
capabilities as missing measurements. Documentation coverage still needs review.
"""
import argparse
import json
import math
from pathlib import Path
import pandas as pd
from compare_results import ENGINES
from serving_objective import passes_serving_objective


def bulk_accounting_complete(mutations):
    """A rejected batch is evidence only when all attempted records reconcile."""
    if not isinstance(mutations, list) or len(mutations) != 3:
        return False
    if {r.get('operation') for r in mutations} != {'patch', 'upsert', 'delete'}:
        return False
    for row in mutations:
        if row.get('documents') != 10000:
            return False
        if 'acknowledged_documents_lower_bound' not in row:
            if row.get('engine') == 'pinecone':
                return False
            continue  # Earlier runs raised on every bulk failure.
        failures = row.get('failed_batches')
        if not isinstance(failures, list):
            return False
        offsets = [f.get('offset') for f in failures]
        batch = row.get('batch_size', 0)
        if batch <= 0 or len(set(offsets)) != len(offsets):
            return False
        for failure in failures:
            offset = failure.get('offset')
            if not isinstance(offset, int) or offset not in range(0, 10000, batch):
                return False
            if failure.get('documents') != min(batch, 10000 - offset):
                return False
            if not isinstance(failure.get('provider_status'), int) or failure['provider_status'] < 400:
                return False
        unacknowledged = sum(f['documents'] for f in failures)
        acknowledged = row['acknowledged_documents_lower_bound']
        if (row.get('documents_in_unacknowledged_batches') != unacknowledged
                or acknowledged + unacknowledged != 10000
                or row.get('measured_retries') != 0 or row.get('ack_seconds', 0) <= 0):
            return False
        if not math.isclose(row.get('documents_per_second_ack', -1),
                            acknowledged / row['ack_seconds'], rel_tol=1e-9, abs_tol=1e-9):
            return False
    return True


def main(args):
    raw=args.raw/'results'
    checks=[]
    def find(name):
        # During the clean confirmation, old committed summaries are still
        # retained for review. They cannot stand in for fresh raw measurements.
        candidates=[raw/name] if name.startswith('weaviate-') and (raw/'weaviate-clean-preparation.json').exists() else [raw/name,args.results/name]
        return next((p for p in candidates if p.exists()),None)
    def csv(name):
        path=find(name)
        return pd.read_csv(path) if path else None
    def obj(name):
        path=find(name)
        return json.loads(path.read_text()) if path else None
    def jsonl(name):
        path=find(name)
        return [json.loads(line) for line in path.read_text().splitlines()] if path else []
    def add(engine,dimension,complete,observed,expected,note=''):
        checks.append(dict(engine=engine,dimension=dimension,complete=bool(complete),
                           observed=observed,expected=expected,qualification=note))
    for e in ENGINES:
        if e=='weaviate':
            clean=obj(e+'-clean-orchestration-confirmation.json')
            add(e,'clean_orchestration_confirmation',clean is not None and clean.get('complete') is True,
                int(clean is not None and clean.get('complete') is True),1,
                'ENG-055: original timings overlapped an unrelated retrying installer. Requires a separately archived complete clean-run confirmation; a healthy setup alone does not satisfy this check.')
        quality=csv(e+'-quality-per-query.csv')
        complete=False
        if quality is not None:
            groups=quality.groupby(['set','mode']).size().to_dict()
            expected={(s,m):n for s,n in [('dev_tune',700),('dev_validate',300),('golden',1000),('short',300)]
                      for m in ['lexical','vector','hybrid_rrf','hybrid_linear']}
            complete=groups==expected and not quality.duplicated(['query_id','mode']).any()
        add(e,'retrieval',complete,0 if quality is None else len(quality),9200)
        selected=obj(e+'-selected.json')
        confirmation=csv(e+'-recall.csv')
        validation=confirmation[confirmation.split=='dev_validate'] if confirmation is not None else None
        complete=validation is not None and len(validation)==10 and validation['case'].nunique()==10 and set(validation.queries)=={200}
        add(e,'ann_confirmation',complete,0 if validation is None else len(validation),10,
            'Strict target met: '+str(selected.get('recall_target_met_validation')) if selected else 'No frozen selection')
        audit=csv(e+'-ann-audit.csv')
        complete=audit is not None and len(audit)==10 and set(audit.queries)=={200}
        add(e,'filter_audit',complete,0 if audit is None else len(audit),10,
            'Inspect target_met_strict and filter_violations; completeness is not correctness.')
        latency=csv(e+'-filtered-latency.csv')
        complete=latency is not None and len(latency)==30 and latency['case'].nunique()==10 and set(latency.requests)=={200} and not latency.duplicated(['case','repeat']).any() and set(latency['repeat'])=={0,1,2}
        add(e,'filtered_latency_repeats',complete,0 if latency is None else int(latency.requests.sum()),6000,
            'Three serial repeats after standalone mutations and restoration; inspect errors and recall separately.')
        facets=csv(e+'-facets.csv')
        complete=facets is not None and len(facets)==240 and not facets.duplicated(['query_id','facet','filter_case','repeat']).any()
        add(e,'facets',complete,0 if facets is None else len(facets),240,'Inspect every correct and missing_counts_checked value.')
        ingest=obj(e+'-ingest.json')
        add(e,'ingest',ingest is not None and ingest.get('documents')==1215854,0 if ingest is None else ingest.get('documents'),1215854)
        points=[json.loads(p.read_text()) for p in (raw/('performance-'+e)).glob('*.json') if p.name!='manifest.json']
        screens=sorted([r for r in points if r.get('phase')=='screen'],key=lambda r:r['offered_qps'])
        rates={10}
        if screens:
            passing=[r['offered_qps'] for r in screens if passes_serving_objective(r)]
            failing=[r['offered_qps'] for r in screens if not passes_serving_objective(r)]
            if passing: rates.add(max(passing))
            if failing: rates.add(min(failing))
        required={(w,10,128,r) for w in ['lexical','vector','hybrid','filtered_hybrid','filtered_hybrid_facets','blend'] for r in range(3)}
        required|={('blend',10,c,r) for c in [8,32] for r in range(3)}
        required|={('blend',q,128,r) for q in rates for r in range(3)}
        observed={(p['workload'],p['offered_qps'],p['concurrency'],p['repeat']) for p in points if p.get('phase')=='measured' and p.get('scheduled')==120*p['offered_qps'] and sum(p['status_counts'].values())==p['scheduled']}
        add(e,'warm_serving',bool(screens) and required.issubset(observed),len(observed),len(required),'Arrival completeness only; errors and latency remain separate qualification gates.')
        update_files=list((raw/('update-load-'+e)).glob('*-queries.json'))+list((raw/('update-load-'+e)).glob('*-writes.json'))
        restoration=raw/('update-load-'+e)/'restored.json'
        expected_names={f'u{u}-r{r}-{kind}.json' for u in [10,100] for r in range(3) for kind in ['queries','writes']}
        complete={p.name for p in update_files}==expected_names and restoration.exists()
        if complete:
            complete=json.loads(restoration.read_text()).get('acknowledged_restoration')==10000
            complete=complete and all((lambda p:p['scheduled']==120*p['offered_qps'] and sum(p['status_counts'].values())==p['scheduled'])(json.loads(f.read_text())) for f in update_files)
        add(e,'synthetic_update_contention',complete,len(update_files),12,'Requires final restoration evidence; rejected writes remain failures.')
        mutations=obj(e+'-updates.json')
        restored=obj(e+'-updates-restored.json')
        complete=bulk_accounting_complete(mutations) and restored is not None and restored.get('restored')
        add(e,'synthetic_bulk_mutations',complete,0 if mutations is None else len(mutations),3,'Pinecone requires complete rejected-batch accounting and confirmed-acknowledgment lower-bound throughput; completion is not all writes succeeding.')
        fresh=csv(e+'-freshness.csv')
        complete=fresh is not None and len(fresh)==900 and set(fresh.groupby(['operation','repeat']).size())=={100} and len(fresh.groupby(['operation','repeat']))==9 and 'arrival_seed' in fresh and set(fresh.arrival_seed)=={20261128}
        add(e,'synthetic_freshness',complete,0 if fresh is None else len(fresh),900,'Seeded pre-write pauses required; legacy serial-immediate probes retained separately. Censoring stays in denominator.')
        if e in {'turbopuffer','pinecone'}:
            idle=jsonl(e+'-idle.jsonl')
            complete=len(idle)==60 and len({(r['event'],r['phase']) for r in idle})==60
            add(e,'managed_idle',complete,len(idle),60,'Observed post-idle state; not forced cold.')
            network=csv(e+'-network.csv')
            add(e,'network_diagnostic',network is not None and len(network)==90,0 if network is None else len(network),90)
        else:
            cold=jsonl(e+'-cold.jsonl')
            complete=len(cold)==30 and {r['event'] for r in cold}==set(range(30)) and all(r['cache_state']==('process_cold' if r['event']%2==0 else 'filesystem_cold') for r in cold)
            preparations=jsonl(e+'-cold-preparation.jsonl')
            complete=complete and len(preparations)==30 and {(r['event'],r['cache_state']) for r in preparations}=={(r['event'],r['cache_state']) for r in cold} and all(r['search_issued'] is False for r in preparations)
            success=sum(r.get('success',r['status']==200) for r in cold)
            note=f'{success} successful requests; errors/timeouts remain in the 30-event denominator. 15 process and 15 filesystem events; no success-only retries.'
            if e=='vespa' and obj('vespa-cold-readiness-amendment.json'):
                complete=complete and all(r.get('readiness_protocol')=='vespa-backend-confirmation-v2'
                    and r.get('backend_health',{}).get('status',{}).get('code')=='up'
                    and r.get('documentdb_status',{}).get('state')=='ONLINE'
                    and all(r.get('document_counts',{}).get(k)==1215854 for k in ('active','ready','total'))
                    for r in preparations)
                original=raw/'cold-attempts/vespa-container-health-original'
                complete=complete and all((original/name).exists() for name in
                    ('server-manifest.json','client-manifest.json','vespa-cold.jsonl','vespa-cold-preparation.jsonl'))
                note+=' Separate amended backend-readiness confirmation; seven original HTTP500 attempts remain archived and are not pooled into this denominator.'
            if e=='milvus':
                complete=complete and all(r.get('readiness_protocol')=='milvus-loaded-v1'
                    and r.get('partitions')==['_default']
                    and r.get('collection_load_state',{}).get('loadState')=='LoadStateLoaded'
                    and r.get('collection_load_state',{}).get('loadProgress')==100 for r in preparations)
                note+=' Predeclared collection-loaded readiness includes default-partition loading before the first-query timer, without a warmup search.'
            add(e,'native_cold',complete,len(cold),30,note)
        location='client' if e in {'qdrant','postgres','lancedb'} else 'native'
        rerank=jsonl(e+'-rerank-'+location+'.jsonl')
        complete=len(rerank)==7800 and len({(r['query_id'],r['depth'],r['repeat']) for r in rerank})==7800
        if e=='vespa' and obj('vespa-recovery-20261204.json'):
            recovery=obj('vespa-recovery-qualification.json') or {}
            complete=complete and recovery.get('complete') is True and recovery.get('original4032_preserved_byte_exact') is True
        if e=='pinecone' and obj('pinecone-rerank-rate-limit-recovery.json'):
            recovery=obj('pinecone-rerank-rate-limit-recovery.json')
            complete=complete and recovery.get('complete') is True and recovery.get('original_prefix_preserved_byte_exact') is True and recovery.get('measured_attempts')==7801 and recovery.get('rejected_measured_requests')==1
        add(e,'reranking',complete,len(rerank),7800,'3 repeats x 2 depths x 1300 held-out queries; model and physical location remain explicit.')
        footprint=obj(e+'-footprint.json')
        add(e,'footprint',footprint is not None,int(footprint is not None),1,'Managed provider memory/physical index bytes remain undisclosed.')
    pd.DataFrame(checks).to_csv(args.results/'measurement-completeness.csv',index=False)
    print(json.dumps({'complete_dimensions':sum(r['complete'] for r in checks),'required_dimensions':len(checks),
                      'all_complete':all(r['complete'] for r in checks),'note':'Operations, sources, cost reconciliation and teardown still require separate review.'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    main(parser.parse_args())
