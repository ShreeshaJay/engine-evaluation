"""Separate engine storage, optional sidecars, process memory and page cache."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
from telemetry import sample


def main(args):
    root=args.root
    locations={'engine_storage':root/args.engine}
    if args.engine=='postgres': locations['external_bm25']=root/'bm25'
    if args.engine=='weaviate': locations['orchestration']=root/'k3s'
    if args.engine in {'lancedb','milvus','pinecone','postgres'}:
        locations['facet_sidecar_source']=root/'inputs'
    sizes={}
    for label,path in locations.items():
        if path.exists():
            sizes[label]={'apparent_bytes':int(subprocess.check_output(['du','-sb',str(path)],text=True).split()[0]),'allocated_bytes':int(subprocess.check_output(['du','-s','-B1',str(path)],text=True).split()[0])}
    telemetry=root/'results'/(args.engine+'-telemetry.jsonl')
    records=[json.loads(line) for line in telemetry.read_text().splitlines()] if telemetry.exists() else []
    current=sample()
    containers={}
    for record in records+[current]:
        for item in record['containers']:
            target=containers.setdefault(item['name'],{})
            for field in ['cgroup_memory_bytes','cgroup_lifetime_peak_bytes','process_pss_kib','process_rss_kib']:
                if item[field] is not None: target[field+'_max']=max(target.get(field+'_max',0),item[field])
    sides=[sum(x['pss_kib'] for x in r['study_serving_processes']) for r in records+[current]]
    result={'engine':args.engine,'captured_utc':datetime.now(timezone.utc).isoformat(),'storage':sizes,'container_memory_maxima':containers,'serving_process_pss_kib_max':max(sides),'telemetry_samples':len(records),'current':current,'scope':'Engine directory includes WAL, segments, models and retained versions where applicable; not just vector index bytes. Container cgroup includes its charged page cache; PSS is process memory. Facet source inputs are a shared copy, not an additional full index. Managed provider memory and physical storage are undisclosed.'}
    result['telemetry_coverage']={'first_periodic_sample_utc':records[0]['utc'] if records else None,
        'last_periodic_sample_utc':records[-1]['utc'] if records else None,
        'seconds_since_last_periodic_sample':(datetime.fromisoformat(current['utc'])-datetime.fromisoformat(records[-1]['utc'])).total_seconds() if records else None,
        'sampling_warnings':sum(len(r.get('sampling_warnings',[])) for r in records+[current]),
        'qualification':'Observed sampled maxima and current cgroup lifetime peaks, not guaranteed whole-run process peaks; inspect gaps and stage timestamps.'}
    orchestration=[r['orchestration'] for r in records+[current] if r.get('orchestration')]
    if orchestration:
        result['orchestration_memory_maxima']={field:max(x[field] for x in orchestration if x[field] is not None) for field in ['cgroup_memory_bytes','process_pss_kib','process_rss_kib']}
    (root/'results'/(args.engine+'-footprint.json')).write_text(json.dumps(result,indent=2))
    if args.engine=='opensearch' and (root/'opensearch-image-digest.json').exists():
        (root/'results'/'opensearch-image-digest.json').write_bytes((root/'opensearch-image-digest.json').read_bytes())
    print(json.dumps({k:v for k,v in result.items() if k!='current'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--engine',required=True)
    main(parser.parse_args())
