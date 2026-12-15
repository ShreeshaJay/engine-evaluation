"""Export an explicit allowlist of small aggregate evidence from local raw outputs.

Run after downloading the private server/client checkpoints. Raw request logs,
retrieved product lists, product text, vectors and indexes remain outside git.
The caller still runs the staged-artifact credential and size check before commit.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from compare_results import ENGINES

SUFFIXES=[
    '-selected.json','-branches-config.json','-quality.csv','-quality-per-query.csv',
    '-fixture.json','-runtime.json','-recovery-environment.json','-bm25-rebuild.json',
    '-connection-diagnostic.json',
    '-ann-selection-decision.json','-overfetch-recall.csv',
    '-recall.csv','-ann-audit.csv','-ann-audit-per-query.csv','-facets.csv','-filtered-latency.csv',
    '-ingest.json','-updates.json','-updates-restored.json','-freshness.csv',
    '-footprint.json','-network.csv','-network.json','-rerank-probe.json',
    '-region-us-central1.csv','-region-us-central1.json','-region-us-east4.csv','-region-us-east4.json',
    '-rerank-native.csv','-rerank-native-config.json','-rerank-client.csv',
    '-rerank-native-invocations.jsonl','-rerank-client-invocations.jsonl',
    '-rerank-client-config.json','-operations-fixture.json','-image-digest.json',
    '-image-digest.txt','-dependency-image-digests.json','-kubernetes-version.txt',
    '-helm-version.txt','-orchestration-checksums.txt',
    '-orchestration-background.json','-kubernetes-stop.json',
    '-orchestration-validation.json','-clean-orchestration-confirmation.json',
    '-clean-health-before.json','-clean-health-after.json','-server-original-separation.json',
    '-continuation-machine-config.json',
    '-rerank-rate-limit-recovery.json',
    '-api-listener-recovery.json',
    '-source-archive-recovery.json',
    '-python-lock.txt','-machine-config.json','-serving-sidecars.json','-resource.json','-telemetry-qualification.json',
]


def main(args):
    manifest=[]
    for engine in ENGINES:
        for suffix in SUFFIXES:
            path=args.raw/'results'/(engine+suffix)
            if not path.exists(): continue
            raw=path.read_bytes()
            data=raw
            transformation='none'
            if suffix=='-ingest.json':
                record=json.loads(data)
                usage=record.pop('usage',None)
                if usage is not None:
                    record['usage_records_retained_in_external_raw_artifact']=len(usage)
                    transformation='removed per-request usage array; retained externally'
                data=(json.dumps(record,indent=2)+'\n').encode()
            if suffix=='-freshness.csv':
                rows=list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
                for row in rows:
                    no_negative=float(row['visibility_lower_ms'])==0
                    if no_negative:
                        row['write_to_searchable_lower_ms']='0.0'
                    row['first_poll_visible']=str(no_negative and row['censored'].lower()=='false')
                    row['write_lower_bound_basis']='write_request_start_no_negative_search' if no_negative else 'last_negative_search_request_send'
                    row['bounds_version']='2'
                if rows:
                    stream=io.StringIO(newline='')
                    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
                    writer.writeheader()
                    writer.writerows(rows)
                    data=stream.getvalue().encode()
                    transformation='conservative first-positive visibility lower bounds and basis labels; raw values retained externally; upper-bound strings unchanged'
            if len(data)>1_000_000:
                raise ValueError(f'Allowlisted artifact exceeds commit limit: {path.name}')
            target=args.results/path.name
            target.write_bytes(data)
            manifest.append({'artifact':path.name,'raw_sha256':hashlib.sha256(raw).hexdigest(),
                             'export_sha256':hashlib.sha256(data).hexdigest(),
                             'raw_bytes':len(raw),'export_bytes':len(data),
                             'transformation':transformation})
    (args.results/'small-results-provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'exported':len(manifest),'all_under_one_mb':True}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    main(parser.parse_args())
