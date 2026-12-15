"""Prepare one native-engine cold event on the dedicated disposable CPU VM.

Does not issue any search. The separate client makes the first measured query.
The serving wrapper and external lexical/facet services remain warm, except for
embedded LanceDB. This is an engine-cold diagnostic, not a whole-stack boot SLA.
"""
import os
import argparse
import json
from pathlib import Path
import socket
import re
import subprocess
import sys
import time
import requests

CONTAINERS={'opensearch':['eng-opensearch'],'qdrant':['eng-qdrant'],'postgres':['eng-postgres'],'weaviate':['eng-weaviate'],'vespa':['eng-vespa'],'milvus':['eng-milvus','eng-milvus-minio','eng-milvus-etcd'],'lancedb':[]}
HEALTH={'opensearch':f'http://{os.environ.get("ENGINE_EVAL_HOST", "127.0.0.1")}:9200/_cluster/health?wait_for_status=yellow&timeout=1s','qdrant':'http://127.0.0.1:6333/readyz','weaviate':'http://eng-weaviate-client.eng-eval.svc.cluster.local:8080/v1/.well-known/ready','vespa':'http://127.0.0.1:8080/state/v1/health','milvus':'http://127.0.0.1:9091/healthz'}


def command(*args):
    return subprocess.run(args,check=True,capture_output=True,text=True).stdout


def vespa_backend_ready(component, health, expected_documents):
    db=component.get('documentdb',{}).get('product',{})
    return (health.get('status',{}).get('code')=='up'
            and component.get('matchengine',{}).get('status',{}).get('state')=='ONLINE'
            and db.get('status',{}).get('state')=='ONLINE'
            and db.get('status',{}).get('configState')=='OK'
            and all(db.get('documents',{}).get(k)==expected_documents for k in ('active','ready','total')))


def milvus_collection_ready(state):
    return (state.get('code')==0
            and state.get('data',{}).get('loadState')=='LoadStateLoaded'
            and state.get('data',{}).get('loadProgress')==100)


def milvus_load_status(endpoint, collection):
    # The schema has only its default partition. A metadata/status request,
    # not a search or an instruction to load/rebuild the collection.
    response=requests.post(endpoint+'/v2/vectordb/collections/get_load_state',
                           json={'collectionName':collection,'partitionNames':['_default']},
                           headers={'Request-Timeout':'2'},timeout=2)
    response.raise_for_status()
    return response.json()


def main(args):
    if socket.gethostname() != os.environ.get("ENGINE_EVAL_DEDICATED_HOST"):
        raise RuntimeError("Set ENGINE_EVAL_DEDICATED_HOST to the dedicated evaluation VM hostname")
    containers=CONTAINERS[args.engine]
    backend=None
    if args.engine=='vespa':
        services=command('docker','exec','eng-vespa','/opt/vespa/bin/vespa-model-inspect','service','searchnode')
        ports=re.findall(r'tcp/[^: ]+:(\d+) \(STATE HEALTH JSON HTTP\)',services)
        assert len(ports)==1,'This protocol requires exactly one search node'
        backend='http://localhost:'+ports[0]+'/state/v1/'
        expected_documents=json.loads(Path('/data/engine-evaluation/results/vespa-ingest.json').read_text())['documents']
    ready_observations=0
    started=time.monotonic()
    if args.engine=='lancedb':
        command('systemctl','stop','eng-eval-serving.service')
    elif args.engine=='weaviate':
        command('k3s','kubectl','scale','statefulset/weaviate','-n','eng-eval','--replicas=0')
        command('k3s','kubectl','wait','--for=delete','pod/weaviate-0','-n','eng-eval','--timeout=180s')
    else:
        command('docker','stop',*containers)
    if args.state=='filesystem_cold':
        command('sync')
        Path('/proc/sys/vm/drop_caches').write_text('3\n')
    if args.engine=='lancedb':
        # The embedded engine shares the wrapper process. This necessarily
        # rebuilds its exact facet sidecar too; report that different scope.
        root=Path('/data/engine-evaluation')
        code=Path(__file__).resolve().parents[1]
        ef=json.loads((root/'results/lancedb-selected.json').read_text())['selected_ef_search']
        command('systemd-run','--unit=eng-eval-serving','--collect','--property=WorkingDirectory='+str(code),'--setenv=OPENBLAS_NUM_THREADS=4','--setenv=OMP_NUM_THREADS=4','--setenv=TOKENIZERS_PARALLELISM=false',sys.executable,'-B',str(code/'src/serve.py'),'--engine','lancedb','--endpoint',str(root/'lancedb'),'--ef-search',str(ef))
    elif args.engine=='weaviate':
        command('k3s','kubectl','scale','statefulset/weaviate','-n','eng-eval','--replicas=1')
    else:
        command('docker','start',*reversed(containers))
    for attempt in range(450 if args.engine in {'vespa','milvus'} else 150):
        try:
            if args.engine=='lancedb':
                # TCP connect only: do not warm an index with a search.
                with socket.create_connection((f'{os.environ.get("ENGINE_EVAL_HOST", "127.0.0.1")}',8088),timeout=2):
                    ready=True
            elif args.engine=='postgres':
                ready=subprocess.run(['docker','exec','eng-postgres','pg_isready','-U','postgres'],capture_output=True).returncode==0
            else:
                response=requests.get(HEALTH[args.engine],timeout=2)
                ready=response.status_code==200
                if ready and args.engine=='opensearch':
                    ready=not response.json().get('timed_out',False)
                if ready and args.engine=='vespa':
                    ready=response.json()['status']['code']=='up'
                    health=json.loads(command('docker','exec','eng-vespa','curl','--fail','--max-time','2','-s',backend+'health'))
                    component=json.loads(command('docker','exec','eng-vespa','curl','--fail','--max-time','2','-s',backend+'custom/component'))
                    ready=ready and vespa_backend_ready(component,health,expected_documents)
                    ready_observations=ready_observations+1 if ready else 0
                elif ready and args.engine=='milvus':
                    load_status=milvus_load_status('http://127.0.0.1:19530','eng_esci')
                    ready=milvus_collection_ready(load_status)
                    ready_observations=ready_observations+1 if ready else 0
                elif args.engine in {'vespa','milvus'}:
                    ready_observations=0
            if args.engine in {'vespa','milvus'}:
                ready=ready and ready_observations>=2
            if ready:
                break
        except (requests.RequestException,ValueError,KeyError,OSError,subprocess.CalledProcessError):
            ready_observations=0
        time.sleep(2)
    else:
        raise RuntimeError('Engine restart readiness timed out')
    result={'engine':args.engine,'cache_state':args.state,'restart_to_health_seconds':time.monotonic()-started,'search_issued':False,'cold_scope':'native engine process; external serving/lexical/facet services remain warm','event':args.event}
    if args.engine=='vespa':
        result.update(readiness_protocol='vespa-backend-confirmation-v2',
                      readiness='Query container and proton up; matchengine and product documentdb ONLINE, config OK, full active/ready/total counts; two consecutive non-search polls',
                      backend_state_port=int(ports[0]),backend_health=health,
                      documentdb_status=component['documentdb']['product']['status'],
                      document_counts=component['documentdb']['product']['documents'])
    if args.engine=='lancedb':
        result['cold_scope']='embedded engine and serving process restarted; facet sidecar rebuilt before readiness; input parquet may be warm but index files are not deliberately read'
    if args.engine=='milvus':
        result['cold_scope']='Milvus, MinIO and etcd restarted; serving/facet/reranker sidecars remain warm'
        result.update(readiness_protocol='milvus-loaded-v1',
                      readiness='Service health and default partition Loaded at 100%; two consecutive non-search status polls',
                      collection='eng_esci',partitions=['_default'],collection_load_state=load_status['data'])
    if args.engine=='weaviate':
        result['cold_scope']='Weaviate pod recreated; Kubernetes control plane and external serving/reranker sidecars remain warm'
    root=Path('/data/engine-evaluation/results')
    with (root/(args.engine+'-cold-preparation.jsonl')).open('a') as stream:
        stream.write(json.dumps(result)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--engine',choices=list(CONTAINERS),required=True)
    parser.add_argument('--state',choices=['process_cold','filesystem_cold'],required=True)
    parser.add_argument('--event',type=int,required=True)
    main(parser.parse_args())
