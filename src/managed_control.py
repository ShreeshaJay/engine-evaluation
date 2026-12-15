"""Create only the admitted full study resource; explicit ownership before writes.

Run with injected credentials. Does not print keys or raw responses. Existing
resources are never adopted implicitly. Teardown accepts only this exact name
and a matching ownership record created by this script.
"""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import time
import requests

NAME='eng-esci-20261126'


def call(provider,method,url,payload=None,accepted=(200,201,202,204)):
    headers=({'Authorization':'Bearer '+os.environ['TURBOPUFFER_API_KEY']} if provider=='turbopuffer' else {'Api-Key':os.environ['PINECONE_API_KEY'],'X-Pinecone-Api-Version':'2026-07'})
    response=requests.request(method,url,headers=headers,json=payload,timeout=60,allow_redirects=False)
    if response.status_code not in accepted:
        # Control-plane errors need only status here; do not echo responses.
        raise RuntimeError(f'{provider} control-plane HTTP {response.status_code}')
    return response.json() if response.content else {}


def main(args):
    root=args.root
    meter=root/'managed-meter'
    admitted=json.loads((meter/'admission.json').read_text())
    assert 0<admitted[args.provider]['usage_cap_usd']<150
    path=root/'results'/(args.provider+'-resource.json')
    provider=args.provider
    control='https://api.pinecone.io/indexes'
    tp='https://gcp-us-east4.turbopuffer.com'
    resource=control+'/'+NAME if provider=='pinecone' else tp+'/v2/namespaces/'+NAME
    if args.action=='create':
        assert not path.exists(),'Ownership record already exists; inspect before retry'
        if provider=='pinecone':
            existing=call(provider,'GET',control)['indexes']
            assert not any(x['name']==NAME for x in existing),'Refusing existing index'
        else:
            # An exact metadata lookup avoids depending on list pagination.
            headers={'Authorization':'Bearer '+os.environ['TURBOPUFFER_API_KEY']}
            lookup=requests.get(tp+'/v1/namespaces/'+NAME+'/metadata',headers=headers,timeout=30,allow_redirects=False)
            assert lookup.status_code==404,'Refusing nonempty/unknown namespace state'
        record={'provider':provider,'name':NAME,'status':'creation_intent','at_utc':datetime.now(timezone.utc).isoformat(),'region':'gcp/us-central1' if provider=='pinecone' else 'gcp/us-east4','usage_cap_usd':admitted[provider]['usage_cap_usd']}
        path.write_text(json.dumps(record,indent=2))
        if provider=='pinecone':
            result=call(provider,'POST',control,{'name':NAME,'deployment':{'deployment_type':'managed','cloud':'gcp','region':'us-central1'},'read_capacity':{'mode':'OnDemand'},'deletion_protection':'disabled','schema':{'fields':{'text':{'type':'string','full_text_search':{}},'embedding':{'type':'dense_vector','dimension':768,'metric':'cosine'}}}})
            host=result['host']
            assert host.endswith('.pinecone.io') and '/' not in host
            record.update(endpoint='https://'+host,status='created_waiting_ready')
            path.write_text(json.dumps(record,indent=2))
            for attempt in range(120):
                if call(provider,'GET',resource).get('status',{}).get('ready'):
                    break
                time.sleep(2)
            else:
                raise RuntimeError('Control-plane readiness deadline exceeded')
            record['status']='ready_empty'
        else:
            # First admitted upsert creates the namespace. Persist ownership
            # before that write so interrupted ingestion is still recoverable.
            record.update(endpoint=tp,status='reserved_first_upsert_creates_namespace')
        path.write_text(json.dumps(record,indent=2))
    else:
        record=json.loads(path.read_text())
        assert record['provider']==provider and record['name']==NAME
        call(provider,'DELETE',resource,accepted=(200,202,204,404))
        for attempt in range(120):
            if provider=='pinecone':
                empty=not any(x['name']==NAME for x in call(provider,'GET',control)['indexes'])
            else:
                response=requests.get(tp+'/v1/namespaces/'+NAME+'/metadata',headers={'Authorization':'Bearer '+os.environ['TURBOPUFFER_API_KEY']},timeout=30,allow_redirects=False)
                empty=response.status_code==404
            if empty:
                record['status']='deleted_and_absence_verified'
                record['deleted_utc']=datetime.now(timezone.utc).isoformat()
                path.write_text(json.dumps(record,indent=2))
                break
            time.sleep(2)
        else:
            raise RuntimeError('Resource deletion not confirmed')
    print(json.dumps(record),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--provider',choices=['pinecone','turbopuffer'],required=True)
    parser.add_argument('--action',choices=['create','delete'],required=True)
    main(parser.parse_args())
