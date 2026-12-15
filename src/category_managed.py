"""Scoped managed resource ownership for the separate category extension."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time
from managed_control import call


def main(args):
    root=args.root
    name='eng-category-'+args.phase+'-20261211'
    provider=args.provider
    endpoint='https://gcp-us-east4.turbopuffer.com'
    control='https://api.pinecone.io/indexes'
    target=control+'/'+name if provider=='pinecone' else endpoint+'/v2/namespaces/'+name
    path=root/'results'/f'{provider}-{args.phase}-resource.json'
    if args.action=='access':
        result=call(provider,'GET',control if provider=='pinecone' else endpoint+'/v1/namespaces')
        value={'provider':provider,'read_only':True,'access_ok':True,'listed_count':len(result.get('indexes',result.get('namespaces',[]))),'checked_utc':datetime.now(timezone.utc).isoformat()}
        path=root/'results'/f'{provider}-access.json'
    elif args.action=='create':
        admission=json.loads((root/'managed-meter/admission.json').read_text())
        assert admission['scope']=='category-extension-20261211'
        assert 0<admission[provider]['usage_cap_usd']<=41
        assert not path.exists(),'Existing ownership record; inspect instead of adopting'
        if provider=='pinecone':
            assert not any(x['name']==name for x in call(provider,'GET',control)['indexes'])
        else:
            # list is sufficient only when the complete single page is returned.
            listing=call(provider,'GET',endpoint+'/v1/namespaces')
            assert not listing.get('next_cursor')
            assert not any(x.get('id')==name for x in listing.get('namespaces',[]))
        value={'provider':provider,'name':name,'phase':args.phase,'status':'creation_intent','at_utc':datetime.now(timezone.utc).isoformat(),'region':'gcp/us-central1' if provider=='pinecone' else 'gcp/us-east4'}
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value,indent=2))
        if provider=='pinecone':
            result=call(provider,'POST',control,{'name':name,'deployment':{'deployment_type':'managed','cloud':'gcp','region':'us-central1'},'read_capacity':{'mode':'OnDemand'},'deletion_protection':'disabled','schema':{'fields':{'text':{'type':'string','full_text_search':{}},'embedding':{'type':'dense_vector','dimension':768,'metric':'cosine'}}}})
            host=result['host']; assert host.endswith('.pinecone.io') and '/' not in host
            value['endpoint']='https://'+host
            path.write_text(json.dumps(value,indent=2))
            for _ in range(120):
                if call(provider,'GET',target).get('status',{}).get('ready'): break
                time.sleep(2)
            else: raise RuntimeError('Managed creation readiness timeout')
        else: value['endpoint']=endpoint
        value['status']='ready_or_reserved_for_first_upsert'
    else:
        value=json.loads(path.read_text())
        assert value['provider']==provider and value['name']==name and value['phase']==args.phase
        call(provider,'DELETE',target,accepted=(200,202,204,404))
        for _ in range(120):
            listing=call(provider,'GET',control if provider=='pinecone' else endpoint+'/v1/namespaces')
            assert not listing.get('next_cursor'),'Refuse absence claim on paginated list'
            records=listing.get('indexes',listing.get('namespaces',[]))
            if not any(x.get('name',x.get('id'))==name for x in records):
                value.update(status='deleted_and_absence_verified',deleted_utc=datetime.now(timezone.utc).isoformat())
                break
            time.sleep(2)
        else: raise RuntimeError('Managed deletion absence not verified')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2))
    print(json.dumps(value))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--provider',choices=['pinecone','turbopuffer'],required=True)
    p.add_argument('--phase',choices=['baseline','category','fixture'],default='fixture')
    p.add_argument('--action',choices=['access','create','delete'],required=True)
    main(p.parse_args())
