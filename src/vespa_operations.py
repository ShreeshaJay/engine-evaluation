"""Two-document Vespa schema/model migration before any corpus ingestion.

Uses independent document types in the owned, initially empty application.
Restores the original package and removes the fixture schemas on completion.
Deployment and two-document timings are not catalog migration estimates.
"""
import os
import argparse
from datetime import datetime,timezone,timedelta
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import time
import xml.etree.ElementTree as ET
import requests


def schema(name,stem='none',extended=False):
    fields=''
    rank=''
    if extended:
        fields='''field added_field type string { indexing: attribute | summary
      match { exact
        cased
      }
    }
    field second type tensor<float>(x[4]) { indexing: attribute | summary }'''
        rank='''rank-profile second_rank {
    inputs { query(q4) tensor<float>(x[4]) }
    first-phase { expression: sum(query(q4)*attribute(second)) }
  }'''
    return '''schema NAME {
  document NAME {
    field product_id type string { indexing: attribute | summary
      match { exact
        cased
      }
    }
    field text type string { indexing: index | summary
      index: enable-bm25
      stemming: STEM
    }
    field title type string { indexing: index | summary
      index: enable-bm25
      stemming: none
    }
    field synthetic_value type long { indexing: attribute | summary }
    field first type tensor<float>(x[3]) { indexing: attribute | summary }
    FIELDS
  }
  fieldset default { fields: text }
  rank-profile lexical { first-phase { expression: bm25(text) } }
  rank-profile weighted { first-phase { expression: 4*bm25(title)+bm25(text) } }
  rank-profile synthetic_boost { first-phase { expression: attribute(synthetic_value) } }
  rank-profile first_rank {
    inputs { query(q3) tensor<float>(x[3]) }
    first-phase { expression: sum(query(q3)*attribute(first)) }
  }
  RANK
}'''.replace('NAME',name).replace('STEM',stem).replace('FIELDS',fields).replace('RANK',rank)


def main(args):
    if socket.gethostname() != os.environ.get("ENGINE_EVAL_DEDICATED_HOST"):
        raise RuntimeError("Set ENGINE_EVAL_DEDICATED_HOST to the dedicated evaluation VM hostname")
    assert args.root.resolve()==Path('/data/engine-evaluation')
    for unit in ['eng-eval-serving','eng-eval-server-initial','eng-eval-server-final']:
        assert subprocess.run(['systemctl','is-active','--quiet',unit]).returncode!=0,'Active measurement'
    package=args.root/'vespa-package'
    service_path=package/'services.xml'
    original_services=service_path.read_bytes()
    original_product=(package/'schemas/product.sd').read_bytes()
    override=package/'validation-overrides.xml'
    assert not override.exists(),'Unexpected pre-existing validation overrides'
    names=['eng_ops_v1','eng_ops_v2']
    assert all(not (package/'schemas'/(n+'.sd')).exists() for n in names)
    report={'engine':'vespa','version':'8.788.13','synthetic':True,
        'scale':'two synthetic documents per schema; no full-catalog migration or availability claim',
        'started_utc':datetime.now(timezone.utc).isoformat(),'checks':[],'deployments':[],'cleanup':{}}
    output=args.root/'results/vespa-operations-fixture.json'
    session=requests.Session()
    touched=False
    deployed=[]
    def save(): output.write_text(json.dumps(report,indent=2))
    def call(method,path,body=None):
        r=session.request(method,args.endpoint+path,json=body,timeout=120)
        r.raise_for_status()
        return r.json()
    def query(name,where='true',ranking='unranked',**params):
        result=call('POST','/search/',{'yql':f'select product_id from {name} where {where}','hits':10,'ranking':ranking,'timeout':'60s','language':'en',**params})['root']
        assert not result.get('errors'),result.get('errors')
        assert result.get('coverage',{}).get('coverage',100)==100
        return result
    def ids(result): return [r['fields']['product_id'] for r in result.get('children',[])]
    def check(name,condition,**details):
        assert condition,name
        report['checks'].append({'capability':name,'passed':True,**details})
        save()
    def wait(condition):
        deadline=time.monotonic()+300
        last=None
        while time.monotonic()<deadline:
            try:
                if condition(): return
            except (requests.RequestException,AssertionError,KeyError) as exc:
                last=type(exc).__name__
            time.sleep(1)
        raise TimeoutError('Fixture readiness/visibility deadline; last error '+str(last))
    def deploy(label):
        entry={'stage':label,'started_utc':datetime.now(timezone.utc).isoformat(),'steps':[]}
        report['deployments'].append(entry)
        save()
        for action in ['prepare','activate']:
            start=time.monotonic()
            command=['docker','exec','eng-vespa','/opt/vespa/bin/vespa-deploy',action]
            if action=='prepare': command.append('/app')
            result=subprocess.run(command,capture_output=True,text=True,timeout=600)
            entry['steps'].append({'action':action,'seconds':time.monotonic()-start,'exit_code':result.returncode,'output':result.stdout+result.stderr})
            save()
            if result.returncode: raise RuntimeError('Vespa fixture deployment failed: '+label+'/'+action)
    def configure(types):
        root=ET.fromstring(original_services)
        documents=root.find('./content/documents')
        assert documents is not None
        for name in types: ET.SubElement(documents,'document',{'type':name,'mode':'index'})
        service_path.write_bytes(ET.tostring(root,encoding='utf-8',xml_declaration=True))
    assert query('product')['fields']['totalCount']==0,'Must run before corpus ingestion'
    documents=[{'product_id':'a','text':'running cotton shirt','title':'shirt','synthetic_value':1,'first':{'values':[1,0,0]}},
               {'product_id':'b','text':'cotton shirt','title':'cotton','synthetic_value':99,'first':{'values':[0,1,0]}}]
    try:
        touched=True
        configure(names[:1])
        (package/'schemas/eng_ops_v1.sd').write_text(schema(names[0]))
        deployed.append(names[0])
        deploy('original_three_dimension_schema')
        wait(lambda:query(names[0])['fields']['totalCount']==0)
        for doc in documents: call('POST',f'/document/v1/eng/{names[0]}/docid/'+doc['product_id'],{'fields':doc})
        wait(lambda:query(names[0])['fields']['totalCount']==2)
        check('unstemmed_query_does_not_match_shirts',not ids(query(names[0],'text contains "shirts"','lexical')))
        # BM25(title) needs a query term searching title, not only text.
        weighted_query='text contains "shirt" or title contains "shirt"'
        weighted=query(names[0],weighted_query,'weighted')
        check('weighted_field_scoring',ids(weighted)[0]=='a',query=weighted_query,
              returned_ids=ids(weighted),
              qualification='Weighted BM25 fields with both fields searched, not a claim of BM25F semantics.')
        check('synthetic_business_boost',ids(query(names[0],ranking='synthetic_boost'))[0]=='b',synthetic=True)
        (package/'schemas/eng_ops_v1.sd').write_text(schema(names[0],extended=True))
        deploy('add_scalar_and_second_vector_field')
        wait(lambda:query(names[0],ranking='second_rank',**{'input.query(q4)':[1,0,0,0]})['fields']['totalCount']==2)
        for i,doc in enumerate(documents):
            value=[1,0,0,0] if i==0 else [0,1,0,0]
            call('PUT',f'/document/v1/eng/{names[0]}/docid/'+doc['product_id'],{'fields':{'added_field':{'assign':'synthetic_added'},'second':{'assign':{'values':value}}}})
        wait(lambda:query(names[0],'added_field contains "synthetic_added"')['fields']['totalCount']==2)
        check('scalar_field_addition',True)
        check('online_second_vector_addition_and_backfill',ids(query(names[0],ranking='second_rank',**{'input.query(q4)':[1,0,0,0]}))[0]=='a')
        check('original_vector_retained',ids(query(names[0],ranking='first_rank',**{'input.query(q3)':[1,0,0]}))[0]=='a')
        configure(names)
        (package/'schemas/eng_ops_v2.sd').write_text(schema(names[1],stem='best',extended=True))
        deployed.append(names[1])
        deploy('blue_green_stemmed_schema')
        wait(lambda:query(names[1])['fields']['totalCount']==0)
        for i,doc in enumerate(documents):
            second=[1,0,0,0] if i==0 else [0,1,0,0]
            call('POST',f'/document/v1/eng/{names[1]}/docid/'+doc['product_id'],{'fields':{**doc,'second':{'values':second}}})
        # Default English kStem does not necessarily conflate running/run.
        # This explicit plural fixture exercises observed shirt/shirts behavior.
        wait(lambda:set(ids(query(names[1],'text contains "shirts"','lexical')))=={'a','b'})
        check('analyzer_change_by_new_schema_and_refeed',True,query='shirts',indexed_term='shirt',
              qualification='Two-document refeed into the default English kStem schema; original unstemmed schema remains queryable. No claim that every inflection conflates.')
        check('blue_green_explicit_query_source_switch',not ids(query(names[0],'text contains "shirts"','lexical')) and set(ids(query(names[1],'text contains "shirts"','lexical')))=={'a','b'},qualification='Application chooses the query source; no native atomic collection alias or traffic availability claim.')
    except Exception as exc:
        report['failure']={'type':type(exc).__name__,'detail':str(exc)[:800]}
        save()
        raise
    finally:
        try:
            if touched:
                # Only these newly created fixture types are removed. The
                # original corpus schema and services are restored byte-for-byte.
                service_path.write_bytes(original_services)
                for name in deployed: (package/'schemas'/(name+'.sd')).unlink(missing_ok=True)
                until=(datetime.now(timezone.utc)+timedelta(days=1)).date().isoformat()
                override.write_text(f'<validation-overrides><allow until="{until}" comment="Remove only the two owned synthetic fixture schemas">schema-removal</allow></validation-overrides>')
                deploy('remove_fixture_schemas_restore_original')
                wait(lambda:query('product')['fields']['totalCount']==0)
                override.unlink()
                deploy('remove_temporary_fixture_override')
                assert (package/'schemas/product.sd').read_bytes()==original_product
                report['cleanup']={'fixture_schemas_removed':True,'original_services_restored':service_path.read_bytes()==original_services,'original_product_sha256':hashlib.sha256(original_product).hexdigest(),'temporary_override_removed':True,'original_catalog_empty':True}
                save()
        finally:
            session.close()
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--endpoint',default='http://127.0.0.1:8080')
    main(parser.parse_args())
