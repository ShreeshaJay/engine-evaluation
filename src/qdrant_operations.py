"""Tiny independent Qdrant workflow fixtures; never full-catalog timings."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time
import requests


def main(args):
    report={'engine':'qdrant','version':'1.20.2','synthetic':True,'scale':'two documents per collection; workflow evidence only','started_utc':datetime.now(timezone.utc).isoformat(),'checks':[],'requests':[],'cleanup':{}}
    output=args.root/'results/qdrant-operations-fixture.json'
    owned=[]
    alias=False
    session=requests.Session()
    def save(): output.write_text(json.dumps(report,indent=2))
    def call(method,path,body=None,statuses=(200,201,202,204)):
        start=time.perf_counter()
        response=session.request(method,args.endpoint+path,json=body,timeout=60)
        report['requests'].append({'method':method,'path':path,'status':response.status_code,'seconds':time.perf_counter()-start})
        if response.status_code not in statuses: raise RuntimeError('Qdrant fixture HTTP '+str(response.status_code)+': '+response.text[:400])
        return response.json() if response.content else {}
    def create(name):
        call('GET','/collections/'+name,statuses=(404,))
        owned.append(name)
        call('PUT','/collections/'+name,{'vectors':{'first':{'size':3,'distance':'Dot'},'tokens':{'size':2,'distance':'Dot','multivector_config':{'comparator':'max_sim'}}},'shard_number':1,'replication_factor':1})
        save()
    def check(name,condition,**details):
        assert condition,name
        report['checks'].append({'capability':name,'passed':True,**details})
        save()
    name='eng_ops_v1'
    path='/collections/'+name
    def query(body): return call('POST',path+'/points/query',body)['result']['points']
    try:
        create(name)
        # Float matrix values avoid the integer-pair sparse representation's
        # ambiguous JSON shape in the tiny two-dimensional synthetic fixture.
        call('PUT',path+'/points?wait=true',{'points':[{'id':1,'vector':{'first':[1,0,0],'tokens':[[1.0,0.0],[0.0,1.0]]},'payload':{'text':'running cotton shirt','title':'shirt','synthetic_value':1}}, {'id':2,'vector':{'first':[0,1,0],'tokens':[[.5,.5]]},'payload':{'text':'cotton shirt','title':'cotton','synthetic_value':99}}]})
        for field in ['text','title']:
            call('PUT',path+'/index?wait=true',{'field_name':field,'field_schema':{'type':'text','tokenizer':'word','lowercase':True,'scoring':True}})
        call('PUT',path+'/vectors/second',{'dense':{'size':4,'distance':'Dot'}})
        call('PUT',path+'/points/vectors?wait=true',{'points':[{'id':1,'vector':{'second':[1,0,0,0]}},{'id':2,'vector':{'second':[0,1,0,0]}}]})
        check('online_named_vector_addition_and_backfill',query({'query':[1,0,0,0],'using':'second','limit':1})[0]['id']==1,qualification='Named-vector collection; main unnamed-vector catalog would require migration to this schema.')
        late=query({'query':[[1.0,0.0],[0.0,1.0]],'using':'tokens','limit':2})
        check('native_maxsim_late_interaction',late[0]['id']==1 and abs(late[0]['score']-2)<1e-6)
        call('POST',path+'/points/payload?wait=true',{'payload':{'new_field':'synthetic_added'},'points':[1]})
        call('PUT',path+'/index?wait=true',{'field_name':'new_field','field_schema':'keyword'})
        check('field_addition_and_indexing',query({'query':[1,0,0],'using':'first','filter':{'must':[{'key':'new_field','match':{'value':'synthetic_added'}}]},'limit':2})[0]['id']==1)
        text_query=lambda term:{'query':{'text':term},'using':'text','limit':2}
        check('unstemmed_query_does_not_match_run',not query(text_query('run')))
        call('DELETE',path+'/index/text?wait=true')
        call('PUT',path+'/index?wait=true',{'field_name':'text','field_schema':{'type':'text','tokenizer':'word','lowercase':True,'scoring':True,'stemmer':{'type':'snowball','language':'english'}}})
        check('analyzer_rebuild_to_stemming',query(text_query('run'))[0]['id']==1)
        prefetch=[{'query':{'text':'shirt'},'using':'text','limit':2},{'query':[1,0,0],'using':'first','limit':2}]
        check('native_rrf_fusion',len(query({'prefetch':prefetch,'query':{'rrf':{'k':60}},'limit':2}))==2)
        boosted=query({'prefetch':{'query':[1,0,0],'using':'first','limit':2},'query':{'formula':{'sum':['$score','synthetic_value']}},'limit':2})
        check('synthetic_numeric_formula_boost',boosted[0]['id']==2,synthetic=True)
        create('eng_ops_v2')
        call('PUT','/collections/eng_ops_v2/points?wait=true',{'points':[{'id':3,'vector':{'first':[1,0,0]},'payload':{'text':'synthetic replacement'}}]})
        assert not any(x['alias_name']=='eng_ops_live' for x in call('GET','/aliases')['result']['aliases'])
        call('POST','/collections/aliases',{'actions':[{'create_alias':{'collection_name':name,'alias_name':'eng_ops_live'}}]})
        alias=True
        call('POST','/collections/aliases',{'actions':[{'delete_alias':{'alias_name':'eng_ops_live'}},{'create_alias':{'collection_name':'eng_ops_v2','alias_name':'eng_ops_live'}}]})
        live=call('POST','/collections/eng_ops_live/points/query',{'query':[1,0,0],'using':'first','limit':2})['result']['points']
        check('atomic_blue_green_alias_switch',[x['id'] for x in live]==[3])
    except Exception as exc:
        report['failure']={'type':type(exc).__name__,'detail':str(exc)[:800]}
        raise
    finally:
        if alias: call('POST','/collections/aliases',{'actions':[{'delete_alias':{'alias_name':'eng_ops_live'}}]})
        for collection in reversed(owned):
            call('DELETE','/collections/'+collection,statuses=(200,404))
            call('GET','/collections/'+collection,statuses=(404,))
            report['cleanup'][collection]='deleted_absence_verified'
        save()
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--endpoint',default='http://127.0.0.1:6333')
    main(parser.parse_args())
