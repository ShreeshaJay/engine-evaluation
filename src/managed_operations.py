"""Independent tiny synthetic fixtures for schema, analyzers and migration.

No catalog data and no performance claims. One selected provider, at most 500
HTTP calls, and only resources proved absent before recording creation intent.
Always delete owned fixtures, retaining results and cleanup evidence.
"""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import time
import requests
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
from managed import TurbopufferIndex


class Fixture:
    def __init__(self,args):
        self.args=args
        self.provider=args.engine
        self.owned=[]
        self.report={'engine':self.provider,'synthetic':True,'scale':'two synthetic documents; no full-corpus timing claims','started_utc':datetime.now(timezone.utc).isoformat(),'checks':[],'requests':[],'resources':self.owned,'cleanup':{}}
        self.headers={'Authorization':'Bearer '+os.environ['TURBOPUFFER_API_KEY']} if self.provider=='turbopuffer' else {'Api-Key':os.environ['PINECONE_API_KEY'],'X-Pinecone-Api-Version':'2026-07'}
    def save(self):
        self.args.output.parent.mkdir(parents=True,exist_ok=True)
        self.args.output.write_text(json.dumps(self.report,indent=2))
    def call(self,method,url,body=None,accepted=(200,201,202,204)):
        if len(self.report['requests'])>=500 and not getattr(self,'cleaning',False): raise RuntimeError('Synthetic fixture request cap reached')
        start=time.monotonic()
        response=requests.request(method,url,json=body,headers=self.headers,timeout=60,allow_redirects=False)
        self.report['requests'].append({'method':method,'status':response.status_code,'seconds':time.monotonic()-start})
        if response.status_code not in accepted:
            detail=response.text[:1000]
            for key in ('TURBOPUFFER_API_KEY','PINECONE_API_KEY'):
                if os.environ.get(key): detail=detail.replace(os.environ[key],'[REDACTED]')
            raise RuntimeError(f'{self.provider} operations fixture HTTP {response.status_code}: {detail}')
        return response.status_code,response.json() if response.content else {}
    def wait(self,label,predicate):
        start=time.monotonic()
        for attempt in range(120):
            if predicate():
                self.report['checks'].append({'capability':label,'passed':True,'observed_within_seconds':time.monotonic()-start})
                self.save()
                return
            time.sleep(1)
        raise RuntimeError('Fixture condition timed out: '+label)
    def intent(self,url,lookup):
        status,_=self.call('GET',lookup,accepted=(404,))
        assert status==404
        self.owned.append({'url':url,'lookup':lookup,'status':'creation_intent'})
        self.save()
    def cleanup(self):
        self.cleaning=True
        for resource in reversed(self.owned):
            try:
                self.call('DELETE',resource['url'],accepted=(200,202,204,404))
                for attempt in range(60):
                    status,_=self.call('GET',resource['lookup'],accepted=(200,404))
                    if status==404: break
                    time.sleep(1)
                assert status==404
                resource['status']='deleted_absence_verified'
                self.report['cleanup'][resource['url']]='deleted_absence_verified'
            except Exception as exc:
                self.report['cleanup'][resource['url']]=type(exc).__name__
        self.save()


def turbopuffer(f):
    base='https://gcp-us-east4.turbopuffer.com'
    name='eng-eval-ops-20261126'
    path=base+'/v2/namespaces/'+name
    f.intent(path,base+'/v1/namespaces/'+name+'/metadata')
    schema={'text':{'type':'string','full_text_search':TurbopufferIndex.text_config},'title':{'type':'string','full_text_search':TurbopufferIndex.text_config},'vector':{'type':'[3]f32','ann':True},'second_vector':{'type':'[4]f32','ann':True}}
    rows=[{'id':'a','text':'running cotton shirt','title':'shirt','color':'red','synthetic_value':1,'vector':[1.,0.,0.],'second_vector':[1.,0.,0.,0.]},{'id':'b','text':'cotton shirt','title':'cotton','color':'blue','synthetic_value':99,'vector':[0.,1.,0.],'second_vector':[0.,1.,0.,0.]}]
    f.call('POST',path,{'upsert_rows':rows,'schema':schema,'distance_metric':'cosine_distance'})
    def query(body): return f.call('POST',path+'/query',body)[1]
    f.wait('second_vector_with_different_dimension',lambda:query({'rank_by':['second_vector','ANN',[1.,0.,0.,0.]],'top_k':1})['rows'][0]['id']=='a')
    f.call('POST',path,{'patch_rows':[{'id':'a','color':None,'added_field':'synthetic_new_field'}]})
    f.wait('field_addition_and_missing_restoration_preserve_vector',lambda:query({'rank_by':['vector','ANN',[1.,0.,0.]],'filters':['color','Eq',None],'top_k':1})['rows'][0]['id']=='a')
    boost=query({'rank_by':['Sum',[['text','BM25','shirt'],['Max',[0,['Attribute','synthetic_value']]]]],'top_k':2})
    assert boost['rows'][0]['id']=='b'
    f.report['checks'].append({'capability':'synthetic_numeric_business_boost','passed':True,'synthetic':True})
    weighted=query({'rank_by':['Sum',[['Product',5,['title','BM25','shirt']],['text','BM25','shirt']]],'top_k':2})
    assert weighted['rows'][0]['id']=='a'
    f.report['checks'].append({'capability':'weighted_multi_field_bm25','passed':True,'bm25f_claim':False})
    assert not query({'rank_by':['text','BM25','run'],'top_k':2})['rows']
    f.call('POST',path,{'schema':{'text':{'type':'string','full_text_search':{**TurbopufferIndex.text_config,'stemming':True}}}})
    f.wait('online_analyzer_change_to_stemming',lambda:bool(query({'rank_by':['text','BM25','run'],'top_k':2})['rows']))
    fused=query({'queries':[{'rank_by':['vector','ANN',[1.,0.,0.]],'top_k':2},{'rank_by':['text','BM25','shirt'],'top_k':2}],'rerank_by':['RRF',{'rank_constant':60}],'limit':2})
    combined=fused['results'][0]['rows']
    assert {r['id'] for r in combined}=={'a','b'} and all(r['$dist']>0 for r in combined)
    f.report['checks'].append({'capability':'native_multi_query_rrf','passed':True,'rank_constant':60,'qualification':'Common full-corpus fusion remains the identical shared implementation for every engine.'})
    f.call('POST',path,{'schema':{'text':{'type':'string','full_text_search':{**TurbopufferIndex.text_config,'stemming':True},'fuzzy':True}}})
    f.wait('native_fuzzy_substring_filter',lambda:bool(query({'rank_by':['vector','ANN',[1.,0.,0.]],'filters':['text','Fuzzy','runnimg',{'max_edit_distance':[{'min_query_chars':6,'distance':1}],'case_sensitive':False}],'top_k':2})['rows']))
    target=base+'/v2/namespaces/'+name+'-copy'
    f.intent(target,base+'/v1/namespaces/'+name+'-copy/metadata')
    f.call('POST',target,{'copy_from_namespace':name})
    f.wait('namespace_copy_for_application_routing_swap',lambda:f.call('POST',target+'/query',{'aggregate_by':{'count':['Count']}})[1]['aggregations']['count']==2)
    f.report['checks'].append({'capability':'native_alias','status':'not_demonstrated','qualification':'Copy verified; application routing is not an atomic vendor alias.'})


def pinecone(f):
    name='eng-eval-ops-20261126'
    control='https://api.pinecone.io/indexes/'+name
    f.intent(control,control)
    fields={'text':{'type':'string','full_text_search':{}},'stemmed':{'type':'string','full_text_search':{'stemming':True,'language':'english'}},'title':{'type':'string','full_text_search':{}},'embedding':{'type':'dense_vector','dimension':3,'metric':'cosine'},'second_embedding':{'type':'dense_vector','dimension':4,'metric':'cosine'}}
    creation={'name':name,'deployment':{'deployment_type':'managed','cloud':'gcp','region':'us-central1'},'read_capacity':{'mode':'OnDemand'},'deletion_protection':'disabled','schema':{'fields':fields}}
    status,rejection=f.call('POST','https://api.pinecone.io/indexes',creation,accepted=(400,))
    assert 'at most one dense_vector field' in rejection.get('error',{}).get('message','')
    f.report['checks'].append({'capability':'multiple_dense_fields_in_one_index','supported':False,'observed_status':status,'evidence':rejection['error']['message']})
    del fields['second_embedding']
    _,created=f.call('POST','https://api.pinecone.io/indexes',creation)
    f.wait('index_creation',lambda:f.call('GET',control)[1].get('status',{}).get('ready'))
    host=created['host']
    assert host.endswith('.pinecone.io') and '/' not in host
    base='https://'+host
    path=base+'/namespaces/v1/documents/'
    rows=[{'_id':'a','text':'running cotton shirt','stemmed':'running cotton shirt','title':'shirt','color':'red','embedding':[1.,0.,0.]},{'_id':'b','text':'cotton shirt','stemmed':'cotton shirt','title':'cotton','color':'blue','embedding':[0.,1.,0.]}]
    f.call('POST',path+'upsert',{'documents':rows})
    def query(score,filter=None,namespace='v1'):
        body={'score_by':[score],'top_k':10,'include_fields':[]}
        if filter: body['filter']=filter
        return f.call('POST',base+'/namespaces/'+namespace+'/documents/search',body)[1]['matches']
    f.wait('initial_vector_visibility',lambda:bool(query({'type':'dense_vector','fields':['embedding'],'values':[1.,0.,0.]})))
    f.wait('stemming_opt_in',lambda:bool(query({'type':'text','fields':['stemmed'],'query':'run'})))
    assert not query({'type':'text','fields':['text'],'query':'run'})
    assert query({'type':'query_string','query':'text:(shrit~2)'})
    f.report['checks'].append({'capability':'fuzzy_query_string','passed':True})
    weighted=query({'type':'query_string','query':'title:(shirt)^5 OR text:(shirt)'})
    assert weighted[0]['_id']=='a'
    f.report['checks'].append({'capability':'weighted_multi_field_bm25','passed':True,'bm25f_claim':False})
    f.call('POST',path+'update',{'documents':[{'_id':'a','_remove_fields':['color'],'added_field':'synthetic_new_field'}]})
    f.wait('field_addition_and_missing_restoration',lambda:bool(query({'type':'dense_vector','fields':['embedding'],'values':[1.,0.,0.]},{'color':{'$exists':False}})))
    f.call('POST',base+'/namespaces/v2/documents/upsert',{'documents':[{**rows[0],'_id':'replacement'}]})
    f.wait('replacement_namespace_visibility',lambda:bool(query({'type':'text','fields':['text'],'query':'shirt'},namespace='v2')))
    alias=base+'/namespace-aliases/eng-live'
    f.call('POST',base+'/namespace-aliases',{'name':'eng-live','target_namespace':'v1'})
    assert len(query({'type':'text','fields':['text'],'query':'shirt'},namespace='eng-live'))==2
    f.call('PATCH',alias,{'target_namespace':'v2'})
    assert [r['_id'] for r in query({'type':'text','fields':['text'],'query':'shirt'},namespace='eng-live')]==['replacement']
    f.report['checks'].append({'capability':'atomic_read_namespace_alias_switch','passed':True})
    f.call('DELETE',alias)
    replacement_name=name+'-model-v2'
    replacement_control='https://api.pinecone.io/indexes/'+replacement_name
    f.intent(replacement_control,replacement_control)
    _,replacement=f.call('POST','https://api.pinecone.io/indexes',{**creation,'name':replacement_name,'schema':{'fields':{'text':fields['text'],'embedding':{'type':'dense_vector','dimension':4,'metric':'cosine'}}}})
    f.wait('replacement_model_index_ready',lambda:f.call('GET',replacement_control)[1].get('status',{}).get('ready'))
    replacement_host=replacement['host']
    assert replacement_host.endswith('.pinecone.io') and '/' not in replacement_host
    replacement_base='https://'+replacement_host
    f.call('POST',replacement_base+'/namespaces/v1/documents/upsert',{'documents':[{'_id':r['_id'],'text':r['text'],'embedding':r['embedding']+[0.]} for r in rows]})
    f.wait('changed_model_dimension_requires_separate_index',lambda:len(f.call('POST',replacement_base+'/namespaces/v1/documents/search',{'score_by':[{'type':'dense_vector','fields':['embedding'],'values':[1.,0.,0.,0.]}],'top_k':2,'include_fields':[]})[1]['matches'])==2)
    f.report['checks'].append({'capability':'cross_index_model_migration','passed':True,'qualification':'Create a separate index and rewrite vectors; application routing switch, not the within-index namespace alias.'})


def main(args):
    fixture=Fixture(args)
    try:
        (turbopuffer if args.engine=='turbopuffer' else pinecone)(fixture)
    except Exception as exc:
        fixture.report['failure']={'type':type(exc).__name__,'detail':str(exc)[:500]}
    finally:
        fixture.cleanup()
    print(json.dumps(fixture.report),flush=True)
    assert not fixture.report.get('failure'), 'Operations fixture failed; evidence preserved'
    assert all(x['status']=='deleted_absence_verified' for x in fixture.owned)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--engine',choices=['turbopuffer','pinecone'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args())
