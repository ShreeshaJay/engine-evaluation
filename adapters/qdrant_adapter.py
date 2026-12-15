"""Qdrant 1.20.2 unquantized HNSW, native payload BM25 and exact facets.

Version 1.20 added BM25 scoring directly to full-text payload indexes.
Product IDs are retained in payload; UUID5 is only the point key.
"""
import os
import time
import uuid
import numpy as np
from opensearch import OpenSearchIndex,tokens


def point_id(product_id):
    return str(uuid.uuid5(uuid.NAMESPACE_URL,'engine-eval:product:'+str(product_id)))


def predicate(filters=None):
    clauses=[]
    for field,value in (filters or {}).items():
        if field=='synthetic_value':
            clauses.append({'key':field,'range':value})
        else:
            clauses.append({'key':field,'match':{'any':value} if isinstance(value,list) else {'value':value}})
    return {'must':clauses}


class QdrantIndex(OpenSearchIndex):
    backend='qdrant'
    external_bm25=False

    def __init__(self,endpoint=f'http://{os.environ.get("ENGINE_EVAL_HOST", "127.0.0.1")}:6333',name='eng-esci',dim=768,ef_search=100):
        super().__init__(endpoint,name,dim,ef_search)
        self.path='/collections/'+name

    def create(self):
        self.request('PUT',self.path,{'vectors':{'size':self.dim,'distance':'Dot','on_disk':False},'shard_number':1,'replication_factor':1,'hnsw_config':{'m':16,'ef_construct':128},'on_disk_payload':True})
        for field in ['id','brand','color','brand_practical','color_practical','lexical_tokens',*getattr(self,'category_fields',())]:
            self.request('PUT',self.path+'/index?wait=true',{'field_name':field,'field_schema':'keyword'})
        for field,kind in [('synthetic_value','integer'),('synthetic_in_stock','bool')]:
            self.request('PUT',self.path+'/index?wait=true',{'field_name':field,'field_schema':kind})
        self.request('PUT',self.path+'/index?wait=true',{'field_name':'text','field_schema':{'type':'text','tokenizer':'word','lowercase':True,'scoring':True}})

    def upsert(self,rows,vectors):
        points=[{'id':point_id(row['id']),'vector':np.asarray(v).tolist(),'payload':{**{k:x for k,x in row.items() if x is not None},'lexical_tokens':tokens(row.get('text',''))}} for row,v in zip(rows,vectors)]
        return self.request('PUT',self.path+'/points?wait=true',{'points':points})

    def refresh(self):
        deadline=time.monotonic()+3600
        while time.monotonic()<deadline:
            info=self.request('GET',self.path)['result']
            if info['status']=='green' and info['optimizer_status']=='ok':
                return info
            time.sleep(2)
        raise TimeoutError('Qdrant optimizer readiness exceeded one hour')

    def vector(self,query,k=100,filters=None):
        result=self.request('POST',self.path+'/points/query',{'query':np.asarray(query).tolist(),'limit':k,'filter':predicate(filters),'params':{'hnsw_ef':max(k,self.ef_search)},'with_payload':['id'],'with_vector':False})
        return [(p['payload']['id'],p['score']) for p in result['result']['points']]

    def lexical(self,text,k=100,filters=None):
        result=self.request('POST',self.path+'/points/query',{'query':{'text':{'query':text,'scoring':{'bm25':{'k':1.2,'b':.75}}}},'using':'text','limit':k,'filter':predicate(filters),'with_payload':['id'],'with_vector':False})
        return [(p['payload']['id'],p['score']) for p in result['result']['points']]

    def facets(self,text=None,filters=None,practical=False,fields=None,limit=20,include_ranges=True):
        filters=dict(filters or {})
        if text is not None:
            filters['lexical_tokens']=tokens(text)
        result={}
        for field in fields or (['brand_practical','color_practical'] if practical else ['brand','color']):
            other={k:v for k,v in filters.items() if k not in {field,field.removesuffix('_practical')}}
            enumeration_limit=102 if practical else 300000
            hits=self.request('POST',self.path+'/facet',{'key':field,'filter':predicate(other),'limit':enumeration_limit,'exact':True})['result']['hits']
            if len(hits)>=enumeration_limit and not practical:
                raise RuntimeError('Facet group enumeration bound reached')
            hits=sorted(hits,key=lambda x:(-x['count'],x['value']))
            missing=0
            if not practical:
                f=predicate(other)
                f['must'].append({'is_empty':{'key':field}})
                missing=self.request('POST',self.path+'/points/count',{'filter':f,'exact':True})['result']['count']
            result[field]={'buckets':[{'key':h['value'],'doc_count':h['count']} for h in hits[:limit]],'missing_count':missing,'groups_enumerated':len(hits)}
        if not include_ranges:
            return result
        buckets=[]
        for low,high in zip([0,10000,25000,50000,75000],[10000,25000,50000,75000,100000]):
            f={**filters,'synthetic_value':{'gte':low,'lt':high}}
            count=self.request('POST',self.path+'/points/count',{'filter':predicate(f),'exact':True})['result']['count']
            buckets.append({'from':low,'to':high,'doc_count':count})
        result['synthetic_value']={'synthetic':True,'buckets':buckets}
        return result

    def patch(self,patches):
        operations=[{'set_payload':{'payload':{k:v for k,v in p.items() if k!='id'},'points':[point_id(p['id'])]}} for p in patches]
        return self.request('POST',self.path+'/points/batch?wait=true',{'operations':operations})

    def delete(self,ids):
        return self.request('POST',self.path+'/points/delete?wait=true',{'points':[point_id(x) for x in ids]})

    def params(self):
        return {'engine_version':'1.20.2','index':self.name,'endpoint':self.endpoint,'ef_search':self.ef_search,'m':16,'ef_construction':128,'quantization':'none','vector_storage':'RAM','payload_storage':'disk with indexed fields','shards':1,'replicas':1,'external_bm25':False,'native_bm25':{'k':1.2,'b':.75,'tokenizer':'word','stemming':False,'stopwords':False},'count':len(self.ids) if self.ids else None}
