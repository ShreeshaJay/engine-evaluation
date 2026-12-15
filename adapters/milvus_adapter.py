"""Milvus 3.0.6 with native BM25 and unquantized HNSW.

Main consistency is the documented Bounded default. Full-result facets use the
shared exact sidecar: Search Aggregation counts retained ANN candidates only.
"""
import os
import json
import numpy as np
from opensearch import OpenSearchIndex,tokens


def predicate(filters=None):
    clauses=[]
    for field,value in (filters or {}).items():
        if field not in {'id','brand','color','brand_practical','color_practical','synthetic_value','synthetic_in_stock','lexical_tokens','category','category_key'}:
            raise ValueError('unknown Milvus field')
        if field=='synthetic_value':
            for op,bound in value.items():
                clauses.append(field+{'lt':' < ','lte':' <= ','gt':' > ','gte':' >= '}[op]+json.dumps(bound))
        elif field=='lexical_tokens':
            clauses.append('ARRAY_CONTAINS_ANY(lexical_tokens, '+json.dumps(value)+')')
        else:
            clauses.append(field+(' in ' if isinstance(value,list) else ' == ')+json.dumps(value))
    return ' and '.join(clauses)


class MilvusIndex(OpenSearchIndex):
    backend='milvus'

    def __init__(self,endpoint='http://127.0.0.1:19530',name='eng_esci',dim=768,ef_search=100):
        super().__init__(endpoint,name,dim,ef_search)
        from pymilvus import MilvusClient
        self.client=MilvusClient(uri=endpoint,timeout=120)
        self.bulk_ingest=False

    def close(self):
        try:
            self.client.close()
        finally:
            super().close()

    def create(self):
        from pymilvus import DataType,Function,FunctionType
        schema=self.client.create_schema(auto_id=False,enable_dynamic_field=False)
        schema.add_field('id',DataType.VARCHAR,max_length=64,is_primary=True)
        schema.add_field('text',DataType.VARCHAR,max_length=65535,enable_analyzer=True,analyzer_params={'type':'standard'})
        for field in ['brand','color','brand_practical','color_practical',*getattr(self,'category_fields',())]:
            schema.add_field(field,DataType.VARCHAR,max_length=65535,nullable=True)
        schema.add_field('synthetic_value',DataType.INT64)
        schema.add_field('synthetic_in_stock',DataType.BOOL)
        schema.add_field('lexical_tokens',DataType.ARRAY,element_type=DataType.VARCHAR,max_capacity=4096,max_length=65535)
        schema.add_field('vector',DataType.FLOAT_VECTOR,dim=self.dim)
        schema.add_field('sparse',DataType.SPARSE_FLOAT_VECTOR)
        schema.add_function(Function(name='eng_bm25',input_field_names=['text'],output_field_names=['sparse'],function_type=FunctionType.BM25))
        self.client.create_collection(collection_name=self.name,schema=schema,consistency_level='Bounded',num_shards=1)
        self.bulk_ingest=True

    def upsert(self,rows,vectors):
        data=[{**r,'vector':np.asarray(v).tolist(),'lexical_tokens':tokens(r.get('text',''))} for r,v in zip(rows,vectors)]
        method=self.client.insert if self.bulk_ingest else self.client.upsert
        return method(collection_name=self.name,data=data)

    def refresh(self):
        self.client.flush(collection_name=self.name,timeout=600)
        if self.bulk_ingest:
            params=self.client.prepare_index_params()
            params.add_index(field_name='vector',index_type='HNSW',metric_type='IP',params={'M':16,'efConstruction':128})
            params.add_index(field_name='sparse',index_type='SPARSE_INVERTED_INDEX',metric_type='BM25',params={'inverted_index_algo':'DAAT_MAXSCORE','bm25_k1':1.2,'bm25_b':.75})
            for field in ['brand','color','brand_practical','color_practical','synthetic_value','synthetic_in_stock','lexical_tokens',*getattr(self,'category_fields',())]:
                params.add_index(field_name=field,index_type='INVERTED')
            self.client.create_index(collection_name=self.name,index_params=params,timeout=3600)
            self.client.load_collection(collection_name=self.name,timeout=1200)
            self.bulk_ingest=False
        return self.client.get_collection_stats(collection_name=self.name)

    def vector(self,query,k=100,filters=None):
        result=self.client.search(collection_name=self.name,data=[np.asarray(query).tolist()],anns_field='vector',filter=predicate(filters),limit=k,search_params={'metric_type':'IP','params':{'ef':max(k,self.ef_search)}},output_fields=['id'])
        return [(str(r['id']),float(r['distance'])) for r in result[0]]

    def lexical(self,text,k=100,filters=None):
        result=self.client.search(collection_name=self.name,data=[text],anns_field='sparse',filter=predicate(filters),limit=k,search_params={'metric_type':'BM25','params':{}},output_fields=['id'])
        return [(str(r['id']),float(r['distance'])) for r in result[0]]

    def patch(self,patches):
        return self.client.upsert(collection_name=self.name,data=patches,partial_update=True)

    def delete(self,ids):
        return self.client.delete(collection_name=self.name,ids=list(ids))

    def rerank(self,query,ids,texts=None):
        from pymilvus import Function,FunctionType
        ranker=Function(name='eng_shared_cpu',input_field_names=['text'],function_type=FunctionType.RERANK,params={'reranker':'model','provider':'tei','queries':[query],'endpoint':f'http://{os.environ.get("ENGINE_EVAL_HOST", "127.0.0.1")}:8098','max_client_batch_size':32,'truncate':True,'truncation_direction':'Right'})
        vector=np.zeros(self.dim,dtype=np.float32)
        vector[0]=1
        result=self.client.search(collection_name=self.name,data=[vector.tolist()],anns_field='vector',filter=predicate({'id':ids}),limit=len(ids),search_params={'metric_type':'IP','params':{'ef':max(len(ids),self.ef_search)}},output_fields=['id'],ranker=ranker)
        return [(str(r['id']),float(r['distance'])) for r in result[0]]

    def params(self):
        return {'engine_version':'3.0.6','sdk':'pymilvus 3.0.3','index':self.name,'endpoint':self.endpoint,'ef_search':self.ef_search,'m':16,'ef_construction':128,'quantization':'none','consistency':'Bounded','shards':1,'native_bm25':{'k1':1.2,'b':.75,'analyzer':'standard'},'facet_track':'external exact sidecar','count':len(self.ids) if self.ids else None}
