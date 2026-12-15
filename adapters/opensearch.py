"""Pinned OpenSearch REST adapter; vectors use normalized inner products."""
import os
import json
from pathlib import Path
import re
import sys
import unicodedata
import numpy as np
import requests
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from msearch.index.base import VectorIndex, SearchResult


def tokens(text):
    return sorted(set(re.findall(r'[^\W_]+',unicodedata.normalize('NFC',text).casefold())))


def predicate(filters=None):
    filters=filters or {}
    clauses=[]
    for key,value in filters.items():
        if key=='synthetic_value':
            clauses.append({'range':{key:value}})
        elif key=='lexical_tokens':
            clauses.append({'terms':{key:value}})
        elif isinstance(value,list):
            clauses.append({'terms':{key:value}})
        else:
            clauses.append({'term':{key:value}})
    return {'bool':{'filter':clauses}} if clauses else {'match_all':{}}


class OpenSearchIndex(VectorIndex):
    backend='opensearch'

    def __init__(self, endpoint=f'http://{os.environ.get("ENGINE_EVAL_HOST", "127.0.0.1")}:9200', name='eng-esci', dim=768, ef_search=100):
        super().__init__(dim,'ip')
        self.endpoint,self.name,self.ef_search=endpoint,name,ef_search
        self.session=requests.Session()

    def close(self):
        self.session.close()

    def request(self,method,path,payload=None,data=None):
        response=self.session.request(method,self.endpoint+path,json=payload,data=data,headers={'Content-Type':'application/x-ndjson' if data else 'application/json'},timeout=120)
        if not response.ok:
            raise RuntimeError(f'{self.backend} HTTP {response.status_code}: {response.text[:500]}')
        return response.json() if response.content else {}

    def create(self):
        fields={k:{'type':'keyword'} for k in ['id','brand','color','brand_practical','color_practical','lexical_tokens',*getattr(self,'category_fields',())]}
        fields.update({'text':{'type':'text','analyzer':'standard','similarity':'study_bm25'},'synthetic_value':{'type':'integer'},'synthetic_in_stock':{'type':'boolean'},'vector':{'type':'knn_vector','dimension':self.dim,'method':{'name':'hnsw','space_type':'innerproduct','engine':'faiss','parameters':{'ef_construction':128,'m':16}}}})
        return self.request('PUT','/'+self.name,{'settings':{'index.knn':True,'number_of_shards':1,'number_of_replicas':0,'refresh_interval':'-1','similarity':{'study_bm25':{'type':'BM25','k1':1.2,'b':.75}}},'mappings':{'dynamic':'strict','properties':fields}})

    def upsert(self,rows,vectors):
        lines=[]
        for row,vector in zip(rows,vectors):
            row={**row,'vector':np.asarray(vector).tolist(),'lexical_tokens':tokens(row.get('text',''))}
            lines.extend([json.dumps({'index':{'_index':self.name,'_id':row['id']}}),json.dumps(row,allow_nan=False)])
        body=self.request('POST','/_bulk',data='\n'.join(lines)+'\n')
        if body.get('errors'):
            errors=[x for x in body['items'] if x['index']['status']>=300]
            raise RuntimeError('bulk failures: '+json.dumps(errors[:1])[:500])
        return len(rows)

    def add(self,ids,vectors):
        vectors=self._check_add(ids,vectors)
        for offset in range(0,len(ids),256):
            self.upsert([{'id':str(x)} for x in ids[offset:offset+256]],vectors[offset:offset+256])

    def refresh(self):
        return self.request('POST',f'/{self.name}/_refresh')

    def vector(self,query,k=100,filters=None):
        spec={'vector':np.asarray(query).tolist(),'k':k,'method_parameters':{'ef_search':max(k,self.ef_search)}}
        if filters:
            spec['filter']=predicate(filters)
        result=self.request('POST',f'/{self.name}/_search',{'size':k,'_source':False,'query':{'knn':{'vector':spec}}})
        # OpenSearch innerproduct translation: positive dot -> score=1+dot;
        # negative dot -> score=1/(1-dot). Restore the common cosine score.
        return [(x['_id'],x['_score']-1 if x['_score']>=1 else 1-1/x['_score']) for x in result['hits']['hits']]

    def lexical(self,text,k=100,filters=None):
        query={'bool':{'must':[{'match':{'text':{'query':text,'operator':'or'}}}],'filter':[predicate(filters)]}}
        result=self.request('POST',f'/{self.name}/_search',{'size':k,'_source':False,'query':query})
        return [(x['_id'],x['_score']) for x in result['hits']['hits']]

    def facets(self,text=None,filters=None,practical=False,fields=None,limit=20,include_ranges=True):
        filters=dict(filters or {})
        if text is not None:
            filters['lexical_tokens']=tokens(text)
        fields=fields or (['brand_practical','color_practical'] if practical else ['brand','color'])
        aggregations={}
        for field in fields:
            other={k:v for k,v in filters.items() if k != field and k != field.removesuffix('_practical')}
            aggregations[field]={'filter':predicate(other),'aggs':{'values':{'terms':{'field':field,'size':limit,'show_term_doc_count_error':True,'order':{'_count':'desc'}}}}}
            if not practical:
                aggregations[field]['aggs']['missing']={'missing':{'field':field}}
        if include_ranges:
            aggregations['synthetic_value']={'filter':predicate({k:v for k,v in filters.items() if k!='synthetic_value'}),'aggs':{'values':{'range':{'field':'synthetic_value','ranges':[{'from':a,'to':b} for a,b in zip([0,10000,25000,50000,75000],[10000,25000,50000,75000,100000])]}}}}
        # Documented per-request fallback to sequential segment collection.
        # The cap exceeds the entire 1,215,854-document study catalog; no
        # experiment inserts extra IDs. Refuse any truncated response anyway.
        response=self.request('POST',f'/{self.name}/_search?allow_partial_search_results=false',{'size':0,'terminate_after':2000000,'aggs':aggregations})
        if response.get('terminated_early'):
            raise RuntimeError('Facet request exceeded full-catalog safety bound')
        result=response['aggregations']
        for field in fields:
            if result[field]['values'].get('doc_count_error_upper_bound',0)!=0:
                raise RuntimeError('Refusing approximate facet counts: '+field+' error='+str(result[field]['values'].get('doc_count_error_upper_bound')))
            result[field]['missing_count']=result[field].get('missing',{}).get('doc_count',0)
        return result

    def patch(self,patches):
        lines=[]
        for patch in patches:
            lines.extend([json.dumps({'update':{'_index':self.name,'_id':patch['id']}}),json.dumps({'doc':{k:v for k,v in patch.items() if k!='id'}})])
        result=self.request('POST','/_bulk',data='\n'.join(lines)+'\n')
        if result.get('errors'):
            raise RuntimeError('partial update failed')
        return result

    def rerank(self,query,ids,texts=None):
        result=self.request('POST',f'/{self.name}/_search?search_pipeline=eng-rerank',{'size':len(ids),'_source':['text'],'query':{'ids':{'values':ids}},'ext':{'rerank':{'query_context':{'query_text':query}}}})
        return [(x['_id'],x['_score']) for x in result['hits']['hits']]

    def delete(self,ids):
        return self.request('POST','/_bulk',data='\n'.join(json.dumps({'delete':{'_index':self.name,'_id':x}}) for x in ids)+'\n')

    def search(self,queries,k):
        return SearchResult([self.vector(q,k) for q in self._check_query(queries)])

    def params(self):
        return {'engine_version':'3.10.1','index':self.name,'endpoint':self.endpoint,'ef_search':self.ef_search,'m':16,'ef_construction':128,'quantization':'none','shards':1,'replicas':0,'count':len(self.ids) if self.ids else None}

    def save(self,directory):
        path=Path(directory)
        path.mkdir(parents=True,exist_ok=True)
        (path/'index.json').write_text(json.dumps(self.config(),indent=2))
        (path/'ids.json').write_text(json.dumps(self.ids))

    @classmethod
    def load(cls,directory):
        meta=json.loads((Path(directory)/'index.json').read_text())
        obj=cls(meta['endpoint'],meta['index'],meta['dim'],meta['ef_search'])
        obj.ids=json.loads((Path(directory)/'ids.json').read_text())
        obj._id_set=set(obj.ids)
        return obj
