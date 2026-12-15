"""Vespa 8.788.13: YQL retrieval, full-match grouping and ONNX global phase."""
from concurrent.futures import ThreadPoolExecutor
import json
import re
import threading
import numpy as np
import requests
from opensearch import OpenSearchIndex,tokens


# Vespa string fields reject these code points. Replace with a separator only
# in the stored lexical text; canonical inputs, embeddings and reranker tokens
# remain unchanged. See the full official-corpus compatibility audit.
INVALID_TEXT = re.compile('[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufdd0-\ufdef'
    + ''.join(chr(plane*65536+end) for plane in range(17) for end in (65534,65535)) + ']')


def compatible_text(value):
    return INVALID_TEXT.sub(' ',value)


def predicate(filters=None):
    clauses=[]
    for field,value in (filters or {}).items():
        field='product_id' if field=='id' else field
        if field not in {'product_id','brand','color','brand_practical','color_practical','synthetic_value','synthetic_in_stock','lexical_tokens','category','category_key'}:
            raise ValueError('unknown Vespa field')
        if field=='synthetic_value':
            clauses.extend(field+{'lt':' < ','lte':' <= ','gt':' > ','gte':' >= '}[op]+str(bound) for op,bound in value.items())
        elif isinstance(value,list):
            clauses.append('('+' or '.join(field+' contains '+json.dumps(v) for v in value)+')' if value else 'false')
        elif isinstance(value,bool):
            clauses.append(field+' = '+str(value).lower())
        else:
            clauses.append(field+' contains '+json.dumps(value))
    return ' and '.join(clauses) or 'true'


def groups(node):
    found=[]
    if 'value' in node and 'count()' in node.get('fields',{}):
        found.append((node['value'],node['fields']['count()']))
    for child in node.get('children',[]):
        found.extend(groups(child))
    return found


class VespaIndex(OpenSearchIndex):
    backend='vespa'

    def __init__(self,endpoint='http://127.0.0.1:8080',name='product',dim=768,ef_search=100,skip_reranker=False):
        super().__init__(endpoint,name,dim,ef_search)
        self.tokenizer=None
        if not skip_reranker:
            from transformers import AutoTokenizer
            self.tokenizer=AutoTokenizer.from_pretrained('/data/engine-evaluation/models/cross-encoder',local_files_only=True)
        self.local=threading.local()

    def create(self):
        # Schema and ONNX package must be deployed before the feed timer.
        info=self.request('GET','/state/v1/health')
        if info['status']['code']!='up':
            raise RuntimeError('Vespa is not ready')

    def _write(self,method,product_id,fields=None):
        if not hasattr(self.local,'session'):
            self.local.session=requests.Session()
        response=self.local.session.request(method,self.endpoint+'/document/v1/eng/product/docid/'+product_id,json={'fields':fields} if fields is not None else None,timeout=120)
        if not response.ok:
            raise RuntimeError(f'Vespa feed HTTP {response.status_code}: {response.text[:300]}')
        return response.json()

    def upsert(self,rows,vectors):
        encoded=self.tokenizer([r.get('text','') for r in rows],add_special_tokens=False,padding='max_length',truncation=True,max_length=512)['input_ids'] if self.tokenizer else [None]*len(rows)
        def put(item):
            r,v,t=item
            fields={'product_id':r['id'],**{k:x for k,x in r.items() if k!='id' and x is not None},'lexical_tokens':tokens(r.get('text','')),'vector':{'values':np.asarray(v).tolist()},'doc_tokens':{'values':t}}
            if t is None:
                del fields['doc_tokens']
            if 'text' in fields:
                fields['text']=compatible_text(fields['text'])
            return self._write('POST',r['id'],fields)
        # Document API feeds individual documents. Bound concurrency explicitly.
        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(put,zip(rows,vectors,encoded)))

    def refresh(self):
        return self.query('select product_id from product where true',hits=0,ranking='unranked')['root']['fields']['totalCount']

    def query(self,yql,**params):
        result=self.request('POST','/search/',{'yql':yql,'timeout':'120s','presentation.summary':'default',**params})
        root=result.get('root',{})
        if root.get('errors') or root.get('coverage',{}).get('coverage',100)!=100:
            raise RuntimeError('Vespa incomplete query: '+json.dumps(root.get('errors',root.get('coverage')))[:500])
        return result

    def vector(self,query,k=100,filters=None):
        ann='{totalTargetHits:'+str(k)+',hnsw.exploreAdditionalHits:'+str(max(0,self.ef_search-k))+'}nearestNeighbor(vector,q)'
        result=self.query('select product_id from product where ('+ann+') and ('+predicate(filters)+')',hits=k,ranking='dense',**{'input.query(q)':np.asarray(query).tolist()})
        return [(r['fields']['product_id'],r['relevance']) for r in result['root'].get('children',[])]

    def lexical(self,text,k=100,filters=None):
        result=self.query('select product_id from product where userInput(@query) and ('+predicate(filters)+')',query=text,type='any',language='en',hits=k,ranking='lexical')
        return [(r['fields']['product_id'],r['relevance']) for r in result['root'].get('children',[])]

    def facets(self,text=None,filters=None,practical=False,fields=None,limit=20,include_ranges=True):
        filters=dict(filters or {})
        if text is not None:
            filters['lexical_tokens']=tokens(text)
        result={}
        for field in fields or (['brand_practical','color_practical'] if practical else ['brand','color']):
            if field not in {'brand','color','brand_practical','color_practical','category','category_key'}:
                raise ValueError('unknown facet field')
            other={k:v for k,v in filters.items() if k not in {field,field.removesuffix('_practical')}}
            response=self.query('select product_id from product where '+predicate(other)+' | all(group('+field+') max(300000) each(output(count())))',hits=0,ranking='unranked')
            all_groups=groups(response['root'])
            pairs=sorted([(k,c) for k,c in all_groups if k!=''],key=lambda x:(-x[1],x[0]))
            result[field]={'buckets':[{'key':k,'doc_count':c} for k,c in pairs[:limit]],'groups_enumerated':len(pairs),'missing_count':sum(c for k,c in all_groups if k=='')}
        if not include_ranges:
            return result
        buckets=[]
        for a,b in zip([0,10000,25000,50000,75000],[10000,25000,50000,75000,100000]):
            f={**filters,'synthetic_value':{'gte':a,'lt':b}}
            response=self.query('select product_id from product where '+predicate(f),hits=0,ranking='unranked')
            buckets.append({'from':a,'to':b,'doc_count':response['root']['fields']['totalCount']})
        result['synthetic_value']={'synthetic':True,'buckets':buckets}
        return result

    def patch(self,patches):
        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(lambda p:self._write('PUT',p['id'],{k:{'assign':v} for k,v in p.items() if k!='id'}),patches))

    def delete(self,ids):
        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(lambda i:self._write('DELETE',i),ids))

    def rerank(self,query,ids,texts=None):
        q_tokens=self.tokenizer(query,add_special_tokens=False,padding='max_length',truncation=True,max_length=512)['input_ids']
        result=self.query('select product_id from product where '+predicate({'id':ids}),hits=len(ids),ranking='rerank',**{'input.query(q_tokens)':q_tokens,'ranking.globalPhase.rerankCount':len(ids)})
        return [(r['fields']['product_id'],r['relevance']) for r in result['root'].get('children',[])]

    def params(self):
        result={'engine_version':'8.788.13','index':self.name,'endpoint':self.endpoint,'ef_search':self.ef_search,'explore_additional_hits':max(0,self.ef_search-100),'m':16,'ef_construction':128,'quantization':'none','distance':'prenormalized-angular','categorical_matching':'exact, case-sensitive','feed_concurrency':8,'grouping_global_max_groups':600002,'facet_enumeration_max':300000,'rerank_location':'inside engine ONNX global phase','onnx_intraop_threads':4,'onnx_interop_threads':1,'onnx_execution_mode':'sequential','pretokenized_document_tokens':512,'count':len(self.ids) if self.ids else None}
        if self.tokenizer is None:
            result.update(rerank_location='disabled in both category-extension passes',pretokenized_document_tokens=0)
        return result
