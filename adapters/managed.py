"""Managed REST adapters; request payloads never enter logs or saved config."""
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import requests
from opensearch import tokens
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from msearch.index.base import VectorIndex,SearchResult


class ManagedIndex(VectorIndex):
    def __init__(self,endpoint,name='eng-esci-20261126',dim=768):
        super().__init__(dim,'ip')
        self.endpoint,self.name=endpoint.rstrip('/'),name
        self.session=requests.Session()
        self.usage=[]
        self.meter=None
        if name=='eng-esci-20261126' or name.startswith('eng-category-'):
            from managed_meter import Meter
            self.meter=Meter(os.environ['ENGINE_EVAL_METER_DIR'],self.backend)

    def close(self):
        try:
            self.session.close()
        finally:
            if self.meter is not None:
                self.meter.db.close()

    def request(self,method,path,body=None,meter_hint=None):
        # Only initial idempotent ingestion retries explicit throttling/service
        # responses. Every attempt gets its own reservation and the wall clock
        # includes backoff. Searches, updates, and uncertain transport failures
        # are never silently retried during a measurement.
        retryable=getattr(self,'initial_ingest',False) and body and ('upsert_rows' in body or path.endswith('/upsert'))
        for attempt in range(5 if retryable else 1):
            try:
                return self._request_once(method,path,body,meter_hint,initial_attempt=attempt==0)
            except ManagedHTTPError as error:
                if not retryable or error.status not in {429,503} or attempt==4:
                    raise
                delay=min(30,max(2**attempt,error.retry_after))
                self.ingest_backoffs=getattr(self,'ingest_backoffs',[])+[{'status':error.status,'delay_seconds':delay}]
                time.sleep(delay)

    def _request_once(self,method,path,body=None,meter_hint=None,initial_attempt=True):
        headers=({'Authorization':'Bearer '+os.environ['TURBOPUFFER_API_KEY']} if self.backend=='turbopuffer' else {'Api-Key':os.environ['PINECONE_API_KEY'],'X-Pinecone-Api-Version':'2026-07'})
        url=path if path=='https://api.pinecone.io/rerank' and self.backend=='pinecone' else self.endpoint+path
        request_id=self.meter.reserve(path,body,getattr(self,'initial_ingest',False) and initial_attempt,meter_hint) if self.meter else None
        response=self.session.request(method,url,headers=headers,json=body,timeout=120,allow_redirects=False)
        if self.meter:
            try:
                reported=response.json()
                usage=reported.get('usage',reported.get('billing',{}))
            except (ValueError,AttributeError):
                usage={}
                reported={}
            sent=response.request.body or b''
            self.meter.finish(request_id,response.status_code,usage,reported.get('performance',{}) if isinstance(reported,dict) else {},len(sent.encode() if isinstance(sent,str) else sent),len(response.content))
        if not response.ok:
            message=response.text[:500]
            for key in ['PINECONE_API_KEY','TURBOPUFFER_API_KEY']:
                if os.environ.get(key):
                    message=message.replace(os.environ[key],'[REDACTED]')
            try:
                retry_after=float(response.headers.get('Retry-After',0))
            except ValueError:
                retry_after=0
            raise ManagedHTTPError(response.status_code,retry_after,f'{self.backend} HTTP {response.status_code}: {message}')
        data=response.json() if response.content else {}
        self.last_performance=data.get('performance',{})
        usage=data.get('usage',data.get('billing'))
        if usage:
            self.usage.append(usage)
        return data

    def add(self,ids,vectors):
        vectors=self._check_add(ids,vectors)
        for start in range(0,len(ids),100):
            self.upsert([{'id':str(x)} for x in ids[start:start+100]],vectors[start:start+100])

    def refresh(self):
        # Readiness is outside timed searches. Metadata requests are logged by
        # the meter, at a conservative one-read allowance per poll.
        start=time.monotonic()
        expected=len(self.ids)
        while time.monotonic()-start<1800:
            if self.backend=='turbopuffer':
                state=self.request('GET','/v1/namespaces/'+self.name+'/metadata')
                count=int(state['approx_row_count'])
                size=int(state['approx_logical_bytes'])
                ready=state['index']['status']=='up-to-date'
            else:
                state=self.request('GET','/namespaces/catalog')
                count=int(state['record_count'])
                size=int(state['size_bytes'])
                ready=True
            if self.meter and size>self.meter.namespace_gb*1e9:
                raise RuntimeError('Observed namespace bytes exceed the admitted read-cost bound')
            if ready and (not expected or count==expected):
                self.readiness={'elapsed_seconds':time.monotonic()-start,'reported_count':count,'reported_bytes':size,'count_is_approximate':self.backend=='turbopuffer','index_ready':ready,'expected_count':expected}
                return
            time.sleep(5)
        raise RuntimeError('Managed index readiness deadline exceeded')

    def search(self,queries,k):
        return SearchResult([self.vector(q,k) for q in self._check_query(queries)])

    def params(self):
        return {'endpoint':self.endpoint,'index':self.name,'engine_version':'managed opaque','api_version':'2026-07' if self.backend=='pinecone' else 'v2','quantization':'provider controlled; not exposed','count':len(self.ids) if self.ids else None}

    def save(self,directory):
        path=Path(directory)
        path.mkdir(parents=True,exist_ok=True)
        (path/'index.json').write_text(json.dumps(self.config(),indent=2))
        (path/'ids.json').write_text(json.dumps(self.ids))

    @classmethod
    def load(cls,directory):
        meta=json.loads((Path(directory)/'index.json').read_text())
        obj=cls(meta['endpoint'],meta['index'],meta['dim'])
        if hasattr(obj,'search_control_name') and obj.search_control_name=='ann_fetch_size':
            obj.ef_search=meta.get('ann_fetch_size',100)
        obj.ids=json.loads((Path(directory)/'ids.json').read_text())
        obj._id_set=set(obj.ids)
        return obj


class ManagedHTTPError(RuntimeError):
    def __init__(self,status,retry_after,message):
        super().__init__(message)
        self.status,self.retry_after=status,retry_after


def tp_filter(filters):
    conditions=[]
    for key,value in (filters or {}).items():
        if key=='synthetic_value':
            conditions.extend([key,{'lt':'Lt','lte':'Lte','gt':'Gt','gte':'Gte'}[op],bound] for op,bound in value.items())
        elif key=='lexical_tokens':
            conditions.append([key,'ContainsAny',value])
        else:
            conditions.append([key,'In' if isinstance(value,list) else 'Eq',value])
    return ['And',conditions] if conditions else None


class TurbopufferIndex(ManagedIndex):
    backend='turbopuffer'
    text_config={'tokenizer':'word_v4','case_sensitive':False,'language':'english','stemming':False,'remove_stopwords':False,'ascii_folding':False,'max_token_length':254,'k1':1.2,'b':.75,'k3':8.0}

    def __init__(self,endpoint='https://gcp-us-east4.turbopuffer.com',name='eng-esci-20261126',dim=768,ef_search=100):
        super().__init__(endpoint,name,dim)
        self.path='/v2/namespaces/'+name
        # Harness compatibility name only: this is a requested result pool,
        # not an exposed provider ef_search or index-construction parameter.
        self.ef_search=ef_search
        self.search_control_name='ann_fetch_size'

    def upsert(self,rows,vectors):
        documents=[{**row,'vector':np.asarray(vector).tolist(),'lexical_tokens':tokens(row.get('text',''))} for row,vector in zip(rows,vectors)]
        return self.request('POST',self.path,{'upsert_rows':documents,'distance_metric':'cosine_distance','schema':{'text':{'type':'string','full_text_search':self.text_config}}})

    def params(self):
        return {**super().params(),'native_bm25':self.text_config,'consistency':'strong (provider default)','vector_input_dtype':'float32 values serialized as JSON','logical_namespace_limit_gb':5,
                'ann_fetch_size':self.ef_search,'ann_search_control':'Requested ANN result pool, sorted and truncated to the common candidate depth; provider search/index effort remains opaque'}

    def vector(self,query,k=100,filters=None):
        fetch=max(k,self.ef_search)
        if not 1<=k<=fetch<=10000:
            raise ValueError('ANN fetch size outside documented top_k bound')
        body={'rank_by':['vector','ANN',np.asarray(query).tolist()],'top_k':fetch,'include_attributes':False}
        if filters:
            body['filters']=tp_filter(filters)
        result=self.request('POST',self.path+'/query',body)
        return sorted([(r['id'],1-r['$dist']) for r in result['rows']],key=lambda x:(-x[1],x[0]))[:k]

    def lexical(self,text,k=100,filters=None):
        body={'rank_by':['text','BM25',text],'top_k':k,'include_attributes':False}
        if filters:
            body['filters']=tp_filter(filters)
        result=self.request('POST',self.path+'/query',body)
        return [(r['id'],r['$dist']) for r in result['rows']]

    def patch(self,patches):
        return self.request('POST',self.path,{'patch_rows':patches})

    def facets(self,text=None,filters=None,practical=False,fields=None,limit=20,include_ranges=True):
        # Groups are key-ordered, not count-ordered. Fetch every group before
        # selecting the top counts. Keyset pagination avoids offset's 10k cap.
        filters=dict(filters or {})
        if text is not None:
            filters['lexical_tokens']=tokens(text)
        result={}
        fields=fields or (['brand_practical','color_practical'] if practical else ['brand','color'])
        for field in fields:
            base=tp_filter({k:v for k,v in filters.items() if k not in {field,field.removesuffix('_practical')}})
            groups=[]
            cursor=None
            for page in range(300):
                predicate=base
                if cursor is not None:
                    predicate=['And',[base,[field,'Gt',cursor]]] if base else [field,'Gt',cursor]
                body={'aggregate_by':{'count':['Count']},'group_by':[field],'top_k':1000}
                if predicate:
                    body['filters']=predicate
                batch=self.request('POST',self.path+'/query',body).get('aggregation_groups',[])
                groups.extend(batch)
                if len(batch)<1000:
                    break
                cursor=batch[-1][field]
            else:
                raise RuntimeError('facet pagination cap reached; refusing partial counts')
            nonmissing=[x for x in groups if x.get(field) is not None]
            nonmissing.sort(key=lambda x:(-x['count'],x[field]))
            result[field]={'buckets':[{'key':x[field],'doc_count':x['count']} for x in nonmissing[:limit]],'missing_count':sum(x['count'] for x in groups if x.get(field) is None),'groups_enumerated':len(groups)}
        if not include_ranges:
            return result
        range_queries=[]
        boundaries=list(zip([0,10000,25000,50000,75000],[10000,25000,50000,75000,100000]))
        for a,b in boundaries:
            selected={**{k:v for k,v in filters.items() if k!='synthetic_value'},'synthetic_value':{'gte':a,'lt':b}}
            range_queries.append({'aggregate_by':{'count':['Count']},'filters':tp_filter(selected)})
        ranges=self.request('POST',self.path+'/query',{'queries':range_queries})['results']
        result['synthetic_value']={'synthetic':True,'buckets':[{'from':a,'to':b,'doc_count':r['aggregations']['count']} for (a,b),r in zip(boundaries,ranges)]}
        return result

    def delete(self,ids):
        return self.request('POST',self.path,{'deletes':ids})

    def rerank(self,query,ids,texts=None):
        # Match the report's conservative framing allowance. Provider token
        # counts are opaque, so admission must not use a smaller input bound.
        hint={'rerank_input_byte_bound':sum(len(query.encode())+len(t.encode())+256 for t in texts)} if texts is not None else None
        result=self.request('POST',self.path+'/query',{'rank_by':['id','asc'],'filters':['id','In',ids],'top_k':len(ids),'include_attributes':['text'],'rerank_by':{'model':'voyage/rerank-3-lite','attribute':'text','query':query}},meter_hint=hint)
        return [(r['id'],r['$dist']) for r in result['rows']]


def pc_filter(filters):
    conditions=[]
    for key,value in (filters or {}).items():
        if key=='synthetic_value':
            conditions.append({key:{'$'+op:bound for op,bound in value.items()}})
        else:
            conditions.append({key:{'$in' if isinstance(value,list) else '$eq':value}})
    return {'$and':conditions} if conditions else None


def document_batches(documents,max_bytes=1900000):
    """Bound serialized JSON below Pinecone's 2 MB upsert limit."""
    batch=[]
    size=len(json.dumps({'documents':[]}).encode())
    for document in documents:
        amount=len(json.dumps(document,allow_nan=False).encode())
        if amount+32>max_bytes:
            raise ValueError('Single document exceeds admitted HTTP payload bound')
        addition=amount+(2 if batch else 0)
        if batch and (size+addition>max_bytes or len(batch)>=1000):
            yield batch
            batch=[]
            size=len(json.dumps({'documents':[]}).encode())
            addition=amount
        batch.append(document)
        size+=addition
    if batch:
        yield batch


class PineconeIndex(ManagedIndex):
    backend='pinecone'

    def __init__(self,endpoint,name='eng-esci-20261126',dim=768):
        super().__init__(endpoint,name,dim)
        self.path='/namespaces/catalog/documents/'

    def upsert(self,rows,vectors):
        documents=[{'_id':row['id'],'embedding':np.asarray(vector).tolist(),'lexical_tokens':tokens(row.get('text','')),**{key:value for key,value in row.items() if key!='id' and value is not None}} for row,vector in zip(rows,vectors)]
        if getattr(self,'category_extension',False):
            # Explicit metadata ID enables the extension's joint ID/category
            # visibility predicate; both baseline and category passes retain it.
            for document,row in zip(documents,rows):
                document['id']=row['id']
        return [self.request('POST',self.path+'upsert',{'documents':batch}) for batch in document_batches(documents)]

    def vector(self,query,k=100,filters=None):
        body={'score_by':[{'type':'dense_vector','fields':['embedding'],'values':np.asarray(query).tolist()}],'top_k':k,'include_fields':[]}
        if filters:
            body['filter']=pc_filter(filters)
        result=self.request('POST',self.path+'search',body)
        return [(r['_id'],r['_score']) for r in result['matches']]

    def lexical(self,text,k=100,filters=None):
        body={'score_by':[{'type':'text','fields':['text'],'query':text}],'top_k':k,'include_fields':[]}
        if filters:
            body['filter']=pc_filter(filters)
        result=self.request('POST',self.path+'search',body)
        return [(r['_id'],r['_score']) for r in result['matches']]

    def patch(self,patches):
        documents=[]
        for patch in patches:
            document={'_id':patch['id'],**{k:v for k,v in patch.items() if k!='id' and v is not None}}
            removed=[k for k,v in patch.items() if k!='id' and v is None]
            if removed:
                document['_remove_fields']=removed
            documents.append(document)
        return self.request('POST',self.path+'update',{'documents':documents})

    def delete(self,ids):
        return self.request('POST',self.path+'delete',{'ids':ids})

    def rerank(self,query,ids,texts):
        result=self.request('POST','https://api.pinecone.io/rerank',{'model':'bge-reranker-v2-m3','query':query,'documents':[{'id':i,'text':t} for i,t in zip(ids,texts)],'rank_fields':['text'],'top_n':len(ids),'return_documents':False})
        return [(ids[r['index']],r['score']) for r in result['data']]
