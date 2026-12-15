"""Weaviate 1.41.0: REST writes/schema, current gRPC search and aggregation.

Quantizers are disabled explicitly; no deprecated GraphQL queries are used.
"""
import numpy as np
from urllib.parse import urlparse
from opensearch import OpenSearchIndex,tokens
from qdrant_adapter import point_id


def predicate(filters=None):
    from weaviate.classes.query import Filter
    clauses=[]
    for field,value in (filters or {}).items():
        prop=Filter.by_property('product_id' if field=='id' else field)
        if field=='synthetic_value':
            clauses.extend(getattr(prop,{'lt':'less_than','lte':'less_or_equal','gt':'greater_than','gte':'greater_or_equal'}[op])(bound) for op,bound in value.items())
        elif isinstance(value,list):
            # The SDK rejects contains_any([]). Compile the empty disjunction
            # to an explicit contradiction so the server still evaluates it.
            clauses.append(prop.contains_any(value) if value else Filter.all_of([prop.equal('__empty_disjunction__'),prop.not_equal('__empty_disjunction__')]))
        else:
            clauses.append(prop.equal(value))
    return Filter.all_of(clauses) if clauses else None


class WeaviateIndex(OpenSearchIndex):
    backend='weaviate'

    def __init__(self,endpoint='http://127.0.0.1:8080',name='EngEsci',dim=768,ef_search=100):
        super().__init__(endpoint,name,dim,ef_search)
        import weaviate
        parsed=urlparse(endpoint)
        self.client=weaviate.connect_to_custom(http_host=parsed.hostname,http_port=parsed.port or 8080,http_secure=False,grpc_host=parsed.hostname,grpc_port=50051,grpc_secure=False)
        self.collection=self.client.collections.get(name)
        self._applied_ef=None

    def close(self):
        try:
            self.client.close()
        finally:
            super().close()

    def create(self):
        properties=[{'name':'text','dataType':['text'],'tokenization':'word','indexSearchable':True}]
        for field in ['product_id','brand','color','brand_practical','color_practical','lexical_tokens',*getattr(self,'category_fields',())]:
            properties.append({'name':field,'dataType':['text[]' if field=='lexical_tokens' else 'text'],'tokenization':'field','indexSearchable':False,'indexFilterable':True})
        properties.extend([{'name':'synthetic_value','dataType':['int'],'indexRangeFilters':True},{'name':'synthetic_in_stock','dataType':['boolean']}])
        schema={'class':self.name,'vectorizer':'none','vectorIndexType':'hnsw','vectorIndexConfig':{'distance':'cosine','efConstruction':128,'maxConnections':16,'ef':self.ef_search,'filterStrategy':'acorn','rq':{'enabled':False},'pq':{'enabled':False},'bq':{'enabled':False},'sq':{'enabled':False}},'invertedIndexConfig':{'bm25':{'k1':1.2,'b':.75},'stopwords':{'preset':'none'}},'replicationConfig':{'factor':1},'shardingConfig':{'desiredCount':1},'properties':properties,'moduleConfig':{'reranker-transformers':{}}}
        if getattr(self,'category_extension',False):
            schema.pop('moduleConfig')  # No reranking in either extension pass.
        return self.request('POST','/v1/schema',schema)

    def configure_search(self):
        if self._applied_ef!=self.ef_search:
            config=self.request('GET','/v1/schema/'+self.name)
            if config['vectorIndexConfig']['ef']!=self.ef_search:
                config['vectorIndexConfig']['ef']=self.ef_search
                self.request('PUT','/v1/schema/'+self.name,config)
            self._applied_ef=self.ef_search

    def upsert(self,rows,vectors):
        objects=[{'class':self.name,'id':point_id(r['id']),'properties':{'product_id':r['id'],'lexical_tokens':tokens(r.get('text','')),**{k:v for k,v in r.items() if k!='id' and v is not None}},'vector':np.asarray(vector).tolist()} for r,vector in zip(rows,vectors)]
        result=self.request('POST','/v1/batch/objects',{'objects':objects})
        if any(x.get('result',{}).get('errors') for x in result):
            raise RuntimeError('Weaviate batch contains write errors')
        return result

    def refresh(self):
        # Synchronous indexing is configured; async vector indexing is disabled.
        return self.collection.aggregate.over_all(total_count=True).total_count

    def vector(self,query,k=100,filters=None):
        from weaviate.classes.query import MetadataQuery
        self.configure_search()
        result=self.collection.query.near_vector(np.asarray(query).tolist(),limit=k,filters=predicate(filters),return_properties=['product_id'],return_metadata=MetadataQuery(distance=True))
        return [(r.properties['product_id'],1-r.metadata.distance) for r in result.objects]

    def lexical(self,text,k=100,filters=None):
        from weaviate.classes.query import MetadataQuery
        result=self.collection.query.bm25(query=text,query_properties=['text'],limit=k,filters=predicate(filters),return_properties=['product_id'],return_metadata=MetadataQuery(score=True))
        return [(r.properties['product_id'],r.metadata.score) for r in result.objects]

    def facets(self,text=None,filters=None,practical=False,fields=None,limit=20,include_ranges=True):
        from weaviate.classes.aggregate import GroupByAggregate
        filters=dict(filters or {})
        if text is not None:
            filters['lexical_tokens']=tokens(text)
        result={}
        for field in fields or (['brand_practical','color_practical'] if practical else ['brand','color']):
            other={k:v for k,v in filters.items() if k not in {field,field.removesuffix('_practical')}}
            # Native group counts cover every matching object (no vector/object
            # limit). v1.41.0 grouper.go selects groups by descending count but
            # leaves ties unordered. Overfetch until the entire boundary tie is
            # present, then apply the common key tie break locally.
            for enumeration_limit in [32,128,512,2048,8192,32768,131072,300000]:
                groups=self.collection.aggregate.over_all(filters=predicate(other),group_by=GroupByAggregate(prop=field,limit=enumeration_limit),total_count=True).groups
                pairs=sorted([(g.grouped_by.value,g.total_count) for g in groups if g.grouped_by.value is not None],key=lambda x:(-x[1],x[0]))
                if len(groups)<enumeration_limit or (len(pairs)>=limit and pairs[limit-1][1]>pairs[-1][1]):
                    break
            else:
                raise RuntimeError('Native facet boundary tie exceeds the verified group ceiling')
            # Typed practical values are prepared from the same raw field;
            # missing: is explicit there, without enabling a new null index.
            if field in {'category','category_key'}:
                if len(groups)>=enumeration_limit:
                    raise RuntimeError('Category enumeration must be complete to count missing assignments')
                missing=self.collection.aggregate.over_all(filters=predicate(other),total_count=True).total_count-sum(c for _,c in pairs)
            else:
                missing=0 if practical else self.collection.aggregate.over_all(filters=predicate({**other,field+'_practical':['missing:']}),total_count=True).total_count
            result[field]={'buckets':[{'key':key,'doc_count':count} for key,count in pairs[:limit]],'groups_enumerated':len(groups),'missing_count':missing}
        if not include_ranges:
            return result
        ranges=[]
        for a,b in zip([0,10000,25000,50000,75000],[10000,25000,50000,75000,100000]):
            f={**filters,'synthetic_value':{'gte':a,'lt':b}}
            count=self.collection.aggregate.over_all(filters=predicate(f),total_count=True).total_count
            ranges.append({'from':a,'to':b,'doc_count':count})
        result['synthetic_value']={'synthetic':True,'buckets':ranges}
        return result

    def patch(self,patches):
        for p in patches:
            self.collection.data.update(uuid=point_id(p['id']),properties={k:v for k,v in p.items() if k!='id'})

    def delete(self,ids):
        return self.collection.data.delete_many(where=predicate({'id':ids}),verbose=False)

    def rerank(self,query,ids,texts=None):
        from weaviate.classes.query import Rerank
        vector=np.zeros(self.dim,dtype=np.float32)
        vector[0]=1
        result=self.collection.query.near_vector(vector.tolist(),limit=len(ids),filters=predicate({'id':ids}),return_properties=['product_id'],rerank=Rerank(prop='text',query=query))
        return [(r.properties['product_id'],r.metadata.rerank_score) for r in result.objects]

    def params(self):
        return {'engine_version':'1.41.0','sdk':'weaviate-client 4.25.0','index':self.name,'endpoint':self.endpoint,'ef_search':self.ef_search,'m':16,'ef_construction':128,'quantization':'disabled explicitly','filter_strategy':'acorn','shards':1,'replication_factor':1,'async_indexing':False,'native_bm25':{'k1':1.2,'b':.75,'stopwords':'none','tokenization':'word'},'count':len(self.ids) if self.ids else None}
