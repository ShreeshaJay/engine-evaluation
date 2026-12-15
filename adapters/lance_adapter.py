"""LanceDB Embedded 0.41.0: attached pd-ssd, unquantized IVF-HNSW, native FTS."""
from datetime import timedelta
import json
import threading
import numpy as np
import pyarrow as pa
from opensearch import OpenSearchIndex,tokens

INDEX_CACHE_BYTES=6*1024**3
METADATA_CACHE_BYTES=1024**3
_cache_session=None
_cache_lock=threading.Lock()


def shared_cache_session():
    # Cache lifetime belongs to the embedded engine process, not to each HTTP
    # handler. Connections/table handles stay independent for read consistency.
    global _cache_session
    with _cache_lock:
        if _cache_session is None:
            import lancedb
            _cache_session=lancedb.Session(index_cache_size_bytes=INDEX_CACHE_BYTES,
                                           metadata_cache_size_bytes=METADATA_CACHE_BYTES)
        return _cache_session


def literal(value):
    if value is None:
        return 'NULL'
    if isinstance(value,bool):
        return 'TRUE' if value else 'FALSE'
    if isinstance(value,(int,float)):
        return str(value)
    return "'"+str(value).replace("'","''")+"'"


def predicate(filters=None):
    parts=[]
    allowed={'id','brand','color','brand_practical','color_practical','synthetic_value','synthetic_in_stock','lexical_tokens','category','category_key'}
    for field,value in (filters or {}).items():
        if field not in allowed:
            raise ValueError('unknown filter field')
        if field=='synthetic_value':
            for op,bound in value.items():
                parts.append(field+{'lt':' < ','lte':' <= ','gt':' > ','gte':' >= '}[op]+literal(bound))
        elif field=='lexical_tokens':
            parts.append('array_has_any(lexical_tokens, ['+', '.join(map(literal,value))+'])' if value else 'FALSE')
        elif isinstance(value,list):
            parts.append(field+' IN ('+', '.join(map(literal,value))+')' if value else 'FALSE')
        else:
            parts.append(field+' = '+literal(value))
    return ' AND '.join(parts) or 'TRUE'


class LanceIndex(OpenSearchIndex):
    backend='lancedb'

    def __init__(self,endpoint='/data/engine-evaluation/lancedb',name='eng_esci',dim=768,ef_search=100):
        super().__init__(endpoint,name,dim,ef_search)
        import lancedb
        self.cache_session=shared_cache_session()
        self.db=lancedb.connect(endpoint,read_consistency_interval=timedelta(seconds=0),session=self.cache_session)
        self.table=None
        if name in self.db.table_names():
            self.table=self.db.open_table(name)
        self.bulk_ingest=False
        self.num_partitions=16

    def close(self):
        # The pinned synchronous LanceTable has no close() API. Release this
        # handle, then close its independent connection; retain shared caches.
        self.table=None
        try:
            self.db.close()
        finally:
            super().close()

    def create(self):
        schema=pa.schema([(k,pa.string()) for k in ['id','text','brand','color','brand_practical','color_practical',*getattr(self,'category_fields',())]]+[('synthetic_value',pa.int64()),('synthetic_in_stock',pa.bool_()),('lexical_tokens',pa.list_(pa.string())),('vector',pa.list_(pa.float32(),self.dim))])
        self.table=self.db.create_table(self.name,schema=schema,mode='create')
        self.bulk_ingest=True

    def upsert(self,rows,vectors):
        data=pa.Table.from_pylist([{**r,'lexical_tokens':tokens(r.get('text',''))} for r in rows])
        # Fixed explicit schema prevents all-null batches changing string types.
        for field in self.table.schema:
            if field.name!='vector':
                if field.name not in data.column_names:
                    data=data.append_column(field,pa.nulls(len(rows),type=field.type))
        data=data.append_column('vector',pa.FixedSizeListArray.from_arrays(pa.array(np.asarray(vectors,dtype=np.float32).reshape(-1)),self.dim))
        data=data.select(self.table.schema.names).cast(self.table.schema)
        if self.bulk_ingest:
            self.table.add(data)
        else:
            self.table.merge_insert('id').when_matched_update_all().when_not_matched_insert_all().execute(data)

    def refresh(self):
        from lancedb.index import HnswFlat,FTS,BTree,LabelList,Bitmap
        if self.bulk_ingest:
            self.table.optimize()
            self.table.create_index('vector',config=HnswFlat(distance_type='dot',num_partitions=self.num_partitions,m=16,ef_construction=128))
            self.table.create_index('text',config=FTS(with_position=True,stem=False,remove_stop_words=False,ascii_folding=False,max_token_length=255))
            for field in ['id','brand','color','synthetic_value']:
                self.table.create_index(field,config=BTree())
            for field in ['brand_practical','color_practical','synthetic_in_stock',*getattr(self,'category_fields',())]:
                self.table.create_index(field,config=Bitmap())
            self.table.create_index('lexical_tokens',config=LabelList())
            self.bulk_ingest=False
        return {'count':self.table.count_rows(),'version':self.table.version}

    def vector(self,query,k=100,filters=None):
        result=self.table.search(np.asarray(query),query_type='vector').metric('dot').nprobes(min(self.num_partitions,max(4,self.ef_search//25))).ef(max(k,self.ef_search)).where(predicate(filters),prefilter=True).select(['id','_distance']).limit(k).to_list()
        return [(r['id'],1-r['_distance']) for r in result]

    def lexical(self,text,k=100,filters=None):
        result=self.table.search(text,query_type='fts',fts_columns='text').where(predicate(filters),prefilter=True).select(['id','_score']).limit(k).to_list()
        return [(r['id'],r['_score']) for r in result]

    def patch(self,patches):
        # No vector column in this merge: retained on matching records.
        fields=list(patches[0])
        if any(set(p)!=set(fields) for p in patches):
            raise ValueError('This benchmark batches patches with identical field sets')
        data=pa.Table.from_pylist(patches,schema=pa.schema([self.table.schema.field(name) for name in fields]))
        return self.table.merge_insert('id').when_matched_update_all().execute(data)

    def delete(self,ids):
        return self.table.delete(predicate({'id':ids}))

    def params(self):
        return {'engine_version':'0.41.0','index':self.name,'endpoint':self.endpoint,'ef_search':self.ef_search,'nprobes':min(self.num_partitions,max(4,self.ef_search//25)),'num_partitions':self.num_partitions,'m':16,'ef_construction':128,'quantization':'none','index_type':'IVF_HNSW_FLAT','storage':'local pd-ssd','read_consistency_interval_seconds':0,'count':len(self.ids) if self.ids else None,'facet_track':'external exact sidecar','cache_scope':'one shared LanceDB Session per process; independent connection/table handles','index_cache_size_bytes':INDEX_CACHE_BYTES,'metadata_cache_size_bytes':METADATA_CACHE_BYTES}
