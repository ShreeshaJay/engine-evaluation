"""Common serving pipeline on the engine host, never on the load-generator VM."""
import os
import argparse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from msearch.retrievers.bm25 import BM25Retriever
from retrieval_math import fuse,ordered
from facet_reference import FacetReference,canonical_tokens


def create_index(engine,endpoint,ef_search=100):
    if engine=='opensearch':
        from opensearch import OpenSearchIndex
        return OpenSearchIndex(endpoint,ef_search=ef_search)
    if engine=='turbopuffer':
        from managed import TurbopufferIndex
        return TurbopufferIndex(endpoint,ef_search=ef_search)
    if engine=='pinecone':
        from managed import PineconeIndex
        return PineconeIndex(endpoint)
    if engine=='qdrant':
        from qdrant_adapter import QdrantIndex
        return QdrantIndex(endpoint,ef_search=ef_search)
    if engine=='lancedb':
        from lance_adapter import LanceIndex
        return LanceIndex(endpoint,ef_search=ef_search)
    if engine=='postgres':
        from postgres_adapter import PostgresIndex
        return PostgresIndex(endpoint,ef_search=ef_search)
    if engine=='milvus':
        from milvus_adapter import MilvusIndex
        return MilvusIndex(endpoint,ef_search=ef_search)
    if engine=='weaviate':
        from weaviate_adapter import WeaviateIndex
        return WeaviateIndex(endpoint,ef_search=ef_search)
    if engine=='vespa':
        from vespa_adapter import VespaIndex
        return VespaIndex(endpoint,ef_search=ef_search)
    raise ValueError('unknown engine')


class Pipeline:
    def __init__(self,root,engine,endpoint,ef_search=100,reference=False):
        initialized=time.perf_counter()
        self.root,self.engine,self.endpoint,self.ef_search=root,engine,endpoint,ef_search
        queries=pd.read_parquet(root/'inputs/queries.parquet')
        self.text=dict(zip(queries.query_id.astype(str),queries['query']))
        vectors=np.load(root/'embeddings/queries.npy')
        self.vectors=dict(zip(queries.query_id.astype(str),vectors))
        self.frame=self.ref=self.bm25=None
        self.build_info={'engine':engine,'diagnostic_reference_requested':reference,'facet_sidecar_seconds':0.,'external_bm25_load_seconds':0.}
        if reference or engine in {'pinecone','lancedb','milvus','postgres'}:
            before=time.perf_counter()
            self.frame=pd.concat([pd.read_parquet(p) for p in sorted((root/'inputs').glob('corpus-*.parquet'))],ignore_index=True)
            self.ref=FacetReference(self.frame)
            self.ref.build_lexical()
            self.build_info['facet_sidecar_seconds']=time.perf_counter()-before
        if engine=='postgres':
            before=time.perf_counter()
            self.bm25=BM25Retriever.load(root/'bm25')
            self.build_info['external_bm25_load_seconds']=time.perf_counter()-before
        self.local=threading.local()
        self.mirror_lock=threading.RLock()
        self.write_condition=threading.Condition()
        self.active_writes=0
        self.last_write_finished=0.
        self.active_searches=0
        self.last_search_finished=0.
        self.build_info['pipeline_ready_seconds']=time.perf_counter()-initialized

    def patch(self,payload):
        patches=payload['patches']
        if not 0<len(patches)<=256:
            raise ValueError('patch batch outside experiment bound')
        for p in patches:
            if not set(p)<={'id','color','color_practical','synthetic_value','synthetic_in_stock'}:
                raise ValueError('patch outside synthetic workload')
        with self.write_condition:
            self.active_writes+=1
        try:
            start=time.perf_counter()
            self.index().patch(patches)
            acknowledged=time.perf_counter()
            if self.ref is not None:
                with self.mirror_lock:
                    self.ref.apply_patches(patches)
            return {'updated':len(patches),'synthetic':True,'engine_ack_ms':1000*(acknowledged-start),'mirror_propagation_ms':1000*(time.perf_counter()-acknowledged),'atomic_engine_and_mirror':False}
        finally:
            with self.write_condition:
                self.active_writes-=1
                self.last_write_finished=time.monotonic()
                self.write_condition.notify_all()

    def drain(self):
        # A client timeout does not cancel backend work. Keep delayed searches
        # and mutations out of the next timed point or restoration phase.
        deadline=time.monotonic()+130
        with self.write_condition:
            while self.active_writes or self.active_searches or time.monotonic()-max(self.last_write_finished,self.last_search_finished)<1:
                if time.monotonic()>deadline:
                    raise RuntimeError('Server search/write quiescence deadline exceeded')
                self.write_condition.wait(timeout=.2)
        return {'active_writes':0,'active_searches':0,'quiescent':True}

    def index(self):
        if not hasattr(self.local,'index'):
            self.local.index=create_index(self.engine,self.endpoint,self.ef_search)
        return self.local.index

    def close_connection_index(self):
        # A persistent HTTP connection owns one handler thread and adapter.
        # Keep its SDK connections through warmup and measured requests, then
        # close explicitly when that HTTP connection ends. In particular,
        # Weaviate v4 requires explicit closure of its HTTP/gRPC client.
        index=getattr(self.local,'index',None)
        if index is not None:
            try:
                index.close()
            finally:
                del self.local.index

    def search(self,payload):
        with self.write_condition:
            self.active_searches+=1
        try:
            return self._search(payload)
        finally:
            with self.write_condition:
                self.active_searches-=1
                self.last_search_finished=time.monotonic()
                self.write_condition.notify_all()

    def _search(self,payload):
        start=time.perf_counter()
        qid=str(payload['query_id'])
        text,vector=self.text[qid],self.vectors[qid]
        mode=payload.get('mode','vector')
        depth=int(payload.get('depth',100))
        k=int(payload.get('k',10))
        if depth>1000 or k>1000:
            raise ValueError('depth exceeds experiment cap')
        filters=payload.get('filters')
        query_filters=dict(filters or {})
        gated=bool(payload.get('facets') and mode=='hybrid')
        if gated:
            query_filters['lexical_tokens']=canonical_tokens(text)
        native=self.index()
        lexical=[]
        dense=[]
        if mode in {'lexical','hybrid'}:
            if payload.get('external_bm25',getattr(native,'external_bm25',False)):
                if filters or gated:
                    # Retrieve scores over the complete lexical universe before
                    # applying a hard filter; filtering top-k would be invalid.
                    with self.mirror_lock:
                        mask=self.ref.mask(filters,text if gated else None)
                    token_ids=self.bm25.tokenizer.tokenize([text],update_vocab=False,return_as='ids',show_progress=False)[0]
                    scores=self.bm25.model.get_scores(token_ids)
                    eligible=np.flatnonzero(mask & (scores>0))
                    if len(eligible):
                        order=np.lexsort((self.frame.id.to_numpy()[eligible],-scores[eligible]))[:depth]
                        lexical=[(str(self.frame.id.iloc[i]),float(scores[i])) for i in eligible[order]]
                else:
                    lexical=self.bm25.search({qid:text},depth)[qid]
            else:
                lexical=native.lexical(text,depth,query_filters)
        lexical=ordered(lexical)
        lexical_end=time.perf_counter()
        if mode in {'vector','hybrid'}:
            dense=ordered(native.vector(vector,depth,query_filters))
        vector_end=time.perf_counter()
        if mode=='hybrid':
            hits=fuse([lexical,dense],payload.get('fusion','rrf'),payload.get('weight',.5),depth,k)
        elif mode=='lexical':
            hits=lexical[:k]
        elif mode=='vector':
            hits=dense[:k]
        else:
            raise ValueError('unknown mode')
        facets=None
        if payload.get('facets'):
            # Vector full universe is all filter-eligible products. Lexical and
            # lexical-gated hybrid use canonical token ANY membership.
            facet_text=None if mode=='vector' else text
            if self.engine in {'opensearch','turbopuffer','qdrant','postgres','weaviate','vespa'} and not payload.get('external_facets',False):
                facets=native.facets(facet_text,filters,payload.get('practical',False))
                facet_location='native'
            else:
                with self.mirror_lock:
                    facets=self.ref.facets(facet_text,filters,payload.get('practical',False))
                facet_location='client-side on serving VM'
        else:
            facet_location=None
        end=time.perf_counter()
        return {'hits':hits,'facets':facets,'facet_location':facet_location,'hybrid_universe':'canonical_lexical_gated' if gated else 'union','synthetic':bool(filters and any(x.startswith('synthetic_') for x in filters)) or bool(facets),'phase_ms':{'lexical':1000*(lexical_end-start),'vector':1000*(vector_end-lexical_end),'fusion_and_facets':1000*(end-vector_end),'total':1000*(end-start)}}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--engine',required=True)
    parser.add_argument('--endpoint',required=True)
    parser.add_argument('--bind',default=f'{os.environ.get("ENGINE_EVAL_HOST", "127.0.0.1")}')
    parser.add_argument('--port',type=int,default=8088)
    parser.add_argument('--ef-search',type=int,default=100)
    args=parser.parse_args()
    pipeline=Pipeline(args.root,args.engine,args.endpoint,args.ef_search)
    (args.root/'results'/(args.engine+'-serving-sidecars.json')).write_text(json.dumps(pipeline.build_info,indent=2))
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def finish(self):
            try:
                super().finish()
            finally:
                pipeline.close_connection_index()
        def log_message(self,*args):
            pass
        def do_POST(self):
            try:
                length=int(self.headers.get('Content-Length','0'))
                if self.path not in {'/search','/patch','/drain','/diagnostic-echo'} or not 0<length<131072:
                    raise ValueError('invalid request')
                payload=json.loads(self.rfile.read(length))
                if self.path=='/diagnostic-echo':
                    # Same HTTP parsing/threading/serialization without an
                    # engine call. Never subtract its percentiles from search.
                    response={'synthetic':True,'padding':'x'*4096}
                else:
                    response=pipeline.search(payload) if self.path=='/search' else pipeline.patch(payload) if self.path=='/patch' else pipeline.drain()
                data=json.dumps(response).encode()
                status=200
            except Exception as exc:
                error={'error_type':type(exc).__name__}
                if type(exc).__name__=='ManagedHTTPError':
                    error.update(provider_status=exc.status,retry_after=exc.retry_after)
                data=json.dumps(error).encode()
                status=500
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError):
                pass
    print(json.dumps({'ready':True,'engine':args.engine,'port':args.port}),flush=True)
    ThreadingHTTPServer((args.bind,args.port),Handler).serve_forever()
