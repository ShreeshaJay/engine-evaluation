"""Tiny synthetic adapter contract on the CPU host, before full ingestion.

Uses isolated fixture collections except Vespa's already-deployed empty schema.
Polls eventual search visibility. Timings are setup diagnostics, not benchmarks.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from serve import create_index


def main(args):
    index=create_index(args.engine,args.endpoint)
    cls=type(index)
    name='EngFixture' if args.engine=='weaviate' else 'eng_fixture'
    if args.engine!='vespa':
        index.close()
        index=cls(args.endpoint,name=name)
    rows=[{'id':'eng_fixture_a','text':'red shirt','brand':'Alpha','color':'red','synthetic_value':10,'synthetic_in_stock':True},
          {'id':'eng_fixture_b','text':'blue shirt','brand':'Alpha','color':'blue','synthetic_value':50,'synthetic_in_stock':False},
          {'id':'eng_fixture_c','text':'red shoe','brand':'Beta','color':'red','synthetic_value':90,'synthetic_in_stock':True}]
    for row in rows:
        row.update(brand_practical='value:'+row['brand'],color_practical='value:'+row['color'])
    vectors=np.zeros((3,768),dtype=np.float32)
    vectors[0,0]=vectors[1,1]=1
    vectors[2,0]=-1
    if args.engine=='lancedb':
        index.num_partitions=1
    checks=[]
    diagnostics={}
    created=False
    peer=None
    def expect(fn,description):
        deadline=time.monotonic()+120
        while True:
            if fn():
                checks.append(description)
                return
            if time.monotonic()>=deadline:
                raise AssertionError(description)
            time.sleep(.1)
    def all_hits():
        return sorted(index.vector(vectors[0],3),key=lambda x:(-x[1],x[0]))
    try:
        index.create()
        created=True
        index.upsert(rows,vectors)
        index.refresh()
        if args.engine=='milvus':
            from cold_prepare import milvus_load_status,milvus_collection_ready
            state=milvus_load_status(args.endpoint,name)
            assert milvus_collection_ready(state),state
            diagnostics['collection_load_status']=state
            checks.append('non-search default-partition status reports Loaded at 100 percent')
        if args.engine=='lancedb':
            peer=cls(args.endpoint,name=name)
            peer.num_partitions=1
            assert peer.cache_session is index.cache_session and peer.db is not index.db
            checks.append('embedded adapters share one process cache with separate connections')
        expect(lambda:[d for d,s in all_hits()]==[r['id'] for r in rows], 'vector ordering')
        assert np.allclose([s for d,s in all_hits()],[1,0,-1],atol=1e-5),all_hits()
        checks.append('common dot scores including negative similarity')
        expect(lambda:{d for d,s in index.vector(vectors[0],3,{'brand':['Alpha']})}=={'eng_fixture_a','eng_fixture_b'}, 'exact case-preserved categorical membership')
        expect(lambda:not index.vector(vectors[0],3,{'brand':['alpha']}), 'categorical filters do not fold case')
        expect(lambda:not index.vector(vectors[0],3,{'brand_practical':['value:alpha']}), 'practical categorical filters do not fold case')
        expect(lambda:not index.vector(vectors[0],3,{'id':['ENG_FIXTURE_A']}), 'product id filters do not fold case')
        expect(lambda:[d for d,s in index.vector(vectors[0],3,{'synthetic_value':{'gte':80}})]==['eng_fixture_c'], 'synthetic range filtering')
        expect(lambda:{d for d,s in index.vector(vectors[0],3,{'lexical_tokens':['shirt']})}=={'eng_fixture_a','eng_fixture_b'}, 'canonical lexical gate')
        if not getattr(index,'external_bm25',False):
            expect(lambda:{d for d,s in index.lexical('shirt',3)}=={'eng_fixture_a','eng_fixture_b'},'native lexical membership')
        if args.engine in {'qdrant','postgres','weaviate','vespa'}:
            f=index.facets('shirt',{'brand':['Alpha'],'color':['red']})
            assert {x['key']:x['doc_count'] for x in f['color']['buckets']}=={'blue':1,'red':1},f
            checks.append('native full-result disjunctive facets')
        if args.engine=='vespa':
            # Exercise the actual ONNX/global-phase path while the catalog is
            # still a disposable fixture. The later three-development-query
            # parity check remains mandatory before held-out reranking.
            import onnxruntime as ort
            options=ort.SessionOptions()
            options.intra_op_num_threads=4
            options.inter_op_num_threads=1
            runtime=ort.InferenceSession(str(args.root/'models/cross-encoder/model.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
            query='red shirt'
            ids=[r['id'] for r in rows]
            texts=[r['text'] for r in rows]
            inputs=index.tokenizer([query]*len(rows),texts,padding=True,truncation=True,max_length=512,return_tensors='np')
            expected=dict(zip(ids,runtime.run(None,dict(inputs))[0].reshape(-1)))
            actual=index.rerank(query,ids,texts)
            assert len(actual)==len(ids) and {d for d,s in actual}==set(ids),'Synthetic native rerank changed candidate membership'
            error=max(abs(float(expected[d])-s) for d,s in actual)
            diagnostics['synthetic_native_rerank']={'candidates':len(ids),'max_abs_score_error':error,'tolerance':.001,'scope':'setup parity only; not quality or performance evidence'}
            assert error<.001,f'Synthetic native rerank score error {error}'
            checks.append('synthetic native ONNX rerank preserves candidates and matches shared runtime within 1e-3')
            del runtime
        index.patch([{'id':'eng_fixture_a','color':'green','color_practical':'value:green','synthetic_value':99,'synthetic_in_stock':False}])
        index.refresh()
        expect(lambda:[d for d,s in index.vector(vectors[0],1,{'color':['green'],'synthetic_value':{'gte':99},'synthetic_in_stock':False})]==['eng_fixture_a'],'partial update preserves vector')
        if peer is not None:
            expect(lambda:[d for d,s in peer.vector(vectors[0],1,{'color':['green'],'synthetic_value':{'gte':99}})]==['eng_fixture_a'],'second embedded handle observes partial update')
            peer.close()
            peer=None
            expect(lambda:[d for d,s in index.vector(vectors[0],1)]==['eng_fixture_a'],'closing one embedded connection preserves another')
        index.patch([{'id':'eng_fixture_a','color':None,'color_practical':'missing:'}])
        index.refresh()
        expect(lambda:[d for d,s in index.vector(vectors[0],1,{'color_practical':['missing:']})]==['eng_fixture_a'],'partial update can restore a missing categorical value')
        expect(lambda:all(d!='eng_fixture_a' for d,s in index.vector(vectors[0],3,{'color':['green']})),'removing a categorical value clears its old filter membership')
        index.upsert([rows[0]],vectors[:1])
        index.refresh()
        expect(lambda:[d for d,s in index.vector(vectors[0],1,{'color':['red'],'synthetic_value':{'lte':10}})]==['eng_fixture_a'],'full-document upsert restores original')
        index.delete(['eng_fixture_a'])
        index.refresh()
        expect(lambda:all(d!='eng_fixture_a' for d,s in index.vector(vectors[0],3)),'delete becomes searchable')
    finally:
        try:
            if peer is not None:
                peer.close()
        finally:
            try:
                if created:
                    if args.engine=='qdrant': index.request('DELETE',index.path)
                    elif args.engine=='lancedb': index.db.drop_table(name)
                    elif args.engine=='postgres': index.connection.execute('DROP TABLE eng_fixture')
                    elif args.engine=='milvus': index.client.drop_collection(collection_name=name)
                    elif args.engine=='weaviate': index.request('DELETE','/v1/schema/'+name)
                    elif args.engine=='vespa': index.delete([r['id'] for r in rows])
            finally:
                index.close()
    result={'engine':args.engine,'fixture':'three synthetic 768-dimensional documents; not performance data','checks':checks,'diagnostics':diagnostics,'deleted':True,'config':index.config()}
    target=args.root/'results'/(args.engine+'-fixture.json')
    target.write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--engine',required=True,choices=['qdrant','lancedb','postgres','milvus','weaviate','vespa'])
    parser.add_argument('--endpoint',required=True)
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    main(parser.parse_args())
