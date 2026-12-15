"""Cloud-only category extension. Raw records stay outside the repository.

Latency is serial adapter wall time on the serving VM, not a load test. Full-result
facets use native aggregates or the explicitly labeled production mirror. Exact
references and the independent pandas oracle are outside the request timer.
"""
import argparse
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np
import pandas as pd
from serve import create_index
from facet_reference import FacetReference,canonical_tokens
from retrieval_math import exact_topk,recall_at_k
from category_prepare import digest

EXTERNAL={'pinecone','milvus','lancedb'}
FIELDS=['category','category_key']


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2),encoding='utf-8')
    temp.replace(path)


def load(root):
    frame=pd.concat([pd.read_parquet(p) for p in sorted((root/'inputs').glob('corpus-*.parquet'))],ignore_index=True)
    queries=pd.read_parquet(root/'inputs/queries.parquet')
    cases=json.loads((root/'cases.json').read_text())
    queryrows={str(q):i for i,q in enumerate(queries.query_id)}
    qv=np.load(root/'embeddings/queries.npy')
    selected=[queryrows[q] for q in cases['query_ids']]
    return frame,queries.iloc[selected],qv[selected],cases


def independent_facets(frame,text,filters,fields,limit=32):
    """Direct dataframe counts, independent of factorized mirror and adapters."""
    result={}
    lexical=None
    if text is not None:
        wanted=set(canonical_tokens(text))
        lexical=frame.text.map(lambda x:bool(wanted.intersection(canonical_tokens(x))))
    for field in fields:
        mask=pd.Series(True,index=frame.index)
        if lexical is not None:
            mask &= lexical
        for key,value in filters.items():
            if key!=field:
                mask &= frame[key].isin(value if isinstance(value,list) else [value])
        values=frame.loc[mask,field]
        counts=values.value_counts()
        pairs=sorted(counts.items(),key=lambda x:(-x[1],x[0]))[:limit]
        result[field]={'buckets':[{'key':str(k),'doc_count':int(c)} for k,c in pairs],'missing_count':int(values.isna().sum())}
    return result


def normalized(result,engine):
    return {field:{'buckets':[{'key':b['key'],'doc_count':b['doc_count']} for b in (value['values']['buckets'] if engine=='opensearch' else value['buckets'])],'missing_count':value.get('missing_count',0)} for field,value in result.items()}


def update_oracles(frame,updates):
    """Freeze update expectations before engine writes or visibility timers."""
    metadata=frame[['id',*FIELDS]].set_index('id').copy()
    original=independent_facets(metadata,None,{},FIELDS)
    for patch in updates:
        assert metadata.loc[patch['id'],FIELDS].to_dict()==patch['original']
        metadata.loc[patch['id'],FIELDS]=[patch['synthetic'][field] for field in FIELDS]
    return {'reassign':independent_facets(metadata,None,{},FIELDS),'restore':original}


def fixture(args):
    from test_category_contract import CategoryContract
    test=CategoryContract(); test.setUp()
    frame=test.frame.copy()
    frame['brand_practical']='value:A'
    frame['color_practical']='value:Red'
    rows=frame.astype(object).where(pd.notna(frame),None).to_dict('records')
    vector=np.zeros((len(rows),768),dtype=np.float32); vector[:,0]=1
    original=index_for(args)
    if args.engine in {'pinecone','turbopuffer','vespa'}:
        if args.engine!='vespa':
            assert args.phase=='fixture'
        index=original
    else:
        cls=type(original); original.close()
        index=cls(args.endpoint,name='EngFixture' if args.engine=='weaviate' else 'eng_fixture')
    index.category_fields=FIELDS
    index.category_extension=True
    # Managed fixture resource creation requires its own admitted controller.
    if args.engine=='lancedb':
        # Tiny correctness fixture uses one IVF partition; full builds retain
        # the original 16-partition setting. No fixture performance claims.
        index.num_partitions=1
    if hasattr(index,'create'): index.create()
    index.initial_ingest=True
    index.upsert(rows,vector); index.ids=frame.id.tolist(); index.refresh()
    def await_ids(filters,expected):
        deadline=time.monotonic()+90
        while True:
            observed=set(d for d,_ in index.vector(vector[0],100,filters))
            if observed==expected:
                return
            if time.monotonic()>deadline:
                raise AssertionError('Fixture eligibility did not converge')
            time.sleep(.25)
    try:
        filters={'category_key':['google:166'],'color':['Red']}
        await_ids(filters,{'a'})
        assert index.vector(vector[0],100,{'category_key':[]})==[]
        if args.engine not in EXTERNAL:
            actual=normalized(index.facets('red',filters,fields=['category_key','color'],limit=32,include_ranges=False),args.engine)
            assert actual==independent_facets(frame,'red',filters,['category_key','color']),(actual,'fixture facet mismatch')
        index.patch([{'id':'a','category':'Unidentifiable','category_key':'unidentifiable:'}]); index.refresh()
        await_ids({'category_key':['unidentifiable:']},{'a','c'})
        index.patch([{'id':'a','category':'Apparel','category_key':'google:166'}]); index.refresh()
        await_ids({'category_key':['google:166']},{'a','b'})
        fixture_result={'passed':True,'synthetic_fixture':True,'missing_distinct_from_unidentifiable':True,'runner_sha256':digest(Path(__file__)),'config':index.config()}
        write(args.root/'results'/args.engine/('fixture-'+fixture_result['runner_sha256'][:12]+'.json'),fixture_result)
        write(args.root/'results'/args.engine/'fixture.json',fixture_result)
    finally:
        # This function created the named fixture on the disposable extension host.
        if args.engine=='qdrant': index.request('DELETE',index.path)
        elif args.engine=='opensearch': index.request('DELETE','/'+index.name)
        elif args.engine=='lancedb': index.db.drop_table(index.name)
        elif args.engine=='milvus': index.client.drop_collection(index.name)
        elif args.engine=='postgres': index.connection.execute('DROP TABLE eng_fixture')
        elif args.engine=='weaviate': index.request('DELETE','/v1/schema/'+index.name)
        elif args.engine=='vespa': index.delete(frame.id.tolist())
        index.close()


def index_for(args,category=True):
    settings=json.loads((Path(__file__).resolve().parents[1]/'configs/category-search-settings.json').read_text())
    selected={'selected_ef_search':settings[args.engine]}
    if args.engine in {'pinecone','turbopuffer'}:
        from managed import PineconeIndex,TurbopufferIndex
        resource=json.loads((args.root/'results'/f'{args.engine}-{args.phase}-resource.json').read_text())
        assert resource['status']=='ready_or_reserved_for_first_upsert'
        os.environ['ENGINE_EVAL_METER_DIR']=str(args.root/'managed-meter')
        cls=PineconeIndex if args.engine=='pinecone' else TurbopufferIndex
        index=cls(resource['endpoint'],name=resource['name'])
        index.category_extension=True
        if args.engine=='turbopuffer': index.ef_search=selected.get('selected_ef_search',100)
    elif args.engine=='vespa':
        from vespa_adapter import VespaIndex
        index=VespaIndex(args.endpoint,ef_search=selected.get('selected_ef_search',100),skip_reranker=True)
    else:
        index=create_index(args.engine,args.endpoint,selected.get('selected_ef_search',100))
    index.category_fields=FIELDS if category else []
    index.category_extension=True
    return index


def verify(root):
    manifest=json.loads((root/'manifest.json').read_text())
    for shard in manifest['shards']:
        assert digest(root/'inputs'/shard['name'])==shard['joined_sha256']
        assert digest(root/'embeddings'/Path(shard['name']).with_suffix('.npy'))==shard['vector_sha256']
    assert digest(root/'inputs/queries.parquet')==manifest['queries_sha256']
    assert digest(root/'embeddings/queries.npy')==manifest['query_vectors_sha256']
    assert digest(root/'cases.json')==manifest['cases_sha256']
    write(root/'results/input-verification.json',{'verified':True,'manifest_sha256':digest(root/'manifest.json'),'category_sha256':manifest['category_sha256']})


def references(root):
    frame,queries,vectors,contract=load(root)
    ref=FacetReference(frame)
    result={}
    for case in contract['cases']:
        allowed=set(frame.loc[ref.mask(case['filters']),'id'])
        assert len(allowed)==case['eligible_count']
        def shards():
            for path in sorted((root/'inputs').glob('corpus-*.parquet')):
                ids=pd.read_parquet(path,columns=['id']).id.tolist()
                yield ids,np.load(root/'embeddings'/path.with_suffix('.npy').name,mmap_mode='r')
        result[case['name']]=exact_topk(shards(),vectors,k=100,allowed=allowed)
        print(json.dumps({'reference_case':case['name'],'eligible':len(allowed)}),flush=True)
    ref.build_lexical()
    facet_cases=[{'text':None,'query_id':None,'filters':{},'fields':['category_key']}]
    multi=next(c['filters'] for c in contract['cases'] if c['name']=='multi_select')
    for q in list(queries.itertuples())[:5]:
        for filters,fields in [({},['category_key']),(multi,['category_key','brand','color'])]:
            facet_cases.append({'text':q.query,'query_id':str(q.query_id),'filters':filters,'fields':fields})
        eligible=frame.loc[ref.mask(multi,text=q.query),['brand','color']].dropna()
        if len(eligible):
            pairs=eligible.value_counts()
            brand,color=sorted(pairs.index,key=lambda x:(-pairs[x],x[0],x[1]))[0]
            facet_cases.append({'text':q.query,'query_id':str(q.query_id),'filters':{**multi,'brand':[brand],'color':[color]},'fields':['category_key','brand','color']})
    for case in facet_cases:
        case['expected']=independent_facets(frame,case['text'],case['filters'],case['fields'])
        assert normalized(ref.facets(case['text'],case['filters'],fields=case['fields'],limit=32,include_ranges=False),'reference')==case['expected']
    write(root/'references.json',{'cases_sha256':digest(root/'cases.json'),'topk':result,'metric':'float32 normalized dot product; score ties by product ID','facet_cases':facet_cases,'synthetic_update_expected':update_oracles(frame,contract['synthetic_updates']),'facet_selection':'Frozen development queries; frequent category pair; highest-count nonmissing brand/color pair within lexical ANY and selected categories, ties by brand then color. Selected before any engine results.'})


def ingest(args):
    out=args.root/'results'/args.engine/args.phase
    if out.exists():
        raise RuntimeError('Preserve existing attempt; refusing replay')
    out.mkdir(parents=True)
    index=index_for(args,category=args.phase=='category')
    index.initial_ingest=True
    started=time.perf_counter()
    index.create() if hasattr(index,'create') else None
    count=0
    with (out/'ingest.jsonl').open('w') as log:
        for shard in sorted((args.root/'inputs').glob('corpus-*.parquet')):
            frame=pd.read_parquet(shard)
            if args.phase=='baseline':
                frame=frame.drop(columns=FIELDS)
            vectors=np.load(args.root/'embeddings'/shard.with_suffix('.npy').name,mmap_mode='r')
            rows=frame.astype(object).where(pd.notna(frame),None).to_dict('records')
            for offset in range(0,len(rows),256):
                index.upsert(rows[offset:offset+256],vectors[offset:offset+256])
            count+=len(rows)
            index.ids.extend(frame.id.tolist())
            item={'documents':count,'elapsed_seconds':time.perf_counter()-started,'shard':shard.name}
            log.write(json.dumps(item)+'\n'); log.flush()
            print(json.dumps(item),flush=True)
    acknowledged=time.perf_counter()
    ready=index.refresh()
    def observed_count():
        if args.engine=='opensearch': return index.request('GET','/'+index.name+'/_count')['count']
        if args.engine=='qdrant': return index.request('POST',index.path+'/points/count',{'exact':True})['result']['count']
        if args.engine=='postgres': return ready['rows']
        if args.engine=='lancedb': return ready['count']
        if args.engine=='milvus': return int(ready['row_count'])
        if args.engine in {'weaviate','vespa'}: return int(ready)
        return index.readiness['reported_count']
    observed=observed_count()
    assert observed==count, f'Indexed count {observed} differs from acknowledged count {count}'
    if args.engine=='opensearch':
        index.request('PUT','/'+index.name+'/_settings',{'index':{'refresh_interval':'1s'}})
    import resource
    # Retain native readiness diagnostics without assuming every SDK object is
    # JSON serializable. Non-JSON leaves are explicitly marked by type.
    ready_diagnostic=json.loads(json.dumps(ready,default=lambda value:{'non_json_python_type':type(value).__name__}))
    write(out/'ingest.json',{'documents':count,'observed_count':observed,'ack_seconds':acknowledged-started,'ready_seconds':time.perf_counter()-started,'config':index.config(),'phase':args.phase,'category_metadata':args.phase=='category','reranking_in_extension':False,'ingest_process_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'readiness':getattr(index,'readiness',None),'native_readiness':ready_diagnostic,'backoffs':getattr(index,'ingest_backoffs',[])})
    index.close()


def measure(args):
    out=args.root/'results'/args.engine/'category'
    if (out/'measurements.jsonl').exists():
        raise RuntimeError('Existing measured attempt must be preserved')
    frame,queries,vectors,contract=load(args.root)
    index=index_for(args)
    row_by_id={str(value):i for i,value in enumerate(frame.id)}
    manifest=json.loads((args.root/'manifest.json').read_text())
    ends=np.cumsum([s['rows'] for s in manifest['shards']])
    starts=np.r_[0,ends[:-1]]
    banks=[np.load(args.root/'embeddings'/Path(s['name']).with_suffix('.npy'),mmap_mode='r') for s in manifest['shards']]
    def boundary_score_recall(hits,expected,query,allowed):
        if not expected:
            return None
        accepted=0
        for doc in set(d for d,_ in hits[:100]) & allowed:
            row=row_by_id[doc]
            bank=int(np.searchsorted(ends,row,side='right'))
            score=float(np.dot(query,banks[bank][row-starts[bank]]))
            accepted+=score>=expected[-1][1]-1e-6
        return accepted/len(expected)
    ref=FacetReference(frame)
    ref.build_lexical()
    refs=json.loads((args.root/'references.json').read_text())
    assert refs['cases_sha256']==digest(args.root/'cases.json')
    records=[]
    def emit(row):
        records.append(row)
        with (out/'measurements.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        print(json.dumps({k:v for k,v in row.items() if k not in {'query_id','filters'}}),flush=True)
    def facets(text=None,filters=None,fields=None):
        target=ref if args.engine in EXTERNAL else index
        return normalized(target.facets(text,filters,fields=fields or ['category_key'],limit=32,include_ranges=False),'reference' if args.engine in EXTERNAL else args.engine)
    try:
        for case in contract['cases']:
            allowed=set(frame.loc[ref.mask(case['filters']),'id'])
            for i,(q,vector) in enumerate(zip(queries.itertuples(),vectors)):
                begin=time.perf_counter()
                try:
                    hits=index.vector(vector,k=100,filters=case['filters'])
                    elapsed=1000*(time.perf_counter()-begin)
                    ids=[d for d,_ in hits]
                    expected=refs['topk'][case['name']][i]
                    emit({'kind':'filtered_ann','case':case['name'],'query_id':str(q.query_id),'ms':elapsed,'eligible':len(allowed),'returned':len(ids),'filter_violations':len(set(ids)-allowed),'duplicates':len(ids)-len(set(ids)),'short_return':max(0,min(100,len(allowed))-len(ids)),'recall_at_100':recall_at_k(hits,expected,100),'boundary_score_recall_at_100_tolerance_1e_6':boundary_score_recall(hits,expected,vector,allowed),'error':None})
                except Exception as error:
                    emit({'kind':'filtered_ann','case':case['name'],'query_id':str(q.query_id),'ms':1000*(time.perf_counter()-begin),'error':str(error)[:300]})
        # Global category count covers all 22 values, not a top-20 truncation.
        facet_cases=refs['facet_cases']
        for number,case in enumerate(facet_cases):
            text,filters,fields=case['text'],case['filters'],case['fields']
            expected=case['expected']
            assert normalized(ref.facets(text,filters,fields=fields,limit=32,include_ranges=False),'reference')==expected,'Independent count oracle disagreement'
            for repeat in range(3):
                begin=time.perf_counter()
                try:
                    actual=facets(text,filters,fields)
                    elapsed=1000*(time.perf_counter()-begin)
                    emit({'kind':'facets','case':number,'repeat':repeat,'ms':elapsed,'correct':actual==expected,'location':'external serving mirror' if args.engine in EXTERNAL else 'native engine','fields':fields,'error':None})
                    if actual!=expected:
                        write(out/f'facet-mismatch-{number}-{repeat}.json',{'actual':actual,'expected':expected})
                except Exception as error:
                    emit({'kind':'facets','case':number,'repeat':repeat,'ms':1000*(time.perf_counter()-begin),'error':str(error)[:300]})
                # Same vector request and lexical eligibility in both arms.
                # Count work runs on the serving host; the oracle is untimed.
                query_position=0 if text is None else queries['query'].tolist().index(text)
                request_filters=dict(filters)
                if text is not None:
                    request_filters['lexical_tokens']=canonical_tokens(text)
                paired={}
                try:
                    for with_facets in ([False,True] if repeat%2==0 else [True,False]):
                        start=time.perf_counter()
                        index.vector(vectors[query_position],k=100,filters=request_filters)
                        if with_facets:
                            paired_counts=facets(text,filters,fields)
                        paired[with_facets]=1000*(time.perf_counter()-start)
                    emit({'kind':'paired_facet_work','case':number,'repeat':repeat,'without_facets_ms':paired[False],'with_facets_ms':paired[True],'added_ms':paired[True]-paired[False],'correct':paired_counts==expected,'error':None})
                except Exception as error:
                    emit({'kind':'paired_facet_work','case':number,'repeat':repeat,'error':str(error)[:300]})
        updates=contract['synthetic_updates']
        original=[{'id':p['id'],**p['original']} for p in updates]
        synthetic=[{'id':p['id'],**p['synthetic']} for p in updates]
        def visible(patches):
            by_key={}
            for p in patches:
                by_key.setdefault((p['category_key'],p['category']),[]).append(p['id'])
            for (key,label),ids in by_key.items():
                hits=index.vector(vectors[0],k=len(ids),filters={'id':ids,'category_key':[key],'category':[label]})
                if set(d for d,_ in hits)!=set(ids):
                    return False
            return True
        def mutate(patches,stage):
            expected=refs['synthetic_update_expected'][stage]
            start=time.perf_counter()
            index.patch(patches)
            ack=time.perf_counter()
            # The mirror updates after acknowledgement, never described as native.
            if args.engine in EXTERNAL:
                ref.apply_patches(patches)
            previous=0.
            while True:
                poll_started=time.perf_counter()-ack
                valid=visible(patches) and facets(fields=FIELDS)==expected
                elapsed=time.perf_counter()-ack
                if valid or elapsed>90:
                    emit({'kind':'synthetic_category_update','stage':stage,'synthetic':True,'documents':len(patches),'ack_ms':1000*(ack-start),'visibility_lower_ms':previous*1000,'visibility_upper_ms':elapsed*1000 if valid else None,'restored':valid if stage=='restore' else None,'correct':valid,'facet_location':'external serving mirror' if args.engine in EXTERNAL else 'native engine'})
                    if not valid:
                        raise RuntimeError('Synthetic category update did not become observable within 90 seconds')
                    return
                previous=poll_started  # Failed response END is not a valid lower bound.
                time.sleep(.25)
        try:
            mutate(synthetic,'reassign')
        finally:
            mutate(original,'restore')
    finally:
        index.close()
        summary={'engine':args.engine,'observations':len(records),'errors':sum(bool(r.get('error')) for r in records),'filter_violations':sum(r.get('filter_violations',0) for r in records),'incorrect_counts_or_updates':sum(r.get('correct') is False for r in records),'timing_scope':'Serial adapter wall time on serving VM; no load/concurrency capacity claims; correctness oracle excluded','facet_implementation':'external serving mirror' if args.engine in EXTERNAL else 'native engine','pipeline_attribution':'ANN fidelity with frozen vectors and selected configuration; no semantic relevance or labeling-accuracy claim'}
        write(out/'summary.json',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--action',choices=['verify','references','fixture','ingest','measure'],required=True)
    p.add_argument('--engine')
    p.add_argument('--endpoint')
    p.add_argument('--phase',choices=['baseline','category','fixture'],default='category')
    args=p.parse_args()
    try:
        if args.action=='verify': verify(args.root)
        elif args.action=='references': references(args.root)
        elif args.action=='fixture': fixture(args)
        elif args.action=='ingest': ingest(args)
        else: measure(args)
    except Exception:
        error=traceback.format_exc()
        for key in ['TURBOPUFFER_API_KEY','PINECONE_API_KEY']:
            if os.environ.get(key): error=error.replace(os.environ[key],'[REDACTED]')
        write(args.root/'results'/f'{args.engine or args.action}-{args.phase}-{args.action}-failure-{time.time_ns()}.json',{'traceback':error,'runner_sha256':digest(Path(__file__))})
        raise
