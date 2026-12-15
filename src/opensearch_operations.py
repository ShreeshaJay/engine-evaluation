"""Small synthetic capability demonstrations, isolated from the corpus.

Run only between measurements. Timings describe this tiny workflow, not the
cost of migrating the full catalog. No claims about multi-node HA are made.
"""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
from opensearch import OpenSearchIndex


def main(root):
    api=OpenSearchIndex()
    names=['eng-ops-v1','eng-ops-v2']
    alias='eng-ops-active'
    existing=api.request('GET','/_cat/indices?format=json')
    assert not any(x['index'] in names for x in existing),'Refusing existing fixture indexes'
    checks=[]
    started=time.perf_counter()
    created=[]
    def record(capability,detail,**extra):
        checks.append({'capability':capability,'classification':'native','observed':True,'detail':detail,**extra})
    try:
        body={'settings':{'number_of_shards':1,'number_of_replicas':0,'index.knn':True,'analysis':{'filter':{'study_synonyms':{'type':'synonym','synonyms':['tee, shirt']}},'analyzer':{'study_synonym':{'tokenizer':'standard','filter':['lowercase','study_synonyms']}}}},'mappings':{'properties':{'title':{'type':'text','fields':{'english':{'type':'text','analyzer':'english'},'synonyms':{'type':'text','analyzer':'study_synonym'}}},'brand':{'type':'text'},'synthetic_value':{'type':'integer'},'vector':{'type':'knn_vector','dimension':3,'method':{'engine':'faiss','name':'hnsw','space_type':'innerproduct'}}}}}
        api.request('PUT','/'+names[0],body)
        created.append(names[0])
        documents=[{'title':'running shoes','brand':'Alpha','synthetic_value':1,'vector':[1,0,0]},{'title':'shirt','brand':'shoes','synthetic_value':9,'vector':[0,1,0]}]
        for i,doc in enumerate(documents):
            api.request('PUT',f'/{names[0]}/_doc/{i}',doc)
        api.request('POST','/'+names[0]+'/_refresh')
        def search(query,index=names[0]):
            return api.request('POST','/'+index+'/_search',{'query':query})['hits']['hits']
        assert [x['_id'] for x in search({'match':{'title.english':'run'}})]==['0']
        record('stemming','English analyzer matched run to running')
        assert [x['_id'] for x in search({'match':{'title.synonyms':'tee'}})]==['1']
        record('synonyms','Inline tee/shirt synonym analyzer')
        assert [x['_id'] for x in search({'match':{'title':{'query':'shrit','fuzziness':1}}})]==['1']
        record('typo_tolerance','Fuzzy match with a transposition and edit-distance bound 1')
        hits=search({'multi_match':{'query':'shoes','fields':['title^4','brand'],'type':'best_fields'}})
        assert hits[0]['_id']=='0' and len(hits)==2
        record('per_field_boosts','Multi-match best_fields title^4 plus brand; not labelled BM25F')
        hits=search({'function_score':{'query':{'match_all':{}},'field_value_factor':{'field':'synthetic_value','factor':1,'modifier':'none'},'boost_mode':'replace'}})
        assert [x['_id'] for x in hits]==['1','0']
        record('business_boost','Function-score synthetic numeric field',synthetic=True)
        begin=time.perf_counter()
        api.request('PUT','/'+names[0]+'/_mapping',{'properties':{'new_keyword':{'type':'keyword'},'vector_v2':{'type':'knn_vector','dimension':4,'method':{'engine':'faiss','name':'hnsw','space_type':'innerproduct'}}}})
        api.request('POST','/'+names[0]+'/_update/0',{'doc':{'new_keyword':'added','vector_v2':[1,0,0,0]}})
        api.request('POST','/'+names[0]+'/_refresh')
        hits=search({'knn':{'vector_v2':{'vector':[1,0,0,0],'k':1}}})
        assert hits[0]['_id']=='0'
        record('field_and_vector_dimension_addition','Added keyword and second vector field of dimension 4 beside dimension 3',fixture_wall_ms=1000*(time.perf_counter()-begin))
        try:
            api.request('PUT','/'+names[0]+'/_mapping',{'properties':{'title':{'type':'text','analyzer':'english'}}})
        except RuntimeError as exc:
            assert 'HTTP 400' in str(exc),str(exc)
            record('analyzer_change_requires_reindex','Changing an existing field analyzer rejected with HTTP 400')
        else:
            raise AssertionError('Unexpected in-place analyzer change; inspect semantics')
        # Reindex into a new schema, then atomically swap the read alias.
        api.request('POST','/_aliases',{'actions':[{'add':{'index':names[0],'alias':alias}}]})
        replacement=json.loads(json.dumps(body))
        replacement['mappings']['properties']['title']['analyzer']='english'
        api.request('PUT','/'+names[1],replacement)
        created.append(names[1])
        begin=time.perf_counter()
        moved=api.request('POST','/_reindex?refresh=true',{'source':{'index':names[0]},'dest':{'index':names[1]}})
        assert moved['created']==2 and not moved.get('failures')
        api.request('POST','/_aliases',{'actions':[{'remove':{'index':names[0],'alias':alias}},{'add':{'index':names[1],'alias':alias}}]})
        assert [x['_id'] for x in search({'match':{'title':'run'}},alias)]==['0']
        record('blue_green_alias','Reindexed two synthetic documents and atomically switched alias to English analyzer',fixture_wall_ms=1000*(time.perf_counter()-begin))
    finally:
        for name in reversed(created):
            api.request('DELETE','/'+name)
    result={'engine':'opensearch','version':'3.10.1','fixture':'two synthetic documents, not full-corpus migration measurements','checks':checks,'deleted':created,'seconds':time.perf_counter()-started}
    (root/'results/opensearch-operations-fixture.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    main(parser.parse_args().root)
