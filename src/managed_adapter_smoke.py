"""Validate reusable managed adapters and hosted reranker access on tiny fixtures."""
import json
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
from managed import TurbopufferIndex,PineconeIndex
from managed_smoke import call,fixture,check

root=Path(__file__).resolve().parents[1]
name='eng-eval-adapter-smoke-20261126'
report={'fixture':'three synthetic documents; no performance claims','checks':[],'cleanup':{}}


def verify(index):
    rows=fixture()
    vectors=[row.pop('vector') for row in rows]
    index.upsert(rows,vectors)
    check(index.backend+'/ready',lambda: index.vector([1.,0,0],1)==[('a',1.)])
    assert index.vector([1.,0,0],1,{'synthetic_value':{'gte':80}})[0][0]=='c'
    assert {d for d,s in index.lexical('shirt')}=={'a','b'}
    assert index.vector([1.,0,0],3,{'lexical_tokens':['shoe']})[0][0]=='c'
    report['checks'].append({'engine':index.backend,'vector_lexical_synthetic_range_canonical_gate':True})
    if index.backend=='turbopuffer':
        facets=index.facets('shirt',{'brand':['Alpha'],'color':['red']})
        assert facets['color']['buckets']==[{'key':'blue','doc_count':1},{'key':'red','doc_count':1}],facets
        assert facets['synthetic_value']['buckets'][0]['doc_count']==1,facets
        report['checks'].append({'engine':index.backend,'native_disjunctive_facets_and_synthetic_ranges':True})
        result=index.request('POST',index.path+'/query',{'rank_by':['id','asc'],'top_k':3,'include_attributes':['text'],'rerank_by':{'model':'voyage/rerank-3-lite','attribute':'text','query':'red cotton shirt'}})
        assert {r['id'] for r in result['rows']}=={'a','b','c'}
        report['checks'].append({'engine':index.backend,'hosted_rerank':'voyage/rerank-3-lite','returned_ids':[r['id'] for r in result['rows']],'billing':result.get('billing')})
    else:
        result=call('pinecone','POST','https://api.pinecone.io/rerank',{'model':'bge-reranker-v2-m3','query':'red cotton shirt','documents':[{'id':r['id'],'text':r['text']} for r in rows],'rank_fields':['text'],'top_n':3,'return_documents':False})
        assert len(result['data'])==3
        report['checks'].append({'engine':index.backend,'hosted_rerank':'bge-reranker-v2-m3','returned_indices':[r['index'] for r in result['data']],'usage':result.get('usage')})
    report.setdefault('metered_usage',{})[index.backend]=index.usage


if __name__ == "__main__":
    (root / "results").mkdir(exist_ok=True)
    for provider in ['turbopuffer','pinecone']:
        created=False
        try:
            if provider=='turbopuffer':
                listed=call(provider,'GET','https://gcp-us-east4.turbopuffer.com/v1/namespaces')
                assert not any(x.get('id')==name for x in listed.get('namespaces',[]))
                index=TurbopufferIndex(name=name,dim=3)
                created=True
            else:
                listed=call(provider,'GET','https://api.pinecone.io/indexes')
                assert not any(x['name']==name for x in listed['indexes'])
                result=call(provider,'POST','https://api.pinecone.io/indexes',{'name':name,'deployment':{'deployment_type':'managed','cloud':'gcp','region':'us-central1'},'read_capacity':{'mode':'OnDemand'},'deletion_protection':'disabled','schema':{'fields':{'text':{'type':'string','full_text_search':{}},'embedding':{'type':'dense_vector','dimension':3,'metric':'cosine'}}}})
                created=True
                check('pinecone/index-ready',lambda:call(provider,'GET','https://api.pinecone.io/indexes/'+name).get('status',{}).get('ready',False),timeout=120)
                index=PineconeIndex('https://'+result['host'],name=name,dim=3)
            verify(index)
        except Exception as exc:
            report.setdefault('failures',[]).append({'engine':provider,'type':type(exc).__name__,'detail':str(exc)[:1000]})
        finally:
            if created:
                path='https://gcp-us-east4.turbopuffer.com/v2/namespaces/'+name if provider=='turbopuffer' else 'https://api.pinecone.io/indexes/'+name
                call(provider,'DELETE',path,accepted=(200,202,204,404))
                report['cleanup'][provider]='delete_acknowledged'
        (root/'results/managed-adapter-smoke.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    raise SystemExit(bool(report.get('failures')))
