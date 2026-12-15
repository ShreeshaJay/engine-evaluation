"""Synthetic score/filter/facet/update contract checks on the pinned CPU host."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
from opensearch import OpenSearchIndex

index=OpenSearchIndex(name='eng-fixture',dim=3)
rows=[{'id':'a','text':'red shirt','brand':'Alpha','color':'red','synthetic_value':10,'synthetic_in_stock':True},
      {'id':'b','text':'blue shirt','brand':'Alpha','color':'blue','synthetic_value':50,'synthetic_in_stock':False},
      {'id':'c','text':'red shoe','brand':'Beta','color':'red','synthetic_value':90,'synthetic_in_stock':True}]
vectors=np.array([[1.,0,0],[0,1.,0],[-1.,0,0]],np.float32)
report={'engine':'OpenSearch','fixture':'three synthetic documents; not performance data','checks':[]}
created=False
try:
    index.create()
    created=True
    index.upsert(rows,vectors)
    index.refresh()
    hits=index.vector([1,0,0],3)
    assert [d for d,s in hits]==['a','b','c'],hits
    assert np.allclose([s for d,s in hits],[1,0,-1],atol=1e-6),hits
    report['checks'].append('vector score conversion including negative inner product')
    assert index.vector([1,0,0],3,{'synthetic_value':{'gte':80}})==[('c',-1.)]
    report['checks'].append('synthetic range filter before top-k')
    assert {d for d,s in index.lexical('shirt')}=={'a','b'}
    report['checks'].append('native lexical')
    facets=index.facets('shirt',{'brand':['Alpha'],'color':['red']})
    assert {b['key']:b['doc_count'] for b in facets['color']['values']['buckets']}=={'blue':1,'red':1},facets
    assert {b['key']:b['doc_count'] for b in facets['brand']['values']['buckets']}=={'Alpha':1},facets
    report['checks'].append('lexical full-universe disjunctive facets')
    index.patch([{'id':'a','color':'green','synthetic_value':99,'synthetic_in_stock':False}])
    index.refresh()
    assert index.vector([1,0,0],1,{'color':'green'})==[('a',1.)]
    report['checks'].append('partial synthetic/color update preserves vector')
    index.delete(['a'])
    index.refresh()
    assert all(d!='a' for d,s in index.vector([1,0,0],3))
    report['checks'].append('delete')
finally:
    if created:
        index.request('DELETE','/eng-fixture')
report['version']=index.request('GET','/')['version']
out=Path('/data/engine-evaluation/results')
out.mkdir(exist_ok=True)
(out/'opensearch-smoke.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
