"""Freeze the category extension without changing source labels or embeddings."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd

SEED=20261211
CATEGORY_SHA='77a3e77cd37fcda2c6cc77fadeac8d27902af1449761d85cd4d8dbf7537479cd'


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):
            h.update(block)
    return h.hexdigest()


def prepare(args):
    if args.output.exists():
        raise RuntimeError('Output already exists; preserve frozen inputs')
    assert digest(args.categories)==CATEGORY_SHA,'Category handoff changed'
    labels=pd.read_csv(args.categories,dtype=str,keep_default_na=False)
    assert len(labels)==1215854 and labels.product_id.is_unique
    assert labels.category.ne('').all()
    labels['category_key']=labels.google_taxonomy_id.map(lambda x:'google:'+x if x else 'unidentifiable:')
    assert (labels.category.eq('Unidentifiable')==labels.google_taxonomy_id.eq('')).all()
    mapping=labels[['category','category_key','google_taxonomy_id']].drop_duplicates().sort_values('category_key')
    assert len(mapping)==22 and mapping.category.is_unique and mapping.category_key.is_unique
    labels=labels.set_index('product_id')
    args.output.mkdir(parents=True)
    (args.output/'inputs').mkdir()
    inventory=[]
    frames=[]
    for path in sorted(args.inputs.glob('corpus-*.parquet')):
        frame=pd.read_parquet(path)
        assert 'category' not in frame,'Original inputs unexpectedly have labels'
        joined=frame.join(labels[['category','category_key']],on='id',validate='one_to_one')
        assert joined.category.notna().all()
        assert frame.equals(joined[frame.columns]),'Join changed original fields/order'
        joined.to_parquet(args.output/'inputs'/path.name,index=False)
        vector=args.embeddings/path.with_suffix('.npy').name
        inventory.append({'name':path.name,'rows':len(frame),'original_sha256':digest(path),'joined_sha256':digest(args.output/'inputs'/path.name),'vector_sha256':digest(vector)})
        frames.append(joined[['id','brand','color','category','category_key']])
    frame=pd.concat(frames,ignore_index=True)
    assert len(frame)==len(labels) and frame.id.is_unique and set(frame.id)==set(labels.index)
    queries=pd.read_parquet(args.inputs/'queries.parquet')
    queries.to_parquet(args.output/'inputs/queries.parquet',index=False)
    selected=queries[queries.query_set=='dev_validate'].sort_values('query_id').sample(n=20,random_state=SEED)
    cases=[{'name':'category_'+key,'filters':{'category_key':[key]}} for key in sorted(frame.category_key.unique())]
    frequencies=frame.category_key.value_counts()
    frequent=sorted(frequencies.index,key=lambda x:(-frequencies[x],x))
    cases.extend([{'name':'multi_select','filters':{'category_key':frequent[:2]}},
                  {'name':'unknown_category','filters':{'category_key':['google:nonexistent']}},
                  {'name':'empty_selection','filters':{'category_key':[]}}])
    for key in [frequent[0],frequent[-1]]:
        subset=frame[frame.category_key==key]
        brand=subset.brand.dropna().value_counts().sort_index().sort_values(ascending=False,kind='stable').index[0]
        colors=subset[subset.brand==brand].color.dropna().value_counts().sort_index().sort_values(ascending=False,kind='stable')
        cases.append({'name':'category_brand_'+key,'filters':{'category_key':[key],'brand':[brand]}})
        if len(colors):
            cases.append({'name':'category_brand_color_'+key,'filters':{'category_key':[key],'brand':[brand],'color':[colors.index[0]]}})
    cases.append({'name':'empty_intersection','filters':{'category_key':frequent[:1],'brand':['__category_extension_absent_brand__']}})
    for case in cases:
        mask=pd.Series(True,index=frame.index)
        for key,values in case['filters'].items():
            mask &= frame[key].isin(values)
        case['eligible_count']=int(mask.sum())
        case['selectivity']=float(mask.mean())
    patches=[]
    for i,key in enumerate(sorted(frame.category_key.unique())):
        sample=frame[frame.category_key==key].sort_values('id').sample(n=3,random_state=SEED)
        for j,row in enumerate(sample.itertuples()):
            # Two move one step; the third moves 2/3 steps by source parity.
            # This gives all 22 global counts a +/-1 delta instead of the
            # misleading zero-delta result of a balanced cyclic reassignment.
            step=1 if j<2 else 2+i%2
            replacement=mapping.iloc[(mapping.category_key.tolist().index(key)+step)%len(mapping)]
            patches.append({'id':row.id,'original':{'category':row.category,'category_key':row.category_key},'synthetic':{'category':replacement.category,'category_key':replacement.category_key}})
    (args.output/'cases.json').write_text(json.dumps({'seed':SEED,'query_ids':selected.query_id.astype(str).tolist(),'cases':cases,'synthetic_updates':patches},indent=2),encoding='utf-8')
    assert digest(args.categories)==CATEGORY_SHA
    manifest={'category_sha256':CATEGORY_SHA,'taxonomy_mapping':mapping.to_dict('records'),'rows':len(frame),'shards':inventory,'queries_sha256':digest(args.output/'inputs/queries.parquet'),'query_vectors_sha256':digest(args.embeddings/'queries.npy'),'cases_sha256':digest(args.output/'cases.json'),'seed':SEED,'category_fields':['category','category_key'],'interpretation':'Frozen supplied assignments; synthetic reassignments only in disposable engine copies. category_key google:<integer> or unidentifiable:; missing field is distinct. Original vectors reused byte-for-byte.'}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({'rows':len(frame),'categories':len(mapping),'filter_cases':len(cases),'query_count':len(selected),'synthetic_updates':len(patches),'category_source_unchanged':True}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['categories','inputs','embeddings','output']:
        p.add_argument('--'+name,type=Path,required=True)
    prepare(p.parse_args())
