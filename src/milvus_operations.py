"""Isolated Milvus model/schema/alias workflows with two synthetic documents."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path


def main(args):
    from pymilvus import MilvusClient,DataType,Function,FunctionType
    client=MilvusClient(uri=args.endpoint,timeout=120)
    report={'engine':'milvus','version':'3.0.6','sdk':'3.0.3','synthetic':True,'scale':'two documents, exact FLAT vectors; workflow evidence only','consistency':'Strong for isolated workflow checks; main benchmark remains Bounded','started_utc':datetime.now(timezone.utc).isoformat(),'checks':[],'cleanup':{}}
    output=args.root/'results/milvus-operations-fixture.json'
    owned=[]
    alias=False
    def save(): output.write_text(json.dumps(report,indent=2))
    def check(name,condition,**details):
        assert condition,name
        report['checks'].append({'capability':name,'passed':True,**details})
        save()
    def create(name):
        assert not client.has_collection(name),'Pre-existing fixture; refuse ownership'
        schema=client.create_schema(auto_id=False,enable_dynamic_field=False)
        schema.add_field('id',DataType.INT64,is_primary=True)
        schema.add_field('text',DataType.VARCHAR,max_length=512,enable_analyzer=True,enable_match=True,analyzer_params={'type':'standard'})
        schema.add_field('synthetic_value',DataType.INT64)
        schema.add_field('first',DataType.FLOAT_VECTOR,dim=3)
        owned.append(name)
        save()
        client.create_collection(collection_name=name,schema=schema,consistency_level='Strong')
        params=client.prepare_index_params()
        params.add_index(field_name='first',index_type='FLAT',metric_type='IP')
        client.create_index(collection_name=name,index_params=params)
        client.load_collection(collection_name=name)
    def search(name,vector,field='first',**extra):
        return client.search(collection_name=name,data=[vector],anns_field=field,limit=2,search_params={'metric_type':'IP','params':{}},consistency_level='Strong',**extra)[0]
    try:
        create('eng_ops_v1')
        client.insert(collection_name='eng_ops_v1',data=[{'id':1,'text':'running cotton shirt','synthetic_value':1,'first':[1.,0.,0.]},{'id':2,'text':'cotton shirt','synthetic_value':99,'first':[.9,.1,0.]}])
        client.add_collection_field(collection_name='eng_ops_v1',field_name='second',data_type=DataType.FLOAT_VECTOR,dim=4,nullable=True)
        client.add_collection_field(collection_name='eng_ops_v1',field_name='added_field',data_type=DataType.VARCHAR,max_length=64,nullable=True)
        client.upsert(collection_name='eng_ops_v1',data=[{'id':1,'second':[1.,0.,0.,0.],'added_field':'synthetic_added'},{'id':2,'second':[0.,1.,0.,0.],'added_field':'synthetic_added'}],partial_update=True)
        client.flush(collection_name='eng_ops_v1')
        params=client.prepare_index_params()
        params.add_index(field_name='second',index_type='FLAT',metric_type='IP')
        client.create_index(collection_name='eng_ops_v1',index_params=params)
        client.refresh_load(collection_name='eng_ops_v1')
        check('online_nullable_vector_field_and_backfill',search('eng_ops_v1',[1.,0.,0.,0.],'second')[0]['id']==1)
        check('original_vector_retained',search('eng_ops_v1',[1.,0.,0.])[0]['id']==1)
        check('scalar_field_addition',len(client.query(collection_name='eng_ops_v1',filter='added_field == "synthetic_added"',output_fields=['id'],consistency_level='Strong'))==2)
        ranker=Function(name='eng_synthetic_decay',input_field_names=['synthetic_value'],function_type=FunctionType.RERANK,params={'reranker':'decay','function':'linear','origin':99,'offset':0,'decay':.5,'scale':20})
        check('synthetic_numeric_decay_ranking',search('eng_ops_v1',[1.,0.,0.],ranker=ranker)[0]['id']==2,synthetic=True)
        # Pinned SDK 3.0.3 returns AnalyzeResult, whose default tokens are strings.
        # Comparing response objects compares identity, not analyzer behavior.
        standard=client.run_analyzer('running',{'type':'standard'}).tokens
        english=client.run_analyzer('running',{'type':'english'}).tokens
        check('configurable_stemming_analyzer',standard==['running'] and english==['run'],standard_tokens=standard,english_tokens=english,qualification='Analyzer endpoint fixture; changing an existing indexed field is a separate migration question.')
        create('eng_ops_v2')
        client.insert(collection_name='eng_ops_v2',data=[{'id':3,'text':'synthetic replacement','synthetic_value':1,'first':[1.,0.,0.]}])
        for name in client.list_collections():
            assert 'eng_ops_live' not in client.list_aliases(collection_name=name).get('aliases',[])
        alias=True
        client.create_alias(collection_name='eng_ops_v1',alias='eng_ops_live')
        client.alter_alias(collection_name='eng_ops_v2',alias='eng_ops_live')
        check('blue_green_collection_alias_switch',[r['id'] for r in search('eng_ops_live',[1.,0.,0.])]==[3],qualification='Post-switch read verified; no concurrent availability benchmark.')
    except Exception as exc:
        report['failure']={'type':type(exc).__name__,'detail':str(exc)[:800]}
        raise
    finally:
        try:
            if alias: client.drop_alias(alias='eng_ops_live')
            for name in reversed(owned):
                if client.has_collection(name): client.drop_collection(collection_name=name)
                assert not client.has_collection(name)
                report['cleanup'][name]='deleted_absence_verified'
        finally:
            save()
            client.close()
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--endpoint',default='http://127.0.0.1:19530')
    main(parser.parse_args())
