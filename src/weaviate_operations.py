"""Isolated tiny Weaviate schema/model/alias workflows, never catalog timings."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time
from urllib.parse import urlparse
from uuid import UUID
import requests


def main(args):
    import weaviate
    from weaviate.classes.config import Configure,Property,DataType,Tokenization,StopwordsPreset
    from weaviate.classes.query import Filter
    parsed=urlparse(args.endpoint)
    client=weaviate.connect_to_custom(http_host=parsed.hostname,http_port=parsed.port or 8080,http_secure=False,grpc_host=parsed.hostname,grpc_port=50051,grpc_secure=False)
    report={'engine':'weaviate','version':'1.41.0','sdk':'4.25.0','synthetic':True,'scale':'two documents; workflow evidence only','started_utc':datetime.now(timezone.utc).isoformat(),'checks':[],'requests':[],'cleanup':{}}
    output=args.root/'results/weaviate-operations-fixture.json'
    owned=[]
    alias=False
    ids=[UUID(int=1),UUID(int=2)]
    def save(): output.write_text(json.dumps(report,indent=2))
    def call(method,path,body=None,statuses=(200,201,202,204)):
        started=time.perf_counter()
        response=requests.request(method,args.endpoint+path,json=body,timeout=60)
        report['requests'].append({'method':method,'path':path,'status':response.status_code,'seconds':time.perf_counter()-started})
        if response.status_code not in statuses: raise RuntimeError(f'Weaviate fixture HTTP {response.status_code}: '+response.text[:400])
        return response.status_code,response.json() if response.content else {}
    def check(name,condition,**details):
        assert condition,name
        report['checks'].append({'capability':name,'passed':True,**details})
        save()
    def create(name,tokenization=Tokenization.WORD):
        assert not client.collections.exists(name),'Pre-existing fixture collection; refuse ownership'
        owned.append(name)
        save()
        return client.collections.create(name,vector_config=Configure.Vectors.self_provided(name='first'),properties=[Property(name='text',data_type=DataType.TEXT,tokenization=tokenization),Property(name='title',data_type=DataType.TEXT),Property(name='synthetic_value',data_type=DataType.INT)],inverted_index_config=Configure.inverted_index(stopwords_preset=StopwordsPreset.NONE))
    try:
        collection=create('EngOpsV1')
        collection.data.insert(uuid=ids[0],properties={'text':'running cotton shirt','title':'shirt','synthetic_value':1},vector={'first':[1.,0.,0.]})
        collection.data.insert(uuid=ids[1],properties={'text':'cotton shirt','title':'cotton','synthetic_value':99},vector={'first':[0.,1.,0.]})
        collection.config.add_vector(vector_config=Configure.Vectors.self_provided(name='second'))
        for identity,vector in zip(ids,[[1.,0.,0.,0.],[0.,1.,0.,0.]]):
            collection.data.update(uuid=identity,vector={'second':vector})
        result=collection.query.near_vector([1.,0.,0.,0.],target_vector='second',limit=1)
        check('online_named_vector_addition_and_backfill',result.objects[0].uuid==ids[0],qualification='Backfill is explicit; existing named vectors retained.')
        check('original_vector_retained',collection.query.near_vector([1.,0.,0.],target_vector='first',limit=1).objects[0].uuid==ids[0])
        collection.config.add_property(Property(name='added_field',data_type=DataType.TEXT,tokenization=Tokenization.FIELD))
        collection.data.update(uuid=ids[0],properties={'added_field':'synthetic_added'})
        check('scalar_field_addition',collection.query.fetch_objects(filters=Filter.by_property('added_field').equal('synthetic_added')).objects[0].uuid==ids[0])
        weighted=collection.query.bm25(query='shirt',query_properties=['title^5','text'],limit=2)
        check('weighted_multi_field_bm25',weighted.objects[0].uuid==ids[0],bm25f_claim=False)
        hybrid=collection.query.hybrid(query='shirt',vector=[1.,0.,0.],target_vector='first',alpha=.5,limit=2)
        check('native_hybrid',len(hybrid.objects)==2)
        _,schema=call('GET','/v1/schema/EngOpsV1')
        for prop in schema['properties']:
            if prop['name']=='text': prop['tokenization']='field'
        status,body=call('PUT','/v1/schema/EngOpsV1',schema,statuses=(200,400,422))
        report['checks'].append({'capability':'tokenization_change_in_place','supported':status==200,'http_status':status,'diagnostic':body if status!=200 else 'accepted; verify persisted configuration'})
        if status==200:
            _,changed=call('GET','/v1/schema/EngOpsV1')
            check('tokenization_change_persisted',next(p for p in changed['properties'] if p['name']=='text')['tokenization']=='field')
        replacement=create('EngOpsV2',Tokenization.FIELD)
        replacement.data.insert(uuid=UUID(int=3),properties={'text':'synthetic replacement'},vector={'first':[1.,0.,0.]})
        call('GET','/v1/aliases/EngOpsLive',statuses=(404,))
        alias=True
        call('POST','/v1/aliases',{'alias':'EngOpsLive','class':'EngOpsV1'})
        call('PUT','/v1/aliases/EngOpsLive',{'class':'EngOpsV2'})
        alias_collection=client.collections.use('EngOpsLive')
        found=alias_collection.query.near_vector([1.,0.,0.],target_vector='first',limit=2)
        check('blue_green_collection_alias_switch',[x.uuid for x in found.objects]==[UUID(int=3)],qualification='Observed post-switch reads; no concurrent zero-downtime guarantee measured.')
    except Exception as exc:
        report['failure']={'type':type(exc).__name__,'detail':str(exc)[:800]}
        raise
    finally:
        try:
            if alias: call('DELETE','/v1/aliases/EngOpsLive',statuses=(200,204,404))
            for name in reversed(owned):
                client.collections.delete(name)
                assert not client.collections.exists(name)
                report['cleanup'][name]='deleted_absence_verified'
        finally:
            save()
            client.close()
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/data/engine-evaluation'))
    parser.add_argument('--endpoint',default='http://eng-weaviate-client.eng-eval.svc.cluster.local:8080')
    main(parser.parse_args())
