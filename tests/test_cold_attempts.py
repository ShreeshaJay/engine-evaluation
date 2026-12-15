"""Cold sampling must not replace failed observations with successes."""
import sys
import argparse
import contextlib
import io
import json
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import requests

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cold_request import completed_events,main
from cold_prepare import vespa_backend_ready,milvus_collection_ready,milvus_load_status


class ColdAttempts(unittest.TestCase):
    def test_milvus_loading_or_error_is_not_collection_ready(self):
        ready={'code':0,'data':{'loadState':'LoadStateLoaded','loadProgress':100}}
        self.assertTrue(milvus_collection_ready(ready))
        for change in [{'loadState':'LoadStateLoading'},{'loadProgress':99}]:
            state=copy.deepcopy(ready)
            state['data'].update(change)
            self.assertFalse(milvus_collection_ready(state))
        self.assertFalse(milvus_collection_ready({**ready,'code':1}))
        self.assertFalse(milvus_collection_ready({'code':0}))

    def test_milvus_readiness_only_requests_partition_status(self):
        with patch('cold_prepare.requests.post') as post:
            post.return_value.json.return_value={'code':0,'data':{}}
            milvus_load_status('http://localhost:19530','eng_fixture')
            args,kwargs=post.call_args
            self.assertEqual(args,('http://localhost:19530/v2/vectordb/collections/get_load_state',))
            self.assertEqual(kwargs['json'],{'collectionName':'eng_fixture','partitionNames':['_default']})
            post.return_value.raise_for_status.assert_called_once()

    def test_query_container_health_does_not_override_loading_backend(self):
        component={'documentdb':{'product':{'status':{'state':'ONLINE','configState':'OK'},
                    'documents':{'active':10,'ready':10,'total':10}}},
                   'matchengine':{'status':{'state':'ONLINE'}}}
        health={'status':{'code':'up'}}
        self.assertTrue(vespa_backend_ready(component,health,10))
        for state in ['LOAD','REPLAY_TRANSACTION_LOG']:
            partial=copy.deepcopy(component)
            partial['documentdb']['product']['status']['state']=state
            self.assertFalse(vespa_backend_ready(partial,health,10))
        partial=copy.deepcopy(component)
        partial['documentdb']['product']['documents']['active']=0
        self.assertFalse(vespa_backend_ready(partial,health,10))
        partial=copy.deepcopy(component)
        partial['matchengine']['status']['state']='OFFLINE'
        self.assertFalse(vespa_backend_ready(partial,health,10))
        self.assertFalse(vespa_backend_ready(component,{'status':{'code':'down'}},10))

    def test_errors_and_timeouts_are_completed_attempts(self):
        rows=[{'event':0,'status':200},{'event':1,'status':500},
              {'event':2,'status':0,'transport_error':'ReadTimeout'}]
        self.assertEqual(completed_events(rows),[0,1,2])

    def test_failed_then_successful_retry_requires_review(self):
        with self.assertRaises(RuntimeError):
            completed_events([{'event':0,'status':0},{'event':0,'status':200}])

    def test_timeout_is_persisted_and_not_replayed(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'results').mkdir()
            (root/'results/weaviate-selected.json').write_text(json.dumps({'linear_weight_lexical':.25,'recall_target_met_validation':False}))
            queries=pd.DataFrame({'query_id':[str(i) for i in range(30)],'query_set':['dev_validate']*30})
            args=argparse.Namespace(root=root,engine='weaviate',list_completed=False,event=0,state='process_cold')
            with patch('cold_request.pd.read_parquet',return_value=queries),patch('cold_request.requests.post',side_effect=requests.ReadTimeout) as request,contextlib.redirect_stdout(io.StringIO()):
                main(args)
                row=json.loads((root/'results/weaviate-cold.jsonl').read_text())
                self.assertFalse(row['success'])
                self.assertEqual(row['status'],0)
                self.assertEqual(row['transport_error'],'ReadTimeout')
                with self.assertRaisesRegex(RuntimeError,'already attempted'):
                    main(args)
                self.assertEqual(request.call_count,1)


if __name__=='__main__':
    unittest.main()
