import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from compare_results import paired,correct
from checkpoint import main as checkpoint
from cost_scenarios import sustainable,unit_cost


class AnalysisTests(unittest.TestCase):
    def test_capacity_requires_all_repeats_and_recall(self):
        points=[{'phase':'measured','workload':'blend','concurrency':128,'offered_qps':50,'repeat':i,'recall_target_met_validation':True,'scheduled':6000,'status_counts':{'ok':6000},'error_fraction':0,'latency_ms_successes':{'p95':190}} for i in range(3)]
        self.assertIsNone(sustainable(points[:2]))
        self.assertEqual(sustainable(points),50)
        points[1]['recall_target_met_validation']=False
        self.assertIsNone(sustainable(points))

    def test_turbopuffer_write_minimum_and_batch_discount(self):
        prices={'write_gb_upper':2,'query_pb_upper':1,'returned_gb':.1}
        tiny,_=unit_cost('turbopuffer',{'billable_logical_bytes_written':1000},prices,'write')
        large,_=unit_cost('turbopuffer',{'billable_logical_bytes_written':4_000_000},prices,'write')
        self.assertAlmostEqual(tiny,.00002)
        self.assertAlmostEqual(large,.004)

    def test_pairing_requires_query_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                paired(pd.Series([1.],index=['a']),pd.Series([1.],index=['b']),Path(directory))

    def test_identical_quality_has_no_difference(self):
        with tempfile.TemporaryDirectory() as directory:
            a=pd.Series([.1,.8,.5],index=['a','b','c'])
            result=paired(a,a,Path(directory))
            self.assertEqual(result['p_value'],1.)
            self.assertEqual((result['ci_95_low'],result['ci_95_high']),(0.,0.))

    def test_missing_comparisons_still_count_in_holm(self):
        rows=[{'family':'f','status':'measured','p_value':.03}]+[{'family':'f','status':'not_measured','p_value':1.}]*2
        result=correct(rows)
        self.assertAlmostEqual(result[0]['p_holm'],.09)
        self.assertFalse(result[0]['significant_05'])
        self.assertEqual(result[0]['planned_family_size'],3)

    def test_checkpoint_hash_matches_frozen_complete_records(self):
        class Response:
            ok=True
            status_code=200
            headers={'Location':'https://storage.googleapis.com/synthetic-upload'}
            def __init__(self,data=None,status=200):
                self.data=data or {}
                self.status_code=status
                self.ok=status==200
            def json(self): return self.data
            def raise_for_status(self): pass
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'results').mkdir()
            path=root/'results'/'events.jsonl'
            original=b'{"synthetic":true}\n'
            path.write_bytes(original+b'{"incomplete":')
            uploaded=[]
            def get(url,**kwargs):
                return Response({'access_token':'test-only-not-a-secret'}) if 'metadata.google' in url else Response(status=404)
            def post(url,**kwargs):
                # Simulate telemetry appending after the initial snapshot.
                path.write_bytes(original+b'{"incomplete":false}\n')
                import hashlib
                self.assertEqual(kwargs['json']['metadata']['sha256'],hashlib.sha256(original).hexdigest())
                return Response()
            def put(url,**kwargs):
                uploaded.append(kwargs['data'].read())
                self.assertEqual(kwargs['headers']['Content-Length'],str(len(original)))
                return Response()
            with patch('checkpoint.BUCKET','example-bucket'),patch('checkpoint.requests.get',get),patch('checkpoint.requests.post',post),patch('checkpoint.requests.put',put):
                checkpoint(root,'server',False)
            self.assertEqual(uploaded,[original])


if __name__=='__main__': unittest.main()
