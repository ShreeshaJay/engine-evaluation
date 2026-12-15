from pathlib import Path
import sys
import unittest
import tempfile
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
from managed import TurbopufferIndex


class OverfetchTests(unittest.TestCase):
    def test_larger_provider_pool_does_not_change_fusion_candidate_depth(self):
        index=TurbopufferIndex(name='offline_fixture',dim=2,ef_search=400)
        calls=[]
        def response(method,path,body):
            calls.append(body)
            return {'rows':[{'id':'z','$dist':.2},{'id':'a','$dist':.2},{'id':'n','$dist':1.2}]}
        index.request=response
        hits=index.vector(np.array([1.,0.]),2,{'synthetic_value':{'lt':100}})
        self.assertEqual(calls[0]['top_k'],400)
        self.assertEqual([d for d,_ in hits],['a','z'])
        self.assertEqual(calls[0]['filters'],['And',[['synthetic_value','Lt',100]]])
        self.assertEqual(index.params()['ann_fetch_size'],400)
        self.assertEqual(index.search_control_name,'ann_fetch_size')

    def test_out_of_range_pool_is_rejected_before_request(self):
        index=TurbopufferIndex(name='offline_fixture',dim=2,ef_search=10001)
        index.request=lambda *a: self.fail('No network request allowed')
        with self.assertRaisesRegex(ValueError,'top_k bound'):
            index.vector(np.array([1.,0.]),100)

    def test_saved_configuration_preserves_requested_pool(self):
        index=TurbopufferIndex(name='offline_fixture',dim=2,ef_search=800)
        with tempfile.TemporaryDirectory() as directory:
            index.save(directory)
            loaded=TurbopufferIndex.load(directory)
            self.assertEqual(loaded.ef_search,800)


if __name__=='__main__': unittest.main()
