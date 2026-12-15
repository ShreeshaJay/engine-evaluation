import sys
from pathlib import Path
import unittest
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from facet_reference import FacetReference


class FacetTests(unittest.TestCase):
    def test_full_universe_self_filter_removal_and_missing(self):
        frame=pd.DataFrame({'id':['a','b','c','d'],'text':['red shirt','blue shirt','red shoe','shirt'],'brand':['A','A','B',None],'color':['red','blue','red',None],'synthetic_value':[0,10000,99999,25000],'synthetic_in_stock':[True]*4})
        ref=FacetReference(frame)
        ref.build_lexical()
        counts=ref.facets('SHIRT',{'brand':['A'],'color':['red']})
        self.assertEqual(counts['color']['buckets'],[{'key':'blue','doc_count':1},{'key':'red','doc_count':1}])
        self.assertEqual(counts['brand']['buckets'],[{'key':'A','doc_count':1}])
        self.assertEqual(ref.facets('shirt')['brand']['missing_count'],1)
        self.assertEqual(ref.mask({'synthetic_value':{'gte':10000,'lt':25000}}).tolist(),[False,True,False,False])
        ref.apply_patches([{'id':'b','color':'green','synthetic_value':7,'synthetic_in_stock':False}])
        self.assertEqual(ref.mask({'color':['green'],'synthetic_value':{'lt':10}}).tolist(),[False,True,False,False])
        self.assertEqual(ref.facets('shirt',{'brand':['A']})['color']['buckets'],[{'key':'green','doc_count':1},{'key':'red','doc_count':1}])


if __name__=='__main__':
    unittest.main()
