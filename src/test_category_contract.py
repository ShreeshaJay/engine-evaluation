"""Independent small fixtures for category eligibility, counts, and restoration."""
import unittest
import pandas as pd
from facet_reference import FacetReference


class CategoryContract(unittest.TestCase):
    def setUp(self):
        self.frame=pd.DataFrame([
            ['a','red shirt','A','Red','Apparel','google:166',1,True],
            ['b','blue shirt','A','Blue','Apparel','google:166',2,True],
            ['c','red bag','B','Red','Unidentifiable','unidentifiable:',3,False],
            ['d','red shoe','A','Red',None,None,4,True],
        ],columns=['id','text','brand','color','category','category_key','synthetic_value','synthetic_in_stock'])
        self.ref=FacetReference(self.frame)
        self.ref.build_lexical()

    def test_filters_and_unknown(self):
        self.assertEqual(self.ref.mask({'category_key':['google:166'],'color':['Red']}).tolist(),[True,False,False,False])
        self.assertEqual(self.ref.mask({'category_key':['google:166','unidentifiable:']}).tolist(),[True,True,True,False])
        self.assertEqual(self.ref.mask({'category_key':[]}).sum(),0)
        self.assertEqual(self.ref.mask({'category_key':['google:absent']}).sum(),0)

    def test_full_result_disjunctive_and_missing(self):
        facets=self.ref.facets('red',{'category_key':['google:166'],'color':['Red']},fields=['category_key','color'],limit=32,include_ranges=False)
        self.assertEqual(facets['category_key']['buckets'],[{'key':'google:166','doc_count':1},{'key':'unidentifiable:','doc_count':1}])
        self.assertEqual(facets['category_key']['missing_count'],1)
        self.assertEqual(facets['color']['buckets'],[{'key':'Red','doc_count':1}])

    def test_mutation_restoration(self):
        before=self.ref.facets(fields=['category_key','category'],limit=32,include_ranges=False)
        self.ref.apply_patches([{'id':'a','category':'Unidentifiable','category_key':'unidentifiable:'}])
        self.assertEqual(self.ref.mask({'category_key':['unidentifiable:']}).sum(),2)
        self.assertEqual(self.ref.mask({'category':['Apparel']}).sum(),1)
        self.ref.apply_patches([{'id':'a','category':'Apparel','category_key':'google:166'}])
        self.assertEqual(self.ref.facets(fields=['category_key','category'],limit=32,include_ranges=False),before)

    def test_update_oracles_are_frozen_without_changing_input(self):
        from category_experiment import update_oracles
        before=self.frame.copy(deep=True)
        expected=update_oracles(self.frame,[{
            'id':'a','original':{'category':'Apparel','category_key':'google:166'},
            'synthetic':{'category':'Unidentifiable','category_key':'unidentifiable:'}}])
        pd.testing.assert_frame_equal(self.frame,before)
        self.assertEqual(expected['reassign']['category_key'],{'buckets':[
            {'key':'unidentifiable:','doc_count':2},{'key':'google:166','doc_count':1}],
            'missing_count':1})
        self.assertEqual(expected['restore']['category_key'],{'buckets':[
            {'key':'google:166','doc_count':2},{'key':'unidentifiable:','doc_count':1}],
            'missing_count':1})


if __name__=='__main__':
    unittest.main()
