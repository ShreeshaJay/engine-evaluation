"""Boundary ties must not turn native full-result counts into arbitrary top-20s."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
from weaviate_adapter import WeaviateIndex


class WeaviateFacetTests(unittest.TestCase):
    def test_complete_boundary_tie_and_raw_missing_without_all_groups(self):
        limits=[]
        filters_seen=[]
        # Forty tied values returned in reverse key order simulate the native
        # engine's unspecified tie order. All are needed for canonical top 20.
        values=[f'key-{i:02}' for i in reversed(range(40))]
        def aggregate(**kwargs):
            filters_seen.append(kwargs['filters'])
            group=kwargs.get('group_by')
            if group:
                limits.append((group.prop,group.limit))
                return SimpleNamespace(groups=[SimpleNamespace(grouped_by=SimpleNamespace(value=v),total_count=1) for v in values[:group.limit]])
            return SimpleNamespace(total_count=3)
        index=object.__new__(WeaviateIndex)
        index.collection=SimpleNamespace(aggregate=SimpleNamespace(over_all=aggregate))
        aggregate_module=SimpleNamespace(GroupByAggregate=SimpleNamespace)
        with patch.dict(sys.modules,{'weaviate.classes.aggregate':aggregate_module}),patch('weaviate_adapter.predicate',side_effect=lambda x:x):
            result=index.facets('shirt',{'brand':['selected'],'color':['red']})
        self.assertEqual(limits,[('brand',32),('brand',128),('color',32),('color',128)])
        for field in ['brand','color']:
            self.assertEqual([b['key'] for b in result[field]['buckets']],sorted(values)[:20])
            self.assertEqual(result[field]['missing_count'],3)
        self.assertIn({'color':['red'],'lexical_tokens':['shirt'],'brand_practical':['missing:']},filters_seen)
        self.assertIn({'brand':['selected'],'lexical_tokens':['shirt'],'color_practical':['missing:']},filters_seen)


if __name__=='__main__':
    unittest.main()
