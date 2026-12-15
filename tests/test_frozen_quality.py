"""A clean confirmation must not optimize against already observed outcomes."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import quality


class SyntheticIndex:
    ef_search=100
    external_bm25=False

    def __init__(self):
        self.calls=[]

    def config(self):
        return {'engine_version':'synthetic-test','m':16,'dim':2,'ef_search':self.ef_search}

    def vector(self,query,k,filters=None):
        self.calls.append(self.ef_search)
        return [('synthetic-a',1.),('synthetic-b',0.)]

    def lexical(self,text,k):
        return [('synthetic-b',1.),('synthetic-a',0.)]


class FrozenQuality(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='eng-frozen-quality-')
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        for directory in ['inputs','embeddings','results','references-confirmation']:
            (self.root/directory).mkdir()
        queries=pd.DataFrame({'query_id':['t','v','g','s'],
                              'query':['synthetic tune','synthetic validate','synthetic golden','synthetic short'],
                              'query_set':['dev_tune','dev_validate','golden','short']})
        queries.to_parquet(self.root/'inputs/queries.parquet')
        np.save(self.root/'embeddings/queries.npy',np.ones((4,2),dtype=np.float32))
        pd.DataFrame({'query_id':['t','v','g','s'],'product_id':['synthetic-a']*4,
                      'grade':[3]*4}).to_parquet(self.root/'inputs/qrels.parquet')
        # Deliberately fail all exact-reference confirmations. Failure must not
        # trigger another effort sweep or change the previously selected weight.
        for n in range(10):
            ref={'case':{'name':str(n),'synthetic':True,'filter':{}},
                 'query_ids':['t','v'],'hits':{'t':[['synthetic-missing',1.]],'v':[['synthetic-missing',1.]]}}
            (self.root/'references-confirmation'/f'{n}.json').write_text(json.dumps(ref))
        self.index=SyntheticIndex()
        self.frozen=self.root/'previous-selection.json'
        self.previous={'engine':'synthetic-test','index':self.index.config(),
                       'recall_target_met_validation':True,
                       'selected_ef_search':12800,'linear_weight_lexical':.25}
        self.frozen.write_text(json.dumps(self.previous))
        self.args=SimpleNamespace(root=self.root,engine='synthetic-test',endpoint='unused',
                                  references='references-confirmation',tuning_target=.99,
                                  search_settings=None,rescore=False,frozen_selection=self.frozen)

    def run_quality(self):
        with patch.object(quality,'create_index',return_value=self.index),redirect_stdout(io.StringIO()):
            quality.main(self.args)

    def test_failed_confirmation_never_retunes_effort_or_fusion(self):
        with patch.object(quality,'fuse',wraps=quality.fuse) as fusion:
            self.run_quality()
        result=json.loads((self.root/'results/synthetic-test-selected.json').read_text())
        self.assertFalse(result['recall_target_met_validation'])
        self.assertEqual(set(self.index.calls),{12800})
        self.assertEqual(result['linear_weight_lexical'],.25)
        self.assertEqual(result['tuning'],[])
        self.assertTrue(result['frozen_selection_sha256'])
        linear=[c.args[2] for c in fusion.call_args_list if c.args[1]=='linear']
        self.assertEqual(linear,[.25]*4)
        self.assertEqual(len(pd.read_csv(self.root/'results/synthetic-test-quality-per-query.csv')),16)

    def test_explicit_tuning_grid_is_rejected_before_queries(self):
        self.args.search_settings=[100,200]
        with self.assertRaisesRegex(ValueError,'cannot rescore'):
            self.run_quality()
        self.assertEqual(self.index.calls,[])

    def test_passing_rebuild_does_not_hide_original_gate_failure(self):
        self.previous['recall_target_met_validation']=False
        self.frozen.write_text(json.dumps(self.previous))
        for path in (self.root/'references-confirmation').glob('*.json'):
            reference=json.loads(path.read_text())
            reference['hits']={q:[['synthetic-a',1.],['synthetic-b',0.]] for q in ['t','v']}
            path.write_text(json.dumps(reference))
        self.run_quality()
        result=json.loads((self.root/'results/synthetic-test-selected.json').read_text())
        self.assertTrue(result['current_run_recall_target_met_validation'])
        self.assertFalse(result['previous_run_recall_target_met_validation'])
        self.assertFalse(result['recall_target_met_validation'])

    def test_changed_index_configuration_is_rejected(self):
        self.previous['index']['m']=32
        self.frozen.write_text(json.dumps(self.previous))
        with self.assertRaisesRegex(ValueError,'same engine/index/model'):
            self.run_quality()
        self.assertEqual(self.index.calls,[])


if __name__=='__main__':
    unittest.main()
