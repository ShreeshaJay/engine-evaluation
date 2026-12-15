"""A bounded invocation must retain measured rows and resume without duplication."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import rerank_benchmark


class FakeIndex:
    def rerank(self,query,ids,documents):
        return [(doc,float(len(ids)-i)) for i,doc in enumerate(ids)]


class RerankResume(unittest.TestCase):
    def test_hosted_admission_wait_is_separate_from_api_latency(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            for folder in ['inputs','results','models/cross-encoder']: (root/folder).mkdir(parents=True)
            queries=pd.DataFrame([{'query_id':q,'query':'synthetic query','query_set':s} for q,s in [('warm','dev_validate'),('a','golden'),('b','short')]])
            queries.to_parquet(root/'inputs/queries.parquet')
            pd.DataFrame([{'id':'doc','text':'synthetic document'}]).to_parquet(root/'inputs/corpus-000.parquet')
            pd.DataFrame([{'query_id':q,'product_id':'doc','grade':3} for q in ['warm','a','b']]).to_parquet(root/'inputs/qrels.parquet')
            (root/'results/pinecone-selected.json').write_text(json.dumps({'selected_ef_search':100,'linear_weight_lexical':.5}))
            (root/'results/pinecone-branches.jsonl').write_text(''.join(json.dumps({'query_id':q,'lexical':[['doc',1.]],'vector':[['doc',1.]]})+'\n' for q in ['warm','a','b']))
            (root/'models/cross-encoder/manifest.json').write_text(json.dumps({'model':'synthetic-test-model'}))
            clock=[0.];starts=[]
            def advance(seconds): clock[0]+=seconds
            class TimedIndex:
                def rerank(self,query,ids,documents):
                    starts.append(clock[0]);advance(.2)
                    return [('doc',1.)]
            args=argparse.Namespace(root=root,engine='pinecone',endpoint='unused',location='native',max_seconds=None,stop_before_unix=None,checkpoint_blocks=False)
            with patch.object(rerank_benchmark,'create_index',return_value=TimedIndex()), patch.object(rerank_benchmark.time,'perf_counter',side_effect=lambda:clock[0]), patch.object(rerank_benchmark.time,'sleep',side_effect=advance), contextlib.redirect_stdout(io.StringIO()):
                rerank_benchmark.main(args)
            rows=[json.loads(line) for line in (root/'results/pinecone-rerank-native.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),12)
            self.assertTrue(all(b-a>=1.1-1e-8 for a,b in zip(starts,starts[1:])))
            self.assertTrue(all(abs(r['added_ms']-200)<1e-8 for r in rows))
            self.assertTrue(all(r['admission_wait_ms']>=900-1e-8 for r in rows))

    def test_pause_keeps_rows_and_resume_preserves_frozen_candidates(self):
        self.check_pause_resume(absolute=False)

    def test_absolute_vm_deadline_pauses_and_resumes_without_duplicate_rows(self):
        self.check_pause_resume(absolute=True)

    def check_pause_resume(self,absolute):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            for folder in ['inputs','results','models/cross-encoder']:
                (root/folder).mkdir(parents=True)
            queries=pd.DataFrame([{'query_id':qid,'query':'synthetic query','query_set':kind}
                                  for qid,kind in [('warm','dev_validate'),('a','golden'),('b','short')]])
            queries.to_parquet(root/'inputs/queries.parquet')
            pd.DataFrame([{'id':'doc','text':'synthetic document'}]).to_parquet(root/'inputs/corpus-000.parquet')
            pd.DataFrame([{'query_id':qid,'product_id':'doc','grade':3} for qid in ['warm','a','b']]).to_parquet(root/'inputs/qrels.parquet')
            (root/'results/weaviate-selected.json').write_text(json.dumps({'selected_ef_search':100,'linear_weight_lexical':.5}))
            branches=[{'query_id':qid,'lexical':[['doc',1.]],'vector':[['doc',1.]]} for qid in ['warm','a','b']]
            (root/'results/weaviate-branches.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in branches))
            (root/'models/cross-encoder/manifest.json').write_text(json.dumps({'model':'synthetic-test-model'}))
            args=argparse.Namespace(root=root,engine='weaviate',endpoint='unused',location='native',max_seconds=None if absolute else 1,stop_before_unix=1 if absolute else None,checkpoint_blocks=False)
            with patch.object(rerank_benchmark,'create_index',return_value=FakeIndex()), patch.object(rerank_benchmark.time,'monotonic',side_effect=[0,0,0,2]), patch.object(rerank_benchmark.time,'time',side_effect=[0,0,2]):
                with self.assertRaises(SystemExit) as paused:
                    rerank_benchmark.main(args)
            self.assertEqual(paused.exception.code,75)
            output=root/'results/weaviate-rerank-native.jsonl'
            first=json.loads(output.read_text())
            self.assertFalse((root/'results/weaviate-rerank-native.csv').exists())
            args.max_seconds=None
            args.stop_before_unix=None
            with patch.object(rerank_benchmark,'create_index',return_value=FakeIndex()):
                rerank_benchmark.main(args)
            rows=[json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(len(rows),12)
            self.assertEqual(rows[0],first)
            self.assertEqual(len({(r['query_id'],r['depth'],r['repeat']) for r in rows}),12)
            self.assertTrue(all(r['hits']==[['doc',1.]] for r in rows))
            events=[json.loads(line) for line in (root/'results/weaviate-rerank-native-invocations.jsonl').read_text().splitlines()]
            self.assertEqual([e['action'] for e in events],['start','paused_before_request','start','complete'])
            self.assertTrue(events[2]['resuming'])


if __name__=='__main__':
    unittest.main()
