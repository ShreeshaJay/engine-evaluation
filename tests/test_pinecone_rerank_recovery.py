"""A successful continuation cannot erase its original prefix or failure count."""
import contextlib
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pinecone_rerank_recovery as recovery
import rerank_cost
import argparse
import pandas as pd


class RecoveryProof(unittest.TestCase):
    def test_cost_retains_rejected_request_reservation(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'configs').mkdir()
            (root/'export').mkdir()
            raw=root/'raw/results'
            raw.mkdir(parents=True)
            prices={'gcp':{'n2_standard_8_per_hour':.36,'pd_ssd_gib_hour':0,'external_ipv4_per_hour':0},'pinecone':{'bge_rerank_per_thousand_requests':2},'checked_date':'synthetic-test'}
            (root/'configs/prices.json').write_text(json.dumps(prices))
            rows=[{'query_id':str(i),'depth':50,'repeat':0,'set':'golden','added_ms':200,'admission_wait_ms':900,'provider_usage':[{'rerank_units':1}],'physical_location':'vendor-hosted model','model':'synthetic-test'} for i in range(7800)]
            (raw/'pinecone-rerank-native.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            (raw/'pinecone-rerank-rate-limit-recovery.json').write_text(json.dumps({'complete':True,'original_prefix_preserved_byte_exact':True,'failed_attempts':[{'query_id':'1','depth':50,'repeat':0,'reserved_usd':.002}]}))
            with contextlib.redirect_stdout(io.StringIO()):
                rerank_cost.main(argparse.Namespace(results=root/'export',raw=root/'raw'))
            row=pd.read_csv(root/'export/rerank-cost.csv').iloc[0]
            self.assertEqual(row.rejected_prior_attempts,1)
            self.assertAlmostEqual(row.per_thousand_usd,2+.11+.002/7800*1000)
            self.assertIn('failed-call duration was not captured',row.cost_basis)

    def test_closure_requires_exact_prefix_and_counts_failed_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            results=root/'results'
            archive=results/'archive/pinecone-rerank-rate-limit-20261206'
            archive.mkdir(parents=True)
            (root/'managed-meter').mkdir()
            db=sqlite3.connect(root/'managed-meter/usage.sqlite')
            db.execute('CREATE TABLE requests(id INTEGER,provider TEXT,operation TEXT,started REAL,status INTEGER,charged REAL)')
            db.executemany('INSERT INTO requests VALUES (?,?,?,?,?,?)',[(i,'pinecone','rerank',i*1.1,200,.002) for i in range(7870)])
            db.execute('INSERT INTO requests VALUES (?,?,?,?,?,?)',(528345,'pinecone','rerank',10000,429,.002))
            db.commit();db.close()
            rows=[{'query_id':str(i),'depth':50,'repeat':1} for i in range(7800)]
            lines=[json.dumps(r)+'\n' for r in rows]
            output=results/'pinecone-rerank-native.jsonl'
            output.write_text(''.join(lines))
            (archive/output.name).write_text(''.join(lines[:4697]))
            config=results/'pinecone-rerank-native-config.json'
            config.write_text('{"synthetic_test":true}')
            (archive/config.name).write_bytes(config.read_bytes())
            originals=[{'path':p.name,'bytes':p.stat().st_size,'sha256':recovery.digest(p)} for p in [archive/output.name,archive/config.name]]
            proof={'complete':False,'original_files':originals,'failed_attempts':[{'query_id':'4697','depth':50,'repeat':1}]}
            proof_path=results/'pinecone-rerank-rate-limit-recovery.json'
            proof_path.write_text(json.dumps(proof))
            original=output.read_bytes()
            output.write_bytes(b' '+original)
            with patch.dict(recovery.os.environ, ENGINE_EVAL_DEDICATED_HOST='fixture'), patch.object(recovery.socket,'gethostname',return_value='fixture'):
                with self.assertRaises(AssertionError): recovery.main('after',root)
                self.assertFalse(json.loads(proof_path.read_text())['complete'])
                output.write_bytes(original)
                with contextlib.redirect_stdout(io.StringIO()): recovery.main('after',root)
            closed=json.loads(proof_path.read_text())
            self.assertTrue(closed['original_prefix_preserved_byte_exact'])
            self.assertEqual(closed['measured_attempts'],7801)
            self.assertEqual(closed['successful_warmups'],70)
            self.assertEqual(closed['total_provider_attempts'],7871)


if __name__=='__main__': unittest.main()
