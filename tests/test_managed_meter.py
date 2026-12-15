import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
from managed_meter import Meter


class MeterTests(unittest.TestCase):
    def test_unknown_outcome_remains_reserved_and_cap_survives_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'admission.json').write_text(json.dumps({'pinecone':{'usage_cap_usd':.00015},'namespace_gb_upper_bound':5,'maximum_record_bytes_upper_bound':6000,'maximum_text_bytes_upper_bound':2048}))
            first=Meter(root,'pinecone')
            request=first.reserve('/documents/search',{})
            first.db.close() # simulate a lost response after reservation
            resumed=Meter(root,'pinecone')
            with self.assertRaisesRegex(RuntimeError,'cap reached'):
                resumed.reserve('/documents/search',{})
            self.assertEqual(resumed.db.execute('SELECT status FROM requests WHERE id=?',(request,)).fetchone(),(None,))
            resumed.db.close()

    def test_initial_write_and_existing_update_have_distinct_costs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'admission.json').write_text(json.dumps({'pinecone':{'usage_cap_usd':10},'namespace_gb_upper_bound':5,'maximum_record_bytes_upper_bound':6000,'maximum_text_bytes_upper_bound':2048}))
            meter=Meter(root,'pinecone')
            body={'documents':[{'_id':'synthetic','embedding':[0.]*768}]}
            a=meter.reserve('/documents/upsert',body,initial=True)
            b=meter.reserve('/documents/upsert',body,initial=False)
            costs=dict(meter.db.execute('SELECT id,charged FROM requests'))
            self.assertGreater(costs[b],costs[a])
            meter.finish(a,200,{'write_units':5})
            self.assertEqual(meter.db.execute('SELECT charged FROM requests WHERE id=?',(a,)).fetchone()[0],costs[a])
            meter.db.close()


if __name__=='__main__': unittest.main()
