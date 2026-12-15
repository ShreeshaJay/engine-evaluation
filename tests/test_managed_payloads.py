import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
from managed import document_batches,PineconeIndex,ManagedHTTPError


class PayloadTests(unittest.TestCase):
    def test_ingest_retry_budgets_possible_existing_record_and_search_does_not_retry(self):
        index=PineconeIndex('https://fixture.invalid',name='synthetic')
        index.initial_ingest=True
        attempts=[]
        def request(*args,initial_attempt):
            attempts.append(initial_attempt)
            if len(attempts)==1:
                raise ManagedHTTPError(503,2,'synthetic service response')
            return {'ok':True}
        index._request_once=request
        with patch('managed.time.sleep'):
            self.assertEqual(index.request('POST','/documents/upsert',{'documents':[{'_id':'synthetic'}]}),{'ok':True})
        self.assertEqual(attempts,[True,False])
        attempts.clear()
        with self.assertRaises(ManagedHTTPError):
            index.request('POST','/documents/search',{'top_k':10})
        self.assertEqual(attempts,[True])

    def test_unicode_payloads_fit_wire_limit_without_losing_records(self):
        documents=[{'_id':str(i),'text':'é'*20,'embedding':[.123456789]*10} for i in range(13)]
        batches=list(document_batches(documents,max_bytes=1000))
        self.assertGreater(len(batches),1)
        self.assertEqual([r for batch in batches for r in batch],documents)
        self.assertTrue(all(len(json.dumps({'documents':batch}).encode())<=1000 for batch in batches))

    def test_restoring_missing_field_removes_it_without_touching_vector(self):
        index=PineconeIndex('https://fixture.invalid',name='synthetic')
        captured=[]
        index.request=lambda *args: captured.append(args)
        index.patch([{'id':'a','color':None,'synthetic_value':12}])
        payload=captured[0][2]['documents'][0]
        self.assertEqual(payload,{'_id':'a','synthetic_value':12,'_remove_fields':['color']})


if __name__=='__main__': unittest.main()
