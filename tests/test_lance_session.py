"""Concurrent embedded connections share caches without sharing handle ownership."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import types
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
import lance_adapter as lance


class SharedLanceSession(unittest.TestCase):
    def test_concurrent_connections_share_one_cache_and_close_independently(self):
        barrier=threading.Barrier(16)
        def connection(*args,**kwargs):
            db=Mock()
            db.table_names.return_value=['eng_esci']
            db.open_table.return_value=object()  # Synchronous table has no close.
            return db
        sdk=types.SimpleNamespace(Session=Mock(),connect=Mock(side_effect=connection))
        def open_index():
            barrier.wait(timeout=5)
            return lance.LanceIndex('synthetic-unused-path')
        with patch.dict(sys.modules,{'lancedb':sdk}), patch.object(lance,'_cache_session',None):
            with ThreadPoolExecutor(max_workers=16) as pool:
                indexes=list(pool.map(lambda _:open_index(),range(16)))
            try:
                sdk.Session.assert_called_once_with(index_cache_size_bytes=6*1024**3,metadata_cache_size_bytes=1024**3)
                self.assertEqual(len({id(i.db) for i in indexes}),16)
                self.assertEqual(len({id(i.cache_session) for i in indexes}),1)
                for call in sdk.connect.call_args_list:
                    self.assertIs(call.kwargs['session'],indexes[0].cache_session)
                    self.assertEqual(call.kwargs['read_consistency_interval'].total_seconds(),0)
                indexes[0].close()
                indexes[0].db.close.assert_called_once_with()
                self.assertIsNone(indexes[0].table)
                for index in indexes[1:]:
                    index.db.close.assert_not_called()
                    self.assertIsNotNone(index.table)
                sdk.Session.return_value.close.assert_not_called()
            finally:
                for index in indexes[1:]:
                    index.close()

    def test_transport_closes_and_table_reference_drops_after_connection_failure(self):
        index=lance.LanceIndex.__new__(lance.LanceIndex)
        index.table,index.db,index.session=Mock(),Mock(),Mock()
        index.db.close.side_effect=RuntimeError('synthetic connection shutdown failure')
        with self.assertRaises(RuntimeError):
            index.close()
        index.db.close.assert_called_once_with()
        self.assertIsNone(index.table)
        index.session.close.assert_called_once_with()


if __name__=='__main__':
    unittest.main()
