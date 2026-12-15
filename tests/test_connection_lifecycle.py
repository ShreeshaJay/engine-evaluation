"""SDK connections must stay reusable yet not survive their serving thread."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from serve import Pipeline
from weaviate_adapter import WeaviateIndex
from managed import ManagedIndex


class ConnectionLifecycle(unittest.TestCase):
    def test_thread_connections_are_reused_then_closed_independently(self):
        pipeline=Pipeline.__new__(Pipeline)
        pipeline.local=threading.local()
        pipeline.engine,pipeline.endpoint,pipeline.ef_search='weaviate','unused',100
        barrier=threading.Barrier(2)
        def worker():
            first=pipeline.index()
            barrier.wait(timeout=5)
            self.assertIs(first,pipeline.index())
            first.close.assert_not_called()
            pipeline.close_connection_index()
            pipeline.close_connection_index()
            first.close.assert_called_once_with()
            self.assertFalse(hasattr(pipeline.local,'index'))
            return first
        with patch('serve.create_index',side_effect=lambda *args:Mock()):
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(worker) for _ in range(2)]
                results=[future.result(timeout=10) for future in futures]
        self.assertIsNot(results[0],results[1])

    def test_rest_transport_closes_even_if_sdk_shutdown_fails(self):
        index=WeaviateIndex.__new__(WeaviateIndex)
        index.client,index.session=Mock(),Mock()
        index.client.close.side_effect=RuntimeError('synthetic shutdown failure')
        with self.assertRaises(RuntimeError):
            index.close()
        index.session.close.assert_called_once_with()

    def test_managed_connection_closes_its_durable_meter_handle(self):
        index=ManagedIndex.__new__(ManagedIndex)
        index.session,index.meter=Mock(),Mock()
        index.session.close.side_effect=RuntimeError('synthetic transport shutdown failure')
        with self.assertRaises(RuntimeError):
            index.close()
        index.meter.db.close.assert_called_once_with()


if __name__=='__main__':
    unittest.main()
