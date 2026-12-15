"""A timed-out caller must not make ongoing backend searches look idle."""
from pathlib import Path
import sys
import threading
import time
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from serve import Pipeline


class PipelineQuiescence(unittest.TestCase):
    def pipeline(self):
        pipeline=Pipeline.__new__(Pipeline)
        pipeline.write_condition=threading.Condition()
        pipeline.active_writes=pipeline.active_searches=0
        pipeline.last_write_finished=pipeline.last_search_finished=0.
        return pipeline

    def test_drain_waits_for_backend_search_after_caller_abandons_it(self):
        pipeline=self.pipeline()
        entered,release,drained=threading.Event(),threading.Event(),threading.Event()
        def backend(payload):
            entered.set()
            if not release.wait(5): raise TimeoutError('test release missing')
            return {'hits':[]}
        pipeline._search=backend
        request=threading.Thread(target=lambda:pipeline.search({}))
        drainer=threading.Thread(target=lambda:(pipeline.drain(),drained.set()))
        request.start()
        try:
            self.assertTrue(entered.wait(2))
            drainer.start()
            self.assertFalse(drained.wait(.1))
            release.set()
            request.join(2)
            self.assertTrue(drained.wait(3))
        finally:
            release.set()
            request.join(5)
            if drainer.ident is not None: drainer.join(5)

    def test_failed_backend_releases_drain_tracking(self):
        pipeline=self.pipeline()
        def backend(payload): raise ValueError('synthetic failure')
        pipeline._search=backend
        with self.assertRaises(ValueError): pipeline.search({})
        result=pipeline.drain()
        self.assertTrue(result['quiescent'])
        self.assertEqual(result['active_searches'],0)


if __name__=='__main__': unittest.main()
