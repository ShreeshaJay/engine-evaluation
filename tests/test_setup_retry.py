import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from setup_retry import setup_retry


class ManagedHTTPError(Exception):
    def __init__(self,status,retry_after=0):
        self.status=status
        self.retry_after=retry_after


class SetupRetryTests(unittest.TestCase):
    def test_explicit_throttle_then_success_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory, patch('setup_retry.time.sleep') as sleep:
            log=Path(directory)/'events.jsonl'
            call=Mock(side_effect=[ManagedHTTPError(429,3),ManagedHTTPError(503),{'ok':True}])
            self.assertEqual(setup_retry(call,log),{'ok':True})
            self.assertEqual([c.args[0] for c in sleep.call_args_list],[3,2])
            self.assertEqual([json.loads(x)['provider_status'] for x in log.read_text().splitlines()],[429,503])

    def test_transport_and_validation_failures_are_not_retried(self):
        with tempfile.TemporaryDirectory() as directory, patch('setup_retry.time.sleep') as sleep:
            for failure in [TimeoutError(),ManagedHTTPError(400),ManagedHTTPError(401)]:
                call=Mock(side_effect=failure)
                with self.assertRaises(type(failure)):
                    setup_retry(call,Path(directory)/'events.jsonl')
                self.assertEqual(call.call_count,1)
            sleep.assert_not_called()

    def test_persistent_throttle_has_finite_attempts(self):
        with tempfile.TemporaryDirectory() as directory, patch('setup_retry.time.sleep') as sleep:
            call=Mock(side_effect=ManagedHTTPError(429,100))
            with self.assertRaises(ManagedHTTPError):
                setup_retry(call,Path(directory)/'events.jsonl')
            self.assertEqual(call.call_count,6)
            self.assertEqual([c.args[0] for c in sleep.call_args_list],[30]*5)


if __name__=='__main__':
    unittest.main()
