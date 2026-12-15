"""Cold restarts must not terminate subsequent memory observations."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from telemetry import sample_docker_containers


class TelemetryRestart(unittest.TestCase):
    def test_stopped_container_pid_zero_becomes_an_explicit_gap(self):
        with patch('telemetry.subprocess.run',return_value=SimpleNamespace(stdout='abc eng-opensearch\n')), \
             patch('telemetry.subprocess.check_output',return_value='0\n'):
            containers,warnings=sample_docker_containers()
        self.assertEqual(containers,[])
        self.assertEqual(warnings,[{'name':'eng-opensearch','reason':'container_changed_during_sample','error_type':'ProcessLookupError'}])

    def test_disappearing_cgroup_does_not_skip_next_container(self):
        expected={'name':'eng-second','process_pss_kib':123}
        with patch('telemetry.subprocess.run',return_value=SimpleNamespace(stdout='a eng-first\nb eng-second\n')), \
             patch('telemetry.docker_container_metrics',side_effect=[FileNotFoundError(),expected]):
            containers,warnings=sample_docker_containers()
        self.assertEqual(containers,[expected])
        self.assertEqual(warnings[0]['name'],'eng-first')


if __name__=='__main__': unittest.main()
