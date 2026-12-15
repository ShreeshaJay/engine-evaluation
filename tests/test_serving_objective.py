import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from serving_objective import passes_serving_objective
from cost_scenarios import sustainable


def point(failures=12,p95=200.,repeat=0):
    return {'scheduled':1200,'status_counts':{'ok':1200-failures,'timeout':failures},
            'error_fraction':1-(1200-failures)/1200,
            'latency_ms_successes':{'p95':p95},'phase':'measured',
            'workload':'blend','concurrency':128,'offered_qps':10,'repeat':repeat,
            'recall_target_met_validation':True}


class ServingObjectiveTests(unittest.TestCase):
    def test_exact_one_percent_is_inclusive(self):
        sample=point()
        self.assertGreater(sample['error_fraction'],.01)
        self.assertTrue(passes_serving_objective(sample))
        self.assertFalse(passes_serving_objective(point(failures=13)))

    def test_latency_and_accounting_are_independent_requirements(self):
        for latency in [None,float('nan'),float('inf'),200.001,-1,True]:
            self.assertFalse(passes_serving_objective(point(p95=latency)))
        sample=point()
        sample['status_counts']['ok']-=1
        self.assertFalse(passes_serving_objective(sample))
        self.assertFalse(passes_serving_objective({'error_fraction':0,'latency_ms_successes':{'p95':1}}))

    def test_capacity_requires_three_inclusive_passing_repeats_and_recall(self):
        samples=[point(repeat=i) for i in range(3)]
        self.assertEqual(sustainable(samples),10)
        self.assertIsNone(sustainable(samples[:2]))
        samples[2]=point(failures=13,repeat=2)
        self.assertIsNone(sustainable(samples))
        samples[2]=point(repeat=2)
        samples[2]['recall_target_met_validation']=False
        self.assertIsNone(sustainable(samples))


if __name__=='__main__':
    unittest.main()
