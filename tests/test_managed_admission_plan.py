from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from managed_admission_plan import load_scenarios, offline_meter, workload_rates


class AdmissionPlanTests(unittest.TestCase):
    def test_screen_outcomes_cover_actual_request_schedule(self):
        rates = {k: 1. for k in ['lexical', 'vector', 'hybrid', 'filtered_hybrid', 'filtered_hybrid_facets', 'blend']}
        scenarios = load_scenarios(rates)
        self.assertEqual([s['scheduled_including_warmup'] for s in scenarios],
                         [45000, 81000, 153000, 270000, 432000, 324000])
        for scenario in scenarios:
            self.assertEqual(scenario['scheduled_including_warmup'], scenario['request_reservation_usd'])

    def test_facets_and_blend_use_durable_meter_bounds(self):
        config = dict(namespace_gb_upper_bound=5, maximum_record_bytes_upper_bound=6000,
                      maximum_text_bytes_upper_bound=2048)
        with offline_meter(config) as meter:
            path = meter.directory
            rates = workload_rates(meter)
            self.assertAlmostEqual(rates['vector'], .00000628)
            self.assertAlmostEqual(rates['filtered_hybrid_facets'], .0012738)
            self.assertAlmostEqual(rates['blend'], .00019987)
            expanded = workload_rates(meter, 1600)
            self.assertEqual(expanded['lexical'], rates['lexical'])
            self.assertGreater(expanded['vector'], rates['vector'])
            self.assertAlmostEqual(expanded['hybrid']-rates['hybrid'], expanded['vector']-rates['vector'])
        self.assertFalse(path.exists(), 'SQLite must close before temporary cleanup on Windows')


if __name__ == '__main__':
    unittest.main()
