"""Do not price timed-out background work as a complete managed query."""
import json
from pathlib import Path
import sqlite3
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cost_scenarios import measured_unit_cost


class CostWindows(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        self.db.execute('CREATE TABLE requests (provider TEXT, operation TEXT, status INT, usage TEXT, started REAL)')
        for started in [1., 2., 4.]:
            self.db.execute('INSERT INTO requests VALUES (?,?,?,?,?)',
                            ('pinecone', 'search', 200, json.dumps({'read_units': 5}), started))
        self.point = dict(started_unix=0., ended_unix=3., scheduled=1,
                          scheduled_including_warmup=2, warmup_seconds=1,
                          measurement_seconds=1, offered_qps=1, warmup_scheduled=1,
                          status_counts={'ok': 1}, warmup_status_counts={'ok': 1})
        self.prices = {'read_per_million_ru': 16}

    def test_complete_window_prices_only_its_requests(self):
        cost, egress = measured_unit_cost(self.db, 'pinecone', [self.point], self.prices)
        self.assertAlmostEqual(cost, .00008)
        self.assertEqual(egress, 0)

    def test_measurement_timeout_withholds_pricing(self):
        self.point['status_counts'] = {'timeout': 1}
        with self.assertRaisesRegex(ValueError, 'pricing withheld'):
            measured_unit_cost(self.db, 'pinecone', [self.point], self.prices)

    def test_warmup_rejection_withholds_pricing(self):
        self.point['warmup_status_counts'] = {'queue_rejected': 1}
        with self.assertRaisesRegex(ValueError, 'pricing withheld'):
            measured_unit_cost(self.db, 'pinecone', [self.point], self.prices)

    def test_missing_warmup_accounting_is_not_free_usage(self):
        del self.point['warmup_status_counts']
        with self.assertRaisesRegex(ValueError, 'arrival accounting required'):
            measured_unit_cost(self.db, 'pinecone', [self.point], self.prices)


if __name__ == '__main__':
    unittest.main()
