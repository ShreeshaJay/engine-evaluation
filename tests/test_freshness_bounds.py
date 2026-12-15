"""A successful first probe cannot establish absence at acknowledgment."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from freshness_bounds import write_bounds


class FreshnessBounds(unittest.TestCase):
    def test_synchronous_visibility_may_precede_acknowledgment(self):
        row=write_bounds(100,0,5)
        self.assertEqual((row['write_to_searchable_lower_ms'],row['write_to_searchable_upper_ms']),(0,105))
        self.assertTrue(row['first_poll_visible'])

    def test_negative_probe_supplies_a_valid_lower_bound(self):
        row=write_bounds(100,10,20)
        self.assertEqual((row['write_to_searchable_lower_ms'],row['write_to_searchable_upper_ms']),(110,120))
        self.assertFalse(row['first_poll_visible'])

    def test_censoring_retains_last_negative_bound(self):
        row=write_bounds(100,55,None)
        self.assertEqual(row['write_to_searchable_lower_ms'],155)
        self.assertIsNone(row['write_to_searchable_upper_ms'])
        self.assertFalse(row['first_poll_visible'])


if __name__=='__main__':
    unittest.main()
