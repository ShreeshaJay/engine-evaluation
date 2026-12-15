"""Completion must retain rejected batches and reject success-only arithmetic."""
import copy
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from audit_completion import bulk_accounting_complete


class BulkAccountingTest(unittest.TestCase):
    def fixture(self):
        return [dict(engine='pinecone', operation=op, documents=10000, batch_size=256,
                     ack_seconds=10, documents_per_second_ack=974.4,
                     acknowledged_documents_lower_bound=9744,
                     documents_in_unacknowledged_batches=256, measured_retries=0,
                     failed_batches=[dict(offset=256, documents=256, provider_status=429)])
                for op in ('patch', 'upsert', 'delete')]

    def test_rejections_are_complete_evidence(self):
        self.assertTrue(bulk_accounting_complete(self.fixture()))

    def test_omission_and_success_only_arithmetic_fail(self):
        for field, value in [('failed_batches', []), ('documents_per_second_ack', 1000),
                             ('measured_retries', 1), ('documents_in_unacknowledged_batches', 0)]:
            rows = copy.deepcopy(self.fixture())
            rows[0][field] = value
            self.assertFalse(bulk_accounting_complete(rows), field)
        rows = self.fixture()
        rows[0]['failed_batches'] *= 2
        self.assertFalse(bulk_accounting_complete(rows))

    def test_three_unique_operations_required(self):
        rows = self.fixture()
        self.assertFalse(bulk_accounting_complete(rows + [rows[0]]))
        self.assertFalse(bulk_accounting_complete(rows[:2]))


if __name__ == '__main__':
    unittest.main()
