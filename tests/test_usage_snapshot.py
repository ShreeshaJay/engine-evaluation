import contextlib
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / 'src'))
sys.path.insert(0, str(BASE / 'adapters'))
from export_managed_usage import main
from managed_meter import Meter


class UsageSnapshotTests(unittest.TestCase):
    def test_summary_and_backup_exclude_a_later_live_reservation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'admission.json').write_text(json.dumps({
                'pinecone': {'usage_cap_usd': 1}, 'namespace_gb_upper_bound': 5,
                'maximum_record_bytes_upper_bound': 6000,
                'maximum_text_bytes_upper_bound': 2048}))
            meter = Meter(root, 'pinecone')
            meter.reserve('/documents/search', {})
            expected = meter.db.execute('SELECT charged FROM totals').fetchone()[0]
            meter.db.close()
            connect = sqlite3.connect

            class ConcurrentWriterConnection:
                def __init__(self, connection):
                    self.connection = connection

                def __getattr__(self, name):
                    return getattr(self.connection, name)

                def backup(self, destination):
                    self.connection.backup(destination)
                    # Deterministically emulate a new request after snapshot.
                    with contextlib.closing(connect(root / 'usage.sqlite')) as live:
                        with live:
                            live.execute("INSERT INTO requests(provider,operation,charged) VALUES('pinecone','search',?)", (expected,))
                            live.execute('UPDATE totals SET charged=charged+?', (expected,))

            def controlled_connect(path, *args, **kwargs):
                connection = connect(path, *args, **kwargs)
                return ConcurrentWriterConnection(connection) if Path(path) == root / 'usage.sqlite' else connection

            with patch('export_managed_usage.sqlite3.connect', side_effect=controlled_connect):
                with contextlib.redirect_stdout(io.StringIO()):
                    main(root, root / 'output')
            result = json.loads((root / 'output/managed-usage-summary.json').read_text())
            self.assertEqual(result['reserved_usd']['pinecone'], expected)
            self.assertEqual(sum(r['requests'] for r in result['request_groups']), 1)
            with contextlib.closing(connect(root / 'output/managed-usage-backup.sqlite')) as saved:
                self.assertEqual(saved.execute('SELECT count(*) FROM requests').fetchone()[0], 1)
            with contextlib.closing(connect(root / 'usage.sqlite')) as live:
                self.assertEqual(live.execute('SELECT count(*) FROM requests').fetchone()[0], 2)


if __name__ == '__main__':
    unittest.main()
