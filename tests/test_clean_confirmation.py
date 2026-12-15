"""A retained original summary must never complete a fresh confirmation stage."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from audit_completion import main as audit


class CleanConfirmationTests(unittest.TestCase):
    def test_old_ingestion_summary_cannot_fill_missing_clean_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root/'raw'
            (raw/'results').mkdir(parents=True)
            summaries = root/'small'
            summaries.mkdir()
            record = json.dumps({'documents': 1215854, 'synthetic_test_fixture': True})
            (summaries/'weaviate-ingest.json').write_text(record)
            args = argparse.Namespace(raw=raw, results=summaries)
            def ingestion_complete():
                with patch('audit_completion.ENGINES', ['weaviate']):
                    audit(args)
                rows = pd.read_csv(summaries/'measurement-completeness.csv')
                return bool(rows.loc[rows.dimension == 'ingest', 'complete'].iloc[0])
            self.assertTrue(ingestion_complete())
            (raw/'results/weaviate-clean-preparation.json').write_text('{"complete": true}')
            self.assertFalse(ingestion_complete())
            (raw/'results/weaviate-ingest.json').write_text(record)
            self.assertTrue(ingestion_complete())


if __name__ == '__main__':
    unittest.main()
