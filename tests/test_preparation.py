import sys
import tempfile
import unittest
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from facet_fields import normalize_facet, practical_facet, synthetic_attributes
from with_credentials import load_environment


class PreparationTests(unittest.TestCase):
    def test_synthetic_is_stable_under_reordering_and_update(self):
        ids = [f"fixture-{i}" for i in range(1000)]
        first = {pid: synthetic_attributes(pid) for pid in ids}
        self.assertEqual(first, {pid: synthetic_attributes(pid) for pid in reversed(ids)})
        self.assertTrue(all(0 <= v["synthetic_value"] < 100000 for v in first.values()))
        self.assertTrue(all(type(v["synthetic_in_stock"]) is bool for v in first.values()))
        changed = sum(synthetic_attributes(pid, 1) != first[pid] for pid in ids)
        self.assertGreater(changed, 990)
        with self.assertRaises(ValueError):
            synthetic_attributes("fixture", -1)

    def test_normalization_and_bucket_collision(self):
        self.assertEqual(normalize_facet(" e\u0301 "), "\u00e9")
        self.assertIsNone(normalize_facet("  "))
        self.assertEqual(normalize_facet("RED"), "RED")
        self.assertNotEqual(practical_facet("other", {"other"}), practical_facet("tail", {"other"}))
        self.assertNotEqual(practical_facet("missing", {"missing"}), practical_facet(None, {"missing"}))

    def test_pandas_missing_values_do_not_become_facet_text(self):
        source = pd.Series([None, "", "  ", "RED"], dtype="str")
        raw = source.astype(object).where(source.notna(), None)
        normalized = raw.map(normalize_facet)
        self.assertEqual(int(normalized.isna().sum()), 3)
        self.assertEqual(normalized.dropna().tolist(), ["RED"])

    def test_local_credentials_and_environment_precedence(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "fixture.env"
            file.write_text("TURBOPUFFER_API_KEY=fake-a\nPINECONE_API_KEY=fake-b\n")
            env = load_environment(file, {"PINECONE_API_KEY": "fake-existing"})
            self.assertEqual(env["TURBOPUFFER_API_KEY"], "fake-a")
            self.assertEqual(env["PINECONE_API_KEY"], "fake-existing")
            file.write_text("UNEXPECTED=fake-value\n")
            with self.assertRaises(ValueError):
                load_environment(file, {})


if __name__ == "__main__":
    unittest.main()
