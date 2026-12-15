"""Read-only preflight; writes aggregate metadata, never product or query text.

Run with the experiment venv and -B. Reads official ESCI only, plus the optional
author-supplied category CSV. Never opens an ESCI-S file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from msearch.splits import golden_fingerprint, normalize_query
from facet_fields import normalize_facet, synthetic_attributes, SYNTHETIC_SEED, TOP_VALUES


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--short-queries", type=Path, default=REPO / "configs/short-query-ids.csv")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    products_path = args.data_root / "raw/esci/shopping_queries_dataset_products.parquet"
    schema = pq.read_schema(products_path).names
    products = pd.read_parquet(products_path, columns=["product_id", "product_locale", "product_brand", "product_color"])
    us = products[products.product_locale.eq("us")].copy()
    us_ids = set(us.product_id)
    splits = pd.read_parquet(args.data_root / "derived/esci/splits.parquet")
    splits["query_id"] = splits.query_id.astype(str)
    golden_path = REPO / "configs/golden-set.csv"
    golden = pd.read_csv(golden_path, dtype=str)
    short = pd.read_csv(args.short_queries, dtype=str, usecols=["query_id"])
    short = short.merge(splits[["query_id", "query"]], on="query_id", how="left", validate="one_to_one")
    if len(short) != 300 or short["query"].isna().any():
        raise ValueError("Expected 300 short query IDs in the official splits")
    gq = splits[splits.query_id.isin(golden.query_id)]
    sq = splits[splits.query_id.isin(short.query_id)]
    gn = set(gq["query"].map(normalize_query))
    sn = set(sq["query"].map(normalize_query))
    devn = set(splits.loc[splits.split.eq("dev"), "query"].map(normalize_query))
    out = {
        "scope": "ESCI US locale (English evaluation corpus); no language inference",
        "product_rows_all_locales": len(products),
        "products_by_locale": {str(k): int(v) for k, v in products.product_locale.value_counts().items()},
        "us_product_rows": len(us), "us_unique_products": len(us_ids),
        "us_duplicate_ids": int(us.product_id.duplicated().sum()),
        "original_esci_has_category_column": any("categor" in c for c in schema),
        "golden_rows": len(golden), "golden_row_fingerprint": golden_fingerprint(golden_path),
        "short_rows": len(short), "short_sha256": sha256(args.short_queries),
        "short_duplicate_ids": int(short.query_id.duplicated().sum()),
        "golden_short_id_overlap": len(set(golden.query_id) & set(short.query_id)),
        "golden_short_normalized_overlap": len(gn & sn),
        "dev_test_normalized_overlap": len(devn & (gn | sn)),
        "golden_missing_from_splits": len(golden) - len(gq),
        "short_missing_from_splits": len(short) - len(sq),
        "golden_non_test": int((gq.split != "test").sum()),
        "short_non_test": int((sq.split != "test").sum()),
        "short_not_one_or_two_words": int((~short["query"].str.split().str.len().isin([1, 2])).sum()),
        "split_counts": {str(k): int(v) for k, v in splits.split.value_counts().items()},
        "vector_float32_bytes": len(us_ids) * 768 * 4,
        "data_policy": "official ESCI only; ESCI-S prohibited; no price, ratings or scraped categories",
    }
    out["facets"] = {}
    for field in ["product_brand", "product_color"]:
        raw = us[field].astype(object).where(us[field].notna(), None)
        normalized = raw.map(normalize_facet)
        counts = normalized.dropna().value_counts()
        ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        retained_count = sum(int(n) for _, n in ordered[:TOP_VALUES])
        out["facets"][field] = {
            "raw_nonempty_distinct": int(raw[raw.notna() & raw.ne("")].nunique()),
            "normalized_distinct": int(normalized.nunique()),
            "missing_products": int(normalized.isna().sum()),
            "top_values_limit": TOP_VALUES,
            "top_values_products": retained_count,
            "other_products": int(normalized.notna().sum()) - retained_count,
            "normalization": "NFC; trim whitespace; preserve case; blank -> null",
        }
    values = [synthetic_attributes(pid) for pid in us.product_id]
    numeric = pd.Series([v["synthetic_value"] for v in values])
    out["synthetic_fields"] = {
        "synthetic": True, "seed": SYNTHETIC_SEED, "revision": 0,
        "algorithm": "SHA-256 of engine-eval:v1:seed:field:revision:product_id; first 8 bytes unsigned big-endian",
        "synthetic_value_range": [0, 99999],
        "synthetic_value_observed_min": int(numeric.min()),
        "synthetic_value_observed_max": int(numeric.max()),
        "synthetic_in_stock_true": sum(v["synthetic_in_stock"] for v in values),
        "synthetic_range_counts": {f"[0,{upper})": int((numeric < upper).sum()) for upper in [100, 1000, 10000, 50000]},
        "meaning": "Synthetic benchmark attributes only; neither price, rating, popularity, nor observed inventory",
    }
    category_path = args.data_root / "derived/esci-categories/categories.csv"
    out["categories"] = {"status": "skipped_missing_optional_file"}
    if category_path.exists():
        category = pd.read_csv(category_path, dtype=str, keep_default_na=False)
        if not {"product_id", "category"}.issubset(category.columns):
            raise ValueError("optional category CSV requires product_id and category")
        if category.product_id.eq("").any() or category.product_id.duplicated().any():
            raise ValueError("category IDs must be nonempty and unique; resolve conflicts before joining")
        joined = us[["product_id"]].merge(category[["product_id", "category"]], on="product_id", how="left", validate="one_to_one")
        covered = joined.category.notna() & joined.category.fillna("").str.strip().ne("")
        out["categories"] = {
            "status": "joined_author_supplied_file", "sha256": sha256(category_path),
            "matched_products_with_category": int(covered.sum()),
            "products_missing_category": int((~covered).sum()),
            "note": "Preserve supplied labels; hierarchical path format must be inspected before hierarchical experiments; no classification",
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    assert len(golden) == 1000 and len(short) == 300
    assert out["golden_row_fingerprint"] == "6f6084f6d67a5abb93af130e8ab7331c56baaf1e2fc83a9f6153e85a0ace5e01"
    for key in ["us_duplicate_ids", "short_duplicate_ids", "golden_short_id_overlap",
                "golden_short_normalized_overlap",
                "dev_test_normalized_overlap", "golden_missing_from_splits",
                "short_missing_from_splits", "golden_non_test", "short_non_test",
                "short_not_one_or_two_words"]:
        assert out[key] == 0, (key, out[key])


if __name__ == "__main__":
    main()
