"""Freeze official ESCI corpus/query shards outside git. Never reads ESCI-S."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from facet_fields import normalize_facet, synthetic_attributes, TOP_VALUES

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from msearch.splits import normalize_query, sample_golden


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--short-queries", type=Path, default=REPO / "configs/short-query-ids.csv")
    p.add_argument("--include-categories", action="store_true", help="Optional flat join only. Leave off for the separate category extension.")
    a = p.parse_args()
    if a.output.resolve().is_relative_to(REPO):
        raise ValueError("Data outputs must stay outside the repository")
    a.output.mkdir(parents=True, exist_ok=True)
    source = a.data_root / "raw/esci/shopping_queries_dataset_products.parquet"
    frame = pq.read_table(source, columns=["product_id", "product_title", "product_brand", "product_color"], filters=[("product_locale", "=", "us")]).to_pandas()
    frame = frame.sort_values("product_id").reset_index(drop=True)
    assert len(frame) == 1215854 and not frame.product_id.duplicated().any()
    frame["id"] = frame.pop("product_id")
    title = frame.product_title.fillna("").str.strip()
    brand_text = frame.product_brand.fillna("").str.strip()
    frame["text"] = title + brand_text.map(lambda s: "\n" + s if s else "")
    vocab = {}
    for original, canonical in [("product_brand", "brand"), ("product_color", "color")]:
        raw = frame[original].astype(object).where(frame[original].notna(), None)
        frame[canonical] = raw.map(normalize_facet)
        frequencies = frame[canonical].dropna().value_counts()
        top = [v for v, _ in sorted(frequencies.items(), key=lambda pair: (-pair[1], pair[0]))[:TOP_VALUES]]
        vocab[canonical] = top
        keep = set(top)
        frame[canonical + "_practical"] = frame[canonical].map(lambda v: "missing:" if pd.isna(v) else "value:" + v if v in keep else "other:")
    synthetic = [synthetic_attributes(pid) for pid in frame.id]
    frame["synthetic_value"] = np.fromiter((x["synthetic_value"] for x in synthetic), dtype=np.int32)
    frame["synthetic_in_stock"] = np.fromiter((x["synthetic_in_stock"] for x in synthetic), dtype=bool)
    del synthetic
    category_file = a.data_root / "derived/esci-categories/categories.csv"
    category_status = {"status": "skipped_by_default"}
    if a.include_categories:
        categories = pd.read_csv(category_file, dtype=str, keep_default_na=False)
        if not {"product_id", "category"} <= set(categories.columns) or categories.product_id.duplicated().any() or categories.product_id.eq("").any():
            raise ValueError("Invalid optional category CSV")
        frame = frame.merge(categories[["product_id", "category"]].rename(columns={"product_id": "id"}), on="id", how="left", validate="one_to_one", sort=False)
        category_status = {"status": "joined_flat_labels_hierarchy_pending_format_inspection", "sha256": digest(category_file)}
    manifest = {"source": "official ESCI US", "source_sha256": digest(source), "products": len(frame), "sort": "product ID ascending", "text": "strip(title) + newline + strip(brand) if brand nonempty", "categories": category_status, "synthetic": {"fields": ["synthetic_value", "synthetic_in_stock"], "seed": 20261126, "revision": 0, "definition": "facet_fields.py"}, "shards": []}
    columns = ["id", "text", "brand", "color", "brand_practical", "color_practical", "synthetic_value", "synthetic_in_stock"] + (["category"] if "category" in frame else [])
    for start in range(0, len(frame), 50000):
        name = f"corpus-{start//50000:03d}.parquet"
        target = a.output / name
        pq.write_table(pa.Table.from_pandas(frame.iloc[start:start+50000][columns], preserve_index=False), target, compression="zstd")
        manifest["shards"].append({"name": name, "rows": min(50000, len(frame)-start), "sha256": digest(target), "bytes": target.stat().st_size})
    # Random corpus pilot avoids measuring only lexicographically early products.
    pilot = frame.sample(n=10000, random_state=20261126)[["id", "text"]].sort_values("id")
    pilot.to_parquet(a.output / "pilot.parquet", index=False, compression="zstd")
    (a.output / "facet-vocabulary.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    splits = pd.read_parquet(a.data_root / "derived/esci/splits.parquet")
    splits["query_id"] = splits.query_id.astype(str)
    dev = splits[splits.split.eq("dev")].sort_values("query_id").copy()
    dev["norm"] = dev["query"].map(normalize_query)
    dev = dev.drop_duplicates("norm")
    if "source" not in dev:
        source_tags = pd.read_csv(a.data_root / "raw/esci/shopping_queries_dataset_sources.csv", dtype=str)
        dev = dev.merge(source_tags, on="query_id", how="left")
    dev["source"] = dev.source.fillna("unknown")
    chosen = sample_golden(dev, size=1000, seed=20261126)
    dev = chosen.merge(dev[["query_id", "query"]], on="query_id", validate="one_to_one")
    tune_ids = set(np.random.default_rng(20261126).permutation(dev.query_id.to_numpy())[:700])
    dev["query_set"] = dev.query_id.map(lambda q: "dev_tune" if q in tune_ids else "dev_validate")
    golden = pd.read_csv(REPO / "configs/golden-set.csv", dtype=str)
    golden = golden.merge(splits[["query_id", "query"]], on="query_id", validate="one_to_one")
    golden["query_set"] = "golden"
    short = pd.read_csv(a.short_queries, dtype=str, usecols=["query_id"])
    short = short.merge(splits[["query_id", "query"]], on="query_id", how="left", validate="one_to_one")
    if len(short) != 300 or short["query"].isna().any():
        raise ValueError("Expected 300 short query IDs in the official splits")
    short["query_set"] = "short"
    queries = pd.concat([dev, golden, short], ignore_index=True)[["query_id", "query", "query_set"]]
    assert len(queries) == 2300 and not queries.query_id.duplicated().any()
    queries.to_parquet(a.output / "queries.parquet", index=False)
    ids_file = a.output / "dev-query-ids.csv"
    assignments = dev[["query_id", "query_set"]].reset_index(drop=True)
    expected = pd.read_csv(REPO / "configs/dev-query-ids.csv", dtype=str)
    if not assignments.equals(expected):
        raise ValueError("Generated development assignments differ from the frozen query list")
    assignments.to_csv(ids_file, index=False, lineterminator="\n")
    manifest["queries"] = {"sha256": digest(a.output / "queries.parquet"), "counts": queries.query_set.value_counts().to_dict()}
    manifest["pilot_sha256"] = digest(a.output / "pilot.parquet")
    manifest["input_bytes"] = sum(s["bytes"] for s in manifest["shards"])
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"products": len(frame), "shards": len(manifest["shards"]), "bytes": manifest["input_bytes"], "queries": manifest["queries"]["counts"], "categories": category_status}))


if __name__ == "__main__":
    main()
