"""Query-level splits for ESCI US and the frozen golden set.

Rules:

- ESCI's own test split is kept as published. The golden set is drawn from it.
- A development split is carved from ESCI train by normalized query. The
  normalization (:func:`normalize_query`) lowercases, replaces punctuation with
  spaces, and collapses whitespace. All train queries that share a normalized
  form go to the same split.
- Train queries whose normalized form also occurs in ESCI test are marked
  ``excluded`` and used for neither training nor development, so no normalized
  query appears in two splits.
- Plurals, word order, and spelling variants are not normalized.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, paths

NORMALIZATION_RULE = "casefold; Unicode punctuation to space; collapse whitespace; strip"
SPLITS_FILE = "splits.parquet"


def normalize_query(text: str) -> str:
    out = []
    for ch in text.casefold():
        out.append(" " if unicodedata.category(ch).startswith("P") else ch)
    return " ".join("".join(out).split())


def length_bucket(text: str, buckets: list[tuple[int, int]] | None = None) -> str:
    buckets = buckets or config.LENGTH_BUCKETS
    n = len(text.split())
    for low, high in buckets:
        if low <= n <= high:
            return f"{low}-{high}" if high < 10_000 else f"{low}+"
    raise ValueError(f"query length {n} falls outside the configured buckets")


def assign_splits(
    queries: pd.DataFrame, seed: int = config.SPLIT_SEED, dev_fraction: float = config.DEV_FRACTION
) -> pd.DataFrame:
    """Add ``norm`` and ``split`` columns to a frame with query_id, query, esci_split.

    ``split`` is one of train, dev, test, or excluded.
    """
    q = queries.copy()
    q["norm"] = q["query"].map(normalize_query)
    test_norms = set(q.loc[q["esci_split"] == "test", "norm"])
    q["split"] = np.where(q["esci_split"] == "test", "test", "train")
    train = q["split"] == "train"
    q.loc[train & q["norm"].isin(test_norms), "split"] = "excluded"

    groups = np.array(sorted(q.loc[q["split"] == "train", "norm"].unique()))
    rng = np.random.default_rng(seed)
    n_dev = int(round(dev_fraction * len(groups)))
    dev_groups = set(rng.permutation(groups)[:n_dev])
    q.loc[(q["split"] == "train") & q["norm"].isin(dev_groups), "split"] = "dev"
    return q


def check_disjoint(q: pd.DataFrame) -> None:
    """Raise if any normalized query occurs in more than one of train, dev, test."""
    used = q[q["split"].isin(["train", "dev", "test"])]
    per_norm = used.groupby("norm")["split"].nunique()
    shared = per_norm[per_norm > 1]
    if len(shared):
        raise AssertionError(f"{len(shared)} normalized queries appear in more than one split")


def build_splits(root: Path | None = None, seed: int = config.SPLIT_SEED, dev_fraction: float = config.DEV_FRACTION) -> pd.DataFrame:
    from .loaders import esci

    q = assign_splits(esci.queries(root), seed, dev_fraction)
    check_disjoint(q)
    out = paths.derived_dir("esci", root)
    q.to_parquet(out / SPLITS_FILE, index=False)
    summary = {
        "seed": seed,
        "dev_fraction": dev_fraction,
        "normalization": NORMALIZATION_RULE,
        "queries_by_split": {k: int(v) for k, v in q["split"].value_counts().sort_index().items()},
        "train_queries_sharing_norm_within_train": int(
            q[q["split"].isin(["train", "dev"])].duplicated("norm", keep=False).sum()
        ),
    }
    (out / "splits.json").write_text(json.dumps(summary, indent=2))
    return q


def load_splits(root: Path | None = None) -> pd.DataFrame:
    path = paths.derived_dir("esci", root) / SPLITS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; call msearch.splits.build_splits(root)")
    return pd.read_parquet(path)


# ---------------------------------------------------------------------------
# Golden set
# ---------------------------------------------------------------------------


def eligible_golden(q: pd.DataFrame, qrels: dict[str, dict[str, int]], relevant_min: int) -> pd.DataFrame:
    """Test queries with at least one judgment at or above ``relevant_min``."""
    test = q[q["split"] == "test"]
    ok = test["query_id"].map(lambda i: any(g >= relevant_min for g in qrels.get(i, {}).values()))
    return test[ok]


def sample_golden(
    candidates: pd.DataFrame,
    size: int = config.GOLDEN_SIZE,
    seed: int = config.GOLDEN_SEED,
    buckets: list[tuple[int, int]] | None = None,
) -> pd.DataFrame:
    """Stratified sample by (source, length bucket) with proportional allocation.

    Allocation uses the largest-remainder method, so stratum sizes sum exactly to
    ``size``. Returns query_id, source, length_bucket sorted by query_id.
    """
    c = candidates[["query_id", "query", "source"]].copy()
    c["length_bucket"] = c["query"].map(lambda t: length_bucket(t, buckets))
    c = c.sort_values("query_id", key=lambda s: s.astype(int) if s.str.isdigit().all() else s)
    counts = c.groupby(["source", "length_bucket"]).size().sort_index()
    if size > counts.sum():
        raise ValueError(f"asked for {size} golden queries, only {counts.sum()} eligible")
    exact = counts / counts.sum() * size
    alloc = np.floor(exact).astype(int)
    remainder = (exact - alloc).sort_values(ascending=False, kind="stable")
    for key in remainder.index[: size - alloc.sum()]:
        alloc[key] += 1
    rng = np.random.default_rng(seed)
    picked = []
    for key, n in alloc.items():
        if n == 0:
            continue
        stratum = c[(c["source"] == key[0]) & (c["length_bucket"] == key[1])]
        idx = rng.choice(len(stratum), size=n, replace=False)
        picked.append(stratum.iloc[np.sort(idx)])
    g = pd.concat(picked)[["query_id", "source", "length_bucket"]]
    return g.sort_values("query_id", key=lambda s: s.astype(int) if s.str.isdigit().all() else s).reset_index(drop=True)


def write_golden(golden: pd.DataFrame, path: Path = paths.GOLDEN_SET_CSV) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    golden.to_csv(path, index=False, lineterminator="\n")


def load_golden(path: Path = paths.GOLDEN_SET_CSV) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str)


def golden_ids(path: Path = paths.GOLDEN_SET_CSV) -> list[str]:
    return load_golden(path)["query_id"].tolist()


def golden_fingerprint(path: Path = paths.GOLDEN_SET_CSV) -> str:
    """SHA-256 of the golden set's rows, independent of line endings."""
    rows = [",".join(r) for r in load_golden(path).itertuples(index=False)]
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()
