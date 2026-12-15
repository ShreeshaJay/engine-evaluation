"""Amazon ESCI (Shopping Queries Dataset), US locale, large version.

Source: https://github.com/amazon-science/esci-data, pinned in ``config``.
Licensed Apache-2.0 by its authors. Read from ``<data root>/raw/esci``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .. import config, paths

EXAMPLES = "shopping_queries_dataset_examples.parquet"
PRODUCTS = "shopping_queries_dataset_products.parquet"
SOURCES = "shopping_queries_dataset_sources.csv"


def _raw(name: str, root: Path | None) -> Path:
    path = paths.raw_dir("esci", root) / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; place the official ESCI files under raw/esci")
    return path


def examples(root: Path | None = None, locale: str = "us") -> pd.DataFrame:
    """Judged query-product pairs for the large version of one locale.

    Columns: query_id (str), query, product_id, esci_label, split (ESCI's own
    train or test).
    """
    table = pq.read_table(
        _raw(EXAMPLES, root),
        columns=["query_id", "query", "product_id", "esci_label", "split"],
        filters=[("product_locale", "=", locale), ("large_version", "=", 1)],
    )
    df = table.to_pandas()
    df["query_id"] = df["query_id"].astype(str)
    return df


def sources(root: Path | None = None) -> pd.DataFrame:
    """ESCI's query source tags: query_id (str), source."""
    df = pd.read_csv(_raw(SOURCES, root), dtype={"query_id": str, "source": str})
    return df


def queries(root: Path | None = None, locale: str = "us") -> pd.DataFrame:
    """One row per query: query_id, query, esci_split, source."""
    ex = examples(root, locale)
    q = ex[["query_id", "query", "split"]].drop_duplicates("query_id").rename(columns={"split": "esci_split"})
    q = q.merge(sources(root), on="query_id", how="left")
    q["source"] = q["source"].fillna("unknown")
    return q.reset_index(drop=True)


def iter_products(
    root: Path | None = None,
    locale: str = "us",
    columns: list[str] | None = None,
    batch_size: int = 50_000,
) -> Iterator[pa.Table]:
    """Stream products of one locale in batches, keeping ``columns``.

    The products file is a single large row group, so it is decoded batch by
    batch rather than loaded whole.
    """
    columns = columns or config.PRODUCT_FIELDS
    pf = pq.ParquetFile(_raw(PRODUCTS, root))
    read_cols = list(dict.fromkeys(columns + ["product_locale"]))
    for batch in pf.iter_batches(batch_size=batch_size, columns=read_cols):
        table = pa.Table.from_batches([batch])
        table = table.filter(pc.equal(table["product_locale"], locale))
        yield table.select(columns)
