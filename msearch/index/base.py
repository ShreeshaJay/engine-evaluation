"""The vector index contract.

An index stores (ID, vector) pairs and answers top-k similarity queries. Every
backend, local or remote, honors the same rules:

- ``add(ids, vectors)`` appends; IDs are strings and must be unique across all
  calls. Vectors are float32 with shape (n, dim).
- ``search(queries, k)`` returns, for each query row, at most ``k`` (ID, score)
  pairs ordered by descending score. Higher is more similar for every metric:
  ``ip`` returns the inner product, and ``l2`` returns the negated squared
  Euclidean distance. Cosine similarity is ``ip`` on normalized vectors, which
  the encoder produces by default.
- ``save(directory)`` writes ``index.json`` (backend name, metric, dimension,
  parameters, count) plus whatever the backend needs; ``load(directory)``
  restores an index that returns identical results.
- ``config()`` returns the backend name and every parameter that affects
  results, so a run file can be traced to the exact index that produced it.

A vector-database adapter maps these calls onto the engine's client: ``add``
to an upsert with the string ID as payload, ``search`` to a top-k query with
the engine's score converted to "higher is better", and ``save``/``load`` to
writing and reading the collection name and connection settings (the data
itself stays in the engine). Its ``config()`` must include the engine version
and the index parameters (for HNSW, M, ef_construction, and ef_search), since
those change results.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

METRICS = ("ip", "l2")


@dataclass
class SearchResult:
    """Per query, a list of (ID, score) pairs, best first."""

    hits: list[list[tuple[str, float]]]

    def __len__(self) -> int:
        return len(self.hits)


class VectorIndex(ABC):
    backend: str = ""

    def __init__(self, dim: int, metric: str = "ip"):
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
        self.dim = int(dim)
        self.metric = metric
        self.ids: list[str] = []
        self._id_set: set[str] = set()

    def __len__(self) -> int:
        return len(self.ids)

    def _check_add(self, ids: Sequence[str], vectors: np.ndarray) -> np.ndarray:
        v = np.ascontiguousarray(vectors, dtype=np.float32)
        if v.ndim != 2 or v.shape[1] != self.dim:
            raise ValueError(f"expected vectors of shape (n, {self.dim}), got {v.shape}")
        if len(ids) != len(v):
            raise ValueError("ids and vectors differ in length")
        new = [str(i) for i in ids]
        if len(set(new)) != len(new) or self._id_set.intersection(new):
            raise ValueError("duplicate IDs")
        self.ids.extend(new)
        self._id_set.update(new)
        return v

    def _check_query(self, queries: np.ndarray) -> np.ndarray:
        q = np.ascontiguousarray(queries, dtype=np.float32)
        if q.ndim == 1:
            q = q[None, :]
        if q.shape[1] != self.dim:
            raise ValueError(f"expected queries of dimension {self.dim}, got {q.shape[1]}")
        return q

    @abstractmethod
    def add(self, ids: Sequence[str], vectors: np.ndarray) -> None: ...

    @abstractmethod
    def search(self, queries: np.ndarray, k: int) -> SearchResult: ...

    @abstractmethod
    def save(self, directory: str | Path) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, directory: str | Path) -> "VectorIndex": ...

    def params(self) -> dict:
        return {}

    def config(self) -> dict:
        return {"backend": self.backend, "metric": self.metric, "dim": self.dim, "count": len(self), **self.params()}
