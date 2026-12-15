"""Ranked result lists, readable and writable in TREC run format.

A TREC run file has one line per retrieved document::

    query_id Q0 doc_id rank score tag

A :class:`Run` keeps, for each query, the documents in rank order with their
scores. Within a query, order is by descending score with ties broken by document
ID, so a run written and read back is identical.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Mapping


@dataclass
class Run:
    results: dict[str, list[tuple[str, float]]] = field(default_factory=dict)
    name: str = "run"

    @classmethod
    def from_scores(
        cls, scores: Mapping[str, Iterable[tuple[str, float]]], name: str = "run"
    ) -> "Run":
        """Build a run from unsorted ``(doc_id, score)`` pairs per query."""
        results = {}
        for qid, pairs in scores.items():
            results[str(qid)] = sorted(
                ((str(d), float(s)) for d, s in pairs), key=lambda x: (-x[1], x[0])
            )
        return cls(results, name)

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self) -> Iterator[str]:
        return iter(self.results)

    def __getitem__(self, qid: str) -> list[tuple[str, float]]:
        return self.results[qid]

    def get(self, qid: str) -> list[tuple[str, float]]:
        return self.results.get(qid, [])

    def doc_ids(self, qid: str, k: int | None = None) -> list[str]:
        ranked = self.results.get(qid, [])
        return [d for d, _ in (ranked if k is None else ranked[:k])]

    def truncate(self, k: int) -> "Run":
        return Run({q: r[:k] for q, r in self.results.items()}, self.name)

    def restrict(self, query_ids: Iterable[str]) -> "Run":
        keep = set(query_ids)
        return Run({q: r for q, r in self.results.items() if q in keep}, self.name)

    def write_trec(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for qid in sorted(self.results, key=_natural_key):
                for rank, (doc, score) in enumerate(self.results[qid], start=1):
                    f.write(f"{qid} Q0 {doc} {rank} {score:.6f} {self.name}\n")

    @classmethod
    def read_trec(cls, path: str | Path) -> "Run":
        """Read a TREC run file. Documents are ordered by the file's rank column."""
        ranked: dict[str, list[tuple[int, str, float]]] = {}
        name = None
        with open(path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                parts = line.split()
                if not parts:
                    continue
                if len(parts) != 6:
                    raise ValueError(f"{path}:{lineno}: expected 6 fields, got {len(parts)}")
                qid, _, doc, rank, score, tag = parts
                name = name or tag
                ranked.setdefault(qid, []).append((int(rank), doc, float(score)))
        results = {
            q: [(d, s) for _, d, s in sorted(rows, key=lambda x: x[0])]
            for q, rows in ranked.items()
        }
        return cls(results, name or Path(path).stem)


def _natural_key(qid: str):
    return (0, int(qid), "") if qid.isdigit() else (1, 0, qid)
