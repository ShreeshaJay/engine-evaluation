"""Per-query retrieval metrics on graded judgments.

Definitions, for a query with judgments ``J`` (product to integer grade), a gain
mapping ``gain`` (grade to float), a relevance threshold ``relevant_min``, and
the run's ranked list ``r`` truncated at ``k``:

- ``ndcg@k``: DCG@k / IDCG@k, with DCG@k = sum over ranks i = 1..k of
  gain(grade of r_i) / log2(i + 1). Unjudged documents have gain 0. IDCG@k is
  the DCG of the judged documents sorted by gain, so it uses only judged
  documents.
- ``recall@k``: relevant documents in the top k divided by all judged relevant
  documents for the query. On pooled judgments this measures recall against the
  pool, not against the catalog.
- ``precision@k``: relevant documents in the top k divided by k. A run that
  returns fewer than k results is not rewarded for it.
- ``mrr@k``: 1 / rank of the first relevant document within the top k, else 0.
- ``judged@k``: the share of the top k results that carry any judgment. Its
  complement is the share no source judged; a low value means the other metrics
  are scoring unjudged documents as irrelevant. When fewer than k results are
  returned, the share is over the results returned.

"Relevant" means a grade at or above ``relevant_min``. Queries without any
relevant judgment are excluded from evaluation, because recall and nDCG are
undefined for them; the summary reports how many were excluded.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

METRIC_NAMES = ("ndcg", "recall", "precision", "mrr", "judged")


def metric_keys(cutoffs: Sequence[int]) -> list[str]:
    return [f"{m}@{k}" for m in METRIC_NAMES for k in cutoffs]


def _dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def query_metrics(
    ranked: Sequence[str],
    judgments: Mapping[str, int],
    cutoffs: Sequence[int],
    gain: Mapping[int, float],
    relevant_min: int,
) -> dict[str, float]:
    """All metrics for one query. ``ranked`` is the run's document IDs in rank order."""
    n_rel = sum(1 for g in judgments.values() if g >= relevant_min)
    if n_rel == 0:
        raise ValueError("query has no relevant judgment; exclude it before scoring")
    ideal = sorted((gain[g] for g in judgments.values()), reverse=True)
    out: dict[str, float] = {}
    for k in cutoffs:
        top = list(ranked[:k])
        grades = [judgments.get(d) for d in top]
        rel_flags = [g is not None and g >= relevant_min for g in grades]
        idcg = _dcg(ideal[:k])
        out[f"ndcg@{k}"] = _dcg([gain[g] if g is not None else 0.0 for g in grades]) / idcg if idcg > 0 else 0.0
        out[f"recall@{k}"] = sum(rel_flags) / n_rel
        out[f"precision@{k}"] = sum(rel_flags) / k
        first = next((i for i, f in enumerate(rel_flags) if f), None)
        out[f"mrr@{k}"] = 1.0 / (first + 1) if first is not None else 0.0
        out[f"judged@{k}"] = sum(g is not None for g in grades) / len(top) if top else 0.0
    return out


def judged_by_source(
    ranked: Sequence[str], judgments: Mapping[str, tuple[int, str]], k: int
) -> dict[str, int]:
    """Count of the top ``k`` results judged by each source, plus ``unjudged``."""
    counts: dict[str, int] = {}
    for d in ranked[:k]:
        src = judgments[d][1] if d in judgments else "unjudged"
        counts[src] = counts.get(src, 0) + 1
    return counts
