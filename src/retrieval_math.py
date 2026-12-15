"""Shared scoring and exact references, independent of any engine adapter."""
import numpy as np


def ordered(hits):
    """Canonical order within the engine-returned candidate set, no new hits."""
    return sorted(hits,key=lambda item:(-item[1],str(item[0])))


def fuse(branches, method="rrf", weight=.5, depth=100, k=10):
    """Two branches, larger scores better. Missing hits contribute zero.

    Equal-valued nonempty linear branches map to zero, as declared in PLAN.md.
    Tie breaks use product ID ascending. Never tune parameters on test queries.
    """
    if len(branches) != 2 or not 0 <= weight <= 1:
        raise ValueError("expected two branches and a weight in [0,1]")
    scores = {}
    for i, branch in enumerate(branches):
        branch = branch[:depth]
        if len({x[0] for x in branch}) != len(branch):
            raise ValueError("duplicate hits in a branch")
        if not branch:
            continue
        values = np.asarray([s for _, s in branch], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite score")
        if method == "rrf":
            contribution = 1 / (60 + np.arange(1, len(branch)+1))
        elif method == "linear":
            branch_weight = weight if i == 0 else 1-weight
            if branch_weight == 0:
                continue
            lo, hi = values.min(), values.max()
            contribution = np.zeros(len(values)) if hi == lo else (values-lo)/(hi-lo)
            contribution *= branch_weight
        else:
            raise ValueError("unknown fusion")
        for (doc, _), score in zip(branch, contribution):
            scores[doc] = scores.get(doc, 0.) + float(score)
    return sorted(scores.items(), key=lambda p: (-p[1], p[0]))[:k]


def exact_topk(shards, queries, k=10, allowed=None):
    """Chunked float32 normalized dot product with stable boundary-tie handling.

    shards yields (IDs, vectors); allowed is an optional ID set. Does not load
    the entire catalog. Run on CPU GCP serving/reference machine, not laptop GPU.
    """
    queries = np.asarray(queries, dtype=np.float32)
    if queries.ndim != 2 or not np.isfinite(queries).all() or k < 1:
        raise ValueError("invalid queries or k")
    best = [[] for _ in queries]
    for ids, vectors in shards:
        ids = np.asarray(ids, dtype=str)
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.shape != (len(ids), queries.shape[1]) or not np.isfinite(vectors).all():
            raise ValueError("invalid vectors")
        if allowed is not None:
            keep = np.asarray([x in allowed for x in ids])
            ids, vectors = ids[keep], vectors[keep]
        if not len(ids):
            continue
        scores = queries @ vectors.T
        for row, values in enumerate(scores):
            # Include every score at the kth boundary before stable ID sorting.
            cutoff = np.partition(values, -min(k, len(values)))[-min(k, len(values))]
            candidates = np.flatnonzero(values >= cutoff)
            order = np.lexsort((ids[candidates], -values[candidates]))[:k]
            pairs = [(str(ids[j]), float(values[j])) for j in candidates[order]]
            best[row] = sorted(best[row]+pairs, key=lambda p: (-p[1], p[0]))[:k]
    return best


def recall_at_k(actual, expected, k=10):
    target = {d for d, _ in expected[:k]}
    # An empty eligible universe is excluded, never reported as perfect recall.
    return len({d for d, _ in actual[:k]} & target)/len(target) if target else None
