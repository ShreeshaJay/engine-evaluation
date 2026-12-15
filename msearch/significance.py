"""Paired comparison of two runs over the same queries.

For each metric, with per-query differences d_i = b_i - a_i over n queries:

- ``mean_diff``: the mean of d.
- A two-sided paired randomization (sign-flip) test of "no difference": under
  the null hypothesis each d_i is equally likely to have either sign, so the
  test flips signs at random ``rounds`` times and counts how often the absolute
  mean is at least the observed one. The p-value is (count + 1) / (rounds + 1),
  which is never zero.
- A percentile bootstrap confidence interval for the mean difference, resampling
  queries with replacement ``rounds`` times.
- An optional correction across all metrics compared at once: ``holm``
  (Holm-Bonferroni step-down) or ``bonferroni``.

Both procedures are seeded, so a rerun reproduces the same p-values and
intervals exactly.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from . import config

CORRECTIONS = (None, "holm", "bonferroni")
_CHUNK = 1000


def randomization_test(
    diffs: np.ndarray, rounds: int = config.RANDOMIZATION_ROUNDS, seed: int = config.EVAL_SEED
) -> float:
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    if n == 0:
        raise ValueError("no paired observations")
    observed = abs(d.mean())
    # Small tolerance so floating-point noise in a tie does not count as smaller.
    threshold = observed - 1e-12
    rng = np.random.default_rng(seed)
    hits = 0
    done = 0
    while done < rounds:
        m = min(_CHUNK, rounds - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(m, n))
        hits += int((np.abs(signs @ d) / n >= threshold).sum())
        done += m
    return (hits + 1) / (rounds + 1)


def bootstrap_ci(
    diffs: np.ndarray,
    rounds: int = config.BOOTSTRAP_ROUNDS,
    seed: int = config.EVAL_SEED,
    confidence: float = 0.95,
) -> tuple[float, float]:
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    if n == 0:
        raise ValueError("no paired observations")
    rng = np.random.default_rng(seed)
    means = np.empty(rounds)
    done = 0
    while done < rounds:
        m = min(_CHUNK, rounds - done)
        means[done : done + m] = d[rng.integers(0, n, size=(m, n))].mean(axis=1)
        done += m
    alpha = (1 - confidence) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return float(low), float(high)


def adjust(pvalues: Sequence[float], method: str | None) -> list[float]:
    p = np.asarray(pvalues, dtype=np.float64)
    if method is None:
        return p.tolist()
    m = len(p)
    if method == "bonferroni":
        return np.minimum(p * m, 1.0).tolist()
    if method == "holm":
        order = np.argsort(p, kind="stable")
        adj = np.empty(m)
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, (m - rank) * p[i])
            adj[i] = min(running, 1.0)
        return adj.tolist()
    raise ValueError(f"correction must be one of {CORRECTIONS}, got {method!r}")


def compare(
    per_query_a: Mapping[str, Mapping[str, float]],
    per_query_b: Mapping[str, Mapping[str, float]],
    metrics: Sequence[str],
    rounds: int = config.RANDOMIZATION_ROUNDS,
    bootstrap_rounds: int = config.BOOTSTRAP_ROUNDS,
    seed: int = config.EVAL_SEED,
    confidence: float = 0.95,
    correction: str | None = None,
) -> dict:
    """Compare run B against run A on the queries both were evaluated on.

    ``per_query_x`` maps query ID to ``{metric: value}``. Differences are B - A.
    """
    if set(per_query_a) != set(per_query_b):
        raise ValueError(
            "the two evaluations cover different queries; evaluate both runs on the same "
            "query set and label sources before comparing"
        )
    qids = sorted(per_query_a)
    rows = {}
    for name in metrics:
        a = np.array([per_query_a[q][name] for q in qids])
        b = np.array([per_query_b[q][name] for q in qids])
        d = b - a
        low, high = bootstrap_ci(d, bootstrap_rounds, seed, confidence)
        rows[name] = {
            "mean_a": float(a.mean()),
            "mean_b": float(b.mean()),
            "mean_diff": float(d.mean()),
            "ci_low": low,
            "ci_high": high,
            "p_value": randomization_test(d, rounds, seed),
            "queries_b_better": int((d > 0).sum()),
            "queries_b_worse": int((d < 0).sum()),
            "queries_tied": int((d == 0).sum()),
        }
    adjusted = adjust([rows[m]["p_value"] for m in metrics], correction)
    for name, p in zip(metrics, adjusted):
        rows[name]["p_adjusted"] = p
    return {
        "queries": len(qids),
        "difference": "b - a",
        "randomization_rounds": rounds,
        "bootstrap_rounds": bootstrap_rounds,
        "confidence": confidence,
        "seed": seed,
        "correction": correction,
        "metrics": rows,
    }
