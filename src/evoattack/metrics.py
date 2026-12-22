"""Margins, confidence intervals, the paired test, and the per-attack summary."""

import math

import numpy as np


def margin(p: np.ndarray, labels) -> np.ndarray:
    """p(true class) minus the largest other probability. Negative means the model is fooled."""
    n = np.arange(len(p))
    labels = np.broadcast_to(labels, len(p))
    p_true = p[n, labels]
    others = p.copy()
    others[n, labels] = -1.0
    return p_true - others.max(1)


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(a, b) -> tuple[int, int, float]:
    """Exact two-sided McNemar test on paired success flags.

    Returns (only in a, only in b, p-value).
    """
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    return only_a, only_b, sign_test(only_a, only_b)


def sign_test(wins_a: int, wins_b: int) -> float:
    """Exact two-sided p-value that wins for either side are equally likely. Ties are left out."""
    n = wins_a + wins_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins_a, wins_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_l2(a, b) -> dict:
    """Whose change is smaller, image by image. a and b are L2 distances on the same images."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    a_smaller, b_smaller = int((a < b).sum()), int((b < a).sum())
    return {
        "n": len(a),
        "l2_a": _mean(a),
        "l2_b": _mean(b),
        "a_smaller": a_smaller,
        "b_smaller": b_smaller,
        "p_value": sign_test(a_smaller, b_smaller),
    }


def _mean(values) -> float:
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    return float(values.mean()) if len(values) else math.nan


def summarise(X, result, keep=None) -> dict:
    """One row of a results table. `keep` limits it to the images that count."""
    keep = np.ones(len(X), dtype=bool) if keep is None else np.asarray(keep, dtype=bool)
    ok = result.success & keep
    delta = result.adv - X
    l2 = np.linalg.norm(delta, axis=1)
    linf = np.abs(delta).max(1)
    n, k = int(keep.sum()), int(ok.sum())
    lo, hi = wilson_interval(k, n)
    return {
        "n": n,
        "successes": k,
        "asr": k / n if n else math.nan,
        "ci_low": lo,
        "ci_high": hi,
        "mean_l2": _mean(l2[ok]),
        "mean_linf": _mean(linf[ok]),
        "max_linf": float(linf[ok].max()) if k else math.nan,
        "mean_l2_first": _mean(result.first_success_l2[ok]),
        "mean_queries": _mean(result.queries[keep]),
        "mean_first_success_query": _mean(result.first_success_query[ok]),
        "median_first_success_query": float(np.median(result.first_success_query[ok]))
        if k
        else math.nan,
    }
