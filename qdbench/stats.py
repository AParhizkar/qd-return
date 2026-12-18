"""Statistics for the results table: bootstrap intervals and paired rank ranges.

Everything is seeded, so the table is reproducible from the same responses.
"""

from __future__ import annotations

import numpy as np

B_BOOT = 10_000
B_PERM = 10_000
ALPHA = 0.05


def bootstrap_ci(scores, n_boot: int = B_BOOT, seed: int = 0, level: float = 0.95):
    """Percentile interval for the mean of per-problem scores (problems resampled)."""
    x = np.asarray(scores, dtype=float)
    if x.size == 0:
        return None, None
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def balanced(scores_yes, scores_no):
    if len(scores_yes) == 0 or len(scores_no) == 0:
        return None
    return 0.5 * (float(np.mean(scores_yes)) + float(np.mean(scores_no)))


def balanced_ci(scores_yes, scores_no, n_boot: int = B_BOOT, seed: int = 0, level: float = 0.95):
    """Stratified bootstrap: YES and NO problems are resampled separately."""
    y, n = np.asarray(scores_yes, float), np.asarray(scores_no, float)
    if y.size == 0 or n.size == 0:
        return None, None
    rng = np.random.default_rng(seed)
    my = y[rng.integers(0, y.size, size=(n_boot, y.size))].mean(axis=1)
    mn = n[rng.integers(0, n.size, size=(n_boot, n.size))].mean(axis=1)
    lo, hi = np.quantile(0.5 * (my + mn), [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def paired_permutation_p(a, b, weights=None, n_perm: int = B_PERM, seed: int = 0) -> float:
    """Two-sided sign-flip permutation test on paired per-problem scores a_i - b_i.

    ``weights`` lets the statistic match the headline (balanced accuracy weights each
    problem by 1/(2 * size of its class)).
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    w = np.ones_like(d) if weights is None else np.asarray(weights, float)
    stat = abs(np.sum(w * d))
    if stat == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, d.size))
    null = np.abs((signs * (w * d)).sum(axis=1))
    return float((1 + np.sum(null >= stat - 1e-12)) / (n_perm + 1))


def rank_ranges(names, score_vectors, headline, weights=None, alpha: float = ALPHA):
    """MathArena-style rank ranges.

    A model's best rank is 1 + the number of models significantly better than it; its worst
    rank is the number of models minus the number significantly worse. Significance: paired
    permutation test at level ``alpha`` (no multiplicity correction; stated in GRADING.md).
    """
    m = len(names)
    better = {n: 0 for n in names}
    worse = {n: 0 for n in names}
    for i in range(m):
        for j in range(i + 1, m):
            p = paired_permutation_p(score_vectors[i], score_vectors[j], weights)
            if p < alpha:
                hi, lo = (names[i], names[j]) if headline[i] > headline[j] else (names[j], names[i])
                better[lo] += 1
                worse[hi] += 1
    out = {}
    for n in names:
        a, b = 1 + better[n], m - worse[n]
        out[n] = f"{a}" if a == b else f"{a}-{b}"
    return out
