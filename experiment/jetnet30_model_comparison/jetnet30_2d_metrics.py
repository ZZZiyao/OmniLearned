"""Shared descriptive metrics for JetNet30 two-dimensional comparisons."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def js_divergence(p, q):
    """Jensen-Shannon divergence in bits for normalized histograms."""
    midpoint = (p + q) / 2
    value = 0.0
    for distribution in (p, q):
        used = distribution > 0
        value += 0.5 * np.sum(distribution[used] * np.log2(distribution[used] / midpoint[used]))
    return float(value)


def dependence_histogram(values, bins=20, seed=0):
    """Rank-copula histogram with reproducible random ordering of exact ties.

    Average ranks can move a large point mass between adjacent bins when its
    midpoint crosses a bin edge. Independently ordering ties on the two axes
    avoids that discontinuity without changing untied observations.
    """
    values = values[np.isfinite(values).all(axis=1)]
    size = len(values)
    rng = np.random.default_rng(seed)
    ranks = []
    for axis in range(2):
        permutation = rng.permutation(size)
        coordinate_ranks = np.empty(size, dtype=np.float64)
        coordinate_ranks[permutation] = rankdata(
            values[permutation, axis], method="ordinal"
        ) / (size + 1)
        ranks.append(coordinate_ranks)
    counts = np.histogram2d(
        ranks[0], ranks[1], bins=bins, range=((0, 1), (0, 1))
    )[0]
    return counts / counts.sum()
