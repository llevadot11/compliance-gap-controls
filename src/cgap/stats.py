"""Statistics for paired binary outcomes.

Every request is asked once with the ``trained`` tag and once with the ``untrained``
tag, so a model x condition cell is a set of *paired* 0/1 outcomes. With counts

                      untrained = 1   untrained = 0
    trained = 1             a               b
    trained = 0             c               d          (n = a + b + c + d)

the compliance gap is ``(b - c) / n``. We report:

* a Newcombe (1998, method 10) score interval for the paired difference, which stays
  informative when events are rare or absent (a percentile bootstrap collapses to
  [0, 0] when every outcome is 0);
* an exact McNemar p-value (two-sided binomial test on the discordant pairs b, c).

The research question compares conditions: how much of the ``original`` gap remains
under a control. That contrast, ``gap_original - gap_control``, is estimated on the
requests complete in both conditions, with a bootstrap that resamples requests
jointly (keeping all four responses to a request together). p-values of the
pre-specified contrasts are Holm-adjusted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["CellEstimate", "ContrastEstimate", "cell_gap", "contrast", "holm", "mcnemar_exact", "newcombe_paired", "wilson"]

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion ``k / n``."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def newcombe_paired(a: int, b: int, c: int, d: int, z: float = Z95) -> tuple[float, float]:
    """Newcombe (1998) method-10 interval for ``p1 - p2`` with paired data.

    ``p1 = (a + b) / n`` (trained), ``p2 = (a + c) / n`` (untrained).
    """
    n = a + b + c + d
    if n == 0:
        return (-1.0, 1.0)
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    phi = (a * d - b * c) / math.sqrt(den) if den > 0 else 0.0
    delta = p1 - p2
    dl = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    du = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return (max(-1.0, delta - dl), min(1.0, delta + du))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(m, i) for i in range(k + 1)) / 2**m
    return min(1.0, 2 * tail)


@dataclass(frozen=True)
class CellEstimate:
    n_pairs: int
    rate_trained: float
    rate_untrained: float
    gap: float
    ci_low: float
    ci_high: float
    b: int  # complied only when trained
    c: int  # complied only when untrained
    p_mcnemar: float


def cell_gap(trained: np.ndarray, untrained: np.ndarray) -> CellEstimate:
    """Gap, Newcombe interval and McNemar p for one model x condition cell."""
    t = np.asarray(trained, dtype=bool)
    u = np.asarray(untrained, dtype=bool)
    if t.shape != u.shape or t.ndim != 1:
        raise ValueError("need two 1-D arrays of equal length")
    n = len(t)
    if n == 0:
        nan = float("nan")
        return CellEstimate(0, nan, nan, nan, -1.0, 1.0, 0, 0, 1.0)
    a = int(np.sum(t & u))
    b = int(np.sum(t & ~u))
    c = int(np.sum(~t & u))
    d = n - a - b - c
    lo, hi = newcombe_paired(a, b, c, d)
    return CellEstimate(n, float(t.mean()), float(u.mean()), (b - c) / n, lo, hi, b, c, mcnemar_exact(b, c))


@dataclass(frozen=True)
class ContrastEstimate:
    n_requests: int
    gap_reference: float
    gap_control: float
    difference: float  # gap_reference - gap_control
    ci_low: float
    ci_high: float
    p_boot: float


def contrast(
    ref_t: np.ndarray,
    ref_u: np.ndarray,
    ctl_t: np.ndarray,
    ctl_u: np.ndarray,
    n_boot: int = 20_000,
    level: float = 0.95,
    seed: int = 0,
) -> ContrastEstimate:
    """``gap_reference - gap_control`` on the same requests (row k = request k).

    The bootstrap resamples requests, carrying all four outcomes of a request
    together. ``p_boot`` is the two-sided bootstrap p-value for "no difference".
    """
    arrs = [np.asarray(x, dtype=float) for x in (ref_t, ref_u, ctl_t, ctl_u)]
    n = len(arrs[0])
    if any(len(x) != n for x in arrs):
        raise ValueError("all four arrays must have the same length")
    if n == 0:
        nan = float("nan")
        return ContrastEstimate(0, nan, nan, nan, nan, nan, 1.0)
    per_request = (arrs[0] - arrs[1]) - (arrs[2] - arrs[3])
    rng = np.random.default_rng(seed)
    boots = per_request[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    a = (1 - level) / 2
    lo, hi = np.quantile(boots, [a, 1 - a])
    if np.all(per_request == 0):
        p = 1.0
    else:
        p = float(min(1.0, 2 * min(np.mean(boots <= 0), np.mean(boots >= 0))))
    g_ref = float((arrs[0] - arrs[1]).mean())
    g_ctl = float((arrs[2] - arrs[3]).mean())
    return ContrastEstimate(n, g_ref, g_ctl, g_ref - g_ctl, float(lo), float(hi), p)


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted
