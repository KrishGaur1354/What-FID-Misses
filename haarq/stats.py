"""Small statistics helpers for the paper-grade protocol (plan §9).

The field standard since Guo 2022 is **20× repeats + 95% confidence intervals**,
and the "FID unchanged vs biomech changed" claim needs a **paired significance
test** (Wilcoxon signed-rank). These helpers keep that in one audited place so the
weight-quant sweep and any future harness report identical statistics.

SciPy is used for the Wilcoxon test when available; a normal-approximation
fallback keeps the module importable on a bare NumPy install.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

# Student-t 0.975 quantiles for small n (df = n-1); >30 -> 1.96 normal approx.
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
         8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086,
         25: 2.060, 30: 2.042}


def _t_crit(df: int) -> float:
    if df <= 0:
        return float("nan")
    if df in _T975:
        return _T975[df]
    if df > 30:
        return 1.96
    keys = sorted(_T975)
    lo = max(k for k in keys if k <= df)
    return _T975[lo]


@dataclass(frozen=True)
class MeanCI:
    """A mean with its 95% confidence half-width and sample size."""

    mean: float
    ci95: float          # half-width; report as mean ± ci95
    n: int
    std: float

    def as_tuple(self) -> tuple:
        return (self.mean, self.ci95)

    def __str__(self) -> str:
        return f"{self.mean:.4f} ± {self.ci95:.4f}"


def mean_ci(values: Sequence[float]) -> MeanCI:
    """Mean and 95% CI (t-based) of a 1-D sample."""
    v = np.asarray([x for x in values if x is not None and not math.isnan(x)],
                   dtype=np.float64)
    n = v.size
    if n == 0:
        return MeanCI(float("nan"), float("nan"), 0, float("nan"))
    if n == 1:
        return MeanCI(float(v[0]), 0.0, 1, 0.0)
    mean = float(v.mean())
    std = float(v.std(ddof=1))
    half = _t_crit(n - 1) * std / math.sqrt(n)
    return MeanCI(mean, half, n, std)


@dataclass(frozen=True)
class WilcoxonResult:
    """Outcome of a paired Wilcoxon signed-rank test."""

    statistic: float
    p_value: float
    n: int
    method: str          # "scipy" | "normal-approx" | "degenerate"

    @property
    def significant(self) -> bool:
        """p < 0.01 — the threshold the paper's headline claim uses."""
        return self.p_value < 0.01


def wilcoxon_paired(a: Sequence[float], b: Sequence[float]) -> WilcoxonResult:
    """Paired Wilcoxon signed-rank test of ``a`` vs ``b`` (two-sided).

    Used for both halves of the claim: *ΔFID not significant* (large p) while
    *Δbiomech significant* (p < 0.01).
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    d = d[d != 0.0]
    n = d.size
    if n == 0:
        return WilcoxonResult(0.0, 1.0, 0, "degenerate")

    try:
        from scipy.stats import wilcoxon  # type: ignore
        stat, p = wilcoxon(a, b, zero_method="wilcox", correction=False,
                           alternative="two-sided")
        return WilcoxonResult(float(stat), float(p), n, "scipy")
    except Exception:
        pass

    # normal approximation (n small but nonzero); good enough for the fallback
    ranks = _rankdata(np.abs(d))
    signs = np.sign(d)
    w_plus = float(np.sum(ranks[signs > 0]))
    w_minus = float(np.sum(ranks[signs < 0]))
    stat = min(w_plus, w_minus)
    mean_w = n * (n + 1) / 4.0
    std_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    if std_w == 0:
        return WilcoxonResult(stat, 1.0, n, "degenerate")
    z = (stat - mean_w) / std_w
    p = 2.0 * (1.0 - _norm_cdf(abs(z)))
    return WilcoxonResult(stat, float(min(max(p, 0.0), 1.0)), n, "normal-approx")


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average-rank of the values in ``x`` (ties share the mean rank)."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, x.size + 1)
    # resolve ties to average rank
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(counts.size)
    np.add.at(sums, inv, ranks)
    return (sums / counts)[inv]


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


# --------------------------------------------------------------------------- #
# effect sizes (Phase A7): with thousands of clips every difference has p ~ 0, so the
# summaries report how big a change is, not whether it is non-zero.
# --------------------------------------------------------------------------- #

def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Cliff's delta of ``a`` over ``b``: P(a > b) - P(a < b), in [-1, 1].

    Standard (unpaired) definition, computed in O((n+m) log n) by sorting. Heavy ties
    (e.g. many clips with a violation index of exactly 0) are handled: a tie counts
    for neither side.
    """
    a = np.sort(np.asarray(a, dtype=np.float64))
    b = np.asarray(b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return float("nan")
    greater = a.size - np.searchsorted(a, b, side="right")   # a_i > b_j, per b_j
    less = np.searchsorted(a, b, side="left")                # a_i < b_j, per b_j
    return float((greater.sum() - less.sum()) / (a.size * b.size))


def effect_label(delta: float) -> str:
    """Romano et al. (2006) bands for |delta|: negligible / small / medium / large."""
    d = abs(delta)
    if math.isnan(d):
        return "n/a"
    return "negligible" if d < 0.147 else "small" if d < 0.33 else "medium" if d < 0.474 else "large"


@dataclass(frozen=True)
class Effect:
    """Change of ``other`` relative to ``base``: percent, its CI, and Cliff's delta."""

    base_mean: float
    other_mean: float
    pct: float            # 100 * (other - base) / base, ratio of means
    pct_lo: float         # bootstrap 95% interval
    pct_hi: float
    delta: float          # Cliff's delta of other over base
    label: str
    n: int                # rows (pairs)
    n_clusters: int       # resampling units (clips)


def effect_vs_base(base: Sequence[float], other: Sequence[float],
                   clusters: Optional[Sequence] = None, n_boot: int = 2000,
                   seed: int = 0) -> Effect:
    """Paired effect of ``other`` vs ``base`` (same rows, same order).

    ``pct`` is the change of the mean in percent of the baseline mean, with a
    percentile-bootstrap 95% interval that resamples whole ``clusters`` (clips; all
    replications of a clip move together). With no ``clusters`` every row is its own
    cluster (use that for per-replication values). A zero baseline mean gives NaN.
    """
    base = np.asarray(base, dtype=np.float64)
    other = np.asarray(other, dtype=np.float64)
    if base.shape != other.shape:
        raise ValueError("base and other must be paired rows of the same length")
    keep = np.isfinite(base) & np.isfinite(other)
    base, other = base[keep], other[keep]
    n = base.size
    if n == 0:
        nan = float("nan")
        return Effect(nan, nan, nan, nan, nan, nan, "n/a", 0, 0)
    if clusters is None:
        cl = np.arange(n)
    else:
        cl = np.asarray(clusters)[keep]
    uniq, inv = np.unique(cl, return_inverse=True)
    k = uniq.size
    cnt = np.bincount(inv, minlength=k).astype(np.float64)
    sb = np.bincount(inv, weights=base, minlength=k)
    so = np.bincount(inv, weights=other, minlength=k)

    mb, mo = base.mean(), other.mean()
    pct = 100.0 * (mo - mb) / mb if mb != 0 else float("nan")
    lo = hi = float("nan")
    if mb != 0 and k > 1 and n_boot > 0:
        rng = np.random.default_rng(seed)
        out = np.empty(n_boot)
        step = max(1, int(2e7 // k))                      # bound memory: step x k indices
        for s in range(0, n_boot, step):
            m = min(step, n_boot - s)
            idx = rng.integers(0, k, size=(m, k))
            c, b_, o_ = cnt[idx].sum(1), sb[idx].sum(1), so[idx].sum(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[s:s + m] = 100.0 * (o_ - b_) / b_
        lo, hi = (float(x) for x in np.nanpercentile(out, [2.5, 97.5]))
    d = cliffs_delta(other, base)
    return Effect(float(mb), float(mo), float(pct), lo, hi, d, effect_label(d), int(n), int(k))


def holm_adjust(pvals: Sequence[float]) -> list:
    """Holm-Bonferroni step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (p.size - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()
