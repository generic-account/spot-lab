"""Replication statistics (arch §6.3, §7.1, §7.3).

Everything here works on **replications** (one value per run), never on within-run samples.
Ratios are always ratios of sums across replications (arch §7.1 "Aggregation").
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Callable, Optional, Sequence

import numpy as np
from scipy import stats as sps

DEFAULT_RESAMPLES = 2000
BCA_BELOW = 20  # arch §7.3: BCa if fewer than 20 replications


@dataclass
class Estimate:
    value: float
    lo: float
    hi: float
    n: int
    method: str

    @property
    def halfwidth_rel(self) -> float:
        if not (math.isfinite(self.value) and self.value != 0):
            return math.nan
        return 0.5 * (self.hi - self.lo) / abs(self.value)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["halfwidth_rel"] = self.halfwidth_rel
        return d


def ratio_of_sums(num: Sequence[float], den: Sequence[float]) -> float:
    n, d = float(np.sum(num)), float(np.sum(den))
    return n / d if d > 0 else math.nan


def ratio_ci_delta(num: Sequence[float], den: Sequence[float], level: float = 0.95) -> Estimate:
    """Ratio of sums with a delta-method t interval over replications.

    R = ΣX/ΣY; z_i = (X_i − R·Y_i)/Ȳ; se(R) = sd(z)/√n; R ± t_{n−1} se.
    """
    x = np.asarray(num, float)
    y = np.asarray(den, float)
    n = len(x)
    r = ratio_of_sums(x, y)
    if n < 2 or not math.isfinite(r):
        return Estimate(r, math.nan, math.nan, n, "delta-t")
    z = (x - r * y) / y.mean()
    se = float(np.std(z, ddof=1)) / math.sqrt(n)
    t = float(sps.t.ppf(0.5 + level / 2, n - 1))
    return Estimate(r, r - t * se, r + t * se, n, "delta-t")


def mean_ci_t(x: Sequence[float], level: float = 0.95) -> Estimate:
    a = np.asarray(x, float)
    n = len(a)
    m = float(a.mean()) if n else math.nan
    if n < 2:
        return Estimate(m, math.nan, math.nan, n, "t")
    se = float(a.std(ddof=1)) / math.sqrt(n)
    t = float(sps.t.ppf(0.5 + level / 2, n - 1))
    return Estimate(m, m - t * se, m + t * se, n, "t")


def _bca_interval(theta_hat: float, boot: np.ndarray, jack: np.ndarray, level: float):
    boot = boot[np.isfinite(boot)]
    if len(boot) == 0 or not math.isfinite(theta_hat):
        return math.nan, math.nan
    prop = np.mean(boot < theta_hat) + 0.5 * np.mean(boot == theta_hat)
    prop = min(max(prop, 1.0 / (len(boot) + 1)), 1 - 1.0 / (len(boot) + 1))
    z0 = sps.norm.ppf(prop)
    jack = jack[np.isfinite(jack)]
    if len(jack) >= 2:
        d = jack.mean() - jack
        den = 6.0 * (np.sum(d**2) ** 1.5)
        a = float(np.sum(d**3) / den) if den > 0 else 0.0
    else:
        a = 0.0
    alpha = (1 - level) / 2
    out = []
    for zq in (sps.norm.ppf(alpha), sps.norm.ppf(1 - alpha)):
        adj = sps.norm.cdf(z0 + (z0 + zq) / (1 - a * (z0 + zq)))
        out.append(float(np.quantile(boot, adj)))
    return out[0], out[1]


def bootstrap(
    stat: Callable[[np.ndarray], float],
    n: int,
    *,
    resamples: int = DEFAULT_RESAMPLES,
    level: float = 0.95,
    seed: int = 0,
    method: Optional[str] = None,
) -> Estimate:
    """Bootstrap over replication indices 0..n−1.

    ``stat(idx)`` evaluates the statistic on the (multi)set of replication indices ``idx``.
    ``method`` = "percentile" | "bca"; default BCa when n < 20 (arch §7.3), else percentile.
    """
    idx0 = np.arange(n)
    theta = float(stat(idx0))
    if n < 2:
        return Estimate(theta, math.nan, math.nan, n, "bootstrap")
    rng = np.random.default_rng(seed)
    boot = np.array([stat(rng.integers(0, n, n)) for _ in range(resamples)], float)
    method = method or ("bca" if n < BCA_BELOW else "percentile")
    if method == "bca":
        jack = np.array([stat(np.delete(idx0, i)) for i in range(n)], float)
        lo, hi = _bca_interval(theta, boot, jack, level)
    else:
        b = boot[~np.isnan(boot)]  # +inf resamples are kept (e.g. CVaR with a no-SLO day)
        a = (1 - level) / 2
        qm = "inverted_cdf" if np.isinf(b).any() else "linear"
        lo, hi = (float(np.quantile(b, a, method=qm)), float(np.quantile(b, 1 - a, method=qm))) if len(b) else (math.nan, math.nan)
    return Estimate(theta, lo, hi, n, f"bootstrap-{method}")


def ratio_ci_bootstrap(num, den, **kw) -> Estimate:
    x = np.asarray(num, float)
    y = np.asarray(den, float)
    return bootstrap(lambda i: ratio_of_sums(x[i], y[i]), len(x), **kw)


def cvar(values: Sequence[float], alpha: float = 0.9, weights: Optional[Sequence[float]] = None) -> float:
    """Upper-tail CVaR_α (mean of the worst 1−α mass; high = bad), exact for discrete samples:
    the boundary atom is split fractionally (Rockafellar–Uryasev). +inf values are kept (a day
    with cost and no SLO unit): if any reaches the tail, CVaR is +inf. NaN values are dropped."""
    v = np.asarray(values, float)
    w = np.ones_like(v) if weights is None else np.asarray(weights, float)
    keep = ~np.isnan(v) & ~np.isneginf(v) & (w > 0)
    v, w = v[keep], w[keep]
    if len(v) == 0:
        return math.nan
    order = np.argsort(-v, kind="stable")
    v, w = v[order], w[order] / w.sum()
    tail = 1.0 - alpha
    acc = 0.0
    s = 0.0
    for vi, wi in zip(v, w):
        take = min(wi, tail - acc)
        if take <= 0:
            break
        s += take * vi
        acc += take
    return s / tail


def pareto_front(points: np.ndarray, sense: Sequence[str]) -> np.ndarray:
    """Boolean mask of non-dominated rows. ``sense[j]`` = "min" | "max" per column.
    Rows with any NaN are never on the front."""
    p = np.asarray(points, float).copy()
    for j, s in enumerate(sense):
        if s == "max":
            p[:, j] = -p[:, j]
        elif s != "min":
            raise ValueError(sense)
    ok = np.all(np.isfinite(p) | np.isposinf(p), axis=1) & ~np.any(np.isnan(p), axis=1)
    mask = ok.copy()
    for i in range(len(p)):
        if not ok[i]:
            continue
        le = np.all(p[ok] <= p[i], axis=1)
        lt = np.any(p[ok] < p[i], axis=1)
        if np.any(le & lt):
            mask[i] = False
    return mask


# ------------------------------------------------------------------------------ paired contrasts
# docs/design/availability.md §6.3: the `ratio_ci_delta` linearization applied pairwise. An arm is
# (C_r, N_r) over a common, aligned rep set; a contrast is a signed sum of arm log-ratios
# L = Σ_i s_i ln(ΣC_i / ΣN_i) with per-rep influence z_r = Σ_i s_i (C_i,r / C̄_i − N_i,r / N̄_i),
# se = sd(z) / √n and the interval L ± t_{(1+level)/2, n−1} · se. n = 1 (or a non-finite L)
# returns the point estimate with NaN bounds, as `ratio_ci_delta` does for n < 2.
PAIRED_LEVEL = 0.90


def _safe_log(x: float) -> float:
    """ln x for x > 0 (inf for +inf), −inf for x = 0, NaN for a negative or NaN sum."""
    if x > 0:
        return math.log(x) if math.isfinite(x) else math.inf
    return -math.inf if x == 0 else math.nan


def contrast_log_ratio_ci(arms: Sequence[tuple], level: float = PAIRED_LEVEL) -> Estimate:
    """``arms``: [(sign, C, N), ...] with C, N aligned per rep (same length n for every arm).
    A repeated arm (same data, opposite signs) cancels exactly."""
    if not arms:
        raise ValueError("contrast needs at least one arm")
    n = len(arms[0][1])
    L = 0.0
    finite = True
    z = np.zeros(n)
    for s, c, d in arms:
        c = np.asarray(c, float)
        d = np.asarray(d, float)
        if len(c) != n or len(d) != n:
            raise ValueError("contrast arms must be aligned on the same reps")
        sc, sd_ = float(c.sum()), float(d.sum())
        if n == 0 or not (sc > 0 and sd_ > 0 and math.isfinite(sc) and math.isfinite(sd_)):
            finite = False
            lc = _safe_log(sc)
            ld = _safe_log(sd_)
            with np.errstate(invalid="ignore"):
                L = float(L + s * (lc - ld)) if n else math.nan
            continue
        L += s * (math.log(sc) - math.log(sd_))
        z += s * (c / c.mean() - d / d.mean())
    if n < 2 or not finite or not math.isfinite(L):
        return Estimate(L, math.nan, math.nan, n, "paired-delta-t")
    se = float(np.std(z, ddof=1)) / math.sqrt(n)
    t = float(sps.t.ppf(0.5 + level / 2, n - 1))
    return Estimate(L, L - t * se, L + t * se, n, "paired-delta-t")


def paired_log_ratio_ci(Ca, Na, Cb, Nb, level: float = PAIRED_LEVEL) -> Estimate:
    """L = ln J_a − ln J_b, J = ΣC/ΣN, paired on the same reps (availability.md §6.3)."""
    return contrast_log_ratio_ci([(+1, Ca, Na), (-1, Cb, Nb)], level)


def paired_diff_ci(Na, Ma, Nb, Mb, level: float = PAIRED_LEVEL) -> Estimate:
    """Q difference Q_a − Q_b, Q = ΣN/ΣM, paired: z_r = (N_a,r − Q_a M_a,r)/M̄_a − (N_b,r − Q_b M_b,r)/M̄_b."""
    na, ma, nb, mb = (np.asarray(x, float) for x in (Na, Ma, Nb, Mb))
    n = len(na)
    if not (len(ma) == len(nb) == len(mb) == n):
        raise ValueError("paired arms must be aligned on the same reps")
    if n == 0 or not (ma.sum() > 0 and mb.sum() > 0):
        return Estimate(math.nan, math.nan, math.nan, n, "paired-delta-t")
    qa, qb = na.sum() / ma.sum(), nb.sum() / mb.sum()
    D = float(qa - qb)
    if n < 2:
        return Estimate(D, math.nan, math.nan, n, "paired-delta-t")
    z = (na - qa * ma) / ma.mean() - (nb - qb * mb) / mb.mean()
    se = float(np.std(z, ddof=1)) / math.sqrt(n)
    t = float(sps.t.ppf(0.5 + level / 2, n - 1))
    return Estimate(D, D - t * se, D + t * se, n, "paired-delta-t")
