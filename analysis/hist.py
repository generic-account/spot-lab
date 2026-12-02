"""Fixed log2 latency histograms (docs/schemas.md §6.3), identical to `spotlab::driver::record::LogHist`.

Buckets: 8 sub-buckets per octave over [1e-4 s, 1e4 s); bucket ``i`` covers
``[LO * 2**(i/8), LO * 2**((i+1)/8))``, except the last (index 212), which also takes every
finite x < 1e4 that rounds past it. ``under`` counts x < 1e-4; ``over`` counts x >= 1e4 and
non-finite values. Histograms are mergeable by elementwise addition.
"""
from __future__ import annotations

import math
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np

HIST_LO = 1e-4
HIST_HI = 1e4
HIST_SUB = 8.0
N_BUCKETS = int(math.ceil(HIST_SUB * math.log2(HIST_HI / HIST_LO)))  # 213


def bucket_index(x: float) -> Optional[int]:
    """Bucket of ``x``; None for under/overflow (mirrors `LogHist::add`)."""
    if not math.isfinite(x) or x >= HIST_HI or x < HIST_LO:
        return None
    i = int(math.floor(HIST_SUB * math.log2(x / HIST_LO)))
    return min(i, N_BUCKETS - 1)


def lower_edge(i: int) -> float:
    return HIST_LO * 2.0 ** (i / HIST_SUB)


def upper_edge(i: int) -> float:
    return HIST_HI if i == N_BUCKETS - 1 else HIST_LO * 2.0 ** ((i + 1) / HIST_SUB)


def empty() -> dict:
    return {"counts": [0] * N_BUCKETS, "under": 0, "over": 0}


def from_samples(xs: Iterable[float]) -> dict:
    h = empty()
    for x in xs:
        i = bucket_index(x)
        if i is not None:
            h["counts"][i] += 1
        elif math.isfinite(x) and x < HIST_LO:
            h["under"] += 1
        else:
            h["over"] += 1
    return h


def _norm(h: Mapping) -> dict:
    """Accept `{}` (an empty histogram as written for metrics without data)."""
    counts = list(h.get("counts") or [])
    if counts and len(counts) != N_BUCKETS:
        raise ValueError(f"histogram has {len(counts)} buckets, expected {N_BUCKETS}")
    if not counts:
        counts = [0] * N_BUCKETS
    return {"counts": counts, "under": int(h.get("under", 0)), "over": int(h.get("over", 0))}


def merge(hists: Iterable[Mapping], weights: Optional[Sequence[float]] = None) -> dict:
    """Elementwise sum (optionally weighted, e.g. §6.5 stratum weights; then counts are floats)."""
    acc = np.zeros(N_BUCKETS, dtype=float)
    under = over = 0.0
    hs = list(hists)
    ws = [1.0] * len(hs) if weights is None else list(weights)
    for h, w in zip(hs, ws):
        n = _norm(h)
        acc += w * np.asarray(n["counts"], dtype=float)
        under += w * n["under"]
        over += w * n["over"]
    if weights is None:
        return {"counts": [int(c) for c in acc], "under": int(under), "over": int(over)}
    return {"counts": acc.tolist(), "under": under, "over": over}


def total(h: Mapping) -> float:
    n = _norm(h)
    return float(sum(n["counts"]) + n["under"] + n["over"])


def quantile(h: Mapping, q: float) -> float:
    """Quantile ``q`` in [0, 1] with geometric interpolation inside the bucket.

    Under/overflow mass maps to the range ends: a quantile that lands in ``under`` returns
    HIST_LO, in ``over`` returns +inf (a timed-out tail must never look fast). Empty → NaN.
    """
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must lie in [0, 1]")
    n = _norm(h)
    tot = total(n)
    if tot <= 0:
        return math.nan
    rank = q * tot
    cum = float(n["under"])
    if rank <= cum and n["under"] > 0:
        return HIST_LO
    for i, c in enumerate(n["counts"]):
        if c <= 0:
            continue
        if rank <= cum + c:
            frac = (rank - cum) / c
            lo, hi = lower_edge(i), upper_edge(i)
            return lo * (hi / lo) ** frac
        cum += c
    return math.inf
