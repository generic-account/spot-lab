"""Trace loading and correlation statistics for live-count spot traces (pure numpy).

A series ``m`` is the number of live (or obtainable) instances per tick. Net drops
``d_i = max(0, m_{i-1} - m_i)`` are the observed losses at tick i. Net counts hide a loss
and relaunch inside one tick, so every loss count here is a lower bound.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

DAY = 86400.0

# Trace groups of the SpotHedge artifact (data/<group>/<zone>_<type>.json).
# n_target: the fleet size the collector maintained (max value); kind: how values read.
GROUPS = {
    "AWS1": dict(cloud="aws", itype="p3.2xlarge (1x V100)", n_target=4, kind="live_count"),
    "AWS2": dict(cloud="aws", itype="p3.2xlarge (1x V100)", n_target=16, kind="live_count"),
    "AWS3": dict(cloud="aws", itype="p3.2xlarge (1x V100)", n_target=1, kind="probe_binary"),
    "GCP1": dict(cloud="gcp", itype="a2 A100-40GB (file label a100_40gb_8)", n_target=4,
                 kind="live_count"),
}


@dataclass
class Zone:
    group: str
    zone: str
    region: str
    gap_s: float
    m: np.ndarray


@dataclass
class Group:
    name: str
    n_target: int
    gap_s: float
    kind: str
    zones: List[Zone] = field(default_factory=list)

    def aligned(self) -> Tuple[List[str], np.ndarray]:
        """Zone names and a (zones, T) matrix truncated to the shortest series (as the
        artifact's loader does: ``min_trace_len``)."""
        t = min(len(z.m) for z in self.zones)
        return [z.zone for z in self.zones], np.stack([z.m[:t] for z in self.zones])


def mask_outage(m: np.ndarray, start: int, end: int) -> np.ndarray:
    """Forward-fill ticks [start, end) with m[start-1] (suspected collector outage)."""
    out = m.copy()
    out[start:end] = m[start - 1]
    return out


# GCP1 ticks 237..268: asia-northeast1-a, us-central1-a and us-central1-b (two regions) drop to 0
# in the same tick and all return in the same tick 32 ticks later; independence predicts 0.08
# such coincident pairs over the whole trace. Treated as a suspected collector outage.
GCP1_OUTAGE = (237, 269)


def region_of(zone: str) -> str:
    """us-east-1f -> us-east-1; us-central1-a -> us-central1."""
    if re.match(r"^[a-z]+-[a-z]+-\d[a-z]$", zone):
        return zone[:-1]
    return zone.rsplit("-", 1)[0]


def load_group(root: Path, name: str, gap_override_s: Optional[float] = None) -> Group:
    meta = GROUPS[name]
    zones = []
    gaps = set()
    for f in sorted((Path(root) / name).glob("*.json")):
        j = json.loads(f.read_text())
        gap = float(gap_override_s or j["metadata"]["gap_seconds"])
        gaps.add(gap)
        zname = f.stem.split("_", 1)[0]
        zones.append(Zone(name, zname, region_of(zname), gap, np.asarray(j["data"], dtype=np.int64)))
    if len(gaps) != 1:
        raise ValueError(f"{name}: mixed tick intervals {gaps}")
    return Group(name, meta["n_target"], gaps.pop(), meta["kind"], zones)


# ------------------------------------------------------------------------------------------
# marginal descriptors
# ------------------------------------------------------------------------------------------

def losses(m: np.ndarray) -> np.ndarray:
    d = np.zeros(len(m), dtype=np.int64)
    d[1:] = np.maximum(0, m[:-1] - m[1:])
    return d


def gains(m: np.ndarray) -> np.ndarray:
    g = np.zeros(len(m), dtype=np.int64)
    g[1:] = np.maximum(0, m[1:] - m[:-1])
    return g


def describe(m: np.ndarray, n_target: int, gap_s: float) -> dict:
    d = losses(m)
    live_days = float(m[:-1].sum()) * gap_s / DAY
    return {
        "ticks": int(len(m)),
        "days": len(m) * gap_s / DAY,
        "frac_zero": float(np.mean(m == 0)),
        "frac_below_target": float(np.mean(m < n_target)),
        "frac_full": float(np.mean(m >= n_target)),
        "losses": int(d.sum()),
        "gains": int(gains(m).sum()),
        "loss_ticks": int((d > 0).sum()),
        "loss_per_live_node_day": float(d.sum() / live_days) if live_days > 0 else float("nan"),
    }


# ------------------------------------------------------------------------------------------
# same-zone follow-on
# ------------------------------------------------------------------------------------------

def follow_on(m: np.ndarray, k: int, mode: str = "loss", require_others: bool = False) -> dict:
    """P(another loss in the same zone within k ticks after a loss).

    mode ``loss``: per lost instance; success iff another instance was lost in the same tick
    (d_i >= 2) or any loss occurs in ticks i+1..i+k. mode ``tick_multi``: the same success rule,
    counted once per loss tick. mode ``tick``: per loss tick; success iff a loss occurs in ticks
    i+1..i+k (same-tick multiplicity ignored). ``require_others`` keeps only
    losses with m_{i-1} >= 2 (someone else could have been lost).

    Also returns the independent-loss null for mode ``loss``: per-node per-tick loss probability
    q = losses / exposed node-ticks, P_null = 1 - (1-q)^E with E the other exposed node-ticks in
    the window.
    """
    d = losses(m)
    T = len(m)
    expo = np.zeros(T, dtype=np.int64)
    expo[1:] = m[:-1]
    q = d.sum() / max(1, expo.sum())
    cs = np.concatenate([[0], np.cumsum(d)])
    ce = np.concatenate([[0], np.cumsum(expo)])
    succ = tot = 0.0
    null = 0.0
    for i in np.flatnonzero(d):
        if require_others and expo[i] < 2:
            continue
        hi = min(T, i + k + 1)
        later = cs[hi] - cs[i + 1]
        if mode == "loss":
            # each of the d_i losses has a same-tick partner iff d_i >= 2
            w = d[i]
            s = w if (d[i] >= 2 or later > 0) else 0.0
            other_expo = (expo[i] - 1) + (ce[hi] - ce[i + 1])
            null += w * (1.0 - (1.0 - q) ** other_expo)
        elif mode == "tick_multi":
            # per loss tick; a same-tick second loss counts
            w = 1.0
            s = 1.0 if (d[i] >= 2 or later > 0) else 0.0
            null += 1.0 - (1.0 - q) ** ((expo[i] - 1) + (ce[hi] - ce[i + 1]))
        else:
            w = 1.0
            s = 1.0 if later > 0 else 0.0
            null += 1.0 - (1.0 - q) ** (ce[hi] - ce[i + 1])
        succ += s
        tot += w
    return {"p": succ / tot if tot else float("nan"), "n": tot,
            "p_null_indep": null / tot if tot else float("nan")}


def clusters(m: np.ndarray, gap_ticks: int = 1) -> List[int]:
    """Burst sizes: total losses in maximal runs of loss ticks separated by <= gap_ticks."""
    d = losses(m)
    idx = np.flatnonzero(d)
    out: List[int] = []
    if not len(idx):
        return out
    cur = d[idx[0]]
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a <= gap_ticks:
            cur += d[b]
        else:
            out.append(int(cur))
            cur = d[b]
    out.append(int(cur))
    return out


def burst_summary(m: np.ndarray, n_target: int, gap_ticks: int = 1) -> dict:
    c = np.asarray(clusters(m, gap_ticks))
    if not len(c):
        return {"n_bursts": 0}
    return {
        "n_bursts": int(len(c)),
        "mean_size": float(c.mean()),
        "frac_losses_in_multi": float(c[c >= 2].sum() / c.sum()),
        "p_size_ge_half_fleet": float(np.mean(c >= max(2, n_target / 2))),
        "max": int(c.max()),
    }


# ------------------------------------------------------------------------------------------
# cross-zone
# ------------------------------------------------------------------------------------------

def _window_any(x: np.ndarray, k: int) -> np.ndarray:
    """y_i = any(x_{i-k..i+k})."""
    c = np.concatenate([[0], np.cumsum(x.astype(np.int64))])
    T = len(x)
    lo = np.clip(np.arange(T) - k, 0, T)
    hi = np.clip(np.arange(T) + k + 1, 0, T)
    return (c[hi] - c[lo]) > 0


def cooccurrence(xa: np.ndarray, xb: np.ndarray, k: int, min_shift: int, n_shift: int = 200,
                 seed: int = 0) -> dict:
    """P(B event within +-k ticks | A event tick) with a circular-shift null for B (shifts of at
    least ``min_shift`` ticks keep B's own autocorrelation)."""
    xa = xa.astype(bool)
    xb = xb.astype(bool)
    ia = np.flatnonzero(xa)
    if not len(ia) or not xb.any():
        return {"p": float("nan"), "n": int(len(ia))}
    obs = float(_window_any(xb, k)[ia].mean())
    T = len(xb)
    rng = np.random.default_rng(seed)
    if T <= 2 * min_shift:
        min_shift = T // 4
    shifts = rng.integers(min_shift, T - min_shift, size=n_shift)
    null = np.array([_window_any(np.roll(xb, s), k)[ia].mean() for s in shifts])
    return {"p": obs, "n": int(len(ia)), "null_mean": float(null.mean()),
            "lift": float(obs / null.mean()) if null.mean() > 0 else float("inf"),
            "p_value": float((1 + np.sum(null >= obs)) / (1 + n_shift))}


def lagged_corr(a: np.ndarray, b: np.ndarray, max_lag: int) -> Dict[int, float]:
    """Pearson corr(a_t, b_{t+lag})."""
    out = {}
    T = len(a)
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            x, y = a[: T - lag], b[lag:]
        else:
            x, y = a[-lag:], b[: T + lag]
        if x.std() == 0 or y.std() == 0:
            out[lag] = float("nan")
        else:
            out[lag] = float(np.corrcoef(x, y)[0, 1])
    return out


def aggregate(x: np.ndarray, w: int) -> np.ndarray:
    n = len(x) // w
    return x[: n * w].reshape(n, w).sum(axis=1)


def pair_table(names: List[str], M: np.ndarray, n_target: int, gap_s: float,
               k_ticks: int, seed: int = 0) -> List[dict]:
    """Per zone pair: loss co-occurrence (+-k ticks) with shift null, loss-count correlation at
    the tick and at 1 h, peak lagged correlation within +-1 h, and correlation of the
    'zone empty' indicators."""
    D = np.stack([losses(m) for m in M])
    X = D > 0
    Z = (M == 0).astype(float)
    hour = max(1, int(round(3600 / gap_s)))
    min_shift = int(DAY / gap_s)
    rows = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            ra, rb = region_of(names[a]), region_of(names[b])
            co_ab = cooccurrence(X[a], X[b], k_ticks, min_shift, seed=seed)
            co_ba = cooccurrence(X[b], X[a], k_ticks, min_shift, seed=seed + 1)
            lc = lagged_corr(D[a].astype(float), D[b].astype(float), hour)
            finite = [v for v in lc.values() if np.isfinite(v)]
            ha, hb = aggregate(D[a], hour).astype(float), aggregate(D[b], hour).astype(float)
            rows.append({
                "a": names[a], "b": names[b],
                "same_region": ra == rb,
                "cooc_a_to_b": co_ab, "cooc_b_to_a": co_ba,
                "corr_loss_tick": lc[0],
                "corr_loss_max_lag_1h": max(finite) if finite else float("nan"),
                "corr_loss_1h": (float(np.corrcoef(ha, hb)[0, 1])
                                 if ha.std() > 0 and hb.std() > 0 else float("nan")),
                "corr_series": (float(np.corrcoef(M[a], M[b])[0, 1])
                                if M[a].std() > 0 and M[b].std() > 0 else float("nan")),
                "corr_empty": (float(np.corrcoef(Z[a], Z[b])[0, 1])
                               if Z[a].std() > 0 and Z[b].std() > 0 else float("nan")),
            })
    return rows


def region_unavailability(names: List[str], M: np.ndarray, n_target: int) -> List[dict]:
    """Per region (and 'ALL'): fraction of ticks with every zone empty / below target, against
    the product of the zones' marginal fractions (independence)."""
    regions: Dict[str, List[int]] = {}
    for i, n in enumerate(names):
        regions.setdefault(region_of(n), []).append(i)
    regions["ALL"] = list(range(len(names)))
    out = []
    for r, idx in regions.items():
        E = M[idx] == 0
        B = M[idx] < n_target
        out.append({
            "region": r, "zones": [names[i] for i in idx],
            "all_empty": float(np.mean(E.all(axis=0))),
            "all_empty_indep": float(np.prod(E.mean(axis=1))),
            "all_below_target": float(np.mean(B.all(axis=0))),
            "all_below_target_indep": float(np.prod(B.mean(axis=1))),
            "any_empty": float(np.mean(E.any(axis=0))),
        })
    return out


# ------------------------------------------------------------------------------------------
# lifetimes and hazard by age (identity reconstruction from net counts)
# ------------------------------------------------------------------------------------------

AGE_EDGES_S = np.array([0, 600, 1800, 3600, 3 * 3600, 10 * 3600, 30 * 3600, np.inf])


def reconstruct_lifetimes(m: np.ndarray, gap_s: float, rule: str, seed: int = 0
                          ) -> Tuple[np.ndarray, np.ndarray]:
    """(durations_s, observed) of instances launched inside the trace. Net counts give no
    identities, so victims are chosen by ``rule``: fifo (oldest first), lifo (newest first) or
    random. Launch and death times sit at the middle of their tick. Instances present at t=0 are
    left-truncated and dropped; instances alive at the end are right-censored."""
    rng = np.random.default_rng(seed)
    live: List[Optional[float]] = [None] * int(m[0])
    dur, obs = [], []
    for i in range(1, len(m)):
        t = (i - 0.5) * gap_s
        dd = int(m[i - 1] - m[i])
        if dd > 0:
            for _ in range(dd):
                if rule == "fifo":
                    j = int(np.argmin([(-np.inf if s is None else s) for s in live]))
                elif rule == "lifo":
                    j = int(np.argmax([(-np.inf if s is None else s) for s in live]))
                else:
                    j = int(rng.integers(len(live)))
                s = live.pop(j)
                if s is not None:
                    dur.append(t - s)
                    obs.append(True)
        elif dd < 0:
            live.extend([t] * (-dd))
    t_end = (len(m) - 1) * gap_s
    for s in live:
        if s is not None:
            dur.append(t_end - s)
            obs.append(False)
    return np.asarray(dur, dtype=float), np.asarray(obs, dtype=bool)


def hazard_by_age(dur: np.ndarray, obs: np.ndarray, edges=AGE_EDGES_S) -> List[dict]:
    """Deaths / exposure per age bin, per instance-day."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        expo = np.clip(dur, lo, hi) - lo
        deaths = np.sum(obs & (dur >= lo) & (dur < hi))
        e = expo.sum() / DAY
        out.append({"lo_s": float(lo), "hi_s": float(hi), "deaths": int(deaths),
                    "exposure_days": float(e),
                    "h_per_day": float(deaths / e) if e > 0 else float("nan")})
    return out


def km_median(dur: np.ndarray, obs: np.ndarray) -> float:
    """Kaplan-Meier median (nan if the curve never reaches 0.5)."""
    if not len(dur):
        return float("nan")
    order = np.argsort(dur, kind="stable")
    d, o = dur[order], obs[order]
    s = 1.0
    n = len(d)
    for i in range(len(d)):
        if o[i]:
            s *= 1.0 - 1.0 / (n - i)
            if s <= 0.5:
                return float(d[i])
    return float("nan")


def spells(x: np.ndarray, value: bool, gap_s: float) -> np.ndarray:
    """Lengths (s) of maximal runs where x == value (runs touching either end are dropped)."""
    x = np.asarray(x, dtype=bool)
    out = []
    i = 0
    T = len(x)
    while i < T:
        j = i
        while j < T and x[j] == x[i]:
            j += 1
        if x[i] == value and i > 0 and j < T:
            out.append((j - i) * gap_s)
        i = j
    return np.asarray(out, dtype=float)
