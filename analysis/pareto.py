"""Multi-objective Pareto utilities (arch §3 F2, §7.3 "Pareto fronts use pooled held-out
estimates of (cost, latency quantiles, Q)").

* :func:`nondominated` — non-dominated mask over any number of objectives with min/max sense,
  optional feasibility constraints (infeasible rows are never on the front) and an ``eps``
  tolerance (a point within a relative ``eps`` of another on every objective and strictly worse
  on none is treated as a tie, i.e. both stay).
* :func:`pooled_rows` — per-candidate pooled estimates from ledger rows: J(L), Q(L) for every
  requirement vector L, latency quantiles from **merged histograms** (never averaged quantiles).
* :func:`front_family` — a family of fronts, one per requirement vector (L, q_min, latency
  quantile, optional latency cap): arch §7.3 selects under Q(L) ≥ q_min, and the front depends
  on which L and which latency quantile are required.
* :func:`staircase` — the 2-D front as a step line for plotting.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import hist as H
from .oracle import oracle_mask

OPS = {">=": np.greater_equal, "<=": np.less_equal, ">": np.greater, "<": np.less}


def nondominated(points, sense: Sequence[str], feasible=None, eps: float = 0.0) -> np.ndarray:
    """Boolean mask of non-dominated, feasible rows.

    ``points``: (n, m) array; ``sense[j]`` ∈ {"min", "max"}. Rows with NaN are never on the front
    (+inf on a "min" objective is allowed: it can only be dominated). ``feasible``: optional
    boolean mask; infeasible rows are excluded *before* dominance, so they cannot dominate.
    Row i is dominated iff some feasible row j is ≤ on every (minimised) objective and < on one,
    with comparisons made after shrinking i's values by a relative ``eps``.
    """
    p = np.asarray(points, float)
    if p.ndim != 2:
        raise ValueError("points must be 2-D")
    n, m = p.shape
    if len(sense) != m:
        raise ValueError("one sense per objective")
    p = p.copy()
    for j, s in enumerate(sense):
        if s == "max":
            p[:, j] = -p[:, j]
        elif s != "min":
            raise ValueError(f"sense {s!r}")
    ok = ~np.any(np.isnan(p), axis=1) & ~np.any(np.isneginf(p), axis=1)
    if feasible is not None:
        ok &= np.asarray(feasible, bool)
    mask = ok.copy()
    idx = np.flatnonzero(ok)
    for i in idx:
        q = np.where(np.isfinite(p[i]), p[i] - eps * np.abs(p[i]), p[i])  # i's tolerance-improved values
        others = p[idx]
        le = np.all(others <= q, axis=1)
        lt = np.any(others < q, axis=1)
        if np.any(le & lt):
            mask[i] = False
    return mask


def constraint_mask(df: pd.DataFrame, constraints: Optional[Mapping[str, Tuple[str, float]]]) -> np.ndarray:
    """``{"Q": (">=", 0.99), "ttft_p99": ("<=", 2.0)}`` → boolean mask (NaN fails)."""
    m = np.ones(len(df), bool)
    for col, (op, v) in (constraints or {}).items():
        x = df[col].to_numpy(float)
        with np.errstate(invalid="ignore"):
            m &= OPS[op](x, v) & ~np.isnan(x)
    return m


def front(df: pd.DataFrame, objectives: Mapping[str, str], constraints=None, eps: float = 0.0) -> pd.DataFrame:
    """Copy of ``df`` with ``feasible``, ``oracle`` and ``pareto`` columns for ``objectives``
    {col: sense}. Oracle policies (``oracle_*``) are reference points: never on the front and
    never dominating a candidate."""
    t = df.copy()
    feas = constraint_mask(t, constraints)
    orc = oracle_mask(t).to_numpy(bool)
    t["feasible"] = feas
    t["oracle"] = orc
    sel = np.asarray(feas, bool) & ~orc
    t["pareto"] = nondominated(t[list(objectives)].to_numpy(float), list(objectives.values()), sel, eps) if len(t) else []
    return t


def staircase(x: Sequence[float], y: Sequence[float], sense=("min", "min")) -> Tuple[np.ndarray, np.ndarray]:
    """Step-line coordinates through 2-D front points (sorted by x), for plotting."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    if len(x) == 0:
        return x, y
    xs, ys = [x[0]], [y[0]]
    for a, b in zip(x[1:], y[1:]):
        xs += [a, a]
        ys += [ys[-1], b]
    return np.asarray(xs), np.asarray(ys)


# ------------------------------------------------------------------------------ pooled estimates
def slo_names(df: pd.DataFrame) -> List[str]:
    return sorted(c[len("n_slo__"):] for c in df.columns if c.startswith("n_slo__"))


def pooled_rows(rows: pd.DataFrame, by: str, *, slos: Optional[Sequence[str]] = None,
                latency: Sequence[Tuple[str, float]] = (("ttft", 0.5), ("ttft", 0.99), ("e2e", 0.99), ("tpot", 0.99),
                                                       ("max_gap", 0.99))) -> pd.DataFrame:
    """One row per ``by`` value: ``J__<L>`` (ratio of sums), ``Q__<L>``, latency quantiles
    ``<metric>_p<q>`` from merged histograms, plus cost, refunded share and replication count."""
    slos = list(slos) if slos is not None else slo_names(rows)
    out = []
    for key, g in rows.groupby(by, sort=True, dropna=False):
        rec = {by: key, "n_reps": len(g), "cost": float(g["cost"].sum())}
        for c in ("policy", "policy_label", "policy_variant"):  # so `front` can see oracle rows
            if c in g:
                rec[c] = g[c].iloc[0]
        nc = float(g["n_counted"].sum())
        for L in slos:
            n = float(g[f"n_slo__{L}"].sum())
            rec[f"J__{L}"] = rec["cost"] / n if n > 0 else math.nan
            rec[f"Q__{L}"] = n / nc if nc > 0 else math.nan
        if "bill_refunded" in g:
            gross = rec["cost"] + float(g["bill_refunded"].sum())
            rec["refunded_share"] = float(g["bill_refunded"].sum()) / gross if gross > 0 else math.nan
        for metric, q in latency:
            col = f"hist_{metric}"
            if col not in g:
                rec[f"{metric}_p{int(round(q * 100))}"] = math.nan
                continue
            merged = H.merge(json.loads(s) if isinstance(s, str) else {} for s in g[col])
            rec[f"{metric}_p{int(round(q * 100))}"] = H.quantile(merged, q)
        out.append(rec)
    return pd.DataFrame(out)


@dataclass(frozen=True)
class Requirement:
    """A requirement vector for one front: SLO name L, Q floor, latency quantile column and an
    optional latency cap (seconds)."""
    slo: str
    q_min: float
    latency: str = "ttft_p99"
    latency_max: Optional[float] = None

    @property
    def label(self) -> str:
        cap = f", {self.latency}≤{self.latency_max:g}s" if self.latency_max is not None else ""
        return f"L={self.slo}, Q≥{self.q_min:g}, {self.latency}{cap}"


def front_family(pooled: pd.DataFrame, requirements: Iterable[Requirement], *, eps: float = 0.0) -> pd.DataFrame:
    """Long table: one block per requirement with columns J, Q, latency, feasible, pareto,
    requirement (label). Objectives are (J min, latency min, Q max); constraints Q ≥ q_min and
    latency ≤ latency_max."""
    blocks = []
    for r in requirements:
        t = pooled.copy()
        t["J"] = t[f"J__{r.slo}"]
        t["Q"] = t[f"Q__{r.slo}"]
        t["latency"] = t[r.latency]
        cons = {"Q": (">=", r.q_min)}
        if r.latency_max is not None:
            cons["latency"] = ("<=", r.latency_max)
        t = front(t, {"J": "min", "latency": "min", "Q": "max"}, cons, eps)
        t["requirement"] = r.label
        t["slo"] = r.slo
        t["q_min"] = r.q_min
        t["latency_metric"] = r.latency
        blocks.append(t)
    return pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()
