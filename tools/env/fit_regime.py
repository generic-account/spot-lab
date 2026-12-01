"""Fit the default environment model (arch.md §12.3) to 5-min node-count traces.

Output: `env.fit.v2` JSON (docs/schemas.md §2.2).  ``params`` for
model ``regime_compound_k2``::

    pi_T            stationary turbulent fraction
    kappa           lambda_T / lambda_C  (>= 1: T is the more eventful regime)
    tau_T_s         mean turbulent sojourn
    severity.{C,T}  Beta(mean, conc) of the per-event fraction f
    unavailable     {"dist": "none"} (no evidence-backed windows; see README)

h (per instance-day, fraction victim mapping, fully exposed fleet) is the scale;
lambda_C, lambda_T follow from h = sum_r pi_r lambda_r m_r.

Likelihood: P(d_t | m_{t-1}, regime) with compound events and Binomial thinning
(tools/env/model.py), forward algorithm, stationary start; bins with m_{t-1}=0
carry no event information but the regime chain keeps evolving through them.
d_t is the net count drop: a lower bound if relaunches within a bin are hidden.

Pooled fits share the shape across sources and give each source its own h
(``--pooled-h per_source``, default) or one shared h (``shared``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tools.env.model import (Model, Severity, Shape, bins_from_counts, loglik,  # noqa: E402
                             posterior_turbulent, run_length)

DAY = 86400.0
CHI2_95_HALF = 1.920729  # chi2(1).ppf(0.95) / 2
# Lower bound on the mean event severity. Below ~1/N_fleet events act as independent
# per-instance losses; the bound keeps the event rate lambda = h / m finite for samplers.
SEV_MEAN_MIN = 0.01


@dataclass
class Dataset:
    name: str
    counts: List[int]
    gap_s: float = 300.0
    m_max: int = 4
    m0_mode: str = "excise"

    def __post_init__(self):
        if self.m0_mode not in ("excise", "evolve"):
            raise ValueError("m0_mode must be excise or evolve")
        self.bins = bins_from_counts(self.counts)
        # bins the likelihood sees: m=0 bins are either dropped from the regime clock
        # ("excise": the chain runs on exposed time) or kept with emission 1 ("evolve")
        self.fit_bins = [b for b in self.bins if b[0] > 0] if self.m0_mode == "excise" else self.bins
        self.runs = run_length(self.fit_bins)

    @property
    def losses(self) -> int:
        return sum(d for _, d in self.bins)

    @property
    def exposure_days(self) -> float:
        return sum(m for m, _ in self.bins) * self.gap_s / DAY

    @property
    def raw_rate(self) -> float:
        return self.losses / self.exposure_days


def load_dataset(path: str, name: str, m0_mode: str = "excise") -> Dataset:
    with open(path) as f:
        obj = json.load(f)
    counts = [int(x) for x in obj["data"]]
    return Dataset(name, counts, float(obj["metadata"]["gap_seconds"]), max(counts), m0_mode)


# --------------------------------------------------------------------------------------
# parametrization
# --------------------------------------------------------------------------------------

def _logit(p):
    return math.log(p / (1 - p))


def _expit(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    e = math.exp(x)
    return e / (1 + e)


SHAPE_NAMES_SHARED = ["pi_T", "kappa", "tau_T_s", "sev_mean", "sev_conc"]
SHAPE_NAMES_SPLIT = ["pi_T", "kappa", "tau_T_s", "sevC_mean", "sevC_conc", "sevT_mean", "sevT_conc"]

# (to_internal, from_internal, clamp bounds on the natural scale)
TRANSFORMS = {
    "pi_T": (_logit, _expit, (1e-4, 0.999)),
    "kappa": (lambda k: math.log(k - 1.0), lambda x: 1.0 + math.exp(x), (1.0 + 1e-6, 1e5)),
    "tau_T_s": (math.log, math.exp, (60.0, 365 * DAY)),
    "sev_mean": (_logit, _expit, (SEV_MEAN_MIN, 1 - 1e-4)),
    "sev_conc": (math.log, math.exp, (1e-3, 1e5)),
    "h": (math.log, math.exp, (1e-6, 1e4)),
}
for _p in ("sevC_mean", "sevT_mean"):
    TRANSFORMS[_p] = TRANSFORMS["sev_mean"]
for _p in ("sevC_conc", "sevT_conc"):
    TRANSFORMS[_p] = TRANSFORMS["sev_conc"]


def _clamp_internal(name, x):
    to, frm, (lo, hi) = TRANSFORMS[name]
    lo_i, hi_i = to(lo), to(hi)
    return min(max(x, lo_i), hi_i)


class Problem:
    """Negative log-likelihood over (shape, h_1..h_S) with some coordinates fixed."""

    def __init__(self, datasets: Sequence[Dataset], split_severity: bool = False,
                 pooled_h: str = "per_source"):
        self.datasets = list(datasets)
        self.split = split_severity
        self.shape_names = SHAPE_NAMES_SPLIT if split_severity else SHAPE_NAMES_SHARED
        n_h = len(self.datasets) if pooled_h == "per_source" else 1
        self.h_names = ["h"] if n_h == 1 else [f"h:{d.name}" for d in self.datasets]
        self.names = self.shape_names + self.h_names

    def _tr(self, name):
        return TRANSFORMS["h" if name.startswith("h") else name]

    def to_internal(self, nat: Dict[str, float]) -> np.ndarray:
        return np.array([self._tr(n)[0](nat[n]) for n in self.names])

    def to_natural(self, x: Sequence[float]) -> Dict[str, float]:
        out = {}
        for n, v in zip(self.names, x):
            v = _clamp_internal("h" if n.startswith("h") else n, v)
            out[n] = self._tr(n)[1](v)
        return out

    def shape_of(self, nat: Dict[str, float]) -> Shape:
        if self.split:
            sc = Severity(nat["sevC_mean"], nat["sevC_conc"])
            st = Severity(nat["sevT_mean"], nat["sevT_conc"])
        else:
            sc = st = Severity(nat["sev_mean"], nat["sev_conc"])
        return Shape(nat["pi_T"], nat["kappa"], nat["tau_T_s"], sc, st)

    def models(self, nat: Dict[str, float]) -> List[Model]:
        sh = self.shape_of(nat)
        if len(self.h_names) == 1:
            return [Model(nat["h"], sh) for _ in self.datasets]
        return [Model(nat[f"h:{d.name}"], sh) for d in self.datasets]

    def loglik_nat(self, nat: Dict[str, float]) -> float:
        tot = 0.0
        for ds, m in zip(self.datasets, self.models(nat)):
            tot += loglik(m, ds.runs, ds.gap_s, ds.m_max)
        return tot

    def nll(self, x, fixed: Optional[Dict[int, float]] = None, free_idx=None) -> float:
        full = np.array(self._full(x, fixed, free_idx), dtype=float)
        ll = self.loglik_nat(self.to_natural(full))
        return -ll if math.isfinite(ll) else 1e12

    def _full(self, x, fixed, free_idx):
        if not fixed:
            return list(x)
        full = [0.0] * len(self.names)
        for i, v in fixed.items():
            full[i] = v
        for j, i in enumerate(free_idx):
            full[i] = x[j]
        return full


def _optimize(prob: Problem, x0: np.ndarray, fixed: Optional[Dict[int, float]] = None,
              maxiter: int = 3000, polish: bool = True) -> Tuple[np.ndarray, float]:
    free_idx = [i for i in range(len(prob.names)) if not fixed or i not in fixed]
    bounds = []
    for i in free_idx:
        n = prob.names[i]
        to, _, (lo, hi) = TRANSFORMS["h" if n.startswith("h") else n]
        bounds.append((to(lo), to(hi)))
    y0 = np.array([min(max(x0[i], b[0]), b[1]) for i, b in zip(free_idx, bounds)])
    f = lambda y: prob.nll(y, fixed, free_idx)  # noqa: E731
    best = None
    y = y0
    for _ in range(3 if polish else 1):  # L-BFGS-B (numeric gradient) + Nelder-Mead polish
        r = minimize(f, y, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": maxiter, "eps": 1e-6})
        if polish:
            r2 = minimize(f, r.x, method="Nelder-Mead", bounds=bounds,
                          options={"maxiter": 400, "xatol": 1e-4, "fatol": 1e-6, "adaptive": True})
            if r2.fun < r.fun:
                r = r2
        if best is None or r.fun < best.fun - 1e-6:
            best = r
            y = r.x
        else:
            break
    full = np.array(prob._full(best.x, fixed, free_idx))
    return full, -best.fun


def default_starts(prob: Problem) -> List[Dict[str, float]]:
    rate = sum(d.losses for d in prob.datasets) / max(sum(d.exposure_days for d in prob.datasets), 1e-9)
    starts = []
    for pi_T, kappa, tau in [(0.1, 10.0, 6 * 3600.0), (0.3, 4.0, 86400.0), (0.03, 50.0, 3600.0),
                             (0.2, 20.0, 4 * 3600.0)]:
        for sev_m, sev_c in [(0.4, 2.0), (0.3, 0.5)]:
            nat = {"pi_T": pi_T, "kappa": kappa, "tau_T_s": tau}
            if prob.split:
                nat.update(sevC_mean=sev_m, sevC_conc=sev_c, sevT_mean=sev_m, sevT_conc=sev_c)
            else:
                nat.update(sev_mean=sev_m, sev_conc=sev_c)
            for hn, ds in zip(prob.h_names, prob.datasets if len(prob.h_names) > 1 else [None]):
                nat[hn] = (ds.raw_rate if ds is not None else rate) * 1.2 + 1e-3
            starts.append(nat)
    return starts


def fit_mle(prob: Problem, starts: Optional[List[Dict[str, float]]] = None):
    best = None
    for nat in (starts or default_starts(prob)):
        x, ll = _optimize(prob, prob.to_internal(nat))
        if best is None or ll > best[1]:
            best = (x, ll)
    return best


# --------------------------------------------------------------------------------------
# profile likelihood
# --------------------------------------------------------------------------------------

PROFILE_GRIDS = {
    "pi_T": np.concatenate([np.geomspace(2e-3, 0.5, 12), [0.7, 0.9]]),
    "kappa": np.geomspace(1.05, 3e3, 14),
    "tau_T_s": np.geomspace(600.0, 20 * DAY, 14),
    "sev_mean": np.array([0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]),
    "sev_conc": np.geomspace(0.05, 300.0, 14),
}


def profile(prob: Problem, x_hat: np.ndarray, ll_hat: float, name: str,
            grid: Optional[Sequence[float]] = None) -> Dict:
    idx = prob.names.index(name)
    tr = TRANSFORMS["h" if name.startswith("h") else name]
    nat_hat = prob.to_natural(x_hat)[name]
    if grid is None:
        if name.startswith("h"):
            grid = nat_hat * np.geomspace(0.3, 3.0, 13)
        else:
            grid = PROFILE_GRIDS[name]
    grid = sorted(set([float(g) for g in grid] + [nat_hat]))
    # walk outward from the MLE so warm starts stay close
    i0 = grid.index(nat_hat)
    pl = {nat_hat: ll_hat}
    for direction in (range(i0 + 1, len(grid)), range(i0 - 1, -1, -1)):
        x = x_hat.copy()
        for i in direction:
            v = grid[i]
            fixed = {idx: tr[0](v)}
            x[idx] = tr[0](v)
            x, ll = _optimize(prob, x, fixed, maxiter=500, polish=False)
            # second start from the MLE's other coordinates guards against a bad warm start
            x2 = x_hat.copy()
            x2[idx] = tr[0](v)
            x2, ll2 = _optimize(prob, x2, fixed, maxiter=500, polish=False)
            if ll2 > ll:
                x, ll = x2, ll2
            pl[v] = max(ll, pl.get(v, -math.inf))
        print(f"  profile {name}: done direction", file=sys.stderr, flush=True)
    pts = sorted(pl.items())
    vals = [p for p, _ in pts]
    lls = [l for _, l in pts]
    thr = ll_hat - CHI2_95_HALF

    def crossing(rng_idx):
        prev = i0
        for i in rng_idx:
            if lls[i] < thr:
                # linear interpolation on the internal scale
                a, b = tr[0](vals[prev]), tr[0](vals[i])
                la, lb = lls[prev], lls[i]
                t = (la - thr) / (la - lb) if la != lb else 0.5
                return tr[1](a + t * (b - a)), False
            prev = i
        return vals[rng_idx[-1]] if len(rng_idx) else vals[i0], True

    i0 = vals.index(nat_hat)
    hi, hi_open = crossing(list(range(i0 + 1, len(vals))))
    lo, lo_open = crossing(list(range(i0 - 1, -1, -1)))
    return {
        "mle": nat_hat, "lo": lo, "hi": hi, "level": 0.95,
        "lo_at_grid_edge": lo_open, "hi_at_grid_edge": hi_open,
        "profile": [[v, l - ll_hat] for v, l in pts],
    }


# --------------------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------------------

def single_regime_fit(prob: Problem) -> Tuple[Dict[str, float], float]:
    """kappa -> 1 limit (pi_T, tau_T irrelevant): compound Poisson with Beta severity."""
    idx_k = prob.names.index("kappa")
    idx_p = prob.names.index("pi_T")
    idx_t = prob.names.index("tau_T_s")
    best = None
    for nat in default_starts(prob)[:4]:
        nat = dict(nat, kappa=1.0 + 1e-6, pi_T=0.5, tau_T_s=3600.0)
        x0 = prob.to_internal(nat)
        fixed = {idx_k: x0[idx_k], idx_p: x0[idx_p], idx_t: x0[idx_t]}
        x, ll = _optimize(prob, x0, fixed)
        if best is None or ll > best[1]:
            best = (x, ll)
    return prob.to_natural(best[0]), best[1]


def build_fit_json(prob: Problem, x_hat: np.ndarray, ll_hat: float, *, fitted_on: List[str],
                   profiles: Dict[str, Dict], extra: Dict) -> Dict:
    nat = prob.to_natural(x_hat)
    sh = prob.shape_of(nat)
    params = sh.to_params()
    params["unavailable"] = {"dist": "none", "samples_s": []}
    if len(prob.h_names) == 1:
        h = nat["h"]
    else:
        # exposure-weighted mean of per-source h (reported; each source's h in diagnostics)
        w = [d.exposure_days for d in prob.datasets]
        h = sum(nat[n] * wi for n, wi in zip(prob.h_names, w)) / sum(w)
    m0 = Model(h, sh)
    lam = m0.lambdas_per_s()
    q_ct, q_tc = m0.switch_rates_per_s()
    out = {
        "schema": "env.fit.v2",
        "model": "regime_compound_k2",
        "fitted_on": fitted_on,
        "params": params,
        "h_estimate_per_instance_day": h,
        "profile_ci": profiles,
        "loglik": ll_hat,
        "notes": ("net-count lower bound: d_t = max(0, m_{t-1} - m_t); relaunches within a bin are "
                  "not logged by the collector, so h is a lower bound. Exposure = live nodes at bin "
                  "start; bins with m=0 carry no event information and are "
                  + ("excised from the regime clock (h, pi_T, tau_T refer to exposed time)"
                     if prob.datasets[0].m0_mode == "excise" else
                     "kept with emission 1 while the regime chain evolves (biased upward if m=0 "
                     "periods are turbulence/unavailability)")
                  + ". Shape weakly identified (see diagnostics.identifiability)."),
        "diagnostics": {
            "derived_at_h_estimate": {
                "lambda_C_per_day": lam[0] * DAY, "lambda_T_per_day": lam[1] * DAY,
                "q_CT_per_day": q_ct * DAY, "q_TC_per_day": q_tc * DAY,
                "mean_regime_cycle_days": m0.mean_cycle_s() / DAY,
            },
            "h_by_source": {n: nat[n] for n in prob.h_names},
            "n_params": len(prob.names),
            "severity_mode": "split" if prob.split else "shared",
            "m0_mode": prob.datasets[0].m0_mode,
            **extra,
        },
    }
    return out


def run_fit(datasets: List[Dataset], *, split: bool, pooled_h: str, do_profiles: bool,
            stats_seed: int = 0) -> Dict:
    from tools.env import stats

    prob = Problem(datasets, split_severity=split, pooled_h=pooled_h)
    x_hat, ll_hat = fit_mle(prob)
    profiles = {}
    if do_profiles:
        for name in prob.shape_names:
            profiles[name] = profile(prob, x_hat, ll_hat, name)
        if len(prob.h_names) == 1:
            profiles["h"] = profile(prob, x_hat, ll_hat, "h")
    nat1, ll1 = single_regime_fit(prob)
    nat = prob.to_natural(x_hat)
    extra = {
        "lrt_vs_single_regime": {
            "loglik_single_regime": ll1, "delta_2ll": 2 * (ll_hat - ll1),
            "note": "boundary test (kappa=1 makes pi_T, tau_T unidentified); chi2 reference "
                    "is not valid, use as a descriptive statistic",
            "single_regime_severity": {k: v for k, v in nat1.items() if k.startswith("sev")},
            "single_regime_h": {k: v for k, v in nat1.items() if k.startswith("h")},
        },
        "data": [{"source": d.name, "bins": len(d.bins), "losses": d.losses,
                  "exposure_node_days": d.exposure_days, "raw_rate_per_live_node_day": d.raw_rate,
                  "bins_with_m0": sum(1 for m, _ in d.bins if m == 0)} for d in datasets],
        "coincidence_vs_independence": {d.name: stats.coincidence_vs_independence(d.bins)
                                        for d in datasets},
        "below_target_episodes_s": {d.name: episodes(d.counts, d.m_max, d.gap_s) for d in datasets},
        "zero_episodes_s": {d.name: episodes(d.counts, 1, d.gap_s) for d in datasets},
    }
    out = build_fit_json(prob, x_hat, ll_hat, fitted_on=[d.name for d in datasets],
                         profiles=profiles, extra=extra)
    m = Model(out["h_estimate_per_instance_day"], prob.shape_of(nat))
    out["diagnostics"]["reference_stats_N16"] = stats.model_reference_stats(m, 16, 2000.0, seed=stats_seed)
    out["diagnostics"]["reference_stats_N4"] = stats.model_reference_stats(m, 4, 2000.0, seed=stats_seed)
    # posterior turbulent occupancy (descriptive)
    occ = {}
    for d, mod in zip(datasets, prob.models(nat)):
        post = posterior_turbulent(mod, d.fit_bins, d.gap_s, d.m_max)
        occ[d.name] = float(np.mean(post))
    out["diagnostics"]["posterior_mean_P_T"] = occ
    out["diagnostics"]["identifiability"] = identifiability_notes(out)
    return out


def episodes(counts: Sequence[int], below: int, gap_s: float) -> List[float]:
    """Durations (tick-resolution) of maximal runs with count < below.

    Candidate unavailability samples; NOT used as params.unavailable (see README)."""
    out, i, n = [], 0, len(counts)
    while i < n:
        if counts[i] < below:
            j = i
            while j < n and counts[j] < below:
                j += 1
            out.append((j - i) * gap_s)
            i = j
        else:
            i += 1
    return out


def identifiability_notes(fit: Dict) -> List[str]:
    notes = [
        "Within a 5-min bin only lambda_r*(1-E[(1-f)^k]), k=1..4, enters the likelihood: h and "
        "the first 4 binomial moments of f are identified; mean and concentration of f trade "
        "off against the event rate (many small events vs. few large ones).",
        "Regime parameters (pi_T, kappa, tau_T) are identified only through clustering of loss "
        "bins across time; kappa -> 1 makes pi_T and tau_T unidentified.",
        "Bins with m=0 are informative-missing: the fleet is at 0 mostly after bursts (relaunch "
        "failing). Letting the regime chain evolve through them (m0_mode=evolve) parks turbulent "
        "time there for free and inflates pi_T and h (self-simulation over-predicts losses 2-3x); "
        "the default m0_mode=excise runs the chain on exposed time only.",
    ]
    for k, v in fit.get("profile_ci", {}).items():
        if v.get("lo_at_grid_edge") or v.get("hi_at_grid_edge"):
            notes.append(f"{k}: 95% profile interval reaches the grid edge "
                         f"({'lower' if v['lo_at_grid_edge'] else ''}"
                         f"{' ' if v['lo_at_grid_edge'] and v['hi_at_grid_edge'] else ''}"
                         f"{'upper' if v['hi_at_grid_edge'] else ''}) -> effectively unbounded there.")
    return notes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", action="append", required=True,
                    help="NAME=path.json (SkyPilot format); repeat for a pooled fit")
    ap.add_argument("--split-severity", action="store_true")
    ap.add_argument("--pooled-h", choices=["per_source", "shared"], default="per_source")
    ap.add_argument("--no-profiles", action="store_true")
    ap.add_argument("--m0", choices=["excise", "evolve"], default="excise",
                    help="m=0 bins: excise from the regime clock (default) or let the chain evolve")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ds = []
    for spec in a.trace:
        name, path = spec.split("=", 1)
        ds.append(load_dataset(path, name, a.m0))
    out = run_fit(ds, split=a.split_severity, pooled_h=a.pooled_h, do_profiles=not a.no_profiles)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    p = out["params"]
    print(f"{a.out}: h={out['h_estimate_per_instance_day']:.3f}/inst-day pi_T={p['pi_T']:.3g} "
          f"kappa={p['kappa']:.3g} tau_T={p['tau_T_s'] / 3600:.3g}h "
          f"sev={p['severity']['T']} ll={out['loglik']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
