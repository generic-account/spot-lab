"""Leave-one-AZ-out predictive check for the default environment model.

For each held-out AZ: fit the shape on the other AZs (pooled, per-source h), then
simulate the held-out AZ's 4-node fleet *conditional on its observed exposure*
(the live count m_{t-1} at each bin start) and compare count statistics.

Prediction variants:
  transfer    h = exposure-weighted training h (shape and scale transferred)
  shape_only  shape transferred; h refit on the held-out AZ with shape fixed
  indep       null: independent per-node losses at the held-out raw rate

With m0_mode=excise (default) the held-out series is the exposed bins only (m>0),
matching the likelihood's clock; "hourly" statistics then use 12 exposed bins.
Two simulation modes:
  conditional  on the observed exposure path m_{t-1}: a simulated burst can kill up to
               m_{t-1} in consecutive bins although in reality the fleet would be depleted
               (biased upward for bursty models);
  dynamic      losses deplete the fleet; missing nodes return per bin w.p. q (empirical
               collector relaunch rate) and zero runs restart from the empirical restart
               count (zero runs are excised, matching the likelihood clock).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Sequence

import numpy as np
from scipy.optimize import minimize_scalar

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tools.env.fit_regime import Dataset, Problem, fit_mle, load_dataset  # noqa: E402
from tools.env.generator import simulate_bins_emission  # noqa: E402
from tools.env.model import Model, loglik  # noqa: E402

BINS_PER_H = 12


def count_stats(d: np.ndarray, m: np.ndarray) -> Dict[str, float]:
    d = np.asarray(d)
    exp = m > 0
    tot = int(d.sum())
    nh = len(d) // BINS_PER_H
    hourly = d[: nh * BINS_PER_H].reshape(nh, BINS_PER_H).sum(1)
    # "B at 5-min resolution": another loss in the same or an adjacent bin
    nb = np.zeros_like(d)
    nb[1:] += d[:-1]
    nb[:-1] += d[1:]
    other = (d - 1).clip(min=0) + nb
    b5 = float((d * (other > 0)).sum() / tot) if tot else float("nan")
    return {
        "losses": tot,
        "loss_bins": int((d > 0).sum()),
        "bins_ge2": int((d >= 2).sum()),
        "frac_losses_in_multi_bins": float(d[d >= 2].sum() / tot) if tot else float("nan"),
        "fano_1h": float(hourly.var(ddof=1) / hourly.mean()) if hourly.mean() > 0 else float("nan"),
        "max_hourly": int(hourly.max()) if nh else 0,
        "B_adjacent_bins": b5,
        "exposed_node_days": float(np.asarray(m).sum() * 300.0 / 86400.0),
        "loss_rate_per_exposed_node_day": float(tot / (np.asarray(m).sum() * 300.0 / 86400.0))
        if np.asarray(m).sum() else float("nan"),
        "exposed_bins": int(exp.sum()),
    }


def simulate(model_or_p, m_prev: np.ndarray, n_sims: int, rng: np.random.Generator) -> List[Dict]:
    """Conditional on the observed exposure path (fresh losses do not deplete the fleet)."""
    out = []
    for _ in range(n_sims):
        if isinstance(model_or_p, float):
            d = rng.binomial(m_prev, model_or_p)
        else:
            d = simulate_bins_emission(model_or_p, m_prev, 300.0, rng)
        out.append(count_stats(d, m_prev))
    return out


def relaunch_protocol(ds: Dataset) -> Dict:
    """Empirical relaunch model of the collector, from the full (unexcised) series.

    q: per-bin probability that a missing node is back by the next tick (bins with m_{t-1} > 0);
    restart_pmf: distribution of the count at the first tick after a run of zeros.
    """
    c = ds.counts
    inc = miss = 0
    for i in range(1, len(c)):
        if c[i - 1] > 0:
            d = max(0, c[i - 1] - c[i])
            inc += max(0, c[i] - c[i - 1])
            miss += ds.m_max - c[i - 1] + d
    restarts = [c[i] for i in range(1, len(c)) if c[i - 1] == 0 and c[i] > 0]
    pmf = np.bincount(restarts, minlength=ds.m_max + 1).astype(float) if restarts else np.eye(ds.m_max + 1)[-1]
    return {"q": inc / miss if miss else 1.0, "restart_pmf": (pmf / pmf.sum()).tolist()}


def simulate_dynamic(model_or_p, n_bins: int, m0: int, proto: Dict, n_sims: int,
                     rng: np.random.Generator, m_max: int = 4) -> List[Dict]:
    """Fleet with depletion and empirical relaunch, on the exposed-time clock (zero runs excised)."""
    q = proto["q"]
    pmf = np.asarray(proto["restart_pmf"])
    if not isinstance(model_or_p, float):
        E = model_or_p.emission_table(m_max, 300.0)
        P = model_or_p.transition(300.0)
        cdf = [[np.cumsum(E[r][m]) for m in range(m_max + 1)] for r in (0, 1)]
    out = []
    for _ in range(n_sims):
        m = m0
        r = int(rng.random() < model_or_p.shape.pi_T) if not isinstance(model_or_p, float) else 0
        ms = np.empty(n_bins, dtype=np.int64)
        ds_ = np.empty(n_bins, dtype=np.int64)
        u = rng.random((n_bins, 3))
        for i in range(n_bins):
            ms[i] = m
            if isinstance(model_or_p, float):
                d = rng.binomial(m, model_or_p)
            else:
                c = cdf[r][m]
                d = min(int(np.searchsorted(c, u[i, 0] * c[-1], side="right")), m)
                r = 1 if u[i, 1] < P[r][1] else 0
            ds_[i] = d
            pre = m - d
            m = pre + rng.binomial(m_max - pre, q)
            if m == 0:
                m = int(rng.choice(len(pmf), p=pmf))
                if m == 0:
                    m = m_max
        out.append(count_stats(ds_, ms))
    return out


def summarize(obs: Dict, sims: List[Dict]) -> Dict:
    res = {}
    for k, v in obs.items():
        if k == "exposed_bins":
            continue
        arr = np.array([s[k] for s in sims], dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            continue
        res[k] = {
            "observed": v,
            "sim_mean": float(arr.mean()),
            "sim_q05": float(np.quantile(arr, 0.05)),
            "sim_q95": float(np.quantile(arr, 0.95)),
            "p_sim_ge_obs": float(np.mean(arr >= v)),
        }
    return res


def refit_h(model: Model, ds: Dataset) -> float:
    f = lambda lh: -loglik(Model(math.exp(lh), model.shape), ds.runs, ds.gap_s, ds.m_max)  # noqa
    r = minimize_scalar(f, bounds=(math.log(1e-3), math.log(1e3)), method="bounded",
                        options={"xatol": 1e-4})
    return math.exp(r.x)


def run(datasets: List[Dataset], n_sims: int = 300, seed: int = 0, split: bool = False) -> Dict:
    out = {}
    for k, held in enumerate(datasets):
        train = [d for d in datasets if d is not held]
        prob = Problem(train, split_severity=split, pooled_h="per_source")
        x, ll = fit_mle(prob)
        nat = prob.to_natural(x)
        shape = prob.shape_of(nat)
        w = [d.exposure_days for d in train]
        h_tr = sum(nat[f"h:{d.name}"] * wi for d, wi in zip(train, w)) / sum(w)
        h_sh = refit_h(Model(h_tr, shape), held)
        m_prev = np.array([m for m, _ in held.fit_bins], dtype=np.int64)
        d_obs = np.array([d for _, d in held.fit_bins], dtype=np.int64)
        obs = count_stats(d_obs, m_prev)
        rng = np.random.default_rng(seed + 1000 * k)
        p_ind = held.losses / max(int(m_prev.sum()), 1)
        proto = relaunch_protocol(held)
        nb, m_start = len(m_prev), int(m_prev[0]) if len(m_prev) else held.m_max
        dyn = lambda mp: simulate_dynamic(mp, nb, m_start, proto, n_sims, rng, held.m_max)  # noqa
        out[held.name] = {
            "trained_on": [d.name for d in train],
            "m0_mode": held.m0_mode,
            "train_params": shape.to_params(),
            "train_h_by_source": {d.name: nat[f"h:{d.name}"] for d in train},
            "h_transfer": h_tr,
            "h_shape_only_refit": h_sh,
            "observed": obs,
            "transfer": summarize(obs, simulate(Model(h_tr, shape), m_prev, n_sims, rng)),
            "shape_only": summarize(obs, simulate(Model(h_sh, shape), m_prev, n_sims, rng)),
            "indep": summarize(obs, simulate(float(p_ind), m_prev, n_sims, rng)),
            "relaunch_protocol": proto,
            "dynamic": {
                "transfer": summarize(obs, dyn(Model(h_tr, shape))),
                "shape_only": summarize(obs, dyn(Model(h_sh, shape))),
                "indep": summarize(obs, dyn(float(p_ind))),
            },
            "heldout_loglik": {
                "transfer": loglik(Model(h_tr, shape), held.runs, held.gap_s, held.m_max),
                "shape_only": loglik(Model(h_sh, shape), held.runs, held.gap_s, held.m_max),
            },
        }
    return out


def run_insample(datasets: List[Dataset], fit_paths: Sequence[str], n_sims: int = 200,
                 seed: int = 7) -> Dict:
    """Simulate each AZ from its own fit (env.fit.v2) in both modes."""
    from tools.env.model import Shape

    out = {}
    rng = np.random.default_rng(seed)
    for ds, fp in zip(datasets, fit_paths):
        with open(fp) as f:
            j = json.load(f)
        m = Model(j["h_estimate_per_instance_day"], Shape.from_params(j["params"]))
        mp = np.array([a for a, _ in ds.fit_bins], dtype=np.int64)
        obs = count_stats(np.array([b for _, b in ds.fit_bins], dtype=np.int64), mp)
        pr = relaunch_protocol(ds)
        out[ds.name] = {"fit": os.path.basename(fp),
                        "conditional": summarize(obs, simulate(m, mp, n_sims, rng)),
                        "dynamic": summarize(obs, simulate_dynamic(m, len(mp), int(mp[0]), pr, n_sims, rng,
                                                                   ds.m_max))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", action="append", required=True, help="NAME=path.json")
    ap.add_argument("--n-sims", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--m0", choices=["excise", "evolve"], default="excise")
    ap.add_argument("--insample-fit", action="append",
                    help="env.fit.v2 per --trace (same order): run the in-sample check instead of LOAO")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ds = [load_dataset(p, n, a.m0) for n, p in (s.split("=", 1) for s in a.trace)]
    if a.insample_fit:
        res = run_insample(ds, a.insample_fit, a.n_sims)
        with open(a.out, "w") as f:
            json.dump({"schema": "env.predictive_check.v1", "kind": "in-sample (own-AZ fit)",
                       "results": res}, f, indent=2)
            f.write("\n")
        return 0
    res = run(ds, a.n_sims, a.seed)
    with open(a.out, "w") as f:
        json.dump({"schema": "env.predictive_check.v1", "results": res}, f, indent=2)
        f.write("\n")
    for name, r in res.items():
        print(name, "h_transfer=%.3g h_refit=%.3g" % (r["h_transfer"], r["h_shape_only_refit"]))
        for var in ("transfer", "shape_only", "indep"):
            s = r[var]
            print("  %-10s " % var + " ".join(
                f"{k}={v['observed']:.3g}[{v['sim_q05']:.3g},{v['sim_q95']:.3g}]" for k, v in s.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
