"""Regenerate env_crosscheck.json: Python reference statistics for the Rust RegimeCompound
cross-check (spotlab-core/tests/env.rs::python_crosscheck).

For each case, R replications of tools/env/generator.py::generate_pool_events (one pool,
independent chain, no common shock) are summarised with tools/env/stats.py (reference fleet
n_ref, binomial victim fast path): per-instance hazard, B (+-120 s), Fano (1 h) and the share of
loss-generating events with k = 1, 2, 3, >= 4 victims.

Run from the repo root with the tools venv:
    .venvs/tools/bin/python spotlab-core/tests/fixtures/env/gen_crosscheck.py
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from tools.env.generator import generate_pool_events  # noqa: E402
from tools.env.model import Model, Shape  # noqa: E402
from tools.env.stats import reference_fleet_stats  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
DAY = 86400.0
POOL = "p3.2xlarge|us-east-2a|spot"
N_REF = 16
R = 20

fit_2a = json.loads((HERE / "fit_us-east-2a.json").read_text())["params"]
CASES = [
    {"name": "fit_us-east-2a", "h": 2.3, "horizon_days": 200.0, "shape": fit_2a},
    {"name": "moderate", "h": 5.0, "horizon_days": 200.0,
     "shape": {"pi_T": 0.1, "kappa": 8.0, "tau_T_s": 21600.0,
               "severity": {"C": {"mean": 0.3, "conc": 4.0}, "T": {"mean": 0.5, "conc": 2.0}}}},
    {"name": "pooled_like", "h": 8.0, "horizon_days": 100.0,
     "shape": {"pi_T": 0.0988529, "kappa": 746.47, "tau_T_s": 1099.23,
               "severity": {"C": {"mean": 0.01, "conc": 1.595}, "T": {"mean": 0.01, "conc": 1.595}}}},
]


def shares(rates):
    tot = sum(rates.values())
    out = [0.0, 0.0, 0.0, 0.0]
    for k, r in rates.items():
        out[min(int(k), 4) - 1] += r / tot if tot > 0 else 0.0
    return out


def main():
    out = {"schema": "spotlab.env_crosscheck.v1", "pool": POOL, "n_ref": N_REF, "reps": R,
           "B_window_s": 120.0, "fano_window_s": 3600.0, "cases": []}
    for c in CASES:
        model = Model(c["h"], Shape.from_params(c["shape"]))
        horizon = c["horizon_days"] * DAY
        reps = {"h": [], "B": [], "fano": [], "share_k": []}
        for seed in range(R):
            ev = generate_pool_events(model, [POOL], horizon, seed)
            s = reference_fleet_stats(ev, N_REF, horizon, rng=np.random.Generator(np.random.PCG64(10_000 + seed)))
            reps["h"].append(s["hazard_per_instance_day"])
            reps["B"].append(s["B"])
            reps["fano"].append(s["fano"])
            reps["share_k"].append(shares({int(k): v for k, v in s["cluster_rate_per_day"].items()}))
        out["cases"].append({"name": c["name"], "h": c["h"], "horizon_days": c["horizon_days"],
                             "shape": c["shape"], "analytic_h": model.stationary_hazard_per_day(),
                             "python": reps})
        print(c["name"], {k: float(np.mean(v, axis=0).round(4).tolist() if k != "share_k" else 0)
                          for k, v in reps.items() if k != "share_k"},
              np.mean(reps["share_k"], axis=0).round(4).tolist())
    (HERE / "env_crosscheck.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
