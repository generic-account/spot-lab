"""Environment statistics for a reference fleet (arch.md §12.3, §6.4).

Reference fleet: n_ref instances in one pool, always full (instant replacement),
all exposed at every pool event.  Victims per event:

* fraction f: slot s is hit iff keyed_uniform(seed, ["victim", pool, "active:aggregated",
  U(s), U(event_id)]) < f (the registered victim key) -- or a numpy binomial when
  ``rng`` is given (fast path for long simulations);
* count d: min(d, n_ref);
* cap_to: not supported (depends on our fleet).

Statistics:

* per-instance hazard = losses / (n_ref * days);
* B = P(at least one other loss of the fleet within +-window_s | a loss);
* cluster sizes: rate per day of events with exactly k victims (k >= 1);
* Fano factor of fleet loss counts in windows of w = 3600 s.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from tools.common.keyhash import keyed_uniform

DAY = 86400.0


def victims_per_event(events: Sequence[dict], n_ref: int, seed: int = 0,
                      rng: Optional[np.random.Generator] = None,
                      key_ns: str = "active:aggregated") -> np.ndarray:
    out = np.zeros(len(events), dtype=np.int64)
    for i, e in enumerate(events):
        sev = e["severity"]
        kind, v = sev["kind"], sev["value"]
        if kind == "count":
            out[i] = min(int(v), n_ref)
        elif kind == "fraction":
            if rng is not None:
                out[i] = rng.binomial(n_ref, min(max(v, 0.0), 1.0))
            else:
                eid = int(e["event_id"])
                out[i] = sum(1 for s in range(n_ref)
                             if keyed_uniform(seed, ["victim", e["pool"], key_ns, s, eid]) < v)
        else:
            raise ValueError(f"severity kind {kind} unsupported for a reference fleet")
    return out


def burstiness_B(loss_times: np.ndarray, window_s: float = 120.0) -> float:
    """P(another loss within +-window_s | a loss); loss_times has one entry per loss."""
    t = np.sort(np.asarray(loss_times, dtype=float))
    if len(t) == 0:
        return float("nan")
    lo = np.searchsorted(t, t - window_s, side="left")
    hi = np.searchsorted(t, t + window_s, side="right")
    return float(np.mean((hi - lo - 1) >= 1))


def fano(loss_times: np.ndarray, duration_s: float, w_s: float = 3600.0) -> float:
    nwin = int(duration_s // w_s)
    if nwin < 2:
        return float("nan")
    t = np.asarray(loss_times, dtype=float)
    t = t[t < nwin * w_s]
    c = np.bincount((t // w_s).astype(np.int64), minlength=nwin)
    mu = c.mean()
    return float(c.var(ddof=1) / mu) if mu > 0 else float("nan")


def stats_from_victims(times: np.ndarray, victims: np.ndarray, n_ref: int, duration_s: float,
                       window_s: float = 120.0, w_s: float = 3600.0) -> Dict:
    times = np.asarray(times, dtype=float)
    victims = np.asarray(victims, dtype=np.int64)
    loss_times = np.repeat(times, victims)
    days = duration_s / DAY
    sizes = np.bincount(victims[victims > 0], minlength=n_ref + 1)
    return {
        "n_ref": n_ref,
        "duration_days": days,
        "losses": int(victims.sum()),
        "hazard_per_instance_day": float(victims.sum() / (n_ref * days)) if days > 0 else float("nan"),
        "B": burstiness_B(loss_times, window_s),
        "B_window_s": window_s,
        "fano": fano(loss_times, duration_s, w_s),
        "fano_window_s": w_s,
        "cluster_rate_per_day": {str(k): float(sizes[k] / days) for k in range(1, n_ref + 1) if sizes[k] > 0},
    }


def reference_fleet_stats(events: Sequence[dict], n_ref: int, duration_s: float, seed: int = 0,
                          rng: Optional[np.random.Generator] = None, window_s: float = 120.0,
                          w_s: float = 3600.0) -> Dict:
    v = victims_per_event(events, n_ref, seed=seed, rng=rng)
    t = np.array([e["t_s"] for e in events], dtype=float)
    return stats_from_victims(t, v, n_ref, duration_s, window_s, w_s)


def model_reference_stats(model, n_ref: int = 16, horizon_days: float = 2000.0, seed: int = 0,
                          window_s: float = 120.0, w_s: float = 3600.0) -> Dict:
    """Monte-Carlo B / Fano for the model plus analytic hazard and cluster rates."""
    from tools.env.generator import sample_fleet_losses

    rng = np.random.Generator(np.random.PCG64(seed))
    t, v = sample_fleet_losses(model, n_ref, horizon_days * DAY, rng)
    s = stats_from_victims(t, v, n_ref, horizon_days * DAY, window_s, w_s)
    rk = model.cluster_rates_per_day(n_ref)
    s["mc_horizon_days"] = horizon_days
    s["analytic_hazard_per_instance_day"] = model.stationary_hazard_per_day()
    s["analytic_cluster_rate_per_day"] = {str(k): rk[k] for k in range(1, n_ref + 1)}
    return s


# --------------------------------------------------------------------------------------
# trace-level coincidence vs independence
# --------------------------------------------------------------------------------------

def coincidence_vs_independence(bins: Sequence[tuple]) -> Dict:
    """Compare multi-loss 5-min bins against independent per-node losses.

    Independence: each exposed node is lost in a bin w.p. p = sum d / sum m (bins m>0).
    """
    bins = [(m, d) for m, d in bins if m > 0]
    sd = sum(d for _, d in bins)
    sm = sum(m for m, _ in bins)
    p = sd / sm if sm else 0.0
    obs_ge1 = sum(1 for _, d in bins if d >= 1)
    obs_ge2 = sum(1 for _, d in bins if d >= 2)
    exp_ge1 = sum(1 - (1 - p) ** m for m, _ in bins)
    exp_ge2 = sum(1 - (1 - p) ** m - m * p * (1 - p) ** (m - 1) for m, _ in bins)
    # losses that share a bin with another loss
    obs_shared = sum(d for _, d in bins if d >= 2)
    exp_shared = sum(m * p * (1 - (1 - p) ** (m - 1)) for m, _ in bins)
    # Poisson tail for the observed count of >=2 bins under independence
    from scipy.stats import poisson
    pval = float(poisson.sf(obs_ge2 - 1, exp_ge2)) if exp_ge2 > 0 else float("nan")
    return {
        "per_node_bin_loss_prob": p,
        "bins_with_loss": {"observed": obs_ge1, "expected_indep": exp_ge1},
        "bins_with_ge2": {"observed": obs_ge2, "expected_indep": exp_ge2, "poisson_p_upper": pval},
        "P_ge2_given_ge1": {"observed": obs_ge2 / obs_ge1 if obs_ge1 else float("nan"),
                             "indep": exp_ge2 / exp_ge1 if exp_ge1 else float("nan")},
        "frac_losses_sharing_bin": {"observed": obs_shared / sd if sd else float("nan"),
                                     "indep": exp_shared / sd if sd else float("nan")},
    }
