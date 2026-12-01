"""Reference (Python) sampler for the default environment model (arch.md §12.3).

Purpose: a statistical oracle for the Rust implementation, not a bit-exact twin.
Event ids follow the registered family key_hash(seed, ["ev", pool, U(n)]); the
regime path / arrivals / severities use a numpy PCG64 stream seeded from
key_hash(seed, ["envgen", pool]) (proposed family; not registered in schemas §0.5).

Pools get independent regime chains; common shocks (rho > 0) are not generated here.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tools.common.keyhash import key_hash  # noqa: E402
from tools.env.model import Model, Shape  # noqa: E402


def rng_for(seed: int, pool: str) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(key_hash(seed, ["envgen", pool])))


def sample_regime_path(model: Model, horizon_s: float, rng: np.random.Generator,
                       initial: Optional[int] = None) -> List[Tuple[float, float, int]]:
    """[(start, end, regime)] covering [0, horizon_s); initial regime ~ stationary."""
    q_ct, q_tc = model.switch_rates_per_s()
    r = initial if initial is not None else int(rng.random() < model.shape.pi_T)
    t = 0.0
    out = []
    while t < horizon_s:
        rate = q_ct if r == 0 else q_tc
        dur = rng.exponential(1.0 / rate) if rate > 0 else np.inf
        end = min(horizon_s, t + dur)
        out.append((t, end, r))
        t = end
        r = 1 - r
    return out


def sample_events(model: Model, horizon_s: float, rng: np.random.Generator
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (times, severities f, regimes) of pool events, sorted by time."""
    lam = model.lambdas_per_s()
    ts, fs, rs = [], [], []
    for start, end, r in sample_regime_path(model, horizon_s, rng):
        n = rng.poisson(lam[r] * (end - start))
        if n == 0:
            continue
        sev = model.severity(r)
        ts.append(rng.uniform(start, end, size=n))
        fs.append(rng.beta(sev.a, sev.b, size=n))
        rs.append(np.full(n, r, dtype=np.int8))
    if not ts:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int8)
    t = np.concatenate(ts)
    order = np.argsort(t, kind="stable")
    return t[order], np.concatenate(fs)[order], np.concatenate(rs)[order]


def generate_pool_events(model: Model, pools: Sequence[str], horizon_s: float, seed: int
                         ) -> List[dict]:
    """`env.pool_events.v2` rows for each pool (independent chains), sorted by (t_s, event_id)."""
    rows = []
    for pool in sorted(pools):
        t, f, _ = sample_events(model, horizon_s, rng_for(seed, pool))
        for n in range(len(t)):
            rows.append({
                "event_id": key_hash(seed, ["ev", pool, n]),
                "t_s": float(t[n]),
                "pool": pool,
                "severity": {"kind": "fraction", "value": float(f[n])},
                "unavailable_s": None,
                "shock_id": None,
            })
    rows.sort(key=lambda e: (e["t_s"], e["event_id"]))
    return rows


def simulate_bin_counts(model: Model, m_prev: Sequence[int], dt: float,
                        rng: np.random.Generator) -> np.ndarray:
    """Sample d_t for a trace-like fleet given the live count at each bin start.

    Each event in a bin hits each still-alive node w.p. f (sequential thinning);
    the regime path is sampled continuously, so switches within a bin are exact.
    """
    n_bins = len(m_prev)
    t, f, _ = sample_events(model, n_bins * dt, rng)
    d = np.zeros(n_bins, dtype=np.int64)
    if len(t) == 0:
        return d
    b = np.minimum((t // dt).astype(np.int64), n_bins - 1)
    alive = np.asarray(m_prev, dtype=np.int64).copy()
    for k in range(len(t)):
        i = b[k]
        if alive[i] > 0:
            hit = rng.binomial(alive[i], f[k])
            alive[i] -= hit
            d[i] += hit
    return d


def sample_fleet_losses(model: Model, n_ref: int, horizon_s: float, rng: np.random.Generator
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """Loss-generating events for a fully exposed fleet of n_ref, sampled directly.

    Exact thinning: events with >= 1 victim arrive at rate lambda_r * (1 - psi_r(n_ref)),
    and victims k ~ BetaBinomial(n_ref, a_r, b_r) conditioned on k >= 1.  Avoids sampling
    the (possibly huge number of) zero-victim events when the mean severity is small.
    Returns (times, victims), sorted by time.
    """
    from tools.env.model import betabinom_pmf

    lam = model.lambdas_per_s()
    cond = []
    for r in (0, 1):
        sev = model.severity(r)
        pk = np.array([betabinom_pmf(k, n_ref, sev.a, sev.b) for k in range(1, n_ref + 1)])
        p_hit = 1.0 - sev.psi(n_ref)
        cond.append((lam[r] * p_hit, pk / pk.sum()))
    ts, vs = [], []
    for start, end, r in sample_regime_path(model, horizon_s, rng):
        rate, pk = cond[r]
        n = rng.poisson(rate * (end - start))
        if n:
            ts.append(rng.uniform(start, end, size=n))
            vs.append(rng.choice(np.arange(1, n_ref + 1), size=n, p=pk))
    if not ts:
        return np.zeros(0), np.zeros(0, dtype=np.int64)
    t = np.concatenate(ts)
    o = np.argsort(t, kind="stable")
    return t[o], np.concatenate(vs)[o]


def simulate_bins_emission(model: Model, m_prev: Sequence[int], dt: float,
                           rng: np.random.Generator, m_max: int = 4) -> np.ndarray:
    """Sample d_t | m_{t-1} under exactly the likelihood's model (regime held per bin)."""
    E = model.emission_table(m_max, dt)
    P = model.transition(dt)
    m_prev = np.asarray(m_prev, dtype=np.int64)
    n = len(m_prev)
    u = rng.random(n)
    reg = np.empty(n, dtype=np.int64)
    r = int(rng.random() < model.shape.pi_T)
    for i in range(n):
        reg[i] = r
        r = 1 if u[i] < P[r][1] else 0
    cdf = {}
    for rr in (0, 1):
        for m in range(1, m_max + 1):
            cdf[(rr, m)] = np.cumsum(E[rr][m])
    d = np.zeros(n, dtype=np.int64)
    v = rng.random(n)
    for (rr, m), c in cdf.items():
        sel = (reg == rr) & (m_prev == m)
        if sel.any():
            d[sel] = np.minimum(np.searchsorted(c, v[sel] * c[-1], side="right"), m)
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit", help="env.fit.v2 JSON to take shape (and h) from")
    ap.add_argument("--h", type=float, help="hazard per instance-day (overrides fit)")
    ap.add_argument("--pool", action="append", required=True)
    ap.add_argument("--horizon-days", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    with open(a.fit) as fh:
        fit = json.load(fh)
    h = a.h if a.h is not None else fit["h_estimate_per_instance_day"]
    model = Model(h, Shape.from_params(fit["params"]))
    rows = generate_pool_events(model, a.pool, a.horizon_days * 86400.0, a.seed)
    with open(a.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    print(f"{a.out}: {len(rows)} events")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
