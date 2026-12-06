"""Simulate SpotLab's default environment model as a trace collector would observe it.

Python oracle of the Rust `RegimeCompound` (spotlab-core/src/env/regime.rs) plus the
`Windowed` availability model (docs/design/availability.md §3.1-3.3), for statistics only:

* one shape for every pool (as in Rust), per-pool hazard h_p;
* per-pool idiosyncratic events on the pool's own C/T chain with h_idio = h_p - rho_p * h_M,
  or on one chain shared by every pool and the market (``chain="shared"``);
* market shocks on a market chain with h_M (default max h_p); pool p receives shock e iff
  V_e < rho_p; severity per pool (or shared per shock);
* fraction victims over a fixed fleet of N slots (each slot hit iff U < f);
* windows: an event triggers iff u < 1 - (1-f)^n_ref (n_ref = 4); a triggered event opens a
  window iff it is at or after the current opener's end (no_extend); duration d drawn from the
  T1 spell samples; ``shock_coupled`` shares the trigger/duration uniforms across the pools hit
  by one shock;
* a killed slot relaunches at the kill time, or at the window end if a window is open, and is
  live ``launch_delay_s`` later (150 s, as in availability_fit/predcheck.py).

Simplifications (labelled): kill time = event time (the 120 s notice shift is dropped); windows
start at the kill; uniforms come from numpy streams, not the registered key families (no CRN
with the Rust runs). Rates come from ``tools.env.model.Model``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from tools.env.model import Model, Shape

DAY = 86400.0


def regime_path(model: Model, t0: float, t1: float, rng: np.random.Generator):
    q_ct, q_tc = model.switch_rates_per_s()
    r = int(rng.random() < model.shape.pi_T)
    t = t0
    segs = []
    while t < t1:
        rate = q_ct if r == 0 else q_tc
        dur = rng.exponential(1.0 / rate) if rate > 0 else np.inf
        e = min(t1, t + dur)
        segs.append((t, e, r))
        t = e
        r = 1 - r
    return segs


def poisson_events(model: Model, segs, rng: np.random.Generator):
    """(times, severities, regimes), sorted by time."""
    lam = model.lambdas_per_s()
    ts, fs, rs = [], [], []
    for s, e, r in segs:
        n = rng.poisson(lam[r] * (e - s))
        if n:
            sev = model.severity(r)
            ts.append(rng.uniform(s, e, n))
            fs.append(rng.beta(sev.a, sev.b, n))
            rs.append(np.full(n, r, dtype=np.int8))
    if not ts:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int8)
    t = np.concatenate(ts)
    o = np.argsort(t)
    return t[o], np.concatenate(fs)[o], np.concatenate(rs)[o]


@dataclass
class SimConfig:
    shape: Shape
    h: Sequence[float]                 # per zone, fully-exposed per-instance hazard / day
    n_slots: int
    gap_s: float
    n_ticks: int
    rho_frac: float = 0.0              # rho_p = rho_frac * min(1, h_p / h_M)
    chain: str = "independent"         # or "shared"
    shock_sev_shared: bool = False
    market_h: Optional[float] = None
    t1_samples_s: Optional[np.ndarray] = None   # None: always available
    t1_scale: float = 1.0
    n_ref: int = 4
    shock_coupled: bool = False
    launch_delay_s: float = 150.0
    warmup_s: float = 2 * DAY


def simulate(cfg: SimConfig, seed: int) -> dict:
    """Returns counts M (zones x ticks), window indicator W (zones x ticks: zone unavailable at
    the tick), and exact lifetimes per zone (instances launched after the warm-up start)."""
    rng = np.random.default_rng(seed)
    nz = len(cfg.h)
    t0, t1 = -cfg.warmup_s, cfg.n_ticks * cfg.gap_s
    h_m = cfg.market_h if cfg.market_h is not None else max(cfg.h)
    rho = [cfg.rho_frac * (min(1.0, hp / h_m) if h_m > 0 else 0.0) for hp in cfg.h]

    shared_segs = regime_path(Model(1.0, cfg.shape), t0, t1, rng) if cfg.chain == "shared" else None

    # market shocks
    mk_t = np.zeros(0)
    mk_v = np.zeros(0)
    mk_f = np.zeros(0)
    mk_r = np.zeros(0, dtype=np.int8)
    mk_u_trig = mk_u_dur = np.zeros(0)
    if any(r > 0 for r in rho) and h_m > 0:
        mm = Model(h_m, cfg.shape)
        segs = shared_segs if shared_segs is not None else regime_path(mm, t0, t1, rng)
        mk_t, mk_f, mk_r = poisson_events(mm, segs, rng)
        mk_v = rng.random(len(mk_t))
        mk_u_trig = rng.random(len(mk_t))
        mk_u_dur = rng.random(len(mk_t))

    tick_t = np.arange(cfg.n_ticks) * cfg.gap_s
    M = np.zeros((nz, cfg.n_ticks), dtype=np.int64)
    W = np.zeros((nz, cfg.n_ticks), dtype=bool)
    lifetimes = []
    t1s = None
    if cfg.t1_samples_s is not None:
        t1s = np.sort(np.asarray(cfg.t1_samples_s, dtype=float)) * cfg.t1_scale

    for z in range(nz):
        h_idio = max(0.0, cfg.h[z] - rho[z] * h_m)
        mi = Model(h_idio, cfg.shape)
        segs = shared_segs if shared_segs is not None else regime_path(mi, t0, t1, rng)
        it, f_i, _ = (poisson_events(mi, segs, rng) if h_idio > 0
                       else (np.zeros(0), np.zeros(0), None))
        ut_i = rng.random(len(it))
        ud_i = rng.random(len(it))
        sel = mk_v < rho[z]
        st = mk_t[sel]
        if cfg.shock_sev_shared:
            sf = mk_f[sel]
        else:
            # per-pool severity: a fresh draw from the shock's (market-chain) regime
            sf = np.empty(len(st))
            for r in (0, 1):
                sr = mk_r[sel] == r
                sev = cfg.shape.sev_C if r == 0 else cfg.shape.sev_T
                sf[sr] = rng.beta(sev.a, sev.b, int(sr.sum()))
        if cfg.shock_coupled:
            sut, sud = mk_u_trig[sel], mk_u_dur[sel]
        else:
            sut, sud = rng.random(len(st)), rng.random(len(st))
        t = np.concatenate([it, st])
        f = np.concatenate([f_i, sf])
        ut = np.concatenate([ut_i, sut])
        ud = np.concatenate([ud_i, sud])
        o = np.argsort(t, kind="stable")
        t, f, ut, ud = t[o], f[o], ut[o], ud[o]
        c = rng.binomial(cfg.n_slots, f)
        trig = ut < 1.0 - (1.0 - f) ** cfg.n_ref
        keep = (c > 0) | (trig & (t1s is not None))
        t, f, ut, ud, c, trig = t[keep], f[keep], ut[keep], ud[keep], c[keep], trig[keep]

        ready = np.full(cfg.n_slots, t0)        # live from
        start = np.full(cfg.n_slots, np.nan)    # nan = present at warm-up start
        intervals = []                          # (live_from, live_to)
        win_end = -np.inf
        windows = []
        for k in range(len(t)):
            tk = t[k]
            if t1s is not None and trig[k] and tk >= win_end:
                d = t1s[min(int(ud[k] * len(t1s)), len(t1s) - 1)]
                win_end = tk + d
                windows.append((tk, win_end))
            if c[k] == 0:
                continue
            hit = rng.choice(cfg.n_slots, size=c[k], replace=False)
            for s in hit:
                if ready[s] <= tk:
                    intervals.append((ready[s], tk))
                    if not np.isnan(start[s]):
                        lifetimes.append((z, tk - start[s], True))
                    launch = win_end if win_end > tk else tk
                    ready[s] = launch + cfg.launch_delay_s
                    start[s] = ready[s]
        for s in range(cfg.n_slots):
            if ready[s] < t1:
                intervals.append((ready[s], np.inf))
                if not np.isnan(start[s]):
                    lifetimes.append((z, t1 - start[s], False))
        if intervals:
            a = np.array(intervals)
            M[z] = (np.searchsorted(np.sort(a[:, 0]), tick_t, side="right")
                    - np.searchsorted(np.sort(a[:, 1]), tick_t, side="right"))
        if windows:
            wa = np.array(windows)
            W[z] = (np.searchsorted(np.sort(wa[:, 0]), tick_t, side="right")
                    - np.searchsorted(np.sort(wa[:, 1]), tick_t, side="right")) > 0
    return {"M": M, "W": W, "lifetimes": lifetimes, "rho": rho, "h_market": h_m}


def loss_rate(M: np.ndarray, gap_s: float) -> np.ndarray:
    d = np.maximum(0, M[:, :-1] - M[:, 1:]).sum(axis=1)
    live = M[:, :-1].sum(axis=1) * gap_s / DAY
    return np.where(live > 0, d / np.maximum(live, 1e-12), np.nan)


def calibrate_h(cfg: SimConfig, target_rate: Sequence[float], seed: int, reps: int = 6,
                iters: int = 4) -> List[float]:
    """Per-zone h so the simulated net loss per live node-day matches the trace (fixed point
    h <- h * target / sim; monotone in practice)."""
    h = list(cfg.h)
    for it in range(iters):
        rates = []
        for r in range(reps):
            c = SimConfig(**{**cfg.__dict__, "h": h})
            rates.append(loss_rate(simulate(c, seed + 1000 * it + r)["M"], cfg.gap_s))
        sim = np.nanmean(np.array(rates), axis=0)
        h = [hp * (tr / s if s > 0 and np.isfinite(s) else 1.0) for hp, tr, s in zip(h, target_rate, sim)]
    return h
