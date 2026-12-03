"""Rev. 2 WP-V1-style predictive check (environment only; no SpotLab run).

Usage: .venvs/tools/bin/python -I docs/design/availability_fit/predcheck.py data t1fit.json [reps]

Per AZ: regime_compound_k2 at the AZ's own fit (data/env/fit_<az>.json, its own h), a 4-node
fleet, windows with no_extend, durations resampled from T1 spells (own-AZ or pooled, x scale),
observed at 300 s ticks with the same spell / episode code as the trace. Trigger modes:
  coupled: a window opens when an event kills >= 1 live node of this fleet (the trace's own
           conditioning; possible only because the fleet *is* the reference fleet);
  design:  the rev-2 rule, an independent keyed draw v < 1 - (1 - f)^4.
Losses outside a window come back after L0 = 150 s (relaunch latency inside one tick); losses
inside a window come back at its end (T1 already includes the collector's relaunch latency).
Regime clock runs on real time (SpotLab), whereas the fit excised m = 0 bins: a known mismatch.

Rev. 3 scope of evidence (Codex G0-r2 majors): this is an in-sample consistency check (the same
traces supply hazard fit and durations), at scale 1 only, on five marginal statistics. It cannot
validate the trigger rule ("coupled" here couples to *live* simulated nodes, not the rejected
virtual-slot rule) or the physical overlap mechanism. The `union` arm is a flawed prototype (a
later window does not delay launches already queued for the old end; a launch due after L0 ignores
a newer window) and is kept only for reproducibility, not as evidence.
"""
import json, sys, os
import numpy as np

DATA, T1 = sys.argv[1], sys.argv[2]
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 200
GAP, L0, TARGET = 300.0, 150.0, 4
t1 = json.load(open(T1))["sets"]


def spell_samples(x, full_only):
    """T1 spells in seconds (censored included at their elapsed length)."""
    full = np.nonzero(x >= TARGET)[0]
    if len(full) == 0:
        return []
    s = int(full[0]); out = []; i = s + 1; n = len(x)
    while i < n:
        if x[i] < x[i - 1]:
            ok = (x[i - 1] >= TARGET) or not full_only
            j = i + 1
            while j < n and x[j] <= x[j - 1]:
                j += 1
            if ok:
                out.append((min(j, n - 1) - i) * GAP)
            i = j
        else:
            i += 1
    return out


TR = {az: np.array(json.load(open(f"{DATA}/raw/skypilot-repo/preemption/4-node/aws-08-03-2023/{az}_v100_1.json"))["data"])
      for az in ("us-east-1f", "us-east-2a", "us-west-2c")}
SETS = {}
for fo, tag in ((False, "all"), (True, "full")):
    for az, x in TR.items():
        SETS[f"{az}|{tag}"] = np.array(spell_samples(x, fo))
    SETS[f"pooled|{tag}"] = np.concatenate([SETS[f"{az}|{tag}"] for az in TR])
OBS_DAYS = {"us-east-1f": 12.7, "us-east-2a": 17.8, "us-west-2c": 17.8}


def trace_stats(x):
    full = np.nonzero(x >= TARGET)[0]
    if len(full) == 0:  # never at target: whole trace is below target, no spells
        return dict(below=1.0, zero=float(np.mean(x == 0)), ep_day=0.0, spells_day=0.0, spell_med=np.nan)
    s = int(full[0]); y = x[s:]
    n, i = len(y), 1
    spells, ep = [], 0
    while i < n:
        if y[i] < y[i - 1]:
            j = i + 1
            while j < n and y[j] <= y[j - 1]:
                j += 1
            if j < n:
                spells.append((j - i) * GAP)
            i = j
        else:
            i += 1
    for i in range(1, n):
        ep += (y[i] < TARGET) and (y[i - 1] >= TARGET)
    days = n * GAP / 86400
    return dict(below=float(np.mean(y < TARGET)), zero=float(np.mean(y == 0)), ep_day=ep / days,
                spells_day=len(spells) / days, spell_med=float(np.median(spells)) if spells else np.nan)


def sim_rep(rng, fit, h, days, samples, scale, mode):
    p = fit["params"]; m = p["severity"]["T"]["mean"]; c = p["severity"]["T"]["conc"]
    piT, kap, tT = p["pi_T"], p["kappa"], p["tau_T_s"]
    tC = tT * (1 - piT) / piT
    lamC = h / (86400 * m * ((1 - piT) + piT * kap)); lamT = kap * lamC
    H = days * 86400
    # regime path
    t, r = 0.0, int(rng.random() < piT); segs = []
    while t < H:
        d = rng.exponential(tT if r else tC); segs.append((t, min(H, t + d), r)); t += d; r = 1 - r
    ts, fs = [], []
    for a, b, r in segs:
        n = rng.poisson((lamT if r else lamC) * (b - a))
        if n:
            ts.append(rng.uniform(a, b, n)); fs.append(rng.beta(m * c, (1 - m) * c, n))
    if not ts:
        return np.full(int(H // GAP), TARGET)
    ts = np.concatenate(ts); fs = np.concatenate(fs); o = np.argsort(ts); ts, fs = ts[o], fs[o]
    hit = rng.random((len(ts), TARGET)) < fs[:, None]
    trig = rng.random(len(ts)) < 1 - (1 - fs) ** 4
    rel = hit.any(1) | (trig if mode in ("design", "union") else False)
    ts, hit, trig, fs = ts[rel], hit[rel], trig[rel], fs[rel]
    back = np.zeros(TARGET)                # time each slot is live again (<= t: live)
    wend = -1.0
    down = []
    for t, hrow, tg in zip(ts, hit, trig):
        live = back <= t
        killed = hrow & live
        if mode == "union":
            if tg:  # every trigger draws its own window; windows union (extend to the latest end)
                wend = max(wend, t + scale * samples[rng.integers(len(samples))])
        else:
            opens = (t >= wend) and ((killed.any()) if mode == "coupled" else tg)
            if opens:
                wend = t + scale * samples[rng.integers(len(samples))]
        for s in np.nonzero(killed)[0]:
            b = wend if t < wend else t + L0
            down.append((t, b)); back[s] = b
    nt = int(H // GAP)
    diff = np.zeros(nt + 1)
    for a, b in down:
        si, ei = int(np.ceil(a / GAP)), min(nt, int(np.ceil(b / GAP)))
        if ei > si:
            diff[si] -= 1; diff[ei] += 1
    return TARGET + np.cumsum(diff[:nt])


def band(v):
    v = np.array([x for x in v if np.isfinite(x)])
    return f"{np.median(v):.2f} [{np.percentile(v,5):.2f}, {np.percentile(v,95):.2f}]"


out = {}
for az, days in OBS_DAYS.items():
    fit = json.load(open(f"{DATA}/env/fit_{az}.json"))
    h = fit["h_estimate_per_instance_day"]
    x = np.array(json.load(open(f"{DATA}/raw/skypilot-repo/preemption/4-node/aws-08-03-2023/{az}_v100_1.json"))["data"])
    obs = trace_stats(x)
    print(f"\n{az} (h={h:.2f}) observed: below={obs['below']:.2f} zero={obs['zero']:.2f} ep/day={obs['ep_day']:.2f} "
          f"spells/day={obs['spells_day']:.2f} spell_med={obs['spell_med']:.0f}s")
    out[az] = {"observed": obs}
    for src in (f"{az}|full", "pooled|full", f"{az}|all", "pooled|all"):
        samples = SETS[src]
        for mode in (("coupled", "design", "union") if src.endswith("|all") else ("coupled", "design")):
            rng = np.random.default_rng(11)
            st = [trace_stats(sim_rep(rng, fit, h, days, samples, 1.0, mode)) for _ in range(REPS)]
            agg = {k: [s[k] for s in st] for k in st[0]}
            inband = {k: bool(np.percentile([v for v in agg[k] if np.isfinite(v)], 5) <= obs[k] <=
                              np.percentile([v for v in agg[k] if np.isfinite(v)], 95)) for k in obs}
            out[az][f"{src}|{mode}"] = {k: [float(np.median([v for v in agg[k] if np.isfinite(v)])),
                                            float(np.percentile([v for v in agg[k] if np.isfinite(v)], 5)),
                                            float(np.percentile([v for v in agg[k] if np.isfinite(v)], 95))] for k in agg}
            out[az][f"{src}|{mode}"]["in_band"] = inband
            print(f"  {src:18s} {mode:7s} below {band(agg['below'])} zero {band(agg['zero'])} "
                  f"ep/day {band(agg['ep_day'])} spells/day {band(agg['spells_day'])} spell_med {band(agg['spell_med'])} "
                  f"| in 5-95%: {sum(inband.values())}/{len(inband)}")
json.dump(out, open(os.path.join(os.path.dirname(T1), "predcheck.json"), "w"), indent=1)
