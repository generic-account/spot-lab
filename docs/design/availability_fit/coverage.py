"""Rev. 2: window coverage of one spot pool over the F1/F2 costed window [1 h, 13 h).

Pooled fit at h = 3 / 10 / 30, design trigger (independent keyed draw, n_ref = 4), durations
resampled from pooled T1 spells, and the monotone bracket construction of §3.3: openers are
decided by the scale-1 no_extend process; scale s stretches each opened window to s·d and the
stretched windows are unioned. Checks nesting coverage(0.5) ⊆ coverage(1) ⊆ coverage(2).
Usage: python -I coverage.py data/env/fit_pooled.json results/t1fit.json [reps]
"""
import json, sys
import numpy as np

fit = json.load(open(sys.argv[1]))["params"]
t1 = json.load(open(sys.argv[2]))["sets"]["pooled"]
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
samples = np.array(t1["samples_s"] + t1["censored_s"])
m, c = fit["severity"]["T"]["mean"], fit["severity"]["T"]["conc"]
piT, kap, tT = fit["pi_T"], fit["kappa"], fit["tau_T_s"]
tC = tT * (1 - piT) / piT
W0, W1, LEAD = 3600.0, 46800.0, 120.0


def union_len(iv, a, b):
    tot, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(iv):
        s, e = max(s, a), min(e, b)
        if e <= s:
            continue
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return tot + ((cur_e - cur_s) if cur_e is not None else 0.0)


rng = np.random.default_rng(5)
for h in (3, 10, 30):
    lamC = h / (86400 * m * ((1 - piT) + piT * kap)); lamT = kap * lamC
    cov = {0.5: [], 1.0: [], 2.0: []}; nwin = []; nested = True
    for _ in range(REPS):
        t, r, trig = 0.0, int(rng.random() < piT), []
        while t < W1 + 2 * 86400:  # run on past t_end so long windows are not cut at birth
            d = rng.exponential(tT if r else tC); b = t + d
            n = rng.poisson((lamT if r else lamC) * d)
            if n:
                ts = np.sort(rng.uniform(t, b, n)); f = rng.beta(m * c, (1 - m) * c, n)
                trig.extend(ts[rng.random(n) < 1 - (1 - f) ** 4])
            t, r = b, 1 - r
            if t > W1:
                break
        trig = [x for x in trig if x < W1]
        openers, end = [], -1.0
        for x in trig:
            if x >= end:
                d = samples[rng.integers(len(samples))]
                openers.append((x, d)); end = x + LEAD + d
        nwin.append(sum(1 for x, _ in openers if W0 <= x < W1))
        for s in cov:
            cov[s].append(union_len([(x, x + LEAD + s * d) for x, d in openers], W0, W1) / (W1 - W0))
        nested &= all(a <= b + 1e-12 for a, b in zip((cov[0.5][-1], cov[1.0][-1]), (cov[1.0][-1], cov[2.0][-1])))
    line = " | ".join(f"x{s}: median {np.median(v):.2f} [p10 {np.percentile(v,10):.2f}, p90 {np.percentile(v,90):.2f}] mean {np.mean(v):.2f}"
                      for s, v in cov.items())
    print(f"h={h:2d}: windows opened in costed window {np.mean(nwin):.1f} (P(0) {np.mean(np.array(nwin)==0):.2f}); coverage {line}; nested in every rep: {nested}")
