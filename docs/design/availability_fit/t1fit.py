"""Rev. 3 fit: T1 spells = time to observed net recovery (first net drop -> first net count increase).

Usage: .venvs/tools/bin/python -I docs/design/availability_fit/t1fit.py data/raw/skypilot-repo [out.json]

Spell definition (T1), identical to the simulated window rule `no_extend`:
  a spell opens at a tick with a net drop while no spell is open; it closes at the first later
  tick with a net count increase (the first observed net recovery). Drops inside the spell do not open
  or extend anything: their effect is already inside the measured spell length.
  Spells still open at the trace end are right-censored. The initial ramp (before the first
  tick at target) is excluded; a trace that never reaches target yields no spells.

Likelihood. The kill phase is uniform in the drop bin (t_{i-1}, t_i] and independent of the
delay D; the spell closes at the first tick j with a net count increase. With K = j - i,
P(K = k | D = d) = tent(d/Δ - k), so
P(K = k) = G(k+1) - 2 G(k) + G(k-1), G(x) = ∫_0^{xΔ} F(u) du / Δ (exact, sums to 1 over k >= 0).
K = 0 (relaunch in the same bin) is masked by net counting, so the likelihood is truncated to
K >= 1. Censored spell with k ticks elapsed: P(K > k) / P(K >= 1).
G is evaluated with the analytic lognormal partial integral (rev. 3; rev. 2's 64-panel trapezoid
over [0, x] was too coarse for the second differences and biased sigma upward, Codex G0-r2 C1):
  int_0^T F(u) du = T Phi(z) - exp(mu + sigma^2/2) Phi(z - sigma),  z = (ln T - mu) / sigma.
Empirical median / mean CIs: 4,000 nonparametric bootstrap resamples of spells.
Also: verification of the E1 claims of the adversarial review (C1, M1).
"""
import json, sys, glob, os
import numpy as np
from scipy import stats
from scipy.optimize import minimize

ROOT = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else None
rng = np.random.default_rng(7)


def load(p):
    d = json.load(open(p))
    return np.array(d["data"]), float(d["metadata"]["gap_seconds"])


def start_index(x, target):
    full = np.nonzero(x >= target)[0]
    return None if len(full) == 0 else int(full[0])


def t1_spells(x, target):
    """[(k_ticks, censored, n_drops_in_spell, start_full)]"""
    s = start_index(x, target)
    if s is None:
        return []
    out, i, n = [], s + 1, len(x)
    while i < n:
        if x[i] < x[i - 1]:
            start_full = x[i - 1] >= target
            j, drops = i + 1, 1
            while j < n and x[j] <= x[j - 1]:
                drops += x[j] < x[j - 1]
                j += 1
            if j == n:
                out.append((n - 1 - i, True, drops, start_full)); break
            out.append((j - i, False, drops, start_full)); i = j
        else:
            i += 1
    return out


def e1_episodes(x, target):
    """[(k_ticks, n_drops, n_increases, relapse, first_increase_k)] (review C1/M1 checks)"""
    s = start_index(x, target)
    if s is None:
        return []
    out, i, n = [], s + 1, len(x)
    while i < n:
        if x[i] < target and x[i - 1] >= target:
            j = i
            while j < n and x[j] < target:
                j += 1
            if j == n:
                break
            seg = x[i - 1:j + 1]
            d = np.diff(seg)
            inc = np.nonzero(d > 0)[0]
            relapse = bool(len(inc) and (d[inc[0] + 1:] < 0).any())
            out.append((j - i, int((d < 0).sum()), int(len(inc)), relapse, int(inc[0]) if len(inc) else j - i))
            i = j
        else:
            i += 1
    return out


def G(x, mu, sg, gap):
    """int_0^{x gap} F(u) du / gap for array x >= 0 (lognormal F), analytic."""
    T = np.asarray(x, float) * gap
    out = np.zeros_like(T)
    pos = T > 0
    z = (np.log(T[pos]) - mu) / sg
    out[pos] = T[pos] * stats.norm.cdf(z) - np.exp(mu + sg * sg / 2) * stats.norm.cdf(z - sg)
    return out / gap


def pk(k, mu, sg, gap):
    k = np.asarray(k, float)
    return G(k + 1, mu, sg, gap) - 2 * G(k, mu, sg, gap) + G(np.maximum(k - 1, 0), mu, sg, gap) * (k >= 1)


def nll(theta, ks, cens, gap):
    mu, sg = theta
    if not (0.05 < sg < 5):
        return 1e18
    p1 = 1 - pk(np.array([0.0]), mu, sg, gap)[0]          # P(K >= 1)
    ko, kc = ks[~cens], ks[cens]
    ll = np.sum(np.log(np.maximum(pk(ko, mu, sg, gap), 1e-300)))
    if len(kc):
        # P(K > k) = 1 - sum_{m<=k} P(m) = 1 - (G(k+1) - G(k))   (telescoping of the tent mass)
        surv = 1 - (G(kc + 1, mu, sg, gap) - G(kc, mu, sg, gap))
        ll += np.sum(np.log(np.maximum(surv, 1e-300)))
    return -(ll - len(ks) * np.log(max(p1, 1e-300)))


def fit(ks, cens, gap):
    best = None
    for m0 in (6.5, 7.3, 8.0):
        r = minimize(nll, [m0, 1.2], args=(ks, cens, gap), method="Nelder-Mead",
                     options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 2000})
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def km_median(ks, cens, gap):
    """Kaplan-Meier median (s) on the tick grid."""
    t = np.unique(ks)
    s = 1.0
    for v in sorted(t):
        at_risk = np.sum(ks >= v); ev = np.sum((ks == v) & ~cens)
        if at_risk:
            s *= 1 - ev / at_risk
        if s <= 0.5:
            return v * gap
    return float("inf")


def describe(name, sp, gap, nboot=1000, nemp=4000):
    ks = np.array([s[0] for s in sp], float); cens = np.array([s[1] for s in sp])
    mu, sg = fit(ks, cens, gap)
    bs = []  # nonparametric bootstrap: resample spell records, refit the parametric model
    for _ in range(nboot):
        ix = rng.integers(0, len(ks), len(ks))
        bs.append(fit(ks[ix], cens[ix], gap))
    bs = np.array(bs)
    ln = stats.lognorm(sg, scale=np.exp(mu))
    comp = ks[~cens] * gap; allv = ks * gap      # completed only / censored at elapsed (lower bound)
    eb = rng.integers(0, len(allv), (nemp, len(allv)))
    ebc = rng.integers(0, len(comp), (nemp, len(comp)))
    ci = lambda v: [float(q) for q in np.percentile(v, [2.5, 97.5])]
    rec = dict(n=int(len(ks)), censored=int(cens.sum()), mu=float(mu), sigma=float(sg),
               ln_median_s=float(ln.median()), ln_mean_s=float(ln.mean()), ln_p90_s=float(ln.ppf(0.9)),
               ln_p_gt_13h=float(ln.sf(13 * 3600)),
               km_median_s=float(km_median(ks, cens, gap)),
               emp_median_s=float(np.median(allv)), emp_median_ci_s=ci(np.median(allv[eb], axis=1)),
               emp_mean_completed_s=float(comp.mean()), emp_mean_completed_ci_s=ci(comp[ebc].mean(axis=1)),
               emp_mean_with_censored_s=float(allv.mean()), emp_mean_with_censored_ci_s=ci(allv[eb].mean(axis=1)),
               emp_p90_s=float(np.quantile(allv, 0.9)), emp_max_s=float(allv.max()),
               emp_p_gt_13h=float(np.mean(allv > 13 * 3600)), emp_p_le_5min=float(np.mean(allv <= 300)),
               mu_ci=ci(bs[:, 0]), sigma_ci=ci(bs[:, 1]),
               ln_median_ci_s=[float(np.exp(v)) for v in np.percentile(bs[:, 0], [2.5, 97.5])],
               ln_mean_ci_s=ci(np.exp(bs[:, 0] + bs[:, 1] ** 2 / 2)),
               samples_s=[float(k * gap) for k, c in zip(ks, cens) if not c],
               censored_s=[float(k * gap) for k, c in zip(ks, cens) if c])
    r = rec
    print(f"{name:28s} n={r['n']:3d} cens={r['censored']} | LN mu={mu:.3f} [{r['mu_ci'][0]:.2f},{r['mu_ci'][1]:.2f}] "
          f"sigma={sg:.3f} [{r['sigma_ci'][0]:.2f},{r['sigma_ci'][1]:.2f}] med={r['ln_median_s']:.0f} mean={r['ln_mean_s']:.0f} "
          f"[{r['ln_mean_ci_s'][0]:.0f},{r['ln_mean_ci_s'][1]:.0f}] p90={r['ln_p90_s']:.0f} P>13h={r['ln_p_gt_13h']:.3f} | "
          f"emp med={r['emp_median_s']:.0f} [{r['emp_median_ci_s'][0]:.0f},{r['emp_median_ci_s'][1]:.0f}] "
          f"mean(compl)={r['emp_mean_completed_s']:.0f} [{r['emp_mean_completed_ci_s'][0]:.0f},{r['emp_mean_completed_ci_s'][1]:.0f}] "
          f"mean(+cens)={r['emp_mean_with_censored_s']:.0f} [{r['emp_mean_with_censored_ci_s'][0]:.0f},{r['emp_mean_with_censored_ci_s'][1]:.0f}] "
          f"p90={r['emp_p90_s']:.0f} max={r['emp_max_s']:.0f} P>13h={r['emp_p_gt_13h']:.3f} P<=5min={r['emp_p_le_5min']:.3f} KM med={r['km_median_s']:.0f}")
    return rec


res = {"definition": "T1 spell: first drop with no spell open -> first count increase", "sets": {}, "checks": {}}

print("=== Review checks on E1 (C1, M1) ===")
allE = []
for p in sorted(glob.glob(f"{ROOT}/preemption/4-node/*/*.json")):
    az = os.path.basename(p).split("_")[0]
    x, gap = load(p)
    e = e1_episodes(x, 4)
    allE += [(az,) + t for t in e]
    k = np.array([t[0] for t in e]) * gap; nd = np.array([t[1] for t in e])
    print(f"{az}: E1 1-drop median {np.median(k[nd == 1])/60:.0f} min (n={int((nd==1).sum())}), >=2-drop median {np.median(k[nd >= 2])/60:.0f} min (n={int((nd>=2).sum())})")
k = np.array([t[1] for t in allE]) * 300.0; nd = np.array([t[2] for t in allE]); ninc = np.array([t[3] for t in allE])
rel = np.array([t[4] for t in allE]); fi = np.array([t[5] for t in allE]) * 300.0
rho = stats.spearmanr(k, nd)
print(f"pooled Spearman(E1, n_drops) = {rho.correlation:.3f} p={rho.pvalue:.2g}; 1-drop med {np.median(k[nd==1]):.0f} mean {k[nd==1].mean():.0f} (n={(nd==1).sum()}); "
      f">=2 med {np.median(k[nd>=2]):.0f} mean {k[nd>=2].mean():.0f} (n={(nd>=2).sum()}), MWU p={stats.mannwhitneyu(k[nd==1], k[nd>=2]).pvalue:.2g}")
print(f">1 increase: {(ninc>1).sum()}/{len(k)}; relapse: {rel.sum()}/{len(k)}; relapse among 10 longest: {rel[np.argsort(k)[-10:]].sum()}")
print(f"E1 mean {k.mean():.0f} p90 {np.quantile(k,.9):.0f} med {np.median(k):.0f} | first-increase-in-episode mean {fi.mean():.0f} p90 {np.quantile(fi,.9):.0f} med {np.median(fi):.0f}")
im = int(np.argmax(k)); print(f"longest E1 {k[im]/3600:.2f} h ({allE[im][0]}): first increase at {fi[im]/3600:.2f} h, increases {ninc[im]}, drops {nd[im]}")
res["checks"]["e1_vs_drops"] = dict(spearman=float(rho.correlation), p=float(rho.pvalue),
                                    one_drop_median_s=float(np.median(k[nd == 1])), multi_drop_median_s=float(np.median(k[nd >= 2])))
res["checks"]["e1_relapse"] = dict(n=int(len(k)), multi_increase=int((ninc > 1).sum()), relapse=int(rel.sum()),
                                   e1_mean_s=float(k.mean()), first_increase_mean_s=float(fi.mean()))

print("\n=== T1 spells, 4-node preemption trace (300 s) ===")
pool_sp = []
per = {}
for p in sorted(glob.glob(f"{ROOT}/preemption/4-node/*/*.json")):
    az = os.path.basename(p).split("_")[0]
    x, gap = load(p)
    sp = t1_spells(x, 4)
    per[az] = sp; pool_sp += sp
    res["sets"][f"skypilot:{az}"] = describe(f"skypilot:{az}", sp, gap)
res["sets"]["pooled"] = describe("pooled (4-node)", pool_sp, 300.0)

# drop-count and start-state dependence of T1 (completed spells only)
ks = np.array([s[0] for s in pool_sp if not s[1]]) * 300.0
nd = np.array([s[2] for s in pool_sp if not s[1]]); sf = np.array([s[3] for s in pool_sp if not s[1]])
r2 = stats.spearmanr(ks, nd)
print(f"T1 vs drops-in-spell: Spearman {r2.correlation:.3f} p={r2.pvalue:.2g}; 1-drop med {np.median(ks[nd==1]):.0f} (n={(nd==1).sum()}) vs >=2 med {np.median(ks[nd>=2]):.0f} (n={(nd>=2).sum()})")
print(f"T1 start full med {np.median(ks[sf]):.0f} (n={sf.sum()}) vs depleted med {np.median(ks[~sf]):.0f} (n={(~sf).sum()}), MWU p={stats.mannwhitneyu(ks[sf], ks[~sf]).pvalue:.2g}")
res["checks"]["t1_vs_drops"] = dict(spearman=float(r2.correlation), p=float(r2.pvalue))
groups = [np.array([s[0] for s in per[a] if not s[1]]) for a in per]
kw = stats.kruskal(*groups).pvalue
print(f"Kruskal-Wallis T1 across AZs p={kw:.2g}")
res["checks"]["kw_p"] = float(kw)
for az in per:
    own = np.array([s[0] for s in per[az] if not s[1]]); oth = np.concatenate([[s[0] for s in per[a] if not s[1]] for a in per if a != az])
    print(f"  LOAO {az}: held-out med {np.median(own)*300:.0f} vs others {np.median(oth)*300:.0f}, MWU p={stats.mannwhitneyu(own, oth).pvalue:.2g}")

print("\n=== Corroboration: 1-node preemption traces (T1 = zero-run) ===")
sp32 = []
for p in sorted(glob.glob(f"{ROOT}/preemption/1-node/aws-04-22-2023/*.json")):
    x, gap = load(p)
    sp32 += t1_spells(x, 1)
res["sets"]["corroboration:skypilot_1node_2023-04_v100"] = describe("1-node V100 (32 s)", sp32, 32.0)

if OUT:
    json.dump(res, open(OUT, "w"), indent=1)
    print("wrote", OUT)
