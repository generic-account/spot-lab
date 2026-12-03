"""Overlap-rule check: predict deficit-episode length from per-drop delays (bootstrap from the
pooled per-drop delay sample E2) under three rules, compare with observed episodes.
Also: drop-size effect pooled; time-fraction below target per AZ."""
import json, sys, glob, os
import numpy as np
from scipy import stats

ROOT = sys.argv[1]
rng = np.random.default_rng(1)
GAP = 300
traces = {}
for p in sorted(glob.glob(f"{ROOT}/preemption/4-node/*/*.json")):
    traces[os.path.basename(p).split("_")[0]] = np.array(json.load(open(p))["data"])


def e2_samples(x):
    out, sizes, starts_full = [], [], []
    f = int(np.argmax(x >= 4))
    for i in range(f + 1, len(x)):
        d = x[i - 1] - x[i]
        if d > 0:
            j = i + 1
            while j < len(x) and x[j] <= x[j - 1]:
                j += 1
            if j < len(x):
                out.append((j - i) * GAP); sizes.append(d); starts_full.append(x[i - 1] == 4)
    return out, sizes, starts_full


E2, S, F = [], [], []
for az, x in traces.items():
    a, b, c = e2_samples(x); E2 += a; S += b; F += c
E2, S, F = map(np.array, (E2, S, F))
print("pooled E2 n=%d; drop=1 med %.0f (n=%d) vs drop>=2 med %.0f (n=%d), MWU p=%.3g" % (
    len(E2), np.median(E2[S == 1]), (S == 1).sum(), np.median(E2[S >= 2]), (S >= 2).sum(),
    stats.mannwhitneyu(E2[S == 1], E2[S >= 2]).pvalue))
print("from-full med %.0f (n=%d) vs from-depleted med %.0f (n=%d), MWU p=%.3g" % (
    np.median(E2[F]), F.sum(), np.median(E2[~F]), (~F).sum(), stats.mannwhitneyu(E2[F], E2[~F]).pvalue))

for az, x in traces.items():
    f = int(np.argmax(x >= 4)); y = x[f:]
    print(f"{az}: frac time below 4 = {np.mean(y < 4):.2f}, at 0 = {np.mean(y == 0):.2f}, days={len(y)*GAP/86400:.1f}")

# episodes with drop ticks
obs, preds = [], {"union": [], "first": [], "restart": []}
for az, x in traces.items():
    n = len(x); i = int(np.argmax(x >= 4)) + 1
    while i < n:
        if x[i] < 4 and x[i - 1] >= 4:
            j = i
            while j < n and x[j] < 4:
                j += 1
            if j == n:
                break
            drops = [k for k in range(i, j) if x[k] < x[k - 1]]
            obs.append((j - i) * GAP)
            for _ in range(20):
                d = rng.choice(E2, len(drops))
                t = (np.array(drops) - i) * GAP
                preds["union"].append(np.max(t + d))
                preds["first"].append(d[0])
                preds["restart"].append(t[-1] + d[-1])
            i = j
        else:
            i += 1
obs = np.array(obs)
q = [25, 50, 75, 90]
print("observed E1 n=%d" % len(obs), np.percentile(obs, q), "mean %.0f" % obs.mean())
for k, v in preds.items():
    v = np.array(v)
    print(f"pred {k:8s}", np.percentile(v, q), "mean %.0f" % v.mean(), "KS p=%.3g" % stats.ks_2samp(obs, v).pvalue)

# tail weight: share of total below-target time from episodes > 6 h
print("E2 share of mass from samples > 6h: %.2f; P(>6h)=%.3f; P(>13h)=%.3f" % (
    E2[E2 > 21600].sum() / E2.sum(), np.mean(E2 > 21600), np.mean(E2 > 46800)))
# lognormal MLE with interval-censoring on the tick grid: d in [(k-1)*300, (k+1)*300)
k = E2 / GAP
def nll(th):
    mu, s = th
    if s <= 0: return 1e18
    lo = np.maximum(k - 1, 1e-9) * GAP; hi = (k + 1) * GAP
    p = stats.lognorm.cdf(hi, s, scale=np.exp(mu)) - stats.lognorm.cdf(lo, s, scale=np.exp(mu))
    return -np.sum(np.log(np.maximum(p, 1e-300)))
from scipy.optimize import minimize
r = minimize(nll, [7.5, 1.3], method="Nelder-Mead")
mu, s = r.x
print("interval-censored lognormal (pooled E2): mu=%.3f sigma=%.3f median=%.0f s mean=%.0f s" % (mu, s, np.exp(mu), np.exp(mu + s * s / 2)))
# bootstrap CI for mu, sigma
bs = []
for _ in range(300):
    kk = rng.choice(k, len(k))
    def nll2(th, kk=kk):
        mu, s = th
        if s <= 0: return 1e18
        lo = np.maximum(kk - 1, 1e-9) * GAP; hi = (kk + 1) * GAP
        p = stats.lognorm.cdf(hi, s, scale=np.exp(mu)) - stats.lognorm.cdf(lo, s, scale=np.exp(mu))
        return -np.sum(np.log(np.maximum(p, 1e-300)))
    bs.append(minimize(nll2, r.x, method="Nelder-Mead").x)
bs = np.array(bs)
print("bootstrap 95%% mu [%.2f, %.2f] (median s [%.0f, %.0f]); sigma [%.2f, %.2f]" % (
    *np.percentile(bs[:, 0], [2.5, 97.5]), *np.exp(np.percentile(bs[:, 0], [2.5, 97.5])), *np.percentile(bs[:, 1], [2.5, 97.5])))
# GOF of lognormal vs empirical quantiles
for qq in [0.1, 0.25, 0.5, 0.75, 0.9, 0.97]:
    print(f"  q{qq}: emp {np.quantile(E2, qq):.0f}  lognorm {stats.lognorm.ppf(qq, s, scale=np.exp(mu)):.0f}")
# per-AZ lognormal
for az, x in traces.items():
    a, _, _ = e2_samples(x); kk = np.array(a) / GAP
    def nll3(th, kk=kk):
        mu, s = th
        if s <= 0: return 1e18
        lo = np.maximum(kk - 1, 1e-9) * GAP; hi = (kk + 1) * GAP
        p = stats.lognorm.cdf(hi, s, scale=np.exp(mu)) - stats.lognorm.cdf(lo, s, scale=np.exp(mu))
        return -np.sum(np.log(np.maximum(p, 1e-300)))
    rr = minimize(nll3, [7.5, 1.3], method="Nelder-Mead").x
    print(f"  {az}: n={len(kk)} mu={rr[0]:.2f} sigma={rr[1]:.2f} median={np.exp(rr[0]):.0f}")
np.save(os.path.join(os.path.dirname(__file__), "e2_pooled.npy"), E2)
