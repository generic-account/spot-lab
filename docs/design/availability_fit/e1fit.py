"""Episode-level (E1: first loss from full -> back to full) duration fits, pooled and per AZ."""
import json, sys, glob, os
import numpy as np
from scipy import stats
from scipy.optimize import minimize

ROOT = sys.argv[1]
GAP = 300
rng = np.random.default_rng(2)


def e1(x):
    out, cens = [], 0
    n = len(x); i = int(np.argmax(x >= 4)) + 1
    while i < n:
        if x[i] < 4 and x[i - 1] >= 4:
            j = i
            while j < n and x[j] < 4:
                j += 1
            if j == n:
                cens += 1; break
            out.append((j - i) * GAP); i = j
        else:
            i += 1
    return np.array(out, float), cens


def fit(s):
    k = s / GAP
    def nll(th):
        mu, sg = th
        if sg <= 0: return 1e18
        lo = np.maximum(k - 1, 1e-9) * GAP; hi = (k + 1) * GAP
        p = stats.lognorm.cdf(hi, sg, scale=np.exp(mu)) - stats.lognorm.cdf(lo, sg, scale=np.exp(mu))
        return -np.sum(np.log(np.maximum(p, 1e-300)))
    return minimize(nll, [7.5, 1.3], method="Nelder-Mead").x


allv = {}
for p in sorted(glob.glob(f"{ROOT}/preemption/4-node/*/*.json")):
    az = os.path.basename(p).split("_")[0]
    v, c = e1(np.array(json.load(open(p))["data"]))
    allv[az] = v
    mu, sg = fit(v)
    bmed = [np.median(rng.choice(v, len(v))) for _ in range(4000)]
    print(f"{az}: n={len(v)} cens={c} median={np.median(v):.0f} [boot {np.percentile(bmed,2.5):.0f},{np.percentile(bmed,97.5):.0f}] "
          f"mean={v.mean():.0f} p90={np.quantile(v,.9):.0f} max={v.max():.0f} | lognorm mu={mu:.2f} sigma={sg:.2f} med={np.exp(mu):.0f}")
pool = np.concatenate(list(allv.values()))
mu, sg = fit(pool)
bs = np.array([fit(rng.choice(pool, len(pool))) for _ in range(300)])
print(f"pooled: n={len(pool)} median={np.median(pool):.0f} mean={pool.mean():.0f} | lognorm mu={mu:.3f} sigma={sg:.3f} "
      f"med={np.exp(mu):.0f} [{np.exp(np.percentile(bs[:,0],2.5)):.0f}, {np.exp(np.percentile(bs[:,0],97.5)):.0f}] "
      f"sigma [{np.percentile(bs[:,1],2.5):.2f}, {np.percentile(bs[:,1],97.5):.2f}]")
for qq in [0.1, 0.25, 0.5, 0.75, 0.9, 0.97]:
    print(f"  q{qq}: emp {np.quantile(pool, qq):.0f}  lognorm {stats.lognorm.ppf(qq, sg, scale=np.exp(mu)):.0f}")
print("KS pooled vs fitted lognorm (approx, discretized):", stats.kstest(pool + rng.uniform(-150, 150, len(pool)), "lognorm", args=(sg, 0, np.exp(mu))).pvalue)
# leave-one-AZ-out: pooled-other median vs held-out median
for az in allv:
    other = np.concatenate([allv[a] for a in allv if a != az])
    print(f"  LOAO {az}: others median {np.median(other):.0f}, held-out median {np.median(allv[az]):.0f}, MWU p={stats.mannwhitneyu(other, allv[az]).pvalue:.3g}")
print("pooled samples (s):", sorted(pool.astype(int).tolist()))
