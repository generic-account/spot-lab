"""Measure post-eviction relaunch delays / below-target windows in SkyPilot traces.
Usage: python -I fitwin.py <skypilot-repo-dir>
"""
import json, sys, glob, os, math
import numpy as np

ROOT = sys.argv[1]
rng = np.random.default_rng(0)


def load(p):
    d = json.load(open(p))
    return np.array(d["data"]), d["metadata"]["gap_seconds"]


def qs(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return "n=0"
    p = np.percentile(x, [10, 25, 50, 75, 90])
    return ("n=%d mean=%.0f p10=%.0f p25=%.0f med=%.0f p75=%.0f p90=%.0f max=%.0f"
            % (len(x), x.mean(), *p, x.max()))


def boot_med(x, B=4000):
    x = np.asarray(x, float)
    if len(x) < 3:
        return (float("nan"),) * 2
    m = np.median(rng.choice(x, (B, len(x))), axis=1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def multi_node(x, gap, target):
    """E1: deficit episodes (start: first tick below target after a full tick;
    end: first tick back at target). E2: per-drop delay to the next increase.
    Excludes the initial ramp (before first full tick); censors at trace end."""
    first_full = np.argmax(x >= target)
    e1, e1_cens, e2, e2_cens, e2_size, e1_zero = [], 0, [], 0, [], []
    i = first_full + 1
    n = len(x)
    while i < n:
        if x[i] < target and x[i - 1] >= target:
            j = i
            while j < n and x[j] < target:
                j += 1
            if j == n:
                e1_cens += 1
            else:
                e1.append((j - i) * gap)
                e1_zero.append(bool((x[i:j] == 0).any()))
            i = j
        else:
            i += 1
    for i in range(first_full + 1, n):
        d = x[i - 1] - x[i]
        if d > 0:
            j = i + 1
            while j < n and x[j] <= x[j - 1]:
                j += 1
            if j == n:
                e2_cens += 1
            else:
                e2.append((j - i) * gap)
                e2_size.append(d)
    return e1, e1_cens, e1_zero, e2, e2_cens, e2_size


def zero_runs(x, gap, after_one=True):
    """runs of 0 bounded by 1 on both sides (gap = ticks at 0)."""
    out, cens = [], 0
    n = len(x)
    i = int(np.argmax(x > 0)) + 1
    while i < n:
        if x[i] == 0 and x[i - 1] > 0:
            j = i
            while j < n and x[j] == 0:
                j += 1
            if j == n:
                cens += 1
            else:
                out.append((j - i) * gap)
            i = j
        else:
            i += 1
    return out, cens


def lognorm_fit(x):
    l = np.log(np.asarray(x, float))
    return l.mean(), l.std(ddof=1)


print("=" * 100)
print("A. 4-node preemption traces (aws-08-03-2023, 300 s ticks, target 4) -- the hazard-fit data")
pool_e1, pool_e2 = [], []
per = {}
for p in sorted(glob.glob(f"{ROOT}/preemption/4-node/*/*.json")):
    az = os.path.basename(p).split("_")[0]
    x, gap = load(p)
    e1, c1, z1, e2, c2, s2 = multi_node(x, gap, 4)
    per[az] = (e1, e2, s2)
    pool_e1 += e1
    pool_e2 += e2
    print(f"\n[{az}] trace {len(x)*gap/86400:.1f} d")
    print("  E1 deficit episode (full->below->full):", qs(e1), "censored", c1,
          "boot95 med", "[%.0f, %.0f]" % boot_med(e1))
    print("     of which touch 0: %d/%d" % (sum(z1), len(z1)))
    print("     frac == 1 tick (300s): %.2f" % np.mean(np.array(e1) == gap))
    print("  E2 per-drop delay to next increase:", qs(e2), "censored", c2,
          "boot95 med", "[%.0f, %.0f]" % boot_med(e2))
    s2 = np.array(s2); e2a = np.array(e2)
    print("     drop=1:", qs(e2a[s2 == 1]))
    print("     drop>=2:", qs(e2a[s2 >= 2]))
    print("     frac == 1 tick: %.2f" % np.mean(e2a == gap))
print("\n[pooled] E1:", qs(pool_e1), "boot95 med [%.0f, %.0f]" % boot_med(pool_e1))
print("[pooled] E2:", qs(pool_e2), "boot95 med [%.0f, %.0f]" % boot_med(pool_e2))
mu, sd = lognorm_fit(pool_e1)
print("[pooled] E1 lognormal mu=%.2f sd=%.2f median=%.0f s" % (mu, sd, math.exp(mu)))
# minus one tick (relaunch-latency adjustment) -> 'excess' window
ex = np.array(pool_e1) - 300
print("[pooled] E1 minus 1 tick:", qs(ex), " P(excess==0)=%.2f" % np.mean(ex == 0))
# KS-style heterogeneity check across AZs (Kruskal-Wallis)
try:
    from scipy import stats
    print("Kruskal-Wallis E1 across AZs: p=%.3g" % stats.kruskal(*[per[a][0] for a in per]).pvalue)
    print("Kruskal-Wallis E2 across AZs: p=%.3g" % stats.kruskal(*[per[a][1] for a in per]).pvalue)
    for a in per:
        e2 = np.array(per[a][1]); s = np.array(per[a][2])
        if (s >= 2).sum() > 2 and (s == 1).sum() > 2:
            print(f"  MWU E2 drop1 vs drop>=2 {a}: p=%.3g" % stats.mannwhitneyu(e2[s == 1], e2[s >= 2]).pvalue)
except ImportError:
    print("no scipy")

print("=" * 100)
print("B. 1-node preemption traces (aws-04-2023, ~32 s ticks): 0-runs after a loss = time to reacquire")
allz = []
for p in sorted(glob.glob(f"{ROOT}/preemption/1-node/aws-*/*.json")):
    name = os.path.basename(p)
    x, gap = load(p)
    z, c = zero_runs(x, gap)
    allz += z if "v100" in name else []
    print(f"[{name}] gap {gap}s", qs(z), "cens", c, "boot95 med [%.0f, %.0f]" % boot_med(z),
          " P(<=5min)=%.2f" % (np.mean(np.array(z) <= 300) if z else float('nan')))
print("[pooled v100]", qs(allz), "boot95 med [%.0f, %.0f]" % boot_med(allz))
if allz:
    mu, sd = lognorm_fit(allz)
    print("  lognormal mu=%.2f sd=%.2f median=%.0f" % (mu, sd, math.exp(mu)))

print("=" * 100)
print("C. 1-node availability probes (unconditional unavailable runs)")
for sub in ["aws-02-15-2023", "aws-10-26-2022"]:
    allu = []
    for p in sorted(glob.glob(f"{ROOT}/availability/1-node/{sub}/*_1.json")):
        name = os.path.basename(p)
        x, gap = load(p)
        z, c = zero_runs(x, gap)
        allu += z
        print(f"[{sub}/{name}] gap {gap}s frac0=%.2f" % np.mean(x == 0), qs(z), "cens", c)
    print(f"[{sub} pooled]", qs(allu))
print("16-node availability probes: runs at 0 and runs below 16")
for p in sorted(glob.glob(f"{ROOT}/availability/16-node/*/*.json")):
    x, gap = load(p)
    z, c = zero_runs(x, gap)
    e1, c1, *_ = multi_node(x, gap, 16)
    print(f"[{os.path.basename(p)}] zero-runs", qs(z), "| below-16 episodes", qs(e1), "cens", c1)
