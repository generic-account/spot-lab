"""Rev. 2 trigger arithmetic (review M3). Exact Beta integrals, pooled fit severity.

P(window | our fleet of N hit by the event), for an event with f ~ Beta(m c, (1-m) c):
  independent (rev. 2 default):  E[(1-(1-f)^4)(1-(1-f)^N)] / E[1-(1-f)^N]
  slot-coupled (rejected option): reference slots = our slots 0..3; for N >= 4
      E[1-(1-f)^4] / E[1-(1-f)^N]   (any hit on slots 0..3 is a fleet hit), N <= 4: 1.
Also the trigger rate per hazard unit as the severity mean is swept at fixed h, and the share
of turbulent episodes with no trigger, at h = 3 / 10 / 30 (pooled fit; Poisson within episode).
Usage: python -I trigger_math.py data/env/fit_pooled.json
"""
import json, sys
import numpy as np
from scipy import special, integrate

fit = json.load(open(sys.argv[1]))["params"]
m, c = fit["severity"]["T"]["mean"], fit["severity"]["T"]["conc"]
piT, kap, tT = fit["pi_T"], fit["kappa"], fit["tau_T_s"]


def E_one_minus(a, b, n):
    """E[(1-f)^n] for f ~ Beta(a, b)."""
    return float(np.exp(special.betaln(a, b + n) - special.betaln(a, b)))


def p_any(a, b, n):
    return 1 - E_one_minus(a, b, n)


a, b = m * c, (1 - m) * c
print(f"severity Beta(mean {m}, conc {c:.3f}): E[1-(1-f)^4] = {p_any(a, b, 4):.4f} (vs E[f] = {m})")
print("N | P(no window | fleet hit) independent | slot-coupled | P(fleet hit) per event")
rows = []
for N in (1, 2, 4, 8, 16, 24):
    joint = 1 - E_one_minus(a, b, 4) - E_one_minus(a, b, N) + E_one_minus(a, b, N + 4)
    ind = joint / p_any(a, b, N)
    cpl = 1.0 if N <= 4 else p_any(a, b, 4) / p_any(a, b, N)
    rows.append((N, 1 - ind, 1 - cpl))
    print(f"{N:2d} | {1-ind:.3f} | {1-cpl:.3f} | {p_any(a,b,N):.4f}")

print("\ntrigger rate (per pool-day, all regimes) at h = 10 as the severity mean is swept (conc fixed):")
for mm in (0.01, 0.05, 0.1, 0.25, 0.5):
    aa, bb = mm * c, (1 - mm) * c
    lam_day = 10 / mm                       # events per day so that E[lambda] * m = h
    print(f"  sev_mean {mm:4.2f}: {lam_day * p_any(aa, bb, 4):6.2f} triggers/day")

print("\nturbulent episodes with no trigger (expected triggers per episode, P(none)):")
for h in (3, 10, 30):
    lamC = h / (86400 * m * ((1 - piT) + piT * kap)); lamT = kap * lamC
    mu_T = lamT * tT * p_any(a, b, 4)
    # sojourn ~ Exp(tT): P(no trigger) = 1 / (1 + rate * tT)
    print(f"  h={h:2d}: E[triggers | T episode] = {mu_T:.2f}, P(none) = {1/(1+lamT*p_any(a,b,4)*tT):.3f}")
