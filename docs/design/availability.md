# Design: spot launch unavailability after eviction events

Status: **draft rev. 2.** It answers the G0 adversarial review (5 critical, 7 major and 6 minor findings), point by point, in Appendix A. Spec only; no simulation code changes. It supersedes the "Options" part of issue 1 in the F1/F2 v3 model-issues investigation (2026-12-03).

- **Inputs:**
  - arch.md §5.2, §6.3 and §12.2–12.3;
  - docs/schemas.md §0.5, §2, §5, §6.5 and §6.7;
  - `data/env/README.md` (the SkyPilot collector-protocol section);
  - `spotlab-core/src/{env/availability.rs, traits.rs}`;
  - `spotlab/src/{policy/mod.rs, driver/ctx.rs, driver/mod.rs, driver/record.rs, driver/build/manifest.rs}`;
  - `tools/planner/plan/{cells.py, reduction.py}`, `analysis/estimators.py`;
  - the F1/F2 v3 plan (`spot-lab-f1f2/burst_plans/f1f2-v3/plan`).
- **Analysis:** `docs/design/availability_fit/` (scripts and `results/`; see its README).
- **Owner decision (binding):**
  - Default model: after a pool eviction event, the pool refuses spot launches for a window whose duration is fitted to the trace.
  - Sensitivity bracket: always available plus scaled windows. Rev. 2 makes the bracket symmetric: **always / ×0.5 / ×1 / ×2**.

## 0. Summary

| Question | Rev. 2 answer |
|---|---|
| What is measured? | **T1, a launch-unavailability spell.** It opens at a net drop in the trace fleet while no spell is open, and closes at the first net count increase (the first successful relaunch). This replaces rev. 1's E1 ("first loss → fleet whole again"). E1 stitched partial recoveries and relapses into one outage: 99 of 177 episodes contain earlier successful launches, 25 contain relapses. |
| Fitted numbers | Pooled 4-node trace: n = 224 spells (2 censored). **Median 30 min (95% CI 25–35); mean 1.79 h (0.96–2.94); p90 2.0 h**; P(> 13 h) = 2.2%. Per AZ medians: 30 min (us-east-1f, n = 74), **10 min** (us-east-2a, n = 46), 32.5 min (us-west-2c, n = 104); Kruskal–Wallis p = 0.023. An independent 1-node trace at 32 s resolution gives a median of 24 min (18–30), n = 202. The lognormal fits poorly in the tail (σ = 1.72; its bootstrap interval is lopsided), so the **default is the empirical distribution**. §2. |
| Can it be fitted? | **Yes, for the measured population** (p3.2xlarge V100, AWS 2023, 3 AZs): sampling error on the median is ±15%. **No, for our target pools** (p5/g6e/g7e in 2026): there is no data, and the AZ spread (×3 in median) exceeds the sampling error. The fit is the default anchor; the bracket carries the transfer uncertainty. |
| Pooled or per-AZ? | **Pooled stays the default.** In the environment-only predictive check, pooled durations reproduce the trace's time-below-target in the 5–95% band in all three AZs, but with a per-AZ bias of ×0.4 to ×1.6 (§2.4). The simulated pools (us-east-1a) are not trace AZs, so no AZ-matched choice exists. Symmetric ×0.5 / ×2 covers the measured per-AZ bias. |
| Trigger | **`reference_loss`, n_ref = 4**: an exogenous keyed draw with p = 1 − (1 − f)⁴. In the predictive check it matches a trigger coupled to the fleet's own losses within noise in every AZ. Un-windowed hits by fleet size are documented in §3.1; a 1-node trace check favours it over slot coupling. |
| Overlap | **`no_extend`.** Valid on two grounds only: (1) it is how a T1 spell is defined, so `union` would double-count; (2) the predictive check: `union` + T1 fails badly at high hazard (us-east-1f 0/5 statistics in band), `no_extend` passes 4–5/5. Rev. 1's `overlap.py` "proof" and its "independent of drop count" claim are withdrawn: T1 does correlate with drops inside it (Spearman 0.41). |
| Bracket monotonicity | Fixed by construction: the scale-1 process decides which triggers open windows; scale s stretches each opened window to s·d and the stretched windows union. Coverage(×0.5) ⊆ coverage(×1) ⊆ coverage(×2) in every rep (checked on 6,000 reps). §3.3. |
| OPF on-demand absorption | **Rebalance-to-spot added** as a labelled mechanism. After an on-demand fallback, probe spot every 180 s (the Karpenter AWS `UnavailableOfferingsTTL`). When a spot launch is accepted, pre-spin the spot replacement, then drain the on-demand instance once the spot one is ready (Karpenter replacement flow; SpotHedge terminates on-demand replicas once spot replicas are ready). Cooldown 0 s by default (`consolidateAfter: 0s`), 900 s as a sensitivity. At most ⌈10%⌉ of the role's actives rebalance at once (Karpenter default budget). **Realized spot share is reported**, never inferred from the configured class. §3.4. |
| Other M4 points | **OPF gets `replace_at = notice`.** Policies **no longer see the oracle `until`**: refusals return `now + 180 s` (probe). On-demand availability of p5-class instances **is bracketed**: an optional `od_in_spot_window` variant refuses same-type on-demand launches while that type's spot pool is in a window. |
| Stage 1 | 2 pre-declared shapes (p5.48xlarge TP8, g7e.24xlarge TP4) × {full spot, `on_demand_base = n_min`, `spot_fraction = 0.5`} × {drain@notice, OPF@notice standby 1}: 12 candidates. h = 10, 3 selection + 6 held-out reps, 4 variants (always, ×0.5, ×1, ×2): **432 runs + about 18 failure-free, about 23 CPU-h**. Paired per-rep t-intervals (df = 5) and exact sign-flip tests; no bootstrap at small n. §6. |
| Flags | F-Q, F-R and F-B are defined with every infeasible / NaN / no-candidate case; F-R(b) has a tolerance. §6.3. |
| Contracts | `params_sha256` is written into run.toml, so it enters `env_id`. The trait changes are specified. Summary counters have explicit `_window` / `_run` scopes. Planner fixes: event-conditioned copy, nested axis, path resolution, no V0 reuse. Single-fixture golden capture. §4, §5, §7. |

## 1. Problem

- Today a spot replacement launch always succeeds, then goes through pending, boot, weight load and init, even in the middle of a reclaim storm.
- The F1/F2 v3 spec's `availability = "windowed"` is inert: it has no `unavailable` and no `launch` keys, and the fit has `unavailable.dist = "none"`.
- Under the pooled regime fit, about 99% of hazard falls in short turbulent episodes. Replacements launched into a storm are killed again: 86% of kills hit replacements, in proportion to their share of exposure; the victim mapping is unbiased.
- Real EC2 rejects spot launches with insufficient-capacity errors in exactly these windows. Our own trace collector, which relaunched lost nodes, typically waited tens of minutes for capacity (§2).
- **Direction of today's bias (a hypothesis; §6 tests it):**
  - churn is overstated;
  - capacity holes are understated;
  - the value of on-demand fallback, standby and on-demand-base fleets is probably understated.

## 2. What the traces support

### 2.1 Data inventory

The repo has `data/raw/skypilot-repo`, a clone of the NSDI'24 "Can't Be Late" spot-traces. All files are AWS.

| Set | Type | Period / tick | Pools | Use |
|---|---|---|---|---|
| `preemption/4-node/aws-08-03-2023` | p3.2xlarge (V100) | 12.7–17.8 d, 300 s | us-east-1f, us-east-2a, us-west-2c | **Primary** (also the hazard fit's data) |
| `preemption/1-node/aws-04-22-2023` | p3.2xlarge | 7.4 d, 32 s | 4 AZs | Corroboration, finer resolution |
| `preemption/1-node/aws-04-19-2023` | r5.16xlarge (CPU) | 6.3 d, 34 s | 3 AZs | Instance-type contrast (re-acquire median 7–9 min) |
| `availability/{1,16}-node/*` | p3/p2 launch probes | 11–45 d, 195–600 s | 3–9 AZs | Unconditional outage spells (median 23–45 min) |

**Limits of the data:**
- No dataset records preemptions and launch probes in the same pool at the same time. The causal coupling is therefore assumed, not measured.
- The collector's retry cadence and launch latency are undocumented (`data/env/README.md`).

### 2.2 Spell definition and estimator (`t1fit.py`)

- **T1 spell.** In a fleet trace (target 4, or 1 for the 1-node trace), after the initial ramp:
  - a spell **opens** at a tick with a net drop while no spell is open;
  - it **closes** at the first later tick with a net increase.
  - Drops inside a spell neither open nor extend anything; their effect is already inside the measured length.
  - Spells open at the trace end are **right-censored**: 2 in the 4-node pool, 2 in the 1-node pool.
  - A trace that never reaches target yields no spells. Rev. 1's `argmax` silently returned 0 in that case.
- **Why T1 and not E1.** A SpotLab window refuses *every* launch in the pool until it ends. The trace equivalent is the time until the *first* successful relaunch. E1 ("until the fleet is whole") stitches partial recoveries and relapses into one outage:
  - 99 of 177 E1 episodes contain more than one increase, 25 contain a relapse, including 8 of the 10 longest;
  - the longest E1 (101.7 h, us-east-2a) had its first successful relaunch at 0.92 h.
- **All spells, not just spells starting from full.** The predictive check (§2.4) decides this.
  - Full-start spells only (n = 177, mean 1.04 h): the simulated fleet almost never reaches 0. Zero-fraction is 0.00–0.02 vs 0.25 observed in us-east-2a, and 0.25–0.44 vs 0.62 in us-east-1f.
  - All spells (n = 224) reproduce it.
  - Spells opening from a depleted fleet (relapses) are longer: median 55 vs 25 min, MWU p = 0.035. They are real outage time the model has to produce.
- **Likelihood (fixes review minor 1).**
  - Kill uniform in its bin, relaunch uniform in its bin, so P(K = k | D = d) = tent(d/Δ − k).
  - Hence P(K = k) = G(k+1) − 2G(k) + G(k−1), with G(x) = ∫₀^{xΔ} F/Δ. This is exact and sums to 1.
  - K = 0 (relaunch within the same bin) is masked by net counting, so the likelihood is truncated to K ≥ 1.
  - Censored spells contribute P(K > k) = 1 − (G(k+1) − G(k)).
  - Bootstrap: 200 resamples for the parametric CIs. Empirical medians and means: 4,000 resamples.

### 2.3 Results (`results/t1fit.txt`)

**T1 spells.**

| Set | n (cens.) | Median (95% CI) | Mean (95% CI) | p90 | Max | P(> 13 h) | Lognormal μ, σ (95% CI) |
|---|---|---|---|---|---|---|---|
| us-east-1f | 74 (1) | 30 min (25–47.5) | 2.7 h (1.2–5.1) | 3.9 h | 68.3 h | 5.4% | 7.67 [7.28, 8.01], 1.67 [1.12, 2.00] |
| us-east-2a | 46 (1) | **10 min** (10–25) | 2.5 h (0.5–6.4) | 2.2 h | 86.3 h | 2.2% | 6.91 [6.54, 7.30], 1.27 [0.96, 1.56] |
| us-west-2c | 104 (0) | 32.5 min (25–45) | 47 min (37–59) | 1.5 h | 5.75 h | 0% | 7.48 [7.30, 7.67], 0.96 [0.81, 1.09] |
| **Pooled** | **224 (2)** | **30 min (25–35)** | **1.79 h (0.96–2.94)** | **2.0 h** | 86.3 h | 2.2% | 7.42 [7.27, 7.62], 1.72 [1.09, 1.79] |
| 1-node V100 (32 s) | 202 (2) | 24 min (18–30) | 1.36 h (0.97–1.85) | 2.4 h | 20.5 h | 3.0% | 7.34 [7.14, 7.51], 1.50 [1.36, 1.68] |

**Heterogeneity.**
- Across AZs: Kruskal–Wallis p = 0.023.
- Leave-one-AZ-out: us-east-2a differs (MWU p = 0.0085), us-east-1f does not (p = 0.10), nor us-west-2c (p = 0.57).
- The pooled lognormal's σ MLE (1.72) sits at the upper edge of its bootstrap interval. The single-lognormal shape is a poor description of the pooled mixture's tail, so the **empirical distribution is the default** and lognormal is only a smoothed alternative.

**Drop-count dependence.**
- T1 correlates with the number of drops inside the spell: Spearman 0.41, p = 2e-10; 1-drop spells median 10 min vs 40 min for multi-drop spells.
- This is partly endogenous, since longer spells collect more drops, so it is neither modelled nor used as evidence about the overlap rule.
- The E1 claims of the review reproduce exactly (Spearman 0.718; 1-drop E1 median 10 min vs 57.5 min).

### 2.4 Environment-only predictive check (`predcheck.py`, `results/predcheck.txt`)

**Setup** (300 reps each):
- regime fit per AZ at its own h;
- a 4-node fleet;
- windows with durations resampled from T1 spells;
- losses outside a window return after 150 s;
- losses inside a window return at its end;
- the result is observed at 300 s ticks and analysed with the same spell code as the trace.

**Observed vs simulated** (median [5%, 95%]; "in band" counts statistics inside the band, out of 5: below-target, at-zero, episodes/day, spells/day, spell median).

| AZ (h) | Observed below / zero | Own-AZ, design trigger | Pooled, design trigger | Own-AZ, coupled trigger | Own-AZ, `union` | Pooled, full-start spells only |
|---|---|---|---|---|---|---|
| us-east-1f (19.0) | 0.69 / 0.62 | 0.65 [0.51, 0.79] / 0.51; **5/5** | 0.55 [0.38, 0.73] / 0.40; **4/5** | 0.67 / 0.51; 5/5 | 0.95 / 0.87; **0/5** | 0.43 / 0.25; 1/5 |
| us-east-2a (2.29) | 0.29 / 0.25 | 0.24 [0.05, 0.45] / 0.16; **5/5** | 0.12 [0.05, 0.32] / 0.04; **4/5** | 0.27 / 0.16; 5/5 | 0.40 / 0.24; 5/5 | 0.10 / 0.02; 3/5 |
| us-west-2c (9.81) | 0.21 / 0.16 | 0.18 [0.14, 0.22] / 0.09; **4/5** | 0.34 [0.18, 0.53] / 0.25; **4/5** | 0.20 / 0.10; 4/5 | 0.26 / 0.11; 4/5 | 0.24 / 0.15; 4/5 |

**Conclusions:**
1. **The rev. 2 model** (T1 all spells, `no_extend`, design trigger) reproduces each AZ's time-below-target with own-AZ durations: 13/15 statistics in band.
2. **Pooled durations stay in band for the main statistic in every AZ**, but are biased: ×0.8 (us-east-1f), ×0.4 (us-east-2a), ×1.6 (us-west-2c, the AZ whose h is closest to the headline h = 10). The pooled default is a transfer compromise. The ×0.5 / ×2 bracket covers the measured per-AZ bias.
3. **The design (independent) trigger matches the trace-coupled trigger within noise in every AZ.** At n_ref = N = 4, the exogenous approximation costs nothing measurable.
4. **`union` with T1 durations fails at high hazard.** That is the double count: a T1 spell already contains the extensions caused by later drops.
5. **Caveats:**
   - The regime clock runs on real time in SpotLab, whereas the fit excised m = 0 bins.
   - L = 150 s outside windows is assumed.
   - The check uses each AZ's own hazard fit. It validates the combination, not each piece separately.

### 2.5 What the default implies at F1/F2 scale (`coverage.py`)

These are pool window coverage figures over the costed window [1 h, 13 h) under the pooled fit. Medians across reps, with [p10, p90]:

| h | Windows opened / run | ×0.5 | ×1 | ×2 |
|---|---|---|---|---|
| 3 | 2.0 (13% of reps none) | 6% [0, 19] | 11% [0, 35] | 19% [0, 54] |
| 10 | 3.1 | 11% [3, 31] | **20% [5, 53]** | 34% [9, 77] |
| 30 | 3.9 | 15% [5, 38] | 28% [9, 63] | 46% [16, 84] |

The spread across reps is large (×10 between p10 and p90 at h = 10). That is why the comparisons in §6 are paired per rep and use at least 6 held-out reps.

### 2.6 Verdict on fit feasibility

**Fitted credibly:** the distribution of launch-unavailability spells for p3.2xlarge spot in three AWS AZs in 2023. The median is known to ±15%; an independent trace from another period agrees within 20%; and a predictive check shows the window model reproduces the trace's outage statistics.

**Not identified:**
1. **The split between capacity unavailability and the collector's relaunch latency.** The bounds are a few minutes (CPU re-acquire median 7–9 min; 4.9% of spells are ≤ 5 min).
2. **Transfer to the simulated pools.** This is the dominant uncertainty.
3. **The causal coupling.**
4. **Partial recovery after the first success.** SpotLab releases every refused launch at the window end, whereas the trace often recovered one node at a time. The ×2 end and Q12 (§8) cover this.

**Results must be labelled:** "post-eviction windows fitted to SkyPilot p3.2xlarge 2023 traces; transfer to modern GPU pools assumed".

## 3. Semantics

The design extends `Windowed` (`spotlab-core/src/env/availability.rs`). The new behaviour is reached only through `unavailable.params` (§4); the legacy forms keep their exact semantics (every event, union, scale 1).

### 3.1 Trigger: reference loss (exogenous)

Event e in pool p at t_s with severity s is a **trigger** iff

```
v_e = keyed_uniform(rep_seed, ["unavail_trigger", pool, U(event_id)])  <  p_trig(s)
p_trig(fraction f) = 1 − (1 − f)^n_ref   (n_ref = 4);   p_trig(count c ≥ 1) = 1;   p_trig(cap_to) = 0
```

An event with explicit `unavailable_s` always triggers, with d = `unavailable_s`. Whether a trigger opens a window is decided by §3.3.

**Why this rule:**
- **It matches the measurement conditioning.** Spells open at losses of a 4-node fleet.
- **It uses only identified quantities.** λ_r·E[1 − (1−f)⁴] is exactly what the regime fit identifies. Event rate and severity are not separately identified, since severity sits on its floor.
- **It is exogenous.** It depends on no fleet and no candidate, so windows are identical across candidates (CRN).
- **The predictive check supports it** (§2.4 item 3).

**Known consequence (review M3), with exact Beta integrals** from `trigger_math.py`, pooled severity Beta(mean 0.01, conc 1.595). P(no window | the event hit our fleet of N):

| N | 1 | 2 | 4 | 8 | 16 | 24 |
|---|---|---|---|---|---|---|
| Independent trigger (default) | 0.278 | 0.319 | 0.376 | 0.444 | 0.514 | 0.553 |
| Slot-coupled trigger (rejected) | 0 | 0 | 0 | 0.273 | 0.439 | 0.507 |

- **Large fleets meet un-windowed hits more often.** A small-severity reclaim can hit one of 24 nodes without exhausting the pool. That is physically plausible, not a bug.
- **Data check at N = 1.** In the 1-node trace, 16.8% of losses were re-acquired within 5 min (≈ "no window"). That lies between independent (27.8%) and slot-coupled (0%), closer to independent.
- **Why slot coupling is rejected.** It would need a key namespace per role (it breaks for P/D and mixed role sets), and its only gain is at N ≤ 4.
- **Storms without any trigger.** Turbulent episodes with no trigger: 52% at h = 3, 25% at h = 10, 10% at h = 30.
- **Severity sensitivity.** Sweeping the severity mean from 0.01 to 0.5 at fixed h = 10 changes the trigger rate from 23.9 to 15.6 per pool-day (−35%). A severity-mean sweep therefore also changes availability; the manifest records the resolved trigger rate (§4.3).
- **Trace replays.** `trigger = "auto"` resolves to `every_event` for `process.name = "trace"` (every trace event is an observed collector loss) and to `reference_loss` otherwise.
- **All universe spot pools.** Windows open in every universe spot pool whether occupied or not. On-demand pools get no events.

### 3.2 Duration

```
u_e = keyed_uniform(rep_seed, ["unavail", pool, U(event_id)])          # existing family
d_e = Q_set(pool)(u_e)                                                 # scale-1 duration
```

- **Q:** `empirical` (default) takes the sorted samples at ⌊u·n⌋; `lognormal` takes exp(μ + σΦ⁻¹(u)).
- **Samples:** completed spells plus censored spells at their elapsed length, conservative by at most 2/224.
- **Explicit `unavailable_s`** replaces Q but is still subject to `scale` (§3.3). This resolves review minor 2: one rule everywhere; legacy forms have scale 1.
- **Window interval** (existing conventions):
  - `end = t_s + nominal_lead + s·d_e`;
  - `start = t_s` (`window_start = "event"`, default) or `t_s + lead` (`"kill"`);
  - half-open `[start, end)`.
- **No truncation.** A window may outlive the run.

### 3.3 Overlap and bracket construction (no extension, monotone in scale)

1. **Opening.** The scale-1 process decides opening. A trigger at t_s opens a window iff no scale-1 window is open (t_s ≥ end₁ of the last opener). Otherwise it is **suppressed**: recorded, no effect.
2. **Scaling.** At scale s, each opener e contributes `[start_e, t_e + lead + s·d_e)`, and the pool's window set is the **union** of these.
   - At s = 1 this is exactly no-extend.
   - At s ≠ 1, the opener set is fixed by s = 1, so coverage(s₁) ⊆ coverage(s₂) for s₁ < s₂. This holds in every one of 6,000 simulated reps (`coverage.py`).
   - The scale knob means "stretch or shrink the fitted outage episodes", not "re-simulate with other durations".
3. **Why `no_extend`.** Only on the two grounds in §0: the T1 definition, and the predictive check. The rev. 1 claim that outage length does not depend on drops is withdrawn.

### 3.4 What a refused launch does

**Probe instead of oracle (review M4b).**
- `Availability::can_launch` still knows the window end. The driver records it in outputs, but **policies see `LaunchOutcome::Unavailable { until: now + probe_s }`**, with `probe_s = 180 s`.
- **Source:** Karpenter's AWS provider marks an offering that returned insufficient capacity as unavailable for `UnavailableOfferingsTTL = 3 * time.Minute` (`karpenter-provider-aws/pkg/cache/cache.go`).
- **Effect:**
  - retries land on each request's own 180 s grid, so there is no synchronized herd at the window end;
  - a launch succeeds on average about 90 s after the window ends. T1 already contains the collector's own retry delay, so this double-counts at most about 90 s (5% of the median). That is accepted and noted.
- `probe_s = "oracle"` keeps the rev. 1 behaviour, for regression tests only.

**Policies:**

| Policy | Refused spot replacement | On-demand fallback | Return to spot |
|---|---|---|---|
| `drain`, `replay` (`Replacer`, at kill or notice) | Probe the same spot pool every 180 s | None (pure-spot policies; review Q7 agreed) | – |
| `overprovision_fallback` (OPF) | Promote a standby if one is ready. Otherwise launch on-demand at once (`replace_active`). Rev. 2 adds `replace_at = "kill" \| "notice"` (default `kill` = v3 behaviour; Stage 1 uses `notice`), so without a standby OPF falls back at the notice, not 120 s later (review M4a). | Same type, same zone | **Rebalance** (below) |
| Migration and hybrid policies | As drain/replay | – | – |

- **Standby replenishment:** spot only, probing.
- **No cross-zone or cross-type fallback:** candidates are single-zone, with one type per role.

**Rebalance-to-spot for OPF** (new, labelled `opf_rebalance = "spothedge"`; review C2 and Q6). For each on-demand fallback instance o of an active role:
1. **Probe.** From `o.launched + rebalance_cooldown_s`, every `probe_s`, attempt one spot launch of the same role and type (a *rebalance replacement*), subject to the concurrency limit.
2. **Pre-spin.** If accepted, the replacement goes through pending, boot, weight load and init as usual. If it is noticed or killed before ready, it is abandoned and probing resumes.
3. **Drain.** When the replacement is ready and not noticed, o is **drained**: no new admissions, in-flight requests finish. o is terminated when idle, or at `rebalance_drain_timeout_s`, after which its remaining requests are resubmitted by the existing path.

**Rebalance parameters:**

| Parameter | Default | Source / rationale |
|---|---|---|
| `probe_s` | 180 s | Karpenter AWS `UnavailableOfferingsTTL = 3m` |
| `rebalance_cooldown_s` | 0 s; 900 s as a sensitivity | SpotHedge "schedules these on-demand replicas for termination when a sufficient number of spot replicas are ready" (arXiv 2411.01438, §3), with no fallback cooldown. Karpenter `consolidateAfter` defaults to `0s`. The 900 s sensitivity guards against flapping in storms. |
| Pre-spin, then drain | Always | Karpenter disruption flow: "Pre-spin any replacement nodes … and wait for them to become ready", then "Delete the node(s) and wait for the Termination Controller to gracefully shutdown" (karpenter.sh/docs/concepts/disruption) |
| `rebalance_max_concurrent` | ⌈0.10 · N_active(role)⌉, at least 1 | Karpenter default disruption budget `nodes: 10%` |
| `rebalance_drain_timeout_s` | 600 s | **Not sourced** (a modelling choice): longer than a p99 decode in the F1/F2 workload; resubmission is the fallback. Flagged in §8 Q13. |
| Minimum on-demand age | None | AWS bills per second with a 60 s minimum; billing already handles it |

- **Inert at V0.** With spot always available, OPF never falls back, so rebalance never runs. V0 OPF@kill is identical to v3 OPF (golden-checked, §7.1).
- **Realized spot share.** For every run and role, the time-average of spot-market active instances over active instances in [t_warm, t_end), computed from `instances.jsonl`, so every run, V0 included, has it without a contract change. It is also stored in `summary.availability`.
  - F1/F2 tables and figures show the realized share next to the configured class.
  - An envelope point whose realized share is below 0.9 × configured is marked "spot-degraded".

**On-demand availability bracket (review M4c).**
- Default: `on_demand.p_available = 1`, which is optimistic for p5-class instances; on-demand launches can also fail with InsufficientInstanceCapacity.
- Pessimistic sensitivity: `launch.on_demand.in_spot_window = { p_available = 0.0 }` refuses on-demand launches of type T in zone Z while the spot pool T|Z is in a window, keyed per attempt. Run as Stage 1b (§6.2).

**Ties (review minor 5).** The driver processes pool events (step 2) before timers (step 6) at equal t. A trigger at exactly t = end therefore opens a new window before a retry at end runs. With probing, such ties have measure zero.

**Refusal wait (review minor 4).**
- Refused launches hold no slot, so the driver cannot pair a refusal with its eventual launch in general. Wait times are **not** a summary contract.
- Analysis derives them from `instance_events` by FIFO matching of `launch_unavailable` rows to later successful `launch` rows of the same (pool, key_ns). That is documented as approximate. It is exact for the built-in policies, which issue at most one pending launch per timer subject.

### 3.5 Notice, pending, startup

- **Notice.** Windows open at t_s (`window_start = "event"`), so a same-pool notice-time spot replacement is refused when its own event triggered (OPF@notice then falls back to on-demand at once).
- **Lead.** Window ends use the nominal lead, keeping windows exogenous of per-victim lead draws.
- **Startup.** It runs after a successful launch, so ready ≥ window end + probe phase + pending + boot + load + init.

### 3.6 Interaction with eviction processes

| Process | Trigger |
|---|---|
| `regime_compound_k2` | `reference_loss` |
| `trace` (SkyPilot) | `auto` → `every_event`; explicit `unavailable_s` × scale |
| `trace` `cap_to` | None (`respect_cap`) |
| `event_conditioned` | count k ≥ 1, so p_trig = 1. The planner now **carries `unavailable` into event arms** (§4.4). It warns when `h_rec_s` < p90 of the window distribution × scale (pooled p90 = 2.0 h vs the default 3,600 s, so it warns). F1/F2 v3 has no event-conditioned runs. |

Fewer instances are exposed during windows, so realized losses fall below `expected_losses`.
- `long_horizon.min_losses` flags may fire more often.
- `usable` only selects hollow F1 markers and filters nothing (`analysis/figures/compute.py:72`, `figs.py:147`); confirmed for review minor 6.
- Reports state the count of non-usable rows per variant.

### 3.7 Correlated shocks, CRN, determinism

- **Keys.**
  - `["unavail_trigger", pool, U(event_id)]` is new; register it in schemas §0.5 with a test vector.
  - `["unavail", pool, U(event_id)]` is reused.
  - `["od_in_window", pool, key_ns, U(slot), U(attempt)]` is new, used only by the on-demand bracket.
  - All are keyed by `rep_seed`, never by candidate.
- **Across variants.** The same events, triggers and quantile draws, and openers fixed at scale 1. Coverage is nested (§3.3), so V0 / V½ / V1 / V2 are **paired and ordered** per rep.
- **Across hazard cells.** The regime path is shared and the event sets differ, as today.
- **Shocks (`rho > 0`).** Per-pool draws by default. `shock_coupled = true` keys the trigger on `U(shock_id)`. F1/F2 has rho = 0.
- **Determinism.** Windows are computed online in `on_event` from (rep_seed, pool, event stream, params).

### 3.8 What this model is not

- Not partial capacity: that is `cap_to`'s job.
- Not regime-coupled.
- Not fitted to the target instance types.
- Not a model of on-demand scarcity, except in the Stage 1b sensitivity.

## 4. Configuration and contracts

### 4.1 run.v2 `[environment]`

```toml
availability = "windowed"
unavailable = { params = "<abs path>/availability/skypilot_p3_2023_v2.json",
                params_sha256 = "<hex>",          # written by the planner; checked by spotlab-run
                scale = 1.0 }
# optional overrides (recorded in the manifest): trigger = "auto"|"reference_loss"|"every_event";
#   n_ref = 4; overlap = "no_extend"|"union"; duration = "empirical"|"lognormal";
#   parameter_set = "pooled"|"<set>"; shock_coupled = false; probe_s = 180.0 | "oracle"
launch = { on_demand = { in_spot_window = { p_available = 0.0 } } }   # Stage 1b bracket only
availability_window_start = "event"
```

- **Exclusivity.** `params` is exclusive with `from_fit` and `samples_s`; `params_sha256` is required with `params`.
- **Integrity.** spotlab-run hashes the file and **refuses a mismatch**. Because `params_sha256` sits in the raw TOML, it enters `run_id`, `env_id` and `planner_key` (`manifest.rs` hashes the raw `environment` table; `cells.py` hashes the dicts). An in-place edit of the params file can no longer mix stale and new runs (review C5).
- **Legacy forms.** `{ from_fit }` and `{ samples_s }` keep every-event + union + scale 1 + `probe_s = "oracle"`.

**[policy] additions:**
- OPF takes `replace_at = "kill" | "notice"`, plus `rebalance = "spothedge" | "none"` (default `"spothedge"`; inert without a fallback) and the parameters of §3.4.
- Policy parameters are candidate axes, so they enter `candidate_id`.

### 4.2 Input file `env.availability.v2` (JSON; provider-agnostic)

Written by `tools/env/fit_availability.py` (WP A1) to `data/env/availability/`, which is gitignored and rebuilt by `build_env_data.sh`.

```json
{ "schema": "env.availability.v2",
  "source": "skypilot spot-traces preemption/4-node aws-08-03-2023 (p3.2xlarge)",
  "unit": "t1_spell", "measured_from": "kill",
  "defaults": { "trigger": "reference_loss", "n_ref": 4, "overlap": "no_extend", "duration": "empirical" },
  "sets": { "pooled": { "samples_s": [...224...], "censored_idx": [...], "lognormal": { "mu": 7.42, "sigma": 1.72 }, "n": 224 },
            "skypilot:us-east-1f": { ... }, "skypilot:us-east-2a": { ... }, "skypilot:us-west-2c": { ... } },
  "pool_map": [ { "match": "*|*|spot", "set": "pooled" } ],
  "diagnostics": { "kw_p": 0.023, "median_ci_s": [1500, 2100], "predictive_check": { "...": "..." },
                   "corroboration": { "skypilot_1node_2023-04_v100": { "n": 202, "median_s": 1424 } } },
  "caveats": ["net counts", "collector relaunch latency included", "transfer to other types assumed",
              "first relaunch only: partial recovery afterwards not modelled"] }
```

- Every universe spot pool must match `pool_map`.
- Samples are finite and ≥ 0.

### 4.3 `Availability` trait change (spotlab-core; review C5.3)

```rust
pub enum WindowOutcome {
    NotApplicable,                         // AlwaysAvailable, legacy forms without params, cap_to
    NotTriggered,
    Suppressed { open_until: Time },
    Opened { start: Time, end1: Time, end: Time, d_s: f64, u: f64, set: SetId },  // end1 = scale-1 end
}
pub enum UnavailReason { Window, Cap, LaunchDraw, OdInSpotWindow }
pub enum LaunchDecision { Now, At(Time),
    Unavailable { until: Time, reason: UnavailReason, window_event: Option<EventId> } }
pub trait Availability: Send {
    fn on_event(&mut self, ev: &PoolEvent) -> WindowOutcome;                 // was ()
    fn can_launch(&mut self, t: Time, key: &LaunchKey, live_in_pool: u32) -> LaunchDecision;
    fn coverage(&self, pool: &PoolKey, a: Time, b: Time) -> f64 { 0.0 }     // union length in [a, b)
    fn info(&self) -> serde_json::Value { serde_json::Value::Null }          // resolved trigger rate etc.
}
```

- `AlwaysAvailable` and every test double are updated.
- `LaunchOutcome` (policy-facing) keeps `{ until }`. The driver converts `until` to the probe time (§3.4) and keeps reason and `window_event` for outputs.
- `OdInSpotWindow` needs the on-demand pool to see its spot sibling's windows. `Windowed` holds all pools' windows, so it is a lookup of `T|Z|spot`.

### 4.4 experiment.v3 and planner fixes (review M5)

```toml
[environment]
availability = "windowed"
unavailable = { params = "data/env/availability/skypilot_p3_2023_v2.json", scale = [1.0] }
[robustness]
headline_cells = [{ h_per_instance_day = 10 }]
alternatives = { availability = ["always"], unavailable_scale = [0.5, 2.0] }
```

| Fix | Where | Spec |
|---|---|---|
| Path and hash | `cells.py::expand_cells` | Resolve `unavailable.params` like `process.fit`/`file` (repo-relative to absolute), compute `params_sha256`, write both. The burst input bundle includes `data/env/availability/`. |
| Nested axis | `cells.py::_axes` | Expand `unavailable.scale` lists as axis `environment.unavailable.scale`. Generalize to the allowed nested keys {`unavailable.scale`} only (whitelist; anything else is an error). |
| Robustness alternative | `cells.py::robustness_cells` | `unavailable_scale = v` copies the baseline and sets the scale. Error without `params`. `availability = "always"` strips `unavailable`, `launch` and `availability_window_start` (already the case). |
| Event-conditioned arms | `Cell.ec_env_section` | Copy `unavailable` and `launch` from the failure environment, not from `ff_env_section`. Warn when `h_rec_s` < p90 × scale. Failure-free sections stay availability-free (they have no events). |
| OPF dedup guard | `reduction.py::dedup_on_demand` | Refuse `_drop_opf_without_standby = true` when the spec has `unavailable.params` (OPF standby 0 ≠ drain@kill once spot can be refused). |
| V0 reuse | – | **Dropped.** v3 ran inert `windowed`; V0 is `always`, so run ids differ. Stage 1 runs V0 fresh. That is cheap now. |
| Ledger | `analysis/ledger.py` | Columns `availability_scale`, `availability_params_sha`, `availability_trigger`, `realized_spot_share_<role>`, `od_fallback_instance_s`. |

## 5. Outputs (within outputs.v1; additive)

| Where | Addition | When | Contract |
|---|---|---|---|
| `instance_events.jsonl` `pool_event` rows | `details.window`: `{ "outcome": "opened", "start_s", "end_s", "end1_s", "d_s", "u", "set" }`, or `{ "outcome": "suppressed", "open_until_s" }`, or `{ "outcome": "not_triggered" }` | With `params` | `details` is not validated; the used-pools filter keeps every row of an occupied or tried pool |
| `launch_unavailable` rows | `details.reason` (`window`\|`cap`\|`launch_draw`\|`od_in_spot_window`), `details.window_event_id`, `details.retry_at_s` (probe time) | New binary | Additive; no existing golden has such rows (review M6 confirmed) |
| `instance_events` new kinds | `rebalance_launch` (subject = on-demand instance, details: replacement id), `rebalance_drain`, `rebalance_abandon` | OPF rebalance | The kinds list in §6.5 gains three entries. These rows are not `pool_event`, so the filter is unaffected. |
| `summary.json` | `availability` block, below | With `params` | New optional key in `SUMMARY_V1_KEYS` (like `router`), with validator rules |

**`summary.availability`.** Every counter exists in two scopes, keyed by the **event or refusal time**:
- `_window`: [t_warm, t_end), the same domain as `per_pool.pool_events`;
- `_run`: [0, sim_end].

```json
"availability": {
  "scale": 1.0, "trigger": "reference_loss", "triggers_per_pool_day": 23.9,
  "per_pool": { "<pool>": {
      "events_window": 0, "not_triggered_window": 0, "suppressed_window": 0, "opened_window": 0,
      "events_run": 0,    "not_triggered_run": 0,    "suppressed_run": 0,    "opened_run": 0,
      "coverage_s_window": 0.0, "coverage_s_run": 0.0,
      "refusals_window": 0, "refusals_run": 0 } },
  "realized_spot_share": { "<role>": 0.0 },
  "od_fallback_instance_s_window": 0.0, "rebalance": { "launched": 0, "completed": 0, "abandoned": 0 } }
```

**Invariants** (`validate_run_dir()`):
1. `opened_x + suppressed_x + not_triggered_x = events_x` for x ∈ {window, run}.
2. `events_window = summary.per_pool[pool].pool_events`. Both are counted in [t_warm, t_end) by event time; `record.rs:333`.
3. `refusals_run` = the number of `launch_unavailable` rows with `details.reason = "window"` in that pool. `launch_unavailable` rows are never filtered, so this is checkable.
4. `coverage_s_window ≤ t_end − t_warm`.
5. The `opened_run` windows recorded in the kept `pool_event` rows are disjoint after the union.

The not-triggered count is a summary field, not derived from filtered rows (review C5.2).

## 6. Experiment plan

### 6.1 Variants

| Id | Config |
|---|---|
| V0 | `availability = "always"` (lower bracket; today) |
| V½ | params, scale 0.5 |
| V1 | params, scale 1 (**default**) |
| V2 | params, scale 2 |
| V1-od (Stage 1b) | V1 + `on_demand.in_spot_window.p_available = 0` |

All variants share rep seeds, so comparisons are paired per rep, and coverage is nested.

### 6.2 Stages

**Cost basis:** about 0.05 CPU-h per run (v3 mean 171 s).

**Stage 1 candidate set** (pre-declared, static; no eviction-run outcome is used):
- **Shapes:** the two fleet-size extremes of the v3 space, p5.48xlarge TP8 (N_min = 3) and g7e.24xlarge TP4 (N_min = 16). They cover the fleet-size range that drives un-windowed hits (§3.1) and the large-node vs small-node price structure.
- **Headroom:** +1 only (p5: 4 replicas; g7e: 17). No `x1.25`/`x1.5`, resolving review minor 3.
- **Fleet classes** (from the v3 plan, configured spot fraction at +1):
  - full spot (1.0);
  - `on_demand_base = n_min` (p5 0.25, g7e 0.059);
  - `spot_fraction = 0.5` (p5 0.5, g7e 0.529).
- **Policies:** `drain@notice`, and OPF@notice with standby 1 and rebalance on.
- **Total:** 2 × 3 × 2 = **12 candidates**.

| Stage | Cells | Variants | Reps (sel + held-out) | Runs | CPU-h | Purpose |
|---|---|---|---|---|---|---|
| 0 smoke + env check | h = 10; 4 candidates | V0, V1, V2 | 1 | 12 + WP V1 | < 1 | Windows, refusals, probes, rebalance and summary block visible; nesting check |
| **1 gate** | h = 10 | V0, V½, V1, V2 | 3 + 6 | 12 × 9 × 4 = **432**, plus about 18 failure-free (`ff_rebill`) | **≈ 23** | F-Q, F-R (§6.3) |
| 1b (optional) | h = 10, OPF candidates only | V1-od | 3 + 6 | 6 × 9 = 54 | ≈ 3 | On-demand scarcity bracket |
| 1-ext (pre-declared rule) | as Stage 1 | as Stage 1 | +6 held-out | 288 | ≈ 14 | Only if a flag's 90% half-width > 5% (MDE rule below) |
| 2 break-even | h = 3, 30 | V0, V1 (+V½, V2 if V1 flags) | 3 + 6 | 432 (+432) | ≈ 22 (+22) | F-B |

**If V1 or the bracket flags:** F1/F2 failure results need a v4 sweep with V1 as the default and V0, V½ and V2 as robustness alternatives. It costs about 170 CPU-h for v3's set; the owner decides on the reduced set and budget.

**Until then:** v3 failure results carry the label "spot always available (optimistic recovery); OPF without rebalance". Failure-free results are unaffected.

**Minimum detectable effect (pre-declared).** With 6 held-out reps, the 90% paired t half-width is 0.82 × the per-rep SD. If a flag's half-width exceeds 5%, run 1-ext once, then report as is ("not detected, MDE = x%").

### 6.3 Decision metrics (precise)

**Notation.**
- Held-out reps R (|R| = 6; 12 after 1-ext); variant k ∈ {½, 1, 2} vs 0.
- Per candidate c and rep r: J_k,r(c) = cost / n_SLO (`interactive` SLO, as v3), and Q_k,r(c) = n_SLO / n_counted.
- Pooled over R: J_k(c) = Σ cost / Σ n_SLO; Q_k(c) = Σ n_SLO / Σ n_counted.
- **Feasible:** Q_k(c) ≥ q_min = 0.95.
- n_SLO = 0 gives J = +∞; n_counted = 0 gives Q = 0.
- c_A: argmin of failure-free J on the selection reps among feasible candidates (failure-agnostic; identical across variants). c_F,k: the `argmin_J` rule on the selection reps under variant k. Either may be `None`.
- **Paired test** for a per-rep statistic x_r:
  - If all x_r are finite: two-sided 90% t-interval with df = |R| − 1 (t = 2.015 for df = 5), plus an exact sign-flip permutation p-value (2^|R| permutations; the minimum two-sided p is 0.031 at |R| = 6).
  - If any x_r is infinite: the sign test only.
  - **"Significant"** means the t-interval excludes 0 and the permutation p ≤ 0.10. **No bootstrap below 10 reps** (review C3).

**F-Q (q-feasibility)** fires if either:
- **(a)** any of c_A, c_F,0 or c_F,k changes feasibility between V0 and Vk, with |ΔQ| ≥ 0.005 and the per-rep ΔQ_r significant; or
- **(b)** at least 2 of the 12 candidates (≥ 15%) do.

Special case: c_F,k = None while c_F,0 exists (or the reverse) is an F-Q fire, reported as "no feasible candidate under Vk".

**F-R (regret ranking)** fires if any of (a), (b), (c):
- **(a) Switching cost.** If c_F,k ≠ c_F,0, let S_r = ln J_k,r(c_F,0) − ln J_k,r(c_F,k). Fire if exp(mean S) − 1 ≥ 5% and S is significant.
  - If c_F,0 is infeasible under Vk: fire, reported "old choice infeasible".
  - If c_F,k = None: not evaluated (F-Q covers it).
- **(b) Decision or sign change, with tolerance.** The relative regret is ρ_k = J_k(c_A)/J_k(c_F,k) − 1.
  - Fire if (c_A = c_F) differs between V0 and Vk; or
  - if ρ_0 and ρ_k have opposite signs, **both** |ρ| ≥ 1%, and the per-rep differences of each are significant.
  - This replaces the zero-tolerance `np.sign` comparison of `robustness_table` for this analysis. WP E also adds the tolerance there.
- **(c) Size change.** Fire if |ρ_k − ρ_0| ≥ 0.05 and the per-rep (ρ_k,r − ρ_0,r) is significant.
  - c_A infeasible under Vk gives ρ_k = +∞: F-R(c) is not evaluated and F-Q(a) fires.
  - The denominator is always J_k(c_F,k) under the same variant.

**F-B (break-even hazard; Stage 2).**
- For each spot class σ ∈ {full, n_min base, 0.5}, and for the best spot-using envelope over all three: J_σ,k(h) is the held-out J of the class's selection-chosen point at h ∈ {3, 10, 30}, with **infeasible or None = +∞** (above any finite line).
- J_OD is the all-on-demand line (failure-free; h-invariant).
- **h\*:**
  - `"< 3"` if J_σ(3) ≥ J_OD;
  - `"> 30"` if J_σ(h) < J_OD at all three;
  - otherwise the crossing between the last h_lo with J < J_OD and the next h_hi. If J(h_hi) is finite, log-linear interpolation in (log h, J); if J(h_hi) = +∞, the interval (h_lo, h_hi].
- **Fire if:**
  - both h\* are points and |log₂(h\*_k / h\*_0)| ≥ 0.5; or
  - the censoring classes differ; or
  - the intervals or points do not overlap.

**Verdict wording:**
- "V1 changes F1/F2 outcomes (flags …)";
- "only the bracket ends change outcomes (V½ / V2 flags …)";
- "no flag at any scale (MDE = x%)".

**Reported alongside, not as flags:**
- ΔJ and ΔQ per candidate;
- realized spot share and on-demand fallback hours;
- pool coverage, refusals and rebalances;
- the share of kills that hit replacements (the 86% figure);
- non-usable row counts.

## 7. Work packages

A different model from the implementer reviews each WP. G0 (this spec, round 2) gates B and C.

| WP | Scope | Depends on | Tests / acceptance | Est. |
|---|---|---|---|---|
| **A1** fit tool | `tools/env/fit_availability.py` from `t1fit.py` (T1 spells, tent likelihood, censoring, bootstrap, per-AZ, LOAO, corroboration); writes `env.availability.v2`; README and schemas §2.4 | – | Synthetic traces with known spells (censoring, ramp exclusion, never-full trace → no spells, K ≥ 1 truncation, tent masses sum to 1). Real data reproduces §2.3 (n = 224, median 1,800 s, KW p 0.023). | 0.5 d |
| **B** core | §3.1–3.3 and §4.3: trigger, scale-1 opener logic with scaled union, empirical/lognormal Q, sets/`pool_map`, `shock_coupled`, `od_in_spot_window`, `coverage()`, trait change | G0 | Unit tests: p_trig cases; suppression; ties at `end`; **nesting property test** (random event streams: coverage(0.5) ⊆ (1) ⊆ (2)); windows depend only on (seed, pool, events); `unavail_trigger` keyed vector; legacy forms unchanged (existing tests untouched) | 1 d |
| **C1** config, manifest | Parse `params`/`params_sha256` and overrides; hash check; resolve `auto`; manifest `components.availability` (resolved trigger rate, sets by pool); new fields skip-serialized at legacy defaults | B | Config error tests; sha mismatch refused; **all 13 goldens unchanged** | 0.5 d |
| **C2** driver and outputs | Probe conversion of `until`; `details.window`/`reason`/`window_event_id`/`retry_at_s`; `summary.availability` with both scopes; realized spot share; `outputs_schema.py` optional key and invariants §5; schemas §6.5/§6.7 | C1 | Scripted-process driver tests: drain probes at 180 s and launches within one probe of the window end; refusals logged with reason; CRN (two candidates see identical `details.window` per universe pool); window past the horizon; invariants 1–5 on a fixture | 1 d |
| **C4** OPF | `replace_at` for OPF; rebalance-to-spot (§3.4) with its parameters and events; `od_in_spot_window` handling (on-demand refused → probe) | C2 | (1) OPF@notice without standby launches on-demand at the notice when spot is refused; (2) rebalance pre-spins, then drains the on-demand instance only after the spot replacement is ready; abandons when the replacement is noticed; respects the concurrency cap and cooldown; (3) **V0 OPF@kill byte-identical to v3 OPF on a golden**; (4) stationarity check: over a 48 h scripted run with recurring windows, realized spot share stays above a floor instead of decaying to 0 | 1 d |
| **C3** golden | New fixture `avail_windows` (drain@notice + OPF@notice with rebalance; scripted events; params file under `spotlab/tests/golden/fixtures/`). **Single-fixture capture:** `GOLDEN_ONLY=<name>` makes `golden_capture` write only that fixture. `GOLDEN.json` gains `fixtures.<name>.source_commit`; the top-level `source_commit` (`bccf2652`) stays the anchor for the original 13. Capture asserts the 13 are byte-identical before writing. | C2, C4 | `golden_reproduces` on 14 fixtures; capture refuses to touch other fixtures; regenerated scenario O validates | 0.25 d |
| **D** planner | §4.4 table (path and hash, nested axis, `unavailable_scale` alternative, event-conditioned copy and warning, dedup guard, ledger) | C1 | `tools/tests`: distinct `env_id` per scale and per params sha; ec arms carry `unavailable`; guard error; relative params resolved on another cwd | 0.5 d |
| **E** analysis | `availability_effect()` implementing §6.3 exactly (t-interval, sign-flip permutation, ∞ handling, h\* censoring); tolerance in `robustness_table`; realized-spot-share columns and "spot-degraded" marks in F1; report section | D | Synthetic ledgers firing each flag and sub-case once (including None/∞ cases); null case; permutation p exact at n = 6 | 1 d |
| **V1** predictive check | Port `predcheck.py` and `coverage.py` to the Rust environment (refstats bin `--availability`), so the shipped `Windowed` is what is checked | B, C1 | Reproduces `results/predcheck.txt` bands within Monte Carlo error (own-AZ 13/15 in band; pooled 12/15); nesting 100% | 0.5 d |
| **X** experiment | `experiments/avail_bracket_f1f2.toml` (§6.2), stages 0 → 1 → (1-ext) → 2 | all | Stage gates; report flags | runs |

**Order:**
1. A1 and B (parallel).
2. C1.
3. C2 and D (parallel).
4. C4.
5. C3, E and V1.
6. Integration review (different model).
7. Colab full suites (`burst`).
8. Stage 0.

### 7.1 Golden and result impact

- **Existing 13 goldens:** byte-identical (inert `windowed` or `always`; skip-serialized defaults; no `params` gives no new details or summary keys; no golden refuses a launch). The capture protects them mechanically (C3).
- **OPF@kill under V0:** identical to v3 (rebalance inert, probe irrelevant without refusals). C4 test 3.
- **New fixture:** `avail_windows`. Outputs scenario O regenerated (`launch_unavailable` details).
- **No v3 run is reused** (§4.4). V1/V2 runs are new runs with new `env_id`s.

## 8. Open questions and defaults chosen (owner may override)

| # | Question | Default | Alternative |
|---|---|---|---|
| Q1 | Trigger | `reference_loss`, n_ref = 4, independent draw | Slot-coupled (rejected, §3.1); `every_event` |
| Q2 | Overlap | `no_extend`, monotone scaled union | `union` (fails the predictive check with T1) |
| Q3 | Durations | Pooled empirical T1 (n = 224) | Per-AZ sets; lognormal |
| Q4 | Bracket | always / ×0.5 / ×1 / ×2 | – |
| Q5 | Latency correction | None (≤ 5 min; the probe adds ≤ 90 s mean) | Subtract one tick |
| Q6 | OPF return to spot | `spothedge` rebalance, cooldown 0 | Cooldown 900 s; `none` (non-stationary; not for long-horizon estimates) |
| Q7 | On-demand fallback for drain/replay | None | Policy parameter |
| Q8 | `shock_coupled` | false | true for rho > 0 studies |
| Q9 | Stage 1 set | 2 shapes × 3 classes × 2 policies, headroom +1 | Add +0/+2 headroom (×3 cost) |
| Q10 | Event-conditioned | Carry windows and warn on `h_rec_s` | Window-aware refstats |
| Q11 | `ts_role` waiting gauge | Deferred | Add a column |
| Q12 | Partial recovery after the first relaunch | Not modelled (all refused launches released at the end) | A post-window `cap_to`-like ramp fitted on (E1 − T1) |
| Q13 | `rebalance_drain_timeout_s` | 600 s (unsourced modelling choice) | 300 / 1,800 s sensitivity |
| Q14 | OPF `replace_at` default in a v4 sweep | `notice` (Stage 1 uses it) | `kill` (v3-compatible) |

## Appendix A. Response to the G0 review (every finding)

Each claim was re-checked against the data and code before answering. "Verified" means reproduced independently.

| Finding | Verified? | Response |
|---|---|---|
| **C1** Invalid `overlap.py`; E1 depends on drop count | **Verified** (Spearman 0.718, p = 2.5e-29; 1-drop 10 vs 57.5 min; every AZ) | Accepted. `overlap.py` removed; the claim withdrawn. `no_extend` is kept only on the T1 definitional ground and the new simulation-based predictive check (§2.4 item 4), where `union` is tested with the *same* T1 samples and simulated triggers, so it is not circular. The test shows "T1 + union double-counts"; it does not show "drops never extend outages". |
| **C2** OPF absorbs to on-demand; non-stationary | Code verified (`replace_active` never returns to spot). The review's table was not re-run, but the absorbing argument is correct by construction. | Accepted. Rebalance-to-spot (§3.4) with sourced parameters; realized spot share reported for every run; "spot-degraded" marking; C4 stationarity test. |
| **C3** n = 2 bootstrap degenerate | Verified (with n = 2 the percentile interval at any level > 50% is [min, max]) | Accepted. 6 held-out reps (12 with 1-ext), paired t (df = 5) plus an exact sign-flip test; no bootstrap below 10 reps; MDE rule. The "n = 4" wording is corrected: held-out n was 2. |
| **C4** Stage 1 excludes mixed / n_min fleets; costly gate | Verified against the v3 spec | Accepted. Stage 1 now includes all three fleet classes, 12 candidates, about 23 CPU-h. Stage 2 is about 22 CPU-h. |
| **C5** `env_id` claim false; invariants mix scopes; trait change missing | Verified (`manifest.rs` hashes raw TOML; `record.rs:333` counts [t_warm, t_end); `traits.rs` returns `()`) | Accepted. `params_sha256` lives in the TOML and is checked by spotlab-run (§4.1). Two explicit scopes and checkable invariants (§5). Trait spec (§4.3). |
| **M1** E1 conflates partial recoveries and relapses | Verified (99/177 multi-increase; 25 relapses, 8 of the 10 longest; 101.7 h episode relaunched at 0.92 h; mean 8,300 → 3,741 s for full-start first increases) | Accepted: T1 replaces E1. **One refinement:** all spells (n = 224, mean 1.79 h), not only full-start ones (n = 177, mean 1.04 h). The full-start-only sample under-predicts the trace's outage time badly (§2.2, §2.4), because relapse spells from a depleted fleet are real launch-unavailability time. |
| **M2** Pooling inflates us-west-2c about 2×; asymmetric bracket | Verified with T1: pooled gives 0.34 vs 0.21 observed (×1.6), and also *under*-predicts us-east-2a (0.12 vs 0.29) | Partly accepted. Pooled stays the default: it is in band in all three AZs, the simulated pools are not trace AZs, and the bias is two-sided. The bracket is now symmetric (×0.5 / ×2); per-AZ sets are available as a sensitivity. |
| **M3** Un-windowed hits 28–55% by N; severity drift; V1/V2 non-monotone | Verified exactly (0.278 / 0.376 / 0.514 / 0.553; 23.85 → 15.55 per day; 52.4% at h = 3) | Trigger kept, consequences documented (§3.1), with new evidence (predictive check; the 1-node 16.8% check). Non-monotonicity **fixed** by the scale-1 opener construction (§3.3, nesting in 6,000/6,000 reps). |
| **M4** OPF falls back at kill; oracle `until` and herd; on-demand availability for p5 | Verified (OPF has no `replace_at`; the builder rejects it; `can_launch` returns the window end) | Fixed: OPF `replace_at`; 180 s probe (Karpenter TTL) replaces the oracle; on-demand scarcity bracket V1-od (Stage 1b). |
| **M5** V0 reuse impossible; event-conditioned strips `unavailable`; nested axis and paths | Verified (`ff_env_section` copies only 4 keys; `_axes` handles only top-level lists; only `process.fit`/`file` resolved) | Accepted: reuse dropped; the planner fixes in §4.4 are assigned to WP D with tests. |
| **M6** `golden_capture` rewrites all fixtures | Verified (capture writes every fixture and the global commit) | Accepted: single-fixture capture with a per-fixture commit and a byte-identity assertion (C3). |
| **M7** Flag edge cases undefined | – | Accepted: §6.3 defines ∞/None handling, the F-R(c) denominator, tolerance-aware F-R(b), and h\* censoring for infeasible cells. |
| minor 1 Overlapping-bin likelihood; dropped censored spells; `argmax` | Verified (overlapping bins) | Fixed: exact tent likelihood, truncated to K ≥ 1, censored spells kept, never-full trace handled. |
| minor 2 `scale` vs explicit `unavailable_s` | Verified | One rule: scale applies (§3.2). |
| minor 3 x1.25/x1.5 counts | Verified | Stage 1 headroom is explicit (+1 only). |
| minor 4 Refusal-wait pairing | Verified (`Unavailable` holds no slot) | Removed from the summary contract; derived in analysis by documented FIFO matching (§3.4). |
| minor 5 Tie order | Verified (step 2 before step 6) | Stated (§3.4). |
| minor 6 `usable` side effects | Checked: only hollow markers (`compute.py:72`, `figs.py:147`) | No filtering; reports count non-usable rows per variant (§3.6). |
| Q1–Q10 recommendations | – | Adopted, except **Q3** (all T1 spells rather than full-start only, evidence in §2.4) and **Q4** (symmetric bracket kept even with T1, as the coordinator decided, because the pooled bias is two-sided). |

**Findings rejected:** none outright. Two are modified with evidence:
- **M1:** use all T1 spells, not only full-start.
- **M2:** keep the pooled default with a symmetric bracket rather than switching to per-AZ, since the bias runs both ways and the target AZ is not in the trace.

## Appendix B. Reproduction

From the repo root, with `.venvs/tools/bin/python -I`:

```
docs/design/availability_fit/t1fit.py data/raw/skypilot-repo docs/design/availability_fit/results/t1fit.json
docs/design/availability_fit/predcheck.py data docs/design/availability_fit/results/t1fit.json 300
docs/design/availability_fit/coverage.py data/env/fit_pooled.json docs/design/availability_fit/results/t1fit.json 2000
docs/design/availability_fit/trigger_math.py data/env/fit_pooled.json
```

Outputs are committed under `docs/design/availability_fit/results/`. They are derived summaries; raw data stays in the gitignored `data/`.
