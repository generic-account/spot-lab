# Design: spot launch unavailability after eviction events

Status: **draft rev. 3.**
- It answers the G0 round-2 review (Codex, of 529835c: 3 critical findings, 6 majors, minors) in **Appendix B**.
- Appendix A keeps the round-1 answers, amended where round 2 changed them.
- It is a spec only; no simulation code changes.

**Inputs:**
- arch.md §5.2, §6.2–6.3, §12.2–12.3;
- docs/schemas.md §0.5, §2, §5, §6.5, §6.7;
- `data/env/README.md`;
- `spotlab-core/src/{env/availability.rs, traits.rs, types.rs}`;
- `spotlab/src/{policy/mod.rs, driver/ctx.rs, driver/mod.rs, driver/record.rs, driver/build/{mod.rs, manifest.rs}}`;
- `spotlab/tests/golden.rs`;
- `tools/planner/plan/{cells.py, candidates.py, reduction.py}`;
- `analysis/{stats.py, estimators.py}`;
- the F1/F2 v3 plan.

**Analysis:** `docs/design/availability_fit/` (scripts and `results/`; see its README).

**Owner decision (binding):**
- After a pool eviction event, the pool refuses spot launches for a window fitted to the trace.
- Bracket: always available / ×0.5 / ×1 / ×2.
- On C2, the coordinator directs: decide on correctness and realism, not simplicity. The default is the fully specified on-demand fallback + rebalance state machine. Wait-out without fallback is a named sensitivity.

## 0. Summary

| Question | Rev. 3 answer |
|---|---|
| What is measured? | **T1, time to observed net recovery.** It runs from the tick of a net fleet drop (no spell open) to the first later tick with a net count increase. Calling this "the pool's spot capacity was unavailable" is an **assumption**: net counts can hide a successful launch when another node dies in the same tick, and the collector's retry cadence and latency are unknown and not bounded by the data. |
| Fitted numbers (empirical, the default) | Pooled 4-node trace, n = 224 (2 right-censored): **median 30 min (95% CI 25–35); mean 1.73 h over completed spells (0.90–2.86 h), 1.79 h with the 2 censored spells at their elapsed length (a lower bound on that mean); p90 2.0 h**. Per AZ medians: 30 / **10** / 32.5 min (us-east-1f / us-east-2a / us-west-2c; Kruskal–Wallis p = 0.023). An independent 1-node trace at 32 s resolution: median 24 min, n = 202. |
| Lognormal (smoothed alternative) | Refit with the analytic lognormal partial integral: pooled **μ 7.43 [7.25, 7.59], σ 1.33 [1.11, 1.54]**. Rev. 2's σ = 1.72 came from a coarse quadrature and is withdrawn, together with the "σ demonstrates tail misfit" argument. The empirical distribution stays the default on non-parametric grounds: the refitted lognormal gives a mean of 1.12 h and P(> 13 h) = 0.6%, against an empirical 1.73 h and 2.2%, so it would thin the tail that drives outage time. |
| Pooled or per-AZ? | Pooled stays the default as a **transfer anchor**: the simulated pools are not trace AZs. The bracket is a sensitivity, not a proven envelope: the pooled below-target medians would need factors of 0.62–2.42 to match each AZ, and pooled zero-capacity time in us-east-2a (0.04) lies outside the predictive band (observed 0.25). |
| Trigger | `reference_loss`, n_ref = 4, an independent keyed draw. Kept for its pool-level meaning and for CRN across candidates. **The predictive check does not validate the trigger choice** (§2.4). |
| Overlap | `no_extend`: the coherent use of episode-level T1 samples, which already contain the effect of later drops. The data do not identify the physical overlap mechanism. |
| Bracket | Scale-1 openers fixed; scale s stretches each opener; windows union. Coverage is nested **pointwise**. |
| Refused launches | Policies see `until = now + 180 s` (probe; Karpenter's offering-cache TTL), not the window end. |
| **OPF (C2)** | **Option (a), recommended and default.** On-demand fallback plus rebalance-to-spot, as a fully specified per-fallback state machine (§3.5). Ownership commits to the new spot instance at its readiness. Active recovery has priority, the budget is fixed per role, configured on-demand capacity is never touched, and stale timers are fenced by generation. Additions: `InstanceView.launched_s`, `RecoveryPolicy::on_drained`, and `LaunchRequest.purpose`. **Option (b)** (wait-out, no on-demand fallback; ASG-like) is the named sensitivity `od_fallback = false`. |
| Stage 1 | Gate core: 12 pre-declared candidates (2 shapes × 3 fleet classes × {drain@notice, OPF@notice standby 1}) × 9 reps (3 selection + 6 held-out) × 4 variants at h = 10 = **432 runs ≈ 22 CPU-h**. Run alongside, not gated: outer hazard cells (h = 3, 30; V0, V1; 432 runs), the OPF sensitivities and bridge (216 runs), and failure-free references (54 runs). **Whole pre-declared set ≈ 1,134 runs ≈ 57 CPU-h.** It is a **finite-horizon pilot** (3.9 regime cycles < 20), with an early/late diagnostic. |
| Decision rule | Two pre-declared primaries at V1: **P1**, the held-out cost of the selection-chosen envelope point (F1), and **P2**, the change in failure-aware vs failure-agnostic relative regret (F2). Both use paired log-ratio contrasts with the `ratio_ci_delta` linearization. Materiality 5%. Feasibility flips use resolved Q intervals. Break-even uses a per-h classification without interpolation. No permutation test. |

## 1. Problem

- Today a spot replacement launch always succeeds, then goes through pending, boot, weight load and init, even inside a reclaim storm.
- The F1/F2 v3 `windowed` availability is inert.
- Under the pooled regime fit, about 99% of hazard falls in short turbulent episodes. 86% of kills hit replacements, in proportion to their share of exposure.
- Real EC2 rejects spot launches with insufficient-capacity errors in exactly these windows.
- **Hypothesis (tested in §6, not claimed):** today's model overstates churn and understates capacity holes, and probably understates the value of on-demand fallback, standby and on-demand-base fleets.

## 2. What the traces support

### 2.1 Data inventory

| Set | Type | Period / tick | Pools | Use |
|---|---|---|---|---|
| `preemption/4-node/aws-08-03-2023` | p3.2xlarge (V100) | 12.7–17.8 d, 300 s | us-east-1f, us-east-2a, us-west-2c | Primary (also the hazard fit's data) |
| `preemption/1-node/aws-04-22-2023` | p3.2xlarge | 7.4 d, 32 s | 4 AZs | Corroboration |
| `preemption/1-node/aws-04-19-2023` | r5.16xlarge | 6.3 d, 34 s | 3 AZs | Instance-type contrast |
| `availability/{1,16}-node/*` | p3/p2 launch probes | 11–45 d | 3–9 AZs | Unconditional outage spells |

- No dataset records preemptions and launch probes in the same pool at the same time, so the causal coupling is assumed.
- The collector's retry cadence and launch latency are undocumented. **The data give no bound on collector latency.** Rev. 2's "a few minutes" is withdrawn: the fact that 4.9% of spells are ≤ 5 min and that CPU re-acquisition takes 7–9 min shows only that short recoveries happen, not how much latency the long ones contain.

### 2.2 Spell definition and estimator (`t1fit.py`)

- **T1 spell.** After the first tick at target:
  - a spell opens at a net drop while no spell is open;
  - it closes at the first later net increase;
  - drops inside a spell do not open or extend anything;
  - spells still open at the trace end are right-censored (2 pooled, 2 in the 1-node data);
  - traces that never reach target yield no spells.
- **All spells, including those opening from a depleted fleet**, are used.
  - The cleanest comparison is within the same AZ and trigger mode (design trigger, `predcheck.txt`). All-spells vs full-start-only, statistics in the 5–95% band out of 5:

    | AZ | All spells | Full-start only |
    |---|---|---|
    | us-east-1f | 5/5 | 3/5 |
    | us-east-2a | 5/5 | 3/5 (below-target 0.04 vs observed 0.29) |
    | us-west-2c | 4/5 | 3/5 |

  - Depleted-start spells are longer: median 55 vs 25 min, MWU p = 0.035.
- **Likelihood (lognormal alternative only).**
  - Kill phase is uniform in its bin and independent of duration, so P(K = k | D = d) = tent(d/Δ − k).
  - P(K = k) = G(k+1) − 2G(k) + G(k−1), with G(x) = (1/Δ)∫₀^{xΔ} F.
  - **G is evaluated analytically:** ∫₀^T F = T·Φ(z) − e^{μ+σ²/2}·Φ(z − σ), with z = (ln T − μ)/σ. It was checked against adaptive quadrature to 1e-11.
  - Truncated to K ≥ 1 (net-count masking). Censored spells contribute P(K > k)/P(K ≥ 1).
  - Parametric CIs: 1,000 bootstrap refits. Empirical median and mean CIs: 4,000 nonparametric resamples of spells.
- **Net-count masking beyond K = 0** (a death and a relaunch in the same tick) is not modelled by the likelihood. It is part of the "observed net recovery" caveat.

### 2.3 Results (`results/t1fit.txt`)

| Set | n (cens.) | Median, emp. (95% CI) | Mean: completed / incl. censored | p90 | Max | Lognormal μ [CI], σ [CI] |
|---|---|---|---|---|---|---|
| us-east-1f | 74 (1) | 30 min (25–47.5) | 2.6 h / 2.7 h | 3.9 h | 68.3 h | 7.65 [7.28, 7.99], 1.55 [1.14, 1.94] |
| us-east-2a | 46 (1) | 10 min (10–25) | 2.6 h / 2.5 h | 2.2 h | 86.3 h | 6.80 [6.05, 7.32], 1.67 [1.03, 2.51] |
| us-west-2c | 104 (0) | 32.5 min (25–45) | 47 min / 47 min | 1.5 h | 5.75 h | 7.48 [7.29, 7.67], 0.96 [0.82, 1.09] |
| **Pooled** | **224 (2)** | **30 min (25–35)** | **1.73 h / 1.79 h** | **2.0 h** | 86.3 h | **7.43 [7.25, 7.59], 1.33 [1.11, 1.54]** |
| 1-node V100 (32 s) | 202 (2) | 24 min (18–30) | 1.36 h / 1.36 h | 2.4 h | 20.5 h | 7.32 [7.12, 7.53], 1.49 [1.33, 1.64] |

- **Censored spells.** Two censored spells (2/224 of the mass) carry elapsed lengths. The mean with censored spells at their elapsed length is a lower bound on the all-spells mean; the completed-only mean is not a bound either way, and nothing bounds the mean from above, since a censored spell could have lasted arbitrarily long. The empirical sampler (§3.2) draws censored spells at their elapsed length. That is stated as an assumption, and it shortens the extreme tail.
- **Heterogeneity.**
  - Across AZs: Kruskal–Wallis p = 0.023.
  - Leave-one-AZ-out: us-east-2a differs (p = 0.0085); us-east-1f (p = 0.10) and us-west-2c (p = 0.57) do not.
- **Lognormal vs empirical (pooled):** median 28 vs 30 min, mean 1.12 h (95% CI 0.82–1.56) vs 1.73 h, p90 2.6 vs 2.0 h, P(> 13 h) 0.6% vs 2.2%. The lognormal underweights the extreme tail, which is why it is only an alternative.
- **Drop count.** T1 correlates with drops inside the spell (Spearman 0.41). That is partly endogenous, and it is not used as evidence about overlap.

### 2.4 Environment-only predictive check: scope narrowed

`predcheck.py`, 300 reps per arm:
- regime fit per AZ at its own h;
- a 4-node fleet;
- windows from T1 samples, `no_extend`, scale 1;
- losses outside windows back after 150 s;
- observed at 300 s ticks.

| AZ | Observed below / zero | Own-AZ all spells (design trigger) | Pooled all spells (design trigger) |
|---|---|---|---|
| us-east-1f | 0.69 / 0.62 | 0.65 [0.51, 0.79] / 0.51; 5/5 | 0.55 [0.38, 0.73] / 0.40; 4/5 |
| us-east-2a | 0.29 / 0.25 | 0.24 [0.05, 0.45] / 0.16; 5/5 | 0.12 [0.05, 0.32] / **0.04 (outside band)**; 4/5 |
| us-west-2c | 0.21 / 0.16 | 0.18 [0.14, 0.22] / 0.09; 4/5 | 0.34 [0.18, 0.53] / 0.25; 4/5 |

**What it shows:**
- The T1 window model with own-AZ samples is **in-sample consistent** with each AZ's marginal outage statistics.
- Including depleted-start spells is needed (§2.2).
- Pooled samples are biased per AZ in both directions.

**What it does not show:**
1. **The bracket covers AZ differences.** The check ran at scale 1 only. Matching medians would need factors of 0.62–2.42, and duration scaling need not scale downtime proportionally.
2. **The trigger rule.** The "coupled" arm couples to *live* simulated nodes. That is fleet-state dependent and is not the rejected virtual-slot rule. Five marginal statistics say little about timing conditional on a victim, which is what matters for OPF@notice.
3. **The 1-node 16.8% short-recovery fraction** mixes windowed and un-windowed cases. Rev. 2's use of it as trigger evidence is withdrawn.
4. **Overlap mechanism.** The `union` arm is a flawed prototype: a later window does not delay launches already queued for the old end, and a launch due after the 150 s delay ignores a newer window. It is no longer cited as evidence.
5. **Independence.** Hazard fit, durations and comparison data all come from the same traces.

WP V1 reruns the check through the shipped Rust `Windowed`, with a common exogenous stream, launch-time availability checks and event-keyed duration draws. It is a regression and consistency check, not validation.

### 2.5 Coverage implied at F1/F2 scale (`coverage.py`)

Pool window coverage over [1 h, 13 h), pooled fit; medians [p10, p90]:

| h | Windows / run | ×0.5 | ×1 | ×2 |
|---|---|---|---|---|
| 3 | 2.0 | 6% [0, 19] | 11% [0, 35] | 19% [0, 54] |
| 10 | 3.1 | 11% [3, 31] | 20% [5, 53] | 34% [9, 77] |
| 30 | 3.9 | 15% [5, 38] | 28% [9, 63] | 46% [16, 84] |

`coverage.py` checks ordered total lengths. Pointwise nesting holds by construction (§3.3), and WP B tests it as a property.

### 2.6 Verdict on fit feasibility

**Fitted:** the distribution of time to observed net recovery for p3.2xlarge spot fleets in three AWS AZs in 2023. The empirical median is known to about ±15%, and an independent 1-node trace agrees within 20%.

**Not identified:**
1. collector latency vs capacity;
2. transfer to the simulated pools (dominant);
3. the causal coupling and trigger;
4. the overlap mechanism;
5. partial recovery after the first relaunch.

**Label results:** "post-eviction windows fitted to SkyPilot p3.2xlarge 2023 traces (time to observed net recovery, interpreted as launch unavailability); transfer to modern GPU pools assumed".

## 3. Semantics

The design extends `Windowed`. The new behaviour is reached only through `unavailable.params`; the legacy forms keep their semantics.

### 3.1 Trigger: reference loss (exogenous)

```
v_e = keyed_uniform(rep_seed, ["unavail_trigger", pool, U(event_id)])  <  p_trig(s)
p_trig(fraction f) = 1 − (1 − f)^n_ref  (n_ref = 4);   p_trig(count c ≥ 1) = 1
cap_to events: never trigger (outcome NotApplicable)
```

- **Explicit `unavailable_s`** on a non-`cap_to` event always triggers with d = `unavailable_s` (× scale). Explicit `unavailable_s` on a `cap_to` event is a **config error**, so there is no precedence question.
- **Pool-level meaning.** A window means "the pool's capacity is exhausted for a while". That is a property of the pool, not of our fleet, so it must not depend on the candidate. Hence the exogenous draw and CRN.
- **Rate.** λ·E[1 − (1−f)⁴] is what the regime fit identifies, conditioned on losses of a 4-node fleet.
- **Consequences (exact, `trigger_math.py`).** P(no window | the event hit our fleet of N):

  | N | 1 | 2 | 4 | 8 | 16 | 24 |
  |---|---|---|---|---|---|---|
  | P(no window) | 0.278 | 0.319 | 0.376 | 0.444 | 0.514 | 0.553 |

  - Turbulent episodes with no trigger: 52% (h = 3), 25% (h = 10), 10% (h = 30).
  - The trigger rate drifts −35% as the severity mean goes from 0.01 to 0.5. The manifest records it.
  - These are model properties, stated without a claim that the data confirm them.
- **Trace replays:** `auto` resolves to `every_event`.
- **Coverage of pools.** Windows open in every universe spot pool; on-demand pools get no events.

### 3.2 Duration

```
u_e = keyed_uniform(rep_seed, ["unavail", pool, U(event_id)])
d_e = Q_set(pool)(u_e)      # empirical: sorted samples (completed + censored at elapsed), index ⌊u·n⌋
```

- `lognormal` is an alternative: Q = exp(μ + σΦ⁻¹(u)).
- Window: `[start, end)`, with start = t_s (`window_start = "event"`) and end = t_s + nominal_lead + s·d_e.
- No truncation at the run end.

### 3.3 Overlap and bracket (pointwise nested)

1. **Openers are decided at scale 1.** A trigger opens iff t_s ≥ end₁ of the last opener; otherwise it is Suppressed.
2. **Scaling.** At scale s, each opener contributes its **raw interval** I_e(s) = [start_e, t_e + lead + s·d_e), and the pool's unavailable set is the union of these.
   - For s₁ < s₂, I_e(s₁) ⊆ I_e(s₂) for every opener, so the unions nest pointwise.
3. **Logged vs merged.**
   - Raw intervals are logged per opener.
   - Coverage counters integrate the merged union.
   - **Refusal provenance:** a refusal at t is attributed to the opener whose raw interval contains t with the latest end (ties: lowest event id).
4. **Why `no_extend`.** T1 is an episode-level quantity: the effect of later drops is already inside it. Re-extending at each drop would double-count. That is the whole justification; no physical claim is made.

### 3.4 Refused launches (all policies)

- `Availability::can_launch` returns the true window end and the reason. **The driver returns `LaunchOutcome::Unavailable { until: now + probe_s }` to the policy**, with `probe_s = 180 s`.
  - **Source:** Karpenter AWS `UnavailableOfferingsTTL = 3 * time.Minute`.
  - `probe_s = "oracle"` exists only for regression tests.
- **Herds.** Refusals from the same event share a probe phase and retry together. That is realistic: Karpenter's cache is per offering, so all pending capacity retries when the offering's TTL expires.
- **Double counting.** The probe adds on average about 90 s after a window ends. T1 already includes collector retry delay of unknown size, so this may double-count up to about 90 s. It is stated, not corrected.
- **Ties.** At equal t, pool events are processed before timers.
- **Refusal wait** is not a summary contract. Analysis estimates it by FIFO matching of `launch_unavailable` rows (which gain `details.key_ns`) to later `launch` rows of the same (pool, key_ns). This is **approximate even for the built-in policies**: timer subjects interleave, and one subject can log several refusals.

| Policy | Refused spot launch |
|---|---|
| `drain`, `replay` (at kill / notice) | Probe the same spot pool every 180 s |
| `overprovision_fallback` (OPF) | §3.5 |
| Migration and hybrid | As drain/replay |

### 3.5 OPF: on-demand fallback and rebalance-to-spot (option (a), default)

**Why (a).** It matches what the main serving orchestrators do when spot is refused:
- **SkyServe** with `dynamic_ondemand_fallback: true` launches on-demand replicas and terminates them once enough spot replicas are ready (SpotHedge, arXiv 2411.01438 §3–4).
- **Karpenter** falls back to an on-demand offering when spot offerings are unavailable. Its disruption flow pre-spins replacements, waits until they are ready, then deletes and drains.

Without a return path, fallback absorbs the fleet into on-demand (rev. 1 C2). With an underspecified return path it double-replaces (round 2 C2). The state machine below is the specification.

**Scope and ownership.**
- OPF keeps a table `fb: BTreeMap<InstanceId, Fallback>`. Its keys are the on-demand instances that **OPF itself launched as fallback** for a refused active spot replacement (`purpose = Fallback`).
- Configured on-demand capacity (`on_demand_base`, the on-demand share of `spot_fraction`, and its replacements) is never in `fb` and never rebalanced. On-demand pools have no eviction events, so a fallback instance o ends only by OPF's own terminate.

**Per-fallback states:**

| State | Meaning | Owned instances |
|---|---|---|
| `Serving { gen }` | o launched or ready; a probe timer is armed for generation `gen` | o |
| `Prespin { gen, r }` | Spot replacement r launched (`purpose = Rebalance`), not yet ready | o (serving), r (owned by rebalance) |
| `Draining { r_committed }` | r became ready and was committed; o drained | o only (r is now an ordinary active) |
| (removed) | o terminated | – |

**Transitions:**

1. **Fallback creation** (`replace_active`, spot refused, on-demand accepted with id o): insert `fb[o] = Serving { gen: 0 }` and arm a probe at `o.launched_s + rebalance_cooldown_s + probe_s`.
   - `launched_s` (new in `InstanceView`) is the time the launch was accepted.
   - Timer tags encode (o, gen) through a tag table.
2. **Probe timer (o, g).** **Stale timers:** if `fb[o]` is absent, or its state or `gen` ≠ g, ignore. Otherwise in `Serving`:
   - **(a) Active recovery has priority.** If role R has a *deficit* (D below > 0) or any pending active retry, re-arm at now + probe_s (gen + 1).
   - **(b) Budget.** If the number of R's entries in `Prespin` or `Draining` ≥ B_R, re-arm likewise. B_R = max(1, ⌈0.10 · N_target(R)⌉), where N_target is the configured active count, fixed per role.
   - **(c) Launch.** Otherwise launch spot r for role R (same type, `standby = false`, `purpose = Rebalance`).
     - Accepted with id r: go to `Prespin { gen + 1, r }` and record `owner[r] = o`.
     - Refused: re-arm at now + probe_s (gen + 1).
   - **Deficit D(R)** = N_target(R) − #{actives of R, not standby, not noticed, not draining, state ∈ {pending, booting, loading, ready}, excluding instances owned by `Prespin` entries}.
3. **`on_notice(r)` or `on_kill(r)` with `owner[r] = o` in `Prespin` (abandon).**
   - The ordinary OPF notice and kill handling is **skipped** for r: no standby promotion, no replacement.
   - Terminate r at the notice, which is billed; this mirrors Karpenter deleting an interrupted node claim. At a kill there is nothing to terminate.
   - Back to `Serving { gen + 1 }`, with a probe at now + probe_s. o kept serving throughout, so the logical replica never lost capacity.
4. **`on_ready(r)` with `owner[r] = o` in `Prespin` (commit).**
   - If r already has a notice deadline, apply rule 3.
   - Otherwise: **commit**. Remove `owner[r]`; r becomes an ordinary active of R. o moves to `Draining`:
     - if o is ready: `ctx.drain(o)` (no new admissions);
     - if o is not yet ready: `ctx.terminate(o)`, and remove the entry.
   - Arm the drain-timeout timer at now + `rebalance_drain_timeout_s`.
5. **After commit.** r is ordinary: a later notice or kill on r goes through the ordinary OPF path (standby promotion, else `replace_active`, possibly creating a new fallback o'). **o is never restored.** Its drain completes regardless, as in Karpenter, where a deleted node is not revived. This rule removes the double-replacement path: before commit only o carries the logical replica, after commit only r does.
6. **`on_drained(o)`** (new optional `RecoveryPolicy` callback; the driver emits it once, when a drained instance has `queued + running = 0`): `ctx.terminate(o)` and remove the entry.
7. **Drain timeout (o)**, ignored if stale: `ctx.terminate(o)`. Remaining requests fail with `FailKind::Terminated` and are resubmitted through `on_failed` → `ctx.resubmit` (the existing path). Remove the entry.
8. **Run end.** Entries are left as they are. Billing is per instance as usual.

**Interaction with the ordinary OPF path:**
- Notices and kills of instances not in `owner` behave exactly as today, except that `replace_active` inserts a fallback entry when it launches on-demand.
- Standby replenishment is spot-only with probe retries. Standbys never fall back to on-demand.
- OPF also gains `replace_at = "kill" | "notice"`. The canonical field is `[candidate].replace_at`, as for drain and replay. The builder's OPF rejection is lifted. At a notice with no ready standby, OPF calls `replace_active` at the notice.

**Parameters** (`[candidate]` fields, OPF only):

| Field | Default when absent | v4 value | Source |
|---|---|---|---|
| `rebalance` | `"none"` (legacy = v3 OPF exactly) | `"spothedge"` | SpotHedge; Karpenter |
| `rebalance_probe_s` | 180 | 180 | Karpenter `UnavailableOfferingsTTL` |
| `rebalance_cooldown_s` | 0 | 0 (sensitivity 900) | SpotHedge has no fallback cooldown; Karpenter `consolidateAfter: 0s` |
| `rebalance_budget_frac` | 0.10 | 0.10 | Karpenter default budget `nodes: 10%` |
| `rebalance_drain_timeout_s` | 600 | 600 | **SpotLab choice** (unsourced; see Q13) |
| `od_fallback` | true | true (sensitivity false = option (b)) | – |

Absent fields are skip-serialized, so legacy and v3 manifests are unchanged. The per-instance probe, the launch-age cooldown and the role budget are SpotLab's mapping of those mechanisms, not copies of any one implementation.

**Option (b) as a sensitivity (`od_fallback = false`).** `replace_active` launches spot only and probes. The standby still promotes.
- **Lost realism:** the "fall back to on-demand" behaviour of SkyServe and Karpenter.
- **Real systems that behave this way:**
  - AWS EC2 Auto Scaling mixed-instances groups keep fixed on-demand and spot proportions and, on insufficient spot capacity, "keep trying to launch from other Spot Instance pools" (AWS ASG user guide);
  - SkyServe with `dynamic_ondemand_fallback` unset (fallback is opt-in).
- In the candidate set, the mixed fleets (`on_demand_base = n_min`, `spot_fraction = 0.5`) remain the static on-demand hedge either way.

**Instrumentation (all driver-side):**
- `LaunchRequest.purpose ∈ {Initial, Replacement, Standby, Fallback, Rebalance}`. The default is `Replacement` for policy launches; the driver sets `Initial`. It is recorded in `instances.jsonl` and is skip-serialized only where the outputs contract allows (§5).
- `instance_events` gains `rebalance_launch`, `rebalance_commit`, `rebalance_abandon` and `drain_timeout` rows, emitted by the driver from policy calls tagged through `purpose` and the new callbacks.

**Realized spot share (per role, [t_warm, t_end)):**
- numerator: ∫ #{instances that are active (not standby), ready, not draining, market = spot} dt;
- denominator: the same without the market condition;
- **null when the denominator is 0.**
- Also reported:
  - `od_fallback_instance_s`: ∫ #{instances with purpose = Fallback, from launch to terminate} dt, which is billed time;
  - deficit-seconds: ∫ max(0, D(R)) dt.
- Reported in the summary block `fleet_mix` (§5) for **every v4 run, V0 included**.
- Envelope points with realized share < 0.9 × configured are marked "spot-degraded".

**On-demand availability bracket (V1-od).** `launch.on_demand.in_spot_window = { p_available = 0.0 }` refuses on-demand launches of type T in zone Z while T|Z|spot is in a window. Refused fallbacks then probe both markets.

### 3.6 Notice, pending, startup

- Windows open at t_s, so a notice-time spot replacement triggered by the same event is refused.
- Window ends use the nominal lead.
- Ready ≥ window end + probe phase + pending + boot + load + init.

### 3.7 Interaction with eviction processes

| Process | Trigger |
|---|---|
| `regime_compound_k2` | `reference_loss` |
| `trace` | `every_event`, explicit `unavailable_s` × scale |
| `cap_to` | Never (NotApplicable) |
| `event_conditioned` | Count k ≥ 1, so p = 1. Event arms carry `unavailable` and `launch` (§4.4). |

- `usable` changes no filtering.
- Reports count non-usable rows per variant, plus the low-cycle diagnostic (§6.4).

### 3.8 CRN and determinism

- **Keys.**
  - `["unavail_trigger", pool, U(event_id)]` is new; register it in schemas §0.5 with a test vector.
  - `["unavail", pool, U(event_id)]` is reused.
  - `["od_in_window", pool, key_ns, U(slot), U(attempt)]` is new.
- **What CRN covers.** Windows are identical across candidates and variants up to scale. **Victims and launch attempts are not.** Rebalance and refusals change slot occupancy and attempt counters, so exogenous draws matching does not imply matched victims. Comparisons are paired on seed, workload and a fixed universe. Analysis verifies that the `pool_event` stream (event ids, times, severities) is identical across the paired runs, and a mismatch is an error.
- **Shocks.** Per-pool by default; `shock_coupled` keys on the shock id.

### 3.9 What this model is not

- Not partial capacity.
- Not regime-coupled.
- Not fitted to target types.
- Not on-demand scarcity, except V1-od.
- Not partial recovery after the first relaunch (Q12).

## 4. Configuration and contracts

### 4.1 run.v2 `[environment]`

```toml
availability = "windowed"
unavailable = { params = "<abs path>/availability/skypilot_p3_2023_v3.json",
                params_sha256 = "<hex>", scale = 1.0 }
# overrides: trigger, n_ref, overlap, duration, parameter_set, shock_coupled, probe_s = 180.0 | "oracle"
launch = { on_demand = { in_spot_window = { p_available = 0.0 } } }   # V1-od only
availability_window_start = "event"
```

- **Integrity.** spotlab-run reads the params file **once into a byte buffer**, verifies its SHA-256 against `params_sha256`, and parses **that buffer**. A mismatch is refused.
- **Identity.** The hash sits in the raw `environment` table, so it enters `env_id`, `run_id` and the planner key.
- **Legacy forms** (`from_fit`, `samples_s`) are unchanged.

### 4.2 Input file `env.availability.v3`

As rev. 2's v2 schema, with these changes:
- `"unit": "time_to_observed_net_recovery"`;
- `"interpretation_assumption"`;
- lognormal fields from the analytic fit;
- `samples_s` plus `censored_s` kept separately (the sampler merges them, §3.2);
- `diagnostics.empirical_ci`;
- caveats:
  - "net counts can hide launches";
  - "collector latency unknown and unbounded by the data";
  - "censored spells sampled at elapsed length";
  - "partial recovery not modelled".

### 4.3 Trait and type changes (spotlab-core)

```rust
pub enum WindowOutcome {
    NotApplicable,                                   // AlwaysAvailable, legacy forms, cap_to
    NotTriggered,
    Suppressed { open_until: Time },                 // open_until = end₁ of the open opener
    Opened { start: Time, end1: Time, end: Time, d_s: f64, u: f64, set: SetId },  // raw interval
}
pub enum UnavailReason { Window, Cap, LaunchDraw, OdInSpotWindow }
pub enum LaunchDecision { Now, At(Time),
    Unavailable { until: Time, reason: UnavailReason, window_event: Option<EventId> } }
pub trait Availability: Send {
    fn on_event(&mut self, ev: &PoolEvent) -> WindowOutcome;            // was ()
    fn can_launch(&mut self, t: Time, key: &LaunchKey, live_in_pool: u32) -> LaunchDecision;
    fn coverage(&self, pool: &PoolKey) -> CoverageAcc { CoverageAcc::default() }
    fn info(&self) -> serde_json::Value { serde_json::Value::Null }
}
// types.rs
pub struct InstanceView { /* existing */ pub launched_s: Time }   // time the launch was accepted
pub enum LaunchPurpose { Initial, Replacement, Standby, Fallback, Rebalance }
pub struct LaunchRequest { /* existing */ pub purpose: LaunchPurpose }   // serde default Replacement
// traits.rs, RecoveryPolicy
fn on_drained(&mut self, _ctx: &mut dyn Ctx, _inst: InstanceId) {}   // default no-op
```

- **Coverage accumulation.**
  - Openers arrive in nondecreasing start order (start = t_s, or t_s + nominal lead).
  - `Windowed` therefore keeps, per pool, an incremental merged-union accumulator: the current segment plus closed length, clipped separately to [t_warm, t_end) and [0, sim_end].
  - This happens at open time, so pruning expired windows loses no history.
- **`on_drained`** fires once per drained instance, at the first t when `queued + running = 0` after `drain`, including at once if it is already idle. Instances drained by other policies get the same callback, which their default no-op ignores.
- `AlwaysAvailable` and every test double are updated.

### 4.4 experiment.v3 and planner

| Item | Spec |
|---|---|
| Path and hash | Resolve `unavailable.params` like `process.fit`, compute and write `params_sha256`. The burst bundle includes `data/env/availability/`. |
| Nested axis | `unavailable.scale` lists become axis `environment.unavailable.scale` (whitelist only). |
| Robustness alternative | `unavailable_scale = v`; `availability = "always"` strips `unavailable`, `launch` and `availability_window_start`. |
| Event-conditioned arms | `ec_env_section()` copies `unavailable` and `launch`. **`ec_key` = hash(base-arm pairing key, the canonical event-arm `[environment]` section actually emitted)**, so two scales never share an event-arm key while base arms stay paired. Warn when `h_rec_s` < p90 × scale. |
| OPF axes (`candidates.py`) | Add OPF to `REPLACE_AT_POLICIES`. Add `POLICY_PARAMS["overprovision_fallback"] = (rebalance, rebalance_probe_s, rebalance_cooldown_s, rebalance_budget_frac, rebalance_drain_timeout_s, od_fallback)` and extend `_policy_tables` so the parameter axes apply to OPF, not only migration policies. Values are validated (enums, non-negative, budget in (0, 1]). |
| Dedup guard | `_drop_opf_without_standby` is refused with `unavailable.params`. |
| Outputs flag | v4 specs set `[outputs] fleet_mix = true` in every variant (§5). |
| V0 reuse | Dropped; V0 runs fresh. |
| Ledger | Columns: `availability_scale`, `availability_params_sha`, `availability_trigger`, `realized_spot_share_<role>`, `od_fallback_instance_s`, `deficit_s_<role>`, rebalance counts. |

## 5. Outputs (outputs.v1, additive)

| Where | Addition | Emitted when |
|---|---|---|
| `pool_event` rows | `details.window`: `{outcome: opened, start_s, end_s (raw, scaled), end1_s, d_s, u, set}`, `{outcome: suppressed, open_until_s}`, `{outcome: not_triggered}` or `{outcome: not_applicable}` | `params` set |
| `launch_unavailable` rows | `details.reason`, `details.window_event_id`, `details.retry_at_s`, `details.key_ns` | New binary |
| `instances.jsonl` | `purpose` | Absent when `Replacement` or `Initial`, so the existing goldens are unchanged |
| `instance_events` kinds | `rebalance_launch`, `rebalance_commit`, `rebalance_abandon`, `drain_timeout` | OPF with rebalance |
| `summary.availability` | Below | `params` set |
| `summary.fleet_mix` | Per role: `realized_spot_share` (or null), `od_fallback_instance_s`, `deficit_s`, rebalance `{launched, committed, abandoned, drain_timeouts}` | `[outputs] fleet_mix = true` (any availability) |

Both new summary keys are optional entries in `SUMMARY_V1_KEYS`.

**`summary.availability.per_pool[pool]`.** Every counter exists in two scopes, by event or refusal time:
- `_window`: [t_warm, t_end);
- `_run`: [0, sim_end].

The counters are `events`, `opened`, `suppressed`, `not_triggered`, `not_applicable`, `coverage_s` (merged union, clipped) and `refusals` (reason = window).

**Invariants** (`validate_run_dir`), each checked only in its declared scope:
1. `opened_x + suppressed_x + not_triggered_x + not_applicable_x = events_x`.
2. `events_window = summary.per_pool[pool].pool_events` (both [t_warm, t_end) by event time).
3. `refusals_run` = the count of `launch_unavailable` rows with reason = window in the pool (these rows are never filtered).
4. `coverage_s_window ≤ t_end − t_warm`.
5. Every logged opener raw interval with end ≤ the next opener's start covers a disjoint segment. Logged raw intervals may overlap only at scale > 1. Coverage is not recomputed from rows, because `pool_event` rows of unused pools are filtered.

## 6. Experiment plan

### 6.1 Variants

| Id | Config |
|---|---|
| V0 | `always` |
| V½ / V1 / V2 | params, scale 0.5 / 1 / 2 |
| V1-od | V1 + on-demand refused during spot windows |
| V1-cd900 | V1, OPF `rebalance_cooldown_s = 900` |
| V1-nofb | V1, OPF `od_fallback = false` (option (b)) |
| V0-kill | V0, OPF `replace_at = kill`, rebalance on (bridge) |

### 6.2 Runs (pre-declared, static)

**Candidates** (12; not chosen using any eviction-run outcome):
- p5.48xlarge TP8 (4 replicas) and g7e.24xlarge TP4 (17 replicas), the two fleet-size extremes of v3, headroom +1;
- fleet classes full spot / `on_demand_base = n_min` / `spot_fraction = 0.5`;
- policies `drain@notice` and OPF@notice with standby 1 and rebalance on.

**Comparator:** the all-on-demand candidate of each shape (n_min replicas), failure-free.

**Reps:** 3 selection + 6 held-out, shared seeds across variants. **Cost basis:** 0.05 CPU-h per long-horizon run.

| Block | Cells | Variants | Candidates | Runs | CPU-h | Role |
|---|---|---|---|---|---|---|
| 0 smoke | h = 10 | V0, V1, V2 | 4 | 12 | < 1 | Windows, probes, rebalance transitions and fleet_mix visible |
| **1 gate core** | h = 10 | V0, V½, V1, V2 | 12 | 432 | **≈ 22** | P1, P2, F-Q |
| 1-H (not gated) | h = 3, 30 | V0, V1 | 12 | 432 | ≈ 22 | F-B; outer hazard cells |
| 1-S sensitivities | h = 10 | V1-od, V1-cd900, V1-nofb | 6 OPF | 162 | ≈ 8 | OPF robustness |
| 1-Br bridge | h = 10 | V0-kill | 6 OPF | 54 | ≈ 3 | v3 → v4 attribution |
| ff | – | – | 12 + 2 OD | 12 × 3 + 2 × 9 = 54 | ≈ 2–3 | c_A selection; OD comparator |
| **Total** | | | | **≈ 1,134** | **≈ 57** | |
| 1-ext (pre-declared) | as 1 core | | | +288 | +14 | Only if a P1/P2 CI half-width > ln 1.05 |

- **All blocks launch together.** Block 1-H is **not conditional** on the h = 10 result, so the verdict can address break-even.
- **If P1 or P2 fires at V1:** v4 F1/F2 failure results need a sweep with V1 as the default (about 170 CPU-h for v3's set); the owner decides.
- **Until then:** v3 failure results carry "spot always available; OPF without rebalance".

**v3 → v4 bridge.**
- Under V0, OPF@kill with `rebalance` absent is v3 OPF (golden-checked, §7.1). Rebalance on is inert under V0, since nothing is ever refused, so V0-kill equals v3 OPF up to run ids. The bridge is therefore a rerun, not a reuse.
- Decomposition: (v3 = V0-kill) → V0 (OPF@notice) → V1 (OPF@notice), with each step a paired contrast (§6.3). A drain@notice change is attributed to availability alone.

### 6.3 Statistics and decision rule

**Data per (candidate c, variant k, rep r)** over the costed window:
- C = cost;
- N = n_SLO (`interactive`);
- M = n_counted.

**Pooled estimands** over a rep set R: J = ΣC/ΣN and Q = ΣN/ΣM.

**Paired contrasts** (the `ratio_ci_delta` linearization, applied pairwise). For two arms a, b on the same reps R (|R| = n):
- **Log cost ratio.** L = ln J_a − ln J_b. Influence z_r = (C_a,r/C̄_a − N_a,r/N̄_a) − (C_b,r/C̄_b − N_b,r/N̄_b); se = sd(z)/√n; **90% CI = L ± t₀.₉₅,ₙ₋₁·se** (df 5: t = 2.015).
- **Feasibility difference.** ΔQ = Q_a − Q_b with z_r = (N_a,r − Q_a M_a,r)/M̄_a − (N_b,r − Q_b M_b,r)/M̄_b.
- **Four-arm contrasts** (P2) sum the four influence terms with signs.
- **Implementation.** `analysis.stats.paired_log_ratio_ci` and `paired_diff_ci`, in WP E. At n = 1 they reduce to the unpaired `ratio_ci_delta`, so the convention is shared.
- **Missing values.**
  - Zero denominators: ΣN = 0 makes the arm's J = +∞. Such an arm is **infeasible** and never enters a log contrast. Per-rep zeros are fine: only means are divided.
  - Missing or non-ok reps: the candidate is excluded via the existing `incomplete_candidates` rule and listed. If a primary comparison's candidate is excluded, the verdict is **"incomplete"** and the affected runs are rerun once.
  - Ties in argmin: existing key order.
- **No permutation test.** Pairing does not give sign exchangeability. The t-interval is an approximation at n = 6, stated as such. CI half-width is reported as **precision**, not as a minimum detectable effect or equivalence.

**Choices.** All choices are made on selection reps; all contrasts use held-out reps.
- c_F,k = `argmin_J` under variant k.
- c_A = the failure-free argmin.
- Either may be None:
  - no selection-feasible candidate is an outcome ("none feasible under Vk");
  - missing data is "incomplete".

**Primary comparisons (pre-declared, V1 vs V0, h = 10):**
- **P1 (F1 envelope cost).** L₁ = ln J_V1(c_F,V1) − ln J_V0(c_F,V0), paired over held-out reps (the candidates may differ). **Fires if |L₁| ≥ ln 1.05 and the 90% CI excludes 0.** If c_F,V1 is None: P1 fires as "no feasible envelope point under V1".
- **P2 (F2 regret change).** ρ_k = ln J_k(c_A) − ln J_k(c_F,k), and Δ = ρ_V1 − ρ_V0 (a four-arm contrast). **Fires if |Δ| ≥ ln 1.05 and the CI excludes 0.**
  - If c_A is infeasible under V1 (held-out Q upper 90% bound < 0.95), P2 fires as "failure-agnostic choice infeasible".
- **Decision-change claim** (reported with P2, needed before saying "failure-aware selection changes the choice"): c_F,V1 ≠ c_F,V0 **and** the held-out switching cost S = ln J_V1(c_F,V0) − ln J_V1(c_F,V1) ≥ ln 1.05 with a CI excluding 0, or c_F,V0 is resolved-infeasible under V1. A selection-set identity change alone is reported as "choice changed, not material".
- **F-Q (feasibility).** For c ∈ {c_A, c_F,V0, c_F,V1}, a held-out Q 90% interval is **resolved feasible** (lower ≥ 0.95), **resolved infeasible** (upper < 0.95) or unresolved. It fires on a change of resolved state between V0 and V1, or when ≥ 2 of the 12 candidates change resolved state.
- **Multiplicity and verdict.**
  - The verdict uses P1, P2 and F-Q at V1 only: 3 pre-declared comparisons at 90%, no correction, stated.
  - V½ and V2 versions, per-candidate ΔJ and ΔQ, and the sensitivity blocks are **secondary**: reported, not verdict-forming.
  - **F2 Pareto fronts are not gated.** Changes in front membership are reported descriptively.
- **Extension.** If a P1 or P2 CI half-width exceeds ln 1.05, block 1-ext runs once and the result is reported as is.

**F-B (break-even; block 1-H plus h = 10).**
- For each fleet class σ, and for the best spot-using envelope, at each h ∈ {3, 10, 30} and k ∈ {V0, V1}: B = ln J_k(c_σ,k(h)) − ln J_OD.
  - c_σ,k(h) is the class's selection-chosen point.
  - J_OD is the held-out failure-free J of the selection-chosen, SLO-feasible all-on-demand candidate, common to all variants and computed on the same reps.
- **Classification at each h:**
  - **cheaper** (CI upper < 0);
  - **costlier** (CI lower > 0, or c_σ infeasible or None);
  - **unresolved**.
- **Reported:** the classification sequence over h, and every adjacent pair of opposite resolved classes as a crossing bracket. A non-monotone sequence (cheaper, costlier, cheaper) is reported as such. There is no interpolation and no single h\*.
- **F-B fires** if any h's resolved class differs between V0 and V1.

### 6.4 Finite-horizon label and early/late diagnostic

- A 1 h warm-up plus 12 costed hours covers 3.9 pooled mean regime cycles, below arch §6.3's 20-cycle criterion. **Stage 1 is labelled a finite-horizon pilot.**
- **Diagnostic.** Split the costed window into [1 h, 7 h) and [7 h, 13 h). Recompute C and N per half from per-request rows and instance billing intervals (outputs v1 rich mode). Report P1 per half and the paired half-difference.
- A half-difference ≥ ln 1.05 with a CI excluding 0 marks the result "**horizon-sensitive**" (initialization bias or renewed absorption). The realized-spot-share trajectory per half is reported for OPF.

## 7. Work packages

Two implementers:
- **Rust (core, driver, policy):** one implementer.
- **Python (fit tool, planner, analysis):** another.

Each WP is reviewed by a different model. G0 round 3 gates R1 and P2.

| WP | Owner | Scope | Tests / acceptance | Est. |
|---|---|---|---|---|
| **R1** core availability | Rust | §3.1–3.3, §4.3 `Windowed`: trigger, scale-1 openers, raw intervals, empirical/lognormal Q, `pool_map`, `shock_coupled`, `od_in_spot_window`, incremental coverage accumulators, trait change, `NotApplicable` for `cap_to`, config error for `cap_to` + `unavailable_s` | Unit: p_trig cases; suppression; tie at `end`; **pointwise nesting property test** (random streams: every t covered at 0.5 is covered at 1 and 2); coverage accumulator = brute-force union; windows depend only on (seed, pool, events); keyed vector; legacy unchanged | 1.5 d |
| **R2** config, manifest | Rust | Parse `params`/`params_sha256` (single buffer), overrides, `auto`; manifest records resolved trigger rate; OPF `[candidate]` fields and `replace_at` for OPF; skip-serialize at legacy defaults | Config errors; sha mismatch refused; 13 goldens unchanged | 0.5 d |
| **R3** driver and outputs | Rust | Probe conversion; `launch_unavailable` details; `summary.availability` (two scopes); `InstanceView.launched_s`; `LaunchRequest.purpose`; `on_drained` emission; `fleet_mix` instrumentation (§3.5 definitions); new instance-event kinds; `outputs_schema.py` optional keys and invariants (shared with P1) | Scripted-process tests: drain probes at 180 s; refusal reasons; CRN of `details.window` across candidates; invariants 1–5; `on_drained` fires once (idle at drain, and after the last request); spot share null at zero capacity | 1.5 d |
| **R4** OPF state machine | Rust | §3.5 transitions 1–8, the `od_fallback` switch, `od_in_spot_window` handling | **Scripted policy tests** (no golden): (1) fallback then commit then drain then `on_drained` terminate; (2) notice on r in Prespin: abandon, no promotion, no replacement, o kept; (3) kill of r without notice: same; (4) notice on r after commit: ordinary path, o not restored, drain completes; (5) o not ready at commit: o terminated; (6) budget and deficit priority defer probes; (7) stale timer after abandon or commit ignored; (8) drain timeout resubmits; (9) configured on-demand never rebalanced; (10) V0 OPF@kill with rebalance absent equals v3 OPF output byte-for-byte on the OPF golden; (11) 48 h recurring-window run: spot share stays above a floor; (12) `od_fallback = false` never launches on-demand replacements | 2 d |
| **R5** golden | Rust | One new fixture `avail_windows` (drain@notice; scripted events; params file in fixtures). `GOLDEN_ONLY=<name>` single-fixture capture; `GOLDEN.json` keeps its top-level anchor **`20d4768e`** and gains `fixtures.<name>.source_commit`; capture asserts the other fixtures are byte-identical | `golden_reproduces` on 14; capture refuses to touch others | 0.25 d |
| **R6** env check | Rust | refstats `--availability`: the §2.4 check through the shipped `Windowed` (common exogenous stream, launch-time checks, event-keyed durations) | Own-AZ bands within MC error of `results/predcheck.txt`; documented as consistency, not validation | 0.5 d |
| **P1** fit tool | Python | `tools/env/fit_availability.py` from `t1fit.py` (analytic G; empirical CIs; censored kept separately); writes `env.availability.v3`; schemas §2.4 | Synthetic traces (censoring, ramp, never-full, K ≥ 1, tent sums to 1, analytic G = quadrature); real data reproduces §2.3 | 0.5 d |
| **P2** planner | Python | §4.4: path and hash, nested axis, `unavailable_scale`, `ec_key`, OPF axes and validation, dedup guard, `fleet_mix` flag, ledger columns | Distinct `env_id` per scale and sha; ec keys differ by scale while base arms pair; OPF axes expand and validate; relative params resolve from another cwd | 1 d |
| **P3** analysis | Python | §6.3–6.4: `paired_log_ratio_ci`, `paired_diff_ci`, P1/P2/F-Q/F-B, decision-change claim, resolved-state logic, incomplete handling, event-stream identity check, early/late split, spot-degraded marks, report section | Synthetic ledgers firing each rule and each None/∞/incomplete case; n = 1 reduces to `ratio_ci_delta`; non-monotone F-B; half-split reproduces the full window when merged | 1.5 d |
| **X** experiment | coordinator | `experiments/avail_bracket_f1f2.toml` (§6.2), all blocks | Block 0 checks, then launch | runs |

**Totals:** Rust ≈ 6.25 d (R1 → R2 → R3 → R4 → R5, with R6 after R1 and R2). Python ≈ 3 d (P1 ∥ P2 → P3).
- The Python side builds against this spec's field names and fixtures. It is independent of Rust until integration.
- Integration review by a different model, then Colab full suites, then block 0.

### 7.1 Golden and result impact

- **Existing 13 goldens:** byte-identical. Every new field is skip-serialized at legacy defaults: `purpose` is absent for Initial and Replacement, `rebalance` is absent, and no golden refuses a launch or sets `fleet_mix`. The R5 capture asserts it.
- **OPF:** legacy OPF is unchanged (R4 test 10).
- **New fixture:** `avail_windows`. Outputs scenario O is regenerated.
- **No v3 run is reused.**

## 8. Open questions and defaults chosen (owner may override)

| # | Question | Default | Alternative |
|---|---|---|---|
| Q1 | Trigger | Independent `reference_loss`, n_ref = 4 | `every_event` |
| Q2 | Overlap | `no_extend` (coherent with T1) | – |
| Q3 | Durations | Pooled empirical T1 | Per-AZ; lognormal |
| Q4 | Bracket | always / ×0.5 / ×1 / ×2 | – |
| Q5 | Latency correction | None (unbounded by the data; stated) | Subtract one tick |
| Q6 | OPF | (a) fallback + rebalance, cooldown 0 | cd900; (b) `od_fallback = false` |
| Q7 | On-demand fallback for drain/replay | None | – |
| Q8 | `shock_coupled` | false | true for rho > 0 |
| Q9 | Stage 1 set | 12 candidates, headroom +1 | Add +0/+2 |
| Q10 | Event-conditioned | Carry windows; warn | Window-aware refstats |
| Q11 | `ts_role` waiting gauge | Deferred | – |
| Q12 | Partial recovery | Not modelled | Post-window ramp from (E1 − T1) |
| Q13 | `rebalance_drain_timeout_s` | 600 s (SpotLab choice) | 300 / 1,800 |
| Q14 | OPF `replace_at` in a v4 sweep | notice | kill |
| Q15 | Censored spells in the sampler | At elapsed length | Drop; or tail extrapolation |

## Appendix A. Round-1 findings (G0 r1, Neon), as amended

| Finding | Status in rev. 3 |
|---|---|
| C1 overlap proof invalid | `overlap.py` removed. `no_extend` justified only as coherent with T1 (§3.3). Rev. 2's predictive-check argument is also withdrawn (B, majors). |
| C2 OPF absorbs to on-demand | Full state machine §3.5 (round 2 C2) |
| C3 n = 2 bootstrap | 6 held-out reps; paired delta-t; no bootstrap or permutation test |
| C4 Stage 1 coverage | 12 candidates incl. mixed fleets |
| C5 env_id, scopes, trait | §4.1, §4.3, §5 (amended in round 2) |
| M1 E1 conflates | T1 replaces E1, renamed "time to observed net recovery" |
| M2 pooling, asymmetric bracket | Pooled anchor, symmetric bracket. Coverage of AZ bias is **not** claimed (§2.4). |
| M3 trigger consequences, non-monotone | Documented. Pointwise nesting by construction. |
| M4 OPF at kill, oracle, on-demand for p5 | OPF `replace_at`; 180 s probe; V1-od |
| M5 planner | §4.4 |
| M6 golden capture | R5 |
| M7 flag edge cases | §6.3 (redesigned in round 2) |
| minors 1–6 | Fixed. Minor 4: FIFO now explicitly approximate. |
| Q3 (full-start spells only) | Rejected with same-AZ evidence (§2.2) |

## Appendix B. Round-2 findings (G0 r2, Codex, of 529835c)

| Finding | Accepted? | Response |
|---|---|---|
| **C1** quadrature wrong; σ claims; naming; net-count masking | **Accepted, verified** (analytic G matches adaptive quadrature to 1e-11; pooled σ 1.33, Codex 1.326) | Analytic G in `t1fit.py`; fit and 1,000-refit bootstrap redone (§2.3); "σ demonstrates tail misfit" withdrawn; the empirical default is kept on non-parametric grounds. Renamed "time to observed net recovery"; capacity interpretation stated as an assumption (§0, §2.2). |
| **C2** OPF double-replace; drain handoff; ownership; missing API | **Accepted** | Option (a): §3.5 states, transitions 1–8, ownership commit at readiness, abandon rules, deficit priority, fixed role budget counted through drain completion, configured on-demand excluded, generation-fenced timers. `launched_s` starts cooldown; `on_drained` discovers idleness; drain timeout resubmits. 12 scripted tests (R4). Option (b) kept as V1-nofb with its realism cost and the real analogues (ASG mixed instances; SkyServe without fallback). |
| **C3** gate misses F1 cost effect; immaterial F2 fires | **Accepted** | P1 (held-out envelope cost) is primary. The decision-change claim needs held-out switching-cost materiality. Pareto fronts are explicitly not gated. Block 1-H runs regardless of the h = 10 result. The verdict scope is the 12 candidates, 2 policies and 3 hazard cells (pilot). |
| **Major: C1/M1/M2/Q1 narrow claims** | **Accepted** | Same-AZ all-vs-full comparison (§2.2). Bracket coverage of AZ bias not claimed; the 0.62–2.42 factors and the us-east-2a zero-fraction miss are stated (§2.4). |
| **Major: predictive check cannot validate trigger or overlap** | **Accepted** | §2.4 "does not show" list; `union` prototype flaws stated and evidence withdrawn; 1-node 16.8% argument withdrawn; R6 uses a common stream, launch-time checks and event-keyed draws, and is labelled consistency, not validation. |
| **Major: statistics** | **Accepted** | Estimand-consistent paired delta contrasts (`ratio_ci_delta` linearization); 3 pre-declared primaries; zero, ∞, missing and tie handling; sign-flip test dropped (exchangeability); half-width = precision; None split into outcome vs incomplete. |
| **Major: F-B single crossing** | **Accepted** | Per-h resolved classification; all crossing brackets; non-monotone reported; common selection-chosen all-on-demand comparator; uncertainty from paired CIs; outer cells not gated. |
| **Major: transient horizon; OPF preference; bridge; CRN** | **Accepted** | "Finite-horizon pilot" label plus early/late diagnostic (§6.4); V1-od, cd900 and nofb reported before any OPF-led generalization; event-stream identity check; V0-kill bridge (§6.2). Rebalance probe phases from the same event can herd; the budget caps launches per round (stated as realistic, §3.4). |
| **Major: contracts** | **Accepted** | Single-buffer hash; `ec_key` over emitted event-arm sections; `cap_to` + duration is a config error; `not_applicable` term; raw vs merged intervals and refusal provenance; incremental coverage accumulator; spot-share numerator, denominator and null; `fleet_mix` emitted in V0 via the outputs flag (no contradiction with `availability` gating). |
| minor: `predcheck.py` argmax; empirical CIs; means; latency bound | **Accepted** | Guarded extractors (results unchanged: every trace reaches target); 4,000-resample empirical CIs implemented; two means reported; latency bound withdrawn. |
| minor: nesting is total-length only | **Accepted** | Pointwise property test in R1. |
| minor: FIFO exactness | **Accepted** | Approximate; `key_ns` added to refusal rows. |
| minor: OPF planner and field location; golden anchor; one policy per fixture | **Accepted** | `[candidate].replace_at` canonical; OPF `POLICY_PARAMS`; anchor `20d4768e`; one golden plus scripted policy tests. |

**Rejected findings:** none.

## Appendix C. Reproduction

From the repo root, with `.venvs/tools/bin/python -I`:

```
docs/design/availability_fit/t1fit.py data/raw/skypilot-repo docs/design/availability_fit/results/t1fit.json
docs/design/availability_fit/predcheck.py data docs/design/availability_fit/results/t1fit.json 300
docs/design/availability_fit/coverage.py data/env/fit_pooled.json docs/design/availability_fit/results/t1fit.json 2000
docs/design/availability_fit/trigger_math.py data/env/fit_pooled.json
```
