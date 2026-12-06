# Design: spot launch unavailability after eviction events

Status (2026-12-06): **implemented; the spec text is draft rev. 7.** The core model, config, driver, outputs, overprovision-and-fallback recovery, consistency tool, fit tool, planner and analysis work packages (R1–R6, P1–P3, §7) are all merged. No availability experiment spec exists yet, so the runs of §6 have not been run. Spec-only wording below predates the code.
- It answers the G0 round-6 review (Gemini, of 87eebec: 0 critical, 4 major, 2 minor findings) in **Appendix F**.
- Appendices A–E keep the earlier rounds' answers.
- Spec only; no simulation code changes.

**Coordination with work in flight.** P2 is merged, with follow-ups in progress; R1 (860d365) is in review; P1 is merged.
- **R1 / P1:** no interface change. R1 keeps rev. 4's `Windowed::new(…, costed)` and `coverage(pool, sim_end)`; P1 keeps the §4.2 layout.
- **P2 (flagged in rev. 6, unchanged in rev. 7):** OPF parameter validation in `candidates.py` tightens from "> 0" to **finite and ≥ 1 s** for `rebalance_probe_s` and `rebalance_drain_timeout_s`, and from "≥ 0" to **finite and ≥ 0** for `rebalance_cooldown_s` (§4.4). Emission is unchanged.
- **New in rev. 7 (inside R3, flagged):** `Ctx::fail(msg)` is added to the `Ctx` trait. Its default panics (test doubles); `DriverCtx` pushes the message to its error list, so the run fails as a policy error. `DriverCtx::set_timer` also rejects non-finite t (§4.3).
- Everything else is inside R2 (config bounds), R3 (step 6a, notes, share, `Ctx::fail`), R4 (the `arm()` guard, same-time precedence, the `dismissed` set) and P3 (F-Q, F-B, completeness join).

**Inputs:**
- arch.md §5.2, §6.2–6.3, §12.2–12.3;
- docs/schemas.md §0.5, §2, §5, §6.5, §6.7;
- `data/env/README.md`;
- `spotlab-core/src/{env/availability.rs, traits.rs, types.rs}`;
- `spotlab/src/{policy/mod.rs, driver/{ctx.rs, mod.rs, record.rs, outputs.rs, config.rs}, driver/build/{mod.rs, manifest.rs}}`;
- `src/simulation/engine.rs` (IL `drain_worker`);
- `spotlab/tests/golden.rs`;
- `tools/planner/plan/{cells.py, candidates.py, reduction.py, run_config.py}`;
- `analysis/{stats.py, estimators.py}`;
- the F1/F2 v3 plan.

**Analysis:** `docs/design/availability_fit/` (scripts and `results/`; see its README).

**Owner decision (binding):**
- After a pool eviction event, the pool refuses spot launches for a window fitted to the trace.
- Bracket: always available / ×0.5 / ×1 / ×2.
- OPF: the fully specified on-demand fallback + rebalance state machine is the default (decided on correctness and realism). Wait-out without fallback is a named sensitivity.

## 0. Summary

| Question | Rev. 4 answer |
|---|---|
| What is measured? | **T1, time to observed net recovery**: from a net fleet drop (no spell open) to the first later net count increase. Reading it as pool capacity being unavailable is an **assumption** (net counts can hide launches; collector latency unknown and not bounded by the data). |
| Fitted numbers (empirical, default) | Pooled, n = 224 (2 censored): **median 30 min (25–35); mean 1.73 h over completed spells (0.90–2.86), 1.79 h with censored spells at their elapsed length; p90 2.0 h**. Per AZ medians: 30 / 10 / 32.5 min (KW p = 0.023). 1-node trace: 24 min. |
| Lognormal (alternative) | Analytic likelihood; pooled μ = 7.43 [7.25, 7.59], σ = 1.33 [1.11, 1.54] (nonparametric bootstrap of spell records with refit). Mean 1.12 h, P(> 13 h) 0.6%, vs 1.73 h and 2.2% empirical, so it thins the tail. Empirical stays the default. |
| Pooled or per-AZ? | Pooled is a transfer anchor. The bracket is a sensitivity, not a proven envelope (§2.4). |
| Trigger, overlap, bracket | Independent `reference_loss` (n_ref = 4) for pool-level meaning and CRN; `no_extend` as the coherent use of T1; scale-1 openers fixed and stretched, so coverage nests pointwise. Unchanged from rev. 3. |
| Refused launches | Policies see `until = now + probe_s` (180 s, Karpenter offering-cache TTL; strictly positive). |
| **OPF (round-3 C1, C2)** | **Recovery obligations** (§3.5.2): one per interrupted spot-lineage active, created at its first notice or kill, with distinct outcomes `Promoted`, `Satisfied` (an active launch was accepted), `Retry` (all allowed markets refused) and `Open` (kill mode, waiting for the kill). They carry through the victim's kill. An eventual on-demand acceptance from `Retry` registers a fallback, and `od_fallback = false` is honoured. **Rebalance per fallback** (§3.5.3): Serving → Prespin → Draining, commit at readiness, start-only recovery priority, budget `max(1, ⌈rebalance_budget_frac · N_target⌉)`. **Drain completion** comes from IL's graceful replica retirement (hand-offs included), detected on `Removed { killed: false }`, woken at the same t by `Ext::Drained`, and dispatched once at a new step 6a after an engine barrier and before same-t timers. Interruption of the fallback itself is defined (R8). The timeout reuses `WorkerKilled` → `on_failed`. A single tag allocator; a typed `PolicyNote` record; configured on-demand lineage is preserved. |
| Stage 1 | Gate core: 12 candidates × 9 reps (3 selection + 6 held-out) × 4 variants at h = 10 = **432 runs ≈ 22 CPU-h**. Run alongside, not gated: h = 3/30 (432), OPF sensitivities and bridge (216), failure-free (54). **Total ≈ 1,134 runs ≈ 57 CPU-h.** Pre-declared extension: +4 held-out reps on the gate core plus the paired all-on-demand comparator (192 + 8 failure-free runs ≈ 10 CPU-h), with selection frozen. A **finite-horizon pilot**. |
| Decision rule (§6.3) | Selector outcomes (`incomplete` / `none` / `chosen`) are separate from arm classes (`missing` → completed-infeasible → `zero_units` → `heldout_infeasible` → `feasible` → `feasibility_unresolved`, in precedence order). Completeness is checked against the planned grid. **P1** (F1 envelope cost) and **P2** (F2 regret change) are computed only on resolved-feasible finite arms; feasibility changes go to **F-Q**; break-even classes to **F-B**. **v4 is triggered by any of P1, P2, F-Q, F-B** as a pilot screen, with no joint error rate. Wording is two-tier: "material" only when the 90% CI clears 5%; otherwise "nonzero, estimated ≥ 5%". |
| CRN and cost source | `summary.event_stream`: a versioned SHA-256 over **all** consumed pool events with t < t_end, before used-pools filtering. `summary.subwindows`: exact cost (all bill categories including refunds, transfer by charge time) per sub-window, by the same code path as `summary.daily`. |
| Contracts | Complete v3 params example; `CoverageAcc` fields; emitted OPF TOML (`[policy]` table); three frozen fixtures with one owner each; R6's regression target separated from the predictive bands. |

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

### 3.5 OPF: recovery obligations, on-demand fallback and rebalance-to-spot (option (a), default)

**Why (a).** It matches what the main serving orchestrators do when spot is refused:
- **SkyServe** with `dynamic_ondemand_fallback: true` launches on-demand replicas and terminates them once enough spot replicas are ready (SpotHedge, arXiv 2411.01438 §3–4).
- **Karpenter** falls back to an on-demand offering when spot offerings are unavailable. Its disruption flow pre-spins replacements, waits until they are ready, then deletes and drains (karpenter.sh disruption docs).

The mechanism is sourced. The per-instance probe, launch-age cooldown and role budget below are SpotLab's mapping of it.

#### 3.5.1 Lineage and scope

- **Lineage** ∈ {`spot`, `od`} is a per-instance OPF attribute:
  - an initial-fleet instance has the lineage of its configured market (the `on_demand_base` / `spot_fraction` split);
  - every instance OPF launches records a lineage: a replacement inherits its obligation's lineage, an on-demand fallback has lineage `spot`, a rebalance replacement has lineage `spot`, and a standby has lineage `spot`;
  - an id OPF has not recorded takes the lineage of its market.
- **Spot lineage** gets the full contract below.
- **On-demand lineage (configured on-demand capacity)** is never fallback-tracked, never rebalanced and never covered by a spot standby.
  - No current provider evicts on-demand instances.
  - If one ever ends, OPF launches an on-demand replacement with probe retries and no spot-first attempt.
  - This preserves configured on-demand capacity. Without it, today's path would launch spot first for any victim.
- **Fallback entries** (`fb`) exist only for on-demand instances accepted by `start_active` for a spot-lineage obligation.

#### 3.5.2 Recovery obligations (one-for-one; round-3 C1)

An **obligation** is keyed by the victim id v: an active (not standby), spot-lineage instance that is **not** an un-committed rebalance replacement (§3.5.3). It is created at v's **first** notice or kill and is never duplicated.

| State | Meaning |
|---|---|
| `Open` | `replace_at = kill`; notice seen; no ready standby at the notice. Waits for v's kill. |
| `Promoted { sb }` | A ready standby sb was promoted for v while v was alive |
| `Satisfied { by }` | An active replacement `by` was **accepted** (spot, or on-demand fallback) while v was alive |
| `Retry { gen }` | The last `start_active` was refused in every allowed market; recovery timer (v, gen) armed |
| (removed) | Fulfilled, and v has been killed |

**`start_active(v)`**, for a spot-lineage obligation:
1. Spot launch, same role and type, `purpose = Replacement`. `Launched(id)` or `Scheduled { id, .. }` counts as **accepted**: record lineage(id) = spot; the obligation is fulfilled.
2. Refused, and `od_fallback = true`: an on-demand launch (`purpose = Fallback`). If accepted (`Launched` or `Scheduled`): create `fb[id]` (§3.5.3) with acceptance time `ctx.now()`; record lineage(id) = spot; fulfilled.
3. Otherwise go to `Retry { gen + 1 }` with a timer at the earliest `until` among the refused markets. With `od_fallback = false`, only spot is tried.

**"Fulfilled"** means `Satisfied { by }` while v is alive, or removal if v is already dead.

| Event | Obligation state | Action |
|---|---|---|
| `on_notice(v)`, v standby | – | Nothing (legacy) |
| `on_notice(v)`, v an un-committed rebalance replacement | – | §3.5.3 R3 (abandon); no obligation |
| `on_notice(v)` or `on_kill(v)`, v a fallback with an `fb` entry | – | §3.5.3 R8 first, which decides whether v gets an obligation |
| `on_notice(v)` or `on_kill(v)`, v ∈ `dismissed` (a rebalance replacement abandoned by R3, or a draining fallback dismissed by R8 `Draining`) | – | Ignore. At the kill, remove v from `dismissed`. **No obligation** is ever created for a dismissed instance. |
| `on_notice(v)` | exists | Nothing (idempotent) |
| `on_notice(v)` | none | Create. If a ready, unnoticed, unpromoted standby of the role and type exists: promote it, `Promoted`. Else if `replace_at = notice`: `start_active`. Else `Open`. |
| `on_kill(v)`, v un-promoted standby | – | Replenish a spot standby (legacy) |
| `on_kill(v)`, v an un-committed rebalance replacement | – | R3 (abandon) |
| `on_kill(v)` | `Promoted` | Replenish a spot standby; remove |
| `on_kill(v)` | `Satisfied` | Remove (nothing launched) |
| `on_kill(v)` | `Retry` | Nothing; the timer continues (fulfilment later removes) |
| `on_kill(v)` | `Open` or none (killed without notice) | **Resolve at kill:** if a ready standby exists, promote it and replenish a spot standby (remove); else `start_active` |
| Recovery timer (v, g) | `Retry { g }` | `start_active(v)`. **No standby check**, as today's retry; this keeps legacy behaviour. |
| Recovery timer (v, g) | anything else | Stale: ignore |

**Ownership through interruption.**
- An accepted replacement (spot or on-demand) or a promoted standby is an **ordinary active** from acceptance or promotion.
- If it is noticed or killed (before or after readiness), that creates **its own** obligation. The victim's obligation is not reopened and nothing else is launched for the victim.
- Each active victim therefore causes at most one promotion or one accepted active launch, and exactly one unless the run ends in `Retry`. Rebalance replacements before commit are the only exception, handled by R3 without an obligation.

**Legacy equivalence.** With `replace_at = kill` (absent), `rebalance` absent and `od_fallback = true`, the table reproduces today's OPF:
- promotion at the notice, otherwise action at the kill;
- spot, then on-demand, then retry, with retries relaunching only.

Today's pending-replacement-noticed case (promote a standby for it) is the "own obligation" case. R4 test 16 checks byte identity on the OPF golden.

**Required tests (R4):**
1. **Codex's test.** `replace_at = notice`, standby 0, both markets refuse at the notice → `Retry`. The victim is killed before the timer → no launch at the kill. The timer fires after the window → **exactly one** active launch (spot).
2. As 1, but spot is still refused at the timer and on-demand accepted → exactly one on-demand launch, one `fb` entry, launch count 1.
3. As 1 with `od_fallback = false` → no on-demand launch ever; one spot launch.
4. Notice-mode replacement accepted, then noticed before the victim's kill → the replacement's own obligation; the victim's kill launches nothing.
5. Promoted standby then the victim is killed → exactly one standby replenishment.

#### 3.5.3 Rebalance per fallback

Fallback entries and probes exist **only with `rebalance = "spothedge"`**. With `rebalance` absent or `"none"`, an accepted on-demand fallback is an ordinary active and stays on-demand (legacy v3 behaviour).

| State of `fb[o]` | Meaning | Owned instances |
|---|---|---|
| `Serving { gen }` | o accepted; probe timer (o, gen) armed | o |
| `Prespin { gen, r }` | Rebalance replacement r accepted, not yet ready; `owner[r] = o` | o (serving), r (rebalance-owned; not an active for obligations or deficit) |
| `Draining { gen }` | r committed; o drained; drain-timeout timer (o, gen) armed | o only; r is ordinary |
| (removed) | Terminal: see the `PolicyNote` transition that removed it | – |

**Transitions:**
- **R1 Creation** (from `start_active`, rebalance on). `fb[o] = Serving { 0 }`. First probe at t_acc + `rebalance_cooldown_s` + `rebalance_probe_s`, where **t_acc = `ctx.now()` in the accepting callback**, for both `Launched` and `Scheduled`.
- **R2 Probe (o, g)**: stale unless `fb[o] = Serving { g }`.
  - **(a) Priority at start only.** If D(R) > 0 or any obligation of role R is in `Retry`, re-arm (gen + 1) and count `probe_deferred_deficit`.
  - **(b) Budget.** If #{entries of R in `Prespin` or `Draining`} ≥ B_R = **max(1, ⌈`rebalance_budget_frac` · N_target(R)⌉)**, re-arm and count `probe_deferred_budget`.
  - **(c)** Otherwise launch spot r (`purpose = Rebalance`).
    - Accepted: `Prespin { g + 1, r }`, `owner[r] = o`; note `PrespinStarted`.
    - Refused: re-arm at now + `rebalance_probe_s`.
- **R3 Abandon**: notice or kill of r with `owner[r] = o`.
  - Remove `owner[r]`, and **insert r into `dismissed`** unless the current callback is `on_kill(r)` itself. Later callbacks for r (at step 5 of this t, or r's kill at notice + lead) are then no-ops (§3.5.2), so r is never treated as an ordinary victim.
  - **No `terminate` of r** (round-6 major 3). The driver's notice of a starting instance already cancels its startup (generation bump, so it never becomes ready), its weight flows and its workers, and schedules its kill. Keeping r until the provider kill:
    - preserves the provider refund: AWS refunds a provider kill within the first hour, and a user terminate forfeits it;
    - lets `on_kill(r)` arrive and clear `dismissed`.
  - r is excluded from D(R), the spot share and the budget meanwhile, because it has a notice deadline and is no longer in `Prespin`.
  - `fb[o] = Serving { gen + 1 }`, probe via `arm()` (below).
  - Note `Abandoned` (reason `Notice` | `Kill`). No obligation for r.
- **R4 Commit** at `on_ready(r)` with `owner[r] = o`. **Same-time precedence** (round-5 major 1): the driver applies provider kills and marks notices at step 2, before readiness at step 4, but delivers `on_kill` / `on_notice` only at step 5. So `on_ready(r)` reads the **views** of r and o and resolves in this order:
  1. **r interrupted** (r has a notice deadline): R3 (abandon r). `fb[o]` returns to `Serving`. If o is also interrupted, the step-5 callback for o then applies R8 `Serving`.
  2. **o interrupted and visible** (o has a notice deadline, or o is no longer alive): apply **R8 `Prespin` (adoption) now**, inside `on_ready(r)`.
     - r is ready; it becomes ordinary and is o's recovery.
     - **No `drain` and no `terminate` of o**, so a starting o's bill and refund follow its provider kill, exactly as without rebalance.
     - o's obligation is created as `Satisfied { by: r }`, because o's kill callback is still to come: at step 5 of this t, or at notice + lead. The later step-5 `on_notice(o)` sees an existing obligation (idempotent no-op), and `on_kill(o)` removes it. There is no "killed without notice → resolve" path, because the obligation exists.
  3. Otherwise **commit**: remove `owner[r]`; r becomes an ordinary active. Then:
  - **o reached `Serving` lifecycle:** `ctx.drain(o)`, `fb[o] = Draining { gen + 1 }`, drain-timeout timer; note `Committed`.
  - **o not yet `Serving`:** `ctx.terminate(o)`, remove `fb[o]`; note **`CommittedOdTerminated`**. This is **terminal**: no drain follows.
  - Commit is unconditional with respect to recovery priority (a one-for-one swap). Kills are applied before readiness at step 4, and `on_kill` runs at step 5.
- **R5 After commit.** r is ordinary. o is never restored.
- **R6 `on_drained(o)`** with `fb[o] = Draining`: `ctx.terminate(o)`, remove; note `Drained` (terminal). Otherwise ignore.
- **R7 Drain timeout (o, g)**: stale unless `fb[o] = Draining { g }`. `ctx.terminate(o)`, and the remaining requests fail as `WorkerKilled` → `on_failed` (default resubmit). Remove; note `DrainTimeout` (terminal).
- **R8 Interruption of the fallback o itself** (round-4 major). No current provider evicts on-demand, but environments are pluggable. A notice or kill of o with `fb[o]` present:

  | `fb[o]` | Action | Obligations |
  |---|---|---|
  | `Serving` | Remove `fb[o]`: the probe timer becomes stale (fenced). Note `FallbackInterrupted`. | o is handled as an ordinary spot-lineage victim: exactly **one** obligation for o (§3.5.2) |
  | `Prespin { r }` | **First check r's view** (round-6 minor 5): if r is dead or has a notice deadline (for example o and r interrupted at the same t, where step 5 delivers o first because o.id < r.id), apply R3 to r (dismiss; no terminate) and then the `Serving` row for o. Otherwise remove `fb[o]` (probe fenced) and **`owner[r]`**: r becomes an ordinary active, the recovery for o. Notes: `Rebalance { AdoptedAsRecovery, od: o, spot: r }` **and** `Recovery { victim: o, phase, outcome: Adopted { inst: r } }`. | Adoption at `on_ready(r)` (R4 rule 2) or `on_notice(o)`: create o's obligation as `Satisfied { by: r }`, removed by o's later kill callback. Adoption **inside `on_kill(o)`** (a kill without notice): o is dead, so the obligation is fulfilled at once and nothing is stored. **Exactly one** fulfilment by r; no other launch. |
  | `Draining` | Remove `fb[o]` (timeout fenced). At a notice, **insert o into `dismissed`** (round-6 major 2), so o's kill at notice + lead is ignored rather than treated as a victim without an obligation. Note `DrainInterrupted` (terminal). | **None**: after commit, r carries the logical replica and o carries none. o's in-flight requests fail at its kill and are resubmitted. A later `on_drained(o)` is ignored (R6), and the provider kill ends o. |

- **R9 Run end.** Entries left as they are. The validator accepts an open entry at the run end.

**Terminal transitions:** every `fb` entry ends in exactly one of `CommittedOdTerminated`, `Drained`, `DrainTimeout`, `DrainInterrupted`, `FallbackInterrupted`, `AdoptedAsRecovery`, or the run end. `Committed` is always followed by `Drained`, `DrainTimeout`, `DrainInterrupted`, or the run end.

**Deficit D(R)** = N_target(R) − #{instance i of role R : i alive, `i.standby = false`, no notice deadline, `draining_since` unset, i not rebalance-owned, and lifecycle ∈ {Pending, Booting, LoadingWeights, Initializing, Serving} **or (lifecycle = Standby, i.e. a promotion in progress)**}.
- The driver clears `standby` at `promote_standby` but leaves the state `Standby` until the promotion latency elapses, so a promoting standby counts as committed capacity.
- Accepted launches (immediate or `Scheduled`) are visible from the next callback; within the accepting callback OPF adds its own.

**Timers: one allocator, legacy order preserved.**
- `TagAlloc { next: u64 }` starts at 0, with `timers: BTreeMap<u64, Timer>` and `Timer ∈ { StandbyRetry(LaunchRequest), Recovery { v, gen }, Probe { o, gen }, DrainTimeout { o, gen } }`.
- Tags are strictly increasing and never reused. `on_timer` removes first; unknown tag or generation mismatch is ignored.
- **Legacy equivalence** needs more than equal tag values, because the driver breaks same-t timer ties by insertion sequence (`ext_seq`). In legacy runs OPF calls `set_timer` in **the same callbacks, with the same subjects, in the same order** as today's `Retries`, so tags, subjects and insertion sequence all match.
- **Retry time:** keep today's guard verbatim: `t = if until.is_finite() && until > now { until } else { now + RETRY_S }`.
- **Strictly advancing timers** (round-5 critical). A positive parameter is not enough: at now = 3,600 s, now + 1e-15 == now in f64.
  - **Config (R2/P2):** `rebalance_probe_s` and `rebalance_drain_timeout_s` must be **finite and ≥ 1.0 s**; `rebalance_cooldown_s` finite and ≥ 0; the environment `probe_s` finite and ≥ 1.0 s (or `"oracle"`).
  - **Runtime (R4):** **all four** OPF timer kinds (`StandbyRetry`, `Recovery`, `Probe`, `DrainTimeout`) go through one helper, `arm(ctx, t, timer)`. It **requires `t.is_finite() && t > ctx.now()`**.
    - On a violation it calls **`ctx.fail(msg)`** and enqueues nothing.
    - The retry kinds compute t with the legacy guard first, which always passes, so legacy behaviour and `ext_seq` order are unchanged.
  - **Error channel (R3, round-6 major 1):**
    - `Ctx::fail(&mut self, msg: String)`: the trait default panics (test doubles); `DriverCtx` pushes `msg` to its `errors` list, which the driver already turns into `Err("policy error: …")` after the callback. The run fails loudly and is recorded as `error`.
    - `DriverCtx::set_timer` additionally rejects **non-finite** t (NaN passed the old `t < now` check), using the same error path.
    - `set_timer` still accepts t == now, because legacy `hybrid.rs` uses `t.max(now)`. Strictness is OPF's, enforced in `arm()`.
  - The driver's probe conversion `until = now + probe_s` goes through the same check, using the driver's own error path.
- **Tests (R4):** on a clock at now = 3,600 s,
  - (i) the config rejects `rebalance_probe_s = 1e-15`;
  - (ii) `arm()` with now + 1e-15, and with NaN, calls `fail`: the driver run returns a policy error and no timer is enqueued; `set_timer(NaN)` errors;
  - (iii) a refused or deferred probe re-arms to exactly now + 180 s.

**Parameters** (run.v2 `[policy]` table, §4.4):

| Key | Absent (legacy) | v4 | Source |
|---|---|---|---|
| `rebalance` | `"none"` | `"spothedge"` | SpotHedge; Karpenter |
| `rebalance_probe_s` | 180 | 180 | Karpenter `UnavailableOfferingsTTL` |
| `rebalance_cooldown_s` | 0 | 0 (V1-cd900: 900) | SpotHedge; Karpenter `consolidateAfter: 0s` |
| `rebalance_budget_frac` | 0.10 | 0.10 | Karpenter default budget `nodes: 10%` |
| `rebalance_drain_timeout_s` | 600 | 600 | SpotLab choice (Q13) |
| `od_fallback` | true | true (V1-nofb: false) | – |

**Option (b) sensitivity (`od_fallback = false`).**
- **Lost realism:** no modelled fall back to on-demand.
- **Real analogues:**
  - AWS ASG mixed-instances groups keep fixed proportions and "keep trying to launch from other Spot Instance pools";
  - SkyServe without `dynamic_ondemand_fallback` (opt-in).
- Mixed fleets remain the static on-demand hedge.

**Typed notes: wire contract** (round-4 major).
- `Ctx::note(n)` **buffers an `Action::Note(PolicyNote)` in the callback's action list**, at the call position.
- The driver applies actions in order and writes the `opf_note` row when it applies the note.
- **Contract: a policy calls `note` after the actions it describes**, so in **`instance_events.jsonl`** (rows written when actions are applied) the note row follows its `launch` **or `launch_scheduled`** / `promote` / `drain` / `terminate` rows from the same callback.
- `Action::Note` is **not** written to the Parquet `policy_action` table, which is built in a separate pre-pass over actions. That table is unchanged.
- The ordering test (R3) names `instance_events.jsonl` and covers an immediate launch, a `Scheduled` launch (`launch_scheduled` row), a promote, a drain and a terminate.
- Notes use typed `InstanceId`s directly. An id from a `LaunchOutcome` in the same callback is valid, because the `Launch` action precedes the note and creates the record first.
- `[outputs] policy_notes` is a **boolean**: true writes every note.

```rust
pub enum PolicyNote {
    Recovery { victim: InstanceId, phase: RecoveryPhase, outcome: RecoveryOutcome },
    Rebalance { od: InstanceId, spot: Option<InstanceId>, transition: RebalanceTransition, reason: NoteReason },
}
pub enum RecoveryPhase { Notice, Kill, Retry }
pub enum RecoveryOutcome { Promoted { standby: InstanceId }, Launched { inst: InstanceId, market: Market },
                           Adopted { inst: InstanceId }, Retry { at: Time }, Open }
pub enum RebalanceTransition { FallbackCreated, PrespinStarted, Abandoned, Committed, CommittedOdTerminated,
                               Drained, DrainTimeout, DrainInterrupted, FallbackInterrupted, AdoptedAsRecovery }
pub enum NoteReason { None, Notice, Kill, Refused }
```

- `Retry { at }` records the armed timer time.
- Probe deferrals are counters in `fleet_mix`, not notes.

**Instrumentation.**
- `LaunchRequest.purpose ∈ {Initial, Replacement, Standby, Fallback, Rebalance}` travels through `LaunchAction` into the instance record. **It is serialized to `instances.jsonl` only with `[outputs] fleet_mix = true`**, so legacy outputs are unchanged for every purpose, standby launches included.
- **Realized spot share** (per role, [t_warm, t_end), also per sub-window): numerator ∫ #{active, `standby = false`, `Serving`, `draining_since` unset, **no notice deadline**, market = spot} dt; denominator the same without the market condition; **null when the denominator integral is 0**.
  - The provider notice path calls `engine.drain_worker` directly and leaves the instance `Serving`. The notice condition excludes such instances: they no longer admit work.
  - `InstanceView.notice_deadline` already records the provider drain, so no new view field is needed.
  - `draining_since` stays reserved for policy drains (`Action::Drain`), which alone drive tracked drains and `on_drained`.
- Also `od_fallback_instance_s`, `deficit_s`, and the probe-deferral counters.
- "Spot-degraded" when realized share < 0.9 × configured.

**On-demand availability bracket (V1-od).** `launch.on_demand.in_spot_window = { p_available = 0.0 }` refuses on-demand launches of type T in zone Z while T|Z|spot is in a window. Refused fallbacks go to `Retry`.

#### 3.5.4 Drain completion and `on_drained` (round-3 C2, round-4 C2)

- **Draining state in views.** Applying `Action::Drain` to an alive instance sets `Inst.draining_since = Some(now)`, exposed as `InstanceView.draining_since`. It is not serialized.
- **Drain-complete predicate** = IL's graceful retirement of every engine replica. IL reports `WorkerEvent::Removed { killed: false, .. }` for a draining replica only after it holds no running or queued request on any rank and no hand-off in flight to or from it. A starting replica leaves at once. Drain-complete(i) ⇔ i alive ∧ `draining_since` set ∧ `Inst.workers` empty, where **only `Removed { killed: false }` triggers detection**. Kills (`killed: true`, including terminate) never produce `on_drained`.
- **Opt-in.** Everything below applies only to an instance that has `draining_since` set **and** belongs to a run whose policy returns `wants_drained() = true`. OPF returns true only with `rebalance = "spothedge"`. Call such an instance a **tracked drain**. Without tracked drains, the driver loop is byte-for-byte today's.
- **Detection points:**
  - (a) `absorb_outcome` sees `Removed { killed: false }` that empties a tracked drain's workers. This can happen in `dispatch_engine` (an engine-first iteration) or inside the barrier below.
  - (b) `Action::Drain` is applied to an instance that already has no workers.
- **Same-time wakeup.** On detection the driver queues the id (deduplicated, at most once per instance) and pushes `Ext::Drained(inst)` at **now** with a new class constant `C_DRAINED = 4`. The value is appended, so legacy class values and keys are unchanged.
  - `next_external()` already scans the ext heap, so the loop's next iteration runs `external_step(now)` at the same t.
  - This covers an **isolated retirement**: the last replica retires at t from an engine step with no other external event at t.
- **Engine barrier before timers.** In `process_external(t)`, immediately before step 6 (timers), **if any tracked drain is outstanding**, the driver runs:
  `while engine.next_event_time() == Some(t) { let o = engine.step()?; dispatch_engine(o)? }`
  This absorbs retirements that callbacks at steps 2–5 of this same t enqueued (for example `on_ready` → commit → `drain`, or an external callback that drains an idle instance), together with any other same-t engine work. Those would otherwise be stepped only after this external step's timers.
- **Step 6a.** After the barrier:
  - **Extract by class first:** collect every ext key with time t and class `C_DRAINED` (a range scan, not `pop_first()`, which could meet a same-t timer or NIC key first) and remove them all from the heap **before any callback**. That batch is the dispatch boundary.
  - Dispatch `on_drained`, in instance-id order, for the batch's instances that are queued, alive and still draining.
  - **Stale wakes** (instance ended, no longer queued, or already dispatched) are consumed silently.
  - Wakes pushed by callbacks inside the batch are handled by the next loop iteration at t.
  - Then step 6 timers. A same-t drain timeout therefore sees the entry already removed (stale).
  - **Test (R3):** at one t, a same-t timer plus two drain completions → both `on_drained` dispatched before the timer, each once; a stale wake for an already-terminated instance is consumed without a callback.
- **Drains applied at step 6 or 7** (in a timer callback or in `on_failed`): the retirement is stepped by the next engine-first iteration at t, detected at (a), and woken by `Ext::Drained` at t. It is dispatched at that same t, after the timers already run at t. Timeout timers are armed at commit (step 4) with a strictly positive delay, so they never coincide with a drain applied at step 6 of the same t.
- An instance that has ended before dispatch gets no callback.
- **Tests (R3):**
  1. **Isolated retirement:** an idle tracked drain whose last replica retires at t with no external event until the timeout → `on_drained` at t, termination at t, no timeout.
  2. **Retirement generated during an external step:** `on_ready` at t commits and drains an already-idle instance → `on_drained` at the same t, before a same-t timer.
  3. **P/D:** a hand-off in flight at drain time delays `on_drained` until the hand-off completes.
  4. **Kills:** a terminate (`killed: true`) never yields `on_drained`.
  5. **Legacy:** no tracked drains → the event trace is identical to the pre-change binary.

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
- **What CRN covers.** Windows are identical across candidates and variants up to scale. **Victims and launch attempts are not**: rebalance and refusals change slot occupancy and attempt counters.
- **Pairing** is on seed, workload and a fixed pool universe.
- **Stream check (round-3 major).** The exported `pool_event` rows are filtered to the pools each run used, so they cannot be compared across shapes. Every v4 run instead emits `summary.event_stream` (§5): a versioned digest of **every** consumed pool event with t < t_end, computed **before** the used-pools filter, over (pool, event id, time, severity, `unavailable_s`, `shock_id`). The cutoff t_end is common to all runs of a cell. P3 asserts digest equality across runs paired on (cell, rep) **that share the eviction process and cutoff**. The failure-free all-on-demand comparator is excluded. A mismatch is an error.
- **Shocks.** Per-pool by default; `shock_coupled` keys on the shock id.

### 3.9 What this model is not

- Not partial capacity.
- Not regime-coupled.
- Not fitted to target types.
- Not on-demand scarcity, except V1-od.
- Not partial recovery after the first relaunch (Q12).

## 4. Configuration and contracts

### 4.0 Frozen fixtures (one owner each)

| Fixture | Path | Owner (writes) | Consumers (read-only) |
|---|---|---|---|
| Params | `spotlab/tests/fixtures/availability/params_v3.json` (exactly the §4.2 example) | **P1** | R1, R2, P2 |
| Run config | `tools/tests/fixtures/avail_run_v4.toml`: the planner's **complete emitted run.v2** for one OPF candidate of the committed minimal spec `tools/tests/fixtures/avail_spec_v4.toml`. It carries the **real SHA-256** of the params fixture. Normalization rule: the absolute repo root is written as `<REPO>`; R2's parse test substitutes it back; nothing else is normalized. | **P2** | R2 (parse test), R4 |
| Outputs | (i) `spotlab/tests/fixtures/avail_outputs_v1/{summary.json, instance_events.jsonl, instances.jsonl}`, hand-written from §5 and checked **only** by the narrower `validate_availability_blocks(summary, instance_events, instances)`. (ii) Once R3 and R4 land, a **full run directory** `spotlab/tests/fixtures/avail_run_dir/` (with `outputs.json` and every listed table) produced by a scripted OPF run, checked by `validate_run_dir`. | **R3** | P3 |
| Schema rules for §5 | `tools/common/outputs_schema.py` (`validate_availability_blocks` plus additions to `validate_run_dir`) | **P3** | R3 (CI runs both on the fixtures) |

A change to a fixture goes through its owner, with the consumers notified in the same commit.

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
- **`probe_s`** must be **finite and ≥ 1.0 s**, or `"oracle"` (§3.5.3 "Strictly advancing timers").
- **Legacy forms** (`from_fit`, `samples_s`) are unchanged.

### 4.2 Input file `env.availability.v3` (complete example)

The example has truncated sample arrays (3 completed + 1 censored per set). It is otherwise **complete and normative**: the fixture is this file verbatim. Keys marked † are read by Rust (R1/R2); all others are informational, for humans and the ledger.

```json
{
  "schema": "env.availability.v3",
  "unit": "time_to_observed_net_recovery",
  "measured_from": "kill",
  "interpretation_assumption": "spell length is read as the pool's spot launch unavailability; net counts can hide launches and collector latency is unknown",
  "source": { "dataset": "skypilot spot-traces preemption/4-node aws-08-03-2023",
              "instance_type": "p3.2xlarge", "tick_s": 300, "target_fleet": 4,
              "files": ["us-east-1f_v100_1.json", "us-east-2a_v100_1.json", "us-west-2c_v100_1.json"] },
  "defaults": { "trigger": "reference_loss", "n_ref": 4, "overlap": "no_extend", "duration": "empirical" },
  "sets": {
    "pooled": {
      "samples_s": [300.0, 1800.0, 7200.0],
      "censored_s": [3600.0],
      "n": 4, "n_censored": 1,
      "lognormal": { "mu": 7.427, "sigma": 1.326,
                     "mu_ci95": [7.25, 7.59], "sigma_ci95": [1.11, 1.54],
                     "fit": "tent_kernel_mle_truncated_k_ge_1", "bootstrap": "nonparametric_spell_resample_refit", "n_boot": 1000 },
      "empirical": { "median_s": 1800.0, "median_ci95_s": [1500.0, 2100.0],
                     "mean_completed_s": 6239.0, "mean_completed_ci95_s": [3247.0, 10308.0],
                     "mean_with_censored_s": 6437.0, "p90_s": 7200.0, "n_resample": 4000 }
    },
    "skypilot:us-east-1f": { "samples_s": [1800.0, 2700.0, 600.0], "censored_s": [900.0], "n": 4, "n_censored": 1,
                             "lognormal": { "mu": 7.650, "sigma": 1.546 }, "empirical": { "median_s": 1800.0 } }
  },
  "pool_map": [ { "match": "*|*|spot", "set": "pooled" } ],
  "diagnostics": { "kruskal_wallis_p": 0.023,
                   "loao_mwu_p": { "us-east-1f": 0.10, "us-east-2a": 0.0085, "us-west-2c": 0.57 },
                   "corroboration": { "skypilot_1node_2023-04_v100": { "n": 202, "median_s": 1424.0 } } },
  "caveats": ["net counts can hide launches", "collector latency unknown and unbounded by the data",
              "censored spells sampled at elapsed length", "partial recovery not modelled",
              "transfer to other instance types assumed"]
}
```

- **Read by Rust (R1/R2):**
  - `schema`† (must equal `"env.availability.v3"`);
  - `defaults`†;
  - `sets.<name>.samples_s`†, `censored_s`†;
  - `sets.<name>.lognormal.mu`†, `sigma`†;
  - `pool_map`† (first match wins; `match` is `type|zone|market` with `*` wildcards).
- **Sampler:** sorted(`samples_s` ∪ `censored_s`).
- **Validation:**
  - every universe spot pool must match;
  - samples finite and ≥ 0;
  - `n = len(samples_s) + len(censored_s)`.
- **Relation to rev. 3:** these are the rev. 3 field names, now fully pinned. This is not a P1 interface change.

### 4.3 Trait and type changes (spotlab-core)

```rust
pub enum WindowOutcome {
    NotApplicable,                                   // AlwaysAvailable, legacy forms, cap_to
    NotTriggered,
    Suppressed { open_until: Time },                 // end₁ of the open opener
    Opened { start: Time, end1: Time, end: Time, d_s: f64, u: f64, set: SetId },  // raw interval
}
pub enum UnavailReason { Window, Cap, LaunchDraw, OdInSpotWindow }
pub enum LaunchDecision { Now, At(Time),
    Unavailable { until: Time, reason: UnavailReason, window_event: Option<EventId> } }

/// Merged-union coverage of one pool (R1). Openers arrive with nondecreasing `start`.
pub struct CoverageAcc {
    costed: (Time, Time),          // (t_warm, t_end), fixed at construction
    cur: Option<(Time, Time)>,     // open merged segment [s, e)
    closed_window_s: f64,          // closed segments ∩ [t_warm, t_end)
    closed_run_s: f64,             // closed segments ∩ [0, ∞): a closed segment ends before a later start ≤ sim_end
}
impl CoverageAcc {
    pub fn new(costed: (Time, Time)) -> Self;
    pub fn add(&mut self, start: Time, end: Time);           // debug-asserts start ≥ previous start
    pub fn totals(&self, sim_end: Time) -> CoverageTotals;   // adds `cur` clipped to each scope
}
pub struct CoverageTotals { pub coverage_s_window: f64, pub coverage_s_run: f64 }

pub trait Availability: Send {
    fn on_event(&mut self, ev: &PoolEvent) -> WindowOutcome;            // was ()
    fn can_launch(&mut self, t: Time, key: &LaunchKey, live_in_pool: u32) -> LaunchDecision;
    fn coverage(&self, _pool: &PoolKey, _sim_end: Time) -> Option<CoverageTotals> { None }
    fn info(&self) -> serde_json::Value { serde_json::Value::Null }
}
// Windowed::new(spec, params, rep_seed, universe, costed: (Time, Time))   ← R1 interface change (rev. 4)

// types.rs
pub struct InstanceView { /* existing */ pub launched_s: Time, pub draining_since: Option<Time> }
pub enum LaunchPurpose { Initial, Replacement, Standby, Fallback, Rebalance }
pub struct LaunchRequest { /* existing */ pub purpose: LaunchPurpose }   // serde default Replacement
// traits.rs
pub trait Ctx { /* existing */ fn note(&mut self, n: PolicyNote);        // buffers Action::Note (§3.5.3); test doubles ignore
    fn fail(&mut self, msg: String) { panic!("policy error: {msg}") } // DriverCtx: push to errors → run fails (rev. 7)
}
// DriverCtx::set_timer: also rejects !t.is_finite() (rev. 7); t == now stays accepted for legacy
// driver: enum Ext { /* existing */ Drained(InstanceId) }  with  const C_DRAINED: u8 = 4;   (§3.5.4)
pub trait RecoveryPolicy { /* existing */
    fn on_drained(&mut self, _ctx: &mut dyn Ctx, _inst: InstanceId) {}  // §3.5.4
    fn wants_drained(&self) -> bool { false }
}
```

- **`launched_s`** comes from the instance record (`Inst.launched_s`, set when `Action::Launch` is applied). For a launch accepted in the current callback, policies use `ctx.now()` (§3.5.3 R1).
- **`CoverageAcc::add` semantics:**
  - if `cur` is `None` or `start > cur.e`: close `cur` (add its length to both closed sums, the window sum clipped to `costed`), then `cur = (start, end)`;
  - else `cur.e = max(cur.e, end)`.
  - **As implemented (R1 review M2):** the `closed_run_s` invariant ("a closed segment ends before a later start ≤ sim_end") holds only for `window_start = "event"`. With `"kill"`, lead > 0 and scale > 1, a later start (t_s + lead) can exceed both the earlier segment's end and `sim_end`. So R1 keeps the closed segments (O(#disjoint episodes)) in place of `closed_run_s` and clips them to `[0, sim_end]` in `totals`. Non-finite or empty intervals are ignored, and a NaN `sim_end` counts no run coverage.
- `AlwaysAvailable` and every test double are updated.

### 4.4 experiment.v3, planner, and the emitted run config

| Item | Spec |
|---|---|
| Path and hash | Resolve `unavailable.params` like `process.fit`, compute and write `params_sha256`. The burst bundle includes `data/env/availability/`. |
| Nested axis | `unavailable.scale` lists become axis `environment.unavailable.scale` (whitelist only). |
| Robustness alternative | `unavailable_scale = v`; `availability = "always"` strips `unavailable`, `launch` and `availability_window_start`. |
| Event-conditioned arms | `ec_env_section()` copies `unavailable` and `launch`. **`ec_key` = hash(base-arm pairing key, the canonical event-arm `[environment]` section actually emitted)**. Warn when `h_rec_s` < p90 × scale. |
| OPF axes (`candidates.py`) | Add OPF to `REPLACE_AT_POLICIES`. `POLICY_PARAMS["overprovision_fallback"] = (rebalance, rebalance_probe_s, rebalance_cooldown_s, rebalance_budget_frac, rebalance_drain_timeout_s, od_fallback)`. `_policy_tables` applies parameter axes to OPF as well as migration policies. Validation: `rebalance` ∈ {none, spothedge}; `rebalance_probe_s` **finite, ≥ 1.0**; cooldown **finite**, ≥ 0; budget ∈ (0, 1]; timeout **finite, ≥ 1.0**; `od_fallback` bool. (Rev. 6 tightens this; flagged for P2.) |
| Dedup guard | `_drop_opf_without_standby` is refused with `unavailable.params`. |
| Outputs flags | v4 specs set `fleet_mix`, `policy_notes`, `event_digest` and `subwindow_s = 21600` in **every** variant, V0 included. |
| V0 reuse | Dropped; V0 runs fresh. |
| Ledger | Columns: `availability_scale`, `availability_params_sha`, `availability_trigger`, `event_stream_sha256`, `realized_spot_share_<role>`, `od_fallback_instance_s`, `deficit_s_<role>`, rebalance counts, per-sub-window cost, n_counted and n_slo. |

**Emitted run.v2 for a v4 OPF candidate.** This is an illustrative excerpt; the normative artefact is the complete fixture (§4.0). `run_config.py` already moves `policy_params` into `[policy]` with `name`.

```toml
[environment]
availability = "windowed"
unavailable = { params = "/abs/.../params_v3.json", params_sha256 = "<64 hex>", scale = 1.0 }
availability_window_start = "event"
# ... regime process, lifecycle, network, provider as today

[candidate]
policy = "overprovision_fallback"
replace_at = "notice"
# ... aggregated shape as today (instance_type, tp, replicas, spot_fraction, standby = 1)

[policy]
name = "overprovision_fallback"
rebalance = "spothedge"
rebalance_probe_s = 180.0
rebalance_cooldown_s = 0.0
rebalance_budget_frac = 0.1
rebalance_drain_timeout_s = 600.0
od_fallback = true

[outputs]
fleet_mix = true
policy_notes = true
event_digest = true
subwindow_s = 21600.0
```

- **Rust parsing (R2):** `PolicySection` gains the six keys as `Option<_>`, and `OutputsSection` gains the four flags as `Option<_>`. The builder reads `replace_at` for OPF from `[candidate]` and lifts the OPF rejection.
- **Manifest:** records the resolved OPF parameters only when any is present (skip-serialized otherwise).

## 5. Outputs (outputs.v1, additive)

| Where | Addition | Emitted when |
|---|---|---|
| `pool_event` rows | `details.window`: `{outcome: opened, start_s, end_s (raw, scaled), end1_s, d_s, u, set}`, `{outcome: suppressed, open_until_s}`, `{outcome: not_triggered}` or `{outcome: not_applicable}` | `params` set |
| `launch_unavailable` rows | `details.reason`, `details.window_event_id`, `details.retry_at_s`, `details.key_ns` | `params` set (R3 review: legacy refusal rows stay byte-identical) |
| `instances.jsonl` | `purpose` | Only with `[outputs] fleet_mix = true` (absent otherwise, for every purpose) |
| `instance_events` kind `opf_note` | Typed `PolicyNote` (§3.5.3): `{note: recovery, victim, phase: notice|kill|retry, outcome, standby?, inst?, market?, at?}`; rows follow their action rows or `{note: rebalance, od, spot, transition, reason}` | `[outputs] policy_notes = true` |
| `summary.availability` | Below | `params` set |
| `summary.fleet_mix` | Per role: `realized_spot_share` (or null), `od_fallback_instance_s`, `deficit_s`, rebalance counts `{prespin_started, committed, committed_od_terminated, abandoned, drained, drain_timeouts, drain_interrupted, adopted_as_recovery, probe_deferred_deficit, probe_deferred_budget}`, and the same share and seconds per sub-window | `[outputs] fleet_mix = true` |
| `summary.event_stream` | `{version: "pool_event_stream.v1", cutoff_s: t_end, n_events, sha256}` | `[outputs] event_digest = true` |
| `summary.subwindows` | `subwindow_s`, `items: [{k, t0_s, t1_s, cost, bill: {serving, idle, standby, startup, noticed, refunded, transfer, total}, n_counted, n_slo: {<slo>: n}}]`, `residual_cost` | `[outputs] subwindow_s` set |

All four new summary keys are optional entries in `SUMMARY_V1_KEYS`.

**`summary.event_stream`** (R3).
- In `Driver::pool_event`, **before** any victim or used-pools logic, every consumed event with t < t_end appends one line to a SHA-256 stream:
  `"{pool}\t{event_id}\t{t.to_bits():016x}\t{severity_json}\t{unavailable_s_json}\t{shock_id_json}\n"` (`shock_id_json` = `null` without a shock).
- `severity_json` and `unavailable_s_json` are the canonical `serde_json` serializations already used in the `pool_event` row (`null` when absent).
- Lines are in consumption order, which is event-id order within a time.
- The version string pins this format.

**`summary.subwindows`** (R3): the exact cost source for §6.4.
- For k = 0…⌈(t_end − t_warm)/Δ⌉ − 1, with Δ = `subwindow_s`: w_k = [t_warm + kΔ, min(t_warm + (k+1)Δ, t_end)).
- It is computed by **the same code path as `summary.daily`** (`record.rs`, generalized from Δ = 86,400 s):
  - instance bills `bill(i, w_k)` with every category, refunds included;
  - weight-load transfer charged at flow start;
  - migration bytes charged at delivery or abort;
  - n_counted and n_slo by the daily attribution.
- `residual_cost = summary.cost − Σ_k cost_k` is reported. It is reported as computed, with no claim about which billing adjustments cause it. `summary.daily` is unchanged. R3's **boundary test**: one instance whose lifetime spans two sub-windows, with a refund or minimum top-up and weight-load and migration transfer charges. Each sub-window's bill must equal a hand-computed expectation from the billing rules, and the residual must equal its hand-computed value. P3 reports the residual for every run and uses Σ sub-windows as the early/late cost.

**`summary.availability.per_pool[pool]`.** Every counter exists in two scopes, by event or refusal time:
- `_window`: [t_warm, t_end);
- `_run`: [0, sim_end].

The counters are `events`, `opened`, `suppressed`, `not_triggered`, `not_applicable`, `coverage_s` (from `CoverageTotals`) and `refusals` (reason = window).

**Invariants** (`validate_run_dir`, P3), each checked only in its declared scope:
1. `opened_x + suppressed_x + not_triggered_x + not_applicable_x = events_x`.
2. `events_window = summary.per_pool[pool].pool_events`.
3. `refusals_run` = the count of `launch_unavailable` rows with reason = window in the pool.
4. `coverage_s_window ≤ t_end − t_warm`, and `coverage_s_run ≤ sim_end`.
5. `summary.event_stream.n_events` ≥ Σ_pool `events_window`, with equality when t_warm = 0.
6. With `policy_notes`, the following hold:
   - every `fb` entry (keyed by `od`) ends in exactly one terminal transition (`committed_od_terminated`, `drained`, `drain_timeout`, `drain_interrupted`, `fallback_interrupted`, `adopted_as_recovery`) or is open at the run end, and every `committed` is followed by `drained`, `drain_timeout`, `drain_interrupted` or the run end;
   - each fallback owns at most one replacement at a time. A closing note must match that open owner, and a terminal note that does not close ownership requires the owner to have been closed already. Open ownership at run end is allowed;
   - every recovery victim has at most one `promoted`, `launched` or `adopted` outcome.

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

**Reps:** reps 0–2 are selection, reps 3–8 held-out; seeds are shared across variants. **Cost basis:** 0.05 CPU-h per long-horizon run.

| Block | Cells | Variants | Candidates | Runs | CPU-h | Role |
|---|---|---|---|---|---|---|
| 0 smoke | h = 10 | V0, V1, V2 | 4 | 12 | < 1 | Windows, probes, obligations, rebalance notes, fleet_mix, event digest and sub-windows visible |
| **1 gate core** | h = 10 | V0, V½, V1, V2 | 12 | 432 | **≈ 22** | P1, P2, F-Q |
| 1-H (not gated) | h = 3, 30 | V0, V1 | 12 | 432 | ≈ 22 | F-B |
| 1-S sensitivities | h = 10 | V1-od, V1-cd900, V1-nofb | 6 OPF | 162 | ≈ 8 | OPF robustness (secondary) |
| 1-Br bridge | h = 10 | V0-kill | 6 OPF | 54 | ≈ 3 | v3 → v4 attribution (secondary) |
| ff | – | – | 12 + 2 on-demand | 126 | ≈ 6 | c_A selection; on-demand comparator |
| **Total** | | | | **≈ 1,206** | **≈ 60** | |
| 1-ext (pre-declared) | h = 10 | V0, V½, V1, V2, plus failure-free all-on-demand | 12 + 2 on-demand | +192 + 8 failure-free (reps 9–12) | +10 | §6.3 extension rule |

- All blocks launch together.
- **v3 → v4 bridge.** Under V0, OPF@kill without rebalance is v3 OPF (golden-checked). Rebalance is inert under V0, so V0-kill = v3 OPF up to run ids. The decomposition (v3 = V0-kill) → V0 (OPF@notice) → V1 (OPF@notice) gives paired contrasts per step.

### 6.3 Statistics and decision rule

**Data and estimands.**
- Per (candidate c, variant k, rep r), over the costed window: C = cost, N = n_SLO (`interactive`), M = n_counted.
- Over a rep set R: J = ΣC/ΣN and Q = ΣN/ΣM.

**Paired contrasts** (the `ratio_ci_delta` linearization applied pairwise; P3 `paired_log_ratio_ci`, `paired_diff_ci`).
- **Log cost ratio** of arms a, b on the same reps (n = |R|): L = ln J_a − ln J_b, z_r = (C_a,r/C̄_a − N_a,r/N̄_a) − (C_b,r/C̄_b − N_b,r/N̄_b), se = sd(z)/√n, **90% CI = L ± t₀.₉₅,ₙ₋₁·se**.
- **Q difference:** z_r = (N_a,r − Q_a M_a,r)/M̄_a − (N_b,r − Q_b M_b,r)/M̄_b.
- **Four-arm contrasts** sum the signed influence terms.
- **n = 1** returns the point estimate with NaN bounds (as `ratio_ci_delta` for n < 2).
- **Single-arm Q interval:** `ratio_ci_delta(N, M, level = 0.90)`.
- **No permutation test.** Intervals are nominal 90%; after the data-dependent extension they have nominal coverage only.

**Completeness against the planned grid** (round-5 major 3).
- **Source:** the runner's own contract.
  - Expected runs are the lines of **`plan.jsonl`** from the base plan **and** the extension plan, if run.
  - Plan lines are **deduplicated by `planner_key`** across base and extension (the stage planner emits reps 0 … n_sel + n_ho − 1 in both).
  - Each line is joined by **`planner_key`** to the **latest** `index.jsonl` entry for that key in the experiment's runs directory (the runner's `_read_index`).
  - **Serving-equivalence siblings** (round-6 major 4): a `failure_free` line with `ff_rebill` covers `[meta.candidate_key] + [s.candidate_key for s in meta.ff_siblings or []]`, as the runner does. Every sibling inherits the representative line's run state. Their ledger rows come from `analysis/ff_rebill.py` (`planner_key = "<rep>+rebill:<sib>"`) and are not themselves planned keys.
  - There is no `runs.jsonl`; rev. 5's name was wrong.
- **Run states** (per planned key):

  | State | Source | Meaning for analysis |
  |---|---|---|
  | `unsupported` | plan line `status = "unsupported"` | Statically not runnable. The (candidate, cell, mode) is **removed from the candidate set** before selection, the same for every variant, and reported. It is never "missing". |
  | `ok` | latest index `status = "ok"` | Complete |
  | `completed_infeasible` | latest index `status` starts with `infeasible(` (failure-free packing, OOM or `unstable`), or a failure run skipped by the runner because its failure-free run was infeasible | Complete. In a **selection** rep, the candidate is **ineligible** for the selector that uses those runs. In a **held-out** rep, the arm is `heldout_infeasible` by arm rule 2 (J = ∞), whatever the other reps show. Never "missing". |
  | `missing` | no index entry, or latest entry `error` | Absent or failed: **missing** |

- **Selector eligibility:**
  - A candidate is **eligible** for a selector if it is planned (not `unsupported`) and none of its selection runs is `completed_infeasible`.
  - The selector is `incomplete` only if an **eligible** candidate has a `missing` selection run.
  - Hence c_A (failure-free) with one candidate `infeasible(unstable)` is not incomplete; that candidate is simply ineligible.
- `argmin_J` receives the ineligible set and the missing set separately.

**Selector outcomes** (selection reps 0–2). A selector is one of c_A, c_F,V0, c_F,V1, or c_σ,k(h):

| Outcome | Condition |
|---|---|
| `incomplete` | Some **eligible** candidate the selector ranges over has a `missing` selection run |
| `none` | Complete, and no eligible candidate is selection-feasible |
| `chosen(c)` | Complete, and c is the argmin (ties: key order) |

**Arm outcomes** (held-out reps) for a concrete candidate c under variant k, in **precedence order**:

| # | Class | Condition | Can fire a rule? |
|---|---|---|---|
| 1 | `missing` | Any planned held-out run of (c, k) is in state `missing` | No ("incomplete"; rerun once, then report) |
| 2 | `heldout_infeasible` | Any planned held-out run of (c, k), or of its failure-free run that gates it, is `completed_infeasible` (including runner-skipped failure runs). Rows of skipped runs have no `n_counted` and are **not** pooled into ΣM, so they cannot fall to rule 3, and surviving reps are never evaluated alone. | F-Q, F-B |
| 3 | `zero_units` | ΣM = 0 (Q undefined) | No (reported) |
| 4 | `heldout_infeasible` | ΣN = 0 (J = ∞), **or** Q 90% upper bound **< 0.95** | F-Q, F-B |
| 5 | `feasible` | Q 90% lower bound **≥ 0.95** (inclusive), and J finite | P1, P2, F-B |
| 6 | `feasibility_unresolved` | Otherwise, including an undefined interval (NaN se) | No (reported) |

Exactly 0.95: a lower bound equal to 0.95 is `feasible`; an upper bound equal to 0.95 is not `heldout_infeasible`.

**Primary rules at h = 10, V1 vs V0.**
- **P1, F1 envelope cost.**
  - Requires both selectors `chosen` (c_F,V0 = a, c_F,V1 = b), arm (a, V0) `feasible`, and arm (b, V1) `feasible`.
  - L₁ = ln J_V1(b) − ln J_V0(a), paired on held-out reps.
  - Otherwise P1 is not evaluated and the selector and arm outcomes are reported.
- **P2, F2 regret change.**
  - Requires c_A, c_F,V0 and c_F,V1 all `chosen`, and the four arms (c_A, V0), (c_F,V0, V0), (c_A, V1), (c_F,V1, V1) all `feasible`.
  - Δ = [ln J_V1(c_A) − ln J_V1(c_F,V1)] − [ln J_V0(c_A) − ln J_V0(c_F,V0)].
- **F-Q, feasibility** (round-5 major 2). The **home variant** of a chosen candidate is V0 for c_F,V0 and for c_A (whose failure-free choice is evaluated first under V0), and V1 for c_F,V1.
  - F-Q **fires** iff, for some concrete chosen candidate c, arm (c, home) is **`feasible`** and arm (c, other variant) is **`heldout_infeasible`**. That is a confirmed held-out loss or gain of feasibility of an actual choice, in either direction.
  - **Selector `none`** never fires F-Q by itself; it is reported ("no selection-feasible candidate under Vk"). Rev. 5's F-Q(b) is dropped: when it was confirmed it reduced to the rule above, and otherwise it was a selection-only trigger.
  - **Incomplete selectors** contribute no comparison, and **do not override** a confirmed comparison from another chosen candidate.
  - **Status** (round-6 minor 6): `fired` if any confirmed comparison fires; else `incomplete` if any selector is `incomplete` or any chosen candidate's home or other arm is `missing` (the rerun-once signal); else `not_fired`.
  - Candidate-level counts over all 12 are secondary.
- **F-B, break-even.** Blocks 1-H and 1 (h ∈ {3, 10, 30}).
  - For each fleet class σ and the best spot-using envelope: selector c_σ,k(h), and B = ln J_k(c_σ,k(h)) − ln J_OD. B is paired over held-out reps; J_OD is the selection-chosen all-on-demand candidate, failure-free, on the same reps.
  - Class at each h:

    | Class | Condition |
    |---|---|
    | cheaper | `chosen` and arm `feasible`, **the comparator (c_OD, ff) chosen and `feasible`**, and CI upper < 0 |
    | costlier | `chosen` and arm `feasible`, **the comparator (c_OD, ff) chosen and `feasible`**, and CI lower > 0 |
    | infeasible | Arm `heldout_infeasible` of the chosen candidate; **or**, when the selector is `none`, the class has **at least one** eligible candidate and **every** eligible candidate is `heldout_infeasible` (held-out confirmation). A class with no eligible candidate is `unresolved`. Stage 1 does **not** accept selection-only evidence: a selector `none` without that confirmation is `unresolved`. |
    | unresolved | Anything else (incl. `missing`, `zero_units`, `feasibility_unresolved`, selector `incomplete`, or a CI spanning 0) |

  - Crossing brackets between adjacent resolved classes are reported.
  - **Fires** if any h's resolved class differs between V0 and V1.

**Materiality tiers** (P1, P2, and the switching cost; m = ln 1.05):
- **"material"**: the 90% CI lies entirely beyond ±m.
- **"nonzero, estimated ≥ 5%"**: |point| ≥ m and the CI excludes 0.
- Either tier fires. Reports state the tier.

**What triggers a v4 sweep.** Any of P1, P2, F-Q or F-B firing at V1: an OR across four pre-declared screens, with **no joint error rate or joint interpretation claimed**. A rule that is "incomplete" neither fires nor blocks the others. It is reported, and the runs are rerun once.

**Decision-change claim (F2).** Needs c_F,V1 ≠ c_F,V0 (both `chosen`) **and** the switching cost S = ln J_V1(c_F,V0) − ln J_V1(c_F,V1) at either tier, with both arms `feasible`. Alternatively, arm (c_F,V0, V1) is `heldout_infeasible` and arm (c_F,V1, V1) is `feasible`.
- *Amendment (P3 review):* the claim is one-sided and requires **S > 0** (90% CI lower > 0). A tier-level negative S is reported as a `reversal` and is never claimed.

**Secondary (reported, never triggering):** V½ and V2 versions, per-candidate ΔJ and ΔQ, F2 Pareto membership, blocks 1-S and 1-Br.

**Extension (pre-declared, once).**
- **When:** after the gate core, if P1 or P2 was evaluated and its CI half-width > m, or its CI is undefined although all its arms are `feasible`.
- **Runs appended for reps 9–12** (selection frozen from reps 0–2):
  - every gate-core arm: 12 candidates × 4 variants × 4 reps = 192. This includes all four P2 arms, since c_A, c_F,V0 and c_F,V1 are among the 12;
  - **the paired all-on-demand comparator** for F-B at h = 10: 2 shapes × 4 reps = 8 failure-free runs.
- **Recompute** P1, P2, F-Q, and F-B at h = 10 on reps 3–12, and report as is.
- **F-B at h = 3 and 30** stays at reps 3–8, so classes at different h then rest on different n, which is stated.
- A CI still undefined at n = 10 is reported "undefined (n = 10)", and the rule does not fire.

### 6.4 Finite-horizon label and early/late diagnostic

- A 1 h warm-up plus 12 costed hours covers 3.9 pooled mean regime cycles, below arch §6.3's 20-cycle criterion. **Stage 1 is labelled a finite-horizon pilot.**
- **Cost source:** `summary.subwindows` with Δ = 21,600 s: early = w₀ = [1 h, 7 h), late = w₁ = [7 h, 13 h). That is exact bill categories, refunds and transfer (§5).
- For P1's arms, compute L₁ per half: L₁,early and L₁,late.
- **Reported:**
  - the signed difference **δ = L₁,late − L₁,early** (positive = the V1 penalty grows late), with its paired four-arm CI;
  - **per-half held-out Q** for each P1 arm;
  - per-half realized spot share for OPF arms.
- **Flag:** **|δ| ≥ ln 1.05 with a CI excluding 0** (either direction) marks the result "**horizon-sensitive**" (initialization bias or renewed absorption). The flag is a label, not a trigger.
- If either half has an arm whose class is not `feasible` (per-half Q), δ is not computed and the per-half classes are reported.

## 7. Work packages

Two implementers:
- **Rust (core, driver, policy):** one implementer.
- **Python (fit tool, planner, analysis):** another.

Each WP is reviewed by a different model.
- **R1 and P1 are in flight** from rev. 3, with the one R1 interface change named at the top.
- The other WPs start when G0 round 4 passes the relevant section.
- Fixtures and owners: §4.0.

| WP | Owner | Scope | Tests / acceptance | Est. |
|---|---|---|---|---|
| **R1** core availability (in flight) | Rust | §3.1–3.3: `Windowed` trigger, scale-1 openers, raw intervals, empirical/lognormal Q, `pool_map`, `shock_coupled`, `od_in_spot_window`, `CoverageAcc` (§4.3), trait change, `NotApplicable`, `cap_to` + `unavailable_s` config error. **Rev. 4 delta:** constructor takes `costed`; `coverage()` returns `CoverageTotals`. | Unit: p_trig cases; suppression; tie at `end`; pointwise nesting property test; `CoverageAcc` = brute-force union in both scopes; windows depend only on (seed, pool, events); keyed vector; legacy unchanged; parses the params fixture | 1.5 d |
| **R2** config, manifest | Rust | Single-buffer params hash; overrides; `auto`; resolved trigger rate in the manifest; `[policy]` OPF keys and `[outputs]` flags (§4.4); OPF `replace_at` from `[candidate]`; finite-bound checks (§3.5.3, §4.1, §4.4) | Config errors (`probe_s`, `rebalance_probe_s` or `rebalance_drain_timeout_s` non-finite or < 1.0; cooldown non-finite or < 0; budget ∉ (0, 1]; sha mismatch); the run-config fixture parses; 13 goldens unchanged | 0.5 d |
| **R3** driver and outputs | Rust | Probe conversion; `launch_unavailable` details; `summary.availability` (two scopes); `InstanceView.launched_s` and `draining_since`; `LaunchRequest.purpose` through `LaunchAction`; `Ctx::note` → `opf_note` rows; **`Ctx::fail` → policy error, `set_timer` rejects non-finite t**; **drain-complete detection, `Ext::Drained` wakeup, engine barrier, step 6a dispatch** (§3.5.4); `Action::Note` buffering; `fleet_mix`; `event_stream`; `subwindows` (generalized daily); outputs fixture owner | Scripted tests: probes at 180 s; refusal reasons; CRN of `details.window`; drain-complete fires once and only after all replicas retire, **including a P/D instance with a hand-off in flight at drain time**; §3.5.4 tests 1–5 (isolated retirement with no external event; retirement generated during an external step; P/D; kills; legacy trace identity), plus the step-6a batch test (a same-t timer plus two completions and a stale wake); spot share excludes noticed instances; note rows follow their action rows in `instance_events.jsonl`, including `launch_scheduled`; event digest equal across two candidates with different used pools; sub-window boundary test (§5); spot share null at zero capacity | 2.5 d |
| **R4** OPF | Rust | §3.5.1–3.5.3: lineage, obligations, `start_active`, rebalance R1–R9 (incl. R8 interruption of o), deficit incl. promoting standbys, single tag allocator, `od_fallback`, V1-od handling, `PolicyNote` emission | §3.5.2 tests 1–5; rebalance: (6) fallback → commit → drain → `on_drained` terminate; (7) notice on r in Prespin: abandon, `owner[r]` removed, **no terminate of r**, no obligation, o kept, r's bill gets the provider-kill refund; (8) kill of r without notice: same; (9) notice on r after commit: r's own obligation, o not restored; (10) o not ready at commit: o terminated; (11) deficit or `Retry` defers probes, commit not deferred; (12) budget uses `rebalance_budget_frac`; (13) stale timers after abandon or commit ignored; (14) drain timeout → `WorkerKilled` failures resubmitted via `on_failed`; (15) configured on-demand lineage never rebalanced or spot-replaced; (16) legacy OPF byte-identical on the OPF golden; (17) 48 h recurring-window run: spot share above a floor; (18) `od_fallback = false` never launches on-demand; (19) no zero-delay timer is ever armed; (20) R8 each row: o noticed in Serving / Prespin / Draining, giving exactly one obligation (Serving), r adopted (Prespin) or none (Draining), with probe and timeout fenced; **run past o's kill at notice + lead: the Draining case launches nothing and the fleet stays at N**; (21) a promoting resident standby keeps D = 0; (22) legacy `ext_seq` order of same-t timers unchanged; **(23)** o noticed at the same t as `on_ready(r)` (o serving, and o still starting): adoption, no drain or terminate of o, o's bill and refund equal the no-rebalance run, the later step-5 `on_notice(o)` is a no-op, and its kill removes the `Satisfied` obligation; **(24)** o killed at the same t as `on_ready(r)`: adoption, the step-5 `on_kill(o)` launches nothing; **(25)** in a driver run, r noticed and abandoned, then its provider kill at notice + lead: `on_kill(r)` arrives, no obligation, no launch, `dismissed` empty afterwards; **(27)** o killed without notice while r starts: adoption, no stored obligation; **(28)** o killed and r noticed at the same t: r dismissed, o gets one ordinary obligation, `on_notice(r)` ignored; **(26)** timer guard tests (i)–(iii) at now = 3,600 s | 2.5 d |
| **R5** golden | Rust | One new fixture `avail_windows` (OPF@notice; scripted events; params fixture). `GOLDEN_ONLY=<name>` single-fixture capture; `GOLDEN.json` keeps top-level anchor `20d4768e` and gains `fixtures.<name>.source_commit`; capture asserts the other fixtures are byte-identical | `golden_reproduces` on 14; capture refuses to touch others. OPF@notice covers launch refusal, on-demand fallback and its ready join within the 90 s run. | 0.25 d |
| **R6** env consistency | Rust | refstats `--availability`: the §2.4 statistics through the shipped `Windowed` (common exogenous stream, launch-time checks, event-keyed durations) | **Acceptance = an exact regression target:** the first reviewed output on a fixed seed set is frozen as `spotlab/tests/fixtures/refstats_availability.json` and checked exactly thereafter. Agreement with `results/predcheck.txt` bands is **reported as an empirical comparison, not an acceptance invariant**: launch-time checks change semantics even for the design trigger when a window opens during a queued 150 s return. | 0.5 d |
| **P1** fit tool (in flight) | Python | `tools/env/fit_availability.py` from `t1fit.py`; writes `env.availability.v3` exactly as §4.2; owns the params fixture | Synthetic traces (censoring, ramp, never-full, K ≥ 1, tent sums to 1, analytic G = quadrature); **tail-cancellation test** (second differences at k ≥ 1,000 ticks against high-precision quadrature, relative error ≤ 1e-6); **reject failed optimizer fits** (non-converged or σ at a bound → error, and the failed bootstrap refit is counted and reported); real data reproduces §2.3 | 0.5 d |
| **P2** planner | Python | §4.4: path and hash, nested axis, `unavailable_scale`, `ec_key`, OPF axes and validation, dedup guard, outputs flags, ledger; owns the run-config fixture | Distinct `env_id` per scale and sha; ec keys differ by scale while base arms pair; OPF axes expand and validate; the emitted TOML equals the fixture | 1 d |
| **P3** analysis | Python | §6.3–6.4 and §5 invariants: paired contrasts, outcome classes, P1/P2/F-Q/F-B, tiers, trigger OR, extension rule, event-stream check, sub-window early/late, spot-degraded marks, report section; owns `tools/common/outputs_schema.py` rules; **planned-grid completeness** from `plan.jsonl` (base + extension) joined to the latest `index.jsonl` entry per `planner_key`, with the unsupported / completed-infeasible / missing states; selector eligibility; selector vs arm outcomes | Synthetic ledgers covering every class and rule, with each class combination at least once; n = 1 returns a point estimate with NaN bounds; non-monotone F-B; tier wording; extension with frozen selection; digest mismatch raises; the outputs fixture validates | 2 d |
| **X** experiment | coordinator | `experiments/avail_bracket_f1f2.toml` (§6.2), all blocks | Block 0 checks, then launch | runs |

**Totals:** Rust ≈ 7.75 d; Python ≈ 3.5 d.
- **Order:**
  - Rust: R1 → R2 → R3 → R4 → R5, with R6 after R2.
  - Python: P1 ∥ P2 → P3.
- **Integration gate:** the three fixtures agree (R2 parses P2's run config; P3 validates R3's outputs; R1 reads P1's params). Then an integration review by a different model, Colab full suites, and block 0.

### 7.1 Golden and result impact

- **Existing 13 goldens:** byte-identical. Every new field and output is absent at legacy defaults:
  - `purpose` is serialized only with `fleet_mix`;
  - the four `launch_unavailable` refusal keys only with `params`;
  - no `[policy]` OPF keys;
  - no `[outputs]` flags, so there are no `opf_note`, `fleet_mix`, `event_stream` or `subwindows` outputs;
  - the `Ext::Drained` wakeup, engine barrier and step 6a run only with tracked drains (`wants_drained` and a drained instance);
  - `draining_since` is not serialized.

  The R5 capture asserts it.
- **Legacy OPF:** unchanged (R4 test 16; §3.5.2 legacy equivalence).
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

## Appendix C. Round-3 findings (G0 r3, Codex, of d928665)

| Finding | Accepted? | Resolution |
|---|---|---|
| **C1** OPF@notice lacks a one-for-one recovery contract | **Accepted** (verified: today `covered` means "standby promoted", and the kill replenishes a standby) | §3.5.2: per-victim obligations with distinct `Promoted` / `Satisfied` / `Retry` / `Open` outcomes, carried through the kill. Interruption of an accepted replacement creates its own obligation and never reopens the victim's. `Retry` acceptance on on-demand registers `fb`; `od_fallback = false` is honoured. Codex's test is §3.5.2 test 1, with variants 2–5. Legacy equivalence is stated and tested (R4 test 16). |
| **C2** drain callback weaker than IL's predicate; draining invisible; `FailKind::Terminated` does not exist | **Accepted** (verified: IL `drain_worker` retires a replica only after queues and hand-offs to or from it complete; `Action::Drain` leaves `Serving`; `FailKind` has no `Terminated`; `UserTerminate` yields `WorkerKilled` → `on_failed`) | §3.5.4: drain-complete = all engine replicas retired by IL (hand-offs included), detected on `WorkerEvent::Removed` or at drain of a worker-less instance, dispatched once at new step 6a before same-t timers and never in-callback. `InstanceView.draining_since`. Timeout reuses `WorkerKilled` → `on_failed`; no new `FailKind`, no output change. |
| **Major:** prespin ownership; priority at commit vs start; deficit predicate; tag allocator; probe > 0; budget formula | **Accepted** | R3 removes `owner[r]` explicitly. Priority applies at start only; commit is unconditional, because it swaps one-for-one, and the step-4-before-step-5 ordering is stated. Deficit includes Initializing and scheduled launches and excludes drains. One `TagAlloc` for all four timer kinds, legacy tag order preserved. Probes strictly > 0 and no zero-delay timers (R4 test 19). Budget uses `rebalance_budget_frac`. |
| **Major:** `launched_s` invisible in the accepting callback; Launched vs Scheduled; transition record; configured on-demand lineage | **Accepted** | t_acc = `ctx.now()` for both outcomes (§3.5.3 R1). Typed `PolicyNote` via `Ctx::note` with both ids and the reason. Lineage (§3.5.1) keeps configured on-demand capacity on-demand. |
| **Major:** decision table incomplete | **Accepted** | §6.3 outcome classes (`missing`, `selection_none`, `heldout_infeasible`, `feasibility_unresolved`, `feasible`). P1 and P2 evaluated only on feasible paths; feasibility changes go to F-Q; "cheaper" requires `feasible`; infeasible is its own F-B class. v4 trigger = OR of P1, P2, F-Q and F-B, stated explicitly. |
| **Major:** materiality wording; OR interpretation; extension | **Accepted** | Two-tier wording ("material" only if the CI clears 5%). No joint interpretation of the OR. Extension = +4 held-out reps, selection frozen, undefined-CI handling, nominal coverage only (§6.3). |
| **Major:** CRN check on filtered rows; early/late cost source | **Accepted** (verified: `used_pools.v2` filter in `record.rs`; transfer charged in `record.rs`, not in request rows) | `summary.event_stream`: versioned digest before filtering, common cutoff t_end (§3.8, §5). `summary.subwindows` reuses the `summary.daily` code path, all bill categories plus transfer, with a residual check (§5, §6.4). |
| **Major:** contracts (v3 example, `CoverageAcc`, OPF TOML, fixtures and owners, R6 target) | **Accepted** | §4.2 complete example (= params fixture). §4.3 `CoverageAcc` and `CoverageTotals` fields and clipping (R1 constructor change). §4.4 emitted TOML with `[policy]` keys (rev. 3's `[candidate]` placement was wrong: `run_config.py` emits policy params as `[policy]`). §4.0 three fixtures plus the schema rules, one owner each (P1 no longer touches `outputs_schema.py`). R6 acceptance = frozen regression target; predictive bands reported only. |
| minor: bootstrap label, fit docstring | **Accepted** | Labelled "nonparametric bootstrap of spell records with parametric refit" (§0, §4.2, `t1fit.py`). Docstring: kill phase uniform and independent of duration; closing tick = first net count increase. P1 adds the tail-cancellation test and rejects failed optimizer fits. |
| minor: half-horizon both directions; per-half Q | **Accepted** | |δ| with sign defined (late − early); per-half Q and spot share (§6.4). |
| minor: one-pair convention | **Accepted** | n = 1 returns a point estimate with NaN bounds (§6.3). Rev. 3's "reduces to the unpaired estimator" is corrected. |

**Rejected findings:** none.

**Interface changes for in-flight WPs:**
- **R1:** `Windowed::new(…, costed)`, and `coverage(pool, sim_end) -> Option<CoverageTotals>` instead of returning a `CoverageAcc` by value. Forced by the `CoverageAcc` finding.
- **P1:** none (§4.2 pins rev. 3's field names; the new tests are additions).

## Appendix D. Round-4 findings (G0 r4, Codex, of c6ce6cf)

| Finding | Accepted? | Resolution |
|---|---|---|
| **C2** graceful retirement at t with no external event cannot wake step 6a; drains applied in an external callback retire after the timers | **Accepted** (verified: `next_external()` scans env, workload, ext heap and buffer only; retirements are absorbed in `dispatch_engine`) | §3.5.4: detection on `Removed { killed: false }`; **same-time wakeup** `Ext::Drained` (new appended class `C_DRAINED = 4`) so `next_external()` returns t; **engine barrier** stepping all same-t engine events before step 6 while a tracked drain is outstanding; then step 6a. Opt-in via `wants_drained` plus tracked drains, so legacy and V0 loops are unchanged. Tests: isolated retirement; retirement generated during an external step; P/D hand-off; kills; legacy trace identity. |
| **Major:** interruption of fallback o during Prespin | **Accepted** | §3.5.3 R8: Serving → fence the probe, one ordinary obligation for o. Prespin → fence the probe, dispose of `owner[r]`, r adopted as o's recovery (`Satisfied { by: r }`), exactly one obligation and no other launch. Draining → fence the timeout, no obligation. Each with its terminal note. |
| **Major:** promoted resident standby during promotion latency | **Accepted** (verified: `Action::Promote` clears `standby` while the state stays `Standby`) | The deficit counts lifecycle `Standby` with `standby = false` (§3.5.3). Spot share keeps requiring `Serving`. |
| **Major:** `Ctx::note` wire contract; recovery phase; `policy_notes` type; immediate termination of a starting fallback | **Accepted** | Notes are buffered as `Action::Note` at the call position, rows written when applied, and policies note after the actions they describe (rows follow action rows). Typed ids valid for same-callback launches. `RecoveryPhase { Notice, Kill, Retry }`. `policy_notes` is a boolean only; `ProbeDeferred` is replaced by `fleet_mix` counters. `CommittedOdTerminated` is a terminal transition, and the validator's terminal set is updated (§3.5.3, §5). |
| **Major:** decision table (selector vs arm outcomes; F-Q with `None`; masking) | **Accepted** | §6.3: separate selector outcomes (`incomplete` / `none` / `chosen`) and arm classes with precedence. F-Q(a) compares concrete candidates' arms. F-Q(b) fires on a selector change only when confirmed by the held-out class of the other variant's choice, so `c_A` feasible in both can no longer be masked. |
| **Major:** missing runs vs the planned grid | **Accepted** (verified: `incomplete_candidates` infers expected reps from observed rows) | P3 keys completeness on the planner's `runs.jsonl` (§6.3). |
| **Major:** Q = 0.95 exactly; zero units | **Accepted** | Lower bound ≥ 0.95 is feasible; upper < 0.95 is infeasible (strict); ΣM = 0 is `zero_units`; ΣN = 0 is `heldout_infeasible`; precedence table (§6.3). |
| **Major:** extension coverage of P2 and F-B | **Accepted** | 192 gate-core runs (all P2 arms are among the 12) plus 8 paired all-on-demand failure-free runs on reps 9–12. F-B at h = 3/30 stays at n = 6, stated (§6.2, §6.3). |
| **Major:** fixtures (complete emitted config with a real hash; outputs fixture vs `validate_run_dir`) | **Accepted** | §4.0: the run-config fixture is the planner's complete emitted file for a committed minimal spec, with the **real** SHA-256 of the params fixture and one normalization rule (repo root ↔ `<REPO>`). Outputs: a **full run directory** (with `outputs.json` and all listed tables) validated by `validate_run_dir`; until the binary exists, the hand-written 3-file fixture is checked only by the narrower `validate_availability_blocks()`. |
| minor: legacy timer insertion order | **Accepted** | Same callbacks, subjects and call order preserve `ext_seq` as well as tag values (§3.5.3). |
| minor: `until.is_finite() && until > now` guard | **Accepted** | Kept verbatim (§3.5.3). |
| minor: probes gated on rebalance; purpose for legacy standbys | **Accepted** | `fb` and probes only with `rebalance = "spothedge"`. `purpose` serialized only with `fleet_mix = true` (§3.5.3, §5). |
| minor: test-16 reference | **Accepted** | §3.5.2 now cites R4 test 16. |
| minor: `shock_id` in the digest; comparison scope | **Accepted** | Digest line includes `shock_id`; version `pool_event_stream.v1` is frozen with it. Comparisons only among arms sharing the eviction process and cutoff; the failure-free comparator is excluded (§3.8, §5). |
| minor: sub-window boundary test; AWS residual wording | **Accepted** | `summary.daily` unchanged. R3 boundary test: a lifetime spanning two windows with a refund or top-up and transfer charges, against a hand-computed expectation. The residual is reported as computed, with no attribution to specific adjustments (§5). |
| minor: schema path | **Accepted** | `tools/common/outputs_schema.py` throughout. |

**Rejected findings:** none.

**Interface changes for in-flight or cleared WPs:**
- **R1:** none.
- **P1:** none.
- **P2:** none to its emission code. It now owns the complete run-config fixture, produced from `tools/tests/fixtures/avail_spec_v4.toml` with `policy_notes` as a boolean. That is the type P2 already emits under rev. 4 §4.4.
- **R3, R4, P3** (cleared in parts): the drain wakeup and barrier, note buffering, R8, the decision-table classes and planned-grid completeness are additions inside their scopes.

## Appendix E. Round-5 findings (G0 r5, Codex, of 78e3f01)

| Finding | Accepted? | Resolution |
|---|---|---|
| **CRITICAL** a positive probe can round to now and stall the clock | **Accepted** (verified: `set_timer` accepts t == now) | §3.5.3 "Strictly advancing timers": config requires finite ≥ 1 s (probe, timeout, environment probe) and finite ≥ 0 cooldown; a runtime `arm()` helper requires `t.is_finite() && t > now` or errors; tests at now = 3,600 s (R4 test 26). |
| **MAJOR 1** fallback interruption loses to same-time readiness; user-terminate of a starting o | **Accepted** (verified: step 2 applies kills and marks notices before step 4; `on_kill` / `on_notice` at step 5) | R4 resolves from the views in order: r interrupted → R3; o interrupted and visible → adoption inside `on_ready(r)`, with no drain or terminate of o, so the provider kill governs the bill and refund; else commit. o's obligation is always created `Satisfied { by: r }`, so the step-5 callbacks are idempotent. Tests 23–24 (notice and kill, serving and starting o). Also fixed a related gap: R3 now records `abandoned` replacements so their later callbacks create no obligation (test 25). |
| **MAJOR 2** F-Q fires without a held-out change; incomplete selector precedence; F-B selection-only | **Accepted** | F-Q fires only when a chosen candidate's arm is `feasible` in its home variant and `heldout_infeasible` in the other. F-Q(b) dropped; selector `none` is reported only. Incomplete selectors do not override confirmed comparisons. F-B's `infeasible` for a `none` selector requires every eligible candidate of the class to be held-out infeasible; Stage 1 accepts no selection-only evidence. |
| **MAJOR 3** completeness source; failed vs infeasible vs unsupported | **Accepted** (verified: `plan.jsonl` plus latest `index.jsonl` entry per `planner_key`; `infeasible(unstable)` for failure-free runs; plan `unsupported`) | §6.3 run-state table: `unsupported` removed statically; `completed_infeasible` makes the candidate ineligible, never missing; absent or `error` = missing. Selectors are incomplete only via eligible candidates. Base and extension plans are joined. |
| **MAJOR 4** realized spot share counts noticed instances | **Accepted** (verified: the notice path calls `engine.drain_worker` directly and leaves `Serving`) | The share predicate excludes instances with a notice deadline (the view already records it). `draining_since` stays for policy drains only. |
| minor: step 6a extraction | **Accepted** | Range-extract same-t `C_DRAINED` keys before callbacks; batch = dispatch boundary; stale wakes consumed; test with a timer plus two completions and a stale wake. |
| minor: notes stream; `launch_scheduled`; Parquet pre-pass | **Accepted** | Ordering contract and test name `instance_events.jsonl`, including `launch_scheduled`. Notes are not written to the Parquet `policy_action` table. |
| minor: R8 adoption record | **Accepted** | Both a `Rebalance { AdoptedAsRecovery }` and a `Recovery { outcome: Adopted { inst } }` note. The recovery note is the record of o's fulfilment, so every victim's fulfilment appears as a recovery outcome (§5 invariant 6). |

**Rejected findings:** none.

**Interface changes:**
- **P2:** validation bounds only (finite, ≥ 1 s for probe and timeout; finite cooldown). Flagged at the top.
- **R1 / P1:** none.

## Appendix F. Round-6 findings (G0 r6, Gemini, of 87eebec)

| Finding | Accepted? | Resolution |
|---|---|---|
| **MAJOR 1** `arm()` has no error channel; `set_timer` accepts t == now and NaN; stale "> 0" in §4.1 and R2 | **Accepted** (verified: callbacks return `()`; `set_timer` checks only `t < now`; `DriverCtx.errors` → "policy error") | New `Ctx::fail(msg)`: the default panics; `DriverCtx` pushes to `errors`, so the run fails. `set_timer` rejects non-finite t, and t == now stays accepted for legacy. All four OPF timer kinds, including `StandbyRetry`, go through `arm()`. §4.1 and §7 R2 now say finite and ≥ 1.0 s. Test 26(ii) covers NaN. |
| **MAJOR 2** R8 `Draining` notice → extra instance at o's kill | **Accepted** | `abandoned` is generalized to `dismissed`; R8 `Draining` at a notice inserts o, so its kill is ignored. Test 20 runs past the kill and checks the fleet stays at N. |
| **MAJOR 3** R3 `terminate(r)` forfeits the refund and suppresses `on_kill(r)` | **Accepted** (verified: the refund applies only to `Initiator::Provider`; the notice of a starting instance cancels startup and schedules the kill) | R3 no longer terminates r; r waits for the provider kill. Test 7 asserts the refund; test 25 runs in the driver. |
| **MAJOR 4** completeness misses `ff_siblings`; `completed_infeasible` collides with the arm table | **Accepted** (verified: `runner.py` expands `meta.ff_siblings`) | Plan lines are deduplicated by `planner_key`, and failure-free lines expand to their siblings, which inherit the state. New arm rule 2 (`completed_infeasible` → `heldout_infeasible`) sits before `zero_units`. Skipped rows are not pooled, so there is no survivor-only evaluation. |
| minor 5: adoption inside `on_kill(o)` leaks `Satisfied`; o and r interrupted at the same t | **Accepted** | `Satisfied` is stored only when o's kill callback is still to come. R8 `Prespin` checks r first: if r is dead or noticed, r is dismissed (R3) and o is handled by the `Serving` row. Tests 27–28. |
| minor 6: invariant 6; F-Q status; F-B comparator | **Accepted** | Invariant 6 includes `adopted`. F-Q status is `fired` / `incomplete` / `not_fired` as proposed. F-B `cheaper` / `costlier` require the (c_OD, ff) comparator to be `feasible`; a `none` class with no eligible candidate is `unresolved`. |

**Rejected findings:** none.

**Interface changes:**
- **R1 / P1:** none.
- **P2:** none beyond rev. 6's flagged bounds.
- **R3:** adds `Ctx::fail` and the non-finite `set_timer` check. Flagged at the top.

## Appendix G. Reproduction

From the repo root, with `.venvs/tools/bin/python -I`:

```
docs/design/availability_fit/t1fit.py data/raw/skypilot-repo docs/design/availability_fit/results/t1fit.json
docs/design/availability_fit/predcheck.py data docs/design/availability_fit/results/t1fit.json 300
docs/design/availability_fit/coverage.py data/env/fit_pooled.json docs/design/availability_fit/results/t1fit.json 2000
docs/design/availability_fit/trigger_math.py data/env/fit_pooled.json
```
