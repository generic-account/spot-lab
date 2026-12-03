# Design: spot launch unavailability after eviction events

Status: **draft v1 for adversarial review.** Spec only; no simulation code changes. It supersedes the "Options" part of issue 1 in the F1/F2 v3 model-issues investigation (scratchpad `model-issues.md`, 2026-12-03).

- **Inputs:**
  - arch.md §5.2 and §12.2–12.3;
  - docs/schemas.md §0.5, §2, §5, §6.5 and §6.7;
  - `data/env/README.md` (the SkyPilot collector-protocol section);
  - `spotlab-core/src/env/availability.rs`, `spotlab/src/policy/mod.rs` and `spotlab/src/driver/ctx.rs`;
  - the F1/F2 v3 plan (`spot-lab-f1f2/burst_plans/f1f2-v3/plan`) and its partial results.
- **Owner decision (binding):**
  - Default model: after a pool eviction event, the pool refuses spot launches for a window whose duration is fitted to the trace.
  - Sensitivity bracket: always available (today's behaviour), and the fitted windows with doubled durations.

## 0. Summary

| Question | Answer |
|---|---|
| Can the window duration be fitted from our traces? | **Yes, for the population the traces measure; no, for our target pools.** The 4-node SkyPilot preemption traces (p3.2xlarge, Aug 2023, three AZs) give 177 complete loss episodes. The time from the first loss until the fleet is whole again has median **30 min** (bootstrap 95% CI 25–40 min). An independent 1-node trace at 32 s resolution (Apr 2023, n = 200) gives a median of 24 min. Between-AZ spread (10 vs 35–40 min) dominates sampling error, and there is no data for p5/g6e/g7e. §2. |
| Is "about 30 min" right? | **The median is right; the mean is not "about 30 min".** The distribution is heavy-tailed: mean 2.3 h, p90 3.1 h, max 102 h. Lognormal (interval-censored) μ = 7.67, σ = 1.29 [1.09, 1.49]. |
| What triggers a window? | A **reference loss**: a pool event that would have killed at least one node of a 4-node reference fleet (keyed thinning, exogenous). This is the event class the durations were measured on. §3.1. |
| Overlap rule | **No extension.** A trigger inside an open window is recorded but changes nothing. The data reject "union of independent per-kill windows" (it predicts episodes 1.8× too long, KS p = 1e-7); "one window per episode" fits (KS p = 0.59). §2.4, §3.3. |
| Refused launch | Existing policy behaviour, unchanged. Drain and replay wait for the window's end. OPF falls back to on-demand at once and re-launches standby spot at the window's end. No cross-zone or cross-type fallback (none exists in the policies). §3.4. |
| Bracket | `availability = "always"` (lower), fitted with `scale = 1` (default), `scale = 2` (upper). One keyed uniform drives the durations of all scales. §3.7, §4. |
| Outputs | New window details on the existing `pool_event` rows; `reason` and `window_event_id` on the existing `launch_unavailable` rows; an optional `summary.availability` block. No new Parquet columns. §5. |
| Is the change meaningful? | Three explicit flags (q-feasibility, regret ranking, break-even hazard) with thresholds (§6.3), computed on a staged reduced F1/F2 set of about 60 CPU-h (§6.2). |

## 1. Problem

- Today a spot replacement launch always succeeds, then goes through pending, boot, weight load and init, even in the middle of a reclaim storm.
- The F1/F2 v3 spec sets `availability = "windowed"` with neither `unavailable` nor `launch` keys, and `fit_pooled.json` has `params.unavailable.dist = "none"`. So no window ever opens: the setting is inert (issue 1).
- Under the pooled regime fit, about 99% of hazard falls in short turbulent episodes. Replacements launched into a storm are killed again: 86% of kills hit replacements, in proportion to their share of exposure. The victim mapping is unbiased.
- Real EC2 rejects spot launches with insufficient-capacity errors in exactly these windows. Our own trace collector shows the same: it relaunched lost nodes and typically could not get them back for tens of minutes (§2).
- **Direction of the bias today:**
  - churn is overstated (more kills, more refunds);
  - capacity holes are understated (each hole lasts one startup, not one window);
  - the value of on-demand fallback and standby is probably understated.

  This is a hypothesis; §6 tests it.

## 2. What the traces support

### 2.1 Data inventory

The repo has `data/raw/skypilot-repo`, a clone of the NSDI'24 "Can't Be Late" spot-traces. All files are AWS.

| Set | Type | Period / tick | Pools (n) | Used so far | Use here |
|---|---|---|---|---|---|
| `preemption/4-node/aws-08-03-2023` | p3.2xlarge (V100) | 12.7–17.8 d, 300 s | us-east-1f, us-east-2a, us-west-2c | Hazard fit (`fit_*.json`) | **Primary:** loss episodes |
| `preemption/1-node/aws-04-22-2023` | p3.2xlarge | 7.4 d, 32 s | us-east-1c/1f, us-west-2b/2c | No | Corroboration, finer resolution |
| `preemption/1-node/aws-04-19-2023` | r5.16xlarge (CPU) | 6.3 d, 34 s | us-east-1b/c/d | No | Instance-type contrast only |
| `availability/1-node/aws-02-15-2023` | p3.2xlarge launch probes | 45 d, 195 s | 9 AZs | No | Unconditional unavailability spells |
| `availability/1-node/aws-10-26-2022` | p3/p2 probes | 27 d, 600 s | us-west-2a/2b | No | Same |
| `availability/16-node/aws-08-27-2023` | p3.2xlarge, 16 nodes | 11–16 d, 300 s | us-east-2b, us-west-2a/2c | No | Same |
| `data/env/spotserve_g4dn_cap.jsonl` | g4dn capacity series | 12 h, 60 s | 1 | `cap_to` replay | Not a duration source |

**Limits of the data:**
- No dataset records preemptions and launch probes in the same pool at the same time. The *coupling* "an eviction causes a launch outage" therefore cannot be tested directly. Only durations *conditioned* on a loss can be measured, from the preemption traces.
- The collector relaunched lost nodes (`data/env/README.md`, protocol section), but its retry cadence and launch latency are undocumented.

### 2.2 Method

The scripts are in the scratchpad (`avail/fitwin.py`, `overlap.py`, `e1fit.py`). WP A1 ports them into the repo (§7).

- **E1 (episode).** In a 4-node trace, an episode is a maximal run of ticks below 4 that starts right after a full tick and ends at the first tick back at 4.
  - The initial ramp-up is excluded.
  - Episodes still open at the trace end are censored: 2 of 179.
- **E2 (per drop).** For every tick with a net drop: the time to the next tick with an increase.
- **1-node runs.** A run of 0s between two 1s: the time from loss to re-acquisition.
- **Resolution.** Durations are multiples of the tick.
  - Interval-censored lognormal fits treat a sample k·Δ as the interval [(k−1)Δ, (k+1)Δ). A kill happens anywhere in its bin, and so does the recovery.
  - Medians come with a 4,000-draw bootstrap.

### 2.3 Results

**Episode durations E1 (4-node preemption trace).**

| Source | n | Median (bootstrap 95%) | Mean | p90 | Max | Lognormal μ, σ |
|---|---|---|---|---|---|---|
| us-east-1f | 52 | 35 min (30–68) | 3.8 h | 5.8 h | 72.8 h | 8.11, 1.43 |
| us-east-2a | 35 | **10 min** (10–15) | 3.5 h | 1.3 h | 101.7 h | 7.00, 1.51 |
| us-west-2c | 90 | 40 min (28–50) | 1.0 h | 2.2 h | 10.0 h | 7.67, 0.98 |
| **Pooled** | **177** | **30 min (25–40)** | 2.3 h | 3.1 h | 101.7 h | **7.67 [7.48, 7.87], 1.29 [1.09, 1.49]** |

**Per-AZ structure.**
- **Heterogeneity across AZs.** Kruskal–Wallis p = 6e-5.
- **Leave-one-AZ-out.** us-east-2a differs from the other two (p = 3e-5), us-east-1f marginally (p = 0.009), and us-west-2c does not (p = 0.32).
- **Fit quality.** The pooled lognormal matches the empirical quantiles from p25 to p90 within 25%. It under-states the extreme tail (p97: 6.7 h fitted vs 9.4 h empirical). A KS test against the jittered samples gives p = 0.13.
- **Tails.** P(E1 > 6 h) = 4.5%; P(E1 > 13 h, the F1/F2 horizon) = 2.3%.

**Per-drop delay E2.**
- Pooled: n = 372, median 30 min (25–35); per AZ 30 / 20 / 35 min (Kruskal–Wallis p = 0.11).
- After a multi-node drop the delay is longer than after a single-node drop (median 35 vs 30 min, MWU p = 0.02; by AZ p = 0.07 / 0.01 / 0.95).
- Drops into an already-depleted fleet take longer than drops from full (35 vs 25 min, p = 0.02).

**Corroboration.**
- **1-node V100 preemption trace** (different period, 32 s ticks): n = 200, median **24 min** (18–29), lognormal μ = 7.31, σ = 1.47. Per AZ: 18–29 min. P(≤ 5 min) = 7–25%.
- **1-node r5.16xlarge CPU trace:** median 7–9 min. Re-acquisition time depends on instance type. The CPU number is also an upper bound on collector plus launch overhead, which is well below the GPU medians.
- **Unconditional unavailability spells** (launch probes, not conditioned on an eviction):
  - 1-node Feb 2023: 9 AZs, n = 1,886, median 29 min, per AZ 23–42 min;
  - 16-node Aug 2023: medians 25–45 min.

  The post-eviction durations look like ordinary capacity-outage spells.
- **Time below target** in the 4-node traces: 69% / 29% / 21% (us-east-1f / us-east-2a / us-west-2c), and at 0 nodes 62% / 25% / 16%.
- **Literature** (qualitative only; numbers not re-verified here):
  - SkyServe (arXiv 2411.01438) reports finding-capacity delays longer than the 2-min notice;
  - SkyNomad (arXiv 2601.06520) treats allocation failures as correlated with preemptions.

### 2.4 Overlap check (decides §3.3)

For each observed episode, take its drop times, draw a per-drop delay for each from pooled E2 (20 draws per episode), and predict the episode length under three rules.

| Rule | Predicted p25 / p50 / p75 / p90 | KS vs observed E1 (15 min / 30 min / 70 min / 3.1 h) |
|---|---|---|
| Union (extend to the latest end; today's `Windowed`) | 25 min / 55 min / 2.1 h / 5.5 h | p = 1e-7 |
| Restart at each new drop | 20 min / 45 min / 1.5 h / 4.2 h | p = 0.002 |
| **First drop only (no extension)** | 10 min / 30 min / 60 min / 2.4 h | **p = 0.59** |

Later kills inside an outage do not add fresh independent outages. The episode behaves like **one pool-level outage**.

### 2.5 Verdict on fit feasibility

**What is fitted credibly:**
- The distribution of the time from a reference-fleet loss to full recovery, for p3.2xlarge spot in three AWS AZs in 2023.
- Sampling uncertainty on the pooled median is about ±25%; σ is ±0.2.
- An independent trace from a different period agrees within 20%.

**What is not identified:**
1. **The split between capacity unavailability and relaunch latency.** The collector's latency and retry cadence are unknown.
   - Bounds: 5–9 min (CPU re-acquisition median, an upper bound), and one tick or less in the 4-node trace (3% of episodes last exactly one tick).
   - The tick offset (+0 to 300 s, kill to observing tick) and the collector's provisioning time (−2 to 5 min) work in opposite directions. Each is ≤ 10% of the median.
   - **No correction is applied.** That is a choice, recorded as `measured_from = "kill"`.
2. **Transfer to the simulated pools** (p5, p5en, g6e, g7e in 2026). There is no data. The CPU-vs-GPU contrast (×3) and the AZ spread (×4) show that this transfer uncertainty is larger than the sampling uncertainty. **This is the dominant uncertainty, and the bracket is what expresses it.**
3. **Causal coupling.** It is assumed, not measured; see the data limits in §2.1.
4. **Dependence on storm intensity.** The evidence is weak (multi-node drops: +5 min median, p = 0.02 pooled, inconsistent across AZs). It is not modelled; `duration_by_drop_size` is deferred.

**Answer to the owner.**
- The fit is good enough to be the **default anchor**: pooled empirical E1, n = 177, median 30 min.
- It is **not** an estimate for our target pools, and results must say so: "post-eviction windows fitted to p3.2xlarge 2023 SkyPilot traces; transfer to modern GPU pools assumed".
- A literature-anchored fallback is not needed as the primary source. The literature is consistent but less specific than our own trace.
- The bracket is ×0 (always) / ×1 / ×2.
- ×2 does **not** cover short-window AZs like us-east-2a (×0.33). The `always` end covers the optimistic direction. An optional ×0.5 variant is listed in §8.

## 3. Semantics

The design extends `Windowed` (`spotlab-core/src/env/availability.rs`) instead of adding a model. The new behaviour is reached only through the new `unavailable.params` form (§4). The existing forms keep their semantics byte-for-byte: every event triggers, windows union, scale 1.

### 3.1 Trigger: a reference loss (exogenous, per pool and event)

Event e in pool p at t_s with severity s opens a window only if the pool has no open window at t_s (§3.3) and

```
v_e = keyed_uniform(rep_seed, ["unavail_trigger", pool, U(event_id)])  <  p_trig(s)
p_trig(fraction f) = 1 − (1 − f)^n_ref        (n_ref = 4 from the params file)
p_trig(count c)    = 1 if c ≥ 1 else 0
p_trig(cap_to)     = 0                         (capacity series already gate launches via respect_cap)
events with explicit unavailable_s (trace files)   → p_trig = 1, d = unavailable_s
```

**Why this rule:**
- **It matches the measurement.** Durations were measured on episodes that start when a *full 4-node fleet* loses at least one node. With no extension (§3.3), the simulated trigger process is "a full reference fleet sees a loss". That is exactly the conditioning of the samples.
- **It depends only on identified quantities.** The regime fit identifies only λ_r·(1 − E[(1−f)^k]) for k ≤ 4 (`data/env/README.md`, severity caveat); its event rate and severity are not separately identified (severity sits on its m = 0.01 floor). The expected trigger rate λ_r·E[p_trig] is exactly that identified product at k = 4.
  - `every_event` (today's per-event windows) would tie the window frequency to the unidentified event rate.
- **It is exogenous.** It depends on neither our fleet nor the candidate. Windows are identical across candidates in a rep, so CRN holds.
  - The rejected alternative, "trigger only when one of *our* instances is hit", would give thin fleets fewer windows. Capacity does not depend on who rented it.

**Consequences:**
- An event can kill one of our instances without opening a window. That is the reference-fleet interpretation of "a pool eviction event", stated plainly in results.
- `trigger = "every_event"` stays available (and is the legacy default) for trace replays and sensitivity.
- **Trace replays (SkyPilot `R1`/`R2` files).** Every trace event is an observed loss of the 4-node collector, so `trigger = "auto"` resolves to `every_event` for `process.name = "trace"` and to `reference_loss` otherwise. The 300-s-binned `indep` files then put several events into one episode; no-extension makes that harmless.
- **Windows open in every universe pool that gets events, whether occupied or not.** This is required for fallback pools and for CRN. On-demand pools never get reclaim events and therefore never get windows.

### 3.2 Duration

```
u_e = keyed_uniform(rep_seed, ["unavail", pool, U(event_id)])     # existing family (schemas §0.5)
d_e = scale · Q(u_e)
```

- **Q:**
  - `empirical` (default): the sorted samples at index ⌊u·n⌋, as today;
  - `lognormal`: exp(μ + σ·Φ⁻¹(u)).
- **Parameter set.** Q comes from the params file's set for the pool (`pool_map`, §4.2). The default is `pooled` for every spot pool.
- **`scale`** ≥ 0 is the bracket knob. `scale = 0` opens no windows, but it is *not* used as the lower bracket: `availability = "always"` is used, so the lower end is today's code path.
- **Window interval** (existing conventions, schemas §2.1):
  - durations are measured from the kill: `end = t_s + nominal_lead + d_e`;
  - `start = t_s` (`availability_window_start = "event"`, default; a launch at notice time is refused) or `t_s + lead` (`"kill"`);
  - half-open: `[start, end)`.
- **Tail.** Windows longer than the horizon are kept (a pool can be lost for the rest of the run, as in us-east-1f). No truncation.

### 3.3 Overlap and extension: no extension (episode rule)

- A trigger at t_s while the pool's window is open (`start ≤ t_s < end`) is **suppressed**: no new window, and the end does not move. It is still counted and recorded (§5).
- After `end`, the next trigger opens a fresh window.
- Higher hazard produces *more episodes* (re-triggering), not *longer* ones. That matches the trace: the episode length did not depend on the number of drops inside it (§2.4).
- `overlap = "union"` (today's rule) stays available as the legacy default and as an optional sensitivity (§8).
- An explicit `unavailable_s` event inside an open window follows the same rule.

### 3.4 What a refused launch does

Policy code is unchanged (`spotlab/src/policy/mod.rs`). `can_launch` returns `Unavailable { until = window end }`. A window's end is known when it opens and, under no-extension, never moves.

| Policy | Refused spot replacement | Refused standby replenishment |
|---|---|---|
| `drain`, `replay` (`Replacer`; at kill or notice) | Retry the same spot pool at `until` (`Retries::retry_at`). Every replacement deferred by one window launches at its end, then pending, boot, weight load and init. | – |
| `overprovision_fallback` | Promote a standby if one is available. Otherwise `replace_active` tries on-demand in the same zone **at once** (`on_demand.p_available = 1`), and retries spot only if on-demand is also refused. | Spot only; retry at `until` |
| Migration and hybrid policies | Like drain/replay (they use `Replacer`) | – |

- **No cross-zone or cross-type fallback.**
  - A candidate is single-zone (`ctx.launch` builds the pool from `self.d.p.zone`), with one instance type per role (CORE).
  - Cross-zone deployments place whole replicas per zone (AGENTS.md).
  - A per-replica zone fallback would be a new policy, so it is out of scope (§8).
- **On-demand fallback instances are permanent.** OPF never moves a fallback back to spot (no rebalance exists). Under windows this makes OPF cost grow over a run. That is a real modelling choice (Karpenter-style fallback without consolidation) and must be stated with results (§8).
- **Retry timing.** The retry is exactly at `until`, with no poll quantization. The sampled durations already include the collector's own retry and launch latency (§2.5), so adding a poll would double-count it.
- **Ties.** A trigger at exactly `t = end` opens a new window. Whether the retry timer at `end` runs before or after that pool event follows the driver's existing deterministic same-time order. WP C2 pins it with a test.

### 3.5 Notice, pending, startup

- **Notice.** The window opens at the reclaim epoch t_s (`window_start = "event"`). A `replace_at = "notice"` replacement in the same pool is therefore refused when its own event triggered.
  - This removes part of the notice-replacement advantage, which is realistic: the capacity is being taken back.
  - `"kill"` stays available.
- **Lead.** The window end uses the nominal lead, as today. Per-victim lead draws (`p_zero`) do not move windows, which keeps them exogenous.
- **Pending, boot, weight load, init.** Unchanged, and applied after the launch succeeds. "Replacement startup is never instant" still holds, so the time to ready after an outage is `d + pending + boot + load + init`.
  - The F1/F2 lifecycle values are 15 + 120 + ~28 + 60 s; window medians are about 1,800 s.

### 3.6 Interaction with the pluggable eviction process

| Process | Trigger behaviour |
|---|---|
| `regime_compound_k2` (generated; `fraction` severities) | `reference_loss`: events fire throughout storms, so a window usually opens early in a turbulent episode. |
| `trace` (SkyPilot replay, `count`/`fraction`, `R1`/`R2`) | `auto` → `every_event`. Explicit `unavailable_s` (the `*_unavail-below-target` files) wins over Q but is still multiplied by `scale`, so the bracket applies to replays too. |
| `trace` with `cap_to` (SpotServe) | No trigger. Capacity is already gated by `respect_cap`. |
| `event_conditioned` (injected k-victim count shock) | p_trig = 1: the event arm gets a window at t0 in every hit pool. This changes the first-order estimator's semantics. F1/F2 v3 has 0 event-conditioned runs. WP E2 labels such runs, and `spotlab-refstats`' `replace_delay_s` must then include the window (§8). |
| `scripted` (tests) | As configured. |

- The eviction process is untouched: event times, severities and victims are independent of windows.
- Fewer instances exist during windows, so realized losses fall. Realized losses fall short of `expected_losses` (a planning number, issue 3) by more than before. `long_horizon.min_losses` checks may flag more runs; that is expected and is reported, not a bug.

### 3.7 Correlated shocks, CRN, determinism

- **Keys.**
  - `["unavail_trigger", pool, U(event_id)]` is a **new** keyed family. Register it in schemas §0.5 with a test vector.
  - `["unavail", pool, U(event_id)]` is reused unchanged.
  - Both are keyed by `rep_seed`, never by candidate. Every candidate of a rep and cell therefore sees identical windows in every universe pool.
- **Across variants (×1 vs ×2 vs always).** The same events, the same triggers v_e and the same quantile draws u_e. Each window's duration scales exactly (`d₂ = 2·d₁`).
  - Under no-extension, ×2 windows may *swallow* a later trigger that opens its own window under ×1. Coverage is therefore not guaranteed monotone in `scale` (it nearly always is).
  - The comparison stays paired (same rep, same events), and that is what §6 relies on.
- **Across hazard cells.** The regime path is shared across h, but event sets differ, so windows differ. That matches today's events-across-h CRN.
- **Correlated shocks across pools (`rho > 0`, `shock_id`).** Each pool's event of the shock draws its own trigger and duration.
  - Cross-pool outage correlation then comes from the shock's co-located events, not from shared draws.
  - Option `shock_coupled = true` keys the trigger on `U(shock_id)` instead, so all pools of a shock trigger together. Durations stay per pool.
  - Default `false`; F1/F2 uses `rho = 0`, so this is moot there (§8).
- **Determinism.** Windows depend only on (rep_seed, pool, event stream, params). They are computed in `on_event`, so no look-ahead is needed. Byte-identical reruns are unaffected.
- "Correlated shocks are what hurt" stays a hypothesis. This change alters how much *any* clustered loss hurts, and results must say which availability variant a claim holds under.

### 3.8 What this model is not

- **Not** a model of launch success as a function of the requested count. Every launch in a window is refused and every launch outside one succeeds. Partial capacity is `cap_to`'s job.
- **Not** regime-coupled. Windows do not read the regime state. That is option D of issue 1, deferred; it is close to this model because triggers concentrate in turbulent periods anyway.
- **Not** fitted to the target instance types (§2.5).

## 4. Configuration

### 4.1 run.v2 `[environment]` (extends §5 and `spotlab/src/driver/config.rs` docs)

```toml
availability = "windowed"
unavailable = { params = "data/env/availability/skypilot_p3_2023_v1.json", scale = 1.0 }
# optional overrides of the params file (each recorded in the manifest):
#   trigger = "auto" | "reference_loss" | "every_event";  n_ref = 4
#   overlap = "no_extend" | "union";  duration = "empirical" | "lognormal"
#   parameter_set = "pooled" | "<by_source key>"   (overrides pool_map for every pool)
#   shock_coupled = false
availability_window_start = "event"    # unchanged
launch = { ... }                       # unchanged (per-market draws, respect_cap)
```

- **Exclusivity.** `params` is exclusive with `from_fit` and `samples_s`; combining them is an error.
- **Legacy forms.** `{ from_fit = true }` and `{ samples_s = [...] }` keep `every_event` + `union` + `scale = 1`. Their overrides are accepted, so the old forms can be used in sensitivity runs.
- **Validation.** `scale ≥ 0` and finite; `n_ref ≥ 1` (integer); the params file's `schema` must be `env.availability.v1`.
- **`availability = "always"`** still rejects every one of these keys.

### 4.2 Input file `env.availability.v1` (JSON; provider-agnostic)

Written by `tools/env/fit_availability.py` (WP A1) to `data/env/availability/`; `data/` is gitignored and is rebuilt by `tools/env/build_env_data.sh`. Nothing in the schema is AWS-specific: AWS/SkyPilot is just the content.

```json
{ "schema": "env.availability.v1",
  "source": "skypilot spot-traces preemption/4-node aws-08-03-2023 (p3.2xlarge)",
  "unit": "episode",                                  // what one sample measures (episode | per_drop)
  "measured_from": "kill",
  "defaults": { "trigger": "reference_loss", "n_ref": 4, "overlap": "no_extend", "duration": "empirical" },
  "sets": {
    "pooled":                { "samples_s": [300, 300, 300, ...], "lognormal": { "mu": 7.671, "sigma": 1.288 }, "n": 177 },
    "skypilot:us-east-1f":   { "samples_s": [...], "lognormal": { "mu": 8.11, "sigma": 1.43 }, "n": 52 },
    "skypilot:us-east-2a":   { ... }, "skypilot:us-west-2c": { ... } },
  "pool_map": [ { "match": "*|*|spot", "set": "pooled" } ],   // first match wins; glob on PoolKey
  "diagnostics": { "censored": 2, "bootstrap_median_ci_s": [1500, 2400], "kw_p_across_sources": 6e-5,
                   "overlap_check": { "union_ks_p": 1e-7, "first_ks_p": 0.59 },
                   "corroboration": { "skypilot_1node_2023-04_v100": { "n": 200, "median_s": 1424 } },
                   "time_below_target": { "skypilot:us-east-1f": 0.69, "...": 0 } },
  "caveats": ["net counts: losses are lower bounds", "collector relaunch latency included, unseparated",
              "transfer to other instance types assumed"] }
```

- **Rules.**
  - Samples are finite and ≥ 0; every set is non-empty.
  - `pool_map` must match every spot pool in the universe, or the run fails at build time.
  - Unmatched on-demand pools are fine, since they get no events.
- **`params_sha256`** of the file goes into the manifest and therefore into `env_id`.

### 4.3 Manifest

`components.availability` = `{ name: "windowed", window_start, spec: {...} }` as today, plus, **only when `params` is set**:

```
params: { file, sha256, schema }, scale, trigger (resolved), n_ref, overlap, duration, shock_coupled,
sets_by_pool: { "<pool>": "<set>" }
```

The new `WindowedSpec` fields are serialized with `skip_serializing_if` at their legacy defaults. Manifests and goldens of every existing config stay byte-identical (§7.1).

### 4.4 experiment.v3: default plus bracket as spec variants

```toml
[environment]
availability = "windowed"
unavailable = { params = "data/env/availability/skypilot_p3_2023_v1.json", scale = 1.0 }

[robustness]
headline_cells = [{ h_per_instance_day = 10 }]
alternatives = { availability = ["always"], unavailable_scale = [2.0] }
```

- **New alternative component `unavailable_scale`** (`tools/planner/plan/cells.py::robustness_cells`):
  - it copies the baseline cell and sets `environment.unavailable.scale = v`;
  - it is an error if the baseline has no `unavailable.params`;
  - its label is `unavailable_scale=2.0`.
- **`availability = "always"`** already strips `unavailable`, `launch` and `availability_window_start` (cells.py).
- **Failure-free runs are availability-invariant** (no process, so no events and no windows), and alternatives already reuse the baseline's failure-free runs.
- **Bracket as a main axis (alternative form).** `unavailable = { params = "...", scale = [1.0, 2.0] }` makes `scale` a main environment axis (an `env_id` per value). Use it when every cell needs the bracket (§6.2 stage 2).
- **Planner guard.**
  - `[search]._drop_opf_without_standby = true` assumes spot is always available (`reduction.py:41-45`).
  - With `unavailable.params` and `scale > 0`, OPF without standby ≠ drain at kill, because OPF then falls back to on-demand.
  - The planner **must refuse** that combination with a clear error, rather than silently dropping a distinct candidate.
- **Ledger.** `analysis/ledger.py` adds `availability_scale`, `availability_params` (file stem) and `availability_trigger`, so variants are distinguishable outside `meta_robustness_alt`.

## 5. Outputs (within outputs.v1, §6.7)

Everything below is additive. No new Parquet table or column; `outputs.json` is unchanged.

| Where | Addition | When present | Contract impact |
|---|---|---|---|
| `instance_events.jsonl`, `pool_event` rows | `details.window`: `{ "opened": true, "start_s", "end_s", "d_s", "u", "set" }`, or `{ "opened": false, "reason": "not_triggered" \| "inside_window", "open_until_s" }` | Only when `unavailable.params` is set | `details` is not schema-validated. The used-pools filter already keeps `pool_event` rows of occupied pools and of pools with a `launch_unavailable` row, which covers every window that touched the run. schemas §6.5 documents the key. |
| `instance_events.jsonl`, `launch_unavailable` rows | `details.reason`: `"window"` \| `"cap"` \| `"launch_draw"`; `details.window_event_id` (the event that opened the refusing window; null otherwise). The existing `event_id` stays the *victim's* cause. | Always (new binary) | Additive details keys. **This changes goldens with refusals:** only fixture scenario O (outputs fixture; no golden fixture refuses launches today). WP C checks both. |
| `summary.json` | `availability`: `{ "per_pool": { "<pool>": { "triggers", "windows", "suppressed", "unavailable_s_window", "unavailable_s_run", "refusals" } }, "refused_launches": { "n", "resolved_spot", "resolved_on_demand", "unresolved_at_end", "wait_s_sum", "wait_s_max" } }`. `unavailable_s_window` is the coverage inside [t_warm, t_end); `_run` is over [0, sim_end]. Wait = first refusal → the eventual successful launch of that request. | Only when `unavailable.params` is set | New optional key: added to `SUMMARY_V1_KEYS` as optional, like `router`, with its rules in `validate_run_dir()` (§6.7.4). Golden `ALLOWED` is unchanged because the key is absent there. |
| `actions.parquet` | None. A refused OPF launch followed by its on-demand launch already appears as `policy_action` rows (`launch`). | – | – |
| `ts_role` / `ts_fleet` | None. Capacity holes are visible in the existing replica gauges. Refusal timing comes from `instance_events`. | – | A `launch_waiting` gauge was considered and deferred (§8). |

**Invariants** (added to `validate_run_dir()` where `summary.availability` exists):
- Σ `refusals` = the number of `launch_unavailable` rows with `reason = "window"`.
- Windows are disjoint and sorted per pool.
- `windows` + `suppressed` + not-triggered = `per_pool.pool_events` (unfiltered count).

## 6. Experiment plan

### 6.1 Variants

| Id | Config | Role |
|---|---|---|
| V0 | `availability = "always"` | Lower bracket = today's behaviour |
| V1 | `windowed` + `params` (pooled, empirical), `scale = 1` | **Default** |
| V2 | V1 with `scale = 2` | Upper bracket |

All three use the same rep seeds, so every comparison is **paired** per rep.

### 6.2 Stages (cheap first; each stage gates the next)

- **Cost basis.** Long-horizon runs in F1/F2 v3 average 171 s each (1,096 partial runs, burst workers), about **0.05 CPU-h per run**. The estimate scales by run count; windows may make runs slightly faster, since fewer instances run.
- **Candidate set.** It is static and pre-declared (AGENTS.md: never chosen from eviction-run outcomes):
  - F1/F2 v3's shapes and headroom {+0, +1, +2};
  - **full-spot fleets only** (`spot_fraction = 1.0`, plus `0.0` for the failure-free all-on-demand line);
  - policies `drain@notice`, OPF with standby 1, and **OPF with standby 0**. The last one is newly distinct, and it is the on-demand-fallback family availability matters most for (§4.4 guard).
- **Size.** That is 35 × 3 = 105 candidates at h = 10 and 30 × 3 = 90 at h = 3 and 30 (counted from the v3 plan: 35 full-spot candidates per policy at h = 10, 30 at h = 3 and 30; the OPF-standby-0 count is assumed equal to OPF standby 1, since both enumerate the same shapes and headroom).
- **Reps.** 2 selection + 2 held-out per cell (as v3).

| Stage | Cells | Variants | Runs | CPU-h | Purpose / gate |
|---|---|---|---|---|---|
| 0 smoke + env check | h = 10; 1 candidate per policy; 1 rep | V0–V2 | 9 sims + env-only check | < 1 | Windows, refusals, OPF fallback and summary block visible. The env-only check (WP V1) passes. |
| 1 gate | h = 10 (headline) | V1, V2 new; V0 new for comparability | 105 × 4 × 3 = 1,260 (+ about 70 failure-free) | **≈ 63** (≈ 42 if V0 reuses v3 runs, §7.1) | Flags F-Q and F-R (§6.3) |
| 2 break-even | h = 3, 30 | V0, V1 (V2 only if V1 flags) | 2 × 90 × 4 × 2 = 1,440 | ≈ 72 (+36 with V2) | Flag F-B (needs all 3 cells) |
| 3 (optional) | Add mixed fleets (`spot_fraction = 0.5`; N_min on-demand + spot headroom) and `replay@notice` at h = 10 | V0, V1 | about 2,000 | ≈ 100 | Only if stage 1 flags and the owner wants the full headline policy axis |

**If V1 is flagged meaningful,** the F1/F2 failure results must be re-run with V1 as the default (a v4 of the sweep, about 170 CPU-h like v3), with V0 and V2 as robustness alternatives. Until then, F1/F2 *failure* results carry the label "spot always available (optimistic recovery); see availability bracket". Failure-free results are unaffected.

### 6.3 Decision metrics and thresholds ("meaningfully changes outcomes")

Each metric is computed per stage, for V1 vs V0 and for V2 vs V0, on **held-out reps**:
- selection follows the existing c_A / c_F rules (`analysis/estimators.py`: `argmin_J`, `regret`, `f1_envelope`);
- confidence intervals are 90% paired bootstrap over reps, 1,000 resamples; the pairing works because the variants share seeds.

A variant is flagged **MEANINGFUL** if any one flag fires. The report prints every flag with its numbers, not just the verdict.

| Flag | Definition | Threshold |
|---|---|---|
| **F-Q** (q-feasibility) | (a) c_F(V0), c_A or any F1 envelope point changes held-out feasibility (Q ≥ q_min = 0.95) between V0 and Vk; or (b) the share of reduced-set candidates whose held-out feasibility flips. A flip counts only if \|ΔQ\| ≥ 0.005, to avoid knife-edge noise. | (a) any one; (b) ≥ 10% of candidates |
| **F-R** (regret ranking) | (a) c_F(Vk) ≠ c_F(V0), *and* the switching cost [J_Vk(c_F(V0)) − J_Vk(c_F(Vk))] / J_Vk(c_F(Vk)) has a CI that excludes 0, with point estimate ≥ 5%; (b) the existing `robustness_table` reports `decision_agrees = false` or `sign_agrees = false`; (c) relative regret of c_A changes by ≥ 5 percentage points | Any of (a), (b), (c) |
| **F-B** (break-even hazard) | h* = the smallest h at which the best full-spot envelope's held-out J reaches the all-on-demand J. It is log-linear in log h between adjacent cells, censored to "< 3" or "> 30". Compare h*_Vk with h*_V0. | \|log₂(h*_Vk / h*_V0)\| ≥ 0.5 (factor √2), or the censoring class changes |

**Threshold rationale.**
- 5% J matches the sweep's own `long_horizon.ci_halfwidth = 0.05`.
- With only three hazard cells, h* is coarse. A factor of √2 is about half a log-cell step, which is the finest shift three points can resolve.
- With 2 + 2 reps, flags that rest on a CI may fail to fire because of noise. The report states "not detected at n = 4 reps" rather than "no effect".

**Reported alongside, not as flags:**
- ΔJ and ΔQ per F1 envelope family;
- provider losses and refunds per pool;
- `summary.availability` coverage and refusals;
- on-demand fallback instance-hours (OPF);
- the share of kills that hit replacements (the 86% figure), to check that the cascade mechanism changed as expected.

**Verdict wording:**
- "V1 changes F1/F2 outcomes (flags …)";
- "only the ×2 bracket end changes outcomes; default does not";
- "no flag at either bracket end (within n = 4 reps)".

## 7. Work packages

The coordinator delegates each WP to its own worktree. A different model from the implementer reviews it. The **adversarial review of this spec is gate G0** and comes before WP B and WP C start.

| WP | Scope | Depends on | Tests / acceptance | Est. |
|---|---|---|---|---|
| **A1** fit tool (Python) | `tools/env/fit_availability.py`: E1/E2 extraction, interval-censored lognormal, bootstrap, LOAO, overlap check, corroboration sets. Writes `env.availability.v1`. Add to `tools/env/build_env_data.sh`, add a README section, add schemas §2.4. | – | `tools/tests/test_fit_availability.py`: synthetic traces with known episodes (exact E1/E2, censoring, ramp exclusion). On the real data it reproduces §2.3 (n = 177, median 1,800 s, μ ≈ 7.67, σ ≈ 1.29) to rounding. A validator rejects bad files. | 0.5 d |
| **B** core (Rust, `spotlab-core`) | `WindowedSpec` gains `trigger`, `n_ref`, `overlap`, `scale`, `duration` (empirical \| lognormal), per-pool `sets` and `shock_coupled`. It gets a `["unavail_trigger", …]` key, no-extension logic, suppressed counting and a window-log accessor for the driver. Legacy defaults are unchanged and skip-serialized. Lognormal needs Φ⁻¹: use an existing crate function or a tested Acklam/Wichura implementation. | G0 | Unit tests: (1) p_trig for fraction/count/cap_to/explicit; (2) no-extend: a trigger inside the window is suppressed and the end does not move, a trigger at `end` opens a new window; (3) union legacy is unchanged (existing tests pass untouched); (4) scale coupling: same u, d₂ = 2·d₁; (5) keyed-vector test for `unavail_trigger` in schemas §0.5; (6) a property test that windows are a function of (seed, pool, events) only; (7) empirical and lognormal quantiles at known u; (8) the `pool_map` glob, first match wins, with an unmatched spot pool an error. | 1 d |
| **C1** config, build, manifest (Rust, `spotlab`) | Parse `unavailable.params`, overrides and exclusivity. Load and validate the file (sha256). Resolve `trigger = "auto"` from the process. Write manifest fields. | B | Config error tests for every invalid combination. Manifest round-trip. **All 13 goldens pass unchanged** (`golden_reproduces`). | 0.5 d |
| **C2** driver and outputs (Rust + `tools/common/outputs_schema.py`) | `pool_event` `details.window`; `launch_unavailable` `reason` + `window_event_id`; `summary.availability`; schemas §6.5/§6.7 text; `SUMMARY_V1_KEYS` optional key, validator rules and invariants (§5); `make_fixture` scenario with windows. | C1 | Driver tests with a `scripted` process: (1) drain@kill waits until the window end, then incurs startup; (2) OPF without standby launches on-demand at once and retries the standby spot at `until`; (3) `replace_at = notice` is refused under `window_start = event` and not under `kill`; (4) two candidates (different fleets, same rep) give byte-identical `details.window` sequences for every universe pool (CRN); (5) the timer/event tie at `end`; (6) a window longer than the horizon. Plus `test_outputs_schema.py` for the new key and invariants. | 1 d |
| **C3** golden fixture | New golden `avail_windows` (drain@kill and OPF; scripted events; params file under `spotlab/tests/golden/fixtures/`, since `data/` is not committed). Capture with `golden_capture` on the merge commit; record it in `GOLDEN.json`. | C2 | `golden_reproduces` covers 14 fixtures. Scenario O of the outputs fixture is regenerated (launch_unavailable details) and validates. | 0.25 d |
| **D** planner | Robustness alternative `unavailable_scale`; `scale` as a list axis; the `_drop_opf_without_standby` guard; the `always` alternative strips the new keys (already true); ledger columns. | C1 (config shape) | `tools/tests`: cells for each alternative, `env_id` distinct per scale, guard error, failure-free reuse for alternatives. | 0.5 d |
| **E** analysis | `analysis/estimators.py::availability_effect(df, …)` → flags F-Q, F-R and F-B (§6.3) with paired-bootstrap CIs; h* interpolation; a report section "Availability bracket"; supporting columns (coverage, refusals, OD hours) read from `summary.availability`. | D (ledger) | `analysis/tests`: synthetic ledgers that fire each flag exactly once, plus a null case; h* censoring cases. | 0.75 d |
| **E2** labels | Results wording: the "fitted to p3.2xlarge 2023 … transfer assumed" label; V0 labelled "optimistic recovery"; event-conditioned runs with windows labelled. | E | Report snapshot test | 0.1 d |
| **V1** env-only predictive check | Extend `spotlab-refstats` (or add a small bin) to run the environment alone: per-AZ fit (`fit_<az>.json` at its own h) plus windows, with a 4-node reference fleet relaunched when available. Compare time-below-target and episodes per day with the trace (69/29/21%; 52/35/90 episodes). Also report window coverage per pool at h = 3/10/30 under the pooled fit (the expected size of the effect). | B, C1 | Not a hard gate. Report whether the observed values fall in the simulated 5–95% band. A large miss is a design finding, so return to G0. No LLM simulation. | 0.5 d |
| **X** experiment | `experiments/avail_bracket_f1f2.toml` (the §6.2 candidate set, V1 baseline, alternatives V0/V2, `_drop_opf_without_standby = false`). Stages 0–2 on burst, with the planner sizing the budget. | all | Stage gates of §6.2; report flags | runs |

**Ordering.**
1. A1 and B run in parallel after G0.
2. Then C1, then C2 and D in parallel, then C3, E and V1.
3. Then an integration review for semantic merge bugs (different model).
4. Then full test suites on Colab (`burst`).
5. Then Stage 0.

### 7.1 Golden-test and result impact

- **Existing goldens.** All 13 fixtures use inert `windowed` or `always`. New spec fields are skip-serialized at legacy defaults. `details.window` and `summary.availability` appear only with `params`. The goldens therefore reproduce **unchanged**, and C1 must show this.
  - One exception: `launch_unavailable.details` gains `reason` and `window_event_id` in every run.
  - No golden fixture refuses a launch today. If one does, add the two keys to `ALLOWED` as a documented difference (outputs.md §8) rather than re-capturing.
- **New golden:** `avail_windows` (C3).
- **Outputs fixture:** scenario O is regenerated with the new details. `summary.availability` is added through a windows scenario.
- **F1/F2 v3 results stay valid as the V0 bracket end** only if the new binary reproduces them: a run.toml with inert `windowed` gives byte-identical `summary.json`, `instances.jsonl` and filtered `instance_events.jsonl`.
  - Check this by re-running 10 v3 run tomls (stratified over h and policy) on burst.
  - If it holds, Stage 1 may reuse v3 runs for V0 where the candidate exists in v3; OPF standby 0 does not, so its V0 runs are always new.
  - If it does not hold, run V0 fresh. That is the default cost in §6.2, so nothing depends on this.
- **Sweep results under V1 differ by design.** No result is "recaptured": V1/V2 runs are new runs with new `env_id`s.

## 8. Open questions and defaults chosen

The owner can override any of these.

| # | Question | Default chosen | Alternative |
|---|---|---|---|
| Q1 | Trigger interpretation of "a pool eviction event" | `reference_loss`, n_ref = 4 (§3.1) | `every_event`: ties the window rate to an unidentified event rate under the regime fit |
| Q2 | Overlap rule | `no_extend` (data-backed, §2.4) | `union` as an extra robustness alternative (+V3) |
| Q3 | Duration source | Pooled empirical E1 (n = 177) | Lognormal(7.67, 1.29); per-AZ sets (a sensitivity: us-east-2a ×0.33 vs us-west-2c ×1.3) |
| Q4 | Lower-side bracket | `always` only (owner's bracket) | Add `scale = 0.5`, since ×2 does not reach short-window AZs |
| Q5 | Relaunch-latency correction | None (opposite biases ≤ 10% each, §2.5) | Subtract one tick (300 s), as issue 1 option C proposed |
| Q6 | OPF fallback instances stay on-demand for the rest of the run | Yes (no rebalance policy exists) | A new "return to spot when available" policy parameter. That is a new mechanism; it would need a real-engine/orchestrator reference (e.g. Karpenter consolidation) and its own design. |
| Q7 | On-demand fallback for drain/replay (`on_spot_unavailable = "wait" \| "on_demand"`) | Not added: OPF standby 0 is that family | Add it as a policy parameter (Karpenter falls back to on-demand on spot insufficient capacity) |
| Q8 | `shock_coupled` triggers across pools | `false` (moot at rho = 0) | `true` for the cross-pool shock studies |
| Q9 | Stage 1 candidate set excludes mixed fleets and replay@notice | Yes (cost) | Stage 3 |
| Q10 | Event-conditioned / first-order estimator with windows | Labelled, not adapted (F1/F2 v3 has none) | Make `spotlab-refstats` reference fleets window-aware |
| Q11 | `launch_waiting` gauge in `ts_role` | Deferred (derivable from events) | Add a column (`outputs_schema` change) if analysis needs it often |
| Q12 | Duration depending on drop size or regime | Not modelled (weak evidence) | `duration_by_drop_size` sets in the params file |

## Appendix: reproduction

The scratchpad scripts (ephemeral) are run with `.venvs/tools/bin/python -I <script> data/raw/skypilot-repo`:
- `fitwin.py`: E1, E2, 1-node, availability probes;
- `overlap.py`: overlap rules, interval-censored lognormal on E2, drop-size and from-full contrasts, time below target;
- `e1fit.py`: E1 fits, bootstrap, LOAO, pooled samples.

WP A1 replaces them with `tools/env/fit_availability.py`. Its tests pin the numbers of §2.3.
