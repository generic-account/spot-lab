# SpotLab architecture

**SpotLab** is a CPU-only, trace-driven simulator for the economics of serving LLMs on preemptible (spot) instances, including recovery and network contention. It is a fork of [Doubleword Inference Lab](https://github.com/doublewordai/inference-lab) (IL), with calibrated step timing reused from [NVIDIA AISim](https://github.com/ai-dynamo/aisim).

**Structure:**

- §1–§11: the architecture. Interfaces, contracts, estimator correctness and runtime design. No dataset or provider is a design dependency.
- §12: the concrete datasets, default model implementations, provider facts and sweep ranges in use. Changing §12 must never require an architectural change.
- `docs/schemas.md` is authoritative for names, file formats and signatures; this document is authoritative for semantics. `docs/design/*.md` hold the detailed designs that §8 and §10 summarize.

## Legend

| Tag | Meaning |
|---|---|
| **[CORE]** | Needed for the course report (Dec 4–11, 2026) |
| **[T2]** | If time allows before the report |
| **[T3]** | After the course |
| **[DEFER]** | Decision deferred |
| **[UP]** | Exists upstream in IL at the pinned commit |
| **[PATCH n]** | IL patch n (§11.2) |
| **[AIS]** | Reused from AISim / AIConfigurator (AIC) |
| **done** | Implemented and merged |

Pinned upstreams:

| Project | Commit | License |
|---|---|---|
| Inference Lab | `b4782585a9e3c416b391f563d8f789e7d927d928` (fork base) | MIT |
| AISim | `8d4c500a1c618b0259ab494a07ee4ae4a47b758b`, fetched and patched (A1, A4) by `tools/fetch_aisim.sh`; the Python SDK at the same commit compiles timing specs | Apache-2.0 (one bundled DeepSeek config file is MIT) |
| AIConfigurator | `6cd6f9686ab7de6e8fb28171d6e350ee0aa4ed39` (`systems/` tables, secondary op data, §12.5) | Apache-2.0 |

## Glossary

| Term | Meaning |
|---|---|
| Pool | A capacity pool a provider reclaims from: instance type × zone × market |
| Hazard h | Long-run rate of provider-initiated losses per standing instance of ours in a pool (per instance-day). Every environment configuration reports it. |
| Victim mapping | Maps a pool event plus our current fleet to which of our instances are warned and killed |
| Notice | The warning before a provider reclaim (lead time, earlier signals, action at the deadline) |
| Stall | An inter-token gap larger than the pre-registered max-gap bound g |
| L | Pre-registered per-request requirement vector (TTFT_max, TPOT_max, g); TTFT_max may scale with input length |
| T_abandon, T_gap | Pre-registered timeout thresholds (§7.2), T_gap > g |
| T_sess_max | Bound after t_end by which turns of counted sessions must be served (§7.1) |
| Q(L) | Fraction of counted units that are SLO-satisfying (§7.1) |
| Unit | Request (open-loop) or session (closed-loop) |
| CRN | Common random numbers: the same draws are shared across compared configurations |
| t_warm, t_end | Start and end of the costed window (§6.2) |

---

## 0. Changes from the proposal

| Proposal | This project | Why |
|---|---|---|
| Multi-provider, per-layer heterogeneous accelerators | **One provider and one zone per experiment**, provider policies pluggable (§5.3). Hardware may differ **between** prefill and decode, not within a role. | Typical deployments; provider terms become a sensitivity axis |
| Roofline on a model DAG | Calibrated AISim operator timing (measured "silicon" data) | Roofline is not credible for absolute economic claims |
| Custom simulator | Fork of a tested simulator plus a calibrated timing hook | Reuse; IL's kill/replay semantics were source-verified (one fix, patch 1) |
| Beam search plus dominance pruning | Exhaustive enumeration of legal configurations with exact pruning only (§10.2), and a **failure-aware vs. failure-agnostic regret** analysis | The research question is whether failure-awareness changes the decision |
| $/delivered token under constraints | $/SLO-satisfying unit under a completion constraint, plus Pareto fronts | Avoids an arbitrary scalar objective |

Unchanged: the cost-per-useful-output objective (replays excluded), billing rules, correlated interruptions, standby capacity. The CORE network claims are: warned P/D hand-offs competing with normal hand-offs; contention among concurrent replacement weight loads (shared NIC and weight-source capacity) and its effect on recovery time; NIC-tier effects on recovery. Decode migration and recovery-vs-inference contention (§8.4, §8.6) are T2 mechanisms, now implemented.

---

## 1. Scope

**In scope:**

- One provider and one zone per experiment; provider policy is pluggable (§5.3).
- 1-GPU and multi-GPU instances as offered by the provider catalog.
- P/D disaggregated or aggregated deployments. Each role has its own instance type, TP, EP, DP-attention, replica count, market mix, standby count, speculation setting and recovery policy.
- Dense and **MoE** models; EP is searched within an instance (§8.7). The model is **fixed per experiment**; engine variants (precision) are a candidate axis (§10.2).
- A replica is one instance or, for models that do not fit one cheap instance, a pipeline of P instances, one stage per instance (§8.8). Within a role every replica has the same shape.
- Open-loop request workloads and closed-loop session (agentic) workloads, through generic adapters (§5.1).
- Pluggable eviction processes, victim mappings and availability models (§5.2).
- Notices and kills, replay, P/D hand-offs under notice, replacement weight loading on a shared flow network, decode migration [T2], speculative decoding [T2].
- Regret analysis between failure-agnostic and failure-aware choices, and robustness across environment and provider variants.

**Out of scope:** different hardware inside one role; per-layer heterogeneous sharding; packet-level simulation; attention/FFN disaggregation; MoE research mechanisms (expert placement, load balancing); cross-provider scheduling; drafters on separate hardware; autoscaling (fleets are static per run).

---

## 2. Design principles

1. **Inputs are swappable data behind generic schemas.** Workload traces, eviction timelines, catalogs, prices and models enter through adapters (§5). Dataset quirks are handled by configurable, generic policies applied identically to every compared configuration.
2. **Models of the world are pluggable components with contracts.** Eviction process, victim mapping, availability, provider terms and timing model are trait implementations selected per experiment. Each contract states determinism, exogeneity, CRN keys and required diagnostics. Estimators rely only on declared capabilities.
3. **Cost emerges from simulated timelines.** Billing is a pure function of per-instance timelines. No cost is "baseline + penalty", except the labeled first-order estimator (§6.4).
4. **Sensitivity is a first-class axis.** The planner sweeps component implementations and parameters exactly as it sweeps hardware and policies.

---

## 3. Report figures (pre-registered)

Every CORE component feeds one of these. Workloads are named by role (open-loop A, closed-loop B), not by dataset.

| # | Figure | Feeds on |
|---|---|---|
| F1 | **Break-even map.** Cost per SLO-satisfying unit vs. per-instance hazard (log-swept), one curve per spot fraction / standby / policy, with the all-on-demand line; shaded refunded share | §6, §7, policies |
| F2 | **Regret of the failure-agnostic choice** (§7.3) vs. hazard and burstiness at matched hazard, plus Pareto fronts at two hazards | enumerator, §6, §7 |
| F3 | **Event severity and the network.** Marginal cost, TTFT/max-gap impact and recovery duration per event vs. victim count k × NIC tier × weight-source throughput × workload role | event-conditioned runs, flows |
| F4 | **Policy comparison.** Drain vs. Replay vs. Overprovision+fallback vs. migration across regimes, including a stress regime where drain fails; for pipeline-parallel roles, the recovery options of §8.8 | policies |
| F5 | **Validation.** Invariants; AISim consistency; independent benchmark points; first-order vs. direct agreement in the overlap band | §9 |
| F6 | **Real-history case studies** under replayed eviction traces, plus a held-out predictive check of the fitted environment model | §5.2, §12.2–12.3 |
| F7 | **Robustness.** Whether F2's decision and regret sign hold across alternative victim mappings, notice lengths, refund rules and availability models | §5.2, §5.3, §7.4 |

**Headline view (owner decision, Dec 6).** The load frontier is the headline: model, deployment and window fixed, offered load varied (`docs/design/frontier.md`; example graphs in `docs/design/headline-examples.md`). Cost per SLO-satisfying request at pre-declared SLO cutoffs is a secondary read-out. F1 and F2 keep their definitions above and are read at those cutoffs. The sweeps behind F1–F4, F6 and F7 have not been run on the current engine yet (HANDOFF §3); only F5 validation and pipeline demos exist.

---

## 4. End-to-end pipeline

```mermaid
flowchart LR
  classDef input fill:#eef,stroke:#557
  classDef core fill:#dfd,stroke:#393
  classDef t2 fill:#ffd,stroke:#aa3
  classDef ais fill:#fde,stroke:#a36
  classDef out fill:#eee,stroke:#555

  subgraph IN[Input data, swappable]
    I1[Workload traces]:::input
    I2[Eviction and availability traces]:::input
    I3[Provider data]:::input
    I4[Model specs]:::input
    I5[AISim / AIC op tables]:::input
    I6[Experiment spec]:::input
    I7[Published benchmarks<br/>validation only]:::input
  end

  subgraph PREP[Offline preparation]
    WAD[Workload adapters]:::core
    EAD[Eviction adapters]:::core
    FIT[Environment fitting]:::core
    P3[Timing compiler + coverage]:::core
    P4[Shapes + static feasibility]:::core
    SZ[Fleet sizing<br/>failure-free probes]:::core
    PLAN[Run planner]:::core
  end

  RT[spotlab-run<br/>driver + IL engine + AisimPricer + flows + policies]:::core

  subgraph EVAL[Evaluation, analysis/]
    EST[Estimators]:::core
    PAR[Regret, Pareto, CVaR, robustness]:::core
    VAL[Validation]:::core
  end

  AREF[AISim native replay<br/>consistency reference]:::ais

  subgraph OUT[Output artifacts]
    O1[Run directories<br/>outputs.v3]:::out
    O2[Ledger]:::out
    O3[Figures]:::out
  end

  I1 --> WAD --> RT
  I2 --> EAD --> FIT --> RT
  EAD --> RT
  I3 --> P4
  I3 --> RT
  I4 --> P3
  I5 --> P3
  P3 -->|coverage gates shapes| P4
  P3 -->|compiled specs| RT
  I6 --> P4 --> SZ --> PLAN
  P4 --> PLAN
  SZ -->|probe runs| RT
  PLAN --> RT --> O1 --> EST --> O2 --> PAR --> O3
  O1 --> VAL
  AREF --> VAL
  I7 --> VAL
  VAL --> O3
```

### 4.1 Preparation stages

| Stage | What | Output |
|---|---|---|
| Workload adapters (`tools/adapters/`) | Convert a dataset into the request or session schema; apply the **context policy** and **idle-gap policy** (§5.1); report the fraction of work removed or altered | workload file + `*.meta.json` |
| Eviction adapters | Convert traces into pool events under named conversion semantics (§12.2) | pool-event files |
| Environment fitting (`tools/env/`) | Fit the default environment model (§12.3) | `env_fit.json` |
| P3 timing compiler (`tools/aisim_probe/compile_spec.py`) + coverage (`tools/coverage/`) | Compile one AISim spec per key (model, gpu, backend, version, precision, TP, EP, attention-DP, kv_block_size, spec method, nextn), with `systems_path` cleared so the data directory is supplied at runtime. `coverage.json` records provenance (silicon vs. analytical), measured ranges, dispatch kind and mixed-ops support (the last two via AISim patch A1). | `<sha>.bin`, `coverage.json` |
| Shapes + feasibility | §10.1, §10.2 | `shapes.parquet`, `candidates.parquet` |
| Fleet sizing (`python -m tools.planner size`) | Failure-free N_min per shape (§10.2) | `sizing.json` |
| Run planner (`python -m tools.planner plan`) | Candidates × cells × seeds × modes under the budget rule (§10.2) | `plan.json`, `plan.jsonl`, one run.v2 TOML per run |

### 4.2 Output artifacts

| ID | Artifact | Contents |
|---|---|---|
| O1 | Run directory (`docs/schemas.md` §6) | `run.toml`, `manifest.json`, `summary.json`, `timing.json`, `instances.jsonl`, `instance_events.jsonl`, and opt-in `requests` / `sessions` / `flows` `.jsonl.zst`. With `--outputs minimal\|standard\|full` (default `standard`) also Parquet per-request, time-series, action and `replica_events` tables plus `outputs.json` (`outputs.v3` for every run, whatever its width; analysis still reads older `outputs.v1` / `outputs.v2` directories). The point is to record once and analyse many times (`docs/design/outputs.md`, `docs/schemas.md` §6.7). `--passes` adds per-pass tables |
| O2 | Ledger (`analysis/ledger.py`) | One row per (candidate, cell, seed, mode): itemized costed-window bill, units counted, $/SLO-unit, Q, work-weighted completion, latency quantiles, refunded share, realized hazard, ΔC_k for event-conditioned pairs; status `ok` / `infeasible(reason)` (failure-free only, §10.1) / `error` |
| O3 | Figures F1–F7 and the validation report | §3, §9 |

---

## 5. Pluggable components and contracts

### 5.1 Workload sources

**Schemas:**

- **Request form:** arrival, input length, output length, prefix-block identities with their block size.
- **Session form:** threads of requests; per-request recorded arrival, service time and gap to predecessor(s); sub-thread (subagent) start times and durations. Spawn/join dependencies missing from a dataset are **inferred by the adapter**, and the rule is named in the manifest.

| Source | Contract |
|---|---|
| Open-loop (`EventStream`) | Exogenous; a pure function of (spec, seed) |
| Closed-loop (`SessionSource`) | Session identities, start times and namespaces keyed by `(seed, session_index)`; release times depend on simulated completions via `notify` |

**Composition:** replay; splice (copies with shifted timestamps, a **fresh prefix namespace per copy**, a random start offset; `copies = "auto"` covers t_end + refund horizon); session composition (starts from an arrival process, sessions drawn with replacement, fresh namespaces). [T2] resample, rate modulation.

**Generic policies** (applied identically to all candidates, effects reported):

- **Context policy**, applied in the adapter, so it defines the workload and is never an SLO failure: `filter_requests` (open-loop), `truncate_sessions`, `keep_fitting_sessions`; [T2] `compact`.
- **Re-blocking:** prefix identities of block size b_in are split or merged to the engine KV block size at runtime (`spotlab::workload::blocks`). If b_in > b_kv, hit rates are lower bounds.
- **Closed-loop release:** release = max over predecessors of (simulated completion + recorded gap). Negative recorded gaps mean concurrency: release at the predecessor's simulated release + recorded offset.
- **Idle-gap policy:** a recorded gap longer than G_idle (default 30 min) splits the session (`split_idle`, default) or is capped (`cap_idle`); the affected share is reported.
- **Session arrival calibration:** λ_s is set so the offered token rate equals a pre-registered utilization of a failure-free reference candidate (`rate = "calibrate"`); identical across candidates.

### 5.2 Environment

**Pool-event schema:** `event_id`, time, pool, severity, optional unavailability duration. Notice semantics belong to the provider model, not the event.

| Component | Contract | Implemented | T2 |
|---|---|---|---|
| **Eviction process** | Exogenous; pure function of (spec, seed); reports its stationary hazard for a reference fleet | trace replay; regime-switching compound model (§12.3); Poisson; event-conditioned (k victims at t₀); scripted | Hawkes, renewal, block bootstrap, a pool-wipe severity component, region-level ρ (multi-zone placement). Age-dependent hazard is not approved (owner, Dec 6; `docs/design/env-spothedge.md` §6) |
| **Victim mapping** | Given a pool event and our live, exposed instances, returns victims; declares its CRN keying; reports realized hazard. Exposure starts at `running`; noticed instances are not re-selected. | `fraction` (hit iff U < f); `count` (d victims, lowest U first) | oldest/newest-first, age-dependent |
| **Availability** | Decides when a replacement can launch, and on-demand fallback availability/delay; draws keyed per event and launch | trace-fitted episode windows (`env.availability.v3`, fitted by `tools/env/fit_availability.py`) with a nested scale bracket; refused launches and the overprovision-and-fallback recovery obligations (`docs/design/availability.md`); always-available. Implemented; not yet used in a sweep | spot/on-demand coupling; region-coupled outages |

**CRN keying:** U is keyed by `(seed, pool, role, slot_within_role, event_id)`. Slots are assigned in launch order within (pool, role); a replacement takes the lowest free slot; standby keeps its key after promotion. Each candidate's marginal is exact; coupling degrades as fleets diverge (measured, §9).

**Common shock:** pool p receives shock e iff V_e < ρ_p, with one shared uniform per shock. With fraction victims, h_p = E_π[λ_p(r)·m_p(r)] + ρ_p·E_π[λ_M·m_M]. Sweeping ρ holds h_p fixed by solving for λ_p (requires ρ_p ≤ h_p / E_π[λ_M·m_M]).

**Exogeneity:** eviction and availability never read simulator state. An implementation that does must declare `endogenous = true` and is excluded from CRN-paired comparisons.

### 5.3 Provider model

| Component | Contract |
|---|---|
| Instance catalog | GPUs, HBM, intra-node fabric, NIC capacities by protocol, burst terms, single-flow limits, optional per-client weight-source throughput |
| Pricing | Price per instance-second by type and market |
| Billing | Pure function (timeline, termination initiator, costed window) → itemized bill: granularity, minimums, refunds, censoring |
| Notice | Lead-time distribution (including zero) and deadline action; draws keyed by `(seed, event_id, pool, role, slot)` |
| Transfer pricing | $/byte by path class |
| Capacity terms | On-demand availability semantics (`on_demand_guaranteed`); [T2] reservations |
| Price inputs | Spot price series as pinned input files (`prices.spot.v1`), with the pricing clock separate from instance age. Merged: trace pricing with its start-selection planner step, the typed run.v3 identity that pins every input by content, and NIC token-bucket events inside IL (not yet wired into the driver). Designed only: price-cap kills, commitments, reservations and other providers (`docs/design/pricing-providers.md`). F1/F2 v3 stays on the legacy configuration (constant discount, run.v2 ids) |

Termination initiator is `provider` iff the kill comes from the eviction process; everything else is `user`. A policy that terminates a noticed instance early is billed as user-initiated and forfeits the refund (unit-tested). AWS is the one implementation (§12.4) and the only provider in scope (owner, Dec 7). Terms-only GCP, Azure and Nebius providers are designed on the run.v3 identity and deferred; a provider needs launchable evidence before it is modelled (`docs/design/providers_audit.md`).

### 5.4 Timing model (`StepPricer`)

IL calls the pricer once per engine step with one `RankBatch` per attention rank. `AisimPricer` calls AISim's compiled engine directly (§8.5). IL's roofline is the fallback when no spec is given and is labeled in the manifest (`timing_model`); it is for bounds and tests only.

### 5.5 Recovery policy

Policies are keyed by replica (a single-instance replica is the width-1 case). They react to member notices, replica losses, readiness, drain completions, timers, plan outcomes and migration reports, acting through the driver (`Ctx`): `reconfigure` (one membership action: launch into slots, keep reservations, reuse live instances, promote standbys), launch a standby, drain or retire a replica, kill its engine workers, terminate an instance, migrate, evict, resubmit or drop. The driver owns the facts and the policy the decisions: every read goes through the driver's `ControllerView`, which hides a loss until it is detected (§8.9). **The request buffer owns failed requests**; the policy decides resubmission. Policies see the clock, deadlines, request progress, flow estimates and memory, never target output lengths or future events; any oracle is named `oracle_*`.

---

## 6. Run modes, accounting and estimators

### 6.1 Run modes

| Mode | Purpose | Tier |
|---|---|---|
| Failure-free | Runtime feasibility, fleet sizing, the failure-agnostic choice | [CORE] |
| Long-horizon | Primary estimator where enough events occur (§6.3) | [CORE] |
| Event-conditioned | Per-event marginal effects (F3) and the first-order estimator (§6.4) | [CORE] |
| Stratified windows | Variance reduction at low hazard (§6.5) | [T2] |

### 6.2 Windows, warm-up, censoring and refunds

- **Costed window = counted-arrival window = [t_warm, t_end).** The simulation continues **unchanged** past t_end (environment, policies, uncounted arrivals) until max(t_end + refund horizon, resolution of counted work). Only accounting is restricted. Edge bias is O(drain / (t_end − t_warm)); for sessions this needs t_end − t_warm ≥ 20 × p95 session makespan after the idle-gap policy.
- **Drained run:** once no event can occur any more (no arrival or session release, environment event, timer, flow or engine event), the clock stops at the last event; `sim_end` is still max(that time, the tail end), so bills, window integrals and `_run` scopes are unchanged. The time series stop subdividing at the last event: the frozen rest is cut only at t_warm, t_end and sim_end (schemas §6.7.3), so a far t_end costs a few rows rather than one per Δ; event-aligned plots carry the last level to the window end. A resolved request schedules no T_abandon check, so a far T_abandon does not keep the clock running. A source fault (the `fixed_concurrency` churn guard) still fails a run that drains right after it.
- **Warm start:** the fleet starts ready at t = 0, with launch times set so that no initial instance is refund-eligible. t_warm ≥ max(refund horizon, cache warm-up, p99 recovery time, p95 session makespan).
- **Censoring:** an instance alive at t_end is billed for its in-window time with no termination charge or minimum, unless the provider kills it before t_end + refund horizon while still refund-eligible, in which case refund rules apply. Eligibility is evaluated at the kill, not the notice.

### 6.3 Long-horizon direct simulation (primary)

- Consistent with O(1/T) bias; not "exact".
- Used where expected provider-initiated losses per replication ≥ 30 and the horizon covers ≥ 20 mean regime cycles.
- R replications per (candidate, cell), split into selection and held-out sets; the initial regime is drawn from stationarity.
- CIs come from replications (t or bootstrap, delta method for ratios), never from within-run i.i.d. formulas.
- [T2] Control variates on exogenous quantities only (pool-event count, regime-time fractions, keyed hit count M_W).

### 6.4 First-order estimator and event-conditioned runs

- **Use:** per-event effects (F3), and the estimator at hazards below §6.3's thresholds. Points are **labeled first-order**.
- **Error:** exact to first order in the event rate; interactions are O(E_π[λ_r²]·D) with D the recovery duration. Temporal clustering is invisible at first order, so F2's burstiness axis uses only §6.3 points.
- **Procedure:** paired arms from the same warm state (same seeds), with and without a k-victim event at t₀ (`[pair]` in run.v2), costed over [t₀ − H_refund, t₀ + recovery]. t₀ is uniform over the workload period (≥ 30 per k, split into selection and held-out halves). The victim composition by (pool, role) comes from the victim mapping given k; victim ages come from an environment-only simulation of the slot process (`spotlab-refstats`).
- **Combination:** Ĉ = C_failure-free + T·Σ_k r_k·ΔC_k, with T = t_end − t_warm and r_k the stationary rate of shock clusters with k total victims (from the reference statistics). By default k covers every value whose r_k is ≥ 1% of Σ r_k. Metrics combine through additive components; ratios are taken after combining.
- **Overlap band:** where both §6.3 and §6.4 apply, the gap with a CI is reported in F5 as the timing-interaction effect.

### 6.5 Stratified windows [T2]

For open-loop workloads with model-based environments only: stratify short windows by M_W, the exogenous count of (event, role, slot) triples that keyed draws would hit; weight strata by P(M_W = m) from environment-only simulation; reuse accepted environment segments across candidates; estimate X̄_0 + Σ_{m≥1} P(m)(X̄_m − X̄_0), with burn-in L_b ≥ max(refund horizon, p99 recovery, cache warm-up). Must agree with §6.3 at two environment shapes before use. Not built.

---

## 7. Metrics and statistics

### 7.1 Units and cost metrics

- **$/SLO-unit = C_window / N_SLO**, undefined when N_SLO = 0. Aggregation across replications is a ratio of sums.
- **Open-loop:** units are requests arriving in [t_warm, t_end) after the context policy.
- **Closed-loop:** units are **sessions starting** in [t_warm, t_end), so the denominator of Q is candidate-independent per seed. A session is SLO-satisfying iff every turn is released, completes by t_end + T_sess_max and satisfies L. Also reported: $/SLO-turn, $/completed session, session slowdown.
- **Secondary:** $/completed unit and $/delivered unique output token, always next to **work-weighted completion** so dropping heavy work cannot look cheap.
- **Bills** itemize serving, idle, standby, boot/load/init, noticed, refunded and transfer. Storage, registry and object-store request costs are out of scope.

### 7.2 Latency metrics

- TTFT, TPOT, E2E, **max inter-token gap** and stall count per request; L, T_abandon and T_gap are pre-registered.
- **T_abandon** runs from original arrival to first token and is not reset by resubmission; after the first token, a gap > T_gap times the request out.
- **Abandonment (closed loop):** a timed-out turn abandons its session; unreleased turns count as failures.
- Quantiles are pooled over held-out replications.

### 7.3 Selection, regret and risk

- **Objective:** J(c) = $/SLO-unit subject to Q ≥ q_min.
- **c_A** = argmin J on **failure-free** runs over selection seeds (failure-agnostic). **c_F** = argmin J on selection replications at the given cell.
- **Regret** = J_held-out(c_A) − J_held-out(c_F) on the same held-out replications; reported signed, with P(c_A ≠ c_F) and whether Q_held-out(c_A) < q_min. It is a lower bound relative to the true optimum.
- **CIs:** paired bootstrap over held-out replications (≥ 1,000 resamples), ratio of sums inside each resample.
- **CVaR₉₀** over per-day $/SLO-unit blocks (sessions by start time). **Pareto fronts** use pooled held-out estimates.
- Engine variants: c_A, c_F and regret are reported within each variant class; a pooled cross-variant result is labeled "assumes FP8 accuracy equivalence".

### 7.4 Robustness (F7)

Headline cells of F2 are repeated with alternative implementations (§12.6). A conclusion is **robust** only if c_A vs. c_F and the regret sign agree across them.

---

## 8. Runtime architecture

The driver owns the facts (instances, replica membership, losses and their detection, the request buffer, bills); the replica-keyed `RecoveryPolicy` owns the decisions and sees the facts only through `Ctx`, whose reads go through `ControllerView`. There is one serving path for every replica width W ≥ 1: one `ReplicaRuntime` lifecycle and one `LossPipeline` in the driver, and in the engine one `Scheduler` per worker feeding one `BatchPipe` per replica leader (P = 1 is the one-stage case). The first diagram is the control plane, the second the engine's data plane.

```mermaid
flowchart TB
  classDef core fill:#dfd,stroke:#393
  classDef up fill:#def,stroke:#369

  subgraph SRC[Pluggable inputs]
    WS[Workload source<br/>OpenLoopSource / SessionSource]:::core
    ENV[EnvironmentProcess]:::core
    PROV[ProviderModel<br/>pricing, billing, notice]:::core
  end

  subgraph DRV[spotlab driver: owns facts]
    CLK[Clock loop and ordering<br/>Driver::run]:::core
    VIC[VictimModel]:::core
    AV[Availability]:::core
    INST[Inst + Replica<br/>instances, member slots]:::core
    RT[ReplicaRuntime<br/>bind, per-plan weight loads, init, attach]:::core
    LOSS[LossPipeline<br/>settle, hold, detect]:::core
    VIEW[ControllerView<br/>hides undetected losses]:::core
    CTX[Ctx: DriverCtx]:::core
    BUF[Buffer<br/>owns failed requests]:::core
    OBS[Observer + outputs writers]:::core
  end

  POL[RecoveryPolicy<br/>replica-keyed: owns decisions]:::core
  ENG[IL Engine<br/>data plane below]:::up
  OUT[Run directory<br/>outputs.v3]:::core

  ENV -->|pool events| CLK -->|pool event| VIC -->|victims| INST
  PROV -->|notice lead, bills| INST
  INST -->|kills, terminations| LOSS
  LOSS -->|masks| VIEW
  INST -->|on_member_notice| POL
  LOSS -->|on_replica_lost at detection| POL
  RT -->|on_replica_ready, on_replica_drained, on_action| POL
  POL -->|calls| CTX
  CTX -->|reads through| VIEW
  CTX -->|reconfigure Plan, drain, retire, kill_workers| RT
  CTX -->|resubmit, drop| BUF
  RT -->|can_launch| AV
  RT -->|add, join, drain, kill workers; wl: flows| ENG
  WS -->|arrivals| BUF -->|submit| ENG
  ENG -->|failed requests, progress kept| BUF
  ENG -->|completions| WS
  ENG -->|migration reports| POL
  INST --> OBS
  ENG -->|read-only gauges| OBS --> OUT
```

```mermaid
flowchart LR
  classDef core fill:#dfd,stroke:#393
  classDef up fill:#def,stroke:#369
  classDef ais fill:#fde,stroke:#a36

  DRV[spotlab driver<br/>Buffer, ReplicaRuntime]:::core

  subgraph IL[Inference Lab fork: Engine]
    RTR[Router per pool<br/>kv_aware, kv_aware_decode]:::up
    SCH[Scheduler, one per worker<br/>KVCacheManager + prefix cache]:::up
    PIPE[BatchPipe per replica leader<br/>Pass or Stages timeline]:::up
    HC[P/D hand-off<br/>HandoffConnector: nixl or first_token_with_kv]:::up
    MIG[Decode migration]:::up
    FL[MemoryGraph + Flows<br/>NICs, hand-off, rec, wl]:::up
    HOOK[StepPricer hook]:::core
  end

  PR[AisimPricer]:::core
  AIS[aisim-core Engine]:::ais

  DRV -->|submit| RTR --> SCH
  SCH -->|form batch| PIPE
  PIPE -->|RankBatch per rank| HOOK --> PR --> AIS
  PIPE -->|retire batch, commit outputs| SCH
  SCH -->|prefill done| HC -->|KV legs| FL
  MIG -->|rec copies| FL
  DRV -->|weight-load flows, NIC capacity| FL
  PIPE -->|StepOutcome| DRV
  FL -->|flow completions| DRV
```

### 8.1 Data model

| Entity | Key fields | Notes |
|---|---|---|
| `InstanceType` | GPUs, HBM, fabric, NIC capacities by protocol, burst terms, single-flow limits, price | Provider catalog; `hardware = "auto"` derives IL hardware from it |
| `PoolEvent` | `event_id`, time, pool, severity, optional unavailability | Exogenous |
| `InstanceSlot` | instance id, pool, role, slot index | Input to the victim mapping |
| `PhysicalInstance` | id, slot, timeline, initiator, billable intervals, age at kill | Unit of billing and failure |
| `Inst` (driver) | physical instance, role, node, boot state, resident stage, standby flags, weight loads in flight | One load record per load plan, so several loads can run on one instance at once (§8.4) |
| `Replica` (driver) | `ReplicaId`, layout, generation, `ReplicaState`, member slots, members, leader worker | Logical replica of width W ≥ 1; an execution is keyed by `ExecutionKey` (replica, generation). Policies see it as `ReplicaView` |
| `LaunchDecision` | `Now` / `At(t)` / `Unavailable(until)` | From availability |
| IL node | exactly one per instance | Enforced by `add_worker_at`, asserted via `MemoryGraph::node_of` |
| `LogicalRequest` | arrival, prompt and blocks, hidden target output, committed tokens, attempts | Delivered tokens come from completions and `FailedRequest` progress, never from `IterationInfo`. Under P/D, output counts only after a completed hand-off (patch 1). |
| `Flow` | class, owner, id (`wl:` weight load, `rec:` migration), bytes, endpoints, cap, deadline | |

### 8.2 Clock loop and ordering

```
loop:
  t_ext = min(peeks of eviction process and workload, pending notices/kills/ready/joins,
              buffered resubmissions, timers, NIC capacity changes)
  if engine.next_event_time() <= t_ext: step engine; dispatch completions, failures, flows, migrations
  else: engine.advance_to(t_ext); process external events at t_ext in the order below
```

**Ordering at equal t** (`Driver::process_external`; convergence.md §3.1):

1. Engine events (IL's `push_first` puts kill reports first).
2. Detections due at t (`detect_s` > 0, §8.9), in (detect time, cause) order: finish the removal of the dead workers and step their removal reports. Detections run before same-t kills on purpose.
3. Deadline kills scheduled by earlier notices, by instance id (immediate losses, `lead_zero = false`).
4. Eviction events in `event_id` order: select victims; a positive lead marks the instance noticed and schedules its deadline kill; a zero lead settles the instance at once and kills its workers, or (with `detect_s` > 0) kills them in place and queues the detection.
5. Notice drains and re-routes of unstarted requests, only to replicas the router sees as live (a replica killed without notice but not yet detected still counts as live, §8.9).
6. Ready/join stages (`on_replica_ready`) and NIC capacity changes.
7. `on_replica_lost` for every loss visible at t (one call per affected execution, in replica-id order), then `on_member_notice` for noticed instances still alive, then `on_replica_drained` for drains that completed.
8. Timers.
9. Timeouts, then arrivals, closed-loop releases and resubmissions, submitted lazily.
10. Start fence: once nothing else is due at t, pending replica activations publish and the engine releases its queued batch formations.

Ties break by (pool, slot, `event_id`) or request id. Each rule has a unit test, as do: a pass spanning a kill does not commit; notice or kill during loading cancels its flows; `kill_worker` on an already-retired worker is a no-op; `advance_to` past a pending engine event is asserted; every kill drains engine events at t before `on_replica_lost`. Migration refusals detected while applying a callback's actions are dispatched right after it, at the same t.

### 8.3 Routing, admission and buffering

- Router fixed per run and recorded: `kv_aware` for the entry pool, `kv_aware_decode` for decode [UP].
- On notice, unstarted requests on the noticed worker are re-routed for every policy [PATCH 5]. A noticed decode worker has none; hand-offs bound for it race the kill.
- The buffer holds work while the entry pool, or under P/D the decode pool, has no active worker.
- Admission follows vLLM ≥ 0.19: a waiting request needs its whole sequence's blocks free (`[scheduler] admission = "full_sequence"`, the IL default; `first_chunk` is the old rule, pinned only by fixed-topology regression fingerprints).

### 8.4 Lifecycle and recovery

Instance lifecycle (physical, billed):

```
pending (unbilled) → running (billed) → boot (const) → weight load (flow) → init (const)
  → ready → [noticed] → killed (provider) | terminated (user) | censored
```

Replica states (`ReplicaState`, logical; `replica_events` transitions on the edges). Noticed and draining are flags on a serving replica, not states:

```mermaid
stateDiagram-v2
  [*] --> Reconfiguring: planned
  Reconfiguring --> Serving: joined at the start fence
  Serving --> Orphaned: invalidated or drained
  Reconfiguring --> Orphaned: invalidated
  Orphaned --> Reconfiguring: repair plan
  Serving --> Retired: stops after retire_replica
  Reconfiguring --> Retired: stops after retire_replica
  Orphaned --> Retired: retire_replica
  Retired --> [*]
```

- **Notice:** mark noticed and `drain_worker` on every replica with a member there; take and re-route unstarted requests; `on_member_notice` once per affected replica.
- **Kill:** settle the instance and cancel every flow it touches; kill the engine worker of every replica with a member there (IL cancels hand-offs, releases KV, drops in-flight batches back to the retired frontier); failed requests go to the buffer with progress and reach the policy in one `ReplicaLost` per execution.
- **Replacement:** one lifecycle for every width (`driver/runtime.rs`, `ReplicaRuntime`): pending → boot → member weight loads (flows) → init barrier → attach/join at the start fence. A replacement staged for a replica that is still serving (`Cutover::WhenStopped`, e.g. `replace_at = "notice"`) reserves its seats at once; a member on a separate instance boots, loads and initializes then, and only the join waits for the old execution to stop. Each load plan keeps its own load record on the instance, so a packed seat staged on an instance whose first member is still loading starts its own load beside it; retiring a replica cancels the loads its released staged seats started. `replace_at = "kill"` (default) or `"notice"` launches at the kill or at the notice; under `"kill"` a noticed member that is still alive is kept until its kill. A replacement noticed before it is ready never joins: its startup is voided (its `drain` row has `cancelled_startup: true`), `ready_s` stays null in `instances.jsonl`, and billing is unchanged (noticed precedence, §5.3).
- **Standby:** pre-launched, billed and exposed; weights resident or not; promotion = a `reconfigure` plan that places the replica's slot(s) on it, then join after a promotion latency. `ts_role.replicas_standby` counts the replicas the role's unassigned, un-noticed ready standbys could host in its planned layout (k per instance at width 1, complete width-W sets of one zone and market otherwise); `replicas_starting` counts reconfiguring replicas, staged replacements not yet joined and the replicas unassigned booting standbys will host. A standby a plan reserved counts with its replica, never twice.
- **Retirement:** `Ctx::retire_replica` ends a replica for good once its execution stops (state `retired`, a `retired` row in `replica_events`, a `retire_replica` action row). Its seats are released, it is never repaired, a role-wide plan may not name it, and it counts as neither orphaned nor degraded in `summary.replicas`. `overprovision_fallback` uses it for make-before-break: a ready standby promoted for a noticed serving replica takes over before the old execution stops, and the old replica drains and retires.
- **Policy drains:** `Ctx::drain_replica` writes one `drain` row per member instance to `instance_events` when the drain starts; the drain the driver starts at a notice writes none.

**Policies** (`spotlab::policy`, built by `policy::build`; all replica-keyed and width-generic):

| Policy | Behavior | Status |
|---|---|---|
| `drain` (alias `vllm_restart`) | Finish in-flight work until the kill; the remainder is replayed; the replica is repaired in place | done |
| `replay` | At notice, kill the IL worker (not the instance) and resubmit elsewhere; the instance stays provider-terminated and refund-eligible | done |
| `overprovision_fallback` | N_active + s standby per role, plus on-demand fallback under the availability model; promotion is make-before-break and retires the superseded replica | done |
| `migrate_all` [T2] | At notice, migrate every running decode request (below) | done |
| `jit_hybrid`, `admission_hybrid`, `oracle_admission` [T2] | Deadline-scheduled (each migration issued just in time at its §4.3 start, re-planned on migration events and every `replan_s`) and SLO-valued (`ΔP_SLO + λ·ΔGPU_s` per byte) migrate/recompute/drain choices; `oracle_admission` is the labeled oracle (reads target lengths; best plan of a restricted class on a single-source replay model) (`docs/design/migration.md` §4.3–4.4) | done |
| `pp_shrink_restart`, `pp_spotserve` | PP recovery options (c) and (b), §8.8 | done (`pp_spotserve` research-labelled) |

**Decode migration — how it works** (IL patch 8; reference: `docs/design/migration.md` v3 + amendment A1):

- **Mechanism.** `Engine::begin_migration(req, dst, id)` reserves a **shell** in the destination scheduler (`inbound`, sized for the request's context; counted in free blocks, `max_num_seqs`, router load and drain checks; never a prefix-cache landing or preemption victim). The request keeps decoding until it heads its source's FIFO migration queue (`max_concurrent_migrations_per_source`, default 1). At its next pass boundary it is **frozen**: the shell is topped up, the request leaves source `running`, and a `rec:` flow of `KVCacheManager::sequence_transfer_bytes(n)` (content blocks + window bytes + per-sequence state) crosses the hand-off path with latency `migration_setup_s`. On delivery the source hold is freed, the shell released, the request admitted on the destination (cannot fail: the shell held exactly its need) and appended to `running`.
- **Modes:** `stop_and_copy` (default; pause ≈ bytes / rate, pessimistic vs. Llumnix) or `two_phase` (copy while decoding, then freeze and send the delta); F4 conclusions that hinge on max-gap must hold under both.
- **Kills and cancels:** source killed before the freeze aborts; after it, the flow is cancelled and the request fails with progress kept. Destination killed while frozen returns the request to source `running`. `cancel_request` and the new `evict_request` handle migrating requests. Reports (`Frozen`, `Completed`, `Aborted{reason}`) reach the policy via `on_migration` (one caused by a hidden loss waits for its detection).
- **`migrate_all`:** per source in value-density order (recompute GPU-seconds avoided per byte), pruned by a deadline schedule (`safety_s`); pruned requests take drain or replay by the in-place finish probability from a workload-level output-length survival (`p_finish`). Destinations: live, non-noticed replicas of the same role, by estimated completion time.
- **Speculation (A1):** a migrated request's first destination pass is padded (`spec_pad`) and the shell is sized with `nextn + L_ahead` lookahead.
- **Hand-off bytes** use the same formula minus the destination-resident prefix (`[scheduler] handoff_bytes = "sequence"`, default; `"legacy"` for old timing tests).
- **Labels:** MLA latent replication across TP ranks is not modeled (MLA bytes are a lower bound); drafter KV is not migrated.

### 8.5 Timing hook [CORE] [AIS]

- **IL patch 2:** `ClusterSpec` carries `pricer: Option<Arc<dyn StepPricer>>`; with a pricer it overrides the step cost and bypasses IL's own corrections (time correction, DP skew, drafter overhead).
- **Patch 2b (DP-attention):** a DP-attention replica's lockstep pass is priced from one `RankBatch` per attention rank (each rank has its own scheduler and KV domain), in one `step_time_s` call; AISim takes the maximum over ranks. Specs are compiled with `attention_dp_size = tp`.
- **`AisimPricer`** (feature `aisim`): converts each `RankBatch` to `aisim_core::ForwardPassMetrics` and calls `Engine::forward_pass_time_ms` (ms → s), reproducing AISim's decode-KV encoding for the spec's dispatch kind. Prefill KV = prefix tokens already in KV, as AISim replay's `rank_query`. Engines load with `Engine::from_spec_bytes(bytes, systems_root)`; the systems path is supplied at runtime and hashed into the manifest. Verified bit-identical to AISim replay's iteration predictor; warm calls take microseconds.
- **Scheduler parameters** are pinned to the compiled backend configuration. Tuples without mixed-ops support run with chunked-prefill mixing disabled or are excluded.
- **Consistency scope:** "same predictor as AISim replay" holds only where replay uses group iteration pricing with Operations dispatch and no online correction; otherwise labeled approximate.

**Speculative decoding — how it works** (IL patch 16; reference: `docs/design/specdec.md` v2):

- **Scope:** fixed-width MTP (nextn 1–3), EAGLE-3 chain (LLAMA family only) and n-gram under the AISim pricer. Adaptive policies, tree speculation, measured cost and IL drafter models are rejected under a pricer.
- **Config:** run.v2 `[roles.<role>.spec] method, nextn, acceptance, drafter_kv` maps to IL `SpeculativeConfig` (fixed γ, per-position acceptance; default AISim's [0.85, 0.3]). Aggregated and decode roles speculate; the spec planner is per pool.
- **Scheduling (vLLM 0.32 / AISim native semantics):** a running decode schedules 1 + nextn positions; drafts are trimmed to the token budget. A request admitted from `waiting` with one token left (P/D arrival, migrated request, fully cached prompt) is **padded**: 1 + nextn positions, zero valid drafts, commits 1.
- **Pricing:** the pricer prices every decode at `v = nextn + 1` rows (as AISim does); `StepPricer::verify_width` must match each decode-capable pool's nextn + 1 or engine setup fails. Drafter cost is in the compiled spec (MTP, EAGLE-3 `draft_*` ops) or zero (n-gram, labeled).
- **Acceptance:** drawn at verify time from `keyed_uniform(rep_seed, ["spec", request, n_out, i])` (IL `src/simulation/keyed.rs`, a port of schemas §0.5), so draws depend on token position, not round or batching. A pass commits min(1 + accepted, remaining).
- **KV:** each pass reserves computed + width + L_ahead (L_ahead = nextn for MTP/EAGLE-3, 0 for n-gram). Drafter KV and weights count in capacity by default (`drafter_kv = "counted"`, labeled); `"ignored"` only in exact-check runs.
- **Labels:** AISim has no silicon data with nextn > 0, so speculative timing is composed from ordinary decode measurements; MLA verify attention is priced as full-KV reads; DeepSeek-V4 speculative state scratch is not modeled.

### 8.6 Network [CORE]

**Allocator:** one IL `Flows` allocator for all traffic crossing a NIC: progressive filling, first-byte latency, per-flow caps, cancel [UP]. Patch 4 adds driver-submitted flows, external endpoints and driver-owned capacity changes (`set_edge_capacity`, §8.2 step 4).

**Topology per instance:** intra-node GPU↔GPU edges (NVLink or PCIe); a node-shared NIC with a total edge and **per-protocol sub-cap edges** (IP, RDMA), so protocols share the total; a non-blocking core; external endpoints (the weight store).

**NIC terms** from the catalog: sustained types have fixed capacities; burstable types run at the burst rate for D seconds from launch, then baseline (scheduled capacity change; refill ignored, [T2] token bucket). Per-flow caps are single-flow limit × parallel streams. `transport_efficiency` scales every capacity.

**Weight source:** an external endpoint with a **per-client** cap (`"catalog"` default: the catalog's per-type figure, else 48 Gbps) and an optional **aggregate** shared-store cap (`"inf"` default = S3-like; a number models FSx/EFS/NFS/registry and is a sweep axis). With S3, concurrent replacements on different instances contend only at shared NICs. **Deserialization** (host → GPU) runs per GPU worker process up to a host cap: an instance with k replicas per instance of TP GPUs loads at D = min(`deser_gbps` host cap, k·TP·`deser_gbps_per_gpu`) and moves k copies (one per replica). Calibration (vLLM safetensors, `lifecycle_constants.json` deser_GBps, InstantTensor): 1×H200 ≈ 1.1 GB/s, 8×H200 ≈ 4.3 GB/s, so per-GPU 1.1 GB/s with a 4.3 GB/s host cap (defaults 8.8 / 34.4 Gbps; `"auto"` per-GPU = cap × 1.1/4.3 so a `deser_gbps` sensitivity scales both). `deser_scope = "per_instance"` (sensitivity) gives every instance the host cap. Loader `streaming` (default; Run:ai, no shared local cache): each replica's vLLM process fetches its own copy, k flows of the full bytes, each capped at min(per-client ÷ k, single-flow × streams, D ÷ k); `download_then_deser` (shared local NVMe cache): one fetch per instance, then k · bytes / D. [T2] peer loading.

**Traffic classes:**

| Class | Status | Note |
|---|---|---|
| P/D KV hand-off | done (patch 15) | With `handoff_protocol` ≠ `"off"` (default `"auto"`: RDMA if every role's type has an RDMA sub-cap, else IP), a hand-off between instances crosses source NIC egress, the core and destination ingress, capped per flow. Same-node hand-offs stay intra-node. A PP prefill (pp.md §6.7) hands off over NIXL: one leg per prefill stage carrying its own layers' KV (bytes split by layer ownership), all into the decoder's NIC (shared ingress, max-min), blocks the decoder holds skipped up to vLLM's local-hit limit (`known − 1`, block-aligned, so a full hit still pulls its last block) and held there by reference until admission (released if the decoder's queue head is stuck); the transfer lands at its last leg and the decoder's recompute of the last prompt row gives the first token. `"off"` is rejected with a PP prefill. |
| Weight loading (`wl:`) | done | |
| Decode migration (`rec:`) | done (patch 8) | §8.4. Between layered PP workers (engine API) a copy is one leg per stage pair; the driver still rejects migrating policies on PP roles. |
| Offload tiers | [UP] | |
| PP activations | not flows | AIC's PP compilation includes the P2P op; flows would double-count |

**Flow sharing (patch 7; reference: `docs/design/migration.md` §5).** Each flow has a class (`handoff`, `rec`, `wl`, `offload`) and an optional deadline (`Engine::set_worker_deadline` tags hand-offs leaving a noticed worker). `[network] sharing`:

| Mode | Behavior | Realism |
|---|---|---|
| `max_min` (default) | Per-flow max-min; bit-identical to the pre-patch allocator with `handoff_flow_cap = "none"` | ≈ fair TCP/DCQCN |
| `weighted` | Per-class virtual capacities `w_c/Σw × C_e`, then max-min over the residual (`class_weights`) | Operator-run RoCE/IB with DCB; idealized on AWS |
| `strict_priority` | Sequential filling by `class_priority` | same |
| `edf_within_class` | Within a class, by deadline | idealized |

`handoff_flow_cap = "protocol"` (driver default) caps hand-off and `rec` flows at the protocol's single-flow limit; `"none"` is for the IL regression and ablations. Flow records carry deadline met, slack and slowdown; summaries report per-class NIC-seconds and starvation.

Forward-pass collectives (TP all-reduce, intra-node EP all-to-all) stay inside the calibrated step time.

### 8.7 MoE and expert parallelism

- IL supports `ep` dividing `tp`, per-stream expert routing and DP-attention [UP]; AISim has MoE builders, dispatch/combine ops and EP.
- Within one instance: EP is searched over the spec's list (or the divisors of TP); dense models use EP 1, and an EP without a coverage tuple is infeasible (coverage has EP ∈ {1, TP}). Feasibility checks weights + workspace + KV fit, EP divides TP, experts divide EP, and coverage.
- **DP-attention** (patch 2b): `dp_attention = [false, true]` per role; per-rank pricing and KV domains; a replica's ranks die together. Feasibility needs tp ≥ 2, fits per-rank KV using the model TOML's real per-token bytes, and uses the TP-attention coverage tuple of the same (tp, ep) as a proxy (spec `<sha>.adp<tp>.bin`).
- [DEFER] Wide (cross-node) EP needs multi-instance replicas, which now exist (§8.8), but nothing couples EP across stages yet. EP is stage-local.

### 8.8 Multi-instance replicas and pipeline parallelism

A replica can span P instances, one pipeline stage per instance, each stage running TP equal to the instance's GPU count. This serves models whose weights exceed one cheap instance (Llama-3.1-70B on 1-GPU instances, Llama-3.1-405B, Qwen3-235B-A22B). Losing any member kills the replica. The detailed design, with its decision log in §9, is `docs/design/pp.md`; big-model coverage is `docs/design/pp-big-models.md`; the first experiment is `docs/design/pp-exp1.md`. This section summarizes what is built.

- **Membership and ownership.** The driver owns physical nodes and replica membership: which instances form which replica, readiness, joins, and attribution of a loss to a replica. Billing stays per instance. A physical instance and a logical replica are separate: a packed instance hosts k width-1 replicas, a PP replica spans P instances. Every run writes `outputs.v3`: `replica_events` and `summary.replicas.<role>` for every role, next to per-instance settlement.
- **Timing: stage events.** IL runs one batch executor per replica leader for every width (`BatchPipe`, `src/simulation/engine/pipe.rs`, vLLM V1's batch queue with depth Q = 1 or 2 at P = 1, P or P + 1 with PP); P = 1 is the one-stage case with one engine event per pass, and outputs commit when a batch retires. A batch occupies each stage in turn, and hops between stages are real transfers priced on the catalog link. A stage's time is its layer share of AISim's PP1 pass time for the same batch (a stage-local TP/EP compute spec); by default the split is per stage, with the embedding and lm_head costs on the end stages. An equal-stage split is available as a labeled sensitivity. Results under different timing modes or runners are never pooled.
- **Runners.** The synchronous vLLM 0.32 V1 runner (queue depth P) is the default and headline mode. The asynchronous V2 runner (sampled-token ring, zero-row cleanup steps, output-arrival caching) is a labeled comparison.
- **P/D hand-off connector.** `[engine].handoff_connector` selects it for every width: `nixl` (default; the first token comes from the decoder, as in vLLM) or the opt-in `first_token_with_kv` (SGLang / Dynamo). A PP prefill hands its KV to a P = 1 decoder with one transfer leg per prefill stage, each carrying that stage's layers.
- **KV transport between PP layouts.** Copies between layered workers go as one group of legs per stage pair. The engine supports it, and `pp_spotserve` uses it. The migration, hybrid and overprovision-fallback policies are width-generic and no longer rejected on PP roles; no experiment has used them there yet.
- **Recovery options.** These are compared options, not one baked-in choice (`[policy]` per role):
  - **(a) `vllm_restart`.** The stock vLLM baseline: restart the whole replica at full width, reloading every stage and running coordinated init.
  - **(c) `pp_shrink_restart`.** Restart the replica smaller (P' < P) on its surviving members, a stock-vLLM mechanism, then restore the full width when the replacements boot. `pp_shrink_grace_s` and `pp_restore` are sweep axes. A role may serve mixed shapes only transiently after a recovery, and the time spent degraded is reported.
  - **(b) `pp_spotserve`.** A SpotServe-style role-wide re-shard: one transaction per role chooses a new `(D, P)` layout, maps devices to stages to retain weights and KV, moves the rest peer to peer, and publishes once. It is labeled a research system. Its cutover is serialized (sources retire before targets load, because IL places one PP worker per node), which is a pessimistic outage sensitivity. Its round-3 fixes are merged (Dec 6).
- **Detection delay.** One `[policy].detect_s` for every role (`pp_detect_s` is an alias), §8.9. Billing and physical settlement happen at the loss; repair starts at detection.
- **Memory.** Every deployment serves the model's full `max_seq_len`, so the tightest stage must hold one full sequence (a vLLM startup check). This sets the smallest feasible P: for example Llama-3.1-70B BF16 on 1-GPU L40S needs P ≥ 5.
- **Big models.** Ten PP shapes for Llama-3.1-405B (BF16 headline, FP8 dynamic as a sensitivity) and Qwen3-235B-A22B (EP inside each stage; single-node PP1 baseline on p5) plan and run, with stage-local AISim specs. KV-head and K/V-weight replication when TP exceeds the KV heads follows vLLM.
- **Per-pass tables.** `spotlab-run --passes` writes one row per engine pass (outputs schema §6.7.9). An independent replay derived from vLLM's sync V1 rules reads them and agrees with the engine exactly on the 19 saturated runs checked.
- **Validation.** The stage-event gate (a standalone reference scheduler), the PP1 byte-identity guard against the pre-convergence single-instance path, closed forms for lone and saturated runs, and a scripted-eviction ladder (restart and shrink) all pass. See pp.md §8 and pp-exp1.md §7.

**Not built or not validated:**
- Wide (cross-node) EP across stages, and CP combined with PP.
- Mixed on-demand and spot members within one replica.
- Real-hardware PP measurement: nothing here has been compared with a real PP deployment. The gate checks implementation consistency under shared assumptions (§13).

### 8.9 Failure detection delay

**Owner decision (Dec 5; pp.md §9).** Detection delay is a tunable input for every role: `[policy].detect_s` (s, ≥ 0, default 0; `pp_detect_s` is an alias, an error if both are set and differ), modelling the router's health-check interval: a replica that dies without notice keeps receiving traffic until the router notices. One loss → detection → policy pipeline (`driver/loss.rs`) serves every width. Sensitivities: 5, 60 and 300 s, **uncalibrated; real routers may retry or circuit-break earlier** (a failed connection or a 5xx can take a replica out of rotation before the health check does). With `detect_s = 0` nothing below runs and outputs are byte-identical to the previous behaviour.

**Scope.** Only **zero-lead provider kills** are deferred; among the victims of one replica that die at the same t, any positive lead makes the loss immediate. With a positive notice the instance is already draining and out of routing when its deadline kill lands, so the controller knows the kill time and the graceful paths (§8.4) apply unchanged. User terminations and policy `kill_workers` are known to the controller and are immediate.

**Timeline of a zero-lead kill at `t_k`, detected at `t_d = t_k + d`:**

| | At the kill `t_k` | During `[t_k, t_d)` | At detection `t_d` |
|---|---|---|---|
| Instance | Ends (`end_kind = provider_kill`, `ended_s = t_k`): billing, refund age and the pool slot all end at `t_k`; its `wl:` flows are cancelled | Not alive, not exposed | — |
| Replica's engine worker (`Engine::kill_worker_deferred`) | Batches retired by `t_k` commit, batches still in flight are dropped; every request it holds fails (`WorkerKilled`); hand-offs to or from it and migrations touching it are cancelled; its HBM leaves the memory graph (no peer reads, no promotions); its pending events are dropped | Still `Active` and **routable but inert**: requests routed to it are parked in an engine inbox and never run | `Engine::finish_removal`: inbox requests fail (`WorkerKilled`, failure time `t_d`); the replica leaves the pool; the router hears `on_worker_removed`; the execution is reported lost |
| Requests | Failures are absorbed (status `HeldFailed`, recovery mark `failed` at `t_k`) and **held for detection** per cause: `Ctx::resubmit` and `drop_requests` silently skip them | Held requests may time out or be dropped (session deadline) and then stay final | Still-held failures from `t_k`, plus the window's failures, reach the policy |
| Policy | Nothing | `ControllerView` shows the instance, replica and worker as before the kill (the worker idle and empty); outcomes caused by the loss are held | `on_replica_lost` with a `ReplicaLost` per execution (`lead_zero = true`; `failures` in replay order: kill-time attempts, then window arrivals), then the held outcomes (§8.2 step 7) |

**Hidden kills of staged seats.** A zero-lead kill of an instance holding seats it does not serve (a staged replacement, a stopped replica's reservation) vacates them at once, but `ControllerView` keeps showing each as `PendingLaunch` until detection, in the vacated execution and in the replica's later ones (a replica that stops inside the detection window), unless the replica retires or a plan reserves the slot anew. At detection, a replica that has stopped by then is named as the repair target.

**Router signal of a dead replica.** The engine offers it like any routable replica, with `running = 0`, `waiting` = inbox length, `queued_prefill_tokens` = the inbox's uncomputed prompt tokens, `kv_util = 0`, all KV free and no cached prefix (its HBM is gone). Load-aware routers (`kv_aware`, `least_loaded`, `kv_aware_decode`) see no running work but a growing queue, so how much they send it depends on the router's score: in the scripted reference scenarios (`s3`, `s8`) `kv_aware` sent it about one request, after which the inbox's queued prompt tokens deterred it; `round_robin` sends it exactly its share. Router-internal state (e.g. KV-event indexes) is untouched until removal. The router choice is a **sensitivity**, recorded in the run config as today.

**Replacement timing.** Repair starts at detection, matching pp.md §6.4 step 2 ("start loss-triggered repair at detection"). Under `replace_at = "kill"` the replacement is launched in the `on_replica_lost` callback at `t_d`. A zero-lead kill has no notice, so `replace_at = "notice"` also launches at `t_d`. A launch refused by the availability model is retried by the policy itself at the refusal's `until`; the driver never re-launches.

**Interaction with policies.**
- `drain`, `replay`: zero-lead victims have nothing to drain or replay early; both replace and resubmit at `t_d`.
- `overprovision_fallback`: standby promotion (or on-demand fallback) happens at `t_d`; the promotion latency counts from `t_d`.
- Migration policies (`migrate_all`, `jit_hybrid`, `admission_hybrid`, `oracle_admission`): a zero-lead kill leaves no time to migrate. In-flight migrations from or to the victim are cancelled at `t_k` as in §8.4, and their requests reach the policy at `t_d`. A migration aimed at the hidden-dead replica during the window aborts, and its report is held until `t_d`.
- A policy callback during the window (another kill, a timer) that resubmits requests may route them to the dead replica; they fail again at `t_d`.

**P/D.** A dead prefill replica parks its window arrivals like an aggregated one. A hand-off whose decoder pick is a dead decode replica starts no flow: the prefill worker releases its KV at once (simplification: a real NIXL pull would hold the blocks until its abort timeout), and the request parks in the dead decoder's inbox and fails at `t_d` with no first token delivered (patch 1 rule). Hand-offs in flight to or from the victim at `t_k` fail at `t_k`, as today.

**Timeouts in the window.** `t_abandon_s` and the max-gap timeout run as usual. A parked inbox request that times out is cancelled from the inbox at once (no failure at `t_d`). A held failure that times out becomes `TimedOut` and is not passed to the policy at `t_d`.

**Outputs.**
- `instance_events.jsonl`: one `detect` row per deferred kill at `t_d`, with details `{kill_s, detect_s, failed_at_kill, routed_to_dead, failed_at_detect}`. The `kill` row stays at `t_k`.
- `summary.json`: `detection = {deferred_kills, routed_to_dead, failed_at_detect, by_role}` (per role also `detect_s`), present only when some role has `detect_s > 0`.
- Per request: the `failed` recovery mark carries the failure time (`t_k` for work held at the kill, `t_d` for window arrivals).
- `routed_to_dead` counts every request (and P/D hand-off) delivered to a dead replica during the window.

**One rule for every width.** Before the convergence, PP roles removed a dead replica from routing at the loss and also deferred deadline kills after a notice; the converged pipeline applies the rule above to every role.

**Run tail.** A pending detection keeps the run going: the idle refund tail is not skipped while one is pending, and a detection whose kill fell inside `t_end + horizon` runs even when `t_k + d` lands past it (`max_tail_s` still caps the run).

**Identity.** `detect_s` enters the run identity (`config/identity.rs`, planner `run_config`) only when non-zero, so existing IDs are unchanged; an explicit `detect_s = 0` is normalized away on every path (run manifest, `spotlab-run identity` and `identity --batch`, planner candidates and reference-statistics keys). The planner sweeps it as a `[search]` / role-table axis (`pp_detect_s` for PP roles).

---

## 9. Validation and invariants [CORE]

| Check | Kind |
|---|---|
| Flows: bytes conserved; shared NIC halves rates; total-plus-sub-cap edges conserve capacity; cancel and capacity changes reallocate; flows on killed instances cancelled; sharing-mode invariants | unit |
| Replay: no duplicate completions or tokens; `first_token_time` correct for decode kills and prefill killed mid-hand-off | unit |
| Kill: memory and flows released; no stale events; already-retired workers handled | unit |
| Migration: shell accounting, every abort path, kill at both ends, cancel/evict while migrating, `two_phase` delta bytes | unit |
| Ordering rules of §8.2 | unit |
| Billing: hand-computed timelines per provider implementation (refund inside the horizon, user termination, minimum, censoring, refund in the tail) | unit |
| Closed loop: release order, recorded gaps, negative-gap rule, session counting | unit |
| Victim mappings and environment generators: draws identical across deployments; realized h and cluster statistics match the declared ones | statistical |
| §6.4 vs. §6.3 in the overlap band | F5 |
| Environment model: leave-one-trace-out predictive check | F6 |
| Failure-free IL + AisimPricer vs. AISim replay, same trace and pinned scheduler (`spotlab-run --mode ff`, `tools/validation/`); labeled **consistency** | F5 |
| Speculative decoding: exact vs. AISim replay at acceptance all-1 / all-0; distributional at defaults | F5 |
| 2–3 published benchmark points per kept tuple (`tools/validation/bench/`) | **independent validation**, F5 |
| Determinism: same seed gives byte-identical artifacts; fixed-topology regression fingerprints | regression |

Results are in `data/validation/*/report.md` and `data/validation/SUMMARY.md`.

---

## 10. Feasibility, search and budget

### 10.1 Feasibility

**Static** (per shape, before any fleet product):

- Per GPU: resident weights / TP (IL `resident_weight_bytes`, DP-attention aware) + workspace + one maximal unit's KV must fit HBM; drafter weights and KV count when speculating.
- TP divides the attention heads and the GPUs per instance. When TP exceeds the KV heads and is a multiple of them, KV heads are replicated as in vLLM, and per-rank weights and KV count the replicas. EP divides TP and the experts divide EP.
- A coverage tuple exists (extrapolation beyond measured ranges is labeled via `measured_frac`, not rejected; `silicon_frac_min` is a sensitivity filter), with mixed-ops support if chunked-prefill mixing is on.
- Types exist in the catalog; P/D KV layouts (block size, KV dtype, variant) agree.
- **Pipeline parallelism (`multi_instance = "pp"`, `pp` axis):** a PP shape has P ≥ 2 stages, one per instance, with TP equal to the instance's GPU count (a static scope rule, the multi-node practice vLLM documents). P cannot exceed the layer count. The tightest stage must fit its weights, workspace and one full `max_seq_len` sequence of KV, so P has a model- and type-specific minimum. Stage-local AISim specs must exist (`pp_coverage.json`; `measured_frac` labels extrapolation), and the instance needs a NIC for the hops. P/D with a PP prefill must use NIXL into a PP1 decoder. Restart and re-shard layouts are validated up front under the same rules. Details: `docs/design/pp.md` §7.
- **Packing:** each instance hosts GPUs / TP replicas; a PP replica occupies P whole instances (placement group), and market counts are in physical instances; instances = replicas ÷ that (an integer); spot instances = round(spot fraction × instances); standby counts instances.

**Runtime:** `Infeasible(reason)` is decided **only in failure-free runs** (OOM, or unstable: queued work at t_end > 10% of window arrivals and still growing). Failure-induced inability to serve is a valid outcome, never infeasible. `Error` is a bug.

### 10.2 Search and budget

| Stage | What | Status |
|---|---|---|
| S0 | Exhaustive over feasible candidates with exact pruning (search v3, below); runs in a Python process pool around `spotlab-run` (`tools/planner/runner.py`, memory admission) | done |
| S1 | Regret, Pareto and robustness post-processing (§7, `analysis/`) | done |
| S2 | Multi-fidelity: failure-free screen without pruning candidates dominated only failure-free; report search gap | [T2] |
| S3 | AISim Sweeper recommendation as a sanity reference | [T2] |
| S4 | Bayesian / successive halving | [T3] |
| S5 | Thin analysis layer: `load_ledger`, frontier/facet plot helpers, `spec_with(base, overrides)`, one notebook. Specs stay TOML and planning stays on the CLI; a typed Python spec builder is rejected | [T2, deferred to the analysis phase] |

**Search v3 — how it works** (`experiment.v3`; reference: `docs/design/search-v3.md` v2; `tools/planner/search3.py`, `sizing.py`). Goal: cover every deployment parameter a vLLM operator would set, over every feasible shape, **without ranking candidates on eviction-run outcomes**. Every reduction is exact or static and pre-declared. A v2 spec plans byte-identically and is refused if it uses a v3 key.

- **Engine defaults:** `[timing] max_num_seqs` / `max_batched_tokens` default to `"vllm_default"`: vLLM `get_batch_defaults` at the experiment's `backend_version`, by per-GPU tier from the registry (e.g. v0.32.0: B200 16384/1024; H100, H200, RTX PRO 6000 8192/1024; L40S 2048/256), per DP rank, with the MoE batched-DP 256 rule. `concurrency = "kv_derived"` (`scheduler_profile`) is a sensitivity only. Absent `chunk_size` means chunk = token budget; `prefix_caching` is honored.
- **Variants (precision):** `[search].variant` (e.g. `bf16`, `fp8dyn` headline; `fp8` sensitivity) selects a registry checkpoint, coverage tuple, IL TOML (resident = fetched bytes) and KV dtype; candidate-level, so P/D roles share it. `init_s` is assumed equal across variants.
- **Shapes:** shape = (type, tp, ep, pp, dp_attention, variant, scheduler profile, spec); `tp` and `pp` may be per-type tables. `pp` is a role-level axis (omitted means 1; `"all"` requests every width up to the layer count) and needs `[search].multi_instance = "pp"`; PP shapes carry their layout, timing mode and runner in the candidate identity. Each shape is checked once (`shapes.parquet` lists all rejection reasons). The only shape reduction is **exact dominance**: same GPU, count, parallelism, variant, NIC and weight-source rate, cheaper on-demand and spot, with equal per-type hazard.
- **Fleet sizing by headroom:** `fleet = { mode = "headroom" }`. `size` runs failure-free probes (same `run_config`, seeds, t_end and pool universe as the main plan, so they are reused) and finds per SLO N_min = the smallest evaluated N whose pooled selection-seed Q ≥ q_min with N − 1 failing. The grid is N_min + {+0, +1, +2} (× 1.25 / × 1.5 at headline cells only), bounded by `max_instances`; `on_demand_base = "n_min"` puts the headroom on spot. P/D pairs (`pd_pairs = "same_type"` or explicit) scale both roles by one k per ratio; spot fraction is coupled across roles by default. For PP roles the unit is a whole placement group: one added replica costs P instances, and a P/D pair is scaled in coprime replica ratios so both roles stay whole. c_F at the largest headroom label is flagged.
- **Staging and provenance:** `plan --stage shapes` freezes shapes, cells, pool universe and t_end; `size` writes `sizing.json` (hashes, commits, `spotlab-run` sha256, every probe); `plan --stage main --sizing` refuses any mismatch. The ledger re-joins meta by planner key and drops sizing probes outside the main plan.
- **Tractability levers:** `ff_rebill` plans one failure-free run per serving-equivalent group and re-bills siblings (spot fraction, policy) in `analysis/ff_rebill.py`; `policy_scope` runs the full policy axis only at headline cells; reduction kinds `keep_first = "headroom"`, `fix = "variant"`, `drop_types`, `fix_policies`.
- **Frontier stage:** a `[frontier]` table adds a load-sweep stage that gives each retained fleet and policy a load curve (`docs/design/frontier.md`). It is the headline view (owner, Dec 6).
- **Deferred:** the failure-free shape screen (`shape_screen` accepts only `enabled = false`; the selection-bias analysis and prune-safety certificate are in the design's Appendix A).
- **Other axes:** speculation (`[search.<role>] spec = ["off", "mtp-1", …]`, searched only where the model and coverage support it; acceptance is a sensitivity under `[speculation]`), migration-policy parameters, flow sharing and `handoff_protocol` as `[network]` axes.

**Budget rule (pre-declared):** Σ runs horizon × measured seconds per simulated hour ≤ budget (sizing included). If it does not fit, the candidate set is reduced by static rules declared **before any failure result**. Horizons and replication counts are never cut below §6.3's thresholds; points that miss them use §6.4 and are labeled.

---

## 11. Repository, patches and build

### 11.1 Layout

```
networks_project/              fork of doublewordai/inference-lab (remote `upstream`)
├── src/ …                     IL engine; SpotLab patches marked `// SPOTLAB: patch n`
├── spotlab-core/              core types and traits, environment components, workload sources, provider
├── spotlab/                   driver (src/driver/, build/ by concern), policies, AisimPricer, ff mode
│   └── src/bin/               spotlab-run (run.v2; `--mode ff` = failure-free consistency runner), spotlab-refstats
├── tools/                     Python: adapters/, env/, coverage/, planner/ (plan/ package, search3, sizing),
│                              validation/, aisim_probe/compile_spec.py, archive/ (one-off tooling, README index)
├── analysis/                  ledger, estimators, regret/Pareto/robustness, figures
├── experiments/               experiment specs (examples/ includes smoke_e2e.toml)
├── docs/                      schemas.md, dev.md, design/
├── data/                      gitignored, in the main checkout
└── arch.md
```

**Build** (`docs/dev.md`): only through `tools/cargo_shared.sh` (per-worktree `target-sim/`, shared sccache, `--profile sim`); binaries land in `<checkout>/bin/`.

- Root workspace `members = ["spotlab", "spotlab-core"]`, `default-members = ["."]`, `exclude = ["third_party", "tools/archive/aisim_probe"]`.
- aisim-core is an optional path dependency (feature `aisim`, default on) at an absolute path into the main checkout. **Never enable `aisim-core/jemalloc`:** IL's `jemalloc` feature already declares the `#[global_allocator]`.

### 11.2 Patches

| # | Patch | Status |
|---|---|---|
| 1 | `deliver_drained` sets `first_token_time` only on the first hand-off delivery; a P/D request whose hand-off never completed forgets its undelivered output | done |
| 2 | `StepPricer` hook (§8.5) | done |
| 2b | Per-rank `RankBatch` for DP-attention | done |
| 3 | `add_worker_at(pool, Placement, ready_at)` + `join_worker_at(id, t)` | done |
| 4 | Driver flows: `Owner::External`, `submit_flow`, `cancel_flow`, flow completions, external endpoints, per-protocol NIC sub-caps, `set_edge_capacity` | done |
| 5 | `Engine::take_unstarted(pool, worker)` (decode pools return none) | done |
| 6 | `Engine::memory()` accessor | done |
| 7 | Flow classes, deadlines and sharing modes (§8.6) | done |
| 8 | Decode migration (§8.4), `evict_request`, `sequence_transfer_bytes`, amendment A1 | done |
| 9 | Multi-instance replicas + PP (§8.8): stage-event pipelined worker (since the convergence, the `Timeline::Stages` case of the one `BatchPipe` executor), per-stage layer ownership and KV layouts, layered NIXL hand-off and PP→PP KV transport, deferred kills, per-pass tables | done |
| 10 | `cancel_request(id)` anywhere in IL, releasing KV (`CancelOutcome::{Removed, Deferred}`) | done |
| 11 | `StepOutcome.committed` per committed pass (TPOT, max gap, T_gap) | done |
| 12 | Resume after preemption recomputes prompt + output and samples in the same pass (vLLM 0.32) | done |
| 13 | Per-boundary evictable state checkpoints in the prefix cache (DeepSeek-V4 sliding-window and compressor state, as vLLM's hybrid allocator) | done |
| 14 | `Topology::from_disagg_per_pool`: a scheduler config per P/D pool | done |
| 15 | P/D hand-offs over the NICs (`handoff_flow_cap`, `StepOutcome.handoffs`) | done |
| 16 | Speculative decoding under a pricer (§8.5) | done |
| 17 | Read-only observer accessors (`docs/design/outputs.md` §8): `Engine::worker_gauges`, `Engine::flow_class_stats_at` / `Flows::class_stats_at` (no drain), `WorkerEvent::Removed.preemptions`. Consumed only by the driver's run-outputs observer (`spotlab/src/driver/observe.rs`, written after each clock step, never read by the simulation); overhead measured by `tools/bench/outputs_overhead.py` | done |
| 18 | NIC token buckets in IL `Flows`: lazy credits, depletion/resume events, and bucket-aware admission and completion projections (pricing-providers.md §C3, R2a). | IL only, R6 wiring pending |
| A1 | AISim: public `iteration_dispatch()` / `IterationDispatch`, `mixed_ops_supported()`, `nextn()` (`patches/aisim-A1.patch`) | done |
| A4 | AISim: MLA mixed-pass routing by op variant, vLLM per-row partition and module-head fix, from the context-parallelism groundwork (`patches/aisim-A4.patch`, applied by `tools/fetch_aisim.sh`; `docs/design/cp_a4_impact.md`). Its routing part applies to every MLA spec | done |

IL also gained `[scheduler] admission` (§8.3) and `handoff_bytes` (§8.4) options. The run manifest's `il_patches` lists the patches the driver records.

### 11.3 Build order

| Step | Work | Status |
|---|---|---|
| 0 | Coverage report and pricer micro-benchmark | done |
| 1 | Patches 1, 2, 3, 6, A1; `AisimPricer`; failure-free consistency check | done |
| 2 | Patch 5; driver, clock loop, buffer, windows, recorders; provider model and billing tests | done |
| 3 | Patch 4, weight loading, NIC model; environment components; workload adapters and composition; event-conditioned harness | done |
| 4 | Policies; enumerator and feasibility; sweep runner with budget rule | done |
| 6.6 | Multi-instance replicas and PP (§8.8): membership, stage-event timing, sync and async runners, P/D transport, recovery options, big models, planner axis | done |
| 5 | Estimators, regret/Pareto/CVaR, robustness, F1–F7 | done |
| — | *cut-line: below is T2* | |
| 6 | Patches 2b, 7, 8, 15, 16; `migrate_all`; search v3 | done |
| 6.5 | Simplification and review pass: (a) one-off tooling to `tools/archive/`, `spotlab-ff` folded into `spotlab-run --mode ff`, deprecated `weight_source_gbps` alias dropped, `driver/build` and `tools/planner/plan` split by concern; (b) independent review of the merged batch; (c) this document condensed | (a), (c) done |
| 7 | Remaining T2: stratified windows; Hawkes / renewal / bootstrap environments; workload resampling and rate modulation; `compact`; wiring NIC token buckets into the driver; early notice signal; multi-zone placement beyond MZ0 + C1 (designed; deferred, owner Dec 7); S2; S3; other victim mappings; availability coupling; reservations and commitments; terms-only GCP / Azure / Nebius providers (designed; deferred, owner Dec 7). **Not approved:** an age-dependent hazard. SpotServe-style re-sharding is built (§8.8) | T2 |
| 9 | README rewrite (end of project): what SpotLab is, architecture sketch, quick start (build via `tools/cargo_shared.sh`, data, plan/run/report), course report and key results, validation status, attribution to Inference Lab, AISim and the data sources, upstream licenses | CORE (final) |

---

## 12. Data and experiment catalog (current choices)

### 12.1 Workloads

- **Mooncake FAST'25** (`kvcache-ai/Mooncake`, `FAST25-release/traces/`): request form, `hash_ids` at 512-token blocks (hit rates are lower bounds); conversation 12,031 and tool&agent 23,608 requests over 0.98 h each; max input 126,195. **Open-loop workload A**, spliced with a fresh namespace per copy (results are conditional on that hour; sensitivity: shared system-prompt namespace).
- **SemiAnalysis AgentX** (HF `semianalysisai/cc-traces-weka-062126`, sha `23f152f6`, Apache-2.0): 393 Claude Code sessions, 98,827 requests (56,798 main turns, 42,029 subagent requests), `hash_ids` at 64-token blocks with **session-local ids**. Spawn/join edges are inferred as AISim's `agentx` client does; the recorded gap is t_next − (t + api_time). Default `split_idle` at 30 min yields 1,194 sessions (p95 2.67 h). Median main-turn input ~254k tokens, so **AgentX needs ≥ 262k-context models**; at 1M context all requests are kept. **Closed-loop workload B** (Anthropic-model behavior replayed on open models; stated).
- [T2] A long trace with a daily rate cycle.

### 12.2 Eviction data and conversion semantics

- **SkyPilot spot-traces** (`preemption/4-node/aws-08-03-2023`): p3.2xlarge, 5-min node counts for a 4-node target fleet in us-east-1f, us-east-2a and us-west-2c (12.7–17.8 days).
- **SpotServe g4dn** (`elastic-switch/trace/trace_full/g4dn.csv`): 153 add/remove events over 10.8 h, replayed as a capacity cap s · A(t); drops below our live count kill the excess (lowest U).
- **Conversion semantics** (named adapter parameters; replay results reported under both): **R1 (count)** — each lost trace node kills one of our instances (lowest U); **R2 (fraction)** — f = d / m_target, hit iff U < f. Losses in a bin are emitted as separate jittered events (`-indep`) or one event (`-cluster`); R1-indep and R2-cluster bracket clustering. The jittered time is the **kill time**; the notice comes from the provider model. Net counts hide churn, so loss rates are lower bounds. Default files carry no unavailability (`*_unavail-below-target` is a labeled alternative). Outputs: `data/env/`.

### 12.3 Default environment model

- **Regime-switching compound process** with K = 2 regimes (calm / turbulent) and a common shock. Shape: π_T, κ = λ_T/λ_C, τ_T, severity ~ Beta(m_r, c_r). Scale: λ_C, λ_T solved from h = Σ_r π_r λ_r m_r.
- **Fitting:** maximum likelihood on trace counts with Binomial(m_t, f) thinning via the forward algorithm; bins with m_t = 0 are **excised** (the regime clock runs on exposed time only). Only h and low binomial moments of f are well identified, so **h is estimated**, severity is a **pure sweep axis** (fits sit on its floor), and per-AZ shapes (τ_T 12–82 min) and the pooled shape are **sweep points**: shape does not transfer between AZs. Fully-exposed h: 2.3 (us-east-2a), 9.8 (us-west-2c), 19 (us-east-1f) per instance-day.
- **Sweep hazard** is always the model's fully-exposed per-instance hazard, not the trace's per-live-node or replay rate.
- **F2 burstiness axis:** a pre-registered path indexed by B = P(another loss in a reference fleet of 16 within ±120 s | a loss).
- **Per-type hazard:** default equal; sensitivity h·r with r ∈ {1/3, 1, 3} by Spot Advisor bucket order.

### 12.4 Provider: AWS implementation

| Item | Value |
|---|---|
| Billing (Linux) | Per-second from `running`, 60 s minimum; `pending` unbilled |
| Spot interrupted by AWS | No charge within the first hour; per-second after |
| Spot stopped/terminated by us | Per-second |
| Notice | Two-minute interruption notice, best effort; default action terminate; [T2] rebalance recommendation |
| Transfer | Same AZ free; cross-AZ $0.01/GB each way; inter-region EC2/S3 OUT $0.02/GB ($0.01/GB `us-east-1` ↔ `us-east-2`), inbound free; same-region S3 → EC2 free |
| Multi-zone networking (MZ0) | EFA cannot cross AZs or VPCs (cross-AZ falls back to IP at 5 Gbps/flow); reference latency ~1–2 ms RTT cross-AZ, ~12–15 ms `us-east-1` ↔ `us-east-2`, ~50–55 ms `us-east-2` ↔ `us-west-2`, ~60–70 ms `us-east-1` ↔ `us-west-2`; pinned physical AZ IDs `use1-az1..6`, `use2-az1..3`, `usw2-az1..4` |
| Regional offerings (MZ0) | `p5.48xlarge`, `p5en.48xlarge`, `g6e.*`, `g7e.*` verified in `us-east-1`/`us-east-2`/`us-west-2` (`advisor.json`); `p5e.48xlarge` in `us-east-2`/`us-west-2` only; per-AZ offerings require authenticated `describe-instance-type-offerings` (left unpinned) |
| Single-flow limits | 5 Gbps outside a placement group; 10 inside; 25 with ENA Express |
| Burst | "Up to" sizes burst 5–60 min from launch (e.g. g6e.xlarge 2.5 → 20 Gbps); g6e.4xlarge and up sustained |
| p5.48xlarge | 8× H100 80 GB (NVLink); 3,200 Gbps shared by EFA and IP, IP up to 800 Gbps |
| g6e (L40S), g7e (RTX PRO 6000) | PCIe, no NVLink; g7e 1/2/4/8-GPU sizes |
| Prices | On-demand from the public price JSON (us-east-1, 2026-11-24); spot = on-demand × (1 − discount), discount swept 30–80% |

### 12.5 Models, hardware and validation points

- **Op data:** AISim's pinned dataset `ai-dynamo/aisim-data@c231f32b` (vLLM 0.32.0, SGLang 0.5.23, TRT-LLM 1.4.0rc2), used offline via `AISIM_OP_LATENCY_LOCAL`; the AIC `systems/` tables are secondary.
- **Measured ranges** stop at prefill context 16,384 and decode KV 65,535 tokens (batch ≤ 8) on every GPU; beyond that timing is extrapolated and labeled (§13). Long-context tables for DeepSeek-V4-Flash extend to a 524k prefill prefix and 1M decode KV at batch 1.
- **Models in use** (registry `tools/planner/registry.toml`, IL TOMLs in `spotlab/configs/models/`): Llama-3.1-8B and -70B (70B with `bf16`, `fp8dyn` and `fp8` variants), gpt-oss-120b (MoE), Qwen3.5-27B (long context), DeepSeek-V4-Flash-FP8 (MoE, 1M context, one MTP head). Qwen3-235B-A22B-FP8 is a DP-attention validation tuple. **PP models** (`docs/design/pp-big-models.md`): Llama-3.1-405B (`bf16` headline, `fp8dyn` sensitivity; FP8 fits one p5 at PP1, so PP2 there is a capacity choice) and Qwen3-235B-A22B BF16 (TP8 with EP1 or EP8 inside each stage, with a single-node PP1 baseline on p5), plus Llama-3.1-70B on small instances. PP shapes covered: 405B BF16 on g7e.48xlarge PP2, p5 PP2 and g6e.48xlarge PP3; 405B FP8 on g6e.48xlarge and p5 PP2; 70B BF16 on g6e.12xlarge TP4 PP2 and on 1-GPU g6e.2xlarge P ≥ 5; Qwen3-235B on g6e.48xlarge and p5 PP2. These are labeled with a low `measured_frac` where coverage is extrapolated. Coverage: `data/coverage/coverage.md`.
- **Caveats:** IL's DeepSeek-V4 KV per token differs from AISim's and is reconciled per validation run; sliding-window and hybrid models need per-model KV accounting checks; TRT-LLM on PCIe GPUs is avoided.
- **Validation points:** cited published points in `data/coverage/validation_points.json` and `tools/validation/bench/points.json`.

### 12.6 Default sweep ranges and robustness alternatives

- **Hazard:** log-swept 1e-3 to ~30 per instance-day.
- **Spot discount:** 30–80%. **Notice lead:** 120 s nominal (robustness 30 s, 0 s). **Burst duration:** 5–60 min.
- **Lifecycle and network defaults:** `experiments/defaults.toml`, generated from `data/lifecycle/lifecycle_constants.json` (sources and evidence classes there): pending 15 s (6–120), boot 120 s vLLM / 190 s SGLang (30–300), weight source 5–6 GB/s per client on p5/g7e (0.5–12.5), deserialization host cap 4.3 GB/s with 1.1 GB/s per GPU (the calibrated InstantTensor points; range 1–25 GB/s), init by model (35 s for 8B to 200 s for DeepSeek-V4-Flash, warm cache), standby promotion 5 s (0.5–45).
- **Cross-pool correlation ρ:** 0 to its maximum at fixed h. **Unavailability:** fitted where evidence exists, else swept.
- **Robustness alternatives (F7):** victim `fraction` vs. `count`; refund on vs. off; notice 120 / 30 / 0 s; availability always vs. windowed; ρ = 0 vs. max.
- **Stress regime (F4):** a large dense model on PCIe GPUs with top-percentile prompts, notice lead swept down from 120 s.

---

## 13. Known limitations

- Interruption hazard and correlation for current GPUs are unknown, so results are regime maps, not predictions. Replay case studies use 2023 V100 and g4dn histories.
- Workload B is recorded behavior from a different model family; think gaps do not react to our latencies beyond the closed-loop delay.
- Prefix hit rates are lower bounds where trace blocks exceed KV blocks; session-local ids remove cross-session sharing.
- Timing is consistency-checked against AISim; independent validation covers only the published points used.
- **Long-context timing is extrapolated** beyond AISim's measured ranges (§12.5): Mooncake's tail and essentially all of AgentX. Results are labeled, with a long-context sensitivity.
- Speculative-decoding timing has no nextn > 0 silicon data (§8.5).
- Max-min fairness is optimistic relative to real transport (sensitivity run); `weighted` / `strict_priority` sharing is idealized on AWS.
- Price-taker assumption: our launches do not affect pool capacity; spot prices are constant at a swept discount.
- Storage, registry and object-store request costs are excluded.
- One zone. Multi-zone placement (whole replicas per zone; region-level correlation and availability) is designed (`docs/design/env-spothedge.md`, `docs/design/multizone.md`); only its first packages are built (MZ0 transfer terms and C1 run.v3 config, identity and a pure placement resolver), and the rest is deferred (owner, Dec 7). Fleets are static.
- **Pipeline parallelism (pp.md §9):**
  - No real-hardware PP measurement exists. The stage-event gate and the pass replay check the implementation against vLLM's rules under shared assumptions; they are not independent accuracy checks.
  - The pass replay covers one fixed-width sync V1 replica in failure-free runs. It refuses async V2 runs, re-formed replicas and width changes. Failures are checked by scripted ladder cases, not by replay.
  - Not modelled: the receive-side all-gather on each hop, sampling and CPU overheads, async scheduling's lookahead on a P' = 1 restart, and a colocated head-node loss. Hops are priced at the catalog link rate (the sustained rate once burst credit is gone); activations are not network flows.
  - Recovery option (b), `pp_spotserve`, is a research-labelled policy with a serialized cutover (a pessimistic outage sensitivity); its round-3 fixes are merged (Dec 6). The migration, hybrid and overprovision-fallback policies accept PP roles since the convergence but are untested there.
  - Every shape serves the model's full `max_seq_len`; there are no reduced-context variants. Same-market PP groups only. Wide EP and CP are not combined with PP.
  - FP8 PP results (405B `fp8dyn`) are a sensitivity, reported apart from BF16.

---

## 14. History

Revision 1 (October) was the course proposal's architecture. Revisions 2–4 followed adversarial reviews (modeling soundness, source verification, internal consistency): they replaced roofline with calibrated AISim timing, made long-horizon direct simulation primary with a rigorous first-order estimator for low hazard, added the closed-loop agentic workload with idle-gap and abandonment rules, brought MoE and EP into scope, and made workloads, environment and provider terms pluggable behind contracts (rev 4). Rev 4.1–4.6 recorded the build: step-0 coverage (pinned AISim dataset; PP not needed), the data adapters and environment fit, patches 1–6, 10–12 and A1 with `AisimPricer` verified bit-exact, the first failure-free validation, and the switch to vLLM ≥ 0.19 full-sequence admission after which the failure-free check agrees with AISim replay within ±0.15% on every aggregate. Later waves merged the driver, policies, planner and analysis pipeline, per-role P/D engines, NIC hand-offs (patch 15), DP-attention (2b), state checkpoints (13), flow sharing (7), decode migration (8), speculative decoding (16) and search v3; step 6.5 then archived one-off tooling, folded `spotlab-ff` into `spotlab-run --mode ff`, dropped deprecated config aliases, split the largest modules and condensed this document.

**December 4–6** added the biggest block since search v3. Multi-instance replicas and pipeline parallelism went in end to end (§8.8): replica membership, stage-event timing, the sync V1 and async V2 runners, NIXL hand-off from a PP prefill, PP→PP KV transport, and the three recovery options (vLLM restart, shrink-and-restore, and a SpotServe-style re-shard that is still being fixed), with a configurable detection delay and per-pass tables. The same days brought 405B and Qwen3-235B enablement, and a gate that compared the legacy path with vLLM and led to four legacy fixes (partial-block prefix publication, hashed output blocks, the long-prefill threshold for a lone request, the prompt−1 hit cap), after which the PP1 byte-identity reference was recaptured. Cleanup rounds (waves R, P, X and M, plus follow-ups) deduplicated helpers and made seams for multi-instance replicas and other clouds. The availability model (trace-fitted launch windows with a bracket, and overprovision-and-fallback recovery obligations), frontier mode and the run-outputs layer (v1 tables, v2 for PP roles) were built. The run.v3 identity (ID0, commit `0207e9c`) and the first pricing steps (trace pricing, price-start selection, NIC token-bucket events in IL) landed, along with the groundwork for context parallelism (an AISim patch A4 for MLA, Kimi artifacts and per-row CP pricing). Owner decisions in the period: the load frontier is the headline view (Dec 6); recovery strategies are compared options; multi-zone placement is wanted; KV tiers and peer weight loading are dropped; an age-dependent hazard is not approved; the rest of context parallelism is parked. The full log is in git history.

**December 7:** the convergence refactor (`docs/design/convergence.md`, merged to main as `d29cf8a`) replaced the separate single-instance and PP paths with one replica runtime, one batch executor, one loss pipeline, replica-keyed policies and `outputs.v3`. The finishing merges that followed bounded the time series of drained runs, fixed the post-convergence recovery findings (staged replacements load before the cutover, the starting and standby gauges, the terminal `retired` state, policy drain rows, a drained packed neighbour repaired with its instance's kill) and the review of those fixes (per-plan load records, hidden staged-seat masking, retirement cancels staged loads, retired replicas outside role-wide plans), and performance round 1 (per-item quick-gate measurements, each vs its own base (ff_q / lh_q Ir): R1-0 −5.8/−5.2%, R1-1 −12.5/−15.0%, R1-3 −5.9/−1.2%, R1-K −16.8/−24.0%, R1-2 −7.4/−11.1%; the combined effect was not measured (the survey's §3.3 estimate is ~1.7–2x for f1f2-style runs); `docs/design/perf-survey-r2.md`; outputs unchanged). With that the simulator is done; the final gate passed (HANDOFF §1).
