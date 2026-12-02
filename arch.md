# SpotLab architecture

Working name: **SpotLab**. A CPU-only, trace-driven simulator for the economics of serving LLMs on preemptible (spot) instances, including recovery and network contention. It is a fork of [Doubleword Inference Lab](https://github.com/doublewordai/inference-lab) (IL), with calibrated timing reused from [NVIDIA AISim](https://github.com/ai-dynamo/aisim).

**Revision 4.1.** Revision 4 was a full rewrite after three independent reviews (internal consistency, fact-check against source and primary docs, modeling soundness) and four scope decisions:

1. MoE models are in scope, with EP searched.
2. Datasets are swappable inputs, not architecture.
3. Eviction, victim and availability models are pluggable.
4. Provider economics (billing, pricing, notice, transfer, capacity) are a pluggable provider model.

§14 logs the changes.

**Structure of this document:**

- §1–§11: the architecture. Interfaces, contracts, estimator correctness and runtime design. No specific dataset or provider appears there as a design dependency.
- §12 (data and experiment catalog): the concrete datasets, default model implementations, provider facts and sweep ranges we currently plan to use. Changing anything in §12 must never require an architectural change.

## Legend

| Tag | Meaning |
|---|---|
| **[CORE]** | Needed for the course report (Dec 4–11, 2026); ordered by the build order in §11.3 |
| **[T2]** | If time allows before the report |
| **[T3]** | After the course |
| **[DEFER]** | Decision deferred to a named decision point (§8.8) |
| **[UP]** | Exists upstream in IL at the pinned commit |
| **[PATCH n]** | Requires IL patch n (§11.2) |
| **[AIS]** | Reused from AISim / AIConfigurator (AIC) |

Pinned upstreams:

| Project | Commit | License |
|---|---|---|
| Inference Lab | `b4782585a9e3c416b391f563d8f789e7d927d928` (fork base) | MIT |
| AISim | `8d4c500a1c618b0259ab494a07ee4ae4a47b758b`. The Rust crate is an optional Cargo git dependency; the Python SDK at the same commit compiles timing specs. | Apache-2.0 (one bundled DeepSeek config file is MIT) |
| AIConfigurator | `6cd6f9686ab7de6e8fb28171d6e350ee0aa4ed39`. Uses `systems/`: 99 MB; 736 parquet files among 1,243 total; parquet not in Git LFS. | Apache-2.0 |

## Glossary

| Term | Meaning |
|---|---|
| Pool | A capacity pool that a provider reclaims from: instance type × zone × market |
| Hazard h | Long-run rate of provider-initiated losses per standing instance of ours in a pool (per instance-day). Every environment configuration reports it. |
| Victim mapping | Maps a pool event plus our current fleet to which of our instances are warned and killed |
| Notice | The warning a provider gives before reclaiming (lead time, earlier signals, action at the deadline) |
| Stall | An inter-token gap larger than the pre-registered max-gap bound g |
| L | Pre-registered per-request requirement vector (TTFT_max, TPOT_max, g). TTFT_max may scale with input length. |
| T_abandon, T_gap | Pre-registered timeout thresholds (§7.2), T_gap > g |
| T_sess_max | Pre-registered bound after t_end by which turns of counted sessions must be served (§7.1) |
| Q(L) | Fraction of counted units (§7.1) that are SLO-satisfying. Open-loop: the request completes and satisfies L. Closed-loop: see §7.1. |
| Unit | Request (open-loop workload) or session (closed-loop workload); see §7.1 |
| CRN | Common random numbers: the same random draws are shared across compared configurations |
| t_warm, t_end | Start and end of the costed window (§6.2) |

---

## 0. Changes from the proposal

The October proposal promised:

- arbitrary heterogeneous sharding across providers;
- a model DAG with roofline costs;
- a custom simulator;
- beam search with layer-boundary refinement and dominance pruning.

This project narrows that deliberately, following course feedback:

| Proposal | This project | Why |
|---|---|---|
| Multi-provider, per-layer heterogeneous accelerators | **One provider per experiment**, with provider policies pluggable (§5.3). One zone (T2: two zones). Hardware may differ **between** prefill and decode, not within a role. | Typical deployments; provider terms become a sensitivity axis rather than a scheduling problem |
| Roofline on a model DAG | Calibrated AISim operator timing (measured "silicon" data) | Roofline estimates are not credible for absolute economic claims |
| Custom simulator | Fork of a tested simulator plus a calibrated timing hook | Reuse; IL's kill/replay semantics were verified at source level (one fix needed, patch 1) |
| Beam search plus dominance pruning | Exhaustive enumeration of legal configurations, a **failure-aware vs. failure-agnostic regret** analysis, and a T2 multi-fidelity screen with a measured search gap | The research question is whether failure-awareness changes the decision |
| Objective: $/delivered token under constraints | $/SLO-satisfying unit under a completion constraint, plus families of Pareto fronts | Avoids an arbitrary scalar objective |

**Unchanged from the proposal:** the cost-per-useful-output objective (replays excluded), billing rules, correlated interruptions, standby capacity.

**Kept but moved to T2:**

- migration vs. recomputation within the warning window;
- contention between recovery evacuation and inference traffic;
- contention between peer weight loading and handoffs.

**In CORE the network claims are limited to:**

- warned P/D handoffs competing with normal handoffs;
- contention among concurrent replacement weight loads (shared NIC and weight-source capacity) and its effect on recovery time;
- NIC-tier effects on recovery.

---

## 1. Scope

**In scope:**

- **One provider per experiment, one zone.** Provider policy is a pluggable model (§5.3).
- **Instance shapes:** 1-GPU and multi-GPU (2/4/8-GPU) instances, as offered by the provider catalog.
- **Deployments:** prefill/decode (P/D) disaggregation or aggregated. Each role has its own instance type, TP, EP, replica count, market mix (spot/on-demand), standby count and recovery policy.
- **Models:** dense and **MoE** models. For MoE, EP is a searched dimension within an instance (§8.7). The model is **fixed per experiment** (not searched), and the context policy uses that model's maximum context.
- **CORE replica placement:** every replica fits within one instance.
- **Workloads:** open-loop request workloads and closed-loop session (agentic) workloads, through generic adapters (§5.1).
- **Environment:** pluggable eviction processes (trace replay and fitted models), victim mappings and availability models (§5.2).
- **Mechanisms:** notices and kills, replay, P/D handoffs under notice, and replacement weight loading on a shared flow network.
- **Analysis:** regret analysis between failure-agnostic and failure-aware choices, and robustness across environment and provider variants.

**Deferred decision (§8.8):** multi-instance replicas, which enable PP and wide (cross-node) EP.

**Out of scope:**

- Different hardware inside one role.
- Per-layer heterogeneous sharding.
- Packet-level simulation.
- Attention/FFN disaggregation.
- MoE-specific research mechanisms (expert placement, load balancing).
- Scheduling across providers.
- Drafters on separate hardware.

---

## 2. Design principles

1. **Inputs are swappable data behind generic schemas.**
   - Workload traces, eviction timelines, instance catalogs, prices and models enter through adapters into generic schemas (§5).
   - The architecture never depends on which dataset is used.
   - Dataset quirks (context length vs. model limit, prefix block size, missing fields) are handled by **configurable, generic policies** applied identically to every compared configuration.
2. **Models of the world are pluggable components with contracts.**
   - The following are trait implementations selected per experiment:
     - eviction process;
     - victim mapping;
     - capacity availability;
     - provider notice, billing, pricing, transfer and capacity terms;
     - timing model.
   - Defaults live in §12.
   - Each trait states a **contract**: determinism, exogeneity, which CRN keys it uses, and the diagnostics it must report.
   - Implementations declare capabilities; the estimator and the robustness analysis rely only on declared capabilities.
3. **Cost emerges from simulated timelines.**
   - The simulator records per-instance timelines and per-unit outcomes.
   - Provider billing is a pure function of the timelines.
   - No cost is computed as "baseline + penalty", except the explicitly labeled first-order estimator (§6.4).
4. **Sensitivity is a first-class experiment axis.** The run planner sweeps implementations and parameters of every pluggable component exactly as it sweeps hardware and policies.

---

## 3. Report figures (pre-registered)

Every CORE component must feed one of these figures. Workloads are named by role (open-loop A, closed-loop B), not by dataset.

| # | Figure | Feeds on |
|---|---|---|
| F1 | **Break-even map.** Cost per SLO-satisfying unit vs. per-instance hazard (log-swept), one curve per spot fraction / standby / policy, with the all-on-demand line. Shaded: the share of cost refunded under the provider's refund rule. | §6, §7, policies |
| F2 | **Regret of the failure-agnostic choice** (§7.3) vs. hazard and burstiness at matched hazard, plus Pareto fronts at two hazards | enumerator, §6, §7 |
| F3 | **Event severity and the network.** Marginal cost, TTFT/max-gap impact and recovery duration per event, vs. victim count k × NIC tier × weight-source throughput (and standby weights resident vs. not) × workload role | event-conditioned runs (§6.4), flows |
| F4 | **Policy comparison.** Drain vs. Replay vs. Overprovision+on-demand fallback (T2: per-request migrate/recompute hybrid) across regimes, including a stress regime where drain fails (§12.6) | policies |
| F5 | **Validation.** Invariants; AISim consistency; independent benchmark points; agreement of the first-order estimator with direct simulation in the overlap band (the gap measures timing interaction) | §9 |
| F6 | **Real-history case studies.** Candidates under replayed eviction traces, plus a held-out predictive check of the fitted default environment model | §5.2, §12.2–12.3 |
| F7 | **Robustness.** Whether F2's decision and regret sign hold across alternative victim mappings, notice lengths, refund rules and availability models | §5.2, §5.3, §7.4 |

---

## 4. End-to-end pipeline

```mermaid
flowchart LR
  classDef input fill:#eef,stroke:#557
  classDef core fill:#dfd,stroke:#393
  classDef t2 fill:#ffd,stroke:#aa3
  classDef t3 fill:#fdd,stroke:#a55,stroke-dasharray: 4 3
  classDef ais fill:#fde,stroke:#a36
  classDef out fill:#eee,stroke:#555

  subgraph IN[Input data, swappable]
    I1[Workload traces<br/>request or session form]:::input
    I2[Eviction and availability traces]:::input
    I3[Provider data<br/>catalog, prices, terms]:::input
    I4[Model specs]:::input
    I5[AIC silicon tables]:::input
    I6[Experiment spec<br/>space, component choices, regimes,<br/>seeds, SLO vectors, run modes]:::input
    I7[Published benchmarks<br/>validation only]:::input
  end

  subgraph PREP[Offline preparation]
    WAD[Workload adapters<br/>to generic schema + context policy]:::core
    EAD[Eviction adapters<br/>to pool-event schema]:::core
    FIT[Environment model fitting]:::core
    P3[Timing compiler + coverage]:::core
    P4[Enumerator + static feasibility]:::core
    PLAN[Run planner<br/>candidate x components x regime x seed x mode]:::core
  end

  subgraph COMP[Pluggable components]
    WS[Workload sources<br/>open-loop or closed-loop]:::core
    ENV[Environment<br/>eviction process, victim mapping, availability]:::core
    PROV[Provider model<br/>pricing, billing, notice, transfer, capacity]:::core
  end

  RT[Simulation runtime, one run<br/>SpotLab driver + IL engine + pricer + flows + policies<br/>modes: failure-free, long-horizon, event-conditioned,<br/>stratified windows T2]:::core

  subgraph EVAL[Evaluation]
    EST[Estimators<br/>direct long-run, first-order, stratified T2]:::core
    PAR[Regret, Pareto, CVaR, robustness<br/>selection vs held-out seeds]:::core
    VAL[Validation]:::core
    MF[Multi-fidelity search]:::t2
    BO[Bayesian or successive halving]:::t3
  end

  AREF[AISim native replay<br/>consistency reference]:::ais

  subgraph OUT[Output artifacts]
    O1[Raw run artifacts]:::out
    O2[Ledger]:::out
    O3[Figures F1-F4, F6, F7]:::out
    O4[Validation report F5]:::out
  end

  I1 --> WAD --> WS
  I2 --> EAD --> ENV
  EAD --> FIT --> ENV
  I3 --> PROV
  I3 --> P4
  I4 --> P3
  I4 --> P4
  I5 --> P3
  P3 -->|coverage gates tuples| P4
  P3 -->|compiled specs| RT
  I6 --> P4
  I6 --> PLAN
  P4 --> PLAN
  PLAN --> RT
  WS -->|arrivals and releases| RT
  RT -->|completions, closed loop| WS
  ENV -->|pool events| RT
  PROV --> RT
  RT --> O1
  O1 --> EST
  EST --> O2
  O2 -.->|runtime infeasibility| PLAN
  O2 --> PAR
  PAR --> O3
  O1 --> VAL
  O2 --> VAL
  AREF --> VAL
  I7 --> VAL
  VAL --> O4
  VAL -->|held-out predictive check| O3
  O2 -.-> MF
  MF -.-> PLAN
  O2 -.-> BO
  BO -.-> PLAN
```

Colors: green CORE, yellow T2, red dashed T3, pink AISim, blue inputs, grey outputs. Dashed edges are optional feedback.

### 4.1 Input data (generic categories)

| ID | Category | Enters through | Current choices |
|---|---|---|---|
| I1 | Workload traces: request form (arrival, input/output lengths, prefix-block identities at any block size) or session form (requests plus per-thread ordering, recorded gaps, sub-thread start times) | Workload adapters (§5.1) | §12.1 |
| I2 | Eviction / availability traces (pool counts or events over time) | Eviction adapters (§5.2) | §12.2 |
| I3 | Provider data: instance catalog (GPUs, HBM, intra-node fabric, NIC capacities by protocol, burst terms), prices, billing/notice/transfer/capacity terms | Provider model (§5.3) | §12.4 |
| I4 | Model architecture (layers, heads, KV layout, MoE experts, weight bytes, max context) plus the AISim model id | IL model TOML + AISim | §12.5 |
| I5 | AIC silicon operator tables (read at runtime by compiled AISim engines) | Timing compiler | AIC `systems/` |
| I6 | Experiment spec (TOML): search space, component implementations and parameters, hazard/shape grid, seeds (selection vs. held-out), **pre-registered** SLO vectors and completion constraint, windows, run modes, budget | Planner | per experiment |
| I7 | Published throughput/latency points with error bars, for **independent validation only** | Validation | §12.5 |

### 4.2 Preparation stages

| Stage | What | Output | Tier |
|---|---|---|---|
| Workload adapters | Convert a dataset into the generic request or session schema. Apply the configured **context policy** (§5.1) and **re-blocking** of prefix identities to the engine's KV block size. Report the fraction of work removed or altered. | adapter output + `workload_report.json` | [CORE] |
| Eviction adapters | Convert traces into the pool-event schema under **explicit, named conversion semantics** (§5.2). | pool-event files | [CORE] |
| Environment fitting | Fit the default environment model's parameters (§12.3). | `env_fit.json` | [CORE] |
| P3 Timing compiler + coverage | Run the AISim Python SDK once per key `(model, gpu, backend, backend_version, precision/quant, TP, EP, kv_block_size, worker_type, database_mode, nextn)`. Clear the absolute `systems_path` so the data directory is supplied at runtime. Write `coverage.json`: provenance (silicon vs. analytical), supported batch/context range, dispatch kind and mixed-ops support. The last two are recorded by a spotlab Rust step that loads each compiled spec with `from_spec_bytes`, because the Python SDK cannot call the Rust method. They need AISim patch A1 or a replicated derivation (§11.2). **Runs first** (§11.3 step 0). | `timing/<key>.bin`, `coverage.json` | [CORE] [AIS] |
| P4 Enumerator + static feasibility | §10.1 | `candidates.parquet` | [CORE] |
| Run planner | Expands candidates × component choices × regimes × seeds × run modes under the declared budget rule (§10.2) | run list | [CORE] |

### 4.3 Output artifacts

| ID | Artifact | Contents |
|---|---|---|
| O1 | Raw run directory | `docs/schemas.md` §6: `manifest.json`, `summary.json` (always), `instances.jsonl`, `instance_events.jsonl` (always), and opt-in `requests` / `sessions` / `flows` as `.jsonl.zst`. Parquet is produced by `analysis/`. The field list below is indicative. |
| O2 | Ledger | One row per (candidate, component choice, regime, seed, run mode). Columns: costed-window cost and itemized bill, units counted, $/SLO-unit, secondary units, Q, work-weighted completion, latency quantiles, refunded share, realized hazard, and for event-conditioned runs ΔC_k and Δ stall by victim count k. Status: `ok` / `infeasible(reason)` (failure-free runs only, §10.1) / `error`. |
| O3 | Figures F1–F4, F6, F7 | §3 |
| O4 | Validation report F5 | §9 |

O1 fields:

- **`requests.parquet`:** unit id, arrival/release time, attempts, TTFT, TPOT, max inter-token gap, stall count, E2E, status (`completed`/`timed_out`/`censored`), delivered unique tokens, per-attempt cached tokens, recovery history.
- **`sessions.parquet`** (closed-loop): session id, start, turns released/completed, status (`completed`/`abandoned`/`censored`), makespan.
- **`instances.parquet`:** lifecycle timeline, billable intervals by category, termination initiator, market, zone, role, slot key, age at kill.
- **`flows.parquet`:** class, bytes, endpoints, start/end, cancelled, deadline met [T2].
- **`instance_events.jsonl`.**
- **`manifest.json`:** commits, config hash, every component's implementation name, parameters and seed, timing keys, router, AIC data hash, wall time.

---

## 5. Pluggable components and contracts

### 5.1 Workload sources

**Generic schemas:**

- **Request form:** arrival, input length, output length, prefix-block identities with their block size.
- **Session form:**
  - threads of requests;
  - per-request recorded arrival, recorded service time, recorded gap to its predecessor(s);
  - sub-thread (e.g. subagent) start times and durations.
  - Spawn/join dependencies are **inferred by the adapter** when the dataset lacks them, and the inference rule is named in the manifest.

**Source types:**

| Type | Contract | Tier |
|---|---|---|
| Open-loop source (`EventStream`) | Exogenous. Output is a pure function of (spec, seed). | [CORE] |
| Closed-loop source (`SessionSource`, a separate trait) | Session identities, start times and namespaces are keyed by `(seed, session_index)` with a counter-based RNG, so they are identical across candidates. Release times depend on simulated completions via `notify`. | [CORE] |

**Composition operators** (any source):

| Operator | What | Tier |
|---|---|---|
| Replay | As recorded | [CORE] |
| Splice | Concatenate copies with shifted timestamps, a **fresh prefix namespace per copy**, and a randomized start offset | [CORE] |
| Session composition | Session starts from an arrival process; sessions drawn with replacement, each with a fresh namespace | [CORE] |
| Resample | Group requests by shared prefix chains and resample groups with a fitted arrival process | [T2] |
| Rate modulation | Time-warp to a daily rate shape | [T2] |

**Generic policies** (configured per experiment, applied identically to all candidates, effects reported):

- **Context policy**, for units whose input plus output exceeds the model's maximum context:
  - `filter_requests` (open-loop only): drop the request.
  - `truncate_sessions`: a session ends before its first over-limit request.
  - `keep_fitting_sessions`: keep only sessions that fit entirely.
  - [T2] `compact`: reset context to a retained prefix plus a summary, under a sub-namespace.

  The policy is applied **in the adapter**, before simulation. It therefore defines the workload: it is not an SLO failure and is identical across candidates. Contexts outside the timing coverage range (`coverage.json`) exclude that tuple for that workload; they are never extrapolated.
- **Re-blocking:** prefix identities of block size b_in are split or merged to the engine KV block size b_kv (from the compiled backend). A partial final block is capped at the input length. If b_in > b_kv, hit rates are lower bounds.
- **Closed-loop release rule:**
  - A request's release time = max over its predecessors of (simulated completion + recorded gap).
  - The recorded gap is defined by the adapter and named in the manifest.
  - Negative recorded gaps mean the request was concurrent: it is released at its predecessor's simulated release + its recorded offset.
  - Very long gaps are handled by the idle-gap policy below.
  - If subagents are simulated explicitly, their wall-clock time is removed from the parent's following gap.
- **Idle-gap policy** (applied in the adapter, identical across candidates). A recorded gap longer than G_idle (pre-registered; default 30 min) either:
  - splits the session there into independent sessions (`split_idle`, default); or
  - is capped at G_idle (`cap_idle`).

  The number of affected gaps and the share of recorded wall time removed are reported.
- **Session arrival calibration:** session start rate λ_s is set so that the offered token rate equals a pre-registered utilization u of a failure-free reference configuration. λ_s is identical across candidates.

### 5.2 Environment

**Pool-event schema:** `event_id`, time, pool, severity parameter(s), and optional per-event attributes such as an unavailability duration.

The schema carries **no** notice semantics: notice belongs to the provider model (§5.3).

**Components:**

| Component | Contract | CORE implementations | T2 implementations |
|---|---|---|---|
| **Eviction process** (`EventStream` of pool events) | Exogenous; pure function of (spec, seed); reports its stationary hazard for a reference fleet | trace replay (any adapter semantics); default fitted model (§12.3); Poisson; event-conditioned (k victims at t₀) | Hawkes, renewal, block bootstrap, age-dependent hazard |
| **Victim mapping** | Given a pool event and our live, exposed instances in that pool, returns the victims. Declares its CRN keying. Reports the realized hazard. Exposure starts at `running` (billable); instances already noticed are not re-selected. | `fraction`: hit iff U < f. `count`: d victims, lowest U first. | oldest-first / newest-first, age-dependent `U < f·g(age)` |
| **Availability model** | Decides when a replacement in a pool can launch, and on-demand fallback availability and delay. Draws are keyed per event and per fallback request. | per-event unavailability windows, unioned if overlapping; always-available | coupling between spot and on-demand availability |

**CRN keying** (default implementations):

- U is keyed by `(seed, pool, role, slot_within_role, event_id)`. Standby uses its own role namespace and keeps its key after promotion.
- Slots are assigned in launch order within (pool, role); a replacement takes the lowest free slot.
- Each candidate's marginal distribution is exact. Coupling between candidates degrades after their fleets diverge; measured in §9.
- Slot reuse does not create artificial correlation, because each event has a fresh `event_id`.

**Common shock** (default model):

- Pool p receives market-shock event e iff V_e < ρ_p, with one shared uniform V_e per shock. Pools with lower ρ see a subset of the shocks (maximal-correlation coupling).
- Severity is drawn independently per pool unless the experiment states otherwise.
- With fraction victim mapping: h_p = E_π[λ_p(r) · m_p(r)] + ρ_p · E_π[λ_M(r_M) · m_M(r_M)], where m(r) is the regime-dependent mean severity.
- Each experiment states whether pools share one regime chain or have independent chains.
- Sweeping ρ holds h_p fixed by solving for λ_p. That requires ρ_p ≤ h_p / E_π[λ_M · m_M].

**Exogeneity:** eviction and availability processes never read simulator state. An implementation that intentionally does (e.g. load-coupled evictions) must declare `endogenous = true`, and is then excluded from CRN-based paired comparisons.

### 5.3 Provider model

The provider model is a bundle of components. AWS is one implementation (§12.4).

| Component | Contract |
|---|---|
| **Instance catalog** | Per type: GPUs, HBM, intra-node fabric (NVLink or PCIe), NIC capacities, burst terms, single-flow limits |
| **Pricing** | Price per instance-second by type and market; may be time-varying |
| **Billing rules** | Pure function: (instance timeline, termination initiator, costed window) → itemized bill. Must define granularity, minimums, refund conditions and censoring. |
| **Notice model** | Per provider-initiated loss: lead-time distribution (including zero), optional earlier signal [T2], and the action at the deadline (terminate/stop). Lead draws are keyed by `(seed, event_id, pool, role, slot)`, so they are identical across candidates. |
| **Transfer pricing** | $/byte by path class: same zone, cross-zone, egress |
| **Capacity terms** | Reservations or capacity blocks [T2]; on-demand availability semantics consumed by the availability model |

- Billing for each implementation is validated by hand-computed timelines (§9).
- Termination initiator is `provider` iff the kill originates from the eviction process. Everything else (policy action, scale-down, standby retirement) is `user`.
- Policies **should not** terminate a noticed instance early. If one does, it is billed as user-initiated, which forfeits any provider refund (unit-tested).

### 5.4 Timing model (`StepPricer`)

- IL calls the pricer once per engine step with the batch composition.
- CORE implementations:
  - `AisimPricer`: direct calls into AISim's compiled engine (§8.5).
  - `GridPricer`: interpolates over a grid exported from AISim. **Only** used if linking aisim-core fails or is too slow.
  - IL's roofline: labeled, for bounds only.

### 5.5 Recovery policy

- Policies react to notices, kills and readiness. They act through the driver: drain, kill an IL worker, re-route, launch, promote standby, set resubmission rules.
- **The request buffer owns failed requests;** the policy decides their resubmission.
- Policies see the clock, notice deadlines, request progress, flow estimates and memory. They **do not** see target output lengths or future events. Any oracle upper bound is named `oracle_*`.

### 5.6 Trait signatures

The frozen Rust types and traits, file formats and keyed-randomness functions are specified in **`docs/schemas.md`**. That file is authoritative for names and signatures; this document is authoritative for semantics.

---

## 6. Run modes, accounting and estimators

### 6.1 Run modes

| Mode | Purpose | Tier |
|---|---|---|
| Failure-free | Static feasibility follow-up, runtime infeasibility, failure-agnostic choice | [CORE] |
| Long-horizon | Primary estimator where enough events occur (§6.3) | [CORE] |
| Event-conditioned | Per-event marginal effects (F3) and the first-order estimator (§6.4) | [CORE] |
| Stratified windows | Variance reduction at low hazard (§6.5) | [T2] |

### 6.2 Windows, warm-up, censoring and refunds

- **Costed window = counted-arrival window = [t_warm, t_end).**
  - Simulation continues **unchanged** past t_end: environment, policies, launches and (uncounted) arrivals all continue. It runs until max(t_end + refund horizon, resolution of all counted work).
  - Only accounting is restricted: instance time after t_end is not costed, and units arriving after t_end are not counted.
  - The edge bias is O(drain / (t_end − t_warm)). This requires t_end − t_warm ≫ drain and, for sessions, ≥ 20 × p95 session makespan **after the idle-gap policy**.
- **Warm start.**
  - The fleet starts ready at t = 0. Each initial instance's launch time is set so that it is **not** refund-eligible: age ≥ the provider's refund horizon.
  - The environment is active from t = 0.
  - t_warm ≥ max(provider refund horizon, cache warm-up, p99 recovery time including unavailability windows, p95 session makespan after the idle-gap policy for closed-loop workloads), so the age mix at t_warm reflects real churn.
- **Refund resolution and censoring.**
  - An instance alive at t_end is **censored**: billed for its in-window time with no termination charge and no minimum.
  - Exception: if the provider kills it before t_end + refund horizon (or a kill is already scheduled) while it is still refund-eligible, its in-window time is refunded per the provider's rules.
  - Refund eligibility is evaluated at the kill time, not at the notice.

### 6.3 Long-horizon direct simulation (primary)

- **Consistent, with O(1/T) finite-horizon bias.** Not "exact".
- **Used where both hold:**
  - expected provider-initiated losses of our fleet per replication ≥ 30;
  - the horizon covers ≥ 20 mean regime cycles of the environment model.
- **Replications.** R independent replications per (candidate, environment configuration), split into selection and held-out sets (≥ 10 each).
  - R is increased until the headline CI half-width is ≤ 5%, subject to the budget rule (§10.2).
  - The initial environment regime is drawn from its stationary distribution.
- **CIs** come from replications: t or bootstrap, with the delta method for ratios. Never from within-run i.i.d. formulas.
- [T2] Control variates: realized pool-event count, realized regime-time fractions, and the hit count under keyed draws for a fixed reference slot set (M_W of §6.5). All three are exogenous with known means; our fleet's own loss count is not.

### 6.4 First-order (additive) estimator and event-conditioned runs

- **Purpose:**
  - per-event effects (F3);
  - the estimator at low hazard, where §6.3 is not usable and §6.5 is not built.
- **Correctness:**
  - Exact to first order in the event rate.
  - Interactions between distinct events are O(E_π[λ_r²] · D), where D is the recovery duration. This is not small in turbulent regimes, even at low h.
  - Temporal clustering between events is invisible at first order. F2's burstiness axis therefore uses only §6.3 (or §6.5) points; §6.4 points on it are flagged.
  - Points estimated this way are **labeled first-order**.
- **Procedure:**
  - ΔC_k and Δmetrics_k come from **paired** runs from the same warm state, with and without a k-victim event at t₀ (same seeds). They are costed over [t₀ − H_refund, t₀ + recovery], where H_refund is the provider's refund horizon.
  - t₀ is sampled uniformly over the workload period (≥ 30 values per k).
  - The victim composition by (pool, role) is drawn from the victim mapping given k.
  - Victim ages are drawn from the stationary age distribution implied by the environment model for this fleet, obtained from an **environment-only** simulation of the slot process (no serving). At first order in λ, the refunded share is O(λ · H_refund); it is kept and labeled.
  - The t₀ draws per k and the failure-free seeds are split into selection and held-out halves (≥ 15 t₀ per k each). §7.3 uses these halves as its replications.
- **Combination:**

  Ĉ_first-order = C_failure-free + T · Σ_k r_k · ΔC_k,  with T = t_end − t_warm,

  and r_k = the stationary rate of **shock clusters** whose total victims across pools and roles is k. A shock cluster is all pool events of one common shock, or all events with equal timestamp. r_k comes from the environment model's declared statistics. Metrics combine in the same way through their additive components (counts and sums; ratios are taken after combining).
- **Overlap band.** Where both §6.3 and §6.4 are usable, both are computed. The gap Ĉ_direct − Ĉ_first-order, with a CI, is reported in F5 as the **timing-interaction effect**. It isolates second-order effects only if load-state dependence is already captured by sampling t₀ across the workload period.

### 6.5 Stratified windows [T2]

Only for open-loop workloads and model-based environments (not trace replay, not closed-loop sessions):

1. **Stratification variable.** M_W = the number of (event in [0, W), role, slot < S_max(pool, role)) triples that would be hit under the victim mapping's keyed draws. S_max is the largest concurrent occupancy of the pool by any candidate in the sweep, including standby. M_W is exogenous and shared across candidates.
2. **Weights.** P(M_W = m) is estimated from ≥ 10⁶ environment-only windows from the stationary process. m ≥ m_max is pooled into a tail stratum, and its probability is reported.
3. **Conditional draws.** Draw environment segments covering [−L_b, W + refund horizon) with the regime at −L_b drawn from stationarity, and accept iff M_W = m. Accepted segments are reused for every candidate.
4. **Workload pairing.** Draw i uses workload offset o_i for every stratum.
5. **Accounting.**
   - [−L_b, 0) is burn-in: events apply, nothing is costed.
   - Costed: instance time in [0, W), with refunds resolved per §6.2, and arrivals in [0, W) followed to resolution.
   - L_b ≥ max(refund horizon, p99 recovery time, cache warm-up).
6. **Estimator.**
   - Each additive quantity is estimated as X̄_0 + Σ_{m≥1} P(m)(X̄_m − X̄_0).
   - Ratios are taken of stratified sums. Quantiles weight requests by P(m)/n_m.
   - Variance includes the Monte Carlo error of the weights.
7. **Validation.** Agreement with §6.3 at ≥ 2 environment shapes, including the most persistent one used. Report sensitivity to doubling L_b.

---

## 7. Metrics and statistics

### 7.1 Units and cost metrics

- **$/SLO-unit = C_window / N_SLO.**
- **Open-loop:**
  - Units are requests arriving in [t_warm, t_end), after the context policy.
  - N_SLO = units satisfying L.
- **Closed-loop:**
  - Units are **sessions starting** in [t_warm, t_end), after the context and idle-gap policies (§5.1). All turns of a counted session count, so the **set of counted units** (the denominator of Q) is candidate-independent for a given seed.
  - A counted session is **SLO-satisfying** iff every one of its turns is released, completes by t_end + T_sess_max, and satisfies L. N_SLO counts SLO-satisfying sessions.
  - A turn that times out, is never released because its session was abandoned (§7.2), or is not served by t_end + T_sess_max is a failure.
  - Report $/SLO-turn over turns of counted sessions, $/completed session, and session slowdown (simulated makespan ÷ recorded makespan).
- **Undefined** when N_SLO = 0.
- **Aggregation** across replications is a ratio of sums, never a mean of per-run ratios.
- **Secondary units:** $/completed unit and $/delivered unique output token. Always shown alongside **work-weighted completion** (input + output tokens), so dropping heavy work cannot look cheap.
- **Bills** are itemized as serving, idle, standby, boot/load/init, noticed, refunded, and transfer.
- **Out of scope for cost:** storage, container registry and object-store request costs (stated as a limitation).

### 7.2 Latency metrics

- TTFT, TPOT, E2E, **max inter-token gap** and stall count per request.
- L = (TTFT_max, TPOT_max, g). T_abandon and T_gap (> g) are timeout thresholds. All four are pre-registered in I6.
- **T_abandon** is measured from a request's original arrival to its first token and is not reset by resubmission. A request without a first token by T_abandon is `timed_out`.
- **After the first token,** a gap larger than T_gap marks the request `timed_out`.
- **Abandonment (closed loop):** a timed-out turn abandons its session. No later turn or sub-thread of that session is released, every unreleased turn counts as a failure, and the session status is `abandoned`.
- Latency quantiles are pooled over held-out replications (with §6.5 weights where used).

### 7.3 Selection, regret and risk

- **Objective:** J(c) = $/SLO-unit, subject to Q ≥ q_min (pre-registered).
- **c_A** = argmin J on **failure-free** runs over the selection seeds, with Q evaluated failure-free (failure-agnostic choice).
- **c_F** = argmin J on **selection** replications at the given environment configuration.
- **Regret** = J_held-out(c_A) − J_held-out(c_F), on the same held-out replications. Report:
  - signed regret (it can be negative);
  - P(c_A ≠ c_F);
  - whether Q_held-out(c_A) < q_min.

  Regret is a lower bound relative to the true optimum.
- **CIs:** paired bootstrap resampling held-out replications (≥ 1,000 resamples; BCa if fewer than 20 replications), with the ratio of sums inside each resample.
- **CVaR₉₀** is computed over per-day $/SLO-unit blocks pooled across held-out replications. Sessions are assigned to blocks by start time. Its CI resamples replications.
- **Pareto fronts** use pooled held-out estimates of (cost, latency quantiles, Q).

### 7.4 Robustness (F7)

- For the headline cells of F2, repeat with alternative implementations of each pluggable component (§12.6): victim mapping, notice length, refund rule, availability model, cross-pool correlation.
- A conclusion is reported as **robust** only if c_A vs. c_F and the regret sign agree across them.

---

## 8. Runtime architecture

```mermaid
flowchart TB
  classDef core fill:#dfd,stroke:#393
  classDef up fill:#def,stroke:#369
  classDef t2 fill:#ffd,stroke:#aa3
  classDef ais fill:#fde,stroke:#a36

  subgraph SRC[Pluggable inputs]
    WS[Workload source<br/>open-loop or session]:::core
    EP[Eviction process]:::core
    PROV[Provider model]:::core
  end

  subgraph DRV[spotlab crate: driver]
    CLK[Clock loop and ordering rules]:::core
    VIC[Victim mapping]:::core
    AV[Availability model]:::core
    INV[Instance manager<br/>lifecycle, placement, instance to IL node]:::core
    POL[RecoveryPolicy]:::core
    BUF[Request buffer<br/>releases, resubmission, timeouts]:::core
    WL[Weight-load orchestrator]:::core
    BILL[Billing meter]:::core
    RECS[Recorders]:::core
    PR[AisimPricer or GridPricer]:::core
  end

  subgraph IL[Inference Lab fork]
    ENG[Engine API<br/>UP: submit, step, advance_to, add_worker, drain_worker, kill_worker<br/>PATCH: add_worker_at, join_worker_at, submit_flow, cancel_flow, take_unstarted]:::up
    SCH[Schedulers + KV + prefix cache]:::up
    HO[P/D handoff]:::up
    MG[MemoryGraph + Flows]:::up
    SC[Compute engine step cost]:::up
    HOOK[StepPricer hook, patch 2]:::core
  end

  AIS[aisim-core Engine]:::ais
  MIG[Migration flows, patch 8]:::t2

  EP -->|pool events| CLK
  CLK --> VIC
  VIC -->|victims| INV
  PROV -->|notice lead and action| INV
  INV -->|drain, kill, add_worker_at, join| ENG
  INV -->|re-route unstarted on notice| ENG
  INV -->|on_notice, on_kill, on_ready| POL
  CLK -->|on_timer| POL
  CLK -->|step, advance_to| ENG
  POL -->|launches, standby promotion| INV
  INV -->|launch request| AV
  AV -->|launch decision| INV
  EP -->|pool events| AV
  PROV -->|capacity terms| AV
  POL -->|resubmission rules| BUF
  WS -->|arrivals and releases| BUF
  BUF -->|submit| ENG
  ENG -->|failed requests, progress kept| BUF
  ENG -->|completions| WS
  INV -->|replacement launched| WL
  WL -->|submit_flow, cancel_flow| ENG
  ENG -->|flow completions| WL
  WL -->|weights loaded| INV
  POL -.-> MIG
  MIG -.-> ENG
  ENG --> SCH
  SCH --> SC
  SC --> HOOK
  HOOK --> PR
  PR -->|AisimPricer only| AIS
  SCH --> HO
  HO --> MG
  ENG --> MG
  INV -->|instance timelines| BILL
  PROV -->|prices and rules| BILL
  BILL --> RECS
  ENG -->|completions, failures, flow records| RECS
```

Colors:

- green = CORE (new code);
- light blue = [UP] (existing IL code). The Engine API node also lists the methods that patches 3–5 add.
- pink = AISim;
- yellow with dashed edges = T2.

### 8.1 Data model

| Entity | Key fields | Notes |
|---|---|---|
| `InstanceType` | GPUs, HBM, intra-node fabric, NIC capacities by protocol, burst terms, single-flow limits, price | From the provider catalog. Inline `[hardware]` tables, because IL's catalog is embedded at build time. |
| `CapacityPool` | type × zone × market | |
| `PoolEvent` | `event_id`, time, pool, severity, optional unavailability duration | Exogenous |
| `InstanceSlot` | instance id, pool, role, slot index | Input to the victim mapping |
| `PhysicalInstance` | id, slot, timeline, termination initiator, billable intervals, age at kill | Unit of billing and failure |
| `Notice` | lead time, deadline action, [T2] early-signal lead | From the provider model |
| `LaunchDecision` | `Now` / `At(t)` (launch scheduled at t) / `Unavailable(until)` (refused; the policy may retry or fall back after `until`) | From the availability model |
| `LaunchKey` | (seed, pool, role, slot, attempt) | Keys availability draws for CRN |
| `Release` | request (schema of §5.1), release time, session id, thread id | |
| `Completion` | request id, completion time, tokens delivered | |
| `Bill` | itemized categories (§7.1) | |
| IL node | **CORE:** exactly one per instance | Enforced by `add_worker_at` and asserted via `MemoryGraph::node_of` [UP], reached through `Engine::memory()` (patch 6). Relaxed by the §8.8 prerequisite. |
| `RolePool` | role, instance type, TP, EP, replicas, spot fraction, standby, policy | Every IL pool needs ≥ 1 worker at build time [UP] |
| `LogicalRequest` | id, arrival, prompt length and block identities, hidden target output, committed tokens, first-token time, attempts with per-attempt cache stats and gap boundaries | Delivered tokens come from completions plus `FailedRequest.request.num_output_tokens` [UP], never from `IterationInfo` (emitted at pass start, rolled back on kill). Under P/D, output counts as delivered only after a completed handoff (patch 1). |
| `Flow` | class, owner, namespaced id (`wl:` weight load [CORE], `rec:` recovery [T2]), bytes, endpoints, per-class cap, deadline [T2], weight [T2] | |

### 8.2 Clock loop and ordering

```
loop:
  t_ext = min(peeks of eviction process and workload source (At only), pending notices/kills/ready/joins,
              buffered resubmissions, timers, NIC capacity changes)
  if engine.next_event_time() <= t_ext: step engine; dispatch completions, failures, flow completions, worker events
  else: engine.advance_to(t_ext); process all external events at t_ext in the order below
```

**Ordering at equal t:**

1. Engine events. IL's `push_first` already puts kill reports first [UP].
2. Eviction events in `event_id` order, each in two phases:
   - (2a) select victims and mark them noticed, stopping their admission;
   - (2b) apply zero-lead kills, then step the engine through the `push_first` kill reports at t, so that `StepOutcome.failed` is in the buffer before step 3. (IL delivers a kill's failed requests only in the next `step()`.)
3. Notice re-routes of unstarted requests. They only target instances that are neither noticed nor killed.
4. Ready/join events and NIC capacity changes.
5. `on_kill` for all kills at t, then `on_notice` for noticed instances still alive. Zero-lead victims get `on_kill` only, with `lead_zero = true`.
6. Timers.
7. Arrivals, closed-loop releases and resubmissions, submitted **lazily** (an arrival at a worker's join time is not failed with NoWorker). Then re-peek all sources.

Ties are broken by (pool, slot, `event_id`) or by logical request id.

**Further rules** (each has a unit test):

- A pass that spans a kill does not commit; IL rolls back the in-flight pass [UP].
- Notice or kill during boot/loading cancels weight-load flows. Refund eligibility follows the provider rules (§6.2).
- A notice lead extending past t_end falls into the refund tail (§6.2).
- `kill_worker` is called only after checking `worker_state` [UP]. A worker that already drained and retired is a no-op, not an Error.
- `advance_to` past a pending engine event is a bug and is asserted.
- Every `kill_worker` at t is followed by draining engine events at t before `on_kill` is dispatched. This applies to kills at a notice deadline as well as zero-lead kills.

### 8.3 Routing, admission and buffering

- **Fixed router, recorded in the manifest:** IL's `kv_aware` router for the entry pool (minimizes uncached prompt tokens + load_weight × queued prefill tokens) and `kv_aware_decode` for the decode pool [UP].
- **On notice,** all unstarted requests on the noticed worker are re-routed immediately as baseline behavior for every policy [PATCH 5]. A noticed **decode** worker has no unstarted requests: handoffs bound for it race the kill, and only the kill fails them.
- **The buffer holds work** when the entry pool **or** (in P/D) the decode pool has no active worker. Otherwise a prefill whose decode pool is empty fails at `start_handoff` [UP].
- **Timeouts** per §7.2.

### 8.4 Lifecycle and recovery

```
pending (unbilled) → running (billed from here) → boot + image pull (const) → weight load (flow) → engine init (const per model/TP)
  → ready → [noticed] → killed (provider) | terminated (user) | censored
```

- **Notice** (in the §8.2 order):
  - mark the instance noticed and call `drain_worker`, which stops admission;
  - take and re-route its unstarted requests;
  - `on_notice`.
- **Kill:**
  - kill every IL worker on the instance;
  - IL cancels handoffs, drops pending events, releases KV and rolls back the in-flight pass [UP];
  - the driver cancels its own `wl:`/`rec:` flows that touch the instance;
  - failed requests, with progress preserved, go to the buffer.
- **Replacement:**
  - when the availability model permits, launch with `add_worker_at(pool, FreshNode, ready_at = None)` [PATCH 3];
  - boot constant → weight-load flow → init constant → `join_worker_at(id, t)` [PATCH 3].
  - Boot and init constants are swept; sources are listed in §12.6.
- **Standby:**
  - pre-launched, billed, exposed to the victim mapping;
  - weights resident or not (parameter);
  - promotion = `join_worker_at` after a promotion latency (swept).
- **CORE policies:**
  - **`Drain`:** finish in-flight work until the kill; the remainder is replayed by the buffer.
  - **`Replay`:** at notice, kill the IL worker (not the instance) and resubmit its requests elsewhere. The instance keeps running unused until the provider's kill, so it stays provider-terminated and refund-eligible.
  - **`OverprovisionFallback`:** N_active + s standby per role, plus on-demand fallback under the availability model.
- **T2 policies:**
  - **Per-request migrate/recompute hybrid** [PATCH 8]: on notice, each in-flight decode either transfers its KV to a reserved peer slot, if the flow estimate beats the deadline, or recomputes. This is the proposal's central mechanism; ShuntServe names it as future work.
  - Deadline-aware handoff priority [PATCH 7].
  - A simplified SpotServe-style arranger that trades extra decode time against migration time ("SpotServe-lite").

### 8.5 Timing hook [CORE] [AIS]

**IL patch 2** (no AISim types in IL):

- `ClusterSpec` gains `#[serde(skip)] pricer: Option<Arc<dyn StepPricer>>` with a manual `Debug` impl.
- It is passed through `ClusterSpec::compute_engine` (`config/topology.rs:58-61`), which `Worker::new` uses both at build time and when adding workers.
- It overrides `cost.time` next to `compute/engine.rs:311-313`.
- `prices_linearly()` (`compute/engine.rs:109-111`) returns true when a pricer is set. That bypasses `time_correction`, attention DP skew, drafter overhead and the speculative lockstep-verify skew.
- `StepCostModel` stays `Copy`. The speculative `measured_cost` table and a pricer are mutually exclusive (asserted).
- **Patch 2b (DP-attention, merged):** with a pricer, a DP-attention replica's lockstep pass is priced from one `RankBatch` per attention rank, built from the requests that rank scheduled (each rank has its own scheduler and KV domain), idle ranks included as empty entries, in one `step_time_s` call (`ComputeEngine::step_cost_ranked`, `RankBatch::per_rank`). The pricer combines them (AISim: maximum over ranks, `forward_pass_time_ms`). The draft planner's lockstep verify cost and the load-overlap sub-batches are priced per rank too. The roofline and a linear fit still price the union batch. `AisimPricer` sets `ForwardPassMetrics.dp_rank`. The spec must be compiled with `attention_dp_size = tp` (`compile_spec.py --tp 1 --attention-dp N --moe-ep E`; IL `tp = N, dp_attention = true`; AISim `kv_blocks` are per rank, IL's per replica).
- **Verified (patch 2b):** Qwen3-235B-A22B-FP8 on H200, vLLM 0.32.0, attention DP 8 × EP 8, one replica, Mooncake 600 s slice at ×8 time scale (1,750 requests): TTFT/TPOT/E2E means within 0.5% / 0.04% / 0.09% of AISim replay, 91.8% of requests bit-exact (`data/validation/ff-qwen3-235b-a22b-fp8-h200-vllm-dpattn8/`). coverage.json has no attention-DP axis; the TP8 EP8 tuple is the silicon proxy.

**`AisimPricer`** (spotlab, cargo feature `aisim`):

- Converts each `RankBatch` into `aisim_core::ForwardPassMetrics { scheduled_requests: ScheduledRequestMetrics { … }, ..Default::default() }` (u32 sums).
- Calls `aisim_core::perfmodel::engine::runtime::Engine::forward_pass_time_ms(&[ForwardPassMetrics])`. It returns **milliseconds** (maximum over ranks); the pricer divides by 1000.
- The engine is loaded with `Engine::from_spec_bytes(bytes, systems_root)`.
- Reproduces AISim's decode-KV encoding for the tuple's dispatch kind:
  - Operations: (B · verify_width) requests × integer mean context, including the current token;
  - WholeModel: Σ context − B, clamped to the KV bound.
- Prefill: `sum_prefill_kv_tokens` = prefix tokens already in KV (cache hits plus earlier chunks), **not** the new tokens. This matches AISim replay's `rank_query`.
- The dispatch kind comes from `coverage.json` (P3; AISim patch A1).
- **Verified (linking spike):** the direct call is bit-identical to AISim's replay iteration predictor on 1,846/1,846 batches. Tuples: Qwen3-8B h100 TP1; Qwen3-32B-FP8 h200 TP1/TP8; Qwen3-30B-A3B h200 TP1; Qwen3-235B-A22B-FP8 h200 TP8 EP8; plus nextn=2. All dispatch kinds observed were Operations.
- **Cost:** warm calls take 2–44 µs; `Engine: Send + Sync`. The cold build of aisim-core takes about 10.5 min at 2.3 GB peak.
- **`GridPricer`** is therefore not built unless needed later.
- AISim's rank memo is keyed on exact metrics and misses on almost every step, so the per-call cost is benchmarked in step 0. If needed, KV totals are quantized, with the resulting error measured.

**`GridPricer`** (fallback): P3 exports AISim predictions over (num_prefill_requests, prefill tokens, prefill KV, decode count, decode KV), interpolated multilinearly. The interpolation error is reported against direct calls.

**Scheduler parameters** are pinned to the compiled backend configuration: max batched tokens, chunk size, KV block size. Tuples without mixed-ops support run with chunked-prefill mixing disabled, or are excluded.

**Consistency claim scope:** "same predictor as AISim replay" holds only where AISim replay uses group iteration pricing with Operations dispatch and no online correction model is configured. Otherwise the comparison is labeled approximate.

**Runtime data:**

- A compiled spec loads the AIC parquet database from disk lazily: `from_spec_bytes` takes about 0.1 s, the first-touch table load 0.2–0.4 s, and further engines on the same database about 0.3 ms.
- Offline compilation must pass the systems path explicitly; `compile_spec.py` then clears it from the spec.
- The `systems` path is passed at runtime and hashed into the manifest.
- Run in one process with rayon to share the cache, because about 2 GB of RAM is free on the dev box.

**[T2] Speculative decoding:**

- `nextn` is fixed per compiled spec. Verification widths are passed as packed decode counts.
- Operations dispatch requires width = nextn + 1.
- For dense models, AIC's "MTP" is a synthetic layer-scale, not an EAGLE drafter, and is labeled as such.
- The drafter is always co-located with its decode worker.

### 8.6 Network [CORE]

**Allocator:** one IL `Flows` allocator for all traffic that crosses a NIC. Max-min progressive filling, latency before the first byte, per-flow caps, and cancel [UP].

**Additions:**

- driver-submitted flows [PATCH 4];
- edge-capacity changes, **owned by the driver** and applied at §8.2 ordering step 4 via `set_edge_capacity` [PATCH 4].

**Topology per instance (node):**

- Intra-node GPU↔GPU edges of the catalog's fabric type: NVLink or PCIe.
- A **node-shared NIC** modeled as:
  - a total-capacity edge;
  - **per-protocol sub-cap edges** (e.g. IP/TCP vs. RDMA).

  A flow traverses its protocol's sub-cap edge and the total edge, so protocols share the total correctly.
- A non-blocking core, plus external endpoint vertices (e.g. an object store) [PATCH 4].

**NIC terms** come from the catalog:

- Sustained-bandwidth types use fixed capacities.
- **Burstable types: [CORE]**
  - Capacity is the burst rate from launch for a burst duration D (swept within the provider's stated range), then the baseline. This is implemented as a scheduled capacity change.
  - The default conservatively ignores credit refill.
- **[T2]** a full token bucket with refill.
- **Per-flow caps by class:**
  - single-flow limits per protocol and placement option, × the number of parallel streams (swept);
  - RDMA transfers are capped at the per-GPU share.
- A sensitivity run at 0.7× transport efficiency.

**Weight source** (coordinator decision, 2026-12-01):

- An external endpoint vertex with a **per-client** throughput cap.
  - Default "catalog": about 6 GB/s per p5-class instance, measured for S3.
  - Combined with single-flow × streams and the NIC IP sub-cap.
- An **optional aggregate** shared-store cap.
  - Default unbounded, which models S3.
  - Finite values model FSx, EFS, NFS or a self-hosted registry, and are a sweep axis.
- With S3, concurrent replacements on different instances do not contend. The "concurrent weight-load contention" claim (§0) applies to shared stores and to shared NICs.
- **Loader:** `streaming` (default) overlaps download and deserialization; `download_then_deser` is sequential.
- [T2] peer loading from surviving replicas.

**Traffic classes:**

| Class | Tier | Note |
|---|---|---|
| P/D KV handoff | [UP] | Includes handoffs from **noticed** prefill workers racing the kill. With `[network].handoff_protocol` ≠ `"off"` (default `"auto"`: RDMA if every role's type has a catalog RDMA sub-cap, else IP) a hand-off between instances crosses source NIC egress (protocol sub-cap + total), the core and destination NIC ingress, capped per flow at TP × the protocol's single-flow limit (patch 15); flows.jsonl class `handoff`. Same-node hand-offs stay intra-node. |
| Replacement weight loading (`wl:`) | [CORE] | |
| KV evacuation / decode migration (`rec:`) | [T2] | Needs patch 8. Without migration, evacuated KV could not be consumed (resubmitted requests re-prefill), so it is not modeled in CORE. |
| Offload tiers | [UP] | |
| PP activations | not flows | AIC's PP compilation already includes the P2P op (`llama.py:228-230`); flows would double-count |

**Forward-pass collectives** (TP all-reduce, intra-node EP all-to-all) stay inside the calibrated step time.

### 8.7 MoE and expert parallelism

- **IL support [UP]:** an EP group size `ep` that must divide `tp` (`config/parallel.rs:30-41`), per-stream expert routing in the model spec (`config/model.rs`), and DP-attention.
- **AISim** has MoE model builders, expert dispatch/combine operators and EP. Silicon coverage per (model, GPU, EP) tuple is checked in step 0.
- **CORE: MoE within one instance.**
  - The enumerator searches EP ∈ divisors of TP.
  - TP attention by default (one rank per replica); DP-attention (`dp_attention = true`, tp ranks of one GPU) is a planner axis since patch 2b (§8.5).
  - Feasibility checks: weights + workspace + KV fit; EP divides TP; the experts divide EP; silicon coverage exists.
- **DP-attention** (patch 2b, merged): per-rank pricing and per-rank KV domains. A replica's ranks are killed together. Planner: `dp_attention = [false, true]` per role; feasibility skips head divisibility, needs tp ≥ 2, fits per-rank whole-head KV, and uses the TP-attention coverage tuple of the same (tp, ep) as a proxy with spec `<sha>.adp<tp>.bin`.
- **[DEFER] Wide (cross-node) EP:** enabled by the same multi-instance replica prerequisite as PP (§8.8).
- **Effects to expect** (to be measured, not assumed):
  - compressed-KV attention (e.g. MLA) gives much smaller per-token KV, so smaller handoffs and evacuations;
  - large expert weights give much larger replacement weight loads;
  - decode stays memory-bound to larger batches than for dense models.

### 8.8 Multi-instance replicas, PP and wide EP [DEFER]

**Why not CORE** (verified at the pinned commits):

1. IL runs one batch per worker at a time: one `worker_busy` flag and one pending `WorkerReady` (`simulation/engine.rs:702, 924-926`).
2. AISim timing for PP is the full traversal: all layers plus a `P2P` op scaled by `pp_size − 1` (`llama.py:228-230`). Activation flows on top would double-count.
3. AISim replay rejects PP except for SGLang disaggregated prefill (`docs/replay/engine/workers.md:50, 157-159`), so decode PP has no replay consistency check.
4. **Cross-node** PP or EP replicas span several instances, which needs multi-instance replica support. Intra-node PP is excluded by reasons 1–3.

**Reference semantics** (vLLM V1 and SGLang decode under PP; source-verified):

- One logical schedule: one scheduler per vLLM engine; in SGLang, one scheduler process per stage making identical decisions in lockstep.
- One logical KV block space shared by in-flight micro-batches (each stage physically stores only its own layers' KV).
- About `pp` micro-batches in flight: SGLang pp + `--pp-async-batch-depth` (default 0); vLLM pp with sync scheduling, pp + 1 with async scheduling.
- A batch's tokens commit after the full traversal.
- AISim's SGLang PP prefill model (`workers.md:231-247`) prices the whole forward pass and retires passes at the per-stage rate (time ÷ pp). Each chunk crosses the remaining pp − 1 stages, and the handoff starts when the last chunk leaves the last stage.

**Prerequisite for every option (~0.5–1 d):** multi-instance replicas.

- One replica maps to n instances.
- IL represents a worker wider than a node as one aggregated graph node (`kv_cache/graph.rs:436-444`), so the instance mapping lives in the driver for billing and failure.
- Losing any instance kills the replica.

**Options:**

| Option | What | Effort (on top of the prerequisite) | Validity |
|---|---|---|---|
| **A. Heuristic bracket** | One worker spanning n instances. Run (1): step = full traversal, one batch in flight. Run (2): step = traversal ÷ pp. | ~0.5 d | **Not a proven bound.** Run (2) is optimistic on every metric; run (1) is pessimistic on throughput, TTFT and TPOT. Kill loss and recovery time are **not** bracketed: recovery reloads weights/pp onto the replacement while survivors idle (billed), the same in both runs. A conclusion counts as robust only if it holds in both runs and does not hinge on kill loss or recovery time. |
| **B. Stage-rate pipeline** | Up to ~pp batches in flight with delayed commit, shared logical KV, in-flight exclusion, multi-pass rollback on kill | ~3–5 d, moderate risk | Matches the reference semantics. Ignores stage imbalance. Prefill checkable against AISim's SGLang PP replay; decode only against AIC's static estimator and benchmarks. |
| **C. Faithful per-stage** | Per-stage occupancy and imbalance, KV split by layers per node, per-stage handoff flows, activation flows with AIC's P2P op removed | 1.5–3 wk | Most accurate |

**Wide EP** reuses the prerequisite. Its cross-node all-to-all stays inside step time only if AISim prices it (coverage check); otherwise it is excluded.

**Where this matters:**

- Models whose weights exceed one instance's HBM at the chosen precision. For example, Llama-3.1-405B in BF16 (~812 GB) exceeds 8×H100 (640 GB) but fits 8×H200; FP8 fits 8×H100.
- Many small instances vs. few large ones: the failure-domain question.

**Step-0 finding:** PP is not needed for CORE. Llama-3.1-405B fits one instance as FP8 TP8 on 8×H100, or BF16 TP8 on 8×H200. SGLang PP2 TP8 prefill on 2×8×H100 compiles if Option A/B is ever taken.

**Decision point:** after build step 4 (§11.3). Choose none, A, A then B, or later C. Inputs: step-0 coverage, the remaining time, and whether F2 needs multi-instance replicas.

---

## 9. Validation and invariants [CORE]

| Check | Kind |
|---|---|
| Flows: bytes conserved; shared NIC halves rates; disjoint paths independent; total-plus-sub-cap NIC edges conserve capacity; cancel reallocates; scheduled capacity changes reallocate; driver-flow completions delivered; flows on killed instances cancelled | unit |
| Replay: no duplicate completions or tokens; ids and arrival preserved; `first_token_time` correct for decode killed and for prefill killed mid-handoff | unit |
| Kill: memory and flows released; no stale events; already-retired workers handled | unit |
| Ordering rules of §8.2 (each rule) | unit |
| Billing: hand-computed timelines **per provider implementation**: refund on provider kill inside the refund horizon; user termination billed; minimum charge; censoring; refund resolved in the tail | unit |
| Closed loop: no release before its predecessors complete; recorded gaps preserved; negative-gap rule; session counting rule | unit |
| Context policy and re-blocking: reported fractions match; same output for every candidate | unit |
| Victim mappings: per-slot draws identical across deployments; realized h matches the declared h; paired-difference variance reduction vs. time since fleet divergence | statistical |
| Environment generators: realized statistics (hazard, cluster sizes, burstiness metric of §12.3) match spec | statistical |
| §6.4 first-order vs. §6.3 direct in the overlap band (F5); [T2] §6.5 vs. §6.3 | F5 |
| Default environment model: leave-one-trace-out predictive check (the held-out trace's replayed outcome within the 5–95% band of the model fitted on the others) | F6 |
| No-failure IL + AISim pricer vs. AISim replay, same trace and configuration, scheduler parameters pinned. Labeled **consistency**, not validation. | F5 |
| 2–3 published benchmark points per kept tuple, with error bars | **independent validation**, F5 |
| Determinism: same seed gives byte-identical artifacts | regression |

---

## 10. Feasibility, search and budget

### 10.1 Feasibility

**Static** (enumerator, configuration-level):

- Per GPU, these must fit in HBM:
  - resident weights / TP, using IL's `ClusterSpec::resident_weight_bytes`, which handles DP-attention replication;
  - workspace;
  - the KV of one maximal (post-context-policy) unit / TP.
- TP divides attention and KV heads.
- EP divides TP, and the experts divide EP.
- TP ≤ GPUs per instance (CORE).
- The P3 tuple has **silicon** coverage over the workload's context range, and mixed-ops support if chunked-prefill mixing is enabled.
- Types exist in the catalog.
- P/D KV layouts are compatible.
- **Packing:**
  - Each instance of a role hosts (GPUs per instance) / TP replicas; TP must divide GPUs per instance.
  - Instances = replicas ÷ (GPUs per instance / TP), and must be an integer.
  - Spot instances = round(spot fraction × instances).
  - Standby s counts instances.
  - A launch places the first replica with `FreshNode` and the rest with `Node(n)`.

**Runtime status:**

- `Infeasible(reason)` is decided **only in the failure-free run** and is seed-independent. Criterion: OOM, or **unstable** (the queued work at t_end exceeds 10% of window arrivals and is still growing over the last quarter of the window).
- Failure-induced inability to serve is a **valid outcome** (low Q, high cost), never infeasible.
- `Error` means an invariant violation or panic: a bug. Errors stop sweeps in debug mode.

### 10.2 Search and budget

| Stage | What | Tier |
|---|---|---|
| S0 | Exhaustive over feasible candidates; in-process rayon, sharing the AIC cache | [CORE] |
| S1 | Regret, Pareto and robustness post-processing (§7) | [CORE] |
| S2 | Multi-fidelity: failure-free screen, then failure runs **without** pruning candidates dominated only in the failure-free case. Report search gap and speedup vs. S0. | [T2] |
| S3 | AISim Sweeper recommendation mapped into our space, as a sanity reference (objectives not commensurable) | [T2] |
| S4 | Bayesian / successive halving if S0/S2 do not fit the budget | [T3] |
| S5 | **Thin analysis layer (deferred to the analysis phase, 2026-12-02).** Items: (1) `load_ledger(runs)` returning a tidy DataFrame; (2) `frontier` / `pareto` / facet plotting helpers, which F1–F7 would reuse; (3) `spec_with(base.toml, overrides)`, a Hydra-style dict merge that writes a new TOML and its hash; (4) one example notebook. Specs stay TOML and planning and running stay on the CLI, the common pattern in AIConfigurator, Hydra and W&B sweeps. A typed Python spec builder is rejected because it would track every schema change. | [T2, deferred] |

**Budget rule (pre-declared):**

- Σ over runs of horizon × measured seconds per simulated hour ≤ budget.
- If it does not fit, the candidate set is reduced by a rule declared **before any failure results are seen**, e.g. fixing a P/D ratio or dropping instance types.
- Horizons and replication counts are never cut below §6.3's thresholds. Points that do not meet them use §6.4 and are labeled.

---

## 11. Repository, patches and build

### 11.1 Layout

```
networks_project/            fork of doublewordai/inference-lab (remote `upstream`)
├── src/ …                   upstream engine; patches marked `// SPOTLAB:`
├── spotlab/                 Rust crate: driver, sources, environment, provider, policies, pricers, recorders, sweep
│   └── Cargo.toml           inference-lab = { path = "..", default-features = false, features = ["jemalloc"] }
│                            aisim-core = { path = "../third_party/aisim/crates/core", optional, default-features = false }
│                            # third_party/aisim = pinned 8d4c500a + patches/aisim-A1.patch, via tools/fetch_aisim.sh
├── tools/                   Python (uv): AISim timing compiler + grid export, adapters, fitting
├── analysis/                estimators, regret/Pareto/robustness, figures, validation
├── data/                    gitignored
├── experiments/             experiment specs + small results
└── arch.md
```

**Build hygiene:**

- Root `[workspace] members = ["spotlab"]`, `default-members = ["."]`, `exclude = ["third_party", "tools/aisim_probe"]`. Listing `"."` breaks the path dependency. Cargo commands at the root require `tools/fetch_aisim.sh` to have run.
- `[profile.sim] inherits = "release"`, `opt-level = 3`, `lto = false`, `codegen-units = 16`, `debug = false`. The release profile is fat-LTO, `opt-level = "s"`, `codegen-units = 1`.
- **Never enable `aisim-core/jemalloc`:** IL's `jemalloc` feature already declares a `#[global_allocator]`, and two are a compile error.
- Pin arrow/parquet with `cargo update --precise`, because a git dependency ignores AISim's lockfile.
- Update the Dockerfile pre-build step for workspace members.
- Keep IL's wasm build free of AISim types.

### 11.2 Patches

| # | Patch | Size | Tier |
|---|---|---|---|
| 1 | `deliver_drained`: set `first_token_time` only on the first handoff delivery. Plus, in `Engine::fail`: a P/D request whose handoff never completed forgets its undelivered output (`Request::forget_undelivered_output`), because under P/D the first token travels with the KV. Tests for decode-kill, prefill-kill-mid-handoff and empty decode pool. **Done** (merged). | tiny | [CORE] |
| 2 | `StepPricer` hook (§8.5) | small | [CORE] |
| 2b | Per-rank `RankBatch` for DP-attention | small–moderate | [T2] |
| 3 | `add_worker_at(pool, Placement::{FreshNode, Node(n)}, ready_at: Option<f64>)` + `join_worker_at(id, t)`. `FreshNode` never reuses a node; `Node(n)` requires a live worker of the same pool on n and free capacity. **Done** (merged). | ~40 LOC | [CORE] |
| 4 | Driver flows: `Owner::External` (covers `wl:` and `rec:` ids); `Engine::submit_flow(id, Endpoint, Endpoint, bytes, cap)`, which advances, submits and re-arms the flow-drain event; `cancel_flow`; `StepOutcome.flow_completions`; `MemoryGraph::path(Endpoint::{Network, Gpu(w), External(name)})` + external endpoint vertices; per-protocol NIC sub-cap edges; `set_edge_capacity`, which the driver calls to apply scheduled capacity changes | ~200–300 LOC | [CORE] |
| 5 | `Engine::take_unstarted(pool, worker)`: requests waiting on the worker that never ran a pass in this attempt and hold no KV. Decode pools return none (everything there arrived via a completed handoff). **Done** (merged). | small | [CORE] |
| 6 | `Engine::memory()` accessor, delegating to `Topology::memory()`. `MemoryGraph::node_of` is already public. **Done** (merged). | tiny | [CORE] |
| 7 | Weighted / priority max-min | small–moderate | [T2] |
| 8 | Decode migration: `Scheduler::take_request`, migration map, delivery on `rec:` completion, destination reservation, source release, kill handling at both ends | ~200 LOC | [T2] |
| 9 | Multi-instance replicas + PP option A/B/C (§8.8) | prerequisite ~0.5–1 d; A ~0.5 d; B ~3–5 d; C 1.5–3 wk | [DEFER] |
| A1 | AISim: make `Engine::iteration_dispatch()` and the `IterationDispatch` enum public, and add accessors `mixed_ops_supported()` and `nextn()`. Stored as `patches/aisim-A1.patch` and applied by `tools/fetch_aisim.sh`. **Done** (merged). | tiny | [CORE] |
| 10 | `cancel_request(id)`: remove a request wherever it is in IL (queued, running at the next pass boundary, mid-handoff), releasing its KV. Used for timeouts and abandoned sessions. **Done** (merged): `CancelOutcome::{Removed, Deferred}`, plus `StepOutcome.cancelled`. | small | [CORE] |
| 11 | `StepOutcome.committed: Vec<(request_id, tokens, t_end)>`, emitted when a pass's tokens commit (not rolled back). Source of TPOT, max gap, stall count and the T_gap timeout. **Done** (merged). | small | [CORE] |
| 12 | A resume after preemption recomputes prompt + output and samples the next token in the same pass, as vLLM 0.32 does. **Done** (merged). The overload validation run now matches AISim on 100% of requests (TTFT and E2E within 1e-4). | small | [CORE] |
| 14 | `Topology::from_disagg_per_pool(topology, model, prefill_sched, decode_sched)`: a scheduler config per P/D pool (KV capacity, batching pins), so prefill and decode can run different engines (GPU type, TP, KV blocks). Both pools share one memory graph, so `block_size` must agree. `from_disagg` delegates to it. **Done**. | tiny | [CORE] |
| 15 | P/D hand-offs over the NICs: `[memory.nic] handoff_flow_cap` (per-flow cap of a hand-off that crosses the NICs, applied only with `handoff_protocol`); hand-off flow records `StepOutcome.handoffs: Vec<HandoffFlow>` (request, from/to worker, bytes, via_nics, start, end, `HandoffEnd::{Delivered, Cancelled, SourceKilled, DestinationKilled}`) and `Engine::handoff_flows_in_flight()`. Default IL behavior unchanged without `handoff_protocol`. **Done**. | small | [CORE] |

### 11.3 Build order with cut-line

| Step | Work | Tier |
|---|---|---|
| 0 | **P3 coverage report:** dense and MoE tuples on candidate GPUs, plus the large-model tuples for the §8.8 decision. **Micro-benchmark:** `forward_pass_time_ms` per-call cost and AIC load time. | CORE |
| 1 | Patches 1, 2, 3, 6 and A1; `AisimPricer` (`GridPricer` only if linking fails or is too slow); no-failure consistency check | CORE |
| 2 | Patch 5; driver, clock loop and ordering, buffer, routing on notice, windows and refund tail, recorders; provider model with its first implementation and billing unit tests | CORE |
| 3 | Patch 4 + weight loading + NIC model. Environment: eviction adapters + trace replay, default fitted model + fitting, victim mappings, availability. Workload adapters + context policy + re-blocking, splice, session composition. Event-conditioned harness. **End-of-step full runtime benchmark** (one simulated day per workload role), which sizes the sweep. | CORE |
| 4 | Policies Drain / Replay / OverprovisionFallback; enumerator + feasibility; sweep runner with the budget rule | CORE |
| — | **§8.8 decision point:** none / A / A then B (C later, T3) | DEFER |
| 5 | Estimators (§6.3, §6.4, overlap band), regret/Pareto/CVaR, robustness, F1–F7 | CORE |
| — | *cut-line: everything below is T2* | |
| 6 | Patch 8 + per-request hybrid policy (enables recovery-vs-inference contention claims) | T2 |
| 6.5 | **Simplification and review pass (planned 2026-12-02).** Starts after the current batch (patches 7, 8 and 16 spec-decoding, plus search v3) merges, and before PP / frontier mode / AWS pricing begin. Scope: (a) archive or fold one-off tooling (first_eviction, aisim_probe, lowering audits, superseded validation scripts); make `spotlab-ff` a mode of `spotlab-run`; drop deprecated config aliases; split `driver/build.rs` and `tools/planner/plan.py` by concern. (b) An independent adversarial review of the merged batch for semantic merge bugs. (c) Condense this document: fold the frozen `docs/design/*.md` in as short "how it works" sections, keep only the decisions that still constrain, and replace the §14 revision log with a one-paragraph history. | CORE |
| 9 | **README rewrite (end of project).** Replace the inherited Inference Lab README with a SpotLab README covering: what it is; an architecture sketch; quick start (build via `tools/cargo_shared.sh`, data fetch, plan/run/report); a link to the course report and key results; validation status; and attribution to Inference Lab (fork), AISim and the data sources (Mooncake, AgentX, SkyPilot/SpotServe traces). Keep upstream credit and licenses. | CORE (final) |
| 7 | Stratified windows (§6.5); patch 2b + DP-attention; patch 7 + deadline-aware handoff; SpotServe-lite; Hawkes / renewal / block-bootstrap / age-dependent environment sources; resampling and rate modulation of workloads; `compact` context policy; token-bucket NIC refill; peer weight loading; early notice signal; two zones; speculative decoding; S2 multi-fidelity; S3 Sweeper reference; oldest/newest-first and age-dependent victim mappings; spot/on-demand availability coupling; reservations and capacity blocks; `--dump-events` (debug dump of consumed stream events) | T2 |

---

## 12. Data and experiment catalog (current choices; changeable without architectural change)

### 12.1 Workloads

**Mooncake FAST'25** (`kvcache-ai/Mooncake`, `FAST25-release/traces/`)

| Property | Value |
|---|---|
| Form | Request form. `timestamp` ms, `input_length`, `output_length`, `hash_ids` at 512-token blocks (`len = ceil(input/512)`). |
| Size | conversation 12,031 requests; tool&agent 23,608; each spans 0.98 h |
| Input p99 | 85,401 (conversation) and 61,671 (tool&agent); max 126,195 |
| Role | Open-loop workload A |
| Default composition | Splice with a fresh namespace per copy and a random start offset. Results are conditional on that hour. Sensitivity: a shared system-prompt namespace across copies. |
| Hit rates | Lower bounds (512-token granularity) |

**SemiAnalysis AgentX** (Hugging Face `semianalysisai/cc-traces-weka-062126`, sha `23f152f6`, Apache-2.0 per the dataset card)

| Property | Value |
|---|---|
| Size | 393 Claude Code sessions; **98,827 model requests** (56,798 main turns + 42,029 subagent requests in 1,697 subagent groups) |
| Lengths | Median input 142,016 / output 444 over all requests; main turns 254,080 / 615.5. `in` = 64 × number of hash blocks (not a tokenizer count). |
| Fields | `t` (s since session start), `api_time` (server end-to-end s; completion = t + api_time), `ttft` (streaming main turns), `think_time`, `hash_ids` at 64-token blocks with **session-local ids** (cross-session prefix sharing is not represented), session `id`, subagent `agent_id` / `subagent_type` / `duration_ms` |
| Missing | Spawn/join edges; they are inferred as in AISim's `agentx` client (`docs/replay/workloads.md:340-372`) |
| Gaps | Computed gap t_next − (t + api_time): p10/50/90 = 1.3 / 4.9 / 132 s; 2.6% negative; max ≈ 5.7 d. `think_time` (never negative; p10/50/90 = 1.2 / 4.8 / 121 s) matches it within 1 ms for 95% of consecutive main turns. The adapter's recorded gap is the computed gap (named in the manifest). |
| Session length | Recorded makespan p50 2.8 h, p95 87.4 h, max 254.8 h. Default `split_idle` at G_idle = 30 min (all-thread idleness) gives 801 splits and 1,194 sessions: p50 0.40 h, p95 2.67 h, max 23.6 h. Splitting removes 85% of recorded wall time. |
| Context policy outcome | `truncate_sessions` keeps 16.9% of requests (5.4% of tokens) at 131k context, and 44.8% (21.5%) at 262k. **AgentX therefore effectively needs ≥ 262k-context models.** Workloads: `data/workloads/agentx/`. |
| Existing parsers | AISim `replay/loadgen/weka.rs` (`format: weka`); BLIS `sim/workload/weka_convert.go` |
| Context | Against a 131,072-token limit: 53% of requests and 76% of main turns exceed it; 82 of 393 sessions fit entirely. **Default:** use long-context models where timing coverage exists; otherwise `truncate_sessions`, with `keep_fitting_sessions` as a sensitivity. Fractions are reported. |
| Role | Closed-loop workload B (Anthropic-model behavior replayed on open models; stated) |

**[T2]** a long trace with a daily rate cycle (candidates: Azure LLM inference, BurstGPT; duration and schema to be verified).

### 12.2 Eviction data and conversion semantics

**SkyPilot spot-traces** (`preemption/4-node/aws-08-03-2023`)

| Property | Value |
|---|---|
| Instances | p3.2xlarge (1× V100), 2023 |
| Format | 5-min node counts, target fleet of 4 nodes |
| Zones and lengths | us-east-1f 12.72 d, us-east-2a 17.82 d, us-west-2c 17.82 d |
| Raw loss rate | Count drops per live node-day: ≈11.1 (us-east-1f; at 0 nodes 61.7% of ticks), ≈5.7 (us-west-2c), ≈1.4 (us-east-2a) |

**SpotServe g4dn** (`elastic-switch/trace/trace_full/g4dn.csv`): 153 add/remove events (79 add, 74 remove) over 10.77 h. Whether this trace was time-compressed is unverifiable.

**Conversion semantics.** These are named adapter parameters, and replay results are reported under both:

- **R1 (count):** each lost trace node kills one of our live instances in the pool, choosing the lowest U. At the trace's fleet size this reproduces the trace exactly.
- **R2 (fraction):** f = d / m_target, where m_target is the trace's target fleet (not the live count). Our instances are hit iff U < f.
- Losses within one 5-min bin are emitted either as d separate events with independent uniform jitter (`-indep`) or as one event (`-cluster`).
- **Clustering bracket:** R1-indep is the lower clustering bound and R2-cluster the upper.
- **Jittered time** is the **provider kill time**; the notice comes from the provider model.
- **Net counts** hide churn within a bin, so loss rates are lower bounds.
- **Collector evidence** (SkyPilot NSDI'24 §2.1, and trace increases equal to drops arriving in single-node steps): the collector relaunched nodes individually. Its retry cadence and launch latency are unknown.
  - Default converted files carry **no unavailability**.
  - `*_unavail-below-target` variants are a labeled alternative.
- **Converted outputs:** `data/env/`.
  - Realized replay hazard for an always-full 4-node fleet: 1.05 (us-east-2a), 3.8 (us-east-1f), 4.6 (us-west-2c) per instance-day.
  - Multi-loss 5-min bins occur 4–24× more often than under independence.
- **SpotServe g4dn** appears to be a real, uncompressed ~11 h trace. Its `_tight` segments are compressed and are not used.
- **SpotServe:** the availability series A(t) is replayed as a capacity cap s · A(t), with s = N_ours / max A. Drops below our live count kill the excess (lowest U).

### 12.3 Default environment model

**Regime-switching compound process** with a common shock:

- **K = 2 regimes (calm C / turbulent T), fixed a priori.**
- **Shape parameters:**
  - π_T (stationary turbulent fraction);
  - κ = λ_T / λ_C;
  - τ_T (mean turbulent sojourn);
  - severity ~ Beta(mean m_r, concentration c_r).
- **Fixed scale:** λ_C and λ_T are solved from h = Σ_r π_r λ_r m_r for the target hazard.
- **Fitting:**
  - Maximum likelihood of trace counts P(d_t | m_t, regime) under compound events with Binomial(m_t, f) thinning, via the forward algorithm.
  - Bins with m_t = 0 are **excised**: the regime clock runs on exposed time only. Letting it run through them doubles π_T and h, and over-predicts losses 2–3.5×.
  - If relaunches are not logged, d_t is a lower bound and the fit is labeled as such.
- **What the fit determines:**
  - Within a bin, only h and the first m_target binomial moments of f are identifiable. Regime parameters are identified only weakly, through clustering across bins.
  - **h is treated as estimated.** Shape parameters are reported with profile-likelihood intervals and then **swept around the fit**.
- **Fit results** (`data/env/`):

  | Source | Fully-exposed h (per instance-day) | Turbulent sojourn τ_T |
  |---|---|---|
  | us-east-2a | 2.3 | 82 min |
  | us-west-2c | 9.8 | 12 min |
  | us-east-1f | 19 | 18 min |
  | Pooled shape | — | 18 min, with π_T ≈ 0.1 |

  - **Severity sits on its floor** (mean 0.01) in every fit. The 4-node traces cannot distinguish within-bin shocks from a fast turbulent regime, so **severity is a pure sweep axis**, not an estimate.
  - **Shape does not transfer between AZs** (leave-one-AZ-out fails on loss totals), so per-AZ shapes and the pooled shape are **sweep points**, not a universal default.
- **Hazard used in sweeps:** the sweep's h is always the model's **fully-exposed per-instance hazard**, the rate at which a standing instance is lost. It differs from the trace's per-live-node rate (1.4–11) and from the replay hazard (1.05–4.6).
- **F2 burstiness axis:** a pre-registered 1-D path indexed by B = P(another loss in a reference fleet of N_ref = 16 within ±120 s | a loss). The Fano factor is computed on reference-fleet loss counts over w = 1 h.
- **Single-regime case:** pool-event counts have Fano 1, and burstiness enters only through severity. Regime switching also makes pool-event counts overdispersed.
- **Per-type hazard:** default h_type = h for every spot type. Pre-registered sensitivity: h_type = h · r with r ∈ {1/3, 1, 3}, assigned by Spot Advisor bucket order.

### 12.4 Provider: AWS implementation

Sources: AWS docs as of 2026-11-30 (URLs in the data report).

| Item | Value |
|---|---|
| Billing (Linux, excluding SUSE) | Per-second from `running` with a 60 s minimum; `pending` is not billed |
| Spot interrupted by AWS | Within the first hour: no charge. After: per-second. |
| Spot stopped or terminated by us | Per-second |
| Notice | Two-minute interruption notice, best effort. Rebalance recommendation can arrive earlier but may coincide [T2]. Default action: terminate. |
| Transfer | Same AZ free; cross-AZ $0.01/GB each direction |
| Single-flow limits | 5 Gbps outside a cluster placement group; 10 Gbps inside; 25 Gbps with ENA Express in one AZ |
| Burst | "Up to" sizes burst for typically 5–60 min, with full credits at launch, best effort. Examples: g6e.xlarge 2.5 Gbps baseline / 20 burst; g6e.2xlarge 5/20; g6e.4xlarge and up sustained (12xlarge 100 Gbps, 48xlarge 400 Gbps). |
| p5.48xlarge | 8× H100 80 GB (640 GB HBM, NVLink); 3,200 Gbps total shared by EFA and IP; IP up to 800 Gbps (100 Gbps with one ENA interface) |
| g6e (L40S) and g7e (RTX PRO 6000 96 GB) | PCIe, no NVLink. g7e.2xlarge/4xlarge/8xlarge are 1 GPU; 12xlarge 2 GPUs (400 Gbps); 24xlarge 4; 48xlarge 8. EFA from 8xlarge. |
| Prices | On-demand from the public price JSON (us-east-1, published 2026-11-24). Spot = on-demand × (1 − discount), discount swept 30–80%. Current Spot Advisor savings for candidate types are 36–74%. Spot Advisor interruption buckets are used for ordering only. |
| On-demand capacity | Not guaranteed without reservations (availability model knob) |

### 12.5 Models, hardware and validation points

- **Candidates:**
  - a dense model (e.g. Llama-3.1-8B; Llama-3.1-70B needs a new IL TOML, because IL ships `llama-3-70b` with an 8k context);
  - one or more MoE models;
  - long-context models for workload B.
- **Final set:** chosen by the step-0 coverage report.
- **Op data source:** AISim's own pinned dataset `ai-dynamo/aisim-data@c231f32b` (vLLM 0.32.0, SGLang 0.5.23, TRT-LLM 1.4.0rc2), cached under `data/vendor/aisim_data_cache` and used offline via `AISIM_OP_LATENCY_LOCAL`.
  - It is the primary source because 33 candidate tuples work only with it.
  - The AIC 6cd6f968 repo tables (h100_sxm 106, h200_sxm 105, l40s 53, rtx_pro_6000_server 52 parquet files) are a secondary source.
- **Step-0 coverage** (`data/coverage/coverage.md`):
  - 1,808 candidates, of which 1,135 are usable; "compiles" is checked by a probe query, not by compiling alone.
  - **Measured ranges are prefill context ≤ 16,384 and decode KV ≤ 65,535 tokens (batch ≤ 8), the same on every GPU.** Beyond that, timing is extrapolated, though still labeled silicon.
- **Recommended tuples (vLLM, silicon % prefill/decode):**

  | Use | Tuple | Silicon % |
  |---|---|---|
  | Dense baseline | Llama-3.1-70B BF16 on H100 TP4 (p5.48xlarge) | 85/96 |
  | Small dense | Llama-3.1-8B TP1 | 75/98 |
  | MoE | gpt-oss-120b TP1 | 86/98 |
  | MoE exercising EP | Qwen3-235B-A22B-FP8 on H100 TP4 EP4 | ~80/66 |
  | Long-context | Qwen3.5-27B on H200 TP1 (262k native) | 91/73 |
  | PCIe | L40S and RTX PRO 6000 variants (see `coverage.md`) | — |

  Llama-3.1-70B-FP8 checkpoints are 50–80% analytical; pricing BF16 as dynamic FP8 is 77–95% silicon. TRT-LLM on PCIe GPUs is HYBRID-only for some models, so use vLLM/SGLang there.
- **Long-context (≥ 512k) models** (`data/coverage/coverage.md` §Long-context):
  - **Primary:** DeepSeek-V4-Flash-FP8, vLLM, 1M native context.
    - Measured to a 524k prefill prefix and 1M decode KV at batch 1.
    - H100 TP8 holds 8 × 1M requests per replica.
    - **Inference Lab's KV per token is 22% above AISim's** (3,786 vs 3,104 B), which must be reconciled in its validation run.
  - **Fallback:** GLM-5.3-Flash. It is fragile: exact TP, bf16 KV only.
  - **Dense alternative:** Qwen3.5-27B with YaRN to 1M, mostly extrapolated.
  - AgentX at 1M context keeps all 98,827 requests; 11% exceed the measured 524k prefix.
  - Model TOMLs are in `spotlab/configs/models/` (not yet parse-tested).
- **AWS shapes:** no 2-GPU g6e; H200 only in 8-GPU p5e/p5en. The enumerator must use the catalog's real shapes.
- **Models with sliding-window or recurrent state** (gpt-oss, Qwen3.5): IL's model spec supports sliding-window and hybrid layers (`config/model.rs`, aux blocks). Verify per-model KV accounting before use.
- **Validation points:** 40 cited points in `data/coverage/validation_points.json`.
  - Spot checks agree closely where configurations match: Llama-8B H100 ITL 6.5 vs 6.52 ms; L40S 22.0 vs 22.05 ms; Llama-70B H100 TP4 15.3 vs 14.24 ms (FP8 reference).
  - There are no clean 64k–128k TTFT measurements for H100/H200.
- **Reference KV size:** Llama-3.1-70B KV is 320 KiB/token at 16-bit.
- **Validation:** 2–3 published points per kept tuple, chosen at step 0 (I7).

### 12.6 Default sweep ranges and robustness alternatives

- **Hazard** (fully-exposed per-instance h): log-swept from 1e-3 to ~30 per instance-day. Covers the per-AZ fits (2.3–19); the gap to Spot Advisor's ">20%/month" band is ~200–1,700×, an upper bound because the band is open-ended.
- **Spot discount:** 30–80%.
- **Notice lead:** 120 s nominal, with probability of 0 s or shorter leads. Robustness: 30 s, 0 s.
- **Burst duration D:** 5–60 min.
- **Weight-source throughput:** 1–10 GB/s per client. Deserialization rate swept.
- **Lifecycle constants:** evidence-based defaults and ranges are in `data/lifecycle/lifecycle_constants.json`, with sources and evidence classes.

  | Phase | Default | Sweep range |
  |---|---|---|
  | Pending (unbilled) | 15 s | 6–120 s |
  | Boot + image pull | 120 s (vLLM), 190 s (SGLang) | 30–300 s |
  | Weight source | 5–6 GB/s (p5/g7e), 2.1 GB/s (g6e.4xl) | 0.5–12.5 GB/s |
  | Deserialization | 5 GB/s | — |
  | Engine init, warm cache | 35 s (8B), 60 s (70B), 140 s (235B FP8), 200 s (DSV4-Flash), 90 s (405B) | cold-cache values up to 900 s are the high end |
  | Standby promotion (sleep mode) | 5 s | 0.5–45 s |

  - Streaming loaders overlap download and deserialization, so load time is `bytes / min(net, deser)`.
  - A standby without resident weights costs weight load + init, not promotion latency.
  - End-to-end figures (SkyServe 183 s, ShuntServe ≈ 111 s for 70B, InstantInfer 50–300 s) are consistent with these sums.
  - **Resolved: DeepSeek-V4-Flash checkpoint size.**
    - `sgl-project/DeepSeek-V4-Flash-FP8` (the variant we price) is **294.06 GB** on disk (~291B parameters).
    - The IL TOML's 284.3 GB omits BF16 embeddings, the head and the MTP layer (about 3% low). That is fine for fit; weight-load bytes should use 294 GB.
    - The 510 GB figure is **DeepSeek-V4.1-Flash**, a different model (763B, 40 layers, multimodal), and is not applicable.
    - Fit: H100 TP8 is about 37 GB/GPU of weights; H200 TP4 about 74 GB/GPU.
- **Cross-pool correlation ρ:** 0 to its maximum at fixed h.
- **Unavailability window:** fitted where trace evidence exists, otherwise swept.
- **Robustness alternatives (F7):**
  - victim mapping `fraction` vs. `count`;
  - refund rule on vs. off;
  - notice 120 s / 30 s / 0 s;
  - availability always vs. windowed;
  - ρ = 0 vs. maximum.
- **Stress regime (F4):** a large dense model on PCIe GPUs with top-percentile prompts, with notice lead swept down from 120 s.

---

## 13. Known limitations

- Interruption hazard and correlation for current GPUs are unknown, so results are regime maps, not point predictions. Replay case studies use 2023 V100 and older g4dn histories, and their shape is assumed to transfer.
- Closed-loop workload B is recorded behavior from a different model family. Think gaps do not react to our latencies, beyond the closed-loop delay.
- Prefix hit rates are lower bounds where trace block size exceeds the KV block size. Session-local ids remove cross-session sharing.
- Timing is consistency-checked against AISim. Independent validation covers only the published points used.
- **Long-context timing is extrapolated.** AISim's measured data stops at 16k-token prefill context and 64k-token decode KV. Mooncake's tail (p90 input ~27k) and essentially all of AgentX (median main turn ~254k) are priced by extrapolation. Results on those workloads are labeled accordingly, and a long-context sensitivity (scaling extrapolated attention cost) is reported.
- Max-min fairness is optimistic relative to real transport; covered by a sensitivity run.
- **Price-taker assumption:** our requests don't affect pool capacity. Spot prices are constant at a swept discount.
- Storage, registry and object-store request costs are excluded.
- CORE scope is one zone, replicas within one instance, and TP attention.

---

## 14. Revision log

### Rev 4.6 (admission rule)

- **Real vLLM admits on the whole sequence.** From v0.19.0 on (including the pinned v0.32.0),
  `scheduler_reserve_full_isl = True` passes `full_sequence_must_fit` to `allocate_slots`. A waiting
  or preempted request then needs `ceil(num_tokens/bs)` blocks, less hits held by running requests,
  free before its first chunk is tested. AISim ports this rule. IL's old first-chunk rule is vLLM ≤ 0.18.
- New IL option `[scheduler] admission = "full_sequence"` (default) | `"first_chunk"` (`AdmissionRule`,
  SPOTLAB). The fixed-topology regression fingerprints pin `first_chunk`.
- With `full_sequence`, the failure-free check agrees within ±0.15% on every aggregate in all four
  runs (TPOT r1 was +8.8%). Preemptions match AISim request for request.
- **Residual:** after a decode preemption IL re-prefills to `prompt + output − 1` and needs one extra
  decode step. vLLM recomputes `num_tokens` in the resume step (`sched/scheduler.py:1129`). Follow-up.

### Rev 4.6 (Wave 2 merged)

- **Merged into IL:** admission `full_sequence` default (vLLM ≥ 0.19 rule, which AISim ports), patch 4 (driver flows, NIC protocol sub-caps, `set_edge_capacity`, external endpoints), patch 10 (cancel), patch 11 (committed tokens), patch 12 (resume step). The IL suite has 357 tests.
- **Merged into spotlab-core:** environment components and workload sources.
- **Merged into spotlab:** the driver, the three CORE policies and `spotlab-run`. Its failure-free output is bit-identical to `spotlab-ff`.
- **Pending:** wiring patches 4/10/11 into the driver (weight-load flows, timeout cancellation, TPOT/max-gap/T_gap).
- **Deviation from §10.2:** the sweep runner is a Python process pool around `spotlab-run`, not in-process rayon. It is simpler and isolates failures, and AIC data loads in about 0.5 s per run, which is negligible against run length.
- **Build:** a shared Cargo target directory via `tools/cargo_shared.sh` (see `docs/dev.md`).

### Rev 4.5 (first failure-free validation)

- Patch 2 and the `spotlab` crate are merged: `AisimPricer`, re-blocking, the request-form reader, the `spotlab-ff` runner, the Mooncake adapter and validation tooling.
- **IL + AisimPricer vs. AISim replay** (Llama-3.1-8B, H100 TP1, vLLM, Mooncake; `data/validation/ff-llama3.1-8b-h100-vllm-tp1/report.md`):
  - Aggregates agree within ±0.6% at moderate load.
  - 88–95% of requests have bit-identical TTFT and E2E.
  - The **one material difference** is the admission rule under KV pressure: AISim admits on the whole sequence, IL on the first chunk. It causes TPOT +3–9% when overloaded.
- `spotlab-ff` runs the 1 h, 4-replica trace in 5.4 s and is deterministic.
- Workspace layout corrected. The pinned-dataset systems root is `data/vendor/aisim_data_cache/systems/local-…`. AISim request ids are 1-based.

### Rev 4.4 (data adapters and environment fit)

- AgentX adapter follows AISim's `lower_trace` (exact match).
- AgentX needs ≥ 262k-context models.
- Eviction conversion and collector evidence recorded.
- Fit results: m=0 excised, severity is a sweep axis, per-AZ shapes are sweep points.
- Hazard notion fixed.

### Rev 4.3 (step-0 coverage)

- Pinned AISim dataset adopted as the primary op data.
- Recommended tuples recorded (§12.5).
- PP not needed for CORE (§8.8).
- Long-context extrapolation limitation added (§13).
- AWS shapes and the sliding-window caveat noted.

### Rev 4.2 (Wave 1 results)

- Patches 1, 3, 5, 6 and A1 are implemented and merged; the full suite passes (330 tests).
- Patch 1 extended with the P/D undelivered-output rule. Patch 5 signature is `(pool, worker)`, and decode pools return none.
- **AisimPricer verified bit-exact** against AISim replay's iteration predictor. GridPricer is not needed. aisim-core is a path dependency on `third_party/aisim`.
- Prefill KV encoding specified (prefix tokens only). Measured load times added.
- Patches 10 (cancel) and 11 (committed tokens) added from `docs/schemas.md`.
- §5.6 now defers to `docs/schemas.md`. O1 formats aligned with it.

### Rev 4.1 (verification pass on rev 4)

**Closed-loop units and sessions:**

- Closed-loop SLO unit defined: a session is SLO-satisfying iff all of its turns are, and T_sess_max is defined.
- **Idle-gap policy** added (default `split_idle` at 30 min). Without it, AgentX session p95 is 86.9 h, which made the window rules unmeetable.
- Session abandonment defined.
- Latency thresholds (L, T_abandon, T_gap) defined.

**Estimators and windows:**

- §6.2 post-t_end rule: the simulation continues unchanged and only accounting is restricted. This removes the tail biases.
- §6.4:
  - victim ages from an environment-only simulation;
  - costing window includes the refund horizon before t₀;
  - shock clusters as events;
  - error term stated as O(E_π[λ_r²] · D), and F2's burstiness axis excluded at first-order points;
  - selection/held-out halves.
- c_A defined on selection seeds.
- CVaR blocks by session start.

**Runtime and interfaces:**

- Kill ordering drains IL's failed-request delivery before `on_kill`.
- `Availability` gets `on_event` and keyed launches. `LaunchDecision` semantics defined.
- Notice draws keyed for CRN.
- Notice sequence (drain before re-route) aligned with §8.2.
- NIC capacity changes are owned by the driver.

**Scope and feasibility:**

- CORE network claim 2 corrected to concurrent weight-load contention; peer-load vs. handoff contention moved to T2.
- Instance packing rules.
- Model fixed per experiment.
- Per-GPU feasibility.

**Facts:**

- Patch 6 narrowed: `node_of` is already public.
- A1 also exposes `IterationDispatch`. The Rust step that records dispatch kind is named.
- AgentX gap statistics separated from `think_time`.
- SpotServe has 153 events.
- Main-turn median output is 615.5.
- Common-shock hazard formula uses regime-dependent severity.
- Identifiability wording.
- Control variates made exogenous.
- Consistency scope excludes online correction.

**Diagrams and build order:**

- Runtime diagram has availability inputs and a color legend.
- Build-order wording; missing T2 items listed.

### Rev 4

**Scope:**

- MoE in scope, with EP searched (CORE within an instance; DP-attention T2; wide EP deferred with PP).
- Attention/FFN disaggregation stays out of scope.

**Modularity:**

- §2 design principles.
- Generic workload schemas, adapters and policies (context, re-blocking, closed-loop release).
- Pluggable eviction process, victim mapping and availability with contracts and CRN keying.
- Pluggable provider model (pricing, billing, notice, transfer, capacity); AWS moved to the §12 catalog.
- All dataset and provider specifics moved to §12.
- F7 robustness figure.

**Estimation:**

- "Exact" claims retracted.
- Costed window, warm start with non-refund-eligible initial instances, refund tail and censoring defined (§6.2).
- Long-horizon applicability thresholds, replication, CIs and budget rule (§6.3, §10.2).
- First-order estimator made rigorous and promoted to the CORE low-hazard estimator (§6.4).
- Stratified windows rewritten correctly and moved to T2 (§6.5).

**Metrics:**

- Units for closed-loop (sessions, candidate-independent denominator).
- Q(L) defined.
- Timeout semantics.
- Regret, selection, CIs and CVaR fully specified (§7).

**Environment:**

- Trace conversion semantics R1/R2 with a clustering bracket.
- Common shock at fixed hazard.
- Burstiness axis defined.
- Fitting identifiability; leave-one-trace-out check.

**Runtime:**

- `SessionSource` separated from `EventStream`.
- Ordering at equal timestamps.
- `on_kill` takes ids (the buffer owns requests).
- `RankBatch` defined.
- NIC as total plus per-protocol sub-cap edges.
- Burst modeled as a scheduled capacity change (the "baseline after ~10 s" rule removed as wrong).
- Replay policy keeps the instance until the provider kill.

**Facts corrected:**

- AgentX request count (98,827) and fields.
- AgentX context exceedance.
- AgentX license (Apache-2.0).
- `ForwardPassMetrics` public path and nesting; ms units.
- Dispatch kind not public (patch A1).
- `Engine` needs a memory-graph accessor (`MemoryGraph::node_of` itself is public).
- Llama-3.1-70B TOML missing in IL.
- p5 IP bandwidth (up to 800 Gbps of 3,200).
- AWS burst duration.
- Hazard sweep top (~30).
- Spot discount range (30–80%).
- Gap vs. Spot Advisor (~200–1,700×).
- 405B weights (~812 GB; fits 8×H200; FP8 fits 8×H100).
- vLLM/SGLang PP semantics.
- jemalloc consequence (compile error).
- AIC file counts.
- Router description.

**Consistency:**

- All 57 internal-consistency findings addressed, including:
  - build-order tiering;
  - O3/F6;
  - input IDs;
  - patch 5 scheduling;
  - PP decision placement;
  - diagram edges and colors;
  - undefined terms (glossary).

### Rev 3

- Long-horizon direct simulation made primary.
- Eviction traces replayed and used for fitting.
- Agentic closed-loop workload added.
- PP options costed and deferred.

### Rev 2

- Two adversarial reviews (modeling; source-verified).
- AISim timing via `ForwardPassMetrics`.
- IL placement and flow patches.
- Billing initiator rules.
- Held-out seeds.
- Scope narrowed (since revised).

### Rev 1

Initial architecture.
