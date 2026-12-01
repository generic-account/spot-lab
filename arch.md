# SpotLab architecture

Working name: **SpotLab**. A CPU-only, trace-driven simulator for the economics of serving LLMs on preemptible (spot) instances, including recovery and network contention. It is a fork of [Doubleword Inference Lab](https://github.com/doublewordai/inference-lab), with calibrated timing reused from [NVIDIA AISim](https://github.com/ai-dynamo/aisim).

This document describes the target system. Each part is tagged as core (course report) or extension. Revision 2 incorporated two adversarial reviews: modeling validity and claims checked against source. Revision 3 changed the following, and §12 logs everything:

- Long-horizon direct simulation is the primary estimator.
- Eviction traces are replayed directly and also used to fit a regime-switching model.
- AgentX agentic sessions are added as a closed-loop workload.

## Legend

| Tag | Meaning |
|---|---|
| **[CORE]** | Tier 1: needed for the course report (Dec 4–11, 2026). Ordered by the cut-line in §10. |
| **[T2]** | Tier 2: if time allows before the report |
| **[T3]** | Tier 3: after the course |
| **[UP]** | Already exists upstream in Inference Lab (IL), possibly with a small patch |
| **[AIS]** | Reused from AISim / AIConfigurator |

Pinned upstreams:

| Project | Commit | License |
|---|---|---|
| Inference Lab | `b4782585a9e3c416b391f563d8f789e7d927d928` (fork base, branch `main`) | MIT |
| AISim | `8d4c500a1c618b0259ab494a07ee4ae4a47b758b` (optional Cargo git dependency; the Python SDK at the same commit compiles timing specs) | Apache-2.0 |
| AIConfigurator | `6cd6f9686ab7de6e8fb28171d6e350ee0aa4ed39` (`systems/` silicon parquet, 99 MB, 736 files, no Git LFS) | Apache-2.0 |

---

## 0. Changes from the proposal

The October proposal promised:

- arbitrary heterogeneous sharding across providers,
- a model DAG with roofline costs,
- a custom simulator,
- beam search with layer-boundary refinement and dominance pruning.

This project narrows that deliberately, following course feedback:

| Proposal | This project | Why |
|---|---|---|
| Multi-provider, heterogeneous accelerators per layer | One provider (AWS), one AZ (T2: two AZs); hardware differs **between** prefill and decode, not within a role | Typical deployments; credible price and interruption data exist only for AWS |
| Roofline on a model DAG | Calibrated AISim operator timing (measured "silicon" data) | Roofline estimates are not credible for absolute economic claims |
| Custom simulator | Fork of a tested simulator plus a calibrated timing model | Reuse; a request-level engine already exists and its kill/replay semantics have been verified |
| Beam search plus dominance pruning | Exhaustive enumeration of legal configurations (runs are cheap); a **failure-aware vs failure-agnostic regret** analysis; T2 multi-fidelity screen with a measured search gap | The question is whether failure-awareness changes the decision. The search algorithm is secondary. |
| Objective: $/delivered token subject to constraints | Families of Pareto fronts over cost, latency and completion, plus $/SLO-satisfying request | Avoids an arbitrary scalar objective |

Unchanged from the proposal: the cost-per-useful-output objective (replays excluded), migration vs. recomputation within the warning window, shared network contention between recovery and inference, billing rules, correlated interruptions, and standby capacity.

---

## 1. Scope

**In scope:**

- AWS, one region and one AZ.
- Standard 1-GPU and 8-GPU instances.
- Prefill/decode (P/D) disaggregation or an aggregated deployment.
- Each role has its own instance type, TP, replica count, market mix (spot or on-demand), standby and recovery policy.
- **CORE: every replica fits within one instance** (TP ≤ GPUs per node, PP = 1).
- Dense models; 1–2 models (e.g. Llama-3.1-8B and 70B).
- Spot warnings and kills, replay, P/D handoffs under warning, replacement weight loading on a shared flow network.
- Real billing rules.
- Regret analysis between failure-agnostic and failure-aware choices.

**Out of scope:**

- Different hardware inside one role.
- Per-layer heterogeneous sharding.
- Packet-level simulation.
- MoE- or attention/FFN-disaggregation-specific features.
- Multi-provider deployments.
- PP: options and costs are in §9.6. Which level to build is **decided after the CORE baseline works**.

---

## 2. Report figures (pre-registered)

Everything in CORE must feed one of these figures. Anything that feeds none of them is T2 or later.

| # | Figure | Feeds on |
|---|---|---|
| F1 | **Break-even map.** Cost per SLO-satisfying request vs. per-instance hazard (log-swept), one curve per spot fraction / standby / policy, with the all-on-demand line. The share of cost refunded under the first-hour rule is shaded. | §4 long-horizon estimator, billing, policies |
| F2 | **Regret of failure-agnostic choice.** The configuration chosen without failures, evaluated with failures, minus the failure-aware optimum, vs. hazard and burstiness at matched hazard. Plus Pareto fronts at two hazard levels. | enumerator, §4, held-out seeds |
| F3 | **Event severity and the network.** Marginal cost, TTFT/max-gap impact and recovery duration per event, vs. cluster size k × NIC tier × weight-load source × workload (Mooncake chat vs. AgentX long-context). Includes warned P/D handoffs and contention between weight loading and handoffs. | event-conditioned runs (explanatory), flows |
| F4 | **Policy comparison.** Drain vs. Replay vs. Overprovision+on-demand fallback (T2: per-request migrate/recompute hybrid) across regimes, including a stress regime where drain fails (§9.5). | policies |
| F5 | **Validation.** AISim consistency, independent benchmark points, invariant summary, additive-breakdown vs. full-simulation gap ("how much timing matters"). | §7 |
| F6 | **Real-history case studies.** Each candidate's cost and latency under replayed SkyPilot AZ histories (and SpotServe g4dn), plus fitted model vs. replay at the trace's own hazard. | §5 replay + fitting |

---

## 3. End-to-end pipeline

```mermaid
flowchart LR
  classDef input fill:#eef,stroke:#557
  classDef core fill:#dfd,stroke:#393
  classDef t2 fill:#ffd,stroke:#aa3
  classDef t3 fill:#fdd,stroke:#a55,stroke-dasharray: 4 3
  classDef ext fill:#fde,stroke:#a36
  classDef out fill:#eee,stroke:#555

  subgraph IN[Input artifacts]
    I1[Workload traces<br/>Mooncake JSONL, AgentX sessions]:::input
    I2[Eviction traces<br/>SkyPilot counts, SpotServe g4dn<br/>+ Spot Advisor type ordering]:::input
    I3[Cloud catalog<br/>prices, instance and NIC specs,<br/>billing rules]:::input
    I4[Model specs<br/>IL TOML + AISim model id]:::input
    I5[AIC silicon parquet]:::input
    I6[Experiment spec<br/>space, policies, regimes, seeds,<br/>SLO vectors, run modes]:::input
    I7[Published benchmarks<br/>validation only]:::input
  end

  subgraph PREP[Offline preparation]
    CONV[Trace converters and loaders]:::core
    FIT[Environment model fitting<br/>regime-switching params]:::core
    P3[Timing compiler + coverage<br/>compiled specs or grid]:::core
    P4[Enumerator + static feasibility]:::core
    PLAN[Run planner<br/>candidate x mode x regime x seed]:::core
  end

  subgraph SRC[Lazy streams]
    WS[Workload streams<br/>replay, splice, closed-loop sessions]:::core
    ES[Environment streams<br/>trace replay or fitted model<br/>+ common shock]:::core
  end

  RT[Simulation runtime: one run<br/>SpotLab driver + IL engine<br/>pricer, flows, policies, billing meter<br/>modes: failure-free, long-horizon,<br/>stratified windows, event-conditioned]:::core

  subgraph EVAL[Evaluation]
    EST[Estimators<br/>long-run averages, stratified reweighting,<br/>additive breakdown]:::core
    PAR[Pareto, regret, CVaR<br/>selection vs held-out seeds]:::core
    VAL[Validation<br/>invariants, AISim consistency, benchmarks,<br/>model vs replay, breakdown gap]:::core
    MF[Multi-fidelity search]:::t2
    BO[Bayesian or successive halving]:::t3
  end

  AREF[AISim native replay<br/>consistency reference]:::ext

  subgraph OUT[Output artifacts]
    O1[Raw run artifacts]:::out
    O2[Ledger]:::out
    O3[Figures F1-F4, F6]:::out
    O4[Validation report F5]:::out
  end

  I1 --> CONV
  I2 --> CONV
  CONV --> WS
  CONV --> ES
  CONV --> FIT
  FIT --> ES
  I3 --> ES
  I3 --> P4
  I3 --> RT
  I4 --> P3
  I4 --> P4
  I5 --> P3
  P3 -->|coverage gates tuples| P4
  P3 -->|compiled specs| RT
  I6 --> P4
  I6 --> PLAN
  P4 --> PLAN
  PLAN --> RT
  WS -->|arrivals| RT
  RT -.->|completions, closed loop| WS
  ES -->|pool events| RT
  RT --> O1
  O1 --> EST
  EST --> O2
  O2 -.->|runtime infeasibility from failure-free runs| PLAN
  O2 --> PAR
  PAR --> O3
  O1 --> VAL
  AREF --> VAL
  I7 --> VAL
  VAL --> O4
  O2 -.-> MF
  MF -.-> PLAN
  O2 -.-> BO
  BO -.-> PLAN
```

### Input artifacts

| ID | Artifact | Source | Tier |
|---|---|---|---|
| I1a | Mooncake FAST'25 traces: `timestamp` ms, `input_length`, `output_length`, `hash_ids` (512-token blocks). Conversation and tool&agent, about 1 h each. Open-loop chat/API workload. | kvcache-ai/Mooncake `FAST25-release/` | [CORE] |
| I1b | **SemiAnalysis AgentX** Claude Code sessions: 393 sessions, ~135k requests, median ~142k input / 444 output tokens. Arrival/completion times, conversation and subagent IDs, session-scoped chained hashes in 64-token blocks. AISim (`scan_weka_requests`) and BLIS already parse this "weka" format. Long-context, **closed-loop** agentic workload. License to be checked; it is an Anthropic-model workload replayed on open models (stated). | HF `semianalysisai/cc-traces-weka-062126` | [CORE] |
| I1c | Long trace with a daily cycle, used only for its rate shape (Azure LLM inference / BurstGPT; duration and schema to be verified) | public | [T2] |
| I2 | **Eviction traces.** SkyPilot spot-traces (p3.2xlarge V100, 2023, 5-min node counts, 3 AZs, 13–18 days) and SpotServe `g4dn.csv` (~10.8 h add/remove events). Converted once into pool events (§5.3). Used for **direct replay** (case studies, F6) and for **fitting** the environment model. Spot Advisor buckets are used only for **relative ordering between instance types** (§5.4). | repos and AWS JSON | [CORE] |
| I3 | AWS on-demand price JSON (us-east-1, 2026-11-24). Spot discount is a **swept** parameter (40–80%), not taken from stale data. Instance specs: GPUs, HBM, intra-node fabric (NVLink vs. PCIe), NIC **baseline and burst** Gbps, EFA vs. ENA capacity. Billing rules (§6). | AWS | [CORE] |
| I4 | Model architecture (layers, heads, KV layout, weight bytes, max context) plus the AISim model id | IL `configs/`, AISim | [CORE] |
| I5 | AIC silicon operator tables, read at runtime by the compiled engine. Published vLLM/SGLang/MLPerf points with error bars, used **only** for independent validation. | AIConfigurator `aic-core/src/aiconfigurator_core/systems` | [CORE] [AIS] |
| I6 | Experiment spec (TOML): search space, policies, hazard and clustering grid, seeds (selection vs. held-out), **pre-registered** SLO vectors (TTFT = a + b·input_tokens, TPOT bound, max-gap bound), measurement window | hand-written | [CORE] |

### Preparation stages

| ID | Stage | Output | Tier |
|---|---|---|---|
| P1 | **Workload streams** (§5.6): Mooncake replay and splicing, AgentX session composition with closed-loop turns. A context filter, the same for every configuration, drops requests over the model's max context and reports the fraction dropped. Stable `logical_request_id`s. Prefix hit rates are always **computed**, never input. | streamed | [CORE] |
| P2 | **Environment streams** (§5): trace replay (converted SkyPilot/SpotServe pool events), the fitted regime-switching compound model with a common shock, block-bootstrap splices [T2], and an event-conditioned injector (k instances at t). Plus the **fitting script** that estimates model parameters from the traces. | streamed; `env_fit.json` | [CORE] |
| P3 | **Timing compiler + coverage.** Runs the AISim Python SDK once per key `(model, gpu, backend, backend_version, precision/quant, TP, kv_block_size, worker_type, database_mode, nextn)`. Clears the absolute `systems_path` so the data directory is supplied at runtime. Writes a `coverage.json` that records the dispatch kind, `mixed_ops_supported`, silicon vs. analytical provenance, and the supported batch/context range. **Runs first** (§10 step 0): which tuples survive determines the hardware story. | `timing/<key>.bin`, `coverage.json` | [CORE] [AIS] |
| P4 | **Enumerator + static feasibility** (§8). Only configuration-level, seed-independent checks. | `candidates.parquet` | [CORE] |

### Output artifacts

| ID | Artifact | Contents |
|---|---|---|
| O1 | Raw run directory | `requests.parquet`: id, arrival, attempts, TTFT, TPOT, **max inter-token gap and stall count**, E2E, status (`completed`/`timed_out`/`censored`), delivered unique tokens, per-attempt cached tokens, recovery history. `instances.parquet`: lifecycle timeline with billable intervals by category, initiator, market, AZ, slot index. `flows.parquet`: class, bytes, start/end, cancelled, deadline met. `instance_events.jsonl`. `manifest.json`: commits, config hash, stream specs and seeds, timing keys, router, AIC data hash, wall time. |
| O2 | Ledger | One row per (candidate, regime, seed). Columns: steady-state cost rate, per-event marginal costs by cluster size, decomposed cost and metrics, status (`ok` / `infeasible(reason)` — **failure-free only** / `error`). |
| O3 | Figures F1–F4 | §2 |
| O4 | Validation F5 | §7 |

---

## 4. Estimation strategy [CORE]

**Principle:** cost is not computed as "base + penalty". It **emerges** from one simulation:

```
environment stream ─► victim mapping ─► one discrete-event simulation ─► instance timelines + request outcomes ─► bill(timelines) ─► unit costs
```

Overlapping recoveries, degraded fleets, bursts during busy periods, closed-loop session delays and refunds on short-lived replacements all appear automatically. The only modeling choices are the environment stream (§5), the workload stream (§5.6) and the billing function (§6). All three are swappable.

The three estimators, and how they relate:

| Estimator | Role | Validity |
|---|---|---|
| **Long-horizon direct simulation** | **Primary.** Long workload stream × long environment stream, run straight through. Long-run averages are taken over the measurement window. The same environment realization is shared across candidates (common random numbers); seeds are replicated for CIs. | Exact up to the models; captures all timing structure |
| **Stratified windows** | Variance reduction for low-hazard regimes, where even a week holds almost no events. Cut the timeline into windows of length W: `E[C_W] = Σ_n P(N_W = n) · E[C_W \| N_W = n]`. n = 0 is the failure-free run. For n ≥ 1, simulate event sequences drawn **from the same stream** conditioned on n events in the window, with their real relative timing. Weight by P(N_W = n) from the model, or empirically from the trace. | Exact within windows. Assumes recovered state at window start: choose W ≫ recovery time and extend runs until recovery ends. Not used when capacity outages are long (carry state with long runs). |
| **Additive breakdown** (event-conditioned runs) | **Explanatory only.** Paired runs from the same warm state, with and without a k-instance event: "an isolated k-loss costs $ΔC_k and Δ stall". | First-order. Its gap from the direct simulation, at matched hazard, measures **how much timing matters** (superadditivity of near-coincident events). That gap is reported in F5 and feeds direction G. |

Runtime is measured in build step 0 before sweeps are sized. The rough audit figure, a few seconds per simulated hour for a small fleet with the roofline, is not used for planning, because AISim pricing may be slower.

---

## 5. Environment model [CORE]

### 5.1 Exogenous inputs, computed outcomes

| Quantity | Depends on deployment? | Treatment |
|---|---|---|
| Arrivals, lengths, prefix identities | no | input stream |
| Prefix-cache hit rate | yes | computed |
| AWS reclaim events in a pool | no (price-taker assumption, documented) | generated per pool |
| Which of **our** instances die | yes | victim model |
| Replacement capacity after a reclaim | coupled to reclaim events | conditional unavailability window (§5.3) |
| Replacement ready time | partly (weight-load flows) | computed |

### 5.2 Victim model

- **Pool** = instance type × AZ × market.
- **Semantics: fraction.** Each pool event has a severity f. Every one of our live instances in that pool is hit iff `U[slot, event] < f`. The calibrated quantity is the **per-instance hazard** h = λ_pool · E[f]. A count-based reading (where the per-instance hazard depends on unknown pool size) is not used.
- **Slot identity.** Instances are indexed by launch order within a pool, and a replacement takes the lowest free index. `U[slot, event]` comes from a counter-based RNG keyed by `(seed, pool, slot, event_id)`, so two deployments that both occupy slot i get identical draws. This gives common random numbers until fleets diverge, and degrades gracefully after that.
- **Common shock across pools.** A shared market process emits events. Each pool sees an event with probability ρ_pool, using shared uniforms. ρ = 0 gives independent pools; ρ > 0 gives correlated cross-type loss. Cross-type correlation is unknown, so ρ is a swept knob.
- Standby spot instances are subject to the victim model.

### 5.3 Environment sources

Eviction traces are used **both** ways:

- **Replay** answers "what would this deployment have cost during that real history?"
- **The fitted model** answers sweeps and inferential questions.
- Comparing the two at the trace's own hazard checks the model (F6).

| Source | What | Use | Tier |
|---|---|---|---|
| `TraceReplay` | Converted SkyPilot pool events: a 5-min count drop becomes an event with severity = drop / live-before, time jittered uniformly within the bin; zero-count periods become capacity-unavailable windows. SpotServe removes map one-to-one. Warning lead is drawn from the lead distribution. | Case studies (F6). One realization per AZ, so seeds vary only victim draws and within-bin jitter: **not inferential**. | [CORE] |
| `RegimeCompound` (the main model) | A hidden regime per pool (e.g. calm/turbulent, a Markov chain, optionally modulated by time of day) sets the event rate. Each event has severity f ~ regime-specific distribution. A **common market shock** emits events seen by pool p with probability ρ_p (shared uniforms). Nests the special cases: 1 regime + small f = Poisson; large f = simultaneous clusters; regime switching = "quiet for days, then a burst"; ρ > 0 = cross-type correlation. | Sweeps (F1, F2, F4). Scale (hazard) and shape (burstiness at matched hazard) are varied independently. | [CORE] |
| `EventConditioned(k, t₀)` | k instances at t₀ from a warm state | Explanatory breakdown (F3) | [CORE] |
| `BlockBootstrap` | Splices real trace segments into long histories while keeping local burst structure | Long real-data case studies | [T2] |
| `Hawkes`, renewal (Weibull gaps), age-dependent hazard | Self-excitation, regular vs. irregular spacing, interaction with the first-hour refund | Sensitivity | [T2] |

**Rescaling real traces is not neutral.** Stretching time stretches the bursts; random thinning weakens clustering. Hazard sweeps therefore use the model, which varies rate at fixed shape. Real traces stay at their own hazard.

**Statistics** are defined on the **per-instance loss process of a reference fleet of N_ref instances**, with a stated window w:

- per-instance hazard h (the matched quantity);
- **P(≥2 of our instances lost within 120 s)**, the operational clustering metric, because it is what defeats warning-time recovery;
- cluster-size distribution;
- Fano factor at window w.

At pool-event level, compound Poisson has CV = Fano = 1. Burstiness only appears in our losses.

**Replacement availability.**

- After a reclaim in pool p, replacements in p are unavailable for a window drawn from a distribution, fitted where possible to zero-capacity durations in SkyPilot, otherwise swept.
- On-demand fallback has its own availability probability and delay, swept. On-demand p5 capacity without reservations is not guaranteed.

**Warning signal.**

- Lead time L ~ distribution; nominal 120 s, with a probability of being shorter or zero.
- [T2] An optional earlier rebalance signal (probability p, lead L_r) for proactive replacement.
- Out of CORE otherwise.

### 5.4 Calibration stance

- **Per-instance hazard is the primary independent variable**, log-swept from about 1e-3 to 10 per instance-day. Results are reported as regime maps. No single "realistic H100 hazard" is claimed.
- **Spot Advisor** is used only for relative ordering between types. Its buckets are trailing-month regional aggregates of reclaim frequency, and converting them to a per-instance-day hazard depends on unknown instance lifetimes. The apparent 100–1000× gap against SkyPilot may be largely a units artifact; we do not resolve it.
- **Fitting `RegimeCompound`.**
  - Maximize the likelihood of the 5-min counts per AZ, with an explicit assumption about where events fall within each bin. Account for exposure: events per **live**-node-time; us-east-1f sits at 0 nodes most of the time.
  - Select the number of regimes by held-out likelihood and by matching operational statistics: P(≥2 losses within 120 s) for a reference fleet, the cluster-size distribution, and the Fano factor at window w.
  - Compare against the coincidence rate expected under independence at 5-min binning.
  - Severity at fleet sizes beyond 4 nodes cannot be identified from 4-node data, so the severity distribution's tail is swept around the fitted center rather than trusted.
- **No time compression** in stochastic runs.
- Hazard that depends on instance age is a swept sensitivity (flat vs. elevated early life), because the first-hour refund makes conclusions depend on it.

### 5.5 Stream interface

```rust
trait EventStream {               // exogenous: output is a pure function of (spec, seed); never depends on pull pattern or sim state
    type Event;
    fn peek_time(&self) -> Option<f64>;
    fn next(&mut self) -> Option<Self::Event>;
}
trait ClosedLoopSource: EventStream { fn notify(&mut self, c: &Completion); } // [CORE] agent sessions; never for the environment
```

- Adapters: `merge`, `time_window`, `thin`, `scale_rate`.
- [T2] `tee`/`--dump-events` and content hashing.
- The manifest records stream specs and seeds, which is enough to regenerate any run.

### 5.6 Workload streams [CORE]

The design is not built around any single trace's length. Long workloads are composed from sources:

| Source | What | Tier |
|---|---|---|
| `MooncakeReplay` | The 1-hour traces as recorded (open-loop) | [CORE] |
| `MooncakeSplice` | Concatenates hours with shifted timestamps and a **fresh hash namespace per copy**: realistic reuse within a copy, none invented across copies. Repeats the same hour, so there is no daily cycle. | [CORE] |
| `AgentXSessions` (closed-loop) | Sessions start from an arrival process (Poisson or rate-modulated) and are drawn with replacement from the 393 sessions, each with a fresh hash namespace. Within a session, turn k+1 is released when turn k completes plus the recorded **think/tool gap** (completion → next arrival in the trace). Subagent branches run concurrently as recorded. A stall from an eviction therefore delays the rest of the session, which is the realistic agentic effect. 64-token hashes split into 4 × 16-token blocks. Context cap per model applies. | [CORE] |
| `MooncakeResample` | Groups requests by shared prefix chains and resamples whole groups with a fitted bursty arrival process: fresh, non-repeating, any length | [T2] |
| Daily-cycle modulation | Time-warps any open-loop source so its rate follows a long trace's daily shape (I1c). Needed for "evictions during busy periods" correlation studies. | [T2] |

Workload and environment streams are independent unless a study explicitly couples them through time-of-day modulation of both (T2), which must be stated.

Prefix hit rates are computed by the simulated caches. Mooncake rates are lower bounds (512-token sharing granularity; 512→16 expansion capped at `input_length`).

---

## 6. Billing [CORE]

**Simulated meter** (used for event-conditioned and full stochastic runs). Instance timeline:

```
pending (unbilled) → running (billed from here) → boot + container pull (const) → weight load (flow) → engine init (const per model/TP) → ready → [warned] → killed | terminated | censored
```

The boot and init constants are swept, citing values reported in the ShuntServe and SpotServe papers.

**AWS rules (Linux):**

| Situation | Bill |
|---|---|
| Normal running | Per-second, 60 s minimum |
| Spot, **interrupted by AWS** within the first hour | **No charge** |
| Spot, interrupted by AWS after the first hour | Per-second |
| Any termination by us: policy action, scale-down, standby retirement, horizon end | Billed (user-initiated) |

- **initiator = AWS iff the kill comes from the environment stream.** Policies may not terminate a warned instance early. If a policy does, it is billed as user-initiated and forfeits the refund, and unit tests cover this.
- **Censored instances** (still alive at the end of the measurement window) are billed pro-rata on the time inside the window.
- The refund falls out of the simulated timelines (AWS-initiated kills at age < 1 h). Results report the refunded share separately.
- **Analytical billing cross-check:** the expected bill per instance-hour implied by the hazard (and age profile), including refunded first hours and replacement churn. It is compared against the simulated meter, as a unit-level sanity check.

**Costs and units:**

```
C_total     = Σ_instances bill + cross-AZ bytes × $0.01/GB each direction (T2 multi-AZ; 0 within one AZ)
$/SLO-req   = C_total / (N_arrived · Q(L))      # headline; Q over ALL arrivals in the window; undefined if Q = 0
```

- Q(L) checks a pre-registered vector: TTFT ≤ a + b·input_tokens, TPOT ≤ x, max gap ≤ g, completed.
- Secondary units: $/completed unique request and $/delivered unique token, always shown alongside **work-weighted completion**, so that dropping heavy requests cannot look cheap.
- Bills are itemized as serving, idle, standby, boot/load/init, warned, refunded.

---

## 7. Validation and invariants [CORE]

| Check | Kind |
|---|---|
| Flows: bytes conserved; shared NIC halves rates; disjoint paths independent; uplink conserved; cancel reallocates; recovery-flow completions delivered; flows on killed workers cancelled | unit |
| Replay: no duplicate completions or tokens; ids and arrival preserved; `first_token_time` correct for **D killed** and for **P killed mid-handoff** (no undelivered first token survives) | unit |
| Kill: memory and flows released; no stale events; killing an already-retired worker is handled (state checked first) | unit |
| Clock edge cases §9.2 (each rule has a test) | unit |
| Billing: hand-computed timelines (AWS kill at 40 min = free; drain-then-terminate at 40 min = billed; 60 s minimum; censoring) | unit |
| Victim model: per-slot draws identical across deployments; generated h and P(≥2 in 120 s) match spec; paired-difference variance reduction measured | statistical |
| Additive breakdown vs. long-horizon simulation at matched hazard (the gap is reported as the timing effect); stratified-window estimate vs. direct simulation where both are tractable | F5 |
| Fitted `RegimeCompound` vs. `TraceReplay` at the trace's own hazard: outcome distributions agree | F6 |
| Closed-loop sessions: no turn is released before its predecessor completes; think gaps preserved | unit |
| No-failure IL + AISim pricer vs. AISim replay, same trace and config, with scheduler parameters pinned (§9.3). Labeled **consistency**, not validation. | F5 |
| 2–3 published benchmark points per kept tuple, with error bars | **independent validation**, F5 |
| Determinism: same seed gives byte-identical artifacts | regression |

---

## 8. Search, feasibility and statistics

### 8.1 Feasibility

**Static** (enumerator, configuration-level):

- Weights / TP + workspace + KV for one maximal (filtered) request must fit in HBM.
- TP divides attention and KV heads.
- TP ≤ GPUs per node.
- The P3 tuple exists with **silicon** coverage, and with `mixed_ops_supported` whenever chunked prefill mixes are enabled.
- Instance types exist; prefill/decode KV layouts are compatible.

**Runtime status:**

- `Infeasible(reason)` is decided **only in the failure-free run**. It is per candidate and independent of seed.
- Any failure-induced inability to serve (no capacity, buffer timeouts) is a **valid outcome** (low completion, high cost), never "infeasible".
- `Error(trace)` means an invariant violation or panic: a bug. Errors stop sweeps in debug mode.

### 8.2 Search

| Stage | What | Tier |
|---|---|---|
| S0 | Exhaustive over feasible candidates, run in-process with rayon so the AIC database cache is shared. `runs = candidates × (1 failure-free + regimes × seeds long-horizon [or stratified windows])`, plus a small explanatory set. Run time is measured before the grid is sized. | [CORE] |
| S0b | Pareto and regret post-processing (§8.3). Failure-agnostic = failure-free run; failure-aware = long-horizon / stratified estimate at (hazard, shape). | [CORE] |
| S1 | Multi-fidelity: steady-state screen, then promote to event runs **without** pruning candidates dominated only in the failure-free case. Report search gap and speedup vs. S0. | [T2] |
| S2 | Bayesian / successive halving if S0/S1 is too slow; static feasibility defines the space. | [T3] |
| S0c | AISim Sweeper recommendation mapped into our space, as a sanity reference only (objectives are not commensurable) | [T2] |

### 8.3 Statistics

- **Seeds split** into selection seeds (choose optima) and **held-out** seeds (report), to avoid winner's curse.
- **Headline:** regret = cost_failure-aware-eval(failure-agnostic choice) − cost(failure-aware choice), with paired common-random-number bootstrap CIs.
- Per candidate, report mean, p90 and CVaR₉₀ of cost.
- Latency quantiles are pooled per candidate across seeds.
- SLO vectors are pre-registered (I6). TTFT bounds scale with prompt length.

---

## 9. Runtime architecture

```mermaid
flowchart TB
  classDef core fill:#dfd,stroke:#393
  classDef up fill:#def,stroke:#369
  classDef t2 fill:#ffd,stroke:#aa3
  classDef ais fill:#fde,stroke:#a36

  subgraph SRC[Streams]
    WS[Workload stream]:::core
    ES[Environment stream]:::core
  end

  subgraph DRV[spotlab crate: driver]
    CLK[Clock loop<br/>min of stream peeks, timers, engine events]:::core
    VIC[Victim model<br/>per-slot RNG]:::core
    INV[Instance manager<br/>lifecycle, placement, instance to IL node]:::core
    POL[RecoveryPolicy hooks]:::core
    BUF[Request buffer<br/>lazy arrivals, resubmission, timeout]:::core
    WL[Weight-load orchestrator]:::core
    BILL[Billing meter]:::core
    RECS[Recorders]:::core
    PR[AisimPricer or GridPricer]:::core
  end

  subgraph IL[Inference Lab fork]
    ENG[Engine API<br/>submit, step, advance_to, add_worker_at,<br/>join_worker_at, drain, kill, submit_flow]:::up
    SCH[Schedulers + KV + prefix cache]:::up
    HO[P/D handoff]:::up
    MG[MemoryGraph + Flows]:::up
    SC[Compute engine step cost]:::up
    HOOK[StepPricer hook]:::core
  end

  AIS[aisim-core Engine<br/>from_spec_bytes, forward_pass_time_ms]:::ais

  ES -->|pool events| CLK
  CLK --> VIC
  VIC -->|warn and kill our instances| INV
  CLK -->|step, advance_to| ENG
  INV -->|drain, kill, add_worker_at, join| ENG
  INV -->|on_warning, on_kill, on_ready| POL
  POL -->|replacements, standby promotion| INV
  POL -->|resubmission and reroute rules| BUF
  WS -->|arrivals| BUF
  BUF -->|submit lazily| ENG
  ENG -->|failed requests, progress kept| BUF
  ENG -.->|completions, closed loop| WS
  INV -->|launch replacement| WL
  WL -->|submit_flow, cancel_flow| ENG
  ENG -->|flow completions| WL
  WL -->|weights loaded| INV
  POL -.->|T2: migration flows| ENG
  ENG --> SCH
  SCH --> SC
  SC --> HOOK
  HOOK --> PR
  PR --> AIS
  SCH --> HO
  HO --> MG
  ENG --> MG
  INV -->|instance timelines| BILL
  BILL --> RECS
  ENG -->|completions, failures, flow records| RECS
```

### 9.1 Data model

| Entity | Key fields | Notes |
|---|---|---|
| `InstanceType` | GPU, GPUs per node, HBM, intra-node fabric (NVLink / PCIe), NIC baseline & burst Gbps, EFA Gbps vs ENA Gbps, on-demand $/h | Inline `[hardware]` tables (IL's catalog is embedded at build time and has no L40S) |
| `CapacityPool` | type × AZ × market | Unit that AWS reclaims from |
| `PoolEvent` | time, pool, severity f, warning lead, [T2] rebalance lead | Exogenous |
| `PhysicalInstance` | id, pool, **slot index**, timeline, initiator, billable intervals | Unit of billing and failure |
| IL node | exactly one per instance (CORE: replicas fit in an instance) | Enforced by `add_worker_at` and asserted via `MemoryGraph::node_of` |
| `RolePool` | role, instance type, TP, replicas, spot fraction, standby, policy | Every IL pool needs ≥1 worker at build time |
| `LogicalRequest` | id, arrival, prompt length & hashes, hidden target output, committed tokens, first-token time, attempts with per-attempt cache stats and gap boundaries | Delivered tokens come from completions plus `FailedRequest.request.num_output_tokens`, **never** from `IterationInfo` (emitted at pass start, rolled back on kill) |
| `Flow` | class, owner, namespaced id (`rec:`, `wl:`), bytes, endpoints, per-class cap, deadline [T2], weight [T2] | |

### 9.2 Clock semantics and edge cases

```
loop:
  t_ext = min(stream peek_times, pending kills/ready/timers, next arrival)
  if engine.next_event_time() <= t_ext: step engine; dispatch completions, failures, flow completions, worker events
  else: engine.advance_to(t_ext); apply external events at t_ext (rules below); policy hooks
```

Rules (each has a unit test):

1. **Arrivals are submitted lazily**, after engine events at time t, so that an arrival at a worker's join time is not failed with NoWorker. Closed-loop sources are notified on completion, so the next turn's release time is the completion time plus the think gap. Timed-out turns end their session, recorded as abandoned.
2. Engine events at t come before external events at t. IL's `push_first` puts kill reports first.
3. **All kills of one cluster event apply before any policy hook**, so a policy never re-routes onto an instance that is dying at the same instant.
4. Warn with lead 0: warn is processed, then kill, at the same t.
5. A pass that spans a kill does not commit; IL rolls back `last_pass`.
6. Warn or kill during boot/loading cancels the weight-load flows. If AWS initiated it within the first hour, it is free.
7. A warning lead that extends past the horizon is censored.
8. `kill_worker` is called only after checking `worker_state`. A worker that drained and retired already is a no-op, not an Error.
9. `advance_to` past a pending engine event is a bug and is asserted.

**Routing and admission.**

- One fixed router for CORE (least outstanding tokens with prefix affinity, IL's KV-aware router), recorded in the manifest.
- On warning, **all unstarted requests on the warned worker are re-routed immediately** as baseline behavior for every policy. This needs a scheduler accessor (patch list).
- The buffer holds requests when the entry pool **or** the decode pool has no active worker. In P/D, a prefill whose decode pool is empty fails at `start_handoff`.
- **Client timeout:** a request that waits beyond T_abandon (swept) is `timed_out`.

**Measurement window.**

- The fleet starts warm and ready. Initial provisioning is excluded from cost for every configuration alike.
- Metrics cover arrivals in [t_warm, t_end − t_drain]. The simulation runs until those requests resolve or time out.
- Cache warm-up happens before t_warm.

### 9.3 Timing: `StepPricer` hook [CORE] [AIS]

- **IL patch (small, no AISim types in IL):**
  - `ClusterSpec` gains `#[serde(skip)] pricer: Option<Arc<dyn StepPricer + Send + Sync>>`.
  - It is passed through `ClusterSpec::compute_engine` (`topology.rs:58-61`), which is used both at build time and by runtime `add_worker`.
  - It overrides `cost.time` next to `compute/engine.rs:311`.
  - `prices_linearly()` returns true when a pricer is set, which bypasses `time_correction`, DP skew and drafter overhead.
  - `StepCostModel` stays `Copy`. The speculative `measured_cost` table and a pricer are mutually exclusive (asserted).
- **`AisimPricer` (spotlab, cargo feature `aisim`):**
  - Builds one `aisim_core::perfmodel::fpm::ForwardPassMetrics` per rank, with `num_prefill_requests`, `sum_prefill_tokens`, `sum_prefill_kv_tokens`, `num_decode_requests`, `sum_decode_kv_tokens`.
  - Calls `Engine::forward_pass_time_ms` (pure Rust, loaded with `Engine::from_spec_bytes`).
  - Reproduces AISim's decode-KV encoding per dispatch kind (from `coverage.json`): Operations = requests × mean context including the current token; WholeModel = Σctx − batch.
  - The rank memo misses on almost every step, so the per-call cost is benchmarked. If needed, KV totals are quantized (with the error measured).
- **`GridPricer` (fallback, no aisim-core dependency):**
  - P3 exports a dense grid of AISim predictions over (prefill tokens, prefill KV, decode count, decode KV).
  - The pricer interpolates multilinearly and reports the interpolation error against direct calls.
  - Used if linking aisim-core is too slow to build or blows the memory budget.
- **Scheduler parameters are pinned to the compiled backend configuration:** max batched tokens, chunk size, block size. Tuples without `mixed_ops_supported` run with chunked-prefill mixing disabled, or are excluded.
- **Consistency claim scope:** "same predictor as AISim replay" holds only when AISim replay uses group iteration pricing with Operations dispatch. Otherwise the comparison is reported as approximate.
- **Runtime data:** the compiled spec loads the AIC parquet database from disk (≈0.5 s per engine, lazily). The `systems` path is passed at runtime and hashed into the manifest. One process with rayon shares the cache, because about 2 GB of RAM is free on the dev box.
- **[T2] speculative decoding:**
  - `nextn` is fixed per compiled spec.
  - Verification widths are passed as packed decode counts (Σ widths), and the Operations dispatch needs width = nextn + 1.
  - For dense models, AIC's "MTP" is a synthetic layer-scale, not an EAGLE drafter. It is labeled as such.

### 9.4 Network [CORE]

**Model:** a single `Flows` allocator, max-min progressive filling with latency before the first byte, per-flow caps and cancel.

**Topology per instance (node):**

- GPU↔GPU intra-node edges: NVLink for p5/p4d, **PCIe** for g6e/g7e (no NVLink).
- A **node-shared** NIC with separate **ENA** (TCP/S3) and **EFA** (RDMA) capacities.
- A non-blocking core.

**NIC model:**

- Sustained flows (longer than about 10 s) use **baseline** bandwidth, which matters for g6e: 2.5 Gbps baseline vs. 20 Gbps burst.
- [T2] Token-bucket burst credits.
- **Per-flow caps by class:**
  - TCP flows are capped at n_streams × 5 Gbps (AWS single-flow limit outside a cluster placement group; to be verified, and swept).
  - EFA KV transfers are capped at per-GPU EFA share.
- Sensitivity runs at 0.7× efficiency approximate transport overheads (slow start, short flows).

**S3 / weight source:**

- An explicit endpoint vertex (patch) with a per-client effective throughput, swept 1–10 GB/s, plus a deserialization rate.
- [T2] Peer loading from surviving replicas.

**Traffic classes:**

| Class | Tier | Note |
|---|---|---|
| P/D KV handoff | [UP] | Includes handoffs from **warned** prefill workers racing the kill |
| Replacement weight loading | [CORE] | |
| KV evacuation / decode migration | [T2] | Needs the migration patch. In CORE, evacuated KV could not be consumed (resubmitted requests re-prefill), so it is not modeled. |
| Offload tiers | [UP] | |
| PP activations | not flows | AIC's PP compilation already includes the P2P op; adding flows would double-count |

**Forward-pass collectives:** stay inside calibrated step time.

**CORE network claims are limited to:**

1. warned P/D handoffs competing with normal handoffs;
2. contention between weight loading and handoffs;
3. NIC tier (baseline vs. burst, ENA vs. EFA) effects on recovery.

Recovery evacuation vs. inference contention is a T2 claim.

### 9.5 Lifecycle and recovery

- **Warning:**
  - Mark the instance as warned.
  - Re-route its unstarted requests.
  - `drain_worker` stops admission.
  - Call `policy.on_warning`.
- **Kill:**
  - Kill every IL worker on the instance.
  - IL cancels handoffs, drops events, releases KV and rolls back the in-flight pass.
  - The driver cancels its own `rec:`/`wl:` flows that touch the instance.
  - Failed requests, with their progress preserved, go to the buffer.
- **Replacement:**
  - After the availability window (§5.3), launch with `add_worker_at(pool, FreshNode, ready_at = None)`, i.e. Starting with no join time.
  - Boot constant, then the weight-load flow to the new node, then the init constant, then `join_worker_at(id, t)`.
- **Standby:**
  - Pre-launched; weights resident (option) or not; subject to the victim model; billed.
  - Promotion = `join_worker_at` after a promotion latency (swept).
- **CORE policies:**
  - `Drain`: finish in-flight work until the kill; replay the remainder.
  - `Replay`: kill-like immediate resubmission at warning.
  - `OverprovisionFallback`: N+k standby plus on-demand fallback with availability delay.
- **[T2] policies:**
  - **Per-request migrate/recompute hybrid:** on warning, each in-flight decode transfers KV to a reserved peer slot if `estimate_new` < deadline, else recomputes. This is the proposal's central mechanism and ShuntServe's stated future work.
  - Deadline-aware handoff priority.
  - SpotServe-lite.
- **Stress regime** (so drain can fail, F4): 70B on PCIe L40S/RTX PRO 6000 TP2–4, Mooncake's top-percentile prompts (64k+), and the warning lead swept down from 120 s.

### 9.6 Pipeline parallelism: options (decision deferred)

**Why PP is not in CORE.** Each point below was verified at the pinned commits:

1. **IL runs one batch per worker at a time:** one `worker_busy` flag and one pending `WorkerReady` (`src/simulation/engine.rs:702, 924-926`). Real PP keeps up to `pp` batches in flight.
2. **AISim timing already includes inter-stage traffic.** The Llama model adds a `P2P` op scaled by `pp_size − 1` (`aisim_core/sdk/models/llama.py:228-230`). Activation flows on top of it would double-count.
3. **AISim replay rejects PP except for SGLang disaggregated prefill** (`docs/replay/engine/workers.md:50, 158`), so there is no replay consistency check for decode PP.
4. **A PP replica spans several instances**, which needs multi-instance replica support. CORE excludes it (replicas fit within one instance).

**Reference model.** AISim's documented SGLang PP prefill (`workers.md:231-246`):

- price the whole forward pass and retire passes at the per-stage rate (time ÷ `pp`);
- each chunk crosses the remaining `pp − 1` stages in order;
- the KV handoff starts when the last chunk leaves the last stage.

The decode analogue is a **stage-rate pipeline**:

- a new batch may start every T/pp;
- a batch's tokens commit after the full traversal T;
- requests in an in-flight batch cannot be rescheduled until they commit.

This matches vLLM V1 and SGLang PP: one scheduler, a shared KV cache, and up to `pp` batches in flight.

| Option | What | Effort | Bias / validity |
|---|---|---|---|
| **A. Bracketing** | One worker spanning `pp` instances. Two runs: (1) step = full traversal, one batch in flight, which gets **latency right but throughput too low**; (2) step = traversal ÷ pp, which gets **throughput right but latency too low**. Report both as bounds. | ~1–1.5 d, including multi-instance replica support | Honest bounds. Conclusions that hold at both bounds are robust without a faithful model. |
| **B. Stage-rate pipeline** | Up to `pp` batches in flight with delayed commit; shared KV manager; in-flight exclusion from scheduling; multi-pass rollback on kill | ~3–5 d, moderate risk (scheduler loop, kill/rollback path) | Matches vLLM V1/SGLang semantics. Ignores stage imbalance (optimistic for uneven batches). Prefill PP checkable against AISim's SGLang PP replay; decode PP only against AIC's static estimator and published benchmarks. |
| **C. Faithful per-stage** | Per-stage occupancy and imbalance bubbles; KV split by layers per node; per-stage handoff flows; activation flows with the AIC `P2P` op removed | 1.5–3 wk | Most accurate |

**Shared prerequisite for A–C: multi-instance replicas.**

- Map one replica to `pp` instances. IL represents a worker wider than a node as one aggregated graph node, so the instance mapping is kept in the driver for billing and failure.
- Losing any of those instances kills the replica.
- Bill per instance.

Once this exists, B is an upgrade of the timing only.

**Where PP matters in realistic deployments:**

- **The model does not fit one node.** Llama-3.1-405B in BF16 needs about 810 GB of weights, more than a p5's 640 GB of HBM, so TP8×PP2 across two p5 nodes is the canonical deployment.
- **Many small cheap instances vs. few large ones,** for example 70B as PP2 across two 1-GPU g7e vs. TP2 on one g7e.12xlarge. This is the failure-domain question directly: cheaper instances, but twice the exposure per replica.
- **For 70B on a p5, TP8 in one node is standard practice,** and PP adds nothing.

**Decision point.** After CORE steps 0–4, choose among none, A, A then B, or later C. Inputs to that decision: whether AISim has silicon coverage for 405B (checked in step 0), the remaining time, and whether F2's failure-domain story needs multi-instance replicas.

### 9.7 Interfaces

```rust
trait StepPricer   { fn step_time_s(&self, ranks: &[RankBatch]) -> Result<f64>; }   // in IL (tiny); impls in spotlab
trait RecoveryPolicy {
    fn on_warning(&mut self, ctx: &mut Ctx, inst: InstanceId, deadline: f64);
    fn on_kill(&mut self, ctx: &mut Ctx, inst: InstanceId, failed: Vec<LogicalRequest>);
    fn on_ready(&mut self, ctx: &mut Ctx, inst: InstanceId);
    fn on_timer(&mut self, ctx: &mut Ctx, tag: u64) {}
}
trait VictimModel  { fn select(&mut self, ev: &PoolEvent, live: &[InstanceSlot]) -> Vec<InstanceId>; }
trait BillingRules { fn bill(&self, inst: &PhysicalInstance, window: (f64, f64)) -> Bill; }
```

Policies see the clock, deadlines, request progress, flow estimates and memory. They do **not** see target output lengths or future events. Any `oracle_*` upper bound is labeled as such.

---

## 10. Repository, patches and build

### Layout

```
networks_project/            fork of doublewordai/inference-lab (remote `upstream`)
├── src/ …                   upstream engine; patches marked `// SPOTLAB:`
├── spotlab/                 Rust crate: driver, streams, victim model, billing, policies, pricers, recorders, sweep
│   └── Cargo.toml           inference-lab = { path = "..", default-features = false, features = ["jemalloc"] }
│                            aisim-core = { git, rev = 8d4c500a, optional, default-features = false }  # feature "aisim"
├── tools/                   Python (uv): AISim timing compiler + grid export, fitting, trace prep
├── analysis/                long-run estimators, Pareto/regret, figures, validation
├── data/                    gitignored
├── experiments/             specs + small results
└── arch.md
```

### Build hygiene

- Root `[workspace] members = [".", "spotlab"]`.
- Add `[profile.sim] inherits = "release"`, `opt-level = 3`, `lto = false`, `codegen-units = 16`, `debug = false`. The release profile is fat-LTO, `opt-level = "s"`, and takes about 40 min at `-j2`.
- Never enable `aisim-core/jemalloc`: it would add a second global allocator.
- Pin arrow/parquet with `cargo update --precise`, because a git dependency ignores AISim's lockfile.
- Update the Dockerfile pre-build step to include workspace members.
- Keep IL's wasm build free of AISim types.

### Upstream patches

| # | Patch | Size | Tier |
|---|---|---|---|
| 1 | `deliver_drained`: set `first_token_time` only on the first handoff delivery (`let first = req.handoff_done_time.is_none()` before setting it); tests for D-kill and P-kill-mid-handoff | tiny | [CORE] |
| 2 | `StepPricer` hook in `ClusterSpec`/compute engine; `prices_linearly` covers it | small | [CORE] |
| 3 | `add_worker_at(pool, Placement::{FreshNode, Node(n)}, ready_at: Option<f64>)` + `join_worker_at(id, t)` | ~40 LOC | [CORE] |
| 4 | `Owner::Recovery`; `Engine::submit_flow(id, Endpoint, Endpoint, bytes, cap)`, which advances, submits and re-arms `FlowDrain`; `cancel_flow`; `StepOutcome.flow_completions`; `MemoryGraph::path(Endpoint::{Network, Gpu(w), External(name)})` + an external endpoint vertex (S3) | ~150–250 LOC | [CORE] |
| 5 | Scheduler accessor to take unstarted requests from a worker (warning re-route) | small | [CORE] |
| 6 | `Engine::memory()` accessor | tiny | [CORE] |
| 7 | Weighted / priority max-min | small–moderate | [T2] |
| 8 | Decode migration: `Scheduler::take_request`, migration map, delivery on recovery-flow completion, destination reservation, source release, kill handling at both ends | ~200 LOC | [T2] |
| 9 | PP: multi-instance replicas, then option A, B or C (§9.6) | A ~1–1.5 d; B ~3–5 d; C 1.5–3 wk | **deferred decision** (§9.6) |

### Build order with cut-line

| Step | Work | Tier |
|---|---|---|
| 0 | **P3 coverage report.** Decides the tuple set: H100/H200 plus L40S/RTX PRO 6000 if silicon-covered. **Runtime benchmark:** 1 simulated day with the pricer for Mooncake and AgentX, which sizes the sweeps. Check the AgentX license. Check AISim silicon coverage for Llama-3.1-405B (TP8, and PP2 for prefill), an input to the §9.6 PP decision. | CORE |
| 1 | Patches 1–3, 6; `GridPricer` (fast path), then `AisimPricer`; no-failure consistency check | CORE |
| 2 | Driver, clock rules, buffer, routing on warning, measurement window, recorders, billing meter | CORE |
| 3 | Patch 4 + weight loading. Trace converters + `TraceReplay`; `RegimeCompound` + fitting script; victim model. Workload sources: `MooncakeSplice`, `AgentXSessions`. Event-conditioned harness. | CORE |
| 4 | Policies Drain / Replay / OverprovisionFallback; enumerator + feasibility; rayon sweep; stratified-window runner | CORE |
| 5 | Long-run estimators, Pareto/regret, additive-breakdown gap, F1–F6 | CORE |
| — | **PP decision point (§9.6):** none / A / A then B | — |
| — | *cut-line: everything below is T2* | |
| 6 | Patch 8 + per-request hybrid policy (enables recovery-vs-inference contention claims) | T2 |
| 7 | Weighted flows + deadline-aware handoff; Hawkes/MMPP; trace replay case studies; multi-AZ; spec-dec; rebalance signal; Sweeper sanity reference; multi-fidelity search | T2 |

---

## 11. Known limitations, stated in the report

- Interruption hazard and correlation for modern GPUs are unknown, so results are regime maps, not point predictions. Replay case studies use 2023 V100 / g4dn histories, and their shape is assumed to transfer.
- AgentX is a Claude Code workload replayed on open models. Its think gaps and turn structure are recorded behavior, not responses to our simulated latencies beyond the closed-loop delay.
- Prefix hit rates are lower bounds (512-token sharing granularity).
- Calibration is consistency-checked against AISim. Independent validation covers only the published points used.
- Max-min fairness is optimistic relative to real transport; a sensitivity run covers this.
- Price-taker assumption: our requests don't affect pool capacity.
- One-AZ, replica-within-instance scope (CORE).

---

## 12. Revision log

### Rev 3

**Estimator:**

- The additive renewal-reward decomposition was **demoted** from primary estimator to explanatory breakdown. It assumed isolated events, load-independent timing and recovery between events, so it threw away exactly the timing structure that matters: near-coincident evictions, bursts, degraded fleets.
- **Long-horizon direct simulation is primary**, and cost emerges from timelines.
- Stratified windows (from the same streams) reduce variance at low hazard.
- The gap between the breakdown and the full simulation is now a reported result.

**Environment:**

- Eviction traces are **replayed directly** (case studies, F6) **and** used to fit a **regime-switching compound model with a common shock**, which is promoted to CORE.
- Trace replay moved from T2 to CORE.
- Explained why rescaling real traces is not used for sweeps.

**Workload:**

- The design is no longer built around Mooncake's 1-hour length: splicing with fresh hash namespaces is added.
- **AgentX** agentic sessions (long-context, 64-token hashes) are a CORE closed-loop workload. `ClosedLoopSource` moved from T3 to CORE.
- Daily-cycle modulation and Mooncake resampling are T2.

**Figures:** F6 (real-history case studies) added; F3 and F5 extended.

**PP:**

- Moved from T3 to a **deferred decision** with three costed options (§9.6):
  - A, bracketing with latency/throughput bounds: ~1–1.5 d;
  - B, stage-rate pipeline mirroring AISim's SGLang PP prefill model: ~3–5 d;
  - C, faithful per-stage: 1.5–3 wk.
- All three share multi-instance replica support.
- The decision is taken after CORE steps 0–4.

### Rev 2 (after adversarial review)

**Accepted from the modeling review:**

- Renewal-reward decomposition, because 1 h traces make rare-event runs unfalsifiable (§4). *Superseded in rev 3: kept as explanatory only.*
- Censoring-aware and initiator-aware billing, plus age-hazard sensitivity (§6, §5.4).
- Fraction-based victim model, slot indexing and common-shock cross-pool coupling (§5.2).
- Hazard as the swept primary variable; Spot Advisor for ordering only (§5.4).
- CORE network claims restricted, with migration moved to T2 at the top of the list, and a stress regime added (§9.4, §9.5).
- Infeasible only in failure-free runs (§8.1).
- Held-out seeds, regret, CVaR (§8.3).
- Replacement availability conditioned on reclaims; on-demand availability knob (§5.3).
- Boot and init constants (§6).
- Baseline vs. burst NIC, ENA vs. EFA, per-flow caps, S3 throughput (§9.4).
- Client timeout and measurement window (§9.2).
- Max inter-token gap in Q(L).
- Context filter and work-weighted completion.
- Coverage first; PCIe edges; pinned scheduler parameters.
- Burstiness definitions.
- Initiator rules.
- Fixed router and re-routing on warning.
- Scope demotions (trace replay, Sweeper, `tee`).
- All minor items, including clock edge cases, swept discount, pre-registered SLOs and standby semantics.
- §0 "Changes from the proposal".

**Accepted from the source-verified review:**

- `ForwardPassMetrics` → `forward_pass_time_ms` replaces the impossible `RankWork` construction.
- The `StepPricer` hook keeps AISim types out of IL; `GridPricer` fallback added.
- `add_worker_at`/`join_worker_at` placement patches; replicas fit within one instance in CORE.
- Full flow-API patch list (re-arming `FlowDrain`, completions, endpoints, namespaced ids).
- Corrected `first_token_time` fix.
- Token counting from completions and failures, not iteration info.
- Lazy arrivals; buffer gated on both pools; checking worker state before kill.
- AISim batch-semantics restrictions (mixed ops, dispatch kinds); runtime data and timing-key details.
- Build profile and dependency hygiene.
- PP moved to T3, because concurrent micro-batches need a scheduler redesign and AIC PP already includes the P2P op.

**Rejected or modified:**

- Within-role pools of two instance types: rejected (scope decision: real-world deployments, roles only).
- Multi-AZ spreading of one role: accepted, but as [T2], because cross-AZ bytes need per-flow AZ accounting.
- Promoting per-request migration to CORE: kept as the **first T2 item** directly after the cut-line rather than CORE, because of the deadline. CORE claims were narrowed to match.
