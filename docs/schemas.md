# SpotLab schemas and core interfaces (v2)

Status: **v2, revised after adversarial review round 1.** This document makes `arch.md` §5 and §8.1 concrete enough for parallel implementation:

- **This document is authoritative** for file formats and Rust type and trait names.
- **`arch.md` is authoritative** for semantics.
- Any disagreement between the two is a bug to report to the coordinator.

The frozen signatures in §7 change only with coordinator approval.

## 0. Conventions

### 0.1 Units

| Quantity | Unit |
|---|---|
| Time | `f64` seconds of simulated time. Wall-clock never enters simulation state. |
| Tokens | `u32` |
| Bytes | `u64` |
| Money | `f64` USD |
| Hazards | per instance-day |

Ordering of times uses `f64::total_cmp`.

### 0.2 Formats

- **Data files:** JSON Lines, `.jsonl` or `.jsonl.zst`, each with a `<name>.meta.json` sidecar.
- **Configs:** TOML.
- **Run artifacts:** written by Rust as streaming `.jsonl.zst`; `analysis/` converts to Parquet. The JSONL files are the source of truth.

### 0.3 Versioning

- Every meta, config and manifest carries `"schema": "<name>.v<N>"`.
- Readers reject an unknown major version and ignore unknown fields.

### 0.4 Identifiers

| Identifier | Rule |
|---|---|
| File ids | Unique within their file only |
| `RequestId` (runtime) | `"<copy_or_draw_index>/<file request id>"` |
| `UnitId` (runtime) | `"<copy_or_draw_index>/<file session id>"` for sessions; `"<copy_or_draw_index>/<file request id>"` for open-loop requests |

`copy_or_draw_index` is:

- 0 under Replay;
- the copy index under Splice;
- the draw index under session composition.

**Canonical string forms**, used in hashing and in files:

| Type | Form |
|---|---|
| `PoolKey` | `"<instance_type>|<zone>|spot"` or `"…|on_demand"` |
| `Role` | `aggregated` / `prefill` / `decode` |
| `KeyNs` | `active:<role>` / `standby:<role>` |

### 0.5 Keyed randomness

Every stochastic draw that must be identical across compared candidates uses this function. It is **identical in Rust and Python**; both ship the test vectors below as unit tests.

```
mix(z):  z ^= z >> 30; z *= 0xbf58476d1ce4e5b9; z ^= z >> 27; z *= 0x94d049bb133111eb; return z ^ (z >> 31)   // wrapping u64
fnv1a64(bytes): h = 0xcbf29ce484222325; for b: h = (h ^ b) * 0x100000001b3                                    // wrapping u64
key_hash(seed, parts):
    s = mix(seed ^ 0x9E3779B97F4A7C15)
    for p in parts:  s = mix(s ^ mix(tag(p) ^ val(p)))      // tag(U)=0x55<<56, val(U)=u64; tag(S)=0x53<<56, val(S)=fnv1a64(utf8)
    return mix(s ^ len(parts))
keyed_uniform(seed, parts) = (key_hash(seed, parts) >> 11) * 2^-53                                              // [0,1)
```

Test vectors (`U(n)` integer, `"s"` string):

| seed | parts | key_hash | keyed_uniform |
|---|---|---|---|
| 0 | [] | `0x48218226ff3cd4bf` | 0.28176129772258496 |
| 1 | [U(0)] | `0xc4d96576a90d8f88` | 0.7689422049234534 |
| 1 | ["a"] | `0xe62b39fab7db2838` | 0.8990970837693167 |
| 42 | ["victim","p5.48xlarge\|use1-az1\|spot","active:aggregated",U(3),U(17)] | `0x2c365b87ed28d73b` | 0.1727044302798817 |
| 7 | ["ns","agentx",U(2),"sess-9"] | `0xd0aa8d6ab7bbf194` | 0.8151024232426918 |

**Registered key families.** Every new family must be added here.

| Family | Key |
|---|---|
| Replication seed | `key_hash(seed_base, ["rep", U(i)])` |
| Event id | `key_hash(seed, ["ev", pool, U(n)])`, n = per-pool counter |
| Victim draw | `keyed_uniform(seed, ["victim", pool, key_ns, U(slot), U(event_id)])` |
| Notice lead | `keyed_uniform(seed, ["notice", pool, key_ns, U(slot), U(event_id)])` |
| Launch / availability | `keyed_uniform(seed, ["launch", pool, key_ns, U(slot), U(attempt)])` |
| Hash namespace | §1.4 |
| Splice offset | `keyed_uniform(seed, ["splice", U(copy)])` |
| Session draws | `key_hash(seed, ["session", U(draw)])` for both the session choice and its start time |

### 0.6 Determinism

- Identical inputs, configs and seeds produce byte-identical artifacts, **excluding** `timing.json` (§6.2).
- No `HashMap`/`HashSet` iteration in spotlab: use `BTreeMap`/`BTreeSet`, or sort first.
- Lists of failures and events are sorted by id before dispatch.

---

## 1. Workload data

Adapters (Python, `tools/adapters/`) write these files once per (dataset, policy parameters).

### 1.1 Sidecar `*.meta.json`

```json
{
  "schema": "workload.request.v2 | workload.session.v2",
  "source": "mooncake-conversation",
  "source_version": "file sha256 / git sha / HF sha",
  "adapter": "tools/adapters/<name>.py@<git sha>",
  "block_size": 512,
  "hash_scope": "global | session",
  "max_context": 131072,
  "context_policy": "filter_requests | truncate_sessions | keep_fitting_sessions | none",
  "idle_gap_policy": { "name": "split_idle | cap_idle | none", "g_idle_s": 1800 },
  "model_policy": "serve_all_as_experiment_model | drop_other_models",
  "gap_definition": "t_next - (t + api_time)",
  "dependency_inference": "aisim-agentx-v1 | none",
  "time_base": "trace",
  "counts": { "units_in": 0, "units_out": 0, "requests_in": 0, "requests_out": 0 },
  "removed": { "requests_frac": 0.0, "tokens_frac": 0.0, "sessions_frac": 0.0, "gaps_split": 0,
               "wall_time_removed_frac": 0.0, "by_model": { "<model>": 0.0 } },
  "duration_s": 0.0
}
```

- **`max_context`.** A run refuses a workload unless `meta.max_context == model.max_context`, since the context policy depends on it. Adapters write one output per value.
- **`model_policy` default** is `serve_all_as_experiment_model`. The per-model share is reported.

### 1.2 Request form `workload.request.v2` (open-loop)

One line per request, sorted by `arrival_s`:

```json
{ "id": "000123", "arrival_s": 27.482, "input_tokens": 6955, "output_tokens": 52, "blocks": [46, 47, 48] }
```

- **`blocks`** are prefix-chained identities at `meta.block_size`: equal `blocks[0..=i]` means an equal token prefix through block i.
- **`len(blocks) = ceil(input_tokens / block_size)`.** The last id may denote a partial block; adapters must never reuse a partial-block id as a full block.

### 1.3 Session form `workload.session.v2` (closed-loop)

Each line is one session. Prefix identities are stored as a **per-session trie**: AgentX's 338M id uses collapse to 5.7M trie nodes.

```json
{ "session": "7f3a:0", "hash_ns_key": "7f3a", "rec_start_offset_s": 0.0,
  "block_parents": [-1, 0, 1, 2, 3],
  "requests": [
    { "id": "7f3a:0:0", "thread": "main", "group": null, "model": "claude-opus-4-8", "streaming": true,
      "input_tokens": 256, "output_tokens": 615, "leaf_block": 3, "ext_leaf_block": 4,
      "rec_arrival_s": 0.0, "rec_service_s": 12.4, "rec_ttft_s": 1.1,
      "preds": [], "gap_s": 0.0, "anchor": null },
    { "id": "7f3a:0:1", "thread": "sub:ab12", "group": "ab12", "model": "claude-haiku-4-5", "streaming": false,
      "input_tokens": 320, "output_tokens": 80, "leaf_block": 4, "ext_leaf_block": null,
      "rec_arrival_s": 14.0, "rec_service_s": 3.1, "rec_ttft_s": null,
      "preds": ["7f3a:0:0"], "gap_s": 1.6, "anchor": null } ] }
```

- **`block_parents`.** Block node n has parent `block_parents[n]`, with −1 for the root. A request's blocks are the path root → `leaf_block`. The reader validates that the path length equals `ceil(input_tokens / block_size)`.
- **`ext_leaf_block`** (optional). A trie node that extends this request's path over its own output, when a successor's prefix shows it. The reader appends the extension blocks after the input blocks, mirroring how IL's session workloads extend hashes over output. Without it, hit rates for the next turn's reuse of output are lower bounds.
- **Release rule:**

  ```
  r_pred   = max over p ∈ preds of sim_completion(p) + gap_s
             (gap_s = rec_arrival − max_p rec_completion(p) ≥ 0)
  r_anchor = sim_release(anchor.id) + anchor.offset_s
             (offset_s = rec_arrival − rec_arrival(anchor) ≥ 0)
  release  = max of the terms present; if neither: session_start + rec_arrival_s
  ```

- **Adapter rule for preds and anchors.**
  - A candidate predecessor whose recorded completion is ≤ this request's recorded arrival goes in `preds`.
  - A candidate whose recorded completion is after the arrival is a concurrent predecessor. The one with the latest `rec_arrival` becomes the `anchor`; the others are dropped.
  - Every pred and the anchor appear earlier in `requests`.
- **Idle-gap split (`split_idle`).** An idle gap is a recorded interval with **no request in flight on any thread**, longer than G_idle. Splits happen only there, so no pred or anchor crosses a split.
  - Parts get session ids `<orig>:<k>`.
  - The first request of each part has empty preds, and its `rec_arrival_s` is rebased to 0.
  - `rec_start_offset_s` records the original offset.
  - All parts keep `hash_ns_key` = the original session id.
- **`truncate_sessions`.** Drops every request whose `rec_arrival` ≥ that of the session's first over-limit request, on all threads.
- **Turn.** Every request of a session, on all threads, is a turn. SLO vectors apply to all turns, including non-streaming ones (an engine-side SLO). A main-thread-only variant is reported as secondary.

### 1.4 Runtime block hashing (`spotlab::workload::blocks`)

- **Namespace:**

  ```
  ns = key_hash(0, ["ns", meta.source, U(copy_or_draw_index), hash_ns_key_or_empty])
  ```

  `hash_ns_key_or_empty` is `""` when `hash_scope = global`, and the session's `hash_ns_key` otherwise. This is the **only** namespace; every block hash derives from it.
- **Splice sharing.** `ns_mode = "shared_prefix_ids:<ids>"` (experiment §5) maps the listed source ids to copy index 0, for the shared-system-prompt sensitivity.
- **Mapping to IL hashes.** Blocks at size `b_in` become IL `prompt_block_hashes` (cumulative) at the engine KV block size `b_kv`. `prompt_local_block_hashes` is left **empty**: IL falls back to sequence hashes, and local hashes are used only for KV events.
  - **`b_in = k · b_kv`:** the sub-block j ∈ [0, k) of source id x is `key_hash(ns, ["b", U(x), U(j)])`. Full sub-blocks are emitted while `(i·k + j + 1)·b_kv ≤ tokens`.
  - **`b_kv = k · b_in`:** merged block m is `key_hash(ns, ["m", U(x_last_in_group)])`.
  - **Partial final block:** IL convention, `div_ceil`. Its hash is `key_hash(ns, ["partial", runtime RequestId])`, so it is never shared.
  - **Other ratios** are rejected. If `b_kv < 16`, hashing is done at 16 and IL's block size is set to 16; this is recorded in the manifest.
- **Laziness.** Hashes are materialized only when a `Release` is converted to an `il::Request` (§7, `to_il_request`). Sources hold `Arc`s into the trie.

---

## 2. Environment data

### 2.1 Pool events `env.pool_events.v2`

```json
{ "event_id": 17, "t_s": 3480.0, "pool": "p3.2xlarge|us-west-2c|spot",
  "severity": { "kind": "fraction", "value": 0.25 }, "unavailable_s": null, "shock_id": null }
```

- **`t_s` is the reclaim epoch.** Victims are selected among instances exposed at `t_s`. Each victim is **noticed at `t_s`** and **killed at `t_s + lead`**, where `lead` comes from the notice model (§7); lead 0 means killed at `t_s`.
- **Trace adapters whose source gives kill times** write `t_s = t_kill − nominal_lead_s` and record `"time_shift_s": nominal_lead_s` in meta.
- **`severity`:**
  - `fraction`: each exposed instance is hit iff U < value.
  - `count`: `value` instances are hit, lowest U first.
  - `cap_to`: the excess of live instances over `value` is hit, lowest U first.
- **`event_id`:** `key_hash(seed, ["ev", pool, U(n)])` for generated events; trace events use their file value.
- **`shock_id`:** groups the events of one common shock across pools.
- **Meta fields:**
  - `schema`, `source`, `time_shift_s`;
  - `conversion: {semantics: "R1|R2|cap", binning: "indep|cluster", m_target}`;
  - `pool_map` (trace pool → simulated pool);
  - `capacity_scale` (for `cap_to`);
  - `duration_s`;
  - `realized_hazard_per_instance_day` for a reference fleet.
- **Capacity series** (e.g. SpotServe) are converted to `cap_to` events at each change; increases emit `cap_to` with a larger value.

### 2.2 Fitted model parameters `env.fit.v2` (JSON)

```json
{ "schema": "env.fit.v2", "model": "regime_compound_k2", "fitted_on": ["skypilot:us-east-2a"],
  "params": { "pi_T": 0.1, "kappa": 8.0, "tau_T_s": 21600,
              "severity": { "C": {"mean": 0.3, "conc": 4}, "T": {"mean": 0.5, "conc": 2} },
              "unavailable": { "dist": "empirical", "samples_s": [] } },
  "h_estimate_per_instance_day": 1.4, "profile_ci": {}, "loglik": 0.0,
  "notes": "net-count lower bound; relaunches not logged" }
```

`params` is model-specific and documented by each model implementation. Experiments override `h` and swept shape parameters.

### 2.3 Pool universe

Every run instantiates the environment over `pool_universe`: the sorted set of every `PoolKey` any candidate in the experiment's search space can use, including standby and on-demand pools.

- Runs ignore events in pools they don't occupy.
- `pool_universe` is recorded in the manifest.
- This is what makes event realizations identical across candidates (CRN).

---

## 3. Provider data `provider.v2` (TOML)

```toml
schema = "provider.v2"
name = "aws"
as_of = "2026-11-30"

[billing]
rules = "aws_linux_v1"          # implementation id; parameters below
granularity_s = 1
minimum_s = 60
refund = { kind = "provider_kill_within", horizon_s = 3600 }   # robustness: kind = "none"

[notice]
model = "lead_mixture"
lead_s = 120
p_zero = 0.0
action = "terminate"            # CORE accepts only "terminate"; "stop" is T2

[transfer]
same_zone_per_gb = 0.0
cross_zone_per_gb_each_way = 0.01

[[instance_type]]
name = "p5.48xlarge"
gpu = "h100_sxm"                # must equal an AIC system name
gpus = 8
hbm_gib_per_gpu = 80
intra_node = "nvlink"           # "nvlink" | "pcie"
nic_total_gbps = 3200
nic_protocol_cap_gbps = { ip = 800, rdma = 3200 }
burst = { baseline_gbps = 3200, burst_gbps = 3200, burst_s = 0 }   # burst_s overridable by experiment
single_flow_gbps = { ip = 5, ip_placement_group = 10, ip_ena_express = 25, rdma = 400 }
on_demand_per_hour = 55.04
```

- Spot prices come from the experiment's `discount` axis (or a T2 price trace).
- Fact values are documented in arch §12.4.

---

## 4. Timing coverage `timing.coverage.v2` (JSON)

```json
{ "schema": "timing.coverage.v2", "aisim_commit": "8d4c500a…", "aic_commit": "6cd6f968…",
  "entries": [ {
    "key": { "model": "llama-3.1-8b", "gpu": "h100_sxm", "backend": "vllm", "backend_version": "…",
             "precision": "bf16", "tp": 1, "ep": 1, "kv_block_size": 16, "worker_type": "aggregated",
             "database_mode": "SILICON", "nextn": 0 },
    "spec_path": "timing/<sha>.bin", "compiles": true,
    "provenance_by_context": [ { "context": [1, 8192], "batch": [1, 256], "silicon_frac": 0.98, "interp_frac": 0.02, "analytical_frac": 0.0 } ],
    "model_max_context": 131072,
    "fits": { "weights_gib_per_gpu": 15.0, "kv_gib_per_gpu_free": 50.0 },
    "dispatch_kind": null, "mixed_ops_supported": null,
    "load_s": 0.5, "notes": "" } ] }
```

- `dispatch_kind` and `mixed_ops_supported` are filled by the Rust probe (patch A1).
- A tuple is usable for a workload iff it `compiles`, and every context bucket the workload reaches has `silicon_frac ≥ timing.silicon_frac_min` (§5).

---

## 5. Experiment spec `experiment.v2` (TOML)

```toml
schema = "experiment.v2"
name = "f2-regret-dense"
model = "llama-3.1-70b"              # fixed per experiment
provider = "providers/aws.toml"

[timing]
backend = "vllm"; backend_version = "…"; precision = "bf16"; database_mode = "SILICON"; nextn = 0
max_batched_tokens = 8192; chunk_size = 2048; mixed_prefill = true; silicon_frac_min = 0.9

[workload]
file = "data/workloads/mooncake-conv.request.jsonl.zst"
form = "request"                     # "request" | "session"
composition = { op = "splice", copies = 26, random_offset = true, ns_mode = "per_copy" }
# session: composition = { op = "sessions", rate = "calibrate", reference_candidate = "<id>", utilization = 0.7 }

[windows]
t_warm_s = 7200
t_end_s = "auto"                     # long-horizon: from thresholds below; else number
t_sess_max_s = 3600

[[slo]]                              # one or more named, pre-registered vectors
name = "interactive"
ttft = { a_s = 1.0, b_s_per_input_token = 2e-5 }
tpot_max_s = 0.1
max_gap_g_s = 2.0
[timeouts]
t_abandon_s = 120
t_gap_s = 30
q_min = 0.95

[search]                             # roles: [search.aggregated] or [search.prefill] + [search.decode]
pd_ratio = []                        # P/D only
multi_instance = "none"              # "none" | "A" | "B"  (§8.8 decision)
[search.aggregated]
instance_types = ["p5.48xlarge"]
tp = [1, 2, 4, 8]
ep = "divisors_of_tp"                # MoE; dense forces 1
pp = [1]
replicas = [1, 2, 4, 8, 16]
spot_fraction = [0.0, 0.5, 1.0]
standby = [0, 1]
policy = ["drain", "replay", "overprovision_fallback"]

[lifecycle]                          # each list is a sweep axis
boot_s = [120]
init_s = [90]
promotion_latency_s = [30]
standby_weights_resident = [true]

[network]
weight_source_gbps = [10]
deser_gbps = [40]
parallel_streams = [8]
burst_s = ["catalog"]
transport_efficiency = [1.0]

[environment]
process = { name = "regime_compound_k2", fit = "data/env/fit.json" }
h_per_instance_day = [0.001, 0.01, 0.1, 1, 10, 30]
shape = { path = "B", values = [0.1, 0.3, 0.6] }
regime_chain = "independent"         # "shared" | "independent"
rho = [0.0]
per_type_hazard_ratio = { mode = "equal" }
unavailable = { from_fit = true }
victim = "fraction"
availability = "windowed"
notice = { lead_s = 120, p_zero = 0.0 }
discount = [0.6]
# trace replay alternative: process = { name = "trace", file = "...", semantics = "R1", binning = "indep", pool_map = {...} }

[runs]
modes = ["failure_free", "long_horizon", "event_conditioned"]
seed_base = 20261201
n_selection = 10
n_heldout = 10
long_horizon = { min_losses = 30, min_regime_cycles = 20, ci_halfwidth = 0.05 }
event_conditioned = { k = [1, 2, 4], t0_per_k = 30 }
artifacts = { requests = "none", flows = "none" }   # "none" | "sample:<frac>" | "full"

[budget]
cpu_hours = 40
sec_per_sim_hour = "measured"
reduction_rules = ["fix pd_ratio", "drop instance_types beyond first 2"]   # applied in order; declared before failure results

[robustness]
headline_cells = []                  # filled before failure runs
alternatives = { victim = ["count"], refund = ["none"], notice_lead_s = [30, 0], availability = ["always"], rho = ["max"] }
```

- The run planner expands this file into one `run.v2` config per run.
- **Run id** = `key_hash(0, [canonical_json(config)])`, where the canonical form is sorted-key JSON of the parsed config.
- **`candidate_id`** = the hash of the deployment-only subset of the config.
- **`env_id`** = the hash of the environment subset.

---

## 6. Run artifacts `run.v2`

One directory per run: `runs/<experiment>/<run_id>/`.

### 6.1 `run.toml`

The expanded single-run config.

### 6.2 `manifest.json` and `timing.json`

```json
{ "schema": "run.v2", "run_id": "…", "experiment": "…", "candidate_id": "…", "env_id": "…",
  "mode": "long_horizon", "rep": 3, "split": "selection | heldout",
  "pair": { "pair_id": "…", "arm": "base | event", "k": 2, "t0_s": 0.0, "t0_index": 0, "victim_ages_s": [], "cost_window": [0.0, 0.0] },
  "commits": { "spotlab": "…", "aisim": "…+A1", "aic": "…" }, "aic_data_hash": "…",
  "timing_keys": [], "router": { "entry": "kv_aware", "decode": "kv_aware_decode" },
  "components": { "workload": {}, "process": {}, "victim": "fraction", "availability": {}, "provider": {}, "policy": "drain" },
  "pool_universe": [], "seeds": { "run": 0 }, "consumed": { "pool_events": 0, "releases": 0 },
  "status": "ok | infeasible(<reason>) | error" }
```

`pair` is present only for event-conditioned runs. `timing.json` holds `wall_s`, `sim_s` and peak RSS, and is excluded from determinism checks.

### 6.3 `summary.json` (always written; the estimator input)

| Field group | Contents |
|---|---|
| Cost | Costed-window `cost` and itemized `bill` |
| Counts | `n_counted`, `turns_counted`, `offered_tokens`, `completed_tokens` |
| SLO | Per named L: `{ n_slo, q, n_slo_turns }` |
| Secondary | `$/completed unit`, `$/delivered token` |
| Daily | `daily: [{ day, cost, n_counted, n_slo_by_L }]`, with sessions assigned by start time |
| Per pool | `{ exposure_instance_days, provider_losses, pool_events }` |
| Histograms | Fixed log-bucket, mergeable: TTFT, TPOT, max_gap, E2E |
| Event-conditioned runs | `recovery_end_s` and Δ fields |

### 6.4 Optional JSONL artifacts

Written as `.jsonl.zst`; controlled by `[runs].artifacts` and always on for validation and F3 runs.

- **`requests`:** id, unit, thread, model, streaming, rec_arrival_s, release_s, attempts, ttft_s, tpot_s, max_gap_s, stall_count, e2e_s, status, output_tokens_delivered, input_tokens, cached_tokens_per_attempt, recovery [ {t_s, kind, instance} ], counted, slo_ok_by_L.
  - Status is one of `completed`, `timed_out`, `censored`, `unreleased`, `dropped`, or `rejected` (an assert).
  - `max_gap_s` across a kill is measured from the last committed token before the kill to the next token after resubmission.
- **`sessions`:** id, start_s, turns_total, turns_released, turns_completed, status (`completed`/`abandoned`/`censored`), makespan_s, rec_makespan_s, counted, slo_ok_by_L.
- **`flows`:** id, class (`handoff`/`wl`/`rec`), src, dst, bytes, start_s, end_s, cancelled, deadline_met (T2).

### 6.5 Always-written JSONL artifacts

- **`instances.jsonl`:** id, pool, zone, role, key_ns, slot, market, standby, weights_resident, launched_s, running_s, ready_s, promoted_s, noticed_s, deadline_s, ended_s, end_kind (`provider_kill`/`user_terminate`/`censored`), initiator, age_at_kill_s, cause_event_id, cause_instance, bill (costed window), il_workers [ ].
- **`instance_events.jsonl`:** t_s, kind, instance, event_id, details. `kind` is one of: `pool_event`, `notice`, `kill`, `drain`, `kill_workers`, `launch`, `launch_scheduled`, `launch_unavailable`, `ready_join`, `promote`, `terminate`.

---

## 7. Rust core types and traits (`spotlab::core`)

All core types derive `Clone`, `Debug`, `Serialize` and `Deserialize` unless noted. Serde forms:

- `PoolKey` round-trips via `Display`/`FromStr` in its canonical string.
- `Severity` is `#[serde(tag = "kind", content = "value", rename_all = "snake_case")]`.
- File field `event_id` is `id`, and `t_s` is `t`.

```rust
// ---- ids, keys, time ----
pub type Time = f64;
pub struct InstanceId(pub u64);  pub struct EventId(pub u64);
pub struct RequestId(pub String); pub struct UnitId(pub String);
pub enum Market { Spot, OnDemand }
pub enum Role { Aggregated, Prefill, Decode }
pub enum KeyNs { Active(Role), Standby(Role) }
pub struct PoolKey { pub instance_type: String, pub zone: String, pub market: Market }
pub enum KeyPart<'a> { U(u64), S(&'a str) }
pub fn key_hash(seed: u64, parts: &[KeyPart]) -> u64;
pub fn keyed_uniform(seed: u64, parts: &[KeyPart]) -> f64;

// ---- environment ----
pub enum Severity { Fraction(f64), Count(u32), CapTo(u32) }
pub struct PoolEvent { pub id: EventId, pub t: Time, pub pool: PoolKey, pub severity: Severity,
                       pub unavailable_s: Option<f64>, pub shock_id: Option<u64> }
pub struct InstanceSlot { pub instance: InstanceId, pub pool: PoolKey, pub key_ns: KeyNs, pub slot: u32, pub age_s: f64 }
pub struct LaunchKey { pub seed: u64, pub pool: PoolKey, pub key_ns: KeyNs, pub slot: u32, pub attempt: u32 }
pub enum LaunchDecision { Now, At(Time), Unavailable { until: Time } }

pub trait EventStream: Send {                                   // exogenous: pure function of (spec, seed)
    type Event;
    fn peek_time(&self) -> Option<Time>;                        // None = exhausted
    fn next(&mut self) -> Option<Self::Event>;
}
pub trait EnvironmentProcess: EventStream<Event = PoolEvent> {
    fn declared_hazard_per_instance_day(&self, pool: &PoolKey) -> Option<f64>;
    fn endogenous(&self) -> bool { false }
}
pub trait VictimModel: Send {
    /// `exposed` excludes already-noticed instances (driver filters), sorted by instance id.
    fn select(&mut self, ev: &PoolEvent, exposed: &[InstanceSlot], seed: u64) -> Vec<InstanceId>;
    fn crn_keys(&self) -> &'static str;
}
pub trait Availability: Send {
    fn on_event(&mut self, ev: &PoolEvent);
    fn can_launch(&mut self, t: Time, key: &LaunchKey, live_in_pool: u32) -> LaunchDecision;
}
// Stationary statistics (r_k, age distribution) come from spotlab::env::reference, an environment-only
// simulation reusing the same EnvironmentProcess and VictimModel (arch §6.4).

// ---- provider (struct of swappable parts) ----
pub enum DeadlineAction { Terminate /* CORE */, Stop /* T2; rejected in CORE */ }
pub struct Notice { pub lead_s: f64, pub action: DeadlineAction, pub early_signal_s: Option<f64> }
pub enum Initiator { Provider, User }
pub enum LifecycleState { Pending, Booting, LoadingWeights, Initializing, Standby, Serving, WorkersKilled, Stopped, Ended }
pub struct Timeline {
    pub transitions: Vec<(Time, LifecycleState)>,
    pub running_at: Option<Time>,                 // billing start; warm-start fleet: -(refund_horizon_s + 1)
    pub noticed: Option<(Time, Time)>,            // (notice time, deadline)
    pub end: Option<(Time, Initiator)>,           // may lie after the costed window (refund resolution)
}
pub struct PhysicalInstance { pub id: InstanceId, pub slot: InstanceSlot, pub market: Market,
                              pub instance_type: String, pub weights_resident: bool, pub timeline: Timeline }
pub struct Bill { pub serving: f64, pub idle: f64, pub standby: f64, pub startup: f64,
                  pub noticed: f64, pub refunded: f64, pub total: f64 }      // transfer is billed per flow, not per instance
// Category mapping: Booting|LoadingWeights|Initializing -> startup; Standby -> standby; Serving -> serving;
// WorkersKilled -> idle; any time after the notice -> noticed (precedence). Pending is unbilled.
pub enum PathClass { SameZone, CrossZone, Egress }

pub trait Pricing: Send + Sync { fn price_per_s(&self, instance_type: &str, m: Market, t: Time) -> f64; }
pub trait BillingRules: Send + Sync {
    /// Pure. Costs time in [window.0, window.1); refunds use `timeline.end` even if it lies after window.1.
    fn bill(&self, inst: &PhysicalInstance, window: (Time, Time), price: &dyn Pricing) -> Bill;
    fn refund_horizon_s(&self) -> f64;
}
pub trait NoticeModel: Send + Sync { fn notice(&self, ev: &PoolEvent, slot: &InstanceSlot, seed: u64) -> Notice; }
pub struct ProviderModel { pub catalog: std::sync::Arc<Catalog>, pub pricing: Box<dyn Pricing>,
                           pub billing: Box<dyn BillingRules>, pub notice: Box<dyn NoticeModel>,
                           pub transfer: TransferPricing, pub capacity: CapacityTerms }
// Catalog::instance_type(&self, name) -> Option<&InstanceTypeSpec>

// ---- workload ----
pub struct BlockPath { /* Arc to a session trie + leaf/ext-leaf, or Arc<[u64]> for request form; plus b_in */ }
pub struct Release { pub id: RequestId, pub unit: UnitId, pub thread: Option<String>, pub t: Time,
                     pub input_tokens: u32, pub output_tokens: u32, pub model: Option<String>, pub streaming: bool,
                     pub blocks: BlockPath, pub ns: u64, pub counted: bool }
pub fn to_il_request(r: &Release, b_kv: u32, max_output_tokens: u32) -> il::Request;   // spotlab::workload::blocks
pub enum Peek { At(Time), Blocked, Exhausted }
pub enum Outcome { Completed { t: Time, output_tokens: u32 }, TimedOut { t: Time }, Failed { t: Time, reason: &'static str } }
pub trait OpenLoopSource: EventStream<Event = Release> {}
pub trait SessionSource: Send {                                 // closed-loop; NOT an EventStream
    fn peek(&self) -> Peek;
    fn next_release(&mut self) -> Option<Release>;
    fn notify(&mut self, r: &RequestId, o: &Outcome);           // TimedOut/Failed abandon the session
}
// Requests of an abandoned session already inside IL are cancelled via patch 10 (cancel_request) if available;
// otherwise they run to completion, are recorded, cannot rescue the session, and the bias is a stated limitation.

// ---- policy ----
pub struct InstanceView { pub id: InstanceId, pub slot: InstanceSlot, pub market: Market, pub state: LifecycleState,
                          pub notice_deadline: Option<Time>, pub standby: bool, pub weights_resident: bool,
                          pub queued: u32, pub running: u32, pub kv_used_frac: f64 }
pub struct LaunchRequest { pub role: Role, pub instance_type: String, pub market: Market, pub standby: bool, pub weights_resident: bool }
pub enum LaunchOutcome { Launched(InstanceId), Scheduled { id: InstanceId, at: Time }, Unavailable { until: Time } }
pub enum FailKind { WorkerKilled, NoWorker }
pub struct FailedInfo { pub id: RequestId, pub instance: Option<InstanceId>, pub reason: FailKind, pub t: Time }

/// Reads reflect state at callback entry. Actions are queued and applied in issue order after the callback
/// returns, at the same t, before the next §8.2 ordering step. Launch ids are allocated immediately.
pub trait Ctx {
    fn now(&self) -> Time;
    fn instances(&self) -> Vec<InstanceView>;                   // owned, sorted by id
    fn instance(&self, id: InstanceId) -> Option<InstanceView>;
    fn request_progress(&self, r: &RequestId) -> Option<RequestProgress>;
    fn flow_estimate_s(&self, bytes: u64, src: &Endpoint, dst: &Endpoint) -> Option<f64>;
    fn drain(&mut self, inst: InstanceId);
    fn kill_workers(&mut self, inst: InstanceId);               // IL workers only; instance stays (provider-terminated later)
    fn terminate(&mut self, inst: InstanceId);                  // user-initiated (billed; forfeits refund)
    fn launch(&mut self, r: LaunchRequest) -> LaunchOutcome;    // slot freed at kill/terminate; lowest free slot reused
    fn promote_standby(&mut self, inst: InstanceId);
    fn resubmit(&mut self, reqs: &[RequestId], at: Time);
    fn drop_requests(&mut self, reqs: &[RequestId]);            // status "dropped"
    fn set_timer(&mut self, t: Time, tag: u64);
}
pub trait RecoveryPolicy: Send {
    fn name(&self) -> &'static str;
    fn on_notice(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, deadline: Time);
    fn on_kill(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, failed: &[RequestId], lead_zero: bool); // informational list
    fn on_failed(&mut self, ctx: &mut dyn Ctx, failed: &[FailedInfo]) {                               // default: resubmit now
        let ids: Vec<_> = failed.iter().map(|f| f.id.clone()).collect(); let t = ctx.now(); ctx.resubmit(&ids, t);
    }
    fn on_ready(&mut self, ctx: &mut dyn Ctx, inst: InstanceId);
    fn on_timer(&mut self, _ctx: &mut dyn Ctx, _tag: u64) {}
}

// ---- timing (in IL, patch 2; no AISim types; no anyhow) ----
// sum_prefill_tokens = new tokens computed this pass; sum_prefill_kv_tokens = prefix tokens already in KV
// (cache hits + earlier chunks), matching AISim replay's rank_query. Decode KV per arch §8.5 encoding.
pub struct RankBatch { pub num_prefill_requests: u32, pub sum_prefill_tokens: u32, pub sum_prefill_kv_tokens: u32,
                       pub num_decode_requests: u32, pub sum_decode_kv_tokens: u32, pub decode_contexts: Vec<u32> }
pub trait StepPricer: Send + Sync + std::fmt::Debug { fn step_time_s(&self, ranks: &[RankBatch]) -> Result<f64, String>; }
```

**Fields owned by the implementing agent** (reviewed at merge): `InstanceTypeSpec`, `Catalog`, `TransferPricing` and `CapacityTerms` mirror §3. `RequestProgress` and `Endpoint` follow arch §8.1 and patch 4.

**Shared read-only data** (traces, catalog, timing engines) is passed as `Arc<T: Sync>`, so runs can be built on the planner thread and executed under rayon.

---

## 8. Required IL patches added by this document

Both are reflected in arch §11.2:

- **Patch 10 `cancel_request(id)`** [CORE, small if feasible]. Removes a request from wherever it is in IL (queued, running at the next pass boundary, or mid-handoff), releasing its KV. Used for abandoned sessions and timeouts.
- **Patch 11 `StepOutcome.committed: Vec<(request_id, tokens, t_end)>`** [CORE]. Emitted when a pass's tokens commit, i.e. at pass end, and only if not rolled back. TPOT, max gap, stall count and the T_gap timeout are computed from it.

---

## 9. Changes from v1

- **Pool events:** `t_s` is the reclaim (notice) epoch, with a time shift for kill-time traces. `cap_to` severity added. `event_id` keyed per pool. `pool_universe` introduced.
- **Hashing and ids:**
  - exact `key_hash` with test vectors and registered key families;
  - single namespace formula;
  - runtime ids prefixed with copy/draw index;
  - local hashes left empty;
  - exact partial-block hash.
- **Sessions:**
  - stored as a trie (fixes ~2.2 GB JSON);
  - `preds` / `gap_s` / `anchor` replace the unsafe negative-gap rule;
  - idle splits only at all-thread idleness;
  - `model`, `streaming`, `rec_ttft_s` and `group` added, plus `model_policy`;
  - turn defined;
  - `truncate_sessions` defined;
  - `ext_leaf_block` added.
- **Ctx:** owned `InstanceView`s with deferred actions; `LaunchRequest` / `LaunchOutcome`; `on_failed` with `resubmit` / `drop_requests` replacing `ResubmitRule`.
- **Interfaces:**
  - `SessionSource::notify` with `Outcome`;
  - `Release` decoupled from `il::Request`;
  - `KeyNs` for the standby namespace;
  - `EnvironmentProcess` with per-pool hazard;
  - provider split into `Pricing` / `BillingRules` / `NoticeModel`;
  - `Send` bounds;
  - no `HashMap` iteration;
  - `StepPricer` returns `Result<_, String>`.
- **Lifecycle and billing:** states include `Standby`, `WorkersKilled` and `Stopped`; billing category mapping defined; warm-start `running_at`.
- **Experiment spec:** per-role search; `[timing]`, `[lifecycle]`, `[network]` axes; full environment axes; seeds, thresholds, artifacts opt-in, budget and robustness sections; multiple named SLOs.
- **Artifacts:** pairing and split ids in the manifest; `summary.json` carries everything the estimators need; per-request and per-flow files are opt-in and compressed; `timing.json` separated for determinism.
- **New IL patches:** 10 (cancel) and 11 (committed tokens).
