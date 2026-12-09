# SpotLab schemas and core interfaces (v3)

Status: **v3, revised after adversarial review rounds 1 and 2.**

**Freeze status:**

| Part | Status |
|---|---|
| §0, §1.1, §1.2, §1.4 (request form), §4, §6.6 (validation), `StepPricer` / `RankBatch` | **FROZEN** |
| §1.3 (session form), §2 (environment), §3 (provider), §5, §6, §7 | **FROZEN** at build step 2 (2026-12-01), after two review rounds and implementation in `spotlab-core` |
| §6.7 (run outputs v1/v2) | Implemented; source of truth `tools/common/outputs_schema.py` |

Changes to any part go through coordinator review. Implementation-driven clarifications are recorded in §9. Round-2 fixes are already applied. This document makes `arch.md` §5 and §8.1 concrete enough for parallel implementation:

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
- **Run artifacts:** the legacy optional artifacts (§6.4) are `.jsonl.zst`. Run-output (§6.7) tables are Parquet written by Rust and are the source of truth for their contents.

### 0.3 Versioning

- Every meta, config and manifest carries `"schema": "<name>.v<N>"`.
- Readers reject an unknown major version and ignore unknown fields.

### 0.4 Identifiers

| Identifier | Rule |
|---|---|
| File ids | Unique within their file only. **Request form:** `id` = zero-padded file line index (8 digits). |
| `RequestId` (runtime) | `"<copy_or_draw_index>/<file request id>"` |
| `UnitId` (runtime) | `"<copy_or_draw_index>/<file session id>"` for sessions; `"<copy_or_draw_index>/<file request id>"` for open-loop requests |

`copy_or_draw_index` is:

- 0 under Replay;
- the copy index under Splice;
- the draw index under session composition (under `fixed_concurrency`, draws are numbered in activation order, §5).

**Ties** at equal time are broken by (copy/draw index, file line order), never by string comparison of ids.

**Canonical string forms**, used in hashing and in files. Zones are zone **names** (e.g. `us-east-1a`). `PoolKey`, `Role`, `KeyNs` and `Market` (de)serialize via `Display`/`FromStr` in these forms.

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
| 42 | ["victim","p5.48xlarge\|use1-az1\|spot","active:aggregated",U(3),U(17)] (an arbitrary string; real pools use zone names) | `0x2c365b87ed28d73b` | 0.1727044302798817 |
| 7 | ["ns","agentx",U(2),"sess-9"] | `0xd0aa8d6ab7bbf194` | 0.8151024232426918 |

**Registered key families.** Every new family must be added here.

| Family | Key |
|---|---|
| Replication seed `rep_seed` | `key_hash(seed_base, ["rep", U(i)])` |
| Event id | `key_hash(seed, ["ev", pool, U(n)])`, n = per-pool counter |
| Victim draw | `keyed_uniform(seed, ["victim", pool, key_ns, U(slot), U(event_id)])` |
| Notice lead | `keyed_uniform(seed, ["notice", pool, key_ns, U(slot), U(event_id)])` |
| Launch / availability | `keyed_uniform(seed, ["launch", pool, key_ns, U(slot), U(attempt)])` |
| Hash namespace | §1.4 |
| Splice offset | `keyed_uniform(rep_seed, ["splice", U(copy)])` |
| Session choice | `key_hash(rep_seed, ["session_pick", U(draw)])` |
| Session inter-start gap | `keyed_uniform(rep_seed, ["session_gap", U(draw)])` |
| Session choice, `fixed_concurrency` | `key_hash(rep_seed, ["fc_session_pick", U(slot k), U(i)])`: client slot k's i-th session (§5) |
| Notice zero-lead draw | `keyed_uniform(rep_seed, ["notice_zero", pool, key_ns, U(slot), U(event_id)])` |
| Event-conditioned t₀ | `keyed_uniform(rep_seed, ["t0", U(k), U(j)])` |
| Event-conditioned victims | `keyed_uniform(rep_seed, ["ec_victims", U(k), U(j)])` |
| Event-conditioned victim age | `keyed_uniform(rep_seed, ["ec_age", U(k), U(j), U(v)])` |
| Injected event id | `key_hash(rep_seed, ["ec", U(k), U(j)])` |
| Speculative acceptance | `keyed_uniform(rep_seed, ["spec", S(request_id), U(n_out), U(i)])`: draft `i` of the pass verified when the request had `n_out` output tokens; accepted while the draw is `< a_i` (docs/design/specdec.md §3.4). IL ports the functions in `src/simulation/keyed.rs`. |
| Trace jitter (adapters) | `keyed_uniform(seed, ["trace_jitter", source_pool, U(tick), U(j)])` |
| Environment generator stream | `key_hash(rep_seed, ["envgen", pool])` |
| Window duration (availability) | `keyed_uniform(rep_seed, ["unavail", pool, U(event_id)])`; with `shock_coupled` and a `shock_id`: `["unavail", "@shock", U(shock_id)]` (docs/design/availability.md §3.2) |
| Window trigger (availability) | `keyed_uniform(rep_seed, ["unavail_trigger", pool, U(event_id)])`; with `shock_coupled` and a `shock_id`: `["unavail_trigger", "@shock", U(shock_id)]`. Vector: seed 42, `["unavail_trigger","p5.48xlarge\|us-east-1a\|spot",U(7)]` → `0xe8e658f1ed0ed770`, 0.9097648230209032 (availability.md §3.1) |
| On-demand launch during a spot window | `keyed_uniform(seed, ["od_in_window", pool, key_ns, U(slot), U(attempt)])`, pool = the on-demand launch's pool; vectors in `spotlab-core/tests/fixtures/keyhash_vectors.json` (availability.md §3.5) |

**Seed plumbing.** Every family's `seed` is `rep_seed = key_hash(seed_base, ["rep", U(i)])`, never a run id or candidate id. Selection reps are i ∈ [0, n_selection); held-out reps are [n_selection, n_selection + n_heldout).

**Splice semantics.** Copy c is the source rotated by o_c = keyed_uniform(rep_seed, ["splice", U(c)]) · D (D = source duration) and shifted by c · D.

**Large ids.** Generated `event_id`s exceed 2^53; readers must parse them as uint64.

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
{ "id": "00000123", "arrival_s": 27.482, "input_tokens": 6955, "output_tokens": 52, "blocks": [46, 47, 48] }
```

- **`blocks`** are prefix-chained identities at `meta.block_size`: equal `blocks[0..=i]` means an equal token prefix through block i.
- **`len(blocks) = ceil(input_tokens / block_size)`.** The last id may denote a partial block; adapters must never reuse a partial-block id as a full block.

### 1.3 Session form `workload.session.v2` (closed-loop)

Each line is one session. Prefix identities are stored as a **per-session trie**: AgentX's 338M id uses collapse to 5.7M trie nodes.

```json
{ "session": "7f3a:0", "hash_ns_key": "7f3a", "rec_start_offset_s": 0.0,
  "block_parents": [-1, 0, 1, 2, 3], "block_ids": [0, 1, 2, 3, 4],
  "requests": [
    { "id": "7f3a:0:0", "thread": "main", "group": null, "model": "claude-opus-4-8", "streaming": true,
      "input_tokens": 256, "output_tokens": 615, "leaf_block": 3, "ext_leaf_block": 4,
      "rec_arrival_s": 0.0, "rec_service_s": 12.4, "rec_ttft_s": 1.1,
      "preds": [], "anchor": null },
    { "id": "7f3a:0:1", "thread": "sub:ab12", "group": "ab12", "model": "claude-haiku-4-5", "streaming": false,
      "input_tokens": 320, "output_tokens": 80, "leaf_block": 4, "ext_leaf_block": null,
      "rec_arrival_s": 14.0, "rec_service_s": 3.1, "rec_ttft_s": null,
      "preds": [{"id": "7f3a:0:0", "gap_s": 1.6}], "anchor": null } ] }
```

- **`block_parents`.** Block node n has parent `block_parents[n]`, with −1 for the root.
- **`block_ids`** (required). `block_ids[n]` is the source dataset's block id for trie node n (for AgentX, the original session-local `hash_id`). Ids are unique within `hash_ns_key`, and equal ids imply equal prefixes. All parts of a split session use the original ids. A request's blocks are the path root → `leaf_block`. The reader validates that the path length equals `ceil(input_tokens / block_size)`.
- **`ext_leaf_block`** (optional).
  - Definition: the node at depth `len(path) + floor(output_tokens / block_size)` on the path of the **next request of the same thread**, if that path contains this request's leaf. Otherwise the deepest such node; null if there is none.
  - The reader appends the extension blocks after the input blocks (mirroring IL session workloads), and ignores them when `input_tokens % b_kv ≠ 0`.
  - Without it, hit rates for the next turn's reuse of output are lower bounds.
  - It is an **assumption, not trace identity**: the trace hashes prompts only, so nothing in it says the output was re-sent verbatim (in 17% of AgentX pairs, 13,995 of 83,825, the next prompt grows by fewer tokens than the output). AISim's weka lowering never makes this claim. The AgentX adapter therefore omits it by default; `--ext-leaf` emits it as a sensitivity (output names get the suffix `_extout`). In DeepSeek-V4 state mode it is first-order: on the 4-session AgentX check it raises IL's hit rate from 60% to 73% (`data/validation/ff-dsv4-flash-fp8-h100-vllm-tp8/report-lowering.md`).
- **Release rule:**

  ```
  r_pred   = max over p ∈ preds of (sim_completion(p.id) + p.gap_s)        (each p.gap_s ≥ 0)
  r_anchor = sim_release(anchor.id) + anchor.offset_s
             (offset_s = rec_arrival − rec_arrival(anchor) ≥ 0)
  release  = max of the terms present; if neither: session_start + rec_arrival_s
  ```

- **Adapter `aisim-agentx-v1`.** The normative reference is **AISim's code**, `crates/core/src/replay/loadgen/weka.rs` `lower_trace` for `client: agentx` at 8d4c500a, not prose. `tools/adapters/agentx.py` reimplements it, and its fixture test reproduces AISim's dispatch times exactly. Mapping:
  - **Completion edges** become `preds` entries with `gap_s = max(0, recorded delay)`. Negative delays are clamped; there is no anchor.
  - **Dispatch edges** become `anchor`. This covers a subagent group whose start lies before its spawning turn's recorded end: `offset_s = max(0, t(child) − t(S))`.
  - **Barrier edges** become zero-gap `preds`: a stream waits for the latest request of each other stream in the same scope that started before it and ended at or before its start.
  - **Group start** is the earliest subagent marker `t`, or a flattened chain's first request.
  - **Threads:** `main` (which may absorb AISim's preamble), `chain:<k>`, `sub:<agent_id>` and `sub:<agent_id>:chain:<k>`.
  - **`group`** = JSON pair `[spawn_id, join_id | null]`. An id is null when that turn lies in another split part.
  - **Requests** are sorted by (`rec_arrival_s`, file order). Every pred and anchor appears earlier.
  - **Validation:** a 3-session fixture plus a 40-session check against AISim replay, with 0 mismatches.
  - **Block identity is not AISim's.** The session trie uses the trace's session-local `hash_ids` (equal ids ⇒ equal prefix, checked). AISim's agentx lowering (`normalized_hashes`, `first_user_message_blocks`) keys a block by its trace id play-wide only inside the stream's first user message and by (stream, id) after it, modelling the AgentX client re-rendering each stream as its own chat. A request re-sent on another stream (a chain fork) therefore shares only that first message there. On the full corpus this breaks a trace-shared prefix for 0.83% of requests (817 of 98,827; 0.32% of trace-shared prompt tokens), all on cross-stream re-sends (`report-lowering.md`). `tools/archive/lowering_audit/agentx_lowering.py matched` (archived) builds a session file with AISim's identity for engine parity checks.
- **Idle-gap split (`split_idle`).** An idle gap is a recorded interval with **no request in flight on any thread**, longer than G_idle. Splits happen only there.
  - Parts get session ids `<orig>:<k>`.
  - All `rec_arrival_s` of a part are shifted so that its first request is at 0; that request has empty preds.
  - `rec_start_offset_s` records the original offset.
  - All parts keep `hash_ns_key` = the original session id.
  - Order of operations: AISim lowering on the whole source session, then the model policy, then the idle split, then the context policy per part.
  - Edges that cross a split or point to a removed request are **cut and counted** in meta. Requests left without dependencies fall back to `session_start + rec_arrival_s`.
- **`truncate_sessions`.** Applied per split part. Drops every request whose `rec_arrival` ≥ that of the part's first over-limit request (`in + out > max_context`), on all threads.
- **Replay of the session form** starts every session at `rec_start_offset_s`. This is for tests only; experiments use the `sessions` composition.
- **Turn.** Every request of a session, on all threads, is a turn. SLO vectors apply to all turns, including non-streaming ones (an engine-side SLO). A main-thread-only variant is reported as secondary.

### 1.4 Runtime block hashing (`spotlab::workload::blocks`)

- **Namespace:**

  ```
  ns = key_hash(0, ["ns", meta.source, U(copy_or_draw_index), hash_ns_key_or_empty])
  ```

  `hash_ns_key_or_empty` is `""` when `hash_scope = global`, and the session's `hash_ns_key` otherwise. This is the **only** namespace; every block hash derives from it.
- **Splice sharing.** `ns_mode = "shared_prefix_ids:<ids>"` (experiment §5) maps the listed source ids to copy index 0, for the shared-system-prompt sensitivity.
- **Source id x** is `blocks[i]` for the request form and `block_ids[n]` for the session form.
- **Mapping to IL hashes.** Blocks at size `b_in` become IL `prompt_block_hashes` (cumulative) at the engine KV block size `b_kv`. `prompt_local_block_hashes` is left **empty**: IL falls back to sequence hashes, and local hashes are used only for KV events.
  - **`b_in = k · b_kv`:** the sub-block j ∈ [0, k) of source id x is `key_hash(ns, ["b", U(x), U(j)])`. Full sub-blocks are emitted while `(i·k + j + 1)·b_kv ≤ tokens`, where tokens = `input_tokens` (or `input_tokens + output_tokens` for `ext_leaf_block` extension blocks).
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
  - Kills equal the trace's kill times only at the nominal lead. Under alternative leads, kills move by (lead − nominal).
  - Events with `t_s < 0` are clamped to 0 and counted in meta `clamped`.
- **`severity`:**
  - `fraction`: each exposed instance is hit iff U < value.
  - `count`: `value` instances are hit, lowest U first.
  - `cap_to`: n_hit = max(0, |exposed| − value), where exposed excludes noticed instances; lowest U first.
- **`event_id`:** `key_hash(seed, ["ev", pool, U(n)])` for generated events. Trace events use their file value, unique within the file. A run may map **at most one trace file per simulated pool**, which prevents id collisions.
- **`unavailable_s`** is measured from the kill time (`t_s + lead`).
- **`cap_to`** values are `floor(capacity_scale · A(t))`. All capacity changes, increases included, get the same time shift. `conversion.binning` is null for capacity series.
- **`realized_hazard_per_instance_day`** (meta) is reported for an always-full reference fleet of N = m_target, and of N = 16.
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
              "unavailable": { "dist": "none | empirical", "samples_s": [] } },
  "m0_mode": "excise",
  "h_estimate_per_instance_day": 1.4, "h_by_source": {}, "profile_ci": {}, "loglik": 0.0, "diagnostics": {},
  "notes": "net-count lower bound; relaunches not logged" }
```

`params` is model-specific and documented by each model implementation. Experiments override `h` and swept shape parameters.

### 2.2b Pool-wipe fit parameters `env.fit.v3` (JSON)

Extends `env.fit.v2` for `model = "regime_compound_k2_wipe"` (`docs/design/multizone.md` §3.3): `params` gains required `sev_wipe = { "C": w_C, "T": w_T }` with finite weights in `[0, 1]`. Reader contract: `env.fit.v2` requires `model = "regime_compound_k2"` (`w = 0`); `env.fit.v3` requires `model = "regime_compound_k2_wipe"`; every other `(schema, model)` combination is refused. The run-config process name remains `regime_compound_k2` and accepts both; `[environment] shape.sev_wipe = { C, T }` overrides the fit.

### 2.2a Availability parameters `env.availability.v3` (JSON)

The episode-window input (docs/design/availability.md §4.2, the normative complete example; canonical fixture `spotlab/tests/fixtures/availability/params_v3.json`, written by `tools/env/fit_availability.py`). Rust reads (`spotlab_core::env::ParamsFileV3`): `schema` (must be `"env.availability.v3"`), `defaults` (`trigger`, `n_ref`, `overlap`, `duration`: all four required, no other keys), `sets.<name>.samples_s`, `censored_s`, `n` (must equal `len(samples_s) + len(censored_s)`; `n_censored`, when given, `len(censored_s)`), `lognormal.{mu, sigma}` (required only for sets used with `duration = "lognormal"`), and `pool_map` (ordered `{ "match": "type|zone|market", "set" }` rules, `*` per field, first match wins). Other keys are informational. Samples must be finite and ≥ 0.

Resolution over the run's pool universe (`ParamsFileV3::resolve`): each choice is the run's override, else the file's `defaults`; `trigger = "auto"` is `every_event` for trace replays, `reference_loss` otherwise; every universe **spot** pool must match a rule (else a config error), and on-demand pools are mapped only if a rule matches. A `parameter_set` override maps every spot pool to that set. There is no default set: a pool without a set never opens a sampled window.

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
# Optional multi-zone / inter-region terms (MZ0, multizone.md §4):
inter_region_per_gb = { "us-east-1->us-east-2" = 0.01, "us-east-1->us-west-2" = 0.02 }   # directed corridors
store_same_region_per_gb = 0.0
store_cross_region_per_gb = { "us-east-1->us-east-2" = 0.01, "us-east-1->us-west-2" = 0.02 }

[network]                           # optional provider multi-zone network terms (MZ0)
efa_cross_zone = false              # AWS: EFA traffic cannot cross AZs or VPCs
cross_az_latency_ms = 1.0           # reference same-region cross-AZ one-way latency
inter_region_latency_ms = { "us-east-1->us-east-2" = 7.0, "us-east-1->us-west-2" = 32.0 }

[regions.us-east-1]                 # optional pinned physical AZ IDs per region (MZ0)
az_ids = ["use1-az1", "use1-az2", "use1-az3", "use1-az4", "use1-az5", "use1-az6"]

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
weight_source_gbps = 48         # optional: per-client weight-source throughput (run.v2 per_client_gbps = "catalog")
offered_regions = ["us-east-1", "us-east-2", "us-west-2"]          # optional: verified offering regions (MZ0)
# offered_az_ids = ["use1-az4", ...]                               # optional: verified AZ IDs when queried
```

- Spot prices come from the experiment's `discount` axis (or a T2 price trace).
- **Optional fields:**
  - `on_demand_per_hour`, `burst`, `nic_protocol_cap_gbps.*`, `single_flow_gbps.*`, `weight_source_gbps`, `offered_regions` and `offered_az_ids` may be absent, meaning unknown (the driver's `"catalog"` weight source then falls back to 48 Gbps; absent offerings skip static offering checks). A type without a price is rejected at planning time.
  - `[transfer]` optional multi-zone fields (`inter_region_per_gb`, `store_same_region_per_gb`, `store_cross_region_per_gb`) price `CrossRegion`, `StoreSameRegion`, and `StoreCrossRegion` flows (billed OUT at the source region; destination inbound is free). The two cross-region maps are keyed by directed corridor `"<src>-><dst>"`; a `"<src>->*"` key explicitly declares a default for every destination of `src`. A corridor that is neither listed nor covered by a declared default is unpriced, and a run.v3 config that can reach it (home-region weight store, or `migration_scope = "allow"`) is refused at identify time. `[network]` pins EFA cross-AZ eligibility (`efa_cross_zone`) and reference one-way latencies. `[regions.<name>].az_ids` pins valid physical AZ IDs per region.
  - An optional `[capacity] on_demand_guaranteed = false` section is accepted. With `true` (e.g. an on-demand capacity reservation), the availability model never refuses an on-demand launch: a window or cap on the on-demand pool is overridden and the launch happens after `launch.on_demand.delay_s`; `launch.on_demand.p_available` or `in_spot_window.p_available` below 1 is a config error; the manifest availability record gets `on_demand_guaranteed = true`. Reservation billing (paying for unused reserved capacity) is not modelled.
  - There is no egress price: `transfer_cost(Egress)` returns None.
- `billing.refund.causes` is the optional set of eligible causes for
  `kind = "provider_kill_within"`. The supported causes are `capacity` and
  `user`. Omission selects `capacity`; an empty set disables refunds. Older
  timelines infer the cause from their end initiator.
- Fact values are documented in arch §12.4.

---

### 3.1 Price observations `prices.spot.v1` and `prices.on_demand.v1` (JSONL)

Each row has `pool_type` (instance or machine type), `zone` (AZ ID or region
for regional prices), `t_s` (finite signed seconds relative to `t0_utc`),
and `usd_per_hour` (finite non-negative USD per instance-hour). Rows are
grouped by pool with strictly increasing timestamps and consecutive equal
prices collapsed. Consult coverage before carrying prices forward.

The `.meta.json` sidecar declares the schema, market, provider, region, currency,
unit, price clock, AZ map, `t0_utc`, fetch time, feed location, and any declared
archive or query bounds. Provenance includes input filenames, source identifier,
archive version, raw input SHA-256, extraction recipe, and
`recipe_code_sha256` (SHA-256 of the concatenated binary SHA-256 digests of
`spot_prices.py` and `price_sources.py`, in that order). It also hashes a
supplied AZ map and records each SkyPilot snapshot's filename, timestamp, and
SHA-256. Warnings count zero-price observations and skipped future Azure meters.

### 3.2 Price coverage `prices.coverage.v1` (JSON)

The `.coverage.json` sidecar reports the region, market, source observation
semantics (`change_only` or `poll`), join rule and per-pool coverage.
Each pool reports its first and last observation, count, span, records
per day, maximum observed gap, gaps over 12 h, and coverage intervals.
An interval's `end_inclusive` distinguishes explicit half-open effective
intervals from supported endpoints and points. `no_predecessor` reports the
uncovered leading portion of a declared query or archive window when present.

AWS history carries a known price across a declared complete query window.
SkyPilot, Azure Retail and AWS On-Demand snapshots have point coverage only.
GCP coverage follows explicit effective intervals at US-Pacific midnight.
Zenodo coverage uses regional record cadence. Gaps within one pool can reflect
stable prices. Region-wide silence over 24 h flags a possible archive hole.
Zenodo gap flags alone are not evidence of missing data. Monthly files supply
no predecessor from the prior month.

### 3.3 Resolved run.v3 spot pricing

Runs select `[pricing].model` of `discount`, `pool_constant`, or `trace`.
Omitting `[pricing]` uses `[environment].discount` for backward compatibility.
On-demand prices come from the provider catalog.

```toml
t0_utc = 2026-12-04T09:59:40Z

[pricing]
model = "trace"
quantize = "utc_hour"
rows = { path = "prices/spot.jsonl", sha256 = "<sha256>" }
meta = { path = "prices/spot.jsonl.meta.json", sha256 = "<sha256>" }
coverage = { path = "prices/spot.jsonl.coverage.json", sha256 = "<sha256>" }
```

For `trace`, all three content references and the absolute simulation start
`t0_utc` are required. Each file is hashed separately. `quantize` must match
the metadata clock and accepts `utc_hour`, `quarter_hour`, `day_us_pacific`
(IANA `America/Los_Angeles`), or `none`. The rate for a billing period is the
latest raw observation at or before the period opening. The runtime checks
for opening prices and coverage over the main horizon. A rounding top-up for
a warm-start instance uses the billed rate at simulation time zero. Its
synthetic pre-origin `running_at` is used for the instance age. The planner owns
admissible start selection and coverage checks for the planned warm-up,
window and drain. An optional trace `window_id` labels the window in the run
and environment identities.

For `pool_constant`, `spot_usd_per_hour` is a table keyed by `"<type>|<az_id>"`
(or the regional pool identifier). Optional policy fields are `stat` (default
`duration_weighted_mean`, alternatively `median`), `window_id`, and `quantize`.
The three evidence references may be supplied together. The metadata AZ map
translates simulation zone names to IDs for both pricing models. A resolved table
without evidence uses literal simulation zone keys. The runtime uses the supplied
rates as-is and rejects missing pools.

The resolved pricing policy, per-pool table and price input content IDs enter
`env_id` and `run_id`. The canonical UTC `t0_utc` enters only `run_id`.
For new pricing models, `manifest.components.provider.pricing` records
the resolved pricing block from the identity projection. When price inputs are
present, `input_digests` records their digests by field. `manifest.components.provider.t0_utc` records the start when supplied.
Run.v2 retains its existing discount and manifest formats.

## 4. Timing coverage `timing.coverage.v2` (JSON)

```json
{ "schema": "timing.coverage.v2", "aisim_commit": "8d4c500a…", "aic_commit": "6cd6f968…",
  "entries": [ {
    "label": "llama3.1-8b",
    "key": { "model": "meta-llama/Meta-Llama-3.1-8B", "gpu": "h100_sxm", "backend": "vllm", "backend_version": "0.32.0",
             "precision": "checkpoint", "tp": 1, "ep": 1, "pp": 1, "kv_block_size": 16,
             "database_mode": "SILICON", "nextn": 0 },
    "spec_path": "c05295949f764920.bin", "compiles": true, "usable": true,
    "worker_types": ["aggregated", "prefill", "decode"],
    "provenance_by_context": [ { "phase": "prefill", "context": [1, 8192], "silicon_frac": 0.98 } ],
    "model_max_context": 131072,
    "memory": { "fits": true, "weights_gib_per_rank": 15.0, "kv_tokens_per_replica": 467000 },
    "dispatch_kind": null, "mixed_ops_supported": true } ] }
```

- Each `entries` row represents one probe tuple. `worker_types` lists the roles covered by that row, or is null when the input supplies no role restriction. Rows retain probe order. Long-context reports carry candidate metadata alongside the top-level `entries`.
- `spec_path` is the bin filename relative to the planner's `--timing-dir`, or null when coverage supplies no runtime artifact. It may name an alias. The legacy tuples reader uses `<compile.spec_sha256>.bin`, which names the artifact using the short probe digest. The normalized record calls that diagnostic digest `compile.probe_sha256_16`. The compiler sidecar's full `spec_sha256` hashes the written bytes after clearing `systems_path`; the probe digest hashes the same runtime bytes (`systems_path` cleared, so AIC-mode probes compiled with an explicit systems root name the staged artifact).
- The planner also reads legacy `spotlab.coverage/1` tuples and `spotlab.long_context.v1` candidate entries. Legacy long-context rows supply coverage evidence with a null `spec_path`.
- `dispatch_kind` is reserved for the Rust probe (patch A1). `mixed_ops_supported` records the mixed-step probe result when available.
- A tuple is usable iff it compiles **and passes the probe queries**.
- **Extrapolation is accepted and labeled** (user decision, 2026-12-01). The planner records, per run, the workload-weighted measured-data fraction: the share of priced work inside AISim's measured ranges.
- `measured_frac` is written to every run's `plan.jsonl` meta and to the ledger column of the same name (null when no coverage tuple or no per-request lengths, e.g. session-form workloads). It is an **approximation**: priced work is token-weighted (prefill = input tokens at context ≈ input; decode = output tokens at context ≈ input + output/2), binned to 1024-token contexts, and each bin takes the `silicon_frac` of the coverage context bucket containing it (minimum over overlapping buckets; 0 beyond the last bucket). Batch composition and per-step time are ignored. P/D candidates weight the prefill role's value and the decode role's value by the workload's prefill/decode token totals.
- `timing.silicon_frac_min` defaults to **0**. It is a sensitivity filter only, never a CORE rejection rule.
- **PP-stage coverage** (`data/coverage/pp_coverage.json`, `tools/coverage/pp_coverage.py`; pp.md §3.2, §7): the same schema, with top-level `"scope": "pp_stage"`. Each entry is the AISim **PP1** compute tuple (`key.pp = 1`) at a stage-local TP/EP, compiled even when AISim's whole-model memory check fails. Entry fields beyond the above:
  - `coverage_scope = "pp_stage"`; `pp_only`: true when the whole model does not fit one instance at that TP (`memory.fits = false`, `memory.reason` kept; `memory.gate = "relaxed_pp_stage"`).
  - `pp_stage_memory`: AISim's memory model rerun at `pp_size = 1, 2, …`: `aisim_min_pp`, `weights_gib_per_rank`, `kv_tokens_per_replica` at that P (or `fits = false`). Informational; PP roles size stages with the planner's §4 layout.
  - `pp_purpose` (`pp_stage` | `sanity_a100` | `survey`) and `runtime_spec` (`file`, `alias` = `spec_path`, full `spec_sha256`; the staged spec equals the probe compile).
  - Everything else (`usable`, `provenance_by_context`, hence `measured_frac`) is computed exactly as for legacy tuples.
  - Load it only into the PP roles' coverage lookup. The legacy `coverage.json` lookup, its ids and artifact references never read it.
  - Planner: `--pp-coverage` / `Options.pp_coverage` (default `<data-root>/data/coverage/pp_coverage.json` when `--coverage` is defaulted too; none when `--coverage` is explicit) builds `Context.pp_coverage`. `check_pp_shape` uses the legacy row when it is usable and otherwise the PP-stage row; legacy shapes never consult it. The option is written to `plan.json` options and sizing options only when set.

---

### 4.1 AISim MLA row timing inputs (A4)

For an MLA CP timing artifact, including its DCP1 baseline, the compiler writes
`spotlab.mla_vllm_partition = "1"` and `spotlab.mla_decode_threshold = "512"`
in the existing string-valued `EngineConfig.extra` map. The compiled spec wire
version stays the same. Legacy specs omit both keys. A4 routes mixed MLA-module
steps by op role for both kinds of artifact.

Flagged rank metrics supply `extend_lengths` and `past_kv_lengths` in
prefill-bucket order followed by decode-bucket order. Both lists are required
and may be empty for an idle rank. Every extend is positive, every decode
extend is one, and per-bucket token totals must match the exact aggregates.
Decode KV includes the current token. Pass `&[ForwardPassMetrics]` to
`Engine::forward_pass_report` to receive milliseconds (maximum across ranks)
and the summed rank counters described in CP design §4.3 and §9.4.

## 5. Experiment spec `experiment.v2` (TOML)

```toml
schema = "experiment.v2"
name = "f2-regret-dense"
model = "llama-3.1-70b"              # fixed per experiment
provider = "providers/aws.toml"

[timing]
backend = "vllm"
backend_version = "…"
precision = "bf16"
database_mode = "SILICON"            # informational (coverage key); the planner does not read it
nextn = 0                            # informational; speculation is the per-role `spec` axis below
max_batched_tokens = 8192
max_num_seqs = 256
chunk_size = 2048
kv_block_size = 16
kv_blocks = 0                        # explicit KV capacity in blocks; 0 = derive (never in validation)
kv_sizing = "aisim"                  # derived KV on the coverage path: the coverage tuple's estimate_num_gpu_blocks (default).
                                     # Opt-in sensitivity: "vllm_0.32" | "vllm_le_0.19" = vLLM's startup formula with
                                     # EMPIRICAL reserve constants (tools/kv_sizing.py, design/ttft-kv-sizing.md); H100/H200,
                                     # TP <= 8, max_batched_tokens <= 8192, GQA KV only, else the coverage figure with
                                     # derived `kv_sizing_fallback` = reason. Knobs: kv_extra_reserve_gib (default 0),
                                     # kv_cudagraph_gib, kv_sampler_bytes_per_logit (default: the profile's values); finite, >= 0.
mixed_prefill = true
prefix_caching = true
silicon_frac_min = 0.0               # sensitivity filter only; extrapolation is labeled, not rejected

[workload]
file = "data/workloads/mooncake-conv.request.jsonl.zst"
form = "request"                     # "request" | "session"
composition = { op = "splice", copies = "auto", random_offset = true, ns_mode = "per_copy" }   # copies: integer | "auto"
# replay: composition = { op = "replay" }
# session: composition = { op = "sessions", rate = "calibrate", reference_candidate = "<id>", utilization = 0.7 }
# session, fixed client count (frontier mode): composition = { op = "sessions" }   # no rate; optional horizon_s
#                                              fixed_concurrency = 16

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
multi_instance = "none"              # "none" | "pp" (experiment.v3 only; §5.2)
[search.aggregated]
instance_types = ["p5.48xlarge"]
tp = [1, 2, 4, 8]
ep = "divisors_of_tp"                # MoE; dense forces 1
pp = [1]
replicas = [1, 2, 4, 8, 16]
spot_fraction = [0.0, 0.5, 1.0]
standby = [0, 1]
dp_attention = [false]               # optional; [false, true] searches DP-attention (patch 2b)
spec = ["off"]                       # optional speculation axis: "off" | "mtp-<n>" | "eagle3-<n>" | "ngram-<n>" (n 1..3)
policy = ["drain", "replay", "overprovision_fallback"]   # + "migrate_all" | "jit_hybrid" | "admission_hybrid" | "oracle_admission" (decode migration)
replace_at = ["kill", "notice"]      # optional candidate dimension; drain / replay / the migration policies only
# migration-policy parameters, each an optional per-candidate axis ([search] or every role's table; absent = run.v2
# defaults); a parameter multiplies only the policies that read it:
# max_concurrent_migrations_per_source = [1]   # integer >= 1 | "inf"  (migrate_all only; the hybrids support 1 only)
# migration_mode = ["stop_and_copy"]           # | "two_phase"
# migration_setup_s = [0.005]
# safety_s = [1.0]
# p_finish = [0.5]
# replan_s = [2.0]                            # jit_hybrid / admission_hybrid / oracle_admission; > 0 | "inf"
# lambda = [0.0]                              # admission_hybrid / oracle_admission; >= 0 | "inf" (pure work)
# detect_s = [0.0, 5.0, 60.0, 300.0]          # router detection delay of zero-lead kills of legacy roles (arch §8.9),
#                                             #   finite >= 0; read by every policy for its legacy roles
#                                             #   (vllm_restart: a candidate with no legacy role rejects a non-zero
#                                             #   value, policy:detect_s_without_legacy_role); written as run
#                                             #   [policy] detect_s when non-zero (0 is never written, so it leaves
#                                             #   candidate keys, run ids and reference-statistics keys unchanged;
#                                             #   a policy_scope entry detect_s = 0 matches it); 5/60/300 are
#                                             #   uncalibrated sensitivities (real routers may retry or
#                                             #   circuit-break earlier)

[speculation]                        # optional; used by roles whose spec != "off"
acceptance = { mtp = [0.85, 0.3] }   # per method, per position (conditional); default AISim's [0.85, 0.3]
# acceptance_by_class = { <class> = { <method> = [...] } }, workload_class = "<class>"
drafter_kv = "counted"               # | "ignored" (exact-check runs only)

[lifecycle]                          # each list is a sweep axis
pending_s = [15]
boot_s = [120]
init_s = [90]
promotion_latency_s = [30]
standby_weights_resident = [true]

[network]
weight_source_per_client_gbps = ["catalog"]   # default; number | "catalog" | "per_instance"
weight_source_aggregate_gbps = ["inf"]        # default; number | "inf"
deser_gbps = [34.4]                  # host cap on an instance's deser rate (4.3 GB/s)
deser_gbps_per_gpu = ["auto"]        # number | "auto" (= deser_gbps x 1.1/4.3); rate = min(cap, GPUs x this)
deser_scope = ["per_gpu"]            # | "per_instance" (sensitivity: every instance at the cap)
parallel_streams = [8]               # integer | "auto" (run.v2 default: ceil(model GB / 4))
loader = ["streaming"]               # k fetches per instance (one per replica) | "download_then_deser" (one fetch, shared cache)
burst_s = ["catalog"]
transport_efficiency = [1.0]
handoff_protocol = ["auto"]          # P/D hand-offs over the NICs: "auto" | "ip" | "rdma" | "off"
sharing = ["max_min"]                # patch 7: | "weighted" | "strict_priority" | "edf_within_class"
# class_weights = { handoff = 1, rec = 1, wl = 1, offload = 1 }   # weighted (defaults shown)
# class_priority = { handoff = 0, rec = 1, wl = 2, offload = 3 }  # strict_priority / edf (lower first)
# handoff_flow_cap = "protocol"      # driver default; "none" only for regression / ablations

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
event_conditioned = { k = [1, 2, 4], t0_per_k = 30, h_rec_s = 3600 }   # k optional: default every k with r_k ≥ k_min_rate_share (0.01) of Σ r_k (refstats), else [1]
artifacts = { requests = "none", flows = "none" }   # "none" | "sample:<frac>" | "full"

[budget]
cpu_hours = 40
sec_per_sim_hour = "measured"
reduction_rules = [{ fix = "pd_ratio", value = "1:1" }, { keep_first = "instance_types", n = 2 }]   # structured; applied in order; declared before failure results

[robustness]
headline_cells = []                  # list of axis-value selectors; see rules below
alternatives = { victim = ["count"], refund = ["none"], notice_lead_s = [30, 0], availability = ["always"], rho = ["max"] }
```

- The run planner expands this file into one `run.v2` config per run.
- **Run id** = `key_hash(0, [canonical_json(config)])`, where the canonical form is sorted-key `serde_json` of the parsed config. It is computed **only in Rust**; Python reads it from the manifest.
- **`candidate_id`** hashes all `[search.*]` choices: role, instance_type, tp, ep, pp, dp_attention, replicas, spot_fraction, standby, policy, replace_at, pd_ratio, **variant, scheduler_profile** (the last two are run.v2 `[candidate]` keys omitted at their defaults, so v2 ids are unchanged; search-v3 §3.0).
- **`env_id`** hashes `[environment]` ∪ `[lifecycle]` ∪ `[network]` ∪ provider alternatives ∪ discount.
- **`t_end_s = "auto"`.**
  - Computed once per `env_id` from a reference fleet, namely the largest candidate fleet in the search space, so it is identical across candidates.
  - Failure-free runs use the same t_end as their paired environment cells.
  - Validation runs require a number.
- **`copies = "auto"`** (splice). The planner writes, per run, the smallest integer with copies × duration_s ≥ t_end + provider refund horizon (the simulation runs on past t_end, §6.2). Copy c's offset is keyed by (rep seed, c), so runs of different length share the common arrival prefix. A numeric `copies` that does not cover a run's t_end yields a plan warning.
- **`rate = "calibrate"`.**
  - λ_s = u · X_ref / E[offered tokens per session], where X_ref is the completed-token throughput of `reference_candidate` in a failure-free open-loop saturation run (arrivals = 2× capacity) on rep 0.
  - λ_s is recorded in the manifest.
- **`fixed_concurrency = N`** (run.v2 `[workload]`; session form only). A closed-loop client population, as used by fixed-concurrency latency-vs-throughput frontiers.
  - **Two entry points.** In an experiment spec, write `[frontier] concurrency = [N₁, N₂, …]` (docs/design/frontier.md). `plan --stage frontier` expands that into one run.v2 per N, with `[workload] fixed_concurrency = N` and `composition = { op = "sessions" }` (rate and horizon_s dropped). `[workload].fixed_concurrency` is the direct run.v2 key that `spotlab-run` reads; write it by hand only in a single-run config.
  - Requires `form = "session"` and `composition.op = "sessions"` **without** `rate`; it is an error together with `rate` or with `op = "replay"` (the two start processes are mutually exclusive). 1 ≤ N ≤ u32::MAX.
  - Requires `timeouts.t_abandon_s > 0`. With 0, every session would time out at its own release and refill at the same instant forever.
  - N client slots k = 0..N−1 each start a session at t = 0. When slot k's session ends, slot k starts its next session at that same time. A session ends at its last turn's completion, or at its first abandoning outcome (`TimedOut`, or `Failed`: dropped, rejected, session deadline). Turns of an abandoned session still in flight drain as before, but they no longer hold the slot. There is no think time: the session form has no session-level gap (within a session, per-pred `gap_s` and anchors apply as usual).
  - Kills do not end a session: killed turns follow the normal resubmit path (§7 `FailKind`), and the slot refills only when the session ends.
  - Slot k's i-th session plays file session `key_hash(rep_seed, ["fc_session_pick", U(k), U(i)]) mod n_sessions` (with replacement). Slot k's sequence of picks is therefore identical for every N and every timing, so runs at different N are paired.
  - Draw indices (ids, units, namespaces, tie order) are assigned in activation order: slots 0..N−1 take draws 0..N−1 at t = 0; each refill takes the next draw. `counted` = start ∈ [t_warm, t_end), as for `sessions`.
  - `composition.horizon_s` is the admission horizon: no session starts at or after it, and a slot whose session ends after the horizon stays empty. Absent (what the planner's frontier stage writes: `composition = { op = "sessions" }` plus the key) means unbounded, the same default as rate-driven `sessions`: sessions keep restarting until the run stops (t_end + T_sess_max, or the refund tail, §6.2). The load therefore stays at N through the whole costed window [t_warm, t_end), and sessions started at or after t_end are simulated but not counted.
  - Before the horizon, exactly N sessions are live (started, neither finished nor abandoned) at all times.
  - **Churn guard.** More than 16·N refills at one timestamp stop all refills, and the run fails with an explicit error. This covers sessions that end at their own start through any path, such as every turn being rejected at release.
  - Two sessions ending at the same instant refill in the order their ending outcomes are notified. That order is deterministic: it is the driver's or engine's event order. The slot notified first takes the lower new draw, so its first turn releases first at that instant: the release tie order is (t, draw, position). A harness that notifies in release order refills the lower old draw first (pinned by `fixed_concurrency_simultaneous_ends_pin_draw_and_release_order`).
  - The key enters `run.toml` and so the `run_id` (one run per N). It is not part of `candidate_id` or `env_id`. When the key is absent, runs, ids and outputs are unchanged. The manifest's `components.workload` gains `fixed_concurrency` only when the key is set.
  - The planner's `rate = "calibrate"` does not apply; a fixed-concurrency spec carries no `rate`.
- **`headline_cells`.** The planner refuses robustness runs unless the spec hash recorded when the first failure run was planned has a non-empty `headline_cells`.
- **Notice override.** Experiment `[environment].notice` overrides the provider `[notice]`.
- **Lifecycle defaults.** A top-level `defaults = "experiments/defaults.toml"` (generated from `data/lifecycle/lifecycle_constants.json` by `python -m tools.planner.defaults`) fills omitted `[lifecycle]` / `[network]` axes and resolves the tokens `"default"`, `"low"`, `"high"`, `"warm"`, `"cold"`, `"untuned"` and `"sweep"` (= low, default, high); `init_s` resolves by model id, `boot_s` by `[timing].backend`, `"per_instance"` per candidate instance type.
- **Weight source.** The planner writes run.v2 `[network] weight_source = { per_client_gbps, aggregate_gbps }` from `weight_source_per_client_gbps` / `weight_source_aggregate_gbps` (or a run-form `weight_source` table). The former alias `weight_source_gbps` is removed in both experiment specs and run.v2 (an error); the provider-catalog per-type `weight_source_gbps` (§3) is unaffected.
- **Migration and speculation.** A migration-policy candidate carries its parameter values as run.v2 `[policy]`; a role with `spec ≠ "off"` gets `[roles.<role>.spec] { method, nextn, acceptance, drafter_kv }`. A spec value is searched only where the model (registry `mtp_heads`, or LLAMA + `eagle3_draft`) and a coverage tuple support it; otherwise the role is rejected with a `spec_*` reason.
- **Engines.** The planner writes `[engine].hardware = "auto"` by default; P/D roles that differ get `[engine.prefill]` / `[engine.decode]` (hardware, spec, kv_blocks, scheduler).
- **Event-conditioned runs.** Both arms carry `[pair]` (pair_id, arm, k, t0_index, t0_s, h_rec_s). With `spotlab-refstats`, the planner computes reference statistics once per (candidate fleet, hazard cell) and points the event arm's `process.age_file` at them.
- **Optional sections.** For `modes = ["failure_free"]`, `[environment]`, `[robustness]` and `[runs].long_horizon` are optional.

### 5.1 `experiment.v3` (planner search v3; docs/design/search-v3.md)

`schema = "experiment.v3"` accepts everything above plus the optional keys below. Absent keys mean
v2 behaviour, except the scheduler limits (absent = `"vllm_default"`). A v2 spec plans
byte-identically and is refused if it uses any v3 key.

```toml
[timing]
# max_num_seqs / max_batched_tokens: integer override or "vllm_default" (absent = "vllm_default"):
# vLLM get_batch_defaults at backend_version, tier per GPU (registry [vllm_batch_tier."<version>"]).
# performance_mode = "throughput" doubles both; all2all_backend selects the MoE batched-DP 256 rule.
# chunk_size: absent = long_prefill_token_threshold 0 (chunk = token budget); integer = threshold.
# prefix_caching = false is honored (IL enable_prefix_caching).

[search]
variant = ["bf16", "fp8dyn"]          # registry [models.<id>.variants.<name>]; candidate-level
concurrency = ["vllm_default"]        # + "kv_derived" (sensitivity only)
ff_rebill = true                      # one failure-free run per serving group, re-billed
policy_scope = { fix_policies = ["drain@notice", "overprovision_fallback"], except = "headline" }
# fix_policies entries: a policy label (every policy_params combination of it), the full label
# with parameters (search3.policy_label(table, params=True), e.g. 'vllm_restart{"pp_detect_s":0.0,...}'),
# or a table { policy = "vllm_restart", pp_detect_s = 0.0 } matching the label's candidates whose
# policy_params take those values (a parameter the candidate does not carry matches). Scoping never
# changes candidate keys; unmatched candidates run at headline cells only.
shape_screen = { enabled = false }    # §3.6 DEFERRED; only enabled = false is accepted
pd_pairs = "same_type"                # or [{ prefill = <shape key | table>, decode = ... }]
spot_fraction_coupling = "same"       # "independent" opt-in (P/D)

[search.aggregated]
tp = { default = [1, 2, 4, 8], "g7e.12xlarge" = [1, 2] }    # list, or per-type table
fleet = { mode = "headroom", headroom = ["+0", "+1", "+2", "x1.25", "x1.5"] }   # x-labels: headline cells only
max_instances = 24
on_demand_base = ["n_min"]            # N_min on-demand + headroom on spot

[runs]
long_horizon = { min_losses = 30, min_regime_cycles = 20, n_ref_instances = 12 }   # t_end "auto" with sizing

[budget]
reduction_rules = [{ keep_first = "headroom", n = 2 }, { fix = "variant", value = "bf16" },
                   { drop_types = ["g6e.12xlarge"] }, { fix_policies = [...], except = "headline" }]
```

- **Staging.** `plan --stage shapes` writes `shapes.parquet` (every shape with all rejection reasons
  and `dominated_by`) and `shapes.json` (pool universe, cells, failure-free cell keys, t_end);
  `size` writes `sizing.json` (`spotlab.sizing.v1`); `plan --stage main --sizing sizing.json`
  refuses any spec / shapes / commit / spotlab-run / option mismatch.
- **Failure-free rebilling.** With `search.ff_rebill = true`, only a legacy-equivalent resolved
  cell ([pricing design §4.3](design/pricing-providers.md#43-planner-impact)) emits
  `meta.ff_siblings` and suppresses those sibling runs. An ineligible cell plans its siblings
  separately and marks its failure-free lines with `meta.ff_rebill_eligible = false`. Cells with
  the same failure-free projection share the conservative eligibility decision. Analysis
  refuses to synthesize siblings for a line bearing that marker or for an incompatible saved
  run config or provider. Existing eligible lines need no marker.
- **Pricing axis.** Declare `pricing` once at the experiment root or under
  `environment`. A declaration is a table with `model`, an array of such
  tables, or a table with shared fields and a `values` array of overrides.
  The `discount` model accepts the existing `environment.discount` axis and
  retains the legacy encoding outside a paired pricing scenario. The shorthand `"discount:0.6"` sets the
  model and rate together.
- **Price evidence.** `trace` and `pool_constant` require `rows` pointing
  to the P1 spot JSONL. `meta` and `coverage` are optional paths and default
  to the rows path with `.meta.json` and `.coverage.json` appended.
  The planner pins all three inputs separately in run.v3, using the billed
  clock from the metadata. An explicit `quantize` must agree with that
  clock. Coverage applies to every spot pool in the planned pool universe.
  The metadata `provider` must match `name` in the cell's provider TOML.
  The planner reports `price_provider_mismatch` when these names differ.
  The planner fails on `price_pool_missing`, `price_no_predecessor`,
  `price_az_unmapped`, `price_no_admissible_start` and `price_window_uncovered`.
- **Price windows and controls.** Use offset-aware `start_utc` and
  `end_utc` to pin the calendar window. Both are required for the calendar
  control and optional for trace and start-averaged policies. A trace bounded
  by a window must fit its full horizon within the window, with coverage
  checked back to the opening billing boundary within one original coverage
  interval per pool. The trace and pool controls in the same scenario with
  the same evidence and bounds use the same
  `keyed_uniform(rep_seed, ["price_t0"])` start across candidates and arms.
  An explicit discount arm in that scenario emits run.v3 with the same start
  and candidate identity projection. If the discount matches multiple
  distinct draws, planning reports ambiguity.
  Open-arrival horizons include the configured drain cap
  (`windows.max_tail_s`, default seven days). Session horizons use the larger
  of session drain and the refund tail, capped by `max_tail_s`. Event
  horizons include the upper bound of the injection schedule.
  Both pool controls default to `stat = "duration_weighted_mean"`.
  Calendar also accepts the duration-weighted `median`. Set
  `exposure = "start_averaged"` on a `pool_constant` declaration to average
  over the common admissible starts and the fixed simulation cost window.
  That control requires a single fixed cost window and uses the
  `start_averaged:` prefix in its resolved `window_id`. Omitted calendar
  window IDs are derived from the UTC bounds. A supplied trace window ID
  preserves distinct windows even when they draw the same absolute start.
- **Market mix.** `search.<role>.market_mix` in a fixed-replica
  `experiment.v3` search takes one array of `{slot, market, count}` entries
  or an array of alternative mixes. Supported markets are `spot` and
  `on_demand`, with `active` and `standby` slots. Reservation markets require
  the reservation runtime. The active count must equal the number of packed
  instances. This axis is exclusive with the role's legacy market axes.
  Run.v3 resolves legacy `spot_fraction` and `standby` to the same sorted
  mix representation, including half-away-from-zero rounding for active spot.
- **run.v2 `[candidate]`** gains optional `variant` and `scheduler_profile = "kv_derived"`.
- **`[engine.scheduler]`** (v3): the resolved `max_num_seqs` / `max_num_batched_tokens`,
  `long_prefill_token_threshold`, and `enable_prefix_caching = false` when prefix caching is off.
  The tier and vLLM version are in `candidates.parquet`.
- `keep_first = "replicas"` is invalid with `fleet.mode = "headroom"`.
- **`[engine.scheduler] async_scheduling`** (bool, opt-in, default unset = sync `Q = 1`) and
  **`async_stop`** (`"eos"` default | `"max_tokens"`, only with `async_scheduling = true`): vLLM
  single-stage async scheduling (`max_concurrent_batches = 2`;
  docs/design/ttft-async-scheduling.md). Aggregated, single-stage, non-DP-attention,
  non-speculative engines without KV tiers only; anything else is refused, never run sync.
  Any spelling (even `false`) is exclusive with every `[engine.scheduler.pipeline]` key; `true` is
  exclusive with `overlap_schedule`. Ids: `false` hashes like unset (a scheduler table it leaves
  empty is dropped), `true` like `true` with `async_stop = "eos"` (v2 and v3). The manifest's
  engine entry gains `scheduling` (`mode`, `requested`, `queue_depth`, `async_stop`, `label`) only
  when opted in; `--mode ff` accepts the same keys and writes the same top-level `scheduling`.

### 5.2 Pipeline parallelism in the planner (docs/design/pp.md §7, package 6)

```toml
[search]
multi_instance = "pp"                 # experiment.v3 only; "none" (default) keeps the legacy search

[search.aggregated]                   # or [search.prefill] / [search.decode]
instance_types = ["g6e.2xlarge", "g6e.12xlarge"]
tp = { default = [1], "g6e.12xlarge" = [4] }   # P > 1 needs TP = the instance's GPUs
pp = [1, 2, 3, 4]                     # per-role width axis; omitted = [1]; "all" = 1..layer count;
                                      #   or per type, like tp: { default = [1], "g6e.2xlarge" = [5, 6, 7, 8] }
                                      #   (a "default" is required; values are lists or "all"; v3 only)
policy = ["vllm_restart"]             # PP policies: vllm_restart, pp_shrink_restart, pp_spotserve (pp.md §6.5)
pp_detect_s = [0.0]                   # optional PP axes ([search] or every role's table):
pp_restart_s = [60.0]                 #   pp_detect_s, pp_restart_s >= 0; pp_local_reload_gbps > 0;
pp_reload = ["local_survivors"]       #   pp_reload = "local_survivors" | "remote_all"
# pp_shrink_grace_s = [0.0]           # pp_shrink_restart only: >= 0 s to wait for a replacement
# pp_restore = ["drain"]              #   before shrinking; restore "drain" | "restart"
# spotserve_init_s = [60.0]           # pp_spotserve only: >= 0 s reconfiguration setup (default pp_restart_s)

[timing]
pp_workspace_gb = 2.0                 # per-rank workspace subtracted before KV (pp.md §4) [U];
                                      #   written as integer workspace_bytes = round(gb x 1e9)
max_num_scheduled_tokens = 8192       # optional PP engine knobs, written to
cudagraph_mode = "full_and_piecewise" #   [engine.scheduler.pipeline] of PP roles only
cudagraph_capture_sizes = [1, 2, 4]   #   (absent = pinned vLLM 0.32 defaults)
# analytic_traversal_s = 0.05         #   gate/debug only
# stage_timing = "per_stage"          #   per_stage (default) | equal (pp.md §3.2); recorded in
                                      #   [roles.<role>.pp].stage_timing (candidate id, identity)
# analytic_stage_extras_s = [0, 0.01] #   gate/debug only (with analytic_traversal_s)

[network]
pp_hop_latency_us = 100.0             # optional PP hop knobs (package 3), passed through
pp_hop_streams = 16
```

- **Gating.** `[search].multi_instance` is `"none"` or `"pp"`; any other value, or `"pp"` in an
  `experiment.v2` spec, is a plan error. With `"none"` a width `pp > 1` keeps the legacy
  `pp_deferred:<P>` rejection and legacy specs plan byte-identically. With `"pp"` every requested
  width P > 1 is a **configured PP shape** (shape key gains `multi_instance = "pp"`); width 1 stays
  the legacy single-instance shape (no PP keys, legacy identity and memory rules).
- **Static reduction rule (pre-declared).** For P > 1, one stage per instance with TP = the
  instance's GPUs (`pp_tp_not_full_node`); stage-local EP = TP when MoE EP is enabled, else 1
  (`pp_ep_not_stage_local`). Every requested width up to the layer count is checked
  (`pp_exceeds_layers` beyond it), uneven splits included.
- **Feasibility** (`feasibility.check_pp_shape`, separate from the PP1 checks): layer split as
  vLLM `get_pp_indices`; query heads divide TP; KV heads per rank H/TP (H ≥ TP, H % TP = 0) or one
  head per rank with TP/H copies (H < TP, TP % H = 0), else `pp_kv_heads_layout`; K/V projection
  weights replicated on each owning rank; per stage and rank, `HBM × (1 − workspace_frac) −
  weights − workspace_bytes` over the rank's bytes per KV block, floored (HBM = the catalog
  `hbm_gib_per_gpu × 2^30` rounded to integer bytes; `workspace_bytes = round(pp_workspace_gb ×
  1e9)`; both integers are written to the run config and sized from); the minimum over stages
  is the logical `kv_blocks` and must hold one full `max_model_len` = `model.max_seq_len` sequence
  (`pp_hbm_fit:*`; vLLM's startup check). A `[timing].kv_blocks` override is rejected for PP
  roles (`pp_kv_blocks_override`); a width above the role's `max_instances` is rejected per shape
  (`pp_exceeds_max_instances`); PP shapes without a `vllm_restart` policy in the spec are a plan error. Only one
  plain unwindowed attention layer group is validated (`pp_kv_format_unvalidated`). The AISim
  timing tuple is the PP1 tuple at the stage-local TP/EP (its whole-model memory fields are
  ignored). No DP-attention or speculation (`pp_dp_attention`, `pp_speculation`), a NIC required
  (`pp_no_nic`). `[timing].max_num_scheduled_tokens` above the shape's `max_num_batched_tokens`
  is `pp_max_num_scheduled_tokens`; an unknown `cudagraph_mode` is a plan error. **P/D with a PP
  role** (PP package 4): a PP prefill (P > 1) handing off to a PP1 decode role is supported (NIXL,
  pp.md §6.7) and sized by the reduced-ratio rule below; a PP decode role is rejected per shape
  (`pp_pd_unsupported:pp_decode`, and by the pair rule); a PP prefill with
  `[network] handoff_protocol = "off"` is a plan error (spotlab-run rejects both, and a configured
  PP prefill of width 1 in P/D). Registry inputs: `[models.<id>].pp = { vocab_size,
  tie_word_embeddings, embedding_precision }` (`embedding_precision` ∈ bf16, fp16, fp8;
  `pp_layout_inputs_missing` without the table). Candidate rules:
  `<role>:pp_policy:<name>` unless the policy is `vllm_restart`; `policy:pp_params_without_pp_role`;
  `<role>:pp_market_mix_not_whole_groups`.
- **Counts and sizing.** A PP replica is one placement group of P instances
  (`RoleLayout.pp_group`, `replicas_per_instance = 1`, `instances_per_replica = P`). Spot counts
  round the spot fraction on replicas (half away from zero) and multiply by P; standby counts are
  physical instances. Aggregated sizing and `fleet_n` count allocation units (PP groups), so
  `+1` adds P instances and `max_n = max_instances // P`. P/D pairs with a PP role reduce the
  ratio to coprime a:b and use one increment of `a·m` prefill and `b·m` decode replicas with
  `m = lcm(rpi_p / gcd(rpi_p, a), rpi_d / gcd(rpi_d, b))` (rpi per allocation unit; 1 for a PP
  group); legacy-only pairs keep `pd_units`. A PP sizing probe uses the first `vllm_restart`
  policy table in spec order.
- **Identity and dominance.** `[candidate.<role>]` of a configured PP role gains `pp = P` and
  `multi_instance = "pp"` (so the candidate id changes with P). The planner candidate key of a
  candidate with configured PP roles also hashes their run config `[roles.<role>.pp]` tables
  (inputs and `expect`, field names as written): `id_of({"candidate": cand, ["policy": …,]
  "roles": {role: {"pp": table}}})`, so a layout input that leaves `kv_blocks` unchanged (tied
  embeddings, workspace, HBM) still changes it; legacy and PP1 keys are unchanged. The run
  config itself carries the table, so run.v2 `run_id` (the whole config) covers it. **Rust
  follow-up:** `manifest::candidate_id` and the run.v3 identity projection
  (`config/identity.rs`) must add the same `roles.<role>.pp` projection for parity (until then
  run.v3 PP candidate ids resolved through `spotlab-run identity` omit it). The engine-identity
  check also compares the resolved layout. PP exact dominance adds the ordered layer/weight/KV layout,
  stage-local TP/EP, the resolved `[timing]` graph mode, capture sizes, batch inputs and stage
  timing (`"unresolved"` when absent) and the `[network]` hop inputs to the base signature (whose catalog
  simulation key already carries fabric, NIC caps, single-flow and burst schedule). Legacy
  signatures are unchanged. `candidates.parquet` / `shapes.parquet` gain `pp_*` columns on PP rows
  only.

---

## 6. Run artifacts `run.v2`

One directory per run: `runs/<experiment>/<run_id>/`.

### 6.1 `run.toml`

The expanded single-run config (`schema = "run.v2"`). Its keys, defaults and validation are documented in the module doc of `spotlab/src/driver/config.rs` (serde, `deny_unknown_fields`): sections `[engine]` (+ per-role `[engine.prefill]` / `[engine.decode]`), `[workload]`, `[windows]`, `[[slo]]`, `[timeouts]`, `[candidate]` (+ role tables, optional `variant`, `scheduler_profile`); `[engine].handoff_connector` (P/D hand-off connector: `"nixl"`, the default at every pipeline width, or the opt-in `"first_token_with_kv"`, SGLang / Dynamo style), optional `[policy]` (migration parameters; `detect_s`, the detection delay of zero-lead kills for every role (`pp_detect_s` is an alias; both set and different is an error), s, finite ≥ 0, default 0, arch.md §8.9, entering the run identity only when non-zero (an explicit 0 leaves run.v2 and run.v3 ids unchanged); `overprovision_fallback`: `rebalance`, `rebalance_probe_s`, `rebalance_cooldown_s`, `rebalance_budget_frac`, `rebalance_drain_timeout_s`, `od_fallback`, availability.md §4.4), `[lifecycle]`, `[network]` (`weight_source`, `deser_gbps`, `parallel_streams`, `loader`, `burst_s`, `transport_efficiency`, `sharing`, `class_weights`, `class_priority`, `handoff_flow_cap`, `handoff_protocol`, PP: `pp_hop_latency_us`, `pp_hop_streams`), `[environment]` (episode windows: `unavailable = { params, params_sha256, scale, … }` and `launch.on_demand.in_spot_window`, availability.md §4.1), `[runs]`, optional `[outputs]` (`fleet_mix`, `policy_notes`, `event_digest`, `subwindow_s`, availability.md §4.4), optional `[pair]` and `[roles.<role>.spec]`.

Default routers: `[engine.router]` defaults to `kv_aware` (load weight 1: novel prompt tokens plus queued prefill tokens). `[engine.decode_router]` defaults to `kv_aware_decode` with load weight 1, a Dynamo-inspired cost (after Dynamo's KV router, not its exact score). It adds two terms:
- the tokens the hand-off must move: the prompt minus the prefix resident in the decoder's HBM, capped as the connector caps it (under NIXL the boundary block always travels);
- the decoder's KV load: blocks its sequences hold, plus blocks already claimed by hand-offs in flight to it and by requests delivered there and waiting for admission (each less its pinned prefix).

The load is in tokens of block capacity (blocks × block size) for both held and incoming KV; the transfer term is in logical tokens. A decoder whose free KV, less its incoming claims, cannot hold the transfer suffix is passed over while another can. vLLM's reference P/D proxy picks decoders round-robin instead; `round_robin` and `least_loaded` model that. Before this fix, the decode load counted running sequences at one token each, so on prefix-heavy traces hand-offs concentrated on whichever decoders held the prefixes.

Set `policy = "spotweave"` in `[engine.router]` to opt into SpotWeave routing. This also selects SpotWeave for the P/D decode pool by default. An explicit `[engine.decode_router]` can override it. The same two tables can be set in an experiment spec, where the planner applies the Decode override to P/D candidates.

SpotWeave prices Prefill backlog and remaining prompt work using the engine's compute model and the available prefix. For P/D with SpotWeave on both pools, it also forecasts the downstream KV hand-off. At the actual hand-off it scores Decode candidates using KV bytes, native link contention, decode load, and estimated room for the request. The selected engine still runs the batches and the configured recovery policy handles interruptions.

`[engine.memory]` accepts the IL memory tier selection. The selected hardware must define each tier and links that connect it to a GPU. `[engine.prefill.memory]` and `[engine.decode.memory]` replace the common table for their role. An empty role table selects the defaults. When both P/D roles use tiers, they must agree on `backup`, `hit_refresh` and `promote_fill` because the memory graph shares those policies. Configured PP roles require HBM-only KV. The run.v3 identity and engine manifest include the effective nondefault memory selection per role.

An additional full Prefill replica can reuse published KV through a hardware store with `per = "cluster"` and links to the Prefill GPUs. These settings select a store named `shared_kv`.

```toml
[engine.prefill.memory]
tiers = ["shared_kv"]
write = { policy = "write_through" }
source = { policy = "min_time" }
```

Writes and reads use the hardware memory graph. Another Prefill replica can fetch the prefix or recompute it, based on the native time estimate. The fleet counts and bills the extra replica as Prefill capacity.

**PP stage timing and memory (pp.md §3.2–3.3, §4; package 3).** A configured aggregated PP role with width P > 1 (`multi_instance = "pp"`, `vllm_restart`) must carry `[roles.<role>.pp]` (the planner's stage layout inputs and `expect`; written by package 6) and `[engine].kv_blocks` equal to `expect.kv_blocks`. spotlab-run recomputes the layout from the model TOML, the table's inputs and its `hbm_bytes` (not the hardware preset; `PpLayout::resolve`, the planner's arithmetic in f64), and refuses the run unless the stage split, head layout and block counts match exactly and bytes within 4 B per rank. The table is rejected on P = 1 and legacy roles; P/D with PP stays rejected (package 4). Optional engine knobs, rejected on non-PP roles and in `--mode ff`:

```toml
[engine.scheduler.pipeline]            # defaults = pinned vLLM 0.32, sync V1 runner (Q = P)
max_num_scheduled_tokens = 8192        # per-batch budget; default max_num_batched_tokens
cudagraph_mode = "full_and_piecewise"  # | "piecewise" | "none" (eager: no row padding)
cudagraph_capture_sizes = [1, 2, 4]    # default vLLM's list up to min(2·max_num_seqs, 512, max_num_batched_tokens)
analytic_traversal_s = 0.05            # debug/gate only: injected full traversal T, a constant or
                                       # [[tokens, seconds], …] (piecewise linear in the rank's
                                       # prefill tokens + decode requests); replaces the pricer
stage_timing = "per_stage"             # | "equal"; default per_stage (see below)
analytic_stage_extras_s = [0.0, 0.01]  # debug/gate only, with analytic_traversal_s and per_stage:
                                       # the extras e_s, one per stage (default zeros)
```

**Stage timing** (pp.md §3.2). Each batch is priced once on the role's pp = 1 pricer as the full traversal `T(b)`. `per_stage` (default): stage `s` computes for `τ_s(b) = (n_s/L)·(T(b) − E) + e_s`, with `n_s` the layout's layers per stage (`L = Σ n_s`) and extras `e_s`: AISim's embedding op (`*_embedding` + `*_embedding_ar`) on stage 0 and its `lm_head` op (`*_logits_gemm`) on the last stage, read once per tuple from the role's own AISim engine (`decode_step_per_op` at one decode row, isl 1024), `E = Σ e_s`, so `Σ τ_s = T(b)`. Sampling is not an AISim op and is not modeled. A traversal shorter than `E` (an injected analytic `T` only) goes to the extras pro rata. Without a per-op pricer (roofline) the extras are zero. `equal`: `τ_s = T(b)/P` (the MVP's equal-stage split; byte-identical to builds before per-stage timing). When `[roles.<role>.pp].stage_timing` is present it must equal the resolved mode.

Engine semantics follow pp.md §3.3: the engine loop is vLLM's `step_with_batch_queue` (an empty formation takes a zero-duration queue slot; the loop blocks on the oldest batch while the queue is full or after an empty formation); a running request whose work is in flight is skipped; on KV allocation failure the FCFS running tail is preempted even with work in flight (blocks freed at once, stale outputs still deliver their sampled token, re-admission after they drain); cancellation frees blocks at once. Stock async V2 (`Q = P + 1`) is not modeled.

Hops: `x = pp_hop_latency_us + wire_bytes / r_link`; wire bytes = transmitted rows (graph-padded or eager) × 2 tensors × hidden × activation bytes; `r_link` = min(sender tx and receiver rx NIC caps at hop start, total and protocol sub-cap; per-hop cap = catalog single-flow limit (`rdma`, or `ip_placement_group` else `ip`) × `pp_hop_streams` × TP × transport efficiency). The hop protocol is `rdma` when the instance has a catalog RDMA sub-cap, else `ip` (NIC total when the catalog has no protocol caps). `manifest.components.engine[k].pp` records the resolved layout (`stage_layers`, `weight_bytes_per_rank`, `kv_bytes_per_block_per_rank`, `stage_kv_blocks`, `kv_blocks`, `tightest_stage`, …), its approximation label, and `timing` (`model`: `per-stage (AISim layers + embedding/lm_head)`, `equal-stage split: tau = T(b)/P of the pp=1 traversal priced at submission` (equal mode: the legacy string, and no `stage_split`), or for gate/debug `per-stage (analytic traversal + injected extras; gate/debug)` / `per-stage (layers only; the pricer has no per-op breakdown)`; `stage_split` (per-stage modes only) with `mode`, `stage_layers`, `extras_s`, `extras_source`, `end_ops` {`embedding_s`, `lm_head_s`} and the sampling note; the omitted receive-side TP all-gather label, engine and runner labels, queue depth, graph mode and capture sizes, hop protocol, latency, streams and cap, and the traversal source: `pricer` or `analytic`); `weight_load[k].pp_stage_bytes` the per-stage resident bytes each member loads. Setting `SPOTLAB_PP_TRACE=<path>` makes `spotlab-run` write a stage-event trace as JSONL; results are unchanged. Lines, in order:

- `{"kind": "meta", "pool", "P", "Q", "budgets": {"max_num_batched_tokens", "max_num_scheduled_tokens", "long_prefill_token_threshold", "max_num_seqs"}, "kv": {"num_blocks", "block_size"}, "network": {"hop_latency_s", "wire_bytes_per_row", "graph_mode"}}`: one per traced pool and stage count `P`. A pool whose replicas restart smaller on survivors (`pp_shrink_restart`, pp.md §6.5) has one line per layout it ran (its `P`, `Q` and KV blocks), so a run without a shrink keeps one line per pool;
- `{"kind": "batch", "pool", "worker_id", "stages" (the worker's `P`, joining the batch to its pool's `meta` line), "seq", "submit", "tau" (T/P), ["stage_tau": [τ_s per stage], per-stage timing only], "entries": [[request, attempt, start, positions], …], "compute": [[start, end] per stage, null if never started], "hops": [{"boundary", "start", "end", "wire_bytes"}, …], "retire"}`: one per submitted batch; `end`/`retire` are null when the worker was removed first (a cancelled request's batches still run to retirement, §3.3 A5);
- `{"kind": "request", "request_id", "arrival", "prompt", "output_target", "token_times", "ttft", "itl"}`: one per request;
- `{"kind": "handoff", "request_id", "start", "end", "bytes", "outcome", "legs": [{"src_slot", "dst_slot", "src_node", "dst_node", "layers", "bytes", "moved"}, …]}`: one per recorded P/D hand-off (PP package 4; with `--outputs full`), `legs` empty for a single-flow hand-off and `moved` null while in flight. The P/D gate compares these per leg; the stage-event adapter ignores them.

Field names follow the `pp_trace.v1` reference (`tools/pp_reference`) where it has one.

`manifest.timing_model` is `analytic` when every role is a PP pool timed by `analytic_traversal_s` (`analytic+aisim` / `analytic+roofline` when only some are), else `aisim` or `roofline`.

**Configured PP roles (pp.md §6.1, §7; planner package 6).** The planner writes, for a role at
width P > 1:

```toml
[candidate.aggregated]
instance_type = "g6e.2xlarge"
tp = 1                                   # = the instance's GPUs
ep = 1                                   # stage-local
pp = 3
multi_instance = "pp"                    # role-level selector (Rust RunConfig::role_uses_pp)
replicas = 2                             # PP replicas (placement groups); instances = replicas x pp
spot_fraction = 0.5                      # spot = round_half_away(spot_fraction x replicas) x pp

[engine]
kv_blocks = 8652                         # tightest-stage block count (logical KV capacity in blocks)

[roles.aggregated.pp]                    # layout inputs + the planner's resolved values
stage_layers = [27, 27, 26]              # layers per stage, stage order (vLLM get_pp_indices)
vocab_size = 128256                      # registry [models.<id>].pp
tie_word_embeddings = false
embedding_precision = "bf16"            # bf16 | fp16 | fp8
hbm_bytes = 47244640256                  # catalog hbm_gib_per_gpu x 2^30, integer (required; Rust sizes from it)
gpu_memory_utilization = 0.9             # 1 - planner workspace_frac
workspace_bytes = 2000000000             # round([timing].pp_workspace_gb x 1e9), integer; both sides size from it
stage_timing = "per_stage"               # [timing].stage_timing (default per_stage); must match the resolved
                                         #   [engine.scheduler.pipeline] stage_timing; enters the candidate id
                                         #   (see "Stage-timing compatibility scope" below)
[roles.aggregated.pp.expect]             # recomputed by spotlab-run; a mismatch is a build error
kv_heads_per_rank = 8
kv_head_copies = 1
weight_bytes_per_rank = [25208997274, 23107650970, 24353158349]   # per stage, rounded
kv_bytes_per_block_per_rank = [1769472, 1769472, 1703936]               # per stage
kv_blocks = 8652                         # = min over stages = [engine].kv_blocks

[[roles.aggregated.pp.shrink]]           # pp_shrink_restart only: each narrower P' that fits one
stage_layers = [40, 40]                  #   max_seq_len sequence (strictly decreasing widths < P;
[roles.aggregated.pp.shrink.expect]      #   the planner stops at the first misfit); same inputs as
kv_heads_per_rank = 8                    #   the parent table, recomputed and checked like it
kv_head_copies = 1
weight_bytes_per_rank = [37227208704, 37227208704]
kv_bytes_per_block_per_rank = [2621440, 2621440]
kv_blocks = 3901

[policy]                                 # PP policy axes when swept
name = "vllm_restart"                    # or "pp_shrink_restart" (+ pp_shrink_grace_s, pp_restore),
                                         # or "pp_spotserve" (+ spotserve_init_s)
pp_restart_s = 60.0
```

The shrink entries are optional and appear only on `pp_shrink_restart` and `pp_spotserve`
candidates (for `pp_spotserve` they are the re-shard's candidate layouts), where they are
run identity (they sit inside `[roles.<role>.pp]`); a shrink table under any other policy is a
build error. Shrink layout `layout_id` = 100·P′ + role index (the planned layout is the role
index). The manifest's `components.engine[..].pp.shrink` lists each resolved P′ (stage layers,
weight bytes, stage KV blocks, queue depth, stage split). The example's numbers are illustrative.

A PP role's `[engine.scheduler]` gains `[engine.scheduler.pipeline]` (`max_num_scheduled_tokens`,
`cudagraph_mode`, `cudagraph_capture_sizes`, `analytic_traversal_s`, `stage_timing`,
`analytic_stage_extras_s`) when `[timing]` sets any of them; `[network]` passes `pp_hop_latency_us` / `pp_hop_streams` through.

**Stage-timing compatibility scope.** Planner-written PP tables now carry `stage_timing`, so every PP
candidate id, run config and `run_id` changes from builds before per-stage timing, in both modes
(intended: the timing mode is part of the candidate). What stays byte-identical in `equal` mode is
spotlab-run's behaviour and outputs for a given run config: event timing, traces and every output
file, with the manifest's legacy `timing.model` string and no `timing.stage_split`. PP1 and legacy
candidates are unchanged.

Rust (package 6, `driver/config.rs`, `config/identity.rs`, `build/{fleet,manifest}.rs`) must
accept `[roles.<role>.pp]` for configured PP roles only, size from its `hbm_bytes` (not the IL
hardware's memory capacity), recompute the layout from the model TOML's
geometry plus these inputs (vocabulary, tied embeddings and embedding precision come only from this
table, sourced from the planner registry, never from the model TOML) under pp.md §4, compare it with `expect` (bytes within rounding; block counts
exactly) and use `[engine].kv_blocks` as the logical capacity. `candidate_id` already hashes the
role's `pp` and `multi_instance`. P = 1 configured roles and legacy roles never carry the table.
The table is run identity: the run.v3 semantic projection carries it verbatim (run config field
names) at `roles.<role>.pp`, next to `roles.<role>.spec`, so any input or `expect` change changes
`run_id`; PP1 projections are unchanged.
The `[engine].spec` of a PP role is the AISim PP1 artifact of the stage-local TP/EP.

Availability config checks (parse time): `unavailable.params` needs `params_sha256` (64 lowercase hex) and excludes `from_fit` / `samples_s`; the other episode keys need `params`; `scale` finite and > 0; `n_ref` ≥ 1; `probe_s` finite and ≥ 1.0 or `"oracle"` (default 180); `rebalance` ∈ {`none`, `spothedge`}; `rebalance_probe_s` and `rebalance_drain_timeout_s` finite and ≥ 1.0; `rebalance_cooldown_s` finite and ≥ 0; `rebalance_budget_frac` ∈ (0, 1]; the OPF keys only with `overprovision_fallback`; `subwindow_s` finite and > 0; `in_spot_window.p_available` ∈ [0, 1]. At build, spotlab-run reads the params file once, refuses a SHA-256 mismatch, and parses that buffer. OPF accepts `replace_at = "kill"` (same as absent) or `"notice"`, and supports both rebalance and fallback settings.

`spotlab-run --mode ff <ff.toml> <out_dir>` is a separate, flat failure-free consistency config (workload file, model TOML, IL hardware, tp, dp_attention, replicas, kv_blocks, spec, systems, `[scheduler]`, `[router]`) used by `tools/validation/`; it writes `requests.jsonl`, `summary.json` (`spotlab.ff_summary.v1`) and `manifest.json` (`spotlab.ff_manifest.v1`).


#### run.v3 input references and identity

The run.v3 loader uses the same working-directory convention as run.v2. It accepts each
file or directory as an inline `InputRef` table such as
`provider = { path = "providers/aws.toml", sha256 = "<64 lowercase hex digits>" }`.
For hardware inputs, use `hardware_file` in place of `hardware`; role-level hardware
overrides replace either inherited form. For availability inputs,
`environment.unavailable.params` is one InputRef. run.v2 continues to use its
separate `params_sha256` key.

The loader verifies each effective input using its field's kind. Ordinary files use SHA-256
of the bytes. Workload and eviction-trace files frame the two digests as
`spotlab.inputref.v1\nfile\0<H(file)>\nsidecar\0<H(meta)>\n`. AISim systems
directories hash `spotlab.dirmanifest.v1\n` followed by `<relpath>\0<H(file)>\n`
records sorted by UTF-8 relative path. Every regular file participates, including hidden
files. Empty directories contribute no records. The loader rejects symlinks at the directory
root and within it, as well as non-regular entries.

The loader validates all `market_mix` entries before dropping zero counts from the identity
projection. Duplicate slot, market and reservation tuples are rejected. Shorthand
`standby_market` must name a supported market even with zero standby instances.
For a trace configured with `process.files`, put each `pool_map` on its file entry.

`spotlab-run identity <run.toml>` emits `{run_id, env_id, candidate_id, inputs, r}`.
`identity --batch` accepts JSON lines with `{"path": "..."}` or
`{"text": "...", "base": "..."}` and emits one result or `{"error": "..."}` per
line in order. The execution ID hashes the sorted, compact JSON of the resolved
semantic config `r`. Input references in `r` contain only `kind` and `sha256`.
Absent options are omitted, infinities are strings, and floating-point zero is
canonicalized to positive zero. The run.v2 identity response uses the legacy raw-TOML
projection, where non-finite floats are encoded as JSON null. A run.v3 manifest uses
`schema = "run.v3"` and carries the same three IDs as the identity response.
`spotlab-refstats` emits the same execution ID as `run_config_hash`.
The full input table and projection rules are in
[pricing-providers §4.0](design/pricing-providers.md#40-identity-and-reuse-contract-rev-5-gate-g-id).

Plan lines carry input snapshots under `inputs`. run.v3 uses the execution ID as the
planner key; run.v2 retains its legacy key. Resume checks the planned content against
the files at their execution locations, and merged index entries must agree with the
plan snapshot. A successful run.v3 entry must also carry the planned execution ID.

### 6.2 `manifest.json` and `timing.json`

```json
{ "schema": "run.v2", "run_id": "…", "experiment": "…", "candidate_id": "…", "env_id": "…",
  "mode": "long_horizon", "rep": 3, "split": "selection | heldout",
  "pair": { "pair_id": "…", "arm": "base | event", "k": 2, "t0_s": 0.0, "t0_index": 0, "victim_ages_s": [], "cost_window": [0.0, 0.0] },
  "commits": { "spotlab": "…" }, "il_patches": ["1", "2", "2b", "3", "4", "5", "6", "7", "8", "10", "11", "12", "13", "14", "15", "16", "17"], "timing_model": "aisim | roofline | analytic | analytic+<aisim|roofline>",
  "timing_keys": [], "router": { "entry": "kv_aware", "decode": "kv_aware_decode" },
  "components": { "workload": {}, "process": {}, "victim": "fraction", "availability": {}, "provider": {}, "policy": "drain",
                  "replace_at": null, "weight_load": {}, "engine": {}, "flow_sharing": {}, "handoff": {} },
  "pool_universe": [], "seeds": { "run": 0, "seed_base": 0 }, "consumed": { "pool_events": 0, "releases": 0 },
  "status": "ok | infeasible(<reason>) | error", "warnings": [] }
```

`pair` is present only for event-conditioned runs. `commits` currently records only the spotlab build (`SPOTLAB_GIT_SHA`); AISim and AIC provenance come from the compiled spec and its sidecar. `candidate_id` hashes `[candidate]`, plus `[policy]` when present (migration parameters), plus `candidate.spec = {role: "<method>-<nextn>"}` for roles with `[roles.<role>.spec]` (the planner's `spec` axis value; ids without speculation are unchanged); the ledger has a `<role>_spec` column; `env_id` hashes `[environment]`, `[lifecycle]`, `[network]` and `provider`. `components.opf` (the resolved `overprovision_fallback` parameters) is present only when `[policy]` gives an OPF key. With `unavailable.params`, `components.availability` holds `spec` without the episode parameters plus `episodes`: `params`, `params_sha256`, `schema`, `scale`, `file_defaults`, `overrides` (as given), `choices` (`trigger_configured`, `trigger_source` = `override` | `file_defaults`, `duration`, `parameter_set`), `probe_s` (number or `"oracle"`), `resolved` (the model's `info()`: trigger, overlap, scale, pool map, set summaries, `shock_coupled`, `od_in_spot_window`) and `trigger_rate` = `{ basis: "regime_stationary", per_pool: { <spot pool>: { events_per_day, triggers_per_day, p_trig_mean } } }` (stationary regime process: 86400 · Σ_r π_r λ_r E_r[p_trig(f)], λ including ρ·market) or `{ basis: "not_available", per_pool: null }` for other processes. Legacy configs gain neither key. `components.handoff` (resolved hand-off protocol, per-role caps) gains, only when a PP prefill role hands off (PP package 4), `connector = "nixl"` and `kv_layers` = decoder layers per stage per role in IL pool order (`null` for a non-PP role), e.g. `[[16, 16], null]`, and, only when a role has `pp_shrink_restart` variants, `kv_layer_variants` = per role the variants' decoder layers per stage (narrower layouts, a width-1 variant as one count), e.g. `[[[24, 24], [48]], []]`; other runs' manifests are unchanged. `il_patches` is `IL_PATCHES`: every IL patch compiled into the build (strings, `"2b"` included; the same list in `--mode ff` manifests). `timing.json` holds `wall_s`, `sim_s` and peak RSS, and is excluded from determinism checks.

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
| Event-conditioned runs | `recovery_end_s` = t₀ + H_rec (pre-registered `h_rec_s`, identical across arms and candidates), plus Δ fields |

Literal skeleton (exact key names):

```json
{ "schema": "summary.v1", "window": [0.0, 0.0],
  "bill": { "serving": 0, "idle": 0, "standby": 0, "startup": 0, "noticed": 0, "refunded": 0, "transfer": 0, "total": 0 }, "transfer_cost": 0,
  "n_counted": 0, "turns_counted": 0, "offered_tokens": 0, "completed_tokens": 0,
  "slo": { "<L name>": { "n_slo": 0, "n_slo_turns": 0, "q": 0.0 } },
  "secondary": { "usd_per_completed_unit": 0, "usd_per_delivered_token": 0 },
  "daily": [ { "day": 0, "partial": false, "cost": 0, "n_counted": 0, "n_slo": { "<L name>": 0 } } ],
  "per_pool": { "<PoolKey>": { "exposure_instance_days": 0, "provider_losses": 0, "pool_events": 0 } },
  "hist": { "ttft": { "counts": [], "under": 0, "over": 0 }, "tpot": {}, "max_gap": {}, "e2e": {} },
  "event": null }
```

- **`daily.day`** = floor((t − t_warm) / 86400). The last partial day is flagged `partial`.
- **Histograms** use log2-spaced buckets, 8 sub-buckets per octave, from 1e-4 s to 1e4 s, plus underflow and overflow counts. They are mergeable across runs.
- **`event`** is null except in event-conditioned runs.
- **`migrations`** (IL patch 8, docs/design/migration.md §6): `{ attempted, succeeded, aborted, aborted_by_reason: { <reason>: n }, bytes_migrated, bytes_aborted, bytes_moved_aborted, evictions, dst_preemptions_while_shells_held, recovery_paths: { <recovery_path>: n counted requests } }`. All zero for policies that do not migrate. `transfer_cost` includes `bytes_migrated` and `bytes_moved_aborted` (the bytes aborted migrations' flows moved; same-zone).
- **`summary.daily`** and `summary.subwindows` (§6.3a) share one code path (`Driver::periods` in `record.rs`): instance bills over each period (every category, refunds and the minimum top-up included), weight-load transfer charged at flow start, migration bytes at delivery or abort, units by start time. Attribution differs: `summary.daily` keeps the pre-R3 quotient arithmetic exactly (units ⌊(t − t_warm)/day⌋, charges `(t − t_warm)/day` truncated, clamped), bit-identical for every input; `summary.subwindows` uses its serialized bounds (§6.3a).
- **`flows_by_class`** (optional, patch 7): per flow class (`handoff`, `rec`, `wl`, `offload`) over the whole run, all flows including IL hand-offs and offload transfers: `nic_seconds` (bytes over node-NIC edges ÷ edge capacity), `starved_s` (time some backlogged flow of the class got no bandwidth), `mean_slowdown` (null without completions), `completed`, `with_deadline`, `deadline_met`.

### 6.3a Availability outputs (docs/design/availability.md §5; outputs.v1, additive)

All absent at legacy defaults (the 13 goldens are byte-identical). Fixture: `spotlab/tests/fixtures/avail_outputs_v1/` (owned by WP R3, generated by the driver test `avail_outputs_fixture_is_current`, checked by `validate_availability_blocks`); `tools/tests/test_avail_e2e.py` runs `spotlab-run` with every flag and checks the run dir with `validate_run_dir`.

| Where | Addition | Written when |
|---|---|---|
| `pool_event` rows | `details.window` = the `WindowOutcome` serde form: `{outcome: "opened", start_s, end1_s, end_s, d_s, u, set}` (`u`, `set` null for an explicit event `unavailable_s`), `{outcome: "suppressed", open_until_s}`, `{outcome: "not_triggered"}`, `{outcome: "not_applicable"}` | `unavailable.params` |
| `launch_unavailable` rows | `details.reason` ∈ {`window`, `cap`, `launch_draw`, `od_in_spot_window`}, `window_event_id` (the opener the refusal is attributed to, or null), `retry_at_s` (the `until` the policy saw), `key_ns`; `until_s` stays the true end. Legacy rows keep `pool`, `slot`, `attempt`, `until_s`, `cause_instance` only | `unavailable.params` |
| `instances.jsonl` | `purpose` ∈ {`initial` (warm-start fleet), `replacement`, `standby`, `fallback`, `rebalance`} from `LaunchRequest.purpose` | `[outputs] fleet_mix` |
| `instance_events` kind `opf_note` | `details` = the typed `PolicyNote`: `{note: "recovery", victim, phase: notice\|kill\|retry, outcome: promoted\|launched\|adopted\|retry\|open, standby? inst? market? at?}` or `{note: "rebalance", od, spot (id or null), transition, reason: none\|notice\|kill\|refused}`; `instance` = victim or od; `event_id` = the callback's cause. Written when the `Action::Note` is applied, so a note row follows the action rows it describes. Never a `policy_action` row. | `[outputs] policy_notes` |
| `summary.availability` | `{per_pool: {<PoolKey>: {<c>_window, <c>_run}}}` for c ∈ {`events`, `opened`, `suppressed`, `not_triggered`, `not_applicable`, `coverage_s`, `refusals`}: `_window` counts by event / refusal time in [t_warm, t_end), `_run` in [0, sim_end]; `coverage_s` from the model's merged-union `CoverageTotals` (0 for pools without windows); `refusals` = `launch_unavailable` rows with reason `window`. One entry per `summary.per_pool` pool (the pool universe, every instantiated pool, pools with events) plus pools with window refusals. | `unavailable.params` |
| `summary.fleet_mix` | `{<role>: {…}}` (role names as in `per_role`, e.g. `aggregated`): `realized_spot_share` (null when the denominator is 0), `od_fallback_instance_s`, `deficit_s`, `rebalance: {prespin_started, committed, committed_od_terminated, abandoned, drained, drain_timeouts, drain_interrupted, adopted_as_recovery, probe_deferred_deficit, probe_deferred_budget}`, `subwindows: [{k, realized_spot_share, od_fallback_instance_s, deficit_s}]` (one per `summary.subwindows` item; `[]` without `subwindow_s`) | `[outputs] fleet_mix` |
| `summary.event_stream` | `{version: "pool_event_stream.v1", cutoff_s: t_end, n_events, sha256}` | `[outputs] event_digest` |
| `summary.subwindows` | `{subwindow_s, items: [{k, t0_s, t1_s, cost, bill, n_counted, n_slo: {<L>: n}}], residual_cost}`; w_k = [b_k, b_{k+1}) over one boundary sequence b_k = t_warm + kΔ (f64, for every k with b_k < t_end), then t_end, keeping only boundaries strictly greater than the previous one (`record.rs` / `outputs_schema.subwindow_bounds`: no zero-width item, also when Δ is below the spacing of doubles near t_warm; `k` numbers the kept items); bills, units (a time belongs to the last item whose `t0_s` ≤ it), `fleet_mix.subwindows` and the serialized `t0_s` / `t1_s` all use these doubles; `cost` = `bill.total`; `residual_cost` = `summary.bill.total` − Σ cost_k, as computed | `[outputs] subwindow_s` |

**Definitions** (all over [t_warm, t_end) or the sub-window; integrals of piecewise-constant per-instance indicators):
- **Realized spot share:** ∫ #{alive, active (launched active, or a standby once a plan promotes it), lifecycle `Serving`, no notice, not policy-draining, market spot} dt ÷ the same without the market condition.
- **`deficit_s`** = ∫ max(0, D(R)) dt, D(R) = N_target(R) − #{alive, active, no notice, not policy-draining, not rebalance-owned, lifecycle ∈ {Pending, Booting, LoadingWeights, Initializing, Serving} or Standby after its promotion}. N_target(R) = the warm-start fleet's active instances of R. Rebalance ownership runs from the `prespin_started` note naming the instance as `spot` to the `committed`, `committed_od_terminated`, `abandoned` or `adopted_as_recovery` note naming it: notes that open or close ownership must carry the same replacement id in `spot`. A fallback can own one replacement at a time. A closing note requires an open owner, and every other terminal note requires ownership to be closed already. Open ownership at run end is allowed. `validate_availability_blocks` enforces these rules.
- **`od_fallback_instance_s`** = ∫ #{alive instances with purpose `fallback`} dt.
- **N_target(R)** is passed to the policy once at driver construction (`RecoveryPolicy::set_role_targets`), so its budget / deficit logic uses this definition.
- **Rebalance counts** come from the policy's `rebalance` notes (whether or not `policy_notes` writes them; `fallback_created` and `fallback_interrupted` are not counted); `probe_deferred_*` from `RecoveryPolicy::probe_deferrals(role)` at the run end.
- **Event stream:** in `Driver::pool_event`, before victim selection and the used-pools filter, every consumed event with t < t_end appends `"{pool}\t{event_id}\t{t.to_bits():016x}\t{severity}\t{unavailable_s}\t{shock_id}\n"` (canonical `serde_json` values, `null` when absent; e.g. `0.0001`, `1.0`, `60.0`) in consumption order (`event_stream_line`). Two candidates of one environment therefore have equal digests whatever pools they use.

**Refusal probe** (availability.md §3.4): with `unavailable.params` and `probe_s` numeric (default 180), a refused launch returns `Unavailable { until: now + probe_s }` to the policy (`retry_at_s`), whatever the reason; `probe_s = "oracle"` and legacy forms return the true end. A probe time that is not finite or not > now is a policy error.

**Drain completion** (availability.md §3.5.4, as built on the replica-keyed API): `Ctx::drain_replica(key)` stops routing to the execution and lets its work finish (`ReplicaView.draining_since`). When its worker retires gracefully, the driver ends the execution (a `drained` row in `replica_events`) and calls `on_replica_drained` with the successor key in the next external step (after its loss dispatch and notices, before its timers). A policy drain writes a `drain` row to `instance_events` per member instance; the drain the driver starts at a notice writes none. A promoted standby that replaces a noticed serving replica (`overprovision_fallback`) does so make-before-break: the old execution drains and the policy retires its replica (`Ctx::retire_replica`, state `retired`), which is never repaired and is not counted as orphaned or degraded.

**Staged replacements load before the cutover.** A `Cutover::WhenStopped` plan for a serving replica (e.g. `drain`/`replay` with `replace_at = "notice"`) is staged: its launches boot at once, and when the staged execution shares no instance with the serving one (always at width 1) its members load weights (network flows) and initialize as soon as they have booted. Only the join waits for the old execution to stop. A staged plan that keeps a serving member (a PP survivor) restarts with that member, so its loads start at authorization (pp.md §6.4).

### 6.4 Optional JSONL artifacts

Written as `.jsonl.zst`; controlled by `[runs].artifacts` and always on for validation and F3 runs.

- **`requests`:** id, unit, thread, model, streaming, rec_arrival_s, release_s, attempts, ttft_s, tpot_s, max_gap_s, stall_count, e2e_s, status, output_tokens_delivered, input_tokens, cached_tokens_per_attempt, recovery [ {t_s, kind, instance} ], counted, slo_ok_by_L, recovery_path, migration_queue_s, migration_pause_s.
  - IL patch 8: `recovery_path` ∈ {`in_place`, `migrated`, `recomputed_at_notice`, `recomputed_at_kill`, `evicted_prefill`}, null when no notice touched the request. `migration_queue_s` (begin → freeze) and `migration_pause_s` (first commit on the destination − last commit on the source before the freeze) are summed over the request's migrations, null without one. Recovery kinds add `noticed`, `migrated`, `evicted`.
  - Status is one of `completed`, `timed_out`, `censored`, `unreleased`, `dropped`, or `rejected` (an assert).
  - `max_gap_s` across a kill is measured from the last committed token before the kill to the next token after resubmission.
  - `max_gap_s` and `stall_count` are null when patch 11 is absent.
- **`sessions`:** id, start_s, turns_total, turns_released, turns_completed, status (`completed`/`abandoned`/`censored`), makespan_s, rec_makespan_s, counted, slo_ok_by_L.
- **`flows`:** id, class (`handoff`/`wl`/`rec`; `rec` is produced only by `pp_spotserve` re-shard KV legs, ids `rec:ss:<instance>:<k>`, while its weight legs are `wl`, ids `wl:ss:<instance>:<k>`), src, dst, bytes, start_s, end_s, cancelled, and (patch 7) deadline_t, deadline_met, slack_at_completion (deadline − end), slowdown (actual ÷ alone-on-path at submission). The last four are null until completion; the deadline ones are also null without a deadline. A PP KV transfer (PP package 4: a NIXL hand-off from a PP prefill, or a PP→PP migration copy) is one row: `bytes` is the logical transfer, `end_s` its last leg, and `slowdown` is against the whole transfer alone (its legs sharing only with each other), not against each leg alone. Per-leg records (member pair, layers, bytes moved) are engine outputs (`HandoffFlow.legs`, `MigrationEvent.legs`, and for a two-phase copy `MigrationEvent.phase1_legs` on its ending event), not written to `flows`; hand-off legs also go to the opt-in `SPOTLAB_PP_TRACE`.
  - `handoff` lines (P/D, IL patch 15) add request, src_worker, dst_instance, via_nics and outcome (`delivered`/`cancelled`/`source_killed`/`destination_killed`; null while in flight at the run end, then end_s is null); `instance` is the source instance, `worker` the destination IL worker. `cancelled` = the flow was cut (outcome ≠ delivered).

### 6.5 Always-written JSONL artifacts

- **`instances.jsonl`:** id, pool, zone, role, key_ns, slot, market, standby, weights_resident, launched_s, running_s, ready_s, promoted_s, noticed_s, deadline_s, ended_s, end_kind (`provider_kill`/`user_terminate`/`censored`), initiator, age_at_kill_s, cause_event_id, cause_instance, bill (costed window), il_workers [ ]; `purpose` only with `[outputs] fleet_mix` (§6.3a). `promoted_s` is when the promoted standby joins serving (the promote action time + `promotion_latency_s`, equal to its `ready_join` time); the `promote` event row in `instance_events.jsonl` carries the action time. `ready_s` is null for a replacement that is noticed (or drained) before it is ready, because it never joins (arch.md §8.4).
  Run.v3 ended-instance rows add `kill_cause` (`capacity` or `user`). Censored rows omit the field.
- **`instance_events.jsonl`:** t_s, kind, instance, event_id, details. Outputs-v1 binaries drop `pool_event` rows of pools the run never used or tried (§6.7.5). `kind` is one of: `pool_event`, `notice`, `kill`, `drain`, `kill_workers`, `launch`, `launch_scheduled`, `launch_unavailable`, `ready_join`, `promote`, `terminate`, `detect` (only with `[policy] detect_s` > 0), and `opf_note` (only with `[outputs] policy_notes`). `detect` (arch.md §8.9): one row per deferred zero-lead kill, at its detection time; details `kill_s`, `detect_s`, `failed_at_kill` (failures held at the kill), `routed_to_dead` (requests and P/D hand-offs delivered to the dead replica during the window), `failed_at_detect` (those still parked at detection); the instance's `kill` row stays at the kill time, where its bill ends. `pool_event` details: `pool`, `severity`, `unavailable_s`, and `window` with `unavailable.params`; `launch_unavailable` details: `pool`, `slot`, `attempt`, `until_s`, `cause_instance`, `reason`, `window_event_id`, `retry_at_s`, `key_ns` (§6.3a). `drain`: a policy drain (`Ctx::drain_replica`), one row per member instance of the execution when the drain starts, details `replica`, `generation`; or a notice that cancelled a startup, details `cancelled_startup: true`.

### 6.6 Validation `validation.v1` (FROZEN)

**Config** (TOML): exactly one candidate.

- **Replica:** a single replica (one worker) by default, which excludes router differences.
- **Workload:** `composition = { op = "replay" }`.
- **Timing:** the `[timing]` pins, including `kv_blocks` set explicitly on both sides.
- **Window:** numeric `t_end_s`.
- **Reference:** the path to the AISim native-replay configuration that mirrors the run.

**Output:**

- `validation.jsonl` joins both sides on file line index. Per side: `ttft_s`, `e2e_s`, `mean_tpot_s`, `cached_tokens`, and status.
- `validation_summary.json` reports relative errors (mean, p50, p90, p99) for TTFT, TPOT and E2E, plus throughput, prefix hit rate and the count of unmatched requests.

### 6.7 Run outputs (`outputs.v3`; older `outputs.v1` / `outputs.v2` directories still read)

Design and rationale: `docs/design/outputs.md` (rev. 2).

**Source of truth:** `tools/common/outputs_schema.py`. That module defines the column lists, Arrow types, nullability, enumerations, row orders, summary additions, the `instance_events` filter and `validate_run_dir()`.
- The tables below are generated from it by `python -m tools.common.outputs_schema --markdown`.
- `analysis/tests/test_outputs_schema.py` fails if this section and the module disagree.
- Rust (WP R) writes exactly this. The planner (WP P) and analysis (WP A) read exactly this.
- A fixture run dir is at `analysis/tests/fixtures/outputs_v1/` (§6.7.7).

#### 6.7.1 Levels, files and `outputs.json`

`spotlab-run [--mode run] [--outputs minimal|standard|full] <run.toml> <out_dir>`:
- Without the flag, the level is `standard`.
- `--outputs` with `--mode ff` exits 2.
- The level is never part of `run.toml`, so it never enters `run_id`, planner keys or `spec_hash`.

The planner's `run` / `size --outputs L` append the flag only when given. `--passes` adds the
per-pass tables at any level (§6.7.9).

| Level | Tables written (besides the always-written `summary.json`, `instances.jsonl`, `instance_events.jsonl`, `manifest.json`, `timing.json`, `outputs.json`) | Intervals (s): fleet / role / replica |
|---|---|---|
| `minimal` | `actions`, `ts_fleet`, `ts_role`, `replica_events` | 60 / 60 / – |
| `standard` | + `ts_replica`, `requests`, `sessions` (closed loop only) | 10 / 10 / 10 |
| `full` | + `flows` | 1 / 1 / 10 |

Legacy `[runs].artifacts` (§6.4) is unchanged and orthogonal to the level.

**`outputs.json`** (written last; key order free):

```json
{ "schema": "outputs.v3", "level": "standard", "workload_form": "request", "roles": ["aggregated"],
  "slo_names": ["interactive", "relaxed"],
  "dt_s": { "fleet": 10.0, "role": 10.0, "replica": 10.0 },
  "files": { "requests.parquet": { "rows": 147000, "bytes": 4400000, "schema": "requests.v3" } },
  "instance_events_filter": "used_pools.v2", "cost_attribution": "final_bill_split.v1",
  "spotlab": "<SPOTLAB_GIT_SHA>", "backfilled_from": null }
```

| Key | Meaning |
|---|---|
| (all) | Exactly these keys, plus the optional `anomalies` and `passes`. |
| `workload_form` | `request` \| `session`. |
| `roles` | The candidate's active roles: `["aggregated"]` or `["prefill", "decode"]`. `ts_role` has one row per (interval, role) for exactly these; `summary.occupancy` is keyed by them. |
| `cost_attribution` | `final_bill_split.v1` (§6.7.3). |
| `slo_names` | The `[[slo]]` names in config order, used for the `{L}` columns. |
| `dt_s` | Equals the level's row in the table above; `replica` is `null` at `minimal`. |
| `files` | Lists exactly the level's tables (plus the §6.7.9 per-pass tables with `passes`), with row count, byte size and schema id. |
| `passes` | Optional, `true` when the run wrote the per-pass tables (`spotlab-run --passes`, §6.7.9). |
| `backfilled_from` | `null`, or `{ "old_spotlab", "new_spotlab" }` written by `backfill-outputs`. |
| `anomalies` | Optional, written only when nonzero: `{ "unknown_replica": n }`, observer callbacks (an IL pass or replica removal) naming a replica it never registered. They are ignored and counted, never expected; a nonzero count flags an observer/IL mismatch. |
| Determinism | `outputs.json` is byte-deterministic. Comparisons ignore `backfilled_from` and `spotlab` (the producing binary's sha; as `manifest.json` `commits` when the shas differ). |

**Run-dir comparison** (`merge-runs`, `backfill-outputs`; constants `CORE_FILES`, `SUMMARY_V1_KEYS`, `LEVEL_RANK`):
- **Core files** are `run.toml`, `provider.toml`, `instances.jsonl`, `instance_events.jsonl`, `summary.json`, `manifest.json` and legacy `*.jsonl.zst`.
- They are compared as in design §6:
  - `instance_events` after the §6.7.5 filter on both sides;
  - `summary.json` parsed, minus `SUMMARY_V1_KEYS` when either side is legacy;
  - `manifest.json` parsed, minus `relocated`, and also minus `commits` and `il_patches` when the spotlab shas differ.
- Output files are compared by bytes only at equal levels. The higher `LEVEL_RANK` wins (`legacy` = 0).

#### 6.7.2 Parquet tables

**Conventions:**
- **Compression:** zstd level 3.
- **Row groups:** at most 65,536 rows. Statistics are on.
- **No wall-clock metadata:** files are byte-deterministic for a given writer version.
- **Encodings:** `DELTA_BINARY_PACKED` is allowed on integer columns only. Float columns use `BYTE_STREAM_SPLIT` or `PLAIN`.

**Types:**
- `u8`…`u64` are unsigned Arrow integers; `f32` and `f64` are float32 and float64; `bool`.
- `string` is UTF-8.
- `dict` is UTF-8 that writers dictionary-encode. Readers normalize `dictionary<int32, string>` to `string`.
- `list<u32>` has non-null items.
- `list<recovery>` is `list<struct<t_s: f64 not null, kind: string not null, instance: u64>>` with non-null items.
- List child fields are named `item`. Items are non-nullable except in `list<u64?>` for v2 causal event IDs. The validator compares full types, including the child field.
- **Narrow integers saturate** (`attempts`, `stall_count`, `num_preemptions`, `turns_*`: u16 at 65535). `copy` > u32::MAX is a writer error.

**Null** is the Arrow field's `nullable` flag, and must match exactly. A non-nullable column contains no nulls.

**Units:**
- `s (abs)` is seconds of simulated time.
- `s` is a duration. In `requests`, durations are relative to that row's `release_s`.
- Money is USD; bytes and tokens are counts.

**`{L}` columns** repeat once per `slo_names` entry, in that order, at the template's position.

**Ids:**
- `copy` + `req_id` is the runtime `RequestId` `"<copy>/<req_id>"` (§0.4).
- Instance ids are `u64` (`InstanceId`).
- Worker ids are IL `WorkerId` `u32`, always the replica **leader**, in every table (`requests`, `flows` incl. hand-off ranks, `actions`, `ts_replica`). Writers capture rank → leader at `setup_fleet` / `add_workers`, because `Engine::replica_ranks` returns `None` after removal.

**Enumerations** (any other value is invalid):

| Column | Values |
|---|---|
| `status` | `completed timed_out censored dropped rejected` |
| `recovery_path` | `in_place migrated recomputed_at_notice recomputed_at_kill evicted_prefill` |
| `recovery.kind` | `noticed failed migrated evicted reroute resubmit` |
| sessions `status` | `completed abandoned censored` |
| `role` | `aggregated prefill decode` |
| replica `state` | `starting standby serving noticed draining ended` |
| flows `class` | `wl rec handoff` |
| flows `outcome` | `delivered cancelled source_killed destination_killed` |
| actions `kind` | `mig_begin mig_frozen mig_delivered mig_aborted mig_refused evict_request reroute resubmit policy_action` |
| actions `action` | `terminate launch resubmit drop timer migrate cancel_migration evict reconfigure drain_replica kill_workers retire_replica` (the `ctx::Action` variants, snake_case; `launch` includes `launch_standby`). Pre-convergence directories may also hold `drain promote reconfigure_pp assign_pp_standby` |
| actions `reason` | `no_capacity precondition source_killed dest_killed finished preempted cancelled policy` (`AbortReason::as_str`), or `notice` for re-routes |

**`slo_fail_{L}` bitmask** (u8; computed in f64 by the simulator; authoritative at boundaries):

| Table | Bits | 0 means |
|---|---|---|
| requests | 1 = TTFT > a + b·input_tokens; 2 = TPOT > TPOT_max; 4 = max gap > g; 8 = not completed (set **alone**, so the value is exactly 8) | met |
| sessions | 1 = a released turn failed its SLO; 2 = turns left unreleased; 4 = a turn completed after t_end + T_sess_max | met |

**Request timing fields** (all offsets from `release_s`):

| Field | Definition |
|---|---|
| `buffer_s` | first submission (time spent in the driver buffer) |
| `lost_s` | last submission − first submission |
| `first_sched_s` | first prefill pass of any attempt, write-once |
| `sched_s` | first prefill pass of the final attempt: write-once per attempt, cleared on resubmit and re-route, never moved by KV-preemption recomputes |
| `prefill_done_s`, `handoff_done_s` | IL `RequestTiming`, completions only |

Under DP-attention, the serving rank is mapped to its leader (map captured at add time, above).

**Request edge cases:**

| Case | Fields |
|---|---|
| `rejected` (IL `c.rejected`) | `ttft_s`, `tpot_s`, `max_gap_s`, `e2e_s`, `*_sched_s`, `prefill_done_s`, `handoff_done_s`, `num_preemptions`, `worker`, `instance`, `prefill_*` null; nothing is added to `cached_tokens` (writers must not reuse the completion path, which pushes a 0 before checking `rejected`) |
| failed or timed out while queued | `worker` / `instance` = the replica it was queued on (`FailedRequest.worker`); `sched_s` null |
| never reached a replica (driver buffer) | `worker`, `instance`, `prefill_*` null |
| P/D, ended before hand-off | `prefill_*` = the prefill replica; `worker` / `instance` = that same prefill replica |
| P/D, `output_tokens = 1` (completes on the prefill replica, no hand-off) | `worker` = `prefill_worker`; `handoff_done_s` = `prefill_done_s` |
| P/D decode-side KV preemption (`was_prefill` on the decode pool) | does not change `prefill_*` (only passes on the entry pool record it) |
| `prefill_done_s` / `handoff_done_s` after a retry | as IL reports them: aggregated keeps the earliest attempt's prefill time, P/D the final attempt's. Decompose TTFT with them only when `attempts = 1`. |

<!-- BEGIN generated: python -m tools.common.outputs_schema --markdown -->
**`requests.parquet` (`requests.v3`): one row per logical request.** Row order: (copy, req_id) ascending; req_id compared as UTF-8 bytes.

| Column | Type | Null | Unit | Meaning |
|---|---|---|---|---|
| `copy` | u32 | no | - | copy (splice) or draw (sessions) index of the RequestId; 0 under replay; > u32::MAX is a writer error |
| `req_id` | string | no | - | file request id (the part of the RequestId after `/`), verbatim |
| `unit` | dict | yes | - | file unit (session) id; null for open loop |
| `thread` | dict | yes | - | session thread (main-thread SLO); null if none |
| `model` | dict | yes | - | workload model field; null if none |
| `streaming` | bool | no | - | streaming request |
| `class` | dict | yes | - | workload class/tenant; null until a workload carries one |
| `release_s` | f64 | no | s (abs) | release time (= recorded arrival for open-loop replay) |
| `counted` | bool | no | - | inside the counting window (arch §6.2) |
| `status` | dict | no | - | final status: completed / timed_out / censored / dropped / rejected |
| `final_s` | f32 | yes | s | time the final status was reached − release; null iff completed |
| `attempts` | u16 | no | - | engine submissions incl. notice re-routes (0 if never submitted); saturates at 65535 |
| `input_tokens` | u32 | no | tokens | prompt tokens |
| `output_tokens` | u32 | no | tokens | target output tokens |
| `delivered_tokens` | u32 | no | tokens | delivered output tokens (completions + failure progress) |
| `cached_tokens` | list<u32> | no | tokens | prefix-cache hit per completed or failed attempt, in order (re-routed, timed-out, censored and rejected attempts add none) |
| `decode_cached_tokens` | u32 | yes | tokens | P/D: prompt tokens resident on the decoder at hand-off (not sent); under NIXL (PP prefill) capped at `known − 1`, block-aligned, as vLLM's local hit; null otherwise or if not completed |
| `ttft_s` | f32 | yes | s | first committed token − release; null before a first token and for rejected |
| `tpot_s` | f32 | yes | s | (last − first commit) / (committed − 1); completed requests with > 1 token only |
| `max_gap_s` | f32 | yes | s | largest gap between consecutive commits (across kills); null before a first token and for rejected |
| `e2e_s` | f32 | yes | s | completion − release; completed only |
| `stall_count` | u16 | yes | - | gaps > stall threshold g; null when the run has no finite g; saturates at 65535 |
| `num_preemptions` | u16 | yes | - | KV preemptions of the completing attempt (IL RequestTiming); null if not completed; saturates |
| `buffer_s` | f32 | yes | s | first engine submission − release (driver buffering, e.g. gate closed); null if never submitted |
| `lost_s` | f32 | yes | s | last submission − first submission (time lost to earlier attempts); null if never submitted |
| `first_sched_s` | f32 | yes | s | start of the first prefill pass of any attempt − release; write-once; null if never scheduled |
| `sched_s` | f32 | yes | s | start of the first prefill pass of the final attempt − release (write-once per attempt; KV-preemption recomputes do not move it); null if the final attempt was never scheduled |
| `prefill_done_s` | f32 | yes | s | IL RequestTiming.prefill_done_time − release, as IL reports it; completed only. After a retry IL may report an earlier attempt's time (aggregated) or the final attempt's (P/D): decompose TTFT with it only when attempts = 1 |
| `handoff_done_s` | f32 | yes | s | IL RequestTiming.handoff_done_time − release (= prefill_done_s when aggregated); completed only; same retry caveat |
| `instance` | u64 | yes | - | instance of `worker` |
| `worker` | u32 | yes | - | LEADER worker id of the replica holding the final attempt when it ended (queued or running; P/D: the decode replica once handed off, else the prefill replica, incl. 1-token completions); null if the final attempt never reached a replica (driver buffer, rejected) |
| `prefill_instance` | u64 | yes | - | P/D: instance of `prefill_worker`; null when aggregated |
| `prefill_worker` | u32 | yes | - | P/D: leader of the prefill replica of the final attempt that reached prefill (entry-pool passes only); null when aggregated or never scheduled |
| `recovery` | list<recovery> | no | - | recovery marks {t_s (abs s), kind, instance}, in time order; usually empty |
| `recovery_path` | dict | yes | - | how the request got past notices: in_place / migrated / recomputed_at_notice / recomputed_at_kill / evicted_prefill; null if no notice touched it |
| `migration_queue_s` | f32 | yes | s | Σ begin → freeze over its migrations; null without one |
| `migration_pause_s` | f32 | yes | s | Σ commit pause over its migrations; null without one |
| `migration_bytes` | u64 | yes | bytes | Σ bytes of delivered migrations; null without one |
| `slo_fail_{L}` | u8 | no | bitmask | 1 TTFT / 2 TPOT / 4 max gap / 8 not completed (alone); 0 = met |

**`sessions.parquet` (`sessions.v2`): one row per started session (closed loop).** Row order: (copy, unit) ascending; unit compared as UTF-8 bytes.

| Column | Type | Null | Unit | Meaning |
|---|---|---|---|---|
| `copy` | u32 | no | - | draw index |
| `unit` | string | no | - | file session id |
| `start_s` | f64 | no | s (abs) | session start |
| `turns_total` | u16 | no | - | turns in the session |
| `turns_released` | u16 | no | - | turns released |
| `turns_completed` | u16 | no | - | turns completed |
| `status` | dict | no | - | completed / abandoned / censored |
| `makespan_s` | f32 | yes | s | last outcome − start; null if censored |
| `rec_makespan_s` | f32 | yes | s | recorded makespan |
| `counted` | bool | no | - | counted unit |
| `slo_fail_{L}` | u8 | no | bitmask | 1 a turn failed / 2 turns unreleased / 4 a turn completed after t_end + T_sess_max; 0 = met |

**`flows.parquet` (`flows.v2`, full only): one row per flow.** Row order: (start_s, id) ascending.

| Column | Type | Null | Unit | Meaning |
|---|---|---|---|---|
| `id` | string | no | - | flow id (`wl:…`, `rec:…`, `ho:<request>:<k>`) |
| `class` | dict | no | - | wl / rec / handoff (rec: pp_spotserve re-shard KV legs only; engine-owned migrations are not driver flows) |
| `src` | dict | no | - | source endpoint (`external:weights`, `instance:<id>`) |
| `dst` | dict | no | - | destination endpoint |
| `instance` | u64 | yes | - | owning instance (hand-offs: source instance) |
| `worker` | u32 | yes | - | leader worker (hand-offs: destination; null for weight loads, whose worker exists only from the join) |
| `src_worker` | u32 | yes | - | hand-offs: source leader worker |
| `dst_instance` | u64 | yes | - | hand-offs: destination instance |
| `copy` | u32 | yes | - | hand-offs: request copy index |
| `req_id` | string | yes | - | hand-offs: request file id |
| `bytes` | u64 | no | bytes | flow size |
| `bytes_moved` | u64 | yes | bytes | bytes moved (= bytes when delivered; moved bytes of cancelled weight loads); null while in flight and for non-delivered hand-offs |
| `start_s` | f64 | no | s (abs) | start |
| `end_s` | f64 | yes | s (abs) | end; null while in flight at the run end |
| `cancelled` | bool | no | - | cut before delivery |
| `outcome` | dict | yes | - | hand-offs: delivered / cancelled / source_killed / destination_killed; null otherwise or in flight |
| `via_nics` | bool | yes | - | hand-offs: crossed node NICs |
| `deadline_t` | f64 | yes | s (abs) | deadline (patch 7); null without one |
| `deadline_met` | bool | yes | - | null until completed / without a deadline |
| `slack_at_completion` | f32 | yes | s | deadline − end |
| `slowdown` | f32 | yes | - | actual ÷ alone-on-path duration |

**`ts_fleet.parquet` (`ts_fleet.v1`): one row per interval.** Row order: t_lo ascending.

| Column | Type | Null | Unit | Meaning |
|---|---|---|---|---|
| `t_lo` | f64 | no | s (abs) | interval start (inclusive) |
| `t_hi` | f64 | no | s (abs) | interval end (exclusive; the last interval is closed and ends at sim_end) |
| `dt_s` | f32 | no | s | t_hi − t_lo |
| `in_window` | bool | no | - | t_warm ≤ t_lo and t_hi ≤ t_end |
| `arrivals` | u32 | no | requests | requests released in the interval (counted or not) |
| `completions` | u32 | no | requests | requests completed in the interval |
| `failed` | u32 | no | attempts | request attempts failed by kills, evictions or no worker |
| `timeouts` | u32 | no | requests | requests reaching timed_out |
| `drops` | u32 | no | requests | requests reaching dropped |
| `rejected` | u32 | no | requests | requests reaching rejected |
| `committed_tokens` | u64 | no | tokens | output tokens committed to clients (IL patch 11 commits) |
| `released_counted` | u32 | no | requests | counted requests released in the interval |
| `released_slo_{L}` | u32 | no | requests | of those, slo_fail_{L} == 0 (computed at the run end) |
| `buffered` | u32 | no | requests | gauge: requests in the driver buffer (status Pending or HeldFailed), first submissions and resubmissions alike |
| `pending_resubmit` | u32 | no | requests | gauge: the subset of `buffered` with attempts ≥ 1 |
| `nic_s_handoff` | f32 | no | NIC·s | Δ NIC-seconds, class handoff (IL flow_class_stats_at) |
| `nic_s_rec` | f32 | no | NIC·s | Δ NIC-seconds, class rec |
| `nic_s_wl` | f32 | no | NIC·s | Δ NIC-seconds, class wl |
| `nic_s_offload` | f32 | no | NIC·s | Δ NIC-seconds, class offload |
| `bytes_wl` | u64 | no | bytes | weight-load bytes of flows completing in the interval |
| `bytes_rec` | u64 | no | bytes | migration bytes delivered in the interval |
| `transfer_usd` | f64 | no | USD | transfer charges, computed at the run end exactly as bill.transfer (record.rs): weight loads by start time (delivered: bytes; cancelled: moved bytes; in flight at the end: none), migrations at delivery or abort |
| `notices` | u32 | no | - | instances noticed |
| `kills` | u32 | no | - | instances killed by the provider |
| `launches` | u32 | no | - | instances launched |
| `mig_begun` | u32 | no | - | migrations begun |
| `mig_delivered` | u32 | no | - | migrations delivered |
| `mig_aborted` | u32 | no | - | migrations aborted |

**`ts_role.parquet` (`ts_role.v1`): one row per (interval, role).** Row order: (t_lo, role) ascending, role in the order aggregated, prefill, decode.

| Column | Type | Null | Unit | Meaning |
|---|---|---|---|---|
| `t_lo` | f64 | no | s (abs) | interval start (inclusive) |
| `t_hi` | f64 | no | s (abs) | interval end (exclusive; the last interval is closed and ends at sim_end) |
| `role` | dict | no | - | aggregated / prefill / decode |
| `inst_pending` | u16 | no | instances | gauge: lifecycle Pending |
| `inst_booting` | u16 | no | instances | gauge: Booting, LoadingWeights or Initializing |
| `inst_standby` | u16 | no | instances | gauge: Standby |
| `inst_serving` | u16 | no | instances | gauge: Serving |
| `inst_workers_killed` | u16 | no | instances | gauge: WorkersKilled |
| `inst_noticed` | u16 | no | instances | gauge: not ended and noticed (orthogonal to the states above) |
| `replicas_serving` | u16 | no | replicas | gauge: replicas in state serving, noticed or draining |
| `replicas_starting` | u16 | no | replicas | gauge: replicas being built: `reconfiguring` replicas (placed, loading or initializing, not yet joined), staged replacements of serving replicas, and the replicas unassigned, un-noticed booting standbys will host |
| `replicas_standby` | u16 | no | replicas | gauge: replicas the role's unassigned, un-noticed warm standbys could host in its planned layout (`k` per standby instance for a packed width-1 role; complete width-W sets of one zone and market for a wider one); a standby a plan reserved counts with that replica in `replicas_starting`, never here |
| `running` | u32 | no | requests | gauge: Σ running over the role's serving replicas (migration shells excluded) |
| `waiting` | u32 | no | requests | gauge: Σ waiting over serving replicas |
| `inbound` | u32 | no | requests | gauge: Σ migration inbound shells |
| `kv_util_mean` | f32 | yes | fraction | gauge: mean KV utilization over serving replicas; null if none |
| `kv_util_max` | f32 | yes | fraction | gauge: max KV utilization over serving replicas; null if none |
| `prefill_tokens` | u64 | no | tokens | as ts_replica.prefill_tokens, summed over the role's replicas, accumulated on ts_role's own grid |
| `output_tokens` | u64 | no | tokens | as ts_replica.output_tokens, summed over the role's replicas, on ts_role's own grid |
| `busy_s` | f64 | no | replica·s | as ts_replica.busy_s, summed over the role's replicas, on ts_role's own grid |
| `cost_serving_usd` | f64 | no | USD | bill category serving (attribution final_bill_split.v1, §6.7.3) |
| `cost_idle_usd` | f64 | no | USD | bill category idle |
| `cost_standby_usd` | f64 | no | USD | bill category standby |
| `cost_startup_usd` | f64 | no | USD | bill category startup |
| `cost_noticed_usd` | f64 | no | USD | bill category noticed |
| `cost_refunded_usd` | f64 | no | USD | refunds (positive number), in the settlement interval (§6.7.3) |
| `cost_total_usd` | f64 | no | USD | serving+idle+standby+startup+noticed − refunded (transfer excluded) |

**`ts_replica.parquet` (`ts_replica.v2`): one row per (interval, replica member).** Row order: (t_lo, worker, member_slot) ascending.

| Column | Type | Null | Unit | Meaning |
|---|---|---|---|---|
| `t_lo` | f64 | no | s (abs) | interval start (inclusive) |
| `t_hi` | f64 | no | s (abs) | interval end (exclusive; the last interval is closed and ends at sim_end) |
| `worker` | u32 | no | - | IL worker id of the replica's execution (its leader) |
| `replica_id` | u64 | no | - | logical replica (joins replica_events) |
| `member_slot` | u16 | no | - | member slot 0..W-1 of this row's instance in the replica (stage order); 0 for a width-1 replica |
| `instance` | u64 | no | - | the member instance of this row |
| `role` | dict | no | - | aggregated / prefill / decode |
| `state` | dict | no | - | gauge of this member, first match of: ended (removed in the interval; at sim_end: the closed last interval) / noticed (this instance noticed) / draining / serving (joined) / standby (instance lifecycle Standby, incl. promotion latency) / starting |
| `running` | u32 | yes | requests | gauge of the replica's execution, as every gauge and counter below repeated on each member row (take member_slot = 0 rows for replica or fleet totals): Σ over DP ranks; null if ended |
| `waiting` | u32 | yes | requests | gauge; null if ended |
| `inbound` | u32 | yes | requests | gauge: migration inbound shells; null if ended |
| `kv_util` | f32 | yes | fraction | gauge: used / total KV blocks over ranks; null if ended |
| `iters` | u32 | no | passes | passes starting in the interval |
| `busy_s` | f32 | no | s | time with a pass in flight, [start_time, min(end_time, removal, sim_end)) inside the interval, overlapping passes counted once (pro rata; ≤ t_hi − t_lo) |
| `batch_mean` | f32 | yes | requests | mean batch size of passes starting in the interval; null if iters = 0 |
| `batch_max` | u32 | yes | requests | max batch size; null if iters = 0 |
| `prefill_tokens` | u32 | no | tokens | Σ num_tokens of prefill entries of passes starting in the interval |
| `output_tokens` | u32 | no | tokens | Σ num_output of all entries (first tokens incl.) of passes starting in the interval; scheduled work incl. passes later rolled back |
| `verify_tokens` | u32 | no | tokens | Σ num_tokens of decode entries of passes starting in the interval (with output_tokens: realized speculative acceptance) |
| `preemptions` | u32 | no | - | Δ KV preemptions (final count of a removed worker from WorkerEvent::Removed) |
| `admissions` | u32 | no | requests | requests whose first prefill pass of an attempt started here, including local admissions during a Prefill outage |

**`actions.parquet` (`actions.v1`): one row per action.** Row order: emission order (t_s non-decreasing).

| Column | Type | Null | Unit | Meaning |
|---|---|---|---|---|
| `t_s` | f64 | no | s (abs) | time |
| `kind` | dict | no | - | mig_begin / mig_frozen / mig_delivered / mig_aborted / mig_refused / evict_request / reroute / resubmit / decode_fallback / policy_action |
| `instance` | u64 | yes | - | subject / source instance |
| `dst_instance` | u64 | yes | - | migration destination instance |
| `worker` | u32 | yes | - | subject / destination leader worker |
| `copy` | u32 | yes | - | request copy index |
| `req_id` | string | yes | - | request file id |
| `mig_id` | u64 | yes | - | migration id |
| `event_id` | u64 | yes | - | causing pool event (cause_of(subject)); joins instance_events |
| `bytes` | u64 | yes | bytes | migration bytes (frozen/delivered/aborted moved) |
| `n` | u32 | yes | count | policy_action resubmit/drop: number of requests; decode_fallback: attempt number |
| `reason` | dict | yes | - | abort/refusal reason: no_capacity / precondition / source_killed / dest_killed / finished / preempted / cancelled / policy; reroute: notice |
| `policy` | dict | yes | - | policy name (policy_action rows) |
| `action` | dict | yes | - | policy_action: drain / kill_workers / terminate / launch / promote / resubmit / drop / timer / migrate / cancel_migration / evict / reconfigure / drain_replica / launch_standby / retire_replica / reconfigure_pp / assign_pp_standby |

**`replica_events.parquet` (`replica_events.v1`, every level, §6.7.8): one row per replica lifecycle transition.** Row order: (t_s, seq) ascending.

| Column | Type | Null | Unit | Meaning |
|---|---|---|---|---|
| `t_s` | f64 | no | s | simulated timestamp |
| `seq` | u64 | no | - | replica event sequence in this run |
| `role` | dict | no | - | configured role |
| `replica_id` | u64 | no | - | logical replica ID |
| `generation` | u64 | no | - | execution generation, retiring key on invalidation and drain |
| `layout_id` | u64 | no | - | role layout |
| `transition` | dict | no | - | planned, attached, joined, drained, invalidated or retired |
| `state` | dict | no | - | resulting state |
| `p` | u32 | no | members | number of slots in the layout (pipeline width W; 1 for a single-instance replica) |
| `worker` | u32 | yes | - | historical IL leader, where attached |
| `member_ids` | list<u64> | no | - | known members in stage order |
| `causal_instance_ids` | list<u64> | no | - | physical loss victims, sorted |
| `causal_event_ids` | list<u64?> | no | - | event ID paired with each victim, null for user termination |
| `failure_json` | string | yes | - | serialized ReplicaLost for invalidated executions (outputs.v2: PpFailure) |

**`passes.parquet` (`passes.v2`, `--passes` only, §6.7.9): one row per retired engine pass.** Row order: pass ascending (0, 1, 2, ...).

| Column | Type | Null | Unit | Meaning |
|---|---|---|---|---|
| `pass` | u64 | no | - | pass number: 0, 1, 2, ... in report order (retirement order) |
| `pool` | u8 | no | - | IL pool of the pass |
| `worker` | u32 | no | - | IL global worker id (leader) that ran the pass |
| `replica_id` | u64 | no | - | logical replica of that worker (joins replica_events) |
| `start_s` | f64 | no | s (abs) | pass start: its submission (under `async_scheduling`, while the previous pass computes: before its `pass_stages` compute start) |
| `end_s` | f64 | no | s (abs) | pass end: its retirement (passes lost in flight with their worker are absent) |
| `entries` | u16 | no | requests | pass_entries rows of the pass (saturates) |
| `rows` | u32 | no | tokens | positions computed: sum of the entries' num_tokens (saturates) |
| `seq` | u64 | no | - | batch submission sequence on the worker |
| `step` | u64 | yes | - | async runner (`async_v2` or `async_scheduling`): the scheduler step that formed the pass (zero-row steps form no pass: gaps); null under the sync runner |

**`pass_entries.parquet` (`pass_entries.v1`, `--passes` only): one row per entry of a pass.** Row order: pass non-decreasing, entries in batch order.

| Column | Type | Null | Unit | Meaning |
|---|---|---|---|---|
| `pass` | u64 | no | - | the pass (joins passes.parquet) |
| `copy` | u32 | no | - | RequestId copy of the entry (joins requests.parquet) |
| `req_id` | dict | no | - | file request id of the entry (joins requests.parquet) |
| `prefill` | bool | no | - | the request was in prefill before the pass |
| `context_tokens` | u32 | no | tokens | positions resident before the pass (prefix KV of a prefill chunk; context of a decode) |
| `num_tokens` | u32 | no | tokens | positions computed: the prefill chunk or the decode verify width |
| `num_output` | u16 | no | tokens | output tokens the pass produced for the entry (saturates) |
| `outcome` | dict | no | - | live (its attempt live at retirement) / stale (the request was preempted while the entry was in flight; num_output is the sampled token still delivered, 0 or 1) / cancelled (cancelled while in flight; num_output 0) / wasted (async V2: the request finished before this decode, formed past its EOS, retired; num_output 0) / killed (its replica was killed while the pass computed: the pass row is cut at the kill, `end` = kill time; num_output 0). Non-live entries were computed and priced at submission |

**`pass_stages.parquet` (`pass_stages.v1`, `--passes` only): one row per stage of a retired pass (a pass cut by a kill: its started stages only).** Row order: (pass, stage) ascending.

| Column | Type | Null | Unit | Meaning |
|---|---|---|---|---|
| `pass` | u64 | no | - | the retired pass (joins passes.parquet) |
| `stage` | u16 | no | - | pipeline stage 0..P-1 (a width-1 pass has the one stage 0) |
| `stages` | u16 | no | - | P of the execution that ran the pass (a re-formed replica, e.g. pp_shrink_restart, has its own) |
| `tau_s` | f64 | no | s | planned compute time of the stage (per-stage split, else T/P; the pass time at P = 1) |
| `compute_start_s` | f64 | no | s (abs) | stage compute start |
| `compute_end_s` | f64 | no | s (abs) | stage compute end |
| `hop_start_s` | f64 | yes | s (abs) | start of the hop out of this stage; null on the last stage |
| `hop_end_s` | f64 | yes | s (abs) | end of that hop; null on the last stage |
| `wire_bytes` | u64 | yes | bytes | bytes of that hop across the TP slices; null on the last stage |
<!-- END generated -->

**`sessions.parquet` and `fixed_concurrency`.** The `fixed_concurrency` client slot (§5) is not a `sessions.v2` column. The simulator keeps it in memory as `SessionRecord.slot`. Proposed `sessions.v3`: a nullable u32 `slot` column, null outside `fixed_concurrency`. Not implemented: it would change the outputs v1 contract.

#### 6.7.3 Time-series intervals and cost attribution

**Boundaries:**
- The boundaries are {k·Δ for k = 0, 1, …, with k·Δ ≤ sim_end} ∪ {t_warm, t_end, sim_end}, sorted, computed as `k as f64 * Δ` (no accumulation).
- A drained run (arch §6.2) has no k·Δ boundary after its last event: the interval holding that event runs on to the next of t_warm, t_end and sim_end, and the frozen rest is cut only at those. Rows are then not all Δ long; weight by `t_hi − t_lo`.
- Each row covers the half-open interval [`t_lo`, `t_hi`). The last interval ends at `sim_end` and is closed.
- The first interval starts at 0. Intervals are contiguous.
- `ts_role` and `ts_replica` use their own Δ, with the same cut points.

**Value kinds:**
- **Gauges** are the state after every event with time < `t_hi`.
- **Counters** sum events with time in the interval.
- **Token counters** (`prefill_tokens`, `output_tokens`, `verify_tokens`) and `iters`, `batch_mean`, `batch_max`, `admissions` count IL passes *starting* in the interval (integers, no pro-rata split). They include passes later rolled back by a kill (scheduled work).
- **`busy_s`** is the pass time [`start_time`, min(`end_time`, removal, `sim_end`)) inside the interval, split pro rata. A pass cut by a kill or by the end of the run counts only up to that point, so Σ `busy_s` = Σ truncated pass time. It is replica busy time, not batch·seconds: a replica's passes may overlap (a P-stage pipeline keeps up to P batches in flight, each pass spanning its submission to its retirement; async V2 overlaps formation with execution), and overlapping time counts once, from the end of the busy time already counted. So `busy_s` ≤ `t_hi` − `t_lo`, and "pass time" in the totals below is this union. `batch_size` occupancy weights each pass by its non-overlapping part.
- `ts_role` work columns use the same per-pass rules as `ts_replica`, summed over the role's replicas, but are accumulated **on `ts_role`'s own Δ** (1 s at `full`, where `ts_replica` uses 10 s; at `minimal` no replica rows are written). They are not row sums of `ts_replica`; only totals over a common span (e.g. the window, whose edges are boundaries of both grids) agree, exactly for the start-attributed counters and up to float rounding for `busy_s`.

**The observer** samples lazily in `Driver::run`, after `should_stop`, and never enqueues events (design §8).

**Row existence:**
- `ts_fleet` and `ts_role` tile [0, sim_end] exactly (`ts_role`: one row per interval and active role). With sim_end = 0 both are empty.
- A replica (leader) has a `ts_replica` row for every interval in which it existed: added before `t_hi` and not removed before `t_lo`. Intervals in which no replica existed (a total outage, e.g. a replacement still pending) have **no rows**; `ts_replica` is a subset of the grid, not a tiling.
- A replica removed in [`t_lo`, `t_hi`) gets `state = "ended"`, null gauges, and its counters up to removal. A replica alive at `sim_end` is `ended` only if removed there; the closed last interval holds removals at `sim_end`.
- Its final preemption count comes from `WorkerEvent::Removed.preemptions` (IL patch 17).
- A replica whose instance is killed before it is ready is `starting` until its removal interval.

**Cost attribution `final_bill_split.v1`** (after the fact, not causal):

*Why not causal.* `aws_linux_v1` (`spotlab-core/src/provider/billing.rs`) is not additive over sub-windows:
- the minimum/granularity **top-up** is charged only when `t_end` lies in the costed window, priced at `running_at` (simulation time zero for warm-start instances);
- the **refund** of an eligible termination at age < horizon covers *every* in-window charge, and applies also when the kill comes after `w1` (`t_end < w1 + horizon`).

So an exact split of `bill.total` must know the instance's end, which can be after the interval (even after the window). Causal and exact is impossible; this contract picks exact, labelled as after the fact.

*Definition*, per instance i with costed window W = [t_warm, t_end) and final bill `bill(i, W)`:
- **Usage:** each interval [`t_lo`, `t_hi`) carries the gross per-category charges `gross(i, [t_lo, t_hi) ∩ W)` (rule 1 of billing.rs: price × time, split at transitions, the notice and billed price changes; no top-up, no refund). Out-of-window intervals carry `gross(i, [t_lo, t_hi))`, for information only.
- **Settlement:** the instance's top-up (added to `startup`) and `refunded` from `bill(i, W)` go to the in-window interval holding the instance's end (`t_lo ≤ t_end < t_hi`), or, when the end is at or after `t_end` of the window (refund of a later kill), to the last in-window interval. Instances never billed or ending before the window have no settlement.
- `cost_total_usd` = serving + idle + standby + startup + noticed − refunded, per row. A single interval's total can be negative (refund).
- **Reconciliation:** Σ over in-window intervals of `ts_role.cost_*_usd` = Σ_i `bill(i, W)` per category, exactly (relative 1e-9). With `transfer_usd`: Σ in-window `cost_total_usd` + Σ in-window `transfer_usd` = `bill.total`.
- **Cost to compute:** one `BillingRules::bill(i, W)` per instance at the end (already done for `summary.bill`), plus the gross usage pieces. `BillingRules` (`spotlab-core/src/traits.rs`) has no `gross()` today. WP R chooses one of: (a) add `fn gross(&self, inst, window, price) -> Bill` to `BillingRules` (rule 1 only: no top-up, no refund; `AwsLinuxV1` factors its existing loop out), or (b) call `bill(i', [t_lo, t_hi) ∩ W)` on a copy `i'` with `timeline.end = None` (no top-up, no refund; valid because `end_at` already pushes `(t_end, Ended)` into the transitions, so the copy is unbilled after `t_end`). Then **settlement = `bill(i, W)` − Σ in-window gross**, per category (top-up into `startup`, `refunded`), placed in the settlement interval. Option (a) is preferred (no clones). No look-ahead is needed at sample time: the writer buffers the per-interval gross rows (they are small) and adds the settlement when the run ends.
- `transfer_usd` is likewise computed at the end, exactly as `bill.transfer` (`record.rs`): weight loads by flow start time (delivered: `bytes`; cancelled: moved bytes; in flight at the end: none), migrations at delivery or abort.
- A causal (but not reconciling) signal is the usage alone: serving + idle + standby + startup + noticed of intervals other than the settlement interval never depends on the future.

#### 6.7.4 `summary.json` additions (every level; `summary.v1` stays the schema id)

Keys (`SUMMARY_V1_KEYS`):
- `slo_fail`, `hist_by` and `occupancy` are required;
- `session_slo_fail` is required for closed-loop runs and absent otherwise;
- `router` is optional, its contents unfrozen, and consumers must not rely on it (the IL `RouterSummary` JSON has not been reviewed; freezing it is deferred).

```json
"slo_fail": { "<L>": { "met": 0, "ttft": 0, "tpot": 0, "gap": 0, "ttft+tpot": 0, "ttft+gap": 0,
                       "tpot+gap": 0, "all3": 0, "not_completed": 0 } },
"hist_by": {
  "input_tokens":  { "edges": [0, 1024, 4096, 16384, 65536, 131072, 262144, null],
                     "groups": { "0-1024": G, "1024-4096": G, …, "262144-inf": G } },
  "recovery_path": { "groups": { "none": G, "in_place": G, "migrated": G, "recomputed_at_notice": G,
                                 "recomputed_at_kill": G, "evicted_prefill": G } } },
"session_slo_fail": { "<L>": { "met": 0, "turn_failed": 0, "unreleased": 0, "late": 0,
                               "turn_failed+unreleased": 0, "turn_failed+late": 0, "unreleased+late": 0,
                               "all3": 0 } },
"occupancy": { "<role>": {
  "batch_size": { "edges": [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, null], "busy_s": [12 floats] },
  "running":    { "edges": <same>, "replica_s": [12 floats] },
  "waiting":    { "edges": <same>, "replica_s": [12 floats] },
  "kv_util":    { "edges": [0.0, 0.1, …, 1.0], "replica_s": [10 floats] } } }
```

**`slo_fail`:**
- It counts **counted requests** (turns, also in closed loop) by the category of their `slo_fail_{L}` bitmask: 0 = `met`; bit 8 = `not_completed`; otherwise the set of failed terms, with `all3` for all three.
- It counts **released** counted requests, i.e. the counted rows of `requests.parquet`. Every SLO's categories sum to that number (also when `slo_names` is empty: then `slo_fail` is `{}`). In open loop it equals `turns_counted`; in closed loop it equals Σ `turns_released` of counted sessions and is ≤ `turns_counted`, which (§6.2, record.rs) also counts turns never released. Unreleased turns appear only in `session_slo_fail` (bit `unreleased`).
- In open loop, `met` = `slo.<L>.n_slo`.

**`session_slo_fail`** (closed loop): counted sessions by the category of `sessions.slo_fail_{L}` (bits 1 = `turn_failed`, 2 = `unreleased`, 4 = `late`; `all3` for all three). Categories sum to `n_counted`, and `met` = `slo.<L>.n_slo`.

**G = `{ n_counted, n_completed, slo_fail: {…as above…}, ttft: SH, tpot: SH, max_gap: SH, e2e: SH }`:**
- It covers the counted requests whose input tokens fall in [lo, hi), or whose `recovery_path` matches (`none` = null).
- The `n_counted` of each grouping sum to the released counted requests (as `slo_fail`). Every group is present, even when empty.

**SH = `{ "i": [...], "c": [...], "under": n, "over": n }`** is a sparse §6.3 log histogram:
- `i` holds strictly ascending bucket indices in [0, 213); `c` holds positive counts.
- It covers counted *completed* requests, with the same rules as `hist`.
- Its totals (Σc + under + over) for `ttft` and `e2e` equal `n_completed`.

**`occupancy`** (keyed by active role, so P/D prefill and decode are not mixed):
- **Scope:** time inside [t_warm, t_end) (clipped) of the role's replicas in state serving, noticed or draining.
- **Weighting:** `running`, `waiting` and `kv_util` are integrated as piecewise-constant gauges that change at engine steps and external steps (`replica_s` per bucket, and the three totals are equal); `running` excludes inbound migration shells. `batch_size` is weighted by pass time (`busy_s`, pro rata, truncated as in §6.7.3).
- **Buckets:** [edges[i], edges[i+1]). A `null` edge is +∞. The last `kv_util` bucket is closed at 1.0.

#### 6.7.5 Events

**`instance_events.jsonl` filter `used_pools.v2`** (`filter_instance_events`):
- **Rule:** a `pool_event` row is written only if its `details.pool` is the `pool` of some row of `instances.jsonl` or the `details.pool` of some `launch_unavailable` row (a refused launch into a fallback pool creates no instance, and its `event_id` is the victim's cause), or its `event_id` is some instance's `cause_event_id` / `promote_cause_event_id`. All other rows are kept, in order.
- **Counting:** `summary.per_pool.pool_events` still counts every event.
- **Applying it to older files:** it is a pure function of (unfiltered rows, `instances.jsonl`), so comparisons with older runs apply it to the older file first.
- **Identity:** the file is not hashed, so no id changes.

**`actions.parquet`** rows, per kind (columns not listed are null; `t_s`, `kind` always set):

| `kind` | Pushed at | Set columns |
|---|---|---|
| `mig_begin` | `apply_migrate` (migration accepted) | `instance` (source), `dst_instance`, `worker` (destination leader), `copy`, `req_id`, `mig_id`, `event_id` |
| `mig_frozen`, `mig_delivered` | `absorb_migration` | as `mig_begin`, plus `bytes` |
| `mig_aborted` | `absorb_migration` | as `mig_frozen`, plus `reason` |
| `mig_refused` | `apply_migrate` | `instance`, `dst_instance`, `copy`, `req_id`, `event_id`, `reason` |
| `evict_request` | `Driver::apply` (the `Evict` action) | `instance`, `worker`, `copy`, `req_id`, `event_id` |
| `reroute` | the notice re-route | `instance`, `worker` (the noticed replica), `copy`, `req_id`, `event_id`, `reason = "notice"` |
| `resubmit` | `flush_pending` (each engine resubmission) | `copy`, `req_id` only: the router has not chosen a replica yet, and `LReq` carries no event |
| `decode_fallback` | the PP start fence queues a direct Decode admission | `instance`, `worker`, `copy`, `req_id`, `n` = attempt number |
| `policy_action` | `dispatch`, after each policy callback, one row per `ctx::Action` applied (no-ops on dead instances included) | `policy`, `action`, `instance` (subject, if any), `event_id` = `cause_of(subject)`; `n` = request count of `resubmit` / `drop` |

#### 6.7.6 Invariants

**Checked by `validate_run_dir()`:**
- the schemas, enumerations, row orders and `outputs.json` rows and bytes;
- `final_s` is null iff `completed`;
- `slo_fail` = 8 iff not completed;
- the interval grid of §6.7.3 (`ts_fleet`, `ts_role` tile it; `ts_replica` rows lie on it, gaps allowed; empty series when sim_end = 0);
- `ts_role` has one row per interval and active role (`outputs.json.roles`);
- `in_window`;
- Σ in-window `ts_role.cost_total_usd` + Σ in-window `ts_fleet.transfer_usd` = `bill.total` (relative 1e-9);
- `cost_total_usd` = categories − refunded;
- Σ `ts_fleet.completions` = completed requests;
- Σ `arrivals` = requests;
- Σ `released_slo_{L}` = counted requests with `slo_fail_{L}` = 0;
- `summary.slo_fail` = the counts from `requests.parquet`;
- `summary.session_slo_fail` = the counts from `sessions.parquet`, and its `met` = `slo.<L>.n_slo`;
- released counted requests: Σ `hist_by` `n_counted` = `slo_fail` totals = counted `requests.parquet` rows; = `turns_counted` (open loop) or = Σ counted `sessions.turns_released` ≤ `turns_counted` (closed loop);
- `requests.worker` ⊆ `ts_replica.worker`;
- `ts_replica.busy_s` ≤ the interval length (busy time truncated at removal and `sim_end`, overlapping passes counted once, at every P);
- the summary-addition rules of §6.7.4;
- `instance_events` is filtered.

**Additionally tested in Rust (WP R):**
- Σ `ts_role.output_tokens` ≥ Σ `committed_tokens`;
- Σ `ts_replica.iters` = passes seen;
- Σ `ts_replica.busy_s` = Σ pass time (per replica, the union of its pass intervals);
- the `requests.parquet` columns equal the legacy JSON after the f32 cast;
- Σ `ts_fleet.nic_s_<c>` ≈ `summary.flows_by_class.<c>.nic_seconds`;
- the `final_bill_split.v1` settlement equals `bill(i, W)` minus its gross usage pieces, per instance.

**Downstream note (WP A):** `analysis/ff_rebill.py` `price_sums` aggregates over all roles; rescaling `ts_role` costs of P/D `ff_rebill` siblings needs per-role price sums.

#### 6.7.7 Fixture

`analysis/tests/fixtures/outputs_v1/runs/` is a runs dir (`index.jsonl`, with `outputs_level` per entry) produced by `make_fixture.py`. It is a deterministic toy model, not simulator output:

| Run | Level | Scenario |
|---|---|---|
| `a0000000000000a1` | standard | open loop, aggregated; notice at 50 s and kill at 60 s, with `in_place` and `recomputed_at_kill` requests, a time-out and a censored request; a replacement joins at 80 s; window [25, 95) off the grid |
| `b0000000000000b2` | full | closed loop, P/D, sessions (one abandoned), hand-off and weight-load flows |
| `c0000000000000c3` | legacy | run A as an older binary wrote it: no `outputs.json`, no summary additions, unfiltered `instance_events`, `requests.jsonl.zst` |

`make_fixture.write_run(dir, name, level, window=…, drop_requests=…)` produces other levels and the edge cases the tests use: `minimal` for merge tests, a zero-length window, no requests, and scenario `O` (`d0000000000000d4`, not committed): a total outage with an instance killed before it is ready, a `ts_replica` gap, a buffered request and a `launch_unavailable` fallback pool. The toy billing is AWS-like (60 s minimum, first-hour refund), so run A's kill interval [60, 70) carries the refund settlement. Regenerate with `.venvs/tools/bin/python -m analysis.tests.fixtures.outputs_v1.make_fixture`. Validate any run dir with `python -m tools.common.outputs_schema RUN_DIR…`.

#### 6.7.8 Replica history and summary (`outputs.v3`)

Every run writes `outputs.v3`, whatever its pipeline width (convergence.md §2(g)). A
single-instance replica is a replica of width 1. Every level includes
`replica_events.parquet` (`replica_events.v1`) for every role, in addition to the
tables listed in §6.7.1.

Each row describes one logical replica transition. A planned row can list
fewer member IDs than the target width if some slots are vacant. Attached and
joined rows list every member in stage order. An invalidated or drained row
names the retiring generation and shows the resulting `orphaned` state, or
`retired` for a replica its policy retired (`Ctx::retire_replica`: a replica
superseded by a make-before-break swap is never repaired). A `retired` row (no
members) retires a replica that had already stopped. `retired` is terminal.
An invalidated row carries the structured `ReplicaLost` in `failure_json`:
the old execution, the expected successor at invalidation, the lost attempts
in replay order (`failures`: kill-time attempts, then arrivals during a
detection window), the cause, `lead_zero`, and the occurrence and detection
times. The physical victim and event columns are parallel lists. Their event
entry is null for a user termination. A startup retirement can have no worker,
and a policy retirement has empty physical-victim lists. Request-local failures
without a worker have no replica transition.

`ts_replica.parquet` (`ts_replica.v2`) has one row per interval and member of a
replica: `replica_id`, `member_slot` and that member's `instance`. `state` is the
member's own (noticed, draining, serving, ...). The gauges and counters are the
replica's execution and repeat on each member row, so per-replica and fleet totals
take the `member_slot = 0` rows. Request `worker` fields join the attached or joined
row on the run and worker IDs. A request placed on `[A,B]` keeps A (stage 0) as its
entry and hand-off source instance and B (the last stage) as its completion instance.
Individual launch, kill, refund and transfer records retain their physical attribution.

`summary.replicas` has one entry per configured role: `planned_width`,
`orphaned_replica_s`, `reconfiguring_replica_s`, `serving_replica_s_by_p` (by the
width actually served) and `degraded_replica_s` (orphaned + reconfiguring + serving
below the planned width), in replica-seconds clipped to the costed window and equal
to the integral of `replica_events` (a retired replica counts nothing after it retires); and the role's `detect_s`, `init_s` and `reload`.
Serving includes ordinary drain until removal. A `pp_spotserve` role adds `spotserve`.

`summary.detection` is present exactly when some role has `detect_s` > 0 (arch.md §8.9):
`{deferred_kills, routed_to_dead, failed_at_detect, by_role}`, counted over the whole
run, with `by_role.<role> = {detect_s, deferred_kills, routed_to_dead, failed_at_detect}`
for every role and the top-level counters their sums.

**Older directories.** Sweeps written before the convergence are `outputs.v1`
(single-instance runs: no replica history, `ts_replica.v1` with one row per replica) or
`outputs.v2` (a configured PP role: v1 plus `pp_replica_events.parquet`, `summary.pp`
with `restart_s` and `local_reload_bytes_per_s`, and a flat `summary.detection` with
`detect_s`). Their per-pass tables are `passes.v1` (`pp_seq`, `pp_step`, null outside
PP) and `pp_stages.parquet`. `tools.common.outputs_schema` validates each directory
against the schema it declares, and the `analysis.outputs` loaders present all of them
in the v3 shape (`load_pp_replica_events` is an alias of `load_replica_events`;
`outputs_schema.role_replica_summaries` and `failure_record` read either form). Merge
and backfill compare the replica history across output levels.

The `vllm_restart` controller (an alias of `drain`) accepts `[policy].pp_restart_s`
(60 s by default) on a PP role; `pp_detect_s` is an alias of `detect_s`. It runs one coordinated init after all
members finish loading. `pp_reload = "local_survivors"` uses a confirmed
same-stage checkpoint at `pp_local_reload_gbps`, subject to the deserialize
cap, with remote fallback. Setting the local rate models warm members with
checkpoint residency. Download-then-deserialize retains a checkpoint on new
members after loading. `"remote_all"` always uses the remote loader.
`replace_at = "notice"` can boot a replacement during drain. Its load waits
for repair authorization. PP standbys are nonresident and use typed slot
assignment. Production CLI widths greater than one await stage timing and
memory sizing. Driver fixtures inject a resolved layout, timing and KV capacity.

`[policy] pp_prefill_notice_guard_s` is an optional finite, positive number of seconds
for `vllm_restart` with `replace_at = "notice"` and P/D Prefill PP width greater than one.
The replica takes new work until the earliest observed member deadline minus the guard,
then drains and reroutes unstarted work. If the notice leaves less time than the guard, the
drain starts immediately. Replacement preboot still starts at notice. KV hand-offs carry
the actual member deadline. The value enters the candidate identity when present.

`[policy] pp_prefill_notice_guard_only_if_all_at_risk = true` requires a positive
`pp_prefill_notice_guard_s`. After registering all notices at the same time, the
controller starts the drain immediately if another serving, non-draining Prefill replica has every
member attached and no known notice. A serving PP1 replica can provide that capacity.
If no such replica is visible, the existing guard applies. This option defaults to false
and enters the candidate identity when enabled.

`[policy] pp_decode_fallback = true` lets a PP1 Decode replica serve complete
requests while no PP Prefill replica accepts arrivals. It requires
`vllm_restart` and NIXL. Only idle Decode replicas are borrowed. Each burst
has up to eight requests and must fit at the model context limit for every
request. When multiple Decode replicas are routable, one remains unborrowed.
Handoffs prefer unborrowed Decode replicas while one can take arrivals. New
requests return to the original path when Prefill accepts work.
The option defaults to false. The setting enters candidate identity when
enabled, and `decode_fallback` action rows record the request, worker and attempt.

`pp_shrink_restart` (pp.md §6.5, option (c), stock-vLLM restart smaller on survivors; not
SpotServe) accepts the same keys plus `pp_shrink_grace_s` (≥ 0, default 0) and `pp_restore`
(`"drain"` default | `"restart"`); both are rejected under other policies and enter run identity
(`candidate.pp_shrink`). On a member loss it launches each replacement as an owned nonresident
standby. If a prevalidated P′ = survivors layout exists and no replacement booted within the
grace, it re-forms the replica on the survivors at P′ (reload + coordinated init; KV lost,
replay). When the standbys have booted, it restores P by the same path (drain or immediate
restart, then reload + init). Without a feasible P′ it behaves exactly as `vllm_restart`.
`replica_events.p` and `layout_id` are the actual layout of each execution, and
`summary.replicas.<role>.serving_replica_s_by_p` gains the P′ entries (time degraded). Stage checkpoints are
per (layout, slot), so `local_survivors` never reuses a survivor's checkpoint for a re-split stage.

`pp_spotserve` (pp.md §6.5, option (b), a labeled SpotServe-style research policy, not stock
vLLM) accepts the `vllm_restart` keys plus `spotserve_init_s` (≥ 0; default `pp_restart_s`, i.e.
60 s), rejected under other policies and part of run identity (`candidate.pp_spotserve`). It needs
a PP role of width ≥ 2 (a run without one is rejected), no replicated KV heads, and re-parallelizes a role as one transaction: uniform (D, P) among the planned and
`[[roles.<role>.pp.shrink]]` layouts, Kuhn–Munkres device mapping (whole replicas per zone and
market), peer weight copies (`wl`) and KV layer slices (`rec`) over the network, checkpoint reads
for the rest, one `spotserve_init_s`, and one publication (serialized cutover; unmigrated requests
replay). Replacements are owned standbys as in `pp_shrink_restart`; once they boot the role
re-plans and restores its planned shape. Its runs add `summary.replicas.<role>.spotserve`:

| key | meaning |
|---|---|
| `reconfigurations`, `aborted` | published and aborted transactions |
| `reconfiguring_role_s` | role-seconds from a transaction's apply to its publication or abort |
| `planned_replicas` | the warm fleet's replica count (the degraded baseline) |
| `degraded_s` | role time (costed window) with fewer replicas serving at the planned width than `planned_replicas` |
| `idle_billed_instance_s` | running instance-seconds of the role minus the unique live instances attached to a non-orphaned replica, integrated over time (standbys, devices left unused by a re-shard) |
| `kv_migrated_requests`, `kv_exported_bytes` | decoding contexts exported at cutover; their full KV bytes |
| `kv_wire_planned_bytes`, `kv_retained_planned_bytes` | of those bytes, layer slices planned as `rec` flows and slices kept on the same device |
| `kv_wire_completed_bytes` | bytes of completed, uncancelled `rec:ss:` flows |
| `kv_landed_bytes` | exported KV bytes that landed on their targets at publication |
| `replayed_contexts`, `staging_dropped_replicas` | exported contexts that replayed (did not fit, or an abort); target replicas whose contexts the staging check (HBM or layout KV capacity) dropped |
| `weight_retained_bytes` | target stage weight bytes kept resident |
| `weight_peer_planned_bytes`, `weight_checkpoint_planned_bytes` | target stage weight bytes planned from a peer or the checkpoint |
| `weight_peer_completed_bytes`, `weight_checkpoint_completed_bytes` | bytes of completed, uncancelled `wl:ss:` flows from a peer node or the checkpoint |
| `cancelled_partial_bytes` | bytes moved by cancelled `wl:ss:` / `rec:ss:` legs before their cancel (an abort, a lost donor or target); billed as transfer |
| `init_s`, `cutover` | the resolved `spotserve_init_s`; `"serialized"` (a pessimistic outage sensitivity, pp.md §9) |

Runs with other policies have no `spotserve` key, so their outputs are byte-identical.

#### 6.7.9 Per-pass tables (`--passes`)

`spotlab-run --passes` adds three tables at any level: every engine pass of every pool, at every
pipeline width, with its entries and its per-stage times (one stage at P = 1). The flag is off by default, and
without it the outputs are byte-identical to a run that never had it. With it, every other file
except `timing.json` and `outputs.json` stays byte-identical (`run_cli` test). `outputs.json` then
carries `"passes": true` and lists the three files. `--passes` with `--mode ff` exits 2. Like the
level, the flag is never part of `run.toml`, `run_id`, planner keys or `spec_hash`.

- **Planner switch.** Set `[outputs] passes = true` in a sweep spec (written to `plan.json`
  `summary.passes` and `shapes.json`), or pass `python -m tools.planner run --passes`. Either way,
  every run of the plan gets the flag. Backfill keeps it for runs that had it.
- **Writing.** The tables are streamed while the run goes, in batches of 65,536 rows (one row group
  each, the §6.7 writer properties), so memory stays bounded. Recording never changes the simulation.
- **Report order.** A pass is reported when it retires. `pass` numbers passes 0, 1, 2, ... in that
  order. A kill cuts the replica's batches in flight: those that started computing are reported
  at the kill as one pass (start = the earliest compute start, `end_s` = the kill time), every
  entry `killed`; batches queued but not yet computing are absent from all three tables.

The columns are in the generated tables of §6.7.2. `passes` has one row per pass (`pass`,
`pool`, `worker`, `replica_id`, `start_s`, `end_s`, `entries`, `rows`, `seq`). `pass_entries` has
one row per entry (request, prefill flag, context, tokens computed, outputs, `outcome`).
`pass_stages` has P rows per retired pass (planned `tau_s`, compute and outbound hop times,
`wire_bytes`); a P = 1 pass has its one stage, with null hop columns. All three join on `pass`.
Runs older than `outputs.v3` wrote `passes.v1` (`pp_seq`, `pp_step`) and `pp_stages.parquet`
(pipelined PP passes only); `analysis/pp_trace.py` reads both.

- **Async V2** (`runner = "async_v2"`). `passes.step` is the scheduler step that formed the pass.
  Zero-row steps (empty and cleanup formations) form no batch and have no rows, so they are the
  gaps in a worker's `step` sequence. A decode formed after its request's EOS (the async stop
  rule's wasted row) retires with its request gone, as a `wasted` entry.
- **Entry outcome** (`pass_entries.outcome`), from the scheduler's retirement of each entry:
  `live`; `stale` (preempted while in flight, its sampled token still delivered: `num_output` 1,
  or 0 for a row that samples nothing); `cancelled`; `wasted`; `killed` (a pass cut by a kill,
  `num_output` 0). Summed over all entries, `num_output`
  equals the tokens delivered.
- **Width.** `pass_stages.stages` is the P of the execution that ran the pass. A replica re-formed at
  another width (`pp_shrink_restart`) has a new execution, with its own width.
- **Killed passes** (`pass_stages`). A pass cut by a kill lists only the stages of its oldest
  batch that started computing: stages 0..m−1 with 1 ≤ m ≤ P, `stages` still P, compute and hop
  times cut at the kill. Every listed stage but the last carries its outbound hop; the last listed
  stage carries one only if its hop was in flight at the kill (never when m = P). So a 2-stage
  pass killed during stage 0 has one row (`stage` 0, `stages` 2, null hop columns). The validator
  (`tools.common.outputs_schema`) accepts m < P only for a pass whose entries are all `killed`.
- **Pass replay** (`analysis/pp_trace.py`). It covers one fixed-width sync V1 execution, and refuses
  P/D (disaggregated) runs, async V2 runs (any `runner`, global or role-scoped, or `step`
  recorded) and width changes with an error rather than misreporting them.

**Size.** Measured on a 13 h Llama-3.1-70B BF16 fleet run: p5 TP4 × 6 replicas, P = 1, Mooncake
workload, `standard` level. About 546k passes per hour (91k per replica-hour) with 7.6 entries each.

| | Value |
|---|---|
| `passes` | 11.0 B/pass; `start_s` and `end_s` are 9.2 of them |
| `pass_entries` | 1.19 B/entry ≈ 9.0 B/pass |
| Total | 20.0 B/pass ≈ 10.9 MB per simulated hour; 153 MB for the 14 h run (`requests.parquet`: 5.4 MB) |
| Peak RSS | 442 MB, vs about 368 MB without the flag |
| Write time at close | 0.5 s |

`pass_stages` adds P rows per pass (one at P = 1), not included in the measurement above. Integer-nanosecond times would save about
2.4 B/pass (12%), so the tables keep f64 seconds like every other table.

The pass replay (`analysis/pp_trace.py`, docs/design/pp-big-models.md §3) reads these tables.

---

### 6.8 CP support registry `cp_support.v1`

`tools/planner/cp_support.toml` declares `schema`, `engine = "vllm"`,
`engine_version = "0.32.0"`, and an array of `[[tuple]]` tables. See
[CP design §6](design/cp.md#6-support-matrix-toolsplannercp_supporttoml-m4-m9)
for matching and promotion rules.

| Binding class | Keys |
|---|---|
| Artifact | `checkpoint`, `checkpoint_revision`, `precision`, `gpu`, `tp`, `ep`, `dcp`, `pcp`, `kv_dtype`, `dcp_comm`, `patches`, and all `artifact.*` fields. Slice-1b FlashAttention rows also carry `dcp_skip_rule = "max_context_zero"`. |
| Run | `instance_types`, `role`, `b_phys`, `interleave`, `prefix_caching` |
| Launch | Registry-level `engine_version`, plus row-level `backend`, `runner`, `connector`, and all `launch_env` entries. FA-MLA rows add `mla_prefill_backend`. Slice-1b FlashAttention rows add integer `fa_version`. |

The header identifies the schema and engine. Row metadata comprises the unique
`id`, `row_digest`, `status`, `launch`, and `evidence`. Unknown keys at
any level fail closed. Excluded rows are ineligible. Slice 1 requires V1,
connector `none`, and matching engine versions. Its FA-MLA rows use
`mla_prefill_backend = "FLASH_ATTN"` and set both
`VLLM_USE_DIRECT_DCP_Q_GATHER` and `VLLM_USE_DIRECT_DCP_KV_GATHER`
to the string `"0"` in `launch_env`. The other rows currently carry an empty
`launch_env` table.

The artifact table contains string fields `bin_sha256`, `systems_digest`,
`aisim_commit`, `aisim_data_rev`, `aisim_system`, `aisim_backend`, and
`aisim_backend_version`. Empty digest strings mark pending artifacts and
cannot satisfy artifact binding. The final slice-1 Kimi rows carry populated
digests. The `launch` table contains `status`, `log_sha256`,
`config_dump_sha256`, `date`, and the array `m1_records`. The initial
launch status is `none`, with empty strings for available log, config and
date slots and an empty record array. Any populated digest field and each
`m1_records` entry must be 64 lowercase hexadecimal characters.
`checkpoint`, `checkpoint_revision`, `precision`, `gpu`, `kv_dtype`,
and all non-digest artifact strings must be non-empty. `instance_types`
and `evidence` each require a non-empty array of non-empty strings.
Evidence entries refer to source URLs or repository-relative document paths.

`row_digest` is lowercase SHA-256 hex of the parsed tuple serialized as
canonical UTF-8 JSON. Exclude exactly the top-level fields `row_digest`,
`launch`, `status`, and `evidence`. The row ID and artifact table are included.
Canonicalize the values of `artifact.bin_sha256` and `artifact.systems_digest`
to empty strings to preserve the original row hashes. Artifact binding uses
their actual values. Registry header fields are checked separately.

- Values may be strings of Unicode scalar values, booleans, signed 64-bit
  integers, arrays, or tables with string keys. Reject floats (including
  NaN and infinities), nulls, and TOML dates, times, and datetimes at any
  depth of the payload.
- Sort every object's keys lexicographically by Unicode code point
  (equivalently, by unsigned UTF-8 byte order), using the original,
  unescaped keys. Preserve array order. Emit no inter-token whitespace,
  BOM, or trailing newline.
- Emit integers in base 10 with no leading zeros or plus sign, with a
  minus sign only for negative values. Emit booleans as `true` and `false`.
- In keys and string values, escape quote and backslash as `\"` and `\\`.
  Use `\b`, `\f`, `\n`, `\r`, and `\t` for those controls, and lowercase
  `\u00xx` for the other U+0000–U+001F controls. Emit all other characters
  as raw, unnormalized UTF-8, including forward slash.

M1 records bind this digest. Recording them in `launch.m1_records` and
updating evidence leave the digest stable.

The registry loader also recognizes the checked-in slice-1b and excluded
rows for schema validation and digest computation. The slice-1 matcher
admits only FA-MLA rows. Slice-1 rows require aggregated TP divisible by
DCP, PCP 1, block size 16, interleave 1, BF16 KV, `ag_rs`, and patches
`["A1", "A4"]`. A promoted row uses `launch.status = "launch_verified"`
and requires populated artifact digests. Wherever `launch.status` is
`launch_verified`, the date, M1 record array, launch log digest and
config dump digest must all be populated. S1-F3 verifies the evidence.

The Python and Rust registry diagnostics take a registry TOML path and
an optional resolved match TOML path.

```sh
python -m tools.planner.cp_support REGISTRY.toml [MATCH.toml]
spotlab-run --check-cp-support REGISTRY.toml [MATCH.toml]
```

Both return a JSON object mapping tuple IDs to recomputed digests when
given only the registry, or the matched row when given a match document.
That document supplies `id`, `engine_version`, `headline`,
`dp_attention`, `speculative`, `policy`, the run-class fields with
`instance_type` in place of `instance_types`, and the artifact-class
fields except `artifact.aisim_data_rev` (provenance only). Use resolved
values from the run and timing artifact. The caller resolves independently
observable fields and binds fields absent from the compiled spec through
the reviewed artifact digest. Launch settings come from the reviewed
row. The diagnostics permit explicit fixture paths. Production callers
use Python's `load_registry()` or Rust's `Registry::reviewed()` to
select the checked-in registry independently of the run config.

#### 6.8.1 Slice-1 MLA timing compiler

Run the compiler in the pinned AISim Python environment with A1 and A4 and
the pinned systems data:

```sh
AISIM_DATA_OFFLINE=1 .venvs/aisim/bin/python -I tools/aisim_probe/compile_spec.py \
    --cp-tuple kimi-k2.5.h200_sxm.tp8.dcp2 --systems-path SYSTEMS --out /tmp/kimi-dcp2.bin
```

The tuple supplies the compiler options. The compiler accepts the audited,
non-excluded Kimi/H200 layout. It writes schema-30 EngineSpec bytes and a
diagnostic `<out>.json` sidecar. The sidecar includes the tuple and predictor
provenance, `bin_sha256` (also recorded as `spec_sha256`), `systems_digest`,
layout, dtypes, and `capacity`. These digests become trusted only when recorded
in the reviewed support row. The A1/A4 and source-revision labels are taken
from that row and describe the required build environment.

The final slice-1 binaries are stored at
`tools/planner/cp_artifacts/<cp_tuple>.bin`. Recompile each tuple to a fresh
output path and compare the binary and both digests with the reviewed copy
and row. The systems root is a separate runtime input and must match the
reviewed closure digest. The diagnostic sidecar records the local build
path and is generated on demand.

| Binding | Decoded schema-30 fields |
|---|---|
| Checkpoint and GPU/system | `engine.model_name`, `engine.system_name` |
| AISim timing backend | `engine.backend`, `engine.backend_version` |
| Parallelism and physical block size | `engine.tp_size`, `moe_tp_size`, `moe_ep_size`, `cp_size`, `dcp_size`, `kv_block_size`. Null DCP denotes DCP1. An omitted op-level CP width denotes 1. NCCL DCP companion ops carry their width in `num_gpus`. |
| Timing dtypes | `engine.weight_dtype`, `moe_dtype`, `kv_cache_dtype` and MLA module `gemm_quant_mode`, `kv_cache_dtype`, `fmha_quant_mode`. These expose BF16 projections and KV, BF16 FMHA, and INT4 MoE for the slice-1 row. The registry label `int4-experts` describes that combination. |
| DCP communication | Derived from the DCP companion ops. DCP1 emits none. Active DCP emits Q and LSE all-gathers, LSE correction, and output reduce-scatter. |
| A4 activation | `engine.extra["spotlab.mla_vllm_partition"] = "1"` and `engine.extra["spotlab.mla_decode_threshold"] = "512"`, including for the DCP1 tuple. |
| External input fields | `engine.systems_path` and `engine.fpm_parquet_path` must be null. `engine.forward_model = "op_level"` is Operations. |

The checkpoint revision, full checkpoint precision recipe, and A1/A4 patch
provenance have no dedicated decoded identity. The reviewed binary digest and
its build provenance bind them. The AISim data revision is provenance and
the systems digest binds actual inputs. The spec has no slice-1 FA version,
skip rule, tuple ID, or KV interleave field. The resolved run config and
effective launch config carry their respective run and launch keys.

The closure digest is SHA-256 over a compact UTF-8 JSON array of entries
sorted by their root-relative POSIX path, with no trailing newline. Each file
entry is `[path, size_in_bytes, lowercase_sha256]`. The entries cover the
system YAML, every file under its `data_dir` (including both communication
layouts), and `perf_data_reuse_manifest.yaml`. The reuse manifest has entry
`["perf_data_reuse_manifest.yaml","absent"]` when missing. `data_dir` is relative
and cannot contain parent components. Paths are confined to the systems root
after symlink resolution. In-root aliases retain their relative spelling and
hash the resolved content. Each `reuse.yaml` donor `from_version` must be a
single safe path component. This keeps declared donors within the backend
trees already covered by the manifest.

The capacity diagnostic uses the audit's itemized weights and H200
memory budget at 0.9 utilization. It records the AISim activation, runtime
and communication reserves separately from the vLLM chunked-prefill workspace.
The audited ranks have equal resident allocations. `kv_blocks` counts
physical blocks on one rank and also one scheduler block per DCP group.
`tokens_per_replica = kv_blocks * b_phys * dcp`.

### 6.9 CP source audit fixture

`tools/validation/cp/mla_expectations.toml` records the S1-T1 validation
contract for FA-MLA. Row-case inputs are ordered vLLM input-batch slots, and
each referenced row carries scheduled, computed, and prompt token counts.
The MQA prefix in the reordered slots is identified by `mqa_rows` and
`mqa_tokens`. Preserve the input order in partition and memoization tests.
Chunk cases give logical chunk lengths, padded local rows and KV-gather
counts by DCP width. See the
[fixture README](../tools/validation/cp/README.md#s1-t1-fa-mla-source-expectations).

### Environment-only availability check

Run `spotlab-refstats --availability --out <stats.json>` from the repository root.
This mode writes `refstats.availability.v1` for the two design-trigger arms in
[availability §2.4](design/availability.md#24-environment-only-predictive-check-scope-narrowed).
It uses the three original AZ fits at their fitted hazards and all-spell T1
samples, including censored spells at their observed elapsed lengths. The
committed `spotlab/tests/fixtures/availability/refstats_inputs.json` pins the
simulation fields from `data/env/fit_<AZ>.json` and the samples from
`docs/design/availability_fit/results/t1fit.json`.

The output records the inclusive seed start (11), exclusive seed end (311),
fleet size (4), observation tick (300 s), and ordinary return delay (150 s).
Each `zones.<AZ>` entry records the fit's hazard per instance-day and the
simulated duration in days. Its `arms.own_az` and `arms.pooled` share the
exogenous event stream and keyed draws for each seed. Each arm reports
`median`, `p05`, and `p95` across seeds for these metrics:

- `below` and `zero` are the fractions of ticks below target and at zero.
- `ep/day` counts departures from target per observed day.
- `spells/day` counts completed T1 spells per observed day.
- `spell_med` is the median completed T1 spell length in seconds. The
  across-seed band omits replicates with no completed spells and is null if
  no replicate has a completed spell.

Quantiles use linear interpolation. Observations start at zero, with
`floor(horizon_s / tick_s)` samples. The replay uses zero notice lead, scale
one, and `no_extend`. A loss in a window queues a return for the window's end.
Other losses queue a 150 s return. Each due return is checked again at its
scheduled time after any tied pool events and before a tied observation tick.
The command prints the corresponding Python bands from
`docs/design/availability_fit/results/predcheck.txt` when present. This
comparison is empirical. The exact regression target is
`spotlab/tests/fixtures/refstats_availability.json`.

For simulation goldens (`golden.v1`), `GOLDEN_ONLY=<fixture>` on
`tools/goldens/capture.sh` verifies the other fixtures against the checked-in
bytes and the current simulator, then updates only the selected fixture and
its metadata entry. That entry carries `source_commit`, with the top-level
source commit serving as the fallback provenance for earlier fixtures.

## 7. Rust core types and traits (`spotlab::core`)

All plain-data core types derive `Clone`, `Debug`, `Serialize` and `Deserialize`. **Exceptions** (no serde, no Clone): `ProviderModel`, `Release`, `BlockPath`, `Ctx`, and every trait object. `KeyPart` also derives `Copy`. Serde forms:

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
#[derive(Copy)] pub enum KeyPart<'a> { U(u64), S(&'a str) }
pub fn key_hash(seed: u64, parts: &[KeyPart]) -> u64;
pub fn keyed_uniform(seed: u64, parts: &[KeyPart]) -> f64;

// ---- environment ----
pub enum Severity { Fraction(f64), Count(u32), CapTo(u32) }
pub struct PoolEvent { pub id: EventId, pub t: Time, pub pool: PoolKey, pub severity: Severity,
                       pub unavailable_s: Option<f64>, pub shock_id: Option<u64> }
pub struct InstanceSlot { pub instance: InstanceId, pub pool: PoolKey, pub key_ns: KeyNs, pub slot: u32, pub age_s: f64 }
pub struct LaunchKey { pub seed: u64, pub pool: PoolKey, pub key_ns: KeyNs, pub slot: u32, pub attempt: u32 }
pub enum UnavailReason { Window, Cap, LaunchDraw, OdInSpotWindow }
pub enum LaunchDecision { Now, At(Time),
    Unavailable { until: Time, reason: UnavailReason, window_event: Option<EventId> } }  // window_event skip-serialized when None
pub enum WindowOutcome { NotApplicable, NotTriggered, Suppressed { open_until: Time },   // serde: tag "outcome"; details.window form
    Opened { start: Time, end1: Time, end: Time, d_s: f64, u: Option<f64>, set: Option<SetId> } }  // u/set None for explicit unavailable_s
pub struct CoverageAcc { /* private: costed, cur, closed_window_s, closed_run_s (availability.md §4.3) */ }
pub struct CoverageTotals { pub coverage_s_window: f64, pub coverage_s_run: f64 }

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
    fn on_event(&mut self, ev: &PoolEvent) -> WindowOutcome;
    fn can_launch(&mut self, t: Time, key: &LaunchKey, live_in_pool: u32) -> LaunchDecision;
    fn coverage(&self, _pool: &PoolKey, _sim_end: Time) -> Option<CoverageTotals> { None }
    fn info(&self) -> serde_json::Value { serde_json::Value::Null }
}
// Stationary statistics for arch §6.4 come from an environment-only simulation reusing the same components:
pub struct ReferenceStats { pub r_k: std::collections::BTreeMap<u32, f64>,          // shock-cluster rates by total victims k
                            pub age_at_kill_s: Vec<f64>,
                            pub realized_h: std::collections::BTreeMap<PoolKey, f64> }
pub fn reference_stats(p: &mut dyn EnvironmentProcess, v: &mut dyn VictimModel, fleet: &[InstanceSlot],
                       replace_delay_s: f64, horizon_s: f64, seed: u64) -> Result<ReferenceStats, CoreError>;   // spotlab_core::env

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
    pub kill_cause: Option<KillCause>,            // capacity or user when known
    pub refund_age_at_kill: Option<f64>,          // event-conditioned runs: overrides end − running_at for refund eligibility; only charges in [end − age, end) are refunded
}
pub struct PhysicalInstance { pub id: InstanceId, pub slot: InstanceSlot, pub market: Market,
                              pub instance_type: String, pub weights_resident: bool, pub timeline: Timeline }
pub struct Bill { pub serving: f64, pub idle: f64, pub standby: f64, pub startup: f64,
                  pub noticed: f64, pub refunded: f64, pub transfer: f64, pub total: f64 }   // total = gross − refunded + transfer; transfer is per flow (0 on instance bills)
// Category fields are gross and >= 0; refunded >= 0; total = serving + idle + standby + startup + noticed - refunded + transfer.
// The minimum-charge top-up is added to startup. Promotion latency (Standby -> Serving) is billed as standby.
// A policy drain without a notice stays Serving.
// Category mapping: Booting|LoadingWeights|Initializing -> startup; Standby -> standby; Serving -> serving;
// WorkersKilled -> idle; any time after the notice -> noticed (precedence). Pending is unbilled.
pub enum PathClass { SameZone, CrossZone, CrossRegion, StoreSameRegion, StoreCrossRegion, Egress }

pub trait Pricing: Send + Sync { fn price_per_s(&self, instance_type: &str, m: Market, t: Time) -> f64; }
pub trait BillingRules: Send + Sync {
    /// Pure. Costs time in [window.0, window.1); refunds use `timeline.end` even if it lies after window.1.
    fn bill(&self, inst: &PhysicalInstance, window: (Time, Time), price: &dyn Pricing) -> Bill;
    fn refund_horizon_s(&self) -> f64;
}
pub trait NoticeModel: Send + Sync { fn notice(&self, ev: &PoolEvent, slot: &InstanceSlot, seed: u64) -> Notice; }
pub struct ProviderModel { pub catalog: std::sync::Arc<Catalog>, pub pricing: std::sync::Arc<dyn Pricing>,   // shared across rayon runs
                           pub billing: std::sync::Arc<dyn BillingRules>, pub notice: std::sync::Arc<dyn NoticeModel>,
                           pub transfer: TransferPricing, pub capacity: CapacityTerms }
// Catalog::instance_type(&self, name) -> Option<&InstanceTypeSpec>

// ---- workload ----
pub struct BlockPath { /* opaque */ }   // BlockPath::request(Arc<[u64]>, b_in) | BlockPath::session(Arc<SessionTrie>, leaf, ext_leaf, b_in);
                                       // accessors input_ids(), extension_ids(), b_in(). SessionTrie::new(parents: Vec<i32>, block_ids) validates.
pub struct Release { pub id: RequestId, pub unit: UnitId, pub thread: Option<String>, pub t: Time,
                     pub input_tokens: u32, pub output_tokens: u32, pub model: Option<String>, pub streaming: bool,
                     pub blocks: BlockPath, pub ns: u64, pub counted: bool }
pub fn to_il_request(r: &Release, b_kv: u32, max_output_tokens: u32) -> il::Request;   // spotlab::workload::blocks
pub enum Peek { At(Time), Blocked, Exhausted }
pub enum Outcome { Completed { t: Time, output_tokens: u32 }, TimedOut { t: Time }, Failed { t: Time, reason: FailKind } }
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
                          pub queued: u32, pub running: u32, pub kv_used_frac: f64,
                          pub launched_s: Time, pub draining_since: Option<Time> }   // availability.md §4.3; serde default
pub enum LaunchPurpose { Initial, Replacement /* default */, Standby, Fallback, Rebalance }
pub struct LaunchRequest { pub role: Role, pub instance_type: String, pub market: Market, pub standby: bool, pub weights_resident: bool,
                           pub purpose: LaunchPurpose }   // serde default Replacement; instrumentation only
// PolicyNote { Recovery { victim, phase: RecoveryPhase, outcome: RecoveryOutcome }, Rebalance { od, spot: Option<InstanceId>,
//   transition: RebalanceTransition, reason: NoteReason } } and ProbeDeferrals { deficit, budget }: spotlab-core types.rs, §6.3a.
pub enum LaunchOutcome { Launched(InstanceId), Scheduled { id: InstanceId, at: Time }, Unavailable { until: Time } }
pub enum FailKind { WorkerKilled, NoWorker, Rejected, Dropped, SessionDeadline }
pub struct FailedInfo { pub id: RequestId, pub instance: Option<InstanceId>, pub reason: FailKind, pub t: Time }

// ---- replica-keyed control API (convergence.md §2f, §3; spotlab-core traits.rs / types.rs) ----
// A replica is logical (ReplicaId); each run of it is an execution, ExecutionKey { replica, generation }.
// A single-instance replica is the width-1 case; a packed instance hosts k = GPUs / TP width-1 replicas.
pub enum ReplicaState { Serving, Reconfiguring, Orphaned, Retired }  // Retired: terminal (retire_replica)
pub struct ReplicaView { pub key: ExecutionKey, pub role: Role, pub layout: LayoutId, pub market: Market,
                         pub instance_type: String, pub state: ReplicaState, pub members: Vec<ReplicaMember>,
                         pub slots: Vec<SlotOccupancy> /* Vacant | PendingLaunch(id) | Attached(member); len == W */,
                         pub workers: Vec<WorkerRef>, pub draining_since: Option<Time> }
pub struct Plan { pub role: Role, pub scope: PlanScope /* Single | RoleWide { expected, retire } */,
                  pub cutover: Cutover /* WhenStopped | AtBatchBoundary */, pub replicas: Vec<ReplicaPlan> }
// ReplicaPlan { target, layout, slots: Vec<SlotTarget> }; SlotTarget = Vacant | Launch(LaunchRequest)
//   | KeepReservation(id) | Use(id) | PromoteStandby(id).
pub struct PlanTicket { pub id: ActionId, pub launches: Vec<(usize, usize, LaunchOutcome)> }  // availability at the call
pub enum ActionOutcome { Applied { keys: Vec<ExecutionKey>, transaction: Option<RoleTxnId> }, Rejected(ActionError) }
pub struct ReplicaLost { pub role: Role, pub failed_execution: Option<ExecutionKey> /* None: standby-only loss */,
                         pub expected_repair: Option<ExecutionKey>, pub cause: LossCause /* PhysicalLoss | Retirement */,
                         pub failures: Vec<LostRequest> /* replay order */, pub lead_zero: bool,
                         pub occurred_at: Time, pub detect_at: Time }

/// Every read goes through the driver's ControllerView (driver/view.rs): until a hidden (deferred) loss is
/// detected, its instances, replicas, role epoch and dead workers read as before the loss, and any action
/// outcome or migration report it caused is held until right after its on_replica_lost. Actions are queued
/// and applied in issue order after the callback returns, at the same t. resubmit / drop_requests accept
/// ids held failed in the buffer; ids still held for an undetected loss are silently skipped; any other id
/// is an Error. set_timer(t < now) is an Error. Dispatch order at t: arch §8.2.
pub trait Ctx {
    fn now(&self) -> Time;
    fn instances(&self) -> Vec<InstanceView>;                   // owned, sorted by id
    fn instance(&self, id: InstanceId) -> Option<InstanceView>;
    fn replica(&self, id: ReplicaId) -> Option<ReplicaView>;
    fn role_replicas(&self, role: Role) -> Vec<ReplicaView>;    // ReplicaId order
    fn instance_replicas(&self, inst: InstanceId) -> Vec<ExecutionKey>;
    // also: role_epoch, layouts, layout_stages, resident_stage, replica_kv_bytes, transaction,
    //       planned_placement, request_progress, and the estimates and worker reads below
    fn reconfigure(&mut self, plan: Plan) -> Result<PlanTicket, ActionError>; // the one membership action
    fn launch_standby(&mut self, r: LaunchRequest) -> LaunchOutcome;          // unassigned standby
    fn drain_replica(&mut self, key: ExecutionKey);             // on_replica_drained follows
    fn retire_replica(&mut self, id: ReplicaId);                // never repaired; Retired once stopped
    fn kill_workers(&mut self, key: ExecutionKey);              // engine workers only; instances stay
    fn terminate(&mut self, inst: InstanceId);                  // user-initiated (billed; forfeits refund)
    fn resubmit(&mut self, reqs: &[RequestId], at: Time);
    fn drop_requests(&mut self, reqs: &[RequestId]);            // status "dropped"
    fn set_timer(&mut self, t: Time, tag: u64);
    fn note(&mut self, n: PolicyNote);                          // opf_note row (policy_notes)
    fn fail(&mut self, msg: String) { panic!("policy error: {msg}") }  // driver: the run fails with "policy error: msg"
}
pub trait RecoveryPolicy: Send {
    fn name(&self) -> &'static str;
    // once per execution with a member slot on inst, in ReplicaId order (None: unassigned standby)
    fn on_member_notice(&mut self, ctx: &mut dyn Ctx, execution: Option<ExecutionKey>, inst: InstanceId, deadline: Time);
    fn on_replica_lost(&mut self, ctx: &mut dyn Ctx, lost: &ReplicaLost) { /* default: resubmit lost.failures now */ }
    fn on_request_failed(&mut self, ctx: &mut dyn Ctx, failed: &[FailedInfo]) { /* NoWorker / Evicted; resubmit now */ }
    fn on_replica_ready(&mut self, _ctx: &mut dyn Ctx, _execution: Option<ExecutionKey>, _standby: Option<InstanceId>) {}
    fn on_replica_drained(&mut self, _ctx: &mut dyn Ctx, _execution: ExecutionKey) {}
    fn on_timer(&mut self, _ctx: &mut dyn Ctx, _tag: u64) {}
    fn on_migration(&mut self, _ctx: &mut dyn Ctx, _ev: &MigrationReport) {}
    fn on_action(&mut self, _ctx: &mut dyn Ctx, _id: ActionId, _outcome: &ActionOutcome) {}
    fn probe_deferrals(&self, _role: Role) -> ProbeDeferrals { ProbeDeferrals::default() }   // summary.fleet_mix
    fn set_role_targets(&mut self, _targets: &BTreeMap<Role, u32>) {}   // N_target(R), once, at driver construction
}

// ---- timing (in IL, patch 2; no AISim types; no anyhow) ----
// sum_prefill_tokens = new tokens computed this pass; sum_prefill_kv_tokens = prefix tokens already in KV
// (cache hits + earlier chunks), matching AISim replay's rank_query. Decode KV per arch §8.5 encoding.
pub struct RankBatch { pub num_prefill_requests: u32, pub sum_prefill_tokens: u32, pub sum_prefill_kv_tokens: u32,
                       pub num_decode_requests: u32, pub sum_decode_kv_tokens: u32,   // authoritative for pricing
                       pub decode_contexts: Vec<u32>,                                  // one context per decode request in CP mode
                       pub prefill_rows: Vec<(u32, u32)> }                            // optional (new, past)
pub trait StepPricer: Send + Sync + std::fmt::Debug { fn step_time_s(&self, ranks: &[RankBatch]) -> Result<f64, String>; }
```

For S1-RT, `StepPricer::needs_prefill_rows()` defaults to false. A pricer enabled via
`AisimPricer::with_cp_rows()` requests prefill rows for its bound `cp_tuple` role
(including the slice-1 DCP1 baseline). This opt-in requires Operations dispatch
at verify width 1. The role loader owns the binding in S1-R.

The pricer emits AISim's existing `ScheduledRequestMetrics.extend_lengths` and
`past_kv_lengths` lists. Prefill-bucket rows come first, including one-token
chunks, followed by decode-bucket rows. Each bucket retains rank-local order.
Decode entries use extend 1 and past `context - 1`, and the aggregate
`sum_decode_kv_tokens` is exact. Idle ranks carry two empty lists. Legacy
pricers omit the lists and retain their replay encoding. CP encoding rejects
inconsistent counts and token sums before AISim prices the rank. Patch A4 uses
the lists for specs that enable the MLA row partition (design/cp.md §4.3).

CP pricers call `Engine::forward_pass_report` once per pricing call and
accumulate successful reports, including memo hits. IL's
`StepPricer::cp_counters() -> Option<CpCounters>` returns `None` by default.
A CP pricer returns cumulative `u64` counts from CP design §9.4.
`priced_passes` counts successful pricer calls, while the report counts sum
work across their ranks. Consumers read the counters after pricing finishes.
Manifest serialization belongs to S1-R.

**Fields owned by the implementing agent** (reviewed at merge): `InstanceTypeSpec`, `Catalog`, `TransferPricing` and `CapacityTerms` mirror §3. `RequestProgress` follows arch §8.1.

`Endpoint` is spotlab-side, `pub enum Endpoint { Instance(InstanceId), External(String), Worker(WorkerRef) }`, and is mapped to IL endpoints by patch 4 (`Worker` → that worker's GPU, IL patch 8). Until patch 4 merges, `flow_estimate_s` returns None.

**IL patch 8 additions** (docs/design/migration.md §9; as implemented in `spotlab-core`):

```rust
pub struct WorkerRef(pub u32);                 // IL global rank id
pub struct MigrationId(pub u64);               // driver-allocated, sequential per run
pub enum AbortReason { NoCapacity, Precondition, SourceKilled, DestKilled, Finished, Preempted, Cancelled, Policy }
pub enum MigrationKind { Frozen { t: Time, bytes: u64, delta_bytes: u64 /* final flow; serde default 0 */ }, Completed { t: Time }, Aborted { t: Time, reason: AbortReason } }
pub struct MigrationReport { pub id: MigrationId, pub req: RequestId, pub src: WorkerRef, pub dst: WorkerRef, pub kind: MigrationKind }
pub enum Phase { Prefill, Decode, WaitingNoKv }
pub struct RunningView { pub id: RequestId, pub context_tokens: u32, pub committed_output: u32,
                         pub last_commit_t: Option<Time>, pub phase: Phase, pub max_output_tokens: u32,
                         pub migrating: bool }
// FailKind gains Evicted; RequestProgress gains last_commit_t: Option<Time>.
// Ctx gains (worker reads are keyed by replica since the convergence):
fn workers(&self, id: ReplicaId) -> Vec<WorkerRef>;            // live leader(s) of a serving replica
fn worker_requests(&self, w: WorkerRef) -> Vec<RunningView>;      // sorted by id
fn worker_free_blocks(&self, w: WorkerRef) -> Option<u64>;         // less this callback's migrate reservations
fn worker_free_seq_slots(&self, w: WorkerRef) -> Option<u32>;      // max_num_seqs - (running + shells), less this callback's migrates
fn migration_blocks(&self, req: &RequestId) -> Option<u64>;        // blocks a migration reserves now
fn migration_bytes(&self, req: &RequestId) -> Option<u64>;
fn prefill_estimate_s(&self, tokens: u32, w: WorkerRef) -> Option<f64>;
fn decode_step_estimate_s(&self, w: WorkerRef) -> Option<f64>;     // one pass (spec: verify of gamma+1 + drafter)
fn expected_commits_per_pass(&self, w: WorkerRef) -> Option<f64>;  // 1, or 1 + a1 + a1·a2 + … under spec
fn migrate(&mut self, req: &RequestId, dst: WorkerRef) -> MigrationId;   // deferred
fn cancel_migration(&mut self, id: MigrationId);                  // after the freeze: Error
fn evict(&mut self, req: &RequestId);                             // deferred; fails Evicted (on_request_failed)
fn oracle_target_output_tokens(&self, req: &RequestId) -> Option<u32> { None }  // oracle_* policies ONLY (driver: None for others)
fn migration_after_estimate_s(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<f64>; // copy after src node's in-flight migrations (default migration_estimate_s)
fn worker_gpus(&self, w: WorkerRef) -> Option<u32> { None }        // replica world size (tp)
fn kv_bytes_for_tokens(&self, w: WorkerRef, tokens: u32) -> Option<u64> { None }  // KV bytes of a tokens-long sequence on w
// RunningView.max_output_tokens = max_model_len − prompt (vLLM's default max_tokens; u32::MAX without max_model_len), never the target.
// RecoveryPolicy gains (default no-op):
fn on_migration(&mut self, _ctx: &mut dyn Ctx, _ev: &MigrationReport) {}
```

Engine reports are dispatched to `on_migration` after the engine step (one caused by a hidden loss waits until right after that loss's `on_replica_lost`); refusals (`Precondition`, `NoCapacity` at `begin_migration`, or a noticed destination) right after the issuing callback's actions, at the same t. `MigrationKind::Frozen.bytes` is the migration's total (phase 1 + delta under `two_phase`). Policies are built by `spotlab::policy::build(name, &PolicyParams, &PolicyInputs)` (replica-keyed; `vllm_restart` is an alias of `drain`); `PolicyInputs.output_survival` is the empirical output-length distribution of one request-form draw at `[policy] survival_seed_base` (default `seed_base`); `PolicyInputs.max_gap_g_s` is the tightest finite `max_gap_g_s` over the run's SLO classes (+∞ without one), the `g` of `admission_hybrid`.

**Shared read-only data** (traces, catalog, timing engines) is passed as `Arc<T: Sync>`, so runs can be built on the planner thread and executed under rayon.

---

## 8. Required IL patches added by this document

These are reflected in arch §11.2:

- **Patch 10 `cancel_request(id)`** [CORE, small if feasible]. Removes a request from wherever it is in IL (queued, running at the next pass boundary, or mid-handoff), releasing its KV. Used for abandoned sessions and timeouts.
- **Patch 11 `StepOutcome.committed: Vec<(request_id, tokens, t_end)>`** [CORE]. Emitted when a pass's tokens commit, i.e. at pass end, and only if not rolled back. TPOT, max gap, stall count and the T_gap timeout are computed from it.

- **Patch 18 `Flows` NIC buckets (R2a).** `set_bucket(edge, base, burst, max, initial_fill)`
  installs fresh credits at the current flow clock. Rates are finite bytes/s, `max`
  is finite bytes, and `initial_fill` is in [0, 1]. A resume threshold of
  `min(max, burst − base)` at most one byte installs a fixed base cap. On slot
  reuse, `set_capacity` removes the old bucket and `set_bucket` replaces it.
  Change capacity or cancel at the current flow clock after advancing to the
  desired time. `bucket_level_at(edge, t)` reads credits without mutating
  state and returns `None` for an unbucketed edge.
- The first installed bucket enables event-driven latency for the life of
  the flow graph. Latency expiry admits a transfer to bandwidth sharing.
  `next_completion_delay` wakes for active bucket boundaries and latency
  expiries, with a positive clock-resolution floor. Completions
  retain their event times when crossing several boundaries. Admission and
  completion projections use the same events. An admitted transfer's
  `flowing` marks the start of latency at entry, or first bandwidth service
  when latency is zero. `latency_left` is the unpaid latency at that instant.
  A stalled projection reports an infinite end. R6 owns run configuration
  and output wiring.

---

## 9a. Implementation clarifications (from `spotlab-core`)

- `reference_stats` returns `Result`; `BlockPath` has public constructors.
- Optional provider fields; `[capacity]` section; billing tolerance 1e-9 s; refund strict `age < horizon`.
- `lead_mixture` draws zero-lead from the `notice_zero` family. The `notice` family is reserved for continuous lead distributions.
- Unspecified enums (`LaunchDecision`, `Outcome`, `Peek`, `LaunchOutcome`, `Endpoint`) use serde default tagging with snake_case names.
- 1 GB = 2^30 bytes for transfer pricing.

### From `spotlab_core::env`

**Key families** (registered):

- `envgen` sub-streams `key_hash(B_p, ["regime"|"arrival"])` with sequential counters;
- `["sev", U(n)]` and `["shock_sev", U(j)]` per event;
- pseudo-pools `"@shared_regime"` and `"@market"` (no `|`, so they cannot collide with a PoolKey);
- `shock_id = key_hash(rep_seed, ["ev","@market",U(j)])`;
- `["victim_round", pool, U(event_id)]`, for stochastic rounding when `CountVictim` handles fraction events;
- `["unavail", pool, U(event_id)]`.

**Semantics:**

- `r_k` is per simulated second.
- A shock cluster is the connected component of (same `shock_id` ∪ same timestamp).
- The severity floor applies to the regime **mean**; means below 0.01 are rejected.
- Market process: h_M defaults to the largest spot-pool h, with the same shape as the pools. `Rho::Max` sets ρ_p = min(1, h_p/h_M).
- **Windowed availability:**
  - Windows end at t_s + nominal lead + d. They start at t_s (`availability_window_start = "event"`, default: launches during the notice are refused) or at t_s + nominal lead (`"kill"`); the manifest records it in `components.availability.window_start`.
  - Every event opens a window, even one that hits no instance of ours.
  - `cap_to` refuses launches when live ≥ cap.
- **EventConditioned** emits one `count` event per pool of the composition, sharing the `ec` id.
- **`reference_stats`:**
  - Replacements due at or before an event are applied before it.
  - `realized_h` is per live instance-day.
  - No burn-in is removed.
- `.jsonl.zst` trace files are not yet supported by `TraceReplay` (plain JSONL only).

### From the admission investigation

- vLLM ≥ 0.19 (including the pinned 0.32.0) admits waiting and preempted requests only if their **whole known sequence** fits (`scheduler_reserve_full_isl = True`). AISim ports this rule.
- IL now defaults to `[scheduler] admission = "full_sequence"`. `first_chunk` models vLLM ≤ 0.18.

## 9. Changes from v2 (round 2)

- **Session form:** `block_ids` added (fixes false hits across split parts); per-pred `gap_s`; normative `aisim-agentx-v1` adapter rules with a fixture test; `ext_leaf_block` defined; replay of the session form defined.
- **Ctx:** dispatch order and recursion, buffer ownership rules, launch slot and attempt semantics.
- **Environment:** trace time-shift under alternative leads; `cap_to` excludes noticed instances.
- **Seeds:** `rep_seed` plumbing and the full key-family registry; splice semantics.
- **Billing:** sign convention and categories; `refund_age_at_kill`.
- **Statistics:** `reference_stats`; `h_rec_s`.
- **Artifacts:** literal `summary.json` skeleton with fixed histogram buckets.
- **Experiment spec:** fixes (valid TOML, `t_end` auto, id subsets, calibrate, `headline_cells`, structured reduction rules, replay op, notice override, optional sections, `[timing]` pins).
- **Serde and ownership:** fixes (no serde on trait objects; `Arc` provider parts; `FailKind` reasons; canonical string forms).
- **Validation:** spec §6.6; request-form ids are line indices; tie-break by line order.
- **Freeze status** table added.

## 10. Changes from v1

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
