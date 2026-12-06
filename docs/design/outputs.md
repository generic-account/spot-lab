# Run outputs v1: record once, analyse many times (design, rev. 2)

Status (2026-12-06): **implemented** (outputs.v1 at `minimal`, `standard` and `full`; outputs.v2 for configured PP roles; per-pass tables with `--passes`). Code: `spotlab/src/driver/{observe,outputs,passes}.rs`, `tools/planner/outputs.py`, `analysis/outputs.py`. This document is the rationale, still at rev. 2 and not revised for what shipped.
- **Interfaces are frozen in `docs/schemas.md` §6.7** (source of truth: `tools/common/outputs_schema.py`); where this rationale doc and §6.7 differ, §6.7 wins (e.g. `ts_fleet.committed_tokens`, cost attribution `final_bill_split.v1`, no `rec_arrival_s`, the exact `outputs.json` keys).
- **Rev. 2** answers the adversarial review of `c7dba36`. The responses are in Appendix A.
- It also folds in the F1 research brief ("Data flexibility"; recommendations 3, 4 and 7).

Owner requirement: "run sweeps once and extract a ton from them". Every run stores enough intermediate data that later analyses need no re-run.

Reads with: `docs/schemas.md` §6, `arch.md` §8.2 / §10.2, `spotlab/src/driver/{mod,record,buffer}.rs`, `src/kv_cache/flows.rs`, `tools/planner/runner.py`, `analysis/ff_rebill.py`, `docs/burst.md`.

## 0. Decisions at a glance

| # | Decision |
|---|---|
| D1 | One knob, the **output level** `minimal` / `standard` / `full`. A new binary defaults to `standard`. |
| D2 | The level is a **`spotlab-run --outputs` CLI flag**, never a `run.toml` or spec key. No id (`run_id`, `planner_key`, `candidate_key`, `env_id`), `spec_hash` or `sizing.json` pin changes. The runner passes the flag **only when asked**, so old pinned binaries keep working (§6). |
| D3 | New tables are **Parquet** (zstd 3), written from Rust with `parquet` / `arrow-array` 59. Both are already in `Cargo.lock` via `aisim-core`, so there are no new crates. Encodings are valid per type (§3). |
| D4 | `standard` writes six Parquet tables: `requests`, `sessions` (closed loop only), `ts_fleet`, `ts_role`, `ts_replica` (10 s) and `actions`. Every schema is frozen in §2 before implementation starts. |
| D5 | `summary.json` gains cheap, exact, level-independent aggregates at **every** level (§2.6). They answer most of the brief's "cannot" list even without per-request files: `slo_fail` (joint TTFT / TPOT / gap fail flags per SLO), `hist_by` (by input-length bucket and by recovery path) and `occupancy` (time-weighted batch, KV and queue histograms). |
| D6 | The recorder is a **write-only observer**. It is sampled lazily in the clock loop, after `should_stop`, and adds no queued events. It uses one read-only IL patch (17), whose NIC accounting computes undrained transfers *without* mutating `Flows` (§8). |
| D7 | **`instance_events.jsonl` drops `pool_event` rows for pools that no instance of the run ever used**: about −99% of ~0.65 MB/run. Ids are unaffected: the file is not hashed. `summary.per_pool.pool_events` is unchanged. Comparisons with older runs apply the same pure filter (§2.5). |
| D8 | **Determinism:** golden traces and core artifacts are captured from `main` *before* the change. The new build must reproduce them; the documented additions are listed in §8. Across levels, everything but the output files is byte-identical. |
| D9 | `merge-runs` compares a semantic **core set** and keeps the higher level; it hard-links instead of copying. `backfill-outputs` re-executes old runs and accepts the result only if the core set reproduces (§6, §9). |
| D10 | `analysis/outputs.py` provides lazy pyarrow loaders over the run dirs in place, with `outputs_index.parquet` per sweep. `ff_rebill` siblings map to their representative's files (§7). |

## 1. Findings that constrain the design

- **Ids.**
  - `run_id = id_of(canonical_json(run.toml))`, and `planner_key = id_of(cfg)` hashes the same dict, including `runs.artifacts` (`plan/run_config.py:277`).
  - F1/F2 specs set `artifacts = {requests="none", flows="none"}`, so that table must stay byte-identical.
  - `sizing.json` pins the spec hash and the `spotlab-run` sha256 (`BinaryMismatch`).
- **Binary changes show in the manifest.** `manifest.json` embeds `commits.spotlab` and `il_patches`, so any binary change alters it.
- **Relocated runs.** For these, the runner rewrites `manifest.json` with Python `json.dumps` (`runner.py:313`).
- **merge-runs** byte-compares every non-volatile file and copies with `shutil.copytree`.
- **Today's request path is expensive.** One 168k-request, 14 h run (`data/runs/first-eviction-v2/regime-h10-drain-streaming-notice`):
  - 10.7 MB `jsonl.zst`;
  - 0.80 GB peak RSS, against ~0.30 GB without artifacts;
  - 3.0 s `json.loads`;
  - `pyarrow.json` fails on the `recovery` list.
- **IL already knows the per-request phase times.** `RequestTiming` carries `prefill_done_time`, `handoff_done_time`, `decode_cached_tokens` and `num_preemptions`, but the driver discards them.
- **IterationInfo timing.** It is emitted at pass *start* (`start_time = now`). Passes killed mid-flight are rolled back by IL after the driver has seen them.
- **NIC accounting is lazy.** `Flows::advance` has a fast path that does not drain, so `class_stats.nic_seconds` lags until the next drain.
- **Rank ids.** Under DP-attention, `RequestTiming.worker` is the serving *rank's* id, but `worker_inst` maps leaders only.

## 2. What is recorded

### 2.1 Levels

| File | minimal | standard (default) | full |
|---|:-:|:-:|:-:|
| `summary.json` (+ `slo_fail`, `hist_by`, `occupancy`, `router`), `instances.jsonl`, `instance_events.jsonl` (filtered), `manifest.json`, `timing.json`, `outputs.json` | ✓ | ✓ | ✓ |
| `actions.parquet` | ✓ | ✓ | ✓ |
| `ts_fleet.parquet`, `ts_role.parquet` | 60 s | 10 s | 1 s |
| `ts_replica.parquet` | – | 10 s | 10 s |
| `requests.parquet`; `sessions.parquet` (closed loop) | – | ✓ | ✓ |
| `flows.parquet` | – | – | ✓ |

Legacy `[runs].artifacts = "full"` still writes today's `*.jsonl.zst`, which validation and F3 use. It is orthogonal to the level. Don't change it in existing specs: that changes ids.

**Types** use these conventions:
- `T?` = nullable;
- durations are `float32` seconds;
- absolute times are `float64` seconds of sim time;
- `dict` = dictionary-encoded string.

### 2.2 `requests.parquet` (`requests.v3`): one row per logical request

Rows are sorted by (`copy`, `req_id`).

**Identity and workload join:**

| Column | Type | Source / definition | Enables |
|---|---|---|---|
| `copy` | u32 | copy / draw index of `RequestId` | Splice / session-draw identity |
| `req_id` | string | file request id (`"00011812"`, or a session-form id such as `"7f3a:0:0"`) | Join to the workload line: prompt length, blocks, adapter fields |
| `unit` | dict? | file unit id (sessions; null for open loop) | Join to `sessions.parquet`; session SLOs |
| `thread`, `model` | dict? | | Main-thread-only session SLO (schemas §1.3); per-model shares |
| `streaming` | bool | | |
| `class` | dict? | optional workload `class` / `tenant` (null until an adapter emits one) | Per-class breakdowns |

**Outcome:**

| Column | Type | Source / definition | Enables |
|---|---|---|---|
| `release_s` | f64 | `release_t` | Time-resolved analyses: around evictions, queueing over time |
| `rec_arrival_s` | f64? | recorded arrival (sessions; null for open loop, where it equals `release_s`) | Session pacing |
| `counted` | bool | | Window semantics |
| `status` | dict | `completed` / `timed_out` / `censored` / `dropped` / `rejected` | Miss reasons |
| `final_s` | f32? | `final_t − release`, non-completed only | When a miss gave up or was censored |
| `attempts` | u16 | submissions, including notice re-routes | Recovery cost |
| `input_tokens`, `output_tokens`, `delivered_tokens` | u32 | target and delivered output | Goodput, $/token by length, unfinished work |
| `cached_tokens` | list<u32> | `cached_per_attempt`: **completed or failed attempts only** (re-routed, timed-out and censored attempts push nothing) | Prefix-hit rate, recompute waste |
| `decode_cached_tokens` | u32? | `RequestTiming` (P/D) | Decoder prefix reuse |
| `ttft_s`, `tpot_s`, `max_gap_s`, `e2e_s` | f32? | `metrics()` | Recompute any SLO; per-user tokens/s = 1 / `tpot_s` |
| `stall_count` | u16? | patch 11 | |
| `num_preemptions` | u16? | `RequestTiming.num_preemptions` (completions) | Separates KV-pressure stalls from recovery stalls |

**Timing split** (all offsets from `release`; LReq fields are new and always tracked):

| Column | Type | Source / definition | Enables |
|---|---|---|---|
| `buffer_s` | f32 | `first_submit_t − release` | Driver outage buffering (gate closed), even with `attempts = 1` |
| `lost_s` | f32 | `last_submit_t − first_submit_t` | Time lost to earlier attempts |
| `first_sched_s` | f32? | `first_sched_t`: first prefill pass start, write-once ever | Attempt-1 queue wait |
| `sched_s` | f32? | `last_sched_t`: first prefill pass start of the *final* attempt, write-once per attempt (cleared on resubmit / re-route; KV-preemption recomputes don't overwrite) | Final-attempt queue = `sched_s − lost_s − buffer_s` |
| `prefill_done_s`, `handoff_done_s` | f32? | `RequestTiming` (completions; equal to each other when aggregated) | Prefill vs hand-off vs decode split (P/D) |

**Serving location:**

| Column | Type | Source / definition | Enables |
|---|---|---|---|
| `instance`, `worker` | u32? | final serving replica: **leader** worker id, mapped from any DP rank | Join to `ts_replica`; per-type latency; cost attribution |
| `prefill_instance`, `prefill_worker` | u32? | P/D: the prefill replica (leader) | TTFT vs prefill replica state |

**Recovery and SLO:**

| Column | Type | Source / definition | Enables |
|---|---|---|---|
| `recovery` | list<struct<t_s f64, kind dict, instance u32?>> | recovery marks (almost always empty) | Why a request missed, with times |
| `recovery_path` | dict? | as today | |
| `migration_queue_s`, `migration_pause_s` | f32? | | |
| `migration_bytes` | u64? | sum | Network cost per request |
| `slo_fail_<L>` | u8 | bitmask computed in **f64** at run time: 1 = TTFT, 2 = TPOT, 4 = max gap, 8 = not completed; 0 = met | Exact joint attribution (brief rec. 4); authoritative at boundaries, where f32 recomputation can differ by ~1e-7 relative |

**Not recorded:**
- **Per-request inter-token percentiles.** They need a gap sketch: ~125 MB RSS. Mean TPOT, the max gap, stalls and preemptions are recorded.
- **Per-request decode step counts.** They need a buffer lookup per decode entry per pass, too expensive (§5). Speculative acceptance is observable per replica (`verify_tokens` vs `output_tokens` in `ts_replica`).
- **A turn index.** `unit` plus `release_s` order gives it.

**`sessions.parquet` (`sessions.v2`)** has one row per started session, including the unreleased turns of abandoned sessions:

| Column | Type | Meaning |
|---|---|---|
| `copy`, `unit` | u32, string | |
| `start_s` | f64 | |
| `turns_total`, `turns_released`, `turns_completed` | u16 | |
| `status` | dict | `completed` / `abandoned` / `censored` |
| `makespan_s`, `rec_makespan_s` | f32? | |
| `counted` | bool | |
| `slo_fail_<L>` | u8 | bit 1 = a turn failed, 2 = unreleased turns, 4 = a turn finished after `t_end + T_sess_max` |

**`flows.parquet` (`flows.v2`, full only)** has today's `flows` fields, typed:

| Column | Type |
|---|---|
| `id` | string |
| `class` | dict |
| `src`, `dst` | dict |
| `instance`, `worker`, `src_worker`, `dst_instance` | u32? |
| `copy`, `req_id` | u32?, string? (hand-offs) |
| `bytes`, `bytes_moved` | u64, u64? |
| `start_s`, `end_s` | f64, f64? |
| `cancelled` | bool |
| `outcome` | dict? |
| `via_nics` | bool? |
| `deadline_t` | f64? |
| `deadline_met` | bool? |
| `slack_at_completion`, `slowdown` | f32? |

**Driver additions** (always tracked; only the writer branches on the level):
- `LReq.{first_submit_t, last_submit_t, first_sched_t, last_sched_t, worker, prefill_worker, prefill_done_t, handoff_done_t, decode_cached, num_preemptions}`.
- `sched_t` comes from `IterationInfo.progress` entries with `was_prefill`. Only those entries trigger a buffer lookup, made allocation-free via `impl Borrow<str> for RequestId`.
- A rank → leader map (`Engine::replica_ranks`) fills `worker_inst` for every rank. This also fixes a latent `r.instance = None` for requests served on rank > 0.

### 2.3 Time series: ticks and intervals

- **Boundaries** are the grid `k·Δ` plus explicit **cut points at `t_warm` and `t_end`**. So the costed window is an exact union of intervals, also for event-conditioned runs with off-grid windows.
- **A row** describes the half-open interval `[t_lo, t_hi)`, with columns `t_lo`, `t_hi`, `dt_s` and `in_window` (inside `[t_warm, t_end)`). The last interval ends at `sim_end` and is closed, so it includes events at exactly `sim_end`.
- **Counters** sum events with time in the interval. Iteration work is **split across intervals pro rata** over `[start_time, end_time)`, so `busy_s ≤ dt_s` holds.
- **Gauges** are the state after all events `< t_hi`.
- **Killed passes:** IterationInfo arrives at pass start, so passes later rolled back by a kill are included in `busy_s` / tokens. These columns mean *scheduled work*. Delivered work is `delivered_tokens`.

### 2.4 Time series tables

**`ts_fleet.parquet`**: one row per interval, fleet-wide quantities that have no role.

| Group | Columns | Enables |
|---|---|---|
| Key | `t_lo`, `t_hi` (f64), `dt_s` (f32), `in_window` (bool) | |
| Requests | `arrivals`, `completions`, `failed` (killed or evicted, including `NoWorker`), `timeouts`, `drops`, `rejected` (u32); `delivered_tokens` (u64) | Throughput and goodput over time, at every level |
| SLO by release | `released_counted`, `released_slo_<L>` (u32; computed post-hoc over requests *released* in the interval) | SLO vs time since an eviction, without `requests.parquet` (brief rec. 4) |
| Driver queues (gauge) | `buffered` (Pending + HeldFailed), `pending_resubmit` (u32) | Outage backlog |
| Network | `nic_s_handoff`, `nic_s_rec`, `nic_s_wl`, `nic_s_offload` (f32; Δ of `Flows::class_stats_at(t)`, §8); `bytes_wl`, `bytes_rec` (u64, at flow *completion*) | Contention during recovery |
| Transfer cost | `transfer_usd` (f64, at flow **start**, as in `daily` / `bill`; delivered or aborted migrations at their time) | Exact reconciliation with `bill.transfer` |
| Actions | `notices`, `kills`, `launches`, `mig_begun`, `mig_delivered`, `mig_aborted` (u16) | Event alignment without a join |

**`ts_role.parquet`**: one row per (interval, role): `aggregated`, or `prefill` and `decode`.

| Group | Columns |
|---|---|
| Key | `t_lo`, `t_hi`, `role` (dict) |
| Instances (gauge, u16) | `inst_pending`, `inst_booting` (running, not ready: boot + load + init), `inst_serving`, `inst_standby`, `inst_workers_killed`, and `inst_noticed` (orthogonal: noticed instances in any state) |
| Replicas (gauge, u16) | `replicas_serving`, `replicas_starting`, `replicas_standby` |
| Load (gauge) | `running`, `waiting` (u32; Σ over serving replicas; `running` excludes migration inbound shells, `inbound` counted separately); `kv_util_mean`, `kv_util_max` (f32?; serving replicas only) |
| Work (counter) | `prefill_tokens`, `output_tokens` (Σ `num_output`, all entries, so the first token of every request is included) (u64); `busy_s` (f64) |
| Cost (counter, f64) | `cost_serving_usd`, `cost_idle_usd`, `cost_standby_usd`, `cost_startup_usd`, `cost_noticed_usd`, `cost_refunded_usd` |

The cost columns come from `bill(i, [t_lo, t_hi))` per instance, called only for intervals overlapping the instance's lifetime (Σ lifetimes / Δ calls, ~60k per run). The provider billing stays the pluggable Rust one, with no reimplementation in Python.

**`ts_replica.parquet`**: one row per (interval, replica leader that existed at any time in the interval). A replica that ends mid-interval gets a final row with `state = "ended"` and null gauges, so no counters are lost.

| Column | Type | Kind |
|---|---|---|
| `t_lo`, `t_hi`, `worker`, `instance`, `role` | f64, f64, u32, u32, dict | key |
| `state` | dict | gauge: `starting` / `standby` / `serving` / `noticed` / `draining` / `ended` |
| `running`, `waiting`, `inbound` | u32? | gauge (Σ over DP ranks) |
| `kv_util` | f32? | gauge |
| `iters` | u32 | counter |
| `busy_s` | f32 | counter |
| `batch_mean` | f32? | counter (null when `iters = 0`) |
| `batch_max` | u16? | counter |
| `prefill_tokens`, `output_tokens`, `verify_tokens` | u32 | counter (`verify_tokens` = Σ decode `num_tokens`; with `output_tokens` it gives the realized speculative acceptance) |
| `preemptions` | u16 | counter (Δ `num_preemptions`; the final count of a removed worker comes from `WorkerEvent::Removed.preemptions`, patch 17) |
| `admissions` | u32 | counter (requests whose first prefill pass started here: cold-cache routing after joins) |

**Conservation**, checked by tests:
- Σ `completions` = completed requests.
- Σ `ts_role.output_tokens` ≥ Σ `delivered_tokens`.
- Σ `in_window` cost columns (+ `transfer_usd`) = `summary.bill.total` (relative 1e-9).
- Σ `ts_replica.iters` = passes seen.
- Σ `ts_replica.busy_s` = Σ `iteration_time`.

### 2.5 Events

**`instance_events.jsonl`** keeps its format, with one filter (D7): a `pool_event` row is written only if its pool is the pool of at least one instance of this run, at any time.
- Every row referenced by `cause_event_id` is kept, because a referenced event's pool hosts its victim.
- `summary.per_pool.pool_events` still counts all events.
- The filter is a pure function of (`instances.jsonl`, unfiltered rows). `backfill-outputs` and `merge-runs` therefore apply it to older files before comparing.
- **Identity implications:** none for ids, since the file is not hashed. It *is* a core-artifact change between binaries, which the semantic comparison (§6) handles explicitly.
- **What is lost:** environment events in pools the run never used. They are reproducible from the environment seed (`spotlab-refstats`) and cannot affect the run.

**`actions.parquet` (`actions.v1`):**

| Column | Type |
|---|---|
| `t_s` | f64 |
| `kind` | dict |
| `instance`, `dst_instance`, `worker` | u32? |
| `copy`, `req_id` | u32?, string? |
| `mig_id`, `event_id` | u64? |
| `bytes` | u64? |
| `reason`, `policy`, `action` | dict? |

**Kinds and call sites:**

| Kind | Call site |
|---|---|
| `mig_begin`, `mig_frozen`, `mig_delivered`, `mig_aborted` | `absorb_migration` |
| `mig_refused` | `apply_migrate`, where refusals are created |
| `evict_request` | `Ctx::evict` |
| `reroute` | notice re-route |
| `resubmit` | resubmission |
| `policy_action` | one per `ctx::Action` applied in `dispatch`, with `event_id` from `cause_of(subject)` |

### 2.6 `summary.json` additions (every level; sparse histograms)

```json
"slo_fail": { "<L>": { "met": 0, "ttft": 0, "tpot": 0, "gap": 0, "ttft+tpot": 0, "ttft+gap": 0,
                       "tpot+gap": 0, "all3": 0, "not_completed": 0 } },
"hist_by": {
  "input_tokens": { "edges": [0, 1024, 4096, 16384, 65536, 131072, 262144, null],
                    "<lo>-<hi>": { "n_counted": 0, "n_completed": 0, "slo_fail": {…as above…},
                                   "ttft": {"i": [], "c": []}, "tpot": {…}, "max_gap": {…}, "e2e": {…} } },
  "recovery_path": { "none": {…}, "in_place": {…}, "migrated": {…}, "recomputed_at_notice": {…},
                     "recomputed_at_kill": {…}, "evicted_prefill": {…} } },
"occupancy": { "batch_size": { "edges": [0,1,2,4,8,16,32,64,128,256,512,1024,null], "busy_s": [] },
               "running":  { "edges": […], "replica_s": [] }, "waiting": {…}, "kv_util": { "edges": [0,0.1,…,1.0], "replica_s": [] } },
"router": { …IL RouterStats, if exposed read-only… }
```

- **Counting:** counted requests only (`slo_fail` counts counted units).
- **Joint flags:** `slo_fail` gives the exact joint TTFT/TPOT/gap attribution (brief rec. 4).
- **`occupancy` weighting:** `batch_size` is weighted by pass time; `running`, `waiting` and `kv_util` are integrated at every engine step, weighted by the time each serving replica spent in a bucket. This gives exact concurrency and KV distributions (brief "cannot" list; per-replica imbalance comes from `ts_replica`).
- **Size:** ≈ 20 KB of JSON per run (sparse), about 70 MB per 3.6k-run sweep.

### 2.7 `outputs.json`

```json
{ "schema": "outputs.v1", "level": "standard", "dt_s": { "fleet": 10.0, "role": 10.0, "replica": 10.0 },
  "files": { "requests.parquet": { "rows": 0, "bytes": 0, "schema": "requests.v3" }, … },
  "instance_events_filter": "used_pools.v1", "spotlab": "<sha>", "backfilled_from": null }
```

`backfilled_from` holds `{ old_spotlab, new_spotlab }` when backfilled (no timestamp: outputs.json stays byte-deterministic).

## 3. Format

**Parquet, zstd level 3, from Rust.** `spotlab/Cargo.toml` gains `parquet = { version = "59", default-features = false, features = ["arrow", "zstd"] }`, `arrow-array = "59"` and `arrow-schema = "59"`. Their lock entries exist (the gate is "`Cargo.lock` adds no `[[package]]`"), and `--no-default-features` still builds.

**Writer properties:**
- 64k-row groups;
- statistics on;
- dictionary encoding for `dict` columns;
- `DELTA_BINARY_PACKED` **only for integer columns** (`copy`, counters);
- `BYTE_STREAM_SPLIT` for f32/f64 columns (`t_lo`, `release_s`, latencies), falling back to `PLAIN` if it compresses worse in the WP-R spike;
- no wall-time metadata, so the bytes are deterministic.

**Measured** on the 168k-request run above, by re-encoding its JSON with pyarrow:

| Encoding | Bytes | B/req | Python load |
|---|---:|---:|---:|
| `requests.jsonl.zst` (today) | 10.7 MB | 64 | 3.0 s |
| Parquet zstd3, 15 columns, f64 latencies | 5.2 MB | 31 | – |
| **Parquet zstd3, f32 latencies** | **3.4 MB** | **20** | **0.04 s** |

jsonl.zst is rejected: it is about 3× larger, about 75× slower to load, and doesn't load in `pyarrow.json`.

## 4. Size budget

Per run: 147k requests, 13 h horizon (~15 h simulated), 6–12 replicas (pilot fleets).

| Item | Estimate | Basis |
|---|---:|---|
| `requests.parquet` | 4.5–5.5 MB | 20 B/row measured, + ~10–14 B/row: `sched_s`/`first_sched_s` (~7), `output_tokens` (2), `worker`/`instance` (~1), `req_id` string (~2, sorted), cached list (~1), `slo_fail_<L>` u8 (~0.3 each); `buffer_s`/`lost_s`/P/D columns are mostly 0/null (~0.5) |
| `ts_replica` (10 s) | 0.5–1.5 MB | 5.4k intervals × 6–25 replicas × ~10 B |
| `ts_fleet` + `ts_role` (10 s) | 0.3 MB | |
| `actions`, `outputs.json` | < 0.1 MB | |
| `summary.json` (with additions) | ~0.04 MB | |
| `instance_events.jsonl` | 0.65 → ~0.01 MB | filter (D7) |
| **standard, per run** | **≈ 5.5–7.5 MB** | |
| minimal, per run | ≈ 0.15 MB | |
| full, per run | ≈ 11–15 MB | |

**Per 3.6k-run sweep:**
- **standard ≈ 20–27 GB** (≤ 28% of the 95 GB free);
- minimal ≈ 0.5 GB (below today's ~2.4 GB, thanks to the filter);
- full ≈ 40–55 GB (targeted use only).

**`merge-runs`** hard-links (`os.link`, falling back to a copy across filesystems), so a merge no longer doubles the disk use.

**Fallbacks if a sweep is larger** (pre-declared, never outcome-based):
- `--outputs-at headline=standard,other=minimal` (from plan meta `headline_cell`);
- or a keyed-hash request sample (Q2).

`summary.json` aggregates stay exact either way.

**Burst:** a ~150-run shard returns ~1 GB, and `burst collect --outputs` moves the sweep once.

**RSS:** columns are built straight from `LReq` (~15 MB transient), plus series accumulators (~8 MB), against +0.5 GB for today's JSON path.

## 5. Performance

**Per run** (~200 s wall, ~1.5M passes at 10 replicas):

| Source | Cost |
|---|---|
| Per-pass accumulators and occupancy integration (no lookups; pro-rata split at tick boundaries) | 0.2–0.4 s |
| `sched_t` / `admissions`: prefill-entry lookups, allocation-free | ~10⁶ × ~50 ns ≈ 0.05 s |
| Ticks: gauges + `class_stats_at` | < 0.1 s |
| Post-hoc cost buckets: ~60k `bill()` calls | < 0.1 s |
| Parquet encode | 0.2–0.4 s |

Expected **< 1 s, i.e. < 0.5%**. The target is < 5%.

**How to measure:**
- `timing.json` gains `outputs_write_s`. It is volatile and excluded from comparisons.
- `tools/bench/outputs_overhead.py`: 3 run.tomls from the F1/F2 v3 plan (smallest fleet, largest fleet, a migrating policy), `t_end` cut to 2 sim-h, 5 alternating runs at `minimal` / `standard`, one idle burst worker.
- **Accept:** median `wall_s` ratio ≤ 1.05, and peak RSS ≤ +50 MB *versus the pre-change binary* (the golden build, §10 G0).

## 6. Identity and plumbing

**`spotlab-run [--mode run] [--outputs minimal|standard|full] <run.toml> <out_dir>`**
- Without the flag, a new binary uses `standard`.
- `--outputs` with `--mode ff` is an error. The FROZEN validation path (`spotlab/src/ff.rs`) is untouched.
- `run.toml`, and therefore every id, is unchanged.

**Runner, `run` and `size`:**
- `RunnerOptions.outputs: Optional[str] = None`. The flag is passed **only if set**, so pinned old binaries and the test fakes (`PATHS_FAKE`, `fake_bin`) keep working.
- The index entry records `outputs_level` (read back from `outputs.json`, `legacy` if absent). The key is volatile for comparison.
- `is_done` ignores the level: raising the level is `backfill-outputs`.
- `size` takes the same flag, because its probes become main-plan runs.

**Core-set comparison** (`merge-runs`, `backfill-outputs`, tests): same `Path`s, compared semantically:

| File | Comparison |
|---|---|
| `run.toml`, `provider.toml` (if present), `instances.jsonl`, legacy `*.jsonl.zst` | bytes |
| `instance_events.jsonl` | bytes after the D7 filter on both sides |
| `summary.json` | parsed JSON, minus the outputs-v1 keys (`slo_fail`, `hist_by`, `occupancy`, `router`) when one side is `legacy` |
| `manifest.json` | parsed, minus `relocated`; also minus `commits` and `il_patches` when the two sides' `spotlab` shas differ |

Output files are compared by bytes only if the levels are equal. Any file that is neither core, nor listed in `outputs.json.files`, nor volatile is a conflict.

**`merge-runs`:**
- On a duplicate key, the core set must match, and the higher level wins: its `(entry, artifacts, src)` is taken and `outputs_level` updated.
- Mixing a `legacy` shard and an outputs-v1 shard is allowed under the same rule. Their core sets match only if the binaries agree on simulation, which is the right test.
- Hard-links, as in §4.

**`ff_rebill` siblings** have no run dir: they are keyed `<rep>+rebill:<sib>`, with the same `provider.toml` and a different spot/standby mix.
- `runs_table` gives them `source_run_id` = the representative's `run_id`. Requests and replica series are shared by construction.
- Sibling **cost series** are rescaled per role and per bill category from `ts_role.cost_*` with `ff_rebill.price_sums` (active vs standby separately), mirroring the scalar re-bill.

## 7. Analysis: `analysis/outputs.py`

```python
runs_table(runs_dir, plan_dir=None) -> pd.DataFrame
    # one row per planner key: run_id | source_run_id, candidate_key, mode, rep, split, axes…,
    # level, files (index.jsonl + manifest + outputs.json; ff_rebill siblings expanded)
requests_dataset(runs_dir, run_ids=None) -> pyarrow.dataset.Dataset  # in place, run_id from the path
load_requests(runs_dir, run_ids=None, columns=None, filter=None) -> pd.DataFrame
load_sessions(...), load_timeseries(runs_dir, scope="fleet"|"role"|"replica", ...)
load_events(runs_dir, run_ids=None, kinds=None)   # instance_events.jsonl ∪ actions.parquet
load_instances(runs_dir, run_ids=None)
recompute_slo(req, a_s, b_s_per_tok, tpot_max_s, g_s) -> pd.DataFrame  # bitmask as slo_fail
miss_reason(req, L) -> pd.Series
    # status (timed_out|dropped|censored|rejected) > recovered:<path> > the failing terms (bitmask);
    # TTFT misses further split by the largest of buffer_s, lost_s, queue, prefill, hand-off
event_aligned(ts, events, kind="kill", window=(-300, 900)) -> pd.DataFrame
frontier_points(req, ts_role, gpus) -> pd.DataFrame   # per-user tok/s vs tok/s per GPU
```

- `python -m analysis outputs index RUNS_DIR` writes `outputs_index.parquet`: files, row counts and Parquet footer statistics, so 3.6k files open in seconds.
- Optional `outputs compact` writes a hive-partitioned copy for heavy scans.
- **Legacy runs** (no `outputs.json`): `level = "legacy"`. `load_requests` converts an existing `requests.jsonl.zst` with an explicit schema, and otherwise skips the run with a warning.
- These are read-only loaders, in the spirit of `load_ledger`. The S5 sweep API stays deferred.

## 8. Determinism

**Observer discipline:**
- The observer is written only from `&`-borrows and the `StepOutcome` already in hand. Nothing in the simulation reads it.
- It has no RNG and enqueues no events or timers.

**Clock-loop hook** (`Driver::run`):

```rust
if self.should_stop(t_next) { break; }
while self.obs.next_boundary() <= t_next { self.obs.close_interval(&*self, b); }  // b = k·Δ or a cut point
```

- Boundaries are computed as `k as f64 * dt` (no accumulation), merged with `t_warm` and `t_end`.
- After the loop, intervals are closed up to `sim_end`, inclusive.
- Requests released at `≥ t_end + max_tail` never occur, by the stop rule.

**IL patch 17** (read-only):
- `Engine::worker_gauges(&self) -> Vec<WorkerGauge { leader, pool, running, waiting, inbound, kv_used_blocks, kv_total_blocks, preemptions }>`, summed over DP ranks.
- `Engine::flow_class_stats_at(&self, t) -> [ClassStats; N]`: `Flows::class_stats` plus the `[last_update, t]` contribution `rate · dt / capacity` of every in-flight transfer, computed **without** mutating `Flows`. This is valid because `rates_dirty == false` between steps (`pump_flows` / `rearm_flows`). Debug-assert it, and fall back to "as of the last drain" if it is ever dirty.
- `WorkerEvent::Removed` gains `preemptions: u64` (final count); this is additive.
- `Engine::router_stats(&self)`, if not already public.

*As implemented (WP IL; tests `patch17_*` in `src/simulation/spotlab_tests.rs` and `src/kv_cache/flows.rs`):*

```rust
// inference_lab::simulation (re-exported)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerGauge {
    pub leader: WorkerId, pub pool: PoolId,
    pub running: u32, pub waiting: u32, pub inbound: u32,
    pub kv_used_blocks: u64, pub kv_total_blocks: u64,
    pub preemptions: u64,
}
impl Engine {
    pub fn worker_gauges(&self) -> Vec<WorkerGauge>;
    pub fn flow_class_stats_at(&self, t: f64) -> [ClassStats; FlowClass::COUNT]; // indexed by FlowClass::idx
}
impl Flows { pub fn class_stats_at(&self, t: f64) -> [ClassStats; FlowClass::COUNT]; }
WorkerEvent::Removed { pool: PoolId, worker: WorkerId, killed: bool, preemptions: u64 }
```

- `worker_gauges`: one entry per live replica (starting, active or draining), by pool, then in the order added (as `pool_members`); a removed replica has none. Counts are sums over DP ranks: `running` = `num_running` (inbound migration shells excluded), `waiting` = `num_waiting` (queued plus those waiting on a tier transfer or storage read), `inbound` = `num_inbound`, `kv_used_blocks` = total − free HBM blocks (Σ used / Σ total = `kv_cache_util`), `preemptions` = `num_preemptions`. P/D requests parked on a hand-off are on no replica.
- **Deviation, `flow_class_stats_at`:** no debug-assert and no "as of the last drain" fallback. Rates *can* be stale between steps: `kill_worker` (and other between-step calls that abandon transfers) leave them dirty until the next step's pump. In that case the drain to `t` runs on a scratch clone of `Flows`, which gives the exact value the next drain would produce and leaves the engine untouched. Otherwise the in-flight contribution is computed analytically with `drain_to`'s arithmetic and order, so it equals `class_stats` bit for bit at a drain. `t` before the flows' last advance returns the stored accounting. Completions are not anticipated, so `t` is meaningful up to the next event. The return type is the bare array of §8, not `flow_class_stats`' `(FlowClass, ClassStats)` pairs.
- `Removed.preemptions`: Σ over the replica's ranks, read in `remove_worker` before the ranks are dropped; for a kill it rides on the internal `WorkerKilled` event. Existing `Removed { .. }` patterns are unaffected; exhaustive literals gain the field.
- `router_stats(&self) -> &RouterStats` (entry pool), `pool_router_stats()` and `decode_router_stats()` were already public: unchanged.

**Tests:**

| Test | What it checks |
|---|---|
| G-golden | **Before** WP-R lands, a golden capture on `main`. For each fixture: `Replay`, `drain`, `migrate_all` (stop_and_copy, two_phase), `jit_hybrid`, P/D hand-off, closed-loop sessions, DP-attention, speculative decoding, KV preemption (small KV), and `event_conditioned` (if a cheap fixture exists, else a scripted pair). It stores `trace`, `summary.json`, `instances.jsonl`, `instance_events.jsonl`, legacy requests/sessions/flows JSON and `manifest.json` (minus `commits`) under `spotlab/tests/golden/`. The new build must reproduce them, with the documented differences only: added summary keys, filtered `instance_events`, `il_patches += "17"`, and rank-mapped `instance` in legacy requests JSON where it was `null` (a bug fix, enumerated). |
| `outputs_level_invariance` | At `minimal`, `standard` and `full`, the trace, all core files, `manifest.json` and `actions.parquet` are byte-equal. |
| `outputs_deterministic` | Two `standard` runs give byte-identical Parquet. |
| `ts_conservation` | §2.4 invariants, including an event-conditioned window and a kill mid-pass. |
| `patch17_pure` | IL unit test: interleaving `worker_gauges` / `flow_class_stats_at` calls between steps leaves every `StepOutcome` unchanged. Also `class_stats_at(t)` at a drain equals `class_stats`. |
| `requests_parquet_matches_json` | Columns equal the legacy JSON after the f32 cast. `slo_fail == 0` iff `slo_ok`. |
| End-to-end (`tools/tests`) | `bin/spotlab-run` with and without `--outputs` on a smoke run config. The runner with an old-style fake binary still works. `merge-runs`: level upgrade, legacy vs v1, an unknown extra file fails. `backfill-outputs` on a fixture. |

## 9. Migration: old runs and F1/F2 v3

**Old runs** load as `legacy` (§7). Their `summary.json` lacks the new keys, and readers ignore missing optional keys.

**F1/F2 v3** (old binary, `requests = "none"`):
- **Can answer:** SLO q for the pre-registered SLOs; marginal quantiles; the exact TPOT-miss share (constant bound); costs and bill items per instance; the instance lifecycle and recovery from `instance_events`; migration and recovery-path counts; Little's-law mean concurrency; an approximate Epoch frontier.
- **Cannot answer:** non-registered SLOs; exact TTFT/TPOT attribution; anything by prompt length; anything over time or around evictions; concurrency and KV distributions; per-replica imbalance.

**`python -m tools.planner backfill-outputs RUNS_DIR --plan PLAN_DIR --bin NEW --outputs standard [--keys …|--select headline|--select regret-pairs]`:**
1. `--plan` (or `--root` / `--data-root`) supplies relocation exactly as `run` does.
2. Each selected run's `run.toml` is re-executed into a scratch dir.
3. The core set is compared (§6). On a match, the run dir receives:
   - the output files and `outputs.json` (with `backfilled_from`);
   - the new `summary.json`, which is the old one plus the outputs-v1 keys, already verified equal on the old keys;
   - the filtered `instance_events.jsonl`.

   The original `manifest.json` is **kept** (its commits record the producing binary), and `index.jsonl` is unchanged.
4. On a mismatch, nothing changes and the run is reported. This means the newer binary simulates differently, which is worth knowing in itself.

Backfill never plans or ranks, which is why bypassing the `sizing.json` binary pin is sound. It costs the original CPU (≈ 2.5 min per run), so select: the c_A/c_F pairs and the headline cells (brief rec. 3, at full fidelity instead of a 5% sample).

**Recommendation:** don't interrupt F1/F2 v3. After G3 (§10), pilot-backfill 3 runs, then the regret pairs. All later sweeps use `standard`.

## 10. Implementation plan

Each work package runs in its own worktree (AGENTS.md), with review on a different model than implementation. Full test suites run **only** on Colab via `burst` (`docs/burst.md`). Local checks are limited to the named single tests.

| WP | Scope | Depends on | Interface it provides | Local check | Est. |
|---|---|---|---|---|---|
| **S** (schemas) | Move §2's tables into `docs/schemas.md` §6.7: `requests.v3`, `sessions.v2`, `flows.v2`, `ts_*.v1`, `actions.v1`, `outputs.v1`, summary additions, filter `used_pools.v1`. Add `analysis/tests/fixtures/outputs_v1/` (a tiny synthetic run dir written by pyarrow from the frozen schemas). | this doc | Frozen schemas + fixture | – | 0.2 d |
| **G** (golden) | On current `main`: the fixtures of §8 in a `golden_capture` test (`#[ignore]`, run once) writing `spotlab/tests/golden/*`. Commit the goldens and the pre-change binary sha. | – | Golden files | 1 capture run | 0.2 d |
| **IL** (patch 17) | `worker_gauges`, `flow_class_stats_at`, `Removed.preemptions`, `router_stats`; `patch17_pure` | – | The Rust signatures in §8 | `cargo test -p inference-lab patch17` | 0.3 d |
| **R** (driver/record) | `Observer` + hook; LReq fields; rank → leader map; `Borrow<str>`; actions; summary additions; `instance_events` filter; Parquet writers; `outputs.json`; `--outputs`; `outputs_write_s`; tests from §8 except end-to-end | S; IL signatures (stub until IL merges) | Binary flag + files per S | `cargo test -p spotlab outputs_ golden` | 0.8 d |
| **P** (planner) | `--outputs` passthrough (optional); `outputs_level`; core-set comparison + D7 filter in Python; `merge-runs` level upgrade + hard-links; `backfill-outputs` | S (`outputs.json`, filter) | CLI | `pytest tools/tests/test_outputs_planner.py` (+ `tools/tests/test_burst.py tools/tests/test_runner.py -k "outputs or merge"`) | 0.4 d |
| **A** (analysis) | `analysis/outputs.py`, `outputs index` / `compact`, legacy converter, `ff_rebill` sibling mapping and cost rescale | S fixture | Loader API (§7) | `pytest analysis/tests/test_outputs.py` | 0.4 d |
| **B** (bench + docs) | `tools/bench/outputs_overhead.py`; arch §11.2 patch 17; `docs/burst.md` (`--outputs`, backfill); HANDOFF | R, P | – | – | 0.2 d |

**Parallelism.** S and G go first. They are both small and run concurrently in two worktrees. Then **IL, R, P and A run in four parallel worktrees**:
- R codes against the IL signatures (stub `impl` behind `cfg(test)` until IL merges);
- P and A code against the S fixture, never a real binary.

B follows the R merge.

**Gates:**

| Gate | When | Content |
|---|---|---|
| G0 | before the parallel phase | Adversarial review of S. G merged, with goldens from `main`. |
| G1 | per WP, before merge | The local check above, plus a reviewer on a different model. R and IL are reviewed together for purity: no observer read feeds the simulation. Symlink check per AGENTS.md. |
| G2 | after integration of IL → R → P → A on one branch | **Colab full suites** (`burst run -- bash tools/burst/task.sh test`, Rust + Python) and the golden/determinism tests. Rebuild `bin/` before the Python end-to-end tests. |
| G3 | after G2 | Independent semantic-merge review of the integrated batch, then the B overhead bench on burst: accept at ≤ 1.05× wall and ≤ +50 MB RSS. |
| G4 | after G3 | `backfill-outputs` pilot on 3 F1/F2 v3 runs on burst: the core set reproduces (or the differences are explained), and the loaders run the brief's "cannot" analyses on them. |

Critical path: S → R → G2 → G3 ≈ 2 days of agent time. IL, P and A fit inside R's window.

## 11. Open questions (recommended default first)

1. **Where the level lives.** *CLI flags only.* A spec key would change `spec_hash`, so it is acceptable in new specs only.
2. **Request sampling.** *None.* Optional `--requests-sample f` keeps rows with `key_hash(seed_base, ["outputs", copy, req_id]) < f`. The summary aggregates stay exact.
3. **Per-request ITL percentiles.** *Not recorded.* Optionally record counts of gaps over 2–3 fixed thresholds (u16 each).
4. **Series Δ.** *10 s at standard* (12 points per 120 s notice), 60 s at minimal, 1 s at full.
5. **`instance_events` filter scope.** *Used pools only.* The stricter filter, "pools with an exposed instance at the event", saves little more and cannot be reproduced from artifacts, so backfill could not compare.
6. **`burst collect` volume.** *Collect everything* (~25 GB). If slow, ask the `agent-hub` session for a pattern filter; don't patch burst.
7. **Pruning.** *Keep everything through Dec 11.* `analysis outputs prune --keep minimal --except headline` later, since summary aggregates and the series keep the aggregate questions answerable.

## Appendix A. Review responses (Gemini Neon review of `c7dba36`)

Accepted findings are fixed in the sections cited. The second table lists rejected or partly rejected findings, each with its reason.

| Finding | Response |
|---|---|
| C1 backfill compare | Accepted: semantic core set, manifest kept, `--plan` relocation, defined summary/index effects (§6, §9) |
| C2 lazy NIC stats | Accepted: `flow_class_stats_at` pure accessor (§8) |
| C3 session ids / schemas | Accepted: `copy` u32, `req_id` string, `unit`/`thread`/`model`/`streaming`, frozen `sessions` and `flows` schemas (§2.2) |
| C4 P/D double count | Accepted: `ts_fleet` (fleet-wide) + `ts_role` (per role) (§2.4) |
| C5 window / transfer | Accepted: cut points at `t_warm`/`t_end`, `in_window`, `transfer_usd` at flow start (§2.3–2.4) |
| C6 delta encoding on doubles | Accepted: integers only; `BYTE_STREAM_SPLIT` for floats (§3) |
| C7 flag breaks old binaries | Accepted: passed only when set (§6) |
| M1 tick placement | Accepted: after `should_stop`, closed final interval, `k·Δ` (§8) |
| M2 removed workers | Accepted: observer-held accumulators, `ended` row, `Removed.preemptions` (§2.4) |
| M3 IterationInfo timing | Accepted: pro-rata split, "scheduled work" semantics, `output_tokens` over all entries (§2.3) |
| M4 timing split | Accepted: first/last submit and sched (write-once rules), `RequestTiming` fields; Q5 `record_handoffs` dropped (§2.2) |
| M5 DP ranks / P/D | Accepted: rank → leader map, prefill replica columns (§2.2) |
| M6 merge core set | Accepted: `provider.toml`, unknown files, level upgrade, legacy mixing (§6) |
| M7 `ff_rebill` | Accepted: `source_run_id`, per-category per-role rescale (§6, §7) |
| M8 test blind spots | Accepted: pre-change goldens replace the impossible "observer off" arm; fixtures added (§8) |
| m1–m6 | Accepted (§2.2–2.6, §7) |

| Finding | Response |
|---|---|
| M9 hard-links, `Borrow<str>`, no `record_handoffs` | Accepted |
| M9 linear-sweep billing | **Rejected:** it reimplements the pluggable billing; per-overlap `bill()` is already O(Σ lifetimes / Δ), ~60k calls, under 0.1 s |
| m7 RouterStats, realized spec acceptance (`verify_tokens`), preemption stalls | Accepted |
| m7 per-request `decode_steps` | **Rejected:** a buffer lookup per decode entry per pass (~10⁸ per run) breaks the overhead budget; replica-level `verify_tokens` and per-request `num_preemptions` cover the stated uses |
| Q5 "`record_handoffs` always on" (own proposal, rev. 1) | Withdrawn per M4/M9 |
