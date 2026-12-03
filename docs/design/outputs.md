# Run outputs v1: record once, analyse many times (design)

Status: **design, not implemented.** Owner requirement: "run sweeps once and extract a ton from them".
Every run stores enough intermediate data that later analyses need no re-run.

Reads with: `docs/schemas.md` §6 (run artifacts), `arch.md` §8.2 (clock loop) and §10.2 (S5),
`spotlab/src/driver/record.rs`, `tools/planner/runner.py`, `docs/burst.md`.

## 0. Decisions at a glance

| # | Decision |
|---|---|
| D1 | One knob, the **output level** `minimal` / `standard` / `full`. The default is `standard`. |
| D2 | The level is a **`spotlab-run` CLI flag** (`--outputs <level>`), never a `run.toml` key. So `run_id`, `planner_key`, `candidate_key`, `env_id`, `spec_hash` and `sizing.json` are all unaffected (§6). |
| D3 | New tables are **Parquet (zstd level 3)**, written directly by Rust with `parquet`/`arrow-array` 59. Both are already in `Cargo.lock` through `aisim-core`, so no new crates (§3). |
| D4 | `standard` writes `requests.parquet` (every request, typed, with the new timing split and serving replica), `ts_fleet.parquet` and `ts_replica.parquet` at 10 s, and `actions.parquet` (migrations, evictions, re-routes, policy actions). |
| D5 | `summary.json` gains **`hist_by`** (TTFT/TPOT/max-gap/E2E histograms and SLO counts by input-length bucket and by recovery exposure) at **every** level, so `summary.json` is identical across levels. |
| D6 | The recorder is a **write-only observer**: it reads driver/IL state through `&self` accessors and is sampled lazily in the clock loop, never through a queued event. One new read-only IL accessor (patch 17). |
| D7 | **Determinism test:** the trace and every level-independent artifact must be byte-identical across `minimal`/`standard`/`full`, for each policy fixture and one P/D fixture (§8). |
| D8 | A new `outputs.json` per run records the level, intervals, files, row counts and schema. `manifest.json` is level-independent. |
| D9 | `merge-runs` treats output files as level-dependent: on a duplicate key, the core files must match and the higher level wins. A new command, **`backfill-outputs`**, re-executes old runs with a newer binary and keeps outputs only if the core artifacts reproduce byte-for-byte (§9). |
| D10 | `analysis/outputs.py`: lazy pyarrow loaders over the run dirs **in place** (no copy), plus `outputs_index.parquet` per sweep for cross-run queries (§7). |

## 1. Current state (findings)

- **Ids.** `run_id = id_of(canonical_json(whole run.toml))` (`spotlab/src/driver/build/manifest.rs`). `planner_key = id_of(cfg)` hashes the same dict (`plan/stages.py` `add`), and `cfg["runs"] = {"artifacts": …}` (`plan/run_config.py:277`). **So today, turning `[runs].artifacts` on changes both ids** and invalidates plans. The F1/F2 specs carry `artifacts = { requests = "none", flows = "none" }` explicitly, so that table is already in their hashes. It must stay byte-identical.
- **Pins.** `sizing.json` pins `spec_hash` (sha256 of the spec file) and the `spotlab-run` sha256 (`BinaryMismatch`). A spec edit or a new binary therefore cannot join the running F1/F2 v3 plan.
- **merge-runs.** `_same_run_dir` requires equal file sets and byte-equal files (except `VOLATILE_FILES`). Today, two shards that produced the same key at different levels would conflict.
- **Cost of the current request path.** `requests = "full"` builds one `serde_json::Value` per request and holds all of them in memory. On `data/runs/first-eviction-v2/regime-h10-drain-streaming-notice` (168,434 requests, 14 h), the file is 10.7 MB `jsonl.zst` (81 MB raw) and peak RSS is 0.80 GB, against about 0.30 GB without artifacts in the pilot. Python `json.loads` of the file takes 3.0 s. `pyarrow.json` fails outright on the `recovery` list (`struct<…timestamp…>` inference).
- **No time series exist.** `instance_events.jsonl` covers the instance lifecycle only, with no migrations, evictions or policy actions.

## 2. What is recorded

### 2.1 Levels

| File | minimal | standard (default) | full |
|---|:-:|:-:|:-:|
| `summary.json` (with `hist_by`), `instances.jsonl`, `instance_events.jsonl`, `manifest.json`, `timing.json`, `outputs.json` | ✓ | ✓ | ✓ |
| `ts_fleet.parquet` | 60 s | 10 s | 1 s |
| `actions.parquet` | ✓ | ✓ | ✓ |
| `ts_replica.parquet` | – | 10 s | 10 s |
| `requests.parquet` | – | ✓ | ✓ |
| `sessions.parquet` (closed loop only) | – | ✓ | ✓ |
| `flows.parquet` (weight loads, `rec`, P/D hand-offs) | – | – | ✓ |

Legacy `[runs].artifacts = "full"` still writes the `*.jsonl.zst` files exactly as today, because validation and F3 use them. It is orthogonal to the level. New specs should leave `artifacts` at `none`. Changing it in an existing spec changes ids, so don't.

### 2.2 `requests.parquet`: one row per logical request, all requests

Rows are sorted by (`copy`, `wl_id`), so the id columns compress to almost nothing and joins to the workload file are direct.

Durations are `float32` seconds relative to `release_s`. At 1 s, float32 resolves 6e-8 s, which is far below any SLO threshold. Absolute times are `float64`.

| Column | Type | Source | Enables |
|---|---|---|---|
| `copy`, `wl_id` | u16, u32 | `RequestId` = `<copy>/<file id>` | Join to the workload line: prompt length, blocks, any adapter attribute (per-prompt-length and prefix-sharing breakdowns) |
| `unit`, `turn` | u32?, u16? | session id and turn index (closed loop; null for open loop) | Session-level SLO, agentic analyses |
| `class` | dict string? | optional workload `class`/`tenant` field (null today, forward-compatible) | Per-class breakdowns once an adapter emits one |
| `release_s` | f64 | `release_t` | Everything time-resolved: alignment to evictions, daily, queueing over time |
| `counted` | bool | | Window semantics (§6.2 of arch) |
| `status` | dict string | `status_str` | Miss reasons: `timed_out` / `dropped` / `censored` |
| `final_s` | f32? | `final_t − release` (non-completed only) | When a missed request gave up or was censored |
| `attempts` | u8 | | Recovery cost |
| `input_tokens`, `output_tokens`, `delivered_tokens` | u32 | target and delivered output | Throughput, goodput, $/token by length; unfinished work |
| `cached_tokens` | list<u32> | `cached_per_attempt` | Prefix-hit rate; recompute waste after kills |
| `ttft_s`, `tpot_s`, `max_gap_s`, `e2e_s` | f32? | `metrics()` | **Recompute any SLO** (a, b, TPOT_max, g) after the fact. Per-user tokens/s = 1 / `tpot_s` (Epoch frontier) |
| `stall_count` | u16? | patch 11 | Stall analyses |
| `submit_s` | f32 | **new**: submission time of the final attempt − release (0 if one attempt) | Time lost to failed attempts |
| `sched_s` | f32? | **new**: start of the first prefill iteration of the final attempt − release | **Queue / prefill / decode split**: queue = `sched_s − submit_s`, prefill ≈ `ttft_s − sched_s` (attempts = 1), decode = `e2e_s − ttft_s` |
| `instance`, `worker` | u32? | instance and IL worker of the final output (`worker` is **new**) | Join to `ts_replica` (replica state when served); per-instance-type latency; cost attribution |
| `recovery` | list<struct<t_s f64, kind dict, instance u32?>> | `recovery` marks | Why a request missed: noticed, failed, migrated, evicted, with times. Almost always empty, so about 0.3 B/row |
| `recovery_path` | dict string? | | As today |
| `migration_queue_s`, `migration_pause_s` | f32? | | Migration cost per request |
| `migration_bytes` | u64? | sum of `migration_bytes` | Network cost per request |
| `slo_<L>` | bool | per pre-registered L | Convenience only; recomputable from the latency columns |

**Dropped from the old JSON:** `rec_arrival_s` (equal to `release_s` under replay; kept only for sessions, as `rec_arrival_s` f64?), and `id`/`unit` strings, which are now typed.

**Not recorded: per-request inter-token percentiles (p50/p99 ITL).** They would need a per-request gap sketch, about 0.8 KB/request × 147k = 125 MB RSS. Every SLO in scope uses mean TPOT and the max gap, which are stored. The tail of inter-token gaps across requests is in the pooled `max_gap` histograms. Open question Q3.

**Driver additions** (cheap; always tracked, at every level, so no code path depends on the level):
- `LReq.submit_t`;
- `LReq.sched_t`, set from `IterationInfo.progress` entries with `was_prefill`. A buffer lookup happens only for prefill entries. Today's loop already looks up `num_output > 0` entries; prefill chunks are a small fraction of all progress entries;
- `LReq.worker`, set where `r.instance` is set.

### 2.3 Time series

Ticks are at t_k = k·Δ of sim time, from 0 through `sim_end`. The last interval is flagged `partial`.

**Interval semantics:**
- **Counters** cover events with time in [t_{k−1}, t_k).
- **Gauges** are the state after every event < t_k and before any event at ≥ t_k.

This is exactly where the lazy sampler in §8 observes.

**`ts_replica.parquet`**: one row per (tick, IL worker that exists in the engine: joining, live or draining).

| Column | Type | Kind | Enables |
|---|---|---|---|
| `t_s`, `worker`, `instance`, `role` | f64, u32, u32, dict | key | Join to requests (`worker`), instances, events |
| `state` | dict | gauge: `starting` / `serving` / `noticed` / `draining` | Behaviour around evictions per replica |
| `running`, `waiting` | u16 | gauge (IL scheduler) | Queueing and concurrency over time |
| `kv_util` | f32 | gauge (IL `KvCacheManager::utilization`) | KV pressure vs latency |
| `iters`, `busy_s` | u32, f32 | counter (`IterationInfo`) | Utilisation; tokens/s per GPU |
| `batch_mean`, `batch_max` | f32, u16 | per-iteration `batch_size` | Batch-size vs latency (Epoch-style frontiers per replica) |
| `prefill_tokens`, `decode_tokens` | u32 | Σ `num_tokens` (prefill) / Σ `num_output` (decode) | Prefill/decode tokens/s, recompute load after kills |
| `preemptions` | u16 | Δ IL `Scheduler::num_preemptions` | vLLM recompute-preemption under KV pressure |

**`ts_fleet.parquet`**: one row per (tick, role); `aggregated`, or `prefill` + `decode` under P/D.

| Group | Columns | Enables |
|---|---|---|
| Fleet state (gauge) | `inst_pending`, `inst_booting` (running, not ready: boot + weight load + init), `inst_serving`, `inst_standby`, `inst_noticed`, `replicas_serving`, `replicas_starting` | Recovery dynamics: time from kill to capacity restored |
| Load (gauge) | `running`, `waiting` (Σ over replicas), `kv_util_mean`, `kv_util_max`, `buffered` (driver buffer: no active worker), `pending_resubmit` | Queueing over time; outage backlog |
| Flow (counter) | `arrivals`, `completions`, `failed` (requests failed by kills or evictions), `timeouts`, `drops`, `prefill_tokens`, `decode_tokens`, `delivered_tokens`, `busy_s` | Throughput over time; goodput dips around events. Available at `minimal`, without requests |
| Cost (counter) | `cost_usd`: Σ instance bills over the interval (transfer excluded), computed post-hoc per instance over the buckets it overlaps, like `daily`; `transfer_usd` | Cost attribution over time; cost rate around evictions |
| Network (counter) | `nic_s_handoff`, `nic_s_rec`, `nic_s_wl`, `nic_s_offload` (Δ cumulative `flow_class_stats().nic_seconds`), `bytes_wl`, `bytes_rec` (flows that completed in the interval) | Network contention during recovery |
| Actions (counter) | `notices`, `kills`, `launches`, `mig_begun`, `mig_delivered`, `mig_aborted` | Event alignment without a join |

Invariant, checked by a test: Σ `cost_usd` + Σ `transfer_usd` over the costed window = `summary.bill.total` (within 1e-9 relative), as already holds for `daily`.

### 2.4 Events: `actions.parquet` (plus the unchanged `instance_events.jsonl`)

`instance_events.jsonl` keeps its bytes, so it stays comparable with old runs. A new file holds what it lacks:

| Column | Type |
|---|---|
| `t_s` | f64 |
| `kind` | dict: `mig_begin`, `mig_frozen`, `mig_delivered`, `mig_aborted`, `mig_refused`, `evict_request`, `reroute`, `resubmit`, `policy_action` |
| `instance`, `dst_instance`, `worker` | u32? |
| `request` | (`copy`, `wl_id`) u16?/u32? |
| `mig_id` | u64? |
| `bytes` | u64? |
| `reason` | dict? |
| `policy` | dict? |
| `action` | dict?: `Drain`, `KillWorkers`, `Terminate`, `Launch`, … (the `ctx::Action` variant) |

Rows are pushed at the existing call sites:
- `absorb_migration`;
- the `flush_mig_reports` refusals;
- `Ctx::evict`;
- the notice re-route;
- resubmission;
- `dispatch` after each policy callback, one row per `Action` applied.

Expected size: thousands of rows per run at most.

### 2.5 `summary.json` additions (every level)

```json
"hist_by": {
  "input_tokens": { "edges": [0, 1024, 4096, 16384, 65536, null],
                    "<lo>-<hi>": { "n_counted": 0, "n_completed": 0, "n_slo": { "<L>": 0 },
                                   "ttft": {…}, "tpot": {…}, "max_gap": {…}, "e2e": {…} } },
  "recovery":     { "untouched": {…same…}, "touched": {…same…} }
}
```

- **Histograms** are the existing `LogHist`, over counted, completed requests.
- **`touched`** means `recovery_path` is non-null.
- **Size:** 7 groups × 4 × 213 buckets come to about 15 KB of JSON per run, 55 MB per 3.6k-run sweep. To keep that small, the histograms are written **sparse** (`{"i": [...], "c": [...]}`) inside `hist_by` only. `hist.*` stays dense, as before.
- **Why:** per-length and per-recovery tails remain available even at `minimal`, and even after requests files are pruned.
- **`class`** will become a third grouping once a workload carries a class.

### 2.6 `outputs.json`

```json
{ "schema": "outputs.v1", "level": "standard", "ts_fleet_dt_s": 10.0, "ts_replica_dt_s": 10.0,
  "files": { "requests.parquet": { "rows": 147000, "bytes": 0, "schema": "requests.v3" }, … },
  "spotlab": "<SPOTLAB_GIT_SHA>", "backfilled_from": null }
```

## 3. Format

**Decision: Parquet, zstd level 3, written by Rust.**

**Dependencies:** `parquet = { version = "59", default-features = false, features = ["arrow", "zstd"] }`, `arrow-array = "59"`, `arrow-schema = "59"` in `spotlab/Cargo.toml`.
- Lock entries exist (`aisim-core` uses the same crates with `["arrow", "zstd", "snap"]`), so `Cargo.lock` gains no packages; check with `git diff Cargo.lock` = dependency lines of `spotlab` only.
- `--no-default-features` (no AISim) still builds, because parquet does not depend on AISim.

**Writer properties:**
- one file per table;
- row groups of 64k rows;
- dictionary encoding for string columns;
- `DELTA_BINARY_PACKED` for `wl_id`, `t_s` and `release_s`;
- statistics on;
- `created_by` fixed by the crate version;
- no key-value metadata with wall time, which keeps the bytes deterministic.

Files are written into `.work/<key>/`, as today, and move with the run directory.

**Measured on the 168k-request run above** (pyarrow 2026-12-03 re-encoding of its existing `requests.jsonl.zst` into typed columns):

| Encoding | Bytes | B/request | Python load |
|---|---:|---:|---:|
| `requests.jsonl.zst` (today) | 10.7 MB | 64 | 3.0 s (`json.loads`) |
| Parquet zstd3, 15 core columns, f64 latencies | 5.2 MB | 31 | – |
| Parquet zstd9, same | 5.0 MB | 30 | – |
| **Parquet zstd3, f32 latencies** | **3.4 MB** | **20** | **0.04 s** |

- The latency columns dominate (each about 3.7–4.2 B/row in f32).
- zstd9 buys 4% for slower writes, so we keep level 3.
- **jsonl.zst is rejected:** about 3× larger, about 75× slower to load, and not loadable by `pyarrow.json` without a hand-written schema.

## 4. Size budget

Per run: 147k requests, 13 h horizon (about 15 h simulated with the tail), about 10 replicas (pilot fleets: 6–12).

| Item | Estimate | Basis |
|---|---:|---|
| `requests.parquet` | **4.0–4.5 MB** | 20 B/row measured for 15 columns, + ~9 B/row for `sched_s` (3.5), `output_tokens` (2), `worker`/`instance` (1), cached list (1), the rest (~1.5); sorted ids save ~2 |
| `ts_replica.parquet` (10 s) | 0.5–1.5 MB | 5.4k ticks × 10–25 replicas × ~10 B/row (small ints; f32 `busy_s`/`kv_util` dominate) |
| `ts_fleet.parquet` (10 s) | 0.2 MB | 5.4k rows × ~35 columns, mostly run-length/zero |
| `actions.parquet`, `hist_by`, `outputs.json` | 0.05 MB | |
| Existing files | 0.15 MB | measured: `instance_events.jsonl` 100 KB, summary 12 KB, instances 18 KB |
| **standard, per run** | **≈ 5–6.5 MB** | |
| minimal, per run | ≈ 0.25 MB | |
| full, per run | ≈ 10–14 MB | + `flows` (≈ 147k hand-off rows under P/D, ~25 B/row) + 1 s fleet series |

**Per F1/F2-size sweep (3.6k runs):**
- **standard ≈ 18–23 GB**, about 20–25% of the 95 GB free;
- minimal ≈ 1 GB;
- full ≈ 36–50 GB (too large as a default).

`standard` is the default, and `full` is for targeted re-runs or backfills.

**Fallbacks if a sweep is larger** (pre-declared, never outcome-based):
1. Keep `standard` for the selection and held-out reps of headline cells, and use `minimal` elsewhere. This is a runner option `--outputs-at headline=standard,other=minimal`, read from plan meta `headline_cell`.
2. Or sample requests by keyed hash (open question Q2). Sampling is **not** the default, because SLO misses are tail events and every miss should be kept.

**Burst:**
- A shard of ~150 runs returns about 0.9 GB. `burst collect --outputs` moves the whole sweep (about 20 GB) once.
- Colab workers have ample disk; download time is the only cost. If it hurts, collect `minimal`-sized files first by pattern and the Parquet tables second (`burst collect` has no pattern filter today; open question Q6).

**RSS:** columns are built straight from `LReq`, with no `serde_json::Value`. That is about 147k × ~60 B ≈ 10 MB transient, plus about 6 MB of series accumulators, against today's +0.5 GB for `requests = "full"`. The runner's memory admission needs no change.

## 5. Performance

**Costs, per run** (about 200 s wall for 15 sim-h; about 1.5M iterations at 10 replicas):

| Source | Per unit | Total |
|---|---|---|
| Per-iteration accumulators (Σ over `progress`, no lookups) | ~1 ns/entry | ~0.1–0.3 s |
| `sched_t`: lookups for prefill entries only | ~10⁶ | ~0.1 s |
| Tick sampling | 5.4k ticks × (fleet scan over ≤ ~50 instances + ~25 worker gauges + 1 `flow_class_stats` lock) | < 0.1 s |
| Post-hoc cost buckets | ~Σ lifetimes/Δ ≈ 60k `bill()` calls | < 0.1 s |
| Parquet encode | ~25 MB of columns | ~0.2–0.4 s |

Expected total: **< 1 s on a 150–300 s run, i.e. < 0.5%**. The target is < 5%.

**How to measure** (a gate before merge; runs on burst, or locally only if < 1 min each):
1. `timing.json` gains `outputs_write_s` (wall time of the writer). Wall time never enters sim state, so it is excluded from determinism checks, as `timing.json` is already.
2. **Bench:** take 3 run.tomls from the F1/F2 v3 plan (smallest fleet, largest fleet, one P/D or migration policy). Cut `t_end` to 2 sim-h. Run each 5× alternating `--outputs minimal` / `standard` on one idle burst worker, single process. Report the median `wall_s` ratio and the peak RSS delta.
   - **Accept:** ratio ≤ 1.05 and RSS delta ≤ +50 MB.
   - The script is `tools/bench/outputs_overhead.py`, which prints a table.
3. **Regression watch:** the runner already measures `sec_per_sim_hour` per candidate. `analysis outputs index` (§7) reports it by level.

## 6. Identity and plumbing

**`spotlab-run`:**
- `spotlab-run [--mode run] [--outputs minimal|standard|full] <run.toml> <out_dir>`, default `standard`.
- The flag is parsed in `bin/spotlab-run.rs` and passed to `record::write_artifacts(dir, &a, level)`. The driver gets `DriverParams.ts_fleet_dt_s` from the level. That parameter affects only the observer (§8).
- `run.toml`, and therefore every id, is untouched.
- `[runs].artifacts` keeps its meaning and its place in the hash.

**Planner and runner:**
- `python -m tools.planner run PLAN --runs R --outputs standard` (default `standard`) appends `--outputs <level>` to the `spotlab-run` argv (`runner.py` `_launch`). It records `outputs_level` in the index entry; add it to `VOLATILE_ENTRY_KEYS`, see merge below.
- `size` takes the same flag (default `standard`), because sizing probes are reused as the main plan's failure-free runs.
- `plan` does not take it. The spec does not carry it, by default: a spec key would change `spec_hash` and break `sizing.json` pins (Q1).
- **Resume:** `is_done` ignores the level. A finished run is not redone because a higher level is requested; that is `backfill-outputs` (§9).

**`merge-runs`:**
- `_same_run_dir` compares the **core set**: `summary.json`, `instances.jsonl`, `instance_events.jsonl`, `run.toml`, and `manifest.json` (minus `relocated`), plus legacy `*.jsonl.zst`.
- If both copies have the same `outputs.json.level`, the output files must also be byte-equal. If the levels differ, the higher level is kept.
- A core mismatch is still a conflict.
- `outputs.json` itself is compared minus `backfilled_from`.

**`--mode ff`** (validation, `validation.v1`, FROZEN) is **unchanged**: it has its own driver (`spotlab/src/ff.rs`) and writes its own `requests.jsonl`. `--outputs` is rejected with `--mode ff`. Failure-free *planner* runs (`mode = "failure_free"`) use the normal driver and get the level like any run.

**`ff_rebill` siblings** re-use a failure-free run's outputs:
- Requests and replica series are identical across re-billed siblings by construction (same serving).
- `ts_fleet.cost_usd` is the base provider's.
- `analysis/outputs.py` re-bills the cost series from `instances.jsonl` with the sibling's provider, through the same path `analysis/ff_rebill.py` uses for the scalar cost.

## 7. Analysis side: `analysis/outputs.py`

```python
runs_table(runs_dir) -> pd.DataFrame
    # one row per run: run_id, planner_key, candidate_key, mode, rep, split, axes…, level, files
    # (index.jsonl + manifest.json + outputs.json); the join key for everything below
requests_dataset(runs_dir, run_ids=None) -> pyarrow.dataset.Dataset
    # lazy, over runs/<run_id>/requests.parquet in place; run_id added from the path
    # (DirectoryPartitioning on the relative path) — no copy
load_requests(runs_dir, run_ids=None, columns=None, filter=None) -> pd.DataFrame
load_timeseries(runs_dir, scope="fleet"|"replica", run_ids=None, columns=None, t=None)
load_events(runs_dir, run_ids=None, kinds=None)   # instance_events.jsonl ∪ actions.parquet, one schema
load_instances(runs_dir, run_ids=None)
recompute_slo(req_df, a_s, b_s_per_tok, tpot_max_s, g_s) -> pd.Series[bool]
miss_reason(req_df, L) -> pd.Series   # timed_out | dropped | censored | recovered:<path>
                                      #   | queue | prefill | tpot | max_gap (first failing term)
event_aligned(ts_df, events_df, kind="kill", window=(-300, 900)) -> pd.DataFrame  # t − t_event
frontier_points(req_df, ts_fleet_df, gpus) -> pd.DataFrame   # per-user tok/s vs tok/s/GPU
```

**Sweep-level dataset:**
- `python -m analysis outputs index RUNS_DIR` writes `RUNS_DIR/outputs_index.parquet`: `runs_table` plus the file list, row counts and per-file Parquet footers' row-group statistics. The loaders use it to open about 3.6k files without listing directories (a few seconds).
- No consolidated copy by default, since it would double the disk. `analysis outputs compact RUNS_DIR --out D --by candidate_key,mode` writes a hive-partitioned copy for repeated heavy scans. It is optional; delete it after use.
- DuckDB is **not** added. pyarrow datasets and pandas suffice, and `duckdb` can read the same files ad hoc if someone wants it.
- This is consistent with arch §10.2 S5: the deferred Python *sweep* API stays deferred. These are read-only loaders, the same kind as `load_ledger`.

## 8. Determinism

**Observer discipline:**
- `Driver.obs: Observer` is owned by the driver. It is written only from `&`-borrows of driver/engine state, plus the `IterationInfo`/`StepOutcome` already in hand.
- It is never read by policies, routing, the buffer or any `next_*` time computation.
- It holds no RNG and enqueues no events or timers.
- **Sampling is lazy.** In `Driver::run`, after computing `t_next` and before `should_stop` or acting: `while obs.next_tick <= t_next { obs.sample(&self.engine, &self.insts, &self.buf, obs.next_tick); obs.next_tick += dt }`. At the end of the run, ticks up to `sim_end` are flushed. This adds no event to the queue and changes no ordering.
- **IL patch 17** (read-only) adds `Engine::worker_gauges() -> Vec<WorkerGauge { worker_id, pool, running, waiting, kv_used_blocks, kv_total_blocks, preemptions }>`, aggregated over DP ranks. It must take `&self` and must not settle lazily-updated state. The implementer must confirm that `flow_class_stats()` (a mutex lock and read) and `KvCacheManager::num_free_blocks()` do not mutate. The test below would catch a violation.
- The new `LReq` fields (`submit_t`, `sched_t`, `worker`) are written at every level. Only the *writer* branches on the level.

**Tests** (`spotlab/src/driver/tests.rs`, plus one end-to-end):
1. `outputs_do_not_perturb`. For each scripted fixture, run with `trace = true` at `minimal`, `standard` and `full`, and assert byte-equality of:
   - `trace`;
   - `summary.json`;
   - `instances.jsonl`;
   - `instance_events.jsonl`;
   - legacy `requests` JSON.

   The fixtures: `Replay`, `drain`, `migrate_all` (stop_and_copy and two_phase), `jit_hybrid`, one P/D hand-off fixture, one closed-loop session fixture. Also assert that the `requests.parquet` latency columns equal the legacy JSON values after f32 casting.
2. `outputs_deterministic`: two runs at `standard` produce byte-identical Parquet files.
3. `ts_conservation`:
   - Σ `ts_fleet.completions` over all ticks = completed requests;
   - Σ `decode_tokens` ≥ delivered tokens;
   - Σ cost = `bill.total`;
   - Σ `ts_replica.iters` = iterations seen.
4. End-to-end (`tools/tests`): `bin/spotlab-run` on `experiments/examples/smoke_e2e.toml`'s run config at `minimal` and `standard`, with identical core files.

## 9. Migration: old runs and F1/F2 v3

**Old runs** (no `outputs.json`) load as level `legacy`:
- `runs_table` marks them.
- `load_requests` reads `requests.jsonl.zst` through a converter when present (typed via an explicit schema, cached as `requests.parquet` beside it only with `--cache`), and otherwise returns nothing for that run with a warning.
- Series and actions are absent.
- `summary.json` without `hist_by` is fine: readers ignore missing optional keys.

**F1/F2 v3** (running now on the old binary, `requests = "none"`). **It can, from what it writes:**
- SLO attainment for the pre-registered L, from summary;
- marginal latency quantiles from the pooled log-histograms (±4.4% bucket width);
- daily cost, and the itemized bill per instance (`instances.jsonl`), for cost attribution by role, market, pool and bill category;
- the instance lifecycle and kill/notice/launch/ready times (`instance_events.jsonl`), for **instance-level recovery dynamics**: kill → replacement ready, capacity over time, reconstructable as a step function;
- migration counters and recovery-path counts;
- an *approximate* Epoch frontier: tokens/s per GPU from `delivered_tokens` and GPU-seconds, and the per-user rate distribution from the TPOT histogram.

**It cannot:**
- recompute SLOs for new thresholds (TTFT, TPOT and gap are joint per request; the histograms are marginal);
- per-length or per-request breakdowns, or which requests missed and why;
- queueing, batch or KV over time;
- latency around evictions;
- the exact frontier.

**Backfill without re-planning:**
- `python -m tools.planner backfill-outputs RUNS_DIR --bin NEW --outputs standard [--keys …|--select headline|--select regret-pairs]` re-executes each selected run's own `run.toml` from its directory (relocated as `run` does).
- It **accepts the new outputs only if the core set reproduces byte-for-byte** (`summary.json` compared minus the keys new in outputs.v1, i.e. `hist_by`). It then sets `outputs.json.backfilled_from = {old sha, new sha}`.
- On a mismatch, it writes nothing into the run dir and reports it. That would mean the newer binary changed simulation results for this run: for example, an unrelated fix, which is itself worth knowing.
- This sidesteps the `sizing.json` binary pin **only because it never plans or ranks**: ids and results are unchanged by construction.
- **Cost:** the same CPU as the original run. So backfill selectively: the c_A/c_F pairs behind the regret figures and the headline cells. The full sweep is about 178 CPU-h.

**Recommendation:** do not interrupt the running F1/F2 v3. Land outputs v1, run the bench (§5), then backfill the headline-cell runs. Use `standard` for every later sweep.

## 10. Implementation plan (≈ 1.5 days, 4 work packages)

| WP | Scope | Size |
|---|---|---|
| A (Rust) | `Observer` + lazy tick loop; `LReq.{submit_t, sched_t, worker}`; IL patch 17; `actions` rows at the call sites; `hist_by`; Parquet writers for requests, series, actions, sessions and flows; `outputs.json`; the `--outputs` flag; `timing.outputs_write_s`; tests 1–3 | ~0.8 d |
| B (planner) | `run`/`size --outputs`; index `outputs_level`; `merge-runs` core-set rule (+ tests in `tools/tests/test_burst.py`); `backfill-outputs`; test 4 | ~0.3 d |
| C (analysis) | `analysis/outputs.py` loaders, `outputs index`, `recompute_slo`, `miss_reason`, `event_aligned`, `frontier_points`; tests on a tiny fixture run | ~0.3 d |
| D (docs, bench) | schemas §6 (`outputs.v1`, `requests.v3`, `ts_*.v1`, `actions.v1`), arch §11.2 patch 17, `docs/burst.md`, `tools/bench/outputs_overhead.py`, run the bench | ~0.1 d + bench |

A and C can run in parallel once the Parquet schemas (§2) are frozen. Per AGENTS.md, an adversarial review of this doc comes before WP A.

## 11. Open questions (recommended default first)

1. **Where the level lives.** *Default: runner/`size`/`spotlab-run` CLI flag only.* The alternative is an optional spec key `[runs].outputs`, read as the runner default. It is convenient, but it changes `spec_hash`, so it can be used only in new specs.
2. **Request sampling.** *Default: none.* Optional `--requests-sample <frac>` keeps rows whose `key_hash(seed_base, ["outputs", copy, wl_id]) < frac`. It is deterministic and independent of the simulation. `summary.json` and `hist_by` stay exact, because they are computed from all requests.
3. **Per-request ITL percentiles.** *Default: not recorded* (memory, §2.2). If needed, record a per-request count of gaps above 2–3 fixed thresholds (u16 each, ~1 B/row): cheap, and enough for "fraction of requests with any gap > x".
4. **Δ for series.** *Default: 10 s* (standard). 120 s notice windows get 12 points. 1 s would give ~10× the replica-series size; use `full` for event-zoom studies.
5. **P/D hand-off time per request.** *Default:* `handoff_s` (f32?, hand-off flow duration of the final delivery) as a `requests.parquet` column under P/D. It is cheap, because hand-off records are already joined by request in `handoff_flows`. They are kept only when `record_handoffs` is set, which should become always-on (a few MB).
6. **`burst collect` volume.** *Default: collect everything* (about 20 GB per sweep). If the download is slow, add a pattern filter to `burst collect`. That is a hub/burst change, so request it from the `agent-hub` session; don't patch it.
7. **Pruning policy.** *Default: keep everything for the report window (to Dec 11).* `analysis outputs prune --keep minimal --except headline` can shed about 90% later, because `hist_by` and the series keep the aggregate questions answerable.
