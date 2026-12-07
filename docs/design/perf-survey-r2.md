# Performance survey, round 2: the converged engine (measure and propose)

Status: survey only, no code changed. Base: `converge-final` at `f7f8846` (2026-12-07). Supersedes the ranking in `docs/design/perf-survey.md` (Dec 5, old two-path engine at `a5ca97f`); that file keeps the method and the sweep-level accounting.

**Headline:**
- **The P = 1 regression (+3.9% ff, +3.0% lh Ir vs main) is one item.** The driver's new external fence calls `next_external_excluding_starts` twice per loop iteration, and each call runs `gate_open`, which collects `Engine::pool_members` into a fresh `Vec` (grown by realloc) only to test `any(Active)`. That accounts for 83% (ff) and 70% (lh) of the growth. In a PP run the same path is **27% of all instructions**. The fix is small and byte-identical (§3, R1-0).
- **The KV radix (HBM prefix cache) is now the largest hotspot.** It costs 27% of an ff run, 50% of a frontier cell and 58% of a P/D run. On Dec 5 it was under 1%. The cost is per-16-token-block bookkeeping: hash lookups, `BTreeSet` order and residency updates, and one heap `Vec` per cached block.
- **AISim pricing is down to 7–24% of a run.** An exact memo helps only long, steady runs: an unbounded memo would hit 94% of calls on 13 h ff, 90% on 13 h lh and 79% on 2 h ff, but only 50% on PP, 20% on P/D and **4% on a frontier cell**.
- **The request-ID string lookups from Dec 5 are untouched:** 424 M `memcmp` calls per 2 h ff run, 10–17% of a run.
- **Expected round-1 gain:** about **2x** per f1f2-style 13 h run, ~1.8x per PP run, ~1.4–1.5x per frontier cell or P/D run (§3.3).

## 1. Method

One Colab high-mem worker (AMD EPYC 7B12, 4 cores × 2 threads, 51 GB), burst run `e3f2c280`, 48 min. The script and run.toml templates are committed in `tools/perf/pr2/` (the appendix says how to run them).
- **Binary:** `task.sh`'s build at `f7f8846`, sha256 `c5a0afbe…`. Symbols only, no line tables, so inlined callees count toward their caller.
- **Callgrind:** valgrind 3.22, `--cache-sim=no`, five workloads in parallel. Ir counts are exact and load-independent.
- **Native wall:** `/usr/bin/time -v`, one run at a time. The two 13 h runs ran as a pair.
- **Pricer counts:** a separate build with `tools/perf/pricer_instr_patch.py`, which counts `price_ms` calls, distinct 5-aggregate keys and pricer time. It was built in the worker's mirror and reverted; nothing was committed.
- **Python:** cProfile of the planner (`plan --stage shapes` for f1f2-v3 and pp-exp1, and `--stage frontier`), of the runner (3 frontier runs, `--workers 1`) and of `analysis report` on those runs.
- **Regression attribution:** a self/inclusive diff against the conv-engine gate profile, burst `98cde0cc`, commit `18febab`, 187.75 G Ir = main +0.49%. Its `.out` files are still in `~/logs/burst`.

**Workloads.** All use Llama-3.1-70B BF16 AISim timing, the mooncake-conversation c131072 workload, and outputs `standard`.

| Name | Config | Horizon | Notes |
|---|---|---|---|
| `ff_2h` | cf-gates `ff_2h`: p5en.48xlarge TP2 × 16, spot 1.0, failure-free, 15 copies | 2 h (warm 1 h) | as in the gates |
| `lh_2h` | cf-gates `lh_2h`: TP2 × 12, spot 0.67, h = 10/inst-day, drain@notice | 2 h | |
| `pd_2h` | `lh_2h` with P/D: prefill p5en TP2 × 4 (spot 1.0), decode p5en TP2 × 12 (spot 0.67) | 2 h | hand-made run.toml |
| `pp_2h` | Llama-70B PP5 over g6e.2xlarge (L40S TP1) × 8 replicas, spot 1.0, h = 10, `vllm_restart`, `local_survivors`, 3 copies | 2 h | from the PP-ladder l4 plan; 63 instances launched |
| `cell_3h` | frontier plan cell: long_horizon, 1.0x load, p5en TP2 × 4, spot 1.0, h = 10 | 3 h | a typical headline-sweep cell |
| `ff_13h`, `lh_13h` | `ff_2h` / `lh_2h` at t_end 46,800 s | 13 h | f1f2-v3 full horizon, native only |

## 2. Measurements

### 2.1 Wall clock and memory (native, Colab)

| Run | Wall | sim-s / wall-s | Peak RSS | `outputs_write_s` |
|---|---|---|---|---|
| `ff_2h` | 43.7 s | 166 | 260 MiB | 0.04 s |
| `lh_2h` | 56.8 s | 190 | 251 MiB | 0.05 s |
| `pd_2h` | 52.8 s | 205 | 204 MiB | 0.07 s |
| `pp_2h` | 41.5 s | 275 | 193 MiB | 0.08 s |
| `cell_3h` | 36.6 s | 361 | 208 MiB | 0.07 s |
| `ff_13h` | 321 s | 146 | 499 MiB | 0.32 s |
| `lh_13h` | 308 s | 164 | 468 MiB | 0.32 s |

- **Cost per run is slightly superlinear in horizon.** `ff_13h` / `ff_2h` = 7.3x the wall for 6.5x the simulated time. RSS grows with the horizon.
- **Output writing is still negligible** (<0.1%).
- **Same-horizon frontier runs vary 4.6x by shape:** 17–81 s for 3 h (runner sample, §2.5).
- **Callgrind Ir trend for `ff_2h`:** 124 G (Dec 5 survey) → 186.8 G (main, Dec 7) → 187.75 G (conv-engine) → **194.1 G** (`f7f8846`). The final gate measured 194.17 G, and our 194.15 G matches it. Most of the +50% since Dec 5 is the KV radix (§2.2).

### 2.2 Profile breakdown per workload (callgrind, inclusive share of Ir)

| Function (inclusive) | ff_2h | lh_2h | pd_2h | pp_2h | cell_3h |
|---|---|---|---|---|---|
| **Total Ir** | 194.1 G | 242.5 G | 185.4 G | 238.1 G | 125.1 G |
| `Engine::step` (P = 1 pass path) | 65.2% | 68.8% | 75.6% | 9.4% | 67.9% |
| `Engine::flush_next_start` (PP stage starts) | 2.3% | 1.4% | 1.3% | **27.2%** | 1.9% |
| `AisimPricer::price_ms` | **24.0%** | 21.1% | 9.5% | 7.3% | 7.1% |
| └ AISim `price_rank` (memo misses) | 21.0% | 18.6% | 8.6% | 6.5% | 6.7% |
| └ `AttentionTable::query_generation` | 14.3% | 12.8% | 5.4% | 4.7% | 2.9% |
| `Scheduler::form_batch_into` | 22.0% | 26.5% | 42.2% | 11.8% | 42.6% |
| └ `KVCacheManager::allocate_inner` → `Radix::acquire_owned` | 17.4% | 21.5% | **37.8%** | 6.5% | **34.5%** |
| └└ `Radix::take_free` (eviction) | 8.6% | 10.8% | 20.1% | 3.3% | 17.9% |
| └└ `Radix::publish_copy` | 5.4% | 6.8% | 12.1% | 2.0% | 11.3% |
| `Scheduler::reap_finished` → `Radix::release_suffix` | 10.0% | 11.8% | 20.3% | 3.0% | 15.0% |
| └ `Radix::release_copy` | 9.3% | 10.9% | 18.9% | 2.7% | 13.7% |
| `Driver::absorb_outcome` | 12.5% | 16.0% | 10.6% | 6.8% | 17.5% |
| └ request-ID lookups (self + `memcmp`) | **10.5%** | **14.2%** | 9.7% | 5.0% | **16.5%** |
| `Observer::integrate` | **10.0%** | 4.4% | 2.1% | 8.2% | 0.3% |
| └ `worker_gauges` / `worker_state` / `worker_dead` | 3.0 / 2.2 / 2.2% | 1.4 / 0.9 / 0.9% | | 2.4 / 1.7 / 1.7% | |
| `Driver::next_external_excluding_starts` | 6.3% | 5.3% | 2.3% | **28.1%** | 0.3% |
| └ `Engine::pool_members` (Vec collect + realloc) | 5.5% | 4.2% | 1.8% | **27.1%** | 0.1% |
| `RawVecInner::finish_grow` (all Vec growth) | 6.5% | 5.9% | 5.1% | 16.9% | 4.1% |
| `workload::blocks::to_il_request` (block hashes) | 2.0% | 2.4% | 3.1% | 2.4% | **5.6%** |
| `Driver::process_external` | 2.4% | 2.8% | 7.0% | 5.1% | 10.7% |
| SipHash `hash_one::<&u32>` (engine `slot_of`) | 2.9% | 1.2% | 0.6% | 2.3% | 0.1% |
| PP runtime (`Driver::rt_*`, `Engine::stage_*`) | 0.2% | 0.1% | 0.1% | 5.5% | 0.1% |
| Flows + MemoryGraph | 0.3% | 0.3% | 0.4% | 1.2% | <0.1% |
| Outputs | 0.1% | 0.1% | 0.2% | 0.2% | 0.3% |

**Largest self costs** (exclusive):
- **`ff_2h`:** `Radix::release_copy` 8.1%, `absorb_outcome` 5.7%, `memcmp` 5.3%, AISim `grid_interior` 6.0%, `operation_rank_latency_ms` 3.2%, `publish_copy` 3.2%, `integrate` 2.6%, SipHash 2.2%.
- **`cell_3h`:** `release_copy` 11.6%, `absorb_outcome` 8.9%, `memcmp` 8.2%, `publish_copy` 6.8%, `key_hash` (block hashes) 4.4%, `BTreeSet<u32>::remove` (radix `resident`) 4.0%, `take_free` 3.7%, `BTreeSet<(u64,u64,u64,u64)>::remove` (radix free order) 2.7%.
- **`pd_2h`:** `release_copy` 16.6%, `publish_copy` 7.5%, `absorb_outcome` 5.2%, `memcmp` 4.8%, `BTreeSet<u32>::remove` 4.4%, `take_free` 4.1%.
- **`pp_2h`:** `Vec<(WorkerId, WorkerState)>` collect 9.6%, jemalloc realloc ~12%, `next_external_excluding_starts` 3.8%, `memcpy` 3.4% (`finish_step`).

**Radix call counts** (`cell_3h`): 23.1 M `release_copy`, 21.5 M `publish_copy`, 21.3 M blocks evicted in `take_free` (1.36 M calls), for 44.8 k requests. That is ~500 blocks per request, each touched three to four times. `publish_copy`'s `grow_one` (2.9%) is the first push into a fresh per-block `copies: Vec<BlockCopy>`; identical-code folding labels it `Vec<(usize, String, u32)>`.

### 2.3 Pricer: calls and memo potential (instrumented build)

| Run | `price_ms` calls | Distinct keys | Unbounded exact-memo hit rate | Pricer share of Ir |
|---|---|---|---|---|
| `ff_2h` | 3.07 M | 636 k | 79% | 24.0% |
| `ff_13h` | 19.9 M | 1.16 M | **94%** | (≈23% of native wall) |
| `lh_2h` | 3.13 M | 911 k | 71% | 21.1% |
| `lh_13h` | 15.1 M | 1.56 M | **90%** | |
| `pd_2h` | 0.87 M | 692 k | 20% | 9.5% |
| `pp_2h` | 0.99 M | 495 k | 50% | 7.3% |
| `cell_3h` | 0.27 M | 254 k | **4%** | 7.1% |

- Decode passes are 95–99% of calls, except in the frontier cell (83%, with 17% mixed).
- AISim's own 4096-entry memo still hits only ~8% (`price_rank` calls ≈ 92% of `rank_pricing`).
- **What a memo is worth depends on fleet size and horizon.** Big steady fleets over 13 h revisit the same (batch, Σcontext) keys. Small fleets, short horizons and P/D prefill pools do not.

### 2.4 The P = 1 regression since conv-engine, attributed

Diff of `18febab` (conv-engine gate, 187.75 G ff / 235.34 G lh) against `f7f8846` (194.15 G / 242.45 G):

| Item | ff Δ Ir | lh Δ Ir | Cause |
|---|---|---|---|
| `Engine::pool_members` (inclusive, with `Vec` growth) | **+5.31 G** (5.33 → 10.64) | **+4.99 G** (5.14 → 10.12) | Base: one `gate_open` per loop iteration (3.1 M calls). Now `next_external_excluding_starts` runs **twice per iteration** (6.2 M calls: the run loop's `next_external` and `engine_step`'s `set_external_fence`, plus Phase-8 `rt_start_fence`). Each call collects `pool_members` into a `Vec` that grows by realloc (2 reallocs per call at 16 workers). |
| `Observer::on_pass` (self) | +0.70 G | +0.71 G | Review fix 7b: `busy_until` and the closed-interval attribution; `backfill_busy` does two more `reps` BTreeMap lookups per pass even when the pass is inside the open interval. |
| Runtime due checks (`rt_starts_due`, `pp_entry_submit_due`, `rt_txn_*`, `Buffer::next_timeout`, source `peek_time`) | +0.75 G | +0.8 G | New per-iteration checks. `RegimeCompound::peek_time` +0.46 G (lh), since it is also called twice per iteration. |
| `encode_ranks` / pricer inlining | −1.7 G | −1.8 G | Code movement (neutral) |
| **Net** | **+6.40 G (+3.4%)** | **+7.11 G (+3.0%)** | |

**`pool_members` is 83% (ff) and 70% (lh) of the regression.** In PP the same function runs 70 M times (55 M from `next_external_excluding_starts`, about 3.5 per loop iteration; 9 M from `pp_entry_submit_due`; 6 M from `submit_pending`), each collecting 40 members: **64.6 G = 27% of the PP run.** Fix: R1-0.

### 2.5 Python: planner, runner, analysis

| Step | Wall (Colab) | Notes |
|---|---|---|
| `plan --stage shapes`, f1f2-v3 / pp-exp1 | 2.3 s / 2.6 s | |
| `plan --stage frontier` (186 runs) | 3.6 s (6.3 s under cProfile) | `run_config` ~10 ms per run. `tomllib.loads` 569 calls, 1.6 s. `catalog.load_registry` 374 calls, 1.0 s. `refund_horizon_s` 0.64 s (re-reads the provider TOML per run). `snapshot_inputs` 0.8 s. Imports (pandas) ~2 s. |
| `plan --stage main` (f1f2-v3, 3,568 runs) | not measured | It needs a pinned sizing.json. Dec 5: 99 s, 60% `tomllib`. The same code paths are still uncached, so expect ~35–60 s. |
| `run`, 3 frontier runs, 1 worker | 134.6 s vs Σ run wall 131.8 s | **~2.5 s fixed overhead per invocation** (`_verify_inputs` 2.0 s), ~0 per run. The 0.2 s poll adds at most 0.2 s per run. |
| `analysis report`, 3 runs + 186-line plan | 37 s | ~46 s (cProfile time) is matplotlib building its font cache on a fresh worker (one-off). `coverage.complete_per_rep` 11 s and `planned_reps` 5 s scale with plan size, not runs. Once per sweep. |

**Python is <1% of sweep CPU.** The planner main stage is a one-off of under 2 min per sweep, and runner overhead is a few seconds per shard.

## 3. Round 1: behaviour-preserving (outputs byte-identical)

Every item is gated by `tools/goldens/pp1_reference.py check` plus `spotlab/tests/golden.rs`. P items also need the planner TOML/ID part of the PP1 reference. Gains are Ir shares (exact) adjusted by judgement; Ir is not time, and memcmp- or cache-miss-heavy code weighs differently.

### 3.1 Status of the Dec 5 items

| Dec 5 item | Status on `f7f8846` |
|---|---|
| R1-1 exact memo in front of AISim | **Still applies, smaller and workload-dependent.** Pricer 7–24% of Ir. Hit rate 94% (13 h ff) down to 4% (frontier cell). |
| R1-2 request-ID lookups (`buf.index: BTreeMap<RequestId, usize>`) | **Still applies, unchanged.** Same 424 M `memcmp` calls per 2 h ff; 10–17% of a run. |
| R1-3 observer per-event work | **Still applies.** `integrate` 10% (ff), 8% (PP). `worker_gauges` still allocates a `Vec`; `slot_of` is still a SipHash `HashMap`. |
| R1-4 `gate_open` / `pool_members` allocation | **Applies and grew:** it is now the regression (§2.4) and 27% of a PP run. Promoted to R1-0. |
| R1-5 planner TOML memoization | **Partly.** Same uncached paths. Absolute cost is small (seconds per frontier plan, ≤1 min per f1f2 main plan). |
| R1-6 `Vec` growth | **Mostly subsumed** by R1-0 (`pool_members`) and R1-K1 (radix copies). |
| R1-7 AISim interpolation patch | Unchanged. It matters more now for runs the memo cannot help (frontier cell 2.9%, P/D 5.4%). |
| R1-8 block-hash precompute | Still 2–5.6%, but hashing runs once per request submission, so there is little to save. Low. |
| R1-9 thin LTO / PGO | Unmeasured. |
| *(new)* KV radix block bookkeeping | **New #1 hotspot:** 27–58% of P = 1 runs (§2.2). |

### 3.2 Ranked list (by gain / effort)

| # | Change | Est. gain (Ir, per run) | Effort | Byte-identity risk | Files |
|---|---|---|---|---|---|
| **R1-0** | **Fix the regression.** (a) `Engine::pool_has_active(pool) -> bool` iterating `p.replicas()` with early exit; `Driver::pool_active` uses it, and no caller allocates for a test. (b) In `rt_start_fence`'s loop and `engine_step`, compute `next_external_excluding_starts()` once and reuse the value for the guard and the fence (no state changes in between). (c) `backfill_busy`: return before the map lookups when `start >=` both series' `lo`. | **ff −5.5%, lh −4.5%, pd −2%, PP −27 to −29%**, cell ~0 (removes ~10.5 G of the 12.2 G under `next_external_excluding_starts` in ff, 64 G in PP). Brings P = 1 Ir below main. | **XS** (≈30 lines) | **None:** pure queries; same values, same order | `src/simulation/engine.rs`, `spotlab/src/driver/mod.rs`, `spotlab/src/driver/runtime.rs`, `spotlab/src/driver/observe.rs` |
| **R1-2** | **Request-ID lookups:** `buf.index` → `FxHashMap<RequestId, usize>` (only get / contains / insert; no iteration). Better: carry the driver's buffer slot (`u32`) on IL `Request` / `RequestProgress` / `CommittedTokens` so `absorb_outcome` does no lookup. | **ff −9%, lh −12%, pd −8%, PP −4%, cell −14%** (≈85% of the self + `memcmp` share) | S (map) / M (slot carry) | Very low (map: no ordering involved) / low (slot) | `spotlab/src/driver/buffer.rs`, `mod.rs`, `ctx*.rs`; for the slot, `src/request/request.rs`, `src/simulation/engine/pipe.rs` |
| **R1-K1** | **Radix: one inline copy per cached block.** `CachedBlock.copies: Vec<BlockCopy>` → `SmallVec<[BlockCopy; 1]>` (or an inline first copy plus an overflow `Vec`). Removes ~21 M heap alloc/free pairs per cell run. | **cell −5%, pd −5%, ff −2.5%** (`grow_one` 2.9% + `sdallocx` 1.8% + malloc, in cell) | S | None (same copy order; "first surviving copy" unchanged) | `src/kv_cache/radix.rs` |
| **R1-K2** | **Radix: fewer lookups per block.** `release_suffix` → `has_copy` + `release_copy` does three `cached` lookups and two `workers[w]` derefs per block. Do one `get_mut` with the worker meta borrowed once per segment. In `take_free`, use `order.pop_first()` when the victim is the first entry (the LRU common case) instead of `first()` + `remove(&entry)`. | **cell −6 to −8%, pd −8 to −10%, ff −4%** (`release_copy` self 8–17%, `BTreeSet<(u64,…)>::remove` 2–3.5%) | S–M | Low: same operations in the same order; checked by goldens and the KV/radix unit tests | `src/kv_cache/radix.rs` |
| **R1-1** | **Exact memo in front of AISim** (as Dec 5): `FxHashMap<encoded per-rank aggregates, f64>`; CP pricers bypass it or memo the `PassReport`. Optionally bounded with a deterministic clear. | **ff_13h −20%, lh_13h −17%**, ff_2h −17%, PP −3%, pd −2%, cell ~0 | S | Low (AISim documents pure rank pricing; only `Ok` results are cached) | `spotlab/src/pricer.rs` |
| **R1-3** | **Observer:** `worker_gauges` into a reused buffer or a callback; `topology.slot_of` → `Vec<Option<(PoolId, usize)>>` indexed by `WorkerId` (or `FxHashMap`); `is_serving` with one slot lookup. Keep the per-bucket `+= dt` order. | **ff −6%, PP −5%, lh −3%**, pd −1%, cell ~0 (SipHash 2.9% + Vec 1–2% + repeated lookups) | S | Very low if accumulation order is unchanged | `src/simulation/engine.rs`, `spotlab/src/driver/observe.rs` |
| R1-K3 | **Radix residency as a bitset.** `HbmState.resident: BTreeSet<u32>` → a per-node bitset (`Vec<u64>`) or a run-length set. Insert/remove become O(1), and ordered scans become word scans. | cell −3%, pd −3%, ff −1.5% (`BTreeSet<u32>::remove` + insert) | M | Low if every ordered iteration over `resident` gives the same sequence | `src/kv_cache/radix.rs` |
| R1-K4 | **Radix span-level release and eviction.** Release and evict whole contiguous spans (a request's blocks are contiguous runs of a few nodes) instead of per block; free order keyed per span. | up to a further −10–20% on cell/pd | L | **Medium:** the per-block `seq` ordering in `order` drives eviction ties, so a span scheme must reproduce it exactly (or the change is re-baselined, which is round-1-incompatible) | `src/kv_cache/radix.rs`, `free_queue.rs` |
| R1-7 | AISim decode-attention interpolation on sorted `Vec`s (AISim patch next to A1/A4) | cell/pd −2–4% (these miss the memo); ff ~−1% after R1-1 | M | Medium (pinned timing model; needs AISim replay consistency) | `patches/`, AISim |
| R1-5 | Planner: memoize `tomllib` loads, `load_registry`, the provider TOML in `refund_horizon_s` and `content_id` per (path, mtime, size) | frontier plan 3.6 → ~2 s; f1f2 main ≈ −50% (est.) | S | Very low (return frozen or deep copies); PP1 planner TOMLs/IDs | `tools/planner/{catalog,ids}.py`, `plan/{cells,run_config}.py` |
| R1-9 | `lto = "thin"`, `codegen-units = 1` and/or PGO for the `sim` profile | ±5–15% (unmeasured) | S to try | Must be proven by goldens; longer burst builds | `Cargo.toml` |
| R1-8 | Block-hash chain precompute per workload line | ≤ −2% (cell) | M | Low–medium (hash inputs must match) | `spotlab/src/workload/blocks.rs` |

Not worth it: output writing (≤0.3%), flows and MemoryGraph (≤1.2%, PP), the event heap, process start.

### 3.3 Expected overall speedup per run (round 1)

Summing the items' Ir savings, with a ×0.85 haircut for Ir-vs-time mismatch and interactions:

| Run type | Items that matter | Ir removed | Expected speedup |
|---|---|---|---|
| f1f2-style 13 h (ff/lh), the bulk of f1f2-v3 CPU | R1-0, R1-1, R1-2, R1-K1/K2, R1-3 | ~50–55% | **~2x** (1.8–2.2x) |
| PP failure run | R1-0 (dominant), R1-3, R1-2, R1-1 | ~40–45% | **~1.7–1.8x** |
| P/D run | R1-K1/K2(/K3), R1-2, R1-0 | ~25–30% | **~1.4x** |
| Frontier cell (3 h, small fleet) | R1-2, R1-K1/K2(/K3), R1-8 | ~25–30% | **~1.35–1.45x** (memo useless here) |

**Suggested package:**
1. R1-0 first. It closes the convergence regression, is XS, and should land before any PP sweep.
2. Then R1-2 (map) + R1-K1 + R1-K2 + R1-3 + R1-1 as one round, with re-measurement on these five workloads (`burst_plans/pr2/pr2-perf.sh`, appendix).
3. R1-K3, R1-K4 and R1-7 only if the frontier or P/D sweeps are CPU-bound after that.

## 4. Round 2: sweep efficiency (changes what runs, never what a run computes)

**[rule]** marks items that would change a pre-declared search, sizing or statistics rule. They need the owner's OK (AGENTS.md: reduction rules are static and pre-declared, never based on eviction-run outcomes; adaptive search is deprioritized; the shape screen is deferred).

Status of the Dec 5 items on this commit:
- sizing is still lock-step (`tools/planner/sizing.py:339`);
- shards are already LPT by `horizon_s` (`runner.shard_lines`);
- the binary pin still changes with every commit (`SPOTLAB_GIT_SHA`);
- sizing probes are not carried into the FF phase;
- **new:** run identity v3 hashes input *content ids*, not paths, and `rep_seed` depends only on `(seed_base, rep)`. So two runs that differ only in `experiment` / `split` compute identical results.

| # | Change | Expected gain | Risk | Effort | Rule? |
|---|---|---|---|---|---|
| **R2-6** | **Cross-experiment run cache keyed on a simulation key:** the run.v3 identity with `experiment` / `split` (labels) removed, plus the spotlab-run sha256 and the outputs level. Reuse finished run dirs (re-labelled manifest copy) across experiments and re-plans. Concrete overlap: pp-exp1 deliberately shares `seed_base`, `t_end` and the hazard grid with f1f2-v3, so its `pp = 1` arms on shared types are f1f2-v3 runs. Measure the overlap before building. | Proportional to overlap: potentially the whole PP1 arm of pp-exp1, and re-runs of frontier/f1f2 cells across spec revisions that do not touch them | Medium: the key must exclude only pure labels (audit `identity.rs`: anything else that reaches the simulation must stay in) | M | no |
| **R2-1** | **Carry sizing probes into the FF phase** (seed the FF shards' runs dirs with the size task's runs or `merge-runs` them first), so the runner's `planner_key` skip applies | −2.1 slot-h on f1f2-v3 (Dec 5 measurement; 19% of its FF phase) | None | XS | no |
| **R2-7** | **Binary pin independent of docs-only commits:** hash Rust sources + `Cargo.lock` into `SPOTLAB_GIT_SHA` (or pin on the binary sha alone) | Avoids a full re-size per accidental commit (~3 slot-h + ~1 h wall) | Low | S | no |
| **R2-4** | **Cost-aware shards:** the shard cost model uses `horizon_s` only, but same-horizon runs vary 4.6x by shape (frontier sample 17–81 s for 3 h). Use the FF phase's measured sec/sim-hour per shape (static, from failure-free runs, so a scheduling input only), finer shards (e.g. 3x), and a pull queue across workers | Up to one shard length of makespan; no CPU change | None (pure partition of plan.jsonl) | S | no |
| **R2-2** | **Asynchronous per-unit sizing** (each unit advances when its own probes finish; decisions remain a pure function of that unit's probes) | Sizing wall ~0.95 h → ~0.5 h; slot utilization 35% → ~70% | None for results (sort sizing.json) | S–M | no |
| R2-5 | **Prefix forking** at the first policy-dependent event (policy / replace_at variants) | −5% measured (partial f1f2 shards), ~8–10% est. | High implementation risk (full engine + driver + RNG + observer clone, proven equal to fresh runs) | L | no |
| R2-8 | Process count per worker: 8 processes on 4 cores ran sizing at ~1.9x per-run wall vs ~2.8 busy slots (Dec 5) | Measure 6 vs 8: throughput, not results | None | XS | no |
| R2-3 | Better sizing start N0 / galloping descent | Probes 142 → ~70–90 (est.) | Low | S | **[rule]** (path-dependent N_min if Q is non-monotone) |
| R2-11 | Short-horizon sizing bracket, confirm at the full horizon | Sizing CPU −60% (est.) | Low | S | **[rule]** |
| R2-9 | Fewer or sequential replications | Proportional | Statistical | S–M | **[rule]** (sequential stopping is adaptive on eviction outcomes: disallowed today) |
| R2-10 | FF shape screen | Proportional to shapes dropped | Biases c_A vs c_F | S | **[rule]** (owner-deferred; listed only for completeness) |

**Expected sweep-level effect.** Sweep CPU is ~89% failure runs (Dec 5 accounting, structure unchanged), so round 1 carries over almost one for one:
- **f1f2-v3:** ~175 → ~85–95 slot-hours.
- **pp-exp1:** ~1.7–1.8x.
- **Frontier sweep** (186 runs, est. 2.3 CPU-h): ~1.4x.

Round 2's rule-free items add:
- R2-1: about −1%;
- R2-7: avoids an occasional full re-size;
- R2-4 and R2-2: cut makespan, not CPU;
- R2-6: the only potentially large one, depending on measured overlap (e.g. pp-exp1's PP1 arm).

**Overall: ~2x per f1f2/PP sweep, ~1.4x per frontier sweep**, before any **[rule]** item.

## 5. Not examined / caveats

- **No line-level attribution:** the binary has no line tables, so inlined code counts toward its caller. The R1-K2 split inside `release_copy` (lookups vs `BTreeSet` insert) is inferred from code, not measured.
- **The P/D and PP configs are hand-made** from the lh template and the PP-ladder l4 plan; they are not planner output for a real sweep spec. PP uses 3 spliced copies on 8 PP5 replicas.
- **`plan --stage main` (f1f2-v3) was not profiled** (it needs a pinned sizing.json).
- **The native 13 h walls (321 s / 308 s)** are higher than the Dec 5 burst figures (183 s / 149 s at 8 processes). Ir grew ~1.5x since then (KV radix). Host variance (up to 1.8x between workers, Dec 5) prevents a closer wall-time comparison; the Ir trend in §2.1 is the reliable one.

## Appendix: reproduce

```bash
# from a perf-r2 checkout: the script reads its templates from burst_plans/pr2/ (untracked, uploaded by burst)
mkdir -p burst_plans/pr2 && cp tools/perf/pr2/pr2-* burst_plans/pr2/ && tools/burst/stamp.sh
burst run --wait --max-hours 2 -- bash burst_plans/pr2/pr2-perf.sh
burst collect RUN --outputs     # ~/logs/burst/RUN/tasks/t0000/out/pr2/{progress.log,cg_*.out.gz,prof_*.txt,...}
```

The raw data of this survey is in `~/logs/burst/e3f2c280bf2440d9a92cf9ef1071e6f4/tasks/t0000/out/pr2/`:
- callgrind `.out.gz`, `_incl` / `_self` / `_tree` annotations;
- native `time -v` logs and `timing_*.json`;
- `instr_*.err` (pricer counts);
- `prof_*.txt` (Python).

The regression baseline is `~/logs/burst/98cde0cc59ed44b3af4f6d1d0bbdad24/tasks/t0000/out/perf/cg_new_{ff,lh}_2h.out`.
