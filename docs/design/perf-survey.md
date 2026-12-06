# Performance survey: round 1 (measure and propose)

Status: survey only, no code changed. Base: `a5ca97f` (origin/main, 2026-12-05). Author: perf-survey agent.

This survey supports the two performance-engineering rounds in HANDOFF.md §3 (item 3):
1. **Round 1:** behaviour-preserving speedups. Outputs stay byte-identical, guarded by `tools/goldens/pp1_reference.py check` and `spotlab/tests/golden.rs`.
2. **Round 2:** sweep efficiency. It may change *what runs*, never *what a run computes*.

**Headline:**
- A sweep-typical run spends ~1/3 of its time in AISim pricing, ~1/5 in string-keyed request lookups in the driver, and ~1/8 in per-event observer integration.
- The scheduler, KV/radix and output writing are each under 5%.
- Five round-1 changes (§3, R1-1 to R1-5) should give an estimated **~2x per run** (range 1.8-2.5x) with low byte-identity risk.
- At the sweep level, simulation dominates: 89% of f1f2-v3 CPU goes to failure runs. The overheads are:
  - duplicated sizing probes (2.1 slot-hours);
  - lock-step sizing at 35% utilization;
  - host-speed variance between Colab workers (up to 1.8x);
  - the planner's main stage (99 s, 60% of it TOML re-parsing).

## 1. Setup and method

**Machine.** The agent-hub server: 8 threads, 15 GiB RAM, load average 4–10 from other agents throughout. Absolute local wall times are therefore noisy (±15%); instruction counts and ratios are not.

**Burst workers.** Colab high-mem, "8 vCPU" = 4 physical cores × 2 hyperthreads (`lscpu` of a standard 2-vCPU worker shows 1 core × 2 threads; `~/logs/burst/fe5be1a0…/tasks/t0000/out/lscpu.txt`).

**Binary.** `spotlab-run` built with debug line tables and no other change:

```bash
CARGO_PROFILE_SIM_DEBUG=line-tables-only CARGO_PROFILE_SIM_STRIP=none \
  tools/cargo_shared.sh build --profile sim -p spotlab --bin spotlab-run
```

The env override keeps `opt-level = 3`, `codegen-units = 16` and `lto = false`. Line tables do not change codegen.

**Run inputs.** Real f1f2-v3 run configs from the Dec 3 burst sweep, with paths relocated (`/content/burst/src` → worktree, `/content/burst-data/spotlab-inputs` → `data/`):

| Run | Source | Shape | Horizon | Notes |
|---|---|---|---|---|
| `ff` | `~/logs/burst/fbbe1e59…/t0000/out/runs/fe3c2e89d6bd1246` | p5en.48xlarge TP2 × 16, spot 1.0 | t_warm 1 h, t_end 13 h | failure-free, median FF wall |
| `lh` | `~/logs/burst/f9b22ae3…/t0004/out/runs/30530285905d1ef5` | p5en.48xlarge TP2 × 12, spot 0.67 | 13 h | long-horizon, h = 10/inst-day, regime_compound_k2, drain@notice |

Both reproduce the burst runs' `sim_s` exactly on current main (46887.2188 and 50397.1206 s). The workload is mooncake-conversation c131072, 15 spliced copies, aggregated Llama-3.1-70B BF16, AISim timing (`02a27454843415a7.bin`). Output level `standard` (default).

**Profiler.** `perf` is unavailable: `kernel.perf_event_paranoid = 4` and there is no sudo. Instead:
- **Callgrind** (valgrind 3.22, unpacked from the Ubuntu .deb into the scratchpad, no install) on 2-hour versions of `ff` and `lh` (`t_end_s = 7200`). Instruction counts (Ir) are exact, inclusive, with exact call counts.
- A **temporary, uncommitted instrumentation patch** to `AisimPricer::price_ms`. It counts calls, distinct query keys and time spent in the pricer. It was built, used and reverted (`git checkout spotlab/src/pricer.rs`).
- `/usr/bin/time -v` for wall time and RSS.
- The runs' own `timing.json`.
- **Burst data:** `~/logs/burst/*/results.jsonl`, task logs, `burst status <run>`, and the 2,664 `timing.json` files from five sweep runs.

```bash
VALGRIND_LIB=$V/usr/libexec/valgrind $V/usr/bin/valgrind --tool=callgrind --cache-sim=no --dump-instr=no \
  --callgrind-out-file=cg_ff2h.out ./spotlab-run-dbg ff_2h.toml out/
callgrind_annotate --inclusive=yes cg_ff2h.out; callgrind_annotate --tree=caller --inclusive=yes cg_ff2h.out
```

Scratch scripts (agg.py, summ.py, prefix.py, the instrumentation patch generator instr.py) stayed in the session scratchpad. They are not part of this commit.

## 2. Measurements

### 2.1 Simulator: one run

**Native, full horizon** (local, noisy box):

| Run | Wall | User CPU | sim-s / wall-s | Peak RSS | `outputs_write_s` | Burst wall (same run) |
|---|---|---|---|---|---|---|
| `ff` (13 h) | 189 s | 175 s | 248 | 347 MiB | 0.55 s (0.3%) | 183 s (8 procs on 4 cores) |
| `lh` (13 h) | 187 s | 157 s | 270 | 358 MiB | 0.85 s (0.5%) | 149 s |

**Fixed per-run cost** (process start, run.toml and provider load, AISim spec deserialization and perf-table load, workload load, and 2 simulated minutes): **1.33 s** wall, 65 MiB RSS (`t_warm_s = 60`, `t_end_s = 120`, three repeats 1.34–1.36 s). That is <1% of a sweep run.

**Hotspots, `ff` 2 h, callgrind** (124.1 G Ir; inclusive unless marked "self"):

| Inclusive Ir | Component | Notes |
|---|---|---|
| 58.4% | `Engine::step` | |
| 42.5% | `Engine::price_step` → `ComputeEngine::step_cost_ranked` | |
| **38.2%** | **`AisimPricer::price_ms` (3,078,009 calls)** | one call per replica pass |
| 36.2% | AISim `Engine::rank_pricing` (memo lookup) | |
| **33.1%** | **AISim `price_rank` (2,823,961 calls = memo misses)** | **AISim's 4096-entry clock memo hits only 8.3%** |
| 22.6% | `AttentionTable::query_generation` (14.1 M calls) | decode-attention interpolation; `grid_interior` 13.8%, kd-tree 9.4% |
| 19.6% | `Driver::dispatch_engine` → `absorb_outcome` 19.3% (3.1 M calls) | |
| **~17.7%** | **request-ID lookups in `absorb_outcome`** | `buf.idx(&p.request_id)` on `BTreeMap<RequestId, usize>` for every progressed request: 424 M string comparisons (`slice::cmp` 10.2% self + libc `memcmp` 7.5%) |
| **12.1%** | **`Observer::integrate` (3.1 M calls, one per event)** | `Engine::worker_gauges` (allocates a Vec per call) 4.8%; `Engine::worker_state` with SipHash on `u32` (24.6 M calls) 3.4% |
| 4.6% | `Driver::gate_open` → `Engine::pool_members` 4.4% | collects a `Vec<(WorkerId, WorkerState)>` per event, only to test activity |
| 5.4% | `RawVec::finish_grow` / jemalloc realloc | `Vec` growth; `dataset::Message` 1.5%, `(String, f64)` 0.4% |
| 3.8% | `Scheduler::schedule_step` (3.08 M calls) | scheduler passes are cheap |
| 3.1% | `workload::blocks::to_il_request` (block hashes at submit) | |
| <1% each | event heap, KV manager / radix, flows (failure-free), output writing, Parquet/zstd | |

**The same split, natively** (instrumentation timer, full horizon): the pricer takes 65.9 s of `ff` and 52.8 s of `lh`, i.e. **29–35% of wall**, in line with the 38% of Ir.

**`lh` 2 h, callgrind:** see §2.1a. In the native timings, eviction runs cost the same as FF runs to within noise. Hazard (3/10/30 per instance-day) does not move the sweep's median wall: 146/150/147 s. Recovery, flows and policy code are therefore not first-order.

### 2.1a Eviction run (`lh` 2 h) callgrind

**Not completed.** The callgrind run was stopped when the survey was wound down (coordinator request). The native instrumented data for `lh` are in §2.2–2.3:
- the pricer is 28% of wall;
- 15.1 M calls, 89% distinct-key reuse.

Wall is the same as FF, so the hotspot ranking is expected to carry over, but that is *suspected*, not measured. Resume command: `docs/design/reviews/perf-survey-handoff.md`.

### 2.2 How cost scales

All 2 h FF unless stated. Instrumented binary, local:

| Variant | Wall | Pricer calls | Distinct keys | Peak RSS |
|---|---|---|---|---|
| base (16 replicas, 2 h) | 33 s | 3.08 M | 634 k | 221 MiB |
| 4 h horizon | 73 s | 6.15 M | 774 k | 273 MiB |
| 13 h horizon (native, uninstrumented) | 189 s | 19.9 M | 1.17 M | 347 MiB |
| 8 replicas (overloaded) | 14 s | 0.83 M | 704 k | 223 MiB |
| 32 replicas | 37 s | 3.29 M | 605 k | 226 MiB |
| `lh` 2 h / 4 h / 13 h | 36 / 62 / 187 s | 3.13 / 5.19 / 15.1 M | 0.91 / 1.15 / 1.63 M | 261 / 367 / 358 MiB |

- **Horizon:** cost is linear after warm-up, ~14–20 wall-s per simulated hour (≈ 1.5 M passes per simulated hour at 16 replicas). RSS grows with horizon (request records and time series): ~220 MiB at 2 h, ~350 MiB at 13 h.
- **Fleet size:** cost tracks *passes*, not instances. An underloaded fleet runs more, smaller passes but the total grows sublinearly (16 → 32 replicas: +7% passes). An overloaded fleet runs fewer, longer passes. In the f1f2-v3 sweep, the correlation of run wall with replica count is 0.07 (main) and 0.3 (FF), because sizing keeps per-replica load similar.
- **Request rate:** the sweep keeps the offered rate fixed (15 spliced copies) and `copies` does not change the rate inside a window, so rate was not varied directly. Cost is expected to scale with passes, which grow with the number of concurrently busy replicas, not with the number of requests.
- **Hazard / policy:** no measurable effect (see above).

### 2.3 Pricer: AISim calls and memoization

- **One AISim query per replica pass:** ~1.5 M per simulated hour at 16 replicas. Full `ff`: 19.9 M; full `lh`: 15.1 M. 98.6% are decode-only passes; 1.3% mixed; 0.1% prefill-only.
- **AISim's own rank memo** (`RANK_MEMO_CAPACITY = 4096`, clock) **hits 8.3%** (2 h `ff`: 3,078,009 lookups, 2,823,961 `price_rank` misses). Decode keys change every pass because the summed context grows by the batch size, so a 4096-entry working set thrashes.
- **Distinct query keys per run** (SpotLab's 5 aggregates per rank; AISim's own key is the same or coarser):

  | Run | Calls | Distinct keys | Hit rate of an unbounded exact memo |
  |---|---|---|---|
  | 2 h `ff` | 3.08 M | 634 k | 79% |
  | 13 h `ff` | 19.9 M | 1.17 M | **94%** |
  | 13 h `lh` | 15.1 M | 1.63 M | **89%** |

  Keys recur across the horizon because the workload is stationary: the same (batch, Σcontext) pairs come back.
- **Bit-for-bit safety.** AISim documents rank pricing as "a pure function of its key, so a hit returns exactly what the dispatch would" (`perfmodel/engine/runtime.rs` near `RANK_MEMO_CAPACITY`). SpotLab never reads AISim's provenance accumulator (the only side effect a memo hit replays). An exact memo keyed on the full encoded query therefore returns identical `f64`s.
- **Batching** does not help. Each pass's price sets the next event time, so queries cannot be deferred or vectorized across passes. The win is caching, not batching.

### 2.4 Planner

Local, current main (`--timing-dir data/timing/specs --systems … --no-refstats`):

| Stage | Wall | Notes |
|---|---|---|
| `plan --stage shapes` | 1.5 s (160 MiB) | on burst the task took 165 s, of which 160 s was the cold `cargo build` in `task.sh` |
| `plan --stage main` (3,568 runs) | **99 s** (85 s user, 185 MiB) | burst: 116 s task incl. an 18 s build |
| `size` | 0.95 h wall on 8 slots (burst) | 142 probes, 35% slot utilization (§2.6) |
| `run` per-run Python overhead | negligible | subprocess launch |

`cProfile` of `plan --stage main` (`python -m cProfile -o plan_main.prof -m tools.planner plan … --stage main`):
- **59 s of 99 s is `tomllib.loads`:** 12,155 parses of the same few files.
- `catalog.load_registry`: 8,098 calls, 35.8 s.
- `cells.refund_horizon_s`: 4,048 calls, 24.8 s (reloads the provider TOML per candidate).
- `run_config.engine_section`: 22.2 s.
- `ids.snapshot_inputs` / `content_id`: 10.6 s (re-hashing the same input files; 37 k `Path.resolve` calls).

The main plan used a scratch copy of the Dec 3 sizing.json with the current spec/commit/binary hashes, for timing only.

### 2.5 Burst overheads (queue, setup, build vs compute)

From `burst status <run>` and results.jsonl for the f1f2-v3 and avail-stage1 sweeps:

| Item | Measured |
|---|---|
| Environment setup (cached env restore) | 0.3–2.3 s per worker |
| `task.sh` binary build (incremental, warm target dir) | 15–29 s typical, 78 s once, 160 s cold |
| Run wall vs busiest worker's task time (= queue + start + tail) | FF: 0.568 h vs 1,958 s (~87 s extra); size: 0.961 h vs 3,407 s (~54 s); stage1: 3.033 h vs 10,748 s (~170 s) |
| In-shard slot utilization (Σ run wall / (8 × task wall)) | FF 0.948, main 0.981, stage1 0.983, **size 0.348** |
| Host speed variance | equal shards: main w0 4,654 s vs w1/w2 ~2,450 s (1.8×); stage1 w0 6,996 s vs ~10,600 s (0.66×) |
| Hyperthreading | sizing (2.8 busy slots on average) ran the same runs in 76 s median vs 145 s at 8 slots. Throughput is still higher at 8 slots (0.055 vs 0.037 runs/s per worker) |
| Memory | avail-stage1 `profile`: avg 2.8 GB, **transient peak 38–39 GB** on two of three workers (cause not identified; runs are 0.35–0.41 GB each) |

Queue, setup and build add a few minutes per sweep run, i.e. <2% of a multi-hour sweep. They are not worth optimizing beyond what §3 lists.

### 2.6 Where a sweep's CPU-hours go (f1f2-v3, measured on burst)

The main sweep (`f9b22ae3`) completed 8 of its 24 shards (1,096 of 3,288 failure runs) before it stopped. The failure-phase total is extrapolated from the measured mean (170.8 slot-s per run). A slot-hour is one runner process on one hyperthread of an 8-slot (4-core) Colab worker.

| Stage | Runs | Slot-hours | Share | Notes |
|---|---|---|---|---|
| Failure runs (long_horizon) | 3,288 | **156.0** | 88.9% | 170.8 s mean; flat in hazard and fleet size |
| Failure-free runs | 280 | 11.2 | 6.4% | 56 of them (2.1 slot-h) re-ran sizing probes with identical results |
| Sizing probes (compute) | 142 | 2.6 | 1.5% | |
| Sizing idle slots (lock-step) | – | 5.0 | 2.8% | 0.95 h wall × 8 slots − 2.6 |
| Planning (shapes + main) | – | ~0.05 | <0.1% | |
| Builds (33 tasks) | – | ~0.3 worker-h | – | whole worker, not slots |
| **Total** | 3,710 | **~175** | | ≈ 22 worker-hours ≈ 88 physical-core-hours |

**Within a run** (both callgrind profiles agree to within a few points):

| Part | Share |
|---|---|
| AISim pricing | ~35–38% |
| Request-ID string lookups | ~18% |
| Observer integration | ~12% |
| `gate_open` allocation | ~4–5% |
| `Vec` growth | ~5% |
| Scheduler | ~4% |
| Workload submit and block hashing | ~3% |
| Output writing | 0.3–0.5% |
| Fixed per-run setup | <1% |
| Other engine stepping | the rest |

### 2.7 Sweep-level duplication

- **Failure-free siblings:** already collapsed by `[search].ff_rebill` (one FF run per serving group, re-billed). The 280 FF runs carry 12 siblings each.
- **Sizing probes vs FF phase:** the probes were written to the size task's runs dir. The FF shards started from an empty runs dir, so 56 probes whose `planner_key` equals a main-plan FF run were executed **twice**, with identical `sim_s`. That is 2.1 slot-h (19% of the FF phase).
- **Shared warm-up / pre-divergence prefix.** Runs that differ only in `policy` / `replace_at` are identical until the first notice. Over the 1,096 measured failure runs:
  - 894 groups (only partial shards were measured, so groups are under-filled);
  - median first notice at 16% of t_end (p25 9.5%, p75 36%).
  
  Running each group's prefix once would save **5.1%** of failure-run time here, and perhaps ~8–10% on the full plan, where the headline cell carries 5 policy tables per sizing point. Across spot fractions the eviction draws differ, so there is no shared prefix beyond warm-up (t_warm = 1 h = 7.7% of t_end).
- **Identical runs across experiments:** `run_id` hashes the whole run.toml, including `experiment` and absolute input paths. Runs shared between experiments (e.g. avail-bracket vs f1f2-v3 at the same cell) are therefore not reused today.

## 3. Ranked opportunities

Gains are per-run wall unless stated. "Est." means derived from instruction shares and native timer shares, not from an implemented change. Ir shares are not exactly time shares: memcmp-heavy code and cache-missy interpolation weigh differently. Byte-identity risk applies to round 1. Every round-1 item must pass `pp1_reference.py check` plus `golden.rs` (and the planner TOML/ID part of the PP1 reference for P items).

### Round 1: behaviour-preserving

| # | Change | Expected gain (basis) | Byte-identity risk | Effort |
|---|---|---|---|---|
| **R1-1** | **Exact memo in front of AISim** in `AisimPricer::price_ms`: `FxHashMap<[per-rank (num_prefill, Σprefill, Σprefill_kv, rows, kv)], f64>`, keyed on the *encoded* `ForwardPassMetrics` (or on `RankBatch` aggregates plus dispatch). CP-rows pricers bypass it, or memo the `PassReport` so `AtomicCpCounters` still record per pass. Optionally bounded (e.g. 2 M entries, deterministic clear-on-full). Alternative: raise AISim's `RANK_MEMO_CAPACITY` via a patch, but its entries hold `Arc<RankPricing>` with operation vectors, so memory is much larger. | **−25 to −31% wall** (est.). The pricer is 29–35% of native wall; misses fall from 92% of calls to 6% (FF) / 11% (LH); hits cost one hash lookup. ~60–80 MB extra RSS per run (≤1.6 M entries × ~48 B). | **Low.** Pure-function contract documented by AISim. Errors are not cached (only `Ok`). Golden + PP1 check. | S (½ day) |
| **R1-2** | **Request-ID lookups:** replace `buf.index: BTreeMap<RequestId, usize>` with `FxHashMap` (only `get` / `contains_key` / `insert` are used; no iteration, see `buffer.rs:244–310`, `ctx.rs:197,468`). Better: carry the driver's buffer index through IL (`Request` gets a `u32` slot) so `absorb_outcome` does no lookups. | **−15 to −18%** (est.; 7.5% memcmp + 10.2% slice compare + 1.6% btree search, 424 M compares per 2 h run) | **Very low** for the HashMap swap (no iteration order involved). Low for the index carry. | S (map) / M (index carry) |
| **R1-3** | **Observer per-event work:** `Engine::worker_gauges` without a `Vec` (iterator or a reused buffer); `worker_state` / `topology` maps with `FxHash` instead of SipHash; `is_serving` without repeated hash lookups. Keep the exact `+= dt` sequence per bucket. | **−7 to −10%** (est.; integrate is 12.1%, of which allocation + SipHash ≈ 8%) | **Very low** if the float accumulation order is unchanged. Do *not* batch `dt`s across events; that changes rounding. | S |
| **R1-4** | **`gate_open`:** `pool_active` via an iterator `any(...)` instead of `pool_members()` collecting a `Vec` per event (3.1 M allocations per 2 h). Same for other per-event `pool_members` callers. | **−4%** (Ir 4.4%) | None | XS |
| **R1-5** | **Planner TOML memoization:** cache `catalog.load_registry`, the provider TOML in `refund_horizon_s`, `engine_section` inputs and `content_id` file digests per (path, mtime, size) within one planner process. | `plan --stage main` **99 s → ~35 s** (est.; 59 s of TOML parsing, 10 s of re-hashing) | **Very low**, as long as cached values are not mutated (return deep copies, or freeze them). Guarded by the PP1 planner TOMLs and IDs. | S |
| R1-6 | `Vec` growth in hot paths: `with_capacity` / reuse for `dataset::Message` vectors, per-pass progress / committed vectors, `(String, f64)` lists. | −3 to −5% (est.; finish_grow + realloc 5.4%) | None | S |
| R1-7 | AISim decode-attention interpolation (`PreparedGrid::query_value` / `grid_interior` use `BTreeMap` search plus a kd-tree): sorted-`Vec` binary search with the same interpolation arithmetic. Shipped as an AISim patch next to A1/A4. | −5 to −10% *before* R1-1. Only ~1–2% after R1-1, since misses drop to 6–11% | Medium: touches the pinned timing model. Needs AISim replay consistency, not just goldens. | M |
| R1-8 | `full_block_hashes` at submit (3.1%): the hash chain is per request and per copy namespace; precompute per workload line and re-key per copy only if the key schema allows. | −2% | Low–medium (hash inputs must match exactly) | M |
| R1-9 | Build `sim` with `lto = "thin"` / `codegen-units = 1` / PGO | ±5–10% (unmeasured) | **Not byte-identity-safe a priori.** Float ops are unchanged by LTO in Rust (no fast-math), but must be proven via goldens. Slower builds on burst (every task rebuilds). | S to try |

Combined R1-1 to R1-4 remove an estimated 50–60% of instructions. Allowing for Ir-vs-time mismatch, expect **~2× per run (1.8–2.5×)**, i.e. f1f2-v3 at ~85–95 slot-hours instead of ~175.

Not worth doing in round 1:
- output writing and Parquet/zstd (0.3–0.5%);
- process start and spec deserialization (1.3 s per run, <1%);
- the event heap and KV/radix (each <1%);
- scheduler passes (3.8%).

### Round 2: sweep efficiency

These may change *which* runs execute or *when*; never a run's result. Items marked **[rule]** would change a pre-declared search, sizing or statistics rule and need the owner's OK (AGENTS.md: reduction rules are static and pre-declared, never based on eviction-run outcomes; adaptive search is deprioritized; the shape screen is deferred).

| # | Change | Expected gain (basis) | Risk | Effort | Rule change? |
|---|---|---|---|---|---|
| **R2-1** | **Carry sizing probes into the sweep.** Seed each FF shard's runs dir with the size task's runs (or `merge-runs` them first), so the runner's existing `planner_key` skip applies across burst runs. | −2.1 slot-h per sweep (19% of the FF phase; measured) | None (the same runs are skipped, not changed) | XS (runbook + `task.sh run --seed-runs`) | no |
| **R2-2** | **Asynchronous sizing per unit.** Each unit advances as soon as its own probes finish, instead of global lock-step rounds. Decisions are already a pure function of each unit's own probes, so N_min is unchanged. | Sizing wall 0.95 h → ~0.5 h (est.: the critical path is the 17-round descent of one unit at ~90 s per round; other units fill idle slots); utilization 35% → ~70% | None for results; sizing.json probe order may differ (sort it) | S–M | no |
| **R2-3** | **Better sizing start N0.** The saturated 1-unit capacity probe under-estimates per-unit throughput on small-HBM shapes by ~3× (g7e.48xlarge TP4: N0 = 26, capped at 24, vs N_min 8), so 4 of 9 shapes then descend one size per round (up to 17 rounds). Options: (a) capacity probe at n_cap = 2–4; (b) galloping descent (p−1, p−2, p−4, … then bisect) instead of p−1 steps. | Sizing probes 142 → ~70–90; rounds 19 → ~6–8 (est.) | Low in practice | S | **[rule]**: `smallest_passing_with_failing_predecessor` takes the first boundary found, so with non-monotone Q a different path can return a different N_min. Needs the owner to accept a new rule version (v2) or a monotonicity assumption |
| **R2-4** | **Dynamic work distribution across workers.** Finer shards (e.g. 72 instead of 24) pulled from a queue, longest-expected-first within a shard (LPT ordering by the shape's measured FF sec/sim-hour). This removes the slow-host tail: one worker ran 1.8× slower for a whole shard. | Up to ~1 shard length (40–75 min) of sweep makespan; no CPU change | None (shards are pure partitions of plan.jsonl) | S | no |
| **R2-5** | **Prefix forking.** Snapshot engine + driver state at the first policy-dependent event (first notice) and fork the policy / replace_at variants from it. | −5% measured on partial shards; ~8–10% est. on the full plan | **High implementation risk**: needs a full state clone of engine, driver, RNG streams and output buffers, plus a proof that forked runs equal fresh runs byte for byte | L | no (results identical by construction, if proven) |
| R2-6 | **Content-addressed cross-experiment run cache.** Key on a semantic projection of run.toml (excluding `experiment`, `split`, labels, absolute paths; including input content IDs) + spotlab-run sha256 + outputs level; reuse identical runs across experiments and re-plans. | Depends on overlap: large when re-running a sweep after a docs-only commit would otherwise invalidate the binary sha (§3 of burst.md: the sha changes with every commit), and for robustness and bracket variants that share cells | Medium (the key must capture every input that affects the run) | M | no |
| R2-7 | **Decouple the binary pin from docs-only commits.** Hash only Rust sources + Cargo.lock into `SPOTLAB_GIT_SHA`, or pin on the binary sha alone. Then a docs commit between `size` and `run` does not force a re-size. | Avoids a full re-size (~2.6 slot-h + ~1 h wall) per accidental commit | Low | S | no |
| R2-8 | **Fewer, paired replications** (common random numbers already pair c_A and c_F per rep). Choose n_rep from a pre-registered variance target measured on the FF phase. | Proportional to reps dropped (4 → 3 would be −25%) | Statistical: changes confidence intervals | S | **[rule]**: changes the pre-declared rep count |
| R2-9 | **Sequential replication stopping** (add reps for a candidate only while its regret CI straddles a decision threshold) | Large in principle | Outcome-adaptive on eviction runs | M | **[rule]**: adaptive, uses eviction outcomes; currently disallowed |
| R2-10 | **FF-based static pruning** ("shape screen"): drop shapes whose failure-free $/token exceeds the best by more than a pre-declared margin, decided before any failure run | Proportional to shapes dropped | Biases the c_A vs c_F comparison, which is the owner's stated concern | S | **[rule]**: deferred by the owner. Listed for completeness only |
| R2-11 | **Short-horizon bracketing for sizing.** Bracket N_min with 2–4 h probes, then confirm only N_min and N_min − 1 at the full horizon (decision only on full probes). | Sizing CPU −60% (est.) | Low | S | **[rule]**: which N are evaluated depends on short-probe outcomes (path dependence as in R2-3) |

**Smarter search within the current rules** (no rule change):
- R2-1, R2-2, R2-4, R2-6 and R2-7 change only scheduling and reuse.
- R2-5 is result-identical by construction.
- Static, pre-declared reductions can be extended in the spec's `[budget].reduction_rules` and `[search]` levers, as long as they are fixed before any failure result and do not read eviction-run outcomes. For example: policy tables only at the headline cell (already lever 2), fewer headroom sizes off-headline, or fewer hazard cells for dominated shapes declared from static shape properties.

**Needs an owner decision:** R2-3 and R2-11 (sizing-rule version), R2-8 (rep count), R2-9 (adaptive stopping), R2-10 (shape screen).

## 4. Suggested order

1. **Round 1, one package:** R1-1 + R1-2 (map swap) + R1-3 + R1-4. All are small, all are in `spotlab/src/pricer.rs`, `spotlab/src/driver/{buffer,mod,observe}.rs` and `src/simulation/engine.rs` accessors.
   - Measure again with callgrind on `ff_2h` / `lh_2h` (the commands above).
   - Gate on `pp1_reference.py check` + `golden.rs`.
   - Then R1-5 (planner, independent files) in parallel, and R1-6 if the profile still shows growth.
2. **Round 2, cheap and rule-free:** R2-1, R2-2, R2-4 and R2-7 before the f1f2-v3 rerun.
   - Raise R2-3 / R2-11 / R2-8 to the owner as rule questions.
   - R2-5 and R2-6 only if the rerun budget is still tight after round 1.
3. **Investigate separately:** the transient 38 GB worker memory peak in avail-stage1 (§2.5). It is not a run, since runs peak at ~0.4 GB. Check the runner's `--mem-cap-mb 40000` accounting and the merge/collect step.
