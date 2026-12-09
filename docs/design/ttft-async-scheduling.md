# TTFT at unsaturated load: vLLM async scheduling (evidence and design)

Status: **round 2**, after the adversarial review (hub job `79bd5c3b`, findings 1–8, §6), with the round-2 review's fixes (§7). Single-stage async scheduling is **implemented as an opt-in** (`[engine.scheduler] async_scheduling = true`). The default stays sync, and **flipping it is not proposed**. This follows `docs/design/ttft-diagnosis.md` (R2) and `docs/design/ttft-residuals.md`.

**Verdict.**
- **The mechanism is source-verified.** vLLM 0.32 runs single-stage engines with a second batch formed behind the running one (§1). SpotLab now models this as an option. It matches AISim's async replay **to under 0.05 ms** in median TTFT on identical timestamped arrivals (§3.3).
- **The cost of the mechanism depends on the arrival pattern.** Replaying the sync run's own engine arrival times (rounded to 1 ms), async adds **0 to +25 ms** to the median TTFT at the seven points (+14 to +25 ms at the five with C ≥ 32). That range is specific to those replayed timestamps; it is not a bound for open-loop arrivals in general (§3.2). In SpotLab's zero-turnaround closed loop it adds a full prefill-bearing step (**+87 ms** at TP4 8k, **+227 ms** at TP1 8k), because sessions re-arrive in phase and all miss the same queued prompt batch (§3.2). The first-round "+1 step everywhere" was largely a closed-loop phase effect.
- **No mechanism or combination fits all seven published points within ±10%.** The three candidates (A async, F in-request frontend, B 16k budget) and their combinations cannot be separated using published medians alone (§3.1). **No attribution of the published gap is claimed.**

## 1. What async scheduling does (vLLM v0.32.0, `5df63a72`)

Paths are under `vllm/`.

**Queue depth.** With async on, `config/vllm.py:577-587` sets `max_concurrent_batches = 2` at P = 1. Async is on by default in 0.32 (`:1585-1644`) except for the listed exclusions. Those include PP with the V1 runner and some speculative methods.

**Engine loop** (`v1/engine/core.py`):
- `step_with_batch_queue` (`:698-806`) first tries to **form** a batch (`scheduler.schedule()`) and **submit** it (`execute_model(non_block=True)`).
- It returns at once while the queue has room. Otherwise it blocks on the **oldest** batch and runs `update_from_output` for it (the **retirement**).
- `run_busy_loop` polls the input queue between `step_fn` calls (`:1547-1617`).

The resulting rules, which SpotLab implements:
1. **Poll.** An arrival can join a formation only if it reached the engine core before that formation's poll. An arrival exactly at a retirement instant joins the formation made at that instant, because vLLM polls before it schedules.
2. **Formation.** The batch is formed while the previous one computes. Running requests take the token budget first (`scheduler.py:657-720`); waiting requests get what remains.
3. **Missing a formation costs the queued batch's compute time.** A busy-engine arrival that misses an already-formed **non-empty** batch waits for that batch to compute. This is not a fixed step. It is the duration of whatever pass was queued, which may be a short decode pass.
   - An **empty** lookahead costs no GPU time. Example: under `max_tokens`, the finishing request is skipped, so nothing is formed.
   - Running-first budget pressure can push admission back further.
4. **Publication.** A first token is published at the retirement of its own sampling batch. It does not wait for the next GPU batch.
5. **Chunked prefill.** A chunked prefill advances its scheduled frontier at formation (`async_scheduler.py:25-57`; placeholders only for non-chunk rows). Its chunks therefore run back to back.
6. **Closed-loop successors.** A successor reaches the core after frontend and client processing, so its position relative to the next poll depends on those delays. That interaction is what §3 measures.

The PR that introduced async, [vllm#19970](https://github.com/vllm-project/vllm/pull/19970), says async "slightly increases TTFT … because incoming requests must wait for an additional scheduling step". The scheduler mechanism is source-verified for the November-release class. The scheduler flags used for the March 2026 hub records are **unknown**.

## 2. Implementation (opt-in)

| Piece | Where |
|---|---|
| `async_scheduling: Option<bool>`, `async_stop` (`eos` default \| `max_tokens`) | `src/config/scheduler.rs` |
| One resolver for mode and stop rule, used by the pipe, the scheduler (retirement and cleanup), the spec check and the stop cap | `SchedulerConfig::runner()`, `::async_stop()` |
| Field checks on the config as written (before normalisation, so an explicit `false` is checked too): a stop rule needs async; any spelling of `async_scheduling` excludes every `[scheduler.pipeline]` key (runner, `async_stop`, ...); async excludes SGLang `overlap_schedule` | `::validate_async()`, called by the driver (`EngineConfig::for_role`), `--mode ff` and IL topology construction |
| Normal form: `false` is unset; `true` carries its stop rule. Applied to parsed configs (v3 identity) and to v2 raw-TOML ids | `::normalize_async()`, `driver/config/identity.rs` |
| IL refusals: PP pools, DP-attention, KV memory tiers (`build_pool`); P/D pools, either role (`from_disagg_per_pool_with_pp`); speculative decoding, named by the knob that asked for async (`enable_speculative_on`) | `src/simulation/engine.rs` |
| Driver refusals for an explicit `true`: P/D roles, PP roles, DP-attention, speculative decoding, KV memory tiers. Refused, never silently run sync | `spotlab/src/driver/config.rs` |
| Manifest `scheduling` entry (mode, requested = effective, Q = 2, stop rule, label), only when opted in, in run manifests' engine entries and in the `--mode ff` manifest. Sync manifests (both) are byte-identical | `driver/build/manifest.rs` `scheduling_manifest` |
| Batch formation time: `IterationInfo::submitted_time`. `passes.parquet` `start_s` is now the submission time, as the schema documents; under async `--passes` also records engine stage times, so `step` is set and `pass_stages.compute_start_s` is the compute start. Sync and PP passes are unchanged. `analysis/pp_trace.py` refuses async runs (config key or manifest label) | `engine/pipe.rs`, `driver/passes.rs`, `driver/mod.rs` |
| `--mode ff` accepts the same keys, with the same field checks and refusals | `spotlab/src/ff.rs` |

**Ids.**
- Legacy and explicit-sync configs keep their ids.
- `true` and `true` + `"eos"` share an id; `"max_tokens"` gets a different id. This is tested.
- Pools that shrink to one stage keep the PP runner they were configured with. Existing test: `pp_variant_p1_of_an_async_pool_keeps_the_prompt_refusal`.

**Tests added** (`src/simulation/engine/pipe_tests.rs`, `migration_tests.rs`, `driver/build/manifest.rs`):
- the knob resolves to Q = 2 (sync stays Q = 1), and normalisation and exclusivity hold;
- every refusal, in IL (PP, DP-attention, KV tiers, P/D either pool, field conflicts, speculation) and in the driver and `--mode ff` (P/D, PP, DP-attention, speculation, KV tiers, `overlap_schedule`, a stop rule without async, explicit `false` with a pipeline runner, `true` with a pipeline `async_stop`);
- idle arrival: formed at once, never delayed;
- mid-pass arrival: waits for the queued batch;
- exact-boundary arrival: joins that formation, both when the arrival pops first and when the retirement pops first behind the driver's external fence;
- a closed-loop successor submitted only after its predecessor's completion is observed: it misses the formation made at that retirement (sync and async) and, under async, also waits for the queued batch;
- feedback arrival: the `max_tokens` lookahead is empty and adds no delay, while under `eos` the successor waits behind one wasted decode, and its own lookahead is wasted too;
- capped last token: nothing is wasted;
- a budget-limited chunked prefill runs its chunks back to back;
- running-first budget pressure pushes admission back;
- a kill in mid-pass, 1 µs before, tied with and 1 µs after a retirement, with a queued, never-started prefill of a second request: committed exactly once, each failed request's outputs and KV state (none: the replay recomputes), the cut pass (only the computing one, no progress), no stale report after the kill, no KV held, and a clean replay on a replacement;
- `two_phase` migration under async on an aggregated two-worker pool: both queued batches drain before the freeze, phase 1 copies the retired frontier, the delta is non-empty and small, and all tokens commit once on the destination; also started with the retired frontier on a block boundary;
- v2 and v3 id spellings (an emptied scheduler table included), manifest `scheduling` presence and absence, and `passes.step` under async (`spotlab/tests/run_cli.rs`, `ids_v3.rs`).

The earlier `86.9 ms ± 1 µs` gate is dropped; it did not hold, as the review found.

**Full suites (before the §7 fixes):** inference-lab, spotlab-core and spotlab: 1223 passed, 0 failed. The spotlab package was rerun after the v2-id fix: 451 passed. **No golden changed**, because the knob defaults off. The §7 fixes were checked with targeted tests and the goldens (§7).

## 3. Evidence (round 2)

**Setup.**
- gpt-oss-120b on H200, compared with NVIDIA perf-hub vLLM records (TTFT p50).
- `spotlab-run --passes`. `n = max(5C, 40)`. Async runs use `async_stop = "max_tokens"`, matching the bench's fixed output length.
- Scripts: `exp.py` (one run), `matrix.sh` (all runs), `table.py`, `trace.py` (formation and admission traces), `parity.py` (AISim). All are in `/tmp/claude-1001/-home-agent-workspace-spot-lab/58217ccd-7513-5307-bba4-d16a28d31bc3/scratchpad/async/`.

**Mechanisms, each on its own and in every combination:**
- **A:** `async_scheduling = true`.
- **F:** in-request frontend latency, `5 ms + 2.46 µs/token` (from ttft-residuals.md §3): 25.2 ms at 8k, 7.5 ms at 1k.
  - Each request reaches the engine F after the client sends it: a session's first request at F, a successor F after its predecessor's last token.
  - F lies inside the client's TTFT clock, so reported TTFT = engine TTFT + F.
  - Inter-request turnaround (outside the TTFT clock) and initial stagger are **not** included. They are separate quantities.
- **B:** `max_num_batched_tokens = 16384` instead of 8192. vLLM 0.32's H200 default is 8192; 16384 is the ≥ 160 GiB default. The benchmark's flags are unknown.

### 3.1 Decomposition (TTFT p50 ms, error vs published)

| Point | Pub | none | A | F | B | A+F | A+B | F+B | A+F+B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TP4 8k c2 | 141 | 90 (−36%) | 94 (−34%) | 149 (+6%) | 146 (+4%) | 149 (+6%) | 146 (+4%) | 172 (+22%) | 172 (+22%) |
| TP4 8k c64 | 567 | 261 (−54%) | 348 (−39%) | 433 (−24%) | 452 (−20%) | 521 (−8%) | 602 (+6%) | 605 (+7%) | 757 (+33%) |
| TP4 1k c2 | 38 | 31 (−19%) | 31 (−19%) | 38 (+1%) | 31 (−19%) | 38 (+1%) | 31 (−19%) | 38 (+1%) | 38 (+1%) |
| TP4 1k c64 | 290 | 161 (−45%) | 234 (−19%) | 161 (−45%) | 272 (−6%) | 234 (−19%) | 314 (+8%) | 272 (−6%) | 283 (−2%) |
| TP4 1k c256 | 308 | 163 (−47%) | 244 (−21%) | 163 (−47%) | 281 (−9%) | 244 (−21%) | 421 (+37%) | 281 (−9%) | 421 (+37%) |
| TP1 8k c32 | 1062 | 681 (−36%) | 908 (−14%) | 907 (−15%) | 1011 (−5%) | 1134 (+7%) | 1234 (+16%) | 1194 (+12%) | 1592 (+50%) |
| TP1 8k c64 | 1060 | 682 (−36%) | 910 (−14%) | 682 (−36%) | 1189 (+12%) | 910 (−14%) | 1585 (+49%) | 1189 (+12%) | 1585 (+49%) |
| **max \|err\|** | | 54% | 39% | 47% | **20%** | **21%** | 49% | **22%** | 50% |
| **points within ±10%** | | 0/7 | 0/7 | 2/7 | 4/7 | 4/7 | 3/7 | 4/7 | 2/7 |

These agree with the residuals review's recomputation (hub `f6690172`, finding 7):
- TP4 8k c2: B 146, F 149 (published 141).
- TP1 c32: F 907 and A 908; B alone 1011 (published 1062).
- c64: F barely moves the median.

**What the table supports:**
- **No combination fits all seven points within ±10%.** TP1 8k c64 is outside ±10% in every combination; the closest are B and F+B at +12%.
- **B, A+F and F+B cannot be told apart.**
  - Each fits 4 of 7 points with a maximum error of 20–22%, but on different subsets:
    - B: TP4 8k c2, TP4 1k c64/c256, TP1 c32.
    - A+F: TP4 8k c2/c64, TP4 1k c2, TP1 c32.
    - F+B: TP4 8k c64, TP4 1k c2/c64/c256.
  - The published medians give no way to choose between them.
- **TP4 1k c2 needs F.** A single request at an idle engine is not affected by A or B. The 38 ms published value is matched only by combinations that include F.
- **The effects do not add.**
  - TP1 c32: A alone +227, F alone +226, A+F +453.
  - TP1 c64: F alone **0**, but A+F +228.
  - TP4 1k c256: A+B is +37% although A alone is −21% and B alone −9%.
  - The cause is that every mechanism shifts the closed loop's phase (§3.2), so a combination is not the sum of its parts.
- **TPOT does not discriminate either.** B lowers TPOT by 1–4% and A by 0.3–1%. The TPOT error is dominated by AISim's step prices (ttft-residuals.md gap 2), and the direction relative to published differs by point.

### 3.2 What the formation and admission traces separate

**Fixed-arrival replay.** Each request of the sync closed-loop run is replayed as an independent session, at its engine arrival time rounded to 1 ms. The scheduler then runs sync and async on the **same arrivals**, which removes closed-loop re-arrival.

Two limits of this replay:
- **It is not an exact copy of the sync run.** Rounding the arrivals to 1 ms (and replaying each request as its own session) moves the *sync* median itself by −10.9 to +0.4 ms against the closed-loop sync run (for example TP1 8k c32: 681.34 → 670.47 ms), and the TP4 1k c2 median wait from 0 to 0.41 ms, before async is enabled.
- **The replayed timestamps are the sync run's wave-spaced engine arrivals.** They are not a general open-loop process (Poisson at matched rate, or a high prefill duty cycle where the queued pass is usually prefill-bearing). The replay deltas below are specific to these timestamps; they are not a bound on the cost of async under open-loop arrivals.

The Δ columns are computed from unrounded medians (results_round2.jsonl), so they can differ by 1 ms from the difference of the rounded columns.

| Point | Closed sync | Closed async | Δ closed | Replay sync | Replay async | Δ replay |
|---|---:|---:|---:|---:|---:|---:|
| TP4 8k c2 | 90 | 94 | +3 | 88 | 91 | +3 |
| TP4 8k c64 | 261 | 348 | **+87** | 252 | 269 | +17 |
| TP4 1k c2 | 31 | 31 | 0 | 31 | 31 | 0 |
| TP4 1k c64 | 161 | 234 | **+73** | 153 | 168 | +14 |
| TP4 1k c256 | 163 | 244 | **+81** | 157 | 172 | +15 |
| TP1 8k c32 | 681 | 908 | **+227** | 670 | 696 | +25 |
| TP1 8k c64 | 682 | 910 | **+227** | 682 | 707 | +25 |

**Passes waited behind.** From `trace.py` (round-2 version): per request, the passes that **start computing** between its engine arrival and its own first prompt pass ("queued passes"). **This count excludes the pass already computing when the request arrives** (compute start < arrival < end). A "0" therefore does not mean the request waited behind nothing: the replay-sync rows wait a median 78.5 and 216.5 ms, most of it behind the pass in progress at arrival. The last column is the mean number of **prefill-bearing** queued passes; a prefill-bearing pass may carry only a short chunk tail. `trace.py` has since been fixed to report the in-progress pass (and its remaining time) separately from the queued passes, but the run outputs it reads were deleted, so the table below has **not** been recomputed with it.

| Run | Wait p50 | Queued passes behind p50 (prefill-bearing) | Mean prefill-bearing queued passes behind |
|---|---:|---:|---:|
| TP4 8k c64, closed loop, sync | 86.9 ms | 1 (1) | 7.09 |
| TP4 8k c64, closed loop, async | 173.8 ms | 2 (2) | 7.88 |
| TP4 8k c64, replay, sync | 78.5 ms | 0 | 6.30 |
| TP4 8k c64, replay, async | 95.4 ms | 1 | 7.08 |
| TP1 8k c32, closed loop, sync | 227.2 ms | 1 (1) | 3.88 |
| TP1 8k c32, closed loop, async | 454.2 ms | 2 (2) | 4.65 |
| TP1 8k c32, replay, sync | 216.5 ms | 0 | 3.10 |
| TP1 8k c32, replay, async | 241.7 ms | 1 | 3.88 |

**Reading.**
- Async adds about 0.78 **prefill-bearing** queued passes per arrival on average, by the same amount in the closed loop and in the replay. The trace alone therefore does not show that the missed pass is smaller in the replay: a prefill-bearing pass may carry a full prompt or only a short chunk tail, and the in-progress pass is not counted.
- What differs is the **median wait**. In the zero-turnaround closed loop, successors re-arrive in phase; the closed-loop medians move from 1 to 2 queued (prefill-bearing) passes, and the median TTFT gains about one heavy step (+87 ms at TP4 8k c64, +227 ms at TP1 8k c32).
- With the same (replayed) arrival times but no feedback, the median TTFT gains 14–25 ms at the five loaded points. Our reading is that the pass a typical replayed arrival misses is short (a decode or a chunk tail); the corrected trace (in-progress pass separated, sizes of the passes behind) is needed to confirm it.
- **So the size of A in the closed loop is largely a property of the harness's phase lock, not of the scheduler alone.** F and B change that phase too, which is consistent with the non-additivity in §3.1.
- Attributing the published gap requires real-engine timestamps: server-side arrival, formation, and first-token times, or the benchmark's flags. The simulator cannot supply them.

### 3.3 AISim async parity (identical timestamped arrivals)

`parity.py` replays the exact replay arrivals (integer ms, one Mooncake row per request, unique blocks, fixed output length) through `aisim predict --stack engine` with `async_scheduling` false and true. It compares the result with SpotLab's replay of the same arrivals.

| Point | Sync: SpotLab / AISim | Async: SpotLab / AISim | TPOT p50 |
|---|---|---|---|
| TP4 8k c2 | 88.16 / 88.17 | 91.09 / 91.10 | equal |
| TP4 8k c64 | 252.34 / 252.34 | 269.28 / 269.31 | equal |
| TP4 1k c64 | 153.34 / 153.35 | 167.74 / 167.79 | equal |
| TP4 1k c256 | 157.01 / 157.01 | 172.41 / 172.45 | equal |
| TP1 8k c32 | 670.47 / 670.48 | 695.74 / 695.76 | equal |

Parity covers 5 of the 7 points (TP4 1k c2 and TP1 8k c64 were not run). The SpotLab columns are the §3.2 replay runs; their unrounded sync-to-async deltas are +2.93 to +25.27 ms here; with TP4 1k c2 (0) and TP1 8k c64 (+24.69 ms) they give the verdict's "0 to +25 ms".

**Result.**
- Median TTFT agrees within **0.05 ms** in both modes, and mean TTFT is equal to 0.01 ms.
- AISim's async rule ("an arrival joins the first pass decided after it") and SpotLab's formation rule therefore give the same schedule on open-loop arrivals.
- The known closed-loop difference between the two simulators (diagnosis R4) is a difference in closed-loop phase, not in the scheduler.
- `aisim.launch` (host launch cost) stays off on both sides.

**Proposed regression fixture** (not yet committed as a test): this fixed-arrival parity check, run in both modes at TP4 1k c64.

## 4. Residual and the frontend

- **Frontend latency (F) is a candidate modeled term. It is not implemented here.**
  - Proposal: an optional per-request in-request delay `f(ISL) = a + b·ISL`. It delays the request's arrival at the engine and is added to client TTFT.
  - It is kept separate from inter-request turnaround, which changes only re-arrival phase, and from initial stagger.
  - Whether to add it, and its default (off, or ttft-residuals.md's 5 ms + 2.46 µs/token), is a decision for the owner.
- **Other residual candidates, none measured:** host launch overhead (AISim `launch`), gpt-oss 8k prefill calibration, and the benchmark's unknown flags (B is one of them).
- **Out of scope:**
  - TP4 1k c512: the KV-saturated regime;
  - NIM / TRT-LLM;
  - MLPerf v5.1, which ran vLLM 0.10 with async opt-in;
  - SGLang, which uses `overlap_schedule`.

## 5. Decisions (defaults chosen)

1. **Default stays sync.** `async_scheduling` is opt-in. Existing results, ids and goldens are unchanged. No flip is proposed while §3 cannot attribute the published gap, and P/D async is not modelled.
2. **Bench and validation harnesses stay sync on both sides**, as they are pinned today. Any async comparison uses identical timestamped arrivals (§3.3). Closed-loop differences are reported separately.
3. **Closed-loop TTFT p50 is phase-sensitive.** Validation reports should quote it with the decomposition, not as a single number.

## 6. Review findings (hub `79bd5c3b`) and disposition

| # | Finding | Disposition |
|---|---|---|
| 1 | "Exactly one step" overstates the vLLM source | §1 rewritten as poll, formation and retirement rules, with empty lookahead and running-first pressure. Tests cover each rule |
| 2 | Verify formation, compute start and publication separately; one resolver; replace the ±1 µs gate | `submitted_time`; one resolver (`runner()` / `async_stop()`) used by the pipe, scheduler and cap; event-order tests (§2); gate dropped |
| 3 | P/D default unjustified (`first_token_with_kv`, NIXL consumer KV reuse) | **Refused:** async on P/D roles is a config error. No P/D modelling claimed |
| 4 | Causal claim too broad; use `max_tokens`, record batch membership, fixed-arrival replay | Rerun with `max_tokens` and `--passes` (membership and formation time); fixed-arrival replay (§3.2); claims narrowed |
| 5 | Convoy shown; 10 ms uncalibrated; separate stagger, turnaround and in-request latency | Only in-request latency is used (F, from a measured tokenizer cost), reported as one mechanism among three. No ±1-step band; no attribution |
| 6 | Backend-aware contract; label requested and effective mode; reject unsupported combinations; keep the PP runner on shrink | Explicit refusals (§2). Manifest label with `requested` = effective. PP shrink keeps its runner (existing test). Planner provenance: not wired; the knob is a run-config option only |
| 7 | Recovery assertions | Kill before, tied with and after a retirement; `two_phase` migration; existing freeze test kept; strengthened in §7. **Not done:** cancellation under KV pressure, endpoint loss. The policy view's scheduled-frontier `context_tokens` / `migration_bytes` is kept (§7, item 3). Tiers are refused instead |
| 8 | Preserve the parity baseline; prevent id collisions | Default off, so sync fixtures and goldens are untouched (1223 tests pass). Normal form in v2 and v3 ids. AISim async parity on timestamped arrivals (§3.3). Ledgers: async runs carry distinct ids and a manifest label; `pp_exp.check_single_timing_mode` is not extended because no sweep uses async |

## 7. Round-2 review (hub `2d7a193c`) and disposition

| # | Finding | Disposition |
|---|---|---|
| 1 | `normalize_async` ran before `validate_async`; IL refused neither P/D nor tiers; no refusal, id or manifest tests | Field checks now run on the config as written, before normalisation, in the driver (`for_role`), `--mode ff` and IL. Any spelling of `async_scheduling` excludes every `[scheduler.pipeline]` key (so a pipeline `async_stop` can no longer leak into `async_stop()`). IL itself refuses P/D pools (either role) and KV tiers, so the `two_phase` test moved to an aggregated two-worker pool. Tests for every refused combination (IL, driver, `--mode ff`), v2 and v3 id spellings, and manifest `scheduling` presence and absence |
| 2 | `pp_trace.py` read async `--passes` runs as sync; `passes.step` contradicted the schema module | `_check_replayable` refuses `async_scheduling = true` in any scheduler table and manifests whose engine `scheduling.mode` is `"async"`. Under async, `--passes` records engine stage times, so `passes.step` is set (as `outputs_schema.py` defines it) and `pass_stages.compute_start_s` is the compute start; `docs/schemas.md` and `outputs_schema.py` now say the same. Sync passes are unchanged. Not changed: a PP `async_v2` pool shrunk to one stage still records `step = null` on its P = 1 passes (pre-existing) |
| 3 | Tie order, post-completion feedback, kill and migration invariants | Added: retirement-first tie behind the external fence; a closed-loop successor submitted after its predecessor's completion is observed; the kill test at 2.5, 3 − 1 µs, 3 and 3 + 1 µs with a queued unstarted prefill, the failed requests' outputs and KV state, the cut pass, no stale report, no KV held, replay on a replacement; `two_phase` from a block boundary. **Deviation:** `migration_bytes()` and `worker_requests()` `context_tokens` keep the scheduled frontier. Switching them to the retired frontier changes the sync `migrate_all_stop_and_copy` golden (policies query mid-pass, so the in-flight pass's rows drop out of their view), and default-off runs must stay byte-identical. The scheduled frontier is also the better estimate of a `stop_and_copy` move, whose freeze waits for in-flight rows. The tests assert what phase 1 really copies (the retired frontier) and that the estimate exceeds it by exactly the straddled block at a boundary; the docs of both say so. Switching is a one-line change each if the owner prefers it, with a golden recapture |
| 4 | `trace.py` excluded the in-progress pass; mislabelled mean; "+3 to +26 ms" over-generalised | `trace.py` fixed (in-progress pass separate, mean labelled prefill-bearing); the run outputs were deleted, so §3.2's table is relabelled and qualified, not recomputed. Δ columns use unrounded medians (+25, not +26). The replay range is stated as specific to the replayed sync timestamps, with the sync baseline's own shift from the 1 ms rounding |
| 5 | Hygiene | An emptied scheduler table is dropped from v2 ids, as `[policy]`; `--mode ff` writes the structured `scheduling` entry when opted in and keeps the sync `scheduler` text as before the knobs existed; the speculation refusal names the knob that asked for async; stale comments fixed |
