# TTFT at unsaturated load: vLLM async scheduling (evidence and design)

Status: Phase 1 is done. The Phase 2 design (§6) is **for adversarial review; nothing is implemented**. This follows `docs/design/ttft-diagnosis.md` (R2) and tests its hypothesis by simulation instead of estimating it.

**Verdict: partly confirmed.**
- Async scheduling is real and on by default in vLLM 0.32. It adds exactly one scheduler step of admission delay to a request that arrives at a busy engine. Simulated, it adds +1 step to every unsaturated closed-loop point, and that holds under every arrival perturbation tried.
- It closes roughly half of the TTFT gap: TP1 8k goes from −36% to −14%, TP4 1k c64–c256 from −45…−47% to −19…−21%, and TP4 8k from −52…−54% to −36…−39%.
- **It does not by itself reproduce the plateau.** A second effect matters about as much: SpotLab's closed loop has **zero client round trip**, so sessions phase-lock into a convoy, and the p50 depends on that phase. Adding a 10 ms frontend round trip with async moves TP4 8k c16 to −5% and c64 to −23%.
- A residual of about 0.7–1.5 steps remains unexplained at TP4 8k c64, TP4 1k and TP1 8k. Candidates are in §4.

## 1. What async scheduling changes (vLLM v0.32.0, tag commit `5df63a72`)

Paths are under `vllm/`. Sources were read from a sparse clone of the tag.

**Default on.**
- `config/vllm.py:1585-1644`: when `async_scheduling is None`, it is set to `True` unless one of these applies:
  - a pooling model;
  - a non-EAGLE/MTP/ngram-GPU/draft spec method;
  - `disable_padded_drafter_batch`;
  - an executor without async support;
  - ROCm DeepEP high-throughput DBO;
  - PP > 1 with the V1 model runner.
- `config/vllm.py:703-739`: Model Runner V2 is the default when Triton is present and no unsupported feature is set.
- `config/vllm.py:577-587`: `max_concurrent_batches` is `pp_size + 1` with async on MRV2, `2` with async on V1 at P = 1, else `pp_size`. **At P = 1, stock vLLM 0.32 runs with queue depth Q = 2.**

**Engine loop.**
- `v1/engine/core.py:220-226, 242-244`: a batch queue is used whenever `max_concurrent_batches > 1`, through `step_with_batch_queue`.
- In `core.py:698-760`, each call first **schedules and launches a new batch** (`scheduler.schedule()` then `execute_model(non_block=True)`). It returns at once if the queue still has room. Otherwise (`:768-783`) it blocks on the **oldest** batch and only then runs `update_from_output` for it.
- So step N+1 is scheduled before step N's outputs are known. That answers question 1b: yes.

**First-token emission (1a).**
- The first token is emitted when `update_from_output(N)` runs. That happens right after N's GPU work and the async D2H copy finish, and right after N+1 was *launched* (a CPU cost only, not a GPU step). So emission is not delayed by a step; it is delayed only by the CPU time to schedule and launch N+1.
- Outputs go to `output_queue` (`core.py:1603-1610`) and then to the frontend's `OutputProcessor`.
- `stream_interval` defaults to 1 (`config/scheduler.py:213`). Even when it is larger, the first token is always sent (`v1/engine/output_processor.py:324-335`).
- The bench client (`benchmarks/lib/endpoint_request_func.py:255-266`) records TTFT at the first SSE chunk that has `choices`, even if its text is empty.

**Admission (1d): one extra step for a request that arrives at a busy engine.**
- `run_busy_loop` (`core.py:1547-1558`) drains the input queue only between `step_fn` calls (`_process_input_queue`, `:1573-1601`).
- Take a request that arrives while N is running on the GPU. Batch N+1 was already formed when N was launched. The request is seen at the next loop turn, after N retires, and goes into N+2. With sync scheduling it would have gone into N+1.
- A closed-loop successor arrives a few ms after its predecessor's last token, which comes out of `update_from_output(N)`. Under async it misses N+1 (formed before N's outputs) and N+2 (formed microseconds after them), so it starts at N+3. Under sync it starts at N+2.
- vLLM's own author describes it this way in the PR that introduced it, [vllm#19970](https://github.com/vllm-project/vllm/pull/19970): "async scheduling generally reduces TPOT but slightly increases TTFT … because incoming requests must wait for an additional scheduling step." Throughput is +3–15% there, and end-to-end latency is usually lower.

**Chunked prefill (1c): no extra delay between chunks.**
- `_update_after_schedule` (`v1/core/sched/scheduler.py:1615-1650`) advances `num_computed_tokens` when the request is *scheduled*. The next chunk is therefore schedulable in N+1 while chunk N is still in flight.
- `AsyncScheduler._update_after_schedule` (`v1/core/sched/async_scheduler.py:25-57`) adds output placeholders only to requests that are no longer a prefill chunk. From the final chunk on, the request decodes in the very next step on a placeholder.
- The per-step token budget is unchanged: `max_num_scheduled_tokens`, running requests first.

**Other V1 scheduler behaviors that affect TTFT, and whether SpotLab models them**

| Behavior | vLLM 0.32 | SpotLab |
|---|---|---|
| Order | RUNNING first (`scheduler.py:657-720`), then WAITING into the leftover budget (`:899-`) | Same (`src/scheduler/scheduler.rs` `form_batch_into`) ✓ |
| `max_num_batched_tokens` default | API server on ≥ 70 GiB non-A100: **8192**, `max_num_seqs` 1024 (`engine/arg_utils.py:2935-2943`). ≥ 160 GiB (B200/B300): 16384 (`:2923-2932`). H200 (141 GB) gets 8192; `performance_mode` defaults to `"balanced"` (`config/vllm.py:433`), so no doubling | The bench uses 8192 / 1024 ✓ |
| Long-prefill threshold | `long_prefill_token_threshold = 0` (off), `adaptive = False` (`config/scheduler.py:79, 86`). When set, it applies only with more than one eligible request (`scheduler.py:640-655`) | 0, with the same gate ✓ |
| Partial-prefill limits | `max_num_partial_prefills` no longer exists in 0.32 (not in `config/scheduler.py` or `scheduler.py`) | IL keeps the key only for the threshold default (1 → 0) ✓ |
| Stream interval / detokenizer | `stream_interval = 1`; first token always sent; detokenization runs in the API-server process | Not modeled; the frontend is zero-time (see §4) |
| Async scheduling at P = 1 | **On, Q = 2** | **Not modeled.** `spotlab-run` refuses `[engine.scheduler.pipeline]` at P = 1 (`spotlab/src/driver/config.rs:2404`) ✗ |

The IL engine already implements async at P = 1:
- `src/simulation/engine.rs:298-315` gives `Timeline::Pass` with `queue_depth = 2` for `runner = "async_v2"`;
- `src/simulation/engine/pipe.rs` documents "`Q = 2` async `P = 1`";
- the tests `queue_depth_is_two_for_async_v2_at_p1` and `async_v2_at_p1_decodes_the_placeholder_the_next_step` cover it.

Only the driver's validation blocks it. AISim's own replay also defaults vLLM to async with Q = 2 (`third_party/aisim/crates/core/src/engine/config.rs:1354-1359, 1780-1795`). Our bench harness turns it off explicitly (`tools/validation/bench/bench.py:227`, `"async_scheduling": False`).

## 2. Method

- I built a scratch binary with one validation line relaxed (`config.rs:2404`, allowing `runner`/`async_stop` at P = 1). This was uncommitted and has been reverted; the patch is `…/scratchpad/async/experiment.patch`.
- I re-ran the harness scenarios with `[engine.scheduler.pipeline] runner = "async_v2"` (default `async_stop = "eos"`). Nothing else changed.
- The script is `…/scratchpad/async/variant.py`, adapted from the diagnosis, with `n = 5C`. Runs and `results.jsonl` are in `…/scratchpad/async/runs/`, where `…` is `/tmp/claude-1001/-home-agent-workspace-spot-lab/58217ccd-7513-5307-bba4-d16a28d31bc3`.
- The sync baseline reproduces the diagnosis exactly: TP4 8k c16 = 260.6 ms, TP1 8k c32 = 681.3 ms.
- **Frontend round trip.** Session-form `gap_s` delays each successor's arrival at the engine after its predecessor's last token. That stands in for detokenize → SSE → client → HTTP → tokenize → ZMQ. The same time is then added to the client-side TTFT. Variants:
  - `gap` = constant 10 ms;
  - `jit` = U(0, 20) ms per turn and per session start (seed 7), with its 10 ms mean added.

## 3. Predicted vs published (gpt-oss-120b, H200, NVIDIA perf-hub vLLM records, TTFT p50 ms)

Each cell is the client-side TTFT and its error vs published.

| Point | Published | Sync (today) | Async | Sync + 10 ms RTT | Async + 10 ms RTT | Sync + U(0,20) ms | Async + U(0,20) ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| TP4 8k/1k c2 | 141 | 90 (-36%) | 132 (-6%) | 134 (-5%) | 137 (-3%) | 99 (-30%) | 103 (-27%) |
| TP4 8k/1k c16 | 547 | 261 (-52%) | 348 (-36%) | 434 (-21%) | 521 (-5%) | 349 (-36%) | 517 (-5%) |
| TP4 8k/1k c32 | 560 | 261 (-53%) | 348 (-38%) | – | – | – | – |
| TP4 8k/1k c64 | 567 | 261 (-54%) | 348 (-39%) | 346 (-39%) | 434 (-23%) | 343 (-39%) | 432 (-24%) |
| TP4 1k/1k c2 | 38 | 31 (-19%) | 34 (-10%) | – | – | – | – |
| TP4 1k/1k c16 | 207 | 104 (-50%) | 149 (-28%) | 128 (-38%) | 133 (-36%) | 131 (-37%) | 152 (-27%) |
| TP4 1k/1k c64 | 290 | 161 (-45%) | 234 (-19%) | – | – | – | – |
| TP4 1k/1k c128 | 298 | 161 (-46%) | 242 (-19%) | – | – | – | – |
| TP4 1k/1k c256 | 308 | 163 (-47%) | 244 (-21%) | 163 (-47%) | 244 (-21%) | 172 (-44%) | 253 (-18%) |
| TP4 1k/1k c512 | 483 | 167 (-65%) | 250 (-48%) | – | – | – | – |
| TP1 8k/1k c32 | 1062 | 681 (-36%) | 908 (-14%) | 681 (-36%) | 908 (-14%) | 683 (-36%) | 913 (-14%) |
| TP1 8k/1k c64 | 1060 | 682 (-36%) | 910 (-14%) | – | – | – | – |

**Async adds one step at every point, under every perturbation.** Async minus sync for the same arrival variant:
- TP4 8k: +87 ms, which is one 8k-prefill step (c16 is +87 / +87 / +168, c64 is +87 / +88 / +89);
- TP4 1k c256: +81 ms (one mixed step);
- TP1 8k c32: +227 ms (one 8k step).

These are the "+1 prefill-bearing step" the diagnosis estimated (TP1 8k: estimated +226, simulated +227).

Other metrics:
- TPOT changes by −0.3…−1.3%; output throughput by less than 0.1%.
- The simulator has no host overhead to hide, so the TPOT and throughput *gain* vLLM reports is not modeled. That is correct for a compute-only model.
- Per-request structure (TP4 8k c16): engine wait p50 is 86.9 ms (sync) vs 173.8 ms (async), and prefill is two steps (173.7 ms) in both.

**What reproduces the plateau.** Async plus a small client round trip brings the 8k TP4 points within −5…−24% and TP1 8k within −14%. Async also explains why the published TTFT is *flat* across concurrency: the wait is a fixed number of heavy steps, not queueing. Async alone still leaves −19…−39% at most points.

**Convoy sensitivity (a finding in its own right).**
- With fixed ISL/OSL and zero-gap turns, the C sessions phase-lock. Every successor then meets the same number of heavy steps, so the p50 is a property of the phase, not of load. For example, TP4 8k c16 sync goes from 261 to 434 ms with a 10 ms round trip, and c2 async is a 50/50 mix of 93 and 175 ms.
- Real `vllm bench serve` has a non-zero, jittery client round trip, so published p50s sit in some phase too, but not ours. Simulated p50s at these points should be quoted with a ±1-step band.

## 4. What I ruled out, and what remains

- **Ruled out as the main cause:**
  - **chunked-prefill budget or order.** vLLM schedules running requests first, with an 8192 budget, threshold 0 and no partial-prefill limit. SpotLab matches all four.
  - **First-token emission delay** (stream interval, a step-late output). The first token always leaves at its step's retirement plus CPU time (§1).
  - **Admission rule and `n`** (already in the diagnosis).
- **Residual after async plus a round trip: about 0.7–1.5 heavy steps.** It is about 130 ms at TP4 8k c64, 55–75 ms at TP4 1k c64–c256 and 150 ms at TP1 8k. It is not explained. Candidates, none measured:
  1. **Host and launch overhead per step.** AISim models it with `engine.launch` (`config.rs:1360-1369`: "a pass's outputs leave once the next pass is launched, and an arrival joins the first pass decided after it"). SpotLab's driver cannot use that mode ("other drivers must leave this unset"). An 8192-token mixed batch carries Python-side input preparation, which async scheduling hides only for decode.
  2. **gpt-oss prefill calibration at 8k** (diagnosis R3; c2 TP4 8k −36% sync).
  3. **Frontend tokenization of 8k random prompts** under load. This scales with prompt length; the c2 gaps are about 7 ms at 1k and 51 ms at 8k (sync).
- **TP4 1k c512 (−48% even with async)** is near KV saturation: published TPOT is 24.2 vs 21.8 ms. It belongs to the KV-capacity regime (diagnosis R1), not this one.
- **Points this does not apply to:**
  - NIM points run TRT-LLM, which has its own overlap scheduler and is out of scope here.
  - MLPerf v5.1 Server ran vLLM 0.10.0, where async was opt-in and not default.
  - The DSV4 Lambda point runs SGLang, which is covered by the existing `overlap_schedule` knob.

## 5. Empirical evidence

- **vLLM#19970** (async scheduling PR, Woosuk Kwon, Jun 2025) says async scheduling "slightly increases TTFT" because "incoming requests must wait for an additional scheduling step". The PR gives no on/off TTFT table; its one chart was not readable as text.
- **vLLM forum, "Performance degradation report (0.9.0.1 vs 0.10.0)"**: enabling async restored latency at increasing request rates. The thread is user-reported.
- I found no public A/B of TTFT with `--async-scheduling` vs `--no-async-scheduling` on gpt-oss or H200.
- The hub records don't state flags. They were taken in Mar 2026 with vLLM ≥ 0.1x, where async is the default.
- A clean check would be one real-GPU A/B (`--no-async-scheduling`) at TP4 8k c16. Per the owner's guidance this is not proposed; it stays on the list as optional evidence.

## 6. Design: async scheduling for single-stage (P = 1) engines (for review; not implemented)

### 6.1 Interface

A new IL `SchedulerConfig` field, using vLLM's spelling:

```toml
[engine.scheduler]
async_scheduling = true     # default: resolved per engine (below); false = sync V1 (Q = 1)
```

- **Resolution:** `Option<bool>`; unset means the engine's 0.32 default.
  - vLLM aggregated, P/D prefill or P/D decode role at P = 1: **true**. That gives `PpRunner::AsyncV2` at P = 1 (`queue_depth = 2`, `QueueMode::AsyncV2 { stop }`), which the engine already implements.
  - Configured PP (P > 1): unchanged. `[engine.scheduler.pipeline].runner` stays authoritative, with default `sync_v1`, as the owner decided in pp.md A0/A8. An explicit `async_scheduling` must agree with `runner` there, or the config is rejected.
  - Speculative decoding at P = 1: **false**, with a manifest label, because IL rejects async with spec ("the next draft length is unknown", convergence.md §2). vLLM 0.32 runs EAGLE/MTP async, so this is a known gap. An explicit `true` with spec is rejected.
  - SGLang `overlap_schedule = true`: the two are mutually exclusive (that is SGLang's analogue). `async_scheduling` resolves to false and an explicit `true` is rejected.
- **Stop rule:** reuse `async_stop` (`eos` | `max_tokens`) as a top-level `[engine.scheduler] async_stop`, with default `eos` as in pp.md A8.
  - Trace workloads end by EOS. Bench harnesses that mirror `vllm bench --ignore-eos` set `max_tokens`.
  - At P > 1, `pipeline.async_stop` stays the knob. One spelling per depth avoids a silent conflict, and setting both is an error.
- **Manifest:** record `runner` / `queue_depth` / `async_stop` for every role, not only PP ones. Today the label exists only in the PP `timing` block. Suggested label: `"vLLM 0.32 async scheduling, Q = 2 (stock)"` or `"sync, Q = 1 (--no-async-scheduling)"`.
- **Identity (run.v3):** the resolved value enters the engine identity, the way `handoff_connector` does. Changing the default moves every P = 1 vLLM run id. That is intended: results change.
- **`--mode ff`:** accept the same field, with the same default and resolution. The consistency harness passes the identical value to AISim (`bench.py:227` `async_scheduling`), so ff and the AISim replay stay comparable. AISim's Q = 2 rule ("an arrival joins the first pass decided after it") is the same rule.
- **Planner:** pass the knob through from `[timing]`, like `pp_runner`. Spec default unset gives the stock behavior. `check_single_timing_mode` refuses to pool results across async and sync.

### 6.2 Where it goes

- `src/config/scheduler.rs`: the field, `async_stop`, and a `resolved_runner(p, spec, overlap)` helper. `PipelineSettings::runner()` stays the P > 1 source.
- `src/simulation/engine.rs` `PoolSpec::pipe_config` (`:298-315`): take `asynch` from the resolved runner at P = 1, not from `pipeline.runner()` alone. The `Timeline::Pass` / Q = 2 path is already there. `form_batch_into` already keys on `opts.async_v2`, and `migration.rs:1218` on `is_async_v2()`. Check every `is_async_v2()` and `pipeline.runner()` caller so they read the resolved runner.
- `spotlab/src/driver/config.rs:2352-2409`: keep rejecting `[scheduler.pipeline]` at P ≤ 1, and validate the new field (the spec / overlap / PP agreement rules). `spotlab/src/ff.rs:170` accepts the field.
- `spotlab/src/driver/build/mod.rs`: manifest labels for P = 1 roles.
- `docs/schemas.md` (the scheduler table and the "Stock async V2 is not modeled" sentence at about :940), `arch.md` (engine semantics), and HANDOFF's TTFT label ("sync scheduling, compute-only" becomes "vLLM 0.32 async, compute-only, zero-time frontend").
- `tools/validation/bench/bench.py`:
  - drop the forced `async_scheduling: False`, or set both sides to the same value;
  - write `async_stop = "max_tokens"` (the hub runs use fixed OSL);
  - optionally add a `frontend_rtt_s` sensitivity (session `gap_s` plus a client-side add), as in §2.

### 6.3 Interactions

- **P/D hand-off:**
  - Prefill role: the final prefill row samples once, and the hand-off starts at that batch's retirement. Whether the in-flight step N+1 already holds a placeholder decode for a prefill-only request: the existing PP test `async_v2_nixl_prefill_samples_once_and_hands_off_clean` covers the P > 1 version; it needs a P = 1 counterpart. vLLM sets `max_tokens = 1` on the prefill side, so the `scheduler.py:660-678` skip applies.
  - Decode role: a hand-off landing at a busy decoder joins the first formation after it, so it pays +1 step, the same rule as an arrival.
  - Both are already exercised for PP prefill roles (`migration_tests.rs:2263-2335`).
- **Recovery and kill:** a kill drops both in-flight batches and rewinds to the retired frontier (pipe.rs, stepping rule 4). With Q = 2 at most one extra step of work is lost, versus none today. Cancels ride the cleanup step (`migration.rs:1218`). Recovery-time metrics (lost_s, buffer_s) shift by up to one step.
- **Migration (stop-and-copy, two-phase):** the migration boundary hook runs at every formation, and with Q = 2 a formation happens one step before the previous batch retires. Review should check that a migration freeze waits for both in-flight batches (`pipe_wake`, in-flight skip). The PP path already handles this; at P = 1 it was never exercised with Q = 2.
- **Replay / determinism:** this is a deterministic change; replay outputs differ but stay reproducible. The `replay` golden must be recaptured.
- **Tiers (`[engine.memory]`):** the `form_batch_into` promotion collection is gated on `!pipelined` (`scheduler.rs:845-850`). At P = 1 with async, `pipelined` becomes true, so promotions are collected only when tier work is pending. Review must confirm this is equivalent, or keep the always-collect behavior at P = 1.
- **DP attention:** the lockstep formation is a P = 1 feature. With Q = 2, every rank forms one step ahead. Either reject DP attention with async in the first cut (resolving to false, labeled), or verify the lockstep logic under Q = 2. The proposal is to resolve to false in the first cut.

### 6.4 Tests (targeted; full suites on Colab per AGENTS.md)

1. Config resolution:
   - default true at P = 1 for vLLM;
   - false with spec or overlap, and an explicit `true` rejected there;
   - PP agreement enforced;
   - the ff field accepted;
   - the run id moves only when the resolved value changes.
2. Engine:
   - a request arriving mid-step at a busy P = 1 engine starts one formation later than under sync (an analytic τ fixture, as in `p1_topology`);
   - an idle engine admits at once in both modes;
   - a chunked prefill's chunks run in consecutive steps;
   - first-token time is the prefill step's retirement.
3. Closed-loop gate: the TP4 8k c16 bench point gives async − sync = one step (86.9 ms ± 1 µs, AISim pricer) and TPOT within 2%.
4. P/D at P = 1:
   - a NIXL prefill samples once and hands off at retirement;
   - a decoder admission is +1 step when busy.
5. Kill and recovery: a kill with two batches in flight rewinds both, and the replay completes with the same token counts.
6. AISim consistency (ff vs AISim replay, both async): within the existing tolerance. With both sides async it should tighten R4's 227 ms gap; that is worth checking, not assumed.

### 6.5 Expected golden changes

- **Change (recapture):**
  - every P = 1 vLLM golden: `avail_windows`, `drain`, `drain_notice`, `event_conditioned`, `jit_hybrid`, `kv_preemption`, `migrate_all_*`, `overprovision_fallback`, `pd`, `replay`, `sessions`, and the `fixed_topology_regression` fingerprints;
  - the effects: TTFT up by about one step for arrivals at busy engines; with `eos`, one wasted decode row per request (slightly lower throughput, slightly more KV per request); and recovery losses up to one more step.
- **Unchanged:**
  - `spec_decode` (resolves to sync);
  - `dp_attention` (resolves to sync in the first cut);
  - configured PP fixtures (they carry an explicit runner).
- **Ids:** every P = 1 run id moves.
- **Results on main** (br-stage1, frontier) are sync. Because results under the two modes are not pooled, existing sweeps stay valid as the "sync" variant. Whether to rerun them is the owner's call (§7).

## 7. Decisions to raise (defaults chosen)

1. **Default `async_scheduling` = stock (true) at P = 1**, consistent with "vLLM semantics are the default". PP stays `sync_v1` per pp.md A0. That leaves P = 1 and PP on different defaults; the alternative is to flip PP to `async_v2` at the same time.
2. **Bench harness:** add a frontend round-trip sensitivity (the 10 ms / U(0, 20) ms bracket) and report closed-loop TTFT p50 with a ±1-step band.
3. **Residual (§4):** host/launch overhead (AISim `launch`) is the next candidate to test. It needs AISim's driver contract, so it is a separate investigation.
