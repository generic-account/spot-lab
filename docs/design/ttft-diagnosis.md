# TTFT under-prediction vs published vLLM benchmarks: diagnosis

Branch: `worktree-agent-a06443a4fffdaea86`. **No commits**: I found no simulator bug that needed a code fix (details below). Scratch scripts and runs are in
`/tmp/claude-1001/-home-agent-workspace-spot-lab/58217ccd-7513-5307-bba4-d16a28d31bc3/scratchpad/ttft/`:
- `variant.py` re-runs a bench scenario with overrides;
- `stats.py` computes p50 and throughput;
- `burst.py` computes arrival burstiness;
- `runs/` holds the outputs;
- `web/nvhub.json` is the NVIDIA perf-hub raw records.

The binary is the main checkout's `bin/spotlab-run` (Dec 7). It reproduces the stored results exactly (c32 8k: TTFT p50 680.876 ms, TPOT 23.048 ms, 1348.95 tok/s/GPU).

## Summary

There isn't one cause. There are two regimes.

| Regime | Points | What happens | Root cause |
|---|---|---|---|
| KV-saturated closed loop | gpt-oss TP1 8k/1k c256, c512 | Throughput matches, TPOT is +17% and TTFT is −24…−36%. This is a pure Little's-law transfer. | KV capacity is ~15% too large: 208 running sequences vs ~180 real |
| Unsaturated closed loop | TP1 8k c32/c64, TP4 1k/8k c16–c512 | TTFT is −35…−65%, even at isolated c2 for 8k. Published TTFT is a nearly constant plateau of ~4–8× isolated prefill across concurrency. | (a) vLLM async scheduling (default) is not modeled for P = 1, which costs about one step of TTFT. (b) AISim's gpt-oss prefill looks fast at 8k: c2 TTFT is 90 vs 141 ms. Partly unexplained. |
| Open-loop Poisson (MLPerf Server) | Llama-8B H100/L40S | TTFT −86% / −33% | Not resolved. The harness generates real Poisson arrivals (checked). Likely the MLPerf SUT harness or batching, or the fixed ISL; see below. |

## 1. Ranked root causes

### R1 (high confidence; saturated points): KV capacity is too generous by about 15%

Evidence from published E2E and concurrency (NVIDIA hub raw records give `p50_e2el`, `conc` and `total_*_tokens`):

- The running batch implied by throughput × TPOT:
  - **Published:**
    - c512: 2294.6 tok/s × 78.6 ms = **180** running;
    - c256: 2279.5 × 77.6 ms = **177**.
  - **SpotLab:** 2297 × 90.8 ms = **208** running at both points.
- The cost per running sequence per step agrees: 0.437 ms sim vs 0.431 ms real. Only the admitted count differs, so throughput matches, TPOT is high and TTFT (queue wait) is low. This is exactly the candidate Little's-law mechanism, and here it holds.
- The KV in use is AISim's `estimate_num_gpu_blocks` (`tools/validation/bench/aisim_helper.py:43`): 29,920 blocks = 1.915 M tokens. Diagnostics:
  - total 151.40e9 B (141 GiB);
  - weights 60.43 GB;
  - activations 1.48 GB;
  - runtime 3.76 GB;
  - CUDA graph 0;
  - KV 70.6 GB at util 0.9.
- Identifiable shortfalls against real vLLM:
  - Weights: the gpt-oss checkpoint is 65.25 GB (`catalog/models/gpt-oss-120b.toml:16`) vs 60.43 GB in AISim, −4.8 GB.
  - Total memory: real H200 torch total is ~150.7e9 vs 151.4e9, −0.6 GB after util.
  - CUDA graph memory is unaccounted (0 in AISim; vLLM profiles it).
  - Together these explain about 8%. The other ~7% would come from a larger activation peak or CUDA graphs; this is unverified.
- Re-simulated (§4): with `kv_blocks` × 0.85, c256 TTFT is 19.9 s (published 19.67 s) and TPOT is 80.0 ms (published 77.6 ms); c512 gives 162.5 s / 80.3 ms (published 156.4 s / 78.6 ms). Throughput falls 3.4%: 2216 vs 2295 published.
- Admission rule and `n` are ruled out as causes here: `first_chunk` gives the same numbers as `full_sequence`, and n = 5C gives the same numbers as n = 10C.

### R2 (medium confidence; unsaturated points): vLLM async scheduling is not modeled at P = 1

- vLLM 0.32 turns async scheduling on by default (`vllm/config/vllm.py:1585`, the `async_scheduling is None` → enable branch). The published hub runs (vLLM, 2026-03) almost certainly used it too.
- With a queue depth of 2, the step after the current one is already formed when a request arrives, so a new request waits one extra step before its prefill starts.
- In SpotLab, async V2 exists only for PP roles:
  - `src/config/pipeline.rs:318`;
  - `docs/schemas.md:926-940`: "pipeline knobs rejected on non-PP roles"; "Stock async V2 (Q = P + 1) is not modeled".
- So aggregated P = 1 runs use sync V1, and the AISim reference was also run with `async_scheduling: false` (`bench.py:228`).
- Expected effect: about +1 prefill-bearing step of TTFT, with throughput unchanged. Estimated sizes:
  - TP1 8k: +~226 ms (681 → ~907 vs 1062 published);
  - TP4 8k: +~90 ms;
  - TP4 1k: +~30 ms.
- I could not simulate it: the knob is refused for P = 1. This is an estimate, not a measurement.

### R3 (medium-low confidence): AISim gpt-oss prefill is fast at 8k

- At isolated load (TP4, c2), SpotLab TTFT is 90.5 ms at 8k vs 141 ms published (−36%), and 30.8 vs 38 ms at 1k (−19%). Decode at c2 is close: 3.36 vs 3.67 ms.
- Frontend tokenization of an 8k random prompt plus HTTP is maybe 10–20 ms, so part of the 51 ms gap is overhead.
- Scaling SpotLab's steady-state TTFT by the c2 ratio (×1.57) and adding R2's step gives ~550 ms vs 547–567 published for TP4 8k.
- The Llama-70B NIM points do not show this (1k −3%, 20k +11%), so it looks specific to MoE/gpt-oss and is not a global prefill bias.

### R4 (documented; not a bug): the SpotLab vs AISim closed-loop step

- At c32 8k, the gap is 680.9 − 454.1 = 226.8 ms. That is exactly one 8k-prefill step (AISim's isolated first TTFT is 213.8 ms, the step about 227 ms).
- This confirms report problem #1. In IL, a zero-gap successor arrives after the next step has formed.
- It is deliberate (response to client, then new request). It makes SpotLab *less* optimistic than AISim and does not explain the shortfall vs published.

## 2. Ruled out, and how

- **Arrival process, closed-loop points:**
  - `bench.py:178-205` builds C sessions of zero-gap turns, and the published runs are `vllm bench serve --max-concurrency` with fixed lengths: totals are exactly 1280 × 8192 / 1024, `random`.
  - **Mismatch found:** `num_prompts` is 5×C, not the 10×C assumed (`points.json` notes say "num_prompts assumed 10x").
  - Re-run with n = 5C: p50 is unchanged (c32 681.3 vs 680.9; c256 12.72 vs 12.68 s; c512 118.6 vs 118.6 s). The mean TTFT changes; the p50 does not. **Fix the points anyway** (n = 5C, from `total_output_tokens / osl`).
- **Metric definition:**
  - Hub TPOT = (E2E − TTFT)/(OSL − 1). Checked: c32 gives (21.68 − 1.062)/1023 = 20.15 ms, matching the record.
  - TTFT p50 is client-side and includes queueing; the sim's `ttft_s` also includes queueing. Both are p50. Consistent.
- **Admission whole-sequence vs incremental:** `adm=first_chunk` leaves c256/c512 within 1% of `full_sequence` (§4). Not a lever.
- **max_num_seqs:** 1024 > concurrency running (≤ 208); not binding.
- **Chunked-prefill budget:** steady-state TTFT for 8k is ~2 steps because decodes take budget first (8192 − 31). The real plateau is 4–8× isolated prefill at all concurrencies, which a smaller chunk cannot produce (it would *lower* TTFT). Not run further.
- **Frontend overhead:** at most tens of ms (c2 1k gap is 7 ms); can't explain gaps of hundreds of ms to seconds.
- **Little's law at unsaturated points:**
  - It does *not* hold as a transfer there. At TP1 8k c32, SpotLab E2E is 24.26 s vs 21.68 s published (+12%), with throughput −9%. SpotLab is slower overall *and* has lower TTFT.
  - At TP4 8k, E2E is within −9…+1% while TTFT is −36…−54%.
  - So the "time moved into decode" story is only true at the KV-saturated points.

## 3. Owner item: is our request stream steadier than reality?

### (a) Published arrival process vs harness, per point

| Points | Published load | Harness (`bench.py`) | Same kind? |
|---|---|---|---|
| MLPerf v5.1 Llama-8B Server (H100, L40S) | Rate-based: loadgen Poisson | `arrivals()` (`bench.py:146-155`): `random.expovariate(rate)`, seed 1, rounded to 1 ms. Measured gap CV = 0.999 (H100, 40.0 req/s), 0.994 (L40S) | Yes, real Poisson |
| MLPerf Offline, trtllm-bench (×4) | All at t = 0 | All at t = 0 | Yes |
| NVIDIA hub gpt-oss (vLLM), AWS Qwen3 (vLLM), NIM/genai-perf, InferenceX, Lambda DSV4 | Fixed concurrency (closed loop) | C sessions, zero-gap chained turns | Yes. Steady arrivals can't explain these misses |

- No point replaces Poisson with evenly spaced arrivals.
- One related simplification: in closed loop with fixed ISL/OSL, the sim settles into a perfectly regular stagger (one 8k prefill per ~226 ms at TP1 c32). Real systems add jitter, which would bunch arrivals somewhat. This is a possible small contributor to the unsaturated plateau, but it is not tested.
- For MLPerf Server, the remaining difference is the **fixed ISL 778**. Real CNN/DailyMail lengths vary, which adds service-time variance and therefore queueing at 88% utilization. This is unquantified.

### (b) Mooncake stitched replay (`composition = { op = "splice", copies, random_offset }`)

Raw `data/raw/mooncake/conversation_trace.jsonl` vs the adapter output vs the planner's ×0.5-scaled file vs what the engine received (`requests.parquet.release_s`, `frontier-llama70b-trace/runs/697c8aa33340541b`, 3 copies):

| Stream | n | rate/s | gap CV | zero-gap frac | 1 s IoD | 1 s max | 10 s IoD | 10 s max / p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raw trace | 12031 | 3.40 | 3.03 | 0.90 | 7.9 | 28 | 2.09 | 67 / 56 |
| adapter workload | 12031 | 3.40 | 3.03 | 0.90 | 7.9 | 28 | 2.09 | 67 / 56 |
| planner-scaled (rate ×0.5) | 12031 | 1.70 | 3.03 | 0.90 | 9.6 | 28 | 2.67 | 43 / 31 |
| engine releases, all copies | 19606 | 1.70 | 3.03 | 0.90 | 9.6 | 28 | 2.65 | 43 / 33 |
| engine, costed window [3600, 10800) | 12002 | 1.67 | 3.00 | 0.90 | 9.5 | 28 | 2.66 | 43 / 33 |
| Poisson at raw rate (reference) | 12031 | 3.42 | 1.01 | 0 | 1.0 | 12 | 1.06 | 52 / 48 |

IoD is the index of dispersion (var/mean of per-window counts); Poisson = 1.

- **Burstiness is preserved, not smoothed.**
  - Splice only rotates and shifts each copy (`spotlab-core/src/workload/sources/request.rs:8-11, 245-262`). The only distortion is one wrap seam per copy.
  - Planner frontier scaling (`tools/planner/plan/frontier.py:_scaled_trace`) is a pure time dilation, so CV is unchanged.
- **Caveat about the trace itself:**
  - Mooncake conversation timestamps are quantized to ~3 s ticks: 1180 distinct timestamps, gaps of 2997–3003 ms, 10.2 requests per tick on average, max 28. The arXiv and toolagent traces use the same tick.
  - So 90% of gaps are exactly 0, and requests in a tick arrive at the same instant (6 s ticks after the ×0.5 scaling).
  - At sub-tick scale, our input is therefore **burstier than reality**, not steadier. At this point that pushes simulated TTFT *up*, not down.
  - Consider jittering arrivals uniformly within each tick, as a pre-declared sensitivity and not a default change.

## 4. Before/after re-simulations (gpt-oss-120b on H200, vLLM 0.32-class)

TTFT and TPOT are p50. Throughput is output tok/s per GPU. Rows labeled "SpotLab" are the existing harness unless a variant is named.

| Point | Variant | TTFT ms | TPOT ms | E2E s | tok/s/GPU |
|---|---|---:|---:|---:|---:|
| TP1 8k c256 | published | 19667 | 77.6 | 99.0 | 2279.5 |
| | SpotLab (n = 10C) | 12677 | 90.8 | 105.9 | 2294 |
| | n = 5C | 12722 | 90.7 | 105.9 | 2291 |
| | `first_chunk`, n = 5C | 12526 | 91.6 | 106.3 | 2281 |
| | KV ×0.90 | 17635 | 83.1 | 103.5 | 2222 |
| | **KV ×0.85** | **19909** | **80.0** | 102.1 | 2205 |
| | KV ×0.80 | 23771 | 75.8 | 100.6 | 2159 |
| TP1 8k c512 | published | 156436 | 78.6 | 236.9 | 2294.6 |
| | SpotLab | 118599 | 90.8 | 211.3 | 2297 |
| | `first_chunk`, n = 5C | 118584 | 91.6 | 212.3 | 2284 |
| | KV ×0.90 | 161902 | 83.1 | 238.8 | 2227 |
| | **KV ×0.85** | **162511** | **80.3** | 244.6 | 2216 |
| TP1 8k c32 | published | 1062 | 20.15 | 21.68 | 1479.8 |
| | SpotLab (n = 5C) | 681 | 23.05 | 24.26 | 1347 |
| TP1 8k c64 | published | 1060 | 32.85 | 34.66 | 1887.0 |
| | SpotLab (n = 5C) | 682 | 38.60 | 40.17 | 1623 |

Concurrency ladders (n = 5C), published / SpotLab:

| TP4 8k/1k | c2 | c16 | c32 | c64 |
|---|---|---|---|---|
| TTFT ms | 141 / 90 | 547 / 261 | 560 / 261 | 567 / 261 |
| TPOT ms | 3.67 / 3.36 | 6.48 / 6.05 | 8.48 / 8.57 | 13.19 / 13.63 |
| E2E s | 3.89 / 3.53 | 7.17 / 6.44 | 9.23 / 9.03 | 14.07 / 14.21 |

| TP4 1k/1k | c2 | c16 | c64 | c128 | c256 | c512 |
|---|---|---|---|---|---|---|
| TTFT ms | 38 / 31 | 207 / 104 | 290 / 161 | 298 / 161 | 308 / 163 | 483 / 167 |
| TPOT ms | 3.59 / 3.22 | 5.37 / 4.77 | 7.78 / 8.28 | 10.84 / 9.75 | 14.21 / 13.86 | 24.21 / 21.81 |

## 5. Recommended changes (config and model; no code fix committed)

1. **Bench harness:**
   - Set `n = 5 × concurrency` for the NVIDIA hub points, derived from `total_output_tokens / osl` (`tools/validation/bench/points.json`).
   - Store `p50_e2el` as a published metric, so E2E is checked alongside the TTFT/TPOT split.
2. **KV capacity:**
   - Don't use AISim's `estimate_num_gpu_blocks` unadjusted for gpt-oss. At minimum, use the checkpoint weight bytes (65.25 GB) and the real device total (~150.7e9 on H200), and account CUDA-graph memory.
   - Better: calibrate against a vLLM "GPU KV cache size" log line for this tuple. I couldn't find a public one.
   - As a labeled sensitivity, `kv_blocks × 0.85` reproduces both saturated points within 2–4% on TTFT and TPOT (throughput −3.4%).
   - Check whether the same weight-bytes gap exists for other tuples before changing the planner's KV derivation. SpotLab sweeps size KV through the same AISim path.
3. **Async scheduling at P = 1:** model vLLM's default async scheduling for aggregated P = 1, i.e. allow `runner = "async_v2"` without PP. This is the largest remaining structural TTFT term at unsaturated load, and stock vLLM 0.32 runs it. It is a design change: it needs review before building. Until then, label TTFT "sync-scheduling, compute-only".
4. **Reporting:**
   - Keep the TTFT-optimism label.
   - The existing additive 0.3 s TTFT overhead sensitivity is about the right size for the unsaturated gpt-oss points (Δ ≈ 0.14–0.38 s), but it is not "frontend" overhead. Rename it to "scheduling + prefill-calibration".

## 6. Remaining uncertainty

- The 15% KV gap is inferred from throughput × TPOT, not from a vLLM log. About half of it is explained by identified memory terms.
- The async-scheduling effect is estimated (+1 step), not simulated. AISim's step model with async (which has its own knob) was not run.
- The gpt-oss 8k prefill under-prediction (c2 −36%) is mixed with frontend tokenization time. Without per-request server logs it can't be separated.
- At TP1 8k c32/c64, SpotLab is also 12–16% slower end-to-end while TTFT is lower. That points to the mixed prefill+decode step cost (AISim additive mixing), which this investigation didn't resolve.
- MLPerf Server (−86% on H100) is unresolved. The harness's Poisson is correct. Candidates:
  - the Red Hat SUT harness's batching or queueing;
  - fixed ISL in place of the variable-length dataset at 88% utilization;
  - the unknown vLLM 0.10 config: the API-server budget of 8192 is assumed.
- The published runs' vLLM versions and flags (gpu_memory_utilization, async scheduling, max_num_batched_tokens) are not in the hub records. All config conclusions assume defaults.
