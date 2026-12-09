# TTFT residuals after the first-pass diagnosis

Follow-up to `docs/design/ttft-diagnosis.md`. That document left three gaps unexplained. This one covers only those three; KV-cache sizing and vLLM async scheduling are out of scope and are handled elsewhere.

Binary: the main checkout's `bin/spotlab-run` (Dec 7), which reproduces the stored results (MLPerf H100 Server: TTFT mean 50.5 ms; gpt-oss TP1 c32: TTFT p50 681 ms, TPOT 23.05 ms). No SpotLab code changed: no simulator bug was found for any of the three gaps.

Scratch scripts and runs are in `/tmp/claude-1001/-home-agent-workspace-spot-lab/58217ccd-7513-5307-bba4-d16a28d31bc3/scratchpad/resid/`:

| Script | What it does |
|---|---|
| `bin/mlperf_var.py` | Open-loop and offline variants: ISL distribution, rate, n, vLLM scheduler flags, block size, KV blocks |
| `bin/closed_var.py` | Closed-loop variants (from the first pass's `variant.py`), plus `spec=` and client `gap=` overrides |
| `bin/cnn_isl.py` | Input-length distribution of the MLPerf CNN/DailyMail set; output in `cnn_isl.json` |
| `bin/steps.py`, `bin/ctxops.py` | Price single steps and per-op breakdowns with AISim's `AicEngine.from_spec`, the engine SpotLab's `AisimPricer` wraps |
| `bin/tok_time.py` | Tokenizer timing on vLLM-bench-style random prompts |
| `bin/compile_tp.py` | gpt-oss TP8 spec (a TP4 recompile is byte-identical to the stored one) |

The MLPerf submission files are under `mlperf/closed/RedHat/`. They come from the public results repository at <https://github.com/mlcommons/inference_results_v5.1/tree/main/closed/RedHat>.

## Summary

Revision 2 addresses an adversarial review (Codex). Verdicts were: gap 1 plausible, gap 2 not supported as a root cause, gap 3 plausible. Claims below are graded **confirmed** (direct evidence), **consistent** (fits the data, other explanations not excluded) or **open**.

| Gap | What is established | Status after correction |
|---|---|---|
| 1. MLPerf v5.1 Llama-3.1-8B Server, H100: TTFT 359 ms published vs 50 ms simulated | **Confirmed input errors.** (a) The submission's documented vLLM flags are 1024 batched tokens / 512 seqs / prefill threshold 256; we used 8192/1024/0. (b) Real CNN/DM prompt lengths have mean 871 and CV 0.49; we used a fixed 778. **Consistent:** (c) the run sits on the queueing knee by construction (p99 TTFT 1.91 s vs the 2 s limit), so a few percent of capacity error moves the mean TTFT by multiples | A vLLM 0.32-class replay with the submitted flags and the length distribution gives 141–143 ms (−60%). **The remaining gap (mean and tail) is open.** A uniform step-slowdown sweep (§1.5) is a sensitivity only. Simulated max passing target QPS is about 43–44 vs 39.5 submitted (one workload, 3 seeds) |
| 2. gpt-oss-120b TP1 8k/1k c32/c64: E2E +12–16%, TPOT +14/+17.5% | **Confirmed:** a 14–17.5% TPOT discrepancy, which SpotLab shares with AISim's own replay (within 1%). So the integration is consistent; the discrepancy sits in AISim timing, in the scheduling assumptions both share (budget, composition), or in both. **Not established:** which. Decode-only over-pricing is one reading, conditional on assumptions the published medians cannot check (§2.3) | Open; limitation text in §2.3 |
| 3. gpt-oss TP4 8k c2: TTFT 141 ms published vs 90 ms simulated | **Confirmed:** the client TTFT clock includes server-side text tokenization of the 8k prompt. **Consistent:** a two-point residual fit of `5 ms + 2.46 µs × ISL` (TP8 c1) has a plausible per-token slope. AISim's 8k prefill price needs no correction on the TP8 c1 points | At TP4 c2 several mechanisms fit about equally well: frontend as pre-admission delay 149 ms; a 16k budget alone 146 ms; published 141 ms (§3.2). Which one is at work is **not identifiable** from published data |

The closed-loop TTFT plateau is not identifiable from published data either (§3.3). A pre-admission frontend delay, a larger batched-token budget and async scheduling each move closed-loop TTFT by amounts comparable to the gap, mostly through the clients' phase. They have to be evaluated jointly, with engine admission and step traces, before any of them is called the cause.

## 1. MLPerf v5.1 Llama-3.1-8B Server (Red Hat, vLLM 0.10.0)

### 1.1 What the published number is

- **Source:** `results/XE8640_4xH100_vLLM/llama3.1-8b/Server/performance/run_1/mlperf_log_summary.txt`. The submission uses **1 GPU** ("4xH100-SXM-80GB system (1 GPU used)", `systems/XE8640_4xH100_vLLM.json`), on a VM under OpenShift Virtualization.
- **Metric:** 359.3 ms is LoadGen's *mean* first-token latency, measured client-side from each query's scheduled issue time to the SUT's `FirstTokenComplete` call.
- **Published TTFT distribution:**
  - p50 223.6 ms;
  - p90 809 ms;
  - p99 1911 ms;
  - max 2283 ms.
- **TPOT:** mean 23.1 ms, p50 23.6 ms.
- **Constraints for `llama3_1-8b` Server:**
  - `ttft_latency` 2 s and `tpot_latency` 100 ms, at the 99th percentile (`mlperf.conf`: `*.Server.target_latency_percentile = 99`);
  - early stopping on both, "Run successful";
  - `min_duration` 600 s.
- **Load:**
  - `target_qps` 39.5; scheduled 39.64/s; completed 39.56/s;
  - 26,736 queries (2 × 13,368) over 674 s;
  - `sample_concatenate_permutation = 1`, so each sample is used twice.
  - Our harness used rate 39.875 (from 5103.99/128) and n = 13,368.
- **Output length (assumption):** 5103.99 / 39.56 = 129.0 reported tokens per sample. The harness sends `max_tokens 128`, `min_tokens 1` and no `ignore_eos`. It reports tokens by re-tokenizing the response text and appends EOS on `finish_reason == "length"`. So 129 does not establish the generated-length distribution. All replays here use a fixed output of 128 tokens. That stays an explicit assumption until per-query counts are available.
- **Documented flags vs effective LoadGen settings:**
  - The engine flags come from the README linked from the measurement directory (§1.2).
  - The measurement-directory `user.conf` says `target_qps = 0.5`, `min_duration = 120000`. The executed run differs: the command line passes `--target-qps 39.5`, and the code-directory `user.conf` sets 600 s.
  - The executed detail log is authoritative: `effective_target_qps` 39.5, scheduled 39.64/s, `effective_min_duration_ms` 600000.
- **Operating point:** the submitter picks the QPS. MLPerf Server reports the highest QPS that still meets the p99 constraints, and here p99 TTFT is 1.91 s against a 2 s limit. The run therefore sits, by construction, at the knee of the TTFT-vs-load curve.

### 1.2 Actual vLLM flags and harness

From `code/llama3.1-8b/README.md`, section "Running the harness for MLPerf Server Scenario / On H100":

```
vllm serve --max-model-len 131072 --disable-log-requests --max_seq_len_to_capture 1024 --block-size 16
  --gpu-memory-utilization 0.91 --max-num-batched-tokens 1024 --max-num-seqs 512
  --cuda-graph-sizes 4232 --long-prefill-token-threshold 256
python3 SUT_VLLM_SingleReplica_Server.py ... --target-qps 39.5 --api-server-url http://localhost:8000 --coalesce
```

- KV dtype is `auto` (BF16) for the H100 Server run. The FP8 KV cache appears only on the Offline and L40S command lines.
- **Harness:** `SUT_VLLM_SingleReplica_Server.py`.
  1. `issue_query` puts each sample on a queue.
  2. One worker thread spawns a Python thread per query.
  3. That thread detokenizes the stored token IDs to text and POSTs a streaming `/v1/completions` request with `requests`.
  4. On the first non-empty SSE chunk, it re-encodes the token and hands it to a thread that calls `lg.FirstTokenComplete`.
- `server_coalesce_queries = true` (detail log) only merges queries that are already due when LoadGen's issue thread wakes.
- The client adds a few ms per query: detokenize ~870 tokens, HTTP, server-side tokenization (~2 µs/token, so ~2 ms), and Python thread hand-offs. That is small next to 359 ms.
- **L40S:** default scheduler flags (vLLM 0.10 on a GPU under 70 GiB: 2048 batched tokens, 256 sequences, no threshold), `--kv-cache-dtype fp8 --max-model-len 2668 --gpu-memory-utilization 0.96`, FlashInfer, no `--coalesce`. These are the defaults `bench.py` already uses (`sched_defaults`, `tools/validation/bench/bench.py:86`), except for the KV dtype.

### 1.3 Input lengths: the fixed 778 is wrong

- **Dataset definition:** Red Hat's `download_cnndm.py` builds the dataset as `tokenizer.encode(template.format(article))`: the CNN/DailyMail 3.0.0 validation split (13,368 articles) with the "Summarize the following news article in 128 tokens…" template, and BOS, with no truncation.
- **Measurement:** I re-tokenized it with the Llama-3.1 tokenizer (ungated NousResearch mirror):

| Statistic | Value |
|---|---|
| n | 13,368 |
| mean | **870.7** |
| std | 430.1 (CV 0.49) |
| min / p10 / p50 / p90 / p99 / max | 79 / 391 / 784 / 1479 / 2118 / **2540** |

- **Check:** the maximum, 2540, plus 128 output tokens is exactly the L40S `--max-model-len 2668`. That confirms the tokenization.
- **Our input:** `points.json:12` uses a fixed `isl` of 778, which matches the median, not the mean. The mean is 12% higher and highly variable.
- **Round trip:** the reviewer re-derived all 13,368 lengths independently and confirmed that the harness's detokenize/retokenize round trip keeps every length with this tokenizer.

### 1.4 Length-distribution replay with the submitted flags (H100 Server)

This is a **vLLM 0.32-class replay with the submitted flag values and the CNN/DM prompt-length distribution**. It is not a reproduction of the vLLM 0.10.0 engine or of the exact LoadGen query sequence.

**Setup:**
- spotlab-run `--mode ff`;
- Poisson arrivals, seed 1, at the scheduled 39.64/s;
- 26,736 requests;
- fixed output of 128 tokens.

**Prompt lengths, two variants:**
- *iid*: lengths drawn with replacement from the 13,368 measured lengths.
- *perm*: two back-to-back random permutations of the set, as LoadGen's `sample_concatenate_permutation` issues them. The permutation is not LoadGen's own RNG stream. Its seeds are in the detail log, but the LoadGen generator is not reproduced here.

**KV:** block 16 runs use `kv_blocks` × 4, so capacity is unchanged. Block size alone changes nothing: 140.6 ms with block 64 or 16.

| Variant | TTFT mean | p50 | p90 | p99 | TPOT mean | Note |
|---|---:|---:|---:|---:|---:|---|
| Published | **359.3** | **223.6** | **809** | **1911** | **23.1** | |
| Stored SpotLab (fixed 778, 8192/1024/0, rate 39.875, n 13,368) | 50.5 | 44.5 | 82.0 | 124.8 | 19.1 | Reproduced |
| + real rate 39.64, n 26,736 | 49.3 | 43.6 | 79.7 | 123.2 | 18.5 | |
| + CNN ISL only | 70.4 | 62.4 | 121.8 | 188.4 | 28.4 | |
| + flags only (1024 / 512 / 256) | 96.9 | 91.9 | 129.1 | 198.7 | 17.0 | |
| ┗ `long_prefill_token_threshold` 256 alone | 120.7 | 114.9 | 173.5 | 238.6 | 20.7 | |
| ┗ `max_num_batched_tokens` 1024 alone | 48.8 | 41.3 | 83.3 | 145.8 | 14.8 | |
| CNN ISL + threshold 256 | 166.9 | 147.1 | 288.7 | 455.7 | 30.9 | |
| CNN ISL + 1024 / 512 (no threshold) | 84.8 | 66.1 | 170.9 | 313.1 | 17.1 | |
| **CNN ISL (iid) + all flags** | **140.6** | 120.6 | 250.3 | 418.8 | 19.6 | −61% |
| **CNN ISL (perm) + all flags** | **143.3** | 122.4 | 252.3 | 457.3 | 19.6 | −60% |

- **Why the threshold matters:** it limits a prompt to 256 tokens per step, so an 870-token prompt prefills over about 4 steps instead of 1. That alone takes TTFT from 49 to 121 ms.
- **Interaction:** the 1024 budget then shortens the steps, and the ISL variance adds queueing.
- **Version semantics of the cap:**
  - vLLM 0.10.0 applies the cap unconditionally (`vllm/v1/core/sched/scheduler.py`, v0.10.0).
  - SpotLab follows vLLM 0.32, which skips it when at most one request is running or waiting (`src/scheduler/scheduler.rs:1787`).
  - **Quantified:** in the replay, only the first of 26,736 arrivals finds the engine empty. At the 1st percentile, an arriving request finds 56 others in the system. The cap is therefore applied to every request but one in both versions, and this difference is negligible here: about 1 request in 26,736.
  - Other 0.10-vs-0.32 differences (kernels, CPU step overhead, and sync scheduling, which 0.10 runs by default) are not priced separately. They are part of what §1.5 leaves open.

### 1.5 The remaining gap: open, with a slowdown sensitivity

**Capacity:** under the Server flags, offering all requests at t = 0 gives 5693 tok/s, i.e. 44.5 req/s. The published 39.64 req/s is 89% of SpotLab's capacity.

**Step-slowdown sensitivity.** This sweep only shows how steep the knee is; it is not an explanation. AISim prices stay fixed, and no value of k is claimed to be the physical slowdown.

- **Method:** slowing every step by a factor k at a fixed arrival rate λ is exactly equivalent to running at rate kλ and multiplying all times by k. This holds for this compute-only replay: the same exponential draws are scaled, and the lengths come from an independent RNG.

| k (uniform step slowdown) | TTFT mean | p50 | p90 | p99 | TPOT mean |
|---:|---:|---:|---:|---:|---:|
| 1.000 | 140.6 | 120.6 | 250.3 | 418.8 | 19.6 |
| 1.043 | 196.4 | 161.0 | 373.8 | 623.1 | 21.8 |
| 1.070 | 272.3 | 217.6 | 539.3 | 896.1 | 23.2 |
| 1.080 | 320.3 | 255.9 | 635.1 | 1104 | 23.7 |
| 1.085 | 355.2 | 287.1 | 707.1 | 1256 | 24.0 |
| 1.090 | 396.2 | 320.8 | 789.9 | 1422 | 24.2 |
| Published | 359.3 | 223.6 | 809 | 1911 | 23.1 |

- **No single k matches all metrics:**
  - At k = 1.07, mean TPOT matches, but mean TTFT is 272 vs 359 and p99 is 0.90 vs 1.91 s.
  - At k = 1.085, mean TTFT matches, but p50 is 287 vs 224 and p99 is 1.26 vs 1.91 s.
- **What the sweep shows:** the knee is steep, about +10% of mean TTFT per 1% of k. It does not show that a uniform step-time error is the mechanism. The published distribution also has a different shape: lower median and heavier tail. That points to something this replay lacks, such as engine-version behavior, harness jitter or arrival-sequence details. It is unquantified.
- **Offline is not independent evidence of a Server step-time error.** H100 Offline with the submission's Offline flags gives SpotLab 6049 tok/s vs 5777 published, **+4.7%**. But that run differs from the Server run in:
  - flags (4096 batched tokens, 1024 seqs);
  - KV precision (FP8 KV approximated as 2× BF16 capacity, so attention is priced as BF16);
  - request count (13,368 simulated vs 40,104 in the submission).

  The stored offline result, with fixed 778 and LLM-class defaults, was +2.7%. With the CNN ISL and stored defaults it is 5547 (−4.0%). The offline comparison is flag-sensitive at the ±5% level.

**Max passing target QPS: a one-workload comparison against the submitted target.** MLPerf Server requires p99 TTFT ≤ 2 s and p99 TPOT ≤ 100 ms, each with LoadGen's finite-sample early-stopping check. The submission reports a *passing target* of 39.5. That is a lower bound on the real system's capacity, not its ceiling.

SpotLab replay, 26,736 requests. TPOT p99 is 23.2 ms everywhere (constraint 100 ms), so TTFT decides:

| Target QPS | Lengths, seed | TTFT > 2 s (of 26,736) | p99 TTFT (ms) | Pass? |
|---:|---|---:|---:|---|
| 43.0 | perm, seeds 1 / 2 / 3 | 0 / 0 / 0 | 994 / 1280 / 1707 | pass ×3 |
| 43.5 | perm, seeds 1 / 2 / 3 | 0 / 270 / 967 | 1194 / 2005 / 2451 | pass, fail, fail |
| 43.8 | iid, seed 1 | 2 | 1762 | pass |
| 44.0 | iid, seed 1 | 195 | 1963 | pass (p99 under 2 s; 195 < 1% of queries) |
| 44.0 | perm, seeds 1 / 2 / 3 | 0 / 2858 / 5876 | 1537 / 3107 / 3970 | pass, fail, fail |
| 44.2 | iid, seed 1 | 2014 | 2315 | fail |
| 44.2 | perm, seed 1 | 12 | 1825 | pass |
| 44.4 | perm, seed 1 | 5915 | 2796 | fail |

The "pass" labels check p99 only; LoadGen's early-stopping bound is slightly stricter.

- **Bracket:** the simulated passing target is about **43.0–44.0** QPS, depending on seed and on whether lengths are iid or permuted. That is **+9 to +11%** over the submitted 39.5.
- **Seed sensitivity:** at the knee, one seed is not enough. At 44.0, the pass/fail outcome flips with the arrival seed.
- **Caveat:** this is a capacity comparison under a vLLM 0.32-class replay. A benchmark-equivalent estimate would need LoadGen's own query sequence, its early-stopping computation, and the vLLM 0.10 engine.

### 1.6 L40S Server (published TTFT mean 123.7 ms, TPOT 48.3 ms)

| Variant | TTFT mean | p50 | p90 | p99 | TPOT mean |
|---|---:|---:|---:|---:|---:|
| Published | 123.7 | 104.2 | 208.2 | 407.2 | 48.3 |
| Stored SpotLab (fixed 778) | 83.0 | 68.9 | 127.2 | 216.2 | 27.9 |
| + rate 9.37 (scheduled), n 13,368 | 82.5 | 68.5 | 126.2 | 215.8 | 27.6 |
| + CNN ISL (block 16, FP8 KV × 2: no change) | 99.1 | 84.1 | 175.5 | 291.0 | 31.2 |
| + k = 1.12 (sensitivity) | 128.2 | 107.8 | 233.5 | 383.2 | 42.0 |

- **Load:** utilization is lower here: 1185 of 1847 tok/s, i.e. 64% of SpotLab's saturated capacity. The ISL fix alone recovers half the TTFT gap.
- **The TPOT gap is large:** −35%, against −15% on H100.
- **Offline with the real L40S flags** (`--max-num-batched-tokens 16384 --max-num-seqs 512 --long-prefill-token-threshold 256`, FP8 KV, CNN ISL): 1711 tok/s vs 1642 published, i.e. +4.2%. The stored number was +16%.
- **Interpretation:**
  - Offline is +4.2% under the submission's flags, with the same caveats as H100 (FP8 KV approximated as capacity only).
  - The large Server TPOT gap matches no uniform slowdown: k = 1.12 matches the TTFT distribution but gives TPOT 42 vs 48.
  - The leading candidate is FP8 KV attention: FlashInfer with FP8 KV on Ada is not priced by AISim, since the spec is BF16 KV. This is unverified.

### 1.7 Ruled out (MLPerf)

| Candidate | Evidence |
|---|---|
| Arrival process | Real Poisson on both sides (first pass); the LoadGen schedule is Poisson at 39.64/s |
| KV capacity | Not binding: 7597 × 64 BF16 tokens vs about 130 running × ~1000 tokens |
| Block size 16 vs 64 | Identical results |
| Async scheduling | vLLM 0.10.0 does not enable it by default |
| Client overhead | A few ms per query (§1.2); cannot produce hundreds of ms in open loop at these rates |

## 2. gpt-oss-120b TP1 8k/1k at c32/c64: E2E slower while TTFT is lower

### 2.1 Observed discrepancy, and what SpotLab/AISim agreement does and doesn't show

- **Observed:** relative to the published hub numbers, simulated TPOT p50 is +14.4% (c32) and +17.5% (c64), and E2E is +12% and +16%.
- **Agreement with AISim replay:** SpotLab and AISim's own replay agree within 1%:
  - TPOT 23.05 vs 23.26 ms (c32) and 38.60 vs 38.80 ms (c64);
  - throughput within 0.1% (`results.json`).
- **What the agreement shows:** the integration is consistent. Both run on the same timing tables and similar scheduling assumptions: the bench's 8192-token budget, sync scheduling, fixed lengths. So the agreement **does not** show that those shared assumptions match the hub's real runs.
- **Bookkeeping check:** SpotLab's own TPOT is reproduced by this identity, given AISim's step prices (`steps.py`):

  ```
  (OSL−1)·TPOT ≈ (OSL−1)·D(B) + (c−1)·P_marg
  ```

  - D(B) is AISim's decode-only step at B = c running and mean context 8704.
  - P_marg is the extra cost of a step that carries one 8k chunk.
  - **Prices:** D(32) = 17.07 ms, D(64) = 26.58 ms, isolated 8k prefill 213.8 ms. AISim's Operations dispatch prices a mixed step as one forward pass, not additively.
  - **Solved for P_marg from SpotLab's TPOT:** c32 197 ms, c64 195 ms, as expected (213.8 − D).
  - **Scope:** this is a check of SpotLab's own accounting. It assumes a fixed decode batch and exactly one mixed-prefill contribution per other client. Those assumptions hold in SpotLab's steady stagger; they are unverified for the real runs.

### 2.2 Inputs checked; the budget is material and unknown

| Input | Finding |
|---|---|
| Lengths | Fixed 8192/1024, `random`; hub totals are exact multiples |
| n | 5C (first pass; p50 unchanged) |
| `max_num_seqs` | 1024, not binding |
| KV capacity | Not binding at c32/c64 |
| Routing | AISim prices the gpt-oss MoE with `workload_distribution = "power_law_1.2"` (spec JSON). With `balanced` it gets worse: c32 TPOT 34.2 ms, D(32) 29.9 ms. `power_law_1.01` is within 1–5% of the default. Routing is not the lever |

- **Budget: material and unknown.** At c32 the hub's `max_num_batched_tokens` changes TPOT by 4–9% in SpotLab:
  - 16384: TPOT 22.13 ms, TTFT 1011 ms;
  - 32768: TPOT 21.07 ms, TTFT 1440 ms;
  - published: TPOT 20.15 ms, TTFT 1062 ms.
- **Consequence:** batch composition (chunking, how many prefills share a step) is therefore not pinned down, and §2.3 cannot treat it as known.

### 2.3 Where the discrepancy sits: not localized

- **Published inputs to the identity:**
  - c32: 1023 · 20.15 ms = 20.61 s;
  - c64: 1023 · 32.85 ms = 33.60 s.
- **Two readings,** each **conditional** on the real runs having SpotLab's composition: fixed B = c and one 8k chunk per other client per lifetime, with the 8192 budget.

| Reading | Implied | vs AISim |
|---|---|---|
| (a) Decode priced right | P_marg = 101.6 ms (c32), 101.7 ms (c64) | −48% |
| (b) Mixed-prefill cost priced right (P_marg ≈ 197 ms) | D(32) = 14.2 ms, D(64) = 20.7 ms | −17%, −22% |

- **Evidence that leans toward (b):**
  - The saturated c256 point is consistent with P_marg ≈ 194 ms and D within ~1% of AISim. This uses B ≈ throughput × median TPOT = 177 rows. That is an occupancy proxy, not an observed batch size or step clock, so this is weak evidence.
  - The same identity at TP4 implies decode within −4…+6.5% of AISim (c16–c64).
- **Why neither reading is established:**
  - Published medians reveal neither the batch composition nor the step clock.
  - The budget alone moves c32 TPOT by 4–9%.
  - A ~120 ms TP1 8k prefill is **not** excluded by the TP8 numbers. TP8 TTFT does not bound TP1 prefill tightly enough.
  - The earlier claim that reading (a) is ruled out is withdrawn.
- **AISim op detail, for whoever follows this up:**
  - In AISim's TP1 B = 32 decode step, the MoE is 12.36 of 17.07 ms (36 × 0.343 ms, "silicon", kernel `vllm_gptossmxfp4moe_triton_oaitritonmxfp4expertsmonolithic`).
  - The TP1 MoE table jumps from 0.343 ms (32 tokens) to 0.514 ms (48) and 0.527 ms (64). The jump appears in the vLLM 0.19–0.32 data alike (±10%).
- **Measurement that would localize it:** on one H200 at TP1, using the hub's actual vLLM version, budget and scheduler settings, record per-step wall times (vLLM step-level timing or an nsys trace) for:
  1. decode-only steps at B = 32 and 64, context ~8.7k;
  2. mixed steps at the same B carrying one 8161-token chunk (and the 31-token tail);
  3. a pure 8k prefill.

  These are matched row counts, contexts and chunk sizes, compared against `steps.py` prices. In addition, the engine admission log for the c32/c64 runs would give the real batch composition.
- **Limitation statement (no AISim refit, by policy):**

  > For gpt-oss-120b at TP1 on H200, SpotLab (like AISim's own replay, pin c231f32b, vLLM 0.32 op data) gives closed-loop 8k/1k TPOT 14–17.5% above the published NVIDIA hub values at 32–64 concurrent requests. That is end-to-end latency 12–16% high and throughput 9–14% low. The cause is not localized: AISim step prices (decode or mixed-prefill), the hub's unknown scheduler budget, and batch composition are all candidates. TP4 points are within −10…+7% on TPOT. Treat TP1 gpt-oss latency at low-to-mid concurrency as possibly pessimistic by ~15%.

## 3. gpt-oss 8k prefill at low concurrency (TP4 c2: 90 vs 141 ms)

### 3.1 The TTFT clock includes the frontend; its size is a fitted estimate

- **Clock (confirmed):** for streaming text completions, `vllm bench serve` acquires its concurrency slot, starts the timer just before the POST, and stops it on the first qualifying SSE chunk (`vllm/benchmarks/lib/endpoint_request_func.py`). Server-side text tokenization of the prompt is therefore inside client TTFT. Dataset preparation and semaphore wait are outside it.

| Point (published) | 1k TTFT | 8k TTFT | AISim prefill 1k / 8k | Residual 1k / 8k |
|---|---:|---:|---:|---:|
| TP8 c1 | 22.4 | 82.9 | 14.9 / 57.8 | 7.5 / 25.1 |
| TP4 c2 (SpotLab c2: 30.8 / 90.5) | 37.7 | 140.8 | 22.2 / 83.4 | 6.9 / 50.3 (vs SpotLab) |

- **Frontend fit (two-point residual fit):** two TP8 c1 residuals and two parameters give `5.0 ms + 2.46 µs × ISL`. That is 7.5 ms at 1k and 25.2 ms at 8k. A two-point fit has no degrees of freedom left: it reproduces TP8 c1 by construction.
- **Uncertainty:**
  - **Slope:** independent sources support only its order of magnitude:
    - AISim's host-cost evidence: ~1.9–2.4 µs/token for vLLM on H200 hosts, but idle, single-thread, on AgentX chat text;
    - my measurement of the gpt-oss tokenizer on random-token text: 3.06 µs/token at 8k, but on a slower Skylake VM, not the hub's host.
    - A plausible range is ~1.9–3.1 µs/token, i.e. **±6 ms** at 8k.
  - **Intercept:** it absorbs everything else that differs at 1k, so it is uncertain by several ms.
  - **Data quality:** the TP8 c1 1k record is weak. It reports only 4,755 input tokens over 5 requests (nominal 5,120), so its residual carries extra error.
  - **Overall:** the 8k frontend term is **~25 ± 8 ms**.
- **AISim's 8k prefill:** with this term, AISim's 8k prefill needs no correction at TP8 c1, which has no other client. The TP4 8k prefill breakdown (`ctxops.py`):
  - MoE 49.8 ms (measured at exactly 8192 tokens);
  - 2 × 8.6 ms MoE dispatch;
  - attention 6.7 ms (partly measured, partly interpolated);
  - small GEMMs.

  AISim's per-op coverage fractions are not populated. The "AISim prefill is fast at 8k" hypothesis (R3 of the first pass) is not supported, but it is not excluded either within the ±8 ms frontend uncertainty.

### 3.2 TP4 c2: consistent with several mechanisms

- **Modeling convention (revised):** the frontend time is **pre-admission service**. It starts when the client sends, and it runs while the request already holds its client slot. So it belongs inside both TTFT and E2E. In the closed-loop harness it is represented as a deterministic predecessor gap of 25.2 ms, with release delayed by the gap, and the gap is added back to TTFT and to E2E.
- **Response-side delays are excluded on purpose:** detokenization, SSE delivery and client parsing come after the request's last engine step. They delay the successor and are not part of this term. Shifting them into pre-admission time would change batching. They are not modeled here, and they should be modeled separately if at all.

TP4 8k c2, TTFT p50:

| Variant | Engine p50 | Client p50 |
|---|---:|---:|
| Published | | **140.8** |
| SpotLab, zero gap, budget 8192 (stored) | 90.5 | 90.5 (115.7 with the frontend added but no phase effect) |
| SpotLab, frontend as pre-admission gap 25.2 ms, budget 8192 | 123.9 | **149.1** |
| SpotLab, zero gap, budget **16384** | 146.4 | **146.4** |
| SpotLab, 1k c2 with gap 7.5 ms | 30.8 | 38.3 (published 37.7) |

- **What the runs show:**
  - With the 8192 budget and zero gap, SpotLab's two clients settle into a stagger of one prefill step and never collide (per-request trace: 90.3 / 90.7 ms every cycle).
  - A pre-admission gap longer than a decode step makes them re-arrive together, so one waits for the other's prefill.
  - A 16k budget instead prefills both in one step.
  - Both variants land within 4–6% of the published value, and async scheduling (out of scope here) is a third candidate.
  - Published TP8 c1 → c2 adds 26.5 ms, roughly half an 8k prefill. That is consistent with any mechanism in which the two clients' prefills collide.
- **Conclusion:** the gap is consistent with frontend time inside the TTFT clock plus a client-collision mechanism. Pre-admission phase shift, a larger budget and async scheduling are all candidates. Distinguishing them needs engine-admission timestamps and step traces from a real run. **Phase locking is not established as the cause.**

### 3.3 Higher concurrency (for the async-scheduling work)

TTFT p50 in ms. "+ frontend" is the closed loop with a 25.2 ms (8k) or 7.5 ms (1k) pre-admission gap, added back to TTFT. "16k budget" uses zero gap.

| Point | Published | SpotLab (stored) | + frontend | 16k budget | First-pass async estimate |
|---|---:|---:|---:|---:|---:|
| TP4 8k c16 | 547 | 261 | 617 | 302 | ~350 |
| TP4 8k c32 | 560 | 261 | 608 | | ~350 |
| TP4 8k c64 | 567 | 260 | 433 | 452 | ~350 |
| TP1 8k c32 | 1062 | 681 | 907 | 1011 | ~907 |
| TP1 8k c64 | 1060 | 681 | 682 | 1189 | ~907 |
| TP4 1k c16 | 207 | 104 | 125 | | |
| TP4 1k c64 | 290 | 161 | 161 | | |
| TP4 1k c256 | 308 | 163 | 163 | | |

- **Effect sizes:** each mechanism moves some points by amounts comparable to the gap, and none fits all points. The frontend phase effect is idealized: SpotLab is deterministic, and real jitter partly unlocks clients.
- **Interaction:** the mechanisms interact through the closed loop's phase, so they are not additive.
- **Recommendation:** evaluate budget, async scheduling and a pre-admission frontend delay jointly, with uncertainty on the delay (`5 ms + 2.46 µs × ISL`, ±8 ms at 8k). Before attributing the plateau to any one of them, check against engine-admission and step traces where available.

## 4. Recommended changes (not made here)

1. **MLPerf points (`tools/validation/bench/points.json:12,23`):**
   - Replay the CNN/DM length distribution (lengths from `cnn_isl.py`, issued as back-to-back permutations, stored under `data/`), with rate = scheduled QPS and n = 26,736 (H100) / 13,368 (L40S).
   - For the H100 Server point, use `max_num_batched_tokens 1024`, `max_num_seqs 512`, `long_prefill_token_threshold 256`. `bench.py:212` hard-codes the threshold to 0, so it needs a per-scenario override.
   - For the offline points, use the submission's own flags.
   - Label these replays "vLLM 0.32-class with submitted flags; fixed OSL 128".
   - Report the simulated max passing target QPS (both constraints, several seeds) next to mean TTFT, and label mean TTFT at the knee as capacity-sensitive.
2. **Closed-loop hub points:**
   - Add the frontend as a labeled pre-admission sensitivity, inside TTFT and E2E, with its uncertainty, next to budget and async variants.
   - A frontend model in SpotLab proper is a design change. It needs review first and coordination with the async-scheduling work.
3. **Limitation text** for gpt-oss TP1: §2.3.

## 5. Still open

- **H100 Server:** the remaining mean and tail gap. Simulated 141–143 ms vs 359 ms; p99 0.42–0.46 s vs 1.91 s. Candidates:
  - vLLM 0.10.0 engine behavior (sync scheduling, kernels);
  - the VM;
  - harness jitter;
  - generated-length distribution;
  - LoadGen's exact query sequence.
- **L40S Server TPOT (−35% after corrections):** FP8 KV attention is suspected but unverified.
- **gpt-oss TP1:** which of AISim decode pricing, AISim mixed-prefill pricing, budget or composition produces the 14–17.5% TPOT gap. The measurement that would settle it is in §2.3.
- **Closed-loop TTFT:** the joint attribution among frontend pre-admission time, scheduler budget and async scheduling.
