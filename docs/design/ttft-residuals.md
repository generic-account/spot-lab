# TTFT residuals after the first-pass diagnosis

Follow-up to `docs/design/ttft-diagnosis.md`. That document left three gaps unexplained. This one covers only those three; KV-cache sizing and vLLM async scheduling are out of scope and are handled elsewhere.

Binary: the main checkout's `bin/spotlab-run` (Dec 7), which reproduces the stored results (MLPerf H100 Server: TTFT mean 50.5 ms; gpt-oss TP1 c32: TTFT p50 681 ms, TPOT 23.05 ms). No SpotLab code changed: none of the three gaps comes from a simulator bug.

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

| Gap | Confirmed cause | Residual after correction |
|---|---|---|
| 1. MLPerf v5.1 Llama-3.1-8B Server, H100: TTFT 359 ms published vs 50 ms simulated | Wrong harness inputs plus knee amplification. **(a) The submission's vLLM flags:** `--max-num-batched-tokens 1024 --max-num-seqs 512 --long-prefill-token-threshold 256`; we used the defaults 8192/1024/0. **(b) Real CNN/DM input lengths:** mean 871, CV 0.49; we used a fixed 778. **(c) The operating point:** MLPerf Server runs at the largest QPS that keeps p99 TTFT ≤ 2 s (published p99 is 1.91 s), so TTFT sits on the queueing knee, where a few percent of capacity error moves the mean by multiples | With (a) and (b): 141 ms (−61%). A uniform 7.0% step-time slowdown also matches published TPOT (23.1 ms) and brings the mean to 272 ms. 8.5% gives 355 ms. The same corrections bring offline throughput to +4.3%, so the residual is a ~4–8% capacity over-prediction that the knee amplifies, not a TTFT mechanism. L40S: same story; see §1.6 |
| 2. gpt-oss-120b TP1 8k/1k c32/c64: E2E +12–16%, TPOT +14/+17.5% | **AISim's TP1 step prices**, not SpotLab's batch composition and not harness inputs. SpotLab's TPOT is within 1% of AISim's own replay. It also follows exactly from AISim's per-step prices: TPOT = D(B) + (c−1)·P_marg / 1023. The published data cannot say which AISim op is off. The reading consistent with the saturated points: decode steps at B = 32/64 are 17%/22% too expensive at TP1; TP4 is within −4…+12% | Limitation (no AISim refit, per policy); numbers in §2 |
| 3. gpt-oss TP4 8k c2: TTFT 141 ms published vs 90 ms simulated | **Frontend.** vLLM tokenizes the 8k-token prompt (~2.46 µs/token, ~20 ms) and adds ~5 ms of fixed overhead. In a closed loop this delay also **changes the clients' phase**: with c = 2 the two clients lock together and one waits for the other's prefill. AISim's 8k prefill price is **not** fast: TP8 c1 8k, which has no interference, is matched exactly after the frontend term | 149 ms vs 141 (+6%) with the frontend modeled as a client-side delay. 1k: 38.4 vs 37.7 ms |

A finding that matters beyond these three gaps (§3.3): adding the same frontend delay to the closed-loop harness moves TP4 8k c16/c32 TTFT from −52%/−53% to +13%/+9%, and TP1 c32 from −36% to −15%. SpotLab has no frontend model, and its deterministic closed loop settles into a perfect stagger. Real clients get phase-locked by the frontend delay. Whoever works on async scheduling should weigh this mechanism against the one-step async term before attributing the closed-loop TTFT plateau to async.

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
- **Output length:** 5103.99 / 39.56 = 129.0 tokens per sample. The harness sends `max_tokens 128`, `min_tokens 1`, no `ignore_eos`, and appends EOS on `finish_reason == "length"`, so virtually every sample generates 128 tokens.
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

### 1.4 Reproduction with corrected inputs (H100 Server)

Setup: spotlab-run `--mode ff`; Poisson arrivals with seed 1; ISL drawn from the 13,368 measured lengths; 26,736 requests. Block 16 runs use `kv_blocks` × 4, so capacity is unchanged. Block size alone changes nothing: 140.6 ms with block 64 or 16.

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
| **CNN ISL + all flags (corrected inputs)** | **140.6** | 120.6 | 250.3 | 418.8 | 19.6 | −61% |

- **Why the threshold matters:** it caps every prompt at 256 tokens per step (vLLM V1; SpotLab models it in `src/scheduler/scheduler.rs:1787`). A 870-token prompt therefore prefills over about 4 steps instead of 1. That alone takes TTFT from 49 to 121 ms.
- **Interaction:** the 1024 budget then shortens the steps, and the ISL variance adds queueing.

### 1.5 The remaining gap is knee amplification of a few-percent capacity error

- **Capacity under the Server flags:** all requests offered at t = 0 give 5693 tok/s, i.e. 44.5 req/s. The published 39.64 req/s is 89% of SpotLab's capacity.
- **Time dilation:** slowing every step by a factor k at a fixed arrival rate λ is exactly equivalent to running at rate kλ and multiplying all times by k. The same exponential draws are scaled, and the ISL draws come from an independent RNG.

| k (uniform step slowdown) | TTFT mean | p50 | p90 | p99 | TPOT mean |
|---:|---:|---:|---:|---:|---:|
| 1.000 | 140.6 | 120.6 | 250.3 | 418.8 | 19.6 |
| 1.043 (the offline gap, below) | 196.4 | 161.0 | 373.8 | 623.1 | 21.8 |
| **1.070** | 272.3 | 217.6 | 539.3 | 896.1 | **23.2** (published 23.1) |
| 1.080 | 320.3 | 255.9 | 635.1 | 1104 | 23.7 |
| **1.085** | **355.2** (published 359.3) | 287.1 | 707.1 | 1256 | 24.0 |
| 1.090 | 396.2 | 320.8 | 789.9 | 1422 | 24.2 |

- **Independent capacity check:** H100 Offline with the submission's own Offline flags (`--max-num-batched-tokens 4096 --max-num-seqs 1024 --kv-cache-dtype fp8`; KV × 2 for FP8; CNN ISL) gives SpotLab 6049 tok/s vs 5777 published, i.e. **+4.3%**. The stored result, with fixed 778 and LLM-class defaults, was +2.7%. With the CNN ISL and the stored defaults it is 5547 (−4.0%); the published offline value depends on the flags as well.
- **Interpretation:**
  - The real H100 is about 4–8% slower per unit of work than AISim's vLLM 0.32-class prices. Published TPOT pins it near 7%. Plausible contributors are vLLM 0.10 (no async scheduling, so CPU step overhead is exposed) and the VM. I can't decompose this further without server logs.
  - At the knee, dTTFT/dk is about +10% of TTFT per 1% of k.
  - So the −86% TTFT error is not a TTFT-model error: a 7–8.5% step-time error and the two input fixes account for it.
- **Shape mismatch:**
  - The published distribution is more dispersed than SpotLab's at the matching mean: at k = 1.085, p50 287 vs 224 published and p99 1256 vs 1911.
  - The extra dispersion comes from something SpotLab does not model (run-to-run jitter, the Python per-thread harness, GC). It is unquantified.
- **Better metric:** the right capacity comparison for MLPerf Server is the highest QPS that meets p99 TTFT ≤ 2 s.
  - SpotLab: about 44.0 req/s (rate 43.8 gives p99 1.76 s; 44.0 gives 1.96 s).
  - Published: 39.5.
  - SpotLab over-predicts Server capacity by about **+11%**.

### 1.6 L40S Server (published TTFT mean 123.7 ms, TPOT 48.3 ms)

| Variant | TTFT mean | p50 | p90 | p99 | TPOT mean |
|---|---:|---:|---:|---:|---:|
| Published | 123.7 | 104.2 | 208.2 | 407.2 | 48.3 |
| Stored SpotLab (fixed 778) | 83.0 | 68.9 | 127.2 | 216.2 | 27.9 |
| + rate 9.37 (scheduled), n 13,368 | 82.5 | 68.5 | 126.2 | 215.8 | 27.6 |
| + CNN ISL (block 16, FP8 KV × 2: no change) | 99.1 | 84.1 | 175.5 | 291.0 | 31.2 |
| + k = 1.12 | 128.2 | 107.8 | 233.5 | 383.2 | 42.0 |

- **Load:** utilization is lower here: 1185 of 1847 tok/s, i.e. 64% of SpotLab's saturated capacity. The ISL fix alone recovers half the TTFT gap.
- **The TPOT gap is large:** −35%, against −15% on H100.
- **Offline with the real L40S flags** (`--max-num-batched-tokens 16384 --max-num-seqs 512 --long-prefill-token-threshold 256`, FP8 KV, CNN ISL): 1711 tok/s vs 1642 published, i.e. +4.2%. The stored number was +16%.
- **Interpretation:**
  - L40S capacity is about 4% over-predicted, as on H100.
  - The large Server TPOT gap matches neither that nor a uniform k (k = 1.12 matches the TTFT distribution well but gives TPOT 42 vs 48).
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

### 2.1 Not SpotLab batch composition

- **Agreement with AISim replay:** SpotLab and AISim's own replay, which runs its own vLLM scheduler emulation, agree within 1%:
  - TPOT 23.05 vs 23.26 ms (c32) and 38.60 vs 38.80 ms (c64);
  - throughput within 0.1% (`results.json`).
- **Step-price reconstruction:** with AISim's step prices (`steps.py`), the closed-loop identity explains SpotLab's numbers exactly:

  ```
  (OSL−1)·TPOT = (OSL−1)·D(B) + (c−1)·P_marg
  ```

  - D(B) is AISim's decode-only step at B running requests and mean context 8704.
  - P_marg is the extra cost of a step that also carries one 8k prefill chunk.
  - Each request's 1023 decode steps contain the prefills of the other c − 1 clients once each.
- **The prices:**
  - D(32) = 17.07 ms, D(64) = 26.58 ms;
  - isolated 8k prefill: 213.8 ms.
  - Note that AISim's Operations dispatch prices a mixed step as one forward pass. The decode rows ride inside the prefill GEMMs; it is not additive.
- **Solving SpotLab's TPOT for P_marg:**
  - c32: 197 ms;
  - c64: 195 ms;
  - expected 213.8 − D ≈ 197, so it matches.
- **Conclusion:** the composition (one 8k chunk of 8161 tokens alongside the decodes, then a 31-token tail) is what AISim's replay also forms. The cost comes entirely from the per-step prices.

### 2.2 Not harness inputs

- **Workload shape:** fixed 8192/1024, `random` (hub totals are exact multiples), closed loop.
- **n:** n = 5C (first pass; p50 unchanged).
- **max_num_seqs:** 1024, not binding.
- **KV:** not binding at c32/c64 (32 or 64 × 9.2k tokens ≪ 1.9 M).
- **Budget:** the only unknown input is the hub's `max_num_batched_tokens`.
  - At c32, 16384 gives TPOT 22.13 (−4%) and 32768 gives 21.07 (−9%), because AISim's MoE cost per token is sublinear at 16k tokens.
  - Neither closes the TPOT gap without overshooting TTFT (1440 ms at 32768 vs 1062).
- **Routing distribution:** AISim prices the gpt-oss MoE with `workload_distribution = "power_law_1.2"` (spec JSON). Switching the spec to `balanced` makes things worse: TPOT 34.2 ms at c32, because D(32) becomes 29.9 ms. `power_law_1.01` is within 1–5% of the default. Routing is not the lever.

### 2.3 The residual is in AISim's TP1 step prices

- **Published inputs to the identity:**
  - c32: 1023 · 20.15 ms = 20.61 s;
  - c64: 1023 · 32.85 ms = 33.60 s;
  - saturated c256 (B = throughput × TPOT = 177 rows per step, 2.226 req/s, 12.89 steps/s).
- **Two readings** of the identity are consistent with these points:

| Reading | Implied real | vs AISim |
|---|---|---|
| (a) Decode priced right, prefill too expensive | P_marg = 101.6 ms (c32) and 101.7 ms (c64) | −48% |
| (b) Prefill priced right (P_marg ≈ 197 ms), decode too expensive | D(32) = 14.2 ms; D(64) = 20.7 ms; D(177) = 43.6 ms; 1k/1k c512: D(512) = 52.0 ms | −17%; −22%; −1%; −9.5% |

- **Reading (a) is ruled out:**
  - It needs the saturated point's P_marg to be about 190 ms, not 102.
  - It would make a TP1 8k prefill (~120 ms) faster than published TP4/TP8 TTFTs allow: TP8 c1 8k is 82.9 ms, of which ~58 ms is GPU prefill (§3).
- **Reading (b) is consistent with everything**, but it localizes the error to TP1 decode at small batch.
  - The same identity at **TP4** (D(16) = 5.00, D(32) = 6.27, D(64) = 8.96 ms; P8k 83.4 ms) gives implied real decode steps of +6.5% (c16), −2% (c32) and −4% (c64).
  - TP4 is therefore fine, and the issue is specific to the TP1 tables.
- **Where the cost sits:**
  - In AISim's TP1 B = 32 decode step, the MoE is 12.36 of 17.07 ms (36 layers × 0.343 ms, measured "silicon", kernel `vllm_gptossmxfp4moe_triton_oaitritonmxfp4expertsmonolithic`).
  - The measured TP1 MoE curve jumps from 0.343 ms (32 tokens) to 0.514 ms (48 tokens) and 0.527 ms (64 tokens).
  - The same shape appears in the vLLM 0.19, 0.24, 0.25, 0.30 and 0.32 data (±10%), so it is not a version artifact of the pin.
- **Limitation statement (no AISim refit, by policy):**

  > For gpt-oss-120b at TP1 on H200, AISim (pin c231f32b, vLLM 0.32 op data) over-prices closed-loop decode TPOT by 14–17.5% at 32–64 concurrent 8k/1k requests. That puts end-to-end latency 12–16% high and throughput 9–14% low. The published aggregates are consistent with AISim's 8k prefill price and with decode steps that cost 17–22% less than AISim's at batch 32–64 (within ~1% at batch ~180). TP4 is within −4…+12%. SpotLab reproduces AISim's own replay within 1%, so this is an AISim calibration limit, not a SpotLab effect. Treat TP1 gpt-oss latency at low-to-mid concurrency as pessimistic by ~15%.

- **What is still open:**
  - which op (MoE GEMM tile choice at M = 32–64, or attention) is off;
  - the published aggregates can't separate them, and separating them needs per-step timings from a real run.

## 3. gpt-oss 8k prefill at low concurrency (TP4 c2: 90 vs 141 ms)

### 3.1 AISim's 8k prefill price is consistent once the frontend is counted

| Point (published) | 1k TTFT | 8k TTFT | AISim prefill 1k / 8k | Gap 1k / 8k |
|---|---:|---:|---:|---:|
| TP8 c1 (no other client) | 22.4 | 82.9 | 14.9 / 57.8 | 7.5 / 25.1 |
| TP4 c2 (SpotLab c2: 30.8 / 90.5) | 37.7 | 140.8 | 22.2 / 83.4 | 7.2 (vs SpotLab) / 50.3 |

- **TP8 slope:** going from 1k to 8k at TP8 c1 widens the gap by 17.6 ms over 7168 tokens, i.e. **2.46 µs/token**, with a fixed part of ~5.0 ms. Two independent sources match this slope:
  - AISim's own host-cost evidence (`third_party/aisim/benchmarks/evidence/host-cost-tokenization-20261118/README.md`): vLLM tokenization plus block hashing costs 1.53–1.89 µs/token on B300 hosts, and H200 hosts run 1.01–1.60× slower (median 1.26), so ~1.9–2.4 µs/token.
  - My measurement of the gpt-oss tokenizer on a vLLM-bench-style random prompt (random token IDs decoded to text): 25.8 ms for 8192 tokens (3.06 µs/token) and 2.6 ms for 1k, on this box's slower Skylake VM.
- **Frontend estimate:** vLLM's frontend therefore costs 5 ms + 2.46 µs × ISL: 7.5 ms at 1k and 25.2 ms at 8k.
  - At TP8 c1, AISim prefill plus this frontend reproduces both points. The fit has two points and two parameters, but the slope is independently confirmed.
  - At TP4 c2 1k: 30.8 + 7.5 = 38.3 vs 37.7 ms (independent check).
- **No MoE-specific prefill bias:** this matches the first pass's Llama-70B observation (1k −3%, 20k +11%).
- **Coverage:** `ctxops.py` shows the TP4 8k prefill as MoE 49.8 ms ("silicon", measured) + 2 × 8.6 ms MoE dispatch ("silicon") + attention 6.7 ms ("mixed": partly measured, partly interpolated) + small GEMMs. MoE is 60% of the step, and it is measured at exactly 8192 tokens, so no extrapolation is involved. AISim's per-op coverage fractions are not populated (`[0.0, 0.0]`).

### 3.2 The TP4 c2 residual is closed-loop phase locking caused by the frontend delay

- **Naive sum:** SpotLab c2 + frontend = 90.5 + 25.2 = 115.7 ms, which leaves 25 ms.
- **Published hint:** TP8 c1 → c2 adds 26.5 ms, roughly half a prefill (57.8 / 2).
- **Mechanism:**
  - In SpotLab's deterministic closed loop with zero client gap, the two clients settle into a stagger of one prefill step and never collide again (per-request trace: TTFT 90.3 / 90.7 ms every cycle).
  - With a real frontend delay (> one 3 ms decode step), a finishing request's successor reaches the engine only after the other client's last decode step.
  - The two clients therefore finish one decode step apart and re-arrive together, and one waits for the other's prefill each cycle: mean ≈ frontend + 1.5 P.
- **Reproduction in SpotLab:** setting the session gap to 25.2 ms (`closed_var.py gap=0.0252`) and adding it back to TTFT gives:
  - TP4 c2 8k: 123.9 + 25.2 = **149 ms** vs 140.8 published (+6%);
  - TP4 c2 1k: 30.8 + 7.5 = 38.3 vs 37.7.
- **Conclusion:** frontend tokenization (~20 ms) plus fixed frontend cost (~5 ms), together with the phase effect it causes (~33 ms), explain the 51 ms gap. AISim's 8k prefill pricing is not the cause.

### 3.3 The same mechanism at higher concurrency (for the async-scheduling work)

TTFT p50 in ms. The "+ frontend" column is the closed loop with the frontend delay as client gap, plus that delay added back.

| Point | Published | SpotLab (stored) | + frontend |
|---|---:|---:|---:|
| TP4 8k c16 | 547 | 261 | 617 |
| TP4 8k c32 | 560 | 261 | 608 |
| TP4 8k c64 | 567 | 260 | 433 |
| TP1 8k c32 | 1062 | 681 | 907 |
| TP1 8k c64 | 1060 | 681 | 682 |
| TP4 1k c16 | 207 | 104 | 125 |
| TP4 1k c64 | 290 | 161 | 161 |
| TP4 1k c256 | 308 | 163 | 163 |

- **What it shows:** the frontend's phase effect is large where prompts are long and concurrency is low to medium. It is idealized here: SpotLab is deterministic, and real jitter partly unlocks clients.
- **Caveat:** it is not additive with the first pass's async-scheduling estimate; both act through the closed loop's phase.
- **Separate observation:** `max_num_batched_tokens = 16384` alone (budget pairs of 8k prompts) also reproduces the TP1 c32 plateau (1011 vs 1062 ms) and slightly lowers TPOT. The hub's budget is unknown.
- **Recommendation:** before attributing the plateau to async scheduling, the async model should be evaluated together with a frontend delay of `5 ms + 2.46 µs × ISL` (gpt-oss, vLLM, H200 host). That expression is the TP8-fitted value above.

## 4. Recommended changes (not made here)

1. **MLPerf points (`tools/validation/bench/points.json:12,23`):**
   - Use the CNN/DM ISL distribution (generate it with `cnn_isl.py`; store it under `data/`), rate = scheduled QPS, and n = 26,736 (H100) / 13,368 (L40S).
   - For the H100 Server point, use `max_num_batched_tokens 1024`, `max_num_seqs 512` and `long_prefill_token_threshold 256`. Today `bench.py:212` hard-codes the threshold to 0, so it needs a per-scenario override.
   - For the offline points, use the submission's own flags and FP8 KV.
   - Add "max QPS at p99 TTFT ≤ 2 s" as the Server metric next to mean TTFT, and label mean TTFT at the knee as capacity-sensitive.
2. **Closed-loop hub points:**
   - Model frontend time as a per-request client-side delay (`gap_s` = frontend time, added back to TTFT) of `5 ms + 2.46 µs × ISL`, as a labeled sensitivity.
   - A frontend model in SpotLab proper (tokenization queue before admission) is a design change. It needs review first, and must be coordinated with the async-scheduling work.
3. **Limitation text** for gpt-oss TP1: §2.3.

## 5. Still open

- **H100 Server's remaining ~7% step-time gap:** vLLM 0.10 vs 0.32-class prices, sync scheduling, VM. Its wider TTFT tail (p99 1.9 s vs 1.26 s at the same mean) is also open.
- **L40S Server TPOT (−35% after corrections):** FP8 KV attention is suspected but unverified.
- **Which AISim TP1 op over-prices decode at batch 32–64:** this needs per-step timings from real hardware.
- **Real-system jitter:** how much of §3.3's phase locking survives it, and how it combines with async scheduling.
