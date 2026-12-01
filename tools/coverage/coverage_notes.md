## Key findings

1. **Use AISim's own pinned dataset, not the AIC repo tables.** AISim 0.15.0 ships a pin to
   `ai-dynamo/aisim-data@c231f32b` (vLLM 0.32.0, SGLang 0.5.23, TRT-LLM 1.4.0rc2 as "current").
   The aiconfigurator `6cd6f968` repo tables (the arch.md §12.5 parquet counts) are older and
   miss several FP8-block and MXFP4 MoE tables. Comparing the same candidates:
   - 33 tuples are usable only with the pin, and 2 only with the AIC tables.
   - 130 AIC-table tuples need the HYBRID fallback, against 59 with the pin (whose sweep also covers more labels).

   See the secondary-source section above.
2. **"Compiles" is not "usable".** AISim compiles lazily. A missing table appears only when a
   query hits it (`PerfDataNotAvailableError`). 52 tuples compile but fail a probe even in HYBRID mode
   (e.g. DeepSeek-V3/V4 on SGLang, GLM-5.2 on TRT-LLM). P3 must therefore probe queries, not just compile.
3. **The measured grid stops well short of agentic contexts.** On every GPU and backend:
   - Prefill attention is measured only up to ISL 16,384 at batch 1 (≤131k tokens per step).
   - Decode attention KV is measured up to 65,535 at batch ≤8, 32,767 at batch 16, 8,191 at batch 64
     and 1,023 at batch 256.
   - GEMMs are measured up to m = 32,768 tokens.

   Beyond these limits AISim keeps the source label (`silicon`/`mixed`) but extrapolates.
   Context attention grows ~64x from 16k to 128k (quadratic, as expected), and decode attention grows
   ~linearly. So **no tuple has measured timing at AgentX's 254k median main-turn input**.
   Long-context results depend on extrapolation; this must be stated, and the spot checks below are
   the only external anchor.
4. **Checkpoint precision matters.** `nvidia/Llama-3.1-70B-Instruct-FP8` (ModelOpt static per-tensor
   FP8) has its GEMMs priced as `estimated`: 50–80% of latency is analytical. Pricing the same model
   with dynamic FP8 (`gemm_quant_mode: fp8` on the BF16 checkpoint, label `*-fp8dyn`) gives 77–95%
   silicon prefill and 97–99% silicon decode.
5. **TRT-LLM on PCIe GPUs for MXFP4/FP8 MoE** (gpt-oss, Qwen3-30B-A3B-FP8, Kimi) only works in
   HYBRID mode with 14–30% silicon. Use vLLM/SGLang there.
6. **Compile and load costs are negligible.**
   - The first compile per (GPU, backend) is ≤1.4 s, and later compiles take ~20 ms.
   - The first query, which loads the parquet tables, takes 0.5–4 s per (GPU, backend).
   - A Python-side `mixed_step_latency` call costs 15–30 µs.
   - One coverage worker peaks below 1 GB RSS.
7. **Mixed prefill+decode steps are priced for every usable tuple** (`mixed_step_latency` works).
   `dispatch_kind` stays `null` until the Rust step reads it.

## Recommendations

AWS mapping (from `data/raw/awsdocs/ac.txt`):

| GPU | Instances (GPUs) |
|---|---|
| H100 SXM 80 GB | p5.4xlarge (1), p5.48xlarge (8) |
| H200 SXM 141 GB | p5e.48xlarge (8), p5en.48xlarge (8) |
| L40S 48 GB (44 GiB usable) | g6e.xlarge … g6e.16xlarge (1), g6e.12xlarge / g6e.24xlarge (4), g6e.48xlarge (8); **no 2-GPU shape** |
| RTX PRO 6000 Server 96 GB | g7e.2xlarge / 4xlarge / 8xlarge (1), g7e.12xlarge (2), g7e.24xlarge (4), g7e.48xlarge (8) |

The table below uses the vLLM backend at the pinned "current" data unless noted. The silicon %
figures are for prefill/decode at in-grid points. "KV tok" is the per-replica KV capacity from AISim's
memory model, at 0.9 memory utilization.

| Use | Tuple (model, GPU, TP/EP, backend) | Silicon % P/D | KV tok / replica | AWS | Notes |
|---|---|---|---|---|---|
| **(a) Dense baseline** | Llama-3.1-70B BF16, H100, TP4 | 85/96 | 454k | p5.48xlarge (2 replicas) | Primary. arch.md's 320 KiB/token reference is confirmed (327,680 B at TP1). TP2 fits but leaves only ~11k KV tokens. |
| | Llama-3.1-70B BF16, H200, TP2 | 87/97 | 371k | p5e/p5en.48xlarge (4 replicas) | H200 variant; TRT-LLM would give 94–97/98 |
| | Llama-3.1-70B dyn-FP8, H100, TP2 | 80/97 | 220k | p5.48xlarge (4 replicas) | Precision sensitivity |
| | Llama-3.1-8B BF16, H100, TP1 | 75/98 | 433k | p5.4xlarge / p5.48xlarge | Small-model / single-GPU-instance story |
| **(b) MoE** | gpt-oss-120b MXFP4, H100, TP1 EP1 | 86/98 | 316k | p5.4xlarge, p5.48xlarge (8 replicas) | Best-covered MoE: fits one 80 GB GPU. Half its layers use 128-token sliding windows, so IL needs window-aware KV (otherwise an approximation). Context 131k. |
| | Qwen3-235B-A22B-FP8, H100 TP4 EP4 / H200 TP2 EP2 | 80/65 / 77/67 | 538k / 265k | p5.48xlarge / p5e | EP-searched MoE (§8.7). Context 40,960 native. Decode ~30% `mixed` (MoE + attention). |
| | Qwen3-30B-A3B BF16, H100 TP1 | 67/53 | 118k | p5.4xlarge | Weakest coverage, ~45% `mixed`. Context 40,960. |
| **(c) Long-context agentic** | Qwen3.5-27B, H200, TP1 | 91/73 | 1.18M (≈4.6 x 254k) | p5e/p5en.48xlarge (8 replicas) | 262k native. Hybrid attention: 16 full-attention layers at 64 KiB/token, plus Gated-DeltaNet state. Prefill beyond 16k (GDN beyond 32k) is extrapolated. H100 TP1 holds 284k (~1 request); RTX PRO 6000 TP1 holds 514k. |
| | Qwen3-VL-32B (text path), H200, TP2 | 80/96 | 752k | p5e | Full-attention 262k fallback if IL cannot represent hybrid state. 128 KiB/token per rank at TP2. |
| | Qwen3.5-35B-A3B, H200, TP1, **TRT-LLM** | 85/73 | 3.4M | p5e | MoE long-context. vLLM/SGLang decode is only 27% silicon (~70% `mixed` GDN/MoE overlap). |
| **(d) PP / large model** | Llama-3.1-405B dyn-FP8, H100, TP8 | 85/96 | 318k | p5.48xlarge | Single instance, CORE-compatible |
| | Llama-3.1-405B BF16, H200, TP8 | 90/96 | 454k | p5e/p5en.48xlarge | Single instance. BF16 is **no-fit** on 8xH100, matching §8.8. |
| | Llama-3.1-405B BF16, 2 x 8xH100, SGLang PP2 TP8 prefill | 89 (prefill) | 318k | 2 x p5.48xlarge | Compiles and is priced (`context_p2p` op included). Only needed if Option A/B is taken. |
| **(e) PCIe / cheap instances** | Llama-3.1-8B BF16, L40S, TP1 | 74/99 | 175k | g6e.xlarge … 16xlarge | Decode b=1 at 2k context is 22.0 ms vs NIM's L40S BF16 ITL of 22.05 ms |
| | gpt-oss-120b, L40S, TP4 EP4 | 92/97 | 2.55M | g6e.12xlarge / 24xlarge | PCIe all-reduce is silicon (AIC comm tables) |
| | Llama-3.1-70B BF16, L40S, TP4 | 91/99 | 41k | g6e.12xlarge | KV-starved: 41k tokens. 128k prefill takes 77 s. |
| | gpt-oss-120b, RTX PRO 6000, TP1 | 84/98 | 725k | g7e.2xlarge | Single-GPU MoE on the cheap tier |
| | Llama-3.1-70B BF16, RTX PRO 6000, TP2 | 88/99 | 103k | g7e.12xlarge | Dyn-FP8 TP1 on g7e.2xlarge: 77/99, 44k tokens |
| | Qwen3.5-27B, RTX PRO 6000, TP1 | 89/75 | 514k | g7e.2xlarge | Long context on the cheap tier |

**Suggested final set:**
- Dense: Llama-3.1-70B BF16 (H100 TP4 / H200 TP2; L40S TP4 and RTX TP2 for the PCIe story), plus Llama-3.1-8B TP1 across all four GPUs.
- MoE: gpt-oss-120b (TP1 on H100/H200/RTX, TP4 EP4 on L40S), plus Qwen3-235B-A22B-FP8 if EP must be exercised.
- Long-context: Qwen3.5-27B, contingent on IL hybrid-state support. Otherwise use Qwen3-VL-32B, or Llama-3.1 with `truncate_sessions` as in §12.1.
- §8.8 decision input: **no PP needed for CORE**. 405B fits one instance as FP8 on H100 and as BF16 on H200.
- Backend: vLLM is primary. It has the widest usable coverage and is supported by AISim engine replay for both Mooncake and Weka/AgentX traces. TRT-LLM has the highest silicon share on SXM dense models and can serve as a sensitivity check.

## Validation points (summary; full list: `data/coverage/validation_points.json`)

The JSON has 40 points with URL, date, config and metric. Highlights per recommended tuple are below,
with AISim's own value at the closest probe point. These are not like-for-like: engines, precisions and
load differ, so treat them as order-of-magnitude checks.

| Tuple | Published point | AISim (this report) |
|---|---|---|
| Llama-3.1-8B H100 TP1 | NIM 1.8.0 BF16, conc 1, 1k/1k: ITL 6.52 ms, TTFT 27 ms ([NIM perf](https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/performance.html)) | vLLM BF16 decode b=1 at 2k: 6.5 ms; prefill 2k: 42 ms |
| | NIM FP8, conc 1, ISL 20k: TTFT 403 ms | BF16 prefill 16k: 423 ms |
| | TRT-LLM perf-overview FP8, 1k/1k: 15,270 output tok/s (2025-06-03); MLPerf v5.1 vLLM FP8 offline 5,777 tok/s | Not run (throughput needs a replay) |
| Llama-3.1-70B H100 TP4 | NIM 1.3.0 FP8 TP4, conc 1: ITL 14.24 ms; ISL 20k TTFT 1,018 ms | BF16 TP4 decode b=1: 15.3 ms; prefill 16k: 1,197 ms |
| | TRT-LLM FP8 TP4, 1k/1k: 7,427 output tok/s (system) | — |
| gpt-oss-120b H100/H200 TP1 | TRT-LLM H200 TP1, 1k/1k: 6,798 output tok/s/GPU; NVIDIA hub vLLM H200 TP1, conc 512: 8,112 output tok/s/GPU, p50 TPOT 61.8 ms (uncertain) | H200 decode b=128 at 2k: 28.3 ms/step |
| Llama-3.1-405B | MLPerf v5.0 8xH200 TP8 server: mean TTFT 1.83 s; TRT-LLM 8xH100 FP8 TP8, 1k/1k: 2,963 tok/s; Meta CP paper 8xH100 (96 GB, 500 W) TP8, 128k: TTFT 42.0 s (uncertain) | dyn-FP8 TP8 H100 128k prefill: 29.7 s |
| L40S / RTX PRO 6000 | NIM L40S Llama-8B, conc 1: ITL BF16 22.05 ms, FP8 13.97 ms; MLPerf v5.1 L40S vLLM 1,642 tok/s; AWS blog g7e.2xlarge Qwen3-32B BF16, conc 32: 592 tok/s; g6e.12xlarge TP4: 686 tok/s | L40S Llama-8B BF16 decode b=1: 22.0 ms |
| Qwen3.5-27B / long context | **No verified source** for Qwen3.5-27B/35B-A3B. The closest is NVIDIA's GH200 NVL32 Llama-70B 122,880-token TTFT of 2.2 s (32 GPUs, uncertain). | — |

Gaps: no clean vLLM/SGLang Hopper source exists for Qwen3-30B-A3B or Qwen3-32B, no 64k–128k TTFT on
standard H100/H200 for Llama-3.1, and no Qwen3.5 data. MLPerf v5.1/v6.0 summaries lack TP/PP.

## Reference runs (AISim native replay, failure-free)

Outputs are in `data/reference/aisim/<tuple>/<workload>/{config.yaml,stdout.log,out/{prediction.json,requests.jsonl}}`,
with the summary in `data/reference/aisim/summary.{md,json}`.
- Settings: aggregated vLLM, `backend_version: current` (pinned data), `max_batched_tokens` 8192, prefix caching on, AISim default routing.
- Mooncake: the 1-h conversation trace (12,031 requests, 512-token hash blocks, block size 16).
- AgentX: 8 complete plays, 659 requests, each needing ≤220k tokens (line indices in `workloads/agentx_subset8.manifest.json`), `format: weka`, block size 64.

| Run | Instances | TTFT p50/p90/p99 ms | ITL p50/p90/p99 ms | E2E p50/p99 ms | In / out tok/s | Prefix reuse | Wall s |
|---|---|---|---|---|---|---|---|
| Llama-3.1-70B H100 8 x TP4, Mooncake | 4 x p5.48xlarge | 829 / 5,003 / 14,463 | 22.2 / 49.4 / 272 | 9,607 / 49,921 | 40,640 / 1,157 | 0.061 | 24 |
| gpt-oss-120b H100 8 x TP1, Mooncake | 1 x p5.48xlarge | 274 / 1,238 / 5,068 | 5.1 / 8.4 / 38.4 | 2,193 / 11,942 | 40,851 / 1,163 | 0.052 | 59 |
| Qwen3.5-27B H200 8 x TP1, Mooncake | 1 x p5e.48xlarge | 825 / 4,314 / 12,277 | 21.2 / 44.1 / 223 | 9,009 / 44,881 | 40,673 / 1,158 | 0.085 | 42 |
| Qwen3.5-27B H200 8 x TP1, AgentX subset | 1 x p5e.48xlarge | 1,907 / 6,980 / 20,377 | 17.4 / 19.8 / 25.4 | 7,527 / 133,147 | 14,192 / 147 | 0.680 | 23 |

- All requests completed; there were no rejections or failures.
- RSS was ≤360 MB and wall time ≤1 min per run.
- A first Llama-70B run with 4 x TP4 (2 instances) was overloaded (TTFT p50 38 s). It is kept as `llama3.1-70b_h100_vllm_tp4x4_overloaded`.
- **Mooncake prefix reuse is only 5–9%** with AISim's default routing over 8 replicas. The trace's ideal global prefix reuse (infinite cache, 512-token blocks) is 37.4%. IL-vs-AISim consistency checks must therefore use the same routing policy, and prefix-aware routing is a separate sensitivity.

## Discrepancies with arch.md and open issues

- **§12.5 / §4.2 data source.** The cited "AIC silicon parquet counts" are the aiconfigurator repo tables. AISim's default is its own pinned `aisim-data` revision, with newer backend versions and more tables. Recommendation: P3 and the Rust pricer use the pinned dataset (`AISIM_OP_LATENCY_LOCAL`).
  - The Rust step must check that `Engine::from_spec_bytes(bytes, systems_root)` accepts that dataset layout. Specs compiled in pin mode carry no `systems_path`, which suits §4.2's "clear the absolute systems_path".
- **§12.1 "use long-context models where timing coverage exists".** No tuple has measured prefill beyond 16k, or measured decode beyond 64k at small batch. Long-context timing is extrapolated everywhere. Report it as such, or prefer `truncate_sessions` for the claims that need measured timing.
- **§8.7 / IL KV model.** Two of the best-covered models are not plain full-attention GQA:
  - Qwen3.5 has hybrid linear attention with per-request recurrent state.
  - gpt-oss has 128-token sliding-window layers.

  IL's per-token KV accounting will over-count both unless the model TOML can express window or state layers. Llama-3.1 and Qwen3-VL-32B are plain GQA.
- **§8.5 consistency claim.** The AISim replays above use `estimator=op_level; database_mode=SILICON`. Whether their group-iteration pricing uses Operations dispatch is unknown until the Rust step fills `dispatch_kind`, so the consistency scope stays open.
- **§10.1 feasibility.** AWS has no 2-GPU L40S instance and no 1/2/4-GPU H200 instance. On those GPUs, TP < GPUs-per-instance means several replicas per instance.
- **AISim support matrix.** AISim's shipped `fpe_support_matrix/*.csv` has no rows for the pinned current versions (vLLM 0.32.0, SGLang 0.5.23, TRT-LLM 1.4.0rc2). `aisim_support_matrix` is therefore null in the pin sweep and filled only in the AIC-mode parts.
- **AISim oddities, not patched:**
  - The DeepSeek-V3 MLA prefill at 128k is 29 s on 8xH200 SGLang, which looks high; it is unvalidated.
  - SGLang 405B BF16 on 8xH100 compiles and then fails a query, while vLLM/TRT-LLM report no-fit. The memory models differ by backend.
