# KV-cache sizing vs vLLM: the TTFT/TPOT split at KV-saturated points

Branch `ttft-kv`. This follows up `docs/design/ttft-diagnosis.md` (R1): "SpotLab gives each replica about 15% more KV than vLLM does".

**Verdict: confirmed, and larger than claimed.**
- At the published gpt-oss-120b H200 TP1 points, SpotLab used **29,920** blocks (64 tokens each) from AISim's `estimate_num_gpu_blocks`. vLLM's own startup logs for this model and GPU imply **24,548** blocks, a ratio of **0.820**.
- With vLLM's formula and the logged inputs, the two saturated points land within −1…+8% on TTFT p50 and −1…0% on TPOT p50. Throughput comes out −3.8%.
- No blanket factor is used. The capacity is computed from the formula and logged inputs.

## 1. vLLM's KV sizing (source, with line numbers)

**Tag read: `v0.32.0`.** Links are of the form `github.com/vllm-project/vllm/blob/v0.32.0/<path>#Lnn`. Scratch copies are in `scratchpad/vllm/`.

### Sizing formula

`Worker.determine_available_memory` (`vllm/v1/worker/gpu_worker.py` L523–744):

```
requested   = ceil(total × gpu_memory_utilization)              # v1/worker/utils.py L724-726; total = mem_get_info total (utils/mem_utils.py L143)
non_kv      = (free_before_load − free_after_profile)           # weights + persistent buffers + non-torch growth (NCCL buffers, workspaces)
            + (torch_peak − torch_allocated) after profile_run  # transient activation peak (mem_utils.py L284-286, L312-321)
available   = requested − non_kv − cudagraph_estimate           # gpu_worker.py L700-704, L740-744
```

- **Baseline is free.** The baseline snapshot is taken after CUDA context and NCCL init (L523–536). Context and communicators therefore come out of the `1 − util` slack, not out of KV.
- **The profile run** has two parts (`gpu/model_runner.py` L991–1036, V2 runner, the default in 0.32):
  - one dummy forward at `max_num_batched_tokens` with attention skipped;
  - a dummy sampler run over `min(tokens, max_num_seqs)` rows of full-vocabulary logits.
- **The V1 runner's sampler warm-up** (`gpu_model_runner.py` `_dummy_sampler_run`, L5927–5995) adds top-k = vocab−1, top-p = 0.9 and penalties. That means a full-vocab sort, so this term scales as `max_num_seqs × vocab`. The V2 runner skips top-k/top-p (comment at L979–981).
- **CUDA graphs** are estimated *before* the KV pool is allocated and subtracted. This is on by default (`VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS="1"`, `envs.py` L2221–2223; V2 estimate in `gpu/cudagraph_utils.py` L873–957).
- **`kv_cache_memory_bytes`** bypasses all of the above (L649–674).

### Defaults that changed at v0.21.0

I checked these at tags v0.11 through v0.32 with `curl` on the raw files.

| Setting | v0.11–v0.19 | v0.21 onward (incl. v0.32.0) |
|---|---|---|
| `gpu_memory_utilization` (`config/cache.py` L102) | 0.90 | 0.92 |
| `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` | "0" (graphs captured after KV, inside the slack) | "1" |

- A v0.23 log states the equivalence directly: "0.9200 is equivalent to 0.9124 without CUDA graph memory profiling".
- v0.21.0 was released 2026-05-15. The published NVIDIA hub gpt-oss runs are dated 2026-03-27, so they used the **pre-0.21** rules.

### Bytes to blocks (`v1/core/kv_cache_utils.py`)

- **Page size.** `page = block_size × kv_heads × (head + head_v) × dtype` (`kv_cache_interface.py` L541–561).
- **Hybrid models.** These include gpt-oss, whose even-indexed layers are sliding-window (128) and odd-indexed layers are full attention (`gpt_oss.py` L176).
  - The hybrid manager splits layers into equal-size groups (L1362–1503). For gpt-oss that is 18 full + 18 sliding-window layers.
  - All groups alias **one** pool: `num_blocks = available // Σ_group(page × layers)` (L1533–1552, L1627). So every block id costs 18 layers' worth of bytes, and a sliding-window block draws from the same pool as a full-attention block.
  - Effective capacity is therefore about `available / (18-layer bytes per token)` minus each running sequence's window blocks (`SlidingWindowManager` frees blocks outside the window).
- **SpotLab already does this.** `src/kv_cache/manager.rs` counts content blocks at full-attention bytes and holds the windows per sequence as auxiliary blocks. AISim's token inverse (`aisim_core/sdk/memory/kv_cache.py` L1607–1660) is consistent with that. **Hybrid handling was not the bug.**
- **The log line changed meaning.** "GPU KV cache size: N tokens" is `max_concurrency × max_model_len` (L1195–1227, L2300–2334), not `num_blocks × block_size`. For gpt-oss it is about 0.89 × (pool / 36 KiB) in v0.32, while v0.10–0.18 used a 72 KiB/token basis. **Compare pools in GiB, not tokens.**

## 2. Logged vLLM values

"Available KV cache memory" is per rank.

| # | Model | GPU | TP | vLLM | util | max_num_seqs | Weights GiB (logged) | KV GiB (logged) | Other | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Llama-3.1-8B-Instruct | H100 80GB HBM3 | 1 | 0.14.1 | 0.90 | 1024 | 14.99 | **51.39** | 420,959 tokens | vllm#42510, #42593 |
| 2 | Llama-3.1-8B-Instruct | H100 PCIe | 1 | 0.10.1.1 | 0.90 | 1024 | 14.9889 | **51.37** | graph 0.67 | vllm#24230 |
| 3 | gpt-oss-120b | 141 GB part (H200 inferred) | 1 | 0.15.0 | 0.90 (default) | default | 64.38 | **53.94** | graph 1.97; 785,600 tok | vllm#33756 |
| 4 | gpt-oss-120b | H200 NVL | 2 | 0.11.0 | 0.92 | 128 | 34.3774 | **93.39** | graph 2.32 | vllm#29095 |
| 5 | gpt-oss-120b | H100 80GB HBM3 | 2 | 0.10.1.1 | 0.90 | default | 34.3774 | 28.03 | graph 1.15 | EuroEval/EuroEval#1120 |
| 6 | gpt-oss-120b | H100 80GB HBM3 | 2 | 0.23.1rc1 | 0.92 | default | 31.36 | **37.06** | graph estimate 0.60 (subtracted); CPU-offload connector | vllm#46933 |
| 7 | Llama-3.3-70B (3.1-70B geometry) | A100 80GB PCIe | 4 | 0.9.1 | 0.90 | 256 (A100 default) | 32.8894 | **37.57** | graph 1.66 | vllm#19668 |
| 8 | Llama-3.1-70B-Instruct | H200 | 8 | 0.6.4 (V0) | 0.95 | — | 16.46 | 110.52 | `total_gpu_memory=139.72GiB`; V0 semantics, not used | vllm#10702 |
| 9 | gpt-oss-120b | H100 | 1 | 0.14–0.15 | 0.97 | 1 | 64.38 | 11.02 | weights only | vllm#33155 |

Two side findings:
- **gpt-oss loads more weight than its checkpoint holds.** The checkpoint is 65.25e9 B (60.77 GiB), and the IL TOML plus MXFP4 scales gives the same figure. vLLM loads 64.38–65.97 GiB at TP1, about 6% more; the amount depends on the version.
- **Not found:** gpt-oss-120b on H200 TP1/TP4 with the GPU stated, and Llama-70B on H100 TP4/TP8 with the V1 engine.

## 3. Where SpotLab computes KV capacity

All of these used AISim's `aisim.capacity.estimate_num_gpu_blocks`:
- util 0.9 on a nominal 80 / 141 GiB device;
- AISim's own weight model;
- a fixed 3.5 GiB "others" term;
- no CUDA-graph or sampler reserve.

| Location | Role | Before | Now |
|---|---|---|---|
| `tools/validation/bench/aisim_helper.py:44` | bench KV estimate | AISim | kept, recorded as `aisim_kv_blocks` |
| `tools/validation/bench/bench.py:107` `prepare_tuple`, `:124` `vllm_kv`, `:331` writes `kv_blocks` | bench points | AISim blocks | vLLM formula (`vllm_pre_0.21`) on H100/H200; AISim for L40S/RTX (no calibrating log) and DSV4 (pinned) |
| `tools/coverage/coverage.py:400` (`memory.kv_tokens_per_replica` in `data/coverage/coverage.json`), `tools/coverage/long_context.py:400` | coverage records | AISim | unchanged (records still carry it) |
| `tools/planner/feasibility.py:401-414` (coverage branch; **sweeps use this**) | non-PP roles, aggregated and P/D | `cov.kv_tokens_per_replica` | `_vllm_kv_tokens` (`:220`), with `[timing].kv_sizing` defaulting to `"vllm_0.32"`; AISim figure kept as `kv_tokens_aisim` |
| `tools/planner/feasibility.py:388-398` (DP-attention), `:416-428` (no-coverage IL fallback) | rare paths | `hbm × (1 − workspace_frac)` − weights | unchanged |
| `tools/planner/pp.py:294`, called from `feasibility.py:606` | PP stage layout | nominal `hbm × 0.9 − pp_workspace_gb` | unchanged (own explicit workspace knob) |
| `feasibility.py:455` | `kv_blocks = kv_tokens // block` written to run.toml | — | — |
| `tools/validation/ff_compare.py:216`, `agentx_prepare.py` | AISim-consistency runs | use AISim's blocks on purpose (same capacity on both sides) | unchanged |
| Engine (`spotlab/src/driver/config.rs:767`) | — | requires an explicit `kv_blocks` | no capacity derivation of its own (`src/config/scheduler.rs:105` IL default is unused by spotlab-run) |

**Sweeps used the same estimate.** Planner `fit_source = "coverage"` reads the AISim figure.

## 4. The fix

`tools/kv_sizing.py` implements the formula above per rank. The terms:

- **`total`** is torch's device total, not the nominal size:
  - H200: 139.72 GiB, logged.
  - H100: 79.19 GiB, the commonly reported figure (nvidia-smi 81,559 MiB less the driver reserve); not tied to a log line.
  - Other GPUs: nominal × 139.72/141.
- **`util`, the graph term and the sampler constant** depend on the regime:

  | Regime | util | CUDA-graph term | Sampler constant `c` |
  |---|---|---|---|
  | `vllm_pre_0.21` | 0.90 | 0 | 36.5 B per (seq × vocab) logit |
  | `vllm_0.32` (planner default) | 0.92 | 0.60 GiB | 17.76 B |

- **Weights** are the logged "Model loading took" value when known (`LOADED_WEIGHT_GIB`: gpt-oss TP1/TP2 per regime). Otherwise they are the IL TOML's resident bytes plus block-scale bytes. `ILModel.scale_bytes` / `load_bytes_per_rank` are new; the scale bytes were not counted before.
- **Profile reserve** = `base + c × max_num_seqs × vocab`. This is the sampler warm-up term that dominates for large-vocab models. gpt-oss's 201k vocab at 1024 sequences costs about 7 GiB pre-0.21.
- **Tokens** = `(pool − window bytes) / full-attention bytes per token`, the same unit as the IL KV manager's blocks.

How the constants were set:
- `base = 0.425 GiB` and `c = 36.5` were fitted on logs #1 and #3.
- `c = 17.76` for 0.32 was fitted on #6. That is the only log at ≥ 0.21 with a full breakdown.
- Independent checks: #2 +0.1%, #4 −0.6%, #7 −1.9%. #5 is +5.1% (TP2 NCCL / custom-all-reduce buffers are not modeled).
- `tools/tests/test_kv_sizing.py` pins #1–#4, #6 and #7 to 3%. It also checks the IL weight bytes against logged loads and the planner path (`_vllm_kv_tokens`). The fit points agree by construction, and the test says so.

Other changes:
- `registry.toml` gains `vocab_size` for gpt-oss (Llama and Qwen already carry `pp.vocab_size`). A model with neither, or with MLA / state / compressed KV, keeps the coverage figure.
- `docs/schemas.md` documents `[timing].kv_sizing`.
- `test_planner.py::test_mixed_ops_and_coverage_memory` now sets `kv_sizing = "aisim"`, since it tests the coverage figure.
- **No golden or fixture changed:** spotlab-run takes `kv_blocks` as input, and no planner fixture pins a derived KV figure.

## 5. Before and after: bench points

Setup:
- SpotLab side only, through `bench.py`'s `prepare` and its configs.
- Binary: `bin/spotlab-run` of the main checkout (Dec 7). There are no Rust changes; it reproduces the stored results, and before and after use the same binary.
- Data root: a scratch copy (`scratchpad/kv/root`).
- Point definitions are unchanged (n = 10C; ttft-diagnosis §2 shows p50 doesn't move with n = 5C).
- Raw results: `scratchpad/kv/res_{aisim,vllm_pre_0.21}.jsonl`.
- "Before" = AISim's blocks; "after" = `vllm_pre_0.21`.

### KV-saturated points (gpt-oss-120b H200 TP1 8k/1k; KV 29,920 → 24,548 blocks, ×0.820)

| Point | Metric | Published | Before | After |
|---|---|---:|---:|---:|
| c256 | TTFT p50 ms | 19,667 | 12,677 (−35.5%) | **21,270 (+8.2%)** |
| | TPOT p50 ms | 77.6 | 90.8 (+17.0%) | **77.6 (+0.0%)** |
| | out tok/s/GPU | 2,279.5 | 2,294 (+0.6%) | 2,192 (−3.8%) |
| c512 | TTFT p50 ms | 156,436 | 118,599 (−24.2%) | **161,802 (+3.4%)** |
| | TPOT p50 ms | 78.6 | 90.8 (+15.5%) | **77.9 (−0.9%)** |
| | out tok/s/GPU | 2,294.6 | 2,297 (+0.1%) | 2,207 (−3.8%) |

### Points that did not change

Each of these changed by less than 0.1% or not at all, because they are not KV-bound:
- gpt-oss TP1 8k c32 and c64, and TP1 1k c512;
- gpt-oss TP4 1k c2, c64 and c256, and TP4 8k c64 (KV ×0.962);
- Llama-8B H100 NIM c200 and fp8 c100 (×0.973 / 0.976);
- Llama-70B NIM TP4 c100 and InferenceX H100/H200 (×0.978 / 0.985).

Their residual errors (unsaturated TTFT −35…−54%) are R2 and R3 of the diagnosis: async scheduling and gpt-oss prefill timing. KV capacity does not cause them.

### Offline (all requests at t = 0, so KV-bound)

| Point | Published | Before | After |
|---|---:|---:|---:|
| Llama-8B MLPerf H100 | 5,777 | 5,932 (+2.7%) | 5,898 (+2.1%) |
| Llama-70B TRT-LLM H100 TP4 | 7,427 | 4,931 (−33.6%) | 4,832 (−34.9%) |
| Llama-70B TRT-LLM H100 TP8 | 11,082 | 8,956 (−19.2%) | 8,934 (−19.4%) |
| Llama-70B TRT-LLM H200 TP4 | 8,698 | 6,366 (−26.8%) | 6,332 (−27.2%) |
| gpt-oss TRT-LLM H200 TP1 | 6,798 | 9,068 (+33.4%) | 8,353 (+22.9%) |

The TRT-LLM points run a different engine, with its own memory rules, so the vLLM formula applies to them only as an approximation.

## 6. KV change for sweep configs (planner, `vllm_0.32` vs the coverage/AISim figure)

Tokens per replica, aggregated or either P/D role. Each role is sized with the same formula at its own shape; P/D roles differ only by shape.

| Model | GPU | TP2 | TP4 | TP8 |
|---|---|---:|---:|---:|
| Llama-3.1-70B BF16 | H100 | 10.8k → 25.9k (×2.40, weights-dominated) | 454k → 482k (**+6.2%**) | 1.339M → 1.395M (**+4.2%**) |
| Llama-3.1-70B BF16 | H200 | 371k → 391k (+5.5%) | 1.174M → 1.212M (**+3.3%**) | 2.778M → 2.855M (**+2.8%**) |
| Llama-3.1-70B FP8-dyn | H100 | +6.9% | +4.3% | +3.7% |
| Llama-3.1-70B FP8-dyn | H200 | +3.5% | +2.8% | +2.6% |
| Llama-3.1-8B | H100 / H200 TP1 | +3.5% / +2.4% | | |
| gpt-oss-120b | H100 / H200 TP1 | −28.7% / −3.5% | TP4 −0.3% / +0.6% | TP8 +0.7% / +1.0% |

- **Dense Llama.** Under 0.32 defaults the capacity goes *up* by 3–6%. The 0.92 utilization outweighs the graph and sampler reserves, and AISim's flat 3.5 GiB "others" term was larger than vLLM's measured reserve for a 128k-vocab model.
- **Same models under the pre-0.21 rules:** −1.5…−3%.
- **gpt-oss TP1** shrinks a lot. The loaded weights are 64.38 GiB vs AISim's 56.3 GiB.
- **Re-planned sweeps will shift slightly.** Old plans can be reproduced with `[timing].kv_sizing = "aisim"`. No sweep was launched.

## 7. Remaining uncertainty

- **The 0.32 regime rests on one log** (#6: v0.23, V1 runner, TP2, CPU-offload connector).
  - In 0.32, dense models run the V2 runner, whose sampler profile skips top-k/top-p. For Llama the real reserve may therefore be smaller: up to +2.2 GiB more KV per rank (about +6% at 70B TP4 H100).
  - The CUDA-graph estimate (0.60 GiB) is one model's value. Post-capture sizes logged in older versions range from 0.6 to 2.3 GiB.
- **H100 device total (79.19 GiB) is not tied to a log line.** ±0.5 GiB moves Llama-8B KV by about 1%.
- **TP > 1 communication buffers** (custom all-reduce, NCCL) are not a separate term: log #5 is +5%.
- **gpt-oss loaded weights vary by version** (64.38–65.97 GiB at TP1). At TP4 the weights fall back to AISim's per-rank bytes, which are about 6% light.
- **The published runs' versions and flags are inferred** (date → pre-0.21; defaults assumed). Log #3's GPU is inferred: weights + KV + reserves fit a 139.72 GiB device at util 0.9.
- **What would settle it:**
  - one vLLM 0.32 startup log of gpt-oss-120b on H200 TP1 and of Llama-3.1-70B on H100 TP4/TP8, with default flags;
  - the hub runs' vLLM version.
- **After the fix, c256 TTFT is 8% high and throughput 3.8% low.** That fits the remaining sliding-window in-flight reservation that vLLM makes and the IL doesn't: up to about 521 blocks of 16 per sequence while an 8k prefill chunk is in flight. It also fits a slightly too small pool, if the hub ran v0.17, where the TP1 weight was 65.6 GiB.
