# KV-cache sizing vs vLLM: the TTFT/TPOT split at KV-saturated points

Branch `ttft-kv`. This follows up `docs/design/ttft-diagnosis.md` (R1): "SpotLab gives each replica about 15% more KV than vLLM does".

**Verdict: plausible, and larger than claimed; a sensitivity, not a validated capacity.**
- At the published gpt-oss-120b H200 TP1 8k/1k points, SpotLab used **29,920** blocks (64 tokens each) from AISim's `estimate_num_gpu_blocks`. vLLM's startup formula with inputs logged for this model and GPU (vLLM 0.15, util 0.90) gives **24,550** blocks, a ratio of **0.821**.
- With that pool, the two saturated points land at +3…+8% on TTFT p50 and −1…0% on TPOT p50 (before: −24…−35% and +15…+17%). Throughput comes out −4.5…−5.2% (before: 0…+0.5%).
- The hub runs do not record the vLLM version or flags. The pool is the one vLLM ≤ 0.19 would size under default flags, which the run date makes likely; it is applied to these two points only, as a labeled assumption.
- **Default unchanged.** The planner and the bench keep AISim's figure (`kv_sizing = "aisim"`). The vLLM profiles are opt-in, because their reserve constants are fitted to a handful of logs and there is no independent vLLM 0.32 log for the sweep shapes (Llama-70B TP4/TP8).
- No blanket factor is used.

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

### Defaults that changed at v0.20.0

I checked these at release tags with `curl` on the raw files. (The first draft of this note put the boundary at v0.21.0; v0.20.0 already has both changes.)

| Setting | v0.10–v0.19 | v0.20.0 onward (incl. v0.32.0) |
|---|---|---|
| `gpu_memory_utilization` (`config/cache.py` L102) | 0.90 | 0.92 |
| `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` | "0" (graphs captured after KV, inside the slack) | "1" |

- A v0.23 log states the equivalence directly: "0.9200 is equivalent to 0.9124 without CUDA graph memory profiling".
- Release dates (GitHub API): v0.19.0 2026-04-03, v0.20.0 2026-04-27, v0.21.0 2026-05-15. The published NVIDIA hub gpt-oss runs are dated 2026-03-27, before v0.19.0, so a release from that date used the **≤ 0.19** rules. The record states neither version nor flags.

### Bytes to blocks (`v1/core/kv_cache_utils.py`)

- **Page size.** `page = block_size × kv_heads × (head + head_v) × dtype` (`kv_cache_interface.py` L541–561).
- **Hybrid models.** These include gpt-oss, whose even-indexed layers are sliding-window (128) and odd-indexed layers are full attention (`gpt_oss.py` L176).
  - The hybrid manager splits layers into equal-size groups (L1362–1503). For gpt-oss that is 18 full + 18 sliding-window layers.
  - All groups alias **one** pool of `num_blocks = available // (page × layers per group)` (L1533–1552, L1627). Each of the group-size tensors is shared by one layer of every group, so a block id costs **one group's** bytes (18 layers for gpt-oss), not the sum over groups. A sliding-window block draws from the same pool as a full-attention block.
  - The pool is therefore `available / (18-layer bytes per block)` blocks, rounded down once. Each running sequence then holds its full-attention blocks plus its window blocks (`SlidingWindowManager` frees blocks outside the window); that is a per-request charge at admission, not a deduction from the pool.
- **SpotLab already does this.** `src/kv_cache/manager.rs` counts content blocks at full-attention bytes and holds the windows per sequence as auxiliary blocks; admission checks `blocks_for_context` = content + aux (manager.rs L636–640, scheduler.rs L1284). AISim's token inverse (`aisim_core/sdk/memory/kv_cache.py` L1607–1660) is consistent with that. **Hybrid handling was not the bug.**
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
- **gpt-oss loads more weight than its checkpoint holds, by a version-dependent amount.** The checkpoint is 65.25e9 B (60.77 GiB); the IL TOML plus MXFP4 scales gives 65.17e9 B (60.69 GiB), within 0.2%. vLLM ≤ 0.19 loads 64.38–65.97 GiB at TP1 (+6…+9%) and 34.38 GiB per rank at TP2 (68.75 in all, +13%); v0.23 loads 31.36 per rank at TP2 (62.7, +3%). The cause is not established (MoE weight padding / layout of the MXFP4 kernels is the likely place). So a logged load is used only for the exact (regime, GPU family, TP, EP) it was logged at; elsewhere the IL TOML bytes are used, labeled `il_toml`.
- **Not found:** gpt-oss-120b on H200 TP1/TP4 with the GPU stated, and Llama-70B on H100 TP4/TP8 with the V1 engine.

## 3. Where SpotLab computes KV capacity

All of these use AISim's `aisim.capacity.estimate_num_gpu_blocks` by default:
- util 0.9 on a nominal 80 / 141 GiB device;
- AISim's own weight model;
- a fixed 3.5 GiB "others" term;
- no CUDA-graph or sampler reserve.

| Location | Role | Default | Opt-in (`kv_sizing` = a profile) |
|---|---|---|---|
| `tools/validation/bench/aisim_helper.py:44` | bench KV estimate | AISim | kept, recorded as `aisim_kv_blocks` |
| `tools/validation/bench/bench.py` `prepare_tuple`, `vllm_kv`; `prepare` writes `kv_blocks` to both simulators' configs | bench points | AISim blocks | per point (`points.json` `kv_sizing`): only the two saturated gpt-oss points name `vllm_le_0.19` |
| `tools/coverage/coverage.py:400` (`memory.kv_tokens_per_replica` in `data/coverage/coverage.json`), `tools/coverage/long_context.py:400` | coverage records | AISim | unchanged |
| `tools/planner/feasibility.py` coverage branch of `check_role` (**sweeps use this**) | non-PP roles, aggregated and P/D | `cov.kv_tokens_per_replica`, `fit_source = "coverage"` | `_vllm_kv_pool`; `fit_source = "coverage+<profile>"`, AISim figure kept as `kv_tokens_aisim` |
| `feasibility.py` DP-attention branch, no-coverage IL branch | rare paths | `hbm × (1 − workspace_frac)` − weights | unchanged; `kv_sizing_fallback = "dp_attention"` / `"no_coverage"` |
| `tools/planner/pp.py` `resolve_layout`, called from `check_shape` | PP stage layout | nominal `hbm × 0.9 − pp_workspace_gb` | unchanged; `kv_sizing_fallback = "pp_stage_layout"` |
| `feasibility.py` end of `check_role` | `kv_blocks = kv_tokens // block` → `[engine]` / `[engine.<role>]` `kv_blocks` (`run_config.py` L511) | — | an explicit `[timing].kv_blocks` wins: the profile is not applied (`kv_sizing_fallback = "explicit_kv_blocks"`, `fit_source = "coverage"`, as with any fallback) |
| `tools/validation/ff_compare.py:216`, `agentx_prepare.py` | AISim-consistency runs | AISim's blocks on purpose (same capacity on both sides) | unchanged |
| Engine (`spotlab/src/driver/config.rs:767`) | — | requires an explicit `kv_blocks` | no capacity derivation of its own |

**Sweeps use the AISim estimate** (`fit_source = "coverage"`), before and after this change.

## 4. The opt-in vLLM sizing

`tools/kv_sizing.py` implements the formula of §1 per rank, as profiles:

| Profile | Versions | util | CUDA-graph term | Sampler constant `c` | Base reserve |
|---|---|---|---|---|---|
| `vllm_le_0.19` | 0.10–0.19 | 0.90 (source) | 0 (source: captured after the pool) | 36.5 B per logit (**fitted**, log 3) | 0.425 GiB (**fitted**, log 1) |
| `vllm_0.32` | 0.20–0.32 | 0.92 (source) | 0.60 GiB (**fitted**, log 6) | 17.76 B (**fitted**, log 6) | 0.425 GiB (carried over) |

```
requested = ceil(total × util)
budget    = requested − weights − (base + c × min(max_num_seqs, max_num_batched_tokens) × vocab + graph + extra)
blocks    = floor(budget / (full-attention-group bytes per token × block_size))     # once; per rank
```

- **What is source-derived:** util per version, whether the graph estimate is subtracted, the sampler row count `min(max_num_batched_tokens, max_num_seqs)`, and the pool/block arithmetic.
- **What is empirical:** `base`, `c`, the 0.32 graph term, the logged loaded weights (`LOADED_WEIGHT_GIB`) and the H100 device total (79.19 GiB; H200's 139.72 is logged). `base` lumps the forward peak at 8192 tokens and post-snapshot non-torch growth; `c` is the V1 runner's top-k/top-p sampler warm-up. **The 0.32 profile rests on one v0.23 log** (V1 runner, TP2, CPU-offload connector) and has no independent validation.
- **Sensitivity knobs** (`[timing]`): `kv_extra_reserve_gib` (added), `kv_cudagraph_gib`, `kv_sampler_bytes_per_logit` (replace the profile's values); each a finite number ≥ 0 (checked at plan time).
- **Supported tuples only** (`Profile.unsupported`): H100/H200 (known device totals), TP ≤ 8, `max_num_batched_tokens` ≤ 8192 (the fitted forward peak), GQA KV (no MLA / state / compressed KV), a `vocab_size` in the registry, backend vLLM. Elsewhere the coverage figure is kept and `kv_sizing_fallback` gives the reason.

**Planner inputs** (`feasibility._vllm_kv_pool`):
- **Scheduler limits as emitted** (`scheduler_inputs`): experiment.v2 uses the `[timing]` values with `run_config.scheduler_section`'s defaults (256 / 8192); v3 uses integer overrides, else `vllm_batch_defaults` (H100/H200 0.32: 1024 / 8192).
- **`kv_derived` ordering.** That profile caps `max_num_seqs` from the KV capacity, so the pool is sized first, at the uncapped limit. vLLM started with the capped value would reserve less for the sampler, so the planner's pool is conservative (smaller) by at most `c × (uncapped − capped) × vocab`.
- **Loaded weights:** the logged load for exactly (profile, checkpoint label, GPU, TP, EP) when the role runs the checkpoint precision (source `logged`); else the IL TOML's bytes plus block scales (`scale = { group, bytes }`, as the Rust `BlockScale`; source `il_toml`) when the TOML is the role's precision (checkpoint, or a named variant with its own TOML, e.g. `fp8dyn`); else the coverage tuple's AISim per-rank weights (`aisim_coverage`, runtime quantization of a checkpoint TOML); else a fallback.
- **Published per role** in `candidates.parquet`: `kv_sizing`, `kv_sizing_fallback`, `kv_weights_source`, `kv_weights_gib_per_rank`, `kv_budget_gib_per_rank`, `kv_sampler_rows`, `kv_reserve_{base,sampler,cudagraph,extra}_gib`, `kv_tokens_aisim`. Shape rows (`shapes.parquet`, v3) carry only `kv_sizing`, `kv_sizing_fallback` and `kv_weights_source`, when present. The coverage tuple's compile gate (`fits`, `hbm_fit:weights`) stays a separate limit.
- **P/D roles** are sized independently, each at its own GPU, TP and limits.
- **TP head replication** uses `ILModel.kv_bytes_per_rank` (one whole head per rank when KV heads < TP).

**Logs vs the formula** (`tools/tests/test_kv_sizing.py`, 3% unless an outlier band):

| Log | Role in the fit | Formula vs log |
|---|---|---:|
| 1 Llama-8B H100 TP1 v0.14 | **fit** (base) | +0.1% |
| 2 Llama-8B H100 PCIe TP1 v0.10 | independent | +0.1% |
| 3 gpt-oss H200 TP1 v0.15 | **fit** (`c`; weights from this log) | 0.0% |
| 4 gpt-oss H200 NVL TP2 v0.11, util 0.92, 128 seqs | reserve independent; weights from this log | −0.6% |
| 5 gpt-oss H100 TP2 v0.10 | outlier (TP2 communication buffers unmodeled) | +5.1% |
| 6 gpt-oss H100 TP2 v0.23 | **fit** (0.32 `c` and graph term; weights from this log) | 0.0% |
| 7 Llama-70B A100 TP4 v0.9 | independent | −1.9% |
| 9 gpt-oss H100 TP1, util 0.97, 1 seq | outlier, unexplained (flags not all stated) | +8.9% |

Three of the eight agree by construction. The genuinely independent checks are 2 and 7 (and 4 for the reserve).

Other changes:
- `registry.toml` gains `vocab_size` for gpt-oss (Llama and Qwen carry `pp.vocab_size`).
- `ILModel.scale_bytes` / `load_bytes_per_rank` count block scales (honoring `scale.bytes`); `weight_bytes` and everything else that uses it are unchanged.
- `docs/schemas.md` documents `[timing].kv_sizing` and the knobs.
- **Related fix (same branch):** the runner's failure-free gating and the calibration reuse are bound to the current plan's serving config, so a plan re-made at another KV capacity does not reuse an old plan's infeasibility verdict or calibrated rate (commit `9a6fc31`).
- **No golden or fixture changed.** The default is unchanged, and spotlab-run takes `kv_blocks` as input.

## 5. Bench points: before and after

Setup:
- SpotLab side only, through `bench.py`'s `prepare` and its configs; binary `bin/spotlab-run` of the main checkout (Dec 7). There are no Rust changes; before and after use the same binary.
- n = 5C prompts (1,280 / 2,560), the counts recorded for these runs.
- Data root: a scratch copy. Raw results: `scratchpad/kv/res2_{aisim,le019}.jsonl` (session scratch).
- "Before" = AISim's blocks; "after" = `vllm_le_0.19` (the points' new `kv_sizing`).
- `collect()` now flags stale run directories (point edited, KV sizing changed, or outputs older than their config) and records `kv_blocks`, `kv_sizing` and `kv_sizing_fallback` per result.

### KV-saturated points (gpt-oss-120b H200 TP1 8k/1k; KV 29,920 → 24,550 blocks, ×0.821)

| Point | Metric | Published | Before | After |
|---|---|---:|---:|---:|
| c256 | TTFT p50 ms | 19,667 | 12,722 (−35.3%) | **21,295 (+8.3%)** |
| | TPOT p50 ms | 77.6 | 90.7 (+16.9%) | **77.4 (−0.2%)** |
| | out tok/s/GPU | 2,279.5 | 2,291 (+0.5%) | 2,160 (−5.2%) |
| c512 | TTFT p50 ms | 156,436 | 118,606 (−24.2%) | **161,776 (+3.4%)** |
| | TPOT p50 ms | 78.6 | 90.8 (+15.4%) | **77.7 (−1.1%)** |
| | out tok/s/GPU | 2,294.6 | 2,294 (−0.0%) | 2,192 (−4.5%) |

Read this as a **sensitivity to a plausible pool**: if the hub engine sized its pool the way vLLM ≤ 0.19 does with default flags, the TTFT/TPOT split matches. It does not validate the pool, since the engine version and flags are inferred. Throughput moves the other way (−5%), which fits a slightly too small pool or the sliding-window in-flight reservation vLLM makes and the IL doesn't (§7).

### Other points

The other points keep AISim's pool (no `kv_sizing` in `points.json`). Under the first draft's blanket sizing, all unsaturated points moved by less than 0.1% (not KV-bound); the TRT-LLM offline points run another engine, whose memory rules the vLLM formula does not describe, so they are not resized.

## 6. KV change for sweep configs if a profile is opted in

Tokens per replica through `check_role` (experiment.v3, `vllm_default` limits: 1024 / 8192), vs the coverage/AISim default. Each role is sized at its own shape.

| Model | GPU | TP | `vllm_0.32` | `vllm_le_0.19` |
|---|---|---|---:|---:|
| Llama-3.1-70B BF16 | H100 | 2 / 4 / 8 | ×2.40 (weights-dominated) / **×1.062** / **×1.042** | ×0.41 / ×0.968 / ×0.978 |
| Llama-3.1-70B BF16 | H200 | 2 / 4 / 8 | ×1.055 / **×1.033** / **×1.028** | ×0.975 / ×0.983 / ×0.986 |
| Llama-3.1-70B FP8-dyn | H100 | 2 / 4 / 8 | ×1.069 / ×1.043 / ×1.037 | ×0.971 / ×0.978 / ×0.981 |
| Llama-3.1-70B FP8-dyn | H200 | 2 / 4 / 8 | ×1.035 / ×1.028 / ×1.026 | ×0.984 / ×0.985 / ×0.987 |
| Llama-3.1-8B | H100 / H200 | 1 | ×1.035 / ×1.024 | ×0.973 / ×0.983 |
| gpt-oss-120b | H100 | 1 / 2 / 4 / 8 | ×0.713 / ×0.945 (logged) / ×0.997 / ×1.007 | 0 (does not start) / ×0.752 / ×0.911 / ×0.931 |
| gpt-oss-120b | H200 | 1 / 2 / 4 / 8 | ×0.965 / ×0.986 (logged) / ×1.006 / ×1.010 | **×0.821** (logged) / ×0.892 / ×0.952 / ×0.960 |

- **Dense Llama.** The two profiles bracket AISim: 0.32 is +3…+6% (util 0.92 outweighs the graph and sampler reserves), ≤ 0.19 is −1.5…−3%. The weights here are IL TOML bytes; they match logged loads within 1% (logs 2 and 7).
- **gpt-oss** moves most, through its 201k vocab (sampler reserve) and, at ≤ 0.19, the logged weights. The 0.32 TP1 figure uses the IL TOML's 60.69 GiB; if v0.32 loads as much as v0.15 did (64.38), the pool is 3.7 GiB smaller.
- **No sweep was launched**, and default plans are unchanged.

## 7. Remaining uncertainty

- **The 0.32 profile rests on one log** (#6: v0.23, V1 runner, TP2, CPU-offload connector).
  - In 0.32, dense models run the V2 runner, whose sampler profile skips top-k/top-p. For Llama the real reserve may be smaller: up to +2.2 GiB of KV per rank (about +6% at 70B TP4 H100).
  - The CUDA-graph estimate (0.60 GiB) is one model's value; post-capture sizes logged in older versions range from 0.6 to 2.3 GiB. Use `kv_cudagraph_gib` for a sweep of it.
- **H100 device total (79.19 GiB) is not tied to a log line.** ±0.5 GiB moves Llama-8B KV by about 1%.
- **TP > 1 communication buffers** (custom all-reduce, NCCL) are not a separate term: log 5 is +5%.
- **gpt-oss loaded weights vary by version and TP** (§2), and the cause is not known.
- **The published runs' versions and flags are inferred** (run date → ≤ 0.19; default flags assumed). Log 3's GPU is inferred: weights + KV + reserves fit a 139.72 GiB device at util 0.9.
- **What would settle it:**
  - one vLLM 0.32 startup log of gpt-oss-120b on H200 TP1 and of Llama-3.1-70B on H100 TP4/TP8, with default flags (then the 0.32 profile could be validated and considered as a default);
  - the hub runs' vLLM version and flags.
- **After the change, c256 TTFT is 8% high and throughput 5% low.** That fits the sliding-window in-flight reservation that vLLM makes and the IL doesn't (up to about 521 blocks of 16 per sequence while an 8k prefill chunk is in flight). It also fits a slightly too small pool, if the hub ran v0.17, where the TP1 weight was 65.6 GiB.
