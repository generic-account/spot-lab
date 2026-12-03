# CP slice 1, MLA-first: G-KIMI (i)–(ii) and FlashMLA DCP source audit

Companion to `docs/design/cp.md` (rev. 5: §2.1, §4, §5, §7 G-KIMI). This document does not edit cp.md; the CP design agent folds its conclusions into rev. 6.

- **Date:** 2026-12-03. **Scope:** Kimi-K2.5 (fallback DeepSeek-V3) on p5en (8 × H200 141 GB), vLLM 0.32.0, TP8, FlashMLA, DCP ∈ {1, 2, 4, 8}.
- **Inputs:**
  - pinned AISim 8d4c500a + A1 (`third_party/aisim`), op data `aisim-data@c231f32b` (`data/vendor/aisim_data_cache/…`), and `data/coverage/coverage.{md,json}`;
  - vLLM sources fetched raw at tag `v0.32.0` (`https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/<path>`).
- **Symbol names are the anchors.** Line numbers are from that fetch.
- **No simulation was run.** The (i) evidence comes from reading the code and the tables, plus AIC `compile_engine` / `run_static_per_op` probes (a compile and per-op table lookups, no SpotLab run).
- **The memory arithmetic** is in `tools/validation/cp/mla_memory.py` and tested by `tools/tests/test_cp_mla_memory.py`.
- **Legend:** [U] unverified until the pinned launch (G-KIMI iii); [approx] bounded estimate.

## Summary

| Item | Verdict |
|---|---|
| **G-KIMI (i):** AIC prices Kimi's INT4 routed-expert GEMMs from measured data | **Pass.** Routed MoE resolves to `int4_wo`. The H200 vLLM 0.32.0 table has 1,131 silicon rows at Kimi's exact shape, and a probe reproduces one row to 6 digits. Three caveats follow (§A1.4). The material one is that **AIC's MLA attention data for a BF16 KV are FLASH_ATTN_MLA rows, not FlashMLA.** |
| **G-KIMI (ii):** shard memory on p5en at TP8/EP8 | **Pass.** Weights are 77.1 GB per rank (76.2 GB text + 0.94 GB vision, conservatively replicated). The pool holds **≈ 11,600–11,800 64-token blocks per rank** at util 0.9, i.e. 0.75 M / 1.50 M / 2.99 M / 5.95 M tokens per replica at DCP 1/2/4/8. DCP1 holds two full 262,144-token requests. AIC's own weight figure (71.3 GB) is ≈ 5.8 GB low. |
| DeepSeek-V3 fallback | Not triggered. §A3 records what it would need. Its 163,840 cap would remove 37% of the AgentX-262k main turns. |
| FlashMLA DCP source audit | Matches cp.md §2.1 on the pass split, the decode stripe and the ag_rs merge. It also yields **four new findings** (§B6): the backend must be pinned; AIC prices the whole MLA module at the gathered head count; NVLS direct gathers are on by default; and the chunked context gather differs from AIC's single aggregate gather. |
| **Recommendation** | **Kimi-K2.5 for slice 1.** The first active width is **DCP2**, with baseline **Kimi-K2.5 TP8/EP8 DCP1**: same checkpoint, BF16 KV, `--attention-backend FLASHMLA` (B_phys 64), prefix caching on, p5en (§C). |

---

## A. G-KIMI

### A1. Item (i): are the INT4 expert GEMMs priced from measured data?

#### A1.1 Quantization resolution (AIC Python SDK)

1. **The checkpoint config.** `model_configs/moonshotai--Kimi-K2.5_config.json` (= HF `94b44e57`, the `cp_support.toml` revision) declares the following in `text_config.quantization_config`:
   - `quant_method = "compressed-tensors"`, `format = "pack-quantized"`;
   - one group: `num_bits 4`, `type int`, `strategy group`, `group_size 32`, symmetric, weight-only;
   - `ignore = [lm_head, re:.*self_attn.*, re:.*shared_experts.*, re:.*mlp\.(gate|up|gate_up|down)_proj.*]`.
2. **The parse.** `sdk/utils.py::parse_compressed_tensors_quant` maps 4-bit int to `base_algo = "int4_wo"` and the ignore list to {attention, shared_experts, dense_mlp, lm_head}.
3. **The quant modes.** `sdk/models/helpers.py` (compressed-tensors branch) sets `moe_quant_mode = MoEQuantMode.int4_wo` (routed experts not ignored). It leaves `gemm_quant_mode` at the BF16 default, because attention is ignored.
   - `DeepSeekModel.create` (`sdk/models/deepseek.py`, registered for `KIMIK25`) keeps the shared expert BF16.
   - `int4_wo = QuantMapping(0.5, 1, "int4_wo", "bfloat16")`, i.e. 0.5 B/weight on the BF16 MMA lane (`quantization.py`).
4. **The compiled spec** (probe: `compile_engine("moonshotai/Kimi-K2.5", "h200_sxm", "vllm", "0.32.0", SILICON, tp 8, moe_ep 8)`) carries `moe_dtype "int4"`, `weight_dtype "bfloat16"`, `kv_cache_dtype "bfloat16"`.
   - The Rust side maps `int4` to the `int4_wo` table rows (`perfmodel/py.rs`, `DataType::Int4 => "int4_wo"`).

#### A1.2 Measured rows (`h200_sxm/moe/vllm/0.32.0/moe_perf.parquet`)

- **Provenance.** Collected 2026-11-08 from image `vllm/vllm-openai:v0.32.0`, source commit 5df63a72.
- **`int4_wo` rows.** There are 1,131 of them, and **every one is at Kimi's shape:** hidden 7168, inter 2048, top-k 8, 384 experts.
  - **EP lanes** (`moe_tp 1`, `moe_ep ∈ {2, …, 128}`): `vllm_compressedtensorswna16moe_humming_humminggroupedexperts`.
  - **TP lanes** (`moe_tp ∈ {1, …, 32}`, `moe_ep 1`): `…_hummingindexedexperts`.
  - **Grid:** 29 token counts from 1 to 65,536, under three routing distributions (balanced, power_law_1.01, power_law_1.2).
  - Both slice-1 layouts are therefore exact: TP8/EP8 (`moe_tp 1, ep 8`) and TP8/EP1 (`moe_tp 8, ep 1`).
- **Exact-match check.** At TP8/EP8, prefill b = 1, ISL 8,192, AIC's `context_moe` is 134.4612 ms = **61 × 2.204282 ms**, which is the `power_law_1.01`, 8,192-token, EP8 row. The routed INT4 GEMM is therefore a direct silicon lookup.
- **Coverage report.** The h200_sxm vLLM cell for kimi-k2.5 at tp8e8 reads 97/50 (100/100). `silicon_grid.moe_dtypes_measured = ["fp8_block", "int4_wo"]`, `moe_shape_exact = true`.
  - The decode "50%" is not a hole. The non-silicon half is `generation_moe_overlap` labeled `mixed`: an `OverlapOp` of the routed group (silicon) and the shared-expert group, whose activation is empirical. Sources merge to `mixed` when they disagree (`engine/runtime.rs`).

#### A1.3 Kimi-K2.5 TP8 compiled attention ops

- **vLLM path.** On vLLM, `DeepSeekModel` uses a `FallbackOp`. Its primary is `MLAModule` (`generation_mla_module` / `context_mla_module`, the fused MLA block), with `native_num_heads = 64`.
- **Head keying.** The module tables are keyed by **local** heads: `num_heads` ∈ {1, …, 128}, `tp_size = 1`.
  - All rows were collected with `deepseek-ai/DeepSeek-V3` weights, so Kimi resolves to DeepSeek-V3's 128-native bucket (`resolve_module_native`, nearest).
  - The per-head shapes are identical between the two models (hidden 7168, q_lora 1536, kv_lora 512, nope/rope/v 128/64/128), so a local-head key of 8·d is the right shape.
- **The coverage probe hits silicon for both phases.**

#### A1.4 Caveats

1. **Attention kernel identity (material).** The rows in `h200_sxm/mla/vllm/0.32.0` split by KV dtype as follows:

   | Table | KV dtype | `kernel_source` (query lengths) |
   |---|---|---|
   | Generation module | BF16 | **FLASH_ATTN_MLA only** |
   | Generation module | FP8 | **FLASHMLA only** |
   | Context module | BF16 | FLASH_ATTN_MLA (ISL ≤ 512) and FLASH_ATTN (ISL ≥ 1,024) |
   | Context module | FP8 | FLASHMLA (ISL ≤ 128) and FLASH_ATTN (ISL ≥ 256) |

   - The collector followed vLLM's automatic choice: FA-MLA for BF16 KV on SM90 (§B1) and FlashMLA for FP8 KV. Its ≤ 512 and ≤ 128 rows are each backend's "short prefill via decode kernel" threshold (§B2).
   - The loaders key rows by (kv, gemm, native heads, heads, batch, seq) with **first-wins** and no `kernel_source` axis (`perf_database/mla.rs`, `load_*_module_parquet`).
   - **Consequence:** a Kimi BF16-KV run pinned to FlashMLA is priced with **FA-MLA decode-kernel data**. Both kernels read the same latent bytes and are memory-bound at decode, so the error should be small. It is still a kernel substitution and must be labeled `mla_kernel=flash_attn_mla_data` until the M1 gate measures FlashMLA itself.
   - Alternatively, slice 1 could use FLASH_ATTN_MLA (see decision D1 in §C).
2. **Layer count.** The timing graph prices **all 61 layers as routed MoE**: the `context_moe` multiplier is 61, while the checkpoint has 60 MoE layers plus one dense layer of intermediate 18,432 (`first_k_dense_replace = 1`). The effect is a +1/60 MoE-time bias and an unpriced dense MLP on layer 0. It is small, and it is the same at every DCP width.
3. **MoE kernel identity [U].** The rows are the compressed-tensors WNA16 "humming" backend that vLLM 0.32 picked in the collector. The pinned launch (G-KIMI iii) must show the same MoE method in its log.
4. **AIC weight figure.** `estimate_num_gpu_blocks` reports `weights_bytes = 71,282,851,840` (TP8/EP8). The itemized vLLM layout (§A2) is 76.18 GB of text weights, or 77.12 GB with a replicated vision tower. AIC's figure therefore overstates the KV pool by ≈ 1,300 blocks (≈ 11%) at every DCP width.
   - **Use the itemized figure for Kimi capacity (S1-K1),** or AIC's figure plus the recorded delta. The cause inside AIC's estimator was not traced [U].

**Verdict (i): PASS** for the INT4 expert GEMMs. Caveat 1 is carried as a label and as decision D1.

### A2. Item (ii): shard-memory proof (TP8/EP8, p5en, util 0.9, FlashMLA 64-token blocks)

#### A2.1 Weights per rank (vLLM 0.32 sharding, `deepseek_v2.py`, `kimi_k25*.py`)

- **Replicated on every TP rank:** the fused `q_a` + `kv_a` projection (`DeepSeekV2FusedQkvAProjLinear`, `disable_tp=True`), the router, and the norms.
- **Split by TP:**
  - `q_b`, `kv_b` (ColumnParallel), `o_proj` (RowParallel);
  - the shared expert and the dense MLP (`DeepseekV2MLP`);
  - the vocab-parallel embedding and `lm_head`.
- **Routed experts:** 384/8 = 48 whole experts per rank under EP8.
- **INT4 g32 storage:** an expert costs 0.5 B/param plus one BF16 scale per 32 inputs, i.e. 44,040,192 × 0.5625 = **24,772,608 B**.
- **Check against the checkpoint:** the same accounting at TP = EP = 1 gives 595,147,662,816 B, against the checkpoint's 595,148,192,736 B (−0.0001%). The test pins this.

| Component | Bytes per rank |
|---|---|
| Routed experts (60 layers × 48 experts) | 71,345,111,040 |
| Attention, replicated (q_a + kv_a) | 1,846,935,552 |
| Attention, TP-split (q_b, kv_b, o) | 1,311,244,288 |
| Shared experts | 660,602,880 |
| Embedding + lm_head | 587,202,560 |
| Router (+ FP32 bias) | 330,393,600 |
| Dense MLP (layer 0) | 99,090,432 |
| Norms | 2,013,184 |
| Vision tower + PatchMerger (≈ 471 M params; replicated, conservative) | 942,310,880 |
| **Total** | **77,124,904,416** (76.18 GB without vision) |

- The result is the same at TP8/EP1, because the experts' intermediate dimension is split instead.
- `kimi_k25_vit` shards the ViT by TP unless `is_vit_use_data_parallel` applies. Sharded, it costs 0.12 GB per rank instead of 0.94 GB.

#### A2.2 KV bytes

- **Per stored token:** the latent is 576 BF16 elements (`--kv-cache-dtype auto`, no `kv_cache_scheme`), stored on every TP rank: 61 × 576 × 2 = **70,272 B**. This matches AIC's `kv_size_per_token_bytes`.
- **Per logical token per rank:** 70,272/d, because DCP stripes tokens and each rank stores ⌈k/d⌉ of k:

| DCP | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| B per token per rank | 70,272 | 35,136 | 17,568 | 8,784 |

#### A2.3 Free KV blocks

```
free     = 0.9·HBM − weights − overhead − buffers
blocks   = ⌊free / (64 · 70,272 B)⌋        (one physical block = 4,497,408 B)
usable   = blocks − 1                       (null block)
tokens   = blocks · 64 · d
```

- **HBM** = 141 GiB, the AIC h200_sxm spec.
- **Overhead** = AIC's vLLM breakdown for this tuple: activations 1.88 GB + runtime 3.76 GB + comm 0.41 GB = 6.05 GB.
- **MLA/DCP buffers:**
  - the chunked-prefill workspace, 65,536 × 576 BF16, enlarged by 1/d under DCP;
  - with NVLS multicast (the default, §B6.3), the cached direct query-gather buffer (8,192 tokens × 8d heads × 576) and the KV-gather buffer (2 × 65,536 × 576).

| DCP | Buffers | Free KV | **Blocks per rank** | B_sched | Tokens per replica | 262,144-token requests that fit |
|---|---|---|---|---|---|---|
| 1 | 0.08 GB | 53.01 GB | **11,786** | 64 | 754,304 | 2 |
| 2 | 0.42 GB | 52.67 GB | **11,711** | 128 | 1,499,008 | 5 |
| 4 | 0.55 GB | 52.54 GB | **11,681** | 256 | 2,990,336 | 11 |
| 8 | 0.84 GB | 52.24 GB | **11,616** | 512 | 5,947,392 | 22 |

**Sensitivities** (blocks per rank at DCP 1/2/4/8):

| Variant | DCP1 | DCP2 | DCP4 | DCP8 |
|---|---|---|---|---|
| nvidia-smi total 143,771 MiB [U] | 11,657 | 11,582 | 11,553 | 11,488 |
| No multicast | 11,786 | 11,778 | 11,782 | 11,784 |
| ViT sharded | 11,969 | 11,894 | 11,865 | 11,799 |
| AIC `estimate_num_gpu_blocks` at block 64, DCP1 (its weight figure) | 13,102 | | | |

- **Tightest rank.** Every rank holds the same weights, buffers and stripe. The only asymmetries are:
  - vocab padding, a few MB;
  - the KV-read imbalance of the stripe, where rank 0 holds ⌈k/d⌉. That imbalance affects time (cp.md §4.2), not pool size.
- **Verdict (ii): PASS.** DCP1 is already feasible with full 262k context, which is the matched baseline cp.md §7 requires. DCP multiplies replica tokens by ≈ d at a ≤ 1.5% cost in per-rank blocks.
- **The launch must confirm** the `num_gpu_blocks` log line against these figures (V-CAP).

Reproduce with `python -I tools/validation/cp/mla_memory.py [--hbm nvsmi] [--no-multicast] [--vision-sharded]`.

### A3. DeepSeek-V3 contingency (not triggered; recorded for rev. 6)

- **Coverage.** `deepseek-v3` (FP8 block 128, 163,840 context, 128 heads) is usable at h200_sxm vLLM tp8 / tp8e8: 97/40. `moe_dtypes_measured = ["fp8_block"]`.
- **No IL model and no registry entry exist.** A registry entry would need:
  - `[models."deepseek-v3"]` with `coverage_label = "deepseek-v3"`, `il_toml = "catalog/models/deepseek-v3.toml"` (new: 61 MLA layers, latent 512 + rope 64, BF16 KV), `precision = { fp8 = "checkpoint" }`, `family = "moe"`, `arch = "DEEPSEEK"`;
  - a lifecycle key;
  - `mtp_heads = 1`, which stays unused (no speculation with dcp > 1);
  - `cp_support.toml` rows for h200_sxm TP8 DCP{1,2,4,8} at the checkpoint revision.
- **KV dtype trap.** AIC infers an **FP8 KV** for FP8 checkpoints. Its coverage reports 35,136 B per token, i.e. FP8 latent, and the FLASHMLA FP8 rows. vLLM 0.32 `--kv-cache-dtype auto` keeps BF16.
  - Either pass an explicit BF16 KV override to AIC (and accept the FA-MLA rows as for Kimi), or deliberately run `--kv-cache-dtype fp8`. FP8 KV is a real deployment option and FlashMLA's native path, but it is not the default.
- **Memory** (same helper, `--model deepseek-v3`, BF16 KV): weights 85.1 GB per rank (AIC: 90.9 GB); 10,004 / 9,895 / 9,832 / 9,700 blocks at DCP 1/2/4/8; 3, 7, 15 and 30 requests of 163,840 tokens.
- **Context cap against AgentX** (counted here from `data/workloads/agentx`, input + output tokens):

  | Trace | Requests > 163,840 | Main turns > 163,840 | Sessions affected |
  |---|---|---|---|
  | `mc1048576` (all 98,827 requests) | 45.0% | **61.7%** (vs 38.6% > 262,144) | 72% |
  | `mc262144` (44,242 requests, the Kimi slice) | 22.0% | **36.8%** | 57% |

  - A 163,840 cap would need a regenerated `mc163840` trace, and it would remove the band 163,841–262,144, where the AgentX main-turn median (254,080) sits. That band is where DCP's capacity gain matters most.
  - Mooncake (≤ 126k) is unaffected.

---

## B. FlashMLA DCP source audit (vLLM v0.32.0)

Files:
- `platforms/cuda.py` and `platforms/interface.py`;
- `v1/attention/backends/mla/{flashmla,flashattn_mla}.py` and `v1/attention/backends/mla/prefill/{selector,registry,flash_attn}.py`;
- `v1/attention/backend.py`;
- `model_executor/layers/attention/mla_attention.py`;
- `v1/attention/ops/{dcp,cp_common}.py` and `v1/attention/backends/utils.py`;
- `config/parallel.py`, `model_executor/models/{config,deepseek_v2}.py` and `envs.py`.

### B1. Effective backends on H200

- **Decode (MQA) backend.**
  - `_get_backend_priorities` (cuda.py:83) gives, for MLA on SM90 (non-sparse): **FLASH_ATTN_MLA, FLASHMLA, FLASHINFER_MLA, TRITON_MLA** (cuda.py:146-151).
  - FA-MLA accepts BF16 KV (`supported_kv_cache_dtypes = auto/float16/bfloat16`, SM 9.x).
  - **So the default for Kimi's BF16 KV is FLASH_ATTN_MLA, not FlashMLA.** FlashMLA requires `--attention-backend FLASHMLA` (arg_utils.py:1086).
  - FlashMLA: `get_supported_kernel_block_sizes() → [64]` (flashmla.py:58), so B_phys = 64; `supports_dcp = True` (:211).
  - FA-MLA: `[MultipleOf(16)]`, `supports_dcp = True`.
- **Prefill (MHA) backend.** `get_mla_prefill_backend_cls` (interface.py:435) uses `[FLASH_ATTN]` on Hopper (`FlashAttnPrefillBackend`, FlashAttention varlen; FA3 on SM90 [U on the version line]). This matches AIC's context-module `FLASH_ATTN` rows.
- **DCP defaults.** `ParallelConfig.set_dcp_defaults` (parallel.py:607) sets `ag_rs` and `dcp_q_replicate = False`. Only `GlmMoeDsaForCausalLM` overrides it (a2a + q-replicate, models/config.py:68). `VLLM_DCP_Q_REPLICATE` defaults to 0. **Kimi and DeepSeek-V3 therefore run ag_rs without q-replicate**, as AIC assumes.

### B2. Row split and the reorder threshold

- **FlashMLA's threshold.** `FlashMLAMetadataBuilder.reorder_batch_threshold = 128` with `query_len_support = UNIFORM` (flashmla.py:110-113). Its `__init__` calls `MLACommonMetadataBuilder.__init__` **without** `supports_dcp_with_varlen`.
- **The drop to 1.** `AttentionMetadataBuilder._init_reorder_batch_threshold` (backend.py:655-680) sets `reorder_batch_threshold = 1` when `decode_context_parallel_size > 1 and not supports_dcp_with_varlen`. **Under DCP the FlashMLA threshold drops from 128 to 1.**
  - FA-MLA instead passes `supports_dcp_with_varlen = (interleave == 1)` and keeps **512** under DCP (flashattn_mla.py:130, :146).
- **The split.** `MLACommonMetadataBuilder.build` calls `split_decodes_and_prefills(decode_threshold=reorder_batch_threshold, require_uniform=(support != VARLEN), treat_short_extends_as_decodes=not use_pcp)` (utils.py:803).
  - The batch is reordered decode → short extend → long extend → prefill.
  - With UNIFORM support, the leading rows count as decodes only while they share the first row's query length.
- **Consequences:**
  - **DCP1 (FlashMLA):** single-token decodes take the MQA path. A ≤ 128-token extend joins it only when the leading group is uniform, e.g. a pass whose only row is that extend. Otherwise it is a prefill.
  - **DCP > 1 (FlashMLA):** only `q_len = 1` rows are decodes. **Every extend of ≥ 2 tokens takes the MHA path**, including the cached-context gather (§B4).
  - This is the "MQA decode tokens + MHA prefill tokens" split cp.md §2.1 relies on, and it holds as stated.
  - **New nuance:** a short extend on a long cached prefix can run the cheap MQA path at DCP1 (lone-row passes only) but always runs the MHA path (gather + `kv_b_proj` over the whole cached context) at DCP > 1.

### B3. Decode path (`MLAAttention.forward_impl`, mla_attention.py:884-1160)

Per layer, for B decode rows and n = 64/8 = 8 local heads:

1. **q absorb, local heads.** `torch.bmm(q_nope, W_UK_T)` gives (B, n, 512). It is concatenated with `q_pe` to (B, n, 576) BF16.
   - An FP8 MQA query (`_decode_concat_quant_fp8_op`) applies only to an FP8 KV.
2. **Query gather.** `dcp_manager.query_gather` (:1112): `MLADCPManager._gather_query` is `group.all_gather(dim=1)`, giving (B, n·d, 576).
   - The direct NVLS path is used if available (§B6.3).
   - No q replicate.
3. **Striped attention.** `FlashMLAImpl.forward_mqa` (flashmla.py) runs `flash_mla_with_kvcache` over this rank's stripe with `num_q_heads ×= dcp` (flashmla.py:169), returning (o, LSE).
   - Decode `seq_lens` are replaced by `dcp_local_seq_lens` (mla_attention.py:2638-2652; `get_dcp_local_seq_lens`, utils.py:1115). These are computed from lengths that include the current token, so a rank reads ⌈k/d⌉ (interleave 1), with rank 0 the largest.
   - `dcp_tot_seq_lens` keeps the global length for masking.
   - The LSE is reshaped to [tokens, heads].
4. **LSE combine** (`cp_lse_ag_out_rs`, dcp.py:471):
   - `mask_dcp_empty_shards_`;
   - LSE all-gather (FP32, [B, n·d] per rank, giving d × B × n·d);
   - `correct_attn_out` (Triton, in place on [B, n·d, 512]);
   - `reduce_scatter(dim=1)` over heads, in the output dtype (BF16), giving (B, n, 512).
5. **`_v_up_proj`** (:1381) on the n local heads, then `o_proj` (TP RowParallel, all-reduce).

**AIC mapping** (`BaseModel._apply_decode_context_parallel` / `_dcp_attn_comm_ops`, `sdk/models/base.py`):

| vLLM step | AIC | Match |
|---|---|---|
| (2) | `q_all_gather`, B·n·d·576 half elements | ✓ (dtype half; FP8 only with an FP8 fmha) |
| (3) | `MlaModuleOp.query_generation` with `dcp_geometry(n, s, d) = (n·d, ⌈s/d⌉)` (`operators/mla.rs`, `attention.rs:507`) | stripe ✓ (mean-based; ragged batches are S1-DP); kernel data is FA-MLA (A1.4-1) |
| (4) | `lse_all_gather` B·n·d·2·d half elements; `lse_correct` elementwise; `out_reduce_scatter` B·n·d·512 half elements | ✓ (cp.md §4.1 table confirmed) |
| (1), (5) | Folded into the fused module, which is looked up at **n·d** heads | **✗, over-counted** (§B6.2) |

### B4. Prefill-with-context path under DCP (`forward_mha`, :3182; `_context_parallel_compute_prefill_context`, :3037)

1. **New tokens.** `kv_b_proj` runs on the new tokens' latent. FlashAttention varlen computes the new tokens against themselves on the rank's 8 heads (`run_prefill_new_tokens`, returning an LSE when there is context). No query gather is needed.
2. **Chunk planning** (`build_mla_chunked_context_metadata`, :2004; `plan_mla_context_chunks`, :1918).
   - Workspace: `determine_chunked_prefill_workspace_size` = min(max(8·max_model_len, 4·max_num_seqs·block), 64Ki) = **65,536 rows** for Kimi, aligned to lcm(block, d·interleave).
   - Under DCP the per-rank row budget is W/d. Each request's local rows are padded: `padded_rows(r) = ⌈r/(d·I)⌉·I`, i.e. ⌈r/d⌉ at I = 1.
   - Chunks are aligned to the virtual block d·I. The context is cut into K = ⌈Σ context / ≈ 65,536⌉ chunks.
3. **Per chunk:**
   - (a) **local gather.** `cp_gather_cache` copies this rank's padded local rows from the paged cache to `workspace[:toks]` (BF16, 576 wide).
   - (b) **all-gather.** `dcp_manager.kv_gather(cur_allgather_kvcache, local)` = `all_gather_into_tensor` of `toks` rows from each rank, giving d·toks rows. The NVLS direct path is used if available.
   - (c) **reorder.** `reorg_kvcache` (:2686) un-pads and reorders into TP layout with a `torch.cat` copy.
   - (d) **KV projection.** `kv_b_proj` up-projects the **whole chunk's context** (`num_context_tokens` × 512 → 8 × 256). This work is identical to DCP1; DCP does not shard it.
   - (e) `run_prefill_context_chunk` runs FlashAttention of the new-token queries against the chunk.
   - (f) **merge.** `accumulate_mla_context_chunk` merges the result into the running (output, LSE) with `merge_attn_states`.
4. **Final merge.** `merge_attn_states(prefix = context, suffix = new tokens)`.
5. **KV write.** Each rank writes only its stripe of the new tokens.

### B5. Exact difference from AIC's `dcp_context_gather` (`crates/core/src/perfmodel/operators/attention.rs:214`)

- **What AIC does.** It adds **one** `NcclOp("…_dcp_context_gather", all_gather)` on `batch_size × prefix` tokens × 576 BF16 half-elements over d ranks, per layer. It does this when `dcp > 1 && prefix > 0`, on top of the DCP1 context-module price (`MlaModuleOp::query_context`, `operators/mla.rs`).
- **Differences from vLLM:**

| # | vLLM 0.32 | AIC | Effect |
|---|---|---|---|
| 1 | K collectives per layer, one per workspace chunk, each ≤ W/d rows per rank (W = 65,536) | One collective on the aggregate buffer | Misses (K − 1) launch/latency terms per layer. K = 1 below 64k of batch context; 4 at 256k |
| 2 | Each rank sends `toks` = Σ⌈len/d⌉ padded rows; the receive buffer is d·toks | B·prefix (no padding) | ≤ d − 1 rows per request; negligible |
| 3 | Extra un-pad/reorder copy (`torch.cat` of the chunk) | Not priced | One extra read+write of 1,152 B per context token per layer |
| 4 | `kv_b_proj` up-projection and context attention over the full prefix (per chunk) | Inside the DCP1 module price via the prefix correction (empirical) | The same at DCP1 and DCPd. The size of the prefix correction is not audited here: S1-T2 |
| 5 | NVLS direct KV gather by default (§B6.3) | NCCL all-gather table | Different collective implementation [U] |
| 6 | Per-request context lengths | Uniform batch × mean prefix | Same total bytes; ragged lengths only change chunk boundaries |
| 7 | Short extends that ran MQA at DCP1 (lone-row passes, ≤ 128 tokens) run MHA + gather at DCP > 1 (§B2) | One table for both, whose ISL ≤ 512 rows are FA-MLA's decode-path measurement | Mis-prices DCP > 1 for short extends on long prefixes |

**Assessment.** For the M1 grid's warm-prefill cells (prefix 32k/131k), items 1–3 are bandwidth-dominated and small, because the gather rides NVLink and is ≈ 1/d of the context per rank. Items 4 and 7 are the real audit targets.

### B6. New findings for S1-T1/T2 and the launch

1. **Backend pinning.** FlashMLA is not vLLM's SM90 default for a BF16 KV. Slice-1 launches must pass `--attention-backend FLASHMLA` at DCP1 and at DCPd, so the comparison stays matched. The launch log must show `Using FLASHMLA backend` and `Using FLASH_ATTN MLA prefill backend`.
2. **Module over-count at gathered heads.** The over-count is in AIC's `MLAModule` decode path under DCP.
   - `MlaModuleOp::query_generation` looks up the whole fused module at `n·d` heads. vLLM runs the absorb BMM (1) and `v_up` (5), plus whatever projection work the collector fused, on **n** heads. Only the MQA kernel and the merge see n·d.
   - **Size, from the BF16 FA-MLA generation-module table at KV ≈ 1** (where the kernel term is near zero), per layer:
     - b = 1: 0.048 / 0.051 / 0.064 / 0.085 ms at 8 / 16 / 32 / 64 heads;
     - b = 32: 0.050 / 0.058 / 0.069 / 0.091 ms.
   - The **over-count bound** is therefore:
     - DCP2: ≤ 0.2 ms (b = 1) to 0.4 ms (b = 32) per step over 61 layers, ≈ 2% of AIC's 9.2 ms and 30.3 ms steps;
     - DCP8: ≤ 2.3–2.5 ms per step, ≈ 18% (b = 1) and 9% (b = 32).
   - This is an upper bound: part of the head dependence is the kernel itself. It biases AIC **against** DCP and grows with d.
   - **Fix options:** an AIC rule (granular fallback for the BMMs at n heads plus the kernel at n·d), or a labeled approximation `dcp_module_heads`.
3. **NVLS direct collectives are on by default.**
   - `VLLM_USE_DIRECT_DCP_Q_GATHER` and `VLLM_USE_DIRECT_DCP_KV_GATHER` are unset, meaning "auto". `direct_cp_enabled` / `direct_cp_multicast_enabled` (cp_common.py:60-87) enable symmetric-memory multicast whenever NVLS spans the group. That should hold on an 8-GPU NVSwitch H200 node [U].
   - The ag_rs combine has no direct path, so it stays NCCL.
   - AIC prices NCCL all-gathers. **For M1, launch with `VLLM_USE_DIRECT_DCP_Q_GATHER=0 VLLM_USE_DIRECT_DCP_KV_GATHER=0`** to match the priced mechanism, or record the `Using direct symmetric-memory DCP …` lines and label the tuple. The buffers are counted in §A2.3.
4. **A kernel head-tile observation.** FlashMLA's decode tile is 64 query heads (vLLM's own priority comment: "FlashMLA uses padding"). Kimi TP8 has 8 local heads, which DCP raises to 16 / 32 / 64. So DCP fills the tile that DCP1 pads.
   - This is a latency mechanism AIC captures only through FA-MLA rows, whose tiling differs. M1 should include b = 1 decode cells at DCP1 and DCP2.

---

## C. Recommendation

1. **Model: Kimi-K2.5** (G-KIMI (i) and (ii) pass).
   - It keeps the 262k class, with 37% more AgentX main turns admissible than DeepSeek-V3.
   - It is already catalogued with an exact INT4 MoE table.
   - DeepSeek-V3 stays the fallback only if the pinned launch (iii) fails.
2. **First active DCP width: DCP2.** Reasons:
   - AIC's composition is closest to vLLM there: the module over-count is ≤ 2% at DCP2 against ≤ 18% at DCP8 (§B6.2), and the collectives are smallest.
   - B_sched = 128 coarsens prefix hits least of the active widths (cp.md §3, S-2).
   - Gathered heads (16) are inside the measured head grid.
   - It already gives ×2 replica tokens: 1.50 M, and 5 full-context requests against 2.
   - DCP4 and DCP8 follow as `excluded → source_checked` rows once the module-head rule (B6.2) is fixed or labeled.
3. **DCP1 baseline:** `moonshotai/Kimi-K2.5@94b44e57`, TP8 / EP8 (`--enable-expert-parallel`), DCP1, `--attention-backend FLASHMLA` (B_phys = B_sched = 64), `--kv-cache-dtype auto` (BF16), prefix caching on, V1 runner, no speculation, p5en.48xlarge.
   - The DCP2 side differs only in `-dcp 2`, plus `--dcp-comm-backend ag_rs` and `--cp-kv-cache-interleave-size 1` stated explicitly.
   - Both sides run with the direct-collective env pins in B6.3 and the same `max_num_seqs` / `max_num_batched_tokens`.
4. **Hand-offs to the CP design agent (rev. 6):**
   - **Labels:** `mla_kernel=flash_attn_mla_data` and `dcp_module_heads`, unless fixed.
   - **Capacity:** use the itemized weights for Kimi (A1.4-4).
   - **M1 cells:** add warm short extends (64 and 128 new tokens on a 131k prefix) at DCP1 and DCP2 (§B2, B5 #7), plus b = 1 decode cells (§B6.4).
   - **Launch log** (G-KIMI iii) must record the backend, the MoE method (humming WNA16), the direct-collective lines and `num_gpu_blocks`.

**Decisions needed** (defaults chosen; the owner can override):

- **D1. Decode backend.**
  - *Default:* **FLASHMLA**, as chosen, pinned on both sides and labeled as FA-MLA kernel data in AIC.
  - *Alternative:* FLASH_ATTN_MLA, vLLM's SM90 default and the kernel AIC measured. But under DCP it keeps the 512 decode-path threshold, so extends ≤ 512 tokens would take the DCP MQA path with varlen queries. AIC's DCP pass split does not model that, so the alternative moves the risk rather than removing it.
- **D2. Direct NVLS collectives off for M1.**
  - *Default:* off (matches AIC's NCCL pricing).
  - *Alternative:* on (vLLM's default), labeled.
