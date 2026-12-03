# Design: context parallelism (CP): decode CP (DCP) and prefill CP (PCP)

Status: **rev. 4, for a confirm review.** Slice-1 model definitions, source audits and fixtures may start now. Slice-1 runtime and planner work starts after the confirm review of rev. 4.
- **Slice 1, aggregated vLLM DCP,** is specified to implementation level (§3–§9) and can start once the confirm review passes.
- **Slices 2–4 (P/D DCP, PCP, cross-instance PCP)** are specified with explicit gates and are **not built** (§10).
- Companion to docs/design/pp.md, which owns multi-instance replicas.
- The rule is to model only what a shipping engine runs (AGENTS.md), labeled by engine, vLLM 0.32-class by default.

**Changelog**

- **rev. 4 (2026-12-03).** Answers the Codex round-2 review of rev. 3 (16da15c); see Appendix B.
  - **C1, exact slowest-rank decode pricing.** The pinned AIC input aggregates decode KV, so §4.2 now specifies an active-DCP encoding (exact stripe sum, two-point interpolation) and a new critical-path WP, S1-DP, tested through the real pricer. The DCP1 encoding is unchanged.
  - **M1, warm prefill.** A3 (the GQA warm-prefill mechanism) is now **required**, with no 2% trigger. Its test includes the final merge and mixed passes. Timing acceptance and A3 are prerequisites of Rv1.
  - **M2, identity.** The fail-closed tuple key now includes `interleave`, `dcp_comm`, `prefix_caching`, checkpoint revision, precision and KV dtype. The sidecar binds the `.bin` sha256. CP requires an AISim spec (no roofline). New negative tests. A DCP1 baseline binds to its own row inside a CP comparison.
  - **M3, promotion.** M1 promotion is per tuple. The batch grid is shared and derived from integer capacity; infeasible cells are recorded. V-CAP compares blocks with blocks.
  - **M4, later slices.** A legal TP8/DCP8 NIXL fixture, an exact partial-tail stripe formula, and G-PCP mixed passes.
  - **Minors.** Qwen spans are 16/32; the per-rank KV-head formula is fixed; the TOML example is valid; source references are anchored on symbols; effort is re-estimated.
- **rev. 3 (2026-12-03).** Answers the Codex review of rev. 2 (4802ba2) finding by finding (Appendix A).
  - **Slicing.** Aggregated DCP is slice 1. P/D DCP is deferred behind a block-geometry and connector gate (C1). PCP becomes "designed, not built": rev. 2's A2 did not implement vLLM PCP timing (C2), and §10.2 gives a redesign (A2′, per-rank composition).
  - **Block geometry** is specified as three separate quantities: the physical kernel block, the scheduler/hash span, and the transfer mapping. FlashMLA's block is 64.
  - **Timing.** DCP collective dtypes are stated as AISim actually emits them. The pricing is checked against a per-request slowest-rank rule. `a2a` is unavailable. The timing audit records measured/fallback/extrapolated contributions at the actual lookup shapes.
  - **Capacity** comes from integer blocks on the tightest rank. CP migration is disabled.
  - **Support matrix:** `cp_support.toml` lists runnable tuples, versioned and failing closed.
  - **Validation** separates structural audits, capacity checks and a measured gate, so it cannot pass the wrong mechanism.
  - **Experiments:** AWS feasibility gates (p5e is unpriced; g6e is marginal) and a matched failure comparison.
  - **Contracts:** exact identity contracts and a timing-artifact binding check.
  - **WPs:** reordered, with P4 before P1, and V-owners named.
- **rev. 2 (4802ba2).**
  - Re-researched every engine against vLLM v0.32.0 source. DCP became first-class.
  - Proposed patch A2 for vLLM PCP. Superseded in rev. 3: it priced the wrong graph.
- **v1 (draft).** Prefill CP via SGLang P/D pools only; recommended deferral.

Legend: [U] unverified; [approx] back-of-envelope; file paths are at the cited tag; "AIC" = AISim's Python SDK and Rust perfmodel at 8d4c500 + A1.

---

## 0. Decisions

| Slice | Item | Decision | Status |
|---|---|---|---|
| **1** | **vLLM DCP, aggregated role** (KV striped across TP ranks; no extra GPUs) | GQA with TP > H, and MLA. Timing from AIC's native `dcp_size` composition, with the exact slowest-rank encoding (§4.2) and the required GQA warm-prefill patch A3 (§4.3), labeled `dcp_composed`. **Non-headline until the measured gate M1 passes for that exact tuple** (§8). | **Build after the confirm review** (§11.1) |
| 2 | vLLM DCP in P/D (decode role) | Needs per-role scheduler spans, a hash-granularity bridge and NIXL rank mapping (§10.1). | Designed; gated on the G-PD test |
| 3 | vLLM PCP (P/D prefill role, MLA) | Rev. 2's A2 is withdrawn. Redesign A2′ = IL-side per-rank composition (§10.2). | **Designed, not built**; gated on G-PCP |
| 4 | Cross-instance PCP (2× p5en over EFA) | Behind pp.md replica groups (PP is held), plus a placement-aware link model (§10.3). | Designed; behind PP |
| — | SGLang prefill/decode CP, TRT-LLM Helix, ring PCP, cross-node CP on small instances | Out (§1, §2). SGLang CP is the only route to DeepSeek-V4 CP (OQ 3). | — |

---

## 1. What engines ship (December 2026)

### 1.1 vLLM 0.32.0 (tag 5df63a72)

Sources: `https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/<path>`. Line numbers come from a sparse checkout of tag v0.32.0 (commit 5df63a72). **The symbol names are the anchors**: line numbers have been seen to differ between fetches, and WP S1-C re-pins them by symbol in `cp_support.toml` evidence.

**Flags** (`vllm/engine/arg_utils.py`):
- `--prefill-context-parallel-size/-pcp` and `--decode-context-parallel-size/-dcp`;
- `--dcp-comm-backend {ag_rs, a2a}`;
- `--cp-kv-cache-interleave-size` (`--dcp-kv-cache-interleave-size` is deprecated).

**World size** (`vllm/config/parallel.py`, `ParallelConfig`):
- Docstring: "PCP expands the process world size but does not increase the KV-cache shard count."
- Docstring: "DCP does not expand the process world size. Without PCP, DCP reuses TP ranks. With PCP, DCP either spans the PCP axis or the full TP x PCP block."
- `world_size = PP·TP·PCP`.
- Validator: with PCP = 1, `tp % dcp == 0`; otherwise `dcp ∈ {1, pcp, tp·pcp}`.
- Rank layout is `[ext, DP, PP, PCP, TP]` (`vllm/distributed/parallel_state.py`).

**DCP constraints for GQA** (`vllm/config/model.py:1565-1593`):
- TP > total KV heads H ("Decode context parallelism for GQA/MQA requires `--tensor-parallel-size` … to be greater than the model's total number of KV heads").
- dcp ≤ TP // H.
- (q_heads / kv_heads) % dcp == 0.
- MLA has one latent "head", so dcp may go up to TP.

**DCP mechanism:**
- KV is striped by token: token i lives on DCP rank `(i // interleave) % dcp`; interleave defaults to 1, must divide `block_size`, and is set to `block_size` under NIXL.
- Each rank attends the group's gathered query heads over its own stripe, and the partial outputs are merged by LSE.
- `ag_rs` (default): all-gather Q + LSE, reduce-scatter the output.
- `a2a`: one packed all-to-all, cutting the NCCL calls per MLA layer from 3 to 2. GLM-MoE-DSA defaults to it.
- Kernels are in `vllm/v1/attention/ops/dcp.py`.
- PRs: [#23734](https://github.com/vllm-project/vllm/pull/23734) (MLA, merged 2025-09-06: "kvcache token budget always increased by `dcp` times") and [#24864](https://github.com/vllm-project/vllm/pull/24864) (GQA via FlashAttention, merged 2025-10-14).
- Compatible with chunked prefill and prefix caching (#23734).
- The deployment doc ([context_parallel_deployment](https://docs.vllm.ai/en/latest/serving/context_parallel_deployment/)) says "Decode context parallel is supported in vLLM, for both MLA and GQA models", and that "`size` does not increase the number of GPUs … but just reduces the KV cache duplication". Its case studies are DeepSeek-R1 at `-tp 8 -dcp 8`, Kimi-K2 at TP16/DCP8–16, and Qwen3-235B-A22B (4 KV heads) at `-tp 8 -dcp 2`.

**Backends with `supports_dcp`** (class attribute in each file under `vllm/v1/attention/backends/`):

| Backend | Attention | Arch |
|---|---|---|
| `flash_attn.py` | GQA | SM ≥ 80 (A100, L40S, H100/H200; SM120 [U]) |
| `flashinfer.py` | GQA | SM80–SM121 |
| `mla/flashmla.py` | MLA | SM90, SM100 |
| `mla/flashattn_mla.py` | MLA | SM90 |
| `mla/cutlass_mla.py`, `mla/flashinfer_mla.py`, `mla/tokenspeed_mla.py` | MLA | SM100 |
| `mla/triton_mla.py` | MLA | any (slow fallback) |
| `mla/flashmla_sparse.py` | sparse MLA (DSA) | SM90, SM100 |
| `mla/flashinfer_mla_sparse.py` | sparse MLA | SM100 |
| `mla/rocm_aiter_mla.py` | MLA | AMD |

- No DCP: `b12x` (the SM120 GQA backend), Mamba/linear-attention layers (so hybrid models such as Qwen3.5 are excluded), and **DeepSeek-V4** (`models/deepseek_v4/sparse_mla.py` has no CP implementation).

**PCP:**
- `MLAAttentionImpl.supports_pcp = True` (`vllm/v1/attention/backend.py:1025`), plus the DeepSeek-V3.2 indexer.
- `PCPManager.validate_config` (`vllm/v1/worker/gpu/pcp_manager.py:124-135`) raises "MRV2 PCP currently supports MLA models only". PCP runs only in the V2 model runner.
- It also rejects:
  - LoRA, multimodal and encoder-decoder models;
  - any speculation except single-module MTP or DSpark;
  - dense MLA with PCP + DCP ("MRV2 PCP + DCP supports sparse MLA models only", :169);
  - CUDA graphs for sparse-MLA PCP without DCP.
- **Split (A2 question, settled).** `_iter_rank_chunks` (:235) cuts each prefill into 2·PCP chunks; rank r takes chunks r and 2·PCP−1−r. This is DualChunkSwap, i.e. zigzag. Decodes, and prefills too short to fill every chunk, are replicated.
- **KV.** `_gather_prefill_cache_inputs` (`vllm/v1/attention/ops/pcp.py:11-48`) all-gathers K/V over the PCP group, so with DCP = 1 every PCP rank holds a full replica. With DCP = PCP or TP·PCP the KV is DCP-sharded (sparse MLA only).
- **Mechanism = partial Q, full KV via all-gather**, the same as AISim's SGLang "allgather" style. Merged in [#46570](https://github.com/vllm-project/vllm/pull/46570) (2026-07-19); decode sharding in #52162 (2026-10-02); PCP + DCP for sparse MLA in #56157 (2026-09-12).
- The reviewer reports that revert PR #49196 records a regression whose fix (#49294) merged. Pinned behaviour is established by the v0.32.0 tag plus a smoke launch (G-PCP), not by PR state. The deployment doc still calls both PCP strategies "under active development". Ring PCP is described there but not merged; the "Helix" PR #34024 was closed without merging.
- **Decode under PCP** (aggregated): `pcp_shard_decode_requests` sends each decode to one owner rank round-robin and all-gathers its KV update to keep the replicas consistent. This is not modeled: aggregated PCP is out of scope (§0, §10.2).
- **P/D with NIXL.** These are *connector* guards (`vllm/config/vllm.py`, `distributed/kv_transfer/kv_connector/v1/nixl/connector.py`), distinct from the MRV2 runner validation above:
  - a PCP instance may only be a `kv_producer`;
  - DCP > 1 under NIXL is MLA-only and must be 1 or `max(TP, PCP)`;
  - a replicated-PCP side cannot pair with a DCP-sharded peer;
  - `NixlPushConnector` rejects DCP > 1.
- **Multi-node:**
  - Nothing forbids it, and the Ray and multiproc executors name `_PCP{rank}` workers.
  - The Kimi-K2 TP16 example spans two nodes.
  - No multi-node PCP example exists [U].
- **Main after 0.32** adds ROCm eager PCP for DeepSeek-V4.1-Flash. It requires TP2 × PCP2 and PP = DP = DCP = 1, with no prefix caching, no KV transfer and no speculation. It is not in 0.32 and not CUDA.

### 1.2 SGLang (docs as of December 2026)

**Prefill CP** ([prefill_cp](https://lmsysorg.mintlify.app/docs/advanced_features/prefill_cp.md); roadmap [#21788](https://github.com/sgl-project/sglang/issues/21788)):
- Flags: `--enable-prefill-cp --cp-strategy {zigzag,interleave} --attn-cp-size C`. The TP world = attn-DP × attn-CP × attn-TP, so CP adds no GPUs.
- **Zigzag** (2C blocks, all-gather of KV) runs on FA3 or `trtllm_mha`. FlashInfer CP (#33226) is Q4 work.
- **Interleave** is for DSA models (GLM-5, DeepSeek-V3.2, DeepSeek-V4). For DSA the doc says to keep attn-CP = TP.
- `--enable-dsa-cache-layer-split` is for prefill-only P/D workers (Mooncake).
- No CP group spans nodes; "each DSA attention CP group must stay within one node".
- The LMSYS chunked-pipeline post ([2026-01-15](https://lmsys.org/blog/2026-01-15-chunked-pipeline)) argues for PP over CP across nodes, because of CP's per-layer all-gather.

**Decode CP** ([dcp](https://docs.sglang.io/docs/advanced_features/dcp.md)):
- `--dcp-size`, comm backends `ag_rs | a2a | fi_a2a`.
- Absorbed-MLA models only: DeepSeek-V3.1, Kimi-K3 (MLA layers), GLM-5.x DSA on SM100. GQA DCP is not documented.
- P/D needs equal DCP sizes, or DCP1 → DCP.

### 1.3 TensorRT-LLM and Dynamo

**TensorRT-LLM:**
- `CpType` = {ULYSSES, RING, HELIX} (`tensorrt_llm/mapping.py`).
- The PyTorch backend, the only backend left, accepts **HELIX only** (`TorchLlmArgs.validate_cp_type_with_context_parallelism`).
- [Helix](https://nvidia.github.io/TensorRT-LLM/latest/features/helix.html):
  - decode-only KV sharding, with one all-to-all of partial outputs + LSE per layer;
  - CP ranks are reused as TP/EP for the FFN;
  - shipped around 1.2, on Blackwell, for MLA (the blog also claims GQA [U]).
- Prefill/context CP for LLMs is not shipped.
- Helix figures ([arXiv 2507.07120](https://arxiv.org/abs/2507.07120): up to 1.5× lower token-to-token latency and 32× larger batch) are simulated on GB200 NVL72.

**Dynamo:**
- It passes `prefill_context_parallel_size` / `decode_context_parallel_size` through to vLLM workers (`components/src/dynamo/vllm/handlers.py`).
- Its AIC profiler sweeps cp and dcp.
- Recipes:
  - SGLang prefill CP for GLM-5.3 on H200 (`recipes/glm-5.3/sglang/disagg-h200-agentic`);
  - vLLM DCP for Kimi-K3 / K3.1 on GB300 / B200.

### 1.4 Corrections to v1

1. "DCP is a later axis that only matters when TP > KV heads, n/a for small instances." **Wrong in emphasis.** MLA models duplicate their whole latent KV on every TP rank, so DCP is the main long-context capacity lever for MLA on p5-class nodes. For GQA it needs TP > H, which on ≤ 8-GPU instances means H ≤ 4 (Qwen3-235B: 4).
2. "vLLM PCP … priced with the SGLang AllGather proxy (Path V)." **Superseded.** The mechanism is confirmed (zigzag + KV all-gather), but rev. 2's patch A2 priced the wrong AIC graph. rev. 3 withdraws it in favour of A2′ (§10.2).
3. "SGLang P/D prefill pool with decode on vLLM." **Dropped.** No shipped stack transfers KV between different engines.
4. "OQ 2, the SGLang ↔ AIC mapping." **Answered.** AIC refuses SGLang CP unless attention `tp_size = 1` and `attention_dp_size = 1` (`aisim_core/sdk/models/__init__.py`, `get_model`). So `--tp N --attn-cp-size N` maps to AIC (tp = 1, cp = N), with MoE width N.
5. "OQ 4, vLLM PCP for DeepSeek-V4." **Answered: no CP of any kind in 0.32.**

### 1.5 Published reference points (reference only; acceptance criteria are in §8)

| Source | Setup | Figures |
|---|---|---|
| vLLM [#56157](https://github.com/vllm-project/vllm/pull/56157) | GLM-5.3 NVFP4, 4× GB200 | 32k-in TTFT: TP4 5512 ms, PCP4 3278 ms (1.68×), PCP4+DCP4 3327 ms. Decode 1-in/1024-out: TP4 3413 tok/s, DCP4 2237 tok/s (**0.66×**) |
| vLLM [#24864](https://github.com/vllm-project/vllm/pull/24864) | Qwen3-235B-A22B, TP8 DCP2 | KV cache 1,723,584 tokens (×2 vs DCP1); 6.57× concurrency at 262k |
| vLLM #23734 | DeepSeek-R1-class MLA, DCP up to 8 | KV token budget × dcp (capacity identity) |
| Meta [arXiv 2411.01783](https://arxiv.org/abs/2411.01783) | Llama-3 405B, ring CP (pass-KV/pass-Q), up to 16 nodes × 8 H100, RDMA and TCP | 1M-token prefill in 77 s (93% parallel efficiency, 63% FLOPS utilization); 128k in 3.8 s; "RDMA and TCP both show similar scalability" (research system; ring, not all-gather) |
| Llama 3 ([arXiv 2407.21783](https://arxiv.org/abs/2407.21783) §3.3.2) | training CP | all-gather KV chosen because GQA KV is small; 2×CP load-balanced chunks |

---

## 2. Scope for SpotLab

Hardware in the AWS catalog (`providers/aws.toml`):
- **Priced:** p5 (H100 80 GB), p5en (H200 141 GB), g6e (L40S, PCIe) and g7e (RTX PRO 6000, PCIe).
- **p5e** (H200) has **no on-demand price**, so `CatalogPricing::check_priced` rejects it (aws.toml:43-44). H200 runs use p5en.
- B200 is reference-only.

| Model | Attention | vLLM 0.32 DCP | vLLM 0.32 PCP | AIC | Slice-1 status |
|---|---|---|---|---|---|
| Llama-3.1-8B/70B | GQA, H = 8 | no: needs TP > 8 | no | — | excluded |
| gpt-oss-120b | GQA + sinks, H = 8 | no: TP > 8 | no | `gpt`: no dcp | excluded |
| Qwen3.5-27B(-1M) | hybrid GDN + GQA | no: Mamba groups | no | `qwen35`: neither | excluded |
| DeepSeek-V4-Flash | CSA/HCA sparse | **no** | **no** | cp sglang only | excluded |
| **Qwen3-235B-A22B-Instruct-2507-FP8** (new) | GQA, H = 4, 64 q heads, 94 layers | TP8 → **DCP2** | no | `moe`: dcp vllm ✓ | **slice 1, primary**: p5, p5en; g6e.48xl as a feasibility boundary (§7) |
| **Kimi-K2.5** (registry candidate) | MLA (+ vision tower) | TP8 → DCP ∈ {2, 4, 8} (FlashMLA, SM90) | gated (multimodal, §10.2) | `deepseek` / KIMIK25: dcp vllm ✓ | **slice 1, conditional** on G-KIMI (§7): INT4 quantization coverage in AIC, shard-memory proof, pinned launch |

**The >262k tail.** Neither DeepSeek-V4-Flash nor Qwen3.5-1M has vLLM 0.32 CP. CP experiments are therefore at 262k-class context, and the AgentX tail above 262k is served only by non-CP models. Results carry that label.

---

## 3. Block geometry (C1)

Three quantities per role. They are distinct and none is "16":

| Quantity | vLLM 0.32 source | Slice-1 rule |
|---|---|---|
| **Physical kernel block** `B_phys` | Chosen by the attention backend: FlashMLA `get_supported_kernel_block_sizes() → [64]` (`v1/attention/backends/mla/flashmla.py:58`); FlashAttention GQA default 16 | Taken from the **support-matrix row** (§6), never a global constant. Qwen3-235B / FlashAttention: 16. Kimi / FlashMLA: 64 |
| **Scheduler allocation span** `B_sched` | Single-group models: `cache_config.block_size × dcp` (`v1/core/kv_cache_utils.py:804-831`). Each manager allocates in `kv_cache_spec.block_size × dcp_world_size` (`v1/core/single_type_kv_cache_manager.py:106-108`). One logical block = one physical block on **each** DCP rank | IL `block_size = B_phys · dcp` |
| **Hash granularity** `B_hash` | Equal to `B_sched` for a single group; a different `prefix_match_unit` is rejected (kv_cache_utils.py:832-845) | IL hashes at `B_sched`. Schemas §1.4 lowering accepts any integer ratio: Qwen (`B_phys` 16) has spans of **16 at DCP1 and 32 at DCP2**, both divisors of AgentX's 64 and Mooncake's 512. Kimi (`B_phys` 64) has 64·d, up to 512 at DCP8 |
| **Transfer mapping** | NIXL sets the interleave to `block_size` and maps per-rank physical blocks | **Not used in slice 1:** no P/D, migration disabled (§5) |

**Consequences:**
- **Interleave.** Aggregated DCP keeps vLLM's default `cp_kv_cache_interleave_size = 1`, so token i lives on rank i mod d.
- **Prefix hits.** They land on `B_sched` boundaries. At Kimi DCP8 that is 512 tokens, which coarsens prefix hits relative to DCP1 (64). This is a real effect of the engine and is reported (§12, sensitivity S-2).
- **Existing MLA rows.** SpotLab's current vLLM block size of 16 is wrong for FlashMLA models even at DCP1. The physical block becomes per-row data **only for new rows**, so existing models and goldens keep 16 (§9.5).
- **Aggregated scope.** In an aggregated deployment `B_sched` is per-candidate, so the driver's equal-block check across roles (`spotlab/src/driver/build/mod.rs:280`) is not triggered. P/D DCP is slice 2 (§10.1).

---

## 4. Timing for slice 1 (M3)

### 4.1 What AIC emits for a vLLM DCP decode attention layer (`sdk/models/base.py:395-458`)

Notation per layer, for B decode rows: h = local query heads (n_q / TP), d = dcp, q_dim and v_dim (GQA: head_dim, head_dim; MLA absorbed: 576, 512).

| Op | Buffer (whole-buffer NCCL key) | Dtype as AIC emits it | vLLM 0.32 (`v1/attention/ops/dcp.py`) |
|---|---|---|---|
| `q_all_gather` | B·h·d·q_dim | `comm_quant_mode` (half), or FP8 if `fmha_quant_mode` is FP8 | query gather before attention |
| attention kernel | h·d query heads over this rank's stripe (`dcp_geometry`, `operators/attention.rs:486-560`) | KV dtype | per-rank attention returning LSE |
| `lse_all_gather` | B·h·d² × 2 half-elements (FP32 LSE as two half slots) | half | `cp_lse_ag_out_rs`: LSE all-gather |
| `lse_correct` (elementwise) | B·h·d·v_dim | — | `correct_attn_out` |
| `out_reduce_scatter` | B·h·d·v_dim | **half** (the comm dtype; rev. 2's "FP32 reduce-scatter" was wrong) | reduce-scatter of the corrected output |

- **Rule for slice 1:** pin these dtypes in the audit fixtures (WP S1-T). If vLLM's reduce-scatter dtype differs from AIC's half, the audit records the delta and the result is labeled. AIC is not patched in slice 1.
- **`a2a` is unavailable in slice 1.** `dcp_comm` reaches the compiled op graph only through `rust_engine_step.py:2062`. SpotLab's compile path does not pass it, and backend support for `a2a` on FlashAttention GQA is not established. The driver and planner refuse `dcp_comm ≠ "ag_rs"`.

### 4.2 Slowest rank: exact active-DCP decode encoding (C1)

**Ground truth (interleave 1).**
- Token i of a request lives on DCP rank i mod d, so rank 0 holds ⌈k_i/d⌉ tokens of *every* request at once.
- The slowest rank reads **S = Σ_i ⌈k_i/d⌉** KV tokens per layer. Here k_i is the context including the current token, as IL's `decode_contexts` records it.

**Why the pinned path cannot reproduce it.**
- SpotLab's encoder (`AisimPricer::encode`, `spotlab/src/pricer.rs`, decode Operations branch) emits `rows × ⌊Σk_i / B⌋`.
- AIC's `ForwardPassMetrics.scheduled_requests` carries only aggregates. The runtime derives one per-request KV from them (`perfmodel/engine/runtime.rs`, e.g. the mix-step `kv_per_req`), and the decode attention op applies `div_ceil(dcp)` to that mean (`operators/attention.rs`, `dcp_geometry`).
- Example, d = 2: `[2, 4]` needs S = 1 + 2 = 3 while `[3, 3]` needs S = 4, yet both reach AIC as 2 rows at mean 3, i.e. ⌈3/2⌉ = 2 each = 4.
- V-INT cannot catch this, because both callers share the error.

**Active-DCP encoding (dcp > 1 only; WP S1-DP).**
1. From the rank batch's `decode_contexts`, compute S = Σ⌈k_i/d⌉ and B = number of decode requests. Let t = ⌊S/B⌋ and f = S/B − t.
2. Build two queries identical to today's except the decode KV, encoding the per-request mean as **d·t** and **d·(t+1)**. AIC's `div_ceil(d·t, d) = t` exactly, so each query prices B rows at local KV t or t + 1.
3. Step time = (1 − f)·T(t) + f·T(t+1).
   - The total slowest-rank KV read equals S exactly.
   - The only residual is the uniform-batch kernel representation, which DCP1 already has (it prices at the integer mean context).
   - Linear interpolation in local KV matches AIC's own linear table interpolation when t and t + 1 fall in one grid cell. The audit records cells where they do not.
4. If f = 0, one query.
5. Mixed passes: the decode part is encoded the same way; the prefill aggregates are unchanged.

**What stays as it is.**
- KV-independent decode ops (the Q all-gather, LSE all-gather, reduce-scatter, elementwise) see the same B·v rows in both queries, so they are not distorted.
- **DCP1 is untouched:** the branch is taken only when the role's bound tuple has dcp > 1. The DCP1 `encode` and its outputs stay byte-identical (unit test plus goldens).

**Tests (S1-DP), through the real `AisimPricer` and a compiled DCP2 Qwen spec:**
- `[2,4]` vs `[3,3]` (and a long-context analogue, e.g. `[2049, 4095]` vs `[3072, 3072]`) give distinct times that equal the interpolation formula to 1e-12.
- S equals the slowest-rank count from a brute-force token→rank map, for random batches.
- f = 0 makes exactly one engine call.
- Mixed decode + prefill.
- A spec-decode width v > 1 is refused while dcp > 1 (speculation is off in slice 1, §7).

### 4.3 Warm prefill under GQA DCP: patch A3 is required (M1)

**vLLM 0.32 FlashAttention** (`FlashAttentionImpl._forward_with_dcp`, `v1/attention/backends/flash_attn.py`, from :1463), whenever the pass has DCP context (`max_dcp_context_kv_len > 0`), which includes every warm prefill and every decode:

1. All-gather Q across the DCP group along heads (`get_dcp_group().all_gather(query, dim=1)`).
2. **Non-causal** varlen attention of the gathered heads over the **rank-local** cached stripe (`seqused_k = dcp_context_kv_lens`, local lengths from `get_dcp_local_seq_lens`), returning LSE (≈:1586). There is an FA2 split path (`run_split_fa2_dcp_context_attention`).
3. `self.dcp_combine`: `cp_lse_ag_out_rs` (`ag_rs`) merges the partial outputs over the group (≈:1600).
4. **Causal** attention of the local heads over the pass's new tokens, returning LSE.
5. `merge_attn_states` of the context and new-token partials (≈:1631).

**AIC at the pin** prices a warm GQA prefill as full-prefix attention plus `dcp_context_gather`, an all-gather of the cached KV stripes (`operators/attention.rs`, `ContextAttention` DCP fields). Different work, different collectives, and no merge.

- Rev. 3's 2% gather-share trigger does not bound the error: the attention shape changes and the merge is omitted. It is withdrawn.
- **A3 is required for any slice-1 result on a GQA tuple** (Qwen3-235B).

**Patch A3** (AIC Python/Rust; pinned as `patches/aisim-A3.patch`; vllm backend, GQA model classes `llama` and `moe`, dcp > 1 only). For a prefill row with cached prefix P > 0 it emits:
- a Q all-gather (T new tokens × h·d heads × head_dim, comm dtype);
- context attention, priced from the **decode/generation or context table at (h·d heads, query length T, KV ⌈P/d⌉ non-causal)**. Which table serves non-causal T × ⌈P/d⌉ is decided in A3 from the data available; if none matches, the op is flagged extrapolated;
- the `ag_rs` collectives at T rows (LSE all-gather, correct, reduce-scatter);
- causal new-token attention (h heads, T × T, prefix 0);
- a `merge_attn_states` elementwise op over T × h × head_dim.

It drops `dcp_context_gather` for these rows. Cold prefills (P = 0) are unchanged.

**A3 tests** (emitted-op and through `AisimPricer`):
- the exact op list and dtypes for warm, cold and mixed decode + warm-prefill passes;
- the final merge is present;
- the number of collectives per layer;
- P not divisible by d (local lengths from the same rule as `get_dcp_local_seq_lens`);
- DCP1 specs byte-identical.

**Acceptance.** A3 merges only after its emitted-op test and the V-SHARE coverage report pass. Rv1 (integrated acceptance) depends on A3 and on S1-T's timing acceptance (§11.1). MLA tuples keep AIC's gather path, which matches vLLM's MLA `kv_gather`; S1-T confirms it in the MLA emitted-op audit.

### 4.4 Measured, fallback and extrapolated shares

- S1-K/S1-T record, per op and per **actual lookup shape** (decode batch × ⌈k/d⌉ stripe, h·d heads, warm prefill T × P including P > 16k, NCCL buffer sizes), whether the value came from silicon inside the grid, a silicon fallback lane, or extrapolation.
- `measured_frac` is computed from these shapes, not from the DCP1 shapes.
- **Known limits:** prefill silicon ends at 16,384 tokens and decode at KV 65,535 with batch ≤ 8 (arch §12.5).
  - DCP moves the per-rank decode KV toward the grid. Batch extrapolation is unchanged.
  - Gathered query heads h·d may lie outside the measured head counts. That is reported per tuple.

**Label.** `timing_label = "dcp_composed"`. Every op is a table lookup or an NCCL-table lookup, and the composition is a re-indexing of the kernel's actual work. The integration check (V-INT: SpotLab pricer vs direct AIC) establishes only parity, not accuracy.

---

## 5. Capacity, wire bytes and weights (M5)

**Capacity, in integer physical blocks on the tightest rank** (WP S1-P / S1-K):

```
free_r   = HBM · util − weights_r − workspace − activations_r        for each rank r (EP-aware weights_r)
blocks_r = ⌊ free_r / (B_phys · L · kv_bytes_per_token_per_rank) ⌋
kv_blocks (IL, in B_sched units) = min_r blocks_r                    one B_sched block uses one physical block per DCP rank
tokens per replica = kv_blocks · B_phys · d
```

- `kv_bytes_per_token_per_rank`:
  - GQA: **max(1, H // TP)** KV heads per rank (vLLM's per-rank KV-head count, `ModelConfig.get_num_kv_heads`), independent of d. DCP changes *which tokens* a rank stores, not its head count. Qwen TP8, H = 4: one KV head per rank at DCP1 and DCP2, i.e. 2 · 128 · 2 B = 512 B per token per layer (BF16 KV).
  - MLA: the full latent (576 · 2 B) per stored token.
- `weights_r` and `workspace` come from AIC `estimate_num_gpu_blocks` diagnostics where available (the current coverage path, `tools/coverage/coverage.py:363-372`), extended to dcp. Otherwise the explicit estimate and its source are recorded.
- The driver then sets `kv_cache_capacity = kv_capacity_bytes(model, kv_blocks, B_sched)` (`driver/build/hardware.rs:9`). This is logical bytes, consistent with IL's per-token model bytes.
- **No IL patch is needed:** IL's aggregate-memory check holds: the logical KV of a replica (`kv_blocks · B_sched` tokens × full per-token bytes) never exceeds the sum of the TP ranks' physical KV (TP · `kv_blocks` · B_phys tokens × per-rank bytes), because d ≤ TP / (number of TP ranks replicating each KV head). This is asserted by a test in S1-R.
- The "×d" token gain is therefore a consequence of fixed free memory, not an assumption. rev. 2's worked numbers are withdrawn until S1-K produces them.

**Wire bytes.** Not used in slice 1:
- There is no P/D.
- **Decode migration (patch 8) is disabled for every shape with dcp > 1.** `sequence_transfer_bytes` prices content blocks, but without a rank map, destination reuse rules and a shipped transfer path for DCP layouts it cannot establish wire bytes. vLLM ships no live migration, and NIXL rejects GQA DCP > 1.
- Policies needing `rec:` flows (`migrate_all`, hybrids) are statically dropped for CP shapes. Recovery is recompute/replay.

**Weights.**
- DCP adds no GPUs and no weight copies, so the weight-load path is unchanged.
- PCP weight accounting, including the C² double-count hazard, is in §10.2.

---

## 6. Support matrix: `tools/planner/cp_support.toml` (M4, M9)

A **versioned, fail-closed list of runnable tuples**, read by both the planner and the driver:

```toml
schema = "cp_support.v1"
engine = "vllm"
engine_version = "0.32.0"           # must equal the experiment's backend_version, else every CP shape is infeasible

[[tuple]]
id = "qwen3-235b-2507-fp8.h100.tp8.dcp2"
checkpoint = "Qwen/Qwen3-235B-A22B-Instruct-2507-FP8"
checkpoint_revision = "<hf commit sha>"
precision = "fp8"
gpu = "h100_sxm"
instance_types = ["p5.48xlarge"]
tp = 8
ep = 8
dcp = 2
pcp = 1
role = "aggregated"
backend = "FLASH_ATTN"
b_phys = 16
kv_dtype = "bfloat16"
runner = "v1"
connector = "none"
interleave = 1
dcp_comm = "ag_rs"
prefix_caching = true
patches = ["A1", "A3"]                 # AIC patches the timing artifact must have been compiled with
launch = { status = "none", log_sha256 = "", date = "" }   # M1 evidence, per tuple
status = "source_checked"           # source_checked | launch_verified | excluded
evidence = ["https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/config/model.py#L1565-L1593", "..."]
```

- **Fail closed.** A CP shape is feasible only if a tuple matches **every** key: checkpoint, checkpoint_revision, precision, gpu, instance type, tp, ep, dcp, pcp, role, backend, b_phys, kv_dtype, runner, connector, interleave, dcp_comm, prefix_caching, patches. An unknown key, schema or version raises. A row with `status = "excluded"` never matches.
- **Status gates.**
  - `source_checked`: every vLLM validator in §1.1 passes on paper, and the backend vLLM's selector would choose is documented. Allowed for non-headline (sensitivity) results only.
  - `launch_verified`: a pinned launch log for **that exact tuple**, from M1 (its sha256 is in `launch`). Required for headline. Evidence does not transfer between tuples: a p5 launch does not promote the p5en row.
  - `excluded`: kept with its reason, e.g. g7e/SM120, `b12x` has no DCP.
- **Backend flags** (`supports_dcp`) are necessary, not sufficient. Each row names the selected backend for the exact GPU, block size, dtype, checkpoint, runner and connector.
- **Parity.** The planner (Python) and driver (Rust) both load the file. A CLI test plans a CP candidate, runs `spotlab-run --check` on it, and mutates each key to confirm both sides refuse the same set.
- **Slice-1 rows:**
  - Qwen3-235B-2507-FP8 TP8 DCP{1,2} on h100_sxm and h200_sxm (p5, p5en);
  - Qwen3-235B on l40s (g6e.48xl), as a feasibility row (§7);
  - Kimi-K2.5 TP8 DCP{2,4,8} on h200_sxm, `excluded` until G-KIMI;
  - g7e/SM120: `excluded`.

---

## 7. Search and feasibility (slice 1)

- **Shape** gains `dcp` on the **aggregated role only**.
- `dcp ∈ {1} ∪ {d | d divides TP, the GQA rules (TP > H, d ≤ TP/H, (n_q/H) mod d = 0) or MLA (d ≤ TP), and an exact cp_support tuple}`.
- `dp_attention = false`. No speculation with dcp > 1 in slice 1: MTP-with-CP interleave rules (`supports_mtp_with_cp_non_trivial_interleave_size`) are left for a later row.
- Static drops for dcp > 1: `migrate_*` policies (§5).
- **AWS feasibility gates** (planner reasons, with integer-block capacity from §5):
  - **p5 and p5en:** Qwen3-235B FP8 TP8 fits at DCP1 and DCP2. These are the matched cells.
  - **g6e.48xl (8 × L40S, 44 GiB):** marginal. With ≈ 29 GB weights and ≈ 3 GB workspace per rank, 0.9 · 44 GiB leaves ≈ 10.5 GB per rank for KV. That is **below** the ≈ 12.6 GB a 262k BF16-KV sequence needs at DCP1 (reviewer's arithmetic; S1-K recomputes it from AIC diagnostics).
    - The shape is feasible only where one maximal unit fits.
    - So g6e is a **feasibility-boundary** experiment (DCP2 admits contexts DCP1 cannot), not a matched latency comparison. It is labeled.
  - **p5e:** unpriced, rejected.
  - **Kimi-K2.5 on p5en:** gated by G-KIMI:
    - (i) AIC coverage at the checkpoint's actual quantization (INT4 experts);
    - (ii) a shard-memory proof (tightest rank incl. vision tower);
    - (iii) a pinned launch at TP8 DCPd.
- **Admissible workload.**
  - Every DCP comparison uses the same checkpoint, precision and admissible request set.
  - A request is admissible iff prompt + max output tokens ≤ `max_model_len` and fits one replica at the **smallest** dcp in the comparison.
  - Exclusions are reported per cell.

---

## 8. Validation (M6)

Each check names its owner WP and acceptance criterion. None can pass a wrong mechanism on its own.

| # | Check | What it can and cannot establish | Owner | Accept |
|---|---|---|---|---|
| V-INT | SpotLab `AisimPricer` on a dcp spec vs a direct AIC `forward_pass_time_ms` on the same metrics | integration parity only | S1-R | bit-identical |
| V-OPS | **Emitted-op audit:** compile each slice-1 tuple; assert the op list, per-layer counts (3 collectives + 1 elementwise per attention layer for `ag_rs`), buffer sizes and dtypes (§4.1), head and stripe geometry, and Σ⌈k_i/d⌉ (§4.2), against an expectation derived from the cited vLLM source | structure only | S1-T | exact |
| V-SHARE | Measured/fallback/extrapolated shares at actual lookup shapes; including A3's context-attention lookup (§4.3) | coverage honesty | S1-T | reported per tuple; extrapolated or fallback ops at the A3 lookup shapes are labeled, and Rv1 needs the report |
| V-CAP | **Blocks vs blocks.** The launch's `cache_config.num_gpu_blocks` (pool blocks = per-rank physical blocks = one `B_sched` block each) vs SpotLab `kv_blocks`, at the **exact** tuple and `gpu_memory_utilization`. The logged "KV cache size: N tokens" (`update_kv_cache_capacity`, `v1/core/kv_cache_utils.py` ≈:2328) is *derived* (`max_concurrency × max_model_len`), so it is compared only by recomputing that formula from `kv_blocks`, never by dividing tokens by a block size | capacity at that tuple only. #24864's 1,723,584 tokens is a reference point, not a criterion | S1-F | blocks ±5%; recomputed token figure exact given the blocks |
| **M1** | **Measured vLLM 0.32.0 session, per tuple** (owner decision; p5 first, about 2–3 h; p5en needs its own session): Qwen3-235B-2507-FP8 TP8, DCP1 vs DCP2 on the **shared grid** below | **the headline gate, for the measured tuple pair only** | S1-F | on every shared-grid cell: timing within ±15% median / ±25% p90, and the DCP2/DCP1 ratio's direction correct with magnitude within ±15% |

**M1 shared grid** (generated by S1-F from S1-K's integer capacity *before* the session, and checked into the evidence):
- Candidate cells: decode KV k ∈ {1k, 32k, 128k, 250k} × batch b ∈ {1, 2, 4, 8, 16, 32}.
- A cell is **shared** iff it is feasible for **both** tuples of the pair:
  - b · ⌈(k + headroom)/B_sched⌉ ≤ `kv_blocks` of each tuple;
  - b ≤ the configured `max_num_seqs`;
  - k + headroom ≤ `max_model_len`.
- Only shared cells enter timing acceptance and ratios.
- Cells feasible for DCP2 only are recorded as **capacity results** (they test admission, not timing), as is each tuple's maximum feasible batch per k. Unmatched maxima are never compared as a timing ratio.
- Infeasible cells are listed with their reason.
- [approx] On p5 with ≈ 40 GB of KV per rank (≈ 0.83 M tokens at DCP1, ≈ 1.66 M at DCP2), at k = 250k the shared batches are about {1, 2, 3}. Batch 32 at 250k would need about 385 GB per rank (DCP1) and is infeasible for both.
- Prefill cells: cold T ∈ {2k, 16k, 64k}; warm T ∈ {2k, 16k} with P ∈ {32k, 128k}; mixed passes of one warm prefill plus b decodes at the shared b. All are run with a fixed batch composition via a benchmark script that pins the scheduler (`max_num_seqs`, chunk size).
- **Logs:** `num_gpu_blocks`, the KV-size line, the selected attention backend line and the full engine args (hashed into `launch.log_sha256`).

**Promotion is per tuple.** `launch_verified` is set for a row only by its own launch log, and headline eligibility needs its pair's timing acceptance on the shared grid. A tuple pair without a passing M1 stays sensitivity-only.

- **Reference only, not criteria:**
  - vLLM #56157: GLM-5.3 NVFP4 sparse MLA on GB200, a different layout. Its decode ratio is from a 1-in / 1024-out benchmark, not a single KV-length-1 step.
  - Meta 2411.01783: ring CP, not all-gather.
- **Without M1, slice-1 results are sensitivity-only**, labeled `dcp_composed, unmeasured`.

---

## 9. Contracts (slice 1)

### 9.1 run.v2 `[candidate.aggregated]`

```toml
dcp = 2            # optional; absent = 1. Aggregated role only in slice 1 (prefill/decode roles: refused)
```

- `RoleConfig.dcp: Option<u32>`; `dcp_comm` is not accepted in slice 1.
- The planner writes `dcp` **only when > 1**.
- `[engine.aggregated]` gains:
  - `b_phys` (only when it differs from the existing 16);
  - `cp_tuple = "<cp_support id>"` (for every candidate of a declared CP axis, DCP1 included; absent otherwise).

### 9.2 experiment.v3 `[search.aggregated]`

- `dcp = [1, 2]` or `"legal"` (every d with an exact tuple). Absent means [1].
- `dcp` under `[search.prefill]` or `[search.decode]` is refused in slice 1.

### 9.3 Timing-artifact binding (M9, round-2 M2)

**CP requires AISim.** Any role with a `cp_tuple` must have `[engine.<role>] spec` and `systems`; the roofline path (`load_pricers` returning `"roofline"`, `driver/build/engine.rs`) is refused for it.

**Sidecar fields** (`<spec>.bin.json`, written by S1-K):

| Field | Meaning |
|---|---|
| `bin_sha256` | Digest of the exact `.bin` bytes |
| `checkpoint`, `checkpoint_revision` | Model checkpoint and its revision |
| `gpu` | GPU |
| `precision` (effective GEMM quant), `kv_dtype`, `fmha_dtype` | Effective dtypes |
| `backend`, `backend_version` | Engine backend |
| `tp`, `ep`, `dcp`, `pcp`, `dcp_comm`, `b_phys`, `interleave` | Parallelism and layout |
| `aisim_commit`, `aisim_data_rev`, `aisim_patches` | Predictor provenance |
| `cp_tuple` | `cp_support` id |

**At load,** `spotlab-run`:
1. hashes the `.bin` it loads and compares it with `bin_sha256`;
2. compares every sidecar field with the resolved tuple and the role config;
3. fails before building the engine on any mismatch, missing file or missing field, naming the field.

**Negative tests (S1-R):**
- **Swapped bytes:** a DCP1 `.bin` copied under the DCP2 filename with the DCP2 sidecar → digest mismatch.
- **Missing artifacts:** a missing `.bin`, a missing sidecar, a missing `systems`.
- **Excluded row:** a `cp_tuple` naming an `excluded` row.
- **Key mutation:** each tuple key mutated in turn, in `run.toml` and in the sidecar.
- **Roofline:** a CP role without a spec.

**DCP1 baseline inside a CP comparison.**
- When an experiment declares a CP axis, the planner binds **every** candidate of that axis, DCP1 included, to its own `cp_support` row (`dcp = 1`) and writes `cp_tuple` into its `[engine.<role>]`. That subjects the baseline to the same digest and tuple checks.
- Its compiled `.bin` is the legacy dcp = 1 spec (`dcp_size = None`), so its bytes and digest equal the legacy artifact's.
- Only the run config differs (the added `cp_tuple` key), so its `run_id` and `candidate_id` differ from a legacy run of the same shape. That is intended: they are a different experiment.
- Runs from specs with no CP axis carry no `cp_tuple` and keep every legacy byte (§9.4).

### 9.4 Identity contracts (exact)

| Artifact | Contract |
|---|---|
| The 13 golden run dirs (`spotlab/tests/golden.rs` core files; `commits`, `il_patches`, `relocated` volatile) | **byte-identical**; `tools/goldens/capture.sh --verify` in every Rust WP |
| Compiled specs for dcp = 1 tuples, through the real compiler entry point (`tools/coverage/coverage.py` compile path) | byte-identical; AIC `dcp_size` stays `None` (an explicit 1 selects different FPM cells) |
| `run.toml`, `candidate_id`, `run_id`, planner keys for specs with no CP axis | byte-identical (no `dcp`, no `cp_tuple`). Inside a declared CP axis the DCP1 baseline carries `cp_tuple` and gets new ids by design (§9.3) |
| `shapes.parquet`, `candidates.parquet` for specs declaring no CP axis | byte-identical: the `<role>_dcp`, `<role>_cp_tuple`, `<role>_timing_label` columns are emitted **only** when a CP axis is declared |
| `spec_hash` | raw-file hash, unchanged for untouched files. An edited spec with explicit default CP keys gets a new hash (documented, by design) |
| `sizing.json` pins | invalidated by any new binary or commit **by design**; re-run `size` |
| `env_id` | unchanged (CP is not in environment/lifecycle/network/provider) |
| outputs.v1 (schemas §6.7) | **no change**: no parallelism columns; worker ids stay replica leaders |
| `manifest.json` | `cp = {role: {dcp, cp_tuple, b_phys, b_sched, timing_label}}` only when some role has dcp > 1 |

### 9.5 Existing rows

- `b_phys` is per support row. Existing models keep `block_size = 16`, so no golden or plan changes.
- The known FlashMLA-block inaccuracy for MLA models at DCP1 is recorded in §13 OQ 8, not silently fixed.

---

## 10. Later slices (designed, gated)

### 10.1 Slice 2: P/D DCP (MLA decode role)

- **Why it is not in slice 1 (C1).** Prefill DCP1 and decode DCPd have different `B_sched` (64 vs 64·d for FlashMLA). The driver rejects unequal role block sizes, and the workload is lowered at one block size. Setting both roles to 64·d would change prefill allocation and prefix-cache behaviour.
- **Design.**
  - Per-role `B_sched`.
  - Workload hashes lowered at the GCD (the prefill span), with decode-side hash lookups merged per schemas §1.4's `b_kv = k·b_in` rule.
  - The hand-off remaps blocks by token range.
  - **Legal layouts only.** The pinned NIXL validator (`VllmConfig` KV-transfer checks, `vllm/config/vllm.py`; connector guards in `nixl/connector.py`) requires MLA decode DCP to be 1 or the full transfer width `max(TP, PCP)`. At TP8, the legal decode layout is **DCP8**; rev. 3's TP8/DCP2 example is not launchable.
  - NIXL mapping: interleave = `block_size` B. The prefill side (DCP1, latent replicated on each TP rank) sends each block to the destination rank owning it.
  - Wire bytes are computed from that rank map. At TP8/DCP8 each logical block is written once, to exactly one destination rank, so there is one destination copy of the logical sequence.
  - **Busiest stripe under interleave B** (k tokens; q = ⌊k/B⌋ full blocks, r = k mod B; block j goes to rank j mod d):
    - busiest = B·(⌊q/d⌋ + 1) if q mod d > 0;
    - busiest = B·⌊q/d⌋ + r otherwise.
    - Check: k = 2B + 1, d = 2 gives q = 2, r = 1, so B + 1. Rev. 3's ⌈⌈k/B⌉/d⌉·B = 2B was padded capacity, not tokens.
- **Gate G-PD.** An end-to-end unequal-layout test, run at the confirm review of slice 2:
  - a P/D run, prefill TP8/DCP1 → decode TP8/DCP8 (MLA, FlashMLA `B_phys` 64, so decode `B_sched` 512), with a cached prefix and a partial final block (including the k = 2B + 1 tail case);
  - asserting prefix hits, allocation, hand-off bytes and decode KV per rank against a hand-computed vLLM-semantics expectation.
- **WPs (sizes):**
  - S2-B, per-role block geometry and the hand-off remap (Rust IL + driver): **L**;
  - S2-N, rank-map wire bytes (Rust): **M**;
  - S2-E, the G-PD test: **M**;
  - S2-C, cp_support NIXL rows plus a pinned launch with `NixlConnector`: **S + compute**.

### 10.2 Slice 3: PCP (vLLM MRV2, P/D prefill role, MLA): designed, not built

**Why rev. 2's A2 is withdrawn (C2).**
1. In AIC's DeepSeek builder the **vllm** branch emits `ContextAttention("context_attention", num_layers / attn_count_div, …)` **without `cp_size`** (`sdk/models/deepseek.py:671-680`). Enabling `cp_style = allgather` would price full-shape attention at a fractional layer count, not rank 0's zigzag chunks. Only the SGLang `ContextMLA` branch receives `cp_size`.
2. vLLM's PCP cache path gathers the **latent and RoPE tensors as separate collectives** (`v1/attention/ops/pcp.py:11-48`). One aggregate all-gather matches the bytes but misses a launch per layer.
3. vLLM **replicates** prefills too short to fill 2·PCP chunks, and all decodes (`pcp_manager.py:235+`). AIC sees only pass totals (`ForwardPassMetrics`), so a batch of short replicated prefills would get a fictitious T/C speedup.

**Redesign A2′: IL-side per-rank composition.**
- A `PcpPricer` reproduces `_iter_rank_chunks` per pass: 2·C chunks per eligible prefill, chunk sizes with vLLM's remainder rule, replication of short prefills, and padding.
- It builds one `RankBatch` per PCP rank (patch-2b `per_rank`). Each chunk is a request whose prefix = P + offset, so attention spans the gathered prefix exactly.
- Each rank is priced with a **cp = 1 vLLM spec** whose MoE layout matches vLLM's (EP over TP·PCP; this needs a spec compiled with `moe_ep = tp·pcp` and attention tp = TP: AIC `attn_width` must accept that, verified first).
- Per layer, it adds two NCCL all-gathers (latent, RoPE) at the pass's gathered token count, queried through AIC's NCCL op (a small A1-style accessor).
- Step = max over ranks + collectives.
- Rank 0 being the slowest is **not assumed**: the max is taken.

**Weights (M5).**
- Each PCP rank holds a full TP-sharded copy of the attention and dense weights. Experts are EP-sharded over TP·PCP, so expert residency per GPU is **1/PCP** of the TP-only layout.
- Weight-load bytes per replica = PCP × non-expert bytes + 1 × expert bytes.
- The driver's `resident_weight_bytes` (IL) and the fetch copies (`build/mod.rs:200-215`) must each be defined from this layout **once**: never resident × C *and* copies × C, which would charge C².
- The `download_then_deser` loader keeps one fetched copy per instance, with resident bytes deserialized separately. Both loaders and member replacement get tests.

**Gate G-PCP:**
1. A2′ emitted-op and per-rank tests: uneven chunks, replicated rows, padding, warm prefixes, collective count and dtype, MoE layout.
2. A pinned text-only MRV2 launch of the target checkpoint. Kimi-K2.5's checkpoint is multimodal, and MRV2 PCP rejects `supports_mm_inputs` (`pcp_manager.py:140-141`), so a text-only model registration (`--language-model-only` or equivalent at 0.32 [U]) must pass the guard. Text-only requests alone do not.
3. A cold / second-hit prefix-cache trace with MRV2 and the actual connector before PCP prefix caching is enabled.
4. The EP layout confirmed from the launch.
5. **Mixed-pass fidelity.** A2′ tests and the launch trace cover passes that mix decodes with partial prefills continuing across scheduler steps (chunked prefill under PCP). They check that the composition reproduces `_gather_prefill_cache_inputs`' gathers, including the **decode-update gathers** that occur when decode ownership is sharded (`pcp_shard_decode_requests`). A fixed two-gather-per-layer model based only on prefill rows is not accepted.

**Intra-instance PCP has no long-context MLA candidate on AWS** (§2), so slice 3 is useful only with slice 4.

**WPs (sizes, not scheduled):**
- A2′-pricer (Rust): **L**;
- A2′-spec (Py, MoE-layout spec + NCCL accessor patch): **M**;
- PCP weights (Rust driver): **M**;
- G-PCP launches: **S + compute**.

### 10.3 Slice 4: cross-instance PCP (behind PP replica groups) (M8)

- **Shared infrastructure with PP.** Same-AZ placement groups; any member's loss kills the replica; orphan billing; member replacement (pp.md §6.3). Tests include a second member loss during replacement and a kill while a producer hand-off is in flight.
- **Launch gate.** A pinned multi-node MRV2 + NIXL launch on EFA before the shape is declared supported. Executor rank names and a multi-node TP example establish neither PCP operation nor placement.
- **Placement-aware link model.**
  - The CP2 × TP8 layout has two PCP peers per TP lane, so **all eight lanes cross the node boundary**.
  - Link selection keys on the group's **node span**, never `collective_width > GPUs_per_node`: a width-2 group is not "local".
  - The eight concurrent lane all-gathers share the node's EFA rails (per-lane rate = node EFA / 8 unless rail-aligned).
  - Concurrent recovery flows (`wl:`, `rec:`, hand-offs) on the same NIC are approximated by the max-min share at pass start (pp.md §5.3).
- rev. 2's "≤ 1–2% communication" claim is **withdrawn** until this model includes short and warm chunks and the EP layout.

---

## 11. Work packages

Sizes: S ≤ 0.5 agent-day, M 0.5–1.5, L > 1.5. Each WP gets an adversarial review on a different model from its implementer. "→" means "depends on".

### 11.1 Slice 1: aggregated DCP

| WP | Lang | Content | Tests and acceptance | Size | Deps |
|---|---|---|---|---|---|
| **Rv0** | — | Confirm review of rev. 3 | — | S | — |
| **S1-M** | Py | Model definitions **first**: registry entries and IL TOMLs for Qwen3-235B-A22B-Instruct-2507-FP8 (and Kimi-K2.5 behind G-KIMI); per-token KV bytes per rank | KV-per-token cross-check vs AIC `kv_size_per_token_bytes` | S–M | Rv0 |
| **S1-C** | Py + Rust loader | `cp_support.toml` v1 (§6), Python and Rust loaders, fail-closed matching; slice-1 rows with evidence | CLI parity test (planner vs `spotlab-run --check`, key-mutation sweep); unknown key/schema/version refused | M | Rv0 |
| **S1-K** | Py | Coverage/compile of dcp specs via the real compiler entry; sidecar binding fields (§9.3); integer-block capacity from AIC diagnostics (§5); measured/fallback/extrapolated shares at the actual lookup shapes | dcp = 1 compiled-spec byte identity; capacity golden for each slice-1 tuple | M | S1-M, S1-C |
| **S1-T** | Py | Timing audit: V-OPS and V-SHARE fixtures (§4, §8) at the actual lookup shapes; dtype pins; MLA gather-path audit | exact op-list match; share report | M | S1-K |
| **S1-A3** | Py + Rust (AIC patch) | **Required** (§4.3): the GQA DCP warm-prefill mechanism of `_forward_with_dcp` | warm, cold and mixed emitted-op tests, final merge present, P mod d ≠ 0, DCP1 byte identity | M–L | S1-K |
| **S1-DP** | Rust (pricer) | **Required, critical path** (§4.2): active-DCP decode encoding (exact S, two-point interpolation) in `AisimPricer`, branch only for dcp > 1 | uneven-batch fixtures through the real pricer with a compiled DCP2 spec; brute-force rank-map S; one call when f = 0; mixed passes; DCP1 `encode` byte-identical | M | S1-K, S1-A3 (spec) |
| **S1-P** | Py | Planner: `dcp` axis (aggregated only), feasibility gates (§7), admissible-workload rule, static migration drop, conditional Parquet columns, keys omitted at default | v2/v3 specs without CP plan byte-identically; enumeration fixture; g6e boundary case | M | S1-C, S1-K |
| **S1-R** | Rust (driver) | `RoleConfig.dcp` (aggregated only; refuses dcp_comm); `B_phys`/`B_sched` from the tuple; `kv_cache_capacity` from `kv_blocks` at `B_sched`; CP requires an AISim spec; sidecar digest + full-tuple binding (§9.3); migration refusal for all four migrating policies (`migrate_all`, `jit_hybrid`, `admission_hybrid`, `oracle_admission`; `policy::migrates`); conditional `manifest.cp`; no IL patch (assert IL memory validate) | unit tests per rule; V-INT; §9.3 negative tests; **13 goldens `--verify`** | M | S1-C, S1-K, S1-DP |
| **S1-E** | Rust tests | End-to-end aggregated DCP2 runs: cached prefix + partial final block (prefix hits at `B_sched`); uneven decode batches end to end; kill/recompute accounting; matched-load fixture for the failure comparison (§12) | hand-computed expectations | S–M | S1-R, S1-P, S1-DP |
| **S1-F** | ops + Py | Shared-grid generation; M1 measured session per tuple (owner decision; p5 ~2–3 h, p5en separately); V-CAP; per-tuple promotion | §8 criteria | S + compute | S1-K |
| **Rv1** | — | Integrated acceptance: semantic-merge review **plus** the timing-acceptance record (S1-T audits, S1-A3 and S1-DP tests green; M1 per tuple if headline is claimed) | — | S | S1-E, S1-T, S1-A3, S1-DP |

- **Critical path:** Rv0 → (S1-M ∥ S1-C) → S1-K → S1-A3 → S1-DP → S1-R → S1-E → Rv1. S1-T and S1-P run in parallel beside S1-A3/S1-DP.
- **Re-estimate:** about **8–11 agent-days**, ≈ 4–5 calendar days in waves. A3 (M–L) and S1-DP (M) are now on the path, and S1-R grows with the §9.3 tests. This excludes M1 compute time.
- **May start now (no hold):** S1-M, the S1-C data file and evidence, S1-T source-derived op expectations, and the S1-F grid script.
- S1-F's session runs once S1-K exists.
- **Python:** S1-M, S1-C (Py), S1-K, S1-T, S1-P, S1-A3 (Python side). **Rust:** S1-C (loader), S1-A3 (AIC Rust op), S1-DP, S1-R, S1-E.

### 11.2 Later slices

- **Slice 2:** S2-B (L), S2-N (M), S2-E (M), S2-C (S + compute). Gate G-PD.
- **Slice 3:** A2′-pricer (L), A2′-spec (M), PCP weights (M), G-PCP launches (S + compute).
- **Slice 4:** R4 (L, with pp.md S2) and the link model (M). Behind PP.

---

## 12. Experiments (slice 1) (M7)

1. **E-DCP (sensitivity until M1, then headline-eligible).**
   - Qwen3-235B-2507-FP8 on p5 and p5en, DCP ∈ {1, 2}.
   - AgentX (closed loop) and Mooncake, × hazard × discount.
   - Same checkpoint, precision and admissible workload; output-token headroom reserved; context exclusions reported.
2. **Matched failure comparison.**
   - At matched offered load and matched fleet sizing (the same headroom label and N per cell), report per kill:
     - realized lost tokens (KV-resident and generated);
     - sequences interrupted;
     - recompute work (prefill tokens re-run);
     - utilization at kill time.
   - Higher capacity per replica implies only higher *potential* loss. The hypothesis (failure-aware choice favours lower d) is tested on realized loss, not asserted.
3. **E-DCP-g6e (feasibility boundary).** Which contexts DCP2 admits on g6e.48xl that DCP1 cannot, and at what cost. This is not a latency comparison.
4. **E-262k boundary.** CP models vs the non-CP long-context models; the >262k tail is labeled.
5. **Sensitivities:**
   - S-1: Kimi-K2.5 DCP ∈ {2, 4, 8} after G-KIMI.
   - S-2: prefix-hit loss from `B_sched` coarsening (computed from runs, not toggled; vLLM cannot hash finer for one group).

---

## 13. Open questions (defaults chosen; owner may override)

1. **M1 measured session (p5, ~2–3 h).** *Default:* request it; without it slice 1 is sensitivity-only.
2. **New models.** Qwen3-235B-2507-FP8 (slice 1); Kimi-K2.5 behind G-KIMI. *Default:* yes.
3. **DeepSeek-V4 CP.** It exists only in SGLang and on ROCm vLLM main. *Default:* not modeled; 1M-context runs are CP-free and labeled.
4. **PCP prefix caching on CUDA MRV2** [U]. *Default:* required evidence in G-PCP.
5. **PCP + DCP on sparse MLA.** *Default:* out until a DSA model enters the registry.
6. **SM120 (g7e) DCP.** *Default:* excluded.
7. **PCP stability.** Revert PR #49196 records a regression whose fix (#49294) merged, as the reviewer reported. *Default:* pin to the v0.32.0 tag and require the G-PCP smoke launch; nothing is inferred from PR state.
8. **FlashMLA block 64 for existing MLA models at DCP1.** *Default:* unchanged in slice 1 (golden stability); fix with the first MLA row, under its own label.

---

## Appendix A. Response to the Codex review of rev. 2 (4802ba2)

| Finding | Accepted? | Resolution |
|---|---|---|
| **C1** P/D DCP fails at the driver's equal-block check; FlashMLA block is 64, not 16 | **Yes** | §3 separates `B_phys` (backend, per support row; FlashMLA 64 at flashmla.py:58), `B_sched` = `B_hash` = `B_phys`·d (kv_cache_utils.py:804-831; single_type_kv_cache_manager.py:106-108) and the NIXL mapping. P/D DCP is explicitly **deferred** to slice 2 (§10.1), with the unequal-layout end-to-end test G-PD (cached prefix + partial final block) as its gate |
| **C2** A2 prices `ContextAttention` at num_layers/cp; separate latent/RoPE gathers; replicated short prefills get a fictitious speedup | **Yes** | A2 withdrawn. PCP is **designed, not built** (§10.2), with the three reasons cited (deepseek.py:671-680; pcp.py:11-48; pcp_manager.py:235). Redesign A2′ = IL-side per-rank composition with emitted-op tests for uneven chunks, replicated rows, padding, warm prefixes, collective count/dtype and the MoE layout (gate G-PCP) |
| **M3** dtype per buffer; partial-block slowest rank; a2a; actual-shape coverage; V1 is parity only | **Yes** | §4.1 table pins dtypes as AIC emits them (FP32 LSE as two half slots; reduce-scatter in comm dtype, correcting rev. 2). §4.2: per-request ⌈k/d⌉ at interleave 1 with a Σ⌈k_i/d⌉ test; interleave = block_size deferred with P/D. `a2a` refused. §4.3 records the GQA warm-prefill mechanism mismatch (the threshold was superseded in rev. 4: A3 is required, Appendix B M1). §4.4 shares at actual lookup shapes. V-INT is labeled parity-only |
| **M4** runnable tuples; Kimi multimodal vs MRV2 guard; prefix-cache trace; backend flags necessary, not sufficient; SM120 excluded; SGLang/TRT-LLM out of the vLLM timing path | **Yes** | §6 `cp_support.toml` v1: exact tuples (checkpoint, GPU, tp, ep, dcp, pcp, role, backend, b_phys, kv_dtype, runner, connector), statuses `source_checked`/`launch_verified`/`excluded`, fail-closed. Kimi PCP needs a text-only launch passing the MRV2 guard (§10.2 G-PCP 2); the PCP prefix-cache trace is G-PCP 3; SM120 excluded; §0 keeps SGLang/TRT-LLM out |
| **M5** integer blocks on the tightest rank; wire bytes vs capacity; disable CP migration; avoid C² weight load; define the EP layout | **Yes** | §5 capacity formula (min over ranks, integer `B_phys` blocks, EP-aware weights); rev. 2's worked numbers withdrawn pending S1-K. CP migration disabled, `migrate_*` statically dropped. Slice-2 wire bytes come from a rank map (4 destination copies at TP8 DCP2). §10.2 defines the PCP EP layout (experts over TP·PCP) and single-site weight accounting, plus loader and member-replacement tests |
| **M6** validation can pass the wrong mechanism | **Yes** | §8: structural (V-OPS), coverage (V-SHARE), capacity at exact config (V-CAP) and the measured gate M1. #56157 and Meta are reference-only; the analytic fallback bound is dropped; #24864 is a reference point, not a criterion |
| **M7** AWS feasibility (g6e marginal, p5e unpriced); matched failure comparison | **Yes** | §2/§7: p5e rejected (aws.toml:43-44); g6e is a feasibility-boundary experiment; Kimi behind G-KIMI; one admissible-workload rule. §12.2 compares realized loss per kill at matched load and sizing |
| **M8** R4 behind PP; placement-aware links; remove the ≤1–2% claim | **Yes** | §10.3: node-span link selection (all 8 lanes cross for CP2×TP8), shared EFA rails, recovery-flow approximation, PP failure tests (second loss during replacement; kill during a producer hand-off), launch gate; claim withdrawn |
| **M9** exact identity contracts; timing-artifact binding; versioned fail-closed matrix; WP order (P4 before P1); V-owners; added WPs | **Yes** | §9.4 artifact-by-artifact identity table (raw `spec_hash`; `dcp_size = None`; conditional Parquet columns; sizing pins invalidated by design). §9.3 sidecar binding check, failing before simulation. §6 versioned matrix with CLI parity. §11.1: S1-M (model definitions) before S1-K (coverage); added S1-C, S1-T, S1-E, S1-F; every V-check has an owner and criterion (§8) |
| **Minor** line refs; NIXL producer guard vs MRV2; revert PR; balanced zigzag vs latency tie | **Yes** | §1 refs updated to the tag; §1.1 separates the NIXL `kv_producer` guard (connector) from MRV2 validation (`pcp_manager.py`); OQ 7 pins the tag plus a smoke launch instead of PR state; A2′ takes the max over ranks and assumes no rank-0 tie |

---

## Appendix B. Response to the Codex round-2 review of rev. 3 (16da15c)

| Finding | Accepted? | Resolution in rev. 4 |
|---|---|---|
| **C1** The pinned AIC input loses per-request decode lengths. The encoder emits a rounded mean × rows, so `div_ceil` on the slowest rank is wrong for uneven batches (`[2,4]` vs `[3,3]`) | **Yes** | §4.2 adds the active-DCP encoding: exact S = Σ⌈k_i/d⌉ from `decode_contexts`, and two queries at encoded mean KV d·t and d·(t+1), interpolated by f, so the slowest-rank read equals S exactly. New WP **S1-DP** (Rust, M) is on the critical path before S1-R and S1-E. Its fixtures (`[2,4]` vs `[3,3]`, a long-context analogue, a brute-force rank map, mixed passes) run through the real `AisimPricer` with a compiled DCP2 spec. The branch is dcp > 1 only, so the DCP1 `encode` stays byte-identical (unit test plus goldens) |
| **M1** A 2% gather-share trigger does not bound the GQA warm-prefill error | **Yes** | The trigger is withdrawn. **A3 is required** for every GQA slice-1 result (§4.3). It is specified from `FlashAttentionImpl._forward_with_dcp`: Q all-gather, non-causal attention over the local stripe, `dcp_combine`, causal new-token attention, `merge_attn_states`. A3's tests cover warm, cold and **mixed decode + prefill** passes and the **final merge**. Rv1 now depends on S1-T, S1-A3 and S1-DP (timing acceptance), not only on S1-E (§11.1) |
| **M2** Tuple and artifact identity bypasses | **Yes** | §6: the match key includes `interleave`, `dcp_comm`, `prefix_caching`, `checkpoint_revision`, `precision`, `kv_dtype`, instance type and AIC patches; excluded rows never match. §9.3: CP requires an AISim spec (roofline refused). The sidecar binds `bin_sha256`, checkpoint and revision, GPU, effective precision, KV and FMHA dtypes, layout and predictor provenance, verified at load. Negative tests cover swapped bytes, missing artifacts, excluded rows, key mutations and roofline. A **DCP1 baseline** inside a CP axis binds to its own `dcp = 1` row via `cp_tuple`: its `.bin` equals the legacy bytes, and its ids differ by design. Specs without a CP axis keep every legacy byte (§9.4) |
| **M3** M1 promotion and feasibility | **Yes** | §6/§8: promotion is **per tuple**; a p5 launch does not promote p5en, and each row carries its own `launch.log_sha256`. M1 uses a **shared grid** computed from integer capacity, `max_num_seqs` and `max_model_len` for both tuples of a pair. Infeasible cells are recorded, and DCP2-only cells and unmatched maxima are reported as capacity results, never as timing ratios. V-CAP compares `num_gpu_blocks` with `kv_blocks`, and recomputes vLLM's derived token log from blocks (no token/block division) |
| **M4a** P/D example TP8/DCP2 is illegal under NIXL | **Yes** | §10.1 uses the legal **TP8/DCP8** MLA decode fixture (DCP = 1 or `max(TP, PCP)`); the G-PD gate is updated |
| **M4b** Partial-tail stripe formula | **Yes** | §10.1 gives the exact busiest stripe under interleave B: B·(⌊q/d⌋+1) if q mod d > 0, else B·⌊q/d⌋ + r. k = 2B+1, d = 2 gives B + 1, and that case is in G-PD |
| **M4c** G-PCP mixed passes | **Yes** | §10.2 G-PCP item 5: mixed passes with partial prefills continuing across steps, including the decode-update gathers under sharded decode ownership; a fixed prefill-only two-gather model is rejected |
| **Minor** Qwen spans | **Yes** | §3: 16 at DCP1, 32 at DCP2 (`B_phys` 16) |
| **Minor** Per-rank head formula | **Yes** | §5: max(1, H // TP), independent of d (Qwen TP8: 1 head, 512 B per token per layer in BF16) |
| **Minor** TOML semicolons | **Yes** | §6 example rewritten as valid TOML, one assignment per line |
| **Minor** Shifted source references | **Yes** | §1.1 note: symbol names are the anchors and line numbers are from the tag's sparse checkout; S1-C re-pins evidence by symbol. Line numbers in rev. 4 (e.g. `_forward_with_dcp` :1463, `validate_config` :124, `resolve_kv_cache_block_sizes` :804, `update_kv_cache_capacity` log ≈:2328) come from that checkout |
| **Minor** Re-estimate with the new WP | **Yes** | §11.1: critical path Rv0 → (S1-M ∥ S1-C) → S1-K → S1-A3 → S1-DP → S1-R → S1-E → Rv1; about **8–11 agent-days** (was 5–7), M1 compute excluded. What may start now is listed |
| **Note** Migration test must cover every name in the driver predicate | **Yes** | S1-R: refusal tested for `migrate_all`, `jit_hybrid`, `admission_hybrid` and `oracle_admission` (`policy::migrates`) |
