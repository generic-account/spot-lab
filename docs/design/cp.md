# Design: context parallelism (CP): decode CP (DCP) and prefill CP (PCP)

Status: **rev. 5, for a confirm review.** The preparation WPs (S1-M, S1-C1, S1-K1, S1-T1, S1-F1) may start now. Slice-1 runtime, planner and final-artifact work starts after the confirm review of rev. 5.
- **Slice 1, aggregated vLLM DCP,** is specified to implementation level (§3–§9).
- **Which family goes first** (GQA Qwen3-235B or MLA Kimi-K2.5) **is an owner decision** (§2.1). Both orderings are specified. GQA-first remains the written default; the recommendation is MLA-first.
- **Slices 2–4 (P/D DCP, PCP, cross-instance PCP)** are specified with explicit gates and are **not built** (§10).
- Companion to docs/design/pp.md, which owns multi-instance replicas.
- The rule is to model only what a shipping engine runs (AGENTS.md), labeled by engine, vLLM 0.32-class by default.

**Changelog**

- **rev. 5 (2026-12-03).** Answers the Codex round-3 review of rev. 4 (bdc8f23); see Appendix C.
  - **C1, the decode encoding is an approximation.** §4.2 keeps the two-query interpolation but labels it `dcp_ragged_interp`.
    - It preserves only the slowest-rank KV-read volume.
    - Kernel latency comes from two uniform batches. Each is a full AISim query whose lookup averages five ±10% integer-rounded samples and may fall back to Hybrid's empirical model.
    - Both endpoints and their weights are audited, ragged batches are measured in M1, and the formula test no longer claims distinct times.
  - **M1, the GQA path is pass-wide.** A3 models vLLM's per-pass branch: if any row has cached context, the Q gather, combine, new-token attention and merge cover every row.
    - GQA decode stripes are ⌈(k−1)/d⌉, so `[2,4]` → 3 and `[3,3]` → 2.
    - A3 reads the pinned schema's optional per-request lists and prices non-causal context by an executable difference rule.
    - Its tests cover cold-only, decode-only, zero-context decode and cold + warm + decode passes, for each FA version.
  - **M2, trusted binding.**
    - Active DCP without a tuple is refused everywhere: CLI, `--check` and the non-AISim build.
    - Expected digests (`.bin` and systems tree) live in the reviewed `cp_support.toml`, not in the sidecar.
    - The decoded layout and the effective systems path are verified, and the engine is built from the exact hashed bytes.
    - Every tuple key has one binding class.
  - **M3, pass-wide grid.**
    - Feasibility covers whole passes: rounded per-request blocks, the extra sequence, the token budget and the null block.
    - Every mechanism class needs an executed shared cell.
    - The comparison record binds both tuples, both artifacts and the grid.
    - V-CAP's token check uses the observed block count.
  - **WP graph.**
    - S1-K is split into K1 (compiler and capacity) and K2 (final artifacts).
    - S1-T is split into T1 (source fixtures) and T2 (final audit).
    - S1-F is split into F1 (prep), F2 (session) and F3 (acceptance). F3 is a conditional dependency of a headline Rv1.
    - Active-DCP V-INT compares against an independently assembled two-call result.
  - **Scope.** New §2.1 compares GQA-first with MLA-first (Kimi-K2.5 on p5en). It recommends MLA-first, leaving the decision to the owner.
  - **Minors.** The DCP8 fixture's busiest stripe is B, with wire bytes asserted separately. §5 bound is d ≤ TP/H. The grid includes capacity maxima (e.g. batch 3). Rv0 names rev. 5. Effort is re-estimated for both orderings.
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
| **1** | **vLLM DCP, aggregated role** (KV striped across TP ranks; no extra GPUs) | GQA with TP > H, and MLA. Timing comes from AIC's native `dcp_size` composition, plus the slowest-rank decode encoding (§4.2, a labeled approximation) and, for GQA only, the pass-wide FlashAttention path A3 (§4.3). Labeled `dcp_composed`. **Non-headline until the measured gate M1 passes for that exact tuple pair and its bound artifacts** (§8). Family order is an owner decision (§2.1). | **Build after the confirm review of rev. 5** (§11.1) |
| 2 | vLLM DCP in P/D (decode role) | Needs per-role scheduler spans, a hash-granularity bridge and NIXL rank mapping (§10.1). | Designed; gated on the G-PD test |
| 3 | vLLM PCP (P/D prefill role, MLA) | Rev. 2's A2 is withdrawn. Redesign A2′ = IL-side per-rank composition (§10.2). | **Designed, not built**; gated on G-PCP |
| 4 | Cross-instance PCP (2× p5en over EFA) | Behind pp.md replica groups (PP is held), plus a placement-aware link model (§10.3). | Designed; behind PP |
| — | SGLang prefill/decode CP, TRT-LLM Helix, ring PCP, cross-node CP on small instances | Out (§1, §2). SGLang CP is the only route to DeepSeek-V4 CP (OQ 3). | — |

---

## 1. What engines ship (December 2026)

### 1.1 vLLM 0.32.0 (tag 5df63a72)

Sources: `https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/<path>`. Line numbers come from a sparse checkout of tag v0.32.0 (commit 5df63a72). **The symbol names are the anchors**: line numbers have been seen to differ between fetches, and WP S1-C1 re-pins them by symbol in `cp_support.toml` evidence.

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
| **Kimi-K2.5** (catalogued: `catalog/models/kimi-k2.5.toml`) | MLA (+ vision tower) | TP8 → DCP ∈ {2, 4, 8} (FlashMLA, SM90) | gated (multimodal, §10.2) | `deepseek` / KIMIK25: dcp vllm ✓ | **slice 1, conditional** on G-KIMI (§7): INT4 quantization coverage in AIC, shard-memory proof, pinned launch |

**The >262k tail.** Neither DeepSeek-V4-Flash nor Qwen3.5-1M has vLLM 0.32 CP. CP experiments are therefore at 262k-class context, and the AgentX tail above 262k is served only by non-CP models. Results carry that label.

### 2.1 Which family first: GQA (Qwen3-235B) or MLA (Kimi-K2.5)? (owner decision)

**The GQA FlashAttention path keeps growing; the MLA path avoids most of it.** vLLM's `_forward_with_dcp` couples every row of a pass to the DCP branch (§4.3). Slice 1 on Qwen therefore needs a pass-wide AIC patch (A3, now **L**) with an inferred non-causal pricing rule, on top of the decode encoding (S1-DP). vLLM's MLA path (`model_executor/layers/attention/mla_attention.py`) has no such coupling:
- **Pass split.** It divides each pass into MQA decode tokens and MHA prefill tokens.
- **Decode stripe.** ⌈k/d⌉, including the current token (`dcp_local_seq_lens`). That is AIC's convention.
- **Context prefill.** The DCP1 MLA graph plus `kv_gather`. That is AIC's `dcp_context_gather`.

**MLA-first therefore drops A3 entirely.** It keeps S1-DP (ragged decode is still an approximation) and the MLA emitted-op audit. It studies the case DCP serves best: the latent is replicated on every TP rank, so DCP ∈ {2, 4, 8} buys up to ×8 tokens, while Qwen at TP8 is limited to DCP2 (×2). The natural model is **Kimi-K2.5**:
- it is already catalogued (`catalog/models/kimi-k2.5.toml`, 262,144 context, the same 262k class as Qwen);
- AIC covers it at h200_sxm vllm tp8e8 (97% prefill / 50% decode silicon, `data/coverage/coverage.md`);
- **DeepSeek-V3** (FP8, 163,840 context, not yet catalogued, 97/40) is the fallback.

**The costs of MLA-first are real:**
1. **H200 only.** Neither model fits H100 at TP8, so the MLA runs and M1 are on p5en only ($63.30/h on demand), with no p5 vs p5en pair.
2. **G-KIMI moves onto the critical path.** Items (i) and (ii) are whether AIC's Kimi coverage priced INT4 expert GEMMs, and the shard-memory proof. If (i) fails, the fallback is DeepSeek-V3. It caps context at 164k and drops the AgentX main turns above that; Mooncake (≤ 126k) is unaffected.
3. **Coarser prefix hits.** FlashMLA's 64-token block gives `B_sched` = 128–512, so prefix-hit coarsening (S-2) becomes first-order. The first MLA row also carries the block-64 change (OQ 8).
4. **Less measured decode silicon** (40–50%), so a larger share of decode timing is fallback or extrapolated.

Against those costs, A3 is the largest and least-validated piece of slice 1, and its difference rule is an inference, not a measured kernel.

**Assessment.**
- **MLA-first** costs about 2–3 fewer agent-days (§11.1) and removes the riskiest timing rule.
- **GQA-first** gives a cheaper two-instance M1 and a 262k model with no quantization gate.

**Recommendation: MLA-first**, with Kimi-K2.5 if G-KIMI (i)–(ii) pass in the preparation wave and DeepSeek-V3 otherwise. Qwen with A3 becomes slice 1b.

This document does not switch. Both orderings are specified, and the preparation wave is common to both. *Default until the owner decides:* GQA-first as written (OQ 9).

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

- **Rule for slice 1:** pin these dtypes in the audit fixtures (WPs S1-T1 and S1-T2). If vLLM's reduce-scatter dtype differs from AIC's half, the audit records the delta and the result is labeled. AIC is not patched in slice 1.
- **`a2a` is unavailable in slice 1.** `dcp_comm` reaches the compiled op graph only through `rust_engine_step.py:2062`. SpotLab's compile path does not pass it, and backend support for `a2a` on FlashAttention GQA is not established. The driver and planner refuse `dcp_comm ≠ "ag_rs"`.

### 4.2 Slowest rank: active-DCP decode encoding (a labeled approximation, C1)

**Ground truth (interleave 1).**
- Cached token j of a request lives on DCP rank j mod d. So rank 0 holds the most cached tokens of *every* request at once, and is the slowest rank for the KV read.
- A request with c_i cached tokens read by the DCP kernel puts ⌈c_i/d⌉ of them on rank 0. What counts as "cached" depends on the attention family:
  - **GQA, FlashAttention.** `_forward_with_dcp` uses `context_kv_lens = seq_lens − query_lens` (the FA metadata builder, `flash_attn.py` ≈:872, then `get_dcp_local_seq_lens`). A decode row with k_i tokens, including the current one, therefore reads **c_i = k_i − 1** cached tokens. The current token is attended in the separate new-token attention (§4.3).
  - **MLA.** Decode metadata replaces `seq_lens` with `dcp_local_seq_lens` (`mla_attention.py` ≈:2638-2641). Those are computed from lengths that include the current token, so **c_i = k_i**.
- The slowest rank reads **S = Σ_i ⌈c_i/d⌉** tokens. At d = 2:

| Batch k | GQA S (c = k − 1) | MLA S (c = k) | AIC today (mean 3, ⌈3/2⌉ per row) |
|---|---|---|---|
| `[2, 4]` | 1 + 2 = **3** | 1 + 2 = **3** | 4 |
| `[3, 3]` | 1 + 1 = **2** | 2 + 2 = **4** | 4 |

Rev. 4's "3 and 4" applied the MLA rule to GQA.

**Why the pinned path cannot reproduce it.**
- SpotLab's encoder (`AisimPricer::encode`, `spotlab/src/pricer.rs`, decode Operations branch) emits `rows × ⌊Σk_i / B⌋`.
- AIC's `ForwardPassMetrics.scheduled_requests` aggregates are all the Operations path reads. The runtime derives one per-request KV from them (`perfmodel/engine/runtime.rs`, e.g. the mix-step `kv_per_req`). The decode attention op then applies `div_ceil(dcp)` to that mean (`operators/attention.rs`, `dcp_geometry`).
- V-INT cannot catch this, because both callers share the error.

**Encoding (dcp > 1 and a DCP-branch pass only; WP S1-DP).**
1. From the rank batch's `decode_contexts`, compute c_i by family, then S = Σ⌈c_i/d⌉, B = number of decode rows, t = ⌊S/B⌋ and f = S/B − t.
2. Build two queries that differ only in the decode KV aggregate: per-request mean **d·t** and **d·(t+1)**. `div_ceil` in `dcp_geometry` then yields t and t + 1.
   - For GQA, both queries also carry the per-request lists A3 needs (§4.3).
   - A3 takes the decode stripe from the encoded aggregate and checks it against the lists: B·t ≤ Σ⌈c_i/d⌉ ≤ B·(t+1).
3. Step time = (1 − f)·T(t) + f·T(t+1). If f = 0, make one query.
4. **Mixed passes.** The decode part is encoded the same way. The prefill part follows §4.3 for GQA and is unchanged for MLA.

**What is exact and what is not.**
- **Exact:** only the slowest rank's nominal KV-read volume, B·(t + f) = S, under the full-read assumption.
- **Approximate, labeled `dcp_ragged_interp`:**
  - **Uniform batches.** The kernel latency comes from two *uniform* batches, so ragged batches with the same B and S are indistinguishable.
  - **Five-sample lookups.** Each endpoint is a full AIC query. Its silicon lookup averages **five independently resolved, integer-rounded samples spanning ±10%** of the requested length (`perf_database/attention.rs` ≈:426-450), and Hybrid mode can fall back to an empirical utilization model. T is therefore neither linear in t nor guaranteed monotone between the endpoints. Rev. 4's claim ("same grid cell ⇒ matches AIC's interpolation") is withdrawn.
- **Not distorted by the weighting:** the KV-independent ops (Q gather, LSE gather, reduce-scatter, elementwise). They see the same rows in both queries.
- **Untouched: DCP1 and plain-branch passes.** The encoding applies only when the role's bound tuple has dcp > 1 and the pass takes the DCP branch. The DCP1 `encode` and its outputs stay byte-identical.

**Audit and validation (C1).**
- **Endpoint audit (S1-T2).** For every fixture pass and every M1 grid pass, record:
  - t and t + 1, with the weights 1 − f and f;
  - T(t) and T(t+1);
  - each endpoint's provenance: the silicon cell and its five sample positions, the Hybrid fallback, or extrapolation.

  Endpoints in different provenance lanes are flagged, as are non-monotone pairs (T(t+1) < T(t)). Each run's `manifest.cp` records the number of interpolated calls and the share with f > 0.
- **Timing (M1, §8).** The shared grid includes matched uneven decode cells: pairs with equal B and Σk but different S. Ragged-batch latency is therefore measured, not inferred.

**Tests (S1-DP).** They run through the real `AisimPricer` with the final compiled DCP2 specs (S1-K2):
- **Formula implementation.** The returned step equals (1 − f)·T(t) + f·T(t+1), computed from the two recorded engine outputs, to f64 rounding (1e-12 relative). This checks the implementation only. It does **not** assert that `[2,4]` and `[3,3]` produce different times.
- **Stripe rule.** For random batches, S from a brute-force token→rank map equals the formula, per family. This includes the table above (GQA 3 vs 2; MLA 3 vs 4) and long-context analogues.
- **Encoded inputs.** The two queries' decode aggregates are B·d·t and B·d·(t+1), and everything else is equal.
- **Single calls.** f = 0 makes exactly one engine call. A GQA decode-only pass whose contexts are all zero takes the plain branch (§4.3) and makes one call without lists.
- **Mixed passes:** decode + prefill.
- **Speculation refused.** A spec-decode width v > 1 is refused while dcp > 1; speculation is off in slice 1 (§7).
- **DCP1 `encode` byte identity.**

### 4.3 GQA DCP under FlashAttention: pass-wide path A3 (required for GQA tuples, M1)

**vLLM 0.32 FlashAttention chooses the branch per pass** (`FlashAttentionImpl._forward_with_dcp`, `v1/attention/backends/flash_attn.py`, from :1463).

**Plain branch.** Taken iff `max_dcp_context_kv_len == 0`.
- That value is 0 when `should_skip_dcp_context_attention` (`v1/worker/cp_utils.py`) finds that the pass's *global*, rank-invariant maximum cached context is 0.
- The branch is one causal varlen FA over the new tokens, with local heads h, no collectives and no merge.
- [U] The skip test runs only when `seq_lens_cpu_upper_bound` is present; otherwise every pass takes the DCP branch. S1-T1 establishes which case applies to the v1 runner at each tuple. A3 takes the result as a compiled flag, `dcp_skip_rule ∈ {"max_context_zero", "never"}`, which is an artifact key (§6).

**DCP branch.** Taken otherwise, over **every row of the pass**: cold prefills, warm prefills, decodes and zero-context rows.
1. Q all-gather along heads: [N, h, hd] → [N, h·d, hd], where N is the pass's scheduled tokens.
2. Non-causal varlen context attention. Each row's gathered heads h·d attend to its local cached stripe (`seqused_k = dcp_context_kv_lens`), returning an FP32 LSE.
   - With FA2 and a mixed batch, this is split into separate launches (`run_split_fa2_dcp_context_attention`).
   - "Mixed" is `should_split_fa2_dcp_context_attention`: FA2, maximum query length > 1, prefills present, and either decodes or zero-context prefills present.
3. `dcp_combine` = `cp_lse_ag_out_rs`: an LSE all-gather, `correct_attn_out`, and a reduce-scatter of the corrected output over heads. It returns the local heads' LSE.
4. Causal new-token attention over all rows, with local heads h and keys from the pass's new tokens only. Returns an LSE.
5. `merge_attn_states` of (combined context output, its LSE) and (new-token output, its LSE) into [N, h, hd].

**FA version.** FA3 on SM90 (p5, p5en); FA2 on SM89 (g6e) (`get_flash_attn_version`). S1-T1 derives op and buffer expectations for both.

**AIC at the pin uses the wrong graph for FlashAttention.**
- GQA decode uses AIC's DCP decode ops: stripe ⌈k/d⌉, no new-token attention, no merge.
- Warm GQA prefill is full-prefix attention plus `dcp_context_gather`.

**Patch A3** (AIC Python + Rust; `patches/aisim-A3.patch`; vllm backend; GQA classes `llama` and `moe`; dcp > 1 only) replaces both, per pass.

*Inputs.* The pinned `ScheduledRequestMetrics` already has optional, aligned per-request lists: `extend_lengths` (new tokens) and `past_kv_lengths` (cached context, excluding the current token). Today the fitted and speculative paths use them. No schema change is needed:
- SpotLab attaches the lists **only** for active-DCP GQA roles, so DCP1 bytes are unchanged.
- A3 refuses a dcp > 1 GQA pass without them.
- Rows with extend = 1 are decode rows (FA's reorder threshold, confirmed in S1-T1). The rest are prefill rows.
- A3 asserts that the lists agree with the aggregates.

*Branch.* Plain iff `dcp_skip_rule = "max_context_zero"` and max(past) = 0. The attention layer is then priced as AIC's existing causal attention at h heads, with zero DCP ops.

*DCP branch, emitted per attention layer:*

| # | Op | Shape / buffer | Priced by |
|---|---|---|---|
| 1 | `q_all_gather` | in N·h·hd, gathered N·h·d·hd; comm dtype | NCCL table |
| 2a | context attention, decode rows | B rows, h·d heads, query length 1; local KV t or t + 1 from the §4.2 encoding | generation table |
| 2b | context attention, warm prefill rows W | \|W\| rows, h·d heads; mean T̄_W new tokens against mean local L̄_W = mean ⌈P_j/d⌉; **non-causal** | **`noncausal_by_difference`** (below) |
| 3 | `lse_all_gather` | N·h·d per rank; FP32 (AIC: two half slots) | NCCL table |
| 4 | `lse_correct` | N·h·d·hd elementwise | elementwise |
| 5 | `out_reduce_scatter` | N·h·d·hd → N·h·hd; model dtype (`_dcp_dtype` = model dtype) | NCCL table |
| 6 | new-token attention | prefill rows (cold + warm): causal T̄ × T̄, prefix 0, h heads; decode rows: KV 1, h heads | context table; generation table |
| 7 | `merge_attn_states` | 2 × [N, h, hd] + 2 × [h, N] FP32 LSE → [N, h, hd] | elementwise |

- Cold and zero-context rows contribute nothing to 2a and 2b. They are counted in N for ops 1, 3–5 and 7, and priced in op 6.
- `dcp_context_gather` is not emitted for GQA.

*Executable non-causal rule (op 2b).* AIC has no non-causal table. Its context table at (rows, T, prefix p) prices T new tokens against p cached tokens *plus* the causal T × T block. So:
- noncausal(T, L) = ctx(rows, T, prefix = L, heads = h·d) − ctx(rows, T, prefix = 0, heads = h·d).
- The result is floored at the op's speed-of-light time, max(4·Σ T_j·L_j·h·d·hd / peak FLOPs, Σ L_j·kv_bytes / HBM bandwidth). A floored op is flagged `noncausal_floor`.
- The difference inherits the provenance of both lookups, including the five-sample averaging. S1-T2 reports it per shape. A lookup outside the measured prefix range is flagged extrapolated.
- This is an inference from causal-with-prefix measurements, not a measured kernel. It is labeled, and it is why M1 includes warm and mixed cells.

*Further approximations (labeled):*
- Under FA3, ops 2a and 2b form one varlen launch in vLLM, as do the two parts of op 6. Each is priced as the sum of two lookups (`fa_varlen_split_sum`). Under the FA2 split path, vLLM also issues them as separate launches.
- Prefill rows use AIC's uniform-row (mean) representation, as DCP1 prefill already does.

**A3 tests.** Each test checks the emitted ops and dtypes per layer, and the price through `AisimPricer`. Expectations come from S1-T1's source-derived fixtures for **FA3 and FA2**, including the FA2 split.
- **Cold-only pass:** plain branch, with no collectives and no merge. Under `dcp_skip_rule = "never"` it takes the DCP branch with zero-length context.
- **Decode-only pass:** DCP branch; GQA stripe ⌈(k−1)/d⌉ through the §4.2 encoding; new-token attention at KV 1; merge present.
- **Zero-context decode:**
  - all decode rows at k = 1 → plain branch;
  - one k = 1 row beside a row with context → DCP branch. The k = 1 row is counted in N but contributes nothing to 2a.
- **Mixed pass** (cold prefill + warm prefill + decodes): every row is in N for ops 1 and 3–7, and only the warm and decode rows appear in 2a/2b. Under FA2 the split launches are emitted.
- **Buffers:** sizes and dtypes of ops 1, 3, 5 and 7, including both LSE inputs to the merge.
- **Edge cases:**
  - P mod d ≠ 0, with local lengths from `get_dcp_local_seq_lens`;
  - lists that disagree with the aggregates → refused;
  - absent lists → refused.
- **Identity:** non-attention ops identical with and without the lists; **DCP1 specs byte-identical**.

**Acceptance.**
- A3 merges after its emitted-op tests pass.
- The final V-SHARE coverage report on A3's lookup shapes is part of S1-T2, which gates Rv1 (§11.1).
- **MLA tuples do not use A3.** vLLM's MLA path has no pass-wide coupling (§2.1), and AIC's MLA decode ops and `dcp_context_gather` match it. S1-T1 and S1-T2 confirm this in the MLA emitted-op audit, including vLLM's chunked context gather (`_context_parallel_compute_prefill_context`) against AIC's single gather.

### 4.4 Measured, fallback and extrapolated shares

- S1-T2 records, per op and per **actual lookup shape**, whether the value came from silicon inside the grid, a silicon fallback lane, or extrapolation. The shapes are:
  - both endpoints of every §4.2 interpolation, with their weights;
  - h·d heads;
  - both lookups of the §4.3 difference rule, with T × L including L > 16k;
  - NCCL buffer sizes.
- `measured_frac` is computed from these shapes, not from the DCP1 shapes.
- **Known limits:** prefill silicon ends at 16,384 tokens and decode at KV 65,535 with batch ≤ 8 (arch §12.5).
  - DCP moves the per-rank decode KV toward the grid. Batch extrapolation is unchanged.
  - Gathered query heads h·d may lie outside the measured head counts. That is reported per tuple.

**Label.** `timing_label = "dcp_composed"`. The role's approximation tags are recorded in `manifest.cp.approx`:
- `dcp_ragged_interp` (§4.2);
- for GQA, also `noncausal_by_difference` and `fa_varlen_split_sum` (§4.3).

Every op is a table lookup, an NCCL-table lookup, or the labeled difference rule. The integration check (V-INT) establishes only parity, not accuracy.

---

## 5. Capacity, wire bytes and weights (M5)

**Capacity, in integer physical blocks on the tightest rank** (WPs S1-P and S1-K1):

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
- **No IL patch is needed:** IL's aggregate-memory check holds: the logical KV of a replica (`kv_blocks · B_sched` tokens × full per-token bytes) never exceeds the sum of the TP ranks' physical KV (TP · `kv_blocks` · B_phys tokens × per-rank bytes), because:
  - for GQA, vLLM requires **d ≤ TP/H** (with one KV head per rank, d·H ≤ TP);
  - for MLA, d ≤ TP, and each rank stores 1/d of the latent tokens.

  This is asserted by a test in S1-R.
- The "×d" token gain is therefore a consequence of fixed free memory, not an assumption. rev. 2's worked numbers are withdrawn until S1-K1 produces them.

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
fa_version = 3                         # FlashAttention version vLLM selects (SM90: 3)
dcp_skip_rule = "max_context_zero"     # from S1-T1 (§4.3)
artifact = { bin_sha256 = "<written by S1-K2>", systems_digest = "<written by S1-K2>", aisim_commit = "8d4c500a", aisim_data_rev = "c231f32b" }   # trusted expected binding (§9.3)
launch = { status = "none", log_sha256 = "", date = "", m1_record_sha256 = "" }   # M1 evidence, per tuple
status = "source_checked"           # source_checked | launch_verified | excluded
evidence = ["https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/config/model.py#L1565-L1593", "..."]
```

- **Fail closed.**
  - A CP shape is feasible only if a tuple matches **every** key.
  - An unknown key, schema, version or class raises.
  - A row with `status = "excluded"` never matches.
- **Each key has exactly one binding class**, declared in the schema (round-3 M2). A key without a class is a loader error.

  | Class | Keys | Checked against |
  |---|---|---|
  | *artifact* | checkpoint, checkpoint_revision, precision, gpu, tp, ep, dcp, pcp, kv_dtype, dcp_comm, dcp_skip_rule, patches, `artifact.*` | The trusted digest, plus the decoded spec wherever it exposes the key (§9.3) |
  | *run* | instance_types, role, b_phys, interleave, prefix_caching | The resolved run config: `[candidate.aggregated]`, `[engine.aggregated]`, the cache settings and the policy |
  | *launch* | engine_version, backend, fa_version, runner, connector | These describe the vLLM deployment, which a simulation cannot observe. Slice 1 hard-requires `runner = "v1"` and `connector = "none"` in both loaders, and `engine_version` must equal the experiment's `backend_version`. For `launch_verified`, they are checked against the parsed launch log (backend line, FA-version line, engine args) |

  The mutation test mutates each key in turn and expects refusal at its class's check.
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
  - **g6e.48xl (8 × L40S, 44 GiB):** marginal. With ≈ 29 GB weights and ≈ 3 GB workspace per rank, 0.9 · 44 GiB leaves ≈ 10.5 GB per rank for KV. That is **below** the ≈ 12.6 GB a 262k BF16-KV sequence needs at DCP1 (reviewer's arithmetic; S1-K1 recomputes it from AIC diagnostics).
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
| V-INT | **DCP1 and plain-branch passes:** SpotLab `AisimPricer` vs one direct AIC `forward_pass_time_ms` on the same metrics. **Active DCP:** vs an **independently assembled** pair. The test computes c_i, S, t and f with its own brute-force rank map, builds both `ForwardPassMetrics` by hand (with the GQA lists), calls the engine directly twice, and weights the results | integration parity only | S1-R (active DCP: S1-DP) | bit-identical |
| V-OPS | **Emitted-op audit** of every final artifact (S1-K2), against S1-T1's source-derived expectation for the tuple's FA version. Per layer: GQA DCP branch = 1 Q gather, 2 attention kernels (3 under the FA2 split), 3 combine ops (LSE gather, correct, reduce-scatter) and 1 merge; plain branch = 1 kernel and no collectives; MLA decode and prefill ops. Also buffer sizes and dtypes, including both merge LSEs, and the stripe rules (§4.2) | structure only | S1-T2 | exact |
| V-SHARE | Measured, fallback and extrapolated shares at the actual lookup shapes, **including both endpoints of each §4.2 interpolation with their weights**, and both lookups of the §4.3 difference rule | coverage honesty | S1-T2 | reported per tuple; Rv1 needs the report |
| V-CAP | **Blocks:** the observed `num_gpu_blocks` vs SpotLab's `kv_blocks`, at the exact tuple and `gpu_memory_utilization`. **Tokens:** the logged "KV cache size: N tokens" is recomputed **from the observed block count** with vLLM's formula: `get_kv_cache_capacity`, `v1/core/kv_cache_utils.py` ≈:2300, i.e. ⌊num_blocks / ⌈max_memory_usage_bytes / page_size_bytes⌉ × max_model_len⌋. It must match the log exactly. SpotLab's predicted token figure (the same formula on predicted blocks) is reported beside it, not compared | capacity at that tuple only. #24864's 1,723,584 tokens is a reference point | S1-F3 | blocks ±5%; recomputed tokens = logged tokens, exactly |
| **M1** | **Measured vLLM 0.32.0 session per tuple pair** on the shared grid (owner decision). GQA-first: p5 for about 2–3 h, and p5en separately. MLA-first: p5en | **the headline gate, for the measured tuple pair and the bound artifacts only** | S1-F2 (session), S1-F3 (acceptance) | On every executed shared cell: timing within ±15% median / ±25% p90; the DCP-d/DCP1 ratio's direction correct and its magnitude within ±15%; the ragged-vs-uniform delta's direction correct wherever the measured \|delta\| > 5% |

**Pass-wide cell feasibility** (S1-F1). It is evaluated per tuple, first with the predicted `kv_blocks` and again with the observed `num_gpu_blocks` before acceptance.

A cell is one fixed pass composition: decode rows with lengths k_i, cold prefill rows (T_j new tokens) and warm prefill rows (P_j cached, T_j new). It is feasible for a tuple iff all four clauses hold:
- **Blocks:** Σ_decode ⌈(k_i + h_steps)/B_sched⌉ + Σ_prefill ⌈(P_j + T_j)/B_sched⌉ ≤ `num_gpu_blocks` − 1.
  - Each request is rounded separately.
  - h_steps is the number of decode steps the benchmark holds the cell for.
  - The −1 is the pool's reserved null block (`BlockPool.null_block`, `v1/core/block_pool.py` ≈:187).
  - A warm row's cached prefix is counted once, in that row. The warm-up request that populated it has finished and returned its blocks to the cached pool.
- **Sequences:** (#decode rows + #prefill rows) ≤ `max_num_seqs`. A mixed cell's prefill rows are *extra* sequences beyond its b decodes.
- **Token budget:** Σ T_j + #decode ≤ `max_num_scheduled_tokens` (`max_num_batched_tokens`; `v1/core/sched/scheduler.py` ≈:137), and no T_j exceeds the long-prefill chunk threshold. Otherwise vLLM chunks the prefill, the pass is not the one the cell names, and the cell is infeasible.
- **Length:** P_j + T_j + the output reserve ≤ `max_model_len`, and k_i + h_steps ≤ `max_model_len`.

**Shared grid** (S1-F1; checked into the evidence before the session).
- **Decode:** k ∈ {1k, 32k, 128k, 250k} × b ∈ {1, 2, 4, 8, 16, 32} ∪ {b_max(tuple, k) for both tuples}. b_max is a tuple's largest feasible batch at that k. Capacity maxima such as **3 at 250k** are therefore measured cells, not skipped values.
- **Ragged decode (C1):** for each k ≤ 128k and b ∈ {2, b_max}, a uniform cell plus a matched ragged cell with the same b and Σk but a different S (e.g. a 1:3 split).
- **Prefill:** cold T ∈ {2k, 16k}; warm T ∈ {2k, 16k} × P ∈ {32k, 128k}. T = 64k is used only if it fits the token budget unchunked.
- **Mixed:**
  - one cold prefill + one warm prefill + b decodes, at the shared b;
  - for GQA, also a decode-only cell containing a zero-context row (k = 1).
- **A cell is shared** iff it is feasible for both tuples.
  - Only shared cells enter timing acceptance and ratios.
  - Cells feasible for one tuple only are capacity results.
  - Infeasible cells are listed with the failing clause.
- **Non-empty coverage.** Each claimed mechanism class must have at least one shared cell:
  - GQA: plain cold; decode uniform; decode ragged; warm prefill; mixed cold + warm + decode; zero-context row in the DCP branch.
  - MLA: decode uniform; decode ragged; warm prefill; mixed.

  A grid that leaves any class empty fails M1; it does not pass vacuously.
- [approx] On p5 with ≈ 40 GB of KV per rank (≈ 0.83 M tokens at DCP1, ≈ 1.66 M at DCP2), the 250k decode cells are b ∈ {1, 2, 3} for DCP1 and up to 6 for DCP2. The shared set is {1, 2, 3}; b = 6 is a DCP2 capacity result.
- **Execution record.** Each required cell records:
  - executed = true;
  - the measured step-time samples;
  - the engine's scheduled batch at each step, which proves the composition held;
  - the observed `num_gpu_blocks`.

  A required cell that did not execute fails M1.
- **Logs:** `num_gpu_blocks`, the KV-size line, the selected attention backend and FA-version lines, and the full engine args, all hashed into `launch.log_sha256`.

**Comparison record (S1-F3).** `m1_record.json` binds:
- both tuple ids and the sha256 of each full `cp_support` row;
- both artifacts' trusted digests (`artifact.bin_sha256`, `artifact.systems_digest`), plus the AISim commit, data revision and patches;
- the sha256 of the grid file and of both launch logs;
- the SpotLab commit that produced the predictions;
- per-cell predictions, measurements and verdicts.

Its sha256 is written into each row's `launch.m1_record_sha256`.

**Promotion is per tuple, and bound to artifacts.**
- A tuple is headline-eligible only while its row's current artifact digests equal those in a passing record.
- Regenerating an artifact invalidates promotion until the predictions are re-run against the stored measurements. A new launch is needed only if a launch-class key changes.
- A p5 record never promotes p5en. A tuple pair without a passing record stays sensitivity-only.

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

### 9.3 Timing-artifact binding (M9, round-2 M2, round-3 M2)

**Active DCP needs a tuple, everywhere.** Any role with dcp > 1 or a `cp_tuple` is refused unless **both** hold:
- it has a `cp_tuple` naming a non-excluded row, plus `[engine.<role>] spec` and `systems`;
- the binary was built with the `aisim` feature.

The check runs in `RunConfig` validation, **before** `load_pricers`, and `spotlab-run`, `spotlab-run --check` and the planner's parity path all share it. It therefore cannot be bypassed by:
- a hand-written `run.toml` or the direct CLI;
- a roofline config (`load_pricers` returning `"roofline"`);
- the non-AISim build. Its `load_pricers` (`driver/build/engine.rs`, `#[cfg(not(feature = "aisim"))]`) gains a "CP needs the `aisim` feature" refusal for dcp > 1, even without a spec.

**Trusted expected binding.**
- The expected identity of a CP timing artifact lives in the **reviewed, checked-in** `cp_support.toml` row: `artifact.bin_sha256`, `artifact.systems_digest`, `aisim_commit`, `aisim_data_rev` and `patches`. S1-K2 writes these fields and commits them.
- The sidecar (`<spec>.bin.json`) is diagnostic only. It is still compared, but it can never vouch for a `.bin`.
- So a stale `.bin` + sidecar pair fails, and so does a different systems tree with both files unchanged.

**Sidecar fields (diagnostic):**

| Field | Meaning |
|---|---|
| `bin_sha256` | Digest of the `.bin` bytes as compiled |
| `checkpoint`, `checkpoint_revision` | Model checkpoint and its revision |
| `gpu` | GPU |
| `precision` (effective GEMM quant), `kv_dtype`, `fmha_dtype` | Effective dtypes |
| `backend`, `backend_version`, `fa_version`, `dcp_skip_rule` | Engine backend |
| `tp`, `ep`, `dcp`, `pcp`, `dcp_comm`, `b_phys`, `interleave` | Parallelism and layout |
| `aisim_commit`, `aisim_data_rev`, `aisim_patches`, `systems_digest` | Predictor provenance |
| `cp_tuple` | `cp_support` id |

**At load, `spotlab-run` (S1-R):**
1. **Hash once, build from the same bytes.** It reads the `.bin` once into memory, hashes those bytes and compares the hash with the row's `artifact.bin_sha256`. It then builds the engine with `Engine::from_spec_bytes` on **that same buffer**, via a byte-level variant of `AisimPricer::from_spec_file`. The file is never read twice.
2. **Effective systems tree.**
   - **Embedded path.** It decodes the spec and reads `engine.systems_path`. AIC honours an embedded path ahead of the supplied root (`runtime.rs` ≈:1801), so CP artifacts must have **no** embedded `systems_path`. S1-K2 compiles without one, and a present value is refused.
   - **Systems digest.** It computes `systems_digest` over the effective systems subtree and compares it with the row. The digest is a sorted manifest of (relative path, sha256) over the GPU data files the spec references.
   - **Data revision.** It checks `aisim_data_rev`.
3. **Compiled layout.** It checks every artifact-class key that the decoded spec exposes against the row:
   - model `dcp_size`: None at d = 1, Some(d) otherwise;
   - tp, moe_ep and pcp;
   - quant modes (GEMM, KV, FMHA);
   - `dcp_comm` and `dcp_skip_rule`;
   - the A3 marker, for GQA.

   S1-K1 lists the keys the decoded spec exposes. Keys it does not expose are pinned by the digest alone, and that list is recorded in the schema.
4. **Run-class keys** are checked against the resolved run config (§6).
5. **Fail early.** Any mismatch, missing file or missing field fails before the engine is built. The error names the field and its class.

**Negative tests (S1-R):**
- **Tuple removed.** An active-DCP run config with its `cp_tuple` removed is refused by `spotlab-run`, by `--check`, and by the non-AISim build. The last is a `#[cfg(not(feature = "aisim"))]` unit test, run in S1-R's test matrix via `tools/cargo_shared.sh … --no-default-features`.
- **Stale pair.** A DCP1 `.bin` with a sidecar regenerated to match it, placed under the DCP2 name: the row digest does not match.
- **Systems swap.** A systems root with one data file changed; an artifact with an embedded `systems_path`.
- **Missing artifacts.** A missing `.bin`, sidecar or systems tree.
- **Excluded row.** A `cp_tuple` naming an `excluded` row.
- **Key mutation.** Each key mutated in turn, in the row, in `run.toml` and in the sidecar, with refusal at that key's class check (§6).
- **Bytes.** An in-memory test that the engine is constructed from the hashed buffer, with no second read.
- **Roofline.** A CP role without a spec.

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
| `manifest.json` | `cp = {role: {dcp, cp_tuple, b_phys, b_sched, timing_label, approx, artifact_bin_sha256, interp_calls, interp_frac_f_nonzero}}`, only when some role has dcp > 1 |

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
    - **Unit test (kept):** k = 2B + 1 and d = 2 give q = 2 and r = 1, so the busiest stripe is B + 1. Rev. 3's ⌈⌈k/B⌉/d⌉·B = 2B was padded capacity, not tokens.
    - **Legal DCP8 fixture:** k = 2B + 1 gives q = 2, r = 1 and q mod 8 = 2 > 0, so the busiest stripe is B·(0 + 1) = **B**. Ranks 0 and 1 hold B tokens each, rank 2 holds 1, and ranks 3–7 hold none.
- **Gate G-PD.** An end-to-end unequal-layout test, run at the confirm review of slice 2:
  - a P/D run, prefill TP8/DCP1 → decode TP8/DCP8 (MLA, FlashMLA `B_phys` 64, so decode `B_sched` 512), with a cached prefix and a partial final block, including k = 2B + 1, whose busiest live stripe is **B**;
  - asserting, against a hand-computed vLLM-semantics expectation:
    - prefix hits and allocation;
    - **live stripe tokens** per decode rank (B in the tail case);
    - **separately**, the hand-off **wire bytes** per destination rank, as the pinned NIXL connector transfers them. Whether a partial block travels padded is established by S2-N, so wire bytes are never inferred from live tokens or vice versa.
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
| **Rv0** | — | Confirm review of **rev. 5**; the owner picks the ordering (§2.1, OQ 9) | — | S | — |
| **S1-M** | Py | Model definitions: a Qwen3-235B-2507-FP8 registry entry and IL TOML; a Kimi-K2.5 IL row with `b_phys` 64 (its catalog entry exists); per-token KV bytes per rank | KV-per-token cross-check vs AIC | S–M | — (prep) |
| **S1-C1** | data | `cp_support.toml` rows, evidence and key classes (§6) | schema lint | S | — (prep) |
| **S1-C2** | Py + Rust | Loaders; fail-closed matching; key classes; trusted `artifact.*` fields; slice-1 hard requirements (runner v1, connector none) | CLI parity and key-mutation sweep; unknown key, schema, version or class refused | M | Rv0, S1-C1 |
| **S1-K1** | Py | Compiler entry for dcp specs (A1); integer-block capacity from AIC diagnostics (§5); DCP1 compiled-spec byte identity; the list of keys the decoded spec exposes (§9.3) | dcp = 1 byte identity; capacity golden per tuple | M | S1-M (standalone capacity and legacy-byte fixtures are prep) |
| **S1-T1** | Py | Source-derived expectations: FA3 and FA2 op lists (including the FA2 split), buffers, dtypes and both merge LSEs; the plain-branch rule and the `dcp_skip_rule` finding; FA's decode-row threshold; the MLA decode and prefill graph | fixtures reviewed against vLLM source | S–M | — (prep) |
| **S1-F1** | Py + ops | Pass-wide feasibility predicate; grid generator (with b_max and ragged pairs); a benchmark script that pins the pass composition; launch prep; the `m1_record` schema | predicate unit tests (null block, extra sequence, token budget, per-request rounding); non-empty-class check | M | — (prep; numbers from S1-K1) |
| **S1-A3** | Py + Rust (AIC patch) | **GQA only.** The pass-wide FA DCP path (§4.3): branch rule, list inputs, ops 1–7, difference rule with floor | the §4.3 test list for each FA version; DCP1 byte identity | **L** | Rv0, S1-K1, S1-T1 |
| **S1-DP** | Rust (pricer) | The §4.2 encoding: family stripe rule, two calls, GQA lists attached, endpoint and weight diagnostics | §4.2 tests; active-DCP V-INT (independent two-call assembly) | M | Rv0, S1-K1; final tests on S1-K2 artifacts |
| **S1-K2** | Py | Final artifacts with A1, plus A3 for GQA, with no embedded `systems_path`; trusted `.bin` and systems digests written into the `cp_support` rows (reviewed commit); sidecars | digests reproducible from a clean compile | S | S1-A3 (GQA only), S1-C2 |
| **S1-T2** | Py | Final timing audit on the S1-K2 artifacts: V-OPS exact against S1-T1; V-SHARE at actual lookup shapes, including interpolation endpoints with their weights and the difference-rule lookups | exact op match; share report | M | S1-K2, S1-DP, S1-T1 |
| **S1-P** | Py | Planner: `dcp` axis (aggregated only), feasibility gates (§7), admissible-workload rule, static migration drop, conditional Parquet columns, keys omitted at default | v2/v3 specs without CP plan byte-identically; enumeration fixture; g6e boundary case | M | S1-C2, S1-K1 |
| **S1-R** | Rust (driver) | As rev. 4 (`RoleConfig.dcp`, `B_phys`/`B_sched`, `kv_cache_capacity`, migration refusal for all four migrating policies, no IL patch), plus §9.3 rev. 5: the tuple requirement before `load_pricers` in both feature builds; trusted digest; single read → `from_spec_bytes`; systems digest and embedded-path refusal; decoded-layout checks; key classes; `manifest.cp` approx and interpolation fields | unit tests per rule; V-INT (DCP1 and plain branch); §9.3 negative tests including `--no-default-features`; **13 goldens `--verify`** | M–L | S1-C2, S1-K2, S1-DP |
| **S1-E** | Rust tests | End-to-end aggregated DCP runs: cached prefix + partial final block (prefix hits at `B_sched`); uneven decode batches; a GQA mixed cold + warm + decode pass; kill/recompute accounting; matched-load fixture for the failure comparison (§12) | hand-computed expectations | S–M | S1-R, S1-P |
| **S1-F2** | ops | M1 session per tuple pair; executed-cell record; observed blocks | all required cells executed | S + compute | S1-F1, S1-K1 (grid numbers) |
| **S1-F3** | Py | Predictions from the final predictor (S1-K2 + S1-DP, plus A3 for GQA) on the recorded grid; V-CAP; `m1_record.json`; per-tuple promotion | §8 criteria | S | S1-F2, S1-K2, S1-DP, S1-R |
| **Rv1** | — | Integrated acceptance: semantic-merge review plus the timing-acceptance record (S1-T2; S1-A3 and S1-DP tests green) | — | S | S1-E, S1-T2. **Headline only:** also a passing S1-F3 for each claimed tuple pair |

**Critical paths.**
- **GQA-first (written default):** Rv0 → S1-A3 (L) → S1-K2 → S1-DP final tests → S1-R → S1-E → Rv1. S1-C2 runs before S1-K2; S1-T2 and S1-P run beside S1-R.
- **MLA-first (recommended, §2.1):** Rv0 → S1-C2 → S1-K2 → S1-DP → S1-R → S1-E → Rv1, with no S1-A3. G-KIMI (i)–(ii) run in the preparation wave.
- Either way, the preparation wave (S1-M, S1-C1, S1-K1, S1-T1, S1-F1) overlaps Rv0. S1-F2 can run as soon as S1-F1 and the S1-K1 capacity numbers exist. Timing acceptance (S1-F3) waits for the final predictor.

**Re-estimate.** M1 compute is excluded throughout.

| Ordering | Total | Calendar (waves) | Critical path | Growth since rev. 4 (8–11 agent-days) |
|---|---|---|---|---|
| **GQA-first** | ≈ **12–15 agent-days** | ≈ 6–7 days | ≈ 7 agent-days | A3 grows to L (pass-wide); the K/T/F splits; the trusted-binding work in S1-C2 and S1-R |
| **MLA-first** | ≈ **10–12 agent-days** | ≈ 5 days | ≈ 6 agent-days | Drops A3 and its audit share; adds G-KIMI (i)–(ii) |

- **M1 sessions.** GQA-first needs p5 and p5en, about 2–3 h each. MLA-first needs one p5en session of about 2–3 h.
- **Slice 1b** (Qwen with A3), if MLA goes first, adds ≈ 3–4 agent-days later.

**May start now (no hold):**
- S1-M, S1-C1, S1-T1 and S1-F1;
- S1-K1's standalone capacity and legacy-byte fixtures;
- if the owner leans MLA-first, the G-KIMI (i)–(ii) checks.

**Held until Rv0 on rev. 5:** the S1-C2 loader, S1-A3, S1-DP, S1-K2, S1-T2 acceptance, S1-P, S1-R, S1-E and Rv1.

**By language.**
- **Python:** S1-M, S1-C2 (Py), S1-K1, S1-K2, S1-T1, S1-T2, S1-F1, S1-F3, S1-P, and S1-A3's Python side.
- **Rust:** S1-C2 (loader), S1-A3 (AIC Rust ops), S1-DP, S1-R, S1-E.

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
9. **Slice-1 ordering (§2.1).** *Default:* GQA-first as written. *Recommendation:* MLA-first (Kimi-K2.5, else DeepSeek-V3), with Qwen and A3 as slice 1b.
10. **FA plain-branch availability** (`seq_lens_cpu_upper_bound`) [U]. *Default:* S1-T1 settles `dcp_skip_rule`; until then, A3's tests cover both values.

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

---

## Appendix C. Response to the Codex round-3 review of rev. 4 (bdc8f23)

| Finding | Accepted? | Resolution in rev. 5 |
|---|---|---|
| **C1** The interpolation preserves only the nominal KV-read volume. Ragged batches with the same B and S are indistinguishable. AIC's lookup averages five ±10% integer-rounded samples, and Hybrid can fall back to an empirical model. The 1e-12 test proves neither ragged latency nor distinct predictions | **Yes** | §4.2 keeps the encoding as the labeled approximation `dcp_ragged_interp` and states that only the slowest-rank read volume is exact. The "same grid cell" claim is withdrawn. S1-T2 audits both endpoints, their weights and their provenance lanes, and flags non-monotone pairs; runs record interpolation counts in `manifest.cp`. M1 adds matched ragged/uniform cells and a delta-direction criterion (§8). The 1e-12 test is renamed "formula implementation" and no longer asserts distinct times |
| **M1a** vLLM chooses the FA DCP branch per pass. If any row has context, the Q gather, combine, new-token attention and merge run over all rows. A3 applied only to warm prefill rows | **Yes** | §4.3 specifies the pass-wide path from `_forward_with_dcp` and `should_skip_dcp_context_attention` (a rank-invariant global max): plain branch vs DCP branch, ops 1–7 over N = all scheduled tokens. Cold and zero-context rows are in N but not in the context kernel. The FA2 split path is included. A [U] on `seq_lens_cpu_upper_bound` is resolved by S1-T1 into the artifact key `dcp_skip_rule` |
| **M1b** The GQA decode stripe is ⌈(k−1)/d⌉, giving `[2,4]` → 3 and `[3,3]` → 2 | **Yes** | §4.2 makes the stripe rule family-specific: GQA c = k − 1 (`context_kv_lens = seq_lens − query_lens`) and MLA c = k (`dcp_local_seq_lens`). A table gives GQA 3/2 and MLA 3/4. The current GQA token is priced in op 6 |
| **M1c** Specify the metrics and an executable non-causal rule | **Yes** | A3 reads the pinned schema's optional per-request `extend_lengths` and `past_kv_lengths`, so no schema change is needed. It refuses them when absent and checks them against the aggregates. The non-causal rule is ctx(T, prefix L) − ctx(T, prefix 0) at h·d heads, floored at speed-of-light (`noncausal_by_difference`, `noncausal_floor`). FA3's single varlen launch is labeled `fa_varlen_split_sum` |
| **M1d** Tests: cold-only, decode-only, zero-context decode, mixed cold + warm + decode; buffers from the selected FA version, including LSE | **Yes** | The §4.3 test list covers each case for FA3 and FA2, including the FA2 split. It checks the buffer sizes and dtypes of ops 1, 3, 5 and 7, including both LSE inputs to the merge (FP32), and the model-dtype combine buffer (`_dcp_dtype`) |
| **M2a** Active DCP without a tuple; direct CLI; non-AISim build | **Yes** | §9.3: dcp > 1 or `cp_tuple` requires a non-excluded tuple, a spec and the `aisim` feature. The check runs in `RunConfig` validation before `load_pricers`. The non-AISim `load_pricers` gains a refusal. Negative test under `--no-default-features` |
| **M2b** A self-reported digest lets a stale `.bin` and sidecar travel together, or the systems tree change | **Yes** | The trusted expected digests (`artifact.bin_sha256`, `artifact.systems_digest`, AISim commit, data and patches) live in the reviewed `cp_support.toml` row, written by S1-K2. The sidecar is diagnostic only. Stale-pair and systems-swap negative tests |
| **M2c** Verify the effective systems path, data and compiled layout. AIC honours an embedded `systems_path`. Pass the exact hashed bytes | **Yes** | §9.3 steps 1–3: a single read, hashed, then `Engine::from_spec_bytes` on the same buffer; an embedded `systems_path` is refused; the effective subtree digest and data revision are compared; the decoded-spec layout is checked (`dcp_size`, tp, moe_ep, pcp, quant modes, `dcp_comm`, `dcp_skip_rule`, A3 marker). An in-memory no-second-read test |
| **M2d** Contract for tuple keys absent from the sidecar | **Yes** | §6 key classes: every key is *artifact*, *run* or *launch*, each with its own check. Slice 1 hard-requires runner v1 and connector none. A key without a class is a loader error. The mutation test expects refusal at each class's check |
| **M3a** Pass-wide feasibility: rounded per-request blocks, the extra sequence, the token budget, the null block | **Yes** | §8 predicate: Σ per-request ⌈·/B_sched⌉ ≤ `num_gpu_blocks` − 1 (`BlockPool.null_block`); prefill rows counted as extra sequences against `max_num_seqs`; Σ T + #decode ≤ `max_num_scheduled_tokens` with no chunking; length limits. Evaluated with predicted and then observed blocks |
| **M3b** A non-empty grid covering each mechanism; record execution | **Yes** | §8 lists the mechanism classes per family, each requiring at least one shared cell (an empty class fails M1). Every required cell records execution, samples, the scheduled batch per step and observed blocks |
| **M3c** Bind the comparison record to both tuples, both artifacts and the grid | **Yes** | `m1_record.json` binds row hashes, trusted artifact digests, AISim provenance, the grid and log hashes, and the SpotLab commit. Its sha256 goes into `launch.m1_record_sha256`. Promotion holds only while the artifact digests match |
| **M3d** V-CAP tokens from the observed block count | **Yes** | V-CAP recomputes `get_kv_cache_capacity` from the observed `num_gpu_blocks` and requires an exact match with the log. The predicted token figure is reported separately |
| **WP graph** Split S1-K; a separate final S1-T; S1-F prep early with headline Rv1 conditional on it; active V-INT against two calls | **Yes** | §11.1: S1-K1/K2, S1-T1/T2, S1-F1/F2/F3, and S1-C1/C2. Rv1's headline variant depends on a passing S1-F3. Active-DCP V-INT compares against an independently assembled, weighted two-call result (§8). Separate critical paths for GQA-first and MLA-first |
| **Minor** DCP8 fixture: the busiest stripe is B; assert wire bytes separately | **Yes** | §10.1: the d = 2 example is kept as a unit test (B + 1). The DCP8 fixture states B, and G-PD asserts live stripe tokens and wire bytes separately |
| **Minor** §5 inequality | **Yes** | §5: d ≤ TP/H for GQA (d ≤ TP for MLA) |
| **Minor** The grid must include the batch-of-3 capacity maximum | **Yes** | §8: the decode batches include b_max for both tuples; the 250k shared set is {1, 2, 3} |
| **Minor** Rv0 names rev. 3 | **Yes** | Rv0 is the confirm review of rev. 5 |
| **Scope** (coordinator) GQA-first vs MLA-first | Assessed | §2.1 compares the costs and recommends MLA-first (Kimi-K2.5 on p5en, DeepSeek-V3 as the fallback), with Qwen/A3 as slice 1b. The written default stays GQA-first until the owner decides (OQ 9) |
