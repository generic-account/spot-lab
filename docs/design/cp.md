# Design: context parallelism (CP): decode CP (DCP) and prefill CP (PCP)

Status: **rev. 2, implementation-ready, for adversarial review.** Companion to docs/design/pp.md, which owns multi-instance replicas. The rule is still to model only what a shipping engine runs (AGENTS.md), labeled by engine, vLLM 0.32-class by default.

**Changelog**

- **rev. 2 (2026-12-03).** The owner wants CP built.
  - Re-researched every engine against the v0.32.0 source and cited it (§1).
  - Corrected v1:
    - vLLM DCP is GQA **and** MLA, not "a later axis".
    - vLLM PCP is MLA-only through the V2 model runner, uses a zigzag split ("DualChunkSwap") with an all-gather of KV, and in P/D may only be a KV producer.
    - The AISim↔SGLang mapping is fixed: attention tp = 1.
    - AISim prices vLLM DCP natively.
  - New in rev. 2:
    - DCP is the first-class deliverable (§2).
    - AISim patch A2 prices vLLM PCP with vLLM kernels; the SGLang "Path V" proxy is dropped (§4).
    - Full contracts, the work-package list, validation points and experiments (§9–§12).
- **v1 (draft).** Prefill CP via SGLang P/D pools only; recommended deferral.

Legend: [U] unverified; [approx] back-of-envelope; file paths are at the cited tag.

---

## 0. Decisions in one table

| Item | Decision | Build |
|---|---|---|
| **vLLM DCP** (decode CP; KV striped across TP ranks; no extra GPUs) | **In scope, headline-eligible.** Aggregated and decode roles. MLA models (DCP ≤ TP) and GQA models with TP > KV heads (DCP ≤ TP/H). Timing: AISim native (`dcp_size`), composed from silicon ops, labeled `dcp_composed`. | Now: WPs R1–R3, P1–P5 |
| **vLLM PCP** (prefill CP; extra GPUs; zigzag + KV all-gather) | **In scope, sensitivity-labeled.** P/D prefill role only, MLA models only, DCP = 1 on that role. Timing: AISim + patch **A2** (`cp_style = allgather` for backend vllm), labeled `pcp_composed_a2`. | Intra-instance shapes: now. Cross-instance shapes (the only ones that fit flagship MLA models on AWS 8-GPU nodes): spec done here, build **gated on pp.md replica groups (PP is held)** |
| **SGLang prefill CP** (GQA zigzag / DSA interleave, incl. DeepSeek-V4) | **Not built.** It requires an all-SGLang deployment (SGLang decode, scheduler and radix-cache semantics); mixing SGLang prefill with vLLM decode is not a shipped deployment. It is listed as the only CP route for DeepSeek-V4 (OQ 3). | — |
| **TRT-LLM Helix** (decode KV sharding, Blackwell, MNNVL) | Out: Blackwell only, not in the AWS catalog, and TRT-LLM is avoided on PCIe (arch §12.5). | — |
| **Cross-node CP over ENA/EFA on small instances** | Out: no engine ships it. Meta's ring-CP is a research system (§1.5). | — |
| **Ring attention PCP** (partial KV) | Out: vLLM docs describe it, but none is merged at 0.32 (§1.1). | — |

---

## 1. What engines ship (December 2026)

### 1.1 vLLM 0.32.0 (tag 5df63a72)

Sources: `https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/<path>`.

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
- A revert PR (#49196) is open, and the deployment doc still calls both PCP strategies "under active development". Ring PCP is described there but not merged; the "Helix" PR #34024 was closed without merging.
- **Decode under PCP** (aggregated): `pcp_shard_decode_requests` sends each decode to one owner rank round-robin and all-gathers its KV update to keep the replicas consistent. This is not modeled (§8).
- **P/D with NIXL** (`vllm/config/vllm.py`, `distributed/kv_transfer/.../nixl/*`):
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
2. "vLLM PCP … priced with the SGLang AllGather proxy (Path V)." **Superseded.** The mechanism is now confirmed (zigzag + KV all-gather), so the same AIC math can run on vLLM kernel tables through patch A2 (§4.2).
3. "SGLang P/D prefill pool with decode on vLLM." **Dropped.** No shipped stack transfers KV between different engines.
4. "OQ 2, the SGLang ↔ AIC mapping." **Answered.** AIC refuses SGLang CP unless attention `tp_size = 1` and `attention_dp_size = 1` (`aisim_core/sdk/models/__init__.py`, `get_model`). So `--tp N --attn-cp-size N` maps to AIC (tp = 1, cp = N), with MoE width N.
5. "OQ 4, vLLM PCP for DeepSeek-V4." **Answered: no CP of any kind in 0.32.**

### 1.5 Published reference points (used in §10)

| Source | Setup | Figures |
|---|---|---|
| vLLM [#56157](https://github.com/vllm-project/vllm/pull/56157) | GLM-5.3 NVFP4, 4× GB200 | 32k-in TTFT: TP4 5512 ms, PCP4 3278 ms (1.68×), PCP4+DCP4 3327 ms. Decode 1-in/1024-out: TP4 3413 tok/s, DCP4 2237 tok/s (**0.66×**) |
| vLLM [#24864](https://github.com/vllm-project/vllm/pull/24864) | Qwen3-235B-A22B, TP8 DCP2 | KV cache 1,723,584 tokens (×2 vs DCP1); 6.57× concurrency at 262k |
| vLLM #23734 | DeepSeek-R1-class MLA, DCP up to 8 | KV token budget × dcp (capacity identity) |
| Meta [arXiv 2411.01783](https://arxiv.org/abs/2411.01783) | Llama-3 405B, ring CP (pass-KV/pass-Q), up to 16 nodes × 8 H100, RDMA and TCP | 1M-token prefill in 77 s (93% parallel efficiency, 63% FLOPS utilization); 128k in 3.8 s; "RDMA and TCP both show similar scalability" (research system; ring, not all-gather) |
| Llama 3 ([arXiv 2407.21783](https://arxiv.org/abs/2407.21783) §3.3.2) | training CP | all-gather KV chosen because GQA KV is small; 2×CP load-balanced chunks |

---

## 2. Scope for SpotLab

Hardware in the AWS catalog: p5 / p5e / p5en (H100 / H200, NVLink, EFA 3200 Gb/s), g6e (L40S, PCIe), g7e (RTX PRO 6000, PCIe). B200 is reference-only.

| Model (registry or proposed) | Attention | vLLM 0.32 DCP | vLLM 0.32 PCP | AISim |
|---|---|---|---|---|
| Llama-3.1-8B/70B | GQA, H = 8 | no: needs TP > 8 | no | dcp yes; cp sglang only |
| gpt-oss-120b | GQA + sinks, H = 8 | no: TP > 8 [U backend] | no | `gpt`: no dcp |
| Qwen3.5-27B(-1M) | hybrid GDN + GQA | no: Mamba layers | no | `qwen35`: neither |
| DeepSeek-V4-Flash | CSA/HCA sparse | **no** | **no** | cp sglang only |
| **Qwen3-235B-A22B-2507-FP8** (proposed; 262,144 native) | GQA, H = 4 | **TP8 → DCP2** (p5/p5e/p5en; g6e.48xl and g7e.48xl if weights fit [U SM120 FA]) | no | `moe`: dcp vllm ✓ |
| **Kimi-K2.5** (registry candidate; 262,144) | MLA | **DCP ∈ {2, 4, 8} at TP8** (p5e/p5en; FlashMLA SM90) | MLA ✓; TP8 × PCP2 = **2 instances** | `deepseek`: dcp vllm ✓; cp needs **A2** |
| DeepSeek-V3/R1 (FP8, 671B) | MLA | DCP ≤ 8 at TP8 on H200 | as Kimi | as Kimi |
| GLM-5.x / DeepSeek-V3.2 (DSA) | sparse MLA | ✓ (flashmla_sparse) | ✓, incl. PCP + DCP | `deepseek_v32`: dcp vllm ✓; cp sglang only |

**Consequences:**

1. **DCP is what actually ships for the shapes we search.** It adds KV capacity at no GPU cost and costs decode latency at short contexts (#56157: 0.66×). It is a real, engine-default-adjacent knob that an operator of a long-context MLA or 4-KV-head model would set. Build it.
2. **PCP for flagship MLA models on 8-GPU AWS instances is necessarily cross-instance.** Kimi-K2.5 or DeepSeek-V3 need TP8 per PCP rank, so PCP2 means 16 GPUs on two p5en joined by EFA.
   - No intra-instance PCP shape exists for any long-context model we can price: models that fit TP ≤ 4 on H200 are either not MLA or not long-context [U: no candidate found].
   - So PCP's spot-relevant form *is* the multi-instance replica, and it shares pp.md's replica-group machinery (S2), which is held with PP (memory: "PP deferred").
   - This doc specifies it completely. The pricer (A2) and the planner gates are built now and validated per pass; the cross-instance runtime lands with replica groups.
3. **The >262k models.** Neither DeepSeek-V4-Flash nor Qwen3.5-1M has any vLLM 0.32 CP. CP experiments therefore use **262k-class** models (Qwen3-235B-2507, Kimi-K2.5), which cover AgentX's median 254k main turn but not its >262k tail. The >262k tail stays on the non-CP models, and is labeled as such.

---

## 3. Mechanism and per-step cost

Notation: L layers; T new tokens in a pass; P cached prefix; C = pcp; d = dcp; H KV heads; b_kv = KV bytes per token per layer **per rank** (TP-sharded).

### 3.1 DCP, per decode step (vLLM `ag_rs`)

Per layer, on each rank of the d-group:

1. **Query all-gather:** B × n_q_local × d_q elements. For MLA (absorbed), d_q = kv_lora_rank + rope = 576.
2. **Attention** of n_q_local · d heads over ⌈KV/d⌉ tokens of the rank's stripe. The KV read drops by d; the query count grows by d.
3. **LSE all-gather** and an fp32 **output reduce-scatter** (B × n_q_local · d × d_v).

Behaviour:
- The collectives are small and latency-bound: ≈ 3 NCCL calls × L layers × O(10 µs) on NVLink. For Kimi (61 layers) that is ≈ 2–3 ms per step [approx], which is why #56157 sees 0.66× decode throughput at a 1-token context.
- The KV read saving is (1 − 1/d) of attention memory traffic, which dominates only at long KV.
- **DCP is therefore a capacity-for-latency trade** that pays off when the pool is KV-bound. That is exactly the long-context, spot-recovery regime: fewer, larger replicas, and migration and recompute bytes per lost replica.

**DCP on a prefill pass (aggregated roles):**
- The new tokens' attention is unchanged; each rank writes only its stripe.
- A prefill with cached prefix P first all-gathers the P-token stripes (vLLM `_context_parallel_compute_prefill_context`). AISim's `dcp_context_gather` prices this (`crates/core/src/perfmodel/operators/attention.rs:214`).

### 3.2 PCP, per prefill pass (vLLM MRV2, DCP = 1)

- **Token-major ops** (embedding, norms, QKV/O projections, dense FFN or MoE) run at T/C tokens per rank, TP-sharded within each PCP rank.
- **MoE:** the EP group spans TP·PCP (vLLM uses all-to-all when EP and PCP > 1).
- **Attention:** rank r holds query chunks r and 2C−1−r (zigzag), attending over P + the prefix up to each chunk's end. Rank-0 work ≈ the mean, so step = rank 0.
- **KV all-gather per layer:** (C−1)/C × (P_new·b_kv) bytes received per rank, before the attention that needs it. With DCP = 1 each rank then stores the full KV.
- **Magnitude** [approx], Kimi-K2.5 MLA (b_kv = 576 × 2 B = 1152 B per token per layer, replicated across TP), T = 262k, L = 61, C = 2:
  - all-gather ≈ 0.5 × 262k × 1152 × 61 ≈ 9.2 GB per rank;
  - over p5en EFA at 3200 Gb/s per node (≈ 50 GB/s per GPU) that is ≈ 0.2 s;
  - prefill compute ≈ 1e17 FLOP (attention ≈ 85%) ≈ 30 s on 8× H200 at 40% BF16 peak;
  - so PCP2 ≈ 15 s + 0.2 s.
  - **CP's communication is ≤ 1–2% of the compute at long context even over EFA. Its cost is GPUs and a doubled failure domain, not bandwidth.**
- **Short prompts and cache hits:** TTFT gains vanish when T is small. AgentX's cached prefixes make T small for most turns, so PCP helps only cold or long-new-token turns. That trade is what the experiments measure (§12).

### 3.3 Why per-layer collectives are not IL flows

As in v1 and arch §8.6, forward-pass collectives stay inside the step price: IL flows cannot express per-layer barriers.
- For intra-instance groups (DCP; intra-instance PCP), AIC's NCCL tables apply directly.
- For cross-instance PCP, AIC's NCCL op prices groups wider than `num_gpus_per_node` with the system YAML's `inter_node_bw` (h200_sxm: 400 Gb/s per GPU, matching p5en EFA).
- Cross-instance traffic is not contended against driver flows (labeled, as pp.md §5.3 does for activations). Its mean rate is ≤ 1 GB/s at long context.

---

## 4. Timing: what AISim prices (8d4c500 + A1) and patch A2

### 4.1 DCP: native

- `ModelConfig.dcp_size` (`python/aisim/src/aisim_core/sdk/config.py:80, 106-125`) is a per-phase knob that does not fold into `attn_width` or `total_gpus_per_worker`.
- `BaseModel._apply_decode_context_parallel` (`sdk/models/base.py`) rewrites the decode attention op:
  - n·dcp query heads over a 1/dcp KV stripe, priced by the **silicon** generation-attention tables (`operators/attention.rs:486-560`);
  - the merge collectives come from the NCCL tables (`ag_rs` for vLLM, `a2a` for SGLang; `_dcp_comm_style`).
- `supports_dcp("vllm")` is True for `llama` and `moe` (GQA; the `_dcp_kv_head_replication = tp // n_kv` check), `deepseek` (MLA, Kimi-K2.5 included) and `deepseek_v32` (DSA).
- It is False for `gpt`, `qwen35` and `deepseek_v4`. These match vLLM exactly (§1.1), except `gpt`, which vLLM also cannot run with DCP at our sizes.
- **Identity hazard:** `dcp_size = None` means "not requested" and keeps the FPM cell identity; an explicit 1 selects recorded-DCP1 cells. **Specs for dcp = 1 must keep `None`**, or every existing compiled spec changes bytes (§9.5).
- **Credibility:** every op is silicon or NCCL-table sourced. The composition (heads × dcp against KV / dcp in one kernel call) is an exact re-indexing of what the kernel runs, not a fit.
- There are no recorded DCP > 1 forward-pass profiles in aisim-data@c231f32b [U: to confirm in P1]. Label `timing_label = "dcp_composed"`.
- `measured_frac` is computed as usual. Decode KV / dcp *raises* it at long context, because per-rank KV moves into the measured range (≤ 65,535).

### 4.2 PCP: patch A2 (AISim, Python only, ~40 LOC + tests)

AISim's CP machinery is backend-agnostic math gated by backend:
- `seq_split = cp` on token-major ops;
- `ContextAttention.cp_size` rank-0 zigzag, `ctx(c, P) + ctx(c, P + T − c)` with c = ⌈T/2C⌉ (`attention.rs:302-320`);
- MLA's uniform `attn_count_div = cp` (`models/deepseek.py:320-324`);
- `_cp_attn_comm_ops`, one NCCL all-gather per layer sized from **per-GPU** KV bytes (`base.py`, `get_kvcache_bytes_per_sequence`: "on one GPU");
- `MoEDispatch.attn_cp_size`.

The gates are `supports_cp` and `_BACKEND_CP_STYLE = {"sglang": "allgather", "trtllm": "ring"}`.

**A2** (`patches/aisim-A2.patch`):
1. Add `"vllm": "allgather"` to `_BACKEND_CP_STYLE`.
2. `DeepSeekModel.supports_cp` (dense MLA, Kimi-K2.5 included) returns True for `vllm`. This mirrors `MLAAttentionImpl.supports_pcp`. DSA (`deepseek_v32`) stays SGLang-only in A2, because PCP + DCP on sparse MLA is a separate kernel path (OQ 5).
3. The tp = 1 restriction in `get_model` stays SGLang-only (it already is). vLLM PCP keeps TP within each PCP rank: `attn_width = tp·cp = moe_tp·moe_ep`, which matches vLLM's EP over TP·PCP.
4. Tests:
   - a vllm cp = 2 spec compiles;
   - token-major op times equal those of a cp = 1 spec at T/2;
   - rank-0 zigzag time ≥ every other rank's (computed via the same `ctx` calls);
   - the all-gather bytes equal (C−1)/C · T · b_kv · L.

**Credibility, honestly:**
- The kernels are vLLM 0.32's (silicon tables). The split is vLLM's (zigzag, rank 0). The collective is NCCL tables.
- AISim's MLA context-attention CP path is uniform (full / cp), not a two-call zigzag. For a balanced zigzag the two agree to first order; the residual is the MLA kernel's non-linearity in chunk length [labeled].
- Not modeled: vLLM's PCP-specific overheads (chunk reshuffle, extra index builds, CUDA-graph restrictions; sparse-MLA PCP runs eager).
- Label `timing_label = "pcp_composed_a2"`, sensitivity-only until §10 V3 passes.
- **Long contexts are extrapolated anyway:** measured prefill stops at 16,384 tokens (arch §12.5). Per-rank zigzag chunks are T/2C, so CP moves work *toward* the measured range, but the second chunk's prefix still extrapolates. `measured_frac` reports this.

### 4.3 What is not priceable credibly (excluded, stated)

- vLLM PCP decode on the same engine (`pcp_shard_decode_requests`): AIC's generation path is not CP-modeled ("Generation not CP-modeled", `models/moe.py:171-172`). This is one reason aggregated PCP is excluded (§8).
- Ring PCP; Helix; GQA PCP under vLLM (not shipped).
- DeepSeek-V4 CP under vLLM (not shipped). SGLang CP for DeepSeek-V4 is priceable by AISim but is engine = sglang (OQ 3).

---

## 5. KV capacity, block size and memory

**DCP:**
- Per-rank KV per token = b_kv / d. Replica capacity = d × the DCP1 capacity, exactly as vLLM reports (#23734, #24864).
- **Virtual block:** the scheduler's block is `block_size × dcp` tokens (vLLM `effective_attention_block_size`: "16-token physical block with DCP=4 counts as 64 tokens"). So IL `block_size = 16·dcp` for that role: prefix-cache hits and allocation are at that granularity.
- The schemas §1.4 runtime hashing already supports any integer ratio: AgentX at 64 → `b_kv` = 128 at dcp 8 (merge); Mooncake at 512 (split).
- Weights are unchanged.

**PCP (DCP = 1):**
- Every PCP rank stores the full KV: replica capacity = that of **one** TP group, not ×C.
- Each PCP rank holds a full TP-sharded weight copy: resident bytes per replica = C × model bytes, and per-GPU weights are unchanged.

**Worked numbers** [approx; 0.9 utilization, 3 GB workspace]:

| Shape | Weights / GPU | KV per token per rank | KV tokens per replica |
|---|---|---|---|
| Qwen3-235B-2507-FP8, TP8, p5 (H100) | ≈ 29 GB | 94 L × 1 head × 128 × 2 × 2 B ≈ 47 KB | DCP1 ≈ 0.84 M; **DCP2 ≈ 1.7 M** (cf. #24864: 1,723,584) |
| Kimi-K2.5 (INT4 experts ≈ 595 GB [approx]), TP8, p5en (H200) | ≈ 74 GB | 61 × 1152 B ≈ 70 KB (replicated) | DCP1 ≈ 0.71 M (≈ 2.8 AgentX median turns); **DCP8 ≈ 5.7 M** |

**Memory feasibility per GPU:** W/TP + workspace + one maximal unit's KV share (KV / dcp) ≤ HBM × util. PCP does not change the per-GPU fit.

---

## 6. Spot recovery interactions

| Aspect | DCP | PCP (prefill role) |
|---|---|---|
| GPUs per replica | tp (unchanged) | tp · pcp |
| Failure domain | unchanged (one instance) | intra-instance: unchanged. Cross-instance: a replica group of ⌈tp·pcp / GPUs⌉ instances; any member's kill kills the replica (pp.md §6.3 semantics: orphaned survivors, `replace_member` restore) |
| Kill semantics | `kill_worker`; in-flight requests fail with progress kept (patches 11/12). One replica holds d× more sequences, so **the loss per kill grows with d** | `kill_worker`; prefill progress lost unless a chunk committed (patch 11); hand-offs in flight cancelled (patch 15) |
| Weight load | unchanged bytes | **pcp × model bytes** per replica. Each PCP rank's TP processes stream their own shards (Run:ai streaming: no broadcast in vLLM 0.32 loaders [U]). Driver: copies per instance = rpi · pcp (intra-instance) or the member's share (cross-instance); deser GPUs = rpi · tp · pcp |
| KV hand-off (P/D) | decode-side DCP > 1 legal only for MLA, and only from a DCP1 non-PCP prefill or an equal layout (§1.1 NIXL rules). Bytes = `sequence_transfer_bytes` (the full sequence once; the d stripes go in parallel from the d ranks but share the instance NIC) | PCP prefill is a `kv_producer` only, replicated KV: one copy is sent; decode must be **DCP1** |
| Decode migration (patch 8) | bytes unchanged. The destination must have the same (tp, dcp) layout. **GQA DCP pools: no shipped KV transfer (NIXL rejects GQA DCP > 1), so `migrate_*` policies are infeasible for them** and they recover by recompute/replay only | n/a (prefill role) |
| Recompute cost after loss | larger per replica (d× sequences), each at long context | — |
| Standby / overprovision | unchanged | standby counts instances; a cross-instance group needs whole-member standbys (pp.md §6.4) |

**Spot interpretation (hypotheses, not findings):**
- DCP concentrates more KV state into each replica. That makes it cheaper failure-free (fewer replicas for the same KV), but each kill destroys d× more state.
- PCP buys TTFT with a larger, multi-instance failure domain.
- Both are exactly the "failure-aware vs failure-agnostic choice" trade the study is built to measure.

---

## 7. Search: shapes the planner may enumerate

Shape gains (`dcp`, `pcp`). The full rule set, all static:

**`dcp`, on aggregated and decode roles:**
- d ∈ {1} ∪ {d ≥ 2 : d | tp}, and:
  - MLA: d ≤ tp;
  - GQA: tp > H, d ≤ tp / H and (q_heads / H) % d == 0;
  - hybrid or Mamba models, and DeepSeek-V4: d = 1 only.
- A backend in the support matrix (§9.3) must match the attention type and GPU arch.
- AISim `supports_dcp(model, "vllm")` must hold.
- `dp_attention = false` (vLLM does not combine DCP with attention-DP).
- P/D decode role: d > 1 only for MLA (NIXL).
- `migrate_*` policies are dropped for GQA DCP shapes, as a pre-declared static rule.

**`pcp`, on the prefill role of P/D only:**
- MLA models (dense MLA in A2), DCP = 1 on that role.
- The paired decode role must have DCP = 1.
- c ∈ {1, 2, 4} with tp · c ≤ GPUs per instance (intra-instance), **or** tp = GPUs per instance and c ∈ {2} (cross-instance). The cross-instance case is enumerated only when `multi_instance = "replica_groups"` is enabled (refused today, as PP is).
- Speculation off on the PCP prefill role (prefill roles do not speculate anyway).
- SM90 only (FlashMLA / FlashAttn-MLA): p5 / p5e / p5en.

**Exact dominance** (search-v3) applies unchanged. CP is never pruned on failure-free outcomes (shape screen deferred).

**Size:**
- DCP multiplies a role's shape count by ≤ 4, and only for MLA and Qwen3-235B.
- PCP adds ≤ 2 prefill shapes per (type, tp).
- `vllm_default` batch tiers are per GPU and unchanged by DCP. `max_num_seqs` is unchanged; KV capacity grows.

---

## 8. Role-level use

- **Aggregated:** DCP yes. PCP no: decode-under-PCP semantics are unpriceable (§4.3), and real deployments use PCP in P/D (vLLM restricts PCP instances to producers).
- **P/D:** prefill (tp, pcp, dcp = 1) → decode (tp′, dcp′), with dcp′ = 1 if pcp > 1. Without PCP, prefill DCP1 → decode DCP > 1 (MLA). Heterogeneous TP across roles follows existing P/D rules.
- Role-level heterogeneity is respected: each role chooses its own hardware and (tp, pcp, dcp). There is no mixing within a role.

---

## 9. Contracts

### 9.1 run.v2 `[candidate.<role>]`

```toml
dcp = 2            # optional; absent = 1. Aggregated and decode roles.
pcp = 2            # optional; absent = 1. Prefill role only.
dcp_comm = "ag_rs" # optional; absent = "ag_rs" (vLLM default). "a2a" sensitivity (MLA)
```

- `RoleConfig` gains `#[serde(default)] dcp: Option<u32>`, `pcp: Option<u32>` and `dcp_comm: Option<String>`. The planner writes the keys **only when ≠ default**, so `candidate_id` and `run_id` (hashes of the TOML) are unchanged for every existing candidate.
- `[engine.<role>]`: `spec` points to the CP-compiled spec; `kv_blocks` is computed with dcp; `scheduler.block_size` is the physical 16 (the driver applies ×dcp).

### 9.2 experiment.v3 `[search.<role>]`

- `dcp = [1, "max"]`, or a list. `"max"` expands to every legal d of §7.
- `pcp = [1, 2]`.
- `dcp_comm` is a `[timing]` sensitivity.
- Absent keys = [1], so v2 and v3 specs plan byte-identically.
- `multi_instance = "replica_groups"` stays refused until pp.md S2 lands.

### 9.3 Support matrix (data, not code)

`tools/planner/cp_support.toml`, keyed by engine version, lists:
- the backends with their attention family and arch set (§1.1 table);
- the GQA/MLA constraints;
- NIXL P/D legality;
- the PCP restrictions;
- `aisim_supports` per (model family, backend).

Each row carries its source URL. The feasibility code reads it, and `shapes.parquet` reasons name the failing row (e.g. `dcp_gqa_tp_le_kv_heads`, `pcp_not_mla`, `pcp_cross_instance_deferred`).

### 9.4 Ids

- `env_id` is unchanged: CP keys are not in environment / lifecycle / network / provider.
- `spec_hash` changes only for specs that use the new keys.
- `sizing.json` pins are unchanged for old specs.
- Planner keys include dcp / pcp only when ≠ 1.

### 9.5 Goldens (13 fixtures stay byte-identical)

- No new manifest key unless a role has dcp > 1 or pcp > 1. In that case `manifest.cp = {role: {dcp, pcp, dcp_comm, timing_label}}`.
- `il_patches` is volatile in the golden comparison (`spotlab/tests/golden.rs:52`), so IL patch 18 is safe.
- Compiled specs for dcp = 1 keep `dcp_size = None` (§4.1).
- IL code paths at dcp = pcp = 1 must be the existing ones (identity tests).
- Every Rust WP runs `tools/goldens/capture.sh --verify`.

### 9.6 outputs.v1 (schemas §6.7)

- **No table or column change.** outputs.v1 has no parallelism columns (`tools/common/outputs_schema.py`), and worker ids stay replica leaders. A PCP replica is one IL worker, like DP-attention, so `ts_replica` and `requests` are already correct.
- `summary.json` is unchanged.
- `candidates.parquet` and `shapes.parquet` (planner tables, not outputs.v1) gain `<role>_dcp`, `<role>_pcp` and `<role>_timing_label` columns.
- The ledger re-joins them.

### 9.7 IL patch 18 (CP)

- `ParallelConfig.pcp` (default 1): `graph_workers` GPUs = tp·pcp; nodes per worker uses it.
- `ParallelConfig.dcp` (default 1): identity and validation only.
- `validate`:
  - pcp > 1 requires a pricer, `dp_attention = false`, `kv_cache_capacity > 0` and a prefill-only pool;
  - dcp > 1 requires a pricer and `dp_attention = false`.
- `resident_weight_bytes` × pcp for the replica total.
- No scheduler change: PCP splits every request's new tokens across all ranks, so the pass is one `RankBatch`. AIC applies `seq_split` and the zigzag internally. DCP's virtual block is set by the driver.

---

## 10. Validation

| # | Check | Kind | Tolerance |
|---|---|---|---|
| V0 | dcp = pcp = 1 identity through every new path; 13 goldens byte-identical | regression | exact |
| V1 | Per pass, `AisimPricer` on a dcp / A2-cp spec vs a direct AIC `forward_pass_time_ms` | consistency | bit-identical |
| V2 | **DCP capacity:** planner `kv_tokens_per_replica` for Qwen3-235B TP8 DCP2 vs #24864's 1,723,584 (adjusted for their GPU/util [U]) and the d× identity for MLA (#23734) | independent | ±10% |
| V3 | **PCP TTFT ratio:** A2 PCP4 / TP4 at 32k in, vs #56157's 1.68×. This needs a GB200 DSA tuple, so it is a *directional* check unless AIC has gb200 + GLM-5.x data [U]. Fallback: Kimi-K2.5 / DeepSeek-V3 on H200, PCP2 vs TP8, against the compute-scaling bound (ratio ≤ C, ≥ C × 0.85) | independent | direction; ratio band |
| V4 | **DCP decode penalty at short context:** DCP4 / DCP1 tok/s at a 1-token context, vs #56157's 0.66× | independent, directional | 0.5–0.85 |
| V5 | **Zigzag balance:** for each (T, C), the rank-0 attention time from AIC's `ctx` calls ≥ every rank's; ranks' sums equal (unit) | analytic | exact |
| V6 | **Cross-node scaling sanity (with replica groups):** CP2 over EFA ≥ 0.9 × 2 at T ≥ 128k, consistent with Meta's 93% at 16 nodes (ring, not all-gather: directional) | independent, directional | ≥ 0.85 |
| V7 | AISim replay consistency: replay supports `decode_context_parallel_size` identity (`data/agentx_convert.py:122-145`). Run a trace-level IL vs replay for a DCP2 aggregated Qwen3-235B pool, if replay prices DCP [U] | consistency | TTFT and TPOT mean within 2% |

The labels are carried into every result (`dcp_composed`, `pcp_composed_a2`). PCP results are sensitivity-only until V3 passes.

---

## 11. Work packages

Two Rust streams and four Python streams run in parallel after the A2 + spec WP lands. Each WP gets an adversarial review on a different model from its implementer (AGENTS.md). Sizes: S ≤ 0.5 d, M 0.5–1.5 d, L > 1.5 d.

| WP | Lang | Content | Tests | Size | Depends |
|---|---|---|---|---|---|
| **A2** | Py (AISim patch) | §4.2: `_BACKEND_CP_STYLE["vllm"]`, `DeepSeekModel.supports_cp("vllm")`; `patches/aisim-A2.patch`; registered in arch §11.2 and `fetch_aisim.sh` | §4.2 items; existing AISim tests pass | M | — |
| **P1** | Py | Coverage/compile: `dcp_size` (explicit only when > 1) and `cp_size` (A2) per tuple. `coverage.py` records `supports_dcp` / `supports_cp` and the per-rank KV; `long_context.py` gives `measured_frac` for CP tuples; specs are named `<sha>.dcp<d>.bin` / `.pcp<c>.bin` | dcp = 1 specs byte-identical to today's; one DCP and one PCP tuple per kept model | M | A2 (pcp part) |
| **P2** | Py | `cp_support.toml` and the feasibility rules of §7 (KV-head rules, divisibility, NIXL, arch, PCP restrictions); `shapes.parquet` reasons | one table-driven test per rule, with the cited row | M | — |
| **P3** | Py | Planner: `[search.<role>] dcp/pcp`; KV capacity with dcp, weights with pcp; candidate/run.v2 writing (keys only when ≠ 1); P/D pair legality; ledger columns | v2/v3 specs without the keys plan byte-identically (existing tests); new enumeration golden | M | P2 |
| **P4** | Py | Registry: Qwen3-235B-A22B-2507-FP8 and Kimi-K2.5 entries, IL model TOMLs (KV per token, MLA latent), coverage runs | KV per-token cross-check vs AIC `kv_size_per_token_bytes` | M | P1 |
| **P5** | Py | Validation harness V2–V4 (`tools/validation/bench/points.json` gains the §1.5 points) | points load; ratio checks run on the fixture spec | S–M | P1, R3 |
| **R1** | Rust (IL) | Patch 18 (§9.7) | pcp/dcp = 1 identity; GPU and node accounting; validate errors; prefill-only pcp | S | — |
| **R2** | Rust (driver) | `RoleConfig.{dcp,pcp,dcp_comm}`; validation (mirror of hard engine rules: role, NIXL hand-off legality, GQA-DCP migration refusal); packing rpi = GPUs / (tp·pcp); weight-load copies and deser GPUs × pcp; IL block size 16·dcp; KV capacity; `manifest.cp` only when active | unit tests per rule; hand-computed weight-load timeline for pcp = 2; block-size ×dcp prefix-hit test on a 64-block trace; **13 goldens --verify** | M | R1 |
| **R3** | Rust (pricer) | `AisimPricer`: load CP specs; `timing_label` to the manifest; per-pass V1 harness | V1 bit-identity on 3 tuples | S | R2, P1 |
| **R4** | Rust (driver) | Cross-instance PCP replica groups: reuses pp.md S2 (`ReplicaGroup`, member NICs, kill/orphan/restore); AIC prices the inter-node all-gather (§3.3) | pp.md §8 tests applied to pcp groups; V6 | L (with S2) | **pp.md S2 (held)** |
| **Rv** | — | Adversarial review of this doc (before any build); integrated-batch semantic-merge review after R2 + P3 | — | S × 2 | — |

**Critical path:** Rv → (A2 ∥ P2 ∥ R1) → (P1 ∥ R2) → (P3 ∥ P4 ∥ R3) → P5. That is ≈ 4–6 agent-days of work, ≈ 2–3 calendar days with parallel waves. R4 is outside this path.

---

## 12. Experiments enabled

1. **E-DCP (headline-eligible).** AgentX (closed loop, median 254k) and Mooncake on Qwen3-235B-2507-FP8 (p5, p5e/p5en; g6e.48xl and g7e.48xl if feasible) and Kimi-K2.5 (p5e/p5en), with DCP ∈ legal × hazard × discount.
   - Question: does the failure-aware optimum choose a *lower* DCP than the failure-free optimum, because each DCP replica concentrates d× the state lost per kill?
   - This is a direct test of "failure-aware and failure-agnostic choices are close".
2. **E-PD-DCP.** P/D with a DCP1 prefill and an MLA DCP decode: the decode pool's KV per kill vs the hand-off bytes.
3. **E-PCP (sensitivity, intra-instance or, after S2, 2× p5en).** Kimi-K2.5 P/D with a PCP2 prefill: TTFT-SLO attainment vs a doubled prefill failure domain and 2× weight-load bytes on replacement.
4. **E-262k boundary.** At 262k-class context, compare the CP models with the non-CP long-context models (DeepSeek-V4-Flash, Qwen3.5-1M). Label the >262k tail as served only by non-CP models.
5. **Sensitivity:** `dcp_comm = a2a`; the virtual-block prefix-hit loss (block 16·d vs 16).

---

## 13. Open questions (defaults chosen; owner may override)

1. **Multi-instance PCP** waits for pp.md replica groups. *Default:* yes; no CP-only multi-instance shortcut. PCP is enumerated intra-instance only until then, which today yields no long-context model on AWS (§2), so E-PCP effectively waits.
2. **New models.** Add Qwen3-235B-A22B-2507-FP8 and Kimi-K2.5 to the registry for the CP experiments. *Default:* yes (P4). Kimi-K2.5 needs H200 (p5e/p5en) coverage.
3. **DeepSeek-V4 CP** exists only in SGLang (interleave) and ROCm vLLM main. *Default:* not modeled; the 1M-context runs stay CP-free, labeled. An all-SGLang deployment would be a separate engine axis (IL scheduler semantics differ), proposed only if the owner wants it.
4. **PCP and prefix caching on CUDA.** The ROCm DeepSeek-V4 example disables prefix caching; for CUDA MLA PCP in 0.32 I found no restriction [U]. *Default:* prefix caching on, with an open check in P2; if it turns out unsupported, PCP roles run `prefix_caching = false`.
5. **PCP + DCP for sparse MLA (DSA).** This is shipped (#56157), but AIC's DSA CP is SGLang-only. *Default:* out of A2; add it in a later A3 if a DSA model enters the registry.
6. **GQA DCP on SM120 (g7e)** (FlashAttention / FlashInfer on SM120) is unverified. *Default:* g7e excluded for DCP until verified.
7. **PCP revert risk** (#49196 open). *Default:* keep PCP sensitivity-only, pinned to 0.32.0 semantics.
