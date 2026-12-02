# Design: prefill context parallelism (CP) for long prompts

Status: **draft v1 for adversarial review.** Companion to docs/design/pp.md. The rule is to model only what a shipping engine runs.

## 1. What engines ship (December 2026)

| Engine | Prefill CP | Decode CP | Cross-node? |
|---|---|---|---|
| **vLLM 0.32** | `--prefill-context-parallel-size` / `-pcp` | `--decode-context-parallel-size` / `-dcp` | Not documented |
| **SGLang** (current docs) | `--enable-prefill-cp --cp-strategy {zigzag,interleave} --attn-cp-size C` | separate (`--dcp-size`, Triton backend for GQA) | Not documented beyond PP across nodes; DSA CP groups must stay in one node |
| **TRT-LLM** | not documented upstream [U] | `cp_config.cp_type = HELIX`, decode only | n/a |

**vLLM 0.32 PCP:**

- Each attention backend declares `supports_pcp`. It is `False` by default and `True` only on `MLAAttentionImpl` (`vllm/v1/attention/backend.py`), so PCP is **MLA-only**: DeepSeek-V3-family, Kimi.
- GQA models (Llama, Qwen3) have no PCP. FlashAttention mentions only DCP ([flash_attn.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/v1/attention/backends/flash_attn.py)).
- PCP "expands the process world size but does not increase the KV-cache shard count". World size = PP × TP × PCP. DCP must be 1, equal to PCP, or equal to TP × PCP ([config/parallel.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/config/parallel.py)).
- The deployment guide still calls both prefill strategies "under active development" ([CP deployment](https://docs.vllm.ai/en/v0.32.0/serving/context_parallel_deployment/)). The tracking RFC excluded chunked prefill at first ([#25749](https://github.com/vllm-project/vllm/issues/25749)).
- Whether DeepSeek-V4's sparse attention implementation sets `supports_pcp` is unverified [U].

**SGLang prefill CP** ([prefill CP doc](https://lmsysorg.mintlify.app/docs/advanced_features/prefill_cp.md)):

- **The CP group subdivides the TP world:** "`--tp` divisible by `--dp × --attn-cp-size`".
- **Zigzag:** each request's new tokens are cut into 2C blocks, and rank r gets blocks r and 2C−1−r.
  - Zigzag runs only on the `fa3` and `trtllm_mha` prefill backends.
  - `fa3` is Hopper-only ([FlashAttention-3](https://github.com/Dao-AILab/flash-attention)); `trtllm_mha` targets datacenter Blackwell [U].
  - Example: Qwen3-30B-A3B-FP8 at `--tp 4 --attn-cp-size 2`.
- **Interleave** is the strategy for DSA models (DeepSeek-V3.2, GLM-5, DeepSeek-V4).
- **Mechanism:** an all-gather of the KV cache. No ring.
- **P/D:** the optional `--enable-dsa-cache-layer-split` is prefill-worker-only, and "the decode side receives full cache shards through PD transfer".

**Consequences for SpotLab:**

1. **No shipping engine runs CP on g6e (Ada L40S).** On g7e (RTX PRO 6000, SM120), zigzag backends are unverified. In practice prefill CP is shipped only on **p5/p5en (H100/H200) and B200-class**: SGLang zigzag for GQA, SGLang interleave for DSA models, vLLM PCP for MLA.
2. **No engine documents CP across instances.** The coordinator's motivating case ("CP over ENA between small instances") is therefore **not modeled**; it is listed as OQ 1.
3. **SpotLab's engine is vLLM.** CP enters as a **prefill-role** option only:
   - an SGLang P/D prefill pool, for GQA and DSA models on Hopper/Blackwell;
   - a vLLM PCP prefill pool, for MLA models, priced with the SGLang AllGather proxy (§3.2, labeled).

## 2. Mechanism and cost

**Variants:**

- **All-gather KV (partial Q, full KV)** is what SGLang and Llama 3 ship. Llama 3 chose all-gather over ring because GQA KV is small ([Llama 3 herd, §3.3.2](https://arxiv.org/abs/2407.21783)).
  - Each rank computes Q/K/V for its T/C tokens, all-gathers K and V per layer, then attends with its own queries.
- **Ring attention** passes KV blocks C−1 times and overlaps the transfer with blockwise attention. It moves the same bytes per rank, but the transfer is overlappable and the KV memory per rank is T/C.
- **Zigzag** (head–tail) assignment equalizes causal attention work across ranks. A contiguous split leaves the last rank about (2C−1)/C × the mean.

**Roofline framing** (JAX scaling book: [Inference](https://jax-ml.github.io/scaling-book/inference/), [Sharding](https://jax-ml.github.io/scaling-book/sharding/)):

- Prefill matmuls are "basically always compute-bound". Beyond the point where model parallelism becomes interconnect-bound, "we do sequence parallelism", whose attention communication "is typically fairly small at longer contexts".
- Collective costs: AllGather ≈ V/W and AllReduce ≈ 2V/W, latency-bound at small V.

**Per layer, per prompt token** (BF16; d = model width; d_kv = 2 · n_kv_heads · head_dim):

| Scheme | Bytes per token per layer, per rank (≈) | Llama-3.1-70B | Qwen3-30B-A3B | MLA (DeepSeek-V3) |
|---|---|---|---|---|
| TP all-reduce (2 per layer) | 2 · 2V/W → **8·d** | 64 KB | 16 KB | 57 KB |
| CP all-gather KV | (C−1)/C · **2·d_kv** | 4 KB | 2 KB | 1.15 KB (latent 576) |
| PP (pp.md) | 4·d per boundary, not per layer | 32 KB / L | | |

- **Weights** are replicated across CP ranks (each rank holds a TP shard). CP therefore adds GPUs for compute without adding memory for weights, so it composes with TP, and with PP for memory.
- **KV** under all-gather is the full sequence on every CP rank: vLLM's "does not increase the KV-cache shard count", and SGLang's layer-split exists to undo exactly that.
- **When CP beats TP:** long prompts, where attention ∝ T² dominates, and links that are weak relative to compute, since CP moves 8–50× fewer bytes than TP.
  - Example: Llama-70B over g6e's 32 GB/s PCIe. A TP rank waits ≈ 64 KB / 32 GB/s = 2 µs per token per layer against ≈ 8 µs/(token·layer) / TP of compute. CP waits ≈ 0.13 µs.
  - That is exactly the hardware where engines don't ship CP (§1).
- **When CP does not help:** decode, and TTFT at short prompts, where the latency term dominates.

## 3. Timing: can AISim price it?

### 3.1 Yes, for SGLang (AISim @8d4c500)

- **AIC model builders** support `cp_size` with `cp_style = "allgather"` for SGLang only:
  - dense GQA (`llama.py:24-27`), GQA-MoE (`moe.py:34-37`), MLA (`deepseek.py:46-51`), and DeepSeek-V4 CSA/HCA (`deepseek_v4.py:22-28`);
  - vLLM `cp` is treated as DCP (`llama.py:25-26`).
- **Token-major ops** run at T/C tokens (`seq_split = cp`). FMHA uses the "zigzag rank-0 two-call path". One NCCL all-gather per layer of KV-bytes-per-token × tokens is added over C GPUs (`models/base.py:219-246`).
- **Replay** carries `prefill_context_parallel_size` ("Prefill CP adds physical ranks", `crates/core/src/replay/engine.rs:56-58`). It checks it against the spec's `cp_size` (`crates/core/src/python.rs:2712-2714`) and counts GPUs as dp·tp·cp·pp (`replay/engine.rs:382-397`).
- **Semantic mismatch, open:** AIC folds CP as extra ranks ("attn_width = tp*cp*dp", `sdk/config.py:101`), while SGLang's flag subdivides TP. The mapping SGLang `--tp N --attn-cp-size C` ↔ AIC (tp = N/C, cp = C) must be fixed per coverage tuple. The FFN TP width differs between the two (OQ 2).

### 3.2 Pricing in SpotLab

- **Path S (SGLang prefill pool; default):**
  - compile the spec with `cp_size = C` (backend `sglang`) and use `AisimPricer` **unchanged**: the IL pass's RankBatch already carries the totals AIC needs, and AIC applies seq_split, zigzag and the all-gather internally;
  - intra-instance only, so AIC's `intra_node_bw` applies (L40S/PCIe 32 GB/s; H100 NVLink). That matches the catalog fabrics (`catalog/hardware/l40s.toml` scale_up).
- **Path V (vLLM PCP, MLA models):** the same spec, used as a labeled proxy. GEMMs are the same; the attention and all-gather formulas are SGLang's.
- **Why not compose, and why not flows:**
  - A per-rank composition ("T/C new tokens with the zigzag prefix offsets, plus ring flows, step = max over ranks") would reproduce what AIC already does.
  - Under zigzag, each rank's two blocks have prefix offsets r·T/2C and (2C−1−r)·T/2C. Their sum is identical across ranks, so max over ranks = rank 0, which is AIC's rank-0 path.
  - The per-layer all-gather is a forward-pass collective. arch §8.6 keeps those inside step time; IL flows cannot express per-layer barriers.
  - A composition is needed only for cross-instance CP, which is not shipped (OQ 1).
- **Chunked prefill:**
  - AIC's all-gather is sized by the pass's new tokens, which presumes earlier chunks' KV is already replicated on every rank. That is consistent with the all-gather "full KV per rank" semantics.
  - IL must keep `chunk = max_num_batched_tokens`. With C ranks, each pass computes chunk/C tokens per rank.

### 3.3 Consistency check

- **Per pass, exact.** Expected bit-identical by construction: the same `forward_pass_time_ms` on the same metrics, as in the patch-2 linking spike.
- **Per trace, approximate.**
  - Compare an IL prefill-only P/D pool (scheduler pinned) against AISim replay of an SGLang disaggregated prefill worker with `prefill_context_parallel_size = C`.
  - IL's scheduler is vLLM-like. For a prefill-only FCFS chunked pool the difference should be small, but it is labeled approximate.
  - Pre-registered tolerance: TTFT mean within 2%.
  - The patch-2b bar (≤ 0.5%) applies only if replay uses the same admission order.
- **Path V:** no AISim reference. Published PCP numbers are sparse; none were found [U].

## 4. IL and driver implementation

- **Configuration:**
  - `ParallelConfig.cp` (default 1, prefill pools only). The replica has tp·cp GPUs, and the pass occupies **all** CP ranks: every request's new tokens are split, so IL needs no request-to-rank placement.
  - `validate`: cp > 1 requires a pricer, `dp_attention = false` and pp = 1 in v1; tp·cp ≤ GPUs per instance.
  - Patch ~30 LOC, beside pp.md's 9a.
- **KV placement after prefill:**
  - The full sequence KV sits on each CP rank. Capacity is therefore that of **one** TP group: the driver sets `kv_cache_capacity` = HBM·util·tp − weights/tp-shard − workspace, **not** ×C.
  - Prefix caching is unchanged.
- **P/D hand-off:**
  - Bytes are unchanged: one copy of the sequence, `sequence_transfer_bytes`. CP ranks could send disjoint layer or token slices in parallel, but the path stays the instance NIC, which is the bottleneck.
  - Decode runs without CP. vLLM DCP for decode is a separate, later axis: it only removes KV duplication when TP > KV heads (n/a for small instances).
- **Kills:** CP is intra-instance, so an instance kill is a worker kill (existing semantics). Failed prefills restart elsewhere with progress kept: prefill progress is zero unless a chunk committed (patch 11).
- **Weights:** each CP rank holds a full TP-sharded copy, so a replica's weight-load bytes are C × the model size. All C copies come over the instance NIC in the existing per-instance `wl:` flow, unless the loader broadcasts over the intra-node fabric (OQ 6).
- **Planner:**
  - prefill role only: `cp ∈ {1} ∪ {C : tp·C | GPUs per instance}`;
  - gated by an engine support matrix (backend, attention family, GPU arch: §1) and AIC coverage of (model, GPU, backend = sglang, tp, cp);
  - the decode role never gets CP;
  - the screen keeps the best CP prefill shape per size class;
  - aggregated (non-P/D) CP is excluded, because vLLM's `pcp_shard_decode_requests` decode semantics are unmodeled.

**TTFT for AgentX 262k prompts** (illustrative):

- Qwen3-30B-A3B: 48 layers, 32 Q heads × 128.
- **Linear part:** 2 · 3.3e9 · 262k ≈ 1.7e15 FLOP.
- **Attention part:** ≈ 2 · T² · d_q · L ≈ 2.7e16 FLOP, about 94% of the total.
- **One H100 at ~50% of BF16 peak:** about 57 s.
- **CP = 8 on p5:** about 7 s of compute. The all-gather moves about 26 GB per rank over NVLink, ≈ 0.06 s.
- **TP8 instead:** splits the same FLOPs, but moves about 8 · d · T · L ≈ 100+ GB per rank. That is tolerable on NVLink (≈ 0.3 s) and is why CP's gain on p5 is mainly attention-head limits (TP > KV heads duplicates KV), not bandwidth.
- **1M-token prompts** (DeepSeek-V4: sparse CSA/HCA attention, sub-quadratic): left to AIC's operators; no closed form is claimed.
- **SLO impact:** the TTFT SLO for AgentX-long requests is reachable on p5-class prefill only with CP or a large TP. This is a planner-visible trade. CP adds no spot-specific mechanism beyond larger prefill instances (bigger failure domain per kill).

## 5. Validation

1. cp = 1 identity.
2. Per-pass AisimPricer vs. direct AIC call, exact (§3.3).
3. Trace-level IL vs. AISim replay for an SGLang prefill pool with CP = 2 and 4 on H200 (coverage permitting), TTFT within 2%.
4. Analytic check that the zigzag rank sums are equal (unit test on the offsets).
5. Path V: report the delta between proxy specs (vllm cp = 1 × T/C scaling vs. the sglang cp spec) as the proxy's uncertainty.

## 6. Open questions

1. **Cross-instance CP over ENA/EFA** is the motivating small-instance case, and no engine ships it. Keep it out (rule: shipped only), or add it as a labeled "what-if" with AIC's NCCL op re-priced on catalog NIC figures?
2. **SGLang ↔ AIC parallelism mapping** (§3.1): is the AIC `tp` the attention TP or the FFN TP? Settle it per tuple before any CP result.
3. **g7e (SM120):** does any SGLang zigzag backend or vLLM MLA PCP backend run there? If yes, CP enters the small-instance search through PCIe.
4. **vLLM PCP for DeepSeek-V4** (`supports_pcp` on its attention implementation), and whether chunked prefill works with PCP in 0.32.
5. **Is a P/D prefill pool on SGLang** with decode on vLLM an acceptable "real deployment" (Dynamo-style mixed backends), or must the prefill and decode engines match?
6. **Weight loading for CP replicas.** Do real loaders fetch one copy and broadcast it over NVLink/PCIe, or C copies from S3? This sets replacement time for CP prefill instances.
