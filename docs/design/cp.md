# Design: context parallelism (CP): decode CP (DCP) and prefill CP (PCP)

Status (2026-12-06): **slice-1 groundwork merged; the rest is parked (owner).** Merged: AISim patch A4, Kimi-K2.5 DCP artifacts and `cp_support` loaders, exact per-row CP pricing, decode-CP pass reporting. Not built: the remaining slice-1 integration and everything after it (slice 1b, prefill CP). The text below is **rev. 8.1**, written for a confirm review.
- **The owner chose MLA-first** (OQ 9). Slice 1 is **Kimi-K2.5 on p5en, TP8/EP8**:
  - baseline DCP1;
  - first active width **DCP2** (rev. 7; it was DCP8 in rev. 6);
  - decode backend **FLASH_ATTN_MLA**, vLLM's SM90 BF16-KV default (rev. 7; it was FlashMLA).
- `docs/design/cp_mla_audit.md` passed Kimi on G-KIMI (i)–(ii), so the DeepSeek-V3 fallback is not triggered (OQ 12).
- **AISim patch A4** (new, slice 1) fixes three pinned-AISim integration bugs for MLA DCP: mixed-pass routing, the vLLM row partition and the module head count (§4.3). **Its routing part applies to every MLA spec, CP or not** (owner, OQ 13; confirmed by probe, rev. 7.1).
- Qwen3-235B with patch A3 is **slice 1b** (§10.0).
- **The M1 budget is deferred** ("decide later"). Slice 1 is built to sensitivity grade, and M1 will be requested again once slice 1 is implemented.
- The preparation WPs, **S1-C2 and S1-RT** may start now (Gemini's rev-7 verdict). Everything else starts after the confirm review of rev. 8 (§11.1).
- **Slice 1, aggregated vLLM DCP on MLA,** is specified to implementation level (§3–§9).
- **Slice 1b (GQA)** is specified and gated (§10.0).
- **Slices 2–4 (P/D DCP, PCP, cross-instance PCP)** are specified with explicit gates and are **not built** (§10).
- Companion to docs/design/pp.md, which owns multi-instance replicas.
- The rule is to model only what a shipping engine runs (AGENTS.md), labeled by engine, vLLM 0.32-class by default.

**Changelog**

- **rev. 8.1 (2026-12-03).** States the reference for AISim-consistency checks of MLA-module specs: pinned AISim **plus A4**, not unpatched AISim. It also explains why A4 part (a) is a fix that keeps AISim's "not re-decomposed" intent (§4.3 (a), §8).
- **rev. 8 (2026-12-03).** Answers Gemini's confirmation review of rev. 7 (on 2c68df4; Appendix E, rev-8 rows). Built on rev. 7.1.
  - **C1, wire format.** Rev. 7.1 already removed the op-role field: role comes from op kind, with no `OpSpec` change and no schema bump. Rev. 8 closes the other half. The part (b)/(c) flag and the threshold live in `EngineConfig.extra` (a serde-default string map), written only for `cp_tuple` artifacts. Legacy specs therefore keep their bytes and schema version 30, and pre-patch `.bin` files still load.
  - **C2, dispatch.** With the flag on, A4 dispatches on the **post-partition** groups for every pass: pure prefill, pure decode and mixed. Only all-q = 1 passes keep the generation-ops path. `MixStepPlan::new` and `supports_mixed_ops` use the same role predicate. `rank_memo`'s key includes a digest of the per-row lists.
  - **C3, short extends.** The context module has no prefix axis. Cold short rows now use its exact prefix-0 FA-MLA rows. Warm short extends use an explicit projection + attention composition with an absorbed-MLA FLOP floor, labeled `mla_short_extend_composed` (§4.3).
  - **M1, seam.** The decode stripe is computed **inside A4** from the lists, over q = 1 decode-path rows, per row. SpotLab sends true aggregates, so list/aggregate invariants are exact. The bracket and the encoded aggregate are gone. V-INT is a single call. S1-DP shrinks to the SpotLab pricer path plus a brute-force stripe oracle (S).
  - **M2, counters.** A4 adds `Engine::forward_pass_report`, a memoized report with counts. IL's `StepPricer` gains a default `cp_counters()`, so the driver can fill `manifest.cp.counters`.
  - **M3, ids.** `candidate_id` folds in `cp_tuple` when present, in both Rust `manifest::candidate_id` and Python `_id_table`. The stale `[engine.<role>]` references are fixed.
  - **M4.** S1-T1 resolved the cold-short partition. The split depends on the cold-row order after vLLM reorders the batch.
  - **Minors.**
    - A4(c) uses s_min = 2 (the grid's smallest `seq_len`), one batch for all four terms, and a bracket clamped at ≥ 0.
    - The `dcp_comm` check at dcp = 1 expects zero `*_dcp_*` ops.
    - Exact capacity: 47,146 / 47,112 blocks; b_max 2 / 5 at 250k.
  - **Release:** S1-C2 and S1-RT start now. S1-A4, S1-DP, S1-P, S1-K2, S1-T2, S1-R, S1-E, S1-F3 and Rv1 are held for the rev-8 confirm review. Effort ≈ 15–18 agent-days.
- **rev. 7.1 (2026-12-03).** Owner decision on OQ 13, after an independent probe confirmed C1 (`tools/validation/cp/mix_routing_probe.py`; §4.3, Appendix E).
  - **Probe.** Pinned AISim, h200_sxm vLLM 0.32.0 TP8/EP8, the `AisimPricer` path, a 2,048-token prefill chunk plus 32 decodes. Kimi-K2.5's and DeepSeek-V3's mixed step is bit-identical at decode context 1k, 16k, 64k and 256k (112.62 ms and 124.62 ms). Their pure-decode step rises 7.6× and 5.5× over the same sweep. The Llama-3.1-70B (GQA) control's mixed step rises 98%. At 256k, Kimi's mixed step is cheaper than decoding the same set alone (112.6 vs 154.5 ms).
  - **A4 part (a), the routing, applies to every MLA-module spec**, CP or not. Role comes from the op kind, not from a compiled field, so no spec's bytes change. Parts (b) and (c) stay on `cp_tuple` artifacts. The `aisim_mix_routing_pinned` label is removed.
  - **S1-A4** gains: routing for all MLA specs, an affected-golden re-capture (expected empty: no golden uses an MLA AISim spec), an impact note, and the probe as a regression test. Its size stays L.
- **rev. 7 (2026-12-03).** Answers the Gemini review of rev. 6 (d50bef1) and folds in `docs/design/cp_mla_audit.md`; see Appendix E.
  - **C1 (critical): pinned AISim drops MLA decode attention and the DCP collectives on mixed passes.** New patch **A4**, part (a): mix-step routing by op role, not by op name. A test counts every op exactly once, and mixed passes must respond to decode KV.
  - **C2 (critical): the fused MLA module is looked up at h·d heads, which charges d× the rank-local projections.** A4 part (c) corrects it by a measured difference, labeled `dcp_module_heads_corrected`.
  - **C3 (critical): the decode backend.** Slice 1 now runs **FLASH_ATTN_MLA**: vLLM's own choice on H200 with BF16 KV, and the kernel behind every BF16 row of AISim's table. `B_phys` is 16, `B_sched` is 16/32, and the decode-path threshold is 512 at both widths. A4 part (b) models vLLM's per-row partition, including short extends on the DCP MQA path. The FlashMLA alternative is OQ 14.
  - **C4 (critical): different-S ragged pairs are impossible at interleave 1.** They are dropped. Only equal-S pairs remain. The same bound lets S1-DP make **one** engine call at the ceiling mean (`dcp_stripe_ceil_mean`) instead of interpolating.
  - **M1: binding.**
    - The plain `AisimPricer` constructor refuses any compiled dcp or cp > 1, which closes `--mode ff`.
    - `spotlab-run --check` and a shared `validate_run_artifacts(&cfg, &base)` are specified.
    - `cp_size` is compared with `unwrap_or(1)`, and per-op fields are checked.
    - `dcp_comm` is read from the emitted collective kinds.
    - `b_phys` and `cp_tuple` move to `[engine]`.
  - **M2: closure.** `data_dir` must be relative and inside the root. The digest covers the YAML, `perf_data_reuse_manifest.yaml` (or its absence) and the whole `data_dir` subtree. `aisim_data_rev` is provenance only.
  - **M3: row transport and manifest.** Per-row transport moves into slice 1 (S1-RT). `mla_short_prefill_partition` is gone, because A4 models the partition. `manifest.cp` is emitted whenever dcp > 1 **or** a `cp_tuple` is set, with counters.
  - **M4: capacity.** S1-K1 never uses AISim's `num_gpu_blocks` at dcp > 1, and uses the audit's itemized weights (77.12 GB per rank).
  - **Audit fold-in.**
    - Kimi is confirmed, and the first active width is DCP2 (OQ 11).
    - Direct NVLS DCP gathers are off for M1 (a launch-class `launch_env` key).
    - New M1 cells: warm short extends T ∈ {64, 128, 512, 1024} on a 131,072-token prefix, and b = 1 decode cells.
    - Mixed cells submit fresh prefill requests each step.
    - The warm-prefix lcm is 32.
    - `row_digest` also excludes `evidence`.
  - **Effort:** ≈ 14–17 agent-days, critical path ≈ 8.
- **rev. 6 (2026-12-03).** Records the owner decisions (MLA-first; M1 budget decided later) and answers the Codex round-4 review of rev. 5 (f2367c2); see Appendix D.
  - **MLA-first is the written default.**
    - Slice 1 is Kimi-K2.5 TP8/EP8 on p5en: DCP1 baseline vs DCP8, with DeepSeek-V3 as the named fallback experiment (§2.1, §6, §12, §13).
    - The G-KIMI checks, the FlashMLA source audit and the Kimi-vs-DeepSeek choice belong to `docs/design/cp_mla_audit.md` (a separate job), which is referenced here, not duplicated.
    - Qwen with A3 moves to slice 1b (§10.0), together with round 4's A3 items: row transport, the zero endpoint and standalone fixtures.
  - **M2a (critical): declared DCP must equal compiled DCP for every AISim spec,** including through `--check`. New negative test: remove both `dcp` and `cp_tuple` but keep a DCP2 `.bin`.
  - **MLA warm prefill is a stated approximation.** vLLM gathers padded latents per context chunk; AISim does one aggregate gather.
    - Warm and mixed M1 cells gate it, with a conditional chunk-graph WP (S1-MC) if they fail.
    - The MLA prefill backend is pinned (FLASH_ATTN on SM90).
    - The row partition is pinned: FlashMLA's threshold is 128 at DCP1 and 1 under DCP.
  - **Binding.**
    - The systems digest covers the loader's full input closure, and external `fpm_parquet_path` is refused.
    - The compiled `system_name`, backend and backend version are checked.
    - An effective-config dump lets the launch evidence verify interleave, prefix caching, block sizes and checkpoint revision.
  - **M3.**
    - A zero long-prefill threshold means disabled.
    - The scheduled-token budget is the resolved one.
    - The sampling reserve, the warm-up steps and h_steps are pinned.
    - Warm prefixes are multiples of both spans, with observed hits.
    - Ragged pairs are built from actual stripe sums and rechecked at every step.
    - A canonical `row_digest` removes the hash cycle.
    - A shared DCP1 baseline keeps one record per pair.
  - **Effort** is re-estimated for MLA-first.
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
| **1** | **vLLM DCP, aggregated role, MLA** (Kimi-K2.5, FLASH_ATTN_MLA, p5en TP8/EP8) | DCP1 baseline vs **DCP2**, the first active width; DCP4 and DCP8 are sensitivities. Timing comes from AIC's native MLA `dcp_size` composition **with patch A4** (mix-step routing, vLLM row partition, module-head correction; §4.3), plus the slowest-rank decode encoding (§4.2) and the warm-prefill gather approximation (§4.3), all labeled. Kimi passed G-KIMI (i)–(ii) (`cp_mla_audit.md`), so DeepSeek-V3 is not used. Labeled `dcp_composed`. **Non-headline until M1 passes for the pair** (§8; budget decided later). | **Build after the confirm review of rev. 7** (§11.1) |
| **1b** | vLLM DCP, aggregated role, GQA (Qwen3-235B-2507-FP8, p5/p5en TP8, DCP2) | Pass-wide FlashAttention path A3, built on A4's routing; row transport comes from slice 1 (§10.0) | Designed; after slice 1 |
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
| **Qwen3-235B-A22B-Instruct-2507-FP8** (new) | GQA, H = 4, 64 q heads, 94 layers | TP8 → **DCP2** | no | `moe`: dcp vllm ✓ | **slice 1b** (§10.0): p5, p5en; g6e.48xl as a feasibility boundary |
| **Kimi-K2.5** (catalogued: `catalog/models/kimi-k2.5.toml`) | MLA (+ vision tower) | TP8 → DCP ∈ {2, 4, 8} (FLASH_ATTN_MLA, SM90, BF16 KV) | gated (multimodal, §10.2) | `deepseek` / KIMIK25: dcp vllm ✓ | **slice 1, primary**: p5en TP8/EP8, DCP1 vs DCP2. G-KIMI (i)–(ii) pass (`cp_mla_audit.md`); the pinned launch (iii) is S1-F2 |
| **DeepSeek-V3** (fallback; not catalogued) | MLA | TP8 → DCP ∈ {2, 4, 8} | not in slice 1 | `deepseek`: dcp vllm ✓ (h200 tp8e8, 97/40) | **fallback, not triggered** (OQ 12); used only if Kimi's pinned launch (iii) fails |

**The >262k tail.** Neither DeepSeek-V4-Flash nor Qwen3.5-1M has vLLM 0.32 CP. CP experiments are therefore at 262k-class context, and the AgentX tail above 262k is served only by non-CP models. Results carry that label.

### 2.1 Slice-1 family: MLA first (owner decision, rev. 6; tuple revised in rev. 7)

**Decision.** The owner chose MLA-first (OQ 9). Rev. 5's assessment stands:
- **No A3.** vLLM's MLA path has no pass-wide coupling, so slice 1 needs no A3.
- **AISim conventions.** Its decode stripe and its context-prefill structure are AISim's own conventions.
- **Wide DCP.** DCP up to 8 is legal at TP8.

Rev. 6 assumed the pinned AISim composed MLA DCP correctly. The Gemini review showed three integration bugs (mixed-pass routing, row partition, module head count), so slice 1 now carries **patch A4** (§4.3). The MLA path keeps two labeled approximations, the decode stripe encoding (§4.2) and the warm-prefill gather (§4.3), and M1 cells gate both.

**The slice-1 tuple pair:**
- **Model:** Kimi-K2.5 (`catalog/models/kimi-k2.5.toml`, `moonshotai/Kimi-K2.5@94b44e57`): INT4 routed experts, BF16 attention and latent, 262,144 context. G-KIMI (i) coverage and (ii) shard memory pass (`cp_mla_audit.md` §A).
- **Hardware:** p5en.48xlarge (8 × H200), TP8, EP8.
- **Backends (rev. 7, decision D1, OQ 14):**
  - Decode: **FLASH_ATTN_MLA**, `B_phys` 16, `reorder_batch_threshold` 512 at **both** widths. It is pinned explicitly (`--attention-backend FLASH_ATTN_MLA`) and verified in the config dump.
  - Prefill: FLASH_ATTN, the only SM90 MLA prefill backend (§4.3).
- **Baseline:** DCP1 (`B_sched` 16).
- **First active width: DCP2** (`B_sched` 32). Why 2 (the audit's recommendation, kept after the C1/C2 fixes):
  - **Closest composition.** Even after A4's head correction, the residual module error grows with d: ≤ 2% at DCP2 against 9–18% at DCP8 uncorrected (audit §B6.2). The collectives are also smallest.
  - **Measured heads.** The gathered head count h·d = 16 is inside AISim's measured head grid.
  - **Clean signal.** ×2 replica tokens at fixed free memory: ≈ 1.50 M against 0.75 M, and 5 full-context requests against 2 (audit §B4). That is enough for the capacity-vs-failure question.
  - **Least prefix coarsening** of any active width (32 tokens).

  DCP4 and DCP8 are `source_checked` sensitivity rows (S-1). Slice 2 still needs DCP8, the only legal MLA decode layout under NIXL at TP8 (§10.1).
- **Why FLASH_ATTN_MLA and not the audit's FlashMLA default (D1):**
  - **vLLM's real default.** It is what vLLM 0.32 selects on SM90 with BF16 KV; a FlashMLA run needs a non-default pin.
  - **Like with like.** Every BF16-KV row of AISim's `h200_sxm/mla/vllm/0.32.0` module tables was collected on FLASH_ATTN_MLA: the generation module, and the context module at ISL ≤ 512. A FlashMLA tuple would be priced with FA-MLA kernel data (audit caveat A1.4-1).
  - **Same partition at both widths.** FA-MLA has `supports_dcp_with_varlen` at interleave 1, so its threshold stays 512 under DCP. FlashMLA's threshold falls from 128 to 1 under DCP, so the DCP-d/DCP1 ratio would mix a partition change into the mechanism being measured.
  - **Finer prefix granularity:** `B_sched` 16/32 instead of 64/128 (S-2 shrinks).
  - **The cost (audit D1):** extends of ≤ 512 tokens with cached context take the DCP MQA path with varlen queries, which the pinned AISim does not model. A4 part (b) models it, labeled, and M1's short-extend cells measure it (§8).
- **Costs accepted:**
  - p5en only;
  - only part of decode timing is measured silicon (V-SHARE reports it);
  - the ×2 upside assumes comparable free KV memory, which S1-K1 computes from itemized weights rather than assumes (§5).

**GQA (Qwen3-235B with A3) is slice 1b** (§10.0). It stays designed and implementable, off the slice-1 critical path.

---

## 3. Block geometry (C1)

Three quantities per role. They are distinct; for slice 1 two of them happen to be 16 at DCP1:

| Quantity | vLLM 0.32 source | Slice-1 rule |
|---|---|---|
| **Physical kernel block** `B_phys` | Chosen by the attention backend: FLASH_ATTN_MLA `get_supported_kernel_block_sizes() → [MultipleOf(16)]`, with the CUDA default cache block 16 (`v1/attention/backends/mla/flashattn_mla.py`); FlashMLA `[64]` (`flashmla.py:58`); FlashAttention GQA default 16 | Taken from the **support-matrix row** (§6), never a global constant. Kimi / FA-MLA: 16. Qwen3-235B / FlashAttention: 16 |
| **Scheduler allocation span** `B_sched` | Single-group models: `cache_config.block_size × dcp` (`v1/core/kv_cache_utils.py:804-831`). Each manager allocates in `kv_cache_spec.block_size × dcp_world_size` (`v1/core/single_type_kv_cache_manager.py:106-108`). One logical block = one physical block on **each** DCP rank | IL `block_size = B_phys · dcp` |
| **Hash granularity** `B_hash` | Equal to `B_sched` for a single group; a different `prefix_match_unit` is rejected (kv_cache_utils.py:832-845) | IL hashes at `B_sched`. Schemas §1.4 lowering accepts any integer ratio. Kimi FA-MLA: **16 at DCP1 and 32 at DCP2** (128 at DCP8). Qwen: 16 and 32. All divide AgentX's 64 and Mooncake's 512 |
| **Transfer mapping** | NIXL sets the interleave to `block_size` and maps per-rank physical blocks | **Not used in slice 1:** no P/D, migration disabled (§5) |

**Consequences:**
- **Interleave.** Aggregated DCP keeps vLLM's default `cp_kv_cache_interleave_size = 1`, so token i lives on rank i mod d. Interleave 1 is also what keeps FA-MLA's 512 threshold under DCP (§4.3).
- **Prefix hits.** They land on `B_sched` boundaries: 32 tokens at Kimi DCP2 against 16 at DCP1. This is a real, small effect of the engine and is reported (§12, S-2).
- **Existing MLA rows.** SpotLab's current vLLM block size of 16 equals FA-MLA's kernel block, so it is correct for BF16-KV MLA models at DCP1 under vLLM's default backend (§9.5).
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

### 4.2 Slowest rank: the active-DCP decode stripe (a labeled approximation, C1)

**Ground truth (interleave 1).**
- Cached token j of a request lives on DCP rank j mod d. So rank 0 holds the most cached tokens of *every* request at once, and is the slowest rank for the KV read.
- A request with c_i cached tokens read by the DCP kernel puts ⌈c_i/d⌉ of them on rank 0. What counts as "cached" depends on the attention family:
  - **GQA, FlashAttention.** `_forward_with_dcp` uses `context_kv_lens = seq_lens − query_lens` (the FA metadata builder, `flash_attn.py` ≈:872, then `get_dcp_local_seq_lens`). A decode row with k_i tokens, including the current one, therefore reads **c_i = k_i − 1** cached tokens. The current token is attended in the separate new-token attention (§10.0.1).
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

**Stripe computation (dcp > 1; inside A4 since rev. 8, M1).**
1. SpotLab sends **true** aggregates and the per-row lists (S1-RT). Nothing is encoded into the aggregates.
2. A4 applies §4.3's partition and takes the decode-path rows with **q = 1**: decodes, and one-token prefill chunks with context. Short extends (q > 1) are priced separately (§4.3).
3. Over those B rows, **per row** (not per query token), with c_i by family (MLA: c_i = past_i + 1), A4 computes S = Σ⌈c_i/d⌉ and prices the generation module with local KV **⌈S/B⌉** per row. Label `dcp_stripe_ceil_mean`.
4. For GQA (slice 1b), A3 computes the same quantity from its lists, using the GQA rule c_i = past_i (§10.0).
5. **One engine call per pass.**

**Why one call is enough (C4 bound).** At interleave 1, Σc/d ≤ S ≤ Σc/d + B(d−1)/d. Two batches with equal B and Σc therefore differ in S by at most (d−1)/k̄ relative, where k̄ is the mean context: < 0.1% at k̄ ≥ 1k for d = 2. Rounding the mean up to ⌈S/B⌉ overstates the slowest rank by less than one token per row, i.e. < 1/⌊S/B⌋ relative. Rev. 5–6's two-endpoint interpolation (`dcp_ragged_interp`) cost two engine calls and added endpoint-provenance artefacts (five-sample lookups, non-monotone pairs) for a sub-token effect, so it is withdrawn.

**What is exact and what is not.**
- **Exact:** the per-row stripe sum S, computed from the true lists.
- **Approximate, labeled `dcp_stripe_ceil_mean`:**
  - **Uniform batch.** The kernel latency comes from one uniform batch at ⌈S/B⌉. Ragged batches with the same B and S are indistinguishable. Equal-S ragged pairs in M1 measure this error (§8).
  - **Five-sample lookups.** The silicon lookup averages five integer-rounded samples spanning ±10% of the requested length (`perf_database/attention.rs` ≈:426-450), and Hybrid mode can fall back to an empirical model. V-SHARE reports the provenance of each lookup shape.
- **DCP1.** At d = 1, ⌈S/B⌉ = ⌈Σc/B⌉, the existing mean rounded up. Specs without a `cp_tuple` never take this path, so they price exactly as today (§9.4).

**Tests.**
- **In S1-A4,** with standalone fixtures:
  - S from a brute-force token→rank map equals A4's S, per family. This includes the §4.2 table (GQA 3 vs 2; MLA 3 vs 4) and long-context analogues.
  - Short extends and MHA rows never enter S or B.
  - A one-token prefill chunk with context does enter them.
- **In S1-DP,** through the real `AisimPricer` with the final S1-K2 specs (Kimi DCP2; Qwen DCP2 in slice 1b):
  - one engine call per pass;
  - the aggregates equal the unencoded `RankBatch` values;
  - the lists satisfy §4.3's invariants;
  - SpotLab's own oracle (the same partition and S rule, written independently in Rust) matches A4's counters (§9.4) on randomized passes.
- **Speculation refused.** A spec-decode width v > 1 is refused while dcp > 1; speculation is off in slice 1 (§7).
- **Legacy identity.** Pricer bytes and step times are unchanged for specs without a `cp_tuple`.

### 4.3 MLA (FLASH_ATTN_MLA) under DCP: the slice-1 graph, patch A4 and the approximations

**Backends.** These are pinned per row and checked against the launch's effective-config dump (§9.3).
- **Decode:** `FLASH_ATTN_MLA` (SM90, BF16 KV, `B_phys` 16). vLLM's SM90 priority puts it first for BF16 KV. The launch still passes `--attention-backend FLASH_ATTN_MLA`, so a selector change cannot silently switch it.
- **Prefill:** auto-selected by `Platform.get_mla_prefill_backend_cls`. On SM90 its priority list contains only `FLASH_ATTN` (`vllm/platforms/interface.py`). The row pins `mla_prefill_backend = "FLASH_ATTN"`.

**Row partition (vLLM 0.32).** `mla_attention.py` `forward_impl` splits each pass in two.
- **Reorder.** `reorder_batch_to_split_decodes_and_prefills` (`v1/attention/backends/utils.py:905-982`) targets decode → short extend → long extend → cold prefill. Context means `num_computed_tokens > 0`, including prefix-cache hits. Among context rows at or below the threshold, decode means `num_computed_tokens >= num_prompt_tokens`. Slots already in their target region stay fixed. Only misplaced slots are stably sorted by region and permuted.
- **Split.** FA-MLA uses VARLEN at threshold **512** at DCP1 and DCP2 with interleave 1. With PCP off, the MQA group is the entire prefix before the first reordered row with q > 512, or the entire batch if every q ≤ 512 (`utils.py:833-874`). The remainder takes the MHA path.
- **Cold-short ordering (M4).** `[decode, cold 64, cold 1024]` routes the first two rows to MQA. `[decode, cold 1024, cold 64]` routes only decode to MQA. Both inputs already match the target regions. The [S1-T1 fixture](../../tools/validation/cp/mla_expectations.toml) also captures a batch where moving only misplaced slots changes the relative order of the cold rows.

**What the pinned AISim does instead (Gemini C1, C2).**
- **C1, mix-step routing.** `Op::is_context_attention` / `is_generation_attention` (`operators/op.rs` ≈:590) match only the names `context_attention` and `generation_attention`. On a mixed pass, `get_mix_step_ops` (`session.rs` ≈:722-816, called from `runtime.rs` ≈:4256) therefore:
  - runs `context_mla_block` in Pass 1 at batch 1 with s = ctx + gen tokens, so decode KV is ignored;
  - runs nothing in Pass 2 or Pass 3, so the `generation_mla_block` and its four `*_dcp_*` collectives are dropped.

  Every mixed continuous-batching step is blind to decode KV, at DCP1 as well as DCP-d. (The same routing drops GQA's `*_dcp_*` collectives; §10.0.)
  - **Confirmed by probe (rev. 7.1;** `tools/validation/cp/mix_routing_probe.py`). The probe uses the `AisimPricer` path, non-CP h200 vLLM 0.32.0 TP8/EP8, a 2,048-token prefill and 32 decodes. The Kimi-K2.5 and DeepSeek-V3 mixed steps are bit-identical for decode context 1k–256k, while their pure-decode steps rise 7.6× and 5.5×. The Llama-3.1-70B GQA control's mixed step tracks its decode attention (+98%). On the pinned op lists, Pass 2 and Pass 3 are empty for both MLA models.
  - **Affected op graphs.** The bug hits every spec whose attention sits in the `context_mla_block` / `generation_mla_block` fallback: DeepSeek-V3/R1 and Kimi-K2.5/K2.6, plus the MLA layers of Kimi-K3. That fallback is emitted whenever the attention projections share one quant mode (`deepseek.py` ≈:274). DSA (GLM-5.x), DeepSeek-V4 and GLM-5.3-Flash ops carry the routed names or their own rule, so they are unaffected.
- **Phase partition.** AISim partitions by request phase (decode rows have q = 1), not by vLLM's threshold.
- **C2, module heads.** Kimi and DeepSeek-V3 on vLLM price attention with the fused `MlaModuleOp` (`mla_generation_module_perf.parquet`, collected as the whole `DeepseekV2MLAAttention` module: `q_a`, `q_b`, `kv_a`, `bmm_pre`, attention, `bmm_post`, `o_proj`). Under DCP, `operators/mla.rs` ≈:267-278 queries it at **h·d** heads. In vLLM the projections and the absorbed BMMs stay rank-local at h heads; only the attention kernel sees h·d. At DCP8 this charged +72% phantom module time at b = 1, k = 1024 (review C2).

**Patch A4** (AIC Rust, plus a spec flag in the Python compiler; `patches/aisim-A4.patch`; vllm backend; MLA classes `deepseek` and KIMIK25). It is an **integration-bug fix**, labeled as such. Nothing is fitted. Its activation is split (rev. 7.1, OQ 13):
- **Part (a), the routing, is always on.** It covers every MLA-module spec, CP or not, at any dcp, on both mixed-step paths: the `ForwardPassMetrics` path (`get_mix_step_ops`) and the SDK path (`mixed_step_breakdown_with`, used by `tools/coverage`). Without the part (b) flag it runs on the aggregate metrics, the way GQA's mixed pass already runs.
- **Parts (b) and (c) are active only when the compiled spec carries the `mla_vllm_partition` entry in `EngineConfig.extra`** (rev. 8 wire format, below). It is absent by default, so no legacy spec changes bytes. Every `cp_tuple` artifact, **the DCP1 baseline included**, is compiled with it, so both sides of a comparison are priced by the same graph (§9.3, §9.4).
- **Wire format (rev. 8, C1).** A4 never touches `OpSpec` or `ENGINE_SPEC_SCHEMA_VERSION` (30); the bincode wire is positional.
  - **Part (a)** needs no wire change: role comes from op kind (rev. 7.1).
  - **Parts (b) and (c)** are switched on by two `EngineConfig.extra` entries, following AISim's own `fpm_execution_profile` precedent: `extra["spotlab.mla_vllm_partition"] = "1"` and `extra["spotlab.mla_decode_threshold"] = "512"`. `extra` is a `#[serde(default)]` `BTreeMap<String, String>`. The compiler writes the entries **only** for `cp_tuple` artifacts, so every other spec keeps an unchanged `extra` and unchanged bytes.
  - A4 refuses an unknown `spotlab.*` key, and a threshold other than the one S1-T1 pinned.
  - **Tests (S1-A4, S1-K1):** a legacy spec compiles to the same bytes before and after the patch, and a pre-patch `.bin` loads and prices in the patched engine.
- **Not widened.** The probe exercised only (a) on non-CP specs. Part (c) is the identity at d = 1, so it cannot matter there. Part (b) re-partitions short extends at DCP1 too, but it needs row transport (S1-RT, `cp_tuple` roles only), and the probe says nothing about it. Both stay scoped as in rev. 7.

- **(a) Mix-step routing by op role.** In a mixed pass:
  - `context_mla_block` leaves Pass 1 and is priced in Pass 2 for the MHA-path rows;
  - `generation_mla_block` and the four `generation_mla_block_dcp_*` ops leave Pass 1 and are priced in Pass 3 for the decode-path rows.

  Role is decided by op kind, not by name: the MLA module or its granular fallback inside `context_mla_block` / `generation_mla_block`, and the `*_dcp_*` collective kinds. It is derived in Rust at engine build and is not a compiled field (rev. 7.1). The reasons: a new field would change every spec's bincode, and an already-compiled MLA spec would otherwise stay unrouted. Non-attention ops (projections outside the module, MoE, norms, the logits) are unchanged. For a spec whose roles equal the name rule, which is every non-MLA-module spec, routing is a no-op.
  - **Aggregate mode** (no part (b) flag, so non-CP specs). Pass 2 prices the context module at the prefill shape and Pass 3 the generation module at the decode batch and mean KV. These are the same runtime contexts `get_mix_step_ops` already gives `context_attention` / `generation_attention`.
  - **Labeled residual, `mla_module_split_projection`.** The fused module bundles the projections (`q_a`, `q_b`, `kv_a`, the BMMs, `o_proj`) with attention. Pass 2 therefore charges them for the prefill rows and Pass 3 again for the decode rows, where vLLM reads those weights once per pass. The excess is bounded by the generation module at the smallest KV: ≤ 3.9 ms at B = 32 on Kimi TP8, ≈ 3% of the probe's mixed step. The impact note reports it, and the M1 mixed cells measure it.
  - **Why this is a fix, not a design disagreement (rev. 8.1).** AISim excludes module-level MLA ops from the attention passes **on purpose**. Its comment on `Op::is_context_attention` (`operators/op.rs` ≈:578-584) says the module "already represents the full fused attention+projection work and shouldn't be re-decomposed". That intent is sound, but the consequence is not: on a mixed step the module rides Pass 1 at the prefill shape, and decode attention is priced **nowhere**. The probe shows a mixed step cheaper than decoding the same set alone (112.6 vs 154.5 ms at 256k). A4 keeps the property AISim wanted:
    - each module is priced **once, as a whole** (the fused table, never split into GEMMs and attention);
    - it is priced in its **phase-correct pass** (the context module in Pass 2, the generation module in Pass 3);
    - its projections are not double-counted beyond the labeled `mla_module_split_projection` residual.
  - **Reference for consistency checks (rev. 8.1).** For MLA-module specs, **every** AISim-replay or AISim-consistency check compares against pinned AISim **+ A1 + A4**, on both the Rust engine and the Python SDK `mixed_step_breakdown_with` path, never against unpatched AISim. The affected checks are listed in §8. Divergence from unpatched AISim is expected, and it is quantified **only** by S1-A4's impact note and the regression probe (`mix_routing_probe.py`). Non-MLA specs and MLA pure-phase steps must still match unpatched AISim bit for bit (§4.3 (d), legacy identity).
- **(b) vLLM row partition** (flag on). A4 reads the pinned schema's optional per-request lists `extend_lengths` and `past_kv_lengths` (`ScheduledRequestMetrics`), supplied by SpotLab's row transport (S1-RT), and refuses a flagged spec without them.
  - **List invariants (rev. 8, M1),** exact, because SpotLab sends true aggregates. S1-RT emits the prefill-bucket rows first, then the decode-bucket rows, each in `RankBatch` order. Then:
    - both lists have length `num_prefill_requests + num_decode_requests`;
    - Σ extend = `sum_prefill_tokens + num_decode_requests`;
    - Σ past over the prefill-bucket rows = `sum_prefill_kv_tokens`;
    - Σ (past + 1) over the decode-bucket rows = `sum_decode_kv_tokens`;
    - every decode-bucket extend is 1.

    Any violation is refused. A one-token prefill chunk stays in the prefill bucket of the aggregates (as `RankBatch::push` puts it), and the partition still classifies it by (q, past).
  - Exact vLLM reorder uses the pre-reorder input slots and prompt completion state. The current row lists preserve simulator bucket order and do not encode full vLLM input-slot state. S1-A4 must use the documented simulator input order and bucket membership for its modeled pass, and must preserve sensitivity to cold-row order.
  - **Partition** by the §4.3 rule with the threshold from `extra`, into three groups:
    - **G1:** decode-path rows with q = 1;
    - **G_se:** decode-path rows with q > 1;
    - **G_mha:** MHA-path rows.
  - **Dispatch over all passes (rev. 8, C2).** The pinned engine sends a pass to `get_mix_step_ops` only when it has both prefill and decode requests (`runtime.rs` ≈:4256-4360). That would skip Pass 3 for a pure short-extend pass. With the flag on, A4 dispatches on the groups instead:
    - **G_se and G_mha both empty** (every row has q = 1): the existing pure-decode path (`generation_ops`, with its CUDA-graph MoE overlap), with G1's module at ⌈S/B⌉ (§4.2), (c), and the collectives;
    - **G1 and G_se both empty** (pure MHA): the existing context path, unchanged;
    - **otherwise,** including pure-prefill passes that contain short extends: A4's mix plan.
      - Pass 1 runs the non-attention `context_ops` sequentially at the pass's total tokens. vLLM runs such passes with piecewise graphs, so there is no `generation_ops` overlap.
      - Pass 2 runs G_mha (skipped if empty).
      - Pass 3 runs G1 and G_se, with the four DCP collectives **once** over N_dp = Σq over G1 ∪ G_se.

    `MixStepPlan::new` and `supports_mixed_ops` (`runtime.rs` ≈:642-670, ≈:1210-1240) use the same op-role predicate as (a), so `rank_operation_values`' slot folding stays aligned.
  - **Memo key (rev. 8, C2).** `rank_memo`'s `RankKey` hashes only the five aggregates and `var_prefill_length`. With the flag on, it also carries a 64-bit digest of the two lists, so passes with equal totals but different row splits do not alias. The cached value is the pass report (part (e)), so a hit returns the same counts. Flag-off keys are unchanged.
  - **G1:** the generation module at local KV ⌈S/B⌉ (§4.2), with (c).
  - **G_se, cold rows (past = 0; rev. 8, C3).** The context module at (b = rows, isl = q, prefix = 0), queried at h heads (`MlaModuleOp::query_context` already uses h). Its BF16 rows at isl ∈ {1, 16, 32, 64, 128, 256, 512} are measured FA-MLA silicon. Under DCP the attention runs over the row's own new tokens, so the h-head table is used without (c). Labeled `mla_cold_short_context_table`.
  - **G_se, warm rows (past > 0; rev. 8, C3).** The context module has **no prefix axis**: every BF16 row has `step = 0`, and a prefix query resolves to isl = q + c on the FLASH_ATTN branch. So it is not used. Over the r warm rows, with c_i = past_i + q_i and s′ = ⌈Σ_i⌈c_i/d⌉ / r⌉:
    - **projections/BMMs** for Σq tokens: P = M_gen(b = Σq, h, s_min);
    - **attention:** A = max( M̃_gen(b = r, s′) − M_gen(b = r, h, s_min), F ), where M̃ is the (c)-corrected h·d-head lookup (plain M_gen(h) at d = 1);
    - **FLOP floor:** F = 2 · Σ_i q_i·⌈c_i/d⌉ · (h·d) · (576 + 512) / peak_bf16, the absorbed-MLA FLOPs as `perf_database/mla.rs` ≈:737 counts them. peak_bf16 is the system YAML's dense BF16 tensor peak for the pinned BF16-KV tuples. For FP8 KV, A4 uses the same dtype-aware generation attention peak as AISim's MLA SOL model. F is d-independent per rank, as the work is: each rank runs h·d heads over 1/d of the KV.
    - T_se = P + A, labeled `mla_short_extend_composed`, plus `sol_floor` wherever F binds.
    - This avoids pricing one token of projections (the generation module at b = rows) and q× KV reads (the generation module at b = Σq). M1's short-extend cells (T ∈ {64, 128, 512} on 131,072) gate it. V-SHARE reports any M_gen batch beyond the measured grid (Σq up to 512·r).
  - **G_mha.** The context module, as AISim prices DCP1 prefill today. At d > 1, rows with past > 0 add AISim's aggregate `dcp_context_gather` (the gather approximation, below).
  - vLLM runs G1 and G_se as one varlen launch where A4 prices separate lookups, so the decode-path group is labeled `mla_decode_path_split_sum`.
- **(c) Module-head correction.** For a generation-module lookup at batch b and per-rank KV s′, with local heads h and gathered heads h·d:
  - T = M(b, h·d, s′) − max(0, M(b, h·d, s_min) − M(b, h, s_min)), floored at M(b, h, s′). **All four terms share the batch b.**
  - **s_min = 2** (rev. 8): the generation-module grid's smallest `seq_len` key. The loader indexes isl + step = 1 + 1 (`perf_database/mla.rs` ≈:1160), so s_min = 1 would extrapolate. A4 reads the smallest key from the loaded grid and asserts that it is 2 for the pinned data. The bracket is clamped at ≥ 0: one noisy negative bracket exists in `bfloat16/fp8_block` (h = 2, d = 2, b = 1). Gemini verified 0 negative brackets on all BF16/BF16 points, with the floor binding on 23–42% of points. The bracket is the projection/BMM excess of the h·d-head lookup, measured where attention is negligible. The floor holds because attention at h·d heads cannot be cheaper than at h heads over the same KV.
  - Labeled `dcp_module_heads_corrected`. It is a no-op at d = 1.
  - The context module is already looked up at h heads (`operators/mla.rs` ≈:225-257, verified by the review), so no correction applies there. S1-T1 records this.
- **(d) Tests**, with standalone engine fixtures (hand-built `ForwardPassMetrics` with lists, no SpotLab pricer), at d ∈ {1, 2, 8}:
  - **Routing:** every compiled op is priced exactly once per mixed pass (an op-count ledger), and no MLA module op appears in Pass 1.
  - **Decode-KV sensitivity:** on a mixed pass, raising decode KV strictly raises the step time, at DCP1 and DCP2.
  - **Collectives:** the four `*_dcp_*` ops are non-zero on mixed and decode-only DCP2 passes, and absent at DCP1.
  - **Partition:** a 512-token extend with context is in the decode group; 513 is not; a cold 64-token row is in the decode group alone, and may enter either group beside a 1,024-token row depending on the reordered positions; a one-token prefill chunk with context is in the decode group.
  - **Head correction:** the identity at d = 1; the floor; the ≥ 0 clamp; s_min = 2; recomputation from the recorded lookups.
  - **Dispatch (rev. 8):** a pure short-extend pass (one row, T = 64, past = 131,072) and a lone cold short row each take the mix plan, with non-zero DCP collectives at DCP2; an all-q = 1 pass takes the generation path; a pure-MHA pass is bit-identical to the flag-off context path.
  - **Memo (rev. 8):** two passes with equal aggregates but different lists (e.g. two extends of 512 + 512 vs 64 + 960 on equal prefixes) price differently, and a repeated pass returns identical time and counts.
  - **Short extends (rev. 8):** the cold rule hits the measured isl rows exactly; the warm rule's P, A and F are recomputed from the recorded lookups; F binds where expected.
  - **Partition ordering (rev. 8, M4):** `[decode, cold 64, cold 1,024]` in both arrival orders gives S1-T1's recorded split.
- **(e) Pass report (rev. 8, M2).** `Engine::forward_pass_report(&metrics) -> Result<PassReport>`. `PassReport` holds `time_ms`, plus, with the flag on, the counts: `g1_rows`, `se_cold_rows`, `se_warm_rows`, `mha_rows`, `cold_short_moved`, `head_corr_calls`, `head_corr_floored` and `se_floor_bound`. `forward_pass_time_ms` returns `report.time_ms`, so its signature and value are unchanged. The memo stores reports.
  - **Legacy identity:**
    - Every spec without MLA-module ops (GQA, DSA, DeepSeek-V4, GLM-5.3-Flash) prices bit-identically to unpatched AISim on the S1-T1 metric set.
    - MLA-module specs without the flag change only on mixed passes; their prefill-only and decode-only steps are bit-identical.
  - **Regression probe (rev. 7.1):** `mix_routing_probe.py`'s cells, as a test. Kimi-K2.5 and DeepSeek-V3 non-CP: the mixed step strictly increases with decode context over {1k, 16k, 64k, 256k}. At each context it is ≥ the pure-decode step and ≥ the pure-prefill step. Llama-3.1-70B: bit-identical to the pinned values.

**Decode (MQA), as vLLM runs it at DCP-d** (V-OPS checks A4's emission against this):
1. `query_gather` of the absorbed queries over the DCP group (h·d heads); `VLLM_USE_DIRECT_DCP_Q_GATHER=0` makes it an NCCL all-gather (§6 `launch_env`).
2. FA-MLA over the local stripe; MLA counts the current token (§4.2).
3. `cp_lse_ag_out_rs` (`ag_rs`; `dcp_comm = a2a` is refused).

**Warm prefill on the MHA path: a stated approximation (`mla_context_gather_aggregate`).**
- **vLLM** (`_context_parallel_compute_prefill_context`, `mla_attention.py` ≈:3037-3260) processes the cached context in **chunks**. The chunked-prefill workspace is min(max(8·max_model_len, 4·max_num_seqs·block_size), 64Ki) tokens (`determine_chunked_prefill_workspace_size`, ≈:2298). For each chunk it:
  1. gathers each rank's local stripe, **padded** to the maximum local length;
  2. runs `dcp_manager.kv_gather`, an all-gather of the padded latents (`VLLM_USE_DIRECT_DCP_KV_GATHER=0` pins NCCL);
  3. reorganizes the result into token order;
  4. up-projects it with `kv_b_proj`;
  5. runs non-causal chunk attention with the prefill backend;
  6. merges into the running result.

  After the last chunk it merges with the suffix attention (`merge_attn_states`).
- **AISim** prices the DCP1 MLA context graph plus **one aggregate `dcp_context_gather`** of the unpadded stripe bytes (`operators/attention.rs` ≈:214).
- **Consequences.** Within one chunk AISim differs only by padding bytes and per-chunk launch overheads. Across chunks it misses the per-chunk collectives, padding, `kv_b_proj` launches and merges. S1-T1 pins a 65,536-token workspace with 65,536 local rows at DCP1 and 32,768 at DCP2. A single 32 Ki-token prefix takes one chunk at both widths. A single 128 Ki-token prefix takes two at both widths. V-OPS checks AISim's ops against S1-T1's **documented deviation list**.
- **Gate.** M1 contains warm cells at P = 32k (one chunk) and P = 128k (two chunks at DCP1), the short-extend cells, and mixed cells (§8). If any of them fails the M1 criteria, **S1-MC** models the chunk graph (per-chunk padded all-gathers, `kv_b_proj` and merges), as an A4 extension. It is sized M and is scheduled only if the gate fails. Until then, results carry the label.

**No A3 for MLA.** S1-T1 and S1-T2 confirm the absence of pass-wide coupling in the MLA emitted-op audit. The GQA FlashAttention path is in §10.0.

### 4.4 Measured, fallback and extrapolated shares

- S1-T2 records, per op and per **actual lookup shape**, whether the value came from silicon inside the grid, a silicon fallback lane, or extrapolation. The shapes are:
  - the §4.2 decode-path lookup at ⌈S/B⌉, and A4's short-extend context-module lookups (§4.3);
  - h·d heads, and the h-head and h·d-head module lookups behind A4's head correction (§4.3);
  - warm-prefill context lookups with P > 16k (MLA, §4.3), and in slice 1b both lookups of the difference rule (§10.0);
  - NCCL buffer sizes.
- `measured_frac` is computed from these shapes, not from the DCP1 shapes.
- **Known limits:** prefill silicon ends at 16,384 tokens and decode at KV 65,535 with batch ≤ 8 (arch §12.5).
  - DCP moves the per-rank decode KV toward the grid. Batch extrapolation is unchanged.
  - Gathered query heads h·d may lie outside the measured head counts. That is reported per tuple.

**Label.** `timing_label = "dcp_composed"`. The role's approximation tags are recorded in `manifest.cp.approx`:
- `dcp_stripe_ceil_mean` (§4.2);
- for MLA, also `mla_decode_path_split_sum`, `dcp_module_heads_corrected` (d > 1) and `mla_context_gather_aggregate` (§4.3), plus the audit's `moe_layer_count_61` (61 MoE layers priced against 60 + 1 dense; identical at every width);
- for GQA (slice 1b), `noncausal_by_difference` and `fa_varlen_split_sum` (§10.0).

Every op is a table lookup, an NCCL-table lookup, A4's labeled head correction, or (slice 1b) the labeled difference rule. The integration check (V-INT) establishes only parity, not accuracy.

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
- **`weights_r` comes from itemized weights, never from AISim's estimate (rev. 7, M4).** For Kimi it is the audit's 77,124,904,416 B per rank (`cp_mla_audit.md` §A2: 76.18 GB text, 0.94 GB vision replicated). AISim's `weights_bytes` (71.28 GB) overstates the pool by ≈ 11%. S1-K1 computes `workspace` and `activations_r` explicitly and records their source.
- **AISim's `num_gpu_blocks` is never used at dcp > 1.** `estimate_num_gpu_blocks` divides per-token bytes by d and then counts blocks of `B_phys`, not `B_sched`, so at `dcp_size = 8` it returns ≈ 8× the logical blocks (≈ 64× tokens if multiplied by `B_sched`). S1-K1 may read its memory breakdown, but the block count always comes from the formula above. A negative test asserts that S1-K1's DCP2 and DCP8 `kv_blocks` match the formula and **not** AISim's return value. The audit's helper gains a `B_phys` parameter, since its figures are at 64.
- [approx] At `B_phys` 16 the token counts match the audit's to within one block: ≈ 0.754 M at DCP1 and ≈ 1.50 M at DCP2.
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
id = "kimi-k2.5.h200.tp8.dcp2"
checkpoint = "moonshotai/Kimi-K2.5"
checkpoint_revision = "94b44e57<full sha from S1-C1>"
precision = "int4-experts"            # routed experts int4 g32; attention, shared expert, dense MLP bf16
gpu = "h200_sxm"
instance_types = ["p5en.48xlarge"]
tp = 8
ep = 8
dcp = 2
pcp = 1
role = "aggregated"
backend = "FLASH_ATTN_MLA"
mla_prefill_backend = "FLASH_ATTN"
b_phys = 16
kv_dtype = "bfloat16"
runner = "v1"
connector = "none"
interleave = 1
dcp_comm = "ag_rs"
prefix_caching = true
launch_env = { VLLM_USE_DIRECT_DCP_Q_GATHER = "0", VLLM_USE_DIRECT_DCP_KV_GATHER = "0" }
patches = ["A1", "A4"]                # AIC patches the timing artifact must have been compiled with
artifact = { bin_sha256 = "<written by S1-K2>", systems_digest = "<written by S1-K2>", aisim_commit = "8d4c500a", aisim_data_rev = "c231f32b", aisim_system = "h200_sxm", aisim_backend = "vllm", aisim_backend_version = "0.32.0" }
launch = { status = "none", log_sha256 = "", config_dump_sha256 = "", date = "", m1_records = [] }   # mutable; excluded from row_digest
status = "source_checked"           # source_checked | launch_verified | excluded; mutable; excluded from row_digest
evidence = ["https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/v1/attention/backends/mla/flashattn_mla.py", "docs/design/cp_mla_audit.md"]   # excluded from row_digest
```

- **Fail closed.**
  - A CP shape is feasible only if a tuple matches **every** key.
  - An unknown key, schema, version or class raises.
  - A row with `status = "excluded"` never matches.
- **Each key has exactly one binding class**, declared in the schema (round-3 M2). A key without a class is a loader error.

  | Class | Keys | Checked against |
  |---|---|---|
  | *artifact* | checkpoint, checkpoint_revision, precision, gpu, tp, ep, dcp, pcp, kv_dtype, dcp_comm, patches, `artifact.*` (including `aisim_system`, `aisim_backend`, `aisim_backend_version`); slice 1b adds `dcp_skip_rule` | The trusted digest, plus the decoded spec wherever it exposes the key (§9.3) |
  | *run* | instance_types, role, b_phys, interleave, prefix_caching | The resolved run config: `[candidate.aggregated]`, `[engine]` (aggregated candidates keep engine keys directly on `[engine]`, §9.1), the cache settings and the policy |
  | *launch* | engine_version, backend, mla_prefill_backend, runner, connector, `launch_env`; slice 1b adds fa_version | These describe the vLLM deployment, which a simulation cannot observe. Slice 1 hard-requires `runner = "v1"` and `connector = "none"` in both loaders, and `engine_version` must equal the experiment's `backend_version`. For `launch_verified`, run-class and launch-class keys are checked against the launch's **effective-config dump** (§9.3) |

  The mutation test mutates each key in turn and expects refusal at its class's check.
- **Canonical row digest (round-4 M3c).**
  - `row_digest` is the sha256 of the row serialized canonically: JSON, sorted keys, UTF-8.
  - It **excludes** the mutable promotion fields `launch` and `status`, and `evidence` (doc links), so link updates do not invalidate promotion (rev. 7).
  - The values of `artifact.bin_sha256` and `artifact.systems_digest` are excluded by serializing them as empty strings. This preserves the original row digests when S1-K2 fills the slots. Artifact binding checks the actual digest values separately.
  - M1 records bind `row_digest`, and rows store record hashes in `launch.m1_records`, so there is no hash cycle.
- **Status gates.**
  - `source_checked`: every vLLM validator in §1.1 passes on paper, and the backend vLLM's selector would choose is documented. Allowed for non-headline (sensitivity) results only.
  - `launch_verified`: a pinned launch log for **that exact tuple**, from M1 (its sha256 is in `launch`). Required for headline. Evidence does not transfer between tuples: a p5 launch does not promote the p5en row.
  - `excluded`: kept with its reason, e.g. g7e/SM120, `b12x` has no DCP.
- **Backend flags** (`supports_dcp`) are necessary, not sufficient. Each row names the selected backend for the exact GPU, block size, dtype, checkpoint, runner and connector.
- **Parity.** The planner (Python) and driver (Rust) both load the file. A CLI test plans a CP candidate, runs `spotlab-run --check` on it, and mutates each key to confirm both sides refuse the same set.
- **Slice-1 rows:**
  - **Kimi-K2.5 TP8/EP8 on h200_sxm (p5en), FA-MLA, `b_phys` 16:**
    - DCP1 and DCP2, the M1 pair;
    - DCP4 and DCP8, sensitivity rows.
  - **DeepSeek-V3 TP8/EP8 on h200_sxm:** DCP1 and DCP2, `excluded` (fallback not triggered).
  - **Drift on main (S1-C1):** the existing `tools/planner/cp_support.toml` Kimi rows predate rev. 6. They lack `mla_prefill_backend`, `artifact.*`, `config_dump_sha256`, `m1_records`, `launch_env` and a `dcp = 1` row, and say `precision = "int4"`. S1-C1 rewrites them to this schema.
- **Slice-1b rows:** Qwen3-235B-2507-FP8 TP8 DCP{1,2} on h100_sxm and h200_sxm, plus l40s (g6e.48xl) as a feasibility row (§10.0).
- **g7e/SM120:** `excluded`.

---

## 7. Search and feasibility (slice 1)

- **Shape** gains `dcp` on the **aggregated role only**.
- `dcp ∈ {1} ∪ {d | d divides TP, the GQA rules (TP > H, d ≤ TP/H, (n_q/H) mod d = 0) or MLA (d ≤ TP), and an exact cp_support tuple}`.
- `dp_attention = false`. No speculation with dcp > 1 in slice 1: MTP-with-CP interleave rules (`supports_mtp_with_cp_non_trivial_interleave_size`) are left for a later row.
- Static drops for dcp > 1: `migrate_*` policies (§5).
- **AWS feasibility gates.** These are planner reasons, using integer-block capacity from §5.
  - **Kimi-K2.5 on p5en (slice 1):** TP8/EP8 at DCP ∈ {1, 2, 4, 8}, gated by G-KIMI (`cp_mla_audit.md`):
    - (i) AIC coverage at INT4 experts: **passed**;
    - (ii) tightest-rank shard memory, vision tower included: **passed**;
    - (iii) a pinned launch at the exact tuple (S1-F2): pending M1.

    [approx] Each rank carries 77.12 GB of itemized weights, which leaves ≈ 53 GB of KV at 0.9 utilization. At 61 layers × 576 × 2 B = 70,272 B per token per rank, that is ≈ 0.75 M tokens at DCP1 and ≈ 1.50 M at DCP2 (audit §B4). S1-K1 recomputes this at `B_phys` 16.
  - **Kimi-K2.5 and DeepSeek-V3 on p5 (H100):** no fit at TP8; rejected.
  - **DeepSeek-V3 on p5en:** fallback, not triggered (OQ 12).
  - **p5e:** unpriced, rejected.
  - **Slice 1b:** the Qwen3-235B gates on p5, p5en and g6e are in §10.0.
- **Admissible workload.**
  - Every DCP comparison uses the same checkpoint, precision and admissible request set.
  - A request is admissible iff prompt + max output tokens ≤ `max_model_len` and fits one replica at the **smallest** dcp in the comparison.
  - Exclusions are reported per cell.

---

## 8. Validation (M6)

Each check names its owner WP and acceptance criterion. None can pass a wrong mechanism on its own.

| # | Check | What it can and cannot establish | Owner | Accept |
|---|---|---|---|---|
| V-INT | SpotLab `AisimPricer` vs **one** direct AIC `forward_pass_report` call on the same `ForwardPassMetrics`. For active DCP, the metrics are built by hand: true aggregates plus lists, assembled independently from a brute-force token→rank map (rev. 8: single call; no encoded aggregate). Time and the A4 counts are compared | integration parity only | S1-R (active DCP: S1-DP) | bit-identical |
| V-OPS | **Emitted-op audit** of every final artifact (S1-K2), against S1-T1's source-derived expectation. **MLA (slice 1):** A4's routing ledger (every op once per pass); the decode-path group checked exactly against vLLM (Q gather, FA-MLA over the stripe, the `ag_rs` combine, collectives once over N_dp); the partition on S1-T1's row fixtures; the head-correction inputs. The MHA path is checked exactly against **AISim's documented structure**, with vLLM's deviations listed rather than asserted equal: per-chunk padded gathers, `kv_b_proj` and merges (§4.3). **GQA (slice 1b):** the §10.0 op table per FA version. Also buffer sizes, dtypes and the stripe rules (§4.2) | structure only | S1-T2 | exact against the stated expectation |
| V-SHARE | Measured, fallback and extrapolated shares at the actual lookup shapes, **including the §4.2 decode-path lookup, A4's short-extend and head-correction lookups**, the MLA warm-prefill lookups (§4.3), and in slice 1b both lookups of the difference rule (§10.0) | coverage honesty | S1-T2 | reported per tuple; Rv1 needs the report |
| V-CAP | **Blocks:** the observed `num_gpu_blocks` vs SpotLab's `kv_blocks`, at the exact tuple and `gpu_memory_utilization`. **Tokens:** the logged "KV cache size: N tokens" is recomputed **from the observed block count** with vLLM's formula: `get_kv_cache_capacity`, `v1/core/kv_cache_utils.py` ≈:2300, i.e. ⌊num_blocks / ⌈max_memory_usage_bytes / page_size_bytes⌉ × max_model_len⌋. It must match the log exactly. SpotLab's predicted token figure (the same formula on predicted blocks) is reported beside it, not compared | capacity at that tuple only. #24864's 1,723,584 tokens is a reference point | S1-F3 | blocks ±5%; recomputed tokens = logged tokens, exactly |
| **M1** | **Measured vLLM 0.32.0 session per tuple pair** on the shared grid. Slice 1: Kimi-K2.5 DCP1 vs DCP2 on p5en, FA-MLA, direct DCP gathers off, about 2–3 h; **budget decided later** (owner). Slice 1b: p5 and p5en | **the headline gate, for the measured tuple pair and the bound artifacts only** | S1-F2 (session), S1-F3 (acceptance) | On every executed shared cell: timing within ±15% median / ±25% p90; the DCP-d/DCP1 ratio's direction correct and its magnitude within ±15%. Equal-S ragged cells are held to the same per-cell criterion |

**AISim reference for MLA-module specs (rev. 8.1; §4.3 (a)).** These checks run against pinned AISim + A1 + A4. Each side of a comparison uses the same patched build, so they still check the integration:
- **V-INT;**
- **the failure-free consistency check** (arch.md §9: `tools/validation/ff_compare.py`, `spotlab-run --mode ff` vs `aisim predict --stack engine`), whose AISim side must be the A4 build;
- **V-OPS** (S1-T2), against A4's emitted-op expectation;
- **the coverage mixed-step probe point** (`tools/coverage`, SDK `mixed_step_breakdown_with`).

Only the S1-A4 impact note and `mix_routing_probe.py` compare against unpatched AISim, by design. Non-MLA specs, and MLA prefill-only or decode-only steps, remain bit-identical to unpatched AISim under every check.

**Pass-wide cell feasibility** (S1-F1). Each tuple's feasibility is evaluated from the launch's **effective-config dump** (§9.3): first with the predicted `kv_blocks` and the planned engine args, then again with the observed values before acceptance.

**A cell** is one fixed pass composition: decode rows with starting lengths k_i, cold prefill rows (T_j new tokens) and warm prefill rows (P_j cached, T_j new).
- The benchmark holds each cell for **w warm-up steps, then h_steps measured steps**. Both are pinned in the grid file; the defaults are w = 4 and h_steps = 16.
- Decode rows advance one token per step.
- Prefill rows run their single pass with `max_tokens = 1` and are measured on that pass only. In a mixed cell the benchmark therefore submits **fresh** prefill requests for every step (same T_j and P_j), so each measured step has the cell's composition.
- **Sampling reserve.** Speculation is off, so each decode row reserves exactly one slot per step (the token being computed, already counted in k), with no lookahead.

A cell is feasible for a tuple iff every clause holds:
- **Blocks:** Σ_decode ⌈(k_i + w + h_steps)/B_sched⌉ + Σ_prefill ⌈(P_j + T_j)/B_sched⌉ ≤ `num_gpu_blocks` − 1.
  - The −1 is the pool's reserved null block (`BlockPool.null_block`, `v1/core/block_pool.py` ≈:187).
  - Each request is rounded separately.
  - Under full-sequence admission, every prefill row's full input must fit when it is admitted; this clause covers that.
  - A warm row's prefix is counted once, in that row. Its warm-up request has finished, and its blocks sit in the cached pool.
- **Sequences:** (#decode rows + #prefill rows) ≤ `max_num_seqs`. A mixed cell's prefill rows are extra sequences.
- **Token budget:** Σ T_j + #decode ≤ the **resolved** budget, `max_num_scheduled_tokens`. The scheduler uses `scheduler_config.max_num_scheduled_tokens` and falls back to `max_num_batched_tokens` (`v1/core/sched/scheduler.py` ≈:137).
- **Long-prefill threshold.** It applies only when it is **> 0** (0 means disabled) and more than one request is eligible, including its adaptive floor (scheduler ≈:640-655).
  - If it is enabled, every T_j must be ≤ its effective value; otherwise vLLM chunks the prefill and the cell is infeasible.
  - Slice 1 sets it to 0.
- **Length:** P_j + T_j + 1 ≤ `max_model_len`, and k_i + w + h_steps ≤ `max_model_len`.
- **Warm prefix hit:** P_j is a multiple of **both** tuples' `B_sched` (their lcm: 32 for Kimi FA-MLA DCP1/DCP2, whose `B_sched` are 16 and 32), because vLLM caches only full blocks.
  - The execution record checks that the observed hit (the request output's `num_cached_tokens`) equals P_j on both tuples.
  - A cell whose observed hit differs does not count as warm.

**Shared grid** (S1-F1; checked into the evidence before the session).
- **Decode:** k ∈ {1k, 32k, 128k, 250k} × b ∈ {1, 2, 4, 8, 16, 32} ∪ {b_max(tuple, k) for both tuples}. b_max is a tuple's largest feasible batch at that k. Capacity maxima such as **3 at 250k** are therefore measured cells, not skipped values.
- **Ragged decode (rev. 7, C4).** Only **equal-S pairs**: uniform vs ragged, with the same b and S, generated from actual stripe sums under the tuple's family rule. AISim predicts the same time for both, so the measured difference is the uniform-batch error. Each cell is held to the ±15% / ±25% criterion. For each k ≤ 128k and b ∈ {2, b_max}:
  - S stays equal across decode steps iff every k_i ≡ k (mod d), so pairs are built that way, and S is still recomputed at every measured step.
  - **Different-S pairs are dropped.** At interleave 1, |ΔS|/S ≤ (d−1)/k̄ at any single step, and over any d consecutive steps the stripe sums of equal-Σk batches are equal. No pair can keep a ≥ 5% gap. Stripe skew becomes material only under block interleave (slice 2, §10.1).
- **Batch-1 decode (audit B6.4):** b = 1 at every k, on both tuples. Gathered heads fill more of the kernel tile at DCP2 than at DCP1, a latency mechanism AISim sees only through its table.
- **Prefill:**
  - cold T ∈ {2k, 16k};
  - warm T ∈ {2k, 16k} × P ∈ {32k, 128k}. 32k is one context chunk and 128k is two at DCP1 (S1-T1 pins the count at DCP2). Both are multiples of 32.
  - **Warm short extends (rev. 7, audit B2/B5 #7):** T ∈ {64, 128, 512, 1024} on P = 131,072. 64–512 take the decode path (A4's short-extend rule); 1,024 takes the MHA path. They bracket the threshold at both widths.
  - T = 64k is used only if it fits the token budget unchunked.
- **Mixed:**
  - one cold prefill + one warm prefill + b decodes, at the shared b;
  - **MLA:** a decode-path mixed cell (one 128-token extend on P = 131,072 with b decodes) and the same with one added cold 2k prefill, which moves a cold short row across the partition (§4.3);
  - **GQA (slice 1b):** a decode-only cell containing a zero-context row (k = 1).
- **A cell is shared** iff it is feasible for both tuples.
  - Only shared cells enter timing acceptance and ratios.
  - Cells feasible for one tuple only are capacity results.
  - Infeasible cells are listed with the failing clause.
- **Non-empty coverage.** Each claimed mechanism class must have at least one shared cell:
  - GQA (slice 1b): plain cold; decode uniform; decode ragged; warm prefill; mixed cold + warm + decode; a zero-context row in the DCP branch.
  - MLA (slice 1): decode uniform (including b = 1); decode ragged (equal-S); one-chunk warm prefill; multi-chunk warm prefill; warm short extend on each side of 512; mixed; decode-path mixed.

  A grid that leaves any class empty fails M1; it does not pass vacuously.
- **Kimi on p5en** (exact, `tools/validation/cp/mla_memory.py` at `B_phys` 16, no multicast; review-verified): 47,146 blocks = 754,336 tokens at DCP1, and 47,112 blocks = 1,507,584 tokens at DCP2. At 250k (with w + h_steps), b_max is 2 at DCP1 and 5 at DCP2, so the shared set is {1, 2}. S1-F1 recomputes these from S1-K1 and replaces the p5-era stub `tools/validation/cp/m1_grid.py`.
- [approx] **Slice 1b, Qwen on p5:** the shared set at 250k is {1, 2, 3}, with b = 6 a DCP2 capacity result.
- **Execution record.** Each required cell records:
  - executed = true;
  - the measured step-time samples;
  - the engine's scheduled batch at each step, which proves the composition held;
  - the observed `num_gpu_blocks` and, for warm rows, `num_cached_tokens`;
  - the per-step stripe sums S of ragged pairs;
  - the observed decode/prefill split per step, where vLLM logs it (debug metadata), for the partition cells.

  A required cell that did not execute fails M1.
- **Logs:** `num_gpu_blocks`, the KV-size line, the selected attention backend and FA-version lines, the MoE method line (humming WNA16, audit caveat 3), the absence of any `Using direct symmetric-memory DCP` line, and the full engine args and environment, all hashed into `launch.log_sha256`.

**Comparison record (S1-F3).** `m1_record.json` binds:
- both tuple ids and each row's canonical `row_digest` (§6), which excludes `launch`, `status` and `evidence`;
- both launches' effective-config dump hashes;
- both artifacts' trusted digests (`artifact.bin_sha256`, `artifact.systems_digest`), plus the AISim commit, data revision and patches;
- the sha256 of the grid file and of both launch logs;
- the SpotLab commit that produced the predictions;
- per-cell predictions, measurements and verdicts.

Its sha256 is appended to **both** rows' `launch.m1_records` as `{pair, sha256}`.
- **One record per pair.** A DCP1 baseline shared by several widths (DCP2, 4, 8) holds one record per pair.
- **Baseline promotion is per pair.** The baseline is headline-eligible only as the baseline of a pair that has a passing record.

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
- **Engine keys go on `[engine]` (rev. 7, M1).** Aggregated candidates keep their engine keys directly on `[engine]`; `driver/config.rs` rejects `[engine.<role>]` subtables for them. So `[engine]` gains:
  - `b_phys` (only when it differs from the existing 16; FA-MLA rows do not write it);
  - `cp_tuple = "<cp_support id>"` (for every candidate of a declared CP axis, DCP1 included; absent otherwise).
- Slice 2 (P/D) puts the per-role equivalents in `EnginePins`.

### 9.2 experiment.v3 `[search.aggregated]`

- `dcp = [1, 2]` or `"legal"` (every d with an exact tuple). Absent means [1].
- `dcp` under `[search.prefill]` or `[search.decode]` is refused in slice 1.

### 9.3 Timing-artifact binding (M9; round-2, round-3 and round-4 M2)

**Declared DCP must equal compiled DCP, for every AISim spec (round-4 M2a, critical).**
- **The gap.** The CP gate below is entered only when a run declares `dcp` or `cp_tuple`. A run that declares neither could still load a DCP2 `.bin`.
- **The rule.** For **every** role with an AISim spec, CP or not, the loader decodes the spec and requires:
  - compiled `dcp_size` (None ≡ 1) to equal the declared `dcp` (absent ≡ 1);
  - compiled `cp_size.unwrap_or(1)` to equal the declared pcp (1 in slice 1). `compile_engine` writes `cp_size = Some(1)`, so a None-only rule would refuse every spec;
  - the per-op `dcp_size` and `cp_size` of every attention, MLA-module and `*_dcp_*` op to agree with the engine-level values, since AISim's per-op math reads the op fields (`perfmodel/config.rs` ≈:275-286).
- **Shared validation (rev. 7, M1).** `RunConfig::validate(&self)` stays pure. A new `validate_run_artifacts(&cfg, &base) -> Result<BoundArtifacts>` does the file I/O: it reads and hashes each spec once, decodes it, and runs every §9.3 check. Both `spotlab-run` (before `load_pricers`) and the new **`spotlab-run --check <run.toml>`** call it. `--check` decodes specs (bincode only, with no perf-database load), prints the bound identity and exits 0 or non-zero.
- **No bypass through `--mode ff` (rev. 7, M1).** `ff.rs` builds its pricer with `AisimPricer::from_spec_file`, outside `RunConfig`. So:
  - the plain constructors (`from_spec_file`, `from_spec_bytes`) refuse any spec whose compiled dcp or cp is > 1, or that carries the A4 flag;
  - the only way to build a CP pricer is `AisimPricer::from_bound(BoundArtifacts)`, which `validate_run_artifacts` returns;
  - `--mode ff` with a CP spec therefore fails with "CP specs need a run config with a `cp_tuple`".
- **Legacy specs pass unchanged:** `dcp_size` is None and no `dcp` is declared, so the goldens are unaffected. S1-R's golden `--verify` confirms this.

**Active DCP needs a tuple, everywhere.** Any role with dcp > 1 or a `cp_tuple` is refused unless **both** hold:
- it has a `cp_tuple` naming a non-excluded row, plus an engine `spec` and `systems` (on `[engine]` for aggregated candidates, §9.1);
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
1. **Hash once, build from the same bytes.** It reads the `.bin` once into memory, hashes those bytes and compares the hash with the row's `artifact.bin_sha256`. It then builds the engine from **that same buffer** through `AisimPricer::from_spec_bytes`' code path (`spotlab/src/pricer.rs` ≈:39), reached via `from_bound`. The file is never read twice.
2. **Effective systems tree.**
   - **Embedded path.** It decodes the spec and reads `engine.systems_path`. AIC honours an embedded path ahead of the supplied root (`runtime.rs` ≈:1801), so CP artifacts must have **no** embedded `systems_path`. S1-K2 compiles without one, and a present value is refused.
   - **Input closure (rev. 7, M2).** AISim's loader (`PerfDatabase::load_with_resolver`, `perf_database/mod.rs` ≈:529; `source_resolution.rs`) has four resolution channels: the primary tree, `reuse.yaml` donors, earlier same-backend versions, and cross-backend fill gated by `<systems_root>/perf_data_reuse_manifest.yaml`. Sidecar markers (`collection_meta.yaml`, `INCOMPLETE.txt`, `SHARED_LAYER_REUSE.txt`) also steer it. Enumerating channels is fragile, so the closure is taken wholesale:
     - `data_dir` in `<systems_root>/<system_name>.yaml` must be **relative** and resolve **inside** `systems_root` (no absolute path, no `..` escape, symlinks resolved first);
     - `systems_digest` is a sorted manifest of (relative path, size, sha256) over: the system YAML; `perf_data_reuse_manifest.yaml`, or the literal entry `absent`; and **every file** under `<systems_root>/<data_dir>`;
     - the comm trees live under `data_dir` at the pin; S1-K1 confirms this, and any comm root outside it is added to the manifest explicitly.
   - **External data is refused in slice 1.** A spec with `fpm_parquet_path` set, or with a forward model other than Operations, is rejected.
   - **Data revision.** `aisim_data_rev` is **provenance only**: recorded in the row, the sidecar and `manifest.cp`, never checked at load. AISim's `.aisim-default-systems.json` holds a machine-local path and exists only in its auto-staged cache, so it cannot be checked portably. The binding is `systems_digest`.
3. **Compiled layout.** It checks every artifact-class key that the decoded spec exposes against the row:
   - model `dcp_size`: None at d = 1, Some(d) otherwise; per-op `dcp_size` / `cp_size` as above;
   - tp, moe_ep and pcp;
   - quant modes (GEMM, KV, FMHA);
   - `dcp_comm`, **derived from the emitted collective op kinds**, since it is not a field of `spec.engine`: at dcp > 1, `*_lse_all_gather` + `*_out_reduce_scatter` with no `*_out_all_to_all` is `ag_rs`, and an `*_out_all_to_all` op is `a2a` and is refused. At dcp = 1 there must be **zero** `*_dcp_*` ops (AISim emits none, `base.py` ≈:497). In slice 1b, also `dcp_skip_rule`;
   - the A4 `extra` entries (`spotlab.mla_vllm_partition = "1"` and the threshold, required on every slice-1 `cp_tuple` artifact, DCP1 included, and absent otherwise) and the A3 marker (slice 1b, GQA);
   - **the compiled predictor identity:** `engine.system_name`, `backend` and `backend_version` must equal `artifact.aisim_system`, `artifact.aisim_backend` and `artifact.aisim_backend_version`.

   S1-K1 lists the keys the decoded spec exposes. Keys it does not expose are pinned by the digest alone, and that list is recorded in the schema.
4. **Run-class keys** are checked against the resolved run config (§6).
5. **Fail early.** Any mismatch, missing file or missing field fails before the engine is built. The error names the field and its class.

**Launch evidence for run- and launch-class keys (promotion only, round-4 M2c).** Run-config equality establishes only what the simulator was told. Before a row becomes `launch_verified`, S1-F2 must show that vLLM ran the same configuration.

The benchmark script (offline `LLM` API) writes an **effective-config dump** after engine start. It is hashed into `launch.config_dump_sha256` and the M1 record, and contains:
- `parallel_config`: tp, ep, dcp, pcp, and `cp_kv_cache_interleave_size` (the interleave);
- `cache_config`: `block_size`, `enable_prefix_caching`, `cache_dtype`, `num_gpu_blocks`, and the KV-cache group's effective block size (= `B_sched`);
- `model_config`: model id, the resolved revision (the HF snapshot commit of the loaded weights), dtype, quantization and `max_model_len`;
- the selected attention backend and MLA prefill backend class names (in slice 1b, the FA version), and each attention builder's `reorder_batch_threshold` (512 for FA-MLA at both widths);
- the process environment's `VLLM_USE_DIRECT_DCP_Q_GATHER` and `VLLM_USE_DIRECT_DCP_KV_GATHER` (`launch_env`), and whether `direct_cp_enabled` resolved true;
- `scheduler_config`: the resolved `max_num_scheduled_tokens`, `max_num_seqs` and `long_prefill_token_threshold`.

S1-F3 checks every run-class and launch-class key of both rows against the dump. In particular, `b_phys` is the backend's kernel block, `B_sched` = `b_phys`·d, and `checkpoint_revision` is the snapshot commit. Any mismatch fails promotion. The logged lines (backend, KV size) are cross-checked against the dump.

**Negative tests (S1-R):**
- **Compiled-only DCP (round 4).**
  - A run config with **both** `dcp` and `cp_tuple` removed but a DCP2 `.bin` as its spec is refused by `spotlab-run` and by `--check` (declared 1 ≠ compiled 2).
  - Likewise, a DCP1 `.bin` under a declared `dcp = 2` is refused.
  - **`--mode ff` (rev. 7):** a DCP2 `.bin`, and an A4-flagged DCP1 `.bin`, passed to `spotlab-run --mode ff` are refused by the plain constructor.
  - **`cp_size`:** `Some(1)` passes; `Some(2)` is refused. A spec whose engine says dcp 2 while one op says `dcp_size = 1` (or the reverse) is refused.
  - **`dcp_comm`:** a spec with an `*_out_all_to_all` op is refused.
  - **`--check`:** every negative test here is also run through `spotlab-run --check`, with the same exit status and field name.
- **External data and closure:**
  - a spec with `fpm_parquet_path`;
  - a `data_dir` that is absolute or escapes the root;
  - a changed, added or removed `perf_data_reuse_manifest.yaml`;
  - a changed file anywhere under `data_dir`, including a cross-backend donor tree and each sidecar marker;
  - a changed system YAML.
- **Predictor identity:** a mutated compiled `system_name`, backend or backend version.
- **Tuple removed.** An active-DCP run config with its `cp_tuple` removed is refused by `spotlab-run`, by `--check`, and by the non-AISim build. The last is a `#[cfg(not(feature = "aisim"))]` unit test, run in S1-R's test matrix via `tools/cargo_shared.sh … --no-default-features`.
- **Stale pair.** A DCP1 `.bin` with a sidecar regenerated to match it, placed under the DCP2 name: the row digest does not match.
- **Systems swap.** A systems root with one data file changed; an artifact with an embedded `systems_path`.
- **Missing artifacts.** A missing `.bin`, sidecar or systems tree.
- **Excluded row.** A `cp_tuple` naming an `excluded` row.
- **Key mutation.** Each key mutated in turn, in the row, in `run.toml` and in the sidecar, with refusal at that key's class check (§6).
- **Bytes.** An in-memory test that the engine is constructed from the hashed buffer, with no second read.
- **Roofline.** A CP role without a spec.

**DCP1 baseline inside a CP comparison.**
- When an experiment declares a CP axis, the planner binds **every** candidate of that axis, DCP1 included, to its own `cp_support` row (`dcp = 1`) and writes `cp_tuple` into `[engine]` (slice 1 is aggregated; §9.1). That subjects the baseline to the same digest and tuple checks.
- Its compiled `.bin` is a dcp = 1 spec (`dcp_size = None`) **with the A4 flag**, so its bytes and digest differ from the legacy artifact's by design: both sides of a CP comparison are priced by the same patched graph. The run config also differs (the added `cp_tuple` key):
  - `run_id` hashes the whole run config (`manifest.rs`), so it differs automatically.
  - **`candidate_id` (rev. 8, M3).** Rust `manifest::candidate_id` and Python `_id_table` (`tools/planner/plan/candidates.py`) hash `[candidate]`, `[roles.*.spec]` and `[policy]`, not `[engine]`. So both are extended the same way: when `[engine].cp_tuple` is present, it is inserted as `candidate.cp_tuple` before hashing, exactly as `spec` is today. Absent, nothing changes, so every non-CP id stays byte-identical. `runner.py`'s Rust/Python parity check covers it, and S1-P and S1-R each carry a test.

  That is intended: the baseline is a different experiment and must not collide with a legacy candidate of the same shape.
- Runs from specs with no CP axis carry no `cp_tuple` and keep every legacy byte (§9.4).

### 9.4 Identity contracts (exact)

| Artifact | Contract |
|---|---|
| The 13 golden run dirs (`spotlab/tests/golden.rs` core files; `commits`, `il_patches`, `relocated` volatile) | **byte-identical**; `tools/goldens/capture.sh --verify` in every Rust WP |
| Compiled specs **without** a `cp_tuple` (every legacy spec), through the real compiler entry point (`tools/coverage/coverage.py` compile path) | byte-identical; AIC `dcp_size` stays `None` (an explicit 1 selects different FPM cells), and `EngineConfig.extra` carries no A4 entries; the schema version stays 30. The DCP1 baseline of a CP axis is compiled **with** the A4 entries and has its own digest (§9.3) |
| `run.toml`, `candidate_id`, `run_id`, planner keys for specs with no CP axis | byte-identical (no `dcp`, no `cp_tuple`). Inside a declared CP axis the DCP1 baseline carries `cp_tuple` and gets a new `run_id` and, through the rev-8 `candidate_id` rule, a new `candidate_id` (§9.3) |
| `shapes.parquet`, `candidates.parquet` for specs declaring no CP axis | byte-identical: the `<role>_dcp`, `<role>_cp_tuple`, `<role>_timing_label` columns are emitted **only** when a CP axis is declared |
| `spec_hash` | raw-file hash, unchanged for untouched files. An edited spec with explicit default CP keys gets a new hash (documented, by design) |
| `sizing.json` pins | invalidated by any new binary or commit **by design**; re-run `size` |
| `env_id` | unchanged (CP is not in environment/lifecycle/network/provider) |
| outputs.v1 (schemas §6.7) | **no change**: no parallelism columns; worker ids stay replica leaders |
| `manifest.json` | `cp = {role: {dcp, cp_tuple, b_phys, b_sched, timing_label, approx, patches, artifact_bin_sha256, aisim_data_rev, counters}}`, emitted iff some role has dcp > 1 **or** a `cp_tuple` (rev. 7, M3), so DCP1 baselines carry it and runs without a CP axis keep every byte. `counters` = {`priced_passes`, `mix_plan_passes`, `g1_rows`, `se_cold_rows`, `se_warm_rows`, `mha_rows`, `cold_short_moved` (cold q ≤ 512 rows sent to the MHA path by a long row), `head_corr_calls`, `head_corr_floored`, `se_floor_bound`}. **Source (rev. 8, M2):** A4's `PassReport` (§4.3 (e)). The bound `AisimPricer` accumulates reports into atomic counters. IL's `StepPricer` trait gains a default method `fn cp_counters(&self) -> Option<CpCounters> { None }`; it is an IL patch with no behaviour change for other pricers. The driver reads it per role at run end. Counts are per pricer call, not per simulated step |

### 9.5 Existing rows

- `b_phys` is per support row. Existing models keep `block_size = 16`, so no golden or plan changes.
- Existing MLA rows keep `block_size = 16`, which is FA-MLA's kernel block, so under vLLM's default backend they are not wrong at DCP1 (§13 OQ 8).
- Their **mixed passes** were mispriced by the pinned AISim routing (§4.3, C1): decode KV was ignored on any pass that also had a prefill. **A4 part (a) fixes this for every MLA spec** (owner, OQ 13), so there is no legacy-routing label. Compiled spec bytes, `spec_hash` and run ids do not change (role comes from op kind). The AISim patch list in run provenance carries A4, and that is what separates pre- and post-fix MLA outputs.
- **Existing outputs affected (rev. 7.1 inventory): none reported.**
  - No golden uses an AISim spec with MLA ops: the 13 fixtures run the roofline pricer on Llama-3.1-8B and Qwen3-30B-A3B.
  - No `experiments/*.toml` or `data/runs` result uses Kimi or DeepSeek-V3. The experiments cover Llama-3.1-70B and DeepSeek-V4, and DeepSeek-V4 is unaffected.
  - The one consumer of these specs is `data/coverage`'s mixed-step probe point (Kimi-K2.5, DeepSeek-V3). It reports data coverage, not latency, and is not a result.

---

## 10. Later slices (designed, gated)

### 10.0 Slice 1b: GQA DCP (Qwen3-235B-2507-FP8, patch A3): designed, after slice 1

**Scope.**
- **Tuple:** Qwen3-235B-A22B-Instruct-2507-FP8, TP8/EP8, DCP1 vs DCP2 on p5 and p5en (rows `source_checked`). Qwen3-235B FP8 TP8 fits at both widths on both instances.
- **g6e.48xl (8 × L40S, 44 GiB) is a feasibility-boundary experiment**, not a matched latency comparison:
  - With ≈ 29 GB of weights and ≈ 3 GB of workspace per rank, 0.9 · 44 GiB leaves ≈ 10.5 GB per rank for KV.
  - That is below the ≈ 12.6 GB a 262k BF16-KV sequence needs at DCP1.
  - DCP2 therefore admits contexts that DCP1 cannot, which is what the experiment measures.
- **Why it is needed.** GQA is the second family that vLLM DCP serves, so slice 1b is needed eventually, but it is off the slice-1 critical path.
- **Shared with slice 1:** S1-C, S1-K, S1-RT (row transport), S1-A4's routing mechanism, the §4.2 stripe rule (computed inside A3 from its lists, GQA c = past, i.e. ⌈(k−1)/d⌉), S1-DP's pricer path, S1-R and the binding contract (§9.3).

#### 10.0.1 The FlashAttention DCP graph and patch A3 (rev. 5 §4.3, amended)

**vLLM 0.32 FlashAttention chooses the branch per pass** (`FlashAttentionImpl._forward_with_dcp`, `v1/attention/backends/flash_attn.py`, from :1463).

**Plain branch.** Taken iff `max_dcp_context_kv_len == 0`.
- That value is 0 when `should_skip_dcp_context_attention` (`v1/worker/cp_utils.py`) finds that the pass's *global*, rank-invariant maximum cached context is 0.
- The branch is one causal varlen FA over the new tokens, with local heads h, no collectives and no merge.
- The skip test runs only when `seq_lens_cpu_upper_bound` is present. The pinned v1 `GPUModelRunner` supplies it (round-4 review), so the rule for slice 1b's v1, non-speculative tuples is `max_context_zero`.
- S1b-T1 records the rule as the artifact key `dcp_skip_rule`. The value `"never"` exists only for a runner that omits the bound, and slice 1b refuses it.

**DCP branch.** Taken otherwise, over **every row of the pass**: cold prefills, warm prefills, decodes and zero-context rows.
1. Q all-gather along heads: [N, h, hd] → [N, h·d, hd], where N is the pass's scheduled tokens.
2. Non-causal varlen context attention. Each row's gathered heads h·d attend to its local cached stripe (`seqused_k = dcp_context_kv_lens`), returning an FP32 LSE.
   - With FA2 and a mixed batch, this is split into separate launches (`run_split_fa2_dcp_context_attention`).
   - "Mixed" is `should_split_fa2_dcp_context_attention`: FA2, maximum query length > 1, prefills present, and either decodes or zero-context prefills present.
3. `dcp_combine` = `cp_lse_ag_out_rs`: an LSE all-gather, `correct_attn_out`, and a reduce-scatter of the corrected output over heads. It returns the local heads' LSE.
4. Causal new-token attention over all rows, with local heads h and keys from the pass's new tokens only. Returns an LSE.
5. `merge_attn_states` of (combined context output, its LSE) and (new-token output, its LSE) into [N, h, hd].

**FA version.** FA3 on SM90 (p5, p5en); FA2 on SM89 (g6e) (`get_flash_attn_version`). S1b-T1 derives op and buffer expectations for both.

**AIC at the pin uses the wrong graph for FlashAttention.**
- GQA decode uses AIC's DCP decode ops: stripe ⌈k/d⌉, no new-token attention, no merge.
- Warm GQA prefill is full-prefix attention plus `dcp_context_gather`.

**Patch A3** (AIC Python + Rust; `patches/aisim-A3.patch`; vllm backend; GQA classes `llama` and `moe`; dcp > 1 only) replaces both, per pass. It builds on A4's routing (§4.3): at the pin, Pass 3 also drops GQA's four `*_dcp_*` collectives because only the name `generation_attention` is routed, so A3's ops are assigned to passes by A4's op role, not by name.

*Inputs.* The pinned `ScheduledRequestMetrics` already has optional, aligned per-request lists: `extend_lengths` (new tokens) and `past_kv_lengths` (cached context, excluding the current token). Today the fitted and speculative paths use them. No schema change is needed:
- SpotLab attaches the lists **only** for active-DCP GQA roles, so DCP1 bytes are unchanged.
- A3 refuses a dcp > 1 GQA pass without them.
- Rows with extend = 1 are decode rows (FA's reorder threshold, confirmed in S1b-T1). The rest are prefill rows.
- A3 asserts that the lists agree with the aggregates.

*Branch.* Plain iff `dcp_skip_rule = "max_context_zero"` and max(past) = 0. The attention layer is then priced as AIC's existing causal attention at h heads, with zero DCP ops.

*DCP branch, emitted per attention layer:*

| # | Op | Shape / buffer | Priced by |
|---|---|---|---|
| 1 | `q_all_gather` | in N·h·hd, gathered N·h·d·hd; comm dtype | NCCL table |
| 2a | context attention, decode rows | B rows, h·d heads, query length 1; local KV ⌈S/B⌉ computed from the lists (§4.2) | generation table |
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
- The difference inherits the provenance of both lookups, including the five-sample averaging. S1b-T2 reports it per shape. A lookup outside the measured prefix range is flagged extrapolated.
- This is an inference from causal-with-prefix measurements, not a measured kernel. It is labeled, and it is why M1 includes warm and mixed cells.

*Further approximations (labeled):*
- **Ops 2a and 2b.** Under FA3 they are one varlen launch. FA2's split path issues them separately.
- **Op 6** is one varlen launch under **both** FA versions.
- Wherever one launch is priced as two lookups, the op is labeled `fa_varlen_split_sum`. Fixtures assert launch membership separately from KV work (§10.0.2).
- Prefill rows use AIC's uniform-row (mean) representation, as DCP1 prefill already does.

**A3 tests.** Each test checks the emitted ops and dtypes per layer, using **standalone engine fixtures** with hand-built metrics. The same cases are rerun through `AisimPricer` in S1b-INT. Expectations come from S1b-T1's source-derived fixtures for **FA3 and FA2**, including the FA2 split.
- **Cold-only pass:** plain branch, with no collectives and no merge. Under `dcp_skip_rule = "never"` it takes the DCP branch with zero-length context.
- **Decode-only pass:** DCP branch; GQA stripe ⌈(k−1)/d⌉ computed by A3 from the lists (§4.2); new-token attention at KV 1; merge present.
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
- A3 merges after its standalone fixtures pass.
- The real-pricer integration gate S1b-INT runs after A3, S1-DP's GQA branch and S1b-K2.
- The final V-SHARE report on A3's lookup shapes is part of S1b-T2, which gates slice 1b's acceptance.

#### 10.0.2 A3 input contract (round-4 review)

- **Row transport.** Provided by slice 1's **S1-RT** (§11.1): per-row `(new, past)` for every scheduled request, carried in IL's `RankBatch` through the pricer into the pinned `extend_lengths` / `past_kv_lengths` lists. It is populated only for roles bound to a `cp_tuple`, so legacy bytes stay identical.
- **Classification.**
  - A row is a decode row iff its query length is 1, which is FA's reorder threshold under DCP (S1b-T1 confirms).
  - A one-token prefill chunk is therefore a decode row in both vLLM and A3, with past = its prefix.
- **True totals vs the synthetic endpoint.**
  - B, N, launch membership and the list/aggregate consistency checks use the true per-row lists.
  - Only op 2a's KV is synthetic: the §4.2 mean ⌈S/B⌉, computed by A3 from the true lists (rev. 8; there is no encoded aggregate and no bracket).
  - Zero-context rows are never dropped from B. Example: `[1,3]` at DCP2 has c = [0, 2], S = 1, B = 2, so ⌈S/B⌉ = 1.
- **No zero endpoint (rev. 7).** On the DCP branch some row has context, so S ≥ 1 and ⌈S/B⌉ ≥ 1. Rev. 6's `zero_endpoint_bound` existed only for the interpolation's t = 0 endpoint and is withdrawn.
- **Launch membership vs KV work.**
  - FA3's context launch includes zero-length rows. Membership is every row; work is the rows with c > 0.
  - FA2 splits only the context launch.
  - Op 6 is one launch under both versions.
  - Fixtures assert membership and work separately.
- **Query boundary for the difference rule.**
  - Both lookups of op 2b are attention-only AISim context-attention queries with the same lane selection:
    - n_kv = the model's KV heads per rank (1 for Qwen TP8);
    - query heads h·d;
    - KV dtype BF16, and the row's FMHA dtype.
  - Both terms exclude the existing DCP gather (`dcp_context_gather`) and AISim's standalone RoPE/KV-write additions.
  - The split-sum label applies wherever the new-token lookup (op 6) is priced in two parts, under either FA version.
- **Testing order.**
  1. A3 is tested first with **standalone engine fixtures**: hand-built `ForwardPassMetrics` with lists, and no SpotLab pricer.
  2. The real-pricer integration gate, **S1b-INT**, runs after A3, S1-DP's GQA branch and S1b-K2.

#### 10.0.3 Slice-1b WPs (not scheduled)

| WP | Content | Size |
|---|---|---|
| S1b-M | Qwen3-235B-2507-FP8 registry entry and IL TOML | S |
| S1b-C | Qwen `cp_support` rows (p5, p5en, g6e) | S |
| S1b-T1 | FA3/FA2 source fixtures, the skip rule, the decode threshold | S–M |
| S1b-A3 | AIC patch: the pass-wide path, standalone fixtures | L |
| S1b-DP | Enable the GQA family in A3's stripe rule and S1-DP's oracle | S |
| S1b-K2 | Final Qwen artifacts with A1 + A3 | S |
| S1b-INT | Real-pricer integration gate | S |
| S1b-T2 | Final timing audit | M |
| S1b-F | M1 for p5 and p5en | S + compute |

Total ≈ 3.5–4.5 agent-days, after slice 1. Row transport moved into slice 1 (S1-RT), and A3 reuses A4's routing.

### 10.1 Slice 2: P/D DCP (MLA decode role)

- **Why it is not in slice 1 (C1).** Prefill DCP1 and decode DCPd have different `B_sched` (`B_phys` vs `B_phys`·d: 16 vs 128 under FA-MLA at DCP8, 64 vs 512 under FlashMLA). The driver rejects unequal role block sizes, and the workload is lowered at one block size. Setting both roles to 64·d would change prefill allocation and prefix-cache behaviour.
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
  - a P/D run, prefill TP8/DCP1 → decode TP8/DCP8 (MLA; the backend is re-decided at slice 2's confirm review: FA-MLA gives decode `B_sched` 128, FlashMLA 512), with a cached prefix and a partial final block, including k = 2B + 1, whose busiest live stripe is **B**;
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

**Release status (Gemini confirm review of rev. 8.1, archived at `docs/design/reviews/cp_rev8.1_gemini_confirm.md`).** 0 critical, 4 major, 5 minor, all implementation pins with exact fixes, so there is no further design round. Every slice-1 WP is released subject to its own dependencies, except S1-F2, which waits for the owner's M1 budget decision. Implementers must apply these pins (see the archived review for the full text):
- **S1-A4:**
  - **M1:** keep AISim's existing `is_context_attention` / `is_generation_attention` rules and extend them:
    - `Op::MlaModuleContext`, or `Fallback` with that primary, goes to Pass 2;
    - `Op::MlaModuleGeneration`, or `Fallback` with that primary, goes to Pass 3, together with the `*_dcp_*` companion `Nccl`/`Elementwise` ops;
    - `draft_*` is excluded.
  - **M2:** A4(b) mix-plan dispatch uses name-based `operations.begin(None)` folding, so a skipped Pass 2 cannot misorder `PerOpSlotFold`.
  - **M3:**
    - F is in ms per layer: `… / peak_bf16 * 1000.0`;
    - `M_gen` lookups are single-layer table lookups that bypass `dcp_geometry`'s second `div_ceil`;
    - the block latency is `(P + A) * scale_factor`.
  - **m1–m4:** `PassReport.mix_plan_passes` and the slice signature; validate lists before `rank_memo`; empty ranks cost 0 ms; the multi-row cold `isl` is the integer mean.
- **S1-RT / S1-DP (M4):** for `cp_tuple` roles, `AisimPricer::encode` emits the exact `sum_decode_kv_tokens`, without the `rows * mean` truncation. Non-`cp_tuple` roles keep `rows * mean`, so legacy replay parity stays bit-identical.

| WP | Lang | Content | Tests and acceptance | Size | Deps |
|---|---|---|---|---|---|
| **Rv0** | — | Confirm review of **rev. 7** | — | S | — |
| **S1-M** | Py | Kimi-K2.5 IL row (`b_phys` 16, the default; the catalog entry exists); per-token latent bytes per rank | KV-per-token cross-check vs AIC | S | — (prep) |
| **S1-C1** | data | Rewrite `cp_support.toml` to the §6 schema: Kimi DCP{1,2,4,8} FA-MLA rows, `launch_env`, DeepSeek-V3 rows `excluded`; evidence; key classes; `row_digest` (excluding `evidence`) | schema lint | S | — (prep) |
| **S1-C2** | Py + Rust | Loaders; fail-closed matching; key classes; `row_digest`; trusted `artifact.*`; slice-1 hard requirements | CLI parity and key-mutation sweep | M | S1-C1 (**released**) |
| **S1-T1** | Py | Source-derived MLA expectations for FA-MLA: decode ops; prefill backend; the row partition (threshold 512 at both widths, reorder/split rule, row fixtures, **including `[decode, cold 64, cold 1,024]` in both arrival orders**, rev. 8 M4); record that the context module has no prefix axis and is looked up at h heads; the generation grid's smallest `seq_len` (2); chunk count per width; the deviation list | fixtures reviewed against vLLM and AISim source | S–M | — (prep; **priority**, feeds S1-A4) |
| **S1-A4** | Rust (+ Py flag) | **AISim patch A4** (§4.3): (a) routing by op role (from op kind), **enabled for every MLA spec, CP or not** (OQ 13), on both mixed-step paths, in aggregate mode when the flag is off. **Flagged by `EngineConfig.extra` entries (rev. 8), no `OpSpec` or schema change:** (b) list invariants, partition, all-pass group dispatch, the list digest in `rank_memo`'s key, the §4.2 stripe, the cold and warm short-extend rules, collectives once over N_dp; (c) the head correction (s_min = 2, clamp); (e) `forward_pass_report`. **Also (rev. 7.1):** (i) re-capture any golden whose fixture uses an MLA-module spec; only those may change, every other fixture stays byte-identical (`tools/goldens/capture.sh --verify`), and the expected set is empty today (§9.5); (ii) an **impact note**: old vs new step times on the probe cells, with the `mla_module_split_projection` residual; (iii) `mix_routing_probe.py` as a **regression test** | §4.3 (d) standalone fixtures, including the probe, dispatch, memo, short-extend and ordering tests; legacy compile bytes and pre-patch `.bin` load; non-MLA bit-identity; MLA pure-phase bit-identity | **L** | Rv0 (rev. 8), S1-T1 |
| **S1-RT** | Rust (IL + pricer) | Row transport: per-row `(new, past)` in `RankBatch` → `AisimPricer` → `extend_lengths` / `past_kv_lengths`, for `cp_tuple` roles only. **List order (rev. 8):** prefill-bucket rows, then decode-bucket rows, each in `RankBatch` order, so that §4.3's invariants are exact. One-token prefill chunks stay in the prefill bucket | the §4.3 list invariants; one-token chunks; **13 goldens `--verify`** | M | — (**released**) |
| **S1-K1** | Py | Compiler entry for MLA dcp specs (A1 + A4 `extra` entries, only for `cp_tuple` artifacts); integer-block capacity from itemized weights (§5), with `B_phys` in the helper; the negative test against AISim's `num_gpu_blocks`; legacy byte identity (`extra` untouched); the keys the decoded spec exposes; the closure layout (§9.3) | legacy byte identity; capacity golden per tuple | M | S1-M (capacity, legacy and closure work is prep) |
| **S1-F1** | Py + ops | Predicate (rev. 6 clauses, lcm 32, fresh prefill requests per mixed step); grid (b_max; equal-S pairs with per-step recheck; b = 1 decode; one- and two-chunk warm cells; short extends 64–1,024 on 131,072; decode-path mixed cells); benchmark script with `launch_env` and the effective-config dump; `m1_record` schema with per-pair records | predicate unit tests; non-empty-class check | M | — (prep) |
| **S1-DP** | Rust (pricer) | Rev. 8: the SpotLab side only. For `cp_tuple` roles, one `forward_pass_report` call per pass with true aggregates and lists; accumulate the counts; an independent Rust oracle of the partition and the §4.2 stripe, checked against A4's counts. The stripe itself is computed in A4 | §4.2 tests (S1-DP part); active-DCP V-INT | S | S1-RT, S1-A4; final tests on S1-K2 |
| **S1-K2** | Py | Final artifacts (A1 + A4), with no embedded `systems_path` and no external data; trusted `.bin` and closure digests written into the rows | reproducible from a clean compile | S | S1-C2, S1-K1, S1-A4 |
| **S1-T2** | Py | Final audit: V-OPS (A4 ledger, decode-path group exact, MHA path against the deviation list) and V-SHARE, including head-correction and short-extend lookups | exact against the stated expectation; share report | M | S1-K2, S1-DP, S1-T1 |
| **S1-P** | Py | Planner: `dcp` axis (aggregated only), feasibility gates (§7), admissible-workload rule, static migration drop, conditional Parquet columns, keys on `[engine]` and omitted at default; **`_id_table` folds `cp_tuple` into `candidate_id` (rev. 8, §9.3)** | v2/v3 specs without CP plan byte-identically; enumeration fixture; Rust/Python id parity with and without `cp_tuple` | M | S1-C2, S1-K1 |
| **S1-R** | Rust (driver) | `validate_run_artifacts`; `spotlab-run --check`; constructor guard and `from_bound` (closes `--mode ff`); declared = compiled DCP with `cp_size.unwrap_or(1)` and per-op checks; `dcp_comm` from op kinds (zero `*_dcp_*` at dcp = 1); whole-subtree closure; predictor identity; A4 `extra` entries; external-data refusal; `manifest::candidate_id` folds `cp_tuple`; `manifest.cp` rule and counters via IL `StepPricer::cp_counters` | unit tests per rule; V-INT; §9.3 negative tests, including `--mode ff`, `--check` and `--no-default-features`; **13 goldens `--verify`** | L | S1-C2, S1-K2, S1-DP |
| **S1-E** | Rust tests | End to end, Kimi DCP2: cached prefix + partial final block at `B_sched` 32; uneven decode batches; a short extend and a cold short row on each side of the partition; kill/recompute accounting; matched-load fixture (§12) | hand-computed expectations | S–M | S1-R, S1-P |
| **S1-F2** | ops | M1 session: Kimi DCP1 vs DCP2 on p5en, FA-MLA, direct gathers off, ≈ 2–3 h. **Budget to be decided later by the owner** | all required cells executed; config dumps | S + compute | S1-F1, S1-K1 |
| **S1-F3** | Py | Predictions from the final predictor on the recorded grid; V-CAP; launch-evidence checks; per-pair records; promotion | §8 criteria | S | S1-F2, S1-K2, S1-DP, S1-R |
| **S1-MC** | Rust (A4 ext.) | **Conditional:** the MLA chunk-graph model (§4.3), only if the warm, short-extend or mixed M1 cells fail | the same cells pass | M | S1-F3 |
| **Rv1** | — | Integrated acceptance at sensitivity grade: semantic-merge review plus the timing-acceptance record (S1-T2; S1-A4 and S1-DP tests green) | — | S | S1-E, S1-T2. **Headline only:** also a passing S1-F3 for the pair |

S1-G (the MLA audit) is done: `docs/design/cp_mla_audit.md`, folded in by rev. 7.

**Critical path:**
- Rv0 → S1-A4 (L) → S1-K2 → S1-R → S1-E → Rv1.
- S1-RT and S1-C2 start now (released) and run beside S1-A4. S1-DP (now S) needs S1-RT and S1-A4 and runs beside S1-K2. S1-T2 and S1-P run beside S1-R.
- The preparation wave (S1-M, S1-C1, S1-K1, S1-T1, S1-F1) overlaps Rv0. S1-T1 feeds S1-A4, so it goes first.
- S1-F2 can run once S1-F1 and S1-K1 exist and the owner releases the budget. S1-F3 waits for the final predictor.

**Re-estimate:**
- **Total:** ≈ **15–18 agent-days**. Rev. 6 estimated 11–13. Rev. 7 adds A4 (L), moves row transport in from slice 1b (M), and extends S1-R (`--check`, constructor guard), S1-T1 and S1-F1. Rev. 8 grows A4 within L (all-pass dispatch, memo key, short-extend rules, report API) and shrinks S1-DP to S.
- **Critical path:** ≈ 8.5 agent-days, or ≈ 7 calendar days in waves.
- **Excluded:** M1 compute and S1-MC (conditional, +1–1.5 agent-days).
- **Later:** slice 1b adds ≈ 3.5–4.5 agent-days (§10.0.3).

**Scheduling.**
- **May start now:** S1-M, S1-C1, S1-T1 (priority), S1-F1, S1-K1 (capacity, legacy-byte and closure work; the `extra` key names are now fixed), and, per Gemini's rev-7 verdict, **S1-C2 and S1-RT**. S1-RT follows rev. 8's list order (§4.3).
- **Held until Rv0 on rev. 8:** S1-A4, S1-DP, S1-P (only for the `candidate_id` rule), S1-K2, S1-T2, S1-R, S1-E, S1-F3 and Rv1.
- **Held for the owner's budget decision:** S1-F2.

**By language.**
- **Python:** S1-M, S1-C2 (Py), S1-K1, S1-K2, S1-T1, S1-T2, S1-F1, S1-F3, S1-P.
- **Rust:** S1-A4 (AISim), S1-RT, S1-C2 (loader), S1-DP, S1-R, S1-E; S1-MC if triggered.

### 11.2 Later slices

- **Slice 1b:** see §10.0.3 (≈ 3.5–4.5 agent-days).
- **Slice 2:** S2-B (L), S2-N (M), S2-E (M), S2-C (S + compute). Gate G-PD.
- **Slice 3:** A2′-pricer (L), A2′-spec (M), PCP weights (M), G-PCP launches (S + compute).
- **Slice 4:** R4 (L, with pp.md S2) and the link model (M). Behind PP.

---

## 12. Experiments (slice 1) (M7)

1. **E-DCP (slice 1; sensitivity until M1, then headline-eligible).**
   - Kimi-K2.5 on p5en, TP8/EP8, FA-MLA: **DCP1 vs DCP2**, the M1 pair.
   - Workloads: AgentX (closed loop, ≤ 262,144) and Mooncake, × hazard × discount.
   - The same checkpoint, precision and admissible workload; output-token headroom reserved; context exclusions reported.
2. **E-DCP-fallback:** not triggered (Kimi passed G-KIMI (i)–(ii)). Kept only in case Kimi's pinned launch (iii) fails.
3. **Matched failure comparison.**
   - At matched offered load and matched fleet sizing (the same headroom label and N per cell), report per kill:
     - realized lost tokens (KV-resident and generated);
     - sequences interrupted;
     - recompute work (prefill tokens re-run);
     - utilization at kill time.
   - Higher capacity per replica implies only a higher *potential* loss. The hypothesis that a failure-aware choice favours lower d is tested on realized loss, not asserted.
4. **E-262k boundary.** CP models vs the non-CP long-context models; the >262k tail is labeled.
5. **Sensitivities:**
   - S-1: Kimi-K2.5 DCP ∈ {4, 8}, beside the DCP2 pair. They carry larger residual head-correction error (§4.3) and stay sensitivity-only unless their own M1 pair passes.
   - S-2: prefix-hit loss from `B_sched` coarsening, 32 at DCP2 vs 16 at DCP1 (128 at DCP8). It is computed from runs rather than toggled, since vLLM cannot hash finer than one group's span. Expected to be small under FA-MLA.
   - S-3 (labeled): direct NVLS DCP gathers on (vLLM's default). Priced identically by AISim, so this is only a statement of what M1 did not measure.
6. **Slice 1b (after slice 1):**
   - E-DCP-GQA: Qwen3-235B on p5 and p5en, DCP1 vs DCP2.
   - E-DCP-g6e: the feasibility boundary on g6e.48xl (§10.0). It is not a latency comparison.

---

## 13. Open questions (defaults chosen; owner may override)

1. **M1 measured session** (Kimi DCP1 vs DCP2 on p5en, FA-MLA, ≈ 2–3 h). *Owner:* budget to be decided later. Slice 1 is built to sensitivity grade, and the question is asked again once slice 1 is implemented. Without M1, results stay sensitivity-only.
2. **New models.**
   - Kimi-K2.5: slice 1 (already catalogued).
   - DeepSeek-V3: fallback, not triggered; catalogued only if Kimi's launch fails.
   - Qwen3-235B-2507-FP8: slice 1b.
3. **DeepSeek-V4 CP.** It exists only in SGLang and on ROCm vLLM main. *Default:* not modeled; 1M-context runs are CP-free and labeled.
4. **PCP prefix caching on CUDA MRV2** [U]. *Default:* required evidence in G-PCP.
5. **PCP + DCP on sparse MLA.** *Default:* out until a DSA model enters the registry.
6. **SM120 (g7e) DCP.** *Default:* excluded.
7. **PCP stability.** Revert PR #49196 records a regression whose fix (#49294) merged, as the reviewer reported. *Default:* pin to the v0.32.0 tag and require the G-PCP smoke launch; nothing is inferred from PR state.
8. **Block size for existing MLA rows.** *Resolved by rev. 7's backend choice:* FA-MLA's kernel block is 16, which is what existing rows use. A FlashMLA choice (OQ 14) would reopen it.
9. **Slice-1 ordering (§2.1).** *Owner decision (rev. 6):* MLA-first; Qwen with A3 is slice 1b.
10. **FA plain-branch rule** (slice 1b). Round 4 found that the pinned v1 runner supplies `seq_lens_cpu_upper_bound`, so `max_context_zero` applies. S1b-T1 records it.
11. **First active width.** *Default (rev. 7):* **DCP2**, per the audit (§2.1). DCP4 and DCP8 are sensitivity rows; slice 2 uses DCP8.
12. **Kimi-K2.5 vs DeepSeek-V3.** *Resolved:* Kimi (G-KIMI (i)–(ii) pass, `cp_mla_audit.md`).
13. **A4 for every MLA spec?** *Resolved (owner, rev. 7.1):* **A4's routing fix, part (a), applies to every MLA spec, not only `cp_tuple` artifacts.** The probe confirmed C1 on non-CP Kimi-K2.5 and DeepSeek-V3 (§4.3). Parts (b) and (c) stay on `cp_tuple` artifacts. The `aisim_mix_routing_pinned` label is removed. S1-A4 re-captures any affected golden (none today), writes the impact note and keeps the probe as a regression test (§11.1).
14. **Decode backend: FLASH_ATTN_MLA vs FlashMLA** (audit D1). *Default (rev. 7):* FLASH_ATTN_MLA. It is vLLM's default, matches AISim's BF16 data, and has the same partition at both widths; its short-extend risk is modeled by A4 and measured in M1. *Alternative:* the audit's FlashMLA pin (block 64, threshold 128 → 1 under DCP), labeled `mla_kernel=flash_attn_mla_data`. **Owner may override.**
15. **One-call decode stripe** (§4.2, `dcp_stripe_ceil_mean`; computed inside A4/A3 from the lists since rev. 8), replacing the two-endpoint interpolation. *Default:* adopted, on the C4 bound (< 1 token per row). *Alternative:* keep the interpolation (two calls per DCP pass).
16. **Direct NVLS DCP gathers off for M1** (audit D2). *Default:* off, to match AISim's NCCL pricing; vLLM's default (on) is sensitivity S-3, unmeasured.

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

---

## Appendix D. Owner decisions and the Codex round-4 review of rev. 5 (f2367c2)

| Finding or decision | Accepted? | Resolution in rev. 6 |
|---|---|---|
| **Owner: OQ 9 = MLA-first; Qwen/A3 = slice 1b** | Applied | §0, §2, §2.1, §6, §7, §11.1, §12 and §13 now make MLA the written default: Kimi-K2.5 on p5en TP8/EP8, the DCP1 baseline vs the first active width DCP8 (rationale in §2.1, OQ 11), and DeepSeek-V3 FP8 as the named fallback experiment (E-DCP-fallback). The GQA material moves to §10.0 (slice 1b). G-KIMI (i)–(ii), the FlashMLA source audit and the Kimi-vs-DeepSeek choice are referenced as `docs/design/cp_mla_audit.md` (separate job), not duplicated |
| **Owner: M1 budget "decide later"** | Applied | S1-F2 is held for the budget, and the rest of slice 1 builds to sensitivity grade. OQ 1 is re-asked once slice 1 is implemented |
| **M2a (critical)** A run that declares neither `dcp` nor `cp_tuple` can load a DCP2 `.bin` | **Yes** | §9.3: declared DCP (and PCP) must equal compiled `dcp_size` (and `cp_size`) for **every** AISim spec, in the shared validation used by `--check`, which now decodes each spec. Negative tests: both fields removed with a DCP2 `.bin`, and a DCP1 `.bin` under a declared `dcp = 8`. Legacy specs (None, undeclared) pass, so the goldens are unaffected |
| **MLA: warm prefill** vLLM gathers padded latents per context chunk; AISim does one aggregate gather | **Yes** | §4.3: the approximation `mla_context_gather_aggregate` states the chunk graph (workspace ≤ 64Ki tokens; padded `kv_gather`, `kv_b_proj` and merge per chunk). V-OPS compares against AISim's structure plus a documented deviation list, not vLLM equality. The gate is the M1 one-chunk (32k) and two-chunk (128k) warm cells plus mixed cells. If they fail, the conditional WP **S1-MC** (M) models the chunk graph |
| **MLA: backend and row partition** | **Yes** | §4.3: the MLA prefill backend is pinned to `FLASH_ATTN` (the only SM90 priority) as the row key `mla_prefill_backend`. Row partition: FlashMLA's threshold is 128 at DCP1 and is reset to 1 under DCP (`_init_reorder_batch_threshold`, no `supports_dcp_with_varlen`). The phase partition matches DCP-d; at DCP1 it is labeled `mla_short_prefill_partition` and measured by a short-prefill mixed cell |
| **M2b** The input manifest must cover the system YAML, inherited and fallback tables and `fpm_parquet_path`; check the compiled identity | **Yes** | §9.3 step 2: the input-closure digest covers the system YAML, legacy and family-first trees, comm trees and inheritance sources, with the root list derived by S1-K1. External `fpm_parquet_path` and non-Operations forward models are refused. Step 3: the compiled `system_name`, backend and `backend_version` must equal `artifact.aisim_*`. Negative tests added |
| **M2c/d** How launch evidence verifies effective run- and launch-class keys | **Yes** | §9.3: the effective-config dump (parallel, cache, model and scheduler config, backend classes, builder thresholds) is hashed into `launch.config_dump_sha256` and the record. S1-F3 checks interleave, prefix caching, `b_phys`/`B_sched`, checkpoint revision (snapshot commit) and the backends before promotion |
| **M3a** Zero long-prefill threshold; resolved budget; sampling reserve; h_steps; warm hits at both spans; full-input admission | **Yes** | §8 predicate: the threshold applies only when > 0 (slice 1 sets 0), including the adaptive floor and the eligibility rule. The budget is the resolved `max_num_scheduled_tokens`. The reserve is one slot per decode row per step, with no lookahead. w = 4 and h_steps = 16 are pinned in the grid file. Warm P is a multiple of the lcm of `B_sched` (512), and observed `num_cached_tokens` = P is checked on both tuples. The blocks clause covers full-sequence admission |
| **M3b** Ragged pairs by actual stripe sums, rechecked as decode advances | **Yes** | §8: equal-S pairs (the uniform-batch error) and different-S pairs (≥ 5%, direction) are generated from computed S. S is recomputed at every measured step, and failing pairs are regenerated. Per-step S is in the execution record |
| **M3c** Hash cycle between the record and the rows | **Yes** | §6: a canonical `row_digest` excludes `launch` and `status`. The record binds `row_digest`, and rows hold record hashes in `launch.m1_records` |
| **M3c′** A shared DCP1 baseline needs per-pair records | **Yes** | §8: one record per pair, and baseline promotion is per pair |
| **M3d** V-CAP from observed blocks | Resolved in rev. 5 | Unchanged |
| **M1a/c/d (GQA A3)** Row transport, one-token prefill classification, true totals vs the synthetic endpoint, zero endpoint, launch membership vs work, difference-rule query boundary, split-sum under both FA versions, standalone fixtures | **Yes, in slice 1b** | §10.0.2 specifies each. `RankBatch` gains per-row `(new, past)` (GQA dcp > 1 only). Query length 1 makes a row a decode row. B, N and the consistency checks use the true lists, and only op 2a uses the synthetic endpoint. t = 0 is priced as `zero_endpoint_bound` (no KV-0 lookup). Fixtures assert membership and work separately. Difference-rule lookups are attention-only (n_kv, dtype, lane), excluding the DCP gather and RoPE/KV-write. A3 uses standalone engine fixtures first, then the S1b-INT real-pricer gate. `max_context_zero` is confirmed for the v1 runner (OQ 10). Not on the slice-1 critical path |
| **WP graph** A3 integration dependency | **Yes, in slice 1b** | S1b-A3 uses standalone fixtures; S1b-INT runs after A3, S1-DP's GQA branch and S1b-K2 (§10.0.3) |
| **Effort** | Re-estimated | §11.1, MLA-first: ≈ 11–13 agent-days, critical path ≈ 6–7 (≈ 5–6 calendar days), excluding M1 compute and S1-MC (+1–1.5 if triggered). Slice 1b: ≈ 4–5 agent-days later |

## Appendix E. Response to the Gemini review of rev. 6 (d50bef1) and the MLA audit fold-in

| Finding | Accepted? | Resolution |
|---|---|---|
| **C1** Pinned AISim drops MLA decode attention and the four `*_dcp_*` collectives on mixed passes (name-only routing in `op.rs`; `get_mix_step_ops`) | **Yes** | New AISim patch **A4** part (a): routing by a compiled op-role field, with an op-count ledger test and decode-KV sensitivity and non-zero-collective tests on mixed passes at DCP1 and DCP2 (§4.3). It is labeled an integration-bug fix and is flag-gated, so legacy bytes are unchanged. Non-CP MLA specs share the bug. **Rev. 7.1:** a probe confirmed this, and the owner extended part (a) to every MLA spec (OQ 13 resolved; see the note below). Part (a) is therefore no longer flag-gated, and its role comes from op kind rather than a compiled field, so spec bytes are still unchanged. GQA: A3 builds on A4's routing (§10.0) |
| **C2** The fused `MlaModuleOp` is looked up at h·d heads, charging d× the rank-local projections and BMMs | **Yes** | A4 part (c): T = M(h·d, s′) − [M(h·d, s_min) − M(h, s_min)], floored at M(h, s′), labeled `dcp_module_heads_corrected`, with tests (§4.3). DCP2 as the first width keeps the residual smallest (§2.1) |
| **C3** vLLM 0.32 on H200 with BF16 KV selects FLASH_ATTN_MLA (block 16, threshold 512, kept under DCP), and AISim's BF16 rows are FA-MLA | **Yes**: FA-MLA adopted, overriding the audit's FlashMLA default (D1) | §2.1 reasoning; §3 `B_phys` 16, `B_sched` 16/32; §6 row `backend = "FLASH_ATTN_MLA"`, pinned explicitly and verified in the config dump. The short-extend risk the audit raised is modeled by A4 part (b) and measured by the new short-extend cells. FlashMLA stays an owner alternative (OQ 14) |
| **C4** Different-S ragged pairs are impossible at interleave 1 | **Yes** | §8: dropped; only equal-S pairs (k_i ≡ k mod d), recomputed each step. Stripe skew is deferred to slice 2's block interleave. The same bound justifies S1-DP's one-call `dcp_stripe_ceil_mean` (§4.2; OQ 15), which replaces the two-endpoint interpolation and also removes A3's zero endpoint |
| **M1** `--mode ff` bypass; no `--check`; `cp_size = Some(1)`; per-op fields; `dcp_comm` not on `spec.engine`; `[engine.aggregated]` rejected by run.v2 | **Yes** | §9.3: the plain constructors refuse compiled dcp/cp > 1 or the A4 flag, so a CP pricer is reachable only through `from_bound`; `validate_run_artifacts(&cfg, &base)` is shared by `run` and the new `spotlab-run --check`; `cp_size.unwrap_or(1)`; per-op `dcp_size` / `cp_size` checks; `dcp_comm` from collective op kinds. §9.1: keys go on `[engine]`. New negative tests (§9.3) |
| **M2** Closure misses `perf_data_reuse_manifest.yaml`, cross-backend donors, sidecar markers and `data_dir` bounds; `aisim_data_rev` is uncheckable | **Yes** | §9.3: `data_dir` must be relative and inside the root; the digest covers the YAML, the reuse manifest (or `absent`) and every file under `data_dir`. `aisim_data_rev` is provenance only |
| **M3** Short prefill rows are invisible in `RankBatch`; `manifest.cp` is suppressed on DCP1 baselines | **Yes** | Row transport moves into slice 1 (**S1-RT**). A4 models vLLM's partition from the lists, so `mla_short_prefill_partition` is removed. `manifest.cp` is emitted when dcp > 1 or a `cp_tuple` is set, with counters (§9.4) |
| **M4** `estimate_num_gpu_blocks` returns ≈ 8× blocks at dcp 8; AISim weights differ from the catalog | **Yes** | §5: AISim's block count is never used at dcp > 1 (negative test). The weights are the audit's itemized 77.12 GB per rank. The helper gains a `B_phys` parameter |
| Minor: is `evidence` in `row_digest`? | **Yes** | It is excluded (§6) |
| Minor: mixed cells need fresh prefill requests; the lcm becomes smaller under FA-MLA | **Yes** | §8: fresh requests each step; lcm 32 (DCP1/DCP2) |
| Minor: `cp_support.toml` drift on main | **Yes** | S1-C1 rewrites the rows to the §6 schema (§6) |
| Audit: Kimi passes G-KIMI (i)–(ii) | **Adopted** | OQ 12 resolved; DeepSeek-V3 is not triggered (§2, §6, §12) |
| Audit: the first active width is DCP2 | **Adopted** | §2.1 and OQ 11. The C1/C2 fixes do not argue against it: A4 removes C1 at every width, and C2's residual is smallest at DCP2. DCP4 and DCP8 are sensitivities |
| Audit: itemized weights | **Adopted** | §5, §7 |
| Audit: M1 short-extend cells (64 and 128 on a 131k prefix) and b = 1 decode cells | **Adopted, extended** | §8: T ∈ {64, 128, 512, 1024} on 131,072, bracketing the 512 threshold; b = 1 at every k on both tuples |
| Audit D2: direct DCP gathers off for M1 | **Adopted** | §6 `launch_env` (launch class), checked in the config dump and logs; sensitivity S-3 (§12); OQ 16 |
| Audit: label `mla_kernel=flash_attn_mla_data` | **Not needed** under FA-MLA | It would apply only if OQ 14 switches to FlashMLA. The 61-layer MoE caveat is labeled `moe_layer_count_61` (§4.4) |
| Effort | Re-estimated | ≈ 14–17 agent-days, critical path ≈ 8 (Rv0 → S1-A4 → S1-K2 → S1-R → S1-E → Rv1), excluding M1 compute and S1-MC. Slice 1b ≈ 3.5–4.5 (§11.1) |

**Rev. 7.1 note: C1 independently confirmed; OQ 13 resolved.**
- **Probe.** `tools/validation/cp/mix_routing_probe.py` runs the pinned AISim on the `AisimPricer` path, h200_sxm vLLM 0.32.0 TP8/EP8, with a 2,048-token prefill and 32 decodes:

  | Model | Mixed step (ms) at 1k → 256k decode context | Pure decode (ms) at 1k → 256k |
  |---|---|---|
  | Kimi-K2.5 | 112.62 → 112.62 (identical at 1k, 16k, 64k, 256k) | 20.33 → 154.49 |
  | DeepSeek-V3 | 124.62 → 124.62 (identical) | 21.58 → 118.04 |
  | Llama-3.1-70B (GQA control) | 83.24 → 165.20 | 8.46 → 90.42 |

- **Op lists.** For both MLA models, Pass 2 and Pass 3 select nothing; `context_mla_block` rides Pass 1 and `generation_mla_block` is never priced.
- **Role-routed estimate.** Moving the modules to their passes prices Kimi's mixed step at 1.03×, 1.10×, 1.35× and 2.22× the pinned value at 1k, 16k, 64k and 256k (DeepSeek-V3: 1.03×–1.81×).
- **Decision.** The owner extended A4 part (a) to every MLA spec, and the `aisim_mix_routing_pinned` label is removed. Parts (b) and (c) keep their rev. 7 scope: (c) is the identity at d = 1, and (b) was not probed.
- **Inventory.** No golden, experiment or reported result uses an affected spec (§9.5).

**Rev. 8 rows: Gemini's confirmation review of rev. 7 (2c68df4).** Its verdict released S1-C2 and S1-RT and held the rest for rev. 8.

| Finding | Accepted? | Resolution |
|---|---|---|
| **C1** An op-role field or an unguarded flag in `OpSpec`/`EngineConfig` breaks bincode (positional; schema version 30) and legacy bytes | **Yes.** Half resolved by rev. 7.1: role comes from op kind, with no `OpSpec` change and no schema bump. Rev. 8 resolves the flag half | The (b)/(c) flag and the threshold are `EngineConfig.extra` entries (`spotlab.mla_vllm_partition`, `spotlab.mla_decode_threshold`), following AISim's `fpm_execution_profile` precedent. They are written only for `cp_tuple` artifacts; unknown `spotlab.*` keys are refused. Tests: legacy compile bytes unchanged, and pre-patch `.bin` files load (§4.3) |
| **C2** Pure-prefill passes bypass the decode path (`has_prefill && has_decode` gate); `rank_memo` ignores the lists | **Yes** | With the flag on, A4 dispatches on the post-partition groups for every pass. Only all-q = 1 passes keep the `generation_ops` path; pure-MHA passes keep the context path. `MixStepPlan::new` and `supports_mixed_ops` share the role predicate. `RankKey` carries a list digest, and the memo stores pass reports. Tests for dispatch and memo aliasing (§4.3 (b), (d)) |
| **C3** Short-extend pricing: the context module has no prefix axis, and the fallback undercounts projections and has a wrong FLOP floor | **Yes** | Cold short rows use the measured prefix-0 FA-MLA context rows (`mla_cold_short_context_table`). Warm short extends use T = M_gen(Σq, h, s_min) + max(M̃_gen(r, s′) − M_gen(r, h, s_min), F), with F the absorbed-MLA FLOPs 2·Σq·⌈c/d⌉·h·d·1088 / peak (`mla_short_extend_composed`; M1 short-extend cells gate it) (§4.3) |
| **M1** The §4.2/§4.3 seam (per-token S/B, encoded aggregate vs list checks, one-token prefill chunks) and a stale two-call V-INT | **Yes** | The stripe is computed inside A4 over q = 1 decode-path rows, per row (§4.2). SpotLab sends true aggregates, and the list invariants are exact, with a fixed list order (S1-RT). V-INT is one `forward_pass_report` call. S1-DP shrinks to the pricer path plus an independent oracle (S) |
| **M2** No AISim → SpotLab counter API | **Yes** | `Engine::forward_pass_report` → `PassReport` (time + counts; memoized). IL `StepPricer::cp_counters()` is a default method. The driver writes `manifest.cp.counters`; `bracket_checks` is dropped, since there is no bracket now (§4.3 (e), §9.4) |
| **M3** The `candidate_id` claim is wrong (ids skip `[engine]`); stale `[engine.<role>]` references | **Yes** | Rust `manifest::candidate_id` and Python `_id_table` insert `candidate.cp_tuple` when `[engine].cp_tuple` is present; otherwise nothing changes. `run_id` already differs. Parity tests are in S1-P and S1-R. References fixed (§9.3, §9.4) |
| **M4** The cold-short ordering case is unverified | **Yes** | The clause is marked provisional. S1-T1 pins `[decode, cold 64, cold 1,024]` in both arrival orders from `utils.py@v0.32.0`; A4 implements the recorded rule, with a test (§4.3) |
| Minor: A4(c) needs s_min = 2 and a non-negative bracket | **Yes** | s_min = 2 is read from the grid and asserted; all four terms share b; the bracket is clamped at ≥ 0 (§4.3 (c)) |
| Minor: the context module already uses h heads | Noted | No correction there; S1-T1 records it |
| Minor: `dcp_comm` at dcp = 1 | **Yes** | Zero `*_dcp_*` ops are required at dcp = 1 (§9.3) |
| Minor: exact capacity and b_max | **Yes** | 47,146 / 47,112 blocks; 754,336 / 1,507,584 tokens; b_max 2 / 5 at 250k; the `m1_grid.py` stub is replaced by S1-F1 (§8) |
| Minor: closure verified | Noted | Unchanged |
| WP verdicts | **Adopted** | Released now: S1-C2 and S1-RT (with rev. 8's list order), beside the prep WPs. Held for the rev-8 confirm review: S1-A4, S1-DP, S1-P, S1-K2, S1-T2, S1-R, S1-E, S1-F3, Rv1. Effort ≈ 15–18 agent-days, critical path ≈ 8.5 (§11.1) |
