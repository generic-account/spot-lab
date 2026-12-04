#!/usr/bin/env python3
"""Per-rank shard memory for MLA MoE models under vLLM 0.32 DCP (G-KIMI item ii).

Arithmetic only: no AISim, no simulation. Every constant is from the pinned HF
config (Kimi-K2.5 @94b44e57, DeepSeek-V3 config in AISim's model_configs) or from
vLLM v0.32.0 source, and is cited in docs/design/cp_mla_audit.md.

vLLM 0.32 layout per rank (model_executor/models/deepseek_v2.py):
  - fused q_a + kv_a projection, router gate, norms: replicated on every TP rank;
  - q_b, kv_b (ColumnParallel), o_proj (RowParallel), shared expert and dense MLP
    (DeepseekV2MLP), embedding and lm_head (vocab-parallel): divided by TP;
  - routed experts: n_routed / EP experts per rank, intermediate divided by TP / EP.
KV (MLA latent): every TP rank stores kv_lora_rank + qk_rope_head_dim elements per
token per layer; under DCP each rank stores 1/dcp of the tokens
(v1/attention/backends/utils.py get_dcp_local_seq_lens, interleave 1).

Run `python -I tools/validation/cp/mla_memory.py` for the audit table.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, replace

GIB = 2**30
H200_HBM_AIC = 141 * GIB  # AIC system spec h200_sxm (total_gpu_capacity_bytes 151,397,597,184)
H200_HBM_NVSMI = 143771 * 2**20  # nvidia-smi total for H200 SXM [U: confirm in the launch log]
# AIC estimate_num_gpu_blocks breakdown for Kimi-K2.5 h200_sxm vllm 0.32 TP8/EP8
# (activations + runtime overhead + comm overhead), used as the non-weight overhead.
AIC_ACTIVATION_BYTES = 1_879_048_192
AIC_RUNTIME_BYTES = 3_758_096_384
AIC_COMM_BYTES = 411_041_792
AIC_OVERHEAD_BYTES = AIC_ACTIVATION_BYTES + AIC_RUNTIME_BYTES + AIC_COMM_BYTES
MLA_WORKSPACE_CAP_ROWS = 64 * 1024  # determine_chunked_prefill_workspace_size cap


@dataclass(frozen=True)
class MlaMoeModel:
    name: str
    hidden: int
    layers: int
    heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    vocab: int
    n_routed: int
    n_shared: int
    moe_inter: int
    dense_inter: int
    first_k_dense: int
    max_model_len: int
    # Weight schemes: "int4_g32" (compressed-tensors pack-quantized, BF16 group scales),
    # "fp8_b128" (FP8 E4M3 with FP32 128x128 block scales), "bf16".
    routed_scheme: str
    attn_scheme: str
    dense_scheme: str  # dense MLP and shared expert
    kv_elem_bytes: int = 2  # BF16 latent cache (vLLM --kv-cache-dtype auto)
    vision_params: int = 0

    @property
    def moe_layers(self) -> int:
        return self.layers - self.first_k_dense

    @property
    def latent_dim(self) -> int:
        return self.kv_lora_rank + self.qk_rope_head_dim


def kimi_vision_params(hidden=1152, inter=4304, depth=27, patch=14, merge=2, text=7168,
                       pos_hw=64, pos_t=4) -> int:
    """MoonViT + PatchMerger parameter count from Kimi-K2.5 vision_config (approximate:
    biases and norms included, buffers excluded)."""
    per_layer = (3 * hidden * hidden + 3 * hidden) + (hidden * hidden + hidden)
    per_layer += (hidden * inter + inter) + (inter * hidden + hidden) + 2 * 2 * hidden
    patch_embed = 3 * patch * patch * hidden + hidden + pos_hw * pos_hw * hidden + pos_t * hidden
    merged = hidden * merge * merge
    projector = 2 * merged + (merged * merged + merged) + (merged * text + text)
    return depth * per_layer + patch_embed + 2 * hidden + projector


KIMI_K25 = MlaMoeModel(
    name="Kimi-K2.5", hidden=7168, layers=61, heads=64, q_lora_rank=1536, kv_lora_rank=512,
    qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128, vocab=163840, n_routed=384,
    n_shared=1, moe_inter=2048, dense_inter=18432, first_k_dense=1, max_model_len=262144,
    routed_scheme="int4_g32", attn_scheme="bf16", dense_scheme="bf16",
    vision_params=kimi_vision_params(),
)

DEEPSEEK_V3 = MlaMoeModel(
    name="DeepSeek-V3", hidden=7168, layers=61, heads=128, q_lora_rank=1536, kv_lora_rank=512,
    qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128, vocab=129280, n_routed=256,
    n_shared=1, moe_inter=2048, dense_inter=18432, first_k_dense=3, max_model_len=163840,
    routed_scheme="fp8_b128", attn_scheme="fp8_b128", dense_scheme="fp8_b128",
)


def linear_bytes(out_features: int, in_features: int, scheme: str) -> int:
    """Stored bytes of one [out, in] linear weight, including its scales."""
    params = out_features * in_features
    if scheme == "bf16":
        return 2 * params
    if scheme == "int4_g32":
        # Packed int4 (two per byte) + one BF16 scale per 32 inputs (symmetric, no zero point).
        assert in_features % 32 == 0
        return params // 2 + 2 * out_features * (in_features // 32)
    if scheme == "fp8_b128":
        return params + 4 * math.ceil(out_features / 128) * math.ceil(in_features / 128)
    raise ValueError(f"unknown scheme {scheme!r}")


def expert_bytes(m: MlaMoeModel, inter: int, scheme: str) -> int:
    """One gated MLP (gate+up fused as w13 [2*inter, hidden], down w2 [hidden, inter])."""
    return linear_bytes(2 * inter, m.hidden, scheme) + linear_bytes(m.hidden, inter, scheme)


def weight_bytes_per_rank(m: MlaMoeModel, tp: int, ep: int, *, vision_replicated: bool = True) -> dict:
    """Itemized resident weight bytes on one rank (the tightest: all ranks are equal here
    up to vocab padding)."""
    if m.heads % tp or tp % ep or m.n_routed % ep:
        raise ValueError("unsupported layout")
    moe_tp = tp // ep
    h, L = m.hidden, m.layers
    qk_head = m.qk_nope_head_dim + m.qk_rope_head_dim
    attn_rep = linear_bytes(m.q_lora_rank + m.latent_dim, h, m.attn_scheme)  # fused q_a + kv_a
    attn_tp = (linear_bytes(m.heads * qk_head, m.q_lora_rank, m.attn_scheme)
               + linear_bytes(m.heads * (m.qk_nope_head_dim + m.v_head_dim), m.kv_lora_rank, m.attn_scheme)
               + linear_bytes(h, m.heads * m.v_head_dim, m.attn_scheme))
    norms = L * 2 * (2 * h + m.q_lora_rank + m.kv_lora_rank) + 2 * h
    routed = m.moe_layers * (m.n_routed // ep) * expert_bytes(m, m.moe_inter, m.routed_scheme) // moe_tp
    items = {
        "attention_replicated": L * attn_rep,
        "attention_tp": L * attn_tp // tp,
        "dense_mlp": m.first_k_dense * expert_bytes(m, m.dense_inter, m.dense_scheme) // tp,
        "shared_experts": m.moe_layers * expert_bytes(m, m.n_shared * m.moe_inter, m.dense_scheme) // tp,
        "router": m.moe_layers * (2 * m.n_routed * h + 4 * m.n_routed),
        "routed_experts": routed,
        "embed_and_lm_head": 2 * (2 * m.vocab * h) // tp,
        "norms": norms,
        "vision": 2 * m.vision_params // (1 if vision_replicated else tp),
    }
    items["total"] = sum(items.values())
    return items


def kv_bytes_per_stored_token(m: MlaMoeModel) -> int:
    """Bytes one rank stores per token it holds (all layers)."""
    return m.layers * m.latent_dim * m.kv_elem_bytes


def kv_bytes_per_token_per_rank(m: MlaMoeModel, dcp: int) -> float:
    """Per-rank bytes per logical token of a replica: the latent is TP-replicated and
    DCP-striped, so each rank stores 1/dcp of the tokens."""
    return kv_bytes_per_stored_token(m) / dcp


def chunked_workspace_rows(m: MlaMoeModel, *, dcp: int, max_num_seqs: int, block_size: int,
                           interleave: int = 1) -> int:
    rows = min(max(8 * m.max_model_len, 4 * max_num_seqs * block_size), MLA_WORKSPACE_CAP_ROWS)
    align = block_size if dcp == 1 else math.lcm(block_size, dcp * interleave)
    return math.ceil(max(rows, align) / align) * align


def dcp_workspace_bytes(m: MlaMoeModel, *, tp: int, dcp: int, block_size: int, max_num_seqs: int,
                        max_dcp_tokens: int, multicast: bool) -> dict:
    """Buffers that MLA allocates outside the KV pool (bf16 model dtype):
    chunked-prefill workspace (+1/dcp under DCP), and with NVLS multicast the cached
    direct symmetric-memory query-gather and KV-gather buffers (v1/attention/ops/dcp.py)."""
    rows = chunked_workspace_rows(m, dcp=dcp, max_num_seqs=max_num_seqs, block_size=block_size)
    row_bytes = m.latent_dim * 2
    out = {"chunked_prefill_workspace": (rows + (rows // dcp if dcp > 1 else 0)) * row_bytes,
           "direct_q_gather": 0, "direct_kv_gather": 0}
    if dcp > 1 and multicast:
        out["direct_q_gather"] = max_dcp_tokens * (m.heads // tp) * dcp * row_bytes
        out["direct_kv_gather"] = 2 * rows * row_bytes
    out["total"] = sum(out.values())
    return out


@dataclass(frozen=True)
class Budget:
    hbm_bytes: int = H200_HBM_AIC
    util: float = 0.9
    overhead_bytes: int = AIC_OVERHEAD_BYTES
    b_phys: int = 64  # FlashMLA get_supported_kernel_block_sizes() -> [64]
    max_num_seqs: int = 256
    max_dcp_tokens: int = 8192  # upper bound: min(max_num_batched_tokens, ...)
    multicast: bool = True
    vision_replicated: bool = True


def kv_capacity(m: MlaMoeModel, *, tp: int, ep: int, dcp: int, budget: Budget = Budget()) -> dict:
    """Integer physical KV blocks on one rank and the replica's token capacity (cp.md §5)."""
    if dcp < 1 or tp % dcp:
        raise ValueError("vLLM requires tp % dcp == 0")
    if budget.b_phys < 1:
        raise ValueError("physical block size must be positive")
    weight_items = weight_bytes_per_rank(m, tp, ep, vision_replicated=budget.vision_replicated)
    weights = weight_items["total"]
    workspace = dcp_workspace_bytes(m, tp=tp, dcp=dcp, block_size=budget.b_phys,
                             max_num_seqs=budget.max_num_seqs,
                             max_dcp_tokens=budget.max_dcp_tokens, multicast=budget.multicast)
    ws = workspace["total"]
    free = int(budget.hbm_bytes * budget.util) - weights - budget.overhead_bytes - ws
    block_bytes = budget.b_phys * kv_bytes_per_stored_token(m)
    blocks = max(0, free // block_bytes)
    usable = max(0, blocks - 1)  # block 0 is vLLM's null block
    b_sched = budget.b_phys * dcp
    max_len_blocks = math.ceil(m.max_model_len / b_sched)
    return {
        "dcp": dcp, "b_phys": budget.b_phys, "weights_bytes": weights, "weight_items": weight_items,
        "dcp_workspace_bytes": ws, "workspace_items": workspace, "free_kv_bytes": free,
        "kv_bytes_per_stored_token": kv_bytes_per_stored_token(m),
        "kv_bytes_per_token_per_rank": kv_bytes_per_token_per_rank(m, dcp),
        "block_bytes": block_bytes, "kv_blocks": blocks, "usable_blocks": usable,
        "b_sched": b_sched, "tokens_per_replica": blocks * b_sched,
        "max_len_requests": usable // max_len_blocks,
    }


def report(m: MlaMoeModel = KIMI_K25, *, tp: int = 8, ep: int = 8, budget: Budget = Budget()) -> dict:
    return {
        "model": m.name, "tp": tp, "ep": ep, "budget": budget.__dict__,
        "weights": weight_bytes_per_rank(m, tp, ep, vision_replicated=budget.vision_replicated),
        "capacity": [kv_capacity(m, tp=tp, ep=ep, dcp=d, budget=budget) for d in (1, 2, 4, 8)],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=["kimi-k2.5", "deepseek-v3"], default="kimi-k2.5")
    ap.add_argument("--hbm", choices=["aic", "nvsmi"], default="aic")
    ap.add_argument("--b-phys", type=int, default=Budget.b_phys)
    ap.add_argument("--no-multicast", action="store_true")
    ap.add_argument("--vision-sharded", action="store_true")
    ap.add_argument("--kv-fp8", action="store_true", help="FP8 latent cache (not the vLLM default)")
    args = ap.parse_args()
    m = KIMI_K25 if args.model == "kimi-k2.5" else DEEPSEEK_V3
    if args.kv_fp8:
        m = replace(m, kv_elem_bytes=1)
    budget = Budget(hbm_bytes=H200_HBM_AIC if args.hbm == "aic" else H200_HBM_NVSMI,
                    b_phys=args.b_phys, multicast=not args.no_multicast, vision_replicated=not args.vision_sharded)
    print(json.dumps(report(m, budget=budget), indent=1))


if __name__ == "__main__":
    main()
