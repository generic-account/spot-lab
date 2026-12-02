"""Static feasibility (arch §10.1): configuration-level rules, evaluated per role and per pair.

Every rule appends a short machine-readable reason (`rule:detail`) instead of stopping at the
first failure, so `candidates.parquet` shows all reasons for a rejection.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from . import speculation as S
from .catalog import GIB, CoverageIndex, ILModel, InstanceType, il_gpus_per_node


def round_half_away(x: float) -> int:
    """Rust `f64::round` (half away from zero); Python's round() is banker's rounding."""
    return int(math.floor(x + 0.5)) if x >= 0 else -int(math.floor(-x + 0.5))


@dataclass(frozen=True)
class RoleChoice:
    role: str
    instance_type: str
    tp: int
    ep: int
    pp: int
    replicas: int
    spot_fraction: float
    standby: int
    # IL ParallelConfig.dp_attention: attention data-parallel over the `tp` GPUs (tp ranks, each
    # holding its own sequences' full-head KV); experts still shard by `ep` | `tp` (patch 2b).
    dp_attention: bool = False
    # Speculative decoding (planner `spec` axis, docs/design/specdec.md): "off" | "mtp-<n>" |
    # "eagle3-<n>" | "ngram-<n>". Not part of `[candidate.<role>]`: the run gets
    # `[roles.<role>.spec]` instead.
    spec: str = "off"

    def table(self) -> dict:
        """The run.v2 `[candidate.<role>]` table (floats stay floats for stable ids). `dp_attention`
        appears only when set, so TP-attention candidates keep their ids."""
        t = {
            "instance_type": self.instance_type,
            "tp": int(self.tp),
            "ep": int(self.ep),
            "replicas": int(self.replicas),
            "spot_fraction": float(self.spot_fraction),
            "standby": int(self.standby),
        }
        if self.dp_attention:
            t["dp_attention"] = True
        return t


@dataclass
class Context:
    root: Path
    types: Dict[str, InstanceType]
    model: ILModel
    model_entry: dict
    coverage: Optional[CoverageIndex]
    timing: dict
    workload: dict  # catalog.workload_stats
    registry: dict
    workspace_frac: float = 0.10  # IL fallback only: 1 − gpu_memory_utilization
    # "auto": [engine].hardware = "auto" (spotlab-run derives the IL hardware from the provider
    # catalog + GPU spec; no per-shape IL hardware TOML). "registry": the registry's IL hardware
    # name is written and its gpus_per_node must equal the instance's GPUs.
    il_hardware_mode: str = "auto"
    # experiment `[speculation]` (acceptance table, drafter_kv) and the model's EAGLE-3 draft
    # checkpoint config.json (registry `eagle3_draft_config`), if any.
    speculation: dict = field(default_factory=dict)
    eagle3_draft_config: Optional[dict] = None


@dataclass
class RoleResult:
    ok: bool
    reasons: List[str] = field(default_factory=list)
    derived: dict = field(default_factory=dict)


def check_role(rc: RoleChoice, ctx: Context) -> RoleResult:
    reasons: List[str] = []
    der: dict = {}
    t = ctx.types.get(rc.instance_type)
    if t is None:
        return RoleResult(False, [f"type_not_in_catalog:{rc.instance_type}"])
    der["gpu"] = t.gpu
    der["gpus_per_instance"] = t.gpus
    # --- speculative decoding: model support (coverage gating below)
    spec_key = S.coverage_key(rc.spec)
    if spec_key[0] is not None:
        der["spec"] = rc.spec
        why = S.unsupported(ctx.model_entry, rc.spec)
        if why:
            reasons.append(why)
        if rc.role == "prefill" and spec_key[0] == "ngram":
            reasons.append("spec_unsupported:ngram_on_prefill")
    if t.on_demand_per_hour is None:
        reasons.append("type_has_no_price")
    if rc.pp != 1:
        reasons.append(f"pp_deferred:{rc.pp}")
    if not 0.0 <= rc.spot_fraction <= 1.0:
        reasons.append(f"spot_fraction_range:{rc.spot_fraction}")
    if rc.standby < 0:
        reasons.append("standby_negative")
    # --- TP / EP
    if rc.tp < 1 or rc.tp > t.gpus:
        reasons.append(f"tp_exceeds_gpus:{rc.tp}>{t.gpus}")
    elif t.gpus % rc.tp != 0:
        reasons.append(f"tp_not_divide_gpus:{rc.tp}∤{t.gpus}")
    if rc.dp_attention:
        # tp ranks of one GPU each, attention unsharded: heads need not divide tp.
        if rc.tp < 2:
            reasons.append(f"dp_attention_needs_tp:{rc.tp}")
    else:
        for h in sorted(set(ctx.model.attn_heads)):
            if h % rc.tp != 0:
                reasons.append(f"tp_not_divide_heads:{rc.tp}∤{h}")
        for h in sorted(set(ctx.model.kv_heads)):
            if h % rc.tp != 0:
                reasons.append(f"tp_not_divide_kv_heads:{rc.tp}∤{h}")
    dense = ctx.model_entry.get("family", "dense") == "dense" or not ctx.model.routed_experts
    if dense:
        if rc.ep != 1:
            reasons.append(f"ep_on_dense:{rc.ep}")
    else:
        if rc.ep < 1 or rc.tp % rc.ep != 0:
            reasons.append(f"ep_not_divide_tp:{rc.ep}∤{rc.tp}")
        if ctx.model.routed_experts % max(rc.ep, 1) != 0:
            reasons.append(f"experts_not_divide_ep:{ctx.model.routed_experts}∤{rc.ep}")
    # --- packing
    if rc.tp >= 1 and t.gpus % rc.tp == 0:
        rpi = t.gpus // rc.tp
        der["replicas_per_instance"] = rpi
        if rc.replicas < 1 or rc.replicas % rpi != 0:
            reasons.append(f"packing:{rc.replicas}_replicas_not_multiple_of_{rpi}_per_instance")
        else:
            n = rc.replicas // rpi
            der["instances"] = n
            der["spot_instances"] = round_half_away(rc.spot_fraction * n)
            der["standby_instances"] = rc.standby
            der["gpus_total"] = (n + rc.standby) * t.gpus
            if t.on_demand_per_hour is not None:
                der["on_demand_usd_per_hour"] = (n + rc.standby) * t.on_demand_per_hour
    # --- IL hardware. "auto": spotlab-run derives it (GPU spec must exist). Explicit hardware:
    # the IL hardware's gpus_per_node must equal the instance's GPUs.
    il_hw = (ctx.registry.get("il_hardware") or {}).get(t.gpu)
    if il_hw is None:
        reasons.append(f"no_il_hardware:{t.gpu}")
    elif ctx.il_hardware_mode == "auto":
        der["il_hardware"] = "auto"
    elif ctx.il_hardware_mode == "registry":
        der["il_hardware"] = il_hw
        gpn = il_gpus_per_node(ctx.root, il_hw)
        if gpn is not None and gpn != t.gpus:
            reasons.append(f"il_hardware_gpus_per_node:{il_hw}={gpn}!={t.gpus}")
    else:
        raise ValueError(f"il_hardware_mode {ctx.il_hardware_mode!r}: 'auto' | 'registry'")
    # --- context (spotlab-run refuses meta.max_context != model.max_seq_len)
    meta_ctx = (ctx.workload.get("meta") or {}).get("max_context")
    if meta_ctx is not None and int(meta_ctx) != ctx.model.max_seq_len:
        reasons.append(f"workload_max_context:{meta_ctx}!={ctx.model.max_seq_len}")
    max_unit = int(ctx.workload.get("max_unit_tokens") or ctx.model.max_seq_len)
    der["max_unit_tokens"] = max_unit
    # --- coverage tuple, HBM fit, silicon coverage, mixed ops
    tm = ctx.timing
    b_kv = max(int(tm.get("kv_block_size", 16)), 16)
    der["block_size"] = b_kv
    prec = (ctx.model_entry.get("precision") or {}).get(tm.get("precision", "bf16"), tm.get("precision", "bf16"))
    cov = None
    if ctx.coverage is not None:
        cov = ctx.coverage.find(ctx.model_entry.get("coverage_label"), t.gpu, tm.get("backend", "vllm"), prec,
                                rc.tp, rc.ep, tm.get("backend_version"), tm.get("kv_block_size"), spec=spec_key)
        if cov is None:
            reasons.append(f"no_coverage_tuple:{ctx.model_entry.get('coverage_label')}/{t.gpu}/tp{rc.tp}/ep{rc.ep}/{prec}"
                           + (f"/{rc.spec}" if spec_key[0] else ""))
        else:
            der["coverage_source"] = cov.source
            der["spec_sha"] = cov.spec_sha
            if rc.dp_attention:
                # coverage.json has no attention-DP axis: the TP-attention tuple of the same
                # (tp, ep) stands in for silicon coverage of the expert sharding; the AISim spec
                # must be compiled with attention_dp_size = tp (`<sha>.adp<tp>.bin` in timing_dir).
                der["coverage_proxy"] = "tp_attention"
                der["spec_sha"] = f"{cov.spec_sha}.adp{rc.tp}"
            if not cov.usable:
                reasons.append("coverage_not_usable")
            if cov.worker_types is not None and rc.role not in cov.worker_types:
                reasons.append(f"worker_type_unsupported:{rc.role}")
            smin = float(tm.get("silicon_frac_min", 0.0))
            worst, which = cov.silicon_over(max_unit)
            der["silicon_min"] = worst
            # Extrapolation is labeled (measured_frac), not rejected: silicon_frac_min > 0 is an
            # opt-in sensitivity filter only (docs/schemas.md §4/§5).
            phases = {"prefill": ("prefill",), "decode": ("decode",)}.get(rc.role, ("prefill", "decode"))
            der["measured_frac"] = cov.measured_frac(ctx.workload.get("work") or {}, phases)
            if smin > 0 and not (worst >= smin):
                reasons.append(f"silicon_coverage:{worst:.3f}<{smin}")
            if bool(tm.get("mixed_prefill", True)) and cov.mixed_supported is False:  # = plan.mixed_prefill
                reasons.append("mixed_ops_unsupported")
    # HBM fit: coverage (AISim) memory when available, else IL TOML math.
    hbm = t.hbm_gib_per_gpu * GIB
    if rc.dp_attention:
        # IL memory under DP-attention (ClusterSpec::resident_weight_bytes): weights once plus
        # the attention projections on every further rank; each rank holds whole sequences.
        tp = max(rc.tp, 1)
        free = hbm * (1 - ctx.workspace_frac) - (ctx.model.weight_bytes
                                                  + (tp - 1) * ctx.model.attn_weight_bytes) / tp
        der["fit_source"] = "il_toml_dp_attention"
        per_tok = ctx.model.kv_bytes(1)
        der["kv_tokens_per_replica"] = tp * int(max(free, 0) / per_tok) if per_tok > 0 else 0
        need = ctx.model.kv_bytes(max_unit)
        if free <= 0:
            reasons.append("hbm_fit:weights")
        elif need > free:
            reasons.append(f"hbm_fit:kv_one_max_unit:{need / GIB:.1f}GiB>{free / GIB:.1f}GiB")
    elif cov is not None and cov.kv_tokens_per_replica is not None:
        if cov.fits is False:
            reasons.append("hbm_fit:weights")
        der["kv_tokens_per_replica"] = int(cov.kv_tokens_per_replica)
        der["fit_source"] = "coverage"
        if cov.kv_tokens_per_replica < max_unit:
            reasons.append(f"hbm_fit:kv_one_max_unit:{cov.kv_tokens_per_replica}<{max_unit}")
    else:
        tp = max(rc.tp, 1)
        free = hbm * (1 - ctx.workspace_frac) - ctx.model.weight_bytes / tp
        need = ctx.model.kv_bytes(max_unit) / tp
        der["fit_source"] = "il_toml"
        per_tok = ctx.model.kv_bytes(1) / tp
        der["kv_tokens_per_replica"] = int(max(free, 0) / per_tok) if per_tok > 0 else 0
        if free <= 0:
            reasons.append("hbm_fit:weights")
        elif need > free:
            reasons.append(f"hbm_fit:kv_one_max_unit:{need / GIB:.1f}GiB>{free / GIB:.1f}GiB")
    # --- drafter KV and weights in the capacity (specdec §3.7; labeled `drafter_kv`)
    if spec_key[0] is not None and der.get("kv_tokens_per_replica") is not None:
        mode = S.drafter_kv_mode({"speculation": ctx.speculation})
        der["drafter_kv"] = mode
        if mode == "counted":
            dcfg = ctx.eagle3_draft_config if spec_key[0] == "eagle3" else None
            if spec_key[0] == "eagle3" and dcfg is None:
                reasons.append("spec_unsupported:eagle3_no_draft_config")
            else:
                kv_extra, wbytes = S.drafter_bytes(ctx.model, spec_key[0], dcfg)
                tp = max(rc.tp, 1)
                per_tok = ctx.model.kv_bytes(1) / (1 if rc.dp_attention else tp)
                der["drafter_kv_bytes_per_token"] = kv_extra
                der["drafter_weight_bytes"] = wbytes
                der["kv_tokens_per_replica"] = S.adjust_capacity(
                    int(der["kv_tokens_per_replica"]), per_tok, 1 if rc.dp_attention else tp, kv_extra, wbytes)
    kvb = int(tm.get("kv_blocks", 0) or 0)
    der["kv_blocks"] = kvb if kvb > 0 else int(der.get("kv_tokens_per_replica", 0)) // b_kv
    return RoleResult(not reasons, reasons, der)


def check_pair(p: RoleChoice, d: RoleChoice, rp: RoleResult, rd: RoleResult) -> List[str]:
    """P/D pair rules. Roles may differ in hardware, TP and KV capacity: the planner writes
    per-role `[engine.prefill]` / `[engine.decode]` tables. KV layouts are compatible when the
    model, KV precision and block size are shared (always true here)."""
    reasons = []
    if rp.derived.get("block_size") != rd.derived.get("block_size"):
        reasons.append("pd_block_size_mismatch")
    return reasons
