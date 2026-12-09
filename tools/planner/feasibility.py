"""Static feasibility (arch §10.1): configuration-level rules, evaluated per role and per pair.

Every rule appends a short machine-readable reason (`rule:detail`) instead of stopping at the
first failure, so `candidates.parquet` shows all reasons for a rejection.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional

from . import speculation as S
from . import pp as PPL
from .catalog import GIB, CoverageIndex, ILModel, InstanceType, il_gpus_per_node
from .layout import MarketCounts, RoleLayout, round_half_away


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
    # experiment.v3 candidate-level shape axes (search-v3 §3.3/§3.1): engine variant ("" = the
    # model's default / v2) and scheduler profile ("" = vllm_default / v2 explicit limits).
    # Not part of the role table: they go to [candidate].variant / .scheduler_profile.
    variant: str = ""
    scheduler_profile: str = ""
    # Speculative decoding (planner `spec` axis, docs/design/specdec.md): "off" | "mtp-<n>" |
    # "eagle3-<n>" | "ngram-<n>". Not part of `[candidate.<role>]`: the run gets
    # `[roles.<role>.spec]` instead.
    spec: str = "off"
    # "pp": a configured PP role (pp.md §7; `[search] multi_instance = "pp"` and width P > 1).
    # "" = legacy (single-member replicas; a legacy width > 1 is rejected as pp_deferred).
    multi_instance: str = ""

    @property
    def is_pp(self) -> bool:
        return self.multi_instance == "pp"

    def shape(self) -> "RoleChoice":
        """The replica-count-independent shape of this choice (search-v3 §3.4)."""
        return RoleChoice(self.role, self.instance_type, self.tp, self.ep, self.pp, 0, 0.0, 0, self.dp_attention,
                          self.variant, self.scheduler_profile, self.spec, self.multi_instance)

    def shape_table(self) -> dict:
        t = {"instance_type": self.instance_type, "tp": int(self.tp), "ep": int(self.ep), "pp": int(self.pp),
             "dp_attention": bool(self.dp_attention), "variant": self.variant,
             "scheduler_profile": self.scheduler_profile or "vllm_default"}
        if self.spec != "off":  # absent when off: existing shape keys are unchanged
            t["spec"] = self.spec
        if self.is_pp:  # absent for legacy shapes: existing shape keys are unchanged
            t["multi_instance"] = "pp"
        return t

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
        if self.is_pp:
            # Configured PP role (run config `[candidate.<role>]`, Rust RoleConfig): the width and
            # the role-level selector. Legacy tables omit both, so their ids are unchanged.
            t["pp"] = int(self.pp)
            t["multi_instance"] = "pp"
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
    # experiment.v3: engine variants by name (search-v3 §3.3); None = v2 (one model per experiment).
    variants: Optional[Dict[str, "Variant"]] = None
    v3: bool = False
    provider_path: Optional[Path] = None
    # experiment `[speculation]` (acceptance table, drafter_kv) and the model's EAGLE-3 draft
    # checkpoint config.json (registry `eagle3_draft_config`), if any.
    speculation: dict = field(default_factory=dict)
    eagle3_draft_config: Optional[dict] = None
    # PP-stage coverage (pp_coverage.json): read by check_pp_shape only, after `coverage`.
    pp_coverage: Optional[CoverageIndex] = None

    def variant_of(self, name: str) -> "Variant":
        if self.variants is not None and name in self.variants:
            return self.variants[name]
        if name:
            raise KeyError(f"unknown variant {name!r}")
        tm = self.timing
        prec = (self.model_entry.get("precision") or {}).get(tm.get("precision", "bf16"), tm.get("precision", "bf16"))
        return Variant("", self.model, self.model_entry.get("coverage_label"), prec,
                       str(self.model_entry.get("il_toml", "")), "", self.model_entry.get("lifecycle_key"), "",
                       "headline")


@dataclass
class Variant:
    """One engine variant of a model (registry [models.<id>.variants.<name>])."""
    name: str
    model: ILModel
    coverage_label: Optional[str]
    coverage_precision: str
    il_toml: str
    kv_dtype: str
    lifecycle_key: Optional[str]
    checkpoint: str
    role: str  # "headline" | "sensitivity"


@dataclass
class RoleResult:
    ok: bool
    reasons: List[str] = field(default_factory=list)
    derived: dict = field(default_factory=dict)
    layout: Optional[RoleLayout] = None
    # Configured PP roles only: the resolved stage layout (pp.md §4; tools/planner/pp.py).
    pp: Optional["PPL.PPLayout"] = None


def check_role(rc: RoleChoice, ctx: Context) -> RoleResult:
    """Shape rules (`check_shape`) plus the replica-count rules (fleet ranges, packing)."""
    sh = check_shape(rc.shape(), ctx)
    if sh.derived.get("type_missing"):
        return RoleResult(False, list(sh.reasons), {})
    reasons = list(sh.reasons)
    der = dict(sh.derived)
    layout = sh.layout
    t = ctx.types[rc.instance_type]
    if not 0.0 <= rc.spot_fraction <= 1.0:
        reasons.append(f"spot_fraction_range:{rc.spot_fraction}")
    if rc.standby < 0:
        reasons.append("standby_negative")
    # --- packing
    if layout.replicas_per_instance:
        n = layout.instances_for_replicas(rc.replicas)
        if rc.replicas < 1 or layout.replicas_for_instances(n) != rc.replicas:
            reasons.append(f"packing:{rc.replicas}_replicas_not_multiple_of_{layout.replicas_per_instance}_per_instance")
        else:
            if layout.is_pp:
                markets = MarketCounts.from_groups(n, layout.instances_per_replica, rc.spot_fraction, rc.standby)
            else:
                markets = MarketCounts.from_fraction(n, rc.spot_fraction, rc.standby)
            layout = replace(layout, markets=markets)
            der["instances"] = n
            der["spot_instances"] = markets.count("active", "spot")
            der["standby_instances"] = rc.standby
            der["gpus_total"] = (n + rc.standby) * t.gpus
            if t.on_demand_per_hour is not None:
                der["on_demand_usd_per_hour"] = (n + rc.standby) * t.on_demand_per_hour
    # Shape-level derived values first, then the replica-level ones (v2 column order).
    order = ["gpu", "gpus_per_instance", "replicas_per_instance", "instances", "spot_instances",
             "standby_instances", "gpus_total", "on_demand_usd_per_hour"]
    out = {k: der[k] for k in order if k in der}
    out.update({k: v for k, v in der.items() if k not in out})
    return RoleResult(not reasons, reasons, out, layout, sh.pp)


VLLM_DEFAULT = "vllm_default"
KV_DERIVED = "kv_derived"
BATCHED_DP_ALL2ALL = ("deepep_low_latency", "nixl_ep")


def vllm_batch_defaults(ctx: Context, gpu: str, *, max_model_len: int, dp_attention: bool, ep: int,
                        tp: int) -> dict:
    """vLLM `EngineArgs.get_batch_defaults` at the experiment's backend_version (search-v3 §3.1):
    {max_num_seqs, max_num_batched_tokens, batch_tier, vllm_version}. Raises KeyError when the
    version or GPU has no tier entry in the registry. The limits are per DP rank (IL schedules each
    DP-attention rank as its own worker with these limits)."""
    tm = ctx.timing
    ver = str(tm.get("backend_version", ""))
    table = (ctx.registry.get("vllm_batch_tier") or {}).get(ver)
    if table is None:
        raise KeyError(f"no_tier_for_backend_version:{ver}")
    tier = (table.get("gpu") or {}).get(gpu)
    if tier is None:
        raise KeyError(f"no_tier_for_gpu:{gpu}@{ver}")
    v = table["tiers"][tier]
    seqs, tokens = int(v["max_num_seqs"]), int(v["max_num_batched_tokens"])
    if tm.get("performance_mode") == "throughput":
        seqs, tokens = 2 * seqs, 2 * tokens
    if dp_attention and ep > 1 and tp > 1 and tm.get("all2all_backend") in BATCHED_DP_ALL2ALL:
        tokens = 256  # use_batched_dp_moe (v0.32.0 config/parallel.py)
    tokens = min(seqs * int(max_model_len), tokens)
    seqs = min(seqs, tokens)
    return {"max_num_seqs": seqs, "max_num_batched_tokens": tokens, "batch_tier": tier, "vllm_version": ver}


# [timing].kv_sizing: KV pool per replica on the coverage path. "aisim" (default) keeps the
# coverage tuple's aisim.capacity.estimate_num_gpu_blocks figure. A tools/kv_sizing.PROFILES
# name ("vllm_le_0.19", "vllm_0.32") is an OPT-IN sensitivity that follows vLLM's startup sizing
# (docs/design/ttft-kv-sizing.md); its reserve constants are empirical (fitted to startup logs).
DEFAULT_KV_SIZING = "aisim"


def kv_sizing_name(tm: dict) -> str:
    from tools import kv_sizing as K

    return K.check_name(str(tm.get("kv_sizing", DEFAULT_KV_SIZING)))


def _needs_defaults(rc: RoleChoice, tm: dict) -> bool:
    return (VLLM_DEFAULT in (tm.get("max_num_seqs", VLLM_DEFAULT), tm.get("max_batched_tokens", VLLM_DEFAULT))
            or rc.scheduler_profile == KV_DERIVED)


def scheduler_inputs(rc: RoleChoice, ctx: Context, gpu: str, model: ILModel) -> dict:
    """The scheduler limits the run config emits for this role, BEFORE any `kv_derived` cap:
    v2 the [timing] values as given (run_config.scheduler_section: defaults 256 / 8192); v3 the
    integer [timing] overrides, else vLLM's per-hardware defaults (``vllm_batch_defaults``,
    whose KeyError propagates)."""
    tm = ctx.timing
    if not ctx.v3:
        return {"max_num_seqs": int(tm.get("max_num_seqs", 256)),
                "max_num_batched_tokens": int(tm.get("max_batched_tokens", 8192))}
    out: dict = {}
    if _needs_defaults(rc, tm):
        out = vllm_batch_defaults(ctx, gpu, max_model_len=model.max_seq_len, dp_attention=rc.dp_attention,
                                  ep=rc.ep, tp=rc.tp)
    if tm.get("max_num_seqs", VLLM_DEFAULT) != VLLM_DEFAULT:
        out["max_num_seqs"] = int(tm["max_num_seqs"])
    if tm.get("max_batched_tokens", VLLM_DEFAULT) != VLLM_DEFAULT:
        out["max_num_batched_tokens"] = int(tm["max_batched_tokens"])
    return out


def _vllm_kv_pool(rc: RoleChoice, ctx: Context, t: InstanceType, model: ILModel, var: "Variant", cov,
                  der: dict):
    """vLLM's startup KV pool per rank for this role (tools/kv_sizing.py), or None with
    ``der["kv_sizing_fallback"]`` set when a profile was asked for but does not apply (the
    coverage figure is kept). Inputs: the emitted scheduler limits (``scheduler_inputs``; a
    `kv_derived` cap is applied later to those limits, so the pool is sized at the uncapped
    max_num_seqs: the larger sampler reserve, i.e. conservative). Loaded weights: logged for
    (profile, checkpoint label, GPU, TP, EP) when the role runs the checkpoint's precision; else
    the IL TOML's bytes (weights + block scales) when the IL TOML is that precision (checkpoint,
    or a named variant with its own TOML); else the coverage tuple's AISim per-rank weights
    (runtime quantization of a checkpoint TOML)."""
    from tools import kv_sizing as K

    tm = ctx.timing
    name = kv_sizing_name(tm)
    if name == "aisim":
        return None
    prof = K.PROFILES[name]
    entry = ctx.model_entry
    vocab = entry.get("vocab_size") or (entry.get("pp") or {}).get("vocab_size")
    tp = max(rc.tp, 1)
    why = None
    sched = None
    if int(tm.get("kv_blocks", 0) or 0) > 0:
        why = "explicit_kv_blocks"  # [timing].kv_blocks wins: the profile is not applied
    elif model.has_non_attention_kv or model.mla_kv_bytes_per_stored_token is not None:
        why = "kv_layout_not_gqa"
    elif not vocab:
        why = "no_vocab_size"
    elif tm.get("backend", "vllm") != "vllm":
        why = f"backend:{tm.get('backend')}"
    else:
        try:
            sched = scheduler_inputs(rc, ctx, t.gpu, model)
        except KeyError:
            why = "no_scheduler_defaults"
    if why is None:
        why = prof.unsupported(t.gpu, tp, sched["max_num_batched_tokens"])
    checkpoint = var.coverage_precision == "checkpoint"
    if checkpoint or var.name:
        fallback = K.Weights(model.load_bytes_per_rank(tp), "il_toml")
    elif cov.weights_gib_per_rank is not None:
        fallback = K.Weights(float(cov.weights_gib_per_rank) * GIB, "aisim_coverage")
    else:
        why = why or f"no_weights_for_precision:{var.coverage_precision}"
    if why is not None:
        der["kv_sizing_fallback"] = why
        return None
    w = K.resolve_weights(prof, var.coverage_label if checkpoint else None, t.gpu, tp, rc.ep, fallback)
    big = 10 * model.max_seq_len  # past every window: the per-token growth is the full-attention bytes
    full = model.kv_bytes_per_rank(big + 1, tp) - model.kv_bytes_per_rank(big, tp)
    return K.size_pool(prof, total_gib=K.DEVICE_TOTAL_GIB[t.gpu], weights=w, max_num_seqs=sched["max_num_seqs"],
                       max_num_batched_tokens=sched["max_num_batched_tokens"], vocab=int(vocab),
                       full_bytes_per_token=full, block_size=max(int(tm.get("kv_block_size", 16)), 16),
                       overrides=K.Overrides.from_timing(tm))


def _il_hardware(t: InstanceType, ctx: Context, der: dict, reasons: List[str]) -> None:
    """IL hardware. "auto": spotlab-run derives it (GPU spec must exist). Explicit hardware: the
    IL hardware's gpus_per_node must equal the instance's GPUs."""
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


def check_shape(rc: RoleChoice, ctx: Context) -> RoleResult:
    """Replica-count-independent rules of one shape (search-v3 §3.4): TP vs heads and GPUs, EP,
    HBM fit of one max unit, coverage tuple and measured_frac, IL hardware, scheduler limits (v3)."""
    if rc.is_pp:
        return check_pp_shape(rc, ctx)
    reasons: List[str] = []
    der: dict = {}
    t = ctx.types.get(rc.instance_type)
    if t is None:
        return RoleResult(False, [f"type_not_in_catalog:{rc.instance_type}"], {"type_missing": True})
    try:
        var = ctx.variant_of(rc.variant)
    except KeyError:
        return RoleResult(False, [f"unknown_variant:{rc.variant}"], {"type_missing": True})
    model = var.model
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
    # --- TP / EP
    layout = RoleLayout.on_instance(rc.tp, rc.ep, rc.pp, t.gpus, exact=True)
    if rc.tp < 1 or rc.tp > t.gpus:
        reasons.append(f"tp_exceeds_gpus:{rc.tp}>{t.gpus}")
    elif not layout.replicas_per_instance:
        reasons.append(f"tp_not_divide_gpus:{rc.tp}∤{t.gpus}")
    if rc.dp_attention:
        # tp ranks of one GPU each, attention unsharded: heads need not divide tp.
        if rc.tp < 2:
            reasons.append(f"dp_attention_needs_tp:{rc.tp}")
        if model.has_non_attention_kv:
            # search-v3 §3.8: the DP-attention KV accounting below is GQA-only; models with
            # compressed / MLA / state KV would get a vacuous fit. Rejected until the planner
            # reads the IL TOML's full per-token KV bytes.
            reasons.append("dp_attention_non_gqa_kv")
    else:
        for h in sorted(set(model.attn_heads)):
            if h % rc.tp != 0:
                reasons.append(f"tp_not_divide_heads:{rc.tp}∤{h}")
        for h in sorted(set(model.kv_heads)):
            # vLLM shards KV heads when TP divides them and replicates each head on TP/h ranks
            # when h divides TP (one head per rank; KV sized by `ILModel.kv_bytes_per_rank`).
            if h % rc.tp != 0 and rc.tp % h != 0:
                reasons.append(f"tp_not_divide_kv_heads:{rc.tp}∤{h}")
    dense = ctx.model_entry.get("family", "dense") == "dense" or not model.routed_experts
    if dense:
        if rc.ep != 1:
            reasons.append(f"ep_on_dense:{rc.ep}")
    else:
        if rc.ep < 1 or rc.tp % rc.ep != 0:
            reasons.append(f"ep_not_divide_tp:{rc.ep}∤{rc.tp}")
        if model.routed_experts % max(rc.ep, 1) != 0:
            reasons.append(f"experts_not_divide_ep:{model.routed_experts}∤{rc.ep}")
    if layout.replicas_per_instance:
        der["replicas_per_instance"] = layout.replicas_per_instance
    _il_hardware(t, ctx, der, reasons)
    # --- context (spotlab-run refuses meta.max_context != model.max_seq_len)
    meta_ctx = (ctx.workload.get("meta") or {}).get("max_context")
    if meta_ctx is not None and int(meta_ctx) != model.max_seq_len:
        reasons.append(f"workload_max_context:{meta_ctx}!={model.max_seq_len}")
    max_unit = int(ctx.workload.get("max_unit_tokens") or model.max_seq_len)
    der["max_unit_tokens"] = max_unit
    # --- coverage tuple, HBM fit, silicon coverage, mixed ops
    tm = ctx.timing
    b_kv = max(int(tm.get("kv_block_size", 16)), 16)
    der["block_size"] = b_kv
    prec = var.coverage_precision
    label = var.coverage_label
    cov = None
    if ctx.coverage is not None:
        cov = ctx.coverage.find(label, t.gpu, tm.get("backend", "vllm"), prec,
                                rc.tp, rc.ep, tm.get("backend_version"), tm.get("kv_block_size"), spec=spec_key,
                                pp=rc.pp, worker_type=rc.role)
        if cov is None:
            reasons.append(f"no_coverage_tuple:{label}/{t.gpu}/tp{rc.tp}/ep{rc.ep}/{prec}"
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
        free = hbm * (1 - ctx.workspace_frac) - (model.weight_bytes
                                                  + (tp - 1) * model.attn_weight_bytes) / tp
        der["fit_source"] = "il_toml_dp_attention"
        if kv_sizing_name(tm) != "aisim":
            der["kv_sizing_fallback"] = "dp_attention"
        per_tok = model.kv_bytes(1)
        der["kv_tokens_per_replica"] = tp * int(max(free, 0) / per_tok) if per_tok > 0 else 0
        need = model.kv_bytes(max_unit)
        if free <= 0:
            reasons.append("hbm_fit:weights")
        elif need > free:
            reasons.append(f"hbm_fit:kv_one_max_unit:{need / GIB:.1f}GiB>{free / GIB:.1f}GiB")
    elif cov is not None and cov.kv_tokens_per_replica is not None:
        if cov.fits is False:
            reasons.append("hbm_fit:weights")
        pool = _vllm_kv_pool(rc, ctx, t, model, var, cov, der)
        if pool is None:
            kv_tok = int(cov.kv_tokens_per_replica)
            der["fit_source"] = "coverage"
        else:
            kv_tok = pool.tokens  # per rank = per replica: each rank holds every token for its heads
            der["fit_source"] = f"coverage+{pool.profile}"
            der["kv_tokens_aisim"] = int(cov.kv_tokens_per_replica)
            der.update(pool.meta())
            if kv_tok <= 0 and "hbm_fit:weights" not in reasons:
                reasons.append("hbm_fit:weights")
        der["kv_tokens_per_replica"] = kv_tok
        if kv_tok < max_unit:
            reasons.append(f"hbm_fit:kv_one_max_unit:{kv_tok}<{max_unit}")
    else:
        tp = max(rc.tp, 1)
        # K/V projections are replicated with the KV heads (vLLM), not sharded.
        free = hbm * (1 - ctx.workspace_frac) - model.weight_bytes_per_rank(tp)
        der["fit_source"] = "il_toml"
        if kv_sizing_name(tm) != "aisim":
            der["kv_sizing_fallback"] = "no_coverage"
        if model.kv_replicated(tp):
            # Fewer KV heads than ranks: each rank holds a whole head (vLLM replication).
            need = model.kv_bytes_per_rank(max_unit, tp)
            per_tok = model.kv_bytes_per_rank(1, tp)
            der["kv_replicated"] = True
        else:
            need = model.kv_bytes(max_unit) / tp
            per_tok = model.kv_bytes(1) / tp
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
                kv_extra, wbytes = S.drafter_bytes(model, spec_key[0], dcfg)
                tp = max(rc.tp, 1)
                kv_rank = S.drafter_kv_bytes_per_rank(model, spec_key[0], dcfg, 1 if rc.dp_attention else tp)
                if not rc.dp_attention and model.kv_replicated(tp):
                    per_tok = model.kv_bytes_per_rank(1, tp)
                else:
                    per_tok = model.kv_bytes(1) / (1 if rc.dp_attention else tp)
                der["drafter_kv_bytes_per_token"] = kv_extra
                der["drafter_weight_bytes"] = wbytes
                der["kv_tokens_per_replica"] = S.adjust_capacity(
                    int(der["kv_tokens_per_replica"]), per_tok, 1 if rc.dp_attention else tp, kv_extra, wbytes,
                    kv_extra_rank=kv_rank)
    kvb = int(tm.get("kv_blocks", 0) or 0)
    der["kv_blocks"] = kvb if kvb > 0 else int(der.get("kv_tokens_per_replica", 0)) // b_kv
    if ctx.v3:
        _scheduler_limits(rc, ctx, t.gpu, model, der, reasons)
    return RoleResult(not reasons, reasons, der, layout)


def _scheduler_limits(rc: RoleChoice, ctx: Context, gpu: str, model: ILModel, der: dict, reasons: List[str]) -> None:
    """experiment.v3 scheduler limits per shape (search-v3 §3.1): integer [timing] overrides,
    else vLLM's per-hardware defaults; `kv_derived` caps max_num_seqs at KV capacity / the mean
    reserved footprint (input + output tokens per request, vLLM full-sequence admission)."""
    try:
        lim = scheduler_inputs(rc, ctx, gpu, model)
    except KeyError as e:
        reasons.append(f"vllm_default:{e.args[0]}")
        return
    if "batch_tier" in lim:
        der["batch_tier"] = lim["batch_tier"]
        der["vllm_version"] = lim["vllm_version"]
    seqs, tokens = lim["max_num_seqs"], lim["max_num_batched_tokens"]
    if rc.scheduler_profile == KV_DERIVED:
        foot = ctx.workload.get("mean_unit_tokens")
        if not foot:
            reasons.append("kv_derived_needs_request_lengths")
            return
        kv = int(der.get("kv_tokens_per_replica", 0))
        if rc.dp_attention:
            kv //= max(rc.tp, 1)  # the limits apply per DP rank
        seqs = max(1, min(seqs, int(kv // float(foot))))
    der["max_num_seqs"] = int(seqs)
    der["max_num_batched_tokens"] = int(tokens)


def check_pair(p: RoleChoice, d: RoleChoice, rp: RoleResult, rd: RoleResult) -> List[str]:
    """P/D pair rules. Roles may differ in hardware, TP and KV capacity: the planner writes
    per-role `[engine.prefill]` / `[engine.decode]` tables. KV layouts are compatible when the
    model, KV precision and block size are shared (always true here)."""
    reasons = []
    # PP package 4 (pp.md §6.7): a PP prefill hands off to a PP1 decoder over NIXL, one leg per
    # prefill stage into the decoder's NIC; a PP decode role (PP→PP hand-off) is not supported.
    if d.is_pp:
        reasons.append("pp_pd_unsupported:pp_decode")
    if rp.derived.get("block_size") != rd.derived.get("block_size"):
        reasons.append("pd_block_size_mismatch")
    return reasons


def check_pp_shape(rc: RoleChoice, ctx: Context) -> RoleResult:
    """Shape rules of a configured PP role at width P > 1 (pp.md §4, §7), separate from the
    legacy PP1 checks: full-node TP (one stage per instance, TP = its GPUs; the pre-declared
    static reduction rule), P ≤ layers, stage-local EP (EP = TP when MoE EP is enabled, else 1),
    per-rank KV-head layout, tightest stage/rank HBM fit including one maximum full sequence, a
    NIC, and the AISim PP1 compute tuple at the stage-local TP/EP (its whole-model memory figures
    are not used). The engine/connector combination (vllm_restart, no DP-attention or
    speculation) is checked here per role and per candidate in plan.candidates."""
    reasons: List[str] = []
    der: dict = {}
    t = ctx.types.get(rc.instance_type)
    if t is None:
        return RoleResult(False, [f"type_not_in_catalog:{rc.instance_type}"], {"type_missing": True})
    try:
        var = ctx.variant_of(rc.variant)
    except KeyError:
        return RoleResult(False, [f"unknown_variant:{rc.variant}"], {"type_missing": True})
    model = var.model
    layout = RoleLayout.pp_group(rc.tp, rc.ep, rc.pp)
    der["gpu"] = t.gpu
    der["gpus_per_instance"] = t.gpus
    der["replicas_per_instance"] = 1
    der["instances_per_replica"] = rc.pp
    der["multi_instance"] = "pp"
    if t.on_demand_per_hour is None:
        reasons.append("type_has_no_price")
    if rc.tp != t.gpus:
        reasons.append(f"pp_tp_not_full_node:{rc.tp}!={t.gpus}")
    if rc.dp_attention:
        reasons.append("pp_dp_attention")
    if S.coverage_key(rc.spec)[0] is not None:
        reasons.append(f"pp_speculation:{rc.spec}")
    if not t.nic_total_gbps:
        reasons.append("pp_no_nic")
    dense = ctx.model_entry.get("family", "dense") == "dense" or not model.routed_experts
    if dense:
        if rc.ep != 1:
            reasons.append(f"ep_on_dense:{rc.ep}")
    else:
        if rc.ep not in (1, rc.tp):
            reasons.append(f"pp_ep_not_stage_local:{rc.ep}∉{{1,{rc.tp}}}")
        elif model.routed_experts % max(rc.ep, 1) != 0:
            reasons.append(f"experts_not_divide_ep:{model.routed_experts}∤{rc.ep}")
    _il_hardware(t, ctx, der, reasons)
    meta_ctx = (ctx.workload.get("meta") or {}).get("max_context")
    if meta_ctx is not None and int(meta_ctx) != model.max_seq_len:
        reasons.append(f"workload_max_context:{meta_ctx}!={model.max_seq_len}")
    max_unit = int(ctx.workload.get("max_unit_tokens") or model.max_seq_len)
    der["max_unit_tokens"] = max_unit
    tm = ctx.timing
    b_kv = max(int(tm.get("kv_block_size", 16)), 16)
    der["block_size"] = b_kv
    # The capacity rule uses the engine's max_model_len (= model.max_seq_len, as the Rust
    # scheduler and vLLM's startup check), not the workload's longest request.
    max_len = int(model.max_seq_len)
    # --- AISim PP1 compute tuple at the stage-local TP/EP (pp.md §3.2): its whole-model memory
    # check (fits / kv_tokens_per_replica) does not apply to a stage and is ignored.
    # Legacy coverage first; the PP-stage index (pp_coverage.json) only when legacy has no usable
    # row, e.g. a stage TP at which the whole model does not fit one instance.
    if ctx.coverage is not None or ctx.pp_coverage is not None:
        def find(index):
            if index is None:
                return None
            return index.find(var.coverage_label, t.gpu, tm.get("backend", "vllm"), var.coverage_precision,
                              rc.tp, rc.ep, tm.get("backend_version"), tm.get("kv_block_size"), pp=1,
                              worker_type=rc.role)
        cov = find(ctx.coverage)
        if cov is None or not cov.usable:
            alt = find(ctx.pp_coverage)
            if alt is not None and (cov is None or alt.usable):
                cov = alt
        if cov is None:
            reasons.append(f"no_coverage_tuple:{var.coverage_label}/{t.gpu}/tp{rc.tp}/ep{rc.ep}/"
                           f"{var.coverage_precision}/pp1")
        else:
            der["coverage_source"] = cov.source
            der["spec_sha"] = cov.spec_sha
            if not cov.usable:
                reasons.append("coverage_not_usable")
            smin = float(tm.get("silicon_frac_min", 0.0))
            worst, _ = cov.silicon_over(max_unit)
            der["silicon_min"] = worst
            phases = {"prefill": ("prefill",), "decode": ("decode",)}.get(rc.role, ("prefill", "decode"))
            der["measured_frac"] = cov.measured_frac(ctx.workload.get("work") or {}, phases)
            if smin > 0 and not (worst >= smin):
                reasons.append(f"silicon_coverage:{worst:.3f}<{smin}")
            if bool(tm.get("mixed_prefill", True)) and cov.mixed_supported is False:
                reasons.append("mixed_ops_unsupported")
    # --- stage layout and rank-local memory (pp.md §4)
    try:
        inputs = PPL.PPInputs.from_entry(ctx.model_entry)
    except ValueError as e:
        raise ValueError(f"model {ctx.model_entry.get('coverage_label')}: {e}") from e
    pp_layout = None
    if inputs is None:
        reasons.append("pp_layout_inputs_missing")
    else:
        pl, why = PPL.resolve_layout(
            model, inputs, tp=rc.tp, ep=rc.ep, pp=rc.pp, hbm_bytes=int(round(t.hbm_gib_per_gpu * GIB)),
            gpu_memory_utilization=1.0 - ctx.workspace_frac,
            workspace_bytes=PPL.workspace_bytes_of(tm.get("pp_workspace_gb", PPL.DEFAULT_WORKSPACE_GB)),
            block_size=b_kv, stage_timing=PPL.stage_timing_of(tm), runner=PPL.runner_of(tm),
            async_stop=PPL.async_stop_of(tm))
        reasons += why
        pp_layout = pl
        if pl is not None:
            der["fit_source"] = "pp_stage_layout"
            if kv_sizing_name(tm) != "aisim":
                der["kv_sizing_fallback"] = "pp_stage_layout"
            der["pp_stage_layers"] = ",".join(str(e - s) for s, e in (st.layers for st in pl.stages))
            der["pp_kv_heads_per_rank"] = pl.kv_heads_per_rank
            der["pp_kv_head_copies"] = pl.kv_head_copies
            der["pp_max_weight_gb_per_rank"] = round(pl.max_weight_bytes_per_rank / 1e9, 4)
            kv_tokens = max(pl.kv_blocks, 0) * b_kv
            der["kv_tokens_per_replica"] = kv_tokens
            if not why and kv_tokens < max_len:
                reasons.append(f"pp_hbm_fit:kv_max_model_len:{kv_tokens}<{max_len}")
            if not why and kv_tokens >= max_len:
                pl.shrinks = PPL.shrink_layouts(model, pl, max_len)
                der["pp_shrink_widths"] = ",".join(str(s.pp) for s in pl.shrinks)
    # The logical capacity is always the layout's tightest-stage block count.
    if int(tm.get("kv_blocks", 0) or 0) > 0:
        reasons.append("pp_kv_blocks_override")
    der["kv_blocks"] = pp_layout.kv_blocks if pp_layout is not None else 0
    if ctx.v3:
        _scheduler_limits(rc, ctx, t.gpu, model, der, reasons)
        # [engine.scheduler.pipeline] budget: 1 <= max_num_scheduled_tokens <= max_num_batched_tokens.
        sched = tm.get("max_num_scheduled_tokens")
        if sched is not None and "max_num_batched_tokens" in der and int(sched) > der["max_num_batched_tokens"]:
            reasons.append(f"pp_max_num_scheduled_tokens:{int(sched)}>{der['max_num_batched_tokens']}")
    return RoleResult(not reasons, reasons, der, layout, pp_layout)
