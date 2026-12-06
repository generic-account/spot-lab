"""Pipeline-parallel stage layout and rank-local memory (docs/design/pp.md §2.4, §4, §7).

Separate from the legacy PP1 checks: only configured PP roles at width P > 1 use this module.

* **Layer split** mirrors vLLM 0.32 ``get_pp_indices``: ⌊L/P⌋ layers per stage, the remainder going
  to stages −2, −3, … (never the last). The embedding is on stage 0; ``lm_head`` (and the final
  norm, ignored here) on the last stage; a tied embedding is resident on both.
* **Stage-local ranks**: TP = the member's GPUs. MoE uses EP = TP (pinned vLLM with DP/CP off and
  expert parallelism enabled) or EP = 1 (EP disabled); dense models EP = 1.
* **Plain attention KV heads per rank**: H/TP when H ≥ TP and H % TP = 0; one head per rank with
  TP/H copies of each head when H < TP and TP % H = 0; other layouts are rejected. K/V projection
  weights are replicated on each owning rank too.
* **Capacity**: per stage and rank, HBM × gpu_memory_utilization − resident weights − workspace,
  divided by that rank's bytes per KV block over its layers, floored. The logical KV block count
  is the minimum over stages (ranks within a stage are identical under these rules).

* **Stage timing** (pp.md §3.2): ``[timing].stage_timing`` = ``per_stage`` (default: τ_s =
  (n_s/L)·(T − E) + e_s with AISim's embedding / lm_head extras, which spotlab-run reads from the
  role's own AISim engine) or ``equal`` (τ_s = T/P). The layout records it, so it reaches
  ``[roles.<role>.pp].stage_timing``, the candidate id and the identity / dominance signatures.
* **Runner** (pp.md §3.3 A0, A8): ``[timing].pp_runner`` = ``sync_v1`` (default: V1 model runner,
  sync scheduling, Q = P) or ``async_v2`` (stock vLLM 0.32: Model Runner V2 with async scheduling,
  Q = P + 1); ``[timing].pp_async_stop`` = ``eos`` (default) or ``max_tokens`` for async. The
  layout records a non-default runner (and, for async, the stop rule) in ``[roles.<role>.pp]``,
  so sync tables, candidate ids and signatures are unchanged.

Inputs outside the IL model TOML (vocabulary size, tied embeddings, embedding precision) come
from the planner registry ``[models.<id>.pp]`` table. APPROXIMATIONS (labeled): decoder layers
are uniform (equal resident bytes per layer, the remainder after embedding/lm_head); every
non-KV-projection weight shards evenly over TP (MoE experts over EP = TP or TP-sharded at
EP = 1); norms and per-rank activation workspace beyond ``workspace_bytes`` are ignored.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .catalog import BYTES_PER, ILModel

DEFAULT_WORKSPACE_GB = 2.0  # pp.md §4 worked numbers [U, swept]: [timing].pp_workspace_gb
# Embedding / lm_head storage precisions a PP layout accepts (whole-byte, unscaled formats).
EMBEDDING_PRECISIONS = ("bf16", "fp16", "fp8")
STAGE_TIMINGS = ("per_stage", "equal")  # [engine.scheduler.pipeline] stage_timing (pp.md §3.2)
RUNNERS = ("sync_v1", "async_v2")  # [engine.scheduler.pipeline] runner (pp.md §3.3 A8)
ASYNC_STOPS = ("eos", "max_tokens")  # [engine.scheduler.pipeline] async_stop (async_v2 only)


def runner_of(tm: dict) -> str:
    """The PP runner of a spec's [timing] (``pp_runner``, default ``sync_v1``)."""
    mode = tm.get("pp_runner", "sync_v1")
    if mode not in RUNNERS:
        raise ValueError(f"[timing].pp_runner {mode!r}: one of {list(RUNNERS)}")
    return str(mode)


def async_stop_of(tm: dict) -> Optional[str]:
    """The async stop rule (``pp_async_stop``, default ``eos``) for ``async_v2``; None for sync."""
    if runner_of(tm) != "async_v2":
        if "pp_async_stop" in tm:
            raise ValueError('[timing].pp_async_stop needs pp_runner = "async_v2"')
        return None
    stop = tm.get("pp_async_stop", "eos")
    if stop not in ASYNC_STOPS:
        raise ValueError(f"[timing].pp_async_stop {stop!r}: one of {list(ASYNC_STOPS)}")
    return str(stop)


def stage_timing_of(tm: dict) -> str:
    """The PP stage-timing mode of a spec's [timing] (default ``per_stage``)."""
    mode = tm.get("stage_timing", "per_stage")
    if mode not in STAGE_TIMINGS:
        raise ValueError(f"[timing].stage_timing {mode!r}: one of {list(STAGE_TIMINGS)}")
    return str(mode)


def workspace_bytes_of(gb: float) -> int:
    """The integer per-rank workspace written to ``[roles.<role>.pp].workspace_bytes``; the
    planner sizes from this same integer so Rust recomputes identical block counts."""
    return int(round(float(gb) * 1e9))


def stage_layers(n_layers: int, pp: int) -> List[int]:
    """Layers per stage, stage order (vLLM 0.32 ``get_pp_indices`` without an override)."""
    if pp < 1 or n_layers < pp:
        raise ValueError(f"pp {pp} must lie in [1, {n_layers}]")
    parts = [n_layers // pp] * pp
    for i in range(2, n_layers % pp + 2):
        parts[-i] += 1
    return parts


def layer_ranges(parts: List[int]) -> List[Tuple[int, int]]:
    """Contiguous [start, end) layer ranges of ``stage_layers``."""
    out, start = [], 0
    for n in parts:
        out.append((start, start + n))
        start += n
    return out


def rank_kv_heads(kv_heads: int, tp: int) -> Optional[Tuple[int, int]]:
    """(KV heads per rank, copies of each head) for plain attention, or None (rejected layout)."""
    if kv_heads >= tp and kv_heads % tp == 0:
        return kv_heads // tp, 1
    if kv_heads < tp and tp % kv_heads == 0:
        return 1, tp // kv_heads
    return None


@dataclass(frozen=True)
class PPInputs:
    """Registry ``[models.<id>.pp]``: layout inputs the IL model TOML does not carry."""
    vocab_size: int
    tie_word_embeddings: bool = False
    embedding_precision: str = "bf16"

    @classmethod
    def from_entry(cls, entry: dict) -> Optional["PPInputs"]:
        t = entry.get("pp")
        if not isinstance(t, dict) or "vocab_size" not in t:
            return None
        prec = str(t.get("embedding_precision", "bf16"))
        if prec not in EMBEDDING_PRECISIONS:
            raise ValueError(f"registry pp.embedding_precision {prec!r}: one of {list(EMBEDDING_PRECISIONS)}")
        return cls(int(t["vocab_size"]), bool(t.get("tie_word_embeddings", False)), prec)


@dataclass
class StageLayout:
    layers: Tuple[int, int]  # [start, end)
    weight_bytes_per_rank: float
    kv_bytes_per_block_per_rank: float
    kv_blocks: int


@dataclass
class PPLayout:
    """The resolved layout of one PP shape (pp.md §6.1: planner and Rust use the same rules)."""
    pp: int
    tp: int
    ep: int
    block_size: int
    kv_heads_per_rank: int
    kv_head_copies: int
    gpu_memory_utilization: float
    workspace_bytes: int
    inputs: PPInputs
    hbm_bytes: int = 0  # per GPU, the integer spotlab-run sizes from
    stages: List[StageLayout] = field(default_factory=list)
    stage_timing: str = "per_stage"  # STAGE_TIMINGS
    runner: str = "sync_v1"  # RUNNERS
    async_stop: Optional[str] = None  # ASYNC_STOPS, async_v2 only
    # Prevalidated narrower restart layouts P' < P (pp.md §6.5 "Restart smaller on survivors"),
    # decreasing width; filled by feasibility, written to the run config only for a shrink policy.
    shrinks: List["PPLayout"] = field(default_factory=list, compare=False, repr=False)

    @property
    def kv_blocks(self) -> int:
        """Tightest-stage block count: the logical KV capacity of the replica (in blocks)."""
        return min(s.kv_blocks for s in self.stages)

    @property
    def max_weight_bytes_per_rank(self) -> float:
        return max(s.weight_bytes_per_rank for s in self.stages)

    def member_weight_bytes(self) -> List[float]:
        """Resident bytes each member instance loads (all TP ranks of its stage)."""
        return [s.weight_bytes_per_rank * self.tp for s in self.stages]

    def table(self) -> dict:
        """run config ``[roles.<role>.pp]`` (docs/schemas.md §5 "PP roles"): the layout inputs
        and the planner's resolved values, which spotlab-run recomputes and must match."""
        return {
            "stage_layers": [e - s for s, e in (st.layers for st in self.stages)],
            "vocab_size": int(self.inputs.vocab_size),
            "tie_word_embeddings": bool(self.inputs.tie_word_embeddings),
            "embedding_precision": self.inputs.embedding_precision,
            "gpu_memory_utilization": float(self.gpu_memory_utilization),
            "hbm_bytes": int(self.hbm_bytes),
            "workspace_bytes": int(self.workspace_bytes),
            "stage_timing": self.stage_timing,
            # pp.md §3.3 A8: only a non-default runner is recorded (sync tables unchanged)
            **({"runner": self.runner, "async_stop": self.async_stop} if self.runner != "sync_v1" else {}),
            "expect": {
                "kv_heads_per_rank": int(self.kv_heads_per_rank),
                "kv_head_copies": int(self.kv_head_copies),
                "weight_bytes_per_rank": [int(round(s.weight_bytes_per_rank)) for s in self.stages],
                "kv_bytes_per_block_per_rank": [int(round(s.kv_bytes_per_block_per_rank)) for s in self.stages],
                "kv_blocks": int(self.kv_blocks),
            },
        }

    def run_table(self, shrink: bool) -> dict:
        """The ``[roles.<role>.pp]`` table as written to the run config and hashed into the
        candidate id: `table()`, plus ``shrink`` (`shrink_tables`) when the candidate's policy
        reads narrower layouts and any fit (pp.md §6.5). Without shrink entries it is exactly
        `table()`, so non-shrink ids are unchanged."""
        t = self.table()
        if shrink and self.shrinks:
            t["shrink"] = self.shrink_tables()
        return t

    def shrink_tables(self) -> List[dict]:
        """run config ``[[roles.<role>.pp.shrink]]``: each narrower layout's split and the
        planner's resolved values (layout inputs are the parent table's)."""
        return [{"stage_layers": t["stage_layers"], "expect": t["expect"]}
                for t in (s.table() for s in self.shrinks)]

    def signature(self) -> dict:
        """Identity / dominance form of the layout (ordered layer, weight and KV layout)."""
        t = self.table()
        return dict(t, expect=dict(t["expect"], stage_kv_blocks=[int(s.kv_blocks) for s in self.stages]))


def shrink_layouts(model: ILModel, layout: "PPLayout", max_len: int) -> List["PPLayout"]:
    """Narrower layouts P' < P a replica may restart on after losing members (pp.md §6.5, §7
    "Resolve and validate restart and re-shard layouts up front"): the same model, TP/EP,
    HBM, workspace, block size and stage timing, each holding one ``max_len`` sequence on its
    tightest stage (the max-context rule). Decreasing width; a width that does not fit is
    omitted (and every narrower one then fails too: fewer stages only add weight per stage)."""
    out = []
    for q in range(layout.pp - 1, 0, -1):
        pl, why = resolve_layout(
            model, layout.inputs, tp=layout.tp, ep=layout.ep, pp=q, hbm_bytes=layout.hbm_bytes,
            gpu_memory_utilization=layout.gpu_memory_utilization, workspace_bytes=layout.workspace_bytes,
            block_size=layout.block_size, stage_timing=layout.stage_timing)
        if pl is None or why or pl.kv_blocks * layout.block_size < max_len:
            break
        out.append(pl)
    return out


def pp_format_reason(model: ILModel) -> Optional[str]:
    """None when the model's KV format has validated PP sizing (one plain, unwindowed attention
    layer group, no MLA / state / hybrid layers); else a rejection reason (pp.md §4)."""
    if model.has_non_attention_kv or len(model.kv_layers) != 1 or model.kv_layers[0][4]:
        return "pp_kv_format_unvalidated"
    if model.n_layers != model.kv_layers[0][0]:
        return "pp_kv_format_unvalidated"
    return None


def resolve_layout(model: ILModel, inputs: PPInputs, *, tp: int, ep: int, pp: int, hbm_bytes: int,
                   gpu_memory_utilization: float, workspace_bytes: int, block_size: int,
                   stage_timing: str = "per_stage", runner: str = "sync_v1",
                   async_stop: Optional[str] = None) -> Tuple[Optional[PPLayout], List[str]]:
    """Resolve one PP shape's layout; returns (layout or None, rejection reasons). ``hbm_bytes``
    (per GPU) and ``workspace_bytes`` are integers: the exact values the run config carries."""
    if int(hbm_bytes) != hbm_bytes or int(workspace_bytes) != workspace_bytes:
        raise ValueError("resolve_layout: hbm_bytes and workspace_bytes must be integers")
    hbm_bytes, workspace_bytes = int(hbm_bytes), int(workspace_bytes)
    if stage_timing not in STAGE_TIMINGS:
        raise ValueError(f"stage_timing {stage_timing!r}: one of {list(STAGE_TIMINGS)}")
    if runner not in RUNNERS:
        raise ValueError(f"runner {runner!r}: one of {list(RUNNERS)}")
    if runner == "async_v2":
        async_stop = async_stop or "eos"
        if async_stop not in ASYNC_STOPS:
            raise ValueError(f"async_stop {async_stop!r}: one of {list(ASYNC_STOPS)}")
    elif async_stop is not None:
        raise ValueError("async_stop needs runner = async_v2")
    reasons: List[str] = []
    why = pp_format_reason(model)
    if why:
        return None, [why]
    count, kvh, head_dim, kv_by, _ = model.kv_layers[0]
    n_layers = model.n_layers
    if pp > n_layers:
        return None, [f"pp_exceeds_layers:{pp}>{n_layers}"]
    heads = set(model.attn_heads)
    for h in sorted(heads):
        if h % tp != 0:
            reasons.append(f"tp_not_divide_heads:{tp}∤{h}")
    rk = rank_kv_heads(kvh, tp)
    if rk is None:
        reasons.append(f"pp_kv_heads_layout:{kvh}_heads_tp{tp}")
    if reasons:
        return None, reasons
    per_rank_heads, copies = rk
    embed = float(inputs.vocab_size) * model.hidden_dim * BYTES_PER[inputs.embedding_precision]
    lm_head = embed
    # A tied embedding is stored once in the checkpoint (resident bytes count it once).
    body = model.weight_bytes - embed - (0.0 if inputs.tie_word_embeddings else lm_head)
    if model.hidden_dim <= 0 or body <= 0:
        return None, ["pp_layout_inputs_inconsistent"]
    per_layer = body / n_layers
    # K/V projections of one layer (whole model): the share 2H / (2Hq + 2H) of its attention
    # projections (catalog.ILModel.attn_weight_bytes, Q, K, V, O at the first stream precision).
    hq = model.attn_heads[0]
    kv_proj = model.attn_weight_bytes / count * kvh / (hq + kvh)
    layer_rank = (per_layer - kv_proj) / tp + kv_proj * per_rank_heads / kvh
    kv_tok_layer_rank = 2.0 * per_rank_heads * head_dim * kv_by
    budget = hbm_bytes * gpu_memory_utilization - workspace_bytes
    parts = stage_layers(n_layers, pp)
    stages = []
    for i, (lo, hi) in enumerate(layer_ranges(parts)):
        w = (hi - lo) * layer_rank
        if i == 0:
            w += embed / tp
        if i == pp - 1:
            w += lm_head / tp
        per_block = block_size * (hi - lo) * kv_tok_layer_rank
        free = budget - w
        blocks = int(math.floor(free / per_block)) if free > 0 else 0
        stages.append(StageLayout((lo, hi), w, per_block, blocks))
        if free <= 0:
            reasons.append(f"pp_hbm_fit:weights:stage{i}")
    layout = PPLayout(pp, tp, ep, block_size, per_rank_heads, copies, gpu_memory_utilization, workspace_bytes,
                      inputs, stages=stages, hbm_bytes=hbm_bytes, stage_timing=stage_timing,
                      runner=runner, async_stop=async_stop)
    return layout, reasons
