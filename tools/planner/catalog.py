"""Planner inputs: provider catalog, model registry, IL model math, timing coverage, workload stats."""
from __future__ import annotations

import json
import math
import tomllib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tools.common.files import trace_sidecar_path
from tools.coverage.records import SCHEMA, coverage_entry

from .ids import input_path

REGISTRY = Path(__file__).with_name("registry.toml")
GIB = float(1 << 30)

BYTES_PER = {
    "fp32": 4.0, "bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "int8": 1.0,
    "fp4": 0.5, "mxfp4": 0.5, "nvfp4": 0.5, "int4": 0.5,
}


# ------------------------------------------------------------------------------ provider
@dataclass(frozen=True)
class InstanceType:
    name: str
    gpu: str
    gpus: int
    hbm_gib_per_gpu: float
    intra_node: str
    on_demand_per_hour: Optional[float]
    simulation_key: tuple
    # None = not in the catalog.
    nic_total_gbps: Optional[float] = None
    nic_protocol_caps: Tuple[Tuple[str, float], ...] = ()
    weight_source_gbps: Optional[float] = None  # catalog per-client weight-source rate


def _freeze_catalog_value(value):
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze_catalog_value(v)) for k, v in value.items()))
    if isinstance(value, list):
        return tuple(_freeze_catalog_value(v) for v in value)
    return value


def read_provider(ref):
    return tomllib.loads(Path(input_path(ref)).read_text())


def load_provider(path: Path) -> Dict[str, InstanceType]:
    d = read_provider(path)
    accelerators = load_registry().get("accelerators", {})
    out = {}
    for t in d.get("instance_type", []):
        caps = tuple(sorted((str(k), float(v)) for k, v in (t.get("nic_protocol_cap_gbps") or {}).items()))
        # Compare the same catalog entry Rust reads so new simulator fields participate automatically.
        # Price is the objective; the spec resolves weight-source rates separately for each network cell.
        simulation_key = _freeze_catalog_value({
            k: v for k, v in t.items() if k not in {"name", "on_demand_per_hour", "weight_source_gbps"}
        })
        gpu = accelerators.get(t["gpu"], {}).get("aisim_system", t["gpu"])
        out[t["name"]] = InstanceType(
            t["name"], gpu, int(t["gpus"]), float(t["hbm_gib_per_gpu"]), t.get("intra_node", ""),
            t.get("on_demand_per_hour"), simulation_key,
            float(t["nic_total_gbps"]) if t.get("nic_total_gbps") is not None else None, caps,
            float(t["weight_source_gbps"]) if t.get("weight_source_gbps") is not None else None,
        )
    return out


# ------------------------------------------------------------------------------ registry
def load_registry(path: Path = REGISTRY) -> dict:
    registry = tomllib.loads(Path(path).read_text())
    # Project the shared bindings onto the planner's existing scheduler and hardware lookups.
    if "accelerators" in registry:
        bindings = registry["accelerators"].values()
        registry["il_hardware"] = {b["aisim_system"]: b["il_hardware"] for b in bindings}
        for version, table in registry["vllm_batch_tier"].items():
            table["gpu"] = {b["aisim_system"]: b["batch_tier"][version]
                            for b in bindings if version in b["batch_tier"]}
    return registry


# ------------------------------------------------------------------------------ IL model
@dataclass
class ILModel:
    name: str
    max_seq_len: int
    weight_bytes: float
    attn_heads: List[int]
    kv_heads: List[int]
    routed_experts: Optional[int]
    # (count, kv_heads, head_dim, bytes, window or None) per attention layer group
    kv_layers: List[Tuple[int, int, int, float, Optional[int]]]
    has_non_attention_kv: bool = False
    # Attention projection bytes (Q, K, V, O of the GQA layers), replicated per rank under
    # DP-attention; at the first weight stream's precision.
    attn_weight_bytes: float = 0.0
    # All-layer bytes for one token stored on one rank, for full-context MLA models.
    mla_kv_bytes_per_stored_token: Optional[float] = None
    # Decoder layers (sum of the IL TOML's [[layers]] counts) and hidden width; PP stage layout.
    n_layers: int = 0
    hidden_dim: int = 0
    # Bytes per attention-projection weight (the first weight stream's precision).
    attn_weight_precision: float = 2.0
    # Block-scale bytes of block-quantized weight streams (`scale = { group = g, bytes = b }`: one
    # b-byte scale per g parameters, b = 1 by default as in the Rust BlockScale), not in
    # `weight_bytes`; vLLM loads them (`load_bytes_per_rank`).
    scale_bytes: float = 0.0

    def mla_kv_bytes_per_token_per_rank(self, dcp: int = 1) -> float:
        """Average rank-local bytes per logical token across a complete DCP stripe.

        A physical block costs B_phys times mla_kv_bytes_per_stored_token.
        """
        if self.mla_kv_bytes_per_stored_token is None:
            raise ValueError(f"{self.name}: expected a full-context MLA model")
        if type(dcp) is not int or dcp < 1:
            raise ValueError("dcp must be a positive integer")
        return self.mla_kv_bytes_per_stored_token / dcp

    def kv_bytes(self, tokens: int) -> float:
        """KV bytes of one sequence of ``tokens`` tokens (all ranks)."""
        b = 0.0
        for count, kvh, hd, by, win in self.kv_layers:
            t = min(tokens, win) if win else tokens
            b += count * 2 * kvh * hd * by * t
        return b

    def kv_replicated(self, tp: int) -> bool:
        """Whether some attention layer has fewer KV heads than ``tp`` ranks (vLLM then
        replicates each KV head on tp / kv_heads ranks)."""
        return any(kvh < tp for _, kvh, _, _, _ in self.kv_layers)

    def kv_bytes_per_rank(self, tokens: int, tp: int) -> float:
        """KV bytes of one sequence on one of ``tp`` ranks: max(kv_heads / tp, 1) heads per
        layer (sharded when TP divides the heads, one replicated head when the heads divide TP)."""
        b = 0.0
        for count, kvh, hd, by, win in self.kv_layers:
            t = min(tokens, win) if win else tokens
            b += count * 2 * max(kvh / tp, 1.0) * hd * by * t
        return b

    def kv_proj_replicated_bytes(self, tp: int) -> float:
        """Extra weight bytes per rank when vLLM replicates KV heads (a layer with fewer KV heads
        than ``tp`` ranks): each rank holds one head's K and V projections (hidden × head_dim
        each) instead of a kv_heads / tp share. Qwen3-235B at TP8 (4 heads): +94 MiB per rank."""
        b = 0.0
        for count, kvh, hd, _by, _win in self.kv_layers:
            if kvh < tp:
                b += count * 2 * self.hidden_dim * hd * self.attn_weight_precision * (1.0 - kvh / tp)
        return b

    def load_bytes_per_rank(self, tp: int) -> float:
        """Weight bytes vLLM loads on one of ``tp`` ranks: `weight_bytes_per_rank` plus the
        block scales."""
        return self.weight_bytes_per_rank(tp) + self.scale_bytes / tp

    def weight_bytes_per_rank(self, tp: int) -> float:
        """Resident weight bytes on one of ``tp`` ranks: an even share plus the replicated K/V
        projections (`kv_proj_replicated_bytes`)."""
        return self.weight_bytes / tp + self.kv_proj_replicated_bytes(tp)


def load_il_model(path: Path) -> ILModel:
    d = tomllib.loads(Path(path).read_text())
    wb = 0.0
    scales = 0.0
    experts = None
    for w in d.get("weights", []):
        wb += float(w.get("resident_params", 0)) * BYTES_PER.get(w.get("precision", "bf16"), 2.0)
        sc = w.get("scale") or {}
        if sc.get("group"):  # Rust BlockScale { group, bytes = 1.0 }
            scales += float(w.get("resident_params", 0)) * float(sc.get("bytes", 1.0)) / int(sc["group"])
        r = w.get("routing")
        if r and r.get("routed_experts"):
            experts = int(r["routed_experts"])
    heads, kvh, kvl = [], [], []
    other = False
    hidden = int(d.get("hidden_dim", 0))
    wprec = BYTES_PER.get((d.get("weights") or [{}])[0].get("precision", "bf16"), 2.0)
    attn_wb = 0.0
    layers = d.get("layers", [])
    mla_kv = None
    if layers and all(layer.get("kind") == "mla" and not layer.get("window")
                      and "history" not in layer for layer in layers):
        mla_kv = sum(
            int(layer.get("count", 1)) * (int(layer["latent_dim"]) + int(layer["rope_dim"]))
            * BYTES_PER[layer["kv_precision"]]
            for layer in layers
        )
    for layer in layers:
        if layer.get("kind") == "attention" and "kv_heads" in layer:
            heads.append(int(layer["heads"]))
            kvh.append(int(layer["kv_heads"]))
            kvl.append((int(layer.get("count", 1)), int(layer["kv_heads"]), int(layer["head_dim"]),
                        BYTES_PER.get(layer.get("kv_precision", "bf16"), 2.0), layer.get("window")))
            attn_wb += (int(layer.get("count", 1)) * hidden * int(layer["head_dim"])
                        * (2 * int(layer["heads"]) + 2 * int(layer["kv_heads"])) * wprec)
        else:
            other = True
            if "heads" in layer:
                heads.append(int(layer["heads"]))
    return ILModel(d.get("name", Path(path).stem), int(d["max_seq_len"]), wb, heads, kvh, experts, kvl, other,
                   attn_wb, mla_kv, sum(int(layer.get("count", 1)) for layer in layers), hidden, wprec, scales)


def il_gpus_per_node(root: Path, il_hw: str) -> Optional[int]:
    p = Path(root) / "catalog" / "hardware" / f"{il_hw}.toml"
    if not p.exists():
        return None
    d = tomllib.loads(p.read_text())
    return (d.get("fabric") or {}).get("gpus_per_node")


# ------------------------------------------------------------------------------ coverage
@dataclass
class CovTuple:
    label: str
    gpu: str
    backend: str
    backend_version: str
    precision: str
    tp: int
    ep: int
    kv_block_size: int
    usable: bool
    worker_types: Optional[List[str]]
    mixed_supported: Optional[bool]
    fits: Optional[bool]
    gpu_capacity_gib: Optional[float]
    weights_gib_per_rank: Optional[float]
    kv_tokens_per_replica: Optional[int]
    model_max_context: Optional[int]
    # (phase, ctx_lo, ctx_hi, silicon_frac); phase "prefill" | "decode"
    buckets: List[Tuple[str, int, int, float]] = field(default_factory=list)
    source: str = ""
    spec_sha: Optional[str] = None
    # Speculative decoding of the compiled spec (specdec §3.3: the timing key gains spec_method and
    # the draft checkpoint id next to nextn). nextn 0 = none.
    nextn: int = 0
    spec_method: Optional[str] = None
    draft_checkpoint: Optional[str] = None
    pp: int = 1

    def silicon_over(self, max_ctx: int) -> Tuple[float, List[str]]:
        """Min silicon fraction over the buckets the context range [1, max_ctx] reaches."""
        worst, which = math.inf, []
        for ph, lo, hi, s in self.buckets:
            if lo <= max_ctx:
                if s < worst:
                    worst = s
                which.append(f"{ph}[{lo},{hi}]={s:.3f}")
        return (worst if math.isfinite(worst) else math.nan), which

    def measured_at(self, phase: str, ctx: int) -> float:
        """Silicon (measured) fraction of the coverage bucket containing context ``ctx`` for ``phase``.

        Several buckets may overlap (long_context.json lists one per batch range): take the
        minimum. A context beyond every bucket of the phase is pure extrapolation: 0.0."""
        vals = [s for ph, lo, hi, s in self.buckets if ph == phase and lo <= ctx <= hi]
        return min(vals) if vals else 0.0

    def measured_frac(self, work: Dict[Tuple[str, int], float], phases=("prefill", "decode")) -> Optional[float]:
        """Workload-weighted share of priced work inside AISim's measured ranges (APPROXIMATION).

        ``work`` maps (phase, context-bin centre) -> token weight (``workload_stats()["work"]``).
        Each bin is scored with the silicon fraction of the coverage bucket that contains it, so
        the result is only as fine as the coverage context buckets (and the 1024-token work bins);
        it ignores batch composition, the interp/analytical split inside a bucket, and per-step
        time (work is weighted by tokens, not seconds). ``phases`` restricts the roles served."""
        num = den = 0.0
        for (ph, c), w in work.items():
            if ph in phases:
                num += w * self.measured_at(ph, c)
                den += w
        return num / den if den > 0 else None


def _coverage_entries(doc):
    if doc.get("schema") == SCHEMA:
        yield from doc.get("entries", [])
        return
    for row in doc.get("tuples", []):  # spotlab.coverage/1
        yield coverage_entry(row)
    for candidate in doc.get("candidates", []):  # spotlab.long_context.v1
        for row in candidate.get("entries", []):
            yield coverage_entry(row, long_context=True)


def load_coverage(paths: List[Path]) -> List[CovTuple]:
    out: List[CovTuple] = []
    for path in paths:
        path = Path(path)
        if not path.exists():
            continue
        for entry in _coverage_entries(json.loads(path.read_text())):
            key = entry["key"]
            mem = entry.get("memory") or {}
            buckets = [
                ("prefill" if b["phase"].startswith("prefill") else "decode",
                 int(b["context"][0]), int(b["context"][1]), b["silicon_frac"])
                for b in entry.get("provenance_by_context", [])
            ]
            spec_path = entry.get("spec_path")
            if spec_path is not None and not spec_path.endswith(".bin"):
                raise ValueError(f"{path}: timing spec_path must end in .bin: {spec_path!r}")
            nextn = int(key.get("nextn") or 0)
            out.append(CovTuple(
                entry["label"], key["gpu"], key["backend"], str(key["backend_version"]),
                key["precision"], int(key["tp"]), int(key.get("ep") or 1), int(key["kv_block_size"]),
                bool(entry.get("usable")), entry.get("worker_types"), entry.get("mixed_ops_supported"),
                mem.get("fits"), mem.get("gpu_capacity_gib"), mem.get("weights_gib_per_rank"),
                mem.get("kv_tokens_per_replica"), entry.get("model_max_context"), buckets, path.name,
                # Existing plan metadata and attention-DP naming use the bin stem.
                spec_path.removesuffix(".bin") if spec_path is not None else None, nextn,
                (key.get("spec_method") or "mtp") if nextn else None, key.get("draft_checkpoint"),
                pp=int(key.get("pp") or 1)))
    return out


class CoverageIndex:
    """Index each shape's coverage by backend version, KV block size and worker types."""

    def __init__(self, tuples: List[CovTuple]):
        self._by_shape: Dict[tuple, Dict[tuple, CovTuple]] = {}
        for t in tuples:
            shape = (t.label, t.gpu, t.backend, t.precision, t.tp, t.ep, t.pp, t.spec_method, t.nextn)
            workers = None if t.worker_types is None else frozenset(t.worker_types)
            key = (t.backend_version, t.kv_block_size, workers)
            entries = self._by_shape.setdefault(shape, {})
            if key not in entries:
                entries[key] = t
            elif t.usable and not entries[key].usable:
                # Keep usable records in file order when several keys match one worker.
                del entries[key]
                entries[key] = t

    def find(self, label, gpu, backend, precision, tp, ep, backend_version=None, kv_block_size=None,
             spec=(None, 0), *, pp=1, worker_type="aggregated"):
        """Find the first usable matching row, or the first matching row if none is usable.

        Unspecified version and block size match any value. Legacy rows without worker types
        match any worker at their PP. ``spec`` is (spec_method, nextn).
        """
        shape = (label, gpu, backend, precision, tp, ep, pp, spec[0], int(spec[1]))
        version = str(backend_version) if backend_version and backend_version != "…" else None
        block = int(kv_block_size) if kv_block_size else None
        best = None
        for (v, b, workers), t in self._by_shape.get(shape, {}).items():
            if version is not None and v != version:
                continue
            if block is not None and b != block:
                continue
            if workers is not None and worker_type not in workers:
                continue
            if t.usable:
                return t
            if best is None:
                best = t
        return best

    def __iter__(self):
        for entries in self._by_shape.values():
            yield from entries.values()

    def __len__(self):
        return sum(map(len, self._by_shape.values()))


# ------------------------------------------------------------------------------ workload
WORK_BIN = 1024  # context bin width (tokens) of the work histogram behind measured_frac


@lru_cache(maxsize=32)
def workload_stats(path: str) -> dict:
    """meta + max unit tokens (max input+output over request-form lines; session form: meta
    max_context as an upper bound) + duration."""
    p = Path(path)
    meta_p = _meta_path(p)
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    max_unit = None
    mean_unit = None
    work: Dict[Tuple[str, int], float] = {}
    if meta.get("schema", "").startswith("workload.request") and p.exists():
        opener = _open_text(p)
        mx = 0
        n_req = tok = 0
        with opener as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    i, o = int(r["input_tokens"]), int(r["output_tokens"])
                    mx = max(mx, i + o)
                    n_req += 1
                    tok += i + o
                    # prefill work: input tokens at context ~input; decode work: output tokens at
                    # mean context input + output/2. Binned to WORK_BIN tokens (bin centre).
                    for ph, c, w in (("prefill", i, i), ("decode", i + o // 2, o)):
                        k = (ph, (c // WORK_BIN) * WORK_BIN + WORK_BIN // 2)
                        work[k] = work.get(k, 0.0) + w
        max_unit = mx
        mean_unit = tok / n_req if n_req else None
    if max_unit is None:
        max_unit = int(meta.get("max_context", 0)) or None
    # work is empty for session-form workloads (no per-request lengths): measured_frac is then null.
    # mean_unit_tokens: mean input + output per request = the mean reserved footprint of vLLM
    # full-sequence admission (scheduler_profile kv_derived, search-v3 §3.1).
    return {"meta": meta, "max_unit_tokens": max_unit, "duration_s": meta.get("duration_s"), "work": work,
            "mean_unit_tokens": mean_unit}


def _meta_path(p: Path) -> Path:
    return Path(trace_sidecar_path(str(p), replace_suffix=True))


def _open_text(p: Path):
    if p.name.endswith(".zst"):
        import io

        import zstandard

        return io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(open(p, "rb")), encoding="utf-8")
    return open(p, encoding="utf-8")
