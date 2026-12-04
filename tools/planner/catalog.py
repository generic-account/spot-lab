"""Planner inputs: provider catalog, model registry, IL model math, timing coverage, workload stats."""
from __future__ import annotations

import json
import math
import tomllib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
    # NIC (exact shape dominance compares these; search-v3 §3.4). None = not in the catalog.
    nic_total_gbps: Optional[float] = None
    nic_protocol_caps: Tuple[Tuple[str, float], ...] = ()
    weight_source_gbps: Optional[float] = None  # catalog per-client weight-source rate

    def nic_key(self) -> tuple:
        return (self.nic_total_gbps, self.nic_protocol_caps)


def load_provider(path: Path) -> Dict[str, InstanceType]:
    d = tomllib.loads(Path(path).read_text())
    out = {}
    for t in d.get("instance_type", []):
        caps = tuple(sorted((str(k), float(v)) for k, v in (t.get("nic_protocol_cap_gbps") or {}).items()))
        out[t["name"]] = InstanceType(
            t["name"], t["gpu"], int(t["gpus"]), float(t["hbm_gib_per_gpu"]), t.get("intra_node", ""),
            t.get("on_demand_per_hour"),
            float(t["nic_total_gbps"]) if t.get("nic_total_gbps") is not None else None, caps,
            float(t["weight_source_gbps"]) if t.get("weight_source_gbps") is not None else None,
        )
    return out


# ------------------------------------------------------------------------------ registry
def load_registry(path: Path = REGISTRY) -> dict:
    return tomllib.loads(Path(path).read_text())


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


def load_il_model(path: Path) -> ILModel:
    d = tomllib.loads(Path(path).read_text())
    wb = 0.0
    experts = None
    for w in d.get("weights", []):
        wb += float(w.get("resident_params", 0)) * BYTES_PER.get(w.get("precision", "bf16"), 2.0)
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
                   attn_wb, mla_kv)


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


def _buckets_from_points(points, ctx_key, phase, batch1_only=False):
    by_ctx: Dict[int, float] = {}
    for p in points or []:
        if batch1_only and p.get("batch", 1) != 1:
            continue
        s = (p.get("fractions") or {}).get("silicon", 0.0)
        c = int(p[ctx_key])
        by_ctx[c] = min(by_ctx.get(c, 1.0), s)
    out, prev = [], 0
    for c in sorted(by_ctx):
        out.append((phase, prev + 1, c, by_ctx[c]))
        prev = c
    return out


def _spec_fields(t: dict) -> dict:
    nextn = int(t.get("nextn") or (t.get("key") or {}).get("nextn") or 0)
    method = t.get("spec_method") or (t.get("key") or {}).get("spec_method")
    return {"nextn": nextn, "spec_method": (method or "mtp") if nextn else None,
            "draft_checkpoint": t.get("draft_checkpoint") or (t.get("key") or {}).get("draft_checkpoint")}


def load_coverage(paths: List[Path]) -> List[CovTuple]:
    out: List[CovTuple] = []
    for path in paths:
        path = Path(path)
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        for t in d.get("tuples", []):  # coverage.json (spotlab.coverage/1)
            mem = t.get("memory") or {}
            b = _buckets_from_points(t.get("prefill_points"), "isl", "prefill", batch1_only=True)
            b += _buckets_from_points(t.get("decode_points"), "context", "decode")
            out.append(CovTuple(
                t["label"], t["gpu"], t["backend"], str(t["backend_version"]), t["precision"], int(t["tp"]),
                int(t["ep"] or 1), int(t["kv_block_size"]), bool(t.get("usable")), t.get("worker_types"),
                (t.get("mixed") or {}).get("supported"), mem.get("fits"), mem.get("gpu_capacity_gib"),
                mem.get("weights_gib_per_rank"), mem.get("kv_tokens_per_replica"), t.get("model_max_context"),
                b, f"{path.name}", (t.get("compile") or {}).get("spec_sha256"),
                **_spec_fields(t)))
        for cand in d.get("candidates", []):  # long_context.json
            for e in cand.get("entries", []):
                mem = e.get("memory") or {}
                b = []
                for pb in e.get("provenance_by_context", []):
                    ph = "prefill" if pb["phase"].startswith("prefill") else "decode"
                    b.append((ph, int(pb["context"][0]), int(pb["context"][1]), float(pb["silicon_frac"])))
                out.append(CovTuple(
                    e["label"], e["gpu"], e["backend"], str(e["backend_version"]), "checkpoint", int(e["tp"]),
                    int(e.get("ep") or 1), int(e["kv_block_size"]), bool(e.get("usable")), None,
                    None, mem.get("fits"), mem.get("gpu_capacity_gib"), mem.get("weights_gib_per_rank"),
                    mem.get("kv_tokens_per_replica"), e.get("model_max_context"), b, f"{path.name}"))
    return out


class CoverageIndex:
    """Coverage tuples keyed by (label, gpu, backend, backend_version, precision, tp, ep,
    kv_block_size) (search-v3 §3.8: without version and block size a 32-block or other-version
    entry could shadow the one the experiment runs)."""

    def __init__(self, tuples: List[CovTuple]):
        self.by_key: Dict[tuple, CovTuple] = {}
        for t in tuples:
            k = (t.label, t.gpu, t.backend, t.backend_version, t.precision, t.tp, t.ep, t.kv_block_size,
                 t.spec_method, t.nextn)
            # Prefer the first usable entry per key (coverage.json before long_context.json).
            if k not in self.by_key or (t.usable and not self.by_key[k].usable):
                self.by_key[k] = t

    def find(self, label, gpu, backend, precision, tp, ep, backend_version=None, kv_block_size=None,
             spec=(None, 0)):
        """The tuple for this key. An unspecified ``backend_version`` (None, "", "…") or
        ``kv_block_size`` (None / 0) matches any; among several matches the first usable one in
        file order wins. ``spec`` = (spec_method, nextn); (None, 0) = no speculation."""
        sm, sn = spec[0], int(spec[1])
        anyv = not backend_version or backend_version in ("…", "")
        if not anyv and kv_block_size:
            return self.by_key.get((label, gpu, backend, str(backend_version), precision, tp, ep, int(kv_block_size),
                                    sm, sn))
        best = None
        for k, t in self.by_key.items():
            if k[0] != label or k[1] != gpu or k[2] != backend or k[4] != precision or k[5] != tp or k[6] != ep:
                continue
            if k[8] != sm or k[9] != sn:
                continue
            if not anyv and k[3] != str(backend_version):
                continue
            if kv_block_size and k[7] != int(kv_block_size):
                continue
            if best is None or (t.usable and not best.usable):
                best = t
        return best

    def __len__(self):
        return len(self.by_key)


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
    name = p.name
    for suf in (".jsonl.zst", ".jsonl"):
        if name.endswith(suf):
            return p.with_name(name[: -len(suf)] + ".meta.json")
    return p.with_suffix(".meta.json")


def _open_text(p: Path):
    if p.name.endswith(".zst"):
        import io

        import zstandard

        return io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(open(p, "rb")), encoding="utf-8")
    return open(p, encoding="utf-8")
