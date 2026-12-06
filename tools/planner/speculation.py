"""Speculative decoding as a per-role search axis (docs/design/specdec.md §4 "Planner").

`[search.<role>] spec = ["off", "mtp-1", "mtp-2", "eagle3-3", "ngram-3"]` (absent = ["off"], so
existing candidate ids are unchanged). A value is searched only when

* the model supports it (registry: `mtp_heads` for MTP, `arch = "LLAMA"` plus `eagle3_draft` for
  EAGLE-3; n-gram always), and
* a coverage tuple exists for it (`nextn`, `spec_method` in coverage.json): each value has its own
  compiled spec.

Otherwise the role is rejected with a `spec_*` reason ("unsupported", never searched).

Acceptance is a swept sensitivity, not a searched knob: `[speculation].acceptance.<method>` (per
position, conditional; default AISim's [0.85, 0.3]) is written into every run's
`[roles.<role>.spec]`, optionally overridden per workload class by
`[speculation].acceptance_by_class.<class>.<method>` with `[speculation].workload_class`.
Capacity counts drafter KV and weights unless `[speculation].drafter_kv = "ignored"` (labeled).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

METHODS = ("mtp", "eagle3", "ngram")
AISIM_DEFAULT_ACCEPTANCE = [0.85, 0.3]


def parse(value: str) -> Optional[Tuple[str, int]]:
    """"off" -> None; "mtp-2" -> ("mtp", 2)."""
    if value in ("off", "", None):
        return None
    method, _, n = str(value).rpartition("-")
    if method not in METHODS or not n.isdigit() or not 1 <= int(n) <= 3:
        raise ValueError(f"spec value {value!r}: off | mtp-<1..3> | eagle3-<1..3> | ngram-<1..3>")
    return method, int(n)


def unsupported(model_entry: dict, value: str) -> Optional[str]:
    """Reason the model cannot run `value`, or None."""
    p = parse(value)
    if p is None:
        return None
    method, _ = p
    if method == "mtp" and int(model_entry.get("mtp_heads", 0) or 0) < 1:
        return "spec_unsupported:mtp_no_heads"
    if method == "eagle3":
        if str(model_entry.get("arch", "")).upper() != "LLAMA":
            return "spec_unsupported:eagle3_not_llama"
        if not model_entry.get("eagle3_draft"):
            return "spec_unsupported:eagle3_no_draft"
    return None


def acceptance(spec: dict, method: str, nextn: int) -> List[float]:
    s = spec.get("speculation") or {}
    a = (s.get("acceptance") or {}).get(method)
    cls = s.get("workload_class")
    if cls:
        a = ((s.get("acceptance_by_class") or {}).get(cls) or {}).get(method, a)
    a = list(AISIM_DEFAULT_ACCEPTANCE if a is None else (a if isinstance(a, list) else [a] * nextn))
    if any(not 0.0 <= float(x) <= 1.0 for x in a):
        raise ValueError(f"[speculation] acceptance {a!r} outside [0, 1]")
    return [float(x) for x in (a + [0.0] * nextn)[:nextn]]


def drafter_kv_mode(spec: dict) -> str:
    m = (spec.get("speculation") or {}).get("drafter_kv", "counted")
    if m not in ("counted", "ignored"):
        raise ValueError(f"[speculation] drafter_kv {m!r}: counted | ignored")
    return m


def role_table(spec: dict, model_entry: dict, value: str) -> Optional[dict]:
    """The run.v2 `[roles.<role>.spec]` table of `value` (None when off)."""
    p = parse(value)
    if p is None:
        return None
    method, n = p
    t = {"method": method, "nextn": n, "acceptance": acceptance(spec, method, n),
         "drafter_kv": drafter_kv_mode(spec)}
    if method == "eagle3":
        t["draft_checkpoint"] = str(model_entry["eagle3_draft"])
    return t


def drafter_bytes(model, method: str, draft_config: Optional[dict]) -> Tuple[float, float]:
    """(drafter KV bytes per token, drafter weight bytes), all ranks (labeled approximations).

    * MTP: one extra attention layer's KV per token (the model's first full-attention group) and
      one decoder layer's weights (the MTP module).
    * EAGLE-3: the draft checkpoint's dense KV per token (`num_hidden_layers` layers), and its
      weights: one layer with 2h-wide QKV input, `fc` (3h -> h) and the reduced-vocabulary head
      (AISim `eagle.py`, bf16).
    * n-gram: none.
    """
    if method == "ngram":
        return 0.0, 0.0
    if method == "mtp":
        full = [g for g in model.kv_layers if not g[4]] or list(model.kv_layers)
        if not full:
            return 0.0, 0.0
        _, kvh, hd, by, _ = full[0]
        layers = sum(g[0] for g in model.kv_layers) or 1
        return 2.0 * kvh * hd * by, model.weight_bytes / layers
    if method == "eagle3":
        c = draft_config or {}
        h = int(c["hidden_size"])
        heads = int(c["num_attention_heads"])
        kvh = int(c.get("num_key_value_heads", heads))
        hd = int(c.get("head_dim", h // heads))
        inter = int(c["intermediate_size"])
        layers = int(c.get("num_hidden_layers", 1))
        vocab = int(c.get("draft_vocab_size", c.get("vocab_size")))
        kv = layers * 2.0 * kvh * hd * 2.0
        params = (2 * h * (heads + 2 * kvh) * hd + heads * hd * h + 3 * h * inter) * layers + 3 * h * h + h * vocab
        return kv, 2.0 * params
    raise ValueError(method)


def drafter_kv_bytes_per_rank(model, method: str, draft_config: Optional[dict], tp: int) -> float:
    """Drafter KV bytes per token on one of ``tp`` ranks, with vLLM's KV-head replication as for
    the target (`ILModel.kv_bytes_per_rank`): max(kv_heads / tp, 1) heads per layer."""
    tp = max(tp, 1)
    if method == "ngram":
        return 0.0
    if method == "mtp":
        full = [g for g in model.kv_layers if not g[4]] or list(model.kv_layers)
        if not full:
            return 0.0
        _, kvh, hd, by, _ = full[0]
        return 2.0 * max(kvh / tp, 1.0) * hd * by
    if method == "eagle3":
        c = draft_config or {}
        heads = int(c["num_attention_heads"])
        kvh = int(c.get("num_key_value_heads", heads))
        hd = int(c.get("head_dim", int(c["hidden_size"]) // heads))
        return int(c.get("num_hidden_layers", 1)) * 2.0 * max(kvh / tp, 1.0) * hd * 2.0
    raise ValueError(method)


def adjust_capacity(kv_tokens: int, per_token: float, tp: int, kv_extra: float, weights: float,
                    kv_extra_rank: Optional[float] = None) -> int:
    """KV tokens per replica once the drafter's weights take HBM and its KV rides on every token.
    `per_token` is the target's KV bytes per token on one rank's share (as the caller sized
    `kv_tokens` with); `kv_extra_rank` the drafter's on one rank (`drafter_kv_bytes_per_rank`,
    replicated heads included), else `kv_extra / tp`."""
    if per_token <= 0:
        return kv_tokens
    tp = max(tp, 1)
    free = kv_tokens * per_token - weights / tp
    extra = kv_extra / tp if kv_extra_rank is None else kv_extra_rank
    return max(int(free / (per_token + extra)), 0)


def values(search_role: dict) -> List[str]:
    v = search_role.get("spec", ["off"])
    out = list(v) if isinstance(v, list) else [v]
    for x in out:
        parse(x)
    return out


def coverage_key(value: str) -> Tuple[Optional[str], int]:
    p = parse(value)
    return (None, 0) if p is None else (p[0], p[1])


def label(derived: Dict) -> str:
    return derived.get("spec", "off")
