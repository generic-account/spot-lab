"""experiment `[network]` → run.v2 `[network]` (weight source, hand-off protocol, flow sharing)."""

from __future__ import annotations

import math

from .common import PlanError


NETWORK_FLOATS = {"deser_gbps", "transport_efficiency"}


PER_CLIENT_WORDS = ("catalog", "per_instance")  # "per_instance" is resolved per candidate (run_config)


AGGREGATE_WORDS = ("inf",)


# run.v2 [network].deser_scope: "per_gpu" (default) | "per_instance" (sensitivity, the pre-fix model).
DESER_SCOPES = ("per_gpu", "per_instance")


# P/D KV hand-off route (run.v2 [network].handoff_protocol); an axis like any other [network] key.
HANDOFF_PROTOCOLS = ("auto", "ip", "rdma", "off")


def _rate(v, words, what: str):
    if isinstance(v, str):
        if v not in words:
            raise PlanError(f"[network].{what} = {v!r}: a number or one of {list(words)}")
        return v
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not (v > 0 and math.isfinite(v)):
        raise PlanError(f"[network].{what} = {v!r}: must be > 0")
    return float(v)


def network_section(n: dict) -> dict:
    """experiment [network] (one cell) → run.v2 [network]: `weight_source = { per_client_gbps,
    aggregate_gbps }`; defaults: per_client "catalog", aggregate "inf". `handoff_protocol`
    (P/D hand-offs over the instance NICs) defaults to "auto" and may be a sweep axis."""
    n = dict(n)
    if "weight_source_gbps" in n:
        raise PlanError("[network].weight_source_gbps was removed: use weight_source_per_client_gbps "
                        "(aggregate: weight_source_aggregate_gbps, default \"inf\")")
    pc = n.pop("weight_source_per_client_gbps", None)
    ag = n.pop("weight_source_aggregate_gbps", None)
    ws = n.pop("weight_source", None)
    if ws is not None and (pc is not None or ag is not None):
        raise PlanError("[network]: use weight_source_per_client_gbps / weight_source_aggregate_gbps "
                        "or the run-form weight_source table, not both")
    if ws is not None:
        pc, ag = ws.get("per_client_gbps"), ws.get("aggregate_gbps")
    n["weight_source"] = {"per_client_gbps": _rate("catalog" if pc is None else pc, PER_CLIENT_WORDS, "weight_source_per_client_gbps"),
                          "aggregate_gbps": _rate("inf" if ag is None else ag, AGGREGATE_WORDS, "weight_source_aggregate_gbps")}
    for k in NETWORK_FLOATS & set(n):
        n[k] = float(n[k])
    # Deserialization: per-GPU rate (number | "auto" = deser_gbps x 1.1/4.3) and its scope.
    if "deser_gbps_per_gpu" in n and n["deser_gbps_per_gpu"] != "auto":
        n["deser_gbps_per_gpu"] = _rate(n["deser_gbps_per_gpu"], ("auto",), "deser_gbps_per_gpu")
    if n.get("deser_scope", "per_gpu") not in DESER_SCOPES:
        raise PlanError(f"[network].deser_scope = {n['deser_scope']!r}: one of {list(DESER_SCOPES)}")
    _flow_sharing(n)
    hp = n.setdefault("handoff_protocol", "auto")
    if hp not in HANDOFF_PROTOCOLS:
        raise PlanError(f"[network].handoff_protocol = {hp!r}: one of {list(HANDOFF_PROTOCOLS)}")
    return n


# Patch 7 flow sharing (docs/design/migration.md §5): passed through to run.v2 [network].
SHARING_MODES = ("max_min", "weighted", "strict_priority", "edf_within_class")


FLOW_CLASSES = ("handoff", "rec", "wl", "offload")


HANDOFF_FLOW_CAPS = ("none", "protocol")


def _flow_sharing(n: dict) -> None:
    """Validate (and normalize) `sharing`, `class_weights`, `class_priority`, `handoff_flow_cap`
    in one cell's [network]; absent keys keep the driver defaults (max_min, weights 1,
    priorities handoff 0 < rec 1 < wl 2 < offload 3, handoff_flow_cap "protocol", the driver default)."""
    if "sharing" in n and n["sharing"] not in SHARING_MODES:
        raise PlanError(f"[network].sharing = {n['sharing']!r}: one of {list(SHARING_MODES)}")
    if "handoff_flow_cap" in n and n["handoff_flow_cap"] not in HANDOFF_FLOW_CAPS:
        raise PlanError(f"[network].handoff_flow_cap = {n['handoff_flow_cap']!r}: one of {list(HANDOFF_FLOW_CAPS)}")
    for key in ("class_weights", "class_priority"):
        if key not in n:
            continue
        t = n[key]
        if not isinstance(t, dict) or any(c not in FLOW_CLASSES for c in t):
            raise PlanError(f"[network].{key} = {t!r}: a table over classes {list(FLOW_CLASSES)}")
        out = {}
        for c, v in t.items():
            if key == "class_weights":
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not (v >= 0 and math.isfinite(v)):
                    raise PlanError(f"[network].class_weights.{c} = {v!r}: must be finite and >= 0")
                out[c] = float(v)
            else:
                if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                    raise PlanError(f"[network].class_priority.{c} = {v!r}: an integer >= 0")
                out[c] = v
        if key == "class_weights" and out and all(w == 0 for w in out.values()) and len(out) == len(FLOW_CLASSES):
            raise PlanError("[network].class_weights: not all 0")
        n[key] = out
