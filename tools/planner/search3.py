"""experiment.v3 search (docs/design/search-v3.md): shapes, exact dominance, headroom fleet
grids, P/D k-scaling, failure-free re-billing groups and the cell-scoped reduction rules.

Everything here is static: no rule ranks candidates on run outcomes. The only run-dependent
input is ``sizing.json`` (failure-free N_min per shape, `tools.planner.sizing`), which the main
plan reads after the shapes stage froze the pool universe, cells and t_end.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import catalog as C
from . import speculation as SP
from .feasibility import KV_DERIVED, VLLM_DEFAULT, Context, RoleChoice, RoleResult, Variant, check_shape
from .ids import canonical_json, id_of
from .layout import RoleLayout, realized_spot

V2_SCHEMA = "experiment.v2"
V3_SCHEMA = "experiment.v3"
ROLES = ("aggregated", "prefill", "decode")
CONCURRENCY = (VLLM_DEFAULT, KV_DERIVED)
FLEET_MODES = ("headroom",)
ON_DEMAND_BASE = ("n_min",)
PD_PAIR_RULES = ("same_type",)
SPOT_COUPLING = ("same", "independent")
# Keys that exist only in experiment.v3 (search-v3 §3.0); a v2 spec using one is refused.
V3_SEARCH_KEYS = ("variant", "concurrency", "pd_pairs", "spot_fraction_coupling", "ff_rebill", "policy_scope",
                  "shape_screen")
V3_ROLE_KEYS = ("fleet", "max_instances", "on_demand_base")


class SpecError(ValueError):
    pass


def as_list(v):
    return list(v) if isinstance(v, list) else [v]


# ------------------------------------------------------------------------------ spec checks
def check_spec(spec: dict) -> bool:
    """Validates the experiment.v3 additions; returns True for a v3 spec. A v2 spec must not use
    any v3 key (it plans byte-identically to before)."""
    v3 = spec.get("schema") == V3_SCHEMA
    search = spec.get("search") or {}
    roles = [r for r in ROLES if r in search]
    used = [f"[search].{k}" for k in V3_SEARCH_KEYS if k in search]
    for r in roles:
        used += [f"[search.{r}].{k}" for k in V3_ROLE_KEYS if k in search[r]]
        if isinstance(search[r].get("tp"), dict):
            used.append(f"[search.{r}].tp (per-type table)")
        if isinstance(search[r].get("pp"), dict):
            used.append(f"[search.{r}].pp (per-type table)")
    tm = spec.get("timing") or {}
    used += [f"[timing].{k}" for k in ("max_num_seqs", "max_batched_tokens") if tm.get(k) == VLLM_DEFAULT]
    if "n_ref_instances" in ((spec.get("runs") or {}).get("long_horizon") or {}):
        used.append("[runs].long_horizon.n_ref_instances")
    if not v3:
        if used:
            raise SpecError(f"experiment.v2 spec uses experiment.v3 keys: {used}")
        return False
    for k in ("max_num_seqs", "max_batched_tokens"):
        v = tm.get(k, VLLM_DEFAULT)
        if v != VLLM_DEFAULT and (isinstance(v, bool) or not isinstance(v, int) or v < 1):
            raise SpecError(f"[timing].{k} = {v!r}: a positive integer or 'vllm_default'")
    for c in as_list(search.get("concurrency", [VLLM_DEFAULT])):
        if c not in CONCURRENCY:
            raise SpecError(f"[search].concurrency {c!r}: one of {list(CONCURRENCY)}")
    scr = search.get("shape_screen")
    if scr is not None and (not isinstance(scr, dict) or scr.get("enabled", False)):
        raise SpecError("[search].shape_screen: the failure-free shape screen is DEFERRED (search-v3 §3.6); "
                        "only { enabled = false } is accepted")
    ps = search.get("policy_scope")
    if ps is not None:
        _check_fix_policies(ps, "[search].policy_scope")
    if search.get("spot_fraction_coupling", "same") not in SPOT_COUPLING:
        raise SpecError(f"[search].spot_fraction_coupling: one of {list(SPOT_COUPLING)}")
    pp = search.get("pd_pairs", "same_type")
    if isinstance(pp, str):
        if pp not in PD_PAIR_RULES:
            raise SpecError(f"[search].pd_pairs {pp!r}: 'same_type' or a list of {{prefill, decode}} tables")
    elif not isinstance(pp, list) or not all(isinstance(x, dict) and set(x) == {"prefill", "decode"} for x in pp):
        raise SpecError("[search].pd_pairs: 'same_type' or a list of { prefill = <shape>, decode = <shape> }")
    for r in roles:
        s = search[r]
        tp = s.get("tp", [1])
        if isinstance(tp, dict):
            if "default" not in tp:
                raise SpecError(f"[search.{r}].tp table needs a 'default' list")
            for k, v in tp.items():
                if not all(isinstance(x, int) and not isinstance(x, bool) for x in as_list(v)):
                    raise SpecError(f"[search.{r}].tp.{k}: a list of integers")
        ppt = s.get("pp")
        if isinstance(ppt, dict):
            if "default" not in ppt:
                raise SpecError(f"[search.{r}].pp table needs a 'default' list")
            for k, v in ppt.items():
                if v != "all" and not all(isinstance(x, int) and not isinstance(x, bool) and x >= 1
                                          for x in as_list(v)):
                    raise SpecError(f"[search.{r}].pp.{k}: a list of positive integers or 'all'")
        fl = s.get("fleet")
        if fl is not None:
            if not isinstance(fl, dict) or fl.get("mode") not in FLEET_MODES:
                raise SpecError(f"[search.{r}].fleet: {{ mode = 'headroom', headroom = [...] }}")
            if "replicas" in s:
                raise SpecError(f"[search.{r}]: replicas and fleet are exclusive (fleet sizes come from sizing)")
            for h in as_list(fl.get("headroom", ["+0", "+1", "+2"])):
                parse_headroom(h)
            if "max_instances" not in s:
                raise SpecError(f"[search.{r}].fleet needs max_instances")
        for b in as_list(s.get("on_demand_base", [])):
            if b not in ON_DEMAND_BASE:
                raise SpecError(f"[search.{r}].on_demand_base {b!r}: one of {list(ON_DEMAND_BASE)}")
    if any(fleet_mode(search, r) for r in roles):
        if len({fleet_mode(search, r) for r in roles}) != 1:
            raise SpecError("fleet.mode must be the same for every role")
        w = spec.get("windows") or {}
        lh = (spec.get("runs") or {}).get("long_horizon") or {}
        if w.get("t_end_s") == "auto" and "n_ref_instances" not in lh:
            raise SpecError("fleet sizing needs a numeric [windows].t_end_s, or 'auto' with an explicit "
                            "[runs].long_horizon.n_ref_instances (t_end must not depend on sizing; search-v3 §3.5)")
        for rule in ((spec.get("budget") or {}).get("reduction_rules") or []):
            if rule.get("keep_first") == "replicas":
                raise SpecError("reduction rule keep_first = 'replicas' is invalid with fleet.mode = 'headroom'")
    for rule in ((spec.get("budget") or {}).get("reduction_rules") or []):
        if "fix_policies" in rule:
            _check_fix_policies(rule, "reduction rule")
    return True


def _check_fix_policies(rule: dict, where: str) -> None:
    """`{ fix_policies = [...], except = "headline" }`. An entry is a policy label (`"drain@notice"`,
    every `policy_params` combination of it), the full label with parameters
    (`policy_label(table, params=True)`), or a table `{ policy = "<label>", <param> = <value>, ... }`
    that matches the label's candidates whose `policy_params` take those values."""
    if not isinstance(rule.get("fix_policies"), list) or rule.get("except") != "headline":
        raise SpecError(f"{where}: {{ fix_policies = [...], except = 'headline' }}")
    for e in rule["fix_policies"]:
        if isinstance(e, str):
            continue
        if not isinstance(e, dict) or not isinstance(e.get("policy"), str) or len(e) < 2:
            raise SpecError(f"{where}: fix_policies entry {e!r}: a policy label or "
                            "{ policy = '<label>', <param> = <value>, ... }")
        for k, v in e.items():
            if k != "policy" and (isinstance(v, (dict, list)) or v is None):
                raise SpecError(f"{where}: fix_policies entry {e!r}: {k} must be a scalar")


def fleet_mode(search: dict, role: str) -> Optional[str]:
    return ((search.get(role) or {}).get("fleet") or {}).get("mode")


def parse_headroom(label: str) -> Tuple[str, float]:
    """'+k' (additive, every cell) or 'xF' (multiplicative, F ≥ 1; headline cells only)."""
    if isinstance(label, str) and label.startswith("+") and label[1:].isdigit():
        return "+", float(int(label[1:]))
    if isinstance(label, str) and label.startswith("x"):
        try:
            f = float(label[1:])
        except ValueError:
            f = math.nan
        if f >= 1.0:
            return "x", f
    raise SpecError(f"headroom label {label!r}: '+<k>' or 'x<factor >= 1>'")


def apply_headroom(n_min: int, label: str) -> int:
    kind, v = parse_headroom(label)
    return n_min + int(v) if kind == "+" else int(math.ceil(n_min * v - 1e-9))


def headline_only_label(label: str) -> bool:
    return parse_headroom(label)[0] == "x"


# ------------------------------------------------------------------------------ variants
def variant_names(spec: dict, entry: dict) -> List[str]:
    """[search].variant (v3), else the model's default variant ("" without registry variants)."""
    vs = entry.get("variants") or {}
    if "variant" in (spec.get("search") or {}):
        names = [str(v) for v in as_list(spec["search"]["variant"])]
        bad = [v for v in names if v not in vs]
        if bad:
            raise SpecError(f"[search].variant {bad}: not in the registry variants {sorted(vs)} of {spec['model']}")
        return names
    return [entry.get("default_variant", "")] if vs else [""]


def load_variants(entry: dict, resolve) -> Dict[str, Variant]:
    out = {}
    for name, v in sorted((entry.get("variants") or {}).items()):
        for k in ("checkpoint", "coverage_label", "coverage_precision", "il_toml", "kv_dtype"):
            if k not in v:
                raise SpecError(f"registry variant {name!r}: missing {k}")
        out[name] = Variant(name, C.load_il_model(resolve(v["il_toml"])), v["coverage_label"], v["coverage_precision"],
                            v["il_toml"], v["kv_dtype"], v.get("lifecycle_key"), v["checkpoint"], v.get("role", "headline"))
    return out


def candidate_extra(variant: str, profile: str, entry: dict) -> dict:
    """[candidate] keys of a v3 choice: omitted at their defaults (existing ids unchanged)."""
    out = {}
    if variant and variant != entry.get("default_variant", ""):
        out["variant"] = variant
    if profile == KV_DERIVED:
        out["scheduler_profile"] = KV_DERIVED
    return out


# ------------------------------------------------------------------------------ shapes
def tp_list(role_spec: dict, instance_type: str) -> List[int]:
    tp = role_spec.get("tp", [1])
    if isinstance(tp, dict):
        return [int(x) for x in as_list(tp.get(instance_type, tp["default"]))]
    return [int(x) for x in as_list(tp)]


def multi_instance(spec: dict) -> str:
    """[search].multi_instance: "none" (default) or "pp" (pp.md §7)."""
    return str((spec.get("search") or {}).get("multi_instance", "none"))


def pp_values(role_spec: dict, instance_type: str):
    """The raw `pp` entry for one instance type: a list (or "all"), or the per-type table
    `{ default = [...], "<type>" = [...] }` resolved like `tp_list` (a static, pre-declared
    search-space restriction)."""
    v = role_spec.get("pp", [1])
    if isinstance(v, dict):
        return v.get(instance_type, v["default"])
    return v


def pp_list(role_spec: dict, ctx: Context, variants: Sequence[str], instance_type: Optional[str] = None) -> List[int]:
    """The per-role `pp` axis under `multi_instance = "pp"` (omitted = [1]; per-type table resolved
    for ``instance_type``); "all" requests every width 1..L, L = the largest decoder layer count over
    the searched variants. Widths beyond a variant's layer count are rejected per shape
    (pp_exceeds_layers), not dropped."""
    v = pp_values(role_spec, instance_type) if instance_type is not None else role_spec.get("pp", [1])
    if isinstance(v, dict):
        raise SpecError("per-type pp table needs an instance type")
    if v == "all":
        n = max(ctx.variant_of(x).model.n_layers for x in variants)
        return list(range(1, max(n, 1) + 1))
    return [int(x) for x in as_list(v)]


def ep_list(role_spec: dict, tp: int, family: str) -> List[int]:
    ep_spec = role_spec.get("ep", [1])
    if family == "dense":
        return [1]
    if ep_spec == "divisors_of_tp":
        return [d for d in range(1, tp + 1) if tp % d == 0]
    return [int(x) for x in as_list(ep_spec)]


@dataclass
class Shape:
    role: str
    rc: RoleChoice  # replicas = 0: the shape (search-v3 §3.4)
    key: str
    result: RoleResult
    dominated_by: str = ""

    @property
    def feasible(self) -> bool:
        return self.result.ok and not self.dominated_by

    def row(self, types: Dict[str, C.InstanceType]) -> dict:
        t = types.get(self.rc.instance_type)
        r = {"role": self.role, "shape_key": self.key}
        r.update(self.rc.shape_table())
        r.update(statically_feasible=self.result.ok, feasible=self.feasible, reasons=";".join(self.result.reasons),
                 dominated_by=self.dominated_by)
        if t is not None:
            r.update(on_demand_per_hour=t.on_demand_per_hour, nic_total_gbps=t.nic_total_gbps,
                     nic_protocol_caps=canonical_json({k: v for k, v in t.nic_protocol_caps}))
        for k in ("gpu", "gpus_per_instance", "replicas_per_instance", "il_hardware", "fit_source",
                  "kv_tokens_per_replica", "kv_blocks", "coverage_source", "measured_frac", "silicon_min",
                  "max_num_seqs", "max_num_batched_tokens", "batch_tier", "vllm_version"):
            r[k] = self.result.derived.get(k)
        for k in ("kv_sizing", "kv_sizing_fallback", "kv_weights_source"):  # opt-in sizing only
            if k in self.result.derived:
                r[k] = self.result.derived[k]
        if self.rc.is_pp:  # PP columns only on PP rows (legacy rows and shapes_hash unchanged)
            for k in PP_ROW_KEYS:
                r[k] = self.result.derived.get(k)
            r["pp_layout"] = canonical_json(self.result.pp.signature()) if self.result.pp is not None else None
        return r


PP_ROW_KEYS = ("instances_per_replica", "pp_stage_layers", "pp_kv_heads_per_rank", "pp_kv_head_copies",
               "pp_max_weight_gb_per_rank")


def shape_key(rc: RoleChoice) -> str:
    return id_of(rc.shape_table())


def enumerate_shapes(spec: dict, ctx: Context, variants: Sequence[str], profiles: Sequence[str]) -> List[Shape]:
    """⋃_type (type × tp_list(type) × ep × pp × dp_attention × variant × scheduler_profile), per
    role, each checked once by `check_shape` (search-v3 §3.4)."""
    family = ctx.model_entry.get("family", "dense")
    search = spec["search"]
    out: List[Shape] = []
    seen = set()
    def eps_for(s: dict, it: str, tp: int) -> List[int]:
        eps = ep_list(s, tp, family)
        if family == "dense" or s.get("ep", [1]) != "divisors_of_tp":
            return eps
        # search-v3 §3.4: MoE EP only at values present in coverage (EP ∈ {1, TP} today); other
        # divisors are not enumerated.
        t = ctx.types.get(it)
        labels = {ctx.variant_of(v).coverage_label for v in variants}
        cov = set()
        if ctx.coverage is not None and t is not None:
            cov = {c.ep for c in ctx.coverage if c.label in labels and c.gpu == t.gpu and c.tp == tp}
        return [e for e in eps if e in (1, tp) or e in cov]

    pp_on = multi_instance(spec) == "pp"
    for role in [r for r in ROLES if r in search]:
        s = search[role]
        for it in as_list(s["instance_types"]):
            pps = pp_list(s, ctx, variants, it) if pp_on else as_list(pp_values(s, it))
            for tp in tp_list(s, it):
                # Speculative decoding: per-role `spec` axis (specdec §4 "Planner"; "off" when absent).
                for ep, pp, dpa, var, prof, sp in itertools.product(eps_for(s, it, tp), pps,
                                                                    as_list(s.get("dp_attention", [False])),
                                                                    variants, profiles, SP.values(s)):
                    rc = RoleChoice(role, it, int(tp), int(ep), int(pp), 0, 0.0, 0, bool(dpa), var,
                                    "" if prof == VLLM_DEFAULT else prof, str(sp),
                                    "pp" if pp_on and int(pp) > 1 else "")
                    k = shape_key(rc)
                    if (role, k) in seen:
                        continue
                    seen.add((role, k))
                    res = check_shape(rc, ctx)
                    if rc.is_pp and "max_instances" in s and rc.pp > int(s["max_instances"]):
                        # One replica needs P instances: a static per-shape bound (pp.md §7).
                        res.reasons.append(f"pp_exceeds_max_instances:{rc.pp}>{int(s['max_instances'])}")
                        res.ok = False
                    if rc.is_pp and role == "decode":
                        # PP package 4 hands a PP prefill off to a PP1 decoder (NIXL, pp.md §6.7);
                        # a PP decode role (PP→PP hand-off) is not supported, so it is never
                        # sized or run (pp.md §7).
                        res.reasons.append("pp_pd_unsupported:pp_decode")
                        res.ok = False
                    out.append(Shape(role, rc, k, res))
    return out


def equal_hazard_ratio(spec: dict) -> bool:
    env = spec.get("environment") or {}
    ptr = env.get("per_type_hazard_ratio")
    if isinstance(ptr, dict) and ptr.get("mode", "equal") != "equal":
        return False
    return not env.get("h_by_pool")


def weight_source_rate(spec: dict, t: C.InstanceType) -> tuple:
    """The per-client weight-source rate(s) a run of this type gets, one per value of the
    [network] axis: "per_instance" → the defaults' per-instance table (else the catalog),
    "catalog" → the provider catalog rate, a number → that number."""
    by = (((spec.get("_defaults_doc") or {}).get("network") or {}).get("weight_source_per_client_gbps") or {}) \
        .get("by_instance") or {}
    nw = spec.get("network") or {}
    vals = nw.get("weight_source_per_client_gbps", ["catalog"])
    out = []
    for v in as_list(vals if vals is not None else ["catalog"]):
        if v == "per_instance":
            out.append(by.get(t.name, ("catalog", t.weight_source_gbps)))
        elif v == "catalog":
            out.append(("catalog", t.weight_source_gbps))
        else:
            out.append(v)
    return tuple(out)


def apply_dominance(shapes: List[Shape], spec: dict, types: Dict[str, C.InstanceType]) -> List[str]:
    """Exact dominance (the only shape-level reduction, search-v3 §3.4): drop s when s′ has the
    same instance hardware and network attributes, TP/EP/PP/DPA, variant and profile, the same
    resolved per-instance weight-source rate, a strictly lower on-demand (hence spot) price,
    and the cell's per_type_hazard_ratio is equal."""
    log: List[str] = []
    ok = [s for s in shapes if s.result.ok]

    def sig(s: Shape):
        t = types[s.rc.instance_type]
        base = (s.role, t.simulation_key, s.rc.tp, s.rc.ep, s.rc.pp, s.rc.dp_attention, s.rc.variant,
                s.rc.scheduler_profile, s.rc.spec, weight_source_rate(spec, t))
        if not s.rc.is_pp:
            return base  # legacy signature unchanged
        return base + (pp_dominance_extra(spec, s),)

    groups: Dict[tuple, List[Shape]] = {}
    for s in ok:
        groups.setdefault(sig(s), []).append(s)
    for g in groups.values():
        for s in g:
            p = types[s.rc.instance_type].on_demand_per_hour
            better = [o for o in g if types[o.rc.instance_type].on_demand_per_hour < p]
            if better:
                b = min(better, key=lambda o: (types[o.rc.instance_type].on_demand_per_hour, o.key))
                s.dominated_by = b.key
                log.append(f"dominated_by:{b.key}: {s.role} {s.rc.instance_type} tp{s.rc.tp} ({s.key})")
    return log


# Resolved [timing] / [network] inputs that change PP stage timing or hops (pp.md §3.2, §5, §7).
PP_TIMING_KEYS = ("cudagraph_mode", "cudagraph_capture_sizes", "max_num_scheduled_tokens", "chunk_size",
                  "pp_workspace_gb", "analytic_traversal_s", "stage_timing", "analytic_stage_extras_s")
PP_NETWORK_KEYS = ("parallel_streams", "burst_s", "transport_efficiency", "sharing", "pp_hop_latency_us",
                   "pp_hop_streams")


def pp_runner_signature(tm: dict) -> dict:
    """pp.md §3.3 A8: the runner keys, normalized and only when not the default, so sync V1
    (explicit or implied; its stop rule unused) keeps the pre-A8 signature and async V2 always
    names its stop rule."""
    if tm.get("pp_runner", "sync_v1") == "sync_v1":
        return {}
    return {"pp_runner": tm["pp_runner"], "pp_async_stop": tm.get("pp_async_stop", "eos")}


def pp_dominance_extra(spec: dict, s: Shape) -> str:
    """The richer PP exact-dominance signature (pp.md §7): the ordered layer/weight/KV layout,
    stage-local TP/EP, the resolved graph mode and capture sizes and batch budgets ([timing],
    "unresolved" when absent), and the hop network inputs ([network] streams, burst, efficiency,
    sharing). The instance's intra-node fabric, NIC protocol caps, ingress/egress, single-flow
    caps, placement-group behavior and burst schedule are in its catalog simulation key, which
    the base signature already compares exactly."""
    tm = spec.get("timing") or {}
    nw = spec.get("network") or {}
    pl = s.result.pp
    return canonical_json({
        "layout": pl.signature() if pl is not None else None,
        "stage_tp": s.rc.tp, "stage_ep": s.rc.ep, "pp": s.rc.pp,
        "timing": {**{k: tm.get(k, "unresolved") for k in PP_TIMING_KEYS}, **pp_runner_signature(tm)},
        "network": {k: nw.get(k, "default") for k in PP_NETWORK_KEYS},
    })


def shapes_hash(rows: List[dict]) -> str:
    def clean(v):
        if isinstance(v, float) and not math.isfinite(v):
            return "nan"
        return "null" if v is None else v

    return id_of([{k: clean(v) for k, v in r.items()} for r in rows])


# ------------------------------------------------------------------------------ fleets
def spot_fraction_of(spot: int, n: int) -> float:
    return float(spot) / float(n) if n > 0 else 0.0


@dataclass
class SizeChoice:
    n: int  # instances (aggregated) or k (P/D scale)
    labels: List[str]  # "<slo>:<label>"
    n_min: Dict[str, int]  # per SLO
    headline_only: bool


def fleet_grid(n_min: Dict[str, int], headroom: Sequence[str], max_n: int) -> List[SizeChoice]:
    """Union over SLOs of {N_min(slo) + headroom}, deduplicated, labels kept (search-v3 §3.5).
    Sizes above ``max_n`` are dropped. A size produced only by 'x' labels is headline-only."""
    by_n: Dict[int, List[str]] = {}
    for slo in sorted(n_min):
        for lab in headroom:
            n = apply_headroom(int(n_min[slo]), lab)
            if n > max_n:
                continue
            by_n.setdefault(n, []).append(f"{slo}:{lab}")
    out = []
    for n in sorted(by_n):
        labs = by_n[n]
        out.append(SizeChoice(n, labs, dict(n_min), all(headline_only_label(l.split(":", 1)[1]) for l in labs)))
    return out


def role_spot_counts(layout: RoleLayout, n: int, n_mins: Iterable[int], spot_fractions: Sequence[float],
                     od_base: Sequence[str]) -> List[int]:
    """`spot_counts` in whole allocation units: a PP role counts groups (n, n_mins in instances,
    multiples of P) and returns instance counts; a single-member role is `spot_counts`."""
    w = layout.instances_per_replica
    if w == 1:
        return spot_counts(n, n_mins, spot_fractions, od_base)
    return [x * w for x in spot_counts(n // w, [int(m) // w for m in n_mins], spot_fractions, od_base)]


def spot_counts(n: int, n_mins: Iterable[int], spot_fractions: Sequence[float], od_base: Sequence[str]) -> List[int]:
    """Distinct spot-instance counts of a fleet of ``n``: round(sf·n) per spot fraction plus
    N − N_min for on_demand_base = "n_min" (AWS ASG OnDemandBaseCapacity pattern)."""
    out = {realized_spot(n, sf) for sf in spot_fractions}
    if "n_min" in od_base:
        out |= {n - int(m) for m in n_mins if 0 <= n - int(m) <= n}
    return sorted(out)


def pd_increment(prefill: RoleLayout, decode: RoleLayout, ratio: str) -> Tuple[int, int]:
    """Physical (prefill, decode) instances of one P/D scale increment (k = 1).

    Legacy-only pairs keep `pd_units`: a·u_p and b·u_d. When either role is a PP group
    (pp.md §7), the replica ratio is reduced to coprime a:b and
    m = lcm(rpi_p / gcd(rpi_p, a), rpi_d / gcd(rpi_d, b)), rpi = replicas per allocation unit
    (per instance for PP1, per placement group of P instances for PP, i.e. 1); the increment
    holds a·m prefill and b·m decode replicas, converted to instances by each role's layout."""
    if not (prefill.is_pp or decode.is_pp):
        a, b, up, ud = pd_units(prefill, decode, ratio)
        return a * up, b * ud
    a, b = (int(x) for x in ratio.split(":"))
    g = math.gcd(a, b)
    a, b = a // g, b // g
    rp, rd = prefill.replicas_per_instance, decode.replicas_per_instance
    m = math.lcm(rp // math.gcd(rp, a), rd // math.gcd(rd, b))
    return prefill.instances_for_replicas(a * m), decode.instances_for_replicas(b * m)


def pd_units(prefill: RoleLayout, decode: RoleLayout, ratio: str) -> Tuple[int, int, int, int]:
    """P/D k-scaling (search-v3 §3.7): a replica group holds m = lcm(rpi_p, rpi_d) replicas per
    ratio unit, so prefill = k·a·m replicas = k·a·u_p instances and decode = k·b·u_d instances,
    with u = m / rpi. Returns (a, b, u_p, u_d)."""
    a, b = (int(x) for x in ratio.split(":"))
    m = math.lcm(prefill.replicas_per_instance, decode.replicas_per_instance)
    return a, b, prefill.instances_for_replicas(m), decode.instances_for_replicas(m)


def pair_allowed(spec: dict, p: Shape, d: Shape) -> bool:
    rule = spec["search"].get("pd_pairs", "same_type")
    if p.rc.variant != d.rc.variant or p.rc.scheduler_profile != d.rc.scheduler_profile:
        return False
    if rule == "same_type":
        return p.rc.instance_type == d.rc.instance_type
    for e in rule:
        if _shape_match(e["prefill"], p) and _shape_match(e["decode"], d):
            return True
    return False


def _shape_match(sel, s: Shape) -> bool:
    if isinstance(sel, str):
        return sel == s.key
    t = s.rc.shape_table()
    return all(t.get(k) == v for k, v in sel.items())


def unit_key_pd(p: Shape, d: Shape, ratio: str) -> str:
    return id_of({"prefill": p.key, "decode": d.key, "pd_ratio": ratio})


# ------------------------------------------------------------------------------ ff re-billing
def serving_key(table: dict, spec: Optional[dict] = None) -> str:
    """Failure-free serving identity of a candidate (search-v3 §3.10 lever 1): its table without
    policy, replace_at and spot fractions. In a failure-free run nothing is noticed or killed,
    so only the bill differs between candidates with the same serving key.

    ``spec`` is the per-role speculation ({role: "eagle3-3", ...}, roles that speculate only). It
    lives in RoleChoice.spec, not in the table, and changes serving, so it is part of the key."""
    t = {k: v for k, v in table.items() if k not in ("policy", "replace_at")}
    if spec:
        t["spec"] = dict(spec)
    for r in ROLES:
        if r in t:
            t[r] = {k: v for k, v in t[r].items() if k != "spot_fraction"}
    return id_of(t)


def policy_label(table: dict, params: bool = False) -> str:
    """`policy[@replace_at]`; with ``params``, followed by the canonical JSON of the candidate's
    `policy_params` when it has any (e.g. `vllm_restart{"pp_detect_s":60.0,...}`)."""
    base = f"{table['policy']}@{table['replace_at']}" if table.get("replace_at") else table["policy"]
    if params and table.get("policy_params"):
        return base + canonical_json(table["policy_params"])
    return base


def _param_eq(a, b) -> bool:
    num = (int, float)
    if isinstance(a, num) and isinstance(b, num) and not isinstance(a, bool) and not isinstance(b, bool):
        return float(a) == float(b)
    return a == b


def policy_matches(entry, table: dict) -> bool:
    """Whether a `fix_policies` entry selects a candidate table (see `_check_fix_policies`). A
    parameter the candidate does not carry (its policy is not swept along that axis) matches,
    except `detect_s`: the planner omits its default 0 (arch §8.9), so a candidate without it has 0."""
    if isinstance(entry, str):
        return entry in (policy_label(table), policy_label(table, params=True))
    if entry.get("policy") != policy_label(table):
        return False
    pp = dict({"detect_s": 0.0}, **(table.get("policy_params") or {}))
    return all(_param_eq(pp[k], v) for k, v in entry.items() if k != "policy" and k in pp)
