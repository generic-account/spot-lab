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
from .feasibility import KV_DERIVED, VLLM_DEFAULT, Context, RoleChoice, RoleResult, Variant, check_shape, round_half_away
from .ids import canonical_json, id_of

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
    if not isinstance(rule.get("fix_policies"), list) or rule.get("except") != "headline":
        raise SpecError(f"{where}: {{ fix_policies = [...], except = 'headline' }}")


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
        return r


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
            cov = {k[6] for k in ctx.coverage.by_key if k[0] in labels and k[1] == t.gpu and k[5] == tp}
        return [e for e in eps if e in (1, tp) or e in cov]

    for role in [r for r in ROLES if r in search]:
        s = search[role]
        for it in as_list(s["instance_types"]):
            for tp in tp_list(s, it):
                # Speculative decoding: per-role `spec` axis (specdec §4 "Planner"; "off" when absent).
                for ep, pp, dpa, var, prof, sp in itertools.product(eps_for(s, it, tp), as_list(s.get("pp", [1])),
                                                                    as_list(s.get("dp_attention", [False])),
                                                                    variants, profiles, SP.values(s)):
                    rc = RoleChoice(role, it, int(tp), int(ep), int(pp), 0, 0.0, 0, bool(dpa), var,
                                    "" if prof == VLLM_DEFAULT else prof, str(sp))
                    k = shape_key(rc)
                    if (role, k) in seen:
                        continue
                    seen.add((role, k))
                    out.append(Shape(role, rc, k, check_shape(rc, ctx)))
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
    same GPU, GPU count, TP/EP/PP/DPA, variant and profile, the same NIC and per-instance
    weight-source rate, a strictly lower on-demand (hence spot: one discount per cell) price,
    and the cell's per_type_hazard_ratio is equal."""
    log: List[str] = []
    if not equal_hazard_ratio(spec):
        return log
    ok = [s for s in shapes if s.result.ok]

    def sig(s: Shape):
        t = types[s.rc.instance_type]
        return (s.role, t.gpu, t.gpus, s.rc.tp, s.rc.ep, s.rc.pp, s.rc.dp_attention, s.rc.variant,
                s.rc.scheduler_profile, s.rc.spec, t.nic_key(), weight_source_rate(spec, t))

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


def shapes_hash(rows: List[dict]) -> str:
    def clean(v):
        if isinstance(v, float) and not math.isfinite(v):
            return "nan"
        return "null" if v is None else v

    return id_of([{k: clean(v) for k, v in r.items()} for r in rows])


# ------------------------------------------------------------------------------ fleets
def realized_spot(n: int, sf: float) -> int:
    return round_half_away(float(sf) * n)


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


def spot_counts(n: int, n_mins: Iterable[int], spot_fractions: Sequence[float], od_base: Sequence[str]) -> List[int]:
    """Distinct spot-instance counts of a fleet of ``n``: round(sf·n) per spot fraction plus
    N − N_min for on_demand_base = "n_min" (AWS ASG OnDemandBaseCapacity pattern)."""
    out = {realized_spot(n, sf) for sf in spot_fractions}
    if "n_min" in od_base:
        out |= {n - int(m) for m in n_mins if 0 <= n - int(m) <= n}
    return sorted(out)


def lcm(a: int, b: int) -> int:
    return a * b // math.gcd(a, b)


def pd_units(rpi_p: int, rpi_d: int, ratio: str) -> Tuple[int, int, int, int]:
    """P/D k-scaling (search-v3 §3.7): a replica group holds m = lcm(rpi_p, rpi_d) replicas per
    ratio unit, so prefill = k·a·m replicas = k·a·u_p instances and decode = k·b·u_d instances,
    with u = m / rpi. Returns (a, b, u_p, u_d)."""
    a, b = (int(x) for x in ratio.split(":"))
    m = lcm(rpi_p, rpi_d)
    return a, b, m // rpi_p, m // rpi_d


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


def policy_label(table: dict) -> str:
    return f"{table['policy']}@{table['replace_at']}" if table.get("replace_at") else table["policy"]
