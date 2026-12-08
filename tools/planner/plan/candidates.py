"""Stage 1: candidate enumeration (v2 `[search.*]` and v3 shapes) and the planner context."""

from __future__ import annotations

import itertools
import json
import logging
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .. import catalog as C
from .. import search3 as S3
from .. import speculation as SP
from ..feasibility import VLLM_DEFAULT, Context, RoleChoice, RoleResult, check_pair, check_role
from ..ids import canonical_json, id_of
from ..layout import MarketCounts
from ..legacy_pricing import legacy_ineligibility, read_provider
from .common import (DETECT_PARAMS, MIGRATION_MODES, MIGRATION_PARAMS, OPF_PARAMS, POLICY_PARAMS, PP_PARAMS, PP_POLICIES,
                     NARROWER_LAYOUT_POLICIES, PP_RELOAD, PP_RESTORE, SHRINK_PARAMS, SPOTSERVE_PARAMS,
                     Options, PlanError, REPLACE_AT, REPLACE_AT_POLICIES, _as_list, resolve)


# ------------------------------------------------------------------------------ candidates
@dataclass
class Candidate:
    key: str
    table: dict  # run.v2 [candidate]
    roles: Dict[str, RoleChoice]
    results: Dict[str, RoleResult]
    feasible: bool
    reasons: List[str]
    # experiment.v3: "all" cells, or "headline" (cell-scoped: x-headroom sizes, policy scope).
    scope: str = "all"
    extra: dict = field(default_factory=dict)  # v3 columns (variant, n_min_<slo>, headroom labels, ...)

    @property
    def variant(self) -> str:
        return next(iter(self.roles.values())).variant

    def row(self) -> dict:
        r = {"candidate_key": self.key, "policy": self.table["policy"], "pd_ratio": self.table.get("pd_ratio", ""),
             "replace_at": self.table.get("replace_at", ""),
             "policy_params": canonical_json(self.table["policy_params"]) if "policy_params" in self.table else "",
             "feasible": self.feasible, "reasons": ";".join(self.reasons)}
        for role, rc in self.roles.items():
            for k, v in rc.table().items():
                r[f"{role}_{k}"] = v
            for k, v in self.results[role].derived.items():
                r[f"{role}_{k}"] = v
        if self.extra:
            r.update(self.extra)
            r["scope"] = self.scope
        return r

    def measured_frac(self, work: dict) -> Optional[float]:
        """Workload-weighted share of priced work inside AISim's measured ranges (extrapolation
        label, catalog.CovTuple.measured_frac). Prefill work is scored by the prefill role,
        decode work by the decode role (aggregated: one role does both); the per-role values
        are token-weighted by the workload. None when coverage or per-request lengths are missing."""
        per = {r: res.derived.get("measured_frac") for r, res in self.results.items()}
        if any(v is None for v in per.values()):
            return None
        if "aggregated" in per:
            return round(float(per["aggregated"]), 4)
        pre = sum(w for (ph, _), w in work.items() if ph == "prefill")
        dec = sum(w for (ph, _), w in work.items() if ph == "decode")
        if pre + dec <= 0:
            return round((per["prefill"] + per["decode"]) / 2, 4)
        return round((per["prefill"] * pre + per["decode"] * dec) / (pre + dec), 4)

    @staticmethod
    def _spot_instances(res: RoleResult) -> int:
        markets = res.layout.markets if res.layout else None
        if markets is None:
            return res.derived.get("spot_standby", 0)
        return markets.count("active", "spot") + markets.count("standby", "spot")

    def spot_fleet(self) -> int:
        """Spot instances incl. spot standby (standby_market defaults to spot)."""
        return sum(self._spot_instances(res) for res in self.results.values())

    def spot_types(self) -> List[str]:
        """Instance types with ≥ 1 spot (or standby) instance: one spot pool each."""
        return sorted({self.roles[r].instance_type for r, res in self.results.items()
                       if r in self.roles and self._spot_instances(res) > 0})

    def v3_table(self) -> dict:
        """Materialize a single market representation for execution and pairing."""
        table = dict(self.table)
        for name in sorted(self.roles):
            role = table[name]
            mix = role["market_mix"] if "market_mix" in role else self.results[name].layout.markets.table()
            table[name] = {k: v for k, v in role.items()
                           if k not in ("spot_fraction", "standby", "standby_market")}
            table[name]["market_mix"] = mix
        return table

    def pools(self, zone: str) -> List[str]:
        out = []
        for rc in self.roles.values():
            for m in ("spot", "on_demand"):
                out.append(f"{rc.instance_type}|{zone}|{m}")
        return out


def _role_choices(role: str, s: dict, family: str) -> List[RoleChoice]:
    out = []
    specs = SP.values(s)
    tps = _as_list(s.get("tp", [1]))
    for it, tp in itertools.product(_as_list(s["instance_types"]), tps):
        ep_spec = s.get("ep", [1])
        if family == "dense":
            eps = [1]
        elif ep_spec == "divisors_of_tp":
            eps = [d for d in range(1, tp + 1) if tp % d == 0]
        else:
            eps = _as_list(ep_spec)
        for ep, pp, rep, sf, sb, dpa, sp in itertools.product(eps, _as_list(s.get("pp", [1])),
                                                              _as_list(s["replicas"]),
                                                              _as_list(s.get("spot_fraction", [0.0])),
                                                              _as_list(s.get("standby", [0])),
                                                              _as_list(s.get("dp_attention", [False])), specs):
            out.append(RoleChoice(role, it, int(tp), int(ep), int(pp), int(rep), float(sf), int(sb), bool(dpa),
                                  spec=str(sp)))
    return out


def _policies(search: dict, roles: List[str]) -> List[str]:
    if "policy" in search:
        return _as_list(search["policy"])
    lists = [tuple(_as_list(search[r].get("policy", ["drain"]))) for r in roles]
    if len(set(lists)) != 1:
        raise PlanError("P/D: prefill and decode must declare the same policy list (policy is per candidate)")
    return list(lists[0])


def _replace_ats(search: dict, roles: List[str]) -> Optional[List[str]]:
    """`replace_at` list ([search] or every role's table, like policy); None = not swept."""
    if "replace_at" in search:
        vals = _as_list(search["replace_at"])
    else:
        lists = [tuple(_as_list(search[r]["replace_at"])) for r in roles if "replace_at" in search[r]]
        if not lists:
            return None
        if len(lists) != len(roles) or len(set(lists)) != 1:
            raise PlanError("P/D: prefill and decode must declare the same replace_at list (it is per candidate)")
        vals = list(lists[0])
    bad = [v for v in vals if v not in REPLACE_AT]
    if bad or not vals:
        raise PlanError(f"replace_at {vals!r}: values must be in {list(REPLACE_AT)}")
    return vals


def _migration_axes(search: dict, roles: List[str], params=MIGRATION_PARAMS) -> Dict[str, list]:
    """Policy parameter lists ([search] or every role's table, like policy); only the
    parameters the spec names (absent ones take run.v2's defaults)."""
    axes = {}
    for k in params:
        if k in search:
            vals = _as_list(search[k])
        else:
            lists = [tuple(_as_list(search[r][k])) for r in roles if k in search[r]]
            if not lists:
                continue
            if len(lists) != len(roles) or len(set(lists)) != 1:
                raise PlanError(f"P/D: prefill and decode must declare the same {k} list (it is per candidate)")
            vals = list(lists[0])
        if not vals:
            raise PlanError(f"{k}: empty list")
        for v in vals:
            if k == "rebalance":
                ok = v in ("none", "spothedge")
            elif k == "od_fallback":
                ok = isinstance(v, bool)
            elif k in OPF_PARAMS:
                ok = type(v) in (int, float) and math.isfinite(v) and (
                    v >= 0 if k == "rebalance_cooldown_s" else
                    0 < v <= 1 if k == "rebalance_budget_frac" else v > 0)
            elif k == "max_concurrent_migrations_per_source":
                ok = v == "inf" or (isinstance(v, int) and not isinstance(v, bool) and v >= 1)
            elif k == "migration_mode":
                ok = v in MIGRATION_MODES
            elif k == "pp_reload":
                ok = v in PP_RELOAD
            elif k == "pp_restore":
                ok = v in PP_RESTORE
            elif k == "pp_local_reload_gbps":
                ok = type(v) in (int, float) and math.isfinite(v) and v > 0
            elif k == "detect_s":
                ok = type(v) in (int, float) and math.isfinite(v) and v >= 0
            elif k == "p_finish":
                ok = isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= v <= 1.0
            elif k in ("replan_s", "lambda"):  # replan_s > 0, lambda >= 0; "inf" (or inf) allowed
                ok = v == "inf" or (isinstance(v, (int, float)) and not isinstance(v, bool) and
                                    (v > 0.0 if k == "replan_s" else v >= 0.0))
            else:
                ok = isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0.0
            if not ok:
                raise PlanError(f"{k} {v!r}: invalid value")
        # Infinity travels as "inf" (candidate keys hold finite numbers only; run.v2 reads both).
        axes[k] = ["inf" if v == "inf" or (isinstance(v, float) and math.isinf(v)) else
                   float(v) if k in ("migration_setup_s", "safety_s", "p_finish", "replan_s", "lambda", *OPF_PARAMS[1:-1],
                                     "pp_detect_s", "pp_restart_s", "pp_local_reload_gbps",
                                     "pp_shrink_grace_s", "spotserve_init_s", "detect_s") else v
                   for v in vals]
    return axes


def _policy_tables(search: dict, roles: List[str], *, availability: bool = False) -> List[dict]:
    """Expand each policy over only the candidate-level axes it reads."""
    ras = _replace_ats(search, roles)
    axes = _migration_axes(search, roles, MIGRATION_PARAMS + OPF_PARAMS + PP_PARAMS + SHRINK_PARAMS + SPOTSERVE_PARAMS
                           + DETECT_PARAMS)
    opf_enabled = availability or any(k in axes for k in OPF_PARAMS)
    out = []
    for pol in _policies(search, roles):
        replace = pol in REPLACE_AT_POLICIES and (pol != "overprovision_fallback" or opf_enabled)
        base = [{"policy": pol}] if ras is None or not replace else \
            [{"policy": pol, "replace_at": ra} for ra in ras]
        names = sorted(k for k in axes if k in POLICY_PARAMS.get(pol, ()))
        if not names:
            out.extend(base)
            continue
        for t in base:
            for combo in itertools.product(*(axes[k] for k in names)):
                # detect_s = 0 is the run default: omitted, so it leaves ids unchanged (arch §8.9)
                params = {k: v for k, v in zip(names, combo) if not (k == "detect_s" and v == 0.0)}
                out.append(dict(t, policy_params=params) if params else dict(t))
    return out


def pp_policy_reasons(pol: dict, rcs: Dict[str, RoleChoice],
                      results: Optional[Dict[str, RoleResult]] = None) -> List[str]:
    """Candidate-level PP engine/policy rules (Rust RunConfig::validate_engines and build): a
    configured PP role needs a PP-capable policy (vllm_restart); PP restart parameters need a PP
    role; pp_spotserve needs a PP role and (Rust build) no replicated KV heads."""
    out = [f"{r}:pp_policy:{pol['policy']}" for r, rc in rcs.items()
           if rc.is_pp and pol["policy"] not in PP_POLICIES]
    if pol["policy"] == "pp_spotserve":
        if not any(rc.is_pp for rc in rcs.values()):
            out.append("policy:pp_spotserve_without_pp_role")
        # pp.md §9: no validated re-shard mapping for replicated KV heads (narrower layouts
        # share the planned TP, hence its copy count).
        out += [f"{r}:pp_spotserve_replicated_kv_heads" for r, rc in rcs.items()
                if rc.is_pp and results is not None and r in results and results[r].pp is not None
                and results[r].pp.kv_head_copies > 1]
    if not any(rc.is_pp for rc in rcs.values()) and set(pol.get("policy_params") or {}) & set(PP_PARAMS + SHRINK_PARAMS + SPOTSERVE_PARAMS):
        out.append("policy:pp_params_without_pp_role")
    # detect_s applies to legacy roles only (arch §8.9)
    if all(rc.is_pp for rc in rcs.values()) and "detect_s" in (pol.get("policy_params") or {}):
        out.append("policy:detect_s_without_legacy_role")
    return out


def _pd_ok(p: RoleChoice, d: RoleChoice, ratio: str) -> bool:
    a, b = (int(x) for x in ratio.split(":"))
    return p.replicas * b == d.replicas * a


def _id_table(table: dict, roles: Dict[str, RoleChoice], results: Optional[Dict[str, RoleResult]] = None) -> dict:
    """The table a candidate id hashes, matching Rust `spotlab::driver::build::manifest::candidate_id`:
    `[candidate]` (without `policy_params`), plus `spec = {role: "<method>-<nextn>"}` for any
    speculating role, wrapped as `{"candidate": cand, "policy": {..., "name": policy}}` when
    `policy_params` is present (run.v2 `[policy]`).

    Configured PP roles (P > 1) add their run config `[roles.<role>.pp]` table (layout inputs and
    `expect`, field names as written) as `"roles": {role: {"pp": table}}` beside `"candidate"`
    (wrapping `cand` when there is no `[policy]`), so a layout input that leaves `kv_blocks`
    unchanged (tied embeddings, workspace, HBM) still changes the id. Legacy and PP1 ids are
    unchanged."""
    cand = {k: v for k, v in table.items() if k != "policy_params"}
    spec = {r: rc.spec for r, rc in roles.items() if rc.spec != "off"}
    if spec:
        cand["spec"] = spec
    shrink = table.get("policy") in NARROWER_LAYOUT_POLICIES
    pp = {r: {"pp": results[r].pp.run_table(shrink)} for r, rc in roles.items()
          if rc.is_pp and results is not None and r in results and results[r].pp is not None}
    if "policy_params" in table:
        out = {"candidate": cand, "policy": dict(table["policy_params"], name=table["policy"])}
    elif pp:
        out = {"candidate": cand}
    else:
        return cand
    if pp:
        out["roles"] = pp
    return out


def enumerate_candidates(spec: dict, ctx: Context, *, shapes: Optional[List[S3.Shape]] = None,
                         sizing: Optional[dict] = None) -> List[Candidate]:
    if spec.get("_v3"):
        out = enumerate_v3(spec, ctx, shapes if shapes is not None else shape_table(spec, ctx)[0], sizing)
        assert_candidate_identity(out)
        return out
    search = spec["search"]
    family = ctx.model_entry.get("family", "dense")
    if "aggregated" in search:
        if "prefill" in search or "decode" in search:
            raise PlanError("[search]: either aggregated or prefill+decode, not both")
        role_sets = [("aggregated",)]
    elif "prefill" in search and "decode" in search:
        role_sets = [("prefill", "decode")]
    else:
        raise PlanError("[search] needs [search.aggregated] or [search.prefill] + [search.decode]")
    out: List[Candidate] = []
    cache: Dict[RoleChoice, RoleResult] = {}

    def res(rc):
        if rc not in cache:
            cache[rc] = check_role(rc, ctx)
        return cache[rc]

    for roles in role_sets:
        policies = _policy_tables(search, list(roles), availability=_availability_configured(spec))
        if roles == ("aggregated",):
            for rc in _role_choices("aggregated", search["aggregated"], family):
                for pol in policies:
                    r = res(rc)
                    table = dict(pol, aggregated=rc.table())
                    out.append(Candidate(id_of(_id_table(table, {"aggregated": rc})), table, {"aggregated": rc}, {"aggregated": r}, r.ok,
                                         [f"aggregated:{x}" for x in r.reasons]))
        else:
            ratios = _as_list(search.get("pd_ratio", [])) or [None]
            ps = _role_choices("prefill", search["prefill"], family)
            ds = _role_choices("decode", search["decode"], family)
            for ratio in ratios:
                for p, d in itertools.product(ps, ds):
                    if ratio is not None and not _pd_ok(p, d, ratio):
                        continue
                    rp, rd = res(p), res(d)
                    reasons = [f"prefill:{x}" for x in rp.reasons] + [f"decode:{x}" for x in rd.reasons]
                    reasons += check_pair(p, d, rp, rd)
                    for pol in policies:
                        table = dict(pol, prefill=p.table(), decode=d.table())
                        if ratio is not None:
                            table["pd_ratio"] = ratio
                        out.append(Candidate(id_of(_id_table(table, {"prefill": p, "decode": d})), table,
                                             {"prefill": p, "decode": d},
                                             {"prefill": rp, "decode": rd}, not reasons, reasons))
    out.sort(key=lambda c: c.key)
    return out


def _availability_configured(spec: dict) -> bool:
    env = spec.get("environment", {})
    return bool((env.get("unavailable") or {}).get("params") or (spec.get("outputs") or {}).get("fleet_mix"))


def _policy_index(spec: dict) -> Dict[str, int]:
    roles = [r for r in S3.ROLES if r in spec["search"]]
    return {S3.policy_label(t): i for i, t in enumerate(_policy_tables(spec["search"], roles, availability=_availability_configured(spec)))}


def shape_table(spec: dict, ctx: Context) -> Tuple[List[S3.Shape], List[str]]:
    """Every shape of the v3 search space, checked once, with exact dominance applied."""
    variants = S3.variant_names(spec, ctx.model_entry)
    profiles = S3.as_list(spec["search"].get("concurrency", [VLLM_DEFAULT]))
    shapes = S3.enumerate_shapes(spec, ctx, variants, profiles)
    roles = [r for r in S3.ROLES if r in spec["search"]]
    if any(s.rc.is_pp for s in shapes) and not any(
            t["policy"] in PP_POLICIES for t in _policy_tables(spec["search"], roles, availability=_availability_configured(spec))):
        raise PlanError(f"PP shapes need a PP-capable policy in the spec ({list(PP_POLICIES)})")
    provider = read_provider(ctx.provider_path or ctx.root / spec["provider"])
    reason = legacy_ineligibility(spec, provider)
    if reason is None and not S3.equal_hazard_ratio(spec):
        reason = "per-type hazard ratios differ"
    if reason is not None:
        logging.getLogger(__name__).warning("dominance_disabled: %s", reason)
        return shapes, []
    return shapes, S3.apply_dominance(shapes, spec, ctx.types)


def _realized_spot_fraction(sh: S3.Shape, replicas: int, sf: float) -> float:
    """An explicit-replica role's declared spot fraction as realized in whole instances (the
    headroom branch's rule): 0.5 of a one-instance role is all-spot, so it is labeled 1.0 and
    planned once. Infeasible shapes, and fleets with no whole instance, keep the declared value."""
    layout = getattr(sh.result, "layout", None) if sh.result.ok else None
    n = layout.instances_for_replicas(int(replicas)) if layout is not None else 0
    return S3.spot_fraction_of(layout.spot_instances(n, float(sf)), n) if n > 0 else float(sf)


def _v3_role_choice(sh: S3.Shape, replicas: int, sf: float, standby: int) -> RoleChoice:
    r = sh.rc
    return RoleChoice(r.role, r.instance_type, r.tp, r.ep, r.pp, int(replicas), float(sf), int(standby),
                      r.dp_attention, r.variant, r.scheduler_profile, r.spec, r.multi_instance)


def market_mix_choices(role, config):
    """One explicit slot mix or a list of alternative mixes."""
    if "market_mix" not in config:
        return [None]
    if {"spot_fraction", "standby", "standby_market", "on_demand_base"} & config.keys():
        raise PlanError(f"search.{role}: market_mix conflicts with legacy market axes")
    raw = config["market_mix"]
    choices = []
    if not isinstance(raw, list) or not raw:
        raise PlanError(f"search.{role}.market_mix requires a list of slot entries")
    for mix in raw if isinstance(raw[0], list) else [raw]:
        entries = {}
        for entry in mix:
            if not isinstance(entry, dict) or set(entry) - {"slot", "market", "count", "reservation"}:
                raise PlanError(f"search.{role}.market_mix: invalid entry {entry!r}")
            slot, market, count = (entry.get(key) for key in ("slot", "market", "count"))
            if market not in ("spot", "on_demand") or "reservation" in entry:
                raise PlanError(f"search.{role}.market_mix: market {market!r} requires reservation runtime support")
            if slot not in ("active", "standby") or type(count) is not int or not 0 <= count < 2**32:
                raise PlanError(f"search.{role}.market_mix: invalid entry {entry!r}")
            if (slot, market) in entries:
                raise PlanError(f"search.{role}.market_mix: duplicate {slot}/{market}")
            entries[slot, market] = count
        choices.append(MarketCounts(dict(sorted(entries.items()))))
    return choices


def enumerate_v3(spec: dict, ctx: Context, shapes: List[S3.Shape], sizing: Optional[dict]) -> List[Candidate]:
    """experiment.v3 candidates (search-v3 §3.3–§3.5, §3.7). Roles with `replicas` lists expand as
    in v2 (over v3 shapes); fleet.mode = "headroom" takes the fleet sizes from ``sizing``."""
    search = spec["search"]
    entry = ctx.model_entry
    roles = [r for r in S3.ROLES if r in search]
    if "aggregated" in search and ("prefill" in search or "decode" in search):
        raise PlanError("[search]: either aggregated or prefill+decode, not both")
    if roles not in (["aggregated"], ["prefill", "decode"]):
        raise PlanError("[search] needs [search.aggregated] or [search.prefill] + [search.decode]")
    policies = _policy_tables(search, roles, availability=_availability_configured(spec))
    headroom = S3.fleet_mode(search, roles[0]) == "headroom"
    mixes = {r: market_mix_choices(r, search[r]) for r in roles}
    if headroom and any(m != [None] for m in mixes.values()):
        raise PlanError("search.market_mix requires fixed replica counts")
    if headroom and sizing is None:
        raise PlanError("fleet.mode = 'headroom': plan --stage main needs --sizing sizing.json "
                        "(run `plan --stage shapes` then `size` first)")
    cache: Dict[RoleChoice, RoleResult] = {}

    def res(rc):
        if rc not in cache:
            cache[rc] = check_role(rc, ctx)
        return cache[rc]

    by_role = {r: [s for s in shapes if s.role == r] for r in roles}
    out: List[Candidate] = []

    def make(rcs: Dict[str, RoleChoice], shs: Dict[str, S3.Shape], ratio: Optional[str], scope: str, extra: dict):
        for values in itertools.product(*(mixes[r] for r in rcs)):
            explicit = {r: mix for r, mix in zip(rcs, values) if mix is not None}
            resolved = dict(rcs)
            for r, markets in explicit.items():
                rc = rcs[r]
                active = markets.total("active")
                layout = res(rc).layout
                packed = layout.markets.total("active") if layout and layout.markets else None
                if packed is not None and active != packed:
                    raise PlanError(f"search.{r}.market_mix: {active} active instances, expected {packed}")
                resolved[r] = replace(rc, spot_fraction=markets.count("active", "spot") / max(active, 1),
                                      standby=markets.total("standby"))
            append_candidates(resolved, shs, ratio, scope, extra, explicit)

    def append_candidates(rcs, shs, ratio, scope, extra, explicit):
        rr = {r: res(rc) for r, rc in rcs.items()}
        for r, markets in explicit.items():
            layout = rr[r].layout
            if layout and layout.markets:
                layout = replace(layout, markets=markets)
            rr[r] = replace(rr[r], layout=layout,
                            derived=dict(rr[r].derived, spot_standby=markets.count("standby", "spot")))
        reasons = [f"{r}:{x}" for r, x2 in rr.items() for x in x2.reasons]
        reasons += [f"{r}:dominated_by:{sh.dominated_by}" for r, sh in shs.items() if sh.dominated_by]
        if ratio is not None:
            reasons += check_pair(rcs["prefill"], rcs["decode"], rr["prefill"], rr["decode"])
        reasons += [f"{r}:pp_market_mix_not_whole_groups" for r, markets in explicit.items()
                    if rcs[r].is_pp and not markets.whole_groups(rcs[r].pp)]
        first = next(iter(rcs.values()))
        cx = S3.candidate_extra(first.variant, first.scheduler_profile, entry)
        ex = {"variant": first.variant, "scheduler_profile": first.scheduler_profile or VLLM_DEFAULT,
              **{f"{r}_shape_key": sh.key for r, sh in shs.items()}, **extra}
        for pol in policies:
            pr = pp_policy_reasons(pol, rcs, rr)
            table = dict(pol, **cx)
            for r, rc in rcs.items():
                table[r] = rc.table()
                if r in explicit:
                    table[r].pop("spot_fraction")
                    table[r].pop("standby")
                    table[r]["market_mix"] = explicit[r].table()
            if ratio is not None:
                table["pd_ratio"] = ratio
            sc = scope
            out.append(Candidate(id_of(_id_table(table, rcs, rr)), table, dict(rcs), dict(rr), not (reasons or pr),
                                 list(reasons) + pr, sc, dict(ex)))

    if not headroom:
        if roles == ["aggregated"]:
            s = search["aggregated"]
            seen = set()
            for sh in by_role["aggregated"]:
                for rep, sf, sb in itertools.product(S3.as_list(s["replicas"]), S3.as_list(s.get("spot_fraction", [0.0])),
                                                     S3.as_list(s.get("standby", [0]))):
                    sf = _realized_spot_fraction(sh, rep, sf)
                    if (sh.key, rep, sf, sb) in seen:  # e.g. 0.5 of one instance == 1.0
                        continue
                    seen.add((sh.key, rep, sf, sb))
                    make({"aggregated": _v3_role_choice(sh, rep, sf, sb)}, {"aggregated": sh}, None, "all", {})
        else:
            coupling = search.get("spot_fraction_coupling", "same")
            seen = set()
            for ratio in (S3.as_list(search.get("pd_ratio", [])) or [None]):
                for p, d in itertools.product(by_role["prefill"], by_role["decode"]):
                    if not S3.pair_allowed(spec, p, d):
                        continue
                    ps, ds = search["prefill"], search["decode"]
                    for rp, sfp, sbp, rd, sfd, sbd in itertools.product(
                            S3.as_list(ps["replicas"]), S3.as_list(ps.get("spot_fraction", [0.0])), S3.as_list(ps.get("standby", [0])),
                            S3.as_list(ds["replicas"]), S3.as_list(ds.get("spot_fraction", [0.0])), S3.as_list(ds.get("standby", [0]))):
                        # Coupled spot fractions (search-v3 §3.7, the default): both roles take the
                        # same declared fraction, as in the headroom branch below.
                        if coupling == "same" and sfp != sfd:
                            continue
                        sfp, sfd = _realized_spot_fraction(p, rp, sfp), _realized_spot_fraction(d, rd, sfd)
                        ident = (ratio, p.key, d.key, rp, sfp, sbp, rd, sfd, sbd)
                        if ident in seen:
                            continue
                        seen.add(ident)
                        pc, dc = _v3_role_choice(p, rp, sfp, sbp), _v3_role_choice(d, rd, sfd, sbd)
                        if ratio is not None and not _pd_ok(pc, dc, ratio):
                            continue
                        make({"prefill": pc, "decode": dc}, {"prefill": p, "decode": d}, ratio, "all", {})
        out.sort(key=lambda c: c.key)
        return out
    units = (sizing or {}).get("units") or {}
    if roles == ["aggregated"]:
        s = search["aggregated"]
        fl = s["fleet"]
        heads = S3.as_list(fl.get("headroom", ["+0", "+1", "+2"]))
        for sh in by_role["aggregated"]:
            if not sh.feasible:
                continue
            u = units.get(sh.key)
            if u is None:
                raise PlanError(f"sizing.json has no entry for shape {sh.key} (re-run `size`)")
            if u.get("status") == "unresolved":
                raise PlanError(f"sizing.json: shape {sh.key} is unresolved (probe execution errors: "
                                f"{u.get('unresolved_slos')}); re-run `size --retry-errors` or fix the probes")
            if u.get("status") != "ok":
                continue
            n_min = {k: int(v) for k, v in u["n_min"].items()}
            layout = sh.result.layout
            # Sizes are allocation units (instances, or PP groups of w = P instances; pp.md §7).
            w = layout.instances_per_replica
            max_units = int(s["max_instances"]) // w
            for sc in S3.fleet_grid(n_min, heads, max_units):
                n_inst = sc.n * w
                for spot in S3.role_spot_counts(layout, n_inst, [v * w for v in n_min.values()],
                                                S3.as_list(s.get("spot_fraction", [0.0])),
                                                S3.as_list(s.get("on_demand_base", []))):
                    for sb in S3.as_list(s.get("standby", [0])):
                        rc = _v3_role_choice(sh, layout.replicas_for_instances(n_inst),
                                             S3.spot_fraction_of(spot, n_inst), sb)
                        ex = {"unit_key": sh.key, "fleet_n": sc.n, "headroom_labels": ";".join(sc.labels),
                              "aggregated_spot_count": spot,
                              "n_min_at_max": any(v == max_units for v in n_min.values()),
                              **{f"n_min_{k}": v for k, v in sorted(n_min.items())}}
                        make({"aggregated": rc}, {"aggregated": sh}, None, "headline" if sc.headline_only else "all", ex)
    else:
        ps, ds = search["prefill"], search["decode"]
        fl = ps.get("fleet") or ds.get("fleet")
        heads = S3.as_list(fl.get("headroom", ["+0", "+1", "+2"]))
        coupling = search.get("spot_fraction_coupling", "same")
        for ratio in S3.as_list(search.get("pd_ratio", [])):
            for p, d in itertools.product(by_role["prefill"], by_role["decode"]):
                if not (p.feasible and d.feasible and S3.pair_allowed(spec, p, d)):
                    continue
                if p.result.derived.get("block_size") != d.result.derived.get("block_size"):
                    continue
                uk = S3.unit_key_pd(p, d, ratio)
                u = units.get(uk)
                if u is None:
                    raise PlanError(f"sizing.json has no entry for P/D unit {uk} (re-run `size`)")
                if u.get("status") == "unresolved":
                    raise PlanError(f"sizing.json: P/D unit {uk} is unresolved (probe execution errors: "
                                    f"{u.get('unresolved_slos')}); re-run `size --retry-errors` or fix the probes")
                if u.get("status") != "ok":
                    continue
                k_min = {k: int(v) for k, v in u["n_min"].items()}
                lp, ld = p.result.layout, d.result.layout
                inc_p, inc_d = S3.pd_increment(lp, ld, ratio)
                for sc in S3.fleet_grid(k_min, heads, 10 ** 9):
                    n_p, n_d = sc.n * inc_p, sc.n * inc_d
                    if n_p > int(ps["max_instances"]) or n_d > int(ds["max_instances"]):
                        continue
                    min_p = [km * inc_p for km in k_min.values()]
                    min_d = [km * inc_d for km in k_min.values()]
                    sfp, sfd = S3.as_list(ps.get("spot_fraction", [0.0])), S3.as_list(ds.get("spot_fraction", [0.0]))
                    odp, odd = S3.as_list(ps.get("on_demand_base", [])), S3.as_list(ds.get("on_demand_base", []))
                    if coupling == "same":
                        pairs = {(lp.spot_instances(n_p, f), ld.spot_instances(n_d, f)) for f in sfp}
                        if "n_min" in odp or "n_min" in odd:
                            pairs |= {(n_p - mp, n_d - md) for mp, md in zip(min_p, min_d) if mp <= n_p and md <= n_d}
                        spot_pairs = sorted(pairs)
                    else:
                        spot_pairs = list(itertools.product(S3.role_spot_counts(lp, n_p, min_p, sfp, odp),
                                                            S3.role_spot_counts(ld, n_d, min_d, sfd, odd)))
                    for (sp, sd), sbp, sbd in itertools.product(spot_pairs, S3.as_list(ps.get("standby", [0])),
                                                                S3.as_list(ds.get("standby", [0]))):
                        pc = _v3_role_choice(p, lp.replicas_for_instances(n_p), S3.spot_fraction_of(sp, n_p), sbp)
                        dc = _v3_role_choice(d, ld.replicas_for_instances(n_d), S3.spot_fraction_of(sd, n_d), sbd)
                        ex = {"unit_key": uk, "fleet_n": sc.n, "headroom_labels": ";".join(sc.labels),
                              "prefill_spot_count": sp, "decode_spot_count": sd,
                              **{f"n_min_{k}": v for k, v in sorted(k_min.items())}}
                        make({"prefill": pc, "decode": dc}, {"prefill": p, "decode": d}, ratio,
                             "headline" if sc.headline_only else "all", ex)
    out.sort(key=lambda c: c.key)
    return out


def _engine_signature(c: Candidate) -> str:
    """Everything of a candidate's run configs outside [environment]/[lifecycle]/[network]/seeds
    that the planner derives from it (model TOML, scheduler limits, KV capacity, hardware, AISim
    spec)."""
    eng = {}
    for r, rc in c.roles.items():
        d = c.results[r].derived
        eng[r] = {"variant": rc.variant, "profile": rc.scheduler_profile,
                  **{k: d.get(k) for k in ("max_num_seqs", "max_num_batched_tokens", "kv_blocks", "il_hardware",
                                           "spec_sha") if d.get(k) is not None}}
        if rc.is_pp and c.results[r].pp is not None:  # PP identity: the resolved layout (pp.md §7)
            eng[r]["pp_layout"] = c.results[r].pp.signature()
    return canonical_json({"table": c.table, "engine": eng})


def assert_candidate_identity(cands: List[Candidate]) -> None:
    """search-v3 §3.0 invariant: candidates whose run configs differ outside
    [environment]/[lifecycle]/[network]/seeds have different candidate keys. Refuses to plan
    otherwise (variants would silently merge in argmin_J, per-rep pooling and dedup)."""
    seen: Dict[str, str] = {}
    for c in cands:
        sig = _engine_signature(c)
        if seen.setdefault(c.key, sig) != sig:
            raise PlanError(f"candidate identity collision: {c.key} names two different engine configs "
                            "(variant / scheduler_profile missing from [candidate]?)")


def build_context(spec: dict, opts: Options) -> Context:
    reg = C.load_registry()
    if spec["model"] not in reg["models"]:
        raise PlanError(f"model {spec['model']!r} not in tools/planner/registry.toml")
    entry = reg["models"][spec["model"]]
    provider_path = resolve(opts, spec["provider"])
    types = C.load_provider(provider_path)
    il = C.load_il_model(resolve(opts, entry["il_toml"]))
    cov_paths = opts.coverage
    pp_paths = opts.pp_coverage
    if cov_paths is None:
        base = opts.data_root / "data" / "coverage"
        cov_paths = [base / "coverage.json", base / "long_context.json"]
        if pp_paths is None:
            pp_paths = [base / "pp_coverage.json"]
    tuples = C.load_coverage(cov_paths)
    cov = C.CoverageIndex(tuples) if tuples else None
    # A separate index: PP-stage rows share the PP1 key of legacy no-fit rows and must never
    # enter the legacy lookup (docs/schemas.md §4 "PP-stage coverage").
    pp_tuples = C.load_coverage(pp_paths or [])
    pp_cov = C.CoverageIndex(pp_tuples) if pp_tuples else None
    wl = C.workload_stats(str(resolve(opts, spec["workload"]["file"])))
    draft_cfg = None
    if entry.get("eagle3_draft_config"):
        p = Path(entry["eagle3_draft_config"])
        p = p if p.is_absolute() else opts.data_root / p
        draft_cfg = json.loads(p.read_text()) if p.exists() else None
    ctx = Context(opts.root, types, il, entry, cov, spec["timing"], wl, reg, il_hardware_mode=opts.il_hardware,
                  speculation=dict(spec.get("speculation") or {}), eagle3_draft_config=draft_cfg,
                  provider_path=provider_path, pp_coverage=pp_cov)
    if spec.get("_v3"):
        ctx.v3 = True
        if entry.get("variants"):
            try:
                ctx.variants = S3.load_variants(entry, lambda p: resolve(opts, p))
                S3.variant_names(spec, entry)
            except S3.SpecError as e:
                raise PlanError(str(e)) from e
            dv = entry.get("default_variant")
            if dv:
                ctx.model = ctx.variants[dv].model
        elif "variant" in spec["search"]:
            raise PlanError(f"[search].variant: model {spec['model']!r} has no registry variants")
    return ctx
