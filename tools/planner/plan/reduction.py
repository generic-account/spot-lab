"""Candidate reduction: on-demand dedup, reduction rules, failure-free re-billing groups."""

from __future__ import annotations

import copy
import json
import math
from typing import Dict, List, Tuple

from .. import search3 as S3
from ..ids import canonical_json
from .common import MIGRATION_PARAMS, OPF_PARAMS, PlanError, _as_list
from .candidates import Candidate, _policies, _policy_index, _replace_ats


def _inf_word(v):
    """Infinity travels as "inf" in candidate tables; a TOML ``inf`` float compares equal to it."""
    return "inf" if isinstance(v, float) and math.isinf(v) and v > 0 else v


def role_spec(c: Candidate) -> Dict[str, str]:
    """Per-role speculation of a candidate (roles that speculate only; {} when none does). It is
    not in ``c.table`` (it becomes [roles.<role>.spec]), so fleet identities must add it."""
    return {r: rc.spec for r, rc in c.roles.items() if rc.spec != "off"}


def _label_gap(c: Candidate) -> float:
    """Distance between a candidate's spot_fraction labels and its realized active spot shares."""
    gap = 0.0
    for name, res in c.results.items():
        role = c.table.get(name) or {}
        markets = res.layout.markets if res.layout else None
        if "spot_fraction" not in role or markets is None or not markets.total("active"):
            continue
        gap += abs(float(role["spot_fraction"]) - markets.count("active", "spot") / markets.total("active"))
    return gap


def dedup_on_demand(cands: List[Candidate], drop_opf_without_standby: bool = False,
                    dedup_realized_spot: bool = False) -> Tuple[List[Candidate], List[str]]:
    """Spot-free candidates (no spot instances, no spot standby) behave identically under every
    recovery policy: keep the first policy table (candidate key order) per fleet, preferring a
    non-oracle one (an ``oracle_*`` policy is a reference line, never selectable, so it must not be
    the only row standing in for the fleet).

    With ``dedup_realized_spot`` ([search]._dedup_realized_spot), spot candidates whose
    ``spot_fraction`` labels round to the same realized market mix (e.g. 0.5 and 1.0 on a
    one-instance fleet) run the same simulation: keep the one whose label is closest to the
    realized spot share and log the others as ``spot_fraction_duplicate``."""
    keep, seen, seen_spot, log = [], {}, {}, []
    order = lambda c: (str(c.table.get("policy", "")).startswith("oracle_"), _label_gap(c), c.key)
    for c in sorted(cands, key=order):
        sb = sum(int(rc.standby) for rc in c.roles.values())
        spot_active = sum(int(r.derived.get("spot_instances", 0)) for r in c.results.values())
        # Standby is promoted only by overprovision_fallback, and only when spot actives can be
        # noticed: elsewhere it is billed and never used (spotlab/src/policy/mod.rs).
        if sb > 0 and (c.table["policy"] != "overprovision_fallback" or spot_active == 0):
            log.append(f"standby_unused: {c.key} ({c.table['policy']}, standby {sb}, spot actives {spot_active})")
            continue
        if drop_opf_without_standby and sb == 0 and spot_active > 0 and c.table["policy"] == "overprovision_fallback":
            # Without standby and with spot always available, OPF launches a spot replacement at
            # the kill: identical to drain at the kill.
            log.append(f"opf_without_standby: {c.key}")
            continue
        realized = dedup_realized_spot and all(r.layout is not None and r.layout.markets is not None
                                               for r in c.results.values())
        if c.spot_fleet() == 0:
            # The fleet includes the engine identity (variant, scheduler profile: search-v3 §3.0).
            # With realized dedup, a nonzero label that rounds to 0 spot is the same fleet as 0.0.
            table = c.v3_table() if realized else c.table
            fleet = canonical_json({r: table[r] for r in ("aggregated", "prefill", "decode", "variant",
                                                           "scheduler_profile") if r in table}
                                   | {"pd_ratio": c.table.get("pd_ratio", ""), "spec": role_spec(c)})
            if fleet in seen:
                log.append(f"on_demand_duplicate: {c.key} ({c.table['policy']}"
                           f"{'@' + c.table['replace_at'] if c.table.get('replace_at') else ''})")
                if c.scope == "all":  # the kept table stands in for every cell the duplicate had
                    seen[fleet].scope = "all"
                continue
            seen[fleet] = c
        elif realized:
            # v3_table() replaces each role's spot_fraction label with its realized market mix.
            fleet = canonical_json(c.v3_table() | {"pd_ratio": c.table.get("pd_ratio", ""), "spec": role_spec(c)})
            if fleet in seen_spot:
                log.append(f"spot_fraction_duplicate: {c.key} (same realized fleet as {seen_spot[fleet].key})")
                if c.scope == "all":
                    seen_spot[fleet].scope = "all"
                continue
            seen_spot[fleet] = c
        keep.append(c)
    order = {c.key: i for i, c in enumerate(cands)}
    return sorted(keep, key=lambda c: order[c.key]), log


def apply_reduction(cands: List[Candidate], spec: dict, rules: List[dict]) -> Tuple[List[Candidate], List[str]]:
    """Structured budget reduction rules (schemas §5 [budget].reduction_rules), in order."""
    log = []
    keep = list(cands)
    headroom = any(S3.fleet_mode(spec["search"], r) for r in S3.ROLES if r in spec["search"])
    for rule in rules:
        before = len(keep)
        n_scoped = None
        if "fix_policies" in rule:
            # Cell-scoped static policy reduction (search-v3 §3.10 lever 2): other policy tables
            # run at headline cells only.
            S3._check_fix_policies(rule, "reduction rule")
            allowed = rule["fix_policies"]
            out = []
            for c in keep:
                if not any(S3.policy_matches(e, c.table) for e in allowed) and c.scope != "headline":
                    c = copy.copy(c)
                    c.scope = "headline"
                out.append(c)
            n_scoped = sum(1 for c in out if c.scope == "headline")
            keep = out
        elif "drop_types" in rule:
            bad = set(S3.as_list(rule["drop_types"]))
            keep = [c for c in keep if not any(rc.instance_type in bad for rc in c.roles.values())]
        elif "fix" in rule and rule["fix"] == "variant":
            keep = [c for c in keep if c.variant == rule["value"]]
        elif "keep_first" in rule and rule["keep_first"] == "headroom":
            roles = [r for r in S3.ROLES if r in spec["search"]]
            fl = next((spec["search"][r].get("fleet") for r in roles if spec["search"][r].get("fleet")), None)
            if fl is None:
                raise PlanError("reduction rule keep_first = 'headroom' needs fleet.mode = 'headroom'")
            allowed = set(S3.as_list(fl.get("headroom", ["+0", "+1", "+2"]))[:int(rule["n"])])
            keep = [c for c in keep if any(l.split(":", 1)[1] in allowed
                                           for l in str(c.extra.get("headroom_labels", "")).split(";") if l)]
        elif "fix" in rule:
            f, v = rule["fix"], _inf_word(rule["value"])

            def match(c: Candidate) -> bool:
                if f in ("policy", "pd_ratio", "replace_at"):
                    return f not in c.table or c.table.get(f) == v
                if f in MIGRATION_PARAMS + OPF_PARAMS:
                    pp = c.table.get("policy_params") or {}
                    return f not in pp or _inf_word(pp[f]) == v
                vals = [rc.table().get(f) for rc in c.roles.values()]
                return all(x == v for x in vals if x is not None)

            keep = [c for c in keep if match(c)]
        elif "keep_first" in rule:
            lst, n = rule["keep_first"], int(rule["n"])
            if lst == "replicas" and headroom:
                raise PlanError("reduction rule keep_first = 'replicas' is invalid with fleet.mode = 'headroom'")
            field_of = {"instance_types": "instance_type", "tp": "tp", "replicas": "replicas",
                        "spot_fraction": "spot_fraction", "standby": "standby", "ep": "ep",
                        "dp_attention": "dp_attention"}
            if lst == "policy":
                roles = [r for r in ("aggregated", "prefill", "decode") if r in spec["search"]]
                allowed = _policies(spec["search"], roles)[:n]
                keep = [c for c in keep if c.table["policy"] in allowed]
            elif lst == "replace_at":
                roles = [r for r in ("aggregated", "prefill", "decode") if r in spec["search"]]
                allowed = (_replace_ats(spec["search"], roles) or [])[:n]
                keep = [c for c in keep if "replace_at" not in c.table or c.table["replace_at"] in allowed]
            elif lst == "pd_ratio":
                allowed = _as_list(spec["search"].get("pd_ratio", []))[:n]
                keep = [c for c in keep if "pd_ratio" not in c.table or c.table["pd_ratio"] in allowed]
            else:
                fld = field_of.get(lst)
                if fld is None:
                    raise PlanError(f"reduction rule: unknown list {lst!r}")

                def ok(c: Candidate) -> bool:
                    for role, rc in c.roles.items():
                        if lst == "tp" and isinstance(spec["search"][role].get("tp"), dict):
                            allowed = S3.tp_list(spec["search"][role], rc.instance_type)[:n]
                        else:
                            allowed = _as_list(spec["search"][role].get(lst, []))[:n]
                        if getattr(rc, fld) not in allowed:
                            return False
                    return True

                keep = [c for c in keep if ok(c)]
        else:
            raise PlanError(f"unknown reduction rule {rule}")
        msg = f"{json.dumps(rule, sort_keys=True)}: {before} -> {len(keep)} candidates"
        if n_scoped is not None:
            msg += f" ({n_scoped} headline-only)"
        log.append(msg)
    return keep, log


def ff_rebill_groups(spec: dict, cands: List[Candidate]) -> Tuple[Dict[str, str], Dict[str, List[Candidate]]]:
    """Serving groups (search-v3 §3.10 lever 1): candidates equal up to policy, replace_at and
    spot fractions share one failure-free run. Representative: most spot instances, then the
    first policy table in spec order, then candidate key (sizing probes use the same rule).
    Returns (candidate key → representative key, representative key → other members)."""
    order = _policy_index(spec)
    groups: Dict[str, List[Candidate]] = {}
    for c in cands:
        groups.setdefault(S3.serving_key(c.table, role_spec(c)), []).append(c)
    rep_of: Dict[str, str] = {}
    sibs: Dict[str, List[Candidate]] = {}
    for g in groups.values():
        spot = lambda c: sum(int(r.derived.get("spot_instances", 0)) for r in c.results.values())
        r = min(g, key=lambda c: (-spot(c), order.get(S3.policy_label(c.table), 1 << 30), c.key))
        sibs[r.key] = sorted((c for c in g if c.key != r.key), key=lambda c: c.key)
        for c in g:
            rep_of[c.key] = r.key
    return rep_of, sibs
