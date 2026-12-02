"""Run planner: `experiment.v2` / `experiment.v3` (schemas §5, docs/design/search-v3.md) →
`candidates.parquet` + one `run.v2` TOML per run.

experiment.v3 (tools/planner/search3.py) adds engine variants, per-hardware vLLM scheduler
defaults, per-type TP, shape-level feasibility (`plan --stage shapes` → shapes.parquet), exact
dominance, headroom fleet sizing (`size` → sizing.json → `plan --stage main --sizing`), P/D
k-scaling, failure-free re-billing and cell-scoped policy reduction. A v2 spec plans as before.

Stages (arch §4.2 P4 + run planner):

1. **Enumerate** `[search.*]` per role (P/D: prefill × decode filtered by `pd_ratio`), apply
   static feasibility (`feasibility.py`), write `candidates.parquet` with rejection reasons.
2. **Cells**: cross product of the list-valued `[lifecycle]`, `[network]` and `[environment]`
   axes (+ robustness alternatives around `headline_cells`).
3. **t_end = "auto"**: per cell from the reference fleet (largest spot fleet among feasible
   candidates) and §6.3's thresholds.
4. **Runs**: candidates × cells × modes × reps (rep i < n_selection → selection, else held-out),
   keyed by `planner_key` = id of the canonical expanded config (idempotent: re-planning the
   same spec yields byte-identical outputs).

`rate = "calibrate"` is resolved by `calibrate.py` (it needs spotlab-run) and passed in here.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import tomli_w

from . import catalog as C
from . import defaults as DF
from . import search3 as S3
from . import speculation as SP
from .feasibility import KV_DERIVED, VLLM_DEFAULT, Context, RoleChoice, RoleResult, check_pair, check_role
from .ids import canonical_json, id_of, rep_seed, split_of

MODES = ("failure_free", "long_horizon", "event_conditioned")
DEFAULT_ZONE = "us-east-1a"
REPO = Path(__file__).resolve().parents[2]
REPLACE_AT = ("kill", "notice")
REPLACE_AT_POLICIES = ("drain", "replay", "migrate_all")  # policies with a replace_at choice (run.v2 [candidate])
# Decode-migration policies (IL patch 8, docs/design/migration.md §4) and their parameters, each a
# sweepable axis in [search] (or every role's table, like policy). A candidate of such a policy
# carries the chosen values as `policy_params`; run.v2 gets them as a [policy] table.
MIGRATION_POLICIES = ("migrate_all",)
MIGRATION_PARAMS = ("max_concurrent_migrations_per_source", "migration_mode", "migration_setup_s",
                    "safety_s", "p_finish")
MIGRATION_MODES = ("stop_and_copy", "two_phase")


class PlanError(Exception):
    pass


@dataclass
class Options:
    root: Path  # repo root (catalog/, providers/, spotlab/configs/)
    data_root: Path  # where data/ lives (gitignored; main checkout)
    out: Path
    zone: str = DEFAULT_ZONE
    coverage: Optional[List[Path]] = None  # default: <data_root>/data/coverage/{coverage,long_context}.json
    max_horizon_s: float = 30 * 86400.0  # cap for t_end auto; beyond → first-order only (§6.3/§6.4)
    first_order_window_s: float = 86400.0  # failure-free window for first-order-only cells
    timing_dir: Optional[Path] = None  # compiled AISim specs <sha>.bin (+ systems) → [engine].spec
    systems: Optional[Path] = None
    calibrated_rate: Optional[float] = None
    # Shape sweep paths: {"<path>": {"<value>": {pi_t, kappa, tau_t_s, sev_mean, sev_c, sev_t}}}.
    # experiment.v2 names a path ("B") but the repo defines no B → shape mapping (arch §12.3).
    shape_paths: Optional[dict] = None
    # [engine].hardware: "auto" (spotlab-run derives IL hardware from the provider catalog + GPU
    # spec) or "registry" (the registry's IL hardware name; gpus_per_node must match).
    il_hardware: str = "auto"
    # spotlab-refstats binary: when set, every (candidate fleet, hazard cell) of an
    # event-conditioned plan gets reference statistics (r_k for the first-order estimator, the
    # age-at-kill sample for the event arm's process.age_file). None = off (no age files).
    refstats_bin: Optional[Path] = None
    refstats_horizon_s: float = 365 * 86400.0
    # experiment.v3 staging (search-v3 §3.11): "shapes" writes shapes.parquet / shapes.json only;
    # "main" plans runs. `sizing` = sizing.json (spotlab.sizing.v1) for fleet.mode = "headroom";
    # `spotlab_bin` = the spotlab-run whose sha256 sizing.json must match.
    stage: str = "main"
    sizing: Optional[Path] = None
    spotlab_bin: Optional[Path] = None


# ------------------------------------------------------------------------------ spec
def load_spec(path: Path, root: Optional[Path] = None) -> dict:
    """Parses an experiment.v2 spec. A top-level ``defaults = "<toml>"`` (resolved against
    ``root``, the repo root, then the spec's directory) fills and resolves [lifecycle] and
    [network] from the lifecycle defaults (tools/planner/defaults.py); the parsed defaults
    document is kept as ``spec["_defaults_doc"]`` (``per_instance`` weight-source rates)."""
    spec = tomllib.loads(Path(path).read_text())
    if spec.get("schema") not in (S3.V2_SCHEMA, S3.V3_SCHEMA):
        raise PlanError(f"{path}: schema {spec.get('schema')!r} not in ('experiment.v2', 'experiment.v3')")
    try:
        spec["_v3"] = S3.check_spec(spec)
    except S3.SpecError as e:
        raise PlanError(f"{path}: {e}") from e
    if "defaults" in spec:
        dp = _find(spec["defaults"], [root, REPO, Path(path).resolve().parent])
        try:
            doc = DF.load(dp)
            spec = DF.apply(spec, doc)
        except (ValueError, OSError) as e:
            raise PlanError(f"defaults {spec['defaults']!r}: {e}") from e
        spec["_defaults_doc"] = doc
    for k in ("name", "model", "provider", "timing", "workload", "windows", "search", "runs"):
        if k not in spec:
            raise PlanError(f"{path}: missing [{k}]")
    modes = spec["runs"].get("modes", [])
    for m in modes:
        if m not in MODES:
            raise PlanError(f"unknown run mode {m!r}")
    failure = [m for m in modes if m != "failure_free"]
    if failure and "environment" not in spec:
        raise PlanError("[environment] is required unless modes = ['failure_free']")
    if failure and "long_horizon" in modes and "long_horizon" not in spec["runs"]:
        raise PlanError("[runs].long_horizon thresholds are required for long_horizon runs")
    if spec["search"].get("multi_instance", "none") != "none":
        raise PlanError("multi_instance != 'none' is DEFER (arch §8.8)")
    for k in ("requests", "flows", "sessions"):
        v = (spec["runs"].get("artifacts") or {}).get(k, "none")
        if v not in ("none", "full"):
            raise PlanError(f"artifacts.{k} = {v!r}: spotlab-run supports only 'none' | 'full'")
    return spec


def _find(p: str, bases) -> Path:
    q = Path(p)
    if q.is_absolute():
        return q
    for b in bases:
        if b is not None and (Path(b) / q).exists():
            return (Path(b) / q).resolve()
    return q


def spec_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def resolve(opts: Options, p: str) -> Path:
    q = Path(p)
    if q.is_absolute():
        return q
    for base in (opts.root, opts.data_root):
        if (base / q).exists():
            return (base / q).resolve()
    return (opts.root / q).resolve()


def _as_list(v):
    return list(v) if isinstance(v, list) else [v]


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

    def spot_fleet(self) -> int:
        """Spot instances incl. spot standby (standby_market defaults to spot)."""
        n = 0
        for role, res in self.results.items():
            n += int(res.derived.get("spot_instances", 0)) + int(res.derived.get("standby_instances", 0))
        return n

    def spot_types(self) -> List[str]:
        """Instance types with ≥ 1 spot (or standby) instance: one spot pool each."""
        out = set()
        for role, res in self.results.items():
            n = int(res.derived.get("spot_instances", 0)) + int(res.derived.get("standby_instances", 0))
            if n > 0 and role in self.roles:
                out.add(self.roles[role].instance_type)
        return sorted(out)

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


def _migration_axes(search: dict, roles: List[str]) -> Dict[str, list]:
    """Migration-policy parameter lists ([search] or every role's table, like policy); only the
    parameters the spec names (absent ones take run.v2's defaults)."""
    axes = {}
    for k in MIGRATION_PARAMS:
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
            if k == "max_concurrent_migrations_per_source":
                ok = v == "inf" or (isinstance(v, int) and not isinstance(v, bool) and v >= 1)
            elif k == "migration_mode":
                ok = v in MIGRATION_MODES
            elif k == "p_finish":
                ok = isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= v <= 1.0
            else:
                ok = isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0.0
            if not ok:
                raise PlanError(f"{k} {v!r}: invalid value")
        axes[k] = [float(v) if k in ("migration_setup_s", "safety_s", "p_finish") else v for v in vals]
    return axes


def _policy_tables(search: dict, roles: List[str]) -> List[dict]:
    """Candidate-level choices: policy × replace_at (replace_at only for drain / replay /
    migrate_all; absent from the table when the spec does not sweep it, so existing candidate ids
    are unchanged) × the migration-parameter axes (migration policies only, as `policy_params`)."""
    ras = _replace_ats(search, roles)
    axes = _migration_axes(search, roles)
    names = sorted(axes)
    out = []
    for pol in _policies(search, roles):
        base = [{"policy": pol}] if ras is None or pol not in REPLACE_AT_POLICIES else \
            [{"policy": pol, "replace_at": ra} for ra in ras]
        if pol not in MIGRATION_POLICIES or not names:
            out.extend(base)
            continue
        for t in base:
            for combo in itertools.product(*(axes[k] for k in names)):
                out.append(dict(t, policy_params=dict(zip(names, combo))))
    return out


def _pd_ok(p: RoleChoice, d: RoleChoice, ratio: str) -> bool:
    a, b = (int(x) for x in ratio.split(":"))
    return p.replicas * b == d.replicas * a


def _id_table(table: dict, roles: Dict[str, RoleChoice]) -> dict:
    """The table a candidate id hashes: `[candidate]`, plus the speculation of each role that
    speculates (absent when none does, so existing ids are unchanged)."""
    spec = {r: rc.spec for r, rc in roles.items() if rc.spec != "off"}
    return dict(table, spec=spec) if spec else table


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
        policies = _policy_tables(search, list(roles))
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


def _policy_index(spec: dict) -> Dict[str, int]:
    roles = [r for r in S3.ROLES if r in spec["search"]]
    return {S3.policy_label(t): i for i, t in enumerate(_policy_tables(spec["search"], roles))}


def shape_table(spec: dict, ctx: Context) -> Tuple[List[S3.Shape], List[str]]:
    """Every shape of the v3 search space, checked once, with exact dominance applied."""
    variants = S3.variant_names(spec, ctx.model_entry)
    profiles = S3.as_list(spec["search"].get("concurrency", [VLLM_DEFAULT]))
    shapes = S3.enumerate_shapes(spec, ctx, variants, profiles)
    log = S3.apply_dominance(shapes, spec, ctx.types)
    return shapes, log


def _v3_role_choice(sh: S3.Shape, replicas: int, sf: float, standby: int) -> RoleChoice:
    r = sh.rc
    return RoleChoice(r.role, r.instance_type, r.tp, r.ep, r.pp, int(replicas), float(sf), int(standby),
                      r.dp_attention, r.variant, r.scheduler_profile, r.spec)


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
    policies = _policy_tables(search, roles)
    headroom = S3.fleet_mode(search, roles[0]) == "headroom"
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
        rr = {r: res(rc) for r, rc in rcs.items()}
        reasons = [f"{r}:{x}" for r, x2 in rr.items() for x in x2.reasons]
        reasons += [f"{r}:dominated_by:{sh.dominated_by}" for r, sh in shs.items() if sh.dominated_by]
        if ratio is not None:
            reasons += check_pair(rcs["prefill"], rcs["decode"], rr["prefill"], rr["decode"])
        first = next(iter(rcs.values()))
        cx = S3.candidate_extra(first.variant, first.scheduler_profile, entry)
        ex = {"variant": first.variant, "scheduler_profile": first.scheduler_profile or VLLM_DEFAULT,
              **{f"{r}_shape_key": sh.key for r, sh in shs.items()}, **extra}
        for pol in policies:
            table = dict(pol, **cx)
            for r, rc in rcs.items():
                table[r] = rc.table()
            if ratio is not None:
                table["pd_ratio"] = ratio
            sc = scope
            out.append(Candidate(id_of(_id_table(table, rcs)), table, dict(rcs), dict(rr), not reasons,
                                 list(reasons), sc, dict(ex)))

    if not headroom:
        if roles == ["aggregated"]:
            s = search["aggregated"]
            for sh in by_role["aggregated"]:
                for rep, sf, sb in itertools.product(S3.as_list(s["replicas"]), S3.as_list(s.get("spot_fraction", [0.0])),
                                                     S3.as_list(s.get("standby", [0]))):
                    make({"aggregated": _v3_role_choice(sh, rep, sf, sb)}, {"aggregated": sh}, None, "all", {})
        else:
            for ratio in (S3.as_list(search.get("pd_ratio", [])) or [None]):
                for p, d in itertools.product(by_role["prefill"], by_role["decode"]):
                    if not S3.pair_allowed(spec, p, d):
                        continue
                    ps, ds = search["prefill"], search["decode"]
                    for rp, sfp, sbp, rd, sfd, sbd in itertools.product(
                            S3.as_list(ps["replicas"]), S3.as_list(ps.get("spot_fraction", [0.0])), S3.as_list(ps.get("standby", [0])),
                            S3.as_list(ds["replicas"]), S3.as_list(ds.get("spot_fraction", [0.0])), S3.as_list(ds.get("standby", [0]))):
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
            if u.get("status") != "ok":
                continue
            n_min = {k: int(v) for k, v in u["n_min"].items()}
            rpi = int(sh.result.derived["replicas_per_instance"])
            for sc in S3.fleet_grid(n_min, heads, int(s["max_instances"])):
                for spot in S3.spot_counts(sc.n, n_min.values(), S3.as_list(s.get("spot_fraction", [0.0])),
                                           S3.as_list(s.get("on_demand_base", []))):
                    for sb in S3.as_list(s.get("standby", [0])):
                        rc = _v3_role_choice(sh, sc.n * rpi, S3.spot_fraction_of(spot, sc.n), sb)
                        ex = {"unit_key": sh.key, "fleet_n": sc.n, "headroom_labels": ";".join(sc.labels),
                              "aggregated_spot_count": spot,
                              "n_min_at_max": any(v == int(s["max_instances"]) for v in n_min.values()),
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
                if u.get("status") != "ok":
                    continue
                k_min = {k: int(v) for k, v in u["n_min"].items()}
                rpi_p = int(p.result.derived["replicas_per_instance"])
                rpi_d = int(d.result.derived["replicas_per_instance"])
                a, b, up, ud = S3.pd_units(rpi_p, rpi_d, ratio)
                for sc in S3.fleet_grid(k_min, heads, 10 ** 9):
                    n_p, n_d = sc.n * a * up, sc.n * b * ud
                    if n_p > int(ps["max_instances"]) or n_d > int(ds["max_instances"]):
                        continue
                    min_p = [km * a * up for km in k_min.values()]
                    min_d = [km * b * ud for km in k_min.values()]
                    sfp, sfd = S3.as_list(ps.get("spot_fraction", [0.0])), S3.as_list(ds.get("spot_fraction", [0.0]))
                    odp, odd = S3.as_list(ps.get("on_demand_base", [])), S3.as_list(ds.get("on_demand_base", []))
                    if coupling == "same":
                        pairs = {(S3.realized_spot(n_p, f), S3.realized_spot(n_d, f)) for f in sfp}
                        if "n_min" in odp or "n_min" in odd:
                            pairs |= {(n_p - mp, n_d - md) for mp, md in zip(min_p, min_d) if mp <= n_p and md <= n_d}
                        spot_pairs = sorted(pairs)
                    else:
                        spot_pairs = list(itertools.product(S3.spot_counts(n_p, min_p, sfp, odp),
                                                            S3.spot_counts(n_d, min_d, sfd, odd)))
                    for (sp, sd), sbp, sbd in itertools.product(spot_pairs, S3.as_list(ps.get("standby", [0])),
                                                                S3.as_list(ds.get("standby", [0]))):
                        pc = _v3_role_choice(p, n_p * rpi_p, S3.spot_fraction_of(sp, n_p), sbp)
                        dc = _v3_role_choice(d, n_d * rpi_d, S3.spot_fraction_of(sd, n_d), sbd)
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


def dedup_on_demand(cands: List[Candidate], drop_opf_without_standby: bool = False) -> Tuple[List[Candidate], List[str]]:
    """Spot-free candidates (no spot instances, no spot standby) behave identically under every
    recovery policy: keep the first policy table (candidate key order) per fleet."""
    keep, seen, log = [], {}, []
    for c in sorted(cands, key=lambda c: c.key):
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
        if c.spot_fleet() == 0:
            # The fleet includes the engine identity (variant, scheduler profile: search-v3 §3.0).
            fleet = canonical_json({r: c.table[r] for r in ("aggregated", "prefill", "decode", "variant",
                                                             "scheduler_profile") if r in c.table}
                                   | {"pd_ratio": c.table.get("pd_ratio", "")})
            if fleet in seen:
                log.append(f"on_demand_duplicate: {c.key} ({c.table['policy']}"
                           f"{'@' + c.table['replace_at'] if c.table.get('replace_at') else ''})")
                if c.scope == "all":  # the kept table stands in for every cell the duplicate had
                    seen[fleet].scope = "all"
                continue
            seen[fleet] = c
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
            allowed = set(rule["fix_policies"])
            out = []
            for c in keep:
                if S3.policy_label(c.table) not in allowed and c.scope != "headline":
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
            f, v = rule["fix"], rule["value"]

            def match(c: Candidate) -> bool:
                if f in ("policy", "pd_ratio", "replace_at"):
                    return f not in c.table or c.table.get(f) == v
                if f in MIGRATION_PARAMS:
                    pp = c.table.get("policy_params") or {}
                    return f not in pp or pp[f] == v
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


# ------------------------------------------------------------------------------ cells
@dataclass
class Cell:
    lifecycle: dict
    network: dict
    environment: dict  # experiment-level scalars (incl. discount)
    provider: str  # provider file (absolute)
    axes: dict
    alt: str = ""  # robustness alternative label ("" = baseline)
    headline: str = ""  # key of the baseline headline cell (for alternatives and the cell itself)
    t_end_s: float = math.nan
    regime_cycles: float = math.nan
    expected_losses: float = math.nan
    burstiness_B: Optional[float] = None  # analytic B (arch §12.3), F2 burstiness axis
    first_order_only: bool = False
    base_provider: str = ""  # provider before robustness variants (failure-free runs use it)
    # Event arms carry a hazard-dependent age sample (refstats age_at_kill_s): pairs are then
    # per hazard cell instead of shared across cells with equal failure-free sections.
    ec_hazard: bool = False
    # Robustness alternatives: the baseline cell's environment for the failure-free sections.
    ff_environment: Optional[dict] = None

    def env_section(self) -> dict:
        """run.v2 [environment] for failure runs (process + all scalar axes)."""
        return copy.deepcopy(self.environment)

    def ff_env_section(self) -> dict:
        """Failure-free [environment]: no process; only keys valid for every process. A
        robustness alternative uses its baseline's (``ff_environment``): c_A is
        failure-agnostic, so it pairs with the baseline's failure-free runs (finding 4)."""
        e = self.ff_environment if self.ff_environment is not None else self.environment
        out = {"process": {"name": "none"}, "discount": float(e.get("discount", 0.6))}
        for k in ("victim", "availability", "notice", "availability_window_start"):
            if k in e:
                out[k] = copy.deepcopy(e[k])
        return out

    def ec_env_section(self, k: int, j: int, t0_s: float) -> dict:
        """Event arm of an event-conditioned pair: one injected k-victim shock at t0."""
        out = self.ff_env_section()
        out["process"] = {"name": "event_conditioned", "k": int(k), "j": int(j), "t0_s": float(t0_s)}
        return out

    def sections(self, ff: bool) -> dict:
        return {"environment": self.ff_env_section() if ff else self.env_section(), "lifecycle": self.lifecycle,
                "network": self.network, "provider": self.provider}

    @property
    def key(self) -> str:
        return id_of(self.sections(False))

    def ff_key(self, t_end: float) -> str:
        s = self.sections(True)
        s["provider"] = self.base_provider or self.provider
        s["t_end_s"] = float(t_end)
        return id_of(s)

    @property
    def ec_key(self) -> str:
        """Event-conditioned pairs do not depend on the hazard process (only the injected shock,
        victim mapping, notice, lifecycle, network, provider), so they are shared by every cell
        with the same failure-free sections; the estimator joins them via ``meta_ec_cell``.
        With reference statistics (``ec_hazard``) the event arm's victim ages depend on the
        hazard process, so the key covers the full failure sections."""
        s = self.sections(not self.ec_hazard)
        s["provider"] = self.base_provider or self.provider
        s["ec"] = True
        return id_of(s)

    @property
    def ec_base_key(self) -> str:
        """Cell key of base arms: hazard-free even with reference statistics (a base arm has no
        environment process, so it is shared by every hazard cell with the same failure-free
        sections; pair ids use this key and the estimator joins event arms to base arms by
        pair_id). Equals ``ec_key`` without reference statistics."""
        s = self.sections(True)
        s["provider"] = self.base_provider or self.provider
        s["ec"] = True
        return id_of(s)


def _axes(table: dict, prefix: str) -> Tuple[List[str], List[list]]:
    names, vals = [], []
    for k in sorted(table):
        v = table[k]
        if isinstance(v, list):
            names.append(f"{prefix}{k}")
            vals.append(v)
        elif isinstance(v, dict) and isinstance(v.get("values"), list):
            names.append(f"{prefix}{k}")
            vals.append(v["values"])
    return names, vals


def _set_axis(table: dict, key: str, v):
    cur = table.get(key)
    if isinstance(cur, dict) and "values" in cur:
        d = {kk: vv for kk, vv in cur.items() if kk != "values"}
        d["value"] = v
        table[key] = d
    else:
        table[key] = v


def _num(v):
    return float(v) if isinstance(v, int) and not isinstance(v, bool) else v


ENV_FLOAT_KEYS = {"h_per_instance_day", "rho", "discount"}
LIFECYCLE_FLOATS = {"pending_s", "boot_s", "init_s", "promotion_latency_s"}
NETWORK_FLOATS = {"deser_gbps", "transport_efficiency"}
PER_CLIENT_WORDS = ("catalog", "per_instance")  # "per_instance" is resolved per candidate (run_config)
AGGREGATE_WORDS = ("inf",)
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
    aggregate_gbps }`. The deprecated `weight_source_gbps = x` means per-client x with an
    unbounded aggregate; defaults: per_client "catalog", aggregate "inf". `handoff_protocol`
    (P/D hand-offs over the instance NICs) defaults to "auto" and may be a sweep axis."""
    n = dict(n)
    old = n.pop("weight_source_gbps", None)
    pc = n.pop("weight_source_per_client_gbps", None)
    ag = n.pop("weight_source_aggregate_gbps", None)
    ws = n.pop("weight_source", None)
    given = [x is not None for x in (old, ws)] + [pc is not None or ag is not None]
    if sum(given) > 1:
        raise PlanError("[network]: use weight_source_per_client_gbps / weight_source_aggregate_gbps "
                        "(or the run-form weight_source table), not the deprecated weight_source_gbps as well")
    if ws is not None:
        pc, ag = ws.get("per_client_gbps"), ws.get("aggregate_gbps")
    elif old is not None:
        pc, ag = old, "inf"
    n["weight_source"] = {"per_client_gbps": _rate("catalog" if pc is None else pc, PER_CLIENT_WORDS, "weight_source_per_client_gbps"),
                          "aggregate_gbps": _rate("inf" if ag is None else ag, AGGREGATE_WORDS, "weight_source_aggregate_gbps")}
    for k in NETWORK_FLOATS & set(n):
        n[k] = float(n[k])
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


def expand_cells(spec: dict, opts: Options) -> List[Cell]:
    lc = spec.get("lifecycle", {})
    nw = spec.get("network", {})
    env = copy.deepcopy(spec.get("environment", {}))
    if "process" in env and isinstance(env["process"], dict):
        env["process"] = {k: (str(resolve(opts, v)) if k in ("fit", "file") else v) for k, v in env["process"].items()}
    provider = str(resolve(opts, spec["provider"]))
    n_l, v_l = _axes(lc, "lifecycle.")
    n_n, v_n = _axes(nw, "network.")
    n_e, v_e = _axes(env, "environment.")
    names = n_l + n_n + n_e
    cells = []
    for combo in itertools.product(*(v_l + v_n + v_e)):
        l2, n2, e2 = copy.deepcopy(lc), copy.deepcopy(nw), copy.deepcopy(env)
        axes = {}
        for name, v in zip(names, combo):
            sect, k = name.split(".", 1)
            tgt = {"lifecycle": l2, "network": n2, "environment": e2}[sect]
            _set_axis(tgt, k, v)
            axes[name] = v
        for k in LIFECYCLE_FLOATS & set(l2):
            l2[k] = float(l2[k])
        n2 = network_section(n2)
        for k in ENV_FLOAT_KEYS & set(e2):
            e2[k] = _num(e2[k])
        if isinstance(e2.get("notice"), dict):
            e2["notice"] = {kk: float(vv) for kk, vv in e2["notice"].items()}
        e2.setdefault("discount", 0.6)
        _resolve_env(e2, opts)
        cells.append(Cell(l2, n2, e2, provider, axes, base_provider=provider))
    return cells


SHAPE_KEYS = {"pi_t", "kappa", "tau_t_s", "sev_mean", "sev_c", "sev_t"}


def _resolve_env(e: dict, opts: Options) -> None:
    """experiment.v2 [environment] (one cell) → run.v2 [environment] (spotlab_core::env keys)."""
    sh = e.get("shape")
    if isinstance(sh, dict) and not (set(sh) <= SHAPE_KEYS):
        v = sh.get("value")
        if isinstance(v, dict):
            e["shape"] = v
        elif "path" in sh and v is not None:
            table = ((opts.shape_paths or {}).get(sh["path"]) or {})
            key = repr(float(v)) if isinstance(v, (int, float)) else str(v)
            hit = table.get(key, table.get(str(v)))
            if hit is None:
                raise PlanError(f"shape path {sh['path']!r} value {v!r}: no resolved shape overrides "
                                f"(pass --shape-paths with a {{path: {{value: overrides}}}} table)")
            e["shape"] = dict(hit)
        else:
            raise PlanError(f"[environment].shape {sh!r}: expected overrides {sorted(SHAPE_KEYS)} or path/value")
        bad = set(e["shape"]) - SHAPE_KEYS
        if bad:
            raise PlanError(f"shape overrides: unknown keys {sorted(bad)}")
    ptr = e.get("per_type_hazard_ratio")
    if isinstance(ptr, dict) and ptr.get("mode", "equal") != "equal":
        ratios = ptr.get("ratios")
        if not isinstance(ratios, dict) or "h_per_instance_day" not in e:
            raise PlanError("per_type_hazard_ratio: non-'equal' modes need explicit ratios = { <type> = r } and h")
        h = float(e["h_per_instance_day"])
        hb = dict(e.get("h_by_pool") or {})
        for t, r in sorted(ratios.items()):
            hb[f"{t}|{opts.zone}|spot"] = h * float(r)
        e["h_by_pool"] = hb
        e["per_type_hazard_ratio"] = {"mode": "equal"}


def _matches(cell: Cell, selector: dict) -> bool:
    for k, v in selector.items():
        key = k if "." in k else f"environment.{k}"
        if cell.axes.get(key, cell.axes.get(k)) != v:
            return False
    return True


def robustness_cells(spec: dict, cells: List[Cell], opts: Options) -> List[Cell]:
    rob = spec.get("robustness") or {}
    heads = rob.get("headline_cells") or []
    alts = rob.get("alternatives") or {}
    out = []
    for sel in heads:
        for base in [c for c in cells if _matches(c, sel)]:
            base.headline = base.key
            for comp in sorted(alts):
                for v in alts[comp]:
                    c = copy.deepcopy(base)
                    c.ff_environment = copy.deepcopy(base.environment)
                    c.alt = f"{comp}={v}"
                    c.headline = base.key
                    e = c.environment
                    if comp in ("victim", "availability"):
                        e[comp] = v
                        if comp == "availability" and v == "always":  # windowed-only keys
                            for kk in ("unavailable", "launch", "availability_window_start"):
                                e.pop(kk, None)
                    elif comp == "rho":
                        e["rho"] = _num(v)
                    elif comp == "notice_lead_s":
                        n = dict(e.get("notice") or {"p_zero": 0.0})
                        n["lead_s"] = float(v)
                        e["notice"] = n
                    elif comp == "refund":
                        c.provider = str(provider_variant(Path(base.provider), v, opts.out))
                    else:
                        raise PlanError(f"robustness alternative {comp!r} not supported")
                    c.axes = dict(c.axes, **{f"robustness.{comp}": v})
                    out.append(c)
    return out


def provider_variant(base: Path, refund_kind: str, out_dir: Path) -> Path:
    """Copy of the provider TOML with `[billing].refund.kind` replaced (robustness: refund off)."""
    d = tomllib.loads(base.read_text())
    d["billing"]["refund"] = {"kind": refund_kind} if refund_kind == "none" else dict(d["billing"]["refund"], kind=refund_kind)
    p = out_dir / "providers" / f"{base.stem}.refund-{refund_kind}.toml"
    p.parent.mkdir(parents=True, exist_ok=True)
    data = tomli_w.dumps(d).encode()
    if not p.exists() or p.read_bytes() != data:
        p.write_bytes(data)
    return p.resolve()


# ------------------------------------------------------------------------------ t_end
def cell_model(cell: Cell):
    """The fitted regime model of a cell (fit + shape overrides at the cell's hazard), or None."""
    proc = cell.environment.get("process") or {}
    fit = proc.get("fit")
    if not fit or not Path(fit).exists():
        return None
    from tools.env.model import Model, Shape

    params = dict(json.loads(Path(fit).read_text())["params"])
    ov = cell.environment.get("shape") or {}
    for a, b in (("pi_t", "pi_T"), ("kappa", "kappa"), ("tau_t_s", "tau_T_s")):
        if a in ov:
            params[b] = float(ov[a])
    h = float(cell.environment.get("h_per_instance_day", 1.0))
    return Model(h, Shape.from_params(params))


def regime_cycle_s(cell: Cell) -> float:
    m = cell_model(cell)
    return m.mean_cycle_s() if m is not None else math.nan


B_N_REF = 16  # arch §12.3: reference fleet for the burstiness axis
B_WINDOW_S = 120.0


def burstiness_B(cell: Cell) -> Optional[float]:
    """Analytic burstiness B of the cell's environment (arch §12.3; None without a regime fit)."""
    m = cell_model(cell)
    if m is None or not (float(cell.environment.get("h_per_instance_day", 0.0) or 0.0) > 0):
        return None
    b = m.burstiness_B(B_N_REF, B_WINDOW_S)
    return float(b) if math.isfinite(b) else None


def resolve_t_end(spec: dict, cells: List[Cell], cands: List[Candidate], opts: Options) -> None:
    w = spec["windows"]
    t_warm = float(w.get("t_warm_s", 0.0))
    lh = (spec["runs"].get("long_horizon") or {})
    min_losses = float(lh.get("min_losses", 30))
    min_cycles = float(lh.get("min_regime_cycles", 20))
    if "n_ref_instances" in lh:  # experiment.v3: independent of sizing (search-v3 §3.5)
        n_ref = int(lh["n_ref_instances"])
    else:
        n_ref = max([c.spot_fleet() for c in cands if c.feasible] or [0])
    for cell in cells:
        h = float(cell.environment.get("h_per_instance_day", 0.0) or 0.0)
        cyc = regime_cycle_s(cell)
        if w.get("t_end_s") == "auto":
            need = []
            if h > 0 and n_ref > 0:
                need.append(min_losses * 86400.0 / (h * n_ref))
            if math.isfinite(cyc):
                need.append(min_cycles * cyc)
            if not need:
                raise PlanError("t_end_s = 'auto' needs a hazard and a spot fleet, or a regime fit")
            T = math.ceil(max(need) / 3600.0) * 3600.0
            if T > opts.max_horizon_s:
                cell.first_order_only = True
                T = opts.first_order_window_s
            cell.t_end_s = t_warm + T
        else:
            cell.t_end_s = float(w["t_end_s"])
        T = cell.t_end_s - t_warm
        cell.expected_losses = h * n_ref * T / 86400.0
        cell.regime_cycles = T / cyc if math.isfinite(cyc) and cyc > 0 else math.nan
        cell.burstiness_B = burstiness_B(cell)


def refund_horizon_s(provider: Path) -> float:
    r = (tomllib.loads(Path(provider).read_text()).get("billing") or {}).get("refund") or {}
    return float(r.get("horizon_s", 0.0)) if r.get("kind", "none") != "none" else 0.0


def notice_lead_s(cfg: dict) -> float:
    n = (cfg.get("environment") or {}).get("notice")
    if isinstance(n, dict) and "lead_s" in n:
        return float(n["lead_s"])
    return float((tomllib.loads(Path(cfg["provider"]).read_text()).get("notice") or {}).get("lead_s", 0.0))


# run.v2 defaults (spotlab/src/driver/config.rs) for keys a cell may omit.
RUN_LIFECYCLE_DEFAULTS = {"pending_s": 0.0, "boot_s": 120.0, "init_s": 90.0}
RUN_DESER_GBPS = 40.0


def replace_delay_s(cfg: dict, weight_bytes: float) -> float:
    """APPROXIMATION for reference statistics: seconds a killed slot stays empty = pending + boot
    + weight load (bytes at the slowest numeric rate among per-client source, aggregate source and
    deserialization; uncontended) + init, minus the notice lead when the candidate replaces at the
    notice. "catalog" per-client rates are unknown here and ignored (the deser rate bounds)."""
    lc = dict(RUN_LIFECYCLE_DEFAULTS, **{k: v for k, v in (cfg.get("lifecycle") or {}).items() if k in RUN_LIFECYCLE_DEFAULTS})
    nw = cfg.get("network") or {}
    ws = nw.get("weight_source") or {}
    rates = [float(nw.get("deser_gbps", RUN_DESER_GBPS))]
    rates += [float(v) for v in (ws.get("per_client_gbps"), ws.get("aggregate_gbps")) if isinstance(v, (int, float))]
    eff = float(nw.get("transport_efficiency", 1.0))
    load = weight_bytes * 8.0 / 1e9 / (min(rates) * eff) if weight_bytes > 0 else 0.0
    d = float(lc["pending_s"]) + float(lc["boot_s"]) + load + float(lc["init_s"])
    if (cfg.get("candidate") or {}).get("replace_at") == "notice":
        d = max(0.0, d - notice_lead_s(cfg))
    return round(d, 3)


def refstats_key(cfg: dict, horizon_s: float, replace_delay: float) -> str:
    """Cache key of one reference-statistics computation: everything spotlab-refstats reads
    (environment, the candidate's slot fleet, pool universe, provider/zone, seed) + H and D."""
    fleet = {r: cfg["candidate"][r] for r in ("aggregated", "prefill", "decode") if r in cfg["candidate"]}
    return id_of({"environment": cfg["environment"], "fleet": fleet, "pool_universe": cfg["pool_universe"],
                  "provider": cfg["provider"], "zone": cfg["zone"], "seed_base": cfg["seed_base"], "rep": cfg["rep"],
                  "horizon_s": float(horizon_s), "replace_delay_s": float(replace_delay)})


def ensure_refstats(cfg: dict, out: Path, opts: Options, weight_bytes: float) -> Path:
    """Runs spotlab-refstats once per cache key (``<out>/refstats/<key>.{toml,json}``); returns
    the stats JSON path."""
    from analysis import estimators as E

    D = replace_delay_s(cfg, weight_bytes)
    H = float(opts.refstats_horizon_s)
    key = refstats_key(cfg, H, D)
    d = out / "refstats"
    d.mkdir(parents=True, exist_ok=True)
    js = d / f"{key}.json"
    if js.exists():
        return js.resolve()
    toml_p = d / f"{key}.toml"
    toml_p.write_bytes(tomli_w.dumps(cfg).encode())
    try:
        E.run_reference_stats(toml_p, H, D, js, bin=opts.refstats_bin)
    except E.RefStatsError as e:
        raise PlanError(str(e)) from e
    return js.resolve()


K_COVERAGE_MIN_SHARE = 0.01


def ec_k_set(ec: dict, age_file) -> Tuple[List[int], str]:
    """Event-conditioned k values (arch §6.4; finding 6). Explicit ``k`` is used as given, minus
    k values the reference statistics never observed (their victim composition is undefined).
    By default, every k whose cluster rate is ≥ ``k_min_rate_share`` (default 1%) of the total
    rate Σ r_k, so the uncovered tail stays below that share; without reference statistics, [1].
    Returns (ks, warning or "")."""
    share = float(ec.get("k_min_rate_share", K_COVERAGE_MIN_SHARE))
    r_k: Dict[int, float] = {}
    if age_file is not None:
        d = json.loads(Path(age_file).read_text())
        r_k = {int(k): float(v) for k, v in (d.get("r_k_per_s") or {}).items() if float(v) > 0}
    total = sum(r_k.values())
    if "k" in ec:
        ks = [int(k) for k in _as_list(ec["k"])]
        if not r_k:
            return ks, ""
        drop = [k for k in ks if k not in r_k]
        ks = [k for k in ks if k in r_k]
        unc = sum(v for k, v in r_k.items() if k not in ks) / total
        msgs = []
        if drop:
            msgs.append(f"k {drop} never observed in the reference statistics: dropped")
        if unc > share:
            msgs.append(f"uncovered cluster-rate share {unc:.3g} > {share:g}: first-order J is a lower bound")
        return ks, "; ".join(msgs)
    if not r_k:
        return [1], ""
    return sorted(k for k, v in r_k.items() if v >= share * total), ""


HAZARD_FREE_PROCESSES = ("none", "event_conditioned", "scripted")


def ec_t0(rep_seed_: int, k: int, j: int, lo: float, hi: float) -> float:
    """Mirror of spotlab_core::env::conditioned::ec_t0 (schemas §0.5 family "t0")."""
    from tools.common.keyhash import keyed_uniform

    return lo + keyed_uniform(rep_seed_, ["t0", k, j]) * (hi - lo)


# ------------------------------------------------------------------------------ run configs
def mixed_prefill(tm: dict) -> bool:
    """[timing].mixed_prefill (default true, as in the run.v2 scheduler); feasibility uses the
    same value to reject tuples without mixed-op coverage."""
    return bool(tm.get("mixed_prefill", True))


def scheduler_section(tm: dict, block_size: int, derived: Optional[dict] = None, v3: bool = False) -> dict:
    """[engine.scheduler]. v2: the [timing] limits as given. v3 (search-v3 §3.1/§3.2): the
    per-shape resolved limits (``derived``), chunk = token budget unless ``chunk_size`` sets IL's
    long_prefill_token_threshold. Both honor ``prefix_caching = false``."""
    if not v3:
        out = {
            "max_num_batched_tokens": int(tm.get("max_batched_tokens", 8192)),
            "max_num_seqs": int(tm.get("max_num_seqs", 256)),
            "policy": "fcfs",
            "enable_chunked_prefill": bool(tm.get("chunk_size", 1)),
            "mix_prefill_with_decode": mixed_prefill(tm),
            "block_size": int(block_size),
        }
    else:
        d = derived or {}
        out = {
            "max_num_batched_tokens": int(d["max_num_batched_tokens"]),
            "max_num_seqs": int(d["max_num_seqs"]),
            "policy": "fcfs",
            "enable_chunked_prefill": True,
            "long_prefill_token_threshold": int(tm.get("chunk_size", 0) or 0),
            "mix_prefill_with_decode": mixed_prefill(tm),
            "block_size": int(block_size),
        }
    if not bool(tm.get("prefix_caching", True)):
        out["enable_prefix_caching"] = False
    return out


ROLE_ENGINE_KEYS = ("hardware", "spec", "kv_blocks", "scheduler")


def _role_engine(spec: dict, cand: Candidate, role: str, opts: Options) -> dict:
    d = cand.results[role].derived
    e = {
        "hardware": d["il_hardware"],
        "kv_blocks": int(d["kv_blocks"]),
        "scheduler": scheduler_section(spec["timing"], int(spec["timing"].get("kv_block_size", 16)), d,
                                       bool(spec.get("_v3"))),
    }
    sha = d.get("spec_sha")
    if opts.timing_dir or opts.systems:
        # An [engine] without spec silently prices with IL's roofline: never let that happen
        # when AISim timing was asked for.
        if not (opts.timing_dir and opts.systems):
            raise PlanError("--timing-dir and --systems go together (AISim spec + systems root)")
        if not sha:
            raise PlanError(f"{cand.key} {role}: no AISim spec sha (coverage tuple without compile.spec_sha256)")
        p = Path(opts.timing_dir) / f"{sha}.bin"
        if not p.exists():
            raise PlanError(f"{cand.key} {role}: AISim spec {p} missing (compile it with "
                            "tools/aisim_probe/compile_spec.py); the run would fall back to roofline timing")
        e["spec"] = str(p.resolve())
    return e


def engine_section(spec: dict, cand: Candidate, opts: Options) -> dict:
    """run.v2 [engine]. Aggregated, or P/D with identical roles: one flat table. P/D roles that
    differ (hardware, AISim spec, KV capacity, scheduler) additionally get `[engine.prefill]` /
    `[engine.decode]` subtables; the flat keys then repeat the prefill role's values."""
    reg = C.load_registry()
    entry = reg["models"][spec["model"]]
    roles = list(cand.roles)
    per = {r: _role_engine(spec, cand, r, opts) for r in roles}
    first = per[roles[0]]
    var = cand.variant
    il_toml = entry["variants"][var]["il_toml"] if var else entry["il_toml"]
    eng = {"model": str(resolve(opts, il_toml))}
    eng.update(copy.deepcopy(first))
    if any("spec" in e for e in per.values()):
        eng["systems"] = str(Path(opts.systems).resolve())
    if len(roles) > 1 and any(per[r] != first for r in roles[1:]):
        for r in roles:
            eng[r] = per[r]
    return eng


def splice_copies(duration_s: float, t_end_s: float, tail_s: float) -> int:
    """`copies = "auto"`: enough spliced copies of a D-second trace to keep arrivals going over
    [0, t_end + tail) (tail = the provider refund horizon: arch §6.2 runs on past t_end with
    uncounted arrivals). Copy c is keyed by (rep seed, c), so runs with different t_end share the
    common prefix of the arrival stream."""
    return max(1, math.ceil((float(t_end_s) + float(tail_s)) / float(duration_s) - 1e-9))


def workload_section(spec: dict, opts: Options, t_end_s: Optional[float] = None, tail_s: float = 0.0) -> dict:
    w = copy.deepcopy(spec["workload"])
    w["file"] = str(resolve(opts, w["file"]))
    comp = w.get("composition") or {"op": "replay"}
    if comp.get("op") == "splice" and comp.get("copies") == "auto":
        dur = C.workload_stats(w["file"]).get("duration_s")
        if not dur or t_end_s is None:
            raise PlanError("[workload] copies = 'auto' needs the workload meta duration_s and a run t_end")
        comp["copies"] = splice_copies(float(dur), t_end_s, tail_s)
    if comp.get("op") == "splice" and t_end_s is not None:
        dur = C.workload_stats(w["file"]).get("duration_s")
        if dur and int(comp["copies"]) * float(dur) < float(t_end_s) + tail_s - 1e-6:
            raise PlanError(f"[workload] splice copies = {comp['copies']} x duration_s {dur:g} s does not cover "
                            f"t_end + tail = {float(t_end_s) + tail_s:g} s; use copies = 'auto'")
    if comp.get("op") == "sessions":
        if comp.get("rate") == "calibrate":
            if opts.calibrated_rate is None:
                raise PlanError("workload rate = 'calibrate': run `python -m tools.planner calibrate` first")
            comp["rate"] = float(opts.calibrated_rate)
        comp.pop("reference_candidate", None)
        comp.pop("utilization", None)
    w["composition"] = comp
    return w


def run_config(spec: dict, cand: Candidate, cell: Cell, mode: str, rep: int, pool_universe: List[str],
               opts: Options, t_end: float) -> dict:
    w = spec["windows"]
    ff = mode == "failure_free"
    to = dict(spec.get("timeouts") or {})
    cfg_provider = (cell.base_provider or cell.provider) if ff else cell.provider
    cfg = {
        "schema": "run.v2",
        "experiment": spec["name"],
        "mode": mode,
        "rep": int(rep),
        "split": split_of(rep, int(spec["runs"].get("n_selection", 1))),
        "seed_base": int(spec["runs"].get("seed_base", 0)),
        "provider": cfg_provider,
        "zone": opts.zone,
        "pool_universe": pool_universe,
        "engine": engine_section(spec, cand, opts),
        "workload": workload_section(spec, opts, t_end, max(refund_horizon_s(Path(cfg_provider)),
                                                            float(w.get("t_sess_max_s", 3600.0)))),
        "windows": {"t_warm_s": float(w.get("t_warm_s", 0.0)), "t_end_s": float(t_end),
                    "t_sess_max_s": float(w.get("t_sess_max_s", 3600.0))},
        "slo": [_floats(s) for s in spec.get("slo", [])],
        "timeouts": {k: float(v) for k, v in to.items()},
        "candidate": {k: v for k, v in cand.table.items() if k != "policy_params"},
        "lifecycle": cell.lifecycle,
        "network": _candidate_network(spec, cand, cell.network),
        "environment": cell.ff_env_section() if ff else cell.env_section(),
        "runs": {"artifacts": dict(spec["runs"].get("artifacts") or {})},
    }
    if "policy_params" in cand.table:
        # run.v2 [policy] (IL patch 8 migration policies).
        cfg["policy"] = dict(cand.table["policy_params"], name=cand.table["policy"])
    # Speculative decoding: run.v2 `[roles.<role>.spec]` (specdec §3.1).
    entry = C.load_registry()["models"][spec["model"]]
    roles = {r: {"spec": SP.role_table(spec, entry, rc.spec)} for r, rc in cand.roles.items() if rc.spec != "off"}
    if roles:
        cfg["roles"] = roles
    return cfg


def _candidate_network(spec: dict, cand: Candidate, net: dict) -> dict:
    """Resolves `per_client_gbps = "per_instance"` from the defaults' per-instance table (min
    over the candidate's instance types; "catalog" for a type not in the table)."""
    ws = net.get("weight_source") or {}
    if ws.get("per_client_gbps") != "per_instance":
        return net
    v = DF.per_instance_gbps(spec.get("_defaults_doc"), sorted({rc.instance_type for rc in cand.roles.values()}))
    out = copy.deepcopy(net)
    out["weight_source"]["per_client_gbps"] = v
    return out


def _floats(d):
    if isinstance(d, dict):
        return {k: _floats(v) for k, v in d.items()}
    if isinstance(d, int) and not isinstance(d, bool):
        return float(d)
    return d


# ------------------------------------------------------------------------------ plan
@dataclass
class PlannedRun:
    planner_key: str
    status: str  # "planned" | "unsupported"
    reason: str
    config: dict
    meta: dict

    def line(self, toml_rel: str) -> dict:
        return {"planner_key": self.planner_key, "status": self.status, "reason": self.reason,
                "toml": toml_rel, "mode": self.meta["mode"], "rep": self.meta["rep"], "split": self.meta["split"],
                "horizon_s": self.config["windows"]["t_end_s"], "meta": self.meta}


def build_context(spec: dict, opts: Options) -> Context:
    reg = C.load_registry()
    if spec["model"] not in reg["models"]:
        raise PlanError(f"model {spec['model']!r} not in tools/planner/registry.toml")
    entry = reg["models"][spec["model"]]
    types = C.load_provider(resolve(opts, spec["provider"]))
    il = C.load_il_model(resolve(opts, entry["il_toml"]))
    cov_paths = opts.coverage
    if cov_paths is None:
        base = opts.data_root / "data" / "coverage"
        cov_paths = [base / "coverage.json", base / "long_context.json"]
    tuples = C.load_coverage(cov_paths)
    cov = C.CoverageIndex(tuples) if tuples else None
    wl = C.workload_stats(str(resolve(opts, spec["workload"]["file"])))
    draft_cfg = None
    if entry.get("eagle3_draft_config"):
        p = Path(entry["eagle3_draft_config"])
        p = p if p.is_absolute() else opts.data_root / p
        draft_cfg = json.loads(p.read_text()) if p.exists() else None
    ctx = Context(opts.root, types, il, entry, cov, spec["timing"], wl, reg, il_hardware_mode=opts.il_hardware,
                  speculation=dict(spec.get("speculation") or {}), eagle3_draft_config=draft_cfg)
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


def options_dict(opts: Options) -> dict:
    d = {}
    for k in ("root", "data_root", "out", "zone", "max_horizon_s", "first_order_window_s", "timing_dir", "systems",
              "calibrated_rate", "shape_paths", "il_hardware", "refstats_bin", "refstats_horizon_s"):
        v = getattr(opts, k)
        d[k] = str(Path(v).resolve()) if isinstance(v, Path) else v
    d["coverage"] = [str(Path(p).resolve()) for p in opts.coverage] if opts.coverage is not None else None
    # v3 staging (absent for v2 plans: their plan.json is unchanged). The sizing path is persisted
    # so the runner's budget re-plan reuses it instead of re-sizing (search-v3 §3.11).
    for k in ("sizing", "spotlab_bin"):
        v = getattr(opts, k)
        if v is not None:
            d[k] = str(Path(v).resolve())
    return d


# Planner options that change what sizing probes are (sizing.json must match them).
SIZING_OPTION_KEYS = ("root", "data_root", "zone", "coverage", "max_horizon_s", "first_order_window_s", "timing_dir",
                      "systems", "calibrated_rate", "shape_paths", "il_hardware")


def sizing_options(opts: Options) -> dict:
    d = options_dict(opts)
    return {k: d.get(k) for k in SIZING_OPTION_KEYS}


def plan(spec_path: Path, opts: Options, *, reduction: Optional[List[dict]] = None) -> dict:
    """Plans an experiment into ``opts.out``. Returns the plan summary (also written)."""
    spec = load_spec(spec_path, opts.root)
    cal = Path(opts.out) / "calibration.json"
    if opts.calibrated_rate is None and cal.exists():
        opts.calibrated_rate = json.loads(cal.read_text())["lambda_s"]
    ctx = build_context(spec, opts)
    out = Path(opts.out)
    out.mkdir(parents=True, exist_ok=True)
    warnings: List[str] = []
    if ctx.coverage is None:
        warnings.append("no coverage data found: silicon coverage and AISim memory checks skipped (IL TOML fit only)")
    v3 = bool(spec.get("_v3"))
    if opts.stage not in ("main", "shapes"):
        raise PlanError(f"stage {opts.stage!r}: 'shapes' | 'main'")
    if opts.stage == "shapes" and not v3:
        raise PlanError("plan --stage shapes needs an experiment.v3 spec")
    shapes: Optional[List[S3.Shape]] = None
    dom_log: List[str] = []
    sizing = None
    if v3:
        shapes, dom_log = shape_table(spec, ctx)
        shape_rows = [sh.row(ctx.types) for sh in shapes]
        _write_rows(shape_rows, out / "shapes.parquet")
        if opts.stage == "shapes":
            return plan_shapes_stage(spec_path, spec, ctx, opts, shapes, shape_rows, dom_log, warnings)
        if opts.sizing is not None:
            from . import sizing as SZ

            sizing = SZ.load_checked(Path(opts.sizing), spec_path, S3.shapes_hash(shape_rows), opts)
    cands_all = enumerate_candidates(spec, ctx, shapes=shapes, sizing=sizing)
    _write_candidates(cands_all, out / "candidates.parquet")
    feasible = [c for c in cands_all if c.feasible]
    reduction_log: List[str] = []
    if v3 and spec["search"].get("policy_scope"):
        # Lever 2 (search-v3 §3.10): static, part of the design, not a budget reduction.
        feasible, scope_log = apply_reduction(feasible, spec, [spec["search"]["policy_scope"]])
        reduction_log += [f"policy_scope {x}" for x in scope_log]
    if reduction:
        feasible, red_log = apply_reduction(feasible, spec, reduction)
        reduction_log += red_log
    feasible, od_log = dedup_on_demand(feasible, bool((spec.get("search") or {}).get("_drop_opf_without_standby", False)))
    reduction_log += od_log
    modes = spec["runs"]["modes"]
    failure_modes = [m for m in modes if m != "failure_free"]
    cells = expand_cells(spec, opts) if ("environment" in spec or not failure_modes) else []
    if not cells:
        cells = expand_cells(dict(spec, environment={}), opts)
    # Robustness: refused unless the spec hash recorded at the first failure plan had headline_cells.
    state_p = out / "state.json"
    state = json.loads(state_p.read_text()) if state_p.exists() else {}
    rob_cells: List[Cell] = []
    if failure_modes:
        heads_now = bool((spec.get("robustness") or {}).get("headline_cells"))
        if "first_failure_plan" not in state:
            state["first_failure_plan"] = {"spec_hash": spec_hash(spec_path), "headline_cells_nonempty": heads_now}
        if (spec.get("robustness") or {}).get("alternatives"):
            if state["first_failure_plan"]["headline_cells_nonempty"]:
                rob_cells = robustness_cells(spec, cells, opts)
            else:
                warnings.append("robustness runs refused: headline_cells was empty when the first failure run was planned")
    all_cells = cells + rob_cells
    if v3:
        mark_headline(spec, all_cells)
    if "event_conditioned" in modes:
        if opts.refstats_bin is None:
            warnings.append("refstats off: event arms carry no victim age sample (process.age_file) and the "
                            "first-order estimator has no r_k (pass --refstats-bin)")
        else:
            for c in all_cells:
                c.ec_hazard = (c.environment.get("process") or {}).get("name", "none") not in HAZARD_FREE_PROCESSES
    # Reference fleet and pool universe span the whole (statically feasible) search space, never
    # the reduced set: budget reductions must not change t_end or the configs of finished runs.
    space = [c for c in cands_all if c.feasible]
    resolve_t_end(spec, all_cells, space, opts)
    if v3:  # statically feasible shapes, before sizing and any reduction (search-v3 §3.5)
        universe = shape_universe(shapes, opts.zone)
    else:
        universe = sorted({p for c in space for p in c.pools(opts.zone)})
    n_sel = int(spec["runs"].get("n_selection", 1))
    n_ho = int(spec["runs"].get("n_heldout", 0))
    seed_base = int(spec["runs"].get("seed_base", 0))
    reps = list(range(n_sel + n_ho))
    runs: Dict[str, PlannedRun] = {}
    refstats: Dict[str, Dict[str, str]] = {}  # cell key → candidate key → refstats.v1 JSON

    def add(cfg: dict, meta: dict, status="planned", reason=""):
        k = id_of(cfg)
        meta = dict(meta, planner_key=k)
        if k not in runs:
            runs[k] = PlannedRun(k, status, reason, cfg, meta)
        else:  # identical config from another cell (e.g. failure-free shared across hazards)
            runs[k].meta.setdefault("also_cells", []).append(meta.get("paired_cell"))

    def base_meta(cand, cell, mode, rep):
        return {"measured_frac": cand.measured_frac(ctx.workload.get("work") or {}), "experiment": spec["name"], "mode": mode, "rep": rep, "split": split_of(rep, n_sel),
                "rep_seed": str(rep_seed(seed_base, rep)), "candidate_key": cand.key, "axes": cell.axes,
                "robustness_alt": cell.alt, "headline_cell": cell.headline,
                "regime_cycles": cell.regime_cycles, "expected_losses": cell.expected_losses,
                "B": cell.burstiness_B,
                "first_order_only": cell.first_order_only}

    ff_rep, ff_sibs = ff_rebill_groups(spec, feasible) if (v3 and spec["search"].get("ff_rebill")) else ({}, {})
    for cell in all_cells:
        for cand in feasible:
            in_scope = cand.scope != "headline" or bool(cell.headline)
            ff_here = in_scope
            if ff_rep:
                # Lever 1 (search-v3 §3.10): one failure-free run per serving group, planned on
                # its representative when any member is in scope at this cell.
                ff_here = ff_rep.get(cand.key) == cand.key and any(
                    m.scope != "headline" or bool(cell.headline) for m in ff_sibs[cand.key] + [cand])
            if "failure_free" in modes and not cell.alt and ff_here:
                for rep in reps:
                    cfg = run_config(spec, cand, cell, "failure_free", rep, universe, opts, cell.t_end_s)
                    m = base_meta(cand, cell, "failure_free", rep)
                    m.update(cell=cell.ff_key(cell.t_end_s), paired_cell=cell.key if failure_modes else "",
                             axes={k: v for k, v in cell.axes.items() if not k.startswith("environment.") or k == "environment.discount"})
                    if ff_rep:
                        m["ff_siblings"] = [{"candidate_key": x.key, "table": x.table} for x in ff_sibs[cand.key]]
                    add(cfg, m)
            if not in_scope:
                continue
            # Spot-free candidates cannot be hit: their failure-mode runs equal the failure-free
            # runs of the paired cell (same t_end and seeds); the estimators substitute those.
            spot_free = cand.spot_fleet() == 0
            if "long_horizon" in modes and not cell.first_order_only and not spot_free:
                for rep in reps:
                    cfg = run_config(spec, cand, cell, "long_horizon", rep, universe, opts, cell.t_end_s)
                    m = base_meta(cand, cell, "long_horizon", rep)
                    m.update(cell=cell.key, ff_cell=cell.ff_key(cell.t_end_s), ec_cell=cell.ec_key)
                    add(cfg, m)
            if "event_conditioned" in modes and not cell.alt and not spot_free:
                age_file = None
                if cell.ec_hazard:
                    ref_cfg = run_config(spec, cand, cell, "long_horizon", 0, universe, opts, cell.t_end_s)
                    age_file = ensure_refstats(ref_cfg, out, opts, ctx.variant_of(cand.variant).model.weight_bytes)
                    refstats.setdefault(cell.key, {})[cand.key] = str(age_file)
                ec = spec["runs"].get("event_conditioned") or {}
                t0_per_k = int(ec.get("t0_per_k", 30))
                half = t0_per_k // 2
                h_rec = float(ec.get("h_rec_s", 3600))
                h_ref = refund_horizon_s(Path(cell.provider))
                period = float(ctx.workload.get("duration_s") or 86400.0)
                lo = float(spec["windows"].get("t_warm_s", 0.0)) + h_ref
                ks, why = ec_k_set(ec, age_file)
                if why:
                    warnings.append(f"event_conditioned {cand.key} cell {cell.key}: {why}")
                ec_unsupported = ""
                if age_file is None and len(cand.spot_types()) > 1:
                    ec_unsupported = ("event_conditioned: victim composition undefined without reference "
                                      "statistics for a fleet with several spot pools (finding 2)")
                for k in ks:
                    for j in range(t0_per_k):
                        split = "selection" if j < half else "heldout"
                        rep = (j % max(n_sel, 1)) if split == "selection" else n_sel + ((j - half) % max(n_ho, 1))
                        t0 = ec_t0(rep_seed(seed_base, rep), int(k), j, lo, lo + period)
                        window = (t0 - h_ref, t0 + h_rec)  # arch §6.4 cost window
                        pair_id = id_of({"cand": cand.key, "cell": cell.ec_base_key, "k": int(k), "j": j})
                        for arm in ("base", "event"):
                            cfg = run_config(spec, cand, cell, "event_conditioned", rep, universe, opts, window[1])
                            cfg["split"] = split
                            cfg["windows"]["t_warm_s"] = float(window[0])
                            cfg["environment"] = cell.ff_env_section() if arm == "base" else cell.ec_env_section(k, j, t0)
                            if arm == "event" and age_file is not None:
                                cfg["environment"]["process"]["age_file"] = str(age_file)
                            pair = {"pair_id": pair_id, "arm": arm, "k": int(k), "t0_index": int(j), "t0_s": float(t0),
                                    "h_rec_s": h_rec}
                            cfg["pair"] = dict(pair)  # run.v2 [pair] → manifest.pair
                            m = base_meta(cand, cell, "event_conditioned", rep)
                            m.update(cell=cell.ec_key if arm == "event" else cell.ec_base_key,
                                     ff_cell=cell.ff_key(cell.t_end_s), split=split,
                                     pair=dict(pair, cost_window=list(window)))
                            if age_file is not None:
                                m["refstats"] = str(age_file)
                            if ec_unsupported:
                                add(cfg, m, "unsupported", ec_unsupported)
                            else:
                                add(cfg, m)
    # Spliced workloads must cover every run's horizon (else the fleet idles after the last copy).
    dur = ctx.workload.get("duration_s")
    short = [r for r in runs.values() if (r.config["workload"].get("composition") or {}).get("op") == "splice"
             and isinstance(r.config["workload"]["composition"].get("copies"), int) and dur
             and r.config["workload"]["composition"]["copies"] * float(dur) < r.config["windows"]["t_end_s"]]
    if short:
        warnings.append(f"{len(short)} runs have t_end beyond the spliced workload (copies x duration_s = "
                        f"{min(r.config['workload']['composition']['copies'] for r in short) * float(dur):g} s < t_end): "
                        "no arrivals late in the window; use copies = 'auto'")
    # ---- write
    rdir = out / "runs"
    rdir.mkdir(exist_ok=True)
    lines = []
    for k in sorted(runs, key=lambda k: (MODES.index(runs[k].meta["mode"]), runs[k].meta["cell"], runs[k].meta["candidate_key"], runs[k].meta["rep"], k)):
        r = runs[k]
        r.meta.pop("config_key_extra", None)
        if "also_cells" in r.meta:
            r.meta["also_cells"] = sorted(set(x for x in r.meta["also_cells"] if x))
        cfg = {kk: vv for kk, vv in r.config.items() if not kk.startswith("_")}
        p = rdir / f"{k}.toml"
        data = tomli_w.dumps(cfg).encode()
        if not p.exists() or p.read_bytes() != data:
            p.write_bytes(data)
        lines.append(r.line(f"runs/{k}.toml"))
    keep = {f"{k}.toml" for k in runs}
    for stale in rdir.glob("*.toml"):  # runs dropped by a reduction rule or a spec edit
        if stale.name not in keep:
            stale.unlink()
    (out / "plan.jsonl").write_text("".join(json.dumps(l, sort_keys=True) + "\n" for l in lines))
    summary = {
        "schema": "spotlab.plan.v1",
        "experiment": spec["name"],
        "spec": str(Path(spec_path)),
        "spec_hash": spec_hash(spec_path),
        "n_candidates": len(cands_all),
        "n_feasible": sum(c.feasible for c in cands_all),
        "n_after_reduction": len(feasible),
        "reduction": reduction_log,
        "n_runs": len(lines),
        "n_runs_by_mode": {m: sum(1 for l in lines if l["mode"] == m) for m in MODES},
        "n_unsupported": sum(1 for l in lines if l["status"] == "unsupported"),
        "cells": [{"key": c.key, "axes": c.axes, "alt": c.alt, "t_end_s": c.t_end_s,
                   "expected_losses": c.expected_losses, "regime_cycles": c.regime_cycles, "B": c.burstiness_B,
                   "first_order_only": c.first_order_only, "ff_cell": c.ff_key(c.t_end_s), "ec_cell": c.ec_key,
                   "ec_base_cell": c.ec_base_key,
                   "h_per_instance_day": c.environment.get("h_per_instance_day"),
                   "fit": (c.environment.get("process") or {}).get("fit"),
                   "shape": c.environment.get("shape")} for c in all_cells],
        "pool_universe": universe,
        "refstats": refstats,
        "calibrated_rate": opts.calibrated_rate,
        "budget": spec.get("budget") or {},
        "options": options_dict(opts),
        "warnings": warnings,
    }
    if v3:
        summary.update(schema_in=S3.V3_SCHEMA, stage="main", dominance=dom_log,
                       n_shapes=len(shapes), n_shapes_feasible=sum(sh.feasible for sh in shapes),
                       sizing_hash=(sizing or {}).get("_hash"), ff_rebill=bool(ff_rep),
                       n_headline_only=sum(1 for c in feasible if c.scope == "headline"))
        if pd_per_instance_note(spec, feasible):
            warnings.append(pd_per_instance_note(spec, feasible))
    (out / "plan.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    state_p.write_text(json.dumps(state, indent=1, sort_keys=True) + "\n")
    return summary


def _write_candidates(cands: List[Candidate], path: Path) -> None:
    import pandas as pd

    df = pd.DataFrame([c.row() for c in cands])
    if len(df):
        df = df.sort_values("candidate_key", kind="stable").reset_index(drop=True)
    df.to_parquet(path, index=False)


def _write_rows(rows: List[dict], path: Path) -> None:
    import pandas as pd

    pd.DataFrame(rows).to_parquet(path, index=False)


# ------------------------------------------------------------------------------ v3 helpers
def mark_headline(spec: dict, cells: List[Cell]) -> None:
    """experiment.v3: headline cells carry their own key in ``headline`` (cell-scoped candidates
    run there only); alternatives already carry their baseline's."""
    for sel in ((spec.get("robustness") or {}).get("headline_cells") or []):
        for c in cells:
            if not c.alt and _matches(c, sel):
                c.headline = c.key


def shape_universe(shapes: List[S3.Shape], zone: str) -> List[str]:
    types = sorted({sh.rc.instance_type for sh in shapes if sh.result.ok})
    return sorted(f"{t}|{zone}|{m}" for t in types for m in ("spot", "on_demand"))


def ff_rebill_groups(spec: dict, cands: List[Candidate]) -> Tuple[Dict[str, str], Dict[str, List[Candidate]]]:
    """Serving groups (search-v3 §3.10 lever 1): candidates equal up to policy, replace_at and
    spot fractions share one failure-free run. Representative: most spot instances, then the
    first policy table in spec order, then candidate key (sizing probes use the same rule).
    Returns (candidate key → representative key, representative key → other members)."""
    order = _policy_index(spec)
    groups: Dict[str, List[Candidate]] = {}
    for c in cands:
        groups.setdefault(S3.serving_key(c.table), []).append(c)
    rep_of: Dict[str, str] = {}
    sibs: Dict[str, List[Candidate]] = {}
    for g in groups.values():
        spot = lambda c: sum(int(r.derived.get("spot_instances", 0)) for r in c.results.values())
        r = min(g, key=lambda c: (-spot(c), order.get(S3.policy_label(c.table), 1 << 30), c.key))
        sibs[r.key] = sorted((c for c in g if c.key != r.key), key=lambda c: c.key)
        for c in g:
            rep_of[c.key] = r.key
    return rep_of, sibs


def pd_per_instance_note(spec: dict, cands: List[Candidate]) -> str:
    """search-v3 §3.7: per-role weight-source rates need per-role run.v2 [network] values, which
    spotlab-run does not have yet; the min over roles is used (conservative for the faster role)."""
    if "prefill" not in spec["search"]:
        return ""
    ws = (spec.get("network") or {}).get("weight_source_per_client_gbps")
    if "per_instance" not in S3.as_list(ws if ws is not None else []):
        return ""
    n = sum(1 for c in cands if len({rc.instance_type for rc in c.roles.values()}) > 1)
    return (f"{n} P/D candidates mix instance types: per_instance weight source uses the min over roles "
            "(per-role [network] is not in run.v2 yet)") if n else ""


def plan_shapes_stage(spec_path: Path, spec: dict, ctx: Context, opts: Options, shapes: List[S3.Shape],
                      shape_rows: List[dict], dom_log: List[str], warnings: List[str]) -> dict:
    """`plan --stage shapes` (search-v3 §3.11): shapes.parquet (written by the caller) and
    shapes.json, which freezes the pool universe, cells, failure-free cell keys and t_end. Nothing
    here depends on sizing."""
    out = Path(opts.out)
    cells = expand_cells(spec, opts) if "environment" in spec else expand_cells(dict(spec, environment={}), opts)
    mark_headline(spec, cells)
    resolve_t_end(spec, cells, [], opts)
    universe = shape_universe(shapes, opts.zone)
    doc = {
        "schema": "spotlab.shapes.v1",
        "experiment": spec["name"],
        "spec": str(Path(spec_path)),
        "spec_hash": spec_hash(spec_path),
        "shapes_hash": S3.shapes_hash(shape_rows),
        "n_shapes": len(shapes),
        "n_statically_feasible": sum(1 for sh in shapes if sh.result.ok),
        "n_feasible": sum(1 for sh in shapes if sh.feasible),
        "dominance": dom_log,
        "pool_universe": universe,
        "cells": [{"key": c.key, "ff_cell": c.ff_key(c.t_end_s), "t_end_s": c.t_end_s, "axes": c.axes,
                   "headline": bool(c.headline)} for c in cells],
        "options": options_dict(opts),
        "warnings": warnings,
    }
    (out / "shapes.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    doc["rows"] = shape_rows
    return doc
