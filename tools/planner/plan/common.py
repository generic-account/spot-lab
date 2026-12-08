"""Planner options, errors, spec loading and path resolution; constants shared by the stages."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from tools.common.files import sha256_file

from .. import defaults as DF
from .. import search3 as S3
from ..policies import MIGRATION_POLICIES


MODES = ("failure_free", "long_horizon", "event_conditioned")


DEFAULT_ZONE = "us-east-1a"


REPO = Path(__file__).resolve().parents[3]


REPLACE_AT = ("kill", "notice")


REPLACE_AT_POLICIES = ("drain", "replay", "migrate_all", "jit_hybrid", "admission_hybrid",
                       "oracle_admission", "overprovision_fallback")  # policies with a replace_at choice (run.v2 [candidate])



MIGRATION_PARAMS = ("max_concurrent_migrations_per_source", "migration_mode", "migration_setup_s",
                    "safety_s", "p_finish", "replan_s", "lambda")


# The parameters each migration policy reads: a swept parameter multiplies only the candidates of
# the policies that read it (so e.g. a lambda axis does not duplicate jit_hybrid candidates).
# The hybrid policies support max_concurrent_migrations_per_source = 1 only (run.v2 rejects any
# other value for them; docs/design/migration.md §4): they do not take that axis, so a spec that
# sweeps it never generates a hybrid candidate with another value (each takes the default, 1).
_MIGRATION_BASE = MIGRATION_PARAMS[:5]
_HYBRID_BASE = tuple(k for k in _MIGRATION_BASE if k != "max_concurrent_migrations_per_source")
OPF_PARAMS = ("rebalance", "rebalance_probe_s", "rebalance_cooldown_s", "rebalance_budget_frac",
              "rebalance_drain_timeout_s", "od_fallback")
# PP restart parameters (run [policy], pp.md §6.4/§9; Rust PolicySection): read by vllm_restart,
# the only policy that supports configured PP roles today.
PP_POLICIES = ("vllm_restart", "pp_shrink_restart", "pp_spotserve")
PP_PARAMS = ("pp_detect_s", "pp_restart_s", "pp_reload", "pp_local_reload_gbps")
PP_RELOAD = ("local_survivors", "remote_all")
# Restart smaller on survivors (pp.md §6.5; Rust policy::PpShrinkRestart): its own parameters.
SHRINK_PARAMS = ("pp_shrink_grace_s", "pp_restore")
PP_RESTORE = ("drain", "restart")
# SpotServe-style role-wide re-shard (pp.md §6.5 option (b); Rust policy::PpSpotServe).
SPOTSERVE_PARAMS = ("spotserve_init_s",)
# Policies that read the prevalidated narrower layouts (run config `[[roles.<role>.pp.shrink]]`).
NARROWER_LAYOUT_POLICIES = ("pp_shrink_restart", "pp_spotserve")
# Router detection delay of zero-lead kills of legacy roles (run [policy] detect_s, arch §8.9;
# Rust PolicySection): read by every policy, for its legacy (non-PP) roles. A candidate whose roles
# are all PP has none, so a non-zero value is rejected there (`pp_policy_reasons`); PP roles use
# pp_detect_s. Zero is the default and is never written.
DETECT_PARAMS = ("detect_s",)
POLICY_PARAMS = {
    "drain": DETECT_PARAMS,
    "replay": DETECT_PARAMS,
    "overprovision_fallback": OPF_PARAMS + DETECT_PARAMS,
    "vllm_restart": PP_PARAMS + DETECT_PARAMS,
    "pp_shrink_restart": PP_PARAMS + SHRINK_PARAMS + DETECT_PARAMS,
    "pp_spotserve": PP_PARAMS + SPOTSERVE_PARAMS + DETECT_PARAMS,
    "migrate_all": _MIGRATION_BASE + DETECT_PARAMS,
    "jit_hybrid": _HYBRID_BASE + ("replan_s",) + DETECT_PARAMS,
    "admission_hybrid": _HYBRID_BASE + ("replan_s", "lambda") + DETECT_PARAMS,
    "oracle_admission": _HYBRID_BASE + ("replan_s", "lambda") + DETECT_PARAMS,
}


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
    # PP-stage coverage (docs/schemas.md §4 "PP-stage coverage"): a separate index that only
    # configured PP roles read, after the legacy one. Default: <data_root>/data/coverage/
    # pp_coverage.json when `coverage` is defaulted too; none when `coverage` is explicit.
    pp_coverage: Optional[List[Path]] = None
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
def router_overrides(spec: dict) -> dict:
    engine = spec.get("engine", {})
    if not isinstance(engine, dict):
        raise PlanError("[engine] must be a table")
    routers = {key: engine[key] for key in ("router", "decode_router") if key in engine}
    for key, router in routers.items():
        if not isinstance(router, dict) or not isinstance(router.get("policy"), str):
            raise PlanError(f"[engine.{key}] must be a table with a string policy")
    return routers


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
    router_overrides(spec)
    modes = spec["runs"].get("modes", [])
    for m in modes:
        if m not in MODES:
            raise PlanError(f"unknown run mode {m!r}")
    if "fixed_concurrency" in spec["workload"]:
        raise PlanError("declare fixed concurrency in [frontier].concurrency")
    if "frontier" in spec:
        from .frontier import Frontier

        Frontier.read(spec)
        modes = []
    failure = [m for m in modes if m != "failure_free"]
    if failure and "environment" not in spec:
        raise PlanError("[environment] is required unless modes = ['failure_free']")
    if failure and "long_horizon" in modes and "long_horizon" not in spec["runs"]:
        raise PlanError("[runs].long_horizon thresholds are required for long_horizon runs")
    _check_multi_instance(spec, path)
    if (spec["search"].get("_drop_opf_without_standby")
            and (spec.get("environment", {}).get("unavailable") or {}).get("params")):
        raise PlanError("_drop_opf_without_standby is incompatible with environment.unavailable.params")
    for k in ("requests", "flows", "sessions"):
        v = (spec["runs"].get("artifacts") or {}).get(k, "none")
        if v not in ("none", "full"):
            raise PlanError(f"artifacts.{k} = {v!r}: spotlab-run supports only 'none' | 'full'")
    return spec


def _check_multi_instance(spec: dict, path) -> None:
    """[search].multi_instance (pp.md §7): "none" (default; a per-role width > 1 stays a
    `pp_deferred` rejection, as before) or "pp" (experiment.v3 only): every requested width
    P > 1 of a role's `pp` axis (omitted = [1]; "all" = 1..layer count) is a configured PP
    shape. Width 1 stays the legacy single-instance shape."""
    search = spec["search"]
    mi = search.get("multi_instance", "none")
    if mi not in ("none", "pp"):
        raise PlanError(f"{path}: [search].multi_instance {mi!r}: 'none' or 'pp'")
    roles = [r for r in S3.ROLES if r in search]
    for r in roles:
        v = search[r].get("pp", [1])
        # A per-type table `{ default = [...], "<type>" = [...] }` (experiment.v3, search3.check_spec).
        for key, vv in (v.items() if isinstance(v, dict) else [("", v)]):
            where = f"[search.{r}].pp" + (f".{key}" if key else "")
            if vv == "all":
                if mi != "pp":
                    raise PlanError(f"{path}: {where} = 'all' needs multi_instance = 'pp'")
                continue
            if mi == "pp" and not all(isinstance(x, int) and not isinstance(x, bool) and x >= 1
                                      for x in _as_list(vv)):
                raise PlanError(f"{path}: {where}: a list of positive integers or 'all'")
    if mi == "pp" and not spec.get("_v3"):
        raise PlanError(f"{path}: multi_instance = 'pp' needs schema experiment.v3")


def _find(p: str, bases) -> Path:
    q = Path(p)
    if q.is_absolute():
        return q
    for b in bases:
        if b is not None and (Path(b) / q).exists():
            return (Path(b) / q).resolve()
    return q


def spec_hash(path: Path) -> str:
    return sha256_file(Path(path))[:16]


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


def options_dict(opts: Options) -> dict:
    d = {}
    for k in ("root", "data_root", "out", "zone", "max_horizon_s", "first_order_window_s", "timing_dir", "systems",
              "calibrated_rate", "shape_paths", "il_hardware", "refstats_bin", "refstats_horizon_s"):
        v = getattr(opts, k)
        d[k] = str(Path(v).resolve()) if isinstance(v, Path) else v
    # Run configs resolve symlinks, so data/ can appear outside either logical root.
    d["data_dir"] = str((opts.data_root / "data").resolve())
    d["coverage"] = [str(Path(p).resolve()) for p in opts.coverage] if opts.coverage is not None else None
    if opts.pp_coverage is not None:  # absent by default: existing plan.json / sizing keys unchanged
        d["pp_coverage"] = [str(Path(p).resolve()) for p in opts.pp_coverage]
    # v3 staging (absent for v2 plans: their plan.json is unchanged). The sizing path is persisted
    # so the runner's budget re-plan reuses it instead of re-sizing (search-v3 §3.11).
    for k in ("sizing", "spotlab_bin"):
        v = getattr(opts, k)
        if v is not None:
            d[k] = str(Path(v).resolve())
    if opts.stage == "frontier":
        d.update(stage=opts.stage)
    return d


# Planner options that change what sizing probes are (sizing.json must match them).
SIZING_OPTION_KEYS = ("root", "data_root", "data_dir", "zone", "coverage", "max_horizon_s", "first_order_window_s", "timing_dir",
                      "systems", "calibrated_rate", "shape_paths", "il_hardware")


def sizing_options(opts: Options) -> dict:
    d = options_dict(opts)
    out = {k: d.get(k) for k in SIZING_OPTION_KEYS}
    if "pp_coverage" in d:  # only when set explicitly (legacy sizing.json stays comparable)
        out["pp_coverage"] = d["pp_coverage"]
    return out
