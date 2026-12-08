"""Stage 4: one run.v2 config per run (engine, scheduler, workload, refstats, event-conditioned k)."""

from __future__ import annotations

import copy
import json
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import tomli_w

from .. import catalog as C
from .. import defaults as DF
from .. import search3 as S3
from .. import speculation as SP
from ..ids import content_id, id_of, input_locations, input_path, rep_seed, split_of
from ..layout import RoleLayout
from .common import NARROWER_LAYOUT_POLICIES, Options, PlanError, _as_list, resolve
from .candidates import Candidate
from .cells import Cell, refund_horizon_s


def notice_lead_s(cfg: dict) -> float:
    n = (cfg.get("environment") or {}).get("notice")
    if isinstance(n, dict) and "lead_s" in n:
        return float(n["lead_s"])
    return float((tomllib.loads(Path(input_path(cfg["provider"])).read_text()).get("notice") or {}).get("lead_s", 0.0))


# run.v2 defaults (spotlab/src/driver/config.rs) for keys a cell may omit.
RUN_LIFECYCLE_DEFAULTS = {"pending_s": 0.0, "boot_s": 120.0, "init_s": 90.0}


# run.v2 [network] defaults (spotlab/src/driver/config.rs): deser host cap 4.3 GB/s, auto per-GPU
# rate = host cap x 1.1/4.3 (DESER_CAL_*), per-client fallback 48 Gbps.
RUN_DESER_GBPS = 34.4
RUN_DESER_PER_GPU_FRAC = 1.1 / 4.3
RUN_WEIGHT_SOURCE_GBPS = 48.0


def _provider_types(cfg: dict) -> dict:
    try:
        doc = tomllib.loads(Path(input_path(cfg["provider"])).read_text())
    except (OSError, KeyError, TypeError, tomllib.TOMLDecodeError):
        return {}
    return {t["name"]: t for t in doc.get("instance_type", []) if "name" in t}


def weight_load_s(nw: dict, role: dict, itype: Optional[dict], weight_bytes: float) -> float:
    """Uncontended weight-load seconds of one instance, mirroring the driver (build/mod.rs; the
    NIC edges are left out): k = replicas per instance replicas of `tp` GPUs; deser rate D =
    min(deser_gbps, k*tp * per-GPU rate) (deser_scope "per_instance" or unknown GPUs: deser_gbps);
    "streaming": k fetches of the bytes, each at min(per-client/k, single-flow x streams,
    aggregate/k, D/k); "download_then_deser": one fetch at min(per-client, single-flow x streams,
    aggregate), then k * bytes / D. Network terms x transport_efficiency; deser is not.
    A legacy member loads the full model; a PP member its stage (`_member_weight_bytes`)."""
    if weight_bytes <= 0:
        return 0.0
    gb = weight_bytes * 8.0 / 1e9  # Gbit
    eff = float(nw.get("transport_efficiency", 1.0))
    gpus = int(itype["gpus"]) if itype and "gpus" in itype else None
    layout = RoleLayout.from_role(role, gpus or None)
    k = max(1, layout.replicas_per_instance)
    host = float(nw.get("deser_gbps", RUN_DESER_GBPS))
    pg = nw.get("deser_gbps_per_gpu", "auto")
    pg = host * RUN_DESER_PER_GPU_FRAC if pg == "auto" else float(pg)
    if nw.get("deser_scope", "per_gpu") == "per_instance" or gpus is None:
        D = host
    else:
        D = min(host, min(k * layout.tp, gpus) * pg)
    ws = nw.get("weight_source") or {}
    pc = ws.get("per_client_gbps", "catalog")
    if pc == "catalog":
        pc = float((itype or {}).get("weight_source_gbps", RUN_WEIGHT_SOURCE_GBPS)) if itype else None
    pc = float(pc) * eff if isinstance(pc, (int, float)) else None
    ag = ws.get("aggregate_gbps")
    ag = float(ag) * eff if isinstance(ag, (int, float)) else math.inf
    sf = None
    ip = ((itype or {}).get("single_flow_gbps") or {}).get("ip")
    if ip is not None:
        st = nw.get("parallel_streams", "auto")
        st = max(1, math.ceil(weight_bytes / 1e9 / 4.0)) if st == "auto" else int(st)
        sf = float(ip) * st * eff
    loader = nw.get("loader", "streaming")
    if loader == "download_then_deser":
        net = min(x for x in (pc, sf, ag) if x is not None)
        return (gb / net if math.isfinite(net) else 0.0) + k * gb / D
    rate = min(x for x in (None if pc is None else pc / k, sf, ag / k, D / k) if x is not None)
    return gb / rate


def _member_weight_bytes(cfg: dict, role: Optional[str], weight_bytes: float) -> float:
    """Bytes one member instance of ``role`` loads: a configured PP role's largest stage (all its
    TP ranks, from `[roles.<role>.pp]`), else the whole model."""
    pp = ((cfg.get("roles") or {}).get(role) or {}).get("pp") if role else None
    if not pp:
        return weight_bytes
    tp = int((cfg.get("candidate") or {}).get(role, {}).get("tp", 1))
    return float(max(pp["expect"]["weight_bytes_per_rank"])) * tp


def replace_delay_s(cfg: dict, weight_bytes: float) -> float:
    """APPROXIMATION for reference statistics: seconds a killed slot stays empty = pending + boot
    + weight load (`weight_load_s`, uncontended; the slowest role's instance) + init, minus the
    notice lead when the candidate replaces at the notice, plus `[policy] detect_s` when the
    notice lead is zero (arch §8.9: a zero-lead kill is replaced at its detection; applied as if
    every role were legacy). Instance types come from the provider
    catalog; without one, deserialization runs at deser_gbps and "catalog" per-client rates are
    ignored."""
    lc = dict(RUN_LIFECYCLE_DEFAULTS, **{k: v for k, v in (cfg.get("lifecycle") or {}).items() if k in RUN_LIFECYCLE_DEFAULTS})
    nw = cfg.get("network") or {}
    cand = cfg.get("candidate") or {}
    names = [r for r in ("aggregated", "prefill", "decode") if isinstance(cand.get(r), dict)]
    roles = [cand[r] for r in names] or [{}]
    types = _provider_types(cfg) if any("instance_type" in r for r in roles) else {}
    load = max(weight_load_s(nw, r, types.get(r.get("instance_type")), _member_weight_bytes(cfg, n, weight_bytes))
               for n, r in zip(names or [None], roles))
    d = float(lc["pending_s"]) + float(lc["boot_s"]) + load + float(lc["init_s"])
    lead = notice_lead_s(cfg)
    if cand.get("replace_at") == "notice":
        d = max(0.0, d - lead)
    if lead == 0.0:
        d += detect_s(cfg)
    return round(d, 3)


def detect_s(cfg: dict) -> float:
    """The run's `[policy] detect_s` (arch §8.9), 0 when absent."""
    return float((cfg.get("policy") or {}).get("detect_s", 0.0))


def normalized_placement(cfg: dict) -> Optional[dict]:
    """Normalized `[placement]` table, or `None` when absent or equal to `[cfg['zone']]`
    (`multizone.md` §5)."""
    p = cfg.get("placement")
    if not isinstance(p, dict):
        return None
    zones = list(p.get("zones") or [])
    if len(zones) == 1 and zones[0] == cfg.get("zone"):
        return None
    return {
        "zones": zones,
        "launch": p.get("launch", "same_zone"),
        "assign": p.get("assign", "round_robin"),
    }


def _fit_path(fit_ref, root: Optional[Path], data_root: Optional[Path]) -> Path:
    """Resolve `process.fit`: absolute as given; relative under `root`, then `data_root`. A
    relative path found under neither is an error (as in Rust), never silently skipped."""
    raw_path = Path(input_path(fit_ref))
    if raw_path.is_absolute():
        return raw_path
    bases = [Path(b) for b in (root, data_root) if b is not None] or [Path.cwd()]
    for base in bases:
        if (base / raw_path).exists():
            return base / raw_path
    raise PlanError(f"environment.process.fit {raw_path}: not found under {', '.join(map(str, bases))}")


def _fit_number(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise PlanError(f"environment.process.fit: {what} = {v!r} must be a finite number")
    return float(v)


SEV_MEAN_FLOOR = 0.01  # spotlab_core::env::fit::SEV_MEAN_FLOOR


def _check_fit_params(params) -> None:
    """Mirror of `spotlab_core::env::fit::Shape` parsing + `Shape::validate`."""
    if not isinstance(params, dict):
        raise PlanError("environment.process.fit: params must be a table")
    for key in ("pi_T", "kappa", "tau_T_s", "severity"):
        if key not in params:
            raise PlanError(f"environment.process.fit: params.{key} is required")
    pi_t = _fit_number(params["pi_T"], "params.pi_T")
    if not 0.0 <= pi_t <= 1.0:
        raise PlanError(f"environment.process.fit: params.pi_T = {pi_t} outside [0, 1]")
    for key in ("kappa", "tau_T_s"):
        if not _fit_number(params[key], f"params.{key}") > 0.0:
            raise PlanError(f"environment.process.fit: params.{key} = {params[key]} must be > 0")
    sev = params["severity"]
    if not isinstance(sev, dict):
        raise PlanError("environment.process.fit: params.severity must be a table")
    for reg in ("C", "T"):
        dist = sev.get(reg)
        if not isinstance(dist, dict) or "mean" not in dist or "conc" not in dist:
            raise PlanError(f"environment.process.fit: params.severity.{reg} needs mean and conc")
        mean = _fit_number(dist["mean"], f"params.severity.{reg}.mean")
        if not SEV_MEAN_FLOOR <= mean <= 1.0:
            raise PlanError(f"environment.process.fit: params.severity.{reg}.mean = {mean} "
                            f"outside [{SEV_MEAN_FLOOR}, 1]")
        if not _fit_number(dist["conc"], f"params.severity.{reg}.conc") > 0.0:
            raise PlanError(f"environment.process.fit: params.severity.{reg}.conc must be > 0")


def load_verified_fit(fit_ref, root: Optional[Path] = None, *, data_root: Optional[Path] = None) -> dict:
    """Load and parse a verified `process.fit` JSON (`multizone.md` §3.3, §5), with the same
    reader contract as Rust `FitFile`:
    - `env.fit.v2` + `model == "regime_compound_k2"`;
    - `env.fit.v3` + `model == "regime_compound_k2_wipe"` with `params.sev_wipe = {C, T}` in [0, 1];
    - every other combination is refused;
    - `h_estimate_per_instance_day` is required and `params` validated as `Shape::validate`.
    If `fit_ref` is an `InputRef` dict `{path, sha256}`, verifies its SHA-256 before parsing.
    """
    resolved = _fit_path(fit_ref, root, data_root)
    if isinstance(fit_ref, dict):
        expected = fit_ref.get("sha256")
        actual = content_id(resolved, "file")
        if actual != expected:
            raise PlanError(f"input_digest_mismatch: environment.process.fit ({resolved})")
    try:
        doc = json.loads(resolved.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise PlanError(f"environment.process.fit {resolved}: {exc}") from exc
    if not isinstance(doc, dict):
        raise PlanError(f"environment.process.fit {resolved}: not a JSON object")
    schema = doc.get("schema")
    model = doc.get("model")
    if schema == "env.fit.v2":
        if model != "regime_compound_k2":
            raise PlanError(f"environment.process.fit: env.fit.v2 requires model regime_compound_k2 (got {model!r})")
    elif schema == "env.fit.v3":
        if model != "regime_compound_k2_wipe":
            raise PlanError(
                f"environment.process.fit: env.fit.v3 requires model regime_compound_k2_wipe (got {model!r})"
            )
        wipe = (doc.get("params") or {}).get("sev_wipe")
        if not isinstance(wipe, dict) or set(wipe.keys()) != {"C", "T"}:
            raise PlanError("environment.process.fit: env.fit.v3 requires params.sev_wipe = {C, T}")
        for reg in ("C", "T"):
            val = wipe[reg]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not (0.0 <= float(val) <= 1.0):
                raise PlanError(f"environment.process.fit: params.sev_wipe.{reg} = {val!r} must be finite in [0, 1]")
    else:
        raise PlanError(f"environment.process.fit: unsupported schema {schema!r} (expected env.fit.v2 or env.fit.v3)")
    if "h_estimate_per_instance_day" not in doc:
        raise PlanError("environment.process.fit: h_estimate_per_instance_day is required")
    _fit_number(doc["h_estimate_per_instance_day"], "h_estimate_per_instance_day")
    _check_fit_params(doc.get("params"))
    return doc


def _rho_region_nonzero(rho_region) -> bool:
    if rho_region is None:
        return False
    if isinstance(rho_region, str):
        return rho_region == "max"
    if isinstance(rho_region, (int, float)) and not isinstance(rho_region, bool):
        return float(rho_region) != 0.0
    if isinstance(rho_region, dict):
        if "frac_of_max" in rho_region:
            return float(rho_region["frac_of_max"]) != 0.0
        return any(float(v) != 0.0 for v in rho_region.values())
    return True


def needs_run_v3(cfg: dict, root: Optional[Path] = None, *, data_root: Optional[Path] = None) -> bool:
    """Whether `cfg` promotes to `run.v3` (`multizone.md` §5, pricing-providers §4.0).

    Triggers on pricing, `market_mix`, non-normalized `[placement]`, `az_map`, `regions`,
    `region_coupling`, `region_coupling_reuse_az`, `rho.frac_of_max` (any value), non-zero
    `rho_region`, `regime_chain = "per_region"`, `regional_outage`, `shape.sev_wipe`, an
    `env.fit.v3` fit file, or `[network.inter_zone]`.
    """
    if cfg.get("pricing") is not None:
        return True
    cand = cfg.get("candidate") or {}
    if any("market_mix" in (cand.get(r) or {}) for r in ("aggregated", "prefill", "decode")):
        return True
    if normalized_placement(cfg) is not None:
        return True
    if "inter_zone" in (cfg.get("network") or {}):
        return True
    env = cfg.get("environment") or {}
    if env.get("az_map") or env.get("regions") or env.get("region_coupling") is not None or env.get("region_coupling_reuse_az"):
        return True
    rho = env.get("rho")
    if isinstance(rho, dict) and "frac_of_max" in rho:
        return True
    if _rho_region_nonzero(env.get("rho_region")):
        return True
    if env.get("regime_chain") == "per_region":
        return True
    if env.get("regional_outage") is not None:
        return True
    shape = env.get("shape")
    if isinstance(shape, dict) and "sev_wipe" in shape:
        return True
    proc = env.get("process") or {}
    if proc.get("name") == "regime_compound_k2" and "fit" in proc:
        # A declared fit is always loaded and verified (as Rust does); a missing file is an error.
        fit = load_verified_fit(proc["fit"], root=root, data_root=data_root)
        if fit.get("schema") == "env.fit.v3":
            return True
    return False


def promote_schema(cfg: dict, root: Optional[Path] = None, *, data_root: Optional[Path] = None) -> bool:
    """Set `cfg["schema"]` to run.v3 when `needs_run_v3`, else keep run.v2 and drop a
    `[placement]` that normalizes to absent: Rust refuses any `[placement]` on run.v2, and
    dropping it keeps single-zone ids identical (`multizone.md` §5). Returns whether v3."""
    if needs_run_v3(cfg, root, data_root=data_root):
        cfg["schema"] = "run.v3"
        return True
    cfg.pop("placement", None)  # needs_run_v3 is False, so any placement normalizes away
    return False


def refstats_key(
    cfg: dict,
    horizon_s: float,
    replace_delay: float,
    *,
    r_env: Optional[dict] = None,
    observer: Optional[dict] = None,
) -> str:
    """Cache key of one reference-statistics computation: everything spotlab-refstats reads
    (environment, the candidate's slot fleet, pool universe, provider/zone, seed) + H and D, and
    `[policy] detect_s` when non-zero; extended with resolved placement, `R_env`, and observer
    protocol when present (keys of runs without multizone fields are unchanged; multizone.md A.1)."""
    fleet = {r: cfg["candidate"][r] for r in ("aggregated", "prefill", "decode") if r in cfg["candidate"]}
    key = {"environment": cfg["environment"], "fleet": fleet, "pool_universe": cfg["pool_universe"],
           "provider": cfg["provider"], "zone": cfg["zone"], "seed_base": cfg["seed_base"], "rep": cfg["rep"],
           "horizon_s": float(horizon_s), "replace_delay_s": float(replace_delay)}
    if detect_s(cfg) != 0.0:
        key["detect_s"] = detect_s(cfg)
    placement = normalized_placement(cfg)
    if placement is not None:
        key["placement"] = placement
    if r_env is not None:
        key["r_env"] = r_env
    if observer is not None:
        key["observer"] = observer
    return id_of(key)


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


# [timing] knobs written to `[engine.scheduler.pipeline]` of a configured PP role (package 3,
# docs/schemas.md "PP stage timing and memory"); absent keys keep the pinned vLLM 0.32 defaults.
PIPELINE_KEYS = ("max_num_scheduled_tokens", "cudagraph_mode", "cudagraph_capture_sizes", "analytic_traversal_s",
                 "stage_timing", "analytic_stage_extras_s", "pp_runner", "pp_async_stop")
CUDAGRAPH_MODES = ("full_and_piecewise", "piecewise", "none")


def _pos_int(v, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise PlanError(f"[timing].{what}: a positive integer, got {v!r}")
    return int(v)


def pipeline_section(tm: dict) -> dict:
    """`[engine.scheduler.pipeline]` from [timing] (PP roles only; Rust rejects it elsewhere).
    `max_num_scheduled_tokens` <= the shape's `max_num_batched_tokens` is a feasibility rule
    (`pp_max_num_scheduled_tokens`)."""
    out: dict = {}
    if "max_num_scheduled_tokens" in tm:
        out["max_num_scheduled_tokens"] = _pos_int(tm["max_num_scheduled_tokens"], "max_num_scheduled_tokens")
    if "cudagraph_mode" in tm:
        mode = tm["cudagraph_mode"]
        if mode not in CUDAGRAPH_MODES:
            raise PlanError(f"[timing].cudagraph_mode {mode!r}: one of {list(CUDAGRAPH_MODES)}")
        out["cudagraph_mode"] = str(mode)
    if "cudagraph_capture_sizes" in tm:
        sizes = tm["cudagraph_capture_sizes"]
        if not isinstance(sizes, list) or not sizes:
            raise PlanError("[timing].cudagraph_capture_sizes: a nonempty list of positive integers")
        out["cudagraph_capture_sizes"] = [_pos_int(x, "cudagraph_capture_sizes") for x in sizes]
    if "analytic_traversal_s" in tm:  # gate/debug only (labeled in the manifest)
        a = tm["analytic_traversal_s"]
        if isinstance(a, bool) or not isinstance(a, (int, float, list)):
            raise PlanError("[timing].analytic_traversal_s: seconds or [[tokens, seconds], ...]")
        out["analytic_traversal_s"] = (float(a) if not isinstance(a, list)
                                       else [[int(t), float(x)] for t, x in a])
    if "stage_timing" in tm:  # unset = per_stage in Rust too; [roles.<role>.pp] always records it
        from ..pp import stage_timing_of
        try:
            out["stage_timing"] = stage_timing_of(tm)
        except ValueError as e:
            raise PlanError(str(e)) from e
    if "analytic_stage_extras_s" in tm:  # gate/debug only, with analytic_traversal_s
        ex = tm["analytic_stage_extras_s"]
        if not isinstance(ex, list) or not ex or any(isinstance(e, bool) or not isinstance(e, (int, float))
                                                     or e < 0 for e in ex):
            raise PlanError("[timing].analytic_stage_extras_s: one seconds value >= 0 per stage")
        out["analytic_stage_extras_s"] = [float(e) for e in ex]
    if "pp_runner" in tm or "pp_async_stop" in tm:  # pp.md §3.3 A8; unset = sync_v1 in Rust too
        from ..pp import async_stop_of, runner_of
        try:
            runner, stop = runner_of(tm), async_stop_of(tm)
        except ValueError as e:
            raise PlanError(str(e)) from e
        if runner != "sync_v1":
            out["runner"] = runner
            out["async_stop"] = stop
    return out


ROLE_ENGINE_KEYS = ("hardware", "spec", "kv_blocks", "scheduler")


def _role_engine(spec: dict, cand: Candidate, role: str, opts: Options) -> dict:
    d = cand.results[role].derived
    e = {
        "hardware": d["il_hardware"],
        # A configured PP role always takes its layout's tightest-stage count (= expect.kv_blocks).
        "kv_blocks": int(cand.results[role].pp.kv_blocks if cand.roles[role].is_pp else d["kv_blocks"]),
        "scheduler": scheduler_section(spec["timing"], int(spec["timing"].get("kv_block_size", 16)), d,
                                       bool(spec.get("_v3"))),
    }
    if cand.roles[role].is_pp:
        pipeline = pipeline_section(spec["timing"])
        if pipeline:
            e["scheduler"]["pipeline"] = pipeline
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
        # Keep the <sha>.bin alias unresolved: locally it may symlink to a long filename that
        # staged datasets (tools/burst/stage_inputs.sh) do not carry.
        e["spec"] = str(p.parent.resolve() / p.name)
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


def workload_section(spec: dict, opts: Options, t_end_s: Optional[float] = None, tail_s: float = 0.0,
                     *, workload: Optional[dict] = None) -> dict:
    w = copy.deepcopy(spec["workload"] if workload is None else workload)
    w["file"] = str(resolve(opts, w["file"]))
    comp = w.get("composition") or {"op": "replay"}
    dur = None
    if comp.get("op") == "splice":
        meta = C._meta_path(Path(w["file"]))
        dur = json.loads(meta.read_text()).get("duration_s") if meta.exists() else None
    if comp.get("op") == "splice" and comp.get("copies") == "auto":
        if not dur or t_end_s is None:
            raise PlanError("[workload] copies = 'auto' needs the workload meta duration_s and a run t_end")
        comp["copies"] = splice_copies(float(dur), t_end_s, tail_s)
    if comp.get("op") == "splice" and t_end_s is not None:
        if dur and int(comp["copies"]) * float(dur) < float(t_end_s) + tail_s - 1e-6:
            raise PlanError(f"[workload] splice copies = {comp['copies']} x duration_s {dur:g} s does not cover "
                            f"t_end + tail = {float(t_end_s) + tail_s:g} s; use copies = 'auto'")
    if comp.get("op") == "sessions" and "fixed_concurrency" not in w:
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
                                                            float(w.get("t_sess_max_s", 3600.0))),
                                     workload=cell.workload),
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
    cfg["environment"].pop("pricing", None)
    if cell.trace is not None and not ff:
        spot_pools = [f"{t}|{opts.zone}|spot" for t in cand.spot_types()]
        cfg["environment"]["process"] = cell.trace.run_process(spot_pools, rep_seed(cfg["seed_base"], rep), t_end)
    if cell.resolved_pricing is not None:
        cfg["pricing"] = cell.resolved_pricing
        if rep in cell.price_starts:
            cfg["t0_utc"] = cell.price_starts[rep].isoformat()
    if promote_schema(cfg, opts.root, data_root=opts.data_root):
        cfg["candidate"] = {k: v for k, v in cand.v3_table().items() if k != "policy_params"}
        if "max_tail_s" in w:
            cfg["windows"]["max_tail_s"] = float(w["max_tail_s"])
    if "policy_params" in cand.table:
        # run.v2 [policy] (IL patch 8 migration policies).
        cfg["policy"] = dict(cand.table["policy_params"], name=cand.table["policy"])
    # availability.md rev. 5 §4.4: policy_notes is a boolean (true writes every note).
    outputs = {k: spec["outputs"][k] for k in ("fleet_mix", "policy_notes", "event_digest", "subwindow_s")
               if k in (spec.get("outputs") or {})}
    if "policy_notes" in outputs and not isinstance(outputs["policy_notes"], bool):
        raise PlanError(f"[outputs] policy_notes must be a boolean, got {outputs['policy_notes']!r}")
    if outputs:
        cfg["outputs"] = outputs
    # Speculative decoding: run.v2 `[roles.<role>.spec]` (specdec §3.1).
    entry = C.load_registry()["models"][spec["model"]]
    roles = {r: {"spec": SP.role_table(spec, entry, rc.spec)} for r, rc in cand.roles.items() if rc.spec != "off"}
    # Configured PP roles: `[roles.<role>.pp]`, the stage layout inputs and the planner's resolved
    # values that spotlab-run recomputes and must match (docs/schemas.md §5, pp.md §6.1).
    for r, rc in cand.roles.items():
        if rc.is_pp:
            if r == "prefill" and cfg["network"].get("handoff_protocol") == "off":
                # PP package 4: NIXL legs cross the instance NICs (spotlab-run rejects "off").
                raise PlanError(f"{cand.key}: a PP prefill hands off over the NICs; "
                                "[network].handoff_protocol must not be \"off\"")
            pl = cand.results[r].pp
            if pl is None:
                raise PlanError(f"{cand.key} {r}: configured PP role without a resolved stage layout")
            # pp_shrink_restart and pp_spotserve read the prevalidated narrower layouts (pp.md
            # §6.5); the candidate id hashes the same table (`candidates._id_table`).
            roles.setdefault(r, {})["pp"] = pl.run_table(cand.table.get("policy") in NARROWER_LAYOUT_POLICIES)
    if roles:
        cfg["roles"] = roles
    return cfg


def pin_run_inputs(cfg: dict, opts: Options, cache: dict) -> None:
    """Pin all run.v3 inputs after the caller has completed the arm-specific config."""
    for role in ("prefill", "decode"):
        if role in cfg["engine"]:
            cfg["engine"][role] = dict(cfg["engine"][role])
    for engine in [cfg["engine"], *(cfg["engine"][r] for r in ("prefill", "decode") if r in cfg["engine"])]:
        if engine.get("hardware", "").endswith(".toml"):
            engine["hardware_file"] = engine.pop("hardware")
    unavailable = cfg["environment"].get("unavailable")
    if unavailable:
        unavailable.pop("params_sha256", None)

    # R1 parses every declaration, even inherited engine inputs that do not
    # participate in the resolved projection. Pin those declarations as well.
    locations = input_locations(cfg, include_overridden=True)
    for field, (path, kind) in sorted(locations.items()):
        table = cfg
        *parts, key = field.split(".")
        for part in parts:
            table = table[int(part)] if isinstance(table, list) else table[part]
        if isinstance(table[key], dict):
            continue
        resolved = Path(opts.root) / path
        cache_key = resolved, kind
        if cache_key not in cache:
            cache[cache_key] = content_id(resolved, kind)
        table[key] = {"path": path, "sha256": cache[cache_key]}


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
    inputs: Optional[dict] = None

    def line(self, toml_rel: str) -> dict:
        return {"planner_key": self.planner_key, "status": self.status, "reason": self.reason,
                "toml": toml_rel, "mode": self.meta["mode"], "rep": self.meta["rep"], "split": self.meta["split"],
                "horizon_s": self.config["windows"]["t_end_s"], "meta": self.meta,
                "inputs": self.inputs}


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
