"""The `plan` driver (stages 1-4 and the v3 shapes stage) and its output writers."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import tomli_w

from .. import outputs as OUT
from .. import search3 as S3
from ..feasibility import Context
from ..ids import canonical_json, id_of, identity_batch, matched_fleet_key, rep_seed, snapshot_inputs, split_of
from ..legacy_pricing import read_provider, rebill_eligible
from .common import MODES, Options, PlanError, load_spec, options_dict, router_overrides, spec_hash
from .candidates import Candidate, build_context, enumerate_candidates, shape_table
from .reduction import apply_reduction, dedup_on_demand, ff_rebill_groups
from .cells import Cell, burstiness_B, expand_cells, mark_headline, refund_horizon_s, resolve_t_end, robustness_cells
from .frontier import Frontier
from .pricing import resolve_pricing
from .run_config import (HAZARD_FREE_PROCESSES, PlannedRun, ec_k_set, ec_t0, ensure_refstats,
                         normalized_placement, pd_per_instance_note, pin_run_inputs, run_config)


def _merge_ff_eligibility(meta: dict, other: dict) -> None:
    if meta.get("ff_rebill_eligible") is False or other.get("ff_rebill_eligible") is False:
        meta["ff_rebill_eligible"] = False
        meta.pop("ff_siblings", None)


def _placement_remap_key(cfg: dict) -> Optional[str]:
    p = normalized_placement(cfg)
    return None if p is None else canonical_json(p)


def resolve_run_identities(runs: Dict[str, PlannedRun], opts: Options) -> None:
    # Resolve all v3 records in one process. Keep the existing v2 keys and snapshot
    # their inputs with one cache over the entire plan.
    cache: dict = {}
    semantic = [r for r in runs.values() if r.config.get("schema") == "run.v3"]
    if semantic:
        configs = [{k: v for k, v in r.config.items() if not k.startswith("_")} for r in semantic]
        resolved = identity_batch(configs, opts.spotlab_bin or opts.root / "bin/spotlab-run", opts.root)
        # Resolve synthetic discount siblings by (provisional key, resolved placement, rep) so
        # each sibling gets the candidate id of its physical placement (multizone.md §5).
        candidate_ids = {}
        candidate_ids_by_placement = {}
        for r, ids in zip(semantic, resolved, strict=True):
            if "candidate_key" in r.meta:
                prov = r.meta["candidate_key"]
                pkey = _placement_remap_key(r.config)
                rep = r.config.get("rep")
                candidate_ids[prov] = ids["candidate_id"]
                candidate_ids_by_placement[(prov, pkey, rep)] = ids["candidate_id"]
        for r in semantic:
            if r.config.get("pricing") == {"model": "discount"}:
                pkey = _placement_remap_key(r.config)
                rep = r.config.get("rep")
                for sibling in r.meta.get("ff_siblings", []):
                    prov = sibling["candidate_key"]
                    sibling["candidate_key"] = candidate_ids_by_placement.get(
                        (prov, pkey, rep), candidate_ids[prov]
                    )
            del runs[r.planner_key]
        for r, ids in zip(semantic, resolved, strict=True):
            key = ids["run_id"]
            if key in runs:
                if (runs[key].meta.get("ff_rebill_eligible", True)
                        != r.meta.get("ff_rebill_eligible", True)):
                    raise PlanError(f"conflicting ff_rebill_eligible for run identity {key}")
                runs[key].meta.setdefault("also_cells", []).extend(
                    [r.meta.get("paired_cell"), *r.meta.get("also_cells", [])])
            else:
                r.planner_key = r.meta["planner_key"] = key
                r.meta["candidate_key"] = ids["candidate_id"]
                if "preset" in r.meta:
                    p = r.config.get("placement") or {}
                    zones = p.get("zones") or [r.config.get("zone")]
                    r.meta["matched_fleet_key"] = matched_fleet_key(
                        ids["r"],
                        r.meta["preset"],
                        len(zones),
                        p.get("launch", "same_zone"),
                        p.get("assign", "round_robin"),
                    )
                r.inputs = ids["inputs"]
                runs[key] = r
    for r in runs.values():
        if r.inputs is None:
            r.inputs = snapshot_inputs(r.config, opts.root, cache)


def _check_calibration(spec: dict, opts: Options, calibration: dict) -> Tuple[Optional[float], List[str]]:
    """The rate to reuse from calibration.json, and warnings. Reused only for the serving config
    it was measured on: the reference candidate's resolved [engine]/[candidate]/[roles]/
    [placement] (KV capacity included), rebuilt exactly as `calibrate` builds it (``spec``/
    ``opts``: the spec and options before any frontier rewrite). On a mismatch the rate is
    None (run_config then asks for `calibrate`)."""
    from ..calibrate import reference_run_config, serving_digest

    rate = float(calibration["lambda_s"])
    want = calibration.get("serving_digest")
    if want is None:
        return rate, ["calibration.json has no serving_digest (made before Dec 2026): reused unchecked"]
    try:
        cands = enumerate_candidates(spec, build_context(spec, opts))
        have = serving_digest(reference_run_config(spec, opts, cands, rate))
    except PlanError:
        have = None
    if have != want:
        return None, [f"calibration.json is for another serving config of the reference candidate "
                      f"({want} != {have}): not reused"]
    return rate, []


def _record_reduced(out: Path, lines: List[dict], reduced: bool) -> None:
    """``reduced.jsonl``: the lines a budget reduction drops from the previous plan.jsonl
    (accumulated over successive rule sets). Their finished runs (failure-free, measured before
    the reduction) stay this plan's for the ledger (analysis.ledger.plan_meta), while runs of
    another plan in a shared runs dir do not. A plan without reduction clears it."""
    f = out / "reduced.jsonl"
    if not reduced:
        f.unlink(missing_ok=True)
        return
    keep = {l["planner_key"] for l in lines}
    dropped: Dict[str, dict] = {}
    for src in (f, out / "plan.jsonl"):
        for t in (src.read_text().splitlines() if src.exists() else []):
            if t.strip():
                d = json.loads(t)
                if d["planner_key"] not in keep:
                    dropped.setdefault(d["planner_key"], d)
    f.write_text("".join(json.dumps(dropped[k], sort_keys=True) + "\n" for k in sorted(dropped)))


def plan(spec_path: Path, opts: Options, *, reduction: Optional[List[dict]] = None) -> dict:
    """Plans an experiment into ``opts.out``. Returns the plan summary (also written)."""
    spec = load_spec(spec_path, opts.root)
    cal = Path(opts.out) / "calibration.json"
    cal_warnings: List[str] = []
    if opts.calibrated_rate is None and cal.exists():
        calibration = json.loads(cal.read_text())
        if calibration.get("router_overrides", {}) == router_overrides(spec):
            # Validated before any stage uses it; ``opts`` (the caller's: `size` reads it back)
            # only ever receives a rate whose serving digest matches.
            opts.calibrated_rate, cal_warnings = _check_calibration(spec, replace(opts), calibration)
    if opts.stage not in ("main", "shapes", "frontier"):
        raise PlanError(f"stage {opts.stage!r}: 'shapes' | 'main' | 'frontier'")
    frontier = None
    if opts.stage == "frontier" or (opts.stage == "main" and "frontier" in spec):
        frontier = Frontier.read(spec)
        spec = frontier.effective_spec(spec)
        opts = replace(opts, stage="frontier")
    ctx = build_context(spec, opts)
    out = Path(opts.out)
    out.mkdir(parents=True, exist_ok=True)
    warnings: List[str] = list(cal_warnings)
    if ctx.coverage is None:
        warnings.append("no coverage data found: silicon coverage and AISim memory checks skipped (IL TOML fit only)")
    v3 = bool(spec.get("_v3"))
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
            from .. import sizing as SZ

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
    if failure_modes and frontier is None:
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
    if frontier is not None:
        if not all_cells:
            raise PlanError("[frontier] needs at least one environment/lifecycle/network cell")
        all_cells = frontier.expand(all_cells, spec["workload"], opts, warnings)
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

    input_cache = {}

    def add(cfg: dict, meta: dict, status="planned", reason=""):
        if cfg["schema"] == "run.v3":
            pin_run_inputs(cfg, opts, input_cache)
        k = id_of(cfg)
        unavailable = cfg["environment"].get("unavailable") or {}
        params = unavailable.get("params")
        if (cfg.get("outputs") or {}).get("fleet_mix") or params:
            digest = params.get("sha256") if isinstance(params, dict) else unavailable.get("params_sha256")
            meta.update(availability_scale=unavailable.get("scale", 0.0),
                        availability_params_sha=digest)
        meta = dict(meta, planner_key=k)
        if k not in runs:
            runs[k] = PlannedRun(k, status, reason, cfg, meta)
        else:  # identical config from another cell (e.g. failure-free shared across hazards)
            _merge_ff_eligibility(runs[k].meta, meta)
            runs[k].meta.setdefault("also_cells", []).append(meta.get("paired_cell"))

    def base_meta(cand, cell, mode, rep):
        return {"measured_frac": cand.measured_frac(ctx.workload.get("work") or {}), "experiment": spec["name"], "mode": mode, "rep": rep, "split": split_of(rep, n_sel),
                "rep_seed": str(rep_seed(seed_base, rep)), "candidate_key": cand.key, "axes": cell.axes,
                "robustness_alt": cell.alt, "headline_cell": cell.headline,
                "regime_cycles": cell.regime_cycles, "expected_losses": cell.expected_losses,
                "B": cell.burstiness_B,
                "first_order_only": cell.first_order_only,
                **({"availability_trigger": cell.availability_trigger} if cell.availability_trigger is not None
                   and mode == "long_horizon" else {}),
                **({"frontier": cell.load} if cell.load is not None else {})}

    ff_rep, ff_sibs = ff_rebill_groups(spec, feasible) if (v3 and spec["search"].get("ff_rebill")) else ({}, {})
    provider_for_cell = cache(read_provider)
    rebill_by_ff_cell = {}
    if ff_rep and "failure_free" in modes:
        for cell in all_cells:
            if cell.alt:
                continue
            ff_cell = cell.ff_key(cell.t_end_s)
            if rebill_by_ff_cell.get(ff_cell) is False:
                continue
            resolved = dict(spec, **cell.sections(False))
            resolved.pop("robustness", None)
            resolved.pop("pricing", None)  # expand_cells moved the axis into the resolved environment
            rebill_by_ff_cell[ff_cell] = rebill_eligible(resolved, provider_for_cell(cell.provider))
    ec = (spec["runs"].get("event_conditioned") or {}) if "event_conditioned" in modes else {}
    h_rec = float(ec.get("h_rec_s", 3600))

    has_spot_candidates = any(c.spot_fleet() for c in space)

    def pricing_horizon(cell):
        w = spec["windows"]
        workload = cell.workload if cell.workload is not None else spec["workload"]
        tail_cap = float(w.get("max_tail_s", 7 * 86400.0))
        tails = []
        for provider in sorted({cell.provider, cell.base_provider or cell.provider}):
            refund = refund_horizon_s(Path(provider))
            tail = (min(tail_cap, max(refund, float(w.get("t_sess_max_s", 3600.0))))
                    if (workload.get("composition") or {}).get("op") == "sessions" else tail_cap)
            tails.append(tail)
        warm = float(w.get("t_warm_s", 0))
        cost_window = (warm, cell.t_end_s)
        regular_arm = (("failure_free" in modes and not cell.alt)
                       or ("long_horizon" in modes and not cell.first_order_only and has_spot_candidates))
        end = cell.t_end_s if regular_arm else 0.0
        if "event_conditioned" in modes and has_spot_candidates and (
                not cell.alt or (cell.availability_bracket and cell.alt.startswith(("availability=", "unavailable_scale=")))):
            # The injected time lies below this schedule bound for every k/j,
            # including k values discovered later by reference statistics.
            event_end = (warm + refund_horizon_s(Path(cell.provider))
                         + float(ctx.workload.get("duration_s") or 86400.0) + h_rec)
            end = max(end, event_end)
            cost_window = None
        return (end or cell.t_end_s) + max(tails), cost_window

    resolve_pricing(all_cells, spec, opts, universe, pricing_horizon)

    for cell in all_cells:
        # Failure-free projections can alias across availability cells. Apply the conservative
        # decision to every alias before suppression so even headline-only siblings get real runs.
        ff_cell = cell.ff_key(cell.t_end_s)
        rep_of_cell = ff_rep if rebill_by_ff_cell.get(ff_cell) else {}
        ec_here = "event_conditioned" in modes and (
            not cell.alt or (cell.availability_bracket and cell.alt.startswith(("availability=", "unavailable_scale="))))
        if ec_here and cell.availability_p90_s is not None and "unavailable" in cell.environment:
            scaled_p90 = cell.availability_p90_s * cell.environment["unavailable"]["scale"]
            if h_rec < scaled_p90:
                warnings.append(f"event_conditioned cell {cell.key}: h_rec_s {h_rec:g} < scaled availability p90 {scaled_p90:g}")
        for cand in feasible:
            in_scope = cand.scope != "headline" or bool(cell.headline)
            ff_here = in_scope or frontier is not None
            if rep_of_cell:
                # Lever 1 (search-v3 §3.10): one failure-free run per serving group, planned on
                # its representative when any member is in scope at this cell.
                ff_here = rep_of_cell.get(cand.key) == cand.key and any(
                    frontier is not None or m.scope != "headline" or bool(cell.headline)
                    for m in ff_sibs[cand.key] + [cand])
            if "failure_free" in modes and not cell.alt and ff_here:
                for rep in reps:
                    cfg = run_config(spec, cand, cell, "failure_free", rep, universe, opts, cell.t_end_s)
                    m = base_meta(cand, cell, "failure_free", rep)
                    m.update(cell=ff_cell, paired_cell=cell.key if failure_modes else "",
                             axes={k: v for k, v in cell.axes.items() if not k.startswith("environment.")
                                   or k in ("environment.discount", "environment.pricing")})
                    if rep_of_cell:
                        siblings = ff_sibs[cand.key]
                        if cell.price_starts:
                            siblings = [x for x in siblings
                                        if frontier is not None or x.scope != "headline" or cell.headline]
                        m["ff_siblings"] = [{"candidate_key": x.key, "table": x.table} for x in siblings]
                    elif ff_rep:
                        m["ff_rebill_eligible"] = False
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
            if ec_here and not spot_free:
                age_file = None
                if cell.ec_hazard:
                    ref_cfg = run_config(spec, cand, cell, "long_horizon", 0, universe, opts, cell.t_end_s)
                    if ref_cfg["schema"] == "run.v3":
                        ref_cfg.pop("pricing", None)
                        ref_cfg.pop("t0_utc", None)
                        pin_run_inputs(ref_cfg, opts, input_cache)
                    age_file = ensure_refstats(ref_cfg, out, opts, ctx.variant_of(cand.variant).model.weight_bytes)
                    refstats.setdefault(cell.key, {})[cand.key] = str(age_file)
                t0_per_k = int(ec.get("t0_per_k", 30))
                half = t0_per_k // 2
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
                candidate_for_pair = cand.key
                if cell.resolved_pricing is not None or any("market_mix" in cand.table[r] for r in cand.roles):
                    candidate_for_pair = id_of({"candidate": cand.v3_table(),
                                                "spec": {r: rc.spec for r, rc in sorted(cand.roles.items())}})
                for k in ks:
                    for j in range(t0_per_k):
                        split = "selection" if j < half else "heldout"
                        rep = (j % max(n_sel, 1)) if split == "selection" else n_sel + ((j - half) % max(n_ho, 1))
                        t0 = ec_t0(rep_seed(seed_base, rep), int(k), j, lo, lo + period)
                        window = (t0 - h_ref, t0 + h_rec)  # arch §6.4 cost window
                        pair_id = id_of({"cand": candidate_for_pair, "cell": cell.ec_base_key, "k": int(k), "j": j})
                        for arm in ("base", "event"):
                            cfg = run_config(spec, cand, cell, "event_conditioned", rep, universe, opts, window[1])
                            cfg["split"] = split
                            cfg["windows"]["t_warm_s"] = float(window[0])
                            cfg["environment"] = cell.ff_env_section() if arm == "base" else cell.ec_env_section(k, j, t0)
                            pricing = cfg["environment"].pop("pricing", None)
                            if arm == "event" and age_file is not None:
                                cfg["environment"]["process"]["age_file"] = str(age_file)
                            pair = {"pair_id": pair_id, "arm": arm, "k": int(k), "t0_index": int(j), "t0_s": float(t0),
                                    "h_rec_s": h_rec}
                            cfg["pair"] = dict(pair)  # run.v2 [pair] → manifest.pair
                            m = base_meta(cand, cell, "event_conditioned", rep)
                            m.update(cell=cell.ec_key if arm == "event" else cell.ec_base_key,
                                     ff_cell=cell.ff_key(cell.t_end_s), split=split,
                                     pair=dict(pair, cost_window=list(window)))
                            if cell.availability_bracket and arm == "event":
                                if "unavailable" in cfg["environment"]:
                                    m["availability_trigger"] = cell.availability_trigger
                                ec_env = cfg["environment"] if pricing is None else dict(cfg["environment"], pricing=pricing)
                                m["ec_key"] = id_of({"base": cell.ec_base_key, "environment": ec_env})
                            if age_file is not None:
                                m["refstats"] = str(age_file)
                            if ec_unsupported:
                                add(cfg, m, "unsupported", ec_unsupported)
                            else:
                                add(cfg, m)
    resolve_run_identities(runs, opts)
    # Frontier splice validation uses each derived trace's duration in workload_section.
    dur = ctx.workload.get("duration_s") if frontier is None else None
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
    _record_reduced(out, lines, bool(reduction))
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
    if OUT.spec_passes(spec):
        summary["passes"] = True
    if v3:
        summary.update(schema_in=S3.V3_SCHEMA, stage="main", dominance=dom_log,
                       n_shapes=len(shapes), n_shapes_feasible=sum(sh.feasible for sh in shapes),
                       sizing_hash=(sizing or {}).get("_hash"), ff_rebill=bool(ff_rep),
                       spotlab_run_sha256=(sizing or {}).get("spotlab_run_sha256"),
                       n_headline_only=sum(1 for c in feasible if c.scope == "headline"))
        if pd_per_instance_note(spec, feasible):
            warnings.append(pd_per_instance_note(spec, feasible))
    if frontier is not None:
        sim_hours = sum(l["horizon_s"] for l in lines if l["status"] == "planned") / 3600
        summary.update(stage="frontier", outputs="standard",
                       frontier={"points": [p.meta() for p in frontier.points], "hazards": frontier.hazards,
                                 "sec_per_sim_hour": frontier.sec_per_sim_hour,
                                 "estimated_cpu_hours": sim_hours * frontier.sec_per_sim_hour / 3600})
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


def shape_universe(shapes: List[S3.Shape], zone: str) -> List[str]:
    types = sorted({sh.rc.instance_type for sh in shapes if sh.result.ok})
    return sorted(f"{t}|{zone}|{m}" for t in types for m in ("spot", "on_demand"))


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
    if OUT.spec_passes(spec):
        doc["passes"] = True
    (out / "shapes.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    doc["rows"] = shape_rows
    return doc
