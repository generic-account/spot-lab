"""Ledger (arch §4.3 O2): one row per run, from `summary.json` + `manifest.json` (+ planner meta).

Input layout (written by `tools.planner.runner`):

    runs/<experiment>/index.jsonl           one line per planned run: planner_key, run_id, dir,
                                            status, reason, meta (planner axes)
    runs/<experiment>/<run_id>/             manifest.json, summary.json, timing.json, run.toml, ...
    runs/<experiment>/failed/<planner_key>/ status.json (+ stderr.log) for error / infeasible

Run directories without an index entry are also picked up (manifest only, no planner meta).
Nested objects (histograms, daily blocks, per-pool stats, the event block) are stored as JSON
strings so the Parquet schema stays flat and stable.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

from tools.common.run_files import read_json as _read_json, read_run_index, read_toml as _read_toml, run_dirs
from tools.planner.layout import MarketCounts

from .recovery import clusters_for_run, victim_summary

HIST_KEYS = ("ttft", "tpot", "max_gap", "e2e")
BILL_KEYS = ("serving", "idle", "standby", "startup", "noticed", "refunded", "transfer", "total")


def candidate_columns(cand: dict, roles: Optional[dict] = None) -> dict:
    """Ledger candidate columns, including the realized active spot share of explicit mixes.

    Standby fleets using multiple markets have standby_market "mixed".
    With the `[roles]` table, include `<role>_spec` ("<method>-<nextn>" or "off").
    """
    out = {"policy": cand.get("policy"), "pd_ratio": cand.get("pd_ratio") or "",
           "replace_at": cand.get("replace_at") or ("kill" if cand.get("policy") in ("drain", "replay", "vllm_restart", "pp_shrink_restart", "pp_spotserve") else "")}
    # experiment.v3 identity keys (search-v3 §3.0); omitted at their defaults.
    out["variant"] = cand.get("variant") or ""
    out["scheduler_profile"] = cand.get("scheduler_profile") or "vllm_default"
    for role in ("aggregated", "prefill", "decode"):
        rc = cand.get(role)
        if not rc:
            continue
        for k in ("instance_type", "tp", "ep", "pp", "replicas", "spot_fraction", "standby", "standby_market"):
            if k in rc:
                out[f"{role}_{k}"] = rc[k]
        if rc.get("multi_instance", cand.get("multi_instance")) == "pp":
            out[f"{role}_multi_instance"] = "pp"
        if "market_mix" in rc:
            counts = MarketCounts.from_mix(rc["market_mix"])
            active_count = counts.total("active")
            if active_count:
                out[f"{role}_spot_fraction"] = counts.count("active", "spot") / active_count
            out[f"{role}_standby"] = counts.total("standby")
            markets = counts.markets("standby")
            if markets:
                out[f"{role}_standby_market"] = markets[0] if len(markets) == 1 else "mixed"
        if roles is not None:
            s = (roles.get(role) or {}).get("spec")
            out[f"{role}_spec"] = f"{s['method']}-{int(s['nextn'])}" if s else "off"
    return out


def summary_columns(s: dict) -> dict:
    out = {}
    from tools.common.outputs_schema import role_replica_summaries

    # Per-role replica summary (`summary.replicas`; `summary.pp` of outputs.v2 runs reads the same).
    for role, rep in role_replica_summaries(s).items():
        pfx = f"replicas_{role}_"
        out[pfx + "planned_width"] = rep["planned_width"]
        out[pfx + "orphaned_replica_s"] = rep["orphaned_replica_s"]
        out[pfx + "reconfiguring_replica_s"] = rep["reconfiguring_replica_s"]
        out[pfx + "degraded_replica_s"] = rep["degraded_replica_s"]
        out[pfx + "reload"] = rep["reload"]
        for width, seconds in rep["serving_replica_s_by_p"].items():
            out[f"{pfx}serving_p{width}_replica_s"] = seconds
    det = s.get("detection")
    if det:
        for k in ("deferred_kills", "routed_to_dead", "failed_at_detect"):
            out[f"detection_{k}"] = det[k]
    w = s.get("window") or [math.nan, math.nan]
    out["t_warm_s"], out["t_end_s"] = float(w[0]), float(w[1])
    bill = s.get("bill") or {}
    for k in BILL_KEYS:
        out[f"bill_{k}"] = float(bill.get(k, 0.0) or 0.0)
    out["transfer_cost"] = float(s.get("transfer_cost", 0.0) or 0.0)
    # Transfer is part of the cost (finding 8). bill.total includes it when the bill itemizes
    # `transfer`; older summaries billed it apart (transfer_cost only).
    out["cost"] = out["bill_total"] if "transfer" in bill else out["bill_total"] + out["transfer_cost"]
    for k in ("n_counted", "turns_counted", "offered_tokens", "completed_tokens"):
        out[k] = int(s.get(k, 0) or 0)
    for name, v in (s.get("slo") or {}).items():
        out[f"n_slo__{name}"] = int(v.get("n_slo", 0))
        out[f"n_slo_turns__{name}"] = int(v.get("n_slo_turns", 0))
        out[f"q__{name}"] = float(v.get("q", 0.0))
    sec = s.get("secondary") or {}
    # summary.v1 carries only the ratios; recover the additive counts for ratio-of-sums
    # aggregation (exact up to float rounding; None when the denominator was 0).
    for key, col in (("usd_per_completed_unit", "completed_units"), ("usd_per_delivered_token", "delivered_tokens")):
        r = sec.get(key)
        if r is None:
            out[col] = 0.0  # Rust writes null iff the denominator is 0
        elif r > 0:
            out[col] = float(round(out["cost"] / r))
        else:
            out[col] = math.nan  # zero cost: the count is not recoverable from the ratio
        out[key] = float(r) if r is not None else math.nan
    exp = losses = evs = sexp = slosses = 0.0
    for pool, v in (s.get("per_pool") or {}).items():
        e = float(v.get("exposure_instance_days", 0.0))
        l = float(v.get("provider_losses", 0))
        exp += e
        losses += l
        evs += float(v.get("pool_events", 0))
        if pool.endswith("|spot"):
            sexp += e
            slosses += l
    out.update(
        exposure_instance_days=exp,
        provider_losses=losses,
        pool_events=evs,
        spot_exposure_instance_days=sexp,
        realized_hazard=(slosses / sexp) if sexp > 0 else math.nan,
    )
    hist = s.get("hist") or {}
    for k in HIST_KEYS:
        out[f"hist_{k}"] = json.dumps(hist.get(k) or {}, separators=(",", ":"))
    out["daily"] = json.dumps(s.get("daily") or [], separators=(",", ":"))
    out["per_pool"] = json.dumps(s.get("per_pool") or {}, separators=(",", ":"), sort_keys=True)
    out["event"] = json.dumps(s.get("event"), separators=(",", ":"))
    stream = s.get("event_stream")
    if stream is not None:
        out["event_stream_sha256"] = stream.get("sha256")
        # availability.md §6.3 event-stream check (analysis.avail_rules) compares cutoff and count too.
        out["event_stream_cutoff_s"] = stream.get("cutoff_s")
        out["event_stream_n_events"] = stream.get("n_events")
    fleet_mix = s.get("fleet_mix")
    if fleet_mix is not None:
        out["fleet_mix"] = json.dumps(fleet_mix, separators=(",", ":"), sort_keys=True)
        fallback = 0.0
        counts = dict.fromkeys(REBALANCE_COUNTERS, 0)
        for role in ("aggregated", "prefill", "decode"):
            mix = fleet_mix.get(role)
            if mix is None:
                continue
            out[f"realized_spot_share_{role}"] = mix.get("realized_spot_share")
            out[f"deficit_s_{role}"] = mix.get("deficit_s")
            fallback += mix.get("od_fallback_instance_s", 0.0)
            for name, count in (mix.get("rebalance") or {}).items():
                if name in counts:
                    counts[name] += count
        out["od_fallback_instance_s"] = fallback
        out.update({f"rebalance_{name}": count for name, count in counts.items()})
    subwindows = s.get("subwindows")
    if subwindows is not None:
        out["subwindow_s"] = subwindows.get("subwindow_s")
        out["subwindow_residual_cost"] = subwindows.get("residual_cost")
        # Keep arbitrary-length window series as JSON, just like daily blocks.
        items = subwindows.get("items", [])
        out["subwindows"] = json.dumps(items, separators=(",", ":"))
        out["subwindow_n_counted"] = json.dumps([i.get("n_counted") for i in items], separators=(",", ":"))
        out["subwindow_n_slo"] = json.dumps([i.get("n_slo") for i in items], separators=(",", ":"))
    return out


def component_columns(m: dict) -> dict:
    """Environment / provider descriptors from ``manifest.components`` (needed to place runs that
    have no planner meta, e.g. hand-made run directories, on F1/F4/F6 axes)."""
    comp = m.get("components") or {}
    proc = comp.get("process") or {}
    spec = proc.get("spec") or {}
    h = spec.get("h_per_instance_day")
    if h is None:
        h = proc.get("market_h_per_instance_day")
    if h is None:
        vals = [v for k, v in (proc.get("declared_hazard_per_instance_day") or {}).items()
                if k.endswith("|spot") and v is not None]
        h = max(vals) if vals else None
    files = proc.get("files") or []
    prov = comp.get("provider") or {}
    avail = comp.get("availability") or {}
    out = {
        "process_name": proc.get("name"),
        "h_declared": float(h) if h is not None else (0.0 if proc.get("name") == "none" else math.nan),
        "trace_file": Path(files[0]["file"]).stem if files and files[0].get("file") else None,
        "trace_semantics": files[0].get("semantics") if files else None,
        "victim_model": comp.get("victim"),
        "availability_name": avail.get("name") if isinstance(avail, dict) else avail,
        "notice_lead_s": (avail.get("spec") or {}).get("nominal_lead_s") if isinstance(avail, dict) else None,
        "provider_discount": prov.get("discount"),
        "notice_override": json.dumps(prov.get("notice_override")) if prov.get("notice_override") is not None else None,
        "provider_file": Path(prov["file"]).stem if prov.get("file") else None,
    }
    return out


def config_columns(cfg: dict) -> dict:
    """Network / lifecycle descriptors and ``env_key``: a hash of the run config without the
    candidate, engine, replication and bookkeeping fields (the cell of a run without planner
    meta); ``slice_key`` additionally drops the ``[environment]`` section."""
    import hashlib

    net = cfg.get("network") or {}
    lc = cfg.get("lifecycle") or {}
    wsrc = net.get("weight_source_per_client_gbps", net.get("weight_source_gbps"))
    rest = {k: v for k, v in cfg.items() if k not in ("candidate", "rep", "split", "seed_base", "experiment", "mode",
                                                      "runs", "pair", "schema", "engine", "timing")}
    return {
        "weight_source_gbps": float(wsrc) if isinstance(wsrc, (int, float)) else (str(wsrc) if wsrc is not None else None),
        "weight_source_aggregate_gbps": str(net.get("weight_source_aggregate_gbps")) if net.get("weight_source_aggregate_gbps") is not None else None,
        "loader": net.get("loader"),
        "standby_weights_resident": lc.get("standby_weights_resident"),
        "env_key": hashlib.sha256(json.dumps(rest, sort_keys=True, default=str).encode()).hexdigest()[:16],
        # env_key without the environment (process) section: runs that differ only in the
        # environment model share a slice (one F1 curve family per slice)
        "slice_key": hashlib.sha256(json.dumps({k: v for k, v in rest.items() if k != "environment"},
                                               sort_keys=True, default=str).encode()).hexdigest()[:16],
    }


def _meta_columns(meta: dict) -> dict:
    out = {}
    for k, v in (meta or {}).items():
        if isinstance(v, (dict, list)):
            out[f"meta_{k}"] = json.dumps(v, sort_keys=True, separators=(",", ":"))
        else:
            out[f"meta_{k}"] = v
    for k, v in ((meta or {}).get("axes") or {}).items():
        out[f"axis_{k}"] = v if not isinstance(v, (dict, list)) else json.dumps(v, sort_keys=True)
    return out


# availability.md §5 summary.fleet_mix rebalance counters.
REBALANCE_COUNTERS = ("prespin_started", "committed", "committed_od_terminated", "abandoned", "drained",
                      "drain_timeouts", "drain_interrupted", "adopted_as_recovery", "probe_deferred_deficit",
                      "probe_deferred_budget")


def _params_default_trigger(path) -> str | None:
    """`defaults.trigger` of the env.availability params file (None when unreadable)."""
    try:
        return (json.loads(Path(path).read_bytes()).get("defaults") or {}).get("trigger")
    except (OSError, ValueError, AttributeError):
        return None


def availability_columns(meta: dict, cfg: dict) -> dict:
    unavailable = (cfg.get("environment") or {}).get("unavailable") or {}
    if unavailable.get("params"):
        return {
            "availability_scale": unavailable.get("scale", 1.0),
            "availability_params_sha": unavailable.get("params_sha256"),
            "availability_trigger": unavailable.get("trigger") or meta.get("availability_trigger")
            or _params_default_trigger(unavailable["params"]),
        }
    if (cfg.get("outputs") or {}).get("fleet_mix"):
        return {"availability_scale": None, "availability_params_sha": None, "availability_trigger": None}
    return {k: meta[k] for k in ("availability_scale", "availability_params_sha", "availability_trigger") if k in meta}


def row_for_run(run_dir: Path, entry: Optional[dict] = None) -> dict:
    entry = entry or {}
    row = {
        "planner_key": entry.get("planner_key"),
        "status": entry.get("status"),
        "reason": entry.get("reason") or "",
        "run_dir": str(run_dir),
    }
    meta = entry.get("meta") or {}
    row.update(_meta_columns(meta))
    row["measured_frac"] = meta.get("measured_frac")  # extrapolation label (null = unknown)
    m = _read_json(run_dir / "manifest.json")
    if m:
        row.update(
            run_id=m.get("run_id"),
            experiment=m.get("experiment"),
            candidate_id=m.get("candidate_id"),
            env_id=m.get("env_id"),
            mode=m.get("mode"),
            rep=m.get("rep"),
            split=m.get("split"),
            timing_model=m.get("timing_model") or (m.get("commits") or {}).get("timing_model"),  # top level; commits (old)
        )
        if row["status"] is None:
            row["status"] = m.get("status")
        pair = m.get("pair") or meta.get("pair") or {}  # planner meta until the manifest carries it
        for k in ("pair_id", "arm", "k", "t0_s", "t0_index"):
            row[k] = pair.get(k)
        cw = pair.get("cost_window")
        row["cost_window"] = json.dumps(cw) if cw is not None else None
        row["rep_seed"] = str((m.get("seeds") or {}).get("run", ""))
        row.update(component_columns(m))
    else:
        for k in ("experiment", "mode", "rep", "split", "candidate_id", "env_id"):
            row.setdefault(k, meta.get(k))
        row["run_id"] = entry.get("run_id")
        pair = meta.get("pair") or {}
        for k in ("pair_id", "arm", "k", "t0_s", "t0_index"):
            row[k] = pair.get(k)
    cfg = _read_toml(run_dir / "run.toml") or {}
    if cfg.get("candidate"):
        row.update(candidate_columns(cfg["candidate"], cfg.get("roles") or {}))
    if cfg:
        row.update(config_columns(cfg))
    row.update(availability_columns(meta, cfg))
    rc = clusters_for_run(run_dir)
    row["recovery"] = json.dumps(rc, separators=(",", ":")) if rc is not None else None
    if rc is not None:
        row.update(victim_summary(rc))
    s = _read_json(run_dir / "summary.json")
    if s:
        row.update(summary_columns(s))
    t = _read_json(run_dir / "timing.json")
    if t:
        row["wall_s"] = t.get("wall_s")
        row["sim_s"] = t.get("sim_s")
        row["peak_rss_kib"] = t.get("peak_rss_kib")
        sim_h = (t.get("sim_s") or 0) / 3600.0
        row["sec_per_sim_hour"] = (t["wall_s"] / sim_h) if sim_h > 0 and t.get("wall_s") else math.nan
        hz = row.get("t_end_s", math.nan) / 3600.0
        row["sec_per_horizon_hour"] = (t["wall_s"] / hz) if hz and hz > 0 and t.get("wall_s") else math.nan
    return row


def read_index(runs_dir: Path) -> List[dict]:
    latest, _ = read_run_index(runs_dir, recover_tail=True)
    return [latest[k] for k in sorted(latest)]


class MixedTimingModelError(ValueError):
    pass


def check_timing_model(df: pd.DataFrame) -> None:
    """Every run of one experiment must use the same timing model (``manifest.commits.timing_model``):
    a run that silently fell back to roofline timing must not be compared with AISim-priced runs.
    Called by every report / figure path (not by ``build``: the ledger of a mixed experiment can
    still be built and inspected)."""
    if not len(df) or "timing_model" not in df.columns:
        return
    exp = df["experiment"] if "experiment" in df.columns else pd.Series("", index=df.index)
    for e, g in df.groupby(exp.fillna(""), sort=True):
        tm = sorted(set(g["timing_model"].dropna().astype(str)))
        if len(tm) > 1:
            raise MixedTimingModelError(f"experiment {e!r}: runs with timing models {tm} "
                                        f"({g['timing_model'].value_counts().to_dict()})")


class MultiplePlansError(ValueError):
    pass


def find_plan_dir(runs_dir: Path, entries: List[dict]) -> Optional[Path]:
    """The one plan of a runs dir: the runner records ``plan_dir`` in each index entry (only
    those that exist here count: a burst worker's paths do not); else the conventional sibling
    ``<runs>/../plan``. Entries recorded by several plans raise MultiplePlansError (name one, as
    `merge-runs --plan` does)."""
    recorded = sorted({Path(e["plan_dir"]).resolve() for e in entries
                       if e.get("plan_dir") and (Path(e["plan_dir"]) / "plan.jsonl").is_file()})
    if len(recorded) > 1:
        raise MultiplePlansError(f"{runs_dir}: index entries of several plans ({', '.join(map(str, recorded))}); "
                                 "pass --plan")
    if recorded:
        return recorded[0]
    p = Path(runs_dir).parent / "plan"
    return p if (p / "plan.jsonl").exists() else None


REDUCED = "reduced.jsonl"


def plan_meta(plan_dir) -> Optional[dict]:
    """planner_key -> meta of a plan dir, or merged over a list of plan dirs (e.g. base and
    extension plans). A key in several dirs keeps the first dir's meta (the extension plan repeats
    the base reps; their run identity is checked by analysis.avail_grid.load_plan_lines)."""
    if isinstance(plan_dir, (list, tuple)):
        parts = [m for m in (plan_meta(d) for d in plan_dir) if m is not None]
        if not parts:
            return None
        out = {}
        for m in parts:
            for k, v in m.items():
                out.setdefault(k, v)
        return out
    if plan_dir is None or not (Path(plan_dir) / "plan.jsonl").exists():
        return None
    out = {}
    # reduced.jsonl: runs a budget reduction removed from plan.jsonl (tools/planner/plan/stages.py);
    # their finished runs (e.g. failure-free) stay this plan's.
    for name in ("plan.jsonl", REDUCED):
        f = Path(plan_dir) / name
        for l in (f.read_text().splitlines() if f.exists() else []):
            if l.strip():
                d = json.loads(l)
                out.setdefault(d["planner_key"], d.get("meta") or {})
    return out


def rejoin_meta(entries: List[dict], meta: Optional[dict], *, strict: bool = False) -> List[dict]:
    """search-v3 §3.11.4: meta comes from the main plan.jsonl by planner_key, not from the
    executing index entry (a sizing probe that coincides with a main failure-free run gets the
    main run's meta). Sizing probes not in the main plan are dropped: an N_min − 1 probe must not
    become a candidate (e.g. pass the relaxed SLO and become c_A). Without a main plan, sizing
    rows are dropped and other entries keep their own meta. ``strict`` (`_discover_runs`, whenever
    a plan is known): every entry outside the plan is dropped. A shared runs dir may hold another plan's runs of the same
    candidate, cell and rep under another serving config (e.g. KV capacity), which must not pool
    with this plan's."""
    out = []
    for e in entries:
        k = e.get("planner_key")
        if meta is not None and k in meta:
            e = dict(e, meta=meta[k])
        elif (strict and meta is not None) or (e.get("meta") or {}).get("stage") == "sizing":
            continue
        out.append(e)
    return out


def _discover_runs(runs_dir: Path, plan_dir, *, require_summary: bool = False):
    """Yield indexed entries first, then unindexed manifest directories.

    Outputs only uses unindexed directories with a summary and deduplicates resolved paths.
    """
    entries = read_index(runs_dir)
    if plan_dir is None:
        plan_dir = find_plan_dir(runs_dir, entries)
    else:
        for d in (plan_dir if isinstance(plan_dir, (list, tuple)) else [plan_dir]):
            if not (Path(d) / "plan.jsonl").is_file():
                raise FileNotFoundError(f"plan dir {d}: no plan.jsonl")
    meta = plan_meta(plan_dir)
    # Entries dropped by rejoin_meta (sizing probes, other plans' runs) must stay excluded from
    # the unindexed scan.
    seen = {(runs_dir / e["dir"]).resolve() for e in entries if e.get("dir")}
    for e in rejoin_meta(entries, meta, strict=True):
        yield e, (runs_dir / e["dir"] if e.get("dir") else None)
    for d in run_dirs(runs_dir):
        resolved = d.resolve()
        if resolved not in seen and (not require_summary or (d / "summary.json").exists()):
            yield None, d
            if require_summary:
                seen.add(resolved)


def build(runs_dir: Path, plan_dir=None, *, rebill: bool = True) -> pd.DataFrame:
    """Ledger rows of a runs dir. ``plan_dir``: the main plan whose meta the rows carry, or a list
    of plan dirs whose meta is merged (default: the one plan found from the index, `find_plan_dir`).
    Indexed rows are scoped to the plan's planner keys (plan.jsonl and reduced.jsonl): a runs dir
    shared with another plan (e.g. the same candidate under another KV capacity) never pools. ``rebill``: add the failure-free re-billed rows of
    ff_rebill siblings (analysis.ff_rebill)."""
    rows = []
    for e, d in _discover_runs(Path(runs_dir), plan_dir):
        if d is None:
            # Never launched (e.g. skipped: failure-free infeasible). Kept as a non-ok row so the
            # estimators see the candidate's missing replication (no survivorship bias).
            row = {"planner_key": e.get("planner_key"), "status": e.get("status"),
                   "reason": e.get("reason") or "", "run_dir": None, "run_id": None}
            meta = e.get("meta") or {}
            row.update(_meta_columns(meta))
            row.update(availability_columns(meta, {}))
            for k in ("experiment", "mode", "rep", "split"):
                row[k] = meta.get(k)
            rows.append(row)
            continue
        rows.append(row_for_run(d, e))
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["planner_key", "run_id"], na_position="last", kind="stable").reset_index(drop=True)
    if rebill and len(df):
        from .ff_rebill import expand

        df = expand(df)
    return df


def write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def main(argv: Optional[Iterable[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Build ledger.parquet from a runs/<experiment> directory")
    ap.add_argument("runs_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="default: <runs_dir>/ledger.parquet")
    ap.add_argument("--plan", type=Path, action="append", default=[],
                    help="plan dir the rows are scoped to (repeatable: base + extension plans); default: auto")
    a = ap.parse_args(list(argv) if argv is not None else None)
    df = build(a.runs_dir, plan_dir=(a.plan[0] if len(a.plan) == 1 else a.plan) or None)
    out = a.out or a.runs_dir / "ledger.parquet"
    write(df, out)
    print(f"{len(df)} rows -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
