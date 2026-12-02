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

HIST_KEYS = ("ttft", "tpot", "max_gap", "e2e")
BILL_KEYS = ("serving", "idle", "standby", "startup", "noticed", "refunded", "transfer", "total")


def _read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _read_toml(p: Path):
    try:
        import tomllib

        return tomllib.loads(p.read_text())
    except (OSError, ValueError):
        return None


def candidate_columns(cand: dict) -> dict:
    out = {"policy": cand.get("policy"), "pd_ratio": cand.get("pd_ratio") or "",
           "replace_at": cand.get("replace_at") or ""}
    for role in ("aggregated", "prefill", "decode"):
        rc = cand.get(role)
        if not rc:
            continue
        for k in ("instance_type", "tp", "ep", "replicas", "spot_fraction", "standby", "standby_market"):
            if k in rc:
                out[f"{role}_{k}"] = rc[k]
    return out


def summary_columns(s: dict) -> dict:
    out = {}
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
    return out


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
    else:
        for k in ("experiment", "mode", "rep", "split", "candidate_id", "env_id"):
            row.setdefault(k, meta.get(k))
        row["run_id"] = entry.get("run_id")
        pair = meta.get("pair") or {}
        for k in ("pair_id", "arm", "k", "t0_s", "t0_index"):
            row[k] = pair.get(k)
    cfg = _read_toml(run_dir / "run.toml") or {}
    if cfg.get("candidate"):
        row.update(candidate_columns(cfg["candidate"]))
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
    p = runs_dir / "index.jsonl"
    if not p.exists():
        return []
    latest = {}
    for line in p.read_text().splitlines():
        if line.strip():
            e = json.loads(line)
            latest[e["planner_key"]] = e  # last write wins (resumed runs append)
    return [latest[k] for k in sorted(latest)]


def build(runs_dir: Path) -> pd.DataFrame:
    runs_dir = Path(runs_dir)
    rows = []
    seen = set()
    for e in read_index(runs_dir):
        d = runs_dir / e["dir"] if e.get("dir") else None
        if d is None:
            # Never launched (e.g. skipped: failure-free infeasible). Kept as a non-ok row so the
            # estimators see the candidate's missing replication (no survivorship bias).
            row = {"planner_key": e.get("planner_key"), "status": e.get("status"),
                   "reason": e.get("reason") or "", "run_dir": None, "run_id": None}
            meta = e.get("meta") or {}
            row.update(_meta_columns(meta))
            for k in ("experiment", "mode", "rep", "split"):
                row[k] = meta.get(k)
            rows.append(row)
            continue
        rows.append(row_for_run(d, e))
        seen.add(d.resolve())
    for mf in sorted(runs_dir.glob("*/manifest.json")):
        if mf.parent.resolve() not in seen:
            rows.append(row_for_run(mf.parent))
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["planner_key", "run_id"], na_position="last", kind="stable").reset_index(drop=True)
    return df


def write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def main(argv: Optional[Iterable[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Build ledger.parquet from a runs/<experiment> directory")
    ap.add_argument("runs_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="default: <runs_dir>/ledger.parquet")
    a = ap.parse_args(list(argv) if argv is not None else None)
    df = build(a.runs_dir)
    out = a.out or a.runs_dir / "ledger.parquet"
    write(df, out)
    print(f"{len(df)} rows -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
