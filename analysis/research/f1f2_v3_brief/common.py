"""Shared loaders and helpers for the F1/F2 v3 research scripts.

Read-only over a SpotLab runs directory (summary.json per run dir, index.jsonl for meta) plus the
plan's candidates.parquet. Works for both the phase-1 failure-free dir (ff/) and the phase-2
long-horizon dir (runs/), and for older experiments without index.jsonl (falls back to the plan's
plan.jsonl keyed by run dir name / planner_key).

Run with the repo venv from the spot-lab-f1f2 checkout, e.g.
  cd /home/agent/workspace/spot-lab-f1f2
  /home/agent/workspace/spot-lab/.venvs/tools/bin/python <scratch>/f1-research/phase1_deep.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if not __package__:  # The research scripts also run directly by path.
    sys.path.insert(0, str(HERE.parents[2]))

from tools.common.run_files import read_json, read_run_index, read_toml, run_dirs

REPO = Path(os.environ.get("SPOTLAB_REPO", "/home/agent/workspace/spot-lab-f1f2"))
DEFAULT_PLAN = REPO / "burst_plans/f1f2-v3/plan"
DEFAULT_FF = REPO / "data/runs/f1f2-v3/ff"
DEFAULT_LH = REPO / "data/runs/f1f2-v3/runs"
OUT = HERE / "out"
CHARTS = HERE / "charts"

# ---------------------------------------------------------------- histogram (docs/schemas.md §6.3)
HIST_LO, HIST_SUB, NB = 1e-4, 8.0, 213
EDGES = HIST_LO * 2.0 ** (np.arange(NB + 1) / HIST_SUB)
EDGES[-1] = 1e4
MIDS = np.sqrt(EDGES[:-1] * EDGES[1:])


def hist_arr(h: dict) -> tuple[np.ndarray, float, float]:
    c = np.asarray(h.get("counts") or [0] * NB, dtype=float)
    return c, float(h.get("under", 0)), float(h.get("over", 0))


def hist_quantile(h: dict, q: float) -> float:
    """Quantile with log-linear interpolation inside the bucket (bucket width = 9% in x)."""
    c, under, over = hist_arr(h)
    n = c.sum() + under + over
    if n <= 0:
        return math.nan
    target = q * n
    if target <= under:
        return HIST_LO
    cum = under + np.cumsum(c)
    i = int(np.searchsorted(cum, target))
    if i >= NB:
        return math.inf
    prev = cum[i - 1] if i > 0 else under
    frac = (target - prev) / c[i] if c[i] > 0 else 0.5
    return float(EDGES[i] * (EDGES[i + 1] / EDGES[i]) ** frac)


def hist_frac_above(h: dict, x: float) -> float:
    """Fraction of samples > x (log-linear interpolation in the straddling bucket)."""
    c, under, over = hist_arr(h)
    n = c.sum() + under + over
    if n <= 0:
        return math.nan
    above = over + c[EDGES[:-1] >= x].sum()
    j = np.where((EDGES[:-1] < x) & (EDGES[1:] > x))[0]
    if len(j):
        j = j[0]
        f = math.log(EDGES[j + 1] / x) / math.log(EDGES[j + 1] / EDGES[j])
        above += c[j] * f
    return float(above / n)


def hist_mean(h: dict) -> float:
    c, under, over = hist_arr(h)
    n = c.sum()
    return float((c * MIDS).sum() / n) if n else math.nan


def hist_merge(hs) -> dict:
    acc = np.zeros(NB)
    u = o = 0.0
    for h in hs:
        c, a, b = hist_arr(h)
        acc += c
        u += a
        o += b
    return {"counts": acc.tolist(), "under": u, "over": o}


# ---------------------------------------------------------------- style
GPU_ORDER = ["h100_sxm", "h200_sxm", "l40s", "rtx_pro_6000_server"]
GPU_LABEL = {"h100_sxm": "H100", "h200_sxm": "H200", "l40s": "L40S", "rtx_pro_6000_server": "RTX Pro 6000"}
GPU_COLOR = {"h100_sxm": "#257de0", "h200_sxm": "#f47230", "l40s": "#00b894", "rtx_pro_6000_server": "#f2a600"}
TP_MARKER = {1: "v", 2: "s", 4: "o", 8: "D"}
INK, INK2, GRID = "#1f2328", "#59636e", "#e5e7eb"


def style():
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.labelsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2, "lines.markersize": 5,
        "legend.frameon": False, "legend.fontsize": 8, "savefig.bbox": "tight", "figure.facecolor": "white",
    })


def save(fig, name: str):
    CHARTS.mkdir(parents=True, exist_ok=True)
    p = CHARTS / f"{name}.png"
    fig.savefig(p, dpi=150)
    import matplotlib.pyplot as plt

    plt.close(fig)
    print("chart ->", p)
    return p


CAVEAT = "vLLM 0.32-class timing (AISim), TTFT compute-only (optimistic), ~1/3 of work extrapolated"


# ---------------------------------------------------------------- loaders
def load_candidates(plan: Path = DEFAULT_PLAN) -> pd.DataFrame:
    c = pd.read_parquet(plan / "candidates.parquet")
    return c.set_index("candidate_key", drop=False)


def _meta_index(runs: Path, plan: Path | None, include_sizing: bool = False) -> tuple[dict, set]:
    """(run dir name -> index entry, run dir names to skip). Meta comes from the main plan.jsonl by
    planner_key, as in the ledger (`analysis.ledger.rejoin_meta`): a sizing probe that coincides
    with a main-plan run gets that run's meta. Sizing probes outside the main plan (meta stage
    "sizing", e.g. an N_min − 1 probe) are skipped unless ``include_sizing``."""
    idx, _ = read_run_index(runs, key="dir")
    plan_lines = []
    if plan is not None and (plan / "plan.jsonl").exists():
        plan_lines = [json.loads(l) for l in (plan / "plan.jsonl").read_text().splitlines() if l.strip()]
    meta = {r.get("planner_key"): r.get("meta", {}) for r in plan_lines}
    skip = set()
    for d, e in list(idx.items()):
        k = e.get("planner_key")
        if k in meta:
            idx[d] = dict(e, meta=meta[k])
        elif (e.get("meta") or {}).get("stage") == "sizing" and not include_sizing:
            skip.add(d)
    for r in plan_lines:
        k = r.get("planner_key")
        idx.setdefault(k, {"dir": k, "meta": r.get("meta", {}), "status": r.get("status")})
    return idx, skip


def load_runs(runs: Path, plan: Path = DEFAULT_PLAN, with_instances: bool = False,
              include_sizing: bool = False) -> pd.DataFrame:
    """One row per run directory with summary.json. Columns: meta, candidate shape, bill, SLO, hist
    quantiles, plus the raw hist dicts (columns h_ttft, h_tpot, h_e2e, h_max_gap). Sizing probes
    outside the main plan are excluded unless ``include_sizing`` (`_meta_index`)."""
    runs = Path(runs)
    idx, skip = _meta_index(runs, plan, include_sizing)
    cands = load_candidates(plan) if (plan / "candidates.parquet").exists() else None
    rows = []
    for d in run_dirs(runs, by_summary=True):
        if d.name in skip:
            continue
        s = json.loads((d / "summary.json").read_text())
        cfg = read_toml(d / "run.toml", strict=True, default={})
        man = read_json(d / "manifest.json", strict=True, default={})
        meta = (idx.get(d.name) or idx.get(man.get("run_id", "")) or {}).get("meta", {})
        ag = (cfg.get("candidate") or {}).get("aggregated", {})
        env = cfg.get("environment", {})
        axes = meta.get("axes", {})
        r = dict(
            run_dir=str(d), run=d.name, mode=cfg.get("mode") or meta.get("mode"),
            status=man.get("status", "ok"), split=cfg.get("split") or meta.get("split"), rep=cfg.get("rep"),
            candidate_key=meta.get("candidate_key") or man.get("candidate_id"), cell=meta.get("cell"),
            headline_cell=meta.get("headline_cell", ""), robustness_alt=meta.get("robustness_alt", ""),
            hazard=float(axes.get("environment.h_per_instance_day", 0.0) or 0.0)
            if (env.get("process", {}).get("name", "none") != "none") else 0.0,
            process=env.get("process", {}).get("name", "none"), discount=float(env.get("discount", math.nan)),
            policy=(cfg.get("candidate") or {}).get("policy"), replace_at=(cfg.get("candidate") or {}).get("replace_at"),
            instance_type=ag.get("instance_type"), tp=ag.get("tp"), replicas=ag.get("replicas"),
            spot_fraction=ag.get("spot_fraction"), standby=ag.get("standby", 0),
            measured_frac=meta.get("measured_frac"), regime_cycles=meta.get("regime_cycles"),
            n_ff_siblings=len(meta.get("ff_siblings") or []),
            cost=s["bill"]["total"], **{f"bill_{k}": v for k, v in s["bill"].items()},
            transfer_cost=s.get("transfer_cost", 0.0),
            n_counted=s["n_counted"], completed_units=s.get("completed_units"),
            offered_tokens=s.get("offered_tokens"), completed_tokens=s.get("completed_tokens"),
            delivered_tokens=s.get("delivered_tokens"),
            backlog_q_end=s.get("backlog", {}).get("queued_at_t_end"),
            backlog_q_3q=s.get("backlog", {}).get("queued_at_last_quarter_start"),
            backlog_growing=s.get("backlog", {}).get("growing_last_quarter"),
            window_arrivals=s.get("backlog", {}).get("window_arrivals"),
            window_s=s["window"][1] - s["window"][0],
            provider_losses=sum(v.get("provider_losses", 0) for v in s.get("per_pool", {}).values()),
            pool_events=sum(v.get("pool_events", 0) for v in s.get("per_pool", {}).values()),
            spot_exposure_days=sum(v.get("exposure_instance_days", 0) for k, v in s.get("per_pool", {}).items() if k.endswith("|spot")),
            od_exposure_days=sum(v.get("exposure_instance_days", 0) for k, v in s.get("per_pool", {}).items() if k.endswith("|on_demand")),
            daily_cost_sum=sum(b.get("cost", 0) for b in s.get("daily", [])),
            wall_s=read_json(d / "timing.json", strict=True, default={}).get("wall_s"),
            migrations_attempted=(s.get("migrations") or {}).get("attempted", 0),
        )
        for L, v in (s.get("slo") or {}).items():
            r[f"n_slo__{L}"] = v["n_slo"]
            r[f"q__{L}"] = v["q"]
        for k in ("ttft", "tpot", "e2e", "max_gap"):
            h = s["hist"].get(k) or {}
            r[f"h_{k}"] = h
            for q in (0.5, 0.9, 0.99):
                r[f"{k}_p{int(q * 100)}"] = hist_quantile(h, q)
            r[f"{k}_mean"] = hist_mean(h)
            r[f"{k}_n"] = float(sum(h.get("counts") or [0]) + h.get("under", 0) + h.get("over", 0))
        if with_instances and (d / "instances.jsonl").exists():
            inst = [json.loads(x) for x in (d / "instances.jsonl").read_text().splitlines() if x.strip()]
            r["n_instance_records"] = len(inst)
            r["inst_bill_sum"] = sum(i["bill"]["total"] for i in inst)
            r["n_spot_inst"] = sum(1 for i in inst if i["market"] == "spot" and not i["standby"])
            r["n_od_inst"] = sum(1 for i in inst if i["market"] == "on_demand" and not i["standby"])
            r["n_standby_inst"] = sum(1 for i in inst if i["standby"])
        rows.append(r)
    df = pd.DataFrame(rows)
    if cands is not None and len(df):
        cols = ["aggregated_gpu", "aggregated_gpus_per_instance", "aggregated_replicas_per_instance",
                "aggregated_instances", "aggregated_gpus_total", "aggregated_on_demand_usd_per_hour",
                "aggregated_kv_tokens_per_replica", "aggregated_measured_frac", "aggregated_max_num_seqs",
                "aggregated_shape_key", "n_min_interactive", "n_min_relaxed", "headroom_labels", "fleet_n"]
        j = cands.reindex(df["candidate_key"])[cols].reset_index(drop=True)
        j.columns = [("cand_measured_frac" if c == "aggregated_measured_frac" else c.replace("aggregated_", "")) for c in cols]
        df = pd.concat([df.reset_index(drop=True), j], axis=1)
    if len(df):
        df["gpu_label"] = df["gpu"].map(GPU_LABEL)
        df["shape"] = df["gpu_label"] + " TP" + df["tp"].astype("Int64").astype(str)
        df["serving_key"] = df["shape"] + " x" + df["replicas"].astype("Int64").astype(str)
    return df


def provider_prices(provider_toml: Path = REPO / "providers/aws.toml") -> dict:
    d = tomllib.loads(Path(provider_toml).read_text())
    return {t["name"]: t for t in d.get("instance_type", [])}


def ratio_of_sums(num, den) -> float:
    den = float(np.sum(den))
    return float(np.sum(num)) / den if den > 0 else math.nan
