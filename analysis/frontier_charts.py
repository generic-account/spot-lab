"""Load-frontier charts and tidy CSVs (docs/design/frontier.md "Plan, outputs and analysis").

CLI::

    python -m analysis.frontier_charts RESULTS_DIR [RESULTS_DIR ...] --out FIG_DIR
        [--slo interactive] [--q-min 0.95] [--headline-hazard 9.8]
        [--compare-fitted FIG_DIR_OR_points_pooled.csv] [--fitted-h AZ=h ...]
    python -m analysis.frontier_charts FIG_DIR [FIG_DIR ...] --shape-charts-only [--out DIR]

``RESULTS_DIR`` holds one model's frontier sweep: any number of runs dirs (a dir with
``index.jsonl``; shards are merged, a planner key keeps its first ok run) and the plan dir(s)
(``plan.jsonl``) whose meta the runs rejoin. With one results dir the figures go to
``FIG_DIR``; with several, to ``FIG_DIR/<model>/``. Every chart is written as PNG (dpi 200) and
PDF, and every chart's data as CSV next to it.

Arms (one fixed colour each, on every chart)
--------------------------------------------
* ``on-demand``: all-on-demand fleets (spot fraction 0 in every role), failure-free runs. The
  planner shares these across hazards (no evictions), so the same curve is the on-demand option
  at every hazard.
* ``spot-ff``: fleets with any spot capacity (spot fraction > 0 in some role), failure-free.
* ``spot-h<h>``: the same fleets in the ``long_horizon`` runs at hazard ``h`` evictions per
  instance-day (``[frontier].hazards``; fitted ``regime_compound_k2`` process).
* ``replay-<az>``: the same fleets in ``long_horizon`` runs that replay a raw eviction trace
  (``[frontier].trace_arms``; ``axis_frontier.trace_arm``, ``skypilot-`` prefix dropped). Its
  hazard is the *realised* one in the costed window: Σ provider notices / Σ spot instance-days
  exposed (running until noticed or ended), over the arm's runs, from each run's
  ``instances.jsonl`` (`window_exposure`). It takes the colour of the fitted arm
  of the same AZ (``TRACE_FITTED_H``, overridable with ``--fitted-h``) with a hollow marker and a
  dotted line; other replay arms take slots 6-8.

A *config* is (candidate, arrival-rate multiplier, arm). Fleet type: ``on-demand`` (spot
fraction 0), ``spot`` (every role all-spot), ``mixed`` (otherwise).

Metrics (per run, from `analysis.outputs.frontier_points`; window = [t_warm, t_end))
------------------------------------------------------------------------------------
* ``user_tok_s_p50`` (x of charts 1-3, 10): per-user speed, the median of 1 / ``tpot_s`` over
  counted, completed requests with a TPOT (≥ 2 output tokens). Undefined (NaN) with no completed
  request: such a config is not plotted.
* ``tok_s_per_gpu`` (chart 1): committed output tokens per GPU-second, Σ in-window
  ``ts_fleet.committed_tokens`` / (GPUs × window seconds). GPUs = Σ roles replicas × TP × PP.
* ``cost_usd``: the window's bill, Σ in-window ``ts_role.cost_total_usd`` + ``ts_fleet.transfer_usd``.
* ``usd_per_mtok`` (chart 2): cost_usd / committed output tokens × 1e6; undefined at zero
  committed output.
* ``usd_per_request`` (chart 3): cost_usd / counted completed requests; undefined with none.
* ``ttft_p50_s``, ``ttft_p90_s``, ``tpot_p50_s``, ``tpot_p90_s``, ``completion``: latency
  quantiles over counted completed requests and the completed share of counted requests.
* ``q_<slo>``: the run's attainment of the named SLO (``slo_fail_<slo> == 0`` over counted
  requests; non-completed requests fail).

SLO-budget metrics (charts 4, 5)
--------------------------------
For a TPOT budget ``b`` (required per-user speed ``1/b`` tok/s; a fixed log grid of
``SPEED_GRID`` speeds), a request meets the budget when it is counted, completed, meets the TTFT
rule and max-gap term of ``--slo`` (``a_s + b_s_per_input_token × input``, from each run's
``run.toml``) and has ``tpot_s ≤ b`` (a null TPOT, i.e. one output token, passes, as in the
simulator). ``q(b)`` = met / counted, recomputed from ``requests.parquet``
(`analysis.outputs.recompute_slo`). A config *meets* ``b`` when its replicate-mean ``q(b) ≥
q_min``. Per arm and ``b``, the cheapest meeting config by ``usd_per_mtok`` (and, separately, by
``usd_per_request``) is plotted. The crossover for hazard ``h`` is the smallest required speed at
which the cheapest on-demand config is cheaper than the cheapest spot config at ``h`` (or no
spot config meets the budget while an on-demand one does), with every faster budget likewise.
Phase chart (5): for each (budget, hazard) cell, the winning fleet type among on-demand configs
and the spot/mixed configs at that hazard (hazard 0 row = failure-free).

Other charts
------------
* 6 eviction penalty: for the configs on the ``spot-ff`` cost envelope (chart 2), the % change of
  ``usd_per_mtok`` and of ``tpot_p90_s`` at each hazard versus the matched failure-free config
  (same candidate, load); thin line per config, bold median.
* 7 eviction anatomy: one long-horizon run with a kill in the window (prefers ``full`` outputs,
  the highest hazard, the headline config): committed tok/s, TTFT and TPOT p50/p90 of requests
  released per 30 s bin, and NIC-busy seconds per second by class (``nic_s_handoff``,
  ``nic_s_rec``, ``nic_s_wl``), from 5 min before to 15 min after the kill.
* 8 cost breakdown: $/Mtok of the cost-envelope configs split by bill category (``ts_role``
  cost columns and transfer; refunds below zero).
* 9 TTFT and TPOT CDFs of the headline config (the cheapest config at ``--headline-hazard``
  meeting ``--slo`` at q_min; fallback the cheapest spot config) failure-free vs each hazard,
  over counted requests: non-completed requests count as +inf, so a curve tops out at the
  completed share.
* 10 winning shape along each arm's cost envelope: ``shapes.csv`` and an annotated chart.
* 02b, 03b, 06b: refund-off variants of charts 2, 3 and 6. The provider model refunds an
  instance's bill when the provider kills it within its first hour; refund off charges it
  (``cost_usd + cost_refunded_usd`` over the same tokens and requests, `add_refund_off`), the
  conservative, provider-agnostic case. ``refund_share`` (per run, pooled) = refunded / gross.
* ``12_realised_losses.csv``: realised spot losses per instance-day of the fitted-hazard arms per
  (spot instance type(s), nominal hazard, replicate), from each run's ``realized_hazard``. Runs of
  one pool at one hazard and seed share an eviction history, so with few seeds the realised rate
  can be far from nominal and differ by instance type; every chart's top-right note gives the
  realised rate per type at ``--headline-hazard``, plus ``--caveat`` text if given.
* 11 trace replay vs fitted hazards (only when replay arms exist): per config, the change of
  ``usd_per_mtok`` (%), ``tok_s_per_gpu`` (%) and ``q_<slo>`` (points) versus the same
  candidate and load without evictions *of the same sweep* (replicate means), against hazard.
  Replay arms sit at their realised hazard, joined by a dotted connector to the fitted hazard of
  their AZ; fitted-arm pairs come from ``--compare-fitted`` (another run's ``points_pooled.csv``,
  paired within that sweep), else from this sweep's ``spot-h`` arms if any. Pairs whose
  failure-free config commits no output are dropped (counted in the caption); pairs whose
  failure-free config completes < ``--min-completion`` are *overloaded*, drawn grey and kept
  out of the medians: there an eviction's drain sheds queued work and can raise throughput, an
  overload artefact, not a benefit.

Saturated configs (completion < ``--min-completion``) keep their rows in every CSV with
``saturated = True``; charts 1-3 draw them grey and hollow and no envelope (hence charts 6, 8,
10) uses them. All-on-demand configs carry the policy label ``on-demand (any policy)``.

Pooling: replicates (distinct ``rep``) of a config are pooled by the mean of each per-run metric,
with min / max as ``<metric>_lo`` / ``<metric>_hi`` (error bars on envelope points where
n_reps > 1); a second row with the same (config, rep), e.g. the same on-demand sibling re-billed
from two representatives, is dropped. Envelopes (`analysis.pareto.nondominated`): upper-right
for throughput (max both), lower-right for cost (max speed, min cost), per arm, over the pooled
configs that complete at least ``--min-completion`` (default 0.95) of their counted requests:
an overloaded fleet's speed comes from its surviving requests only. Every config is still drawn
faintly. The SLO-budget charts need no such filter (unfinished requests fail the budget).
``usd_per_request`` divides the window's cost by requests *released* in the window that complete,
including those finishing in the tail after t_end, so it reads slightly low under overload.

Caveats carried on every chart: absolute costs and speeds are "vLLM 0.32-class" (AISim
calibrated timing, compute only: TTFT is optimistic); lead with relative comparisons.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import textwrap
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import outputs as O
from .figures import style as ST
from .pareto import nondominated

import matplotlib.pyplot as plt  # noqa: E402  (style selects Agg)
from matplotlib.lines import Line2D  # noqa: E402

# ------------------------------------------------------------------------------ constants
HAZ = "axis_environment.h_per_instance_day"
LOAD = "axis_frontier.arrival_rate_multiplier"
CONC = "axis_frontier.concurrency"
ROLES = ("aggregated", "prefill", "decode")
SPEED_GRID = np.round(np.geomspace(2.0, 500.0, 49), 3)  # required per-user tok/s (TPOT budget = 1/s)
HEADLINE_HAZARDS = (2.3, 9.8, 19.0)
TRACE = "axis_frontier.trace_arm"
# Fitted per-instance-day hazard of each replayed trace's AZ (the regime fits of data/env that
# HEADLINE_HAZARDS come from); --fitted-h overrides or extends it.
TRACE_FITTED_H = {"us-east-1f": 19.0, "us-east-2a": 2.3, "us-west-2c": 9.8}
DIR_MATCH = [""]  # discover(): regex on sub-directory paths ("" keeps all)
INCLUDE_PILOT = [False]  # discover(): also read pilot* sub-directories
_HDR_PAD = [0.0]  # inches of note lines under the last chart's subtitle (set by Ctx.title)
_REPLAY_H: dict = {}  # replay arm -> realised hazard, set per invocation by set_replay_hazards
COST_PARTS = ("serving", "idle", "startup", "standby", "noticed", "transfer")
METRICS = ("user_tok_s_p50", "user_tok_s_mean", "tok_s_per_gpu", "delivered_tok_s_per_gpu", "cost_usd",
           "usd_per_mtok", "usd_per_request", "ttft_p50_s", "ttft_p90_s", "tpot_p50_s", "tpot_p90_s",
           "completion", "committed_tokens", "n_counted", "n_completed", "kills",
           "usd_per_mtok_norefund", "usd_per_request_norefund", "refund_share")
REQ_COLS = ["counted", "status", "ttft_s", "tpot_s", "max_gap_s", "input_tokens", "delivered_tokens"]
REQ_BATCH = 8
# All-on-demand fleets never see an eviction, so the recovery policy is irrelevant; the planner's
# on-demand dedup keeps one policy's copy of each shape, whose label would be arbitrary.
ON_DEMAND_POLICY = "on-demand (any policy)"

# Palette: the dataviz reference palette (light mode), slots in the documented order. Checked with
# its validate_palette.js: all 8 slots pass on adjacent pairs (worst CVD ΔE 11.8, normal 20.5); the
# fleet-type trio (slots 1-3) passes on all pairs (CVD 12.6). Slots 2-5 are below 3:1 contrast on
# white, so every arm also has its own marker and dash, and every chart ships its data as CSV.
# Arms share a chart beyond the all-pairs cap of 3, hence the marker / dash encoding.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9a9a9a"
ARM_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]
ARM_DASH = ["-", "--", "-", "-.", ":", (0, (5, 1, 1, 1)), (0, (1, 1)), "--"]
FLEET_COLORS = {"on-demand": SLOTS[0], "spot": SLOTS[1], "mixed": SLOTS[2]}  # all-pairs-valid trio
NIC_CLASSES = (("nic_s_handoff", "P/D hand-off", SLOTS[5]), ("nic_s_rec", "recovery", SLOTS[6]),
               ("nic_s_wl", "weight load", SLOTS[7]))
PART_COLORS = dict(zip(COST_PARTS + ("refunded",), SLOTS[:7]))


# ------------------------------------------------------------------------------ arms
def arm_key(fleet: str, mode: str, hazard, trace=None) -> Optional[str]:
    """``on-demand`` / ``spot-ff`` / ``spot-h<h>`` / ``replay-<az>`` (None for runs outside the
    frontier arms: on-demand fleets in eviction runs duplicate the failure-free curve)."""
    if mode == "failure_free":
        return "on-demand" if fleet == "on-demand" else "spot-ff"
    if mode != "long_horizon" or fleet == "on-demand":
        return None
    if isinstance(trace, str) and trace:
        return f"replay-{trace.removeprefix('skypilot-')}"
    if hazard is not None and np.isfinite(hazard):
        return f"spot-h{_hfmt(hazard)}"
    return None


def is_eviction_arm(arm) -> bool:
    return isinstance(arm, str) and arm.startswith(("spot-h", "replay-"))


def replay_az(arm: str) -> str:
    return arm[len("replay-"):]


def window_exposure(run_dir, lo: float, hi: float) -> Tuple[float, int]:
    """(spot instance-days exposed, provider notices) within [lo, hi) from ``instances.jsonl``:
    an instance is exposed from running (else launched) until noticed or ended; a notice counts
    when the provider initiated it inside the window."""
    f = Path(run_dir) / "instances.jsonl"
    if not f.is_file():
        return math.nan, 0
    days, notices = 0.0, 0
    for line in f.read_text().splitlines():
        i = json.loads(line)
        if i.get("market") != "spot":
            continue
        start = i.get("running_s") if i.get("running_s") is not None else i.get("launched_s")
        if start is None:
            continue
        ends = [x for x in (i.get("noticed_s"), i.get("ended_s")) if x is not None]
        end = min(ends) if ends else hi
        days += max(0.0, min(end, hi) - max(start, lo)) / 86400.0
        n = i.get("noticed_s")
        if i.get("initiator") == "provider" and n is not None and lo <= n < hi:
            notices += 1
    return days, notices


def set_replay_hazards(P: pd.DataFrame) -> dict:
    """Realised hazard per replay arm, in the costed window: Σ provider notices / Σ spot
    instance-days exposed, over the arm's runs (`window_exposure`). Adds the per-run
    ``spot_days_window`` / ``spot_notices_window`` columns to ``P`` (replay rows)."""
    _REPLAY_H.clear()
    if "arm" not in P:
        return {}
    rp = P["arm"].astype(str).str.startswith("replay-")
    if not rp.any():
        return {}
    days, nots = [], []
    for _, r in P[rp].iterrows():
        d, n = window_exposure(r.get("run_dir") or "", float(r.get("t_warm_s", 0.0)), float(r.get("t_end_s", math.inf)))
        days.append(d)
        nots.append(n)
    P.loc[rp, "spot_days_window"] = days
    P.loc[rp, "spot_notices_window"] = nots
    for a, g in P[rp].groupby("arm"):
        e = g["spot_days_window"].astype(float)
        _REPLAY_H[a] = float(g["spot_notices_window"].sum() / e.sum()) if e.sum() > 0 else math.nan
    return dict(_REPLAY_H)


def realised_losses(P: pd.DataFrame) -> pd.DataFrame:
    """Realised spot losses per instance-day of the fitted-hazard arms, per (spot instance
    type(s), nominal hazard, replicate): the median and range over runs of each run's
    ``realized_hazard`` (provider losses / spot instance-days over the horizon, from its summary).
    Runs of a pool at one hazard and seed share one eviction history, so with few seeds the
    realised rate can sit far from the nominal one and differ between instance types."""
    if "realized_hazard" not in P or "arm" not in P:
        return pd.DataFrame()
    ev = P[P["arm"].astype(str).str.startswith("spot-h")].copy()
    if not len(ev):
        return pd.DataFrame()
    roles = [c[:-len("_instance_type")] for c in ev.columns if c.endswith("_instance_type")]

    def spot_types(r):
        ts = {str(r[f"{k}_instance_type"]) for k in roles
              if pd.notna(r.get(f"{k}_instance_type")) and float(r.get(f"{k}_spot_fraction") or 0) > 0}
        return "+".join(sorted(ts))
    ev["spot_instance_types"] = ev.apply(spot_types, axis=1)
    ev["rep"] = ev["rep"] if "rep" in ev else 0
    g = ev.groupby(["spot_instance_types", "hazard", "rep"])["realized_hazard"]
    T = g.agg(n_runs="size", realised_median="median", realised_min="min", realised_max="max").reset_index()
    return T.rename(columns={"hazard": "nominal_hazard"})


def loss_note(T: pd.DataFrame, h: float) -> str:
    """One line: realised losses / instance-day at nominal hazard ``h`` per spot instance type."""
    if not len(T):
        return ""
    t = T[np.isclose(T["nominal_hazard"].astype(float), h)]
    if not len(t):
        return ""
    m = t.groupby("spot_instance_types")["realised_median"].median().sort_values(ascending=False)
    nz, z = m[m > 0], m[~(m > 0)]
    parts = [f"{k} {v:.3g}" for k, v in nz.items()]
    if len(z):
        parts.append(f"0 for {', '.join(z.index)}" if len(z) <= 2 else f"0 for {len(z)} other types")
    return f"realised spot losses/instance-day at nominal h={_hfmt(h)}: " + ", ".join(parts)


def _hfmt(h: float) -> str:
    return f"{float(h):g}"


def arm_hazard(arm: str) -> float:
    """Fitted hazard of a ``spot-h`` arm, realised hazard of a ``replay`` arm, 0 otherwise."""
    if arm.startswith("spot-h"):
        return float(arm[6:])
    if arm.startswith("replay-"):
        return _REPLAY_H.get(arm, math.nan)
    return 0.0


def _replay_rank(arm: str) -> tuple:
    f = TRACE_FITTED_H.get(replay_az(arm))
    return (f if f is not None else math.inf, arm)


def arm_order(arms: Iterable[str]) -> List[str]:
    arms = set(arms)
    return [a for a in ("on-demand", "spot-ff") if a in arms] + sorted(
        (a for a in arms if a.startswith("spot-h")), key=arm_hazard) + sorted(
        (a for a in arms if a.startswith("replay-")), key=_replay_rank)


def arm_label(arm: str) -> str:
    if arm == "on-demand":
        return "On-demand"
    if arm == "spot-ff":
        return "Spot, no evictions"
    if arm.startswith("replay-"):
        h = arm_hazard(arm)
        return f"Replay {replay_az(arm)}" + (f" ({h:.2g}/day)" if np.isfinite(h) else "")
    return f"Spot, h = {_hfmt(arm_hazard(arm))}/day"


def arm_style(arm: str) -> dict:
    """Fixed colour / marker / dash per arm, independent of which arms a chart shows: slots 1-5
    for on-demand, spot-ff and the three trace-fitted hazards; other hazards take slots 6-8. A
    replay arm takes its AZ's fitted-hazard colour, hollow marker, dotted line (``mfc`` = marker
    face colour; plot calls pass it)."""
    if arm.startswith("replay-"):
        f = TRACE_FITTED_H.get(replay_az(arm))
        hits = [j for j, x in enumerate(HEADLINE_HAZARDS) if f is not None and abs(x - f) < 1e-9]
        if hits:
            i = 2 + hits[0]
        else:
            others = sorted(a for a in _REPLAY_H if not any(
                abs((TRACE_FITTED_H.get(replay_az(a)) or -1) - x) < 1e-9 for x in HEADLINE_HAZARDS))
            i = 5 + ((others.index(arm) if arm in others else 0) % 3)
        return {"color": SLOTS[i], "marker": ARM_MARKERS[i], "ls": ":", "mfc": "white"}
    if arm == "on-demand":
        i = 0
    elif arm == "spot-ff":
        i = 1
    else:
        h = arm_hazard(arm)
        hits = [j for j, x in enumerate(HEADLINE_HAZARDS) if abs(x - h) < 1e-9]
        extra = [j for j, x in enumerate(_EXTRA_HAZARDS) if abs(x - h) < 1e-9]
        i = 2 + hits[0] if hits else 5 + (extra[0] % 3 if extra else 0)
    return {"color": SLOTS[i], "marker": ARM_MARKERS[i], "ls": ARM_DASH[i], "mfc": SLOTS[i]}


_EXTRA_HAZARDS: List[float] = []


def set_hazards(hazards: Iterable[float]) -> None:
    """Fix the slots of non-headline hazards (6-8, in ascending order) for this invocation."""
    _EXTRA_HAZARDS[:] = sorted({float(h) for h in hazards
                                if not any(abs(float(h) - x) < 1e-9 for x in HEADLINE_HAZARDS)})


def fleet_type(spot_fracs: Sequence[float]) -> str:
    s = [float(x) for x in spot_fracs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not s or max(s) <= 0:
        return "on-demand"
    return "spot" if min(s) >= 1 else "mixed"


# ------------------------------------------------------------------------------ discovery
def discover(results_dir: Path) -> Tuple[List[Path], List[Path]]:
    """(runs dirs, plan dirs) under ``results_dir`` (depth ≤ 3; run dirs are not descended).
    Sub-directories named ``pilot*`` (pilot sweeps on other plans, loads or seeds) are skipped
    unless ``INCLUDE_PILOT`` (``--include-pilot``). ``DIR_MATCH`` (``--match``): keep only dirs whose
    path relative to ``results_dir`` matches that regex (e.g. one arm of a multi-plan sweep)."""
    runs, plans = [], []
    root = Path(results_dir)
    for d, subs, files in os.walk(root):
        p = Path(d)
        depth = len(p.relative_to(root).parts)
        if "index.jsonl" in files:
            runs.append(p)
        if "plan.jsonl" in files:
            plans.append(p)
        if "manifest.json" in files or "index.jsonl" in files or depth >= 3:
            subs[:] = []
        else:
            subs[:] = sorted(s for s in subs if s != "workloads" and (INCLUDE_PILOT[0] or not s.startswith("pilot")))
    if DIR_MATCH[0]:
        rx = re.compile(DIR_MATCH[0])
        keep = lambda d: bool(rx.search(d.relative_to(root).as_posix()))  # noqa: E731
        runs, plans = [d for d in runs if keep(d)], [d for d in plans if keep(d)]
    return sorted(runs), sorted(plans)


def _model_of(run_dir: Path) -> Tuple[str, str]:
    """(model id, precision label) from a run's ``run.toml``."""
    from tools.common.run_files import read_toml

    cfg = read_toml(Path(run_dir) / "run.toml") or {}
    m = Path(str((cfg.get("engine") or {}).get("model", "model"))).stem
    m = re.sub(r"-instruct$", "", m)
    var = str((cfg.get("candidate") or {}).get("variant") or "bf16")
    return m, ("FP8" if var.startswith("fp8") else "BF16")


def pretty_model(m: str) -> str:
    parts = m.split("-")
    out = []
    for p in parts:
        if re.fullmatch(r"\d+(\.\d+)?[bm]", p):
            out.append(p[:-1] + p[-1].upper())
        elif p in ("llama", "qwen", "mistral", "mixtral", "deepseek", "gemma"):
            out.append(p.capitalize())
        else:
            out.append(p)
    return "-".join(out)


# ------------------------------------------------------------------------------ loading
def _role_vals(row: pd.Series, k: str) -> list:
    return [row.get(f"{r}_{k}") for r in ROLES if f"{r}_{k}" in row.index and pd.notna(row.get(f"{r}_{k}"))]


def shape_label(row: pd.Series, short: bool = False) -> str:
    """``g6e.12xl TP4 ×8`` per role (P/D: ``P: … | D: …``); spot fraction when mixed."""
    parts = []
    for r in ROLES:
        it = row.get(f"{r}_instance_type")
        if not isinstance(it, str):
            continue
        it = it.replace("xlarge", "xl")
        s = f"{it} TP{int(row.get(f'{r}_tp') or 1)}"
        pp = row.get(f"{r}_pp")
        if pp is not None and pd.notna(pp) and int(pp) > 1:
            s += f" PP{int(pp)}"
        ep = row.get(f"{r}_ep")
        if ep is not None and pd.notna(ep) and int(ep) > 1:
            s += f" EP{int(ep)}"
        s += f" ×{int(row.get(f'{r}_replicas') or 0)}"
        sf = row.get(f"{r}_spot_fraction")
        if sf is not None and pd.notna(sf) and 0 < float(sf) < 1:
            s += f" ({float(sf):.0%} spot)"
        parts.append(("" if r == "aggregated" else r[0].upper() + ": ") + s)
    return " | ".join(parts) if parts else "?"


def _runs(results_dir: Path) -> Tuple[pd.DataFrame, List[Path], List[Path]]:
    runs_dirs, plans = discover(results_dir)
    if not runs_dirs:
        raise SystemExit(f"{results_dir}: no runs dir (index.jsonl) found")
    frames = []
    for rd in runs_dirs:
        rt = O.runs_table(rd, plans or None)
        if not len(rt):
            continue
        rt["runs_dir"] = str(rd)
        frames.append(rt)
    rt = pd.concat(frames, ignore_index=True, sort=False)
    n0 = len(rt)
    rt = rt[(rt["status"] == "ok") & rt["planner_key"].notna() & rt["source_run_id"].notna()]
    if len(rt) < n0:
        _warn(f"{n0 - len(rt)} of {n0} index rows skipped (status not ok, or no data)")
    rt = rt.drop_duplicates("planner_key", keep="first").reset_index(drop=True)
    for c in (HAZ, LOAD, CONC, TRACE):
        if c not in rt:
            rt[c] = np.nan
    if rt[LOAD].isna().all() and rt[CONC].notna().any():
        rt[LOAD] = rt[CONC]
    rt["load"] = pd.to_numeric(rt[LOAD], errors="coerce")
    rt["hazard"] = pd.to_numeric(rt[HAZ], errors="coerce")
    rt["fleet"] = [fleet_type(_role_vals(r, "spot_fraction")) for _, r in rt.iterrows()]
    rt["arm"] = [arm_key(f, m, h, t) for f, m, h, t in zip(rt["fleet"], rt["mode"], rt["hazard"], rt[TRACE])]
    drop = rt["arm"].isna()
    od_lh = drop & (rt["fleet"] == "on-demand") & (rt["mode"] == "long_horizon")
    if (drop & ~od_lh).any():
        _warn(f"{int((drop & ~od_lh).sum())} ok runs outside the frontier arms skipped "
              f"(modes {sorted(rt.loc[drop & ~od_lh, 'mode'].astype(str).unique())}, or no hazard)")
    if od_lh.any():
        _warn(f"{int(od_lh.sum())} on-demand eviction runs skipped (the failure-free curve stands for them)")
    rt = rt[~drop].reset_index(drop=True)
    rt = offset_colliding_reps(rt)
    if not (rt["arm"] == "on-demand").any():
        _warn("no on-demand configs (no ff_rebill siblings or on-demand runs found; is the plan dir present?)")
    rt["shape"] = [shape_label(r) for _, r in rt.iterrows()]
    rt["policy_label"] = [ON_DEMAND_POLICY if r["fleet"] == "on-demand" else
                          f"{r.get('policy') or ''}" + (f"@{r['replace_at']}" if isinstance(r.get("replace_at"), str)
                                                       and r.get("replace_at") else "") for _, r in rt.iterrows()]
    return rt, runs_dirs, plans


def offset_colliding_reps(rt: pd.DataFrame) -> pd.DataFrame:
    """Separate plans (e.g. a seed top-up with its own ``seed_base``) number their replicates from
    0 again. When a runs dir reuses an (arm, candidate, load, rep) of an earlier runs dir (path
    order), its reps are shifted past every earlier rep, so `pool` keeps both instead of
    dropping one as a duplicate."""
    if "rep" not in rt or rt["runs_dir"].nunique() < 2:
        return rt
    rt = rt.copy()
    rt["rep"] = pd.to_numeric(rt["rep"], errors="coerce").fillna(0).astype(int)
    seen: set = set()
    top = -1
    for rd in sorted(rt["runs_dir"].unique()):
        m = rt["runs_dir"] == rd
        key = lambda d: set(zip(d["arm"], d["candidate_key"], d["load"], d["rep"]))  # noqa: E731
        if key(rt[m]) & seen:
            off = top + 1
            rt.loc[m, "rep"] += off
            _warn(f"{rd}: replicate numbers collide with an earlier runs dir; reps shifted by +{off}")
        seen |= key(rt[m])
        top = max(top, int(rt.loc[m, "rep"].max()))
    return rt


def _warn(msg: str) -> None:
    print(f"frontier_charts: warning: {msg}", file=sys.stderr)


def _budget_q(req: pd.DataFrame, slo: Tuple[float, float, float, float], speeds=SPEED_GRID) -> np.ndarray:
    """q(1/s) for each required speed s (module docstring), over counted requests."""
    r = req[req["counted"].astype(bool)]
    n = len(r)
    if n == 0:
        return np.full(len(speeds), np.nan)
    a, b, _, g = slo
    base = O.recompute_slo(r, a, b, math.inf, g)["slo_fail"].to_numpy() == 0
    tp = r["tpot_s"].astype("float64").to_numpy()
    tp = np.where(base, np.nan_to_num(tp, nan=0.0), np.inf)
    tp.sort()
    return np.searchsorted(tp, 1.0 / np.asarray(speeds, float), side="right") / n


ANATOMY_WINDOW = (-300.0, 900.0)


def _isolated_kill(fl: pd.DataFrame, window=ANATOMY_WINDOW) -> float:
    """``t_lo`` of the first interval with kills whose context window lies inside the
    measurement window and holds no other interval with kills (simultaneous kills = one event);
    NaN if none."""
    w = fl[fl["in_window"].astype(bool)]
    if not len(w):
        return np.nan
    w0, w1 = float(w["t_lo"].min()), float(w["t_hi"].max())
    t = np.sort(fl.loc[fl["kills"].fillna(0) > 0, "t_lo"].astype(float).to_numpy())
    for x in t:
        if x + window[0] < w0 or x + window[1] > w1:
            continue
        if not np.any((t != x) & (t >= x + window[0]) & (t < x + window[1])):
            return float(x)
    return np.nan


def load_points(results_dir: Path, slo_name: str = "interactive", progress: bool = True
                ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Per-run frontier rows (runs_table columns + `frontier_points` metrics + cost parts +
    ``q_<slo>`` + ``kills``) and the per-run SLO-budget attainment ``q`` (long: planner_key,
    speed, q)."""
    with O.cached_catalog():  # one catalogue per runs dir, not one per batch
        return _load_points(results_dir, slo_name, progress)


def _load_points(results_dir: Path, slo_name: str, progress: bool) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rt, runs_dirs, plans = _runs(Path(results_dir))
    pts, qs = [], []
    q_cache: dict = {}
    no_slo: List[str] = []
    plan_arg = plans or None
    for rd, sub in rt.groupby("runs_dir", sort=True):
        keys = list(sub["planner_key"])
        gpus = dict(zip(sub["planner_key"], sub["gpus"].astype(float)))
        run_dir = dict(zip(sub["planner_key"], sub["run_dir"].fillna("")))
        src = dict(zip(sub["planner_key"], sub["source_run_id"]))
        # siblings share their representative's run dir
        by_src = sub.set_index("source_run_id")["run_dir"].dropna().to_dict()
        for i in range(0, len(keys), REQ_BATCH):
            ks = keys[i:i + REQ_BATCH]
            if progress:
                print(f"  {Path(rd).name}: runs {i + 1}-{i + len(ks)} of {len(keys)}", file=sys.stderr)
            req = O.load_requests(rd, ks, columns=REQ_COLS + [f"slo_fail_{slo_name}"], plan_dir=plan_arg)
            fl = O.load_timeseries(rd, "fleet", ks, plan_dir=plan_arg,
                                   columns=["t_lo", "t_hi", "in_window", "committed_tokens", "transfer_usd", "kills", "dt_s"])
            ro = O.load_timeseries(rd, "role", ks, plan_dir=plan_arg)
            fp = O.frontier_points(req, fl, gpus=gpus, ts_role=ro)
            cb = O.cost_by(ro).groupby("planner_key")[[f"cost_{p}_usd" for p in COST_PARTS if p != "transfer"]
                                                     + ["cost_refunded_usd"]].sum()
            w = fl[fl["in_window"].astype(bool)].groupby("planner_key")
            cb["cost_transfer_usd"] = w["transfer_usd"].sum()
            cb["kills"] = w["kills"].sum()
            cb["iso_kill_t"] = pd.Series({k: _isolated_kill(g) for k, g in fl.groupby("planner_key")})
            fp = fp.merge(cb.reset_index(), on="planner_key", how="left")
            tok = fp["committed_tokens"].where(fp["committed_tokens"] > 0) / 1e6
            for part in COST_PARTS + ("refunded",):
                fp[f"mtok_{part}"] = fp[f"cost_{part}_usd"] / tok * (-1 if part == "refunded" else 1)
            att = O.slo_attainment(req, slo_name)
            fp = fp.merge(att[["planner_key", "q"]].rename(columns={"q": f"q_{slo_name}"}), on="planner_key", how="left")
            pts.append(fp)
            for k, g in req.groupby("planner_key", sort=False):
                s = src.get(k)
                if s not in q_cache:  # ff_rebill siblings share their representative's requests
                    d = run_dir.get(k) or by_src.get(s, "")
                    try:
                        q_cache[s] = _budget_q(g, O.slo_params(d, slo_name))
                    except (KeyError, FileNotFoundError, TypeError) as e:
                        q_cache[s] = None
                        no_slo.append(f"{k}: {e}")
                if q_cache[s] is not None:
                    qs.append(pd.DataFrame({"planner_key": k, "speed": SPEED_GRID, "q": q_cache[s]}))
    if no_slo:
        _warn(f"{len(no_slo)} runs without SLO {slo_name!r} have no SLO-budget curve, e.g. {no_slo[0]}")
    P = pd.concat(pts, ignore_index=True) if pts else pd.DataFrame(columns=["planner_key"])
    P = P.drop(columns=[c for c in ("run_id",) if c in P])
    keep = ["planner_key", "source_run_id", "run_dir", "runs_dir", "candidate_key", "mode", "rep", "arm", "fleet",
            "hazard", "load", "shape", "policy_label", "gpus", "level", TRACE, "t_warm_s", "t_end_s",
            "realized_hazard"] + \
        [c for c in rt.columns if c.startswith(ROLES) or c in ("policy", "replace_at", "variant")]
    P = rt[list(dict.fromkeys(c for c in keep if c in rt))].merge(P.drop(columns=["gpus"], errors="ignore"),
                                                                  on="planner_key", how="inner")
    Q = pd.concat(qs, ignore_index=True) if qs else pd.DataFrame(columns=["planner_key", "speed", "q"])
    return P, Q


# ------------------------------------------------------------------------------ pooling
CONFIG = ["arm", "candidate_key", "load"]


def pool(P: pd.DataFrame, slo_name: str = "interactive") -> pd.DataFrame:
    """One row per config: mean of each metric over replicates, ``<m>_lo`` / ``<m>_hi`` = min /
    max, ``n_reps``, plus the config's descriptive columns."""
    if not len(P):
        return pd.DataFrame(columns=CONFIG)
    parts = list(COST_PARTS) + ["refunded"]
    ms = [m for m in list(METRICS) + [f"q_{slo_name}"] + [f"cost_{p}_usd" for p in parts] + [f"mtok_{p}" for p in parts]
          if m in P]
    if "rep" in P:
        P = P.drop_duplicates(CONFIG + ["rep"], keep="first")
    g = P.groupby(CONFIG, dropna=False, sort=True)
    out = g[ms].mean()
    lo, hi = g[ms].min().add_suffix("_lo"), g[ms].max().add_suffix("_hi")
    desc = [c for c in P.columns if c not in ms and c not in CONFIG and c not in
            ("planner_key", "source_run_id", "run_dir", "runs_dir", "rep", "n_runs", "window_s", "gpu_s",
             "delivered_tokens", "scheduled_tokens", "n", "scheduled_tok_s_per_gpu", "level")]
    out = out.join(lo).join(hi).join(g[desc].first())
    out["n_reps"] = g.size()
    out["planner_keys"] = g["planner_key"].agg(lambda s: ";".join(s))
    return out.reset_index()


def pool_budget(Q: pd.DataFrame, P: pd.DataFrame) -> pd.DataFrame:
    """Replicate-mean q per (config, speed)."""
    if not len(Q):
        return pd.DataFrame(columns=CONFIG + ["speed", "q"])
    m = Q.merge(P[["planner_key"] + CONFIG], on="planner_key")
    return m.groupby(CONFIG + ["speed"], dropna=False)["q"].mean().reset_index()


# ------------------------------------------------------------------------------ envelopes
CHARTS = {  # name: (y column, sense, y label, log y)
    "throughput": ("tok_s_per_gpu", "max", "Committed output tok/s per GPU", False),
    "cost_per_mtok": ("usd_per_mtok", "min", "$ per million output tokens", True),
    "cost_per_request": ("usd_per_request", "min", "$ per completed request", True),
    # refund off: the bill without the provider's first-hour refund on provider kills
    # (`add_refund_off`); failure-free arms are unchanged (no provider kills)
    "cost_per_mtok_norefund": ("usd_per_mtok_norefund", "min", "$ per million output tokens, refund off", True),
    "cost_per_request_norefund": ("usd_per_request_norefund", "min", "$ per completed request, refund off", True),
}
CHART_TITLES = {"throughput": "Throughput per GPU vs per-user speed",
                "cost_per_mtok": "Cost per million output tokens vs per-user speed",
                "cost_per_request": "Cost per request vs per-user speed",
                "cost_per_mtok_norefund": "Cost per million output tokens vs per-user speed (refund off)",
                "cost_per_request_norefund": "Cost per request vs per-user speed (refund off)"}
X = "user_tok_s_p50"


def saturated(C: pd.DataFrame, min_completion: float) -> pd.Series:
    """Configs completing < ``min_completion`` of their counted requests (or none): their
    per-user speed is measured on the survivors only, so they are greyed and kept off envelopes."""
    if "completion" not in C:
        return pd.Series(False, index=C.index)
    return ~(C["completion"].astype(float) >= min_completion)


def envelope(C: pd.DataFrame, y: str, sense: str, x: str = X, min_completion: float = 0.0) -> pd.DataFrame:
    """The non-dominated configs per arm on (x max, y ``sense``), sorted by x, among configs
    with ``completion ≥ min_completion``."""
    out = []
    for arm, g in C.groupby("arm", sort=False):
        g = g[np.isfinite(g[x].astype(float)) & np.isfinite(g[y].astype(float))]
        if min_completion > 0:
            g = g[~saturated(g, min_completion)]
        if not len(g):
            continue
        m = nondominated(g[[x, y]].to_numpy(float), ["max", sense])
        out.append(g[m].sort_values(x))
    return pd.concat(out, ignore_index=True) if out else C.iloc[0:0].copy()


def cheapest_by_budget(C: pd.DataFrame, QB: pd.DataFrame, q_min: float, ycol: str) -> pd.DataFrame:
    """Per (arm, speed): the cheapest config by ``ycol`` with mean q ≥ q_min (rows only where one
    exists)."""
    if not len(QB):
        return pd.DataFrame(columns=["arm", "speed", ycol, "candidate_key", "load", "fleet", "shape"])
    m = QB[QB["q"] >= q_min].merge(C[CONFIG + [ycol, f"{ycol}_lo", f"{ycol}_hi", "fleet", "shape", "n_reps"]],
                                   on=CONFIG)
    m = m[np.isfinite(m[ycol].astype(float))]
    if not len(m):
        return m
    idx = m.groupby(["arm", "speed"])[ycol].idxmin()
    return m.loc[idx].sort_values(["arm", "speed"]).reset_index(drop=True)


def crossovers(B: pd.DataFrame, ycol: str, arms: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Per spot arm (``arms``, default those of ``B``): the smallest required speed from which
    on-demand is cheapest at every faster budget it meets (spot arm infeasible counts as
    on-demand cheaper). NaN if never. ``spot_feasible``: the arm meets some budget."""
    rows = []
    od = B[B["arm"] == "on-demand"].set_index("speed")[ycol]
    for arm in arm_order(set(B["arm"].unique()) | set(arms or ())):
        if arm == "on-demand":
            continue
        sp = B[B["arm"] == arm].set_index("speed")[ycol]
        speeds = sorted(set(od.index) | set(sp.index))
        win = []
        for s in speeds:
            o, p = od.get(s, np.nan), sp.get(s, np.nan)
            if np.isnan(o):
                win.append(None)  # on-demand infeasible: not an on-demand win
            else:
                win.append(bool(np.isnan(p) or o < p))
        x = np.nan
        for i in range(len(speeds)):
            tail = [w for w in win[i:] if w is not None]
            if win[i] is True and tail and all(tail):
                x = speeds[i]
                break
        any_od = any(w is True for w in win)
        rows.append({"arm": arm, "hazard": arm_hazard(arm), "metric": ycol, "crossover_speed": x,
                     "crossover_tpot_ms": 1000.0 / x if np.isfinite(x) else np.nan, "od_ever_cheapest": any_od,
                     "spot_feasible": bool(len(sp))})
    return pd.DataFrame(rows)


def phase_table(C: pd.DataFrame, QB: pd.DataFrame, q_min: float, ycol: str = "usd_per_mtok") -> pd.DataFrame:
    """Winning fleet type per (speed, hazard row): on-demand configs vs the spot / mixed configs
    of that hazard (hazard 0 = failure-free)."""
    if not len(QB):
        return pd.DataFrame(columns=["hazard", "speed", "winner", ycol])
    ok = QB[QB["q"] >= q_min].merge(C[CONFIG + [ycol, "fleet", "shape"]], on=CONFIG)
    ok = ok[np.isfinite(ok[ycol].astype(float))]
    rows = []
    for row in arm_order(a for a in C["arm"].unique() if a != "on-demand"):
        h = arm_hazard(row)
        sub = ok[ok["arm"].isin(["on-demand", row])]
        for s in SPEED_GRID:
            c = sub[sub["speed"] == s]
            if not len(c):
                rows.append({"row": row, "hazard": h, "speed": s, "winner": "none", ycol: np.nan, "shape": None,
                             "arm": None})
                continue
            b = c.loc[c[ycol].idxmin()]
            rows.append({"row": row, "hazard": h, "speed": s, "winner": b["fleet"], ycol: b[ycol],
                         "shape": b["shape"], "arm": b["arm"]})
    return pd.DataFrame(rows)


def penalty_table(C: pd.DataFrame, env_ff: pd.DataFrame) -> pd.DataFrame:
    """% change of $/Mtok and p90 TPOT at each hazard vs the matched failure-free config, for
    the configs of the spot-ff cost envelope."""
    rows = []
    sh = C[C["arm"].map(is_eviction_arm)]
    for _, f in env_ff.iterrows():
        m = sh[(sh["candidate_key"] == f["candidate_key"]) & (sh["load"] == f["load"])]
        for _, s in m.iterrows():
            rows.append({"candidate_key": f["candidate_key"], "load": f["load"], "shape": f["shape"],
                         "hazard": arm_hazard(s["arm"]), "arm": s["arm"],
                         "ff_usd_per_mtok": f["usd_per_mtok"], "usd_per_mtok": s["usd_per_mtok"],
                         "pct_usd_per_mtok": 100 * (s["usd_per_mtok"] / f["usd_per_mtok"] - 1),
                         "usd_per_mtok_norefund": s.get("usd_per_mtok_norefund", np.nan),
                         "pct_usd_per_mtok_norefund":
                             100 * (s.get("usd_per_mtok_norefund", np.nan) / f["usd_per_mtok"] - 1),
                         "refund_share": s.get("refund_share", np.nan),
                         "ff_tpot_p90_s": f["tpot_p90_s"], "tpot_p90_s": s["tpot_p90_s"],
                         "pct_tpot_p90": 100 * (s["tpot_p90_s"] / f["tpot_p90_s"] - 1),
                         "ff_completion": f["completion"], "completion": s["completion"], "kills": s.get("kills"),
                         "n_reps": s["n_reps"]})
    T = pd.DataFrame(rows)
    if len(T):
        nh = sh["arm"].nunique()
        T["complete_match"] = T.groupby(["candidate_key", "load"])["arm"].transform("nunique") == nh
    return T


# ------------------------------------------------------------------------------ plotting helpers
def _style() -> None:
    ST.apply()
    plt.rcParams.update({"savefig.dpi": 200, "grid.color": GRID, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "lines.linewidth": 1.4,
                         "font.size": 8.5, "axes.titlesize": 9.5, "legend.fontsize": 7.5,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})


class Ctx:
    def __init__(self, model: str, precision: str, out: Path, slo: str, q_min: float, min_completion: float = 0.95):
        self.model, self.precision, self.out, self.slo, self.q_min = model, precision, out, slo, q_min
        self.min_completion = min_completion
        self.written: List[str] = []
        self.caveat = ""  # stamped on every chart's subtitle line (e.g. "seed 1 only")
        self.loss_note = ""  # realised-loss line under eviction charts' subtitles

    @property
    def tag(self) -> str:
        return f"{pretty_model(self.model)} · vLLM 0.32-class, {self.precision}"

    def title(self, fig, title: str, sub: str = "") -> None:
        h = fig.get_figheight()
        fig.text(0.01, 1 - 0.06 / h, title, ha="left", va="top", fontsize=10.5, fontweight="bold", color=INK)
        fig.text(0.01, 1 - 0.30 / h, f"{self.tag}" + (f" · {sub}" if sub else ""), ha="left", va="top",
                 fontsize=7.5, color=INK2)
        note = " · ".join(x for x in (self.caveat, self.loss_note) if x)
        lines = textwrap.wrap(note, max(40, int(fig.get_figwidth() * 17))) if note else []
        if lines:  # a header line per wrapped note line, under the subtitle; top() / legends shift down
            fig.text(0.01, 1 - 0.47 / h, "\n".join(lines), ha="left", va="top", fontsize=6.8,
                     color=SLOTS[7], fontstyle="italic", linespacing=1.25)
        _HDR_PAD[0] = 0.13 * len(lines)

    @staticmethod
    def top(fig) -> float:
        return 1 - (0.55 + _HDR_PAD[0]) / fig.get_figheight()

    def save(self, fig, name: str, df: Optional[pd.DataFrame] = None, rect=None) -> None:
        fig.tight_layout(rect=rect or (0, 0, 1, self.top(fig)))
        self.written += ST.save(fig, self.out, name)
        if df is not None:
            df.to_csv(self.out / f"{name}.csv", index=False)
            self.written.append(f"{name}.csv")


def _log_axis(ax, axis="x"):
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    ST.plain_log(ax, axis)


def _arm_legend(fig, arms: Sequence[str], extra: Sequence = (), solid: bool = False) -> float:
    """Arm legend as a row under the subtitle (never over data); returns the plot area's top."""
    h = fig.get_figheight()
    if not arms:
        return 1 - (0.55 + _HDR_PAD[0]) / h
    hs = [Line2D([], [], color=arm_style(a)["color"], marker=None if solid else arm_style(a)["marker"],
                 ls="-" if solid else arm_style(a)["ls"], mfc=arm_style(a)["mfc"], lw=2.4 if solid else 1.4, ms=4.5,
                 label=arm_label(a)) for a in arms] + list(extra)
    ncol = min(len(hs), 3)
    rows = math.ceil(len(hs) / ncol)
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.005, 1 - (0.46 + _HDR_PAD[0]) / h), ncol=ncol, frameon=False,
               handlelength=2.6, columnspacing=1.8, borderaxespad=0)
    return 1 - (0.58 + _HDR_PAD[0] + 0.17 * rows) / h


# ------------------------------------------------------------------------------ charts
def chart_frontier(ctx: Ctx, C: pd.DataFrame, name: str) -> pd.DataFrame:
    ycol, sense, ylab, logy = CHARTS[name]
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    arms = arm_order(C["arm"].unique())
    E = envelope(C, ycol, sense, min_completion=ctx.min_completion)
    sat = saturated(C, ctx.min_completion)
    for a in arms:
        st = arm_style(a)
        g = C[(C["arm"] == a) & ~sat]
        ax.scatter(g[X], g[ycol], s=9, color=st["color"], marker=st["marker"], alpha=0.25, lw=0, zorder=1)
        gs = C[(C["arm"] == a) & sat]  # saturated: grey, hollow, never on an envelope
        ax.scatter(gs[X], gs[ycol], s=10, facecolors="none", edgecolors=MUTED, marker=st["marker"], lw=0.6,
                   alpha=0.7, zorder=1)
        e = E[E["arm"] == a]
        if not len(e):
            continue
        # on-demand is drawn as a wide underlay: without evictions it often coincides with spot
        # (the same runs, re-billed), and must stay visible beneath it
        od = a == "on-demand"
        ax.plot(e[X], e[ycol], color=st["color"], ls=st["ls"], marker=st["marker"], mfc=st["mfc"],
                ms=5.5 if od else 4,
                lw=3.2 if od else 1.5, alpha=0.55 if od else 1.0, zorder=2 if od else 3,
                markeredgecolor="white", markeredgewidth=0.6)
        multi = e["n_reps"] > 1
        if multi.any():
            em = e[multi]
            ax.errorbar(em[X], em[ycol], yerr=[em[ycol] - em[f"{ycol}_lo"], em[f"{ycol}_hi"] - em[ycol]],
                        xerr=[em[X] - em[f"{X}_lo"], em[f"{X}_hi"] - em[X]], fmt="none", ecolor=st["color"],
                        elinewidth=0.7, alpha=0.8, zorder=2)
    _log_axis(ax, "x")
    if logy:
        _log_axis(ax, "y")
    elif len(C):
        ax.set_ylim(bottom=0)
    ax.set_xlabel("Median per-user speed (tok/s, 1 / TPOT)")
    ax.set_ylabel(ylab)
    satl = Line2D([], [], ls="none", marker="o", mfc="none", mec=MUTED, ms=4.5,
                  label=f"saturated (completes < {ctx.min_completion:.0%})")
    top = _arm_legend(fig, arms, [satl] if sat.any() else [])
    side = "upper" if sense == "max" else "lower"
    sub = f"{side} envelope per arm; faint = other configs; grey = saturated (survivor-biased speed)"
    if name.endswith("_norefund"):
        sub += "; no first-hour refund"
    ctx.title(fig, CHART_TITLES[name], sub)
    ctx.save(fig, f"{_num(name)}_{name}", E[_env_cols(E, ycol)], rect=(0, 0, 1, top))
    return E


def _num(name: str) -> str:
    return {"throughput": "01", "cost_per_mtok": "02", "cost_per_request": "03",
            "cost_per_mtok_norefund": "02b", "cost_per_request_norefund": "03b"}[name]


def add_refund_off(P: pd.DataFrame) -> pd.DataFrame:
    """Per-run refund-off metrics: the provider model refunds an instance's bill when the provider
    kills it in its first hour (``cost_refunded_usd``, a positive amount netted out of
    ``cost_usd``). Billing does not change behaviour, so the refund-off bill is ``cost_usd +
    cost_refunded_usd`` over the same tokens and requests. ``refund_share`` = refunded / that
    gross bill."""
    cost = P["cost_usd"].astype(float)
    ref = P["cost_refunded_usd"].astype(float).fillna(0.0) if "cost_refunded_usd" in P else 0.0 * cost
    gross = cost + ref
    k = np.where(cost > 0, gross / cost.where(cost > 0), 1.0)
    P["usd_per_mtok_norefund"] = P["usd_per_mtok"].astype(float) * k
    P["usd_per_request_norefund"] = P["usd_per_request"].astype(float) * k
    P["refund_share"] = np.where(gross > 0, ref / gross.where(gross > 0), 0.0)
    return P


def _env_cols(E: pd.DataFrame, ycol: str) -> List[str]:
    base = ["arm", "fleet", "candidate_key", "load", "shape", "policy_label", "n_reps", X, f"{X}_lo", f"{X}_hi",
            ycol, f"{ycol}_lo", f"{ycol}_hi", "tok_s_per_gpu", "usd_per_mtok", "usd_per_request", "ttft_p90_s",
            "tpot_p90_s", "completion"]
    return [c for c in dict.fromkeys(base) if c in E]


def chart_budget(ctx: Ctx, B: pd.DataFrame, X_: pd.DataFrame, ycol: str, fname: str, ylab: str) -> None:
    """Cheapest meeting config per arm vs required per-user speed (top), and relative to the
    cheapest on-demand config (bottom)."""
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.6, 6.0), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    arms = arm_order(B["arm"].unique()) if len(B) else []
    od = B[B["arm"] == "on-demand"].set_index("speed")[ycol] if len(B) else pd.Series(dtype=float)
    for a in arms:
        st = arm_style(a)
        g = B[B["arm"] == a].sort_values("speed")
        ax.plot(g["speed"], g[ycol], color=st["color"], ls=st["ls"], lw=1.5, drawstyle="steps-post")
        if a != "on-demand":
            r = g.set_index("speed")[ycol] / od.reindex(g["speed"]).to_numpy()
            ax2.plot(r.index, r.to_numpy(), color=st["color"], ls=st["ls"], lw=1.5, drawstyle="steps-post")
    lines = []
    for _, c in X_.iterrows():
        lab = arm_label(c["arm"]).replace("Spot, ", "")
        if not c["spot_feasible"]:
            lines.append(f"{lab}: spot never meets it")
        elif np.isfinite(c["crossover_speed"]):
            st = arm_style(c["arm"])
            for a_ in (ax, ax2):
                a_.axvline(c["crossover_speed"], color=st["color"], lw=0.9, ls=":", alpha=0.9)
            lines.append(f"{lab}: from {c['crossover_speed']:.0f} tok/s")
        else:
            lines.append(f"{lab}: never" if not c["od_ever_cheapest"] else f"{lab}: only in gaps")
    if lines:
        fig.text(0.01, 0.005, "On-demand is cheapest (dotted lines) vs spot at " + "; ".join(lines) + ".",
                 ha="left", va="bottom", fontsize=7, color=INK2, wrap=True)
    ax2.axhline(1.0, color=INK2, lw=0.8)
    if len(B):
        _log_axis(ax, "x")
        _log_axis(ax, "y")
        _log_axis(ax2, "y")
    ax.set_ylabel(ylab)
    ax2.set_ylabel("Relative to on-demand (×)")
    ax2.set_xlabel(f"Required per-user speed (tok/s) = 1 / TPOT budget; plus the {ctx.slo} TTFT rule")
    top = _arm_legend(fig, arms)
    if not arms:
        ST.insufficient(ax, f"no config meets any budget at q ≥ {ctx.q_min}")
    ctx.title(fig, f"Cheapest config meeting a per-user speed SLO ({'per token' if 'mtok' in ycol else 'per request'})",
              f"q ≥ {ctx.q_min:g} of counted requests; steps = cheapest qualifying config per arm")
    ctx.save(fig, fname, B, rect=(0, 0.035, 1, top))


def chart_phase(ctx: Ctx, PH: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    hz = arm_order(PH["row"].unique()) if len(PH) else []
    if not hz:
        ST.insufficient(ax, "no hazard rows")
    cats = {"on-demand": 0, "mixed": 1, "spot": 2, "none": 3}
    cols = [FLEET_COLORS["on-demand"], FLEET_COLORS["mixed"], FLEET_COLORS["spot"], "#f4f4f4"]
    tp = 1000.0 / SPEED_GRID  # ms, descending
    edges = np.sqrt(tp[:-1] * tp[1:])
    xe = np.concatenate([[tp[0] * (tp[0] / edges[0])], edges, [tp[-1] * (tp[-1] / edges[-1])]])
    from matplotlib.colors import ListedColormap

    Z = np.full((len(hz), len(SPEED_GRID)), 3)
    for i, h in enumerate(hz):
        s = PH[PH["row"] == h].set_index("speed")["winner"]
        Z[i] = [cats.get(s.get(v, "none"), 3) for v in SPEED_GRID]
    if hz:
        ax.pcolormesh(xe, np.arange(len(hz) + 1), Z, cmap=ListedColormap(cols), vmin=-0.5, vmax=3.5)
        for i in range(1, len(hz)):
            ax.axhline(i, color="white", lw=2)
        ax.set_yticks(np.arange(len(hz)) + 0.5)
        ax.set_yticklabels([_row_label(a) for a in hz])
        ax.set_xscale("log")
        ax.set_xlim(xe.max(), xe.min())
        from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

        ticks = [t for t in (500, 200, 100, 50, 20, 10, 5, 2) if xe.min() <= t <= xe.max()]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        inv = lambda v: 1000.0 / np.maximum(np.asarray(v, float), 1e-9)  # noqa: E731
        sec = ax.secondary_xaxis("top", functions=(inv, inv))
        sec.xaxis.set_major_locator(FixedLocator([t for t in (2, 5, 10, 20, 50, 100, 200, 500)
                                                  if xe.min() <= 1000 / t <= xe.max()]))
        sec.xaxis.set_minor_locator(NullLocator())
        sec.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        sec.set_xlabel("Required per-user speed (tok/s)", fontsize=7.5, color=INK2)
        sec.tick_params(labelsize=7, colors=INK2)
    ax.grid(False)
    ax.set_xlabel("TPOT budget (ms per token; stricter →)")
    ax.set_ylabel("Eviction hazard (per instance-day)" if not any(a.startswith("replay-") for a in hz)
                  else "Eviction arm (per instance-day)")
    from matplotlib.patches import Patch

    hs = [Patch(color=cols[v], label=k if k != "none" else "no config meets it") for k, v in cats.items()]
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=4, frameon=False)
    ctx.title(fig, "Which fleet type is cheapest per token",
              f"cheapest config meeting {ctx.slo} TTFT + the TPOT budget at q ≥ {ctx.q_min:g}")
    ctx.save(fig, "05_phase", PH)


def _row_label(arm: str) -> str:
    if arm == "spot-ff":
        return "no evictions"
    if arm.startswith("replay-"):
        h = arm_hazard(arm)
        return f"replay {replay_az(arm)}" + (f" ({h:.2g}/day)" if np.isfinite(h) else "")
    return f"{arm_hazard(arm):g}/day"


def chart_penalty(ctx: Ctx, PEN: pd.DataFrame, refund_off: bool = False) -> None:
    """Chart 6 (``refund_off``: 6b, $/Mtok of the evicted run without the first-hour refund)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6))
    cc, cl = (("pct_usd_per_mtok_norefund", "Δ $ per Mtok, refund off (%)") if refund_off else
              ("pct_usd_per_mtok", "Δ $ per Mtok vs no evictions (%)"))
    for ax, col, lab in ((axes[0], cc, cl),
                         (axes[1], "pct_tpot_p90", "Δ p90 TPOT vs no evictions (%)")):
        if not len(PEN):
            ST.insufficient(ax, "no matched eviction runs for the failure-free cost-envelope configs")
            continue
        for _, g in PEN[PEN["arm"].str.startswith("spot-h")].groupby(["candidate_key", "load"]):
            g = g.sort_values("hazard")
            ax.plot(np.r_[0, g["hazard"]], np.r_[0, g[col]], color=INK2, lw=0.6, alpha=0.35)
        base = PEN[PEN["complete_match"]] if PEN["complete_match"].any() else PEN
        med = base.groupby("arm").agg(hazard=("hazard", "first"), v=(col, "median"))
        for a, r in med.iterrows():
            st = arm_style(a)
            ax.plot([r["hazard"]], [r["v"]], marker=st["marker"], color=st["color"], mfc=st["mfc"], ms=6,
                    zorder=4, ls="none")
        fit = med[[a.startswith("spot-h") for a in med.index]].sort_values("hazard")
        ax.plot(np.r_[0, fit["hazard"]], np.r_[0, fit["v"].to_numpy()], color=INK, lw=1.6, zorder=3)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.set_xlabel("Hazard (evictions per instance-day)")
        ax.set_ylabel(lab)
        ax.set_xlim(left=-0.5)
    extra = [Line2D([], [], color=INK, lw=1.6, label="median (configs matched at every arm)"),
             Line2D([], [], color=INK2, lw=0.6, alpha=0.5, label="one cost-envelope config")]
    axes[0].legend(handles=extra, loc="best", frameon=False)
    ctx.title(fig, "Eviction penalty for the failure-free cost-frontier configs" + (" (refund off)" if refund_off else ""),
              "same candidate and load at each hazard; realized kills per run in the CSV; markers = arm colours"
              + ("; no refund" if refund_off else ""))
    ctx.save(fig, "06b_eviction_penalty_refund_off" if refund_off else "06_eviction_penalty", PEN)


def _pick_anatomy(P: pd.DataFrame, headline: Optional[pd.Series], headline_h: float) -> Optional[pd.Series]:
    """An eviction run to dissect, by preference: an isolated kill (`_isolated_kill`), ≥ 90 %
    completion (not an overloaded fleet), ``full``
    outputs, the headline config (candidate, then load), the hazard nearest the headline hazard,
    most completed requests."""
    c = P[(P["mode"] == "long_horizon") & (P["kills"].fillna(0) > 0)]
    if not len(c):
        return None
    hc = headline["candidate_key"] if headline is not None else None
    hl = headline["load"] if headline is not None else None
    c = c.assign(_iso=c["iso_kill_t"].notna().astype(int), _ok=(c["completion"] >= 0.9).astype(int), _full=(c["level"] == "full").astype(int),
                 _head=c["candidate_key"].eq(hc).astype(int), _hl=(c["candidate_key"].eq(hc) & c["load"].eq(hl)).astype(int),
                 _dh=-(c["hazard"] - headline_h).abs())
    return c.sort_values(["_iso", "_ok", "_full", "_head", "_hl", "_dh", "n_completed"], ascending=False).iloc[0]


def chart_anatomy(ctx: Ctx, P: pd.DataFrame, headline: Optional[pd.Series], plans,
                  headline_h: float = 9.8) -> Optional[dict]:
    row = _pick_anatomy(P, headline, headline_h)
    fig, axes = plt.subplots(5, 1, figsize=(6.6, 8.6), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 1, 0.7, 1]})
    if row is None:
        for ax in axes:
            ST.insufficient(ax, "no eviction run with a kill in the window")
        ctx.title(fig, "Anatomy of one eviction")
        ctx.save(fig, "07_eviction_anatomy")
        return None
    rd, pk = row["runs_dir"], row["planner_key"]
    pa_ = plans or None
    fl = O.load_timeseries(rd, "fleet", [pk], plan_dir=pa_)
    ev = O.load_events(rd, [pk], kinds=["kill", "notice"], plan_dir=pa_)
    w0, w1 = float(fl.loc[fl.in_window, "t_lo"].min()), float(fl.loc[fl.in_window, "t_hi"].max())
    kills = ev[(ev["kind"] == "kill") & ev["t_s"].between(w0, w1)].drop_duplicates("t_s")
    # the isolated kill (its interval) when there is one, else the first kill with a full context
    # inside the window, else the first
    tk = np.sort(kills["t_s"].astype(float).to_numpy())
    iso = row.get("iso_kill_t")
    good = tk[(tk >= iso) & (tk < iso + 60)] if iso is not None and np.isfinite(iso) else \
        tk[(tk + ANATOMY_WINDOW[0] >= w0) & (tk + ANATOMY_WINDOW[1] <= w1)]
    if not len(tk):
        tk = np.array([float(iso) if iso is not None and np.isfinite(iso) else w0 - ANATOMY_WINDOW[0]])
    t0 = float(good[0] if len(good) else tk[0])
    isolated = iso is not None and np.isfinite(iso) and len(good) > 0
    lo, hi = t0 + ANATOMY_WINDOW[0], t0 + ANATOMY_WINDOW[1]
    f = fl[(fl["t_lo"] >= lo) & (fl["t_hi"] <= hi)].copy()
    f["m"] = (f["t_lo"] - t0) / 60
    dt = f["dt_s"].astype(float)
    st = arm_style(row["arm"])
    axes[0].plot(f["m"], f["committed_tokens"] / dt, color=st["color"], lw=1.2, drawstyle="steps-post")
    axes[0].set_ylabel("Committed\ntok/s")
    axes[0].set_ylim(bottom=0)
    req = O.load_requests(rd, [pk], columns=["release_s", "counted", "status", "ttft_s", "tpot_s"], plan_dir=pa_)
    r = req[(req["release_s"] >= lo) & (req["release_s"] < hi)].copy()
    r["b"] = np.floor((r["release_s"] - t0) / 30) * 30 / 60
    done = r[r["status"] == "completed"]
    for ax, col, lab, scale in ((axes[1], "ttft_s", "TTFT (s)", 1.0), (axes[2], "tpot_s", "TPOT (ms)", 1000.0)):
        q = done.groupby("b")[col].quantile([0.5, 0.9]).unstack()
        if len(q):
            ax.plot(q.index, q[0.5] * scale, color=INK, lw=1.2, drawstyle="steps-post", label="p50")
            ax.plot(q.index, q[0.9] * scale, color=INK, lw=1.0, ls="--", drawstyle="steps-post", label="p90")
        ax.set_ylabel(lab + "\nby release")
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper left", frameon=False, ncol=2)
    rc = r[r["counted"].astype(bool)]
    un = 100 * (rc["status"] != "completed").groupby(rc["b"]).mean()
    if len(un):
        axes[3].plot(un.index, un.to_numpy(), color=INK, lw=1.2, drawstyle="steps-post")
    axes[3].set_ylabel("Unfinished\n% by release")
    axes[3].set_ylim(0, max(5.0, float(un.max()) * 1.15 if len(un) else 5.0))
    for c, lab, col in NIC_CLASSES:
        if c in f:
            axes[4].plot(f["m"], f[c].astype(float) / dt, color=col, lw=1.2, drawstyle="steps-post", label=lab)
    axes[4].set_ylabel("NIC-busy s / s")
    axes[4].set_ylim(bottom=0)
    axes[4].legend(loc="upper left", frameon=False, ncol=3)
    axes[4].set_xlabel("Minutes from the kill")
    notices = ev[(ev["kind"] == "notice")]["t_s"].astype(float)
    for ax in axes:
        for t in kills["t_s"].astype(float):
            if lo <= t < hi:
                ax.axvline((t - t0) / 60, color=INK2, lw=0.8)
        for t in notices:
            if lo <= t < hi:
                ax.axvline((t - t0) / 60, color=INK2, lw=0.8, ls=":")
    axes[0].text(0.99, 0.95, "solid = kill, dotted = notice", transform=axes[0].transAxes, fontsize=6.5, ha="right",
                 color=INK2, va="top")
    ctx.title(fig, "Anatomy of one eviction" if isolated else "Around a kill (other kills nearby)",
              f"{row['shape']} at {row['load']:g}× load, {arm_label(row['arm'])}; 10 s series, 30 s request bins")
    f["t_rel_s"] = f["t_lo"] - t0
    ctx.save(fig, "07_eviction_anatomy", f.drop(columns=["m"]))
    return {"planner_key": pk, "shape": row["shape"], "arm": row["arm"], "load": float(row["load"]), "kill_t_s": t0,
            "isolated": bool(isolated)}


def chart_cost_breakdown(ctx: Ctx, envs: pd.DataFrame) -> pd.DataFrame:
    arms = arm_order(envs["arm"].unique()) if len(envs) else []
    rows = []
    for a in arms:
        e = envs[envs["arm"] == a].sort_values(X)
        if len(e) > 6:
            e = e.iloc[np.unique(np.linspace(0, len(e) - 1, 6).round().astype(int))]
        for _, r in e.iterrows():
            d = {"arm": a, "shape": r["shape"], "load": r["load"], X: r[X], "usd_per_mtok": r["usd_per_mtok"]}
            for p in COST_PARTS + ("refunded",):  # replicate means of per-run $/Mtok parts: sum = usd_per_mtok
                d[p] = r.get(f"mtok_{p}", np.nan)
            rows.append(d)
    T = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, max(len(arms), 1), figsize=(max(6.6, 1.55 * len(arms) + 1.5), 4.2), sharey=True,
                             squeeze=False)
    axes = axes[0]
    for ax, a in zip(axes, arms):
        t = T[T["arm"] == a].reset_index(drop=True)
        x = np.arange(len(t))
        gross = t[list(COST_PARTS)].fillna(0).clip(lower=0).sum(axis=1).to_numpy()
        gross = np.where(gross > 0, gross, np.nan)
        pos = np.zeros(len(t))
        for p in COST_PARTS:
            v = 100 * t[p].fillna(0).to_numpy() / gross
            if np.any(np.nan_to_num(v) > 0):
                ax.bar(x, v, bottom=pos, color=PART_COLORS[p], width=0.72, edgecolor="white", linewidth=0.8, label=p)
                pos += np.nan_to_num(v)
        v = 100 * t["refunded"].fillna(0).to_numpy() / gross
        if np.any(np.nan_to_num(v) < 0):
            ax.bar(x, v, color=PART_COLORS["refunded"], width=0.72, edgecolor="white", linewidth=0.8,
                   label="refunded")
        for xi, tot in zip(x, t["usd_per_mtok"]):
            ax.text(xi, 102, f"${tot:.3g}", ha="center", va="bottom", fontsize=6, color=INK2, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s:.0f}" for s in t[X]], fontsize=6.5)
        ax.set_title(arm_label(a), fontsize=8, loc="left", color=INK, pad=12)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.grid(axis="x", visible=False)
    if not arms:
        ST.insufficient(axes[0], "no envelope configs")
    else:
        g = T[list(COST_PARTS)].fillna(0).clip(lower=0).sum(axis=1)
        rmin = float(np.nanmin(np.r_[100 * T["refunded"].fillna(0) / g.where(g > 0), 0]))
        axes[0].set_ylim(min(-5.0, rmin - 5), 130)
        axes[0].set_yticks(np.arange(20 * math.ceil((min(-5.0, rmin - 5)) / 20), 101, 20))
    axes[0].set_ylabel("Share of the gross bill (%)")
    fig.supxlabel("Envelope configs by median per-user speed (tok/s)", fontsize=8, color=INK)
    hs, ls_ = ST.unique_legend(axes)
    order = [p for p in COST_PARTS + ("refunded",) if p in ls_]
    ctx.title(fig, "Cost breakdown of the cost-frontier configs",
              "bill categories as % of the gross bill; net $ per million output tokens above each bar")
    if order:  # a row under the header (after title(), which sets the header height)
        fig.legend([hs[ls_.index(p)] for p in order], order, loc="upper left",
                   bbox_to_anchor=(0.005, ctx.top(fig) + 0.01), ncol=len(order), frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, ctx.top(fig) - 0.06))
    ctx.written += ST.save(fig, ctx.out, "08_cost_breakdown")
    T.to_csv(ctx.out / "08_cost_breakdown.csv", index=False)
    ctx.written.append("08_cost_breakdown.csv")
    return T


def pick_headline(C: pd.DataFrame, slo: str, q_min: float, h: float, evicted: bool = False) -> Optional[pd.Series]:
    """Cheapest ($/Mtok) spot config at hazard h meeting the SLO at q_min; else the cheapest at h;
    else the cheapest spot-ff config. ``evicted``: only configs at h with a kill (mean kills > 0),
    and no spot-ff fallback (None when no such config)."""
    for arm in (f"spot-h{_hfmt(h)}",) + (() if evicted else ("spot-ff",)):
        c = C[(C["arm"] == arm) & np.isfinite(C["usd_per_mtok"].astype(float))]
        if evicted and "kills" in c:
            c = c[c["kills"].astype(float) > 0]
        if "saturated" in c and (~c["saturated"].astype(bool)).any():
            c = c[~c["saturated"].astype(bool)]
        if not len(c):
            continue
        ok = c[c.get(f"q_{slo}", pd.Series(np.nan, index=c.index)) >= q_min]
        return (ok if len(ok) else c).sort_values("usd_per_mtok").iloc[0]
    return None


def chart_cdfs(ctx: Ctx, P: pd.DataFrame, head: Optional[pd.Series], plans, why: str = "") -> pd.DataFrame:
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6))
    rows = []
    if head is None:
        for ax in axes:
            ST.insufficient(ax, "no headline config")
        ctx.title(fig, "Latency CDFs, headline config")
        ctx.save(fig, "09_latency_cdfs")
        return pd.DataFrame()
    sel = P[(P["candidate_key"] == head["candidate_key"]) & (P["load"] == head["load"]) &
            P["arm"].str.startswith("spot")]
    arms = arm_order(sel["arm"].unique())
    for a in arms:
        ks = sel[sel["arm"] == a]
        req = pd.concat([O.load_requests(rd, list(g["planner_key"]), columns=["counted", "status", "ttft_s", "tpot_s"],
                                         plan_dir=plans or None) for rd, g in ks.groupby("runs_dir")])
        r = req[req["counted"].astype(bool)]
        n = len(r)
        st = arm_style(a)
        done = (r["status"] == "completed").to_numpy()
        for ax, col, scale in ((axes[0], "ttft_s", 1.0), (axes[1], "tpot_s", 1000.0)):
            # one value per counted request: unfinished = +inf; a completed request without a TPOT
            # (one output token) = 0, as in the SLO check
            v = np.where(done, r[col].astype(float).fillna(0.0).to_numpy(), np.inf) * scale
            v.sort()
            y = np.arange(1, n + 1) / max(n, 1)
            fin = np.isfinite(v)
            ax.plot(v[fin], y[fin], color=st["color"], ls=st["ls"], lw=1.3, label=arm_label(a))
            for qq in (0.5, 0.9, 0.99):  # the same basis as the curve: the ceil(q·n)-th value
                val = v[max(math.ceil(qq * n) - 1, 0)] / scale if n else np.nan
                rows.append({"arm": a, "metric": col, "quantile": qq, "value": float(val), "n_counted": n})
    for ax, lab in ((axes[0], "TTFT (s)"), (axes[1], "TPOT (ms)")):
        ax.set_xscale("log")
        ST.plain_log(ax, "x")
        ax.set_xlabel(lab)
        ax.set_ylim(0, 1.01)
        ax.set_ylabel("Fraction of counted requests")
    axes[1].legend(loc="lower right", frameon=False)
    ctx.title(fig, "Latency CDFs: no evictions vs evicted",
              f"{head['shape']} at {head['load']:g}× load{why}; unfinished requests = +∞; TTFT is compute-only")
    T = pd.DataFrame(rows)
    ctx.save(fig, "09_latency_cdfs", T)
    return T


def chart_shapes(ctx: Ctx, envs: pd.DataFrame, headline_h: float) -> pd.DataFrame:
    cols = ["arm", "rank", X, "usd_per_mtok", "tok_s_per_gpu", "shape", "fleet", "load", "policy_label", "n_reps",
            "candidate_key"] + [c for c in envs.columns if c.startswith(ROLES)]
    S = envs.sort_values(["arm", X]).copy()
    if "policy_label" in S and len(S):  # exact ties between recovery policies: one entry
        k = ["arm", "shape", "load", X, "usd_per_mtok"]
        n = S.groupby(k, dropna=False)["policy_label"].transform("nunique")
        S["policy_label"] = np.where(n > 1, n.astype(str) + " policies tie", S["policy_label"])
        S = S.drop_duplicates(k)
    S["rank"] = S.groupby("arm").cumcount() + 1
    S = S[[c for c in dict.fromkeys(cols) if c in S]]
    show = [a for a in ("on-demand", f"spot-h{_hfmt(headline_h)}") if a in set(S["arm"])]
    if len(show) < 2:
        show = arm_order(S["arm"].unique())[:2]
    width = max(40, 150 // max(len(show), 1))  # monospace chars that fit one panel at 5.9 pt

    def key_lines(a: str) -> list[str]:
        out = []
        for _, r in S[S["arm"] == a].iterrows():
            pol = f", {r['policy_label']}" if a != "on-demand" and r.get("policy_label") else ""  # od: any
            txt = (f"{r['shape']} @{r['load']:g}× load{pol}  "
                   f"({r[X]:.0f} tok/s, ${r['usd_per_mtok']:.3g}/Mtok)")
            out += textwrap.wrap(txt, width - 4, initial_indent=f"{int(r['rank']):>2}  ",
                                 subsequent_indent="    ", break_on_hyphens=False)
        return out

    keys_by = {a: key_lines(a) for a in show}
    n_key = max([len(k) for k in keys_by.values()] + [1])
    key_h = 0.115 * n_key + 0.2
    fig = plt.figure(figsize=(7.8, 3.9 + key_h))
    gs = fig.add_gridspec(2, max(len(show), 1), height_ratios=[3.3, key_h], hspace=0.32, wspace=0.12)
    axes = [fig.add_subplot(gs[0, i]) for i in range(max(len(show), 1))]
    for i in range(1, len(axes)):
        axes[i].sharey(axes[0])
        axes[i].tick_params(labelleft=False)
    for j, (ax, a) in enumerate(zip(axes, show)):
        e = S[S["arm"] == a]
        st = arm_style(a)
        ax.plot(e[X], e["usd_per_mtok"], color=st["color"], ls=st["ls"], marker=st["marker"], mfc=st["mfc"], ms=4,
                lw=1.4)
        for i, (_, r) in enumerate(e.iterrows()):
            ax.annotate(str(int(r["rank"])), (r[X], r["usd_per_mtok"]), xytext=(-7, 3) if i % 2 else (4, -9),
                        textcoords="offset points", fontsize=6.5, color=INK)
        keys = keys_by[a]
        _log_axis(ax, "x")
        _log_axis(ax, "y")
        ax.set_title(arm_label(a), loc="left", fontsize=8)
        ax.set_xlabel("Median per-user speed (tok/s)")
        ax.margins(x=0.08, y=0.12)
        kx = fig.add_subplot(gs[1, j])
        kx.axis("off")
        kx.text(0, 1, "\n".join(keys), va="top", ha="left", fontsize=5.9, color=INK, family="DejaVu Sans Mono",
                transform=kx.transAxes, linespacing=1.25)
    if not show:
        ST.insufficient(axes[0], "no envelope")
    axes[0].set_ylabel("$ per million output tokens")
    ctx.title(fig, "Winning shapes along the cost frontier",
              "numbered by speed; instance type, TP/PP, replicas, load, policy")
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.03, top=ctx.top(fig) - 0.02)
    ctx.written += ST.save(fig, ctx.out, "10_shapes")
    S.to_csv(ctx.out / "10_shapes.csv", index=False)
    ctx.written.append("10_shapes.csv")
    return S


def _read_pooled(path: Path) -> pd.DataFrame:
    """A previous run's ``points_pooled.csv`` (or the fig dir holding it)."""
    path = Path(path)
    f = path / "points_pooled.csv" if path.is_dir() else path
    if not f.is_file():
        raise SystemExit(f"--compare-fitted: {f} not found (run frontier_charts on the fitted sweep first)")
    return pd.read_csv(f)


def replay_pairs(C: pd.DataFrame, slo: str, min_completion: float, source: str) -> pd.DataFrame:
    """Each eviction-arm config against the same candidate and load in ``spot-ff`` of the same
    frame: Δ $/Mtok %, Δ tok/s/GPU %, Δ q points; ``status`` = ``zero-output`` (failure-free
    commits nothing: no ratio), ``overloaded`` (failure-free completes < min_completion), else
    ``healthy``."""
    qc = f"q_{slo}"
    ff = C[C["arm"] == "spot-ff"]
    ev = C[C["arm"].map(is_eviction_arm)]
    cols = ["candidate_key", "load", "usd_per_mtok", "tok_s_per_gpu", "completion"] + ([qc] if qc in C else []) + \
        (["tok_s_per_gpu_lo"] if "tok_s_per_gpu_lo" in C else [])
    m = ev.merge(ff[cols], on=["candidate_key", "load"], suffixes=("", "_ff"))
    if not len(m):
        return pd.DataFrame(columns=["source", "arm", "hazard", "status"] + [c for c, _ in REPLAY_METRICS])
    tok_ff = m["tok_s_per_gpu_ff"].astype(float)
    out = pd.DataFrame({
        "source": source, "arm": m["arm"], "hazard": m["hazard"].astype(float), "candidate_key": m["candidate_key"],
        "load": m["load"], "shape": m.get("shape"), "n_reps": m.get("n_reps"),
        "ff_usd_per_mtok": m["usd_per_mtok_ff"], "usd_per_mtok": m["usd_per_mtok"],
        "pct_usd_per_mtok": 100 * (m["usd_per_mtok"] / m["usd_per_mtok_ff"] - 1),
        "ff_tok_s_per_gpu": tok_ff, "tok_s_per_gpu": m["tok_s_per_gpu"],
        "pct_tok_s_per_gpu": 100 * (m["tok_s_per_gpu"] / tok_ff.where(tok_ff > 0) - 1),
        "ff_completion": m["completion_ff"], "completion": m["completion"],
        "d_q_pts": 100 * (m[qc] - m[f"{qc}_ff"]) if qc in C else np.nan,
    })
    # zero-output: the failure-free config (any replicate, where pooled) commits nothing
    zero = ~(tok_ff > 0)
    if "tok_s_per_gpu_lo_ff" in m:
        zero |= ~(m["tok_s_per_gpu_lo_ff"].astype(float) > 0)
    over = ~zero & ~(m["completion_ff"].astype(float) >= min_completion)
    out["status"] = np.where(zero, "zero-output", np.where(over, "overloaded", "healthy"))
    return out


REPLAY_METRICS = (("pct_usd_per_mtok", "Δ $ per Mtok (%)"), ("pct_tok_s_per_gpu", "Δ tok/s per GPU (%)"),
                  ("d_q_pts", "Δ SLO attainment (points)"))


def chart_replay(ctx: Ctx, C: pd.DataFrame, fitted: Optional[pd.DataFrame], slo: str,
                 min_completion: float) -> dict:
    """Chart 11: replay arms (at realised hazard) vs fitted-hazard arms, each paired with the
    failure-free config of its own sweep."""
    own = C if fitted is None else C[~C["arm"].str.startswith("spot-h")]
    T = replay_pairs(own, slo, min_completion, "this sweep")
    if fitted is not None:
        fa = fitted["arm"].astype(str)
        T = pd.concat([T, replay_pairs(fitted[(fa == "spot-ff") | fa.str.startswith("spot-h")], slo,
                                       min_completion, "compare-fitted")], ignore_index=True)
    arms = arm_order(T["arm"].dropna().unique()) if len(T) else []
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 4.3))
    hz = [float(h) for h in T["hazard"] if np.isfinite(float(h)) and float(h) > 0] if len(T) else []
    hz += [TRACE_FITTED_H[replay_az(a)] for a in arms if a.startswith("replay-") and replay_az(a) in TRACE_FITTED_H]
    lo, hi = (min(hz) / 1.6, max(hz) * 1.6) if hz else (0.3, 30.0)
    meds = []
    off: dict = {}
    for ax, (col, lab) in zip(axes, REPLAY_METRICS):
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        bad = T[T["status"] == "overloaded"]
        ax.scatter(bad["hazard"], bad[col], s=9, facecolors="none", edgecolors=MUTED, lw=0.5, zorder=1)
        for a in arms:
            g = T[(T["arm"] == a) & (T["status"] == "healthy")]
            v = g[col].astype(float)
            v = v[np.isfinite(v)]
            if not len(v):
                continue
            st = arm_style(a)
            h = float(g["hazard"].iloc[0])
            ax.scatter(np.full(len(v), h), v, s=8, color=st["color"], alpha=0.18, lw=0, zorder=2)
            q1, md, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([h, h], [q1, q3], color=st["color"], lw=1.6, zorder=3)
            ax.plot([h], [md], marker=st["marker"], color=st["color"], mfc=st["mfc"], mew=1.3, ms=6.5, ls="none",
                    zorder=4)
            if a.startswith("replay-") and replay_az(a) in TRACE_FITTED_H:
                f = TRACE_FITTED_H[replay_az(a)]
                ax.plot([h, f], [md, md], color=st["color"], ls=":", lw=1.0, zorder=3)
                ax.plot([f], [md], marker="|", color=st["color"], ms=7, ls="none", zorder=3)
            meds.append({"arm": a, "source": g["source"].iloc[0], "hazard": h, "metric": col, "median": md,
                         "q25": q1, "q75": q3, "n": int(len(v))})
        ax.set_xscale("log")
        ST.plain_log(ax, "x")
        ax.set_xlim(lo, hi)
        hv = T.loc[T["status"] == "healthy", col].astype(float)
        hv = hv[np.isfinite(hv)]
        if len(hv):  # scale to the healthy configs; overloaded outliers beyond are counted, not drawn
            a_, b_ = float(min(hv.min(), 0.0)), float(max(hv.max(), 0.0))
            pad = max(0.12 * (b_ - a_), 0.05)
            ax.set_ylim(a_ - pad, b_ + pad)
            ov = bad[col].astype(float)
            off[col] = int(((ov < a_ - pad) | (ov > b_ + pad)).sum())
        ax.set_xlabel("Evictions per instance-day")
        ax.set_title(lab, loc="left", fontsize=8)
    extra = [Line2D([], [], color=INK2, ls=":", marker="|", lw=1.0, label="realised → fitted h of the same AZ"),
             Line2D([], [], color=MUTED, marker="o", mfc="none", ls="none", ms=4,
                    label=f"overloaded (no-eviction completes < {min_completion:.0%}); not in medians")]
    top = _arm_legend(fig, arms, extra)
    st_ = T["status"] if len(T) else pd.Series(dtype=str)
    n_zero = int((st_ == "zero-output").sum())
    n_over = int((st_ == "overloaded").sum())
    gain = int(((st_ == "overloaded") & (T["pct_tok_s_per_gpu"] > 0)).sum()) if len(T) else 0
    rel = []
    for a in arms:
        if a.startswith("replay-"):
            f = TRACE_FITTED_H.get(replay_az(a))
            h = arm_hazard(a)
            rel.append(f"{replay_az(a)} {h:.2g}/day" + (f" vs fitted {f:g} ({h / f:.2f}×)" if f else ""))
    has_fit = any(a.startswith("spot-h") for a in arms)
    src = ("Fitted arms from --compare-fitted, paired within that sweep" if fitted is not None else
           "Fitted arms from this sweep" if has_fit else "No fitted-hazard arms supplied (--compare-fitted)")
    cap = ("Realised hazard: " + "; ".join(rel) + ". " if rel else "") + \
        (f"{n_zero} zero-output configs (a no-eviction seed commits nothing) dropped; {n_over} overloaded "
         f"configs ({gain} gain throughput: the drain sheds queued work; off-scale per panel: "
         f"{', '.join(str(off.get(c, 0)) for c, _ in REPLAY_METRICS)}). {src}.")
    fig.text(0.01, 0.012, "\n".join(textwrap.wrap(cap, 165)), fontsize=6.6, color=INK2, ha="left", va="bottom")
    ctx.title(fig, "Trace replay vs fitted hazards: change vs no evictions",
              f"same candidate and load, replicate means; median and IQR over healthy configs; {slo} SLO")
    ctx.save(fig, "11_replay_vs_fitted", T, rect=(0, 0.075, 1, top))
    M = pd.DataFrame(meds)
    M.to_csv(ctx.out / "11_replay_vs_fitted_medians.csv", index=False)
    ctx.written.append("11_replay_vs_fitted_medians.csv")
    return {"realised_h": {a: arm_hazard(a) for a in arms if a.startswith("replay-")},
            "fitted_h": {a: TRACE_FITTED_H.get(replay_az(a)) for a in arms if a.startswith("replay-")},
            "n_zero_output": n_zero, "n_overloaded": n_over, "n_overloaded_gain": gain,
            "medians": M.to_dict("records")}


# ------------------------------------------------------------------------------ shapes vs speed (13-16)
CHART_NOTES: dict = {}  # chart number (str) -> extra footnote line (--note 15="...")
SHAPE_YCOL = ["usd_per_mtok_norefund"]  # charts 13-16 rank by this ($/Mtok, refund off; --refund-on: usd_per_mtok)
REPLICA_UNIT = ["auto"]  # chart 14: "gpus" (TP × PP), "nodes" (PP × instances per stage), "auto"
POLICY_LABELS = {"overprovision_fallback": "SpotHedge-style (single zone)"}
POLICY_SLOTS = (5, 6, 7, 2, 4)  # chart 16 policy colours (its one arm is drawn as policies, not arms)
OTHER_TYPE = "#c9c9c9"  # chart 13: instance types beyond the 8 palette slots
NO_FIT = "#f4f4f4"
_PROVIDER = Path(__file__).resolve().parents[1] / "providers" / "aws.toml"


def _instance_gpus_table() -> dict:
    try:
        from tools.common.run_files import read_toml
        prov = read_toml(_PROVIDER) or {}
    except Exception:  # noqa: BLE001  (a missing provider file only loses the node count)
        return {}
    return {it["name"]: int(it["gpus"]) for it in prov.get("instance_type") or [] if "name" in it and "gpus" in it}


def _int(v, d: int = 1) -> int:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return d
    return int(f) if np.isfinite(f) and f > 0 else d


def shape_parts(row: pd.Series, inst_gpus: Optional[dict] = None) -> dict:
    """The parts of a config's shape that charts 13-14 show, per role present: instance type,
    a compact parallelism label (``TP8 PP3 ×2``; P/D ``P TP4 ×2 / D TP8 ×1``), GPUs per replica
    (TP × PP), nodes per replica (PP × ⌈TP / GPUs per instance⌉: the planner places one instance
    per PP stage) and replicas. ``types`` / ``label`` join the roles; ``mixed`` = some spot
    fraction strictly between 0 and 1."""
    inst_gpus = inst_gpus or {}
    roles = [r for r in ROLES if isinstance(row.get(f"{r}_instance_type"), str)]
    out: dict = {"roles": roles, "mixed": False}
    types, labels = [], []
    for r in roles:
        it = row[f"{r}_instance_type"]
        tp, pp, ep, reps = (_int(row.get(f"{r}_{k}")) for k in ("tp", "pp", "ep", "replicas"))
        reps = _int(row.get(f"{r}_replicas"), 0)
        g = inst_gpus.get(it)
        per_stage = max(1, math.ceil(tp / g)) if g else 1
        lab = f"TP{tp}" + (f" PP{pp}" if pp > 1 else "") + (f" EP{ep}" if ep > 1 else "") + f" ×{reps}"
        sf = row.get(f"{r}_spot_fraction")
        if sf is not None and pd.notna(sf) and 0 < float(sf) < 1:
            out["mixed"] = True
        pre = "" if r == "aggregated" else r[0].upper() + " "
        types.append(pre + it.replace(".48xlarge", ".48xl").replace("xlarge", "xl"))
        labels.append(pre + lab)
        out[f"{r}_gpus_per_replica"] = tp * pp
        out[f"{r}_nodes_per_replica"] = pp * per_stage
        out[f"{r}_n_replicas"] = reps
    out["types"] = " / ".join(types) if types else "?"
    out["label"] = " / ".join(labels) if labels else "?"
    return out


def winners(C: pd.DataFrame, QB: pd.DataFrame, q_min: float, ycol: str) -> pd.DataFrame:
    """Per (arm, speed): the cheapest config by ``ycol`` meeting the budget at q ≥ q_min (the
    chart 04a / 05 rule, `cheapest_by_budget`) with its shape parts (`shape_parts`), policy and
    attainment. Replay arms are left out."""
    W = cheapest_by_budget(C[~C["arm"].astype(str).str.startswith("replay-")], QB, q_min, ycol)
    if not len(W):
        return W
    W = W.rename(columns={"q": "q_budget"})
    desc = [c for c in C.columns if c.startswith(ROLES) or c in ("policy", "policy_label", "gpus")]
    W = W.merge(C[CONFIG + [c for c in desc if c not in W]], on=CONFIG, how="left")
    ig = _instance_gpus_table()
    parts = pd.DataFrame([shape_parts(r, ig) for _, r in W.iterrows()], index=W.index)
    return pd.concat([W, parts.drop(columns=["roles"])], axis=1)


def _speed_edges(speeds=SPEED_GRID) -> np.ndarray:
    s = np.asarray(speeds, float)
    mid = np.sqrt(s[:-1] * s[1:])
    return np.concatenate([[s[0] ** 2 / mid[0]], mid, [s[-1] ** 2 / mid[-1]]])


_SPEED_XMAX = [math.inf]  # charts 13-15: right end of the speed axis (set per model by shape_charts)


def _speed_xmax(speeds: Iterable[float], pad_steps: int = 2) -> float:
    """Right edge of the speed axis: ``pad_steps`` grid cells past the fastest budget with data."""
    v = [float(x) for x in speeds if np.isfinite(float(x))]
    e = _speed_edges()
    if not v:
        return float(e[-1])
    i = int(np.argmin(np.abs(SPEED_GRID - max(v))))
    return float(e[min(i + 1 + pad_steps, len(e) - 1)])


def _speed_axis(ax, speeds=SPEED_GRID) -> None:
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    e = _speed_edges(speeds)
    e = np.r_[e[0], min(float(e[-1]), _SPEED_XMAX[0])]
    ax.set_xscale("log")
    ax.set_xlim(e[0], e[-1])
    ticks = [t for t in (2, 5, 10, 20, 50, 100, 200, 500) if e[0] <= t <= e[-1]]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())


def _strip_arms(arms: Iterable[str]) -> List[str]:
    return [a for a in arm_order(arms) if not a.startswith("replay-")]


def _segments(w: pd.DataFrame) -> List[dict]:
    """Runs of consecutive grid speeds won by the same (instance types, label)."""
    by = w.set_index("speed")
    segs: List[dict] = []
    for i, s in enumerate(SPEED_GRID):
        key = (by.at[s, "types"], by.at[s, "label"]) if s in by.index else None
        if segs and segs[-1]["key"] == key and segs[-1]["i1"] == i - 1:
            segs[-1]["i1"] = i
        else:
            segs.append({"key": key, "i0": i, "i1": i,
                         "mixed": bool(by.at[s, "mixed"]) if key else False})
    return [g for g in segs if g["key"] is not None]


def shape_agreement(W: pd.DataFrame, a: str, b: str) -> dict:
    """Budgets where both arms have a winner, and how many pick the same instance type(s) and
    parallelism × replicas (``same_shape``), also at the same load (``same_config``)."""
    x = W[W["arm"] == a].set_index("speed")
    y = W[W["arm"] == b].set_index("speed")
    both = x.index.intersection(y.index)
    if not len(both):
        return {"n": 0, "same_shape": 0, "same_config": 0, "differ_speeds": []}
    xs, ys = x.loc[both], y.loc[both]
    same = (xs["types"] == ys["types"]) & (xs["label"] == ys["label"])
    samec = same & np.isclose(xs["load"].astype(float), ys["load"].astype(float))
    return {"n": int(len(both)), "same_shape": int(same.sum()), "same_config": int(samec.sum()),
            "differ_speeds": [float(s) for s in both[~same.to_numpy()]]}


def _footer(fig, text: str, width: int = 150) -> float:
    lines = textwrap.wrap(text, width)
    fig.text(0.01, 0.008, "\n".join(lines), ha="left", va="bottom", fontsize=6.7, color=INK2, linespacing=1.3)
    return (0.16 * len(lines) + 0.06) / fig.get_figheight()


def chart_shape_strip(ctx: Ctx, W: pd.DataFrame, ycol: str, arms: Optional[Sequence[str]] = None) -> dict:
    """Chart 13: per arm row and grid speed, the winning config's instance type (colour) and
    parallelism × replicas (label where it fits). ``arms``: the rows (default: arms with a
    winner); an arm without any winner is an all-grey row."""
    from matplotlib.patches import Patch, Rectangle
    arms = _strip_arms(arms if arms is not None else (W["arm"].unique() if len(W) else []))
    counts = W["types"].value_counts() if len(W) else pd.Series(dtype=int)
    types = sorted(counts.index, key=lambda t: (-counts[t], t))
    pal = {t: SLOTS[i] for i, t in enumerate(sorted(types[:8]))}
    if len(types) > 8:
        pal.update({t: OTHER_TYPE for t in types[8:]})
    row_h = 0.8
    fig = plt.figure(figsize=(7.6, 1.95 + row_h * max(len(arms), 1)))
    ax = fig.add_subplot(111)
    edges = _speed_edges()
    stats: dict = {}
    for i, a in enumerate(arms):
        y0 = len(arms) - 1 - i
        xr = min(float(edges[-1]), _SPEED_XMAX[0])
        ax.add_patch(Rectangle((edges[0], y0 + 0.06), xr - edges[0], 0.88, color=NO_FIT, lw=0, zorder=0))
        for g in _segments(W[W["arm"] == a]):
            x0, x1 = edges[g["i0"]], edges[g["i1"] + 1]
            ax.add_patch(Rectangle((x0, y0 + 0.06), x1 - x0, 0.88, facecolor=pal.get(g["key"][0], OTHER_TYPE),
                                   alpha=0.62, edgecolor="white", lw=1.6, zorder=1))
            g.update(arm=a, y0=y0, x0=x0, x1=x1)
            stats.setdefault("segs", []).append(g)
    ax.set_ylim(0, max(len(arms), 1))
    _speed_axis(ax)
    ax.set_yticks(np.arange(len(arms)) + 0.5)
    ax.set_yticklabels([arm_label(a).replace("Spot, h = ", "Spot, h = ") for a in reversed(arms)])
    ax.tick_params(axis="y", length=0)
    ax.grid(False)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Required per-user speed (tok/s) = 1 / TPOT budget")
    hs = [Patch(facecolor=pal[t], alpha=0.62, label=t) for t in sorted(t for t in pal if pal[t] != OTHER_TYPE)]
    if any(c == OTHER_TYPE for c in pal.values()):
        hs.append(Patch(facecolor=OTHER_TYPE, label="other types"))
    hs.append(Patch(facecolor=NO_FIT, label="no config meets it"))
    # agreement lines: spot-ff vs on-demand, each eviction arm vs spot-ff
    notes, agree = [], {}
    if "on-demand" in arms and "spot-ff" in arms:
        agree["spot-ff_vs_on-demand"] = s0 = shape_agreement(W, "spot-ff", "on-demand")
        notes.append(f"No evictions vs on-demand: same shape at {s0['same_shape']}/{s0['n']} budgets")
    for a in arms:
        if a.startswith("spot-h") and "spot-ff" in arms:
            agree[f"{a}_vs_spot-ff"] = s1 = shape_agreement(W, a, "spot-ff")
            notes.append(f"h = {_hfmt(arm_hazard(a))} vs no evictions: " +
                         (f"{s1['same_shape']}/{s1['n']}" if s1["n"] else "no config meets any budget"))
    mixed = any(g["mixed"] for g in stats.get("segs", []))
    foot = ("; ".join(notes)
            + ". Same shape = same instance type(s), parallelism and replica count (load may differ)."
            + (" * = mixed spot/on-demand fleet." if mixed else ""))
    if CHART_NOTES.get("13"):
        foot += " Note: " + CHART_NOTES["13"]
    fh = _footer(fig, foot, 160)
    ctx.title(fig, "Winning shape at each per-user speed budget",
              f"cheapest config meeting {ctx.slo} TTFT + the TPOT budget at q ≥ {ctx.q_min:g}, by "
              f"{'$/Mtok, refund off' if ycol.endswith('norefund') else '$/Mtok'}; colour = instance type")
    top = ctx.top(fig)
    ncol = min(len(hs), 5)
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.005, top + 0.005), ncol=ncol, frameon=False,
               fontsize=7, handlelength=1.4, columnspacing=1.2)
    top -= (0.2 * math.ceil(len(hs) / ncol) + 0.05) / fig.get_figheight()
    fig.tight_layout(rect=(0, fh + 0.02, 1, top))
    # labels where they fit: horizontal, else vertical, else none (the CSV has every cell)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    to_px = ax.transData.transform
    for g in stats.get("segs", []):
        txt = g["key"][1] + ("*" if g["mixed"] else "")
        xm = math.sqrt(g["x0"] * g["x1"])
        (px0, py0), (px1, py1) = to_px((g["x0"], g["y0"] + 0.06)), to_px((g["x1"], g["y0"] + 0.94))
        w, h = px1 - px0, py1 - py0
        two = txt.replace(" / ", "\n", 1) if " / " in txt else txt.replace(" ×", "\n×", 1)
        for lab_, rot in ((txt, 0), (two, 0), (txt, 90)):
            t = ax.text(xm, g["y0"] + 0.5, lab_, ha="center", va="center", fontsize=6, color=INK, rotation=rot,
                        zorder=3, linespacing=1.1)
            bb = t.get_window_extent(rend)
            if bb.width <= w - 3 and bb.height <= h - 3:
                break
            t.remove()
    ctx.written += ST.save(fig, ctx.out, "13_shape_strip")
    cols = ["arm", "speed", ycol, "q_budget", "types", "label", "mixed", "load", "candidate_key", "policy_label",
            "shape"] + [c for c in W.columns if c.endswith(("_gpus_per_replica", "_nodes_per_replica", "_n_replicas"))]
    W[[c for c in dict.fromkeys(cols) if c in W]].to_csv(ctx.out / "13_shape_strip.csv", index=False)
    ctx.written.append("13_shape_strip.csv")
    return {"agreement": agree, "type_colours": {t: c for t, c in pal.items()}}


def replica_unit(W: pd.DataFrame) -> str:
    """``nodes`` when most winning configs span instances (PP > 1), else ``gpus``
    (``REPLICA_UNIT`` overrides)."""
    if REPLICA_UNIT[0] != "auto":
        return REPLICA_UNIT[0]
    pp = [c for c in W.columns if c.endswith("_pp")]
    if not len(W) or not pp:
        return "gpus"
    multi = (W[pp].apply(pd.to_numeric, errors="coerce").fillna(1).max(axis=1) > 1).mean()
    return "nodes" if multi >= 0.5 else "gpus"


def chart_shape_size(ctx: Ctx, W: pd.DataFrame) -> dict:
    """Chart 14: GPUs (or nodes) per replica and replica count of each arm's winner vs speed,
    one row per role."""
    from matplotlib.ticker import FixedLocator, NullLocator
    arms = _strip_arms(W["arm"].unique()) if len(W) else []
    roles = [r for r in ROLES if f"{r}_n_replicas" in W and W[f"{r}_n_replicas"].notna().any()] or ["aggregated"]
    unit = replica_unit(W)
    per = "nodes_per_replica" if unit == "nodes" else "gpus_per_replica"
    fig, axes = plt.subplots(len(roles), 2, figsize=(7.6, 1.2 + 2.5 * len(roles)), squeeze=False, sharex=True)
    for j, r in enumerate(roles):
        for k, (col, lab) in enumerate(((f"{r}_{per}", ("Nodes" if unit == "nodes" else "GPUs") + " per replica"),
                                        (f"{r}_n_replicas", "Replicas"))):
            ax = axes[j, k]
            vals = []
            for a in arms:
                g = W[W["arm"] == a].set_index("speed").reindex(SPEED_GRID)
                if col not in g or not g[col].notna().any():
                    continue
                st = arm_style(a)
                od = a == "on-demand"
                ax.plot(_speed_edges()[:-1], g[col].to_numpy(float), drawstyle="steps-post", color=st["color"],
                        ls=st["ls"], lw=3.4 if od else 1.5, alpha=0.5 if od else 1.0, zorder=2 if od else 3)
                vals += list(g[col].dropna())
            _speed_axis(ax)
            if vals:
                hi = max(vals)
                ax.set_yscale("log", base=2)
                tk = [2 ** i for i in range(0, int(math.log2(max(hi, 1))) + 2)]
                ax.set_ylim(0.8, tk[-1] * 1.25)
                ax.yaxis.set_major_locator(FixedLocator(tk))
                ax.set_yticklabels([str(t) for t in tk])
                ax.yaxis.set_minor_locator(NullLocator())
            else:
                ST.insufficient(ax, "no winning config")
            role = "" if r == "aggregated" else f"{r.capitalize()}: "
            ax.set_title(role + lab, loc="left", fontsize=8)
            if j == len(roles) - 1:
                ax.set_xlabel("Required per-user speed (tok/s)")
    top = _arm_legend(fig, arms)
    defn = ("nodes = PP stages × instances per stage" if unit == "nodes" else "GPUs = TP × PP")
    ctx.title(fig, "Size of the winning replica, and how many, vs per-user speed",
              f"winner as in chart 13; {defn}; on-demand drawn wide underneath")
    ctx.save(fig, "14_shape_size", rect=(0, 0, 1, top))
    T = W[["arm", "speed", "types", "label"] + [c for c in W.columns if c.endswith(
        ("_gpus_per_replica", "_nodes_per_replica", "_n_replicas"))]]
    T.to_csv(ctx.out / "14_shape_size.csv", index=False)
    ctx.written.append("14_shape_size.csv")
    return {"unit": unit}


def naive_picks(C: pd.DataFrame, QB: pd.DataFrame, q_min: float, ycol: str) -> pd.DataFrame:
    """Per speed: what a failure-free simulator would pick, the cheapest ``spot-ff`` config by
    ``ycol`` meeting the budget at q ≥ q_min. Exact cost ties (recovery policies are re-labelled
    copies without evictions) go to the candidate run in the most eviction arms."""
    ff = C[C["arm"] == "spot-ff"]
    m = QB[(QB["arm"] == "spot-ff") & (QB["q"] >= q_min)].merge(ff[CONFIG + [ycol, "shape", "policy_label"]], on=CONFIG)
    m = m[np.isfinite(m[ycol].astype(float))]
    if not len(m):
        return m
    ev = C[C["arm"].map(lambda a: isinstance(a, str) and a.startswith("spot-h"))]
    cov = ev.groupby(["candidate_key", "load"])["arm"].nunique().rename("n_ev_arms").reset_index()
    m = m.merge(cov, on=["candidate_key", "load"], how="left").fillna({"n_ev_arms": 0})
    best = m.groupby("speed")[ycol].transform("min")
    m = m[m[ycol] <= best * (1 + 1e-9)]
    m = m.sort_values(["speed", "n_ev_arms", ycol, "candidate_key"], ascending=[True, False, True, True])
    return m.drop_duplicates("speed").reset_index(drop=True)


def naive_regret(C: pd.DataFrame, QB: pd.DataFrame, q_min: float, ycol: str) -> pd.DataFrame:
    """Chart 15 table: per (speed, eviction arm), the failure-free pick (`naive_picks`) evaluated
    in that arm (same candidate and load; else the same shape and load under another policy,
    ``match``), against the eviction-aware pick (the arm's cheapest config meeting the budget)."""
    N = naive_picks(C, QB, q_min, ycol)
    arms = [a for a in arm_order(C["arm"].unique()) if a.startswith("spot-h")]
    if not len(N) or not arms:
        return pd.DataFrame()
    qb = QB.set_index(CONFIG + ["speed"])["q"]
    Ci = C.set_index(CONFIG)
    A = cheapest_by_budget(C[C["arm"].isin(arms)], QB, q_min, ycol).set_index(["arm", "speed"])
    od = cheapest_by_budget(C[C["arm"] == "on-demand"], QB, q_min, ycol).set_index("speed")
    rows = []
    for _, n in N.iterrows():
        s, ck, ld = n["speed"], n["candidate_key"], n["load"]
        for a in arms:
            match, key = "same candidate", (a, ck, ld)
            if key not in Ci.index:
                alt = C[(C["arm"] == a) & (C["shape"] == n["shape"]) & np.isclose(C["load"].astype(float), ld)]
                if len(alt):
                    alt = alt.sort_values("candidate_key").iloc[0]
                    key, match = (a, alt["candidate_key"], alt["load"]), f"same shape, {alt['policy_label']}"
                else:
                    key, match = None, "not run"
            r = {"speed": s, "tpot_budget_ms": 1000.0 / s, "arm": a, "hazard": arm_hazard(a),
                 "naive_candidate_key": ck, "naive_load": ld, "naive_shape": n["shape"],
                 "naive_policy": n["policy_label"], "naive_q_ff": n["q"], f"naive_{ycol}_ff": n[ycol], "match": match}
            if key is not None:
                qv = qb.get(key + (s,), np.nan)
                r.update({"naive_q_ev": qv, f"naive_{ycol}_ev": float(Ci.at[key, ycol]),
                          "naive_kills": float(Ci.at[key, "kills"]) if "kills" in Ci else np.nan,
                          "naive_meets_ev": bool(qv >= q_min) if np.isfinite(qv) else False})
            else:
                r.update({"naive_q_ev": np.nan, f"naive_{ycol}_ev": np.nan, "naive_kills": np.nan,
                          "naive_meets_ev": False})
            if (a, s) in A.index:
                w = A.loc[(a, s)]
                r.update({"aware_candidate_key": w["candidate_key"], "aware_load": w["load"], "aware_shape": w["shape"],
                          f"aware_{ycol}": w[ycol], "aware_q": w["q"], "aware_fleet": w["fleet"],
                          "aware_kills": float(Ci.at[(a, w["candidate_key"], w["load"]), "kills"])
                          if "kills" in Ci else np.nan})
            else:
                r.update({"aware_candidate_key": None, "aware_load": np.nan, "aware_shape": None,
                          f"aware_{ycol}": np.nan, "aware_q": np.nan, "aware_fleet": None, "aware_kills": np.nan})
            r[f"od_{ycol}"] = od.at[s, ycol] if s in od.index else np.nan
            rows.append(r)
    T = pd.DataFrame(rows)
    T["d_q_pts"] = 100 * (T["naive_q_ev"] - T["naive_q_ff"])
    T["aware_vs_naive_predicted_pct"] = 100 * (T[f"aware_{ycol}"] / T[f"naive_{ycol}_ff"] - 1)
    T["naive_ev_vs_aware_pct"] = 100 * (T[f"naive_{ycol}_ev"] / T[f"aware_{ycol}"] - 1)
    T["same_pick"] = (T["aware_candidate_key"] == T["naive_candidate_key"]) & \
        np.isclose(T["aware_load"].astype(float), T["naive_load"].astype(float))
    T["same_shape"] = T["aware_shape"] == T["naive_shape"]
    T["aware_feasible"] = T["aware_candidate_key"].notna()
    return T


def regret_summary(T: pd.DataFrame) -> dict:
    out: dict = {}
    for a, g in T.groupby("arm", sort=False):
        miss = ~g["naive_meets_ev"].astype(bool)
        sh = g[~g["same_shape"].astype(bool) & g["aware_feasible"]]
        out[a] = {"n_budgets": int(len(g)), "naive_misses": int(miss.sum()), "naive_miss_share": float(miss.mean()),
                  "median_d_q_pts": float(g["d_q_pts"].median()),
                  "median_d_q_pts_missed": float(g.loc[miss, "d_q_pts"].median()) if miss.any() else None,
                  "aware_infeasible": int((~g["aware_feasible"]).sum()),
                  "aware_different_shape": int(len(sh)),
                  "median_aware_vs_naive_predicted_pct": float(g["aware_vs_naive_predicted_pct"].median()),
                  "median_aware_vs_naive_predicted_pct_missed":
                      float(g.loc[miss, "aware_vs_naive_predicted_pct"].median()) if miss.any() else None,
                  "speed_range": [float(g["speed"].min()), float(g["speed"].max())]}
    return out


def _bar_label(ax, x, y, text):
    ax.text(x, y, text, ha="left", va="center", fontsize=7, color=INK)


def chart_naive_regret(ctx: Ctx, T: pd.DataFrame, ycol: str) -> dict:
    """Chart 15: (a) share of budgets where the failure-free pick misses the SLO under each
    hazard; (b) that pick's attainment with and without evictions; (c) what meeting the SLO
    under evictions costs (eviction-aware pick) relative to the failure-free prediction."""
    fig = plt.figure(figsize=(9.6, 4.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1.25, 1.25], wspace=0.34)
    ax0, ax1, ax2 = (fig.add_subplot(gs[0, i]) for i in range(3))
    S = regret_summary(T) if len(T) else {}
    arms = [a for a in arm_order(S) if a in S]
    if not arms:
        for ax in (ax0, ax1, ax2):
            ST.insufficient(ax, "no failure-free pick or no eviction arm")
    for i, a in enumerate(arms):
        st, s = arm_style(a), S[a]
        y = len(arms) - 1 - i
        ax0.barh(y, 100 * s["naive_miss_share"], height=0.5, color=st["color"], zorder=2)
        _bar_label(ax0, 100 * s["naive_miss_share"] + 2, y, f"{s['naive_misses']}/{s['n_budgets']}")
    if arms:
        ax0.set_yticks(range(len(arms)))
        ax0.set_yticklabels([f"h = {_hfmt(arm_hazard(a))}/day" for a in reversed(arms)])
        ax0.set_xlim(0, 118)
        ax0.set_xticks([0, 25, 50, 75, 100])
        ax0.grid(axis="y", visible=False)
        ax0.tick_params(axis="y", length=0)
    ax0.set_xlabel("Budgets where it misses the SLO (%)")
    ax0.set_title("(a) Failure-free pick misses", loc="left", fontsize=8)
    na = len(arms)
    for i, a in enumerate(arms):
        g = T[T["arm"] == a].set_index("speed").reindex(SPEED_GRID)
        st = arm_style(a)
        lw = 1.4 + 1.0 * (na - 1 - i)  # coinciding steps stay visible: lower hazards drawn wider underneath
        if i == 0:
            ffs = arm_style("spot-ff")
            ax1.plot(_speed_edges()[:-1], 100 * g["naive_q_ff"].to_numpy(float), drawstyle="steps-post",
                     color=ffs["color"], lw=1.4 + 1.0 * na, alpha=0.45, zorder=1)
        ax1.plot(_speed_edges()[:-1], 100 * g["naive_q_ev"].to_numpy(float), drawstyle="steps-post", color=st["color"],
                 lw=lw, zorder=2 + i, solid_capstyle="butt")
        r = g[f"aware_{ycol}"] / g[f"naive_{ycol}_ff"]
        ax2.plot(_speed_edges()[:-1], r.to_numpy(float), drawstyle="steps-post", color=st["color"], lw=lw,
                 zorder=2 + i, solid_capstyle="butt")
        inf = g[g["naive_q_ff"].notna() & ~g["aware_feasible"].fillna(False).astype(bool)]
        if len(inf):  # no spot config meets it at this hazard: a tick along the top
            ax2.scatter(inf.index, np.full(len(inf), 0.97), transform=ax2.get_xaxis_transform(), marker="x", s=14,
                        color=st["color"], lw=1.0, zorder=4, clip_on=False)
    ax1.axhline(100 * ctx.q_min, color=INK2, lw=0.9)
    ax1.set_ylabel("Attainment of the failure-free pick (%)")
    ax1.set_title(f"(b) Its SLO attainment (grey line: {100 * ctx.q_min:g}% target)", loc="left", fontsize=8)
    lo = np.nanmin(100 * T["naive_q_ev"].to_numpy(float)) if len(T) and T["naive_q_ev"].notna().any() else 80
    ax1.set_ylim(max(0, min(lo, 100 * ctx.q_min) - 4), 100.8)
    ax2.axhline(1.0, color=INK2, lw=0.9)
    ax2.set_yscale("log")
    ST.plain_log(ax2, "y")
    ax2.set_ylabel("Cost to meet the SLO ÷ failure-free prediction (×)")
    ax2.set_title("(c) Eviction-aware pick's cost", loc="left", fontsize=8)
    for ax in (ax1, ax2):
        _speed_axis(ax)
        ax.set_xlabel("Required per-user speed (tok/s)")
    extra = [Line2D([], [], color=INK2, marker="x", ls="none", ms=4, label="no spot config meets it (c)")] \
        if len(T) and (~T["aware_feasible"]).any() else []
    top = _arm_legend(fig, ["spot-ff"] + arms if arms else [], extra, solid=True)

    def _pts(v):
        return f"{v:+.0f} pts" if v is not None and np.isfinite(v) else "n/a"

    def _pct(v):
        return f"{v:+.0f}%" if v is not None and np.isfinite(v) else "n/a (no spot config meets it)"
    miss = "; ".join(f"h = {_hfmt(arm_hazard(a))}: {S[a]['naive_misses']}/{S[a]['n_budgets']} budgets "
                     f"(attainment {_pts(S[a]['median_d_q_pts_missed'])} median where it misses)" for a in arms)
    cost = " / ".join(_pct(S[a]["median_aware_vs_naive_predicted_pct_missed"]) for a in arms)
    inf = [S[a]["aware_infeasible"] for a in arms]
    foot = ("Failure-free pick = the cheapest spot config meeting the budget without evictions "
            f"({'$/Mtok, refund off' if ycol.endswith('norefund') else '$/Mtok'}), run unchanged in each eviction arm. "
            f"It misses the SLO at {miss}." + (f" Where it misses, meeting the SLO costs a median {cost} more than "
                                              "it predicted." if arms else "")
            + (f" No spot config meets {'/'.join(str(x) for x in inf)} of those budgets (×)." if any(inf) else ""))
    if CHART_NOTES.get("15"):
        foot += " Note: " + CHART_NOTES["15"]
    fh = _footer(fig, foot, 175)
    ctx.title(fig, "Cost of ignoring evictions: what a failure-free simulator would pick",
              f"{ctx.slo} TTFT + TPOT budget at q ≥ {ctx.q_min:g}; same candidate and load in each eviction arm")
    fig.subplots_adjust(left=0.07, right=0.985, bottom=fh + 0.11, top=top - 0.06)
    ctx.written += ST.save(fig, ctx.out, "15_naive_regret")
    T.to_csv(ctx.out / "15_naive_regret.csv", index=False)
    ctx.written.append("15_naive_regret.csv")
    return S


def _decade_ticks(ax, axis: str = "x") -> None:
    """1-2-5 ticks on a log axis spanning less than a couple of decades."""
    from matplotlib.ticker import FixedLocator, NullLocator
    lo, hi = (ax.get_xlim() if axis == "x" else ax.get_ylim())
    tk = [m * 10 ** e for e in range(-3, 6) for m in (1, 2, 5) if lo <= m * 10 ** e <= hi]
    if len(tk) < 2:
        return
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(tk))
    a.set_minor_locator(NullLocator())
    (ax.set_xticklabels if axis == "x" else ax.set_yticklabels)([f"{t:g}" for t in tk])


def policy_name(p) -> str:
    p = str(p or "")
    return POLICY_LABELS.get(p, p.replace("_", " "))


def policy_table(C: pd.DataFrame, QB: pd.DataFrame, q_min: float, ycol: str, h: float, slo: str
                 ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Chart 16 tables at hazard ``h``: (budget) the cheapest config per (policy, speed) meeting the
    budget; (frontier) each policy's own failure-free cost envelope (spot-ff configs of that
    policy) matched to the same candidate and load at ``h``: $/Mtok, attainment and per-user
    speed with and without evictions."""
    arm = f"spot-h{_hfmt(h)}"
    ev = C[C["arm"] == arm]
    if "policy" not in C or ev["policy"].nunique() < 2:
        return pd.DataFrame(), pd.DataFrame()
    qc = f"q_{slo}"
    B, F = [], []
    for p, g in ev.groupby("policy"):
        b = cheapest_by_budget(g.assign(arm=str(p)), QB.assign(arm=QB["arm"].where(QB["arm"] != arm, str(p))),
                               q_min, ycol)
        B.append(b[b["arm"] == str(p)].assign(policy=p))
        ff = C[(C["arm"] == "spot-ff") & (C["policy"] == p)]
        e = envelope(ff, ycol, "min", min_completion=0.95)
        m = e.merge(g, on=["candidate_key", "load"], suffixes=("_ff", ""))
        for _, r in m.iterrows():
            F.append({"policy": p, "candidate_key": r["candidate_key"], "load": r["load"], "shape": r["shape"],
                      f"ff_{X}": r[f"{X}_ff"], X: r[X], f"ff_{ycol}": r[f"{ycol}_ff"], ycol: r[ycol],
                      "pct_cost": 100 * (r[ycol] / r[f"{ycol}_ff"] - 1), f"ff_{qc}": r.get(f"{qc}_ff"), qc: r.get(qc),
                      "speed_ratio": r[X] / r[f"{X}_ff"], "completion": r["completion"], "kills": r.get("kills")})
    return (pd.concat(B, ignore_index=True) if B else pd.DataFrame()), pd.DataFrame(F)


def chart_policies(ctx: Ctx, C: pd.DataFrame, QB: pd.DataFrame, ycol: str, h: float) -> Optional[dict]:
    """Chart 16 (only with ≥ 2 recovery policies at hazard ``h``): (a) cheapest config per policy
    meeting each speed budget; (b) SLO attainment and (c) per-user speed under evictions of each
    policy's failure-free cost-frontier configs."""
    B, F = policy_table(C, QB, ctx.q_min, ycol, h, ctx.slo)
    if not len(B) and not len(F):
        return None
    pols = sorted(set(B.get("policy", pd.Series(dtype=str))) | set(F.get("policy", pd.Series(dtype=str))), key=str)
    sty = {p: {"color": SLOTS[POLICY_SLOTS[i % len(POLICY_SLOTS)]], "marker": ARM_MARKERS[(i + 1) % 8],
               "ls": ARM_DASH[i % len(ARM_DASH)]} for i, p in enumerate(pols)}
    qc = f"q_{ctx.slo}"
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 4.3))
    ax0, ax1, ax2 = axes
    od = cheapest_by_budget(C[C["arm"] == "on-demand"], QB, ctx.q_min, ycol)
    if len(od):
        ax0.plot(od["speed"], od[ycol], drawstyle="steps-post", color=arm_style("on-demand")["color"], lw=3.0,
                 alpha=0.45, zorder=1)
    if len(F):  # failure-free attainment of the frontier configs (policy-independent without evictions)
        ffq = F.drop_duplicates(["candidate_key", "load"]).sort_values(f"ff_{X}")
        ffq = ffq.groupby(f"ff_{X}")[f"ff_{qc}"].mean()
        ax1.plot(ffq.index, 100 * ffq.to_numpy(float), color=arm_style("spot-ff")["color"], lw=3.0, alpha=0.4,
                 zorder=1)
    n = len(pols)
    for i, p in enumerate(pols):
        s = sty[p]
        lw = 1.4 + 1.1 * (n - 1 - i)  # tied policies coincide: earlier ones drawn wider underneath
        b = B[B["policy"] == p].sort_values("speed")
        ax0.plot(b["speed"], b[ycol], drawstyle="steps-post", color=s["color"], ls="-", lw=lw, zorder=3 + i,
                 solid_capstyle="butt")
        f = F[F["policy"] == p].sort_values(f"ff_{X}")
        for ax, v in ((ax1, 100 * f[qc].astype(float)), (ax2, f["speed_ratio"].astype(float))):
            ax.plot(f[f"ff_{X}"], v, color=s["color"], ls="-", lw=0.7, alpha=0.55, zorder=2)
            ax.plot(f[f"ff_{X}"], v, color=s["color"], ls="none", marker=s["marker"], ms=4.2, zorder=3 + i,
                    markeredgecolor="white", markeredgewidth=0.6)
    ax0.set_title(f"(a) Cheapest config meeting the budget", loc="left", fontsize=8)
    ax0.set_xlabel("Required per-user speed (tok/s)")
    ax0.set_ylabel("$ per million output tokens" + (", refund off" if ycol.endswith("norefund") else ""))
    for ax in (ax0, ax1, ax2):
        _log_axis(ax, "x")
        _decade_ticks(ax)
    _log_axis(ax0, "y")
    ax1.axhline(100 * ctx.q_min, color=INK2, lw=0.9)
    ax1.set_ylabel(f"SLO attainment, {ctx.slo} (%)")
    ax1.set_ylim(-2, 102)
    ax1.set_title("(b) Frontier configs: SLO attainment", loc="left", fontsize=8)
    ax2.axhline(1.0, color=INK2, lw=0.9)
    ax2.set_ylabel("Per-user speed vs no evictions (×)")
    ax2.set_title("(c) Frontier configs: per-user speed", loc="left", fontsize=8)
    for ax in (ax1, ax2):
        ax.set_xlabel("Per-user speed without evictions (tok/s)")
    hs = [Line2D([], [], color=sty[p]["color"], marker=sty[p]["marker"], ms=4, lw=1.5,
                 label=policy_name(p)) for p in pols]
    if len(F):
        hs.append(Line2D([], [], color=arm_style("spot-ff")["color"], lw=3.0, alpha=0.4, label="No evictions (b)"))
    if len(od):
        hs.append(Line2D([], [], color=arm_style("on-demand")["color"], lw=3.0, alpha=0.45, label="On-demand (a)"))
    h_ = fig.get_figheight()
    ctx.title(fig, f"Recovery policies at h = {_hfmt(h)} evictions per instance-day",
              f"frontier configs = each policy's own failure-free cost envelope, rerun at h = {_hfmt(h)}; "
              f"{'refund off' if ycol.endswith('norefund') else 'refund on'}")
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.005, ctx.top(fig) + 0.005), ncol=min(len(hs), 5),
               frameon=False, fontsize=7.5, handlelength=2.6)
    top = ctx.top(fig) - (0.2 * math.ceil(len(hs) / 5) + 0.05) / h_
    S = (F.groupby("policy").agg(n=("pct_cost", "size"), median_pct_cost=("pct_cost", "median"),
                                 median_q=(qc, "median"), min_q=(qc, "min"),
                                 median_speed_ratio=("speed_ratio", "median")).reset_index() if len(F) else pd.DataFrame())
    if len(B):
        S2 = B.groupby("policy").agg(n_budgets_met=("speed", "size"), max_speed_met=("speed", "max"),
                                     median_cost_met=(ycol, "median")).reset_index()
        S = S2.merge(S, on="policy", how="outer") if len(S) else S2
    S["label"] = S["policy"].map(policy_name)
    fig.tight_layout(rect=(0, 0, 1, top))
    ctx.written += ST.save(fig, ctx.out, "16_policies")
    pd.concat([B.assign(table="budget"), F.assign(table="frontier")], ignore_index=True).to_csv(
        ctx.out / "16_policies.csv", index=False)
    S.to_csv(ctx.out / "16_policies_summary.csv", index=False)
    ctx.written += ["16_policies.csv", "16_policies_summary.csv"]
    return {"hazard": h, "summary": S.to_dict("records")}


def shape_charts(ctx: Ctx, C: pd.DataFrame, QB: pd.DataFrame, headline_h: float) -> dict:
    """Charts 13-16; returns their findings."""
    ycol = SHAPE_YCOL[0]
    if ycol not in C:
        ycol = "usd_per_mtok"
    W = winners(C, QB, ctx.q_min, ycol)
    _SPEED_XMAX[0] = _speed_xmax(W["speed"]) if len(W) else math.inf
    out: dict = {"cost_metric": ycol}
    out["shape_strip"] = chart_shape_strip(ctx, W, ycol, list(C["arm"].unique()))
    out["shape_size"] = chart_shape_size(ctx, W)
    T = naive_regret(C, QB, ctx.q_min, ycol)
    out["naive_regret"] = chart_naive_regret(ctx, T, ycol)
    pol = chart_policies(ctx, C, QB, ycol, headline_h)
    if pol:
        out["policies"] = pol
    return out


def run_shape_charts(fig_dir: Path, out: Optional[Path] = None, slo: str = "interactive", q_min: float = 0.95,
                     headline_h: float = 9.8, caveat: str = "") -> dict:
    """Charts 13-16 from a previous render's ``points_pooled.csv`` and ``slo_budget_q.csv`` (no
    run data read); merges their findings into ``findings.json`` under ``shape_charts``."""
    fig_dir = Path(fig_dir)
    out = Path(out or fig_dir)
    out.mkdir(parents=True, exist_ok=True)
    _style()
    C = pd.read_csv(fig_dir / "points_pooled.csv", low_memory=False)
    QB = pd.read_csv(fig_dir / "slo_budget_q.csv")
    QB["speed"] = QB["speed"].astype(float).map(lambda v: SPEED_GRID[np.argmin(np.abs(SPEED_GRID - v))])
    fj = fig_dir / "findings.json"
    F = json.loads(fj.read_text()) if fj.is_file() else {}
    ctx = Ctx(F.get("model", "model"), F.get("precision", "BF16"), out, slo, q_min, F.get("min_completion", 0.95))
    ctx.caveat = caveat or F.get("caveat", "")
    set_hazards(C["hazard"].dropna().unique())
    rl = fig_dir / "12_realised_losses.csv"
    if rl.is_file():
        ctx.loss_note = loss_note(pd.read_csv(rl), headline_h)
    S = shape_charts(ctx, C, QB, headline_h)
    if (out / "findings.json").is_file() or not fj.is_file():
        G = json.loads((out / "findings.json").read_text()) if (out / "findings.json").is_file() else {}
    else:
        G = F
    G["shape_charts"] = S
    (out / "findings.json").write_text(json.dumps(_finite(G), indent=1, sort_keys=True, default=_jsonable,
                                                  allow_nan=False))
    return S


# ------------------------------------------------------------------------------ driver
def run(results_dir: Path, out: Path, slo: str = "interactive", q_min: float = 0.95,
        headline_h: float = 9.8, progress: bool = True, min_completion: float = 0.95,
        compare_fitted: Optional[Path] = None, caveat: str = "") -> dict:
    """Load one model's results, write every chart and CSV into ``out``; returns findings.
    ``compare_fitted``: a fig dir (or its ``points_pooled.csv``) of a fitted-hazard sweep for
    chart 11."""
    with O.cached_catalog():
        return _run(results_dir, out, slo, q_min, headline_h, progress, min_completion, compare_fitted, caveat)


def _run(results_dir: Path, out: Path, slo: str, q_min: float, headline_h: float, progress: bool,
         min_completion: float, compare_fitted: Optional[Path], caveat: str = "") -> dict:
    _style()
    out.mkdir(parents=True, exist_ok=True)
    P, Q = load_points(results_dir, slo, progress)
    if not len(P):
        raise SystemExit(f"{results_dir}: no ok frontier runs")
    plans = discover(results_dir)[1]
    model, prec = _model_of(Path(P["run_dir"].dropna().iloc[0]))
    ctx = Ctx(model, prec, out, slo, q_min, min_completion)
    ctx.caveat = caveat
    set_hazards(P["hazard"].dropna().unique())
    RL = realised_losses(P)
    if len(RL):
        RL.to_csv(out / "12_realised_losses.csv", index=False)
        ctx.written.append("12_realised_losses.csv")
    ctx.loss_note = loss_note(RL, headline_h)
    realised = set_replay_hazards(P)
    rp = P["arm"].str.startswith("replay-")
    if rp.any():
        P.loc[rp, "hazard"] = [arm_hazard(a) for a in P.loc[rp, "arm"]]
    add_refund_off(P)
    C = pool(P, slo)
    C["saturated"] = saturated(C, min_completion)
    P["saturated"] = saturated(P, min_completion)
    QB = pool_budget(Q, P)
    P.to_csv(out / "points_runs.csv", index=False)
    C.to_csv(out / "points_pooled.csv", index=False)
    QB.to_csv(out / "slo_budget_q.csv", index=False)
    envs = {}
    for name in CHARTS:
        envs[name] = chart_frontier(ctx, C, name)
    allenv = pd.concat([e.assign(chart=n) for n, e in envs.items()], ignore_index=True)
    allenv.to_csv(out / "envelopes.csv", index=False)
    BT = cheapest_by_budget(C, QB, q_min, "usd_per_mtok")
    BR = cheapest_by_budget(C, QB, q_min, "usd_per_request")
    arms = [a for a in C["arm"].unique() if a != "on-demand"]
    XT, XR = crossovers(BT, "usd_per_mtok", arms) if len(BT) else pd.DataFrame(), \
        crossovers(BR, "usd_per_request", arms) if len(BR) else pd.DataFrame()
    chart_budget(ctx, BT, XT, "usd_per_mtok", "04a_slo_budget_cost_per_mtok", "$ per million output tokens")
    chart_budget(ctx, BR, XR, "usd_per_request", "04b_slo_budget_cost_per_request", "$ per completed request")
    pd.concat([XT, XR], ignore_index=True).to_csv(out / "crossovers.csv", index=False)
    PH = phase_table(C, QB, q_min)
    chart_phase(ctx, PH)
    env_cost = envs["cost_per_mtok"]
    PEN = penalty_table(C, env_cost[env_cost["arm"] == "spot-ff"])
    chart_penalty(ctx, PEN)
    chart_penalty(ctx, PEN, refund_off=True)
    head = pick_headline(C, slo, q_min, headline_h)
    anat = chart_anatomy(ctx, P, head, plans, headline_h)
    chart_cost_breakdown(ctx, env_cost)
    # chart 9 shows an eviction's latency cost: when the headline config saw no kill at the
    # headline hazard, use the cheapest SLO-meeting config there that did
    head_cdf, why = head, ""
    if head is not None and str(head.get("arm", "")).startswith("spot-h") and not float(head.get("kills") or 0) > 0:
        alt = pick_headline(C, slo, q_min, headline_h, evicted=True)
        if alt is not None:
            head_cdf, why = alt, " (cheapest with a kill)"
    CDF = chart_cdfs(ctx, P, head_cdf, plans, why)
    SH = chart_shapes(ctx, env_cost, headline_h)
    F = findings(C, env_cost, BT, XT, PH, PEN, SH, head, anat, CDF, slo, q_min)
    F["shape_charts"] = shape_charts(ctx, C, QB, headline_h)
    if realised:
        fitted = _read_pooled(compare_fitted) if compare_fitted else None
        F["replay"] = chart_replay(ctx, C, fitted, slo, min_completion)
    F.update(model=model, precision=prec, n_runs=int(len(P)), n_configs=int(len(C)),
             arms={a: int((C["arm"] == a).sum()) for a in arm_order(C["arm"].unique())})
    F["min_completion"] = min_completion
    if len(RL):
        F["realised_losses"] = RL.to_dict("records")
    if caveat:
        F["caveat"] = caveat
    (out / "findings.json").write_text(json.dumps(_finite(F), indent=1, sort_keys=True, default=_jsonable,
                                                  allow_nan=False))
    ctx.written.append("findings.json")
    return F


def _finite(v):
    """Non-finite floats (NaN, ±inf) → None, recursively, so findings.json is valid JSON."""
    if isinstance(v, dict):
        return {str(k): _finite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_finite(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else None
    return v


def _jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return str(v)


def findings(C, env_cost, BT, XT, PH, PEN, SH, head, anat, CDF, slo, q_min) -> dict:
    F: dict = {"slo": slo, "q_min": q_min}
    # best $/Mtok per arm (any speed) and the on-demand / spot ratio at matched cheapest
    best = C[np.isfinite(C["usd_per_mtok"].astype(float))].groupby("arm")["usd_per_mtok"].min()
    F["min_usd_per_mtok"] = best.to_dict()
    if "on-demand" in best:
        F["min_usd_per_mtok_rel_on_demand"] = (best / best["on-demand"]).to_dict()
    if "usd_per_mtok_norefund" in C:
        bn = C[np.isfinite(C["usd_per_mtok_norefund"].astype(float))].groupby("arm")["usd_per_mtok_norefund"].min()
        F["min_usd_per_mtok_norefund"] = bn.to_dict()
        if "on-demand" in bn:
            F["min_usd_per_mtok_norefund_rel_on_demand"] = (bn / bn["on-demand"]).to_dict()
    if "cost_refunded_usd" in C:  # refunded / gross bill per arm, over all its configs (sums)
        g = C.assign(gross=C["cost_usd"].astype(float) + C["cost_refunded_usd"].astype(float).fillna(0))
        sums = g.groupby("arm")[["cost_refunded_usd", "gross"]].sum()
        F["refund_share_of_gross"] = (sums["cost_refunded_usd"] / sums["gross"]).to_dict()
        ok = g[~g["saturated"].astype(bool)] if "saturated" in g else g
        F["refund_share_median_unsaturated"] = ok.groupby("arm")["refund_share"].median().to_dict() \
            if "refund_share" in ok else {}
    tp = C.groupby("arm")["tok_s_per_gpu"].max()
    F["max_tok_s_per_gpu"] = tp.to_dict()
    F["crossovers"] = XT.to_dict("records") if len(XT) else []
    if len(PH):
        F["phase_winner_share"] = {a: g["winner"].value_counts(normalize=True).round(3).to_dict()
                                   for a, g in PH.groupby("row")}
    if len(PEN):
        pc = [c for c in ("pct_usd_per_mtok", "pct_usd_per_mtok_norefund", "pct_tpot_p90", "refund_share") if c in PEN]
        base = PEN[PEN["complete_match"]] if PEN["complete_match"].any() else PEN
        F["penalty_median"] = base.groupby("arm")[pc].median().to_dict("index")
        F["penalty_range"] = PEN.groupby("arm")["pct_usd_per_mtok"].agg(["min", "max"]).to_dict("index")
        F["penalty_completion"] = PEN.groupby("arm")[["ff_completion", "completion"]].mean().to_dict("index")
        F["penalty_kills"] = PEN.groupby("arm")["kills"].mean().to_dict()
    if len(SH):
        F["shapes"] = {a: g[["shape", "load", X, "usd_per_mtok"]].to_dict("records") for a, g in SH.groupby("arm")}
    if head is not None:
        F["headline"] = {"shape": head["shape"], "load": head["load"], "arm": head["arm"],
                         "usd_per_mtok": head["usd_per_mtok"], X: head[X]}
    if anat:
        F["anatomy"] = anat
    if len(CDF):
        F["cdf_quantiles"] = CDF.to_dict("records")
    if len(BT):
        F["budget_speed_range"] = BT.groupby("arm")["speed"].agg(["min", "max"]).to_dict("index")
    return F


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m analysis.frontier_charts", description=__doc__.split("\n")[0])
    ap.add_argument("results_dirs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--slo", default="interactive")
    ap.add_argument("--q-min", type=float, default=0.95)
    ap.add_argument("--headline-hazard", type=float, default=9.8)
    ap.add_argument("--min-completion", type=float, default=0.95,
                    help="envelope configs must complete this share of counted requests (default 0.95)")
    ap.add_argument("--compare-fitted", type=Path, default=None,
                    help="chart 11: fig dir (or points_pooled.csv) of the fitted-hazard sweep to compare replay arms with")
    ap.add_argument("--fitted-h", action="append", default=[], metavar="AZ=H",
                    help="fitted hazard of a replayed trace's AZ (adds to / overrides TRACE_FITTED_H)")
    ap.add_argument("--caveat", default="",
                    help="note stamped on every chart (e.g. 'seed 1 only; seeds 2-3 pending')")
    ap.add_argument("--match", default="",
                    help="only runs/plan dirs whose path under the results dir matches this regex (e.g. '-pd$')")
    ap.add_argument("--include-pilot", action="store_true",
                    help="also read pilot* sub-directories of a results dir (skipped by default)")
    ap.add_argument("--shape-charts-only", action="store_true",
                    help="charts 13-16 only, from each positional FIG_DIR's points_pooled.csv + slo_budget_q.csv "
                         "(a previous render); --out is then optional (default: that dir)")
    ap.add_argument("--refund-on", action="store_true",
                    help="charts 13-16 rank configs by $/Mtok with the first-hour refund (default: refund off)")
    ap.add_argument("--replica-unit", choices=("auto", "gpus", "nodes"), default="auto",
                    help="chart 14 replica size: GPUs (TP × PP) or nodes (PP stages); auto = nodes if most "
                         "winners use PP")
    ap.add_argument("--note", action="append", default=[], metavar="CHART=TEXT",
                    help="extra footnote on chart 13 or 15 (e.g. 15='...')")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    CHART_NOTES.clear()
    for kv in a.note:
        k, _, v = kv.partition("=")
        CHART_NOTES[k.strip()] = v.strip()
    SHAPE_YCOL[0] = "usd_per_mtok" if a.refund_on else "usd_per_mtok_norefund"
    REPLICA_UNIT[0] = a.replica_unit
    if a.shape_charts_only:
        for fd in a.results_dirs:
            out = a.out if a.out and len(a.results_dirs) == 1 else (a.out / fd.name if a.out else fd)
            run_shape_charts(fd, out, a.slo, a.q_min, a.headline_hazard, a.caveat)
            print(f"{fd} -> {out}: charts 13-16", file=sys.stderr)
        return 0
    if a.out is None:
        ap.error("--out is required")
    INCLUDE_PILOT[0] = a.include_pilot
    DIR_MATCH[0] = a.match
    for kv in a.fitted_h:
        az, _, h = kv.partition("=")
        TRACE_FITTED_H[az.removeprefix("skypilot-")] = float(h)
    for rd in a.results_dirs:
        out = a.out
        if len(a.results_dirs) > 1:
            out = a.out / (rd.name[len("frontier-"):] if rd.name.startswith("frontier-") else rd.name)
        print(f"{rd} -> {out}", file=sys.stderr)
        F = run(rd, out, a.slo, a.q_min, a.headline_hazard, progress=not a.quiet, min_completion=a.min_completion,
                compare_fitted=a.compare_fitted, caveat=a.caveat)
        print(json.dumps({k: F[k] for k in ("model", "n_runs", "n_configs", "arms")}, default=_jsonable))
    return 0


if __name__ == "__main__":
    sys.exit(main())
