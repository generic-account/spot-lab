"""What a baseline simulator would miss: paired ablation charts (Llama-3.1-70B BF16 frontier subset).

CLI::

    python -m analysis.ablations --instant data/runs/ablation-instant \
        --netcont data/runs/ablation-netcontention --out data/runs/frontier-figs/ablations

Inputs
------
Each results root holds one sub-directory per *arm*, named ``<form>-<variant>`` with ``form`` in
{``agg``, ``pd``} and ``variant`` in {``full``, ``instant``, ``nocont``}; each arm directory holds
its plan dir(s) and runs dir(s) (``frontier_charts.discover``). The experiments
(``experiments/ablation_llama70b_*_bf16.toml``) are:

* ``full``: the full model (default lifecycle; max-min NIC sharing of hand-off, recovery and
  weight-load flows).
* ``instant`` (Ablation A): replacement startup costs nothing: pending, boot, init and promotion
  0 s, weight-load caps lifted so a load is bounded only by the instance NIC (about 0.4-3 s).
* ``nocont`` (Ablation B, P/D only): serving hand-offs at strict priority over recovery and
  weight-load flows, so recovery traffic never takes NIC capacity from serving.

An *effect* is the switch from an ablated arm to the full model: ``lifecycle`` (instant -> full,
both forms) and ``contention`` (nocont -> full, P/D). Runs pair on (form, candidate_key, load,
rep): the arms share candidates, loads, the hazard (9.8 per instance-day) and the replicate
seeds, so a pair sees the same eviction draws. Only eviction (``long_horizon``) runs pair.

Per-run metrics
---------------
From ``frontier_charts.load_points`` (window [t_warm, t_end)): ``ttft_p50_s``, ``ttft_p90_s``,
``tpot_p90_s``, ``usd_per_mtok``, ``q_<slo>`` (SLO attainment), ``completion``, ``kills``, and the
per-run SLO-budget attainment curve. Added here (`run_extras`):

* ``ttft_p99_s``: p99 TTFT over counted completed requests.
* ``recovery_s``: mean replacement startup, launch to ready, over replacement instances launched
  in the run (``instances.jsonl``; warm-start instances excluded). Replacements never ready
  (noticed before joining) are excluded.
* ``outage_replica_s_per_kill``: replica-seconds below the warm-start fleet in the window,
  Σ max(0, R0 - Σ_roles ``ts_role.replicas_serving``) × dt (R0 = the run's first interval;
  noticed and draining replicas still count as serving), divided by the window's kills.
* ``rec_slowdown``, ``rec_starved_s``: ``summary.flows_by_class.rec`` mean slowdown (actual ÷
  alone-on-path) and starved seconds of recovery (decode-migration) flows; NaN without any.
* ``nic_<class>_per_kill``: NIC-seconds of class ``handoff`` / ``rec`` / ``wl`` in
  ``ts_fleet`` intervals starting within ``NIC_WINDOW`` of a kill (overlapping windows counted
  once), divided by the number of kills.

Charts (PNG + PDF, data as CSV beside each)
-------------------------------------------
1. ``01_paired_deltas_<effect>``: per config (candidate x load, replicate mean of paired deltas)
   the change from switching the effect on: TTFT p90 and TPOT p90 (relative, %), SLO attainment
   (percentage points), $/Mtok (relative, %); one panel per metric, configs as dots by load,
   coloured by form, with the median per load.
2. ``02_eviction_nic``: one eviction in a matched P/D pair at ``full`` outputs (1 s series):
   NIC-busy seconds per second by class, with and without contention, and TTFT p90 by release.
3. ``03_decision_changes_<form>_<effect>``: per load and required per-user speed (TPOT budget),
   the cheapest config whose replicate-mean attainment q >= q_min. "Full-model pick" vs the
   "baseline pick" (cheapest under the ablated model), the latter shown at the cost the baseline
   predicts and at its actual cost under the full model; hollow where the baseline pick misses
   the SLO under the full model.

``SUMMARY.md`` and ``summary.json`` hold the headline numbers.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import frontier_charts as FC
from . import outputs as O

import matplotlib.pyplot as plt  # noqa: E402  (style selects Agg)
from matplotlib.lines import Line2D  # noqa: E402

FORMS = {"agg": "Aggregated", "pd": "Prefill/decode"}
VARIANTS = ("full", "instant", "nocont")
EFFECTS = {  # effect: (ablated variant, label, forms)
    "lifecycle": ("instant", "Replacement startup (vs instant replacement)", ("agg", "pd")),
    "contention": ("nocont", "NIC contention (vs none)", ("pd",)),
}
PAIR = ["form", "candidate_key", "load", "hazard", "rep"]
NIC = ("handoff", "rec", "wl")
NIC_WINDOW = (-120.0, 600.0)  # s around each kill: the notice lead, then recovery
FORM_COLORS = {"agg": FC.SLOTS[0], "pd": FC.SLOTS[1]}
FORM_MARKERS = {"agg": "o", "pd": "s"}
# (column, label, kind): kind "rel" = relative change in %, "pts" = percentage points
DELTA_METRICS = [("ttft_p90_s", "TTFT p90", "rel"), ("tpot_p90_s", "TPOT p90", "rel"),
                 ("q", "SLO attainment", "pts"), ("usd_per_mtok", "$ per Mtok", "rel")]
TABLE_METRICS = ["ttft_p50_s", "ttft_p90_s", "ttft_p99_s", "tpot_p90_s", "q", "usd_per_mtok", "completion",
                 "recovery_s", "outage_replica_s_per_kill", "rec_slowdown", "rec_starved_s", "kills"] + \
    [f"nic_{c}_per_kill" for c in NIC]


# ------------------------------------------------------------------------------ discovery
def find_arms(roots: Sequence[Path]) -> Dict[Tuple[str, str], Path]:
    """``(form, variant) -> dir`` for every ``<form>-<variant>`` sub-directory of the roots (the
    first root wins on a duplicate)."""
    arms: Dict[Tuple[str, str], Path] = {}
    for root in roots:
        if root is None or not Path(root).is_dir():
            continue
        for d in sorted(Path(root).iterdir()):
            form, _, variant = d.name.partition("-")
            if d.is_dir() and form in FORMS and variant in VARIANTS:
                arms.setdefault((form, variant), d)
    return arms


# ------------------------------------------------------------------------------ per-run extras
def nic_per_kill(fl: pd.DataFrame, kills_t: Sequence[float], window=NIC_WINDOW) -> Dict[str, float]:
    """NIC-seconds per class in intervals starting within ``window`` of any kill (each interval
    counted once), divided by the number of kills; NaN with no kill."""
    kt = np.asarray(sorted(set(float(t) for t in kills_t)), float)
    if not len(kt):
        return {f"nic_{c}_per_kill": np.nan for c in NIC}
    t = fl["t_lo"].astype(float).to_numpy()
    near = np.zeros(len(t), bool)
    for x in kt:
        near |= (t >= x + window[0]) & (t < x + window[1])
    return {f"nic_{c}_per_kill": float(fl.loc[near, f"nic_s_{c}"].astype(float).sum()) / len(kt)
            if f"nic_s_{c}" in fl else np.nan for c in NIC}


def outage_replica_s(ro: pd.DataFrame) -> float:
    """Replica-seconds below the run's first-interval serving count, over in-window intervals
    (``ro``: one run's ``ts_role`` rows with ``in_window``)."""
    if not len(ro) or "replicas_serving" not in ro:
        return np.nan
    g = ro.groupby(["t_lo", "t_hi"], sort=True).agg(rs=("replicas_serving", "sum"), w=("in_window", "max")).reset_index()
    r0 = float(g["rs"].iloc[0])
    w = g[g["w"].astype(bool)]
    return float((np.maximum(0.0, r0 - w["rs"].astype(float)) * (w["t_hi"] - w["t_lo"])).sum())


def recovery_stats(inst: pd.DataFrame) -> float:
    """Mean launch-to-ready seconds of replacement instances (launched after t=0, ready)."""
    if not len(inst) or "launched_s" not in inst:
        return np.nan
    r = inst[(inst["launched_s"].astype(float) > 0) & inst["ready_s"].notna()]
    return float((r["ready_s"].astype(float) - r["launched_s"].astype(float)).mean()) if len(r) else np.nan


def run_extras(runs_dir: Path, keys: Sequence[str], run_dirs: Dict[str, str], plan=None) -> pd.DataFrame:
    rows = []
    for i in range(0, len(keys), FC.REQ_BATCH):
        ks = list(keys[i:i + FC.REQ_BATCH])
        req = O.load_requests(runs_dir, ks, columns=["counted", "status", "ttft_s"], plan_dir=plan)
        fl = O.load_timeseries(runs_dir, "fleet", ks, plan_dir=plan)
        ev = O.load_events(runs_dir, ks, kinds=["kill"], plan_dir=plan)
        ro = O.load_timeseries(runs_dir, "role", ks, plan_dir=plan)
        if "in_window" not in ro:  # role series share the fleet's interval grid
            ro = ro.merge(fl[["planner_key", "t_lo", "in_window"]], on=["planner_key", "t_lo"], how="left")
        for k in ks:
            r = req[(req["planner_key"] == k) & req["counted"].astype(bool) & (req["status"] == "completed")]
            f = fl[fl["planner_key"] == k]
            w = f[f["in_window"].astype(bool)]
            w0, w1 = (float(w["t_lo"].min()), float(w["t_hi"].max())) if len(w) else (np.inf, -np.inf)
            e = ev[(ev["planner_key"] == k)] if len(ev) else ev
            kt = [t for t in (e["t_s"].astype(float) if len(e) else []) if w0 <= t < w1]
            row = {"planner_key": k, "ttft_p99_s": float(r["ttft_s"].quantile(0.99)) if len(r) else np.nan,
                   **nic_per_kill(f, kt)}
            n = len(set(kt))
            row["outage_replica_s_per_kill"] = outage_replica_s(ro[ro["planner_key"] == k]) / n if n else np.nan
            d = Path(run_dirs.get(k) or "")
            try:
                rec = json.loads((d / "summary.json").read_text())["flows_by_class"]["rec"]
                has = (rec.get("completed") or 0) > 0 or (rec.get("nic_seconds") or 0) > 0
                row["rec_slowdown"] = float(rec["mean_slowdown"]) if has and rec.get("mean_slowdown") is not None else np.nan
                row["rec_starved_s"] = float(rec.get("starved_s") or 0.0) if has else np.nan
            except (OSError, ValueError, KeyError, TypeError):
                row["rec_slowdown"] = row["rec_starved_s"] = np.nan
            try:
                row["recovery_s"] = recovery_stats(O.load_instances(runs_dir, [k], plan_dir=plan))
            except Exception as exc:  # noqa: BLE001  (a run without instances.jsonl)
                print(f"ablations: warning: {k}: no instances ({exc})", file=sys.stderr)
                row["recovery_s"] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def load_arm(form: str, variant: str, d: Path, slo: str, progress: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Per-run rows (``load_points`` + extras) and budget curves of one arm; ``arm`` =
    ``<form>:<variant>`` (so `frontier_charts.pool` keeps arms apart)."""
    with O.cached_catalog():
        P, Q = FC.load_points(d, slo, progress)
        if not len(P):
            return P, Q
        plans = FC.discover(d)[1] or None
        ex = []
        for rd, sub in P.groupby("runs_dir"):
            keys = list(sub["planner_key"])
            ex.append(run_extras(Path(rd), keys, dict(zip(sub["planner_key"], sub["run_dir"].fillna(""))), plans))
    P = P.merge(pd.concat(ex, ignore_index=True), on="planner_key", how="left")
    P["q"] = P[f"q_{slo}"]
    P["form"], P["variant"], P["fr_arm"] = form, variant, P["arm"]
    P["arm"] = f"{form}:{variant}"
    return P, Q


# ------------------------------------------------------------------------------ pairing
def paired(P: pd.DataFrame, effect: str) -> pd.DataFrame:
    """One row per matched eviction-run pair: ``<m>_full``, ``<m>_abl`` and the delta columns
    ``d_<m>`` (full - ablated; relative metrics in %, attainment in points)."""
    abl = EFFECTS[effect][0]
    lh = P[P["mode"] == "long_horizon"]
    cols = PAIR + ["shape", "policy_label", "planner_key", "level", "runs_dir"] + \
        [m for m in TABLE_METRICS if m in P and m not in PAIR]
    a = lh[lh["variant"] == "full"][cols]
    b = lh[lh["variant"] == abl][cols]
    m = a.merge(b, on=PAIR, suffixes=("_full", "_abl"))
    for col, _, kind in DELTA_METRICS:
        x, y = m[f"{col}_full"].astype(float), m[f"{col}_abl"].astype(float)
        if kind == "pts":
            m[f"d_{col}"] = 100 * (x - y)
        else:
            m[f"d_{col}"] = np.where((y > 0) & np.isfinite(y), 100 * (x - y) / y.where(y > 0), np.nan)
    m["effect"] = effect
    m["killed"] = (m["kills_full"].fillna(0) > 0) | (m["kills_abl"].fillna(0) > 0)
    return m


def per_config(D: pd.DataFrame) -> pd.DataFrame:
    """Replicate means of the paired deltas per (form, candidate, load)."""
    if not len(D):
        return D
    ds = [f"d_{c}" for c, _, _ in DELTA_METRICS]
    g = D.groupby(["effect", "form", "candidate_key", "load", "hazard"], sort=True)
    out = g[ds].mean().join(g["shape_full"].first().rename("shape")).join(g["policy_label_full"].first().rename("policy"))
    out["n_pairs"] = g.size()
    out["killed_share"] = g["killed"].mean()
    return out.reset_index()


# ------------------------------------------------------------------------------ decisions
def decisions(P: pd.DataFrame, QB: pd.DataFrame, C: pd.DataFrame, effect: str, form: str, q_min: float,
              ycol: str = "usd_per_mtok") -> pd.DataFrame:
    """Per (load, speed): the cheapest SLO-meeting config under the full model and under the
    ablated one (configs restricted to candidates both arms ran), and how the baseline pick fares
    under the full model."""
    abl = EFFECTS[effect][0]
    af, ab = f"{form}:full", f"{form}:{abl}"
    od = f"{form}:on-demand"  # failure-free all-on-demand options: no eviction, nothing to ablate
    if (C["arm"] == od).any():
        C = pd.concat([C[C["arm"] != od]] + [C[C["arm"] == od].assign(arm=a) for a in (af, ab)], ignore_index=True)
        QB = pd.concat([QB[QB["arm"] != od]] + [QB[QB["arm"] == od].assign(arm=a) for a in (af, ab)],
                       ignore_index=True)
    common = set(C.loc[C["arm"] == af, "candidate_key"]) & set(C.loc[C["arm"] == ab, "candidate_key"])
    C2 = C[C["arm"].isin([af, ab]) & C["candidate_key"].isin(common)]
    QB2 = QB[QB["arm"].isin([af, ab]) & QB["candidate_key"].isin(common)]
    rows = []
    for load, cl in C2.groupby("load"):
        B = FC.cheapest_by_budget(cl, QB2[QB2["load"] == load], q_min, ycol)
        if "policy_label" in cl and len(B):  # same shape under another policy or fleet is a different decision
            pl = cl.drop_duplicates("candidate_key").set_index("candidate_key")["policy_label"]
            B = B.assign(shape=[f"{s}, {pl.get(k, '')}" for s, k in zip(B["shape"], B["candidate_key"])])
        full = B[B["arm"] == af].set_index("speed")
        base = B[B["arm"] == ab].set_index("speed")
        qf = QB2[(QB2["arm"] == af) & (QB2["load"] == load)].set_index(["candidate_key", "speed"])["q"]
        cf = cl[cl["arm"] == af].set_index("candidate_key")
        for s in sorted(set(QB2["speed"])):
            r = {"effect": effect, "form": form, "load": float(load), "speed": float(s)}
            if s in full.index:
                r.update(full_pick=full.at[s, "candidate_key"], full_shape=full.at[s, "shape"],
                         full_cost=float(full.at[s, ycol]))
            if s in base.index:
                k = base.at[s, "candidate_key"]
                r.update(base_pick=k, base_shape=base.at[s, "shape"], base_cost_predicted=float(base.at[s, ycol]),
                         base_cost_actual=float(cf.at[k, ycol]) if k in cf.index else np.nan,
                         base_q_actual=float(qf.get((k, s), np.nan)))
            rows.append(r)
    D = pd.DataFrame(rows)
    if not len(D):
        return D
    for c in ("full_pick", "base_pick", "full_cost", "base_cost_actual", "base_q_actual", "base_cost_predicted"):
        if c not in D:
            D[c] = np.nan
    D["changed"] = D["full_pick"].notna() & D["base_pick"].notna() & (D["full_pick"] != D["base_pick"])
    D["base_misses_slo"] = D["base_pick"].notna() & ~(D["base_q_actual"] >= q_min)
    D["base_only"] = D["base_pick"].notna() & D["full_pick"].isna()  # baseline thinks feasible, full model: nothing meets it
    D["regret_pct"] = 100 * (D["base_cost_actual"] - D["full_cost"]) / D["full_cost"]
    return D


# ------------------------------------------------------------------------------ charts
def _ctx(out: Path, slo: str, q_min: float) -> FC.Ctx:
    return FC.Ctx("llama-3.1-70b", "BF16", out, slo, q_min)


def chart_deltas(ctx: FC.Ctx, PC: pd.DataFrame, effect: str) -> None:
    sub = PC[PC["effect"] == effect]
    fig, axes = plt.subplots(1, len(DELTA_METRICS), figsize=(9.6, 3.6))
    loads = sorted(sub["load"].unique()) if len(sub) else []
    forms = [f for f in FORMS if f in set(sub.get("form", []))]
    for ax, (col, lab, kind) in zip(axes, DELTA_METRICS):
        ax.axhline(0, color=FC.INK2, lw=0.8)
        if not len(sub):
            FC.ST.insufficient(ax, "no matched pairs")
            continue
        for j, f in enumerate(forms):
            s = sub[sub["form"] == f]
            off = (j - (len(forms) - 1) / 2) * 0.22
            for i, ld in enumerate(loads):
                v = s.loc[s["load"] == ld, f"d_{col}"].dropna().to_numpy()
                if not len(v):
                    continue
                jit = np.linspace(-0.07, 0.07, len(v)) if len(v) > 1 else np.zeros(1)
                ax.scatter(i + off + jit, v, s=14, color=FORM_COLORS[f], marker=FORM_MARKERS[f], alpha=0.75,
                           edgecolors="white", linewidths=0.4, zorder=3)
                ax.hlines(np.median(v), i + off - 0.1, i + off + 0.1, color=FC.INK, lw=1.6, zorder=4)
        ax.set_xticks(range(len(loads)), [f"{x:g}×" for x in loads])
        ax.set_xlabel("Offered load")
        ax.set_title(lab, loc="left")
        ax.set_ylabel("Change, % points" if kind == "pts" else "Change, %")
        if kind == "rel":
            v = sub[f"d_{col}"].abs().dropna()
            if len(v) and v.max() > 200:
                ax.set_yscale("symlog", linthresh=10)
    ctx.title(fig, f"What switching on {EFFECTS[effect][1].split(' (')[0].lower()} changes",
              f"paired eviction runs (hazard 9.8/instance-day), replicate mean per config; bar = median; "
              f"full model minus {'instant replacement' if effect == 'lifecycle' else 'no contention'}")
    hs = [Line2D([], [], color=FORM_COLORS[f], marker=FORM_MARKERS[f], ls="", ms=5, label=FORMS[f]) for f in forms]
    hs.append(Line2D([], [], color=FC.INK, lw=1.6, label="median"))
    top = FC.Ctx.top(fig)
    fig.legend(handles=hs, loc="upper right", bbox_to_anchor=(0.995, 1 - 0.06 / fig.get_figheight()), ncol=len(hs),
               frameon=False)
    ctx.save(fig, f"01_paired_deltas_{effect}", sub, rect=(0, 0, 1, top))


def pick_eviction_pair(P: pd.DataFrame) -> Optional[Tuple[pd.Series, pd.Series]]:
    """A matched P/D (full, nocont) pair to dissect: both at ``full`` outputs when available,
    an isolated kill, most NIC recovery traffic near kills."""
    a = P[(P["form"] == "pd") & (P["variant"] == "full") & (P["mode"] == "long_horizon") & (P["kills"].fillna(0) > 0)]
    b = P[(P["form"] == "pd") & (P["variant"] == "nocont") & (P["mode"] == "long_horizon")]
    m = a.merge(b[PAIR + ["planner_key", "level", "runs_dir"]], on=PAIR, suffixes=("", "_nc"))
    if not len(m):
        return None
    m = m.assign(_full=((m["level"] == "full") & (m["level_nc"] == "full")).astype(int),
                 _iso=m["iso_kill_t"].notna().astype(int), _rec=m["nic_rec_per_kill"].fillna(0))
    r = m.sort_values(["_full", "_iso", "_rec"], ascending=False).iloc[0]
    nc = P[(P["planner_key"] == r["planner_key_nc"]) & (P["form"] == "pd") & (P["variant"] == "nocont")].iloc[0]
    return r, nc


def chart_eviction(ctx: FC.Ctx, P: pd.DataFrame) -> Optional[dict]:
    pair = pick_eviction_pair(P)
    fig, axes = plt.subplots(3, 1, figsize=(6.6, 6.6), sharex=True)
    if pair is None:
        for ax in axes:
            FC.ST.insufficient(ax, "no matched P/D eviction pair")
        ctx.title(fig, "One eviction with and without NIC contention")
        ctx.save(fig, "02_eviction_nic")
        return None
    rows, frames, t0 = [], [], None
    for lab, row in (("contention (full model)", pair[0]), ("no contention", pair[1])):
        rd, pk = row["runs_dir"], row["planner_key"]
        plans = FC.discover(Path(rd).parent)[1] or None
        fl = O.load_timeseries(rd, "fleet", [pk], plan_dir=plans)
        if t0 is None:
            iso = pair[0].get("iso_kill_t")
            ev = O.load_events(rd, [pk], kinds=["kill"], plan_dir=plans)
            w = fl[fl["in_window"].astype(bool)]
            kt = ev["t_s"].astype(float)
            kt = kt[(kt >= w["t_lo"].min()) & (kt < w["t_hi"].max())]
            t0 = float(kt[kt >= iso].min()) if iso is not None and np.isfinite(iso) and (kt >= iso).any() else float(kt.min())
        lo, hi = t0 + FC.ANATOMY_WINDOW[0], t0 + FC.ANATOMY_WINDOW[1]
        f = fl[(fl["t_lo"] >= lo) & (fl["t_hi"] <= hi)].copy()
        f["m"], f["arm"], f["runs_dir"] = (f["t_lo"] - t0) / 60, lab, str(rd)
        frames.append(f)
        req = O.load_requests(rd, [pk], columns=["release_s", "status", "ttft_s"], plan_dir=plans)
        r = req[(req["release_s"] >= lo) & (req["release_s"] < hi) & (req["status"] == "completed")].copy()
        r["b"] = np.floor((r["release_s"] - t0) / 30) * 30 / 60
        rows.append((lab, r.groupby("b")["ttft_s"].quantile(0.9), row))
    ymax = 0.0
    for ax, f in zip(axes[:2], frames):
        dt = f["dt_s"].astype(float)
        for c, lab, col in FC.NIC_CLASSES:
            if c in f:
                y = f[c].astype(float) / dt
                ymax = max(ymax, float(y.max()) if len(y) else 0)
                ax.plot(f["m"], y, color=col, lw=1.4, drawstyle="steps-post", label=lab)
        ax.set_ylabel("NIC-busy s / s")
        ax.set_title(f["arm"].iloc[0], loc="left")
    for ax in axes[:2]:
        ax.set_ylim(0, max(ymax * 1.1, 1e-3))
    axes[0].legend(loc="upper right", frameon=False, ncol=3)
    for (lab, q, _), col, ls in zip(rows, (FC.SLOTS[1], FC.SLOTS[0]), ("-", "--")):
        axes[2].plot(q.index, q.to_numpy(), color=col, ls=ls, lw=1.4, drawstyle="steps-post", label=lab)
    axes[2].set_ylabel("TTFT p90 (s)\nby release")
    axes[2].set_ylim(bottom=0)
    axes[2].legend(loc="upper right", frameon=False)
    axes[2].set_xlabel("Minutes from the kill")
    for ax in axes:
        ax.axvline(0, color=FC.INK2, lw=0.8)
        ax.axvline(-2, color=FC.INK2, lw=0.8, ls=":")
    r0 = pair[0]
    res = "1 s" if r0.get("level") == "full" else "10 s"
    ctx.title(fig, "One eviction with and without NIC contention",
              f"{r0['shape']}, {r0['policy_label']}, {r0['load']:g}× load, same seed; {res} series; "
              f"solid = kill, dotted = notice")
    ctx.save(fig, "02_eviction_nic", pd.concat(frames, ignore_index=True).drop(columns=["m"]))
    return {"planner_key_full": r0["planner_key"], "planner_key_nocont": pair[1]["planner_key"],
            "shape": r0["shape"], "policy": r0["policy_label"], "load": float(r0["load"]), "kill_t_s": t0,
            "level": r0.get("level")}


def chart_decisions(ctx: FC.Ctx, D: pd.DataFrame, effect: str, form: str, q_min: float) -> None:
    sub = D[(D["effect"] == effect) & (D["form"] == form)] if len(D) else D
    loads = sorted(sub["load"].unique()) if len(sub) else [None]
    fig, axes = plt.subplots(1, len(loads), figsize=(3.3 * len(loads), 3.6), sharey=True, squeeze=False)
    full_c, base_c = FC.SLOTS[0], FC.SLOTS[1]
    for ax, ld in zip(axes[0], loads):
        if ld is None:
            FC.ST.insufficient(ax, "no SLO-meeting configs")
            continue
        s = sub[sub["load"] == ld].sort_values("speed")
        ax.plot(s["speed"], s["full_cost"], color=full_c, lw=1.6, drawstyle="steps-mid")
        ax.plot(s["speed"], s["base_cost_predicted"], color=base_c, lw=1.2, ls="--", drawstyle="steps-mid")
        ch = s[s["changed"] | s["base_only"]]
        ok = ch[~ch["base_misses_slo"]]
        bad = ch[ch["base_misses_slo"]]
        ax.scatter(ok["speed"], ok["base_cost_actual"], s=22, color=base_c, edgecolors="white", linewidths=0.6, zorder=4)
        ax.scatter(bad["speed"], bad["base_cost_actual"], s=22, facecolors="white", edgecolors=base_c, linewidths=1.2,
                   zorder=4)
        n = int(s["changed"].sum() + s["base_only"].sum())
        m = int((s["full_pick"].notna() | s["base_pick"].notna()).sum())  # same denominator as SUMMARY.md
        ax.set_title(f"{ld:g}× load: {n} of {m} budgets change", loc="left")
        FC._log_axis(ax, "x")
        ax.set_xlabel("Required per-user speed (tok/s)")
    axes[0][0].set_ylabel("$ per million output tokens")
    for ax in axes[0]:
        if ax.get_yaxis().get_scale() != "log" and len(sub) and sub["full_cost"].notna().any():
            FC._log_axis(ax, "y")
    hs = [Line2D([], [], color=full_c, lw=1.6, label="full-model pick"),
          Line2D([], [], color=base_c, lw=1.2, ls="--", label="baseline pick, predicted cost"),
          Line2D([], [], color=base_c, marker="o", ls="", ms=5, label="baseline pick, actual cost (changed pick)"),
          Line2D([], [], color=base_c, marker="o", mfc="white", ls="", ms=5, label="... misses the SLO in the full model")]
    ab = "instant replacement" if effect == "lifecycle" else "no NIC contention"
    ctx.title(fig, f"Decision changes, {FORMS[form].lower()}: a baseline simulator with {ab}",
              f"cheapest config meeting the {ctx.slo} SLO at q ≥ {q_min:g} per TPOT budget, hazard 9.8")
    top = FC._arm_legend(fig, [], hs) if False else None
    h = fig.get_figheight()
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.005, 1 - 0.46 / h), ncol=4, frameon=False, borderaxespad=0)
    ctx.save(fig, f"03_decision_changes_{form}_{effect}", sub, rect=(0, 0, 1, 1 - 0.75 / h))


# ------------------------------------------------------------------------------ summary
def _q(v: pd.Series) -> str:
    v = v.dropna()
    if not len(v):
        return "n/a"
    return f"{v.median():+.1f} (IQR {v.quantile(0.25):+.1f} to {v.quantile(0.75):+.1f}; max |{v.abs().max():.1f}|)"


def summarize(PC: pd.DataFrame, PR: pd.DataFrame, DC: pd.DataFrame, P: pd.DataFrame, anat: Optional[dict],
              q_min: float, pd_note: str = "") -> Tuple[str, dict]:
    S: dict = {"effects": {}, "arms": {}, "pd_note": pd_note}
    tag = lambda form: f" ({pd_note})" if pd_note and form == "pd" else ""  # noqa: E731
    lines = ["# Ablations: what a baseline simulator would miss (Llama-3.1-70B BF16, vLLM 0.32-class)", "",
             "Generated by `python -m analysis.ablations`. Matched eviction runs (hazard 9.8 per instance-day, "
             "regime_compound_k2, same seeds) of the full model vs an ablated arm; deltas are full minus ablated "
             "(the effect of switching the modelled mechanism on). Relative metrics in %, SLO attainment in "
             "percentage points. Per config = replicate mean.", ""] + ([f"**P/D numbers: {pd_note}.**", ""] if pd_note else [])
    lines += ["## Arms (eviction runs, means over runs)", "",
              "| arm | runs | TTFT p50 s | TTFT p90 s | TTFT p99 s | TPOT p90 ms | SLO att. | $/Mtok | recovery s | "
              "outage replica-s/kill | NIC-s/kill handoff | rec | wl | rec slowdown |", "|" + "---|" * 15]
    lh = P[P["mode"] == "long_horizon"]
    for arm, g in lh.groupby("arm", sort=True):
        m = {c: float(g[c].mean()) for c in TABLE_METRICS if c in g}
        S["arms"][arm] = dict(m, runs=int(len(g)))
        f = lambda c, k=1, s=1.0: "n/a" if not np.isfinite(m.get(c, np.nan)) else f"{m[c] * s:.{k}f}"  # noqa: E731
        lines.append(f"| {arm}{tag(arm.split(':')[0])} | {len(g)} | {f('ttft_p50_s', 2)} | {f('ttft_p90_s', 2)} | {f('ttft_p99_s', 2)} | "
                     f"{f('tpot_p90_s', 1, 1000)} | {f('q', 3)} | {f('usd_per_mtok', 2)} | {f('recovery_s', 0)} | "
                     f"{f('outage_replica_s_per_kill', 0)} | {f('nic_handoff_per_kill', 1)} | "
                     f"{f('nic_rec_per_kill', 1)} | {f('nic_wl_per_kill', 1)} | {f('rec_slowdown', 2)} |")
    lines.append("")
    for effect, (abl, label, forms) in EFFECTS.items():
        e = {}
        lines += [f"## {label}", ""]
        for form in forms:
            c = PC[(PC["effect"] == effect) & (PC["form"] == form)] if len(PC) else PC
            p = PR[(PR["effect"] == effect) & (PR["form"] == form)] if len(PR) else PR
            d = DC[(DC["effect"] == effect) & (DC["form"] == form)] if len(DC) else DC
            if not len(c):
                lines += [f"- {FORMS[form]}: no matched pairs.", ""]
                continue
            fe = {"configs": int(len(c)), "pairs": int(len(p))}
            lines.append(f"**{FORMS[form]}{tag(form)}** ({len(c)} configs, {len(p)} run pairs). Per-config change, median:")
            for col, lab, kind in DELTA_METRICS:
                v = c[f"d_{col}"]
                fe[col] = {"median": float(v.median()) if v.notna().any() else None,
                           "p25": float(v.quantile(0.25)) if v.notna().any() else None,
                           "p75": float(v.quantile(0.75)) if v.notna().any() else None}
                lines.append(f"- {lab} ({'pts' if kind == 'pts' else '%'}): {_q(v)}")
            k = p[p["killed"]] if len(p) else p
            fe["pairs_with_kill"] = int(len(k))
            lines.append(f"- run pairs with ≥ 1 kill in the window: {len(k)} of {len(p)}; over those pairs "
                         "(not config means), median change:")
            for col, lab, kind in DELTA_METRICS:
                v = k[f"d_{col}"] if len(k) else pd.Series(dtype=float)
                fe[f"{col}_killed_median"] = float(v.median()) if v.notna().any() else None
                lines.append(f"  - {lab} ({'pts' if kind == 'pts' else '%'}): {_q(v)}")
            for col, lab in (("recovery_s", "replacement launch-to-ready, s"),
                             ("outage_replica_s_per_kill", "replica-s below the planned fleet per kill"),
                             ("rec_slowdown", "recovery-flow slowdown (x alone)")):
                if len(k) and f"{col}_full" in k and k[f"{col}_full"].notna().any():
                    a_, b_ = k[f"{col}_full"].mean(), k[f"{col}_abl"].mean()
                    fe[col] = {"full": float(a_), "ablated": float(b_) if np.isfinite(b_) else None}
                    lines.append(f"- {lab}: full {a_:.1f} vs ablated {b_:.1f} (mean over pairs with a kill)")
            big = int((c["d_q"].abs() >= 1).sum())
            fe["configs_attainment_moves_1pt"] = big
            lines.append(f"- configs whose SLO attainment moves by ≥ 1 point: {big} of {len(c)}")
            if len(d):
                n = int(len(d.dropna(subset=["full_pick", "base_pick"], how="all")))
                ch = int(d["changed"].sum())
                miss = int((d["base_misses_slo"] & (d["changed"] | d["base_only"])).sum())
                reg = d.loc[d["changed"] & ~d["base_misses_slo"], "regret_pct"]
                fe.update(budgets=n, changed=ch, base_misses_slo=miss,
                          regret_pct_median=float(reg.median()) if len(reg) else None)
                lines.append(f"- decisions: the cheapest SLO-meeting config changes at {ch} of {n} (load, speed "
                             f"budget) cells; at {miss} the baseline's pick misses the SLO under the full model"
                             + (f"; where it still meets it, it costs {reg.median():+.1f}% (median) more than the "
                                f"full-model pick" if len(reg) else ""))
                ex = d[d["changed"]].sort_values("regret_pct", ascending=False).head(1)
                if len(ex):
                    x = ex.iloc[0]
                    lines.append(f"  - example: {x['load']:g}× load, {x['speed']:g} tok/s/user: a baseline simulator "
                                 f"picks {x['base_shape']}; the full model picks {x['full_shape']}.")
            lines.append("")
            e[form] = fe
        S["effects"][effect] = e
    if anat:
        S["eviction_chart"] = anat
        lines += ["## Eviction chart", "", f"`02_eviction_nic`: {anat['shape']}, {anat['policy']}, "
                  f"{anat['load']:g}× load, kill at t = {anat['kill_t_s']:.0f} s ({anat.get('level')} outputs).", ""]
    lines += ["## Caveats", "",
              "- One hazard (9.8/instance-day) and a static subset of shapes (see the spec headers); "
              "absolute costs are vLLM 0.32-class, lead with the relative changes.",
              "- 'Instant' weight loading is bounded by the instance NIC (about 0.4-3 s per copy), not exactly 0.",
              "- 'No contention' is strict priority for hand-offs: recovery flows still use the residual NIC.",
              "- Saturated configs (low completion) carry survivor-biased latency; deltas are paired, so the bias "
              "is shared, but treat large TTFT changes at 2× load with care.", ""]
    return "\n".join(lines), S


# ------------------------------------------------------------------------------ main
def run(roots: Sequence[Path], out: Path, slo: str = "interactive", q_min: float = 0.95, progress: bool = False,
        hazard: float = 9.8, pd_note: str = "") -> dict:
    """Write every chart, CSV and SUMMARY.md into ``out``; eviction runs at ``hazard`` only.
    ``pd_note``: a label stamped on every P/D chart, P/D summary section and P/D arm row (e.g.
    "pre-router-fix, provisional")."""
    FC._style()
    out.mkdir(parents=True, exist_ok=True)
    arms = find_arms(roots)
    if not arms:
        raise SystemExit("no <form>-<variant> arm directories found")
    Ps, Qs = [], []
    for (form, variant), d in sorted(arms.items()):
        P, Q = load_arm(form, variant, d, slo, progress)
        if len(P):
            Ps.append(P)
            Qs.append(Q)
    P = pd.concat(Ps, ignore_index=True)
    Q = pd.concat(Qs, ignore_index=True)
    P = P[(P["mode"] != "long_horizon") | np.isclose(P["hazard"].astype(float), hazard)].reset_index(drop=True)
    ev = P[P["mode"] == "long_horizon"].copy()
    # the decision space adds the default arms' all-on-demand options (failure-free) as <form>:on-demand
    odr = P[(P["variant"] == "full") & (P["fr_arm"] == "on-demand")].copy()
    odr["arm"] = odr["form"] + ":on-demand"
    ev = pd.concat([ev, odr], ignore_index=True)
    C = FC.pool(ev, slo)
    C = C.merge(ev.groupby(FC.CONFIG)["q"].mean().rename("q_mean").reset_index(), on=FC.CONFIG, how="left")
    QB = FC.pool_budget(Q, ev)
    ctx = _ctx(out, slo, q_min)
    PR = pd.concat([paired(P, e) for e in EFFECTS], ignore_index=True)
    if not len(PR):
        raise SystemExit("no matched eviction-run pairs (need <form>-full plus an ablated arm)")
    PC = per_config(PR)
    P.to_csv(out / "runs.csv", index=False)
    PR.to_csv(out / "pairs.csv", index=False)
    for e in EFFECTS:
        ctx.caveat = (pd_note if e == "contention" else f"P/D points: {pd_note}") if pd_note else ""
        chart_deltas(ctx, PC, e)
    ctx.caveat = pd_note
    anat = chart_eviction(ctx, P)
    DC = pd.concat([decisions(P, QB, C, e, f, q_min) for e, (_, _, forms) in EFFECTS.items() for f in forms
                    if (f, "full") in arms and (f, EFFECTS[e][0]) in arms], ignore_index=True)
    for e, (abl, _, forms) in EFFECTS.items():
        for f in forms:
            if (f, "full") in arms and (f, abl) in arms:
                ctx.caveat = pd_note if f == "pd" else ""
                chart_decisions(ctx, DC, e, f, q_min)
    ctx.caveat = ""
    md, S = summarize(PC, PR, DC, P, anat, q_min, pd_note)
    (out / "SUMMARY.md").write_text(md)
    (out / "summary.json").write_text(json.dumps(FC._finite(S), indent=1, sort_keys=True, default=FC._jsonable))
    return S


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m analysis.ablations", description=__doc__.split("\n")[0])
    ap.add_argument("--instant", type=Path, help="results root of Ablation A (instant replacement)")
    ap.add_argument("--netcont", type=Path, help="results root of Ablation B (no NIC contention)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--slo", default="interactive")
    ap.add_argument("--q-min", type=float, default=0.95)
    ap.add_argument("--hazard", type=float, default=9.8, help="eviction runs at this hazard (per instance-day)")
    ap.add_argument("--pd-note", default="", help="label for every P/D chart and summary section")
    ap.add_argument("--progress", action="store_true")
    a = ap.parse_args(argv)
    run([p for p in (a.netcont, a.instant) if p], a.out, a.slo, a.q_min, a.progress, a.hazard, a.pd_note)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
