"""Observed operating points and diagnostics from outputs.v1 data frames."""
from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path
import numpy as np
import pandas as pd

from .. import outputs as O
from . import style as S
from .context import jsonl_plan_dir, resolve_runs_dir, write_sidecar

KEY = "figure_run"
ROLES = ("aggregated", "prefill", "decode")
WINDOW = (-300, 900)
LATENCIES = ("ttft", "tpot")
QUANTILES = (50, 90, 99)
FRAME_LABELS = {"requests": "requests", "fleet": "ts_fleet", "role": "ts_role", "events": "events",
                "sessions": "sessions"}
SESSION_BITS = ((1, "turn failed"), (2, "unreleased turns"), (4, "late finish"))
GROUP_KEYS = ["experiment", "model_id", "variant", "workload_form", "slo_definition"]
plt = S.plt


def _window(frame):
    return frame.loc[frame["in_window"].fillna(False)].assign(
        seconds=lambda f: f["t_hi"] - f["t_lo"]
    )


def _completed(req):
    return req.loc[req["counted"].fillna(False) & req["status"].eq("completed")]


def _col(frame, name, default=np.nan):
    return frame[name] if name in frame else pd.Series(default, index=frame.index, dtype=float)


def pareto(frame, x, y, *, minimize=False):
    """Mark nondominated observations for increasing x and increasing/decreasing y."""
    values = frame[[x, y]].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    score = values[y] * (-1 if minimize else 1)
    best = score.groupby(values[x]).max().sort_index(ascending=False)
    better_x = best.cummax().shift(fill_value=-np.inf)
    return (score.eq(values[x].map(best)) & score.gt(values[x].map(better_x))).reindex(
        frame.index, fill_value=False
    )


def window_input_tokens(req, fleet):
    """Σ input tokens of requests whose first token falls inside the run's measurement window
    ([first, last) in-window ``ts_fleet`` interval), the window of ``ts_fleet.committed_tokens``.
    Counted or not, completed or not; requests without a first token (``ttft_s`` null) add none.

    A TTFT-based estimate: requests.v3 has no exact first-commit time, so the first token is
    ``release_s + ttft_s``, where ``ttft_s`` is f32 and falls back to the engine's first-token
    time when nothing was committed to the client (record.rs ``metrics``)."""
    w = fleet.loc[fleet["in_window"].fillna(False)]
    if w.empty or req.empty:
        return pd.Series(dtype=float)
    bounds = w.groupby(KEY).agg(w_lo=("t_lo", "min"), w_hi=("t_hi", "max"))
    q = req.loc[req["ttft_s"].notna() & req["release_s"].notna(), [KEY, "release_s", "ttft_s", "input_tokens"]]
    q = q.join(bounds, on=KEY, how="inner")
    first = q["release_s"].astype("float64") + q["ttft_s"].astype("float64")
    q = q.loc[first.ge(q["w_lo"]) & first.lt(q["w_hi"])]
    return q.groupby(KEY)["input_tokens"].sum().astype(float).reindex(bounds.index, fill_value=0.0)


def standby_gpu_seconds(role, runs):
    """Σ in-window (standby replicas × seconds × TP × PP of the role) per run: the provisioned
    standby GPUs that the configured-GPU denominator (``runs.gpus``) leaves out."""
    if role.empty or "replicas_standby" not in role:
        return pd.Series(dtype=float)
    r = _window(role)
    rs = (r["replicas_standby"].astype(float) * r["seconds"]).groupby([r[KEY], r["role"]]).sum()
    rs = rs.rename("replica_s").reset_index()
    per_replica = pd.concat([
        pd.DataFrame({KEY: runs[KEY].to_numpy(), "role": name,
                      "gpr": (_col(runs, f"{name}_tp").astype(float)
                              * _col(runs, f"{name}_pp", 1.0).astype(float).fillna(1.0)).to_numpy()})
        for name in ROLES
    ], ignore_index=True)
    rs = rs.merge(per_replica, on=[KEY, "role"], how="left")
    gpu_s = pd.Series(np.where(rs["replica_s"].eq(0), 0.0, rs["replica_s"] * rs["gpr"]), index=rs.index)
    return gpu_s.groupby(rs[KEY]).sum(min_count=1)


def frontier_data(req, fleet, runs, role=None):
    if req.empty or fleet.empty:
        return pd.DataFrame()
    # Use the logical figure key as the loader helper's run identity, including rebill siblings.
    frames = [f.drop(columns=["run_id", "planner_key"], errors="ignore").rename(columns={KEY: "run_id"})
              for f in (req, fleet)]
    points = O.frontier_points(*frames, gpus=runs.set_index(KEY).get("gpus", {})).rename(columns={"run_id": KEY})
    points = points.merge(runs.reindex(columns=[KEY, "shape", "cost", "measured_frac", "gpus"]), on=KEY, validate="one_to_one")
    points["window_input_tokens"] = points[KEY].map(window_input_tokens(req, fleet))
    gpu_s = points["gpu_s"].where(points["gpu_s"] > 0)
    points["input_plus_committed_tok_s_per_gpu"] = (
        points["window_input_tokens"] + points["committed_tokens"]
    ) / gpu_s
    standby = standby_gpu_seconds(role if role is not None else pd.DataFrame(), runs)
    points["standby_gpu_s"] = points[KEY].map(standby)
    total = (points["gpu_s"] + points["standby_gpu_s"]).where(lambda s: s > 0)
    points["gpu_s_incl_standby"] = total
    points["tok_s_per_gpu_incl_standby"] = points["committed_tokens"] / total
    points["usd_per_m_output_tokens"] = (
        1e6 * points["cost"] / points["committed_tokens"].where(points["committed_tokens"] > 0)
    )
    positive = points.loc[points["usd_per_m_output_tokens"].gt(0), "usd_per_m_output_tokens"]
    points["cost_vs_lowest_positive"] = points["usd_per_m_output_tokens"] / positive.min()
    return points


def latency_data(req, fleet, role, runs):
    """Per-run latency quantiles against load and occupancy. Pass representative runs only:
    ff_rebill siblings share the representative's simulation."""
    if req.empty or fleet.empty or role.empty:
        return pd.DataFrame()
    w = _window(fleet)
    # Fleet buffer and role occupancies can use different sampling intervals.
    buffer_mean = (w["buffered"] * w["seconds"]).groupby(w[KEY]).sum() / w.groupby(KEY)["seconds"].sum()
    r = _window(role)
    engine = (r["running"] + r["waiting"]) * r["seconds"]
    role_seconds = r.groupby([KEY, "role"])["seconds"].sum()
    engine_mean = (engine.groupby([r[KEY], r["role"]]).sum() / role_seconds).groupby(level=0).sum()
    points = pd.DataFrame({
        "inflight_requests": engine_mean + buffer_mean,
        "offered_requests_per_s": w.groupby(KEY)["arrivals"].sum() / w.groupby(KEY)["seconds"].sum(),
    })
    done = _completed(req)
    for metric in LATENCIES:
        values = done.groupby(KEY)[f"{metric}_s"]
        for p in QUANTILES:
            points[f"{metric}_p{p}_ms"] = values.quantile(p / 100) * 1000
    points = points.rename_axis(KEY).reset_index()
    return points.merge(runs[[KEY, "shape"]], on=KEY, validate="one_to_one")


def _session_reason(mask):
    if pd.isna(mask):
        return "unknown"
    mask = int(mask)
    if mask == 0:
        return "met"
    return " + ".join(label for bit, label in SESSION_BITS if mask & bit) or f"mask {mask}"


def slo_data(req, slo, sessions=None, *, closed=False):
    """SLO attainment by input length and outcome shares, each over every counted unit, with
    unknown outcomes counted as not met (the ledger's ``n_slo / n_counted``).

    The length panel is per released request (turn). The outcome panel uses the ledger's SLO
    unit, chosen by the workload form: the request in open loop; in closed loop (``closed``) the
    counted session from ``sessions`` alone, including sessions whose turns were never released
    (a failure), so it does not depend on the request table. Closed loop without session data
    gives no outcome frame (never a silent switch to request units)."""
    mask = f"slo_fail_{slo}"
    length = pd.DataFrame()
    counted = req.loc[req["counted"].fillna(False)].copy() if not req.empty and mask in req else pd.DataFrame()
    if not counted.empty:
        counted["input_bucket"] = O.length_bucket(counted)
        length = O.slo_attainment(counted, slo, by=["input_bucket"])
        if "unknown" not in length:
            length["unknown"] = 0
        # q = n_met / n (slo_attainment): unknown outcomes stay in the denominator as not met.
        length["unknown_frac"] = length["unknown"] / length["n"].where(length["n"] > 0)
        length["unit"] = "turn" if closed else "request"
    if closed:
        has = sessions is not None and not sessions.empty and mask in sessions
        units = sessions.loc[sessions["counted"].fillna(False)] if has else pd.DataFrame()
        if units.empty:
            return length, pd.DataFrame()
        reasons = units[mask].map(_session_reason).value_counts()
        n, unit = len(units), "session"
    else:
        if counted.empty:
            return length, pd.DataFrame()
        reasons = O.miss_reason(counted, slo).value_counts()
        n, unit = len(counted), "request"
    reasons = reasons.rename_axis("reason").reset_index(name="n")
    reasons["fraction_of_counted"] = reasons["n"] / n
    reasons["unit"] = unit
    return length, reasons


def cost_data(role, fleet):
    if role.empty:
        return pd.DataFrame()
    costs = O.cost_by(role, by=[KEY, "role"])
    if costs.empty:
        return pd.DataFrame()
    out = costs.melt(id_vars=[KEY, "role"], value_vars=list(O.COST_COLS),
                     var_name="category", value_name="usd")
    out["category"] = out["category"].str.removeprefix("cost_").str.removesuffix("_usd")
    out.loc[out["category"].eq("refunded"), "usd"] *= -1
    if not fleet.empty:
        transfer = _window(fleet).groupby(KEY)["transfer_usd"].sum()
        transfer = transfer.loc[transfer.index.isin(costs[KEY])]
        out = pd.concat([out, transfer.rename("usd").reset_index().assign(
            role="fleet", category="transfer"
        )], ignore_index=True)
    return out


def _attach_ttft(fleet, req):
    out = fleet.copy().reset_index(drop=True)
    out["ttft_p50_ms"] = np.nan
    out["ttft_n"] = 0
    if req.empty:
        return out
    served = req.loc[req["ttft_s"].notna() & req["release_s"].notna()]
    samples = out.groupby(KEY)
    for key, q in served.groupby(KEY):
        if key not in samples.indices:
            continue
        group = samples.get_group(key).sort_values("t_lo")
        intervals = np.searchsorted(group["t_hi"], q["release_s"], side="right")
        valid = (intervals < len(group)) & q["release_s"].ge(group["t_lo"].iloc[0]).to_numpy()
        values = q["ttft_s"].iloc[valid].astype(float).groupby(intervals[valid])
        out.loc[group.index[values.size().index], "ttft_n"] = values.size().to_numpy()
        out.loc[group.index[values.size().index], "ttft_p50_ms"] = values.median().to_numpy() * 1000
    return out


def aligned_data(req, fleet, role, events, window=WINDOW):
    """Event-aligned series. Not restricted to the measurement window: warm-up and tail
    intervals around an anchor are kept (the caption says so)."""
    if fleet.empty or events.empty:
        return pd.DataFrame()
    f = _attach_ttft(fleet, req).assign(grid="fleet")
    f["queue_requests"] = f["buffered"]
    f["transfer_usd_per_s"] = f["transfer_usd"] / (f["t_hi"] - f["t_lo"])
    frames = [f[[KEY, "grid", "t_lo", "t_hi", "in_window", "queue_requests", "ttft_p50_ms",
                 "ttft_n", "transfer_usd_per_s"]]]
    if not role.empty:
        r = role.groupby([KEY, "t_lo", "t_hi"], as_index=False).agg(
            replicas_serving=("replicas_serving", "sum"), waiting=("waiting", "sum"),
            cost_total_usd=("cost_total_usd", "sum"), in_window=("in_window", "all"))
        r["instance_usd_per_s"] = r.pop("cost_total_usd") / (r["t_hi"] - r["t_lo"])
        frames.append(r.assign(grid="role"))
    series = pd.concat(frames, ignore_index=True).rename(columns={KEY: "run_id"})
    ev = events.loc[events["kind"].isin(["kill", "notice"])].copy()
    # Simultaneous victims of a single provider event share one alignment anchor.
    known = ev["event_id"].notna()
    ev = pd.concat([ev.loc[known].drop_duplicates([KEY, "kind", "event_id", "t_s"]), ev.loc[~known]])
    ev = ev.drop(columns=["run_id", "planner_key"], errors="ignore").rename(columns={KEY: "run_id"})
    parts = []
    runs = series.groupby("run_id")
    for key, group in ev.groupby("run_id"):
        if key not in runs.indices:
            continue
        samples = runs.get_group(key).sort_values("t_lo")
        starts = samples["t_lo"].to_numpy(dtype=float)
        for kind in ("kill", "notice"):
            anchors = group.loc[group["kind"].eq(kind)].sort_values("t_s", kind="stable")
            for idx, (_, anchor) in enumerate(anchors.iterrows()):
                lo, hi = np.searchsorted(starts, anchor["t_s"] + np.asarray(window))
                aligned = O.event_aligned(samples.iloc[lo:hi], anchor.to_frame().T, kind=kind, window=window)
                if not aligned.empty:
                    aligned = _carry_last_level(aligned, window)
                    parts.append(aligned.assign(event_kind=kind, event_idx=idx, provider_event_id=anchor["event_id"]))
    return pd.concat(parts, ignore_index=True).rename(columns={"run_id": KEY}) if parts else pd.DataFrame()


def _carry_last_level(aligned, window):
    """Per grid, the last interval's level carried to its end (clipped to the window's end):
    a drained run's final row spans its frozen rest (longer than Δ), so a point at its
    ``t_lo`` alone would cut the plotted line short. The carried point is a zero-length row
    at that time (``t_lo == t_hi``, ``carried``)."""
    aligned = aligned.assign(carried=False)
    tails = []
    for _, rows in aligned.groupby("grid", sort=False):
        last = rows.loc[rows["t_lo"].idxmax()]
        end = min(float(last["t_hi"]), float(last["event_t"]) + window[1])
        if end > float(last["t_lo"]):
            tails.append(last.copy())
            tails[-1]["t_lo"] = tails[-1]["t_hi"] = end
            tails[-1]["t_rel"] = end - float(last["event_t"])
            tails[-1]["carried"] = True
    if not tails:
        return aligned
    return pd.concat([aligned, pd.DataFrame(tails)], ignore_index=True)


def recovery_data(events):
    if events.empty:
        return pd.DataFrame()
    stages = ("notice", "kill", "launch", "ready_join", "promote", "mig_begin", "mig_delivered", "mig_aborted")
    out = events.loc[events["kind"].isin(stages), [KEY, "instance", "event_id", "kind", "t_s"]].copy()
    out["instance_lane"] = out[KEY].astype(str) + " / " + out["instance"].astype(str)
    return out


def _int(v):
    return int(v) if pd.notna(v) else None


def _shape(run):
    """Hardware/shape label: per role, replicas × instance with TP/EP/PP, plus the P/D ratio."""
    roles = []
    for role in ROLES:
        instance = run.get(f"{role}_instance_type")
        if pd.notna(instance):
            tp, ep, pp, n = (_int(run.get(f"{role}_{k}")) for k in ("tp", "ep", "pp", "replicas"))
            prefix = "" if role == "aggregated" else f"{role} "
            count = f"{n}× " if n is not None else ""
            label = f"{prefix}{count}{instance}" + (f" TP{tp}" if tp is not None else "")
            label += (f" EP{ep}" if ep and ep > 1 else "") + (f" PP{pp}" if pp and pp > 1 else "")
            roles.append(label)
    if not roles:
        return "Unknown hardware"
    out = " / ".join(roles)
    ratio = run.get("pd_ratio")
    if isinstance(ratio, str) and ratio:
        out += f" (P:D {ratio})"
    return out


UNKNOWN_MODEL = "unknown model"


def model_identity(run_dir):
    """Full model identity from run.toml ``[engine].model`` as written (a catalog path), used for
    grouping; ``model_label`` gives its stem for display only."""
    cfg = O._read_toml(Path(run_dir) / "run.toml") if isinstance(run_dir, str) else None
    model = ((cfg or {}).get("engine") or {}).get("model")
    return str(model) if model else UNKNOWN_MODEL


def model_label(identity):
    return identity if identity == UNKNOWN_MODEL else Path(str(identity)).stem


def _has_slo(names, slo):
    return bool(slo) and isinstance(names, (list, tuple, set, np.ndarray)) and slo in list(names)


def load_frames(ctx):
    parts = {name: [] for name in ("runs", "requests", "fleet", "role", "events", "sessions")}
    for source in ctx.sources:
        if source["kind"] != "runs_dir":
            continue
        root = Path(source["path"]).resolve()
        selected = ctx.ok.loc[ctx.ok["source"].map(lambda p: resolve_runs_dir(Path(p)).resolve()).eq(root)]
        if selected.empty:
            continue
        plan = jsonl_plan_dir(source.get("plan_dir"))  # never a plan.jsonl-less dir
        table = O.runs_table(root, plan)
        if table.empty:
            continue
        planner = set(selected["planner_key"].dropna())
        unindexed = set(selected.loc[selected["planner_key"].isna(), "run_id"].dropna())
        table = table.loc[table["planner_key"].isin(planner) | (table["planner_key"].isna() & table["run_id"].isin(unindexed))].copy()
        if table.empty:
            continue
        table = table.loc[table["source_run_id"].notna()].copy()
        if table.empty:
            continue

        def identify(frame):
            key = frame.get("planner_key", frame["run_id"]).fillna(frame["run_id"])
            return frame.assign(figure_run=str(root) + "/" + key.astype(str))

        ids = table
        kw = {"plan_dir": plan}
        selected_meta = selected.dropna(subset=["planner_key"]).drop_duplicates("planner_key").set_index("planner_key")
        table["measured_frac"] = table["planner_key"].map(selected_meta.get("measured_frac", {}))
        table["shape"] = table.apply(_shape, axis=1)
        models = {d: model_identity(d) for d in table["run_dir"].dropna().unique()}
        table["model_id"] = table["run_dir"].map(models).fillna(UNKNOWN_MODEL)
        table["model"] = table["model_id"].map(model_label)
        table["variant"] = table.get("variant", pd.Series("", index=table.index)).fillna("").replace("", "default")
        table["experiment"] = table["experiment"].fillna(root.name)
        # Legacy request-only files lack a workload-form declaration. Keep those points separate
        # from explicit open- and closed-loop runs.
        table["workload_form"] = table["workload_form"].fillna("legacy workload")
        definitions = {}
        for directory in table["run_dir"].dropna().unique():
            if ctx.slo:
                try:
                    definitions[directory] = O.slo_params(directory, ctx.slo)
                except KeyError:
                    pass
        table["slo_definition"] = table["run_dir"].map(definitions).map(
            lambda v: f"TTFT ≤ {v[0]:g} s + {v[1]:g} s/token × input length · TPOT ≤ {v[2]:g} s · max gap ≤ {v[3]:g} s"
            if isinstance(v, tuple) else "SLO definition unavailable"
        )
        parts["runs"].append(identify(table))
        request_cols = ["counted", "status", "input_tokens", "delivered_tokens", "release_s",
                        "ttft_s", "tpot_s", "attempts", "recovery_path", "buffer_s", "lost_s",
                        "sched_s", "prefill_done_s", "handoff_done_s"]
        has_slo = any(_has_slo(names, ctx.slo) for names in table["slo_names"])
        if has_slo:
            request_cols.append(f"slo_fail_{ctx.slo}")
        parts["requests"].append(identify(O.load_requests(root, ids, columns=request_cols, **kw)))
        fleet_cols = ["t_lo", "t_hi", "in_window", "arrivals", "buffered", "committed_tokens", "transfer_usd"]
        role_cols = ["t_lo", "t_hi", "in_window", "role", "running", "waiting", "replicas_serving",
                     "replicas_standby", "cost_total_usd", *O.COST_COLS]
        parts["fleet"].append(identify(O.load_timeseries(root, "fleet", ids, columns=fleet_cols, **kw)))
        parts["role"].append(identify(O.load_timeseries(root, "role", ids, columns=role_cols, **kw)))
        parts["events"].append(identify(O.load_events(root, ids, **kw)))
        closed = table.loc[table["workload_form"].eq("session")
                           & table["slo_names"].map(lambda names: _has_slo(names, ctx.slo))]
        if not closed.empty:
            session_cols = ["copy", "unit", "counted", "status", f"slo_fail_{ctx.slo}"]
            parts["sessions"].append(identify(O.load_sessions(root, closed, columns=session_cols, **kw)))
    return {name: pd.concat(frames, ignore_index=True).drop_duplicates(KEY) if name == "runs" and frames
            else pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            for name, frames in parts.items()}


def representatives(meta):
    """One figure key per simulation: ff_rebill siblings (``run_id`` null) share their
    representative's requests and series, so distribution plots count them once."""
    first = meta["run_id"].isna() if "run_id" in meta else pd.Series(False, index=meta.index)
    ordered = meta.assign(_sibling=first.to_numpy()).sort_values("_sibling", kind="stable")
    return ordered.drop_duplicates(["run_dir", "source_run_id"])[KEY]


def plotted_keys(data, x, ys):
    """Figure keys with at least one plotted (x, y) observation."""
    if data.empty or KEY not in data or x not in data:
        return set()
    ok = pd.Series(False, index=data.index)
    for y in ys:
        if y in data:
            ok |= data[x].notna() & data[y].notna()
    return set(data.loc[ok, KEY])


def accounting(meta, plotted, frames, needs, deduplicated=()):
    """Runs of a figure group that a panel plots, and why the others are missing.

    ``needs`` names the frames (requests, fleet, role, events, sessions) the panel requires;
    ``deduplicated`` keys (ff_rebill siblings represented by another key) are left out of the
    denominator and counted apart."""
    dedup = set(deduplicated)
    keys = [k for k in meta[KEY] if k not in dedup]
    plotted = set(plotted)
    present = {name: set(frames[name][KEY]) if not frames[name].empty and KEY in frames[name] else set()
               for name in needs}
    level = meta.set_index(KEY)["level"].to_dict() if "level" in meta else {}
    reasons, dropped = {}, {}
    for key in keys:
        if key in plotted:
            continue
        missing = [FRAME_LABELS[name] for name in needs if key not in present[name]]
        if missing:
            kind = "legacy run" if level.get(key) == "legacy" else "run"
            reason = f"{kind} without {', '.join(missing)}"
        else:
            reason = "no plottable observations"
        reasons[reason] = reasons.get(reason, 0) + 1
        dropped[key] = reason
    n_plotted = sum(key in plotted for key in keys)
    return {"n_runs": len(keys), "n_runs_plotted": n_plotted, "n_runs_dropped": len(keys) - n_plotted,
            "drop_reasons": dict(sorted(reasons.items())), "n_runs_deduplicated": len(dedup & set(meta[KEY])),
            "dropped_runs": dropped}


def combine_accounting(subplots):
    """Figure-level accounting from per-subplot accounting ({subplot: accounting(...)}): a run
    counts as plotted only if every subplot plots it. Reasons are prefixed by subplot unless
    all subplots drop the same runs for the same reasons. ``subplots`` keeps the detail."""
    accs = list(subplots.values())
    first = accs[0]
    # Every subplot drops the same runs: one reason per run (the one naming the most missing
    # frames); otherwise each reason is prefixed by its subplot.
    same = all(a["dropped_runs"].keys() == first["dropped_runs"].keys() for a in accs)
    dropped = {}
    for name, a in subplots.items():
        for key, reason in a["dropped_runs"].items():
            dropped.setdefault(key, []).append(reason if same else f"{name}: {reason}")
    reasons = {}
    for key, why in dropped.items():
        for reason in ([max(why, key=len)] if same else dict.fromkeys(why)):
            reasons[reason] = reasons.get(reason, 0) + 1
    out = {"n_runs": first["n_runs"], "n_runs_plotted": first["n_runs"] - len(dropped),
           "n_runs_dropped": len(dropped), "drop_reasons": dict(sorted(reasons.items())),
           "n_runs_deduplicated": first["n_runs_deduplicated"]}
    out["subplots"] = {name: {k: v for k, v in a.items() if k != "dropped_runs"} for name, a in subplots.items()}
    return out


def _drop_note(acc):
    if not acc["n_runs_dropped"]:
        return ""
    why = "; ".join(f"{reason} ({n})" for reason, n in acc["drop_reasons"].items())
    return f" {acc['n_runs_dropped']} of {acc['n_runs']} runs not plotted: {why}."


def _scatter(ax, data, x, y, xlabel, ylabel, *, front=None, overall=None):
    valid = data.dropna(subset=[x, y]) if x in data and y in data else pd.DataFrame()
    if valid.empty:
        S.insufficient(ax, "No observations with both metrics")
        return
    palette = S.Palette(sorted(data["shape"].unique()))
    for shape, group in valid.groupby("shape"):
        style = palette.style(shape)
        ax.scatter(group[x], group[y], color=style["color"], marker=style["marker"], s=20, label=shape)
        if front is not None and front in group and shape != "Unknown hardware":
            line = group.loc[group[front]].sort_values(x)
            ax.plot(line[x], line[y], color=style["color"], lw=1)
    if overall is not None and overall in valid:
        line = valid.loc[valid[overall]].sort_values(x)
        ax.plot(line[x], line[y], color=S.NEUTRAL, lw=1, ls="--", label="Pareto front, all shapes")
    ax.set(xlabel=xlabel, ylabel=ylabel)


def _frontier_flags(data, xs, y, minimize):
    """Per metric x: ``front_<x>`` (nondominated within each shape) and ``front_all_<x>``
    (nondominated across every shape of the figure)."""
    out = data.copy()
    for x in xs:
        out[f"front_{x}"] = False
        out[f"front_all_{x}"] = False
        if x in out and y in out:
            for _, group in out.groupby("shape"):
                out.loc[group.index, f"front_{x}"] = pareto(group, y, x, minimize=minimize)
            out[f"front_all_{x}"] = pareto(out, y, x, minimize=minimize)
    return out


THROUGHPUT_METRICS = {
    "tok_s_per_gpu": "Committed output tok/s/GPU",
    "tok_s_per_gpu_incl_standby": "Committed output tok/s/GPU\n(incl. standby GPUs)",
    "input_plus_committed_tok_s_per_gpu": "In-window input + committed\noutput tok/s/GPU",
}
COST_METRICS = {
    "cost_vs_lowest_positive": "Cost / lowest positive observed cost",
    "usd_per_m_output_tokens": "USD / 1M committed output tokens",
}
SPEED = "user_tok_s_p50"


def plot_frontier(data, *, cost=False):
    metrics = COST_METRICS if cost else THROUGHPUT_METRICS
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.0 * len(metrics), 3.2), squeeze=False)
    # Throughput fronts maximize y at each speed; cost fronts minimize it.
    plotted = _frontier_flags(data, metrics, SPEED, minimize=cost) if not data.empty else data.copy()
    for ax, (metric, label) in zip(axes.flat, metrics.items()):
        _scatter(ax, plotted, SPEED, metric, "Median per-user speed (tok/s)", label,
                 front=f"front_{metric}", overall=f"front_all_{metric}")
    return fig, plotted


def plot_latency(data):
    """Latency quantiles against load (TTFT) and occupancy (TPOT). Observations only: one point
    per run, no front or dominance claim across load levels."""
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.6), squeeze=False)
    for metric, row in zip(LATENCIES, axes):
        for p, ax in zip(QUANTILES, row):
            y = f"{metric}_p{p}_ms"
            x = "inflight_requests" if metric == "tpot" else "offered_requests_per_s"
            _scatter(ax, data, x, y, "Mean occupancy (requests)" if metric == "tpot" else "Arrivals/s",
                     f"{metric.upper()} p{p} (ms)")
    return fig, data


def plot_slo(data, *, reasons=False):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    if data.empty:
        S.insufficient(ax, "No counted requests with SLO output")
    elif reasons:
        ordered = data.sort_values("fraction_of_counted")
        unit = data["unit"].iloc[0] if "unit" in data else "request"
        ax.barh(ordered["reason"], ordered["fraction_of_counted"] * 100, color=S.CATEGORICAL[0])
        ax.set_xlabel(f"Share of counted {unit}s (%)")
    elif data["n"].gt(0).any():
        labels = data["input_bucket"].astype(str)
        met = data["q"].fillna(0) * 100
        unknown = data["unknown_frac"].fillna(0) * 100
        ax.bar(labels, met, color=S.CATEGORICAL[0], label="met")
        if unknown.gt(0).any():
            ax.bar(labels, unknown, bottom=met, color=S.MUTED, hatch="//", label="unknown (not met)")
        ax.tick_params(axis="x", rotation=25)
        ax.set(xlabel="Input length (tokens)", ylabel="Share of counted requests (%)", ylim=(0, 105))
    else:
        S.insufficient(ax, "No counted SLO outcomes")
    return fig, data


ALIGNED_METRICS = {
    "replicas_serving": "Serving replicas",
    "queue_requests": "Driver-buffered requests",
    "waiting": "Engine-waiting requests",
    "ttft_p50_ms": "Release-cohort TTFT p50 (ms)",
    "instance_usd_per_s": "Instance settlement per interval\n(USD/s; refunds/top-ups spike)",
    "transfer_usd_per_s": "Transfer rate (USD/s)",
}
ALIGNED_ROLE = {"replicas_serving", "waiting", "instance_usd_per_s"}  # from ts_role


def plot_aligned(data):
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.5), squeeze=False)
    palette = S.Palette(["kill", "notice"])
    for ax, (metric, label) in zip(axes.flat, ALIGNED_METRICS.items()):
        valid = data.dropna(subset=[metric]) if metric in data else pd.DataFrame()
        if valid.empty:
            S.insufficient(ax, "No interval samples", label)
            continue
        for kind, group in valid.groupby("event_kind"):
            color = palette.style(kind)["color"]
            for j, (_, event) in enumerate(group.groupby([KEY, "event_idx"])):
                ax.plot(event["t_rel"], event[metric], color=color, marker=".", ms=2,
                        alpha=0.4, label=kind if j == 0 else None)
        ax.axvline(0, color=S.NEUTRAL, lw=0.8, ls=":")
        ax.set(xlabel="Seconds from notice or kill", ylabel=label)
    return fig, data


def plot_cost(data):
    fig, ax = plt.subplots(figsize=(8, 4))
    if data.empty:
        S.insufficient(ax, "No in-window final_bill_split.v1 intervals")
        return fig, data
    pivot = data.pivot(index=[KEY, "role"], columns="category", values="usd").fillna(0)
    palette = S.Palette(list(pivot.columns))
    positive = np.zeros(len(pivot))
    negative = positive.copy()
    for category in pivot:
        values = pivot[category].to_numpy(dtype=float)
        bottom = np.where(values >= 0, positive, negative)
        ax.bar(np.arange(len(pivot)), values, bottom=bottom, label=category,
               color=palette.style(category)["color"])
        positive += np.maximum(values, 0)
        negative += np.minimum(values, 0)
    ticks = np.arange(0, len(pivot), max(1, (len(pivot) + 15) // 16))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{Path(key).name} / {role}" for key, role in pivot.index[ticks]], rotation=45, ha="right")
    ax.set_ylabel("Window bill (USD, vLLM 0.32-class)")
    return fig, data


def plot_recovery(data):
    fig, ax = plt.subplots(figsize=(8, 4))
    if data.empty:
        S.insufficient(ax, "No instance or migration lifecycle events")
        return fig, data
    palette = S.Palette(sorted(data["kind"].unique()))
    lanes = {name: i for i, name in enumerate(data["instance_lane"].unique())}
    for stage, group in data.groupby("kind"):
        style = palette.style(stage)
        ax.scatter(group["t_s"], group["instance_lane"].map(lanes), color=style["color"],
                   marker=style["marker"], label=stage, s=22)
    labels = list(lanes)[::max(1, (len(lanes) + 15) // 16)]
    ax.set_yticks([lanes[label] for label in labels])
    ax.set_yticklabels([f"{Path(key).name} / {instance}" for key, instance in (s.rsplit(" / ", 1) for s in labels)])
    ax.set(xlabel="Simulation time (s)", ylabel="Run / instance")
    return fig, data


def _keys_of(frame):
    return set(frame[KEY]) if not frame.empty and KEY in frame else set()


def panels_for(meta, frames, slo):
    """(slug, title, (fig, data), notes, accounting) for one figure group. Accounting is per
    subplot (``subplots``), combined into figure-level counts (`combine_accounting`)."""
    sel = {name: (f.loc[f[KEY].isin(meta[KEY])].copy() if not f.empty else f) for name, f in frames.items()}
    req, fleet, role, events = (sel[n] for n in ("requests", "fleet", "role", "events"))
    reps = set(representatives(meta))
    siblings = set(meta[KEY]) - reps
    one = {name: (f.loc[f[KEY].isin(reps)] if not f.empty else f) for name, f in sel.items()}
    rep_meta = meta.loc[meta[KEY].isin(reps)]
    # The SLO unit follows the workload form, never the data that happens to be present.
    closed = bool(meta.get("workload_form", pd.Series(dtype=object)).eq("session").any())

    frontier = frontier_data(req, fleet, meta, role)
    latency = latency_data(one["requests"], one["fleet"], one["role"], rep_meta)
    length, reasons = slo_data(one["requests"], slo, one["sessions"], closed=closed)
    aligned = aligned_data(req, fleet, role, events)
    costs = cost_data(role, fleet)
    recovery = recovery_data(events)

    mask = f"slo_fail_{slo}"
    turns = one["requests"]
    slo_keys = set()
    if not turns.empty and mask in turns:
        slo_keys = set(turns.loc[turns["counted"].fillna(False), KEY])
    reason_keys, reason_needs = slo_keys, ["requests"]
    if closed:
        s = one["sessions"]
        reason_keys = set(s.loc[s["counted"].fillna(False), KEY]) if not s.empty and mask in s else set()
        reason_needs = ["sessions"]

    def acc(keys, needs, dedup=()):
        return accounting(meta, keys, sel, needs, dedup)

    throughput_needs = {"tok_s_per_gpu": ["requests", "fleet"],
                        "tok_s_per_gpu_incl_standby": ["requests", "fleet", "role"],
                        "input_plus_committed_tok_s_per_gpu": ["requests", "fleet"]}
    subplots = {
        "throughput": {m: acc(plotted_keys(frontier, SPEED, [m]), throughput_needs[m]) for m in THROUGHPUT_METRICS},
        "cost_speed": {m: acc(plotted_keys(frontier, SPEED, [m]), ["requests", "fleet"]) for m in COST_METRICS},
        "latency": {
            f"{metric}_p{p}_ms": acc(plotted_keys(latency, "inflight_requests" if metric == "tpot"
                                                  else "offered_requests_per_s", [f"{metric}_p{p}_ms"]),
                                     ["requests", "fleet", "role"], siblings)
            for metric in LATENCIES for p in QUANTILES},
        "slo_length": {"attainment": acc(slo_keys, ["requests"], siblings)},
        "slo_reason": {"outcomes": acc(reason_keys, reason_needs, siblings)},
        "eviction": {
            m: acc(set(aligned.loc[aligned[m].notna(), KEY]) if m in aligned else set(),
                   ["fleet", "events"] + (["role"] if m in ALIGNED_ROLE else []))
            for m in ALIGNED_METRICS},
        "cost_split": {"bill": acc(_keys_of(costs), ["role"])},
        "recovery": {"timeline": acc(_keys_of(recovery), ["events"])},
    }
    unit = "session" if closed else "request"
    standby = ("GPU-seconds = configured replicas × TP × PP × window seconds and exclude standby GPUs, while cost "
               "includes standby; the middle panel adds standby replicas' GPUs (gauge-sampled in-window "
               "ts_role.replicas_standby, time-weighted) to the denominator.")
    panels = [
        ("throughput", "Per-user speed and throughput", plot_frontier(frontier),
         "Observed points; one per run. Solid lines connect nondominated points within each shape; the dashed "
         f"line is the front across all shapes. {standby} The right panel adds input tokens of requests whose "
         "first token falls in the measurement window (the committed-output window); a TTFT-based estimate "
         "(release + f32 TTFT, which falls back to the engine's first token when nothing was committed)."),
        ("cost_speed", "Per-user speed and cost", plot_frontier(frontier, cost=True),
         "Relative to the lowest positive observed USD per million committed output tokens in this figure. "
         "Solid lines trace within-shape Pareto points; dashed, the front across shapes. Absolute cost uses "
         "the net window bill (standby included). Absolute costs are vLLM 0.32-class."),
        ("latency", "Latency and concurrency", plot_latency(latency),
         "Counted completed requests, one point per simulated run (ff_rebill siblings counted once); no front "
         "or dominance claim across load levels. Occupancy is a gauge-sampled time-weighted occupancy estimate "
         "(running+waiting, excludes migration shells) plus driver-buffered requests. Load is in-window "
         "arrivals/s, including closed-loop releases."),
        ("slo_length", "SLO attainment by input length", plot_slo(length),
         "Half-open token buckets; unknown outcomes (legacy masks) count as not met and are shown hatched. "
         + ("Closed loop: denominator = counted released turns (per-turn masks); unreleased turns have no "
            "input-length row and appear only in the session outcome figure, which uses the ledger's unit."
            if closed else "Denominator: every counted request, as the ledger's n_counted.")),
        ("slo_reason", "SLO outcomes", plot_slo(reasons, reasons=True),
         f"Share of counted {unit}s, the ledger's SLO unit and n_counted. Categories include met and unknown."
         + (" Sessions with unreleased turns count as failures. Session bits: turn failed, unreleased turns, "
            "late finish." if closed else " Recovery labels identify the observed recovery path for a miss.")),
        ("eviction", "Fleet behavior around notices and kills", plot_aligned(aligned),
         "Interval starts aligned in [−300, 900) s; series are not restricted to the measurement window "
         "(warm-up and tail intervals included; in_window in the CSV). Lines show individual anchors. TTFT "
         "includes available first-token observations by release interval. The instance bill line is "
         "settlement per interval (refunds/top-ups appear as spikes), vLLM 0.32-class."),
        ("cost_split", "Bill attribution by category and role", plot_cost(costs),
         "In-window final_bill_split.v1 settlements. Refunds subtract from the bill. "
         "Transfers are fleet-level. Absolute costs are vLLM 0.32-class."),
        ("recovery", "Instance and migration recovery timelines", plot_recovery(recovery),
         "Observed lifecycle events on the simulation clock. A launch can end without a ready event."),
    ]
    return [(slug, title, figdata, notes, combine_accounting(subplots[slug]))
            for slug, title, figdata, notes in panels]


def run(ctx, out_dir):
    """Load filtered runs, facet by experiment, model, precision, workload and SLO, and render
    each diagnostic."""
    S.apply()
    frames = load_frames(ctx)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = frames.pop("runs")
    groups = runs.groupby(GROUP_KEYS, dropna=False) if not runs.empty else [
        (("No run outputs", "unknown model", "unknown", "unknown", "SLO definition unavailable"),
         pd.DataFrame(columns=[KEY, "run_id", "run_dir", "source_run_id"]))
    ]
    result = {}
    for index, ((experiment, model_id, variant, workload, definition), meta) in enumerate(groups, 1):
        model = model_label(model_id)
        for slug, title, (fig, data), notes, acc in panels_for(meta, frames, ctx.slo):
            name = f"explore_{slug}_{index}_{re.sub(r'[^a-zA-Z0-9_-]', '_', str(variant))}"
            caption = f"{notes}{_drop_note(acc)} SLO {ctx.slo or 'unspecified'} · {definition}."
            if variant == "fp8":
                caption += " Static FP8 sensitivity."
            fig.suptitle(f"{title} · {experiment} · {model} · {variant} · {workload}", fontsize=11)
            handles, labels = S.unique_legend(fig.axes)
            if handles:
                fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.92),
                           ncol=min(4, len(handles)), fontsize=6)
            fig.text(0.03, 0.025, textwrap.fill(caption, width=108), fontsize=7, va="bottom")
            legend_space = 0.06 * ((len(handles) + 3) // 4)
            fig.tight_layout(rect=(0, 0.16, 1, max(0.5, 0.9 - legend_space)))
            files = S.save(fig, out_dir, name)
            csv = f"{name}.csv"
            table = data.copy() if len(data.columns) else pd.DataFrame(columns=[KEY])
            if table.empty:
                table = pd.DataFrame([{KEY: None}])
            table = table.assign(n_runs_plotted=acc["n_runs_plotted"], n_runs_dropped=acc["n_runs_dropped"],
                                 drop_reasons=json.dumps(acc["drop_reasons"], sort_keys=True))
            table.to_csv(out_dir / csv, index=False)
            statuses = {str(i): {"status": "ok" if ax.has_data() else "insufficient"}
                        for i, ax in enumerate(fig.axes, 1)}
            prov = ctx.provenance(name, title, statuses, {
                "caption": caption,
                "runs": meta.reindex(columns=[KEY, "planner_key", "source_run_id", "run_dir", "level"])
                    .astype(object).where(lambda f: f.notna(), None).to_dict("records"),
                "variant": variant,
                "experiment": experiment,
                "model": model,
                "model_id": model_id,
                "workload_form": workload,
                **acc,
                "files": [*files, csv, f"{name}.json"],
            })
            write_sidecar(out_dir, name, prov)
            result[name] = prov
    return result
