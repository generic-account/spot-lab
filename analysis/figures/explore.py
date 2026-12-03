"""Observed operating points and diagnostics from outputs.v1 data frames."""
from __future__ import annotations

import re
import textwrap
from pathlib import Path
import numpy as np
import pandas as pd

from .. import outputs as O
from . import style as S
from .context import resolve_runs_dir, write_sidecar

KEY = "figure_run"
ROLES = ("aggregated", "prefill", "decode")
WINDOW = (-300, 900)
LATENCIES = ("ttft", "tpot")
QUANTILES = (50, 90, 99)
plt = S.plt


def _window(frame):
    return frame.loc[frame["in_window"].fillna(False)].assign(
        seconds=lambda f: f["t_hi"] - f["t_lo"]
    )


def _completed(req):
    return req.loc[req["counted"].fillna(False) & req["status"].eq("completed")]


def pareto(frame, x, y, *, minimize=False):
    """Mark nondominated observations for increasing x and increasing/decreasing y."""
    values = frame[[x, y]].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    score = values[y] * (-1 if minimize else 1)
    best = score.groupby(values[x]).max().sort_index(ascending=False)
    better_x = best.cummax().shift(fill_value=-np.inf)
    return (score.eq(values[x].map(best)) & score.gt(values[x].map(better_x))).reindex(
        frame.index, fill_value=False
    )


def frontier_data(req, fleet, runs):
    if req.empty or fleet.empty:
        return pd.DataFrame()
    # Use the logical figure key as the loader helper's run identity, including rebill siblings.
    frames = [f.drop(columns=["run_id", "planner_key"], errors="ignore").rename(columns={KEY: "run_id"})
              for f in (req, fleet)]
    points = O.frontier_points(*frames, gpus=runs.set_index(KEY).get("gpus", {})).rename(columns={"run_id": KEY})
    points = points.merge(runs.reindex(columns=[KEY, "shape", "cost", "measured_frac", "gpus"]), on=KEY, validate="one_to_one")
    input_tokens = _completed(req).groupby(KEY)["input_tokens"].sum(min_count=1)
    points["completed_input_tokens"] = points[KEY].map(input_tokens)
    points["input_plus_committed_tok_s_per_gpu"] = (
        points["completed_input_tokens"] + points["committed_tokens"]
    ) / points["gpu_s"].where(points["gpu_s"] > 0)
    points["usd_per_m_output_tokens"] = (
        1e6 * points["cost"] / points["committed_tokens"].where(points["committed_tokens"] > 0)
    )
    positive = points.loc[points["usd_per_m_output_tokens"].gt(0), "usd_per_m_output_tokens"]
    points["cost_vs_lowest_positive"] = points["usd_per_m_output_tokens"] / positive.min()
    return points


def latency_data(req, fleet, role, runs):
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
    return points.reset_index().merge(runs[[KEY, "shape"]], on=KEY, validate="one_to_one")


def slo_data(req, slo):
    mask = f"slo_fail_{slo}"
    if req.empty or mask not in req:
        return pd.DataFrame(), pd.DataFrame()
    counted = req.loc[req["counted"].fillna(False)].copy()
    if counted.empty:
        return pd.DataFrame(), pd.DataFrame()
    counted["input_bucket"] = O.length_bucket(counted)
    length = O.slo_attainment(counted, slo, by=["input_bucket"])
    # Unknown masks remain visible, but they are excluded from the attainment denominator.
    length["n_known"] = length["n"] - length.get("unknown", 0)
    length["q"] = length["n_met"] / length["n_known"].where(length["n_known"] > 0)
    reasons = O.miss_reason(counted, slo).value_counts().rename_axis("reason").reset_index(name="n")
    reasons["fraction_of_counted"] = reasons["n"] / len(counted)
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
    if fleet.empty or events.empty:
        return pd.DataFrame()
    f = _attach_ttft(fleet, req).assign(grid="fleet")
    f["queue_requests"] = f["buffered"]
    f["transfer_usd_per_s"] = f["transfer_usd"] / (f["t_hi"] - f["t_lo"])
    frames = [f[[KEY, "grid", "t_lo", "t_hi", "queue_requests", "ttft_p50_ms",
                 "ttft_n", "transfer_usd_per_s"]]]
    if not role.empty:
        r = role.groupby([KEY, "t_lo", "t_hi"], as_index=False)[
            ["replicas_serving", "waiting", "cost_total_usd"]
        ].sum()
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
                    parts.append(aligned.assign(event_kind=kind, event_idx=idx, provider_event_id=anchor["event_id"]))
    return pd.concat(parts, ignore_index=True).rename(columns={"run_id": KEY}) if parts else pd.DataFrame()


def recovery_data(events):
    if events.empty:
        return pd.DataFrame()
    stages = ("notice", "kill", "launch", "ready_join", "promote", "mig_begin", "mig_delivered", "mig_aborted")
    out = events.loc[events["kind"].isin(stages), [KEY, "instance", "event_id", "kind", "t_s"]].copy()
    out["instance_lane"] = out[KEY].astype(str) + " / " + out["instance"].astype(str)
    return out


def _shape(run):
    roles = []
    for role in ROLES:
        instance = run.get(f"{role}_instance_type")
        if pd.notna(instance):
            tp = run.get(f"{role}_tp")
            ep = run.get(f"{role}_ep")
            pp = run.get(f"{role}_pp")
            tp_label = f" TP{int(tp)}" if pd.notna(tp) else ""
            ep_label = f" EP{int(ep)}" if pd.notna(ep) and ep > 1 else ""
            prefix = "" if role == "aggregated" else f"{role} "
            pp_label = f" PP{int(pp)}" if pd.notna(pp) and pp > 1 else ""
            roles.append(f"{prefix}{instance}{tp_label}{ep_label}{pp_label}")
    return " / ".join(roles) or "Unknown hardware"


def load_frames(ctx):
    parts = {name: [] for name in ("runs", "requests", "fleet", "role", "events")}
    for source in ctx.sources:
        if source["kind"] != "runs_dir":
            continue
        root = Path(source["path"]).resolve()
        selected = ctx.ok.loc[ctx.ok["source"].map(lambda p: resolve_runs_dir(Path(p)).resolve()).eq(root)]
        if selected.empty:
            continue
        plan = source.get("plan_dir")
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
        if any(ctx.slo in names for names in table["slo_names"]):
            request_cols.append(f"slo_fail_{ctx.slo}")
        parts["requests"].append(identify(O.load_requests(root, ids, columns=request_cols, **kw)))
        fleet_cols = ["t_lo", "t_hi", "in_window", "arrivals", "buffered", "committed_tokens", "transfer_usd"]
        role_cols = ["t_lo", "t_hi", "in_window", "role", "running", "waiting", "replicas_serving",
                     "cost_total_usd", *O.COST_COLS]
        parts["fleet"].append(identify(O.load_timeseries(root, "fleet", ids, columns=fleet_cols, **kw)))
        parts["role"].append(identify(O.load_timeseries(root, "role", ids, columns=role_cols, **kw)))
        parts["events"].append(identify(O.load_events(root, ids, **kw)))
    return {name: pd.concat(frames, ignore_index=True).drop_duplicates(KEY) if name == "runs" and frames
            else pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            for name, frames in parts.items()}


def _scatter(ax, data, x, y, xlabel, ylabel, *, front=None):
    valid = data.dropna(subset=[x, y]) if x in data and y in data else pd.DataFrame()
    if valid.empty:
        S.insufficient(ax, "No observations with both metrics")
        return
    palette = S.Palette(sorted(data["shape"].unique()))
    for shape, group in valid.groupby("shape"):
        style = palette.style(shape)
        ax.scatter(group[x], group[y], color=style["color"], marker=style["marker"], s=20, label=shape)
        if front is not None and shape != "Unknown hardware":
            line = group.loc[group[front]].sort_values(x)
            ax.plot(line[x], line[y], color=style["color"], lw=1)
    ax.set(xlabel=xlabel, ylabel=ylabel)


def _frontier_flags(data, xs, y, minimize):
    out = data.copy()
    for x in xs:
        out[f"front_{x}"] = False
        if x in out:
            for _, group in out.groupby("shape"):
                out.loc[group.index, f"front_{x}"] = pareto(group, x, y, minimize=minimize)
    return out


def plot_frontier(data, *, cost=False):
    metrics = {
        "cost_vs_lowest_positive": "Cost / lowest positive observed cost",
        "usd_per_m_output_tokens": "USD / 1M committed output tokens",
    } if cost else {
        "tok_s_per_gpu": "Committed output tok/s/GPU",
        "input_plus_committed_tok_s_per_gpu": "Completed input + committed output tok/s/GPU",
    }
    fig, axes = plt.subplots(1, len(metrics), figsize=(8, 3.2), squeeze=False)
    speed = "user_tok_s_p50"
    plotted = _frontier_flags(data, metrics, speed, minimize=False) if not cost else data.copy()
    if cost and "usd_per_m_output_tokens" in plotted:
        plotted["front_cost"] = False
        for _, group in plotted.groupby("shape"):
            plotted.loc[group.index, "front_cost"] = pareto(group, speed, "usd_per_m_output_tokens", minimize=True)
    for ax, (metric, label) in zip(axes.flat, metrics.items()):
        _scatter(ax, plotted, speed, metric, "Median per-user speed (tok/s)", label,
                 front="front_cost" if cost else f"front_{metric}")
    return fig, plotted


def plot_latency(data):
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.6), squeeze=False)
    plotted = data.copy()
    for metric, row in zip(LATENCIES, axes):
        for p, ax in zip(QUANTILES, row):
            y = f"{metric}_p{p}_ms"
            x = "inflight_requests" if metric == "tpot" else "offered_requests_per_s"
            flag = f"front_{y}"
            if y in plotted:
                plotted[flag] = False
                for _, group in plotted.groupby("shape"):
                    plotted.loc[group.index, flag] = pareto(group, x, y, minimize=True)
            _scatter(ax, plotted, x, y, "Mean in-flight requests" if metric == "tpot" else "Released requests/s",
                     f"{metric.upper()} p{p} (ms)", front=flag)
    return fig, plotted


def plot_slo(data, *, reasons=False):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    if data.empty:
        S.insufficient(ax, "No counted requests with SLO output")
    elif reasons:
        ordered = data.sort_values("fraction_of_counted")
        ax.barh(ordered["reason"], ordered["fraction_of_counted"] * 100, color=S.CATEGORICAL[0])
        ax.set_xlabel("Share of counted requests (%)")
    elif data["q"].notna().any():
        ax.bar(data["input_bucket"].astype(str), data["q"] * 100, color=S.CATEGORICAL[0])
        ax.tick_params(axis="x", rotation=25)
        ax.set(xlabel="Input length (tokens)", ylabel="SLO attainment (%)", ylim=(0, 105))
    else:
        S.insufficient(ax, "No known SLO outcomes")
    return fig, data


def plot_aligned(data):
    metrics = {
        "replicas_serving": "Serving replicas",
        "queue_requests": "Driver-buffered requests",
        "waiting": "Engine-waiting requests",
        "ttft_p50_ms": "Release-cohort TTFT p50 (ms)",
        "instance_usd_per_s": "Instance bill rate (USD/s)",
        "transfer_usd_per_s": "Transfer rate (USD/s)",
    }
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.5), squeeze=False)
    palette = S.Palette(["kill", "notice"])
    for ax, (metric, label) in zip(axes.flat, metrics.items()):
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


def run(ctx, out_dir):
    """Load filtered runs, facet by experiment and precision, and render each diagnostic."""
    S.apply()
    frames = load_frames(ctx)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = frames.pop("runs")
    group_keys = ["experiment", "variant", "workload_form", "slo_definition"]
    groups = runs.groupby(group_keys) if not runs.empty else [
        (("No run outputs", "unknown", "unknown", "SLO definition unavailable"), runs)
    ]
    result = {}
    for index, ((experiment, variant, workload, definition), meta) in enumerate(groups, 1):
        req, fleet, role, events = [
            f.loc[f[KEY].isin(meta[KEY])].copy() if not f.empty else f for f in frames.values()
        ]
        # Rebilled siblings share the same workload. Count those requests once in distribution plots.
        actual = req
        if not req.empty:
            representative = meta.drop_duplicates(["run_dir", "source_run_id"])[KEY]
            actual = req.loc[req[KEY].isin(representative)]
        frontier = frontier_data(req, fleet, meta)
        length, reasons = slo_data(actual, ctx.slo)
        panels = [
            ("throughput", "Per-user speed and throughput", plot_frontier(frontier),
             "Observed points. Lines connect nondominated points within each hardware/shape. "
             "GPU-seconds use provisioned active GPUs. The combined panel adds completed input tokens by release cohort."),
            ("cost_speed", "Per-user speed and cost", plot_frontier(frontier, cost=True),
             "Relative to the lowest positive observed USD per million committed output tokens in this figure. "
             "Lines trace within-shape Pareto points. Absolute cost uses the net window bill. "
             "Absolute costs are vLLM 0.32-class."),
            ("latency", "Latency and concurrency", plot_latency(latency_data(req, fleet, role, meta)),
             "Counted completed requests. Concurrency is the interval-weighted engine running/waiting plus driver "
             "buffer estimate. Load is released requests/s, including closed-loop releases."),
            ("slo_length", "Request SLO attainment by input length", plot_slo(length),
             "Half-open token buckets. Attainment uses counted requests with known outcomes, including released "
             "turns of counted sessions."),
            ("slo_reason", "Request SLO outcomes", plot_slo(reasons, reasons=True),
             "Share of counted released requests. Categories include met and unknown. Recovery labels identify "
             "the observed recovery path for a miss."),
            ("eviction", "Fleet behavior around notices and kills", plot_aligned(aligned_data(req, fleet, role, events)),
             "Interval starts aligned in [−300, 900) s. Lines show individual anchors. TTFT includes available "
             "first-token observations by release interval. vLLM 0.32-class bill rates include final settlements in-window."),
            ("cost_split", "Bill attribution by category and role", plot_cost(cost_data(role, fleet)),
             "In-window final_bill_split.v1 settlements. Refunds subtract from the bill. "
             "Transfers are fleet-level. Absolute costs are vLLM 0.32-class."),
            ("recovery", "Instance and migration recovery timelines", plot_recovery(recovery_data(events)),
             "Observed lifecycle events on the simulation clock. A launch can end without a ready event."),
        ]
        for slug, title, (fig, data), notes in panels:
            name = f"explore_{slug}_{index}_{re.sub(r'[^a-zA-Z0-9_-]', '_', str(variant))}"
            caption = f"{notes} SLO {ctx.slo or 'unspecified'} · {definition}."
            if variant == "fp8":
                caption += " Static FP8 sensitivity."
            fig.suptitle(f"{title} · {experiment} · {variant} · {workload}", fontsize=11)
            handles, labels = S.unique_legend(fig.axes)
            if handles:
                fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.92),
                           ncol=min(4, len(handles)), fontsize=6)
            fig.text(0.03, 0.025, textwrap.fill(caption, width=108), fontsize=7, va="bottom")
            legend_space = 0.06 * ((len(handles) + 3) // 4)
            fig.tight_layout(rect=(0, 0.16, 1, max(0.5, 0.9 - legend_space)))
            files = S.save(fig, out_dir, name)
            csv = f"{name}.csv"
            (data if len(data.columns) else pd.DataFrame(columns=[KEY])).to_csv(out_dir / csv, index=False)
            statuses = {str(i): {"status": "ok" if ax.has_data() else "insufficient"}
                        for i, ax in enumerate(fig.axes, 1)}
            prov = ctx.provenance(name, title, statuses, {
                "caption": caption,
                "runs": meta.reindex(columns=[KEY, "planner_key", "source_run_id", "run_dir", "level"])
                    .astype(object).where(lambda f: f.notna(), None).to_dict("records"),
                "variant": variant,
                "experiment": experiment,
                "workload_form": workload,
                "files": [*files, csv, f"{name}.json"],
            })
            write_sidecar(out_dir, name, prov)
            result[name] = prov
    return result
