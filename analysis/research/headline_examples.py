"""Example figures for the headline-view choice (docs/design/headline-examples.md).

Exploratory. Read-only over saved run directories; it changes no simulator or planner code.

  A. Cutoff view, from the archived partial f1f2-v3 sweep (summary-level ledger rows):
       a_cutoff_headline.png   cheapest feasible $/SLO request vs hazard, all-on-demand reference
       b_cutoff_qmin_curves.png the same over q_min in {0.90, 0.95, 0.99}
       b2_cutoff_vs_qmin.png    cheapest feasible $/SLO request vs q_min, one line per hazard
  B. Frontier view, from a frontier run (ledger rows; TTFT p99 from the stored histogram):
       c_cost_vs_load.png       $/hour and $/request vs offered load, failure-free
       d_quality_vs_cost.png    SLO attainment / TTFT p99 vs $/hour across load, Pareto set marked
       e_shifted_curves.png     the same with the eviction-shifted curves

Usage (from the repo root, tools venv):
  python -m analysis.research.headline_examples cutoff --runs RUNS --plan PLAN --out OUT
  python -m analysis.research.headline_examples frontier --runs RUNS --plan PLAN --out OUT
TTFT-threshold re-scoring is not possible from summary data (the SLO TTFT limit depends on each
request's input length and only an aggregate TTFT histogram is stored), so it is not drawn.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis import ledger  # noqa: E402

# Fixed categorical colours (Okabe-Ito order, as analysis/figures/style.py); colour follows the entity.
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "verm": "#D55E00",
     "sky": "#56B4E9", "pink": "#CC79A7"}
INK, INK2, GRID = "#1A1A1A", "#555555", "#E3E3E3"
SCALE = 2  # PNG scale factor
DPI = 100 * SCALE
EXPL = "exploratory (partial sweep)"
ENGINE = "vLLM 0.32-class, Llama-3.1-70B BF16, AWS list prices"


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
    })


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / name)


# ------------------------------------------------------------------ cutoff view
SLOS = ("interactive", "relaxed")
QBARS = (0.90, 0.95, 0.99)
QCOL = {0.90: C["sky"], 0.95: C["blue"], 0.99: C["verm"]}
QMARK = {0.90: "o", 0.95: "s", 0.99: "^"}


def pool(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (candidate, hazard): replicates (selection and held-out alike) pooled as ratios of sums."""
    d = df.copy()
    d["h"] = np.where(d["mode"] == "failure_free", 0.0, d["h_declared"])
    d["od"] = d["aggregated_spot_fraction"].fillna(0.0) == 0.0
    g = d.groupby(["candidate_id", "h"], dropna=False)
    rows = []
    for (cid, h), x in g:
        r = {"candidate_id": cid, "h": h, "n_runs": len(x), "od": bool(x["od"].iloc[0]), "cost": x["cost"].sum(),
             "n_counted": x["n_counted"].sum(),
             "instance": x["aggregated_instance_type"].iloc[0], "tp": x["aggregated_tp"].iloc[0],
             "replicas": x["aggregated_replicas"].iloc[0], "spot_fraction": x["aggregated_spot_fraction"].iloc[0],
             "policy": x["policy"].iloc[0], "replace_at": x["replace_at"].iloc[0]}
        for s in SLOS:
            r[f"n_slo__{s}"] = x[f"n_slo__{s}"].sum()
            r[f"q__{s}"] = x[f"n_slo__{s}"].sum() / x["n_counted"].sum()
            r[f"usd_per_slo__{s}"] = x["cost"].sum() / max(x[f"n_slo__{s}"].sum(), 1)
        rows.append(r)
    p = pd.DataFrame(rows)
    # all-on-demand fleets are unaffected by evictions: reuse the failure-free row at every hazard
    od = p[(p.od) & (p.h == 0)]
    extra = [od.assign(h=h) for h in sorted(p.loc[p.h > 0, "h"].unique())]
    return pd.concat([p] + extra, ignore_index=True)


def cheapest(p: pd.DataFrame, slo: str, q_min: float, h: float, od=None):
    x = p[(p.h == h) & (p[f"q__{slo}"] >= q_min)]
    if od is not None:
        x = x[x.od == od]
    if x.empty:
        return None
    return x.loc[x[f"usd_per_slo__{slo}"].idxmin()]


def fig_a(p, out):
    hs = sorted(p.h.unique())
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
    for ax, slo in zip(axs, SLOS):
        best = [cheapest(p, slo, 0.95, h) for h in hs]
        od = cheapest(p, slo, 0.95, 0.0, od=True)
        xs = [h for h, b in zip(hs, best) if b is not None]
        ys = [b[f"usd_per_slo__{slo}"] for b in best if b is not None]
        ax.plot(xs, ys, "-o", color=C["blue"], lw=2, ms=7, label="cheapest feasible candidate (q >= 0.95)")
        if od is not None:
            ax.axhline(od[f"usd_per_slo__{slo}"], color=INK2, ls="--", lw=1.5,
                       label="all-on-demand (cheapest feasible)")
        # failure-free on the same candidate subset that has data at hazard h (a matched reference)
        mx, my = [], []
        for h in hs:
            if h == 0:
                continue
            sub = p[(p.h == 0) & p.candidate_id.isin(p[p.h == h].candidate_id)]
            sub = sub[sub[f"q__{slo}"] >= 0.95]
            if not sub.empty:
                mx.append(h)
                my.append(sub[f"usd_per_slo__{slo}"].min())
        ax.plot(mx, my, ":s", color=C["green"], lw=1.5, ms=5, label="failure-free, same candidates as that hazard")
        ax.set_xticks(hs)
        ax.set_xticklabels(["0\n(failure-free)" if h == 0 else f"{h:g}" for h in hs])
        ax.set_xlabel("eviction hazard (per instance-day)")
        ax.set_ylabel("cost per SLO-meeting request ($)")
        ax.set_title(f"{slo} SLO")
        ax.set_ylim(bottom=0)
        ax.legend(loc="lower right")
    n = {h: int((p.h == h).sum()) for h in hs}
    fig.suptitle("A(a) Cheapest feasible candidate, q_min = 0.95   [" + EXPL + "]", fontsize=10, y=1.02)
    fig.text(0.01, -0.13, f"{ENGINE}. Candidates evaluated per hazard: " +
             ", ".join(f"h={h:g}: {k}" for h, k in n.items()) + ". Replicates (selection + held-out) pooled.",
             fontsize=7, color=INK2)
    save(fig, out, "a_cutoff_headline.png")


def fig_b(p, out):
    hs = sorted(p.h.unique())
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, slo in zip(axs, SLOS):
        for q in QBARS:
            ys = [cheapest(p, slo, q, h) for h in hs]
            xs = [h for h, b in zip(hs, ys) if b is not None]
            vs = [b[f"usd_per_slo__{slo}"] for b in ys if b is not None]
            ax.plot(xs, vs, "-" + QMARK[q], color=QCOL[q], lw=2, ms=6, label=f"q_min = {q:.2f}")
        od = cheapest(p, slo, 0.95, 0.0, od=True)
        if od is not None:
            ax.axhline(od[f"usd_per_slo__{slo}"], color=INK2, ls="--", lw=1.5, label="all-on-demand, q_min = 0.95")
        ax.set_xticks(hs)
        ax.set_xticklabels(["0\n(failure-free)" if h == 0 else f"{h:g}" for h in hs])
        ax.set_xlabel("eviction hazard (per instance-day)")
        ax.set_ylabel("cost per SLO-meeting request ($)")
        ax.set_title(f"{slo} SLO")
        ax.set_ylim(bottom=0)
        ax.legend(loc="lower right")
    fig.suptitle("A(b) The same headline over three pre-declared q_min bars   [" + EXPL + "]", fontsize=10, y=1.02)
    fig.text(0.01, -0.13, f"{ENGINE}. A bar with no feasible candidate has no point. TTFT-threshold scaling is not "
             "computable from stored summaries (see doc).", fontsize=7, color=INK2)
    save(fig, out, "b_cutoff_qmin_curves.png")


def fig_b2(p, out):
    hs = sorted(p.h.unique())
    cols = dict(zip(hs, [C["green"], C["orange"], C["blue"], C["verm"], C["pink"]]))
    qs = np.round(np.arange(0.80, 0.9951, 0.005), 3)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, slo in zip(axs, SLOS):
        for h in hs:
            vs = []
            for q in qs:
                b = cheapest(p, slo, q, h)
                vs.append(np.nan if b is None else b[f"usd_per_slo__{slo}"])
            ax.plot(qs, vs, "-", color=cols[h], lw=2, label="failure-free" if h == 0 else f"h = {h:g} /instance-day")
        for q in QBARS:
            ax.axvline(q, color=INK2, lw=0.8, ls=":")
        ax.set_xlabel("q_min (required SLO attainment)")
        ax.set_ylabel("cheapest feasible $ per SLO request")
        ax.set_title(f"{slo} SLO")
        ax.legend(loc="upper left")
    fig.suptitle("A(b2) Headline cost as a function of the q_min bar (dotted: 0.90, 0.95, 0.99)   [" + EXPL + "]",
                 fontsize=10, y=1.02)
    save(fig, out, "b2_cutoff_vs_qmin.png")


def cutoff(a):
    style()
    df = ledger.build(Path(a.runs), Path(a.plan))
    df = df[df.status == "ok"]
    p = pool(df)
    out = Path(a.out)
    p.drop(columns=[]).to_csv(out.parent / "cutoff_pooled.csv", index=False) if a.csv else None
    fig_a(p, out)
    fig_b(p, out)
    fig_b2(p, out)
    # numbers for the doc
    rows = []
    for slo in SLOS:
        for q in QBARS:
            for h in sorted(p.h.unique()):
                b = cheapest(p, slo, q, h)
                rows.append({"slo": slo, "q_min": q, "h": h, "n_cand": int((p.h == h).sum()),
                             "n_feasible": int(((p.h == h) & (p[f"q__{slo}"] >= q)).sum()),
                             "usd_per_slo": None if b is None else round(float(b[f"usd_per_slo__{slo}"]), 5),
                             "winner": None if b is None else f"{b.instance} tp{int(b.tp)} x{int(b.replicas)} sf{b.spot_fraction:.2f} {b.policy}/{b.replace_at}"})
    print(pd.DataFrame(rows).to_string())


# ------------------------------------------------------------------ frontier view
def ttft_p99(h):
    from analysis.research.f1f2_v3_brief.common import hist_quantile
    if isinstance(h, str):
        h = json.loads(h)
    return hist_quantile(h, 0.99)


def frontier_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df.status == "ok"].copy()
    d["load"] = d["axis_frontier.arrival_rate_multiplier"].astype(float)
    d["arm"] = np.where(d["mode"] == "failure_free", "failure-free", "evictions")
    d["window_h"] = (d["t_end_s"] - d["t_warm_s"]) / 3600.0
    d["usd_per_hour"] = d["cost"] / d["window_h"]
    d["usd_per_req"] = d["cost"] / d["n_counted"]
    d["req_per_hour"] = d["n_counted"] / d["window_h"]
    d["ttft_p99_s"] = d["hist_ttft"].map(ttft_p99)
    d["q"] = d["q__interactive"]
    d["market"] = np.where(d["aggregated_spot_fraction"].fillna(0) > 0, "spot", "on-demand")
    d["label"] = (d["aggregated_instance_type"].str.split(".").str[0] + " tp" + d["aggregated_tp"].astype(int).astype(str)
                  + " x" + d["aggregated_replicas"].astype(int).astype(str)
                  + np.where(d["market"] == "spot", " s" + (d["aggregated_spot_fraction"] * 100).round().astype(int).astype(str) + "%", " OD"))
    d["serving"] = d["q"] >= SERVING_Q
    return d


SERVING_Q = 0.5  # points below this are saturated/collapsed: shown, but not eligible for the Pareto set
MKT = {"spot": C["blue"], "on-demand": C["orange"]}
ARM = {"failure-free": C["green"], "evictions": C["verm"]}


def nondom(x, y):
    """Pareto set for (min x, max y): boolean mask."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.ones(len(x), bool)
    for i in range(len(x)):
        keep[i] = not np.any((x <= x[i]) & (y >= y[i]) & ((x < x[i]) | (y > y[i])))
    return keep


def fig_c(d, out):
    ff = d[d.arm == "failure-free"]
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for ax, col, lab in zip(axs, ("usd_per_hour", "usd_per_req"), ("fleet cost ($ per hour)", "cost per request ($)")):
        for (cid, mk), x in ff.groupby(["candidate_id", "market"]):
            x = x.sort_values("load")
            ax.plot(x["load"], x[col], "-", color=MKT[mk], lw=1.0, alpha=0.55)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(ff.load.unique()))
        ax.set_xticklabels([f"{v:g}x" for v in sorted(ff.load.unique())])
        ax.set_xlabel("offered load (multiple of the trace's recorded request rate)")
        ax.set_ylabel(lab)
        if col == "usd_per_req":
            ax.set_yscale("log")
    h = [plt.Line2D([], [], color=MKT[m], lw=2, label=m + " fleet") for m in MKT]
    axs[0].legend(handles=h, loc="upper left")
    fig.suptitle(f"B(c) Cost vs offered load, failure-free, one line per candidate ({ff.candidate_id.nunique()})   [frontier run, 1 replicate]", fontsize=10, y=1.02)
    fig.text(0.01, -0.06, f"{ENGINE}. Fixed fleets: dollars per hour are flat in load; dollars per request fall until a fleet saturates and then request counts stop growing.", fontsize=7, color=INK2)
    save(fig, out, "c_cost_vs_load.png")


def pareto_mask(t, qcol="q"):
    """Pareto set over serving points (attainment >= SERVING_Q): min $/request, max attainment or min TTFT p99."""
    m = np.zeros(len(t), bool)
    e = t[t.serving & t.ttft_p99_s.notna()]
    y = e["q"] if qcol == "q" else -e["ttft_p99_s"]
    m[t.index.get_indexer(e.index)] = nondom(e["usd_per_req"], y)
    return m


def fig_d(d, out, arm="failure-free", name="d_quality_vs_cost.png", title="B(d)"):
    t = d[d.arm == arm].reset_index(drop=True)
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.0))
    for ax, ycol, ylab, qc in zip(axs, ("q", "ttft_p99_s"), ("SLO attainment (interactive)", "TTFT p99 (s)"), ("q", "t")):
        m = pareto_mask(t, qc)
        for cid, x in t.groupby("candidate_id"):
            x = x.sort_values("load")
            ax.plot(x["usd_per_req"], x[ycol], "-", color="#BBBBBB", lw=0.7, zorder=1)
        for mk in MKT:
            x = t[(t.market == mk) & ~m]
            ax.scatter(x["usd_per_req"], x[ycol], s=14 + 14 * np.log2(x["load"] * 2), color=MKT[mk], alpha=0.45, lw=0, zorder=2)
        x = t[m].sort_values("usd_per_req")
        ax.plot(x["usd_per_req"], x[ycol], "-", color=INK, lw=1.4, zorder=3)
        for mk in MKT:
            y = x[x.market == mk]
            ax.scatter(y["usd_per_req"], y[ycol], s=30 + 18 * np.log2(y["load"] * 2), color=MKT[mk], edgecolor=INK, lw=1.2, zorder=4)
        for _, r in x.iterrows():
            if (ycol == "q" and r.q > 0.985) or (ycol == "ttft_p99_s" and r.ttft_p99_s < 5.0):
                continue
            ax.annotate(f"{r.label} @{r.load:g}x", (r.usd_per_req, r[ycol]), textcoords="offset points", xytext=(4, 4), fontsize=5.5, color=INK2)
        ax.set_xscale("log")
        if ycol == "ttft_p99_s":
            ax.set_yscale("log")
        ax.set_xlabel("cost per request ($, log)")
        ax.set_ylabel(ylab)
    h = [plt.Line2D([], [], marker="o", ls="", color=MKT[m], label=m + " fleet") for m in MKT]
    h += [plt.Line2D([], [], marker="o", ls="-", color=INK, mfc="white", label="Pareto set (outlined)"),
          plt.Line2D([], [], color="#BBBBBB", label="one candidate across load (marker size = load)")]
    axs[0].legend(handles=h, loc="center left", bbox_to_anchor=(0.0, 0.55), fontsize=6.5)
    fig.suptitle(f"{title} Delivered quality vs cost across load, {arm}   [frontier run, 1 replicate]", fontsize=10, y=1.02)
    fig.text(0.01, -0.06, f"{ENGINE}. Pareto set: minimise $/request, maximise attainment (left) or minimise TTFT p99 (right), over serving points (attainment >= 0.5) of all candidate x load points; saturated points are faint.",
             fontsize=7, color=INK2)
    save(fig, out, name)


def fig_e(d, out):
    ff = d[d.arm == "failure-free"]
    ev = d[d.arm == "evictions"]
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.0))
    for ax, ycol, ylab in zip(axs, ("q", "ttft_p99_s"), ("SLO attainment (interactive)", "TTFT p99 (s)")):
        for arm, t in (("failure-free", ff), ("evictions", ev)):
            m = pareto_mask(t.reset_index(drop=True), "q" if ycol == "q" else "t")
            t = t.reset_index(drop=True)
            ax.scatter(t["usd_per_req"], t[ycol], s=10, color=ARM[arm], alpha=0.25, lw=0)
            x = t[m].sort_values("usd_per_req")
            ax.step(x["usd_per_req"], x[ycol], where="post", color=ARM[arm], lw=2, label=f"{arm}: Pareto set")
            ax.scatter(x["usd_per_req"], x[ycol], s=28, color=ARM[arm], edgecolor=INK, lw=0.8, zorder=4)
        # paired shift for spot candidates that are on the eviction Pareto set
        key = ["candidate_key" if "candidate_key" in d else "candidate_id", "load"]
        ev2 = ev.reset_index(drop=True)
        me = ev2[pareto_mask(ev2, "q" if ycol == "q" else "t")]
        for _, r in me[me.market == "spot"].iterrows():
            f = ff[(ff.candidate_id == r.candidate_id) & (ff.load == r.load)]
            if r.provider_losses == 0:
                continue  # no eviction realised: nothing shifted
            if len(f):
                ax.annotate("", xy=(r.usd_per_req, r[ycol]), xytext=(f.iloc[0].usd_per_req, f.iloc[0][ycol]),
                            arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
        ax.set_xscale("log")
        if ycol == "ttft_p99_s":
            ax.set_yscale("log")
        ax.set_xlabel("cost per request ($, log)")
        ax.set_ylabel(ylab)
    axs[0].legend(loc="lower left")
    fig.suptitle("B(e) Eviction-shifted curves against the failure-free frontier   [frontier run, 1 replicate, h = 10 /instance-day]", fontsize=10, y=1.02)
    fig.text(0.01, -0.06, f"{ENGINE}. Arrows: the same spot candidate and load, failure-free to evictions, for points on the eviction Pareto set. "
             "Faint dots: all candidate x load points.", fontsize=7, color=INK2)
    save(fig, out, "e_shifted_curves.png")


def frontier(a):
    style()
    df = ledger.build(Path(a.runs), Path(a.plan))
    d = frontier_table(df)
    out = Path(a.out)
    cols = ["label", "market", "arm", "load", "usd_per_hour", "usd_per_req", "q", "ttft_p99_s", "n_counted", "provider_losses", "realized_hazard"]
    print(d.groupby("arm").size())
    print(d[cols].sort_values(["arm", "label", "load"]).to_string(max_rows=400))
    fig_c(d, out)
    fig_d(d, out)
    fig_d(d, out, arm="evictions", name="d2_quality_vs_cost_evictions.png", title="B(d2)")
    fig_e(d, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["cutoff", "frontier"])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv", action="store_true")
    a = ap.parse_args()
    cutoff(a) if a.what == "cutoff" else frontier(a)


if __name__ == "__main__":
    main()
