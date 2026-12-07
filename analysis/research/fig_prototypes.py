"""Prototype headline figures (docs/design/figures-headline.md). Exploratory and read-only.

Renders layout prototypes from data that exists now. Every figure carries an evidence label:

  * "EXPLORATORY": real SpotLab runs, but an archived, older-engine partial sweep (F1/F2 v3
    partial) or the small 1-replicate frontier example. Numbers are not results.
  * "SYNTHETIC: layout only": invented numbers, drawn only to show a layout that no saved run
    can feed yet. Never quote them.

Figures (all PNG at 2x scale):
  p1_pareto_market_mix.png    cost vs SLO attainment (nines scale), stepped envelope per market mix
  p2_load_frontier.png        the headline load frontier per load: spot vs on-demand, eviction shift
  p3_phase_discount_hazard.png phase diagram: cheapest market mix over hazard x spot discount
  p4_phase_qmin_hazard.png    phase diagram: break-even spot discount over hazard x required attainment
  p5_cost_of_nines.png        cheapest cost vs required attainment (marginal $ per nine)
  p6_regret.png               failure-agnostic choice vs failure-aware choice under evictions
  p7_recovery.png             paired recovery-policy deltas (same fleet, same hazard)
  p8_pd_phase_synthetic.png   P/D market split phase diagram (SYNTHETIC: layout only)

The spot-discount axis needs no new simulation: prices do not feed back into the simulated
dynamics (constant discount, no price-cap kills), so each run is re-billed exactly by splitting its
bill by market (instances.jsonl; analytic for ff_rebill siblings) and rescaling the spot part.

Usage (repo root, tools venv):
  python -m analysis.research.fig_prototypes --f1f2-runs RUNS --f1f2-plan PLAN \
      --frontier-runs RUNS --frontier-plan PLAN --cache DIR --out docs/design/fig-prototypes
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

from analysis import ledger  # noqa: E402

# ------------------------------------------------------------------ style
# Categorical slots 1-3 of the dataviz reference palette (validated all-pairs, light mode).
# Colour follows the market mix in every figure.
MIX = {"spot": "#257de0", "mixed": "#00b894", "on-demand": "#f47230"}
MIX_ORDER = ("spot", "mixed", "on-demand")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = {250: "#84b9f3", 400: "#338ced", 600: "#1757ac"}  # ordinal blue steps
SCALE = 2
DPI = 100 * SCALE
ENGINE = "vLLM 0.32-class, Llama-3.1-70B BF16, Mooncake conversation, AWS list prices"
D0 = 0.6  # discount the archived runs were billed at
HAZ = (0.0, 3.0, 10.0, 30.0)
HLAB = {0.0: "failure-free", 3.0: "3", 10.0: "10", 30.0: "30"}


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.labelsize": 8.5,
        "legend.fontsize": 7.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.minor.size": 0, "ytick.minor.size": 0,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
        "axes.titlelocation": "left", "axes.titlepad": 6,
    })


def tint(hex_, a):
    """Opaque tint of a colour on white (a = share of the colour)."""
    r, g, b = to_rgb(hex_)
    return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b)


def header(fig, title, sub, label, y=None):
    """Kicker (evidence label), title and subtitle, anchored in points above the top axes."""
    from matplotlib.transforms import offset_copy
    axes = [a for a in fig.axes if a.get_label() != "<colorbar>"]
    top = max(a.get_position().y1 for a in axes)
    left = min(a.get_position().x0 for a in axes)
    tr = lambda pts: offset_copy(fig.transFigure, fig=fig, y=pts, units="points")  # noqa: E731
    fig.text(left, top, label.upper(), fontsize=7, color="#b3261e" if "SYNTH" in label else INK2,
             ha="left", va="bottom", fontweight="bold", transform=tr(52))
    fig.text(left, top, title, fontsize=11, fontweight="bold", color=INK, ha="left", va="bottom", transform=tr(36))
    fig.text(left, top, sub, fontsize=8, color=INK2, ha="left", va="bottom", transform=tr(22))


def footer(fig, text, y=-0.04):
    fig.text(0.0, y, text, fontsize=6.8, color=INK2, ha="left", va="top", wrap=True)


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=DPI, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", out / name)


def nines(q):
    return -np.log10(np.clip(1.0 - np.asarray(q, float), 1e-4, 1.0))


def nines_axis(ax, lo=0.5, hi=0.999, which="y"):
    ticks = [q for q in (0.5, 0.8, 0.9, 0.95, 0.99, 0.995, 0.999) if lo <= q <= hi]
    lab = [f"{q:g}" for q in ticks]
    if which == "y":
        ax.set_yticks(nines(ticks), lab)
        ax.set_ylim(nines(lo) - 0.05, nines(hi) + 0.08)
    else:
        ax.set_xticks(nines(ticks), lab)
        ax.set_xlim(nines(lo) - 0.03, nines(hi) + 0.05)


def mix_of(sf, standby):
    sf = float(sf if sf == sf else 0.0)
    if sf >= 1.0 - 1e-9:
        return "spot"
    if sf <= 1e-9 and not standby:
        return "on-demand"
    return "mixed"


def mix_handles(mixes=MIX_ORDER, marker="o"):
    return [plt.Line2D([], [], marker=marker, ls="", ms=6, color=MIX[m], label=m) for m in mixes]


# ------------------------------------------------------------------ data
def load_ledger(runs, plan, cache: Path, name: str) -> pd.DataFrame:
    p = cache / f"{name}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    df = ledger.build(Path(runs), Path(plan))
    cache.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p)
    return df


def market_split(df: pd.DataFrame) -> pd.DataFrame:
    """Add cost_spot / cost_od / cost_other (sum = cost) per ledger row.

    Own runs: per-instance bills from instances.jsonl. ff_rebill siblings (no run of their own):
    analytic split of the active bill by spot share of price; standby bills are spot (default
    standby market); transfer stays in cost_other."""
    spot, od = [], []
    for r in df.itertuples():
        if getattr(r, "rebilled_from", None) is None or r.rebilled_from != r.rebilled_from:
            s = o = 0.0
            with open(Path(r.run_dir) / "instances.jsonl") as f:
                for line in f:
                    x = json.loads(line)
                    if x["market"] == "spot":
                        s += x["bill"]["total"]
                    else:
                        o += x["bill"]["total"]
        else:
            sf = float(r.aggregated_spot_fraction or 0.0)
            d = float(r.provider_discount)
            active = r.bill_total - r.bill_standby - r.bill_transfer
            share = sf * (1 - d) / (sf * (1 - d) + (1 - sf)) if sf > 0 else 0.0
            s = active * share + r.bill_standby
            o = active * (1 - share)
        spot.append(s)
        od.append(o)
    df = df.copy()
    df["cost_spot"], df["cost_od"] = spot, od
    df["cost_other"] = df["cost"] - df["cost_spot"] - df["cost_od"]
    return df


def prep_f1f2(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df.status == "ok"].copy()
    d["h"] = np.where(d["mode"] == "failure_free", 0.0, d["h_declared"])
    d["mix"] = [mix_of(a, b) for a, b in zip(d.aggregated_spot_fraction, d.aggregated_standby.fillna(0))]
    d["fleet"] = (d.aggregated_instance_type.str.split(".").str[0] + " tp" + d.aggregated_tp.astype(int).astype(str)
                  + " x" + d.aggregated_replicas.astype(int).astype(str))
    d["fleet_key"] = (d.fleet + "|" + d.aggregated_spot_fraction.round(4).astype(str) + "|"
                      + d.aggregated_standby.fillna(0).astype(int).astype(str))
    d["pol"] = np.where(d.policy == "overprovision_fallback", "OPF", d.policy + "@" + d.replace_at.fillna(""))
    return d


SUMS = ("cost_spot", "cost_od", "cost_other", "n_slo__interactive", "n_slo__relaxed", "n_counted",
        "delivered_tokens", "provider_losses")


def pool(d: pd.DataFrame, weights=None) -> pd.DataFrame:
    """One row per (candidate, hazard); replicates pooled as ratios of sums. All-on-demand fleets
    are unaffected by evictions: their failure-free rows are reused at every hazard."""
    x = d if weights is None else d.assign(**{c: d[c] * weights for c in SUMS})
    keys = ["candidate_id", "h"]
    g = x.groupby(keys, sort=False)
    p = g[list(SUMS)].sum()
    first = g[["mix", "fleet", "fleet_key", "pol", "aggregated_spot_fraction"]].first()
    p = p.join(first).reset_index()
    p["n_runs"] = g.size().values if weights is None else g.size().values
    od = p[(p.mix == "on-demand") & (p.h == 0)]
    p = pd.concat([p[~((p.mix == "on-demand") & (p.h > 0))]] + [od.assign(h=h) for h in HAZ if h > 0],
                  ignore_index=True)
    for s in ("interactive", "relaxed"):
        p[f"q__{s}"] = p[f"n_slo__{s}"] / p.n_counted
    return p


def cost_at(p: pd.DataFrame, disc: float) -> np.ndarray:
    return (p.cost_od + p.cost_other + p.cost_spot * (1 - disc) / (1 - D0)).to_numpy()


def per_slo(p, disc=D0, slo="interactive"):
    return cost_at(p, disc) / np.maximum(p[f"n_slo__{slo}"].to_numpy(), 1)


def bootstrap_pools(d: pd.DataFrame, B: int, seed=7):
    """Replicate bootstrap: resample the runs of each (candidate, hazard) with replacement."""
    rng = np.random.default_rng(seed)
    gid = d.groupby(["candidate_id", "h"], sort=False).ngroup().to_numpy()
    order = np.argsort(gid, kind="stable")
    bounds = np.flatnonzero(np.diff(np.r_[-1, gid[order], gid.max() + 1]))
    for _ in range(B):
        w = np.zeros(len(d))
        for a, b in zip(bounds[:-1], bounds[1:]):
            n = b - a
            w[order[a:b]] = rng.multinomial(n, np.full(n, 1.0 / n))
        yield pool(d, weights=w)


# ------------------------------------------------------------------ decision helpers
DGRID = np.round(np.arange(0.0, 0.951, 0.005), 3)


def winner_by_discount(p, h, qmin, slo="interactive"):
    """Winner market mix at each discount in DGRID, and the break-even discount d* at which the
    cheapest configuration that uses spot first beats the cheapest all-on-demand one."""
    x = p[(p.h == h) & (p[f"q__{slo}"] >= qmin)]
    if x.empty:
        return None, np.nan
    n = np.maximum(x[f"n_slo__{slo}"].to_numpy(), 1)
    a = (x.cost_od + x.cost_other).to_numpy() / n
    b = x.cost_spot.to_numpy() / n / (1 - D0)
    c = a[None, :] + b[None, :] * (1 - DGRID[:, None])
    win = x.mix.to_numpy()[np.argmin(c, axis=1)]
    isod = (x.mix == "on-demand").to_numpy()
    if not isod.any():
        return win, -np.inf  # no feasible on-demand fleet: spot wins at any discount
    if isod.all():
        return win, np.inf
    best_od = c[:, isod].min(axis=1)
    best_sp = c[:, ~isod].min(axis=1)
    ok = np.flatnonzero(best_sp < best_od)
    return win, (DGRID[ok[0]] if len(ok) else np.inf)


def advantage(p, h, qmin, disc=D0, slo="interactive"):
    """1 - (cheapest config using spot) / (cheapest all-on-demand), in $ per SLO-meeting request."""
    x = p[(p.h == h) & (p[f"q__{slo}"] >= qmin)]
    if x.empty:
        return np.nan
    c = per_slo(x, disc, slo)
    isod = (x.mix == "on-demand").to_numpy()
    if not isod.any() or isod.all():
        return np.nan
    return 1.0 - c[~isod].min() / c[isod].min()


# ------------------------------------------------------------------ P1: Pareto by market mix
def pareto_steps(x, y):
    """Indices of the (min x, max y) Pareto set, sorted by x."""
    o = np.lexsort((-y, x))
    keep, best = [], -np.inf
    for i in o:
        if y[i] > best + 1e-12:
            keep.append(i)
            best = y[i]
    return np.array(keep, int)


def draw_envelope(ax, x, y, color, xmax, lw=2.0, ls="-", alpha=1.0, z=4, marker=True, mfc=None):
    k = pareto_steps(x, y)
    if not len(k):
        return k
    xs, ys = x[k], y[k]
    ax.step(np.r_[xs, xmax], np.r_[ys, ys[-1]], where="post", color=color, lw=lw, ls=ls, alpha=alpha,
            zorder=z, solid_capstyle="round", solid_joinstyle="round")
    if marker and mfc:
        ax.scatter(xs, ys, s=22, facecolor=mfc, edgecolor=color, lw=1.2, zorder=z + 1)
    elif marker:
        ax.scatter(xs, ys, s=30, color=color, edgecolor="white", lw=1.2, zorder=z + 1)
    return k


def fig_p1(p, out):
    panels = [(0.0, "Failure-free"), (10.0, "h = 10 / instance-day"), (30.0, "h = 30 / instance-day")]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True, sharex=True)
    allx = []
    for h, _ in panels:
        t = p[p.h == h]
        allx.append(cost_at(t, D0) / t.delivered_tokens * 1e6)
    xmin, xmax = np.nanmin(np.concatenate(allx)) * 0.85, np.nanmax(np.concatenate(allx)) * 1.1
    for ax, (h, title) in zip(axs, panels):
        t = p[p.h == h].reset_index(drop=True)
        x = cost_at(t, D0) / t.delivered_tokens.to_numpy() * 1e6
        q = t.q__interactive.to_numpy()
        y = nines(q)
        lo = q < 0.5
        for m in MIX_ORDER:
            s = (t.mix == m).to_numpy()
            ax.scatter(x[s & ~lo], y[s & ~lo], s=9, color=MIX[m], alpha=0.35, lw=0, zorder=2)
            ax.scatter(x[s & lo], np.full((s & lo).sum(), nines(0.5) - 0.03), s=9, marker="v",
                       color=MIX[m], alpha=0.35, lw=0, zorder=2, clip_on=False)
        for m in MIX_ORDER:
            s = np.flatnonzero((t.mix == m).to_numpy() & ~lo)
            if len(s):
                draw_envelope(ax, x[s], y[s], MIX[m], xmax)
        ax.set_xscale("log")
        nines_axis(ax, 0.5, 0.995)
        ax.set_xlim(xmin, xmax)
        ax.set_title(f"{title}  ({len(t)} configs)")
        ax.set_xlabel("$ per million output tokens (log)")
    axs[0].set_ylabel("interactive SLO attainment (nines scale)")
    fig.legend(handles=mix_handles() + [plt.Line2D([], [], color=INK2, lw=2, label="stepped frontier of that mix")],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08), fontsize=7.5)
    header(fig, "Which market mix sits on the cost/quality frontier?",
           "Each dot is one fleet and recovery policy at one load; each stepped line is the cheapest way to reach a given attainment "
           "using only that market mix.", "EXPLORATORY: partial archived sweep")
    footer(fig, f"{ENGINE}; spot discount 0.6. Replicates pooled (ratio of sums). Triangles at the bottom: attainment < 0.5. "
           "Candidate sets differ by panel (partial sweep); config counts include all-on-demand fleets, which reuse their failure-free rows. "
           "Failure-free, spot and mixed fleets of one shape serve identically and differ only in price.", y=-0.11)
    save(fig, out, "p1_pareto_market_mix.png")


# ------------------------------------------------------------------ P2: load frontier
def frontier_table(df):
    d = df[(df.status == "ok") & (df.delivered_tokens > 0)].copy()  # $/token undefined at zero output
    d["load"] = d["axis_frontier.arrival_rate_multiplier"].astype(float)
    d["arm"] = np.where(d["mode"] == "failure_free", "ff", "ev")
    d["mix"] = [mix_of(a, 0) for a in d.aggregated_spot_fraction]
    d["usd_per_mtok"] = d.cost / d.delivered_tokens * 1e6
    d["q"] = d.q__interactive
    return d


def fig_p2(d, out):
    loads = sorted(d.load.unique())
    fig, axs = plt.subplots(1, len(loads), figsize=(11, 3.9), sharey=True)
    for ax, L in zip(axs, loads):
        t = d[d.load == L]
        xmax = t.usd_per_mtok.max() * 1.15
        xmin = t.usd_per_mtok.min() * 0.8
        for m in ("spot", "on-demand"):
            s = t[(t.mix == m) & (t.arm == "ff")]
            lo = s.q < 0.5
            ax.scatter(s.usd_per_mtok[~lo], nines(s.q[~lo]), s=9, color=MIX[m], alpha=0.3, lw=0, zorder=2)
            ax.scatter(s.usd_per_mtok[lo], np.full(lo.sum(), nines(0.5) - 0.03), s=9, marker="v", color=MIX[m],
                       alpha=0.3, lw=0, zorder=2, clip_on=False)
        od = t[(t.mix == "on-demand") & (t.arm == "ff") & (t.q >= 0.5)]
        draw_envelope(ax, od.usd_per_mtok.to_numpy(), nines(od.q), MIX["on-demand"], xmax)
        sp = t[(t.mix == "spot") & (t.arm == "ff") & (t.q >= 0.5)].reset_index(drop=True)
        k = draw_envelope(ax, sp.usd_per_mtok.to_numpy(), nines(sp.q), MIX["spot"], xmax)
        ev = t[(t.mix == "spot") & (t.arm == "ev") & (t.q >= 0.5)].reset_index(drop=True)
        draw_envelope(ax, ev.usd_per_mtok.to_numpy(), nines(ev.q), MIX["spot"], xmax, lw=1.4, alpha=0.9,
                      z=3, mfc="white")
        # arrows: spot frontier members, failure-free -> evictions, where a loss happened
        for i in k:
            r = sp.iloc[i]
            e = t[(t.arm == "ev") & (t.candidate_id == r.candidate_id)]
            if len(e) and e.iloc[0].provider_losses > 0:
                e = e.iloc[0]
                ye = nines(e.q) if e.q >= 0.5 else nines(0.5) - 0.03
                ax.annotate("", xy=(e.usd_per_mtok, ye),
                            xytext=(r.usd_per_mtok, nines(r.q)),
                            arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.7, mutation_scale=7, shrinkA=3, shrinkB=3),
                            zorder=6)
        ax.set_xscale("log")
        ax.set_xlim(xmin, xmax)
        nines_axis(ax, 0.5, 0.999)
        ax.set_title(f"Offered load {L:g}x the recorded rate")
        ax.set_xlabel("$ per million output tokens (log)")
    axs[0].set_ylabel("interactive SLO attainment (nines scale)")
    h = [plt.Line2D([], [], color=MIX["on-demand"], lw=2, marker="o", mec="white", label="on-demand frontier"),
         plt.Line2D([], [], color=MIX["spot"], lw=2, marker="o", mec="white", label="spot frontier, failure-free"),
         plt.Line2D([], [], color=MIX["spot"], lw=1.4, marker="o", mfc="white", label="spot frontier, h = 10"),
         plt.Line2D([], [], color=INK2, lw=0.7, marker=r"$\rightarrow$", ms=8, ls="", label="same fleet, shifted by losses")]
    axs[0].legend(handles=h, loc="upper left", fontsize=7)
    header(fig, "Load frontier: how far do evictions push the spot frontier toward on-demand?",
           "Fixed fleets (explicit replica grid) at three offered loads; on-demand fleets are unaffected by evictions.",
           "EXPLORATORY: 1 replicate, 3 h window")
    footer(fig, f"{ENGINE}; spot discount 0.6; fitted regime_compound_k2 at h = 10 / instance-day. Only 36 of 93 eviction runs saw a loss; "
           "arrows are drawn only where one did. Triangles: attainment < 0.5 (not on any frontier).")
    save(fig, out, "p2_load_frontier.png")


# ------------------------------------------------------------------ P3: phase diagram hazard x discount
def fig_p3(p, boots, out):
    qs = (0.90, 0.95, 0.99)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for ax, q in zip(axs, qs):
        dstar = []
        for j, h in enumerate(HAZ):
            win, ds = winner_by_discount(p, h, q)
            dstar.append(ds)
            if win is None:
                ax.add_patch(plt.Rectangle((j - 0.5, 0), 1, 0.95, fc="white", ec=GRID, hatch="////", lw=0))
                continue
            # contiguous runs of one winner along the discount axis
            start = 0
            for i in range(1, len(DGRID) + 1):
                if i == len(DGRID) or win[i] != win[start]:
                    lo = DGRID[start] - 0.0025
                    hi = (DGRID[i] if i < len(DGRID) else 0.95) - 0.0025
                    ax.add_patch(plt.Rectangle((j - 0.5, max(lo, 0)), 1, hi - max(lo, 0), fc=tint(MIX[win[start]], 0.28),
                                               ec="white", lw=1.0, zorder=1))
                    start = i
        # bootstrap band of the break-even discount
        bd = np.array([[winner_by_discount(b, h, q)[1] for h in HAZ] for b in boots])
        bd = np.where(np.isfinite(bd), bd, np.nan)
        lo, hi = np.nanpercentile(bd, 5, axis=0), np.nanpercentile(bd, 95, axis=0)
        xs = np.arange(len(HAZ))
        ds = np.array(dstar, float)
        for j in xs:
            if np.isfinite(ds[j]):
                if np.isfinite(lo[j]) and hi[j] - lo[j] > 0.002:
                    ax.add_patch(plt.Rectangle((j - 0.4, lo[j]), 0.8, hi[j] - lo[j], fc=INK, alpha=0.13, lw=0, zorder=2))
                ax.plot([j - 0.4, j + 0.4], [ds[j]] * 2, color=INK, lw=1.8, zorder=3, solid_capstyle="round")
                if ds[j] > 0.005:
                    ax.text(j, ds[j] + 0.015, f"{ds[j]:.2f}", ha="center", va="bottom", fontsize=7, color=INK, zorder=4)
            elif ds[j] < 0:
                ax.text(j, 0.03, "no on-demand\nfleet feasible", ha="center", fontsize=6.5, color=INK2)
            else:
                ax.text(j, 0.9, "on-demand wins\nat any discount", ha="center", va="top", fontsize=6.5, color=INK2)
        ax.axhline(D0, color=INK2, lw=0.7, zorder=2)
        ax.set_xlim(-0.5, len(HAZ) - 0.5)
        ax.set_ylim(0, 0.95)
        ax.set_xticks(xs, [HLAB[h] for h in HAZ])
        ax.grid(False)
        ax.set_title(f"q_min = {q:.2f}")
        ax.set_xlabel("eviction hazard (per instance-day)")
    axs[-1].text(len(HAZ) - 0.55, D0 + 0.012, "billed discount (0.6)", ha="right", fontsize=6.5, color=INK2)
    axs[0].set_ylabel("spot discount vs on-demand price")
    h = [plt.Rectangle((0, 0), 1, 1, fc=tint(MIX[m], 0.28), label=f"cheapest feasible is {m}") for m in MIX_ORDER]
    h += [plt.Line2D([], [], color=INK, lw=1.8, label="break-even discount (grey: 5-95% replicate band)")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1), fontsize=7.5)
    header(fig, "Where does on-demand win? Cheapest feasible market mix over hazard and spot discount",
           "Below the black mark the cheapest fleet meeting q_min is all-on-demand; above it, a fleet using spot is cheaper. "
           "Interactive SLO, $ per SLO-meeting request.", "EXPLORATORY: partial archived sweep")
    footer(fig, f"{ENGINE}. The discount axis is re-billed exactly from the runs' per-market bills (prices do not feed back into the "
           f"simulated dynamics). Hazard is a 4-point grid; columns are cells, not interpolated. Bands: {len(boots)} replicate bootstraps; "
           "hazard cells with 1 replicate per candidate have no width. Candidate sets differ by hazard.", y=-0.13)
    save(fig, out, "p3_phase_discount_hazard.png")


# ------------------------------------------------------------------ P4: phase diagram hazard x q_min
def fig_p4(p, boots, out):
    """Break-even spot discount over hazard x q_min: how deep must the discount be for spot to win?"""
    qgrid = 1 - np.logspace(np.log10(0.2), np.log10(0.004), 60)  # 0.80 .. 0.996
    ycent = nines(qgrid)
    edges = np.r_[ycent[0] - (ycent[1] - ycent[0]) / 2, (ycent[1:] + ycent[:-1]) / 2, ycent[-1] + (ycent[-1] - ycent[-2]) / 2]
    D = np.array([[winner_by_discount(p, h, q)[1] for h in HAZ] for q in qgrid])
    nofeas = np.isinf(D) & (D < 0)  # no on-demand fleet feasible: spot wins at any discount
    Dp = np.where(np.isinf(D) & (D > 0), 1.0, np.where(np.isfinite(D), D, np.nan))
    ramp = LinearSegmentedColormap.from_list("blue", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    xs = np.arange(len(HAZ) + 1) - 0.5
    m = ax.pcolormesh(xs, edges, np.ma.masked_invalid(Dp), cmap=ramp, vmin=0, vmax=0.8, shading="flat")
    # vmax 0.8: cells where on-demand wins at any discount (break-even = inf) take the darkest step
    for j in range(len(HAZ)):
        for i in np.flatnonzero(nofeas[:, j]):
            ax.add_patch(plt.Rectangle((j - 0.5, edges[i]), 1, edges[i + 1] - edges[i], fc="white", ec=GRID,
                                       hatch="////", lw=0))
    for j in range(1, len(HAZ)):
        ax.axvline(j - 0.5, color="white", lw=3)
    # where on-demand wins at the billed discount: cells with d* > billed discount
    for j in range(len(HAZ)):
        od_wins = D[:, j] > D0  # includes +inf
        for i in np.flatnonzero(od_wins):
            ax.add_patch(plt.Rectangle((j - 0.5, edges[i]), 1, edges[i + 1] - edges[i], fc="none", ec=MIX["on-demand"],
                                       hatch="xxx", lw=0, alpha=0.9))
    bD = {q: np.array([[winner_by_discount(b, h, q)[1] for h in HAZ] for b in boots]) for q in (0.90, 0.95, 0.99)}
    for q in (0.90, 0.95, 0.99):
        for j, h in enumerate(HAZ):
            d = winner_by_discount(p, h, q)[1]
            if not np.isfinite(d):
                continue
            b = bD[q][:, j]
            b = b[np.isfinite(b)]
            lo, hi = (np.percentile(b, 5), np.percentile(b, 95)) if len(b) else (d, d)
            txt = f"{d:.2f}" if hi - lo < 0.01 else f"{d:.2f} [{lo:.2f}-{hi:.2f}]"
            ax.text(j, nines(q), txt, ha="center", va="center", fontsize=6.8, color=INK,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85), zorder=5)
    ax.set_xticks(range(len(HAZ)), [HLAB[h] for h in HAZ])
    ax.set_xlim(-0.5, len(HAZ) - 0.5)
    nines_axis(ax, 0.8, 0.995)
    ax.set_ylim(edges[0], edges[-1])
    ax.grid(False)
    ax.set_xlabel("eviction hazard (per instance-day)")
    ax.set_ylabel("required attainment q_min (nines scale)")
    cb = fig.colorbar(m, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label("break-even spot discount", color=INK2, fontsize=7.5)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7)
    cb.ax.axhline(D0, color=INK, lw=1.2)
    h = [plt.Rectangle((0, 0), 1, 1, fc="white", ec=MIX["on-demand"], hatch="xxx", lw=0,
                       label=f"on-demand wins at the billed discount ({D0:g})"),
         plt.Rectangle((0, 0), 1, 1, fc="white", ec=GRID, hatch="////", lw=0, label="no on-demand fleet feasible")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, -0.13), ncol=2, fontsize=7)
    header(fig, "How deep must the spot discount be before spot beats on-demand?",
           "Smallest discount at which a spot-using fleet is the cheapest meeting q_min (labels: value [5-95% replicate band]).",
           "EXPLORATORY: partial archived sweep")
    footer(fig, f"{ENGINE}; interactive SLO; $ per SLO-meeting request; re-billed per market. A break-even of 0 means spot wins at "
           "any discount (same shape, same service). Candidate sets differ by hazard; " f"{len(boots)} replicate bootstraps.", y=-0.16)
    save(fig, out, "p4_phase_qmin_hazard.png")


# ------------------------------------------------------------------ P5: cost of nines
def fig_p5(p, out):
    qgrid = 1 - np.logspace(np.log10(0.2), np.log10(0.002), 120)
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.4), sharey=True)
    ref = None
    for ax, h in zip(axs, HAZ):
        t = p[p.h == h]
        c = per_slo(t)
        q = t.q__interactive.to_numpy()
        isod = (t.mix == "on-demand").to_numpy()
        for name, mask, col in (("any market", np.ones(len(t), bool), MIX["spot"]), ("on-demand only", isod, MIX["on-demand"])):
            ys = np.array([c[mask & (q >= qq)].min() if (mask & (q >= qq)).any() else np.nan for qq in qgrid])
            if ref is None and name == "any market":
                ref = ys[np.argmin(np.abs(qgrid - 0.9))]
            ax.step(nines(qgrid), ys / ref, where="post", color=col, lw=2, label=name)
            ia, ib = np.argmin(np.abs(qgrid - 0.9)), np.argmin(np.abs(qgrid - 0.99))
            if np.isfinite(ys[ia]) and np.isfinite(ys[ib]):
                k = 0 if name == "any market" else 1
                ax.plot([0.04, 0.10], [0.43 - 0.065 * k] * 2, color=col, lw=2, transform=ax.transAxes)
                ax.text(0.12, 0.43 - 0.065 * k, f"x{ys[ib] / ys[ia]:.2f}", transform=ax.transAxes, va="center",
                        fontsize=7, color=INK)
        ax.text(0.04, 0.495, "0.90 to 0.99:", transform=ax.transAxes, fontsize=6.8, color=INK2, va="center")
        ax.set_yscale("log")
        ax.set_xticks(nines([0.9, 0.99]), ["0.9", "0.99"])
        ax.set_xlim(nines(0.8) - 0.03, nines(0.998))
        ax.set_yticks([1, 1.5, 2, 3, 4, 5])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title("Failure-free" if h == 0 else f"h = {h:g} / instance-day")
        ax.set_xlabel("required attainment (nines)")
        ax.axvline(nines(0.99), color=GRID, lw=0.8, zorder=0)
    axs[0].set_ylabel("cheapest $ per SLO-meeting request\n(1x = failure-free, any market, q_min 0.9)")
    axs[0].legend(loc="upper left", fontsize=7)
    header(fig, "The cost of reliability: what does each extra nine of attainment cost?",
           "Cheapest feasible fleet as the required attainment rises; labels give the cost multiplier for one extra nine (0.90 to 0.99).",
           "EXPLORATORY: partial archived sweep", y=0.98)
    footer(fig, f"{ENGINE}; discount 0.6; interactive SLO. Staircase because the candidate set is finite. "
           "Candidate sets differ by hazard.", y=-0.06)
    save(fig, out, "p5_cost_of_nines.png")


# ------------------------------------------------------------------ P6: regret
def fig_p6(p, out):
    qs = (0.90, 0.95, 0.99)
    rows = []
    for h in HAZ[1:]:
        at_h = p[p.h == h].set_index("candidate_id")
        ff = p[(p.h == 0) & p.candidate_id.isin(at_h.index)]
        for q in qs:
            f = ff[ff.q__interactive >= q]
            a = at_h[at_h.q__interactive >= q]
            if f.empty or a.empty:
                continue
            ag = f.iloc[np.argmin(per_slo(f))].candidate_id
            r_ag = at_h.loc[[ag]]
            c_aw = per_slo(a).min()
            rows.append({"h": h, "q": q, "c_aw": c_aw, "c_ag": per_slo(r_ag)[0], "q_ag": r_ag.q__interactive.iloc[0],
                         "ag_feasible": r_ag.q__interactive.iloc[0] >= q,
                         "mix_ag": r_ag.mix.iloc[0], "mix_aw": a.iloc[np.argmin(per_slo(a))].mix})
    r = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ylab = []
    for i, x in enumerate(r.itertuples()):
        y = len(r) - 1 - i
        ylab.append((y, f"h = {x.h:g}, q_min = {x.q:.2f}"))
        rel = x.c_ag / x.c_aw
        ax.plot([1, rel], [y, y], color=AXIS, lw=2, zorder=1, solid_capstyle="round")
        ax.scatter([1], [y], s=52, marker="D", color=MIX[x.mix_aw], edgecolor=INK, lw=0.9, zorder=4)
        ax.scatter([rel], [y], s=46, facecolor=MIX[x.mix_ag] if x.ag_feasible else "white",
                   edgecolor=MIX[x.mix_ag], lw=1.6, zorder=3)
        note = f"{rel - 1:+.0%}" + ("" if x.ag_feasible else f", misses SLO (q = {x.q_ag:.3f})")
        ax.text(max(rel, 1) + 0.015, y, note, va="center", fontsize=7, color=INK2)
    ax.set_yticks([a for a, _ in ylab], [b for _, b in ylab])
    ax.axvline(1, color=INK2, lw=0.8)
    ax.set_xlabel("$ per SLO-meeting request, relative to the failure-aware choice")
    rel = r.c_ag / r.c_aw
    ax.set_xlim(min(0.9, rel.min() - 0.05), max(1.15, rel.max() + 0.35))
    ax.grid(axis="y", visible=False)
    h = [plt.Line2D([], [], marker="D", ls="", color=INK2, mec=INK, ms=6, label="failure-aware choice (=1)"),
         plt.Line2D([], [], marker="o", ls="", color=INK2, ms=7, label="failure-agnostic choice, still feasible"),
         plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=7, label="failure-agnostic choice, misses q_min")]
    h += mix_handles(("spot", "mixed", "on-demand"))
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7)
    header(fig, "Regret: what does choosing the fleet without modelling evictions cost?",
           "Failure-agnostic = cheapest fleet meeting q_min in failure-free runs, then evaluated under evictions.",
           "EXPLORATORY", y=0.93)
    footer(fig, f"{ENGINE}; discount 0.6; interactive SLO. Both choices restricted to fleets with runs at that hazard (matched). "
           "Pooled replicates: the registered F2 protocol selects on the selection split and scores on held-out runs.", y=-0.03)
    save(fig, out, "p6_regret.png")


# ------------------------------------------------------------------ P7: recovery policies
def fig_p7(p, out):
    """Paired policy deltas vs drain@notice (the fixed policy at every hazard) for the same active fleet."""
    base = "drain@notice"
    pols = ["drain@kill", "replay@kill", "replay@notice", "OPF"]
    hz = (3.0, 10.0, 30.0)
    t = p[p.h.isin(hz) & (p.mix != "on-demand")].copy()
    t["act_key"] = t.fleet + "|" + t.aggregated_spot_fraction.round(4).astype(str)
    t["c"] = per_slo(t)
    rows = []
    for (h, k), g in t.groupby(["h", "act_key"]):
        b = g[g.pol == base]
        if b.empty:
            continue
        b = b.iloc[0]
        for r in g[g.pol != base].itertuples():
            rows.append({"h": h, "pol": r.pol, "dq": (r.q__interactive - b.q__interactive) * 100, "dc": (r.c / b.c - 1) * 100})
    r = pd.DataFrame(rows)
    hc = {3.0: SEQ[250], 10.0: SEQ[400], 30.0: SEQ[600]}
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    rng = np.random.default_rng(3)
    yt, yl, slots = [], [], []
    y = 0.0
    for pol in pols[::-1]:
        hs = [h for h in hz if ((r.pol == pol) & (r.h == h)).any()]
        ys = y + (np.arange(len(hs)) - (len(hs) - 1) / 2) * 0.28
        slots += [(pol, h, yy) for h, yy in zip(hs, ys)]
        yt.append(y)
        yl.append(pol)
        y += 1.0
    for ax, col, lab in zip(axs, ("dq", "dc"), ("change in interactive attainment (percentage points)",
                                                 "change in $ per SLO-meeting request (%)")):
        for pol, h, yy in slots:
            v = r[(r.pol == pol) & (r.h == h)][col].to_numpy()
            ax.scatter(v, yy + rng.uniform(-0.06, 0.06, len(v)), s=7, color=hc[h], alpha=0.45, lw=0, zorder=2)
            ax.plot(np.percentile(v, [25, 75]), [yy, yy], color=INK, lw=1.4, zorder=3, solid_capstyle="round")
            ax.scatter([np.median(v)], [yy], s=34, color=hc[h], edgecolor=INK, lw=0.9, zorder=4)
            if col == "dc":
                ax.text(1.01, yy, f"n = {len(v)}", transform=ax.get_yaxis_transform(), fontsize=6.5, color=INK2,
                        ha="left", va="center")
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(yt, yl)
    axs[1].set_xlim(-40, 40)
    n_out = int((r.dc.abs() > 40).sum())
    if n_out:
        axs[1].text(0.99, 0.99, f"{n_out} pair(s) beyond +-40% not shown", transform=axs[1].transAxes, fontsize=6.5,
                    color=INK2, ha="right", va="top")
    h = [plt.Line2D([], [], marker="o", ls="", color=hc[h], mec=INK, ms=6, label=f"h = {h:g}, median") for h in hz]
    h.append(plt.Line2D([], [], color=INK, lw=1.4, label="interquartile range"))
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12), fontsize=7.5)
    header(fig, "Recovery policies, paired: the same active fleet at the same hazard, relative to drain at the notice",
           "Faint dots: one fleet with spot capacity each. Right of zero is better attainment (left) or higher cost (right).",
           "EXPLORATORY: partial archived sweep")
    footer(fig, f"{ENGINE}; discount 0.6; hazards per instance-day. drain@kill and replay ran only at the headline hazard (10) in this "
           "sweep. OPF rows include their standby instance, so they mix its cost into the policy effect.", y=-0.17)
    save(fig, out, "p7_recovery.png")


# ------------------------------------------------------------------ P8: P/D (synthetic)
def fig_p8(out):
    hz = np.linspace(0, 40, 160)
    ratio = np.logspace(np.log10(2), np.log10(200), 160)  # input:output token ratio
    H, R = np.meshgrid(hz, ratio)
    # invented smooth boundaries, layout only
    b1 = 4 + 10 * np.log10(R / 2)  # below: all spot
    b2 = 14 + 14 * np.log10(R / 2)  # above: all on-demand
    Z = np.where(H < b1, 0, np.where(H < b2, 1, 2))
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    cols = [tint(MIX["spot"], 0.28), tint(MIX["mixed"], 0.28), tint(MIX["on-demand"], 0.28)]
    from matplotlib.colors import ListedColormap
    ax.pcolormesh(H, R, Z, cmap=ListedColormap(cols), shading="auto", vmin=-0.5, vmax=2.5, rasterized=True)
    for b in (b1, b2):
        ax.plot(b[:, 0], ratio, color=INK, lw=1.6)
    ax.set_yscale("log")
    ax.set_xlim(0, 40)
    ax.set_ylim(2, 200)
    ax.grid(False)
    ax.text(2, 120, "all spot", fontsize=8.5, color=INK)
    ax.text(24, 30, "spot prefill +\non-demand decode", fontsize=8.5, color=INK, ha="center")
    ax.text(35, 3, "all on-demand", fontsize=8.5, color=INK, ha="right")
    ax.set_xlabel("eviction hazard (per instance-day)")
    ax.set_ylabel("input : output tokens per request (log)")
    ax.text(0.5, 0.5, "SYNTHETIC\nlayout only", transform=ax.transAxes, ha="center", va="center", fontsize=30,
            color="#b3261e", alpha=0.18, rotation=20, fontweight="bold")
    header(fig, "P/D disaggregation: when does spot prefill + on-demand decode win?",
           "Cheapest feasible P/D deployment's market split per role, over hazard and workload shape.",
           "SYNTHETIC: layout only", y=0.93)
    footer(fig, "Invented boundaries. No P/D market-split sweep exists yet; see docs/design/figures-headline.md for the grid it needs.", y=-0.03)
    save(fig, out, "p8_pd_phase_synthetic.png")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f1f2-runs", required=True)
    ap.add_argument("--f1f2-plan", required=True)
    ap.add_argument("--frontier-runs", required=True)
    ap.add_argument("--frontier-plan", required=True)
    ap.add_argument("--cache", required=True, help="scratch dir for cached ledgers (outside the repo)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    style()
    out, cache = Path(a.out), Path(a.cache)
    only = set(a.only.split(",")) if a.only else None
    want = lambda k: only is None or k in only  # noqa: E731

    sp = cache / "f1f2_split.parquet"
    if sp.exists():
        f = pd.read_parquet(sp)
    else:
        f = market_split(prep_f1f2(load_ledger(a.f1f2_runs, a.f1f2_plan, cache, "f1f2_ledger")))
        f.to_parquet(sp)
    p = pool(f)
    boots = list(bootstrap_pools(f, a.boot)) if (want("p3") or want("p4")) else []
    if want("p1"):
        fig_p1(p, out)
    if want("p2"):
        fig_p2(frontier_table(load_ledger(a.frontier_runs, a.frontier_plan, cache, "frontier_ledger")), out)
    if want("p3"):
        fig_p3(p, boots, out)
    if want("p4"):
        fig_p4(p, boots, out)
    if want("p5"):
        fig_p5(p, out)
    if want("p6"):
        fig_p6(p, out)
    if want("p7"):
        fig_p7(p, out)
    if want("p8"):
        fig_p8(out)


if __name__ == "__main__":
    main()
