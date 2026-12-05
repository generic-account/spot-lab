"""Report figures F1–F7 (arch §3). Each ``fN(ctx, out_dir)`` writes ``fN_<name>.{pdf,png}`` and a
provenance sidecar ``fN_<name>.json`` and returns the provenance dict. A panel whose inputs are
missing is drawn as an explicit "insufficient data" panel and marked so in the sidecar.
"""
from __future__ import annotations

import math
import textwrap
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter

from . import compute as C
from . import style as S
from .context import Context, write_sidecar
from .. import pareto as P

plt = S.plt


def _ok(note: str = "", **kw) -> dict:
    return {"status": "ok", "note": note, **kw}


def _partial(note: str, **kw) -> dict:
    return {"status": "partial", "note": note, **kw}


def _none(note: str) -> dict:
    return {"status": "insufficient", "note": note}


def _finish(ctx: Context, fig, out_dir: Path, name: str, title: str, panels: dict, extra: dict = None,
            *, tables=None) -> dict:
    variants = sorted(ctx.df.get("variant", pd.Series(dtype=str)).dropna().unique())
    variant_label = variants[0] if len(variants) == 1 else ""
    if variant_label:
        fig.suptitle("Static FP8 sensitivity" if variant_label == "fp8" else variant_label, fontsize=8)
    if name.startswith(("f1_", "f2_", "f3_", "f4_", "f6_", "f7_")):
        fig.text(0.99, 0.01, "Simulated costs · vLLM 0.32-class", ha="right", fontsize=6)
    definitions = ctx.slo_definitions()
    if len(definitions) == 1:
        a, b, tpot, gap = definitions[0]
        caption = f"{ctx.slo} · TTFT ≤ {a:g} s + {b:g} s × input tokens · TPOT ≤ {tpot:g} s · max gap ≤ {gap:g} s"
        fig.text(0.01, -0.02, caption, fontsize=6)
    elif definitions:
        fig.text(0.01, -0.02, f"SLO {ctx.slo} · thresholds vary by run (see provenance)", fontsize=6)
    files = S.save(fig, out_dir, name)
    csv = f"{name}.csv"
    frames = [data.assign(panel=panel) for panel, data in (tables or {}).items() if not data.empty]
    (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["panel"])).to_csv(
        out_dir / csv, index=False
    )
    prov = ctx.provenance(name.split("_")[0].upper(), title, panels, dict(extra or {}, variant=variant_label or "default", files=[*files, csv, f"{name}.json"]))
    write_sidecar(out_dir, name, prov)
    return prov


def _slo_unit(ctx: Context) -> str:
    return f"USD per SLO-satisfying unit (L = {ctx.slo}, vLLM 0.32-class)"


def _err(ax, x, y, lo, hi, **kw):
    y = np.asarray(y, float)
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    yerr = np.vstack([np.where(np.isfinite(lo), y - lo, 0), np.where(np.isfinite(hi), hi - y, 0)])
    yerr = np.clip(yerr, 0, None)
    return ax.errorbar(x, y, yerr=yerr, **kw)


# ============================================================================== F1
def _env_point_record(r: pd.Series) -> dict:
    return {
        "cell": str(r["cell"]),
        "hazard": float(r["hazard"]) if pd.notna(r.get("hazard")) else None,
        "spot_class": str(r["spot_class"]),
        "standby_n": int(r["standby_n"]),
        "policy_label": str(r["policy_label"]),
        "envelope_family": str(r["envelope_family"]),
        "chosen": str(r["chosen"]) if pd.notna(r.get("chosen")) else None,  # the tied set (';'-joined)
        "n_tied": int(r["n_tied"]) if pd.notna(r.get("n_tied")) else None,
        "chosen_members": str(r["chosen_members"]) if pd.notna(r.get("chosen_members")) else "",
        "J_min": float(r["J_min"]) if pd.notna(r.get("J_min")) else None,
        "J_max": float(r["J_max"]) if pd.notna(r.get("J_max")) else None,
        "vs_all_on_demand_min": float(r["vs_all_on_demand_min"]) if pd.notna(r.get("vs_all_on_demand_min")) else None,
        "vs_all_on_demand_max": float(r["vs_all_on_demand_max"]) if pd.notna(r.get("vs_all_on_demand_max")) else None,
        "evidence": str(r["evidence"]) if pd.notna(r.get("evidence")) else None,
        "J_sel": float(r["J_sel"]) if pd.notna(r.get("J_sel")) else None,
        "J": float(r["J"]) if pd.notna(r.get("J")) else None,
        "J_lo": float(r["J_lo"]) if pd.notna(r.get("J_lo")) else None,
        "J_hi": float(r["J_hi"]) if pd.notna(r.get("J_hi")) else None,
        "Q": float(r["Q"]) if pd.notna(r.get("Q")) else None,
        "Q_min": float(r["Q_min"]) if pd.notna(r.get("Q_min")) else None,
        "Q_max": float(r["Q_max"]) if pd.notna(r.get("Q_max")) else None,
        "J_gross": float(r["J_gross"]) if pd.notna(r.get("J_gross")) else None,
        "n_heldout": int(r["n_heldout"]),
        "usable": bool(r["usable"]) if pd.notna(r.get("usable")) else False,
    }


def f1(ctx: Context, out_dir: Path, *, data: pd.DataFrame = None) -> dict:
    ctx = ctx.with_data(data)
    title = "F1 Break-even map: cost per SLO-satisfying unit vs per-instance hazard"
    env = C.f1_envelope(ctx)
    seeds = C.f1_envelope_seeds(ctx)
    base_extra = {
        "estimator": "f1_envelope",
        "envelope_rule": "selection_chosen_heldout_evaluated",
        "selection_split": "selection",
        "evaluation_split": "heldout",
        "split_used": "selection -> heldout",
        "seeds": seeds,
        "curve": (
            "f1_envelope (search-v3 §3.12): argmin J s.t. Q ≥ q_min on selection reps, "
            "evaluated on held-out reps per (cell, spot_class, standby_n, policy_label); "
            "all-on-demand reference via the same rule on failure-free spot-free candidates"
        ),
    }
    lh = env[(env["mode"] == "long_horizon") & env["hazard"].notna() & (env["hazard"] > 0)] if len(env) else pd.DataFrame()
    # A point is plotted when its held-out value is defined: J for a single chosen candidate, the
    # J_min–J_max range for a tied set (owner decision: ties are reported as sets).
    lh_plot = (lh[lh["feasible"] & (np.isfinite(lh["J"].astype(float)) | np.isfinite(lh["J_min"].astype(float)))]
               if len(lh) else pd.DataFrame())
    od_all = env[(env["mode"] == "failure_free") & (env["policy_label"] == "all_on_demand")] if len(env) else pd.DataFrame()
    plot_tables = {}
    if not len(lh_plot):
        fig, ax = plt.subplots(figsize=(S.COL_W * 1.3, 2.6))
        if not len(lh):
            msg = "no long-horizon envelope points"
            if len(od_all):
                msg += f"; {len(od_all)} failure-free all-on-demand envelope(s) only"
        elif not lh["feasible"].any():
            msg = f"no feasible envelope point on selection reps (Q ≥ {ctx.q_min:g})"
        else:
            msg = "selected fleets have no finite held-out cost per SLO unit"
        S.insufficient(ax, msg, "(a) cost vs hazard")
        return _finish(ctx, fig, out_dir, "f1_breakeven", title, {"a": _none(msg)}, base_extra)

    pal = S.Palette(sorted(set(lh_plot["envelope_family"].dropna())))
    slices = list(lh_plot.groupby("slice").size().sort_values(ascending=False).index[:4])
    slabels = C.slice_labels(ctx, slices)
    ncol = len(slices)
    fig, axs = plt.subplots(2, ncol, figsize=(min(S.FULL_W, 2.6 * ncol + 1.2), 4.2), sharex="col", squeeze=False,
                            gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.1, "wspace": 0.32})
    panels = {}
    o_max = max(ctx.ttft_overheads or [0.0])
    oc = (f"J@ttft+{o_max:g}s", f"Q@ttft+{o_max:g}s") if o_max > 0 else None
    overhead_drawn = False
    for j, sl in enumerate(slices):
        ax, axq = axs[0, j], axs[1, j]
        sp_all = lh[lh["slice"] == sl]
        sp = lh_plot[lh_plot["slice"] == sl].copy()
        if not len(sp):
            S.insufficient(ax, "no feasible held-out envelope points in this slice")
            axq.set_visible(False)
            panels[f"slice{j}"] = _none("no feasible held-out envelope points")
            continue
        hmin, hmax = float(sp["hazard"].min()), float(sp["hazard"].max())
        notes = []
        ys = [float(v) for v in sp["J"] if pd.notna(v) and math.isfinite(v)]
        for col in ("J_lo", "J_hi", "J_gross", "J_min", "J_max"):
            ys += [float(v) for v in sp[col] if pd.notna(v) and math.isfinite(v)]
        qv = [float(v) for col in ("Q_min", "Q_max") for v in sp[col] if np.isfinite(v)] + [ctx.q_min]
        plotted_pts = []
        for fam, g in sp.groupby("envelope_family", sort=True):
            st = pal.style(fam)
            g = g.sort_values(["hazard", "cell"])
            ax.plot(g["hazard"], g["J"], color=st["color"], linestyle=st["linestyle"], marker=None, lw=1.4,
                    label=fam, zorder=2)
            gg = g[g["J_gross"].notna() & g["J"].notna()]
            if len(gg):
                ax.fill_between(gg["hazard"], gg["J"], gg["J_gross"], color=st["color"], alpha=0.2, lw=0, zorder=1)
            for _, r in g.iterrows():
                filled = bool(r["usable"]) if pd.notna(r.get("usable")) else False
                if pd.notna(r.get("J")) and math.isfinite(float(r["J"])):
                    _err(ax, [r["hazard"]], [r["J"]], [r["J_lo"]], [r["J_hi"]], fmt="o",
                         color=st["color"], mfc=st["color"] if filled else "white", mec=st["color"],
                         ms=4.5, lw=0.8, zorder=3)
                else:  # tied set: min–max over its members, no single point
                    ax.vlines([r["hazard"]], [r["J_min"]], [r["J_max"]], color=st["color"], lw=2.2, zorder=3)
                    ax.plot([r["hazard"]] * 2, [r["J_min"], r["J_max"]], "_", color=st["color"], ms=7, zorder=3)
                    if np.isfinite(r["Q_min"]) and np.isfinite(r["Q_max"]):
                        axq.vlines(r["hazard"], r["Q_min"], r["Q_max"], color=st["color"], lw=1.5)
                        axq.plot([r["hazard"]] * 2, [r["Q_min"], r["Q_max"]], "_", color=st["color"], ms=5)
                plotted_pts.append(_env_point_record(r))
            axq.plot(g["hazard"], g["Q"], color=st["color"], linestyle=st["linestyle"], marker="o", ms=3, lw=1.0)
            if oc and oc[0] in g and g[oc[0]].notna().any():
                # TTFT-overhead sensitivity: same selection-chosen candidates, SLO re-checked on held-out with ttft + o
                ax.plot(g["hazard"], g[oc[0]], color=st["color"], ls=":", lw=0.9, marker="_", ms=6, zorder=2)
                axq.plot(g["hazard"], g[oc[1]], color=st["color"], ls=":", lw=0.9, marker="_", ms=6)
                ys += [float(v) for v in g[oc[0]] if pd.notna(v) and math.isfinite(v)]
                qv += [float(v) for v in g[oc[1]] if pd.notna(v) and math.isfinite(v)]
                overhead_drawn = True

        ff_cells = set(sp_all["ff_cell"].dropna().astype(str))
        od_cand = od_all[od_all["cell"].astype(str).isin(ff_cells)] if ff_cells and len(od_all) else od_all.iloc[:0]
        if not len(od_cand) and len(od_all):
            od_cand = od_all[od_all["slice"] == sl]
        od_feas = od_cand[od_cand["feasible"] & np.isfinite(od_cand["J_min"]) & np.isfinite(od_cand["J_max"])] if len(od_cand) else od_cand

        ylo, yhi = np.nanmin(ys), np.nanmax(ys)
        pad = 0.08 * (yhi - ylo if yhi > ylo else abs(yhi) * 0.2 + 1e-12)
        ylo, yhi = ylo - pad, yhi + pad
        plot_tables[f"slice{j}"] = sp
        od_info, od_all_info = None, []
        # Break-even ratios come from E.f1_envelope, each against its own failure-free cell's
        # reference (vs_all_on_demand_min/max; never another cell's).
        if len(od_feas):
            refs = od_feas.sort_values(["J_sel", "cell"])
            od_all_info = [_env_point_record(x) for _, x in refs.iterrows()]
            od_info = od_all_info[0]
            plot_tables[f"slice{j}_reference"] = refs
            if len(refs) > 1:
                notes.append(f"{len(refs)} all-on-demand references (one per failure-free cell); ratios use each point's own")
            for i, (_, ref) in enumerate(refs.iterrows()):
                lo, hi = ref["J_min"], ref["J_max"]
                label = "all on-demand (failure-free)" if i == 0 else None
                if lo > 1.5 * yhi:
                    value = f"{lo:.4g}–{hi:.4g}" if ref["n_tied"] > 1 else f"{lo:.4g}"
                    ax.annotate(f"all on-demand: {value} ↑", xy=(0.97, 0.97 - 0.07 * i),
                                xycoords="axes fraction", ha="right", va="top", fontsize=6, color=S.INK_2)
                    notes.append(f"all-on-demand J {value} is off-scale (annotated)")
                    continue
                if ref["n_tied"] > 1:
                    ax.axhspan(lo, hi, color=S.NEUTRAL, alpha=0.20, lw=0, zorder=1, label=label)
                    for endpoint in sorted({lo, hi}):
                        ax.axhline(endpoint, color=S.NEUTRAL, lw=0.8, ls=":", zorder=1)
                else:
                    ax.axhline(ref["J"], color=S.NEUTRAL, lw=1.0, ls=":" if i else "--", zorder=1, label=label)
                    if np.isfinite(ref["J_lo"]) and np.isfinite(ref["J_hi"]):
                        lo, hi = ref["J_lo"], ref["J_hi"]
                        ax.axhspan(lo, hi, color=S.NEUTRAL, alpha=0.10, lw=0, zorder=0)
                yhi, ylo = max(yhi, hi + pad), min(ylo, lo - pad)
        elif len(od_cand) and not od_cand["feasible"].any():
            notes.append(f"no all-on-demand candidate satisfied Q ≥ {ctx.q_min:g} on selection reps")
        elif len(od_cand):
            notes.append("all-on-demand envelope has no held-out replications")
        else:
            notes.append("no all-on-demand candidate in the ledger")

        ax.set_ylim(ylo, yhi)
        ax.set_xscale("log")
        ax.set_xlim(hmin / 1.6, hmax * 1.6)
        axq.axhline(ctx.q_min, color=S.NEUTRAL, lw=0.8, ls=":")
        uh = sorted(float(v) for v in sp["hazard"].unique())
        if len(uh) <= 6:
            ticks = uh
        else:
            decades = [10.0 ** e for e in range(int(math.floor(math.log10(hmin))), int(math.ceil(math.log10(hmax))) + 1)]
            ticks = [t for t in decades if hmin / 1.01 <= t <= hmax * 1.6] or [hmin]
        for a in (ax, axq):
            a.xaxis.set_minor_formatter(NullFormatter())
            a.set_xticks(ticks)
        axq.set_xticklabels([f"{t:g}" for t in ticks])
        ax.set_ylabel("$ / SLO-satisfying unit" if j == 0 else "")
        axq.set_ylabel("Q" if j == 0 else "")
        axq.set_ylim(min(qv) - max(0.004, 0.1 * (max(qv) - min(qv))), min(1.0005, max(qv) + max(0.004, 0.1 * (max(qv) - min(qv)))))
        ax.set_title(f"({chr(97 + j)}) {slabels[sl]}", loc="left", fontsize=7.5)

        n_dir = int(len(sp))
        n_us = int(sp["usable"].fillna(False).astype(bool).sum())
        n_infeas = int((~sp_all["feasible"]).sum())
        n_no_ho = int((sp_all["feasible"] & ~(np.isfinite(sp_all["J_min"]) & np.isfinite(sp_all["J_max"]))).sum())
        n_fam = int(sp["envelope_family"].nunique())
        st_panel = "ok" if n_us == n_dir and n_dir >= 2 * n_fam and n_infeas == 0 and n_no_ho == 0 else "partial"
        if n_us < n_dir:
            notes.append(f"{n_dir - n_us} direct points below §6.3 thresholds (hollow)")
        if n_infeas:
            notes.append(f"{n_infeas} envelope class(es) infeasible on selection (Q < {ctx.q_min:g})")
        if n_no_ho:
            notes.append(f"{n_no_ho} envelope point(s) missing held-out replications")
        if sp["hazard"].nunique() < 2:
            notes.append("one hazard only: no curve")
        panels[f"slice{j}"] = {
            "status": st_panel,
            "note": "; ".join(notes),
            "slice": str(sl),
            "slice_label": slabels[sl],
            "n_direct": n_dir,
            "n_infeasible": n_infeas,
            "n_no_heldout": n_no_ho,
            "families": sorted(sp["envelope_family"].unique()),
            "points": plotted_pts,
            "all_on_demand": od_info,
            "all_on_demand_all": od_all_info,
        }
    fig.supxlabel(
        f"per-instance hazard h (losses per instance-day, log scale); envelope chosen on selection, evaluated on held-out (L = {ctx.slo})",
        fontsize=7.0, y=0.24,
    )
    fig.align_ylabels(axs[:, 0])
    h, l = S.unique_legend(axs[0])
    h += [Line2D([], [], marker="o", ls="", color=S.INK, mfc=S.INK, ms=4.5),
          Line2D([], [], marker="o", ls="", color=S.INK, mfc="white", ms=4.5),
          Patch(color=S.INK, alpha=0.2)]
    l += ["direct long-horizon (§6.3 thresholds met, held-out 95% CI)", "direct, below §6.3 thresholds",
          "refunded (net → gross cost)"]
    meth = C.overhead_method(lh_plot)
    if overhead_drawn:
        h.append(Line2D([], [], marker="_", ls=":", color=S.INK, ms=6, lw=0.9))
        l.append(f"TTFT +{o_max:g} s overhead ({meth})")
    S.legend_below(fig, h, l, ncol=2 if ncol < 3 else 3)
    fig.subplots_adjust(bottom=0.33)
    extra = dict(
        base_extra,
        ttft_overhead={"overheads_s": list(ctx.ttft_overheads), "drawn_s": o_max if overhead_drawn else None, "method": meth},
    )
    return _finish(ctx, fig, out_dir, "f1_breakeven", title, panels, extra, tables=plot_tables)


# ============================================================================== F2
def _set(v) -> List[str]:
    """A tied set from a ';'-joined cell value (owner decision: ties are reported as sets)."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return []
    return [x for x in str(v).split(";") if x]


def _cA_cF(ctx: Context, cell: str, reg: pd.DataFrame, t: pd.DataFrame) -> tuple:
    """(c_A tied set, c_F tied set, how). Sets, never a single pick from a tie."""
    if len(reg) and (reg["cell"] == cell).any():
        r = reg[reg["cell"] == cell].iloc[0]
        return _set(r["c_A"]), _set(r["c_F"]), "regret estimator (selection reps)"
    # fallback on shown (ranked) rows: c_F = argmin J s.t. Q ≥ q_min here; c_A = same on failure-free rows of these
    # candidates. Oracle policies are a reference only: never c_A or c_F.
    def tied(f: pd.DataFrame) -> List[str]:
        f = f[np.isfinite(f["J"].astype(float))]
        if not len(f):
            return []
        m = float(f["J"].min())
        return sorted(f.loc[f["J"] == m, "cand"])

    sel = t[~t["oracle"].astype(bool)] if "oracle" in t else t
    cF = tied(sel[(sel["Q"] >= ctx.q_min)])
    ff, _ = C.failure_free(ctx)
    cA = []
    if len(ff):
        sl = t["slice"].iloc[0]
        f = ff[ff["cand"].isin(sel["cand"]) & (ff["slice"] == sl)]
        if "complete" in f.columns:
            f = f[f["complete"].fillna(False).astype(bool)]
        cA = tied(f[f["Q"] >= ctx.q_min])
    return cA, cF, "fallback: argmin on the shown rows (no paired failure-free cell)"


def _pareto_panel(ctx: Context, ax, cell: str, reg: pd.DataFrame, pal: S.Palette, letter: str) -> dict:
    t_all = C.pareto_cell(ctx, cell)
    if not len(t_all):
        S.insufficient(ax, "no direct points in this cell", f"({letter}) Pareto front")
        return _none("no direct points")
    # Only ranked estimates are drawn (complete matched held-out runs); exclusions are listed
    # with their reasons in the provenance, never plotted (review of the audit fixes).
    ranked = t_all["complete"].fillna(False).astype(bool) if "complete" in t_all else pd.Series(True, index=t_all.index)
    t = t_all[ranked].reset_index(drop=True)
    er = t_all["excluded_reason"] if "excluded_reason" in t_all else pd.Series("", index=t_all.index)
    excluded = [{"cand": str(c), "reason": str(r)} for c, r in zip(t_all.loc[~ranked, "cand"], er[~ranked])]
    if not len(t):
        S.insufficient(ax, f"no candidate with complete held-out runs ({len(excluded)} excluded)", f"({letter}) Pareto front")
        out = _none("no ranked candidates")
        out.update(cell=cell, excluded=excluded, evidence="exploratory")
        return out
    lat = "ttft_p99"
    orc = t["oracle"].to_numpy(bool) if "oracle" in t else np.zeros(len(t), bool)
    feas = t["feasible"].fillna(False).to_numpy(bool)
    on = t["pareto"].fillna(False).to_numpy(bool)
    x, y = t["J"].to_numpy(float), t[lat].to_numpy(float)
    ax.scatter(x[~feas & ~orc], y[~feas & ~orc], marker="x", color=S.MUTED, s=16, lw=0.8, label=f"infeasible (Q < {ctx.q_min:g})", zorder=2)
    ax.scatter(x[feas & ~on & ~orc], y[feas & ~on & ~orc], facecolor="white", edgecolor=S.MUTED, s=18, lw=0.8, label="dominated", zorder=2)
    if orc.any():
        # Oracle policies: a reference only, never on the front or selectable.
        ax.scatter(x[orc], y[orc], marker="D", facecolor="none", edgecolor=S.INK_2, s=20, lw=0.8, zorder=2,
                   label="oracle_* (reference, not selectable)")
        feas = feas & ~orc
    for _, r in t[on].iterrows():
        st = pal.style(r["policy_variant"])
        ax.scatter([r["J"]], [r[lat]], color=st["color"], marker=st["marker"], s=24, zorder=3, label=r["policy_variant"],
                   edgecolor="white", linewidth=0.6)
        ax.annotate(f"Q={r['Q']:.3f}", (r["J"], r[lat]), xytext=(3, 3), textcoords="offset points", fontsize=5.5, color=S.INK_2)
    m2 = P.nondominated(np.c_[x, y], ["min", "min"], feas)
    if m2.any():
        sx, sy = P.staircase(x[m2], y[m2])
        ax.plot(sx, sy, color=S.NEUTRAL, lw=0.8, ls="--", zorder=1, label="2-D front (J, TTFT p99)")
    cA, cF, how = _cA_cF(ctx, cell, reg, t)
    for cs, mk, lab in ((cA, "*", "c_A set (failure-agnostic)"), (cF, "o", "c_F set (failure-aware)")):
        rr = t[t["cand"].isin(cs)]
        if len(rr):
            ax.scatter(rr["J"], rr[lat], marker=mk, s=110 if mk == "*" else 90, facecolor="none", edgecolor=S.INK,
                       linewidth=0.9, zorder=4, label=lab)
    h = t["hazard"].iloc[0]
    ax.set_yscale("log")
    ys = y[np.isfinite(y) & (y > 0)]
    if len(ys):
        ax.set_ylim(ys.min() / 1.25, ys.max() * 1.25)
    S.plain_log(ax)
    ax.set_xlabel("$ / SLO-satisfying unit")
    ax.set_ylabel("TTFT p99 (s)")
    ax.set_title(f"({letter}) Pareto front at h = {h:g}/day", loc="left")
    ev = "official" if "evidence" in t and (t["evidence"] == "official").all() and not excluded else "exploratory"
    st = "ok" if len(t) >= 3 and cA and cF and ev == "official" else "partial"
    note = how if st == "ok" else (f"{len(t)} ranked, {len(excluded)} excluded; c_A={';'.join(cA) or None}, "
                                   f"c_F={';'.join(cF) or None}; {how}")
    return {"status": st, "note": note, "cell": cell, "hazard": float(h), "n_candidates": int(len(t)),
            "n_front": int(on.sum()), "c_A": cA, "c_F": cF, "evidence": ev, "excluded": excluded}


def f2(ctx: Context, out_dir: Path, *, data: pd.DataFrame = None) -> dict:
    ctx = ctx.with_data(data)
    title = "F2 Regret of the failure-agnostic choice, and Pareto fronts"
    reg, notes = C.regret(ctx)
    pal = S.Palette(sorted(set(ctx.df.get("policy_variant", pd.Series(dtype=str)).dropna())))
    fig, axs = plt.subplots(2, 3, figsize=(S.FULL_W, 4.9), gridspec_kw={"hspace": 0.55, "wspace": 0.38})
    panels = {}
    # Rows with a defined regret: a point (CI) when c_A and c_F are single candidates, a min–max
    # range over the tied pairs otherwise (owner decision: ties are sets, never one pick).
    if len(reg) and "regret_min" in reg:
        rv = reg[np.isfinite(reg["regret_min"].astype(float)) & np.isfinite(reg["regret_max"].astype(float))]
    else:
        rv = reg[reg["regret_value"].notna()] if len(reg) else reg
    # (a) regret vs hazard
    ax = axs[0, 0]
    if len(rv):
        for sl, g in rv.groupby("slice"):
            g = g.sort_values("hazard")
            pt = g[g["regret_value"].notna()]
            _err(ax, pt["hazard"], pt["regret_value"], pt["regret_lo"], pt["regret_hi"], fmt="o-", color=S.CATEGORICAL[0],
                 ms=4, lw=1.0)
            tied = g[g["regret_value"].isna()]
            if len(tied):
                ax.vlines(tied["hazard"], tied["regret_min"], tied["regret_max"], color=S.CATEGORICAL[0], lw=2.0,
                          label="tied c_A / c_F sets: min–max over pairs")
                ax.plot(tied["hazard"], tied["regret_min"], "_", color=S.CATEGORICAL[0], ms=8)
                ax.plot(tied["hazard"], tied["regret_max"], "_", color=S.CATEGORICAL[0], ms=8)
            bad = pt[pt["cA_violates_qmin"].astype(bool)]
            ax.plot(bad["hazard"], bad["regret_value"], "X", color=S.CATEGORICAL[3], ms=6, label="Q_held-out(c_A) < q_min")
        ax.axhline(0, color=S.NEUTRAL, lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("per-instance hazard h (/instance-day)")
        ax.set_ylabel(f"regret J(c_A) − J(c_F) ({_slo_unit(ctx)[:1]})")
        ax.set_title("(a) regret vs hazard (held-out, 95% CI)", loc="left")
        panels["a"] = _ok(f"{len(rv)} cells") if len(rv) >= 2 else _partial(f"{len(rv)} cell(s)")
    else:
        msg = "no regret estimate: " + ("; ".join(notes[:3]) if notes else "no failure cells")
        S.insufficient(ax, msg, "(a) regret vs hazard")
        panels["a"] = _none(msg)
    # (b) P(c_A != c_F)
    ax = axs[0, 1]
    if len(rv):
        g = rv.sort_values("hazard")
        ax.plot(g["hazard"], g["p_differ"], "s-", color=S.CATEGORICAL[1], ms=4, lw=1.0)
        ax.set_xscale("log")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("per-instance hazard h (/instance-day)")
        ax.set_ylabel("P(tied c_A, c_F sets disjoint) (bootstrap)")
        ax.set_title("(b) decision instability", loc="left")
        panels["b"] = _ok()
    else:
        S.insufficient(ax, "needs regret estimates (see a)", "(b) P(c_A ≠ c_F)")
        panels["b"] = _none("needs regret")
    # (c) regret vs burstiness at matched hazard
    ax = axs[0, 2]
    rb = rv[rv["burstiness"].notna()] if len(rv) else rv
    if len(rb) and rb.groupby("hazard")["burstiness"].nunique().max() >= 2:
        for i, (h, g) in enumerate(rb.groupby("hazard")):
            if g["burstiness"].nunique() < 2:
                continue
            g = g.sort_values("burstiness")
            col = S.CATEGORICAL[i % len(S.CATEGORICAL)]
            label = f"h = {h:g}"
            points = g[g["regret_value"].notna()]
            tied = g[g["regret_value"].isna()]
            if len(points):
                # NaNs at tied cells leave gaps in the point-estimate curve.
                _err(ax, g["burstiness"], g["regret_value"], g["regret_lo"], g["regret_hi"],
                     fmt="o-", color=col, ms=4, lw=1.0, label=label)
            if len(tied):
                ax.vlines(tied["burstiness"], tied["regret_min"], tied["regret_max"], color=col,
                          lw=2.0, label=label if points.empty else None)
                for endpoint in ("regret_min", "regret_max"):
                    ax.plot(tied["burstiness"], tied[endpoint], "_", color=col, ms=8)
        ax.axhline(0, color=S.NEUTRAL, lw=0.8)
        ax.set_xlabel("burstiness B = P(another loss within ±120 s | loss)")
        ax.set_ylabel("regret ($ per SLO unit)")
        ax.legend()
        ax.set_title("(c) regret vs burstiness (direct only)", loc="left")
        panels["c"] = _ok("first-order points excluded (arch §6.4)")
    else:
        msg = ("no burstiness axis in the ledger (planner axis environment.B / meta B; arch §12.3 B path)"
               if not len(rb) else "fewer than two B values at any matched hazard")
        S.insufficient(ax, msg, "(c) regret vs burstiness")
        panels["c"] = _none(msg)
    # (d, e) Pareto fronts at two hazards
    cells = C.pareto_cells(ctx)
    for i, letter in enumerate("de"):
        ax = axs[1, i]
        if i < len(cells):
            panels[letter] = _pareto_panel(ctx, ax, cells[i], reg, pal, letter)
        else:
            msg = "no direct cell with a positive hazard" if not cells else "only one hazard with direct points"
            S.insufficient(ax, msg, f"({letter}) Pareto front")
            panels[letter] = _none(msg)
    # (f) front family over requirement vectors at the highest-hazard cell
    ax = axs[1, 2]
    panels["f"], family = _front_family_panel(ctx, ax, cells)
    h, l = S.unique_legend([axs[0, 0], axs[1, 0], axs[1, 1]])
    S.legend_below(fig, h, l, ncol=4)
    fig.subplots_adjust(bottom=0.18)
    return _finish(ctx, fig, out_dir, "f2_regret_pareto", title, panels,
                   {"regret_notes": notes, "estimator": "direct (long-horizon) only"},
                   tables={"regret": rv, "requirements": family,
                           **{f"pareto_{i}": C.pareto_cell(ctx, cell) for i, cell in enumerate(cells)}})


def _front_family_panel(ctx: Context, ax, cells) -> tuple:
    """Fronts for every requirement vector (L × latency quantile, Q ≥ q_min) at the highest-hazard
    Pareto cell that has a feasible candidate."""
    letter = "f"
    if not cells:
        S.insufficient(ax, "no direct cell", f"({letter}) fronts by requirement")
        return _none("no direct cell"), pd.DataFrame()
    df = C.ledger_frame(ctx)
    fam, cell = pd.DataFrame(), None
    slos = P.slo_names(df)
    for c in reversed(cells):
        fronts = []
        for slo in slos:
            cov = C.cell_coverage(ctx, c, "heldout", slo=slo)
            if cov.row_positions:
                rows = df.iloc[cov.row_positions]
                pooled = P.pooled_rows(rows, "cand", slos=[slo])
                reqs = [P.Requirement(slo, ctx.q_min, lat) for lat in ("ttft_p99", "e2e_p99")]
                fronts.append(P.front_family(pooled, reqs))
        if fronts:
            f = pd.concat(fronts, ignore_index=True)
            if f["pareto"].any():
                fam, cell = f, c
                break
    if cell is None:
        S.insufficient(ax, f"no feasible candidate (Q ≥ {ctx.q_min:g}) for any requirement vector", f"({letter}) fronts by requirement")
        return _none("no feasible candidate"), fam
    for i, (req, g) in enumerate(fam.groupby("requirement", sort=True)):
        f = g[g["pareto"]]
        sel = g["feasible"].to_numpy(bool) & ~g["oracle"].to_numpy(bool)  # oracle: reference only
        m2 = P.nondominated(g[["J", "latency"]].to_numpy(float), ["min", "min"], sel)
        sx, sy = P.staircase(g["J"][m2], g["latency"][m2])
        col = S.CATEGORICAL[i % len(S.CATEGORICAL)]
        ax.plot(sx, sy, color=col, lw=1.0, ls=S.LINESTYLES[i % len(S.LINESTYLES)], label=req)
        ax.scatter(f["J"], f["latency"], color=col, marker=S.MARKERS[i % len(S.MARKERS)], s=14, zorder=3)
    ax.set_yscale("log")
    S.plain_log(ax)
    ax.set_xlabel("$ / SLO-satisfying unit (under each L)")
    ax.set_ylabel("latency quantile (s)")
    ax.legend(fontsize=5, loc="best")
    h = df.loc[(df["cell"] == cell) & (df["eff_mode"] == "long_horizon"), "hazard"].iloc[0]
    ax.set_title(f"({letter}) fronts by requirement, h = {h:g}", loc="left")
    n = 2 * len(slos)
    feasible = fam.loc[fam["pareto"], "requirement"].nunique()
    if feasible == n:
        return _ok(f"{n} requirement vectors", cell=cell), fam
    return _partial(f"{n - feasible} of {n} requirement vectors have no complete feasible candidate", cell=cell), fam


# ============================================================================== F3
def f3(ctx: Context, out_dir: Path, *, data: pd.DataFrame = None) -> dict:
    ctx = ctx.with_data(data)
    title = "F3 Event severity: marginal cost, latency impact and recovery duration per event"
    cl = C.clusters(ctx)
    pr = C.pairs(ctx)
    pk = C.pairs_by_k(pr)
    pal = S.Palette(sorted(set(ctx.df.get("policy_variant", pd.Series(dtype=str)).dropna())))
    fig, axs = plt.subplots(2, 3, figsize=(S.FULL_W, 4.9), gridspec_kw={"hspace": 0.6, "wspace": 0.5})
    panels = {}
    rng = np.random.default_rng(0)
    # (a) recovery duration vs k
    ax = axs[0, 0]
    cv = cl[cl["recovery_s"].notna()] if len(cl) else cl
    if len(cv):
        pvs = sorted(cv["policy_variant"].dropna().unique())
        w = 0.7 / max(len(pvs), 1)
        for i, pv in enumerate(pvs):
            g = cv[cv["policy_variant"] == pv]
            st = pal.style(pv)
            off = (i - (len(pvs) - 1) / 2) * w
            ax.scatter(g["k"] + off + rng.uniform(-w / 4, w / 4, len(g)), g["recovery_s"], s=9, color=st["color"],
                       marker=st["marker"], alpha=0.75, lw=0, label=pv)
            med = g.groupby("k")["recovery_s"].median()
            ax.plot(med.index + off, med.values, color=st["color"], lw=1.0, ls=st["linestyle"])
        ax.axhline(0, color=S.NEUTRAL, lw=0.6)
        ax.set_xlabel("victims per shock cluster k")
        ax.set_ylabel("kill → capacity back (s)")
        n_c = int(cl["censored"].sum()) if len(cl) else 0
        ax.set_title("(a) recovery duration vs k", loc="left")
        panels["a"] = _ok(f"{len(cv)} clusters from {cv['run'].nunique()} runs; {n_c} censored (excluded); line = median")
    else:
        S.insufficient(ax, "no provider losses in failure runs (instances.jsonl)", "(a) recovery vs k")
        panels["a"] = _none("no clusters")
    # (b) ΔC_k, (c) Δ SLO failures, (d) Δ TTFT p99 from event-conditioned pairs
    for letter, ax, col, ylab, ttl in (("b", axs[0, 1], "dC", "ΔC_k per event ($)", "marginal cost per event"),
                                       ("c", axs[0, 2], "dFail", "Δ non-SLO units per event", "SLO impact per event"),
                                       ("d", axs[1, 0], "d_ttft_p99", "Δ latency p99 (s)", "TTFT and max-gap impact")):
        if len(pk):
            for pv, g in pk.groupby("policy_variant"):
                st = pal.style(pv)
                _err(ax, g["k"], g[col], g[f"{col}_lo"], g[f"{col}_hi"], fmt=st["marker"] + "-", color=st["color"], ms=4, lw=1.0,
                     label=pv)
                if letter == "d":
                    gap = "d_max_gap_p99"
                    _err(ax, g["k"], g[gap], g[f"{gap}_lo"], g[f"{gap}_hi"], fmt=st["marker"] + ":",
                         color=st["color"], mfc="white", ms=4, lw=1.0)
            if letter == "d":
                ax.legend([Line2D([], [], color=S.NEUTRAL), Line2D([], [], color=S.NEUTRAL, ls=":")],
                          ["TTFT p99", "max gap p99"])
            ax.axhline(0, color=S.NEUTRAL, lw=0.6)
            ax.set_xlabel("victims k (event-conditioned, paired)")
            ax.set_ylabel(ylab)
            ax.set_title(f"({letter}) {ttl}", loc="left")
            panels[letter] = _ok(f"{int(pk['n_pairs'].sum())} pairs; mean ± t-CI over t₀ draws")
        else:
            msg = "no event-conditioned pairs (runs with a pair block: pair_id, arm, k)"
            S.insufficient(ax, msg, f"({letter}) {ttl}")
            panels[letter] = _none(msg)
    # (e) recovery by network / weight-source variant
    ax = axs[1, 1]
    if len(cv) and cv["net_variant"].nunique() >= 1:
        nvs = sorted(cv["net_variant"].unique())
        data = [cv.loc[cv["net_variant"] == v, "recovery_s"].to_numpy(float) for v in nvs]
        bp = ax.boxplot(data, vert=True, widths=0.5, patch_artist=True, showfliers=True,
                        flierprops={"markersize": 2.5, "markeredgecolor": S.INK_2})
        for i, b in enumerate(bp["boxes"]):
            b.set_facecolor(S.CATEGORICAL[i % len(S.CATEGORICAL)])
            b.set_alpha(0.55)
        for m in bp["medians"]:
            m.set_color(S.INK)
        ax.set_xticks(range(1, len(nvs) + 1))
        ax.set_xticklabels([textwrap.fill(v.replace("_", " "), 14) for v in nvs], fontsize=5.5)
        ax.set_ylabel("kill → capacity back (s)")
        ax.set_title("(e) recovery vs weight source", loc="left")
        panels["e"] = _ok() if len(nvs) >= 2 else _partial("one network variant only")
    else:
        S.insufficient(ax, "no clusters", "(e) recovery vs weight source")
        panels["e"] = _none("no clusters")
    # (f) lost serving capacity per cluster vs k
    ax = axs[1, 2]
    cl2 = cl[cl["lost_capacity_s"].notna()] if len(cl) else cl
    if len(cl2):
        for pv, g in cl2.groupby("policy_variant"):
            st = pal.style(pv)
            m = g.groupby("k")["lost_capacity_s"].agg(["mean", "count"])
            ax.plot(m.index, m["mean"] / 3600.0, marker=st["marker"], color=st["color"], ls=st["linestyle"], lw=1.0, ms=4, label=pv)
        ax.set_xlabel("victims per shock cluster k")
        ax.set_ylabel("lost capacity (instance-h)")
        ax.set_title("(f) capacity lost per cluster (mean)", loc="left")
        panels["f"] = _ok()
    else:
        S.insufficient(ax, "no clusters", "(f) capacity lost")
        panels["f"] = _none("no clusters")
    h, l = S.unique_legend([axs[0, 0], axs[0, 1]])
    S.legend_below(fig, h, l, ncol=5)
    fig.subplots_adjust(bottom=0.14)
    return _finish(ctx, fig, out_dir, "f3_event_severity", title, panels,
                   {"recovery_definition": "analysis.recovery: max over serving victims of (capacity return − kill)",
                    "unpaired_events": pr.attrs.get("excluded", [])},
                   tables={"clusters": cl, "paired_effects": pk, "pair_observations": pr})


# ============================================================================== F4
def f4(ctx: Context, out_dir: Path, *, data: pd.DataFrame = None) -> dict:
    ctx = ctx.with_data(data)
    title = "F4 Policy comparison across regimes"
    t = C.policy_table(ctx)
    pal = S.Palette(sorted(set(ctx.df.get("policy_variant", pd.Series(dtype=str)).dropna())))
    if not len(t):
        fig, ax = plt.subplots(figsize=(S.COL_W * 1.3, 2.4))
        S.insufficient(ax, "no ok runs", "(a) policies")
        return _finish(ctx, fig, out_dir, "f4_policy", title, {"a": _none("no ok runs")})
    order = t.groupby("regime").agg(h=("hazard", "first"), tr=("estimator", lambda s: str(s.iloc[0]).startswith("direct (trace")))
    order = order.sort_values(["tr", "h"]).index.tolist()
    pvs = sorted(t["policy_variant"].unique())
    fig, axs = plt.subplots(3, 1, figsize=(S.FULL_W, 5.6), sharex=True, gridspec_kw={"hspace": 0.18})
    w = 0.7 / len(pvs)
    x0 = np.arange(len(order))
    o_max = max(ctx.ttft_overheads or [0.0])
    overhead_drawn = False
    metrics = (("J", "$ / SLO-satisfying unit", "J_lo", "J_hi"), ("Q", f"Q (L = {ctx.slo})", None, None),
               ("ttft_p99", "TTFT p99 (s)", None, None))
    for ax, (m, ylab, lo, hi) in zip(axs, metrics):
        for i, pv in enumerate(pvs):
            g = t[t["policy_variant"] == pv].set_index("regime").reindex(order)
            xs = x0 + (i - (len(pvs) - 1) / 2) * w
            st = pal.style(pv)
            feas = g["feasible"].fillna(True).astype(bool).to_numpy() if "feasible" in g else np.ones(len(g), bool)
            y = g[m].to_numpy(float)
            lo_v = g[lo].to_numpy(float) if lo else np.full(len(g), np.nan)
            hi_v = g[hi].to_numpy(float) if hi else np.full(len(g), np.nan)
            for mask, mfc in ((feas, st["color"]), (~feas, "white")):
                if mask.any():
                    _err(ax, xs[mask], y[mask], lo_v[mask], hi_v[mask], fmt=st["marker"], color=st["color"], mfc=mfc,
                         mec=st["color"], ms=4.5, lw=0.8, label=pv if mfc != "white" or not feas.any() else None)
            oc = f"{m}@ttft+{o_max:g}s"
            if o_max > 0 and oc in g and g[oc].notna().any():
                ax.plot(xs, g[oc].to_numpy(float), ls="", marker="_", ms=7, mew=1.2, color=st["color"], zorder=4)
                ax.vlines(xs, y, g[oc].to_numpy(float), color=st["color"], lw=0.6, ls=":")
                overhead_drawn = True
        ax.set_ylabel(ylab, fontsize=7)
        for xb in x0[:-1] + 0.5:
            ax.axvline(xb, color="#EEEEEE", lw=0.6, zorder=0)
        ax.grid(axis="x", visible=False)
        if m == "Q":
            ax.axhline(ctx.q_min, color=S.NEUTRAL, lw=0.8, ls=":")
            qv = t["Q"].dropna()
            if len(qv):
                ax.set_ylim(min(qv.min(), ctx.q_min) - 0.004, min(1.0005, qv.max() + 0.003))
        if m == "ttft_p99":
            ax.set_yscale("log")
            S.plain_log(ax)
    axs[-1].set_xticks(x0)
    axs[-1].set_xticklabels([textwrap.fill(o.replace("\n", ", ").replace("_", " "), 16) for o in order], fontsize=5.6)
    axs[-1].set_xlim(-0.5, len(order) - 0.5)
    axs[0].set_title("(a) cost, (b) Q and (c) tail latency per policy (best feasible candidate per policy and regime; 95% CI)", loc="left")
    h, l = S.unique_legend(axs[:1])
    h += [Line2D([], [], marker="o", ls="", color=S.INK, mfc="white")]
    l += [f"hollow: no candidate with Q ≥ {ctx.q_min:g}"]
    if overhead_drawn:
        h.append(Line2D([], [], marker="_", ls="", color=S.INK, ms=7, mew=1.2))
        l.append(f"TTFT +{o_max:g} s overhead ({C.overhead_method(t)})")
    S.legend_below(fig, h, l, ncol=4)
    fig.subplots_adjust(bottom=0.14)
    n_reg = len(order)
    cover = t.groupby("regime")["policy_variant"].nunique()
    st = "ok" if n_reg >= 2 and (cover >= 2).all() else "partial"
    est = sorted(t["estimator"].unique())
    single = int((t["n_reps"] < 2).sum())
    note = f"{n_reg} regimes × {len(pvs)} policy variants; estimators {est}"
    if single:
        note += f"; {single} bars from a single replication (no CI)"
    return _finish(ctx, fig, out_dir, "f4_policy", title, {"abc": {"status": st, "note": note, "regimes": order}}, tables={"policies": t})


# ============================================================================== F5
def f5(ctx: Context, out_dir: Path, *, data: pd.DataFrame = None) -> dict:
    ctx = ctx.with_data(data)
    title = "F5 Validation: IL vs AISim, benchmarks, first-order vs direct, invariants"
    fig, axs = plt.subplot_mosaic("abc;dee", figsize=(S.FULL_W, 5.8), gridspec_kw={"hspace": 0.55, "wspace": 0.55})
    panels = {}
    # (a) IL vs AISim
    ax = axs["a"]
    v = C.validation(ctx.data_root)
    if len(v):
        v = v.sort_values(["tuple", "run"]).reset_index(drop=True)
        ys = np.arange(len(v))[::-1]
        for i, (m, lab) in enumerate((("ttft_mean_pct", "TTFT mean"), ("tpot_mean_pct", "TPOT mean"), ("e2e_mean_pct", "E2E mean"),
                                      ("e2e_p99_pct", "E2E p99"))):
            ax.scatter(v[m], ys + (i - 1.5) * 0.15, s=10, color=S.CATEGORICAL[i], marker=S.MARKERS[i], label=lab, zorder=3)
        ax.axvline(0, color=S.NEUTRAL, lw=0.7)
        ax.axvspan(-1, 1, color=S.BAND, alpha=0.3, lw=0)
        ax.set_xscale("symlog", linthresh=1.0)
        ax.set_xticks([-20, -5, -1, 0, 1, 5, 20])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_yticks(ys)
        labs = [f"{r.tuple.replace('ff-', '').replace('-vllm', '')} {r.run[:22]}" for r in v.itertuples()]
        ax.set_yticklabels(labs, fontsize=4.6)
        ax.set_xlabel("(IL − AISim) / AISim (%)  [band ±1%]")
        ax.legend(fontsize=5.2, loc="lower left")
        ax.grid(axis="y", visible=False)
        ax.set_title("(a) IL vs AISim consistency", loc="left")
        n_gap = int((v["consistency"] == "gap (>5%)").sum())
        panels["a"] = _ok(f"{len(v)} validation runs; {n_gap} with a mean TTFT/TPOT/E2E gap > 5% (state-mode IL modelling gap)")
    else:
        S.insufficient(ax, f"no data/validation/*/*/comparison.json under {ctx.data_root}", "(a) IL vs AISim")
        panels["a"] = _none("no validation comparisons")
    # (b) benchmarks: predicted vs published; (c) relative error by mismatch class
    ax = axs["b"]
    b, note = C.benchmarks(ctx.data_root)
    groups = ["throughput", "TPOT/ITL", "TTFT", "other"]
    if len(b):
        for i, mg in enumerate(groups):
            for engine, filled in (("SpotLab", True), ("AISim", False)):
                g = b[(b["metric_group"] == mg) & (b["engine"] == engine)]
                if not len(g):
                    continue
                col = S.CATEGORICAL[i]
                ax.scatter(g["measured"], g["simulated"], s=13 if filled else 22, marker=S.MARKERS[i],
                           facecolor=col if filled else "none", edgecolor=col, lw=0.7, zorder=3 if filled else 2,
                           label=f"{mg}" if filled else None)
        vals = b[["measured", "simulated"]].to_numpy(float)
        vals = vals[np.isfinite(vals) & (vals > 0)]
        lo, hi = vals.min() / 1.5, vals.max() * 1.5
        xx = np.geomspace(lo, hi, 50)
        ax.plot(xx, xx, color=S.NEUTRAL, lw=0.8, zorder=1)
        ax.fill_between(xx, xx * 0.8, xx * 1.2, color=S.BAND, alpha=0.35, lw=0, label="±20%")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("published (metric's own unit)")
        ax.set_ylabel("predicted")
        h, l = ax.get_legend_handles_labels()
        h += [Line2D([], [], marker="o", ls="", color=S.INK, mfc=S.INK, ms=4), Line2D([], [], marker="o", ls="", color=S.INK, mfc="none", ms=4)]
        l += ["SpotLab", "AISim"]
        ax.legend(h, l, fontsize=5, loc="upper left")
        ax.set_title("(b) benchmarks vs published", loc="left")
        panels["b"] = _ok(note)
        ax = axs["c"]
        sl = b[b["engine"] == "SpotLab"].copy()
        sl["engine_class"] = np.where(sl["class"].str.contains("engine"), "other engine", "vLLM-published")
        cats = [(ec, mg) for ec in ("vLLM-published", "other engine") for mg in groups if ((sl["engine_class"] == ec) & (sl["metric_group"] == mg)).any()]
        rng = np.random.default_rng(1)
        for xi, (ec, mg) in enumerate(cats):
            g = sl[(sl["engine_class"] == ec) & (sl["metric_group"] == mg)]
            i = groups.index(mg)
            col = S.CATEGORICAL[i]
            unc = g["uncertain"].to_numpy(bool)
            xs = xi + rng.uniform(-0.18, 0.18, len(g))
            ax.scatter(xs[~unc], g["rel_err_pct"][~unc], s=10, color=col, marker=S.MARKERS[i], lw=0, zorder=3)
            ax.scatter(xs[unc], g["rel_err_pct"][unc], s=12, facecolor="none", edgecolor=col, marker=S.MARKERS[i], lw=0.7, zorder=3)
            med = float(np.median(g["rel_err_pct"]))
            ax.plot([xi - 0.3, xi + 0.3], [med, med], color=S.INK, lw=1.1, zorder=4)
        ax.axhline(0, color=S.NEUTRAL, lw=0.7)
        ax.axhspan(-20, 20, color=S.BAND, alpha=0.25, lw=0)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels([f"{mg.replace('throughput', 'thru').replace('TPOT/ITL', 'ITL')}\n{'vLLM' if ec.startswith('vLLM') else 'other'}" for ec, mg in cats],
                           fontsize=5.2, rotation=0)
        ax.set_xlim(-0.6, len(cats) - 0.4)
        ax.set_ylabel("SpotLab error vs published (%)")
        ax.grid(axis="x", visible=False)
        ax.set_title("(c) error by metric, engine", loc="left")
        n_vllm = int((sl["engine_class"] == "vLLM-published").sum())
        panels["c"] = _ok(f"bar = median; hollow = flagged uncertain; {n_vllm} vLLM-published, {len(sl) - n_vllm} other-engine points")
    else:
        S.insufficient(ax, note, "(b) independent benchmarks")
        S.insufficient(axs["c"], note, "(c) error by class")
        panels["b"] = _none(note)
        panels["c"] = _none(note)
    # (d) first-order vs direct
    ax = axs["d"]
    gap = C.overlap_gap(ctx)
    if len(gap):
        g = gap.sort_values("hazard")
        _err(ax, g["hazard"], g["gap"], g["gap_lo"], g["gap_hi"], fmt="o", color=S.CATEGORICAL[0], ms=4, lw=0.8)
        ax.axhline(0, color=S.NEUTRAL, lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("per-instance hazard h (/instance-day)")
        ax.set_ylabel("J_direct − J_first-order ($/SLO unit)")
        ax.set_title("(d) timing-interaction gap (overlap band)", loc="left")
        panels["d"] = _ok(f"{len(g)} (cell, candidate) overlaps; CI: quadrature of independent CIs (approximate)")
    else:
        fo, fo_note = C.first_order(ctx)
        msg = f"needs both direct and first-order estimates at the same (cell, candidate): {fo_note}"
        S.insufficient(ax, msg, "(d) first-order vs direct")
        panels["d"] = _none(msg)
    # (e) invariants table
    ax = axs["e"]
    inv = C.invariants(ctx)
    if len(inv):
        ax.axis("off")
        cell_text = [[r.invariant, f"{r.passed}/{r.runs}" if hasattr(r, "passed") else f"{r[3]}/{r[2]}"] for r in inv.itertuples()]
        tb = ax.table(cellText=cell_text, colLabels=["invariant (ok runs)", "pass"], loc="center", cellLoc="left",
                      colWidths=[0.82, 0.18])
        tb.auto_set_font_size(False)
        tb.set_fontsize(5.6)
        tb.scale(1, 1.35)
        for (r, c), cell in tb.get_celld().items():
            cell.set_edgecolor("#DDDDDD")
            if r == 0:
                cell.set_text_props(fontweight="bold")
        ax.set_title("(e) accounting invariants", loc="left")
        fails = int(inv["fail"].sum())
        panels["e"] = _ok(f"{fails} failures") if fails == 0 else _partial(f"{fails} invariant failures")
    else:
        S.insufficient(ax, "no ok runs", "(e) invariants")
        panels["e"] = _none("no ok runs")
    return _finish(ctx, fig, out_dir, "f5_validation", title, panels, tables={"a": v, "bc": b, "d": gap, "e": inv})


# ============================================================================== F6
def f6(ctx: Context, out_dir: Path, *, data: pd.DataFrame = None) -> dict:
    ctx = ctx.with_data(data)
    title = "F6 Real-history case studies: trace replay and fitted-model predictive check"
    fig, axs = plt.subplots(2, 2, figsize=(S.FULL_W, 5.4), gridspec_kw={"hspace": 0.6, "wspace": 0.35})
    panels = {}
    pal = S.Palette(sorted(set(ctx.df.get("policy_variant", pd.Series(dtype=str)).dropna())))
    tr, split = C.trace(ctx)
    ref = pd.DataFrame()
    ff, _ = C.failure_free(ctx)
    if len(tr):
        tr = tr.copy()
        tr["trace"] = [f"{str(f).replace('skypilot_', '')}" for f in tr["trace_file"]]
        best = C.best_per(tr, ["trace", "policy_variant"], ctx.q_min)
        traces = sorted(best["trace"].unique())
        pvs = sorted(best["policy_variant"].unique())
        w = 0.8 / len(pvs)
        x0 = np.arange(len(traces))
        for ax, m, ylab in ((axs[0, 0], "J", _slo_unit(ctx)), (axs[0, 1], "Q", f"Q({ctx.slo})")):
            for i, pv in enumerate(pvs):
                g = best[best["policy_variant"] == pv].set_index("trace").reindex(traces)
                st = pal.style(pv)
                ax.bar(x0 + (i - (len(pvs) - 1) / 2) * w, g[m], width=w * 0.88, color=st["color"], label=pv, edgecolor="white", lw=0.4)
            if len(ff):
                spot_ff = ff[ff["spot_frac"] > 0]
                if len(spot_ff):
                    ref = C.best_per(spot_ff, ["spot_frac"], ctx.q_min).sort_values("J").iloc[0]
                    ax.axhline(ref[m], color=S.NEUTRAL, ls=(0, (6, 2)), lw=0.9, label="spot fleet, failure-free")
            ax.set_xticks(x0)
            ax.set_xticklabels([t.replace("_", "\n", 1).replace("_", " ") for t in traces], fontsize=6)
            ax.set_ylabel(ylab, fontsize=7)
            if m == "Q":
                ax.set_ylim(max(0, np.nanmin(best["Q"]) - 0.01), 1.0005)
                ax.axhline(ctx.q_min, color=S.NEUTRAL, lw=0.8, ls=":")
        for _, r in best.drop_duplicates("trace").iterrows():
            i = traces.index(r["trace"])
            axs[0, 0].annotate(f"h realized {r['realized_hazard']:.1f} / declared {r['hazard']:.1f}", (i, 0), xytext=(0, -24),
                               textcoords="offset points", ha="center", fontsize=5, color=S.INK_2, va="top",
                               xycoords=("data", "axes fraction"))
        axs[0, 0].set_title("(a) trace replay: cost per SLO unit", loc="left")
        axs[0, 1].set_title("(b) trace replay: Q", loc="left")
        hh, ll = S.unique_legend([axs[0, 0], axs[0, 1]])
        axs[0, 1].legend(hh, ll, fontsize=5.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        st = _ok(f"{len(traces)} traces × {len(pvs)} policies; split {split}")
        panels["a"], panels["b"] = st, st
    else:
        for ax, l in ((axs[0, 0], "a"), (axs[0, 1], "b")):
            S.insufficient(ax, "no trace-replay runs (process = trace)", f"({l}) trace replay")
            panels[l] = _none("no trace-replay runs")
    pc = C.predictive(ctx.data_root)
    for ax, (letter, check, variant) in zip((axs[1, 0], axs[1, 1]), (("c", "in-sample", "conditional"), ("d", "leave-one-AZ-out", "transfer"))):
        g = pc[(pc["check"] == check) & (pc["variant"] == variant)] if len(pc) else pc
        if not len(g):
            S.insufficient(ax, f"no data/env/predictive_check_* ({check}) under {ctx.data_root}", f"({letter}) predictive check")
            panels[letter] = _none("no predictive check")
            continue
        stats = [s for s in C.PC_STATS if s in set(g["stat"])]
        azs = sorted(g["az"].unique())
        for i, az in enumerate(azs):
            gg = g[g["az"] == az].set_index("stat").reindex(stats)
            y = np.arange(len(stats)) + (i - (len(azs) - 1) / 2) * 0.22
            r = gg["sim_mean"] / gg["observed"]
            lo = gg["sim_q05"] / gg["observed"]
            hi = gg["sim_q95"] / gg["observed"]
            ax.errorbar(r, y, xerr=np.vstack([np.clip(r - lo, 0, None), np.clip(hi - r, 0, None)]), fmt=S.MARKERS[i], ms=3.5,
                        color=S.CATEGORICAL[i], lw=0.8, label=az)
        ax.axvline(1.0, color=S.NEUTRAL, lw=0.8)
        ax.set_xscale("log")
        ax.set_yticks(range(len(stats)))
        ax.set_yticklabels(stats, fontsize=6)
        ax.set_xlabel("simulated / observed (mean, 90% band)")
        ax.legend(fontsize=5.5)
        ax.set_title(f"({letter}) fitted model, {check} ({variant})", loc="left")
        cov = g["covered"].mean()
        panels[letter] = _ok(f"{cov:.0%} of (AZ, statistic) observed values inside the simulated 90% band")
    return _finish(ctx, fig, out_dir, "f6_case_studies", title, panels, tables={"trace": best if len(tr) else tr, "reference": ref.to_frame().T if isinstance(ref, pd.Series) else ref,
                           "predictive": pc})


# ============================================================================== F7
def f7(ctx: Context, out_dir: Path, *, data: pd.DataFrame = None) -> dict:
    ctx = ctx.with_data(data)
    title = "F7 Robustness of the F2 decision and regret sign"
    rob = C.robustness(ctx)
    if not len(rob):
        fig, ax = plt.subplots(figsize=(S.COL_W * 1.3, 2.4))
        msg = "no robustness cells (planner headline_cells + robustness alternatives, long-horizon)"
        S.insufficient(ax, msg, "(a) robustness")
        return _finish(ctx, fig, out_dir, "f7_robustness", title, {"a": _none(msg)})
    heads = sorted(rob["headline_cell"].unique())
    fig, axs = plt.subplots(1, len(heads), figsize=(min(S.FULL_W, 3.5 * len(heads)), 0.35 * rob.groupby("headline_cell").size().max() + 1.2),
                            squeeze=False)
    panels = {}
    for j, hc in enumerate(heads):
        ax = axs[0, j]
        g = rob[rob["headline_cell"] == hc].reset_index(drop=True)
        # robust is None / NaN (status "insufficient": no alternatives or a regret not
        # estimable): no verdict. bool(None) would read "NOT robust", bool(NaN) "robust".
        r0 = g["robust"].iloc[0] if "robust" in g else None
        status = str(g["status"].iloc[0]) if "status" in g else "ok"
        if len(g) < 2 or status == "insufficient" or r0 is None or pd.isna(r0):
            note = g["note"].iloc[0] if "note" in g else None
            if not isinstance(note, str) or not note:
                note = "No evaluated robustness alternatives or estimable regret"
            S.insufficient(ax, note, f"({chr(97 + j)}) {hc[:10]}")
            panels[chr(97 + j)] = _none(note)
            continue
        y = np.arange(len(g))[::-1]
        # Agreement needs an explicit True on both (None / NaN = not estimable = not agreeing).
        agree = np.array([d is True or d is np.True_ for d in g["decision_agrees"]]) & \
            np.array([d is True or d is np.True_ for d in g["sign_agrees"]])
        for yi, (_, r), a in zip(y, g.iterrows(), agree):
            col = S.CATEGORICAL[0] if a else S.CATEGORICAL[3]
            lo = r["regret"] - r["regret_lo"] if pd.notna(r["regret_lo"]) else 0
            hi = r["regret_hi"] - r["regret"] if pd.notna(r["regret_hi"]) else 0
            ax.errorbar([r["regret"]], [yi], xerr=[[max(lo, 0)], [max(hi, 0)]], fmt="o" if a else "X", color=col, ms=4.5, lw=0.8)
        ax.axvline(0, color=S.NEUTRAL, lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([str(a) for a in g["alternative"]], fontsize=6)
        ax.set_xlabel("regret ($ per SLO unit, 95% CI)")
        robust = bool(r0)
        ax.set_title(f"({chr(97 + j)}) {hc[:10]}: {'robust' if robust else 'NOT robust'}", loc="left")
        panels[chr(97 + j)] = _ok(f"robust={robust}; {len(g) - 1} alternatives")
    if any(p["status"] == "ok" for p in panels.values()):
        S.legend_below(fig, [Line2D([], [], marker="o", ls="", color=S.CATEGORICAL[0]),
                             Line2D([], [], marker="X", ls="", color=S.CATEGORICAL[3])],
                       ["decision and regret sign agree with baseline", "disagrees"], ncol=2)
    fig.subplots_adjust(bottom=0.25)
    return _finish(ctx, fig, out_dir, "f7_robustness", title, panels, tables={"robustness": rob})


FIGURES: Dict[str, Callable[[Context, Path], dict]] = {"F1": f1, "F2": f2, "F3": f3, "F4": f4, "F5": f5, "F6": f6, "F7": f7}


def run(ctx: Context, out_dir: Path, which: List[str] = None, *, separate_variants=True) -> Dict[str, dict]:
    """Render the requested figures (default all). A figure that raises is replaced by an
    insufficient-data figure carrying the error, so one bad input never stops the pipeline."""
    S.apply()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    variants = ctx.df.get("variant", pd.Series("", index=ctx.df.index)).fillna("")
    if separate_variants and variants.nunique() > 1:
        for variant in sorted(variants.unique()):
            part = ctx.with_data(ctx.df.loc[variants.eq(variant)])
            label = variant or "default"
            safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in label)
            subdir = f"variant_{safe}"
            for key, prov in run(part, out_dir / subdir, which, separate_variants=False).items():
                res[f"{key} ({label})"] = dict(prov, files=[f"{subdir}/{f}" for f in prov["files"]])
        return res
    for k in which or list(FIGURES):
        fn = FIGURES[k.upper()]
        try:
            res[k.upper()] = fn(ctx, out_dir)
        except Exception as e:  # noqa: BLE001 — degrade, record and continue
            plt.close("all")
            fig, ax = plt.subplots(figsize=(S.COL_W * 1.3, 2.4))
            S.insufficient(ax, f"{type(e).__name__}: {e}", f"{k.upper()}")
            name = f"{k.lower()}_{fn.__name__}_error"
            res[k.upper()] = _finish(ctx, fig, out_dir, name, f"{k.upper()} (failed)", {"a": _none(f"{type(e).__name__}: {e}")},
                                     {"error": repr(e)})
    return res
