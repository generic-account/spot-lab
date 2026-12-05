"""Tables behind the figures and the Markdown report (one implementation, so both agree).

All cost ratios are ratios of sums over replications (arch §7.1); latency quantiles use complete request tables where available or
merged histograms; CIs are replication CIs (delta-method t for J, paired bootstrap for regret).
Every table carries an ``estimator`` label (``direct`` = §6.3 long-horizon, ``first-order`` =
§6.4) and, where it applies, ``measured_frac`` (share of priced work inside AISim's measured
ranges; < 1 means partly extrapolated timing).
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .. import estimators as E
from .. import hist as H
from .. import outputs as O
from ..stats import mean_ci_t, ratio_ci_delta
from .context import Context, policy_short

SPOT_CLASS_LABEL = {"1": "all spot", "mixed": "mixed spot", "0": "on-demand"}

ATTRS = ("family", "policy_variant", "spot_frac", "standby_n", "slice", "net_variant", "hazard", "burstiness",
         "process_name", "trace_file", "trace_semantics", "label")


def _first(g: pd.DataFrame, c: str):
    return g[c].iloc[0] if c in g.columns and len(g) else None


def _lat(g: pd.DataFrame, metric: str, q: float) -> float:
    col = f"hist_{metric}"
    if col not in g.columns:
        return math.nan
    return H.quantile(H.merge(json.loads(s) if isinstance(s, str) else {} for s in g[col]), q)


def request_latency(req: pd.DataFrame, metrics) -> dict:
    """Quantiles of counted completed requests, using the same population as summary.hist."""
    completed = req.loc[req["counted"].fillna(False) & req["status"].eq("completed")]
    return {f"{metric}_p{round(q * 100)}": completed[f"{metric}_s"].astype(float).quantile(q)
            for metric, q in metrics}


def _latencies(rows: pd.DataFrame, metrics) -> tuple[dict, str]:
    paths = rows.get("run_dir")
    if paths is not None and all(isinstance(p, str) for p in paths):
        dirs = [Path(p) for p in paths]
        def available(path):
            if (path / "outputs.json").is_file():
                return (path / "requests.parquet").is_file()
            return (path / "requests.jsonl.zst").is_file()

        if all(map(available, dirs)):
            cols = ["counted", "status", *dict.fromkeys(f"{metric}_s" for metric, _ in metrics)]
            frames = [O.load_requests(path, columns=cols) for path in dirs]
            if all(not frame.empty for frame in frames):
                return request_latency(pd.concat(frames, ignore_index=True), metrics), "request records"
    return {f"{metric}_p{round(q * 100)}": _lat(rows, metric, q) for metric, q in metrics}, "summary histograms"


def _cached(ctx: Context, key: str, fn):
    if key not in ctx._cache:
        ctx._cache[key] = fn()
    return ctx._cache[key]


def ledger_frame(ctx: Context) -> pd.DataFrame:
    """ctx.df in the estimators' column convention (planner keys, effective mode)."""
    def f():
        df = ctx.df.copy()
        df["meta_candidate_key"] = df["cand"]
        df["meta_cell"] = df["cell"]
        df["mode"] = df["eff_mode"]
        if "policy" not in df.columns:
            df["policy"] = ""
        if "split" not in df.columns:
            df["split"] = ""
        if "rep" not in df.columns:
            df["rep"] = np.arange(len(df))
        return df
    return _cached(ctx, "ledger_frame", f)


def universe(ctx: Context, cell: str) -> Optional[set]:
    """The cell's planned candidate universe (variant-restricted), None without a plan join."""
    plan = ctx.plan_index
    if plan is None or cell not in plan.cells:
        return None
    from ..coverage import variant_mapper

    df = ledger_frame(ctx)
    return plan.universe(cell, variant_of=variant_mapper(df, plan), variant=ctx.variant, df=df)


def cell_coverage(ctx: Context, cell: str, split: str, cands=None, *, slo=None):
    """`coverage.complete_per_rep` of the long-horizon rows of ``cell`` on ``split`` over the
    planned universe (or ``cands``; without a plan: the candidates observed at the cell)."""
    from ..coverage import complete_per_rep

    df = ledger_frame(ctx)
    if cands is None:
        u = universe(ctx, cell)
        cands = u if u is not None else set(df.loc[(df["mode"] == "long_horizon") & (df["meta_cell"] == cell), "cand"])
    plan = ctx.plan_index
    ffc = plan.ff_cell(cell) if plan is not None else None
    return complete_per_rep(df, "long_horizon", cell, cands, split, slo or ctx.slo, plan=plan if plan and cell in plan.cells else None,
                            ff_cell=ffc)


def _flag_complete(ctx: Context, t: pd.DataFrame, split: str) -> pd.DataFrame:
    """Adds ``complete`` / ``incomplete_reason`` / ``evidence`` per (cell, cand) row of a direct
    table: complete = every planned replication of the split present, ok, finite and
    seed-matched (results audit blocker 4). Rankings use complete rows only.

    ``evidence`` is "official" only for complete rows of a cell **the plan knows** (a plan for
    another cell proves nothing here) whose **whole ranking universe** is complete (a planned
    rival that is missing or incomplete could have been cheaper); else "exploratory" with the
    reason in ``evidence_reason`` (review of the audit fixes)."""
    if not len(t):
        return t
    t = t.copy()
    t["complete"], t["incomplete_reason"], t["evidence_reason"] = True, "", ""
    t["evidence"] = "exploratory"
    for cell, g in t.groupby("cell"):
        if split not in ("heldout", "selection"):
            t.loc[g.index, ["complete", "incomplete_reason"]] = [False, f"split {split}"]
            t.loc[g.index, "evidence_reason"] = f"split {split}"
            continue
        u = universe(ctx, cell)
        cov = cell_coverage(ctx, cell, split, cands=set(g["cand"]) if u is None else set(g["cand"]) | u)
        for i, c in zip(g.index, g["cand"]):
            if u is not None and c not in u:
                t.at[i, "complete"], t.at[i, "incomplete_reason"] = False, "not in the cell's planned universe"
            elif c in cov.incomplete:
                t.at[i, "complete"], t.at[i, "incomplete_reason"] = False, cov.incomplete[c]
        if u is None:
            why = "no plan join for this cell"
        else:
            bad = sorted(c for c in u if c in cov.incomplete)
            why = f"{len(bad)}/{len(u)} planned candidates of the cell incomplete" if bad else ""
        t.loc[g.index, "evidence_reason"] = why
        t.loc[g.index, "evidence"] = np.where(t.loc[g.index, "complete"].astype(bool) & (why == ""), "official", "exploratory")
    # Never carry a surviving-rep estimate on an excluded row (it must not be drawn or ranked).
    bad = ~t["complete"].astype(bool)
    for col in [c for c in t.columns if c in ("J", "Q", "J_lo", "J_hi", "J_gross") or c.endswith("_p99") or c.startswith(("J@", "Q@"))]:
        t.loc[bad, col] = math.nan
    return t


def cand_cell_table(ctx: Context, rows: pd.DataFrame, estimator: str) -> pd.DataFrame:
    """One row per (cell, candidate): J with delta-t CI, gross J (before refunds), refunded
    share, Q, latency quantiles, losses per replication, §6.3 usability flags."""
    slo = ctx.slo
    out = []
    if not len(rows) or slo is None:
        return pd.DataFrame()
    n_col = f"n_slo__{slo}"
    for (cell, cand), g in rows.groupby(["cell", "cand"], sort=True):
        est = ratio_ci_delta(g["cost"], g[n_col])
        n = float(g[n_col].sum())
        gross = float((g["cost"] + g.get("bill_refunded", 0.0)).sum())
        losses = float(g["provider_losses"].mean()) if "provider_losses" in g else math.nan
        cycles = float(pd.to_numeric(g["meta_regime_cycles"], errors="coerce").iloc[0]) if "meta_regime_cycles" in g else math.nan
        latency, method = _latencies(g, (("ttft", 0.5), ("ttft", 0.99), ("e2e", 0.99),
                                         ("tpot", 0.99), ("max_gap", 0.99)))
        rec = {"cell": cell, "cand": cand, "estimator": estimator, "n_reps": len(g), "J": est.value, "J_lo": est.lo,
               "J_hi": est.hi, "J_gross": gross / n if n > 0 else math.nan,
               "refunded_share": float(g.get("bill_refunded", pd.Series(0.0)).sum()) / gross if gross > 0 else math.nan,
               "Q": E.Q_of(g, slo), "losses_per_rep": losses, "regime_cycles": cycles,
               "realized_hazard": float(pd.to_numeric(g["realized_hazard"], errors="coerce").mean()) if "realized_hazard" in g else math.nan,
               "measured_frac": float(pd.to_numeric(g["measured_frac"], errors="coerce").mean()) if "measured_frac" in g else math.nan,
               **latency, "latency_method": method,
               "cost_per_rep": float(g["cost"].mean())}
        rec["usable"] = bool(losses >= E.LH_MIN_LOSSES and math.isfinite(cycles) and cycles >= E.LH_MIN_CYCLES)
        for o in ctx.ttft_overheads:
            c = f"n_slo__{slo}@ttft+{o:g}s"
            if o == 0 or c not in g or g[c].isna().any():
                continue
            no = float(g[c].sum())
            rec[f"J@ttft+{o:g}s"] = float(g["cost"].sum()) / no if no > 0 else math.nan
            rec[f"Q@ttft+{o:g}s"] = no / float(g["n_counted"].sum()) if g["n_counted"].sum() > 0 else math.nan
        if "ttft_overhead_method" in g:
            from ..sensitivity import method_label

            rec["ttft_overhead_method"] = method_label(g["ttft_overhead_method"])
        for a in ATTRS:
            rec[a] = _first(g, a)
        out.append(rec)
    return pd.DataFrame(out)


def direct(ctx: Context) -> Tuple[pd.DataFrame, str]:
    def f():
        rows, split = ctx.rows("long_horizon")
        if split == "heldout" and ctx.slo is not None:
            df = ledger_frame(ctx)
            validated = []
            for cell, group in rows.groupby("cell"):
                cov = cell_coverage(ctx, cell, split, cands=set(group["cand"]))
                validated.append(df.iloc[cov.row_positions])
                # Keep incomplete candidates visible for the exclusion records.
                validated.append(group[group["cand"].isin(cov.incomplete)])
            rows = pd.concat(validated, ignore_index=True)
        return _flag_complete(ctx, cand_cell_table(ctx, rows, "direct"), split), split
    return _cached(ctx, "direct", f)


def trace(ctx: Context) -> Tuple[pd.DataFrame, str]:
    def f():
        rows, split = ctx.rows("trace")
        return cand_cell_table(ctx, rows, "direct (trace replay)"), split
    return _cached(ctx, "trace", f)


def failure_free(ctx: Context) -> Tuple[pd.DataFrame, str]:
    def f():
        rows, split = ctx.rows("failure_free", prefer_split="selection")
        return cand_cell_table(ctx, rows, "failure-free"), split
    return _cached(ctx, "ff", f)


def first_order(ctx: Context) -> Tuple[pd.DataFrame, str]:
    """§6.4 first-order points (needs the plan's cells and r_k). Returns (table, note)."""
    def f():
        ec = ctx.ok[ctx.ok["eff_mode"] == "event_conditioned"] if len(ctx.ok) else ctx.ok
        if not len(ec):
            return pd.DataFrame(), "no event-conditioned runs"
        if ctx.plan_dir is None:
            return pd.DataFrame(), "event-conditioned runs present but no plan dir (plan.json cells)"
        try:
            cells = json.loads((ctx.plan_dir / "plan.json").read_text())["cells"]
            rk_of = E.rk_lookup(ctx.plan_dir, ctx.refstats, ctx.analytic_rk)
            split = "heldout" if (ec["split"] == "heldout").any() else "selection"
            df = ctx.df.copy()
            df["meta_candidate_key"] = df["cand"]
            fo = E.first_order_table(df, cells, rk_of, ctx.slo, split=split, resamples=min(ctx.resamples, 1000))
        except (E.RefStatsError, KeyError, OSError, ValueError) as e:
            return pd.DataFrame(), f"first-order estimator unavailable: {str(e).splitlines()[0]}"
        if not len(fo):
            return fo, "no (cell, candidate) with both failure-free runs, pairs and r_k"
        h = {c["key"]: c.get("h_per_instance_day") for c in cells}
        fo["hazard"] = fo["cell"].map(h).astype(float)
        attrs = ctx.df.drop_duplicates("cand").set_index("cand")
        for a in ("family", "policy_variant", "spot_frac", "standby_n", "slice", "measured_frac"):
            if a in attrs:
                fo[a] = fo["meta_candidate_key"].map(attrs[a]) if "meta_candidate_key" in fo else fo["cand"].map(attrs[a])
        fo = fo.rename(columns={"meta_candidate_key": "cand"})
        return fo, f"first-order ({split} split)"
    return _cached(ctx, "fo", f)


def overhead_method(t: pd.DataFrame) -> str:
    """Combined label of the TTFT-overhead method over a table's rows (exact / approximate)."""
    from ..sensitivity import method_label

    if "ttft_overhead_method" not in t:
        return "unavailable"
    labels = set(t["ttft_overhead_method"].dropna())
    if not labels or labels == {"unavailable"}:
        return "unavailable"
    if len(labels) == 1:
        return labels.pop()
    return method_label(["per-request", "histogram (approximate)"])


def slice_labels(ctx: Context, slices) -> dict:
    """Readable slice names: planner axes whose values differ between the slices (k=v), else the
    network variant (runs without planner meta), else a short hash."""
    df = ctx.df[ctx.df["slice"].isin(slices)]
    axes = [c for c in df.columns if c.startswith("axis_") and not c.startswith("axis_environment.h_")]
    out = {}
    if axes and df.get("meta_cell", pd.Series(dtype=object)).notna().any():
        first = df.groupby("slice")[axes].first()
        diff = [a for a in axes if first[a].map(str).nunique() > 1]
        for s in slices:
            out[s] = ", ".join(f"{a[5:].split('.')[-1]}={first.loc[s, a]}" for a in diff) if s in first.index and diff else "all runs"
    for s in slices:
        if s in out:
            continue
        g = df[df["slice"] == s]
        nv = sorted(set(g["net_variant"].dropna())) if "net_variant" in g else []
        out[s] = (nv[0] if len(nv) == 1 else str(s)[:14]) if len(slices) > 1 else "all runs"
    if len(set(out.values())) < len(out):
        out = {s: f"{v} [{str(s)[-6:]}]" for s, v in out.items()}
    return out


def best_per(t: pd.DataFrame, keys: List[str], q_min: float) -> pd.DataFrame:
    """Per ``keys`` the candidate with minimal J subject to Q ≥ q_min (``feasible`` False and
    minimal J when none satisfies it)."""
    if not len(t):
        return t
    if "complete" in t.columns:  # never rank a candidate on its surviving replications
        t = t[~t["complete"].eq(False)]
    out = []
    for _, g in t.groupby(keys, sort=True, dropna=False):
        ok = g[(g["Q"] >= q_min) & g["J"].notna()]
        pick = (ok if len(ok) else g).sort_values(["J", "cand"], na_position="last").iloc[0].copy()
        pick["feasible"] = bool(len(ok))
        pick["n_in_group"] = len(g)
        out.append(pick)
    return pd.DataFrame(out).reset_index(drop=True)


def envelope_family_label(spot_class: str, standby_n: int, policy_label: str) -> str:
    """Human-readable F1 curve label for an ``E.f1_envelope`` (spot_class, standby_n, policy_label) class."""
    if policy_label == "all_on_demand":
        return "all on-demand (failure-free)"
    if "@" in policy_label:
        p, ra = policy_label.split("@", 1)
        pv = f"{policy_short(p)} @{ra}"
    else:
        pv = policy_short(policy_label)
    parts = [pv]
    if spot_class in SPOT_CLASS_LABEL:
        parts.append(SPOT_CLASS_LABEL[spot_class])
    elif spot_class:
        parts.append(f"spot {spot_class}")
    parts.append(f"standby {int(standby_n)}")
    return ", ".join(parts)


def f1_envelope_seeds(ctx: Context) -> dict:
    """Selection and held-out replication indices and seeds seen by ``E.f1_envelope``."""
    empty = {"selection_reps": [], "heldout_reps": [], "selection_seeds": [], "heldout_seeds": []}
    if not len(ctx.df):
        return empty
    ok = ctx.ok
    ok = ok[ok["eff_mode"].isin(["long_horizon", "failure_free"])] if len(ok) else ok
    if not len(ok) or "split" not in ok.columns:
        return empty

    def _reps(sub: pd.DataFrame) -> List[int]:
        if "rep" not in sub.columns or not len(sub):
            return []
        vals = pd.to_numeric(sub["rep"], errors="coerce").dropna().astype(int).unique()
        return sorted(int(v) for v in vals)

    def _seeds(sub: pd.DataFrame) -> List[str]:
        if "rep_seed" not in sub.columns or not len(sub):
            return []
        vals = [str(v) for v in sub["rep_seed"].dropna().unique() if str(v) not in ("", "nan", "None")]
        return sorted(set(vals))

    sel = ok[ok["split"] == "selection"]
    ho = ok[ok["split"] == "heldout"]
    return {
        "selection_reps": _reps(sel),
        "heldout_reps": _reps(ho),
        "selection_seeds": _seeds(sel),
        "heldout_seeds": _seeds(ho),
    }


def f1_envelope(ctx: Context) -> pd.DataFrame:
    """F1 envelopes via ``E.f1_envelope`` (search-v3 §3.12: chosen on selection reps, evaluated on
    held-out reps), joined with cell metadata (slice, hazard, paired ff_cell) and held-out display
    diagnostics (J_gross, refunded_share, §6.3 usability, TTFT-overhead sensitivity) for the
    chosen candidate. Core envelope columns come verbatim from ``E.f1_envelope``."""
    def f():
        if not len(ctx.df) or ctx.slo is None:
            return pd.DataFrame()
        df = ledger_frame(ctx)
        env = E.f1_envelope(df, ctx.slo, ctx.q_min, plan=ctx.plan_index, variant=ctx.variant)
        if not len(env):
            return env
        ok = df[df["status"].astype(str).eq("ok")]
        cell_cols = [c for c in ("slice", "hazard", "meta_ff_cell") if c in ok.columns]
        # Cell metadata from native rows (a substituted spot-free row carries its failure cell's
        # hazard too, but native rows are the reference).
        nat = ok[~ok["spot_free_substitute"].fillna(False).astype(bool)] if "spot_free_substitute" in ok else ok
        cmeta = nat.groupby(["mode", "meta_cell"], sort=False)[cell_cols].first().reset_index().rename(
            columns={"meta_cell": "cell", "meta_ff_cell": "ff_cell"})
        env = env.merge(cmeta, on=["mode", "cell"], how="left")
        if "ff_cell" not in env.columns:
            env["ff_cell"] = None
        env["envelope_family"] = [
            envelope_family_label(str(sc), int(sb), str(pl))
            for sc, sb, pl in zip(env["spot_class"], env["standby_n"], env["policy_label"])
        ]
        # Held-out display diagnostics strictly on split == "heldout" for the chosen candidate.
        ho_parts = []
        for mode, est_name in (("long_horizon", "direct"), ("failure_free", "failure-free")):
            ho = ok[(ok["mode"] == mode) & (ok["split"] == "heldout")]
            if not len(ho):
                continue
            tab = cand_cell_table(ctx, ho, est_name)
            if not len(tab):
                continue
            keep = [c for c in ("J_gross", "refunded_share", "usable", "losses_per_rep", "regime_cycles",
                                "measured_frac", "ttft_overhead_method") if c in tab.columns]
            keep += [c for c in tab.columns if c.startswith("J@ttft+") or c.startswith("Q@ttft+")]
            part = tab[["cell", "cand", *keep]].rename(columns={"cand": "chosen"})
            part["mode"] = mode
            ho_parts.append(part)
        if ho_parts:
            supp = pd.concat(ho_parts, ignore_index=True)
            env = env.merge(supp, on=["mode", "cell", "chosen"], how="left")
        for col, default in (("J_gross", math.nan), ("refunded_share", math.nan), ("usable", False),
                             ("losses_per_rep", math.nan), ("regime_cycles", math.nan), ("measured_frac", math.nan)):
            if col not in env.columns:
                env[col] = default
        env["usable"] = env["usable"].fillna(False).astype(bool)
        return env
    return _cached(ctx, "f1_envelope", f)


# ------------------------------------------------------------------------------ regret / Pareto
def failure_cells(ctx: Context) -> pd.DataFrame:
    """Failure cells with ok long-horizon rows, plus (with a plan join) every planned failure cell
    without any, so a cell where every run failed is reported as insufficient coverage instead of
    vanishing (``planned_no_rows``; review of the audit fixes)."""
    cols = ["cell", "hazard", "burstiness", "slice", "alt", "n_cands", "has_ff_cell", "planned_no_rows"]
    rows = ctx.ok[ctx.ok["eff_mode"] == "long_horizon"] if len(ctx.ok) else ctx.ok
    if len(rows):
        g = rows.groupby("cell")
        t = pd.DataFrame({
            "hazard": g["hazard"].first(), "burstiness": g["burstiness"].first(), "slice": g["slice"].first(),
            "alt": g["meta_robustness_alt"].first() if "meta_robustness_alt" in rows else "",
            "n_cands": g["cand"].nunique(),
            "has_ff_cell": g["meta_ff_cell"].apply(lambda s: s.notna().any()) if "meta_ff_cell" in rows else False,
        }).reset_index()
        t["alt"] = t["alt"].fillna("")
        t["planned_no_rows"] = False
    else:
        t = pd.DataFrame(columns=cols)
    plan = ctx.plan_index
    if plan is not None:
        extra = []
        for c in plan.failure_cells():
            if c in set(t["cell"]):
                continue
            if ctx.variant is not None and not universe(ctx, c):
                continue  # planned, but not for this variant partition
            info = plan.cells[c]
            extra.append({"cell": c, "hazard": info.get("hazard"), "burstiness": math.nan, "slice": f"planned:{c}",
                          "alt": info.get("alt") or "", "n_cands": 0, "has_ff_cell": info.get("ff_cell") is not None,
                          "planned_no_rows": True})
        if extra:
            t = pd.concat([t, pd.DataFrame(extra)], ignore_index=True)
    return t[cols] if len(t) else pd.DataFrame(columns=cols)


def regret(ctx: Context) -> Tuple[pd.DataFrame, List[str]]:
    """Regret of the failure-agnostic choice per failure cell (arch §7.3); notes explain why a
    cell has no estimate."""
    def f():
        cells = failure_cells(ctx)
        notes = []
        out = []
        if not len(cells):
            return pd.DataFrame(), ["no long-horizon (direct) runs"]
        df = ledger_frame(ctx)
        plan = ctx.plan_index
        for _, c in cells.iterrows():
            if c["alt"]:
                continue
            if not c["has_ff_cell"]:
                notes.append(f"cell {c['cell']}: no paired failure-free cell (planner meta ff_cell)")
                continue
            try:
                p = plan if plan is not None and c["cell"] in plan.cells else None
                r = E.regret(df, c["cell"], ctx.slo, ctx.q_min, resamples=ctx.resamples, plan=p,
                             universe=universe(ctx, c["cell"]) if p is not None else None)
            except (KeyError, ValueError, IndexError) as e:
                notes.append(f"cell {c['cell']}: {e}")
                continue
            d = r.as_dict()
            d.update(hazard=c["hazard"], burstiness=c["burstiness"], slice=c["slice"],
                     coverage_status="insufficient coverage: no ok failure runs at this planned cell"
                     if bool(c.get("planned_no_rows")) else "")
            if r.notes:
                notes.append(f"cell {c['cell']}: {'; '.join(r.notes)}")
            out.append(d)
        return pd.DataFrame(out), notes
    return _cached(ctx, "regret", f)


def pareto_cell(ctx: Context, cell: str, latency: str = "ttft_p99") -> pd.DataFrame:
    """Pareto front (J min, latency min, Q max; Q ≥ q_min) over the cell's candidates with
    complete matched held-out replications (results audit blocker 4). Incomplete candidates and
    planned candidates without any row are listed with ``excluded_reason`` and never ranked."""
    from .. import pareto as P

    t, _ = direct(ctx)
    t = t[t["cell"] == cell].copy()
    u = universe(ctx, cell)
    if u is not None:
        missing = sorted(u - set(t["cand"]))
        if missing:
            cov = cell_coverage(ctx, cell, "heldout", cands=missing)
            extra = pd.DataFrame({"cell": cell, "cand": missing, "label": [m[:8] for m in missing], "complete": False,
                                  "incomplete_reason": [cov.incomplete.get(m, "no rows") for m in missing],
                                  "J": math.nan, "Q": math.nan, latency: math.nan,
                                  "hazard": t["hazard"].iloc[0] if len(t) else math.nan})
            t = pd.concat([t, extra], ignore_index=True)
    if not len(t):
        return t
    if "complete" not in t.columns:
        t["complete"], t["incomplete_reason"] = True, ""
    ok = t["complete"].fillna(False).astype(bool)
    ranked = P.front(t[ok], {"J": "min", latency: "min", "Q": "max"}, {"Q": (">=", ctx.q_min)}) if ok.any() else t[ok]
    rest = t[~ok].assign(pareto=False, feasible=False, excluded_reason=t.loc[~ok, "incomplete_reason"])
    out = pd.concat([ranked.assign(excluded_reason=""), rest], ignore_index=True)
    return out


def pareto_cells(ctx: Context) -> List[str]:
    """Two cells for the Pareto panels: the requested hazards (closest), else the lowest and the
    highest hazard among direct cells with ≥ 2 candidates (most candidates wins ties)."""
    t, _ = direct(ctx)
    if not len(t):
        return []
    c = t.groupby("cell").agg(hazard=("hazard", "first"), n=("cand", "nunique"), alt=("label", "first")).reset_index()
    c = c[c["hazard"].notna() & (c["hazard"] > 0)]
    multi = c[c["n"] >= 2]
    c = multi if len(multi) else c
    if not len(c):
        return []
    picks = []
    targets = ctx.pareto_hazards or [c["hazard"].min(), c["hazard"].max()]
    for h in targets:
        d = c.assign(dist=(np.log(c["hazard"]) - math.log(h)).abs()).sort_values(["dist", "n", "cell"], ascending=[True, False, True])
        pick = d.iloc[0]["cell"]
        if pick not in picks:
            picks.append(pick)
    return picks


# ------------------------------------------------------------------------------ F3
def _base_cell_of(ctx: Context) -> dict:
    """Event cell → its base arms' cell (plan.json ``ec_cell`` → ``ec_base_cell``)."""
    out = {}
    if ctx.plan_dir is not None and (Path(ctx.plan_dir) / "plan.json").is_file():
        for c in json.loads((Path(ctx.plan_dir) / "plan.json").read_text()).get("cells") or []:
            if c.get("ec_cell"):
                out[c["ec_cell"]] = c.get("ec_base_cell") or c["ec_cell"]
    return out


def pairs(ctx: Context) -> pd.DataFrame:
    """Event-conditioned pairs: ΔC, ΔN_SLO, Δ(1−Q) and Δ latency quantiles (event − base).

    One record per **event arm**: each event is paired with the base arm of the same pair_id in
    its own cell's base cell (several hazard cells share one hazard-free base cell and its
    pair_ids; results audit). Identical base records (same run key, e.g. one run in two ledgers)
    are deduplicated; the base must share the event's draw identity (rep, split, seed). An event
    with no base, conflicting bases or a mismatched draw is not paired; ``.attrs["excluded"]``
    lists it with the reason (review of the audit fixes: nothing is dropped silently)."""
    from ..coverage import _s

    excluded: List[dict] = []
    empty = pd.DataFrame()
    empty.attrs["excluded"] = excluded
    if not len(ctx.ok) or "pair_id" not in ctx.ok or ctx.slo is None:
        return empty
    ec = ctx.ok[(ctx.ok["eff_mode"] == "event_conditioned") & ctx.ok["pair_id"].notna()]
    if not len(ec):
        return empty
    n_col = f"n_slo__{ctx.slo}"
    base_of = _base_cell_of(ctx)
    bases = ec[ec["arm"] == "base"]
    run_key = next((k for k in ("planner_key", "run_id", "run_dir") if k in ec.columns), None)
    draw = ["rep", "split", "rep_seed"]
    operands = ["cost", "n_counted", n_col, "hist_ttft", "hist_max_gap", "hist_e2e"]
    comparison = [k for k in draw + operands + ["cell", "k", "t0_index"] if k in ec.columns]
    out = []
    for _, e in ec[ec["arm"] == "event"].sort_values(["cell", "pair_id", "cand"]).iterrows():
        b = bases[(bases["pair_id"] == e["pair_id"]) & (bases["cand"] == e["cand"])]
        bc = base_of.get(e["cell"])
        if bc is not None:
            b = b[b["cell"] == bc]
        if run_key is not None and len(b) > 1 and b[run_key].notna().all():
            b = b.drop_duplicates(subset=[run_key, *comparison])
        why = None
        if len(b) == 0:
            why = "no base arm" + (f" in base cell {bc}" if bc is not None else "")
        elif len(b) > 1:
            why = f"{len(b)} conflicting base arms"
        else:
            base = b.iloc[0]
            bad = [k for k in draw if _s(e.get(k)) is None or _s(e.get(k)) != _s(base.get(k))]
            if bad:
                why = "base draw differs from the event's: " + ", ".join(
                    f"{k} (base={base.get(k)}, event={e.get(k)})" for k in bad)
        if why is not None:
            excluded.append({"pair_id": str(e["pair_id"]), "cand": str(e["cand"]), "cell": str(e["cell"]),
                             "k": int(e["k"]) if pd.notna(e.get("k")) else None, "reason": why})
            continue
        b = b.iloc[0]
        pid = e["pair_id"]
        rec = {"pair_id": pid, "k": int(e["k"]), "cand": e["cand"], "cell": e["cell"], "split": e["split"],
               "dC": e["cost"] - b["cost"], "dN": e[n_col] - b[n_col],
               "dFail": (e["n_counted"] - e[n_col]) - (b["n_counted"] - b[n_col])}
        metrics = tuple((m, 0.99) for m in ("ttft", "max_gap", "e2e"))
        event_latency, event_method = _latencies(e.to_frame().T, metrics)
        base_latency, base_method = _latencies(b.to_frame().T, metrics)
        rec["latency_method"] = event_method if event_method == base_method else "summary histograms"
        for metric, q in metrics:
            key = f"{metric}_p99"
            if event_method == base_method:
                rec[f"d_{key}"] = event_latency[key] - base_latency[key]
            else:
                rec[f"d_{key}"] = _lat(e.to_frame().T, metric, q) - _lat(b.to_frame().T, metric, q)
        for a in ("family", "policy_variant", "net_variant", "standby_n"):
            rec[a] = e.get(a)
        out.append(rec)
    res = pd.DataFrame(out)
    res.attrs["excluded"] = excluded
    return res


def pairs_by_k(p: pd.DataFrame, by: Tuple[str, ...] = ("policy_variant",)) -> pd.DataFrame:
    out = []
    if not len(p):
        return pd.DataFrame()
    for key, g in p.groupby(list(by) + ["k"], sort=True):
        rec = dict(zip(list(by) + ["k"], key if isinstance(key, tuple) else (key,)))
        for c in ("dC", "dN", "dFail", "d_ttft_p99", "d_max_gap_p99"):
            est = mean_ci_t(g[c].to_numpy(float))
            rec.update({c: est.value, f"{c}_lo": est.lo, f"{c}_hi": est.hi})
        rec["n_pairs"] = len(g)
        out.append(rec)
    return pd.DataFrame(out)


def clusters(ctx: Context) -> pd.DataFrame:
    """One row per shock cluster (analysis.recovery) of every failure run, with run attributes."""
    def f():
        rows = ctx.ok[ctx.ok["eff_mode"].isin(["long_horizon", "trace", "event_conditioned", "event_unpaired"])] if len(ctx.ok) else ctx.ok
        out = []
        if "recovery" not in rows:
            return pd.DataFrame()
        for _, r in rows.iterrows():
            if not isinstance(r["recovery"], str):
                continue
            if r["eff_mode"] == "event_conditioned" and r.get("arm") != "event":
                continue
            for c in json.loads(r["recovery"]):
                d = {k: c[k] for k in ("t_kill_s", "k", "k_serving", "recovery_s", "notice_to_ready_s", "lost_capacity_s", "censored")}
                # Older ledgers (built before the field existed) carry timestamp-paired promotions.
                d["promotion_attribution"] = c.get("promotion_attribution", "timestamp (legacy records)")
                for k in ("t_warm_s", "t_end_s"):
                    d[k] = r.get(k)
                d.update(cand=r["cand"], cell=r["cell"], eff_mode=r["eff_mode"], run=r["label"],
                         **{a: r.get(a) for a in ("family", "policy_variant", "net_variant", "hazard")})
                out.append(d)
        return pd.DataFrame(out)
    return _cached(ctx, "clusters", f)


# ------------------------------------------------------------------------------ F4
def regime_label(t: pd.DataFrame) -> pd.Series:
    """Human label per row: failure-free / h=… / trace …; disambiguated by net variant or cell."""
    lab = []
    for _, r in t.iterrows():
        if r.get("estimator") == "failure-free" or r.get("hazard") == 0:
            s = "failure-free"
        elif r.get("process_name") == "trace" or str(r.get("estimator", "")).startswith("direct (trace"):
            tf = str(r.get("trace_file") or "trace")
            tf = re.sub(r"^skypilot_", "", tf).replace("_", " ")
            s = f"trace {tf}"
        else:
            s = f"h={r['hazard']:g}/day" if pd.notna(r.get("hazard")) else str(r["cell"])[:10]
        lab.append(s)
    lab = pd.Series(lab, index=t.index)
    # disambiguate labels shared by several cells
    for s, g in t.groupby(lab):
        if g["cell"].nunique() > 1:
            for cell, gg in g.groupby("cell"):
                nv = gg["net_variant"].iloc[0] if "net_variant" in gg else ""
                lab[gg.index] = f"{s}\n{nv}" if nv else f"{s}\n{cell[:8]}"
            if lab[g.index].nunique() < g["cell"].nunique():
                for cell, gg in g.groupby("cell"):
                    lab[gg.index] = f"{s}\n{cell[:12]}"
    return lab


def policy_table(ctx: Context) -> pd.DataFrame:
    """Per regime (cell) and policy variant (policy × replace_at) the best feasible candidate."""
    def f():
        parts = [direct(ctx)[0], trace(ctx)[0], failure_free(ctx)[0]]
        t = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else pd.DataFrame()
        if not len(t):
            return t
        t = best_per(t, ["cell", "policy_variant"], ctx.q_min)
        t["regime"] = regime_label(t)
        return t
    return _cached(ctx, "policy", f)


# ------------------------------------------------------------------------------ F5
def _rel(a: float, b: float) -> float:
    return (a - b) / b if b else math.nan


def _summary_verdicts(root: Path) -> dict:
    """{(tuple dir, run code): verdict} parsed from data/validation/SUMMARY.md (best effort)."""
    p = root / "SUMMARY.md"
    if not p.exists():
        return {}
    out, tup = {}, None
    for line in p.read_text().splitlines():
        if not line.startswith("|") or line.startswith("|---"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 3:
            continue
        m = re.search(r"`(ff-[^`]+)`", cells[0])
        if m:
            tup = m.group(1)
        code = cells[1].split()[0] if cells[1] else ""
        if tup and code:
            out[(tup, code)] = cells[-1].replace("**", "")
    return out


def validation(data_root: Optional[Path]) -> pd.DataFrame:
    """IL vs AISim per validation run (``comparison.json``): signed relative errors (%) of the
    mean and p99 of TTFT, TPOT and E2E, plus the SUMMARY.md verdict."""
    if data_root is None or not (data_root / "validation").exists():
        return pd.DataFrame()
    root = data_root / "validation"
    verdicts = _summary_verdicts(root)
    out = []
    for cj in sorted(root.glob("*/*/comparison.json")):
        try:
            c = json.loads(cj.read_text())
        except (OSError, ValueError):
            continue
        tup, run = cj.parent.parent.name, cj.parent.name
        code = run.split("-")[0]
        canonical = not re.search(r"-(p\d+|fullseq|retain\d+)$", run)  # SUMMARY.md rows name the base runs
        rec = {"tuple": tup, "run": run, "requests": c.get("requests"),
               "verdict": verdicts.get((tup, code), "") if canonical else "",
               "mode": "state" if "state" in run or code in ("d1", "d2", "x1", "e1") else "plain"}
        for m in ("ttft_s", "tpot_s", "e2e_s"):
            a, i = (c.get("aisim") or {}).get(m) or {}, (c.get("il") or {}).get(m) or {}
            rec[f"{m[:-2]}_mean_pct"] = 100 * _rel(i.get("mean", math.nan), a.get("mean", math.nan))
            rec[f"{m[:-2]}_p99_pct"] = 100 * _rel(i.get("p99", math.nan), a.get("p99", math.nan))
        means = [abs(rec[f"{m}_mean_pct"]) for m in ("ttft", "tpot", "e2e") if math.isfinite(rec[f"{m}_mean_pct"])]
        if not means:
            continue  # comparison without per-metric summaries (e.g. session-level runs)
        rec["max_abs_mean_pct"] = max(means)
        rec["consistency"] = "consistent (≤1%)" if max(means) <= 1.0 else ("small gap (≤5%)" if max(means) <= 5.0 else "gap (>5%)")
        out.append(rec)
    return pd.DataFrame(out)


def metric_group(m: str) -> str:
    m = str(m).lower()
    if "ttft" in m:
        return "TTFT"
    if "tpot" in m or "itl" in m:
        return "TPOT/ITL"
    if "tok_s" in m or "throughput" in m:
        return "throughput"
    return "other"


def benchmarks(data_root: Optional[Path]) -> Tuple[pd.DataFrame, str]:
    """Independent benchmark points from ``data/validation/benchmarks/*.json`` (another
    agent's output; schema-tolerant). Any dict holding a measured value and a simulated /
    predicted one becomes a point. Returns (table, note)."""
    if data_root is None:
        return pd.DataFrame(), "no data root"
    d = data_root / "validation" / "benchmarks"
    files = sorted(d.glob("*.json")) if d.exists() else []
    if not files:
        return pd.DataFrame(), f"no benchmark files in {d}"
    MEAS = ("measured", "observed", "benchmark", "reference", "actual")
    SIM = ("simulated", "predicted", "spotlab", "il", "sim", "model")
    out = []

    def num(x):
        if isinstance(x, (int, float)) and math.isfinite(x):
            return float(x)
        if isinstance(x, dict):
            for k in ("value", "mean", "p50"):
                if isinstance(x.get(k), (int, float)):
                    return float(x[k])
        return None

    def walk(o, path, src):
        if isinstance(o, dict):
            mk = next((k for k in o if k.lower() in MEAS and num(o[k]) is not None), None)
            sk = next((k for k in o if k.lower() in SIM and num(o[k]) is not None), None)
            if mk and sk:
                out.append({"source": src, "name": str(o.get("name") or o.get("id") or "/".join(path)),
                            "metric": str(o.get("metric") or (path[-1] if path else "")), "unit": o.get("unit", ""),
                            "measured": num(o[mk]), "simulated": num(o[sk])})
                return
            for k, v in o.items():
                walk(v, path + [str(k)], src)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, path + [str(i)], src)

    for f in files:
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        pts = d.get("points") if isinstance(d, dict) else None
        if isinstance(pts, list) and pts and isinstance(pts[0], dict) and "published" in pts[0]:
            # benchmark-validation schema (tools/validation/bench): published vs SpotLab and AISim
            for p in pts:
                pub = num(p.get("published"))
                if pub is None:
                    continue
                cls = p.get("class") or []
                cls = "+".join(cls) if isinstance(cls, list) else str(cls)
                for engine, key in (("SpotLab", "simulated_spotlab"), ("AISim", "simulated_aisim")):
                    sim = num(p.get(key))
                    if sim is None:
                        continue
                    out.append({"source": f.stem, "name": p.get("id", ""), "scenario": p.get("scenario"), "tuple": p.get("tuple"),
                                "metric": p.get("metric", ""), "unit": p.get("unit", ""), "engine": engine,
                                "class": cls or "none", "uncertain": bool(p.get("uncertain")), "measured": pub,
                                "simulated": sim})
            continue
        walk(d, [], f.stem)
    t = pd.DataFrame(out)
    if len(t):
        if "engine" not in t:
            t["engine"] = "SpotLab"
        t["engine"] = t["engine"].fillna("SpotLab")
        t["class"] = t.get("class", pd.Series("none", index=t.index)).fillna("none")
        t["rel_err_pct"] = 100 * (t["simulated"] - t["measured"]) / t["measured"].replace(0, np.nan)
        t["metric_group"] = t["metric"].map(metric_group)
    if not len(t):
        return t, f"{len(files)} files, no measured/simulated pairs found"
    return t, f"{t['name'].nunique()} published metric points ({len(t)} engine predictions) from {len(files)} files"


def overlap_gap(ctx: Context) -> pd.DataFrame:
    """Ĉ_direct − Ĉ_first-order in the overlap band (arch §6.4, F5), as J gap with an approximate
    CI (independent half-widths combined in quadrature; labelled)."""
    d, _ = direct(ctx)
    fo, _ = first_order(ctx)
    if not len(d) or not len(fo):
        return pd.DataFrame()
    m = d.merge(fo[["cell", "cand", "J", "J_lo", "J_hi"]], on=["cell", "cand"], suffixes=("_direct", "_fo"))
    if not len(m):
        return m
    hw = np.sqrt(((m["J_hi_direct"] - m["J_lo_direct"]) / 2) ** 2 + ((m["J_hi_fo"] - m["J_lo_fo"]) / 2) ** 2)
    m["gap"] = m["J_direct"] - m["J_fo"]
    m["gap_lo"], m["gap_hi"] = m["gap"] - hw, m["gap"] + hw
    m["gap_rel"] = m["gap"] / m["J_fo"]
    m["ci_method"] = "quadrature of independent CIs (approximate)"
    return m


def bill_reconciliation(role: pd.DataFrame, fleet: pd.DataFrame, cost: float) -> bool:
    """Compare the final attributed bill with the recorded total."""
    role_in = role.loc[role["in_window"]]
    fleet_in = fleet.loc[fleet["in_window"]]
    attributed = role_in["cost_total_usd"].sum() + fleet_in["transfer_usd"].sum()
    return not role_in.empty and not fleet_in.empty and bool(np.isclose(attributed, cost, rtol=1e-9, atol=1e-9))


def invariants(ctx: Context) -> pd.DataFrame:
    """Ledger-level accounting invariants (arch §9) on ok rows."""
    r = ctx.ok
    if not len(r):
        return pd.DataFrame()
    rows = []

    def add(name, mask):
        mask = pd.Series(mask, index=r.index).fillna(False).astype(bool)
        rows.append({"invariant": name, "runs": len(r), "pass": int(mask.sum()), "fail": int((~mask).sum())})

    # bill.total includes itemized transfer (ledger BILL_KEYS; absent / 0 in older summaries).
    items = (sum(r.get(f"bill_{k}", 0.0) for k in ("serving", "idle", "standby", "startup", "noticed", "transfer"))
             - r.get("bill_refunded", 0.0))
    add("bill items − refunds = total (|Δ| ≤ 1e-6·total + 1e-9)", (items - r["bill_total"]).abs() <= 1e-6 * r["bill_total"].abs() + 1e-9)
    if ctx.slo:
        add(f"0 ≤ n_slo({ctx.slo}) ≤ n_counted", (r[f"n_slo__{ctx.slo}"] >= 0) & (r[f"n_slo__{ctx.slo}"] <= r["n_counted"]))
    add("completed tokens ≤ offered tokens", r["completed_tokens"] <= r["offered_tokens"])
    if "daily" in r:
        dsum = r["daily"].map(lambda s: sum(math.nan if b.get("cost") is None and "cost" in b else b.get("cost", 0.0) for b in json.loads(s)) if isinstance(s, str) else math.nan)
        add("Σ daily cost = window cost", (dsum - r["cost"]).abs() <= 1e-6 * r["cost"].abs() + 1e-9)
    ff = r[r["eff_mode"] == "failure_free"]
    if len(ff) and "provider_losses" in ff:
        rows.append({"invariant": "failure-free runs have no provider losses", "runs": len(ff),
                     "pass": int((ff["provider_losses"] == 0).sum()), "fail": int((ff["provider_losses"] != 0).sum())})
    checks = []
    if "run_dir" in r:
        for row in r.itertuples():
            directory = getattr(row, "run_dir", None)
            if not isinstance(directory, str) or pd.notna(getattr(row, "rebilled_from", None)):
                continue
            path = Path(directory)
            if (path / "outputs.json").is_file():
                role = O.load_timeseries(path, "role", columns=["in_window", "cost_total_usd"])
                fleet = O.load_timeseries(path, "fleet", columns=["in_window", "transfer_usd"])
                if not role.empty and not fleet.empty:
                    checks.append(bill_reconciliation(role, fleet, row.cost))
    if checks:
        rows.append({"invariant": "final_bill_split.v1 + transfers = window cost",
                     "runs": len(checks), "pass": sum(checks), "fail": len(checks) - sum(checks)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------ F6
PC_STATS = ("losses", "loss_bins", "bins_ge2", "frac_losses_in_multi_bins", "fano_1h", "max_hourly", "B_adjacent_bins")


def predictive(data_root: Optional[Path]) -> pd.DataFrame:
    """Fitted-model predictive check (data/env/predictive_check_*.json): per AZ × statistic ×
    variant, simulated mean and 90% band relative to the observed value."""
    if data_root is None:
        return pd.DataFrame()
    out = []
    for fname, variants in (("predictive_check_insample.json", ("conditional", "dynamic")),
                            ("predictive_check_loao.json", ("transfer", "dynamic"))):
        p = data_root / "env" / fname
        if not p.exists():
            continue
        try:
            res = json.loads(p.read_text()).get("results") or {}
        except (OSError, ValueError):
            continue
        check = "in-sample" if "insample" in fname else "leave-one-AZ-out"
        for az, r in sorted(res.items()):
            for v in variants:
                block = r.get(v)
                if isinstance(block, dict) and v == "dynamic" and "transfer" in block:
                    block = block["transfer"]
                if not isinstance(block, dict):
                    continue
                for s in PC_STATS:
                    x = block.get(s)
                    if not isinstance(x, dict) or not x.get("observed"):
                        continue
                    o = float(x["observed"])
                    out.append({"check": check, "variant": v, "az": az.split(":")[-1], "stat": s, "observed": o,
                                "sim_mean": x.get("sim_mean"), "sim_q05": x.get("sim_q05"), "sim_q95": x.get("sim_q95"),
                                "p_sim_ge_obs": x.get("p_sim_ge_obs"),
                                "covered": bool(x.get("sim_q05", math.nan) <= o <= x.get("sim_q95", math.nan))})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------ F7
def robustness(ctx: Context) -> pd.DataFrame:
    def f():
        if not len(ctx.ok) or "meta_headline_cell" not in ctx.df:
            return pd.DataFrame()
        df = ledger_frame(ctx)
        try:
            return E.robustness_table(df, ctx.slo, ctx.q_min, resamples=min(ctx.resamples, 1000), plan=ctx.plan_index,
                                      variant=ctx.variant)
        except (KeyError, ValueError, IndexError):
            return pd.DataFrame()
    return _cached(ctx, "robust", f)
