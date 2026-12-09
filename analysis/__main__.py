"""CLI: python -m analysis {ledger,report,figures} ...

* ``ledger <runs>``: build ledger.parquet.
* q_min defaults to the plan's (spec ``[timeouts] q_min``, else ``sizing.json``); an explicit
  ``--q-min`` that differs is recorded as an override (``analysis.coverage.resolve_q_min``).
* Selections and rankings use the plan's candidate universe per cell and complete, seed-matched
  replications only (``analysis.coverage``); results without a plan join, or with incomplete
  coverage, are labeled ``exploratory``.
* ``report <runs>`` (legacy CSV mode, ``--slo`` required, no ``--out``): writes
  <runs>/report/{failure_free,long_horizon,regret,pareto,cvar,robustness,first_order,
  regret_first_order}.csv and report.json (whatever the ledger supports).
* Every report / figure path refuses an experiment that mixes timing models
  (``analysis.ledger.check_timing_model``).
* ``report <ledger.parquet | runs dir>... --out <dir>``: Markdown report ``<dir>/report.md``
  with tables (``<dir>/tables/*.csv``), key numbers, estimator / extrapolation labels and the
  figures (``<dir>/figures``) linked in.
* ``figures <ledger.parquet | runs dir>... --out <dir>``: F1–F7 as PDF + PNG, each with a
  provenance sidecar JSON.
* ``outputs {index,compact} <runs> ...``: run outputs v1 (``analysis.outputs``):
  ``outputs_index.parquet`` and a hive-partitioned compact copy.
* ``availability <runs> --plan BASE [--plan EXT] --out <dir> [--frozen <dir>/availability.json]``:
  the availability pilot's decision rules (``analysis.avail_rules``; docs/design/availability.md
  §6.3–6.4): ``availability.json`` and the report section ``availability.md``.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from . import estimators as E
from . import hist as H
from . import coverage as COV
from . import ledger as L
from .oracle import oracle_candidates
from .stats import ratio_ci_delta


def ff_table(df: pd.DataFrame, slo: str, split: str = "selection") -> pd.DataFrame:
    cc = E.cand_col(df)
    rows = E.ok_rows(df, "failure_free", split)
    out = []
    for (c, cell), g in rows.groupby([cc, "meta_cell"], sort=True):
        est = ratio_ci_delta(g["cost"], g[f"n_slo__{slo}"])
        rec = {cc: c, "cell": cell, "n_reps": len(g), "J": est.value, "J_lo": est.lo, "J_hi": est.hi,
               "Q": E.Q_of(g, slo), "cost_per_rep": g["cost"].mean()}
        for m, q in (("ttft", 0.5), ("ttft", 0.99), ("e2e", 0.99)):
            rec[f"{m}_p{int(q * 100)}"] = H.quantile(H.merge(json.loads(s) for s in g[f"hist_{m}"]), q)
        for k in [c for c in g.columns if c in ("policy", "replace_at", "pd_ratio") or c.startswith("aggregated_")
                  or c.startswith("prefill_") or c.startswith("decode_")]:
            rec[k] = g[k].iloc[0]
        out.append(rec)
    return pd.DataFrame(out)


# One timing-model check, shared with the figure / Markdown-report paths (analysis.ledger).
MixedTimingModel = L.MixedTimingModelError
check_timing_model = L.check_timing_model


def report(runs: Path, slo: str, q_min: float, resamples: int, plan_dir: Path = None, refstats=None,
           analytic_rk: bool = False) -> dict:
    from . import coverage as COV

    lp = runs / "ledger.parquet"
    pdir = plan_dir or L.find_plan_dir(runs, L.read_index(runs))
    df = L.build(runs, plan_dir=pdir)
    check_timing_model(df)
    L.write(df, lp)
    if len(df) and "meta_cell" not in df.columns:
        raise SystemExit(f"{runs}: no planner metadata (index.jsonl meta); the legacy CSV report needs a planner "
                         "runs dir. Use the Markdown report instead: python -m analysis report <runs> --out <dir>")
    df = E.with_spot_free(df)  # all-on-demand candidates: failure-free rows stand in (no failure runs)
    plan = COV.PlanIndex.load(pdir)
    qm = COV.resolve_q_min(pdir, q_min)
    q_min = qm.value
    out = runs / "report"
    out.mkdir(exist_ok=True)
    res = {"ledger_rows": len(df), "status": df["status"].value_counts().to_dict() if len(df) else {},
           **qm.as_dict(), "plan_join": str(pdir) if plan is not None else None}
    ff = ff_table(df, slo)
    ff.to_csv(out / "failure_free.csv", index=False)
    cc = E.cand_col(df)
    res["failure_free"] = ff.to_dict("records")
    for cell, g in E.ok_rows(df, "failure_free", "selection").groupby("meta_cell"):
        pr = E._per_rep(g, slo, cc)
        ex = E.incomplete_candidates(df, "failure_free", [cell])
        orc = {c: "oracle" for c in oracle_candidates(df, cc)}  # reference only, never selected
        # An exact tie is reported as the whole tied set (owner decision), never one pick.
        _, tied, _ = COV.select(pr, slo, q_min, exclude=set(ex) | set(orc))
        res.setdefault("c_A", {})[cell] = ";".join(tied) or None
        if ex:
            res.setdefault("incomplete_reps", {})[cell] = ex
    native = df[df["mode"].eq("long_horizon")]
    if "spot_free_substitute" in native.columns:
        native = native[~native["spot_free_substitute"].fillna(False).astype(bool)]
    cells = set(native["meta_cell"].dropna())
    if plan is not None:
        cells.update(c for c in plan.failure_cells() if plan.ff_cell(c) is not None)
        cells.update(plan.planned.loc[plan.planned["mode"].eq("long_horizon"), "cell"].dropna())
    cells = sorted(cells)
    if cells:
        lh = E.long_horizon_table(df, slo, resamples=resamples)
        lh.to_csv(out / "long_horizon.csv", index=False)
        classes = set(E.variant_classes(df))
        if plan is not None:
            variant_of = COV.variant_mapper(df, plan)
            classes.update(variant_of(cand) for cell in cells for cand in plan.universe(cell, df=df))
        classes = sorted(classes)
        reg = []
        vc = E.variant_classes(df)

        def classes_at(c):
            """Variant classes with candidates at cell ``c`` (planned universe, else observed rows):
            no empty opposite partitions (review of the audit fixes)."""
            out_ = []
            for v in classes:
                u = E._universe_fn(df, plan, v)(c)
                if u is not None:
                    if u:
                        out_.append(v)
                elif ((df["meta_cell"] == c) & (vc == v)).any():
                    out_.append(v)
            return out_

        for v in classes:
            sub = df[vc == v]
            uni = E._universe_fn(df, plan, v)
            for c in cells:
                if v not in classes_at(c):
                    continue
                u = uni(c)
                r = E.regret(sub, c, slo, q_min, resamples=resamples, plan=plan if u is not None else None,
                             universe=u).as_dict()
                r["variant"] = v or "default"
                reg.append(r)
        if pdir is not None and (Path(pdir) / "candidates.parquet").exists():
            E.flag_headroom_boundary(reg, pd.read_parquet(Path(pdir) / "candidates.parquet"))
        pd.DataFrame(reg).to_csv(out / "regret.csv", index=False)
        res["regret"] = reg
        # search-v3 §3.12: F2 per variant class (+ pooled, labeled) and F1 envelopes chosen on
        # selection reps, evaluated on held-out reps.
        if len(classes) > 1:
            rv = pd.concat([E.regret_by_variant(df, c, slo, q_min, resamples=resamples, plan=plan,
                                                variants=classes_at(c)) for c in cells],
                           ignore_index=True)
            rv.to_csv(out / "regret_by_variant.csv", index=False)
            res["regret_by_variant"] = rv.to_dict("records")
        env = pd.concat([E.f1_envelope(df[E.variant_classes(df) == v], slo, q_min, plan=plan, variant=v).assign(
            variant=v or "default") for v in classes], ignore_index=True)
        env.to_csv(out / "f1_envelope.csv", index=False)
        res["f1_envelope"] = env.to_dict("records")
        par = []
        cv = []
        for c in cells:
            for v in classes_at(c):
                sub = df[vc == v]
                u = E._universe_fn(df, plan, v)(c)
                t = E.pareto(E.pooled_table(sub, c, slo, plan=plan if u is not None else None, universe=u), "ttft_p99")
                t["cell"] = c
                t["variant"] = v or "default"
                par.append(t)
            for cand, g in E.ok_rows(df, "long_horizon", "heldout").query("meta_cell == @c").groupby(cc):
                est = E.cvar90(g, slo, resamples=resamples)
                cv.append({"cell": c, cc: cand, "cvar90": est.value, "lo": est.lo, "hi": est.hi})
        if par:
            pd.concat(par).to_csv(out / "pareto.csv", index=False)
        pd.DataFrame(cv).to_csv(out / "cvar.csv", index=False)
        rob = pd.concat([E.robustness_table(df[E.variant_classes(df) == v], slo, q_min, resamples=min(resamples, 1000),
                                            plan=plan, variant=v).assign(variant=v or "default") for v in classes],
                        ignore_index=True)
        if len(rob):
            rob.to_csv(out / "robustness.csv", index=False)
    if plan_dir is not None and (df.get("mode") == "event_conditioned").any():
        cells = json.loads((plan_dir / "plan.json").read_text())["cells"]
        rk_of = E.rk_lookup(plan_dir, refstats, analytic_rk)
        fo = E.first_order_table(df, cells, rk_of, slo, resamples=resamples)
        fo.to_csv(out / "first_order.csv", index=False)
        res["first_order"] = fo.to_dict("records")
        reg_fo = []
        for cell in cells:
            if cell.get("alt"):
                continue
            try:
                reg_fo.append(E.first_order_regret(df, cell, rk_of, slo, q_min, resamples=resamples, plan=plan).as_dict())
            except E.RefStatsError:
                continue
        pd.DataFrame(reg_fo).to_csv(out / "regret_first_order.csv", index=False)
        res["regret_first_order"] = reg_fo
    (out / "report.json").write_text(json.dumps(res, indent=1, default=lambda x: None if isinstance(x, float) and math.isnan(x) else str(x)) + "\n")
    return res


def _ctx(a):
    from .figures.context import build_context

    return build_context(a.inputs, slo=a.slo, q_min=a.q_min, filters=a.filter, resamples=a.resamples, plan_dir=a.plan,
                         data_root=a.data_root, pareto_hazards=a.pareto_hazards, refstats=a.refstats,
                         analytic_rk=a.analytic_rk, ledger_out=a.out / "ledger.parquet", ttft_overheads=a.ttft_overhead_s)


def variant_parts(ctx, out: Path) -> list:
    """[(context, out dir)]: one per precision variant class (BF16 and FP8 are reported
    separately; results audit). A single class keeps ``out``; several get
    ``out/variant-<name>/`` each (the Markdown index links them)."""
    classes = set(E.variant_classes(ctx.df)) if len(ctx.df) else set()
    plan = ctx.plan_index
    if plan is not None and plan.variant:
        # Planned variants are enumerated from the plan, so a planned partition (e.g. FP8) with no
        # ledger rows is still reported, as insufficient coverage (review of the audit fixes).
        vmap = COV.variant_mapper(ctx.df, plan)
        classes |= {vmap(c) for c in plan.variant}
    classes = sorted(classes) or [""]
    if len(classes) <= 1:
        return [(ctx.restrict_variant(classes[0]) if classes else ctx, out)]
    return [(ctx.restrict_variant(v), out / f"variant-{v or 'default'}") for v in classes]


def _hazards(s: str):
    return [float(x) for x in s.split(",")]


def availability_main(argv) -> int:
    """``availability RUNS --plan BASE [--plan EXT] --out DIR [--frozen SEL.json]``: the
    availability-pilot decision rules (docs/design/availability.md §6.3–6.4). Writes
    ``availability.json`` (with ``selection``, the frozen selection for an extension recompute)
    and ``availability.md``."""
    from . import avail_grid as AG
    from . import avail_report as AR
    from . import avail_rules as AR_

    ap = argparse.ArgumentParser(prog="python -m analysis availability")
    ap.add_argument("runs", type=Path, help="runs/<experiment> (index.jsonl)")
    ap.add_argument("--plan", type=Path, action="append", required=True,
                    help="plan dir; repeat for the extension plan (lines deduplicated by planner_key)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--slo", default="interactive")
    ap.add_argument("--gate-h", type=float, default=10.0)
    ap.add_argument("--frozen", type=Path, help="availability.json of the base analysis (extension: frozen selection)")
    ap.add_argument("--fleet-class", type=Path,
                    help="JSON {candidate_key: fleet class}; default: classify from the plans' candidates.parquet "
                         "(spot count vs fleet size; ambiguous or unmatched candidates raise)")
    ap.add_argument("--allow-unchecked-digests", action="store_true",
                    help="list ok long-horizon runs without an event-stream digest instead of failing")
    a = ap.parse_args(argv)
    fc = json.loads(a.fleet_class.read_text()) if a.fleet_class else None
    grid = AG.build_grid(a.plan, a.runs, slo=a.slo, fleet_class=fc)
    frozen = json.loads(a.frozen.read_text())["selection"] if a.frozen else None
    res = AR_.analyze(grid, AR_.Config(gate_h=a.gate_h, slo=a.slo, allow_unchecked_digests=a.allow_unchecked_digests),
                      frozen=frozen)
    a.out.mkdir(parents=True, exist_ok=True)
    # NaN / Infinity stay as Python's JSON extensions (json.loads reads them back).
    (a.out / "availability.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    (a.out / "availability.md").write_text(AR.render(res) + "\n")
    print(f"availability -> {a.out / 'availability.md'} (v4 trigger: {res['trigger']['v4']})")
    return 0


def main(argv=None) -> int:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["outputs"]:
        from . import outputs as O

        return O.main(argv[1:])
    if argv[:1] == ["availability"]:
        return availability_main(argv[1:])
    ap = argparse.ArgumentParser(prog="python -m analysis")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ledger")
    p.add_argument("runs", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--plan", type=Path, action="append", default=[], help="plan dir (repeatable); default: auto")
    rp = sub.add_parser("report", help="legacy CSV report (no --out) or Markdown report (--out)")
    fp = sub.add_parser("figures", help="F1–F7 as PDF + PNG + provenance JSON")
    sub.add_parser("outputs", help="run outputs v1: index | compact (python -m analysis outputs -h)")
    for p in (rp, fp):
        p.add_argument("inputs", nargs="+", type=Path, help="ledger .parquet files and/or runs directories")
        p.add_argument("--slo", help="requirement vector L (default for --out: 'interactive' if present, else the first)")
        p.add_argument("--q-min", type=float,
                       help="Q floor (default: the plan's spec [timeouts] q_min, else its sizing.json; 0.99 without "
                            "a plan). An explicit value that differs from the plan's is recorded as an override.")
        p.add_argument("--resamples", type=int, default=2000)
        p.add_argument("--plan", type=Path, help="plan dir (plan.json cells) for first-order estimates (default: auto)")
        p.add_argument("--refstats", type=Path, help="reference stats JSON {cell: {candidate: <refstats.v1 path> | {r_k}}} "
                                                      "(default: the plan's own, plan.json 'refstats')")
        p.add_argument("--analytic-rk", action="store_true", help="labeled approximation of r_k (no Rust refstats)")
        p.add_argument("--filter", action="append", default=[], metavar="COL=VAL",
                       help="row filter (col=value, col!=value, col~substring); repeatable; recorded in provenance")
        p.add_argument("--data-root", type=Path, help="data/ holding validation/ and env/ (default: auto-detected)")
        p.add_argument("--pareto-hazards", type=_hazards, help="hazards for the F2 Pareto panels, e.g. 1,10")
        p.add_argument("--ttft-overhead-s", type=_hazards, default=[0.0, 0.3],
                       help="additive TTFT overheads (s) for the SLO-satisfaction sensitivity, e.g. 0,0.3 (default); 0 disables")
    rp.add_argument("--out", type=Path, help="Markdown report directory (enables the Markdown report)")
    rp.add_argument("--no-figures", action="store_true")
    fp.add_argument("--out", type=Path, required=True)
    fp.add_argument("--only", help="comma-separated subset, e.g. F1,F4")
    fp.add_argument("--set", choices=("report", "explore"), default="report", dest="figure_set")
    a = ap.parse_args(argv)
    if a.cmd == "figures" and a.figure_set == "explore" and a.only:
        ap.error("--only selects F1–F7 and requires --set report")
    if a.cmd == "ledger":
        return L.main([str(a.runs)] + (["--out", str(a.out)] if a.out else [])
                      + [x for pl in a.plan for x in ("--plan", str(pl))])
    if a.cmd == "figures" or a.out is not None:
        from . import mdreport

        ctx = _ctx(a)
        qi = ctx.q_min_info
        print(f"q_min = {ctx.q_min:g} ({qi.get('q_min_source')})" + (" [OVERRIDE of the plan's value]" if qi.get("q_min_override") else ""))
        parts = variant_parts(ctx, a.out)
        if a.cmd == "figures":
            from .figures import figs as F

            for vctx, vout in parts:
                if not len(vctx.df):
                    print(f"variant {vctx.variant or 'default'}: insufficient coverage (planned, no ledger rows) -> "
                          f"{mdreport.write_stub(vctx, vout)}")
                    continue
                if a.figure_set == "explore":
                    from .figures import explore

                    res = explore.run(vctx, vout)
                else:
                    res = F.run(vctx, vout, a.only.split(",") if a.only else None)
                for k, prov in res.items():
                    print(f"{k}: {prov['status']:<12} {', '.join(prov.get('files', []))}")
            return 0
        for vctx, vout in parts:
            if not len(vctx.df):
                print(f"report -> {mdreport.write_stub(vctx, vout)} (insufficient coverage)")
                continue
            print(f"report -> {mdreport.run(vctx, vout, figures=not a.no_figures)}")
        if len(parts) > 1:
            print(f"report -> {mdreport.write_index(ctx, a.out, parts)}")
        return 0
    if a.slo is None or len(a.inputs) != 1:
        ap.error("legacy report needs exactly one runs dir and --slo (or pass --out for the Markdown report)")
    r = report(a.inputs[0], a.slo, a.q_min, a.resamples, a.plan, a.refstats, a.analytic_rk)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(r["failure_free"]).to_string(max_colwidth=20))
    print("c_A per failure-free cell:", json.dumps(r.get("c_A", {})))
    if "regret" in r:
        print(pd.DataFrame(r["regret"]).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
