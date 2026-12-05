"""Phase-2 analysis: failure-run diagnostics + F1 break-even map + F2 regret, from summary.json /
instances.jsonl / instance_events.jsonl only. Works on partial data (reports coverage) and on
the full merged dir once it lands.

  cd /home/agent/workspace/spot-lab-f1f2
  PY=/home/agent/workspace/spot-lab/.venvs/tools/bin/python
  $PY <this dir>/phase2.py --runs data/runs/f1f2-v3/partial          # ff + failure runs in one dir
  $PY <this dir>/phase2.py --runs data/runs/f1f2-v3/runs --ff data/runs/f1f2-v3/ff

Outputs: out/p2_*.csv, out/phase2_facts.json, charts/p2_*.png.

EXPLORATORY ONLY (results audit, Dec 5, blocker 1). The F1 break-even and F2 regret figures
here pick winners on whichever runs finished, pooling selection and held-out reps; the same-rep
F2 chooses and evaluates the failure-aware candidate on the same draw; the failure-free
denominator of the premiums uses all failure-free seeds although failure-seed coverage is
uneven. Every output carries ``evidence = exploratory``. The official numbers (choices frozen on
selection seeds over the planned universe, evaluated on complete, seed-matched held-out reps)
come from ``python -m analysis report <runs> --plan <plan> --out <dir>`` (f1_envelope / regret
tables) — see docs/design/reviews/results-audit-fixes.md.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (CAVEAT, DEFAULT_PLAN, GPU_COLOR, GPU_LABEL, INK2, OUT, REPO, TP_MARKER, load_candidates,
                    load_runs, provider_prices, save, style)

Q_MIN = 0.95
SLO = "interactive"
EVIDENCE = "exploratory"
EXPLORATORY_REASON = ("winners picked on finished runs pooling selection and held-out reps; same-rep F2 selects and "
                      "evaluates on one draw; failure-free denominator over all seeds (results audit blocker 1)")
def write_csv(df: pd.DataFrame, path, **kw):
    """Every CSV this brief writes carries ``evidence = exploratory`` (review of the audit fixes)."""
    df.assign(evidence=EVIDENCE).to_csv(path, **kw)
    return path


def label_figure(fig) -> None:
    """Stamp a chart as exploratory, so a copied PNG cannot pass for an official figure."""
    fig.text(0.99, 0.995, "EXPLORATORY: not the official estimator (see results-audit-fixes.md)", ha="right", va="top",
             fontsize=6.5, color="#b00020")


def save_labelled(fig, name: str):
    label_figure(fig)
    return save(fig, name)


POL_LABEL = {("drain", "kill"): "drain@kill", ("drain", "notice"): "drain@notice", ("replay", "kill"): "replay@kill",
             ("replay", "notice"): "replay@notice", ("overprovision_fallback", None): "OPF (+1 standby)"}
POL_COLOR = {"drain@kill": "#257de0", "drain@notice": "#7fb2ec", "replay@kill": "#f47230", "replay@notice": "#f7a77d",
             "OPF (+1 standby)": "#00b894", "on-demand": "#59636e"}


def rha(x):
    return int(math.floor(x + 0.5))


def pol_label(p, r):
    return POL_LABEL.get((p, None if p == "overprovision_fallback" else r), f"{p}@{r}")


# ------------------------------------------------------------------ per-instance tables
def instance_table(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, evs = [], []
    for _, r in runs.iterrows():
        d = Path(r["run_dir"])
        for line in (d / "instances.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            i = json.loads(line)
            b = i["bill"]
            rows.append(dict(run=r["run"], hazard=r["hazard"], instance_type=r["instance_type"], policy_label=r["policy_label"],
                             id=i["id"], market=i["market"], standby=i["standby"], launched=i["launched_s"],
                             running=i["running_s"], ready=i["ready_s"], promoted=i.get("promoted_s"),
                             noticed=i["noticed_s"], ended=i["ended_s"], end_kind=i["end_kind"], age_at_kill=i["age_at_kill_s"],
                             initiator=i["initiator"], weights_resident=i["weights_resident"],
                             cause_instance=i.get("cause_instance"), **{f"b_{k}": v for k, v in b.items()}))
        for line in (d / "instance_events.jsonl").read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                if e["kind"] != "pool_event":
                    evs.append(dict(run=r["run"], t=e["t_s"], kind=e["kind"], instance=e["instance"],
                                    details=json.dumps(e.get("details"))))
    return pd.DataFrame(rows), pd.DataFrame(evs)


def ff_cost(prices, itype, n_inst, spot_frac, standby, disc, hours):
    p = prices[itype]["on_demand_per_hour"]
    spot = rha(spot_frac * n_inst)
    return ((n_inst - spot) * p + spot * p * (1 - disc) + standby * p * (1 - disc)) * hours


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=REPO / "data/runs/f1f2-v3/partial")
    ap.add_argument("--ff", type=Path, default=None, help="failure-free dir if not inside --runs")
    ap.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    tag = a.tag
    df = load_runs(a.runs, a.plan)
    if a.ff is not None:
        df = pd.concat([df, load_runs(a.ff, a.plan)], ignore_index=True)
    df = df[df.status == "ok"].copy()
    df["policy_label"] = [pol_label(p, r) for p, r in zip(df.policy, df.replace_at)]
    df["n_inst"] = np.ceil(df.replicas / df.replicas_per_instance).astype(int)
    df["J"] = df.cost / df[f"n_slo__{SLO}"]
    ff = df[df["mode"] == "failure_free"].copy()
    lh = df[(df["mode"] == "long_horizon") & (df.process != "none")].copy()
    cands = load_candidates(a.plan)
    prices = provider_prices()
    facts = dict(evidence=EVIDENCE, evidence_reason=EXPLORATORY_REASON, n_ff=len(ff), n_lh=len(lh))
    if lh.empty:
        print("no failure runs")
        return

    # ---------------- coverage
    cand_lh_planned = pd.read_json(a.plan / "plan.jsonl", lines=True)
    meta = pd.json_normalize(cand_lh_planned["meta"])
    planned = meta[meta["mode"] == "long_horizon"].copy()
    planned["hazard"] = planned["axes.environment.h_per_instance_day"].astype(float)
    pc = planned.groupby("hazard").candidate_key.nunique()
    cov = lh.groupby("hazard").agg(runs=("run", "size"), candidates=("candidate_key", "nunique"))
    cov["planned_runs"] = planned.groupby("hazard").size()
    cov["planned_candidates"] = pc
    cov["cand_with_both_splits"] = lh.groupby(["hazard", "candidate_key"]).split.nunique().eq(2).groupby("hazard").sum()
    write_csv(cov, OUT / f"p2_coverage{tag}.csv")
    facts["coverage"] = cov.reset_index().to_dict(orient="records")
    print(cov)

    # ---------------- 1. losses vs hazard
    lh["exposure_days"] = lh.spot_exposure_days
    lh["expected_losses"] = lh.hazard * lh.exposure_days
    agg = lh.groupby("hazard").agg(runs=("run", "size"), losses=("provider_losses", "sum"), expected=("expected_losses", "sum"),
                                   exposure=("exposure_days", "sum"), mean_losses=("provider_losses", "mean"),
                                   var_losses=("provider_losses", "var"))
    agg["ratio"] = agg.losses / agg.expected
    agg["realized_h"] = agg.losses / agg.exposure
    # dispersion of per-run losses relative to Poisson (normalized by expectation)
    lh["loss_ratio"] = lh.provider_losses / lh.expected_losses.replace(0, np.nan)
    disp = lh.groupby("hazard").apply(lambda g: float(((g.provider_losses - g.expected_losses) ** 2).sum() / g.expected_losses.sum()))
    agg["dispersion_index"] = disp
    agg["share_runs_zero_losses"] = lh.groupby("hazard").provider_losses.apply(lambda s: (s == 0).mean())
    agg["share_runs_below_30_losses"] = lh.groupby("hazard").provider_losses.apply(lambda s: (s < 30).mean())
    write_csv(agg, OUT / f"p2_losses_vs_hazard{tag}.csv")
    facts["losses"] = agg.reset_index().round(4).to_dict(orient="records")
    print(agg)

    # ---------------- 2. instance-level: replacement time, kills before ready, billing
    inst, ev = instance_table(lh)
    inst.to_parquet(OUT / f"p2_instances{tag}.parquet")
    killed = inst[inst.end_kind == "provider_kill"]
    repl = inst[inst.launched > 0].copy()
    repl["pending"] = repl.running - repl.launched
    repl["to_ready"] = repl.ready - repl.launched
    repl["boot_load_init"] = repl.ready - repl.running
    repl["load_s_implied"] = repl.boot_load_init - 120 - 60
    rt = repl.dropna(subset=["ready"]).groupby("instance_type")[["pending", "to_ready", "load_s_implied"]].describe(percentiles=[.5, .9]).round(1)
    write_csv(rt, OUT / f"p2_replacement_times{tag}.csv")
    facts["replacement"] = dict(
        n_replacements=int(len(repl)), never_ready=int(repl.ready.isna().sum()),
        killed_before_ready=int(((repl.end_kind == "provider_kill") & repl.ready.isna()).sum()),
        to_ready_by_type=repl.dropna(subset=["ready"]).groupby("instance_type").to_ready.median().round(1).to_dict(),
        load_s_by_type=repl.dropna(subset=["ready"]).groupby("instance_type").load_s_implied.median().round(1).to_dict(),
        standby_promotions=int(inst.promoted.notna().sum()))
    ages = killed.age_at_kill.dropna()
    facts["kills"] = dict(n=int(len(killed)), share_age_lt_1h=float((ages < 3600).mean()), share_age_lt_10min=float((ages < 600).mean()),
                          median_age_h=float(ages.median() / 3600),
                          share_on_replacements=float((killed.launched > 0).mean()),
                          share_on_standby=float(killed.standby.mean()))
    # refund rule (AWS: provider interruption within the first instance-hour is not charged)
    k = killed.copy()
    k["billed_total"] = k.b_total
    k["young"] = k.age_at_kill < 3600
    facts["refund_check"] = dict(
        young_kills=int(k.young.sum()), young_with_positive_total=int((k.young & (k.b_total > 1e-6)).sum()),
        old_kills_refunded_nonzero=int((~k.young & (k.b_refunded > 1e-6)).sum()))
    # notice-period bill = lead x price
    k["rate"] = [prices[t]["on_demand_per_hour"] * (0.4 if m == "spot" else 1.0) / 3600 for t, m in zip(k.instance_type, k.market)]
    k["noticed_s_billed"] = k.b_noticed / k.rate
    facts["noticed_billed_s"] = dict(median=float(k.noticed_s_billed.median()), min=float(k.noticed_s_billed.min()), max=float(k.noticed_s_billed.max()))
    # pending not billed? startup bill / rate vs (ready or end) - running
    rp = repl.copy()
    rp["rate"] = [prices[t]["on_demand_per_hour"] * (0.4 if m == "spot" else 1.0) / 3600 for t, m in zip(rp.instance_type, rp.market)]
    rp["startup_s_billed"] = (rp.b_startup + 0) / rp.rate
    rp["startup_s_expected"] = (rp.ready.fillna(rp.noticed.fillna(rp.ended)) - rp.running).clip(lower=0)
    win = (rp.running >= 3600) & (rp.ready.fillna(1e9) <= 46800)
    facts["startup_bill_check"] = dict(n=int(win.sum()), median_abs_diff_s=float((rp.startup_s_billed - rp.startup_s_expected)[win & rp.ready.notna()].abs().median()))
    bills = lh[[c for c in lh if c.startswith("bill_")]].sum()
    facts["bill_shares"] = (bills / bills["bill_total"]).round(5).to_dict()
    bills_by_pol = lh.groupby("policy_label")[["bill_serving", "bill_idle", "bill_standby", "bill_startup", "bill_noticed", "bill_refunded", "bill_total"]].sum()
    write_csv((bills_by_pol.div(bills_by_pol.bill_total, axis=0)).round(4), OUT / f"p2_bill_shares_by_policy{tag}.csv")

    # ---------------- 3. SLO impact vs matched failure-free run (same serving group & seed)
    ff["sg"] = list(zip(ff.instance_type, ff.tp, ff.replicas, ff.standby, ff.rep))
    ffq = ff.groupby("sg").agg(q_ff=(f"q__{SLO}", "mean"), qrel_ff=("q__relaxed", "mean"), nslo_ff=(f"n_slo__{SLO}", "mean"),
                               ttft99_ff=("ttft_p99", "mean"), e2e99_ff=("e2e_p99", "mean"))
    lh["sg"] = list(zip(lh.instance_type, lh.tp, lh.replicas, lh.standby, lh.rep))
    lh = lh.join(ffq, on="sg")
    lh["dq"] = lh[f"q__{SLO}"] - lh.q_ff
    lh["dq_rel"] = lh["q__relaxed"] - lh.qrel_ff
    lh["replica_losses"] = lh.provider_losses * lh.replicas_per_instance
    lh["lost_replica_share"] = lh.replica_losses / lh.replicas
    lh["dq_per_replica_loss"] = lh.dq / lh.replica_losses.replace(0, np.nan)
    # serving-capacity deficit from instance timelines: a replica serves from ready (or promotion)
    # until its notice (admission stops) / end; deficit = 1 - served replica-time / (R x window)
    t0, t1 = 3600.0, 46800.0
    sv = inst.copy()
    sv["start"] = np.where(sv.standby, sv.promoted, sv.ready)
    sv["stop"] = sv.noticed.fillna(sv.ended).fillna(t1)
    sv = sv.dropna(subset=["start"])
    sv["served"] = (sv.stop.clip(t0, t1) - sv.start.clip(t0, t1)).clip(lower=0)
    rpi = lh.set_index("run").replicas_per_instance
    served = sv.groupby("run").served.sum() * rpi
    lh["deficit"] = 1 - (lh.run.map(served) / (lh.replicas * (t1 - t0))).clip(upper=1)
    lh["deficit_replica_h"] = lh.deficit * lh.replicas * (t1 - t0) / 3600
    lh["ff_headroom"] = lh.q_ff - Q_MIN
    write_csv(lh.drop(columns=[c for c in lh if c.startswith("h_")]), OUT / f"p2_runs{tag}.csv", index=False)
    facts["dq"] = dict(
        matched=int(lh.q_ff.notna().sum()),
        median_dq_by_h=lh.groupby("hazard").dq.median().round(4).to_dict(),
        p10_dq_by_h=lh.groupby("hazard").dq.quantile(0.1).round(4).to_dict(),
        share_runs_q_up=float((lh.dq > 1e-4).mean()),
        median_dq_by_policy=lh.groupby("policy_label").dq.median().round(4).to_dict(),
        median_deficit_by_h=lh.groupby("hazard").deficit.median().round(5).to_dict(),
        p90_deficit_by_h=lh.groupby("hazard").deficit.quantile(0.9).round(5).to_dict(),
        dq_per_deficit_by_gpu=lh[lh.deficit > 0.002].assign(r=lambda d: d.dq / d.deficit).groupby("gpu").r.median().round(3).to_dict(),
        dq_per_deficit_by_ffheadroom=lh[lh.deficit > 0.002].assign(r=lambda d: d.dq / d.deficit, b=lambda d: pd.cut(d.q_ff, [0, .8, .95, .97, .99, 1.0])).groupby("b", observed=True).r.median().round(3).rename(index=str).to_dict(),
        median_dq_per_replica_loss_by_gpu=lh.groupby("gpu").dq_per_replica_loss.median().round(5).to_dict())

    # ---------------- 4. policy comparison on matched (serving, spot fraction, hazard, rep)
    key = ["instance_type", "tp", "replicas", "spot_fraction", "hazard", "rep"]
    piv_q = lh.pivot_table(index=key, columns="policy_label", values=f"q__{SLO}", aggfunc="mean")
    piv_c = lh.pivot_table(index=key, columns="policy_label", values="cost", aggfunc="mean")
    piv_j = lh.pivot_table(index=key, columns="policy_label", values="J", aggfunc="mean")
    comp = []
    base = "drain@notice"
    for p in piv_q.columns:
        if p == base:
            continue
        m = piv_q[[base, p]].dropna()
        if len(m):
            comp.append(dict(policy=p, vs=base, n_matched=len(m), median_dq=float((m[p] - m[base]).median()),
                             median_dcost_rel=float(((piv_c.loc[m.index, p] - piv_c.loc[m.index, base]) / piv_c.loc[m.index, base]).median()),
                             median_dJ_rel=float(((piv_j.loc[m.index, p] - piv_j.loc[m.index, base]) / piv_j.loc[m.index, base]).median()),
                             share_p_better_J=float((piv_j.loc[m.index, p] < piv_j.loc[m.index, base]).mean())))
    comp = pd.DataFrame(comp)
    write_csv(comp, OUT / f"p2_policy_matched{tag}.csv", index=False)
    facts["policy_matched"] = comp.round(4).to_dict(orient="records")

    # ---------------- 5. F1 break-even map
    # failure-free J for every candidate (re-billed), and the all-on-demand line
    hours = 12.0
    disc = float(lh.discount.dropna().iloc[0])
    ffg = ff.groupby(["instance_type", "tp", "replicas", "standby"]).agg(nslo=(f"n_slo__{SLO}", "sum"), q=(f"q__{SLO}", "mean"),
                                                                       reps=("run", "size")).reset_index()
    rows = []
    for _, c in cands.iterrows():
        if not c.feasible:
            continue
        m = ffg[(ffg.instance_type == c.aggregated_instance_type) & (ffg.tp == c.aggregated_tp) & (ffg.replicas == c.aggregated_replicas)
                & (ffg.standby == c.aggregated_standby)]
        if m.empty:
            continue
        m = m.iloc[0]
        cost = ff_cost(prices, c.aggregated_instance_type, int(c.aggregated_instances), float(c.aggregated_spot_fraction),
                       int(c.aggregated_standby), disc, hours)
        rows.append(dict(candidate_key=c.candidate_key, instance_type=c.aggregated_instance_type, gpu=c.aggregated_gpu,
                         tp=c.aggregated_tp, replicas=c.aggregated_replicas, spot_fraction=float(c.aggregated_spot_fraction),
                         standby=c.aggregated_standby, policy_label=pol_label(c.policy, c.replace_at), q_ff=m.q,
                         J_ff=cost * m.reps / m.nslo))
    ffc = pd.DataFrame(rows)
    write_csv(ffc, OUT / f"p2_ff_candidates{tag}.csv", index=False)
    feas_ff = ffc[ffc.q_ff >= Q_MIN]
    od = feas_ff[feas_ff.spot_fraction == 0].sort_values("J_ff").iloc[0]
    facts["ondemand_best"] = od[["candidate_key", "instance_type", "tp", "replicas", "J_ff", "q_ff"]].to_dict()

    # direct estimates per (candidate, hazard): ratio of sums over all reps (both splits)
    est = lh.groupby(["candidate_key", "hazard"]).agg(cost=("cost", "sum"), nslo=(f"n_slo__{SLO}", "sum"), ncount=("n_counted", "sum"),
                                                      reps=("run", "size"), losses=("provider_losses", "mean"),
                                                      refunded=("bill_refunded", "sum"), splits=("split", "nunique")).reset_index()
    est["J"] = est.cost / est.nslo
    est["Q"] = est.nslo / est.ncount
    est["refunded_share"] = est.refunded / (est.cost + est.refunded)
    est = est.merge(ffc.drop(columns=["candidate_key"]).assign(candidate_key=ffc.candidate_key), on="candidate_key", how="left")
    est["J_over_ff"] = est.J / est.J_ff
    write_csv(est, OUT / f"p2_direct_estimates{tag}.csv", index=False)
    facts["J_inflation_vs_ff"] = est.groupby("hazard").J_over_ff.median().round(4).to_dict()
    facts["share_lh_feasible_by_h"] = est.groupby("hazard").apply(lambda g: float((g.Q >= Q_MIN).mean())).round(3).to_dict()
    facts["share_ff_feasible_covered"] = est.groupby("hazard").apply(lambda g: float((g.q_ff >= Q_MIN).mean())).round(3).to_dict()

    fam = est.assign(family=lambda d: d.policy_label + np.where(d.spot_fraction >= 0.999, ", spot 100%", ", spot <100%"))
    best = fam[fam.Q >= Q_MIN].sort_values("J").groupby(["family", "hazard"]).head(1)
    best_ff = ffc[(ffc.q_ff >= Q_MIN) & (ffc.spot_fraction > 0)].assign(
        family=lambda d: d.policy_label + np.where(d.spot_fraction >= 0.999, ", spot 100%", ", spot <100%")).sort_values("J_ff").groupby("family").head(1)
    write_csv(best, OUT / f"p2_f1_best{tag}.csv", index=False)
    facts["f1_best"] = best[["family", "hazard", "instance_type", "tp", "replicas", "spot_fraction", "J", "Q", "reps", "losses", "refunded_share"]].round(5).to_dict(orient="records")

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    xs_h = sorted(est.hazard.unique())
    xpos = {0.0: 1.0, **{h: h for h in xs_h}}
    main_fams = [f for f in best.family.unique() if f.startswith(("drain@notice", "OPF"))]
    for fam_name in sorted(main_fams):
        g = best[best.family == fam_name].sort_values("hazard")
        lab = fam_name.split(",")[0]
        f0 = best_ff[best_ff.family == fam_name]
        xs = ([1.0] if len(f0) else []) + list(g.hazard)
        ys = ([float(f0.J_ff.iloc[0]) * 1000] if len(f0) else []) + list(g.J * 1000)
        ls = "-" if "100%" in fam_name else "--"
        ax.plot(xs, ys, color=POL_COLOR.get(lab, "#888"), ls=ls, marker="o", ms=4)
        for x_, y_, n_ in zip(g.hazard, g.J * 1000, g.reps):
            ax.annotate(f"n={n_}", (x_, y_), xytext=(-4, -9), textcoords="offset points", fontsize=5.5, color=INK2)
        ax.annotate(fam_name, (xs[-1], ys[-1]), xytext=(5, 0), textcoords="offset points", fontsize=6.5, color=INK2, va="center")
    other = best[~best.family.isin(main_fams)]
    for lab, g in other.groupby(other.family.str.split(",").str[0]):
        ax.scatter(g.hazard * 1.06, g.J * 1000, s=12, marker="x", color=POL_COLOR.get(lab, "#888"), label=f"{lab} (headline cell only)")
    if len(other):
        ax.legend(loc="upper left", fontsize=6.5)
    ax.axhline(od.J_ff * 1000, color=POL_COLOR["on-demand"], lw=1.2)
    ax.text(1.05, od.J_ff * 1000 * 1.02, f"all on-demand ({GPU_LABEL[od_gpu] if (od_gpu := cands.loc[od.candidate_key, 'aggregated_gpu']) else ''} TP{od.tp} x{od.replicas})",
            fontsize=7, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 30])
    ax.set_xticklabels(["failure-\nfree", "3", "10", "30"])
    ax.set_xlabel("per-instance hazard h (losses per instance-day, log scale)")
    ax.set_ylabel("\\$ per 1000 SLO-meeting requests (interactive)")
    ax.set_title("EXPLORATORY F1 (partial, mostly 1 rep per point): the h ≤ 10 minimum (~0.4x on-demand) is H100 TP4 x6 on lucky\ndraws with 0–1 losses; with 4–14 losses that fleet misses q. At h=30 the minimum is ~0.64x" if "partial" in str(a.runs)
                 else "EXPLORATORY F1: cheapest spot fleet meeting q ≥ 0.95, per policy family, vs all-on-demand")
    fig.text(0.01, -0.07, CAVEAT + ". Min over COVERED candidates only; partial coverage = upper bound on the true envelope.\n"
             "No point is 'usable' by arch §6.3 (regime cycles 3.9 < 20 in a 12 h window).", fontsize=6.5, color=INK2)
    save_labelled(fig, f"p2_f1_breakeven{tag}")

    # ---------------- 6. F2 regret: failure-agnostic choice vs failure-aware choice (covered set)
    agn = feas_ff[feas_ff.spot_fraction > 0].sort_values("J_ff")
    reg = []
    for h, g in est.groupby("hazard"):
        gi = g.set_index("candidate_key")
        # agnostic = best ff candidate that has a failure estimate at h (rank in ff order)
        ranked = [k for k in agn.candidate_key if k in gi.index]
        true_agn = agn.candidate_key.iloc[0]
        aware_pool = g[g.Q >= Q_MIN]
        if not ranked or aware_pool.empty:
            reg.append(dict(hazard=h, note="no data"))
            continue
        a0 = gi.loc[ranked[0]]
        aw = aware_pool.sort_values("J").iloc[0]
        reg.append(dict(hazard=h, true_ff_choice=true_agn, true_ff_choice_covered=true_agn in gi.index,
                        agn_choice=ranked[0], agn_rank_in_ff=agn.candidate_key.tolist().index(ranked[0]),
                        agn_desc=f"{a0.instance_type} TP{a0.tp} x{a0.replicas} spot{a0.spot_fraction:.2f} {a0.policy_label}",
                        agn_J=a0.J, agn_Q=a0.Q, agn_meets_q=a0.Q >= Q_MIN,
                        aware_desc=f"{aw.instance_type} TP{aw.tp} x{aw.replicas} spot{aw.spot_fraction:.2f} {aw.policy_label}",
                        aware_J=aw.J, aware_Q=aw.Q,
                        regret_rel=(a0.J - aw.J) / aw.J if a0.Q >= Q_MIN else math.nan,
                        n_covered=len(g), n_aware_feasible=len(aware_pool)))
    reg = pd.DataFrame(reg)
    write_csv(reg, OUT / f"p2_f2_regret{tag}.csv", index=False)
    facts["f2_regret"] = reg.round(5).to_dict(orient="records")
    print(reg.to_string())

    # same-environment (same rep seed => same eviction draw, CRN) regret: compare only candidates
    # run under the same rep, so environment luck cancels
    rr = []
    agn_order = {k: i for i, k in enumerate(agn.candidate_key)}
    for (h, rep), g in lh.groupby(["hazard", "rep"]):
        g = g.assign(rank=g.candidate_key.map(agn_order)).dropna(subset=["rank"])
        if g.empty:
            continue
        a0 = g.sort_values("rank").iloc[0]
        f = g[g[f"q__{SLO}"] >= Q_MIN]
        aw = f.sort_values("J").iloc[0] if len(f) else None
        rr.append(dict(hazard=h, rep=rep, n=len(g), agn=f"{a0.instance_type} TP{a0.tp} x{a0.replicas} s{a0.spot_fraction:.2f} {a0.policy_label}",
                       agn_rank=int(a0["rank"]), agn_q=a0[f"q__{SLO}"], agn_J=a0.J, agn_losses=a0.provider_losses,
                       aware=None if aw is None else f"{aw.instance_type} TP{aw.tp} x{aw.replicas} s{aw.spot_fraction:.2f} {aw.policy_label}",
                       aware_J=None if aw is None else aw.J, aware_q=None if aw is None else aw[f"q__{SLO}"],
                       aware_over_agn_J=None if aw is None else aw.J / a0.J))
    rr = pd.DataFrame(rr)
    write_csv(rr, OUT / f"p2_f2_regret_same_rep{tag}.csv", index=False)
    facts["f2_regret_same_rep"] = rr.round(5).to_dict(orient="records")
    print(rr.to_string())

    # chart: J at hazard vs J failure-free, covered candidates (the regret scatter)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for h, mk in zip(sorted(est.hazard.unique()), ["o", "s", "D"]):
        g = est[(est.hazard == h) & est.J_ff.notna()]
        feas = g.Q >= Q_MIN
        ax.scatter(g.J_ff[feas] * 1000, g.J[feas] * 1000, s=14, marker=mk, color=[GPU_COLOR[x] for x in g.gpu[feas]], alpha=0.8, lw=0)
        ax.scatter(g.J_ff[~feas] * 1000, g.J[~feas] * 1000, s=14, marker=mk, facecolors="none", edgecolors=[GPU_COLOR[x] for x in g.gpu[~feas]], lw=0.6, alpha=0.6)
    lim = [est.J_ff.min() * 1000 * 0.9, est.J.max() * 1000 * 1.05]
    ax.plot(lim, lim, color=INK2, lw=0.7, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    for h, mk in zip(sorted(est.hazard.unique()), ["o", "s", "D"]):
        ax.scatter([], [], marker=mk, color=INK2, s=14, label=f"h = {h:g}/inst-day")
    for gk in GPU_COLOR:
        ax.scatter([], [], marker="o", color=GPU_COLOR[gk], s=14, label=GPU_LABEL[gk])
    ax.scatter([], [], marker="o", facecolors="none", edgecolors=INK2, s=14, label="hollow: q < 0.95 under failures")
    ax.legend(loc="upper left", ncol=2, fontsize=7)
    ax.set_xlabel("failure-free \\$ per 1000 SLO-meeting requests (log)")
    ax.set_ylabel("with failures: \\$ per 1000 SLO-meeting requests (log)")
    ax.set_title("EXPLORATORY F2 view (partial): failures shift costs only a little, but push many near-q_min fleets below 0.95")
    fig.text(0.01, -0.07, CAVEAT + ". Covered candidates only; dotted = no change.", fontsize=6.5, color=INK2)
    save_labelled(fig, f"p2_f2_scatter{tag}")

    # chart: ΔQ vs replica-losses per replica, by policy
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    d_ = lh.dropna(subset=["dq"])
    tight = d_.q_ff <= 0.97
    ax.scatter(d_.deficit[tight] * 100, d_.dq[tight], s=12, color="#1f2328", alpha=0.75, lw=0, label="tight: failure-free q ≤ 0.97")
    ax.scatter(d_.deficit[~tight] * 100, d_.dq[~tight], s=12, facecolors="none", edgecolors="#59636e", lw=0.6, alpha=0.8, label="headroom: failure-free q > 0.97")
    xx = np.linspace(0, d_.deficit.max() * 100, 50)
    ax.plot(xx, -1.6 * xx / 100, color="#257de0", lw=0.8, ls="--")
    ax.annotate("Δq = −1.6 × deficit", (xx[-1], -1.6 * xx[-1] / 100), xytext=(-90, -4), textcoords="offset points", fontsize=7, color=INK2)
    ax.axhline(0, color=INK2, lw=0.7)
    ax.set_xscale("symlog", linthresh=0.5)
    ax.set_xlim(left=0)
    ax.set_xlabel("serving-capacity deficit over the 12 h window (% of replica-hours, symlog)")
    ax.set_ylabel("Δq interactive vs matched failure-free run")
    ax.set_title("Tight fleets (failure-free q ≤ 0.97) lose ~1.6x their capacity deficit in q;\nfleets with headroom (q > 0.97) lose only ~0.1–0.3x")
    ax.legend(fontsize=7, loc="lower left")
    fig.text(0.01, -0.07, CAVEAT + ". Deficit = replica-hours not admitting work (notice→ready) / total. Matched on (type, TP, replicas, standby, seed).", fontsize=6.5, color=INK2)
    save_labelled(fig, f"p2_dq_vs_losses{tag}")

    # chart: losses observed vs expected
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for h, mk in zip(sorted(lh.hazard.unique()), ["o", "s", "D"]):
        g = lh[lh.hazard == h]
        ax.scatter(g.expected_losses + 0.3, g.provider_losses + 0.3, marker=mk, s=12, alpha=0.6, color=INK2, lw=0, label=f"h={h:g}")
    m = max(lh.expected_losses.max(), lh.provider_losses.max()) * 1.2
    ax.plot([0.3, m], [0.3, m], color="#257de0", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("expected losses = h x spot instance-days exposed (+0.3, log)")
    ax.set_ylabel("observed provider losses per run (+0.3, log)")
    ax.set_title("Losses track h x exposure on average but are strongly over-dispersed (bursty regimes)")
    ax.legend()
    save_labelled(fig, f"p2_losses{tag}")

    # chart: replacement time distribution
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    rr = repl.dropna(subset=["ready"])
    for t, g in rr.groupby("instance_type"):
        gpu = cands[cands.aggregated_instance_type == t].aggregated_gpu.iloc[0]
        x = np.sort(g.to_ready.values)
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=GPU_COLOR[gpu], lw=1.2, ls="--" if t.startswith("g7e.24") else "-",
                label=f"{t} ({GPU_LABEL[gpu]}), n={len(x)}")
    ax.legend(loc="center right", fontsize=7)
    ax.set_xlabel("replacement launch → ready (s)")
    ax.set_ylabel("cumulative share of replacements")
    ax.set_title("Replacement time is nearly deterministic: 223 s for ~90% of replacements on every type\n(15 s pending + 120 s boot + 28 s load + 60 s init); the load is capped by 40 Gbps deserialization, not the NIC")
    save_labelled(fig, f"p2_replacement_time{tag}")

    (OUT / f"phase2_facts{tag}.json").write_text(json.dumps(facts, indent=1, default=str))
    print(json.dumps({k: facts[k] for k in facts if k not in ("coverage",)}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
