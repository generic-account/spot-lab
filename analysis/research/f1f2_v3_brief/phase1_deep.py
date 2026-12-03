"""Phase-1 (failure-free) deep dive: SLO-miss decomposition, latency plausibility, cost check,
backlog, selection vs held-out, Little's-law check. Writes out/*.csv, out/phase1_facts.json and
charts/p1_*.png.

  cd /home/agent/workspace/spot-lab-f1f2
  /home/agent/workspace/spot-lab/.venvs/tools/bin/python <this dir>/phase1_deep.py [--ff DIR] [--plan DIR]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (CAVEAT, CHARTS, DEFAULT_FF, DEFAULT_PLAN, GPU_COLOR, GPU_LABEL, GPU_ORDER, INK2, OUT,
                    REPO, TP_MARKER, hist_frac_above, hist_merge, hist_quantile, load_runs, provider_prices, save,
                    style)

SLO = {"interactive": (2.0, 1.5e-4, 0.1), "relaxed": (10.0, 3e-4, 0.2)}
WORKLOAD = REPO / "data/workloads/mooncake-conversation.c131072.jsonl"


def workload_stats():
    p = WORKLOAD if WORKLOAD.exists() else Path("/home/agent/workspace/spot-lab/data/workloads") / WORKLOAD.name
    r = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    inp = np.array([x["input_tokens"] for x in r], float)
    out = np.array([x["output_tokens"] for x in r], float)
    seen, hit, tot = set(), 0, 0
    for x in r:
        for b in x["blocks"]:
            tot += 1
            hit += b in seen
            seen.add(b)
    return dict(n=len(r), rate_per_s=len(r) / (max(x["arrival_s"] for x in r) or 1), in_mean=inp.mean(),
                in_p50=np.percentile(inp, 50), in_p90=np.percentile(inp, 90), in_p99=np.percentile(inp, 99),
                in_max=inp.max(), out_mean=out.mean(), out_p50=np.percentile(out, 50), in_out_ratio=inp.sum() / out.sum(),
                block_reuse_upper_bound=hit / tot, inp=inp)


def miss_bounds(row, L):
    """Bounds on the TTFT / TPOT miss shares from the marginal histograms (no joint data stored).
    TPOT miss share is exact (mean-TPOT per request vs a constant bound); TTFT misses are bounded:
    lower = P(TTFT > a + b*max_input) (fails for any length), upper = P(TTFT > a)."""
    a, b, tpot_max = SLO[L]
    p_tpot = hist_frac_above(row["h_tpot"], tpot_max)
    ttft_hi = hist_frac_above(row["h_ttft"], a)
    ttft_lo_any = hist_frac_above(row["h_ttft"], a + b * 126527)
    miss = 1 - row[f"q__{L}"]
    # P(TTFT miss) >= miss - P(TPOT miss)  (union bound), and >= P(TTFT > bound at max length)
    ttft_lo = max(ttft_lo_any, miss - p_tpot, 0.0)
    return dict(miss=miss, p_tpot_miss=p_tpot, ttft_miss_lo=ttft_lo, ttft_miss_hi=min(ttft_hi, miss))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ff", type=Path, default=DEFAULT_FF)
    ap.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    df = load_runs(a.ff, a.plan, with_instances=True)
    df = df[df.status == "ok"].copy()
    df["serving_key"] = df["instance_type"] + " TP" + df["tp"].astype(str) + " x" + df["replicas"].astype(str) + " sb" + df["standby"].astype(str)
    df["active_gpus"] = df["replicas"] * df["tp"]
    facts = {}

    # ---------------- workload
    w = workload_stats()
    facts["workload"] = {k: (float(v) if not isinstance(v, np.ndarray) else None) for k, v in w.items() if k != "inp"}

    # ---------------- cost check: price x hours x (1 - discount) per instance class
    prices = provider_prices()
    hrs = df["window_s"] / 3600.0

    def expected(r):
        p = prices[r["instance_type"]]["on_demand_per_hour"]
        n_act = r["n_spot_inst"] + r["n_od_inst"]
        return (r["n_spot_inst"] * p * (1 - r["discount"]) + r["n_od_inst"] * p + r["n_standby_inst"] * p * (1 - r["discount"])) * r["window_s"] / 3600.0, n_act

    ex = df.apply(lambda r: expected(r)[0], axis=1)
    df["cost_expected"] = ex
    df["cost_rel_err"] = (df["cost"] - ex) / ex
    df["inst_vs_bill_err"] = (df["inst_bill_sum"] - df["cost"]).abs()
    df["daily_vs_bill_err"] = (df["daily_cost_sum"] - df["cost"]).abs()
    df["n_inst_expected"] = np.ceil(df["replicas"] / df["replicas_per_instance"])
    facts["cost_check"] = dict(
        max_abs_rel_err=float(df["cost_rel_err"].abs().max()), max_inst_vs_bill=float(df["inst_vs_bill_err"].max()),
        max_daily_vs_bill=float(df["daily_vs_bill_err"].max()),
        n_active_inst_mismatch=int(((df["n_spot_inst"] + df["n_od_inst"]) != df["n_inst_expected"]).sum()),
        nonserving_bill_items=float(df[["bill_idle", "bill_startup", "bill_noticed", "bill_refunded", "bill_transfer"]].abs().sum().sum()),
        window_h=float(hrs.iloc[0]))

    # ---------------- per-run SLO decomposition
    recs = []
    for _, r in df.iterrows():
        for L in SLO:
            m = miss_bounds(r, L)
            recs.append(dict(run=r["run"], serving_key=r["serving_key"], L=L, **m))
    mb = pd.DataFrame(recs)

    agg = dict(gpu=("gpu", "first"), instance_type=("instance_type", "first"), tp=("tp", "first"), replicas=("replicas", "first"),
               standby=("standby", "first"), policy=("policy", "first"), active_gpus=("active_gpus", "first"),
               q_int=("q__interactive", "mean"), q_int_sd=("q__interactive", "std"), q_rel=("q__relaxed", "mean"),
               ttft_p50=("ttft_p50", "mean"), ttft_p90=("ttft_p90", "mean"), ttft_p99=("ttft_p99", "mean"),
               tpot_p50=("tpot_p50", "mean"), tpot_p90=("tpot_p90", "mean"), tpot_p99=("tpot_p99", "mean"),
               e2e_p50=("e2e_p50", "mean"), e2e_mean=("e2e_mean", "mean"), max_gap_p50=("max_gap_p50", "mean"),
               max_gap_p99=("max_gap_p99", "mean"), backlog_q_end=("backlog_q_end", "mean"),
               backlog_growing_share=("backlog_growing", "mean"), arrivals=("window_arrivals", "mean"),
               cost=("cost", "mean"), n_slo=("n_slo__interactive", "mean"), measured_frac=("measured_frac", "first"),
               kv_tokens=("kv_tokens_per_replica", "first"), wall_s=("wall_s", "mean"))
    g = df.groupby("serving_key").agg(**agg)
    for L in SLO:
        s = mb[mb.L == L].groupby("serving_key")[["miss", "p_tpot_miss", "ttft_miss_lo", "ttft_miss_hi"]].mean()
        s.columns = [f"{c}__{L}" for c in s.columns]
        g = g.join(s)
    g["usd_per_k_slo"] = 1000 * g["cost"] / g["n_slo"]
    lam = g["arrivals"] / 43200.0
    g["littles_L"] = lam * g["e2e_mean"]           # mean in-system requests
    g["littles_ratio"] = g["backlog_q_end"] / g["littles_L"]
    g["inflight_per_replica"] = g["littles_L"] / g["replicas"]
    g = g.sort_values(["gpu", "tp", "instance_type", "replicas", "standby"])
    g.to_csv(OUT / "p1_serving_groups.csv")

    # selection vs heldout and seed spread
    sp = df.groupby(["serving_key", "split"])["q__interactive"].mean().unstack()
    sp["diff"] = sp["heldout"] - sp["selection"]
    cst = df.groupby(["serving_key", "split"]).apply(lambda x: x["cost"].sum() / x["n_slo__interactive"].sum()).unstack()
    facts["split"] = dict(max_abs_q_diff=float(sp["diff"].abs().max()), mean_q_diff=float(sp["diff"].mean()),
                          max_rel_J_diff=float(((cst["heldout"] - cst["selection"]) / cst["selection"]).abs().max()),
                          arrivals_range=[int(df.window_arrivals.min()), int(df.window_arrivals.max())])
    # drain vs OPF duplicate serving (same instance type/TP/replicas, standby 0 vs 1)
    pair = df.groupby(["instance_type", "tp", "replicas", "standby"])["q__interactive"].mean().unstack()
    pair = pair.dropna()
    facts["standby_vs_none_max_q_diff"] = float((pair[1] - pair[0]).abs().max()) if len(pair) else None
    facts["n_groups_with_both_standby"] = int(len(pair))
    # g7e.24xlarge vs g7e.48xlarge TP4 (same GPUs per replica)
    t4 = df[(df.gpu == "rtx_pro_6000_server") & (df.tp == 4)].groupby(["replicas", "instance_type"])["q__interactive"].mean().unstack()
    facts["rtx_tp4_24x_vs_48x"] = t4.round(4).reset_index().to_dict(orient="records")
    facts["backlog"] = dict(growing_share=float(df.backlog_growing.mean()), max_q_end_frac=float((df.backlog_q_end / df.window_arrivals).max()),
                            littles_ratio_range=[float(g.littles_ratio.min()), float(g.littles_ratio.max())])
    facts["wall_s"] = dict(mean=float(df.wall_s.mean()), max=float(df.wall_s.max()), by_gpu=df.groupby("gpu").wall_s.mean().round(0).to_dict())
    facts["max_gap_vs_tpot"] = "max_gap is not part of either SLO (max_gap_g_s defaults to inf)"
    (OUT / "phase1_facts.json").write_text(json.dumps(facts, indent=1, default=str))
    print(json.dumps(facts, indent=1, default=str)[:4000])

    # one row per (instance type, TP, replicas): drop the standby duplicate (identical serving)
    gu = g.reset_index().sort_values("standby").drop_duplicates(["instance_type", "tp", "replicas"])
    gu["shape"] = gu["gpu"].map(GPU_LABEL) + " TP" + gu["tp"].astype(str)
    gu.loc[gu.instance_type == "g7e.24xlarge", "shape"] += " (4-GPU inst)"
    gu.to_csv(OUT / "p1_serving_unique.csv", index=False)

    # ---------------- chart 1: Q vs active GPUs
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for shape, s in gu.groupby("shape"):
        s = s.sort_values("active_gpus")
        gpu = s.gpu.iloc[0]
        ax.plot(s.active_gpus, s.q_int, color=GPU_COLOR[gpu], marker=TP_MARKER[int(s.tp.iloc[0])], lw=1.0,
                ls="--" if "4-GPU" in shape else "-")
        ax.annotate(shape, (s.active_gpus.iloc[-1], s.q_int.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                    fontsize=7, color=INK2, va="center")
    ax.axhline(0.95, color=INK2, lw=0.8, ls=":")
    ax.text(ax.get_xlim()[0] + 2, 0.955, "q_min = 0.95", fontsize=7, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel("active GPUs in the fleet (log scale)")
    ax.set_ylabel("share of requests meeting 'interactive' SLO")
    ax.set_title("Adding replicas cannot lift L40S / RTX Pro past ~0.56 / ~0.82:\nthe miss is per-replica step time, not queueing")
    fig.text(0.01, -0.02, CAVEAT + ". Failure-free, mean of 4 seeds.", fontsize=6.5, color=INK2)
    save(fig, "p1_q_vs_gpus")

    # ---------------- chart 2: miss decomposition at the largest fleet per shape
    big = gu.sort_values("active_gpus").groupby("shape").tail(1).sort_values("q_int")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    y = np.arange(len(big))
    ax.hlines(y, big["ttft_miss_lo__interactive"], big["ttft_miss_hi__interactive"], color="#9aa4ae", lw=4, alpha=0.6)
    ax.plot(big["miss__interactive"], y, "o", color="#1f2328", ms=6, label="total miss (1 − q)")
    ax.plot(big["p_tpot_miss__interactive"], y, "s", color="#c23a8e", ms=5, mfc="white", label="TPOT > 0.1 s (exact)")
    ax.plot([], [], color="#9aa4ae", lw=4, alpha=0.6, label="TTFT miss, bounds from marginals")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{s}  x{int(r)}" for s, r in zip(big["shape"], big["replicas"])], fontsize=7.5)
    ax.set_xlabel("share of counted requests")
    ax.set_title("Both latencies fail on L40S / RTX Pro: TPOT > 0.1 s for 6–30% of requests\nand TTFT for at least 11–18% more; H100/H200 misses are mostly TPOT")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.62))
    fig.text(0.01, -0.02, CAVEAT + ". TTFT bounds: lower=max(P(TTFT>21.7 s), miss−TPOT miss), upper=P(TTFT>2 s).", fontsize=6.5, color=INK2)
    save(fig, "p1_miss_decomposition")

    # ---------------- chart 3/4: TTFT and TPOT CDFs (largest fleet per GPU type, best TP)
    pick = gu.sort_values(["q_int"]).groupby("gpu").tail(1)
    for metric, xlab, bound, title in (
        ("ttft", "TTFT (s, log scale)", [2.0, 2.0 + 1.5e-4 * w["in_p90"]],
         "TTFT tails: H100/H200 reach p99 ≈ 5 s, L40S/RTX Pro ≈ 22–31 s\n(prefill of long prompts dominates; medians are all < 2 s)"),
        ("tpot", "mean time per output token (s, log scale)", [0.1],
         "TPOT medians span 9 ms (H200 TP8) to 70 ms (L40S TP8);\nall are below the 0.1 s interactive bound at the median")):
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        for _, r in pick.iterrows():
            runs = df[(df.serving_key == r["serving_key"])]
            h = hist_merge(runs[f"h_{metric}"])
            c = np.asarray(h["counts"])
            from common import EDGES
            cdf = (h["under"] + np.cumsum(c)) / (c.sum() + h["under"] + h["over"])
            ax.plot(EDGES[1:], cdf, color=GPU_COLOR[r["gpu"]], lw=1.3)
            yl = {"h100_sxm": 0.75, "h200_sxm": 0.85, "l40s": 0.35, "rtx_pro_6000_server": 0.5}[r["gpu"]]
            i = int(np.searchsorted(cdf, yl))
            ax.annotate(f"{r['shape']} x{int(r['replicas'])}", (EDGES[1:][min(i, len(cdf) - 1)], yl), xytext=(5, -3),
                        textcoords="offset points", fontsize=7, color=INK2)
        for b in bound:
            ax.axvline(b, color=INK2, ls=":", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlim({"ttft": (0.05, 100), "tpot": (0.003, 1.0)}[metric])
        ax.set_xlabel(xlab)
        ax.set_ylabel("cumulative share of requests")
        ax.set_title(title)
        fig.text(0.01, -0.02, CAVEAT + ". Dotted: SLO bound" + (" at 0 and p90 input length" if metric == "ttft" else "") + ".", fontsize=6.5, color=INK2)
        save(fig, f"p1_{metric}_cdf")

    # ---------------- chart 5: TTFT p99 vs replicas (tail set by TP, not fleet size)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for shape, s in gu.groupby("shape"):
        s = s.sort_values("replicas")
        ax.plot(s.replicas, s.ttft_p99, color=GPU_COLOR[s.gpu.iloc[0]], marker=TP_MARKER[int(s.tp.iloc[0])],
                ls="--" if "4-GPU" in shape else "-")
        ax.annotate(shape, (s.replicas.iloc[-1], s.ttft_p99.iloc[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7, color=INK2, va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("replicas (log scale)")
    ax.set_ylabel("TTFT p99 (s, log scale)")
    ax.set_title("TTFT p99 flattens as replicas grow: the tail is set by per-replica prefill speed (GPU, TP)")
    fig.text(0.01, -0.02, CAVEAT + ".", fontsize=6.5, color=INK2)
    save(fig, "p1_ttft_p99_vs_replicas")

    # ---------------- chart 6: required prefill rate vs input length (why the TTFT slope bites)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    xs = np.sort(w["inp"])
    ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color="#1f2328", lw=1.2)
    for n in (2 / 1.5e-4,):
        pass
    ax.set_xscale("log")
    ax.set_xlabel("request input length (tokens, log scale)")
    ax.set_ylabel("cumulative share of requests")
    p = (xs > 13333).mean()
    ax.axvline(13333, color=INK2, ls=":", lw=0.8)
    ax.text(14000, 0.2, f"> 13.3k tokens: the per-token term dominates\nTTFT bound → needs ≥ 6.7k prefill tok/s/replica\n({p:.0%} of requests)", fontsize=7, color=INK2)
    ax.set_title(f"Workload is prefill-heavy: mean input {w['in_mean']/1000:.1f}k tokens, {w['in_out_ratio']:.0f}:1 input:output")
    save(fig, "p1_input_length_cdf")
    return df, g


if __name__ == "__main__":
    main()
