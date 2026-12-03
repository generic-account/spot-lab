"""Epoch-AI / InferenceX-style views from failure-free runs: per-user speed vs throughput per GPU,
concurrency per GPU vs per-user speed (Epoch IPI capacity-curve analogue), cost per 1M tokens vs
per-user speed, and latency vs per-replica load. Each run is ONE operating point at a fixed
offered load (3.4 req/s, 12k-token mean prompts); varying the replica count is the only load knob,
so every frontier here is a load sweep over a narrow range, not a saturation sweep.

  cd /home/agent/workspace/spot-lab-f1f2
  /home/agent/workspace/spot-lab/.venvs/tools/bin/python <this dir>/frontiers.py [--ff DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (CAVEAT, DEFAULT_FF, DEFAULT_PLAN, GPU_COLOR, GPU_LABEL, GPU_ORDER, INK2, OUT, TP_MARKER, load_runs,
                    provider_prices, save, style)


def pareto(x, y):
    """Indices on the upper-right frontier (maximize both)."""
    order = np.argsort(-np.asarray(x))
    best, keep = -np.inf, []
    for i in order:
        if y[i] > best:
            keep.append(i)
            best = y[i]
    return sorted(keep, key=lambda i: x[i])


def legend_handles(ax):
    for g in GPU_ORDER:
        ax.scatter([], [], color=GPU_COLOR[g], marker="o", s=18, label=GPU_LABEL[g])
    for tp, m in TP_MARKER.items():
        if tp > 1:
            ax.scatter([], [], color=INK2, marker=m, s=18, facecolors="none", label=f"TP{tp}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ff", type=Path, default=DEFAULT_FF)
    ap.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    a = ap.parse_args()
    style()
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_runs(a.ff, a.plan)
    df = df[(df.status == "ok") & (df.standby == 0)]
    prices = provider_prices()
    T = df.window_s.iloc[0]
    df = df.assign(active_gpus=df.replicas * df.tp, n_inst=np.ceil(df.replicas / df.replicas_per_instance))
    g = df.groupby(["instance_type", "tp", "replicas"]).agg(
        gpu=("gpu", "first"), active_gpus=("active_gpus", "first"), n_inst=("n_inst", "first"),
        arrivals=("window_arrivals", "mean"), delivered=("delivered_tokens", "mean"), completed=("completed_tokens", "mean"),
        n_counted=("n_counted", "mean"), q=("q__interactive", "mean"), q_rel=("q__relaxed", "mean"),
        tpot_p50=("tpot_p50", "mean"), tpot_mean=("tpot_mean", "mean"), tpot_p90=("tpot_p90", "mean"),
        ttft_p50=("ttft_p50", "mean"), ttft_p90=("ttft_p90", "mean"), e2e_mean=("e2e_mean", "mean"),
        max_gap_p50=("max_gap_p50", "mean")).reset_index()
    # g7e.48xlarge TP4 duplicates g7e.24xlarge TP4 exactly (same GPUs/replica, same $/GPU): keep 24xlarge
    g = g[~((g.instance_type == "g7e.48xlarge") & (g.tp == 4))]
    g["lam"] = g.arrivals / T
    g["out_tps_per_gpu"] = g.delivered / T / g.active_gpus
    g["tot_tps_per_gpu"] = g.completed / T / g.active_gpus
    g["user_tps"] = 1.0 / g.tpot_p50
    g["user_tps_mean"] = 1.0 / g.tpot_mean
    g["conc"] = g.lam * g.e2e_mean
    g["conc_per_gpu"] = g.conc / g.active_gpus
    g["conc_per_replica"] = g.conc / g.replicas
    g["lam_per_replica"] = g.lam / g.replicas
    g["od_cost"] = [prices[t]["on_demand_per_hour"] * n * T / 3600 for t, n in zip(g.instance_type, g.n_inst)]
    g["usd_per_m_out_od"] = g.od_cost / g.delivered * 1e6
    g["usd_per_m_tot_od"] = g.od_cost / g.completed * 1e6
    g["usd_per_m_out_spot"] = 0.4 * g.usd_per_m_out_od
    g["usd_per_gpu_h"] = [prices[t]["on_demand_per_hour"] / prices[t]["gpus"] for t in g.instance_type]
    # implied prefill rate per GPU from the median max inter-token gap (one mixed step with a full
    # prefill chunk: 8192 tokens, 2048 on L40S per the vllm_default tier)
    chunk = np.where(g.gpu == "l40s", 2048, 8192)
    g["implied_prefill_tps_per_gpu"] = chunk / g.max_gap_p50 / g.tp
    g["label"] = g.gpu.map(GPU_LABEL) + " TP" + g.tp.astype(str)
    g.to_csv(OUT / "frontier_points.csv", index=False)
    print(g[["label", "replicas", "active_gpus", "q", "user_tps", "out_tps_per_gpu", "tot_tps_per_gpu", "conc_per_gpu",
             "conc_per_replica", "usd_per_m_out_od", "usd_per_m_tot_od", "implied_prefill_tps_per_gpu", "ttft_p90"]].round(2).to_string())

    def scatter(ax, x, y, ann=True, frontier=True, label_last=True):
        for gpu, s in g.groupby("gpu"):
            for tp, t in s.groupby("tp"):
                ax.scatter(t[x], t[y], color=GPU_COLOR[gpu], marker=TP_MARKER[tp], s=22, lw=0.5, edgecolors="white", zorder=3)
            if frontier:
                k = pareto(s[x].values, s[y].values) if frontier is True else None
                fs = s.iloc[k]
                ax.plot(fs[x], fs[y], color=GPU_COLOR[gpu], lw=1.0, zorder=2)
            if ann:
                r = s.loc[s[y].idxmax()]
                ax.annotate(GPU_LABEL[gpu], (r[x], r[y]), xytext=(5, 3), textcoords="offset points", fontsize=7.5, color=INK2)

    # E1: per-user speed vs output throughput per GPU
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    scatter(ax, "out_tps_per_gpu", "user_tps")
    legend_handles(ax)
    ax.legend(loc="upper right", ncol=2, fontsize=7)
    ax.set_xlabel("output tokens/s per GPU (fleet-average at the fixed offered load)")
    ax.set_ylabel("per-user decode speed, 1 / median TPOT (tokens/s/user)")
    ax.set_title("Throughput vs interactivity, Epoch/InferenceX style: H200 > H100 >> RTX Pro > L40S;\nfewer GPUs buys throughput per GPU at the cost of per-user speed")
    fig.text(0.01, -0.03, CAVEAT + ". Prefill-heavy load (35:1 input:output), so output tok/s/GPU is ~30x below decode-only benchmarks.", fontsize=6.5, color=INK2)
    save(fig, "e1_speed_vs_throughput_per_gpu")

    # E1b: same against total processed tokens/s per GPU (input + output)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    scatter(ax, "tot_tps_per_gpu", "user_tps")
    legend_handles(ax)
    ax.legend(loc="lower left", ncol=2, fontsize=7)
    ax.set_xlabel("processed tokens/s per GPU (input + output, incl. prefix-cached input)")
    ax.set_ylabel("per-user decode speed, 1 / median TPOT (tokens/s/user)")
    ax.set_title("Counting prompt tokens, H100/H200 GPUs process 0.9–1.8k tok/s at 33–110 tok/s/user;\nL40S ~250 tok/s/GPU at ~15 tok/s/user (x = offered load / GPUs, not capacity)")
    fig.text(0.01, -0.03, CAVEAT + ".", fontsize=6.5, color=INK2)
    save(fig, "e1b_speed_vs_total_tokens_per_gpu")

    # E2: Epoch IPI capacity-curve analogue: concurrent requests per GPU vs per-user speed
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for gpu, s in g.groupby("gpu"):
        for tp, t in s.groupby("tp"):
            ax.scatter(t.user_tps, t.conc_per_gpu, color=GPU_COLOR[gpu], marker=TP_MARKER[tp], s=22, lw=0.5, edgecolors="white", zorder=3)
        k = pareto(s.user_tps.values, s.conc_per_gpu.values)
        fs = s.iloc[k]
        ax.plot(fs.user_tps, fs.conc_per_gpu, color=GPU_COLOR[gpu], lw=1.0)
        r = s.loc[s.conc_per_gpu.idxmax()]
        ax.annotate(GPU_LABEL[gpu], (r.user_tps, r.conc_per_gpu), xytext=(5, 3), textcoords="offset points", fontsize=7.5, color=INK2)
    legend_handles(ax)
    ax.legend(loc="upper right", ncol=2, fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("per-user decode speed, 1 / median TPOT (tokens/s/request, log)")
    ax.set_ylabel("requests in flight per GPU (Little's law: λ·E[e2e] / GPUs)")
    ax.set_title("Epoch IPI-style capacity points: H100/H200 hold 0.3–2 requests per GPU at 33–110 tok/s/req;\nthe points are load-limited, not saturated, so they understate capacity")
    fig.text(0.01, -0.03, CAVEAT + ". Not saturation capacity: offered load is fixed, so concurrency reflects the load, not the limit.", fontsize=6.5, color=INK2)
    save(fig, "e2_capacity_concurrency_per_gpu")

    # E3: cost per 1M output tokens (on-demand) vs per-user speed
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for gpu, s in g.groupby("gpu"):
        for tp, t in s.groupby("tp"):
            ax.scatter(t.user_tps, t.usd_per_m_out_od, color=GPU_COLOR[gpu], marker=TP_MARKER[tp], s=22, lw=0.5, edgecolors="white", zorder=3)
        # lower-right frontier: max speed, min cost
        k = pareto(s.user_tps.values, -s.usd_per_m_out_od.values)
        fs = s.iloc[k]
        ax.plot(fs.user_tps, fs.usd_per_m_out_od, color=GPU_COLOR[gpu], lw=1.0)
        r = s.loc[s.usd_per_m_out_od.idxmin()]
        ax.annotate(GPU_LABEL[gpu], (r.user_tps, r.usd_per_m_out_od), xytext=(5, -9), textcoords="offset points", fontsize=7.5, color=INK2)
    legend_handles(ax)
    ax.legend(loc="upper right", ncol=2, fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("per-user decode speed, 1 / median TPOT (tokens/s/user, log)")
    ax.set_ylabel("on-demand \\$ per 1M output tokens (log)")
    ax.set_title("\\$ per 1M output tokens vs speed (on-demand AWS list prices): the cheapest SLO-feasible point is\nH100 TP4 x6 at \\$39/M (\\$16/M at 60% spot); L40S costs ~4x more per token at ~1/2–1/7 the speed")
    fig.text(0.01, -0.03, CAVEAT + ". Each output token carries ~35 prompt tokens here; divide by ~36 for a blended $/M (input+output).", fontsize=6.5, color=INK2)
    save(fig, "e3_cost_per_mtok_vs_speed")

    # E4: TPOT vs in-flight requests per replica (batch occupancy proxy)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for lab, s in g.groupby("label"):
        s = s.sort_values("conc_per_replica")
        gpu = s.gpu.iloc[0]
        ax.plot(s.conc_per_replica, s.tpot_p50 * 1000, color=GPU_COLOR[gpu], marker=TP_MARKER[int(s.tp.iloc[0])], ms=4)
        ax.annotate(lab, (s.conc_per_replica.iloc[-1], s.tpot_p50.iloc[-1] * 1000), xytext=(4, 0), textcoords="offset points", fontsize=7, color=INK2, va="center")
    ax.set_xlabel("requests in flight per replica (Little's law)")
    ax.set_ylabel("median TPOT (ms)")
    ax.set_title("TPOT rises with in-flight requests per replica; at equal occupancy the GPU/TP choice\nsets a 5–7x spread (H200 TP8 ≈ 9 ms vs L40S TP8 ≈ 65 ms)")
    fig.text(0.01, -0.03, CAVEAT + ". Range limited to the sizing sweep (+0/+1/+2 headroom).", fontsize=6.5, color=INK2)
    save(fig, "e4_tpot_vs_inflight_per_replica")

    # E5: TTFT p90 vs arrival rate per replica
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for lab, s in g.groupby("label"):
        s = s.sort_values("lam_per_replica")
        gpu = s.gpu.iloc[0]
        ax.plot(s.lam_per_replica, s.ttft_p90, color=GPU_COLOR[gpu], marker=TP_MARKER[int(s.tp.iloc[0])], ms=4)
        ax.annotate(lab, (s.lam_per_replica.iloc[-1], s.ttft_p90.iloc[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7, color=INK2, va="center")
    ax.set_xscale("log")
    ax.set_xlabel("arrival rate per replica (requests/s, log)")
    ax.set_ylabel("TTFT p90 (s)")
    ax.set_title("TTFT p90 vs load per replica: H100/H200 stay < 3.5 s up to ~1 req/s/replica (TP8);\nL40S/RTX Pro sit at 6–8 s even at 0.15–0.25 req/s/replica")
    fig.text(0.01, -0.03, CAVEAT + ".", fontsize=6.5, color=INK2)
    save(fig, "e5_ttft_vs_load_per_replica")


if __name__ == "__main__":
    main()
