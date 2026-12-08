"""Routing / recovery policy comparison charts (experiments/policies_llama70b_pd).

    .venvs/tools/bin/python -m analysis.research.policies_compare --out data/runs/frontier-figs/policies \
        --arm spotweave_drain=RUNS:PLAN --arm kvaware_drain=RUNS:PLAN ...

Each arm is one spec's runs dir and plan dir. Per run: $ per 1k completed requests (summary
``secondary.usd_per_completed_unit``), SLO attainment q (summary ``slo``), TTFT/TPOT percentiles of the
counted completed requests (``requests.parquet``) and the router's per-worker counts. Seeds are
aggregated as mean with a min-max range. Writes ``runs.csv``, ``table.md``, ``cost_vs_slo.png`` and
``latency.png``.
"""
from __future__ import annotations

import argparse
import csv
import json
import tomllib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

LABELS = {
    "spotweave_drain": "SpotWeave-style (single zone) + drain",
    "kvaware_drain": "Default routers (kv_aware) + drain",
    "kvaware_opf": "SpotHedge-style: kv_aware + overprovision_fallback",
    "leastloaded_drain": "least_loaded (vLLM-style) + drain",
}
ORDER = list(LABELS)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # validated categorical slots 1-4 (light)
MARKERS = ["o", "s", "^", "D"]


def run_rows(arm: str, runs: Path, plan: Path) -> list[dict]:
    rows = []
    for line in (plan / "plan.jsonl").read_text().splitlines():
        entry = json.loads(line)
        key, meta = entry["planner_key"], entry["meta"]
        d = runs / key
        if not (d / "summary.json").exists():
            continue
        s = json.loads((d / "summary.json").read_text())
        cfg = tomllib.loads((plan / entry["toml"]).read_text())
        roles = cfg["candidate"]
        req = pq.read_table(d / "requests.parquet",
                            columns=["counted", "status", "ttft_s", "tpot_s"]).to_pandas()
        done = req[req.counted & (req.status == "completed")]
        pct = lambda col, q: float(np.nanpercentile(done[col], q)) if len(done) else float("nan")
        per_worker = s.get("router", {}).get("decode", {}).get("per_worker", [])
        used = sum(1 for n in per_worker if n > 0)
        rows.append({
            "arm": arm, "key": key, "mode": meta["mode"],
            "hazard": cfg.get("environment", {}).get("h_per_instance_day", 0.0) if meta["mode"] != "failure_free" else 0.0,
            "load": meta["frontier"]["value"], "rep": entry["rep"],
            "fleet": f'{roles["prefill"]["replicas"]}:{roles["decode"]["replicas"]}',
            "usd_per_1k_req": 1000 * s["secondary"]["usd_per_completed_unit"],
            "bill_usd": s["bill"]["total"],
            "q_interactive": s["slo"]["interactive"]["q"], "q_relaxed": s["slo"]["relaxed"]["q"],
            "completion": s["completed_tokens"] / max(1, s["offered_tokens"]),
            "ttft_p50": pct("ttft_s", 50), "ttft_p90": pct("ttft_s", 90),
            "tpot_p50": pct("tpot_s", 50), "tpot_p90": pct("tpot_s", 90),
            "decode_workers_used": used, "decode_workers": len(per_worker),
        })
    return rows


def aggregate(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["arm"], r["fleet"], r["hazard"], r["load"])].append(r)
    out = {}
    for k, rs in groups.items():
        agg = {"n": len(rs)}
        for m in ("usd_per_1k_req", "q_interactive", "q_relaxed", "completion", "ttft_p50", "ttft_p90",
                  "tpot_p50", "tpot_p90", "decode_workers_used"):
            v = np.array([r[m] for r in rs], dtype=float)
            agg[m] = (float(np.nanmean(v)), float(np.nanmin(v)), float(np.nanmax(v)))
        out[k] = agg
    return out


def write_table(agg: dict, path: Path) -> None:
    lines = ["| policy | fleet P:D | hazard | load | n | $/1k req | q interactive | q relaxed | TTFT p50 / p90 s "
             "| TPOT p50 / p90 ms | decode workers used |", "|" + "---|" * 11]
    for k in sorted(agg, key=lambda k: (k[1], k[2], k[3], ORDER.index(k[0]))):
        a = agg[k]
        lines.append(f"| {LABELS[k[0]]} | {k[1]} | {k[2]:g} | {k[3]:g} | {a['n']} | {a['usd_per_1k_req'][0]:.2f} "
                     f"| {a['q_interactive'][0]:.3f} | {a['q_relaxed'][0]:.3f} "
                     f"| {a['ttft_p50'][0]:.2f} / {a['ttft_p90'][0]:.2f} "
                     f"| {1e3 * a['tpot_p50'][0]:.1f} / {1e3 * a['tpot_p90'][0]:.1f} | {a['decode_workers_used'][0]:.1f} |")
    path.write_text("\n".join(lines) + "\n")


def plot(agg: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                         "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "font.size": 9})
    fleets = sorted({k[1] for k in agg}, key=lambda f: int(f.split(":")[0]))
    hazards = sorted({k[2] for k in agg})
    loads = sorted({k[3] for k in agg})
    arms = [a for a in ORDER if any(k[0] == a for k in agg)]

    # Cost vs SLO attainment: one panel per fleet x hazard; each policy is a path over loads.
    fig, axes = plt.subplots(len(fleets), len(hazards), figsize=(5.2 * len(hazards), 4.0 * len(fleets)),
                             squeeze=False, sharey="row")
    for i, fleet in enumerate(fleets):
        for j, hz in enumerate(hazards):
            ax = axes[i][j]
            for c, arm in enumerate(arms):
                pts = [(agg[k]["q_interactive"], agg[k]["usd_per_1k_req"], k[3]) for k in sorted(agg)
                       if k[0] == arm and k[1] == fleet and k[2] == hz]
                if not pts:
                    continue
                x = [p[0][0] for p in pts]
                y = [p[1][0] for p in pts]
                xerr = [[p[0][0] - p[0][1] for p in pts], [p[0][2] - p[0][0] for p in pts]]
                # Slot 1 (SpotWeave-style) often coincides with the default routers: draw it on top, hollow.
                hollow = dict(ms=11, mfc="none", mec=COLORS[c], mew=2, zorder=5) if c == 0 else \
                    dict(ms=7, mec="white", mew=1.5)
                ax.errorbar(x, y, xerr=xerr, color=COLORS[c], marker=MARKERS[c], lw=2, capsize=0,
                            elinewidth=1, label=LABELS[arm], **hollow)
                if c == 0:
                    for xx, yy, (_, _, ld) in zip(x, y, pts):
                        ax.annotate(f"load {ld:g}", (xx, yy), textcoords="offset points", xytext=(6, 6),
                                    fontsize=8, color="#666666")
            ax.set_title(f"P:D {fleet} replicas (p5 TP4), " + ("failure-free" if hz == 0 else f"hazard {hz:g}/inst-day"),
                         fontsize=9, color="#191919")
            ax.set_xlim(-0.03, 1.03)
            ax.set_xlabel("interactive SLO attainment q (mean; bar = seed range)")
            if j == 0:
                ax.set_ylabel("$ per 1k completed requests")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Llama-3.1-70B BF16 P/D, one AWS zone: cost vs SLO attainment by policy (vLLM 0.32-class)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.savefig(out / "cost_vs_slo.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Latency: TTFT p90 and TPOT p90 vs load; solid = hazard arm, dotted = failure-free.
    fig, axes = plt.subplots(2, len(fleets), figsize=(5.2 * len(fleets), 7.6), squeeze=False)
    for j, fleet in enumerate(fleets):
        for i, (metric, scale, ylabel) in enumerate((("ttft_p90", 1.0, "TTFT p90 (s, log)"),
                                                      ("tpot_p90", 1e3, "TPOT p90 (ms)"))):
            ax = axes[i][j]
            for c, arm in enumerate(arms):
                for hz in hazards:
                    ks = [k for k in sorted(agg) if k[0] == arm and k[1] == fleet and k[2] == hz]
                    if not ks:
                        continue
                    ax.plot([k[3] for k in ks], [scale * agg[k][metric][0] for k in ks], color=COLORS[c],
                            marker=MARKERS[c], ms=6, lw=2 if hz else 1.2, ls="-" if hz else ":",
                            mec="white", mew=1.2, label=LABELS[arm] if hz == max(hazards) else None)
            ax.set_xscale("log", base=2)
            ax.set_xticks(loads, [f"{l:g}" for l in loads])
            if metric == "ttft_p90":
                ax.set_yscale("log")
            ax.set_xlabel("load (arrival-rate multiplier)")
            ax.set_ylabel(ylabel)
            ax.set_title(f"P:D {fleet}; solid = hazard {max(hazards):g}, dotted = failure-free", fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Llama-3.1-70B BF16 P/D, one AWS zone: p90 latency by policy (vLLM 0.32-class)", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.savefig(out / "latency.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--arm", action="append", required=True, help="NAME=RUNS_DIR:PLAN_DIR")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in a.arm:
        name, paths = spec.split("=", 1)
        runs, plan = paths.split(":", 1)
        rows += run_rows(name, Path(runs), Path(plan))
    with open(a.out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    agg = aggregate(rows)
    write_table(agg, a.out / "table.md")
    plot(agg, a.out)
    print(f"{len(rows)} runs, {len(agg)} cells -> {a.out}")


if __name__ == "__main__":
    main()
