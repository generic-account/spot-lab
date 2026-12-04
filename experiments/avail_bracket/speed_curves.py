"""Stage 1, Epoch-IPI-style view: good output tokens per dollar vs required per-user decode speed.

For every run, a counted request is "good at speed s" if it completed, its TTFT meets the relaxed
TTFT bound (10 s + 0.3 ms per input token, held fixed), and its own decode speed 1/TPOT >= s.
For each fleet, variant (V0 / V0.5 / V1 / V2) and eviction rate h, the curve is

    y(s) = sum over held-out reps of good output tokens at speed s / sum of held-out cost  (tokens/$)

on a log speed grid. All-on-demand fleets use their failure-free runs in every variant. The envelope
is the max over fleets at each s. The index of a curve is its mean of y over log s on a common
range (Epoch IPI's equal weight per doubling); reported as V/V0 ratios. Bands: 90% percentile
bootstrap over held-out reps (paired across variants by rep).

Usage: python -m experiments.avail_bracket.speed_curves RUNS_DIR PLAN_DIR OUT_DIR [--workers N]
"""
from __future__ import annotations

import argparse
import json
import os
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from analysis.avail_grid import describe_from_config
from experiments.avail_bracket.curves import fleet_label

VARIANTS = ("V0", "V0.5", "V1", "V2")
GRID = np.geomspace(2.0, 40.0, 121)          # tokens/s per request
TTFT_A, TTFT_B = 10.0, 3e-4                   # relaxed TTFT bound, held fixed
COLS = ["counted", "status", "ttft_s", "tpot_s", "input_tokens", "output_tokens"]
N_BOOT = 400


def _run_curve(args) -> tuple[str, np.ndarray, float]:
    key, run_dir = args
    t = pq.read_table(run_dir / "requests.parquet", columns=COLS)
    t = t.filter(pc.field("counted"))
    d = t.to_pandas()
    ok = (d.status == "completed") & (d.ttft_s <= TTFT_A + TTFT_B * d.input_tokens) & (d.tpot_s > 0)
    speed = (1.0 / d.tpot_s[ok]).to_numpy()
    toks = d.output_tokens[ok].to_numpy(dtype=float)
    order = np.argsort(speed)
    speed, toks = speed[order], toks[order]
    tail = np.concatenate([np.cumsum(toks[::-1])[::-1], [0.0]])     # tokens from requests with speed >= speed[i]
    idx = np.searchsorted(speed, GRID, side="left")
    good = tail[idx]
    nreq = (len(speed) - idx).astype(float)                              # requests good at speed s
    cost = json.loads((run_dir / "summary.json").read_text())["bill"]["total"]
    return key, good, cost, nreq, float(len(d))


def load(runs_dir: Path, plan_dir: Path, workers: int) -> pd.DataFrame:
    meta = []
    for line in (plan_dir / "plan.jsonl").read_text().splitlines():
        r = json.loads(line)
        cfg = tomllib.loads((plan_dir / r["toml"]).read_text())
        d = describe_from_config(cfg, r["meta"])
        fleet = fleet_label(cfg)
        if d["variant"] not in VARIANTS and not (d["variant"] == "ff" and "all-OD" in fleet):
            continue
        meta.append({"key": r["planner_key"], "fleet": fleet, "variant": d["variant"], "h": d["h"],
                     "rep": r["rep"], "split": r["split"]})
    df = pd.DataFrame(meta)
    with ProcessPoolExecutor(workers) as ex:
        res = {k: (g, c, n, m) for k, g, c, n, m in ex.map(_run_curve, [(k, runs_dir / k) for k in df.key], chunksize=8)}
    df["good"] = [res[k][0] for k in df.key]
    df["cost"] = [res[k][1] for k in df.key]
    df["nreq"] = [res[k][2] for k in df.key]
    df["M"] = [res[k][3] for k in df.key]
    return df


def options(df: pd.DataFrame, v: str, h: float) -> pd.DataFrame:
    lh = df[(df.variant == v) & (df.h == h)]
    od = df[(df.variant == "ff") & df.fleet.str.contains("all-OD")]
    return pd.concat([lh, od])


def curve(g: pd.DataFrame, reps) -> np.ndarray:
    sel = g.set_index("rep").loc[list(reps)]
    return np.sum(np.stack(sel.good.to_numpy()), axis=0) / sel.cost.sum()


def index(y: np.ndarray) -> float:
    return float(np.mean(y))     # GRID is log-uniform: equal weight per doubling


def build(df: pd.DataFrame, out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(20261204)
    held = sorted(df[df.split == "heldout"].rep.unique())
    boots = [rng.choice(held, size=len(held), replace=True) for _ in range(N_BOOT)]
    rows, idx_rows = [], []
    hs = sorted(x for x in df.h.dropna().unique() if isinstance(x, float))
    for h in hs:
        base = {}
        for v in VARIANTS:
            opt = options(df, v, h)
            if not (opt.variant == v).any():
                continue
            env_pt = np.zeros_like(GRID)
            env_bt = np.zeros((N_BOOT, len(GRID)))
            for fleet, g in opt.groupby("fleet"):
                g = g[g.split == "heldout"]
                y = curve(g, held)
                bt = np.stack([curve(g, b) for b in boots])
                env_pt = np.maximum(env_pt, y)
                env_bt = np.maximum(env_bt, bt)
                lo, hi = np.percentile(bt, [5, 95], axis=0)
                for s, a, b, c in zip(GRID, y, lo, hi):
                    rows.append({"h": h, "variant": v, "fleet": fleet, "speed": s, "tok_per_usd": a,
                                 "lo": b, "hi": c})
                base_key = (fleet,)
                idx_rows.append({"h": h, "variant": v, "fleet": fleet, "index": index(y),
                                 "_bt": np.array([index(b) for b in bt])})
            lo, hi = np.percentile(env_bt, [5, 95], axis=0)
            for s, a, b, c in zip(GRID, env_pt, lo, hi):
                rows.append({"h": h, "variant": v, "fleet": "ENVELOPE", "speed": s, "tok_per_usd": a,
                             "lo": b, "hi": c})
            idx_rows.append({"h": h, "variant": v, "fleet": "ENVELOPE", "index": index(env_pt),
                             "_bt": np.array([index(b) for b in env_bt])})
    cur = pd.DataFrame(rows)
    ix = pd.DataFrame(idx_rows)
    # ratios vs V0 (paired bootstrap: same resampled reps across variants)
    out_rows = []
    for (h, fleet), g in ix.groupby(["h", "fleet"]):
        b0 = g[g.variant == "V0"]
        if b0.empty:
            continue
        i0, bt0 = b0["index"].iloc[0], b0["_bt"].iloc[0]
        for _, r in g.iterrows():
            ratio = r["index"] / i0 if i0 else np.nan
            rb = r["_bt"] / np.where(bt0 > 0, bt0, np.nan)
            out_rows.append({"h": h, "fleet": fleet, "variant": r.variant, "index_tok_per_usd": round(r["index"], 1),
                             "ratio_vs_V0": round(ratio, 3),
                             "ratio_lo": round(float(np.nanpercentile(rb, 5)), 3),
                             "ratio_hi": round(float(np.nanpercentile(rb, 95)), 3)})
    return cur, pd.DataFrame(out_rows)


def plot(cur: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hs = sorted(cur.h.unique())
    fleets = sorted(f for f in cur.fleet.unique() if f != "ENVELOPE")
    cmap = plt.get_cmap("tab20")
    fc = {f: cmap(i % 20) for i, f in enumerate(fleets)}
    fig, axes = plt.subplots(2, len(hs), figsize=(6 * len(hs), 10), squeeze=False)
    for j, h in enumerate(hs):
        ax = axes[0][j]
        for f in fleets:
            for v, ls in (("V0", "-"), ("V1", "--")):
                c = cur[(cur.h == h) & (cur.variant == v) & (cur.fleet == f)]
                if c.empty:
                    continue
                ax.plot(c.speed, c.tok_per_usd / 1e3, ls, color=fc[f], lw=1.1, label=f if v == "V0" else None)
        ax.set_xscale("log")
        ax.set_title(f"each fleet: solid = V0 (no outages), dashed = V1; h = {h:g}/instance-day", fontsize=9)
        ax.set_xlabel("required per-user decode speed (tokens/s, log)")
        ax.set_ylabel("good output tokens per $ (thousands)")
        ax.grid(alpha=0.3, which="both")
        if j == 0:
            ax.legend(fontsize=6.5, loc="upper right")
        ax2 = axes[1][j]
        for v, col, lw in (("V0", "#1f5fa8", 2.2), ("V0.5", "#7a9cc9", 1.0), ("V1", "#c2502a", 2.2),
                           ("V2", "#7a2a12", 1.0)):
            c = cur[(cur.h == h) & (cur.variant == v) & (cur.fleet == "ENVELOPE")]
            if c.empty:
                continue
            ax2.plot(c.speed, c.tok_per_usd / 1e3, color=col, lw=lw, label=v)
            if v in ("V0", "V1"):
                ax2.fill_between(c.speed, c.lo / 1e3, c.hi / 1e3, color=col, alpha=0.15, lw=0)
        ax2.set_xscale("log")
        ax2.set_title(f"best fleet at each speed (envelope), 90% bootstrap band; h = {h:g}", fontsize=9)
        ax2.set_xlabel("required per-user decode speed (tokens/s, log)")
        ax2.set_ylabel("good output tokens per $ (thousands)")
        ax2.grid(alpha=0.3, which="both")
        ax2.legend(fontsize=8)
    fig.suptitle("Stage 1 (Llama-70B, Mooncake 128k): output tokens per dollar meeting a per-user speed requirement "
                 "(TTFT <= 10 s + 0.3 ms/input token). vLLM 0.32-class absolute costs; 12 fixed fleets; "
                 "6 held-out reps x 12 h", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "speed_curves.png", dpi=150)
    fig.savefig(out / "speed_curves.pdf")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("plan", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    df = load(a.runs, a.plan, a.workers)
    cur, ratios = build(df, a.out)
    cur.to_csv(a.out / "speed_curves.csv", index=False)
    ratios.to_csv(a.out / "speed_index.csv", index=False)
    plot(cur, a.out)
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        print(ratios[ratios.variant != "V0"].to_string(index=False))




# ------------------------------------------------------------------ service level view
def q_curves(df: pd.DataFrame) -> pd.DataFrame:
    """Per fleet: fraction of counted requests good at speed s (held-out reps pooled), and cost per
    hour-equivalent (held-out mean cost per run)."""
    rows = []
    held = df.split == "heldout"
    for (h, v), _ in df[df.variant.isin(VARIANTS)].groupby(["h", "variant"]):
        opt = options(df[held | (df.variant == "ff")], v, h)
        for fleet, g in opt[opt.split == "heldout"].groupby("fleet"):
            q = np.sum(np.stack(g.nreq.to_numpy()), axis=0) / g.M.sum()
            cost = g.cost.mean()
            for s, qq in zip(GRID, q):
                rows.append({"h": h, "variant": v, "fleet": fleet, "speed": s, "Q": qq, "cost_per_run": cost})
    return pd.DataFrame(rows)


def plot_q(qc: pd.DataFrame, out: Path, h: float = 10.0) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    fleets = sorted(qc.fleet.unique())
    cmap = plt.get_cmap("tab20")
    fc = {f: cmap(i % 20) for i, f in enumerate(fleets)}
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2))
    ax = axes[0]
    for f in fleets:
        for v, ls in (("V0", "-"), ("V1", "--")):
            c = qc[(qc.h == h) & (qc.variant == v) & (qc.fleet == f)]
            ax.plot(c.speed, c.Q, ls, color=fc[f], lw=1.1, label=f if v == "V0" else None)
    ax.set_xscale("log")
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("required per-user decode speed (tokens/s, log)")
    ax.set_ylabel("fraction of requests served at that speed (TTFT bound fixed)")
    ax.set_title(f"each fleet: solid = V0, dashed = V1; h = {h:g}", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6.3, loc="lower left")
    # cheapest fleet meeting (speed s, fraction q): region map per variant
    qs = np.linspace(0.80, 0.995, 80)
    names = {f: i for i, f in enumerate(fleets)}
    for k, v in enumerate(("V0", "V1")):
        ax = axes[1 + k]
        c = qc[(qc.h == h) & (qc.variant == v)]
        piv_q = c.pivot(index="fleet", columns="speed", values="Q")
        cost = c.groupby("fleet").cost_per_run.first()
        grid_cost = np.full((len(qs), len(GRID)), np.nan)
        grid_id = np.full((len(qs), len(GRID)), np.nan)
        for i, q in enumerate(qs):
            for j, s in enumerate(GRID):
                okf = piv_q.index[piv_q[s].to_numpy() >= q]
                if len(okf):
                    best = cost.loc[okf].idxmin()
                    grid_cost[i, j] = cost[best]
                    grid_id[i, j] = names[best]
        cm = ListedColormap([fc[f] for f in fleets])
        ax.pcolormesh(GRID, qs, grid_id, cmap=cm, vmin=-0.5, vmax=len(fleets) - 0.5, shading="nearest", alpha=0.85)
        base = np.nanmin(grid_cost)
        cs = ax.contour(GRID, qs, grid_cost / base, levels=[1.1, 1.25, 1.5, 2, 3], colors="k", linewidths=0.7)
        ax.clabel(cs, fmt=lambda x: f"{x:g}x", fontsize=7)
        ax.set_xscale("log")
        ax.set_xlabel("required per-user decode speed (tokens/s, log)")
        ax.set_ylabel("required fraction of requests served")
        ax.set_title(f"{v}: cheapest fleet meeting (speed, fraction); contours = cost vs cheapest; white = none",
                     fontsize=8.5)
    fig.suptitle(f"Stage 1, h = {h:g} evictions/instance-day: service level vs requirement, and which fleet is "
                 "cheapest. 12 fixed fleets, so region boundaries in the vertical direction come from the fleet set",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"service_map_h{h:g}.png", dpi=150)
    fig.savefig(out / f"service_map_h{h:g}.pdf")
    plt.close(fig)


def main_q() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("plan", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    a = ap.parse_args()
    df = load(a.runs, a.plan, a.workers)
    qc = q_curves(df)
    qc.to_csv(a.out / "service_curves.csv", index=False)
    for h in (3.0, 10.0, 30.0):
        plot_q(qc, a.out, h)


if __name__ == "__main__":
    import sys
    if "--service" in sys.argv:
        sys.argv.remove("--service")
        main_q()
    else:
        main()
