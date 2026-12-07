"""Stage 1 threshold-free view: cheapest fleet vs required service level, per availability variant.

For each SLO, eviction rate h and variant (V0 / V0.5 / V1 / V2), sweep the required fraction of
requests meeting the SLO (q). At each q, pick the fleet with the lowest cost per good request among
fleets whose selection-rep Q >= q (selection reps 0-2), then report that fleet's held-out cost and Q
(reps 3-8). All-on-demand fleets (failure-free, unaffected by spot availability) are options in
every variant. Also writes the per-fleet held-out (Q, J) table behind the Pareto panels.

Usage: python -m experiments.avail_bracket.curves RUNS_DIR PLAN_DIR OUT_DIR
"""
from __future__ import annotations

import json
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.avail_grid import describe_from_config

SLOS = ("interactive", "relaxed")
VARIANTS = ("V0", "V0.5", "V1", "V2")
QS = np.round(np.arange(0.50, 0.9951, 0.005), 3)


def fleet_label(cfg: dict) -> str:
    c = cfg["candidate"]
    ag = c["aggregated"]
    it = ag["instance_type"].split(".")[0]
    n, sf = ag["replicas"], ag.get("spot_fraction", 1.0)
    nspot = round(n * sf)
    mix = "all-OD" if nspot == 0 else ("all-spot" if nspot == n else f"{nspot}/{n} spot")
    pol = {"drain": "drain", "overprovision_fallback": "standby+fallback"}.get(c["policy"], c["policy"])
    return f"{it}x{n} {mix}" + ("" if nspot == 0 else f", {pol}")


def load(runs_dir: Path, plan_dir: Path) -> pd.DataFrame:
    rows = []
    for line in (plan_dir / "plan.jsonl").read_text().splitlines():
        r = json.loads(line)
        cfg = tomllib.loads((plan_dir / r["toml"]).read_text())
        d = describe_from_config(cfg, r["meta"])
        s = json.loads((runs_dir / r["planner_key"] / "summary.json").read_text())
        row = {"key": r["planner_key"], "cand": r["meta"]["candidate_key"], "fleet": fleet_label(cfg),
               "variant": d["variant"], "h": d["h"], "rep": r["rep"], "split": r["split"],
               "C": s["bill"]["total"], "M": s["n_counted"]}
        for slo in SLOS:
            row[f"N_{slo}"] = s["slo"][slo]["n_slo"]
        rows.append(row)
    return pd.DataFrame(rows)


def options(df: pd.DataFrame, variant: str, h: float) -> pd.DataFrame:
    """Runs that represent each fleet under (variant, h): long-horizon runs of spot fleets, and the
    failure-free runs of all-on-demand fleets (no spot, so no evictions or windows)."""
    lh = df[(df.variant == variant) & (df.h == h)]
    od = df[(df.variant == "ff") & df.fleet.str.contains("all-OD")]
    return pd.concat([lh, od])


def agg(g: pd.DataFrame, slo: str) -> tuple[float, float]:
    N, M, C = g[f"N_{slo}"].sum(), g.M.sum(), g.C.sum()
    return (N / M if M else np.nan), (C / N if N else np.inf)


def curves(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pts, curve = [], []
    hs = sorted(x for x in df.h.dropna().unique() if isinstance(x, float))
    for slo in SLOS:
        for h in hs:
            for v in VARIANTS:
                opt = options(df, v, h)
                if opt.cand.nunique() == 0 or not (opt.variant == v).any():
                    continue
                per = {}
                for cand, g in opt.groupby("cand"):
                    qs, js = agg(g[g.split == "selection"], slo)
                    qh, jh = agg(g[g.split == "heldout"], slo)
                    per[cand] = (g.fleet.iloc[0], qs, js, qh, jh)
                    pts.append({"slo": slo, "h": h, "variant": v, "fleet": g.fleet.iloc[0],
                                "Q_sel": qs, "J_sel": js, "Q_heldout": qh, "J_heldout": jh})
                for q in QS:
                    ok = [(js, cand) for cand, (_, qs, js, _, _) in per.items() if qs >= q and np.isfinite(js)]
                    if not ok:
                        curve.append({"slo": slo, "h": h, "variant": v, "q": q, "fleet": None,
                                      "J_heldout": np.nan, "Q_heldout": np.nan})
                        continue
                    _, cand = min(ok)
                    f, _, _, qh, jh = per[cand]
                    curve.append({"slo": slo, "h": h, "variant": v, "q": q, "fleet": f,
                                  "J_heldout": jh, "Q_heldout": qh})
    return pd.DataFrame(pts), pd.DataFrame(curve)


def plot(pts: pd.DataFrame, curve: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"V0": "#1f5fa8", "V0.5": "#7a9cc9", "V1": "#c2502a", "V2": "#7a2a12"}
    hs = sorted(curve.h.unique())
    for slo in SLOS:
        fig, axes = plt.subplots(2, len(hs), figsize=(5.2 * len(hs), 9), squeeze=False)
        for j, h in enumerate(hs):
            ax = axes[0][j]
            for v in VARIANTS:
                c = curve[(curve.slo == slo) & (curve.h == h) & (curve.variant == v)]
                if c.empty:
                    continue
                lw = 2.2 if v in ("V0", "V1") else 1.0
                ax.step(c.q, c.J_heldout * 1000, where="post", color=colors[v], lw=lw, label=v)
                prev = None
                for _, r in c.iterrows():
                    if r.fleet != prev and r.fleet is not None and v in ("V0", "V1"):
                        ax.plot(r.q, r.J_heldout * 1000, "o", color=colors[v], ms=5)
                        ax.annotate(r.fleet, (r.q, r.J_heldout * 1000), fontsize=6.5, color=colors[v],
                                    rotation=25, xytext=(3, 4 if v == "V0" else -10),
                                    textcoords="offset points")
                    prev = r.fleet
            ax.set_title(f"{slo} SLO, h = {h:g} evictions/instance-day", fontsize=9)
            ax.set_xlabel("required fraction of requests meeting SLO (chosen on selection reps)")
            ax.set_ylabel("held-out $ per 1k good requests (cheapest qualifying fleet)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
            ax2 = axes[1][j]
            p = pts[(pts.slo == slo) & (pts.h == h) & pts.variant.isin(["V0", "V1"])]
            for fleet, g in p.groupby("fleet"):
                a = g[g.variant == "V0"]
                b = g[g.variant == "V1"]
                if not a.empty and not b.empty:
                    ax2.annotate("", xy=(b.Q_heldout.iloc[0], b.J_heldout.iloc[0] * 1000),
                                 xytext=(a.Q_heldout.iloc[0], a.J_heldout.iloc[0] * 1000),
                                 arrowprops=dict(arrowstyle="->", color="0.5", lw=0.8))
                for v, gg in g.groupby("variant"):
                    ax2.plot(gg.Q_heldout, gg.J_heldout * 1000, "o", color=colors[v], ms=4)
                ax2.annotate(fleet, (g.Q_heldout.iloc[0], g.J_heldout.iloc[0] * 1000), fontsize=6)
            ax2.set_xlabel("held-out fraction of requests meeting SLO")
            ax2.set_ylabel("held-out $ per 1k good requests")
            ax2.set_title("each fleet: V0 (blue) -> V1 (red)", fontsize=9)
            ax2.grid(alpha=0.3)
        fig.suptitle(f"Stage 1 (Llama-70B, Mooncake): cheapest fleet vs required service level, {slo} SLO. "
                     "vLLM 0.32-class absolute costs; finite-horizon pilot (12 h, 6 held-out reps)", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"curves_{slo}.png", dpi=150)
        fig.savefig(out / f"curves_{slo}.pdf")
        plt.close(fig)


def switches(curve: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (slo, h, v), c in curve.groupby(["slo", "h", "variant"], sort=False):
        prev = object()
        for _, r in c.iterrows():
            fl = r.fleet if isinstance(r.fleet, str) else None
            if fl != prev:
                rows.append({"slo": slo, "h": h, "variant": v, "from_q": r.q, "fleet": fl or "(none qualifies)",
                             "J_heldout_per_1k": round(r.J_heldout * 1000, 3) if fl else None,
                             "Q_heldout": round(r.Q_heldout, 3) if fl else None})
                prev = fl
    return pd.DataFrame(rows)


def main(argv: list[str]) -> None:
    runs_dir, plan_dir, out = map(Path, argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    df = load(runs_dir, plan_dir)
    pts, curve = curves(df)
    pts.to_csv(out / "fleets.csv", index=False)
    curve.to_csv(out / "curve.csv", index=False)
    sw = switches(curve)
    sw.to_csv(out / "switches.csv", index=False)
    plot(pts, curve, out)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(sw[sw.variant.isin(["V0", "V1"])].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv)
