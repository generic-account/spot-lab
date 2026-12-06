"""Characterize the SpotHedge traces and compare them with SpotLab's fitted environment model.

    .venvs/tools/bin/python -m analysis.research.spothedge.run \
        --data data/raw/spothedge/repo/data --fit-dir data/env \
        --skypilot data/raw/skypilot-repo --out data/figures/spothedge [--quick]

Writes ``results.json`` and ``tables.md`` to --out (not committed). Pure analysis: reads the
traces and ``env.fit.v2`` files, simulates the model in Python (model_sim.py).
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

import numpy as np

from analysis.research.spothedge import stats as S
from analysis.research.spothedge.model_sim import SimConfig, calibrate_h, simulate, loss_rate
from tools.env.fit_availability import extract_spells
from tools.env.model import Shape

FITS = ["pooled", "us-east-1f", "us-east-2a", "us-west-2c"]
OUT_MD: List[str] = []


def md(line: str = "") -> None:
    OUT_MD.append(line)
    print(line)


def table(header: List[str], rows: List[List]) -> None:
    md("| " + " | ".join(header) + " |")
    md("|" + "---|" * len(header))
    for r in rows:
        md("| " + " | ".join(fmt(x) for x in r) + " |")
    md()


def fmt(x) -> str:
    if isinstance(x, float):
        if math.isnan(x):
            return "-"
        return f"{x:.3g}" if abs(x) < 1000 else f"{x:.0f}"
    return str(x)


def q(a, p):
    a = np.asarray([x for x in a if np.isfinite(x)])
    return float(np.percentile(a, p)) if len(a) else float("nan")


def band(a) -> str:
    return f"{q(a, 50):.2f} [{q(a, 5):.2f}, {q(a, 95):.2f}]"


# ------------------------------------------------------------------------------------------

def load_all(root: Path) -> Dict[str, S.Group]:
    gs = {g: S.load_group(root, g) for g in S.GROUPS}
    return gs


def gcp_masked(G: S.Group) -> np.ndarray:
    names, M = G.aligned()
    return np.stack([S.mask_outage(m, *S.GCP1_OUTAGE) for m in M])


def overlap(root: Path, sky: Path) -> List[List]:
    """Locate each SpotHedge series inside the SkyPilot spot-traces files we hold."""
    rows = []
    if not sky or not sky.exists():
        return rows
    skyf = {}
    for f in sky.rglob("*.json"):
        if ".git" in f.parts:
            continue
        j = json.loads(f.read_text())
        skyf[str(f.relative_to(sky))] = (np.asarray(j["data"]), j["metadata"].get("gap_seconds"))
    for g in S.GROUPS:
        for f in sorted((root / g).glob("*.json")):
            j = json.loads(f.read_text())
            d = np.asarray(j["data"])
            hit = "none"
            for k, (sd, gap) in skyf.items():
                if Path(k).name != f.name or len(sd) < len(d):
                    continue
                s = "".join(chr(65 + int(x)) for x in sd)
                h = "".join(chr(65 + int(x)) for x in d)
                off = s.find(h)
                if off >= 0:
                    hit = f"{k} ticks [{off}, {off + len(d)}) of {len(sd)}; SkyPilot gap {gap} s"
                    break
            rows.append([g, f.stem, hit])
    return rows


def t1_samples(sky: Path, gs) -> (np.ndarray, str):
    """T1 spells (time to observed net recovery), as tools/env/fit_availability.py extracts
    them for the pooled default set."""
    base = sky / "preemption/4-node/aws-08-03-2023" if sky else None
    out = []
    if base is not None and base.exists():
        for f in sorted(base.glob("*.json")):
            j = json.loads(f.read_text())
            out += [k * float(j["metadata"]["gap_seconds"]) for k, _ in extract_spells(j["data"], 4)]
        return np.asarray(out), "SkyPilot 4-node aws-08-03-2023 (the fitted default set)"
    for z in gs["AWS1"].zones:
        out += [k * 300.0 for k, _ in extract_spells(z.m.tolist(), 4)]
    return np.asarray(out), "SpotHedge AWS1 (subset of the fitted set)"


# ------------------------------------------------------------------------------------------
# trace sections
# ------------------------------------------------------------------------------------------

def sec_inventory(gs, root, sky, res):
    md("## A. Inventory")
    rows = []
    for g, G in gs.items():
        for z in G.zones:
            d = S.describe(z.m, G.n_target, G.gap_s)
            rows.append([g, z.zone, G.n_target, G.gap_s, len(z.m), d["days"], d["frac_zero"],
                         d["frac_below_target"], d["losses"], d["gains"],
                         d["loss_per_live_node_day"]])
            res.setdefault("inventory", []).append({"group": g, "zone": z.zone, **d})
    table(["group", "zone", "N", "tick s", "ticks", "days", "frac 0", "frac < N", "losses",
           "gains", "loss / live node-day"], rows)
    ov = overlap(root, sky)
    if ov:
        md("Overlap with SkyPilot spot-traces:")
        table(["group", "file", "found in SkyPilot"], ov)
        res["overlap"] = ov


def sec_followon(gs, res):
    md("## B. Same-zone follow-on")
    md("P(another loss in the same zone within k ticks | a loss). loss: per lost instance, "
       "same-tick partner counts; tick_multi: per loss tick, same-tick second loss counts; "
       "tick: per loss tick, later ticks only. null: independent losses at the zone's "
       "per-node rate.")
    rows = []
    out = []
    for g, G in gs.items():
        if G.kind != "live_count":
            continue
        names, M = G.aligned()
        variants = [("", M)]
        if g == "GCP1":
            variants = [("", M), (" (outage masked)", gcp_masked(G))]
        for tag, MM in variants:
            for n, m in zip(names, MM):
                r = {"group": g + tag, "zone": n}
                for mode in ("loss", "tick_multi", "tick"):
                    for k in (0, 1, 2):
                        f = S.follow_on(m, k, mode)
                        r[f"{mode}_k{k}"] = f["p"]
                        r[f"{mode}_k{k}_null"] = f["p_null_indep"]
                        r[f"{mode}_n"] = f["n"]
                out.append(r)
                rows.append([g + tag, n, int(r["tick_n"]), r["loss_k0"], r["loss_k0_null"],
                             r["tick_multi_k0"], r["tick_multi_k1"], r["tick_multi_k1_null"],
                             r["tick_k1"], r["tick_k2"]])
    table(["group", "zone", "loss ticks", "loss k0", "null", "tick_multi k0", "tick_multi k1",
           "null", "tick k1", "tick k2"], rows)
    res["follow_on"] = out


def sec_bursts(gs, res):
    md("## C. Burst sizes (losses in runs of loss ticks with gaps <= 1 tick)")
    rows = []
    out = []
    for g, G in gs.items():
        if G.kind != "live_count":
            continue
        names, M = G.aligned()
        if g == "GCP1":
            M = gcp_masked(G)
        for n, m in zip(names, M):
            b = S.burst_summary(m, G.n_target)
            d = S.losses(m)
            full = int(np.sum((d >= G.n_target)))
            out.append({"group": g, "zone": n, **b, "whole_fleet_ticks": full})
            if b.get("n_bursts", 0):
                rows.append([g, n, b["n_bursts"], b["mean_size"], b["frac_losses_in_multi"],
                             b["p_size_ge_half_fleet"], b["max"], full])
    table(["group", "zone", "bursts", "mean size", "frac losses in multi", "P(size >= N/2)",
           "max", "ticks losing all N"], rows)
    res["bursts"] = out


def sec_pairs(gs, res):
    md("## D. Cross-zone dependence")
    md("cooc: P(loss tick in B within +-1 tick (AWS) / +-2 ticks (GCP, 150 s) of a loss tick in "
       "A); lift = cooc / circular-shift null (shifts >= 1 day); p = shift p-value. "
       "r series / r empty: Pearson of the live-count series / of the zone-empty indicators.")
    rows = []
    out = []
    for g, G in gs.items():
        names, M = G.aligned()
        if g == "GCP1":
            M = gcp_masked(G)
        k = 1 if G.gap_s >= 300 else 2
        for r in S.pair_table(names, M, G.n_target, G.gap_s, k):
            r["group"] = g
            out.append(r)
            a = r["cooc_a_to_b"]
            if not np.isfinite(a.get("p", float("nan"))):
                continue
            rows.append([g, r["a"], r["b"], "same" if r["same_region"] else "cross",
                         a["p"], a.get("lift", float("nan")), a.get("p_value", float("nan")),
                         r["corr_loss_tick"], r["corr_loss_1h"], r["corr_series"], r["corr_empty"]])
    table(["group", "A", "B", "region", "cooc", "lift", "p", "r loss tick", "r loss 1 h",
           "r series", "r empty"], rows)
    # summary by same/cross region
    srows = []
    for g in gs:
        for same in (True, False):
            sel = [r for r in out if r["group"] == g and r["same_region"] == same
                   and np.isfinite(r["corr_series"])]
            if not sel:
                continue
            lifts = [0.5 * (r["cooc_a_to_b"].get("lift", np.nan) + r["cooc_b_to_a"].get("lift", np.nan))
                     for r in sel]
            srows.append([g, "same" if same else "cross", len(sel), float(np.nanmedian(lifts)),
                          float(np.nanmin(lifts)), float(np.nanmax(lifts)),
                          float(np.median([r["corr_series"] for r in sel])),
                          float(np.median([r["corr_loss_1h"] for r in sel]))])
    md("Summary by region relation:")
    table(["group", "region", "pairs", "median lift", "min lift", "max lift", "median r series",
           "median r loss 1 h"], srows)
    res["pairs"] = out


def sec_region(gs, res):
    md("## E. Whole-region unavailability")
    md("Fraction of ticks with every zone of the region empty (m = 0) or below target, vs the "
       "product of the zones' marginals (independence).")
    rows = []
    out = []
    for g, G in gs.items():
        names, M = G.aligned()
        if g == "GCP1":
            M = gcp_masked(G)
        for r in S.region_unavailability(names, M, G.n_target):
            if len(r["zones"]) < 2:
                continue
            r["group"] = g
            out.append(r)
            rows.append([g, r["region"], len(r["zones"]), r["all_empty"], r["all_empty_indep"],
                         r["all_below_target"], r["all_below_target_indep"], r["any_empty"]])
    table(["group", "region", "zones", "all empty", "indep", "all < N", "indep", "any empty"], rows)
    res["region_unavailability"] = out


def sec_lifetimes(gs, res):
    md("## F. Lifetimes and hazard by age")
    md("Instance identities are reconstructed from net counts (victim = oldest / random / newest "
       "live instance); launches inside the trace only; right-censored at the end. Hazard per "
       "instance-day by age bin, pooled over the group's zones.")
    out = {}
    for g, G in gs.items():
        if G.kind != "live_count":
            continue
        names, M = G.aligned()
        if g == "GCP1":
            M = gcp_masked(G)
        rows = []
        for rule in ("fifo", "random", "lifo"):
            D, O = [], []
            meds = []
            for m in M:
                d, o = S.reconstruct_lifetimes(m, G.gap_s, rule, seed=1)
                D.append(d)
                O.append(o)
                meds.append(S.km_median(d, o) / 3600)
            d, o = np.concatenate(D), np.concatenate(O)
            hz = S.hazard_by_age(d, o)
            out[f"{g}/{rule}"] = {"km_median_h_by_zone": dict(zip(names, meds)), "hazard": hz,
                                  "n": int(len(d)), "deaths": int(o.sum())}
            rows.append([rule, int(o.sum())] + [h["h_per_day"] for h in hz]
                        + [", ".join(f"{x:.2g}" for x in meds)])
        md(f"**{g}** (N = {G.n_target})")
        table(["rule", "deaths", "<10m", "10-30m", "30m-1h", "1-3h", "3-10h", "10-30h", ">30h",
               "KM median h by zone"], rows)
    # AWS3: availability spells
    G = gs["AWS3"]
    rows = []
    for z in G.zones:
        on = S.spells(z.m > 0, True, G.gap_s) / 3600
        off = S.spells(z.m > 0, False, G.gap_s) / 3600
        out[f"AWS3/{z.zone}"] = {"on_median_h": float(np.median(on)) if len(on) else None,
                                 "off_median_h": float(np.median(off)) if len(off) else None}
        rows.append([z.zone, len(on), np.median(on), np.mean(on), np.median(off), np.mean(off)])
    md("**AWS3** obtainable / unobtainable spell lengths (h) at the artifact's 300 s tick "
       "(multiply by 0.65 for SkyPilot's 195 s label):")
    table(["zone", "spells", "on median", "on mean", "off median", "off mean"], rows)
    res["lifetimes"] = out


# ------------------------------------------------------------------------------------------
# model sections
# ------------------------------------------------------------------------------------------

def _full_mean_h(m, n, gap):
    sp = S.spells(m >= n, True, gap)
    return float(sp.mean() / 3600) if len(sp) else float("nan")


def _within_job(args):
    shape_p, h, n, gap, ticks, t1, target, seed, reps = args
    shape = Shape.from_params(shape_p)
    cfg = SimConfig(shape=shape, h=[h], n_slots=n, gap_s=gap, n_ticks=ticks, t1_samples_s=t1)
    if target is not None:
        cfg.h = calibrate_h(cfg, [target], seed, reps=4, iters=3)
    out = []
    for r in range(reps):
        o = simulate(cfg, seed + 7919 * (r + 1))
        m = o["M"][0]
        d = S.describe(m, n, gap)
        b = S.burst_summary(m, n)
        life = np.array([(x[1], x[2]) for x in o["lifetimes"]], dtype=float)
        rec_d, rec_o = S.reconstruct_lifetimes(m, gap, "random", seed=r)
        out.append({
            "rate": d["loss_per_live_node_day"], "frac_zero": d["frac_zero"],
            "frac_below": d["frac_below_target"],
            "tm_k0": S.follow_on(m, 0, "tick_multi")["p"],
            "tm_k1": S.follow_on(m, 1, "tick_multi")["p"],
            "loss_k0": S.follow_on(m, 0, "loss")["p"],
            "tick_k1": S.follow_on(m, 1, "tick")["p"],
            "multi": b.get("frac_losses_in_multi", float("nan")),
            "ge_half": b.get("p_size_ge_half_fleet", float("nan")),
            "whole": int(np.sum(S.losses(m) >= n)) / max(1, int(np.sum(S.losses(m) > 0))),
            "full_mean_h": _full_mean_h(m, n, gap),
            "hz_exact": [h["h_per_day"] for h in S.hazard_by_age(life[:, 0], life[:, 1] > 0)]
            if len(life) else [],
            "hz_rec": [h["h_per_day"] for h in S.hazard_by_age(rec_d, rec_o)],
        })
    return {"h": cfg.h[0], "runs": out}


def sec_model_within(gs, fits, t1, res, reps, pool):
    md("## G. Model vs traces: within-zone statistics")
    md("Each trace zone simulated with the same N, tick and length; h calibrated so the "
       "simulated net loss per live node-day matches the zone (shape test), windows from the "
       "pooled T1 samples. Cells: observed | model median [5%, 95%] over reps. AWS1 'own' rows "
       "use the zone's own fit and fitted h (in-sample).")
    jobs = []
    keys = []
    for g in ("AWS1", "AWS2", "GCP1"):
        G = gs[g]
        names, M = G.aligned()
        if g == "GCP1":
            M = gcp_masked(G)
        for zi, (n, m) in enumerate(zip(names, M)):
            d = S.describe(m, G.n_target, G.gap_s)
            if d["losses"] < 10:
                continue
            fitset = list(FITS)
            for fn in fitset:
                jobs.append((fits[fn]["params"], fits[fn]["h_estimate_per_instance_day"],
                             G.n_target, G.gap_s, len(m), t1, d["loss_per_live_node_day"],
                             1000 + 31 * zi + 7 * FITS.index(fn), reps))
                keys.append((g, n, fn, "calibrated"))
            if g == "AWS1":
                jobs.append((fits[n]["params"], fits[n]["h_estimate_per_instance_day"],
                             G.n_target, G.gap_s, len(m), t1, None, 5000 + zi, reps))
                keys.append((g, n, n, "own fit h"))
    results = list(pool.map(_within_job, jobs))
    rows = []
    out = []
    obs_cache = {}
    for (g, n, fn, mode), r in zip(keys, results):
        G = gs[g]
        names, M = G.aligned()
        if g == "GCP1":
            M = gcp_masked(G)
        m = M[names.index(n)]
        if (g, n) not in obs_cache:
            b = S.burst_summary(m, G.n_target)
            dl = S.losses(m)
            obs_cache[(g, n)] = {
                "rate": S.describe(m, G.n_target, G.gap_s)["loss_per_live_node_day"],
                "tm_k1": S.follow_on(m, 1, "tick_multi")["p"],
                "loss_k0": S.follow_on(m, 0, "loss")["p"],
                "tick_k1": S.follow_on(m, 1, "tick")["p"],
                "multi": b["frac_losses_in_multi"], "ge_half": b["p_size_ge_half_fleet"],
                "whole": int(np.sum(dl >= G.n_target)) / max(1, int(np.sum(dl > 0))),
                "frac_zero": float(np.mean(m == 0)),
                "full_mean_h": _full_mean_h(m, G.n_target, G.gap_s),
            }
        o = obs_cache[(g, n)]
        R = r["runs"]
        col = lambda k: [x[k] for x in R]
        out.append({"group": g, "zone": n, "fit": fn, "mode": mode, "h": r["h"], "obs": o,
                    "sim": {k: [x[k] for x in R] for k in R[0] if not k.startswith("hz")},
                    "hz_exact": np.nanmean(np.array([x["hz_exact"] for x in R if x["hz_exact"]]),
                                           axis=0).tolist(),
                    "hz_rec": np.nanmean(np.array([x["hz_rec"] for x in R]), axis=0).tolist()})
        rows.append([g, n, fn, mode, r["h"], f"{o['rate']:.2f} / {band(col('rate'))}",
                     f"{o['tm_k1']:.2f} / {band(col('tm_k1'))}",
                     f"{o['tick_k1']:.2f} / {band(col('tick_k1'))}",
                     f"{o['multi']:.2f} / {band(col('multi'))}",
                     f"{o['whole']:.2f} / {band(col('whole'))}",
                     f"{o['frac_zero']:.2f} / {band(col('frac_zero'))}",
                     f"{o['full_mean_h']:.1f} / {band(col('full_mean_h'))}"])
    table(["group", "zone", "shape", "h mode", "h", "loss/live node-day", "tick_multi k1",
           "tick k1", "frac losses in multi", "P(loss tick takes all N)", "frac empty",
           "mean at-target spell h"], rows)
    res["model_within"] = out

    md("Hazard by age (per instance-day; pooled-shape AWS2-like runs, mean over reps): exact "
       "model lifetimes vs the same random-victim reconstruction applied to simulated counts.")
    hrows = []
    for x in out:
        if x["fit"] == "pooled" and x["mode"] == "calibrated":
            hrows.append([x["group"], x["zone"], "exact"] + list(x["hz_exact"]))
            hrows.append([x["group"], x["zone"], "reconstructed"] + list(x["hz_rec"]))
    table(["group", "zone", "lifetimes", "<10m", "10-30m", "30m-1h", "1-3h", "3-10h", "10-30h",
           ">30h"], hrows)


def _cross_job(args):
    shape_p, hs, n, gap, ticks, t1, rho_frac, chain, coupled, hm, seed, reps, probe = args
    shape = Shape.from_params(shape_p)
    out = []
    for r in range(reps):
        cfg = SimConfig(shape=shape, h=hs, n_slots=n, gap_s=gap, n_ticks=ticks,
                        t1_samples_s=t1, rho_frac=rho_frac, chain=chain, shock_coupled=coupled,
                        market_h=(min(hs) if hm == "min" else None))
        o = simulate(cfg, seed + 104729 * (r + 1))
        M = (~o["W"]).astype(np.int64) if probe else o["M"]
        names = [f"sim-1{c}" for c in "abcdefgh"[: len(hs)]]
        pt = S.pair_table(names, M, 1 if probe else n, gap, 1, seed=r)
        ru = S.region_unavailability(names, M, 1 if probe else n)
        allr = [x for x in ru if x["region"] == "ALL"][0]
        out.append({
            "lift": [0.5 * (p["cooc_a_to_b"].get("lift", np.nan) + p["cooc_b_to_a"].get("lift", np.nan))
                     for p in pt],
            "r_series": [p["corr_series"] for p in pt],
            "r_loss_1h": [p["corr_loss_1h"] for p in pt],
            "all_empty": allr["all_empty"], "all_empty_indep": allr["all_empty_indep"],
            "frac_empty": [float(np.mean(m == 0)) for m in M],
        })
    return out


def sec_model_cross(gs, fits, t1, res, reps, pool):
    md("## H. Model vs traces: cross-zone dependence and whole-region unavailability")
    md("Same-region traces vs the model with rho_p = x * min(1, h_p / h_M) (h_M = max h_p), "
       "independent or shared regime chain, availability windows per pool or shock-coupled. "
       "Cells: median [5%, 95%] over reps of the per-pair median.")
    cases = []
    # AWS2 us-west-2 pair (N = 16, live counts)
    G = gs["AWS2"]
    names, M = G.aligned()
    idx = [names.index("us-west-2a"), names.index("us-west-2c")]
    rates = [S.describe(M[i], 16, 300)["loss_per_live_node_day"] for i in idx]
    pairs_obs = [p for p in res["pairs"] if p["group"] == "AWS2" and p["same_region"]]
    obs = {"lift": [0.5 * (p["cooc_a_to_b"]["lift"] + p["cooc_b_to_a"]["lift"]) for p in pairs_obs],
           "r_series": [p["corr_series"] for p in pairs_obs],
           "r_loss_1h": [p["corr_loss_1h"] for p in pairs_obs],
           "all_empty": [x for x in res["region_unavailability"]
                         if x["group"] == "AWS2" and x["region"] == "us-west-2"][0]["all_empty"]}
    cases.append(("AWS2 us-west-2 (2 zones, N=16)", 16, 300, M.shape[1], rates, obs, False))
    # AWS3 us-east-1 (4 zones, 1-node probes): h chosen to match each zone's unavailable fraction
    G = gs["AWS3"]
    names, M = G.aligned()
    reg = [i for i, n in enumerate(names) if S.region_of(n) == "us-east-1"]
    pairs_obs = [p for p in res["pairs"] if p["group"] == "AWS3"
                 and S.region_of(p["a"]) == "us-east-1" and S.region_of(p["b"]) == "us-east-1"]
    obs3 = {"lift": [0.5 * (p["cooc_a_to_b"]["lift"] + p["cooc_b_to_a"]["lift"]) for p in pairs_obs],
            "r_series": [p["corr_series"] for p in pairs_obs],
            "r_loss_1h": [p["corr_loss_1h"] for p in pairs_obs],
            "all_empty": [x for x in res["region_unavailability"]
                          if x["group"] == "AWS3" and x["region"] == "us-east-1"][0]["all_empty"]}
    unav = [float(np.mean(M[i] == 0)) for i in reg]
    cases.append(("AWS3 us-east-1 (4 zones, probes)", 1, 300, M.shape[1], unav, obs3, True))

    configs = [("indep chains", 0.0, "independent", False, "max"),
               ("rho 0.5 max", 0.5, "independent", False, "max"),
               ("rho max", 1.0, "independent", False, "max"),
               ("rho max + shock-coupled windows", 1.0, "independent", True, "max"),
               ("rho 1, h_M = min h_p, coupled windows", 1.0, "independent", True, "min"),
               ("shared chain, rho 0", 0.0, "shared", False, "max"),
               ("shared chain, rho max, coupled", 1.0, "shared", True, "max")]
    shape_p = fits["pooled"]["params"]
    out = []
    for label, n, gap, ticks, targets, obs, probe in cases:
        if probe:
            hs = _calibrate_unavail(shape_p, gap, ticks, t1, targets)
        else:
            hs = calibrate_h(SimConfig(shape=Shape.from_params(shape_p), h=[10.0] * len(targets),
                                       n_slots=n, gap_s=gap, n_ticks=ticks, t1_samples_s=t1),
                             targets, 77, reps=4, iters=3)
        jobs = [(shape_p, hs, n, gap, ticks, t1, rf, ch, cp, hm, 900 + 13 * ci, reps, probe)
                for ci, (_, rf, ch, cp, hm) in enumerate(configs)]
        rs = list(pool.map(_cross_job, jobs))
        rows = [["observed", f"{np.median(obs['lift']):.2f}", f"{np.median(obs['r_series']):.2f}",
                 f"{np.median(obs['r_loss_1h']):.2f}", f"{obs['all_empty']:.3f}", "-"]]
        for (cl, rf, ch, cp, hm), R in zip(configs, rs):
            med = lambda k: [float(np.nanmedian(x[k])) for x in R]
            rows.append([cl, band(med("lift")), band(med("r_series")), band(med("r_loss_1h")),
                         band([x["all_empty"] for x in R]), band([x["all_empty_indep"] for x in R])])
            out.append({"case": label, "config": cl, "h": hs, "runs": R})
        md(f"**{label}**, h = {', '.join(f'{h:.3g}' for h in hs)} (pooled shape)")
        table(["", "lift (+-1 tick)", "r series", "r loss 1 h", "all zones empty",
               "indep product"], rows)
    res["model_cross"] = out


def _calibrate_unavail(shape_p, gap, ticks, t1, targets, iters=5):
    """h per zone so the window (unavailable) fraction matches ``targets`` (1-node probes)."""
    hs = [10.0] * len(targets)
    shape = Shape.from_params(shape_p)
    for it in range(iters):
        fr = []
        for r in range(4):
            o = simulate(SimConfig(shape=shape, h=hs, n_slots=1, gap_s=gap, n_ticks=ticks,
                                   t1_samples_s=t1), 31 + 100 * it + r)
            fr.append(o["W"].mean(axis=1))
        f = np.mean(fr, axis=0)
        # coverage c ~ 1 - exp(-a h): invert locally
        hs = [h * (math.log(1 - min(t, 0.995)) / math.log(1 - min(max(x, 1e-4), 0.995)))
              for h, t, x in zip(hs, targets, f)]
    return hs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/raw/spothedge/repo/data", type=Path)
    ap.add_argument("--fit-dir", default="data/env", type=Path)
    ap.add_argument("--skypilot", default="data/raw/skypilot-repo", type=Path)
    ap.add_argument("--out", default="data/figures/spothedge", type=Path)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="traces only, no model simulation")
    a = ap.parse_args(argv)
    res: dict = {}
    gs = load_all(a.data)
    md("# SpotHedge traces vs SpotLab environment model (generated tables)")
    md()
    sec_inventory(gs, a.data, a.skypilot, res)
    sec_followon(gs, res)
    sec_bursts(gs, res)
    sec_pairs(gs, res)
    sec_region(gs, res)
    sec_lifetimes(gs, res)
    if not a.quick:
        fits = {f: json.loads((a.fit_dir / f"fit_{f}.json").read_text()) for f in FITS}
        t1, src = t1_samples(a.skypilot, gs)
        md(f"T1 samples: {len(t1)} spells from {src}; median {np.median(t1) / 60:.0f} min, "
           f"mean {t1.mean() / 3600:.2f} h.")
        md()
        res["t1"] = {"n": len(t1), "source": src}
        with ProcessPoolExecutor(a.workers) as pool:
            sec_model_within(gs, fits, t1, res, a.reps, pool)
            sec_model_cross(gs, fits, t1, res, max(10, a.reps // 2), pool)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(json.dumps(res, indent=1, default=_np))
    (a.out / "tables.md").write_text("\n".join(OUT_MD) + "\n")
    return 0


def _np(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.bool_,)):
        return bool(x)
    raise TypeError(type(x))


if __name__ == "__main__":
    raise SystemExit(main())
