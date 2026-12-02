#!/usr/bin/env python3
"""Distributional check of speculative decoding (docs/design/specdec.md §4): IL (keyed
acceptance draws) vs AISim (seeded sampler) over several seeds of the same tuple.

    python -I tools/validation/spec_dist.py OUT.json RUN_DIR [RUN_DIR ...]

Each RUN_DIR is a prepared and run ff directory (``ff_compare.py prepare``; ``run_ff.sh il`` and
``SPOTLAB_FF_TELEMETRY=1 run_ff.sh aisim``) differing only in ``speculation.seed``. Reported:

* mean accepted tokens (bonus + drafts) per decode pass: IL excludes terminal and prefill passes
  (``summary.json`` speculation block); AISim's ``avg_accept_length`` weighted by
  ``accept_length_forward_count`` over its telemetry samples (``records_acceptance``);
* output throughput (output tokens / makespan);
* per-seed TPOT p50 and p99 (IL vs AISim, KS two-sample test over the seeds), plus the pooled
  per-request TPOT distributions (KS, for information).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats


def il_side(d: Path) -> dict:
    s = json.loads((d / "il" / "summary.json").read_text())
    tpot = [r["tpot_s"] for r in map(json.loads, (d / "il" / "requests.jsonl").read_text().splitlines())
            if r.get("tpot_s") is not None]
    return {"accept": s["speculation"]["mean_accepted_per_decode_pass"], "passes": s["speculation"]["decode_passes"],
            "throughput": s["output_throughput_tok_s"], "tpot": tpot}


def aisim_side(d: Path) -> dict:
    tok = fwd = 0.0

    def walk(o):
        nonlocal tok, fwd
        if isinstance(o, dict):
            if "accept_length_forward_count" in o and o.get("avg_accept_length") is not None:
                n = float(o["accept_length_forward_count"] or 0)
                fwd += n
                tok += n * float(o["avg_accept_length"])
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    for line in (d / "aisim" / "telemetry-samples.jsonl").read_text().splitlines():
        walk(json.loads(line))
    reqs = [json.loads(x) for x in (d / "aisim" / "requests.jsonl").read_text().splitlines() if x.strip()]
    tpot, out_tok, first, last = [], 0, float("inf"), 0.0
    for r in reqs:
        n = int(r["output_length"])
        out_tok += n
        first = min(first, r["arrival_time_ms"])
        last = max(last, r["last_token_ms"])
        if n > 1:
            tpot.append((r["last_token_ms"] - r["first_token_ms"]) / (n - 1) / 1000.0)
    return {"accept": tok / fwd if fwd else float("nan"), "passes": fwd,
            "throughput": out_tok / ((last - first) / 1000.0), "tpot": tpot}


def main() -> int:
    out, *dirs = sys.argv[1:]
    rows = []
    for d in map(Path, dirs):
        il, ai = il_side(d), aisim_side(d)
        seed = json.loads((d / "params.json").read_text())["speculation"].get("seed")
        rows.append({"dir": d.name, "seed": seed, "il": il, "aisim": ai})
    agg = {}
    for side in ("il", "aisim"):
        acc = np.array([r[side]["accept"] for r in rows])
        w = np.array([r[side]["passes"] for r in rows], dtype=float)
        agg[side] = {
            "accept_mean": float((acc * w).sum() / w.sum()),
            "throughput_mean": float(np.mean([r[side]["throughput"] for r in rows])),
            "tpot_p50": [float(np.percentile(r[side]["tpot"], 50)) for r in rows],
            "tpot_p99": [float(np.percentile(r[side]["tpot"], 99)) for r in rows],
        }
    rel = lambda k: agg["il"][k] / agg["aisim"][k] - 1.0  # noqa: E731
    ks50 = stats.ks_2samp(agg["il"]["tpot_p50"], agg["aisim"]["tpot_p50"])
    ks99 = stats.ks_2samp(agg["il"]["tpot_p99"], agg["aisim"]["tpot_p99"])
    pooled = stats.ks_2samp(np.concatenate([r["il"]["tpot"] for r in rows]),
                            np.concatenate([r["aisim"]["tpot"] for r in rows]))
    res = {
        "seeds": [r["seed"] for r in rows],
        "per_seed": [{"seed": r["seed"], **{f"{s}_{k}": r[s][k] for s in ("il", "aisim")
                                           for k in ("accept", "passes", "throughput")}} for r in rows],
        "accept_rel": rel("accept_mean"), "throughput_rel": rel("throughput_mean"),
        "il": agg["il"], "aisim": agg["aisim"],
        "ks_tpot_p50": {"statistic": ks50.statistic, "pvalue": ks50.pvalue},
        "ks_tpot_p99": {"statistic": ks99.statistic, "pvalue": ks99.pvalue},
        "ks_tpot_pooled_requests": {"statistic": pooled.statistic, "pvalue": pooled.pvalue},
        "pass": bool(abs(rel("accept_mean")) <= 0.02 and abs(rel("throughput_mean")) <= 0.02
                     and ks50.pvalue >= 0.05 and ks99.pvalue >= 0.05),
    }
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("accept_rel", "throughput_rel", "ks_tpot_p50", "ks_tpot_p99",
                                           "ks_tpot_pooled_requests", "pass")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
