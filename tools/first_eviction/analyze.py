#!/usr/bin/env python3
"""Summarize first-eviction runs: cost, $/SLO-request, Q, latency percentiles, losses, refunds,
recovery timelines and sanity checks (data/runs/first-eviction/report.md).

    python analyze.py <run_dir> [<run_dir> ...]      # prints one JSON object per run
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path


def jsonl(p: Path) -> list[dict]:
    if p.suffix == ".zst":
        text = subprocess.run(["zstd", "-dc", str(p)], check=True, capture_output=True).stdout
        lines = text.decode().splitlines()
    else:
        lines = p.read_text().splitlines()
    return [json.loads(x) for x in lines if x.strip()]


def pct(xs: list[float], q: float) -> float | None:
    """numpy 'linear' percentile."""
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def analyze(d: Path) -> dict:
    s = json.loads((d / "summary.json").read_text())
    m = json.loads((d / "manifest.json").read_text())
    t = json.loads((d / "timing.json").read_text())
    insts = jsonl(d / "instances.jsonl")
    evs = jsonl(d / "instance_events.jsonl")
    reqs = jsonl(d / "requests.jsonl.zst")
    w0, w1 = s["window"]
    bill = s["bill"]
    cost = bill["total"]
    gross = cost + bill["refunded"]
    counted = [r for r in reqs if r["counted"]]
    done = [r for r in counted if r["status"] == "completed"]
    ttft = [r["ttft_s"] for r in done if r["ttft_s"] is not None]
    e2e = [r["e2e_s"] for r in done if r["e2e_s"] is not None]
    tpot = [r["tpot_s"] for r in done if r["tpot_s"] is not None]
    slo = {k: v for k, v in s["slo"].items()}
    # ---- sanity: requests
    ids = Counter(r["id"] for r in reqs)
    dup = sum(1 for c in ids.values() if c > 1)
    status = Counter(r["status"] for r in counted)
    retried = sum(1 for r in counted if r["attempts"] > 1)
    # ---- sanity: bill
    inst_total = sum(i["bill"]["total"] for i in insts)
    daily_total = sum(x["cost"] for x in s["daily"])
    # ---- losses, hazard
    pp = s["per_pool"]
    declared = m["components"]["process"].get("declared_hazard_per_instance_day", {})
    pools = {}
    for k, v in pp.items():
        exp = v["exposure_instance_days"]
        pools[k] = {
            **v,
            "realized_hazard_per_instance_day": (v["provider_losses"] / exp) if exp > 0 else None,
            "declared_hazard_per_instance_day": declared.get(k),
        }
    losses = sum(v["provider_losses"] for v in pp.values())
    # ---- recovery timelines: notice -> kill -> replacement ready
    by_id = {i["id"]: i for i in insts}
    repl = {}
    for i in insts:
        if i["cause_instance"] is not None:
            repl.setdefault(i["cause_instance"], []).append(i)
    promotes = {e["instance"]: e["t_s"] for e in evs if e["kind"] == "promote"}
    timelines = []
    used: set[int] = set()
    for i in sorted(insts, key=lambda x: x["id"]):
        if i["end_kind"] != "provider_kill":
            continue
        rs = sorted(repl.get(i["id"], []), key=lambda x: x["launched_s"])
        r = rs[0] if rs else None
        # Capacity back: a standby promoted at this instance's notice (OverprovisionFallback)
        # serves from its promoted_s; otherwise the replacement's first ready (a replacement
        # standby's ready is not serving capacity and is ignored).
        ready = None
        # One promotion covers one noticed active instance (lowest id first).
        cover = [p for p, t in promotes.items()
                 if i["noticed_s"] is not None and t == i["noticed_s"] and p not in used
                 and by_id[p]["promoted_s"] is not None]
        if cover and not i["standby"]:
            used.add(cover[0])
            ready = by_id[cover[0]]["promoted_s"]
        elif r is not None and not r["standby"]:
            ready = r["ready_s"]
        timelines.append({
            "inst": i["id"], "slot": i["slot"], "standby": i["standby"],
            "notice_s": i["noticed_s"], "kill_s": i["ended_s"],
            "age_at_kill_s": i["age_at_kill_s"],
            "refunded": i["bill"]["refunded"],
            "replacement": r["id"] if r else None,
            "replacement_market": r["market"] if r else None,
            "replacement_standby": r["standby"] if r else None,
            "replacement_launch_s": r["launched_s"] if r else None,
            "replacement_ready_s": ready,
            "kill_to_ready_s": (ready - i["ended_s"]) if ready is not None else None,
            "notice_to_ready_s": (ready - i["noticed_s"]) if ready is not None else None,
        })
    n_events = sum(v["pool_events"] for v in pp.values())
    return {
        "run": d.name,
        "policy": m["components"]["policy"],
        "process": m["components"]["process"]["name"],
        "cost": cost, "gross": gross, "refunded": bill["refunded"],
        "refunded_share": bill["refunded"] / gross if gross > 0 else 0.0,
        "bill": bill,
        "n_counted": s["n_counted"],
        "slo": slo,
        "usd_per_slo_request": {k: (cost / v["n_slo"] if v["n_slo"] else None)
                                for k, v in slo.items()},
        "ttft_p50": pct(ttft, 50), "ttft_p99": pct(ttft, 99),
        "e2e_p50": pct(e2e, 50), "e2e_p99": pct(e2e, 99),
        "tpot_p50": pct(tpot, 50), "tpot_p99": pct(tpot, 99),
        "status_counted": dict(status),
        "requests_total": len(reqs), "duplicate_ids": dup, "retried_counted": retried,
        "releases_consumed": m["consumed"]["releases"],
        "pool_events_in_window": n_events, "pool_events_consumed": m["consumed"]["pool_events"],
        "losses": losses, "pools": pools,
        "bill_check": {"summary": cost, "sum_instances": inst_total, "sum_daily": daily_total},
        "instances": len(insts),
        "timelines": timelines,
        "weight_load": m["components"].get("weight_load", m["components"].get("weight_load_s")),
        "wall_s": t["wall_s"], "sim_s": t["sim_s"], "peak_rss_kib": t["peak_rss_kib"],
        "window": [w0, w1],
    }


def main() -> None:
    for a in sys.argv[1:]:
        print(json.dumps(analyze(Path(a))))


if __name__ == "__main__":
    main()
