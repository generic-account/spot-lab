"""Count replacements whose startup ran late in saved run directories (B1 impact scan).

    python -m tools.recovery_reference.b1_scan DIR [DIR ...]   # run directories or trees of them

B1 (docs/design/reviews/b1/README.md): a weight load's completion can be armed late by the time
since the memory graph last settled transfer progress. Signal: an instance launched during the run
whose ready_s - running_s exceeds boot_s + init_s + the manifest's uncontended load time
(`components.weight_load[*].idle_load_s`). Only meaningful when weight loads cannot contend
(aggregate source "inf"; per-instance caps): any excess is then the bug. Runs whose manifest lacks
`idle_load_s` are reported as `unknown`.
"""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

EPS = 1e-3


def scan_run(d: Path):
    man = json.loads((d / "manifest.json").read_text())
    run = tomllib.loads((d / "run.toml").read_text())
    wl = man.get("components", {}).get("weight_load") or []
    if not isinstance(wl, list) or not wl or "idle_load_s" not in wl[0]:
        return {"run": str(d), "status": "unknown (no idle_load_s)"}
    if any(w.get("aggregate_bytes_per_s") is not None or w.get("source_bytes_per_s") is not None
           for w in wl):
        return {"run": str(d), "status": "skipped (finite aggregate: loads may contend)"}
    load = {w["role"]: w["idle_load_s"] for w in wl}
    lc = run.get("lifecycle", {})
    boot, init = float(lc.get("boot_s", 0)), float(lc.get("init_s", 0))
    t_warm = float(run["windows"]["t_warm_s"])
    t_end = float(run["windows"]["t_end_s"])
    n = 0
    late = []
    for line in (d / "instances.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["launched_s"] < 0 or r.get("ready_s") is None or r.get("running_s") is None:
            continue
        if r.get("standby") and not r.get("weights_resident", True):
            continue
        n += 1
        exp = boot + load.get(r["role"], 0.0) + init
        excess = r["ready_s"] - r["running_s"] - exp
        if excess > EPS:
            late.append({"id": r["id"], "excess_s": round(excess, 3),
                         "in_window": t_warm <= r["ready_s"] < t_end})
    return {"run": str(d), "status": "ok", "replacements_ready": n, "late": len(late),
            "late_in_window": sum(1 for x in late if x["in_window"]),
            "excess_s_total": round(sum(x["excess_s"] for x in late), 3),
            "excess_s_max": max((x["excess_s"] for x in late), default=0.0), "detail": late}


def main(argv):
    dirs = []
    for a in argv:
        p = Path(a)
        dirs += sorted({q.parent for q in p.rglob("instances.jsonl")} if not (p / "instances.jsonl").exists() else [p])
    out = [scan_run(d) for d in dirs if (d / "manifest.json").exists() and (d / "run.toml").exists()]
    tot = {"runs_scanned": sum(1 for o in out if o["status"] == "ok"),
           "runs_unknown": sum(1 for o in out if o["status"] != "ok"),
           "replacements": sum(o.get("replacements_ready", 0) for o in out),
           "late": sum(o.get("late", 0) for o in out),
           "late_in_window": sum(o.get("late_in_window", 0) for o in out),
           "excess_s_total": round(sum(o.get("excess_s_total", 0) for o in out), 3)}
    for o in out:
        o = {k: v for k, v in o.items() if k != "detail"}
        print(json.dumps(o))
    print("TOTAL", json.dumps(tot))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
