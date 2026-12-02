"""Per-loss recovery timelines from ``instances.jsonl`` (docs/schemas.md §6.5), for F3/F4.

A *shock cluster* is the set of our instances killed at one timestamp (arch §6.4: all events with
equal timestamp; one pool event's victims share its deadline). For each **serving** victim (not a
standby that was never promoted), capacity returns at the earliest of

* ``ready_s`` of a non-standby replacement launched for it (``cause_instance == victim.id``; a
  replacement killed before it was ready is followed to its own replacement);
* ``promoted_s`` of a standby promoted for it. Promotions carry no cause in run.v2, so they are
  paired by time: each promotion goes to the earliest-noticed unpaired serving victim whose
  window [noticed_s, ended_s + 600 s] contains it.

Per cluster: ``k`` (all victims), ``k_serving``, ``recovery_s`` = max over serving victims of
(return − kill) (negative = capacity back before the kill, e.g. replace-at-notice or standby
promotion), ``notice_to_ready_s`` and ``lost_capacity_s`` = Σ max(0, return − kill) per victim.
A victim with no return before the run ends makes the cluster ``censored`` (recovery NaN).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Optional

PROMOTION_SLACK_S = 600.0


def _f(x) -> float:
    return float(x) if x is not None else math.nan


def _serving_at_kill(v: dict) -> bool:
    """Serving capacity was lost: an active instance that had become ready, or a standby that had
    been promoted, before the kill (a replacement killed while still loading loses nothing new)."""
    if not v.get("standby"):
        r = v.get("ready_s")
        return r is None and "ready_s" not in v or (r is not None and r <= v["ended_s"])
    p = v.get("promoted_s")
    return p is not None and p <= v["ended_s"]


def clusters_from_instances(instances: List[dict]) -> List[dict]:
    killed = [i for i in instances if i.get("end_kind") == "provider_kill" and i.get("ended_s") is not None]
    if not killed:
        return []
    serving = sorted((v for v in killed if _serving_at_kill(v)),
                     key=lambda v: (_f(v.get("noticed_s")) if v.get("noticed_s") is not None else v["ended_s"], v["id"]))
    promo_of = {}
    for p in sorted(_f(i["promoted_s"]) for i in instances if i.get("promoted_s") is not None):
        for v in serving:
            if v["id"] in promo_of:
                continue
            lo = _f(v.get("noticed_s")) if v.get("noticed_s") is not None else v["ended_s"]
            if lo <= p <= v["ended_s"] + PROMOTION_SLACK_S:
                promo_of[v["id"]] = p
                break
    repls = {}
    for i in instances:
        if i.get("cause_instance") is not None and not i.get("standby"):
            repls.setdefault(i["cause_instance"], []).append(i)

    def returns(vid: int, depth: int = 0) -> float:
        """Earliest time a replacement chain for ``vid`` becomes ready (a replacement killed
        before it was ready is followed to its own replacement)."""
        best = promo_of.get(vid, math.inf)
        if depth > 64:
            return best
        for r in repls.get(vid, []):
            ready, end = r.get("ready_s"), r.get("ended_s")
            if ready is not None and (end is None or ready <= end):
                best = min(best, float(ready))
            else:
                best = min(best, returns(r["id"], depth + 1))
        return best
    groups = {}
    for v in killed:
        groups.setdefault(round(float(v["ended_s"]), 6), []).append(v)
    out = []
    for t, vs in sorted(groups.items()):
        rec, n2r, lost, cens, victims = [], [], 0.0, False, []
        sv = [v for v in vs if _serving_at_kill(v)]
        for v in sv:
            r = returns(v["id"])
            n = float(v["noticed_s"]) if v.get("noticed_s") is not None else math.nan
            victims.append({"id": v["id"], "kill_to_ready_s": r - t if math.isfinite(r) else math.nan,
                            "notice_to_ready_s": r - n if math.isfinite(r) else math.nan,
                            "via": "promotion" if promo_of.get(v["id"], math.inf) <= r else "replacement"})
            if not math.isfinite(r):
                cens = True
                continue
            rec.append(r - t)
            if v.get("noticed_s") is not None:
                n2r.append(r - float(v["noticed_s"]))
            lost += max(0.0, r - t)
        if not sv:
            recovery = 0.0
        else:
            recovery = max(rec) if rec and not cens else math.nan
        out.append({
            "t_kill_s": t,
            "k": len(vs),
            "k_serving": len(sv),
            "recovery_s": recovery,
            "kill_to_ready_s": recovery,
            "notice_to_ready_s": max(n2r) if n2r and not cens else math.nan,
            "lost_capacity_s": lost if not cens else math.nan,
            "censored": cens,
            "pools": sorted({v.get("pool", "") for v in vs}),
            "victims": victims,
        })
    return out


def victim_summary(clusters: List[dict]) -> dict:
    """Per-run medians / p90 over serving victims of kill→ready and notice→ready (censored
    victims excluded and counted)."""
    k2r = [v["kill_to_ready_s"] for c in clusters for v in c.get("victims", []) if math.isfinite(v["kill_to_ready_s"])]
    n2r = [v["notice_to_ready_s"] for c in clusters for v in c.get("victims", []) if math.isfinite(v["notice_to_ready_s"])]
    cens = sum(1 for c in clusters for v in c.get("victims", []) if not math.isfinite(v["kill_to_ready_s"]))

    def q(x, p):
        if not x:
            return math.nan
        x = sorted(x)
        return x[min(len(x) - 1, int(math.ceil(p * len(x))) - 1)] if p > 0 else x[0]

    return {"kill_to_ready_median_s": q(k2r, 0.5), "kill_to_ready_p90_s": q(k2r, 0.9),
            "notice_to_ready_median_s": q(n2r, 0.5), "notice_to_ready_p90_s": q(n2r, 0.9),
            "n_victims_recovered": len(k2r), "n_victims_censored": cens}


def clusters_for_run(run_dir: Path) -> Optional[List[dict]]:
    """Clusters of one run directory; None when ``instances.jsonl`` is absent or unreadable."""
    p = Path(run_dir) / "instances.jsonl"
    if not p.exists():
        return None
    try:
        inst = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    except (OSError, ValueError):
        return None
    return clusters_from_instances(inst)
