"""Per-loss recovery timelines for F3/F4 (docs/schemas.md §6.5 and §6.7.8).

A *shock cluster* is the set of our instances killed at one timestamp (arch §6.4: all events with
equal timestamp; one pool event's victims share its deadline). For PP, each invalidated serving
execution with a causal provider kill contributes one loss, attributed to its first causal provider
victim. Capacity returns at the next join of that replica. For each legacy serving victim,
capacity returns at the earliest of

* ``ready_s`` of a non-standby replacement launched for it (``cause_instance == victim.id``; a
  replacement killed before it was ready is followed to its own replacement);
* ``promoted_s`` of a standby promoted for it: the standby whose recorded
  ``promote_cause_instance`` is the victim (record.rs; the causal attribution, used whenever the
  records carry the field — results audit blocker 5). Older records without the field fall back
  to pairing by time: each promotion goes to the earliest-noticed unpaired serving victim whose
  window [noticed_s, ended_s + 600 s] contains it; clusters say which method attributed them
  (``promotion_attribution`` = "causal" | "timestamp (legacy records)").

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

from tools.common.run_files import read_json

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


def _pp_execution_losses(events: List[dict], killed: dict) -> tuple[set[int], dict]:
    """Identify PP members and index serving execution losses by causal provider victim."""
    members = {i for e in events for i in e["member_ids"]}
    joined = {(e["replica_id"], e["generation"]) for e in events if e["transition"] == "joined"}
    next_join = {}
    losses = {}
    for e in sorted(events, key=lambda e: e["seq"], reverse=True):
        replica, generation = e["replica_id"], e["generation"]
        if e["transition"] == "joined":
            next_join[replica] = (generation, e["t_s"])
        elif e["transition"] == "invalidated" and (replica, generation) in joined:
            victim = next((i for i in e["causal_instance_ids"]
                           if i in killed and killed[i]["ended_s"] == e["t_s"]), None)
            if victim is not None:
                successor, ready = next_join.get(replica, (generation, math.inf))
                losses.setdefault(victim, []).append(ready if successor > generation else math.inf)
    return members, losses


def clusters_from_instances(instances: List[dict], pp_events: Optional[List[dict]] = None) -> List[dict]:
    killed = [i for i in instances if i.get("end_kind") == "provider_kill" and i.get("ended_s") is not None]
    if not killed:
        return []
    pp_members, pp_losses = _pp_execution_losses(pp_events or [], {i["id"]: i for i in killed})
    serving = sorted((v for v in killed if v["id"] not in pp_members and _serving_at_kill(v)),
                     key=lambda v: (_f(v.get("noticed_s")) if v.get("noticed_s") is not None else v["ended_s"], v["id"]))
    legacy_ids = {v["id"] for v in serving}
    promo_of = promotions_by_victim(instances, serving, pp_members)
    attribution = promotion_attribution(instances)
    repls = {}
    for i in instances:
        if i["id"] not in pp_members and i.get("cause_instance") is not None and not i.get("standby"):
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
        losses = []
        for v in vs:
            vid = v["id"]
            if vid in legacy_ids:
                r = returns(vid)
                losses.append((v, r, "promotion" if promo_of.get(vid, math.inf) <= r else "replacement"))
            losses.extend((v, ready, "replacement") for ready in pp_losses.get(vid, ()))
        for v, r, via in losses:
            n = float(v["noticed_s"]) if v.get("noticed_s") is not None else math.nan
            victims.append({"id": v["id"], "kill_to_ready_s": r - t if math.isfinite(r) else math.nan,
                            "notice_to_ready_s": r - n if math.isfinite(r) else math.nan,
                            "via": via})
            if not math.isfinite(r):
                cens = True
                continue
            rec.append(r - t)
            if v.get("noticed_s") is not None:
                n2r.append(r - float(v["noticed_s"]))
            lost += max(0.0, r - t)
        if not losses:
            recovery = 0.0
        else:
            recovery = max(rec) if rec and not cens else math.nan
        out.append({
            "t_kill_s": t,
            "k": len(vs),
            "k_serving": len(losses),
            "recovery_s": recovery,
            "kill_to_ready_s": recovery,
            "notice_to_ready_s": max(n2r) if n2r and not cens else math.nan,
            "lost_capacity_s": lost if not cens else math.nan,
            "censored": cens,
            "pools": sorted({v.get("pool", "") for v in vs}),
            "victims": victims,
            "promotion_attribution": attribution,
        })
    return out


def promotion_attribution(instances: List[dict]) -> str:
    """"causal" when the records carry ``promote_cause_instance`` (key present on the rows, even
    if null for never-promoted instances), else "timestamp (legacy records)"."""
    return "causal" if any("promote_cause_instance" in i for i in instances) else "timestamp (legacy records)"


def promotions_by_victim(instances: List[dict], serving: List[dict], pp_members=frozenset()) -> dict:
    """victim id -> earliest ``promoted_s`` of a standby promoted for it.

    Causal (``promote_cause_instance`` recorded): exactly the standbys promoted for that victim,
    whenever the promotion happened (before the kill at a notice, or after it). Legacy records:
    time pairing (module docstring)."""
    promoted = [i for i in instances if i["id"] not in pp_members and i.get("promoted_s") is not None]
    out: dict = {}
    if promotion_attribution(instances) == "causal":
        ids = {v["id"] for v in serving}
        for i in promoted:
            c = i.get("promote_cause_instance")
            if c is not None and c in ids:
                out[c] = min(out.get(c, math.inf), _f(i["promoted_s"]))
        return out
    for p in sorted(_f(i["promoted_s"]) for i in promoted):
        for v in serving:
            if v["id"] in out:
                continue
            lo = _f(v.get("noticed_s")) if v.get("noticed_s") is not None else v["ended_s"]
            if lo <= p <= v["ended_s"] + PROMOTION_SLACK_S:
                out[v["id"]] = p
                break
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
    """Clusters for one run, or None if the required history is unreadable."""
    run_dir = Path(run_dir)
    p = run_dir / "instances.jsonl"
    if not p.exists():
        return None
    try:
        inst = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    except (OSError, ValueError):
        return None
    pp_events = None
    manifest = (
        read_json(run_dir / "outputs.json")
        if any(i.get("end_kind") == "provider_kill" for i in inst)
        else None
    )
    if isinstance(manifest, dict):
        from tools.common.outputs_schema import OUTPUTS_SCHEMAS, PP_OUTPUTS_SCHEMA, V1_OUTPUTS_SCHEMA, table_file

        # Replica history: every outputs.v3 run, the PP runs of outputs.v2 (none in outputs.v1).
        schema = manifest.get("schema")
        if schema in OUTPUTS_SCHEMAS and schema != V1_OUTPUTS_SCHEMA:
            import pyarrow.parquet as pq

            try:
                name, _ = table_file("replica_events", schema)
                pp_events = pq.read_table(run_dir / name, columns=[
                    "seq", "t_s", "transition", "replica_id", "generation", "p",
                    "member_ids", "causal_instance_ids",
                ]).to_pylist()
            except (OSError, ValueError):
                return None
            if schema != PP_OUTPUTS_SCHEMA:
                # outputs.v3 records every replica. A multi-instance replica (width > 1 at some
                # point) recovers as an execution: its next generation joining. Single-instance
                # replicas keep the instance-level rule (replacement or promotion ready).
                wide = {e["replica_id"] for e in pp_events if e["p"] > 1}
                pp_events = [e for e in pp_events if e["replica_id"] in wide]
    return clusters_from_instances(inst, pp_events)
