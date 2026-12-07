"""Synthetic run-output directories (`outputs.v3`; the directory keeps its historical name).

A tiny deterministic "toy simulation" whose files obey the frozen contract in
`tools/common/outputs_schema.py` (docs/schemas.md §6.7) and its cross-file invariants. The
numbers are illustrative, not simulator output.

Runs (committed under `runs/`, regenerate with
`.venvs/tools/bin/python -m analysis.tests.fixtures.outputs_v1.make_fixture`):

* `a0000000000000a1` — level `standard`, open loop, aggregated, 2 + 1 replicas; instance 0 is
  noticed at 50 s and killed at 60 s (one request recomputed at kill, one timed out, one
  censored); replacement instance 2 boots and joins at 80 s. Window [25, 95) is off the 10 s grid.
* `b0000000000000b2` — level `full`, closed loop (2 sessions, one abandoned), P/D (prefill +
  decode instance), hand-off and weight-load flows, 1 s fleet/role series.
* `c0000000000000c3` — `legacy`: run A's core files as an older binary wrote them (no
  outputs.json, no summary additions, unfiltered instance_events, `requests.jsonl.zst`).

Not committed, written by tests: scenario `O` (`d0000000000000d4`), a total outage: instance 0
is killed at 30 s, its replacement 1 is killed while loading weights (never ready), and
replacement 2 is pending until 61 s, so `ts_replica` has no rows in [50, 60) (replica grid) and
a request released at 35 s waits in the driver buffer until 70 s.

`write_run(runs_dir, name, level, window=..., drop_requests=...)` writes a scenario at any level
(e.g. `minimal` for merge tests; a zero-length window; no requests). `schema="outputs.v1"` writes
the directory as a pre-convergence binary did (no replica history, `ts_replica.v1`), for the
readers' compatibility tests.

Every worker is one width-1 replica (`replica_id` = its worker id, generation 0): `attached` when
the worker is added, `joined` when ready, `invalidated` by a provider kill, else `drained`.

Billing is AWS-like (`aws_linux_v1` toy): per-second price by lifecycle category, a 60 s
minimum (top-up to `startup`, only when the end is in the window) and a refund of every in-window
charge for a provider kill at age < 1 h with `t_end < w1 + 1 h`. Series costs follow
`final_bill_split.v1` (§6.7.3): per-interval gross usage plus the settlement (top-up and refund)
in the interval holding the end, or the last in-window interval when the end lies after it.
"""
from __future__ import annotations

import json
import math
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pyarrow as pa
import pyarrow.parquet as pq

from analysis import hist as H
from tools.common import outputs_schema as S

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
STEP = 0.05  # integration step of the toy gauges (s)

SLOS = {  # name -> (ttft a_s, b_s_per_input_token, tpot_max_s, max_gap_g_s)
    "interactive": (1.0, 0.0, 0.05, 1.0),
    "relaxed": (5.0, 1e-4, 0.2, 5.0),
}
SPOT = "p5.48xlarge|us-east-1a|spot"
OD = "p5.48xlarge|us-east-1a|on_demand"
UNUSED = "g6e.12xlarge|us-east-1b|spot"
PRICE_H = {SPOT: 30.0, OD: 98.0}


# ------------------------------------------------------------------------------ toy model
def inst(id_, pool, role, states, noticed=None, end=None, workers=(), standby=False):
    """states: [(t0, t1, LifecycleState)]; workers: [(worker, t_add, t_ready, t_removed)]."""
    return {"id": id_, "pool": pool, "role": role, "states": states, "noticed": noticed, "end": end,
            "workers": list(workers), "standby": standby}


def state_at(i, t):
    for t0, t1, s in i["states"]:
        if t0 <= t < t1:
            return s
    return None


CATEGORY = {"Booting": "startup", "LoadingWeights": "startup", "Initializing": "startup",
            "Serving": "serving", "Standby": "standby"}


MIN_S, HORIZON_S = 60.0, 3600.0


def running_at(i):
    return next((t0 for t0, _, st in i["states"] if st in CATEGORY), None)


def gross(i, w0, w1) -> Dict[str, float]:
    """Per-second price by category over [w0, w1); time after a notice is `noticed`."""
    b = {k: 0.0 for k in ("serving", "idle", "standby", "startup", "noticed", "refunded")}
    rate = PRICE_H[i["pool"]] / 3600.0
    for t0, t1, s in i["states"]:
        if s not in CATEGORY:
            continue
        lo, hi = max(t0, w0), min(t1, w1)
        if hi <= lo:
            continue
        if i["noticed"]:
            tn = i["noticed"][0]
            pre = max(0.0, min(hi, tn) - lo)
            b[CATEGORY[s]] += pre * rate
            b["noticed"] += (hi - lo - pre) * rate
        else:
            b[CATEGORY[s]] += (hi - lo) * rate
    return b


def settlement(i, w0, w1):
    """(top_up_usd, refunded_usd) of the instance's bill for window [w0, w1) (aws_linux_v1 toy)."""
    run = running_at(i)
    if run is None or i["end"] is None:
        return 0.0, 0.0
    te, kind = i["end"]
    top = 0.0
    if w0 <= te < w1:
        life = te - run
        top = (max(MIN_S, math.ceil(life)) - life) * PRICE_H[i["pool"]] / 3600.0
    ref = 0.0
    if kind == "provider_kill" and te - run < HORIZON_S and te < w1 + HORIZON_S:
        g = gross(i, w0, w1)
        ref = sum(g[k] for k in ("serving", "idle", "standby", "startup", "noticed")) + top
    return top, ref


def _total(b):
    b["total"] = sum(b[k] for k in ("serving", "idle", "standby", "startup", "noticed")) - b["refunded"]
    return b


def bill(i, w0, w1) -> Dict[str, float]:
    """The instance's bill over the costed window [w0, w1)."""
    b = gross(i, w0, w1)
    top, ref = settlement(i, w0, w1)
    b["startup"] += top
    b["refunded"] = ref
    return _total(b)


def interval_cost(i, lo, hi, window) -> Dict[str, float]:
    """`final_bill_split.v1`: gross usage in [lo, hi) ∩ window, plus the settlement in the interval
    holding t_end (or the last in-window interval when t_end ≥ w1). Out-of-window: gross only."""
    w0, w1 = window
    if not (w0 <= lo and hi <= w1):
        return _total(gross(i, lo, hi))
    b = gross(i, lo, hi)
    if i["end"] is not None:
        te = i["end"][0]
        if (lo <= te < hi) or (te >= w1 and hi == w1):
            top, ref = settlement(i, w0, w1)
            b["startup"] += top
            b["refunded"] = ref
    return _total(b)


def routable(i, t) -> bool:
    w = i["workers"][0]
    return w[2] is not None and w[2] <= t and (i["noticed"] is None or t < i["noticed"][0]) and (w[3] is None or t < w[3])


def slo_mask(r, L) -> int:
    if r["status"] != "completed":
        return S.SLO_NOT_COMPLETED
    a, bb, tpot_max, g = SLOS[L]
    m = 0
    if r["ttft"] > a + bb * r["input_tokens"]:
        m |= S.SLO_TTFT
    if r["tpot"] is not None and r["tpot"] > tpot_max:
        m |= S.SLO_TPOT
    if r["max_gap"] is not None and r["max_gap"] > g:
        m |= S.SLO_GAP
    return m


def finish_request(r):
    """Derives the metric fields from the absolute times."""
    rel = r["release"]
    r["ttft"] = None if r["first_token"] is None else r["first_token"] - rel
    if r["status"] == "completed":
        r["e2e"] = r["completion"] - rel
        r["tpot"] = (r["completion"] - r["first_token"]) / (r["delivered"] - 1) if r["delivered"] > 1 else None
        r["max_gap"] = r.get("max_gap") or (2.0 * r["tpot"] if r["tpot"] else 0.01)
    else:
        r["e2e"] = None
        r["tpot"] = None
        r.setdefault("max_gap", None if r["first_token"] is None else 0.05)
    r["mask"] = {L: slo_mask(r, L) for L in SLOS}
    return r


# ------------------------------------------------------------------------------ scenarios
def scenario_a():
    rng = random.Random(20261203)
    insts = [
        inst(0, SPOT, "aggregated", [(0, 0.5, "Pending"), (0.5, 2, "Booting"), (2, 8, "LoadingWeights"),
                                     (8, 10, "Initializing"), (10, 60, "Serving")],
             noticed=(50.0, 60.0), end=(60.0, "provider_kill"), workers=[(0, 0.5, 10.0, 60.0)]),
        inst(1, OD, "aggregated", [(0, 0.5, "Pending"), (0.5, 2, "Booting"), (2, 8, "LoadingWeights"),
                                   (8, 10, "Initializing"), (10, 1e9, "Serving")], workers=[(1, 0.5, 10.0, None)]),
        inst(2, SPOT, "aggregated", [(60, 61, "Pending"), (61, 64, "Booting"), (64, 76, "LoadingWeights"),
                                     (76, 80, "Initializing"), (80, 1e9, "Serving")], workers=[(2, 61.0, 80.0, None)]),
    ]
    reqs = []
    for k in range(30):
        rel = round(12.0 + k * 3.4 + rng.uniform(0, 1.5), 4)
        inp, out = rng.choice([800, 3000, 9000, 20000, 70000]), rng.randint(20, 200)
        alive = [i["id"] for i in insts if routable(i, rel)]
        w = alive[k % len(alive)]
        q = rng.uniform(0.0, 0.3)
        sched = rel + q
        ftok = sched + 0.2 + inp * 2e-5
        step = rng.uniform(0.02, 0.06)
        if 40.0 <= rel < 50.0:  # force recovery cases on the instance noticed at 50 s
            w, step = 0, 0.03
            out = 300 if rel < 44.0 else 600  # in_place (ends before the kill) / recomputed_at_kill
        comp = ftok + (out - 1) * step
        r = {"copy": 0, "req_id": f"{k:08d}", "unit": None, "thread": None, "release": rel,
             "rec_arrival": None, "input_tokens": inp, "output_tokens": out, "status": "completed",
             "attempts": 1, "first_submit": rel, "last_submit": rel, "first_sched": sched, "sched": sched,
             "first_token": ftok, "completion": comp, "final_t": comp, "delivered": out, "cached": [inp // 4],
             "worker": w, "instance": w, "prefill_worker": None, "prefill_instance": None,
             "prefill_done": ftok, "handoff_done": ftok, "recovery": [], "recovery_path": None,
             "preemptions": 0, "spans": [(w, rel, sched, comp)], "stall_count": 0}
        if w == 0 and comp > 50.0:  # on the noticed instance
            r["recovery"].append({"t_s": 50.0, "kind": "noticed", "instance": 0})
            r["recovery_path"] = "in_place"
            if comp >= 60.0:  # killed: recomputed on worker 1
                r["recovery"] += [{"t_s": 60.0, "kind": "failed", "instance": 0},
                                  {"t_s": 60.0, "kind": "resubmit", "instance": None}]
                r["recovery_path"] = "recomputed_at_kill"
                s2 = 60.3
                f2 = s2 + 0.2 + inp * 2e-5
                c2 = f2 + (out - 1) * 0.04
                r.update(attempts=2, last_submit=60.0, sched=s2, completion=c2, final_t=c2,
                         cached=[inp // 4, 0], worker=1, instance=1,
                         spans=[(0, rel, sched, 60.0), (1, 60.0, s2, c2)])
                if ftok < 60.0:
                    r["max_gap"] = f2 - 60.0 + 0.05  # gap across the kill
                    # IL keeps attempt 1's prefill_done_time (aggregated): see the retry caveat
                else:
                    r.update(first_token=f2, prefill_done=f2, handoff_done=f2)
        reqs.append(r)
    # one time-out (never scheduled: long queue) and one censored at the end of the run
    t = reqs[5]
    t.update(status="timed_out", first_token=None, completion=None, final_t=t["release"] + 30.0,
             sched=None, first_sched=None, delivered=0, cached=[], spans=[(t["worker"], t["release"], None, t["release"] + 30.0)],
             prefill_done=None, handoff_done=None, stall_count=0)  # still queued on its replica
    c = reqs[-1]
    c.update(status="censored", completion=None, final_t=127.5, delivered=7, cached=[],
             spans=[(c["worker"], c["release"], c["sched"], 127.5)], prefill_done=None, handoff_done=None)
    for r in reqs:
        r.update(model=None, streaming=True, counted=25.0 <= r["release"] < 95.0)
        finish_request(r)
    events = [
        {"t_s": 0.0, "kind": "launch", "instance": 0, "event_id": None, "details": {}},
        {"t_s": 0.0, "kind": "launch", "instance": 1, "event_id": None, "details": {}},
        {"t_s": 10.0, "kind": "ready_join", "instance": 0, "event_id": None, "details": {}},
        {"t_s": 10.0, "kind": "ready_join", "instance": 1, "event_id": None, "details": {}},
        {"t_s": 30.0, "kind": "pool_event", "instance": None, "event_id": 3, "details": {"pool": UNUSED, "severity": 0.4, "unavailable_s": 0.0}},
        {"t_s": 50.0, "kind": "pool_event", "instance": None, "event_id": 7, "details": {"pool": SPOT, "severity": 0.5, "unavailable_s": 0.0}},
        {"t_s": 50.0, "kind": "notice", "instance": 0, "event_id": 7, "details": {"deadline_s": 60.0}},
        {"t_s": 50.0, "kind": "drain", "instance": 0, "event_id": 7, "details": {}},
        {"t_s": 60.0, "kind": "kill", "instance": 0, "event_id": 7, "details": {}},
        {"t_s": 60.0, "kind": "launch", "instance": 2, "event_id": 7, "details": {}},
        {"t_s": 80.0, "kind": "ready_join", "instance": 2, "event_id": None, "details": {}},
        {"t_s": 90.0, "kind": "pool_event", "instance": None, "event_id": 9, "details": {"pool": UNUSED, "severity": 1e-12, "unavailable_s": 0.0}},
    ]
    resub = [r for r in reqs if r["attempts"] == 2]
    actions = [
        {"t_s": 50.0, "kind": "policy_action", "instance": 0, "event_id": 7, "policy": "drain", "action": "drain"},
        {"t_s": 60.0, "kind": "policy_action", "instance": 0, "event_id": 7, "policy": "drain", "action": "launch"},
        {"t_s": 60.0, "kind": "policy_action", "instance": 0, "event_id": 7, "policy": "drain", "action": "resubmit", "n": len(resub)},
    ] + [{"t_s": 60.0, "kind": "resubmit", "copy": 0, "req_id": r["req_id"]}
         for r in resub]
    flows = [{"id": "wl:2", "class": "wl", "src": "external:weights", "dst": "instance:2", "instance": 2, "worker": 2,
              "bytes": 140_000_000_000, "start_s": 64.0, "end_s": 76.0, "usd": 0.01}]
    return dict(name="A", run_id="a0000000000000a1", form="request", insts=insts, reqs=reqs, events=events,
                actions=actions, flows=flows, window=(25.0, 95.0), sim_end=127.5, roles=["aggregated"],
                notices=[50.0], kills=[60.0], launches=[0.0, 0.0, 60.0])


def scenario_b():
    insts = [
        inst(10, OD, "prefill", [(0, 1, "Pending"), (1, 5, "LoadingWeights"), (5, 1e9, "Serving")], workers=[(0, 1.0, 5.0, None)]),
        inst(11, OD, "decode", [(0, 1, "Pending"), (1, 5, "LoadingWeights"), (5, 1e9, "Serving")], workers=[(1, 1.0, 5.0, None)]),
    ]
    reqs = []
    for s, (start, n_rel) in enumerate([(6.0, 3), (8.0, 2)]):
        t = start
        for k in range(n_rel):
            rel = round(t, 3)
            inp, out = 2000 + 3000 * k, 40
            sched = rel + 0.05
            pdone = sched + 0.3
            hdone = pdone + 0.1
            comp = hdone + (out - 1) * 0.03
            r = {"copy": 0, "req_id": f"s{s}:{k}", "unit": f"s{s}", "thread": "main", "release": rel,
                 "rec_arrival": rel - 0.5, "input_tokens": inp, "output_tokens": out, "status": "completed",
                 "attempts": 1, "first_submit": rel, "last_submit": rel, "first_sched": sched, "sched": sched,
                 "first_token": hdone, "completion": comp, "final_t": comp, "delivered": out, "cached": [k * 1024],
                 "worker": 1, "instance": 11, "prefill_worker": 0, "prefill_instance": 10,
                 "prefill_done": pdone, "handoff_done": hdone, "recovery": [], "recovery_path": None,
                 "preemptions": 0, "spans": [(0, rel, sched, pdone), (1, hdone, hdone, comp)], "stall_count": 0,
                 "decode_cached": 0}
            reqs.append(r)
            t = comp + 0.5
    for r in reqs:
        r.update(model="m", streaming=True, counted=True)
        finish_request(r)
    sessions = [
        {"copy": 0, "unit": "s0", "start_s": 6.0, "turns_total": 3, "turns_released": 3, "turns_completed": 3,
         "status": "completed", "rec_makespan_s": 9.0, "counted": True},
        {"copy": 0, "unit": "s1", "start_s": 8.0, "turns_total": 3, "turns_released": 2, "turns_completed": 2,
         "status": "abandoned", "rec_makespan_s": 12.0, "counted": True},
    ]
    for s in sessions:
        turns = [r for r in reqs if r["unit"] == s["unit"]]
        s["makespan_s"] = max(r["completion"] for r in turns) - s["start_s"]
        s["mask"] = {L: (S.SESSION_TURN_FAILED if any(r["mask"][L] for r in turns) else 0)
                     | (S.SESSION_UNRELEASED if s["turns_released"] < s["turns_total"] else 0) for L in SLOS}
    events = [{"t_s": 0.0, "kind": "launch", "instance": i, "event_id": None, "details": {}} for i in (10, 11)] + \
             [{"t_s": 5.0, "kind": "ready_join", "instance": i, "event_id": None, "details": {}} for i in (10, 11)]
    flows = [{"id": f"wl:{i}", "class": "wl", "src": "external:weights", "dst": f"instance:{i}", "instance": i,
              "worker": i - 10, "bytes": 70_000_000_000, "start_s": 1.0, "end_s": 4.5, "usd": 0.0} for i in (10, 11)]
    for r in reqs:
        flows.append({"id": f"ho:0/{r['req_id']}:0", "class": "handoff", "src": "instance:10", "dst": "instance:11",
                      "instance": 10, "worker": 1, "src_worker": 0, "dst_instance": 11, "copy": 0, "req_id": r["req_id"],
                      "bytes": r["input_tokens"] * 320_000, "start_s": r["prefill_done"], "end_s": r["handoff_done"],
                      "outcome": "delivered", "via_nics": True, "usd": 0.0})
    return dict(name="B", run_id="b0000000000000b2", form="session", insts=insts, reqs=reqs, sessions=sessions,
                events=events, actions=[], flows=flows, window=(0.0, 30.0), sim_end=30.5,
                roles=["prefill", "decode"], notices=[], kills=[], launches=[0.0, 0.0])


def scenario_o():
    """Total outage (see the module doc)."""
    boot = lambda t: [(t, t + 1, "Pending"), (t + 1, t + 3, "Booting"), (t + 3, t + 8, "LoadingWeights"),
                      (t + 8, t + 10, "Initializing")]
    insts = [
        inst(0, SPOT, "aggregated", boot(0) + [(10, 30, "Serving")], noticed=(25.0, 30.0),
             end=(30.0, "provider_kill"), workers=[(0, 1.0, 10.0, 30.0)]),
        inst(1, SPOT, "aggregated", [(30, 31, "Pending"), (31, 33, "Booting"), (33, 40, "LoadingWeights")],
             end=(40.0, "provider_kill"), workers=[(1, 31.0, None, 40.0)]),
        inst(2, OD, "aggregated", [(40, 61, "Pending"), (61, 62, "Booting"), (62, 66, "LoadingWeights"),
                                   (66, 70, "Initializing"), (70, 1e9, "Serving")], workers=[(2, 61.0, 70.0, None)]),
    ]
    reqs = []
    for k, rel in enumerate([12.0, 15.5, 19.0, 35.0]):
        sub = 70.0 if rel > 30 else rel
        w = 2 if rel > 30 else 0
        sched = sub + 0.1
        ftok = sched + 0.3
        comp = ftok + 49 * 0.04
        reqs.append({"copy": 0, "req_id": f"o{k}", "unit": None, "thread": None, "release": rel,
                     "input_tokens": 1000, "output_tokens": 50, "status": "completed", "attempts": 1,
                     "first_submit": sub, "last_submit": sub, "first_sched": sched, "sched": sched,
                     "first_token": ftok, "completion": comp, "final_t": comp, "delivered": 50, "cached": [0],
                     "worker": w, "instance": w, "prefill_worker": None, "prefill_instance": None,
                     "prefill_done": ftok, "handoff_done": ftok, "recovery": [], "recovery_path": None,
                     "preemptions": 0, "spans": [(w, sub, sched, comp)], "stall_count": 0})
    for r in reqs:
        r.update(model=None, streaming=True, counted=10.0 <= r["release"] < 90.0)
        finish_request(r)
    ev = lambda t, k, i=None, e=None, **d: {"t_s": t, "kind": k, "instance": i, "event_id": e, "details": d}
    events = [ev(0.0, "launch", 0), ev(10.0, "ready_join", 0),
              ev(25.0, "pool_event", None, 4, pool=SPOT, severity=1.0, unavailable_s=20.0),
              ev(25.0, "notice", 0, 4, deadline_s=30.0), ev(30.0, "kill", 0, 4), ev(30.0, "launch", 1, 4),
              ev(32.0, "pool_event", None, 5, pool=UNUSED, severity=0.9, unavailable_s=60.0),
              ev(40.0, "kill", 1, 4), ev(40.0, "launch_unavailable", 1, 4, pool=UNUSED),
              ev(40.0, "launch", 2, 4), ev(70.0, "ready_join", 2),
              ev(80.0, "pool_event", None, 6, pool="g6e.12xlarge|us-east-1c|spot", severity=0.2, unavailable_s=0.0)]
    actions = [{"t_s": 30.0, "kind": "policy_action", "instance": 0, "event_id": 4, "policy": "replace", "action": "launch"},
               {"t_s": 40.0, "kind": "policy_action", "instance": 1, "event_id": 4, "policy": "replace", "action": "launch"}]
    flows = [{"id": "wl:1", "class": "wl", "src": "external:weights", "dst": "instance:1", "instance": 1, "worker": 1,
              "bytes": 140_000_000_000, "bytes_moved": 98_000_000_000, "cancelled": True, "start_s": 33.0, "end_s": 40.0, "usd": 0.007},
             {"id": "wl:2", "class": "wl", "src": "external:weights", "dst": "instance:2", "instance": 2, "worker": 2,
              "bytes": 140_000_000_000, "start_s": 62.0, "end_s": 66.0, "usd": 0.01}]
    return dict(name="O", run_id="d0000000000000d4", form="request", insts=insts, reqs=reqs, events=events,
                actions=actions, flows=flows, window=(10.0, 90.0), sim_end=100.0, roles=["aggregated"],
                notices=[25.0], kills=[30.0, 40.0], launches=[0.0, 30.0, 40.0])


SCENARIOS = {"A": scenario_a, "B": scenario_b, "O": scenario_o}


# ------------------------------------------------------------------------------ series
def boundaries(dt, window, sim_end):
    return S.grid(dt, window, sim_end)


def in_iv(t, lo, hi, last):
    return t is not None and lo <= t and (t < hi or (last and t <= hi))


def worker_rows(sc):
    out = []
    for i in sc["insts"]:
        for (w, t_add, t_ready, t_rm) in i["workers"]:
            out.append({"worker": w, "inst": i, "t_add": t_add, "t_ready": t_ready, "t_rm": t_rm})
    return sorted(out, key=lambda x: x["worker"])


def gauges(sc, w, t):
    running = sum(1 for r in sc["reqs"] for (ww, sub, sch, end) in r["spans"] if ww == w and sch is not None and sch <= t < end)
    # (spans: (worker, submitted, scheduled or None, end))
    waiting = sum(1 for r in sc["reqs"] for (ww, sub, sch, end) in r["spans"] if ww == w and sub <= t < (sch if sch is not None else end))
    return running, waiting, min(1.0, 0.08 * running + 0.02 * waiting)


def rep_state(wr, lo, hi):
    i = wr["inst"]
    if wr["t_rm"] is not None and lo <= wr["t_rm"] < hi:
        return "ended"
    if i["noticed"] and i["noticed"][0] < hi:
        return "noticed"
    if wr["t_ready"] is not None and wr["t_ready"] < hi:
        return "serving"
    return "standby" if i["standby"] else "starting"


def series(sc, level, schema=S.OUTPUTS_SCHEMA):
    dts = S.DT_S[level]
    ivs = boundaries(dts["fleet"], sc["window"], sc["sim_end"])
    w0, w1 = sc["window"]
    reqs = sc["reqs"]
    fleet = {c.name: [] for c in S.columns("ts_fleet", list(SLOS))}
    role = {c.name: [] for c in S.columns("ts_role", list(SLOS))}
    workers = worker_rows(sc)
    for n, (lo, hi) in enumerate(ivs):
        last = n == len(ivs) - 1
        cnt = lambda ts: sum(1 for t in ts if in_iv(t, lo, hi, last))
        fl = {"t_lo": lo, "t_hi": hi, "dt_s": hi - lo, "in_window": w0 <= lo and hi <= w1,
              "arrivals": cnt(r["release"] for r in reqs),
              "completions": cnt(r["completion"] for r in reqs if r["status"] == "completed"),
              "failed": cnt(m["t_s"] for r in reqs for m in r["recovery"] if m["kind"] == "failed"),
              "timeouts": cnt(r["final_t"] for r in reqs if r["status"] == "timed_out"),
              "drops": 0, "rejected": 0,
              "committed_tokens": sum(r["delivered"] for r in reqs if in_iv(r["completion"], lo, hi, last)),
              "released_counted": cnt(r["release"] for r in reqs if r["counted"]),
              "buffered": sum(1 for r in reqs if r["release"] <= hi - 1e-9 < r["first_submit"]),
              "pending_resubmit": 0, "nic_s_offload": 0.0,
              "notices": cnt(sc["notices"]), "kills": cnt(sc["kills"]), "launches": cnt(sc["launches"]),
              "mig_begun": 0, "mig_delivered": 0, "mig_aborted": 0, "bytes_rec": 0, "nic_s_rec": 0.0}
        for L in SLOS:
            fl[f"released_slo_{L}"] = cnt(r["release"] for r in reqs if r["counted"] and r["mask"][L] == 0)
        for cls in ("wl", "handoff"):
            fl[f"nic_s_{cls}"] = sum(max(0.0, min(hi, f["end_s"]) - max(lo, f["start_s"]))
                                     for f in sc["flows"] if f["class"] == cls)
        fl["bytes_wl"] = sum(f.get("bytes_moved", f["bytes"]) for f in sc["flows"] if f["class"] == "wl" and in_iv(f["end_s"], lo, hi, last))
        fl["transfer_usd"] = sum(f["usd"] for f in sc["flows"] if in_iv(f["start_s"], lo, hi, last))
        for k, v in fl.items():
            fleet[k].append(v)
        for rl in sc["roles"]:
            insts = [i for i in sc["insts"] if i["role"] == rl]
            st = [state_at(i, hi - 1e-9) for i in insts]
            reps = [wr for wr in workers if wr["inst"]["role"] == rl and wr["t_add"] < hi
                    and (wr["t_rm"] is None or wr["t_rm"] >= lo)]
            sv = [wr for wr in reps if rep_state(wr, lo, hi) in ("serving", "noticed", "draining")]
            g = [gauges(sc, wr["worker"], hi - 1e-9) for wr in sv]
            b = [interval_cost(i, lo, hi, sc["window"]) for i in insts]
            row = {"t_lo": lo, "t_hi": hi, "role": rl,
                   "inst_pending": st.count("Pending"),
                   "inst_booting": sum(s in ("Booting", "LoadingWeights", "Initializing") for s in st),
                   "inst_standby": st.count("Standby"), "inst_serving": st.count("Serving"),
                   "inst_workers_killed": st.count("WorkersKilled"),
                   "inst_noticed": sum(1 for i in insts if i["noticed"] and i["noticed"][0] < hi and
                                       (i["end"] is None or i["end"][0] >= hi)),
                   "replicas_serving": len(sv),
                   "replicas_starting": sum(rep_state(wr, lo, hi) == "starting" for wr in reps),
                   "replicas_standby": sum(rep_state(wr, lo, hi) == "standby" for wr in reps),
                   "running": sum(x[0] for x in g), "waiting": sum(x[1] for x in g), "inbound": 0,
                   "kv_util_mean": (sum(x[2] for x in g) / len(g)) if g else None,
                   "kv_util_max": max(x[2] for x in g) if g else None}
            ctr = [replica_counters(sc, wr, lo, hi, last) for wr in reps]
            row["prefill_tokens"] = sum(c["prefill_tokens"] for c in ctr)
            row["output_tokens"] = sum(c["output_tokens"] for c in ctr)
            row["busy_s"] = sum(c["busy_s"] for c in ctr)
            for cat in ("serving", "idle", "standby", "startup", "noticed", "refunded", "total"):
                row[f"cost_{cat}_usd"] = sum(x[cat] for x in b)
            for k, v in row.items():
                role[k].append(v)
    out = {"ts_fleet": fleet, "ts_role": role}
    if dts["replica"]:
        rep = {c.name: [] for c in S.columns("ts_replica", [], schema)}
        ivs_r = boundaries(dts["replica"], sc["window"], sc["sim_end"])
        for n, (lo, hi) in enumerate(ivs_r):
            for wr in workers:
                if not (wr["t_add"] < hi and (wr["t_rm"] is None or wr["t_rm"] >= lo)):
                    continue
                state = rep_state(wr, lo, hi)
                g = (None, None, None) if state == "ended" else gauges(sc, wr["worker"], hi - 1e-9)
                c = replica_counters(sc, wr, lo, hi, n == len(ivs_r) - 1)
                row = {"t_lo": lo, "t_hi": hi, "worker": wr["worker"], "instance": wr["inst"]["id"],
                       "role": wr["inst"]["role"], "state": state, "running": g[0], "waiting": g[1],
                       "inbound": None if state == "ended" else 0, "kv_util": g[2], **c}
                if "replica_id" in rep:
                    row.update(replica_id=wr["worker"], member_slot=0)
                for k, v in row.items():
                    rep[k].append(v)
        out["ts_replica"] = rep
    return out


def replica_counters(sc, wr, lo, hi, last):
    w = wr["worker"]
    steps = int(round((hi - lo) / STEP))
    busy, run_sum, run_max = 0.0, 0, 0
    for k in range(steps):
        r = gauges(sc, w, lo + (k + 0.5) * STEP)[0]
        if r:
            busy += STEP
            run_sum += r
            run_max = max(run_max, r)
    iters = int(busy / 0.25)
    spans = [(r, sp) for r in sc["reqs"] for sp in r["spans"] if sp[0] == w]
    pre = sum(r["input_tokens"] for r, sp in spans if sp[2] is not None and in_iv(sp[2], lo, hi, last)
              and (wr["inst"]["role"] != "decode"))
    # P/D: the first token is emitted (and counted) on the prefill replica, the rest on decode.
    outt = sum((1 if wr["inst"]["role"] == "prefill" else r["delivered"] - (wr["inst"]["role"] == "decode")) for r, sp in spans
               if r["status"] == "completed" and in_iv(sp[3], lo, hi, last) and sp[3] == (r["prefill_done"] if wr["inst"]["role"] == "prefill" else r["completion"]))
    return {"iters": iters, "busy_s": round(busy, 6),
            "batch_mean": (run_sum * STEP / busy) if iters else None, "batch_max": run_max if iters else None,
            "prefill_tokens": pre, "output_tokens": outt, "verify_tokens": outt if wr["inst"]["role"] != "prefill" else 0,
            "preemptions": 0,
            "admissions": sum(1 for r, sp in spans if sp[2] is not None and in_iv(sp[2], lo, hi, last))}


# ------------------------------------------------------------------------------ tables
def requests_table(sc):
    rows = sorted(sc["reqs"], key=lambda r: (r["copy"], r["req_id"].encode()))
    rel = lambda r, k: None if r.get(k) is None else r[k] - r["release"]
    d = {
        "copy": [r["copy"] for r in rows], "req_id": [r["req_id"] for r in rows],
        "unit": [r["unit"] for r in rows], "thread": [r["thread"] for r in rows],
        "model": [r["model"] for r in rows], "streaming": [r["streaming"] for r in rows],
        "class": [None] * len(rows), "release_s": [r["release"] for r in rows],
        "counted": [r["counted"] for r in rows],
        "status": [r["status"] for r in rows],
        "final_s": [None if r["status"] == "completed" else r["final_t"] - r["release"] for r in rows],
        "attempts": [r["attempts"] for r in rows], "input_tokens": [r["input_tokens"] for r in rows],
        "output_tokens": [r["output_tokens"] for r in rows], "delivered_tokens": [r["delivered"] for r in rows],
        "cached_tokens": [r["cached"] for r in rows],
        "decode_cached_tokens": [r.get("decode_cached") for r in rows],
        "ttft_s": [r["ttft"] for r in rows], "tpot_s": [r["tpot"] for r in rows],
        "max_gap_s": [r["max_gap"] for r in rows], "e2e_s": [r["e2e"] for r in rows],
        "stall_count": [r["stall_count"] for r in rows],
        "num_preemptions": [r["preemptions"] if r["status"] == "completed" else None for r in rows],
        "buffer_s": [r["first_submit"] - r["release"] for r in rows],
        "lost_s": [r["last_submit"] - r["first_submit"] for r in rows],
        "first_sched_s": [rel(r, "first_sched") for r in rows], "sched_s": [rel(r, "sched") for r in rows],
        "prefill_done_s": [rel(r, "prefill_done") if r["status"] == "completed" else None for r in rows],
        "handoff_done_s": [rel(r, "handoff_done") if r["status"] == "completed" else None for r in rows],
        "instance": [r["instance"] for r in rows], "worker": [r["worker"] for r in rows],
        "prefill_instance": [r["prefill_instance"] for r in rows], "prefill_worker": [r["prefill_worker"] for r in rows],
        "recovery": [r["recovery"] for r in rows], "recovery_path": [r["recovery_path"] for r in rows],
        "migration_queue_s": [None] * len(rows), "migration_pause_s": [None] * len(rows),
        "migration_bytes": [None] * len(rows),
    }
    for L in SLOS:
        d[f"slo_fail_{L}"] = [r["mask"][L] for r in rows]
    return d


def sessions_table(sc):
    rows = sorted(sc["sessions"], key=lambda s: (s["copy"], s["unit"].encode()))
    d = {k: [s[k] for s in rows] for k in ("copy", "unit", "start_s", "turns_total", "turns_released",
                                           "turns_completed", "status", "makespan_s", "rec_makespan_s", "counted")}
    for L in SLOS:
        d[f"slo_fail_{L}"] = [s["mask"][L] for s in rows]
    return d


def flows_table(sc):
    rows = sorted(sc["flows"], key=lambda f: (f["start_s"], f["id"]))
    names = [c.name for c in S.columns("flows", [])]
    d = {k: [f.get(k) for f in rows] for k in names}
    d["bytes_moved"] = [f.get("bytes_moved", f["bytes"]) for f in rows]
    d["cancelled"] = [f.get("cancelled", False) for f in rows]
    return d


def actions_table(sc):
    names = [c.name for c in S.columns("actions", [])]
    return {k: [a.get(k) for a in sc["actions"]] for k in names}


def replica_events(sc):
    """`replica_events` of the toy run (module doc): one width-1 replica per worker."""
    rows = []
    for wr in worker_rows(sc):
        i, w = wr["inst"], wr["worker"]
        base = {"role": i["role"], "replica_id": w, "generation": 0, "layout_id": 0, "p": 1, "worker": w,
                "member_ids": [i["id"]], "causal_instance_ids": [], "causal_event_ids": [], "failure_json": None}
        rows.append((wr["t_add"], w, 0, dict(base, transition="attached", state="reconfiguring")))
        if wr["t_ready"] is not None:
            rows.append((wr["t_ready"], w, 1, dict(base, transition="joined", state="serving")))
        if wr["t_rm"] is not None:
            t = wr["t_rm"]
            if i["end"] and i["end"] == (t, "provider_kill"):
                event = i.get("cause", 7 if i["noticed"] else None)
                lead_zero = not i["noticed"]
                failure = {"role": i["role"], "failed_execution": {"replica": w, "generation": 0},
                           "expected_repair": {"replica": w, "generation": 1},
                           "cause": {"physical_loss": {"victims": [{"instance": i["id"], "event": event, "kind": "provider_kill"}],
                                                       "head_lost": True}},
                           "failures": [], "lead_zero": lead_zero, "occurred_at": t, "detect_at": t}
                rows.append((t, w, 2, dict(base, transition="invalidated", state="orphaned", causal_instance_ids=[i["id"]],
                                           causal_event_ids=[event], failure_json=json.dumps(failure, sort_keys=True))))
            else:
                rows.append((t, w, 2, dict(base, transition="drained", state="orphaned")))
    rows.sort(key=lambda r: r[:3])
    names = [c.name for c in S.columns("replica_events", [])]
    out = {k: [] for k in names}
    for seq, (t, _, _, row) in enumerate(rows):
        row.update(t_s=float(t), seq=seq)
        for k in names:
            out[k].append(row[k])
    return out


def replica_summary(sc):
    """`summary.replicas`: every role at planned width 1, integrated from `replica_events`."""
    tot = S.replica_seconds(replica_events(sc), sc["window"], {r: 1 for r in sc["roles"]})
    return {r: dict(tot[r], planned_width=1, detect_s=0.0, init_s=2.0, reload="remote_all") for r in sc["roles"]}


def write_parquet(path, table, d, schema=S.OUTPUTS_SCHEMA):
    schema = S.arrow_schema(table, list(SLOS), schema)
    pq.write_table(pa.Table.from_pydict(d, schema=schema), path, compression="zstd", compression_level=3)


# ------------------------------------------------------------------------------ summary etc.
def sparse(xs):
    h = H.from_samples(xs)
    i = [k for k, c in enumerate(h["counts"]) if c]
    return {"i": i, "c": [h["counts"][k] for k in i], "under": h["under"], "over": h["over"]}


def group(rs):
    done = [r for r in rs if r["status"] == "completed"]
    return {"n_counted": len(rs), "n_completed": len(done), "slo_fail": slo_fail(rs),
            "ttft": sparse([r["ttft"] for r in done]),
            "tpot": sparse([r["tpot"] for r in done if r["tpot"] is not None]),
            "max_gap": sparse([r["max_gap"] for r in done if r["max_gap"] is not None]),
            "e2e": sparse([r["e2e"] for r in done])}


def slo_fail(rs):
    out = {}
    for L in SLOS:
        c = {k: 0 for k in S.SLO_FAIL_CATEGORIES}
        for r in rs:
            c[S.slo_category(r["mask"][L])] += 1
        out[L] = c
    return out


def occupancy(sc):
    return {rl: occupancy_role(sc, rl) for rl in sc["roles"]}


def occupancy_role(sc, rl):
    w0, w1 = sc["window"]
    occ = {"batch_size": {"edges": S.OCC_COUNT_EDGES, "busy_s": [0.0] * (len(S.OCC_COUNT_EDGES) - 1)},
           "running": {"edges": S.OCC_COUNT_EDGES, "replica_s": [0.0] * (len(S.OCC_COUNT_EDGES) - 1)},
           "waiting": {"edges": S.OCC_COUNT_EDGES, "replica_s": [0.0] * (len(S.OCC_COUNT_EDGES) - 1)},
           "kv_util": {"edges": S.OCC_KV_EDGES, "replica_s": [0.0] * (len(S.OCC_KV_EDGES) - 1)}}
    for wr in worker_rows(sc):
        if wr["inst"]["role"] != rl or wr["t_ready"] is None:
            continue
        for k in range(int(round((w1 - w0) / STEP))):
            t = w0 + (k + 0.5) * STEP
            if not (wr["t_ready"] <= t and (wr["t_rm"] is None or t < wr["t_rm"])):
                continue
            run, wait, kv = gauges(sc, wr["worker"], t)
            occ["running"]["replica_s"][S.occ_bucket(S.OCC_COUNT_EDGES, run)] += STEP
            occ["waiting"]["replica_s"][S.occ_bucket(S.OCC_COUNT_EDGES, wait)] += STEP
            occ["kv_util"]["replica_s"][S.occ_bucket(S.OCC_KV_EDGES, kv)] += STEP
            if run:
                occ["batch_size"]["busy_s"][S.occ_bucket(S.OCC_COUNT_EDGES, run)] += STEP
    for o in occ.values():
        for k in ("busy_s", "replica_s"):
            if k in o:
                o[k] = [round(x, 9) for x in o[k]]
    return occ


def summary(sc, with_v1=True):
    w0, w1 = sc["window"]
    reqs = sc["reqs"]
    counted = [r for r in reqs if r["counted"]]
    done = [r for r in counted if r["status"] == "completed"]
    b = {k: 0.0 for k in ("serving", "idle", "standby", "startup", "noticed", "refunded", "total")}
    for i in sc["insts"]:
        for k, v in bill(i, w0, w1).items():
            b[k] += v
    transfer = sum(f["usd"] for f in sc["flows"] if w0 <= f["start_s"] < w1)
    b["transfer"] = transfer
    b["total"] += transfer
    if sc["form"] == "session":
        units = [s for s in sc["sessions"] if s["counted"]]
        n_slo = {L: sum(1 for s in units if s["mask"][L] == 0) for L in SLOS}
        n_units = len(units)
    else:
        n_slo = {L: sum(1 for r in counted if r["mask"][L] == 0) for L in SLOS}
        n_units = len(counted)
    s = {
        "schema": "summary.v1", "window": [w0, w1], "bill": b, "transfer_cost": transfer,
        "n_counted": n_units,
        "turns_counted": len(counted) if sc["form"] == "request" else sum(u["turns_total"] for u in sc["sessions"] if u["counted"]),
        "offered_tokens": sum(r["input_tokens"] + r["output_tokens"] for r in counted),
        "completed_tokens": sum(r["input_tokens"] + r["delivered"] for r in done),
        "completed_units": len(done) if sc["form"] == "request" else sum(1 for s in sc["sessions"] if s["counted"] and s["status"] == "completed"),
        "delivered_tokens": sum(r["delivered"] for r in counted),
        "slo": {L: {"n_slo": n_slo[L], "n_slo_turns": sum(1 for r in counted if r["mask"][L] == 0),
                    "q": n_slo[L] / n_units if n_units else 0.0} for L in SLOS},
        "secondary": {"usd_per_completed_unit": None, "usd_per_delivered_token": None},
        "daily": [], "per_pool": {},
        "hist": {"ttft": H.from_samples([r["ttft"] for r in done]),
                 "tpot": H.from_samples([r["tpot"] for r in done if r["tpot"] is not None]),
                 "max_gap": H.from_samples([r["max_gap"] for r in done if r["max_gap"] is not None]),
                 "e2e": H.from_samples([r["e2e"] for r in done])},
        "event": None,
    }
    if with_v1:
        s["slo_fail"] = slo_fail(counted)
        edges = S.INPUT_EDGES
        s["hist_by"] = {
            "input_tokens": {"edges": edges, "groups": {
                S.bucket_label(a, z): group([r for r in counted if S.input_bucket(r["input_tokens"]) == S.bucket_label(a, z)])
                for a, z in zip(edges, edges[1:])}},
            "recovery_path": {"groups": {g: group([r for r in counted if (r["recovery_path"] or "none") == g])
                                         for g in S.RECOVERY_GROUPS}},
        }
        s["occupancy"] = occupancy(sc)
        if sc["form"] == "session":
            s["session_slo_fail"] = {L: {c: sum(1 for u in sc["sessions"] if u["counted"] and S.session_slo_category(u["mask"][L]) == c)
                                         for c in S.SESSION_SLO_CATEGORIES} for L in SLOS}
    return s


def instances_jsonl(sc):
    out = []
    w0, w1 = sc["window"]
    for i in sc["insts"]:
        run = running_at(i)
        ek = i["end"][1] if i["end"] else "censored"
        out.append({"id": i["id"], "pool": i["pool"], "zone": i["pool"].split("|")[1], "role": i["role"],
                    "key_ns": "fleet", "slot": i["id"], "market": i["pool"].split("|")[2], "standby": i["standby"],
                    "weights_resident": False, "running_s": run, "promoted_s": None,
                    "initiator": {"provider_kill": "provider", "user_terminate": "user"}.get(ek),
                    "age_at_kill_s": (i["end"][0] - run) if ek == "provider_kill" else None, "cause_instance": None,
                    "promote_cause_instance": None, "pending_start_s": i["states"][0][0],
                    "pending_end_s": run,
                    "launched_s": i["states"][0][0], "ready_s": i["workers"][0][2] if i["workers"] else None,
                    "noticed_s": i["noticed"][0] if i["noticed"] else None,
                    "deadline_s": i["noticed"][1] if i["noticed"] else None,
                    "ended_s": i["end"][0] if i["end"] else None,
                    "end_kind": i["end"][1] if i["end"] else "censored",
                    "cause_event_id": i.get("cause", 7 if i["noticed"] else (7 if i["id"] == 2 else None)),
                    "promote_cause_event_id": None, "bill": bill(i, w0, w1),
                    "il_workers": [w[0] for w in i["workers"]]})
    return out


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def write_run(runs_dir: Path, name: str, level: Optional[str], window=None, drop_requests=False,
              schema: str = S.OUTPUTS_SCHEMA) -> Path:
    """Writes scenario `name` at `level` (None = legacy) into runs_dir/<run_id>/; returns the dir.
    `window` overrides the costed/counted window (request form); `drop_requests` empties the workload.
    `schema`: the outputs schema to write (`outputs.v3`, or `outputs.v1` as older binaries wrote it)."""
    assert schema in (S.OUTPUTS_SCHEMA, S.V1_OUTPUTS_SCHEMA), schema
    sc = SCENARIOS[name]()
    if window is not None:
        sc["window"] = tuple(window)
        for r in sc["reqs"]:
            r["counted"] = window[0] <= r["release"] < window[1]
    if drop_requests:
        assert sc["form"] == "request"
        sc["reqs"], sc["actions"] = [], [a for a in sc["actions"] if a["kind"] != "resubmit" and a.get("action") != "resubmit"]
    run_id = sc["run_id"] if level is not None or name != "A" else "c0000000000000c3"
    d = Path(runs_dir) / run_id
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    insts = instances_jsonl(sc)
    events = sc["events"] if level is None else S.filter_instance_events(sc["events"], insts)
    write_jsonl(d / "instances.jsonl", insts)
    write_jsonl(d / "instance_events.jsonl", events)
    summ = summary(sc, with_v1=level is not None)
    if level is not None and schema == S.OUTPUTS_SCHEMA:
        summ["replicas"] = replica_summary(sc)
    (d / "summary.json").write_text(json.dumps(summ, indent=2, sort_keys=True) + "\n")
    (d / "manifest.json").write_text(json.dumps({
        "schema": "run.v2", "run_id": run_id, "experiment": "outputs-v1-fixture", "candidate_id": f"cand{name}",
        "env_id": "env0", "mode": "long_horizon", "rep": 0, "split": "selection", "status": "ok",
        "commits": {"spotlab": "fixture-legacy" if level is None else "fixture"},
        "il_patches": ["1", "2"] if level is None else ["1", "2", "17"], "warnings": []}, indent=2, sort_keys=True) + "\n")
    slo_toml = "".join(f'[[slo]]\nname = "{L}"\nttft = {{ a_s = {a}, b_s_per_input_token = {b} }}\n'
                       f"tpot_max_s = {t}\nmax_gap_g_s = {g}\n\n" for L, (a, b, t, g) in SLOS.items())
    (d / "run.toml").write_text(f'# synthetic fixture (analysis/tests/fixtures/outputs_v1/make_fixture.py)\nschema = "run.v2"\n'
                                f'experiment = "outputs-v1-fixture"\n\n[windows]\nt_warm_s = {sc["window"][0]}\n'
                                f't_end_s = {sc["window"][1]}\n\n{slo_toml}')
    if level is None:
        import zstandard
        lines = "".join(json.dumps(legacy_request(r), sort_keys=True) + "\n" for r in sc["reqs"])
        (d / "requests.jsonl.zst").write_bytes(zstandard.ZstdCompressor(level=3).compress(lines.encode()))
        return d
    files = {}
    ser = series(sc, level, schema)
    for t in S.tables_for(level, sc["form"], schema):
        fname, sid = S.table_file(t, schema)
        data = {"requests": lambda: requests_table(sc), "sessions": lambda: sessions_table(sc),
                "flows": lambda: flows_table(sc), "actions": lambda: actions_table(sc),
                "replica_events": lambda: replica_events(sc)}.get(t, lambda: ser[t])()
        write_parquet(d / fname, t, data, schema)
        files[fname] = {"rows": pq.read_metadata(d / fname).num_rows, "bytes": (d / fname).stat().st_size, "schema": sid}
    (d / "outputs.json").write_text(json.dumps({
        "schema": schema, "level": level, "workload_form": sc["form"], "roles": sc["roles"],
        "slo_names": list(SLOS), "dt_s": S.DT_S[level], "files": files,
        "instance_events_filter": S.INSTANCE_EVENTS_FILTER, "cost_attribution": S.COST_ATTRIBUTION,
        "spotlab": "fixture", "backfilled_from": None}, indent=2, sort_keys=True) + "\n")
    return d


def legacy_request(r):
    return {"id": f"{r['copy']}/{r['req_id']}", "unit": f"{r['copy']}/{r['unit'] or r['req_id']}", "thread": r["thread"],
            "model": r["model"], "streaming": r["streaming"], "rec_arrival_s": r["release"], "release_s": r["release"],
            "attempts": r["attempts"], "ttft_s": r["ttft"], "tpot_s": r["tpot"], "max_gap_s": r["max_gap"],
            "stall_count": r["stall_count"], "e2e_s": r["e2e"], "status": r["status"],
            "output_tokens_delivered": r["delivered"], "input_tokens": r["input_tokens"],
            "cached_tokens_per_attempt": r["cached"], "recovery": r["recovery"], "counted": r["counted"],
            "slo_ok_by_L": {L: r["mask"][L] == 0 for L in SLOS}, "recovery_path": r["recovery_path"],
            "migration_queue_s": None, "migration_pause_s": None}


def write_all(runs_dir: Path = RUNS) -> None:
    runs_dir = Path(runs_dir)
    if runs_dir.exists():
        shutil.rmtree(runs_dir)
    runs_dir.mkdir(parents=True)
    entries = []
    for name, level, key in (("A", "standard", "pk_a"), ("B", "full", "pk_b"), ("A", None, "pk_c")):
        d = write_run(runs_dir, name, level)
        entries.append({"planner_key": key, "meta": {"mode": "long_horizon", "rep": 0, "split": "selection",
                                                     "candidate_key": f"cand{name}", "experiment": "outputs-v1-fixture"},
                        "run_id": d.name, "dir": d.name, "status": "ok", "reason": "",
                        "outputs_level": level or "legacy"})
    write_jsonl(runs_dir / "index.jsonl", entries)


if __name__ == "__main__":
    write_all(Path(sys.argv[1]) if len(sys.argv) > 1 else RUNS)
