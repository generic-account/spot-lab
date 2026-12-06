"""Run scripted scenarios through bin/spotlab-run and the reference model; compare field by field.

    python -m tools.recovery_reference.compare [--bin bin/spotlab-run] [--out DIR] [--only NAME ...]
                                               [--detect-s 0 5 60]

`--detect-s` runs every scenario once per detection delay d ([policy] detect_s, arch §8.9): d = 0
is the scenario as written; d > 0 runs a copy with `[policy] detect_s = d`, named `<name>@d<d>`.

The adapter half (`sim_*`) reads only the documented run outputs: instances.jsonl,
instance_events.jsonl, summary.json (schemas §6.3, §6.5) and requests / ts_role parquet (§6.7.2).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import config as rconfig
from .model import (CATS, FFRequest, Instance, Simulation, availability, bill, fleet_bill,
                    failure_times, request_fates,
                    detection_window_rids)

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tools/recovery_reference/fixtures"
FF_SCENARIO = "s1_no_evictions"
# Failure-free placement baseline per router (scenarios.py): the rr cases have their own.
FF_BY_ROUTER = {"kv_aware": FF_SCENARIO, "round_robin": "s1rr_no_evictions"}
TOL = 1e-6  # relative, money and seconds

# ---------------------------------------------------------------------------------------------
# Adapter: simulator outputs -> comparable records
# ---------------------------------------------------------------------------------------------


def _jsonl(p: Path):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def sim_instances(run_dir: Path):
    rows = {r["id"]: r for r in _jsonl(run_dir / "instances.jsonl")}
    evs = _jsonl(run_dir / "instance_events.jsonl")
    joins, kw = {}, {}
    for e in evs:
        if e["kind"] == "ready_join":
            joins.setdefault(e["instance"], e["t_s"])
        if e["kind"] == "kill_workers":
            kw.setdefault(e["instance"], e["t_s"])
    return rows, joins, kw, evs


def sim_as_reference_instances(rows, joins, kw, promo_latency):
    """Rebuild reference `Instance`s from simulator rows (for the shared availability integral)."""
    out = []
    for i, r in sorted(rows.items()):
        ready = r["ready_s"] if r["ready_s"] is not None else float("inf")
        inst = Instance(i, r["market"], r["standby"], r["launched_s"], r["running_s"] if r["running_s"] is not None else r["launched_s"],
                        ready, noticed_s=r["noticed_s"], deadline_s=r["deadline_s"], ended_s=r["ended_s"],
                        end_kind=r["end_kind"], promoted_s=r["promoted_s"])
        inst._promotion_latency = promo_latency
        inst.workers_killed_s = kw.get(i)
        # serving start as the simulator logged it (ready_join); standby: join after promotion
        j = joins.get(i)
        if r["standby"]:
            # simulator `promoted_s` is the serving join (promote action + promotion latency),
            # see the recovery-gate review, finding "promoted_s"; the reference adds the latency itself
            if r["promoted_s"] is not None:
                inst.promoted_s = r["promoted_s"] - promo_latency
        else:
            # warm-start instances are ready at t = 0 with no ready_join row (schemas §6.2)
            inst.ready_s = j if j is not None else (r["ready_s"] if r["ready_s"] is not None and r["ready_s"] <= 0 else float("inf"))
            if r["ready_s"] is not None and j is not None and abs(j - r["ready_s"]) > 1e-9:
                inst._join_mismatch = (r["ready_s"], j)
        out.append(inst)
    return out


def sim_requests(run_dir: Path):
    import pyarrow.parquet as pq
    p = run_dir / "requests.parquet"
    if not p.exists():
        return None
    return pq.read_table(p).to_pylist()


def sim_ts_role_replica_s(run_dir: Path, t_warm, t_end):
    import pyarrow.parquet as pq
    p = run_dir / "ts_role.parquet"
    if not p.exists():
        return None
    s = 0.0
    for r in pq.read_table(p, columns=["t_lo", "t_hi", "replicas_serving"]).to_pylist():
        lo, hi = max(r["t_lo"], t_warm), min(r["t_hi"], t_end)
        if hi > lo:
            s += r["replicas_serving"] * (hi - lo)
    return s


# ---------------------------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------------------------


def close(a, b, tol=TOL, abs_tol=1e-9):
    if a is None or b is None:
        return a is b
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return abs(a - b) <= max(abs_tol, tol * max(abs(a), abs(b)))


class Diff:
    def __init__(self):
        self.rows = []  # (scope, field, reference, simulator, ok)

    def add(self, scope, field, ref, sim, ok=None, tol=TOL, abs_tol=1e-9):
        if ok is None:
            ok = close(ref, sim, tol, abs_tol)
        self.rows.append((scope, field, ref, sim, bool(ok)))

    @property
    def mismatches(self):
        return [r for r in self.rows if not r[4]]


def run_sim(binary: Path, toml: Path, out: Path, level="full"):
    if (out / "summary.json").exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(binary), "--outputs", level, str(toml), str(out)]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{r.stderr[-4000:]}")


def ff_requests(ff_dir: Path):
    reqs = sim_requests(ff_dir)
    out = []
    for r in reqs:
        rel = r["release_s"]
        out.append(FFRequest(f'{r["copy"]}/{r["req_id"]}', r["instance"], rel,
                             None if r["first_sched_s"] is None else rel + r["first_sched_s"],
                             None if r["e2e_s"] is None else rel + r["e2e_s"]))
    return out


EPS = 1e-9
FINAL = ("timed_out", "dropped", "rejected")  # a failed attempt may end here instead of a resubmit


def rid_of(r) -> str:
    return f'{r["copy"]}/{r["req_id"]}'


def victim_fates(reqs, insts) -> dict:
    """{rid: fate} of each request's attempt on an initial noticed instance, from its recovery
    marks on that instance only (attempts on later instances do not hide it): `reroute`,
    `recomputed_at_notice` (failed at a positive-lead notice), `recomputed_at_kill` (failed at the
    kill or, deferred, at detection), `in_place` (noticed there and neither)."""
    vict = {i.id: i for i in insts if i.purpose == "initial" and i.noticed_s is not None}
    out = {}
    for r in reqs:
        on = [m for m in r["recovery"] if m.get("instance") in vict]
        if not on:
            continue
        kinds = [m["kind"] for m in on]
        if "reroute" in kinds:
            out[rid_of(r)] = "reroute"
        elif "failed" in kinds:
            f = next(m for m in on if m["kind"] == "failed")
            v = vict[f["instance"]]
            at_notice = v.deadline_s > v.noticed_s and abs(f["t_s"] - v.noticed_s) <= EPS
            out[rid_of(r)] = "recomputed_at_notice" if at_notice else "recomputed_at_kill"
        elif "noticed" in kinds:
            out[rid_of(r)] = "in_place"
    return out


def attempt_invariants(d: Diff, reqs, insts) -> dict:
    """Exact per-attempt rules, whatever the router and however approximate the fate prediction
    (arch §8.2, §8.9). Every `failed` mark is on a reference instance, while it serves (not before
    its serving start), at one of its loss times: the kill, the detection of a deferred kill, the
    notice or the workers' kill (replay); an attempt fails at most once (a second failure needs a
    resubmit in between); and every failure is followed by a resubmit or ends the request with a
    final non-completed status (timed out, dropped, rejected)."""
    by_id = {i.id: i for i in insts}
    bad = {"unknown": [], "time": [], "before_serving": [], "twice": [], "unresolved": []}
    n_fail = 0
    for r in reqs:
        rid = rid_of(r)
        failed = False
        for m in r["recovery"]:
            k = m["kind"]
            if k == "resubmit":
                failed = False
                continue
            if k != "failed":
                continue
            n_fail += 1
            if failed:
                bad["twice"].append(rid)
            failed = True
            v = by_id.get(m.get("instance"))
            if v is None:
                bad["unknown"].append(rid)
                continue
            t = m["t_s"]
            ok_t = [x for x in (v.ended_s, v.detected_s, v.noticed_s, v.workers_killed_s) if x is not None]
            if not any(abs(t - x) <= EPS for x in ok_t):
                bad["time"].append(rid)
            start = v.serving_from
            if start is None or t < start - EPS:
                bad["before_serving"].append(rid)
        if failed and r["status"] not in FINAL:
            bad["unresolved"].append(rid)
    d.add("attempts", "failures on an unknown instance", [], bad["unknown"][:5], ok=not bad["unknown"])
    d.add("attempts", "failures not at a kill / detection / notice of their instance", [],
          bad["time"][:5], ok=not bad["time"])
    d.add("attempts", "failures before their instance serves", [], bad["before_serving"][:5],
          ok=not bad["before_serving"])
    d.add("attempts", "attempts failing twice (no resubmit between)", [], bad["twice"][:5], ok=not bad["twice"])
    d.add("attempts", "failures without a resubmit or a final status", [], bad["unresolved"][:5],
          ok=not bad["unresolved"])
    return {"failed_marks": n_fail, **{k: len(v) for k, v in bad.items()}}


def detection_totals(d: Diff, reqs, evs, summ) -> None:
    """Exact detection counters under every router (arch §8.9): each `detect` row's
    failed_at_kill / failed_at_detect equal the failed marks on that instance at its kill / its
    detection; summary.failed_at_detect is their sum; and every request routed to a dead replica
    fails at its detection (routed_to_dead == failed_at_detect) unless it ended (timed out,
    dropped) while parked, which can only lower failed_at_detect by that many."""
    rows = [e for e in evs if e["kind"] == "detect"]
    marks = [(m["instance"], m["t_s"]) for r in reqs for m in r["recovery"] if m["kind"] == "failed"]
    tot_det = tot_routed = 0
    for e in rows:
        i, td, tk = e["instance"], e["t_s"], e["details"]["kill_s"]
        n_k = sum(1 for j, t in marks if j == i and abs(t - tk) <= EPS)
        n_d = sum(1 for j, t in marks if j == i and abs(t - td) <= EPS)
        d.add(f"inst {i}", "detect.failed_at_kill == failed marks at the kill",
              e["details"]["failed_at_kill"], n_k, ok=e["details"]["failed_at_kill"] == n_k)
        d.add(f"inst {i}", "detect.failed_at_detect == failed marks at detection",
              e["details"]["failed_at_detect"], n_d, ok=e["details"]["failed_at_detect"] == n_d)
        tot_det += n_d
        tot_routed += e["details"]["routed_to_dead"]
    sd = summ.get("detection") or {}
    if not rows and not sd:
        return
    d.add("detection", "summary.failed_at_detect == failed marks at detection", tot_det,
          sd.get("failed_at_detect"), ok=sd.get("failed_at_detect") == tot_det)
    d.add("detection", "summary.routed_to_dead == detect rows", tot_routed, sd.get("routed_to_dead"),
          ok=sd.get("routed_to_dead") == tot_routed)
    wins = [(e["details"]["kill_s"], e["t_s"]) for e in rows]
    exits = sum(1 for r in reqs if r["status"] in FINAL and r["final_s"] is not None
                and any(a - EPS <= r["final_s"] < b + EPS for a, b in wins))
    gap = (sd.get("routed_to_dead") or 0) - (sd.get("failed_at_detect") or 0)
    d.add("detection", "routed_to_dead - failed_at_detect (requests ending while parked)",
          f"0..{exits}" if exits else 0, gap, ok=0 <= gap <= exits)


def sim_realized_victims(evs):
    """[(event_id, t_notice, lead, [victim ids])] from the simulator's notice rows."""
    by = {}
    for e in evs:
        if e["kind"] == "notice":
            k = (e["t_s"], e["event_id"])
            by.setdefault(k, [e["details"]["lead_s"], []])[1].append(e["instance"])
    return [(eid, t, lead, sorted(v)) for (t, eid), (lead, v) in sorted(by.items())]


def slice_request_checks(d: Diff, reqs, ref, policy):
    """Rule checks for runs whose request placement the reference cannot predict (trace slices):
    every failure happens on a reference victim at its kill (drain) or notice (replay), and every
    failed attempt of a counted request is replayed."""
    by_id = {i.id: i for i in ref.insts}
    n_fail = n_bad = n_resub = n_reroute = 0
    for r in reqs:
        for m in r["recovery"]:
            if m["kind"] == "resubmit":
                n_resub += 1
            if m["kind"] == "reroute":
                n_reroute += 1
            if m["kind"] != "failed":
                continue
            n_fail += 1
            v = by_id.get(m["instance"])
            want = None if v is None else (v.noticed_s if policy.name == "replay" else v.ended_s)
            if want is None or abs(m["t_s"] - want) > 1e-9:
                n_bad += 1
    d.add("requests", "failures not at a reference victim's notice/kill", 0, n_bad, ok=n_bad == 0)
    attempt_invariants(d, reqs, ref.insts)
    # re-routed (queued at the notice) requests are resubmitted too
    d.add("requests", "failed + rerouted == resubmissions", n_fail + n_reroute, n_resub,
          ok=n_fail + n_reroute == n_resub)
    n_not_done = sum(1 for r in reqs if r["counted"] and r["status"] != "completed")
    d.add("requests", "counted requests not completed (info)", 0, n_not_done, ok=True)
    from collections import Counter
    return {"failed_attempts": n_fail, "resubmits": n_resub,
            "requests_failed_once_or_more": sum(1 for r in reqs if any(m["kind"] == "failed" for m in r["recovery"])),
            "recovery_paths": dict(Counter(r["recovery_path"] for r in reqs if r["recovery_path"])),
            "reroutes": sum(1 for r in reqs for m in r["recovery"] if m["kind"] == "reroute"),
            "counted_not_completed": n_not_done,
            "status": dict(Counter(r["status"] for r in reqs))}


def detect_variant(toml: Path, d: float, out_dir: Path) -> Path:
    """A copy of scenario `toml` with `[policy] detect_s = d` (arch §8.9)."""
    text = toml.read_text()
    line = f"detect_s = {float(d)!r}\n"
    if "\n[policy]\n" in text:
        text = text.replace("\n[policy]\n", "\n[policy]\n" + line, 1)
    else:
        text = text.rstrip("\n") + "\n\n[policy]\n" + line
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{toml.stem}@d{d:g}.toml"
    p.write_text(text)
    return p


def detection_checks(d: Diff, sc, ref, summ, evs, reqs, ff):
    """Detection delay (arch §8.9): detection times, summary counters and the failed-request sets
    at the kill and at detection, against the reference's prediction from the failure-free run."""
    dly = sc.policy.detect_s
    det_rows = {}
    for e in evs:
        if e["kind"] == "detect":
            det_rows.setdefault(e["instance"], e)
    if dly == 0:
        d.add("detection", "no detect rows at d = 0", 0, len(det_rows), ok=not det_rows)
        d.add("detection", "no summary.detection at d = 0", None, summ.get("detection"),
              ok="detection" not in summ)
        return
    deferred = [i for i in ref.insts if i.detected_s is not None]
    for i in deferred:
        row = det_rows.get(i.id)
        d.add(f"inst {i.id}", "detected_s", i.detected_s, None if row is None else row["t_s"])
        if row is not None:
            d.add(f"inst {i.id}", "detect.kill_s", i.ended_s, row["details"]["kill_s"])
    extra = sorted(set(det_rows) - {i.id for i in deferred})
    d.add("detection", "detect rows without a reference deferred kill", [], extra, ok=not extra)
    sd = summ.get("detection") or {}
    d.add("detection", "summary.deferred_kills", len(deferred), sd.get("deferred_kills"),
          ok=sd.get("deferred_kills") == len(deferred))
    d.add("detection", "summary.detect_s", dly, sd.get("detect_s"))
    if ff is None or reqs is None:
        return
    rr = sc.router == "round_robin"
    pred = failure_times(ff, ref.insts, sc.policy, sc.router)
    victims = {i.id: i for i in deferred if i.purpose == "initial"}
    got = {}
    for r in reqs:
        f = next((m for m in r["recovery"] if m["kind"] == "failed"), None)
        if f is not None and f["instance"] in victims:
            got[f'{r["copy"]}/{r["req_id"]}'] = (f["t_s"], f["instance"])
    for v in victims.values():
        tk, td = v.ended_s, v.detected_s
        # by victim, not by time alone: simultaneous kills share t_k
        ref_kill = sorted(k for k, (t, _, i) in pred.items() if i == v.id and t == tk)
        sim_kill = sorted(k for k, (t, i) in got.items() if i == v.id and abs(t - tk) <= 1e-9)
        d.add(f"inst {v.id}", "failed at kill (set)", len(ref_kill), len(sim_kill), ok=ref_kill == sim_kill)
        sim_det = sorted(k for k, (t, i) in got.items() if i == v.id and abs(t - td) <= 1e-9)
        other = sorted(k for k, (t, i) in got.items()
                       if i == v.id and abs(t - tk) > 1e-9 and abs(t - td) > 1e-9)
        d.add(f"inst {v.id}", "failures neither at kill nor at detection", [], other, ok=not other)
        if rr:
            ref_det = sorted(k for k, (t, _, i) in pred.items() if i == v.id and t == td)
            d.add(f"inst {v.id}", "failed at detection (set, round robin)", len(ref_det), len(sim_det),
                  ok=ref_det == sim_det)
    if rr:
        n_win = sum(1 for t, _, i in pred.values() if i in victims and t == victims[i].detected_s)
        d.add("detection", "summary.routed_to_dead (round robin)", n_win, sd.get("routed_to_dead"),
              ok=sd.get("routed_to_dead") == n_win)
        d.add("detection", "summary.failed_at_detect (round robin)", n_win, sd.get("failed_at_detect"),
              ok=sd.get("failed_at_detect") == n_win)
    detection_totals(d, reqs, evs, summ)


def compare(name: str, sim_dir: Path, ff: list | None, toml: Path | None = None) -> tuple:
    rows, joins, kw, evs = sim_instances(sim_dir)
    is_trace = name.startswith("slice_")
    sc = rconfig.load(toml or FIX / f"{name}.toml", ROOT, sim_realized_victims(evs))
    if isinstance(ff, dict):
        ff = ff.get(sc.router)
    ref = Simulation(sc).run()
    d = Diff()
    if is_trace:
        d.add("victims", "realized victims not exposed under the reference rule", [], ref.not_exposed,
              ok=not ref.not_exposed)
    summ = json.loads((sim_dir / "summary.json").read_text())

    # ---- instance set and lifecycle ----
    d.add("fleet", "n_instances", len(ref.insts), len(rows), ok=len(ref.insts) == len(rows))
    for ri in ref.insts:
        s = rows.get(ri.id)
        sc_ = f"inst {ri.id}"
        if s is None:
            d.add(sc_, "exists", True, False, ok=False)
            continue
        d.add(sc_, "market", ri.market, s["market"], ok=ri.market == s["market"])
        d.add(sc_, "standby", ri.standby, s["standby"], ok=ri.standby == s["standby"])
        for f_ref, f_sim in (("launched_s", "launched_s"), ("running_s", "running_s"),
                             ("ready_s", "ready_s"), ("promoted_s", "promoted_s"),
                             ("noticed_s", "noticed_s"), ("deadline_s", "deadline_s"),
                             ("ended_s", "ended_s")):
            rv = getattr(ri, f_ref)
            sv = s[f_sim]
            if f_ref == "ready_s" and not ri.standby and (
                    (ri.ended_s is not None and ri.ready_s >= ri.ended_s)
                    or (ri.noticed_s is not None and ri.noticed_s <= ri.ready_s)):
                rv = None  # never ready: killed or noticed during startup (finding D2)
            if f_ref == "promoted_s" and rv is not None:
                # simulator `promoted_s` is the serving join: promote action + promotion latency
                # (recovery-gate review, finding "promoted_s"; see sim_as_reference_instances)
                rv += ri._promotion_latency
            d.add(sc_, f_ref, rv, sv)
        d.add(sc_, "end_kind", ri.end_kind, s["end_kind"], ok=ri.end_kind == s["end_kind"])
        if ri.cause_instance is not None or s.get("cause_instance") is not None:
            d.add(sc_, "cause_instance", ri.cause_instance, s.get("cause_instance"))
        if not ri.standby and ri.id in joins:
            d.add(sc_, "ready_join_t", ri.ready_s, joins[ri.id])
        if ri.workers_killed_s is not None or ri.id in kw:
            d.add(sc_, "kill_workers_t", ri.workers_killed_s, kw.get(ri.id))
        rb = bill(ri, sc.terms, sc.t_warm, sc.t_end)
        for c in CATS + ("refunded", "total"):
            d.add(sc_, f"bill.{c}", rb[c], s["bill"][c])

    # ---- fleet bill ----
    fb = fleet_bill(ref.insts, sc.terms, sc.t_warm, sc.t_end)
    for c in CATS + ("refunded", "transfer", "total"):
        d.add("summary", f"bill.{c}", fb[c], summ["bill"][c])

    # ---- availability ----
    f = sc.fleet
    sim_insts = sim_as_reference_instances(rows, joins, kw, sc.startup.promotion_latency_s)
    av = {}
    for healthy in (False, True):
        tag = "healthy" if healthy else "serving"
        a_ref = availability(ref.insts, f.k, f.replicas, sc.t_warm, sc.t_end, healthy)
        a_sim = availability(sim_insts, f.k, f.replicas, sc.t_warm, sc.t_end, healthy)
        av[tag] = (a_ref, a_sim)
        for key in ("replica_s", "degraded_s", "down_s"):
            d.add("availability", f"{tag}.{key}", a_ref[key], a_sim[key])
    ts = sim_ts_role_replica_s(sim_dir, sc.t_warm, sc.t_end)
    if ts is not None:
        # 1 s grid gauge. A drained replica retires once empty (before the kill), so the
        # simulator's replicas_serving lies between the healthy and the serving integrals.
        n_tr = sum(1 for e in evs if e["kind"] in ("kill", "ready_join", "kill_workers", "promote", "notice"))
        slack = f.k * (n_tr + 1) * 1.0
        lo, hi = av["healthy"][0]["replica_s"], av["serving"][0]["replica_s"]
        d.add("availability", "replica_s healthy<=ts_role<=serving (1 s grid)", f"[{lo:.2f}, {hi:.2f}]", ts,
              ok=lo - slack <= ts <= hi + slack)

    # ---- request fates ----
    fates_out = None
    reqs = sim_requests(sim_dir)
    if is_trace and reqs is not None:
        fates_out = slice_request_checks(d, reqs, ref, sc.policy)
    elif ff is not None and reqs is not None:
        pred = request_fates(ff, ref.insts, sc.policy, sc.router)
        # Fates of the attempts on initial noticed instances, from their marks there only: a
        # later attempt on a replacement (outside the reference, e.g. s8 at d = 60) does not hide
        # them; its own failures are held to the exact rules of attempt_invariants.
        got = victim_fates(reqs, ref.insts)
        keys = sorted(set(pred) | set(got))
        n_mis = n_approx_mis = 0
        mis = []
        # Load-aware routers: which requests released in a detection window reach the dead
        # replica is not predictable, so their fates are approx (timing / replica only: the
        # attempt rules below still apply to them).
        window = (detection_window_rids(ff, ref.insts, sc.policy)
                  if sc.router != "round_robin" else set())
        approx = window | {k for k, x in pred.items() if x[1]}
        for k in keys:
            p = pred.get(k, (None, False))
            g = got.get(k)
            if p[0] != g:
                if k in approx:
                    n_approx_mis += 1
                else:
                    n_mis += 1
                mis.append((k, p[0], k in approx, g))
        # Count rows over the exact predictions; the approx ones are counted above.
        cnt = lambda m, v: sum(1 for k, x in m.items()
                               if k not in approx and (x[0] if isinstance(x, tuple) else x) == v)
        for kind in ("reroute", "in_place", "recomputed_at_notice", "recomputed_at_kill"):
            d.add("requests", f"n_{kind}", cnt(pred, kind), cnt(got, kind),
                  ok=cnt(pred, kind) == cnt(got, kind))
        initial = {i.id for i in ref.insts if i.purpose == "initial"}
        n_init_fail = sum(1 for r in reqs if rid_of(r) not in approx for m in r["recovery"]
                          if m["kind"] == "failed" and m.get("instance") in initial)
        n_pred_fail = sum(1 for k, x in pred.items() if k not in approx and x[0].startswith("recomputed"))
        d.add("requests", "failed attempts on initial instances (exact predictions)", n_pred_fail,
              n_init_fail, ok=n_pred_fail == n_init_fail)
        d.add("requests", "requests with an approx fate (info)", len(approx), len(approx), ok=True)
        d.add("requests", "exact request-fate mismatches", 0, n_mis, ok=n_mis == 0)
        inv = attempt_invariants(d, reqs, ref.insts)
        n_not_done = sum(1 for r in reqs if r["counted"] and r["status"] != "completed")
        d.add("requests", "counted requests not completed", 0, n_not_done, ok=n_not_done == 0)
        fates_out = {"n_exact_mismatch": n_mis, "n_approx_mismatch": n_approx_mis, "mismatches": mis[:50],
                     "attempts": inv}
    if not is_trace:
        detection_checks(d, sc, ref, summ, evs, reqs, ff)
    return sc, ref, d, fates_out


def fmt(x):
    if x is None:
        return "null"
    if isinstance(x, float):
        return f"{x:.6g}"
    return str(x)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(ROOT / "bin/spotlab-run"))
    ap.add_argument("--out", default=str(ROOT / "target-sim/recovery-gate"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--json", help="write the full comparison here")
    ap.add_argument("--slices", action="store_true", help="also the real-trace slices (need data/)")
    ap.add_argument("--detect-s", nargs="*", type=float, default=[0.0],
                    help="detection delays d ([policy] detect_s) to run every scenario with")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if not (FIX / "rg.jsonl").exists():  # generated (not committed): scenarios.workload
        from .scenarios import workload
        workload(FIX)
    names = sorted(p.stem for p in FIX.glob("s*.toml") if not p.stem.startswith("slice_"))
    if a.slices:
        names += sorted(p.stem for p in FIX.glob("slice_*.toml"))
    if a.only:
        names = [n for n in names if n in a.only]
    ff = {}
    for router, base in FF_BY_ROUTER.items():
        run_sim(Path(a.bin), FIX / f"{base}.toml", out / base)
        ff[router] = ff_requests(out / base)
    report = {}
    worst = 0
    jobs = []
    for dly in a.detect_s:
        for n in names:
            if dly == 0:
                jobs.append((n, FIX / f"{n}.toml"))
            elif not n.startswith("slice_"):
                jobs.append((f"{n}@d{dly:g}", detect_variant(FIX / f"{n}.toml", dly, out / "variants")))
    for n, toml in jobs:
        run_sim(Path(a.bin), toml, out / n)
        sc, ref, d, fates = compare(n, out / n, ff, toml)
        mm = d.mismatches
        worst = max(worst, len(mm))
        print(f"== {n}: {len(d.rows)} fields, {len(mm)} mismatches")
        for scope, field, r, s, ok in mm:
            print(f"   MISMATCH {scope:14} {field:42} ref={fmt(r):>14} sim={fmt(s):>14}")
        if fates and "failed_attempts" in fates:
            print(f"   requests: {fates}")
        elif fates:
            print(f"   request fates: exact mismatches {fates['n_exact_mismatch']}, "
                  f"approx (drain, FF-completion > deadline) mismatches {fates['n_approx_mismatch']}")
        report[n] = {"rows": d.rows, "fates": fates,
                     "ref_instances": [{k: v for k, v in vars(i).items() if not k.startswith("_")} for i in ref.insts]}
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1, default=str))
    # Any mismatch row (including exact request-fate mismatches) fails the check.
    return 1 if worst else 0


if __name__ == "__main__":
    sys.exit(main())
