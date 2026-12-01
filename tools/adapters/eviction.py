"""Eviction-trace adapters -> `env.pool_events.v2` JSONL + `<name>.meta.json`.

See arch.md §12.2 (conversion semantics) and docs/schemas.md §2.1 (format).

Sub-commands:

* ``skypilot``  -- SkyPilot spot-traces (5-min node counts, target fleet m_target).
* ``spotserve`` -- SpotServe availability series (add/remove CSV) -> ``cap_to`` events.

SkyPilot conversion
-------------------
Tick i (i >= 1) closes bin (t_{i-1}, t_i] with t_i = i * gap.  The net drop is
d_i = max(0, m_{i-1} - m_i).  Drops are taken as **kill times** inside the bin:

* ``--binning indep``:  d_i events, event j at t_{i-1} + u_{i,j} * gap.
* ``--binning cluster``: one event at t_{i-1} + u_{i,0} * gap (same time as the
  first indep event, so the two files are coupled).

u_{i,j} = keyed_uniform(seed, ["trace_jitter", source_pool, U(i), U(j)]).

Severity: R1 (count) -> {"kind": "count", value: 1 (indep) or d_i (cluster)};
R2 (fraction) -> {"kind": "fraction", value: 1/m_target (indep) or d_i/m_target}.

``t_s`` is the reclaim epoch: t_s = t_kill - nominal_lead_s (default 120 s),
clamped at 0 (counted in meta ``clamped``).

Unavailability: ``--unavailability none`` (default) writes ``unavailable_s = null``.
``below_target`` attaches to every event of a drop bin the time from its kill
until the count first recovers to the pre-drop level (to trace end if never).
See data/env/README.md for why ``none`` is the default.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tools.common.keyhash import keyed_uniform  # noqa: E402

SCHEMA = "env.pool_events.v2"
DAY = 86400.0


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: str, rows: Sequence[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def write_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=False)
        f.write("\n")


def meta_path_for(jsonl_path: str) -> str:
    base = jsonl_path
    for ext in (".jsonl.zst", ".jsonl"):
        if base.endswith(ext):
            base = base[: -len(ext)]
            break
    return base + ".meta.json"


# --------------------------------------------------------------------------------------
# SkyPilot
# --------------------------------------------------------------------------------------

@dataclass
class SkyPilotTrace:
    counts: List[int]
    gap_s: float
    m_target: int

    @property
    def duration_s(self) -> float:
        # ticks 0..n-1 sample the count; the trace spans n-1 full bins.
        return (len(self.counts) - 1) * self.gap_s

    def drops(self) -> List[int]:
        c = self.counts
        return [0] + [max(0, c[i - 1] - c[i]) for i in range(1, len(c))]

    def live_node_seconds(self) -> float:
        # left-endpoint (count at bin start) exposure, consistent with the fit
        return sum(self.counts[:-1]) * self.gap_s


def load_skypilot(path: str, m_target: Optional[int] = None) -> SkyPilotTrace:
    with open(path) as f:
        obj = json.load(f)
    counts = [int(x) for x in obj["data"]]
    gap = float(obj["metadata"]["gap_seconds"])
    mt = m_target if m_target is not None else max(counts)
    return SkyPilotTrace(counts, gap, mt)


def recovery_times(trace: SkyPilotTrace) -> Dict[int, float]:
    """For each drop bin i: time t_k (first tick k >= i with count >= m_{i-1}).

    Returns tick time of recovery, or trace end if never recovered.
    """
    c = trace.counts
    out = {}
    for i in range(1, len(c)):
        if c[i] < c[i - 1]:
            k = i
            while k < len(c) and c[k] < c[i - 1]:
                k += 1
            out[i] = min(k, len(c) - 1) * trace.gap_s
    return out


def convert_skypilot(
    trace: SkyPilotTrace,
    *,
    source_pool: str,
    sim_pool: str,
    semantics: str,
    binning: str,
    seed: int,
    nominal_lead_s: float = 120.0,
    unavailability: str = "none",
) -> (List[dict], dict):
    if semantics not in ("R1", "R2"):
        raise ValueError("semantics must be R1 or R2")
    if binning not in ("indep", "cluster"):
        raise ValueError("binning must be indep or cluster")
    if unavailability not in ("none", "below_target"):
        raise ValueError("unavailability must be none or below_target")
    gap = trace.gap_s
    rec = recovery_times(trace) if unavailability == "below_target" else {}
    raw = []  # (t_kill, i, j, severity_value, unavailable_s)
    for i, d in enumerate(trace.drops()):
        if d <= 0:
            continue
        t0 = (i - 1) * gap
        n_ev = d if binning == "indep" else 1
        for j in range(n_ev):
            u = keyed_uniform(seed, ["trace_jitter", source_pool, i, j])
            t_kill = t0 + u * gap
            if semantics == "R1":
                sev = {"kind": "count", "value": 1 if binning == "indep" else d}
            else:
                k = 1 if binning == "indep" else d
                sev = {"kind": "fraction", "value": k / trace.m_target}
            unav = None
            if unavailability == "below_target":
                unav = max(0.0, rec[i] - t_kill)
            raw.append((t_kill, i, j, sev, unav))
    raw.sort(key=lambda r: (r[0], r[1], r[2]))
    events = []
    clamped = 0
    for n, (t_kill, i, j, sev, unav) in enumerate(raw):
        t_s = t_kill - nominal_lead_s
        if t_s < 0:
            t_s = 0.0
            clamped += 1
        events.append({
            "event_id": n,
            "t_s": round(t_s, 6),
            "pool": sim_pool,
            "severity": sev,
            "unavailable_s": None if unav is None else round(unav, 6),
            "shock_id": None,
        })
    meta = {
        "schema": SCHEMA,
        "time_shift_s": nominal_lead_s,
        "conversion": {"semantics": semantics, "binning": binning, "m_target": trace.m_target},
        "pool_map": {source_pool: sim_pool},
        "capacity_scale": None,
        "duration_s": trace.duration_s,
        "clamped": clamped,
        "n_events": len(events),
        "jitter_seed": seed,
        "jitter_key": '["trace_jitter", <source_pool>, U(tick), U(j)]',
        "unavailability": unavailability,
        "unavailable_s_measured_from": ("t_kill = t_s + time_shift_s (window ends at the tick where "
                                        "the count first regains its pre-drop level)"
                                        if unavailability == "below_target" else None),
        "trace_stats": {
            "ticks": len(trace.counts),
            "gap_s": gap,
            "total_drop_nodes": sum(trace.drops()),
            "drop_bins": sum(1 for d in trace.drops() if d > 0),
            "live_node_days": trace.live_node_seconds() / DAY,
            "frac_ticks_at_zero": sum(1 for c in trace.counts if c == 0) / len(trace.counts),
            "net_loss_rate_per_live_node_day": sum(trace.drops()) / (trace.live_node_seconds() / DAY),
        },
    }
    return events, meta


# --------------------------------------------------------------------------------------
# SpotServe
# --------------------------------------------------------------------------------------

def load_spotserve(path: str) -> List[tuple]:
    """Returns [(t_ms, capacity_after)] at each distinct timestamp, in file order."""
    series = []
    cur = set()
    last_t = None
    with open(path) as f:
        for row in csv.reader(f):
            if not row:
                continue
            t, op, node = int(row[0]), row[1].strip(), row[2].strip()
            if last_t is not None and t != last_t:
                series.append((last_t, len(cur)))
            if op == "add":
                cur.add(node)
            elif op == "remove":
                cur.discard(node)
            else:
                raise ValueError(f"unknown op {op}")
            last_t = t
    if last_t is not None:
        series.append((last_t, len(cur)))
    return series


def convert_spotserve(
    series: List[tuple],
    *,
    source_pool: str,
    sim_pool: str,
    n_ours: Optional[int],
    nominal_lead_s: float = 120.0,
    skip_initial_ramp: bool = True,
) -> (List[dict], dict):
    max_a = max(a for _, a in series)
    n_ours = n_ours if n_ours is not None else max_a
    s = n_ours / max_a
    origin_ms = 0
    initial_capacity = 0
    body = series
    if skip_initial_ramp:
        # origin = last change of the initial monotone ramp-up (before the first decrease)
        k = 0
        while k + 1 < len(series) and series[k + 1][1] >= series[k][1]:
            k += 1
        origin_ms = series[k][0]
        initial_capacity = series[k][1]
        body = series[k + 1:]
    events = []
    clamped = 0
    prev = initial_capacity
    for t_ms, a in body:
        if a == prev:
            continue
        t_kill = (t_ms - origin_ms) / 1000.0
        t_s = t_kill - nominal_lead_s
        if t_s < 0:
            t_s = 0.0
            clamped += 1
        events.append({
            "event_id": len(events),
            "t_s": t_s,
            "pool": sim_pool,
            "severity": {"kind": "cap_to", "value": int(math.floor(s * a + 1e-9))},
            "unavailable_s": None,
            "shock_id": None,
        })
        prev = a
    duration_s = (series[-1][0] - origin_ms) / 1000.0
    n_dec = sum(1 for e0, e1 in zip([initial_capacity] + [e["severity"]["value"] for e in events],
                                     [e["severity"]["value"] for e in events]) if e1 < e0)
    meta = {
        "schema": SCHEMA,
        "time_shift_s": nominal_lead_s,
        "conversion": {"semantics": "cap", "binning": "indep", "m_target": max_a},
        "pool_map": {source_pool: sim_pool},
        "capacity_scale": s,
        "capacity_rounding": "floor(s*A + 1e-9)",
        "initial_capacity": int(math.floor(s * initial_capacity + 1e-9)),
        "origin_trace_ms": origin_ms,
        "skip_initial_ramp": skip_initial_ramp,
        "duration_s": duration_s,
        "clamped": clamped,
        "n_events": len(events),
        "n_decrease_events": n_dec,
        "trace_stats": {
            "distinct_timestamps": len(series),
            "max_capacity": max_a,
            "min_capacity_after_origin": min(a for _, a in body) if body else initial_capacity,
            "span_h": (series[-1][0] - series[0][0]) / 3.6e6,
            "time_compressed": "no (paper: 'a real 12-hour availability trace'; span "
                               "0.13-10.77 h at 1-min resolution); see data/env/README.md",
        },
    }
    return events, meta


# --------------------------------------------------------------------------------------
# realized hazard for a reference fleet (uses tools.env.stats)
# --------------------------------------------------------------------------------------

def attach_reference_hazard(events: List[dict], meta: dict, seed: int, fleets=(4, 16)) -> None:
    from tools.env import stats

    if meta["conversion"]["semantics"] == "cap":
        return
    res = {}
    for n in fleets:
        r = stats.reference_fleet_stats(events, n, meta["duration_s"], seed=seed)
        res[str(n)] = {
            "hazard_per_instance_day": r["hazard_per_instance_day"],
            "B_120s": r["B"],
            "fano_1h": r["fano"],
        }
    nref = str(meta["conversion"]["m_target"])
    meta["realized_hazard_per_instance_day"] = res[nref]["hazard_per_instance_day"]
    meta["reference_fleet"] = {
        "n": int(nref),
        "assumption": "always-full fleet, instant replacement, all slots exposed at every "
                      "event; fraction hits use the schema victim key with key_ns "
                      "'active:aggregated' and slots 0..n-1",
        "by_fleet_size": res,
    }


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("skypilot")
    sp.add_argument("input")
    sp.add_argument("--zone", required=True, help="trace zone, e.g. us-east-1f")
    sp.add_argument("--instance-type", default="p3.2xlarge")
    sp.add_argument("--pool", default=None, help="simulated pool (default <type>|<zone>|spot)")
    sp.add_argument("--semantics", choices=["R1", "R2"], required=True)
    sp.add_argument("--binning", choices=["indep", "cluster"], required=True)
    sp.add_argument("--m-target", type=int, default=4)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--nominal-lead-s", type=float, default=120.0)
    sp.add_argument("--unavailability", choices=["none", "below_target"], default="none")
    sp.add_argument("--out", required=True, help="output .jsonl path")

    ss = sub.add_parser("spotserve")
    ss.add_argument("input")
    ss.add_argument("--pool", default="g4dn.12xlarge|us-east-1a|spot",
                    help="simulated pool (trace zone is unknown; default is a placeholder)")
    ss.add_argument("--n-ours", type=int, default=None, help="our fleet size N_ours (default max A)")
    ss.add_argument("--nominal-lead-s", type=float, default=120.0)
    ss.add_argument("--keep-initial-ramp", action="store_true")
    ss.add_argument("--out", required=True)

    a = ap.parse_args(argv)
    if a.cmd == "skypilot":
        tr = load_skypilot(a.input, a.m_target)
        source_pool = f"skypilot:{a.instance_type}|{a.zone}"
        pool = a.pool or f"{a.instance_type}|{a.zone}|spot"
        events, meta = convert_skypilot(
            tr, source_pool=source_pool, sim_pool=pool, semantics=a.semantics,
            binning=a.binning, seed=a.seed, nominal_lead_s=a.nominal_lead_s,
            unavailability=a.unavailability)
        meta["source"] = {"dataset": "skypilot-org/spot-traces preemption/4-node/aws-08-03-2023",
                          "file": os.path.basename(a.input), "sha256": sha256_file(a.input)}
        attach_reference_hazard(events, meta, seed=a.seed)
    else:
        series = load_spotserve(a.input)
        events, meta = convert_spotserve(
            series, source_pool="spotserve:g4dn.12xlarge", sim_pool=a.pool, n_ours=a.n_ours,
            nominal_lead_s=a.nominal_lead_s, skip_initial_ramp=not a.keep_initial_ramp)
        meta["source"] = {"dataset": "SpotServe elastic-switch/trace/trace_full/g4dn.csv",
                          "file": os.path.basename(a.input), "sha256": sha256_file(a.input)}
    write_jsonl(a.out, events)
    write_json(meta_path_for(a.out), meta)
    print(f"{a.out}: {len(events)} events")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
