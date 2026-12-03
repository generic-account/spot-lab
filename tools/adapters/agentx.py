#!/usr/bin/env python3
"""AgentX (SemiAnalysis Weka corpus) -> SpotLab ``workload.session.v2``.

docs/schemas.md §1.1 and §1.3; arch.md §5.1 and §12.1.

Dependency inference ``aisim-agentx-v1`` reimplements AISim's Weka lowering
with ``client: agentx`` (``crates/core/src/replay/loadgen/weka.rs``,
``lower_trace`` and helpers) and maps its dependency edges onto the session
form:

* AISim ``Completion`` edge (delay d)  -> ``preds`` entry ``{id, gap_s: d}``
* AISim ``Dispatch`` edge (delay d)    -> ``anchor`` ``{id, offset_s: d}``

AISim releases a request at ``max over edges (trigger time + delay)`` and only
the play root at its recorded offset, which is exactly the §1.3 release rule.
Where §1.3 prose and AISim's code differ, the code is followed; the
differences are listed in ``SCHEMA_NOTES`` and in the meta sidecar.

Policies, in order: AISim lowering on the full source session (drops
subagents that no main turn precedes) -> model policy -> idle-gap policy ->
context policy (per output session, i.e. per split part).

Memory: one source session is held at a time (the largest line is ~148 MB).
"""
from __future__ import annotations

import argparse
import bisect
import dataclasses
import hashlib
import math
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import orjson

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.paths import data_root

JOIN_EPS = 1e-6  # weka.rs JOIN_EPSILON_SECONDS
SEAM_MAX_GAP_S = 3600.0  # weka.rs SEAM_MAX_GAP_SECONDS
SEAM_MIN_OVERLAP = 0.5  # weka.rs SEAM_MIN_OVERLAP_RATIO
BLOCK_SIZE = 64

DEFAULT_INPUT = str(data_root() / "data/raw/review/agentx/traces.jsonl")
SOURCE = "agentx"
HF_REPO = "semianalysisai/cc-traces-weka-062126"
HF_SHA = "23f152f6f0f9399a85901b89a6458def0ef16729"

SCHEMA_NOTES = [
    "(c) negative recorded gap: AISim clamps the Sequence edge delay to 0 "
    "(seconds_to_milliseconds = max(0, x)) and keeps a Completion trigger; it does not "
    "switch to a dispatch anchor. The adapter follows AISim: gap_s = max(0, gap).",
    "(b) group start: AISim's group start is the earliest subagent *marker* t (or a "
    "flattened chain's first request t), and the overlap test is "
    "api_time > 0 and group.start < t(S) + api_time(S). Non-overlapping: gap_s = "
    "t(first request of child stream) - group.start. Overlapping: anchor S with "
    "offset_s = max(0, t(child first) - t(S)).",
    "(a) AISim also runs chain detection inside each subagent: a subagent can lower to "
    "several streams (threads 'sub:<agent_id>' and 'sub:<agent_id>:chain:<k>'), each "
    "spawned and joined like a child of the group.",
    "extra edges: AISim installs ReplayBarrier Completion edges (delay 0) between streams of "
    "one scope (main + flattened chains share a scope; each subagent is its own scope): a "
    "request waits for the latest request of every other same-scope stream that started "
    "before it and ended (recorded) before its start. These appear as preds with gap_s 0.",
    "(d) join: a join edge is added only when the join turn is listed after the spawn turn "
    "in the main stream; requests use the AISim preamble rule (an unrelated first request "
    "is merged into main).",
    "nested timestamps: published AgentX uses absolute nested times (verified: no inner "
    "request precedes its marker); canonical t = max(inner t, marker t).",
]


# --------------------------------------------------------------------------- data


@dataclasses.dataclass(eq=False)
class Req:
    sid: str  # AISim source id: outer:<i> or outer:<o>:inner:<j>
    order: int  # AISim source_order (outer index, or inner index within a subagent)
    file_order: Tuple[int, int]  # (outer, inner or -1)
    t: float
    model: str
    inp: int
    out: int
    hashes: list
    api: Optional[float]
    ttft: Optional[float]
    streaming: bool
    stream: int = -1

    @property
    def end(self) -> float:
        return self.t + max(self.api or 0.0, 0.0)


def _req_order_key(r: Req):
    return (r.t, r.order, r.sid)


@dataclasses.dataclass
class Edge:
    pred: str
    trigger: str  # "c" completion | "d" dispatch
    relation: str  # sequence | spawn | join | barrier
    a: Optional[float] = None  # delay = max(0, b - a); None -> delay 0
    b: Optional[float] = None

    def delay(self, warp=None) -> float:
        if self.a is None:
            return 0.0
        a, b = self.a, self.b
        if warp is not None:
            a, b = warp(a), warp(b)
        return max(0.0, b - a)


@dataclasses.dataclass
class Stream:
    name: str  # thread name
    requests: List[Req]
    scope: str
    kind: str  # main | chain | sub


@dataclasses.dataclass
class Lowered:
    session_id: str
    reqs: Dict[str, Req]
    streams: List[Stream]
    deps: Dict[str, List[Edge]]
    group_of_stream: Dict[int, Tuple[str, Optional[str]]]
    root_sid: str
    dropped: List[Req]
    n_subagents: int
    n_dropped_subagents: int
    counters: Counter = dataclasses.field(default_factory=Counter)


def lcp(a: list, b: list) -> int:
    n = min(len(a), len(b))
    if n == 0 or a[0] != b[0]:
        return 0
    if a[:n] == b[:n]:
        return n
    lo, hi = 1, n - 1  # a[:lo] equal, a[:hi+1] not
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


# ------------------------------------------------------------- chain detection


class Chain:
    __slots__ = ("requests", "fork", "spliced_into", "tail_source_id", "tail_hashes",
                 "tail_end", "tail_model")

    def __init__(self, fork=None):
        self.requests: List[Req] = []
        self.fork = fork  # dict(parent_chain, fork_source_id, depth, fork_time)
        self.spliced_into: Optional[int] = None
        self.tail_source_id: Optional[str] = None
        self.tail_hashes: list = []
        self.tail_end = 0.0
        self.tail_model = ""


def _append_chain(idx, chain, chain_by_source, r):
    chain_by_source[r.sid] = idx
    if r.hashes:
        chain.tail_source_id = r.sid
        chain.tail_hashes = r.hashes
        chain.tail_end = r.end
        chain.tail_model = r.model
    chain.requests.append(r)


def _extension_target(chains, r):
    best, best_len = None, 0
    for i, ch in enumerate(chains):
        tl = len(ch.tail_hashes)
        if (tl == 0 or tl > len(r.hashes) or tl <= best_len or ch.tail_model != r.model
                or ch.tail_end > r.t + JOIN_EPS or ch.tail_hashes != r.hashes[:tl]):
            continue
        best, best_len = i, tl
    return best


def _max_lcp_chain(chains, hashes):
    best, best_key = None, (0, 0)
    for i, ch in enumerate(chains):
        d = lcp(ch.tail_hashes, hashes)
        key = (d, len(ch.tail_hashes))
        if d > 0 and key > best_key:
            best, best_key = i, key
    return best, best_key[0]


def _seam_eligible(chain, tail: Req) -> bool:
    if chain.fork is None:
        return False
    if chain.fork["depth"] == 0 or not chain.requests:
        return False
    first = chain.requests[0]
    gap = first.t - tail.end
    overlap = chain.fork["depth"] / max(len(tail.hashes), 1)
    return (tail.end <= first.t + JOIN_EPS and first.model == tail.model
            and not (gap > SEAM_MAX_GAP_S and overlap < SEAM_MIN_OVERLAP))


def _resolve_seams(chains, forks_by_source, chain_by_source, req_by_source):
    keys = set(forks_by_source.keys())
    aliases: Dict[int, int] = {}
    processed = set()
    while keys:
        source_id = min(keys)  # BTreeSet::pop_first
        keys.remove(source_id)
        if source_id in processed:
            continue
        processed.add(source_id)
        owner = chain_by_source[source_id]
        while owner in aliases:
            owner = aliases[owner]
        if chains[owner].tail_source_id != source_id:
            continue
        tail = req_by_source[source_id]
        registered = [i for i in forks_by_source[source_id] if chains[i].spliced_into is None]
        elig = [i for i in registered if _seam_eligible(chains[i], tail)]
        if not elig:
            continue
        # max_by(depth asc, then earlier fork_time, then smaller index)
        elected = max(elig, key=lambda i: (chains[i].fork["depth"], -chains[i].fork["fork_time"], -i))
        moved = chains[elected].requests
        chains[elected].requests = []
        for r in moved:
            chain_by_source[r.sid] = owner
        o = chains[owner]
        e = chains[elected]
        o.requests.extend(moved)
        o.tail_source_id = e.tail_source_id
        o.tail_hashes = e.tail_hashes
        o.tail_end = e.tail_end
        o.tail_model = e.tail_model
        e.spliced_into = owner
        aliases[elected] = owner
        new_tail_source = o.tail_source_id
        if new_tail_source is None:
            continue
        new_tail_hashes = o.tail_hashes
        new_tail = req_by_source[new_tail_source]
        for cand in registered:
            if cand == elected or chains[cand].spliced_into is not None:
                continue
            cf = chains[cand].requests[0]
            if new_tail.t > cf.t + JOIN_EPS:
                continue
            depth = lcp(new_tail_hashes, cf.hashes)
            if depth == 0:
                continue
            fk = chains[cand].fork
            fk["parent_chain"] = owner
            fk["fork_source_id"] = new_tail_source
            fk["depth"] = depth
            forks_by_source.setdefault(new_tail_source, []).append(cand)
            processed.discard(new_tail_source)
            keys.add(new_tail_source)


def detect_chains(requests: List[Req]):
    requests = sorted(requests, key=_req_order_key)
    chains: List[Chain] = []
    chain_by_source: Dict[str, int] = {}
    forks_by_source: Dict[str, List[int]] = {}
    req_by_source: Dict[str, Req] = {}
    for r in requests:
        req_by_source[r.sid] = r
        if not r.hashes:
            if not chains:
                chains.append(Chain())
            chain_by_source[r.sid] = 0
            chains[0].requests.append(r)
            continue
        if not chains:
            chains.append(Chain())
            _append_chain(0, chains[0], chain_by_source, r)
            continue
        tgt = _extension_target(chains, r)
        if tgt is not None:
            _append_chain(tgt, chains[tgt], chain_by_source, r)
            continue
        if all(not ch.tail_hashes for ch in chains):
            _append_chain(0, chains[0], chain_by_source, r)
            continue
        parent, depth = _max_lcp_chain(chains, r.hashes)
        fork_source_id = chains[parent].tail_source_id if parent is not None else None
        ci = len(chains)
        chains.append(Chain(fork=dict(parent_chain=parent, fork_source_id=fork_source_id,
                                      depth=depth, fork_time=r.t)))
        _append_chain(ci, chains[ci], chain_by_source, r)
        if fork_source_id is not None and depth > 0:
            forks_by_source.setdefault(fork_source_id, []).append(ci)
    _resolve_seams(chains, forks_by_source, chain_by_source, req_by_source)
    aliases = {i: ch.spliced_into for i, ch in enumerate(chains) if ch.spliced_into is not None}

    def resolve(i):
        while i in aliases:
            i = aliases[i]
        return i

    live = [i for i, ch in enumerate(chains) if ch.spliced_into is None]
    main_index = resolve(min(live, key=lambda i: _req_order_key(chains[i].requests[0]))) if live else 0
    workers = sorted((i for i in live if i != main_index),
                     key=lambda i: _req_order_key(chains[i].requests[0]))
    return chains, main_index, workers


def split_preamble(requests: List[Req]):
    requests = sorted(requests, key=_req_order_key)
    if len(requests) < 2 or not requests[0].hashes:
        return [], requests
    first = requests[0]
    h0 = first.hashes[0]
    if any(o.hashes and o.hashes[0] == h0 for o in requests[1:]):
        return [], requests
    if first.out > 64:
        other = set()
        for o in requests[1:]:
            other.update(o.hashes)
        if any(h in other for h in first.hashes):
            return [], requests
    return [first], requests[1:]


def _streams_from_detection(detection, preamble, main_name, worker_prefix, scope, kind):
    chains, main_index, workers = detection
    main_reqs = list(chains[main_index].requests) + list(preamble) if chains else list(preamble)
    main_reqs.sort(key=_req_order_key)
    out = [Stream(main_name, main_reqs, scope, kind)]
    for k, ci in enumerate(workers):
        out.append(Stream(f"{worker_prefix}chain:{k}", list(chains[ci].requests), scope,
                          "chain" if kind == "main" else kind))
    return out


# --------------------------------------------------------------------- lowering


def _mk_req(raw, sid, order, file_order, t=None) -> Req:
    return Req(sid=sid, order=order, file_order=file_order,
               t=float(raw["t"] if t is None else t), model=raw["model"],
               inp=int(raw["in"]), out=int(raw["out"]), hashes=raw.get("hash_ids") or [],
               api=raw.get("api_time"), ttft=raw.get("ttft"), streaming=raw["type"] == "s")


def _client_join_turn(main: List[Req], source_order: int, end: float) -> Optional[int]:
    best = None
    for pos, turn in enumerate(main):
        if turn.order > source_order and turn.t + JOIN_EPS >= end:
            if best is None or turn.order < main[best].order:
                best = pos
    return best


def _rposition_before(main: List[Req], source_order: int) -> Optional[int]:
    for pos in range(len(main) - 1, -1, -1):
        if main[pos].order < source_order:
            return pos
    return None


def _push(deps: Dict[str, List[Edge]], target: str, e: Edge):
    lst = deps.setdefault(target, [])
    for x in lst:
        if x.pred == e.pred and x.trigger == e.trigger and x.relation == e.relation:
            return
    lst.append(e)


def lower_agentx(trace: dict) -> Lowered:
    """AISim ``lower_trace`` with ``client = agentx`` (dependency edges only)."""
    if trace.get("tool_tokens", 0) or trace.get("system_tokens", 0):
        raise ValueError("agentx client rejects tool/system tokens")
    top_level: List[Req] = []
    explicit = []
    for oi, e in enumerate(trace["requests"]):
        if e["type"] in ("n", "s"):
            top_level.append(_mk_req(e, f"outer:{oi}", oi, (oi, -1)))
        elif e["type"] == "subagent":
            explicit.append((oi, e))
        else:
            raise ValueError(f"unknown entry type {e['type']!r}")
    if not top_level:
        raise ValueError("trace has no parent requests")

    pre, det_in = split_preamble(top_level)
    streams = _streams_from_detection(detect_chains(det_in), pre, "main", "", "root", "main")
    parent_stream_count = len(streams)
    main = streams[0].requests
    subagent_groups: Dict[Tuple[int, Optional[int]], dict] = {}
    dropped: List[Req] = []
    n_drop_sub = 0
    used_names = Counter()

    def client_group(groups, key, start):
        g = groups.get(key)
        if g is None:
            g = groups[key] = {"start": start, "streams": []}
        g["start"] = min(g["start"], start)
        return g

    for oi, sub in explicit:
        if sub.get("status") not in ("completed", "async_launched"):
            raise ValueError(f"unsupported subagent status {sub.get('status')!r}")
        if sub.get("tool_tokens", 0) or sub.get("system_tokens", 0):
            raise ValueError("agentx client rejects tool/system tokens")
        marker = float(sub["t"])
        inner = []
        for ii, r in enumerate(sub["requests"]):
            if r["t"] < marker - JOIN_EPS:
                raise ValueError("nested request precedes its marker (relative basis?)")
            inner.append(_mk_req(r, f"outer:{oi}:inner:{ii}", ii, (oi, ii), t=max(r["t"], marker)))
        spawn = _rposition_before(main, oi)
        if spawn is None:
            dropped.extend(inner)
            n_drop_sub += 1
            continue
        if sub.get("duration_ms") is not None:
            end = marker + sub["duration_ms"] / 1000.0
        else:
            end = max([marker] + [r.end for r in inner])
        join = _client_join_turn(main, oi, end)
        g = client_group(subagent_groups, (spawn, join), marker)
        if not inner:
            continue
        pre, det_in = split_preamble(inner)
        aid = sub["agent_id"]
        used_names[aid] += 1
        name = f"sub:{aid}" if used_names[aid] == 1 else f"sub:{aid}#{used_names[aid]}"
        child = _streams_from_detection(detect_chains(det_in), pre, name, name + ":",
                                        f"subagent:{oi}", "sub")
        g["streams"].extend(range(len(streams), len(streams) + len(child)))
        streams.extend(child)

    flat_groups: Dict[Tuple[int, Optional[int]], dict] = {}
    for si in range(1, parent_stream_count):
        reqs = streams[si].requests
        first = reqs[0]
        spawn = _rposition_before(main, first.order)
        if spawn is None:
            spawn = 0
        end = max(r.end for r in reqs)
        join = _client_join_turn(main, first.order, end)
        client_group(flat_groups, (spawn, join), first.t)["streams"].append(si)

    reqs: Dict[str, Req] = {}
    for si, s in enumerate(streams):
        for r in s.requests:
            r.stream = si
            reqs[r.sid] = r
    root_sid = main[0].sid
    deps: Dict[str, List[Edge]] = {}

    # Sequence edges.
    for s in streams:
        for p, r in zip(s.requests, s.requests[1:]):
            _push(deps, r.sid, Edge(p.sid, "c", "sequence", p.end, r.t))

    # Cross-stream frontiers (ReplayBarrier), per scope.
    by_scope: Dict[str, List[Stream]] = defaultdict(list)
    for s in streams:
        by_scope[s.scope].append(s)
    for scope in sorted(by_scope):
        ss = by_scope[scope]
        if len(ss) < 2:
            continue
        for ts in ss:
            for target in ts.requests:
                frontier = []
                for os_ in ss:
                    if os_ is ts:
                        continue
                    best = None
                    for c in os_.requests:
                        if c.t < target.t and c.end <= target.t + JOIN_EPS:
                            k = (c.end, c.t, c.sid)
                            if best is None or k > best[0]:
                                best = (k, c)
                    if best is not None:
                        frontier.append(best[1])
                pruned = [c for c in frontier
                          if not any(c.t < l.t and c.end <= l.t + JOIN_EPS for l in frontier)]
                for p in pruned:
                    _push(deps, target.sid, Edge(p.sid, "c", "barrier"))

    # Group spawn / join edges.
    group_of_stream: Dict[int, Tuple[str, Optional[str]]] = {}
    cnt = Counter()
    for groups in (subagent_groups, flat_groups):
        for key in sorted(groups, key=lambda k: (k[0], -1 if k[1] is None else k[1])):
            g = groups[key]
            spawn, join = key
            parent = main[spawn]
            overlaps = parent.api is not None and parent.api > 0 and g["start"] < parent.t + parent.api
            jturn = main[join] if (join is not None and join > spawn) else None
            if g["streams"]:
                cnt["groups"] += 1
                cnt["groups_overlapping_dispatch"] += overlaps
                cnt["groups_with_join"] += jturn is not None
                cnt["groups_join_not_after_spawn"] += join is not None and join <= spawn
                earliest = min(streams[si].requests[0].t for si in g["streams"])
                if not overlaps and earliest - g["start"] > 1e-3:
                    cnt["groups_marker_before_first_child_request"] += 1
            for si in g["streams"]:
                sr = streams[si].requests
                first = sr[0]
                if overlaps:
                    e = Edge(parent.sid, "d", "spawn", parent.t, first.t)
                else:
                    e = Edge(parent.sid, "c", "spawn", g["start"], first.t)
                _push(deps, first.sid, e)
                if jturn is not None:
                    _push(deps, jturn.sid, Edge(sr[-1].sid, "c", "join"))
                group_of_stream[si] = (parent.sid, jturn.sid if jturn is not None else None)

    # Disjoint streams: dispatch-anchored to the play root.
    root = reqs[root_sid]
    for s in streams:
        f = s.requests[0]
        if f.sid == root_sid or deps.get(f.sid):
            continue
        _push(deps, f.sid, Edge(root_sid, "d", "spawn", root.t, f.t))

    total = sum(1 if e["type"] != "subagent" else len(e["requests"]) for e in trace["requests"])
    assert len(reqs) + len(dropped) == total, "did not lower every request"
    for s in streams:
        for p, r in zip(s.requests, s.requests[1:]):
            cnt["sequence_edges_negative_gap_clamped"] += r.t - p.end < 0
    return Lowered(trace["id"], reqs, streams, deps, group_of_stream, root_sid, dropped,
                   len(explicit), n_drop_sub, cnt)


# ---------------------------------------------------------------- policies


def idle_intervals(reqs: List[Req], g_idle: float) -> List[Tuple[float, float]]:
    """Recorded intervals longer than g_idle with no request in flight on any thread."""
    out = []
    rs = sorted(reqs, key=lambda r: r.t)
    if not rs:
        return out
    cover = rs[0].end
    for r in rs[1:]:
        if r.t - cover > g_idle:
            out.append((cover, r.t))
        cover = max(cover, r.end)
    return out


def make_warp(intervals, g_idle):
    """Time warp compressing every idle interval to g_idle (cap_idle)."""
    starts = [a + g_idle for a, _ in intervals]
    excess = [b - a - g_idle for a, b in intervals]
    cum = [0.0]
    for x in excess:
        cum.append(cum[-1] + x)

    def w(x: float) -> float:
        i = bisect.bisect_right(starts, x)  # intervals whose compressed part starts <= x
        if i == 0:
            return x
        # full excess of intervals before i-1, partial of i-1
        return x - cum[i - 1] - min(x - starts[i - 1], excess[i - 1])
    return w


@dataclasses.dataclass
class Config:
    max_context: int = 131072
    context_policy: str = "truncate_sessions"
    idle_gap: str = "split_idle"
    g_idle_s: float = 1800.0
    model_policy: str = "serve_all_as_experiment_model"
    experiment_model: Optional[str] = None
    # Emit ``ext_leaf_block`` (the request's output = the next same-thread prompt's blocks after
    # its input). The trace records no output content, so this is an assumption, not trace
    # identity; AISim's weka lowering never makes it. Off by default (sensitivity knob).
    ext_leaf: bool = False


def _r9(x: float) -> float:
    return round(x, 9)


class Stats:
    LEVELS = (32768, 131072, 262144)

    def __init__(self):
        self.c = Counter()
        self.by_model_in = Counter()
        self.by_model_out = Counter()
        self.makespan_before: List[float] = []
        self.makespan_after: List[float] = []
        self.makespan_out: List[float] = []
        self.idle_removed = 0.0
        self.total_makespan = 0.0
        self.duration = 0.0
        self.exceed = {L: Counter() for L in self.LEVELS}

    def to_json(self):
        def q(v):
            if not v:
                return None
            a = np.asarray(v) / 3600.0
            return {"p50_h": float(np.percentile(a, 50)), "p95_h": float(np.percentile(a, 95)),
                    "max_h": float(a.max()), "n": len(v)}
        ex = {}
        for L, c in self.exceed.items():
            ex[str(L)] = {
                "requests_over_frac": c["req_over"] / max(c["req"], 1),
                "main_turns_over_frac": c["main_over"] / max(c["main"], 1),
                "sessions_fit": c["sess_fit"], "sessions": c["sess"],
                "parts_fit": c["part_fit"], "parts": c["part"],
                "truncate_sessions_requests_kept_frac": c["trunc_req_kept"] / max(c["req"], 1),
                "truncate_sessions_tokens_kept_frac": c["trunc_tok_kept"] / max(c["tok"], 1),
                "truncate_sessions_parts_nonempty": c["trunc_parts_nonempty"],
                "keep_fitting_requests_kept_frac": c["fit_req_kept"] / max(c["req"], 1),
                "keep_fitting_tokens_kept_frac": c["fit_tok_kept"] / max(c["tok"], 1),
            }
        return {"counters": dict(self.c), "makespan_source_sessions": q(self.makespan_before),
                "makespan_after_idle_policy": q(self.makespan_after),
                "makespan_output_sessions": q(self.makespan_out),
                "context_exceedance_by_level": ex}


def _over(r: Req, L: int) -> bool:
    return r.inp + r.out > L


def build_session(trace: dict, cfg: Config, stats: Optional[Stats] = None,
                  hash_check: bool = True, id_map: Optional[dict] = None) -> List[dict]:
    """Lower one source session and return its output session lines (dicts).

    ``id_map``, if given, is filled with output request id -> AISim source id
    (``outer:<i>`` / ``outer:<o>:inner:<j>``).
    """
    st = stats or Stats()
    lw = lower_agentx(trace)
    sid0 = lw.session_id
    allreqs = list(lw.reqs.values())
    n_src = len(allreqs) + len(lw.dropped)
    st.c["requests_in"] += n_src
    st.c["units_in"] += 1
    st.c["subagents"] += lw.n_subagents
    st.c["subagents_dropped_no_main_turn"] += lw.n_dropped_subagents
    st.c["requests_dropped_no_main_turn"] += len(lw.dropped)
    for r in allreqs + lw.dropped:
        st.by_model_in[r.model] += 1
        st.c["tokens_in"] += r.inp + r.out
    st.c.update(lw.counters)
    for s in lw.streams:
        st.c["threads_" + s.kind] += 1
    for es in lw.deps.values():
        for e in es:
            st.c["edges_" + e.relation + ("_dispatch" if e.trigger == "d" else "")] += 1

    # Full hash-id prefix consistency (equal ids <=> equal prefixes) per source session.
    if hash_check:
        maxid = max((max(r.hashes) for r in allreqs if r.hashes), default=-1)
        parent_tab = np.full(maxid + 1, -2, dtype=np.int64)
        for r in sorted(allreqs, key=lambda r: r.file_order):
            if len(r.hashes) * BLOCK_SIZE < r.inp or len(r.hashes) != math.ceil(r.inp / BLOCK_SIZE):
                st.c["path_len_mismatch"] += 1
            a = np.asarray(r.hashes, dtype=np.int64)
            par = np.empty_like(a)
            par[0] = -1
            par[1:] = a[:-1]
            ex = parent_tab[a]
            bad = (ex != -2) & (ex != par)
            if bad.any():
                st.c["hash_parent_conflicts"] += int(bad.sum())
            parent_tab[a] = par

    # Model policy.
    keep = {r.sid for r in allreqs}
    if cfg.model_policy == "drop_other_models":
        if not cfg.experiment_model:
            raise ValueError("drop_other_models needs --experiment-model")
        keep = {s for s in keep if lw.reqs[s].model == cfg.experiment_model}
    elif cfg.model_policy != "serve_all_as_experiment_model":
        raise ValueError(cfg.model_policy)
    kept = [lw.reqs[s] for s in keep]

    # Makespan of the source session (after AISim's own drop).
    if kept:
        t0 = min(r.t for r in kept)
        mk = max(r.end for r in kept) - t0
        st.makespan_before.append(mk)
        st.total_makespan += mk

    # Main-thread-only idle gaps (arch.md §12.1's earlier definition), for comparison.
    mains = sorted((r for r in kept if lw.streams[r.stream].kind == "main"), key=lambda r: r.t)
    for p, r in zip(mains, mains[1:]):
        st.c["gaps_main_thread"] += 1
        if r.t - p.end > cfg.g_idle_s:
            st.c["idle_gaps_main_thread_def"] += 1

    # Idle-gap policy.
    ivals = idle_intervals(kept, cfg.g_idle_s)
    st.c["idle_gaps_all_thread_def"] += len(ivals)
    warp = None
    parts: List[List[Req]] = []
    if cfg.idle_gap == "split_idle":
        cuts = [b for _, b in ivals]
        buckets: List[List[Req]] = [[] for _ in range(len(cuts) + 1)]
        for r in kept:
            buckets[bisect.bisect_right(cuts, r.t)].append(r)
        parts = [b for b in buckets if b]
        assert len(parts) == len(cuts) + 1 or not kept
        st.c["gaps_split"] += len(ivals)
        st.idle_removed += sum(b - a for a, b in ivals)
    elif cfg.idle_gap == "cap_idle":
        warp = make_warp(ivals, cfg.g_idle_s)
        parts = [kept] if kept else []
        st.c["gaps_capped"] += len(ivals)
        st.idle_removed += sum(b - a - cfg.g_idle_s for a, b in ivals)
    elif cfg.idle_gap == "none":
        parts = [kept] if kept else []
    else:
        raise ValueError(cfg.idle_gap)
    st.c["parts_before_context_policy"] += len(parts)
    W = warp or (lambda x: x)
    for part in parts:
        t0 = W(min(r.t for r in part))
        st.makespan_after.append(max(W(r.end) for r in part) - t0)

    # Exceedance statistics at fixed levels (independent of cfg.max_context).
    st.c["main_turns"] += sum(1 for r in kept if lw.streams[r.stream].kind == "main")
    for L, c in st.exceed.items():
        c["sess"] += 1
        c["sess_fit"] += all(not _over(r, L) for r in kept)
        for r in kept:
            c["req"] += 1
            c["tok"] += r.inp + r.out
            o = _over(r, L)
            c["req_over"] += o
            if lw.streams[r.stream].kind == "main":
                c["main"] += 1
                c["main_over"] += o
        for part in parts:
            c["part"] += 1
            fits = all(not _over(r, L) for r in part)
            c["part_fit"] += fits
            if fits:
                c["fit_req_kept"] += len(part)
                c["fit_tok_kept"] += sum(r.inp + r.out for r in part)
            overs = [r.t for r in part if _over(r, L)]
            lim = min(overs) if overs else math.inf
            tk = [r for r in part if r.t < lim]
            c["trunc_req_kept"] += len(tk)
            c["trunc_tok_kept"] += sum(r.inp + r.out for r in tk)
            c["trunc_parts_nonempty"] += bool(tk)

    # Context policy per part.
    L = cfg.max_context
    out_parts: List[Tuple[int, List[Req]]] = []
    for k, part in enumerate(parts):
        if cfg.context_policy == "truncate_sessions":
            overs = [r.t for r in part if _over(r, L)]
            if overs:
                lim = min(overs)
                part = [r for r in part if r.t < lim]
        elif cfg.context_policy == "keep_fitting_sessions":
            if any(_over(r, L) for r in part):
                part = []
        elif cfg.context_policy != "none":
            raise ValueError(cfg.context_policy)
        if part:
            out_parts.append((k, part))
        else:
            st.c["parts_removed"] += 1

    lines = []
    for k, part in out_parts:
        lines.append(_emit_part(lw, sid0, k, part, W, st, id_map, ext_leaf=cfg.ext_leaf))
    return lines


def _toposort(part: List[Req], deps_in: Dict[str, List[str]]) -> Tuple[List[Req], int]:
    """Sort by (t, file order); fix up so every pred/anchor appears earlier."""
    order = sorted(part, key=lambda r: (r.t, r.file_order))
    pos = {r.sid: i for i, r in enumerate(order)}
    if all(pos[p] < pos[r.sid] for r in order for p in deps_in.get(r.sid, ())):
        return order, 0
    import heapq
    indeg = {r.sid: 0 for r in order}
    children = defaultdict(list)
    for r in order:
        for p in deps_in.get(r.sid, ()):
            indeg[r.sid] += 1
            children[p].append(r.sid)
    by = {r.sid: r for r in order}
    heap = [(pos[s], s) for s, d in indeg.items() if d == 0]
    heapq.heapify(heap)
    res = []
    while heap:
        _, s = heapq.heappop(heap)
        res.append(by[s])
        for c in children[s]:
            indeg[c] -= 1
            if indeg[c] == 0:
                heapq.heappush(heap, (pos[c], c))
    assert len(res) == len(order), "dependency cycle"
    moved = sum(1 for i, r in enumerate(res) if order[i] is not r)
    return res, moved


def _emit_part(lw: Lowered, sid0: str, k: int, part: List[Req], W, st: Stats,
               id_map: Optional[dict] = None, ext_leaf: bool = False) -> dict:
    in_part = {r.sid for r in part}
    # Effective edges within the part.
    deps_in: Dict[str, List[str]] = {}
    eff: Dict[str, List[Edge]] = {}
    for r in part:
        es = lw.deps.get(r.sid, [])
        kept_e = [e for e in es if e.pred in in_part]
        st.c["edges_cut"] += len(es) - len(kept_e)
        if es and not kept_e:
            st.c["requests_lost_all_deps"] += 1
        eff[r.sid] = kept_e
        deps_in[r.sid] = [e.pred for e in kept_e]
    order, moved = _toposort(part, deps_in)
    st.c["requests_reordered_for_deps"] += moved
    session = f"{sid0}:{k}"
    oid = {r.sid: f"{session}:{i}" for i, r in enumerate(order)}
    if id_map is not None:
        id_map.update({v: k_ for k_, v in oid.items()})
    t0 = W(order[0].t)
    t_src0 = W(min(r.t for r in lw.reqs.values()))

    # Trie over the part's requests (nodes keyed by original hash id; consistency checked).
    maxid = max(max(r.hashes) for r in order)
    node_of = np.full(maxid + 1, -1, dtype=np.int64)
    block_parents: List[int] = []
    block_ids: List[int] = []
    leaf = {}
    for r in order:
        a = np.asarray(r.hashes, dtype=np.int64)
        if node_of[a[-1]] < 0:
            newmask = node_of[a] < 0
            first_new = int(np.argmax(newmask))
            assert newmask[first_new:].all(), "hash ids not prefix-closed"
            new = a[first_new:]
            base = len(block_ids)
            node_of[new] = np.arange(base, base + len(new))
            par = np.empty(len(new), dtype=np.int64)
            par[0] = node_of[a[first_new - 1]] if first_new > 0 else -1
            par[1:] = np.arange(base, base + len(new) - 1)
            block_parents.extend(par.tolist())
            block_ids.extend(new.tolist())
        leaf[r.sid] = int(node_of[a[-1]])
    st.c["trie_nodes"] += len(block_ids)
    st.c["hash_ids_total"] += sum(len(r.hashes) for r in order)

    # Next request of the same thread (stream order), within the part.
    nxt: Dict[str, Req] = {}
    for s in lw.streams:
        rs = [r for r in s.requests if r.sid in in_part]
        for p, r in zip(rs, rs[1:]):
            nxt[p.sid] = r

    reqs_out = []
    makespan_end = 0.0
    for r in order:
        n = len(r.hashes)
        ext = None
        nr = nxt.get(r.sid) if ext_leaf else None
        if nr is not None and len(nr.hashes) >= n and nr.hashes[n - 1] == r.hashes[-1]:
            d = min(n + r.out // BLOCK_SIZE, len(nr.hashes))
            if d > n:
                ext = int(node_of[nr.hashes[d - 1]])
                st.c["ext_leaf_blocks"] += 1
        preds = {}
        anchor = None
        for e in eff[r.sid]:
            if e.trigger == "c":
                g = _r9(e.delay(W))
                preds[e.pred] = max(preds.get(e.pred, 0.0), g)
            else:
                assert anchor is None, "two dispatch anchors"
                anchor = {"id": oid[e.pred], "offset_s": _r9(e.delay(W))}
        s = lw.streams[r.stream]
        grp = None
        if r.stream in lw.group_of_stream:
            sp, jn = lw.group_of_stream[r.stream]
            grp = [oid.get(sp), oid.get(jn) if jn else None]
        makespan_end = max(makespan_end, W(r.end) - t0)
        reqs_out.append({
            "id": oid[r.sid], "thread": s.name, "group": grp, "model": r.model,
            "streaming": r.streaming, "input_tokens": r.inp, "output_tokens": r.out,
            "leaf_block": leaf[r.sid], "ext_leaf_block": ext,
            "rec_arrival_s": _r9(W(r.t) - t0), "rec_service_s": r.api,
            "rec_ttft_s": r.ttft,
            "preds": [{"id": oid[p], "gap_s": g} for p, g in preds.items()],
            "anchor": anchor,
        })
        st.by_model_out[r.model] += 1
        st.c["requests_out"] += 1
        st.c["tokens_out"] += r.inp + r.out
        if not preds and anchor is None:
            st.c["requests_without_deps"] += 1
    st.c["units_out"] += 1
    st.makespan_out.append(makespan_end)
    st.duration = max(st.duration, (t0 - t_src0) + makespan_end)
    return {"session": session, "hash_ns_key": sid0, "rec_start_offset_s": _r9(t0 - t_src0),
            "block_parents": block_parents, "block_ids": block_ids, "requests": reqs_out}


# ---------------------------------------------------------------------- I/O


def iter_sessions(path: str, only: Optional[set] = None, limit: Optional[int] = None,
                  sha=None) -> Iterator[dict]:
    n = 0
    with open(path, "rb") as f:
        for line in f:
            if sha is not None:
                sha.update(line)
            if limit is not None and n >= limit:
                if sha is None:
                    break
                continue
            if only is not None:
                # cheap id peek before a full parse
                head = line[:80]
                i = head.find(b'"id":"')
                sid = head[i + 6:head.find(b'"', i + 6)].decode() if i >= 0 else None
                if sid not in only:
                    continue
            n += 1
            yield orjson.loads(line)


def git_sha() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        sha = subprocess.check_output(["git", "-C", here, "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "-C", here, "diff", "--quiet", "HEAD", "--", "."]) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def default_name(cfg: Config) -> str:
    cp = {"truncate_sessions": "trunc", "keep_fitting_sessions": "fit", "none": "nocp"}[cfg.context_policy]
    ig = {"split_idle": f"split{int(cfg.g_idle_s)}", "cap_idle": f"cap{int(cfg.g_idle_s)}",
          "none": "noidle"}[cfg.idle_gap]
    mp = {"serve_all_as_experiment_model": "allmodels", "drop_other_models": "onlymodel"}[cfg.model_policy]
    return f"agentx_mc{cfg.max_context}_{cp}_{ig}_{mp}" + ("_extout" if cfg.ext_leaf else "")


def run(cfg: Config, input_path: str, out_dir: Optional[str], name: Optional[str] = None,
        only=None, limit=None, level=10, log=sys.stderr) -> dict:
    import zstandard
    st = Stats()
    sha = hashlib.sha256() if (only is None and limit is None) else None
    name = name or default_name(cfg)
    t_start = time.time()
    writer = fh = None
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        fh = open(os.path.join(out_dir, name + ".jsonl.zst"), "wb")
        writer = zstandard.ZstdCompressor(level=level, threads=2).stream_writer(fh)
    for i, trace in enumerate(iter_sessions(input_path, only=only, limit=limit, sha=sha)):
        lines = build_session(trace, cfg, st)
        del trace
        if writer is not None:
            for ln in lines:
                writer.write(orjson.dumps(ln) + b"\n")
        if log and (i + 1) % 25 == 0:
            print(f"[agentx] {i + 1} sessions, {time.time() - t_start:.0f}s", file=log, flush=True)
    if writer is not None:
        writer.close()
    c = st.c
    req_in, req_out = c["requests_in"], c["requests_out"]
    meta = {
        "schema": "workload.session.v2",
        "source": SOURCE,
        "source_version": f"hf:{HF_REPO}@{HF_SHA}" + (f"; sha256:{sha.hexdigest()}" if sha else ""),
        "adapter": f"tools/adapters/agentx.py@{git_sha()}",
        "block_size": BLOCK_SIZE,
        "hash_scope": "session",
        "max_context": cfg.max_context,
        "context_policy": cfg.context_policy,
        "idle_gap_policy": {"name": cfg.idle_gap, "g_idle_s": cfg.g_idle_s},
        "model_policy": cfg.model_policy,
        "gap_definition": "t_next - (t + api_time)",
        "dependency_inference": "aisim-agentx-v1",
        "block_identity": "trace_session_local_hash_ids",
        "ext_leaf_block": "next_thread_prompt_after_input" if cfg.ext_leaf else None,
        "time_base": "trace",
        "counts": {"units_in": c["units_in"], "units_out": c["units_out"],
                   "requests_in": req_in, "requests_out": req_out},
        "removed": {
            "requests_frac": 1 - req_out / max(req_in, 1),
            "tokens_frac": 1 - c["tokens_out"] / max(c["tokens_in"], 1),
            "sessions_frac": c["parts_removed"] / max(c["parts_before_context_policy"], 1),
            "gaps_split": c["gaps_split"],
            "wall_time_removed_frac": st.idle_removed / max(st.total_makespan, 1e-9),
            "by_model": {m: 1 - st.by_model_out[m] / n for m, n in sorted(st.by_model_in.items())},
        },
        "duration_s": st.duration,
        "notes": {
            "sessions_frac": "fraction of sessions (after idle split, before the context policy) removed entirely",
            "duration_s": "replay horizon: max over output sessions of rec_start_offset_s + makespan",
            "policy_order": "AISim agentx lowering -> model policy -> idle-gap policy -> context policy per part",
            "over_limit": "input_tokens + output_tokens > max_context",
            "schema_discrepancies": SCHEMA_NOTES,
        },
        "extra": st.to_json(),
        "run_time_s": round(time.time() - t_start, 1),
    }
    meta["extra"]["by_model_in"] = dict(st.by_model_in)
    meta["extra"]["by_model_out"] = dict(st.by_model_out)
    if out_dir:
        with open(os.path.join(out_dir, name + ".meta.json"), "wb") as f:
            f.write(orjson.dumps(meta, option=orjson.OPT_INDENT_2) + b"\n")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", default=DEFAULT_INPUT)
    ap.add_argument("--out-dir", default=None, help="write <name>.jsonl.zst + <name>.meta.json here")
    ap.add_argument("--name", default=None)
    ap.add_argument("--max-context", type=int, default=131072)
    ap.add_argument("--context-policy", default="truncate_sessions",
                    choices=["truncate_sessions", "keep_fitting_sessions", "none"])
    ap.add_argument("--idle-gap", default="split_idle", choices=["split_idle", "cap_idle", "none"])
    ap.add_argument("--g-idle-s", type=float, default=1800.0)
    ap.add_argument("--model-policy", default="serve_all_as_experiment_model",
                    choices=["serve_all_as_experiment_model", "drop_other_models"])
    ap.add_argument("--experiment-model", default=None,
                    help="source model kept by drop_other_models (e.g. claude-opus-4-8)")
    ap.add_argument("--ext-leaf", action="store_true",
                    help="emit ext_leaf_block (output reused by the next turn; not in the trace)")
    ap.add_argument("--sessions", default=None, help="comma-separated source session ids")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = Config(a.max_context, a.context_policy, a.idle_gap, a.g_idle_s, a.model_policy,
                 a.experiment_model, ext_leaf=a.ext_leaf)
    only = set(a.sessions.split(",")) if a.sessions else None
    meta = run(cfg, a.input, a.out_dir, a.name, only=only, limit=a.limit)
    view = {k: meta[k] for k in ("counts", "removed", "duration_s", "run_time_s")}
    view["extra"] = meta["extra"]
    sys.stdout.write(orjson.dumps(view, option=orjson.OPT_INDENT_2).decode() + "\n")


if __name__ == "__main__":
    main()
