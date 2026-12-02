#!/usr/bin/env python3
"""Audit AgentX prefix identity: trace vs AISim's weka/agentx lowering vs SpotLab's adapter.

Ground truth (the trace): within one source session, equal ``hash_ids`` at block i imply an equal
64-token content prefix (``tools/adapters/agentx.py`` checks the ids are prefix-identifying).

Three lowerings of block identity, per request:

* ``trace``  - the session-local trace ids (SpotLab's session trie without ``ext_leaf_block``).
* ``ours``   - ``trace`` plus the ``ext_leaf_block`` claim: the request's output tokens equal the
  next same-thread prompt's blocks after its input.
* ``aisim``  - AISim ``lower_trace`` with ``client: agentx`` and no chat template
  (``weka.rs`` ``normalized_hashes`` + ``first_user_message_blocks``): a block is keyed by its
  trace id in the play-wide ("source") scope only while it lies inside the stream's first user
  message; past it the key is ``(stream, trace id)``. Missing ids and the partial tail are private.

For every request, in recorded start order, the reusable prefix is the longest prefix of its block
keys present in the union of all earlier requests' prefixes (an unbounded cache). Prefixes are
compared by a rolling 64-bit key, so a block matches only if every earlier block matches too (as
AISim's synthesized tokens and IL's cumulative hashes behave).

    python -I tools/validation/agentx_lowering.py stats TRACE.jsonl [--lines 4,69] [--limit N]
        [--every K] [--out JSON] [--aisim-dump DUMP.jsonl]
    python -I tools/validation/agentx_lowering.py matched WEKA.jsonl DUMP.jsonl SESSION.jsonl OUT.jsonl
        [--order cfad,a407,...]

``stats`` prints trace/aisim/ours reuse and the fractions of requests where AISim breaks a
trace-shared prefix or ours claims more than the trace. With ``--aisim-dump`` (written by
``bin/aisim-weka-lower``) it first checks that the Python model of AISim's keys partitions blocks
exactly like AISim's own hash ids.

``matched`` rewrites a SpotLab session file (same sessions, same deps/timing) so that its block
trie is AISim's lowered identity (from DUMP) and ``ext_leaf_block`` is null: the matched-lowering
input for engine parity runs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import orjson

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import agentx as ax  # noqa: E402

B = ax.BLOCK_SIZE
B_KV = 256
M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def _mix(x: np.ndarray) -> np.ndarray:
    """splitmix64 finalizer (vectorized, wrapping uint64)."""
    with np.errstate(over="ignore"):
        z = x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


_POW = None


def _powers(n: int) -> np.ndarray:
    global _POW
    if _POW is None or len(_POW) < n:
        m = max(n, 1 << 16)
        p = np.empty(m, dtype=np.uint64)
        q, v = np.uint64(0x100000001B3 | 1), np.uint64(1)
        with np.errstate(over="ignore"):
            for i in range(m):
                p[i] = v
                v = v * q
        _POW = p
    return _POW[:n]


def rolling(codes: np.ndarray) -> np.ndarray:
    """key_i identifies codes[0..=i] (position-salted polynomial hash, wrapping)."""
    n = len(codes)
    with np.errstate(over="ignore"):
        k = np.cumsum(codes * _powers(n), dtype=np.uint64)
        return k ^ _mix(np.arange(n, dtype=np.uint64) + np.uint64(1 << 40))


# ------------------------------------------------------------- AISim identity model


def first_user_message_blocks(reqs) -> list:
    """weka.rs ``first_user_message_blocks`` for one stream's requests, in stream order."""
    out, prev = [], []
    first_message = buffer = 0
    for r in reqs:
        h = r.hashes
        covered = min(r.inp // B, len(h))
        common = ax.lcp(prev, h)
        if common == 0:
            first_message = buffer = covered
        else:
            kept = min(common, buffer)
            first_message = min(first_message, kept)
            buffer = kept + max(covered - common, 0)
        out.append(first_message)
        prev = h
    return out


class Uniq:
    def __init__(self):
        self.n = 0

    def take(self, k: int) -> np.ndarray:
        a = _mix(np.arange(self.n, self.n + k, dtype=np.uint64) + np.uint64(1 << 62))
        self.n += k
        return a


def aisim_codes(lw) -> dict:
    """sid -> uint64 block codes (len = ceil(in/64)) following weka.rs ``normalized_hashes``."""
    uniq = Uniq()
    out = {}
    for si, s in enumerate(lw.streams):
        shared = first_user_message_blocks(s.requests)
        salt = _mix(np.array([si + 1], dtype=np.uint64))[0]
        for r, sh in zip(s.requests, shared):
            full = r.inp // B
            h = np.asarray(r.hashes[:full], dtype=np.uint64)
            src = _mix(h)
            with np.errstate(over="ignore"):
                st = _mix(h ^ salt) + np.uint64(7)
            idx = np.arange(len(h))
            c = np.where(idx < sh, src, st)
            parts = [c]
            if full > len(h):
                parts.append(uniq.take(full - len(h)))
            if r.inp % B:
                parts.append(uniq.take(1))
            out[r.sid] = np.concatenate(parts) if len(parts) > 1 else c
    return out


def trace_codes(lw) -> dict:
    return {r.sid: _mix(np.asarray(r.hashes, dtype=np.uint64)) for r in lw.reqs.values()}


def check_against_dump(lw, codes: dict, rows: dict) -> Counter:
    """Our block codes and AISim's hash ids must induce the same partition of (request, block)."""
    c = Counter()
    fwd, bwd = {}, {}
    for sid, code in codes.items():
        hid = rows[sid]
        if len(hid) != len(code):
            c["len_mismatch"] += 1
            continue
        for a, b in zip(code.tolist(), hid):
            if fwd.setdefault(a, b) != b or bwd.setdefault(b, a) != a:
                c["partition_mismatch"] += 1
        c["blocks"] += len(code)
    c["requests"] = len(codes)
    return c


# ------------------------------------------------------------------- reuse model


def ext_pairs(lw) -> dict:
    """sid -> (next sid, d): the adapter's ``ext_leaf_block`` rule over whole streams."""
    out = {}
    for s in lw.streams:
        for r, nr in zip(s.requests, s.requests[1:]):
            n = len(r.hashes)
            if n and len(nr.hashes) >= n and nr.hashes[n - 1] == r.hashes[-1]:
                d = min(n + r.out // B, len(nr.hashes))
                if d > n:
                    out[r.sid] = (nr.sid, d)
    return out


def reuse(order, keys_of: dict, extra_after: dict = None):
    """Longest prefix of each request's keys found among earlier prefixes; also the request that
    first published the deepest matching key. ``extra_after[sid]`` = keys published when sid ends."""
    seen = {}
    lcp, src = {}, {}
    for r in order:
        k = keys_of[r.sid]
        lo, hi = 0, len(k)  # largest m with k[m-1] in seen (prefix-closed)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if int(k[mid - 1]) in seen:
                lo = mid
            else:
                hi = mid - 1
        lcp[r.sid] = lo
        src[r.sid] = seen.get(int(k[lo - 1])) if lo else None
        for x in k[lo:].tolist():
            seen.setdefault(x, r.sid)
        if extra_after and r.sid in extra_after:
            for x in extra_after[r.sid].tolist():
                seen.setdefault(x, r.sid)
    return lcp, src


def kv_tokens(blocks: int, inp: int) -> int:
    """Tokens a 256-token-block engine can reuse for a 64-block prefix match."""
    return min(blocks * B, inp) // B_KV * B_KV


def session_stats(trace: dict, dump_rows: dict = None, per_request=None) -> Counter:
    lw = ax.lower_agentx(trace)
    reqs = list(lw.reqs.values())
    order = sorted(reqs, key=lambda r: (r.t, r.file_order))
    stream_of = {r.sid: r.stream for r in reqs}
    tc = trace_codes(lw)
    acodes = aisim_codes(lw)
    c = Counter()
    if dump_rows is not None:
        c.update({"dump_" + k: v for k, v in check_against_dump(lw, acodes, dump_rows).items()})
    tkeys = {s: rolling(v) for s, v in tc.items()}
    akeys = {s: rolling(v) for s, v in acodes.items()}
    ext = ext_pairs(lw)
    # IL applies an extension only when input_tokens % b_kv == 0 (schemas §1.3).
    ext_il = {s: v for s, v in ext.items() if lw.reqs[s].inp % B_KV == 0}
    extra = {s: tkeys[nsid][:d] for s, (nsid, d) in ext_il.items()}
    t_lcp, t_src = reuse(order, tkeys)
    a_lcp, _ = reuse(order, akeys)
    o_lcp, o_src = reuse(order, tkeys, extra)
    for r in order:
        s = r.sid
        tt, aa, oo = (kv_tokens(x[s], r.inp) for x in (t_lcp, a_lcp, o_lcp))
        c["requests"] += 1
        c["in_tokens"] += r.inp
        c["tok_trace"] += tt
        c["tok_aisim"] += aa
        c["tok_ours"] += oo
        c["blk_trace"] += t_lcp[s]
        c["blk_aisim"] += a_lcp[s]
        if a_lcp[s] < t_lcp[s]:
            c["req_aisim_breaks_blk"] += 1
        if aa < tt:
            c["req_aisim_breaks"] += 1
            c["tok_aisim_lost"] += tt - aa
            q = t_src[s]
            same = q is not None and stream_of[q] == stream_of[s]
            c["req_aisim_breaks_same_stream" if same else "req_aisim_breaks_cross_stream"] += 1
            c["tok_aisim_lost_same_stream" if same else "tok_aisim_lost_cross_stream"] += tt - aa
        if aa > tt:
            c["req_aisim_exceeds"] += 1
        if oo > tt:
            c["req_ours_exceeds"] += 1
            c["tok_ours_extra"] += oo - tt
        if o_lcp[s] < t_lcp[s]:
            c["req_ours_below_trace"] += 1  # impossible by construction
        if per_request is not None:
            per_request.append({"session": lw.session_id, "sid": s, "stream": lw.streams[r.stream].name,
                                "in": r.inp, "out": r.out, "t": r.t, "trace": tt, "aisim": aa,
                                "ours": oo})
    # ext_leaf_block evidence: the trace records nothing about output content; check what it can.
    for s, (nsid, d) in ext.items():
        r, nr = lw.reqs[s], lw.reqs[nsid]
        c["ext_pairs"] += 1
        c["ext_pairs_il"] += s in ext_il
        c["ext_blocks_claimed"] += d - len(r.hashes)
        delta = nr.inp - r.inp
        c["ext_next_delta_lt_out"] += delta < r.out
        # Another request also continues r's full prompt but differs right after it: the trace
        # shows two different continuations, so at most one can be r's output.
        n = len(r.hashes)
        alt = [q for q in reqs if q is not r and q is not nr and len(q.hashes) > n
               and q.hashes[n - 1] == r.hashes[-1] and q.hashes[n] != nr.hashes[n]] if n else []
        c["ext_conflicting_continuation"] += bool(alt)
    c["streams"] += len(lw.streams)
    return c


def load_dump(path: str) -> dict:
    """AISim rows by play id -> {source id: hash_ids}."""
    by_play = defaultdict(dict)
    with open(path, "rb") as f:
        f.readline()
        for line in f:
            row = orjson.loads(line)
            sid = row["request_id"].split(":request:", 1)[1]
            by_play[row["play_id"].split(":play:", 1)[1]][sid] = row["hash_ids"]
    return by_play


def summarize(c: Counter) -> dict:
    n = max(c["requests"], 1)
    t = max(c["tok_trace"], 1)
    return {
        "requests": c["requests"], "streams": c["streams"],
        "hit_rate_trace": c["tok_trace"] / max(c["in_tokens"], 1),
        "hit_rate_aisim": c["tok_aisim"] / max(c["in_tokens"], 1),
        "hit_rate_ours": c["tok_ours"] / max(c["in_tokens"], 1),
        "frac_req_aisim_breaks_trace_prefix": c["req_aisim_breaks"] / n,
        "frac_req_aisim_breaks_trace_prefix_64blk": c["req_aisim_breaks_blk"] / n,
        "frac_trace_shared_tokens_lost_by_aisim": c["tok_aisim_lost"] / t,
        "aisim_breaks_cross_stream_req": c["req_aisim_breaks_cross_stream"],
        "aisim_breaks_same_stream_req": c["req_aisim_breaks_same_stream"],
        "aisim_lost_tokens_cross_stream_frac": c["tok_aisim_lost_cross_stream"] / max(c["tok_aisim_lost"], 1),
        "frac_req_aisim_exceeds_trace": c["req_aisim_exceeds"] / n,
        "frac_req_ours_exceeds_trace": c["req_ours_exceeds"] / n,
        "ours_extra_tokens_frac_of_trace_shared": c["tok_ours_extra"] / t,
        "ours_below_trace": c["req_ours_below_trace"],
        "ext_pairs": c["ext_pairs"], "ext_pairs_il_effective": c["ext_pairs_il"],
        "ext_blocks_claimed": c["ext_blocks_claimed"],
        "ext_next_delta_lt_out": c["ext_next_delta_lt_out"],
        "ext_conflicting_continuation": c["ext_conflicting_continuation"],
        **{k: v for k, v in c.items() if k.startswith("dump_")},
    }


def cmd_stats(a) -> int:
    lines = {int(x) for x in a.lines.split(",")} if a.lines else None
    dump = load_dump(a.aisim_dump) if a.aisim_dump else None
    tot = Counter()
    per = [] if a.per_request else None
    with open(a.trace, "rb") as f:
        for i, line in enumerate(f, 1):
            if lines is not None and i not in lines:
                continue
            if a.every and (i - 1) % a.every:
                continue
            tr = orjson.loads(line)
            rows = dump.get(tr["id"]) if dump is not None else None
            c = session_stats(tr, rows, per)
            tot += c
            if a.verbose:
                print(i, tr["id"][:8], json.dumps(summarize(c)), flush=True)
            tot["sessions"] += 1
            if a.limit and tot["sessions"] >= a.limit:
                break
    res = {"sessions": tot["sessions"], **summarize(tot)}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    if per is not None:
        with open(a.per_request, "w") as f:
            for x in per:
                f.write(json.dumps(x) + "\n")
    return 0


# ------------------------------------------------------------- matched session file


def cmd_matched(a) -> int:
    """Session file with AISim's block identity (from the dump) and no ext_leaf_block."""
    dump = load_dump(a.dump)
    traces = {}
    with open(a.weka, "rb") as f:
        for line in f:
            tr = orjson.loads(line)
            traces[tr["id"]] = tr
    out_lines = []
    cfg = ax.Config()
    meta_in = json.loads(Path(a.session).with_suffix(".meta.json").read_text())
    cfg.max_context = meta_in["max_context"]
    orig = {}
    with open(a.session, "rb") as f:
        for line in f:
            x = orjson.loads(line)
            orig[x["session"]] = x
    for tid, tr in traces.items():
        id_map = {}
        lines = ax.build_session(tr, cfg, hash_check=False, id_map=id_map)
        rows = dump[tid]
        for ln in lines:
            o = orig[ln["session"]]
            # Timing/deps must be exactly the original file's.
            assert [r["id"] for r in o["requests"]] == [r["id"] for r in ln["requests"]]
            node = {}  # (parent node, aisim hash) -> node
            parents, ids = [], []
            for r in o["requests"]:
                hid = rows[id_map[r["id"]]]
                assert len(hid) == math.ceil(r["input_tokens"] / B), (r["id"], len(hid))
                p = -1
                for h in hid:
                    k = (p, h)
                    if k not in node:
                        node[k] = len(parents)
                        parents.append(p)
                        ids.append(len(ids))  # unique per prefix: equal id <=> equal prefix
                    p = node[k]
                r["leaf_block"] = p if hid else None
                r["ext_leaf_block"] = None
            o["block_parents"], o["block_ids"] = parents, ids
            out_lines.append(o)
    if a.order:
        pref = a.order.split(",")
        rank = lambda x: next((i for i, p in enumerate(pref) if x["session"].startswith(p)), len(pref))  # noqa: E731
        out_lines.sort(key=rank)
    with open(a.out, "wb") as f:
        for o in out_lines:
            f.write(orjson.dumps(o) + b"\n")
    meta = dict(meta_in)
    meta["lowering"] = {"block_identity": "aisim-weka-agentx (bin/aisim-weka-lower dump)",
                        "ext_leaf_block": None, "source_session_file": str(a.session),
                        "aisim_dump": str(a.dump), "session_order": a.order}
    Path(a.out).with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"wrote {a.out} ({len(out_lines)} sessions)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats")
    s.add_argument("trace")
    s.add_argument("--lines", help="1-based trace line numbers, comma separated")
    s.add_argument("--every", type=int, default=0, help="take every K-th session")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--aisim-dump")
    s.add_argument("--out")
    s.add_argument("--per-request")
    s.add_argument("-v", "--verbose", action="store_true")
    m = sub.add_parser("matched")
    m.add_argument("weka")
    m.add_argument("dump")
    m.add_argument("session")
    m.add_argument("out")
    m.add_argument("--order", help="comma-separated session-id prefixes, in release order")
    a = ap.parse_args(argv)
    return cmd_stats(a) if a.cmd == "stats" else cmd_matched(a)


if __name__ == "__main__":
    sys.exit(main())
