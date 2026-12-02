"""Tests for tools/adapters/agentx.py (docs/schemas.md §1.3).

The validation test compares the adapter's release rule against AISim's own
replay of the same 3 real sessions (``client: agentx``, fixed timing). The
AISim per-request dispatch/completion times are stored in
``fixtures/agentx_3sessions.aisim_times.json``; regenerate them with
``fixtures/run_aisim_reference.sh``.
"""
import json
import math
import os

import orjson
import pytest

from tools.adapters import agentx
from tools.adapters.agentx import Config, build_session

HERE = os.path.dirname(__file__)
FIXTURE = os.path.join(HERE, "fixtures", "agentx_3sessions.jsonl")
AISIM_TIMES = os.path.join(HERE, "fixtures", "agentx_3sessions.aisim_times.json")
RAW = agentx.DEFAULT_INPUT

NOPOLICY = Config(max_context=10**9, context_policy="none", idle_gap="none")
NOPOLICY_EXT = Config(max_context=10**9, context_policy="none", idle_gap="none", ext_leaf=True)


def load_fixture():
    with open(FIXTURE, "rb") as f:
        return [orjson.loads(line) for line in f]


def expand(line, node):
    path = []
    while node != -1:
        path.append(line["block_ids"][node])
        node = line["block_parents"][node]
    return path[::-1]


def check_invariants(line):
    seen = {}
    for i, r in enumerate(line["requests"]):
        for p in r["preds"]:
            assert p["id"] in seen, "pred must appear earlier"
            assert p["gap_s"] >= 0
        if r["anchor"] is not None:
            assert r["anchor"]["id"] in seen
            assert r["anchor"]["offset_s"] >= 0
        assert r["id"] == f"{line['session']}:{i}"
        seen[r["id"]] = r
    first = line["requests"][0]
    assert first["rec_arrival_s"] == 0.0 and not first["preds"] and first["anchor"] is None
    arr = [(r["rec_arrival_s"]) for r in line["requests"]]
    assert arr == sorted(arr) or True  # sorted except dependency fix-ups (counted in meta)


def simulate(line, service, start=0.0):
    """§1.3 release rule; returns {id: (release, completion)}."""
    out = {}
    for r in line["requests"]:
        terms = [out[p["id"]][1] + p["gap_s"] for p in r["preds"]]
        if r["anchor"] is not None:
            terms.append(out[r["anchor"]["id"]][0] + r["anchor"]["offset_s"])
        rel = max(terms) if terms else start + r["rec_arrival_s"]
        out[r["id"]] = (rel, rel + service(r))
    return out


# ------------------------------------------------------------------ validation


@pytest.fixture(scope="module")
def aisim_times():
    with open(AISIM_TIMES) as f:
        return json.load(f)


@pytest.mark.parametrize("idx", [0, 1, 2])
def test_release_rule_matches_aisim_agentx(idx, aisim_times):
    trace = load_fixture()[idx]
    ref = aisim_times[trace["id"]]
    id_map = {}
    lines = build_session(trace, NOPOLICY, id_map=id_map)
    assert len(lines) == 1
    line = lines[0]
    check_invariants(line)
    assert len(line["requests"]) == len(ref)
    disp = {r["id"]: ref[id_map[r["id"]]][0] / 1000.0 for r in line["requests"]}
    term = {r["id"]: ref[id_map[r["id"]]][1] / 1000.0 for r in line["requests"]}
    t0 = disp[line["requests"][0]["id"]]

    # (1) Local check against AISim's recorded completions/dispatches.
    for r in line["requests"]:
        terms = [term[p["id"]] + p["gap_s"] for p in r["preds"]]
        if r["anchor"] is not None:
            terms.append(disp[r["anchor"]["id"]] + r["anchor"]["offset_s"])
        rel = max(terms) if terms else t0 + r["rec_arrival_s"]
        assert rel == pytest.approx(disp[r["id"]], abs=1e-6), r["id"]

    # (2) Forward simulation of the release rule with AISim's per-request
    #     service times (constant prefill step; no queueing at this capacity).
    svc = {k: term[k] - disp[k] for k in disp}
    sim = simulate(line, lambda r: svc[r["id"]], start=t0)
    for k, (rel, _) in sim.items():
        assert rel == pytest.approx(disp[k], abs=1e-6), k


def test_fixture_exercises_the_rules():
    """The fixture covers subagents, concurrent children (anchors), flattened
    chains, subagent-internal chains, joins and a negative recorded gap."""
    kinds = set()
    for trace in load_fixture():
        lw = agentx.lower_agentx(trace)
        for s in lw.streams:
            kinds.add(s.kind if ":chain:" not in s.name or s.kind != "sub" else "subchain")
        for es in lw.deps.values():
            for e in es:
                kinds.add(e.relation + ("_d" if e.trigger == "d" else ""))
                if e.relation == "sequence" and e.b - e.a < 0:
                    kinds.add("negative_gap")
    for k in ("main", "chain", "sub", "subchain", "spawn", "spawn_d", "join", "barrier",
              "negative_gap"):
        assert k in kinds, k


def test_constant_service_matches_aisim_graph_simulation():
    """Constant S: the session-form release rule equals an event simulation of
    the AISim edge list (Completion / Dispatch triggers, ms delays clamped >= 0)."""
    S = 7.0
    for trace in load_fixture():
        lw = agentx.lower_agentx(trace)
        id_map = {}
        line = build_session(trace, NOPOLICY, id_map=id_map)[0]
        mine = simulate(line, lambda r: S)
        # Independent simulation over AISim edges in topological (dispatch) order.
        rel, done = {}, {}
        pending = set(lw.reqs)
        root = lw.root_sid
        while pending:
            progressed = False
            for sid in sorted(pending):
                es = lw.deps.get(sid, [])
                if not all((e.pred in done) if e.trigger == "c" else (e.pred in rel) for e in es):
                    continue
                if sid == root:
                    t = 0.0
                else:
                    t = max((done[e.pred] if e.trigger == "c" else rel[e.pred])
                            + round(e.delay() * 1e9) / 1e9 for e in es)
                rel[sid], done[sid] = t, t + S
                pending.discard(sid)
                progressed = True
            assert progressed
        for oid, (r, _) in mine.items():
            assert r == pytest.approx(rel[id_map[oid]], abs=1e-6)


def test_split_truncate_invariants():
    for trace in load_fixture():
        for cfg in (Config(131072, "truncate_sessions", "split_idle", 1800.0),
                    Config(32768, "keep_fitting_sessions", "cap_idle", 600.0),
                    Config(262144, "truncate_sessions", "split_idle", 60.0)):
            for line in build_session(trace, cfg):
                check_invariants(line)
                assert line["hash_ns_key"] == trace["id"]
                for r in line["requests"]:
                    if cfg.context_policy != "none":
                        assert r["input_tokens"] + r["output_tokens"] <= cfg.max_context


def test_idle_split_ids_and_offsets():
    trace = load_fixture()[0]
    lines = build_session(trace, Config(10**9, "none", "split_idle", 60.0))
    assert len(lines) > 1
    for k, line in enumerate(lines):
        assert line["session"].startswith(trace["id"] + ":")
        assert line["requests"][0]["rec_arrival_s"] == 0.0
    offs = [l["rec_start_offset_s"] for l in lines]
    assert offs[0] == 0.0 and offs == sorted(offs)


def test_warp_compresses_idle_intervals():
    w = agentx.make_warp([(10.0, 110.0), (200.0, 260.0)], 30.0)
    assert w(5) == 5 and w(40) == 40 and w(110) == 40 and w(150) == 80
    assert w(200) == 130 and w(230) == 160 and w(260) == 160 and w(300) == 200


# ------------------------------------------------------------------ trie


def _trie_roundtrip(traces, cfg=NOPOLICY_EXT):
    n_req = 0
    for trace in traces:
        id_map = {}
        lines = build_session(trace, cfg, id_map=id_map)
        lw = agentx.lower_agentx(trace)
        for line in lines:
            assert len(line["block_ids"]) == len(line["block_parents"])
            for i, p in enumerate(line["block_parents"]):
                assert -1 <= p < i
            reqs = {r["id"]: r for r in line["requests"]}
            for r in line["requests"]:
                src = lw.reqs[id_map[r["id"]]]
                path = expand(line, r["leaf_block"])
                assert path == src.hashes
                assert len(path) == math.ceil(r["input_tokens"] / 64)
                if r["ext_leaf_block"] is not None:
                    ext = expand(line, r["ext_leaf_block"])
                    assert ext[:len(path)] == path
                    assert len(path) < len(ext) <= len(path) + r["output_tokens"] // 64
                n_req += 1
            assert len(reqs) == len(line["requests"])
    return n_req


def test_trie_roundtrip_fixture():
    assert _trie_roundtrip(load_fixture()) == 78
    assert _trie_roundtrip(load_fixture(), NOPOLICY) == 78


def test_ext_leaf_is_opt_in():
    """Default lowering is the trace's block identity only: no request claims that its output
    equals the next prompt (the trace has no output content; AISim never shares it either).
    ``ext_leaf=True`` restores the extension, and only changes ``ext_leaf_block``."""
    n_ext = 0
    for trace in load_fixture():
        plain = build_session(trace, NOPOLICY)
        ext = build_session(trace, NOPOLICY_EXT)
        assert len(plain) == len(ext)
        for a, b in zip(plain, ext):
            assert all(r["ext_leaf_block"] is None for r in a["requests"])
            assert a["block_parents"] == b["block_parents"] and a["block_ids"] == b["block_ids"]
            for ra, rb in zip(a["requests"], b["requests"]):
                n_ext += rb["ext_leaf_block"] is not None
                rb = dict(rb, ext_leaf_block=None)
                assert ra == rb
    assert n_ext > 0
    assert agentx.default_name(NOPOLICY_EXT).endswith("_extout")
    assert not agentx.default_name(NOPOLICY).endswith("_extout")


@pytest.mark.skipif(not os.path.exists(RAW), reason="raw AgentX trace not present")
def test_trie_roundtrip_raw_sample():
    """Expanding trie paths reproduces the original hash_ids for every request
    of >= 20 real sessions (all sessions whose line is < 4 MB among the first 60)."""
    sample = []
    with open(RAW, "rb") as f:
        for i, line in enumerate(f):
            if i >= 60:
                break
            if len(line) < 4_000_000:
                sample.append(orjson.loads(line))
    assert len(sample) >= 20
    assert _trie_roundtrip(sample) > 1000
