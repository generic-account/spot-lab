"""PP stage-event reference (tools/pp_reference): pp.md §8.3 deterministic fixtures,
the §8.4 closed form, workload generators and the compare.py gate."""
import copy
import json

import pytest

from tools.pp_reference import dispatch_rows, parse, run_spec, wire_bytes
from tools.pp_reference import compare as C
from tools.pp_reference.__main__ import main as run_main
from tools.pp_reference.invariants import check as check_invariants
from tools.pp_reference.sim import Entry, Req, Sim
from tools.pp_reference.workloads import CAPTURE_SIZES, CASES, all_cases

TAU = 1.0


def spec(P=4, Q=None, cap=4, sched_cap=None, thr=0, blocks=10_000, bs=4, tau=TAU,
         arrivals=(), net=None, stage=None, **extra):
    d = {"case": "t", "pipeline": {"P": P, "Q": P if Q is None else Q},
         "budgets": {"max_num_batched_tokens": cap, "max_num_scheduled_tokens": sched_cap,
                     "long_prefill_token_threshold": thr},
         "kv": {"num_blocks": blocks, "block_size": bs},
         "stage_time": stage or {"kind": "constant", "tau": tau},
         "network": net or {}, "arrivals": list(arrivals)}
    d.update(extra)
    return d


def arr(id, t, prompt, output=1, **kw):
    return {"id": id, "t": t, "prompt": prompt, "output": output, **kw}


def run(d):
    s = run_spec(parse(d))
    assert check_invariants(s.records()) == []
    s.kv.check()
    return s


def retires(s):
    return [b.retire_t for b in s.batches]


def req(s, rid):
    return next(r for r in s.request_records() if r["id"] == rid)


def entries(s):
    return [[(e.req.id, e.start, e.count) for e in b.entries] for b in s.batches]


# ---- §8.3 deterministic fixtures ------------------------------------------------
def test_four_equal_chunks_retire_4_to_7_tau():
    s = run(spec(P=4, cap=4, arrivals=[arr("a", 0.0, 16)]))
    assert entries(s) == [[("a", 0, 4)], [("a", 4, 4)], [("a", 8, 4)], [("a", 12, 4)]]
    assert [b.submit_t for b in s.batches] == [0.0] * 4
    assert retires(s) == [4 * TAU, 5 * TAU, 6 * TAU, 7 * TAU]
    assert req(s, "a")["ttft"] == 7 * TAU


def test_eight_equal_chunks_retire_4_to_11_tau():
    s = run(spec(P=4, cap=4, arrivals=[arr("a", 0.0, 32)]))
    assert retires(s) == [k * TAU for k in range(4, 12)]
    # slots reopen at retirement: batch 5 is submitted when batch 1 retires
    assert [b.submit_t for b in s.batches] == [0.0] * 4 + [4.0, 5.0, 6.0, 7.0]
    assert req(s, "a")["ttft"] == 11 * TAU


def test_270k_prompt_33_chunks_48_tau():
    s = run(spec(P=16, cap=8192, blocks=20_000, bs=16, arrivals=[arr("a", 0.0, 270_336)]))
    assert len(s.batches) == 33
    assert all(b.entries[0].count == 8192 for b in s.batches)
    assert retires(s) == [k * TAU for k in range(16, 49)]
    assert req(s, "a")["ttft"] == 48 * TAU


def test_link_bound_three_stages_retire_every_2x():
    x = 1.0
    s = run(spec(P=3, cap=4, tau=0.0, net={"hop_latency_s": x}, arrivals=[arr("a", 0.0, 24)]))
    assert retires(s)[:3] == [2 * x, 4 * x, 6 * x]
    gaps = [b - a for a, b in zip(retires(s), retires(s)[1:])]
    assert gaps == [2 * x] * (len(s.batches) - 1)
    # the middle stage alternates receive and send
    mid = []
    for b in s.batches[:3]:
        mid += [("recv", b.hops[0]["start"], b.hops[0]["end"]),
                ("send", b.hops[1]["start"], b.hops[1]["end"])]
    assert mid == [("recv", 0, 1), ("send", 1, 2), ("recv", 2, 3), ("send", 3, 4),
                   ("recv", 4, 5), ("send", 5, 6)]


LLAMA_NET = {"hop_latency_s": 100e-6, "link_rate_Bps": 2.5e9, "tensors": 2, "hidden": 8192,
             "dtype_bytes": 2}


def test_llama70b_pp2_wire_bytes_padded_vs_eager():
    e9 = [Entry(None, 0, 10, 1, "decode", 0, 1) for _ in range(9)]
    g = parse(spec(P=2, net={**LLAMA_NET, "cudagraph": {"mode": "full_and_piecewise",
                                                         "capture_sizes": CAPTURE_SIZES}})).net
    assert dispatch_rows(g, e9) == (16, "full")
    assert wire_bytes(g, 16) == 524_288
    eager = parse(spec(P=2, net={**LLAMA_NET, "cudagraph": {"mode": "eager"}})).net
    assert dispatch_rows(eager, e9) == (9, "eager")
    assert wire_bytes(eager, 9) == 294_912

    # integrated: nine requests prefill together, then one 9-row uniform decode batch
    for mode, rows, nbytes in (("full_and_piecewise", 16, 524_288), ("eager", 9, 294_912)):
        net = {**LLAMA_NET, "cudagraph": {"mode": mode, "capture_sizes": CAPTURE_SIZES}}
        s = run(spec(P=2, cap=2048, net=net, arrivals=[arr(f"r{i}", 0.0, 4, 2) for i in range(9)]))
        dec = s.batches[1]
        assert dec.scheduled_tokens == 9 and all(e.kind == "decode" for e in dec.entries)
        assert dec.rows == rows
        h = dec.hops[0]
        assert h["wire_bytes"] == nbytes
        assert h["end"] - h["start"] == pytest.approx(100e-6 + nbytes / 2.5e9, rel=1e-12)


def test_cap10_carries_unscheduled_prompt_positions():
    s = run(spec(P=2, cap=10, arrivals=[arr(n, 0.0, 6) for n in "ABC"]))
    assert all(b.scheduled_tokens <= 10 for b in s.batches)
    assert entries(s)[:2] == [[("A", 0, 6), ("B", 0, 4)], [("B", 4, 2), ("C", 0, 6)]]
    # B's carried positions enter the second batch while the first is in flight
    assert s.batches[1].submit_t == 0.0 < s.batches[0].retire_t


def test_twenty_token_prompt_two_chunks_then_threshold():
    s = run(spec(P=2, cap=16, sched_cap=10, thr=4, arrivals=[arr("a", 0.0, 20)]))
    assert entries(s) == [[("a", 0, 10)], [("a", 10, 10)]]  # alone: threshold off
    s = run(spec(P=2, cap=16, sched_cap=10, thr=4,
                 arrivals=[arr("a", 0.0, 20), arr("b", 0.0, 20)]))
    assert entries(s)[:2] == [[("a", 0, 4), ("b", 0, 4)], [("a", 4, 4), ("b", 4, 4)]]
    assert all(e[2] <= 4 for b in entries(s) for e in b)
    assert all(b.scheduled_tokens <= 10 for b in s.batches)
    # the threshold binds while a request is merely waiting, too
    s = run(spec(P=2, Q=1, cap=16, sched_cap=10, thr=4,
                 arrivals=[arr("a", 0.0, 20), arr("b", 0.5, 20)]))
    first_with_b_waiting = s.batches[1]
    assert first_with_b_waiting.submit_t == 2.0
    assert [(e.req.id, e.count) for e in first_with_b_waiting.entries] == [("a", 4), ("b", 4)]
    # input cap alone (scheduled cap defaults to it)
    s = run(spec(P=2, cap=16, arrivals=[arr("a", 0.0, 20)]))
    assert entries(s) == [[("a", 0, 16)], [("a", 16, 4)]]


def _kv_pressure_spec():
    # bs 4, 5 blocks. A (4+4) runs first; B (16+2) spans two in-flight chunks and is
    # the FCFS tail; C waits behind.
    return spec(P=3, cap=8, blocks=5, bs=4, arrivals=[
        arr("A", 0.0, 4, 4), arr("B", 0.1, 16, 2), arr("C", 0.2, 2, 1)])


def test_kv_pressure_pinned_tail_stalls_then_preempts_and_recomputes():
    s = run(_kv_pressure_spec())
    ev = [(x["t"], x["event"], x.get("req")) for x in s.sched_log]
    # B's two chunks keep their own ids, offsets and pins while both are in flight
    b1, b2 = s.batches[1], s.batches[2]
    assert [(e.req.id, e.start, e.count, e.pinned_blocks) for e in b1.entries] == [("B", 0, 8, 2)]
    assert [(e.req.id, e.start, e.count, e.pinned_blocks) for e in b2.entries] == [("B", 8, 8, 4)]
    assert b1.submit_t == b2.submit_t == 0.1
    # A's growth stalls while the tail B is pinned: no preemption, no admission
    assert (3.0, "stall", "A") in ev and (4.0, "stall", "A") in ev
    assert not any(e in ("preempt", "admit") and 0.1 < t < 5.0 for t, e, _ in ev)
    assert not any(b.submit_t in (3.0, 4.0) for b in s.batches)
    # after B's last chunk retires (unpinned), the retry preempts it
    assert (5.0, "preempt", "B") in ev
    assert [(e.req.id, e.start, e.count) for e in s.batches[3].entries] == [("A", 4, 1)]
    # B recomputes from its own committed prefix that survived (12 of 16 tokens;
    # A's growth evicted only B's unpinned tail block) and keeps its first token
    assert (14.0, "admit", "B") in ev
    assert [(e.req.id, e.start, e.count) for e in s.batches[6].entries] == [("B", 12, 5)]
    rb = req(s, "B")
    assert rb["token_times"] == [5.0, 17.0] and rb["preemptions"] == 1
    assert req(s, "A")["token_times"] == [3.0, 8.0, 11.0, 14.0]
    assert req(s, "C")["token_times"] == [20.0]
    # no leaked references or reservations
    assert s.kv.num_free == 5 and all(blk.ref == 0 for blk in s.kv.blocks)


def test_stall_skips_waiting_admissions_in_that_batch():
    sim = Sim(parse(spec(P=2, cap=8, blocks=6, bs=4)))
    kv = sim.kv
    a = Req("A", 0.0, 12, 1, state="running", scheduled=4, committed=4, blocks=kv.allocate(1))
    b = Req("B", 0.0, 16, 1, state="running", scheduled=8, blocks=kv.allocate(4), inflight=1)
    c = Req("C", 0.0, 2, 1, state="waiting")
    sim.running, sim.waiting = [a, b], type(sim.waiting)([c])
    assert kv.num_free == 1  # C alone would fit
    assert sim.form_batch() == []  # A needs 2, tail B pinned: stall, C skipped
    assert sim.waiting[0] is c and c.state == "waiting" and b.state == "running"
    assert sim.sched_log[-1]["event"] == "stall"


def test_timeout_with_final_chunk_in_flight():
    base = spec(P=4, cap=4, blocks=10, arrivals=[arr("A", 0.0, 16, 3)])
    ref = run(base)
    timed = copy.deepcopy(base)
    timed["arrivals"][0]["timeout_s"] = 5.5  # chunks 3 and 4 (final) still in flight
    s = run(timed)
    # unchanged physical timing for already submitted entries, nothing new submitted
    assert entries(s) == entries(ref)[:4]
    assert retires(s) == retires(ref)[:4] == [4.0, 5.0, 6.0, 7.0]
    assert [b.hops for b in s.batches] == [b.hops for b in ref.batches[:4]]
    r = req(s, "A")
    assert r["status"] == "cancelled" and r["token_times"] == [] and r["ttft"] is None
    # prefixes published only for positions committed before the cancel (8 tokens)
    assert set(s.kv.cached) == {("r", "A", 0), ("r", "A", 1)}
    assert not any(x["event"] in ("finish", "admit") and x["t"] > 5.5 for x in s.sched_log)
    # pins released at the final retirement
    assert s.kv.num_free == 10


# ---- §8.4 closed form ------------------------------------------------------------
@pytest.mark.parametrize("P,tau,x", [(2, 1.0, 0.25), (4, 0.5, 0.1), (3, 0.2, 0.7), (1, 1.0, 5.0)])
def test_single_dependent_decode_tpot_closed_form(P, tau, x):
    s = run(spec(P=P, cap=64, tau=tau, net={"hop_latency_s": x}, arrivals=[arr("a", 0.0, 8, 5)]))
    r = req(s, "a")
    want = P * tau + (P - 1) * x
    assert r["ttft"] == pytest.approx(want)
    assert r["itl"] == pytest.approx([want] * 4)


# ---- other §3.2 semantics -------------------------------------------------------------
def test_hop_priced_at_start_rate_including_a_tie():
    # stage-0 compute of batch 1 ends at t=1, exactly when the rate drops: that hop
    # uses the new rate; a hop started earlier keeps its start rate.
    net = {"hop_latency_s": 0.0, "link_rate_Bps": 1e6, "rate_schedule": [[1.0, 2.5e5]],
           "tensors": 1, "hidden": 1000, "dtype_bytes": 1}
    s = run(spec(P=2, cap=1000, net=net, arrivals=[arr("a", 0.0, 1000, 1)]))
    h = s.batches[0].hops[0]
    assert h["start"] == 1.0 and h["rate_Bps"] == 2.5e5 and h["end"] == pytest.approx(5.0)
    net["rate_schedule"] = [[1.5, 2.5e5]]
    s = run(spec(P=2, cap=1000, net=net, arrivals=[arr("a", 0.0, 1000, 1)]))
    h = s.batches[0].hops[0]
    assert h["rate_Bps"] == 1e6 and h["end"] == pytest.approx(2.0)


def test_prefix_hits_only_on_committed_positions():
    pre = {"id": "sys", "len": 64}
    s = run(spec(P=2, cap=64, bs=16, arrivals=[
        arr("A", 0.0, 64, 1, prefix=pre), arr("B", 0.5, 64, 1, prefix=pre),
        arr("C", 3.0, 64, 1, prefix=pre)]))
    cached = {x["req"]: x["cached"] for x in s.sched_log if x["event"] == "admit"}
    assert cached == {"A": 0, "B": 0, "C": 48}  # B arrives while A is in flight


def test_block_on_head_loop_defers_arrivals_until_retirement():
    d = spec(P=2, Q=2, cap=64, arrivals=[arr("A", 0.0, 4, 1), arr("B", 0.5, 4, 1)])
    assert [b.submit_t for b in run(d).batches] == [0.0, 0.5]
    d["engine"] = {"loop": "block_on_head"}
    assert [b.submit_t for b in run(d).batches] == [0.0, 2.0]


def test_q_plus_one_is_depth_only():
    s = run(spec(P=4, Q=5, cap=4, arrivals=[arr("a", 0.0, 32)]))
    assert entries(s) == entries(run(spec(P=4, cap=4, arrivals=[arr("a", 0.0, 32)])))
    assert [b.submit_t for b in s.batches][:5] == [0.0] * 5
    assert retires(s) == [k * TAU for k in range(4, 12)]


def test_rejects_sequences_that_can_never_fit():
    s = run(spec(P=2, blocks=4, bs=4, arrivals=[arr("big", 0.0, 16, 1), arr("ok", 0.0, 4, 1)]))
    assert req(s, "big")["status"] == "rejected"
    assert req(s, "ok")["status"] == "finished"


# ---- workloads and the comparison gate -----------------------------------------------
@pytest.fixture(scope="module")
def small_traces():
    out = {}
    for d in all_cases(scale=0.25) + all_cases(scale=0.25, q_plus_one=True):
        s = run_spec(parse(d))
        out[d["case"]] = (d, s, s.records())
    return out


def test_workload_cases_cover_section_8_3(small_traces):
    assert set(CASES) == {"staggered", "bursty", "mixed_chunks", "sparse", "saturated",
                          "link_bound", "closed_loop", "long_prompt"}
    for name, (d, s, recs) in small_traces.items():
        assert check_invariants(recs) == [], name
        s.kv.check()
        assert s.kv.num_free == d["kv"]["num_blocks"], name
        summ = s.summary()
        assert summ["finished"] == len(s.reqs) and summ["mean_fifo_depth"] <= d["pipeline"]["Q"]


def test_workload_regimes(small_traces):
    _, lb, _ = small_traces["link_bound"]
    # x > P * tau for every batch, and the hops dominate stage occupancy
    assert all(h["duration"] > lb.P * b.tau for b in lb.batches for h in b.hops)
    summ = lb.summary()
    assert min(summ["hop_busy_frac"]) > max(summ["stage_busy_frac"])
    _, lp, _ = small_traces["long_prompt"]
    assert all(r["prompt"] >= 262_144 and r["long_prompt"] for r in lp.request_records())
    # prompt overlap: several chunks of one prompt in flight at once
    sp = small_traces["sparse"][1]
    assert any(len({id(b) for b in sp.batches if b.submit_t <= t < b.retire_t}) > 1
               for t in [b.submit_t for b in sp.batches])
    # closed loop generated its own arrivals
    cl = small_traces["closed_loop"][1]
    assert len(cl.reqs) == 24 * 2


def test_compare_reference_against_itself(small_traces):
    for name, (_, _, recs) in small_traces.items():
        t = C.Trace(recs)
        g = C.gate(t, t)
        assert g["passed"], name
        assert C.compare_events(t, t)["equal"]
    lp = C.Trace(small_traces["long_prompt"][2])
    g = C.gate(lp, lp)
    assert g["strata"]["ttft_long"]["applicable"] and not g["strata"]["ttft"]["applicable"]


def _scaled(recs, ttft_f=1.0, itl_f=1.0):
    out = copy.deepcopy(recs)
    for r in out:
        if r["type"] == "request" and r["ttft"] is not None:
            r["ttft"] *= ttft_f
            r["itl"] = [x * itl_f for x in r["itl"]]
    return out


def test_compare_gate_thresholds(small_traces):
    recs = small_traces["staggered"][2]
    ref = C.Trace(recs)
    assert C.gate(ref, C.Trace(_scaled(recs, 1.05, 1.05)))["passed"]
    g = C.gate(ref, C.Trace(_scaled(recs, 1.2)))
    assert not g["passed"] and not g["strata"]["ttft"]["passed"] and g["strata"]["itl"]["passed"]
    g = C.gate(ref, C.Trace(_scaled(recs, 1.0, 0.85)))
    assert not g["strata"]["itl"]["passed"]
    # a missing request is a failure, not a silent skip
    dropped = [r for r in recs if not (r["type"] == "request" and r["id"] == "r0")]
    assert not C.gate(ref, C.Trace(dropped))["passed"]
    # event comparison catches a one-byte and a timing difference
    bad = copy.deepcopy(recs)
    b = next(r for r in bad if r["type"] == "batch" and r["hops"])
    b["hops"][0]["wire_bytes"] += 1
    b["retire_t"] += 1e-3
    ev = C.compare_events(ref, C.Trace(bad))
    assert not ev["equal"] and ev["num_mismatches"] == 2


def test_cli_run_and_compare(tmp_path, small_traces):
    d = small_traces["sparse"][0]
    (tmp_path / "specs").mkdir()
    (tmp_path / "specs" / "sparse.json").write_text(json.dumps(d))
    (tmp_path / "specs" / "fix.toml").write_text(
        'case = "fix"\n[pipeline]\nP = 4\n[budgets]\nmax_num_batched_tokens = 4\n'
        '[kv]\nnum_blocks = 100\nblock_size = 4\n[stage_time]\nkind = "constant"\ntau = 1.0\n'
        '[[arrivals]]\nid = "a"\nt = 0.0\nprompt = 16\noutput = 1\n')
    specs = [str(p) for p in sorted((tmp_path / "specs").iterdir())]
    assert run_main([*specs, "--out", str(tmp_path / "ref")]) == 0
    assert run_main([*specs, "--out", str(tmp_path / "sim")]) == 0
    fix = C.read_jsonl(tmp_path / "ref" / "fix.jsonl")
    assert [b["retire_t"] for b in fix if b["type"] == "batch"] == [4.0, 5.0, 6.0, 7.0]
    rc = C.main([str(tmp_path / "ref"), str(tmp_path / "sim"), "--events", "--invariants",
                 "--sim-format", "spotlab", "--json", str(tmp_path / "rep.json")])
    assert rc == 0
    rep = json.loads((tmp_path / "rep.json").read_text())
    assert {g["case"] for g in rep} == {"fix", "sparse"}
    # a perturbed simulator trace fails with exit status 1
    sim = tmp_path / "sim" / "sparse.jsonl"
    sim.write_text("".join(json.dumps(r) + "\n" for r in _scaled(C.read_jsonl(sim), 1.5)))
    assert C.main([str(tmp_path / "ref"), str(tmp_path / "sim")]) == 1
    # the adapter refuses unmapped record types
    sim.write_text(json.dumps({"type": "rust_batch"}) + "\n")
    with pytest.raises(ValueError):
        C.load_trace(sim, "spotlab")
