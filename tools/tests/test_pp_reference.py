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
    d["budgets"].update(extra.pop("budgets_extra", {}))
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


def _decodes(n):
    return [Entry(None, 0, 0, 10, 1, "decode", 0, True) for _ in range(n)]


def _net(mode, max_seqs=256, cap=2048, **g):
    return parse(spec(P=2, cap=cap, budgets_extra={"max_num_seqs": max_seqs},
                      net={**LLAMA_NET, "cudagraph": {"mode": mode, **g}})).net


def test_graph_dispatch_full_key_cap_and_default_max_capture_size():
    # default sizes: max capture = min(2 * max_num_seqs, 512) capped at the input cap
    assert _net("full_and_piecewise").max_capture_size == 512
    assert _net("full_and_piecewise", max_seqs=64).max_capture_size == 128
    assert _net("full_and_piecewise", cap=100).max_capture_size == 100
    # FULL needs a key with padded size <= max_num_seqs; otherwise PIECEWISE
    assert dispatch_rows(_net("full_and_piecewise", max_seqs=16), _decodes(9)) == (16, "full")
    assert dispatch_rows(_net("full_and_piecewise", max_seqs=12), _decodes(9)) == (16, "piecewise")
    assert dispatch_rows(_net("full_decode_only", max_seqs=12), _decodes(9)) == (9, "eager")
    # above the max capture size: eager with the scheduled rows
    assert dispatch_rows(_net("full_and_piecewise", max_seqs=4), _decodes(9)) == (9, "eager")
    mixed = [Entry(None, 0, 0, 0, 7, "prefill", 0, False)] + _decodes(2)
    assert dispatch_rows(_net("full_and_piecewise"), mixed) == (16, "piecewise")


LLAMA_NET = {"hop_latency_s": 100e-6, "link_rate_Bps": 2.5e9, "tensors": 2, "hidden": 8192,
             "dtype_bytes": 2}


def test_llama70b_pp2_wire_bytes_padded_vs_eager():
    e9 = _decodes(9)
    g = parse(spec(P=2, cap=2048, net={**LLAMA_NET, "cudagraph": {
        "mode": "full_and_piecewise", "capture_sizes": CAPTURE_SIZES}})).net
    assert dispatch_rows(g, e9) == (16, "full")
    assert wire_bytes(g, 16) == 524_288
    eager = parse(spec(P=2, cap=2048, net={**LLAMA_NET, "cudagraph": {"mode": "eager"}})).net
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
    # bs 4, 5 blocks. A (4+4) runs first; B (16+2) spans three in-flight batches and
    # is the FCFS tail; C (arrives during the engine block) waits behind.
    return spec(P=3, cap=8, blocks=5, bs=4, arrivals=[
        arr("A", 0.0, 4, 4), arr("B", 0.0, 16, 2), arr("C", 0.5, 2, 1)])


def test_kv_pressure_preempts_in_flight_tail_with_stale_drain():
    """pp.md §8.3 KV row as amended by §3.3 A3."""
    s = run(_kv_pressure_spec())
    ev = [(x["t"], x["event"], x.get("req")) for x in s.sched_log]
    # B's prompt spans in-flight batches 0..2, each entry with its own offsets
    assert entries(s)[:3] == [[("A", 0, 4), ("B", 0, 4)], [("B", 4, 8)], [("B", 12, 4)]]
    assert [b.submit_t for b in s.batches[:3]] == [0.0, 0.0, 0.0]
    # A's growth at t=3 preempts the tail B although B has two batches in flight;
    # B's blocks are freed immediately and A grows into them
    assert (3.0, "preempt", "B") in ev
    pre = next(x for x in s.sched_log if x["event"] == "preempt")
    assert pre["stale_inflight"] == 2
    assert entries(s)[3] == [("A", 4, 1)] and s.batches[3].submit_t == 3.0
    # no waiting admission in the batch that preempted (C would fit), C next batch
    assert not any(e == "admit" and t == 3.0 for t, e, _ in ev)
    assert (4.0, "admit", "C") in ev
    # B's in-flight outputs return stale and drain; the stale final prompt chunk
    # still delivers B's first token
    assert [e.stale for e in s.batches[1].entries + s.batches[2].entries] == [True, True]
    assert s.batches[2].retire_t == 5.0
    rb = req(s, "B")
    assert rb["token_times"][0] == 5.0
    # not re-admitted before the drain (t=5), even when C is admitted at t=4
    readmit = [t for t, e, r in ev if e == "admit" and r == "B"][1]
    assert readmit >= 5.0
    # recompute from B's surviving schedule-time-published prefix (blocks 0-1;
    # A and C reused the freed blocks 3 and 2), no duplicate tokens
    assert readmit == 12.0
    assert entries(s)[7:] == [[("B", 8, 8)], [("B", 16, 1)]]
    assert rb["token_times"] == [5.0, 16.0] and rb["preemptions"] == 1
    assert req(s, "A")["token_times"] == [3.0, 6.0, 9.0, 12.0]
    assert req(s, "C")["token_times"] == [7.0]
    # no leaked blocks
    assert s.kv.num_free == 5 and all(blk.ref == 0 for blk in s.kv.blocks)


def _unit_sim(blocks):
    sim = Sim(parse(spec(P=2, cap=8, blocks=blocks, bs=4)))
    return sim, sim.kv


def test_preemption_ignores_in_flight_work_and_skips_waiting_pass():
    sim, kv = _unit_sim(6)
    a = Req("A", 0.0, 12, 1, state="running", scheduled=4, committed=4, blocks=kv.allocate(1))
    b = Req("B", 0.0, 16, 1, state="running", scheduled=8, blocks=kv.allocate(4), inflight=1)
    c = Req("C", 0.0, 2, 1, state="waiting")
    sim.running, sim.waiting = [a, b], type(sim.waiting)([c])
    got = sim.form_batch()  # A needs 2 blocks, 1 free: preempt in-flight tail B
    assert [(e.req.id, e.start, e.count) for e in got] == [("A", 4, 8)]
    assert b.state == "waiting" and b.stale == 1 and b.blocks == [] and b.gen == 1
    assert list(sim.waiting) == [b, c]  # preempted at the head; C not admitted
    # while B's stale output is in flight it is skipped, and C behind it admitted
    got = sim.form_batch()
    assert [e.req.id for e in got] == ["C"] and sim.waiting[0] is b


def test_self_preemption_ends_the_running_pass():
    sim, kv = _unit_sim(2)
    x = Req("X", 0.0, 4, 2, state="running", scheduled=4, committed=4, blocks=kv.allocate(1))
    x.out_times = [1.0]  # needs its decode
    a = Req("A", 0.0, 8, 1, state="running", scheduled=4, committed=4, blocks=kv.allocate(1))
    sim.running = [a, x]
    # A (head) needs 1 block, 0 free: tail X preempted, A grows; X never scheduled
    got = sim.form_batch()
    assert [e.req.id for e in got] == ["A"] and x.state == "waiting"
    sim2, kv2 = _unit_sim(2)
    p = Req("P", 0.0, 4, 2, state="running", scheduled=4, committed=4, blocks=kv2.allocate(1))
    p.out_times = [1.0]
    q = Req("Q", 0.0, 4, 2, state="running", scheduled=4, committed=4, blocks=kv2.allocate(1))
    q.out_times = [1.0]
    sim2.running = [p, q]
    kv2.allocate(0)
    # both need a block, none free: P preempts Q (tail) and grows; then the pass ends
    assert [e.req.id for e in sim2.form_batch()] == ["P"]
    # now P is alone and the tail: growing past capacity preempts itself, pass ends
    sim3, kv3 = _unit_sim(1)
    r = Req("R", 0.0, 4, 2, state="running", scheduled=4, committed=4, blocks=kv3.allocate(1))
    r.out_times = [1.0]
    w = Req("W", 0.0, 1, 1, state="waiting")
    sim3.running, sim3.waiting = [r], type(sim3.waiting)([w])
    assert sim3.form_batch() == []
    assert list(sim3.waiting) == [r, w] and kv3.num_free == 1  # W skipped too


def test_timeout_with_final_chunk_in_flight():
    """pp.md §8.3 timeout row with §3.3 A4/A5: blocks freed at cancel."""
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
    # publication happened at schedule time only; nothing published after the cancel
    assert all(t == 0.0 for t, _ in s.publish_log) and len(s.publish_log) == 4
    assert not any(x["event"] in ("finish", "admit") and x["t"] > 5.5 for x in s.sched_log)
    # blocks freed at cancel, while two entries are still in flight
    cancel = next(x for x in s.sched_log if x["event"] == "cancel")
    assert cancel["t"] == 5.5 and cancel["inflight"] == 2 and cancel["free_after"] == 10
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


def test_prefix_published_at_schedule_time():
    """§3.3 A4: B hits A's blocks at t=0 while A's batch is still in flight."""
    pre = {"id": "sys", "len": 64}
    s = run(spec(P=2, Q=2, cap=64, bs=16, arrivals=[
        arr("A", 0.0, 64, 1, prefix=pre), arr("B", 0.0, 64, 1, prefix=pre)]))
    cached = {x["req"]: (x["t"], x["cached"]) for x in s.sched_log if x["event"] == "admit"}
    assert cached == {"A": (0.0, 0), "B": (0.0, 48)}  # hit capped at num_tokens-1, aligned
    assert entries(s) == [[("A", 0, 64)], [("B", 48, 16)]]


def test_engine_loop_blocks_on_head_and_empty_schedules_take_a_slot():
    d = spec(P=2, Q=2, cap=64, arrivals=[arr("A", 0.0, 4, 1), arr("B", 0.5, 4, 1)])
    # default vLLM loop: the empty schedule fills the queue, B waits for A's retirement
    s = run(d)
    assert [b.submit_t for b in s.batches] == [0.0, 2.0]
    assert any(x["event"] == "empty_slot" and x["t"] == 0.0 for x in s.sched_log)
    # pre-amendment refill-on-events loop (sensitivity)
    d["engine"] = {"loop": "refill_on_events"}
    assert [b.submit_t for b in run(d).batches] == [0.0, 0.5]
    # four equal chunks: one empty slot at each of the retirements at 4, 5, 6 tau
    s = run(spec(P=4, cap=4, arrivals=[arr("a", 0.0, 16)]))
    assert [x["t"] for x in s.sched_log if x["event"] == "empty_slot"] == [4.0, 5.0, 6.0]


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


def test_zero_duration_compute_tied_with_timeout_commits_nothing():
    """§6.2: completions, then settle (timeouts), then starts. The last hop lands at t=1,
    exactly when A times out; with tau = 0 the receiver's compute would finish at t=1 too,
    but it may only start after the timeout settled, so A commits no token. The batch
    keeps its physical timing (A5)."""
    s = run(spec(P=2, cap=64, tau=0.0, net={"hop_latency_s": 1.0},
                 arrivals=[arr("a", 0.0, 4, 1, timeout_s=1.0)]))
    r = req(s, "a")
    assert r["status"] == "cancelled" and r["token_times"] == [] and r["ttft"] is None
    assert retires(s) == [1.0]
    assert s.batches[0].compute[1] == [1.0, 1.0]
    # without the timeout the same batch delivers its token at t=1
    s = run(spec(P=2, cap=64, tau=0.0, net={"hop_latency_s": 1.0}, arrivals=[arr("a", 0.0, 4, 1)]))
    assert req(s, "a")["token_times"] == [1.0]


def _one_token_ref():
    return run(spec(P=4, cap=4, arrivals=[arr("a", 0.0, 16)])).records()


def test_gate_fails_on_empty_or_unfinished_simulator_trace():
    """A request completed in the reference (one token, so no ITL) but missing or unfinished
    in the simulator fails the gate instead of passing on empty strata."""
    ref = C.Trace(_one_token_ref())
    g = C.gate(ref, C.Trace([{"type": "meta", "P": 4}]))
    assert not g["passed"] and not g["strata"]["ttft"]["passed"]
    assert g["strata"]["completion"]["incomplete"] == [
        {"id": "a", "why": "missing", "ref_tokens": 1, "ref_status": "finished"}]
    unfinished = _one_token_ref()
    for r in unfinished:
        if r["type"] == "request":
            r.update(token_times=[], ttft=None, itl=[], status="cancelled")
    assert not C.gate(ref, C.Trace(unfinished))["passed"]
    assert C.gate(ref, C.Trace(_one_token_ref()))["passed"]


def test_spotlab_adapter_maps_rust_trace():
    """SPOTLAB_PP_TRACE `kind` records (spotlab/src/driver/pp.rs) map onto pp_trace.v1."""
    d = spec(P=2, cap=4, arrivals=[arr("a", 0.0, 8, 2)])
    raw = [
        {"kind": "batch", "pool": 0, "worker_id": 0, "seq": 0, "submit": 0.0, "tau": 1.0,
         "entries": [["0/a", 1, 0, 4]],
         "hops": [{"boundary": 0, "start": 1.0, "end": 1.5, "wire_bytes": 8}], "retire": 2.5},
        {"kind": "batch", "pool": 0, "worker_id": 0, "seq": 1, "submit": 0.0, "tau": 1.0,
         "entries": [["0/a", 1, 4, 4]],
         "hops": [{"boundary": 0, "start": 2.0, "end": 2.5, "wire_bytes": 8}], "retire": None},
        {"kind": "request", "request_id": "0/a", "arrival": 0.0, "token_times": [3.5, 6.0],
         "ttft": 3.5, "itl": [2.5]},
    ]
    # P/D hand-off lines (per-leg bytes for the P/D gate) are not pp_trace.v1: dropped.
    handoff = {"kind": "handoff", "request_id": "0/a", "start": 2.5, "end": 3.0, "bytes": 8,
               "outcome": "delivered", "legs": []}
    assert C.adapt_spotlab(raw + [handoff], d) == C.adapt_spotlab(raw, d)
    recs = C.adapt_spotlab(raw, d)
    meta = recs[0]
    assert meta["type"] == "meta" and meta["P"] == 2 and meta["budgets"] == d["budgets"]
    assert "batch.compute" in meta["missing_fields"] and "request.prompt" in meta["missing_fields"]
    b0 = recs[1]
    assert b0["entries"] == [{"req": "a", "attempt": 0, "start": 0, "count": 4}]
    assert b0["scheduled_tokens"] == 4 and b0["compute"] == [[0.0, 1.0], [1.5, 2.5]]
    assert recs[2]["retire_t"] is None
    r = recs[3]
    assert r["id"] == "a" and r["prompt"] == 8 and r["status"] == "finished" and r["itl"] == [2.5]
    t = C.Trace(recs)  # a dropped batch does not break the summary
    assert t.dropped_batches == 1 and t.summary["num_batches"] == 1
    with pytest.raises(ValueError):
        C.adapt_spotlab([{"kind": "mystery"}])


def _cancel_ref():
    """A finishes (3 tokens); B times out with zero tokens."""
    return run(spec(P=2, cap=8, arrivals=[arr("A", 0.0, 8, 3),
                                          arr("B", 0.0, 64, 2, timeout_s=1.5)])).records()


def test_gate_compares_zero_token_and_cancelled_requests():
    recs = _cancel_ref()
    ref = C.Trace(recs)
    b = next(r for r in recs if r["type"] == "request" and r["id"] == "B")
    assert b["status"] == "cancelled" and b["token_times"] == []
    assert C.gate(ref, C.Trace(copy.deepcopy(recs)))["passed"]
    # a cancelled request's record removed from the simulator trace
    dropped = [r for r in copy.deepcopy(recs) if not (r["type"] == "request" and r["id"] == "B")]
    g = C.gate(ref, C.Trace(dropped))
    assert not g["passed"] and g["strata"]["completion"]["incomplete"][0]["why"] == "missing"
    # one token injected into the expected zero-token request
    inj = copy.deepcopy(recs)
    for r in inj:
        if r["type"] == "request" and r["id"] == "B":
            r.update(token_times=[2.0], ttft=2.0)
    assert not C.gate(ref, C.Trace(inj))["passed"]
    # terminal status and arrival are compared
    for field, val in (("status", "finished"), ("arrival", 0.25)):
        bad = copy.deepcopy(recs)
        next(r for r in bad if r["type"] == "request" and r["id"] == "B")[field] = val
        assert not C.gate(ref, C.Trace(bad))["passed"], field


def test_compare_events_checks_recorded_compute_edges():
    recs = _cancel_ref()
    ref = C.Trace(recs)
    bad = copy.deepcopy(recs)
    b = next(r for r in bad if r["type"] == "batch")
    b["compute"][1][0] += 1e-3  # receiver compute start moved; hops and retirement unchanged
    ev = C.compare_events(ref, C.Trace(bad))
    assert ev["compute_compared"] and not ev["equal"]
    assert any("compute start" in m for m in ev["mismatches"])
    # a simulator trace whose compute intervals were derived does not count as evidence
    der = copy.deepcopy(bad)
    der[0]["missing_fields"] = ["batch.compute"]
    ev = C.compare_events(ref, C.Trace(der))
    assert not ev["compute_compared"] and ev["equal"]


def test_gate_run_rejects_empty_or_unknown_case_selection(tmp_path):
    from tools.pp_reference import gate_run
    with pytest.raises(SystemExit):
        gate_run.main(["--out", str(tmp_path), "--cases", "no_such_case"])
    with pytest.raises(SystemExit):
        gate_run.main(["--out", str(tmp_path), "--cases", "fx_four_chunks,typo"])


def test_kv_keeps_every_duplicate_copy_and_evicts_only_the_recycled_one():
    """vLLM BlockHashToBlockMap (Codex review of fb3b089, item 2): the same hash published on
    two allocations keeps both copies; releasing the first and reusing its slot leaves the
    second copy hittable."""
    from tools.pp_reference.kv import KVManager
    kv = KVManager(num_blocks=2, block_size=16)
    a, b = kv.allocate(1), kv.allocate(1)
    assert kv.publish(a[0], "h") is True    # first copy
    assert kv.publish(b[0], "h") is False   # a further copy, still cached
    assert kv.lookup(["h"]) == a            # the first inserted copy
    kv.release(a)
    assert kv.allocate(1) == a              # recycles A's copy (LRU head) ...
    assert kv.lookup(["h"]) == b            # ... and B's live copy still hits
    kv.release(b)
    assert kv.lookup(["h"]) == b and kv.num_free == 1
    kv.check()


# ---- per-stage timing (pp.md §3.2; DECISIONS.md D31) ----------------------------------
from tools.pp_reference.spec import StageSplit  # noqa: E402


@pytest.mark.parametrize("T", [1e-3, 0.2005, 5.11, 37.0])
@pytest.mark.parametrize("layers", [[20] * 4, [16] * 5, [10] * 8, [13, 13, 13, 14, 14, 13]])
def test_stage_split_sums_to_the_traversal(T, layers):
    P = len(layers)
    extras = [3e-6] + [0.0] * (P - 2) + [3.19e-3]
    taus = StageSplit(layers, extras).taus(T)
    assert abs(sum(taus) - T) < 1e-9
    zero = StageSplit(layers, [0.0] * P).taus(T)
    if len(set(layers)) == 1:  # zero extras on equal layers: the equal split
        assert zero == pytest.approx([T / P] * P, rel=1e-15)


def test_stage_split_shorter_than_extras_goes_to_the_extras():
    assert StageSplit([2, 2], [1.0, 3.0]).taus(2.0) == [0.5, 1.5]


def test_stage_split_parse_rejects_wrong_lengths():
    with pytest.raises(ValueError):
        parse(spec(P=2, stage_split={"layers": [40], "extras_s": [0.0]}))


@pytest.mark.parametrize("P,x,extras", [(4, 0.25, [0.2, 0.0, 0.0, 1.0]), (3, 0.7, [0.05, 0.0, 0.3])])
def test_unequal_stages_keep_the_lone_decode_closed_form(P, x, extras):
    layers = [80 // P] * P if 80 % P == 0 else [27, 27, 26]
    s = run(spec(P=P, cap=64, tau=1.0, net={"hop_latency_s": x}, arrivals=[arr("a", 0.0, 8, 5)],
                 stage_split={"layers": layers, "extras_s": extras}))
    r = req(s, "a")
    want = P * 1.0 + (P - 1) * x  # sum tau_s + (P-1) x = T + (P-1) x
    assert r["ttft"] == pytest.approx(want)
    assert r["itl"] == pytest.approx([want] * 4)
    assert s.batches[0].stage_tau != [1.0] * P


@pytest.mark.parametrize("x", [0.0, 0.1])
def test_unequal_stages_saturate_at_the_slowest_stage_hold(x):
    """After the fill one batch retires every max_s(tau_s + k_s x): k_s = 1 at the ends, 2 in
    the middle (a stage holds a batch across its inbound and outbound hops)."""
    layers, extras = [27, 27, 26], [0.0, 0.0, 0.5]
    s = run(spec(P=3, cap=4, tau=1.0, net={"hop_latency_s": x}, arrivals=[arr("a", 0.0, 48)],
                 stage_split={"layers": layers, "extras_s": extras}))
    taus = StageSplit(layers, extras).taus(3.0)
    want = max(t + k * x for t, k in zip(taus, (1, 2, 1)))
    gaps = [q - p for p, q in zip(retires(s), retires(s)[1:])][3:]
    assert gaps and gaps == pytest.approx([want] * len(gaps))


# ---- P/D hand-off model (PP package 4, pp.md §6.7) ------------------------------------------------
def test_pd_leg_plan_splits_by_layer_ownership_exactly():
    from tools.pp_reference import pd as PD
    assert PD.leg_plan([27, 27, 26], [80], 80 * 7) == [(0, 0, 27, 189), (1, 0, 27, 189), (2, 0, 26, 182)]
    assert PD.leg_plan([5, 3], [4, 4], 8) == [(0, 0, 4, 4), (0, 1, 1, 1), (1, 1, 3, 3)]
    assert sum(x[3] for x in PD.leg_plan([3, 3, 1], [7], 10)) == 10
    with pytest.raises(ValueError):
        PD.leg_plan([5, 3], [7], 1)


def test_pd_legs_share_the_decoder_ingress_max_min():
    """Two hand-offs of 800 B (legs 500 + 300) start together on a 100 B/s ingress: four legs at
    25 B/s; the 300 B legs finish at 12 s, the 500 B legs then run at 50 B/s and land at 16 s.
    One hand-off under a 60 B/s per-flow cap: 50 + 50 until the small leg ends at 6 s, then
    60 B/s for the last 200 B: 6 + 10/3 s."""
    from tools.pp_reference import pd as PD
    hs = [PD.Handoff(k, 0.0, 800, PD.leg_plan([5, 3], [8], 800)) for k in "ab"]
    PD.simulate(hs, ["s0", "s1"], ["d"], 1e9, 100.0, None)
    assert [h.land for h in hs] == pytest.approx([16.0, 16.0])
    h = PD.Handoff("c", 0.0, 800, PD.leg_plan([5, 3], [8], 800))
    PD.simulate([h], ["s0", "s1"], ["d"], 1e9, 100.0, 60.0)
    assert h.land == pytest.approx(6.0 + 10.0 / 3.0)


def test_pd_prefix_skip_counts_resident_leading_blocks_only():
    """x1 shares x0's first two blocks (x0 landed at 8 s, before x1 starts): two of four blocks
    move. x2 shares all of x0's but still sends its last block (vLLM's local hit stops at
    num_tokens − 1, block-aligned): from 10.1 its two 50-byte legs share the 50 B/s ingress with
    x1's at 12.5 each and land at 14.1; x1's legs (47.5 left each) then run at 25 and land at 16.
    y's leading block is not resident, so it sends all five blocks (its partial last block
    included)."""
    from tools.pp_reference import pd as PD
    reqs = [{"id": "x0", "prompt": 64, "blocks": [1, 2, 3, 4]},
            {"id": "x1", "prompt": 64, "blocks": [1, 2, 7, 8]},
            {"id": "x2", "prompt": 64, "blocks": [1, 2, 3, 4]},
            {"id": "y", "prompt": 70, "blocks": [9, 2, 3, 4, 5]}]
    retire = {"x0": 0.0, "x1": 10.0, "x2": 10.1, "y": 20.0}
    hs = {h.id: h for h in PD.run_pd(reqs, retire, 100, [1, 1], [2], 16, ["s0", "s1"], ["d"], 50.0, 50.0, None)}
    assert [hs[k].bytes for k in ("x0", "x1", "x2", "y")] == [400, 200, 100, 500]
    assert hs["x0"].land == pytest.approx(8.0)
    assert hs["x2"].land == pytest.approx(14.1)
    assert hs["x1"].land == pytest.approx(16.0)

# ---- async V2 runner (pp.md §3.3 A8, DECISIONS.md D32) ----------------------------------------
def _async(stop="eos", P=4, **kw):
    d = spec(P=P, Q=P + 1, **kw)
    d["pipeline"].update(runner="async_v2", async_stop=stop)
    return d


@pytest.mark.parametrize("stop,n", [("eos", 5), ("max_tokens", 4)])
def test_async_lone_decode_keeps_tpot_and_wastes_one_decode_only_at_eos(stop, n):
    x = 0.25
    s = run(_async(stop, cap=64, net={"hop_latency_s": x}, arrivals=[arr("a", 0.0, 64, 4)]))
    bj = s.batches_json()
    per = 4 * TAU + 3 * x
    assert [b["retire_t"] for b in bj] == pytest.approx([per * (k + 1) for k in range(n)])
    assert [b["step"] for b in bj] == [1 + 4 * k for k in range(n)]
    assert [b["ring_dep"] for b in bj] == [None] + list(range(n - 1))
    # each decode is formed before the previous token returns, and waits for it at stage 0
    assert all(q["submit_t"] < p["retire_t"] and q["compute"][0][0] == pytest.approx(p["retire_t"])
               for p, q in zip(bj, bj[1:]))
    r = s.request_records()[0]
    assert r["token_times"] == pytest.approx([per * (k + 1) for k in range(4)])
    assert r["ttft"] == pytest.approx(per) and r["itl"] == pytest.approx([per] * 3)


def test_async_depth_only_sync_q_p_plus_1_matches_sync():
    a = [arr("a", 0.0, 16, 2), arr("b", 0.5, 6, 3)]
    s4, s5 = run(spec(P=4, cap=4, arrivals=a)), run(spec(P=4, Q=5, cap=4, arrivals=a))
    strip = lambda s: [(b["submit_t"], b["retire_t"], [(e["req"], e["start"], e["count"]) for e in b["entries"]])
                       for b in s.batches_json()]
    assert strip(s4) == strip(s5)


def test_async_preemption_zeroes_placeholders_and_stale_tokens_still_arrive():
    a = [arr("A", 0.0, 16, 20), arr("B", 0.0, 16, 20), arr("C", 0.0, 16, 4)]
    seen = []
    orig = Sim._preempt

    def spy(self, r):
        seen.append((r.id, r.placeholders, r.inflight, self.step))
        orig(self, r)
        assert r.placeholders == 0

    Sim._preempt = spy
    try:
        s = run(_async(P=2, cap=64, blocks=4, bs=16, arrivals=a))
    finally:
        Sim._preempt = orig
    # C preempted at step 3 while its prefill token is in flight (one placeholder)
    assert seen[0] == ("C", 1, 1, 3)
    assert any(rid == "B" and ph == 1 for rid, ph, _, _ in seen)
    recs = {r["id"]: r for r in s.request_records()}
    assert recs["C"]["token_times"][0] == pytest.approx(2.0)  # stale prefill token delivered
    assert all(r["status"] == "finished" and r["preemptions"] >= (r["id"] != "A") for r in recs.values())


def test_async_parse_rules():
    d = spec(P=2)
    d["pipeline"] = {"P": 2, "runner": "async_v2"}  # Q defaults to P + 1
    assert parse(d).Q == 3 and parse(d).async_stop == "eos"
    with pytest.raises(ValueError, match="Q = P \\+ 1"):
        parse(_async(P=2) | {"pipeline": {"P": 2, "Q": 2, "runner": "async_v2"}})
    with pytest.raises(ValueError, match="async_stop needs"):
        parse(spec(P=2) | {"pipeline": {"P": 2, "async_stop": "eos"}})
    with pytest.raises(ValueError, match="engine.loop"):
        parse(_async(P=2) | {"engine": {"loop": "refill_on_events"}})


def test_async_ring_skips_a_step_whose_samplers_finished():
    # one-token requests: the decode formed for the placeholder after the last token is the
    # only follower; a new request formed P steps after a finished one does not wait for it
    s = run(_async(P=2, cap=64, arrivals=[arr("a", 0.0, 8, 1), arr("b", 10.0, 8, 1)]))
    bj = s.batches_json()
    b_first = next(b for b in bj if b["entries"][0]["req"] == "b")
    assert b_first["ring_dep"] is None
    assert b_first["compute"][0][0] == pytest.approx(10.0)


def _deps(s):
    return [b["ring_dep"] for b in s.batches_json()]


def test_async_ring_ignores_a_live_step_whose_samplers_finished_meanwhile():
    # B's EOS decode (step 3) is still in flight when A's second chunk (step 5) is formed, but
    # B's token arrived at the end of formation 4, so step 3's slot holds no live row: step 5
    # does not wait for it. A ring that ignores liveness would make step 5 depend on step 3.
    d = _async(P=2, cap=8, bs=16, blocks=100, arrivals=[
        arr("B", 0.0, 3, 1, timeout_s=2.5), arr("A", 0.5, 10, 5, timeout_s=2.5)])
    s = run(d)
    assert [b["step"] for b in s.batches_json()] == [1, 3, 4, 5]
    assert _deps(s) == [None, 0, None, None]

    def no_liveness(self):
        b = self.by_step.get(self.step + 1 - self.P)
        if b is not None and b.retire_t is None:
            b.ring_live = any(e.needed for e in b.entries)

    orig = Sim._ring_check
    Sim._ring_check = no_liveness
    try:
        assert _deps(run(d)) == [None, 0, None, 1]
    finally:
        Sim._ring_check = orig


@pytest.mark.parametrize("prompt,blocks", [(31, 2), (15, 1)])
def test_async_eos_cap_at_max_model_len_skips_the_extra_decode(prompt, blocks):
    # EOS mode caps at max_model_len - prompt = 1: the prefill token reaches it, so no decode
    # is formed for the placeholder (vLLM applies the length skip whatever the stop reason).
    d = _async(P=2, cap=64, bs=16, blocks=blocks, arrivals=[arr("A", 0.0, prompt, 1)],
               budgets_extra={"max_model_len": 16 * blocks})
    s = run(d)
    assert len(s.batches_json()) == 1
    assert s.request_records()[0]["status"] == "finished"


def test_async_eos_wastes_at_most_one_decode_and_max_model_len_clips():
    # 20-token prompt at max_model_len 24: cap 4 under EOS; the trace stops after 2 tokens,
    # so one decode is wasted. With a 3-token trace, the 4th position is the clip/cap edge.
    for out, raw in ((2, 3), (3, 4), (4, 4)):
        s = run(_async(P=2, cap=64, bs=8, blocks=3, arrivals=[arr("A", 0.0, 20, out)],
                       budgets_extra={"max_model_len": 24}))
        bj = s.batches_json()
        assert len(bj) == raw, (out, len(bj))
        assert max(e["start"] + e["count"] for b in bj for e in b["entries"]) <= 24


def test_async_capped_final_prefill_row_is_not_needed_by_the_ring():
    # A (1-token prompt, capped at 1 output) samples its last token in its final prefill
    # row: vLLM's need-sampled mask drops that row, so B's last chunk (step 3) has no dep.
    s = run(_async("max_tokens", P=2, cap=1, bs=16, blocks=100,
                   arrivals=[arr("A", 0.0, 1, 1), arr("B", 0.0, 2, 1)]))
    bj = s.batches_json()
    assert [[e["req"] for e in b["entries"]] for b in bj] == [["A"], ["B"], ["B"]]
    assert _deps(s) == [None, None, None]
    assert [e.needed for b in s.batches for e in b.entries] == [False, False, False]


@pytest.mark.parametrize("timeout,steps", [(None, [1, 3, 5, 7, 9, 11]), (1.5, [1, 3, 5, 7])])
def test_async_finish_or_abort_costs_one_zero_row_cleanup_step(timeout, steps):
    kw = {} if timeout is None else {"timeout_s": timeout}
    s = run(_async(P=2, cap=64, bs=16, arrivals=[arr("A", 0.0, 16, 2 if timeout is None else 3, **kw),
                                                 arr("B", 50.0, 16, 2, **kw)]))
    assert [b["step"] for b in s.batches_json()] == steps


def test_async_output_arrival_caches_the_final_full_block():
    # pp.md §3.3 A8: F's last output block fills at its final (capped) token, which is never
    # scheduled. vLLM caches it when the token arrives (async_scheduler), so F frees it
    # hashed to the LRU tail; N evicts V's second block instead and W hits 16, not 32.
    pv = {"id": "pv", "len": 32}
    d = _async("max_tokens", P=2, cap=64, bs=16, blocks=6, budgets_extra={"max_model_len": 96},
               arrivals=[arr("V", 0.0, 32, 1, prefix=pv), arr("F", 100.0, 16, 17),
                         arr("N", 200.0, 48, 1), arr("W", 300.0, 33, 1, prefix=pv)])

    def w_start(s):
        return next(e["start"] for b in s.batches_json() for e in b["entries"] if e["req"] == "W")

    assert w_start(run(d)) == 16
    orig = Sim._publish_upto
    Sim._publish_upto = lambda self, r, n: None
    try:
        assert w_start(run(d)) == 32
    finally:
        Sim._publish_upto = orig


@pytest.mark.parametrize("stop", ["eos", "max_tokens"])
def test_async_request_stops_at_max_model_len(stop):
    # vLLM check_stop: prompt + output >= max_model_len ends the request (LENGTH_CAPPED); a
    # prompt of max_model_len or more is refused at admission.
    s = run(_async(stop, P=2, cap=64, bs=16, blocks=100, budgets_extra={"max_model_len": 32},
                   arrivals=[arr("A", 0.0, 31, 2), arr("L", 0.0, 32, 1)]))
    recs = {r["id"]: r for r in s.request_records()}
    assert recs["A"]["status"] == "finished" and len(recs["A"]["token_times"]) == 1
    assert recs["A"]["length_capped"] is True
    assert recs["L"]["status"] == "rejected"
    assert len(s.batches_json()) == 1


@pytest.mark.parametrize("stop", [None, "eos", "max_tokens"])
def test_admission_counts_positions_capped_at_max_model_len_minus_one(stop):
    # Review w3 B: prompt 16 / output 2 at max_model_len 17 computes at most 16 positions (the
    # length stop ends it at its first token), so one 16-token block fits it; counting
    # min(total, max_model_len) = 17 positions rejected it at a block boundary. A prompt of
    # max_model_len is still refused.
    kw = dict(P=2, cap=64, bs=16, blocks=1, budgets_extra={"max_model_len": 17},
              arrivals=[arr("A", 0.0, 16, 2), arr("L", 0.0, 17, 1)])
    s = run(spec(Q=2, **kw) if stop is None else _async(stop, **kw))
    recs = {r["id"]: r for r in s.request_records()}
    assert recs["A"]["status"] == "finished" and len(recs["A"]["token_times"]) == 1
    assert recs["A"]["length_capped"] is True
    assert recs["L"]["status"] == "rejected"


def test_async_ring_scan_keeps_only_in_flight_steps():
    s = run(_async(P=2, cap=64, arrivals=[arr(f"r{i}", float(i), 8, 4) for i in range(6)]))
    assert s.by_step == {}  # every batch retired: nothing left to scan
    assert len(s.batches_json()) > 6


@pytest.mark.parametrize("P", [1, 2])
def test_sync_request_stops_at_max_model_len(P):
    # D22 (revised): under sync V1 too, vLLM check_stop ends a request once prompt + output
    # reaches max_model_len (A keeps 1 of its 2 trace tokens) and a prompt of max_model_len or
    # more is refused; sync used to reject A (prompt + output > max_model_len).
    s = run(spec(P=P, Q=P, cap=64, bs=16, blocks=100, budgets_extra={"max_model_len": 32},
                 arrivals=[arr("A", 0.0, 31, 2), arr("L", 0.0, 32, 1)]))
    recs = {r["id"]: r for r in s.request_records()}
    assert recs["A"]["status"] == "finished" and len(recs["A"]["token_times"]) == 1
    assert recs["A"]["length_capped"] is True
    assert recs["L"]["status"] == "rejected"
