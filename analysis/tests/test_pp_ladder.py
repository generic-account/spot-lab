"""PP validation ladder closed forms and checks (analysis.pp_ladder) on synthetic frames."""
import math

import numpy as np
import pandas as pd
import pytest

from analysis import pp_ladder as L

TB = {"schema": "pp_ladder.tb.v1", "prefill_ms": {"1024": 500.0},
      "decode_ms": {"640": {"1": 200.0, "32": 240.0, "64": 250.0}, "1088": {"1": 201.0, "32": 241.0, "64": 251.0}}}


def test_hop_and_lone_closed_form():
    # Llama-70B: 1,024 rows x 2 tensors x 8,192 x 2 B = 33.55 MB at 20 Gbit/s + 100 us
    x = L.hop_s(1024, 8192, 20.0, 100.0)
    assert x == pytest.approx(1e-4 + 1024 * 2 * 8192 * 2 * 8 / 20e9)
    cf = L.lone_closed_form(0.5, 0.2, 5, x, 1e-4)
    assert cf["ttft_s"] == pytest.approx(0.5 + 4 * x)
    assert cf["tpot_s"] == pytest.approx(0.2 + 4e-4)
    # pp.md §8.4: P·τ + (P−1)·x with τ = T/P
    assert L.lone_closed_form(0.0, 4 * 0.05, 4, 0.0, 0.01)["tpot_s"] == pytest.approx(4 * 0.05 + 3 * 0.01)


def test_t_decode_interp_and_context():
    assert L.t_decode_s(TB, 1, 640) == pytest.approx(0.2)
    assert L.t_decode_s(TB, 48, 640) == pytest.approx(0.245)
    assert L.t_decode_s(TB, 1, 1000) == pytest.approx(0.201)
    with pytest.raises(ValueError):
        L.t_decode_s(TB, 65, 640)


def test_saturated_rate_equal_and_per_stage():
    # P batches of b rows in flight: b / (T/P) under the equal split
    assert L.saturated_rate(32, 0.24, 5) == pytest.approx(32 / 0.048)
    # per-stage: the slowest stage (last, with lm_head) sets the rate
    f = [0.19, 0.19, 0.19, 0.19, 0.24]
    assert L.saturated_rate(32, 0.24, 5, f) == pytest.approx(32 / (0.24 * 0.24))
    # stage-hold (sync V1 runner): a middle stage holds a batch through receive + compute + send
    assert L.saturated_rate(32, 0.24, 5, x=0.1) == pytest.approx(32 / (0.048 + 2 * 0.1))
    # P = 2: each stage has one adjacent hop
    assert L.saturated_rate(32, 0.24, 2, x=0.1) == pytest.approx(32 / (0.12 + 0.1))
    with pytest.raises(ValueError):
        L.stage_fracs(3, [0.5, 0.5])


def test_load_rate_and_downtime():
    r = L.load_rate_gbps(48, 34.4 * 1.1 / 4.3, 1, 34.4, 20, 5, 36)
    assert r == pytest.approx(8.8)  # the per-GPU deserializer is the bottleneck on g6e.2xlarge
    e = L.expected_downtime_s(0, 15, 120, 27.5e9, 8.8, 60)
    assert e["load_s"] == pytest.approx(25.0)
    assert e["down_s"] == pytest.approx(220.0)


def test_lone_in_flight():
    # gap 60 s; each request runs 0.6 + 127 x 0.2 = 26 s
    assert L.lone_in_flight(610, 60, 0.6, 0.2, 128, 30) == ["00000010"]
    assert L.lone_in_flight(640, 60, 0.6, 0.2, 128, 30) == []


def test_check_lone():
    req = pd.DataFrame({"status": ["completed"] * 3, "attempts": [1, 1, 2], "ttft_s": [0.63, 0.64, 9.0],
                        "tpot_s": [0.201, 0.2012, 0.5]})
    ok = L.check_lone(req, {"ttft_s": 0.634, "tpot_s": 0.201})
    assert ok["pass"] and ok["n"] == 2
    bad = L.check_lone(req, {"ttft_s": 0.5, "tpot_s": 0.201})
    assert not bad["pass"]


def _ts(rate_scale=1.0, P=5, b=32.0):
    """Steady saturated ts_replica rows (10 s intervals) whose token rate is rate_scale x the
    equal-split prediction, plus ramp rows that steady_intervals must drop."""
    pred = L.saturated_rate(b, L.t_decode_s(TB, b, 640), P)
    rows = [dict(t_lo=0.0, t_hi=10.0, iters=5, waiting=900, batch_mean=10.0, output_tokens=1)]
    for i in range(1, 9):
        rows.append(dict(t_lo=10.0 * i, t_hi=10.0 * (i + 1), iters=200, waiting=500, batch_mean=b,
                         output_tokens=int(round(pred * 10 * rate_scale))))
    rows.append(dict(t_lo=90.0, t_hi=100.0, iters=3, waiting=0, batch_mean=4.0, output_tokens=5))
    rows.append(dict(t_lo=100.0, t_hi=110.0, iters=0, waiting=0, batch_mean=np.nan, output_tokens=0))
    return pd.DataFrame(rows)


def test_check_saturated():
    ok = L.check_saturated(_ts(0.95), TB, 5, ctx=640)
    assert ok["pass"] and ok["n_intervals"] == 7 and ok["batch_mean"] == 32.0
    assert ok["rel_err"] == pytest.approx(-0.05, abs=1e-3)
    assert not L.check_saturated(_ts(0.8), TB, 5, ctx=640)["pass"]
    assert not L.check_saturated(_ts(1.0).iloc[:2], TB, 5, ctx=640)["pass"]  # no steady intervals
    r = L.check_ratio(600.0, 400.0, 640.0, 420.0)
    assert r["pass"] and r["predicted"] == pytest.approx(640 / 420)


def _kill_frames(down=220.0, failed_done=850.0, extra_done=None):
    def ev(t, seq, gen, tr, st, victims=()):
        return dict(run_id="k", t_s=t, seq=seq, role="aggregated", replica_id=0, generation=gen, layout_id=0,
                    transition=tr, state=st, p=5, worker=0, member_ids=[1, 2, 3, 4, 5],
                    causal_instance_ids=list(victims), causal_event_ids=[1] * len(victims), failure_json=None)
    E = pd.DataFrame([ev(0, 0, 0, "joined", "serving"), ev(610, 1, 0, "invalidated", "orphaned", [3]),
                      ev(610 + down, 2, 1, "joined", "serving")])
    rel = np.arange(30) * 60.0
    e2e = np.full(30, 26.0)
    rec = [[] for _ in range(30)]
    e2e[10] = failed_done - 600.0
    rec[10] = [{"t_s": 610.0, "kind": "failed", "instance": 3}]
    for i in (11, 12, 13):  # released while down, served after the rejoin
        e2e[i] = 610 + down + 26.0 * (i - 10) - rel[i]
    if extra_done is not None:
        e2e[11] = extra_done - rel[11]
    R = pd.DataFrame({"req_id": [f"{i:08d}" for i in range(30)], "release_s": rel, "e2e_s": e2e,
                      "status": ["completed"] * 30, "counted": [True] * 30, "attempts": [1] * 30, "recovery": rec})
    R.loc[10, "attempts"] = 2
    return E, R


def test_check_kill_pass_and_failures():
    exp = L.expected_downtime_s(0, 15, 120, 27.5e9, 8.8, 60)
    E, R = _kill_frames()
    res = L.check_kill(E, R, t_kill=610.0, expected=exp, expected_failed=["00000010"])
    assert res["pass"], res["checks"]
    # downtime off by 5 s > max(1 s, 1 %)
    E2, R2 = _kill_frames(down=225.0, failed_done=860.0)
    res2 = L.check_kill(E2, R2, t_kill=610.0, expected=exp, expected_failed=["00000010"])
    assert not res2["checks"]["down_s"]
    # a request completing while the replica is down
    E3, R3 = _kill_frames(extra_done=700.0)
    assert not L.check_kill(E3, R3, t_kill=610.0, expected=exp, expected_failed=["00000010"])["checks"]["none_completed_while_down"]
    # wrong hand-computed failed set
    assert not L.check_kill(E, R, t_kill=610.0, expected=exp, expected_failed=["00000011"])["checks"]["failed_set"]


def test_check_identity():
    req = pd.DataFrame({"req_id": ["a", "b"], "copy": [0, 0], "release_s": [0.0, 1.0], "status": ["completed"] * 2,
                        "attempts": [1, 1], "ttft_s": [0.1, 0.2], "tpot_s": [0.02, 0.03], "e2e_s": [3.0, 4.0],
                        "delivered_tokens": [100, 120]})
    assert L.check_identity(req, req.iloc[::-1].copy(), 5.0, 5.0)["pass"]
    other = req.copy()
    other.loc[1, "tpot_s"] = 0.0300001
    res = L.check_identity(req, other, 5.0, 5.0)
    assert not res["pass"] and res["differing_columns"] == ["tpot_s"]
    assert not L.check_identity(req, req, 5.0, 5.01)["checks"]["cost_equal"]


def test_planned_keys_strict(tmp_path):
    """Strict run reading checks the planner keys, not counts: a missing planned key, a run the plan
    does not list, or a failed run is an error."""
    import json

    plan, runs = tmp_path / "plans" / "x", tmp_path / "runs_x"
    plan.mkdir(parents=True)
    runs.mkdir()
    (plan / "plan.jsonl").write_text("".join(json.dumps({"planner_key": k, "status": "planned"}) + "\n"
                                             for k in ("a", "b")) + json.dumps({"planner_key": "c", "status": "skipped"}) + "\n")
    def index(*entries):
        (runs / "index.jsonl").write_text("".join(json.dumps({"planner_key": k, "status": st}) + "\n" for k, st in entries))
    index(("a", "ok"), ("b", "ok"))
    assert L.check_planned_keys(runs)["pass"] and L.find_plan(runs) == plan
    index(("a", "ok"), ("z", "ok"))
    k = L.check_planned_keys(runs)
    assert not k["pass"] and k["missing"] == ["b"] and k["unexpected"] == ["z"]
    index(("a", "ok"), ("b", "error"))
    assert L.check_planned_keys(runs)["missing"] == ["b"]
    with pytest.raises(FileNotFoundError, match="no plan dir"):
        L.check_planned_keys(tmp_path / "elsewhere")


def test_shrink_timeline_hand_calculation():
    """Step 5 closed form on the l5 inputs (70B BF16 PP6 -> 5, g6e.2xlarge, lone, kill at 610 s):
    survivors are past the NIC burst window (0.625 GB/s), the replacement within it and
    deserialize-bound (1.1 GB/s)."""
    wl = {"per_client_bytes_per_s": 6e9, "deser_bytes_per_s": 1.1e9, "nic_bytes_per_s": 6.25e8,
          "nic_burst": {"burst_bytes_per_s": 2.5e9, "baseline_bytes_per_s": 6.25e8, "burst_s": 300.0}}
    assert L.member_load_rate(24e9, wl, 5.0, -3601.0, 610.0) == 6.25e8
    assert L.member_load_rate(24e9, wl, 5.0, 610.0, 745.0) == 1.1e9
    assert L.member_load_rate(24e9, wl, 5.0, 610.0, 911.0) == 6.25e8
    w6 = [24348363366, 22247017062, 22247017062, 23958326067, 23958326067, 24348363366]
    w5 = [29482290381, 27380944077, 27380944077, 27380944077, 29482290381]
    tl = L.shrink_timeline(t_kill=610.0, victim_slot=4, members=[0, 1, 2, 3, 4, 5],
                           launched={i: -3601.0 for i in range(6)}, standby=6, w_full=w6, w_shrink=w5, wl=wl,
                           sf_ip_gbps=5.0, detect_s=0.0, pending_s=15.0, boot_s=120.0, restart_s=60.0,
                           t_drain=747.252256)
    assert tl["t_shrink_join"] == pytest.approx(610 + 29482290381 / 6.25e8 + 60)
    assert tl["t_standby_ready"] == 745.0
    assert tl["a_down_s"] == pytest.approx(135 + 23958326067 / 1.1e9 + 60)
    # Restore: survivors at the baseline NIC (largest W6 on a survivor: 24.35 GB), the standby
    # (137 s after launch) in its burst window at the deser rate.
    assert tl["t_restore_join"] == pytest.approx(747.252256 + 24348363366 / 6.25e8 + 60)


_WL = {"per_client_bytes_per_s": 6e9, "deser_bytes_per_s": 1.1e9, "nic_bytes_per_s": 6.25e8,
       "nic_burst": {"burst_bytes_per_s": 2.5e9, "baseline_bytes_per_s": 6.25e8, "burst_s": 300.0}}
_W6 = [24348363366, 22247017062, 22247017062, 23958326067, 23958326067, 24348363366]
_W5 = [29482290381, 27380944077, 27380944077, 27380944077, 29482290381]


def _shrink_frames(late_release=None, queued=False):
    """Synthetic (c) run on the l5 inputs, consistent with the closed form: kill of member 4 at
    610; requests 10 (failed, replayed on the P' worker 1), 11 and 12 on worker 1, 13 on the
    restored worker 2. ``late_release`` moves request 12's release (and routing) on worker 1
    past the drain start; ``queued`` routes it before the drain start with its first prefill
    after it."""
    base = dict(t_kill=610.0, victim_slot=4, members=list(range(6)), launched={i: -3601.0 for i in range(6)},
                standby=6, w_full=_W6, w_shrink=_W5, wl=_WL, sf_ip_gbps=5.0, detect_s=0.0, pending_s=15.0,
                boot_s=120.0, restart_s=60.0)
    t1 = L.shrink_timeline(**base)["t_shrink_join"]
    td = 747.25
    t2 = L.shrink_timeline(**base, t_drain=td)["t_restore_join"]
    full, p5 = [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 5]
    rows = [(0.0, "attached", full, [], 6, 0, 0), (0.0, "joined", full, [], 6, 0, 0),
            (610.0, "invalidated", full, [4], 6, 0, 0), (610.0, "planned", p5, [], 5, 500, None),
            (t1, "attached", p5, [], 5, 500, 1), (t1, "joined", p5, [], 5, 500, 1),
            (td, "drained", p5, [], 5, 500, 1), (td, "planned", [0, 1, 2, 3, 6, 5], [], 6, 0, None),
            (t2, "attached", [0, 1, 2, 3, 6, 5], [], 6, 0, 2), (t2, "joined", [0, 1, 2, 3, 6, 5], [], 6, 0, 2)]
    ev = pd.DataFrame([dict(t_s=t, seq=i, transition=tr, member_ids=m, causal_instance_ids=c, p=p, layout_id=l,
                            worker=w) for i, (t, tr, m, c, p, l, w) in enumerate(rows)])
    # Per request: release, first engine submission, last submission (routing of the final
    # attempt), first prefill of the final attempt, completion, worker. 10 fails at the kill and
    # is replayed at the shrink join; 11 is held in the driver buffer until then; 13 until the
    # restore. Late case: 12 is routed to the P' worker after the drain started and finishes
    # before 11, which ends the drain, so the drain time alone (and a released-before-boot proxy)
    # agree. Queued case: 12 is routed at 744, before the boot, and first prefills at 746, queued
    # behind 11 (the drain lets it run).
    if late_release is not None:
        r12 = (late_release, late_release, late_release, late_release, late_release + 0.5)
        d11 = td
    elif queued:
        r12 = (744.0, 744.0, 744.0, 746.0, td)
        d11 = 745.5
    else:
        r12 = (720.0, 720.0, 720.0, 720.0, td)
        d11 = 745.5
    reqs = [("00000010", (600.0, 600.0, t1, t1, 736.0), 1, [{"t_s": 610.0, "kind": "failed"}]),
            ("00000011", (660.0, t1, t1, t1, d11), 1, []),
            ("00000012", r12, 1, []),
            ("00000013", (780.0, t2, t2, t2, t2 + 20.0), 2, [])]
    req = pd.DataFrame([dict(req_id=i, release_s=r, buffer_s=s0 - r, lost_s=s1 - s0, sched_s=p - r, e2e_s=d - r,
                             status="completed", worker=w, recovery=m, counted=True)
                        for i, (r, s0, s1, p, d), w, m in reqs])
    summary = {"pp": {"aggregated": {"serving_replica_s_by_p": {"5": td - t1, "6": 610.0 + 1800.0 - t2},
                                     "reconfiguring_replica_s": (t1 - 610.0) + (t2 - td)}}}
    insts = [{"id": i, "launched_s": -3601.0} for i in range(6)] + [{"id": 6, "launched_s": 610.0}]
    cfg = {"policy": {"pp_detect_s": 0.0, "pp_restart_s": 60.0}, "lifecycle": {"pending_s": 15.0, "boot_s": 120.0}}
    pp_info = {"weight_bytes_per_rank": _W6, "shrink": [{"weight_bytes_per_rank": _W5}]}
    return ev, req, summary, insts, cfg, pp_info


def test_check_shrink_pass_and_late_admission():
    ev, req, summary, insts, cfg, pp_info = _shrink_frames()
    kw = dict(cfg=cfg, wl=_WL, pp_info=pp_info, sf_ip_gbps=5.0, t_kill=610.0, expected_failed=["00000010"],
              t_end=1800.0)
    res = L.check_shrink(ev, req, summary, insts, **kw)
    assert res["pass"], {k: v for k, v in res["checks"].items() if not v}
    # Re-review fix: routed at 744 (before the boot), first prefill at 746 (queued behind 11).
    # The drain lets queued work finish, so this passes; a first-prefill oracle flagged it.
    ev, req, summary, insts, cfg, pp_info = _shrink_frames(queued=True)
    res = L.check_shrink(ev, req, summary, insts, **kw)
    assert res["pass"], {k: v for k, v in res["checks"].items() if not v}
    # Request 12 released (and routed) to the P' worker after the drain started at the
    # standby's boot (745 s): released-before-boot is no longer the proxy; it fails.
    ev, req, summary, insts, cfg, pp_info = _shrink_frames(late_release=746.0)
    res = L.check_shrink(ev, req, summary, insts, **kw)
    assert not res["pass"] and not res["checks"]["no_routing_after_drain_start"]
    assert res["checks"]["drain"]  # the drain time alone does not catch it


def test_step5_one_successful_arm_fails(monkeypatch, tmp_path):
    """The original false pass: only one arm ran (the other's run absent), and that arm passes
    its own checks. step5 must still fail (arms), and the CLI exits 1."""
    from analysis import outputs as O

    # the planner-key check of strict reading is tested on its own (test_planned_keys_strict)
    monkeypatch.setattr(L, "check_planned_keys", lambda d, p=None: {"pass": True})

    (tmp_path / "index.jsonl").write_text("")
    monkeypatch.setattr(O, "runs_table", lambda d: pd.DataFrame(
        {"run_id": ["c"], "status": ["ok"], "run_dir": [str(tmp_path)], "mode": ["long_horizon"]}))
    monkeypatch.setattr(L, "_step5_run", lambda row, t, tb: (
        {"check": "shrink", "pass": True, "run_id": row.run_id, "policy": "pp_shrink_restart"},
        "pp_shrink_restart", (2.68, 7)))
    res = L.step5(tmp_path)
    assert res[0]["pass"] and [r["check"] for r in res] == ["shrink", "arms"] and not res[1]["pass"]
    assert L.main(["step5", "--runs", str(tmp_path)]) == 1


def test_step5_fails_loudly_on_a_missing_or_failed_arm(monkeypatch, tmp_path):
    from analysis import outputs as O

    # the planner-key check of strict reading is tested on its own (test_planned_keys_strict)
    monkeypatch.setattr(L, "check_planned_keys", lambda d, p=None: {"pass": True})

    # No runs at all (no index): an error.
    with pytest.raises(FileNotFoundError):
        L.step5(tmp_path)
    (tmp_path / "index.jsonl").write_text("")
    # A failed run is an error, not a silently dropped arm.
    monkeypatch.setattr(O, "runs_table", lambda d: pd.DataFrame(
        {"run_id": ["a", "b"], "status": ["ok", "failed"], "run_dir": [str(tmp_path), None], "mode": ["long_horizon"] * 2}))
    with pytest.raises(ValueError, match="not ok"):
        L.step5(tmp_path)
    # No kill run at all for either policy: the arms check fails.
    monkeypatch.setattr(O, "runs_table", lambda d: pd.DataFrame(
        {"run_id": ["a"], "status": ["ok"], "run_dir": [str(tmp_path)], "mode": ["failure_free"]}))
    res = L.step5(tmp_path)
    assert [r["check"] for r in res] == ["arms"] and not res[0]["pass"]


def _hop_inputs(manifest):
    """A PP4 TP2 run whose manifest hop differs from the legacy formula: CUDA-graph padding
    (1 row -> 1, 3 rows -> 4, 1,024 rows eager), wire bytes per row from the manifest, an RDMA
    sub-cap, a flow cap and transport efficiency 0.9."""
    t = {"name": "x", "nic_total_gbps": 400.0, "nic_protocol_cap_gbps": {"rdma": 200.0},
         "single_flow_gbps": {"ip": 5.0}}
    cfg = {"network": {"transport_efficiency": 0.9}}
    return {"cfg": cfg, "manifest": manifest, "hidden": 8192, "tp": 2, "P": 4, "type": t,
            "link_gbps": L._link_gbps(t, 2, 16), "lat_us": 100.0, "label": "test"}


HOP_MANIFEST = {"components": {"engine": [{"role": "aggregated", "pp": {"timing": {
    "hop_latency_s": 2e-5, "wire_bytes_per_row": 2 * 8192 * 2, "hop_protocol": "rdma",
    "hop_flow_cap_bytes_per_s": 9e9, "cudagraph_mode": "full_and_piecewise",
    "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]}}}]}}


def test_run_hop_uses_the_engine_rule_and_falls_back_only_without_a_manifest_entry():
    I = _hop_inputs(HOP_MANIFEST)
    h = L.hop_model(I["cfg"], HOP_MANIFEST, I["type"])
    assert h["rate_Bps"] == pytest.approx(min(200e9 / 8 * 0.9, 9e9))
    hop = L.run_hop(I)
    assert hop(1) == pytest.approx(L.hop_x(h, 1))
    assert hop(3) == pytest.approx(2e-5 + 4 * 32768 / 9e9)  # padded to the capture size 4
    assert hop(1024) == pytest.approx(L.hop_x(h, 1024))
    assert hop(1024) != pytest.approx(L.hop_s(1024, 8192, I["link_gbps"], 100.0), rel=1e-3)
    legacy = L.run_hop(_hop_inputs({"components": {"engine": []}}))  # historical run: no PP timing
    assert legacy(1024) == pytest.approx(L.hop_s(1024, 8192, I["link_gbps"], 100.0))
    assert L.run_hop(dict(I, P=1)) is None


def test_step4_in_flight_closed_form_uses_the_manifest_hop(monkeypatch, tmp_path):
    """Step 4's lone closed form (the hand-computed in-flight set) prices hops as the engine does
    (`hop_model` + `hop_x`), not with the legacy rows x 2 x hidden x 2 B formula."""
    from analysis import outputs as O

    I = _hop_inputs(HOP_MANIFEST)
    I["cfg"].update({"lifecycle": {"pending_s": 15.0, "boot_s": 120.0},
                     "roles": {"aggregated": {"pp": {"expect": {"weight_bytes_per_rank": [1e9] * 4}}}}})
    monkeypatch.setattr(L, "_runs", lambda d, strict=True: pd.DataFrame(
        {"run_id": ["k"], "run_dir": [str(tmp_path)], "mode": ["long_horizon"], "P": [4]}))
    monkeypatch.setattr(L, "_run_inputs", lambda row: I)
    monkeypatch.setattr(O, "load_pp_replica_events", lambda d: pd.DataFrame({"transition": []}))
    monkeypatch.setattr(O, "load_requests", lambda d: pd.DataFrame())
    monkeypatch.setattr(L, "check_kill", lambda ev, req, **kw: {"pass": True})
    seen = {}

    def spy(t_kill, gap_s, ttft_s, tpot_s, n_out, n_req):
        seen.update(ttft_s=ttft_s, tpot_s=tpot_s)
        return []

    monkeypatch.setattr(L, "lone_in_flight", spy)
    L.step4(tmp_path, tb=TB)
    h = L.hop_model(I["cfg"], HOP_MANIFEST, I["type"])
    assert seen["ttft_s"] == pytest.approx(0.5 + 3 * L.hop_x(h, 1024), rel=1e-12)
    assert seen["tpot_s"] == pytest.approx(0.201 + 3 * L.hop_x(h, 1), rel=1e-12)
