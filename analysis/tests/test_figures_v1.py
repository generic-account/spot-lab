"""Numeric checks of the report and exploratory figure inputs."""
from pathlib import Path

import pandas as pd
import pytest

from analysis import outputs as O
from analysis import sensitivity
from analysis.figures import compute, explore, figs
from analysis.figures.context import Context, build_context, enrich

RUNS = Path(__file__).parent / "fixtures" / "outputs_v1" / "runs"
KEY = explore.KEY


@pytest.fixture(scope="module")
def frames():
    ctx = build_context([RUNS], data_root=RUNS, ttft_overheads=(0.0,))
    return explore.load_frames(ctx)


def test_throughput_cost_and_latency(frames):
    runs = frames["runs"].assign(gpus=4)
    points = explore.frontier_data(frames["requests"], frames["fleet"], runs).set_index(KEY)
    a, b = [runs.loc[runs["planner_key"].eq(pk), KEY].iloc[0] for pk in ("pk_a", "pk_b")]
    assert points.loc[a, "tok_s_per_gpu"] == pytest.approx(3393 / (70 * 4))
    assert points.loc[a, "input_plus_committed_tok_s_per_gpu"] == pytest.approx((523200 + 3393) / 280)
    assert points.loc[b, "user_tok_s_p50"] == pytest.approx(1 / 0.030)
    assert points.loc[b, "usd_per_m_output_tokens"] == pytest.approx(1e6 * 1.5788888888888888 / 200)
    latency = explore.latency_data(frames["requests"], frames["fleet"], frames["role"], runs).set_index(KEY)
    assert latency.loc[a, "inflight_requests"] == pytest.approx(190 / 70)
    assert latency.loc[a, "offered_requests_per_s"] == pytest.approx(21 / 70)
    assert latency.loc[b, "ttft_p99_ms"] == pytest.approx(450)
    assert latency.loc[b, "tpot_p50_ms"] == pytest.approx(30)


def test_pareto_ties_and_dominated_points():
    points = pd.DataFrame({"speed": [4, 4, 3, 2, 1, 4], "cost": [2, 2, 2, 1, 3, 3]})
    assert explore.pareto(points, "speed", "cost", minimize=True).tolist() == [True, True, False, True, False, False]


def test_slo_includes_converted_legacy(frames):
    length, reasons = explore.slo_data(frames["requests"], "interactive")
    length = length.set_index("input_bucket")
    assert length.loc["0-1024", "n"] == 8
    assert length.loc["0-1024", "q"] == 0.5
    assert length["n"].sum() == 47
    assert reasons.set_index("reason").loc["timed_out", "fraction_of_counted"] == pytest.approx(2 / 47)
    legacy = frames["requests"].loc[frames["requests"]["planner_key"].eq("pk_c")]
    assert len(legacy) > 0


def test_aligned_capacity_cost_and_recovery(frames):
    aligned = explore.aligned_data(frames["requests"], frames["fleet"], frames["role"], frames["events"])
    kill = aligned.loc[aligned["event_kind"].eq("kill") & aligned["event_t"].eq(60)]
    assert (kill["t_rel"] == kill["t_lo"] - 60).all()
    zero = kill.loc[kill["t_rel"].eq(0) & kill["grid"].eq("role")].iloc[0]
    assert zero["replicas_serving"] == 1
    costs = explore.cost_data(frames["role"], frames["fleet"])
    a = frames["runs"].loc[frames["runs"]["planner_key"].eq("pk_a"), KEY].iloc[0]
    a_cost = costs.loc[costs[KEY].eq(a)].set_index("category")["usd"]
    assert a_cost.sum() == pytest.approx(2.1988888888888884)
    assert a_cost["refunded"] == pytest.approx(-0.29583333333333334)
    assert a_cost["transfer"] == pytest.approx(0.01)
    timeline = explore.recovery_data(frames["events"])
    replacement = timeline.loc[timeline[KEY].eq(a) & timeline["instance"].eq(2)].set_index("kind")
    assert replacement.loc["ready_join", "t_s"] - replacement.loc["launch", "t_s"] == 20


def test_report_envelope_selects_before_heldout():
    data = pd.DataFrame([
        dict(candidate_id=c, rep=rep, split=split, cost=cost, status="ok", mode="long_horizon",
             process_name="regime", meta_cell="cell", env_key="env", slice_key="slice",
             h_declared=2.0, policy="replay", aggregated_spot_fraction=1.0,
             n_counted=100, n_slo__interactive=100)
        for c, selection, heldout in (("A", 10, 50), ("B", 20, 5))
        for rep, split, cost in ((0, "selection", selection), (1, "heldout", heldout))
    ])
    ctx = Context(enrich(data), "interactive", 0.99, [])
    point = compute.f1_envelope(ctx).iloc[0]
    assert point["chosen"] == "A"
    assert point["J_sel"] == 0.1
    assert point["J"] == 0.5


def test_f7_baseline_alone_has_no_verdict(tmp_path, monkeypatch):
    baseline = pd.DataFrame([{"headline_cell": "base", "alternative": "(baseline)", "robust": True}])
    monkeypatch.setattr(compute, "robustness", lambda ctx: baseline)
    prov = figs.f7(Context(pd.DataFrame(), "interactive", 0.99, []), tmp_path)
    assert prov["status"] == "insufficient"
    assert "robust=True" not in prov["panels"]["a"]["note"]


def test_v1_session_overhead_respects_session_mask_and_draw():
    run = RUNS / "b0000000000000b2"
    req, sessions = O.load_requests(run), O.load_sessions(run)
    counts = sensitivity.output_counts(req, sessions, "interactive", (1.0, 0), (0.0, 1.0))
    assert counts == {0.0: 1, 1.0: 0}
    lat = compute.request_latency(req, [("ttft", .99), ("tpot", .5)])
    assert lat == pytest.approx({"ttft_p99": 0.45, "tpot_p50": 0.03})
