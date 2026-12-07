"""Numeric checks of the report and exploratory figure inputs."""
from pathlib import Path

import json

import numpy as np
import pandas as pd
import pytest

from analysis import outputs as O
from analysis import sensitivity
from analysis.figures import compute, explore, figs
from analysis.figures.context import Context, build_context, enrich

RUNS = Path(__file__).parent / "fixtures" / "outputs_v1" / "runs"
KEY = explore.KEY


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    explore.plt.close("all")  # panels_for renders figures without saving them


@pytest.fixture(scope="module")
def frames():
    ctx = build_context([RUNS], data_root=RUNS, ttft_overheads=(0.0,))
    return explore.load_frames(ctx)


def test_throughput_cost_and_latency(frames):
    runs = frames["runs"].assign(gpus=4)
    points = explore.frontier_data(frames["requests"], frames["fleet"], runs).set_index(KEY)
    a, b = [runs.loc[runs["planner_key"].eq(pk), KEY].iloc[0] for pk in ("pk_a", "pk_b")]
    assert points.loc[a, "tok_s_per_gpu"] == pytest.approx(3393 / (70 * 4))
    # Input tokens whose first token falls in [t_warm, t_end) = [25, 95), as committed output.
    raw = O.load_requests(RUNS / "a0000000000000a1")
    first = raw["release_s"] + raw["ttft_s"]
    window_input = raw.loc[first.ge(25) & first.lt(95), "input_tokens"].sum()
    assert points.loc[a, "window_input_tokens"] == window_input
    assert points.loc[a, "input_plus_committed_tok_s_per_gpu"] == pytest.approx((window_input + 3393) / 280)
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


def test_aligned_carries_the_frozen_tail_to_the_window_end():
    # A drained run: Δ = 10 rows to 50, then one frozen row [50, 400). Anchor at 40.
    t_lo = [0, 10, 20, 30, 40, 50]
    t_hi = [10, 20, 30, 40, 50, 400]
    rows = pd.DataFrame({"grid": "role", "t_lo": t_lo, "t_hi": t_hi, "replicas_serving": [2, 2, 2, 2, 1, 3],
                         "event_t": 40.0})
    rows["t_rel"] = rows["t_lo"] - 40.0
    out = explore._carry_last_level(rows, (-300, 900))
    tail = out.loc[out["carried"]]
    assert len(tail) == 1
    assert tail.iloc[0]["t_rel"] == 360 and tail.iloc[0]["replicas_serving"] == 3
    assert tail.iloc[0]["t_lo"] == tail.iloc[0]["t_hi"] == 400
    # Clipped to the window's end.
    out = explore._carry_last_level(rows, (-300, 100))
    assert out.loc[out["carried"], "t_rel"].tolist() == [100]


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


def _group(frames, keys):
    runs = frames["runs"]
    meta = runs.loc[runs["planner_key"].isin(keys)].assign(gpus=4)
    return meta, {k: v for k, v in frames.items() if k != "runs"}


def test_input_tokens_restricted_to_window(frames):
    meta, f = _group(frames, ["pk_a"])
    raw = O.load_requests(RUNS / "a0000000000000a1")
    windowed = explore.window_input_tokens(f["requests"], f["fleet"]).iloc[0]
    completed = raw.loc[raw["counted"] & raw["status"].eq("completed"), "input_tokens"].sum()
    first = raw["release_s"] + raw["ttft_s"]
    assert windowed == raw.loc[first.ge(25) & first.lt(95), "input_tokens"].sum()
    assert windowed != completed  # the release-cohort definition differs from the commit window
    # Shifting every first token out of the window removes all input tokens.
    late = f["requests"].assign(release_s=f["requests"]["release_s"] + 1000)
    assert explore.window_input_tokens(late, f["fleet"]).iloc[0] == 0


def test_standby_gpus_in_second_denominator(frames):
    meta, f = _group(frames, ["pk_a"])
    meta = meta.assign(aggregated_tp=2, aggregated_pp=1)
    role = f["role"].copy()
    role.loc[role["in_window"], "replicas_standby"] = 1
    points = explore.frontier_data(f["requests"], f["fleet"], meta, role).iloc[0]
    assert points["standby_gpu_s"] == pytest.approx(70 * 2)
    assert points["gpu_s_incl_standby"] == pytest.approx(280 + 140)
    assert points["tok_s_per_gpu_incl_standby"] == pytest.approx(3393 / 420)


def test_mixed_legacy_and_v1_group_records_drops(frames):
    meta, f = _group(frames, ["pk_a", "pk_c"])
    acc = {slug: a for slug, _, _, _, a in explore.panels_for(meta, f, "interactive")}
    assert acc["throughput"]["n_runs_plotted"] == 1
    assert acc["throughput"]["n_runs_dropped"] == 1
    assert acc["throughput"]["drop_reasons"] == {"legacy run without ts_fleet, ts_role": 1}
    subplots = acc["throughput"]["subplots"]
    assert subplots["tok_s_per_gpu"]["drop_reasons"] == {"legacy run without ts_fleet": 1}
    assert subplots["tok_s_per_gpu_incl_standby"]["drop_reasons"] == {"legacy run without ts_fleet, ts_role": 1}
    assert acc["latency"]["drop_reasons"] == {"legacy run without ts_fleet, ts_role": 1}
    assert acc["slo_length"]["n_runs_dropped"] == 0


def _run_grouped(frames, tmp_path, monkeypatch, **assign):
    runs = frames["runs"].assign(workload_form="request", gpus=4, **assign)
    monkeypatch.setattr(explore, "load_frames", lambda ctx: {**frames, "runs": runs})
    ctx = build_context([RUNS], slo="interactive", data_root=RUNS, ttft_overheads=(0.0,))
    return explore.run(ctx, tmp_path)


def test_run_reports_drops_in_sidecar_csv_and_caption(frames, tmp_path, monkeypatch):
    result = _run_grouped(frames, tmp_path, monkeypatch)
    name, prov = next((n, p) for n, p in result.items() if n.startswith("explore_throughput_"))
    assert prov["n_runs"] == 3 and prov["n_runs_dropped"] == 1
    assert prov["drop_reasons"] == {"legacy run without ts_fleet, ts_role": 1}
    assert "1 of 3 runs not plotted: legacy run without ts_fleet, ts_role (1)" in prov["caption"]
    assert set(prov["subplots"]) == set(explore.THROUGHPUT_METRICS)
    sidecar = json.loads((tmp_path / f"{name}.json").read_text())
    assert sidecar["n_runs_plotted"] == 2
    csv = pd.read_csv(tmp_path / f"{name}.csv")
    assert (csv["n_runs_dropped"] == 1).all()
    assert json.loads(csv["drop_reasons"].iloc[0]) == prov["drop_reasons"]


def test_two_models_split_into_separate_figures(frames, tmp_path, monkeypatch):
    # Same stem, different catalog paths: distinct identities, so distinct groups.
    model_id = frames["runs"]["planner_key"].map({"pk_a": "/a/llama-3.1-70b.toml", "pk_b": "/b/llama-3.1-70b.toml"})
    model_id = model_id.fillna("/c/qwen3-235b.toml")
    result = _run_grouped(frames, tmp_path, monkeypatch, model_id=model_id)
    sets = {(p["model_id"], p["model"]): {r["planner_key"] for r in p["runs"]}
            for n, p in result.items() if n.startswith("explore_throughput_")}
    assert sets == {("/a/llama-3.1-70b.toml", "llama-3.1-70b"): {"pk_a"},
                    ("/b/llama-3.1-70b.toml", "llama-3.1-70b"): {"pk_b"},
                    ("/c/qwen3-235b.toml", "qwen3-235b"): {"pk_c"}}


def test_shape_label_has_replicas_and_pd_split():
    pd_run = pd.Series({"prefill_instance_type": "p5.48xlarge", "prefill_tp": 8, "prefill_replicas": 2,
                        "decode_instance_type": "p5.48xlarge", "decode_tp": 4, "decode_replicas": 6,
                        "decode_pp": 2, "pd_ratio": "1:3"})
    assert explore._shape(pd_run) == "prefill 2× p5.48xlarge TP8 / decode 6× p5.48xlarge TP4 PP2 (P:D 1:3)"
    agg = pd.Series({"aggregated_instance_type": "p5.48xlarge", "aggregated_tp": 8, "aggregated_replicas": 3})
    assert explore._shape(agg) == "3× p5.48xlarge TP8"


def test_pareto_within_and_across_shapes():
    data = pd.DataFrame({
        "shape": ["A", "A", "A", "B", "B"],
        "user_tok_s_p50": [10, 20, 15, 12, 30],
        "tok_s_per_gpu": [100, 50, 40, 200, 10],
    })
    flags = explore._frontier_flags(data, ["tok_s_per_gpu"], "user_tok_s_p50", minimize=False)
    # Within A: (15, 40) is dominated by (20, 50). Within B both points are nondominated.
    assert flags["front_tok_s_per_gpu"].tolist() == [True, True, False, True, True]
    # Across shapes: B's (12, 200) dominates A's (10, 100); (20, 50) and (30, 10) survive.
    assert flags["front_all_tok_s_per_gpu"].tolist() == [False, True, False, True, True]
    # Cost (minimized): B's (30, 10) is fastest and cheapest, so it alone is on the joint front.
    cost = data.rename(columns={"tok_s_per_gpu": "usd"})
    flags = explore._frontier_flags(cost, ["usd"], "user_tok_s_p50", minimize=True)
    assert flags["front_all_usd"].tolist() == [False, False, False, False, True]
    # Within A, (15, 40) is cheaper than (20, 50) and dominates (10, 100).
    assert flags["front_usd"].tolist() == [False, True, True, False, True]


def test_slo_denominators_match_ledger(frames):
    req = frames["requests"].copy()
    counted = req["counted"].fillna(False).astype(bool)
    req.loc[req.index[counted][:3], "slo_fail_interactive"] = np.nan
    length, reasons = explore.slo_data(req, "interactive")
    n = int(counted.sum())
    assert length["n"].sum() == reasons["n"].sum() == n
    by_reason = reasons.set_index("reason")
    assert by_reason.loc["unknown", "n"] == length["unknown"].sum() == 3
    # Unknown counts as not met: attainment = n_met / n_counted in both panels.
    assert length["n_met"].sum() / n == pytest.approx(by_reason.loc["met", "fraction_of_counted"])
    assert (length["q"] == length["n_met"] / length["n"]).all()
    # Closed loop: the outcome panel uses the session unit, as the ledger's q does.
    run_b = frames["runs"].loc[frames["runs"]["planner_key"].eq("pk_b"), KEY].iloc[0]
    _, sessions = explore.slo_data(req.loc[req[KEY].eq(run_b)], "interactive",
                                   frames["sessions"].loc[frames["sessions"][KEY].eq(run_b)], closed=True)
    assert set(sessions["unit"]) == {"session"}
    assert sessions["n"].sum() == 2
    assert sessions.set_index("reason").loc["met", "fraction_of_counted"] == pytest.approx(0.5)  # summary q


def test_v1_overhead_mismatch_is_flagged(monkeypatch):
    run = RUNS / "a0000000000000a1"
    monkeypatch.setattr(sensitivity, "counts_from_outputs", lambda *a, **k: {"interactive": {0.0: 1, 0.3: 1}})
    df = pd.DataFrame([{"status": "ok", "run_dir": str(run), "n_slo__interactive": 9}])
    out = sensitivity.add_columns(df, (0.3,)).iloc[0]
    assert "outputs.v1 o=0 mismatch" in out["ttft_overhead_check"]


def test_window_input_boundaries_and_no_commit_fallback():
    fleet = pd.DataFrame({KEY: "r", "t_lo": [0.0, 10.0, 20.0, 30.0], "t_hi": [10.0, 20.0, 30.0, 40.0],
                          "in_window": [False, True, True, False]})
    req = pd.DataFrame({
        KEY: "r",
        "release_s": [9.0, 25.0, 29.0, 9.0, 12.0, 12.0],
        "ttft_s": [1.0, 5.0, 0.999, 0.99, np.nan, 0.5],
        "input_tokens": [1, 10, 100, 1000, 10000, 100000],
    })
    # 10.0 is in [10, 30); 30.0 is not; 29.999 is; 9.99 is before; a null TTFT (no first token)
    # adds nothing; a first token without a client commit (engine fallback, kept by the TTFT-based
    # estimate) is counted.
    assert explore.window_input_tokens(req, fleet).to_dict() == {"r": 1 + 100 + 100000}
    # No in-window intervals: no window, no tokens (not an error).
    assert explore.window_input_tokens(req, fleet.assign(in_window=False)).empty


def test_standby_with_pp_and_pd_roles():
    runs = pd.DataFrame({KEY: ["r"], "prefill_tp": [8], "prefill_pp": [2], "decode_tp": [4], "decode_pp": [np.nan]})
    role = pd.DataFrame({
        KEY: "r", "role": ["prefill", "decode", "prefill", "decode", "prefill"],
        "t_lo": [0.0, 0.0, 10.0, 10.0, 20.0], "t_hi": [10.0, 10.0, 20.0, 20.0, 30.0],
        "in_window": [True, True, True, True, False], "replicas_standby": [1, 2, 0, 1, 5],
    })
    # prefill: 1 × 10 s × (8 × 2); decode: 3 × 10 s × 4; the out-of-window row is ignored.
    assert explore.standby_gpu_seconds(role, runs).to_dict() == {"r": 160.0 + 120.0}


def test_model_identity_from_run_toml(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.toml").write_text('[engine]\nmodel = "/home/x/configs/models/llama-3.1-70b.toml"\n')
    identity = explore.model_identity(str(run))
    assert identity == "/home/x/configs/models/llama-3.1-70b.toml"
    assert explore.model_label(identity) == "llama-3.1-70b"
    (run / "run.toml").write_text('schema = "run.v2"\n')
    assert explore.model_identity(str(run)) == explore.UNKNOWN_MODEL
    assert explore.model_identity(None) == explore.model_label(explore.UNKNOWN_MODEL) == explore.UNKNOWN_MODEL


def _closed_group(frames, **replace):
    meta, f = _group(frames, ["pk_b"])
    f.update(replace)
    return meta, {slug: (data, a) for slug, _, (_, data), _, a in explore.panels_for(meta, f, "interactive")}


def test_closed_loop_without_sessions_is_reported_not_switched(frames):
    meta, out = _closed_group(frames, sessions=pd.DataFrame())
    data, acc = out["slo_reason"]
    assert data.empty  # no silent fallback to request units
    assert acc["n_runs_dropped"] == 1 and acc["drop_reasons"] == {"run without sessions": 1}
    data, acc = out["slo_length"]
    assert set(data["unit"]) == {"turn"} and acc["n_runs_dropped"] == 0


def test_closed_loop_sessions_without_released_requests(frames):
    meta, out = _closed_group(frames, requests=pd.DataFrame())
    data, acc = out["slo_reason"]
    # Session outcomes do not depend on the request table; unreleased turns are failures.
    assert set(data["unit"]) == {"session"} and data["n"].sum() == 2
    assert data.set_index("reason").loc["met", "fraction_of_counted"] == pytest.approx(0.5)
    assert acc["n_runs_dropped"] == 0
    assert out["slo_length"][1]["drop_reasons"] == {"run without requests": 1}


def test_has_slo_nan_guard():
    assert not explore._has_slo(np.nan, "interactive")
    assert not explore._has_slo(None, "interactive")
    assert not explore._has_slo(["interactive"], None)
    assert explore._has_slo(["relaxed", "interactive"], "interactive")
    assert explore._has_slo(np.array(["interactive"], dtype=object), "interactive")


def test_siblings_deduplicated_and_pp_cleared(tmp_path):
    import tomllib

    import tomli_w

    from analysis.tests.test_outputs import A, _with_siblings

    runs = _with_siblings(tmp_path)
    cfg = tomllib.loads((runs / A / "run.toml").read_text())
    cfg["candidate"]["aggregated"]["pp"] = 2  # the representative uses PP; its sibling table does not
    (runs / A / "run.toml").write_text(tomli_w.dumps(cfg))
    rt = O.runs_table(runs).set_index("planner_key")
    sib = "pk_a+rebill:candA_allspot"
    assert rt.loc["pk_a", "aggregated_pp"] == 2
    assert pd.isna(rt.loc[sib, "aggregated_pp"])

    ctx = build_context([runs], slo="interactive", data_root=runs, ttft_overheads=(0.0,))
    loaded = explore.load_frames(ctx)
    meta = loaded.pop("runs")
    meta = meta.loc[meta["planner_key"].isin(["pk_a", sib])]
    assert len(meta) == 2
    rep = meta.loc[meta["planner_key"].eq("pk_a"), KEY].iloc[0]
    assert list(explore.representatives(meta)) == [rep]
    out = {slug: (data, a) for slug, _, (_, data), _, a in explore.panels_for(meta, loaded, "interactive")}
    latency, acc = out["latency"]
    assert list(latency[KEY]) == [rep] and acc["n_runs_deduplicated"] == 1 and acc["n_runs"] == 1
    length, acc = out["slo_length"]
    counted = loaded["requests"]
    assert length["n"].sum() == counted.loc[counted[KEY].eq(rep), "counted"].sum()
    assert acc["n_runs_dropped"] == 0
    # Cost-bearing figures keep both (re-billed) points.
    assert out["cost_split"][1]["n_runs"] == 2
