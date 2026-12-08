"""analysis.frontier_charts on the synthetic frontier fixture (analysis/tests/frontier_synth.py)."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from analysis import frontier_charts as FC
from analysis import outputs as O
from analysis.tests import frontier_synth as F

WINDOW_S = F.W1 - F.W0


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    return F.make(tmp_path_factory.mktemp("frontier"))


@pytest.fixture(scope="module")
def loaded(results):
    P, Q = FC.load_points(results, "interactive", progress=False)
    return P, Q, FC.pool(P), FC.pool_budget(Q, P)


def _cfg(C, arm, shape, load):
    r = C[(C.arm == arm) & (C.candidate_key == F.cand_key(shape, arm != "on-demand")) & (C.load == load)]
    assert len(r) == 1
    return r.iloc[0]


def test_arms_and_fleet():
    assert FC.arm_key("on-demand", "failure_free", np.nan) == "on-demand"
    assert FC.arm_key("spot", "failure_free", np.nan) == "spot-ff"
    assert FC.arm_key("mixed", "long_horizon", 9.8) == "spot-h9.8"
    assert FC.arm_key("on-demand", "long_horizon", 9.8) is None
    assert FC.fleet_type([0.0]) == "on-demand" and FC.fleet_type([1.0, 1.0]) == "spot"
    assert FC.fleet_type([0.5]) == "mixed" and FC.fleet_type([0.0, 1.0]) == "mixed"
    assert FC.arm_order(["spot-h19", "spot-ff", "spot-h2.3", "on-demand"]) == \
        ["on-demand", "spot-ff", "spot-h2.3", "spot-h19"]
    # fixed colours: the same arm keeps its hue whichever arms a chart shows
    assert FC.arm_style("spot-h9.8")["color"] == FC.SLOTS[3] and FC.arm_style("on-demand")["color"] == FC.SLOTS[0]
    assert FC.pretty_model("llama-3.1-405b") == "Llama-3.1-405B"


def test_points_match_closed_forms(loaded):
    P, Q, C, QB = loaded
    assert set(C.arm) == {"on-demand", "spot-ff", "spot-h2.3", "spot-h9.8", "spot-h19"}
    for arm, shape, load in (("on-demand", "A", 0.5), ("spot-ff", "B", 2.0), ("spot-h9.8", "A", 2.0)):
        r = _cfg(C, arm, shape, load)
        h = FC.arm_hazard(arm)
        n = F.n_requests(load)
        done = n - F.n_incomplete(load, h)
        nw = int(WINDOW_S / F.DT)
        committed = done * 100 // nw * nw
        cost = F.usd_per_s(shape, arm != "on-demand") * WINDOW_S + (0.5 if h >= 9.8 else 0.0)
        assert r.committed_tokens == committed
        assert r.tok_s_per_gpu == pytest.approx(committed / WINDOW_S / F.gpus(shape))
        assert r.cost_usd == pytest.approx(cost)
        assert r.usd_per_mtok == pytest.approx(cost / committed * 1e6)
        assert r.usd_per_request == pytest.approx(cost / done)
        assert r.completion == pytest.approx(done / n)
        assert r.cost_transfer_usd == pytest.approx(0.5 if h >= 9.8 else 0.0)
        assert r.kills == (1 if h >= 9.8 else 0)


def test_pool_replicates_mean_min_max(loaded):
    P, Q, C, QB = loaded
    runs = P[(P.arm == "spot-ff") & (P.candidate_key == "candBs") & (P.load == 2.0)]
    assert len(runs) == 2
    r = _cfg(C, "spot-ff", "B", 2.0)
    assert r.n_reps == 2
    v = runs.user_tok_s_p50.to_numpy()
    assert r.user_tok_s_p50 == pytest.approx(v.mean())
    assert r.user_tok_s_p50_lo == pytest.approx(v.min()) and r.user_tok_s_p50_hi == pytest.approx(v.max())
    assert v.min() < v.max()  # the replicates differ (different seeds)


def test_undefined_metrics_are_nan():
    req = pd.DataFrame({"run_id": ["r"] * 2, "counted": [True, True], "status": ["timed_out"] * 2,
                        "tpot_s": [np.nan, np.nan], "ttft_s": [np.nan, np.nan], "delivered_tokens": [0, 0]})
    fl = pd.DataFrame({"run_id": ["r"], "t_lo": [0.0], "t_hi": [10.0], "in_window": [True],
                       "committed_tokens": [0], "transfer_usd": [0.0]})
    ro = pd.DataFrame({"run_id": ["r"], "t_lo": [0.0], "t_hi": [10.0], "in_window": [True], "role": ["aggregated"],
                       "output_tokens": [0], "cost_total_usd": [1.0]})
    f = O.frontier_points(req, fl, gpus=1, ts_role=ro).iloc[0]
    assert f.cost_usd == 1.0
    assert math.isnan(f.usd_per_mtok) and math.isnan(f.usd_per_request) and math.isnan(f.user_tok_s_p50)
    assert f.n_completed == 0 and f.completion == 0.0


def test_budget_q():
    req = pd.DataFrame({"counted": [True] * 5 + [False], "status": ["completed"] * 4 + ["timed_out", "completed"],
                        "ttft_s": [0.1, 0.1, 9.0, 0.1, np.nan, 0.1], "tpot_s": [0.01, 0.05, 0.01, np.nan, np.nan, 0.01],
                        "max_gap_s": [np.nan] * 6, "input_tokens": [100] * 6})
    q = FC._budget_q(req, (2.0, 0.0, math.inf, math.inf), speeds=np.array([10.0, 50.0, 200.0]))
    # counted: 5; TTFT pass + completed: rows 0, 1, 3 (3 has a null TPOT: passes every budget)
    assert q.tolist() == pytest.approx([3 / 5, 2 / 5, 1 / 5])


def test_envelope_and_crossover():
    C = pd.DataFrame({"arm": ["a"] * 4, "user_tok_s_p50": [10, 20, 30, 15], "usd_per_mtok": [1, 2, 5, 3.0]})
    e = FC.envelope(C, "usd_per_mtok", "min")
    assert e.user_tok_s_p50.tolist() == [10, 20, 30]  # (15, 3) is dominated by (20, 2)
    t = FC.envelope(C.assign(tp=[5, 4, 1, 6]), "tp", "max")
    assert t.user_tok_s_p50.tolist() == [15, 20, 30]
    B = pd.DataFrame({"arm": ["on-demand"] * 4 + ["spot-h9.8"] * 3 + ["spot-h19"] * 2,
                      "speed": [1, 2, 3, 4, 1, 2, 3, 1, 2],
                      "usd_per_mtok": [5, 5, 5, 6, 1, 6, 2, 1, 1]})
    x = FC.crossovers(B, "usd_per_mtok", ["spot-h9.8", "spot-h19", "spot-h2.3"]).set_index("arm")
    # h9.8: OD wins at 2, loses at 3, wins at 4 (spot infeasible): stable from 4
    assert x.loc["spot-h9.8", "crossover_speed"] == 4 and x.loc["spot-h9.8", "od_ever_cheapest"]
    assert x.loc["spot-h19", "crossover_speed"] == 3
    assert not x.loc["spot-h2.3", "spot_feasible"] and x.loc["spot-h2.3", "crossover_speed"] == 1


def test_isolated_kill():
    lo = np.arange(0.0, 3000.0, 10.0)
    fl = pd.DataFrame({"t_lo": lo, "in_window": (lo >= 600) & (lo < 2990), "kills": 0})
    fl.loc[fl.t_lo.isin([700, 1200, 1300]), "kills"] = 1  # 700: no 5 min lead; 1200/1300 together
    assert math.isnan(FC._isolated_kill(fl.assign(t_hi=lo + 10)))
    fl.loc[fl.t_lo == 1300, "kills"] = 0
    assert FC._isolated_kill(fl.assign(t_hi=lo + 10)) == 1200


def test_cli_end_to_end(results, tmp_path):
    out = tmp_path / "figs"
    assert FC.main([str(results), "--out", str(out), "--quiet"]) == 0
    for n in ("01_throughput", "02_cost_per_mtok", "03_cost_per_request", "04a_slo_budget_cost_per_mtok",
              "04b_slo_budget_cost_per_request", "05_phase", "06_eviction_penalty", "07_eviction_anatomy",
              "08_cost_breakdown", "09_latency_cdfs", "10_shapes"):
        assert (out / f"{n}.png").stat().st_size > 0 and (out / f"{n}.pdf").stat().st_size > 0
        assert (out / f"{n}.csv").is_file()
    for n in ("points_runs", "points_pooled", "envelopes", "slo_budget_q", "crossovers"):
        assert len(pd.read_csv(out / f"{n}.csv")) > 0
    Fd = json.loads((out / "findings.json").read_text())
    assert Fd["model"] == "llama-3.1-8b" and Fd["precision"] == "BF16" and Fd["n_runs"] == 21
    # the anatomy run is the isolated kill of a 9.8/day run of the headline candidate
    assert Fd["anatomy"]["kill_t_s"] == F.KILL_T and Fd["anatomy"]["arm"] == "spot-h9.8"
    an = pd.read_csv(out / "07_eviction_anatomy.csv")
    assert an.t_rel_s.min() == pytest.approx(-300) and an.loc[an.t_rel_s == 0, "kills"].item() == 1
    # spot at h >= 9.8 loses ~10-19 % of requests: it never meets q >= 0.95, on-demand wins
    x = pd.read_csv(out / "crossovers.csv")
    x = x[x.metric == "usd_per_mtok"].set_index("arm")
    assert not x.loc["spot-h19", "spot_feasible"] and x.loc["spot-ff", "spot_feasible"]
    ph = pd.read_csv(out / "05_phase.csv")
    assert set(ph[ph.hazard == 19].winner) <= {"on-demand", "none"}
    assert "spot" in set(ph[ph.hazard == 0].winner)
    # penalty: matched configs, positive cost change growing with hazard
    pen = pd.read_csv(out / "06_eviction_penalty.csv")
    med = pen.groupby("hazard").pct_usd_per_mtok.median()
    assert med.is_monotonic_increasing and med.iloc[-1] > 0
    # envelopes: on-demand configs cost more per token than spot without evictions
    env = pd.read_csv(out / "envelopes.csv")
    e = env[env.chart == "cost_per_mtok"].groupby("arm").usd_per_mtok.min()
    assert e["spot-ff"] == pytest.approx(F.SPOT_DISCOUNT * e["on-demand"], rel=0.02)


def test_multiple_results_dirs(results, tmp_path):
    out = tmp_path / "figs"
    assert FC.main([str(results), str(results), "--out", str(out), "--quiet"]) == 0
    assert (out / results.name / "findings.json").is_file()  # frontier-<model> dirs drop the prefix


def test_review_fixes(loaded, results, tmp_path):
    P, Q, C, QB = loaded
    # a duplicate (config, rep) row (e.g. one on-demand sibling re-billed from two representatives)
    # is not a replicate
    dup = pd.concat([P, P[P.arm == "on-demand"].head(1)], ignore_index=True)
    assert FC.pool(dup).n_reps.max() == 2 and len(FC.pool(dup)) == len(C)
    # per-run $/Mtok parts (refund negative) sum to the run's $/Mtok
    parts = P[[f"mtok_{p}" for p in FC.COST_PARTS + ("refunded",)]].sum(axis=1)
    assert np.allclose(parts, P.usd_per_mtok)
    # envelope completion floor: h=19 configs complete ~81 %, so none is eligible at 0.95
    assert not (FC.envelope(C, "usd_per_mtok", "min", min_completion=0.95).arm == "spot-h19").any()
    assert (FC.envelope(C, "usd_per_mtok", "min").arm == "spot-h19").any()
    # non-finite values never reach findings.json (strict JSON)
    assert FC._finite({"a": [math.inf, np.float64("nan"), 1.0]}) == {"a": [None, None, 1.0]}
    out = tmp_path / "f"
    FC.main([str(results), "--out", str(out), "--quiet", "--min-completion", "0"])
    json.loads((out / "findings.json").read_text(), parse_constant=lambda c: pytest.fail(c))
    cdf = pd.read_csv(out / "09_latency_cdfs.csv")
    assert (cdf.n_counted > 0).all()


def test_coordinator_fixes(loaded, results, tmp_path):
    P, Q, C, QB = loaded
    # on-demand points are policy-neutral (the planner's dedup keeps an arbitrary policy's copy)
    assert set(P.loc[P.arm == "on-demand", "policy_label"]) == {FC.ON_DEMAND_POLICY}
    assert set(P.loc[P.arm == "spot-ff", "policy_label"]) == {"drain@notice"}
    # billed GPUs come from the provider table (the fixture has no provider.toml: TP × replicas)
    assert set(P.loc[P.candidate_key == "candBs", "gpus"]) == {8}
    # saturated configs (h=9.8 and 19 complete ~90 % and ~81 %) are flagged and never on an envelope
    out = tmp_path / "f"
    FC.main([str(results), "--out", str(out), "--quiet"])
    pooled = pd.read_csv(out / "points_pooled.csv")
    sat = pooled[pooled.saturated]
    assert set(sat.arm) == {"spot-h9.8", "spot-h19"} and len(sat) == 8
    env = pd.read_csv(out / "envelopes.csv")
    assert not env.arm.isin(["spot-h9.8", "spot-h19"]).any() and not env.saturated.any()


def test_replay_arm_helpers(tmp_path):
    assert FC.arm_key("spot", "long_horizon", np.nan, "skypilot-us-west-2c") == "replay-us-west-2c"
    assert FC.arm_key("on-demand", "long_horizon", np.nan, "skypilot-us-west-2c") is None
    assert FC.arm_key("spot", "failure_free", np.nan, "skypilot-us-west-2c") == "spot-ff"
    assert FC.arm_order(["replay-us-east-1f", "spot-h9.8", "replay-us-east-2a", "on-demand"]) == \
        ["on-demand", "spot-h9.8", "replay-us-east-2a", "replay-us-east-1f"]  # replay by fitted h of the AZ
    st, fit = FC.arm_style("replay-us-west-2c"), FC.arm_style("spot-h9.8")
    assert st["color"] == fit["color"] and st["mfc"] == "white" and fit["mfc"] == fit["color"]
    # exposure: running from before the window until the notice; only provider notices in the window count
    f = tmp_path / "instances.jsonl"
    rows = [{"market": "spot", "running_s": -10.0, "noticed_s": 300.0, "ended_s": 420.0, "initiator": "provider"},
            {"market": "spot", "launched_s": 50.0, "running_s": None, "noticed_s": None, "ended_s": None},
            {"market": "spot", "running_s": 0.0, "noticed_s": 900.0, "initiator": "provider"},  # notice after hi
            {"market": "on_demand", "running_s": 0.0}]
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    days, n = FC.window_exposure(tmp_path, 100.0, 600.0)
    assert n == 1 and days == pytest.approx((200 + 500 + 500) / 86400)


def test_replay_pairs_status():
    C = pd.DataFrame({
        "arm": ["spot-ff", "replay-x", "spot-ff", "replay-x", "spot-ff", "replay-x"],
        "candidate_key": ["a", "a", "b", "b", "c", "c"], "load": 1.0, "hazard": [0, 2, 0, 2, 0, 2],
        "usd_per_mtok": [10.0, 11.0, 10.0, 9.0, np.nan, np.nan], "tok_s_per_gpu": [5.0, 4.0, 5.0, 6.0, 0.0, 0.0],
        "completion": [1.0, 0.9, 0.5, 0.6, 0.0, 0.0], "q_interactive": [0.9, 0.8, 0.2, 0.2, 0.0, 0.0]})
    T = FC.replay_pairs(C, "interactive", 0.95, "x").set_index("candidate_key")
    assert list(T.status) == ["healthy", "overloaded", "zero-output"]
    assert T.loc["a", "pct_usd_per_mtok"] == pytest.approx(10.0)
    assert T.loc["a", "pct_tok_s_per_gpu"] == pytest.approx(-20.0)
    assert T.loc["a", "d_q_pts"] == pytest.approx(-10.0)
    assert T.loc["b", "pct_tok_s_per_gpu"] == pytest.approx(20.0)  # the overload artefact: flagged, not hidden
    assert np.isnan(T.loc["c", "pct_tok_s_per_gpu"])
    # pooled: a failure-free config with one replicate committing nothing is zero-output too
    C["tok_s_per_gpu_lo"] = [5.0, 4.0, 0.0, 6.0, 0.0, 0.0]
    T = FC.replay_pairs(C, "interactive", 0.95, "x").set_index("candidate_key")
    assert list(T.status) == ["healthy", "zero-output", "zero-output"]


def test_replay_end_to_end(results, tmp_path):
    rr = F.make(tmp_path / "rr", replay=True)
    fit_out = tmp_path / "fit"
    FC.main([str(results), "--out", str(fit_out), "--quiet"])
    out = tmp_path / "rep"
    assert FC.main([str(rr), "--out", str(out), "--quiet", "--compare-fitted", str(fit_out)]) == 0
    for f in ("11_replay_vs_fitted.png", "11_replay_vs_fitted.pdf", "11_replay_vs_fitted.csv",
              "11_replay_vs_fitted_medians.csv"):
        assert (out / f).is_file(), f
    Fd = json.loads((out / "findings.json").read_text())
    assert Fd["replay"]["realised_h"]["replay-us-west-2c"] == pytest.approx(F.REPLAY_REALISED_H)
    assert Fd["replay"]["fitted_h"]["replay-us-west-2c"] == 9.8
    T = pd.read_csv(out / "11_replay_vs_fitted.csv")
    assert set(T.source) == {"this sweep", "compare-fitted"}
    assert set(T.loc[T.source == "compare-fitted", "arm"]) == {"spot-h2.3", "spot-h9.8", "spot-h19"}
    rp = T[T.arm == "replay-us-west-2c"]
    assert (rp.status == "healthy").all() and len(rp) == 4
    # replay behaves like h = 4: 4 % of requests unfinished, same bill → about +4.2 % $/Mtok
    assert rp.pct_usd_per_mtok.median() == pytest.approx(100 * (1 / 0.96 - 1), abs=0.6)
    assert np.allclose(rp.hazard, F.REPLAY_REALISED_H)
    # the replay arm is a row of the phase chart and a point of the penalty chart
    assert "replay-us-west-2c" in set(pd.read_csv(out / "05_phase.csv")["row"])
    assert "replay-us-west-2c" in set(pd.read_csv(out / "06_eviction_penalty.csv")["arm"])


def test_cached_catalog(results, monkeypatch):
    calls = []
    real = O._catalog_uncached
    monkeypatch.setattr(O, "_catalog_uncached", lambda *a, **k: calls.append(1) or real(*a, **k))
    runs = results / "runs"
    O.load_requests(runs, ["pk001"], columns=["counted"])
    O.load_requests(runs, ["pk002"], columns=["counted"])
    assert len(calls) == 2  # outside the block every call re-reads the run dirs
    with O.cached_catalog():
        O.load_requests(runs, ["pk001"], columns=["counted"])
        O.load_requests(runs, ["pk002"], columns=["counted"])
        with O.cached_catalog():  # nested blocks share the outer cache
            O.load_timeseries(runs, "fleet", ["pk003"])
    assert len(calls) == 3
    O.load_requests(runs, ["pk001"], columns=["counted"])
    assert len(calls) == 4


def test_realised_losses_and_note():
    P = pd.DataFrame({
        "arm": ["spot-h9.8", "spot-h9.8", "spot-h9.8", "spot-ff", "spot-h2.3"],
        "hazard": [9.8, 9.8, 9.8, np.nan, 2.3], "rep": [0, 0, 0, 0, 0],
        "aggregated_instance_type": ["a", "a", "b", "a", "a"],
        "aggregated_spot_fraction": [1.0, 1.0, 1.0, 1.0, 0.5],
        "realized_hazard": [40.0, 60.0, 0.0, np.nan, 18.0]})
    T = FC.realised_losses(P)
    r = T.set_index(["spot_instance_types", "nominal_hazard"])
    assert r.loc[("a", 9.8), "realised_median"] == 50.0 and r.loc[("a", 9.8), "n_runs"] == 2
    assert r.loc[("b", 9.8), "realised_max"] == 0.0 and len(T) == 3
    assert FC.loss_note(T, 9.8) == "realised spot losses/instance-day at nominal h=9.8: a 50, 0 for b"
    assert FC.loss_note(T, 19.0) == "" and FC.realised_losses(P.drop(columns="realized_hazard")).empty


def test_discover_skips_pilot(tmp_path):
    for d in ("runs", "plan", "pilot/p1/runs"):
        (tmp_path / d).mkdir(parents=True)
    for d in ("runs", "pilot/p1/runs"):
        (tmp_path / d / "index.jsonl").write_text("")
    (tmp_path / "plan" / "plan.jsonl").write_text("")
    assert FC.discover(tmp_path) == ([tmp_path / "runs"], [tmp_path / "plan"])
    FC.INCLUDE_PILOT[0] = True
    try:
        assert FC.discover(tmp_path)[0] == [tmp_path / "pilot/p1/runs", tmp_path / "runs"]
    finally:
        FC.INCLUDE_PILOT[0] = False


def test_refund_off():
    P = pd.DataFrame({"cost_usd": [60.0, 0.0, 100.0], "cost_refunded_usd": [40.0, 0.0, 0.0],
                      "usd_per_mtok": [6.0, np.nan, 10.0], "usd_per_request": [0.6, np.nan, 1.0]})
    FC.add_refund_off(P)
    assert np.allclose(P["usd_per_mtok_norefund"].iloc[[0, 2]], [10.0, 10.0])
    assert np.isclose(P["usd_per_request_norefund"].iloc[0], 1.0)
    assert np.allclose(P["refund_share"], [0.4, 0.0, 0.0])


def test_discover_match(tmp_path):
    for d in ("runs-agg", "runs-pd", "runs-full-pd", "plan-agg", "plan-pd"):
        (tmp_path / d).mkdir()
        (tmp_path / d / ("plan.jsonl" if d.startswith("plan") else "index.jsonl")).write_text("")
    FC.DIR_MATCH[0] = "-pd$"
    try:
        assert FC.discover(tmp_path) == ([tmp_path / "runs-full-pd", tmp_path / "runs-pd"], [tmp_path / "plan-pd"])
    finally:
        FC.DIR_MATCH[0] = ""
    assert len(FC.discover(tmp_path)[0]) == 3


# ------------------------------------------------------------------ charts 13-16 (shapes vs speed)
def _tiny():
    """Hand-built pooled configs + budget attainment: shapes X (cheap, p5 TP8 PP2 ×2) and Y (dear,
    g6e TP4 ×4). spot-ff holds X under two policies (exact tie; only ``x`` runs with evictions);
    at h = 9.8, X attains 0.5 (misses) and Y 0.99, under policies ``restart`` (x, y) and ``other`` (x2b)."""
    sp = FC.SPEED_GRID[:3]
    rows, q = [], []

    def add(arm, ck, shape, cost, qv, pol="restart", kills=0.0, speed=20.0):
        it, tp, pp, reps = shape
        d = {"arm": arm, "candidate_key": ck, "load": 1.0, "usd_per_mtok_norefund": cost, "usd_per_mtok": cost,
             "usd_per_mtok_norefund_lo": cost, "usd_per_mtok_norefund_hi": cost, "n_reps": 1,
             "fleet": "on-demand" if arm == "on-demand" else "spot", "aggregated_instance_type": it,
             "aggregated_tp": tp, "aggregated_pp": pp, "aggregated_replicas": reps,
             "aggregated_spot_fraction": 0.0 if arm == "on-demand" else 1.0, "policy": pol,
             "policy_label": pol, "kills": kills, FC.X: speed, "completion": 1.0, "q_interactive": qv}
        d["shape"] = FC.shape_label(pd.Series(d))
        rows.append(d)
        q.extend({"arm": arm, "candidate_key": ck, "load": 1.0, "speed": s, "q": qv} for s in sp)
    X_, Y_ = ("p5.48xlarge", 8, 2, 2), ("g6e.12xlarge", 4, 1, 4)
    add("on-demand", "xo", X_, 10.0, 0.99)
    add("on-demand", "yo", Y_, 20.0, 0.99)
    add("spot-ff", "x2", X_, 4.0, 0.99, pol="other")  # tie, never run with evictions: not the naive pick
    add("spot-ff", "x", X_, 4.0, 0.99)
    add("spot-ff", "y", Y_, 8.0, 0.99)
    add("spot-ff", "x2b", X_, 4.5, 0.99, pol="other")
    add("spot-h9.8", "x", X_, 4.4, 0.5, kills=3.0, speed=10.0)
    add("spot-h9.8", "y", Y_, 8.8, 0.99, kills=1.0, speed=19.0)
    add("spot-h9.8", "x2b", X_, 4.6, 0.97, pol="other", kills=2.0, speed=18.0)
    return pd.DataFrame(rows), pd.DataFrame(q), sp


def test_shape_parts():
    r = pd.Series({"aggregated_instance_type": "g6e.24xlarge", "aggregated_tp": 8, "aggregated_pp": 3,
                   "aggregated_replicas": 2, "aggregated_spot_fraction": 0.5})
    p = FC.shape_parts(r, {"g6e.24xlarge": 4})
    assert p["label"] == "TP8 PP3 ×2" and p["types"] == "g6e.24xl" and p["mixed"]
    assert p["aggregated_gpus_per_replica"] == 24 and p["aggregated_nodes_per_replica"] == 6
    assert p["aggregated_n_replicas"] == 2
    pd_ = pd.Series({"prefill_instance_type": "p5.48xlarge", "prefill_tp": 4, "prefill_replicas": 1,
                     "decode_instance_type": "g6e.48xlarge", "decode_tp": 8, "decode_replicas": 2})
    q = FC.shape_parts(pd_, {})
    assert q["label"] == "P TP4 ×1 / D TP8 ×2" and q["types"] == "P p5.48xl / D g6e.48xl"


def test_winners_and_agreement():
    C, QB, sp = _tiny()
    W = FC.winners(C, QB, 0.95, "usd_per_mtok_norefund")
    w = W.set_index(["arm", "speed"])
    assert (w.loc["on-demand", "label"] == "TP8 PP2 ×2").all() and (w.loc["spot-ff", "label"] == "TP8 PP2 ×2").all()
    # at h = 9.8 x misses (q 0.5): the cheapest meeting config is x2b (same shape, other policy)
    assert (w.loc["spot-h9.8", "candidate_key"] == "x2b").all()
    a = FC.shape_agreement(W, "spot-ff", "on-demand")
    assert a == {"n": 3, "same_shape": 3, "same_config": 3, "differ_speeds": []}


def test_naive_regret():
    C, QB, sp = _tiny()
    N = FC.naive_picks(C, QB, 0.95, "usd_per_mtok_norefund")
    assert list(N["candidate_key"]) == ["x"] * 3  # the tie goes to the candidate run with evictions
    T = FC.naive_regret(C, QB, 0.95, "usd_per_mtok_norefund")
    assert len(T) == 3 and set(T["arm"]) == {"spot-h9.8"}
    r = T.iloc[0]
    assert r["match"] == "same candidate" and r["naive_q_ev"] == 0.5 and not r["naive_meets_ev"]
    assert r["d_q_pts"] == pytest.approx(-49.0)
    assert r["aware_candidate_key"] == "x2b" and r["same_shape"] and not r["same_pick"]
    assert r["aware_vs_naive_predicted_pct"] == pytest.approx(100 * (4.6 / 4.0 - 1))
    assert r["naive_ev_vs_aware_pct"] == pytest.approx(100 * (4.4 / 4.6 - 1))
    S = FC.regret_summary(T)["spot-h9.8"]
    assert S["naive_misses"] == 3 and S["naive_miss_share"] == 1.0 and S["aware_infeasible"] == 0
    # a naive candidate missing from the eviction arm is matched by shape and load
    C2 = C[~((C.arm == "spot-h9.8") & (C.candidate_key == "x"))]
    T2 = FC.naive_regret(C2, QB[~((QB.arm == "spot-h9.8") & (QB.candidate_key == "x"))], 0.95, "usd_per_mtok_norefund")
    assert T2.iloc[0]["match"] == "same shape, other" and T2.iloc[0]["naive_meets_ev"]


def test_policy_table():
    C, QB, sp = _tiny()
    B, Fr = FC.policy_table(C, QB, 0.95, "usd_per_mtok_norefund", 9.8, "interactive")
    assert set(B["policy"]) == {"restart", "other"}
    assert set(B[B.policy == "restart"]["candidate_key"]) == {"y"}  # x misses under restart
    f = Fr[Fr.policy == "restart"].set_index("candidate_key")
    assert f.loc["x", "q_interactive"] == 0.5 and f.loc["x", "speed_ratio"] == pytest.approx(0.5)
    assert FC.policy_name("overprovision_fallback") == "SpotHedge-style (single zone)"


def test_shape_charts_end_to_end(results, tmp_path):
    out = tmp_path / "figs"
    assert FC.main([str(results), "--out", str(out), "--quiet", "--caveat", "seed 1 only"]) == 0
    for n in ("13_shape_strip", "14_shape_size", "15_naive_regret"):
        assert (out / f"{n}.png").stat().st_size > 0 and (out / f"{n}.csv").is_file()
    Fd = json.loads((out / "findings.json").read_text())
    sc = Fd["shape_charts"]
    assert sc["cost_metric"] == "usd_per_mtok_norefund"
    assert sc["shape_strip"]["agreement"]["spot-ff_vs_on-demand"]["n"] > 0
    T = pd.read_csv(out / "15_naive_regret.csv")
    assert set(T["arm"]) <= {"spot-h2.3", "spot-h9.8", "spot-h19"} and len(T)
    # re-render only 13-16 from the cached CSVs into another dir: same tables
    out2 = tmp_path / "figs2"
    assert FC.main([str(out), "--shape-charts-only", "--out", str(out2)]) == 0
    pd.testing.assert_frame_equal(pd.read_csv(out2 / "15_naive_regret.csv"), T)
    assert "shape_charts" in json.loads((out2 / "findings.json").read_text())


def test_offset_colliding_reps():
    rt = pd.DataFrame({"runs_dir": ["a/runs"] * 2 + ["b/runs"] * 3, "arm": ["spot-h2.3"] * 5,
                       "candidate_key": ["c"] * 5, "load": [1.0, 2.0, 1.0, 1.0, 4.0], "rep": [0, 0, 0, 1, 0]})
    out = FC.offset_colliding_reps(rt)
    assert list(out["rep"]) == [0, 0, 1, 2, 1]  # b's reps 0-1 become 1-2 (load 4 shifts with its dir)
    one = rt[rt.runs_dir == "a/runs"]
    assert list(FC.offset_colliding_reps(one)["rep"]) == [0, 0]
