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
