"""PP experiment 1 analysis (analysis.pp_exp) on small synthetic ledgers / event tables."""
import math

import numpy as np
import pandas as pd
import pytest

from analysis import pp_exp as X

SLO = "interactive"


def _ledger():
    """Two cells x two reps x {PP5 on 1-GPU, single TP4, single TP8}. Held-out reps 2, 3;
    selection reps 0, 1. Costs/n_slo chosen so the answers are hand-checkable."""
    rows = []
    cands = {
        "pp5": dict(aggregated_instance_type="g6e.2xlarge", aggregated_tp=1, aggregated_pp=5,
                    aggregated_multi_instance="pp", aggregated_replicas=2, policy="vllm_restart"),
        "tp4": dict(aggregated_instance_type="g7e.24xlarge", aggregated_tp=4, aggregated_pp=np.nan,
                    aggregated_multi_instance=None, aggregated_replicas=1, policy="drain"),
        "tp8": dict(aggregated_instance_type="p5.48xlarge", aggregated_tp=8, aggregated_pp=np.nan,
                    aggregated_multi_instance=None, aggregated_replicas=1, policy="drain"),
    }
    # cost per rep, n_slo per rep (n_counted = 100 everywhere)
    vals = {"pp5": (80.0, 95), "tp4": (100.0, 98), "tp8": (300.0, 99)}
    for cell in ("c1", "c2"):
        for rep in range(4):
            split = "selection" if rep < 2 else "heldout"
            for k, c in cands.items():
                cost, n = vals[k]
                if k == "pp5" and cell == "c2":
                    cost = 120.0  # PP worse in the second cell
                rows.append(dict(c, meta_candidate_key=k, meta_cell=cell, rep=rep, split=split, mode="long_horizon",
                                 status="ok", cost=cost + rep, **{f"n_slo__{SLO}": n}, n_counted=100,
                                 run_id=f"{cell}-{k}-{rep}", t_warm_s=0.0, t_end_s=86400.0,
                                 provider_losses=10.0 if k == "pp5" else 2.0,
                                 spot_exposure_instance_days=10.0 if k == "pp5" else 1.0))
    return pd.DataFrame(rows)


def test_arm_shape_and_gpus():
    d = X.annotate(_ledger())
    assert set(d.loc[d.meta_candidate_key == "pp5", "arm"]) == {"pp"}
    assert set(d.loc[d.meta_candidate_key != "pp5", "arm"]) == {"single"}
    assert d.loc[d.meta_candidate_key == "pp5", "shape"].iloc[0] == "g6e.2xlarge TP1 PP5"
    assert d.loc[d.meta_candidate_key == "tp8", "shape"].iloc[0] == "p5.48xlarge TP8"
    assert list(d.loc[d.meta_candidate_key.isin(["pp5", "tp8"]), "gpus_per_replica"].unique()) == [5, 8]


def test_timing_label_equal_then_per_stage():
    pp_cfg = {"roles": {"aggregated": {"pp": {"stage_layers": [16] * 5}}}}
    assert X.timing_label(pp_cfg) == "vLLM 0.32-class, sync V1 Q=P, equal-stage split"
    assert X.timing_label({"candidate": {}}) == "vLLM 0.32-class"
    per = {"roles": {"aggregated": {"pp": {"stage_layers": [16] * 5, "stage_extras_ms": [0.1, 0, 0, 0, 3.2]}}}}
    assert X.timing_label(per).endswith("per-stage split")
    async_cfg = dict(pp_cfg, engine={"scheduler": {"pipeline": {"runner": "async V2 Q=P+1"}}})
    assert X.timing_label(async_cfg) == "vLLM 0.32-class, async V2 Q=P+1, equal-stage split"
    mixed = pd.DataFrame({"aggregated_pp": [5, 5], "aggregated_instance_type": ["a", "a"], "aggregated_tp": [1, 1],
                          "timing_label": [X.timing_label(pp_cfg), X.timing_label(per)]})
    with pytest.raises(ValueError, match="mix timing modes"):
        X.check_single_timing_mode(mixed)


def _manifest(timing):
    return {"components": {"engine": [{"role": "aggregated", "pp": {"timing": timing}}]}}


def test_timing_label_reads_the_resolved_mode_from_the_manifest():
    # A handwritten PP config with no timing field ran the per-stage default: the manifest says so.
    bare = {"roles": {"aggregated": {"pp": {"stage_layers": [16] * 5}}}}
    per = _manifest({"model": "per-stage (AISim layers + embedding/lm_head)",
                     "stage_split": {"mode": "per_stage", "stage_layers": [16] * 5,
                                     "extras_s": [1e-5, 0, 0, 0, 3e-3]}})
    assert X.timing_label(bare, per).endswith("per-stage split")
    # Equal mode: the legacy manifest form (no stage_split), even if the config is unlabeled.
    eq = _manifest({"model": "equal-stage split: tau = T(b)/P of the pp=1 traversal priced at submission"})
    assert X.timing_label(bare, eq).endswith("equal-stage split")
    assert X.manifest_stage_split(eq, "aggregated") == {"mode": "equal"}
    # The manifest wins over the config; a historical manifest without PP timing falls back to it.
    pipe_only = dict(bare, engine={"scheduler": {"pipeline": {"stage_timing": "per_stage"}}})
    assert X.timing_label(pipe_only, eq).endswith("equal-stage split")
    assert X.timing_label(pipe_only, {"components": {"engine": [{"role": "aggregated"}]}}).endswith("per-stage split")
    assert X.timing_label(bare, None).endswith("equal-stage split")


def test_ladder_split_comes_from_the_manifest_with_the_engine_fallback():
    from analysis import pp_ladder as LD

    per = _manifest({"stage_split": {"mode": "per_stage", "stage_layers": [2, 2], "extras_s": [1.0, 3.0]}})
    assert LD.run_split(per) == ([2, 2], [1.0, 3.0])
    assert LD.run_split(_manifest({"model": "equal-stage split"})) is None
    assert LD.run_split(None) is None
    # T < E: the engine gives the extras T pro rata (StageSplit::stage_times).
    assert LD.stage_times(2.0, [2, 2], [1.0, 3.0]) == [0.5, 1.5]
    assert LD.stage_times(6.0, [2, 2], [1.0, 3.0]) == [2.0, 4.0]


def test_frontier_flags():
    fr = X.frontier(_ledger(), SLO)
    c1 = fr[fr.meta_cell == "c1"].set_index("meta_candidate_key")
    # c1: pp5 cheapest (J ≈ 81.5/95), tp4 higher Q, tp8 highest Q: all on the global front
    assert c1.loc["pp5", "J"] == pytest.approx((80 * 4 + 6) / (95 * 4))
    assert c1.loc["pp5", "Q"] == pytest.approx(0.95)
    assert c1["front_all"].all()
    c2 = fr[fr.meta_cell == "c2"].set_index("meta_candidate_key")
    # c2: pp5 is dominated by tp4 (more expensive and lower Q) but on its own arm's front
    assert not c2.loc["pp5", "front_all"] and c2.loc["pp5", "front_arm"]


def test_paired_vs_single_selects_on_selection_evaluates_heldout():
    pv = X.paired_vs_single(_ledger(), SLO, q_min=0.97).set_index("meta_cell")
    # best single with Q >= 0.97 on selection reps is tp4 (J 100.5/98 < 300.5/99)
    assert set(pv["single_candidate"]) == {"tp4"}
    assert (pv["n_reps"] == 2).all() and set(pv["eval_split"]) == {"heldout"}
    # c1 held-out reps 2, 3: J_pp = (82 + 83) / 190, J_tp4 = (102 + 103) / 196
    want = math.log((165 / 190) / (205 / 196))
    assert pv.loc["c1", "log_J_ratio"] == pytest.approx(want)
    assert pv.loc["c1", "dQ"] == pytest.approx(0.95 - 0.98)
    assert pv.loc["c2", "log_J_ratio"] > 0  # PP more expensive per SLO-met request in c2
    assert pv.loc["c1", "pp_shape"] == "g6e.2xlarge TP1 PP5"


def _events():
    """Run r1: replica 0 lost at 100 (provider, one victim), rejoins at 320; drained at 500 then
    rejoins at 530; replica 1 lost at 900 (two victims in one event) and never rejoins."""
    def row(t, seq, rid, gen, tr, st, victims=()):
        return dict(run_id="r1", t_s=t, seq=seq, role="aggregated", replica_id=rid, generation=gen, layout_id=0,
                    transition=tr, state=st, p=5, worker=rid, member_ids=[10 * rid + i for i in range(5)],
                    causal_instance_ids=list(victims), causal_event_ids=[1] * len(victims), failure_json=None)
    return pd.DataFrame([
        row(0, 0, 0, 0, "joined", "serving"), row(0, 1, 1, 0, "joined", "serving"),
        row(100, 2, 0, 0, "invalidated", "orphaned", [2]),
        row(320, 3, 0, 1, "joined", "serving"),
        row(500, 4, 0, 1, "drained", "orphaned"),
        row(530, 5, 0, 2, "joined", "serving"),
        row(900, 6, 1, 0, "invalidated", "orphaned", [11, 13]),
    ])


def test_replica_episodes_and_downtime():
    eps = X.replica_episodes(_events(), {"r1": (0.0, 1000.0)})
    assert list(eps["cause"]) == ["provider", "drain", "provider"]
    assert list(eps["down_s"].iloc[:2]) == [220.0, 30.0]
    assert eps["censored"].tolist() == [False, False, True]
    assert eps["down_in_window_s"].tolist() == [220.0, 30.0, 100.0]
    dt = X.replica_downtime(eps).set_index("replica_id")
    assert dt.loc[0, "restarts"] == 1 and dt.loc[0, "episodes"] == 2 and dt.loc[0, "down_s"] == 250.0
    assert dt.loc[1, "restarts"] == 1 and dt.loc[1, "censored"] == 1 and dt.loc[1, "down_s"] == 0.0
    assert dt.loc[1, "down_in_window_s"] == 100.0


def test_degraded_time_from_summary_columns():
    df = pd.DataFrame({"run_id": ["a", "b"], "aggregated_pp": [5, np.nan], "aggregated_tp": [1, 8],
                       "replicas_aggregated_orphaned_replica_s": [100.0, np.nan],
                       "replicas_aggregated_reconfiguring_replica_s": [50.0, np.nan],
                       "replicas_aggregated_serving_p5_replica_s": [800.0, np.nan],
                       "replicas_aggregated_serving_p4_replica_s": [50.0, np.nan]})
    d = X.degraded_time(df).set_index("run_id")
    assert d.loc["a", "down_frac"] == pytest.approx(150 / 1000)
    assert d.loc["a", "degraded_frac"] == pytest.approx(50 / 1000)
    assert d.loc["a", "serving_full_s"] == 800.0
    assert math.isnan(d.loc["b", "down_frac"])


def test_eviction_exposure_amplification():
    led = _ledger()
    led = led[(led.meta_cell == "c1") & (led.meta_candidate_key == "pp5")].copy()
    # one run with 2 replica losses (3 victims), others none
    eps = pd.DataFrame([dict(run_id="c1-pp5-0", cause="provider", n_victims=1),
                        dict(run_id="c1-pp5-0", cause="provider", n_victims=2),
                        dict(run_id="c1-pp5-1", cause="drain", n_victims=0)])
    ex = X.eviction_exposure(led, eps).iloc[0]
    assert ex["inst_loss_rate"] == pytest.approx(40 / 40)           # 4 runs x 10 losses / 4 x 10 inst-days
    assert ex["replica_loss_rate"] == pytest.approx(2 / (4 * 2))    # 2 losses / (4 runs x 2 replicas x 1 day)
    assert ex["amplification"] == pytest.approx(0.25)
    assert ex["victims_per_loss"] == pytest.approx(1.5)
    assert X.independent_replica_survival(5, 0.1) == pytest.approx(0.9 ** 5)


def test_latency_table():
    req = pd.DataFrame({"cand": ["a"] * 4 + ["b"] * 2, "counted": [True, True, True, False, True, True],
                        "status": ["completed"] * 5 + ["timed_out"], "ttft_s": [1.0, 2.0, 3.0, 99.0, 5.0, np.nan],
                        "tpot_s": [0.1, 0.2, 0.3, 9.0, 0.5, np.nan]})
    lt = X.latency_table(req, ["cand"]).set_index("cand")
    assert lt.loc["a", "n"] == 3 and lt.loc["a", "ttft_p50_s"] == 2.0 and lt.loc["b", "n"] == 1
    assert lt.loc["a", "tpot_p99_s"] == pytest.approx(np.quantile([0.1, 0.2, 0.3], 0.99))


def test_runner_label_reads_the_async_mode_from_the_manifest():
    bare = {"roles": {"aggregated": {"pp": {"stage_layers": [16] * 5}}}}
    split = {"mode": "per_stage", "stage_layers": [16] * 5, "extras_s": [0] * 5}
    asy = _manifest({"model": "per-stage (AISim layers + embedding/lm_head)", "runner_mode": "async_v2",
                     "async_stop": "eos", "runner": "async V2, Q = P + 1 = 6 (...)", "stage_split": split})
    assert X.manifest_runner(asy, "aggregated") == "async V2 Q=P+1, stop=eos"
    assert X.timing_label(bare, asy) == "vLLM 0.32-class, async V2 Q=P+1, stop=eos, per-stage split"
    syn = _manifest({"model": "per-stage", "runner": "sync V1, Q = P (...)", "stage_split": split})
    assert X.manifest_runner(syn, "aggregated") == X.PP_RUNNER_DEFAULT
    cfg = dict(bare, engine={"scheduler": {"pipeline": {"runner": "async_v2", "async_stop": "max_tokens"}}})
    assert X.timing_label(cfg) == "vLLM 0.32-class, async V2 Q=P+1, stop=max_tokens, equal-stage split"
