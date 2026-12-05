"""Estimator math on synthetic ledgers with known answers."""
import json
import math
import sys

import numpy as np
import pandas as pd
import pytest

from analysis import estimators as E
from analysis import hist as H
from analysis.stats import (
    bootstrap,
    cvar,
    pareto_front,
    ratio_ci_bootstrap,
    ratio_ci_delta,
    ratio_of_sums,
)

SLO = "L"


def test_ratio_of_sums_not_mean_of_ratios():
    cost, n = [10.0, 90.0], [10, 30]
    assert ratio_of_sums(cost, n) == pytest.approx(2.5)
    assert np.mean(np.divide(cost, n)) == pytest.approx(2.0)  # what it must not be
    assert math.isnan(ratio_of_sums([1.0], [0]))


def _coverage(make_ci, true, trials=300, n=15, seed=0):
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(trials):
        y = rng.poisson(1000, n).astype(float)
        x = true * y + rng.normal(0, 40, n)
        e = make_ci(x, y)
        hits += e.lo <= true <= e.hi
    return hits / trials


def test_delta_ci_coverage_sanity():
    cov = _coverage(lambda x, y: ratio_ci_delta(x, y), 2.0)
    assert 0.88 <= cov <= 0.99


def test_bootstrap_ci_coverage_sanity():
    cov = _coverage(lambda x, y: ratio_ci_bootstrap(x, y, resamples=400, seed=1, method="percentile"), 2.0, trials=150)
    assert 0.80 <= cov <= 0.995


def test_bca_used_below_20_reps():
    e = bootstrap(lambda i: float(np.mean(np.arange(10.0)[i])), 10, resamples=500, seed=0)
    assert e.method == "bootstrap-bca" and e.lo < 4.5 < e.hi
    e = bootstrap(lambda i: float(np.mean(np.arange(30.0)[i])), 30, resamples=500, seed=0)
    assert e.method == "bootstrap-percentile"


def test_cvar_exact():
    v = list(range(1, 11))  # 1..10
    assert cvar(v, 0.9) == pytest.approx(10.0)
    assert cvar(v, 0.8) == pytest.approx(9.5)
    assert cvar(v, 0.75) == pytest.approx((10 + 9 + 0.5 * 8) / 2.5)  # fractional boundary atom
    assert cvar([5.0] * 7, 0.9) == pytest.approx(5.0)


def test_pareto_front():
    pts = np.array([[1, 5, 0.9], [2, 1, 0.9], [2, 5, 0.9], [3, 3, 0.99], [1, 5, 0.8], [np.nan, 1, 1]])
    m = pareto_front(pts, ["min", "min", "max"])
    assert m.tolist() == [True, True, False, True, False, False]


# ------------------------------------------------------------------ synthetic ledgers
def _row(cand, rep, mode, cost, n_slo, n_counted, cell, ff_cell=None, split=None, n_sel=10, daily=None, ttft=0.5, **kw):
    r = {
        "status": "ok", "mode": mode, "rep": rep, "split": split or ("selection" if rep < n_sel else "heldout"),
        "meta_candidate_key": cand, "meta_cell": cell, "meta_ff_cell": ff_cell, "cost": cost,
        f"n_slo__{SLO}": n_slo, "n_counted": n_counted, "completed_tokens": n_counted * 100,
        "offered_tokens": n_counted * 100, "provider_losses": 40.0, "meta_regime_cycles": 25.0,
        "bill_refunded": 0.0, "completed_units": n_counted, "t_warm_s": 0.0, "t_end_s": 86400.0,
        "daily": json.dumps(daily or [{"day": 0, "partial": False, "cost": cost, "n_slo": {SLO: n_slo}}]),
    }
    for m in ("ttft", "tpot", "max_gap", "e2e"):
        r[f"hist_{m}"] = json.dumps(H.from_samples([ttft] * 10))
    r.update(kw)
    return r


def _ledger(ff_costs, fail_costs, n_sel=10, n_ho=10, noise=0.0, seed=0, n=1000):
    """ff_costs/fail_costs: {cand: cost per rep}; n SLO units per rep, all counted satisfied."""
    rng = np.random.default_rng(seed)
    rows = []
    for rep in range(n_sel + n_ho):
        for c, base in ff_costs.items():
            rows.append(_row(c, rep, "failure_free", base * (1 + noise * rng.normal()), n, n, "FF", n_sel=n_sel))
        for c, base in fail_costs.items():
            rows.append(_row(c, rep, "long_horizon", base * (1 + noise * rng.normal()), n, n, "E", "FF", n_sel=n_sel))
    return pd.DataFrame(rows)


def test_regret_sign_and_choices():
    # Failure-free: a is cheaper; under failures b is cheaper → c_A = a, c_F = b, regret > 0.
    df = _ledger({"a": 100.0, "b": 110.0}, {"a": 150.0, "b": 120.0}, noise=0.01)
    r = E.regret(df, "E", SLO, 0.9, resamples=500)
    assert (r.c_A, r.c_F) == ("a", "b")
    assert r.regret.value == pytest.approx(0.03, rel=0.05)
    assert r.regret.lo > 0 and r.n_heldout == 10 and r.regret.method == "bootstrap-bca"
    assert r.p_differ > 0.9
    # Same choice → zero regret exactly.
    df = _ledger({"a": 100.0, "b": 110.0}, {"a": 120.0, "b": 150.0}, noise=0.01)
    r = E.regret(df, "E", SLO, 0.9, resamples=200)
    assert r.c_A == r.c_F == "a" and r.regret.value == 0.0


def test_regret_respects_qmin():
    df = _ledger({"a": 100.0, "b": 110.0}, {"a": 150.0, "b": 120.0})
    # a is cheapest failure-free but violates q_min there → c_A = b = c_F, regret 0.
    df.loc[(df.meta_candidate_key == "a") & (df["mode"] == "failure_free"), f"n_slo__{SLO}"] = 500
    r = E.regret(df, "E", SLO, 0.9, resamples=200)
    assert r.c_A == "b" and r.c_F == "b" and r.regret.value == 0.0


def test_regret_can_be_negative():
    # Selection replications prefer b under failures, held-out ones prefer a (= c_A).
    df = _ledger({"a": 90.0, "b": 100.0}, {"a": 120.0, "b": 150.0})
    sel = (df.meta_candidate_key == "b") & (df["mode"] == "long_horizon") & (df.split == "selection")
    df.loc[sel, "cost"] = 100.0
    r = E.regret(df, "E", SLO, 0.9, resamples=200)
    assert (r.c_A, r.c_F) == ("a", "b")
    assert r.regret.value == pytest.approx(-0.03) and r.regret.hi <= 0


def test_long_horizon_table_flags():
    df = _ledger({}, {"a": 100.0}, noise=0.01)
    t = E.long_horizon_table(df, SLO, resamples=200)
    row = t.iloc[0]
    assert row.J == pytest.approx(0.1, rel=0.02) and row.flag_losses_ok and row.flag_cycles_ok and row.flag_ci_ok
    assert row.usable and row.n_reps == 10


def test_first_order_known_answer():
    ff = pd.DataFrame([_row("a", r, "failure_free", 100.0, 1000, 1000, "FF") for r in range(4)])
    pairs = []
    for j in range(6):
        for k, dc, dn in ((1, 2.0, -10), (2, 5.0, -30)):
            pid = f"{k}-{j}"
            pairs.append(dict(pair_id=pid, arm="base", k=k, cost=50.0, **{f"n_slo__{SLO}": 500}))
            pairs.append(dict(pair_id=pid, arm="event", k=k, cost=50.0 + dc, **{f"n_slo__{SLO}": 500 + dn}))
    pairs = pd.DataFrame(pairs)
    r_k = {1: 1e-4, 2: 2e-5, 3: 1e-6}
    T = 86400.0
    fo = E.first_order(ff, pairs, r_k, SLO, resamples=100)
    C = 100 + T * (1e-4 * 2 + 2e-5 * 5)
    N = 1000 + T * (1e-4 * -10 + 2e-5 * -30)
    assert fo.C == pytest.approx(C) and fo.N == pytest.approx(N) and fo.J.value == pytest.approx(C / N)
    assert fo.tail_rate_uncovered == pytest.approx(1e-6) and fo.label == "first-order"


def _fo_ledger(dc_by_cand, ff_cost_by_cand, n_reps=4, n_pairs=6):
    rows = []
    for c, base in ff_cost_by_cand.items():
        for r in range(n_reps):
            rows.append(_row(c, r, "failure_free", base, 1000, 1000, "FF",
                             split="selection" if r < n_reps // 2 else "heldout"))
        for j in range(n_pairs):
            split = "selection" if j < n_pairs // 2 else "heldout"
            for arm, cost, n in (("base", 50.0, 500), ("event", 50.0 + dc_by_cand[c], 490)):
                rows.append(_row(c, j, "event_conditioned", cost, n, 500, "EC", split=split, pair_id=f"{c}-1-{j}",
                                 arm=arm, k=1, t0_index=j))
    return pd.DataFrame(rows)


def test_first_order_regret():
    # Failure-free a is cheaper (100 vs 110); each k=1 event costs a +40 and b +1; at r_1 T = 1
    # event per window: J_a = 140/990, J_b = 111/990 → c_A = a, c_F = b, regret = 29/990.
    df = _fo_ledger({"a": 40.0, "b": 1.0}, {"a": 100.0, "b": 110.0})
    cell = {"key": "E", "ff_cell": "FF", "ec_cell": "EC"}
    r = E.first_order_regret(df, cell, lambda c, cl: {1: 1.0 / 86400.0}, SLO, 0.9, resamples=200)
    assert r.c_A == "a" and r.c_F == "b" and r.estimator == "first-order"
    assert r.regret.value == pytest.approx(29.0 / 990.0)
    assert r.p_differ == pytest.approx(1.0) and not r.cA_violates_qmin
    # Low hazard: the failure-free choice stands, zero regret.
    r = E.first_order_regret(df, cell, lambda c, cl: {1: 1e-3 / 86400.0}, SLO, 0.9, resamples=50)
    assert r.c_A == r.c_F == "a" and r.regret.value == 0.0


def test_spot_free_candidates_use_failure_free_rows():
    # "od" (all on-demand) has failure-free rows only; a has k=1 pairs costing +40 per event.
    df = _fo_ledger({"a": 40.0}, {"a": 100.0})
    od = [_row("od", r, "failure_free", 120.0, 1000, 1000, "FF", split="selection" if r < 2 else "heldout",
               aggregated_spot_fraction=0.0, aggregated_standby=0) for r in range(4)]
    df["aggregated_spot_fraction"], df["aggregated_standby"] = 1.0, 0
    df = pd.concat([df, pd.DataFrame(od)], ignore_index=True)
    assert set(df.loc[E.spot_free_mask(df), "meta_candidate_key"]) == {"od"}
    cell = {"key": "E", "ff_cell": "FF", "ec_cell": "EC"}
    rk = lambda c, cl: {1: 2.0 / 86400.0} if c == "a" else None  # no refstats for "od"
    fo = E.first_order_table(df, [cell], rk, SLO).set_index("meta_candidate_key")
    assert fo.loc["od", "J"] == pytest.approx(0.12) and fo.loc["a", "J"] == pytest.approx(180.0 / 980.0)
    r = E.first_order_regret(df, cell, rk, SLO, 0.9, resamples=50)
    assert r.c_A == "a" and r.c_F == "od" and r.regret.value == pytest.approx(180.0 / 980.0 - 0.12)
    # Long-horizon: failure-free rows of spot-free candidates stand in for the missing runs.
    lh = pd.DataFrame([_row("a", r, "long_horizon", 150.0, 1000, 1000, "LH", "FF", n_sel=2) for r in range(4)])
    lh["aggregated_spot_fraction"], lh["aggregated_standby"] = 1.0, 0
    full = E.with_spot_free(pd.concat([df, lh], ignore_index=True))
    sub = full[(full["mode"] == "long_horizon") & (full["meta_candidate_key"] == "od")]
    assert len(sub) == 4 and (sub["meta_cell"] == "LH").all() and sub["spot_free_substitute"].all()
    reg = E.regret(full, "LH", SLO, 0.9, resamples=50)
    assert reg.c_F == "od"


FAKE_REFSTATS = r'''
import json, sys
a = sys.argv[1:]
toml, h, d, out = a[0], float(a[a.index("--horizon-s") + 1]), float(a[a.index("--replace-delay-s") + 1]), a[a.index("--out") + 1]
open(__file__ + ".log", "a").write(toml + "\n")
if "FAIL" in open(toml).read():
    sys.stderr.write("boom\n"); sys.exit(2)
json.dump({"schema": "refstats.v1", "run_config_hash": "0123456789abcdef", "horizon_s": h, "replace_delay_s": d,
           "fleet": [{"pool": "p5.48xlarge|us-east-1a|spot", "key_ns": 0, "slot": 0}],
           "r_k_per_s": {"1": 1e-4, "2": 2e-5}, "age_at_kill_s": [10.0, 5000.0, 20.0],
           "realized_h_per_instance_day": {"p5.48xlarge|us-east-1a|spot": 3.0}}, open(out, "w"))
'''


def fake_refstats_bin(dir_) -> "Path":
    from pathlib import Path

    p = Path(dir_) / "spotlab-refstats"
    p.write_text(f"#!{sys.executable}\n" + FAKE_REFSTATS)
    p.chmod(0o755)
    return p


def test_run_reference_stats_fake_bin(tmp_path):
    exe = fake_refstats_bin(tmp_path)
    run = tmp_path / "run.toml"
    run.write_text('schema = "run.v2"\n')
    d = E.run_reference_stats(run, 86400.0, 300.0, tmp_path / "s.json", bin=exe)
    assert d["r_k"] == {1: 1e-4, 2: 2e-5} and d["schema"] == "refstats.v1" and d["replace_delay_s"] == 300.0
    assert E.load_reference_stats(tmp_path / "s.json")["age_at_kill_s"] == [10.0, 5000.0, 20.0]
    run.write_text("FAIL\n")
    with pytest.raises(E.RefStatsError, match="exit 2: boom"):
        E.run_reference_stats(run, 1.0, 1.0, tmp_path / "t.json", bin=exe)
    with pytest.raises(E.RefStatsError, match="spotlab-refstats <run.toml>"):
        E.run_reference_stats(run, 1.0, 1.0, tmp_path / "t.json", bin=tmp_path / "missing")


def test_default_refstats_bin(monkeypatch):
    monkeypatch.setenv("SPOTLAB_REFSTATS", "/x/y")
    assert str(E.default_refstats_bin()) == "/x/y"
    monkeypatch.delenv("SPOTLAB_REFSTATS")
    assert E.default_refstats_bin().parts[-2:] == ("bin", "spotlab-refstats")


def test_cvar90_daily_blocks_and_pareto_table():
    rows = []
    for rep in range(10, 20):
        daily = [{"day": d, "partial": d == 3, "cost": 100.0 + 10 * d, "n_slo": {SLO: 100}} for d in range(4)]
        rows.append(_row("a", rep, "long_horizon", 400.0, 400, 400, "E", "FF", daily=daily, ttft=0.2))
        rows.append(_row("b", rep, "long_horizon", 300.0, 380, 400, "E", "FF", daily=daily, ttft=2.0))
        rows.append(_row("c", rep, "long_horizon", 500.0, 380, 400, "E", "FF", daily=daily, ttft=3.0))
    df = pd.DataFrame(rows)
    est = E.cvar90(df[df.meta_candidate_key == "a"], SLO, resamples=100)
    assert est.value == pytest.approx(1.2)  # worst full day (day 2) = 120/100; partial day 3 excluded
    t = E.pareto(E.pooled_table(df, "E", SLO), "ttft_p99")
    assert dict(zip(t.meta_candidate_key, t.pareto)) == {"a": True, "b": True, "c": False}


def test_robustness_table():
    base = _ledger({"a": 100.0, "b": 110.0}, {"a": 150.0, "b": 120.0}, noise=0.0)
    alt = _ledger({}, {"a": 160.0, "b": 125.0})
    alt["meta_cell"] = "E_alt"
    flip = _ledger({}, {"a": 110.0, "b": 125.0})
    flip["meta_cell"] = "E_flip"
    df = pd.concat([base, alt, flip], ignore_index=True)
    fail = df["mode"] == "long_horizon"
    df.loc[fail, "meta_headline_cell"] = "E"
    df.loc[fail, "meta_robustness_alt"] = df.loc[fail, "meta_cell"].map({"E": "", "E_alt": "victim=count", "E_flip": "notice_lead_s=0"})
    t = E.robustness_table(df, SLO, 0.9, resamples=100)
    assert len(t) == 3 and not t.robust.any()
    assert t.set_index("alternative").loc["victim=count", "decision_agrees"]
    assert not t.set_index("alternative").loc["notice_lead_s=0", "decision_agrees"]


def test_robustness_without_alternatives_is_insufficient():
    """A headline cell with no alternative runs must not report robust = True (vacuous "all")."""
    df = _ledger({"a": 100.0, "b": 110.0}, {"a": 150.0, "b": 120.0}, noise=0.0)
    fail = df["mode"] == "long_horizon"
    df.loc[fail, "meta_headline_cell"] = "E"
    df.loc[fail, "meta_robustness_alt"] = ""
    t = E.robustness_table(df, SLO, 0.9, resamples=100)
    assert len(t) == 1 and t.robust.iloc[0] is None and t.status.iloc[0] == "insufficient"
    assert "no robustness alternatives" in t.note.iloc[0]


def _robust_df(alt_attains=True, base_attains=True):
    base = _ledger({"a": 100.0, "b": 110.0}, {"a": 150.0, "b": 120.0}, noise=0.0)
    alt = _ledger({}, {"a": 160.0, "b": 125.0})
    alt["meta_cell"] = "E_alt"
    df = pd.concat([base, alt], ignore_index=True)
    fail = df["mode"] == "long_horizon"
    # No candidate meets q_min there: c_F (and the regret) are not estimable.
    if not alt_attains:
        df.loc[df["meta_cell"] == "E_alt", f"n_slo__{SLO}"] = 0
    if not base_attains:
        df.loc[fail, f"n_slo__{SLO}"] = 0
    df.loc[fail, "meta_headline_cell"] = "E"
    df.loc[fail, "meta_robustness_alt"] = df.loc[fail, "meta_cell"].map({"E": "", "E_alt": "victim=count"})
    return df


def test_robustness_alternative_not_estimable_is_insufficient():
    t = E.robustness_table(_robust_df(alt_attains=False), SLO, 0.9, resamples=100).set_index("alternative")
    alt = t.loc["victim=count"]
    assert pd.isna(alt["c_F"])
    # None == None must not count as agreement.
    assert pd.isna(alt["decision_agrees"]) and pd.isna(alt["sign_agrees"])
    assert t.loc["(baseline)", "decision_agrees"] == True  # noqa: E712
    assert (t.status == "insufficient").all() and t.robust.isna().all()
    assert "regret not estimable for: victim=count" in alt["note"]


def test_robustness_baseline_not_estimable_is_insufficient():
    t = E.robustness_table(_robust_df(alt_attains=False, base_attains=False), SLO, 0.9,
                           resamples=100).set_index("alternative")
    for a in ("(baseline)", "victim=count"):
        assert pd.isna(t.loc[a, "c_F"])
        assert pd.isna(t.loc[a, "decision_agrees"]) and pd.isna(t.loc[a, "sign_agrees"])
    assert (t.status == "insufficient").all() and "baseline regret not estimable" in t.loc["(baseline)", "note"]


def test_robustness_alternative_reuses_baseline_failure_free():
    """Finding 4: alternative cells have no failure-free runs of their own (their meta_ff_cell
    has none); c_A must come from the baseline's failure-free cell."""
    base = _ledger({"a": 100.0, "b": 110.0}, {"a": 150.0, "b": 120.0})
    alt = _ledger({}, {"a": 160.0, "b": 125.0})
    alt["meta_cell"] = "E_alt"
    alt["meta_ff_cell"] = "FF_alt"  # the planner's alt ff key: no runs exist there
    df = pd.concat([base, alt], ignore_index=True)
    fail = df["mode"] == "long_horizon"
    df.loc[fail, "meta_headline_cell"] = "E"
    df.loc[fail, "meta_robustness_alt"] = df.loc[fail, "meta_cell"].map({"E": "", "E_alt": "victim=count"})
    assert E.regret(df, "E_alt", SLO, 0.9, resamples=50).c_A is None  # the bug without ff_cells
    t = E.robustness_table(df, SLO, 0.9, resamples=100).set_index("alternative")
    assert t.loc["victim=count", "c_A"] == "a" and t.loc["victim=count", "c_F"] == "b"
    assert t.loc["victim=count", "regret"] > 0 and t.robust.all() and (t.status == "ok").all()


def test_incomplete_candidate_excluded_and_flagged():
    """Finding 5: b is cheapest under failures on its surviving reps, but one selection rep
    errored; it must not be c_F (no ratio over survivors) and is flagged."""
    df = _ledger({"a": 100.0, "b": 110.0, "c": 105.0}, {"a": 150.0, "b": 100.0, "c": 140.0})
    bad = (df.meta_candidate_key == "b") & (df["mode"] == "long_horizon") & (df.rep == 3)
    df.loc[bad, "status"] = "error"
    r = E.regret(df, "E", SLO, 0.9, resamples=100)
    assert r.c_F == "c" and r.c_A == "a"
    assert "b" in r.incomplete_reps and "error" in r.incomplete_reps["b"]
    assert "b:" in r.as_dict()["incomplete_reps"]
    # A missing (never-run) replication counts as incomplete too.
    df2 = df[~bad]
    assert "missing" in E.regret(df2, "E", SLO, 0.9, resamples=50).incomplete_reps["b"]
    # The bootstrap argmin never sums over survivors.
    lh = df2[df2["mode"] == "long_horizon"]
    cands, M = E._matrix(E._per_rep(lh, SLO, "meta_candidate_key"), SLO, list(range(10)))
    assert E._argmin_matrix(cands, M, np.arange(10), 0.9) == "c"


def test_first_order_uncovered_tail_is_flagged():
    """Finding 6: uncovered r_k mass above the threshold is flagged (no direction: results audit)."""
    ff = pd.DataFrame([_row("a", r, "failure_free", 100.0, 1000, 1000, "FF") for r in range(4)])
    pairs = []
    for j in range(4):
        pairs.append(dict(pair_id=j, arm="base", k=1, cost=50.0, **{f"n_slo__{SLO}": 500}))
        pairs.append(dict(pair_id=j, arm="event", k=1, cost=52.0, **{f"n_slo__{SLO}": 490}))
    pairs = pd.DataFrame(pairs)
    fo = E.first_order(ff, pairs, {1: 9e-5, 2: 1e-5}, SLO, resamples=20)
    assert fo.tail_share_uncovered == pytest.approx(0.1) and fo.uncovered
    fo = E.first_order(ff, pairs, {1: 1e-4, 2: 5e-7}, SLO, resamples=20)
    assert fo.tail_share_uncovered < 0.01 and not fo.uncovered
    fo = E.first_order(ff, pairs, {1: 9e-5, 2: 1e-5}, SLO, resamples=20, uncovered_threshold=0.2)
    assert not fo.uncovered
    ec = pairs.assign(status="ok", mode="event_conditioned", split="selection", meta_cell="EC", meta_candidate_key="a")
    df = pd.concat([ff, ec], ignore_index=True)
    t = E.first_order_table(df, [{"key": "E", "ff_cell": "FF", "ec_cell": "EC"}],
                            lambda c, cell: {1: 9e-5, 2: 1e-5}, SLO, split="selection", resamples=20)
    assert t.iloc[0].J_bound == "uncovered_mass" and t.iloc[0].flag_uncovered_tail


def test_oracle_policies_are_never_selected_or_on_a_front():
    """Review M3: ``oracle_*`` candidates are a reference only: excluded from c_A / c_F, from the
    Pareto front (and cannot dominate), and marked in envelopes."""
    from analysis import pareto as P
    from analysis.oracle import is_oracle_policy, oracle_mask

    df = _ledger({"a": 100.0, "b": 110.0, "o": 50.0}, {"a": 150.0, "b": 120.0, "o": 60.0}, noise=0.01)
    df["policy"] = np.where(df.meta_candidate_key == "o", "oracle_admission", "drain")
    r = E.regret(df, "E", SLO, 0.9, resamples=200)
    assert (r.c_A, r.c_F) == ("a", "b"), "the cheaper oracle is never chosen"
    assert "o" not in r.incomplete_reps and any("oracle" in n for n in r.notes)
    t = E.pareto(E.pooled_table(df, "E", SLO), "ttft_p99")
    got = dict(zip(t.meta_candidate_key, zip(t.pareto, t.oracle)))
    assert got["o"] == (False, True)
    assert got["b"][0], "the oracle does not dominate the real front"
    f = P.front(t.drop(columns=["pareto", "oracle"]), {"J": "min", "Q": "max"}, {"Q": (">=", 0.9)})
    assert not f.loc[f.meta_candidate_key == "o", "pareto"].any() and f.loc[f.meta_candidate_key == "b", "pareto"].all()
    env = E.f1_envelope(df.assign(aggregated_spot_fraction=1.0), SLO, 0.9)
    assert set(env.loc[env.oracle, "policy_label"]) == {"oracle_admission"}
    assert is_oracle_policy("oracle_admission (oracle ref.)") and not is_oracle_policy("drain")
    assert oracle_mask(pd.DataFrame({"x": [1]})).tolist() == [False]


def test_oracle_policy_label_in_figures():
    from analysis.figures.context import policy_short

    assert policy_short("drain") == "Drain"
    assert policy_short("oracle_admission") == "oracle_admission (oracle ref.)"


def test_oracle_rows_stay_off_pooled_fronts_and_the_all_on_demand_line():
    """Round-2 review M5/m6: per-candidate pooled rows keep the policy, so F2 panel (f)'s
    front_family never puts an oracle on a front; the all-on-demand envelope never picks a
    spot-free oracle row."""
    from analysis import pareto as P

    df = _ledger({"a": 100.0, "b": 110.0, "o": 50.0}, {"a": 150.0, "b": 120.0, "o": 60.0}, noise=0.01)
    df["policy"] = np.where(df.meta_candidate_key == "o", "oracle_admission", "drain")
    lh = df[df["mode"] == "long_horizon"]
    pooled = P.pooled_rows(lh, "meta_candidate_key", latency=()).assign(ttft_p99=1.0)
    assert dict(zip(pooled.meta_candidate_key, pooled.policy))["o"] == "oracle_admission"
    f = P.front_family(pooled, [P.Requirement(SLO, 0.9, "ttft_p99")])
    got = dict(zip(f.meta_candidate_key, zip(f.pareto, f.oracle)))
    assert got["o"] == (False, True) and got["b"][0]
    env = E.f1_envelope(df.assign(aggregated_spot_fraction=0.0), SLO, 0.9)
    aod = env[env.policy_label == "all_on_demand"]
    assert len(aod) == 1 and aod.iloc[0].chosen == "a"
