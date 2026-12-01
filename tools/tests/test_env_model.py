import math

import numpy as np
import pytest

from tools.env.generator import generate_pool_events, rng_for, sample_events, simulate_bin_counts
from tools.env.model import (Model, Severity, Shape, bins_from_counts, loglik, run_length)
from tools.env import stats
from tools.env.fit_regime import Dataset, Problem, fit_mle
from tools.common.keyhash import key_hash


def mk(h=5.0, pi_T=0.2, kappa=10.0, tau=4 * 3600.0, m=0.4, c=2.0):
    s = Severity(m, c)
    return Model(h, Shape(pi_T, kappa, tau, s, s))


def test_emission_rows_sum_to_one():
    E = mk().emission_table(4, 300.0)
    for r in (0, 1):
        for m in range(5):
            assert sum(E[r][m]) == pytest.approx(1.0, abs=1e-12)
            assert all(p >= 0 for p in E[r][m])


def test_emission_matches_monte_carlo():
    model = mk(h=200.0)  # large rate so multi-event bins are common
    E = model.emission_table(4, 300.0)
    lam = model.lambdas_per_s()
    rng = np.random.default_rng(1)
    for r in (0, 1):
        sev = model.severity(r)
        n = rng.poisson(lam[r] * 300.0, size=200_000)
        d = np.zeros_like(n)
        alive = np.full_like(n, 4)
        for k in range(n.max()):
            act = n > k
            f = rng.beta(sev.a, sev.b, size=act.sum())
            hit = rng.binomial(alive[act], f)
            alive[act] -= hit
            d[act] += hit
        emp = np.bincount(d, minlength=5) / len(d)
        assert np.allclose(emp, E[r][4], atol=4e-3)


def test_hazard_matches_target():
    for h in (0.01, 1.4, 30.0):
        assert mk(h=h).stationary_hazard_per_day() == pytest.approx(h, rel=1e-12)


def test_cluster_rates_sum_to_hazard():
    m = mk(h=3.0)
    rk = m.cluster_rates_per_day(16)
    assert sum(k * r for k, r in enumerate(rk)) / 16 == pytest.approx(3.0, rel=1e-9)


def test_runlength_loglik_equals_plain():
    counts = [4, 4, 4, 3, 3, 0, 0, 0, 4, 4, 4, 4, 2, 2, 4, 4, 4, 4, 4, 1]
    bins = bins_from_counts(counts)
    model = mk(h=30.0)
    ll_rl = loglik(model, run_length(bins))
    ll_plain = loglik(model, [(m if m else 0, d if m else 0, 1) for m, d in bins])
    assert ll_rl == pytest.approx(ll_plain, rel=1e-10)


def test_loglik_single_regime_closed_form():
    # kappa ~ 1: bins are iid -> sum of log emissions
    model = mk(kappa=1.0 + 1e-12)
    counts = [4, 3, 3, 1, 4, 4, 2]
    bins = bins_from_counts(counts)
    E = model.emission_table(4, 300.0)
    ref = sum(math.log(E[0][m][d]) for m, d in bins if m > 0)
    assert loglik(model, run_length(bins)) == pytest.approx(ref, rel=1e-9)


def test_generator_hazard_and_ids():
    model = mk(h=2.0)
    rng = rng_for(3, "p|z|spot")
    t, f, r = sample_events(model, 3000 * 86400.0, rng)
    h_emp = f.sum() / 3000.0
    assert h_emp == pytest.approx(2.0, rel=0.08)
    # share of events in T = pi_T kappa / (pi_C + pi_T kappa)
    assert r.mean() == pytest.approx(0.2 * 10 / (0.8 + 0.2 * 10), abs=0.05)
    rows = generate_pool_events(model, ["a|z|spot"], 10 * 86400.0, seed=5)
    assert rows[0]["event_id"] in {key_hash(5, ["ev", "a|z|spot", n]) for n in range(len(rows))}
    rows2 = generate_pool_events(model, ["a|z|spot"], 10 * 86400.0, seed=5)
    assert rows == rows2


def test_reference_stats_model_vs_analytic():
    model = mk(h=5.0)
    s = stats.model_reference_stats(model, 16, 1500.0, seed=2)
    assert s["hazard_per_instance_day"] == pytest.approx(5.0, rel=0.1)
    assert 0.0 <= s["B"] <= 1.0
    assert s["fano"] > 1.0  # regime switching + compound -> overdispersed


def test_burstiness_simple():
    assert stats.burstiness_B(np.array([0.0, 100.0, 1000.0])) == pytest.approx(2 / 3)
    assert stats.burstiness_B(np.array([0.0, 0.0])) == 1.0


def test_fit_recovers_hazard_on_synthetic():
    model = mk(h=8.0, pi_T=0.15, kappa=15.0, tau=3 * 3600.0, m=0.4, c=2.0)
    rng = np.random.default_rng(11)
    n_bins = 20 * 288
    d = simulate_bin_counts(model, [4] * n_bins, 300.0, rng)
    # rebuild a count series with instant relaunch (m=4 every bin start)
    ds = Dataset("syn", [4] + [4] * n_bins)
    ds.bins = [(4, int(x)) for x in d]
    ds.runs = run_length(ds.bins)
    prob = Problem([ds])
    x, ll = fit_mle(prob)
    nat = prob.to_natural(x)
    emp = d.sum() / (4 * n_bins * 300 / 86400)
    assert nat["h"] == pytest.approx(emp, rel=0.25)


def test_fleet_loss_sampler_matches_analytic_cluster_rates():
    from tools.env.generator import sample_fleet_losses
    model = mk(h=3.0, m=0.2, c=1.0)
    t, v = sample_fleet_losses(model, 16, 4000 * 86400.0, np.random.default_rng(4))
    rk = model.cluster_rates_per_day(16)
    assert v.sum() / (16 * 4000) == pytest.approx(3.0, rel=0.06)
    emp1 = (v == 1).sum() / 4000
    assert emp1 == pytest.approx(rk[1], rel=0.08)


def test_bin_sampler_matches_emission():
    from tools.env.generator import simulate_bins_emission
    model = mk(h=30.0, kappa=1.0 + 1e-9)  # single regime: bins iid
    d = simulate_bins_emission(model, np.full(100_000, 4), 300.0, np.random.default_rng(5))
    E = model.emission_table(4, 300.0)[0][4]
    assert np.allclose(np.bincount(d, minlength=5) / len(d), E, atol=3e-3)


def test_m0_modes():
    counts = [4, 3, 0, 0, 0, 2, 4, 4]
    ex = Dataset("x", counts, m0_mode="excise")
    ev = Dataset("x", counts, m0_mode="evolve")
    assert all(m > 0 for m, _ in ex.fit_bins) and len(ex.fit_bins) == 4
    assert len(ev.fit_bins) == 7
    model = mk(kappa=1.0 + 1e-12)  # iid bins -> identical likelihoods
    assert loglik(model, ex.runs) == pytest.approx(loglik(model, ev.runs), rel=1e-9)


def test_relaunch_protocol_and_dynamic_sim():
    from tools.env.predictive_check import relaunch_protocol, simulate_dynamic
    ds = Dataset("x", [4, 3, 4, 2, 0, 0, 1, 4, 4])
    pr = relaunch_protocol(ds)
    # bins with m_prev>0: (4,3):miss1 inc0, (3,4):miss1 inc1, (4,2):miss2 inc0, (2,0):miss4 inc0,
    # (1,4):miss3 inc3, (4,4):0 -> q = 4/11
    assert pr["q"] == pytest.approx(4 / 11)
    assert pr["restart_pmf"][1] == 1.0
    sims = simulate_dynamic(mk(h=5.0), 500, 4, pr, 3, np.random.default_rng(0))
    assert len(sims) == 3 and all(s["exposed_bins"] == 500 for s in sims)
