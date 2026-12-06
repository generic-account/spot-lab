"""analysis/research/spothedge: statistics on synthetic series and a model-sim sanity check."""
from __future__ import annotations

import numpy as np
import pytest

from analysis.research.spothedge import stats as S
from analysis.research.spothedge.model_sim import SimConfig, simulate
from tools.env.model import Severity, Shape


def test_losses_and_follow_on_modes():
    m = np.array([4, 4, 2, 2, 1, 1, 4])
    assert S.losses(m).tolist() == [0, 0, 2, 0, 1, 0, 0]
    assert S.gains(m).tolist() == [0, 0, 0, 0, 0, 0, 3]
    # per lost instance: the two tick-2 losses have a same-tick partner, the tick-4 one has none
    assert S.follow_on(m, 0, "loss")["p"] == pytest.approx(2 / 3)
    assert S.follow_on(m, 0, "tick_multi")["p"] == pytest.approx(0.5)
    # later ticks only: tick 2 is followed by tick 4 within 2 ticks, not within 1
    assert S.follow_on(m, 1, "tick")["p"] == pytest.approx(0.0)
    assert S.follow_on(m, 2, "tick")["p"] == pytest.approx(0.5)
    # requiring others alive drops nothing here (m_{i-1} >= 2 at both loss ticks)
    assert S.follow_on(m, 0, "loss", require_others=True)["n"] == 3


def test_clusters_and_bursts():
    m = np.array([4, 3, 1, 1, 1, 4, 3, 4])
    assert S.clusters(m, gap_ticks=1) == [3, 1]
    b = S.burst_summary(m, 4)
    assert b["frac_losses_in_multi"] == pytest.approx(0.75)


def test_region_unavailability_and_region_of():
    assert S.region_of("us-east-1f") == "us-east-1"
    assert S.region_of("us-central1-a") == "us-central1"
    names = ["us-west-2a", "us-west-2c", "us-east-2b"]
    M = np.array([[0, 0, 1, 1], [0, 1, 0, 1], [0, 0, 0, 0]])
    r = {x["region"]: x for x in S.region_unavailability(names, M, 1)}
    assert r["us-west-2"]["all_empty"] == pytest.approx(0.25)
    assert r["us-west-2"]["all_empty_indep"] == pytest.approx(0.25)
    assert r["ALL"]["all_empty"] == pytest.approx(0.25)


def test_reconstruct_lifetimes_rules():
    # one launch at tick 1, a second at tick 2; one loss at tick 3
    m = np.array([0, 1, 2, 1])
    d, o = S.reconstruct_lifetimes(m, 100.0, "fifo")
    assert sorted(zip(d.tolist(), o.tolist())) == [(150.0, False), (200.0, True)]
    d, o = S.reconstruct_lifetimes(m, 100.0, "lifo")
    assert sorted(zip(d.tolist(), o.tolist())) == [(100.0, True), (250.0, False)]
    hz = S.hazard_by_age(np.array([100.0, 200.0]), np.array([True, False]),
                         edges=np.array([0, 150, np.inf]))
    assert hz[0]["deaths"] == 1 and hz[0]["exposure_days"] == pytest.approx(250 / 86400)


def test_mask_outage_and_spells():
    m = np.array([3, 3, 0, 0, 2, 2])
    assert S.mask_outage(m, 2, 4).tolist() == [3, 3, 3, 3, 2, 2]
    assert S.spells(m > 0, False, 10.0).tolist() == [20.0]


def test_cooccurrence_detects_coupling():
    rng = np.random.default_rng(0)
    T = 20000
    xa = rng.random(T) < 0.01
    xb = xa.copy()
    co = S.cooccurrence(xa, xb, 0, min_shift=1000, n_shift=50)
    assert co["p"] == 1.0 and co["lift"] > 20
    co0 = S.cooccurrence(xa, rng.random(T) < 0.01, 1, min_shift=1000, n_shift=50)
    assert 0.5 < co0["lift"] < 1.6


def test_model_sim_recovers_fully_exposed_hazard():
    shape = Shape(pi_T=0.1, kappa=50.0, tau_T_s=1200.0, sev_C=Severity(0.05, 2.0),
                  sev_T=Severity(0.05, 2.0))
    cfg = SimConfig(shape=shape, h=[10.0], n_slots=16, gap_s=300.0, n_ticks=200 * 288,
                    t1_samples_s=None, launch_delay_s=0.0, warmup_s=0.0)
    o = simulate(cfg, 3)
    kills = sum(1 for x in o["lifetimes"] if x[2])
    # instant relaunch: net counts hide every loss (the trace caveat in its extreme form)
    assert S.losses(o["M"][0]).sum() == 0
    # exact lifetimes miss only the first death of each of the 16 initial instances
    assert (kills + 16) / (16 * 200.0) == pytest.approx(10.0, rel=0.1)
