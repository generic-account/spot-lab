"""Analytic burstiness B (tools.env.model.Model.burstiness_B) against simulated reference-fleet
losses (tools.env.generator + tools.env.stats.burstiness_B)."""
import numpy as np
import pytest

from tools.env import generator as G
from tools.env import stats as St
from tools.env.model import Model, Severity, Shape


def _model(h, kappa=50.0, pi_T=0.1, tau=1000.0, mean=0.02, conc=1.5):
    sev = Severity(mean, conc)
    return Model(h, Shape(pi_T, kappa, tau, sev, sev))


@pytest.mark.parametrize("h", [1.0, 10.0])
def test_burstiness_matches_simulation(h):
    m = _model(h)
    t, v = G.sample_fleet_losses(m, 16, 300 * 86400.0, np.random.default_rng(3))
    emp = St.stats_from_victims(t, v, 16, 300 * 86400.0)["B"]
    assert m.burstiness_B(16, 120.0) == pytest.approx(emp, abs=0.03)


def test_burstiness_monotone_and_bounded():
    bs = [_model(h).burstiness_B() for h in (0.01, 1.0, 10.0, 100.0)]
    assert all(0 < b < 1 for b in bs) and bs == sorted(bs)
    # less clustering (kappa → 1, tiny severity) → lower B
    assert _model(10.0, kappa=1.0, mean=0.001, conc=1000.0).burstiness_B() < _model(10.0).burstiness_B()
