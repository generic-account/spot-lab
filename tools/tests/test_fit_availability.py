import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import lognorm

from tools.env import fit_availability as fit


REPO = Path(__file__).resolve().parents[2]
REFERENCE = REPO / "docs/design/availability_fit/results/t1fit.json"


def trace_root():
    candidates = [Path(os.environ.get("SPOTLAB_DATA_ROOT", REPO)),
                  Path("/home/agent/workspace/spot-lab")]
    for checkout in candidates:
        root = checkout / "data/raw/skypilot-repo"
        if (root / fit.PRIMARY).is_dir():
            return root
    pytest.skip("primary SkyPilot traces unavailable")


def test_guarded_extraction():
    assert fit.extract_spells([], 4) == []
    assert fit.extract_spells([1, 3, 2, 3], 4) == []
    # Ramp drop ignored, interior drop kept inside its spell, recovery to 3
    # closes it, then a depleted-start spell is censored at the final tick.
    assert fit.extract_spells([2, 1, 4, 3, 2, 2, 3, 2], 4) == [(3, False), (0, True)]
    assert fit.extract_spells([4, 2, 2, 1], 4) == [(2, True)]
    assert fit.extract_spells(np.array([4, 3, 4], dtype=np.uint64), 4) == [(1, False)]


@pytest.mark.parametrize("counts,target", [([1, np.nan], 4), ([[4]], 4),
                                          ([4, -1], 4), ([4, 1.5], 4), ([4], 0)])
def test_invalid_trace(counts, target):
    with pytest.raises(ValueError):
        fit.extract_spells(counts, target)


def test_pooled_reference_fit():
    pooled = json.loads(REFERENCE.read_text())["sets"]["pooled"]
    gap = 300
    spells = [(int(s / gap), False) for s in pooled["samples_s"]]
    spells += [(int(s / gap), True) for s in pooled["censored_s"]]
    mu, sigma = fit.fit_lognormal(spells, gap)
    assert (mu, sigma) == pytest.approx((pooled["mu"], pooled["sigma"]), abs=1e-4)
    assert np.median([k * gap for k, _ in spells]) == pooled["emp_median_s"] == 1800
    assert len(spells) == pooled["n"] == 224
    assert sum(censored for _, censored in spells) == pooled["censored"] == 2
    assert fit.fit_lognormal(spells + [(0, True)], gap) == (mu, sigma)
    with pytest.raises(ValueError, match="K >= 1"):
        fit.fit_lognormal([(0, False)], gap)


def test_cli_real_traces(monkeypatch, tmp_path):
    output = tmp_path / "env" / "params.json"
    monkeypatch.setattr("sys.argv", ["fit_availability.py", str(trace_root()), str(output),
                                    "--empirical-resamples", "20", "--lognormal-resamples", "3"])
    fit.main()
    params = json.loads(output.read_text())
    assert set(params) == {"schema", "source", "unit", "measured_from", "interpretation_assumption",
                           "defaults", "sets", "pool_map", "diagnostics", "caveats"}
    assert params["schema"] == "env.availability.v3"
    assert params["unit"] == "time_to_observed_net_recovery"
    assert params["defaults"]["duration"] == "empirical"
    assert params["pool_map"] == [{"match": "*|*|spot", "set": "pooled"}]
    assert set(params["sets"]) == {"pooled", "skypilot:us-east-1f", "skypilot:us-east-2a",
                                   "skypilot:us-west-2c"}
    reference = json.loads(REFERENCE.read_text())["sets"]["pooled"]
    pooled = params["sets"]["pooled"]
    assert set(pooled) == {"samples_s", "censored_s", "lognormal", "n"}
    for key in ("samples_s", "censored_s"):
        assert sorted(pooled[key]) == sorted(reference[key])
    assert pooled["n"] == 224
    assert pooled["lognormal"] == pytest.approx({k: reference[k] for k in ("mu", "sigma")}, abs=1e-4)
    diagnostics = params["diagnostics"]
    assert diagnostics["empirical_ci"]["pooled"]["median_s"][0] > 0
    assert diagnostics["lognormal_ci"]["method"] == "nonparametric bootstrap of the fitted parameters"
    assert diagnostics["corroboration"]["skypilot_1node_2023-04_v100"]["n"] == 202


def test_analytic_integral_and_tent_normalization():
    mu, sigma, gap = 7.4, 1.3, 300
    dist = lognorm(sigma, scale=math.exp(mu) / gap)
    for x in (0.5, 1, 5, 50):
        expected = quad(dist.cdf, 0, x, epsabs=1e-12)[0]
        assert np.exp(fit._log_integral(x, mu, sigma, gap)) == pytest.approx(expected, rel=1e-10)
    ticks = np.arange(10001)
    mass = np.exp(fit.log_tick_mass(ticks, mu, sigma, gap))
    remaining = np.exp(fit.log_tick_survival(ticks[-1], mu, sigma, gap))
    assert mass.sum() + remaining == pytest.approx(1, abs=1e-11)
    assert mass[1:].sum() + remaining == pytest.approx(
        np.exp(fit.log_tick_survival(0, mu, sigma, gap)), abs=1e-11)


def test_tail_cancellation():
    mu, sigma, gap, k = 7.4, 1.3, 300, 100000
    dist = lognorm(sigma, scale=math.exp(mu) / gap)
    mass = quad(lambda offset: (1 - abs(offset)) * dist.pdf(k + offset),
                -1, 1, points=[0], epsabs=1e-100)[0]
    survival = quad(lambda offset: dist.sf(k + offset), 0, 1, epsabs=1e-100)[0]
    assert np.exp(fit.log_tick_mass(k, mu, sigma, gap)) == pytest.approx(mass, rel=2e-4, abs=0)
    assert np.exp(fit.log_tick_survival(k, mu, sigma, gap)) == pytest.approx(survival, rel=1e-8, abs=0)


def test_optimizer_rejects_failed_results(monkeypatch):
    spells = [(1, False), (3, False), (8, True)]
    failed = SimpleNamespace(success=False, fun=-1, x=[8, 1.2])
    invalid = SimpleNamespace(success=True, fun=np.nan, x=[8, 1.2])
    good = SimpleNamespace(success=True, fun=2, x=[7, 1.2])
    results = iter([failed, invalid, good])
    monkeypatch.setattr(fit, "minimize", lambda *args, **kwargs: next(results))
    assert fit.fit_lognormal(spells, 300) == (7, 1.2)
    results = iter([failed, invalid, failed])
    with pytest.raises(ValueError, match="optimizer failed"):
        fit.fit_lognormal(spells, 300)


def test_failed_bootstrap_is_rejected(monkeypatch):
    def fail(*args):
        raise ValueError("optimizer failed")

    monkeypatch.setattr(fit, "fit_lognormal", fail)
    with pytest.raises(ValueError, match="bootstrap refit 1 failed"):
        fit.bootstrap_lognormal([(1, False)], 300, np.random.default_rng(7), 1)


def test_bootstrap_resamples_whole_spells(monkeypatch):
    spells = [(1, False), (3, True), (7, False)]

    class FixedRng:
        indices = iter([[1, 0, 1], [2, 2, 0]])

        def integers(self, high, *, size):
            assert high == size == len(spells)
            return next(self.indices)

    seen = []

    def fitted(sample, gap):
        seen.append(sample)
        assert gap == 300
        return (sum(k for k, _ in sample), 1 + sum(c for _, c in sample))

    monkeypatch.setattr(fit, "fit_lognormal", fitted)
    intervals = fit.bootstrap_lognormal(spells, 300, FixedRng(), 2)
    assert seen == [[spells[1], spells[0], spells[1]], [spells[2], spells[2], spells[0]]]
    assert intervals["mu_ci"] == pytest.approx([7.2, 14.8])
    assert intervals["sigma_ci"] == pytest.approx([1.05, 2.95])


def test_invalid_trace_interval(tmp_path):
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"metadata": {"gap_seconds": 0}, "data": [4, 3, 4]}))
    with pytest.raises(ValueError, match="gap_seconds"):
        fit.load_spells(path, 4)
