import math

import numpy as np
import pytest

from analysis import hist as H


def test_bucket_spec_matches_rust():
    # spotlab/src/driver/record.rs `hist_buckets`.
    assert H.N_BUCKETS == 213
    h = H.from_samples([5e-5, 1e-4, 2e-4, 9999.0, 1e4, math.inf])
    assert h["under"] == 1 and h["over"] == 2
    assert h["counts"][0] == 1
    assert h["counts"][8] == 1  # one octave up
    assert h["counts"][212] == 1
    assert H.from_samples([math.nan])["over"] == 1


def test_edges_contain_samples():
    rng = np.random.default_rng(1)
    for x in 10 ** rng.uniform(-4, 4, 2000):
        i = H.bucket_index(x)
        assert H.lower_edge(i) <= x * (1 + 1e-12)
        assert x < H.upper_edge(i) * (1 + 1e-12)


def test_merge_is_additive_and_order_free():
    rng = np.random.default_rng(2)
    a, b = rng.lognormal(-2, 1, 500), rng.lognormal(0, 1, 300)
    m1 = H.merge([H.from_samples(a), H.from_samples(b)])
    m2 = H.merge([H.from_samples(b), H.from_samples(a)])
    assert m1 == m2 == H.from_samples(np.concatenate([a, b]))
    assert H.merge([{}, H.from_samples(a)]) == H.from_samples(a)  # empty metric histograms


def test_quantile_within_one_bucket_of_exact():
    rng = np.random.default_rng(3)
    x = rng.lognormal(-1, 1.2, 20000)
    h = H.from_samples(x)
    ratio = 2 ** (1 / 8)
    for q in (0.01, 0.5, 0.9, 0.99):
        est, exact = H.quantile(h, q), float(np.quantile(x, q))
        assert exact / ratio <= est <= exact * ratio


def test_quantile_tails_and_empty():
    h = H.from_samples([1e-6, 1e-6, 1.0, 1e5])
    assert H.quantile(h, 0.25) == H.HIST_LO
    assert H.quantile(h, 1.0) == math.inf  # timed-out tail never looks fast
    assert math.isnan(H.quantile(H.empty(), 0.5))
    with pytest.raises(ValueError):
        H.quantile(h, 1.5)


def test_weighted_merge():
    h1, h2 = H.from_samples([0.01] * 10), H.from_samples([1.0] * 10)
    m = H.merge([h1, h2], weights=[0.9, 0.1])
    assert H.quantile(m, 0.85) < 0.02 < 0.5 < H.quantile(m, 0.95)
