"""Fit T1, the time to observed net recovery.

A spell opens on a net drop after the fleet first reaches target. The closing
tick is the first later observed net increase. Further drops during a spell
do not extend it. An open spell at trace end is right-censored.

The lognormal likelihood assumes a uniform kill phase within its bin,
independent of duration D. Then P(K=k | D=d) is tent(d/gap - k).
The likelihood conditions on K >= 1, and censoring at k contributes P(K>k)
under that conditioning. Zero-tick censored spells provide no information
and are excluded from the fitted sets, including censored_s and both bootstraps.

The default 1000 lognormal bootstrap refits per set take about 3 minutes for
the standard trace run. diagnostics.predictive_check is empty unless
--predictive-check is supplied. LOAO, KM median and ln_mean_ci are not emitted.
diagnostics.lognormal_ci is an extra key. Consumers must treat diagnostics as
opaque.

Usage: python -I tools/env/fit_availability.py data/raw/skypilot-repo output.json
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.stats import kruskal


PRIMARY = "preemption/4-node/aws-08-03-2023"
CORROBORATION = "preemption/1-node/aws-04-22-2023"


def extract_spells(counts, target):
    """Return (elapsed ticks, right-censored) pairs from one count trace."""
    counts = np.asarray(counts, dtype=float)
    if (counts.ndim != 1 or np.any(~np.isfinite(counts))
            or np.any(counts < 0) or np.any(counts != np.floor(counts))):
        raise ValueError("expected a one-dimensional series of nonnegative integer counts")
    if not isinstance(target, (int, np.integer)) or target < 1:
        raise ValueError("target must be a positive integer")
    at_target = np.flatnonzero(counts >= target)
    if not len(at_target):
        return []
    spans = []
    opened = None
    for tick in range(int(at_target[0]) + 1, len(counts)):
        change = counts[tick] - counts[tick - 1]
        if opened is None and change < 0:
            opened = tick
        elif opened is not None and change > 0:
            spans.append((tick - opened, False))
            opened = None
    if opened is not None:
        spans.append((len(counts) - 1 - opened, True))
    return spans


def load_spells(path, target):
    trace = json.loads(path.read_text())
    gap = float(trace["metadata"]["gap_seconds"])
    if not math.isfinite(gap) or gap <= 0:
        raise ValueError(f"{path}: gap_seconds must be finite and positive")
    return extract_spells(trace["data"], target), gap


def _log_difference(log_a, log_b):
    """Log of exp(log_a) - exp(log_b), including a zero difference."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(log_a > log_b,
                        log_a + np.log(-np.expm1(log_b - log_a)), -np.inf)


def _log_integral(ticks, mu, sigma, gap, *, upper=False):
    """Log of the analytic CDF integral to x, or SF integral from x to infinity.

    Both integrals use ticks as their unit. The upper integral retains the
    curvature lost when the lower integral approaches its linear asymptote.
    """
    with np.errstate(divide="ignore"):
        log_x = np.log(np.asarray(ticks, dtype=float))
    z = (log_x + math.log(gap) - mu) / sigma
    log_mean = mu + sigma**2 / 2 - math.log(gap)
    if upper:
        return _log_difference(log_mean + log_ndtr(sigma - z),
                               log_x + log_ndtr(-z))
    return _log_difference(log_x + log_ndtr(z),
                           log_mean + log_ndtr(z - sigma))


def log_tick_mass(k, mu, sigma, gap):
    """Unconditional log P(K=k) from the second difference of the integral."""
    k = np.asarray(k, dtype=float)
    # The second difference is identical for the two integrals. Use the
    # side that avoids differencing an approximately linear function.
    with np.errstate(divide="ignore"):
        use_upper = np.log(k) + math.log(gap) >= mu
    result = np.empty_like(k)
    for upper, mask in ((False, ~use_upper), (True, use_upper)):
        x = k[mask]
        left = _log_integral(np.maximum(x - 1, 0), mu, sigma, gap, upper=upper)
        center = _log_integral(x, mu, sigma, gap, upper=upper)
        right = _log_integral(x + 1, mu, sigma, gap, upper=upper)
        outer = _log_difference(left, center) if upper else _log_difference(right, center)
        inner = _log_difference(center, right) if upper else _log_difference(center, left)
        result[mask] = _log_difference(outer, inner)
    return result


def log_tick_survival(k, mu, sigma, gap):
    """Unconditional log P(K>k), the average SF on [k,k+1] in ticks."""
    k = np.asarray(k, dtype=float)
    use_upper = np.log(k + 1) + math.log(gap) >= mu
    result = np.empty_like(k)
    right = k[use_upper]
    result[use_upper] = _log_difference(
        _log_integral(right, mu, sigma, gap, upper=True),
        _log_integral(right + 1, mu, sigma, gap, upper=True))
    left = k[~use_upper]
    log_cdf_average = _log_difference(_log_integral(left + 1, mu, sigma, gap),
                                      _log_integral(left, mu, sigma, gap))
    result[~use_upper] = np.log1p(-np.exp(log_cdf_average))
    return result


def fit_lognormal(spells, gap):
    """Fit mu and sigma in log seconds by maximum conditional likelihood."""
    completed, observed_weights = np.unique(
        [k for k, censored in spells if not censored], return_counts=True)
    censored, censored_weights = np.unique(
        [k for k, censored in spells if censored and k > 0], return_counts=True)
    if not len(completed) or np.any(completed < 1):
        raise ValueError("lognormal fitting requires completed spells with K >= 1")

    def nll(theta):
        mu, sigma = theta
        if not np.isfinite(mu) or not 0.05 < sigma < 5:
            return np.inf
        norm = log_tick_survival(0, mu, sigma, gap)
        observed = log_tick_mass(completed, mu, sigma, gap)
        right = log_tick_survival(censored, mu, sigma, gap)
        if not np.isfinite(norm) or not np.all(np.isfinite(observed)) or not np.all(np.isfinite(right)):
            return np.inf
        return -float(observed_weights @ (observed - norm) + censored_weights @ (right - norm))

    best = None
    center = math.log(float(np.median(completed)) * gap)
    for offset in (-0.8, 0, 0.7):
        result = minimize(nll, [center + offset, 1.2], method="Nelder-Mead",
                          options={"xatol": 1e-5, "fatol": 1e-5, "maxiter": 2000})
        if (result.success and np.isfinite(result.fun) and np.all(np.isfinite(result.x))
                and math.isfinite(nll(result.x)) and (best is None or result.fun < best.fun)):
            best = result
    if best is None:
        raise ValueError("lognormal optimizer failed to find a finite, converged fit")
    return tuple(map(float, best.x))


def _ci(values):
    return np.percentile(values, [2.5, 97.5], axis=0).tolist()


def bootstrap_lognormal(spells, gap, rng, resamples):
    """Nonparametric bootstrap of the fitted parameters, with censor flags paired."""
    draws = []
    for iteration in range(resamples):
        sample = [spells[i] for i in rng.integers(len(spells), size=len(spells))]
        try:
            draws.append(fit_lognormal(sample, gap))
        except ValueError as error:
            raise ValueError(f"nonparametric lognormal bootstrap refit {iteration + 1} failed") from error
    mu_ci, sigma_ci = zip(*_ci(draws))
    return {"mu_ci": list(mu_ci), "sigma_ci": list(sigma_ci)}


def describe(spells, gap, rng, empirical_resamples, lognormal_resamples):
    spells = [(k, censored) for k, censored in spells if not censored or k > 0]
    completed = np.array([k * gap for k, censored in spells if not censored])
    right = np.array([k * gap for k, censored in spells if censored])
    mu, sigma = fit_lognormal(spells, gap)
    all_spells = np.concatenate((completed, right))
    sample = rng.choice(all_spells, (empirical_resamples, len(all_spells)))
    completed_sample = rng.choice(completed, (empirical_resamples, len(completed)))
    empirical_ci = {
        "median_s": _ci(np.median(sample, axis=1)),
        "mean_completed_s": _ci(completed_sample.mean(axis=1)),
        "mean_with_censored_s": _ci(sample.mean(axis=1)),
    }
    params = {"samples_s": completed.tolist(), "censored_s": right.tolist(),
              "lognormal": {"mu": mu, "sigma": sigma}, "n": len(spells)}
    return params, empirical_ci, bootstrap_lognormal(spells, gap, rng, lognormal_resamples)


def describe_sets(spell_sets, gap, seed, empirical_resamples, lognormal_resamples):
    sets, empirical_ci, lognormal_ci = {}, {}, {}
    for name, spells in spell_sets.items():
        # Use the UTF-8 bytes as a stable spawn key independent of set order.
        sequence = np.random.SeedSequence(seed, spawn_key=tuple(name.encode("utf-8")))
        rng = np.random.default_rng(sequence.spawn(1)[0])
        try:
            sets[name], empirical_ci[name], lognormal_ci[name] = describe(
                spells, gap, rng, empirical_resamples, lognormal_resamples)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
    return sets, empirical_ci, lognormal_ci


def build_params(root, *, empirical_resamples=4000, lognormal_resamples=1000,
                 seed=7, predictive_check=None):
    """Fit the primary trace per AZ and pooled, and construct the v3 JSON object."""
    if empirical_resamples < 1 or lognormal_resamples < 1:
        raise ValueError("bootstrap resample counts must be positive")
    root = Path(root)
    traces = sorted((root / PRIMARY).glob("*.json"))
    if not traces:
        raise ValueError(f"no primary traces found under {root / PRIMARY}")
    grouped = {}
    gaps = set()
    for path in traces:
        spells, gap = load_spells(path, 4)
        gaps.add(gap)
        grouped.setdefault("skypilot:" + path.name.split("_")[0], []).extend(spells)
    if len(gaps) != 1:
        raise ValueError("pooled lognormal fitting requires a common tick resolution")
    gap = gaps.pop()
    pooled = [spell for spells in grouped.values() for spell in spells]
    sets, empirical_ci, lognormal_ci = describe_sets(
        {"pooled": pooled, **grouped}, gap, seed, empirical_resamples, lognormal_resamples)

    completed_groups = [sets[name]["samples_s"] for name in grouped]
    kw_p = None
    if len(completed_groups) > 1 and len({value for group in completed_groups for value in group}) > 1:
        kw_p = float(kruskal(*completed_groups).pvalue)
    corroboration = []
    for path in sorted((root / CORROBORATION).glob("*.json")):
        spells, corroboration_gap = load_spells(path, 1)
        corroboration.extend(k * corroboration_gap for k, _ in spells)

    return {
        "schema": "env.availability.v3",
        "source": "skypilot spot-traces preemption/4-node aws-08-03-2023 (p3.2xlarge)",
        "unit": "time_to_observed_net_recovery",
        "measured_from": "kill",
        "interpretation_assumption": "Spot launches are assumed unavailable during T1.",
        "defaults": {"trigger": "reference_loss", "n_ref": 4,
                     "overlap": "no_extend", "duration": "empirical"},
        "sets": sets,
        "pool_map": [{"match": "*|*|spot", "set": "pooled"}],
        "diagnostics": {
            "kw_p": kw_p,
            "empirical_ci": empirical_ci,
            "lognormal_ci": {"method": "nonparametric bootstrap of the fitted parameters",
                             "sets": lognormal_ci},
            "predictive_check": {} if predictive_check is None else predictive_check,
            "corroboration": {"skypilot_1node_2023-04_v100": {
                "n": len(corroboration), "median_s": float(np.median(corroboration)),
            }} if corroboration else {},
        },
        "caveats": ["net counts can hide launches",
                    "collector latency unknown and unbounded by the data",
                    "censored spells sampled at elapsed length", "partial recovery not modelled"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trace_root", type=Path, help="SkyPilot spot-traces checkout")
    parser.add_argument("output", type=Path, help="destination env.availability.v3 JSON")
    parser.add_argument("--empirical-resamples", type=int, default=4000)
    parser.add_argument("--lognormal-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--predictive-check", type=Path, help="optional precomputed diagnostics JSON")
    args = parser.parse_args()
    try:
        predictive_check = json.loads(args.predictive_check.read_text()) if args.predictive_check else None
        params = build_params(args.trace_root, empirical_resamples=args.empirical_resamples,
                              lognormal_resamples=args.lognormal_resamples, seed=args.seed,
                              predictive_check=predictive_check)
        output = json.dumps(params, indent=2, allow_nan=False) + "\n"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
