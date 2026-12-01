//! Environment statistics for a reference fleet (arch §12.3, §6.4), mirroring
//! `tools/env/stats.py`.
//!
//! Reference fleet: `n_ref` instances in one pool, always full (instant replacement), all exposed
//! at every pool event; fraction hits use the registered victim key with slots `0..n_ref` and
//! key_ns `active:aggregated` (the Python default).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::fit::DAY_S;
use super::victim::victim_uniform_raw;
use crate::error::CoreError;
use crate::types::{KeyNs, PoolEvent, Role, Severity};

/// Victims per event of an always-full reference fleet of `n_ref` (Python
/// `victims_per_event` without `rng`). `cap_to` is rejected (it depends on our fleet).
pub fn victims_per_event(
    events: &[PoolEvent],
    n_ref: u32,
    seed: u64,
    key_ns: KeyNs,
) -> Result<Vec<u32>, CoreError> {
    events
        .iter()
        .map(|e| match e.severity {
            Severity::Count(d) => Ok(d.min(n_ref)),
            Severity::Fraction(f) => {
                let pool = e.pool.to_string();
                Ok((0..n_ref)
                    .filter(|&s| victim_uniform_raw(seed, &pool, key_ns, s, e.id.0) < f)
                    .count() as u32)
            }
            Severity::CapTo(_) => Err(CoreError::invalid(
                "severity",
                "cap_to is unsupported for a reference fleet",
            )),
        })
        .collect()
}

/// Default key namespace of reference-fleet statistics.
pub const REFERENCE_KEY_NS: KeyNs = KeyNs::Active(Role::Aggregated);

/// Per-instance hazard per day: `losses / (n_ref · days)`.
pub fn per_instance_hazard(losses: u64, n_ref: u32, duration_s: f64) -> f64 {
    let days = duration_s / DAY_S;
    if days > 0.0 && n_ref > 0 {
        losses as f64 / (f64::from(n_ref) * days)
    } else {
        f64::NAN
    }
}

/// B = P(at least one other loss within ±window_s | a loss); one entry per loss. NaN if empty.
pub fn burstiness_b(loss_times: &[f64], window_s: f64) -> f64 {
    let mut t = loss_times.to_vec();
    t.sort_by(f64::total_cmp);
    if t.is_empty() {
        return f64::NAN;
    }
    let mut hits = 0usize;
    for (i, &x) in t.iter().enumerate() {
        let lo = t.partition_point(|&y| y < x - window_s);
        let hi = t.partition_point(|&y| y <= x + window_s);
        debug_assert!(lo <= i && i < hi);
        if hi - lo > 1 {
            hits += 1;
        }
    }
    hits as f64 / t.len() as f64
}

/// Fano factor (sample variance / mean) of loss counts in consecutive windows of `w_s` over
/// `[0, ⌊duration/w⌋ · w)`. NaN with < 2 windows or zero mean.
pub fn fano(loss_times: &[f64], duration_s: f64, w_s: f64) -> f64 {
    let nwin = (duration_s / w_s).floor() as usize;
    if nwin < 2 {
        return f64::NAN;
    }
    let mut c = vec![0f64; nwin];
    for &t in loss_times {
        if t >= 0.0 && t < nwin as f64 * w_s {
            c[((t / w_s) as usize).min(nwin - 1)] += 1.0;
        }
    }
    let n = nwin as f64;
    let mu = c.iter().sum::<f64>() / n;
    if mu.is_nan() || mu <= 0.0 {
        return f64::NAN;
    }
    let var = c.iter().map(|x| (x - mu) * (x - mu)).sum::<f64>() / (n - 1.0);
    var / mu
}

/// Reference-fleet statistics (Python `stats_from_victims`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FleetStats {
    pub n_ref: u32,
    pub duration_days: f64,
    pub losses: u64,
    pub hazard_per_instance_day: f64,
    #[serde(rename = "B")]
    pub b: f64,
    #[serde(rename = "B_window_s")]
    pub b_window_s: f64,
    pub fano: f64,
    pub fano_window_s: f64,
    /// Rate per day of events with exactly k ≥ 1 victims (only k with a nonzero count).
    pub cluster_rate_per_day: BTreeMap<u32, f64>,
}

pub fn stats_from_victims(
    times: &[f64],
    victims: &[u32],
    n_ref: u32,
    duration_s: f64,
    window_s: f64,
    w_s: f64,
) -> FleetStats {
    assert_eq!(times.len(), victims.len());
    let mut loss_times = Vec::new();
    let mut sizes: BTreeMap<u32, u64> = BTreeMap::new();
    for (&t, &v) in times.iter().zip(victims) {
        loss_times.extend(std::iter::repeat_n(t, v as usize));
        if v > 0 {
            *sizes.entry(v).or_default() += 1;
        }
    }
    let days = duration_s / DAY_S;
    let losses = loss_times.len() as u64;
    FleetStats {
        n_ref,
        duration_days: days,
        losses,
        hazard_per_instance_day: per_instance_hazard(losses, n_ref, duration_s),
        b: burstiness_b(&loss_times, window_s),
        b_window_s: window_s,
        fano: fano(&loss_times, duration_s, w_s),
        fano_window_s: w_s,
        cluster_rate_per_day: sizes
            .into_iter()
            .map(|(k, n)| (k, n as f64 / days))
            .collect(),
    }
}

/// Python `reference_fleet_stats` (keyed victims; `key_ns = active:aggregated`).
pub fn reference_fleet_stats(
    events: &[PoolEvent],
    n_ref: u32,
    duration_s: f64,
    seed: u64,
    window_s: f64,
    w_s: f64,
) -> Result<FleetStats, CoreError> {
    let v = victims_per_event(events, n_ref, seed, REFERENCE_KEY_NS)?;
    let t: Vec<f64> = events.iter().map(|e| e.t).collect();
    Ok(stats_from_victims(&t, &v, n_ref, duration_s, window_s, w_s))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b_and_fano_small_cases() {
        assert!(burstiness_b(&[], 120.0).is_nan());
        assert_eq!(burstiness_b(&[0.0, 100.0, 1000.0, 1000.0], 120.0), 1.0);
        assert_eq!(burstiness_b(&[0.0, 200.0, 1000.0], 120.0), 0.0);
        assert_eq!(burstiness_b(&[0.0, 120.0, 1000.0], 120.0), 2.0 / 3.0);
        // counts per hour: [2, 0, 1, 1] -> mean 1, var (1+1+0+0)/3
        let f = fano(
            &[10.0, 20.0, 7300.0, 11000.0, 99999.0],
            4.0 * 3600.0 + 5.0,
            3600.0,
        );
        assert!((f - 2.0 / 3.0).abs() < 1e-12);
    }
}
