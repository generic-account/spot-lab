//! Small summary statistics for run outputs.

use serde::Serialize;

/// Mean and nearest-rank-interpolated percentiles of a sample.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Summary {
    pub n: usize,
    pub mean: f64,
    pub p50: f64,
    pub p90: f64,
    pub p99: f64,
    pub max: f64,
}

/// Linear-interpolated quantile `q` in [0, 1] of sorted `xs` (numpy's
/// default).
pub fn quantile_sorted(xs: &[f64], q: f64) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    let pos = q * (xs.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    xs[lo] + (xs[hi] - xs[lo]) * (pos - lo as f64)
}

pub fn summarize(mut xs: Vec<f64>) -> Summary {
    xs.retain(|x| x.is_finite());
    if xs.is_empty() {
        return Summary::default();
    }
    xs.sort_by(f64::total_cmp);
    Summary {
        n: xs.len(),
        mean: xs.iter().sum::<f64>() / xs.len() as f64,
        p50: quantile_sorted(&xs, 0.5),
        p90: quantile_sorted(&xs, 0.9),
        p99: quantile_sorted(&xs, 0.99),
        max: *xs.last().unwrap(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolates_like_numpy() {
        let s = summarize(vec![4.0, 1.0, 3.0, 2.0, f64::NAN]);
        assert_eq!(s.n, 4);
        assert_eq!(s.mean, 2.5);
        assert_eq!(s.p50, 2.5);
        assert!((s.p90 - 3.7).abs() < 1e-12);
        assert_eq!(s.max, 4.0);
    }
}
