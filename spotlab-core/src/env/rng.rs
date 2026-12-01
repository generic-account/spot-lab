//! Keyed random streams and the samplers built on them.
//!
//! A [`KeyedStream`] is `u_n = keyed_uniform(base, [U(n)])` for n = 0, 1, …; its output depends
//! only on `base` and on how many draws were taken *from this stream*, never on other streams.
//! Every generator stream in [`crate::env`] derives its `base` from a registered key family
//! (schemas §0.5), so the environment is a pure function of (spec, `rep_seed`).

use crate::keyhash::{key_hash, keyed_uniform, KeyPart};

/// Sequential uniforms `keyed_uniform(base, [U(n)])`.
#[derive(Clone, Debug)]
pub struct KeyedStream {
    base: u64,
    n: u64,
}

impl KeyedStream {
    pub fn new(base: u64) -> Self {
        KeyedStream { base, n: 0 }
    }

    /// Stream with base `key_hash(base, parts)`.
    pub fn sub(base: u64, parts: &[KeyPart<'_>]) -> Self {
        KeyedStream::new(key_hash(base, parts))
    }

    /// Number of draws taken so far.
    pub fn position(&self) -> u64 {
        self.n
    }

    /// Uniform in `[0, 1)`.
    pub fn uniform(&mut self) -> f64 {
        let u = keyed_uniform(self.base, &[KeyPart::U(self.n)]);
        self.n += 1;
        u
    }

    /// Unit-rate exponential.
    pub fn exp1(&mut self) -> f64 {
        // 1 - u lies in (0, 1].
        -(1.0 - self.uniform()).ln()
    }

    /// Standard normal (Box–Muller; one of the pair is used).
    pub fn normal(&mut self) -> f64 {
        let u1 = 1.0 - self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// `ln X` for X ~ Gamma(shape, 1) (Marsaglia–Tsang; boosted for shape < 1).
    ///
    /// Returned on the log scale so that tiny shapes (a severity mean on the 0.01 floor gives
    /// shape ≈ 0.016) do not underflow.
    pub fn ln_gamma_variate(&mut self, shape: f64) -> f64 {
        debug_assert!(shape > 0.0);
        if shape < 1.0 {
            // X = Y · U^(1/shape), Y ~ Gamma(shape + 1).
            let ln_y = self.ln_gamma_variate(shape + 1.0);
            let u = 1.0 - self.uniform();
            return ln_y + u.ln() / shape;
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v = v * v * v;
            let u = 1.0 - self.uniform();
            if u.ln() < 0.5 * x * x + d - d * v + d * v.ln() {
                return (d * v).ln();
            }
        }
    }

    /// Beta(a, b), with the degenerate cases a = 0 (→ 0) and b = 0 (→ 1).
    pub fn beta(&mut self, a: f64, b: f64) -> f64 {
        if b <= 0.0 {
            return 1.0;
        }
        if a <= 0.0 {
            return 0.0;
        }
        let lx = self.ln_gamma_variate(a);
        let ly = self.ln_gamma_variate(b);
        // x / (x + y) = 1 / (1 + exp(ly - lx)), stable on the log scale.
        (1.0 / (1.0 + (ly - lx).exp())).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moments(xs: &[f64]) -> (f64, f64) {
        let n = xs.len() as f64;
        let m = xs.iter().sum::<f64>() / n;
        let v = xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0);
        (m, v)
    }

    #[test]
    fn stream_is_keyed_by_position() {
        let mut a = KeyedStream::new(7);
        let xs: Vec<f64> = (0..5).map(|_| a.uniform()).collect();
        for (i, x) in xs.iter().enumerate() {
            assert_eq!(*x, keyed_uniform(7, &[KeyPart::U(i as u64)]));
        }
        assert_eq!(a.position(), 5);
    }

    #[test]
    fn beta_moments() {
        for &(a, b) in &[
            (0.016, 1.58),
            (1.2, 2.8),
            (2.0, 2.0),
            (0.5, 0.5),
            (30.0, 3.0),
        ] {
            let mut s = KeyedStream::new(99);
            let xs: Vec<f64> = (0..200_000).map(|_| s.beta(a, b)).collect();
            let (m, v) = moments(&xs);
            let em = a / (a + b);
            let ev = a * b / ((a + b) * (a + b) * (a + b + 1.0));
            let se = (ev / xs.len() as f64).sqrt();
            assert!((m - em).abs() < 5.0 * se, "Beta({a},{b}) mean {m} vs {em}");
            assert!((v - ev).abs() < 0.08 * ev, "Beta({a},{b}) var {v} vs {ev}");
        }
    }

    #[test]
    fn exp_and_normal_moments() {
        let mut s = KeyedStream::new(3);
        let xs: Vec<f64> = (0..200_000).map(|_| s.exp1()).collect();
        let (m, v) = moments(&xs);
        assert!((m - 1.0).abs() < 0.01 && (v - 1.0).abs() < 0.03);
        let ys: Vec<f64> = (0..200_000).map(|_| s.normal()).collect();
        let (m, v) = moments(&ys);
        assert!(m.abs() < 0.01 && (v - 1.0).abs() < 0.02);
    }
}
