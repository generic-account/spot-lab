//! `RegimeCompound`: the default environment model of arch §12.3 with the common market shock
//! of arch §5.2.
//!
//! **Model.** Each spot pool p of the `pool_universe` has a 2-state (calm C / turbulent T)
//! continuous-time Markov chain (one chain per pool, or one chain shared by every pool and the
//! market, per `regime_chain`). Idiosyncratic pool events arrive as a Poisson process with rate
//! λ_p(r); each carries a `fraction` severity f ~ Beta(m_r, c_r). A separate market-shock process
//! (rate λ_M(r_M) on the market chain) emits shocks e with one shared uniform V_e; pool p receives
//! an event of shock e iff V_e < ρ_p (maximal-correlation coupling), with severity drawn
//! independently per pool (or once per shock if `shock_severity_shared`). Rates are solved so the
//! fully-exposed per-instance hazard is
//!
//! h_p = E_π[λ_p(r) m(r)] + ρ_p · h_M,   h_M = E_π[λ_M(r) m(r)],
//!
//! with λ_T = κ λ_C for both the idiosyncratic and the market process. On-demand pools of the
//! universe get no events (declared hazard 0).
//!
//! **Randomness** (all from the `envgen` family of schemas §0.5, each a [`KeyedStream`]):
//!
//! | stream | base |
//! |---|---|
//! | pool regime chain (independent) | `key_hash(B_p, ["regime"])` |
//! | pool arrivals | `key_hash(B_p, ["arrival"])` |
//! | severity of the n-th idiosyncratic event | `key_hash(B_p, ["sev", U(n)])` |
//! | severity of pool p's event of market shock j | `key_hash(B_p, ["shock_sev", U(j)])` |
//! | shared regime chain | `key_hash(B_S, ["regime"])` |
//! | market chain / arrivals / V | `key_hash(B_M, ["regime" / "arrival" / "v"])` |
//! | shared shock severity | `key_hash(B_M, ["sev", U(j)])` |
//!
//! where `B_p = key_hash(rep_seed, ["envgen", pool])`, `B_S = key_hash(rep_seed, ["envgen",
//! "@shared_regime"])`, `B_M = key_hash(rep_seed, ["envgen", "@market"])` (the `@` names cannot
//! collide with a `PoolKey`, which always contains `|`). Event ids are
//! `key_hash(rep_seed, ["ev", pool, U(n)])` with n the per-pool event counter in time order;
//! market events carry `shock_id = key_hash(rep_seed, ["ev", "@market", U(j)])`.
//!
//! Arrivals use a time-changed unit exponential (the residual carries across regime
//! boundaries), so the number of draws does not depend on the regime path and every pool's event
//! sequence is a pure function of (spec, `rep_seed`), independent of how the merged stream is
//! pulled and of the other pools in the universe.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use super::fit::{FitV2, Shape, ShapeOverrides};
use super::rng::KeyedStream;
use crate::error::CoreError;
use crate::keyhash::{key_hash, KeyPart};
use crate::traits::{EnvironmentProcess, EventStream};
use crate::types::{EventId, Market, PoolEvent, PoolKey, Severity, Time};

/// Whether pools share one regime chain (experiment flag `regime_chain`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegimeChainMode {
    Shared,
    #[default]
    Independent,
    PerRegion,
}

/// Common-shock coupling ρ_p.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rho {
    /// Same ρ for every spot pool.
    Value(f64),
    /// Per pool; missing spot pools get 0.
    PerPool(BTreeMap<PoolKey, f64>),
    /// ρ_p = min(1, h_p / h_M): as much of each pool's hazard as possible comes from the market.
    Max,
}

impl Default for Rho {
    fn default() -> Self {
        Rho::Value(0.0)
    }
}

/// Specification of a [`RegimeCompound`] process.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegimeCompoundSpec {
    pub shape: Shape,
    /// Sorted, deduplicated on construction (schemas §2.3).
    pub pool_universe: Vec<PoolKey>,
    /// Fully-exposed per-instance hazard per day of every spot pool …
    pub h_per_instance_day: f64,
    /// … unless overridden here (e.g. per-type hazard ratios).
    #[serde(default)]
    pub h_by_pool: BTreeMap<PoolKey, f64>,
    #[serde(default)]
    pub regime_chain: RegimeChainMode,
    #[serde(default)]
    pub rho: Rho,
    /// h_M = E_π[λ_M m]. Default: the largest spot-pool h.
    #[serde(default)]
    pub market_h_per_instance_day: Option<f64>,
    /// One severity per market shock shared by every receiving pool (default: per pool).
    #[serde(default)]
    pub shock_severity_shared: bool,
}

impl RegimeCompoundSpec {
    /// Spec from an `env.fit.v2` file plus overrides. `h = None` uses the fit's estimate.
    pub fn from_fit(
        fit: &FitV2,
        pool_universe: Vec<PoolKey>,
        overrides: &ShapeOverrides,
        h: Option<f64>,
    ) -> Result<Self, CoreError> {
        let mut shape = fit.params.clone();
        shape.apply(overrides);
        shape.validate()?;
        Ok(RegimeCompoundSpec {
            shape,
            pool_universe,
            h_per_instance_day: h.unwrap_or(fit.h_estimate_per_instance_day),
            h_by_pool: BTreeMap::new(),
            regime_chain: RegimeChainMode::Independent,
            rho: Rho::default(),
            market_h_per_instance_day: None,
            shock_severity_shared: false,
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct Seg {
    start: f64,
    end: f64,
    r: u8,
}

/// Lazily generated regime path with a pruneable prefix.
#[derive(Clone, Debug)]
struct LazyChain {
    stream: KeyedStream,
    q: [f64; 2],
    pi_t: f64,
    segs: VecDeque<Seg>,
    base: usize,
}

impl LazyChain {
    fn new(stream: KeyedStream, shape: &Shape) -> Self {
        LazyChain {
            stream,
            q: shape.switch_rates_per_s(),
            pi_t: shape.pi_t,
            segs: VecDeque::new(),
            base: 0,
        }
    }

    fn seg(&mut self, i: usize) -> Seg {
        debug_assert!(i >= self.base, "pruned segment requested");
        while self.base + self.segs.len() <= i {
            let (start, r) = match self.segs.back() {
                None => (0.0, u8::from(self.stream.uniform() < self.pi_t)),
                Some(s) => (s.end, 1 - s.r),
            };
            let rate = self.q[usize::from(r)];
            let dur = if rate.is_infinite() {
                0.0
            } else if rate > 0.0 {
                self.stream.exp1() / rate
            } else {
                f64::INFINITY
            };
            self.segs.push_back(Seg {
                start,
                end: start + dur,
                r,
            });
        }
        self.segs[i - self.base]
    }

    fn prune(&mut self, keep_from: usize) {
        while self.base < keep_from && !self.segs.is_empty() {
            self.segs.pop_front();
            self.base += 1;
        }
    }
}

/// Poisson arrivals with regime-dependent rate, by a time-changed unit exponential.
#[derive(Clone, Debug)]
struct Arrivals {
    stream: KeyedStream,
    lam: [f64; 2],
    chain: usize,
    seg_idx: usize,
    t: f64,
    done: bool,
}

impl Arrivals {
    fn new(stream: KeyedStream, lam: [f64; 2], chain: usize) -> Self {
        let done = !(lam[0] > 0.0 || lam[1] > 0.0);
        Arrivals {
            stream,
            lam,
            chain,
            seg_idx: 0,
            t: 0.0,
            done,
        }
    }

    /// Next (time, regime) or None when no further arrival can occur.
    fn next(&mut self, chains: &mut [LazyChain]) -> Option<(f64, u8)> {
        if self.done {
            return None;
        }
        let chain = &mut chains[self.chain];
        let mut e = self.stream.exp1();
        loop {
            let s = chain.seg(self.seg_idx);
            let lo = self.t.max(s.start);
            let rate = self.lam[usize::from(s.r)];
            if rate > 0.0 {
                let avail = rate * (s.end - lo);
                if e < avail {
                    self.t = lo + e / rate;
                    return Some((self.t, s.r));
                }
                e -= avail;
            }
            if s.end.is_infinite() {
                self.done = true;
                return None;
            }
            self.seg_idx += 1;
            self.t = s.end;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Shock {
    t: f64,
    v: f64,
    r: u8,
    shared_sev: Option<f64>,
}

#[derive(Debug)]
struct MarketGen {
    arrivals: Arrivals,
    v_stream: KeyedStream,
    base_seed: u64,
    shocks: VecDeque<Shock>,
    base: usize,
    exhausted: bool,
    shared_sev: bool,
}

impl MarketGen {
    /// Shock with absolute index j, generating as needed.
    fn shock(&mut self, j: usize, chains: &mut [LazyChain], shape: &Shape) -> Option<Shock> {
        while self.base + self.shocks.len() <= j {
            if self.exhausted {
                return None;
            }
            match self.arrivals.next(chains) {
                None => {
                    self.exhausted = true;
                    return None;
                }
                Some((t, r)) => {
                    let jj = (self.base + self.shocks.len()) as u64;
                    let v = self.v_stream.uniform();
                    let shared_sev = self.shared_sev.then(|| {
                        let sd = shape.severity(usize::from(r));
                        KeyedStream::sub(self.base_seed, &[KeyPart::S("sev"), KeyPart::U(jj)])
                            .beta(sd.a(), sd.b())
                    });
                    self.shocks.push_back(Shock {
                        t,
                        v,
                        r,
                        shared_sev,
                    });
                }
            }
        }
        Some(self.shocks[j - self.base])
    }

    fn prune(&mut self, keep_from: usize) {
        while self.base < keep_from && !self.shocks.is_empty() {
            self.shocks.pop_front();
            self.base += 1;
        }
    }
}

#[derive(Debug)]
struct PoolGen {
    key: PoolKey,
    key_str: String,
    rho: f64,
    lam: [f64; 2],
    base_seed: u64,
    idio: Arrivals,
    n_idio: u64,
    pending_idio: Option<(f64, u8)>,
    idio_done: bool,
    shock_cursor: usize,
    pending_shock: Option<(usize, Shock)>,
    shock_done: bool,
    n_events: u64,
    buffered: Option<PoolEvent>,
}

/// The default environment model (arch §12.3, §5.2). See the module docs.
#[derive(Debug)]
pub struct RegimeCompound {
    spec: RegimeCompoundSpec,
    rep_seed: u64,
    shape: Shape,
    chains: Vec<LazyChain>,
    market: Option<MarketGen>,
    market_lam: [f64; 2],
    market_h: f64,
    pools: Vec<PoolGen>,
    hazard: BTreeMap<PoolKey, f64>,
    pulls: u64,
}

const MARKET: &str = "@market";
const SHARED: &str = "@shared_regime";

impl RegimeCompound {
    pub fn new(mut spec: RegimeCompoundSpec, rep_seed: u64) -> Result<Self, CoreError> {
        spec.shape.validate()?;
        spec.pool_universe.sort();
        spec.pool_universe.dedup();
        let shape = spec.shape.clone();

        // Per-pool targets.
        let spot: Vec<&PoolKey> = spec
            .pool_universe
            .iter()
            .filter(|p| p.market == Market::Spot)
            .collect();
        let mut h_of = BTreeMap::new();
        for p in &spot {
            let h = *spec.h_by_pool.get(*p).unwrap_or(&spec.h_per_instance_day);
            if !(h >= 0.0 && h.is_finite()) {
                return Err(CoreError::invalid(
                    format!("h[{p}]"),
                    format!("{h} must be >= 0"),
                ));
            }
            h_of.insert((*p).clone(), h);
        }
        for k in spec.h_by_pool.keys() {
            if !h_of.contains_key(k) {
                return Err(CoreError::invalid(
                    "h_by_pool",
                    format!("{k} is not a spot pool of pool_universe"),
                ));
            }
        }
        let h_max = h_of.values().copied().fold(0.0_f64, f64::max);
        let market_h = spec.market_h_per_instance_day.unwrap_or(h_max);
        if !(market_h >= 0.0 && market_h.is_finite()) {
            return Err(CoreError::invalid(
                "market_h_per_instance_day",
                format!("{market_h}"),
            ));
        }
        let mut rho_of = BTreeMap::new();
        for (p, &h) in &h_of {
            let rho = match &spec.rho {
                Rho::Value(x) => *x,
                Rho::PerPool(m) => *m.get(p).unwrap_or(&0.0),
                Rho::Max => {
                    if market_h > 0.0 {
                        (h / market_h).min(1.0)
                    } else {
                        0.0
                    }
                }
            };
            if !(0.0..=1.0).contains(&rho) {
                return Err(CoreError::invalid(
                    format!("rho[{p}]"),
                    format!("{rho} outside [0, 1]"),
                ));
            }
            if rho * market_h > h * (1.0 + 1e-9) + 1e-12 {
                return Err(CoreError::invalid(
                    format!("rho[{p}]"),
                    format!(
                        "rho = {rho} exceeds h_p / h_M = {h} / {market_h}: the market alone would \
                         exceed the pool hazard"
                    ),
                ));
            }
            rho_of.insert(p.clone(), rho);
        }

        // Chains: index 0 is the market (or shared) chain.
        let mut chains = Vec::new();
        let market_seed = key_hash(rep_seed, &[KeyPart::S("envgen"), KeyPart::S(MARKET)]);
        match spec.regime_chain {
            RegimeChainMode::Shared => {
                let s = key_hash(rep_seed, &[KeyPart::S("envgen"), KeyPart::S(SHARED)]);
                chains.push(LazyChain::new(
                    KeyedStream::sub(s, &[KeyPart::S("regime")]),
                    &shape,
                ));
            }
            RegimeChainMode::Independent => {
                chains.push(LazyChain::new(
                    KeyedStream::sub(market_seed, &[KeyPart::S("regime")]),
                    &shape,
                ));
            }
            RegimeChainMode::PerRegion => {
                return Err(CoreError::invalid(
                    "regime_chain",
                    "per_region requires regional market support (C4)",
                ));
            }
        }
        let market_lam = shape.lambdas_per_s(market_h);
        let any_rho = rho_of.values().any(|&r| r > 0.0);
        let market = (any_rho && market_h > 0.0).then(|| MarketGen {
            arrivals: Arrivals::new(
                KeyedStream::sub(market_seed, &[KeyPart::S("arrival")]),
                market_lam,
                0,
            ),
            v_stream: KeyedStream::sub(market_seed, &[KeyPart::S("v")]),
            base_seed: market_seed,
            shocks: VecDeque::new(),
            base: 0,
            exhausted: false,
            shared_sev: spec.shock_severity_shared,
        });

        let mut pools = Vec::new();
        for (p, &h) in &h_of {
            let rho = rho_of[p];
            let key_str = p.to_string();
            let base_seed = key_hash(rep_seed, &[KeyPart::S("envgen"), KeyPart::S(&key_str)]);
            let chain = match spec.regime_chain {
                RegimeChainMode::Shared => 0,
                RegimeChainMode::Independent => {
                    chains.push(LazyChain::new(
                        KeyedStream::sub(base_seed, &[KeyPart::S("regime")]),
                        &shape,
                    ));
                    chains.len() - 1
                }
                RegimeChainMode::PerRegion => unreachable!("rejected above"),
            };
            let h_idio = (h - rho * market_h).max(0.0);
            let lam = shape.lambdas_per_s(h_idio);
            pools.push(PoolGen {
                key: p.clone(),
                key_str,
                rho,
                lam,
                base_seed,
                idio: Arrivals::new(
                    KeyedStream::sub(base_seed, &[KeyPart::S("arrival")]),
                    lam,
                    chain,
                ),
                n_idio: 0,
                pending_idio: None,
                idio_done: false,
                shock_cursor: 0,
                pending_shock: None,
                shock_done: market.is_none() || rho <= 0.0,
                n_events: 0,
                buffered: None,
            });
        }
        let mut hazard = BTreeMap::new();
        for p in &spec.pool_universe {
            hazard.insert(p.clone(), *h_of.get(p).unwrap_or(&0.0));
        }
        let mut me = RegimeCompound {
            spec,
            rep_seed,
            shape,
            chains,
            market,
            market_lam,
            market_h,
            pools,
            hazard,
            pulls: 0,
        };
        for i in 0..me.pools.len() {
            me.fill(i);
        }
        Ok(me)
    }

    pub fn spec(&self) -> &RegimeCompoundSpec {
        &self.spec
    }

    pub fn rep_seed(&self) -> u64 {
        self.rep_seed
    }

    /// (λ_C, λ_T) per second of the idiosyncratic process of `pool`.
    pub fn idiosyncratic_lambdas_per_s(&self, pool: &PoolKey) -> Option<[f64; 2]> {
        self.pools.iter().find(|g| &g.key == pool).map(|g| g.lam)
    }

    /// (λ_C, λ_T) per second of the market-shock process.
    pub fn market_lambdas_per_s(&self) -> [f64; 2] {
        self.market_lam
    }

    /// h_M per instance-day.
    pub fn market_hazard_per_instance_day(&self) -> f64 {
        self.market_h
    }

    /// Resolved ρ_p (`None` for pools outside the universe or on-demand pools).
    pub fn rho(&self, pool: &PoolKey) -> Option<f64> {
        self.pools.iter().find(|g| &g.key == pool).map(|g| g.rho)
    }

    /// Ensure pool `i` has its next event buffered (or is exhausted).
    fn fill(&mut self, i: usize) {
        let RegimeCompound {
            chains,
            market,
            pools,
            shape,
            rep_seed,
            ..
        } = self;
        let g = &mut pools[i];
        if g.buffered.is_some() {
            return;
        }
        if g.pending_idio.is_none() && !g.idio_done {
            g.pending_idio = g.idio.next(chains);
            g.idio_done = g.pending_idio.is_none();
        }
        if g.pending_shock.is_none() && !g.shock_done {
            let m = market
                .as_mut()
                .expect("market exists when shocks are pending");
            loop {
                match m.shock(g.shock_cursor, chains, shape) {
                    None => {
                        g.shock_done = true;
                        break;
                    }
                    Some(s) => {
                        let j = g.shock_cursor;
                        g.shock_cursor += 1;
                        if s.v < g.rho {
                            g.pending_shock = Some((j, s));
                            break;
                        }
                    }
                }
            }
        }
        let take_idio = match (g.pending_idio, g.pending_shock) {
            (None, None) => return,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (Some((ti, _)), Some((_, s))) => ti <= s.t,
        };
        let (t, f, shock_id) = if take_idio {
            let (t, r) = g.pending_idio.take().expect("checked");
            let sd = shape.severity(usize::from(r));
            let f = KeyedStream::sub(g.base_seed, &[KeyPart::S("sev"), KeyPart::U(g.n_idio)])
                .beta(sd.a(), sd.b());
            g.n_idio += 1;
            (t, f, None)
        } else {
            let (j, s) = g.pending_shock.take().expect("checked");
            let f = s.shared_sev.unwrap_or_else(|| {
                let sd = shape.severity(usize::from(s.r));
                KeyedStream::sub(
                    g.base_seed,
                    &[KeyPart::S("shock_sev"), KeyPart::U(j as u64)],
                )
                .beta(sd.a(), sd.b())
            });
            let sid = key_hash(
                *rep_seed,
                &[KeyPart::S("ev"), KeyPart::S(MARKET), KeyPart::U(j as u64)],
            );
            (s.t, f, Some(sid))
        };
        let id = key_hash(
            *rep_seed,
            &[
                KeyPart::S("ev"),
                KeyPart::S(&g.key_str),
                KeyPart::U(g.n_events),
            ],
        );
        g.n_events += 1;
        g.buffered = Some(PoolEvent {
            id: EventId(id),
            t,
            pool: g.key.clone(),
            severity: Severity::Fraction(f),
            unavailable_s: None,
            shock_id,
        });
    }

    fn prune(&mut self) {
        let mut keep = vec![usize::MAX; self.chains.len()];
        if let Some(m) = &self.market {
            if !m.arrivals.done {
                keep[m.arrivals.chain] = keep[m.arrivals.chain].min(m.arrivals.seg_idx);
            }
            let min_cursor = self
                .pools
                .iter()
                .filter(|g| !g.shock_done)
                .map(|g| g.shock_cursor);
            let mc = min_cursor.min().unwrap_or(m.base + m.shocks.len());
            self.market.as_mut().expect("checked").prune(mc);
        }
        for g in &self.pools {
            if !g.idio.done {
                keep[g.idio.chain] = keep[g.idio.chain].min(g.idio.seg_idx);
            }
        }
        for (c, k) in self.chains.iter_mut().zip(keep) {
            if k != usize::MAX {
                c.prune(k);
            }
        }
    }

    fn best(&self) -> Option<usize> {
        let mut best: Option<(usize, &PoolEvent)> = None;
        for (i, g) in self.pools.iter().enumerate() {
            if let Some(e) = &g.buffered {
                let better = match best {
                    None => true,
                    Some((_, b)) => e.t.total_cmp(&b.t).then(e.id.0.cmp(&b.id.0)).is_lt(),
                };
                if better {
                    best = Some((i, e));
                }
            }
        }
        best.map(|(i, _)| i)
    }
}

impl EventStream for RegimeCompound {
    type Event = PoolEvent;

    fn peek_time(&self) -> Option<Time> {
        self.best()
            .and_then(|i| self.pools[i].buffered.as_ref())
            .map(|e| e.t)
    }

    fn next(&mut self) -> Option<PoolEvent> {
        let i = self.best()?;
        let ev = self.pools[i].buffered.take();
        self.fill(i);
        self.pulls += 1;
        if self.pulls.is_multiple_of(4096) {
            self.prune();
        }
        ev
    }
}

impl EnvironmentProcess for RegimeCompound {
    fn declared_hazard_per_instance_day(&self, pool: &PoolKey) -> Option<f64> {
        self.hazard.get(pool).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::fit::{SeverityByRegime, SeverityDist};

    pub(crate) fn shape() -> Shape {
        Shape {
            pi_t: 0.1,
            kappa: 8.0,
            tau_t_s: 3600.0,
            severity: SeverityByRegime {
                c: SeverityDist {
                    mean: 0.2,
                    conc: 4.0,
                },
                t: SeverityDist {
                    mean: 0.4,
                    conc: 2.0,
                },
            },
            unavailable: None,
        }
    }

    fn pk(s: &str) -> PoolKey {
        s.parse().unwrap()
    }

    #[test]
    fn rho_bound_rejected() {
        let spec = RegimeCompoundSpec {
            shape: shape(),
            pool_universe: vec![pk("a|z1|spot"), pk("b|z1|spot")],
            h_per_instance_day: 1.0,
            h_by_pool: [(pk("b|z1|spot"), 4.0)].into_iter().collect(),
            regime_chain: RegimeChainMode::Independent,
            rho: Rho::Value(0.5),
            market_h_per_instance_day: None,
            shock_severity_shared: false,
        };
        // h_M = 4, rho * h_M = 2 > 1 for pool a.
        assert!(RegimeCompound::new(spec.clone(), 1).is_err());
        let ok = RegimeCompoundSpec {
            rho: Rho::Max,
            ..spec
        };
        let p = RegimeCompound::new(ok, 1).unwrap();
        assert!((p.rho(&pk("a|z1|spot")).unwrap() - 0.25).abs() < 1e-12);
        assert_eq!(p.rho(&pk("b|z1|spot")), Some(1.0));
        assert_eq!(
            p.idiosyncratic_lambdas_per_s(&pk("b|z1|spot")),
            Some([0.0, 0.0])
        );
    }

    #[test]
    fn on_demand_pools_get_no_events() {
        let spec = RegimeCompoundSpec {
            shape: shape(),
            pool_universe: vec![pk("a|z1|on_demand"), pk("a|z1|spot")],
            h_per_instance_day: 50.0,
            h_by_pool: BTreeMap::new(),
            regime_chain: RegimeChainMode::Shared,
            rho: Rho::Value(0.0),
            market_h_per_instance_day: None,
            shock_severity_shared: false,
        };
        let mut p = RegimeCompound::new(spec, 3).unwrap();
        assert_eq!(
            p.declared_hazard_per_instance_day(&pk("a|z1|on_demand")),
            Some(0.0)
        );
        assert_eq!(
            p.declared_hazard_per_instance_day(&pk("a|z1|spot")),
            Some(50.0)
        );
        for _ in 0..1000 {
            let e = p.next().unwrap();
            assert_eq!(e.pool, pk("a|z1|spot"));
        }
    }
}
