//! Availability models (arch §5.2, schemas §7).
//!
//! * [`AlwaysAvailable`]: every launch proceeds now.
//! * [`Windowed`]: per-event unavailability windows, unioned when they overlap, plus a keyed
//!   launch-success draw per market (spot / on-demand fallback) and the `cap_to` capacity cap.
//!
//! `Windowed` details:
//!
//! * A pool event opens the window `[start, t_s + lead + d)` in its pool, where `lead` is the
//!   configured nominal notice lead (`unavailable_s` is measured from the kill time, schemas
//!   §2.1), `start` is `t_s` ([`WindowStart::Event`], default: launches at notice time also meet
//!   the unavailability) or `t_s + lead` ([`WindowStart::Kill`]), and `d` is the event's `unavailable_s` or, when that is null, a draw from the fallback
//!   distribution (fit `params.unavailable`) keyed per (pool, event):
//!   `keyed_uniform(rep_seed, ["unavail", pool, U(event_id)])`, picking the sample at
//!   `⌊u · n⌋`. Every event opens its window, whether or not it hits our fleet (exogenous, CRN).
//! * A `cap_to(c)` event sets the pool's capacity to c; with `respect_cap`, a launch while
//!   `live_in_pool >= c` is refused until `t + retry_s`.
//! * Otherwise the launch family `u = keyed_uniform(key.seed, ["launch", pool, key_ns, U(slot),
//!   U(attempt)])` (schemas §0.5) decides: `u < p_available` launches (now, or at
//!   `t + delay_s`), else `Unavailable { until: t + retry_s }`. Parameters are per market, which
//!   models on-demand fallback availability and delay.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::CoreError;
use crate::keyhash::{keyed_uniform, KeyPart};
use crate::traits::Availability;
use crate::types::{LaunchDecision, LaunchKey, Market, PoolEvent, PoolKey, Severity, Time};

/// Launch success probability and delay for one market.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LaunchParams {
    pub p_available: f64,
    pub delay_s: f64,
    /// Retry horizon reported in `Unavailable { until }` for a failed draw or a full cap.
    pub retry_s: f64,
}

impl Default for LaunchParams {
    fn default() -> Self {
        LaunchParams {
            p_available: 1.0,
            delay_s: 0.0,
            retry_s: 60.0,
        }
    }
}

impl LaunchParams {
    fn validate(&self, field: &str) -> Result<(), CoreError> {
        if !(0.0..=1.0).contains(&self.p_available) {
            return Err(CoreError::invalid(
                format!("{field}.p_available"),
                format!("{}", self.p_available),
            ));
        }
        if !(self.delay_s >= 0.0 && self.delay_s.is_finite()) {
            return Err(CoreError::invalid(
                format!("{field}.delay_s"),
                format!("{}", self.delay_s),
            ));
        }
        if !(self.retry_s > 0.0 && self.retry_s.is_finite()) {
            return Err(CoreError::invalid(
                format!("{field}.retry_s"),
                format!("{}", self.retry_s),
            ));
        }
        Ok(())
    }
}

/// Unavailability duration used when an event's `unavailable_s` is null.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnavailFallback {
    #[default]
    None,
    /// Empirical samples (seconds), e.g. fit `params.unavailable.samples_s`.
    Empirical(Vec<f64>),
}

impl UnavailFallback {
    /// From fit `params.unavailable` (`dist = "none" | "empirical"`).
    pub fn from_fit(u: Option<&super::fit::UnavailableParams>) -> Result<Self, CoreError> {
        match u {
            None => Ok(UnavailFallback::None),
            Some(p) => match p.dist.as_str() {
                "none" => Ok(UnavailFallback::None),
                "empirical" if !p.samples_s.is_empty() => {
                    Ok(UnavailFallback::Empirical(p.samples_s.clone()))
                }
                "empirical" => Err(CoreError::invalid("unavailable.samples_s", "empty")),
                other => Err(CoreError::UnknownImpl {
                    component: "unavailable.dist",
                    name: other.into(),
                }),
            },
        }
    }
}

/// Where an unavailability window opens (its end is always `t_s + lead + d`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowStart {
    /// At the event time `t_s` (the notice): replacements launched during the notice are refused.
    #[default]
    Event,
    /// At the nominal kill time `t_s + lead`.
    Kill,
}

impl std::str::FromStr for WindowStart {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "event" => Ok(WindowStart::Event),
            "kill" => Ok(WindowStart::Kill),
            o => Err(format!("window_start {o:?}: expected \"event\" or \"kill\"")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WindowedSpec {
    /// Nominal notice lead: windows end at `t_s + nominal_lead_s + d`.
    pub nominal_lead_s: f64,
    #[serde(default)]
    pub window_start: WindowStart,
    #[serde(default)]
    pub fallback: UnavailFallback,
    #[serde(default)]
    pub spot: LaunchParams,
    #[serde(default)]
    pub on_demand: LaunchParams,
    #[serde(default = "yes")]
    pub respect_cap: bool,
}

fn yes() -> bool {
    true
}

/// Every launch proceeds now.
#[derive(Clone, Copy, Debug, Default)]
pub struct AlwaysAvailable;

impl Availability for AlwaysAvailable {
    fn on_event(&mut self, _ev: &PoolEvent) {}

    fn can_launch(&mut self, _t: Time, _key: &LaunchKey, _live_in_pool: u32) -> LaunchDecision {
        LaunchDecision::Now
    }
}

/// Per-event unavailability windows (see module docs).
#[derive(Clone, Debug)]
pub struct Windowed {
    seed: u64,
    spec: WindowedSpec,
    /// Disjoint, sorted `[start, end)` per pool.
    windows: BTreeMap<PoolKey, Vec<(f64, f64)>>,
    caps: BTreeMap<PoolKey, u32>,
}

/// `keyed_uniform(rep_seed, ["unavail", pool, U(event_id)])`.
pub fn unavail_uniform(seed: u64, pool: &PoolKey, event_id: u64) -> f64 {
    let p = pool.to_string();
    keyed_uniform(
        seed,
        &[KeyPart::S("unavail"), KeyPart::S(&p), KeyPart::U(event_id)],
    )
}

/// `keyed_uniform(seed, ["launch", pool, key_ns, U(slot), U(attempt)])`.
pub fn launch_uniform(key: &LaunchKey) -> f64 {
    let p = key.pool.to_string();
    let ns = key.key_ns.to_string();
    keyed_uniform(
        key.seed,
        &[
            KeyPart::S("launch"),
            KeyPart::S(&p),
            KeyPart::S(&ns),
            KeyPart::U(u64::from(key.slot)),
            KeyPart::U(u64::from(key.attempt)),
        ],
    )
}

impl Windowed {
    /// `rep_seed` keys the fallback-duration draws.
    pub fn new(spec: WindowedSpec, rep_seed: u64) -> Result<Self, CoreError> {
        if !(spec.nominal_lead_s >= 0.0 && spec.nominal_lead_s.is_finite()) {
            return Err(CoreError::invalid(
                "nominal_lead_s",
                format!("{}", spec.nominal_lead_s),
            ));
        }
        if let UnavailFallback::Empirical(s) = &spec.fallback {
            if s.is_empty() || s.iter().any(|x| !(*x >= 0.0 && x.is_finite())) {
                return Err(CoreError::invalid(
                    "unavailable.samples_s",
                    "must be non-empty, finite, >= 0",
                ));
            }
        }
        spec.spot.validate("spot")?;
        spec.on_demand.validate("on_demand")?;
        Ok(Windowed {
            seed: rep_seed,
            spec,
            windows: BTreeMap::new(),
            caps: BTreeMap::new(),
        })
    }

    fn duration(&self, ev: &PoolEvent) -> f64 {
        if let Some(d) = ev.unavailable_s {
            return d.max(0.0);
        }
        match &self.spec.fallback {
            UnavailFallback::None => 0.0,
            UnavailFallback::Empirical(s) => {
                let u = unavail_uniform(self.seed, &ev.pool, ev.id.0);
                s[((u * s.len() as f64) as usize).min(s.len() - 1)]
            }
        }
    }

    /// Current unavailability windows of `pool` (disjoint, sorted).
    pub fn windows(&self, pool: &PoolKey) -> &[(f64, f64)] {
        self.windows.get(pool).map_or(&[], Vec::as_slice)
    }

    /// End of the window containing `t`, if any.
    pub fn unavailable_until(&self, pool: &PoolKey, t: Time) -> Option<Time> {
        self.windows(pool)
            .iter()
            .find(|(s, e)| *s <= t && t < *e)
            .map(|(_, e)| *e)
    }
}

/// Insert `[s, e)` into a sorted disjoint list, merging overlaps (and touching intervals).
fn insert_union(ws: &mut Vec<(f64, f64)>, mut s: f64, mut e: f64) {
    let mut out = Vec::with_capacity(ws.len() + 1);
    let mut placed = false;
    for &(a, b) in ws.iter() {
        if b < s {
            out.push((a, b));
        } else if e < a {
            if !placed {
                out.push((s, e));
                placed = true;
            }
            out.push((a, b));
        } else {
            s = s.min(a);
            e = e.max(b);
        }
    }
    if !placed {
        out.push((s, e));
    }
    *ws = out;
}

impl Availability for Windowed {
    fn on_event(&mut self, ev: &PoolEvent) {
        if let Severity::CapTo(c) = ev.severity {
            self.caps.insert(ev.pool.clone(), c);
        }
        let d = self.duration(ev);
        if d > 0.0 {
            let end = ev.t + self.spec.nominal_lead_s + d;
            let s = match self.spec.window_start {
                WindowStart::Event => ev.t,
                WindowStart::Kill => ev.t + self.spec.nominal_lead_s,
            };
            let ws = self.windows.entry(ev.pool.clone()).or_default();
            // Drop windows that ended before this event (time only moves forward).
            ws.retain(|&(_, e)| e > ev.t);
            insert_union(ws, s, end);
        }
    }

    fn can_launch(&mut self, t: Time, key: &LaunchKey, live_in_pool: u32) -> LaunchDecision {
        if let Some(until) = self.unavailable_until(&key.pool, t) {
            return LaunchDecision::Unavailable { until };
        }
        let params = match key.pool.market {
            Market::Spot => self.spec.spot,
            Market::OnDemand => self.spec.on_demand,
        };
        if self.spec.respect_cap {
            if let Some(&c) = self.caps.get(&key.pool) {
                if live_in_pool >= c {
                    return LaunchDecision::Unavailable {
                        until: t + params.retry_s,
                    };
                }
            }
        }
        if params.p_available >= 1.0 || launch_uniform(key) < params.p_available {
            if params.delay_s > 0.0 {
                LaunchDecision::At(t + params.delay_s)
            } else {
                LaunchDecision::Now
            }
        } else {
            LaunchDecision::Unavailable {
                until: t + params.retry_s,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{EventId, KeyNs, Role};

    fn ev(pool: &PoolKey, id: u64, t: f64, un: Option<f64>, s: Severity) -> PoolEvent {
        PoolEvent {
            id: EventId(id),
            t,
            pool: pool.clone(),
            severity: s,
            unavailable_s: un,
            shock_id: None,
        }
    }

    fn key(pool: &PoolKey, attempt: u32) -> LaunchKey {
        LaunchKey {
            seed: 3,
            pool: pool.clone(),
            key_ns: KeyNs::Active(Role::Aggregated),
            slot: 0,
            attempt,
        }
    }

    #[test]
    fn union_of_windows() {
        let mut ws = vec![];
        insert_union(&mut ws, 10.0, 20.0);
        insert_union(&mut ws, 30.0, 40.0);
        insert_union(&mut ws, 15.0, 32.0);
        assert_eq!(ws, vec![(10.0, 40.0)]);
        insert_union(&mut ws, 0.0, 5.0);
        insert_union(&mut ws, 50.0, 60.0);
        assert_eq!(ws, vec![(0.0, 5.0), (10.0, 40.0), (50.0, 60.0)]);
    }

    #[test]
    fn windows_from_events_and_fallback() {
        let p: PoolKey = "a|z|spot".parse().unwrap();
        let spec = WindowedSpec {
            nominal_lead_s: 120.0,
            window_start: WindowStart::Kill,
            fallback: UnavailFallback::Empirical(vec![500.0]),
            spot: LaunchParams::default(),
            on_demand: LaunchParams::default(),
            respect_cap: true,
        };
        let mut w = Windowed::new(spec, 9).unwrap();
        w.on_event(&ev(&p, 1, 1000.0, Some(100.0), Severity::Count(1)));
        w.on_event(&ev(&p, 2, 1050.0, None, Severity::Count(1)));
        // [1120, 1220) ∪ [1170, 1670) = [1120, 1670)
        assert_eq!(w.windows(&p), &[(1120.0, 1670.0)]);
        assert_eq!(w.can_launch(1100.0, &key(&p, 0), 0), LaunchDecision::Now);
        assert_eq!(
            w.can_launch(1300.0, &key(&p, 0), 0),
            LaunchDecision::Unavailable { until: 1670.0 }
        );
        assert_eq!(w.can_launch(1670.0, &key(&p, 0), 0), LaunchDecision::Now);
        w.on_event(&ev(&p, 3, 2000.0, None, Severity::CapTo(2)));
        // The cap event's own fallback window [2120, 2620) has ended by 2900.
        assert_eq!(
            w.can_launch(2900.0, &key(&p, 0), 2),
            LaunchDecision::Unavailable { until: 2960.0 }
        );
        assert_eq!(w.can_launch(2900.0, &key(&p, 0), 1), LaunchDecision::Now);
    }

    /// Review finding 3: with the default `window_start = event` the window opens at the notice,
    /// so a replacement launched during the notice is refused; `kill` keeps the old start.
    #[test]
    fn window_start_event_vs_kill() {
        let p: PoolKey = "a|z|spot".parse().unwrap();
        let mk = |ws| {
            let spec = WindowedSpec {
                nominal_lead_s: 120.0,
                window_start: ws,
                fallback: UnavailFallback::None,
                spot: LaunchParams::default(),
                on_demand: LaunchParams::default(),
                respect_cap: true,
            };
            let mut w = Windowed::new(spec, 9).unwrap();
            w.on_event(&ev(&p, 1, 1000.0, Some(300.0), Severity::Count(1)));
            w
        };
        let mut w = mk(WindowStart::default());
        assert_eq!(w.windows(&p), &[(1000.0, 1420.0)]);
        assert_eq!(
            w.can_launch(1000.0, &key(&p, 0), 0),
            LaunchDecision::Unavailable { until: 1420.0 }
        );
        let mut w = mk(WindowStart::Kill);
        assert_eq!(w.windows(&p), &[(1120.0, 1420.0)]);
        assert_eq!(w.can_launch(1000.0, &key(&p, 0), 0), LaunchDecision::Now);
        assert_eq!("kill".parse::<WindowStart>(), Ok(WindowStart::Kill));
        assert!("x".parse::<WindowStart>().is_err());
    }

    #[test]
    fn on_demand_fallback_probability_and_delay() {
        let p: PoolKey = "a|z|on_demand".parse().unwrap();
        let spec = WindowedSpec {
            nominal_lead_s: 0.0,
            window_start: WindowStart::default(),
            fallback: UnavailFallback::None,
            spot: LaunchParams::default(),
            on_demand: LaunchParams {
                p_available: 0.7,
                delay_s: 30.0,
                retry_s: 300.0,
            },
            respect_cap: true,
        };
        let mut w = Windowed::new(spec, 0).unwrap();
        let n = 10_000;
        let mut ok = 0;
        for a in 0..n {
            match w.can_launch(10.0, &key(&p, a), 0) {
                LaunchDecision::At(t) => {
                    assert_eq!(t, 40.0);
                    ok += 1;
                }
                LaunchDecision::Unavailable { until } => assert_eq!(until, 310.0),
                LaunchDecision::Now => panic!("delay expected"),
            }
        }
        let frac = f64::from(ok) / f64::from(n);
        assert!((frac - 0.7).abs() < 0.02, "{frac}");
    }
}
