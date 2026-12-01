//! `EventConditioned(k, t₀)`: one injected shock with exactly k victims at t₀ (arch §6.4).
//!
//! The shock is emitted as one `count` event per pool of its victim composition (all at t₀,
//! sharing `shock_id`), so with any victim model of [`crate::env::victim`] exactly
//! `min(count_p, |exposed_p|)` instances of pool p are hit, lowest victim-U first. The event id
//! is the injected-event family `key_hash(rep_seed, ["ec", U(k), U(j)])` (schemas §0.5), j being
//! the t₀ draw index; it is unique per pool (event ids are keyed per pool) and doubles as the
//! `shock_id`.
//!
//! Helpers draw the other event-conditioned quantities from their registered families:
//! [`ec_t0`] (`"t0"`), [`ec_pick_composition`] (`"ec_victims"`) and [`ec_age`] (`"ec_age"`).

use std::collections::BTreeMap;

use crate::error::CoreError;
use crate::keyhash::{key_hash, keyed_uniform, KeyPart};
use crate::traits::{EnvironmentProcess, EventStream};
use crate::types::{EventId, PoolEvent, PoolKey, Severity, Time};

/// `key_hash(rep_seed, ["ec", U(k), U(j)])`.
pub fn ec_event_id(rep_seed: u64, k: u32, j: u32) -> u64 {
    key_hash(
        rep_seed,
        &[
            KeyPart::S("ec"),
            KeyPart::U(u64::from(k)),
            KeyPart::U(u64::from(j)),
        ],
    )
}

/// t₀ uniform on `[lo, hi)`: `lo + keyed_uniform(rep_seed, ["t0", U(k), U(j)]) · (hi − lo)`.
pub fn ec_t0(rep_seed: u64, k: u32, j: u32, lo: Time, hi: Time) -> Time {
    let u = keyed_uniform(
        rep_seed,
        &[
            KeyPart::S("t0"),
            KeyPart::U(u64::from(k)),
            KeyPart::U(u64::from(j)),
        ],
    );
    lo + u * (hi - lo)
}

/// Picks one weighted victim composition by inverse CDF on
/// `keyed_uniform(rep_seed, ["ec_victims", U(k), U(j)])`. Options are taken in the given order.
pub fn ec_pick_composition<T>(rep_seed: u64, k: u32, j: u32, options: &[(T, f64)]) -> Option<&T> {
    let total: f64 = options.iter().map(|(_, w)| w.max(0.0)).sum();
    if total.is_nan() || total <= 0.0 {
        return None;
    }
    let u = keyed_uniform(
        rep_seed,
        &[
            KeyPart::S("ec_victims"),
            KeyPart::U(u64::from(k)),
            KeyPart::U(u64::from(j)),
        ],
    );
    let target = u * total;
    let mut acc = 0.0;
    for (t, w) in options {
        acc += w.max(0.0);
        if target < acc {
            return Some(t);
        }
    }
    options.iter().rev().find(|(_, w)| *w > 0.0).map(|(t, _)| t)
}

/// Age of victim v drawn from an empirical stationary age-at-kill sample (e.g.
/// [`crate::traits::ReferenceStats::age_at_kill_s`]): the order statistic at
/// `⌊keyed_uniform(rep_seed, ["ec_age", U(k), U(j), U(v)]) · n⌋` of the sorted sample.
pub fn ec_age(rep_seed: u64, k: u32, j: u32, v: u32, sorted_ages: &[f64]) -> Option<f64> {
    if sorted_ages.is_empty() {
        return None;
    }
    let u = keyed_uniform(
        rep_seed,
        &[
            KeyPart::S("ec_age"),
            KeyPart::U(u64::from(k)),
            KeyPart::U(u64::from(j)),
            KeyPart::U(u64::from(v)),
        ],
    );
    let i = ((u * sorted_ages.len() as f64) as usize).min(sorted_ages.len() - 1);
    Some(sorted_ages[i])
}

/// One injected shock with exactly k victims at t₀.
#[derive(Clone, Debug)]
pub struct EventConditioned {
    k: u32,
    events: Vec<PoolEvent>,
    pos: usize,
}

impl EventConditioned {
    /// `composition`: victims per pool, summing to k (> 0).
    pub fn new(
        rep_seed: u64,
        k: u32,
        j: u32,
        t0: Time,
        composition: &BTreeMap<PoolKey, u32>,
    ) -> Result<Self, CoreError> {
        let total: u32 = composition.values().sum();
        if k == 0 || total != k {
            return Err(CoreError::invalid(
                "event_conditioned.composition",
                format!("victims per pool sum to {total}, expected k = {k} > 0"),
            ));
        }
        if !(t0 >= 0.0 && t0.is_finite()) {
            return Err(CoreError::invalid("event_conditioned.t0", format!("{t0}")));
        }
        let id = ec_event_id(rep_seed, k, j);
        let events = composition
            .iter()
            .filter(|(_, &n)| n > 0)
            .map(|(p, &n)| PoolEvent {
                id: EventId(id),
                t: t0,
                pool: p.clone(),
                severity: Severity::Count(n),
                unavailable_s: None,
                shock_id: Some(id),
            })
            .collect();
        Ok(EventConditioned { k, events, pos: 0 })
    }

    /// Single-pool shock.
    pub fn single_pool(
        rep_seed: u64,
        k: u32,
        j: u32,
        t0: Time,
        pool: PoolKey,
    ) -> Result<Self, CoreError> {
        Self::new(rep_seed, k, j, t0, &[(pool, k)].into_iter().collect())
    }

    pub fn k(&self) -> u32 {
        self.k
    }

    pub fn events(&self) -> &[PoolEvent] {
        &self.events
    }
}

impl EventStream for EventConditioned {
    type Event = PoolEvent;

    fn peek_time(&self) -> Option<Time> {
        self.events.get(self.pos).map(|e| e.t)
    }

    fn next(&mut self) -> Option<PoolEvent> {
        let e = self.events.get(self.pos).cloned();
        self.pos += usize::from(e.is_some());
        e
    }
}

impl EnvironmentProcess for EventConditioned {
    fn declared_hazard_per_instance_day(&self, _pool: &PoolKey) -> Option<f64> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::victim::FractionVictim;
    use crate::traits::VictimModel;
    use crate::types::{InstanceId, InstanceSlot, KeyNs, Role};

    #[test]
    fn exactly_k_victims() {
        let a: PoolKey = "a|z|spot".parse().unwrap();
        let b: PoolKey = "b|z|spot".parse().unwrap();
        let comp: BTreeMap<_, _> = [(a.clone(), 2), (b.clone(), 1)].into_iter().collect();
        let mut ec = EventConditioned::new(11, 3, 4, 500.0, &comp).unwrap();
        assert_eq!(ec.peek_time(), Some(500.0));
        let mut fleet = Vec::new();
        for (i, p) in [&a, &a, &a, &b, &b].iter().enumerate() {
            fleet.push(InstanceSlot {
                instance: InstanceId(i as u64),
                pool: (*p).clone(),
                key_ns: KeyNs::Active(Role::Decode),
                slot: i as u32,
                age_s: 0.0,
            });
        }
        let mut total = 0;
        while let Some(e) = ec.next() {
            assert_eq!(e.id.0, ec_event_id(11, 3, 4));
            let ex: Vec<_> = fleet.iter().filter(|s| s.pool == e.pool).cloned().collect();
            total += FractionVictim.select(&e, &ex, 11).len();
        }
        assert_eq!(total, 3);
        assert!(EventConditioned::new(1, 2, 0, 0.0, &comp).is_err());
    }

    #[test]
    fn helpers_are_keyed() {
        let t = ec_t0(5, 2, 7, 100.0, 200.0);
        assert!((100.0..200.0).contains(&t));
        assert_eq!(t, ec_t0(5, 2, 7, 100.0, 200.0));
        let opts = [("x", 1.0), ("y", 0.0), ("z", 3.0)];
        let picks: Vec<_> = (0..400)
            .map(|j| *ec_pick_composition(1, 2, j, &opts).unwrap())
            .collect();
        assert!(!picks.contains(&"y"));
        let nz = picks.iter().filter(|p| **p == "z").count();
        assert!((250..350).contains(&nz), "{nz}");
        let ages = [1.0, 2.0, 3.0];
        assert!(ages.contains(&ec_age(1, 2, 3, 0, &ages).unwrap()));
    }
}
