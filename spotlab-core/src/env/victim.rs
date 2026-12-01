//! Victim mappings (arch §5.2, schemas §2.1).
//!
//! Each exposed instance gets the keyed draw
//! `U = keyed_uniform(seed, ["victim", pool, key_ns, U(slot), U(event_id)])` (schemas §0.5), so
//! two candidate fleets that share a (pool, key_ns, slot) see the same draw for every event (CRN).
//!
//! Severity semantics (schemas §2.1), common to both models:
//!
//! * `count(d)`: the `min(d, |exposed|)` instances with the lowest U are hit;
//! * `cap_to(c)`: `n_hit = max(0, |exposed| − c)`, lowest U first (`exposed` already excludes
//!   noticed instances; the driver filters).
//!
//! The models differ only for `fraction(f)`:
//!
//! * [`FractionVictim`]: hit iff U < f (independent thinning);
//! * [`CountVictim`]: exactly `n = ⌊f·|exposed|⌋ + 1{u_r < frac(f·|exposed|)}` victims, lowest U
//!   first, with `u_r = keyed_uniform(seed, ["victim_round", pool, U(event_id)])` (stochastic
//!   rounding keeps E[n] = f·|exposed|, so hazards match the fraction model).
//!
//! Ties in U (probability ~2⁻⁵³) are broken by instance id. Victims are returned sorted by
//! instance id.

use crate::keyhash::{keyed_uniform, KeyPart};
use crate::traits::VictimModel;
use crate::types::{InstanceId, InstanceSlot, KeyNs, PoolEvent, Role, Severity};

/// Canonical `KeyNs` string without allocation.
pub fn key_ns_str(ns: KeyNs) -> &'static str {
    match ns {
        KeyNs::Active(Role::Aggregated) => "active:aggregated",
        KeyNs::Active(Role::Prefill) => "active:prefill",
        KeyNs::Active(Role::Decode) => "active:decode",
        KeyNs::Standby(Role::Aggregated) => "standby:aggregated",
        KeyNs::Standby(Role::Prefill) => "standby:prefill",
        KeyNs::Standby(Role::Decode) => "standby:decode",
    }
}

/// `keyed_uniform(seed, ["victim", pool, key_ns, U(slot), U(event_id)])`, pool preformatted.
pub fn victim_uniform_raw(seed: u64, pool: &str, key_ns: KeyNs, slot: u32, event_id: u64) -> f64 {
    keyed_uniform(
        seed,
        &[
            KeyPart::S("victim"),
            KeyPart::S(pool),
            KeyPart::S(key_ns_str(key_ns)),
            KeyPart::U(u64::from(slot)),
            KeyPart::U(event_id),
        ],
    )
}

/// The victim draw of schemas §0.5 for one slot and event.
pub fn victim_uniform(seed: u64, slot: &InstanceSlot, event_id: u64) -> f64 {
    victim_uniform_raw(
        seed,
        &slot.pool.to_string(),
        slot.key_ns,
        slot.slot,
        event_id,
    )
}

/// Victim draws of every exposed slot, each keyed by its own pool (normally `ev.pool`).
fn draws(ev: &PoolEvent, exposed: &[InstanceSlot], seed: u64) -> Vec<(f64, InstanceId)> {
    let ev_pool = ev.pool.to_string();
    exposed
        .iter()
        .map(|s| {
            let u = if s.pool == ev.pool {
                victim_uniform_raw(seed, &ev_pool, s.key_ns, s.slot, ev.id.0)
            } else {
                victim_uniform(seed, s, ev.id.0)
            };
            (u, s.instance)
        })
        .collect()
}

/// Stochastic-rounding draw of [`CountVictim`] for fraction events.
pub fn victim_round_uniform(seed: u64, ev: &PoolEvent) -> f64 {
    let pool = ev.pool.to_string();
    keyed_uniform(
        seed,
        &[
            KeyPart::S("victim_round"),
            KeyPart::S(&pool),
            KeyPart::U(ev.id.0),
        ],
    )
}

pub const VICTIM_CRN_KEYS: &str = "victim:[rep_seed,\"victim\",pool,key_ns,U(slot),U(event_id)]";
pub const COUNT_VICTIM_CRN_KEYS: &str =
    "victim:[rep_seed,\"victim\",pool,key_ns,U(slot),U(event_id)]; \
     fraction rounding:[rep_seed,\"victim_round\",pool,U(event_id)]";

/// The `n` lowest-U instances, sorted by instance id.
fn lowest_n(ev: &PoolEvent, exposed: &[InstanceSlot], seed: u64, n: usize) -> Vec<InstanceId> {
    if n == 0 {
        return Vec::new();
    }
    let mut us = draws(ev, exposed, seed);
    us.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut out: Vec<InstanceId> = us.into_iter().take(n).map(|(_, i)| i).collect();
    out.sort();
    out
}

/// Number of victims of a `fraction` event: (event, |exposed|, f, seed) -> n.
type FractionCount = fn(&PoolEvent, usize, f64, u64) -> usize;

fn select_common(
    ev: &PoolEvent,
    exposed: &[InstanceSlot],
    seed: u64,
    fraction_count: Option<FractionCount>,
) -> Vec<InstanceId> {
    match ev.severity {
        Severity::Count(d) => lowest_n(ev, exposed, seed, (d as usize).min(exposed.len())),
        Severity::CapTo(c) => lowest_n(ev, exposed, seed, exposed.len().saturating_sub(c as usize)),
        Severity::Fraction(f) => match fraction_count {
            Some(nf) => lowest_n(ev, exposed, seed, nf(ev, exposed.len(), f, seed)),
            None => {
                let mut out: Vec<InstanceId> = draws(ev, exposed, seed)
                    .into_iter()
                    .filter(|(u, _)| *u < f)
                    .map(|(_, i)| i)
                    .collect();
                out.sort();
                out
            }
        },
    }
}

/// `fraction` victim mapping: hit iff U < f.
#[derive(Clone, Copy, Debug, Default)]
pub struct FractionVictim;

impl VictimModel for FractionVictim {
    fn select(&mut self, ev: &PoolEvent, exposed: &[InstanceSlot], seed: u64) -> Vec<InstanceId> {
        select_common(ev, exposed, seed, None)
    }

    fn crn_keys(&self) -> &'static str {
        VICTIM_CRN_KEYS
    }
}

/// `count` victim mapping: a fixed number of victims, lowest U first.
#[derive(Clone, Copy, Debug, Default)]
pub struct CountVictim;

fn rounded_count(ev: &PoolEvent, n_exposed: usize, f: f64, seed: u64) -> usize {
    let x = f.clamp(0.0, 1.0) * n_exposed as f64;
    let fl = x.floor();
    let extra = usize::from(x > fl && victim_round_uniform(seed, ev) < x - fl);
    (fl as usize + extra).min(n_exposed)
}

impl VictimModel for CountVictim {
    fn select(&mut self, ev: &PoolEvent, exposed: &[InstanceSlot], seed: u64) -> Vec<InstanceId> {
        select_common(ev, exposed, seed, Some(rounded_count))
    }

    fn crn_keys(&self) -> &'static str {
        COUNT_VICTIM_CRN_KEYS
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{EventId, PoolKey};

    fn slots(pool: &PoolKey, n: u32) -> Vec<InstanceSlot> {
        (0..n)
            .map(|i| InstanceSlot {
                instance: InstanceId(100 + u64::from(i)),
                pool: pool.clone(),
                key_ns: KeyNs::Active(Role::Aggregated),
                slot: i,
                age_s: 0.0,
            })
            .collect()
    }

    fn ev(pool: &PoolKey, id: u64, s: Severity) -> PoolEvent {
        PoolEvent {
            id: EventId(id),
            t: 0.0,
            pool: pool.clone(),
            severity: s,
            unavailable_s: None,
            shock_id: None,
        }
    }

    #[test]
    fn schema_vector_victim_draw() {
        let pool: PoolKey = "p5.48xlarge|use1-az1|spot".parse().unwrap();
        let s = InstanceSlot {
            instance: InstanceId(0),
            pool,
            key_ns: KeyNs::Active(Role::Aggregated),
            slot: 3,
            age_s: 0.0,
        };
        assert_eq!(victim_uniform(42, &s, 17), 0.1727044302798817);
    }

    #[test]
    fn count_and_cap_semantics() {
        let pool: PoolKey = "x|z|spot".parse().unwrap();
        let ex = slots(&pool, 10);
        for id in 0..200 {
            let mut v = FractionVictim;
            assert_eq!(
                v.select(&ev(&pool, id, Severity::Count(3)), &ex, 9).len(),
                3
            );
            assert_eq!(
                v.select(&ev(&pool, id, Severity::Count(30)), &ex, 9).len(),
                10
            );
            assert_eq!(
                v.select(&ev(&pool, id, Severity::CapTo(7)), &ex, 9).len(),
                3
            );
            assert_eq!(
                v.select(&ev(&pool, id, Severity::CapTo(70)), &ex, 9).len(),
                0
            );
            // count(d) victims are a prefix of count(d+1) victims (same U order).
            let a = v.select(&ev(&pool, id, Severity::Count(2)), &ex, 9);
            let b = v.select(&ev(&pool, id, Severity::Count(3)), &ex, 9);
            assert!(a.iter().all(|x| b.contains(x)));
        }
    }

    #[test]
    fn count_victim_fraction_mean() {
        let pool: PoolKey = "x|z|spot".parse().unwrap();
        let ex = slots(&pool, 7);
        let mut tot = 0usize;
        let n = 20_000u64;
        for id in 0..n {
            tot += CountVictim
                .select(&ev(&pool, id, Severity::Fraction(0.3)), &ex, 5)
                .len();
        }
        let mean = tot as f64 / n as f64;
        assert!((mean - 2.1).abs() < 0.02, "{mean}");
    }
}
