//! Stand-ins for components owned by concurrent work, behind the spotlab-core traits.
//!
//! INTEGRATION TODO (spotlab_core::env): replace these with the
//! real environment processes, victim models, availability models and workload sources once they
//! merge. They are deliberately minimal but follow the frozen contracts (schemas §2.1, §0.5), so
//! the driver's behaviour does not change when the real ones are swapped in for the same inputs.

use std::collections::{BTreeMap, VecDeque};

use spotlab_core::{
    keyed_uniform, Availability, EnvironmentProcess, EventStream, InstanceId,
    InstanceSlot, KeyPart, LaunchDecision, LaunchKey, PoolEvent, PoolKey, Release, Severity, Time,
    VictimModel,
};


/// Environment process over a fixed list of pool events (failure-free = empty), sorted by
/// `(t, event_id)`.
pub struct ScriptedEnvironment {
    events: VecDeque<PoolEvent>,
}

impl ScriptedEnvironment {
    pub fn new(mut events: Vec<PoolEvent>) -> Self {
        events.sort_by(|a, b| a.t.total_cmp(&b.t).then(a.id.cmp(&b.id)));
        ScriptedEnvironment {
            events: events.into(),
        }
    }

    /// Like [`Self::new`] but keeps the given order (tests of the driver's own event_id sort).
    pub fn unsorted(events: Vec<PoolEvent>) -> Self {
        ScriptedEnvironment {
            events: events.into(),
        }
    }
}

impl EventStream for ScriptedEnvironment {
    type Event = PoolEvent;
    fn peek_time(&self) -> Option<Time> {
        self.events.front().map(|e| e.t)
    }
    fn next(&mut self) -> Option<PoolEvent> {
        self.events.pop_front()
    }
}

impl EnvironmentProcess for ScriptedEnvironment {
    fn declared_hazard_per_instance_day(&self, _pool: &PoolKey) -> Option<f64> {
        None
    }
}

/// Keyed victim mapping (arch §5.2 `fraction` / `count`, schemas §2.1 `cap_to`): U keyed by
/// `["victim", pool, key_ns, U(slot), U(event_id)]`.
#[derive(Default)]
pub struct KeyedVictim;

impl VictimModel for KeyedVictim {
    fn select(&mut self, ev: &PoolEvent, exposed: &[InstanceSlot], seed: u64) -> Vec<InstanceId> {
        let pool = ev.pool.to_string();
        let mut draws: Vec<(f64, InstanceId)> = exposed
            .iter()
            .map(|s| {
                let ns = s.key_ns.to_string();
                let u = keyed_uniform(
                    seed,
                    &[
                        KeyPart::S("victim"),
                        KeyPart::S(&pool),
                        KeyPart::S(&ns),
                        KeyPart::U(u64::from(s.slot)),
                        KeyPart::U(ev.id.0),
                    ],
                );
                (u, s.instance)
            })
            .collect();
        let mut hit: Vec<InstanceId> = match ev.severity {
            Severity::Fraction(f) => draws.iter().filter(|d| d.0 < f).map(|d| d.1).collect(),
            Severity::Count(n) | Severity::CapTo(n) => {
                let k = match ev.severity {
                    Severity::Count(_) => n as usize,
                    _ => draws.len().saturating_sub(n as usize),
                };
                draws.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                draws.iter().take(k).map(|d| d.1).collect()
            }
        };
        hit.sort();
        hit
    }

    fn crn_keys(&self) -> &'static str {
        "victim:(seed,pool,key_ns,slot,event_id)"
    }
}

/// Always available.
#[derive(Default)]
pub struct AlwaysAvailable;

impl Availability for AlwaysAvailable {
    fn on_event(&mut self, _ev: &PoolEvent) {}
    fn can_launch(&mut self, _t: Time, _key: &LaunchKey, _live: u32) -> LaunchDecision {
        LaunchDecision::Now
    }
}

/// Per-event unavailability windows `[t + lead, t + lead + unavailable_s)`, unioned per pool.
/// The kill time is not known to the availability model, so the window starts at the event time
/// plus `lead_s` (the run's nominal notice lead).
pub struct WindowedAvailability {
    lead_s: f64,
    windows: BTreeMap<PoolKey, Vec<(Time, Time)>>,
}

impl WindowedAvailability {
    pub fn new(lead_s: f64) -> Self {
        WindowedAvailability {
            lead_s,
            windows: BTreeMap::new(),
        }
    }
}

impl Availability for WindowedAvailability {
    fn on_event(&mut self, ev: &PoolEvent) {
        if let Some(u) = ev.unavailable_s {
            let a = ev.t + self.lead_s;
            self.windows.entry(ev.pool.clone()).or_default().push((a, a + u));
        }
    }

    fn can_launch(&mut self, t: Time, key: &LaunchKey, _live: u32) -> LaunchDecision {
        let Some(ws) = self.windows.get(&key.pool) else {
            return LaunchDecision::Now;
        };
        // Union of overlapping windows covering t.
        let mut until: Option<Time> = None;
        let mut changed = true;
        while changed {
            changed = false;
            let probe = until.unwrap_or(t);
            for &(a, b) in ws {
                if a <= probe && probe < b && until.is_none_or(|u| b > u) {
                    until = Some(b);
                    changed = true;
                }
            }
        }
        match until {
            Some(u) => LaunchDecision::Unavailable { until: u },
            None => LaunchDecision::Now,
        }
    }
}

/// In-memory open-loop source (tests).
pub struct VecSource {
    items: VecDeque<Release>,
}

impl VecSource {
    pub fn new(items: Vec<Release>) -> Self {
        VecSource {
            items: items.into(),
        }
    }
}

impl EventStream for VecSource {
    type Event = Release;
    fn peek_time(&self) -> Option<Time> {
        self.items.front().map(|r| r.t)
    }
    fn next(&mut self) -> Option<Release> {
        self.items.pop_front()
    }
}
