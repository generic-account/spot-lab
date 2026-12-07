//! Minimal test and failure-free components behind the spotlab-core traits.
//!
//! Environment processes, victim mappings and availability models of experiments come from
//! `spotlab_core::env` (see [`super::build::build_environment`]); this module keeps only
//!
//! * [`ScriptedEnvironment`]: a fixed event list (`process = "none"` = empty, and the
//!   test-only `scripted` process);
//! * [`VecSource`]: an in-memory open-loop workload (tests).

use std::collections::VecDeque;

mod policy_ctx;
pub use policy_ctx::{Act, MockCtx};

use spotlab_core::{EnvironmentProcess, EventStream, PoolEvent, PoolKey, Release, Time};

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
