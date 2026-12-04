//! SPOTLAB: patch 18. Token-bucket edges and their event-driven projections.

use super::*;

const MIN_RESUME_BYTES: f64 = 1.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Burst,
    Base,
}

#[derive(Clone, Debug)]
pub(super) struct Bucket {
    max: f64,
    base: f64,
    burst: f64,
    mode: Mode,
    resume_at: f64,
    level: f64,
    updated_at: f64,
    usage: f64,
    /// Bytes credited since the last materialization.
    pub(super) moved: f64,
    boundary_at: Option<f64>,
    idle_resume_at: Option<f64>,
}

impl Bucket {
    fn level_at(&self, t: f64) -> f64 {
        (self.level + (self.base - self.usage) * (t - self.updated_at).max(0.0))
            .clamp(0.0, self.max)
    }

    fn integrate(&mut self, now: f64) {
        self.level =
            (self.level + (self.base * (now - self.updated_at) - self.moved)).clamp(0.0, self.max);
        self.updated_at = now;
        self.moved = 0.0;
        // The absolute event time can round either way. Snap to its
        // threshold when it is due, even if the clock rounded down.
        if self.boundary_at.is_some_and(|at| at <= now) {
            match self.mode {
                Mode::Burst => self.level = 0.0,
                Mode::Base => self.level = self.level.max(self.resume_at),
            }
        }
        if self.idle_resume_at.is_some_and(|at| at <= now) {
            self.level = self.level.max(self.resume_at);
        }
    }

    fn transition(&mut self) -> Option<f64> {
        match self.mode {
            Mode::Burst if self.level == 0.0 => {
                self.mode = Mode::Base;
                self.boundary_at = None;
                Some(self.base)
            }
            Mode::Base if self.level >= self.resume_at => {
                self.mode = Mode::Burst;
                self.boundary_at = None;
                self.idle_resume_at = None;
                Some(self.burst)
            }
            _ => None,
        }
    }
}

/// Use the exact event time when it is representable. At a large absolute
/// clock a positive delay can round to zero, so use the next float then.
fn event_time(now: f64, delay: f64) -> Option<f64> {
    let at = now + delay;
    let at = if delay > 0.0 && at == now {
        now.next_up()
    } else {
        at
    };
    at.is_finite().then_some(at)
}

impl Flows {
    /// Install or replace an edge's token bucket at the current flow clock.
    /// Rates are in bytes/s, capacity in bytes, and initial fill is a fraction.
    /// If the resume threshold is at most one byte, install a fixed base cap.
    pub fn set_bucket(&mut self, edge: EdgeId, base: f64, burst: f64, max: f64, initial_fill: f64) {
        assert!(base.is_finite() && base >= 0.0 && burst.is_finite() && burst >= base);
        assert!(max.is_finite() && max >= 0.0 && (0.0..=1.0).contains(&initial_fill));
        let resume_at = max.min(burst - base);
        // Settle under the old capacity before replacing the bucket or
        // enabling bucket event processing for the first time.
        self.drain_to(self.now);
        self.set_capacity(edge, base);
        if resume_at > MIN_RESUME_BYTES {
            let level = initial_fill * max;
            let mut bucket = Bucket {
                max,
                base,
                burst,
                mode: Mode::Burst,
                resume_at,
                level,
                updated_at: self.now,
                usage: 0.0,
                moved: 0.0,
                boundary_at: None,
                idle_resume_at: None,
            };
            bucket.transition();
            self.edges[edge].capacity = match bucket.mode {
                Mode::Burst => burst,
                Mode::Base => base,
            };
            self.buckets.insert(edge, bucket);
            self.bucket_mode = true;
            self.rates_dirty = true;
        }
    }

    /// Read an edge's level without changing live state. Times before the
    /// current clock resolve to the current level, since no history is kept.
    pub fn bucket_level_at(&self, edge: EdgeId, t: f64) -> Option<f64> {
        let bucket = self.buckets.get(&edge)?;
        if t <= self.now || (!self.rates_dirty && self.next_boundary().is_none_or(|at| t < at)) {
            return Some(bucket.level_at(t.max(self.now)));
        }
        let mut copy = self.clone();
        copy.step_until(t);
        Some(copy.buckets[&edge].level)
    }

    pub(super) fn next_boundary(&self) -> Option<f64> {
        [self.next_done_at, self.next_latency_at, self.next_bucket_at]
            .into_iter()
            .flatten()
            .min_by(f64::total_cmp)
    }

    pub(super) fn bucket_completion_at(t: &Transfer) -> Option<f64> {
        let delay = Self::time_to_done(t, 0.0)?;
        event_time(t.last_update, delay)
    }

    pub(super) fn schedule_bucket_boundaries(&mut self) {
        self.next_latency_at = self
            .in_flight
            .values()
            .filter(|t| t.latency_remaining > 0.0)
            .filter_map(|t| event_time(t.last_update, t.latency_remaining))
            .min_by(f64::total_cmp);
        for bucket in self.buckets.values_mut() {
            bucket.usage = 0.0;
        }
        for transfer in self.in_flight.values() {
            if transfer.latency_remaining == 0.0 && transfer.bytes_remaining > DONE_EPSILON_BYTES {
                for edge in &transfer.path {
                    if let Some(bucket) = self.buckets.get_mut(edge) {
                        bucket.usage += transfer.rate;
                    }
                }
            }
        }
        self.next_bucket_at = None;
        self.next_idle_resume_at = None;
        for (&edge, bucket) in &mut self.buckets {
            bucket.boundary_at = None;
            bucket.idle_resume_at = None;
            let net = bucket.usage - bucket.base;
            match bucket.mode {
                Mode::Burst if net > 0.0 => {
                    bucket.boundary_at = event_time(self.now, bucket.level / net);
                }
                Mode::Base if net < 0.0 => {
                    let at = event_time(self.now, (bucket.resume_at - bucket.level) / -net);
                    if self.edge_load[edge] == 0 {
                        bucket.idle_resume_at = at;
                    } else {
                        bucket.boundary_at = at;
                    }
                }
                _ => {}
            }
            if let Some(at) = bucket.idle_resume_at {
                self.next_idle_resume_at =
                    Some(self.next_idle_resume_at.map_or(at, |old| old.min(at)));
            }
            if let Some(at) = bucket.boundary_at {
                self.next_bucket_at = Some(self.next_bucket_at.map_or(at, |old| old.min(at)));
            }
        }
    }

    pub(super) fn settle_bucket_clock(&mut self) {
        if self.bucket_mode {
            self.step_until(self.now);
        }
    }

    pub(super) fn step_until(&mut self, target: f64) {
        if target < self.now || (target == self.now && self.rates_dirty) {
            return;
        }
        self.ensure_rates();
        while let Some(at) = self.next_boundary().filter(|&at| at <= target) {
            self.process_bucket_instant(at, true);
            self.rates_dirty = true;
            self.ensure_rates();
        }
        // A fast advance can leave progress lazy even when target == now.
        self.process_bucket_instant(target, false);
    }

    fn process_bucket_instant(&mut self, now: f64, finish: bool) {
        // Capture due completions from the outgoing allocation before
        // integration changes the transfer anchors and the bucket capacities.
        let mut done = Vec::new();
        if finish {
            done.extend(
                self.in_flight
                    .iter()
                    .filter(|(_, t)| Self::bucket_completion_at(t).is_some_and(|at| at <= now))
                    .map(|(id, t)| (t.owner, id.clone())),
            );
        }
        self.integrate(now);
        for (&edge, bucket) in &mut self.buckets {
            bucket.integrate(now);
            if let Some(capacity) = bucket.transition() {
                self.edges[edge].capacity = capacity;
                self.rates_dirty = true;
            }
        }
        done.sort_by(|a, b| a.1.cmp(&b.1));
        self.rates_dirty |= !done.is_empty();
        for (owner, id) in &done {
            let transfer = self.in_flight.remove(id).unwrap();
            self.record_completion(id, &transfer);
            self.completed.entry(*owner).or_default().insert(id.clone());
        }
        self.bucket_completions.extend(done);
    }
}

impl Flows {
    pub(super) fn project_bucket_completions(
        &self,
        select: &dyn Fn(&str, &Transfer) -> bool,
    ) -> Vec<(String, f64)> {
        let mut copy = self.clone();
        let mut selected: std::collections::BTreeSet<_> = self
            .in_flight
            .iter()
            .filter(|(id, t)| select(id, t))
            .map(|(id, _)| id.clone())
            .collect();
        let mut out = Vec::with_capacity(selected.len());
        while !selected.is_empty() {
            copy.ensure_rates();
            let Some(at) = copy.next_boundary() else {
                out.extend(selected.into_iter().map(|id| (id, f64::INFINITY)));
                break;
            };
            for (_, id) in copy.advance(at) {
                if selected.remove(&id) {
                    out.push((id, at));
                }
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    pub(super) fn project_bucket_admission(
        &self,
        at: f64,
        active: &dyn Fn(&str) -> bool,
        slots: usize,
        pending: &[PendingFlow],
    ) -> Vec<Admitted> {
        let mut copy = self.clone();
        copy.step_until(at.max(self.now));
        // The completions before admission hold no slots in the projection.
        copy.bucket_completions.clear();
        let mut out = vec![
            Admitted {
                enter: f64::INFINITY,
                flowing: f64::INFINITY,
                latency_left: 0.0,
                end: f64::INFINITY,
            };
            pending.len()
        ];
        let mut admitted = BTreeMap::new();
        let mut held = copy.in_flight.keys().filter(|id| active(id)).count();
        let mut next = 0;
        let mut unfinished = pending.len();
        while unfinished > 0 {
            while next < pending.len() && held < slots.max(1) {
                let p = &pending[next];
                let mut id = format!("{VIRTUAL_ID}{next:08}");
                while copy.contains(&id) {
                    id.push('_');
                }
                let now = copy.now;
                // Projections accept fractional byte counts and an explicit
                // class, unlike public submissions. Use the same insertion
                // path and apply those fields before allocating.
                copy.insert_transfer(
                    id.clone(),
                    Owner::Migration,
                    p.path.clone(),
                    p.bytes.max(0.0),
                    p.latency,
                    p.cap,
                    now,
                );
                let transfer = copy.in_flight.get_mut(&id).unwrap();
                transfer.class = p.class;
                transfer.deadline = p.deadline;
                admitted.insert(id, next);
                out[next].enter = now;
                // Latency starts at admission independently of the bandwidth
                // allocator. Report it as unpaid here so policies add setup once.
                if transfer.latency_remaining > 0.0 {
                    out[next].flowing = now;
                    out[next].latency_left = transfer.latency_remaining;
                }
                next += 1;
                held += 1;
            }
            copy.ensure_rates();
            for (id, &i) in &admitted {
                let t = &copy.in_flight[id];
                if out[i].flowing.is_infinite()
                    && (t.rate > 0.0
                        || (t.latency_remaining == 0.0 && t.bytes_remaining <= DONE_EPSILON_BYTES))
                {
                    out[i].flowing = copy.now;
                }
            }
            let Some(at) = copy.next_boundary() else {
                break;
            };
            for (_, id) in copy.advance(at) {
                if let Some(i) = admitted.remove(&id) {
                    out[i].flowing = out[i].flowing.min(at);
                    out[i].end = at;
                    unfinished -= 1;
                    held -= 1;
                } else if active(&id) {
                    held -= 1;
                }
            }
        }
        out
    }
}
