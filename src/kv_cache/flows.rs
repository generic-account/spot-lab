//! Byte transfers over a graph of directed, capacity-limited edges.
//!
//! A transfer moves `bytes` along a path (a list of edges). Every edge's
//! capacity is shared among the transfers crossing it by max-min fairness
//! (progressive filling): the most contended edge fixes its transfers'
//! rate first, the residual capacity is shared among the rest, and so on.
//! Rates are recomputed whenever the set of in-flight transfers changes;
//! between changes each transfer drains at its rate. An optional fixed
//! latency is paid before bytes flow. A transfer may also have a private
//! rate cap, mathematically an extra edge used by that transfer alone; this
//! models how many drives one striped access can use while a separate graph
//! edge enforces the store's aggregate throughput.
//!
//! Event-driven: `next_completion_delay` says when the next transfer
//! finishes under the current rates; `advance(now)` drains everything to
//! `now` and returns what completed. Completions are also queued per owner
//! (a worker, or the hand-off path) so a worker that did not drive the
//! advance can still collect its own.

use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, HashMap, HashSet};

mod buckets;
use buckets::Bucket;

pub type EdgeId = usize;

/// Below this many bytes a transfer counts as done (float drift).
const DONE_EPSILON_BYTES: f64 = 1e-6;
/// A remainder that would drain in less than this counts as done: an event
/// scheduled that soon lands at the same instant in floating point and
/// would never move it. Floor of the tolerance; see [`Flows::done_eps`],
/// which widens it to the resolution of the clock at the current time.
const DONE_EPSILON_SECONDS: f64 = 1e-12;

/// Who a transfer belongs to: which completion queue it lands in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Owner {
    /// A worker's tier promotion (global worker id).
    Worker(usize),
    /// A prefill → decode hand-off.
    Handoff,
    /// A write into a store (from a GPU, or a cascade from another store).
    /// Completed inside the memory graph; never surfaces to the engine.
    Write,
    /// SPOTLAB: patch 4. A flow the engine's driver submitted (a weight
    /// load `wl:…`, a recovery transfer `rec:…`); its id is the driver's.
    External,
    /// SPOTLAB: patch 8. An engine-owned decode migration's KV copy
    /// (`rec:mig:…`), class `rec`.
    Migration,
}

#[derive(Debug, Clone)]
pub struct Edge {
    /// Template link name this edge instantiates.
    pub name: String,
    /// Bytes/s.
    pub capacity: f64,
    /// Bytes moved over this edge so far.
    pub bytes_moved: f64,
    /// Integral of in-flight transfer count over time (for mean load).
    busy_transfer_seconds: f64,
    /// SPOTLAB: patch 7. A node-NIC edge: split per class under
    /// [`SharingMode::Weighted`], counted in per-class NIC-seconds.
    pub nic: bool,
}

impl Edge {
    fn new(name: String, capacity: f64) -> Self {
        Self {
            name,
            capacity,
            bytes_moved: 0.0,
            busy_transfer_seconds: 0.0,
            nic: false,
        }
    }

    /// Mean number of transfers in flight on this edge over `[0, until]`.
    pub fn mean_in_flight(&self, until: f64) -> f64 {
        if until > 0.0 {
            self.busy_transfer_seconds / until
        } else {
            0.0
        }
    }
}

#[derive(Debug, Clone)]
struct Transfer {
    owner: Owner,
    path: Vec<EdgeId>,
    latency_remaining: f64,
    bytes_remaining: f64,
    /// Optional private-edge capacity, bytes/s.
    rate_cap: Option<f64>,
    /// Current max-min rate, bytes/s (0 while latency is being paid or
    /// when the path has no capacity).
    rate: f64,
    last_update: f64,
    /// SPOTLAB: patch 7. Traffic class, deadline (absolute s; `None` =
    /// +∞), the worker a hand-off leaves (for deadline tagging), the
    /// submission time and the time it would take alone on its path.
    class: FlowClass,
    deadline: Option<f64>,
    origin: Option<usize>,
    submitted_at: f64,
    alone_s: f64,
}

#[derive(Debug, Default, Clone)]
pub struct Flows {
    edges: Vec<Edge>,
    in_flight: FxHashMap<String, Transfer>,
    peak_in_flight: usize,
    submitted_counts: (u64, u64, u64),
    /// The in-flight set changed since rates were last computed. Rates are
    /// recomputed lazily, before the next drain over a positive interval or
    /// the next rate-dependent estimate, so a burst of submissions at one
    /// instant costs one recomputation.
    rates_dirty: bool,
    /// Absolute time of the next completion under the current rates, valid
    /// while `rates_dirty` is false; recomputed with the rates.
    next_done_at: Option<f64>,
    // SPOTLAB: patch 18. Ordered by edge id for deterministic mode transitions.
    buckets: BTreeMap<EdgeId, Bucket>,
    /// Latency remains outside bandwidth allocation after the last bucket is removed.
    bucket_mode: bool,
    next_bucket_at: Option<f64>,
    next_latency_at: Option<f64>,
    next_idle_resume_at: Option<f64>,
    bucket_completions: Vec<(Owner, String)>,
    /// Transfers holding a share of each edge, as of the last recompute
    /// (valid while `rates_dirty` is false).
    edge_load: Vec<usize>,
    /// The edges of `edge_load` with a nonzero load, and that load: the
    /// only edges whose load integral moves between recomputes.
    loaded_edges: Vec<(EdgeId, usize)>,
    /// Scratch for `drain_to`: transfers on each edge (all zero between
    /// calls), and the edges it touched.
    drain_count: Vec<usize>,
    drain_touched: Vec<EdgeId>,
    /// Completed transfers not yet collected, per owner.
    completed: HashMap<Owner, HashSet<String>>,
    /// Bytes submitted, by owner kind, for reporting.
    pub bytes_submitted_worker: f64,
    pub bytes_submitted_handoff: f64,
    pub bytes_submitted_write: f64,
    /// SPOTLAB: patch 4. Bytes of driver-submitted flows.
    pub bytes_submitted_external: f64,
    /// SPOTLAB: patch 8. Bytes of decode-migration flows.
    pub bytes_submitted_migration: f64,
    /// Time of the last `advance`; new edges start their accounting here.
    now: f64,
    /// SPOTLAB: patch 7. How edges are shared among classes.
    sharing: SharingPolicy,
    /// SPOTLAB: patch 7. Per-class accounting, indexed by [`FlowClass::idx`].
    class_stats: [ClassStats; FlowClass::COUNT],
    /// SPOTLAB: patch 7. Classes with a starved backlogged flow under the
    /// current rates (valid while `rates_dirty` is false).
    starved_now: [bool; FlowClass::COUNT],
    /// SPOTLAB: patch 7. Completion records of driver (`External`) flows and
    /// hand-offs, until collected with [`Flows::take_flow_stat`] (the engine
    /// collects each hand-off's when it is delivered).
    flow_stats: HashMap<String, FlowStat>,
    /// SPOTLAB: patch 7 (tests). Use the frozen pre-patch-7 allocator.
    #[cfg(test)]
    legacy_allocator: bool,
}

impl Flows {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add an edge; returns its id.
    pub fn add_edge(&mut self, name: impl Into<String>, capacity: f64) -> EdgeId {
        self.settle_bucket_clock();
        self.edges.push(Edge::new(name.into(), capacity));
        self.rates_dirty = true;
        self.edges.len() - 1
    }

    /// Add `bytes_per_sec` to an edge's capacity, from the last advance on.
    pub fn widen(&mut self, edge: EdgeId, bytes_per_sec: f64) {
        self.settle_bucket_clock();
        self.set_capacity(edge, self.edges[edge].capacity + bytes_per_sec);
    }

    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }

    pub fn num_in_flight(&self) -> usize {
        self.in_flight.len()
    }

    /// Most transfers ever in flight at once.
    pub fn peak_in_flight(&self) -> usize {
        self.peak_in_flight
    }

    /// Transfers submitted so far, by owner kind `(worker, handoff, write)`.
    pub fn submitted_counts(&self) -> (u64, u64, u64) {
        self.submitted_counts
    }

    pub fn contains(&self, id: &str) -> bool {
        self.in_flight.contains_key(id)
    }

    /// SPOTLAB: PP package 4 (review). Whether [`Self::try_submit_capped`]
    /// would refuse `id` for `owner` as a duplicate (in flight, or completed
    /// and uncollected).
    pub fn id_taken(&self, id: &str, owner: Owner) -> bool {
        self.in_flight.contains_key(id) || self.completed.get(&owner).is_some_and(|s| s.contains(id))
    }

    pub fn now(&self) -> f64 {
        self.now
    }

    /// Start moving `bytes` for `id` along `path` (edges in order) after
    /// `latency` seconds. Zero bytes complete on the next `advance`. No-op
    /// if `id` is already in flight. Rates are recomputed.
    pub fn submit(
        &mut self,
        id: String,
        owner: Owner,
        path: Vec<EdgeId>,
        bytes: u64,
        latency: f64,
        now: f64,
    ) {
        self.submit_capped(id, owner, path, bytes, latency, None, now);
    }

    /// Start a transfer with an optional per-transfer bandwidth cap. The cap
    /// behaves as a private edge: it limits this transfer without being
    /// shared by other transfers on the same graph path.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_capped(
        &mut self,
        id: String,
        owner: Owner,
        path: Vec<EdgeId>,
        bytes: u64,
        latency: f64,
        rate_cap: Option<f64>,
        now: f64,
    ) {
        // Bring everything to `now` under the old rates first when a
        // bucket boundary may have already completed a duplicate id.
        let bucketed = self.bucket_mode;
        if bucketed {
            self.step_until(now);
        }
        if self.in_flight.contains_key(&id) {
            return;
        }
        if !bucketed {
            self.drain_to(now);
        }
        match owner {
            Owner::Worker(_) => {
                self.bytes_submitted_worker += bytes as f64;
                self.submitted_counts.0 += 1;
            }
            Owner::Handoff => {
                self.bytes_submitted_handoff += bytes as f64;
                self.submitted_counts.1 += 1;
            }
            Owner::Write => {
                self.bytes_submitted_write += bytes as f64;
                self.submitted_counts.2 += 1;
            }
            Owner::External => self.bytes_submitted_external += bytes as f64,
            // SPOTLAB: patch 8
            Owner::Migration => self.bytes_submitted_migration += bytes as f64,
        }
        self.insert_transfer(id, owner, path, bytes as f64, latency, rate_cap, now);
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_transfer(
        &mut self,
        id: String,
        owner: Owner,
        path: Vec<EdgeId>,
        bytes: f64,
        latency: f64,
        rate_cap: Option<f64>,
        now: f64,
    ) {
        // SPOTLAB: patch 7. Class, and the time alone on the path.
        let class = FlowClass::of(owner, &id);
        let alone_rate = path
            .iter()
            .map(|&e| self.edges[e].capacity)
            .chain(rate_cap)
            .fold(f64::INFINITY, f64::min);
        let alone_s = latency.max(0.0)
            + if bytes == 0.0 || alone_rate == f64::INFINITY {
                0.0
            } else if alone_rate > 0.0 {
                bytes / alone_rate
            } else {
                f64::INFINITY
            };
        self.in_flight.insert(
            id,
            Transfer {
                owner,
                path,
                latency_remaining: latency.max(0.0),
                bytes_remaining: bytes,
                rate_cap,
                rate: 0.0,
                last_update: now,
                class,
                deadline: None,
                origin: None,
                submitted_at: now,
                alone_s,
            },
        );
        self.peak_in_flight = self.peak_in_flight.max(self.in_flight.len());
        self.rates_dirty = true;
    }

    /// Advance every transfer to `now`. Returns `(owner, id)` for each
    /// transfer that completed, and queues them per owner too.
    pub fn advance(&mut self, now: f64) -> Vec<(Owner, String)> {
        // Fast path: the set is unchanged and nothing completes by `now`.
        // Rates are constant, every transfer keeps its own `last_update`,
        // so only the loaded edges' load-time integrals need moving (an
        // idle edge's would add zero).
        if !self.rates_dirty
            && now >= self.now
            && self.next_done_at.is_none_or(|t| t > now)
            && self.next_bucket_at.is_none_or(|t| t > now)
            && self.next_latency_at.is_none_or(|t| t > now)
            && self.bucket_completions.is_empty()
            && self.next_idle_resume_at.is_none_or(|t| t > now)
            && self.edge_load.len() == self.edges.len()
        {
            let dt = now - self.now;
            if dt > 0.0 {
                for &(e, c) in &self.loaded_edges {
                    self.edges[e].busy_transfer_seconds += c as f64 * dt;
                }
                self.add_starved(dt);
                self.now = now;
            }
            return Vec::new();
        }
        if self.bucket_mode {
            self.ensure_rates();
            self.drain_to(now);
            return std::mem::take(&mut self.bucket_completions);
        }
        self.drain_to(now);
        self.ensure_rates();
        let eps = self.done_eps();
        let mut done: Vec<(Owner, String)> = self
            .in_flight
            .iter()
            .filter(|(_, t)| Self::is_done(t, eps))
            .map(|(id, t)| (t.owner, id.clone()))
            .collect();
        done.sort_by(|a, b| a.1.cmp(&b.1));
        for (owner, id) in &done {
            if let Some(t) = self.in_flight.remove(id) {
                self.record_completion(id, &t);
            }
            self.completed.entry(*owner).or_default().insert(id.clone());
        }
        if !done.is_empty() {
            self.rates_dirty = true;
        }
        let mut queued = std::mem::take(&mut self.bucket_completions);
        queued.extend(done);
        queued
    }

    /// SPOTLAB: patch 4. [`Self::submit_capped`] that refuses an id
    /// already in flight, or completed and not yet collected, instead of
    /// ignoring it.
    #[allow(clippy::too_many_arguments)]
    pub fn try_submit_capped(
        &mut self,
        id: String,
        owner: Owner,
        path: Vec<EdgeId>,
        bytes: u64,
        latency: f64,
        rate_cap: Option<f64>,
        now: f64,
    ) -> Result<(), String> {
        if self.bucket_mode {
            self.step_until(now);
        }
        if self.in_flight.contains_key(&id)
            || self.completed.get(&owner).is_some_and(|s| s.contains(&id))
        {
            return Err(format!("flow {id} is already in flight"));
        }
        if rate_cap.is_some_and(|c| !(c > 0.0)) {
            return Err(format!("flow {id}: rate cap must be > 0"));
        }
        self.submit_capped(id, owner, path, bytes, latency, rate_cap, now);
        Ok(())
    }

    /// SPOTLAB: patch 4. Set an edge's capacity, from the last advance on
    /// (advance to the time of the change first); rates are recomputed.
    pub fn set_capacity(&mut self, edge: EdgeId, bytes_per_sec: f64) {
        if self.bucket_mode {
            self.settle_bucket_clock();
        } else {
            // Attribute the lazy interval to the capacity in effect during it.
            self.integrate(self.now);
        }
        self.buckets.remove(&edge);
        self.edges[edge].capacity = bytes_per_sec;
        self.rates_dirty = true;
    }

    /// SPOTLAB: patch 4. Owner of the in-flight transfer `id`.
    pub fn owner_of(&self, id: &str) -> Option<Owner> {
        self.in_flight.get(id).map(|t| t.owner)
    }

    /// SPOTLAB: patch 4. Current max-min rate of the in-flight transfer
    /// `id`, bytes/s. Legacy transfers hold their share during latency.
    /// With bucket events enabled, transfers first hold a share at expiry.
    pub fn rate_of(&mut self, id: &str) -> Option<f64> {
        let now = self.now;
        self.drain_to(now);
        self.ensure_rates();
        self.in_flight.get(id).map(|t| t.rate)
    }

    /// Abandon an in-flight transfer (its bytes so far stay counted on the
    /// edges). Rates are recomputed. No-op for unknown ids.
    pub fn cancel(&mut self, id: &str) {
        self.settle_bucket_clock();
        if self.in_flight.remove(id).is_some() {
            self.rates_dirty = true;
        }
    }

    /// SPOTLAB: like [`Self::cancel`], returning the bytes still unsent
    /// as of the last advance; `None` for unknown ids.
    pub fn cancel_remaining(&mut self, id: &str) -> Option<f64> {
        // The fast path of `advance` leaves per-transfer progress lazy: settle it first.
        let now = self.now;
        self.drain_to(now);
        let t = self.in_flight.remove(id)?;
        self.rates_dirty = true;
        Some(t.bytes_remaining.max(0.0))
    }

    /// Completed transfers of `owner`, drained. `None` is the common case
    /// and avoids constructing a fresh hash set for every worker poll.
    pub fn take_completed(&mut self, owner: Owner) -> Option<HashSet<String>> {
        if self.completed.is_empty() {
            return None;
        }
        self.completed.remove(&owner)
    }

    /// Owners with completions waiting to be collected.
    pub fn owners_with_completions(&self) -> Vec<Owner> {
        self.completed
            .iter()
            .filter(|(_, s)| !s.is_empty())
            .map(|(o, _)| *o)
            .collect()
    }

    /// Delay until the next flow event. With buckets, this includes latency
    /// expiry and bucket transitions, with a positive clock-resolution floor.
    pub fn next_completion_delay(&mut self) -> Option<f64> {
        self.ensure_rates();
        if !self.bucket_mode {
            self.next_done_at.map(|t| (t - self.now).max(0.0))
        } else {
            self.next_boundary().map(|t| (t - self.now).max(self.done_eps()))
        }
    }

    /// Time a new transfer of `bytes` over `path` (after `latency`) would
    /// take at the share it would get now: on every edge, capacity over
    /// one more than the transfers already moving bytes on it, the
    /// smallest along the path. A lower bound on its max-min share, so an
    /// upper bound on the time; exact on an idle path.
    pub fn estimate_new(&self, path: &[EdgeId], bytes: f64, latency: f64) -> f64 {
        self.estimate_new_capped(path, bytes, latency, None)
    }

    /// [`Self::estimate_new`] with a private-edge bandwidth cap.
    pub fn estimate_new_capped(
        &self,
        path: &[EdgeId],
        bytes: f64,
        latency: f64,
        rate_cap: Option<f64>,
    ) -> f64 {
        if path.is_empty() {
            return match rate_cap {
                Some(cap) if cap > 0.0 => latency.max(0.0) + bytes / cap,
                _ => latency.max(0.0),
            };
        }
        let mut load = vec![0usize; self.edges.len()];
        for t in self.in_flight.values() {
            if t.bytes_remaining <= DONE_EPSILON_BYTES {
                continue;
            }
            for &e in &t.path {
                load[e] += 1;
            }
        }
        let mut share = path
            .iter()
            .map(|&e| self.edges[e].capacity / (load[e] + 1) as f64)
            .fold(f64::INFINITY, f64::min);
        if let Some(cap) = rate_cap {
            share = share.min(cap);
        }
        if share <= 0.0 || !share.is_finite() {
            return f64::INFINITY;
        }
        latency.max(0.0) + bytes / share
    }

    /// Projected remaining time for `id`; 0 if unknown. In bucket mode
    /// this includes future flow events. Legacy mode uses the current rates.
    pub fn estimate_remaining(&mut self, id: &str) -> f64 {
        // Transfers may not have been drained since the last fast-path
        // advance: bring them to `now` first.
        let now = self.now;
        if self.bucket_mode {
            return self
                .project_bucket_completions(&|candidate, _| candidate == id)
                .first()
                .map_or(0.0, |(_, end)| end - now);
        }
        self.drain_to(now);
        self.ensure_rates();
        self.in_flight
            .get(id)
            .and_then(|t| Self::time_to_done(t, self.done_eps()))
            .unwrap_or(0.0)
    }

    /// Remaining time below which a transfer counts as finished: the
    /// float resolution of the clock at `now` (a completion event closer
    /// than that lands at the same instant and moves nothing), with
    /// `DONE_EPSILON_SECONDS` as the floor.
    fn done_eps(&self) -> f64 {
        (self.now.abs() * 4.0 * f64::EPSILON).max(DONE_EPSILON_SECONDS)
    }

    fn time_to_done(t: &Transfer, eps: f64) -> Option<f64> {
        if Self::is_done(t, eps) {
            return Some(0.0);
        }
        if t.bytes_remaining <= DONE_EPSILON_BYTES {
            return Some(t.latency_remaining.max(0.0));
        }
        if t.rate > 0.0 {
            Some(t.latency_remaining.max(0.0) + t.bytes_remaining / t.rate)
        } else {
            None
        }
    }

    /// Whether `t` has finished within float drift: no latency left and
    /// no bytes, or a remainder that would drain in under `eps` at its
    /// rate.
    fn is_done(t: &Transfer, eps: f64) -> bool {
        if t.latency_remaining > eps {
            return false;
        }
        t.bytes_remaining <= DONE_EPSILON_BYTES
            || (t.rate > 0.0 && t.bytes_remaining / t.rate <= eps)
    }

    fn drain_to(&mut self, now: f64) {
        if !self.bucket_mode {
            self.integrate(now);
        } else {
            self.step_until(now);
        }
    }

    /// Move every transfer forward at its current rate, within one allocation.
    fn integrate(&mut self, now: f64) {
        if now < self.now {
            return;
        }
        if now > self.now {
            self.ensure_rates();
        }
        let bucketed = self.bucket_mode;
        for t in self.in_flight.values_mut() {
            let latency_at = t.last_update + t.latency_remaining;
            let mut dt = now - t.last_update;
            t.last_update = now;
            if dt <= 0.0 {
                continue;
            }
            if t.latency_remaining > 0.0 {
                let l = t.latency_remaining.min(dt);
                t.latency_remaining -= l;
                dt -= l;
                if bucketed && latency_at <= now {
                    t.latency_remaining = 0.0;
                }
            }
            if dt > 0.0 && t.rate > 0.0 && t.bytes_remaining > 0.0 {
                let moved = (t.rate * dt).min(t.bytes_remaining);
                t.bytes_remaining -= moved;
                let stats = &mut self.class_stats[t.class.idx()];
                for &e in &t.path {
                    let edge = &mut self.edges[e];
                    edge.bytes_moved += moved;
                    if bucketed {
                        if let Some(bucket) = self.buckets.get_mut(&e) {
                            bucket.moved += moved;
                        }
                    }
                    // SPOTLAB: patch 7. NIC-seconds: share of the NIC used.
                    if edge.nic && edge.capacity > 0.0 {
                        stats.nic_seconds += moved / edge.capacity;
                    }
                }
            }
        }
        let dt = now - self.now;
        if dt > 0.0 {
            self.add_starved(dt);
            // Edge load: transfers holding a share of the edge. Only edges
            // on some transfer's path have any; the rest would add zero.
            self.drain_count.resize(self.edges.len(), 0);
            for t in self.in_flight.values() {
                for &e in &t.path {
                    if self.drain_count[e] == 0 {
                        self.drain_touched.push(e);
                    }
                    self.drain_count[e] += 1;
                }
            }
            for e in self.drain_touched.drain(..) {
                let c = std::mem::take(&mut self.drain_count[e]);
                self.edges[e].busy_transfer_seconds += c as f64 * dt;
            }
        }
        self.now = now;
    }

    /// Recompute rates if the in-flight set changed since the last time.
    fn ensure_rates(&mut self) {
        if self.rates_dirty {
            // SPOTLAB (B1): the fast path of `advance` moves `self.now` without
            // settling each transfer, and `add_edge` / `mark_nic` /
            // `cancel` / `tag` set `rates_dirty` without
            // settling either. `next_done_at` below is `self.now + remaining /
            // rate`, so settle every transfer to `self.now` under its old
            // rate first; otherwise the completion is armed late by the time
            // since the last settle (docs/design/reviews/b1/). A no-op when
            // nothing is lazy (dt = 0), so bit-identical then.
            if !self.bucket_mode {
                let now = self.now;
                self.integrate(now);
            }
            self.recompute_rates();
            self.rates_dirty = false;
            let eps = self.done_eps();
            let now = self.now;
            self.next_done_at = if !self.bucket_mode {
                self.in_flight
                    .values()
                    .filter_map(|t| Self::time_to_done(t, eps))
                    .min_by(f64::total_cmp)
                    .map(|d| now + d)
            } else {
                self.in_flight.values().filter_map(Self::bucket_completion_at).min_by(f64::total_cmp)
            };
            let mut load = vec![0usize; self.edges.len()];
            for t in self.in_flight.values() {
                for &e in &t.path {
                    load[e] += 1;
                }
            }
            self.starved_now = [false; FlowClass::COUNT];
            for t in self.in_flight.values() {
                if t.bytes_remaining > DONE_EPSILON_BYTES
                    && t.rate < STARVED_RATE
                    && (!self.bucket_mode || t.latency_remaining == 0.0)
                {
                    self.starved_now[t.class.idx()] = true;
                }
            }
            self.loaded_edges.clear();
            self.loaded_edges.extend(
                load.iter()
                    .enumerate()
                    .filter(|&(_, &c)| c > 0)
                    .map(|(e, &c)| (e, c)),
            );
            self.edge_load = load;
            if self.bucket_mode {
                self.schedule_bucket_boundaries();
            }
        }
    }

    /// Rates of every in-flight transfer under the sharing policy (see
    /// [`allocate`]). A transfer still paying its latency holds its share
    /// from submission (it moves no bytes until the latency is paid, so the
    /// share is reserved rather than used for those microseconds).
    /// Patch 18 admits latency-paying transfers to allocation at expiry
    /// when bucket event processing is enabled.
    ///
    /// SPOTLAB: patch 7. Under [`SharingMode::MaxMin`] the transfers keep
    /// map order (max-min filling is order-independent, so the rates are
    /// bit-identical to the pre-patch-7 allocator); other modes fill in
    /// sorted (class, deadline, id) order.
    fn recompute_rates(&mut self) {
        #[cfg(test)]
        if self.legacy_allocator {
            legacy::recompute_rates(&mut self.in_flight, &self.edges);
            return;
        }
        let bucketed = self.bucket_mode;
        if bucketed {
            for t in self.in_flight.values_mut().filter(|t| t.latency_remaining > 0.0) {
                t.rate = 0.0;
            }
        }
        let mut ts: Vec<(&String, &mut Transfer)> = self
            .in_flight
            .iter_mut()
            .filter(|(_, t)| {
                t.bytes_remaining > DONE_EPSILON_BYTES && (!bucketed || t.latency_remaining == 0.0)
            })
            .collect();
        let p = &self.sharing;
        if p.mode != SharingMode::MaxMin {
            ts.sort_by(|a, b| {
                fill_order(p, (a.1.class, a.1.deadline, a.0), (b.1.class, b.1.deadline, b.0))
            });
        }
        let rates = {
            let items: Vec<FlowItem<'_>> = ts
                .iter()
                .map(|(id, t)| FlowItem {
                    path: &t.path,
                    cap: t.rate_cap,
                    class: t.class,
                    deadline: t.deadline,
                    id,
                })
                .collect();
            allocate(p, &self.edges, &items)
        };
        for ((_, t), r) in ts.into_iter().zip(rates) {
            t.rate = r;
        }
    }

    // ---- SPOTLAB: patch 7 -------------------------------------------------

    /// SPOTLAB: patch 7. Set the sharing policy; rates are recomputed.
    pub fn set_sharing(&mut self, sharing: SharingPolicy) -> Result<(), String> {
        sharing.validate()?;
        self.settle_bucket_clock();
        self.sharing = sharing;
        self.rates_dirty = true;
        Ok(())
    }

    /// SPOTLAB: patch 7. The active sharing policy.
    pub fn sharing(&self) -> &SharingPolicy {
        &self.sharing
    }

    /// SPOTLAB: patch 7. Mark `edge` as a node-NIC edge.
    pub fn mark_nic(&mut self, edge: EdgeId) {
        self.settle_bucket_clock();
        self.edges[edge].nic = true;
        self.rates_dirty = true;
    }

    /// SPOTLAB: patch 7. Tag the in-flight transfer `id` with the worker it
    /// leaves (hand-offs) and/or a deadline (absolute s; the earlier one is
    /// kept). No-op for unknown ids or `None`s.
    pub fn tag(&mut self, id: &str, origin: Option<usize>, deadline: Option<f64>) {
        if deadline.is_some() && self.sharing.mode != SharingMode::MaxMin {
            self.settle_bucket_clock();
        }
        if let Some(t) = self.in_flight.get_mut(id) {
            if origin.is_some() {
                t.origin = origin;
            }
            if let Some(d) = deadline {
                t.deadline = Some(t.deadline.map_or(d, |x| x.min(d)));
                if self.sharing.mode != SharingMode::MaxMin {
                    self.rates_dirty = true;
                }
            }
        }
    }

    /// SPOTLAB: patch 7. Give every in-flight transfer leaving worker
    /// `origin` the deadline `t` (the earlier one if already tagged).
    /// Returns how many were tagged.
    pub fn set_deadline_by_origin(&mut self, origin: usize, t: f64) -> usize {
        if self.sharing.mode != SharingMode::MaxMin {
            self.settle_bucket_clock();
        }
        let mut n = 0;
        for tr in self.in_flight.values_mut() {
            if tr.origin == Some(origin) {
                tr.deadline = Some(tr.deadline.map_or(t, |d| d.min(t)));
                n += 1;
            }
        }
        if n > 0 && self.sharing.mode != SharingMode::MaxMin {
            self.rates_dirty = true;
        }
        n
    }

    /// SPOTLAB: patch 7. Deadline of the in-flight transfer `id`.
    pub fn deadline_of(&self, id: &str) -> Option<f64> {
        self.in_flight.get(id).and_then(|t| t.deadline)
    }

    /// SPOTLAB: patch 7. Class of the in-flight transfer `id`.
    pub fn class_of(&self, id: &str) -> Option<FlowClass> {
        self.in_flight.get(id).map(|t| t.class)
    }

    /// SPOTLAB: patch 7. Per-class accounting so far (starvation and
    /// NIC-seconds up to the last advance).
    pub fn class_stats(&self) -> [(FlowClass, ClassStats); FlowClass::COUNT] {
        FlowClass::ALL.map(|c| (c, self.class_stats[c.idx()]))
    }

    /// SPOTLAB: patch 17. [`Self::class_stats`] (indexed by
    /// [`FlowClass::idx`]) as a drain to `t` would leave it, computed
    /// without touching `self`: the stored accounting plus every in-flight
    /// transfer's NIC-seconds over `[last_update, t]` (`rate · dt /
    /// capacity` per NIC edge, after any latency left, capped at its bytes
    /// remaining) and the starved classes' `t − now`. The same arithmetic
    /// and order as `drain_to`, so at a drain it equals `class_stats`
    /// bit for bit. Completions are not anticipated: valid for `t` up to
    /// the next flow event (the engine's next step). `t` before the last
    /// advance gives the stored accounting. If the rates are stale (the
    /// in-flight set changed between steps, e.g. a kill), the drain is run
    /// on a scratch copy.
    pub fn class_stats_at(&self, t: f64) -> [ClassStats; FlowClass::COUNT] {
        if t < self.now {
            return self.class_stats;
        }
        if (self.rates_dirty || self.bucket_mode) && t > self.now {
            let mut scratch = self.clone();
            scratch.drain_to(t);
            return scratch.class_stats;
        }
        let mut stats = self.class_stats;
        for tr in self.in_flight.values() {
            let mut dt = t - tr.last_update;
            if dt <= 0.0 {
                continue;
            }
            if tr.latency_remaining > 0.0 {
                dt -= tr.latency_remaining.min(dt);
            }
            if dt > 0.0 && tr.rate > 0.0 && tr.bytes_remaining > 0.0 {
                let moved = (tr.rate * dt).min(tr.bytes_remaining);
                let s = &mut stats[tr.class.idx()];
                for &e in &tr.path {
                    let edge = &self.edges[e];
                    if edge.nic && edge.capacity > 0.0 {
                        s.nic_seconds += moved / edge.capacity;
                    }
                }
            }
        }
        let dt = t - self.now;
        if dt > 0.0 {
            for (c, starved) in self.starved_now.iter().enumerate() {
                if *starved {
                    stats[c].starved_s += dt;
                }
            }
        }
        stats
    }

    /// SPOTLAB: patch 7. The completion record of the driver flow `id`,
    /// drained.
    pub fn take_flow_stat(&mut self, id: &str) -> Option<FlowStat> {
        self.flow_stats.remove(id)
    }

    /// SPOTLAB: patch 7. Time a new transfer of `bytes` over `path` (after
    /// `latency`), of `class` and `deadline`, would take at the rate the
    /// active sharing mode gives it now: the allocation is run with the
    /// current transfers plus this virtual one (a snapshot: neither bound
    /// holds under later arrivals and departures). Honors `rate_cap`.
    /// Infinite if it would get no bandwidth.
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_new_alloc(
        &self,
        path: &[EdgeId],
        bytes: f64,
        latency: f64,
        rate_cap: Option<f64>,
        class: FlowClass,
        deadline: Option<f64>,
    ) -> f64 {
        self.estimate_new_alloc_without(path, bytes, latency, rate_cap, class, deadline, None)
    }

    /// SPOTLAB: patch 8. [`Self::estimate_new_alloc`] with the in-flight
    /// decode migrations leaving any worker in `origins` left out: the
    /// estimate of a copy serialized *after* those (a policy accounts for
    /// their remaining time itself). Without this, the new flow shares (or,
    /// under a priority fill, queues behind) the very copies it follows.
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_new_alloc_without(
        &self,
        path: &[EdgeId],
        bytes: f64,
        latency: f64,
        rate_cap: Option<f64>,
        class: FlowClass,
        deadline: Option<f64>,
        origins: Option<&dyn Fn(usize) -> bool>,
    ) -> f64 {
        let latency = latency.max(0.0);
        if bytes <= 0.0 {
            return latency;
        }
        let p = &self.sharing;
        let mut entries: Vec<(&String, &Transfer)> = self
            .in_flight
            .iter()
            .filter(|(_, t)| t.bytes_remaining > DONE_EPSILON_BYTES)
            .filter(|(_, t)| {
                !(t.owner == Owner::Migration
                    && origins.zip(t.origin).is_some_and(|(f, o)| f(o)))
            })
            .collect();
        if p.mode != SharingMode::MaxMin {
            entries.sort_by(|a, b| {
                fill_order(p, (a.1.class, a.1.deadline, a.0), (b.1.class, b.1.deadline, b.0))
            });
        }
        let mut items: Vec<FlowItem<'_>> = entries
            .iter()
            .map(|(id, t)| FlowItem {
                path: &t.path,
                cap: t.rate_cap,
                class: t.class,
                deadline: t.deadline,
                id,
            })
            .collect();
        let pos = if p.mode == SharingMode::MaxMin {
            items.len()
        } else {
            items.partition_point(|x| {
                fill_order(p, (x.class, x.deadline, x.id), (class, deadline, VIRTUAL_ID))
                    == std::cmp::Ordering::Less
            })
        };
        items.insert(
            pos,
            FlowItem {
                path,
                cap: rate_cap,
                class,
                deadline,
                id: VIRTUAL_ID,
            },
        );
        let rate = allocate(p, &self.edges, &items)[pos];
        if rate == f64::INFINITY {
            latency
        } else if rate > 0.0 {
            latency + bytes / rate
        } else {
            f64::INFINITY
        }
    }

    // ---- SPOTLAB: patch 8 (rounds 3–4): forward projections ---------------
    //
    // Read-only queries: they never touch the allocation, the rates or the
    // accounting (the simulation is unchanged by calling them).
    //
    // A projection runs the transfers in flight forward under the active
    // sharing mode, recomputing the allocation at every projected
    // completion, with no arrivals other than the pending transfers it is
    // asked about (a lower bound on the contention ahead). Per-flow caps,
    // parallel flows, latency and priority fills are the allocator's own.
    // Only the component of edges the queried transfers can reach through
    // shared edges is projected (compacted to those edges): the allocation
    // is separable across components.
    //
    // Unbounded waits: a starved flow resumes once the flows ahead of it
    // complete, and those complete in the projection (a transient
    // higher-priority hand-off delays a copy, never makes it infinite). If
    // the projection reaches a state where nothing can complete (every
    // remaining flow starved, which with positive capacities cannot happen),
    // each remaining flow is priced *uncontended*: its latency plus its bytes
    // at its path's bottleneck (or its cap); `+∞` only on a zero-capacity
    // path.

    /// SPOTLAB: patch 8. Projected absolute completion times of the
    /// transfers in flight that `select(owner, origin)` picks, under the
    /// current allocation run forward with no new arrivals (see above).
    pub fn project_completions(
        &self,
        select: &dyn Fn(Owner, Option<usize>) -> bool,
    ) -> Vec<(String, f64)> {
        if self.bucket_mode {
            return self.project_bucket_completions(&|_, t| select(t.owner, t.origin));
        }
        let mut pr = self.projection(&[], &|_, t| select(t.owner, t.origin));
        let mut t = self.now;
        let mut out = Vec::new();
        while pr.fl.iter().any(|f| f.own) {
            let rates = self.proj_rates(&pr);
            match proj_step(&mut pr.fl, &rates, t) {
                Some((dt, done)) => {
                    t += dt;
                    out.extend(done.into_iter().filter(|f| f.own).map(|f| (f.id, t)));
                }
                None => {
                    out.extend(pr.fl.iter().filter(|f| f.own).map(|f| (f.id.clone(), t + f.alone_s())));
                    break;
                }
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// SPOTLAB: patch 8 (round 4). Projected admission of `pending`
    /// transfers through a FIFO of `slots` slots (an engine's per-source
    /// migration queue): the in-flight transfers `active(id)` picks hold a
    /// slot each until they complete; each pending transfer enters, in
    /// order, at the first projected instant a slot is free, and then runs
    /// with every live transfer until it completes. Returns, per pending
    /// transfer, when it enters, starts latency or bandwidth service, and completes. More
    /// contention only delays completions, so only delays admissions.
    /// Projected from the flows' own clock; see [`Self::project_admission_at`].
    pub fn project_admission(
        &self,
        active: &dyn Fn(&str) -> bool,
        slots: usize,
        pending: &[PendingFlow],
    ) -> Vec<Admitted> {
        self.project_admission_at(self.now, active, slots, pending)
    }

    /// SPOTLAB: patch 8 (round 5). [`Self::project_admission`] of transfers
    /// requested at `at` (a caller's clock, e.g. the engine's, which may be
    /// ahead of the flows' own: their progress is lazy between advances).
    /// The in-flight transfers are first run forward from the flows' clock to
    /// `max(at, now)` (what an `advance` there would do, completions
    /// included), read-only; then the pending ones are admitted from there.
    pub fn project_admission_at(
        &self,
        at: f64,
        active: &dyn Fn(&str) -> bool,
        slots: usize,
        pending: &[PendingFlow],
    ) -> Vec<Admitted> {
        if self.bucket_mode {
            return self.project_bucket_admission(at, active, slots, pending);
        }
        let n = pending.len();
        let slots = slots.max(1);
        let seeds: Vec<&[EdgeId]> = pending.iter().map(|p| p.path.as_slice()).collect();
        let mut pr = self.projection(&seeds, &|id, _| active(id));
        self.proj_until(&mut pr, self.now, at);
        let none = Admitted {
            enter: f64::INFINITY,
            flowing: f64::INFINITY,
            latency_left: 0.0,
            end: f64::INFINITY,
        };
        let mut out = vec![none; n];
        let mut held = pr.fl.iter().filter(|f| f.own).count();
        let mut q = 0;
        let mut ended = 0;
        let mut t = self.now.max(at);
        while ended < n {
            while q < n && held < slots {
                let p = &pending[q];
                let path: Vec<EdgeId> = p.path.iter().map(|&e| pr.map[e]).collect();
                let alone_rate = path
                    .iter()
                    .map(|&e| pr.edges[e].capacity)
                    .chain(p.cap)
                    .fold(f64::INFINITY, f64::min);
                let f = ProjFlow {
                    id: format!("{VIRTUAL_ID}{q:08}"),
                    path,
                    cap: p.cap,
                    class: p.class,
                    deadline: p.deadline,
                    latency: p.latency.max(0.0),
                    bytes: p.bytes.max(0.0),
                    own: true,
                    alone_rate,
                    pending: Some(q),
                };
                let pos = self.fill_pos(&pr.fl, &f);
                pr.fl.insert(pos, f);
                out[q].enter = t;
                held += 1;
                q += 1;
            }
            let rates = self.proj_rates(&pr);
            for (f, &r) in pr.fl.iter().zip(&rates) {
                if let Some(i) = f.pending {
                    if out[i].flowing == f64::INFINITY && (r > 0.0 || f.bytes <= DONE_EPSILON_BYTES) {
                        out[i].flowing = t;
                        out[i].latency_left = f.latency;
                    }
                }
            }
            match proj_step(&mut pr.fl, &rates, t) {
                Some((dt, done)) => {
                    t += dt;
                    for f in done {
                        if f.own {
                            held -= 1;
                        }
                        if let Some(i) = f.pending {
                            if out[i].flowing == f64::INFINITY {
                                out[i].flowing = t;
                            }
                            out[i].end = t;
                            ended += 1;
                        }
                    }
                }
                None => {
                    // Nothing completes: everything left runs uncontended.
                    let mut free: Vec<f64> = pr.fl.iter().filter(|f| f.own).map(|f| t + f.alone_s()).collect();
                    for f in pr.fl.iter() {
                        if let Some(i) = f.pending {
                            if out[i].flowing == f64::INFINITY {
                                out[i].flowing = t;
                                out[i].latency_left = f.latency;
                            }
                            out[i].end = t + f.alone_s();
                        }
                    }
                    free.extend(std::iter::repeat(t).take(slots.saturating_sub(held)));
                    for (i, p) in pending.iter().enumerate().skip(q) {
                        free.sort_by(f64::total_cmp);
                        let at = if free.is_empty() { t } else { free.remove(0) };
                        let alone_rate = p
                            .path
                            .iter()
                            .map(|&e| self.edges[e].capacity)
                            .chain(p.cap)
                            .fold(f64::INFINITY, f64::min);
                        let secs = if p.bytes <= DONE_EPSILON_BYTES || alone_rate == f64::INFINITY {
                            0.0
                        } else if alone_rate > 0.0 {
                            p.bytes / alone_rate
                        } else {
                            f64::INFINITY
                        };
                        out[i] = Admitted {
                            enter: at,
                            flowing: at,
                            latency_left: p.latency.max(0.0),
                            end: at + p.latency.max(0.0) + secs,
                        };
                        free.push(out[i].end);
                    }
                    break;
                }
            }
        }
        out
    }

    /// SPOTLAB: PP package 4. Seconds a group of legs entering together
    /// would take with no other flow on the network: max-min shares among
    /// the group's own legs only, on the edges' capacities now and each
    /// leg's cap, legs leaving as they finish. Each leg pays its own latency
    /// first while holding its share (as [`Self::recompute_rates`] does), so
    /// the group's end is the last leg's, never more than the group takes on
    /// the network with nothing else there (review: adding the largest
    /// latency to a simultaneous start overstated it). The grouped analogue
    /// of a single flow's `alone_s` ([`FlowStat::alone_s`]): a logical
    /// transfer's legs sharing an edge are not contention.
    pub fn group_alone_s(&self, legs: &[PendingFlow]) -> f64 {
        let lat = |k: usize| legs[k].latency.max(0.0);
        let mut left: Vec<(usize, f64)> = legs
            .iter()
            .enumerate()
            .filter(|(_, l)| l.bytes > DONE_EPSILON_BYTES)
            .map(|(k, l)| (k, l.bytes))
            .collect();
        let mut t = 0.0;
        while !left.is_empty() {
            let rate = self.group_rates(legs, &left);
            // Next event: a latency paid, or a moving leg done.
            let mut dt = f64::INFINITY;
            for &(k, b) in &left {
                let step = if t < lat(k) {
                    lat(k) - t
                } else {
                    match rate.get(&k) {
                        Some(&r) if r.is_infinite() => 0.0,
                        Some(&r) if r > 0.0 => b / r,
                        _ => f64::INFINITY,
                    }
                };
                dt = dt.min(step);
            }
            if !dt.is_finite() {
                return f64::INFINITY;
            }
            for (k, b) in left.iter_mut() {
                if t >= lat(*k) {
                    let r = rate.get(k).copied().unwrap_or(0.0);
                    *b = if r.is_infinite() { 0.0 } else { *b - r * dt };
                }
            }
            t += dt;
            left.retain(|&(k, b)| t < lat(k) || b > DONE_EPSILON_BYTES.max(1e-9 * legs[k].bytes));
        }
        t
    }

    /// Max-min rates of the group's legs `left` among themselves (latency
    /// payers included: they hold their shares), on the edges' capacities
    /// and each leg's cap. Unbounded legs get `INFINITY`.
    fn group_rates(&self, legs: &[PendingFlow], left: &[(usize, f64)]) -> HashMap<usize, f64> {
        let mut rate: HashMap<usize, f64> = left.iter().map(|&(k, _)| (k, 0.0)).collect();
        let mut cap_left: HashMap<EdgeId, f64> = HashMap::new();
        for &(k, _) in left {
            for &e in &legs[k].path {
                cap_left.entry(e).or_insert(self.edges[e].capacity);
            }
        }
        let mut active: Vec<usize> = left.iter().map(|&(k, _)| k).collect();
        while !active.is_empty() {
            let mut share = f64::INFINITY;
            for (&e, &c) in &cap_left {
                let n = active.iter().filter(|&&k| legs[k].path.contains(&e)).count();
                if n > 0 {
                    share = share.min(c / n as f64);
                }
            }
            for &k in &active {
                if let Some(c) = legs[k].cap {
                    share = share.min(c - rate[&k]);
                }
            }
            if !share.is_finite() {
                for &k in &active {
                    rate.insert(k, f64::INFINITY);
                }
                break;
            }
            for &k in &active {
                *rate.get_mut(&k).expect("leg") += share;
                for e in &legs[k].path {
                    *cap_left.get_mut(e).expect("edge") -= share;
                }
            }
            active.retain(|&k| {
                let capped = legs[k].cap.is_some_and(|c| rate[&k] >= c * (1.0 - 1e-12));
                let saturated = legs[k]
                    .path
                    .iter()
                    .any(|e| cap_left[e] <= 1e-12 * self.edges[*e].capacity.max(1.0));
                !(capped || saturated)
            });
        }
        rate
    }

    /// SPOTLAB: PP package 4. [`Self::project_admission_at`] of *grouped*
    /// transfers: a logical transfer made of several legs (a PP KV transfer,
    /// one leg per node pair) takes one slot, all its legs enter together,
    /// and the slot frees when its last leg completes. `pending` holds the
    /// groups in queue order, each a list of legs; `active(id)` names the
    /// group key of an in-flight transfer holding a slot (`None`: not one).
    /// Returns per group: `enter` and `flowing` of its earliest leg, and the
    /// completion (`end`) of its last leg. With one leg per group and one
    /// in-flight flow per key this is [`Self::project_admission_at`].
    /// With bucket events enabled each leg takes one slot (labeled
    /// approximation: buckets are a test-only mode).
    pub fn project_group_admission_at(
        &self,
        at: f64,
        active: &dyn Fn(&str) -> Option<u64>,
        slots: usize,
        pending: &[Vec<PendingFlow>],
    ) -> Vec<Admitted> {
        let flat: Vec<PendingFlow> = pending.iter().flatten().cloned().collect();
        let group_of: Vec<usize> = pending
            .iter()
            .enumerate()
            .flat_map(|(g, legs)| std::iter::repeat(g).take(legs.len()))
            .collect();
        let none = Admitted {
            enter: f64::INFINITY,
            flowing: f64::INFINITY,
            latency_left: 0.0,
            end: f64::INFINITY,
        };
        let fold = |legs: Vec<Admitted>| -> Vec<Admitted> {
            let mut out = vec![none; pending.len()];
            let mut seen = vec![false; pending.len()];
            for (k, a) in legs.into_iter().enumerate() {
                let g = group_of[k];
                let o = &mut out[g];
                if !seen[g] {
                    *o = a;
                    seen[g] = true;
                    continue;
                }
                o.enter = o.enter.min(a.enter);
                if a.flowing < o.flowing {
                    o.flowing = a.flowing;
                    o.latency_left = a.latency_left;
                }
                o.end = o.end.max(a.end);
            }
            out
        };
        // A group with no legs (a zero-byte transfer) completes as it
        // enters: in queue order, once a slot is free (review), holding none.
        let entered_empty = |mut out: Vec<Admitted>, at: &[Option<f64>]| {
            for (o, t) in out.iter_mut().zip(at) {
                if let Some(t) = *t {
                    *o = Admitted { enter: t, flowing: t, latency_left: 0.0, end: t };
                }
            }
            out
        };
        if self.bucket_mode {
            // Labeled approximation (test-only mode): an empty group enters now.
            let legs = self.project_bucket_admission(at, &|id| active(id).is_some(), slots, &flat);
            let t = self.now.max(at);
            let empty: Vec<Option<f64>> = pending.iter().map(|g| g.is_empty().then_some(t)).collect();
            return entered_empty(fold(legs), &empty);
        }
        let n = flat.len();
        let groups = pending.len();
        let slots = slots.max(1);
        let seeds: Vec<&[EdgeId]> = flat.iter().map(|p| p.path.as_slice()).collect();
        let mut pr = self.projection(&seeds, &|id, _| active(id).is_some());
        self.proj_until(&mut pr, self.now, at);
        let mut out = vec![none; n];
        // Slots held by in-flight groups: legs left per key.
        let mut held_keys: HashMap<u64, usize> = HashMap::new();
        for f in pr.fl.iter().filter(|f| f.own) {
            if let Some(k) = active(&f.id) {
                *held_keys.entry(k).or_default() += 1;
            }
        }
        let mut held = held_keys.len();
        let mut empty_at: Vec<Option<f64>> = vec![None; groups];
        let mut legs_left: Vec<usize> = pending.iter().map(Vec::len).collect();
        let mut g = 0;
        let mut k0 = 0; // first leg of group g in `flat`
        let mut ended = 0;
        let mut t = self.now.max(at);
        while ended < n || g < groups {
            while g < groups && held < slots {
                for q in k0..k0 + pending[g].len() {
                    let p = &flat[q];
                    let path: Vec<EdgeId> = p.path.iter().map(|&e| pr.map[e]).collect();
                    let alone_rate = path
                        .iter()
                        .map(|&e| pr.edges[e].capacity)
                        .chain(p.cap)
                        .fold(f64::INFINITY, f64::min);
                    let f = ProjFlow {
                        id: format!("{VIRTUAL_ID}{q:08}"),
                        path,
                        cap: p.cap,
                        class: p.class,
                        deadline: p.deadline,
                        latency: p.latency.max(0.0),
                        bytes: p.bytes.max(0.0),
                        own: false,
                        alone_rate,
                        pending: Some(q),
                    };
                    let pos = self.fill_pos(&pr.fl, &f);
                    pr.fl.insert(pos, f);
                    out[q].enter = t;
                }
                if pending[g].is_empty() {
                    empty_at[g] = Some(t);
                } else {
                    held += 1;
                }
                k0 += pending[g].len();
                g += 1;
            }
            let rates = self.proj_rates(&pr);
            for (f, &r) in pr.fl.iter().zip(&rates) {
                if let Some(i) = f.pending {
                    if out[i].flowing == f64::INFINITY && (r > 0.0 || f.bytes <= DONE_EPSILON_BYTES) {
                        out[i].flowing = t;
                        out[i].latency_left = f.latency;
                    }
                }
            }
            match proj_step(&mut pr.fl, &rates, t) {
                Some((dt, done)) => {
                    t += dt;
                    for f in done {
                        if f.own {
                            if let Some(k) = active(&f.id) {
                                if let Some(c) = held_keys.get_mut(&k) {
                                    *c -= 1;
                                    if *c == 0 {
                                        held_keys.remove(&k);
                                        held -= 1;
                                    }
                                }
                            }
                        }
                        if let Some(i) = f.pending {
                            if out[i].flowing == f64::INFINITY {
                                out[i].flowing = t;
                            }
                            out[i].end = t;
                            ended += 1;
                            let gi = group_of[i];
                            legs_left[gi] -= 1;
                            if legs_left[gi] == 0 {
                                held -= 1;
                            }
                        }
                    }
                }
                None => {
                    // Nothing completes: everything left runs uncontended,
                    // the remaining groups entering in order as slots free.
                    let mut free: Vec<f64> = held_keys
                        .keys()
                        .map(|&k| {
                            pr.fl
                                .iter()
                                .filter(|f| f.own && active(&f.id) == Some(k))
                                .map(|f| t + f.alone_s())
                                .fold(t, f64::max)
                        })
                        .collect();
                    let mut admitted_end: HashMap<usize, f64> = HashMap::new();
                    for f in pr.fl.iter() {
                        if let Some(i) = f.pending {
                            if out[i].flowing == f64::INFINITY {
                                out[i].flowing = t;
                                out[i].latency_left = f.latency;
                            }
                            out[i].end = t + f.alone_s();
                            let e = admitted_end.entry(group_of[i]).or_insert(t);
                            *e = e.max(out[i].end);
                        }
                    }
                    free.extend(admitted_end.values().copied());
                    free.extend(std::iter::repeat(t).take(slots.saturating_sub(held)));
                    let mut q = k0;
                    for (gi, legs) in pending.iter().enumerate().skip(g) {
                        free.sort_by(f64::total_cmp);
                        let enter = if free.is_empty() { t } else { free.remove(0) };
                        if legs.is_empty() {
                            empty_at[gi] = Some(enter);
                        }
                        let mut last = enter;
                        for p in legs {
                            let alone_rate = p
                                .path
                                .iter()
                                .map(|&e| self.edges[e].capacity)
                                .chain(p.cap)
                                .fold(f64::INFINITY, f64::min);
                            let secs = if p.bytes <= DONE_EPSILON_BYTES || alone_rate == f64::INFINITY {
                                0.0
                            } else if alone_rate > 0.0 {
                                p.bytes / alone_rate
                            } else {
                                f64::INFINITY
                            };
                            out[q] = Admitted {
                                enter,
                                flowing: enter,
                                latency_left: p.latency.max(0.0),
                                end: enter + p.latency.max(0.0) + secs,
                            };
                            last = last.max(out[q].end);
                            q += 1;
                        }
                        free.push(last);
                    }
                    break;
                }
            }
        }
        entered_empty(fold(out), &empty_at)
    }

    /// SPOTLAB: PP package 4. Withdraw `id`'s queued completion for
    /// `owner` (a leg of a grouped transfer, reported once at its last leg
    /// instead). Returns whether it was queued.
    pub fn take_completion(&mut self, owner: Owner, id: &str) -> bool {
        let Some(set) = self.completed.get_mut(&owner) else {
            return false;
        };
        let was = set.remove(id);
        if set.is_empty() {
            self.completed.remove(&owner);
        }
        was
    }

    /// The in-flight transfers (with bytes or latency left) brought to
    /// `now` (the lazy progress of the fast-path advance applied at their
    /// current rates), in fill order, restricted and compacted to the
    /// component of shared edges reaching a `seeds` path or a transfer
    /// `own` picks.
    fn projection(&self, seeds: &[&[EdgeId]], own: &dyn Fn(&str, &Transfer) -> bool) -> Projection {
        let live: Vec<(&String, &Transfer)> = self
            .in_flight
            .iter()
            .filter(|(_, t)| t.bytes_remaining > DONE_EPSILON_BYTES || t.latency_remaining > 0.0)
            .collect();
        let mut on_edge: Vec<Vec<usize>> = vec![Vec::new(); self.edges.len()];
        for (i, (_, t)) in live.iter().enumerate() {
            for &e in &t.path {
                on_edge[e].push(i);
            }
        }
        let mut edge_in = vec![false; self.edges.len()];
        let mut keep = vec![false; live.len()];
        let mut frontier: Vec<EdgeId> = seeds.iter().flat_map(|p| p.iter().copied()).collect();
        for (i, (id, t)) in live.iter().enumerate() {
            if own(id, t) {
                keep[i] = true;
                frontier.extend(t.path.iter().copied());
            }
        }
        while let Some(e) = frontier.pop() {
            if std::mem::replace(&mut edge_in[e], true) {
                continue;
            }
            for &i in &on_edge[e] {
                if !keep[i] {
                    keep[i] = true;
                    frontier.extend(live[i].1.path.iter().copied());
                }
            }
        }
        let mut map = vec![usize::MAX; self.edges.len()];
        let mut edges = Vec::new();
        for (e, &inside) in edge_in.iter().enumerate() {
            if inside {
                map[e] = edges.len();
                edges.push(self.edges[e].clone());
            }
        }
        let mut fl: Vec<ProjFlow> = live
            .iter()
            .zip(&keep)
            .filter(|(_, k)| **k)
            .map(|((id, t), _)| {
                let mut dt = (self.now - t.last_update).max(0.0);
                let mut latency = t.latency_remaining;
                let l = latency.min(dt);
                latency -= l;
                dt -= l;
                let bytes = if t.rate > 0.0 { (t.bytes_remaining - t.rate * dt).max(0.0) } else { t.bytes_remaining };
                let alone_rate = t
                    .path
                    .iter()
                    .map(|&e| self.edges[e].capacity)
                    .chain(t.rate_cap)
                    .fold(f64::INFINITY, f64::min);
                ProjFlow {
                    id: (*id).clone(),
                    path: t.path.iter().map(|&e| map[e]).collect(),
                    cap: t.rate_cap,
                    class: t.class,
                    deadline: t.deadline,
                    latency,
                    bytes,
                    own: own(id, t),
                    alone_rate,
                    pending: None,
                }
            })
            .collect();
        let p = &self.sharing;
        if p.mode == SharingMode::MaxMin {
            fl.sort_by(|a, b| a.id.cmp(&b.id));
        } else {
            fl.sort_by(|a, b| fill_order(p, (a.class, a.deadline, &a.id), (b.class, b.deadline, &b.id)));
        }
        Projection { edges, fl, map }
    }

    /// Run a projection forward from `t` to `at` with no arrivals: the
    /// transfers completing on the way are removed, the rest progress to
    /// `at` (latency first, then bytes at their rates).
    fn proj_until(&self, pr: &mut Projection, mut t: f64, at: f64) {
        while t < at && !pr.fl.is_empty() {
            let rates = self.proj_rates(pr);
            let dt = pr
                .fl
                .iter()
                .zip(&rates)
                .filter_map(|(f, &r)| f.time_to_done(r))
                .fold(f64::INFINITY, f64::min);
            if t + dt <= at {
                if let Some((d, _)) = proj_step(&mut pr.fl, &rates, t) {
                    t += d;
                    continue;
                }
            }
            let span = at - t;
            for (f, &r) in pr.fl.iter_mut().zip(&rates) {
                let l = f.latency.min(span);
                f.latency -= l;
                let left = span - l;
                if left > 0.0 && r > 0.0 && r.is_finite() {
                    f.bytes = (f.bytes - r * left).max(0.0);
                }
            }
            break;
        }
    }

    /// Where `f` goes in fill order.
    fn fill_pos(&self, fl: &[ProjFlow], f: &ProjFlow) -> usize {
        let p = &self.sharing;
        if p.mode == SharingMode::MaxMin {
            return fl.len();
        }
        fl.partition_point(|x| {
            fill_order(p, (x.class, x.deadline, &x.id), (f.class, f.deadline, &f.id)) == std::cmp::Ordering::Less
        })
    }

    /// Rates of a projection's transfers (0 for those with no bytes left).
    fn proj_rates(&self, pr: &Projection) -> Vec<f64> {
        let idx: Vec<usize> = (0..pr.fl.len()).filter(|&i| pr.fl[i].bytes > DONE_EPSILON_BYTES).collect();
        let items: Vec<FlowItem<'_>> = idx
            .iter()
            .map(|&i| FlowItem {
                path: &pr.fl[i].path,
                cap: pr.fl[i].cap,
                class: pr.fl[i].class,
                deadline: pr.fl[i].deadline,
                id: &pr.fl[i].id,
            })
            .collect();
        let r = allocate(&self.sharing, &pr.edges, &items);
        let mut rates = vec![0.0; pr.fl.len()];
        for (k, &i) in idx.iter().enumerate() {
            rates[i] = r[k];
        }
        rates
    }

    fn add_starved(&mut self, dt: f64) {
        for (c, s) in self.starved_now.iter().enumerate() {
            if *s {
                self.class_stats[c].starved_s += dt;
            }
        }
    }

    fn record_completion(&mut self, id: &str, t: &Transfer) {
        let now = self.now;
        let elapsed = now - t.submitted_at;
        let slowdown = if t.alone_s > 0.0 && t.alone_s.is_finite() {
            elapsed / t.alone_s
        } else {
            1.0
        };
        let (deadline_met, slack) = match t.deadline {
            Some(d) => (Some(now <= d), Some(d - now)),
            None => (None, None),
        };
        let s = &mut self.class_stats[t.class.idx()];
        s.completed += 1;
        s.slowdown_sum += slowdown;
        if let Some(met) = deadline_met {
            s.with_deadline += 1;
            s.deadline_met += u64::from(met);
        }
        if matches!(t.owner, Owner::External | Owner::Handoff) {
            self.flow_stats.insert(
                id.to_string(),
                FlowStat {
                    class: t.class,
                    deadline_t: t.deadline,
                    submitted_at: t.submitted_at,
                    completed_at: now,
                    alone_s: t.alone_s,
                    slowdown,
                    deadline_met,
                    slack_at_completion: slack,
                },
            );
        }
    }
}

// ---- SPOTLAB: patch 7: classes, sharing modes, allocator -------------------

/// A rate below this (bytes/s) counts as starved.
const STARVED_RATE: f64 = 1.0;

/// SPOTLAB: patch 7. Traffic class of a flow (design §5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub enum FlowClass {
    /// Prefill → decode KV hand-offs (`Owner::Handoff`).
    #[default]
    Handoff,
    /// Recovery traffic: migrations, driver `rec:` flows.
    Rec,
    /// Driver weight loads (`wl:`, and any other driver flow).
    Wl,
    /// Tier promotions and writes (`Owner::Worker`, `Owner::Write`).
    Offload,
}

impl FlowClass {
    pub const COUNT: usize = 4;
    pub const ALL: [FlowClass; Self::COUNT] = [
        FlowClass::Handoff,
        FlowClass::Rec,
        FlowClass::Wl,
        FlowClass::Offload,
    ];

    /// Class of a flow from its owner and, for driver flows, its id prefix
    /// (`rec:` → rec; `wl:` and anything else → wl).
    pub fn of(owner: Owner, id: &str) -> Self {
        match owner {
            Owner::Handoff => FlowClass::Handoff,
            Owner::Worker(_) | Owner::Write => FlowClass::Offload,
            Owner::External if id.starts_with("rec:") => FlowClass::Rec,
            Owner::External => FlowClass::Wl,
            // SPOTLAB: patch 8. Engine-owned decode migrations.
            Owner::Migration => FlowClass::Rec,
        }
    }

    pub fn idx(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            FlowClass::Handoff => "handoff",
            FlowClass::Rec => "rec",
            FlowClass::Wl => "wl",
            FlowClass::Offload => "offload",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.name() == s)
    }
}

/// SPOTLAB: patch 7. `[network] sharing`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SharingMode {
    /// Per-flow max-min fairness (the pre-patch-7 allocator, bit-identical).
    #[default]
    MaxMin,
    /// ETS-like: per-class virtual NIC capacities `w_c/Σw × C_e` with
    /// shared non-NIC edges (pass 1), then max-min over the residual across
    /// all classes (pass 2); a flow's rate is the sum.
    Weighted,
    /// Classes filled one after another by priority, max-min within a
    /// class, over the residual capacities. Starvation possible.
    StrictPriority,
    /// Classes by priority as in `StrictPriority`; within a class each
    /// flow in (deadline, id) order takes all it can.
    EdfWithinClass,
}

impl SharingMode {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "max_min" => SharingMode::MaxMin,
            "weighted" => SharingMode::Weighted,
            "strict_priority" => SharingMode::StrictPriority,
            "edf_within_class" => SharingMode::EdfWithinClass,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            SharingMode::MaxMin => "max_min",
            SharingMode::Weighted => "weighted",
            SharingMode::StrictPriority => "strict_priority",
            SharingMode::EdfWithinClass => "edf_within_class",
        }
    }
}

/// SPOTLAB: patch 7. Sharing mode with its per-class parameters, indexed
/// by [`FlowClass::idx`].
#[derive(Debug, Clone, PartialEq)]
pub struct SharingPolicy {
    pub mode: SharingMode,
    /// `weighted`: class weights (finite, ≥ 0, not all 0). Default all 1.
    pub weights: [f64; FlowClass::COUNT],
    /// `strict_priority` / `edf_within_class`: lower is served first; ties
    /// by class order. Default handoff 0, rec 1, wl 2, offload 3.
    pub priority: [u32; FlowClass::COUNT],
}

impl Default for SharingPolicy {
    fn default() -> Self {
        Self {
            mode: SharingMode::MaxMin,
            weights: [1.0; FlowClass::COUNT],
            priority: [0, 1, 2, 3],
        }
    }
}

impl SharingPolicy {
    pub fn validate(&self) -> Result<(), String> {
        if self.weights.iter().any(|w| !(w.is_finite() && *w >= 0.0))
            || !(self.weights.iter().sum::<f64>() > 0.0)
        {
            return Err(format!(
                "class weights {:?} must be finite, >= 0, and not all 0",
                self.weights
            ));
        }
        Ok(())
    }

    /// Fill rank of class `c`: its priority in the priority modes, then the
    /// class order.
    fn rank(&self, c: FlowClass) -> (u32, FlowClass) {
        match self.mode {
            SharingMode::StrictPriority | SharingMode::EdfWithinClass => {
                (self.priority[c.idx()], c)
            }
            _ => (0, c),
        }
    }
}

/// SPOTLAB: patch 7. Per-class accounting.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ClassStats {
    /// Σ over NIC edges of bytes moved ÷ edge capacity: seconds of a whole
    /// NIC edge the class used.
    pub nic_seconds: f64,
    /// Seconds during which some backlogged flow of the class got no
    /// bandwidth (rate < 1 B/s).
    pub starved_s: f64,
    /// Completed flows.
    pub completed: u64,
    /// Σ slowdown (actual ÷ alone-on-path) over completed flows.
    pub slowdown_sum: f64,
    /// Completed flows with a deadline, and those that met it.
    pub with_deadline: u64,
    pub deadline_met: u64,
}

impl ClassStats {
    pub fn mean_slowdown(&self) -> Option<f64> {
        (self.completed > 0).then(|| self.slowdown_sum / self.completed as f64)
    }
}

/// SPOTLAB: patch 7. Completion record of a driver flow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlowStat {
    pub class: FlowClass,
    pub deadline_t: Option<f64>,
    pub submitted_at: f64,
    pub completed_at: f64,
    /// Latency + bytes ÷ bottleneck (edges and cap) at submission.
    pub alone_s: f64,
    /// (completed − submitted) ÷ alone_s; 1 when alone_s is 0.
    pub slowdown: f64,
    pub deadline_met: Option<bool>,
    /// deadline − completion (negative when missed).
    pub slack_at_completion: Option<f64>,
}

/// One flow as the allocator sees it.
struct FlowItem<'a> {
    path: &'a [EdgeId],
    cap: Option<f64>,
    class: FlowClass,
    deadline: Option<f64>,
    id: &'a str,
}

/// Fill order: (class rank, deadline with none = +∞, id).
fn fill_order(
    p: &SharingPolicy,
    a: (FlowClass, Option<f64>, &str),
    b: (FlowClass, Option<f64>, &str),
) -> std::cmp::Ordering {
    let d = |x: Option<f64>| x.unwrap_or(f64::INFINITY);
    p.rank(a.0)
        .cmp(&p.rank(b.0))
        .then_with(|| d(a.1).total_cmp(&d(b.1)))
        .then_with(|| a.2.cmp(b.2))
}

/// SPOTLAB: patch 8. Id of the virtual flow of an estimate or projection:
/// sorts after every real id with the same class and deadline.
const VIRTUAL_ID: &str = "\u{10FFFF}virtual";

/// SPOTLAB: patch 8. One transfer of a forward projection.
#[derive(Clone, Debug)]
struct ProjFlow {
    id: String,
    path: Vec<EdgeId>,
    cap: Option<f64>,
    class: FlowClass,
    deadline: Option<f64>,
    latency: f64,
    bytes: f64,
    own: bool,
    /// Bottleneck of its path and cap, bytes/s.
    alone_rate: f64,
    /// Index of the pending transfer it is (`Flows::project_admission`).
    pending: Option<usize>,
}

/// SPOTLAB: patch 8. A projection's state: its transfers over its compacted
/// edges, and the map from graph edge ids to those (`usize::MAX` outside).
struct Projection {
    edges: Vec<Edge>,
    fl: Vec<ProjFlow>,
    map: Vec<usize>,
}

/// SPOTLAB: patch 8 (round 4). A transfer a projection admits (not in
/// flight yet): its path, bytes, latency, cap, class and deadline.
#[derive(Clone, Debug, PartialEq)]
pub struct PendingFlow {
    pub path: Vec<EdgeId>,
    pub bytes: f64,
    pub latency: f64,
    pub cap: Option<f64>,
    pub class: FlowClass,
    pub deadline: Option<f64>,
}

/// SPOTLAB: patch 8 (round 4). A pending transfer's projected admission
/// (absolute s): when it enters (takes a slot and its flow starts), when it
/// first receives bandwidth service (or starts paying latency), the latency
/// it still had to pay then, and when it completes (`+∞` if never). Legacy
/// latency requires a bandwidth share. In bucket mode it starts at entry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Admitted {
    pub enter: f64,
    pub flowing: f64,
    pub latency_left: f64,
    pub end: f64,
}

impl ProjFlow {
    /// Remaining time alone on its path (uncontended).
    fn alone_s(&self) -> f64 {
        self.latency
            + if self.bytes <= DONE_EPSILON_BYTES || self.alone_rate == f64::INFINITY {
                0.0
            } else if self.alone_rate > 0.0 {
                self.bytes / self.alone_rate
            } else {
                f64::INFINITY
            }
    }

    fn time_to_done(&self, rate: f64) -> Option<f64> {
        if self.bytes <= DONE_EPSILON_BYTES || rate == f64::INFINITY {
            Some(self.latency)
        } else if rate > 0.0 {
            Some(self.latency + self.bytes / rate)
        } else {
            None
        }
    }
}

/// SPOTLAB: patch 8. Advance a projection at `rates` to its next
/// completion: the delay and the completed transfers (removed from `fl`).
/// `None` when nothing can complete at these rates.
fn proj_step(fl: &mut Vec<ProjFlow>, rates: &[f64], now: f64) -> Option<(f64, Vec<ProjFlow>)> {
    let ttd: Vec<Option<f64>> = fl.iter().zip(rates).map(|(f, &r)| f.time_to_done(r)).collect();
    let dt = ttd.iter().flatten().copied().fold(f64::INFINITY, f64::min);
    if !dt.is_finite() {
        return None;
    }
    let eps = (now.abs() + dt) * 4.0 * f64::EPSILON + DONE_EPSILON_SECONDS;
    let mut done = Vec::new();
    let mut keep = Vec::with_capacity(fl.len());
    for ((mut f, d), &r) in fl.drain(..).zip(ttd).zip(rates) {
        if d.is_some_and(|d| d <= dt + eps) {
            done.push(f);
            continue;
        }
        let mut left = dt;
        let l = f.latency.min(left);
        f.latency -= l;
        left -= l;
        if left > 0.0 && r > 0.0 {
            f.bytes = (f.bytes - r * left).max(0.0);
        }
        keep.push(f);
    }
    *fl = keep;
    Some((dt, done))
}

/// SPOTLAB: patch 7. Rates for `items` (in fill order) over `edges` under
/// `p`.
fn allocate(p: &SharingPolicy, edges: &[Edge], items: &[FlowItem<'_>]) -> Vec<f64> {
    let caps: Vec<Option<f64>> = items.iter().map(|f| f.cap).collect();
    let paths: Vec<&[EdgeId]> = items.iter().map(|f| f.path).collect();
    let mut residual: Vec<f64> = edges.iter().map(|e| e.capacity).collect();
    match p.mode {
        SharingMode::MaxMin => progressive_fill(&paths, &caps, &mut residual),
        SharingMode::Weighted => {
            let ne = edges.len();
            let k = FlowClass::COUNT;
            let total_w: f64 = p.weights.iter().sum();
            // Pass 1: NIC edge e of class c is virtual edge ne + e·K + c.
            let mut residual1: Vec<f64> = residual.clone();
            residual1.resize(ne * (k + 1), 0.0);
            for (e, edge) in edges.iter().enumerate() {
                if edge.nic {
                    for c in 0..k {
                        residual1[ne + e * k + c] = p.weights[c] / total_w * edge.capacity;
                    }
                }
            }
            let virt: Vec<Vec<EdgeId>> = items
                .iter()
                .map(|f| {
                    f.path
                        .iter()
                        .map(|&e| {
                            if edges[e].nic {
                                ne + e * k + f.class.idx()
                            } else {
                                e
                            }
                        })
                        .collect()
                })
                .collect();
            let paths1: Vec<&[EdgeId]> = virt.iter().map(Vec::as_slice).collect();
            let r1 = progressive_fill(&paths1, &caps, &mut residual1);
            // Pass 2: max-min over what pass 1 left on the real edges.
            for (f, &r) in items.iter().zip(&r1) {
                for &e in f.path {
                    residual[e] = (residual[e] - r).max(0.0);
                }
            }
            let caps2: Vec<Option<f64>> = caps
                .iter()
                .zip(&r1)
                .map(|(c, &r)| c.map(|c| (c - r).max(0.0)))
                .collect();
            let r2 = progressive_fill(&paths, &caps2, &mut residual);
            r1.iter()
                .zip(&r2)
                .map(|(&a, &b)| if a == f64::INFINITY { a } else { a + b })
                .collect()
        }
        SharingMode::StrictPriority | SharingMode::EdfWithinClass => {
            let mut rates = vec![0.0; items.len()];
            let mut i = 0;
            while i < items.len() {
                // Items are sorted by class rank: one group per rank.
                let rank = p.rank(items[i].class).0;
                let j = i + items[i..]
                    .iter()
                    .position(|f| p.rank(f.class).0 != rank)
                    .unwrap_or(items.len() - i);
                if p.mode == SharingMode::StrictPriority {
                    let r = progressive_fill(&paths[i..j], &caps[i..j], &mut residual);
                    rates[i..j].copy_from_slice(&r);
                } else {
                    for (k, f) in items[i..j].iter().enumerate() {
                        let cap = f.cap.unwrap_or(f64::INFINITY);
                        let r = f
                            .path
                            .iter()
                            .map(|&e| residual[e])
                            .fold(cap, f64::min)
                            .max(0.0);
                        for &e in f.path {
                            residual[e] = (residual[e] - r).max(0.0);
                        }
                        rates[i + k] = r;
                    }
                }
                i = j;
            }
            rates
        }
    }
}

/// Max-min fair rates by progressive filling of `paths` (each with an
/// optional private cap) over `residual`, which is left with what remains.
/// Transfers are bucketed by edge and private caps are ordered once; each
/// transfer is frozen exactly once. Identical, operation for operation, to
/// the pre-patch-7 `recompute_rates`, and independent of the order of
/// `paths` (every freeze subtracts one value; equal caps freeze
/// consecutively), which the `max_min` regression test checks.
fn progressive_fill(paths: &[&[EdgeId]], caps: &[Option<f64>], residual: &mut [f64]) -> Vec<f64> {
    let n = paths.len();
    let ne = residual.len();
    let mut rate = vec![0.0; n];
    let mut load: Vec<usize> = vec![0; ne];
    let mut on_edge: Vec<Vec<usize>> = vec![Vec::new(); ne];
    let mut frozen = vec![false; n];
    let mut unfrozen = 0usize;
    for (i, path) in paths.iter().enumerate() {
        if path.is_empty() {
            // No shared edges: a private cap binds, otherwise the
            // transfer is unconstrained and therefore instantaneous.
            rate[i] = caps[i].unwrap_or(f64::INFINITY);
            frozen[i] = true;
            continue;
        }
        unfrozen += 1;
        for &e in path.iter() {
            load[e] += 1;
            on_edge[e].push(i);
        }
    }
    let mut cap_order: Vec<(usize, f64)> = caps
        .iter()
        .enumerate()
        .filter_map(|(i, c)| c.map(|cap| (i, cap)))
        .collect();
    cap_order.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut cap_cursor = 0;
    while unfrozen > 0 {
        // Most contended edge: smallest fair share among edges with load.
        let mut best: Option<(EdgeId, f64)> = None;
        for (e, &l) in load.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let share = residual[e] / l as f64;
            if best.is_none_or(|(_, s)| share < s) {
                best = Some((e, share));
            }
        }
        // A private rate cap is an edge with one member. If it is the
        // tightest constraint, freeze just that transfer and return its
        // unused shared-edge capacity to the rest.
        while cap_order.get(cap_cursor).is_some_and(|(i, _)| frozen[*i]) {
            cap_cursor += 1;
        }
        let capped = cap_order.get(cap_cursor).copied();
        if let Some((i, cap)) = capped {
            if best.is_none_or(|(_, share)| cap < share) {
                frozen[i] = true;
                unfrozen -= 1;
                rate[i] = cap.max(0.0);
                for &e in paths[i].iter() {
                    residual[e] = (residual[e] - cap).max(0.0);
                    load[e] -= 1;
                }
                continue;
            }
        }
        let Some((edge, share)) = best else { break };
        // Freeze every unfrozen transfer on that edge at `share`.
        let members = std::mem::take(&mut on_edge[edge]);
        for i in members {
            if frozen[i] {
                continue;
            }
            frozen[i] = true;
            unfrozen -= 1;
            rate[i] = share.max(0.0);
            for &e in paths[i].iter() {
                residual[e] = (residual[e] - share).max(0.0);
                load[e] -= 1;
            }
        }
    }
    rate
}

/// SPOTLAB: patch 7 (tests). Frozen verbatim copy of the pre-patch-7
/// allocator: the reference of the `max_min` bit-identity test.
#[cfg(test)]
mod legacy {
    use super::*;

    pub(super) fn recompute_rates(in_flight: &mut FxHashMap<String, Transfer>, edges: &[Edge]) {
        let mut ts: Vec<&mut Transfer> = in_flight
            .values_mut()
            .filter(|t| t.bytes_remaining > DONE_EPSILON_BYTES)
            .collect();
        let n = ts.len();
        let ne = edges.len();
        let mut residual: Vec<f64> = edges.iter().map(|e| e.capacity).collect();
        let mut load: Vec<usize> = vec![0; ne];
        let mut on_edge: Vec<Vec<usize>> = vec![Vec::new(); ne];
        let mut frozen = vec![false; n];
        let mut unfrozen = 0usize;
        for (i, t) in ts.iter_mut().enumerate() {
            if t.path.is_empty() {
                t.rate = t.rate_cap.unwrap_or(f64::INFINITY);
                frozen[i] = true;
                continue;
            }
            unfrozen += 1;
            for &e in &t.path {
                load[e] += 1;
                on_edge[e].push(i);
            }
        }
        let mut cap_order: Vec<(usize, f64)> = ts
            .iter()
            .enumerate()
            .filter_map(|(i, t)| t.rate_cap.map(|cap| (i, cap)))
            .collect();
        cap_order.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut cap_cursor = 0;
        while unfrozen > 0 {
            let mut best: Option<(EdgeId, f64)> = None;
            for (e, &l) in load.iter().enumerate() {
                if l == 0 {
                    continue;
                }
                let share = residual[e] / l as f64;
                if best.is_none_or(|(_, s)| share < s) {
                    best = Some((e, share));
                }
            }
            while cap_order.get(cap_cursor).is_some_and(|(i, _)| frozen[*i]) {
                cap_cursor += 1;
            }
            let capped = cap_order.get(cap_cursor).copied();
            if let Some((i, cap)) = capped {
                if best.is_none_or(|(_, share)| cap < share) {
                    frozen[i] = true;
                    unfrozen -= 1;
                    ts[i].rate = cap.max(0.0);
                    for &e in &ts[i].path {
                        residual[e] = (residual[e] - cap).max(0.0);
                        load[e] -= 1;
                    }
                    continue;
                }
            }
            let Some((edge, share)) = best else { break };
            let members = std::mem::take(&mut on_edge[edge]);
            for i in members {
                if frozen[i] {
                    continue;
                }
                frozen[i] = true;
                unfrozen -= 1;
                let t = &mut ts[i];
                t.rate = share.max(0.0);
                for &e in &t.path {
                    residual[e] = (residual[e] - share).max(0.0);
                    load[e] -= 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9 * b.abs().max(1.0)
    }

    #[test]
    fn one_transfer_runs_at_the_bottleneck() {
        let mut f = Flows::new();
        let fast = f.add_edge("fast", 100.0);
        let slow = f.add_edge("slow", 10.0);
        f.submit("a".into(), Owner::Handoff, vec![fast, slow], 100, 0.0, 0.0);
        assert!(approx(f.next_completion_delay().unwrap(), 10.0));
        assert!(f.advance(5.0).is_empty());
        assert!(approx(f.estimate_remaining("a"), 5.0));
        let done = f.advance(10.0);
        assert_eq!(done, vec![(Owner::Handoff, "a".to_string())]);
        assert_eq!(f.take_completed(Owner::Handoff).unwrap().len(), 1);
        assert!(approx(f.edges()[slow].bytes_moved, 100.0));
        assert!(approx(f.edges()[fast].bytes_moved, 100.0));
    }

    /// SPOTLAB: a cancel reports the bytes still unsent, including after the
    /// lazy fast path of `advance` (progress settled at the cancel).
    #[test]
    fn cancel_remaining_reports_unsent_bytes() {
        let mut f = Flows::new();
        let e = f.add_edge("e", 10.0);
        f.submit("a".into(), Owner::External, vec![e], 100, 0.0, 0.0);
        assert!(f.advance(1.0).is_empty());
        assert!(f.advance(3.0).is_empty()); // fast path: progress not yet applied
        assert!(approx(f.cancel_remaining("a").unwrap(), 70.0));
        assert!(f.cancel_remaining("a").is_none());
        assert!(f.next_completion_delay().is_none());
    }

    #[test]
    fn empty_completion_poll_returns_none() {
        let mut f = Flows::new();
        assert!(f.take_completed(Owner::Worker(0)).is_none());
    }

    #[test]
    fn two_on_one_edge_share_and_a_third_elsewhere_does_not() {
        let mut f = Flows::new();
        let e = f.add_edge("e", 10.0);
        let g = f.add_edge("g", 10.0);
        f.submit("a".into(), Owner::Worker(0), vec![e], 100, 0.0, 0.0);
        f.submit("b".into(), Owner::Worker(1), vec![e], 100, 0.0, 0.0);
        f.submit("c".into(), Owner::Worker(2), vec![g], 100, 0.0, 0.0);
        // a and b at 5 each: 20 s; c alone: 10 s.
        assert!(approx(f.next_completion_delay().unwrap(), 10.0));
        let done = f.advance(10.0);
        assert_eq!(done, vec![(Owner::Worker(2), "c".to_string())]);
        assert!(approx(f.estimate_remaining("a"), 10.0));
        let done = f.advance(20.0);
        assert_eq!(done.len(), 2);
        assert_eq!(
            f.take_completed(Owner::Worker(0)),
            Some(HashSet::from(["a".to_string()]))
        );
        assert_eq!(
            f.take_completed(Owner::Worker(1)),
            Some(HashSet::from(["b".to_string()]))
        );
    }

    #[test]
    fn a_remainder_below_the_clocks_resolution_counts_as_done() {
        // At t ≈ 16649 s the clock's ulp is ~3.6e-12 s. A transfer with
        // 2e-12 s of bytes left is neither drainable (its completion event
        // lands at the same instant) nor, under a fixed 1e-12 s epsilon,
        // done — the engine would re-fire that event forever.
        let mut f = Flows::new();
        let e = f.add_edge("pcie", 1e9);
        let t0 = 16648.7;
        f.submit("w".into(), Owner::Write, vec![e], 1_000_000_000, 0.0, t0);
        // Drain to 2e-12 s short of the end.
        let done = f.advance(t0 + 1.0 - 2e-12);
        assert!(
            done.iter().any(|(_, id)| id == "w"),
            "counted done within the clock's resolution"
        );
        assert_eq!(f.next_completion_delay(), None);
        assert_eq!(f.num_in_flight(), 0);
    }

    #[test]
    fn max_min_gives_the_uncontended_path_the_leftover() {
        // a: [x, y]; b: [x]. x = 10, y = 4. a is bounded by y at 4, so b
        // gets x's remaining 6, not 5.
        let mut f = Flows::new();
        let x = f.add_edge("x", 10.0);
        let y = f.add_edge("y", 4.0);
        f.submit("a".into(), Owner::Worker(0), vec![x, y], 40, 0.0, 0.0);
        f.submit("b".into(), Owner::Worker(1), vec![x], 60, 0.0, 0.0);
        // a: 40 / 4 = 10 s; b: 60 / 6 = 10 s.
        assert!(approx(f.next_completion_delay().unwrap(), 10.0));
        let done = f.advance(10.0);
        assert_eq!(done.len(), 2);
    }

    #[test]
    fn private_caps_leave_aggregate_capacity_for_other_transfers() {
        let mut f = Flows::new();
        let aggregate = f.add_edge("aggregate", 30.0);
        f.submit_capped(
            "striped".into(),
            Owner::Worker(0),
            vec![aggregate],
            100,
            0.0,
            Some(10.0),
            0.0,
        );
        f.submit_capped(
            "wide".into(),
            Owner::Worker(1),
            vec![aggregate],
            200,
            0.0,
            Some(30.0),
            0.0,
        );
        // The first transfer's private edge fixes it at 10; the second gets
        // the aggregate edge's remaining 20 rather than an equal 15/15.
        assert!(approx(f.estimate_remaining("striped"), 10.0));
        assert!(approx(f.estimate_remaining("wide"), 10.0));
        assert_eq!(f.advance(10.0).len(), 2);
    }

    #[test]
    fn a_completion_frees_capacity_for_the_rest() {
        let mut f = Flows::new();
        let e = f.add_edge("e", 10.0);
        f.submit("a".into(), Owner::Worker(0), vec![e], 50, 0.0, 0.0);
        f.submit("b".into(), Owner::Worker(0), vec![e], 100, 0.0, 0.0);
        // Both at 5: a done at 10 s (b has 50 left), then b alone at 10:
        // done at 15 s.
        assert!(approx(f.next_completion_delay().unwrap(), 10.0));
        f.advance(10.0);
        assert!(approx(f.next_completion_delay().unwrap(), 5.0));
        let done = f.advance(15.0);
        assert_eq!(done, vec![(Owner::Worker(0), "b".to_string())]);
        assert_eq!(f.take_completed(Owner::Worker(0)).unwrap().len(), 2);
        // Mean load on e over 15 s: (2 × 10 + 1 × 5) / 15.
        assert!(approx(f.edges()[e].mean_in_flight(15.0), 25.0 / 15.0));
    }

    #[test]
    fn latency_is_paid_before_bytes_and_zero_bytes_complete() {
        let mut f = Flows::new();
        let e = f.add_edge("e", 10.0);
        f.submit("a".into(), Owner::Handoff, vec![e], 100, 2.0, 0.0);
        assert!(approx(f.next_completion_delay().unwrap(), 12.0));
        f.advance(1.0);
        assert!(f.edges()[e].bytes_moved == 0.0);
        f.advance(2.0);
        assert!(approx(f.estimate_remaining("a"), 10.0));
        let done = f.advance(12.0);
        assert_eq!(done.len(), 1);
        f.submit("z".into(), Owner::Handoff, vec![e], 0, 0.0, 12.0);
        assert!(approx(f.next_completion_delay().unwrap(), 0.0));
        assert_eq!(f.advance(12.0).len(), 1);
    }

    #[test]
    fn load_integrals_move_on_loaded_edges_only() {
        let mut f = Flows::new();
        let used = f.add_edge("used", 10.0);
        let idle = f.add_edge("idle", 10.0);
        f.submit("a".into(), Owner::Worker(0), vec![used], 1000, 0.0, 0.0);
        f.submit("b".into(), Owner::Worker(1), vec![used], 1000, 0.0, 0.0);
        // Fast-path advances (nothing completes before t = 200).
        for t in [0.5, 1.25, 7.0, 30.0] {
            assert!(f.advance(t).is_empty());
        }
        assert_eq!(f.edges()[used].mean_in_flight(30.0), 2.0);
        assert_eq!(f.edges()[idle].mean_in_flight(30.0), 0.0);
        // A submission drains to its time on the slow path first.
        f.submit("c".into(), Owner::Worker(2), vec![idle], 10, 0.0, 40.0);
        assert_eq!(f.edges()[used].mean_in_flight(40.0), 2.0);
        assert_eq!(f.edges()[idle].mean_in_flight(40.0), 0.0);
        assert!(f.advance(40.5).is_empty());
        assert_eq!(f.edges()[idle].mean_in_flight(40.5), 0.5 / 40.5);
    }

    #[test]
    fn a_late_joiner_slows_the_others_from_its_arrival() {
        let mut f = Flows::new();
        let e = f.add_edge("e", 10.0);
        f.submit("a".into(), Owner::Worker(0), vec![e], 100, 0.0, 0.0);
        f.advance(5.0); // a: 50 left
        f.submit("b".into(), Owner::Worker(1), vec![e], 100, 0.0, 5.0);
        // a: 50 at 5/s → 10 s more; b: 100 at 5/s → 20 s (then alone).
        assert!(approx(f.next_completion_delay().unwrap(), 10.0));
        f.advance(15.0);
        assert!(approx(f.estimate_remaining("b"), 5.0)); // 50 left at 10/s
    }

    // ---- SPOTLAB: patch 7 ---------------------------------------------------

    /// Small deterministic generator (xorshift64*).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
    }


    /// A random multi-edge graph: `ne` edges, the first `nic` of them NIC
    /// edges, capacities in [1, 100) with some exact ties.
    fn random_edges(rng: &mut Rng, ne: usize, nic: usize) -> Flows {
        let mut f = Flows::new();
        for e in 0..ne {
            let cap = if rng.below(4) == 0 {
                50.0
            } else {
                1.0 + 99.0 * rng.unit()
            };
            let id = f.add_edge(format!("e{e}"), cap);
            if e < nic {
                f.mark_nic(id);
            }
        }
        f
    }

    /// Submit a random transfer `k` on `f`, returning its id.
    fn random_submit(rng: &mut Rng, f: &mut Flows, k: usize, now: f64) -> String {
        let ne = f.edges().len() as u64;
        let kind = rng.below(4) as usize;
        let (owner, id) = match kind {
            0 => (Owner::Handoff, format!("h{k}")),
            1 => (Owner::External, format!("rec:{k}")),
            2 => (Owner::External, format!("wl:{k}")),
            _ => (Owner::Worker(k % 3), format!("w{k}")),
        };
        let len = rng.below(4) as usize; // 0..=3 edges (0: private only)
        let mut path: Vec<EdgeId> = Vec::new();
        while path.len() < len {
            let e = rng.below(ne) as usize;
            if !path.contains(&e) {
                path.push(e);
            }
        }
        let cap = match rng.below(3) {
            0 => Some(if rng.below(3) == 0 { 20.0 } else { 1.0 + 60.0 * rng.unit() }),
            _ => None,
        };
        let cap = if path.is_empty() && cap.is_none() { Some(7.0) } else { cap };
        let bytes = 1 + rng.below(2000);
        let latency = if rng.below(3) == 0 { rng.unit() } else { 0.0 };
        f.submit_capped(id.clone(), owner, path, bytes, latency, cap, now);
        if rng.below(3) == 0 {
            f.tag(&id, None, Some(now + 50.0 * rng.unit()));
        }
        id
    }

    /// The pre-patch-7 allocator and `max_min` agree bit for bit: rates,
    /// next-completion times and completion sets, on randomized multi-edge
    /// scenarios with caps, latencies, capacity changes and cancels.
    #[test]
    fn max_min_is_bit_identical_to_the_legacy_allocator() {
        for seed in 1..=60u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
            let ne = 3 + rng.below(8) as usize;
            // Same draws for both graphs.
            let mut a = random_edges(&mut Rng(rng.0), ne, ne / 2);
            let mut b = random_edges(&mut rng, ne, ne / 2);
            for (ea, eb) in a.edges().iter().zip(b.edges()) {
                assert_eq!(ea.capacity.to_bits(), eb.capacity.to_bits());
            }
            b.legacy_allocator = true;
            let mut now = 0.0;
            let mut ids: Vec<String> = Vec::new();
            for k in 0..80 {
                match rng.below(10) {
                    0..=5 => {
                        let mut r2 = Rng(rng.0);
                        let id = random_submit(&mut rng, &mut a, k, now);
                        let id2 = random_submit(&mut r2, &mut b, k, now);
                        assert_eq!(id, id2);
                        ids.push(id);
                    }
                    6 => {
                        let e = rng.below(ne as u64) as usize;
                        let cap = 1.0 + 99.0 * rng.unit();
                        a.set_capacity(e, cap);
                        b.set_capacity(e, cap);
                    }
                    7 if !ids.is_empty() => {
                        let id = ids[rng.below(ids.len() as u64) as usize].clone();
                        a.cancel(&id);
                        b.cancel(&id);
                    }
                    _ => {}
                }
                let (da, db) = (a.next_completion_delay(), b.next_completion_delay());
                assert_eq!(da.map(f64::to_bits), db.map(f64::to_bits), "seed {seed} step {k}");
                for id in &ids {
                    assert_eq!(
                        a.in_flight.get(id).map(|t| t.rate.to_bits()),
                        b.in_flight.get(id).map(|t| t.rate.to_bits()),
                        "seed {seed} step {k} {id}"
                    );
                }
                // Move to the next completion, or a random time before it.
                let dt = match da {
                    Some(d) if rng.below(2) == 0 => d,
                    Some(d) => d * rng.unit(),
                    None => rng.unit(),
                };
                now += dt;
                let (ca, cb) = (a.advance(now), b.advance(now));
                assert_eq!(ca, cb, "seed {seed} step {k}");
            }
            // Drain both to the end.
            while let Some(d) = a.next_completion_delay() {
                assert_eq!(
                    Some(d.to_bits()),
                    b.next_completion_delay().map(f64::to_bits)
                );
                now += d;
                assert_eq!(a.advance(now), b.advance(now));
            }
            assert_eq!(b.next_completion_delay(), None);
            for (ea, eb) in a.edges().iter().zip(b.edges()) {
                assert_eq!(ea.bytes_moved.to_bits(), eb.bytes_moved.to_bits());
            }
        }
    }

    fn policy(mode: SharingMode) -> SharingPolicy {
        SharingPolicy {
            mode,
            ..SharingPolicy::default()
        }
    }

    const MODES: [SharingMode; 4] = [
        SharingMode::MaxMin,
        SharingMode::Weighted,
        SharingMode::StrictPriority,
        SharingMode::EdfWithinClass,
    ];

    /// Edge loads: Σ rates of backlogged transfers per edge.
    fn edge_sums(f: &Flows) -> Vec<f64> {
        let mut sum = vec![0.0; f.edges().len()];
        for t in f.in_flight.values() {
            if t.bytes_remaining > DONE_EPSILON_BYTES {
                for &e in &t.path {
                    sum[e] += t.rate;
                }
            }
        }
        sum
    }

    /// Per-edge capacity is conserved, and every backlogged, uncapped (or
    /// cap not binding), post-latency transfer crosses a saturated edge —
    /// in every mode.
    fn check_invariants(f: &mut Flows, ctx: &str) {
        f.ensure_rates();
        let sum = edge_sums(f);
        for (e, edge) in f.edges().iter().enumerate() {
            assert!(
                sum[e] <= edge.capacity * (1.0 + 1e-9) + 1e-9,
                "{ctx}: edge {e} over capacity: {} > {}",
                sum[e],
                edge.capacity
            );
        }
        for (id, t) in &f.in_flight {
            if t.bytes_remaining <= DONE_EPSILON_BYTES
                || t.latency_remaining > 0.0
                || t.path.is_empty()
                || t.rate_cap.is_some_and(|c| t.rate >= c * (1.0 - 1e-9))
            {
                continue;
            }
            let saturated = t
                .path
                .iter()
                .any(|&e| sum[e] >= f.edges()[e].capacity * (1.0 - 1e-9) - 1e-9);
            assert!(saturated, "{ctx}: {id} crosses no saturated edge");
        }
    }

    #[test]
    fn every_mode_conserves_capacity_and_saturates_a_bottleneck() {
        for mode in MODES {
            for seed in 1..=40u64 {
                let mut rng = Rng(seed.wrapping_mul(0xD1B5_4A32_D192_ED03) | 1);
                let ne = 3 + rng.below(8) as usize;
                let mut f = random_edges(&mut rng, ne, ne / 2);
                let mut p = policy(mode);
                p.weights = [1.0 + rng.below(4) as f64, 1.0, rng.below(3) as f64, 1.0];
                p.priority = [rng.below(4) as u32, 1, 2, rng.below(4) as u32];
                f.set_sharing(p).unwrap();
                let mut now = 0.0;
                for k in 0..60 {
                    random_submit(&mut rng, &mut f, k, now);
                    check_invariants(&mut f, &format!("{mode:?} seed {seed} step {k}"));
                    let d = f.next_completion_delay().unwrap_or(1.0);
                    now += if rng.below(2) == 0 { d } else { d * rng.unit() };
                    f.advance(now);
                }
            }
        }
    }

    /// Two sources (one NIC tx each) → one destination NIC rx: the
    /// multi-edge topology of design §7.
    fn two_sources_one_rx(mode: SharingMode, weights: [f64; 4]) -> (Flows, [EdgeId; 3]) {
        let mut f = Flows::new();
        let tx_a = f.add_edge("a:tx", 100.0);
        let tx_b = f.add_edge("b:tx", 100.0);
        let rx = f.add_edge("d:rx", 100.0);
        for e in [tx_a, tx_b, rx] {
            f.mark_nic(e);
        }
        f.set_sharing(SharingPolicy {
            mode,
            weights,
            ..SharingPolicy::default()
        })
        .unwrap();
        // Five hand-offs from A, one recovery flow from B, all into d.
        for i in 0..5 {
            f.submit(format!("h{i}"), Owner::Handoff, vec![tx_a, rx], 10_000, 0.0, 0.0);
        }
        f.submit("rec:m".into(), Owner::External, vec![tx_b, rx], 10_000, 0.0, 0.0);
        (f, [tx_a, tx_b, rx])
    }

    #[test]
    fn two_sources_one_rx_in_each_mode() {
        // max_min: six flows share rx equally.
        let (mut f, _) = two_sources_one_rx(SharingMode::MaxMin, [1.0; 4]);
        check_invariants(&mut f, "max_min");
        assert!(approx(f.rate_of("rec:m").unwrap(), 100.0 / 6.0));
        // weighted handoff 1 : rec 1 (wl, offload 0): rec is guaranteed half
        // of rx; it is alone in its class, so it gets exactly 50.
        let (mut f, _) = two_sources_one_rx(SharingMode::Weighted, [1.0, 1.0, 0.0, 0.0]);
        check_invariants(&mut f, "weighted");
        assert!(approx(f.rate_of("rec:m").unwrap(), 50.0));
        assert!(approx(f.rate_of("h0").unwrap(), 10.0));
        // strict priority (hand-off first): rec starves.
        let (mut f, _) = two_sources_one_rx(SharingMode::StrictPriority, [1.0; 4]);
        check_invariants(&mut f, "strict");
        assert_eq!(f.rate_of("rec:m").unwrap(), 0.0);
        assert!(approx(f.rate_of("h3").unwrap(), 20.0));
        // edf: hand-offs one at a time in (deadline, id) order; h1 has the
        // earliest deadline.
        let (mut f, _) = two_sources_one_rx(SharingMode::EdfWithinClass, [1.0; 4]);
        f.tag("h1", None, Some(5.0));
        check_invariants(&mut f, "edf");
        assert!(approx(f.rate_of("h1").unwrap(), 100.0));
        assert_eq!(f.rate_of("h0").unwrap(), 0.0);
        assert_eq!(f.rate_of("rec:m").unwrap(), 0.0);
    }

    /// Under `weighted`, each class with demand on a NIC edge gets at least
    /// its guaranteed share `w_c/Σw × C_e` there (or all it can use).
    #[test]
    fn weighted_guarantees_each_class_its_share_on_nic_edges() {
        for seed in 1..=40u64 {
            let mut rng = Rng(seed.wrapping_mul(0xA24B_AED4_963E_E407) | 1);
            let mut f = Flows::new();
            // One shared NIC edge; each flow also crosses a private-ish
            // access edge (non-NIC) that may bottleneck it.
            let nic = f.add_edge("nic", 100.0);
            f.mark_nic(nic);
            let weights = [
                1.0 + rng.below(4) as f64,
                1.0 + rng.below(4) as f64,
                rng.below(3) as f64,
                1.0,
            ];
            f.set_sharing(SharingPolicy {
                mode: SharingMode::Weighted,
                weights,
                ..SharingPolicy::default()
            })
            .unwrap();
            let classes = [
                (Owner::Handoff, "h"),
                (Owner::External, "rec:"),
                (Owner::External, "wl:"),
                (Owner::Worker(0), "w"),
            ];
            let mut demand = [0.0f64; 4];
            for k in 0..(2 + rng.below(10)) {
                let c = rng.below(4) as usize;
                let access = f.add_edge(format!("acc{k}"), 5.0 + 95.0 * rng.unit());
                let (owner, prefix) = classes[c];
                f.submit(format!("{prefix}{k}"), owner, vec![access, nic], 1000, 0.0, 0.0);
                demand[c] += f.edges()[access].capacity;
            }
            check_invariants(&mut f, &format!("seed {seed}"));
            let total_w: f64 = weights.iter().sum();
            let mut got = [0.0f64; 4];
            for t in f.in_flight.values() {
                got[t.class.idx()] += t.rate;
            }
            for c in 0..4 {
                if demand[c] == 0.0 {
                    continue;
                }
                let guarantee = (weights[c] / total_w * 100.0).min(demand[c]);
                assert!(
                    got[c] >= guarantee * (1.0 - 1e-9),
                    "seed {seed} class {c}: {} < {guarantee}",
                    got[c]
                );
            }
        }
    }

    #[test]
    fn strict_priority_reports_starvation() {
        let mut f = Flows::new();
        let e = f.add_edge("nic", 10.0);
        f.mark_nic(e);
        f.set_sharing(policy(SharingMode::StrictPriority)).unwrap();
        f.submit("h".into(), Owner::Handoff, vec![e], 100, 0.0, 0.0);
        f.submit("wl:x".into(), Owner::External, vec![e], 50, 0.0, 0.0);
        // The hand-off holds the whole edge for 10 s; wl starves meanwhile.
        assert!(approx(f.next_completion_delay().unwrap(), 10.0));
        f.advance(4.0); // fast path
        f.advance(10.0);
        assert!(approx(f.estimate_remaining("wl:x"), 5.0));
        f.advance(15.0);
        let stats = f.class_stats();
        let s = |c: FlowClass| stats[c.idx()].1;
        assert!(approx(s(FlowClass::Wl).starved_s, 10.0));
        assert_eq!(s(FlowClass::Handoff).starved_s, 0.0);
        // NIC-seconds: each class used the whole edge for 10 / 5 s.
        assert!(approx(s(FlowClass::Handoff).nic_seconds, 10.0));
        assert!(approx(s(FlowClass::Wl).nic_seconds, 5.0));
        // Slowdown: wl took 15 s against 5 s alone.
        let st = f.take_flow_stat("wl:x").unwrap();
        assert!(approx(st.slowdown, 3.0));
        assert_eq!(st.class, FlowClass::Wl);
        assert!(approx(s(FlowClass::Wl).mean_slowdown().unwrap(), 3.0));
        assert!(f.take_flow_stat("wl:x").is_none());
    }

    /// SPOTLAB (B1): a rate change that does not settle progress (here a new
    /// edge, as when a replacement node joins the graph) after a fast-path
    /// advance must not arm the completion late. One transfer of 10 B on a
    /// 1 B/s edge, submitted at 0, completes at 10 whatever else happens to
    /// the graph meanwhile.
    #[test]
    fn b1_rate_change_after_lazy_advance_keeps_completion_time() {
        let mut f = Flows::new();
        let e = f.add_edge("nic", 1.0);
        f.submit("wl:a".into(), Owner::External, vec![e], 10, 0.0, 0.0);
        assert!(f.advance(0.0).is_empty());
        assert!(approx(f.next_completion_delay().unwrap(), 10.0));
        // Fast path: nothing changes, nothing completes; progress stays lazy.
        assert!(f.advance(4.0).is_empty());
        // A rate-dirtying change that does not settle (another node's edge).
        let _other = f.add_edge("nic2", 5.0);
        // The next advance recomputes rates at the old clock (4.0).
        assert!(f.advance(5.0).is_empty());
        assert!(
            approx(f.next_completion_delay().unwrap(), 5.0),
            "armed at {:?}, expected 5.0 from t = 5",
            f.next_completion_delay()
        );
        assert!(f.advance(9.5).is_empty());
        let done = f.advance(10.0);
        assert_eq!(done, vec![(Owner::External, "wl:a".to_string())], "completes at t = 10");
    }

    #[test]
    fn capacity_change_charges_lazy_nic_seconds_at_the_old_capacity() {
        let mut f = Flows::new();
        let edge = f.add_edge("nic", 1.0);
        f.mark_nic(edge);
        f.submit("wl:a".into(), Owner::External, vec![edge], 10, 0.0, 0.0);
        assert!(f.advance(0.0).is_empty());
        assert!(f.advance(4.0).is_empty());
        assert_eq!(f.edges()[edge].bytes_moved, 0.0, "advance stayed lazy");

        f.set_capacity(edge, 2.0);
        assert_eq!(f.next_completion_delay(), Some(3.0));
        assert_eq!(f.edges()[edge].bytes_moved, 4.0);
        assert_eq!(f.class_stats[FlowClass::Wl.idx()].nic_seconds, 4.0);
        assert_eq!(f.advance(7.0), vec![(Owner::External, "wl:a".to_string())]);
        assert_eq!(f.edges()[edge].bytes_moved, 10.0);
        assert_eq!(f.class_stats[FlowClass::Wl.idx()].nic_seconds, 7.0);
    }

    /// The same through `next_completion_delay` directly (no advance between
    /// the change and the read): `cancel` of a sibling after a lazy advance.
    #[test]
    fn b1_cancel_after_lazy_advance_reads_correct_delay() {
        let mut f = Flows::new();
        let e = f.add_edge("nic", 2.0);
        let x = f.add_edge("x", 100.0);
        f.submit("wl:a".into(), Owner::External, vec![e], 10, 0.0, 0.0);
        f.submit("wl:b".into(), Owner::External, vec![x], 1000, 0.0, 0.0);
        assert!(f.advance(0.0).is_empty());
        // a alone on `nic`: 2 B/s, done at 5.
        assert!(f.advance(2.0).is_empty()); // fast path, a lazy at 0
        f.cancel("wl:b");
        assert!(
            approx(f.next_completion_delay().unwrap(), 3.0),
            "armed {:?} from t = 2, expected 3.0",
            f.next_completion_delay()
        );
    }

    /// SPOTLAB: patch 17. `class_stats_at(t)` is what a drain to `t` would
    /// leave in `class_stats` (bit for bit at a drain), stale rates
    /// included, and it changes nothing.
    #[test]
    fn patch17_class_stats_at_matches_a_drain() {
        let mut f = Flows::new();
        let e = f.add_edge("nic", 10.0);
        f.mark_nic(e);
        f.set_sharing(policy(SharingMode::StrictPriority)).unwrap();
        f.submit("h".into(), Owner::Handoff, vec![e], 100, 0.0, 0.0);
        f.submit("wl:x".into(), Owner::External, vec![e], 50, 0.0, 0.0);
        let at = |f: &Flows, t: f64, c: FlowClass| f.class_stats_at(t)[c.idx()];
        // Rates stale (just submitted): run on a scratch copy.
        assert!(f.rates_dirty);
        assert!(approx(at(&f, 4.0, FlowClass::Handoff).nic_seconds, 4.0));
        assert!(approx(at(&f, 4.0, FlowClass::Wl).starved_s, 4.0));
        assert!(f.rates_dirty, "the scratch drain left `f` alone");
        assert_eq!(f.class_stats, [ClassStats::default(); FlowClass::COUNT]);
        // Fresh rates: the hand-off holds the whole edge, wl starves.
        f.next_completion_delay();
        assert!(!f.rates_dirty);
        assert_eq!(f.class_stats_at(0.0), f.class_stats);
        assert!(approx(at(&f, 4.0, FlowClass::Handoff).nic_seconds, 4.0));
        assert_eq!(at(&f, 4.0, FlowClass::Wl).nic_seconds, 0.0);
        // A fast-path advance moves starvation, not the transfers.
        f.advance(4.0);
        assert_eq!(f.class_stats[FlowClass::Handoff.idx()].nic_seconds, 0.0);
        assert!(approx(f.class_stats[FlowClass::Wl.idx()].starved_s, 4.0));
        let want = f.class_stats_at(7.0);
        assert!(approx(want[FlowClass::Handoff.idx()].nic_seconds, 7.0));
        assert!(approx(want[FlowClass::Wl.idx()].starved_s, 7.0));
        let before = f.class_stats;
        for _ in 0..3 {
            assert_eq!(f.class_stats_at(7.0), want);
        }
        assert_eq!(f.class_stats, before);
        f.drain_to(7.0);
        assert_eq!(f.class_stats, want, "bit for bit at the drain");
        // Before the last advance: the stored accounting.
        assert_eq!(f.class_stats_at(5.0), f.class_stats);
        // Bytes moved are capped at the remainder (h ends at 10 s).
        assert!(approx(at(&f, 12.0, FlowClass::Handoff).nic_seconds, 10.0));
    }

    #[test]
    fn edf_serves_the_earliest_deadline_first_and_records_slack() {
        let mut f = Flows::new();
        let e = f.add_edge("nic", 10.0);
        f.set_sharing(policy(SharingMode::EdfWithinClass)).unwrap();
        f.submit("rec:late".into(), Owner::External, vec![e], 50, 0.0, 0.0);
        f.submit("rec:soon".into(), Owner::External, vec![e], 50, 0.0, 0.0);
        f.submit("rec:none".into(), Owner::External, vec![e], 10, 0.0, 0.0);
        f.tag("rec:late", None, Some(8.0));
        f.tag("rec:soon", None, Some(6.0));
        // soon: 0–5 s; late: 5–10 s; none (+∞ deadline): 10–11 s.
        assert_eq!(f.advance(5.0), vec![(Owner::External, "rec:soon".to_string())]);
        assert_eq!(f.advance(10.0), vec![(Owner::External, "rec:late".to_string())]);
        assert_eq!(f.advance(11.0).len(), 1);
        let soon = f.take_flow_stat("rec:soon").unwrap();
        assert_eq!(soon.deadline_met, Some(true));
        assert!(approx(soon.slack_at_completion.unwrap(), 1.0));
        let late = f.take_flow_stat("rec:late").unwrap();
        assert_eq!(late.deadline_met, Some(false));
        assert!(approx(late.slack_at_completion.unwrap(), -2.0));
        let none = f.take_flow_stat("rec:none").unwrap();
        assert_eq!(none.deadline_met, None);
        let rec = f.class_stats()[FlowClass::Rec.idx()].1;
        assert_eq!((rec.with_deadline, rec.deadline_met, rec.completed), (2, 1, 3));
    }

    #[test]
    fn deadlines_by_origin_tag_in_flight_transfers() {
        let mut f = Flows::new();
        let e = f.add_edge("e", 10.0);
        f.submit("a".into(), Owner::Handoff, vec![e], 100, 0.0, 0.0);
        f.tag("a", Some(3), None);
        f.submit("b".into(), Owner::Handoff, vec![e], 100, 0.0, 0.0);
        f.tag("b", Some(4), None);
        assert_eq!(f.set_deadline_by_origin(3, 9.0), 1);
        assert_eq!(f.set_deadline_by_origin(3, 12.0), 1);
        assert_eq!(f.deadline_of("a"), Some(9.0));
        assert_eq!(f.deadline_of("b"), None);
        assert_eq!(f.class_of("a"), Some(FlowClass::Handoff));
    }

    /// Review C3: a copy serialized after the decode migrations leaving the
    /// same node must not be priced as sharing (max_min) or queueing behind
    /// (edf: same class and deadline, the virtual flow sorts last → rate 0)
    /// them.
    #[test]
    fn estimate_without_own_migrations_prices_a_serialized_successor() {
        let mut f = Flows::new();
        let e = f.add_edge("nic", 10.0);
        f.submit("rec:mig:a:0".into(), Owner::Migration, vec![e], 1000, 0.0, 0.0);
        f.tag("rec:mig:a:0", Some(3), Some(50.0));
        let mine = |w: usize| w == 3;
        let other = |w: usize| w == 4;
        // max_min: half the NIC with it, all of it after it.
        assert!(approx(f.estimate_new_alloc(&[e], 100.0, 0.0, None, FlowClass::Rec, Some(50.0)), 20.0));
        let t = f.estimate_new_alloc_without(&[e], 100.0, 0.0, None, FlowClass::Rec, Some(50.0), Some(&mine));
        assert!(approx(t, 10.0), "{t}");
        // edf: same class and deadline → behind it, no bandwidth at all.
        f.set_sharing(policy(SharingMode::EdfWithinClass)).unwrap();
        assert_eq!(
            f.estimate_new_alloc(&[e], 100.0, 0.0, None, FlowClass::Rec, Some(50.0)),
            f64::INFINITY
        );
        let t = f.estimate_new_alloc_without(&[e], 100.0, 0.0, None, FlowClass::Rec, Some(50.0), Some(&mine));
        assert!(approx(t, 10.0), "{t}");
        // Another node's migration still counts; so does a non-migration flow from this node.
        assert_eq!(
            f.estimate_new_alloc_without(&[e], 100.0, 0.0, None, FlowClass::Rec, Some(50.0), Some(&other)),
            f64::INFINITY
        );
        f.submit("h".into(), Owner::Handoff, vec![e], 1000, 0.0, 0.0);
        f.tag("h", Some(3), Some(40.0));
        assert_eq!(
            f.estimate_new_alloc_without(&[e], 100.0, 0.0, None, FlowClass::Rec, Some(50.0), Some(&mine)),
            f64::INFINITY,
            "the hand-off (strictly prior class) is not ours to skip"
        );
    }

    #[test]
    fn estimate_new_alloc_runs_the_active_mode_with_caps() {
        let mut f = Flows::new();
        let e = f.add_edge("nic", 10.0);
        f.mark_nic(e);
        // Idle path: alone time; a cap binds.
        assert!(approx(
            f.estimate_new_alloc(&[e], 100.0, 1.0, None, FlowClass::Rec, None),
            11.0
        ));
        assert!(approx(
            f.estimate_new_alloc(&[e], 100.0, 0.0, Some(4.0), FlowClass::Rec, None),
            25.0
        ));
        f.submit("h".into(), Owner::Handoff, vec![e], 1000, 0.0, 0.0);
        f.submit("wl:x".into(), Owner::External, vec![e], 1000, 0.0, 0.0);
        // max_min: a third of 10.
        assert!(approx(
            f.estimate_new_alloc(&[e], 100.0, 0.0, None, FlowClass::Rec, None),
            30.0
        ));
        // strict (handoff, rec, wl, offload): rec waits behind the hand-off.
        f.set_sharing(policy(SharingMode::StrictPriority)).unwrap();
        assert_eq!(
            f.estimate_new_alloc(&[e], 100.0, 0.0, None, FlowClass::Rec, None),
            f64::INFINITY
        );
        // weighted, all weights 1: rec's quarter of the NIC in pass 1, plus
        // a third of the unclaimed offload quarter in pass 2 (3 flows).
        f.set_sharing(policy(SharingMode::Weighted)).unwrap();
        let t = f.estimate_new_alloc(&[e], 100.0, 0.0, None, FlowClass::Rec, None);
        assert!(approx(t, 100.0 / (2.5 + 2.5 / 3.0)), "{t}");
        // edf: an earlier-deadline hand-off-class flow preempts the
        // in-flight hand-off.
        f.set_sharing(policy(SharingMode::EdfWithinClass)).unwrap();
        assert!(approx(
            f.estimate_new_alloc(&[e], 100.0, 0.0, None, FlowClass::Handoff, Some(1.0)),
            10.0
        ));
        // The estimate changed nothing.
        assert!(approx(f.rate_of("h").unwrap(), 10.0));
    }

    #[test]
    fn sharing_policy_validation_and_names() {
        let mut f = Flows::new();
        let mut p = policy(SharingMode::Weighted);
        p.weights = [0.0; 4];
        assert!(f.set_sharing(p.clone()).is_err());
        p.weights = [1.0, -1.0, 1.0, 1.0];
        assert!(f.set_sharing(p).is_err());
        for m in MODES {
            assert_eq!(SharingMode::parse(m.name()), Some(m));
        }
        for c in FlowClass::ALL {
            assert_eq!(FlowClass::parse(c.name()), Some(c));
        }
        assert_eq!(FlowClass::of(Owner::External, "rec:x"), FlowClass::Rec);
        assert_eq!(FlowClass::of(Owner::External, "wl:x"), FlowClass::Wl);
        assert_eq!(FlowClass::of(Owner::Write, "x"), FlowClass::Offload);
    }

    // ---- SPOTLAB: patch 8 (round 3): projections ------------------------------

    fn mig(f: &mut Flows, id: &str, e: &[EdgeId], bytes: u64, cap: Option<f64>, origin: usize) {
        f.submit_capped(id.into(), Owner::Migration, e.to_vec(), bytes, 0.0, cap, f.now());
        f.tag(id, Some(origin), Some(100.0));
    }

    fn from3(o: Owner, origin: Option<usize>) -> bool {
        o == Owner::Migration && origin == Some(3)
    }

    /// The projection with no arrivals is the simulation with no arrivals:
    /// randomized scenarios in every mode (caps, latencies, deadlines,
    /// a partly drained state), every completion time.
    #[test]
    fn project_completions_matches_the_simulation_without_arrivals() {
        for mode in MODES {
            for seed in 1..=40u64 {
                let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
                let ne = 3 + rng.below(5) as usize;
                let mut f = random_edges(&mut rng, ne, 2);
                f.set_sharing(policy(mode)).unwrap();
                for k in 0..(2 + rng.below(8) as usize) {
                    random_submit(&mut rng, &mut f, k, 0.0);
                }
                // Partly drained, through the lazy fast path too.
                f.advance(0.0);
                let t1 = 0.5 * f.next_completion_delay().unwrap_or(1.0);
                f.advance(t1);
                let proj: HashMap<String, f64> = f.project_completions(&|_, _| true).into_iter().collect();
                let before: Vec<(String, f64)> = {
                    let ids: Vec<String> = f.in_flight.keys().cloned().collect();
                    let mut v: Vec<_> = ids.into_iter().map(|k| { let r = f.rate_of(&k).unwrap(); (k, r) }).collect();
                    v.sort_by(|a, b| a.0.cmp(&b.0));
                    v
                };
                // Read-only: the rates are untouched by the query.
                let again: Vec<(String, f64)> = {
                    let _ = f.project_completions(&|_, _| true);
                    let ids: Vec<String> = f.in_flight.keys().cloned().collect();
                    let mut v: Vec<_> = ids.into_iter().map(|k| { let r = f.rate_of(&k).unwrap(); (k, r) }).collect();
                    v.sort_by(|a, b| a.0.cmp(&b.0));
                    v
                };
                assert_eq!(before, again);
                let n = f.num_in_flight();
                let mut actual: HashMap<String, f64> = HashMap::new();
                for _ in 0..100 {
                    let Some(d) = f.next_completion_delay() else { break };
                    let now = f.now() + d;
                    for (_, id) in f.advance(now) {
                        actual.insert(id, now);
                    }
                }
                assert_eq!(actual.len(), n, "{mode:?} seed {seed}: all complete");
                for (id, t) in &actual {
                    let p = proj[id];
                    assert!((p - t).abs() <= 1e-6 * t.max(1.0), "{mode:?} seed {seed} {id}: projected {p}, actual {t}");
                }
            }
        }
    }

    fn pend(path: &[EdgeId], bytes: f64, cap: Option<f64>, class: FlowClass, deadline: Option<f64>) -> PendingFlow {
        PendingFlow {
            path: path.to_vec(),
            bytes,
            latency: 0.0,
            cap,
            class,
            deadline,
        }
    }

    fn is_mig3(id: &str) -> bool {
        id.starts_with("rec:mig:")
    }

    /// Round 4: the admission projection against the simulation itself. Random
    /// scenarios in every mode (caps, latencies, deadlines, competing traffic on
    /// the pending copies' destination edges): a clone of the flows admits the
    /// pending copies for real (submitted when a slot frees, as the engine's
    /// queue does) and their completions match the projection.
    #[test]
    fn project_admission_matches_a_real_admission_in_a_cloned_sim() {
        for mode in MODES {
            for seed in 1..=40u64 {
                let mut rng = Rng(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1);
                let ne = 3 + rng.below(5) as usize;
                let mut f = random_edges(&mut rng, ne, 2);
                f.set_sharing(policy(mode)).unwrap();
                for k in 0..(1 + rng.below(6) as usize) {
                    random_submit(&mut rng, &mut f, k, 0.0);
                }
                // The source's copies in flight (own: they hold the queue's slots).
                let src = 0;
                let n_own = rng.below(3) as usize;
                for k in 0..n_own {
                    let dst = 1 + rng.below(ne as u64 - 1) as usize;
                    let cap = (rng.below(2) == 0).then(|| 5.0 + 40.0 * rng.unit());
                    mig(&mut f, &format!("rec:mig:o{k}:0"), &[src, dst], 1 + rng.below(1500), cap, 3);
                }
                f.advance(0.0);
                let t1 = 0.3 * f.next_completion_delay().unwrap_or(1.0);
                f.advance(t1);
                let slots = 1 + rng.below(3) as usize;
                let pending: Vec<PendingFlow> = (0..1 + rng.below(3) as usize)
                    .map(|_| {
                        let dst = 1 + rng.below(ne as u64 - 1) as usize;
                        let cap = (rng.below(2) == 0).then(|| 5.0 + 40.0 * rng.unit());
                        PendingFlow {
                            latency: if rng.below(2) == 0 { 0.1 * rng.unit() } else { 0.0 },
                            ..pend(&[src, dst], 1.0 + rng.below(1500) as f64, cap, FlowClass::Rec, Some(100.0))
                        }
                    })
                    .collect();
                let proj = f.project_admission(&is_mig3, slots, &pending);
                // The real thing, on a clone.
                let mut g = f.clone();
                let mut held = g.in_flight.keys().filter(|k| is_mig3(k)).count();
                let mut q = 0;
                let mut ends = vec![f64::NAN; pending.len()];
                let id = |i: usize| format!("{VIRTUAL_ID}{i:08}");
                for _ in 0..200 {
                    while q < pending.len() && held < slots {
                        let p = &pending[q];
                        let now = g.now();
                        g.submit_capped(id(q), Owner::Migration, p.path.clone(), p.bytes as u64, p.latency, p.cap, now);
                        g.tag(&id(q), Some(3), p.deadline);
                        held += 1;
                        q += 1;
                    }
                    let Some(d) = g.next_completion_delay() else { break };
                    let now = g.now() + d;
                    for (_, done) in g.advance(now) {
                        if is_mig3(&done) || done.starts_with(VIRTUAL_ID) {
                            held -= 1;
                        }
                        if let Some(i) = (0..pending.len()).find(|&i| id(i) == done) {
                            ends[i] = now;
                        }
                    }
                    if ends.iter().all(|e| !e.is_nan()) {
                        break;
                    }
                }
                for (i, (a, real)) in proj.iter().zip(&ends).enumerate() {
                    assert!(
                        (a.end - real).abs() <= 1e-6 * real.max(1.0),
                        "{mode:?} seed {seed} pending {i}: projected {a:?}, real end {real}"
                    );
                    assert!(a.enter <= a.flowing && a.flowing <= a.end, "{a:?}");
                }
            }
        }
    }

    /// Round 5, #5: a projection requested at a caller's clock ahead of the
    /// flows' own (lazy progress, no advance since) equals the projection of
    /// flows actually advanced there (at each completion on the way, as the
    /// engine does).
    #[test]
    fn project_admission_at_a_later_clock_matches_an_advance_there() {
        for mode in MODES {
            for seed in 1..=40u64 {
                let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
                let ne = 3 + rng.below(5) as usize;
                let mut f = random_edges(&mut rng, ne, 2);
                f.set_sharing(policy(mode)).unwrap();
                for k in 0..(1 + rng.below(6) as usize) {
                    random_submit(&mut rng, &mut f, k, 0.0);
                }
                for k in 0..rng.below(3) as usize {
                    let dst = 1 + rng.below(ne as u64 - 1) as usize;
                    mig(&mut f, &format!("rec:mig:o{k}:0"), &[0, dst], 1 + rng.below(1500), None, 3);
                }
                f.advance(0.0);
                let span = f.next_completion_delay().unwrap_or(1.0);
                let at = (0.2 + 2.5 * rng.unit()) * span;
                let slots = 1 + rng.below(2) as usize;
                let dst = 1 + rng.below(ne as u64 - 1) as usize;
                let pending = [pend(&[0, dst], 1.0 + rng.below(1500) as f64, None, FlowClass::Rec, Some(100.0))];
                let lazy = f.project_admission_at(at, &is_mig3, slots, &pending)[0];
                // The engine's clock: an advance at each completion, then at `at`.
                let mut g = f.clone();
                while let Some(d) = g.next_completion_delay() {
                    if g.now() + d >= at {
                        break;
                    }
                    let t = g.now() + d;
                    g.advance(t);
                }
                g.advance(at);
                let real = g.project_admission(&is_mig3, slots, &pending)[0];
                assert!(lazy.enter >= at - 1e-9, "{mode:?} seed {seed}: {lazy:?}");
                for (a, b) in [(lazy.enter, real.enter), (lazy.end, real.end)] {
                    assert!(
                        (a - b).abs() <= 1e-6 * b.abs().max(1.0) || (a.is_infinite() && b.is_infinite()),
                        "{mode:?} seed {seed} at {at}: {lazy:?} vs advanced {real:?}"
                    );
                }
            }
        }
    }

    /// Round 3–4, M1: parallel capped copies leaving one node finish together,
    /// and a new copy starts by the queue's rule: at once while a slot is free,
    /// else when the first copy ahead completes (once, not k×).
    #[test]
    fn parallel_capped_copies_project_in_parallel() {
        let mut f = Flows::new();
        let e = f.add_edge("nic", 10.0);
        for k in 0..4 {
            mig(&mut f, &format!("rec:mig:{k}:0"), &[e], 25, Some(2.5), 3);
        }
        let done = f.project_completions(&from3);
        assert_eq!(done.len(), 4);
        assert!(done.iter().all(|(_, t)| approx(*t, 10.0)), "{done:?}");
        let new = [pend(&[e], 25.0, Some(2.5), FlowClass::Rec, Some(100.0))];
        // Four slots held: it starts when they end (all at 10), then runs alone.
        let a = f.project_admission(&is_mig3, 4, &new)[0];
        assert!(approx(a.enter, 10.0) && approx(a.end, 20.0), "{a:?}");
        // A fifth slot: it starts now and, capped, fits beside them (no NIC to share).
        f.cancel("rec:mig:3:0");
        let a = f.project_admission(&is_mig3, 4, &new)[0];
        assert!(approx(a.enter, 0.0) && approx(a.flowing, 0.0) && approx(a.end, 10.0), "{a:?}");
        // An aborted copy is simply gone from the projection (no stale end).
        for k in 0..3 {
            f.cancel(&format!("rec:mig:{k}:0"));
        }
        assert!(f.project_completions(&from3).is_empty());
    }

    /// Round 4, M1: more traffic on the destination link never makes a copy
    /// look sooner (the start is the queue's rule, not a rate comparison).
    #[test]
    fn destination_congestion_never_makes_a_copy_sooner() {
        for mode in MODES {
            for slots in [1, 2] {
                let mut f = Flows::new();
                f.set_sharing(policy(mode)).unwrap();
                let tx = f.add_edge("src_tx", 10.0);
                let rx1 = f.add_edge("dst1_rx", 10.0);
                let rx2 = f.add_edge("dst2_rx", 10.0);
                let rx3 = f.add_edge("dst3_rx", 10.0);
                let other = f.add_edge("x_tx", 10.0);
                mig(&mut f, "rec:mig:m0:0", &[tx, rx3], 100, None, 3);
                let to = |f: &Flows, rx: EdgeId| f.project_admission(&is_mig3, slots, &[pend(&[tx, rx], 10.0, None, FlowClass::Rec, Some(100.0))])[0];
                let idle1 = to(&f, rx1);
                let idle2 = to(&f, rx2);
                assert!(approx(idle1.end, idle2.end), "{mode:?}");
                f.submit("rec:x2".into(), Owner::External, vec![other, rx1], 10, 0.0, 0.0);
                let busy1 = to(&f, rx1);
                assert!(busy1.end >= idle1.end - 1e-9, "{mode:?} slots {slots}: {busy1:?} vs {idle1:?}");
                assert!(busy1.end >= to(&f, rx2).end - 1e-9, "{mode:?}: congested dst1 never beats idle dst2");
            }
        }
    }

    /// Round 3–4, M3: a transient higher-priority flow on the NIC (strict
    /// priority: the hand-off starves rec flows now) delays the copy's start
    /// (it first moves bytes once the hand-off is done), whether or not the
    /// source has copies ahead; it never makes it infinite.
    #[test]
    fn a_transient_priority_flow_delays_but_never_poisons_a_projection() {
        let mut f = Flows::new();
        let e = f.add_edge("nic", 10.0);
        f.set_sharing(policy(SharingMode::StrictPriority)).unwrap();
        f.submit("h".into(), Owner::Handoff, vec![e], 10, 0.0, 0.0);
        let new = [pend(&[e], 50.0, None, FlowClass::Rec, Some(100.0))];
        // No copy ahead: enters now, starved until 1, then 5 s.
        let a = f.project_admission(&is_mig3, 1, &new)[0];
        assert!(approx(a.enter, 0.0) && approx(a.flowing, 1.0) && approx(a.end, 6.0), "{a:?}");
        mig(&mut f, "rec:mig:a:0", &[e], 100, None, 3);
        assert_eq!(f.estimate_new_alloc(&[e], 100.0, 0.0, None, FlowClass::Rec, Some(100.0)), f64::INFINITY);
        // The hand-off ends at 1, then the copy ahead runs alone: 1 + 10.
        let done = f.project_completions(&from3);
        assert!(approx(done[0].1, 11.0), "{done:?}");
        let a = f.project_admission(&is_mig3, 1, &new)[0];
        assert!(approx(a.enter, 11.0) && approx(a.flowing, 11.0) && approx(a.end, 16.0), "{a:?}");
    }

    /// Round 3, M4: under `edf_within_class` a new hand-off queued behind
    /// in-flight ones (rate 0 now) is projected as a serial queue.
    #[test]
    fn edf_projects_a_serial_queue() {
        let mut f = Flows::new();
        let e = f.add_edge("nic", 10.0);
        f.set_sharing(policy(SharingMode::EdfWithinClass)).unwrap();
        f.submit("h1".into(), Owner::Handoff, vec![e], 50, 0.0, 0.0);
        f.tag("h1", Some(0), Some(5.0));
        f.submit("h2".into(), Owner::Handoff, vec![e], 20, 0.0, 0.0);
        f.tag("h2", Some(0), Some(5.0));
        assert_eq!(f.estimate_new_alloc(&[e], 100.0, 0.0, None, FlowClass::Handoff, Some(5.0)), f64::INFINITY);
        let a = f.project_admission(&|_| false, usize::MAX, &[pend(&[e], 100.0, None, FlowClass::Handoff, Some(5.0))])[0];
        assert!(approx(a.enter, 0.0) && approx(a.flowing, 7.0) && approx(a.end, 17.0), "{a:?}: 5 + 2 + 10");
        // An earlier deadline goes first.
        let a = f.project_admission(&|_| false, usize::MAX, &[pend(&[e], 100.0, None, FlowClass::Handoff, Some(1.0))])[0];
        assert!(approx(a.end, 10.0), "{a:?}");
    }

    /// Round 4, M4: a copy ahead stuck on a zero-capacity path holds its slot
    /// forever: the new copy never starts (∞, never NaN); with a free slot it
    /// runs, and unrelated transfers are left out of the projection.
    #[test]
    fn a_dead_path_projects_to_infinity_and_ends() {
        let mut f = Flows::new();
        let dead = f.add_edge("dead", 0.0);
        let other = f.add_edge("other", 10.0);
        mig(&mut f, "rec:mig:a:0", &[dead], 10, None, 3);
        f.submit("x".into(), Owner::External, vec![other], 10, 0.0, 0.0);
        let done = f.project_completions(&from3);
        assert_eq!(done, vec![("rec:mig:a:0".to_string(), f64::INFINITY)]);
        let new = [pend(&[other], 10.0, None, FlowClass::Rec, None)];
        let a = f.project_admission(&is_mig3, 1, &new)[0];
        assert!(a.enter == f64::INFINITY && a.end == f64::INFINITY, "{a:?}");
        let a = f.project_admission(&is_mig3, 2, &new)[0];
        assert!(approx(a.enter, 0.0) && approx(a.end, 2.0), "{a:?}: shares `other` with x only");
    }
}

#[cfg(test)]
#[path = "flows/bucket_tests.rs"]
mod bucket_tests;

#[cfg(test)]
mod group_alone_tests {
    use super::*;

    /// Review: legs with different latencies. A (no latency) and B
    /// (latency 10) share a 10 B/s edge, 100 B each; B holds its share while
    /// paying latency, so both run at 5: A ends at 20, B has moved 50 by
    /// then and ends alone at 25. The alone time is 25 (not 10 + 20 = 30),
    /// equal to the allocator's own run, so an uncontended group's slowdown
    /// is 1, never below.
    #[test]
    fn group_alone_time_pays_each_legs_latency_while_holding_its_share() {
        let mut f = Flows::new();
        let e = f.add_edge("e", 10.0);
        let leg = |latency: f64| PendingFlow {
            path: vec![e],
            bytes: 100.0,
            latency,
            cap: None,
            class: FlowClass::default(),
            deadline: None,
        };
        let alone = f.group_alone_s(&[leg(0.0), leg(10.0)]);
        assert!((alone - 25.0).abs() < 1e-9, "{alone}");
        f.submit("a".into(), Owner::External, vec![e], 100, 0.0, 0.0);
        f.submit("b".into(), Owner::External, vec![e], 100, 10.0, 0.0);
        let mut ends = Vec::new();
        let mut now = 0.0;
        while let Some(d) = f.next_completion_delay() {
            now += d;
            for (_, id) in f.advance(now) {
                ends.push((id, now));
            }
        }
        assert_eq!(ends.len(), 2, "{ends:?}");
        assert!((ends[1].1 - alone).abs() < 1e-9, "{ends:?}");
    }
}
