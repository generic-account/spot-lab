//! Run outputs v1 observer (docs/design/outputs.md §2–§5, §8; schemas §6.7.3).
//!
//! A **write-only** recorder: the driver writes it from `&`-borrows of its own state, the engine's
//! read-only accessors (IL patch 17 `worker_gauges` / `flow_class_stats_at`, `worker_state`,
//! `request_worker`) and the `StepOutcome`s it already holds. Nothing in the simulation reads it;
//! it has no RNG and enqueues no events. The output level only changes the interval lengths and
//! which tables are written, never the simulation.
//!
//! **Clock-loop hook.** [`super::Driver::run`] calls [`Observer::tick`] after `should_stop` and
//! before processing the events at `t_next`. The state then is the one after every event
//! `< t_next`, which holds on `[now, t_next)`: occupancy integrates it there, and every series
//! closes its boundaries `b ≤ t_next` (gauges = state after all events `< b`). At the end,
//! [`Observer::finish`] closes up to `sim_end`; the last interval is closed and includes events
//! at `sim_end` (if `sim_end` was already a closed boundary, that interval is re-opened and
//! merged, so the grid stays the §6.7.3 grid).
//!
//! **Passes** (IterationInfo, reported at the pass's retirement): start-attributed counters go to
//! the interval holding the start, closed or open; pass time `[start, min(end, removal, sim_end))`
//! is split pro rata: the part before the open interval is added to the closed intervals it
//! covers at once, the rest is settled up to each boundary as it closes (a later removal can only
//! cut time after it).

use std::collections::{BTreeMap, BTreeSet};

use inference_lab::simulation::{IterationInfo, PoolId, WorkerGauge, WorkerId, WorkerState};
use spotlab_core::{EventId, InstanceId, LifecycleState, Role, Time};

use super::buffer::Status;
use super::instances::Inst;
use super::readout::RuntimeReadout;
use super::Driver;
use inference_lab::simulation::Engine;

/// Output level (`spotlab-run --outputs`; schemas §6.7.1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Minimal,
    #[default]
    Standard,
    Full,
}

impl Level {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "minimal" => Ok(Level::Minimal),
            "standard" => Ok(Level::Standard),
            "full" => Ok(Level::Full),
            _ => Err(format!("--outputs: unknown level {s:?} (minimal | standard | full)")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Level::Minimal => "minimal",
            Level::Standard => "standard",
            Level::Full => "full",
        }
    }

    /// Interval lengths (fleet, role, replica); replica `None` = no `ts_replica`.
    pub fn dt(self) -> (f64, f64, Option<f64>) {
        match self {
            Level::Minimal => (60.0, 60.0, None),
            Level::Standard => (10.0, 10.0, Some(10.0)),
            Level::Full => (1.0, 1.0, Some(10.0)),
        }
    }
}

/// Canonical role order of every role-keyed output (aggregated, prefill, decode).
pub const ROLE_NAMES: [&str; 3] = ["aggregated", "prefill", "decode"];

pub fn role_idx(r: Role) -> usize {
    match r {
        Role::Aggregated => 0,
        Role::Prefill => 1,
        Role::Decode => 2,
    }
}

/// Occupancy count edges (batch size, running, waiting); the last bucket is `[1024, ∞)`.
pub const COUNT_EDGES: [u64; 12] = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];
/// KV utilization edges; the last bucket `[0.9, 1.0]` is closed (values above 1 clamp into it).
pub const KV_EDGES: [f64; 11] = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

pub fn count_bucket(x: u64) -> usize {
    // COUNT_EDGES = [0, 1, 2, 4, …, 1024]: 0 → 0, else 1 + ⌊log2 x⌋, capped at the last bucket.
    if x == 0 {
        0
    } else {
        ((64 - x.leading_zeros()) as usize).min(COUNT_EDGES.len() - 1)
    }
}

pub fn kv_bucket(x: f64) -> usize {
    // The last i < 10 with x ≥ KV_EDGES[i], else 0 (x < 0 or NaN): the edges are increasing,
    // so that is the number of KV_EDGES[1..10] that are ≤ x.
    KV_EDGES[1..10].partition_point(|&e| e <= x)
}

/// One series' interval grid: boundaries `k·dt` plus the cut points `t_warm`, `t_end`.
#[derive(Clone, Debug, Default)]
struct Grid {
    dt: f64,
    cuts: [f64; 2],
    /// Start of the open interval.
    lo: f64,
    /// Smallest k with `k·dt > lo`.
    k_next: u64,
}

impl Grid {
    fn new(dt: f64, t_warm: f64, t_end: f64) -> Self {
        Grid {
            dt,
            cuts: [t_warm, t_end],
            lo: 0.0,
            k_next: 1,
        }
    }

    fn next(&self) -> f64 {
        let mut b = if self.k_next == u64::MAX { f64::INFINITY } else { self.k_next as f64 * self.dt };
        for &c in &self.cuts {
            if c > self.lo && c < b {
                b = c;
            }
        }
        b
    }

    /// Stops the `k·dt` boundaries: from here on only the cut points (and `sim_end`) close
    /// intervals.
    fn freeze(&mut self) {
        self.k_next = u64::MAX;
    }

    fn advance(&mut self, b: f64) {
        self.lo = b;
        while self.k_next != u64::MAX && self.k_next as f64 * self.dt <= self.lo {
            self.k_next += 1;
        }
    }
}

/// A pass in flight on a replica.
#[derive(Clone, Copy, Debug)]
struct Pass {
    start: f64,
    end: f64,
    batch: u64,
}

/// A replica (leader) known to the observer.
#[derive(Clone, Debug)]
pub struct Rep {
    pub inst: InstanceId,
    pub role: usize,
    pub added: f64,
    pub removed: Option<f64>,
    pass: Option<Pass>,
    /// Pass time settled up to here, per series (role, replica).
    settled: [f64; 2],
    /// End of the busy time already counted: a pass overlapping an earlier one (P > 1
    /// pipelined batches, async V2) counts only from here, so `busy_s` is the time with at
    /// least one pass in flight and never exceeds the interval (review finding 7b).
    busy_until: f64,
    /// Preemption count already attributed (replica series).
    last_preempt: u64,
    /// Logical replica and members in slot order, as last read from the runtime
    /// (`RuntimeReadout::replica_members`); kept after the replica leaves the runtime.
    replica: Option<u64>,
    members: Vec<InstanceId>,
}

/// Start-attributed and pro-rata counters of one replica in one interval.
#[derive(Clone, Debug, Default)]
pub struct RepAcc {
    pub iters: u64,
    pub busy: f64,
    pub batch_sum: u64,
    pub batch_max: u64,
    pub prefill: u64,
    pub output: u64,
    pub verify: u64,
    pub preempt: u64,
    pub admissions: u64,
}

impl RepAcc {
    fn merge(&mut self, o: &RepAcc) {
        self.iters += o.iters;
        self.busy += o.busy;
        self.batch_sum += o.batch_sum;
        self.batch_max = self.batch_max.max(o.batch_max);
        self.prefill += o.prefill;
        self.output += o.output;
        self.verify += o.verify;
        self.preempt += o.preempt;
        self.admissions += o.admissions;
    }
}

/// Work counters of one role in one interval (ts_role's own grid).
#[derive(Clone, Copy, Debug, Default)]
pub struct RoleAcc {
    pub prefill: u64,
    pub output: u64,
    pub busy: f64,
}

/// Gauges of one role at a boundary.
#[derive(Clone, Debug, Default)]
pub struct RoleGauge {
    pub inst_pending: u64,
    pub inst_booting: u64,
    pub inst_standby: u64,
    pub inst_serving: u64,
    pub inst_workers_killed: u64,
    pub inst_noticed: u64,
    pub replicas_serving: u64,
    pub replicas_starting: u64,
    pub replicas_standby: u64,
    pub running: u64,
    pub waiting: u64,
    pub inbound: u64,
    pub kv_util_mean: Option<f64>,
    pub kv_util_max: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct FleetRow {
    pub t_lo: f64,
    pub t_hi: f64,
    pub buffered: u64,
    pub pending_resubmit: u64,
    /// Cumulative NIC-seconds per flow class at `t_hi` (handoff, rec, wl, offload).
    pub nic_cum: [f64; 4],
    pub committed: u64,
}

#[derive(Clone, Debug)]
pub struct RoleRow {
    pub t_lo: f64,
    pub t_hi: f64,
    pub gauge: [RoleGauge; 3],
    pub acc: [RoleAcc; 3],
}

#[derive(Clone, Debug)]
pub struct RepRow {
    pub worker: u32,
    pub replica_id: u64,
    /// Member slot of `instance` in the replica (stage order).
    pub slot: u16,
    pub instance: InstanceId,
    pub role: usize,
    pub state: &'static str,
    /// (running, waiting, inbound, kv_util); `None` when ended.
    pub gauge: Option<(u64, u64, u64, f64)>,
    pub acc: RepAcc,
}

#[derive(Clone, Debug)]
pub struct RepInterval {
    pub t_lo: f64,
    pub t_hi: f64,
    pub rows: Vec<RepRow>,
}

/// summary.occupancy of one role.
#[derive(Clone, Debug, Default)]
pub struct Occ {
    pub batch_busy_s: [f64; 12],
    pub running_s: [f64; 12],
    pub waiting_s: [f64; 12],
    pub kv_s: [f64; 10],
}

/// One actions.parquet row (actions.v1).
#[derive(Clone, Debug, Default)]
pub struct ActionRow {
    pub t: f64,
    pub kind: &'static str,
    pub instance: Option<InstanceId>,
    pub dst_instance: Option<InstanceId>,
    pub worker: Option<u32>,
    /// Full runtime request id (`"<copy>/<req_id>"`).
    pub req: Option<String>,
    pub mig_id: Option<u64>,
    pub event_id: Option<EventId>,
    pub bytes: Option<u64>,
    pub n: Option<u64>,
    pub reason: Option<&'static str>,
    pub policy: Option<&'static str>,
    pub action: Option<&'static str>,
}

/// What a migration's later action rows repeat from its `mig_begin`.
#[derive(Clone, Debug)]
pub struct MigInfo {
    pub src_inst: Option<InstanceId>,
    pub dst_inst: Option<InstanceId>,
    pub dst_worker: Option<u32>,
    pub req: String,
    pub event_id: Option<EventId>,
}

/// The observer (see the module doc).
#[derive(Debug, Default)]
pub struct Observer {
    pub level: Level,
    t_warm: f64,
    t_end: f64,
    /// IL pool of the entry role (aggregated or prefill), and whether the run is P/D.
    pub entry_pool: Option<PoolId>,
    pub pd: bool,
    g_fleet: Grid,
    g_role: Grid,
    g_rep: Option<Grid>,
    pub fleet_rows: Vec<FleetRow>,
    fleet_committed: u64,
    pub role_rows: Vec<RoleRow>,
    role_open: [RoleAcc; 3],
    pub rep_rows: Vec<RepInterval>,
    rep_open: BTreeMap<u32, RepAcc>,
    /// Replicas by leader (pruned one interval after their removal).
    pub reps: BTreeMap<u32, Rep>,
    /// Every IL worker (DP rank) ever added → its replica leader, and leader → instance.
    /// Captured at add time (`Engine::replica_ranks` is `None` after removal).
    pub rank_leader: BTreeMap<u32, u32>,
    pub leader_inst: BTreeMap<u32, InstanceId>,
    pub occ: [Occ; 3],
    pub actions: Vec<ActionRow>,
    pub migs: BTreeMap<u64, MigInfo>,
    /// Requests that may be `HeldFailed` (failed and not yet seen back in the engine).
    pub maybe_held: BTreeSet<usize>,
    /// Passes seen and Σ truncated pass time, a replica's overlapping passes counted once (conservation tests).
    pub passes_seen: u64,
    pub pass_time: f64,
    pub sim_end: Option<f64>,
    /// Observer callbacks naming a replica it never registered (IL pass or removal), ignored.
    /// Never expected; counted (outputs.json `anomalies.unknown_replica`) instead of panicking.
    pub unknown_replica: u64,
}

/// Engine state sampled once per tick (lazily): IL patch 17 gauges, sorted by leader.
struct Sample {
    gauges: Vec<WorkerGauge>,
}

impl Observer {
    pub fn new(level: Level, t_warm: f64, t_end: f64) -> Self {
        let mut o = Observer {
            t_warm,
            t_end,
            ..Default::default()
        };
        o.set_level(level);
        o
    }

    /// Sets the output level (before the run starts).
    pub fn set_level(&mut self, level: Level) {
        let (f, r, p) = level.dt();
        self.level = level;
        self.g_fleet = Grid::new(f, self.t_warm, self.t_end);
        self.g_role = Grid::new(r, self.t_warm, self.t_end);
        self.g_rep = p.map(|p| Grid::new(p, self.t_warm, self.t_end));
    }

    pub fn leader_of(&self, w: u32) -> u32 {
        self.rank_leader.get(&w).copied().unwrap_or(w)
    }

    pub fn inst_of_leader(&self, leader: u32) -> Option<InstanceId> {
        self.leader_inst.get(&leader).copied()
    }

    /// A replica `leader` (ranks `ranks`) was added to instance `inst` at `t`.
    pub fn register(&mut self, leader: u32, ranks: &[u32], inst: InstanceId, role: Role, t: f64) {
        for &r in ranks.iter().chain(std::iter::once(&leader)) {
            self.rank_leader.insert(r, leader);
        }
        self.leader_inst.insert(leader, inst);
        self.reps.insert(
            leader,
            Rep {
                inst,
                role: role_idx(role),
                added: t,
                removed: None,
                pass: None,
                settled: [t, t],
                busy_until: f64::NEG_INFINITY,
                last_preempt: 0,
                replica: None,
                members: Vec::new(),
            },
        );
    }

    // -----------------------------------------------------------------------------------------
    // passes and removals

    /// Adds the part of `rep`'s pass in flight up to `upto` to the open intervals (`upto =
    /// None`: the whole pass, truncated at `cut`), and, when finished, its occupancy weight.
    fn settle(&mut self, leader: u32, upto: Option<f64>, cut: Option<f64>) {
        let (t_warm, t_end) = (self.t_warm, self.t_end);
        let has_rep = self.g_rep.is_some();
        let Some(rep) = self.reps.get_mut(&leader) else { return };
        let Some(p) = rep.pass else { return };
        let end = match cut {
            Some(c) => p.end.min(c),
            None => p.end,
        };
        let to = upto.map_or(end, |u| end.min(u));
        for s in 0..2 {
            let from = p.start.max(rep.settled[s]);
            if to > from {
                if s == 0 {
                    self.role_open[rep.role].busy += to - from;
                } else if has_rep {
                    self.rep_open.entry(leader).or_default().busy += to - from;
                }
            }
            if let Some(u) = upto {
                rep.settled[s] = rep.settled[s].max(u);
            }
        }
        if upto.is_none() {
            // Finished (or cut): occupancy weight and the conservation totals.
            let len = (end - p.start).max(0.0);
            self.pass_time += len;
            let (a, b) = (p.start.max(t_warm), end.min(t_end));
            if b > a {
                self.occ[rep.role].batch_busy_s[count_bucket(p.batch)] += b - a;
            }
            rep.pass = None;
        }
    }

    /// An IL pass started (`IterationInfo`, at its start time).
    pub fn on_pass(&mut self, it: &IterationInfo) {
        let leader = it.worker_id.0;
        if !self.reps.contains_key(&leader) {
            self.unknown_replica += 1;
            return;
        }
        // The previous pass ended at or before this one's start.
        self.settle(leader, None, None);
        let (mut prefill, mut output, mut verify) = (0u64, 0u64, 0u64);
        for p in &it.progress {
            output += u64::from(p.num_output);
            if p.was_prefill {
                prefill += u64::from(p.num_tokens);
            } else {
                verify += u64::from(p.num_tokens);
            }
        }
        let batch = it.batch_size as u64;
        let (start, end) = (it.start_time, it.end_time);
        let rep = self.reps.get_mut(&leader).unwrap();
        // Busy time starts where the replica's earlier passes stopped counting (overlap once).
        let busy_from = start.max(rep.busy_until).min(end);
        rep.busy_until = rep.busy_until.max(end);
        rep.pass = Some(Pass { start: busy_from, end, batch });
        let role = rep.role;
        self.passes_seen += 1;
        // Start-attributed counters: the interval holding the start, which may already be
        // closed (a pass is reported at its retirement).
        let closed_role = (start < self.g_role.lo)
            .then(|| bin(&self.role_rows, |r| (r.t_lo, r.t_hi), start))
            .flatten();
        let r = match closed_role {
            Some(k) => &mut self.role_rows[k].acc[role],
            None => &mut self.role_open[role],
        };
        r.prefill += prefill;
        r.output += output;
        if let Some(g) = &self.g_rep {
            let add = |a: &mut RepAcc| {
                a.iters += 1;
                a.batch_sum += batch;
                a.batch_max = a.batch_max.max(batch);
                a.prefill += prefill;
                a.output += output;
                a.verify += verify;
            };
            let closed = (start < g.lo)
                .then(|| bin(&self.rep_rows, |iv| (iv.t_lo, iv.t_hi), start))
                .flatten();
            let rows: Vec<&mut RepRow> = match closed {
                Some(k) => self.rep_rows[k].rows.iter_mut().filter(|row| row.worker == leader).collect(),
                None => Vec::new(),
            };
            if rows.is_empty() {
                add(self.rep_open.entry(leader).or_default());
            } else {
                for row in rows {
                    add(&mut row.acc);
                }
            }
        }
        self.backfill_busy(leader, role, busy_from, end);
    }

    /// The part of a pass `[start, end)` before the series' open interval goes to the closed
    /// intervals it covers; the rest is settled as the open intervals close.
    fn backfill_busy(&mut self, leader: u32, role: usize, start: f64, end: f64) {
        // No closed interval to update. The `settled` marks below would be raised to `lo`, but
        // only this pass and later ones (all starting at or after `start >= lo`) read them, as
        // `start.max(settled)`, so skipping them changes nothing.
        if start >= self.g_role.lo && self.g_rep.as_ref().is_none_or(|g| start >= g.lo) {
            return;
        }
        let lo = self.g_role.lo;
        if start < lo {
            for row in self.role_rows.iter_mut().filter(|r| r.t_hi > start && r.t_lo < end.min(lo)) {
                row.acc[role].busy += end.min(lo).min(row.t_hi) - start.max(row.t_lo);
            }
        }
        let rep = self.reps.get_mut(&leader).unwrap();
        rep.settled[0] = rep.settled[0].max(lo);
        let Some(g) = &self.g_rep else { return };
        let lo = g.lo;
        if start < lo {
            let mut missed = 0.0;
            for iv in self.rep_rows.iter_mut().filter(|iv| iv.t_hi > start && iv.t_lo < end.min(lo)) {
                let x = end.min(lo).min(iv.t_hi) - start.max(iv.t_lo);
                let mut rows = iv.rows.iter_mut().filter(|row| row.worker == leader).peekable();
                if rows.peek().is_none() {
                    missed += x;
                }
                for row in rows {
                    row.acc.busy += x;
                }
            }
            if missed > 0.0 {
                self.rep_open.entry(leader).or_default().busy += missed;
            }
        }
        let rep = self.reps.get_mut(&leader).unwrap();
        rep.settled[1] = rep.settled[1].max(lo);
    }

    /// A request's first prefill pass of an attempt started on `leader`.
    pub fn on_admission(&mut self, leader: u32) {
        if self.g_rep.is_some() {
            self.rep_open.entry(leader).or_default().admissions += 1;
        }
    }

    /// A deferred kill (arch §8.9) at `t`: the engine rolled back `leader`'s pass in flight, so
    /// its busy time and occupancy end at `t`, not at the pass's scheduled end. The replica is
    /// removed (`on_removed`) only at its detection.
    pub fn on_killed(&mut self, leader: u32, t: f64) {
        self.settle(leader, None, Some(t));
        if let Some(rep) = self.reps.get_mut(&leader) {
            rep.busy_until = rep.busy_until.min(t);
        }
    }

    /// `WorkerEvent::Removed` at `t`: the pass in flight is cut at `t`; the final preemption
    /// count (IL patch 17) closes the replica's preemption counter.
    pub fn on_removed(&mut self, leader: u32, t: f64, preemptions: u64) {
        self.settle(leader, None, Some(t));
        if let Some(rep) = self.reps.get_mut(&leader) {
            rep.busy_until = rep.busy_until.min(t);
        }
        let has_rep = self.g_rep.is_some();
        let Some(rep) = self.reps.get_mut(&leader) else {
            self.unknown_replica += 1;
            return;
        };
        rep.removed = Some(t);
        let d = preemptions.saturating_sub(rep.last_preempt);
        rep.last_preempt = preemptions;
        if has_rep && d > 0 {
            self.rep_open.entry(leader).or_default().preempt += d;
        }
    }

    /// Output tokens committed at `t` (IL patch 11), binned on the fleet grid.
    pub fn on_commit(&mut self, t: f64, tokens: u32) {
        if t >= self.g_fleet.lo {
            self.fleet_committed += u64::from(tokens);
        } else if let Some(k) = bin(&self.fleet_rows, |r| (r.t_lo, r.t_hi), t) {
            self.fleet_rows[k].committed += u64::from(tokens);
        }
    }

    // -----------------------------------------------------------------------------------------
    // clock-loop hook

    /// Whether some series boundary is `≤ t` (a close is due).
    fn boundary_due(&self, t: f64) -> bool {
        self.g_fleet.next() <= t
            || self.g_role.next() <= t
            || self.g_rep.as_ref().is_some_and(|g| g.next() <= t)
    }

    /// Closes every boundary `b ≤ t` (`inclusive`) or `b < t`.
    fn close_upto(&mut self, d: &Driver, t: f64, inclusive: bool, sample: &mut Option<Sample>) {
        let due = |b: f64| if inclusive { b <= t } else { b < t };
        while due(self.g_fleet.next()) {
            let b = self.g_fleet.next();
            self.close_fleet(d, b);
        }
        while due(self.g_role.next()) {
            let b = self.g_role.next();
            let s = sample.get_or_insert_with(|| Sample::take(d));
            self.close_role(d, b, s);
        }
        while self.g_rep.as_ref().is_some_and(|g| due(g.next())) {
            let b = self.g_rep.as_ref().unwrap().next();
            let s = sample.get_or_insert_with(|| Sample::take(d));
            self.close_rep(d, b, s);
        }
    }

    /// Ends the series at `sim_end` (the last interval closed, holding events at `sim_end`).
    ///
    /// `drained_at`: the run drained at that time (no event could occur any more; arch §6.2).
    /// Its state is frozen from then on, so the `k·Δ` grid stops there: the interval holding
    /// the last event runs on to the next cut point (`t_warm`, `t_end`) or `sim_end`. A far
    /// `t_end` then costs at most three rows per series, not one per Δ, and the series still
    /// cover `[0, sim_end]` (window integrals and cost columns are unchanged).
    pub fn finish(&mut self, d: &Driver, sim_end: f64, drained_at: Option<f64>) {
        let mut sample: Option<Sample> = None;
        self.integrate(&d.engine, &d.insts, d.now, sim_end);
        if let Some(t) = drained_at {
            // Boundaries at or before the last event are already closed (`obs_tick`).
            self.close_upto(d, t, true, &mut sample);
            self.g_fleet.freeze();
            self.g_role.freeze();
            if let Some(g) = &mut self.g_rep {
                g.freeze();
            }
        }
        self.close_upto(d, sim_end, false, &mut sample);
        let leaders: Vec<u32> = self.reps.keys().copied().collect();
        for l in leaders {
            self.settle(l, None, Some(sim_end));
        }
        self.sim_end = Some(sim_end);
        if sim_end <= 0.0 {
            // No interval: empty series (schemas §6.7.3).
            self.fleet_rows.clear();
            self.role_rows.clear();
            self.rep_rows.clear();
            return;
        }
        let s = sample.get_or_insert_with(|| Sample::take(d));
        // Fleet.
        if self.g_fleet.lo >= sim_end {
            if let Some(r) = self.fleet_rows.pop() {
                self.fleet_committed += r.committed;
                self.g_fleet.lo = r.t_lo;
            }
        }
        self.close_fleet(d, sim_end);
        // Role.
        if self.g_role.lo >= sim_end {
            if let Some(r) = self.role_rows.pop() {
                for k in 0..3 {
                    self.role_open[k].prefill += r.acc[k].prefill;
                    self.role_open[k].output += r.acc[k].output;
                    self.role_open[k].busy += r.acc[k].busy;
                }
                self.g_role.lo = r.t_lo;
            }
        }
        self.close_role(d, sim_end, s);
        // Replica.
        if let Some(g) = &self.g_rep {
            if g.lo >= sim_end {
                if let Some(iv) = self.rep_rows.pop() {
                    for row in &iv.rows {
                        self.rep_open.entry(row.worker).or_default().merge(&row.acc);
                    }
                    self.g_rep.as_mut().unwrap().lo = iv.t_lo;
                }
            }
            self.close_rep(d, sim_end, s);
        }
    }

    /// Occupancy: the engine state integrated over `[a, b) ∩ [t_warm, t_end)`. Runs at every
    /// clock step, so it takes only the fields it reads (no `Driver` borrow, no sorted sample).
    fn integrate(&mut self, engine: &Engine, insts: &BTreeMap<InstanceId, Inst>, a: f64, b: f64) {
        let (a, b) = (a.max(self.t_warm), b.min(self.t_end));
        if !(a < b) {
            return;
        }
        let dt = b - a;
        let (reps, occ) = (&self.reps, &mut self.occ);
        engine.for_each_worker_gauge(|g, state, dead| {
            let Some(rep) = reps.get(&g.leader.0) else { return };
            if !is_serving(insts, rep, state, dead) {
                return;
            }
            let o = &mut occ[rep.role];
            o.running_s[count_bucket(u64::from(g.running))] += dt;
            o.waiting_s[count_bucket(u64::from(g.waiting))] += dt;
            o.kv_s[kv_bucket(kv_util(g))] += dt;
        });
    }

    fn close_fleet(&mut self, d: &Driver, b: f64) {
        // Requests in the driver buffer: Pending (the pending map) or HeldFailed.
        let mut held = 0u64;
        self.maybe_held.retain(|&i| match d.buf.reqs[i].status {
            Status::HeldFailed => {
                held += 1;
                true
            }
            Status::Pending => true,
            _ => false,
        });
        let pending = d.buf.pending.len() as u64;
        let pending_retry = d
            .buf
            .pending
            .values()
            .filter(|&&i| d.buf.reqs[i].attempts >= 1)
            .count() as u64;
        let cs = d.engine.flow_class_stats_at(b);
        let nic_cum = [cs[0].nic_seconds, cs[1].nic_seconds, cs[2].nic_seconds, cs[3].nic_seconds];
        self.fleet_rows.push(FleetRow {
            t_lo: self.g_fleet.lo,
            t_hi: b,
            buffered: pending + held,
            pending_resubmit: pending_retry + held,
            nic_cum,
            committed: std::mem::take(&mut self.fleet_committed),
        });
        self.g_fleet.advance(b);
    }

    fn close_role(&mut self, d: &Driver, b: f64, s: &Sample) {
        let leaders: Vec<u32> = self.reps.keys().copied().collect();
        for &l in &leaders {
            self.settle_series(l, 0, b);
        }
        let mut gauge: [RoleGauge; 3] = Default::default();
        // Unassigned, un-noticed standby instances in planned-layout seats, [ready, booting], per
        // role and placement group (zone, market: a replica's members share both): a packed
        // width-1 role's k per instance, a width-W role's one member each. A standby a plan has
        // reserved or installed is counted by that replica below, not here.
        let mut standby_seats: BTreeMap<(usize, &str, bool), [u64; 2]> = BTreeMap::new();
        for i in d.insts.values().filter(|i| i.alive()) {
            let g = &mut gauge[role_idx(i.role)];
            match i.state {
                LifecycleState::Pending => g.inst_pending += 1,
                LifecycleState::Booting
                | LifecycleState::LoadingWeights
                | LifecycleState::Initializing => g.inst_booting += 1,
                LifecycleState::Standby => g.inst_standby += 1,
                LifecycleState::Serving => g.inst_serving += 1,
                LifecycleState::WorkersKilled => g.inst_workers_killed += 1,
                LifecycleState::Stopped | LifecycleState::Ended => {}
            }
            if i.noticed.is_some() {
                g.inst_noticed += 1;
            }
            let assigned = !d.rt.reserved(i.id()).is_empty()
                || d.rt.member_to_execs.get(&i.id()).is_some_and(|s| !s.is_empty());
            if i.standby && i.noticed.is_none() && !assigned {
                let ready = match i.state {
                    LifecycleState::Standby => 0,
                    LifecycleState::Pending
                    | LifecycleState::Booting
                    | LifecycleState::LoadingWeights
                    | LifecycleState::Initializing => 1,
                    _ => continue,
                };
                let seats = if d.rt.planned(i.role).width == 1 {
                    d.role_spec(i.role).map_or(1, |s| s.replicas_per_instance.max(1))
                } else {
                    1
                };
                let group = (role_idx(i.role), i.phys.slot.pool.zone.as_str(), i.phys.market == spotlab_core::Market::Spot);
                standby_seats.entry(group).or_default()[ready] += u64::from(seats);
            }
        }
        for ((role, ..), [ready, booting]) in standby_seats {
            let role = [Role::Aggregated, Role::Prefill, Role::Decode].into_iter().find(|&r| role_idx(r) == role).unwrap();
            let width = d.rt.planned(role).width as u64;
            let g = &mut gauge[role_idx(role)];
            // Unassigned standbys: the replicas they could host (complete width-W sets of one
            // placement group).
            g.replicas_standby += ready / width;
            // Standbys still booting count as starting, as do the replicas below.
            g.replicas_starting += booting / width;
        }
        // Replicas being (re)built (`reconfiguring` in replica_events), and staged replacements
        // of serving replicas: a plan for the successor with an instance of its own.
        for r in &d.rt.replicas {
            let staged = r.state == spotlab_core::ReplicaState::Serving
                && !r.authorized
                && r.slots.iter().any(|s| s.occupant.is_some_and(|id| r.members.iter().all(|m| m.instance != id)));
            if r.state == spotlab_core::ReplicaState::Reconfiguring || staged {
                gauge[role_idx(r.role)].replicas_starting += 1;
            }
        }
        let mut kv: [Vec<f64>; 3] = Default::default();
        for (leader, rep) in &self.reps {
            if rep.removed.is_some() {
                continue;
            }
            let g = &mut gauge[rep.role];
            match rep_state(d, *leader, rep) {
                "serving" | "noticed" | "draining" => {
                    g.replicas_serving += 1;
                    if let Some(w) = s.get(*leader) {
                        g.running += u64::from(w.running);
                        g.waiting += u64::from(w.waiting);
                        g.inbound += u64::from(w.inbound);
                        kv[rep.role].push(kv_util(w));
                    }
                }
                // Starting and standby replicas are counted from the runtime above (a
                // starting replica has no worker until it attaches).
                _ => {}
            }
        }
        for (k, v) in kv.iter().enumerate() {
            if !v.is_empty() {
                gauge[k].kv_util_mean = Some(v.iter().sum::<f64>() / v.len() as f64);
                gauge[k].kv_util_max = Some(v.iter().copied().fold(f64::NEG_INFINITY, f64::max));
            }
        }
        self.role_rows.push(RoleRow {
            t_lo: self.g_role.lo,
            t_hi: b,
            gauge,
            acc: std::mem::take(&mut self.role_open),
        });
        self.g_role.advance(b);
    }

    /// Settles `leader`'s pass in flight up to `b` for series `s` only.
    fn settle_series(&mut self, leader: u32, s: usize, b: f64) {
        let has_rep = self.g_rep.is_some();
        let rep = self.reps.get_mut(&leader).unwrap();
        let Some(p) = rep.pass else { return };
        let from = p.start.max(rep.settled[s]);
        let to = p.end.min(b);
        if to > from {
            if s == 0 {
                self.role_open[rep.role].busy += to - from;
            } else if has_rep {
                self.rep_open.entry(leader).or_default().busy += to - from;
            }
        }
        rep.settled[s] = rep.settled[s].max(b);
    }

    fn close_rep(&mut self, d: &Driver, b: f64, s: &Sample) {
        let lo = self.g_rep.as_ref().unwrap().lo;
        let leaders: Vec<u32> = self.reps.keys().copied().collect();
        // Per-member attribution (ts_replica.v2): refresh each leader's replica and members.
        let readout = d.readout();
        let mut current: BTreeMap<u32, (u64, Vec<InstanceId>)> = BTreeMap::new();
        for m in readout.replica_members() {
            let Some(w) = m.worker else { continue };
            let e = current.entry(w).or_insert_with(|| (m.key.replica.0 as u64, Vec::new()));
            if e.1.len() <= usize::from(m.slot) {
                e.1.resize(usize::from(m.slot) + 1, m.instance);
            }
            e.1[usize::from(m.slot)] = m.instance;
        }
        for (l, rep) in self.reps.iter_mut() {
            if let Some((id, members)) = current.remove(l) {
                rep.replica = Some(id);
                rep.members = members;
            } else if rep.replica.is_none() {
                rep.replica = readout.worker_execution(*l).map(|k| k.replica.0 as u64);
            }
        }
        let mut rows = Vec::new();
        for l in leaders {
            self.settle_series(l, 1, b);
            let rep = &self.reps[&l];
            if rep.removed.is_some_and(|r| r < lo) || rep.added > b {
                continue;
            }
            let state = rep_state(d, l, rep);
            let mut acc = self.rep_open.remove(&l).unwrap_or_default();
            let gauge = if state == "ended" {
                None
            } else {
                s.get(l).map(|g| {
                    let dp = g.preemptions.saturating_sub(rep.last_preempt);
                    acc.preempt += dp;
                    (u64::from(g.running), u64::from(g.waiting), u64::from(g.inbound), kv_util(g))
                })
            };
            if state != "ended" {
                if let Some(g) = s.get(l) {
                    let rep = self.reps.get_mut(&l).unwrap();
                    rep.last_preempt = rep.last_preempt.max(g.preemptions);
                }
            }
            let rep = &self.reps[&l];
            let replica_id = match rep.replica {
                Some(id) => id,
                None => {
                    self.unknown_replica += 1;
                    u64::from(l)
                }
            };
            let members = if rep.members.is_empty() { std::slice::from_ref(&rep.inst) } else { &rep.members[..] };
            for (slot, &inst) in members.iter().enumerate() {
                rows.push(RepRow {
                    worker: l,
                    replica_id,
                    slot: slot.min(usize::from(u16::MAX)) as u16,
                    instance: inst,
                    role: rep.role,
                    state: if inst == rep.inst { state } else { member_state(d, l, rep, inst) },
                    gauge,
                    acc: acc.clone(),
                });
            }
        }
        // Counters of replicas no longer known (should not happen) are dropped.
        self.rep_open.clear();
        self.rep_rows.push(RepInterval {
            t_lo: lo,
            t_hi: b,
            rows,
        });
        // Prune replicas removed before this interval (kept one more interval for `finish`).
        self.reps.retain(|_, r| !r.removed.is_some_and(|t| t < lo));
        self.g_rep.as_mut().unwrap().advance(b);
    }
}

impl Sample {
    fn take(d: &Driver) -> Self {
        let mut gauges = d.engine.worker_gauges();
        // Leaders are unique; the order only matters for lookups (occupancy adds the same dt
        // per gauge, so its sums do not depend on it).
        gauges.sort_unstable_by_key(|g| g.leader.0);
        Sample { gauges }
    }

    fn get(&self, leader: u32) -> Option<&WorkerGauge> {
        let i = self.gauges.binary_search_by_key(&leader, |g| g.leader.0).ok()?;
        Some(&self.gauges[i])
    }
}

fn kv_util(g: &WorkerGauge) -> f64 {
    if g.kv_total_blocks == 0 {
        0.0
    } else {
        g.kv_used_blocks as f64 / g.kv_total_blocks as f64
    }
}

/// Serving states (`replicas_serving`, occupancy scope).
pub fn serving(state: &str) -> bool {
    matches!(state, "serving" | "noticed" | "draining")
}

/// `serving(rep_state(..))` of a live replica with leader `state` and `dead` flag (as
/// [`Engine::for_each_worker_gauge`] reports them), without the `Driver` borrow, the engine
/// lookups and the standby check.
fn is_serving(insts: &BTreeMap<InstanceId, Inst>, rep: &Rep, state: WorkerState, dead: bool) -> bool {
    if rep.removed.is_some() || dead {
        return false;
    }
    if insts.get(&rep.inst).is_some_and(|i| i.noticed.is_some()) {
        return true;
    }
    matches!(state, WorkerState::Draining | WorkerState::Active)
}

/// ts_replica `state`, first match of: ended / noticed / draining / serving / standby /
/// starting (schemas §6.7.2).
pub fn rep_state(d: &Driver, leader: u32, rep: &Rep) -> &'static str {
    member_state(d, leader, rep, rep.inst)
}

/// [`rep_state`] for member `member` of `rep`: the replica's execution state, with that member's
/// own notice and standby lifecycle (ts_replica.v2).
pub fn member_state(d: &Driver, leader: u32, rep: &Rep, member: InstanceId) -> &'static str {
    // arch §8.9: a dead replica awaiting detection serves nothing; its instance has ended.
    if rep.removed.is_some() || d.engine.worker_dead(WorkerId(leader)) {
        return "ended";
    }
    let inst = d.insts.get(&member);
    if inst.is_some_and(|i| i.noticed.is_some()) {
        return "noticed";
    }
    match d.engine.worker_state(WorkerId(leader)) {
        Some(WorkerState::Draining) => "draining",
        Some(WorkerState::Active) => "serving",
        Some(WorkerState::Starting) => {
            if inst.is_some_and(|i| i.state == LifecycleState::Standby) {
                "standby"
            } else {
                "starting"
            }
        }
        None => "ended",
    }
}

/// Index of the interval `[lo, hi)` holding `t` (the last one is closed); `None` before the
/// first or after the last.
pub fn bin<T>(v: &[T], key: impl Fn(&T) -> (f64, f64), t: f64) -> Option<usize> {
    let last = v.len().checked_sub(1)?;
    if t < key(&v[0]).0 || t > key(&v[last]).1 {
        return None;
    }
    if t >= key(&v[last]).0 {
        return Some(last);
    }
    // First interval with hi > t.
    Some(v.partition_point(|x| key(x).1 <= t))
}

pub fn bin_slice(v: &[(f64, f64)], t: f64) -> Option<usize> {
    bin(v, |&iv| iv, t)
}

impl Driver {
    /// The observer hook of the clock loop (see [`Observer::tick`]).
    ///
    /// State on `[now, t_next)` (occupancy), then close every boundary `≤ t_next`. The
    /// integration borrows only `engine` / `insts` (disjoint from `obs`); the observer is moved
    /// out of the driver only when a boundary is due.
    pub(crate) fn obs_tick(&mut self, t_next: Time) {
        let now = self.now;
        self.obs.integrate(&self.engine, &self.insts, now, t_next);
        if self.obs.boundary_due(t_next) {
            let mut o = std::mem::take(&mut self.obs);
            o.close_upto(self, t_next, true, &mut None);
            self.obs = o;
        }
    }

    pub(crate) fn obs_finish(&mut self, sim_end: Time, drained_at: Option<Time>) {
        let mut o = std::mem::take(&mut self.obs);
        o.finish(self, sim_end, drained_at);
        self.obs = o;
    }

    /// Registers the replicas `leaders` of instance `id` (rank → leader map, ts_replica).
    pub(crate) fn obs_register(&mut self, id: InstanceId, leaders: &[u32]) {
        let role = self.insts[&id].role;
        let now = self.now;
        for &l in leaders {
            let ranks: Vec<u32> = self
                .engine
                .replica_ranks(WorkerId(l))
                .map(|v| v.into_iter().map(|w| w.0).collect())
                .unwrap_or_default();
            self.obs.register(l, &ranks, id, role, now);
        }
    }

    /// Sets the output level (`spotlab-run --outputs`; before `run`). Changes only what is
    /// recorded, never the simulation.
    pub fn set_outputs_level(&mut self, level: Level) {
        self.obs.set_level(level);
    }

    /// The run's observer (after `run`).
    pub fn observer(&self) -> &Observer {
        &self.obs
    }

    /// `(copy, req_id)` of a runtime request id `"<copy>/<req_id>"`.
    pub fn split_req(id: &str) -> (Option<u64>, &str) {
        match id.split_once('/') {
            Some((c, r)) => (c.parse().ok(), r),
            None => (None, id),
        }
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    fn pass(worker: u32) -> IterationInfo {
        IterationInfo {
            pool: 0,
            worker: 0,
            worker_id: WorkerId(worker),
            start_time: 1.0,
            submitted_time: 1.0,
            end_time: 2.0,
            iteration_time: 1.0,
            batch_size: 1,
            bandwidth_util: 0.0,
            flops_util: 0.0,
            progress: Vec::new(),
            dropped: Vec::new(),
            stages: None,
        }
    }

    /// Callbacks on an unregistered replica are ignored and counted, never a panic.
    #[test]
    fn outputs_unknown_replica_is_counted() {
        let mut o = Observer::new(Level::Standard, 0.0, 100.0);
        o.on_pass(&pass(7));
        o.on_removed(7, 3.0, 2);
        assert_eq!(o.unknown_replica, 2);
        assert_eq!(o.passes_seen, 0);
        assert!(o.reps.is_empty() && o.rep_open.is_empty());
    }

    /// Review finding 7b: overlapping passes of one replica (P concurrent pipelined batches,
    /// reported at retirement) count their shared time once, so busy time is the time with a
    /// pass in flight and never exceeds wall time; start-attributed counters see every pass.
    #[test]
    fn outputs_overlapping_passes_count_busy_once() {
        let mut o = Observer::new(Level::Standard, 0.0, 100.0);
        o.register(0, &[1], InstanceId(0), Role::Aggregated, 0.0);
        let mut a = pass(0);
        (a.start_time, a.end_time) = (1.0, 2.0);
        let mut b = pass(0);
        (b.start_time, b.end_time) = (1.5, 3.0);
        let mut c = pass(0); // fully inside the busy span already counted
        (c.start_time, c.end_time) = (2.0, 2.5);
        for it in [&a, &b, &c] {
            o.on_pass(it);
        }
        o.on_removed(0, 10.0, 0);
        assert_eq!(o.passes_seen, 3);
        assert!((o.pass_time - 2.0).abs() < 1e-12, "union [1, 3): {}", o.pass_time);
        assert!((o.role_open[0].busy - 2.0).abs() < 1e-12, "{}", o.role_open[0].busy);
        assert!((o.rep_open[&0].busy - 2.0).abs() < 1e-12, "{}", o.rep_open[&0].busy);
        assert_eq!(o.rep_open[&0].iters, 3);
    }

    /// The bit-trick bucketing equals the edge scan it replaced.
    #[test]
    fn outputs_count_bucket_matches_edges() {
        for x in (0..5000u64).chain([u64::from(u32::MAX), u64::MAX]) {
            let want = COUNT_EDGES.iter().rposition(|&e| x >= e).unwrap_or(0);
            assert_eq!(count_bucket(x), want, "{x}");
        }
    }

    /// The binary-search `kv_bucket` and the slice-keyed `bin` equal the scans they replaced.
    #[test]
    fn outputs_kv_bucket_and_bin_match_reference() {
        let reference = |x: f64| (0..10).rev().find(|&i| x >= KV_EDGES[i]).unwrap_or(0);
        let mut xs = vec![f64::NAN, f64::NEG_INFINITY, f64::INFINITY, -1.0, -0.0, 0.0, 1.0, 1.5];
        for &e in &KV_EDGES {
            xs.extend([e, e.next_down(), e.next_up()]);
        }
        xs.extend((0..=1000).map(|i| i as f64 / 1000.0));
        xs.extend((0..=37).map(|i| i as f64 / 37.0));
        for x in xs {
            assert_eq!(kv_bucket(x), reference(x), "x = {x:?}");
        }
        let iv = [(0.0, 10.0), (10.0, 20.0), (20.0, 25.0)];
        let want = [None, Some(0), Some(0), Some(1), Some(1), Some(2), Some(2), None];
        for (t, w) in [-1.0, 0.0, 5.0, 10.0, 19.999, 20.0, 25.0, 25.1].into_iter().zip(want) {
            assert_eq!(bin(&iv, |&r| r, t), w, "t = {t}");
            assert_eq!(bin_slice(&iv, t), w, "t = {t}");
        }
        assert_eq!(bin_slice(&[], 1.0), None);
    }
}
