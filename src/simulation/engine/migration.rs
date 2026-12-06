//! SPOTLAB: patch 8. Engine-owned decode migration (docs/design/migration.md
//! §3): a running decode request's KV moves from its worker to a healthy
//! replica of the same pool, so it resumes there without recomputing.
//!
//! Life of a migration (`Engine::begin_migration` → delivery):
//!
//! 1. **Begin.** A shell `mig:{req}` reserving `blocks_for_context(n + 1)`
//!    blocks is created in the destination scheduler's `inbound`; the
//!    migration joins its source replica's FIFO queue.
//! 2. **Head.** The first `max_concurrent_per_source` entries are heads.
//!    Under `two_phase` a head starts its phase-1 copy (the request keeps
//!    decoding).
//! 3. **Freeze** at the source's next pass boundary at which it is a head
//!    (`two_phase`: once phase 1 drained): the shell is topped up, the
//!    request leaves the source's running set keeping its source KV, and
//!    the (delta) flow `rec:mig:{req}:{attempt}` starts.
//! 4. **Delivery** when the flow drains: the source hold is freed, the
//!    shell released, and the request admitted on the destination into the
//!    blocks the shell held.
//!
//! Aborts (finished, preempted, cancelled, killed, refused) release the
//! shell; each step reports what happened in `StepOutcome::migrations`.

use std::collections::{BTreeMap, HashMap};

use super::{CancelLocation, CancelOutcome, Engine, EventKind, FailureReason, PoolId, WorkerId};
use crate::request::Request;
use crate::scheduler::scheduler::Held;

/// SPOTLAB: patch 8. How a migration copies the KV (§3.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MigrationMode {
    /// Freeze at a pass boundary, then copy the whole sequence.
    #[default]
    StopAndCopy,
    /// Copy the sequence while the request keeps decoding (phase 1), then
    /// freeze and copy the delta: the new content blocks plus the windows
    /// and per-sequence state, resent whole.
    TwoPhase,
}

impl std::str::FromStr for MigrationMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "stop_and_copy" => Ok(Self::StopAndCopy),
            "two_phase" => Ok(Self::TwoPhase),
            _ => Err(format!(
                "migration_mode {s:?}: expected \"stop_and_copy\" or \"two_phase\""
            )),
        }
    }
}

/// SPOTLAB: patch 8. Engine-wide migration settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MigrationConfig {
    /// Heads in flight per source replica; `None` = unbounded.
    pub max_concurrent_per_source: Option<usize>,
    pub mode: MigrationMode,
    /// Control latency added to each migration flow, s.
    pub setup_s: f64,
    /// Per-flow cap, bytes/s (patch 7 `handoff_flow_cap`); `None` = uncapped.
    pub flow_cap_bytes_per_s: Option<f64>,
}

impl Default for MigrationConfig {
    fn default() -> Self {
        Self {
            max_concurrent_per_source: Some(1),
            mode: MigrationMode::StopAndCopy,
            setup_s: 0.005,
            flow_cap_bytes_per_s: None,
        }
    }
}

/// SPOTLAB: patch 8. Why a migration ended without delivering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MigrationAbortReason {
    /// The destination could not hold the request (at begin, or at the
    /// freeze's top-up).
    NoCapacity,
    /// `begin_migration`'s preconditions failed.
    Precondition,
    SourceKilled,
    DestKilled,
    /// The request finished before its freeze.
    Finished,
    /// The request was preempted (lost its KV) before its freeze.
    Preempted,
    /// The request was cancelled.
    Cancelled,
    /// The driver withdrew it ([`Engine::cancel_migration`], an eviction).
    Policy,
}

impl MigrationAbortReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoCapacity => "no_capacity",
            Self::Precondition => "precondition",
            Self::SourceKilled => "source_killed",
            Self::DestKilled => "dest_killed",
            Self::Finished => "finished",
            Self::Preempted => "preempted",
            Self::Cancelled => "cancelled",
            Self::Policy => "policy",
        }
    }
}

/// SPOTLAB: patch 8. What happened to a migration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MigrationEventKind {
    /// The request froze at `t` and its final flow started. `bytes` is the
    /// migration's total: the whole sequence (stop-and-copy), or phase 1
    /// plus the delta (`two_phase`, whose delta alone is `delta_bytes`).
    Frozen { t: f64, bytes: u64, delta_bytes: u64 },
    Completed { t: f64 },
    /// `moved`: bytes its flows moved before the abort (a phase-1 copy
    /// that drained, plus the cancelled flow's progress), billed as
    /// transfer like a cancelled weight load.
    Aborted { t: f64, reason: MigrationAbortReason, moved: u64 },
}

/// SPOTLAB: patch 8. One report in [`super::StepOutcome::migrations`].
#[derive(Debug, Clone, PartialEq)]
pub struct MigrationEvent {
    pub mig_id: u64,
    pub req_id: String,
    pub src: WorkerId,
    pub dst: WorkerId,
    pub kind: MigrationEventKind,
    /// SPOTLAB: PP package 4. For a layer-sliced (PP) copy, the legs of the
    /// flow that ended with this event (the final flow when `Completed`, the
    /// cancelled one when `Aborted`) with the bytes each moved; empty for a
    /// single-flow copy and for `Frozen`.
    pub legs: Vec<crate::kv_cache::KvLeg>,
    /// SPOTLAB: PP package 4 (review). `two_phase` layer-sliced copy: the
    /// completed phase-1 flow's legs, on the `Completed` or `Aborted` event
    /// that ends a migration past phase 1 (empty otherwise).
    pub phase1_legs: Vec<crate::kv_cache::KvLeg>,
}

/// SPOTLAB: patch 8. A `begin_migration` the engine refused (nothing held).
#[derive(Debug, Clone, PartialEq)]
pub struct MigrationRefused {
    /// `Precondition` or `NoCapacity`.
    pub reason: MigrationAbortReason,
    pub message: String,
}

impl std::fmt::Display for MigrationRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.reason.as_str(), self.message)
    }
}

/// SPOTLAB: patch 8. The context a migration's destination shell is sized
/// for, at begin and at the freeze's top-up, for a request with `n`
/// computed positions: its context plus the next decode position. The one
/// place a later patch extends (migration.md Amendment A1: `+ nextn +
/// L_ahead` for speculative decoding).
pub(crate) fn shell_tokens(n: u32) -> u32 {
    n + 1
}

/// SPOTLAB: patch 16 (spec). Amendment A1: a destination pool that
/// speculates sizes the shell for the padded first pass and its lookahead,
/// `shell_tokens(n) + nextn + L_ahead`, so admission cannot fail.
pub(crate) fn spec_shell_tokens(n: u32, spec: Option<&super::SpecPlanner>) -> u32 {
    shell_tokens(n) + spec.map_or(0, |s| s.config().gamma + s.lookahead())
}

/// SPOTLAB: patch 8. Delivery step 3: the per-request state reset before a
/// migrated request lands on its destination (no draft pending there). The
/// one place a later patch sets a landing flag (Amendment A1 `spec_pad`).
fn prepare_landing(req: &mut Request) {
    req.pending_draft_len = 0;
    req.pending_round_commits = None;
    // SPOTLAB: patch 16 (spec). Amendment A1: the landed request's first
    // speculative schedule is padded (one known token left, no valid draft).
    req.spec_pad = true;
}

#[derive(Debug)]
enum Stage {
    /// Shell held; the request decodes on its source.
    Queued,
    /// `two_phase`: the phase-1 copy of `n0` tokens is in flight.
    Phase1 { flow: String, n0: u32, bytes: u64 },
    /// `two_phase`: phase 1 drained; freezes at the next boundary.
    Phase1Done { n0: u32, bytes: u64 },
    /// Off its source's running set (still holding its source KV); the
    /// final flow of `bytes` is in flight, after `prior` bytes of phase 1.
    Frozen { flow: String, req: Box<Request>, bytes: u64, prior: u64 },
}

#[derive(Debug)]
struct Migration {
    req_id: String,
    pool: PoolId,
    src_slot: usize,
    src_leader: usize,
    src: WorkerId,
    dst_slot: usize,
    dst: WorkerId,
    attempt: u32,
    preemptions_at_begin: u32,
    stage: Stage,
}

/// SPOTLAB: patch 8. The engine's migration bookkeeping.
#[derive(Debug, Default)]
pub(crate) struct MigrationState {
    pub(crate) cfg: MigrationConfig,
    by_id: BTreeMap<u64, Migration>,
    by_req: HashMap<String, u64>,
    /// Per source replica `(pool, leader slot)`: migration ids, FIFO in
    /// `begin_migration` call order.
    queues: BTreeMap<(PoolId, usize), Vec<u64>>,
    /// Flow id → migration id.
    flows: HashMap<String, u64>,
    /// Migrations begun per request (the flow id's attempt).
    attempts: HashMap<String, u32>,
    pub(crate) events: Vec<MigrationEvent>,
    /// A migration flow was submitted or cancelled during a step.
    pub(crate) flows_changed: bool,
    /// Requests being evicted at their next pass boundary, with the time
    /// of the eviction (their pass in flight then never commits).
    pub(crate) evicting: HashMap<String, f64>,
    /// Preemptions on workers holding an inbound shell.
    pub(crate) dst_preemptions: u64,
    /// SPOTLAB: PP package 4 (review). Completed phase-1 legs per
    /// migration id (layer-sliced copies), reported when it ends.
    phase1_legs: HashMap<u64, Vec<crate::kv_cache::KvLeg>>,
}

impl MigrationState {
    pub(crate) fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    /// Whether a frozen migration's source is the worker `gid`.
    pub(crate) fn frozen_from(&self, gid: WorkerId) -> bool {
        self.by_id
            .values()
            .any(|m| m.src == gid && matches!(m.stage, Stage::Frozen { .. }))
    }

    /// Whether any live migration's shell is on a worker of `pool` in
    /// `slots`.
    pub(crate) fn shells_on(&self, pool: PoolId, slots: &[usize]) -> bool {
        self.by_id
            .values()
            .any(|m| m.pool == pool && slots.contains(&m.dst_slot))
    }

    pub(crate) fn num_frozen(&self) -> usize {
        self.by_id
            .values()
            .filter(|m| matches!(m.stage, Stage::Frozen { .. }))
            .count()
    }

    fn heads(&self, key: (PoolId, usize)) -> Vec<u64> {
        let q = self.queues.get(&key).map(Vec::as_slice).unwrap_or(&[]);
        let k = self.cfg.max_concurrent_per_source.unwrap_or(usize::MAX);
        q.iter().take(k).copied().collect()
    }
}

impl Engine {
    /// SPOTLAB: patch 8. Set the migration mechanism's settings.
    pub fn set_migration_config(&mut self, cfg: MigrationConfig) {
        self.mig.cfg = cfg;
    }

    pub fn migration_config(&self) -> MigrationConfig {
        self.mig.cfg
    }

    /// SPOTLAB: patch 8. Migrations begun and not yet delivered or aborted.
    pub fn migrations_in_flight(&self) -> usize {
        self.mig.by_id.len()
    }

    /// SPOTLAB: patch 8. Bytes a migration of `req_id` would move now
    /// (`sequence_transfer_bytes` at its current context on its worker);
    /// `None` unless it is running on a live worker.
    pub fn migration_bytes(&self, req_id: &str) -> Option<u64> {
        let (pool, slot) = self.find_running(req_id)?;
        let w = self.topology.pools[pool].worker(slot);
        let r = w.scheduler.running().iter().find(|r| r.request_id == req_id)?;
        Some(
            w.scheduler
                .kv_cache_manager()
                .sequence_transfer_bytes(r.num_computed_tokens),
        )
    }

    /// SPOTLAB: patch 8. Whether `req_id`'s migration has started copying
    /// (`two_phase` phase 1 in flight or done, or the final flow in flight):
    /// what is left of it is visible to the flow estimates and projections
    /// (a `two_phase` delta is small and not yet in flight).
    pub fn migration_copying(&self, req_id: &str) -> bool {
        self.mig
            .by_req
            .get(req_id)
            .and_then(|id| self.mig.by_id.get(id))
            .is_some_and(|m| {
                matches!(m.stage, Stage::Phase1 { .. } | Stage::Phase1Done { .. } | Stage::Frozen { .. })
            })
    }

    /// SPOTLAB: patch 8 (round 4). Projected admission of a new migration
    /// copy of `bytes` from worker `src` to worker `dst`, by the engine's own
    /// rule ([`MemoryGraph::project_migration_queue`]): it joins the end of
    /// its source replica's FIFO queue and starts when it is among the first
    /// `max_concurrent_per_source` (a slot frees when a copy ahead
    /// completes); then it shares the network with every live flow. The
    /// copies ahead are the ones that have begun: those copying hold their
    /// slot until their flow completes (a `two_phase` phase-1 copy until
    /// phase 1 completes: its delta is not modeled), a phase-1-done one
    /// holds it for its delta (priced 0 bytes). Copies still queued (not
    /// begun) are left to the caller, which issued them and plans them
    /// itself (the hybrid policies' schedule and destination ledger):
    /// counting them here too would charge them twice. Not modeled: the
    /// wait for the source's next pass boundary before a freeze (at most
    /// one decode pass). `None` for a worker not live.
    ///
    /// [`MemoryGraph::project_migration_queue`]: crate::kv_cache::MemoryGraph::project_migration_queue
    pub fn project_migration(
        &self,
        src: WorkerId,
        dst: WorkerId,
        bytes: u64,
    ) -> Option<crate::kv_cache::Admitted> {
        let &(pool, slot) = self.topology.slot_of.get(&src)?;
        self.topology.slot_of.get(&dst)?;
        let key = (pool, self.topology.pools[pool].leader_of(slot));
        // SPOTLAB: PP package 4. A layer-sliced pool projects its copies as
        // groups of legs (one slot each, done at the last leg).
        if self.kv_transfer_layers((pool, src.0 as usize), (pool, dst.0 as usize)).is_some() {
            return self.project_kv_migration(key, pool, src, dst, bytes);
        }
        let mut active = Vec::new();
        let mut pending = Vec::new();
        for id in self.mig.queues.get(&key).map(Vec::as_slice).unwrap_or(&[]) {
            let m = &self.mig.by_id[id];
            let (a, b) = (m.src.0 as usize, m.dst.0 as usize);
            match &m.stage {
                Stage::Phase1 { flow, .. } | Stage::Frozen { flow, .. } => active.push(flow.clone()),
                Stage::Queued => {}
                Stage::Phase1Done { .. } => pending.push((a, b, 0)),
            }
        }
        pending.push((src.0 as usize, dst.0 as usize, bytes));
        let cfg = self.mig.cfg;
        let g = self.topology.memory.lock().unwrap();
        let out = g
            .project_migration_queue(
                &active,
                cfg.max_concurrent_per_source.unwrap_or(usize::MAX),
                &pending,
                cfg.setup_s,
                cfg.flow_cap_bytes_per_s,
                self.current_time,
            )
            .ok()?;
        out.last().copied()
    }

    /// SPOTLAB: PP package 4. Start migration copy `flow` of `bytes` from
    /// graph worker `src` to `dst` of `pool`: a layer-sliced transfer (one
    /// leg per member pair, `rec` class, the setup latency and cap on every
    /// leg) on a layered PP pool, else the single patch-8 flow.
    #[allow(clippy::too_many_arguments)]
    fn submit_migration_flow(
        &mut self,
        flow: &str,
        pool: PoolId,
        src: usize,
        dst: usize,
        bytes: u64,
        cfg: MigrationConfig,
        now: f64,
    ) -> Result<(), String> {
        let layers = self.kv_transfer_layers((pool, src), (pool, dst));
        let mut g = self.topology.memory.lock().unwrap();
        g.advance(now);
        match layers {
            Some((fl, tl)) => g
                .submit_kv_transfer(
                    flow,
                    &crate::kv_cache::KvTransferSpec {
                        from: src,
                        from_layers: &fl,
                        to: dst,
                        to_layers: &tl,
                        bytes,
                        kind: crate::kv_cache::KvTransferKind::Migration {
                            setup_s: cfg.setup_s,
                            cap_bytes_per_s: cfg.flow_cap_bytes_per_s,
                        },
                    },
                    now,
                )
                .map(|_| ()),
            None => g.submit_migration(flow, src, dst, bytes, cfg.setup_s, cfg.flow_cap_bytes_per_s, now),
        }
    }

    /// SPOTLAB: PP package 4. [`Self::project_migration`] on a layered PP
    /// pool: the copies ahead in `key`'s queue that are copying hold one slot
    /// each until their last leg lands; a phase-1-done head holds its slot
    /// for a zero-byte delta; the new copy of `bytes` enters as one group of
    /// legs (matched stages: one per stage pair).
    fn project_kv_migration(
        &self,
        key: (PoolId, usize),
        pool: PoolId,
        src: WorkerId,
        dst: WorkerId,
        bytes: u64,
    ) -> Option<crate::kv_cache::Admitted> {
        use crate::kv_cache::{KvTransferKind, KvTransferSpec};
        let cfg = self.mig.cfg;
        let kind = KvTransferKind::Migration {
            setup_s: cfg.setup_s,
            cap_bytes_per_s: cfg.flow_cap_bytes_per_s,
        };
        // Review r3: each copy's layers are its endpoints' actual layouts.
        let plan = |from: WorkerId, to: WorkerId, bytes: u64| {
            let (fl, tl) = self.kv_transfer_layers((pool, from.0 as usize), (pool, to.0 as usize))?;
            Some((from, to, bytes, fl, tl))
        };
        let mut active = Vec::new();
        let mut planned = Vec::new();
        for id in self.mig.queues.get(&key).map(Vec::as_slice).unwrap_or(&[]) {
            let m = &self.mig.by_id[id];
            match &m.stage {
                Stage::Phase1 { flow, .. } | Stage::Frozen { flow, .. } => active.push(flow.clone()),
                Stage::Queued => {}
                Stage::Phase1Done { .. } => planned.push(plan(m.src, m.dst, 0)?),
            }
        }
        planned.push(plan(src, dst, bytes)?);
        let pending: Vec<KvTransferSpec<'_>> = planned
            .iter()
            .map(|(from, to, bytes, fl, tl)| KvTransferSpec {
                from: from.0 as usize,
                from_layers: fl,
                to: to.0 as usize,
                to_layers: tl,
                bytes: *bytes,
                kind,
            })
            .collect();
        let g = self.topology.memory.lock().unwrap();
        let out = g
            .project_kv_queue(
                &active,
                cfg.max_concurrent_per_source.unwrap_or(usize::MAX),
                &pending,
                self.current_time,
            )
            .ok()?;
        out.last().copied()
    }

    /// SPOTLAB: patch 8 (round 4). The engine's migration setup latency.
    pub fn migration_setup_s(&self) -> f64 {
        self.mig.cfg.setup_s
    }

    /// SPOTLAB: patch 8. The worker whose running set holds `req_id`, or
    /// that a frozen migration of it is leaving.
    pub fn request_worker(&self, req_id: &str) -> Option<WorkerId> {
        if let Some(m) = self.mig.by_req.get(req_id).map(|id| &self.mig.by_id[id]) {
            return Some(m.src);
        }
        let (pool, slot) = self.find_running(req_id)?;
        Some(self.topology.pools[pool].worker(slot).id())
    }

    /// `(pool, slot)` of the live worker whose running set holds `req_id`.
    fn find_running(&self, req_id: &str) -> Option<(PoolId, usize)> {
        self.topology
            .pools
            .iter()
            .enumerate()
            .find_map(|(p, pool)| {
                pool.slots.iter().enumerate().find_map(|(s, w)| {
                    w.as_ref()
                        .filter(|w| w.scheduler.running().iter().any(|r| r.request_id == req_id))
                        .map(|_| (p, s))
                })
            })
    }

    /// SPOTLAB: patch 8. Begin migrating running decode request `req_id`
    /// to worker `dst` (a rank of another replica of the same pool, which
    /// must be `Active`), as migration `mig_id` (the driver's). Reserves
    /// the destination shell now, sized for `num_computed_tokens + 1`
    /// positions; the request freezes at its source's next pass boundary
    /// at which it heads its source's queue (§3.4). Refused, holding
    /// nothing, with `Precondition` or `NoCapacity`.
    pub fn begin_migration(
        &mut self,
        req_id: &str,
        dst: WorkerId,
        mig_id: u64,
    ) -> Result<(), MigrationRefused> {
        let pre = |message: String| MigrationRefused {
            reason: MigrationAbortReason::Precondition,
            message,
        };
        if self.mig.by_id.contains_key(&mig_id) {
            return Err(pre(format!("migration id {mig_id} already in use")));
        }
        if self.mig.by_req.contains_key(req_id) {
            return Err(pre(format!("{req_id} is already migrating")));
        }
        if self.cancelling.contains_key(req_id) {
            return Err(pre(format!("{req_id} is being cancelled or evicted")));
        }
        let (pool, src_slot) = self
            .find_running(req_id)
            .ok_or_else(|| pre(format!("{req_id} is not running on a live worker")))?;
        let &(dpool, dst_slot) = self
            .topology
            .slot_of
            .get(&dst)
            .ok_or_else(|| pre(format!("no live worker {dst}")))?;
        let p = &self.topology.pools[pool];
        let src_leader = p.leader_of(src_slot);
        if dpool != pool {
            return Err(pre(format!("{dst} is not in {req_id}'s pool {pool}")));
        }
        if p.leader_of(dst_slot) == src_leader {
            return Err(pre(format!("{dst} is on {req_id}'s own replica")));
        }
        // SPOTLAB: detection delay (arch §8.9). A dead rank is not a target.
        if p.worker(dst_slot).state != super::WorkerState::Active || p.worker(dst_slot).dead.is_some() {
            return Err(pre(format!("{dst} is not active")));
        }
        // SPOTLAB: PP package 4 (review). A layer-sliced copy needs a route
        // for every leg: refuse now rather than fail at the freeze, after
        // the request has left its source.
        let src_g = p.worker(src_slot).id().0 as usize;
        if let Some((fl, tl)) = self.kv_transfer_layers((pool, src_g), (pool, dst.0 as usize)) {
            let cfg = self.mig.cfg;
            let spec = crate::kv_cache::KvTransferSpec {
                from: p.worker(src_slot).id().0 as usize,
                from_layers: &fl,
                to: dst.0 as usize,
                to_layers: &tl,
                bytes: 1,
                kind: crate::kv_cache::KvTransferKind::Migration {
                    setup_s: cfg.setup_s,
                    cap_bytes_per_s: cfg.flow_cap_bytes_per_s,
                },
            };
            self.topology
                .memory
                .lock()
                .unwrap()
                .plan_kv_transfer("route-check", &spec)
                .map_err(|m| pre(format!("{req_id}: no KV route to {dst}: {m}")))?;
        }
        let p = &self.topology.pools[pool];
        let src_w = p.worker(src_slot);
        let src = src_w.id();
        let req = src_w
            .scheduler
            .running()
            .iter()
            .find(|r| r.request_id == req_id)
            .expect("found running");
        if req.is_prefill() || req.is_finished() {
            return Err(pre(format!("{req_id} is not a decoding request")));
        }
        let n_begin = req.num_computed_tokens;
        let preemptions_at_begin = req.num_preemptions;
        let req = req.clone();
        let now = self.current_time;
        let shell = spec_shell_tokens(n_begin, self.spec[pool].as_ref());
        let d = &mut self.topology.pools[pool];
        // The shell counts toward the destination's `max_num_seqs` (review M2).
        let ds = &d.worker(dst_slot).scheduler;
        if ds.seqs_held() >= ds.config().max_num_seqs as usize {
            return Err(MigrationRefused {
                reason: MigrationAbortReason::NoCapacity,
                message: format!(
                    "{dst} holds {} of max_num_seqs {} sequences",
                    ds.seqs_held(),
                    ds.config().max_num_seqs
                ),
            });
        }
        if !d.worker_mut(dst_slot).scheduler.reserve_inbound(&req, shell) {
            return Err(MigrationRefused {
                reason: MigrationAbortReason::NoCapacity,
                message: format!("{dst} cannot hold {req_id}'s {shell} positions"),
            });
        }
        d.router.on_routed(&req, dst, now);
        self.flush_kv_events(pool, dst_slot);
        let attempt = {
            let a = self.mig.attempts.entry(req_id.to_string()).or_insert(0);
            *a += 1;
            *a
        };
        self.mig.by_id.insert(
            mig_id,
            Migration {
                req_id: req_id.to_string(),
                pool,
                src_slot,
                src_leader,
                src,
                dst_slot,
                dst,
                attempt,
                preemptions_at_begin,
                stage: Stage::Queued,
            },
        );
        self.mig.by_req.insert(req_id.to_string(), mig_id);
        self.mig
            .queues
            .entry((pool, src_leader))
            .or_default()
            .push(mig_id);
        self.advance_migration_queue((pool, src_leader));
        self.rearm_flows();
        Ok(())
    }

    /// SPOTLAB: patch 8. Withdraw migration `mig_id` before its freeze
    /// (aborts `Policy`). An error once frozen, or for an unknown id.
    pub fn cancel_migration(&mut self, mig_id: u64) -> Result<(), String> {
        let m = self
            .mig
            .by_id
            .get(&mig_id)
            .ok_or_else(|| format!("no migration {mig_id} in flight"))?;
        if matches!(m.stage, Stage::Frozen { .. }) {
            return Err(format!("migration {mig_id} is frozen: too late"));
        }
        self.abort_migration(mig_id, MigrationAbortReason::Policy, false);
        self.rearm_flows();
        Ok(())
    }

    /// Heads of `key`'s queue start what they can: under `two_phase` their
    /// phase-1 copy; either way the source is woken so a stop-and-copy head
    /// freezes at its next boundary.
    fn advance_migration_queue(&mut self, key: (PoolId, usize)) {
        let (pool, leader) = key;
        if !self.topology.pools[pool].is_live(leader) {
            return;
        }
        if self.mig.cfg.mode == MigrationMode::TwoPhase {
            for id in self.mig.heads(key) {
                if matches!(self.mig.by_id[&id].stage, Stage::Queued) {
                    self.start_phase1(id);
                }
            }
        }
        if !self.mig.heads(key).is_empty() {
            let now = self.current_time;
            self.maybe_wake_worker(pool, leader, now);
        }
    }

    fn start_phase1(&mut self, id: u64) {
        let now = self.current_time;
        let m = &self.mig.by_id[&id];
        let w = self.topology.pools[m.pool].worker(m.src_slot);
        // SPOTLAB: PP package 4 (review). A pipelined source has computed KV
        // only up to its retired frontier: rows of batches still in flight
        // are copied by the delta.
        let pp = w.pp.is_some();
        let Some(n0) = w
            .scheduler
            .running()
            .iter()
            .find(|r| r.request_id == m.req_id)
            .map(|r| if pp { w.scheduler.pp_retired_frontier(r) } else { r.num_computed_tokens })
        else {
            // Not running (preempted): the next boundary aborts it.
            return;
        };
        let bytes = w.scheduler.kv_cache_manager().sequence_transfer_bytes(n0);
        let flow = format!("rec:mig:{}:{}:p1", m.req_id, m.attempt);
        let (src, dst) = (m.src.0 as usize, m.dst.0 as usize);
        let cfg = self.mig.cfg;
        let pool = m.pool;
        let submitted = self.submit_migration_flow(&flow, pool, src, dst, bytes, cfg, now);
        if submitted.is_err() {
            self.abort_migration(id, MigrationAbortReason::Precondition, false);
            return;
        }
        self.mig.flows.insert(flow.clone(), id);
        self.mig.flows_changed = true;
        self.mig.by_id.get_mut(&id).unwrap().stage = Stage::Phase1 { flow, n0, bytes };
    }

    /// End migration `id` with `reason`: its flow is cancelled, its shell
    /// released (unless `dst_gone`: it dies with the worker), and the
    /// abort reported; the source queue moves on. Returns the request when
    /// the migration was frozen: the caller decides its fate.
    fn abort_migration(
        &mut self,
        id: u64,
        reason: MigrationAbortReason,
        dst_gone: bool,
    ) -> Option<Request> {
        let now = self.current_time;
        let m = self.mig.by_id.remove(&id)?;
        self.mig.by_req.remove(&m.req_id);
        let key = (m.pool, m.src_leader);
        if let Some(q) = self.mig.queues.get_mut(&key) {
            q.retain(|&x| x != id);
            if q.is_empty() {
                self.mig.queues.remove(&key);
            }
        }
        // (flow in flight, its bytes, bytes moved by earlier flows)
        let (flow, req, done) = match m.stage {
            Stage::Queued => (None, None, 0),
            Stage::Phase1Done { bytes, .. } => (None, None, bytes),
            Stage::Phase1 { flow, bytes, .. } => (Some((flow, bytes)), None, 0),
            Stage::Frozen { flow, req, bytes, prior } => (Some((flow, bytes)), Some(*req), prior),
        };
        let mut moved = done;
        let mut legs = Vec::new();
        if let Some((flow, bytes)) = flow {
            self.mig.flows.remove(&flow);
            let mut g = self.topology.memory.lock().unwrap();
            g.advance(now);
            // Review (low): the bytes it moved before the cancel are billed.
            let left = g.cancel_migration_remaining(&flow).unwrap_or(0.0);
            moved += bytes.saturating_sub(left.round() as u64);
            // SPOTLAB: PP package 4. A layer-sliced copy's legs (moved bytes).
            legs = g.take_kv_legs(&flow).unwrap_or_default();
            self.mig.flows_changed = true;
        }
        if !dst_gone && self.topology.pools[m.pool].is_live(m.dst_slot) {
            let p = &mut self.topology.pools[m.pool];
            p.worker_mut(m.dst_slot)
                .scheduler
                .release_inbound(&m.req_id);
            p.router.on_request_complete(&m.req_id, m.dst, now);
            let sched = &p.worker(m.dst_slot).scheduler;
            let wake = sched.num_waiting() > 0;
            self.flush_kv_events(m.pool, m.dst_slot);
            if wake {
                self.maybe_wake_worker(m.pool, m.dst_slot, now);
            }
        }
        self.mig.events.push(MigrationEvent {
            mig_id: id,
            req_id: m.req_id,
            src: m.src,
            dst: m.dst,
            kind: MigrationEventKind::Aborted { t: now, reason, moved },
            legs,
            phase1_legs: self.mig.phase1_legs.remove(&id).unwrap_or_default(),
        });
        self.advance_migration_queue(key);
        req
    }

    /// SPOTLAB: patch 8. A pass boundary of the group `members` (led by
    /// `members[0]`) of `pool`, after cancelled requests left and before
    /// the next schedule: queued migrations whose request finished or was
    /// preempted abort, then the heads freeze.
    pub(super) fn migration_boundary(&mut self, pool: PoolId, members: &[usize]) {
        let key = (pool, members[0]);
        let Some(queue) = self.mig.queues.get(&key).cloned() else {
            return;
        };
        for id in queue {
            let m = &self.mig.by_id[&id];
            if matches!(m.stage, Stage::Frozen { .. }) {
                continue;
            }
            let sched = &self.topology.pools[pool].worker(m.src_slot).scheduler;
            let reason = match sched.locate(&m.req_id) {
                Some(Held::Running) => {
                    let r = sched
                        .running()
                        .iter()
                        .find(|r| r.request_id == m.req_id)
                        .expect("located");
                    if r.is_finished() {
                        Some(MigrationAbortReason::Finished)
                    } else if r.num_preemptions != m.preemptions_at_begin || r.is_prefill() {
                        Some(MigrationAbortReason::Preempted)
                    } else {
                        None
                    }
                }
                Some(_) => Some(MigrationAbortReason::Preempted),
                // Gone without a migration abort (should not happen).
                None => Some(MigrationAbortReason::Finished),
            };
            if let Some(reason) = reason {
                self.abort_migration(id, reason, false);
            }
        }
        let two_phase = self.mig.cfg.mode == MigrationMode::TwoPhase;
        for id in self.mig.heads(key) {
            let ready = match self.mig.by_id[&id].stage {
                Stage::Queued => !two_phase,
                Stage::Phase1Done { .. } => true,
                _ => false,
            };
            // SPOTLAB: PP package 4. A pipelined source freezes a request
            // only with none of its entries in flight.
            let m = &self.mig.by_id[&id];
            let in_flight = self.topology.pools[pool].worker(m.src_slot).pp.is_some()
                && self.topology.pools[pool]
                    .worker(m.src_slot)
                    .scheduler
                    .pp_entries_in_flight(&m.req_id)
                    > 0;
            if ready && !in_flight {
                self.freeze_migration(id);
            }
        }
    }

    /// Freeze migration `id` (its request is running on its source, at a
    /// pass boundary): top up the shell, take the request off the source's
    /// running set, and start its final flow.
    fn freeze_migration(&mut self, id: u64) {
        let now = self.current_time;
        let (pool, src_slot, dst_slot, req_id) = {
            let m = &self.mig.by_id[&id];
            (m.pool, m.src_slot, m.dst_slot, m.req_id.clone())
        };
        let n = self.topology.pools[pool]
            .worker(src_slot)
            .scheduler
            .running()
            .iter()
            .find(|r| r.request_id == req_id)
            .map(|r| r.num_computed_tokens)
            .expect("a head freezes while running");
        // Top-up: the shell grows to the context at the freeze.
        let shell = spec_shell_tokens(n, self.spec[pool].as_ref());
        let grown = self.topology.pools[pool]
            .worker_mut(dst_slot)
            .scheduler
            .top_up_inbound(&req_id, shell);
        self.flush_kv_events(pool, dst_slot);
        if !grown {
            self.abort_migration(id, MigrationAbortReason::NoCapacity, false);
            return;
        }
        let p = &mut self.topology.pools[pool];
        let w = p.worker_mut(src_slot);
        let src = w.id();
        let req = w
            .scheduler
            .take_running(&req_id)
            .expect("a head freezes while running");
        // An overlap scheduler's deferred first token goes out now.
        if let Some(k) = w.overlap_first_tokens.iter().position(|r| *r == req_id) {
            w.overlap_first_tokens.remove(k);
            w.prefilled.retain(|r| *r != req_id);
            p.router.on_prefill_complete(&req_id, src, now);
        }
        let mgr = p.worker(src_slot).scheduler.kv_cache_manager();
        let (bytes, total, prior) = match self.mig.by_id[&id].stage {
            Stage::Phase1Done { n0, bytes: b1 } => {
                // The blocks written since phase 1, including a resend of the
                // block that was partial at `n0` (it has grown since; review).
                let bpb = mgr.bytes_per_block();
                let bs = mgr.block_size().max(1);
                let full_at_n0 = mgr.content_blocks_for_tokens(n0 - n0 % bs) as u64;
                let content = if n > n0 {
                    (mgr.content_blocks_for_tokens(n) as u64).saturating_sub(full_at_n0) * bpb
                } else {
                    0
                };
                let delta = content + mgr.window_bytes_at(n) + mgr.per_seq_state_bytes();
                (delta, b1 + delta, b1)
            }
            _ => {
                let b = mgr.sequence_transfer_bytes(n);
                (b, b, 0)
            }
        };
        let m = &self.mig.by_id[&id];
        let flow = format!("rec:mig:{}:{}", req_id, m.attempt);
        let (sg, dg, dst) = (m.src.0 as usize, m.dst.0 as usize, m.dst);
        let cfg = self.mig.cfg;
        self.submit_migration_flow(&flow, pool, sg, dg, bytes, cfg, now)
            .expect("migration flow id is unique per attempt");
        self.mig.flows.insert(flow.clone(), id);
        self.mig.flows_changed = true;
        self.mig.by_id.get_mut(&id).unwrap().stage = Stage::Frozen {
            flow,
            req: Box::new(req),
            bytes,
            prior,
        };
        self.mig.events.push(MigrationEvent {
            mig_id: id,
            req_id,
            src,
            dst,
            kind: MigrationEventKind::Frozen {
                t: now,
                bytes: total,
                delta_bytes: bytes,
            },
            legs: Vec::new(),
            phase1_legs: Vec::new(),
        });
    }

    /// SPOTLAB: patch 8. Migration flows that drained now, sorted.
    pub(super) fn migration_flows_done(&mut self, mut done: Vec<String>) {
        done.sort();
        for flow in done {
            // A flow cancelled in the instant it completed is unknown here.
            let Some(id) = self.mig.flows.remove(&flow) else {
                continue;
            };
            // SPOTLAB: PP package 4. Phase-1 legs are kept for the event
            // that ends the migration; the final flow's go with its
            // `Completed` event. A layer-sliced flow's folded completion
            // record is drained either way (review).
            if matches!(self.mig.by_id[&id].stage, Stage::Phase1 { .. }) {
                let legs = self.pd_take_legs(&flow);
                if !legs.is_empty() {
                    self.topology.memory.lock().unwrap().take_transfer_stat(&flow);
                    self.mig.phase1_legs.insert(id, legs);
                }
            }
            match self.mig.by_id[&id].stage {
                Stage::Phase1 { n0, bytes, .. } => {
                    let m = self.mig.by_id.get_mut(&id).unwrap();
                    m.stage = Stage::Phase1Done { n0, bytes };
                    let (pool, slot) = (m.pool, m.src_slot);
                    let now = self.current_time;
                    self.maybe_wake_worker(pool, slot, now);
                }
                Stage::Frozen { .. } => self.deliver_migrated(id),
                _ => {}
            }
        }
    }

    /// §3.1 delivery, strictly in order: free the source hold, release the
    /// shell, admit the request into the blocks the shell held.
    fn deliver_migrated(&mut self, id: u64) {
        let now = self.current_time;
        let m = self.mig.by_id.remove(&id).expect("delivered migration");
        self.mig.by_req.remove(&m.req_id);
        let key = (m.pool, m.src_leader);
        if let Some(q) = self.mig.queues.get_mut(&key) {
            q.retain(|&x| x != id);
            if q.is_empty() {
                self.mig.queues.remove(&key);
            }
        }
        let Stage::Frozen { req, flow, .. } = m.stage else {
            unreachable!("delivered before its freeze")
        };
        let legs = self.pd_take_legs(&flow);
        if !legs.is_empty() {
            self.topology.memory.lock().unwrap().take_transfer_stat(&flow);
        }
        let phase1_legs = self.mig.phase1_legs.remove(&id).unwrap_or_default();
        let mut req = *req;
        let p = &mut self.topology.pools[m.pool];
        // 1. The source lets its KV go (its hashes stay hittable there).
        p.worker_mut(m.src_slot)
            .scheduler
            .release_handed_off(&mut req);
        // 2. The shell goes.
        p.worker_mut(m.dst_slot)
            .scheduler
            .release_inbound(&m.req_id);
        // 3. The request lands in what the shell held.
        req.worker = Some(m.dst.0);
        prepare_landing(&mut req);
        // The copied context shares what the destination already holds.
        let shared = req.num_computed_tokens;
        let got = p
            .worker_mut(m.dst_slot)
            .scheduler
            .kv_cache_manager_mut()
            .allocate_blocks_sharing(&mut req, 1, shared);
        debug_assert!(got.is_some(), "a migrated request fits its shell's blocks");
        // 4. Appended to the destination's running set.
        p.worker_mut(m.dst_slot).scheduler.readmit_running(req);
        p.router.on_request_complete(&m.req_id, m.src, now);
        self.flush_kv_events(m.pool, m.src_slot);
        self.flush_kv_events(m.pool, m.dst_slot);
        self.maybe_wake_worker(m.pool, m.src_slot, now);
        self.maybe_wake_worker(m.pool, m.dst_slot, now);
        self.mig.events.push(MigrationEvent {
            mig_id: id,
            req_id: m.req_id,
            src: m.src,
            dst: m.dst,
            kind: MigrationEventKind::Completed { t: now },
            legs,
            phase1_legs,
        });
        self.advance_migration_queue(key);
    }

    /// SPOTLAB: PP recovery (b), SpotServe-style re-shard (pp.md §6.5). The logical bytes of the
    /// contexts of the decoding requests running on worker `worker` (`sequence_transfer_bytes`
    /// at each one's computed tokens); 0 for an unknown worker.
    pub fn worker_context_bytes(&self, worker: WorkerId) -> u64 {
        let Some(&(pool, slot)) = self.topology.slot_of.get(&worker) else {
            return 0;
        };
        let w = self.topology.pools[pool].worker(slot);
        let mgr = w.scheduler.kv_cache_manager();
        w.scheduler
            .running()
            .iter()
            .filter(|r| !r.is_prefill() && !r.is_finished())
            .map(|r| mgr.sequence_transfer_bytes(r.num_computed_tokens))
            .sum()
    }

    /// SPOTLAB: PP recovery (b). Take every decoding request off the frozen, quiesced PP worker
    /// `worker` (see [`Self::freeze_pp_worker`]) with its context, as a migration freeze does:
    /// each comes back with the logical bytes of its context, its KV released here (as a
    /// delivered hand-off source releases it) and the router told it left. Prefilling and
    /// waiting requests stay and fail with the worker. The caller carries the contexts to the
    /// new configuration ([`Self::import_pp_context`]) or replays them.
    pub fn export_pp_contexts(&mut self, worker: WorkerId) -> Result<Vec<(Request, u64)>, String> {
        if !self.pp_quiesced(worker) {
            return Err(format!("worker {worker} is not a frozen, quiesced PP worker"));
        }
        let &(pool, slot) = self.topology.slot_of.get(&worker).expect("quiesced worker");
        let now = self.current_time;
        let ids: Vec<String> = self.topology.pools[pool]
            .worker(slot)
            .scheduler
            .running()
            .iter()
            .filter(|r| !r.is_prefill() && !r.is_finished())
            .map(|r| r.request_id.clone())
            .collect();
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            let p = &mut self.topology.pools[pool];
            let w = p.worker_mut(slot);
            let mut req = w.scheduler.take_running(&id).expect("listed as running");
            let bytes = w
                .scheduler
                .kv_cache_manager()
                .sequence_transfer_bytes(req.num_computed_tokens);
            w.scheduler.release_handed_off(&mut req);
            p.router.on_request_complete(&id, worker, now);
            out.push((req, bytes));
        }
        self.flush_kv_events(pool, slot);
        Ok(out)
    }

    /// SPOTLAB: PP recovery (b). Land an exported context on the PP worker `worker` (a new
    /// configuration being published), as a migration delivery lands it: the request joins the
    /// running set with blocks for its context plus one position. Refused (the request returned,
    /// nothing held) when the worker holds `max_num_seqs` sequences or its free blocks cannot
    /// cover the context.
    pub fn import_pp_context(&mut self, worker: WorkerId, mut req: Request) -> Result<(), Box<Request>> {
        let Some(&(pool, slot)) = self.topology.slot_of.get(&worker) else {
            return Err(Box::new(req));
        };
        let now = self.current_time;
        let p = &mut self.topology.pools[pool];
        let s = &mut p.worker_mut(slot).scheduler;
        if s.seqs_held() >= s.config().max_num_seqs as usize {
            return Err(Box::new(req));
        }
        req.worker = Some(worker.0);
        prepare_landing(&mut req);
        let shared = req.num_computed_tokens;
        if s
            .kv_cache_manager_mut()
            .allocate_blocks_sharing(&mut req, 1, shared)
            .is_none()
        {
            req.worker = None;
            return Err(Box::new(req));
        }
        p.router.on_routed(&req, worker, now);
        p.worker_mut(slot).scheduler.readmit_running(req);
        self.flush_kv_events(pool, slot);
        self.maybe_wake_worker(pool, slot, now);
        Ok(())
    }

    /// SPOTLAB: patch 8. Replica `ranks` of `pool` is being killed (before
    /// its requests are taken): settle the migrations touching it, per the
    /// §3.1 kill-case table.
    pub(super) fn migrations_on_kill(&mut self, pool: PoolId, ranks: &[WorkerId]) {
        if self.mig.is_empty() {
            return;
        }
        let touched: Vec<u64> = self
            .mig
            .by_id
            .iter()
            .filter(|(_, m)| m.pool == pool && (ranks.contains(&m.src) || ranks.contains(&m.dst)))
            .map(|(&id, _)| id)
            .collect();
        for id in touched {
            let m = &self.mig.by_id[&id];
            let (src_slot, src) = (m.src_slot, m.src);
            if ranks.contains(&m.src) {
                if let Some(req) = self.abort_migration(id, MigrationAbortReason::SourceKilled, false)
                {
                    // Frozen: its KV is gone with the source; its last
                    // pass ended at or before the freeze, so its progress
                    // stays.
                    self.fail(req, pool, Some(src), FailureReason::WorkerKilled);
                }
            } else if let Some(req) =
                self.abort_migration(id, MigrationAbortReason::DestKilled, true)
            {
                // Frozen: back to its source, which still holds its KV.
                let now = self.current_time;
                self.topology.pools[pool]
                    .worker_mut(src_slot)
                    .scheduler
                    .readmit_running(req);
                self.maybe_wake_worker(pool, src_slot, now);
            }
        }
    }

    /// SPOTLAB: patch 8 / patch 10. `cancel_request` meets a migrating
    /// request first: before its freeze the migration aborts `Cancelled`
    /// and the cancel goes on as usual (`None`); once frozen the flow,
    /// shell and source hold are released and it is removed now.
    pub(super) fn cancel_migrating(&mut self, id: &str) -> Option<CancelOutcome> {
        let &mig = self.mig.by_req.get(id)?;
        let (pool, src_slot, src) = {
            let m = &self.mig.by_id[&mig];
            (m.pool, m.src_slot, m.src)
        };
        let req = self.abort_migration(mig, MigrationAbortReason::Cancelled, false);
        self.rearm_flows();
        let mut req = req?;
        let now = self.current_time;
        let p = &mut self.topology.pools[pool];
        p.worker_mut(src_slot)
            .scheduler
            .release_handed_off(&mut req);
        p.router.on_request_complete(id, src, now);
        self.flush_kv_events(pool, src_slot);
        let sched = &self.topology.pools[pool].worker(src_slot).scheduler;
        if sched.num_waiting() > 0 || sched.num_running() > 0 {
            self.maybe_wake_worker(pool, src_slot, now);
        }
        self.cancelled.push(id.to_string());
        self.check_draining();
        Some(CancelOutcome::Removed(CancelLocation::Migrating))
    }

    /// SPOTLAB: patch 8. Evict request `id` so the driver can route it
    /// elsewhere: it fails with [`FailureReason::Evicted`], holding no KV.
    ///
    /// | Where | What happens |
    /// |---|---|
    /// | pending arrival, waiting, staging, refused | removed now (its KV freed); the failure surfaces in the next step at the current time |
    /// | running, promoting | at its worker's next pass boundary, like a cancel; the pass in flight never commits for it |
    /// | queued hand-off, hand-off, frozen migration | `Err`: too late |
    ///
    /// A queued (not frozen) migration of the request is withdrawn
    /// (`Policy`) first.
    pub fn evict_request(&mut self, id: &str) -> Result<CancelOutcome, String> {
        if self.cancelling.contains_key(id) {
            return Err(format!("request {id} is already being cancelled or evicted"));
        }
        if self.queued_handoffs.contains_key(id) || self.parked.contains_key(id) {
            return Err(format!("request {id} is in a hand-off: too late to evict"));
        }
        if let Some(&mig) = self.mig.by_req.get(id) {
            if matches!(self.mig.by_id[&mig].stage, Stage::Frozen { .. }) {
                return Err(format!("request {id} is migrating: too late to evict"));
            }
            self.abort_migration(mig, MigrationAbortReason::Policy, false);
            self.rearm_flows();
        }
        let now = self.current_time;
        // A pending arrival.
        let mut taken = None;
        let mut kept = Vec::with_capacity(self.events.len());
        for e in std::mem::take(&mut self.events).into_vec() {
            match e.kind {
                EventKind::Arrival(r) if taken.is_none() && r.request_id == id => taken = Some(*r),
                kind => kept.push(super::TimedEvent { kind, ..e }),
            }
        }
        self.events = kept.into();
        if let Some(req) = taken {
            let entry = self.topology.entry_pool();
            self.fail(req, entry, None, FailureReason::Evicted);
            self.push_first(EventKind::Report);
            return Ok(CancelOutcome::Removed(CancelLocation::Arrival));
        }
        let found = self
            .topology
            .pools
            .iter()
            .enumerate()
            .find_map(|(p, pool)| {
                pool.slots.iter().enumerate().find_map(|(s, w)| {
                    w.as_ref()
                        .and_then(|w| w.scheduler.locate(id))
                        .map(|held| (p, s, held))
                })
            });
        let Some((pool, slot, held)) = found else {
            return Err(format!("no request {id} in the engine"));
        };
        let location = match held {
            Held::Waiting => CancelLocation::Waiting,
            Held::Running => CancelLocation::Running,
            Held::Promoting => CancelLocation::Promoting,
            Held::Staging => CancelLocation::Staging,
            Held::Refused => CancelLocation::Refused,
        };
        if matches!(held, Held::Running | Held::Promoting) {
            self.cancelling.insert(id.to_string(), Some((pool, slot)));
            self.mig.evicting.insert(id.to_string(), now);
            for p in self.pending_passes.iter_mut().filter(|p| p.t_end > now) {
                p.tokens.retain(|(r, _)| r != id);
            }
            if held == Held::Running {
                self.maybe_wake_worker(pool, slot, now);
            }
            return Ok(CancelOutcome::Deferred(location));
        }
        let w = self.topology.pools[pool].worker_mut(slot);
        let rank = w.id();
        let req = w
            .scheduler
            .cancel_request(id, now)
            .ok_or_else(|| format!("request {id} could not be removed"))?;
        self.forget_removed(pool, slot, &req, true, false);
        self.fail(req, pool, Some(rank), FailureReason::Evicted);
        self.push_first(EventKind::Report);
        self.check_draining();
        Ok(CancelOutcome::Removed(location))
    }

    /// SPOTLAB: patch 8. Migrations frozen (their final flow in flight).
    pub fn migrations_frozen(&self) -> usize {
        self.mig.num_frozen()
    }

    /// SPOTLAB: patch 8. Destination preemptions observed while the
    /// preempting worker held an inbound migration shell.
    pub fn migration_dst_preemptions(&self) -> u64 {
        self.mig.dst_preemptions
    }

    /// SPOTLAB: patch 8. The requests worker `w` holds — running (in
    /// order), then waiting, parked on a promotion or a stage — as a policy
    /// may see them; `None` for a worker not in the topology.
    pub fn worker_requests(&self, w: WorkerId) -> Option<Vec<HeldRequest>> {
        let &(pool, slot) = self.topology.slot_of.get(&w)?;
        let sched = &self.topology.pools[pool].worker(slot).scheduler;
        let max_model_len = sched.config().max_model_len;
        let view = |r: &Request, running: bool| HeldRequest {
            id: r.request_id.clone(),
            context_tokens: r.num_computed_tokens,
            output_tokens: r.num_output_tokens,
            max_output_tokens: r.max_output_tokens,
            prompt_tokens: r.num_prompt_tokens,
            max_model_len,
            running,
            prefill: r.is_prefill(),
            holds_kv: !r.kv_blocks.is_empty(),
            migrating: self.mig.by_req.contains_key(&r.request_id),
        };
        // A request being cancelled or evicted (it leaves at its worker's next
        // pass boundary) is already gone for a policy: it can neither be
        // evicted nor migrated again (review C4).
        let live = |r: &&Request| !self.cancelling.contains_key(&r.request_id);
        let mut out: Vec<HeldRequest> = sched
            .running()
            .iter()
            .filter(live)
            .map(|r| view(r, true))
            .collect();
        out.extend(
            sched
                .waiting()
                .iter()
                .chain(sched.pending_transfers())
                .chain(sched.pending_storage())
                .filter(live)
                .map(|r| view(r, false)),
        );
        Some(out)
    }

    /// SPOTLAB: patch 8. GPUs of worker `w` across all its pipeline stages.
    pub fn worker_gpus(&self, w: WorkerId) -> Option<u32> {
        let &(pool, slot) = self.topology.slot_of.get(&w)?;
        let pool = &self.topology.pools[pool];
        let tp = pool.worker(slot).compute_engine.parallel().tp.max(1);
        // SPOTLAB: PP recovery. A narrower variant worker has fewer members.
        let members = pool.spec.pp.and_then(|_| {
            let g = self.topology.memory.lock().unwrap();
            g.member_nodes(w.0 as usize).map(|m| m.len() as u32)
        });
        Some(tp * members.or(pool.spec.pp).unwrap_or(1))
    }

    /// SPOTLAB: patch 8. Bytes of a `tokens`-token sequence's KV on worker
    /// `w` (what a hand-off or migration of it sends).
    pub fn worker_transfer_bytes(&self, w: WorkerId, tokens: u32) -> Option<u64> {
        let &(pool, slot) = self.topology.slot_of.get(&w)?;
        Some(
            self.topology.pools[pool]
                .worker(slot)
                .scheduler
                .kv_cache_manager()
                .sequence_transfer_bytes(tokens),
        )
    }

    /// SPOTLAB: patch 8. Free KV blocks of worker `w`.
    pub fn worker_free_blocks(&self, w: WorkerId) -> Option<u64> {
        let &(pool, slot) = self.topology.slot_of.get(&w)?;
        Some(
            self.topology.pools[pool]
                .worker(slot)
                .scheduler
                .kv_cache_manager()
                .num_free_blocks() as u64,
        )
    }

    /// SPOTLAB: patch 8. Sequence slots worker `w` has free under its
    /// `max_num_seqs` (running requests and inbound migration shells count).
    pub fn worker_free_seq_slots(&self, w: WorkerId) -> Option<u32> {
        let &(pool, slot) = self.topology.slot_of.get(&w)?;
        let s = &self.topology.pools[pool].worker(slot).scheduler;
        Some((s.config().max_num_seqs as usize).saturating_sub(s.seqs_held()) as u32)
    }

    /// SPOTLAB: patch 8. Blocks a migration of running `req_id` would
    /// reserve at its destination now: `blocks_for_context(n + 1)`.
    pub fn migration_blocks(&self, req_id: &str) -> Option<u64> {
        let (pool, slot) = self.find_running(req_id)?;
        let s = &self.topology.pools[pool].worker(slot).scheduler;
        let r = s.running().iter().find(|r| r.request_id == req_id)?;
        Some(
            s.kv_cache_manager().blocks_for_context(spec_shell_tokens(
                r.num_computed_tokens,
                self.spec[pool].as_ref(),
            )) as u64,
        )
    }

    /// SPOTLAB: patch 8. Seconds worker `w` would take to prefill `tokens`
    /// positions alone, in chunks of its `max_num_batched_tokens` (its step
    /// pricer: roofline, linear fit or AISim).
    pub fn prefill_estimate_s(&self, tokens: u32, w: WorkerId) -> Option<f64> {
        let &(pool, slot) = self.topology.slot_of.get(&w)?;
        let wk = self.topology.pools[pool].worker(slot);
        let chunk = wk.scheduler.config().max_num_batched_tokens.max(1);
        let mut r = Request::new("prefill-estimate".into(), 0, 0.0, tokens.max(1), 1);
        let mut t = 0.0;
        while r.num_computed_tokens < tokens {
            let n = chunk.min(tokens - r.num_computed_tokens);
            t += wk.compute_engine.calculate_iteration_time(&[&r], &[n]);
            r.num_computed_tokens += n;
        }
        Some(t)
    }

    /// SPOTLAB: patch 8. Seconds of one decode pass of worker `w` at its
    /// current decode batch (one context-1 sequence when it decodes
    /// nothing): one position each, or, when its pool speculates (patch 16),
    /// the verify of `gamma + 1` positions each plus the drafter, priced as
    /// a pass is. Divide by [`Self::expected_commits_per_pass`] for the
    /// time per committed token.
    pub fn decode_step_estimate_s(&self, w: WorkerId) -> Option<f64> {
        let &(pool, slot) = self.topology.slot_of.get(&w)?;
        let wk = self.topology.pools[pool].worker(slot);
        let mut batch: Vec<&Request> = wk
            .scheduler
            .running()
            .iter()
            .filter(|r| !r.is_prefill() && !r.is_finished())
            .collect();
        let mut probe = Request::new("decode-estimate".into(), 0, 0.0, 1, 2);
        probe.num_computed_tokens = 1;
        probe.num_output_tokens = 1;
        if batch.is_empty() {
            batch.push(&probe);
        }
        let ce = &wk.compute_engine;
        let Some(spec) = self.spec[pool].as_ref() else {
            let ones = vec![1; batch.len()];
            return Some(ce.calculate_iteration_time(&batch, &ones));
        };
        // Review M3: a speculating pass verifies `gamma + 1` positions.
        let width = spec.config().gamma + 1;
        let tokens = vec![width; batch.len()];
        let was_prefill = vec![false; batch.len()];
        let (mut t, calibrated, _, _) = Self::price_step(
            Some(spec),
            ce,
            &batch,
            &tokens,
            &was_prefill,
            self.time_correction,
            None,
        );
        if !calibrated && width > 1 {
            let drafts = vec![width - 1; batch.len()];
            t += spec.drafter_seconds(&drafts, ce.bf16_peak_flops(), ce.mem_bandwidth(), t);
        }
        Some(t)
    }

    /// SPOTLAB: patch 16 (spec). Expected tokens a decode request on worker
    /// `w` commits per pass: 1 without speculation, else `1 + a1 + a1·a2 +
    /// …` from its pool's acceptance (review M3).
    pub fn expected_commits_per_pass(&self, w: WorkerId) -> Option<f64> {
        let &(pool, _) = self.topology.slot_of.get(&w)?;
        Some(
            self.spec[pool]
                .as_ref()
                .map_or(1.0, super::SpecPlanner::expected_commits_per_pass),
        )
    }
}

/// SPOTLAB: patch 8. A request held by a worker ([`Engine::worker_requests`]).
#[derive(Debug, Clone, PartialEq)]
pub struct HeldRequest {
    pub id: String,
    /// Positions resident.
    pub context_tokens: u32,
    pub output_tokens: u32,
    pub max_output_tokens: u32,
    pub prompt_tokens: u32,
    // NOTE: `max_output_tokens` is IL's bound, which SpotLab sets to the
    // hidden *target* length: never expose it to a realizable policy
    // (spotlab `DriverCtx::worker_requests` shows `max_model_len − prompt`).
    /// The worker's scheduler `max_model_len` (the engine's cap on prompt +
    /// output), if set.
    pub max_model_len: Option<u32>,
    /// In the running set (else queued).
    pub running: bool,
    /// Its next pass is (re)prefill.
    pub prefill: bool,
    pub holds_kv: bool,
    /// A migration of it is in flight.
    pub migrating: bool,
}
