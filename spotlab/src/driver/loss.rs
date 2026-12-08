//! One loss -> detection -> policy pipeline (convergence spec §1 item 6, §2(e), §3.1-§3.4).
//!
//! Pure bookkeeping, independent of `Driver`/`Inst`/runtime internals: the driver feeds it
//! physical settlements and invalidations and reads back what to tell the policy and when.
//!
//! * Every loss (physical settlement or retirement) gets one [`CauseId`]. A packed width-1
//!   `Inst` kill is one cause listing all `k` affected executions in `ReplicaId` order (§3.4).
//! * [`LossPipeline::pending`] keyed by `(OrdF64(detect_at), CauseId)` is the sole source of
//!   `C_DETECT` and of `tail_end` ([`LossPipeline::next_detect_at`], [`LossPipeline::last_detect_at`]).
//! * Kill-time failures are held per cause ([`HoldKey`]). `Ctx::resubmit` and
//!   `Ctx::drop_requests` silently skip a request held by any undetected cause
//!   ([`LossPipeline::held_by_other`]); a request held by two causes stays held until both
//!   are detected.
//! * A hidden cause (deferred: `detect_at > occurred_at`) masks its instances, replicas and
//!   role-epoch advance until `detect_at` (read by [`super::view::ControllerView`]), and holds
//!   any action outcome or migration report it caused (review B5) for delivery right after its
//!   `on_replica_lost`.
//! * At detection, [`LossPipeline::finish_detection`] builds each execution's replay list
//!   (§3.2): kill-time attempts still held for this cause, then window failures in arrival order.
//!
//! Replaces `detect.rs` (`DetectState`, `Deferred`, `defer_kill`, `detections_due`, `detect`,
//! `detect_has_hold`) and the loss half of `pp.rs` (`Losses`, `Detection`, `PpState::{holds,
//! detections, kill_notices, epoch_visible, detecting, next_detection}`, `pp_queue_detection`,
//! `pp_last_detection`, `pp_detection_pending`, `pp_kill_notices_due`, `pp_has_hold`, the hold
//! release in `pp_dispatch`), plus round 3's `ss_loss_visible_at` / `ss_stop_visible_at` /
//! `ss_break_visible_at` (per-cause visibility is now the masks plus `hidden_causes`).

use std::collections::{BTreeMap, BTreeSet};

use inference_lab::simulation::WorkerId;
use serde::Serialize;
use spotlab_core::{
    ActionId, ActionOutcome, LossCause, PhysicalLoss, RetirementKind, ExecutionKey, FailKind, InstanceId, LifecycleState, MigrationReport, ReplicaId,
    ReplicaState, RequestId, Role, RoleEpoch, SlotOccupancy, Time,
};

use super::OrdF64;

/// One loss event: a physical settlement (possibly several victims, e.g. a mixed-lead PP
/// replica or a packed `Inst`) or a retirement. Allocated in creation order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CauseId(pub u64);

/// One request attempt held by one undetected cause.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HoldKey {
    pub cause: CauseId,
    pub req_idx: usize,
    pub attempt: u32,
}

/// A request attempt lost with an execution.
#[derive(Clone, Debug, PartialEq)]
pub struct LostAttempt {
    pub req_idx: usize,
    pub id: RequestId,
    pub attempt: u32,
    pub worker: Option<WorkerId>,
    pub reason: FailKind,
    /// `t_k` for kill-time failures; `t_d` for window arrivals.
    pub failed_at: Time,
}

/// Pre-kill visible state of an instance, shown by `ControllerView` until `detect_at`.
#[derive(Clone, Debug, PartialEq)]
pub struct HiddenInstSnapshot {
    pub cause: CauseId,
    pub id: InstanceId,
    pub prev_state: LifecycleState,
    pub prev_noticed: Option<(Time, Time)>,
    pub prev_standby: bool,
    pub prev_draining_since: Option<Time>,
    pub detect_at: Time,
}

/// Pre-loss visible state of a replica execution, shown by `ControllerView` until `detect_at`.
/// `prev_state` is the real pre-loss state (review r1: not always `Serving`).
#[derive(Clone, Debug, PartialEq)]
pub struct HiddenReplicaSnapshot {
    pub cause: CauseId,
    pub key: ExecutionKey,
    pub prev_state: ReplicaState,
    pub prev_worker: Option<WorkerId>,
    pub prev_slots: Vec<SlotOccupancy>,
    /// Extension of the spec record: the replica's pre-loss `draining_since`.
    pub prev_draining_since: Option<Time>,
    pub prev_role_epoch: RoleEpoch,
    pub detect_at: Time,
}

/// A seat a hidden kill vacated without ending its execution (a staged replacement of a
/// serving replica, or a stopped replica's reserved member): `ControllerView` keeps showing it
/// as `PendingLaunch(instance)` until `detect_at`, in `key` and the replica's later executions
/// (until the slot is reserved anew).
#[derive(Clone, Debug, PartialEq)]
pub struct HiddenSeat {
    pub cause: CauseId,
    pub key: ExecutionKey,
    pub slot: usize,
    pub instance: InstanceId,
    pub detect_at: Time,
}

/// One execution invalidated by a cause.
#[derive(Clone, Debug, PartialEq)]
pub struct AffectedExecution {
    pub failed_key: ExecutionKey,
    pub successor_key: ExecutionKey,
    /// Killed via `kill_worker_deferred`: still routable until detection.
    pub dead_worker: Option<WorkerId>,
    /// Ordered as returned by `Engine::step` (rank, then running/waiting/hand-off order).
    pub kill_failures: Vec<LostAttempt>,
}

/// A cause waiting for its detection (`detect_at == occurred_at` for an immediate one).
#[derive(Clone, Debug, PartialEq)]
pub struct PendingDetection {
    pub cause: CauseId,
    pub role: Role,
    pub detect_at: Time,
    pub occurred_at: Time,
    /// Physical victims (empty for a retirement-only cause).
    pub victims: Vec<PhysicalLoss>,
    /// Extension of the spec record: the retirement kind of a retirement-only cause (makes
    /// `LossCause::Retirement` constructible at detection).
    pub retirement: Option<RetirementKind>,
    /// Affected executions in `ReplicaId` order (empty for an unassigned-standby loss).
    pub affected: Vec<AffectedExecution>,
    pub lead_zero: bool,
}

impl PendingDetection {
    /// Whether the controller does not know of this cause until `detect_at`.
    pub fn hidden(&self) -> bool {
        self.detect_at > self.occurred_at
    }
}

/// An action outcome or migration report caused by a hidden cause (review B5).
#[derive(Clone, Debug, PartialEq)]
pub enum HeldReport {
    Action(ActionId, ActionOutcome),
    Migration(MigrationReport),
}

/// `summary.detection` counters for one role (today's legacy counters, now per role and for
/// every width).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct RoleDetectStats {
    /// Causes deferred to detection (zero-lead physical losses with `detect_s > 0`).
    pub deferred_kills: u64,
    /// Requests the router sent to dead deferred workers (`Engine::finish_removal` counts).
    pub routed_to_dead: u64,
    /// Window failures reported at detection.
    pub failed_at_detect: u64,
}

impl RoleDetectStats {
    fn add(&mut self, o: &RoleDetectStats) {
        self.deferred_kills += o.deferred_kills;
        self.routed_to_dead += o.routed_to_dead;
        self.failed_at_detect += o.failed_at_detect;
    }
}

/// One execution's share of a detected cause: one `on_replica_lost`.
#[derive(Clone, Debug, PartialEq)]
pub struct DetectedExecution {
    pub failed_key: ExecutionKey,
    pub successor_key: ExecutionKey,
    pub dead_worker: Option<WorkerId>,
    /// Replay order (§3.2): kill-time attempts still held for this cause, then window failures.
    pub failures: Vec<LostAttempt>,
    /// How many leading entries of `failures` are kill-time failures (the rest arrived in the
    /// detection window).
    pub at_kill: usize,
}

/// What a detection delivers to the policy (Phase 1 -> Phase 5a).
#[derive(Clone, Debug, PartialEq)]
pub struct DetectedLoss {
    pub cause: CauseId,
    pub role: Role,
    pub occurred_at: Time,
    pub detect_at: Time,
    pub victims: Vec<PhysicalLoss>,
    pub retirement: Option<RetirementKind>,
    pub lead_zero: bool,
    /// One per affected execution, `ReplicaId` order; empty = standby-only loss
    /// (`ReplicaLost { failed_execution: None }`).
    pub executions: Vec<DetectedExecution>,
    /// Window failures on no affected dead worker (should not happen; kept, not dropped).
    pub unattributed: Vec<LostAttempt>,
    /// Attempts whose hold for this cause was released (still held by another cause or not).
    pub released_holds: Vec<(usize, u32)>,
    /// Held B5 reports filed under this cause, in issue order: deliver right after this
    /// cause's `on_replica_lost` callbacks.
    pub reports: Vec<HeldReport>,
}

impl DetectedLoss {
    /// `ReplicaLost::cause` for this loss: the physical victims, else the retirement kind.
    /// `head_lost` (a PP head member among the victims) is the runtime's to say.
    pub fn loss_cause(&self, head_lost: bool) -> Option<LossCause> {
        if !self.victims.is_empty() {
            Some(LossCause::PhysicalLoss { victims: self.victims.clone(), head_lost })
        } else {
            self.retirement.map(LossCause::Retirement)
        }
    }

    /// Kill-time failures reported at this detection (`summary`/event field `failed_at_kill`).
    pub fn failed_at_kill(&self) -> usize {
        self.executions.iter().map(|e| e.at_kill).sum()
    }
}

/// The mixed-lead rule (spec §7.8): a cause is deferred iff `detect_s > 0` and every victim
/// member had zero notice lead. Returns the detection delay. No victims (a retirement) =
/// immediate. Pass one flag per victim dying at this `t`: `kind == ProviderKill && zero lead`
/// (a `UserTerminate` victim is known to the controller, so it counts as `false`, as in
/// today's `pp_finish_losses`). Victims dying at different times are separate causes.
pub fn detect_delay(detect_s: f64, victim_lead_zero: impl IntoIterator<Item = bool>) -> f64 {
    let mut any = false;
    for z in victim_lead_zero {
        if !z {
            return 0.0;
        }
        any = true;
    }
    if any && detect_s > 0.0 {
        detect_s
    } else {
        0.0
    }
}

/// The loss pipeline (spec §2(e)). Collections keyed for deterministic order everywhere.
#[derive(Debug, Default)]
pub struct LossPipeline {
    next_cause: u64,
    /// Sole source of `C_DETECT` and `tail_end`.
    pub pending: BTreeMap<(OrdF64, CauseId), PendingDetection>,
    /// Per-cause holds, respected by both `Ctx::resubmit` and `Ctx::drop_requests`.
    pub holds: BTreeSet<HoldKey>,
    pub holds_by_req: BTreeMap<(usize, u32), BTreeSet<CauseId>>,
    /// Masks per object, oldest cause first. The spec keeps one snapshot per key; in practice
    /// an instance dies once and a replica execution fails once (a later cause hitting an
    /// already-invalidated execution attaches nothing, or adopts it), so these hold one entry.
    /// A `Vec` is kept so that a second mask on the same key can never overwrite the first:
    /// the view shows the oldest (the state before any hidden loss), and unmasking the older
    /// cause reveals exactly the later snapshot (the state between the two losses).
    pub hidden_insts: BTreeMap<InstanceId, Vec<HiddenInstSnapshot>>,
    pub hidden_replicas: BTreeMap<ReplicaId, Vec<HiddenReplicaSnapshot>>,
    /// Seats vacated by hidden kills, per replica (see [`HiddenSeat`]).
    pub hidden_seats: BTreeMap<ReplicaId, Vec<HiddenSeat>>,
    pub hidden_epochs: BTreeMap<Role, Vec<(CauseId, RoleEpoch)>>,
    /// Dead deferred workers of hidden causes (still routable, reported idle).
    pub hidden_workers: BTreeMap<WorkerId, CauseId>,
    /// Pending causes the controller cannot see yet.
    pub hidden_causes: BTreeSet<CauseId>,
    /// Action outcomes / migration reports held for a hidden cause (review B5), delivered at
    /// its `t_d` right after its `on_replica_lost`, in issue order. With several hidden causes
    /// a report is filed under the latest by `(detect_at, CauseId)`.
    pub held_reports: BTreeMap<CauseId, Vec<HeldReport>>,
    pub stats_by_role: BTreeMap<Role, RoleDetectStats>,
}

impl LossPipeline {
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocates the next cause id (creation order = same-time tie-break).
    pub fn new_cause(&mut self) -> CauseId {
        let c = CauseId(self.next_cause);
        self.next_cause += 1;
        c
    }

    /// Queues `det` for detection at `det.detect_at`. Sorts `affected` by `ReplicaId`, holds
    /// every kill-time failure under `det.cause`, records dead workers of a hidden cause, and
    /// counts a deferred cause. Masks are added separately (`mask_*`), from pre-kill state.
    pub fn enqueue(&mut self, mut det: PendingDetection) {
        debug_assert!(det.cause.0 < self.next_cause, "cause not allocated");
        debug_assert!(det.detect_at >= det.occurred_at);
        det.affected.sort_by_key(|a| a.failed_key.replica);
        let cause = det.cause;
        for a in &det.affected {
            for f in &a.kill_failures {
                self.hold(cause, f.req_idx, f.attempt);
            }
        }
        if det.hidden() {
            self.hidden_causes.insert(cause);
            for w in det.affected.iter().filter_map(|a| a.dead_worker) {
                self.hidden_workers.insert(w, cause);
            }
            self.stats_by_role.entry(det.role).or_default().deferred_kills += 1;
        }
        let prev = self.pending.insert((OrdF64(det.detect_at), cause), det);
        debug_assert!(prev.is_none(), "cause enqueued twice");
    }

    /// The earliest pending detection: the sole `C_DETECT` time.
    pub fn next_detect_at(&self) -> Option<Time> {
        self.pending.keys().next().map(|k| k.0 .0)
    }

    /// The latest pending detection: the run reaches it (`tail_end`), `max_tail` still caps.
    pub fn last_detect_at(&self) -> Option<Time> {
        self.pending.keys().next_back().map(|k| k.0 .0)
    }

    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Pops the next detection due at `t` in `(detect_at, CauseId)` order. One at a time,
    /// since handling one may enqueue an immediate cause at `t` that must still sort in.
    pub fn pop_due(&mut self, t: Time) -> Option<PendingDetection> {
        if self.next_detect_at()? <= t {
            self.pending.pop_first().map(|(_, d)| d)
        } else {
            None
        }
    }

    /// Whether `cause` is queued and not yet detected.
    pub fn is_pending(&self, cause: CauseId) -> bool {
        self.pending.keys().any(|k| k.1 == cause)
    }

    pub fn is_hidden(&self, cause: CauseId) -> bool {
        self.hidden_causes.contains(&cause)
    }

    /// The pending detection of `cause`, if any.
    pub fn pending_of(&self, cause: CauseId) -> Option<&PendingDetection> {
        self.pending.iter().find(|(k, _)| k.1 == cause).map(|(_, d)| d)
    }

    /// The pending cause that invalidated `key`, if any (an execution fails at most once).
    pub fn cause_of_execution(&self, key: ExecutionKey) -> Option<CauseId> {
        self.pending
            .values()
            .find(|d| d.affected.iter().any(|a| a.failed_key == key))
            .map(|d| d.cause)
    }

    // ---- holds ----

    /// Holds attempt `(req_idx, attempt)` for `cause`.
    pub fn hold(&mut self, cause: CauseId, req_idx: usize, attempt: u32) {
        self.holds.insert(HoldKey { cause, req_idx, attempt });
        self.holds_by_req.entry((req_idx, attempt)).or_default().insert(cause);
    }

    /// Releases every hold of `cause`; returns the released attempts in `(req_idx, attempt)`
    /// order.
    pub fn release_holds(&mut self, cause: CauseId) -> Vec<(usize, u32)> {
        let lo = HoldKey { cause, req_idx: 0, attempt: 0 };
        let hi = HoldKey { cause, req_idx: usize::MAX, attempt: u32::MAX };
        let keys: Vec<HoldKey> = self.holds.range(lo..=hi).copied().collect();
        let mut out = Vec::with_capacity(keys.len());
        for k in keys {
            self.holds.remove(&k);
            let r = (k.req_idx, k.attempt);
            if let Some(s) = self.holds_by_req.get_mut(&r) {
                s.remove(&cause);
                if s.is_empty() {
                    self.holds_by_req.remove(&r);
                }
            }
            out.push(r);
        }
        out
    }

    /// Drops every hold on an attempt that became final while held (timed out, abandoned):
    /// it is no longer anyone's to replay, so it is omitted from replay lists.
    pub fn forget_attempt(&mut self, req_idx: usize, attempt: u32) {
        if let Some(causes) = self.holds_by_req.remove(&(req_idx, attempt)) {
            for cause in causes {
                self.holds.remove(&HoldKey { cause, req_idx, attempt });
            }
        }
    }

    /// Whether the attempt is held by any cause other than `except`: `resubmit` and
    /// `drop_requests` silently skip such a request.
    pub fn held_by_other(&self, req_idx: usize, attempt: u32, except: Option<CauseId>) -> bool {
        self.holds_by_req
            .get(&(req_idx, attempt))
            .is_some_and(|s| s.iter().any(|c| Some(*c) != except))
    }

    /// Whether `cause` holds the attempt.
    pub fn holds_for(&self, cause: CauseId, req_idx: usize, attempt: u32) -> bool {
        self.holds.contains(&HoldKey { cause, req_idx, attempt })
    }

    // ---- masks ----

    /// Masks an instance for `snap.cause` until its detection.
    pub fn mask_instance(&mut self, snap: HiddenInstSnapshot) {
        push_sorted(self.hidden_insts.entry(snap.id).or_default(), snap, |s| s.cause);
    }

    /// Masks a replica execution for `snap.cause` until its detection.
    pub fn mask_replica(&mut self, snap: HiddenReplicaSnapshot) {
        push_sorted(self.hidden_replicas.entry(snap.key.replica).or_default(), snap, |s| s.cause);
    }

    /// Masks a seat vacated by `seat.cause` until its detection.
    pub fn mask_seat(&mut self, seat: HiddenSeat) {
        push_sorted(self.hidden_seats.entry(seat.key.replica).or_default(), seat, |s| s.cause);
    }

    /// Drops the masks of `replica`'s seat `slot` (a plan reserved it anew).
    pub fn unmask_seat(&mut self, replica: ReplicaId, slot: usize) {
        if let Some(v) = self.hidden_seats.get_mut(&replica) {
            v.retain(|s| s.slot != slot);
            if v.is_empty() {
                self.hidden_seats.remove(&replica);
            }
        }
    }

    /// Masks a role-epoch advance by `cause`: `prev` is the epoch before the advance.
    pub fn mask_epoch(&mut self, role: Role, cause: CauseId, prev: RoleEpoch) {
        push_sorted(self.hidden_epochs.entry(role).or_default(), (cause, prev), |s| s.0);
    }

    /// Removes every mask of `cause`.
    pub fn unmask(&mut self, cause: CauseId) {
        self.hidden_insts.retain(|_, v| {
            v.retain(|s| s.cause != cause);
            !v.is_empty()
        });
        self.hidden_replicas.retain(|_, v| {
            v.retain(|s| s.cause != cause);
            !v.is_empty()
        });
        self.hidden_seats.retain(|_, v| {
            v.retain(|s| s.cause != cause);
            !v.is_empty()
        });
        self.hidden_epochs.retain(|_, v| {
            v.retain(|s| s.0 != cause);
            !v.is_empty()
        });
        self.hidden_workers.retain(|_, c| *c != cause);
        self.hidden_causes.remove(&cause);
    }

    // ---- held reports (review B5) ----

    /// Holds an action outcome or migration report whose causes include hidden ones, under the
    /// latest of them (`(detect_at, CauseId)` order). Returns it back if none of `causes` is
    /// hidden: deliver it now.
    pub fn hold_report(
        &mut self,
        causes: impl IntoIterator<Item = CauseId>,
        r: HeldReport,
    ) -> Option<HeldReport> {
        let causes: BTreeSet<CauseId> =
            causes.into_iter().filter(|c| self.hidden_causes.contains(c)).collect();
        let latest = self
            .pending
            .keys()
            .rev()
            .find(|k| causes.contains(&k.1))
            .map(|k| k.1);
        match latest {
            Some(c) => {
                self.held_reports.entry(c).or_default().push(r);
                None
            }
            None => Some(r),
        }
    }

    /// Number of reports currently held.
    pub fn held_report_count(&self) -> usize {
        self.held_reports.values().map(Vec::len).sum()
    }

    // ---- mixed-lead at different times (spec §3.1) ----

    /// A later cause `into` hits execution `key` that an earlier, still-pending cause already
    /// invalidated: `into` adopts its `AffectedExecution` (kill failures and holds re-keyed to
    /// `into`) so the execution is reported once, by `into`. The earlier cause drops its
    /// replica mask for `key` (and its epoch mask once it has no execution left) and keeps
    /// only its instance masks. Returns `None` if no other pending cause owns `key`.
    pub fn adopt_execution(&mut self, key: ExecutionKey, into: CauseId) -> Option<AffectedExecution> {
        let pk = *self
            .pending
            .iter()
            .find(|(k, d)| k.1 != into && d.affected.iter().any(|a| a.failed_key == key))?
            .0;
        let from = pk.1;
        let d = self.pending.get_mut(&pk).unwrap();
        let at = d.affected.iter().position(|a| a.failed_key == key).unwrap();
        let a = d.affected.remove(at);
        let (role, none_left) = (d.role, d.affected.is_empty());
        for f in &a.kill_failures {
            let r = (f.req_idx, f.attempt);
            if self.holds.remove(&HoldKey { cause: from, req_idx: r.0, attempt: r.1 }) {
                if let Some(s) = self.holds_by_req.get_mut(&r) {
                    s.remove(&from);
                }
                self.hold(into, r.0, r.1);
            }
        }
        if let Some(w) = a.dead_worker {
            if self.hidden_workers.get(&w) == Some(&from) {
                self.hidden_workers.remove(&w);
            }
        }
        // The execution's role-epoch advance becomes known with it: drop the earlier cause's
        // epoch mask recorded for this execution (matched by its snapshot's pre-advance epoch;
        // a packed cause masks one advance per serving execution). Without a snapshot, drop the
        // cause's epoch masks once it has no execution left.
        let mut prev_epoch = None;
        if let Some(v) = self.hidden_replicas.get_mut(&key.replica) {
            if let Some(at) = v.iter().position(|s| s.cause == from && s.key == key) {
                prev_epoch = Some(v.remove(at).prev_role_epoch);
            }
            if v.is_empty() {
                self.hidden_replicas.remove(&key.replica);
            }
        }
        if let Some(v) = self.hidden_epochs.get_mut(&role) {
            match prev_epoch {
                Some(e) => {
                    if let Some(at) = v.iter().position(|s| *s == (from, e)) {
                        v.remove(at);
                    }
                }
                None if none_left => v.retain(|s| s.0 != from),
                None => {}
            }
            if v.is_empty() {
                self.hidden_epochs.remove(&role);
            }
        }
        Some(a)
    }

    // ---- detection ----

    /// Phase 1 for one popped detection, after the driver ran `Engine::finish_removal` on its
    /// dead workers. `window` = failures that call reported, in arrival order (attributed to an
    /// execution by `LostAttempt::worker`); `routed_to_dead` = its routed count;
    /// `still_failed(req_idx, attempt)` = the buffer still has that attempt `HeldFailed`.
    ///
    /// Builds the per-execution replay lists (§3.2), releases this cause's holds, clears its
    /// masks, takes the B5 reports held under it, and updates the role's counters.
    pub fn finish_detection(
        &mut self,
        det: PendingDetection,
        window: Vec<LostAttempt>,
        routed_to_dead: u64,
        still_failed: impl Fn(usize, u32) -> bool,
    ) -> DetectedLoss {
        let cause = det.cause;
        // Window failures exist only on dead deferred workers (a hidden cause's, or one an
        // immediate cause adopted), so count whenever there are any.
        if routed_to_dead > 0 || !window.is_empty() {
            let s = self.stats_by_role.entry(det.role).or_default();
            s.routed_to_dead += routed_to_dead;
            s.failed_at_detect += window.len() as u64;
        }
        let mut executions: Vec<DetectedExecution> = det
            .affected
            .into_iter()
            .map(|a| {
                let failures: Vec<LostAttempt> = a
                    .kill_failures
                    .into_iter()
                    .filter(|f| {
                        self.holds_for(cause, f.req_idx, f.attempt)
                            && still_failed(f.req_idx, f.attempt)
                    })
                    .collect();
                DetectedExecution {
                    failed_key: a.failed_key,
                    successor_key: a.successor_key,
                    dead_worker: a.dead_worker,
                    at_kill: failures.len(),
                    failures,
                }
            })
            .collect();
        let mut unattributed = Vec::new();
        for f in window {
            match executions
                .iter_mut()
                .find(|e| e.dead_worker.is_some() && e.dead_worker == f.worker)
            {
                Some(e) => e.failures.push(f),
                None => unattributed.push(f),
            }
        }
        let released_holds = self.release_holds(cause);
        self.unmask(cause);
        let reports = self.held_reports.remove(&cause).unwrap_or_default();
        DetectedLoss {
            cause,
            role: det.role,
            occurred_at: det.occurred_at,
            detect_at: det.detect_at,
            victims: det.victims,
            retirement: det.retirement,
            lead_zero: det.lead_zero,
            executions,
            unattributed,
            released_holds,
            reports,
        }
    }

    /// `summary.detection` counters of `role`.
    pub fn stats(&self, role: Role) -> RoleDetectStats {
        self.stats_by_role.get(&role).copied().unwrap_or_default()
    }

    /// Counters summed over roles (today's run-wide `summary.detection` fields).
    pub fn stats_total(&self) -> RoleDetectStats {
        let mut t = RoleDetectStats::default();
        for s in self.stats_by_role.values() {
            t.add(s);
        }
        t
    }
}

/// Inserts `x` keeping `v` sorted by `key` (stable for equal keys).
fn push_sorted<T, K: Ord>(v: &mut Vec<T>, x: T, key: impl Fn(&T) -> K) {
    let k = key(&x);
    let at = v.partition_point(|y| key(y) <= k);
    v.insert(at, x);
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use spotlab_core::PhysicalLossKind;

    pub(crate) fn key(r: usize, g: u64) -> ExecutionKey {
        ExecutionKey { replica: ReplicaId(r), generation: g }
    }

    pub(crate) fn lost(req_idx: usize, attempt: u32, w: Option<u32>, at: Time) -> LostAttempt {
        LostAttempt {
            req_idx,
            id: RequestId(format!("r{req_idx}")),
            attempt,
            worker: w.map(WorkerId),
            reason: FailKind::WorkerKilled,
            failed_at: at,
        }
    }

    pub(crate) fn victim(i: u64) -> PhysicalLoss {
        PhysicalLoss { instance: InstanceId(i), event: None, kind: PhysicalLossKind::ProviderKill }
    }

    pub(crate) fn affected(r: usize, w: Option<u32>, kills: Vec<LostAttempt>) -> AffectedExecution {
        AffectedExecution {
            failed_key: key(r, 0),
            successor_key: key(r, 1),
            dead_worker: w.map(WorkerId),
            kill_failures: kills,
        }
    }

    pub(crate) fn det(
        cause: CauseId,
        t: Time,
        detect_s: f64,
        victims: Vec<PhysicalLoss>,
        affected: Vec<AffectedExecution>,
    ) -> PendingDetection {
        PendingDetection {
            cause,
            role: Role::Aggregated,
            detect_at: t + detect_s,
            occurred_at: t,
            lead_zero: detect_s > 0.0,
            victims,
            retirement: None,
            affected,
        }
    }

    fn all(_: usize, _: u32) -> bool {
        true
    }

    #[test]
    fn tie_two_detections_same_t() {
        let mut p = LossPipeline::new();
        let (c0, c1, c2) = (p.new_cause(), p.new_cause(), p.new_cause());
        // Enqueue out of order; c2 is earlier in time.
        p.enqueue(det(c1, 0.0, 5.0, vec![victim(2)], vec![]));
        p.enqueue(det(c0, 0.0, 5.0, vec![victim(1)], vec![]));
        p.enqueue(det(c2, 1.0, 3.0, vec![victim(3)], vec![]));
        assert_eq!(p.next_detect_at(), Some(4.0));
        assert_eq!(p.last_detect_at(), Some(5.0));
        assert!(p.pop_due(3.9).is_none());
        let order: Vec<CauseId> = std::iter::from_fn(|| p.pop_due(5.0)).map(|d| d.cause).collect();
        assert_eq!(order, vec![c2, c0, c1]);
        assert_eq!(p.next_detect_at(), None);
        assert_eq!(p.stats(Role::Aggregated).deferred_kills, 3);
    }

    #[test]
    fn immediate_enqueued_during_detection_sorts_in() {
        let mut p = LossPipeline::new();
        let c0 = p.new_cause();
        p.enqueue(det(c0, 0.0, 5.0, vec![victim(1)], vec![]));
        let d = p.pop_due(5.0).unwrap();
        let c1 = p.new_cause();
        p.enqueue(det(c1, 5.0, 0.0, vec![victim(2)], vec![]));
        p.finish_detection(d, vec![], 0, all);
        assert_eq!(p.pop_due(5.0).unwrap().cause, c1);
    }

    #[test]
    fn mixed_lead_same_t_is_immediate() {
        assert_eq!(detect_delay(5.0, [true, true]), 5.0);
        assert_eq!(detect_delay(5.0, [true, false, true]), 0.0);
        assert_eq!(detect_delay(0.0, [true]), 0.0);
        assert_eq!(detect_delay(5.0, std::iter::empty()), 0.0);
        let mut p = LossPipeline::new();
        let c = p.new_cause();
        let d = PendingDetection {
            lead_zero: false,
            ..det(c, 2.0, detect_delay(5.0, [true, false]), vec![victim(1), victim(2)], vec![])
        };
        assert!(!d.hidden());
        p.enqueue(d);
        assert!(!p.is_hidden(c));
        assert_eq!(p.pop_due(2.0).unwrap().cause, c);
        assert_eq!(p.stats(Role::Aggregated).deferred_kills, 0);
    }

    #[test]
    fn per_cause_holds_two_causes_resubmit_drop_skip() {
        let mut p = LossPipeline::new();
        let (c0, c1) = (p.new_cause(), p.new_cause());
        p.enqueue(det(c0, 0.0, 5.0, vec![victim(1)], vec![affected(0, Some(10), vec![lost(7, 1, Some(10), 0.0)])]));
        // A second cause holds the same attempt (e.g. a request mid-hand-off on both).
        p.enqueue(det(c1, 1.0, 5.0, vec![victim(2)], vec![affected(1, Some(11), vec![lost(7, 1, Some(11), 1.0)])]));
        p.hold(c1, 8, 0);
        assert!(p.held_by_other(7, 1, None));
        assert!(p.held_by_other(7, 1, Some(c0)));
        assert!(!p.held_by_other(8, 0, Some(c1)));
        assert!(!p.held_by_other(9, 0, None));
        let d0 = p.pop_due(5.0).unwrap();
        let out = p.finish_detection(d0, vec![], 0, all);
        assert_eq!(out.released_holds, vec![(7, 1)]);
        assert_eq!(out.executions[0].failures.len(), 1);
        // Still held by c1: resubmit/drop skip it silently.
        assert!(p.held_by_other(7, 1, None));
        let d1 = p.pop_due(6.0).unwrap();
        let out = p.finish_detection(d1, vec![], 0, all);
        assert_eq!(out.released_holds, vec![(7, 1), (8, 0)]);
        assert!(!p.held_by_other(7, 1, None));
        assert!(p.holds.is_empty() && p.holds_by_req.is_empty());
    }

    #[test]
    fn replay_order_kill_then_window() {
        let mut p = LossPipeline::new();
        let c = p.new_cause();
        // Kill-time order as Engine::step returned it (not index order).
        let kills = vec![lost(5, 0, Some(3), 0.0), lost(2, 1, Some(3), 0.0), lost(9, 0, Some(3), 0.0)];
        p.enqueue(det(c, 0.0, 4.0, vec![victim(1)], vec![affected(0, Some(3), kills)]));
        let d = p.pop_due(4.0).unwrap();
        let window = vec![lost(11, 0, Some(3), 4.0), lost(10, 0, Some(3), 4.0)];
        let out = p.finish_detection(d, window, 2, all);
        let order: Vec<usize> = out.executions[0].failures.iter().map(|f| f.req_idx).collect();
        assert_eq!(order, vec![5, 2, 9, 11, 10]);
        let s = p.stats(Role::Aggregated);
        assert_eq!((s.deferred_kills, s.routed_to_dead, s.failed_at_detect), (1, 2, 2));
        assert_eq!(p.stats_total(), s);
    }

    #[test]
    fn timeout_while_held_omitted_at_detection() {
        let mut p = LossPipeline::new();
        let c = p.new_cause();
        let kills = vec![lost(1, 0, Some(3), 0.0), lost(2, 0, Some(3), 0.0), lost(3, 0, Some(3), 0.0)];
        p.enqueue(det(c, 0.0, 4.0, vec![victim(1)], vec![affected(0, Some(3), kills)]));
        // Request 1 times out while held: the driver forgets its hold.
        p.forget_attempt(1, 0);
        assert!(!p.held_by_other(1, 0, None));
        let d = p.pop_due(4.0).unwrap();
        // Request 3 was finalized another way (buffer no longer HeldFailed).
        let out = p.finish_detection(d, vec![], 0, |i, _| i != 3);
        let order: Vec<usize> = out.executions[0].failures.iter().map(|f| f.req_idx).collect();
        assert_eq!(order, vec![2]);
    }

    #[test]
    fn standby_only_loss_reports_no_execution() {
        let mut p = LossPipeline::new();
        let c = p.new_cause();
        p.enqueue(det(c, 0.0, 4.0, vec![victim(9)], vec![]));
        p.mask_instance(HiddenInstSnapshot {
            cause: c,
            id: InstanceId(9),
            prev_state: LifecycleState::Standby,
            prev_noticed: None,
            prev_standby: true,
            prev_draining_since: None,
            detect_at: 4.0,
        });
        assert!(p.is_hidden(c));
        let d = p.pop_due(4.0).unwrap();
        let out = p.finish_detection(d, vec![], 0, all);
        assert!(out.executions.is_empty());
        assert_eq!(out.victims, vec![victim(9)]);
        assert!(p.hidden_insts.is_empty() && p.hidden_causes.is_empty());
    }

    #[test]
    fn packed_w1_one_cause_k_executions() {
        let mut p = LossPipeline::new();
        let c = p.new_cause();
        let aff = vec![
            affected(4, Some(14), vec![lost(3, 0, Some(14), 0.0)]),
            affected(2, Some(12), vec![lost(1, 0, Some(12), 0.0)]),
            affected(3, Some(13), vec![]),
        ];
        p.enqueue(det(c, 0.0, 2.0, vec![victim(1)], aff));
        let pend = p.pending_of(c).unwrap();
        let order: Vec<usize> = pend.affected.iter().map(|a| a.failed_key.replica.0).collect();
        assert_eq!(order, vec![2, 3, 4]);
        assert_eq!(p.cause_of_execution(key(3, 0)), Some(c));
        assert_eq!(p.hidden_workers.len(), 3);
        let d = p.pop_due(2.0).unwrap();
        let out = p.finish_detection(d, vec![lost(8, 0, Some(13), 2.0)], 1, all);
        let per: Vec<(usize, Vec<usize>)> = out
            .executions
            .iter()
            .map(|e| (e.failed_key.replica.0, e.failures.iter().map(|f| f.req_idx).collect()))
            .collect();
        assert_eq!(per, vec![(2, vec![1]), (3, vec![8]), (4, vec![3])]);
        assert!(out.unattributed.is_empty());
        assert!(p.hidden_workers.is_empty());
    }

    #[test]
    fn b5_held_reports_released_at_detection_in_issue_order() {
        use spotlab_core::{ActionError, ActionId, ActionOutcome};
        let mut p = LossPipeline::new();
        let (c0, c1) = (p.new_cause(), p.new_cause());
        p.enqueue(det(c0, 0.0, 5.0, vec![victim(1)], vec![]));
        p.enqueue(det(c1, 0.0, 8.0, vec![victim(2)], vec![]));
        let rej = |n| HeldReport::Action(ActionId(n), ActionOutcome::Rejected(ActionError::Conflict));
        // A known cause: delivered now.
        let c2 = p.new_cause();
        assert_eq!(p.hold_report([c2], rej(0)), Some(rej(0)));
        assert_eq!(p.hold_report([c0], rej(1)), None);
        assert_eq!(p.hold_report([c0, c1], rej(2)), None);
        assert_eq!(p.hold_report([c1], rej(3)), None);
        assert_eq!(p.held_report_count(), 3);
        let d = p.pop_due(5.0).unwrap();
        assert_eq!(p.finish_detection(d, vec![], 0, all).reports, vec![rej(1)]);
        let d = p.pop_due(8.0).unwrap();
        assert_eq!(p.finish_detection(d, vec![], 0, all).reports, vec![rej(2), rej(3)]);
        assert_eq!(p.held_report_count(), 0);
    }

    #[test]
    fn replica_masks_stack_oldest_first() {
        let mut p = LossPipeline::new();
        let (c0, c1) = (p.new_cause(), p.new_cause());
        let snap = |cause, g, epoch| HiddenReplicaSnapshot {
            cause,
            key: key(0, g),
            prev_state: ReplicaState::Serving,
            prev_worker: Some(WorkerId(1)),
            prev_slots: vec![],
            prev_draining_since: None,
            prev_role_epoch: RoleEpoch(epoch),
            detect_at: 9.0,
        };
        p.mask_replica(snap(c1, 1, 1));
        p.mask_replica(snap(c0, 0, 0));
        assert_eq!(p.hidden_replicas[&ReplicaId(0)][0].cause, c0);
        p.unmask(c0);
        assert_eq!(p.hidden_replicas[&ReplicaId(0)][0].key, key(0, 1));
        p.unmask(c1);
        assert!(p.hidden_replicas.is_empty());
    }
}
