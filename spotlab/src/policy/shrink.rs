//! `pp_shrink_restart`: restart smaller on survivors (docs/design/pp.md §6.5), on the
//! replica-keyed contract.
//!
//! A stock-vLLM external-controller option compared with the `vllm_restart` baseline: when a
//! replica loses members, start a new engine at `P' < P` on the surviving members (weights
//! reload, KV is lost, the role serves mixed shapes for a while) and later restart it at the
//! planned `P` once replacements are booted. It is not SpotServe and is never labelled so.
//!
//! Decisions (pp.md §9 "Restart smaller on survivors"):
//! - **Replacements** are nonresident standbys owned by the replica (`launch_standby`), launched
//!   when its stop is reported (`on_replica_lost` / `on_replica_drained`), or at the member's
//!   notice with `replace_at = "notice"`. The narrower engine cannot absorb them, so they boot
//!   and wait, billed, until the restore.
//! - **Shrink or wait.** A stopped replica shrinks to its survivor count `S` when a
//!   prevalidated layout of width `S` exists and its replacements are not booted within
//!   `pp_shrink_grace_s` of the first evaluation of the outage (default 0: always shrink when
//!   feasible). Survivors are the occupants the controller sees available (alive, unnoticed)
//!   and booted; a noticed member counts as lost.
//! - **Fallback = in-place repair** ([`Repair`], the `drain` / `vllm_restart` rule). With no
//!   feasible narrower layout (and no replacements of its own) a replica is repaired in place:
//!   a full-size restart with launched slots. At the notice with `replace_at = "notice"`, a
//!   replica whose survivors fit no narrower layout hands the whole incident to the repair until
//!   it is back at the planned width. A role whose planned width is 1 (or that has no
//!   layouts) is always repaired in place: at `W = 1` this policy is `drain`.
//! - **Restore.** vLLM cannot resize an engine, so restoring means a second restart at `P` on
//!   the survivors plus the booted replacements (promoted standbys), through the same load and
//!   coordinated-init path. `pp_restore = "drain"` (default) drains the narrower execution and
//!   lets in-flight requests finish first; `"restart"` kills its workers at once (in-flight
//!   requests replay).
//!
//! Visibility: the policy acts on a stopped execution only once the driver has reported it
//! (`ReplicaLost.expected_repair` or `on_replica_drained`). `ControllerView` hides undetected
//! losses, so a member the policy sees alive is treated as alive.

use std::collections::{BTreeMap, BTreeSet};

use super::api::{
    Ctx, Cutover, ExecutionKey, InstanceId, LayoutId, LifecycleState, Plan, PlanScope,
    RecoveryPolicy, ReplicaId, ReplicaLost, ReplicaPlan, ReplicaState, ReplicaTarget, ReplicaView,
    Role, SlotOccupancy, SlotTarget, Time,
};
use super::repair::{
    accepted, available, booted, member_request, resubmit_lost, retry_time, victims, Repair,
};
use crate::policy::tags::TagAlloc;
use crate::policy::ReplaceAt;

/// How a narrower engine is replaced by the planned width.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PpRestore {
    /// Close routing and admission, finish in-flight work, then restart at `P`.
    #[default]
    Drain,
    /// Retire the narrower engine at once; its in-flight requests replay.
    Restart,
}

/// `pp_shrink_restart` parameters (`[policy]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShrinkParams {
    pub grace_s: f64,
    pub restore: PpRestore,
}

impl Default for ShrinkParams {
    fn default() -> Self {
        Self { grace_s: 0.0, restore: PpRestore::Drain }
    }
}

/// First timer tag of the embedded in-place repair; this policy's own tags count up from 1.
const REPAIR_TAGS: u64 = 1 << 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Timer {
    /// The replica's shrink grace period ends.
    Grace(ReplicaId),
    /// Retry the replica's refused standby launches.
    Retry(ReplicaId),
}

#[derive(Default)]
struct Track {
    /// Planned-layout slot of each member, kept through a shrink so the restore puts a
    /// survivor back on the stage whose checkpoint it may hold.
    home: BTreeMap<InstanceId, usize>,
    /// Replacement standbys this replica owns (available when launched).
    standbys: BTreeSet<InstanceId>,
    /// When the current outage may shrink (first evaluation + grace).
    shrink_at: Option<Time>,
    grace_armed: bool,
    retry_armed: bool,
    restoring: bool,
    /// The stopped execution the driver reported and this policy has not planned yet.
    stopped: Option<ExecutionKey>,
    /// This incident belongs to the in-place repair (a notice with no narrower layout fitting)
    /// until the replica is back at the planned width, so the repair's reservations and this
    /// policy's standbys never cover the same vacancies.
    baseline: bool,
}

pub struct ShrinkRestart {
    at: ReplaceAt,
    params: ShrinkParams,
    r: Repair,
    timers: TagAlloc<Timer>,
    tracks: BTreeMap<ReplicaId, Track>,
    owner: BTreeMap<InstanceId, ReplicaId>,
}

/// The role's planned layout and width, when it is wider than 1.
fn planned(ctx: &dyn Ctx, role: Role) -> Option<(LayoutId, usize)> {
    ctx.layouts(role).first().copied().filter(|&(_, w)| w > 1)
}

/// A prevalidated layout of width `n < width`.
fn narrower(ctx: &dyn Ctx, role: Role, n: usize, width: usize) -> Option<LayoutId> {
    (n > 0 && n < width)
        .then(|| ctx.layouts(role).into_iter().find(|&(_, w)| w == n).map(|(l, _)| l))
        .flatten()
}

fn role_of(ctx: &dyn Ctx, inst: InstanceId) -> Option<Role> {
    ctx.instance(inst).map(|v| v.slot.key_ns.role())
}

/// Occupied slots `(slot, instance)`: attached members and reservations.
fn occupants(view: &ReplicaView) -> Vec<(usize, InstanceId)> {
    view.slots
        .iter()
        .enumerate()
        .filter_map(|(slot, s)| match s {
            SlotOccupancy::Attached(m) => Some((slot, m.instance)),
            SlotOccupancy::PendingLaunch(id) => Some((slot, *id)),
            SlotOccupancy::Vacant => None,
        })
        .collect()
}

fn plan(view: &ReplicaView, layout: LayoutId, slots: Vec<SlotTarget>) -> Plan {
    Plan {
        role: view.role,
        scope: PlanScope::Single,
        cutover: Cutover::WhenStopped,
        replicas: vec![ReplicaPlan { target: ReplicaTarget::Existing(view.key), layout, slots }],
    }
}

impl ShrinkRestart {
    pub fn new(at: ReplaceAt, params: ShrinkParams) -> Self {
        ShrinkRestart {
            at,
            params,
            r: Repair::with_tag_base(at, REPAIR_TAGS),
            timers: TagAlloc::new(),
            tracks: BTreeMap::new(),
            owner: BTreeMap::new(),
        }
    }

    fn baseline(&self, replica: ReplicaId) -> bool {
        self.tracks.get(&replica).is_some_and(|t| t.baseline)
    }

    /// Launch owned standbys until `needed` are available (booted or booting).
    fn ensure_standbys(&mut self, ctx: &mut dyn Ctx, view: &ReplicaView, needed: usize) {
        let id = view.key.replica;
        let track = self.tracks.entry(id).or_default();
        track.standbys.retain(|&s| available(&*ctx, s));
        while track.standbys.len() < needed {
            let mut req = member_request(view);
            req.standby = true;
            match accepted(&ctx.launch_standby(req)) {
                Ok(s) => {
                    track.standbys.insert(s);
                    self.owner.insert(s, id);
                }
                Err(until) => {
                    if !track.retry_armed {
                        track.retry_armed = true;
                        let at = retry_time(ctx.now(), until);
                        self.timers.arm(ctx, at, Timer::Retry(id));
                    }
                    break;
                }
            }
        }
    }

    /// Owned replacements booted and waiting, unnoticed: standbys, and a promoted one a failed
    /// restore left reserved on the stopped replica (the driver keeps it there, booted).
    fn booted_standbys(&self, ctx: &dyn Ctx, replica: ReplicaId) -> Vec<InstanceId> {
        self.tracks.get(&replica).map_or_else(Vec::new, |t| {
            t.standbys
                .iter()
                .copied()
                .filter(|&s| {
                    ctx.instance(s).is_some_and(|v| {
                        v.notice_deadline.is_none()
                            && if v.standby { v.state == LifecycleState::Standby } else { booted(ctx, s) }
                    })
                })
                .collect()
        })
    }

    fn owned(&self, replica: ReplicaId, id: InstanceId) -> bool {
        self.tracks.get(&replica).is_some_and(|t| t.standbys.contains(&id))
    }

    /// Hands the stopped execution `key` to the in-place repair.
    fn delegate(&mut self, ctx: &mut dyn Ctx, key: ExecutionKey) {
        if let Some(t) = self.tracks.get_mut(&key.replica) {
            t.stopped = None;
            t.shrink_at = None;
            t.grace_armed = false;
        }
        self.timers.cancel_where(|t| *t == Timer::Grace(key.replica));
        self.r.repair(ctx, key);
    }

    fn submit(&mut self, ctx: &mut dyn Ctx, view: &ReplicaView, layout: LayoutId, slots: Vec<SlotTarget>) {
        if ctx.reconfigure(plan(view, layout, slots)).is_ok() {
            if let Some(t) = self.tracks.get_mut(&view.key.replica) {
                t.stopped = None;
            }
        }
    }

    /// Decide for a reported, unplanned stopped execution: restore, shrink, wait or repair. A
    /// serving narrower replica may restore.
    fn evaluate(&mut self, ctx: &mut dyn Ctx, replica: ReplicaId) {
        let Some(view) = ctx.replica(replica) else { return };
        let Some((full, width)) = planned(ctx, view.role) else { return };
        if view.state == ReplicaState::Serving {
            self.maybe_restore(ctx, replica);
            return;
        }
        let track = self.tracks.entry(replica).or_default();
        if view.state != ReplicaState::Orphaned || track.stopped != Some(view.key) {
            return;
        }
        let occupants = occupants(&view);
        track.restoring = false;
        if view.layout == full {
            for &(slot, id) in &occupants {
                track.home.insert(id, slot);
            }
        }
        if track.baseline {
            self.delegate(ctx, view.key);
            return;
        }
        // An owned replacement seated by a failed restore is a replacement, not a survivor.
        let mine = track.standbys.clone();
        let survivors: Vec<(usize, InstanceId)> =
            occupants.iter().copied().filter(|&(_, id)| !mine.contains(&id) && booted(&*ctx, id)).collect();
        // Reserved launches still booting (a repair's replacements).
        let booting =
            occupants.iter().any(|&(_, id)| !mine.contains(&id) && available(&*ctx, id) && !booted(&*ctx, id));
        let owns = !mine.is_empty();
        let shrink = narrower(ctx, view.role, survivors.len(), width).filter(|_| !booting);
        // At the planned width with no replacements of ours: shrink when a narrower layout
        // fits, else repair in place.
        if view.layout == full && (booting || !owns) {
            match shrink {
                Some(layout) => self.shrink_or_wait(ctx, &view, layout, width, survivors),
                None => self.delegate(ctx, view.key),
            }
            return;
        }
        let ready = self.booted_standbys(ctx, replica);
        if !booting && survivors.len() + ready.len() >= width {
            self.plan_full(ctx, &view, full, width, &survivors, &ready);
            return;
        }
        // Already shrunk once, or replacements already launched: shrink again when feasible,
        // else wait for the owned standbys to boot (their readiness re-evaluates).
        match shrink {
            Some(layout) => self.shrink_or_wait(ctx, &view, layout, width, survivors),
            None => self.ensure_standbys(ctx, &view, width.saturating_sub(survivors.len())),
        }
    }

    fn shrink_or_wait(
        &mut self,
        ctx: &mut dyn Ctx,
        view: &ReplicaView,
        layout: LayoutId,
        width: usize,
        mut survivors: Vec<(usize, InstanceId)>,
    ) {
        let replica = view.key.replica;
        self.ensure_standbys(ctx, view, width - survivors.len());
        let now = ctx.now();
        let track = self.tracks.get_mut(&replica).expect("tracked by ensure_standbys");
        let at = *track.shrink_at.get_or_insert(now + self.params.grace_s);
        if now < at {
            if !track.grace_armed {
                track.grace_armed = true;
                self.timers.arm(ctx, at, Timer::Grace(replica));
            }
            return;
        }
        track.shrink_at = None;
        // Stage order of the planned layout; the narrower engine re-splits the layers.
        survivors.sort_by_key(|&(slot, id)| (track.home.get(&id).copied().unwrap_or(slot), id));
        let slots = survivors.into_iter().map(|(_, id)| SlotTarget::Use(id)).collect();
        self.submit(ctx, view, layout, slots);
    }

    fn plan_full(
        &mut self,
        ctx: &mut dyn Ctx,
        view: &ReplicaView,
        full: LayoutId,
        width: usize,
        survivors: &[(usize, InstanceId)],
        ready: &[InstanceId],
    ) {
        let track = self.tracks.get_mut(&view.key.replica).expect("tracked by evaluate");
        track.shrink_at = None;
        let mut slots: Vec<Option<SlotTarget>> = vec![None; width];
        let mut rest = Vec::new();
        for &(slot, id) in survivors {
            // On the planned layout a survivor keeps its slot.
            let want = if view.layout == full { Some(slot) } else { track.home.get(&id).copied() };
            match want.filter(|&s| s < width && slots[s].is_none()) {
                Some(s) => slots[s] = Some(SlotTarget::Use(id)),
                None => rest.push(SlotTarget::Use(id)),
            }
        }
        // Standbys stay owned until the planned-width join (`on_replica_ready`): if this restore
        // fails before activation they return to the standby pool and the next evaluation must
        // still count them.
        // A replacement a failed restore left reserved keeps its slot; the others are promoted
        // (or reserved, when no longer standbys) into the vacant ones.
        let mut free = Vec::new();
        for &s in ready {
            let seat = view.slots.iter().position(|o| *o == SlotOccupancy::PendingLaunch(s));
            match seat.filter(|&i| i < width && slots[i].is_none()) {
                Some(i) => slots[i] = Some(SlotTarget::KeepReservation(s)),
                None if ctx.instance(s).is_some_and(|v| v.standby) => free.push(SlotTarget::PromoteStandby(s)),
                None => free.push(SlotTarget::Use(s)),
            }
        }
        let mut fill = rest.into_iter().chain(free);
        for slot in slots.iter_mut().filter(|s| s.is_none()) {
            *slot = fill.next();
        }
        let slots = slots.into_iter().map(|s| s.unwrap_or(SlotTarget::Vacant)).collect();
        self.submit(ctx, view, full, slots);
    }

    /// A narrower replica serving with enough booted replacements restarts at `P`.
    fn maybe_restore(&mut self, ctx: &mut dyn Ctx, replica: ReplicaId) {
        let Some(view) = ctx.replica(replica) else { return };
        let Some((full, width)) = planned(ctx, view.role) else { return };
        if view.state != ReplicaState::Serving || view.layout == full {
            return;
        }
        let ready = self.booted_standbys(ctx, replica).len();
        let Some(track) = self.tracks.get_mut(&replica) else { return };
        if track.restoring || view.members.len() + ready < width {
            return;
        }
        track.restoring = true;
        match self.params.restore {
            PpRestore::Drain => ctx.drain_replica(view.key),
            PpRestore::Restart => ctx.kill_workers(view.key),
        }
    }

    /// Tops the replica's owned standbys up to its deficit, unless it serves at full width or
    /// is waiting on a plan already issued.
    fn replenish(&mut self, ctx: &mut dyn Ctx, replica: ReplicaId) {
        let Some(view) = ctx.replica(replica) else { return };
        let Some((full, width)) = planned(ctx, view.role) else { return };
        let stopped = self.tracks.get(&replica).and_then(|t| t.stopped);
        let have = match view.state {
            ReplicaState::Serving if view.layout == full => return,
            ReplicaState::Serving => view.members.iter().filter(|m| available(&*ctx, m.instance)).count(),
            ReplicaState::Orphaned if stopped == Some(view.key) => occupants(&view)
                .iter()
                .filter(|&&(_, id)| available(&*ctx, id) && !self.owned(replica, id))
                .count(),
            // A planned execution: a member's loss stops it and comes back through
            // `on_replica_lost`.
            _ => return,
        };
        self.ensure_standbys(ctx, &view, width.saturating_sub(have));
    }

    /// An owned standby is going (noticed or lost): it no longer counts; replace it.
    fn lost_standby(&mut self, ctx: &mut dyn Ctx, inst: InstanceId) {
        let Some(replica) = self.owner.remove(&inst) else { return };
        if let Some(t) = self.tracks.get_mut(&replica) {
            t.standbys.remove(&inst);
        }
        self.replenish(ctx, replica);
    }

    /// The replica joined: release replacements once back at the planned width, else consider
    /// restoring.
    fn joined(&mut self, ctx: &mut dyn Ctx, key: ExecutionKey) {
        let replica = key.replica;
        let Some(view) = ctx.replica(replica) else { return };
        let Some((full, _)) = planned(ctx, view.role) else { return };
        let Some(track) = self.tracks.get_mut(&replica) else { return };
        track.restoring = false;
        track.shrink_at = None;
        track.stopped = None;
        track.grace_armed = false;
        self.timers.cancel_where(|t| *t == Timer::Grace(replica));
        if view.layout != full {
            self.maybe_restore(ctx, replica);
            return;
        }
        track.baseline = false;
        track.home = view.members.iter().enumerate().map(|(slot, m)| (m.instance, slot)).collect();
        for s in std::mem::take(&mut track.standbys) {
            self.owner.remove(&s);
            if !track.home.contains_key(&s) && available(&*ctx, s) {
                ctx.terminate(s);
            }
        }
    }
}

impl RecoveryPolicy for ShrinkRestart {
    fn name(&self) -> &'static str {
        "pp_shrink_restart"
    }

    fn on_member_notice(&mut self, ctx: &mut dyn Ctx, execution: Option<ExecutionKey>, inst: InstanceId, _deadline: Time) {
        let Some(role) = role_of(ctx, inst) else { return };
        let Some((full, width)) = planned(ctx, role) else {
            self.r.on_member_notice(ctx, execution, inst);
            return;
        };
        if self.owner.contains_key(&inst) {
            self.lost_standby(ctx, inst);
            return;
        }
        // The driver names the execution as the controller sees it (a member of one whose loss
        // is not detected yet: the masked pre-loss key). An unowned standby is in none: not this
        // policy's to replace at `W > 1`.
        let Some(key) = execution else { return };
        if self.at != ReplaceAt::Notice {
            return;
        }
        // The controller's view of the replica: before an earlier loss's detection it is the
        // masked pre-loss execution, whose key may trail the one the notice names.
        let Some(view) = ctx.replica(key.replica).filter(|v| v.key.generation <= key.generation) else { return };
        if self.baseline(key.replica) {
            self.r.on_member_notice(ctx, execution, inst);
            return;
        }
        let survivors = occupants(&view).iter().filter(|&&(_, id)| available(&*ctx, id)).count();
        let have = self.tracks.get(&key.replica).map_or(0, |t| t.standbys.len());
        let fits = narrower(ctx, role, survivors, width).is_some();
        if view.layout == full && have == 0 && !fits {
            // No narrower layout fits: the incident is the in-place repair's, to the end.
            self.tracks.entry(key.replica).or_default().baseline = true;
            self.r.on_member_notice(ctx, execution, inst);
            return;
        }
        // Pre-boot one owned standby per noticed member; the stopped replica then shrinks or
        // restores with them.
        self.ensure_standbys(ctx, &view, width.saturating_sub(survivors).max(have));
    }

    fn on_replica_lost(&mut self, ctx: &mut dyn Ctx, lost: &ReplicaLost) {
        resubmit_lost(ctx, lost);
        if planned(ctx, lost.role).is_none() {
            self.r.on_replica_lost(ctx, lost);
            return;
        }
        let Some(key) = lost.expected_repair else {
            // A standby-only loss: replace it if it was ours.
            for v in victims(lost) {
                self.lost_standby(ctx, v);
            }
            return;
        };
        // An owned standby lost as a member of a planned execution is that execution's loss.
        for v in victims(lost) {
            if let Some(replica) = self.owner.remove(&v) {
                if let Some(t) = self.tracks.get_mut(&replica) {
                    t.standbys.remove(&v);
                }
            }
        }
        if self.baseline(key.replica) {
            self.r.on_replica_lost(ctx, lost);
            return;
        }
        self.tracks.entry(key.replica).or_default().stopped = Some(key);
        self.evaluate(ctx, key.replica);
    }

    fn on_replica_ready(&mut self, ctx: &mut dyn Ctx, execution: Option<ExecutionKey>, standby: Option<InstanceId>) {
        if let Some(key) = execution {
            self.r.on_replica_ready(key);
            self.joined(ctx, key);
        }
        // A booted standby: a stopped owner may now restore, a narrower serving owner too.
        if let Some(replica) = standby.and_then(|s| self.owner.get(&s).copied()) {
            self.evaluate(ctx, replica);
        }
    }

    fn on_replica_drained(&mut self, ctx: &mut dyn Ctx, execution: ExecutionKey) {
        let Some(view) = ctx.replica(execution.replica) else { return };
        if planned(ctx, view.role).is_none() || self.baseline(execution.replica) {
            self.r.on_replica_drained(ctx, execution);
            return;
        }
        self.tracks.entry(execution.replica).or_default().stopped = Some(execution);
        self.evaluate(ctx, execution.replica);
    }

    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        if self.r.on_timer(ctx, tag) {
            return;
        }
        match self.timers.take(tag) {
            Some(Timer::Grace(replica)) => {
                if let Some(t) = self.tracks.get_mut(&replica) {
                    t.grace_armed = false;
                }
                self.evaluate(ctx, replica);
            }
            Some(Timer::Retry(replica)) => {
                if let Some(t) = self.tracks.get_mut(&replica) {
                    t.retry_armed = false;
                }
                self.replenish(ctx, replica);
                self.evaluate(ctx, replica);
            }
            None => {}
        }
    }
}
