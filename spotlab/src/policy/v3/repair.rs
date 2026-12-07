//! In-place replica repair, shared by `drain`, `replay` and the migration policies: a replica
//! that lost a member gets a replacement for that member and restarts once every slot is
//! filled. Width 1 is the one-slot case; `vllm_restart` is this rule under its old name.
//!
//! * The replacement is requested when the member is lost, or at its notice with
//!   [`ReplaceAt::Notice`] (it then boots during the lead and the replica cuts over when the
//!   old execution stops).
//! * A packed instance hosts several width-1 replicas. They are told about its notice and its
//!   loss one by one, and share one replacement: the first replica launches it, the others
//!   keep a reservation on it.
//! * A refused launch leaves its slot vacant; the driver retries it. Packed neighbours wait for
//!   that retry (they stay orphaned) and then keep a reservation on its replacement.
//! * Only an orphaned execution (lost, awaiting repair; `docs/design/pp.md` §6.2) is repaired.
//! * A lost standby is replaced like for like.

use std::collections::{BTreeMap, BTreeSet};

use super::api::{
    Ctx, Cutover, ExecutionKey, InstanceId, InstanceView, LaunchOutcome, LaunchPurpose,
    LaunchRequest, LifecycleState, LossCause, Plan, PlanScope, ReplicaId, ReplicaLost, ReplicaPlan,
    ReplicaState, ReplicaTarget, ReplicaView, SlotOccupancy, SlotTarget, Time,
};
use crate::policy::tags::TagAlloc;
use crate::policy::ReplaceAt;

/// Retry delay when an availability answer carries no future `until`.
pub(crate) const RETRY_S: f64 = 60.0;

pub(crate) fn retry_time(now: Time, until: Time) -> Time {
    if until.is_finite() && until > now {
        until
    } else {
        now + RETRY_S
    }
}

/// The launched instance, or the refusal's `until`.
pub(crate) fn accepted(outcome: &LaunchOutcome) -> Result<InstanceId, Time> {
    match *outcome {
        LaunchOutcome::Launched(id) | LaunchOutcome::Scheduled { id, .. } => Ok(id),
        LaunchOutcome::Unavailable { until } => Err(until),
    }
}

/// Resubmits every request of a loss now (what the trait's default `on_replica_lost` does).
pub(crate) fn resubmit_lost(ctx: &mut dyn Ctx, lost: &ReplicaLost) {
    let ids: Vec<_> = lost.failures.iter().map(|f| f.id.clone()).collect();
    if !ids.is_empty() {
        let now = ctx.now();
        ctx.resubmit(&ids, now);
    }
}

/// The physical victims of a loss (none for a retirement).
pub(crate) fn victims(lost: &ReplicaLost) -> Vec<InstanceId> {
    match &lost.cause {
        LossCause::PhysicalLoss { victims, .. } => victims.iter().map(|v| v.instance).collect(),
        LossCause::Retirement(_) => Vec::new(),
    }
}

/// Alive and not under notice.
pub(crate) fn available(ctx: &dyn Ctx, id: InstanceId) -> bool {
    ctx.instance(id).is_some_and(|v| {
        v.notice_deadline.is_none()
            && !matches!(v.state, LifecycleState::Stopped | LifecycleState::Ended)
    })
}

/// Available and past boot (pending and booting instances cannot serve yet).
pub(crate) fn booted(ctx: &dyn Ctx, id: InstanceId) -> bool {
    available(ctx, id)
        && ctx
            .instance(id)
            .is_some_and(|v| !matches!(v.state, LifecycleState::Pending | LifecycleState::Booting))
}

/// Alive, under notice.
pub(crate) fn noticed_alive(ctx: &dyn Ctx, id: InstanceId) -> bool {
    ctx.instance(id).is_some_and(|v| {
        v.notice_deadline.is_some()
            && !matches!(v.state, LifecycleState::Stopped | LifecycleState::Ended)
    })
}

/// Request for a replacement of instance `v` (same role, type and market).
pub(crate) fn replacement_of(v: &InstanceView, standby: bool, weights_resident: bool) -> LaunchRequest {
    LaunchRequest {
        role: v.slot.key_ns.role(),
        instance_type: v.slot.pool.instance_type.clone(),
        market: v.market,
        standby,
        weights_resident,
        purpose: if standby { LaunchPurpose::Standby } else { LaunchPurpose::Replacement },
    }
}

/// Request for a new member of replica `view`.
pub(crate) fn member_request(view: &ReplicaView) -> LaunchRequest {
    LaunchRequest {
        role: view.role,
        instance_type: view.instance_type.clone(),
        market: view.market,
        standby: false,
        weights_resident: false,
        purpose: LaunchPurpose::Replacement,
    }
}

/// A single-replica, cut-over-when-stopped plan for the execution `view` shows.
pub(crate) fn single_plan(view: &ReplicaView, slots: Vec<SlotTarget>) -> Plan {
    Plan {
        role: view.role,
        scope: PlanScope::Single,
        cutover: Cutover::WhenStopped,
        replicas: vec![ReplicaPlan {
            target: ReplicaTarget::Existing(view.key),
            layout: view.layout,
            slots,
        }],
    }
}

enum Sibling {
    Occupant(InstanceId),
    Waiting,
    None,
}

enum Retry {
    Replica(ReplicaId),
    Standby(LaunchRequest),
}

pub(crate) struct Repair {
    at: ReplaceAt,
    timers: TagAlloc<Retry>,
    /// The instance a width-1 replica last sat on (the key under which packed replicas share
    /// a replacement).
    seat: BTreeMap<ReplicaId, InstanceId>,
    /// Replacement launched for a lost or noticed instance.
    successor: BTreeMap<InstanceId, InstanceId>,
    /// Lost instances whose replacement was refused: no replica asks again before this time.
    refused: BTreeMap<InstanceId, Time>,
    /// Replicas with a retry timer armed.
    retrying: BTreeSet<ReplicaId>,
    /// Executions already planned at their notice.
    prebooted: BTreeSet<ExecutionKey>,
    /// Standbys already replaced at their notice.
    replaced_standbys: BTreeSet<InstanceId>,
    /// Members of each replica noticed so far. Under [`ReplaceAt::Kill`] a replica that
    /// stopped (drained) while one of them is still alive waits for that loss, whatever its
    /// stopped view still shows of the old placement.
    noticed: BTreeMap<ReplicaId, BTreeSet<InstanceId>>,
}

impl Repair {
    pub(crate) fn new(at: ReplaceAt) -> Self {
        Self::with_tag_base(at, 1)
    }

    /// `base`: first timer tag, for a policy that runs its own allocator beside this one.
    pub(crate) fn with_tag_base(at: ReplaceAt, base: u64) -> Self {
        Repair {
            at,
            timers: TagAlloc::with_base(base),
            seat: BTreeMap::new(),
            successor: BTreeMap::new(),
            refused: BTreeMap::new(),
            retrying: BTreeSet::new(),
            prebooted: BTreeSet::new(),
            replaced_standbys: BTreeSet::new(),
            noticed: BTreeMap::new(),
        }
    }

    fn launch_standby(&mut self, ctx: &mut dyn Ctx, req: LaunchRequest) {
        if let Err(until) = accepted(&ctx.launch_standby(req.clone())) {
            let at = retry_time(ctx.now(), until);
            self.timers.arm(ctx, at, Retry::Standby(req));
        }
    }

    fn replace_standby(&mut self, ctx: &mut dyn Ctx, inst: InstanceId) {
        if let Some(v) = ctx.instance(inst).filter(|v| v.standby) {
            self.launch_standby(ctx, replacement_of(&v, true, v.weights_resident));
        }
    }

    /// Plans the replica's current execution: healthy members stay, reservations are kept and
    /// every other slot gets a replacement. With `preboot` (a serving replica with a noticed
    /// member) vacant slots stay vacant. Without it, a slot whose member is noticed but alive
    /// waits for that member's loss unless replacements go out at the notice.
    fn plan(&mut self, ctx: &mut dyn Ctx, view: &ReplicaView, preboot: bool) {
        let replica = view.key.replica;
        if !preboot
            && self.at == ReplaceAt::Kill
            && self.noticed.get(&replica).is_some_and(|m| m.iter().any(|&i| noticed_alive(ctx, i)))
        {
            // Replaced when the provider takes the noticed member: that loss reports this
            // execution again (`expected_repair`) and brings the repair back here.
            return;
        }
        let now = ctx.now();
        let packed = view.slots.len() == 1;
        let mut launch_slots = Vec::new();
        let mut blocked_until: Option<Time> = None;
        let mut slots = Vec::with_capacity(view.slots.len());
        for (i, slot) in view.slots.iter().enumerate() {
            let lost_seat = match slot {
                SlotOccupancy::PendingLaunch(id) if available(ctx, *id) => {
                    slots.push(SlotTarget::KeepReservation(*id));
                    continue;
                }
                SlotOccupancy::Attached(m) if available(ctx, m.instance) => {
                    slots.push(SlotTarget::Use(m.instance));
                    continue;
                }
                SlotOccupancy::Attached(m)
                    if !preboot && self.at == ReplaceAt::Kill && noticed_alive(ctx, m.instance) =>
                {
                    // Replaced when the provider takes it: that loss stops this execution
                    // again and brings the repair back here.
                    return;
                }
                SlotOccupancy::Vacant if preboot => {
                    slots.push(SlotTarget::Vacant);
                    continue;
                }
                SlotOccupancy::Attached(m) => Some(m.instance),
                SlotOccupancy::PendingLaunch(id) => Some(*id),
                SlotOccupancy::Vacant => None,
            };
            let seat = if packed {
                if let Some(s) = lost_seat {
                    self.seat.insert(replica, s);
                }
                self.seat.get(&replica).copied()
            } else {
                None
            };
            if let Some(s) = seat {
                // The shared replacement: one this policy launched, or one the driver's own
                // retry put on a packed neighbour after a refusal.
                let known = self.successor.get(&s).copied().filter(|n| available(ctx, *n));
                match known.map(Sibling::Occupant).unwrap_or_else(|| self.sibling(ctx, replica, s)) {
                    Sibling::Occupant(next) => {
                        self.successor.insert(s, next);
                        slots.push(SlotTarget::KeepReservation(next));
                        continue;
                    }
                    // A neighbour's refused launch is being retried by the driver: wait for it.
                    Sibling::Waiting => {
                        let until = self.refused.get(&s).copied().filter(|u| *u > now).unwrap_or(now + RETRY_S);
                        blocked_until = Some(blocked_until.map_or(until, |b: Time| b.min(until)));
                        slots.push(SlotTarget::Vacant);
                        continue;
                    }
                    Sibling::None => {}
                }
            }
            launch_slots.push((i, seat));
            slots.push(SlotTarget::Launch(member_request(view)));
        }
        if let Some(at) = blocked_until {
            // Plan nothing yet: the execution stays orphaned (repairable) until the retry.
            if self.retrying.insert(replica) {
                self.timers.arm(ctx, at, Retry::Replica(replica));
            }
            return;
        }
        if let Ok(ticket) = ctx.reconfigure(single_plan(view, slots)) {
            for ((_, seat), (_, _, outcome)) in launch_slots.iter().zip(&ticket.launches) {
                let Some(s) = seat else { continue };
                match accepted(outcome) {
                    Ok(id) => {
                        self.successor.insert(*s, id);
                        self.refused.remove(s);
                    }
                    // The applied plan leaves the slot vacant and the driver retries that launch
                    // itself; packed neighbours wait for it rather than ask again.
                    Err(until) => {
                        self.refused.insert(*s, retry_time(now, until));
                    }
                }
            }
        }
    }

    /// What a packed neighbour sharing `seat` holds: its replacement, a pending driver retry of
    /// a refused one, or nothing.
    fn sibling(&self, ctx: &dyn Ctx, replica: ReplicaId, seat: InstanceId) -> Sibling {
        let mut waiting = false;
        for (&other, _) in self.seat.iter().filter(|(r, s)| **r != replica && **s == seat) {
            let Some(v) = ctx.replica(other) else { continue };
            match v.slots.first() {
                Some(SlotOccupancy::PendingLaunch(id)) if *id != seat && available(ctx, *id) => {
                    return Sibling::Occupant(*id)
                }
                Some(SlotOccupancy::Attached(m)) if m.instance != seat && available(ctx, m.instance) => {
                    return Sibling::Occupant(m.instance)
                }
                Some(SlotOccupancy::Vacant) if v.state == ReplicaState::Reconfiguring => waiting = true,
                _ => {}
            }
        }
        if waiting {
            Sibling::Waiting
        } else {
            Sibling::None
        }
    }

    /// Repairs `expected` if it is still the replica's current, stopped execution.
    pub(crate) fn repair(&mut self, ctx: &mut dyn Ctx, expected: ExecutionKey) {
        if let Some(view) = ctx.replica(expected.replica) {
            if view.key == expected && view.state == ReplicaState::Orphaned {
                self.plan(ctx, &view, false);
            }
        }
    }

    pub(crate) fn on_member_notice(
        &mut self,
        ctx: &mut dyn Ctx,
        execution: Option<ExecutionKey>,
        inst: InstanceId,
    ) {
        if let Some(key) = execution {
            self.noticed.entry(key.replica).or_default().insert(inst);
        }
        if self.at != ReplaceAt::Notice {
            return;
        }
        match execution {
            None => {
                if self.replaced_standbys.insert(inst) {
                    self.replace_standby(ctx, inst);
                }
            }
            Some(key) => {
                let Some(view) = ctx.replica(key.replica) else { return };
                // A replica being rebuilt already has its plan; the member's loss brings it back.
                if view.key != key || view.state == ReplicaState::Reconfiguring || !self.prebooted.insert(key) {
                    return;
                }
                let preboot = view.state == ReplicaState::Serving;
                self.plan(ctx, &view, preboot);
            }
        }
    }

    pub(crate) fn on_replica_lost(&mut self, ctx: &mut dyn Ctx, lost: &ReplicaLost) {
        if let Some(failed) = lost.failed_execution {
            self.prebooted.remove(&failed);
        }
        let gone = victims(lost);
        // A replacement that was itself lost is no longer anyone's successor.
        self.successor.retain(|_, next| !gone.contains(next));
        for m in self.noticed.values_mut() {
            m.retain(|i| !gone.contains(i));
        }
        self.noticed.retain(|_, m| !m.is_empty());
        match lost.expected_repair {
            Some(key) => {
                // The driver vacates a lost member's slot before the policy sees the loss, so a
                // width-1 replica's seat (the key its packed neighbours share a replacement
                // under) comes from the loss itself.
                let width_one = ctx.replica(key.replica).is_some_and(|v| v.slots.len() == 1);
                if let (true, Some(&seat)) = (width_one, gone.first()) {
                    self.seat.insert(key.replica, seat);
                }
                self.repair(ctx, key);
            }
            None => {
                for v in gone {
                    if !self.replaced_standbys.remove(&v) {
                        self.replace_standby(ctx, v);
                    }
                }
            }
        }
    }

    pub(crate) fn on_replica_ready(&mut self, key: ExecutionKey) {
        self.noticed.remove(&key.replica);
        if let Some(seat) = self.seat.remove(&key.replica) {
            if !self.seat.values().any(|s| *s == seat) {
                self.successor.remove(&seat);
                self.refused.remove(&seat);
            }
        }
    }

    pub(crate) fn on_replica_drained(&mut self, ctx: &mut dyn Ctx, key: ExecutionKey) {
        self.repair(ctx, key);
    }

    /// Returns whether `tag` was one of this allocator's timers.
    pub(crate) fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) -> bool {
        match self.timers.take(tag) {
            Some(Retry::Standby(req)) => self.launch_standby(ctx, req),
            Some(Retry::Replica(replica)) => {
                self.retrying.remove(&replica);
                if let Some(view) = ctx.replica(replica) {
                    if view.state == ReplicaState::Orphaned {
                        self.plan(ctx, &view, false);
                    }
                }
            }
            None => return false,
        }
        true
    }
}
