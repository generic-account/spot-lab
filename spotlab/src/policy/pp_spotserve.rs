//! `pp_spotserve`: SpotServe-style role-wide re-parallelization (pp.md §6.5 "SpotServe-style
//! recovery with vLLM-class inference"; option (b)). A labelled research-system policy, compared
//! with the `vllm_restart` baseline (a) and `pp_shrink_restart` (c). It is not a stock vLLM
//! mechanism.
//!
//! - **One transaction per role.** On a detected member loss, a drained replica, or booted
//!   replacements, the policy picks one uniform `(D, P)` among the role's prevalidated layouts
//!   (stage-local TP fixed) that fits the devices it has, maps devices to stage positions by
//!   Kuhn–Munkres ([`super::reshard_plan`]), and submits one role-wide plan. The driver freezes
//!   the changed replicas at a batch boundary, moves weights (retained, peer copies, checkpoint)
//!   and the frozen contexts (layer-sliced KV legs) as flows, runs `spotserve_init_s`, and
//!   publishes the new configuration at once (serialized cutover; `spotlab/src/driver/
//!   pp_reshard.rs`).
//! - **Replacements** are owned nonresident standbys launched per `(zone, market)` group of the
//!   warm fleet's placement, for that group's deficit (at the detected loss, or at the notice
//!   with `replace_at = "notice"`), in the group's market (at the run's launch location). They
//!   wait, billed, until a later transaction uses them. A restore re-shards once every owned
//!   standby has booted; the role counts as restored only when every group serves its planned
//!   devices at the planned layout.
//! - It acts only on what the controller knows (review r3, N4): deficits come from a
//!   controller-visible ledger, the role's devices the policy has seen (warm fleet, replica
//!   views, its own launches) minus those it was told are going (a notice, the kill callback,
//!   which the driver delivers at detection for a zero-lead kill, or its own termination), never
//!   from physical instance state. Planning waits while a device the ledger still counts is
//!   physically gone (its notification is pending), and while any orphaned execution's stop is
//!   undetected. Refused launches retry per group (N6).

use std::collections::{BTreeMap, BTreeSet};

use spotlab_core::{
    Cutover, ExecutionKey, InstanceId, LaunchOutcome, LaunchPurpose, LaunchRequest,
    LifecycleState, Market, PlanScope, PpActionId, PpActionOutcome, PpFailure, PpFailureCause, PpPlan,
    PpRetirement, ReplicaPlan, ReplicaState, ReplicaTarget, RequestId, Role,
    SlotOccupancy, SlotTarget, Time,
};
use spotlab_core::legacy::{Ctx, RecoveryPolicy};

use super::reshard_plan::{self as rp, Device, OldReplica, Target};
use super::{Drain, ReplaceAt, RETRY_S};

/// Timer tags above every legacy retry tag (those count up from 0).
const TAG_BASE: u64 = 1 << 61;

type Place = (String, Market);

#[derive(Default)]
struct RoleTrack {
    /// Planned devices per (zone, market): the warm fleet's replica members.
    planned: BTreeMap<Place, usize>,
    /// Owned replacement standbys (alive, unnoticed when launched) and the group each replaces.
    standbys: BTreeMap<InstanceId, Place>,
    /// Stopped executions whose stop the controller knows (detected loss, drain, our retirement).
    known: BTreeSet<ExecutionKey>,
    /// The loss ledger (review r3, N4): every role device the controller has seen, by group.
    roster: BTreeMap<InstanceId, Place>,
    /// Ledger devices the controller was told are going: noticed, killed (the kill callback),
    /// or terminated by this policy.
    gone: BTreeSet<InstanceId>,
    /// Per-group launch retry deadlines after a refusal (N6).
    retry_at: BTreeMap<Place, Time>,
    /// The earliest retry timer armed (if any).
    timer_at: Option<Time>,
}

pub struct PpSpotServe {
    replace_at: ReplaceAt,
    legacy: Drain,
    roles: BTreeMap<Role, RoleTrack>,
    owner: BTreeMap<InstanceId, Role>,
}

fn role_of(ctx: &dyn Ctx, inst: InstanceId) -> Option<Role> {
    let role = ctx.instance(inst)?.slot.key_ns.role();
    ctx.pp_role_epoch(role).map(|_| role)
}

fn available(ctx: &dyn Ctx, id: InstanceId) -> bool {
    ctx.instance(id).is_some_and(|v| {
        v.notice_deadline.is_none() && !matches!(v.state, LifecycleState::Stopped | LifecycleState::Ended)
    })
}

fn booted(ctx: &dyn Ctx, id: InstanceId) -> bool {
    available(ctx, id)
        && ctx
            .instance(id)
            .is_some_and(|v| !matches!(v.state, LifecycleState::Pending | LifecycleState::Booting))
}

impl PpSpotServe {
    pub fn new(replace_at: ReplaceAt) -> Self {
        Self {
            replace_at,
            legacy: Drain::new(replace_at),
            roles: BTreeMap::new(),
            owner: BTreeMap::new(),
        }
    }

    fn track(&mut self, ctx: &dyn Ctx, role: Role) -> &mut RoleTrack {
        let t = self.roles.entry(role).or_default();
        if t.planned.is_empty() {
            t.planned = ctx.pp_planned_placement(role).into_iter().collect();
        }
        // The ledger learns every device it can see (instances, replica members and slots): a
        // device that ended before the policy first looked is still on a replica view.
        let mut seen: Vec<InstanceId> = ctx
            .instances()
            .into_iter()
            .filter(|v| v.slot.key_ns.role() == role)
            .map(|v| v.id)
            .collect();
        for v in ctx.pp_role_replicas(role) {
            seen.extend(v.view.members.iter().map(|m| m.instance));
            seen.extend(v.slots.iter().filter_map(|s| match s {
                SlotOccupancy::PendingLaunch(i) => Some(*i),
                SlotOccupancy::Attached(m) => Some(m.instance),
                SlotOccupancy::Vacant => None,
            }));
        }
        for id in seen {
            if !t.roster.contains_key(&id) {
                if let Some(v) = ctx.instance(id) {
                    t.roster.insert(id, (v.slot.pool.zone.clone(), v.market));
                }
            }
        }
        t
    }

    /// Live devices per planned group by the ledger: seen and not reported going (booting
    /// standbys included). Physical state is not consulted (review r3, N4).
    fn live_by_group(&self, role: Role) -> BTreeMap<Place, usize> {
        let track = &self.roles[&role];
        let mut live: BTreeMap<Place, usize> = BTreeMap::new();
        for (id, place) in &track.roster {
            if !track.gone.contains(id) {
                *live.entry(place.clone()).or_default() += 1;
            }
        }
        live
    }

    /// A ledger device the controller still counts but that is physically gone: its
    /// notification is pending, so the controller's view is not settled yet.
    fn unsettled(&self, ctx: &dyn Ctx, role: Role) -> bool {
        let track = &self.roles[&role];
        track.roster.keys().any(|&id| !track.gone.contains(&id) && !available(ctx, id))
    }

    /// The device is going, as reported to the controller.
    fn mark_gone(&mut self, ctx: &dyn Ctx, role: Role, inst: InstanceId) {
        let t = self.track(ctx, role);
        if !t.roster.contains_key(&inst) {
            if let Some(v) = ctx.instance(inst) {
                t.roster.insert(inst, (v.slot.pool.zone.clone(), v.market));
            }
        }
        t.gone.insert(inst);
    }

    /// Launch owned standbys until every planned (zone, market) group's live devices (booting
    /// included) reach its planned count. Noticed and lost devices do not count.
    fn ensure_standbys(&mut self, ctx: &mut dyn Ctx, role: Role) {
        self.track(ctx, role);
        let Some(proto) = ctx.pp_role_replicas(role).into_iter().next() else { return };
        let live = self.live_by_group(role);
        let now = ctx.now();
        let track = self.roles.get_mut(&role).unwrap();
        let deficits: Vec<(Place, usize)> = track
            .planned
            .iter()
            .map(|(g, &n)| (g.clone(), n.saturating_sub(live.get(g).copied().unwrap_or(0))))
            .filter(|d| d.1 > 0)
            .collect();
        // Every group with a deficit is tried; a refused group waits for its own retry deadline
        // and never blocks another group (review r3, N6).
        for (place, mut deficit) in deficits {
            if track.retry_at.get(&place).is_some_and(|&at| at > now) {
                continue;
            }
            track.retry_at.remove(&place);
            while deficit > 0 {
                let req = LaunchRequest {
                    role,
                    instance_type: proto.instance_type.clone(),
                    market: place.1,
                    standby: true,
                    weights_resident: false,
                    purpose: LaunchPurpose::Replacement,
                };
                match ctx.launch(req) {
                    LaunchOutcome::Launched(s) | LaunchOutcome::Scheduled { id: s, .. } => {
                        track.standbys.insert(s, place.clone());
                        track.roster.insert(s, place.clone());
                        self.owner.insert(s, role);
                        deficit -= 1;
                    }
                    LaunchOutcome::Unavailable { until } => {
                        let at = if until.is_finite() && until > now { until } else { now + RETRY_S };
                        track.retry_at.insert(place.clone(), at);
                        break;
                    }
                }
            }
        }
        // One role timer at the earliest outstanding group deadline.
        if let Some(&first) = track.retry_at.values().min_by(|a, b| a.total_cmp(b)) {
            if track.timer_at.is_none_or(|t| first < t) {
                track.timer_at = Some(first);
                ctx.set_timer(first, TAG_BASE | role_tag(role));
            }
        }
    }

    /// Every planned group serves its planned devices at the planned layout.
    fn restored(&self, ctx: &dyn Ctx, role: Role) -> bool {
        let Some(&(full, _)) = ctx.pp_layouts(role).first() else { return false };
        let mut serving: BTreeMap<Place, usize> = BTreeMap::new();
        for v in ctx.pp_role_replicas(role) {
            if v.view.state != ReplicaState::Serving || v.layout != full {
                continue;
            }
            for m in &v.view.members {
                if let Some(i) = ctx.instance(m.instance) {
                    *serving.entry((i.slot.pool.zone.clone(), i.market)).or_default() += 1;
                }
            }
        }
        self.roles[&role].planned.iter().all(|(g, &n)| serving.get(g).copied().unwrap_or(0) >= n)
    }

    /// Whether `inst` is placed in one of the role's executions the controller has not seen
    /// stop (a member or reserved slot).
    fn in_execution(&self, ctx: &dyn Ctx, role: Role, inst: InstanceId) -> bool {
        let track = self.roles.get(&role);
        ctx.pp_role_replicas(role).iter().any(|v| {
            let key = ExecutionKey { replica: v.view.id, generation: v.view.generation };
            (v.view.state != ReplicaState::Orphaned || track.is_some_and(|t| !t.known.contains(&key)))
                && (v.view.members.iter().any(|m| m.instance == inst)
                    || v.slots.iter().any(|s| match s {
                        SlotOccupancy::PendingLaunch(i) => *i == inst,
                        SlotOccupancy::Attached(m) => m.instance == inst,
                        SlotOccupancy::Vacant => false,
                    }))
        })
    }

    /// Plan one role-wide transaction when it would serve on more devices than now.
    fn evaluate(&mut self, ctx: &mut dyn Ctx, role: Role) {
        if ctx.pp_transaction(role).is_some() {
            return;
        }
        let Some(epoch) = ctx.pp_role_epoch(role) else { return };
        self.track(ctx, role);
        // A loss whose notification is pending: plan on a settled view only (N4).
        if self.unsettled(ctx, role) {
            return;
        }
        let views = ctx.pp_role_replicas(role);
        let known = &self.roles[&role].known;
        let mut serving = 0;
        let mut members_busy = BTreeSet::new();
        for v in &views {
            match v.view.state {
                // A replica mid-restart (not ours) or draining is left to finish first.
                ReplicaState::Reconfiguring => return,
                ReplicaState::Serving => {
                    if v.view.members.iter().any(|m| {
                        ctx.instance(m.instance).is_some_and(|i| i.draining_since.is_some())
                            || !available(ctx, m.instance)
                    }) {
                        return;
                    }
                    serving += v.view.members.len();
                    members_busy.extend(v.view.members.iter().map(|m| m.instance));
                }
                // An undetected stop (vacant slots or not): the controller does not know yet.
                ReplicaState::Orphaned => {
                    let key = ExecutionKey { replica: v.view.id, generation: v.view.generation };
                    if !known.contains(&key) {
                        return;
                    }
                }
            }
        }
        let layouts = ctx.pp_layouts(role);
        let stages: BTreeMap<_, _> =
            layouts.iter().map(|&(l, _)| (l, ctx.pp_layout_stages(role, l))).collect();
        let track = &self.roles[&role];
        let devices: Vec<Device> = track
            .roster
            .keys()
            .filter(|id| !track.gone.contains(id) && booted(ctx, **id))
            .filter_map(|&id| ctx.instance(id))
            .map(|v| Device {
                id: v.id,
                zone: v.slot.pool.zone.clone(),
                market: v.market,
                resident: ctx.pp_resident(v.id),
            })
            .collect();
        let old: Vec<OldReplica> = views
            .iter()
            .map(|v| {
                let serving = v.view.state == ReplicaState::Serving;
                let members: Vec<InstanceId> = if serving {
                    v.view.members.iter().map(|m| m.instance).collect()
                } else {
                    Vec::new()
                };
                let place = v
                    .view
                    .members
                    .first()
                    .and_then(|m| ctx.instance(m.instance))
                    .map(|i| (i.slot.pool.zone.clone(), i.market));
                OldReplica {
                    key: ExecutionKey { replica: v.view.id, generation: v.view.generation },
                    intact: serving,
                    layout: v.layout,
                    kv_bytes: if serving { ctx.pp_replica_kv_bytes(v.view.id) } else { 0 },
                    members,
                    place,
                }
            })
            .collect();
        let planned = self.roles[&role].planned.clone();
        let Some(choice) = rp::plan(&layouts, &stages, &planned, &devices, &old) else { return };
        if choice.devices_used() <= serving {
            return; // No gain: wait for replacements.
        }
        let replicas = choice
            .replicas
            .iter()
            .map(|r| ReplicaPlan {
                target: match r.target {
                    Target::Existing(k) => ReplicaTarget::Existing(k),
                    Target::New => ReplicaTarget::New,
                },
                layout: choice.layout,
                slots: r.devices.iter().map(|&d| SlotTarget::Use(d)).collect(),
            })
            .collect();
        let _ = ctx.reconfigure_pp(PpPlan {
            role,
            scope: PlanScope::RoleWide { expected: epoch, retire: choice.retire.clone() },
            cutover: Cutover::AtBatchBoundary,
            replicas,
        });
    }

    fn standbys_booting(&self, ctx: &dyn Ctx, role: Role) -> bool {
        self.roles.get(&role).is_some_and(|t| {
            t.standbys.keys().any(|&s| {
                available(ctx, s)
                    && ctx
                        .instance(s)
                        .is_some_and(|v| matches!(v.state, LifecycleState::Pending | LifecycleState::Booting))
            })
        })
    }

    /// A device the controller knows is going (`replenish`: replace it now).
    fn lost(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, replenish: bool) {
        if let Some(role) = self.owner.remove(&inst) {
            if let Some(t) = self.roles.get_mut(&role) {
                t.standbys.remove(&inst);
            }
        }
        if !replenish {
            return;
        }
        if let Some(role) = role_of(ctx, inst) {
            if self.roles.contains_key(&role) {
                self.ensure_standbys(ctx, role);
            }
        }
    }
}

fn role_tag(role: Role) -> u64 {
    match role {
        Role::Aggregated => 0,
        Role::Prefill => 1,
        Role::Decode => 2,
    }
}

impl RecoveryPolicy for PpSpotServe {
    fn name(&self) -> &'static str {
        "pp_spotserve"
    }

    fn supports_pp(&self, _: Role) -> bool {
        true
    }

    fn on_notice(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, deadline: Time) {
        let Some(role) = role_of(ctx, inst) else {
            self.legacy.on_notice(ctx, inst, deadline);
            return;
        };
        self.mark_gone(ctx, role, inst);
        // The driver drains the noticed member's replica; with `replace_at = "notice"` its
        // replacement boots meanwhile (a noticed device no longer counts as live). An idle owned
        // standby's notice is replaced at once; one placed in an execution is a member.
        let owned = self.owner.contains_key(&inst);
        let idle_owned = owned && !self.in_execution(ctx, role, inst);
        if self.replace_at == ReplaceAt::Notice || idle_owned {
            self.lost(ctx, inst, true);
        } else if owned {
            self.lost(ctx, inst, false);
        }
    }

    /// The controller's kill notification (the driver delivers a zero-lead kill's at its
    /// detection, before the execution's `on_pp_failure`): the device leaves the ledger and its
    /// group's deficit is replenished, whether it was placed or idle (N4).
    fn on_kill(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, failures: &[RequestId], lead_zero: bool) {
        let Some(role) = role_of(ctx, inst) else {
            self.legacy.on_kill(ctx, inst, failures, lead_zero);
            return;
        };
        self.mark_gone(ctx, role, inst);
        self.lost(ctx, inst, true);
    }

    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        if tag < TAG_BASE {
            self.legacy.on_timer(ctx, tag);
            return;
        }
        let role = match tag & !TAG_BASE {
            0 => Role::Aggregated,
            1 => Role::Prefill,
            _ => Role::Decode,
        };
        if let Some(t) = self.roles.get_mut(&role) {
            t.timer_at = None;
        }
        self.ensure_standbys(ctx, role);
        self.evaluate(ctx, role);
    }

    /// A booted owned standby: restore once none of the role's standbys is still booting.
    fn on_ready(&mut self, ctx: &mut dyn Ctx, inst: InstanceId) {
        if let Some(&role) = self.owner.get(&inst) {
            if !self.standbys_booting(ctx, role) {
                self.evaluate(ctx, role);
            }
        }
    }

    fn on_pp_failure(&mut self, ctx: &mut dyn Ctx, failure: &PpFailure) {
        let role = failure.role;
        self.track(ctx, role);
        let track = self.roles.get_mut(&role).unwrap();
        if let Some(key) = failure.expected_repair {
            track.known.insert(key);
        }
        if let Some(key) = failure.failed_execution {
            track.known.insert(key);
        }
        // Retirements by a transaction (its cutover, or an abort) need no new standbys; an abort
        // leaves no transaction behind, so plan again.
        if !matches!(failure.cause, PpFailureCause::Retirement(PpRetirement::Reconfigure)) {
            self.ensure_standbys(ctx, role);
        }
        self.evaluate(ctx, role);
    }

    fn on_replica_drained(&mut self, ctx: &mut dyn Ctx, execution: ExecutionKey) {
        let Some(view) = ctx.pp_replica(execution.replica) else { return };
        let role = view.role;
        self.track(ctx, role).known.insert(execution);
        self.ensure_standbys(ctx, role);
        self.evaluate(ctx, role);
    }

    fn on_replica_ready(&mut self, ctx: &mut dyn Ctx, execution: ExecutionKey) {
        let Some(view) = ctx.pp_replica(execution.replica) else { return };
        let role = view.role;
        if ctx.pp_transaction(role).is_some() {
            return;
        }
        // Restored (planned layout and placement): release owned standbys nobody uses.
        self.track(ctx, role);
        if self.restored(ctx, role) {
            let views = ctx.pp_role_replicas(role);
            let members: BTreeSet<InstanceId> =
                views.iter().flat_map(|v| v.view.members.iter().map(|m| m.instance)).collect();
            let track = self.roles.get_mut(&role).unwrap();
            for s in std::mem::take(&mut track.standbys).into_keys() {
                self.owner.remove(&s);
                if !members.contains(&s) && available(ctx, s) {
                    track.gone.insert(s);
                    ctx.terminate(s);
                }
            }
        } else {
            // A standby that booted during the transaction: try the restore now.
            if !self.standbys_booting(ctx, role) {
                self.evaluate(ctx, role);
            }
        }
    }

    fn on_pp_action(&mut self, ctx: &mut dyn Ctx, _id: PpActionId, outcome: &PpActionOutcome) {
        // A stale epoch (a concurrent change): plan again against the current role.
        if let PpActionOutcome::Rejected(spotlab_core::PpActionError::StaleRoleEpoch) = outcome {
            let roles: Vec<Role> = self.roles.keys().copied().collect();
            for role in roles {
                self.evaluate(ctx, role);
            }
        }
    }
}
