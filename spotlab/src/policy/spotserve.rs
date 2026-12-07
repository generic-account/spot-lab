//! `pp_spotserve`: SpotServe-style role-wide re-parallelization (pp.md §6.5 "SpotServe-style
//! recovery with vLLM-class inference"; option (b)), on the replica-keyed contract. A labelled
//! research-system policy, compared with the `vllm_restart` baseline (a) and
//! `pp_shrink_restart` (c). It is not a stock vLLM mechanism.
//!
//! - **One transaction per role.** On a reported member loss (`on_replica_lost`), a drained
//!   replica, or booted replacements, the policy picks one uniform `(D, P)` among the role's
//!   prevalidated layouts (stage-local TP fixed) that fits the devices it has, maps devices to
//!   stage positions by Kuhn–Munkres ([`crate::policy::reshard_plan`]), and submits one
//!   role-wide plan (`PlanScope::RoleWide` at the visible role epoch, `Cutover::AtBatchBoundary`).
//!   The driver freezes the changed replicas at a batch boundary, moves weights and the frozen
//!   contexts as flows, and publishes the new configuration at once. A plan rejected for a stale
//!   role epoch (`on_action`) is planned again against the current role.
//! - **Replacements** are owned nonresident standbys (`launch_standby`) launched per
//!   `(zone, market)` group of the planned placement, for that group's deficit (when a loss is
//!   reported, or at the notice with `replace_at = "notice"`), in the group's market. They wait,
//!   billed, until a later transaction uses them. A restore re-shards once every owned standby
//!   has booted; the role counts as restored only when every group serves its planned devices
//!   at the planned layout.
//! - **Loss ledger.** Deficits come from what the controller knows: every role device the
//!   policy has seen (instances, replica slots, its own launches) minus those it was told are
//!   going (a notice, a reported loss, its own termination). `ControllerView` hides an
//!   undetected loss until detection, so the policy keeps no shadow state for one: a device it
//!   sees alive is alive.
//! - **Per-group retries.** A refused launch arms that group's own retry timer at the refusal's
//!   `until` and planning moves on to the next group: spot refusal never starves on-demand.
//! - **Available devices only.** A device (and so a weight donor) must be alive and unnoticed;
//!   a serving replica with a noticed member is left to drain first.
//! - **Width 1.** The reshard planner has no width-1 candidates (a `P = 1` engine has no
//!   batch-boundary freeze), so a role whose planned width is 1 (or that has no layouts) is
//!   repaired in place ([`Repair`], the `drain` rule).

use std::collections::{BTreeMap, BTreeSet};

use super::api::{
    ActionError, ActionId, ActionOutcome, Ctx, Cutover, ExecutionKey, InstanceId, LaunchPurpose,
    LaunchRequest, LifecycleState, LossCause, Market, Plan, PlanScope, RecoveryPolicy,
    ReplicaLost, ReplicaPlan, ReplicaState, ReplicaTarget, RetirementKind, Role, SlotOccupancy,
    SlotTarget, Time,
};
use super::repair::{accepted, available, booted, resubmit_lost, retry_time, victims, Repair};
use crate::policy::reshard_plan::{self as rp, Device, OldReplica, Target};
use crate::policy::tags::TagAlloc;
use crate::policy::ReplaceAt;

/// First timer tag of the embedded in-place repair; this policy's own tags count up from 1.
const REPAIR_TAGS: u64 = 1 << 32;

type Place = (String, Market);

#[derive(Clone, Debug, PartialEq, Eq)]
enum Timer {
    /// Retry the group's refused launches.
    Group(Role, Place),
    /// Plan the role again (after a synchronous stale-epoch refusal).
    Replan(Role),
}

#[derive(Default)]
struct RoleTrack {
    /// Planned devices per (zone, market).
    planned: BTreeMap<Place, usize>,
    /// Owned replacement standbys and the group each replaces.
    standbys: BTreeMap<InstanceId, Place>,
    /// Stopped executions the driver reported (a loss's `expected_repair`, a drained replica)
    /// and that no transaction has started yet.
    known: BTreeSet<ExecutionKey>,
    /// The loss ledger: every role device the controller has seen, by group.
    roster: BTreeMap<InstanceId, Place>,
    /// Ledger devices the controller was told are going: noticed, lost, or terminated by this
    /// policy. A set, so k reports on one device count once.
    gone: BTreeSet<InstanceId>,
    /// Groups with a retry timer armed, and its time.
    retry_at: BTreeMap<Place, Time>,
    replan_armed: bool,
}

pub struct SpotServe {
    at: ReplaceAt,
    r: Repair,
    timers: TagAlloc<Timer>,
    roles: BTreeMap<Role, RoleTrack>,
    owner: BTreeMap<InstanceId, Role>,
    /// Role-wide plans awaiting their outcome.
    actions: BTreeMap<ActionId, Role>,
}

/// The role re-shards (its planned width is above 1).
fn reshards(ctx: &dyn Ctx, role: Role) -> bool {
    ctx.layouts(role).first().is_some_and(|&(_, w)| w > 1)
}

fn role_of(ctx: &dyn Ctx, inst: InstanceId) -> Option<Role> {
    ctx.instance(inst).map(|v| v.slot.key_ns.role())
}

fn place_of(ctx: &dyn Ctx, inst: InstanceId) -> Option<Place> {
    ctx.instance(inst).map(|v| (v.slot.pool.zone.clone(), v.market))
}

fn slot_instance(s: &SlotOccupancy) -> Option<InstanceId> {
    match s {
        SlotOccupancy::Attached(m) => Some(m.instance),
        SlotOccupancy::PendingLaunch(id) => Some(*id),
        SlotOccupancy::Vacant => None,
    }
}

impl SpotServe {
    pub fn new(at: ReplaceAt) -> Self {
        SpotServe {
            at,
            r: Repair::with_tag_base(at, REPAIR_TAGS),
            timers: TagAlloc::new(),
            roles: BTreeMap::new(),
            owner: BTreeMap::new(),
            actions: BTreeMap::new(),
        }
    }

    /// The role's track, with the ledger caught up on every device the controller can see.
    /// A device first seen already going (noticed or ended) enters the ledger as gone.
    fn track(&mut self, ctx: &dyn Ctx, role: Role) -> &mut RoleTrack {
        let t = self.roles.entry(role).or_default();
        if t.planned.is_empty() {
            t.planned = ctx.planned_placement(role).into_iter().collect();
        }
        let mut seen: Vec<InstanceId> = ctx
            .instances()
            .into_iter()
            .filter(|v| v.slot.key_ns.role() == role)
            .map(|v| v.id)
            .collect();
        for v in ctx.role_replicas(role) {
            seen.extend(v.members.iter().map(|m| m.instance));
            seen.extend(v.slots.iter().filter_map(slot_instance));
        }
        for id in seen {
            if t.roster.contains_key(&id) {
                continue;
            }
            if let Some(place) = place_of(&*ctx, id) {
                t.roster.insert(id, place);
                if !available(&*ctx, id) {
                    t.gone.insert(id);
                }
            }
        }
        t
    }

    /// The controller was told `inst` is going.
    fn mark_gone(&mut self, ctx: &dyn Ctx, role: Role, inst: InstanceId) {
        let place = place_of(&*ctx, inst);
        let t = self.track(ctx, role);
        if let Some(place) = place {
            t.roster.entry(inst).or_insert(place);
        }
        t.gone.insert(inst);
    }

    /// Live devices per group by the ledger (booting standbys included).
    fn live_by_group(&self, role: Role) -> BTreeMap<Place, usize> {
        let t = &self.roles[&role];
        let mut live: BTreeMap<Place, usize> = BTreeMap::new();
        for (id, place) in &t.roster {
            if !t.gone.contains(id) {
                *live.entry(place.clone()).or_default() += 1;
            }
        }
        live
    }

    fn instance_type(&self, ctx: &dyn Ctx, role: Role) -> Option<String> {
        if let Some(v) = ctx.role_replicas(role).into_iter().next() {
            return Some(v.instance_type);
        }
        let t = self.roles.get(&role)?;
        t.roster.keys().find_map(|&id| ctx.instance(id)).map(|v| v.slot.pool.instance_type.clone())
    }

    /// Launch owned standbys until every planned group's live devices reach its planned count.
    /// A refused group arms its own retry timer and the next group is tried.
    fn ensure_standbys(&mut self, ctx: &mut dyn Ctx, role: Role) {
        self.track(ctx, role);
        let Some(instance_type) = self.instance_type(ctx, role) else { return };
        let live = self.live_by_group(role);
        let now = ctx.now();
        let t = self.roles.get_mut(&role).expect("tracked");
        let deficits: Vec<(Place, usize)> = t
            .planned
            .iter()
            .map(|(g, &n)| (g.clone(), n.saturating_sub(live.get(g).copied().unwrap_or(0))))
            .filter(|d| d.1 > 0)
            .collect();
        for (place, mut deficit) in deficits {
            if t.retry_at.contains_key(&place) {
                continue; // This group retries at its own timer.
            }
            while deficit > 0 {
                let req = LaunchRequest {
                    role,
                    instance_type: instance_type.clone(),
                    market: place.1,
                    standby: true,
                    weights_resident: false,
                    purpose: LaunchPurpose::Replacement,
                };
                match accepted(&ctx.launch_standby(req)) {
                    Ok(s) => {
                        t.standbys.insert(s, place.clone());
                        t.roster.insert(s, place.clone());
                        self.owner.insert(s, role);
                        deficit -= 1;
                    }
                    Err(until) => {
                        let at = retry_time(now, until);
                        t.retry_at.insert(place.clone(), at);
                        self.timers.arm(ctx, at, Timer::Group(role, place.clone()));
                        break;
                    }
                }
            }
        }
    }

    /// Every planned group serves its planned devices at the planned layout.
    fn restored(&self, ctx: &dyn Ctx, role: Role) -> bool {
        let Some(&(full, _)) = ctx.layouts(role).first() else { return false };
        let mut serving: BTreeMap<Place, usize> = BTreeMap::new();
        for v in ctx.role_replicas(role) {
            if v.state != ReplicaState::Serving || v.layout != full {
                continue;
            }
            for m in &v.members {
                if let Some(p) = place_of(&*ctx, m.instance) {
                    *serving.entry(p).or_default() += 1;
                }
            }
        }
        self.roles[&role].planned.iter().all(|(g, &n)| serving.get(g).copied().unwrap_or(0) >= n)
    }

    fn standbys_booting(&self, ctx: &dyn Ctx, role: Role) -> bool {
        self.roles.get(&role).is_some_and(|t| {
            t.standbys.keys().any(|&s| {
                available(&*ctx, s)
                    && ctx
                        .instance(s)
                        .is_some_and(|v| matches!(v.state, LifecycleState::Pending | LifecycleState::Booting))
            })
        })
    }

    /// Plan one role-wide transaction when it would serve on more devices than now.
    fn evaluate(&mut self, ctx: &mut dyn Ctx, role: Role) {
        if ctx.transaction(role).is_some() {
            return;
        }
        let epoch = ctx.role_epoch(role);
        self.track(ctx, role);
        let views = ctx.role_replicas(role);
        let known = &self.roles[&role].known;
        let mut serving = 0;
        let mut old: Vec<OldReplica> = Vec::new();
        for v in &views {
            let intact = match v.state {
                // A reported loss awaiting repair; any other orphaned execution was retired.
                ReplicaState::Orphaned if known.contains(&v.key) => false,
                ReplicaState::Orphaned | ReplicaState::Retired => continue,
                // A replica being rebuilt is left to finish first.
                ReplicaState::Reconfiguring => return,
                ReplicaState::Serving => {
                    // A draining or noticed member: wait for the drain to stop it.
                    let busy = v.draining_since.is_some()
                        || v.members.iter().any(|m| {
                            !available(&*ctx, m.instance)
                                || ctx.instance(m.instance).is_some_and(|i| i.draining_since.is_some())
                        });
                    if busy {
                        return;
                    }
                    serving += v.members.len();
                    true
                }
            };
            let place = v
                .members
                .iter()
                .map(|m| m.instance)
                .chain(v.slots.iter().filter_map(slot_instance))
                .find_map(|i| place_of(&*ctx, i));
            old.push(OldReplica {
                key: v.key,
                intact,
                layout: v.layout,
                kv_bytes: if intact { ctx.replica_kv_bytes(v.key.replica) } else { 0 },
                members: if intact { v.members.iter().map(|m| m.instance).collect() } else { Vec::new() },
                place,
            });
        }
        let layouts = ctx.layouts(role);
        let stages: BTreeMap<_, _> = layouts.iter().map(|&(l, _)| (l, ctx.layout_stages(role, l))).collect();
        let t = &self.roles[&role];
        // Available, booted devices only: a noticed device is never a member or a donor.
        let devices: Vec<Device> = t
            .roster
            .iter()
            .filter(|&(id, _)| !t.gone.contains(id) && booted(&*ctx, *id))
            .map(|(&id, (zone, market))| Device {
                id,
                zone: zone.clone(),
                market: *market,
                resident: ctx.resident_stage(id),
            })
            .collect();
        let Some(choice) = rp::plan(&layouts, &stages, &t.planned, &devices, &old) else { return };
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
                slots: r
                    .devices
                    .iter()
                    .map(|&d| {
                        if ctx.instance(d).is_some_and(|v| v.standby) {
                            SlotTarget::PromoteStandby(d)
                        } else {
                            SlotTarget::Use(d)
                        }
                    })
                    .collect(),
            })
            .collect();
        let plan = Plan {
            role,
            scope: PlanScope::RoleWide { expected: epoch, retire: choice.retire.clone() },
            cutover: Cutover::AtBatchBoundary,
            replicas,
        };
        match ctx.reconfigure(plan) {
            Ok(ticket) => {
                self.actions.insert(ticket.id, role);
            }
            Err(ActionError::StaleRoleEpoch) => self.replan_later(ctx, role),
            Err(_) => {}
        }
    }

    fn replan_later(&mut self, ctx: &mut dyn Ctx, role: Role) {
        let t = self.roles.entry(role).or_default();
        if !t.replan_armed {
            t.replan_armed = true;
            let now = ctx.now();
            self.timers.arm(ctx, now, Timer::Replan(role));
        }
    }

    /// `inst` is no longer an owned standby; with `replenish`, its group's deficit is launched.
    fn lost(&mut self, ctx: &mut dyn Ctx, role: Role, inst: InstanceId, replenish: bool) {
        if self.owner.remove(&inst).is_some() {
            if let Some(t) = self.roles.get_mut(&role) {
                t.standbys.remove(&inst);
            }
        }
        if replenish {
            self.ensure_standbys(ctx, role);
        }
    }
}

impl RecoveryPolicy for SpotServe {
    fn name(&self) -> &'static str {
        "pp_spotserve"
    }

    fn on_member_notice(&mut self, ctx: &mut dyn Ctx, execution: Option<ExecutionKey>, inst: InstanceId, _deadline: Time) {
        let Some(role) = role_of(ctx, inst) else { return };
        if !reshards(ctx, role) {
            self.r.on_member_notice(ctx, execution, inst);
            return;
        }
        self.mark_gone(ctx, role, inst);
        // The driver drains the noticed member's replica; with `replace_at = "notice"` its
        // replacement boots meanwhile. An idle owned standby's notice is replaced at once; one
        // placed in an execution is a member.
        let owned = self.owner.contains_key(&inst);
        let replenish = self.at == ReplaceAt::Notice || (owned && execution.is_none());
        self.lost(ctx, role, inst, replenish);
    }

    fn on_replica_lost(&mut self, ctx: &mut dyn Ctx, lost: &ReplicaLost) {
        resubmit_lost(ctx, lost);
        let role = lost.role;
        if !reshards(ctx, role) {
            self.r.on_replica_lost(ctx, lost);
            return;
        }
        let t = self.track(ctx, role);
        if let Some(k) = lost.failed_execution {
            t.known.remove(&k);
        }
        if let Some(k) = lost.expected_repair {
            t.known.insert(k);
        }
        for v in victims(lost) {
            self.mark_gone(ctx, role, v);
            self.lost(ctx, role, v, false);
        }
        // A transaction's own retirements (cutover or abort) need no new standbys; an abort
        // leaves no transaction behind, so plan again.
        if !matches!(lost.cause, LossCause::Retirement(RetirementKind::Reconfigure)) {
            self.ensure_standbys(ctx, role);
        }
        self.evaluate(ctx, role);
    }

    fn on_replica_drained(&mut self, ctx: &mut dyn Ctx, execution: ExecutionKey) {
        let Some(view) = ctx.replica(execution.replica) else { return };
        let role = view.role;
        if !reshards(ctx, role) {
            self.r.on_replica_drained(ctx, execution);
            return;
        }
        self.track(ctx, role).known.insert(execution);
        self.ensure_standbys(ctx, role);
        self.evaluate(ctx, role);
    }

    fn on_replica_ready(&mut self, ctx: &mut dyn Ctx, execution: Option<ExecutionKey>, standby: Option<InstanceId>) {
        if let Some(key) = execution {
            let Some(view) = ctx.replica(key.replica) else { return };
            let role = view.role;
            if !reshards(ctx, role) {
                self.r.on_replica_ready(key);
                return;
            }
            self.track(ctx, role).known.remove(&key);
            if ctx.transaction(role).is_some() {
                return;
            }
            if self.restored(ctx, role) {
                // Restored: release owned standbys nobody uses.
                let members: BTreeSet<InstanceId> = ctx
                    .role_replicas(role)
                    .iter()
                    .flat_map(|v| v.members.iter().map(|m| m.instance))
                    .collect();
                let t = self.roles.get_mut(&role).expect("tracked");
                for s in std::mem::take(&mut t.standbys).into_keys() {
                    self.owner.remove(&s);
                    if !members.contains(&s) && available(&*ctx, s) {
                        t.gone.insert(s);
                        ctx.terminate(s);
                    }
                }
            } else if !self.standbys_booting(ctx, role) {
                // A standby that booted during the transaction: try the restore now.
                self.evaluate(ctx, role);
            }
        }
        // A booted owned standby: restore once none of the role's standbys is still booting.
        if let Some(role) = standby.and_then(|s| self.owner.get(&s).copied()) {
            if !self.standbys_booting(ctx, role) {
                self.evaluate(ctx, role);
            }
        }
    }

    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        if self.r.on_timer(ctx, tag) {
            return;
        }
        match self.timers.take(tag) {
            Some(Timer::Group(role, place)) => {
                if let Some(t) = self.roles.get_mut(&role) {
                    t.retry_at.remove(&place);
                }
                self.ensure_standbys(ctx, role);
                self.evaluate(ctx, role);
            }
            Some(Timer::Replan(role)) => {
                if let Some(t) = self.roles.get_mut(&role) {
                    t.replan_armed = false;
                }
                self.evaluate(ctx, role);
            }
            None => {}
        }
    }

    fn on_action(&mut self, ctx: &mut dyn Ctx, id: ActionId, outcome: &ActionOutcome) {
        let Some(role) = self.actions.remove(&id) else { return };
        // A stale epoch (a concurrent change): plan again against the current role.
        if *outcome == ActionOutcome::Rejected(ActionError::StaleRoleEpoch) {
            self.evaluate(ctx, role);
        }
    }
}
