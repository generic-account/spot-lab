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
//! - It acts only on what the controller knows: a physical loss after its detection
//!   (`pp_detect_s`), a drain once it finished. An idle owned standby's loss is replaced at once
//!   (the controller sees its own idle instance die); a standby already placed in an execution
//!   is a member, and its loss is handled at that execution's detection. Any orphaned execution
//!   whose stop has not been detected blocks planning.

use std::collections::{BTreeMap, BTreeSet};

use spotlab_core::{
    Ctx, Cutover, ExecutionKey, InstanceId, LaunchOutcome, LaunchPurpose, LaunchRequest,
    LifecycleState, Market, PlanScope, PpActionId, PpActionOutcome, PpFailure, PpFailureCause, PpPlan,
    PpRetirement, RecoveryPolicy, ReplicaPlan, ReplicaState, ReplicaTarget, RequestId, Role,
    SlotOccupancy, SlotTarget, Time,
};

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
    /// Review fix: placed devices (execution members, transaction targets) killed with zero lead
    /// whose loss is not detected yet. They still count as live in their group: replenishment
    /// waits for the typed detection callback (`on_pp_failure`) naming them.
    undetected: BTreeMap<InstanceId, Place>,
    /// Devices whose physical loss a detection callback reported.
    detected: BTreeSet<InstanceId>,
    /// Devices the transaction in flight places (its targets).
    targets: BTreeSet<InstanceId>,
    retry_armed: bool,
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
        t
    }

    /// Live devices per planned group: available role instances there that this policy does not
    /// own, plus the available owned standbys launched for the group.
    fn live_by_group(&self, ctx: &dyn Ctx, role: Role) -> BTreeMap<Place, usize> {
        let track = &self.roles[&role];
        let mut live: BTreeMap<Place, usize> = BTreeMap::new();
        for v in ctx.instances() {
            if v.slot.key_ns.role() != role || !available(ctx, v.id) {
                continue;
            }
            let place = match track.standbys.get(&v.id) {
                Some(p) => p.clone(),
                None => (v.slot.pool.zone.clone(), v.market),
            };
            *live.entry(place).or_default() += 1;
        }
        for place in track.undetected.values() {
            *live.entry(place.clone()).or_default() += 1;
        }
        live
    }

    /// Launch owned standbys until every planned (zone, market) group's live devices (booting
    /// included) reach its planned count. Noticed and lost devices do not count.
    fn ensure_standbys(&mut self, ctx: &mut dyn Ctx, role: Role) {
        self.track(ctx, role);
        let Some(proto) = ctx.pp_role_replicas(role).into_iter().next() else { return };
        let live = self.live_by_group(ctx, role);
        let track = self.roles.get_mut(&role).unwrap();
        let deficits: Vec<(Place, usize)> = track
            .planned
            .iter()
            .map(|(g, &n)| (g.clone(), n.saturating_sub(live.get(g).copied().unwrap_or(0))))
            .filter(|d| d.1 > 0)
            .collect();
        'groups: for (place, mut deficit) in deficits {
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
                        self.owner.insert(s, role);
                        deficit -= 1;
                    }
                    LaunchOutcome::Unavailable { until } => {
                        if !track.retry_armed {
                            track.retry_armed = true;
                            let now = ctx.now();
                            let at = if until.is_finite() && until > now { until } else { now + RETRY_S };
                            ctx.set_timer(at, TAG_BASE | role_tag(role));
                        }
                        break 'groups;
                    }
                }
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

    /// Whether `inst` is placed: a target of the role's transaction in flight, or in one of its
    /// executions the controller has not seen stop (a member or reserved slot).
    fn in_execution(&self, ctx: &dyn Ctx, role: Role, inst: InstanceId) -> bool {
        let track = self.roles.get(&role);
        if ctx.pp_transaction(role).is_some() && track.is_some_and(|t| t.targets.contains(&inst)) {
            return true;
        }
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
        let devices: Vec<Device> = ctx
            .instances()
            .into_iter()
            .filter(|v| v.slot.key_ns.role() == role && booted(ctx, v.id))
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
        self.roles.get_mut(&role).unwrap().targets =
            choice.replicas.iter().flat_map(|r| r.devices.iter().copied()).collect();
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
        self.track(ctx, role);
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

    /// A physical kill. An idle device (an unplaced owned standby, or a fleet device no plan
    /// uses) is replaced now: no execution detects it. A placed device's loss waits for its
    /// execution's detection (review fix); with zero lead it counts as live until then.
    fn on_kill(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, failures: &[RequestId], lead_zero: bool) {
        let Some(role) = role_of(ctx, inst) else {
            self.legacy.on_kill(ctx, inst, failures, lead_zero);
            return;
        };
        self.track(ctx, role);
        let placed = self.in_execution(ctx, role, inst);
        if placed && lead_zero && !self.roles[&role].detected.contains(&inst) {
            let place = self.roles[&role].standbys.get(&inst).cloned().or_else(|| {
                ctx.instance(inst).map(|v| (v.slot.pool.zone.clone(), v.market))
            });
            if let Some(place) = place {
                self.roles.get_mut(&role).unwrap().undetected.insert(inst, place);
            }
        }
        self.lost(ctx, inst, !placed);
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
            t.retry_armed = false;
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
        if let PpFailureCause::PhysicalLoss { victims, .. } = &failure.cause {
            for v in victims {
                track.undetected.remove(&v.instance);
                track.detected.insert(v.instance);
            }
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
