//! The driver's replica-keyed [`spotlab_core::Ctx`] (convergence spec §2(f), §3.3): every read
//! goes through [`ControllerView`], so a loss not yet detected stays hidden; actions queue as
//! for the legacy context and apply after the callback returns. `reconfigure` evaluates launch
//! availability at the call ([`PlanTicket::launches`]); the plan applies with those launches.

use inference_lab::simulation::WorkerId;
use spotlab_core::{
    ActionError, Endpoint, ExecutionKey, InstanceId, InstanceView, LaunchOutcome, LaunchRequest,
    LayoutId, Market, MigrationId, Plan, PlanScope, PlanTicket, PolicyNote, ReplicaId, ReplicaTarget,
    ReplicaView, RequestId, RequestProgress, Role, RoleEpoch, RoleTxnId, RunningView, SlotTarget,
    StageInfo, Time, WorkerRef,
};

use std::collections::BTreeMap;

use spotlab_core::{ReplicaPlan, ReplicaState, SlotOccupancy};

fn occupant_of(s: &SlotOccupancy) -> Option<InstanceId> {
    match s {
        SlotOccupancy::Attached(m) => Some(m.instance),
        SlotOccupancy::PendingLaunch(id) => Some(*id),
        SlotOccupancy::Vacant => None,
    }
}

use super::super::view::ControllerView;
use super::{Action, DriverCtx, LaunchAction};

/// A launch reserved at `reconfigure` time for slot `(replica index, slot)` of the plan.
#[derive(Clone, Debug)]
pub struct PlanLaunch {
    pub replica: usize,
    pub slot: usize,
    /// `None`: refused at the call (the slot stays vacant).
    pub launch: Option<LaunchAction>,
    /// A refused launch's `until`: the driver retries it then on a stopped replica's rebuild.
    pub refused_until: Option<Time>,
}

impl DriverCtx<'_> {
    fn cv(&self) -> ControllerView<'_> {
        ControllerView::new(&self.d.loss)
    }

    /// Launches this callback reserved (plain or in a plan) that have not applied yet.
    fn queued_launches(&self) -> impl Iterator<Item = &LaunchAction> {
        self.actions.iter().flat_map(|a| match a {
            Action::Launch(l) => vec![l],
            Action::Reconfigure(_, _, ls) => ls.iter().filter_map(|l| l.launch.as_ref()).collect(),
            _ => Vec::new(),
        })
    }

    /// Standbys a plan of this callback promotes.
    fn queued_promotions(&self) -> Vec<InstanceId> {
        self.actions
            .iter()
            .filter_map(|a| match a {
                Action::Reconfigure(_, plan, _) => Some(plan),
                _ => None,
            })
            .flat_map(|p| p.replicas.iter().flat_map(|r| &r.slots))
            .filter_map(|t| match t {
                SlotTarget::PromoteStandby(id) => Some(*id),
                _ => None,
            })
            .collect()
    }

    /// The view of `id` as of this callback's own actions (spec §2(f): an action's effect is
    /// visible to the rest of the callback): a launch it reserved is a pending instance, a
    /// standby a plan of it promotes is no longer a standby.
    fn with_queued(&self, v: Option<InstanceView>, id: InstanceId) -> Option<InstanceView> {
        let mut v = v.or_else(|| {
            let l = self.queued_launches().find(|l| l.id == id)?;
            Some(InstanceView {
                id,
                slot: spotlab_core::InstanceSlot {
                    instance: id,
                    pool: l.pool.clone(),
                    key_ns: l.key_ns,
                    slot: l.slot,
                    age_s: 0.0,
                },
                market: l.market,
                state: spotlab_core::LifecycleState::Pending,
                notice_deadline: None,
                standby: l.standby,
                weights_resident: l.weights_resident,
                queued: 0,
                running: 0,
                kv_used_frac: 0.0,
                launched_s: self.d.now,
                draining_since: None,
            })
        })?;
        if v.standby && self.queued_promotions().contains(&id) {
            v.standby = false;
        }
        Some(v)
    }

    /// The real view of `id`, with a plan of this callback for the stopped replica already in
    /// its slots (spec §2(f): the plan applies at once; a staged plan waits for the stop).
    fn real_replica(&self, id: ReplicaId) -> Option<ReplicaView> {
        let mut v = self.d.rt_replica_view(id)?;
        if v.state == ReplicaState::Serving {
            return Some(v);
        }
        let queued = self.actions.iter().rev().find_map(|a| match a {
            Action::Reconfigure(_, p, ls) => match p.replicas.as_slice() {
                [r] if r.target == ReplicaTarget::Existing(v.key) && r.slots.len() == v.slots.len() => Some((r, ls)),
                _ => None,
            },
            _ => None,
        });
        if let Some((rp, launches)) = queued {
            for (slot, t) in rp.slots.iter().enumerate() {
                v.slots[slot] = match t {
                    SlotTarget::Vacant => SlotOccupancy::Vacant,
                    SlotTarget::KeepReservation(x) | SlotTarget::Use(x) if occupant_of(&v.slots[slot]) == Some(*x) => continue,
                    SlotTarget::KeepReservation(x) | SlotTarget::Use(x) | SlotTarget::PromoteStandby(x) => SlotOccupancy::PendingLaunch(*x),
                    SlotTarget::Launch(_) => launches
                        .iter()
                        .find(|l| l.replica == 0 && l.slot == slot)
                        .and_then(|l| l.launch.as_ref())
                        .map_or(SlotOccupancy::Vacant, |l| SlotOccupancy::PendingLaunch(l.id)),
                };
            }
        }
        Some(v)
    }

    fn visible_replica(&self, id: ReplicaId) -> Option<ReplicaView> {
        self.real_replica(id).map(|v| self.cv().replica_view(v))
    }

    /// The visible-state checks `reconfigure` answers synchronously (spec §2(f)).
    fn check_plan_visible(&self, plan: &Plan) -> Result<(), ActionError> {
        if self.d.role_spec(plan.role).is_none() || plan.replicas.is_empty() {
            return Err(ActionError::InvalidPlan);
        }
        if let PlanScope::RoleWide { expected, .. } = &plan.scope {
            let real = self.d.rt.role_epochs.get(&plan.role).copied().unwrap_or(RoleEpoch(0));
            if *expected != self.cv().role_epoch(plan.role, real) {
                return Err(ActionError::StaleRoleEpoch);
            }
        }
        for r in &plan.replicas {
            if self.d.rt.layout(plan.role, r.layout).is_none() {
                return Err(ActionError::InvalidPlan);
            }
            if let ReplicaTarget::Existing(key) = r.target {
                let v = self.visible_replica(key.replica).ok_or(ActionError::InvalidPlan)?;
                if v.role != plan.role {
                    return Err(ActionError::InvalidPlan);
                }
                if v.key != key {
                    return Err(ActionError::StaleGeneration);
                }
            }
            for s in &r.slots {
                if let SlotTarget::Launch(l) = s {
                    if l.role != plan.role || l.standby || l.weights_resident {
                        return Err(ActionError::InvalidPlan);
                    }
                }
            }
        }
        Ok(())
    }
}

impl spotlab_core::Ctx for DriverCtx<'_> {
    fn now(&self) -> Time {
        self.d.now
    }

    fn instances(&self) -> Vec<InstanceView> {
        let all: Vec<(InstanceView, bool)> = self
            .d
            .insts
            .values()
            .filter_map(|i| self.view(i.id()).map(|v| (v, i.alive())))
            .collect();
        let mut out: Vec<InstanceView> = self
            .cv()
            .visible_instances(all)
            .into_iter()
            .filter_map(|v| {
                let id = v.id;
                self.with_queued(Some(v), id)
            })
            .collect();
        let queued: Vec<InstanceId> = self.queued_launches().map(|l| l.id).collect();
        for id in queued {
            if !out.iter().any(|v| v.id == id) {
                out.extend(self.with_queued(None, id));
            }
        }
        out
    }

    fn instance(&self, id: InstanceId) -> Option<InstanceView> {
        self.with_queued(self.view(id).map(|v| self.cv().instance_view(v)), id)
    }

    fn replica(&self, id: ReplicaId) -> Option<ReplicaView> {
        self.visible_replica(id)
    }

    fn role_replicas(&self, role: Role) -> Vec<ReplicaView> {
        let reals: Vec<ReplicaView> = (0..self.d.rt.replicas.len())
            .filter(|&i| self.d.rt.replicas[i].role == role)
            .filter_map(|i| self.real_replica(ReplicaId(i)))
            .collect();
        self.cv().role_replicas(role, reals)
    }

    fn instance_replicas(&self, inst: InstanceId) -> Vec<ExecutionKey> {
        // Every replica of the role: a hidden-dead instance shows its pre-kill replicas, which
        // the real seating no longer lists (`ControllerView` filters by the visible slots).
        let Some(role) = self.d.insts.get(&inst).map(|i| i.role) else { return Vec::new() };
        let reals: Vec<ReplicaView> = (0..self.d.rt.replicas.len())
            .filter(|&i| self.d.rt.replicas[i].role == role)
            .filter_map(|i| self.real_replica(ReplicaId(i)))
            .collect();
        self.cv().instance_replicas(inst, reals).into_iter().map(|v| v.key).collect()
    }

    fn role_epoch(&self, role: Role) -> RoleEpoch {
        let real = self.d.rt.role_epochs.get(&role).copied().unwrap_or(RoleEpoch(0));
        self.cv().role_epoch(role, real)
    }

    fn layouts(&self, role: Role) -> Vec<(LayoutId, usize)> {
        self.d.rt.layouts.get(&role).map_or_else(Vec::new, |v| v.iter().map(|l| (l.id, l.width)).collect())
    }

    fn layout_stages(&self, role: Role, layout: LayoutId) -> Vec<StageInfo> {
        self.d.pp_layout_stage_info(role, layout)
    }

    fn resident_stage(&self, inst: InstanceId) -> Option<(LayoutId, usize)> {
        self.d.pp_resident_of(inst)
    }

    fn replica_kv_bytes(&self, id: ReplicaId) -> u64 {
        if self.cv().hidden_cause_for_replica(id).is_some() {
            // A masked replica shows its pre-loss state; its contexts are gone for real.
            return 0;
        }
        self.d.pp_replica_context_bytes(id)
    }

    fn transaction(&self, role: Role) -> Option<RoleTxnId> {
        self.d.pp_txn_of(role)
    }

    fn planned_placement(&self, role: Role) -> Vec<((String, Market), usize)> {
        self.base_pp_planned_placement(role)
    }

    fn request_progress(&self, r: &RequestId) -> Option<RequestProgress> {
        self.base_request_progress(r)
    }

    fn flow_estimate_s(&self, bytes: u64, src: &Endpoint, dst: &Endpoint) -> Option<f64> {
        self.base_flow_estimate_s(bytes, src, dst)
    }

    fn migration_estimate_s(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<f64> {
        self.base_migration_estimate_s(bytes, src, dst)
    }

    fn migration_after_estimate_s(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<f64> {
        self.base_migration_after_estimate_s(bytes, src, dst)
    }

    fn migration_after_projection(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<(Time, f64)> {
        self.base_migration_after_projection(bytes, src, dst)
    }

    fn migration_copying(&self, req: &RequestId) -> bool {
        self.base_migration_copying(req)
    }

    fn handoff_estimate_s(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<f64> {
        self.base_handoff_estimate_s(bytes, src, dst)
    }

    fn workers(&self, id: ReplicaId) -> Vec<WorkerRef> {
        self.visible_replica(id).map_or_else(Vec::new, |v| v.workers)
    }

    fn worker_requests(&self, w: WorkerRef) -> Vec<RunningView> {
        let real = self.base_worker_requests(w);
        self.cv().worker_requests(w, real)
    }

    fn worker_free_blocks(&self, w: WorkerRef) -> Option<u64> {
        let real = self.base_worker_free_blocks(w);
        let cap = self.d.engine.worker_free_blocks(WorkerId(w.0)).unwrap_or(0);
        self.cv().worker_free_blocks(w, real, cap)
    }

    fn worker_free_seq_slots(&self, w: WorkerRef) -> Option<u32> {
        let real = self.base_worker_free_seq_slots(w);
        let cap = self.d.engine.worker_free_seq_slots(WorkerId(w.0)).unwrap_or(0);
        self.cv().worker_free_seq_slots(w, real, cap)
    }

    fn migration_blocks(&self, req: &RequestId) -> Option<u64> {
        self.base_migration_blocks(req)
    }

    fn migration_bytes(&self, req: &RequestId) -> Option<u64> {
        self.base_migration_bytes(req)
    }

    fn prefill_estimate_s(&self, tokens: u32, w: WorkerRef) -> Option<f64> {
        self.base_prefill_estimate_s(tokens, w)
    }

    fn decode_step_estimate_s(&self, w: WorkerRef) -> Option<f64> {
        self.base_decode_step_estimate_s(w)
    }

    fn expected_commits_per_pass(&self, w: WorkerRef) -> Option<f64> {
        self.base_expected_commits_per_pass(w)
    }

    fn worker_gpus(&self, w: WorkerRef) -> Option<u32> {
        self.base_worker_gpus(w)
    }

    fn kv_bytes_for_tokens(&self, w: WorkerRef, tokens: u32) -> Option<u64> {
        self.base_kv_bytes_for_tokens(w, tokens)
    }

    fn oracle_target_output_tokens(&self, req: &RequestId) -> Option<u32> {
        self.base_oracle_target_output_tokens(req)
    }

    fn reconfigure(&mut self, plan: Plan) -> Result<PlanTicket, ActionError> {
        self.check_plan_visible(&plan)?;
        let mut plan = plan;
        // A later plan of this callback for the same replica supersedes an earlier one not yet
        // applied (e.g. an on-demand follow-up for a refused spot slot): the earlier plan's
        // launches the new one keeps a reservation on carry over, the rest are freed, and the
        // earlier plan's ticket gets the new plan's outcome. An identical plan supersedes
        // nothing: it competes, and the second is rejected as stale when applied.
        let mut carried: BTreeMap<(usize, usize), LaunchAction> = BTreeMap::new();
        let mut superseded = None;
        if let [ReplicaPlan { target: ReplicaTarget::Existing(key), .. }] = plan.replicas.as_slice() {
            let key = *key;
            let earlier = self.actions.iter().rposition(|a| {
                matches!(a, Action::Reconfigure(_, p, _)
                    if matches!(p.replicas.as_slice(), [r] if r.target == ReplicaTarget::Existing(key)))
            });
            let earlier = earlier.filter(|&pos| !matches!(&self.actions[pos], Action::Reconfigure(_, p, _) if *p == plan));
            if let Some(pos) = earlier {
                let Action::Reconfigure(old_id, _, old_launches) = self.actions.remove(pos) else { unreachable!() };
                let mut old: BTreeMap<InstanceId, LaunchAction> =
                    old_launches.into_iter().filter_map(|l| l.launch).map(|l| (l.id, l)).collect();
                for (r, rp) in plan.replicas.iter_mut().enumerate() {
                    for (s, slot) in rp.slots.iter_mut().enumerate() {
                        let SlotTarget::KeepReservation(id) = *slot else { continue };
                        if let Some(l) = old.remove(&id) {
                            *slot = SlotTarget::Launch(LaunchRequest {
                                role: l.role,
                                instance_type: l.pool.instance_type.clone(),
                                market: l.market,
                                standby: false,
                                weights_resident: l.weights_resident,
                                purpose: l.purpose,
                            });
                            carried.insert((r, s), l);
                        }
                    }
                }
                for l in old.into_values() {
                    self.d.slots.free(&l.pool, l.key_ns, l.slot);
                }
                superseded = Some(old_id);
            }
        }
        let mut launches = Vec::new();
        let mut reserved = Vec::new();
        for (r, rp) in plan.replicas.iter().enumerate() {
            for (s, slot) in rp.slots.iter().enumerate() {
                if let Some(l) = carried.remove(&(r, s)) {
                    reserved.push(PlanLaunch { replica: r, slot: s, launch: Some(l), refused_until: None });
                    continue;
                }
                let SlotTarget::Launch(req) = slot else { continue };
                let outcome = self.reserve_launch(req.clone());
                let refused_until = match outcome {
                    LaunchOutcome::Unavailable { until } => Some(until),
                    _ => None,
                };
                let launch = match outcome {
                    LaunchOutcome::Unavailable { .. } => None,
                    _ => match self.actions.pop() {
                        Some(Action::Launch(l)) => Some(l),
                        _ => unreachable!("an accepted launch queues its action"),
                    },
                };
                launches.push((r, s, outcome));
                reserved.push(PlanLaunch { replica: r, slot: s, launch, refused_until });
            }
        }
        let keys: Vec<Option<ExecutionKey>> = plan
            .replicas
            .iter()
            .map(|p| match p.target {
                ReplicaTarget::Existing(key) => Some(key),
                ReplicaTarget::New => None,
            })
            .collect();
        let id = self.d.pp_action_id(&keys);
        if let Some(old) = superseded {
            self.d.rt.superseded.insert(id, old);
        }
        self.actions.push(Action::Reconfigure(id, plan, reserved));
        Ok(PlanTicket { id, launches })
    }

    fn launch_standby(&mut self, mut r: LaunchRequest) -> LaunchOutcome {
        r.standby = true;
        self.reserve_launch(r)
    }

    fn drain_replica(&mut self, key: ExecutionKey) {
        self.actions.push(Action::DrainReplica(key));
    }

    fn kill_workers(&mut self, key: ExecutionKey) {
        self.actions.push(Action::KillReplica(key));
    }

    fn terminate(&mut self, inst: InstanceId) {
        self.base_terminate(inst)
    }

    fn resubmit(&mut self, reqs: &[RequestId], at: Time) {
        self.base_resubmit(reqs, at)
    }

    fn drop_requests(&mut self, reqs: &[RequestId]) {
        // Ids still held for an undetected loss are skipped (that loss replays them).
        let eligible: Vec<RequestId> = reqs
            .iter()
            .filter(|req| self.d.buf.index.get(*req).is_none_or(|&i| !self.d.loss_has_hold(i)))
            .cloned()
            .collect();
        if !eligible.is_empty() {
            self.base_drop_requests(&eligible)
        }
    }

    fn set_timer(&mut self, t: Time, tag: u64) {
        self.base_set_timer(t, tag)
    }

    fn migrate(&mut self, req: &RequestId, dst: WorkerRef) -> MigrationId {
        self.base_migrate(req, dst)
    }

    fn cancel_migration(&mut self, id: MigrationId) {
        self.base_cancel_migration(id)
    }

    fn evict(&mut self, req: &RequestId) {
        self.base_evict(req)
    }

    fn note(&mut self, n: PolicyNote) {
        self.base_note(n)
    }

    fn fail(&mut self, msg: String) {
        self.base_fail(msg)
    }
}
