//! The replica runtime (spec §2(d)): one lifecycle for every replica width `W >= 1`.
//!
//! A physical [`Inst`] boots once; logical [`Replica`]s bind to it through member slots
//! (packed width-1 replicas hold disjoint GPU slices of one instance, a width-`P` replica spans
//! `P` instances). Each replica execution runs `bind -> member weight loads -> init barrier ->
//! attach -> activation at the start fence`. Physical boot, execution readiness and replay have
//! separate owners so a loss can invalidate each without advancing the others. Loss and
//! detection bookkeeping lives in `loss.rs` (masked for policies by `view.rs`); the callbacks a role hears are chosen in
//! `callbacks.rs`.

use spotlab_core::{
    Cutover, ExecutionKey, LayoutId, PlanScope, ActionError, ActionId, ActionOutcome,
    Plan, RetirementKind, ReplicaTarget, RoleEpoch, SlotOccupancy,
    SlotTarget,
};

use super::ctx::{LaunchAction, PlanLaunch};
use super::instances::{LayoutSpec, MemberKey, MemberSlot};
use super::readout::{MemberRow, PipeEnd, ReplicaEventRec, RoleDetectStats, RoleReplicaSummary, RuntimeReadout};
use super::*;

#[path = "reshard.rs"]
mod reshard;
pub(super) use reshard::{ReshardStats, ReshardTxn};

/// Old name of [`ReloadMode`](super::readout::ReloadMode).
pub use super::readout::ReloadMode as PpReload;

/// A resolved PP role layout (stage weights and timing from package 3): the input the
/// runtime's [`LayoutSpec`]s of a width-`P` role are built from.
#[derive(Clone, Debug)]
pub struct PpRoleSpec {
    pub layout: LayoutId,
    pub gpus_per_member: u32,
    pub stages: Vec<WeightLoad>,
    pub restart_s: f64,
    pub reload: PpReload,
    pub local_bytes_per_s: Option<f64>,
    pub deserialize_bytes_per_s: f64,
    /// The loader retains a local checkpoint after a successful remote load.
    pub retain_checkpoints: bool,
    /// Prevalidated narrower layouts (pp.md §6.5 "Restart smaller on survivors"),
    /// strictly decreasing width. Empty unless the policy shrinks.
    pub shrinks: Vec<PpShrinkSpec>,
    /// `pp_spotserve` (pp.md §6.5, option (b)): the re-shard inputs. `None` for other policies.
    pub reshard: Option<PpReshardSpec>,
}

/// Inputs of the SpotServe-style role-wide re-shard (pp.md §6.5, option (b)).
#[derive(Clone, Debug)]
pub struct PpReshardSpec {
    /// `spotserve_init_s`: reconfiguration setup after the last member's load.
    pub init_s: f64,
    /// Decoder layers and resident weight bytes per stage of every layout of the role.
    pub stages: BTreeMap<LayoutId, Vec<spotlab_core::StageInfo>>,
    /// Usable HBM per member (`(HBM × utilization − workspace) × TP`) for the staging check;
    /// `None` leaves staging unchecked (fixtures).
    pub member_capacity_bytes: Option<u64>,
    /// The NIC protocol of node-to-node re-shard legs, resolved with `flow_cap_bytes_per_s`
    /// (`None`: the NICs' migration, else hand-off, protocol).
    pub flow_protocol: Option<String>,
    /// KV capacity (logical bytes) of each layout's engine: a target's contexts must fit.
    pub kv_capacity: BTreeMap<LayoutId, u64>,
    /// Per-flow cap of peer weight copies and KV legs (the transport's single-flow limit × TP).
    pub flow_cap_bytes_per_s: Option<f64>,
}

/// One prevalidated narrower layout of a PP role: its id and per-stage loads.
#[derive(Clone, Debug)]
pub struct PpShrinkSpec {
    pub layout: LayoutId,
    pub stages: Vec<WeightLoad>,
}

impl PpRoleSpec {
    /// Every layout of the role with its width, planned first.
    pub fn layouts(&self) -> Vec<(LayoutId, usize)> {
        std::iter::once((self.layout, self.stages.len()))
            .chain(self.shrinks.iter().map(|s| (s.layout, s.stages.len())))
            .collect()
    }
}

/// The engine attachment of one execution: its worker's placement (kept after the worker
/// leaves, for attribution of late reports).
#[derive(Clone)]
pub(crate) struct Attachment {
    pub key: ExecutionKey,
    pub role: Role,
    pub layout: LayoutId,
    pub members: Vec<ReplicaMember>,
}

/// A booted instance whose bound members should start loading (physical generation `gen`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct LoadIntent {
    instance: InstanceId,
    gen: u64,
}

/// Replica membership and lifecycle state of a run (spec §2(d)).
#[derive(Default)]
pub(crate) struct ReplicaRuntime {
    pub replicas: Vec<Replica>,
    pub role_epochs: BTreeMap<Role, RoleEpoch>,
    /// Per role, its layouts with the planned one at index 0.
    pub layouts: BTreeMap<Role, Vec<LayoutSpec>>,
    /// Every engine attachment by worker (retained after removal).
    pub worker_to_exec: BTreeMap<WorkerId, Attachment>,
    /// Executions installed on each instance (packed width-1 instances have up to k).
    pub member_to_execs: BTreeMap<InstanceId, BTreeSet<ExecutionKey>>,
    /// Member slots reserved on each instance by stopped or starting executions.
    pub reservations: BTreeMap<InstanceId, Vec<MemberKey>>,
    /// Driver flows each instance sources (re-shard legs), by flow id.
    pub flows_by_donor: BTreeMap<InstanceId, BTreeSet<String>>,
    /// Attached, ready executions waiting for the start fence.
    pub pending_activations: BTreeMap<ExecutionKey, WorkerId>,
    sources: BTreeMap<InstanceId, BTreeSet<MemberKey>>,
    #[cfg(test)]
    pub source_fixture: BTreeMap<(Role, usize), InstanceId>,
    drains: BTreeSet<ExecutionKey>,
    loads: BTreeSet<LoadIntent>,
    next_action: u64,
    /// Each target replica's revision at the call (`None` for a new replica), plan order.
    action_revision: BTreeMap<ActionId, Vec<Option<u64>>>,
    pub action_results: VecDeque<(ActionId, ActionOutcome)>,
    /// A plan → the earlier plan of the same callback it superseded (which gets its outcome).
    pub superseded: BTreeMap<ActionId, ActionId>,
    dispatching_actions: bool,
    pub collecting: bool,
    pub events: Vec<ReplicaEventRec>,
    /// SPOTLAB: PP recovery (b). The in-flight role-wide re-shard (one per run: one role).
    pub(super) txn: Option<ReshardTxn>,
    next_txn: u64,
    /// SPOTLAB: PP recovery (b). Re-shard totals by role (`summary.pp.<role>.spotserve`).
    pub(super) ss: BTreeMap<Role, ReshardStats>,
    /// The warm fleet per PP role: its replica count and member devices per (zone, market)
    /// (`pp_spotserve`'s planned placement and the `spotserve` summary baseline).
    pub(super) warm: BTreeMap<Role, (usize, BTreeMap<(String, Market), usize>)>,
}

impl ReplicaRuntime {
    pub fn layout(&self, role: Role, id: LayoutId) -> Option<&LayoutSpec> {
        self.layouts.get(&role)?.iter().find(|l| l.id == id)
    }

    pub fn planned(&self, role: Role) -> &LayoutSpec {
        &self.layouts[&role][0]
    }

    pub fn reserved(&self, id: InstanceId) -> &[MemberKey] {
        self.reservations.get(&id).map_or(&[], Vec::as_slice)
    }

    /// The (first) execution installed on `id`.
    pub fn owner(&self, id: InstanceId) -> Option<ExecutionKey> {
        self.member_to_execs.get(&id).and_then(|s| s.first().copied())
    }
}

impl Driver {
    /// Builds every role's layouts and epoch (W = 1 roles get a width-1 planned layout whose
    /// init is `lifecycle.init_s`).
    pub(super) fn rt_init_roles(&mut self) -> Result<(), String> {
        for spec in self.p.roles.clone() {
            if !(spec.detect_s.is_finite() && spec.detect_s >= 0.0) {
                return Err(format!("invalid detect_s for {}", spec.role));
            }
            let layouts = if let Some(pp) = &spec.pp {
                if spec.replicas_per_instance != 1
                    || pp.stages.is_empty()
                    || pp.gpus_per_member == 0
                    || !(pp.restart_s.is_finite() && pp.restart_s >= 0.0)
                    || pp.local_bytes_per_s.is_some_and(|r| !r.is_finite() || r <= 0.0)
                    || pp.deserialize_bytes_per_s.is_nan()
                    || pp.deserialize_bytes_per_s <= 0.0
                {
                    return Err(format!("invalid PP layout or restart parameters for {}", spec.role));
                }
                let mk = |id: LayoutId, stages: &[WeightLoad]| LayoutSpec {
                    id,
                    width: stages.len(),
                    gpus_per_member: pp.gpus_per_member,
                    stages: stages.to_vec(),
                    init_s: pp.restart_s,
                    reload: pp.reload,
                    local_bytes_per_s: pp.local_bytes_per_s,
                    deser_bytes_per_s: pp.deserialize_bytes_per_s,
                    retain_checkpoints: pp.retain_checkpoints,
                    stage_info: pp
                        .reshard
                        .as_ref()
                        .and_then(|r| r.stages.get(&id).cloned())
                        .unwrap_or_default(),
                };
                std::iter::once(mk(pp.layout, &pp.stages))
                    .chain(pp.shrinks.iter().map(|s| mk(s.layout, &s.stages)))
                    .collect()
            } else {
                vec![LayoutSpec {
                    id: LayoutId(spec.il_pool as u64),
                    width: 1,
                    gpus_per_member: 0,
                    stages: vec![spec.load.clone()],
                    init_s: self.p.lifecycle.init_s,
                    reload: PpReload::RemoteAll,
                    local_bytes_per_s: None,
                    deser_bytes_per_s: f64::INFINITY,
                    retain_checkpoints: false,
                    stage_info: Vec::new(),
                }]
            };
            self.rt.layouts.insert(spec.role, layouts);
            self.rt.role_epochs.insert(spec.role, RoleEpoch(0));
        }
        Ok(())
    }

    fn rt_new_replica(&mut self, role: Role, market: Market, layout: LayoutId) -> ExecutionKey {
        let width = self.rt.layout(role, layout).expect("known layout").width;
        let id = ReplicaId(self.rt.replicas.len());
        self.rt.replicas.push(Replica::new(id, role, market, layout, width));
        self.rt.replicas[id.0].key()
    }

    fn replica(&self, key: ExecutionKey) -> &Replica {
        &self.rt.replicas[key.replica.0]
    }

    fn replica_mut(&mut self, key: ExecutionKey) -> &mut Replica {
        &mut self.rt.replicas[key.replica.0]
    }

    /// The warm-start fleet: every initial engine worker becomes one serving replica over its
    /// member nodes; instances map onto nodes in order. Standbys are booted, unassigned
    /// instances on reserved nodes.
    pub(crate) fn rt_setup_fleet(&mut self, active: BTreeMap<Role, Vec<InstanceId>>) -> Result<(), String> {
        for spec in self.p.roles.clone() {
            let ids = active.get(&spec.role).cloned().unwrap_or_default();
            let planned = self.rt.planned(spec.role).clone();
            let mut placed: Vec<(WorkerId, Vec<usize>)> = Vec::new();
            {
                let g = self.engine.memory();
                let g = g.lock().unwrap();
                for (worker, state) in self.engine.pool_members(spec.il_pool) {
                    if state != WorkerState::Active {
                        return Err(format!("role {}: warm worker {worker} is not active", spec.role));
                    }
                    let nodes = if planned.width > 1 {
                        g.member_nodes(worker.0 as usize)
                            .filter(|n| n.len() == planned.width)
                            .ok_or_else(|| format!("PP worker {worker} has no ordered member nodes"))?
                            .to_vec()
                    } else {
                        vec![g.node_of(worker.0 as usize)]
                    };
                    placed.push((worker, nodes));
                }
            }
            // Instances in order onto distinct nodes in order of first use.
            let mut node_inst: BTreeMap<usize, InstanceId> = BTreeMap::new();
            let mut next = ids.iter();
            let mut per_node: BTreeMap<usize, usize> = BTreeMap::new();
            for (_, nodes) in &placed {
                for &n in nodes {
                    *per_node.entry(n).or_default() += 1;
                    if !node_inst.contains_key(&n) {
                        let Some(&id) = next.next() else {
                            return Err(format!("role {}: more warm nodes than instances", spec.role));
                        };
                        node_inst.insert(n, id);
                    }
                }
            }
            let rpi = spec.replicas_per_instance as usize;
            if node_inst.len() != ids.len() || per_node.values().any(|&k| k != rpi) {
                return Err(format!(
                    "role {}: engine has {} workers on {} nodes {:?}, expected {} instances x {rpi} \
                     replicas (IL gpus_per_node must equal the instance's GPUs)",
                    spec.role,
                    placed.len(),
                    per_node.len(),
                    per_node.values().collect::<Vec<_>>(),
                    ids.len()
                ));
            }
            for (worker, nodes) in placed {
                let members: Vec<InstanceId> = nodes.iter().map(|n| node_inst[n]).collect();
                let market = self.insts[&members[0]].phys.market;
                if members.iter().any(|id| self.insts[id].phys.market != market) {
                    return Err(format!("PP role {}: invalid warm group or mixed market", spec.role));
                }
                let key = self.rt_new_replica(spec.role, market, planned.id);
                if spec.pp.is_some() {
                    let warm = self.rt.warm.entry(spec.role).or_default();
                    warm.0 += 1;
                    for id in &members {
                        let zone = self.insts[id].phys.slot.pool.zone.clone();
                        *warm.1.entry((zone, market)).or_default() += 1;
                    }
                }
                for (slot, (&id, &node)) in members.iter().zip(&nodes).enumerate() {
                    let inst = self.insts.get_mut(&id).unwrap();
                    inst.node = Some(node);
                    inst.booted = true;
                    if planned.local_bytes_per_s.is_some() {
                        inst.checkpoints.insert((planned.id, slot));
                    }
                    inst.resident_stage = Some((planned.id, slot));
                    self.rt_install(id, key);
                }
                self.replica_mut(key).state = ReplicaState::Reconfiguring;
                self.rt_attach_record(key, worker, members.clone());
                self.replica_mut(key).state = ReplicaState::Serving;
                self.rt_event(key, "joined", Some(worker), members);
            }
            if spec.pp.is_some()
                && self.insts.values().any(|i| i.role == spec.role && i.standby && i.phys.weights_resident)
            {
                return Err(format!("PP role {}: standby cannot have resident weights", spec.role));
            }
        }
        let standby: Vec<InstanceId> = self.insts.values().filter(|i| i.standby).map(Inst::id).collect();
        for id in standby {
            let node = self.engine.reserve_node(self.insts[&id].pool_id)?;
            let inst = self.insts.get_mut(&id).unwrap();
            inst.node = Some(node);
            inst.booted = true;
        }
        Ok(())
    }

    /// Installs execution `key` on instance `id` (an attached or loading member), taking the
    /// lowest free GPU slice.
    fn rt_install(&mut self, id: InstanceId, key: ExecutionKey) {
        if !self.rt.member_to_execs.entry(id).or_default().insert(key) {
            return;
        }
        let slices = &mut self.insts.get_mut(&id).unwrap().gpu_slices;
        match slices.iter().position(Option::is_none) {
            Some(i) => slices[i] = Some(key),
            None => slices.push(Some(key)),
        }
    }

    /// Removes every installation of execution `key`.
    fn rt_uninstall(&mut self, key: ExecutionKey) {
        let insts: Vec<InstanceId> = self
            .rt
            .member_to_execs
            .iter()
            .filter(|(_, s)| s.contains(&key))
            .map(|(&id, _)| id)
            .collect();
        for id in insts {
            let set = self.rt.member_to_execs.get_mut(&id).unwrap();
            set.remove(&key);
            if set.is_empty() {
                self.rt.member_to_execs.remove(&id);
            }
            for s in &mut self.insts.get_mut(&id).unwrap().gpu_slices {
                if *s == Some(key) {
                    *s = None;
                }
            }
        }
    }

    /// Executions installed on `id` that are still current.
    pub(super) fn rt_execs_on(&self, id: InstanceId) -> Vec<ExecutionKey> {
        self.rt
            .member_to_execs
            .get(&id)
            .into_iter()
            .flatten()
            .copied()
            .filter(|&k| self.rt_current(k))
            .collect()
    }

    /// Live engine workers of the current executions on `id`, in slice order.
    pub(super) fn inst_workers(&self, id: InstanceId) -> Vec<WorkerId> {
        let Some(inst) = self.insts.get(&id) else { return Vec::new() };
        inst.gpu_slices
            .iter()
            .flatten()
            .filter(|&&k| self.rt_current(k))
            .filter_map(|&k| self.replica(k).worker)
            .filter(|&w| self.engine.worker_state(w).is_some())
            .collect()
    }

    fn rt_members(&self, key: ExecutionKey, worker: WorkerId, ids: &[InstanceId]) -> Vec<ReplicaMember> {
        let r = self.replica(key);
        let layout = self.rt.layout(r.role, r.layout).expect("layout");
        let gpus = if layout.width == 1 {
            self.engine.worker_gpus(worker).unwrap_or(1)
        } else {
            layout.gpus_per_member
        };
        ids.iter()
            .map(|&instance| {
                let slice = self.insts[&instance].gpu_slices.iter().position(|s| *s == Some(key)).unwrap_or(0)
                    as u32;
                ReplicaMember { instance, gpu_slots: (slice * gpus..(slice + 1) * gpus).collect() }
            })
            .collect()
    }

    fn rt_attach_record(&mut self, key: ExecutionKey, worker: WorkerId, ids: Vec<InstanceId>) {
        let members = self.rt_members(key, worker, &ids);
        let r = self.replica_mut(key);
        r.worker = Some(worker);
        r.members = members.clone();
        let (role, layout) = (r.role, r.layout);
        self.rt.worker_to_exec.insert(worker, Attachment { key, role, layout, members });
        for &id in &ids {
            self.insts.get_mut(&id).unwrap().il_workers.push(worker.0);
        }
        self.obs_register(ids[0], &[worker.0]);
        self.rt_event(key, "attached", Some(worker), ids);
    }
    /// Slot occupancy of replica `id` (spec §2(f)): attached members, pending launches and
    /// reservations, vacant slots.
    fn rt_slots(&self, id: ReplicaId) -> Option<Vec<SlotOccupancy>> {
        let r = self.rt.replicas.get(id.0)?;
        let gpus = self.rt.layout(r.role, r.layout).map_or(0, |l| l.gpus_per_member);
        Some(
            r.slots
                .iter()
                .enumerate()
                .map(|(slot, s)| {
                    if let Some(instance) = s.occupant {
                        if s.attached {
                            SlotOccupancy::Attached(ReplicaMember { instance, gpu_slots: (0..gpus).collect() })
                        } else {
                            SlotOccupancy::PendingLaunch(instance)
                        }
                    } else if r.state == ReplicaState::Serving {
                        r.members.get(slot).cloned().map_or(SlotOccupancy::Vacant, SlotOccupancy::Attached)
                    } else if let Some(m) = r.members.get(slot).filter(|m| {
                        // A stopped replica's noticed member that is still alive stays visible
                        // (the policy waits for its loss or replaces it now); its kill then
                        // names this replica as the repair target (`Victim.seated`).
                        r.state == ReplicaState::Orphaned
                            && self.insts.get(&m.instance).is_some_and(|i| i.alive() && i.noticed.is_some() && !i.standby)
                    }) {
                        SlotOccupancy::Attached(m.clone())
                    } else {
                        SlotOccupancy::Vacant
                    }
                })
                .collect(),
        )
    }

    /// The memory-graph endpoint of `id` for policy flows: the GPU of its width-1 replica's
    /// worker when it has one (same-node copies and per-GPU links depend on it), else its node.
    pub(super) fn rt_flow_endpoint(&self, id: InstanceId) -> Option<IlEndpoint> {
        let width1 = self.rt_execs_on(id).first().is_some_and(|&k| self.replica(k).slots.len() == 1);
        if width1 {
            if let Some(w) = self.inst_workers(id).first() {
                return Some(IlEndpoint::Gpu(w.0 as usize));
            }
        }
        self.insts.get(&id)?.node.map(IlEndpoint::Node)
    }

    pub(super) fn rt_current(&self, key: ExecutionKey) -> bool {
        self.rt.replicas.get(key.replica.0).is_some_and(|r| r.key() == key)
    }

    pub(super) fn rt_available(&self, id: InstanceId) -> bool {
        self.insts.get(&id).is_some_and(|i| i.alive() && i.noticed.is_none())
    }

    pub(super) fn rt_event(
        &mut self,
        key: ExecutionKey,
        transition: &'static str,
        worker: Option<WorkerId>,
        members: Vec<InstanceId>,
    ) -> usize {
        let r = &self.rt.replicas[key.replica.0];
        let attached = worker.and_then(|w| self.rt.worker_to_exec.get(&w));
        self.rt.events.push(ReplicaEventRec {
            time: self.now,
            key,
            role: r.role,
            transition,
            state: r.state,
            // The actual P of the execution the event describes (a re-slot changes it).
            width: attached.map_or(r.slots.len(), |s| s.members.len()),
            layout: attached.map_or(r.layout, |s| s.layout),
            worker: worker.map(|w| w.0),
            members,
            // Set at detection, from the cause's `ReplicaLost` ("invalidated" rows).
            failure: None,
        });
        self.rt.events.len() - 1
    }

    // ---------------------------------------------------------------------------------------
    // plans (replica-keyed actions)

    pub(super) fn plan_action_id(&mut self, keys: &[Option<ExecutionKey>]) -> ActionId {
        let id = ActionId(self.rt.next_action);
        self.rt.next_action += 1;
        let revisions =
            keys.iter().map(|k| k.and_then(|k| self.rt.replicas.get(k.replica.0)).map(|r| r.revision)).collect();
        self.rt.action_revision.insert(id, revisions);
        id
    }

    fn rt_action_current(&self, key: ExecutionKey, revision: Option<u64>) -> Result<(), ActionError> {
        if !self.rt_current(key) || revision != Some(self.replica(key).revision) {
            return Err(ActionError::StaleGeneration);
        }
        Ok(())
    }

    /// The member slots of `id` left for executions other than `key`: `k` for a packed
    /// width-1 role, else 1 (reservations and installed executions count once each).
    fn rt_free_seats(&self, id: InstanceId, key: Option<ExecutionKey>, width: usize) -> usize {
        let k = if width == 1 { self.role_spec(self.insts[&id].role).map_or(1, |s| s.replicas_per_instance) } else { 1 };
        let mut others: BTreeSet<ExecutionKey> =
            self.rt.reserved(id).iter().map(|m| m.execution).filter(|e| Some(*e) != key).collect();
        others.extend(self.rt.member_to_execs.get(&id).into_iter().flatten().filter(|e| Some(**e) != key));
        (k as usize).saturating_sub(others.len())
    }

    /// A replica-keyed plan of any width (launches reserved at the call; packed width-1 seats;
    /// `PromoteStandby`).
    fn validate_plan(&self, plan: &Plan, revision: Option<u64>) -> Result<Market, ActionError> {
        use ActionError::*;
        if let PlanScope::RoleWide { expected, .. } = &plan.scope {
            // Role-wide plans go through `apply_rolewide` (pp_spotserve only).
            return Err(if *expected != self.rt.role_epochs[&plan.role] { StaleRoleEpoch } else { Unsupported });
        }
        if plan.cutover != Cutover::WhenStopped {
            return Err(Unsupported);
        }
        let [target] = plan.replicas.as_slice() else {
            return Err(InvalidPlan);
        };
        let spec = self.role_spec(plan.role).unwrap();
        let planned = self.rt.planned(plan.role).id;
        let width = self.rt.layout(plan.role, target.layout).ok_or(InvalidPlan)?.width;
        if target.slots.len() != width {
            return Err(InvalidPlan);
        }
        let existing = match target.target {
            // Planned fleets and new replicas use the planned shape only.
            ReplicaTarget::New if target.layout != planned => return Err(InvalidPlan),
            ReplicaTarget::New => None,
            ReplicaTarget::Existing(key) => {
                self.rt_action_current(key, revision)?;
                let r = self.replica(key);
                if r.role != plan.role || r.state == ReplicaState::Retired {
                    return Err(InvalidPlan);
                }
                // `WhenStopped` plans on a serving replica are staged (its seats reserved,
                // authorized when it stops), as for a draining one. A plan may fill the vacant
                // slots of a replica being built (a standby assignment): its reservations are
                // kept as they are.
                let fills = r.layout == target.layout
                    && r.slots.iter().zip(&target.slots).all(|(s, t)| match (s.occupant, t) {
                        (Some(o), SlotTarget::KeepReservation(id) | SlotTarget::Use(id)) => o == *id,
                        (Some(_), _) => false,
                        (None, _) => true,
                    });
                if r.authorized && !fills {
                    return Err(Conflict);
                }
                if r.layout != target.layout {
                    return self.validate_relayout(plan, key, spec.instance_type.as_str());
                }
                Some((key, r))
            }
        };
        // The plan's slots set the replica's market (one per replica): an on-demand fallback
        // launch or an on-demand standby re-markets a spot replica.
        let mut market = None;
        let mut used = BTreeSet::new();
        // A plan for a stopped replica decides every slot: a survivor's reservation carried
        // over from the stop (`rt_settle_loss`) yields to a launch, a promotion or a vacancy.
        let overridable = existing.is_some_and(|(_, r)| r.state == ReplicaState::Orphaned);
        for (slot, target) in target.slots.iter().enumerate() {
            let prior = existing.and_then(|(_, r)| r.slots[slot].occupant);
            let blocking = prior.filter(|_| !overridable);
            let current = existing.and_then(|(_, r)| {
                (r.state == ReplicaState::Serving).then(|| r.members.get(slot)).flatten().map(|m| m.instance)
            });
            let wanted_market = match target {
                SlotTarget::Vacant => {
                    if blocking.is_some() {
                        return Err(Conflict);
                    }
                    continue;
                }
                SlotTarget::Launch(launch) => {
                    if launch.role != plan.role
                        || launch.instance_type != spec.instance_type
                        || launch.standby
                        || launch.weights_resident
                    {
                        return Err(InvalidPlan);
                    }
                    if blocking.is_some() || current.is_some_and(|id| self.rt_available(id)) {
                        return Err(Conflict);
                    }
                    launch.market
                }
                SlotTarget::PromoteStandby(id) => {
                    let inst = self
                        .insts
                        .get(id)
                        // A standby, or one an earlier plan already promoted for a packed neighbour.
                        .filter(|i| i.role == plan.role && i.booted && self.rt_available(*id))
                        .filter(|i| i.standby || i.promote_applied_s.is_some())
                        .ok_or(UnavailableTarget)?;
                    if !used.insert(*id)
                        || blocking.is_some()
                        || current.is_some_and(|old| self.rt_available(old))
                        || self.rt_free_seats(*id, existing.map(|(k, _)| k), width) == 0
                    {
                        return Err(Conflict);
                    }
                    inst.phys.market
                }
                SlotTarget::KeepReservation(id) | SlotTarget::Use(id) if width == 1 => {
                    // Packed width-1 seats: a live instance of the role with a free seat.
                    let inst = self
                        .insts
                        .get(id)
                        .filter(|i| i.role == plan.role && !i.standby && self.rt_available(*id))
                        .ok_or(UnavailableTarget)?;
                    let key = existing.map(|(k, _)| k);
                    let ours = key.is_some_and(|k| {
                        self.rt.reserved(*id).iter().any(|m| m.execution == k)
                            || self.rt.member_to_execs.get(id).is_some_and(|s| s.contains(&k))
                    });
                    if !used.insert(*id)
                        || prior.is_some_and(|other| other != *id)
                        || (!ours && self.rt_free_seats(*id, key, width) == 0)
                    {
                        return Err(Conflict);
                    }
                    inst.phys.market
                }
                SlotTarget::KeepReservation(id) | SlotTarget::Use(id) => {
                    let inst = self
                        .insts
                        .get(id)
                        .filter(|i| i.role == plan.role && self.rt_available(*id))
                        .ok_or(InvalidPlan)?;
                    if !used.insert(*id)
                        || prior.is_some_and(|other| other != *id)
                        || current.is_some_and(|old| old != *id && self.rt_available(old))
                    {
                        return Err(Conflict);
                    }
                    if self.rt.reserved(*id).iter().any(|res| {
                        !existing.is_some_and(|(key, _)| res.execution == key && res.slot == slot)
                    }) {
                        return Err(Conflict);
                    }
                    if let Some(owner) = self.rt.owner(*id) {
                        // Installed for this execution: its attached member, or the slot's own
                        // occupant while it is being built.
                        if !existing.is_some_and(|(key, r)| {
                            owner == key
                                && (r.members.get(slot).is_some_and(|m| m.instance == *id) || prior == Some(*id))
                        }) {
                            return Err(Conflict);
                        }
                    }
                    if matches!(target, SlotTarget::KeepReservation(_)) && prior != Some(*id) {
                        return Err(InvalidPlan);
                    }
                    if matches!(target, SlotTarget::Use(_))
                        && (!inst.booted
                            || (!inst.standby && prior != Some(*id) && self.rt.owner(*id).is_none()))
                    {
                        return Err(InvalidPlan);
                    }
                    inst.phys.market
                }
            };
            if market.replace(wanted_market).is_some_and(|m| m != wanted_market) {
                return Err(InvalidPlan);
            }
        }
        market.or(existing.map(|(_, r)| r.market)).ok_or(InvalidPlan)
    }

    /// SPOTLAB: PP recovery (pp.md §6.5 "Restart smaller on survivors"). A plan that changes a
    /// stopped replica's layout (shrink to P' < P, or restore to P) re-slots its members: the
    /// new engine re-splits the layers, so slot indexes carry no stage identity across it.
    /// `Use` names a survivor this execution reserved (any old slot) or a booted, unassigned
    /// standby; `Launch` fills a slot; `KeepReservation` is not meaningful and is rejected.
    /// Old reservations the plan drops must be booted (they are released, still billed).
    fn validate_relayout(&self, plan: &Plan, key: ExecutionKey, instance_type: &str) -> Result<Market, ActionError> {
        use ActionError::*;
        let r = self.replica(key);
        if r.state != ReplicaState::Orphaned {
            return Err(Conflict);
        }
        let mut used = BTreeSet::new();
        for target in &plan.replicas[0].slots {
            match target {
                SlotTarget::Vacant => {}
                SlotTarget::KeepReservation(id) | SlotTarget::PromoteStandby(id) => {
                    // A booted standby promoted into the new layout, or an instance already
                    // reserved for this execution (its replacement), kept.
                    let promote = matches!(target, SlotTarget::PromoteStandby(_));
                    let inst = self
                        .insts
                        .get(id)
                        .filter(|i| i.role == plan.role && self.rt_available(*id))
                        .filter(|i| if promote { i.standby && i.booted } else { !i.standby })
                        .ok_or(UnavailableTarget)?;
                    if inst.phys.market != r.market {
                        return Err(InvalidPlan);
                    }
                    if !used.insert(*id) || self.rt.member_to_execs.get(id).is_some_and(|e| e.iter().any(|k| *k != key)) {
                        return Err(Conflict);
                    }
                    let reserved = self.rt.reserved(*id);
                    if reserved.iter().any(|res| res.execution != key) || (!promote && reserved.is_empty()) {
                        return Err(Conflict);
                    }
                }
                SlotTarget::Launch(launch) => {
                    if launch.role != plan.role
                        || launch.instance_type != instance_type
                        || launch.standby
                        || launch.weights_resident
                        || launch.market != r.market
                    {
                        return Err(InvalidPlan);
                    }
                }
                SlotTarget::Use(id) => {
                    let inst = self
                        .insts
                        .get(id)
                        .filter(|i| i.role == plan.role && i.booted && self.rt_available(*id))
                        .ok_or(InvalidPlan)?;
                    if inst.phys.market != r.market {
                        return Err(InvalidPlan);
                    }
                    if !used.insert(*id) || self.rt.member_to_execs.contains_key(id) {
                        return Err(Conflict);
                    }
                    match self.rt.reserved(*id).first() {
                        Some(res) if res.execution == key => {}
                        Some(_) => return Err(Conflict),
                        None if inst.standby => {}
                        None => return Err(InvalidPlan),
                    }
                }
            }
        }
        if r.slots.iter().any(|s| s.occupant.is_some_and(|id| !used.contains(&id) && !self.insts[&id].booted)) {
            return Err(Conflict);
        }
        Ok(r.market)
    }

    pub(super) fn apply_replica_plan(
        &mut self,
        id: ActionId,
        plan: Plan,
        pre: Vec<PlanLaunch>,
        subject: Option<InstanceId>,
    ) -> Result<Option<ActionOutcome>, String> {
        if matches!(plan.scope, PlanScope::RoleWide { .. })
            && self.role_spec(plan.role).and_then(|s| s.pp.as_ref()).is_some_and(|p| p.reshard.is_some())
        {
            self.rt.action_revision.remove(&id);
            self.rt_drop_plan_launches(pre);
            return self.apply_rolewide(id, plan);
        }
        let revisions = self.rt.action_revision.remove(&id).unwrap_or_default();
        if plan.replicas.len() <= 1 {
            let revision = revisions.first().copied().flatten();
            return Ok(Some(match self.apply_one_plan(plan, revision, pre, subject)? {
                Ok(key) => ActionOutcome::Applied { keys: vec![key], transaction: None },
                Err(err) => ActionOutcome::Rejected(err),
            }));
        }
        // Several replicas in one plan (packed width-1 seats sharing one launch or promotion):
        // each in plan order, so a later replica's `KeepReservation` sees the instance an
        // earlier one launched or promoted. A rejection stops the plan: if nothing applied it
        // is the outcome, else the applied prefix is (the rest's reserved launches are freed).
        let mut pre = pre;
        let (role, scope, cutover) = (plan.role, plan.scope.clone(), plan.cutover);
        let mut keys = Vec::new();
        for (i, rp) in plan.replicas.into_iter().enumerate() {
            let mine: Vec<PlanLaunch> = pre
                .iter()
                .filter(|l| l.replica == i)
                .map(|l| PlanLaunch { replica: 0, ..l.clone() })
                .collect();
            pre.retain(|l| l.replica != i);
            let one = Plan { role, scope: scope.clone(), cutover, replicas: vec![rp] };
            let revision = revisions.get(i).copied().flatten();
            match self.apply_one_plan(one, revision, mine, subject)? {
                Ok(key) => keys.push(key),
                Err(err) => {
                    self.rt_drop_plan_launches(std::mem::take(&mut pre));
                    if keys.is_empty() {
                        return Ok(Some(ActionOutcome::Rejected(err)));
                    }
                    break;
                }
            }
        }
        Ok(Some(ActionOutcome::Applied { keys, transaction: None }))
    }

    /// One replica's plan of [`Self::apply_replica_plan`]: validated, then applied.
    fn apply_one_plan(
        &mut self,
        plan: Plan,
        revision: Option<u64>,
        pre: Vec<PlanLaunch>,
        subject: Option<InstanceId>,
    ) -> Result<Result<ExecutionKey, ActionError>, String> {
        let market = match self.validate_plan(&plan, revision) {
            Ok(market) => market,
            Err(err) => {
                self.rt_drop_plan_launches(pre);
                return Ok(Err(err));
            }
        };
        let mut pre: BTreeMap<usize, Option<LaunchAction>> =
            pre.into_iter().filter(|l| l.replica == 0).map(|l| (l.slot, l.launch)).collect();
        let target = plan.replicas.into_iter().next().unwrap();
        let key = match target.target {
            ReplicaTarget::Existing(key) => key,
            ReplicaTarget::New => self.rt_new_replica(plan.role, market, target.layout),
        };
        let stopped = self.replica(key).state == ReplicaState::Orphaned;
        self.replica_mut(key).revision += 1;
        self.replica_mut(key).market = market;
        if self.replica(key).layout != target.layout {
            // Re-slot (validated): release the old reservations, then reserve per the plan.
            let r = self.replica_mut(key);
            let old = std::mem::take(&mut r.slots);
            r.slots = vec![MemberSlot::default(); target.slots.len()];
            r.layout = target.layout;
            for id in old.iter().filter_map(|s| s.occupant) {
                self.rt_unreserve(id, |m| m.execution == key);
            }
        }
        if stopped {
            for (slot, t) in target.slots.iter().enumerate() {
                let occ = self.replica(key).slots[slot].occupant;
                let kept = matches!(t, SlotTarget::KeepReservation(id) | SlotTarget::Use(id) if Some(*id) == occ);
                if let (Some(id), false) = (occ, kept) {
                    let member = MemberKey { execution: key, slot };
                    self.rt_unreserve(id, |m| *m == member);
                    self.replica_mut(key).slots[slot].occupant = None;
                }
            }
        }
        for (slot, target) in target.slots.into_iter().enumerate() {
            let member = MemberKey { execution: key, slot };
            match target {
                SlotTarget::Vacant => {}
                SlotTarget::KeepReservation(instance) => {
                    if self.replica(key).slots[slot].occupant != Some(instance) {
                        // A packed width-1 seat on another replica's replacement.
                        self.rt_reserve(member, instance);
                        self.rt_install_member(member, instance);
                    }
                }
                SlotTarget::PromoteStandby(instance) => self.rt_promote_into(member, instance, subject),
                SlotTarget::Use(instance) => {
                    let installed = self.rt.member_to_execs.get(&instance).is_some_and(|s| s.contains(&key));
                    if stopped || !installed {
                        self.rt_reserve(member, instance);
                    }
                }
                SlotTarget::Launch(_) => {
                    // Reserved at the call. A refused launch leaves the slot vacant: the policy
                    // saw the refusal (its `until`) on the ticket and owns the retry.
                    if let Some(Some(l)) = pre.remove(&slot) {
                        let instance = l.id;
                        self.rt_reserve(member, instance);
                        self.apply_launch(l, subject)?;
                        self.rt_install_member(member, instance);
                    }
                }
            }
        }
        // A stopped replica starts rebuilding once a slot has an occupant; a plan with nothing to build (every slot vacant, e.g. every
        // launch refused) leaves it orphaned, so its policy can plan it again.
        let builds = stopped && self.replica(key).slots.iter().any(|s| s.occupant.is_some());
        if builds {
            let r = self.replica_mut(key);
            r.state = ReplicaState::Reconfiguring;
            r.authorized = true;
        }
        let members = self.replica(key).slots.iter().filter_map(|s| s.occupant).collect();
        self.rt_event(key, "planned", None, members);
        if builds {
            self.rt_authorize(key)?;
        } else if self.rt_preloadable(key) {
            // A staged plan may name an instance that has already booted (a packed
            // neighbour's replacement): its load starts now.
            let ids: Vec<InstanceId> = self.replica(key).slots.iter().filter_map(|s| s.occupant).collect();
            for id in ids {
                self.rt_wake_load(id);
            }
        }
        Ok(Ok(key))
    }

    /// A plan rejected after its launches were reserved at the call: their slots are freed.
    fn rt_drop_plan_launches(&mut self, pre: Vec<PlanLaunch>) {
        for l in pre.into_iter().filter_map(|l| l.launch) {
            self.slots.free(&l.pool, l.key_ns, l.slot);
        }
    }

    /// `SlotTarget::PromoteStandby`: the booted standby becomes an active member (a resident
    /// standby only waits out the promotion, with no init).
    fn rt_promote_into(&mut self, member: MemberKey, id: InstanceId, subject: Option<InstanceId>) {
        let now = self.now;
        let resident = self.insts[&id].phys.weights_resident;
        let (cause_inst, cause_ev) = self.cause_of(subject);
        if self.insts[&id].standby {
            let i = self.insts.get_mut(&id).unwrap();
            i.standby = false;
            i.promote_applied_s = Some(now);
            i.promote_cause_instance = cause_inst;
            i.promote_cause_event_id = cause_ev;
            self.event(
                "promote",
                Some(id),
                cause_ev,
                json!({ "weights_resident": resident, "cause_instance": cause_inst.map(|c| c.0) }),
            );
            self.tr(|| format!("promote:{}", id.0));
        }
        if resident && self.replica(member.execution).slots.len() == 1 {
            self.replica_mut(member.execution).init_s_override = Some(0.0);
        }
        self.rt_reserve(member, id);
        self.rt_install_member(member, id);
    }

    /// The spec §2(f) view of replica `id` (real state; `ControllerView` masks it).
    pub(super) fn rt_replica_view(&self, id: ReplicaId) -> Option<spotlab_core::ReplicaView> {
        let slots = self.rt_slots(id)?;
        let r = &self.rt.replicas[id.0];
        let workers = match (r.state, r.worker) {
            (ReplicaState::Serving, Some(w)) if self.engine.worker_state(w).is_some() => vec![WorkerRef(w.0)],
            _ => Vec::new(),
        };
        Some(spotlab_core::ReplicaView {
            key: r.key(),
            role: r.role,
            layout: r.layout,
            market: r.market,
            instance_type: self.role_spec(r.role).unwrap().instance_type.clone(),
            state: r.state,
            members: slots.iter().filter_map(|s| match s {
                SlotOccupancy::Attached(m) => Some(m.clone()),
                _ => None,
            }).collect(),
            slots,
            workers,
            draining_since: r.draining_since,
        })
    }

    /// `Ctx::kill_workers(key)`: the execution retires; its instances stay up.
    pub(super) fn rt_kill_execution(&mut self, key: ExecutionKey) -> Result<(), String> {
        if !self.rt_current(key) {
            return Ok(());
        }
        // Only members actually on their instance (installed, attached or loading): a
        // PendingLaunch reservation of a plan just issued has no workers to kill.
        // A serving replica's members are its attachment; a starting one's are the slot
        // occupants already on their instance.
        let r = self.replica(key);
        let mut members: Vec<InstanceId> = if r.state == ReplicaState::Serving {
            r.members.iter().map(|m| m.instance).collect()
        } else {
            Vec::new()
        };
        members.extend(r.slots.iter().filter_map(|s| {
            let id = s.occupant?;
            let installed = self.rt.member_to_execs.get(&id).is_some_and(|e| e.contains(&key));
            // A staged member preloading for the successor runs no worker of this execution.
            let staged = s.preloaded && !r.authorized;
            (!staged && (installed || s.attached || s.loading || s.loaded)).then_some(id)
        }));
        members.sort();
        members.dedup();
        members.retain(|id| self.insts[id].alive());
        // Per execution: the event and trace always, ahead of the kill reports.
        for &id in &members {
            let ev = self.insts[&id].cause_event_id;
            self.event("kill_workers", Some(id), ev, json!({ "workers": 1 }));
            self.tr(|| format!("kill_workers:{}", id.0));
        }
        self.rt_invalidate(key, Some(RetirementKind::PolicyKillWorkers))?;
        let now = self.now;
        for id in members {
            // WorkersKilled once no execution still serving or starting is installed on it
            // (stopped successors only keep their seat).
            let busy = self.rt_execs_on(id).into_iter().any(|k| self.replica(k).state != ReplicaState::Orphaned);
            let i = self.insts.get_mut(&id).unwrap();
            if !busy && i.state != LifecycleState::WorkersKilled {
                i.set_state(now, LifecycleState::WorkersKilled);
                i.gen += 1;
            }
        }
        Ok(())
    }

    fn rt_reserve(&mut self, key: MemberKey, instance: InstanceId) {
        let res = self.rt.reservations.entry(instance).or_default();
        if !res.contains(&key) {
            res.push(key);
        }
        let entry = &mut self.replica_mut(key.execution).slots[key.slot];
        entry.occupant = Some(instance);
        // The slot's new occupant replaces a seat a hidden kill vacated (its mask ends).
        self.loss.unmask_seat(key.execution.replica, key.slot);
    }

    /// Drops `instance`'s reservations matching `f`.
    fn rt_unreserve(&mut self, instance: InstanceId, f: impl Fn(&MemberKey) -> bool) {
        if let Some(v) = self.rt.reservations.get_mut(&instance) {
            v.retain(|m| !f(m));
            if v.is_empty() {
                self.rt.reservations.remove(&instance);
            }
        }
    }

    pub(super) fn rt_authorize(&mut self, key: ExecutionKey) -> Result<(), String> {
        let preloaded = self.replica(key).slots.iter().any(|s| s.preloaded);
        for slot in 0..self.replica(key).slots.len() {
            if let Some(id) = self.replica(key).slots[slot].occupant {
                // A member preloaded before the cutover is on its instance now.
                let s = &mut self.replica_mut(key).slots[slot];
                if s.preloaded {
                    s.attached = true;
                }
                self.rt_install_member(MemberKey { execution: key, slot }, id);
            }
        }
        if preloaded {
            self.rt_attach_if_ready(key)?;
        }
        Ok(())
    }

    fn rt_install_member(&mut self, key: MemberKey, instance: InstanceId) {
        if self.replica(key.execution).authorized && self.rt_available(instance) {
            self.rt_install(instance, key.execution);
            #[cfg(test)]
            {
                let role = self.replica(key.execution).role;
                if let Some(&source) = self.rt.source_fixture.get(&(role, key.slot)) {
                    if self.rt_available(source) {
                        self.rt.sources.entry(source).or_default().insert(key);
                    }
                }
            }
            self.rt_wake_load(instance);
        }
    }

    fn rt_wake_load(&mut self, instance: InstanceId) {
        let inst = &self.insts[&instance];
        if inst.booted {
            let gen = inst.gen;
            self.rt.loads.insert(LoadIntent { instance, gen });
        }
    }

    fn rt_member_current(&self, key: MemberKey, instance: InstanceId) -> bool {
        self.rt_current(key.execution)
            && self.replica(key.execution).authorized
            && self.replica(key.execution).slots.get(key.slot).is_some_and(|s| s.occupant == Some(instance))
            && self.rt_available(instance)
    }

    /// Whether the staged plan of serving execution `key` may start its members' loads before
    /// the cutover: it shares no instance with the serving execution, so its engine is a
    /// separate one on separate instances (a width-1 replacement always is). Only the join
    /// waits for the stop (`Cutover::WhenStopped`); boot, weight load and init are physical
    /// and proceed as soon as the replacement has booted. A plan that keeps a serving member
    /// (a PP survivor) restarts with it, so it loads at authorization (pp.md §6.4).
    fn rt_preloadable(&self, key: ExecutionKey) -> bool {
        let r = self.replica(key);
        self.rt_current(key)
            && r.state == ReplicaState::Serving
            && !r.authorized
            && r.slots.iter().all(|s| s.occupant.is_none_or(|id| r.members.iter().all(|m| m.instance != id)))
    }

    /// Whether member `key` on `instance` may start its load now: an authorized current
    /// member, or a member of a preloadable staged plan.
    fn rt_member_loadable(&self, key: MemberKey, instance: InstanceId) -> bool {
        self.rt_member_current(key, instance)
            || (self.rt_preloadable(key.execution)
                && self.replica(key.execution).slots.get(key.slot).is_some_and(|s| s.occupant == Some(instance))
                && self.rt_available(instance))
    }

    /// The member a load or init stage of `key` on `instance` reports to: `key` itself while
    /// it is current and authorized; for a load started before the cutover (`preloaded`), the
    /// same slot of the replica's current execution, whatever its generation, while that
    /// instance (same physical generation) still fills it.
    fn rt_stage_member(&self, key: MemberKey, instance: InstanceId) -> Option<MemberKey> {
        if self.rt_member_current(key, instance) {
            return Some(key);
        }
        let r = self.rt.replicas.get(key.execution.replica.0)?;
        let s = r.slots.get(key.slot)?;
        (s.preloaded
            && s.occupant == Some(instance)
            && s.physical_gen == Some(self.insts[&instance].gen)
            && self.rt_available(instance))
        .then_some(MemberKey { execution: r.key(), slot: key.slot })
    }

    // ---------------------------------------------------------------------------------------
    // physical lifecycle stages

    /// Runs one stage of `id` for `members` (load and init stages); returns the instance if
    /// it became a ready standby whose role hears `on_ready`.
    pub(super) fn rt_stage_done(
        &mut self,
        id: InstanceId,
        stage: Stage,
        members: &[MemberKey],
    ) -> Result<Option<InstanceId>, String> {
        if !self.rt_available(id) {
            return Ok(None);
        }
        self.tr(|| format!("stage:{}:{stage:?}", id.0));
        let warm_standby = members.is_empty() && self.insts[&id].standby;
        match stage {
            Stage::LaunchStart => self.start_running(id, self.now)?,
            Stage::BootDone => {
                self.insts.get_mut(&id).unwrap().booted = true;
                let bound: Vec<MemberKey> = self.rt.reserved(id).to_vec();
                if !bound.is_empty() {
                    if bound.iter().any(|&k| self.rt_member_loadable(k, id)) {
                        self.rt_wake_load(id);
                    }
                } else if self.insts[&id].standby {
                    if self.insts[&id].phys.weights_resident {
                        // A resident standby loads its weights at boot, then waits unassigned.
                        let plan = self.member_plan(id, &[])?;
                        self.execute_load_plan(id, self.now, plan)?;
                    } else {
                        return Ok(self.rt_standby_ready(id));
                    }
                }
            }
            Stage::LoadDone if warm_standby => {
                self.insts.get_mut(&id).unwrap().set_state(self.now, LifecycleState::Initializing);
                let at = self.now + self.rt.planned(self.insts[&id].role).init_s;
                self.schedule_stage(id, Stage::InitDone, at, Vec::new());
            }
            Stage::InitDone if warm_standby => {
                self.insts.get_mut(&id).unwrap().loads.clear();
                return Ok(self.rt_standby_ready(id));
            }
            Stage::LoadDone | Stage::InitDone => {
                for &key in members {
                    let Some(key) = self.rt_stage_member(key, id) else { continue };
                    if stage == Stage::LoadDone {
                        self.rt_deserialized(key, id);
                    } else {
                        self.rt_ready(key, id)?;
                    }
                }
            }
        }
        Ok(None)
    }

    /// A booted standby, unassigned: ready for a promotion or a typed slot assignment.
    fn rt_standby_ready(&mut self, id: InstanceId) -> Option<InstanceId> {
        let inst = self.insts.get_mut(&id).unwrap();
        inst.set_state(self.now, LifecycleState::Standby);
        inst.ready_s = Some(self.now);
        self.event("ready_join", Some(id), None, json!({ "standby": true }));
        Some(id)
    }

    fn rt_deserialized(&mut self, key: MemberKey, id: InstanceId) {
        let r = self.replica_mut(key.execution);
        let slot = &mut r.slots[key.slot];
        if slot.loaded {
            return;
        }
        slot.loaded = true;
        let (role, layout, init_s) = (r.role, r.layout, r.init_s_override);
        let all_loaded = r.slots.iter().all(|s| s.loaded);
        let spec = self.rt.layout(role, layout).expect("layout").clone();
        if spec.retain_checkpoints {
            self.insts.get_mut(&id).unwrap().checkpoints.insert((layout, key.slot));
        }
        if all_loaded {
            let at = self.now + init_s.unwrap_or(spec.init_s);
            let members: Vec<_> = self.replica(key.execution).slots.iter().map(|s| s.occupant.unwrap()).collect();
            for (slot, member) in members.into_iter().enumerate() {
                let inst = self.insts.get_mut(&member).unwrap();
                if inst.state == LifecycleState::LoadingWeights {
                    inst.set_state(self.now, LifecycleState::Initializing);
                }
                self.schedule_stage(member, Stage::InitDone, at, vec![MemberKey { execution: key.execution, slot }]);
            }
        }
    }

    fn rt_ready(&mut self, key: MemberKey, id: InstanceId) -> Result<(), String> {
        let slot = &mut self.replica_mut(key.execution).slots[key.slot];
        if !slot.loaded || slot.ready {
            return Ok(());
        }
        slot.ready = true;
        // Its load is done (a preloaded member's plan named the slot under an earlier
        // generation); a packed neighbour's load on the instance goes on.
        let same = |m: &MemberKey| m.execution.replica == key.execution.replica && m.slot == key.slot;
        self.insts.get_mut(&id).unwrap().loads.retain(|l| !l.readiness.members.iter().any(same));
        self.rt_attach_if_ready(key.execution)
    }

    /// Attaches an authorized build whose members are all ready (a staged plan whose members
    /// got ready before the cutover attaches when it is authorized).
    fn rt_attach_if_ready(&mut self, key: ExecutionKey) -> Result<(), String> {
        let r = self.replica(key);
        if !r.authorized {
            return Ok(());
        }
        if r.slots.iter().all(|s| s.ready) {
            let role = r.role;
            let ids: Vec<_> = r.slots.iter().map(|s| s.occupant.unwrap()).collect();
            let nodes: Vec<_> = ids.iter().map(|id| self.insts[id].node.unwrap()).collect();
            let worker = self.place_worker(role, &nodes)?;
            self.rt_attach_record(key, worker, ids);
            self.rt.pending_activations.insert(key, worker);
        }
        Ok(())
    }

    pub(super) fn rt_finish_source_read(&mut self, keys: &[MemberKey]) {
        self.rt.sources.retain(|_, set| {
            for k in keys {
                set.remove(k);
            }
            !set.is_empty()
        });
    }

    /// Starts the weight loads of the members bound to `intent.instance`.
    fn rt_start_load(&mut self, intent: LoadIntent) -> Result<(), String> {
        let LoadIntent { instance, gen } = intent;
        if self.insts[&instance].gen != gen {
            return Ok(());
        }
        let members: Vec<MemberKey> = self
            .rt
            .reserved(instance)
            .iter()
            .copied()
            .filter(|&k| self.rt_member_loadable(k, instance) && !self.replica(k.execution).slots[k.slot].loading)
            .collect();
        if members.is_empty() {
            return Ok(());
        }
        for k in &members {
            // A staged member (its replica still serves) loads ahead of the cutover; it attaches
            // to the build at authorization.
            let staged = !self.replica(k.execution).authorized;
            let slot = &mut self.replica_mut(k.execution).slots[k.slot];
            slot.loading = true;
            slot.attached = !staged;
            slot.preloaded = staged;
            slot.physical_gen = Some(gen);
        }
        if let [key] = members.as_slice() {
            if let Some((plan, donors)) = self.rt_txn_load_plan(*key, instance)? {
                if plan.stages.is_empty() {
                    self.rt_finish_source_read(&members);
                }
                let first = self.flows.len();
                self.execute_load_plan(instance, self.now, plan)?;
                self.rt_txn_register_legs(first, donors);
                return Ok(());
            }
        }
        let plan = self.member_plan(instance, &members)?;
        if plan.stages.is_empty() {
            self.rt_finish_source_read(&members);
        }
        self.execute_load_plan(instance, self.now, plan)
    }

    /// The weight-load plan of `members` (all of one layout stage) on `instance`; with no
    /// members, a resident standby's own load of the planned stage.
    fn member_plan(&self, instance: InstanceId, members: &[MemberKey]) -> Result<LoadPlan, String> {
        let inst = &self.insts[&instance];
        let (layout, slot) = match members.first() {
            Some(k) => (self.replica(k.execution).layout, k.slot),
            None => (self.rt.planned(inst.role).id, 0),
        };
        // A promoted resident standby already holds its weights: the promotion latency only.
        if !members.is_empty() && inst.launched_standby && inst.phys.weights_resident {
            return Ok(LoadPlan {
                stages: Vec::new(),
                readiness: LoadReadiness {
                    members: members.to_vec(),
                    required_stages: Vec::new(),
                    deser_s: self.p.lifecycle.promotion_latency_s,
                    keep_state: true,
                },
            });
        }
        let spec = self.rt.layout(inst.role, layout).expect("validated plan layout");
        // A survivor reloads locally only from a confirmed checkpoint of this exact stage of
        // this layout; a re-split (shrink or restore) stage falls back to the remote loader.
        let local_rate = (spec.reload == PpReload::LocalSurvivors && inst.checkpoints.contains(&(layout, slot)))
            .then_some(spec.local_bytes_per_s)
            .flatten();
        let source = self.rt.sources.iter().find_map(|(id, keys)| {
            members.iter().any(|k| keys.contains(k)).then(|| IlEndpoint::Node(self.insts[id].node.unwrap()))
        });
        spec.stages[slot].member_plan(inst, members, local_rate, spec.deser_bytes_per_s, source)
    }

    /// The engine attachment of a ready replica on `nodes` (shim until `Placement::Nodes`).
    fn place_worker(&mut self, role: Role, nodes: &[usize]) -> Result<WorkerId, String> {
        let pool = self.role_spec(role).unwrap().il_pool;
        // A PP pool attaches on member nodes at every width (a shrunk P' = 1 replica too);
        // `Nodes(&[n])` would map to the legacy single-node placement.
        let placement = if self.role_spec(role).unwrap().pp.is_some() {
            Placement::MemberNodes(nodes)
        } else {
            Placement::Nodes(nodes)
        };
        self.engine.add_worker_at(pool, placement, None)
    }

    // ---------------------------------------------------------------------------------------
    // start fence (Phase 8)

    /// Runtime work the external phases settle at `now` (drains, action outcomes), else the
    /// next detection. Start intents are not included (spec §3.1 Phase 8 liveness).
    pub(super) fn rt_next_external_excluding_starts(&self) -> Option<Time> {
        if !self.rt.drains.is_empty() || !self.rt.action_results.is_empty() {
            return Some(self.now);
        }
        self.loss_next_due()
    }

    /// Phase 8 work is due now: member loads to start, an activation or re-shard step, or an
    /// engine start held at the fence.
    pub(super) fn rt_starts_due(&self) -> bool {
        !self.rt.loads.is_empty()
            || self.rt_activation_due()
            || self.engine.has_pending_starts()
            || self.pp_entry_submit_due()
            || self.rt_txn_due()
    }

    /// A queued activation the start fence can act on now. A re-shard target waits (not due)
    /// until every target of its transaction has one.
    fn rt_activation_due(&self) -> bool {
        let txn = |k: &ExecutionKey| self.rt.replicas.get(k.replica.0).is_some_and(|r| r.in_txn);
        self.rt.pending_activations.keys().any(|k| !txn(k))
            || self.rt_txn_publish_due()
    }

    /// Phase 8 bookkeeping, for the run loop's livelock report.
    pub(super) fn rt_debug_state(&self) -> String {
        format!(
            "loads={} pending_activations={} activation_due={} txn_due={} drains={} action_results={}",
            self.rt.loads.len(),
            self.rt.pending_activations.len(),
            self.rt_activation_due(),
            self.rt_txn_due(),
            self.rt.drains.len(),
            self.rt.action_results.len(),
        )
    }

    /// Phase 8: loads, re-shard steps, activations, then the engine's pending start.
    pub(super) fn rt_start_fence(&mut self) -> Result<(), String> {
        // A deferred action during a timer can queue detection after the
        // dispatch phase of process_external. Settle that work first.
        if self.loss_detection_due(self.now) || !self.rt.drains.is_empty() || !self.rt.action_results.is_empty() {
            return Ok(());
        }
        if self.rt_txn_step()? {
            return Ok(());
        }
        while let Some(intent) = self.rt.loads.pop_first() {
            self.rt_start_load(intent)?;
            if self.engine.next_queued_event_time().is_some_and(|t| t <= self.now)
                || self.ext.first_key_value().is_some_and(|(key, _)| key.0 .0 <= self.now)
            {
                return Ok(());
            }
        }
        if self.rt_txn_publish()? {
            return Ok(());
        }
        // Re-shard targets publish together (above); others activate one at a time.
        let next = self
            .rt
            .pending_activations
            .iter()
            .find(|(k, _)| !self.rt.replicas.get(k.replica.0).is_some_and(|r| r.in_txn))
            .map(|(&k, &w)| (k, w));
        if let Some((key, worker)) = next {
            self.rt.pending_activations.remove(&key);
            if self.rt_current(key) && self.replica(key).worker == Some(worker) && self.rt_members_ready(key) {
                return self.rt_activate(key, worker);
            }
        }
        self.submit_pending()?;
        self.submit_decode_fallback()?;
        // Held engine starts, one at a time while nothing else is due at now (submission can
        // enqueue same-time arrivals; they and their completions settle first).
        loop {
            if !self.engine.next_queued_event_time().is_none_or(|t| t > self.now) {
                break;
            }
            // One query for the guard and the fence (nothing changes in between).
            let fence = self.next_external_excluding_starts();
            if !fence.is_none_or(|t| t > self.now) {
                break;
            }
            self.engine.set_external_fence(fence);
            let Some(o) = self.engine.flush_next_start()? else { break };
            self.now = spotlab_core::max_time(self.now, o.time);
            self.dispatch_engine(o)?;
        }
        Ok(())
    }

    /// Every member of `key` is ready on an available device of the same physical generation.
    pub(super) fn rt_members_ready(&self, key: ExecutionKey) -> bool {
        self.replica(key).slots.iter().all(|s| {
            s.ready
                && s.occupant.is_some_and(|id| self.rt_available(id) && s.physical_gen == Some(self.insts[&id].gen))
        })
    }

    /// The execution starts serving: members leave their reservations and serve.
    pub(super) fn rt_publish(&mut self, key: ExecutionKey, worker: WorkerId) -> Result<Vec<InstanceId>, String> {
        self.engine.activate_worker(worker)?;
        let r = self.replica_mut(key);
        let ids: Vec<_> = r.slots.iter().map(|s| s.occupant.unwrap()).collect();
        let layout = r.layout;
        r.authorized = false;
        r.in_txn = false;
        r.init_s_override = None;
        r.slots.fill(MemberSlot::default());
        r.state = ReplicaState::Serving;
        for (slot, &id) in ids.iter().enumerate() {
            self.rt_unreserve(id, |m| m.execution == key);
            let now = self.now;
            let inst = self.insts.get_mut(&id).unwrap();
            inst.resident_stage = Some((layout, slot));
            if inst.standby {
                inst.standby = false;
                inst.promote_applied_s = Some(now);
            }
            if inst.launched_standby && inst.promoted_s.is_none() {
                inst.promoted_s = Some(now);
            }
            inst.ready_s.get_or_insert(now);
            if inst.state != LifecycleState::Serving {
                inst.set_state(now, LifecycleState::Serving);
                self.event("ready_join", Some(id), None, json!({ "standby": false }));
            }
        }
        self.rt_event(key, "joined", Some(worker), ids.clone());
        self.tr(|| format!("joined:{}", worker.0));
        Ok(ids)
    }

    fn rt_activate(&mut self, key: ExecutionKey, worker: WorkerId) -> Result<(), String> {
        let role = self.replica(key).role;
        let ids = self.rt_publish(key, worker)?;
        self.rt.role_epochs.get_mut(&role).unwrap().0 += 1;
        self.submit_pending()?;
        let _ = ids;
        self.dispatch_replica_ready(key)
    }

    // ---------------------------------------------------------------------------------------
    // notices, drains, kills

    /// A positive-lead notice of `id` (Phase 2b): its pending reservations are vacated, its
    /// starting executions retire, a non-serving instance is fenced (its pending stages and
    /// loads are void), and serving workers learn the deadline.
    pub(super) fn rt_on_member_notice(&mut self, id: InstanceId, deadline: Time) -> Result<(), String> {
        let owners = self.rt_execution_owners(id);
        if self.rt.reserved(id).iter().any(|k| !owners.contains(&k.execution)) {
            self.rt_vacate(id);
        }
        for &key in &owners {
            if self.rt_current(key) && self.replica(key).state == ReplicaState::Reconfiguring {
                self.rt_invalidate(key, Some(RetirementKind::StartupNotice))?;
            }
        }
        let i = self.insts.get_mut(&id).unwrap();
        let starting = matches!(
            i.state,
            LifecycleState::Booting | LifecycleState::LoadingWeights | LifecycleState::Initializing | LifecycleState::Pending
        );
        if i.state != LifecycleState::Serving {
            i.gen += 1;
        }
        if !i.loads.is_empty() {
            self.cancel_load(id)?;
        }
        if starting {
            let ev = self.insts[&id].cause_event_id;
            self.event("drain", Some(id), ev, json!({ "cancelled_startup": true }));
        }
        for w in self.inst_workers(id) {
            // Each member tags the same PP leader. The graph retains the earliest kill
            // time for both in-flight and future hand-offs, even before a deferred drain.
            self.engine.set_worker_deadline(w.0 as usize, deadline);
        }
        Ok(())
    }

    fn rt_guarded_prefill_notice(&self, key: ExecutionKey) -> Option<(WorkerId, InstanceId, Time)> {
        if !self.rt_current(key) {
            return None;
        }
        let r = self.replica(key);
        if r.role != Role::Prefill || r.members.len() <= 1 || r.state != ReplicaState::Serving || r.draining {
            return None;
        }
        let (deadline, instance) = r.members.iter().filter_map(|member| {
            self.insts[&member.instance].noticed.map(|(_, deadline)| (OrdF64(deadline), member.instance))
        }).min()?;
        Some((r.worker?, instance, deadline.0))
    }

    pub(super) fn rt_schedule_prefill_notice_drain(&mut self, id: InstanceId, guard: Time) -> Result<(), String> {
        for execution in self.rt_execs_on(id) {
            if let Some((_, first, deadline)) = self.rt_guarded_prefill_notice(execution) {
                if first == id {
                    self.ext_push(
                        self.now.max(deadline - guard), C_NOTICE_DRAIN, id.0,
                        Ext::NoticeDrain { execution, instance: id },
                    );
                }
            } else {
                let worker = self.replica(execution).worker;
                self.rt_drain_replica(execution)?;
                if let Some(worker) = worker {
                    self.reroute(id, Some(worker))?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn rt_run_prefill_notice_drain(&mut self, execution: ExecutionKey, id: InstanceId) -> Result<(), String> {
        // A new notice can move the earliest deadline, and any loss can replace this
        // generation. Only the still-serving execution with this earliest notice drains.
        if let Some((worker, first, _)) = self.rt_guarded_prefill_notice(execution) {
            if first == id {
                self.rt_policy_drain(execution)?;
                self.reroute(id, Some(worker))?;
            }
        }
        Ok(())
    }

    /// Drains the serving executions on `id` (Phase 3 for a notice, or a policy drain): new
    /// work stops, the deadline is each execution's earliest member notice.
    pub(super) fn rt_drain_instance(&mut self, id: InstanceId) -> Result<(), String> {
        for key in self.rt_execs_on(id) {
            self.rt_drain_replica(key)?;
        }
        Ok(())
    }

    /// `Ctx::retire_replica`: a stopped replica retires now (a `retired` row); a serving or
    /// starting one when its execution ends (`rt_settle_loss`).
    pub(super) fn rt_retire(&mut self, id: ReplicaId) {
        let Some(r) = self.rt.replicas.get_mut(id.0) else { return };
        match r.state {
            ReplicaState::Retired => {}
            ReplicaState::Serving | ReplicaState::Reconfiguring => r.retire_on_stop = true,
            ReplicaState::Orphaned => {
                let key = r.key();
                self.rt_release_seats(key);
                self.replica_mut(key).state = ReplicaState::Retired;
                self.rt_event(key, "retired", None, Vec::new());
            }
        }
    }

    /// Drops every reservation of execution `key` and empties its slots; a weight load its
    /// members started on a released instance (a staged replacement) is cancelled.
    fn rt_release_seats(&mut self, key: ExecutionKey) {
        let reserved: Vec<InstanceId> =
            self.rt.reservations.iter().filter(|(_, v)| v.iter().any(|m| m.execution == key)).map(|(&i, _)| i).collect();
        for id in reserved {
            self.rt_unreserve(id, |m| m.execution == key);
            self.cancel_loads_where(id, |ms| ms.iter().all(|m| m.execution.replica == key.replica));
        }
        self.replica_mut(key).slots.fill(MemberSlot::default());
    }

    /// `Ctx::drain_replica`: a policy drain of a serving execution writes one `drain` row per
    /// member instance (schemas §6.7 `instance_events`) when it starts the drain. An immediate
    /// driver drain writes none because its `notice` row already records the start.
    pub(super) fn rt_policy_drain(&mut self, key: ExecutionKey) -> Result<(), String> {
        let r = self.replica(key);
        if self.rt_current(key) && r.state == ReplicaState::Serving && !r.draining && r.worker.is_some() {
            let members: Vec<InstanceId> = r.members.iter().map(|m| m.instance).collect();
            for id in members {
                let ev = self.insts[&id].cause_event_id;
                self.event("drain", Some(id), ev, json!({ "replica": key.replica.0, "generation": key.generation }));
            }
        }
        self.rt_drain_replica(key)
    }

    pub(crate) fn rt_drain_replica(&mut self, key: ExecutionKey) -> Result<(), String> {
        if !self.rt_current(key) {
            return Ok(());
        }
        if self.replica(key).state == ReplicaState::Reconfiguring {
            return self.rt_invalidate(key, Some(RetirementKind::StartupNotice)).map(drop);
        }
        let r = self.replica(key);
        let (role, draining) = (r.role, r.draining);
        let Some(worker) = r.worker else { return Ok(()) };
        let deadline = r
            .members
            .iter()
            .filter_map(|m| self.insts[&m.instance].noticed.map(|n| n.1))
            .min_by(f64::total_cmp);
        if let Some(deadline) = deadline {
            self.engine.set_worker_deadline(worker.0 as usize, deadline);
        }
        if draining {
            return Ok(());
        }
        let now = self.now;
        let r = self.replica_mut(key);
        r.draining = true;
        r.draining_since = Some(now);
        if matches!(self.engine.worker_state(worker), Some(WorkerState::Active | WorkerState::Starting)) {
            let pool = self.role_spec(role).unwrap().il_pool;
            self.engine.drain_worker(pool, worker)?;
        }
        Ok(())
    }

    /// A worker left the engine: a graceful retirement of a current execution is a drain
    /// completion, settled at the next external step.
    pub(super) fn rt_worker_removed(&mut self, worker: WorkerId, killed: bool) {
        let key = self.rt.worker_to_exec[&worker].key;
        if !killed && self.rt_current(key) && self.replica(key).worker == Some(worker) {
            self.rt.drains.insert(key);
        }
    }

    pub(super) fn rt_finish_drains(&mut self) -> Result<(), String> {
        for key in std::mem::take(&mut self.rt.drains) {
            if !self.rt_current(key) {
                continue;
            }
            self.rt_invalidate(key, None)?;
            let successor = self.replica(key).key();
            self.rt_settle_losses();
            if let Some(att) = self.rt.worker_to_exec.values().rev().find(|s| s.key == key).cloned() {
                self.dispatch_replica_drained(successor, &att.members)?;
            }
        }
        Ok(())
    }

    fn rt_vacate(&mut self, id: InstanceId) {
        let Some(members) = self.rt.reservations.remove(&id) else { return };
        for member in members {
            if self.rt_current(member.execution) {
                self.replica_mut(member.execution).slots[member.slot] = MemberSlot::default();
            }
        }
    }

    fn rt_execution_owners(&self, id: InstanceId) -> BTreeSet<ExecutionKey> {
        self.rt
            .member_to_execs
            .get(&id)
            .into_iter()
            .flatten()
            .copied()
            .chain(self.rt.sources.get(&id).into_iter().flatten().map(|k| k.execution))
            .collect()
    }

    /// The physical end of `id` (kill or terminate): every execution it serves or sources is
    /// invalidated (with `defer`, its serving workers die in place until detection), and its
    /// own and sourced flows are cancelled. The victim joins every loss it caused (the
    /// settlement makes them one cause).
    pub(super) fn rt_end_instance(&mut self, id: InstanceId, _kind: EndKind, defer: bool) -> Result<(), String> {
        let owners = self.rt_execution_owners(id);
        if self.rt.reserved(id).iter().any(|k| !owners.contains(&k.execution)) {
            self.rt_vacate(id);
        }
        for key in owners {
            self.rt_invalidate_as(key, None, defer)?;
            if let Some(loss) = self.settle.open.get_mut(&key) {
                loss.victims.insert(id);
            }
        }
        self.cancel_load(id)?;
        self.rt_cancel_incident_flows(id)?;
        if let Some(node) = self.insts[&id].node {
            self.engine.end_node(node)?;
        }
        Ok(())
    }

    /// A driver flow ended: it no longer counts against its donor.
    pub(super) fn rt_flow_done(&mut self, fid: &str) {
        self.rt.flows_by_donor.retain(|_, fids| {
            fids.remove(fid);
            !fids.is_empty()
        });
    }

    /// Cancels the driver flows `id` sources (outbound re-shard legs); its inbound loads are
    /// cancelled with its load.
    pub(crate) fn rt_cancel_incident_flows(&mut self, id: InstanceId) -> Result<(), String> {
        let fids = self.rt.flows_by_donor.remove(&id).unwrap_or_default();
        for fid in fids {
            let Some(k) = self.flow_index.get(&fid).copied().filter(|&k| self.flows[k].end.is_none()) else {
                continue;
            };
            let rem = self.engine.cancel_flow_remaining(&fid).unwrap_or(0.0);
            let bytes = self.flows[k].bytes;
            self.flows[k].moved = Some(bytes - (rem.round() as u64).min(bytes));
            self.flows[k].end = Some(self.now);
            self.flows[k].cancelled = true;
            self.tr(|| format!("flow_cancel:{fid}"));
        }
        Ok(())
    }

    /// Whether `id`'s provider kill came with no notice lead.
    pub(super) fn zero_lead(&self, id: InstanceId) -> bool {
        self.insts[&id].noticed.is_some_and(|(at, deadline)| deadline <= at)
    }

    pub(super) fn rt_invalidate(&mut self, key: ExecutionKey, retirement: Option<RetirementKind>) -> Result<(), String> {
        self.rt_invalidate_as(key, retirement, false)
    }

    /// Ends execution `key` (its successor generation becomes current); with `defer`, the
    /// serving worker dies in place (`Engine::kill_worker_deferred`) until the loss is detected
    /// (arch §8.9). Its kill reports are collected under its open loss.
    pub(super) fn rt_invalidate_as(
        &mut self,
        key: ExecutionKey,
        retirement: Option<RetirementKind>,
        defer: bool,
    ) -> Result<(), String> {
        if !self.rt_current(key) || self.settle.open.contains_key(&key) {
            return Ok(());
        }
        let prev_state = self.replica(key).state;
        let prev_slots = self.rt_slots(key.replica).unwrap_or_default();
        let r = self.replica_mut(key);
        let (role, worker, authorized) = (r.role, r.worker.take(), r.authorized);
        r.authorized = false;
        r.draining = false;
        r.draining_since = None;
        let was_serving = r.state == ReplicaState::Serving;
        let members: Vec<_> = if authorized {
            r.slots.iter().map(|s| s.occupant).collect()
        } else {
            r.members.iter().map(|m| Some(m.instance)).collect()
        };
        let (_, successor) = r.invalidate();
        self.rt.pending_activations.remove(&key);
        self.rt.drains.remove(&key);
        // Keep reverse lookups until both physical phases finish. Kill reports
        // arrive synchronously and are collected under the old execution.
        self.loss_open(key, successor, role, worker, members.clone(), retirement, was_serving, prev_state, prev_slots);
        for id in members.into_iter().flatten() {
            // A packed instance's other replicas keep loading.
            if self.rt.member_to_execs.get(&id).is_none_or(|s| s.iter().all(|&k| k == key || !self.rt_current(k))) {
                self.cancel_load(id)?;
            }
            let inst = self.insts.get_mut(&id).unwrap();
            if !inst.alive() {
                continue;
            }
            // A standby promoted into a build that never served waits as a standby again (its
            // promotion stands: it stays reserved for the successor, or may be assigned anew).
            let unserved = inst.launched_standby && inst.promoted_s.is_none() && !was_serving;
            if inst.standby || unserved {
                if inst.noticed.is_none() {
                    inst.set_state(self.now, LifecycleState::Standby);
                }
            } else if inst.booted
                && !self.rt.member_to_execs.get(&id).into_iter().flatten().any(|&k| {
                    self.rt.replicas[k.replica.0].key() == k && self.rt.replicas[k.replica.0].state == ReplicaState::Serving
                })
            {
                // Its last serving execution left (a packed instance's others serve on).
                self.insts.get_mut(&id).unwrap().set_state(self.now, LifecycleState::WorkersKilled);
            }
        }
        if let Some(worker) = worker.filter(|&w| self.engine.worker_state(w).is_some()) {
            let pool = self.role_spec(role).unwrap().il_pool;
            if defer {
                self.engine.kill_worker_deferred(pool, worker)?;
            } else {
                self.engine.kill_worker(pool, worker)?;
            }
            let reported = self.drain_kill_reports(1)?;
            if !reported.is_empty() {
                return Err(format!("kill of worker {worker}: failures outside its loss"));
            }
            if self.engine.worker_dead(worker) {
                self.obs.on_killed(worker.0, self.now);
                self.settle.open.get_mut(&key).unwrap().dead = Some(worker);
            }
        }
        Ok(())
    }

    /// After loss collection: releases the failed executions' installations and re-reserves
    /// their surviving members for the successor (replica-keyed roles).
    pub(super) fn rt_settle_loss(&mut self, failed: ExecutionKey, successor: ExecutionKey, was_serving: bool) {
        self.rt_uninstall(failed);
        self.rt.sources.retain(|_, keys| {
            keys.retain(|m| m.execution != failed);
            !keys.is_empty()
        });
        if self.replica(failed).retire_on_stop {
            // Retired by its policy: nothing is kept for a successor; its drained or
            // invalidated row shows the resulting `retired` state.
            self.rt_release_seats(failed);
            let r = self.replica_mut(failed);
            r.retire_on_stop = false;
            r.state = ReplicaState::Retired;
            return;
        }
        let r = self.replica(failed);
        let occupants: Vec<_> = r
            .slots
            .iter()
            .enumerate()
            .map(|(idx, slot)| {
                slot.occupant.filter(|&id| self.rt_available(id) && !self.insts[&id].standby).or_else(|| {
                    was_serving
                        .then(|| r.members.get(idx))
                        .flatten()
                        .map(|m| m.instance)
                        .filter(|&id| self.rt_available(id))
                })
            })
            .collect();
        let reserved: Vec<InstanceId> =
            self.rt.reservations.iter().filter(|(_, v)| v.iter().any(|m| m.execution == failed)).map(|(&i, _)| i).collect();
        for id in reserved {
            self.rt_unreserve(id, |m| m.execution == failed);
        }
        // A member preloaded for a staged plan of the serving execution keeps its load and
        // init progress: its instance is a separate one and kept loading through the stop.
        let preloaded: Vec<Option<MemberSlot>> = self
            .replica(failed)
            .slots
            .iter()
            .zip(&occupants)
            .map(|(s, id)| {
                (was_serving && s.preloaded && s.occupant.is_some() && s.occupant == *id).then(|| s.clone())
            })
            .collect();
        self.replica_mut(failed).slots.fill(MemberSlot::default());
        for (slot, kept) in preloaded.into_iter().enumerate() {
            if let Some(kept) = kept {
                self.replica_mut(failed).slots[slot] = kept;
            }
        }
        for (slot, id) in occupants.into_iter().enumerate() {
            if let Some(id) = id {
                self.rt_reserve(MemberKey { execution: successor, slot }, id);
            }
        }
    }

    pub(super) fn dispatch_actions(&mut self) -> Result<(), String> {
        if self.rt.dispatching_actions {
            return Ok(());
        }
        self.rt.dispatching_actions = true;
        while let Some((id, result)) = self.rt.action_results.pop_front() {
            self.dispatch(None, |policy, ctx| policy.on_action(ctx, id, &result))?;
        }
        self.rt.dispatching_actions = false;
        Ok(())
    }
}

// -------------------------------------------------------------------------------------------
// readout (spec §2(g)): what the output writers read

impl Driver {
    /// The runtime as the output writers read it (convergence.md §2(g)).
    pub(crate) fn readout(&self) -> &Self {
        self
    }
}

impl RuntimeReadout for Driver {
    fn roles(&self) -> Vec<Role> {
        let mut v: Vec<Role> = self.p.roles.iter().map(|r| r.role).collect();
        v.sort();
        v.dedup();
        v
    }

    fn replica_events(&self) -> &[ReplicaEventRec] {
        &self.rt.events
    }

    fn role_replica_summary(&self, role: Role, end: Time) -> RoleReplicaSummary {
        let planned = self.rt.planned(role);
        let reshard = self.role_spec(role).and_then(|s| s.pp.as_ref()).and_then(|p| p.reshard.as_ref());
        let mut s = RoleReplicaSummary {
            planned_width: planned.width,
            detect_s: self.role_detect_s(role),
            init_s: planned.init_s,
            reload: planned.reload,
            spotserve: reshard.map(|r| self.reshard_summary(role, r.init_s, planned.width)),
            ..Default::default()
        };
        super::outputs::integrate_replica_events(&self.rt.events, role, self.p.t_warm, end.min(self.p.t_end), &mut s);
        s
    }

    fn detect_stats(&self) -> BTreeMap<Role, RoleDetectStats> {
        self.roles()
            .into_iter()
            .map(|role| (role, {
                let s = self.loss.stats(role);
                RoleDetectStats {
                    detect_s: self.role_detect_s(role),
                    deferred_kills: s.deferred_kills,
                    routed_to_dead: s.routed_to_dead,
                    failed_at_detect: s.failed_at_detect,
                }
            }))
            .collect()
    }

    fn replica_members(&self) -> Vec<MemberRow> {
        let mut rows = Vec::new();
        for r in &self.rt.replicas {
            let Some(w) = r.worker else { continue };
            let Some(a) = self.rt.worker_to_exec.get(&w).filter(|a| a.key == r.key()) else { continue };
            for (slot, m) in a.members.iter().enumerate() {
                rows.push(MemberRow { key: a.key, role: a.role, slot: slot as u16, instance: m.instance, worker: Some(w.0) });
            }
        }
        rows.sort_by_key(|r| (r.key, r.slot));
        rows
    }

    fn worker_execution(&self, worker: u32) -> Option<ExecutionKey> {
        self.rt.worker_to_exec.get(&WorkerId(worker)).map(|a| a.key)
    }

    fn worker_instance(&self, worker: u32, end: PipeEnd) -> Option<InstanceId> {
        let a = self.rt.worker_to_exec.get(&WorkerId(worker))?;
        match end {
            PipeEnd::First => a.members.first(),
            PipeEnd::Last => a.members.last(),
        }
        .map(|m| m.instance)
    }
}
