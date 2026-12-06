//! PP membership and restart. Physical boot, execution readiness, and replay
//! have separate owners so a loss can invalidate each without advancing the others.

use std::collections::VecDeque;

use spotlab_core::{
    Cutover, ExecutionKey, LaunchOutcome, LaunchRequest, LayoutId, PlanScope, PpActionError,
    PpActionId, PpActionOutcome, PpFailure, PpFailureCause, PpPhysicalLoss, PpPhysicalLossKind,
    PpPlan, PpReplicaView, PpRetirement, PpStandbyAssignment, ReplicaTarget, RoleEpoch,
    SlotOccupancy, SlotTarget,
};

use super::*;

#[path = "pp_reshard.rs"]
mod reshard;
pub(super) use reshard::{SsStats, SsTxn};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PpReload {
    RemoteAll,
    #[default]
    LocalSurvivors,
}

/// SPOTLAB: PP package 3. When set (a file path), `spotlab-run` records the stage-event
/// trace of every pipelined PP worker and writes it there as JSONL (debug and the pp.md §8.3
/// gate; results are unchanged), documented in docs/schemas.md §6.1: one `{"kind": "meta", …}`
/// line per traced pool and stage count (`P`, `Q`, `budgets`, `kv`, `network`; a shrunk
/// restart adds its layout's line), one `{"kind": "batch", …}` line per submitted batch
/// (`stages` = its worker's `P`, submit time, `tau` = T/P, `stage_tau` under per-stage timing, entries `[request, attempt, start,
/// positions]`, per-stage `compute` `[start, end]`, hops `{boundary, start, end, wire_bytes}`,
/// retire time or null if dropped), then one `{"kind": "request", …}` line per request
/// (arrival, `prompt`, `output_target`, committed token times, TTFT and inter-token
/// intervals), then (PP package 4, with `--outputs full`) one `{"kind": "handoff", …}` line per
/// recorded P/D hand-off with its per-leg bytes.
pub const PP_TRACE_ENV: &str = "SPOTLAB_PP_TRACE";

/// Write `trace` as JSONL (see [`PP_TRACE_ENV`]).
pub fn write_pp_trace(
    trace: &inference_lab::simulation::PpTrace,
    handoffs: &[super::HandoffRec],
    path: &std::path::Path,
) -> Result<(), String> {
    use std::io::Write;
    let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = std::io::BufWriter::new(file);
    let mut line = |v: serde_json::Value| writeln!(out, "{v}").map_err(|e| e.to_string());
    // Field names follow the pp_trace.v1 reference (tools/pp_reference) where it has one.
    for m in trace.pools.values() {
        line(serde_json::json!({
            "kind": "meta", "pool": m.pool, "P": m.stages, "Q": m.queue_depth,
            "budgets": {
                "max_num_batched_tokens": m.max_num_batched_tokens,
                "max_num_scheduled_tokens": m.max_num_scheduled_tokens,
                "long_prefill_token_threshold": m.long_prefill_token_threshold,
                "max_num_seqs": m.max_num_seqs,
            },
            "kv": { "num_blocks": m.kv_blocks, "block_size": m.block_size },
            "network": {
                "hop_latency_s": m.hop_latency_s, "wire_bytes_per_row": m.wire_bytes_per_row,
                "graph_mode": m.graph_mode,
            },
        }))?;
    }
    for b in &trace.batches {
        let mut v = serde_json::to_value(b).map_err(|e| e.to_string())?;
        // Per-stage [start, end] in stage order (null where a stage never started).
        let stages = b.stages as usize;
        let mut compute = vec![serde_json::Value::Null; stages.max(b.computes.len())];
        for c in &b.computes {
            compute[c.stage] = serde_json::json!([c.start, c.end]);
        }
        if let Some(o) = v.as_object_mut() {
            o.remove("computes");
        }
        v["compute"] = compute.into();
        v["kind"] = "batch".into();
        line(v)?;
    }
    for (id, r) in &trace.requests {
        let ttft = r.token_times.first().map(|t| t - r.arrival);
        let itl: Vec<f64> = r.token_times.windows(2).map(|w| w[1] - w[0]).collect();
        line(serde_json::json!({
            "kind": "request", "request_id": id, "arrival": r.arrival,
            "prompt": r.prompt_tokens, "output_target": r.output_tokens,
            "token_times": r.token_times, "ttft": ttft, "itl": itl,
        }))?;
    }
    // SPOTLAB: PP package 4 (review). Hand-offs with their legs (the gate compares per-leg
    // bytes); `legs` is empty for a single-flow hand-off, `moved` null while in flight.
    for h in handoffs {
        let done = h.end.is_some();
        let legs: Vec<serde_json::Value> = h
            .legs
            .iter()
            .map(|l| {
                serde_json::json!({ "src_slot": l.src_slot, "dst_slot": l.dst_slot,
                    "src_node": l.src_node, "dst_node": l.dst_node, "layers": l.layers,
                    "bytes": l.bytes, "moved": done.then_some(l.moved) })
            })
            .collect();
        line(serde_json::json!({
            "kind": "handoff", "request_id": h.request, "start": h.start, "end": h.end,
            "bytes": h.bytes, "outcome": h.outcome, "legs": legs,
        }))?;
    }
    out.flush().map_err(|e| e.to_string())
}

/// A resolved role layout (stage weights and timing from package 3).
#[derive(Clone, Debug)]
pub struct PpRoleSpec {
    pub layout: LayoutId,
    pub gpus_per_member: u32,
    pub stages: Vec<WeightLoad>,
    pub detect_s: f64,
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
    pub stages: BTreeMap<LayoutId, Vec<spotlab_core::PpStageInfo>>,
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
    /// Per-stage loads of `layout` (the planned layout or a shrink layout).
    pub fn layout_stages(&self, layout: LayoutId) -> Option<&[WeightLoad]> {
        if layout == self.layout {
            return Some(&self.stages);
        }
        self.shrinks.iter().find(|s| s.layout == layout).map(|s| s.stages.as_slice())
    }

    /// Every layout of the role with its width, planned first.
    pub fn layouts(&self) -> Vec<(LayoutId, usize)> {
        std::iter::once((self.layout, self.stages.len()))
            .chain(self.shrinks.iter().map(|s| (s.layout, s.stages.len())))
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct PpMemberKey {
    pub execution: ExecutionKey,
    pub slot: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct MemberIntent {
    key: PpMemberKey,
    instance: InstanceId,
    gen: u64,
}

#[derive(Clone, Default)]
struct RepairSlot {
    occupant: Option<InstanceId>,
    launch: Option<LaunchRequest>,
    launch_subject: Option<InstanceId>,
    physical_gen: Option<u64>,
    retry: Option<u64>,
    attached: bool,
    loading: bool,
    loaded: bool,
    ready: bool,
}

pub(super) struct Group {
    role: Role,
    market: Market,
    layout: LayoutId,
    slots: Vec<RepairSlot>,
    worker: Option<WorkerId>,
    authorized: bool,
    draining: bool,
    /// Distinguishes actions queued together against the same slot plan.
    revision: u64,
    /// SPOTLAB: PP recovery (b). Coordinated init override (`spotserve_init_s`) of a re-shard
    /// target; `None` = `pp_restart_s`.
    init_s: Option<f64>,
    /// SPOTLAB: PP recovery (b). Part of the role's in-flight re-shard transaction.
    txn: bool,
}

#[derive(Clone)]
pub(super) struct PlacementSnapshot {
    pub key: ExecutionKey,
    role: Role,
    pub layout: LayoutId,
    pub members: Vec<ReplicaMember>,
}

type Attempt = (usize, u32);

struct Losses {
    failed: ExecutionKey,
    successor: ExecutionKey,
    role: Role,
    worker: Option<WorkerId>,
    members: Vec<Option<InstanceId>>,
    retirement: Option<PpRetirement>,
    victims: BTreeSet<PpPhysicalLoss>,
    attempts: Vec<Attempt>,
    was_serving: bool,
    /// Detection delay (arch §8.9): the worker killed in place by a zero-lead provider kill,
    /// still routable until its detection.
    dead: Option<WorkerId>,
}

pub(super) struct Detection {
    pub(super) failure: PpFailure,
    attempts: Vec<Attempt>,
    /// The dead, still-routable worker the router notices at this detection.
    dead: Option<WorkerId>,
}

pub(super) struct ReplicaEvent {
    pub time: Time,
    pub key: ExecutionKey,
    pub role: Role,
    pub transition: &'static str,
    pub state: ReplicaState,
    pub width: usize,
    pub layout: LayoutId,
    pub worker: Option<WorkerId>,
    pub members: Vec<InstanceId>,
    pub failure: Option<PpFailure>,
}

#[derive(Default)]
pub(super) struct PpState {
    pub groups: BTreeMap<ReplicaId, Group>,
    pub epochs: BTreeMap<Role, RoleEpoch>,
    pub history: BTreeMap<WorkerId, PlacementSnapshot>,
    /// Reverse indexes remain independent through the two physical phases.
    dependencies: BTreeMap<InstanceId, ExecutionKey>,
    reservations: BTreeMap<InstanceId, PpMemberKey>,
    sources: BTreeMap<InstanceId, BTreeSet<PpMemberKey>>,
    #[cfg(test)]
    pub source_fixture: BTreeMap<(Role, usize), InstanceId>,
    losses: BTreeMap<ExecutionKey, Losses>,
    holds: BTreeSet<Attempt>,
    vacancies: BTreeSet<PpMemberKey>,
    next_detection: u64,
    pub(super) detections: BTreeMap<(OrdF64, Option<ExecutionKey>, u64), Detection>,
    /// Zero-lead provider kills of PP instances whose `on_kill` waits for their detection
    /// (arch §8.9, as legacy `[policy].detect_s`): keyed by detection time, with the failures
    /// reported at the kill.
    pub(super) kill_notices: BTreeMap<(OrdF64, InstanceId), Vec<FailedInfo>>,
    /// SPOTLAB: PP recovery (b), review r3 N5. When a loss's role epoch advance becomes
    /// visible to the controller (its detection); advances not listed are visible at once.
    pub(super) epoch_visible: BTreeMap<(Role, u64), Time>,
    /// The failed execution whose dead worker is being removed at its detection, and the
    /// attempts routed to that worker while it was dead.
    detecting: Option<(ExecutionKey, Vec<Attempt>)>,
    drains: BTreeSet<ExecutionKey>,
    loads: BTreeSet<MemberIntent>,
    activations: BTreeMap<ExecutionKey, WorkerId>,
    next_action: u64,
    action_revision: BTreeMap<PpActionId, Option<u64>>,
    pub action_results: VecDeque<(PpActionId, PpActionOutcome)>,
    dispatching_actions: bool,
    pub collecting: bool,
    pub events: Vec<ReplicaEvent>,
    /// SPOTLAB: PP recovery (b). The in-flight role-wide re-shard (one per run: one role).
    pub(super) txn: Option<SsTxn>,
    next_txn: u64,
    /// SPOTLAB: PP recovery (b). Re-shard totals by role (`summary.pp.<role>.spotserve`).
    pub(super) ss: BTreeMap<Role, SsStats>,
    /// The warm fleet per PP role: its replica count and member devices per (zone, market)
    /// (`pp_spotserve`'s planned placement and the `spotserve` summary baseline).
    pub(super) warm: BTreeMap<Role, (usize, BTreeMap<(String, Market), usize>)>,
}

impl Driver {
    pub(super) fn validate_pp_roles(&mut self) -> Result<(), String> {
        for spec in &self.p.roles {
            let Some(pp) = &spec.pp else { continue };
            if !self.policy.as_ref().unwrap().supports_pp(spec.role) {
                return Err(format!("policy does not support PP role {}", spec.role));
            }
            if spec.replicas_per_instance != 1
                || pp.stages.is_empty()
                || pp.gpus_per_member == 0
                || ![pp.detect_s, pp.restart_s]
                    .into_iter()
                    .all(|s| s.is_finite() && s >= 0.0)
                || pp
                    .local_bytes_per_s
                    .is_some_and(|r| !r.is_finite() || r <= 0.0)
                || pp.deserialize_bytes_per_s.is_nan()
                || pp.deserialize_bytes_per_s <= 0.0
            {
                return Err(format!(
                    "invalid PP layout or restart parameters for {}",
                    spec.role
                ));
            }
            self.pp.epochs.insert(spec.role, RoleEpoch(0));
        }
        Ok(())
    }

    pub(super) fn is_pp_instance(&self, id: InstanceId) -> bool {
        !self.pp.epochs.is_empty()
            && self
                .insts
                .get(&id)
                .is_some_and(|i| self.pp.epochs.contains_key(&i.role))
    }

    fn pp_spec(&self, role: Role) -> &PpRoleSpec {
        self.role_spec(role).unwrap().pp.as_ref().unwrap()
    }

    fn pp_create(&mut self, role: Role, market: Market) -> ExecutionKey {
        let pp = self.pp_spec(role);
        let id = ReplicaId(self.replicas.len());
        self.pp.groups.insert(
            id,
            Group {
                role,
                market,
                layout: pp.layout,
                slots: vec![RepairSlot::default(); pp.stages.len()],
                worker: None,
                authorized: false,
                draining: false,
                revision: 0,
                init_s: None,
                txn: false,
            },
        );
        self.replicas.push(Replica {
            view: ReplicaView {
                id,
                generation: 0,
                state: ReplicaState::Orphaned,
                members: Vec::new(),
            },
        });
        self.replicas[id.0].key()
    }

    pub(super) fn setup_pp_fleet(
        &mut self,
        spec: &RoleSpec,
        ids: Vec<InstanceId>,
    ) -> Result<(), String> {
        let pp = spec.pp.as_ref().unwrap();
        let width = pp.stages.len();
        let workers = self.engine.pool_members(spec.il_pool);
        if workers.len() * width != ids.len() {
            return Err(format!(
                "PP role {}: expected complete groups of {width}",
                spec.role
            ));
        }
        for ((worker, state), instances) in workers.into_iter().zip(ids.chunks_exact(width)) {
            let market = self.insts[&instances[0]].phys.market;
            if state != WorkerState::Active
                || !instances
                    .iter()
                    .all(|id| self.insts[id].phys.market == market)
            {
                return Err(format!(
                    "PP role {}: invalid warm group or mixed market",
                    spec.role
                ));
            }
            let nodes = self
                .engine
                .memory()
                .lock()
                .unwrap()
                .member_nodes(worker.0 as usize)
                .filter(|nodes| nodes.len() == width)
                .ok_or_else(|| format!("PP worker {worker} has no ordered member nodes"))?
                .to_vec();
            let key = self.pp_create(spec.role, market);
            let warm = self.pp.warm.entry(spec.role).or_default();
            warm.0 += 1;
            for id in instances {
                let zone = self.insts[id].phys.slot.pool.zone.clone();
                *warm.1.entry((zone, market)).or_default() += 1;
            }
            for (slot, (&id, node)) in instances.iter().zip(nodes).enumerate() {
                let inst = self.insts.get_mut(&id).unwrap();
                inst.node = Some(node);
                inst.booted = true;
                if pp.local_bytes_per_s.is_some() {
                    inst.pp_checkpoint.insert((pp.layout, slot));
                }
                inst.pp_resident = Some((pp.layout, slot));
                self.pp.dependencies.insert(id, key);
            }
            self.replicas[key.replica.0].view.state = ReplicaState::Reconfiguring;
            self.pp_snapshot(key, worker, instances.to_vec());
            self.replicas[key.replica.0].view.state = ReplicaState::Serving;
            self.pp_event(key, "joined", Some(worker), instances.to_vec(), None);
        }
        if self
            .insts
            .values()
            .any(|i| i.role == spec.role && i.standby && i.phys.weights_resident)
        {
            return Err(format!(
                "PP role {}: standby cannot have resident weights",
                spec.role
            ));
        }
        Ok(())
    }

    fn pp_members(
        &self,
        role: Role,
        ids: impl IntoIterator<Item = InstanceId>,
    ) -> Vec<ReplicaMember> {
        let slots = self.pp_spec(role).gpus_per_member;
        ids.into_iter()
            .map(|instance| ReplicaMember {
                instance,
                gpu_slots: (0..slots).collect(),
            })
            .collect()
    }

    fn pp_snapshot(&mut self, key: ExecutionKey, worker: WorkerId, ids: Vec<InstanceId>) {
        let group = self.pp.groups.get_mut(&key.replica).unwrap();
        group.worker = Some(worker);
        let (role, layout) = (group.role, group.layout);
        let members = self.pp_members(role, ids.iter().copied());
        self.replicas[key.replica.0].view.members = members.clone();
        self.pp.history.insert(
            worker,
            PlacementSnapshot {
                key,
                role,
                layout,
                members,
            },
        );
        for &id in &ids {
            let inst = self.insts.get_mut(&id).unwrap();
            if !inst.replicas.contains(&key.replica) {
                inst.replicas.push(key.replica);
            }
            inst.workers.push(worker);
            inst.il_workers.push(worker.0);
        }
        self.obs_register(ids[0], &[worker.0]);
        self.pp_event(key, "attached", Some(worker), ids, None);
    }

    pub(super) fn pp_view(&self, id: ReplicaId) -> Option<PpReplicaView> {
        let group = self.pp.groups.get(&id)?;
        let view = self.replicas[id.0].view.clone();
        let role = group.role;
        let slots = group
            .slots
            .iter()
            .enumerate()
            .map(|(slot, repair)| {
                if let Some(instance) = repair.occupant {
                    if repair.attached {
                        SlotOccupancy::Attached(ReplicaMember {
                            instance,
                            gpu_slots: (0..self.pp_spec(role).gpus_per_member).collect(),
                        })
                    } else {
                        SlotOccupancy::PendingLaunch(instance)
                    }
                } else if view.state == ReplicaState::Serving && repair.launch.is_none() {
                    view.members
                        .get(slot)
                        .cloned()
                        .map_or(SlotOccupancy::Vacant, SlotOccupancy::Attached)
                } else {
                    SlotOccupancy::Vacant
                }
            })
            .collect();
        Some(PpReplicaView {
            view,
            role,
            layout: group.layout,
            market: group.market,
            instance_type: self.role_spec(role).unwrap().instance_type.clone(),
            slots,
        })
    }

    pub(super) fn pp_historical_view(
        &self,
        replica: ReplicaId,
        id: InstanceId,
    ) -> Option<ReplicaView> {
        self.pp
            .history
            .values()
            .rev()
            .find(|s| s.key.replica == replica && s.members.iter().any(|m| m.instance == id))
            .map(|s| ReplicaView {
                id: replica,
                generation: s.key.generation,
                state: ReplicaState::Orphaned,
                members: s.members.clone(),
            })
    }

    fn pp_current(&self, key: ExecutionKey) -> bool {
        self.replicas
            .get(key.replica.0)
            .is_some_and(|r| r.key() == key)
            && self.pp.groups.contains_key(&key.replica)
    }

    fn pp_available(&self, id: InstanceId) -> bool {
        self.insts
            .get(&id)
            .is_some_and(|i| i.alive() && i.noticed.is_none())
    }

    fn pp_event(
        &mut self,
        key: ExecutionKey,
        transition: &'static str,
        worker: Option<WorkerId>,
        members: Vec<InstanceId>,
        failure: Option<PpFailure>,
    ) {
        let g = &self.pp.groups[&key.replica];
        self.pp.events.push(ReplicaEvent {
            time: self.now,
            key,
            role: g.role,
            transition,
            state: self.replicas[key.replica.0].view.state,
            // The actual P of the execution the event describes (a re-slot changes it).
            width: worker
                .and_then(|w| self.pp.history.get(&w))
                .map_or(g.slots.len(), |s| s.members.len()),
            layout: worker
                .and_then(|w| self.pp.history.get(&w))
                .map_or(g.layout, |s| s.layout),
            worker,
            members,
            failure,
        });
    }

    pub(super) fn pp_action_id(&mut self, key: Option<ExecutionKey>) -> PpActionId {
        let id = PpActionId(self.pp.next_action);
        self.pp.next_action += 1;
        self.pp.action_revision.insert(
            id,
            key.and_then(|k| self.pp.groups.get(&k.replica))
                .map(|g| g.revision),
        );
        id
    }

    fn pp_action_current(
        &self,
        key: ExecutionKey,
        revision: Option<u64>,
    ) -> Result<(), PpActionError> {
        if !self.pp_current(key) || revision != Some(self.pp.groups[&key.replica].revision) {
            return Err(PpActionError::StaleGeneration);
        }
        Ok(())
    }

    fn validate_pp_plan(
        &self,
        plan: &PpPlan,
        revision: Option<u64>,
    ) -> Result<Market, PpActionError> {
        use PpActionError::*;
        if !self.pp.epochs.contains_key(&plan.role) {
            return Err(Unsupported);
        }
        if let PlanScope::RoleWide { expected, .. } = &plan.scope {
            // Role-wide plans go through `apply_pp_rolewide` (pp_spotserve only).
            return Err(if *expected != self.pp.epochs[&plan.role] {
                StaleRoleEpoch
            } else {
                Unsupported
            });
        }
        if plan.cutover != Cutover::WhenStopped {
            return Err(Unsupported);
        }
        let [target] = plan.replicas.as_slice() else {
            return Err(InvalidPlan);
        };
        let spec = self.role_spec(plan.role).unwrap();
        let pp = spec.pp.as_ref().unwrap();
        let width = pp.layout_stages(target.layout).ok_or(InvalidPlan)?.len();
        if target.slots.len() != width {
            return Err(InvalidPlan);
        }
        let existing = match target.target {
            // Planned fleets and new replicas use the planned shape only.
            ReplicaTarget::New if target.layout != pp.layout => return Err(InvalidPlan),
            ReplicaTarget::New => None,
            ReplicaTarget::Existing(key) => {
                self.pp_action_current(key, revision)?;
                let group = &self.pp.groups[&key.replica];
                if group.role != plan.role {
                    return Err(InvalidPlan);
                }
                if group.authorized
                    || (self.replicas[key.replica.0].view.state == ReplicaState::Serving
                        && !group.draining)
                {
                    return Err(Conflict);
                }
                if group.layout != target.layout {
                    return self.validate_pp_relayout(plan, key, spec.instance_type.as_str());
                }
                Some((key, group))
            }
        };
        let mut market = existing.map(|(_, g)| g.market);
        let mut used = BTreeSet::new();
        for (slot, target) in target.slots.iter().enumerate() {
            let prior = existing.and_then(|(_, g)| g.slots[slot].occupant);
            let current = existing.and_then(|(key, _)| {
                let view = &self.replicas[key.replica.0].view;
                (view.state == ReplicaState::Serving)
                    .then(|| view.members.get(slot))
                    .flatten()
                    .map(|m| m.instance)
            });
            let wanted_market = match target {
                SlotTarget::Vacant => {
                    if prior.is_some() {
                        return Err(Conflict);
                    }
                    continue;
                }
                // The unified contract's standby promotion; this driver takes `assign_pp_standby`.
                SlotTarget::PromoteStandby(_) => return Err(InvalidPlan),
                SlotTarget::Launch(launch) => {
                    if launch.role != plan.role
                        || launch.instance_type != spec.instance_type
                        || launch.standby
                        || launch.weights_resident
                    {
                        return Err(InvalidPlan);
                    }
                    if prior.is_some() || current.is_some_and(|id| self.pp_available(id)) {
                        return Err(Conflict);
                    }
                    launch.market
                }
                SlotTarget::KeepReservation(id) | SlotTarget::Use(id) => {
                    let inst = self
                        .insts
                        .get(id)
                        .filter(|i| i.role == plan.role && self.pp_available(*id))
                        .ok_or(InvalidPlan)?;
                    if !used.insert(*id)
                        || prior.is_some_and(|other| other != *id)
                        || current.is_some_and(|old| old != *id && self.pp_available(old))
                    {
                        return Err(Conflict);
                    }
                    if let Some(reservation) = self.pp.reservations.get(id) {
                        if !existing.is_some_and(|(key, _)| {
                            reservation.execution == key && reservation.slot == slot
                        }) {
                            return Err(Conflict);
                        }
                    }
                    if let Some(owner) = self.pp.dependencies.get(id) {
                        if !existing.is_some_and(|(key, _)| {
                            *owner == key
                                && self.replicas[key.replica.0]
                                    .view
                                    .members
                                    .get(slot)
                                    .is_some_and(|m| m.instance == *id)
                        }) {
                            return Err(Conflict);
                        }
                    }
                    if matches!(target, SlotTarget::KeepReservation(_)) && prior != Some(*id) {
                        return Err(InvalidPlan);
                    }
                    if matches!(target, SlotTarget::Use(_))
                        && (!inst.booted
                            || (!inst.standby
                                && prior != Some(*id)
                                && !self.pp.dependencies.contains_key(id)))
                    {
                        return Err(InvalidPlan);
                    }
                    inst.phys.market
                }
            };
            if market
                .replace(wanted_market)
                .is_some_and(|m| m != wanted_market)
            {
                return Err(InvalidPlan);
            }
        }
        market.ok_or(InvalidPlan)
    }

    /// SPOTLAB: PP recovery (pp.md §6.5 "Restart smaller on survivors"). A plan that changes a
    /// stopped replica's layout (shrink to P' < P, or restore to P) re-slots its members: the
    /// new engine re-splits the layers, so slot indexes carry no stage identity across it.
    /// `Use` names a survivor this execution reserved (any old slot) or a booted, unassigned
    /// standby; `Launch` fills a slot; `KeepReservation` is not meaningful and is rejected.
    /// Old reservations the plan drops must be booted (they are released, still billed).
    fn validate_pp_relayout(
        &self,
        plan: &PpPlan,
        key: ExecutionKey,
        instance_type: &str,
    ) -> Result<Market, PpActionError> {
        use PpActionError::*;
        let group = &self.pp.groups[&key.replica];
        if self.replicas[key.replica.0].view.state != ReplicaState::Orphaned {
            return Err(Conflict);
        }
        let mut used = BTreeSet::new();
        for target in &plan.replicas[0].slots {
            match target {
                SlotTarget::Vacant => {}
                SlotTarget::KeepReservation(_) | SlotTarget::PromoteStandby(_) => return Err(InvalidPlan),
                SlotTarget::Launch(launch) => {
                    if launch.role != plan.role
                        || launch.instance_type != instance_type
                        || launch.standby
                        || launch.weights_resident
                        || launch.market != group.market
                    {
                        return Err(InvalidPlan);
                    }
                }
                SlotTarget::Use(id) => {
                    let inst = self
                        .insts
                        .get(id)
                        .filter(|i| i.role == plan.role && i.booted && self.pp_available(*id))
                        .ok_or(InvalidPlan)?;
                    if inst.phys.market != group.market {
                        return Err(InvalidPlan);
                    }
                    if !used.insert(*id) || self.pp.dependencies.contains_key(id) {
                        return Err(Conflict);
                    }
                    match self.pp.reservations.get(id) {
                        Some(r) if r.execution == key => {}
                        Some(_) => return Err(Conflict),
                        None if inst.standby => {}
                        None => return Err(InvalidPlan),
                    }
                }
            }
        }
        if group.slots.iter().any(|s| {
            s.occupant.is_some_and(|id| !used.contains(&id) && !self.insts[&id].booted)
        }) {
            return Err(Conflict);
        }
        Ok(group.market)
    }

    pub(super) fn apply_pp_plan(
        &mut self,
        id: PpActionId,
        plan: PpPlan,
        subject: Option<InstanceId>,
    ) -> Result<PpActionOutcome, String> {
        if matches!(plan.scope, PlanScope::RoleWide { .. })
            && self.role_spec(plan.role).and_then(|s| s.pp.as_ref()).is_some_and(|p| p.reshard.is_some())
        {
            self.pp.action_revision.remove(&id);
            return self.apply_pp_rolewide(plan);
        }
        let revision = self.pp.action_revision.remove(&id).flatten();
        let market = match self.validate_pp_plan(&plan, revision) {
            Ok(market) => market,
            Err(err) => return Ok(PpActionOutcome::Rejected(err)),
        };
        let target = plan.replicas.into_iter().next().unwrap();
        let key = match target.target {
            ReplicaTarget::Existing(key) => key,
            ReplicaTarget::New => self.pp_create(plan.role, market),
        };
        let stopped = self.replicas[key.replica.0].view.state == ReplicaState::Orphaned;
        self.pp.groups.get_mut(&key.replica).unwrap().revision += 1;
        if self.pp.groups[&key.replica].layout != target.layout {
            // Re-slot (validated): release the old reservations, then reserve per the plan.
            let group = self.pp.groups.get_mut(&key.replica).unwrap();
            let old = std::mem::take(&mut group.slots);
            group.slots = vec![RepairSlot::default(); target.slots.len()];
            group.layout = target.layout;
            for id in old.iter().filter_map(|s| s.occupant) {
                self.pp.reservations.remove(&id);
            }
        }
        for (slot, target) in target.slots.into_iter().enumerate() {
            let member = PpMemberKey {
                execution: key,
                slot,
            };
            match target {
                SlotTarget::Vacant | SlotTarget::KeepReservation(_) => {}
                SlotTarget::PromoteStandby(_) => unreachable!("rejected when the plan was validated"),
                SlotTarget::Use(instance) => {
                    if stopped || !self.pp.dependencies.contains_key(&instance) {
                        self.pp_reserve(member, instance);
                    }
                }
                SlotTarget::Launch(req) => {
                    let entry = &mut self.pp.groups.get_mut(&key.replica).unwrap().slots[slot];
                    if entry.launch.as_ref() != Some(&req) || entry.retry.is_none() {
                        entry.launch = Some(req);
                        entry.retry = None;
                        let placement = self.replicas[key.replica.0]
                            .view
                            .members
                            .get(slot)
                            .map(|m| m.instance);
                        entry.launch_subject = entry.launch_subject.or(placement).or(subject);
                        self.pp_launch(member)?;
                    }
                }
            }
        }
        if stopped {
            self.replicas[key.replica.0].view.state = ReplicaState::Reconfiguring;
            self.pp.groups.get_mut(&key.replica).unwrap().authorized = true;
        }
        let members = self.pp.groups[&key.replica]
            .slots
            .iter()
            .filter_map(|s| s.occupant)
            .collect();
        self.pp_event(key, "planned", None, members, None);
        if stopped {
            self.pp_authorize(key);
        }
        Ok(PpActionOutcome::Applied {
            keys: vec![key],
            transaction: None,
        })
    }

    pub(super) fn apply_pp_standby(
        &mut self,
        id: PpActionId,
        assignment: PpStandbyAssignment,
    ) -> PpActionOutcome {
        use PpActionError::*;
        let revision = self.pp.action_revision.remove(&id).flatten();
        let PpStandbyAssignment {
            execution,
            slot,
            instance,
        } = assignment;
        if let Err(err) = self.pp_action_current(execution, revision) {
            return PpActionOutcome::Rejected(err);
        }
        let group = &self.pp.groups[&execution.replica];
        if !self.insts.get(&instance).is_some_and(|i| {
            i.standby
                && i.booted
                && i.role == group.role
                && i.phys.market == group.market
                && self.pp_available(instance)
                && !i.phys.weights_resident
        }) || slot >= group.slots.len()
        {
            return PpActionOutcome::Rejected(InvalidPlan);
        }
        if self.pp.reservations.contains_key(&instance)
            || self.pp.dependencies.contains_key(&instance)
            || group.slots[slot].occupant.is_some()
            || (!group.authorized && !group.draining)
            || (self.replicas[execution.replica.0].view.state == ReplicaState::Serving
                && self.replicas[execution.replica.0]
                    .view
                    .members
                    .get(slot)
                    .is_some_and(|m| self.pp_available(m.instance)))
        {
            return PpActionOutcome::Rejected(Conflict);
        }
        self.pp.groups.get_mut(&execution.replica).unwrap().revision += 1;
        let key = PpMemberKey { execution, slot };
        self.pp_reserve(key, instance);
        self.pp_install_member(key, instance);
        PpActionOutcome::Applied {
            keys: vec![execution],
            transaction: None,
        }
    }

    fn pp_reserve(&mut self, key: PpMemberKey, instance: InstanceId) {
        self.pp.reservations.insert(instance, key);
        let entry = &mut self
            .pp
            .groups
            .get_mut(&key.execution.replica)
            .unwrap()
            .slots[key.slot];
        entry.occupant = Some(instance);
        entry.retry = None;
    }

    fn pp_launch(&mut self, member: PpMemberKey) -> Result<(), String> {
        let slot = &mut self
            .pp
            .groups
            .get_mut(&member.execution.replica)
            .unwrap()
            .slots[member.slot];
        slot.retry = None;
        let Some(req) = slot.launch.clone() else {
            return Ok(());
        };
        let subject = slot.launch_subject;
        let mut ctx = DriverCtx::new(self, subject);
        let result = ctx.reserve_launch(req);
        let (mut actions, errors) = ctx.finish();
        if let Some(e) = errors.into_iter().next() {
            return Err(format!("PP launch: {e}"));
        }
        match result {
            LaunchOutcome::Launched(instance) | LaunchOutcome::Scheduled { id: instance, .. } => {
                self.pp_reserve(member, instance);
                let Some(Action::Launch(launch)) = actions.pop() else {
                    unreachable!()
                };
                self.apply_launch(launch, subject)?;
                self.pp_install_member(member, instance);
            }
            LaunchOutcome::Unavailable { until } => self.pp_schedule_retry(member, until),
        }
        Ok(())
    }

    fn pp_schedule_retry(&mut self, member: PpMemberKey, until: Time) {
        let slot = &mut self
            .pp
            .groups
            .get_mut(&member.execution.replica)
            .unwrap()
            .slots[member.slot];
        if slot.retry.is_some() || slot.launch.is_none() {
            return;
        }
        let token = self.ext_seq;
        slot.retry = Some(token);
        let at = if until.is_finite() && until > self.now {
            until
        } else {
            self.now + 60.0
        };
        self.ext_push(
            at,
            C_PP_RETRY,
            member.execution.replica.0 as u64,
            Ext::PpRetry(member, token),
        );
    }

    pub(super) fn pp_retries(&mut self, t: Time) -> Result<(), String> {
        let due: Vec<_> = self
            .ext
            .iter()
            .take_while(|(k, _)| k.0 .0 <= t)
            .filter_map(|(k, e)| matches!(e, Ext::PpRetry(..)).then_some(*k))
            .collect();
        for key in due {
            let Ext::PpRetry(member, token) = self.ext.remove(&key).unwrap() else {
                unreachable!()
            };
            if self.pp_current(member.execution) {
                let g = &self.pp.groups[&member.execution.replica];
                // A re-slot may have narrowed the plan since this retry was armed.
                let Some(slot) = g.slots.get(member.slot) else { continue };
                if slot.retry == Some(token)
                    && slot.occupant.is_none()
                    && (g.authorized || g.draining)
                {
                    self.pp_launch(member)?;
                }
            }
        }
        Ok(())
    }

    fn pp_authorize(&mut self, key: ExecutionKey) {
        let width = self.pp.groups[&key.replica].slots.len();
        for slot in 0..width {
            let member = PpMemberKey {
                execution: key,
                slot,
            };
            if let Some(id) = self.pp.groups[&key.replica].slots[slot].occupant {
                self.pp_install_member(member, id);
            }
        }
    }

    fn pp_install_member(&mut self, key: PpMemberKey, instance: InstanceId) {
        if self.pp.groups[&key.execution.replica].authorized && self.pp_available(instance) {
            self.pp.dependencies.insert(instance, key.execution);
            #[cfg(test)]
            {
                let role = self.pp.groups[&key.execution.replica].role;
                if let Some(&source) = self.pp.source_fixture.get(&(role, key.slot)) {
                    if self.pp_available(source) {
                        self.pp.sources.entry(source).or_default().insert(key);
                    }
                }
            }
            self.pp_wake_load(key, instance);
        }
    }

    fn pp_wake_load(&mut self, key: PpMemberKey, instance: InstanceId) {
        let slot = &self.pp.groups[&key.execution.replica].slots[key.slot];
        if self.insts[&instance].booted && !slot.loading {
            self.pp.loads.insert(MemberIntent {
                key,
                instance,
                gen: self.insts[&instance].gen,
            });
        }
    }

    fn pp_member_current(&self, key: PpMemberKey, instance: InstanceId) -> bool {
        self.pp_current(key.execution)
            && self.pp.groups[&key.execution.replica].authorized
            && self.pp.groups[&key.execution.replica].slots[key.slot].occupant == Some(instance)
            && self.pp_available(instance)
    }

    pub(super) fn pp_run_stage(
        &mut self,
        id: InstanceId,
        stage: Stage,
        pp: Option<PpMemberKey>,
    ) -> Result<Option<InstanceId>, String> {
        if !self.pp_available(id) {
            return Ok(None);
        }
        self.tr(|| format!("stage:{}:{stage:?}", id.0));
        match stage {
            Stage::LaunchStart => self.start_running(id, self.now)?,
            Stage::BootDone => {
                self.insts.get_mut(&id).unwrap().booted = true;
                if let Some(&key) = self.pp.reservations.get(&id) {
                    if self.pp_member_current(key, id) {
                        self.pp_wake_load(key, id);
                    }
                } else if self.insts[&id].standby {
                    let inst = self.insts.get_mut(&id).unwrap();
                    inst.set_state(self.now, LifecycleState::Standby);
                    inst.ready_s = Some(self.now);
                    self.event("ready_join", Some(id), None, json!({ "standby": true }));
                    // A booted, unassigned standby is ready for a typed slot assignment or a
                    // `Use` slot: the policy hears `on_ready` after this phase's stages.
                    return Ok(Some(id));
                }
            }
            Stage::LoadDone | Stage::InitDone => {
                let Some(key) = pp.filter(|&key| self.pp_member_current(key, id)) else {
                    return Ok(None);
                };
                if stage == Stage::LoadDone {
                    self.pp_deserialized(key, id);
                } else {
                    self.pp_ready(key, id)?;
                }
            }
            Stage::PromoteDone => return Err("legacy promotion on a PP member".into()),
        }
        Ok(None)
    }

    fn pp_deserialized(&mut self, key: PpMemberKey, id: InstanceId) {
        let group = self.pp.groups.get_mut(&key.execution.replica).unwrap();
        let slot = &mut group.slots[key.slot];
        if slot.loaded {
            return;
        }
        slot.loaded = true;
        let role = group.role;
        let layout = group.layout;
        let all_loaded = group.slots.iter().all(|s| s.loaded);
        let init_s = group.init_s;
        if self.pp_spec(role).retain_checkpoints {
            self.insts.get_mut(&id).unwrap().pp_checkpoint.insert((layout, key.slot));
        }
        if all_loaded {
            let at = self.now + init_s.unwrap_or(self.pp_spec(role).restart_s);
            let members: Vec<_> = self.pp.groups[&key.execution.replica]
                .slots
                .iter()
                .map(|s| s.occupant.unwrap())
                .collect();
            for member in members {
                self.insts
                    .get_mut(&member)
                    .unwrap()
                    .set_state(self.now, LifecycleState::Initializing);
                self.schedule_stage(member, Stage::InitDone, at);
            }
        }
    }

    fn pp_ready(&mut self, key: PpMemberKey, id: InstanceId) -> Result<(), String> {
        let group = self.pp.groups.get_mut(&key.execution.replica).unwrap();
        let slot = &mut group.slots[key.slot];
        if !slot.loaded || slot.ready {
            return Ok(());
        }
        slot.ready = true;
        self.insts.get_mut(&id).unwrap().load = None;
        if group.slots.iter().all(|s| s.ready) {
            let role = group.role;
            let ids: Vec<_> = group.slots.iter().map(|s| s.occupant.unwrap()).collect();
            let nodes: Vec<_> = ids.iter().map(|id| self.insts[id].node.unwrap()).collect();
            let pool = self.role_spec(role).unwrap().il_pool;
            let worker = self
                .engine
                .add_worker_at(pool, Placement::MemberNodes(&nodes), None)?;
            self.pp_snapshot(key.execution, worker, ids);
            self.pp.activations.insert(key.execution, worker);
        }
        Ok(())
    }

    pub(super) fn pp_finish_source_read(&mut self, key: PpMemberKey) {
        self.pp.sources.retain(|_, keys| {
            keys.remove(&key);
            !keys.is_empty()
        });
    }

    fn pp_start_load(&mut self, intent: MemberIntent) -> Result<(), String> {
        let MemberIntent { key, instance, gen } = intent;
        if !self.pp_member_current(key, instance) || self.insts[&instance].gen != gen {
            return Ok(());
        }
        let group = self.pp.groups.get_mut(&key.execution.replica).unwrap();
        let slot = &mut group.slots[key.slot];
        if slot.loading {
            return Ok(());
        }
        slot.loading = true;
        slot.attached = true;
        slot.physical_gen = Some(gen);
        let (role, group_layout) = (group.role, group.layout);
        if let Some((plan, donors)) = self.pp_txn_load_plan(key, instance)? {
            if plan.stages.is_empty() {
                self.pp_finish_source_read(key);
            }
            let first = self.flows.len();
            self.execute_load_plan(instance, self.now, plan)?;
            self.pp_txn_register_legs(first, donors);
            return Ok(());
        }
        let layout = self.pp_spec(role);
        // A survivor reloads locally only from a confirmed checkpoint of this exact stage of
        // this layout; a re-split (shrink or restore) stage falls back to the remote loader.
        let local_rate = (layout.reload == PpReload::LocalSurvivors
            && self.insts[&instance].pp_checkpoint.contains(&(group_layout, key.slot)))
        .then_some(layout.local_bytes_per_s)
        .flatten();
        let source = self.pp.sources.iter().find_map(|(id, keys)| {
            keys.contains(&key)
                .then(|| IlEndpoint::Node(self.insts[id].node.unwrap()))
        });
        let stages = layout.layout_stages(group_layout).expect("validated plan layout");
        let plan = stages[key.slot].pp_member_plan(
            &self.insts[&instance],
            key,
            local_rate,
            layout.deserialize_bytes_per_s,
            source,
        )?;
        if plan.stages.is_empty() {
            self.pp_finish_source_read(key);
        }
        self.execute_load_plan(instance, self.now, plan)
    }

    /// The latest pending PP detection (arch §8.9): every queued loss detection, with or without
    /// a dead routable worker, and every deferred zero-lead `on_kill`. As for legacy roles, the
    /// run reaches it so the policy learns of the loss (and what was routed to a dead worker
    /// resolves); `max_tail` still caps the run.
    pub(super) fn pp_last_detection(&self) -> Time {
        self.pp
            .detections
            .keys()
            .map(|k| k.0 .0)
            .chain(self.pp.kill_notices.keys().map(|k| k.0 .0))
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Whether a PP detection or deferred kill notification is pending.
    pub(super) fn pp_detection_pending(&self) -> bool {
        !self.pp.detections.is_empty() || !self.pp.kill_notices.is_empty()
    }

    /// Whether the policy hears of `id`'s provider kill only at its detection: a zero-lead kill
    /// of a PP instance whose role has `pp_detect_s > 0` (arch §8.9). The physical effects
    /// (capacity, billing) stay at the kill.
    pub(super) fn pp_defers_kill_notice(&self, id: InstanceId) -> bool {
        self.is_pp_instance(id)
            && self.pp_zero_lead(id)
            && self.pp_spec(self.insts[&id].role).detect_s > 0.0
    }

    /// Queues `id`'s `on_kill` (with `failures`) for its detection.
    pub(super) fn pp_defer_kill_notice(&mut self, id: InstanceId, failures: Vec<FailedInfo>) {
        let at = self.now + self.pp_spec(self.insts[&id].role).detect_s;
        self.pp.kill_notices.insert((OrdF64(at), id), failures);
    }

    /// §8.2 step 1b: the deferred PP kill notifications due at `t`, by instance id.
    pub(super) fn pp_kill_notices_due(&mut self, t: Time) -> Vec<(InstanceId, Vec<FailedInfo>)> {
        let mut due = Vec::new();
        while self.pp.kill_notices.first_key_value().is_some_and(|(k, _)| k.0 .0 <= t) {
            let ((_, id), failures) = self.pp.kill_notices.pop_first().unwrap();
            due.push((id, failures));
        }
        due.sort_by_key(|(id, _)| *id);
        due
    }

    pub(super) fn pp_next_external(&self) -> Option<Time> {
        if !self.pp.loads.is_empty()
            || self.pp_activation_due()
            || !self.pp.drains.is_empty()
            || !self.pp.action_results.is_empty()
            || self.engine.pp_batch_pending()
            || self.pp_txn_due()
        {
            return Some(self.now);
        }
        let detection = self.pp.detections.first_key_value().map(|(k, _)| k.0 .0);
        let notice = self.pp.kill_notices.first_key_value().map(|(k, _)| k.0 .0);
        match (detection, notice) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// A queued activation `pp_start` can act on now. A re-shard target waits (not due) until
    /// every target of its transaction has one; without `pp_spotserve` no group is `txn`.
    fn pp_activation_due(&self) -> bool {
        let txn = |k: &ExecutionKey| self.pp.groups.get(&k.replica).is_some_and(|g| g.txn);
        self.pp.activations.keys().any(|k| !txn(k))
            || self.pp.txn.as_ref().is_some_and(|t| {
                // Review r3 (N1): a held transaction (broken fence) never publishes, so its
                // targets are not due; time advances to the detection that aborts it.
                t.staging
                    && !t.keys.is_empty()
                    && t.keys.iter().all(|k| self.pp.activations.contains_key(k))
                    && !self.ss_fence_broken(t)
            })
    }

    pub(super) fn pp_start(&mut self) -> Result<(), String> {
        // A deferred action during a timer can queue detection after the
        // dispatch phase of process_external. Settle that work first.
        if self.pp.detections.first_key_value().is_some_and(|(key, _)| key.0 .0 <= self.now)
            || !self.pp.drains.is_empty()
            || !self.pp.action_results.is_empty()
        {
            return Ok(());
        }
        if self.pp_txn_step()? {
            return Ok(());
        }
        while let Some(intent) = self.pp.loads.pop_first() {
            self.pp_start_load(intent)?;
            if self.engine.next_queued_event_time().is_some_and(|t| t <= self.now)
                || self
                    .ext
                    .first_key_value()
                    .is_some_and(|(key, _)| key.0 .0 <= self.now)
            {
                return Ok(());
            }
        }
        if self.pp_txn_publish()? {
            return Ok(());
        }
        // Re-shard targets publish together (above); others activate one at a time.
        let next = self
            .pp
            .activations
            .iter()
            .find(|(k, _)| !self.pp.groups.get(&k.replica).is_some_and(|g| g.txn))
            .map(|(&k, &w)| (k, w));
        if let Some((key, worker)) = next {
            self.pp.activations.remove(&key);
            if self.pp_current(key) && self.pp.groups[&key.replica].worker == Some(worker) {
                let group = &self.pp.groups[&key.replica];
                if group.slots.iter().all(|s| {
                    s.ready
                        && s.occupant.is_some_and(|id| {
                            self.pp_available(id) && s.physical_gen == Some(self.insts[&id].gen)
                        })
                }) {
                    return self.pp_activate(key, worker);
                }
            }
        }
        if !self.pp.epochs.is_empty() {
            self.submit_pending()?;
        }
        // Submission can enqueue same-time IL arrivals. Drain them and any
        // ensuing completions before starting the next PP batch.
        if self.engine.next_queued_event_time().is_none_or(|t| t > self.now) {
            self.engine.release_pp_batch();
        }
        Ok(())
    }

    fn pp_activate(&mut self, key: ExecutionKey, worker: WorkerId) -> Result<(), String> {
        self.engine.activate_pp_worker(worker)?;
        let group = self.pp.groups.get_mut(&key.replica).unwrap();
        let ids: Vec<_> = group.slots.iter().map(|s| s.occupant.unwrap()).collect();
        group.authorized = false;
        group.slots.fill(RepairSlot::default());
        self.replicas[key.replica.0].view.state = ReplicaState::Serving;
        self.pp.epochs.get_mut(&group.role).unwrap().0 += 1;
        let layout = self.pp.groups[&key.replica].layout;
        for (slot, &id) in ids.iter().enumerate() {
            self.pp.reservations.remove(&id);
            let inst = self.insts.get_mut(&id).unwrap();
            inst.pp_resident = Some((layout, slot));
            if inst.standby {
                inst.standby = false;
                inst.promote_applied_s = Some(self.now);
                inst.promoted_s = Some(self.now);
            }
            inst.ready_s.get_or_insert(self.now);
            inst.draining_since = None;
            inst.set_state(self.now, LifecycleState::Serving);
            self.event("ready_join", Some(id), None, json!({ "standby": false }));
        }
        self.pp_event(key, "joined", Some(worker), ids, None);
        self.tr(|| format!("joined:{}", worker.0));
        self.submit_pending()?;
        self.dispatch(None, |p, c| p.on_replica_ready(c, key))
    }

    pub(super) fn pp_notice_worker(&self, instance: InstanceId) -> Option<WorkerId> {
        let key = self.pp.dependencies.get(&instance)?;
        self.pp_current(*key).then(|| self.pp.groups[&key.replica].worker).flatten()
    }

    pub(super) fn pp_failure_role(&self, pool: PoolId, worker: Option<WorkerId>) -> Option<Role> {
        if let Some(worker) = worker {
            if let Some(p) = self.pp.history.get(&worker) {
                return Some(p.role);
            }
            if self.worker_replica.contains_key(&worker) {
                return None;
            }
        }
        self.p
            .roles
            .iter()
            .find(|spec| spec.il_pool == pool && spec.pp.is_some())
            .map(|s| s.role)
    }

    pub(super) fn pp_accept_failure(&self, i: usize, attempt: u32) -> bool {
        let r = &self.buf.reqs[i];
        r.status == Status::InEngine
            && r.attempts == attempt
            && !self.pp.holds.contains(&(i, attempt))
    }

    pub(super) fn pp_has_hold(&self, i: usize) -> bool {
        self.pp.holds.contains(&(i, self.buf.reqs[i].attempts))
    }

    pub(super) fn pp_hold_failure(
        &mut self,
        role: Role,
        worker: Option<WorkerId>,
        i: usize,
        reason: FailKind,
        at: Time,
    ) {
        let request = &mut self.buf.reqs[i];
        let attempt = (i, request.attempts);
        self.pp.holds.insert(attempt);
        let key = worker.and_then(|w| self.pp.history.get(&w)).map(|s| s.key);
        if let Some(loss) = key.and_then(|k| self.pp.losses.get_mut(&k)) {
            loss.attempts.push(attempt);
        } else if let Some((_, routed)) =
            self.pp.detecting.as_mut().filter(|(k, _)| Some(*k) == key)
        {
            // Routed to a dead worker (arch §8.9): fails with its detected loss.
            request.recovery.push(RecoveryMark {
                t: at,
                kind: "failed",
                instance: request.instance,
            });
            routed.push(attempt);
        } else {
            request.recovery.push(RecoveryMark {
                t: at,
                kind: "failed",
                instance: request.instance,
            });
            let id = request.id.clone();
            self.pp_queue_detection(
                PpFailure {
                    role,
                    failed_execution: key,
                    expected_repair: None,
                    cause: PpFailureCause::RequestFailure(reason),
                    failed: vec![id],
                    occurred_at: at,
                    detect_at: at,
                },
                vec![attempt],
                None,
            );
        }
    }

    pub(super) fn pp_worker_removed(&mut self, worker: WorkerId, killed: bool) {
        let snapshot = &self.pp.history[&worker];
        for member in &snapshot.members {
            self.insts
                .get_mut(&member.instance)
                .unwrap()
                .workers
                .retain(|w| *w != worker);
        }
        if !killed
            && self.pp_current(snapshot.key)
            && self.pp.groups[&snapshot.key.replica].worker == Some(worker)
        {
            self.pp.drains.insert(snapshot.key);
        }
    }

    fn pp_vacate(&mut self, id: InstanceId) {
        let Some(member) = self.pp.reservations.remove(&id) else {
            return;
        };
        if self.pp_current(member.execution) {
            let group = self.pp.groups.get_mut(&member.execution.replica).unwrap();
            let slot = &mut group.slots[member.slot];
            let launch = slot.launch.take();
            *slot = RepairSlot {
                launch,
                launch_subject: Some(id),
                ..RepairSlot::default()
            };
            self.pp.vacancies.insert(member);
        }
    }

    fn pp_execution_owners(&self, id: InstanceId) -> BTreeSet<ExecutionKey> {
        self.pp
            .dependencies
            .get(&id)
            .copied()
            .into_iter()
            .chain(
                self.pp
                    .sources
                    .get(&id)
                    .into_iter()
                    .flatten()
                    .map(|k| k.execution),
            )
            .collect()
    }

    pub(super) fn pp_end_instance(
        &mut self,
        id: InstanceId,
        kind: EndKind,
    ) -> Result<Vec<FailedInfo>, String> {
        let cause = match kind {
            EndKind::ProviderKill => PpPhysicalLoss {
                instance: id,
                event: self.insts[&id].cause_event_id,
                kind: PpPhysicalLossKind::ProviderKill,
            },
            EndKind::UserTerminate => PpPhysicalLoss {
                instance: id,
                event: None,
                kind: PpPhysicalLossKind::UserTerminate,
            },
        };
        // arch §8.9, as for legacy roles: only a zero-lead provider kill waits for detection
        // (a noticed instance's controller knows its deadline), and the dead worker stays
        // routable until then.
        let zero_lead = matches!(kind, EndKind::ProviderKill) && self.pp_zero_lead(id);
        let owners = self.pp_execution_owners(id);
        // A serving execution and its replacement slot are independent owners.
        if self
            .pp
            .reservations
            .get(&id)
            .is_some_and(|k| !owners.contains(&k.execution))
        {
            self.pp_vacate(id);
        }
        let mut failures = Vec::new();
        for key in owners {
            let role = self.pp.groups[&key.replica].role;
            let defer = zero_lead && self.pp_spec(role).detect_s > 0.0;
            self.pp_invalidate_as(key, None, defer)?;
            if let Some(loss) = self.pp.losses.get_mut(&key) {
                loss.victims.insert(cause.clone());
                failures.extend(loss.attempts.iter().map(|&(i, _)| {
                    let r = &self.buf.reqs[i];
                    FailedInfo {
                        id: r.id.clone(),
                        instance: r.instance,
                        reason: FailKind::WorkerKilled,
                        t: self.now,
                    }
                }));
            }
        }
        self.cancel_load(id)?;
        self.pp_txn_instance_lost(id);
        if let Some(node) = self.insts[&id].node {
            self.engine.end_pp_node(node)?;
        }
        failures.sort_by(|a, b| a.id.cmp(&b.id));
        failures.dedup_by(|a, b| a.id == b.id);
        Ok(failures)
    }

    pub(super) fn pp_startup_notice(&mut self, id: InstanceId) -> Result<(), String> {
        let owners = self.pp_execution_owners(id);
        if self
            .pp
            .reservations
            .get(&id)
            .is_some_and(|k| !owners.contains(&k.execution))
        {
            self.pp_vacate(id);
        }
        for key in owners {
            if self.pp_current(key)
                && self.replicas[key.replica.0].view.state == ReplicaState::Reconfiguring
            {
                self.pp_invalidate(key, Some(PpRetirement::StartupNotice))?;
            }
        }
        Ok(())
    }

    pub(super) fn pp_kill_workers(&mut self, id: InstanceId) -> Result<(), String> {
        if let Some(key) = self.pp.dependencies.get(&id).copied() {
            self.pp_invalidate(key, Some(PpRetirement::PolicyKillWorkers))?;
        }
        Ok(())
    }

    /// Whether `id`'s provider kill came with no notice lead.
    fn pp_zero_lead(&self, id: InstanceId) -> bool {
        self.insts[&id].noticed.is_some_and(|(at, deadline)| deadline <= at)
    }

    fn pp_invalidate(
        &mut self,
        key: ExecutionKey,
        retirement: Option<PpRetirement>,
    ) -> Result<(), String> {
        self.pp_invalidate_as(key, retirement, false)
    }

    /// [`Self::pp_invalidate`]; with `defer`, the serving worker dies in place
    /// (`Engine::kill_worker_deferred`) until the loss is detected (arch §8.9).
    fn pp_invalidate_as(
        &mut self,
        key: ExecutionKey,
        retirement: Option<PpRetirement>,
        defer: bool,
    ) -> Result<(), String> {
        if !self.pp_current(key) || self.pp.losses.contains_key(&key) {
            return Ok(());
        }
        let group = self.pp.groups.get_mut(&key.replica).unwrap();
        let (role, worker, authorized) = (group.role, group.worker.take(), group.authorized);
        group.authorized = false;
        group.draining = false;
        let replica = &mut self.replicas[key.replica.0];
        let was_serving = replica.view.state == ReplicaState::Serving;
        let members: Vec<_> = if authorized {
            group.slots.iter().map(|s| s.occupant).collect()
        } else {
            replica
                .view
                .members
                .iter()
                .map(|m| Some(m.instance))
                .collect()
        };
        let (_, successor) = replica.invalidate();
        self.pp.activations.remove(&key);
        self.pp.loads.retain(|intent| intent.key.execution != key);
        self.pp.drains.remove(&key);
        // Keep reverse lookups until both physical phases finish. Kill reports
        // arrive synchronously and are collected under the old execution.
        self.pp.losses.insert(
            key,
            Losses {
                failed: key,
                successor,
                role,
                worker,
                members: members.clone(),
                retirement,
                victims: BTreeSet::new(),
                attempts: Vec::new(),
                was_serving,
                dead: None,
            },
        );
        for id in members.into_iter().flatten() {
            self.cancel_load(id)?;
            let inst = self.insts.get_mut(&id).unwrap();
            if !inst.alive() {
                continue;
            }
            if inst.standby {
                if inst.noticed.is_none() {
                    inst.set_state(self.now, LifecycleState::Standby);
                }
            } else if inst.booted {
                inst.set_state(self.now, LifecycleState::WorkersKilled);
            }
        }
        if let Some(worker) = worker.filter(|&w| self.engine.worker_state(w).is_some()) {
            let pool = self.role_spec(role).unwrap().il_pool;
            if defer {
                self.engine.kill_worker_deferred(pool, worker)?;
            } else {
                self.engine.kill_worker(pool, worker)?;
            }
            let infos = self.drain_kill_reports(1)?;
            if !infos.is_empty() {
                return Err("legacy request failure during PP worker retirement".into());
            }
            if self.engine.worker_dead(worker) {
                self.obs.on_killed(worker.0, self.now);
                self.pp.losses.get_mut(&key).unwrap().dead = Some(worker);
            }
        }
        Ok(())
    }

    /// arch §8.9: the router notices the dead worker of `key`'s detected loss. What was routed
    /// to it while dead fails now; returns those attempts.
    fn pp_finish_removal(
        &mut self,
        key: ExecutionKey,
        role: Role,
        worker: WorkerId,
    ) -> Result<Vec<Attempt>, String> {
        if !self.engine.worker_dead(worker) {
            return Ok(Vec::new());
        }
        let pool = self.role_spec(role).unwrap().il_pool;
        self.pp.detecting = Some((key, Vec::new()));
        self.engine.finish_removal(pool, worker)?;
        let infos = self.drain_kill_reports(1)?;
        let (_, attempts) = self.pp.detecting.take().unwrap();
        if !infos.is_empty() {
            return Err("legacy request failure during PP worker removal".into());
        }
        Ok(attempts)
    }

    pub(super) fn pp_finish_losses(&mut self) {
        for (_, loss) in std::mem::take(&mut self.pp.losses) {
            self.pp
                .dependencies
                .retain(|_, owner| *owner != loss.failed);
            self.pp.sources.retain(|_, keys| {
                keys.retain(|m| m.execution != loss.failed);
                !keys.is_empty()
            });
            let group = &self.pp.groups[&loss.failed.replica];
            let old_members = &self.replicas[loss.failed.replica.0].view.members;
            let occupants: Vec<_> = group
                .slots
                .iter()
                .enumerate()
                .map(|(idx, slot)| {
                    slot.occupant
                        .filter(|&id| self.pp_available(id) && !self.insts[&id].standby)
                        .or_else(|| {
                            loss.was_serving
                                .then(|| old_members.get(idx))
                                .flatten()
                                .map(|m| m.instance)
                                .filter(|&id| self.pp_available(id))
                        })
                })
                .collect();
            self.pp
                .reservations
                .retain(|_, owner| owner.execution != loss.failed);
            self.pp
                .groups
                .get_mut(&loss.failed.replica)
                .unwrap()
                .slots
                .fill(RepairSlot::default());
            for (slot, id) in occupants.into_iter().enumerate() {
                if let Some(id) = id {
                    self.pp_reserve(
                        PpMemberKey {
                            execution: loss.successor,
                            slot,
                        },
                        id,
                    );
                } else if let Some(subject) = loss.members.get(slot).copied().flatten() {
                    self.pp.groups.get_mut(&loss.failed.replica).unwrap().slots[slot]
                        .launch_subject = Some(subject);
                }
            }
            if loss.was_serving {
                self.pp.epochs.get_mut(&loss.role).unwrap().0 += 1;
            }
            let members = loss.members.into_iter().flatten().collect();
            let physical_victim = loss.victims.first().map(|v| v.instance);
            let cause = if physical_victim.is_some() {
                PpFailureCause::PhysicalLoss {
                    victims: loss.victims.into_iter().collect(),
                    head_lost: false,
                }
            } else if let Some(reason) = loss.retirement {
                PpFailureCause::Retirement(reason)
            } else {
                self.pp_event(loss.failed, "drained", loss.worker, members, None);
                continue;
            };
            // arch §8.9: only zero-lead provider kills wait for detection.
            let detect_s = match &cause {
                PpFailureCause::PhysicalLoss { victims, .. }
                    if victims.iter().all(|v| {
                        v.kind == PpPhysicalLossKind::ProviderKill && self.pp_zero_lead(v.instance)
                    }) =>
                {
                    self.pp_spec(loss.role).detect_s
                }
                _ => 0.0,
            };
            let mut attempts = loss.attempts;
            attempts.sort_unstable();
            attempts.dedup();
            for &(i, _) in &attempts {
                let request = &mut self.buf.reqs[i];
                request.recovery.push(RecoveryMark {
                    t: self.now,
                    kind: "failed",
                    instance: physical_victim.or(request.instance),
                });
            }
            let mut failed: Vec<_> = attempts
                .iter()
                .map(|&(i, _)| self.buf.reqs[i].id.clone())
                .collect();
            failed.sort();
            failed.dedup();
            let failure = PpFailure {
                role: loss.role,
                failed_execution: Some(loss.failed),
                expected_repair: Some(loss.successor),
                cause,
                failed,
                occurred_at: self.now,
                detect_at: self.now + detect_s,
            };
            if loss.was_serving && detect_s > 0.0 {
                let e = self.pp.epochs[&loss.role].0;
                self.pp.epoch_visible.insert((loss.role, e), failure.detect_at);
            }
            self.pp_event(
                loss.failed,
                "invalidated",
                loss.worker,
                members,
                Some(failure.clone()),
            );
            self.pp_queue_detection(failure, attempts, loss.dead);
        }
        for member in std::mem::take(&mut self.pp.vacancies) {
            if self.pp_current(member.execution) {
                // One retry clock per lost pending reservation. Invalidation
                // supersedes it if the serving execution also failed at this t.
                let retry_at = self.now + self.p.probe_s.unwrap_or(60.0);
                self.pp_schedule_retry(member, retry_at);
            }
        }
        self.pp_txn_check_abort();
    }

    fn pp_queue_detection(
        &mut self,
        failure: PpFailure,
        attempts: Vec<Attempt>,
        dead: Option<WorkerId>,
    ) {
        let seq = self.pp.next_detection;
        self.pp.next_detection += 1;
        self.pp.detections.insert(
            (OrdF64(failure.detect_at), failure.failed_execution, seq),
            Detection {
                failure,
                attempts,
                dead,
            },
        );
    }

    pub(super) fn pp_dispatch_actions(&mut self) -> Result<(), String> {
        if self.pp.dispatching_actions {
            return Ok(());
        }
        self.pp.dispatching_actions = true;
        while let Some((id, result)) = self.pp.action_results.pop_front() {
            self.dispatch(None, |policy, ctx| policy.on_pp_action(ctx, id, &result))?;
        }
        self.pp.dispatching_actions = false;
        Ok(())
    }

    pub(super) fn pp_dispatch(&mut self) -> Result<(), String> {
        self.pp_dispatch_actions()?;
        while self
            .pp
            .detections
            .first_key_value()
            .is_some_and(|(key, _)| key.0 .0 <= self.now)
        {
            let (
                _,
                Detection {
                    mut failure,
                    mut attempts,
                    dead,
                },
            ) = self.pp.detections.pop_first().unwrap();
            if let (Some(worker), Some(key)) = (dead, failure.failed_execution) {
                let routed = self.pp_finish_removal(key, failure.role, worker)?;
                failure
                    .failed
                    .extend(routed.iter().map(|&(i, _)| self.buf.reqs[i].id.clone()));
                failure.failed.sort();
                failure.failed.dedup();
                attempts.extend(routed);
            }
            for (i, attempt) in attempts {
                let r = &self.buf.reqs[i];
                if self.pp.holds.remove(&(i, attempt))
                    && r.attempts == attempt
                    && r.status == Status::HeldFailed
                {
                    self.buf.schedule(i, self.now);
                }
            }
            if let Some(key) = failure.expected_repair {
                if !self.pp_current(key)
                    || self.replicas[key.replica.0].view.state != ReplicaState::Orphaned
                {
                    failure.expected_repair = None;
                }
            }
            let subject = match &failure.cause {
                PpFailureCause::PhysicalLoss { victims, .. } => victims.first().map(|v| v.instance),
                _ => None,
            };
            self.dispatch(subject, |policy, ctx| policy.on_pp_failure(ctx, &failure))?;
        }
        Ok(())
    }

    pub(super) fn pp_drain(&mut self, id: InstanceId) -> Result<(), String> {
        let Some(key) = self.pp.dependencies.get(&id).copied() else {
            return Ok(());
        };
        if !self.pp_current(key) {
            return Ok(());
        }
        if self.replicas[key.replica.0].view.state == ReplicaState::Reconfiguring {
            return self.pp_invalidate(key, Some(PpRetirement::StartupNotice));
        }
        let group = self.pp.groups.get_mut(&key.replica).unwrap();
        let Some(worker) = group.worker else {
            return Ok(());
        };
        let members = &self.pp.history[&worker].members;
        let deadline = members
            .iter()
            .filter_map(|m| self.insts[&m.instance].noticed.map(|n| n.1))
            .min_by(f64::total_cmp);
        if let Some(deadline) = deadline {
            self.engine.set_worker_deadline(worker.0 as usize, deadline);
        }
        if group.draining {
            return Ok(());
        }
        group.draining = true;
        if self.engine.worker_state(worker).is_some() {
            self.engine.drain_worker(self.insts[&id].pool_id, worker)?;
        }
        for member in members {
            self.insts.get_mut(&member.instance).unwrap().draining_since = Some(self.now);
        }
        self.event("drain", Some(id), self.insts[&id].cause_event_id, json!({}));
        self.reroute(id)
    }

    pub(super) fn pp_finish_drains(&mut self) -> Result<(), String> {
        for key in std::mem::take(&mut self.pp.drains) {
            if self.pp_current(key) {
                self.pp_invalidate(key, None)?;
                let successor = self.replicas[key.replica.0].key();
                self.pp_finish_losses();
                if let Some(worker) = self
                    .pp
                    .history
                    .iter()
                    .rev()
                    .find(|(_, snapshot)| snapshot.key == key)
                    .map(|(_, snapshot)| snapshot)
                {
                    let subject = worker
                        .members
                        .iter()
                        .map(|m| m.instance)
                        .filter(|id| self.insts[id].noticed.is_some())
                        .min_by(|a, b| {
                            self.insts[a]
                                .noticed
                                .unwrap()
                                .1
                                .total_cmp(&self.insts[b].noticed.unwrap().1)
                        });
                    self.dispatch(subject, |policy, ctx| {
                        policy.on_replica_drained(ctx, successor)
                    })?;
                }
            }
        }
        Ok(())
    }
}
