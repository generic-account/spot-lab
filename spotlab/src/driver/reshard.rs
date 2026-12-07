//! SPOTLAB: PP recovery (b), the SpotServe-style role-wide re-shard transaction (pp.md §6.5
//! "SpotServe-style recovery with vLLM-class inference"; policy `pp_spotserve`).
//!
//! One transaction per role, serialized cutover (labelled approximation: SpotServe overlaps
//! migration with inference and starts stages progressively):
//!
//! 1. **Apply.** Validate the plan (role epoch, every current replica enumerated, uniform
//!    prevalidated layout of width ≥ 2, booted unnoticed devices of the role, one zone and
//!    market per replica). A target identical to a serving replica (same layout, same devices in
//!    order) is *retained* and keeps serving untouched. Every other serving replica is *frozen*:
//!    out of routing, no new batches; submitted batches retire. With no retained replica the
//!    role's admission gate is closed until publication.
//! 2. **Cutover** (all frozen workers quiesced). The staging check and transfer plan are made;
//!    the decoding contexts of each intact source whose target keeps KV are exported from IL and
//!    owned by the transaction; the frozen executions retire (`Retirement(Reconfigure)`), so
//!    every request not exported replays. Targets are re-slotted with the next generation (or
//!    created) and authorized; each member loads by its transfer plan: GPU-resident layers are
//!    retained, missing layers come from a peer holding them (a `wl` flow node to node) or the
//!    checkpoint (remote loader, deserialized pro rata), and KV legs (`rec` flows) carry the
//!    contexts' layer slices from their old members (same-node slices stay in place). Then one
//!    coordinated `spotserve_init_s`.
//! 3. **Publish** once every target is ready: all activate in one step, the epoch advances,
//!    exported contexts land on their targets (a context that does not fit replays), and ready
//!    callbacks follow.
//! 4. **Abort** (the [`TxnFence`]): any loss, notice or physical replacement of a device the
//!    transaction depends on before publication (before cutover: the frozen sources' members and
//!    the targets; after it: the targets and every donor with a leg still in flight; a live donor
//!    leaves the fence once its last leg completes, a dead one never does:
//!    [`TxnFence::dead_fenced`]), or any change of the role epoch other than the transaction's own
//!    retirements: every execution of the transaction retires, every exported context replays,
//!    and the policy plans again (from detection).
//!
//! Visibility (convergence spec §1 "SpotServe findings", §3.3). The fence is judged through
//! [`ControllerView::fence_break`]: a known break aborts at the next start fence; a break by
//! hidden causes only puts the transaction in [`TxnPhase::HeldForDetection`], which is never
//! due (no same-`t` livelock) until [`Driver::rt_on_cause_detected`] re-judges it at `t_d`. A
//! physical kill cancels the dead donor's outbound legs (`ReplicaRuntime::flows_by_donor`), so a
//! dead donor never completes a leg or lets the transaction publish before `t_d`. Donors are
//! only available devices (alive, not noticed), as in the fence. A role-wide plan validates
//! `expected` against the visible epoch; a rejection caused by a hidden loss is held in
//! `LossPipeline::held_reports` until `t_d` (B5).
//!
//! Staging (pp.md §6.5 "staging capacity"; estimated, pp.md §9): per device, old resident
//! weights + fetched weights + held old KV + incoming KV must fit its usable HBM, and each
//! target's contexts must fit its layout's KV capacity. Over it, the device's targets and sources
//! drop their contexts (replay); still over, it frees its old weights first (no reuse, no donor).
//! Exported contexts are held as request state and a byte count, not as transaction-owned KV
//! extents, so their residency and capacity during the cutover are estimates. Replicated KV heads
//! (`kv_head_copies > 1`) are rejected at build time.
//!
//! Byte map: [`rp::supply`] (shared with the policy's matching) decides each target stage's
//! retained, peer and checkpoint bytes per stable unit (embedding, decoder layer, lm_head). Peer
//! copies and KV slices take the PP fabric path (protocol sub-cap and core edge) at the role's
//! resolved per-flow cap.

use inference_lab::request::Request;
use spotlab_core::{ActionId, RoleTxnId, StageInfo};

use super::loss::{CauseId, HeldReport};
use super::view::{ControllerView, FenceBreak};

use super::*;
use crate::policy::reshard_plan as rp;

#[derive(Clone, Debug)]
pub(in crate::driver) struct ReshardTarget {
    /// Existing replica identity, or `None` for a new replica (created at cutover).
    replica: Option<ReplicaId>,
    /// The serving execution whose contexts this target takes over.
    source: Option<ExecutionKey>,
    layout: LayoutId,
    market: Market,
    devices: Vec<InstanceId>,
}

struct ReshardContext {
    i: usize,
    req: Request,
    /// Logical bytes of the context at export.
    bytes: u64,
    target: usize,
    from: WorkerId,
}

#[derive(Clone, Debug)]
struct ReshardLeg {
    bytes: u64,
    src: IlEndpoint,
    cap: Option<f64>,
    kind: LoadKind,
    /// The device read from (a peer weight copy or a KV slice), `None` for the checkpoint.
    donor: Option<InstanceId>,
}

/// One member's re-shard load: its legs and the checkpoint share of its stage bytes.
#[derive(Clone, Debug, Default)]
struct MemberLoad {
    legs: Vec<ReshardLeg>,
    checkpoint_frac: f64,
}

/// Where a re-shard transaction stands (convergence spec §2(d), SpotServe fix #1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::driver) enum TxnPhase {
    /// Applied: the sources are frozen; cutover once every one has quiesced.
    Freezing,
    /// Cut over: targets are loading; publish once every target is ready.
    Staging,
    /// The fence is broken by hidden causes only. Never due (neither cutover, publish nor abort)
    /// until one of `blocked_by` is detected.
    HeldForDetection { blocked_by: BTreeSet<CauseId> },
    /// A known break: abort at the next start fence.
    Aborting,
}

/// The devices a transaction depends on (module docs, step 4), with their physical generations.
#[derive(Clone, Debug, Default)]
pub(in crate::driver) struct TxnFence {
    devices: BTreeMap<InstanceId, u64>,
    /// Fenced devices that died: they never leave the fence (SpotServe fix #2), so a dead donor
    /// keeps the transaction broken until the abort.
    dead_fenced: BTreeSet<InstanceId>,
}

impl TxnFence {
    fn insert(&mut self, id: InstanceId, gen: u64) {
        self.devices.insert(id, gen);
    }

    /// A live donor's last leg completed: it leaves the fence (a dead one never does).
    fn release(&mut self, id: InstanceId) {
        if !self.dead_fenced.contains(&id) {
            self.devices.remove(&id);
        }
    }
}

pub(in crate::driver) struct ReshardTxn {
    id: RoleTxnId,
    role: Role,
    started: Time,
    phase: TxnPhase,
    /// Frozen serving executions and their workers.
    sources: Vec<(ExecutionKey, WorkerId)>,
    /// Stopped replicas no target takes over.
    retire: Vec<ReplicaId>,
    targets: Vec<ReshardTarget>,
    /// Target executions after cutover, in target order.
    keys: Vec<ExecutionKey>,
    contexts: Vec<ReshardContext>,
    loads: BTreeMap<MemberKey, MemberLoad>,
    /// The role epoch the transaction expects (updated after its own retirements).
    epoch: RoleEpoch,
    fence: TxnFence,
    /// Legs in flight per donor, and each submitted leg flow's donor.
    donor_legs: BTreeMap<InstanceId, usize>,
    leg_donor: BTreeMap<String, InstanceId>,
}

/// `summary.pp.<role>.spotserve` (docs/schemas.md §6.7).
#[derive(Clone, Debug, Default, serde::Serialize)]
pub(in crate::driver) struct ReshardStats {
    pub reconfigurations: u64,
    pub aborted: u64,
    /// Role-seconds from a transaction's apply to its publication or abort.
    pub reconfiguring_role_s: f64,
    /// Contexts imported on their targets at publication, and their bytes.
    pub kv_migrated_requests: u64,
    pub kv_landed_bytes: u64,
    /// Bytes of the exported contexts (each sequence's full KV, all layers).
    pub kv_exported_bytes: u64,
    /// Planned at cutover: KV slices to send (`rec` legs) and to keep on their device.
    pub kv_wire_planned_bytes: u64,
    pub kv_retained_planned_bytes: u64,
    /// Exported contexts that replayed (did not fit their target, or an abort).
    pub replayed_contexts: u64,
    /// Targets whose contexts the staging check dropped (they replay).
    pub staging_dropped_replicas: u64,
    /// Planned at cutover: target weight bytes kept resident, copied from a peer, read from
    /// the checkpoint.
    pub weight_retained_bytes: u64,
    pub weight_peer_planned_bytes: u64,
    pub weight_checkpoint_planned_bytes: u64,
}

impl ReshardTxn {
    /// Cut over (targets created), whatever the phase.
    fn staged(&self) -> bool {
        !self.keys.is_empty()
    }

    /// The executions the fence covers: the targets once staged, else the frozen sources.
    fn fenced_keys(&self) -> Vec<ExecutionKey> {
        if self.staged() {
            self.keys.clone()
        } else {
            self.sources.iter().map(|s| s.0).collect()
        }
    }
}

impl Driver {
    fn ss_spec(&self, role: Role) -> &PpReshardSpec {
        self.role_spec(role).and_then(|s| s.pp.as_ref()?.reshard.as_ref()).expect("pp_spotserve role")
    }

    fn ss_stats(&mut self, role: Role) -> &mut ReshardStats {
        self.rt.ss.entry(role).or_default()
    }

    fn inst_zone(&self, id: InstanceId) -> &str {
        &self.insts[&id].phys.slot.pool.zone
    }

    /// Validate and install a role-wide plan (`pp_spotserve`). `None`: the plan was rejected
    /// because of a hidden loss, and its `Rejected` outcome is held until that cause's `t_d`
    /// (spec §3.3, B5).
    pub(in crate::driver) fn apply_rolewide(
        &mut self,
        id: ActionId,
        plan: Plan,
    ) -> Result<Option<ActionOutcome>, String> {
        let txn = match self.validate_rolewide(&plan) {
            Ok(txn) => txn,
            Err(e) => {
                let causes = self.rolewide_hidden_causes(&plan);
                let held = HeldReport::Action(id, ActionOutcome::Rejected(e.clone()));
                return Ok(self.loss.hold_report(causes, held).map(|_| ActionOutcome::Rejected(e)));
            }
        };
        let keys: Vec<ExecutionKey> = plan
            .replicas
            .iter()
            .filter_map(|r| match r.target {
                ReplicaTarget::Existing(k) => Some(k),
                ReplicaTarget::New => None,
            })
            .collect();
        let id = txn.id;
        for &(key, worker) in &txn.sources {
            self.engine.freeze_worker(worker)?;
            self.rt.replicas.get_mut(key.replica.0).unwrap().in_txn = true;
        }
        for t in &txn.targets {
            if let Some(r) = t.replica {
                self.rt.replicas.get_mut(r.0).unwrap().in_txn = true;
            }
        }
        self.tr(|| format!("reshard:{}:apply", id.0));
        let ready = txn.sources.is_empty();
        self.rt.txn = Some(txn);
        if ready {
            self.txn_cutover()?;
        }
        Ok(Some(ActionOutcome::Applied { keys, transaction: Some(id) }))
    }

    /// The hidden causes a role-wide plan touches: masked advances of the role epoch since the
    /// plan's `expected`, and hidden losses of the plan's devices and of the members of the
    /// executions it names.
    fn rolewide_hidden_causes(&self, plan: &Plan) -> BTreeSet<CauseId> {
        let PlanScope::RoleWide { expected, retire } = &plan.scope else { return BTreeSet::new() };
        let mut ids: BTreeSet<InstanceId> = plan
            .replicas
            .iter()
            .flat_map(|r| &r.slots)
            .filter_map(|s| match s {
                SlotTarget::Use(id) | SlotTarget::PromoteStandby(id) => Some(*id),
                _ => None,
            })
            .collect();
        let named: Vec<ExecutionKey> = plan
            .replicas
            .iter()
            .filter_map(|r| match r.target {
                ReplicaTarget::Existing(k) => Some(k),
                ReplicaTarget::New => None,
            })
            .chain(retire.iter().copied())
            .collect();
        for k in &named {
            if let Some(r) = self.rt.replicas.get(k.replica.0) {
                ids.extend(r.members.iter().map(|m| m.instance));
            }
        }
        let view = ControllerView::new(&self.loss);
        let real = self.rt.role_epochs.get(&plan.role).copied().unwrap_or(*expected);
        let dead: Vec<InstanceId> =
            ids.into_iter().filter(|id| self.insts.get(id).is_some_and(|i| !i.alive())).collect();
        let mut causes = view.hidden_causes_for_instances(dead.iter().copied());
        for k in named.into_iter().filter(|k| !self.rt_current(*k)) {
            causes.extend(view.hidden_causes_for_execution(k));
        }
        if real > *expected {
            if let FenceBreak::Hidden(c) = view.fence_break(plan.role, *expected, real, [], [], false) {
                causes.extend(c);
            }
        }
        causes
    }

    pub(in crate::driver) fn validate_rolewide(&mut self, plan: &Plan) -> Result<ReshardTxn, ActionError> {
        use ActionError::*;
        let PlanScope::RoleWide { expected, retire } = &plan.scope else { return Err(InvalidPlan) };
        let role = plan.role;
        // B5: `expected` is judged against the visible (masked) epoch; a plan stale only
        // against the real one is rejected too, its outcome held for the hidden cause.
        let real = self.rt.role_epochs.get(&role).copied().ok_or(InvalidPlan)?;
        if ControllerView::new(&self.loss).role_epoch(role, real) != *expected || real != *expected {
            return Err(StaleRoleEpoch);
        }
        if self.rt.txn.is_some() {
            return Err(Conflict);
        }
        if plan.cutover != Cutover::AtBatchBoundary {
            return Err(InvalidPlan);
        }
        let spec = self.ss_spec(role);
        // A retired replica is terminal: it is not part of the role any more.
        let groups: Vec<ReplicaId> = self
            .rt
            .replicas
            .iter()
            .filter(|g| g.role == role && g.state != ReplicaState::Retired)
            .map(|g| g.id)
            .collect();
        for r in &groups {
            let g = &self.rt.replicas[r.0];
            if g.authorized || g.draining || self.rt.replicas[r.0].state == ReplicaState::Reconfiguring {
                return Err(Conflict);
            }
        }
        // Every current replica of the role is enumerated exactly once.
        let mut named = BTreeSet::new();
        for key in plan
            .replicas
            .iter()
            .filter_map(|r| match r.target {
                ReplicaTarget::Existing(k) => Some(k),
                ReplicaTarget::New => None,
            })
            .chain(retire.iter().copied())
        {
            if !self.rt_current(key) || self.rt.replicas[key.replica.0].role != role {
                return Err(StaleGeneration);
            }
            if self.rt.replicas[key.replica.0].state == ReplicaState::Retired {
                return Err(InvalidPlan);
            }
            if !named.insert(key.replica) {
                return Err(InvalidPlan);
            }
        }
        if named.len() != groups.len() {
            return Err(InvalidPlan);
        }
        let mut used = BTreeSet::new();
        let mut targets = Vec::new();
        let mut sources = Vec::new();
        let mut retained = BTreeSet::new();
        let layout = plan.replicas.first().map(|r| r.layout);
        for r in &plan.replicas {
            let stages = spec.stages.get(&r.layout).ok_or(InvalidPlan)?;
            if Some(r.layout) != layout || stages.len() < 2 || r.slots.len() != stages.len() {
                return Err(InvalidPlan);
            }
            let mut devices = Vec::new();
            for s in &r.slots {
                // A booted device of the role; an owned standby is named `PromoteStandby` (it is
                // promoted at publication).
                let (id, promote) = match s {
                    SlotTarget::Use(id) => (id, false),
                    SlotTarget::PromoteStandby(id) => (id, true),
                    _ => return Err(InvalidPlan),
                };
                let inst = self.insts.get(id).ok_or(InvalidPlan)?;
                if promote && !inst.standby {
                    return Err(InvalidPlan);
                }
                if inst.role != role || !inst.booted || !self.rt_available(*id) || !used.insert(*id) {
                    return Err(InvalidPlan);
                }
                if self.rt.reserved(*id).iter().any(|k| self.rt.replicas[k.execution.replica.0].role != role) {
                    return Err(Conflict);
                }
                devices.push(*id);
            }
            let market = self.insts[&devices[0]].phys.market;
            let zone = self.inst_zone(devices[0]).to_string();
            if devices.iter().any(|d| self.insts[d].phys.market != market || self.inst_zone(*d) != zone) {
                return Err(InvalidPlan);
            }
            let existing = match r.target {
                ReplicaTarget::Existing(k) => Some(k),
                ReplicaTarget::New => None,
            };
            let serving = existing.filter(|k| self.rt.replicas[k.replica.0].state == ReplicaState::Serving);
            if let Some(k) = serving {
                let g = &self.rt.replicas[k.replica.0];
                let same = g.layout == r.layout
                    && self.rt.replicas[k.replica.0].members.iter().map(|m| m.instance).eq(devices.iter().copied());
                if same {
                    retained.insert(k.replica);
                    continue;
                }
            }
            targets.push(ReshardTarget {
                replica: existing.map(|k| k.replica),
                source: serving,
                layout: r.layout,
                market,
                devices,
            });
        }
        // A retained replica's members serve on; nobody else may use them.
        for r in &retained {
            for m in &self.rt.replicas[r.0].members {
                if targets.iter().any(|t| t.devices.contains(&m.instance)) {
                    return Err(Conflict);
                }
            }
        }
        for &r in &groups {
            if retained.contains(&r) || self.rt.replicas[r.0].state != ReplicaState::Serving {
                continue;
            }
            let worker = self.rt.replicas[r.0].worker.ok_or(Conflict)?;
            if self.engine.worker_state(worker).is_none() {
                return Err(Conflict);
            }
            // Freezing needs stage-event timing (every configured PP role of width >= 2 has it).
            if !self.engine.has_stage_timing(worker) {
                return Err(ActionError::Unsupported);
            }
            sources.push((self.rt.replicas[r.0].key(), worker));
        }
        if targets.is_empty() {
            return Err(InvalidPlan);
        }
        let targeted: BTreeSet<ReplicaId> = targets.iter().filter_map(|t| t.replica).collect();
        let retire = groups
            .into_iter()
            .filter(|r| !retained.contains(r) && !targeted.contains(r))
            .collect();
        let id = RoleTxnId(self.rt.next_txn);
        self.rt.next_txn += 1;
        // Fence: the frozen sources' members and the targets' devices.
        let mut fence = TxnFence::default();
        for &(k, _) in &sources {
            for m in &self.rt.replicas[k.replica.0].members {
                fence.insert(m.instance, self.insts[&m.instance].gen);
            }
        }
        for t in &targets {
            for &d in &t.devices {
                fence.insert(d, self.insts[&d].gen);
            }
        }
        Ok(ReshardTxn {
            id,
            role,
            started: self.now,
            phase: TxnPhase::Freezing,
            sources,
            retire,
            targets,
            keys: Vec::new(),
            contexts: Vec::new(),
            loads: BTreeMap::new(),
            epoch: self.rt.role_epochs[&role],
            fence,
            donor_legs: BTreeMap::new(),
            leg_donor: BTreeMap::new(),
        })
    }

    /// The fence as the controller sees it (spec §3.3): broken by a known cause (abort now),
    /// only by hidden causes (held until their detection), or intact. Physically: a fenced
    /// device ended, was noticed or relaunched, one of the transaction's executions stopped, or
    /// the role epoch moved by someone else.
    fn txn_fence_view(&self, t: &ReshardTxn) -> FenceBreak {
        let real = self.rt.role_epochs.get(&t.role).copied().unwrap_or(t.epoch);
        let dead: Vec<InstanceId> = t.fence.devices.keys().filter(|id| !self.insts[id].alive()).copied().collect();
        // A noticed or relaunched device is known at once.
        let other = t.fence.devices.iter().any(|(id, &gen)| {
            let i = &self.insts[id];
            i.alive() && (i.noticed.is_some() || i.gen != gen)
        });
        let stopped: Vec<ExecutionKey> = t.fenced_keys().into_iter().filter(|k| !self.rt_current(*k)).collect();
        ControllerView::new(&self.loss).fence_break(t.role, t.epoch, real, dead, stopped, other)
    }

    /// Re-judges the transaction's phase from its fence: a known break aborts, a hidden one
    /// holds it (`HeldForDetection`), an intact fence re-arms a held one. Dead fenced devices
    /// are pinned in the fence.
    fn txn_refresh(&mut self) {
        let Some(t) = self.rt.txn.as_ref() else { return };
        if t.phase == TxnPhase::Aborting {
            return;
        }
        let view = self.txn_fence_view(t);
        let dead: Vec<InstanceId> = t.fence.devices.keys().filter(|id| !self.insts[id].alive()).copied().collect();
        let t = self.rt.txn.as_mut().unwrap();
        t.fence.dead_fenced.extend(dead);
        let staged = t.staged();
        let phase = match view {
            FenceBreak::Known => TxnPhase::Aborting,
            FenceBreak::Hidden(blocked_by) => TxnPhase::HeldForDetection { blocked_by },
            FenceBreak::Intact if staged => TxnPhase::Staging,
            FenceBreak::Intact => TxnPhase::Freezing,
        };
        if t.phase != phase {
            let id = t.id.0;
            let label = match &phase {
                TxnPhase::HeldForDetection { blocked_by } => {
                    format!("held:{}", blocked_by.iter().map(|c| c.0.to_string()).collect::<Vec<_>>().join(","))
                }
                TxnPhase::Aborting => "broken".into(),
                _ => "rearm".into(),
            };
            t.phase = phase;
            self.tr(|| format!("reshard:{id}:{label}"));
        }
    }

    /// Phase 1 (spec §2(d)): `cause` was detected. A transaction held on it is re-judged: it
    /// aborts if the break is now known, else re-arms (or stays held on its other causes).
    pub(in crate::driver) fn rt_on_cause_detected(&mut self, cause: CauseId) -> Result<(), String> {
        let held = self.rt.txn.as_ref().is_some_and(
            |t| matches!(&t.phase, TxnPhase::HeldForDetection { blocked_by } if blocked_by.contains(&cause)),
        );
        if held {
            self.txn_refresh();
        }
        Ok(())
    }

    /// Whether the transaction needs the start phase now: an abort (known break), or a cutover
    /// (intact, every frozen worker quiesced). A held transaction is never due.
    pub(in crate::driver) fn rt_txn_due(&self) -> bool {
        let Some(t) = self.rt.txn.as_ref() else { return false };
        match &t.phase {
            TxnPhase::Aborting => true,
            TxnPhase::HeldForDetection { .. } => false,
            phase => match self.txn_fence_view(t) {
                FenceBreak::Known => true,
                FenceBreak::Hidden(_) => false,
                FenceBreak::Intact => {
                    *phase == TxnPhase::Freezing && t.sources.iter().all(|&(_, w)| self.engine.worker_quiesced(w))
                }
            },
        }
    }

    /// Start phase: abort a broken transaction, or cut over once every frozen worker quiesced.
    /// Returns whether it acted (the caller settles the resulting retirements first).
    pub(in crate::driver) fn rt_txn_step(&mut self) -> Result<bool, String> {
        self.txn_refresh();
        let Some(txn) = &self.rt.txn else { return Ok(false) };
        match txn.phase {
            TxnPhase::Aborting => {
                self.txn_abort()?;
                Ok(true)
            }
            TxnPhase::Freezing if txn.sources.iter().all(|&(_, w)| self.engine.worker_quiesced(w)) => {
                self.txn_cutover()?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// After loss settlement: a loss that touched the transaction breaks (or holds) it.
    pub(in crate::driver) fn rt_txn_check_abort(&mut self) {
        self.txn_refresh();
    }

    fn txn_abort(&mut self) -> Result<(), String> {
        let txn = self.rt.txn.take().unwrap();
        self.tr(|| format!("reshard:{}:abort", txn.id.0));
        for k in txn.fenced_keys() {
            if self.rt_current(k) {
                self.rt_invalidate(k, Some(RetirementKind::Reconfigure))?;
            }
        }
        for c in txn.contexts {
            self.ss_replay(txn.role, c);
        }
        self.ss_clear_flags(txn.role);
        let stats = self.ss_stats(txn.role);
        stats.aborted += 1;
        let dt = self.now - txn.started;
        self.ss_stats(txn.role).reconfiguring_role_s += dt;
        self.rt_settle_losses();
        Ok(())
    }

    fn ss_clear_flags(&mut self, role: Role) {
        for g in self.rt.replicas.iter_mut().filter(|g| g.role == role) {
            g.in_txn = false;
            g.init_s_override = None;
        }
    }

    /// An exported context that will not land: back to the one-shot replay (released now).
    fn ss_replay(&mut self, role: Role, c: ReshardContext) {
        let ReshardContext { i, mut req, from, .. } = c;
        let r = &self.buf.reqs[i];
        if r.status != Status::InEngine || r.attempts != req.submission_attempt {
            return;
        }
        req.lose_worker();
        let r = &mut self.buf.reqs[i];
        r.delivered = req.num_output_tokens;
        r.first_token_t = req.first_token_time;
        r.cached_per_attempt
            .push(req.lookup.as_ref().map_or(0, |l| l.hbm_tokens + l.tier_tokens));
        r.status = Status::HeldFailed;
        r.payload = Payload::Il(req);
        self.obs.maybe_held.insert(i);
        let lost = super::loss::LostAttempt {
            req_idx: i,
            id: self.buf.reqs[i].id.clone(),
            attempt: self.buf.reqs[i].attempts,
            worker: Some(from),
            reason: FailKind::WorkerKilled,
            failed_at: self.now,
        };
        if let Some(lost) = self.loss_file_failure(lost) {
            let key = self.rt.worker_to_exec.get(&from).map(|a| a.key);
            self.settle.request_failures.push((role, key, lost));
        }
        self.ss_stats(role).replayed_contexts += 1;
    }

    /// A request ended (timeout, drop) while its context is owned by the transaction.
    pub(in crate::driver) fn rt_txn_drop_context(&mut self, i: usize) -> bool {
        let Some(txn) = self.rt.txn.as_mut() else { return false };
        let before = txn.contexts.len();
        txn.contexts.retain(|c| c.i != i);
        txn.contexts.len() < before
    }

    fn txn_cutover(&mut self) -> Result<(), String> {
        // Called with an intact fence only (the targets are fenced devices).
        let mut txn = self.rt.txn.take().unwrap();
        let role = txn.role;
        if txn.targets.iter().flat_map(|t| &t.devices).any(|d| !self.insts[d].booted) {
            txn.phase = TxnPhase::Aborting;
            self.rt.txn = Some(txn);
            return self.txn_abort();
        }
        self.tr(|| format!("reshard:{}:cutover", txn.id.0));
        // Old placements: the frozen sources' members (contexts are read there).
        let old_members: BTreeMap<ExecutionKey, (LayoutId, Vec<InstanceId>)> = txn
            .sources
            .iter()
            .map(|&(k, _)| {
                let g = &self.rt.replicas[k.replica.0];
                (k, (g.layout, self.rt.replicas[k.replica.0].members.iter().map(|m| m.instance).collect()))
            })
            .collect();
        let ctx_bytes: BTreeMap<ExecutionKey, u64> =
            txn.sources.iter().map(|&(k, w)| (k, self.engine.worker_context_bytes(w))).collect();
        let (kv_ok, no_reuse) = self.ss_staging(&txn, &old_members, &ctx_bytes);
        // Export the contexts the targets keep, before the sources retire.
        for (t, target) in txn.targets.iter().enumerate() {
            let Some(src) = target.source.filter(|_| kv_ok[t]) else { continue };
            let &(_, worker) = txn.sources.iter().find(|(k, _)| *k == src).unwrap();
            for (req, bytes) in self.engine.export_pp_contexts(worker)? {
                let i = self
                    .buf
                    .idx(&req.request_id)
                    .ok_or_else(|| format!("export of unknown request {}", req.request_id))?;
                self.ss_stats(role).kv_exported_bytes += bytes;
                txn.contexts.push(ReshardContext { i, req, bytes, target: t, from: worker });
            }
        }
        for &(k, _) in &txn.sources {
            self.rt_invalidate(k, Some(RetirementKind::Reconfigure))?;
        }
        self.rt_settle_losses();
        // The transaction's own retirements moved the role epoch: expect the new one.
        txn.epoch = self.rt.role_epochs[&role];
        // Re-slot: release the role's reservations, then reserve per target.
        let affected: BTreeSet<ReplicaId> = txn
            .targets
            .iter()
            .filter_map(|t| t.replica)
            .chain(txn.retire.iter().copied())
            .chain(txn.sources.iter().map(|s| s.0.replica))
            .collect();
        let ids: Vec<InstanceId> = self.rt.reservations.keys().copied().collect();
        for id in ids {
            self.rt_unreserve(id, |k| affected.contains(&k.execution.replica));
        }
        for r in &affected {
            let g = self.rt.replicas.get_mut(r.0).unwrap();
            g.slots.fill(MemberSlot::default());
            g.revision += 1;
        }
        let init_s = self.ss_spec(role).init_s;
        let mut keys = Vec::new();
        for target in &txn.targets {
            let key = match target.replica {
                Some(r) => self.rt.replicas[r.0].key(),
                None => self.rt_new_replica(role, target.market, target.layout),
            };
            let g = self.rt.replicas.get_mut(key.replica.0).unwrap();
            g.layout = target.layout;
            g.market = target.market;
            g.slots = vec![MemberSlot::default(); target.devices.len()];
            g.init_s_override = Some(init_s);
            g.in_txn = true;
            g.authorized = true;
            for (slot, &d) in target.devices.iter().enumerate() {
                self.rt_reserve(MemberKey { execution: key, slot }, d);
            }
            self.rt.replicas[key.replica.0].state = ReplicaState::Reconfiguring;
            self.rt_event(key, "planned", None, target.devices.clone());
            keys.push(key);
        }
        txn.keys = keys;
        txn.loads = self.ss_transfers(&txn, &old_members, &kv_ok, &no_reuse);
        // Fence from here: the targets, and each donor until its last leg completes.
        let mut fence = TxnFence::default();
        for &d in txn.targets.iter().flat_map(|t| &t.devices) {
            fence.insert(d, self.insts[&d].gen);
        }
        txn.fence = fence;
        for leg in txn.loads.values().flat_map(|l| &l.legs).filter(|l| l.bytes > 0) {
            if let Some(d) = leg.donor {
                *txn.donor_legs.entry(d).or_default() += 1;
                txn.fence.insert(d, self.insts[&d].gen);
            }
        }
        let dropped = kv_ok.iter().zip(&txn.targets).filter(|(ok, t)| !**ok && t.source.is_some()).count();
        self.ss_stats(role).staging_dropped_replicas += dropped as u64;
        txn.phase = TxnPhase::Staging;
        let keys = txn.keys.clone();
        self.rt.txn = Some(txn);
        for key in keys {
            self.rt_authorize(key)?;
        }
        Ok(())
    }

    /// Staging check (module docs): which targets keep their contexts, and which devices free
    /// their old weights before loading.
    fn ss_staging(
        &self,
        txn: &ReshardTxn,
        old: &BTreeMap<ExecutionKey, (LayoutId, Vec<InstanceId>)>,
        ctx_bytes: &BTreeMap<ExecutionKey, u64>,
    ) -> (Vec<bool>, BTreeSet<InstanceId>) {
        let spec = self.ss_spec(txn.role);
        let mut kv_ok: Vec<bool> = txn.targets.iter().map(|t| t.source.is_some()).collect();
        // Destination: a target's contexts must fit its layout's KV capacity.
        for (t, target) in txn.targets.iter().enumerate() {
            let cap = spec.kv_capacity.get(&target.layout).copied();
            if let (Some(src), Some(cap)) = (target.source, cap) {
                if ctx_bytes.get(&src).copied().unwrap_or(0) > cap {
                    kv_ok[t] = false;
                }
            }
        }
        let mut no_reuse = BTreeSet::new();
        let Some(cap) = spec.member_capacity_bytes else { return (kv_ok, no_reuse) };
        let stages = &spec.stages;
        let resident_bytes = |d: InstanceId| {
            self.insts[&d]
                .resident_stage
                .and_then(|(l, s)| stages.get(&l).and_then(|st| st.get(s)).map(|x| x.weight_bytes))
                .unwrap_or(0)
        };
        loop {
            let mut peak: BTreeMap<InstanceId, u64> = BTreeMap::new();
            for t in &txn.targets {
                let st = &stages[&t.layout];
                for (s, &d) in t.devices.iter().enumerate() {
                    let keep = !no_reuse.contains(&d);
                    let ret = if keep {
                        crate::policy::reshard_plan::weight_reuse(stages, self.insts[&d].resident_stage, t.layout, s)
                    } else {
                        0
                    };
                    let old_w = if keep { resident_bytes(d) } else { 0 };
                    *peak.entry(d).or_default() += old_w + st[s].weight_bytes - ret;
                }
            }
            for (t, target) in txn.targets.iter().enumerate() {
                let Some(src) = target.source.filter(|_| kv_ok[t]) else { continue };
                let (old_layout, members) = &old[&src];
                let from = layer_counts(&stages[old_layout]);
                let to = layer_counts(&stages[&target.layout]);
                let Ok(legs) = inference_lab::kv_cache::graph::layer_leg_plan(&from, &to, ctx_bytes[&src]) else {
                    continue;
                };
                for (i, j, _, bytes) in legs {
                    // Old KV is held until sent; incoming KV lands beside it.
                    *peak.entry(members[i]).or_default() += bytes;
                    if members[i] != target.devices[j] {
                        *peak.entry(target.devices[j]).or_default() += bytes;
                    }
                }
            }
            let Some((&d, _)) = peak.iter().find(|(_, &p)| p > cap) else { break };
            // Drop the contexts that touch `d`; if none do, `d` frees its old weights first.
            let mut changed = false;
            for (t, target) in txn.targets.iter().enumerate() {
                if !kv_ok[t] {
                    continue;
                }
                let src_members = target.source.map(|s| &old[&s].1);
                if target.devices.contains(&d) || src_members.is_some_and(|m| m.contains(&d)) {
                    kv_ok[t] = false;
                    changed = true;
                }
            }
            if !changed {
                if !no_reuse.insert(d) {
                    break; // Weights alone fit by construction (prevalidated layouts).
                }
            }
        }
        (kv_ok, no_reuse)
    }

    /// Per-member load legs by the shared byte map ([`rp::supply`]): retained units stay,
    /// missing ones come from a peer that holds them or the checkpoint; KV legs per old member.
    fn ss_transfers(
        &mut self,
        txn: &ReshardTxn,
        old: &BTreeMap<ExecutionKey, (LayoutId, Vec<InstanceId>)>,
        kv_ok: &[bool],
        no_reuse: &BTreeSet<InstanceId>,
    ) -> BTreeMap<MemberKey, MemberLoad> {
        let role = txn.role;
        let spec = self.ss_spec(role).clone();
        let stages = &spec.stages;
        let retained_ids: BTreeSet<InstanceId> = self
            .rt
            .replicas
            .iter()
            .filter(|g| g.role == role && !g.in_txn && g.state == ReplicaState::Serving)
            .flat_map(|g| g.members.iter().map(|m| m.instance))
            .collect();
        // Donors: available role devices (alive, not noticed: as the fence judges them;
        // SpotServe fix #3) holding a resident stage, not serving elsewhere.
        let donors: Vec<(InstanceId, usize, rp::Held)> = self
            .insts
            .values()
            .filter(|i| i.role == role && self.rt_available(i.id()) && !no_reuse.contains(&i.id()))
            .filter(|i| !retained_ids.contains(&i.id()))
            .filter_map(|i| Some((i.id(), i.node?, rp::held(stages, i.resident_stage)?)))
            .collect();
        let node_of: BTreeMap<InstanceId, usize> = donors.iter().map(|d| (d.0, d.1)).collect();
        let mut out = BTreeMap::new();
        let mut stats = ReshardStats::default();
        for (t, target) in txn.targets.iter().enumerate() {
            let st = &stages[&target.layout];
            let key = txn.keys[t];
            for (s, &d) in target.devices.iter().enumerate() {
                let member = MemberKey { execution: key, slot: s };
                let own = donors.iter().find(|x| x.0 == d).map(|x| x.2);
                let others: Vec<(InstanceId, rp::Held)> =
                    donors.iter().filter(|x| x.0 != d).map(|x| (x.0, x.2)).collect();
                let sup = rp::supply(stages, target.layout, s, own, &others);
                stats.weight_retained_bytes += sup.retained;
                let mut load = MemberLoad::default();
                for (id, bytes) in sup.peers {
                    stats.weight_peer_planned_bytes += bytes;
                    load.legs.push(ReshardLeg {
                        bytes,
                        src: IlEndpoint::Node(node_of[&id]),
                        cap: spec.flow_cap_bytes_per_s,
                        kind: LoadKind::ReshardWeights,
                        donor: Some(id),
                    });
                }
                if sup.checkpoint > 0 {
                    stats.weight_checkpoint_planned_bytes += sup.checkpoint;
                    let cap = match self.rt.layout(role, target.layout).and_then(|l| l.stages.get(s)) {
                        Some(WeightLoad::Flow { cap_bytes_per_s, .. }) => *cap_bytes_per_s,
                        _ => None,
                    };
                    load.legs.push(ReshardLeg {
                        bytes: sup.checkpoint,
                        src: IlEndpoint::External(WEIGHT_SOURCE.into()),
                        cap,
                        kind: LoadKind::ReshardWeights,
                        donor: None,
                    });
                }
                load.checkpoint_frac = if st[s].weight_bytes > 0 {
                    sup.checkpoint as f64 / st[s].weight_bytes as f64
                } else {
                    0.0
                };
                out.insert(member, load);
            }
            // KV legs of the contexts this target takes over.
            let Some(src) = target.source.filter(|_| kv_ok[t]) else { continue };
            let (old_layout, members) = &old[&src];
            let from = layer_counts(&stages[old_layout]);
            let to = layer_counts(st);
            let mut per: BTreeMap<(usize, InstanceId), u64> = BTreeMap::new();
            for c in txn.contexts.iter().filter(|c| c.target == t) {
                let Ok(legs) = inference_lab::kv_cache::graph::layer_leg_plan(&from, &to, c.bytes) else { continue };
                for (i, j, _, b) in legs {
                    if members[i] == target.devices[j] {
                        stats.kv_retained_planned_bytes += b;
                    } else {
                        *per.entry((j, members[i])).or_default() += b;
                    }
                }
            }
            for ((j, donor), bytes) in per {
                if bytes == 0 {
                    continue;
                }
                stats.kv_wire_planned_bytes += bytes;
                out.entry(MemberKey { execution: key, slot: j }).or_insert_with(MemberLoad::default).legs.push(ReshardLeg {
                    bytes,
                    src: IlEndpoint::Node(self.insts[&donor].node.unwrap()),
                    cap: spec.flow_cap_bytes_per_s,
                    kind: LoadKind::ReshardKv,
                    donor: Some(donor),
                });
            }
        }
        let s = self.ss_stats(role);
        s.weight_retained_bytes += stats.weight_retained_bytes;
        s.weight_peer_planned_bytes += stats.weight_peer_planned_bytes;
        s.weight_checkpoint_planned_bytes += stats.weight_checkpoint_planned_bytes;
        s.kv_retained_planned_bytes += stats.kv_retained_planned_bytes;
        s.kv_wire_planned_bytes += stats.kv_wire_planned_bytes;
        out
    }

    /// The load plan of a re-shard target member, if `key` is one, with each stage's donor.
    pub(in crate::driver) fn rt_txn_load_plan(
        &mut self,
        key: MemberKey,
        instance: InstanceId,
    ) -> Result<Option<(LoadPlan, Vec<Option<InstanceId>>)>, String> {
        let Some(load) = self.rt.txn.as_ref().filter(|t| t.staged()).and_then(|t| t.loads.get(&key)).cloned() else {
            return Ok(None);
        };
        let node = self.insts[&instance].node.ok_or_else(|| format!("PP member {} has no node", instance.0))?;
        let group = &self.rt.replicas[key.execution.replica.0];
        let deser = match self.rt.layout(group.role, group.layout).and_then(|l| l.stages.get(key.slot)) {
            Some(WeightLoad::Flow { deser_s, .. }) => *deser_s,
            #[cfg(test)]
            Some(WeightLoad::Fixed { s }) => *s,
            _ => 0.0,
        };
        // The device's old weights are being replaced: no longer a resident stage.
        self.insts.get_mut(&instance).unwrap().resident_stage = None;
        let legs: Vec<ReshardLeg> = load.legs.into_iter().filter(|l| l.bytes > 0).collect();
        let donors = legs.iter().map(|l| l.donor).collect();
        let stages: Vec<LoadStage> = legs
            .into_iter()
            .map(|l| LoadStage { bytes: l.bytes, src: l.src, dst: IlEndpoint::Node(node), cap_bytes_per_s: l.cap, kind: l.kind })
            .collect();
        Ok(Some((
            LoadPlan {
                readiness: LoadReadiness {
                    members: vec![key],
                    required_stages: (0..stages.len()).collect(),
                    deser_s: deser * load.checkpoint_frac,
                    keep_state: false,
                },
                stages,
            },
            donors,
        )))
    }

    /// The flows `first..` were just submitted for a re-shard member's `donors` legs.
    pub(in crate::driver) fn rt_txn_register_legs(&mut self, first: usize, donors: Vec<Option<InstanceId>>) {
        let Some(txn) = self.rt.txn.as_mut() else { return };
        for (j, d) in donors.into_iter().enumerate() {
            if let (Some(d), Some(f)) = (d, self.flows.get(first + j)) {
                txn.leg_donor.insert(f.id.clone(), d);
                self.rt.flows_by_donor.entry(d).or_default().insert(f.id.clone());
            }
        }
    }

    /// The node-to-node protocol of `instance`'s role's re-shard legs (`None`: the NICs' own).
    pub(in crate::driver) fn reshard_flow_protocol(&self, instance: InstanceId) -> Option<String> {
        let role = self.insts.get(&instance)?.role;
        self.role_spec(role)?.pp.as_ref()?.reshard.as_ref()?.flow_protocol.clone()
    }

    /// A re-shard leg completed: its donor leaves the fence after its last leg (review fix:
    /// per leg, not per member) unless it died ([`TxnFence::dead_fenced`]). A killed donor's
    /// legs are cancelled at the kill (`rt_cancel_incident_flows`) and never complete.
    pub(in crate::driver) fn rt_txn_leg_done(&mut self, fid: &str) {
        let Some(txn) = self.rt.txn.as_mut() else { return };
        let Some(d) = txn.leg_donor.remove(fid) else { return };
        let Some(n) = txn.donor_legs.get_mut(&d) else { return };
        *n -= 1;
        if *n == 0 {
            txn.donor_legs.remove(&d);
            if !txn.targets.iter().any(|t| t.devices.contains(&d)) {
                txn.fence.release(d);
            }
        }
    }

    /// Whether the transaction can publish now: staged, fence intact in the controller's view
    /// (a held one is never due), and every target ready at the start fence.
    fn txn_publishable(&self, txn: &ReshardTxn) -> bool {
        txn.phase == TxnPhase::Staging
            && !txn.keys.is_empty()
            && self.txn_fence_view(txn) == FenceBreak::Intact
            && txn.keys.iter().all(|&key| {
                let Some(&worker) = self.rt.pending_activations.get(&key) else { return false };
                self.rt_current(key)
                    && self.rt.replicas[key.replica.0].worker == Some(worker)
                    && self.rt.replicas[key.replica.0].slots.iter().all(|s| {
                        s.ready
                            && s.occupant
                                .is_some_and(|id| self.rt_available(id) && s.physical_gen == Some(self.insts[&id].gen))
                    })
            })
    }

    /// Phase 8: the transaction's targets are all ready to publish.
    pub(in crate::driver) fn rt_txn_publish_due(&self) -> bool {
        self.rt.txn.as_ref().is_some_and(|t| self.txn_publishable(t))
    }

    /// Publish once every target is ready: one activation step, one epoch advance, contexts
    /// land, then ready callbacks. Returns whether it published.
    pub(in crate::driver) fn rt_txn_publish(&mut self) -> Result<bool, String> {
        if !self.rt_txn_publish_due() {
            return Ok(false);
        }
        let txn = self.rt.txn.take().unwrap();
        self.tr(|| format!("reshard:{}:publish", txn.id.0));
        let mut workers = Vec::new();
        for &key in &txn.keys {
            let worker = self.rt.pending_activations.remove(&key).unwrap();
            self.engine.activate_worker(worker)?;
            let group = self.rt.replicas.get_mut(key.replica.0).unwrap();
            let ids: Vec<_> = group.slots.iter().map(|s| s.occupant.unwrap()).collect();
            let layout = group.layout;
            group.authorized = false;
            group.in_txn = false;
            group.init_s_override = None;
            group.slots.fill(MemberSlot::default());
            self.rt.replicas[key.replica.0].state = ReplicaState::Serving;
            for (slot, &id) in ids.iter().enumerate() {
                self.rt.reservations.remove(&id);
                let inst = self.insts.get_mut(&id).unwrap();
                inst.resident_stage = Some((layout, slot));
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
            self.rt_event(key, "joined", Some(worker), ids.clone());
            workers.push((worker, ids[0]));
        }
        self.ss_clear_flags(txn.role);
        self.rt.role_epochs.get_mut(&txn.role).unwrap().0 += 1;
        let role = txn.role;
        let mut contexts = txn.contexts;
        contexts.sort_by_key(|c| c.i);
        for c in contexts {
            let r = &self.buf.reqs[c.i];
            if r.status != Status::InEngine || r.attempts != c.req.submission_attempt {
                continue;
            }
            let (worker, first) = workers[c.target];
            let ReshardContext { i, req, bytes, from, target } = c;
            match self.engine.import_pp_context(worker, req) {
                Ok(()) => {
                    self.buf.reqs[i].instance = Some(first);
                    let stats = self.ss_stats(role);
                    stats.kv_migrated_requests += 1;
                    stats.kv_landed_bytes += bytes;
                }
                Err(req) => self.ss_replay(role, ReshardContext { i, req: *req, bytes, target, from }),
            }
        }
        let stats = self.ss_stats(role);
        stats.reconfigurations += 1;
        let dt = self.now - txn.started;
        self.ss_stats(role).reconfiguring_role_s += dt;
        self.submit_pending()?;
        for key in txn.keys {
            self.dispatch_replica_ready(key)?;
        }
        Ok(true)
    }

    // ---- Ctx reads (pp_spotserve)

    pub(in crate::driver) fn pp_layout_stage_info(&self, role: Role, layout: LayoutId) -> Vec<StageInfo> {
        self.rt.layout(role, layout).map(|l| l.stage_info.clone()).unwrap_or_default()
    }

    pub(in crate::driver) fn pp_resident_of(&self, id: InstanceId) -> Option<(LayoutId, usize)> {
        self.insts.get(&id).and_then(|i| i.resident_stage)
    }

    pub(in crate::driver) fn pp_replica_context_bytes(&self, id: ReplicaId) -> u64 {
        let Some(g) = self.rt.replicas.get(id.0) else { return 0 };
        if self.rt.replicas[id.0].state != ReplicaState::Serving {
            return 0;
        }
        g.worker.map_or(0, |w| self.engine.worker_context_bytes(w))
    }

    pub(in crate::driver) fn pp_txn_of(&self, role: Role) -> Option<RoleTxnId> {
        self.rt.txn.as_ref().filter(|t| t.role == role).map(|t| t.id)
    }

    /// summary.json `pp.<role>.spotserve` (docs/schemas.md §6.7). Window `[t_warm, t_end]`.
    /// `degraded_s`: role time with fewer replicas serving at the planned width than the warm
    /// fleet had. `idle_billed_instance_s`: billed (running) instance-seconds of the role not
    /// attached to a live replica execution, counting each live attached device once.
    /// `*_moved_bytes`: bytes of re-shard legs that completed (cancelled legs excluded).
    pub(in crate::driver) fn reshard_summary(&self, role: Role, init_s: f64, planned_width: usize) -> serde_json::Value {
        let (t0, t1) = (self.p.t_warm, self.p.t_end);
        let baseline = self.rt.warm.get(&role).map_or(0, |w| w.0);
        let events: Vec<_> = self.rt.events.iter().filter(|e| e.role == role).collect();
        let insts: Vec<_> = self.insts.values().filter(|x| x.role == role).collect();
        let span = |x: &Inst| x.phys.timeline.running_at.map(|a| (a, x.end.map_or(f64::INFINITY, |e| e.0)));
        // Breakpoints: replica events and instance billing edges.
        let mut cuts: Vec<f64> = vec![t0, t1];
        cuts.extend(events.iter().map(|e| e.time));
        for x in &insts {
            if let Some((a, b)) = span(x) {
                cuts.extend([a, b]);
            }
        }
        cuts.retain(|t| t.is_finite() && (t0..=t1).contains(t));
        cuts.sort_by(f64::total_cmp);
        cuts.dedup();
        let (mut degraded, mut idle) = (0.0, 0.0);
        let mut state: BTreeMap<ReplicaId, (ReplicaState, usize, &[InstanceId])> = BTreeMap::new();
        let mut e = 0;
        for w in cuts.windows(2) {
            let (a, b) = (w[0], w[1]);
            while e < events.len() && events[e].time <= a {
                let ev = events[e];
                state.insert(ev.key.replica, (ev.state, ev.width, &ev.members));
                e += 1;
            }
            let full = state.values().filter(|(s, w, _)| *s == ReplicaState::Serving && *w == planned_width).count();
            if full < baseline {
                degraded += b - a;
            }
            let alive = |id: &InstanceId| {
                self.insts.get(id).and_then(|x| span(x)).is_some_and(|(s, end)| s <= a && a < end)
            };
            let attached: BTreeSet<InstanceId> = state
                .values()
                .filter(|(s, _, _)| *s != ReplicaState::Orphaned)
                .flat_map(|(_, _, m)| m.iter().copied())
                .filter(alive)
                .collect();
            let running = insts.iter().filter(|x| alive(&x.id())).count();
            idle += (b - a) * running.saturating_sub(attached.len()) as f64;
        }
        let completed = |pre: &str, checkpoint: Option<bool>| -> u64 {
            self.flows
                .iter()
                .filter(|f| f.id.starts_with(pre) && f.end.is_some() && !f.cancelled)
                .filter(|f| self.insts.get(&f.instance).is_some_and(|x| x.role == role))
                .filter(|f| checkpoint.is_none_or(|c| f.src.starts_with("external:") == c))
                .map(|f| f.bytes)
                .sum()
        };
        let stats = self.rt.ss.get(&role).cloned().unwrap_or_default();
        let mut v = serde_json::to_value(&stats).expect("ReshardStats serializes");
        // Cancelled legs' partial bytes (billed as transfer).
        let partial: u64 = self
            .flows
            .iter()
            .filter(|f| (f.id.starts_with("rec:ss:") || f.id.starts_with("wl:ss:")) && f.cancelled)
            .filter(|f| self.insts.get(&f.instance).is_some_and(|x| x.role == role))
            .filter_map(|f| f.moved)
            .sum();
        v["kv_wire_completed_bytes"] = json!(completed("rec:ss:", None));
        v["weight_peer_completed_bytes"] = json!(completed("wl:ss:", Some(false)));
        v["weight_checkpoint_completed_bytes"] = json!(completed("wl:ss:", Some(true)));
        v["cancelled_partial_bytes"] = json!(partial);
        v["planned_replicas"] = json!(baseline);
        v["degraded_s"] = json!(degraded);
        v["idle_billed_instance_s"] = json!(idle);
        v["init_s"] = json!(init_s);
        v["cutover"] = json!("serialized");
        v
    }
}

fn layer_counts(stages: &[StageInfo]) -> Vec<u32> {
    stages.iter().map(|s| s.layers).collect()
}
