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
//! 4. **Abort** (the fence): any loss, notice or physical replacement of a device the transaction
//!    depends on before publication (before cutover: the frozen sources' members and the
//!    targets; after it: the targets and every donor with a leg still in flight; a donor leaves
//!    the fence once its last leg completes), or any change of the role epoch other than the
//!    transaction's own retirements: every execution of the transaction retires, every exported
//!    context replays, and the policy plans again (from detection).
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
use spotlab_core::{PpRoleTxnId, PpStageInfo};

use super::*;
use crate::policy::reshard_plan as rp;

#[derive(Clone, Debug)]
pub(in crate::driver) struct SsTarget {
    /// Existing replica identity, or `None` for a new replica (created at cutover).
    replica: Option<ReplicaId>,
    /// The serving execution whose contexts this target takes over.
    source: Option<ExecutionKey>,
    layout: LayoutId,
    market: Market,
    devices: Vec<InstanceId>,
}

struct SsContext {
    i: usize,
    req: Request,
    /// Logical bytes of the context at export.
    bytes: u64,
    target: usize,
    from: WorkerId,
}

#[derive(Clone, Debug)]
struct SsLeg {
    bytes: u64,
    src: IlEndpoint,
    cap: Option<f64>,
    kind: LoadKind,
    /// The device read from (a peer weight copy or a KV slice), `None` for the checkpoint.
    donor: Option<InstanceId>,
}

/// One member's re-shard load: its legs and the checkpoint share of its stage bytes.
#[derive(Clone, Debug, Default)]
struct SsLoad {
    legs: Vec<SsLeg>,
    checkpoint_frac: f64,
}

pub(in crate::driver) struct SsTxn {
    id: PpRoleTxnId,
    role: Role,
    started: Time,
    /// Cutover done: targets are loading.
    pub(in crate::driver) staging: bool,
    /// A loss broke the transaction (handled in the start phase).
    abort: bool,
    /// Frozen serving executions and their workers.
    sources: Vec<(ExecutionKey, WorkerId)>,
    /// Stopped replicas no target takes over.
    retire: Vec<ReplicaId>,
    targets: Vec<SsTarget>,
    /// Target executions after cutover, in target order.
    pub(in crate::driver) keys: Vec<ExecutionKey>,
    contexts: Vec<SsContext>,
    loads: BTreeMap<PpMemberKey, SsLoad>,
    /// The role epoch the transaction expects (updated after its own retirements).
    epoch: RoleEpoch,
    /// Fenced devices and their physical generations (module docs, step 4).
    fence: BTreeMap<InstanceId, u64>,
    /// Legs in flight per donor, and each submitted leg flow's donor.
    donor_legs: BTreeMap<InstanceId, usize>,
    leg_donor: BTreeMap<String, InstanceId>,
}

/// `summary.pp.<role>.spotserve` (docs/schemas.md §6.7).
#[derive(Clone, Debug, Default, serde::Serialize)]
pub(in crate::driver) struct SsStats {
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

impl Driver {
    fn ss_spec(&self, role: Role) -> &PpReshardSpec {
        self.pp_spec(role).reshard.as_ref().expect("pp_spotserve role")
    }

    fn ss_stats(&mut self, role: Role) -> &mut SsStats {
        self.pp.ss.entry(role).or_default()
    }

    fn inst_zone(&self, id: InstanceId) -> &str {
        &self.insts[&id].phys.slot.pool.zone
    }

    /// Validate and install a role-wide plan (`pp_spotserve`).
    pub(in crate::driver) fn apply_pp_rolewide(&mut self, plan: PpPlan) -> Result<PpActionOutcome, String> {
        let txn = match self.validate_rolewide(&plan) {
            Ok(txn) => txn,
            Err(e) => return Ok(PpActionOutcome::Rejected(e)),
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
            self.engine.freeze_pp_worker(worker)?;
            self.pp.groups.get_mut(&key.replica).unwrap().txn = true;
        }
        for t in &txn.targets {
            if let Some(r) = t.replica {
                self.pp.groups.get_mut(&r).unwrap().txn = true;
            }
        }
        self.tr(|| format!("reshard:{}:apply", id.0));
        let ready = txn.sources.is_empty();
        self.pp.txn = Some(txn);
        if ready {
            self.pp_txn_cutover()?;
        }
        Ok(PpActionOutcome::Applied { keys, transaction: Some(id) })
    }

    fn validate_rolewide(&mut self, plan: &PpPlan) -> Result<SsTxn, PpActionError> {
        use PpActionError::*;
        let PlanScope::RoleWide { expected, retire } = &plan.scope else { return Err(InvalidPlan) };
        let role = plan.role;
        if self.pp.epochs.get(&role) != Some(expected) {
            return Err(StaleRoleEpoch);
        }
        if self.pp.txn.is_some() {
            return Err(Conflict);
        }
        if plan.cutover != Cutover::AtBatchBoundary {
            return Err(InvalidPlan);
        }
        let spec = self.ss_spec(role);
        let groups: Vec<ReplicaId> =
            self.pp.groups.iter().filter(|(_, g)| g.role == role).map(|(&r, _)| r).collect();
        for r in &groups {
            let g = &self.pp.groups[r];
            if g.authorized || g.draining || self.replicas[r.0].view.state == ReplicaState::Reconfiguring {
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
            if !self.pp_current(key) || self.pp.groups[&key.replica].role != role {
                return Err(StaleGeneration);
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
                let SlotTarget::Use(id) = s else { return Err(InvalidPlan) };
                let inst = self.insts.get(id).ok_or(InvalidPlan)?;
                if inst.role != role || !inst.booted || !self.pp_available(*id) || !used.insert(*id) {
                    return Err(InvalidPlan);
                }
                if self.pp.reservations.get(id).is_some_and(|k| self.pp.groups[&k.execution.replica].role != role) {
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
            let serving = existing.filter(|k| self.replicas[k.replica.0].view.state == ReplicaState::Serving);
            if let Some(k) = serving {
                let g = &self.pp.groups[&k.replica];
                let same = g.layout == r.layout
                    && self.replicas[k.replica.0].view.members.iter().map(|m| m.instance).eq(devices.iter().copied());
                if same {
                    retained.insert(k.replica);
                    continue;
                }
            }
            targets.push(SsTarget {
                replica: existing.map(|k| k.replica),
                source: serving,
                layout: r.layout,
                market,
                devices,
            });
        }
        // A retained replica's members serve on; nobody else may use them.
        for r in &retained {
            for m in &self.replicas[r.0].view.members {
                if targets.iter().any(|t| t.devices.contains(&m.instance)) {
                    return Err(Conflict);
                }
            }
        }
        for &r in &groups {
            if retained.contains(&r) || self.replicas[r.0].view.state != ReplicaState::Serving {
                continue;
            }
            let worker = self.pp.groups[&r].worker.ok_or(Conflict)?;
            if self.engine.worker_state(worker).is_none() {
                return Err(Conflict);
            }
            // Freezing needs stage-event timing (every configured PP role of width >= 2 has it).
            if !self.engine.pp_pipelined(worker) {
                return Err(PpActionError::Unsupported);
            }
            sources.push((self.replicas[r.0].key(), worker));
        }
        if targets.is_empty() {
            return Err(InvalidPlan);
        }
        let targeted: BTreeSet<ReplicaId> = targets.iter().filter_map(|t| t.replica).collect();
        let retire = groups
            .into_iter()
            .filter(|r| !retained.contains(r) && !targeted.contains(r))
            .collect();
        let id = PpRoleTxnId(self.pp.next_txn);
        self.pp.next_txn += 1;
        // Fence: the frozen sources' members and the targets' devices.
        let mut fence = BTreeMap::new();
        for &(k, _) in &sources {
            for m in &self.replicas[k.replica.0].view.members {
                fence.insert(m.instance, self.insts[&m.instance].gen);
            }
        }
        for t in &targets {
            for &d in &t.devices {
                fence.insert(d, self.insts[&d].gen);
            }
        }
        Ok(SsTxn {
            id,
            role,
            started: self.now,
            staging: false,
            abort: false,
            sources,
            retire,
            targets,
            keys: Vec::new(),
            contexts: Vec::new(),
            loads: BTreeMap::new(),
            epoch: self.pp.epochs[&role],
            fence,
            donor_legs: BTreeMap::new(),
            leg_donor: BTreeMap::new(),
        })
    }

    /// The fence (module docs, step 4): a fenced device lost, noticed or replaced, or the role
    /// epoch moved by someone else.
    /// The fence, physically: the role epoch moved, a fenced device is unavailable (noticed or
    /// ended) or was relaunched, or one of the transaction's executions stopped.
    pub(in crate::driver) fn ss_fence_broken(&self, t: &SsTxn) -> bool {
        self.pp.epochs.get(&t.role) != Some(&t.epoch)
            || t.fence.iter().any(|(id, &gen)| !self.pp_available(*id) || self.insts[id].gen != gen)
            || if t.staging {
                t.keys.iter().any(|k| !self.pp_current(*k))
            } else {
                t.sources.iter().any(|(k, _)| !self.pp_current(*k))
            }
    }

    /// When the controller learns of `id`'s loss: at its deferred kill notice or pending
    /// detection (a zero-lead kill, arch §8.9), else now (a notice, a known end).
    fn ss_loss_visible_at(&self, id: InstanceId) -> Time {
        let notice = self.pp.kill_notices.keys().filter(|(_, x)| *x == id).map(|(at, _)| at.0);
        let detection = self.pp.detections.values().filter_map(|d| match &d.failure.cause {
            PpFailureCause::PhysicalLoss { victims, .. } if victims.iter().any(|v| v.instance == id) => {
                Some(d.failure.detect_at)
            }
            _ => None,
        });
        earliest_future(self.now, notice.chain(detection))
    }

    /// When an execution's stop becomes visible: its pending detection, else now.
    fn ss_stop_visible_at(&self, key: ExecutionKey) -> Time {
        earliest_future(
            self.now,
            self.pp
                .detections
                .values()
                .filter(|d| d.failure.failed_execution == Some(key))
                .map(|d| d.failure.detect_at),
        )
    }

    /// Review r3 (N5): the earliest time the controller learns of any cause breaking the fence
    /// (`None`: intact). Each cause has its own visibility (a dead device at its kill notice or
    /// detection, a stopped execution at its detection, an epoch move at its loss's detection,
    /// a notice or relaunch now): a known cause is never held behind an unrelated undetected
    /// one, and a held transaction aborts when its own first cause becomes known.
    fn ss_break_visible_at(&self, t: &SsTxn) -> Option<Time> {
        let now = self.now;
        let mut at: Option<Time> = None;
        let mut see = |x: Time| at = Some(at.map_or(x, |a: Time| a.min(x)));
        let cur = self.pp.epochs.get(&t.role).map_or(t.epoch.0, |e| e.0);
        for e in (t.epoch.0 + 1)..=cur {
            see(self.pp.epoch_visible.get(&(t.role, e)).copied().unwrap_or(now));
        }
        for (id, &gen) in &t.fence {
            if !self.pp_available(*id) {
                see(self.ss_loss_visible_at(*id));
            } else if self.insts[id].gen != gen {
                see(now);
            }
        }
        let keys: Vec<ExecutionKey> =
            if t.staging { t.keys.clone() } else { t.sources.iter().map(|(k, _)| *k).collect() };
        for k in keys.into_iter().filter(|k| !self.pp_current(*k)) {
            see(self.ss_stop_visible_at(k));
        }
        at
    }

    /// The fence is broken and the controller knows it: abort now.
    fn ss_known_broken(&self, t: &SsTxn) -> bool {
        self.ss_break_visible_at(t).is_some_and(|at| at <= self.now)
    }

    /// Whether the transaction needs the start phase now (quiesced freeze, or an abort).
    pub(in crate::driver) fn pp_txn_due(&self) -> bool {
        self.pp.txn.as_ref().is_some_and(|t| {
            t.abort
                || self.ss_known_broken(t)
                || (!t.staging
                    && !self.ss_fence_broken(t)
                    && t.sources.iter().all(|&(_, w)| self.engine.pp_quiesced(w)))
        })
    }

    /// Start phase: abort a broken transaction, or cut over once every frozen worker quiesced.
    /// Returns whether it acted (the caller settles the resulting retirements first).
    pub(in crate::driver) fn pp_txn_step(&mut self) -> Result<bool, String> {
        let Some(txn) = &self.pp.txn else { return Ok(false) };
        if txn.abort || self.ss_known_broken(txn) {
            self.pp_txn_abort()?;
            return Ok(true);
        }
        if self.ss_fence_broken(txn) {
            return Ok(false); // Held until the detection.
        }
        if !txn.staging && txn.sources.iter().all(|&(_, w)| self.engine.pp_quiesced(w)) {
            self.pp_txn_cutover()?;
            return Ok(true);
        }
        Ok(false)
    }

    /// After loss collection: a loss that touched the transaction breaks it.
    pub(in crate::driver) fn pp_txn_check_abort(&mut self) {
        let broken = match &self.pp.txn {
            Some(t) if !t.abort => self.ss_known_broken(t),
            _ => false,
        };
        if broken {
            self.pp.txn.as_mut().unwrap().abort = true;
        }
    }

    fn pp_txn_abort(&mut self) -> Result<(), String> {
        let txn = self.pp.txn.take().unwrap();
        self.tr(|| format!("reshard:{}:abort", txn.id.0));
        let live: Vec<ExecutionKey> = if txn.staging {
            txn.keys.clone()
        } else {
            txn.sources.iter().map(|s| s.0).collect()
        };
        for k in live {
            if self.pp_current(k) {
                self.pp_invalidate(k, Some(PpRetirement::Reconfigure))?;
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
        self.pp_finish_losses();
        Ok(())
    }

    fn ss_clear_flags(&mut self, role: Role) {
        for g in self.pp.groups.values_mut().filter(|g| g.role == role) {
            g.txn = false;
            g.init_s = None;
        }
    }

    /// An exported context that will not land: back to the one-shot replay (released now).
    fn ss_replay(&mut self, role: Role, c: SsContext) {
        let SsContext { i, mut req, from, .. } = c;
        let r = &self.buf.reqs[i];
        if r.status != Status::InEngine || r.attempts != req.submission_attempt {
            return;
        }
        req.lose_worker(self.now);
        let r = &mut self.buf.reqs[i];
        r.delivered = req.num_output_tokens;
        r.first_token_t = req.first_token_time;
        r.cached_per_attempt
            .push(req.lookup.as_ref().map_or(0, |l| l.hbm_tokens + l.tier_tokens));
        r.status = Status::HeldFailed;
        r.payload = Payload::Il(req);
        self.obs.maybe_held.insert(i);
        self.pp_hold_failure(role, Some(from), i, FailKind::WorkerKilled, self.now);
        self.ss_stats(role).replayed_contexts += 1;
    }

    /// A request ended (timeout, drop) while its context is owned by the transaction.
    pub(in crate::driver) fn pp_txn_drop_context(&mut self, i: usize) -> bool {
        let Some(txn) = self.pp.txn.as_mut() else { return false };
        let before = txn.contexts.len();
        txn.contexts.retain(|c| c.i != i);
        txn.contexts.len() < before
    }

    fn pp_txn_cutover(&mut self) -> Result<(), String> {
        let mut txn = self.pp.txn.take().unwrap();
        let role = txn.role;
        // Targets must still be usable (an idle device can end without touching any execution).
        let ok = txn.targets.iter().flat_map(|t| &t.devices).all(|&d| self.pp_available(d) && self.insts[&d].booted);
        if !ok || self.ss_fence_broken(&txn) {
            txn.abort = true;
            self.pp.txn = Some(txn);
            return self.pp_txn_abort();
        }
        self.tr(|| format!("reshard:{}:cutover", txn.id.0));
        // Old placements: the frozen sources' members (contexts are read there).
        let old_members: BTreeMap<ExecutionKey, (LayoutId, Vec<InstanceId>)> = txn
            .sources
            .iter()
            .map(|&(k, _)| {
                let g = &self.pp.groups[&k.replica];
                (k, (g.layout, self.replicas[k.replica.0].view.members.iter().map(|m| m.instance).collect()))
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
                txn.contexts.push(SsContext { i, req, bytes, target: t, from: worker });
            }
        }
        for &(k, _) in &txn.sources {
            self.pp_invalidate(k, Some(PpRetirement::Reconfigure))?;
        }
        self.pp_finish_losses();
        // The transaction's own retirements moved the role epoch: expect the new one.
        txn.epoch = self.pp.epochs[&role];
        // Re-slot: release the role's reservations, then reserve per target.
        let affected: BTreeSet<ReplicaId> = txn
            .targets
            .iter()
            .filter_map(|t| t.replica)
            .chain(txn.retire.iter().copied())
            .chain(txn.sources.iter().map(|s| s.0.replica))
            .collect();
        self.pp.reservations.retain(|_, k| !affected.contains(&k.execution.replica));
        for r in &affected {
            let g = self.pp.groups.get_mut(r).unwrap();
            g.slots.fill(RepairSlot::default());
            g.revision += 1;
        }
        let init_s = self.ss_spec(role).init_s;
        let mut keys = Vec::new();
        for target in &txn.targets {
            let key = match target.replica {
                Some(r) => self.replicas[r.0].key(),
                None => self.pp_create(role, target.market),
            };
            let g = self.pp.groups.get_mut(&key.replica).unwrap();
            g.layout = target.layout;
            g.market = target.market;
            g.slots = vec![RepairSlot::default(); target.devices.len()];
            g.init_s = Some(init_s);
            g.txn = true;
            g.authorized = true;
            for (slot, &d) in target.devices.iter().enumerate() {
                self.pp_reserve(PpMemberKey { execution: key, slot }, d);
            }
            self.replicas[key.replica.0].view.state = ReplicaState::Reconfiguring;
            self.pp_event(key, "planned", None, target.devices.clone(), None);
            keys.push(key);
        }
        txn.keys = keys;
        txn.loads = self.ss_transfers(&txn, &old_members, &kv_ok, &no_reuse);
        // Fence from here: the targets, and each donor until its last leg completes.
        txn.fence = txn
            .targets
            .iter()
            .flat_map(|t| t.devices.iter().copied())
            .map(|d| (d, self.insts[&d].gen))
            .collect();
        for leg in txn.loads.values().flat_map(|l| &l.legs).filter(|l| l.bytes > 0) {
            if let Some(d) = leg.donor {
                *txn.donor_legs.entry(d).or_default() += 1;
                txn.fence.insert(d, self.insts[&d].gen);
            }
        }
        let dropped = kv_ok.iter().zip(&txn.targets).filter(|(ok, t)| !**ok && t.source.is_some()).count();
        self.ss_stats(role).staging_dropped_replicas += dropped as u64;
        txn.staging = true;
        let keys = txn.keys.clone();
        self.pp.txn = Some(txn);
        for key in keys {
            self.pp_authorize(key);
        }
        Ok(())
    }

    /// Staging check (module docs): which targets keep their contexts, and which devices free
    /// their old weights before loading.
    fn ss_staging(
        &self,
        txn: &SsTxn,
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
                .pp_resident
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
                        crate::policy::reshard_plan::weight_reuse(stages, self.insts[&d].pp_resident, t.layout, s)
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
        txn: &SsTxn,
        old: &BTreeMap<ExecutionKey, (LayoutId, Vec<InstanceId>)>,
        kv_ok: &[bool],
        no_reuse: &BTreeSet<InstanceId>,
    ) -> BTreeMap<PpMemberKey, SsLoad> {
        let role = txn.role;
        let spec = self.ss_spec(role).clone();
        let stages = &spec.stages;
        let retained_ids: BTreeSet<InstanceId> = self
            .pp
            .groups
            .iter()
            .filter(|(r, g)| g.role == role && !g.txn && self.replicas[r.0].view.state == ReplicaState::Serving)
            .flat_map(|(r, _)| self.replicas[r.0].view.members.iter().map(|m| m.instance))
            .collect();
        // Donors: alive role devices holding a resident stage, not serving elsewhere.
        let donors: Vec<(InstanceId, usize, rp::Held)> = self
            .insts
            .values()
            .filter(|i| i.role == role && self.pp_available(i.id()) && !no_reuse.contains(&i.id()))
            .filter(|i| !retained_ids.contains(&i.id()))
            .filter_map(|i| Some((i.id(), i.node?, rp::held(stages, i.pp_resident)?)))
            .collect();
        let node_of: BTreeMap<InstanceId, usize> = donors.iter().map(|d| (d.0, d.1)).collect();
        let mut out = BTreeMap::new();
        let mut stats = SsStats::default();
        for (t, target) in txn.targets.iter().enumerate() {
            let st = &stages[&target.layout];
            let key = txn.keys[t];
            for (s, &d) in target.devices.iter().enumerate() {
                let member = PpMemberKey { execution: key, slot: s };
                let own = donors.iter().find(|x| x.0 == d).map(|x| x.2);
                let others: Vec<(InstanceId, rp::Held)> =
                    donors.iter().filter(|x| x.0 != d).map(|x| (x.0, x.2)).collect();
                let sup = rp::supply(stages, target.layout, s, own, &others);
                stats.weight_retained_bytes += sup.retained;
                let mut load = SsLoad::default();
                for (id, bytes) in sup.peers {
                    stats.weight_peer_planned_bytes += bytes;
                    load.legs.push(SsLeg {
                        bytes,
                        src: IlEndpoint::Node(node_of[&id]),
                        cap: spec.flow_cap_bytes_per_s,
                        kind: LoadKind::ReshardWeights,
                        donor: Some(id),
                    });
                }
                if sup.checkpoint > 0 {
                    stats.weight_checkpoint_planned_bytes += sup.checkpoint;
                    let cap = match self.pp_spec(role).layout_stages(target.layout).and_then(|w| w.get(s)) {
                        Some(WeightLoad::Flow { cap_bytes_per_s, .. }) => *cap_bytes_per_s,
                        _ => None,
                    };
                    load.legs.push(SsLeg {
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
                out.entry(PpMemberKey { execution: key, slot: j }).or_insert_with(SsLoad::default).legs.push(SsLeg {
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
    pub(in crate::driver) fn pp_txn_load_plan(
        &mut self,
        key: PpMemberKey,
        instance: InstanceId,
    ) -> Result<Option<(LoadPlan, Vec<Option<InstanceId>>)>, String> {
        let Some(load) = self.pp.txn.as_ref().filter(|t| t.staging).and_then(|t| t.loads.get(&key)).cloned() else {
            return Ok(None);
        };
        let node = self.insts[&instance].node.ok_or_else(|| format!("PP member {} has no node", instance.0))?;
        let group = &self.pp.groups[&key.execution.replica];
        let deser = match self.pp_spec(group.role).layout_stages(group.layout).and_then(|w| w.get(key.slot)) {
            Some(WeightLoad::Flow { deser_s, .. }) => *deser_s,
            #[cfg(test)]
            Some(WeightLoad::Fixed { s }) => *s,
            _ => 0.0,
        };
        // The device's old weights are being replaced: no longer a resident stage.
        self.insts.get_mut(&instance).unwrap().pp_resident = None;
        let legs: Vec<SsLeg> = load.legs.into_iter().filter(|l| l.bytes > 0).collect();
        let donors = legs.iter().map(|l| l.donor).collect();
        let stages: Vec<LoadStage> = legs
            .into_iter()
            .map(|l| LoadStage { bytes: l.bytes, src: l.src, dst: IlEndpoint::Node(node), cap_bytes_per_s: l.cap, kind: l.kind })
            .collect();
        Ok(Some((
            LoadPlan {
                readiness: LoadReadiness {
                    pp: Some(key),
                    required_stages: (0..stages.len()).collect(),
                    replicas: vec![key.execution.replica],
                    deser_s: deser * load.checkpoint_frac,
                },
                stages,
            },
            donors,
        )))
    }

    /// The flows `first..` were just submitted for a re-shard member's `donors` legs.
    pub(in crate::driver) fn pp_txn_register_legs(&mut self, first: usize, donors: Vec<Option<InstanceId>>) {
        let Some(txn) = self.pp.txn.as_mut() else { return };
        for (j, d) in donors.into_iter().enumerate() {
            if let (Some(d), Some(f)) = (d, self.flows.get(first + j)) {
                txn.leg_donor.insert(f.id.clone(), d);
            }
        }
    }

    /// Review r3 (N2): a device's physical loss stops every re-shard leg it sources, at the
    /// kill (the bytes moved so far are recorded and billed). The donor stays fenced (its legs
    /// never complete), so the transaction holds until the loss is visible, then aborts.
    pub(in crate::driver) fn pp_txn_instance_lost(&mut self, id: InstanceId) {
        let Some(txn) = self.pp.txn.as_ref() else { return };
        let fids: Vec<String> =
            txn.leg_donor.iter().filter(|(_, d)| **d == id).map(|(f, _)| f.clone()).collect();
        for fid in fids {
            let Some(k) = self.flows.iter().rposition(|f| f.id == fid && f.end.is_none()) else { continue };
            let rem = self.engine.cancel_flow_remaining(&fid).unwrap_or(0.0);
            let bytes = self.flows[k].bytes;
            self.flows[k].moved = Some(bytes - (rem.round() as u64).min(bytes));
            self.flows[k].end = Some(self.now);
            self.flows[k].cancelled = true;
            self.tr(|| format!("flow_cancel:{fid}"));
        }
    }

    /// The node-to-node protocol of `instance`'s role's re-shard legs (`None`: the NICs' own).
    pub(in crate::driver) fn ss_flow_protocol(&self, instance: InstanceId) -> Option<String> {
        let role = self.insts.get(&instance)?.role;
        self.pp_spec(role).reshard.as_ref()?.flow_protocol.clone()
    }

    /// A re-shard leg completed: its donor leaves the fence after its last leg (review fix:
    /// per leg, not per member).
    pub(in crate::driver) fn pp_txn_leg_done(&mut self, fid: &str) {
        let Some(txn) = self.pp.txn.as_mut() else { return };
        let Some(d) = txn.leg_donor.remove(fid) else { return };
        let Some(n) = txn.donor_legs.get_mut(&d) else { return };
        *n -= 1;
        if *n == 0 {
            txn.donor_legs.remove(&d);
            if !txn.targets.iter().any(|t| t.devices.contains(&d)) {
                txn.fence.remove(&d);
            }
        }
    }

    /// Publish once every target is ready: one activation step, one epoch advance, contexts
    /// land, then ready callbacks. Returns whether it published.
    pub(in crate::driver) fn pp_txn_publish(&mut self) -> Result<bool, String> {
        let Some(txn) = self.pp.txn.as_ref().filter(|t| t.staging && !t.abort) else { return Ok(false) };
        // Revalidated here; a broken fence aborts at the next start phase.
        if self.ss_fence_broken(txn) {
            return Ok(false);
        }
        for &key in &txn.keys {
            let Some(&worker) = self.pp.activations.get(&key) else { return Ok(false) };
            if !self.pp_current(key) || self.pp.groups[&key.replica].worker != Some(worker) {
                return Ok(false);
            }
            let group = &self.pp.groups[&key.replica];
            if !group.slots.iter().all(|s| {
                s.ready
                    && s.occupant.is_some_and(|id| self.pp_available(id) && s.physical_gen == Some(self.insts[&id].gen))
            }) {
                return Ok(false);
            }
        }
        let txn = self.pp.txn.take().unwrap();
        self.tr(|| format!("reshard:{}:publish", txn.id.0));
        let mut workers = Vec::new();
        for &key in &txn.keys {
            let worker = self.pp.activations.remove(&key).unwrap();
            self.engine.activate_pp_worker(worker)?;
            let group = self.pp.groups.get_mut(&key.replica).unwrap();
            let ids: Vec<_> = group.slots.iter().map(|s| s.occupant.unwrap()).collect();
            let layout = group.layout;
            group.authorized = false;
            group.txn = false;
            group.init_s = None;
            group.slots.fill(RepairSlot::default());
            self.replicas[key.replica.0].view.state = ReplicaState::Serving;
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
            self.pp_event(key, "joined", Some(worker), ids.clone(), None);
            workers.push((worker, ids[0]));
        }
        self.ss_clear_flags(txn.role);
        self.pp.epochs.get_mut(&txn.role).unwrap().0 += 1;
        let role = txn.role;
        let mut contexts = txn.contexts;
        contexts.sort_by_key(|c| c.i);
        for c in contexts {
            let r = &self.buf.reqs[c.i];
            if r.status != Status::InEngine || r.attempts != c.req.submission_attempt {
                continue;
            }
            let (worker, first) = workers[c.target];
            let SsContext { i, req, bytes, from, target } = c;
            match self.engine.import_pp_context(worker, req) {
                Ok(()) => {
                    self.buf.reqs[i].instance = Some(first);
                    let stats = self.ss_stats(role);
                    stats.kv_migrated_requests += 1;
                    stats.kv_landed_bytes += bytes;
                }
                Err(req) => self.ss_replay(role, SsContext { i, req: *req, bytes, target, from }),
            }
        }
        let stats = self.ss_stats(role);
        stats.reconfigurations += 1;
        let dt = self.now - txn.started;
        self.ss_stats(role).reconfiguring_role_s += dt;
        self.submit_pending()?;
        for key in txn.keys {
            self.dispatch(None, |p, c| p.on_replica_ready(c, key))?;
        }
        Ok(true)
    }

    // ---- Ctx reads (pp_spotserve)

    pub(in crate::driver) fn pp_layout_stage_info(&self, role: Role, layout: LayoutId) -> Vec<PpStageInfo> {
        self.role_spec(role)
            .and_then(|s| s.pp.as_ref())
            .and_then(|p| p.reshard.as_ref())
            .and_then(|r| r.stages.get(&layout).cloned())
            .unwrap_or_default()
    }

    pub(in crate::driver) fn pp_resident_of(&self, id: InstanceId) -> Option<(LayoutId, usize)> {
        self.insts.get(&id).and_then(|i| i.pp_resident)
    }

    pub(in crate::driver) fn pp_replica_context_bytes(&self, id: ReplicaId) -> u64 {
        let Some(g) = self.pp.groups.get(&id) else { return 0 };
        if self.replicas[id.0].view.state != ReplicaState::Serving {
            return 0;
        }
        g.worker.map_or(0, |w| self.engine.worker_context_bytes(w))
    }

    pub(in crate::driver) fn pp_txn_of(&self, role: Role) -> Option<PpRoleTxnId> {
        self.pp.txn.as_ref().filter(|t| t.role == role).map(|t| t.id)
    }

    /// summary.json `pp.<role>.spotserve` (docs/schemas.md §6.7). Window `[t_warm, t_end]`.
    /// `degraded_s`: role time with fewer replicas serving at the planned width than the warm
    /// fleet had. `idle_billed_instance_s`: billed (running) instance-seconds of the role not
    /// attached to a live replica execution, counting each live attached device once.
    /// `*_moved_bytes`: bytes of re-shard legs that completed (cancelled legs excluded).
    pub(in crate::driver) fn ss_summary(&self, role: Role, init_s: f64, planned_width: usize) -> serde_json::Value {
        let (t0, t1) = (self.p.t_warm, self.p.t_end);
        let baseline = self.pp.warm.get(&role).map_or(0, |w| w.0);
        let events: Vec<_> = self.pp.events.iter().filter(|e| e.role == role).collect();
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
        let stats = self.pp.ss.get(&role).cloned().unwrap_or_default();
        let mut v = serde_json::to_value(&stats).expect("SsStats serializes");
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

/// The earliest of `times` after `now`, else `now` (already visible).
fn earliest_future(now: Time, times: impl Iterator<Item = Time>) -> Time {
    let t = times.filter(|&t| t > now).fold(f64::INFINITY, f64::min);
    if t.is_finite() { t } else { now }
}

fn layer_counts(stages: &[PpStageInfo]) -> Vec<u32> {
    stages.iter().map(|s| s.layers).collect()
}
