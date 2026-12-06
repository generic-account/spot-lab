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
//! 4. **Abort** on any loss or notice of a target, donor or frozen source before publication:
//!    every execution of the transaction retires, every exported context replays, and the policy
//!    plans again (from detection).
//!
//! Staging (pp.md §6.5 "staging capacity"): per device, old resident weights + fetched weights
//! + held old KV + incoming KV must fit its usable HBM. Over it, the device's targets and sources
//! drop their contexts (replay); still over, it frees its old weights first (no reuse, no donor).

use inference_lab::request::Request;
use spotlab_core::{PpRoleTxnId, PpStageInfo};

use super::*;
use crate::policy::reshard_plan::stage_bytes;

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
    kv: bool,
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
}

/// `summary.pp.<role>.spotserve` (docs/schemas.md §6.7).
#[derive(Clone, Debug, Default, serde::Serialize)]
pub(in crate::driver) struct SsStats {
    pub reconfigurations: u64,
    pub aborted: u64,
    /// Role-seconds from a transaction's apply to its publication or abort.
    pub reconfiguring_role_s: f64,
    pub kv_migrated_requests: u64,
    /// Bytes of the exported contexts (each sequence's full KV, all layers).
    pub kv_exported_bytes: u64,
    /// KV bytes on the wire (`rec` legs) and kept in place (same-node layer slices).
    pub kv_wire_bytes: u64,
    pub kv_retained_bytes: u64,
    /// Exported contexts that replayed (did not fit their target, or an abort).
    pub replayed_contexts: u64,
    /// Targets whose contexts the staging check dropped (they replay).
    pub staging_dropped_replicas: u64,
    pub weight_retained_bytes: u64,
    pub weight_peer_bytes: u64,
    pub weight_checkpoint_bytes: u64,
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
        })
    }

    /// Whether the transaction needs the start phase now (quiesced freeze, or an abort).
    pub(in crate::driver) fn pp_txn_due(&self) -> bool {
        self.pp.txn.as_ref().is_some_and(|t| {
            t.abort
                || (!t.staging && t.sources.iter().all(|&(_, w)| self.engine.pp_quiesced(w)))
        })
    }

    /// Start phase: abort a broken transaction, or cut over once every frozen worker quiesced.
    /// Returns whether it acted (the caller settles the resulting retirements first).
    pub(in crate::driver) fn pp_txn_step(&mut self) -> Result<bool, String> {
        let Some(txn) = &self.pp.txn else { return Ok(false) };
        if txn.abort {
            self.pp_txn_abort()?;
            return Ok(true);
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
            Some(t) if !t.abort => {
                if t.staging {
                    t.keys.iter().any(|k| !self.pp_current(*k))
                } else {
                    t.sources.iter().any(|(k, _)| !self.pp_current(*k))
                }
            }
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
        if !ok {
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
        // Donors are dependencies of the members they feed until those loads finish.
        for (member, load) in &txn.loads {
            for leg in &load.legs {
                if let IlEndpoint::Node(node) = leg.src {
                    if let Some(donor) = self.insts.values().find(|i| i.node == Some(node) && i.alive()).map(|i| i.id()) {
                        self.pp.sources.entry(donor).or_default().insert(*member);
                    }
                }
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

    /// Per-member load legs: retained layers stay, missing ones come from a peer that holds
    /// them (widest reach, then lowest instance id) or the checkpoint; KV legs per old member.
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
        let donors: Vec<(InstanceId, usize, (u32, u32))> = self
            .insts
            .values()
            .filter(|i| i.role == role && i.alive() && i.node.is_some() && !no_reuse.contains(&i.id()))
            .filter(|i| !retained_ids.contains(&i.id()))
            .filter_map(|i| {
                let (l, s) = i.pp_resident?;
                let st = stages.get(&l)?;
                let a: u32 = st[..s].iter().map(|x| x.layers).sum();
                Some((i.id(), i.node.unwrap(), (a, a + st[s].layers)))
            })
            .collect();
        let mut out = BTreeMap::new();
        let mut stats = SsStats::default();
        for (t, target) in txn.targets.iter().enumerate() {
            let st = &stages[&target.layout];
            let key = txn.keys[t];
            for (s, &d) in target.devices.iter().enumerate() {
                let member = PpMemberKey { execution: key, slot: s };
                let a: u32 = st[..s].iter().map(|x| x.layers).sum();
                let (a, b) = (a, a + st[s].layers);
                // Retained: the device's own resident layers within [a, b).
                let own = (!no_reuse.contains(&d))
                    .then(|| donors.iter().find(|x| x.0 == d).map(|x| x.2))
                    .flatten()
                    .map(|(x, y)| (x.max(a), y.min(b)))
                    .filter(|(x, y)| y > x);
                let mut missing = Vec::new();
                match own {
                    Some((x, y)) => {
                        stats.weight_retained_bytes += stage_bytes(st, s, (x, y));
                        if x > a {
                            missing.push((a, x));
                        }
                        if b > y {
                            missing.push((y, b));
                        }
                    }
                    None => missing.push((a, b)),
                }
                let mut load = SsLoad::default();
                let mut ckpt = 0u64;
                let mut peer: BTreeMap<(u64, usize), u64> = BTreeMap::new();
                for (lo, hi) in missing {
                    let mut x = lo;
                    while x < hi {
                        let best = donors
                            .iter()
                            .filter(|c| c.0 != d && c.2 .0 <= x && x < c.2 .1)
                            .max_by(|p, q| p.2 .1.cmp(&q.2 .1).then(q.0.cmp(&p.0)));
                        match best {
                            Some(&(id, node, (_, reach))) => {
                                let y = reach.min(hi);
                                *peer.entry((id.0, node)).or_default() += stage_bytes(st, s, (x, y));
                                x = y;
                            }
                            None => {
                                // To the next layer some donor covers.
                                let y = donors
                                    .iter()
                                    .filter(|c| c.0 != d && c.2 .0 > x)
                                    .map(|c| c.2 .0)
                                    .min()
                                    .unwrap_or(hi)
                                    .min(hi);
                                ckpt += stage_bytes(st, s, (x, y));
                                x = y;
                            }
                        }
                    }
                }
                for ((_, node), bytes) in peer {
                    stats.weight_peer_bytes += bytes;
                    load.legs.push(SsLeg { bytes, src: IlEndpoint::Node(node), cap: spec.flow_cap_bytes_per_s, kv: false });
                }
                if ckpt > 0 {
                    stats.weight_checkpoint_bytes += ckpt;
                    let cap = match self.pp_spec(role).layout_stages(target.layout).and_then(|w| w.get(s)) {
                        Some(WeightLoad::Flow { cap_bytes_per_s, .. }) => *cap_bytes_per_s,
                        _ => None,
                    };
                    load.legs.push(SsLeg { bytes: ckpt, src: IlEndpoint::External(WEIGHT_SOURCE.into()), cap, kv: false });
                }
                load.checkpoint_frac = if st[s].weight_bytes > 0 {
                    ckpt as f64 / st[s].weight_bytes as f64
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
            let mut per: BTreeMap<(usize, usize), u64> = BTreeMap::new();
            for c in txn.contexts.iter().filter(|c| c.target == t) {
                let Ok(legs) = inference_lab::kv_cache::graph::layer_leg_plan(&from, &to, c.bytes) else { continue };
                for (i, j, _, b) in legs {
                    if members[i] == target.devices[j] {
                        stats.kv_retained_bytes += b;
                    } else {
                        *per.entry((j, self.insts[&members[i]].node.unwrap())).or_default() += b;
                    }
                }
            }
            for ((j, node), bytes) in per {
                stats.kv_wire_bytes += bytes;
                out.entry(PpMemberKey { execution: key, slot: j })
                    .or_insert_with(SsLoad::default)
                    .legs
                    .push(SsLeg { bytes, src: IlEndpoint::Node(node), cap: spec.flow_cap_bytes_per_s, kv: true });
            }
        }
        let s = self.ss_stats(role);
        s.weight_retained_bytes += stats.weight_retained_bytes;
        s.weight_peer_bytes += stats.weight_peer_bytes;
        s.weight_checkpoint_bytes += stats.weight_checkpoint_bytes;
        s.kv_retained_bytes += stats.kv_retained_bytes;
        s.kv_wire_bytes += stats.kv_wire_bytes;
        out
    }

    /// The load plan of a re-shard target member, if `key` is one.
    pub(in crate::driver) fn pp_txn_load_plan(
        &mut self,
        key: PpMemberKey,
        instance: InstanceId,
    ) -> Result<Option<LoadPlan>, String> {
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
        let stages: Vec<LoadStage> = load
            .legs
            .into_iter()
            .filter(|l| l.bytes > 0)
            .map(|l| LoadStage { bytes: l.bytes, src: l.src, dst: IlEndpoint::Node(node), cap_bytes_per_s: l.cap, kv: l.kv })
            .collect();
        Ok(Some(LoadPlan {
            readiness: LoadReadiness {
                pp: Some(key),
                required_stages: (0..stages.len()).collect(),
                replicas: vec![key.execution.replica],
                deser_s: deser * load.checkpoint_frac,
            },
            stages,
        }))
    }

    /// Publish once every target is ready: one activation step, one epoch advance, contexts
    /// land, then ready callbacks. Returns whether it published.
    pub(in crate::driver) fn pp_txn_publish(&mut self) -> Result<bool, String> {
        let Some(txn) = self.pp.txn.as_ref().filter(|t| t.staging && !t.abort) else { return Ok(false) };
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
                    self.ss_stats(role).kv_migrated_requests += 1;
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
    /// `degraded_s`: role time with fewer than the planned number of replicas serving at the
    /// planned width. `idle_billed_instance_s`: running instance-seconds of the role not attached
    /// to any replica execution (standbys booting or waiting, devices a re-shard left unused).
    pub(in crate::driver) fn ss_summary(&self, role: Role, init_s: f64, planned_width: usize) -> serde_json::Value {
        let (t0, t1) = (self.p.t_warm, self.p.t_end);
        let clip = |a: f64, b: f64| (b.min(t1) - a.max(t0)).max(0.0);
        let events: Vec<_> = self.pp.events.iter().filter(|e| e.role == role).collect();
        let planned = events.iter().filter(|e| e.transition == "planned").count();
        let mut state: BTreeMap<ReplicaId, (ReplicaState, usize)> = BTreeMap::new();
        let mut members: BTreeMap<ReplicaId, usize> = BTreeMap::new();
        let (mut degraded, mut member_s) = (0.0, 0.0);
        let mut i = 0;
        while i < events.len() {
            let t = events[i].time;
            while i < events.len() && events[i].time == t {
                let e = events[i];
                state.insert(e.key.replica, (e.state, e.width));
                members.insert(e.key.replica, e.members.len());
                i += 1;
            }
            let next = events.get(i).map_or(t1, |e| e.time);
            let full = state
                .values()
                .filter(|(s, w)| *s == ReplicaState::Serving && *w == planned_width)
                .count();
            if full < planned {
                degraded += clip(t, next);
            }
            member_s += clip(t, next) * members.values().sum::<usize>() as f64;
        }
        let running_s: f64 = self
            .insts
            .values()
            .filter(|x| x.role == role)
            .filter_map(|x| x.running_s.map(|a| clip(a, x.end.map_or(t1, |e| e.0))))
            .sum();
        let stats = self.pp.ss.get(&role).cloned().unwrap_or_default();
        let mut v = serde_json::to_value(&stats).expect("SsStats serializes");
        v["degraded_s"] = json!(degraded);
        v["idle_billed_instance_s"] = json!((running_s - member_s).max(0.0));
        v["init_s"] = json!(init_s);
        v["cutover"] = json!("serialized");
        v
    }
}

fn layer_counts(stages: &[PpStageInfo]) -> Vec<u32> {
    stages.iter().map(|s| s.layers).collect()
}
