//! The driver's [`Ctx`] (schemas §7): reads reflect state at callback entry; actions are queued
//! and applied in issue order after the callback returns. Launch ids and slots are allocated
//! immediately (so a second launch in the same callback gets the next slot), but the instance
//! only exists once the actions are applied.

use std::collections::{BTreeMap, BTreeSet};

use inference_lab::kv_cache::Endpoint as IlEndpoint;
use inference_lab::simulation::WorkerId;
use serde_json::json;
use spotlab_core::{
    Endpoint, InstanceId, InstanceView, KeyNs, LaunchDecision, LaunchKey, LaunchOutcome,
    LaunchPurpose, LaunchRequest, Market, MigrationId, Phase, PolicyNote, PoolKey, RequestId, RequestProgress, Role, RunningView, Time, UnavailReason, WorkerRef,
};
use spotlab_core::legacy::{Ctx, ReplicaView};

use spotlab_core::{
    PpActionError, PpActionId, PpPlan, PpReplicaView, PpStandbyAssignment,
    ReplicaId, ReplicaTarget, RoleEpoch,
};

use super::buffer::Status;
use super::Driver;

/// A launch approved by the availability model.
#[derive(Clone, Debug)]
pub struct LaunchAction {
    pub id: InstanceId,
    pub pool: PoolKey,
    pub key_ns: KeyNs,
    pub slot: u32,
    pub role: Role,
    pub market: Market,
    pub standby: bool,
    pub weights_resident: bool,
    /// `None` = now; `Some(t)` = scheduled.
    pub at: Option<Time>,
    /// `LaunchRequest.purpose` (instrumentation; availability.md §3.5.3).
    pub purpose: LaunchPurpose,
}

/// A deferred policy action.
#[derive(Clone, Debug)]
pub enum Action {
    Drain(InstanceId),
    KillWorkers(InstanceId),
    Terminate(InstanceId),
    Launch(LaunchAction),
    ReconfigurePp(PpActionId, PpPlan),
    AssignPpStandby(PpActionId, PpStandbyAssignment),
    Promote(InstanceId),
    /// Buffer indices.
    Resubmit(Vec<usize>, Time),
    Drop(Vec<usize>),
    Timer(Time, u64),
    /// IL patch 8: `begin_migration` of `req` to `dst` as `id`.
    Migrate {
        id: MigrationId,
        req: RequestId,
        dst: WorkerRef,
    },
    CancelMigration(MigrationId),
    Evict(RequestId),
    /// A typed OPF note (availability.md §3.5.3): an `opf_note` row when applied (with
    /// `[outputs] policy_notes`); never a `policy_action` row.
    Note(PolicyNote),
}

/// The context handed to a policy callback.
pub struct DriverCtx<'a> {
    d: &'a mut Driver,
    actions: Vec<Action>,
    errors: Vec<String>,
    /// Failed requests already resubmitted or dropped in this callback.
    claimed: BTreeSet<usize>,
    /// Per-worker `(queued, running, kv_used_frac)` at callback entry.
    load: BTreeMap<u32, (u32, u32, f64)>,
    subject: Option<InstanceId>,
    /// KV blocks `migrate` calls of this callback reserve, per destination worker.
    ledger: BTreeMap<u32, u64>,
    /// Sequence slots `migrate` calls of this callback take, per destination worker.
    seq_ledger: BTreeMap<u32, u32>,
    /// The policy is an oracle (`oracle_*`, arch §5): only then may it read target lengths.
    oracle: bool,
}

/// `RunningView::max_output_tokens` as a client sees it (review C1): vLLM's default `max_tokens`
/// = `max_model_len − prompt`, never the workload's target length (IL's `max_output_tokens`
/// equals the target). Without a `max_model_len`, or once the sequence is at or past it
/// (long-context extrapolation: the cap demonstrably does not bind), no cap: `u32::MAX`.
/// `(start, seconds)` of a projected migration copy: it starts when it first moves bytes; its
/// seconds run from then to its end, less the setup latency still unpaid then (the policy adds
/// its own `migration_setup_s`). `(∞, ∞)` when it never starts, `(start, ∞)` when it never ends
/// (never NaN).
pub fn admitted_projection(a: inference_lab::kv_cache::Admitted, setup_s: f64) -> (Time, f64) {
    if !a.flowing.is_finite() {
        return (f64::INFINITY, f64::INFINITY);
    }
    if !a.end.is_finite() {
        return (a.flowing, f64::INFINITY);
    }
    let unpaid = setup_s.max(0.0).min(a.latency_left.max(0.0));
    (a.flowing, (a.end - a.flowing - unpaid).max(0.0))
}

pub fn visible_max_output(max_model_len: Option<u32>, prompt: u32, generated: u32) -> u32 {
    match max_model_len {
        Some(m) if u64::from(prompt) + u64::from(generated) < u64::from(m) => m - prompt,
        _ => u32::MAX,
    }
}

impl<'a> DriverCtx<'a> {
    /// Resolve a policy endpoint using the legacy GPU view of an instance. Same-node
    /// copies and hardware with per-GPU network links depend on that view.
    fn resolve_flow_endpoint(&self, endpoint: &Endpoint) -> Option<IlEndpoint> {
        match endpoint {
            Endpoint::Instance(id) => {
                let inst = self.d.insts.get(id).filter(|i| i.alive())?;
                if self.d.is_pp_instance(*id) {
                    return inst.node.map(IlEndpoint::Node);
                }
                self.d.instance_workers(*id)
                    .next()
                    .map(|w| IlEndpoint::Gpu(w.0 as usize))
            }
            Endpoint::External(name) => Some(IlEndpoint::External(name.clone())),
            Endpoint::Worker(w) => self.d
                .engine
                .worker_state(WorkerId(w.0))
                .map(|_| IlEndpoint::Gpu(w.0 as usize)),
        }
    }

    pub fn new(d: &'a mut Driver, subject: Option<InstanceId>) -> Self {
        let mut load = BTreeMap::new();
        for pool in d.engine.hbm_pool_stats() {
            for w in pool.workers {
                let frac = w.active_or_reserved_bytes as f64 / w.capacity_bytes.max(1) as f64;
                load.insert(w.worker, (w.waiting as u32, w.running as u32, frac));
            }
        }
        DriverCtx {
            d,
            actions: Vec::new(),
            errors: Vec::new(),
            claimed: BTreeSet::new(),
            load,
            subject,
            ledger: BTreeMap::new(),
            seq_ledger: BTreeMap::new(),
            oracle: false,
        }
    }

    /// Grants oracle access ([`Ctx::oracle_target_output_tokens`]) for an `oracle_*` policy.
    pub fn with_oracle(mut self, oracle: bool) -> Self {
        self.oracle = oracle;
        self
    }

    /// The queued actions and any contract violations.
    pub fn finish(self) -> (Vec<Action>, Vec<String>) {
        (self.actions, self.errors)
    }

    fn view(&self, id: InstanceId) -> Option<InstanceView> {
        let i = self.d.insts.get(&id)?;
        let (mut q, mut r, mut kv, mut n) = (0, 0, 0.0, 0);
        for w in self.d.instance_workers(id) {
            if let Some(&(wq, wr, wk)) = self.load.get(&w.0) {
                q += wq;
                r += wr;
                kv += wk;
                n += 1;
            }
        }
        Some(InstanceView {
            id,
            slot: i.slot_view(self.d.now),
            market: i.phys.market,
            state: i.state,
            notice_deadline: i.noticed.map(|n| n.1),
            standby: i.standby,
            weights_resident: i.phys.weights_resident,
            queued: q,
            running: r,
            kv_used_frac: if n > 0 { kv / n as f64 } else { 0.0 },
            launched_s: i.launched_s,
            draining_since: i.draining_since,
        })
    }

    fn held_failed(&mut self, reqs: &[RequestId], what: &str) -> Option<Vec<usize>> {
        let mut out = Vec::with_capacity(reqs.len());
        for r in reqs {
            match self.d.buf.index.get(r) {
                Some(&i)
                    if self.d.buf.reqs[i].status == Status::HeldFailed
                        && self.claimed.insert(i) =>
                {
                    out.push(i)
                }
                _ => {
                    self.errors
                        .push(format!("{what}({r}): not held failed in the buffer"));
                    return None;
                }
            }
        }
        Some(out)
    }

    fn check_instance(&mut self, id: InstanceId, what: &str) -> bool {
        if self.d.insts.get(&id).is_some_and(|i| i.alive()) {
            true
        } else {
            self.errors.push(format!("{what}({id}): no live instance"));
            false
        }
    }
}

impl DriverCtx<'_> {
    pub(super) fn reserve_launch(&mut self, r: LaunchRequest) -> LaunchOutcome {
        let now = self.d.now;
        let Some(spec) = self.d.p.roles.iter().find(|s| s.role == r.role).cloned() else {
            self.errors
                .push(format!("launch: role {} not in this candidate", r.role));
            return LaunchOutcome::Unavailable { until: f64::INFINITY };
        };
        if spec.instance_type != r.instance_type {
            self.errors.push(format!(
                "launch: role {} runs {}, not {} (CORE: one type per role)",
                r.role, spec.instance_type, r.instance_type
            ));
            return LaunchOutcome::Unavailable { until: f64::INFINITY };
        }
        let pool = match self.d.p.location.pool(&r.instance_type, r.market) {
            Ok(p) => p,
            Err(e) => {
                self.errors.push(format!("launch: {e}"));
                return LaunchOutcome::Unavailable { until: f64::INFINITY };
            }
        };
        let key_ns = if r.standby {
            KeyNs::Standby(r.role)
        } else {
            KeyNs::Active(r.role)
        };
        let slot = self.d.slots.lowest_free(&pool, key_ns);
        let attempt = self.d.slots.next_attempt(&pool, key_ns, slot);
        let key = LaunchKey {
            seed: self.d.p.rep_seed,
            pool: pool.clone(),
            key_ns,
            slot,
            attempt,
        };
        let live = self.d.slots.live_in_pool(&pool);
        let decision = self.d.avail.can_launch(now, &key, live);
        let at = match decision {
            LaunchDecision::Now => None,
            LaunchDecision::At(t) => Some(spotlab_core::max_time(t, now)),
            LaunchDecision::Unavailable { until, reason, window_event } => {
                // availability.md §3.4: with `unavailable.params` the policy sees the probe time
                // `now + probe_s`, never the true window end (`until_s`); else the true end.
                let retry = match self.d.p.probe_s {
                    Some(p) => {
                        let r = now + p;
                        if !(r.is_finite() && r > now) {
                            self.errors.push(format!(
                                "refusal probe now + probe_s = {r} does not advance past now {now}"
                            ));
                            return LaunchOutcome::Unavailable { until: f64::INFINITY };
                        }
                        r
                    }
                    None => until,
                };
                let reason_s = match reason {
                    UnavailReason::Window => "window",
                    UnavailReason::Cap => "cap",
                    UnavailReason::LaunchDraw => "launch_draw",
                    UnavailReason::OdInSpotWindow => "od_in_spot_window",
                };
                if reason == UnavailReason::Window {
                    self.d.window_refusals.entry(pool.clone()).or_default().push(now);
                }
                let (cause, ev) = self.d.cause_of(self.subject);
                let mut details = json!({ "pool": pool.to_string(), "slot": slot, "attempt": attempt,
                                          "until_s": until, "cause_instance": cause.map(|c| c.0) });
                // availability.md §5: the four refusal keys only with `unavailable.params` (the
                // legacy rows stay byte-identical).
                if self.d.p.avail_out.details {
                    let m = details.as_object_mut().unwrap();
                    m.insert("reason".into(), json!(reason_s));
                    m.insert("window_event_id".into(), json!(window_event.map(|e| e.0)));
                    m.insert("retry_at_s".into(), json!(retry));
                    m.insert("key_ns".into(), json!(key_ns.to_string()));
                }
                self.d.event("launch_unavailable", None, ev, details);
                return LaunchOutcome::Unavailable { until: retry };
            }
        };
        self.d.slots.take(&pool, key_ns, slot);
        let id = self.d.alloc_id();
        self.actions.push(Action::Launch(LaunchAction {
            id,
            pool,
            key_ns,
            slot,
            role: r.role,
            market: r.market,
            standby: r.standby,
            weights_resident: r.weights_resident,
            at,
            purpose: r.purpose,
        }));
        match at {
            None => LaunchOutcome::Launched(id),
            Some(t) => LaunchOutcome::Scheduled { id, at: t },
        }
    }

}

impl Ctx for DriverCtx<'_> {
    fn now(&self) -> Time {
        self.d.now
    }

    /// Live (not ended) instances, sorted by id.
    fn instances(&self) -> Vec<InstanceView> {
        self.d
            .insts
            .values()
            .filter(|i| i.alive())
            .filter_map(|i| self.view(i.id()))
            .collect()
    }

    /// Any known instance, ended ones included (state `Ended`); `None` for ids launched in this
    /// callback.
    fn instance(&self, id: InstanceId) -> Option<InstanceView> {
        self.view(id)
    }

    fn pp_replica(&self, id: ReplicaId) -> Option<PpReplicaView> {
        self.d.pp_view(id)
    }

    fn pp_role_replicas(&self, role: Role) -> Vec<PpReplicaView> {
        self.d.pp.groups.keys().filter_map(|&id| self.d.pp_view(id))
            .filter(|v| v.role == role).collect()
    }

    fn pp_role_epoch(&self, role: Role) -> Option<RoleEpoch> {
        self.d.pp.epochs.get(&role).copied()
    }

    fn pp_layouts(&self, role: Role) -> Vec<(spotlab_core::LayoutId, usize)> {
        self.d.role_spec(role).and_then(|s| s.pp.as_ref()).map_or_else(Vec::new, |pp| pp.layouts())
    }

    fn pp_layout_stages(&self, role: Role, layout: spotlab_core::LayoutId) -> Vec<spotlab_core::PpStageInfo> {
        self.d.pp_layout_stage_info(role, layout)
    }

    fn pp_resident(&self, inst: InstanceId) -> Option<(spotlab_core::LayoutId, usize)> {
        self.d.pp_resident_of(inst)
    }

    fn pp_replica_kv_bytes(&self, id: ReplicaId) -> u64 {
        self.d.pp_replica_context_bytes(id)
    }

    fn pp_transaction(&self, role: Role) -> Option<spotlab_core::PpRoleTxnId> {
        self.d.pp_txn_of(role)
    }

    fn pp_planned_placement(&self, role: Role) -> Vec<((String, spotlab_core::Market), usize)> {
        self.d.pp.warm.get(&role).map_or_else(Vec::new, |w| w.1.iter().map(|(k, &n)| (k.clone(), n)).collect())
    }

    fn reconfigure_pp(&mut self, plan: PpPlan) -> Result<PpActionId, PpActionError> {
        let key = plan.replicas.first().and_then(|plan| match plan.target {
            ReplicaTarget::Existing(key) => Some(key),
            ReplicaTarget::New => None,
        });
        let id = self.d.pp_action_id(key);
        self.actions.push(Action::ReconfigurePp(id, plan));
        Ok(id)
    }

    fn assign_pp_standby(&mut self, assignment: PpStandbyAssignment) -> Result<PpActionId, PpActionError> {
        let id = self.d.pp_action_id(Some(assignment.execution));
        self.actions.push(Action::AssignPpStandby(id, assignment));
        Ok(id)
    }

    fn request_progress(&self, r: &RequestId) -> Option<RequestProgress> {
        let q = self.d.buf.get(r)?;
        Some(RequestProgress {
            id: q.id.clone(),
            unit: q.unit.clone(),
            release_t: q.release_t,
            input_tokens: q.input_tokens,
            // Live commits (patch 11) count before completion (review M1).
            committed_output_tokens: q.delivered.max(q.committed),
            first_token_t: q.first_token_t,
            attempts: q.attempts,
            instance: if q.status == Status::InEngine {
                q.instance
            } else {
                None
            },
            buffered_failed: q.status == Status::HeldFailed,
            last_commit_t: q.last_commit_t,
        })
    }

    /// IL's estimate (patch 4 `MemoryGraph::estimate_flow`) for a new flow at the share it would
    /// get now: an instance maps to the GPU of its first live IL replica (`None` without one),
    /// an external endpoint to IL's external vertex of that name (`None` if unknown).
    fn flow_estimate_s(&self, bytes: u64, src: &Endpoint, dst: &Endpoint) -> Option<f64> {
        let (s, d) = (self.resolve_flow_endpoint(src)?, self.resolve_flow_endpoint(dst)?);
        let g = self.d.engine.memory();
        let g = g.lock().unwrap();
        g.estimate_flow(&s, &d, bytes, self.d.p.rec_flow_cap).ok()
    }

    fn migration_estimate_s(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<f64> {
        self.d.engine.worker_state(WorkerId(src.0))?;
        self.d.engine.worker_state(WorkerId(dst.0))?;
        // On the path `submit_migration` takes (node NICs, or the hand-off route with its core
        // edge), with the source's notice deadline (review M1).
        let g = self.d.engine.memory();
        let g = g.lock().unwrap();
        let (a, b) = (src.0 as usize, dst.0 as usize);
        g.estimate_migration(a, b, bytes, self.d.p.rec_flow_cap, g.worker_deadline(a))
            .ok()
    }

    fn drain(&mut self, inst: InstanceId) {
        if self.check_instance(inst, "drain") {
            self.actions.push(Action::Drain(inst));
        }
    }

    fn kill_workers(&mut self, inst: InstanceId) {
        if self.check_instance(inst, "kill_workers") {
            if self.d.wants_drained && self.d.insts[&inst].draining_since.is_some() {
                self.errors.push(format!("kill_workers({}): instance is draining or drained", inst.0));
                return;
            }
            self.actions.push(Action::KillWorkers(inst));
        }
    }

    fn terminate(&mut self, inst: InstanceId) {
        if self.check_instance(inst, "terminate") {
            self.actions.push(Action::Terminate(inst));
        }
    }

    fn launch(&mut self, r: LaunchRequest) -> LaunchOutcome {
        if self.d.pp.epochs.contains_key(&r.role) && (!r.standby || r.weights_resident) {
            self.errors.push("PP active launches require a typed slot plan and standbys must be nonresident".into());
            return LaunchOutcome::Unavailable { until: f64::INFINITY };
        }
        self.reserve_launch(r)
    }

    fn promote_standby(&mut self, inst: InstanceId) {
        if self.d.is_pp_instance(inst) {
            self.errors.push("PP standbys require a typed slot assignment".into());
            return;
        }
        if self.check_instance(inst, "promote_standby") {
            // availability.md §3.5.4: once a tracked drain has started, the instance is terminal
            // except for `terminate` (a drain buffered in this callback is caught when applied).
            if self.d.wants_drained && self.d.insts[&inst].draining_since.is_some() {
                self.errors.push(format!(
                    "promote_standby({inst}): instance is draining (a tracked drain is terminal except for terminate)"
                ));
                return;
            }
            self.actions.push(Action::Promote(inst));
        }
    }

    fn resubmit(&mut self, reqs: &[RequestId], at: Time) {
        let eligible: Vec<_> = reqs.iter().filter(|req| {
            self.d.buf.index.get(*req).is_none_or(|&i| !self.d.pp_has_hold(i) && !self.d.detect_has_hold(i))
        }).cloned().collect();
        if eligible.is_empty() && !reqs.is_empty() {
            return;
        }
        if let Some(idx) = self.held_failed(&eligible, "resubmit") {
            self.actions.push(Action::Resubmit(idx, at));
        }
    }

    fn drop_requests(&mut self, reqs: &[RequestId]) {
        if let Some(idx) = self.held_failed(reqs, "drop_requests") {
            self.actions.push(Action::Drop(idx));
        }
    }

    fn set_timer(&mut self, t: Time, tag: u64) {
        // availability.md §3.5.3 (rev. 7): NaN passed the old `t < now` check; t == now stays
        // accepted (legacy `hybrid.rs` arms `t.max(now)`).
        if !t.is_finite() || t < self.d.now {
            self.errors
                .push(format!("set_timer({t}) before now {}", self.d.now));
            return;
        }
        self.actions.push(Action::Timer(t, tag));
    }

    fn note(&mut self, n: PolicyNote) {
        self.actions.push(Action::Note(n));
    }

    fn fail(&mut self, msg: String) {
        self.errors.push(msg);
    }

    fn replicas(&self, inst: InstanceId) -> Vec<ReplicaView> {
        let Some(i) = self.d.insts.get(&inst) else {
            return Vec::new();
        };
        i.replicas
            .iter()
            .filter_map(|id| {
                let view = &self.d.replicas[id.0].view;
                if !self.d.pp.groups.contains_key(id) || view.members.iter().any(|m| m.instance == inst) {
                    Some(view.clone())
                } else {
                    self.d.pp_historical_view(*id, inst)
                }
            })
            .collect()
    }

    fn workers(&self, inst: InstanceId) -> Vec<WorkerRef> {
        if !self.d.insts.get(&inst).is_some_and(|i| i.alive()) {
            return Vec::new();
        }
        let mut out: Vec<WorkerRef> = self
            .d
            .instance_workers(inst)
            .filter(|w| self.d.engine.worker_state(*w).is_some())
            .map(|w| WorkerRef(w.0))
            .collect();
        out.sort();
        out
    }

    fn worker_requests(&self, w: WorkerRef) -> Vec<RunningView> {
        let Some(held) = self.d.engine.worker_requests(WorkerId(w.0)) else {
            return Vec::new();
        };
        let mut out: Vec<RunningView> = held
            .into_iter()
            .map(|h| {
                let q = self.d.buf.get(&RequestId(h.id.clone()));
                let phase = if h.running && !h.prefill {
                    Phase::Decode
                } else if h.running || h.holds_kv {
                    Phase::Prefill
                } else {
                    Phase::WaitingNoKv
                };
                RunningView {
                    id: RequestId(h.id),
                    context_tokens: h.context_tokens,
                    committed_output: q.map_or(0, |q| q.committed),
                    last_commit_t: q.and_then(|q| q.last_commit_t),
                    phase,
                    max_output_tokens: visible_max_output(h.max_model_len, h.prompt_tokens, h.output_tokens),
                    migrating: h.migrating,
                }
            })
            .collect();
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }

    fn worker_free_blocks(&self, w: WorkerRef) -> Option<u64> {
        let free = self.d.engine.worker_free_blocks(WorkerId(w.0))?;
        Some(free.saturating_sub(self.ledger.get(&w.0).copied().unwrap_or(0)))
    }

    fn worker_free_seq_slots(&self, w: WorkerRef) -> Option<u32> {
        let free = self.d.engine.worker_free_seq_slots(WorkerId(w.0))?;
        Some(free.saturating_sub(self.seq_ledger.get(&w.0).copied().unwrap_or(0)))
    }

    fn migration_blocks(&self, req: &RequestId) -> Option<u64> {
        self.d.engine.migration_blocks(&req.0)
    }

    fn migration_bytes(&self, req: &RequestId) -> Option<u64> {
        self.d.engine.migration_bytes(&req.0)
    }

    fn prefill_estimate_s(&self, tokens: u32, w: WorkerRef) -> Option<f64> {
        self.d.engine.prefill_estimate_s(tokens, WorkerId(w.0))
    }

    fn decode_step_estimate_s(&self, w: WorkerRef) -> Option<f64> {
        self.d.engine.decode_step_estimate_s(WorkerId(w.0))
    }

    fn expected_commits_per_pass(&self, w: WorkerRef) -> Option<f64> {
        self.d.engine.expected_commits_per_pass(WorkerId(w.0))
    }

    fn migrate(&mut self, req: &RequestId, dst: WorkerRef) -> MigrationId {
        let id = self.d.alloc_mig_id();
        let need = self.d.engine.migration_blocks(&req.0).unwrap_or(0);
        *self.ledger.entry(dst.0).or_default() += need;
        *self.seq_ledger.entry(dst.0).or_default() += 1;
        self.actions.push(Action::Migrate {
            id,
            req: req.clone(),
            dst,
        });
        id
    }

    fn cancel_migration(&mut self, id: MigrationId) {
        self.actions.push(Action::CancelMigration(id));
    }

    fn evict(&mut self, req: &RequestId) {
        self.actions.push(Action::Evict(req.clone()));
    }

    /// The workload's target output length of `req`: `oracle_*` policies only (review M2);
    /// `None` for any other.
    fn oracle_target_output_tokens(&self, req: &RequestId) -> Option<u32> {
        if !self.oracle {
            return None;
        }
        self.d.buf.get(req).map(|q| q.output_tokens)
    }

    fn migration_after_estimate_s(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<f64> {
        self.migration_after_projection(bytes, src, dst).map(|p| p.1)
    }

    /// The engine's own admission rule, projected (`Engine::project_migration`): the copy starts
    /// when its source queue gives it a slot, then shares the network with every live flow.
    /// `start` is when it first moves bytes; the seconds exclude the setup latency.
    fn migration_after_projection(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<(Time, f64)> {
        let a = self
            .d
            .engine
            .project_migration(WorkerId(src.0), WorkerId(dst.0), bytes)?;
        Some(admitted_projection(a, self.d.engine.migration_setup_s()))
    }

    fn migration_copying(&self, req: &RequestId) -> bool {
        self.d.engine.migration_copying(&req.0)
    }

    fn handoff_estimate_s(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<f64> {
        self.d.engine.worker_state(WorkerId(src.0))?;
        self.d.engine.worker_state(WorkerId(dst.0))?;
        // SPOTLAB: PP package 4. Layer-aware: a PP prefill's hand-off is its legs' last landing.
        self.d.engine.handoff_estimate_s(WorkerId(src.0), WorkerId(dst.0), bytes).ok()
    }

    fn worker_gpus(&self, w: WorkerRef) -> Option<u32> {
        self.d.engine.worker_gpus(WorkerId(w.0))
    }

    fn kv_bytes_for_tokens(&self, w: WorkerRef, tokens: u32) -> Option<u64> {
        self.d.engine.worker_transfer_bytes(WorkerId(w.0), tokens)
    }
}
