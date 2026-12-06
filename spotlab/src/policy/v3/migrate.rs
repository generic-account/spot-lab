//! Decode migration on the replica-keyed contract (docs/design/migration.md §4): `migrate_all`
//! (§4.2) and the context-reading pieces it shares with [`super::hybrid`].
//!
//! * [`MigrateAll`]: at a member notice of a serving replica, every running decode request of
//!   that replica's workers is migrated in value-density order (λ = ∞: recompute GPU-seconds
//!   avoided per byte), pruned with the §4.3 deadline schedule; pruned requests, and those no
//!   destination can hold, take the §4.4 drain / replay rule with `p_finish`. Prefill-phase and
//!   KV-less requests take the §4.3 rule of [`settle_unstarted`].
//! * A packed instance hosts k width-1 replicas and gets k notices: each migrates its own
//!   replica's requests. Their copies leave through one NIC, so the k schedules form one serial
//!   schedule on it (review M5): each replica's schedule ends where the previous one's began.
//! * A wide replica is planned at its first member notice; later member notices of the same
//!   execution change nothing (its requests are already decided).
//! * Destinations (§4.5) are the workers of serving, non-draining replicas of the same role with
//!   no member under notice ([`healthy_workers`]).
//! * The noticed replica is repaired in place through the shared [`Repair`] (`replace_at`);
//!   requests lost with it are resubmitted.
//!
//! The pure pieces (output survival, value density, the deadline schedule, `P_inplace`) are the
//! legacy ones in [`crate::policy::migrate`] and [`crate::policy::hybrid`]; only the pieces that
//! read the context are re-implemented here. Only observable information is used: never target
//! output lengths.

use std::collections::{BTreeMap, BTreeSet};

use super::api::{
    AbortReason, Ctx, ExecutionKey, InstanceId, MigrationKind, MigrationReport, Phase,
    RecoveryPolicy, ReplicaLost, ReplicaState, ReplicaView, RequestId, Role, RunningView, Time,
    WorkerRef,
};
use super::repair::{available, resubmit_lost, victims, Repair};
use crate::policy::hybrid::p_inplace_of;
use crate::policy::migrate::{
    prune_to_deadline_after, Candidate, MigrateParams, OutputSurvival, PolicyInputs,
    ITL_FALLBACK_S,
};
use crate::policy::ReplaceAt;

/// Requests a policy gave a final decision on a noticed execution: a request that moves to
/// another replica and is noticed there again is decided afresh (review M6).
pub(crate) type Settled = BTreeSet<(ExecutionKey, RequestId)>;

/// `key` is its replica's current execution and serves.
pub(crate) fn execution_serving(ctx: &dyn Ctx, key: ExecutionKey) -> bool {
    ctx.replica(key.replica)
        .is_some_and(|v| v.key == key && v.state == ReplicaState::Serving)
}

/// Serving, non-draining replicas of `role` whose members are all alive and none under notice.
pub(crate) fn healthy_replicas(ctx: &dyn Ctx, role: Role) -> Vec<ReplicaView> {
    ctx.role_replicas(role)
        .into_iter()
        .filter(|v| {
            v.state == ReplicaState::Serving
                && v.draining_since.is_none()
                && !v.members.is_empty()
                && v.members.iter().all(|m| available(ctx, m.instance))
        })
        .collect()
}

/// The workers of [`healthy_replicas`]: where a migration or a hand-off may go.
pub(crate) fn healthy_workers(ctx: &dyn Ctx, role: Role) -> Vec<WorkerRef> {
    healthy_replicas(ctx, role)
        .iter()
        .flat_map(|v| ctx.workers(v.key.replica))
        .collect()
}

/// Running decode requests of `src` not already migrating, in descending value density (ties:
/// request id).
pub(crate) fn candidates(ctx: &dyn Ctx, src: WorkerRef) -> Vec<Candidate> {
    let mut out: Vec<Candidate> = ctx
        .worker_requests(src)
        .into_iter()
        .filter(|r| r.phase == Phase::Decode && !r.migrating)
        .filter_map(|r| {
            let bytes = ctx.migration_bytes(&r.id)?;
            let need_blocks = ctx.migration_blocks(&r.id)?;
            let value_s = ctx
                .prefill_estimate_s(r.context_tokens, src)
                .unwrap_or(f64::from(r.context_tokens));
            Some(Candidate { id: r.id, src, context_tokens: r.context_tokens, bytes, need_blocks, value_s })
        })
        .collect();
    sort_by_density(&mut out);
    out
}

pub(crate) fn sort_by_density(cands: &mut [Candidate]) {
    cands.sort_by(|a, b| b.density().total_cmp(&a.density()).then_with(|| a.id.cmp(&b.id)));
}

/// The policy's own bytes towards each destination worker's rx link (§4: the flow model cannot
/// see migrations not yet started). Every worker on an instance shares its NIC, so each is
/// charged the bytes in flight towards any worker of that instance (the most loaded one, for a
/// worker of a replica spanning several instances).
pub(crate) fn link_queued(
    ctx: &dyn Ctx,
    role: Role,
    inflight: &BTreeMap<WorkerRef, u64>,
) -> BTreeMap<WorkerRef, u64> {
    let mut out = BTreeMap::new();
    if inflight.values().all(|&b| b == 0) {
        return out;
    }
    let mut on: BTreeMap<InstanceId, BTreeSet<WorkerRef>> = BTreeMap::new();
    for v in ctx.role_replicas(role) {
        if v.state != ReplicaState::Serving {
            continue;
        }
        let ws = ctx.workers(v.key.replica);
        for m in &v.members {
            on.entry(m.instance).or_default().extend(ws.iter().copied());
        }
    }
    for ws in on.values() {
        let sum: u64 = ws.iter().map(|w| inflight.get(w).copied().unwrap_or(0)).sum();
        if sum > 0 {
            for w in ws {
                let e = out.entry(*w).or_insert(0);
                *e = (*e).max(sum);
            }
        }
    }
    out
}

/// §4.3 (P/D): estimated hand-off of a `prompt`-token sequence from prefill worker `src` to the
/// fastest healthy decode worker, priced as a hand-off flow. `+∞` when no decode worker can
/// take it now; 0 only without a byte count.
pub(crate) fn handoff_estimate_s(ctx: &dyn Ctx, src: WorkerRef, prompt: u32) -> f64 {
    let Some(bytes) = ctx.kv_bytes_for_tokens(src, prompt) else {
        return 0.0;
    };
    healthy_workers(ctx, Role::Decode)
        .into_iter()
        .filter_map(|d| ctx.handoff_estimate_s(bytes, src, d))
        .fold(f64::INFINITY, f64::min)
}

/// §4.3 for the non-decode requests of source `src` of noticed execution `key` (role `role`):
/// a prefill-phase request finishes if its prefill estimate, plus on a P/D prefill replica its
/// hand-off to the fastest healthy decode worker, ends by `deadline − safety_s`; else it is
/// evicted now. A KV-less waiting request is evicted now. `settled` records each decision.
#[allow(clippy::too_many_arguments)]
pub(crate) fn settle_unstarted(
    ctx: &mut dyn Ctx,
    key: ExecutionKey,
    src: WorkerRef,
    role: Role,
    held: &[RunningView],
    deadline: Time,
    safety_s: f64,
    settled: &mut Settled,
) {
    let now = ctx.now();
    for r in held {
        match r.phase {
            Phase::Decode => {}
            Phase::WaitingNoKv => {
                if settled.insert((key, r.id.clone())) {
                    ctx.evict(&r.id);
                }
            }
            Phase::Prefill => {
                // A retry re-prefills its prompt and the output it already committed.
                let prompt = ctx
                    .request_progress(&r.id)
                    .map_or(r.context_tokens, |p| p.input_tokens + p.committed_output_tokens);
                let left = prompt.saturating_sub(r.context_tokens);
                let handoff = if role == Role::Prefill { handoff_estimate_s(&*ctx, src, prompt) } else { 0.0 };
                let done = now + ctx.prefill_estimate_s(left, src).unwrap_or(0.0) + handoff;
                if done > deadline - safety_s && settled.insert((key, r.id.clone())) {
                    ctx.evict(&r.id);
                }
            }
        }
    }
}

/// §4.5: the healthy worker of `role` minimizing `est(queued + bytes, dst)` (`None` =
/// unreachable) among those whose free blocks cover `need_blocks` and that have a free sequence
/// slot. Ties: fewest running, then worker id.
pub(crate) fn pick_destination_by(
    ctx: &dyn Ctx,
    src: WorkerRef,
    role: Role,
    bytes: u64,
    need_blocks: u64,
    queued: &BTreeMap<WorkerRef, u64>,
    est: &dyn Fn(u64, WorkerRef) -> Option<f64>,
) -> Option<WorkerRef> {
    let mut best: Option<(f64, usize, WorkerRef)> = None;
    for d in healthy_workers(ctx, role) {
        if d == src
            || ctx.worker_free_blocks(d).is_none_or(|f| f < need_blocks)
            || ctx.worker_free_seq_slots(d).is_none_or(|s| s == 0)
        {
            continue;
        }
        let total = queued.get(&d).copied().unwrap_or(0) + bytes;
        let e = est(total, d).unwrap_or(f64::INFINITY);
        let running = ctx.worker_requests(d).iter().filter(|r| r.phase != Phase::WaitingNoKv).count();
        let key = (e, running, d);
        if best.is_none_or(|b| key.0.total_cmp(&b.0).then(key.1.cmp(&b.1)).then(key.2.cmp(&b.2)).is_lt()) {
            best = Some(key);
        }
    }
    best.map(|b| b.2)
}

/// [`pick_destination_by`] priced by [`Ctx::migration_estimate_s`].
pub(crate) fn pick_destination(
    ctx: &dyn Ctx,
    src: WorkerRef,
    role: Role,
    bytes: u64,
    need_blocks: u64,
    queued: &BTreeMap<WorkerRef, u64>,
) -> Option<WorkerRef> {
    let est = |b: u64, d: WorkerRef| ctx.migration_estimate_s(b, src, d);
    pick_destination_by(ctx, src, role, bytes, need_blocks, queued, &est)
}

/// Seconds per committed output token on `w`: one decode pass over the expected tokens a pass
/// commits (> 1 under speculation; review M3).
pub(crate) fn token_interval_s(ctx: &dyn Ctx, w: WorkerRef) -> f64 {
    let step = ctx.decode_step_estimate_s(w).unwrap_or(ITL_FALLBACK_S);
    step / ctx.expected_commits_per_pass(w).unwrap_or(1.0).max(1.0)
}

/// §4.4 fallback for a request not migrated: finish in place (drain) when
/// `P_inplace = 1 − S(⌊D/itl⌋)` exceeds `p_finish`, else replay now (evict; the default
/// `on_request_failed` resubmits it elsewhere).
#[allow(clippy::too_many_arguments)]
pub(crate) fn drain_or_replay(
    ctx: &mut dyn Ctx,
    survival: &OutputSurvival,
    req: &RequestId,
    max_output: u32,
    itl: f64,
    deadline: Time,
    p_finish: f64,
) {
    let committed = ctx.request_progress(req).map_or(0, |p| p.committed_output_tokens);
    let d = deadline - ctx.now();
    if p_inplace_of(survival, committed, max_output, itl, d) <= p_finish {
        ctx.evict(req);
    }
}

/// A request `migrate_all` migrated, for re-decisions on migration aborts.
#[derive(Clone, Debug)]
struct Placed {
    src: WorkerRef,
    key: ExecutionKey,
    deadline: Time,
    max_output: u32,
}

/// The serial copy schedule on a noticed instance's NIC so far: built at `at` for `deadline`,
/// its earliest start is `end` (the next replica's schedule ends there).
#[derive(Clone, Copy, Debug)]
struct NicChain {
    at: Time,
    deadline: Time,
    end: Time,
}

/// `migrate_all` (§4.2).
pub struct MigrateAll {
    p: MigrateParams,
    survival: OutputSurvival,
    r: Repair,
    /// Migrations issued, by request.
    placed: BTreeMap<RequestId, Placed>,
    /// Requests already given the fallback rule, per noticed execution.
    settled: Settled,
    /// Executions already planned at a member notice.
    noticed: BTreeSet<ExecutionKey>,
    nic: BTreeMap<InstanceId, NicChain>,
}

impl MigrateAll {
    pub fn new(params: MigrateParams, replace_at: ReplaceAt, inputs: &PolicyInputs) -> Self {
        MigrateAll {
            p: params,
            survival: inputs.output_survival.clone(),
            r: Repair::new(replace_at),
            placed: BTreeMap::new(),
            settled: BTreeSet::new(),
            noticed: BTreeSet::new(),
            nic: BTreeMap::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fallback(&mut self, ctx: &mut dyn Ctx, key: ExecutionKey, req: &RequestId, max_out: u32, itl: f64, dl: Time) {
        if self.settled.insert((key, req.clone())) {
            drain_or_replay(ctx, &self.survival, req, max_out, itl, dl, self.p.p_finish);
        }
    }

    /// Mode-aware copy estimate: setup plus the flow estimate towards `probe` (0 without one).
    fn estimate(&self, ctx: &dyn Ctx, src: WorkerRef, probe: Option<WorkerRef>, bytes: u64) -> f64 {
        let flow = probe.and_then(|d| ctx.migration_estimate_s(bytes, src, d)).unwrap_or(0.0);
        self.p.migration_setup_s + flow
    }

    fn plan(&mut self, ctx: &mut dyn Ctx, key: ExecutionKey, inst: InstanceId, deadline: Time) {
        let Some(view) = ctx.replica(key.replica) else { return };
        let role = view.role;
        let now = ctx.now();
        let mut queued: BTreeMap<WorkerRef, u64> = BTreeMap::new();
        let mut itl: BTreeMap<WorkerRef, f64> = BTreeMap::new();
        let mut probe: BTreeMap<WorkerRef, Option<WorkerRef>> = BTreeMap::new();
        let mut max_out: BTreeMap<RequestId, u32> = BTreeMap::new();
        let mut cands: Vec<Candidate> = Vec::new();
        for src in ctx.workers(key.replica) {
            itl.insert(src, token_interval_s(&*ctx, src));
            let held = ctx.worker_requests(src);
            max_out.extend(held.iter().map(|r| (r.id.clone(), r.max_output_tokens)));
            settle_unstarted(ctx, key, src, role, &held, deadline, self.p.safety_s, &mut self.settled);
            cands.extend(candidates(&*ctx, src));
            probe.insert(src, pick_destination(&*ctx, src, role, 0, 0, &queued));
        }
        // Review M5: the copies of every replica on the noticed instance share its NIC, so they
        // form one serial schedule: this replica's ends where the earlier replicas' began.
        sort_by_density(&mut cands);
        let end = match self.nic.get(&inst) {
            Some(c) if c.at == now && c.deadline == deadline => c.end,
            _ => deadline,
        };
        let itl_of = |c: &Candidate| itl.get(&c.src).copied().unwrap_or(ITL_FALLBACK_S);
        let est = |c: &Candidate, b: u64| self.estimate(&*ctx, c.src, probe.get(&c.src).copied().flatten(), b);
        let (kept, pruned, starts) = prune_to_deadline_after(cands, now, now, end, self.p.safety_s, &itl_of, &est);
        let end = starts.first().map_or(end, |s| s + self.p.safety_s);
        self.nic.insert(inst, NicChain { at: now, deadline, end });
        let mut leftover = pruned;
        for c in kept {
            match pick_destination(&*ctx, c.src, role, c.bytes, c.need_blocks, &queued) {
                Some(d) => {
                    *queued.entry(d).or_default() += c.bytes;
                    ctx.migrate(&c.id, d);
                    let max_output = max_out.get(&c.id).copied().unwrap_or(u32::MAX);
                    self.placed.insert(c.id.clone(), Placed { src: c.src, key, deadline, max_output });
                }
                None => leftover.push(c),
            }
        }
        for c in leftover {
            let m = max_out.get(&c.id).copied().unwrap_or(u32::MAX);
            let i = itl.get(&c.src).copied().unwrap_or(ITL_FALLBACK_S);
            self.fallback(ctx, key, &c.id, m, i, deadline);
        }
    }
}

impl RecoveryPolicy for MigrateAll {
    fn name(&self) -> &'static str {
        "migrate_all"
    }

    fn on_member_notice(&mut self, ctx: &mut dyn Ctx, execution: Option<ExecutionKey>, inst: InstanceId, deadline: Time) {
        // Plan the replacement first: the plan names the execution that is still serving.
        self.r.on_member_notice(ctx, execution, inst);
        let Some(key) = execution else { return };
        if execution_serving(&*ctx, key) && self.noticed.insert(key) {
            self.plan(ctx, key, inst, deadline);
        }
    }

    fn on_migration(&mut self, ctx: &mut dyn Ctx, ev: &MigrationReport) {
        let MigrationKind::Aborted { reason, .. } = ev.kind else {
            if matches!(ev.kind, MigrationKind::Completed { .. }) {
                self.placed.remove(&ev.req);
            }
            return;
        };
        let Some(p) = self.placed.remove(&ev.req) else { return };
        let src_noticed = self.noticed.contains(&p.key) && execution_serving(&*ctx, p.key);
        let in_engine = ctx
            .request_progress(&ev.req)
            .is_some_and(|q| q.instance.is_some() && !q.buffered_failed);
        if !src_noticed || !in_engine {
            return;
        }
        match reason {
            // Holds no KV now: cheap recompute elsewhere.
            AbortReason::Preempted => {
                if self.settled.insert((p.key, ev.req.clone())) {
                    ctx.evict(&ev.req);
                }
            }
            AbortReason::NoCapacity | AbortReason::Precondition | AbortReason::DestKilled => {
                let itl = token_interval_s(&*ctx, p.src);
                self.fallback(ctx, p.key, &ev.req, p.max_output, itl, p.deadline);
            }
            _ => {}
        }
    }

    fn on_replica_lost(&mut self, ctx: &mut dyn Ctx, lost: &ReplicaLost) {
        resubmit_lost(ctx, lost);
        self.r.on_replica_lost(ctx, lost);
        // Decisions about the lost execution are moot (its later reports find it gone).
        if let Some(f) = lost.failed_execution {
            self.noticed.remove(&f);
            self.settled.retain(|(k, _)| *k != f);
            self.placed.retain(|_, p| p.key != f);
        }
        for v in victims(lost) {
            self.nic.remove(&v);
        }
    }

    fn on_replica_ready(&mut self, _ctx: &mut dyn Ctx, execution: Option<ExecutionKey>, _standby: Option<InstanceId>) {
        if let Some(key) = execution {
            self.r.on_replica_ready(key);
        }
    }

    fn on_replica_drained(&mut self, ctx: &mut dyn Ctx, execution: ExecutionKey) {
        self.r.on_replica_drained(ctx, execution);
    }

    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        self.r.on_timer(ctx, tag);
    }
}
