//! Decode-migration policies (docs/design/migration.md §4) and their shared pieces.
//!
//! * [`MigrateAll`] (§4.2): at a notice, migrate every running decode request of the noticed
//!   instance in value-density order (λ = ∞: recompute GPU-seconds avoided per byte), pruned with
//!   the §4.3 deadline schedule (one serial schedule over all its source workers: they share the
//!   instance NIC); pruned requests, and those no destination can hold, take the §4.4 drain /
//!   replay rule with `p_finish`.
//!
//! The pieces a later `jit_hybrid` / `admission_hybrid` / `oracle_admission` reuse are public:
//! [`OutputSurvival`] (the fitted output-length survival of [`PolicyInputs`]),
//! [`Candidate`] / [`candidates`] (value density), [`deadline_schedule`] (§4.3 start times and
//! pruning), [`pick_destination`] (§4.5), [`p_inplace`] / [`drain_or_replay`] (§4.4 fallback).
//! Only observable information is used: never target output lengths.

use std::collections::{BTreeMap, BTreeSet};

use spotlab_core::{
    AbortReason, Ctx, Endpoint, InstanceId, LifecycleState, MigrationKind, MigrationReport, Phase,
    RecoveryPolicy, RequestId, Role, Time, WorkerRef,
};

use super::{ReplaceAt, Replacer};

/// Workload-level output-length survival, fitted on the selection seeds (an empirical
/// distribution of output lengths). Never a request's own target length.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OutputSurvival {
    /// Output lengths, ascending.
    sorted: Vec<u32>,
}

impl OutputSurvival {
    pub fn from_lengths(mut lengths: Vec<u32>) -> Self {
        lengths.sort_unstable();
        OutputSurvival { sorted: lengths }
    }

    pub fn is_empty(&self) -> bool {
        self.sorted.is_empty()
    }

    pub fn len(&self) -> usize {
        self.sorted.len()
    }

    /// Lengths in the sample strictly greater than `x`.
    fn above(&self, x: u64) -> usize {
        self.sorted.len() - self.sorted.partition_point(|&l| u64::from(l) <= x)
    }

    /// `S(k) = P(L > committed + k | L > committed)`, truncated at `max_output` (a request never
    /// outlives its `max_output_tokens`). With no sample beyond `committed` the request is taken
    /// to continue (`1`), the conservative choice for finishing in place.
    pub fn conditional(&self, committed: u32, k: u64, max_output: u32) -> f64 {
        let target = u64::from(committed) + k;
        if target >= u64::from(max_output) {
            return 0.0;
        }
        let den = self.above(u64::from(committed));
        if den == 0 {
            return 1.0;
        }
        self.above(target) as f64 / den as f64
    }
}

/// What a policy constructor may read beyond its parameters (§4: workload-level fits only).
#[derive(Clone, Debug)]
pub struct PolicyInputs {
    pub output_survival: OutputSurvival,
    /// The max-gap SLO `g` (arch §7.2) `admission_hybrid` values against, s: the tightest finite
    /// `max_gap_g_s` over the run's SLO classes; `+∞` without one.
    pub max_gap_g_s: f64,
}

impl Default for PolicyInputs {
    fn default() -> Self {
        PolicyInputs {
            output_survival: OutputSurvival::default(),
            max_gap_g_s: f64::INFINITY,
        }
    }
}

/// `migrate_all` (and later migration policies) parameters; the engine-side ones
/// (`max_concurrent_migrations_per_source`, `migration_mode`, `migration_setup_s`) are applied
/// to IL by the driver and read here for the mode-aware estimates.
#[derive(Clone, Debug, PartialEq)]
pub struct MigrateParams {
    /// Heads in flight per source; `None` = unbounded.
    pub max_concurrent_migrations_per_source: Option<u32>,
    /// `"stop_and_copy"` | `"two_phase"`.
    pub migration_mode: String,
    pub migration_setup_s: f64,
    /// Margin before the deadline: one maximal pass plus estimate error, s.
    pub safety_s: f64,
    /// Finish in place when `P_inplace` exceeds this; else replay now.
    pub p_finish: f64,
    /// `jit_hybrid` / `admission_hybrid` / `oracle_admission`: periodic re-plan interval, s
    /// (`+∞` = re-plan only at the notice and on migration events).
    pub replan_s: f64,
    /// `admission_hybrid` / `oracle_admission`: λ of `value = ΔP_SLO + λ·ΔGPU_s` (0 = pure SLO,
    /// `+∞` = pure work).
    pub lambda: f64,
}

impl Default for MigrateParams {
    fn default() -> Self {
        MigrateParams {
            max_concurrent_migrations_per_source: Some(1),
            migration_mode: "stop_and_copy".into(),
            migration_setup_s: 0.005,
            safety_s: 1.0,
            p_finish: 0.5,
            replan_s: 2.0,
            lambda: 0.0,
        }
    }
}

/// A running decode request on a noticed source, with its §4.4 value at λ = ∞.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub id: RequestId,
    /// The worker it runs on.
    pub src: WorkerRef,
    pub context_tokens: u32,
    pub bytes: u64,
    pub need_blocks: u64,
    /// Recompute GPU-seconds a migration avoids (the source's prefill estimate of its context).
    pub value_s: f64,
}

impl Candidate {
    /// Value per byte.
    pub fn density(&self) -> f64 {
        self.value_s / self.bytes.max(1) as f64
    }
}

/// Running decode requests of `src` not already migrating, in descending value density (ties:
/// request id).
pub fn candidates(ctx: &dyn Ctx, src: WorkerRef) -> Vec<Candidate> {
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
            Some(Candidate {
                id: r.id,
                src,
                context_tokens: r.context_tokens,
                bytes,
                need_blocks,
                value_s,
            })
        })
        .collect();
    out.sort_by(|a, b| {
        b.density()
            .total_cmp(&a.density())
            .then_with(|| a.id.cmp(&b.id))
    });
    out
}

/// §4.3 deadline schedule of `cands` (in issue order) from one source: `end_K = deadline −
/// safety_s`, `start_k = end_k − est_k`, `end_{k−1} = start_k`, with `est_k` the transfer time
/// of the bytes at `n_k = n_now + ⌈(start_k − now)/itl⌉` (bytes scaled linearly with context;
/// one refinement of the fixed point). `est(bytes)` is the mode-aware flow estimate. Returns
/// `start_k` per candidate.
pub fn deadline_schedule(
    cands: &[Candidate],
    now: Time,
    deadline: Time,
    safety_s: f64,
    itl: f64,
    est: &dyn Fn(u64) -> f64,
) -> Vec<Time> {
    deadline_schedule_by(cands, now, deadline, safety_s, &|_| itl, &|_, b| est(b))
}

/// [`deadline_schedule`] with a per-candidate `itl` and estimate: one serial schedule of
/// candidates from several sources whose copies share a bottleneck (their instance's NIC).
pub fn deadline_schedule_by(
    cands: &[Candidate],
    now: Time,
    deadline: Time,
    safety_s: f64,
    itl_of: &dyn Fn(&Candidate) -> f64,
    est: &dyn Fn(&Candidate, u64) -> f64,
) -> Vec<Time> {
    let mut starts = vec![0.0; cands.len()];
    let mut end = deadline - safety_s;
    for (k, c) in cands.iter().enumerate().rev() {
        let itl = itl_of(c);
        let grown = |start: Time| -> u64 {
            let dn = if itl > 0.0 {
                ((start - now).max(0.0) / itl).ceil()
            } else {
                0.0
            };
            let n = f64::from(c.context_tokens.max(1));
            (c.bytes as f64 * (n + dn) / n) as u64
        };
        let first = end - est(c, grown(end));
        let start = end - est(c, grown(first));
        starts[k] = start;
        end = start;
    }
    starts
}

/// Prune `cands` (descending density) from the low-density end until the schedule's first start
/// is not in the past. Returns (kept, pruned).
pub fn prune_to_deadline(
    cands: Vec<Candidate>,
    now: Time,
    deadline: Time,
    safety_s: f64,
    itl: f64,
    est: &dyn Fn(u64) -> f64,
) -> (Vec<Candidate>, Vec<Candidate>) {
    prune_to_deadline_by(cands, now, deadline, safety_s, &|_| itl, &|_, b| est(b))
}

/// [`prune_to_deadline`] over [`deadline_schedule_by`].
pub fn prune_to_deadline_by(
    cands: Vec<Candidate>,
    now: Time,
    deadline: Time,
    safety_s: f64,
    itl_of: &dyn Fn(&Candidate) -> f64,
    est: &dyn Fn(&Candidate, u64) -> f64,
) -> (Vec<Candidate>, Vec<Candidate>) {
    let (kept, pruned, _) =
        prune_to_deadline_after(cands, now, now, deadline, safety_s, itl_of, est);
    (kept, pruned)
}

/// [`prune_to_deadline_by`] whose first start may not precede `not_before` (≥ `now`: the shared
/// NIC is busy until then with copies already frozen). Returns (kept, pruned, start per kept).
pub fn prune_to_deadline_after(
    mut cands: Vec<Candidate>,
    now: Time,
    not_before: Time,
    deadline: Time,
    safety_s: f64,
    itl_of: &dyn Fn(&Candidate) -> f64,
    est: &dyn Fn(&Candidate, u64) -> f64,
) -> (Vec<Candidate>, Vec<Candidate>, Vec<Time>) {
    let mut pruned = Vec::new();
    while !cands.is_empty() {
        let starts = deadline_schedule_by(&cands, now, deadline, safety_s, itl_of, est);
        if starts[0] >= not_before {
            return (cands, pruned, starts);
        }
        pruned.push(cands.pop().expect("non-empty"));
    }
    (cands, pruned, Vec::new())
}

/// The policy's own bytes towards each destination worker's rx link (§4: `flow_estimate_s`
/// cannot see migrations not yet started): every worker of an instance shares its node NIC, so
/// each is charged the bytes in flight towards any worker of that instance.
pub fn link_queued(
    ctx: &dyn Ctx,
    inflight: &BTreeMap<WorkerRef, u64>,
) -> BTreeMap<WorkerRef, u64> {
    let mut out = BTreeMap::new();
    if inflight.values().all(|&b| b == 0) {
        return out;
    }
    for v in ctx.instances() {
        let ws = ctx.workers(v.id);
        let sum: u64 = ws.iter().map(|w| inflight.get(w).copied().unwrap_or(0)).sum();
        if sum > 0 {
            out.extend(ws.into_iter().map(|w| (w, sum)));
        }
    }
    out
}

/// Mode-aware estimate of a `bytes` copy from `src` towards `probe` (the destination the policy
/// would pick): `migration_setup_s` plus the flow estimate (0 without a probe).
pub fn copy_estimate_s(
    ctx: &dyn Ctx,
    setup_s: f64,
    src: WorkerRef,
    probe: Option<WorkerRef>,
    bytes: u64,
) -> f64 {
    let flow = probe
        .and_then(|d| ctx.flow_estimate_s(bytes, &Endpoint::Worker(src), &Endpoint::Worker(d)))
        .unwrap_or(0.0);
    setup_s + flow
}

/// Requests a policy gave a final decision on a noticed instance, keyed by (instance, request):
/// a request that moves to another instance and is noticed there again is decided afresh
/// (review M6).
pub type Settled = BTreeSet<(InstanceId, RequestId)>;

/// §4.3 for the non-decode requests of a noticed source `src` (of instance `inst`, role `role`):
/// a prefill-phase request finishes if its prefill estimate, plus on a P/D prefill instance its
/// hand-off to the fastest live decode worker, ends by `deadline − safety_s`; else it is
/// evicted now. A KV-less waiting request is evicted now. `settled` records each request decided
/// (once per instance).
#[allow(clippy::too_many_arguments)]
pub fn settle_unstarted(
    ctx: &mut dyn Ctx,
    inst: InstanceId,
    src: WorkerRef,
    role: Role,
    held: &[spotlab_core::RunningView],
    deadline: Time,
    safety_s: f64,
    settled: &mut Settled,
) {
    let now = ctx.now();
    for r in held {
        match r.phase {
            Phase::Decode => {}
            Phase::WaitingNoKv => {
                if settled.insert((inst, r.id.clone())) {
                    ctx.evict(&r.id);
                }
            }
            Phase::Prefill => {
                // A retry re-prefills its prompt and the output it already committed.
                let prompt = ctx
                    .request_progress(&r.id)
                    .map_or(r.context_tokens, |p| p.input_tokens + p.committed_output_tokens);
                let left = prompt.saturating_sub(r.context_tokens);
                let handoff = if role == Role::Prefill {
                    handoff_estimate_s(&*ctx, src, prompt)
                } else {
                    0.0
                };
                let done = now + ctx.prefill_estimate_s(left, src).unwrap_or(0.0) + handoff;
                if done > deadline - safety_s && settled.insert((inst, r.id.clone())) {
                    ctx.evict(&r.id);
                }
            }
        }
    }
}

/// §4.3 (P/D): estimated hand-off of a `prompt`-token sequence from prefill worker `src` to the
/// fastest live, non-noticed decode worker, priced as a `handoff`-class flow
/// ([`Ctx::handoff_estimate_s`]). `+∞` when no decode worker can take it now (none live, or
/// every path starved); 0 only without a byte count.
pub fn handoff_estimate_s(ctx: &dyn Ctx, src: WorkerRef, prompt: u32) -> f64 {
    let Some(bytes) = ctx.kv_bytes_for_tokens(src, prompt) else {
        return 0.0;
    };
    let mut best = f64::INFINITY;
    for v in ctx.instances() {
        if v.slot.key_ns.role() != Role::Decode
            || v.standby
            || v.notice_deadline.is_some()
            || v.state != LifecycleState::Serving
        {
            continue;
        }
        for d in ctx.workers(v.id) {
            if let Some(e) = ctx.handoff_estimate_s(bytes, src, d) {
                best = best.min(e);
            }
        }
    }
    best
}

/// §4.5: the live, non-noticed serving worker of `role` minimizing the estimated completion of a
/// `bytes` copy from `src` (after the policy's own `queued` bytes towards it), among those whose
/// ledger-adjusted free blocks cover `need_blocks` and that have a free sequence slot under
/// `max_num_seqs`. Ties: fewest running, then worker id.
pub fn pick_destination(
    ctx: &dyn Ctx,
    src: WorkerRef,
    role: Role,
    bytes: u64,
    need_blocks: u64,
    queued: &BTreeMap<WorkerRef, u64>,
) -> Option<WorkerRef> {
    let est = |b: u64, d: WorkerRef| ctx.flow_estimate_s(b, &Endpoint::Worker(src), &Endpoint::Worker(d));
    pick_destination_by(ctx, src, role, bytes, need_blocks, queued, &est)
}

/// [`pick_destination`] with the copy estimate `est(bytes, dst)` (`None` = unreachable).
pub fn pick_destination_by(
    ctx: &dyn Ctx,
    src: WorkerRef,
    role: Role,
    bytes: u64,
    need_blocks: u64,
    queued: &BTreeMap<WorkerRef, u64>,
    est: &dyn Fn(u64, WorkerRef) -> Option<f64>,
) -> Option<WorkerRef> {
    let mut best: Option<(f64, usize, WorkerRef)> = None;
    for v in ctx.instances() {
        if v.slot.key_ns.role() != role
            || v.standby
            || v.notice_deadline.is_some()
            || v.state != LifecycleState::Serving
        {
            continue;
        }
        for d in ctx.workers(v.id) {
            if d == src
                || ctx.worker_free_blocks(d).is_none_or(|f| f < need_blocks)
                || ctx.worker_free_seq_slots(d).is_none_or(|s| s == 0)
            {
                continue;
            }
            let total = queued.get(&d).copied().unwrap_or(0) + bytes;
            let est = est(total, d).unwrap_or(f64::INFINITY);
            let running = ctx
                .worker_requests(d)
                .iter()
                .filter(|r| r.phase != Phase::WaitingNoKv)
                .count();
            let key = (est, running, d);
            if best.is_none_or(|b| {
                key.0
                    .total_cmp(&b.0)
                    .then(key.1.cmp(&b.1))
                    .then(key.2.cmp(&b.2))
                    .is_lt()
            }) {
                best = Some(key);
            }
        }
    }
    best.map(|b| b.2)
}

/// §4.4 `P_inplace = 1 − S(⌊D/itl⌋)`: the chance `req` finishes on its source by `deadline`.
pub fn p_inplace(
    ctx: &dyn Ctx,
    survival: &OutputSurvival,
    req: &RequestId,
    max_output: u32,
    itl: f64,
    deadline: Time,
) -> f64 {
    let committed = ctx
        .request_progress(req)
        .map_or(0, |p| p.committed_output_tokens);
    let d = (deadline - ctx.now()).max(0.0);
    let k = if itl > 0.0 { (d / itl).floor() as u64 } else { u64::MAX / 2 };
    1.0 - survival.conditional(committed, k, max_output)
}

/// §4.4 fallback for a request not migrated: finish in place (drain) when `P_inplace > p_finish`,
/// else replay now (evict; the default `on_failed` resubmits it elsewhere).
#[allow(clippy::too_many_arguments)]
pub fn drain_or_replay(
    ctx: &mut dyn Ctx,
    survival: &OutputSurvival,
    req: &RequestId,
    max_output: u32,
    itl: f64,
    deadline: Time,
    p_finish: f64,
) {
    if p_inplace(ctx, survival, req, max_output, itl, deadline) <= p_finish {
        ctx.evict(req);
    }
}

/// Fallback when [`Ctx::decode_step_estimate_s`] has no answer, s.
pub const ITL_FALLBACK_S: f64 = 0.05;

/// Seconds per committed output token on `w`: one decode pass over the expected tokens a pass
/// commits (> 1 under speculation; review M3). The `itl` of [`p_inplace`] and
/// [`deadline_schedule`].
pub fn token_interval_s(ctx: &dyn Ctx, w: WorkerRef) -> f64 {
    let step = ctx.decode_step_estimate_s(w).unwrap_or(ITL_FALLBACK_S);
    step / ctx.expected_commits_per_pass(w).unwrap_or(1.0).max(1.0)
}

/// A request this policy decided about, for re-decisions on migration aborts.
#[derive(Clone, Debug)]
struct Placed {
    src: WorkerRef,
    src_inst: InstanceId,
    deadline: Time,
    max_output: u32,
}

/// `migrate_all` (§4.2).
pub struct MigrateAll {
    p: MigrateParams,
    survival: OutputSurvival,
    r: Replacer,
    /// Migrations issued, by request.
    placed: BTreeMap<RequestId, Placed>,
    /// Requests already given the fallback rule, per noticed instance.
    settled: Settled,
}

impl MigrateAll {
    pub fn new(params: MigrateParams, replace_at: ReplaceAt, inputs: &PolicyInputs) -> Self {
        MigrateAll {
            p: params,
            survival: inputs.output_survival.clone(),
            r: Replacer {
                at: replace_at,
                ..Replacer::default()
            },
            placed: BTreeMap::new(),
            settled: BTreeSet::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fallback(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, req: &RequestId, max_out: u32, itl: f64, dl: Time) {
        if self.settled.insert((inst, req.clone())) {
            drain_or_replay(ctx, &self.survival, req, max_out, itl, dl, self.p.p_finish);
        }
    }

    /// Mode-aware transfer estimate of `bytes` from `src` towards a destination of `role`.
    fn estimate(&self, ctx: &dyn Ctx, src: WorkerRef, probe: Option<WorkerRef>, bytes: u64) -> f64 {
        copy_estimate_s(ctx, self.p.migration_setup_s, src, probe, bytes)
    }
}

impl RecoveryPolicy for MigrateAll {
    fn name(&self) -> &'static str {
        "migrate_all"
    }

    fn on_notice(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, deadline: Time) {
        self.r.on_notice(ctx, inst);
        let Some(v) = ctx.instance(inst) else { return };
        let role = v.slot.key_ns.role();
        let now = ctx.now();
        let mut queued: BTreeMap<WorkerRef, u64> = BTreeMap::new();
        let mut itl: BTreeMap<WorkerRef, f64> = BTreeMap::new();
        let mut probe: BTreeMap<WorkerRef, Option<WorkerRef>> = BTreeMap::new();
        let mut max_out: BTreeMap<RequestId, u32> = BTreeMap::new();
        let mut cands: Vec<Candidate> = Vec::new();
        for src in ctx.workers(inst) {
            itl.insert(src, token_interval_s(&*ctx, src));
            let held = ctx.worker_requests(src);
            max_out.extend(held.iter().map(|r| (r.id.clone(), r.max_output_tokens)));
            // Prefill-phase requests finish if they can before the deadline, else go now;
            // KV-less queued requests go now.
            settle_unstarted(ctx, inst, src, role, &held, deadline, self.p.safety_s, &mut self.settled);
            cands.extend(candidates(ctx, src));
            probe.insert(src, pick_destination(ctx, src, role, 0, 0, &queued));
        }
        // Review M5: the sources share the instance's NIC, so their copies form one serial
        // schedule on it: prune all of them together, in global value-density order (each
        // source's queue keeps its own density order).
        cands.sort_by(|a, b| {
            b.density()
                .total_cmp(&a.density())
                .then_with(|| a.id.cmp(&b.id))
        });
        let itl_of = |c: &Candidate| itl.get(&c.src).copied().unwrap_or(ITL_FALLBACK_S);
        let est = |c: &Candidate, b: u64| {
            self.estimate(&*ctx, c.src, probe.get(&c.src).copied().flatten(), b)
        };
        let (kept, pruned) =
            prune_to_deadline_by(cands, now, deadline, self.p.safety_s, &itl_of, &est);
        let mut leftover = pruned;
        for c in kept {
            match pick_destination(ctx, c.src, role, c.bytes, c.need_blocks, &queued) {
                Some(d) => {
                    *queued.entry(d).or_default() += c.bytes;
                    ctx.migrate(&c.id, d);
                    self.placed.insert(
                        c.id.clone(),
                        Placed {
                            src: c.src,
                            src_inst: inst,
                            deadline,
                            max_output: max_out.get(&c.id).copied().unwrap_or(u32::MAX),
                        },
                    );
                }
                None => leftover.push(c),
            }
        }
        for c in leftover {
            let m = max_out.get(&c.id).copied().unwrap_or(u32::MAX);
            let i = itl.get(&c.src).copied().unwrap_or(ITL_FALLBACK_S);
            self.fallback(ctx, inst, &c.id, m, i, deadline);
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
        let src_noticed = ctx
            .instance(p.src_inst)
            .is_some_and(|v| v.notice_deadline.is_some() && v.state != LifecycleState::Ended);
        let in_engine = ctx
            .request_progress(&ev.req)
            .is_some_and(|q| q.instance.is_some() && !q.buffered_failed);
        if !src_noticed || !in_engine {
            return;
        }
        match reason {
            // Holds no KV now: cheap recompute elsewhere.
            AbortReason::Preempted => {
                if self.settled.insert((p.src_inst, ev.req.clone())) {
                    ctx.evict(&ev.req);
                }
            }
            AbortReason::NoCapacity | AbortReason::Precondition | AbortReason::DestKilled => {
                let itl = token_interval_s(&*ctx, p.src);
                self.fallback(ctx, p.src_inst, &ev.req, p.max_output, itl, p.deadline);
            }
            _ => {}
        }
    }

    fn on_kill(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, _f: &[RequestId], _lz: bool) {
        self.r.on_kill(ctx, inst);
        // Decisions about the killed instance are moot (its later reports find no notice).
        self.settled.retain(|(i, _)| *i != inst);
        self.placed.retain(|_, p| p.src_inst != inst);
    }

    fn on_ready(&mut self, _ctx: &mut dyn Ctx, _inst: InstanceId) {}

    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        self.r.on_timer(ctx, tag);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn survival_is_conditional_and_truncated() {
        let s = OutputSurvival::from_lengths(vec![10, 20, 30, 40]);
        // P(L > 15 | L > 5) = 3/4.
        assert!((s.conditional(5, 10, 1000) - 0.75).abs() < 1e-12);
        // P(L > 35 | L > 25) = 1/2.
        assert!((s.conditional(25, 10, 1000) - 0.5).abs() < 1e-12);
        // Truncated at max_output.
        assert_eq!(s.conditional(5, 10, 15), 0.0);
        // Beyond the sample: taken to continue.
        assert_eq!(s.conditional(50, 1, 1000), 1.0);
    }

    fn cand(id: &str, n: u32, bytes: u64, value: f64) -> Candidate {
        Candidate {
            id: RequestId(id.into()),
            src: WorkerRef(0),
            context_tokens: n,
            bytes,
            need_blocks: 1,
            value_s: value,
        }
    }

    #[test]
    fn schedule_runs_back_from_the_deadline_and_prunes_low_density() {
        // 1 GB/s, no growth (itl = inf effectively 0 tokens).
        let est = |b: u64| b as f64 / 1e9;
        let c = vec![cand("a", 1000, 2_000_000_000, 4.0), cand("b", 1000, 3_000_000_000, 3.0)];
        let starts = deadline_schedule(&c, 0.0, 10.0, 1.0, 0.0, &est);
        assert!((starts[1] - 6.0).abs() < 1e-9);
        assert!((starts[0] - 4.0).abs() < 1e-9);
        // A 4 s window holds only `a` (2 s) after pruning `b`.
        let (kept, pruned) = prune_to_deadline(c, 0.0, 5.0, 1.0, 0.0, &est);
        assert_eq!(kept.len(), 1);
        assert_eq!(pruned[0].id.0, "b");
    }

    #[test]
    fn schedule_accounts_for_growth_while_waiting() {
        let est = |b: u64| b as f64 / 1e9;
        let c = vec![cand("a", 1000, 1_000_000_000, 1.0)];
        // Starting 9 s from now at 0.01 s/token the context grows by 900 tokens: 1.9 GB.
        let s = deadline_schedule(&c, 0.0, 10.0, 0.0, 0.01, &est);
        assert!(s[0] < 9.0 && s[0] > 7.9, "{s:?}");
    }
}
