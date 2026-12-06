//! Deadline-scheduled and SLO-valued decode-migration policies (docs/design/migration.md
//! §4.3–§4.4), sharing one executor:
//!
//! * [`HybridKind::Jit`] — `jit_hybrid` (§4.3): every running decode request of a noticed
//!   instance is planned in value-density order on one serial schedule back from
//!   `deadline − safety_s` (its sources share the instance NIC, review M5); the lowest-density
//!   requests are pruned while the first start lies in the past; each kept request is migrated
//!   *just in time*, by a timer at its `start_k`, so requests that finish meanwhile never move.
//! * [`HybridKind::Admission`] — `admission_hybrid` (§4.4): only requests whose
//!   `value = ΔP_SLO + λ·ΔGPU_s` is positive are planned, ordered by `value / bytes`.
//! * [`HybridKind::Oracle`] — `oracle_admission` (§4.4), the labeled ORACLE reference: reads each
//!   request's target output length ([`Ctx::oracle_target_output_tokens`], granted by the driver
//!   to `oracle_*` policies only) and picks the best plan of a restricted class (every subset for
//!   K ≤ 8 in value-density order, plus every order for K ≤ 5) on a deterministic surrogate model
//!   of the noticed source. A clairvoyant *surrogate* reference within that class, not a proven
//!   upper bound: analysis keeps `oracle_*` out of c_F / Pareto / regret selection.
//!
//! Re-planning (all three): at the notice, on every `on_migration` event and every `replan_s`.
//! Frozen copies are never re-planned; queued ones may be withdrawn with `cancel_migration`.
//! Requests not migrated take the §4.4 rule ([`drain_or_replay`] with `p_finish`; the oracle uses
//! the true remaining length). Destinations follow §4.5 ([`pick_destination_by`], priced by the
//! flow model's projection [`Ctx::migration_after_projection`]: wait for the node, then the copy)
//! charged on each destination rx link ([`link_queued`]) with the policy's own bytes of copies
//! issued whose flow has not started yet ([`Ctx::migration_copying`]; once it has, the flow model
//! sees it).
//!
//! The policy keeps no network model of its own (round 3): when the node is free, how long the
//! copies in flight take (per-flow caps, parallel flows, aborts, `two_phase` phase 1, transient
//! higher-priority flows) and the load they put on destination links are all read from the
//! flow model's projections.
//!
//! Readings chosen where §4.3–§4.4 leave room (the simplest consistent with the frozen design):
//!
//! 1. One serial schedule per source worker (replica) of a noticed instance, all sharing the
//!    deadline: each replica has its own engine queue (round 5; they share the node NIC through
//!    the flow model's projections). Supported with `max_concurrent_migrations_per_source = 1`
//!    only (run.v2 rejects any other value). Copy estimates are setup plus the seconds of
//!    [`Ctx::migration_after_projection`] once the copy starts, never a wait in them (review C3).
//!    Each schedule's `busy_until` is that start: the engine's admission rule (the queue's slot
//!    frees when the copy that has begun completes; then the copy first moves bytes), projected
//!    by the flow model with real bytes from the engine's clock (rounds 3–5). A copy that has
//!    begun is never re-planned. A pruned (`jit_hybrid`) or
//!    unchosen (`admission_hybrid`) request takes the §4.4 drain/replay rule with `p_finish`.
//! 2. The notice prunes against `deadline − safety_s`; issue times always use that margin. A
//!    re-plan prunes against `deadline − min(safety_s, one decode pass of the sources)`: the rest
//!    of `safety_s` absorbs the slips it is meant for (a pass per freeze, estimate error), but a
//!    copy with less than one pass of slack would freeze only to be cut at the kill (review M4).
//!    Every plan's first start may not precede `busy_until`, when the copies in flight stop
//!    slowing the next.
//! 3. `admission_hybrid`: `ΔGPU_s = (1 − P_inplace) · TP · prefill_estimate_s(context, src)`, the
//!    expected recompute GPU-seconds a migration avoids (review M5), so λ = ∞ is `migrate_all`'s
//!    value density discounted by the chance of finishing in place; at finite λ only
//!    `value > 0` is selected. Selection is made at the notice and re-checked on every re-plan
//!    (a request whose value is no longer positive falls back). `queue_wait` = `busy_until −
//!    now`. `g` = the tightest finite `max_gap_g_s` over the run's SLO classes
//!    (`PolicyInputs`). `P_inplace` uses the request's patch-11 committed count and its
//!    client-visible `max_output_tokens` (never the target length, review C1).
//! 4. `oracle_admission` evaluates each plan of its class on a deterministic surrogate of the
//!    noticed source with the true output lengths (the schedule's starts, the copy estimates of
//!    the bytes grown to each start, `itl`) — not a forked engine re-simulation, and not
//!    re-optimized on re-plans. Objective `N_SLO + λ·saved GPU-s` (λ = ∞: saved first); ties go to
//!    fewer bytes. Requests that finish in place by the deadline are left out of the search
//!    first; beyond K = 8 of the rest the lowest-density take the oracle fallback (finish in
//!    place iff the true remainder fits before the deadline, else replay now). The chosen plan
//!    is executed by the same JIT executor, in plan order.
//! 5. A migration completing onto an instance already noticed joins that instance's plan
//!    (`oracle_admission`: through its own selection, so it may stay or be replayed instead).
//! 6. Defaults: `replan_s` = 2 s, λ = 0 (pure SLO).

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use spotlab_core::{
    AbortReason, InstanceId, LifecycleState, MigrationId, MigrationKind, MigrationReport,
    Phase, RequestId, Role, RunningView, Time, WorkerRef,
};
use spotlab_core::legacy::{Ctx, RecoveryPolicy};

use super::migrate::{
    candidates, deadline_schedule_by, link_queued, pick_destination_by, prune_to_deadline_after,
    settle_unstarted, token_interval_s, Candidate, MigrateParams, OutputSurvival, PolicyInputs,
    Settled, ITL_FALLBACK_S,
};
use super::{ReplaceAt, Replacer};

/// Which of the three policies the executor runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HybridKind {
    Jit,
    Admission,
    Oracle,
}

impl HybridKind {
    pub fn name(self) -> &'static str {
        match self {
            HybridKind::Jit => "jit_hybrid",
            HybridKind::Admission => "admission_hybrid",
            HybridKind::Oracle => "oracle_admission",
        }
    }
}

/// Timer tags of this executor carry this bit (the [`Replacer`]'s retry tags count up from 0).
const TAG_BIT: u64 = 1 << 62;

/// The oracle's exhaustive class: subsets up to this many candidates ...
pub const ORACLE_MAX_K: usize = 8;
/// ... and every order of every subset up to this many.
pub const ORACLE_ALL_ORDERS_K: usize = 5;

// ---------------------------------------------------------------------------------------------
// Pure decision pieces (unit-tested directly)

/// `1 − S(⌊D/itl⌋)` from a request's own committed count (patch 11), truncated at its
/// `max_output_tokens`.
pub fn p_inplace_of(survival: &OutputSurvival, committed: u32, max_output: u32, itl: f64, d: f64) -> f64 {
    let k = if itl > 0.0 {
        (d.max(0.0) / itl).floor() as u64
    } else {
        u64::MAX / 2
    };
    1.0 - survival.conditional(committed, k, max_output)
}

/// §4.4 inputs of one candidate, all observable.
#[derive(Clone, Debug, PartialEq)]
pub struct SloInputs {
    /// `now − last_commit_t` (0 without a commit), s.
    pub since_commit_s: f64,
    /// `prefill_estimate_s(context, dst)`, s.
    pub prefill_dst_s: f64,
    /// Time before the copy can start (copies of the same NIC frozen ahead of it), s.
    pub queue_wait_s: f64,
    /// `est_r`: the copy's mode-aware transfer estimate, s.
    pub est_s: f64,
    /// Time per committed token, s.
    pub itl_s: f64,
    pub p_inplace: f64,
}

/// `ΔP_SLO = P_migrate − max(P_inplace, P_recompute)` against the max-gap SLO `g`.
pub fn delta_p_slo(x: &SloInputs, g: f64) -> f64 {
    let p_recompute = f64::from(u8::from(x.since_commit_s + x.prefill_dst_s <= g));
    let p_migrate =
        f64::from(u8::from(x.since_commit_s + x.queue_wait_s + x.est_s + x.itl_s <= g));
    p_migrate - x.p_inplace.max(p_recompute)
}

/// `ΔGPU_s` of §4.4: the expected recompute GPU-seconds a migration avoids — the recompute
/// (`value_s` wall-seconds on a `tp`-GPU replica) unless the request finishes in place.
pub fn delta_gpu_s(value_s: f64, tp: u32, p_inplace: f64) -> f64 {
    (1.0 - p_inplace).max(0.0) * f64::from(tp.max(1)) * value_s
}

/// `admission_hybrid`'s ranking of a candidate: `(selected, key)` where the key orders the
/// selected ones (descending) — `value / bytes` with `value = ΔP + λ·ΔGPU_s`; at `λ = ∞` the
/// value is pure work (`ΔGPU_s / bytes`, every candidate with work selected), at finite λ only
/// `value > 0` is selected.
pub fn admission_rank(dp: f64, gpu_s: f64, bytes: u64, lambda: f64) -> (bool, f64) {
    let b = bytes.max(1) as f64;
    if lambda.is_infinite() {
        (gpu_s > 0.0, gpu_s / b)
    } else {
        let v = dp + lambda * gpu_s;
        (v > 0.0, v / b)
    }
}

/// The oracle's plan class over `k` candidates (indices into the density order): every ordered
/// subset when `k ≤` [`ORACLE_ALL_ORDERS_K`] (326 plans at 5), else every subset in density
/// order (2^k). The empty plan comes first.
pub fn oracle_plans(k: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    if k <= ORACLE_ALL_ORDERS_K {
        fn rec(k: usize, cur: &mut Vec<usize>, used: &mut Vec<bool>, out: &mut Vec<Vec<usize>>) {
            out.push(cur.clone());
            for i in 0..k {
                if !used[i] {
                    used[i] = true;
                    cur.push(i);
                    rec(k, cur, used, out);
                    cur.pop();
                    used[i] = false;
                }
            }
        }
        rec(k, &mut Vec::new(), &mut vec![false; k], &mut out);
    } else {
        for mask in 0u32..(1u32 << k) {
            out.push((0..k).filter(|i| mask & (1 << i) != 0).collect());
        }
    }
    out
}

/// What the oracle knows about one candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct OracleCand {
    /// Output tokens still to commit (target − committed).
    pub remaining: u32,
    pub itl_s: f64,
    /// Recompute GPU-seconds a recompute costs (and a migration or in-place finish avoids).
    pub gpu_s: f64,
    /// `now − last_commit_t + prefill_estimate_s(context, dst)`: the gap of a replay now.
    pub replay_gap_s: f64,
}

impl OracleCand {
    /// When it finishes in place, left alone from `now`.
    pub fn finish(&self, now: Time) -> Time {
        now + f64::from(self.remaining) * self.itl_s
    }
}

/// One plan's outcome on the source model: (requests within the gap SLO, recompute GPU-seconds
/// avoided). `starts[j]` is the scheduled start of `plan[j]`; `est_of(i, start)` its copy
/// estimate when it starts then. A planned request that finishes before its start never moves;
/// one that moves has gap `itl + est`; an unplanned one finishes in place if it can by the
/// deadline, else is replayed now (the oracle's own fallback).
pub fn oracle_outcome(
    cands: &[OracleCand],
    plan: &[usize],
    starts: &[Time],
    est_of: &dyn Fn(usize, Time) -> f64,
    now: Time,
    deadline: Time,
    g: f64,
) -> (u32, f64) {
    let mut ok = 0u32;
    let mut saved = 0.0;
    for (i, c) in cands.iter().enumerate() {
        let finish = c.finish(now);
        if let Some(j) = plan.iter().position(|&p| p == i) {
            saved += c.gpu_s;
            if finish <= starts[j] || c.itl_s + est_of(i, starts[j]) <= g {
                ok += 1;
            }
        } else if finish <= deadline {
            saved += c.gpu_s;
            ok += 1;
        } else if c.replay_gap_s <= g {
            ok += 1;
        }
    }
    (ok, saved)
}

/// Whether outcome `a` beats `b` under λ (`ok + λ·saved`; at λ = ∞ saved first, then ok).
pub fn oracle_better(a: (u32, f64), b: (u32, f64), lambda: f64) -> bool {
    if lambda.is_infinite() {
        (a.1, a.0) > (b.1, b.0)
    } else {
        f64::from(a.0) + lambda * a.1 > f64::from(b.0) + lambda * b.1 + 1e-12
    }
}

/// Bytes of a copy of `c` started at `start`: its context grown by one token per `itl` from now
/// (linear in context), as [`deadline_schedule_by`] assumes.
fn grown_bytes(c: &Candidate, itl: f64, now: Time, start: Time) -> u64 {
    let dn = if itl > 0.0 {
        ((start - now).max(0.0) / itl).ceil()
    } else {
        0.0
    };
    let n = f64::from(c.context_tokens.max(1));
    (c.bytes as f64 * (n + dn) / n) as u64
}

/// Setup plus the estimate of a `bytes` copy from `src` to `probe` serialized after the copies
/// already leaving the node ([`Ctx::migration_after_estimate_s`]; 0 without a probe).
pub fn copy_after_estimate_s(
    ctx: &dyn Ctx,
    setup_s: f64,
    src: WorkerRef,
    probe: Option<WorkerRef>,
    bytes: u64,
) -> f64 {
    let flow = probe
        .and_then(|d| ctx.migration_after_estimate_s(bytes, src, d))
        .unwrap_or(0.0);
    setup_s + flow
}

// ---------------------------------------------------------------------------------------------
// Executor

#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    /// Planned; migrated at its scheduled start.
    Pending,
    /// `migrate` issued (queued in the engine, still decoding); `bytes` are charged to the dst
    /// link until its flow starts ([`Hybrid::dst_ledger`]).
    Issued { id: MigrationId, dst: WorkerRef, bytes: u64 },
    /// Frozen: its final flow in flight (seen by the flow model); never re-planned.
    Frozen { id: MigrationId },
}

#[derive(Clone, Debug)]
struct Item {
    src: WorkerRef,
    inst: InstanceId,
    max_output: u32,
    /// Oracle: fixed position in the chosen plan.
    rank: usize,
    state: State,
}

#[derive(Clone, Debug)]
struct Noticed {
    deadline: Time,
    role: Role,
    /// Bumped by every re-plan; stale issue timers are ignored.
    gen: u64,
    replan_timer: bool,
}

#[derive(Clone, Debug)]
enum Timer {
    Issue { req: RequestId, inst: InstanceId, gen: u64 },
    Replan { inst: InstanceId },
}

/// The executor of `jit_hybrid`, `admission_hybrid` and `oracle_admission`.
pub struct Hybrid {
    kind: HybridKind,
    p: MigrateParams,
    survival: OutputSurvival,
    g: f64,
    r: Replacer,
    notices: BTreeMap<InstanceId, Noticed>,
    items: BTreeMap<RequestId, Item>,
    /// Requests given a final decision (fallback or eviction), per noticed instance.
    settled: Settled,
    timers: BTreeMap<u64, Timer>,
    next_tag: u64,
    /// Projections of the current callback (cleared at each callback's entry).
    cache: RefCell<BTreeMap<(WorkerRef, WorkerRef, u64), Option<(Time, f64)>>>,
}

impl Hybrid {
    pub fn new(kind: HybridKind, params: MigrateParams, replace_at: ReplaceAt, inputs: &PolicyInputs) -> Self {
        Hybrid {
            kind,
            p: params,
            survival: inputs.output_survival.clone(),
            g: inputs.max_gap_g_s,
            r: Replacer {
                at: replace_at,
                ..Replacer::default()
            },
            notices: BTreeMap::new(),
            items: BTreeMap::new(),
            settled: BTreeSet::new(),
            timers: BTreeMap::new(),
            next_tag: 0,
            cache: RefCell::new(BTreeMap::new()),
        }
    }

    fn timer(&mut self, ctx: &mut dyn Ctx, t: Time, what: Timer) {
        let tag = TAG_BIT | self.next_tag;
        self.next_tag += 1;
        self.timers.insert(tag, what);
        ctx.set_timer(t.max(ctx.now()), tag);
    }

    fn view(ctx: &dyn Ctx, src: WorkerRef, req: &RequestId) -> Option<RunningView> {
        ctx.worker_requests(src).into_iter().find(|r| &r.id == req)
    }

    /// When source worker `src`'s next copy (of a representative `bytes`) would start moving
    /// bytes, by the engine's own admission rule projected by the flow model
    /// ([`Ctx::migration_after_projection`] towards the probe destination): after the copies
    /// that have begun in `src`'s replica queue free its slot, and any flow that starves it (a
    /// transient hand-off) is done (`now` if nothing is ahead; rounds 3–5). Per source worker:
    /// each replica has its own queue (round 5, #2).
    fn busy_until(&self, ctx: &dyn Ctx, src: WorkerRef, role: Role, bytes: u64) -> Time {
        let now = ctx.now();
        self.probe(ctx, src, role, bytes)
            .and_then(|d| self.proj(ctx, bytes.max(1), src, d))
            .map_or(now, |p| p.0.max(now))
    }

    /// [`Hybrid::busy_until`] of each source worker of `cands`, probed with the bytes of its
    /// first candidate there (real bytes, never 0: round 4, M2).
    fn busy_of(&self, ctx: &dyn Ctx, cands: &[Candidate], role: Role) -> BTreeMap<WorkerRef, Time> {
        let mut out = BTreeMap::new();
        for c in cands {
            if !out.contains_key(&c.src) {
                out.insert(c.src, self.busy_until(ctx, c.src, role, c.bytes));
            }
        }
        out
    }

    /// [`Ctx::migration_after_projection`], cached for the rest of the current callback (the
    /// flow model's state cannot change within one: the policy's actions apply after it).
    fn proj(&self, ctx: &dyn Ctx, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<(Time, f64)> {
        let key = (src, dst, bytes);
        if let Some(&p) = self.cache.borrow().get(&key) {
            return p;
        }
        let p = ctx.migration_after_projection(bytes, src, dst);
        self.cache.borrow_mut().insert(key, p);
        p
    }

    /// The §4.4 rule for a request not migrated (the oracle: its true remaining length). Once
    /// per (instance, request); a request no longer on `src` is left alone.
    #[allow(clippy::too_many_arguments)]
    fn fallback(
        &mut self,
        ctx: &mut dyn Ctx,
        inst: InstanceId,
        req: &RequestId,
        src: WorkerRef,
        max_output: u32,
        deadline: Time,
    ) {
        let Some(view) = Self::view(&*ctx, src, req) else { return };
        if !self.settled.insert((inst, req.clone())) {
            return;
        }
        let itl = token_interval_s(&*ctx, src);
        let committed = view.committed_output;
        let d = deadline - ctx.now();
        let target = if self.kind == HybridKind::Oracle {
            ctx.oracle_target_output_tokens(req)
        } else {
            None
        };
        let finish_in_place = match target {
            // Same expression as `OracleCand::finish` (no 1-ULP disagreement with the selection).
            Some(target) => ctx.now() + f64::from(target.saturating_sub(committed)) * itl <= deadline,
            None => p_inplace_of(&self.survival, committed, max_output, itl, d) > self.p.p_finish,
        };
        if !finish_in_place {
            ctx.evict(req);
        }
    }

    /// The copy estimate the policy plans with: setup plus the projected seconds of a `bytes`
    /// copy towards `probe` once started (0 without a probe; [`copy_after_estimate_s`]).
    fn est(&self, ctx: &dyn Ctx, src: WorkerRef, probe: Option<WorkerRef>, bytes: u64) -> f64 {
        let flow = probe.and_then(|d| self.proj(ctx, bytes, src, d)).map_or(0.0, |p| p.1);
        self.p.migration_setup_s + flow
    }

    /// §4.5 destination: the soonest projected end of the copy (the wait for its source queue
    /// and for flows that starve it, then the flow; [`Ctx::migration_after_projection`]).
    fn pick(&self, ctx: &dyn Ctx, src: WorkerRef, role: Role, bytes: u64, need: u64, queued: &BTreeMap<WorkerRef, u64>) -> Option<WorkerRef> {
        let now = ctx.now();
        let est = |b: u64, d: WorkerRef| self.proj(ctx, b, src, d).map(|(start, s)| (start - now).max(0.0) + s);
        pick_destination_by(ctx, src, role, bytes, need, queued, &est)
    }

    /// The destination a `bytes` copy from `src` would get (scored with those real bytes).
    fn probe(&self, ctx: &dyn Ctx, src: WorkerRef, role: Role, bytes: u64) -> Option<WorkerRef> {
        self.pick(ctx, src, role, bytes.max(1), 0, &BTreeMap::new())
    }

    /// The candidate of a planned request now (fresh bytes and context); `None` if it is no
    /// longer decoding on its source.
    fn refresh(ctx: &dyn Ctx, req: &RequestId, it: &Item) -> Option<Candidate> {
        let v = Self::view(ctx, it.src, req)?;
        if v.phase != Phase::Decode {
            return None;
        }
        Some(Candidate {
            id: req.clone(),
            src: it.src,
            context_tokens: v.context_tokens,
            bytes: ctx.migration_bytes(req)?,
            need_blocks: ctx.migration_blocks(req)?,
            value_s: ctx
                .prefill_estimate_s(v.context_tokens, it.src)
                .unwrap_or(f64::from(v.context_tokens)),
        })
    }

    /// §4.4 inputs of `c` (queue wait: the shared NIC's frozen copies ahead of it).
    fn slo_inputs(&self, ctx: &dyn Ctx, c: &Candidate, role: Role, deadline: Time, busy_until: Time) -> SloInputs {
        let now = ctx.now();
        let v = Self::view(ctx, c.src, &c.id);
        let itl = token_interval_s(ctx, c.src);
        let probe = self.probe(ctx, c.src, role, c.bytes);
        let committed = v.as_ref().map_or(0, |v| v.committed_output);
        let max_out = v.as_ref().map_or(u32::MAX, |v| v.max_output_tokens);
        SloInputs {
            since_commit_s: v
                .as_ref()
                .and_then(|v| v.last_commit_t)
                .map_or(0.0, |t| (now - t).max(0.0)),
            prefill_dst_s: ctx
                .prefill_estimate_s(c.context_tokens, probe.unwrap_or(c.src))
                .unwrap_or(c.value_s),
            queue_wait_s: (busy_until - now).max(0.0),
            est_s: self.est(ctx, c.src, probe, c.bytes),
            itl_s: itl,
            p_inplace: p_inplace_of(&self.survival, committed, max_out, itl, deadline - now),
        }
    }

    /// `admission_hybrid`'s `(selected, key)` of `c` now.
    fn admission(&self, ctx: &dyn Ctx, c: &Candidate, role: Role, deadline: Time, busy_until: Time) -> (bool, f64) {
        let x = self.slo_inputs(ctx, c, role, deadline, busy_until);
        let tp = ctx.worker_gpus(c.src).unwrap_or(1);
        let gpu_s = delta_gpu_s(c.value_s, tp, x.p_inplace);
        admission_rank(delta_p_slo(&x, self.g), gpu_s, c.bytes, self.p.lambda)
    }

    fn on_notice_impl(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, deadline: Time) {
        let Some(v) = ctx.instance(inst) else { return };
        let role = v.slot.key_ns.role();
        let mut cands: Vec<Candidate> = Vec::new();
        let mut max_out: BTreeMap<RequestId, u32> = BTreeMap::new();
        for src in ctx.workers(inst) {
            let held = ctx.worker_requests(src);
            max_out.extend(held.iter().map(|r| (r.id.clone(), r.max_output_tokens)));
            settle_unstarted(ctx, inst, src, role, &held, deadline, self.p.safety_s, &mut self.settled);
            cands.extend(candidates(&*ctx, src));
        }
        cands.sort_by(|a, b| b.density().total_cmp(&a.density()).then_with(|| a.id.cmp(&b.id)));
        self.notices.insert(
            inst,
            Noticed {
                deadline,
                role,
                gen: 0,
                replan_timer: false,
            },
        );
        // One `busy_until` per source worker for the selection and the initial plan (round 5,
        // #4: the oracle's feasibility uses the plan's own `not_before`).
        let busy = self.busy_of(&*ctx, &cands, role);
        // Selection: the set planned (ordered later by `plan`).
        let (planned, rest): (Vec<(Candidate, usize)>, Vec<Candidate>) = match self.kind {
            HybridKind::Jit => (cands.into_iter().map(|c| (c, 0)).collect(), Vec::new()),
            HybridKind::Admission => {
                let mut sel = Vec::new();
                let mut rest = Vec::new();
                for c in cands {
                    let b = busy.get(&c.src).copied().unwrap_or(ctx.now());
                    if self.admission(&*ctx, &c, role, deadline, b).0 {
                        sel.push((c, 0));
                    } else {
                        rest.push(c);
                    }
                }
                (sel, rest)
            }
            HybridKind::Oracle => self.oracle_select(&*ctx, cands, role, deadline, &busy),
        };
        for (c, rank) in planned {
            let m = max_out.get(&c.id).copied().unwrap_or(u32::MAX);
            self.items.insert(
                c.id.clone(),
                Item {
                    src: c.src,
                    inst,
                    max_output: m,
                    rank,
                    state: State::Pending,
                },
            );
        }
        for c in rest {
            let m = max_out.get(&c.id).copied().unwrap_or(u32::MAX);
            self.fallback(ctx, inst, &c.id, c.src, m, deadline);
        }
        self.plan(ctx, inst, true, Some(busy));
    }

    /// The oracle's best plan of its class; returns (planned with rank, the rest).
    #[allow(clippy::type_complexity)]
    fn oracle_select(
        &self,
        ctx: &dyn Ctx,
        cands: Vec<Candidate>,
        role: Role,
        deadline: Time,
        busy: &BTreeMap<WorkerRef, Time>,
    ) -> (Vec<(Candidate, usize)>, Vec<Candidate>) {
        let now = ctx.now();
        let know = |c: &Candidate| -> (OracleCand, Option<WorkerRef>) {
            let probe = self.probe(ctx, c.src, role, c.bytes);
            let itl = token_interval_s(ctx, c.src);
            let v = Self::view(ctx, c.src, &c.id);
            let committed = v.as_ref().map_or(0, |v| v.committed_output);
            let target = ctx
                .oracle_target_output_tokens(&c.id)
                .or(v.as_ref().map(|v| v.max_output_tokens))
                .unwrap_or(u32::MAX);
            let since = v
                .as_ref()
                .and_then(|v| v.last_commit_t)
                .map_or(0.0, |t| (now - t).max(0.0));
            let prefill = ctx
                .prefill_estimate_s(c.context_tokens, probe.unwrap_or(c.src))
                .unwrap_or(c.value_s);
            let oc = OracleCand {
                remaining: target.saturating_sub(committed),
                itl_s: itl,
                gpu_s: c.value_s * f64::from(ctx.worker_gpus(c.src).unwrap_or(1).max(1)),
                replay_gap_s: since + prefill,
            };
            (oc, probe)
        };
        // Requests finishing in place by the deadline need no plan (review M3): they leave the
        // search before the K cap, so the cap never spends its slots on them.
        let mut rest = Vec::new();
        let mut cands_k = Vec::new();
        let mut known = Vec::new();
        for c in cands {
            let (oc, probe) = know(&c);
            if oc.finish(now) <= deadline {
                rest.push(c);
            } else {
                cands_k.push(c);
                known.push((oc, probe));
            }
        }
        // Beyond K = 8 the lowest-density candidates are left to the oracle fallback.
        if cands_k.len() > ORACLE_MAX_K {
            rest.extend(cands_k.split_off(ORACLE_MAX_K));
            known.truncate(ORACLE_MAX_K);
        }
        let cands = cands_k;
        let (oc, probes): (Vec<OracleCand>, Vec<Option<WorkerRef>>) = known.into_iter().unzip();
        let est_bytes = |i: usize, b: u64| self.est(ctx, cands[i].src, probes[i], b);
        let est_of = |i: usize, start: Time| est_bytes(i, grown_bytes(&cands[i], oc[i].itl_s, now, start));
        let mut best: Option<((u32, f64), u64, Vec<usize>, Vec<Time>)> = None;
        let idx_of = |c: &Candidate| cands.iter().position(|x| x.id == c.id).unwrap_or(0);
        'plans: for plan in oracle_plans(cands.len()) {
            // One schedule per source worker (its own replica queue), each sharing the deadline
            // and starting no earlier than that worker's `busy_until`, as `plan` (round 5, #2/#4).
            let mut starts = vec![0.0; plan.len()];
            let mut srcs: Vec<WorkerRef> = plan.iter().map(|&i| cands[i].src).collect();
            srcs.sort();
            srcs.dedup();
            for w in srcs {
                let pos: Vec<usize> = (0..plan.len()).filter(|&k| cands[plan[k]].src == w).collect();
                let pc: Vec<Candidate> = pos.iter().map(|&k| cands[plan[k]].clone()).collect();
                let s = deadline_schedule_by(
                    &pc,
                    now,
                    deadline,
                    self.p.safety_s,
                    &|c| oc[idx_of(c)].itl_s,
                    &|c, b| est_bytes(idx_of(c), b),
                );
                let not_before = busy.get(&w).copied().unwrap_or(now).max(now);
                if s.first().is_some_and(|&s0| s0 < not_before) {
                    continue 'plans; // infeasible within the deadline
                }
                for (k, t) in pos.into_iter().zip(s) {
                    starts[k] = t;
                }
            }
            let out = oracle_outcome(&oc, &plan, &starts, &est_of, now, deadline, self.g);
            let bytes: u64 = plan.iter().map(|&i| cands[i].bytes).sum();
            let better = match &best {
                None => true,
                Some((b, bb, _, _)) => {
                    oracle_better(out, *b, self.p.lambda) || (!oracle_better(*b, out, self.p.lambda) && bytes < *bb)
                }
            };
            if better {
                best = Some((out, bytes, plan, starts));
            }
        }
        let plan = best.map(|b| b.2).unwrap_or_default();
        let mut planned = Vec::new();
        for (i, c) in cands.into_iter().enumerate() {
            match plan.iter().position(|&p| p == i) {
                Some(rank) => planned.push((c, rank)),
                None => rest.push(c),
            }
        }
        (planned, rest)
    }

    /// Drop planned `req` (pending or queued) and give it the fallback; a queued migration still
    /// in flight is withdrawn (one the engine already aborted, its report pending, is not:
    /// review C2).
    fn unplan(&mut self, ctx: &mut dyn Ctx, req: &RequestId, deadline: Time) {
        let Some(it) = self.items.remove(req) else { return };
        if let State::Issued { id, .. } = it.state {
            if Self::view(&*ctx, it.src, req).is_some_and(|v| v.migrating) {
                ctx.cancel_migration(id);
            }
        }
        self.fallback(ctx, it.inst, req, it.src, it.max_output, deadline);
    }

    /// Re-plan the pending and queued requests of noticed `inst`: refresh, order, prune against
    /// the deadline (withdrawing pruned queued ones), then issue now or set issue timers.
    fn plan(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, initial: bool, busy: Option<BTreeMap<WorkerRef, Time>>) {
        let Some(n) = self.notices.get(&inst).cloned() else { return };
        let now = ctx.now();
        if !ctx
            .instance(inst)
            .is_some_and(|v| v.state != LifecycleState::Ended)
        {
            return;
        }
        // Members: the planned requests whose copy has not begun. A frozen copy, or an issued one
        // whose flow has started (`two_phase` phase 1, or phase 1 done), is never re-planned:
        // it is already ahead of the rest in `busy_until`, and is never withdrawn (round 5, #1).
        let members: Vec<(RequestId, Item, Option<Candidate>)> = self
            .items
            .iter()
            .filter(|(r, it)| {
                it.inst == inst && !matches!(it.state, State::Frozen { .. }) && !ctx.migration_copying(r)
            })
            .map(|(r, it)| (r.clone(), it.clone(), Self::refresh(&*ctx, r, it)))
            .collect();
        let busy = busy.unwrap_or_else(|| {
            let cs: Vec<Candidate> = members.iter().filter_map(|m| m.2.clone()).collect();
            self.busy_of(&*ctx, &cs, n.role)
        });
        let busy_at = |w: WorkerRef| busy.get(&w).copied().unwrap_or(now).max(now);
        let mut cands: Vec<(Candidate, f64)> = Vec::new();
        let mut dropped: Vec<RequestId> = Vec::new();
        for (req, it, refreshed) in &members {
            match refreshed.clone() {
                Some(c) => {
                    let key = match self.kind {
                        HybridKind::Jit => c.density(),
                        HybridKind::Admission => {
                            let (chosen, key) = self.admission(&*ctx, &c, n.role, n.deadline, busy_at(c.src));
                            if !chosen {
                                // Its value is no longer positive (review M5): not migrated.
                                dropped.push(req.clone());
                                continue;
                            }
                            key
                        }
                        HybridKind::Oracle => -(it.rank as f64),
                    };
                    cands.push((c, key));
                }
                None => {
                    // Finished, or no longer decoding (preempted: holds no KV, cheap recompute).
                    if it.state == State::Pending {
                        self.items.remove(req);
                        let gone = Self::view(&*ctx, it.src, req).is_none();
                        if !gone && self.settled.insert((inst, req.clone())) {
                            ctx.evict(req);
                        }
                    }
                }
            }
        }
        for req in dropped {
            self.unplan(ctx, &req, n.deadline);
        }
        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.id.cmp(&b.0.id)));
        let cands: Vec<Candidate> = cands.into_iter().map(|c| c.0).collect();
        let mut probes: BTreeMap<WorkerRef, Option<WorkerRef>> = BTreeMap::new();
        let mut itls: BTreeMap<WorkerRef, f64> = BTreeMap::new();
        let mut pass_s: f64 = 0.0;
        for c in &cands {
            probes
                .entry(c.src)
                .or_insert_with(|| self.probe(&*ctx, c.src, n.role, c.bytes));
            itls.entry(c.src)
                .or_insert_with(|| token_interval_s(&*ctx, c.src));
            pass_s = pass_s.max(ctx.decode_step_estimate_s(c.src).unwrap_or(ITL_FALLBACK_S));
        }
        let (kept, pruned, starts) = {
            let c: &dyn Ctx = &*ctx;
            let itl_of = |c: &Candidate| itls.get(&c.src).copied().unwrap_or(ITL_FALLBACK_S);
            let est = |cd: &Candidate, b| self.est(c, cd.src, probes.get(&cd.src).copied().flatten(), b);
            // The notice prunes against `deadline − safety_s` (§4.3). A re-plan prunes against
            // `deadline − min(safety_s, one pass)`: the rest of `safety_s` absorbs the schedule's
            // slips, but a copy with less than a pass of slack is doomed (review M4). The first
            // start may not precede the end of the copies frozen ahead (review C3).
            let margin = if initial {
                self.p.safety_s
            } else {
                self.p.safety_s.min(pass_s).max(0.0)
            };
            // One schedule per source worker (its own replica queue), sharing the deadline: the
            // engine admits each replica's copies on their own (round 5, #2).
            let mut by_src: BTreeMap<WorkerRef, Vec<Candidate>> = BTreeMap::new();
            for cd in cands {
                by_src.entry(cd.src).or_default().push(cd);
            }
            let (mut kept, mut pruned, mut starts) = (Vec::new(), Vec::new(), Vec::new());
            for (w, group) in by_src {
                let (k, p, s) = prune_to_deadline_after(group, now, busy_at(w), n.deadline, margin, &itl_of, &est);
                let s = if initial {
                    s
                } else {
                    deadline_schedule_by(&k, now, n.deadline, self.p.safety_s, &itl_of, &est)
                };
                kept.extend(k);
                pruned.extend(p);
                starts.extend(s);
            }
            (kept, pruned, starts)
        };
        for c in pruned {
            self.unplan(ctx, &c.id, n.deadline);
        }
        let gen = n.gen + 1;
        if let Some(ns) = self.notices.get_mut(&inst) {
            ns.gen = gen;
        }
        let mut pending = false;
        for (c, start) in kept.into_iter().zip(starts) {
            if self.items.get(&c.id).map(|it| it.state) != Some(State::Pending) {
                continue;
            }
            if start <= now {
                self.issue(ctx, &c.id);
            } else {
                pending = true;
                self.timer(ctx, start, Timer::Issue { req: c.id.clone(), inst, gen });
            }
        }
        let replan_at = now + self.p.replan_s;
        if pending && replan_at.is_finite() && replan_at < n.deadline && !n.replan_timer {
            if let Some(ns) = self.notices.get_mut(&inst) {
                ns.replan_timer = true;
            }
            self.timer(ctx, replan_at, Timer::Replan { inst });
        }
    }

    /// Migrate planned `req` now to the §4.5 destination, or give it the fallback.
    fn issue(&mut self, ctx: &mut dyn Ctx, req: &RequestId) {
        let Some(it) = self.items.get(req).cloned() else { return };
        let Some(n) = self.notices.get(&it.inst).cloned() else { return };
        let Some(c) = Self::refresh(&*ctx, req, &it) else {
            // Finished, or preempted (no KV: replay it now, as `plan` does).
            self.items.remove(req);
            let gone = Self::view(&*ctx, it.src, req).is_none();
            if !gone && self.settled.insert((it.inst, req.clone())) {
                ctx.evict(req);
            }
            return;
        };
        let queued = link_queued(&*ctx, &self.dst_ledger(&*ctx));
        match self.pick(&*ctx, it.src, n.role, c.bytes, c.need_blocks, &queued) {
            Some(dst) => {
                let id = ctx.migrate(req, dst);
                if let Some(x) = self.items.get_mut(req) {
                    x.state = State::Issued { id, dst, bytes: c.bytes };
                }
            }
            None => {
                self.items.remove(req);
                self.fallback(ctx, it.inst, req, it.src, it.max_output, n.deadline);
            }
        }
    }

    /// Bytes towards each destination worker that the flow model cannot see yet: copies issued
    /// (any noticed instance) whose flow has not started. A started flow (`two_phase` phase 1, or
    /// a frozen copy's final flow) is in the flow model's projections, so it is never charged
    /// twice (round 3, m7).
    fn dst_ledger(&self, ctx: &dyn Ctx) -> BTreeMap<WorkerRef, u64> {
        let mut l = BTreeMap::new();
        for (req, it) in &self.items {
            if let State::Issued { dst, bytes, .. } = it.state {
                if !ctx.migration_copying(req) {
                    *l.entry(dst).or_default() += bytes;
                }
            }
        }
        l
    }

    /// The instance and worker holding `w`, if live.
    fn inst_of(ctx: &dyn Ctx, w: WorkerRef) -> Option<InstanceId> {
        ctx.instances()
            .into_iter()
            .find(|v| ctx.workers(v.id).contains(&w))
            .map(|v| v.id)
    }

    /// A migration completed onto `dst`: if `dst`'s instance is noticed (its notice came while
    /// the copy was in flight), the request joins that instance's plan.
    fn adopt(&mut self, ctx: &mut dyn Ctx, req: &RequestId, dst: WorkerRef) -> Option<InstanceId> {
        let inst = Self::inst_of(&*ctx, dst)?;
        let n = self.notices.get(&inst)?.clone();
        let v = Self::view(&*ctx, dst, req)?;
        let item = Item {
            src: dst,
            inst,
            max_output: v.max_output_tokens,
            rank: usize::MAX,
            state: State::Pending,
        };
        if self.kind == HybridKind::Oracle {
            // The oracle's own selection (rounds 2–3): a request finishing in place by the
            // deadline stays, and one whose replay beats its copy is replayed (the fallback).
            if let Some(c) = Self::refresh(&*ctx, req, &item) {
                let busy = self.busy_of(&*ctx, std::slice::from_ref(&c), n.role);
                let (planned, _) = self.oracle_select(&*ctx, vec![c], n.role, n.deadline, &busy);
                if planned.is_empty() {
                    self.fallback(ctx, inst, req, dst, v.max_output_tokens, n.deadline);
                    return None;
                }
            }
        }
        self.items.insert(req.clone(), item);
        Some(inst)
    }
}

impl RecoveryPolicy for Hybrid {
    fn name(&self) -> &'static str {
        self.kind.name()
    }

    fn on_notice(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, deadline: Time) {
        self.cache.borrow_mut().clear();
        self.r.on_notice(ctx, inst);
        self.on_notice_impl(ctx, inst, deadline);
    }

    fn on_migration(&mut self, ctx: &mut dyn Ctx, ev: &MigrationReport) {
        self.cache.borrow_mut().clear();
        let Some(it) = self.items.get(&ev.req).cloned() else { return };
        let ours = match it.state {
            State::Issued { id, .. } | State::Frozen { id, .. } => id == ev.id,
            State::Pending => false,
        };
        if !ours {
            return;
        }
        let deadline = self.notices.get(&it.inst).map(|n| n.deadline);
        let mut adopted = None;
        match ev.kind {
            MigrationKind::Frozen { .. } => {
                if let State::Issued { id, .. } = it.state {
                    // Its final flow is in the flow model now, which projects when it ends.
                    if let Some(x) = self.items.get_mut(&ev.req) {
                        x.state = State::Frozen { id };
                    }
                }
            }
            MigrationKind::Completed { .. } | MigrationKind::Aborted { .. } => {
                self.items.remove(&ev.req);
                if matches!(ev.kind, MigrationKind::Completed { .. }) {
                    adopted = self.adopt(ctx, &ev.req, ev.dst);
                }
            }
        }
        if let MigrationKind::Aborted { reason, .. } = ev.kind {
            let src_noticed = ctx
                .instance(it.inst)
                .is_some_and(|v| v.notice_deadline.is_some() && v.state != LifecycleState::Ended);
            let in_engine = ctx
                .request_progress(&ev.req)
                .is_some_and(|q| q.instance.is_some() && !q.buffered_failed);
            if src_noticed && in_engine {
                match reason {
                    AbortReason::Preempted => {
                        if Self::view(&*ctx, it.src, &ev.req).is_some()
                            && self.settled.insert((it.inst, ev.req.clone()))
                        {
                            ctx.evict(&ev.req);
                        }
                    }
                    AbortReason::NoCapacity | AbortReason::Precondition | AbortReason::DestKilled => {
                        if let Some(dl) = deadline {
                            self.fallback(ctx, it.inst, &ev.req, it.src, it.max_output, dl);
                        }
                    }
                    _ => {}
                }
            }
        }
        self.plan(ctx, it.inst, false, None);
        if let Some(i) = adopted.filter(|&i| i != it.inst) {
            self.plan(ctx, i, false, None);
        }
    }

    fn on_kill(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, _f: &[RequestId], _lz: bool) {
        self.r.on_kill(ctx, inst);
        if self.notices.remove(&inst).is_some() {
            let gone: Vec<RequestId> = self
                .items
                .iter()
                .filter(|(_, it)| it.inst == inst)
                .map(|(r, _)| r.clone())
                .collect();
            for r in gone {
                self.items.remove(&r);
            }
        }
        self.settled.retain(|(i, _)| *i != inst);
    }

    fn on_ready(&mut self, _ctx: &mut dyn Ctx, _inst: InstanceId) {}

    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        self.cache.borrow_mut().clear();
        if tag & TAG_BIT == 0 {
            self.r.on_timer(ctx, tag);
            return;
        }
        match self.timers.remove(&tag) {
            Some(Timer::Issue { req, inst, gen }) => {
                let live = self.notices.get(&inst).is_some_and(|n| n.gen == gen);
                if live && self.items.get(&req).is_some_and(|it| it.state == State::Pending) {
                    self.issue(ctx, &req);
                }
            }
            Some(Timer::Replan { inst }) => {
                if let Some(n) = self.notices.get_mut(&inst) {
                    n.replan_timer = false;
                }
                self.plan(ctx, inst, false, None);
            }
            None => {}
        }
    }
}

#[cfg(test)]
#[path = "hybrid_tests.rs"]
mod tests;
