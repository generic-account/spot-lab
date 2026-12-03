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
//! * [`HybridKind::Oracle`] — `oracle_admission` (§4.4), the labeled ORACLE baseline: reads each
//!   request's target output length ([`Ctx::oracle_target_output_tokens`]) and picks the best
//!   plan of a restricted class (every subset for K ≤ 8 in value-density order, plus every
//!   order for K ≤ 5) by replaying each plan on a deterministic model of the noticed source.
//!
//! Re-planning (all three): at the notice, on every `on_migration` event and every `replan_s`.
//! Frozen copies are never re-planned; queued ones may be withdrawn with `cancel_migration`.
//! A re-plan prunes only while `start_1 < now` (§4.3): slips of the zero-slack JIT schedule
//! (estimate error, context growth, a copy still in flight) are what `safety_s` absorbs. Requests not migrated take the §4.4
//! rule ([`drain_or_replay`] with `p_finish`; the oracle uses the true remaining length).
//! Destinations follow §4.5 ([`pick_destination`]) charged with the policy's own bytes in flight
//! on each destination rx link ([`link_queued`]).
//!
//! Readings chosen where §4.3–§4.4 leave room (the simplest consistent with the frozen design):
//!
//! 1. One serial schedule over all sources of a noticed instance (they share its NIC; review M5,
//!    as `migrate_all`). A pruned (`jit_hybrid`) or unchosen (`admission_hybrid`) request takes
//!    the §4.4 drain/replay rule with `p_finish`.
//! 2. The notice prunes against `deadline − safety_s`; issue times always use that margin. A
//!    re-plan prunes against the deadline itself, so the per-freeze slips `safety_s` is meant to
//!    absorb (one pass per freeze, estimate error) make a copy late, not pruned.
//! 3. `admission_hybrid`: `ΔGPU_s` = the request's whole recompute (the source's prefill estimate
//!    of its context), so λ = ∞ reproduces `migrate_all`'s value density; at finite λ only
//!    `value > 0` is selected. Selection is made at the notice; re-plans re-order and re-prune
//!    the selected set. `queue_wait` = the estimated remaining time of copies already frozen on
//!    the instance NIC. `g` = the tightest finite `max_gap_g_s` over the run's SLO classes
//!    (`PolicyInputs`). `P_inplace` uses the request's patch-11 committed count.
//! 4. `oracle_admission` evaluates each plan of its class on a deterministic replay model of the
//!    noticed source with the true output lengths (the schedule's starts, the copy estimates,
//!    `itl`) — not a forked engine re-simulation. Objective `N_SLO + λ·saved GPU-s` (λ = ∞: saved
//!    first); ties go to fewer bytes. Beyond K = 8 the lowest-density candidates take the oracle
//!    fallback (finish in place iff the true remainder fits before the deadline, else replay
//!    now). The chosen plan is executed by the same JIT executor, in plan order.
//! 5. Defaults: `replan_s` = 2 s, λ = 0 (pure SLO).

use std::collections::{BTreeMap, BTreeSet};

use spotlab_core::{
    AbortReason, Ctx, InstanceId, LifecycleState, MigrationId, MigrationKind, MigrationReport,
    Phase, RecoveryPolicy, RequestId, Role, RunningView, Time, WorkerRef,
};

use super::migrate::{
    candidates, copy_estimate_s, deadline_schedule_by, link_queued, pick_destination,
    prune_to_deadline_after, settle_unstarted, token_interval_s, Candidate, MigrateParams,
    OutputSurvival, PolicyInputs, ITL_FALLBACK_S,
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

/// `admission_hybrid`'s ranking of a candidate: `(selected, key)` where the key orders the
/// selected ones (descending) — `value / bytes` with `value = ΔP + λ·ΔGPU_s`; at `λ = ∞` the
/// value is pure work (`ΔGPU_s / bytes`, every candidate selected), at finite λ only `value > 0`
/// is selected.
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

/// One plan's outcome on the source model: (requests within the gap SLO, recompute GPU-seconds
/// avoided). `starts[j]` is the scheduled start of `plan[j]`; `est_of(i)` its copy estimate.
/// A planned request that finishes before its start never moves; one that moves has gap
/// `itl + est`; an unplanned one finishes in place if it can by the deadline, else is replayed
/// now (the oracle's own fallback).
pub fn oracle_outcome(
    cands: &[OracleCand],
    plan: &[usize],
    starts: &[Time],
    est_of: &dyn Fn(usize) -> f64,
    now: Time,
    deadline: Time,
    g: f64,
) -> (u32, f64) {
    let mut ok = 0u32;
    let mut saved = 0.0;
    for (i, c) in cands.iter().enumerate() {
        let finish = now + f64::from(c.remaining) * c.itl_s;
        if let Some(j) = plan.iter().position(|&p| p == i) {
            saved += c.gpu_s;
            if finish <= starts[j] || c.itl_s + est_of(i) <= g {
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

// ---------------------------------------------------------------------------------------------
// Executor

#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    /// Planned; migrated at its scheduled start.
    Pending,
    /// `migrate` issued (queued in the engine, still decoding).
    Issued { id: MigrationId, dst: WorkerRef, bytes: u64 },
    /// Frozen: copying; never re-planned.
    Frozen { id: MigrationId, dst: WorkerRef, bytes: u64 },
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
    /// The shared NIC is estimated busy with frozen copies until then (`admission_hybrid`'s
    /// `queue_wait`).
    busy_until: Time,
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
    /// Requests given a final decision (fallback or eviction).
    settled: BTreeSet<RequestId>,
    /// The policy's bytes in flight (issued or frozen) per destination worker.
    inflight: BTreeMap<WorkerRef, u64>,
    timers: BTreeMap<u64, Timer>,
    next_tag: u64,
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
            inflight: BTreeMap::new(),
            timers: BTreeMap::new(),
            next_tag: 0,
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

    /// The §4.4 rule for a request not migrated (the oracle: its true remaining length).
    fn fallback(&mut self, ctx: &mut dyn Ctx, req: &RequestId, src: WorkerRef, max_output: u32, deadline: Time) {
        if !self.settled.insert(req.clone()) {
            return;
        }
        let itl = token_interval_s(&*ctx, src);
        let view = Self::view(&*ctx, src, req);
        let committed = view.as_ref().map_or(0, |v| v.committed_output);
        let d = deadline - ctx.now();
        let finish_in_place = match (self.kind, ctx.oracle_target_output_tokens(req)) {
            (HybridKind::Oracle, Some(target)) => {
                f64::from(target.saturating_sub(committed)) * itl <= d
            }
            _ => p_inplace_of(&self.survival, committed, max_output, itl, d) > self.p.p_finish,
        };
        if !finish_in_place {
            ctx.evict(req);
        }
    }

    fn probe(ctx: &dyn Ctx, src: WorkerRef, role: Role) -> Option<WorkerRef> {
        pick_destination(ctx, src, role, 0, 0, &BTreeMap::new())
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
        let probe = Self::probe(ctx, c.src, role);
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
            est_s: copy_estimate_s(ctx, self.p.migration_setup_s, c.src, probe, c.bytes),
            itl_s: itl,
            p_inplace: p_inplace_of(&self.survival, committed, max_out, itl, deadline - now),
        }
    }

    fn on_notice_impl(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, deadline: Time) {
        let Some(v) = ctx.instance(inst) else { return };
        let role = v.slot.key_ns.role();
        let mut cands: Vec<Candidate> = Vec::new();
        let mut max_out: BTreeMap<RequestId, u32> = BTreeMap::new();
        for src in ctx.workers(inst) {
            let held = ctx.worker_requests(src);
            max_out.extend(held.iter().map(|r| (r.id.clone(), r.max_output_tokens)));
            settle_unstarted(ctx, src, &held, deadline, self.p.safety_s, &mut self.settled);
            cands.extend(candidates(&*ctx, src));
        }
        cands.sort_by(|a, b| b.density().total_cmp(&a.density()).then_with(|| a.id.cmp(&b.id)));
        self.notices.insert(
            inst,
            Noticed {
                deadline,
                role,
                gen: 0,
                busy_until: ctx.now(),
                replan_timer: false,
            },
        );
        // Selection: the set planned (ordered later by `plan`).
        let (planned, rest): (Vec<(Candidate, usize)>, Vec<Candidate>) = match self.kind {
            HybridKind::Jit => (cands.into_iter().map(|c| (c, 0)).collect(), Vec::new()),
            HybridKind::Admission => {
                let busy = ctx.now();
                let mut sel = Vec::new();
                let mut rest = Vec::new();
                for c in cands {
                    let x = self.slo_inputs(&*ctx, &c, role, deadline, busy);
                    let (chosen, _) = admission_rank(delta_p_slo(&x, self.g), c.value_s, c.bytes, self.p.lambda);
                    if chosen {
                        sel.push((c, 0));
                    } else {
                        rest.push(c);
                    }
                }
                (sel, rest)
            }
            HybridKind::Oracle => self.oracle_select(&*ctx, cands, role, deadline),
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
            self.fallback(ctx, &c.id, c.src, m, deadline);
        }
        self.plan(ctx, inst, true);
    }

    /// The oracle's best plan of its class; returns (planned with rank, the rest).
    #[allow(clippy::type_complexity)]
    fn oracle_select(
        &self,
        ctx: &dyn Ctx,
        mut cands: Vec<Candidate>,
        role: Role,
        deadline: Time,
    ) -> (Vec<(Candidate, usize)>, Vec<Candidate>) {
        let now = ctx.now();
        // Beyond K = 8 the lowest-density candidates are left to the oracle fallback.
        let rest = if cands.len() > ORACLE_MAX_K {
            cands.split_off(ORACLE_MAX_K)
        } else {
            Vec::new()
        };
        let probes: Vec<Option<WorkerRef>> = cands.iter().map(|c| Self::probe(ctx, c.src, role)).collect();
        let itls: Vec<f64> = cands.iter().map(|c| token_interval_s(ctx, c.src)).collect();
        let oc: Vec<OracleCand> = cands
            .iter()
            .zip(&probes)
            .zip(&itls)
            .map(|((c, probe), &itl)| {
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
                OracleCand {
                    remaining: target.saturating_sub(committed),
                    itl_s: itl,
                    gpu_s: c.value_s,
                    replay_gap_s: since + prefill,
                }
            })
            .collect();
        let setup = self.p.migration_setup_s;
        let est_bytes = |i: usize, b: u64| copy_estimate_s(ctx, setup, cands[i].src, probes[i], b);
        let est_of = |i: usize| est_bytes(i, cands[i].bytes);
        let mut best: Option<((u32, f64), u64, Vec<usize>, Vec<Time>)> = None;
        for plan in oracle_plans(cands.len()) {
            let pc: Vec<Candidate> = plan.iter().map(|&i| cands[i].clone()).collect();
            let idx_of = |c: &Candidate| cands.iter().position(|x| x.id == c.id).unwrap_or(0);
            let starts = deadline_schedule_by(
                &pc,
                now,
                deadline,
                self.p.safety_s,
                &|c| itls[idx_of(c)],
                &|c, b| est_bytes(idx_of(c), b),
            );
            if starts.first().is_some_and(|&s| s < now) {
                continue; // infeasible within the deadline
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
        let mut left = rest;
        for (i, c) in cands.into_iter().enumerate() {
            match plan.iter().position(|&p| p == i) {
                Some(rank) => planned.push((c, rank)),
                None => left.push(c),
            }
        }
        (planned, left)
    }

    /// Re-plan the pending and queued requests of noticed `inst`: refresh, order, prune against
    /// the deadline (withdrawing pruned queued ones), then issue now or set issue timers.
    fn plan(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, initial: bool) {
        let Some(n) = self.notices.get(&inst).cloned() else { return };
        let now = ctx.now();
        if !ctx
            .instance(inst)
            .is_some_and(|v| v.state != LifecycleState::Ended)
        {
            return;
        }
        let members: Vec<(RequestId, Item)> = self
            .items
            .iter()
            .filter(|(_, it)| it.inst == inst && !matches!(it.state, State::Frozen { .. }))
            .map(|(r, it)| (r.clone(), it.clone()))
            .collect();
        let mut cands: Vec<(Candidate, f64)> = Vec::new();
        for (req, it) in &members {
            match Self::refresh(&*ctx, req, it) {
                Some(c) => {
                    let key = match self.kind {
                        HybridKind::Jit => c.density(),
                        HybridKind::Admission => {
                            let x = self.slo_inputs(&*ctx, &c, n.role, n.deadline, n.busy_until);
                            admission_rank(delta_p_slo(&x, self.g), c.value_s, c.bytes, self.p.lambda).1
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
                        if !gone && self.settled.insert(req.clone()) {
                            ctx.evict(req);
                        }
                    }
                }
            }
        }
        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.id.cmp(&b.0.id)));
        let cands: Vec<Candidate> = cands.into_iter().map(|c| c.0).collect();
        let mut probes: BTreeMap<WorkerRef, Option<WorkerRef>> = BTreeMap::new();
        let mut itls: BTreeMap<WorkerRef, f64> = BTreeMap::new();
        for c in &cands {
            probes
                .entry(c.src)
                .or_insert_with(|| Self::probe(&*ctx, c.src, n.role));
            itls.entry(c.src)
                .or_insert_with(|| token_interval_s(&*ctx, c.src));
        }
        let setup = self.p.migration_setup_s;
        let (kept, pruned, starts) = {
            let c: &dyn Ctx = &*ctx;
            let itl_of = |c: &Candidate| itls.get(&c.src).copied().unwrap_or(ITL_FALLBACK_S);
            let est = |cd: &Candidate, b| {
                copy_estimate_s(c, setup, cd.src, probes.get(&cd.src).copied().flatten(), b)
            };
            // The notice prunes against `deadline − safety_s` (§4.3). A re-plan prunes against
            // the deadline itself: `safety_s` is there to absorb the schedule's slips (a pass
            // per freeze, estimate error), so a slip within it issues late rather than prunes.
            let margin = if initial { self.p.safety_s } else { 0.0 };
            let (kept, pruned, starts) =
                prune_to_deadline_after(cands, now, now, n.deadline, margin, &itl_of, &est);
            let starts = if initial {
                starts
            } else {
                deadline_schedule_by(&kept, now, n.deadline, self.p.safety_s, &itl_of, &est)
            };
            (kept, pruned, starts)
        };
        for c in pruned {
            let Some(it) = self.items.remove(&c.id) else { continue };
            if let State::Issued { id, dst, bytes } = it.state {
                ctx.cancel_migration(id);
                self.release(dst, bytes);
            }
            self.fallback(ctx, &c.id, it.src, it.max_output, n.deadline);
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

    fn release(&mut self, dst: WorkerRef, bytes: u64) {
        if let Some(b) = self.inflight.get_mut(&dst) {
            *b = b.saturating_sub(bytes);
        }
    }

    /// Migrate planned `req` now to the §4.5 destination, or give it the fallback.
    fn issue(&mut self, ctx: &mut dyn Ctx, req: &RequestId) {
        let Some(it) = self.items.get(req).cloned() else { return };
        let Some(n) = self.notices.get(&it.inst).cloned() else { return };
        let Some(c) = Self::refresh(&*ctx, req, &it) else {
            self.items.remove(req);
            return;
        };
        let queued = link_queued(&*ctx, &self.inflight);
        match pick_destination(&*ctx, it.src, n.role, c.bytes, c.need_blocks, &queued) {
            Some(dst) => {
                let id = ctx.migrate(req, dst);
                *self.inflight.entry(dst).or_default() += c.bytes;
                if let Some(x) = self.items.get_mut(req) {
                    x.state = State::Issued { id, dst, bytes: c.bytes };
                }
            }
            None => {
                self.items.remove(req);
                self.fallback(ctx, req, it.src, it.max_output, n.deadline);
            }
        }
    }
}

impl RecoveryPolicy for Hybrid {
    fn name(&self) -> &'static str {
        self.kind.name()
    }

    fn on_notice(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, deadline: Time) {
        self.r.on_notice(ctx, inst);
        self.on_notice_impl(ctx, inst, deadline);
    }

    fn on_migration(&mut self, ctx: &mut dyn Ctx, ev: &MigrationReport) {
        let Some(it) = self.items.get(&ev.req).cloned() else { return };
        let ours = match it.state {
            State::Issued { id, .. } | State::Frozen { id, .. } => id == ev.id,
            State::Pending => false,
        };
        if !ours {
            return;
        }
        let deadline = self.notices.get(&it.inst).map(|n| n.deadline);
        match ev.kind {
            MigrationKind::Frozen { t, bytes } => {
                if let State::Issued { id, dst, bytes: b0 } = it.state {
                    // The frozen size replaces the issue-time size in the link ledger.
                    self.release(dst, b0);
                    *self.inflight.entry(dst).or_default() += bytes;
                    if let Some(x) = self.items.get_mut(&ev.req) {
                        x.state = State::Frozen { id, dst, bytes };
                    }
                    let end = t + copy_estimate_s(&*ctx, self.p.migration_setup_s, it.src, Some(dst), bytes);
                    if let Some(n) = self.notices.get_mut(&it.inst) {
                        n.busy_until = n.busy_until.max(end);
                    }
                }
            }
            MigrationKind::Completed { .. } | MigrationKind::Aborted { .. } => {
                self.items.remove(&ev.req);
                if let State::Issued { dst, bytes, .. } | State::Frozen { dst, bytes, .. } = it.state {
                    self.release(dst, bytes);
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
                        if self.settled.insert(ev.req.clone()) {
                            ctx.evict(&ev.req);
                        }
                    }
                    AbortReason::NoCapacity | AbortReason::Precondition | AbortReason::DestKilled => {
                        if let Some(dl) = deadline {
                            self.fallback(ctx, &ev.req, it.src, it.max_output, dl);
                        }
                    }
                    _ => {}
                }
            }
        }
        self.plan(ctx, it.inst, false);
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
                if let Some(it) = self.items.remove(&r) {
                    if let State::Issued { dst, bytes, .. } | State::Frozen { dst, bytes, .. } = it.state {
                        self.release(dst, bytes);
                    }
                }
            }
        }
    }

    fn on_ready(&mut self, _ctx: &mut dyn Ctx, _inst: InstanceId) {}

    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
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
                self.plan(ctx, inst, false);
            }
            None => {}
        }
    }
}

#[cfg(test)]
#[path = "hybrid_tests.rs"]
mod tests;
