//! Deadline-scheduled and SLO-valued decode-migration policies (docs/design/migration.md
//! §4.3–§4.4) on the replica-keyed contract, sharing one executor:
//!
//! * [`HybridKind::Jit`] — `jit_hybrid` (§4.3): every running decode request of a noticed
//!   replica is planned in value-density order on one serial schedule per source worker back
//!   from `deadline − safety_s`; the lowest-density requests are pruned while the first start
//!   lies before the worker's `busy_until`; each kept request is migrated *just in time*, by a
//!   timer at its `start_k`, so requests that finish meanwhile never move.
//! * [`HybridKind::Admission`] — `admission_hybrid` (§4.4): only requests whose
//!   `value = ΔP_SLO + λ·ΔGPU_s` is positive are planned, ordered by `value / bytes`.
//! * [`HybridKind::Oracle`] — `oracle_admission` (§4.4), the labeled ORACLE reference: reads each
//!   request's target output length ([`Ctx::oracle_target_output_tokens`], granted by the driver
//!   to `oracle_*` policies only) and picks the best plan of a restricted class (every subset for
//!   K ≤ 8 in value-density order, plus every order for K ≤ 5) on a deterministic surrogate model
//!   of the noticed source. A clairvoyant *surrogate* reference within that class, not a proven
//!   upper bound: analysis keeps `oracle_*` out of c_F / Pareto / regret selection.
//!
//! The unit of a notice is the noticed *execution* (`on_member_notice` with a key). A packed
//! instance's k notices arrive one by one and are planned together once the last is in, and
//! re-planned together (one schedule per source worker, one deadline, one re-plan timer), as
//! the legacy per-instance notice was: planning them apart let one replica's re-plan prune
//! (and cancel) a queued copy because of its neighbour's later copies on the shared NIC. A later
//! member notice of an execution already planned re-plans it if its deadline is earlier. An
//! unassigned standby's notice only goes to the repair.
//!
//! Re-planning (all three): at the notice, on every `on_migration` event and every `replan_s`.
//! Frozen copies are never re-planned; queued ones may be withdrawn with `cancel_migration`.
//! Requests not migrated take the §4.4 rule (drain or replay with `p_finish`; the oracle uses
//! the true remaining length). Destinations follow §4.5: workers of healthy replicas of the role
//! ([`super::migrate::healthy_workers`]: serving, not draining, no member under notice), priced
//! by the flow model's projection [`Ctx::migration_after_projection`] (wait for the node, then
//! the copy) and charged on each destination rx link with the policy's own bytes of copies
//! issued whose flow has not started yet ([`Ctx::migration_copying`]).
//!
//! The policy keeps no network model of its own: when the node is free, how long the copies in
//! flight take and the load they put on destination links are all read from the flow model's
//! projections. Readings chosen where §4.3–§4.4 leave room are those of the legacy executor
//! (`crate::policy::hybrid`, readings 1–6): one schedule per source worker with
//! `max_concurrent_migrations_per_source = 1`; the notice prunes against `deadline − safety_s`, a
//! re-plan against `deadline − min(safety_s, one decode pass)`; `ΔGPU_s = (1 − P_inplace) · TP ·
//! prefill_estimate_s`; the oracle evaluates plans on a surrogate, not a forked engine; a copy
//! completing onto a noticed replica joins its plan; defaults `replan_s` = 2 s, λ = 0.
//!
//! The noticed replica is repaired in place through the shared [`Repair`]; its timers and this
//! executor's come from disjoint [`TagAlloc`] ranges.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use super::api::{
    AbortReason, Ctx, ExecutionKey, InstanceId, MigrationId, MigrationKind, MigrationReport, Phase,
    RecoveryPolicy, ReplicaLost, RequestId, Role, RunningView, Time, WorkerRef,
};
use super::migrate::{
    candidates, execution_serving, link_queued, pick_destination_by,
    settle_unstarted, sort_by_density, token_interval_s, Settled,
};
use super::repair::{resubmit_lost, Repair};
use crate::policy::hybrid::{
    admission_rank, delta_gpu_s, delta_p_slo, oracle_better, oracle_outcome, oracle_plans,
    p_inplace_of, OracleCand, SloInputs, ORACLE_MAX_K,
};
pub use crate::policy::hybrid::HybridKind;
use crate::policy::migrate::{
    deadline_schedule_by, prune_to_deadline_after, Candidate, MigrateParams, OutputSurvival,
    PolicyInputs, ITL_FALLBACK_S,
};
use crate::policy::tags::TagAlloc;
use crate::policy::ReplaceAt;

/// First tag of the executor's timers; the repair's count up from 1.
const TIMER_BASE: u64 = 1 << 32;

/// Bytes of a copy of `c` started at `start`: its context grown by one token per `itl` from now
/// (linear in context), as [`deadline_schedule_by`] assumes.
fn grown_bytes(c: &Candidate, itl: f64, now: Time, start: Time) -> u64 {
    let dn = if itl > 0.0 { ((start - now).max(0.0) / itl).ceil() } else { 0.0 };
    let n = f64::from(c.context_tokens.max(1));
    (c.bytes as f64 * (n + dn) / n) as u64
}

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
    key: ExecutionKey,
    max_output: u32,
    /// Oracle: fixed position in the chosen plan.
    rank: usize,
    state: State,
}

#[derive(Clone, Debug)]
struct Noticed {
    deadline: Time,
    role: Role,
    replan_timer: bool,
}

#[derive(Clone, Debug)]
enum Timer {
    /// Issue planned `req` of noticed `key`; every re-plan of `key` cancels these.
    Issue { req: RequestId, key: ExecutionKey },
    Replan { key: ExecutionKey },
}

/// The executor of `jit_hybrid`, `admission_hybrid` and `oracle_admission`.
pub struct Hybrid {
    kind: HybridKind,
    p: MigrateParams,
    survival: OutputSurvival,
    g: f64,
    r: Repair,
    notices: BTreeMap<ExecutionKey, Noticed>,
    /// Notices of a packed instance's executions received so far, planned together once the
    /// last of them arrives (as one notice per instance was).
    waiting: BTreeMap<InstanceId, Vec<ExecutionKey>>,
    items: BTreeMap<RequestId, Item>,
    /// Requests given a final decision (fallback or eviction), per noticed execution.
    settled: Settled,
    timers: TagAlloc<Timer>,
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
            r: Repair::with_tag_base(replace_at, 1),
            notices: BTreeMap::new(),
            waiting: BTreeMap::new(),
            items: BTreeMap::new(),
            settled: BTreeSet::new(),
            timers: TagAlloc::with_base(TIMER_BASE),
            cache: RefCell::new(BTreeMap::new()),
        }
    }

    fn timer(&mut self, ctx: &mut dyn Ctx, t: Time, what: Timer) {
        let at = t.max(ctx.now());
        self.timers.arm(ctx, at, what);
    }

    fn view(ctx: &dyn Ctx, src: WorkerRef, req: &RequestId) -> Option<RunningView> {
        ctx.worker_requests(src).into_iter().find(|r| &r.id == req)
    }

    /// When source worker `src`'s next copy (of a representative `bytes`) would start moving
    /// bytes, by the engine's admission rule projected by the flow model towards the probe
    /// destination (`now` if nothing is ahead). Per source worker: each has its own queue.
    fn busy_until(&self, ctx: &dyn Ctx, src: WorkerRef, role: Role, bytes: u64) -> Time {
        let now = ctx.now();
        self.probe(ctx, src, role, bytes)
            .and_then(|d| self.proj(ctx, bytes.max(1), src, d))
            .map_or(now, |p| p.0.max(now))
    }

    /// [`Hybrid::busy_until`] of each source worker of `cands`, probed with the bytes of its
    /// first candidate there (real bytes, never 0).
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
    /// per (execution, request); a request no longer on `src` is left alone.
    fn fallback(&mut self, ctx: &mut dyn Ctx, key: ExecutionKey, req: &RequestId, src: WorkerRef, max_output: u32, deadline: Time) {
        let Some(view) = Self::view(&*ctx, src, req) else { return };
        if !self.settled.insert((key, req.clone())) {
            return;
        }
        let itl = token_interval_s(&*ctx, src);
        let committed = view.committed_output;
        let d = deadline - ctx.now();
        let target = if self.kind == HybridKind::Oracle { ctx.oracle_target_output_tokens(req) } else { None };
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
    /// copy towards `probe` once started (0 without a probe).
    fn est(&self, ctx: &dyn Ctx, src: WorkerRef, probe: Option<WorkerRef>, bytes: u64) -> f64 {
        let flow = probe.and_then(|d| self.proj(ctx, bytes, src, d)).map_or(0.0, |p| p.1);
        self.p.migration_setup_s + flow
    }

    /// §4.5 destination: the soonest projected end of the copy (the wait for its source queue
    /// and for flows that starve it, then the flow).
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
            value_s: ctx.prefill_estimate_s(v.context_tokens, it.src).unwrap_or(f64::from(v.context_tokens)),
        })
    }

    /// §4.4 inputs of `c` (queue wait: the copies ahead of it in its source queue).
    fn slo_inputs(&self, ctx: &dyn Ctx, c: &Candidate, role: Role, deadline: Time, busy_until: Time) -> SloInputs {
        let now = ctx.now();
        let v = Self::view(ctx, c.src, &c.id);
        let itl = token_interval_s(ctx, c.src);
        let probe = self.probe(ctx, c.src, role, c.bytes);
        let committed = v.as_ref().map_or(0, |v| v.committed_output);
        let max_out = v.as_ref().map_or(u32::MAX, |v| v.max_output_tokens);
        SloInputs {
            since_commit_s: v.as_ref().and_then(|v| v.last_commit_t).map_or(0.0, |t| (now - t).max(0.0)),
            prefill_dst_s: ctx.prefill_estimate_s(c.context_tokens, probe.unwrap_or(c.src)).unwrap_or(c.value_s),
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

    /// The notice of executions `keys` (one, or the k width-1 replicas of a packed instance):
    /// their requests are selected and planned together, as one notice per instance was.
    fn on_notice_impl(&mut self, ctx: &mut dyn Ctx, keys: &[ExecutionKey], deadline: Time) {
        let Some(view) = keys.first().and_then(|k| ctx.replica(k.replica)) else { return };
        let role = view.role;
        let mut cands: Vec<Candidate> = Vec::new();
        let mut max_out: BTreeMap<RequestId, u32> = BTreeMap::new();
        let mut owner: BTreeMap<WorkerRef, ExecutionKey> = BTreeMap::new();
        for &key in keys {
            for src in ctx.workers(key.replica) {
                owner.insert(src, key);
                let held = ctx.worker_requests(src);
                max_out.extend(held.iter().map(|r| (r.id.clone(), r.max_output_tokens)));
                settle_unstarted(ctx, key, src, role, &held, deadline, self.p.safety_s, &mut self.settled);
                cands.extend(candidates(&*ctx, src));
            }
            self.notices.insert(key, Noticed { deadline, role, replan_timer: false });
        }
        sort_by_density(&mut cands);
        // One `busy_until` per source worker for the selection and the initial plan.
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
            let max_output = max_out.get(&c.id).copied().unwrap_or(u32::MAX);
            let key = owner[&c.src];
            self.items.insert(c.id.clone(), Item { src: c.src, key, max_output, rank, state: State::Pending });
        }
        for c in rest {
            let m = max_out.get(&c.id).copied().unwrap_or(u32::MAX);
            self.fallback(ctx, owner[&c.src], &c.id, c.src, m, deadline);
        }
        self.plan(ctx, keys, true, Some(busy));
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
            let since = v.as_ref().and_then(|v| v.last_commit_t).map_or(0.0, |t| (now - t).max(0.0));
            let prefill = ctx.prefill_estimate_s(c.context_tokens, probe.unwrap_or(c.src)).unwrap_or(c.value_s);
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
        let idx_of = |c: &Candidate| cands.iter().position(|x| x.id == c.id).unwrap_or(0);
        let mut best: Option<((u32, f64), u64, Vec<usize>)> = None;
        'plans: for plan in oracle_plans(cands.len()) {
            // One schedule per source worker, each sharing the deadline and starting no earlier
            // than that worker's `busy_until`, as `plan` does.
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
                Some((b, bb, _)) => {
                    oracle_better(out, *b, self.p.lambda) || (!oracle_better(*b, out, self.p.lambda) && bytes < *bb)
                }
            };
            if better {
                best = Some((out, bytes, plan));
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
    /// in flight is withdrawn (one the engine already aborted, its report pending, is not).
    fn unplan(&mut self, ctx: &mut dyn Ctx, req: &RequestId, deadline: Time) {
        let Some(it) = self.items.remove(req) else { return };
        if let State::Issued { id, .. } = it.state {
            if Self::view(&*ctx, it.src, req).is_some_and(|v| v.migrating) {
                ctx.cancel_migration(id);
            }
        }
        self.fallback(ctx, it.key, req, it.src, it.max_output, deadline);
    }

    /// The noticed executions planned together with `key`: those sharing a member instance
    /// with it (a packed instance's replicas), in key order.
    fn group(&self, ctx: &dyn Ctx, key: ExecutionKey) -> Vec<ExecutionKey> {
        let mut out = BTreeSet::from([key]);
        if let Some(v) = ctx.replica(key.replica) {
            for m in &v.members {
                out.extend(ctx.instance_replicas(m.instance).into_iter().filter(|k| self.notices.contains_key(k)));
            }
        }
        out.into_iter().collect()
    }

    /// Re-plans `key`'s group ([`Hybrid::group`]) together.
    fn replan(&mut self, ctx: &mut dyn Ctx, key: ExecutionKey) {
        let keys = self.group(&*ctx, key);
        self.plan(ctx, &keys, false, None);
    }

    /// Re-plan the pending and queued requests of noticed executions `keys` together (one
    /// schedule per source worker, one deadline, one re-plan timer): refresh, order, prune
    /// against the deadline (withdrawing pruned queued ones), then issue now or set issue timers.
    fn plan(&mut self, ctx: &mut dyn Ctx, keys: &[ExecutionKey], initial: bool, busy: Option<BTreeMap<WorkerRef, Time>>) {
        let keys: Vec<ExecutionKey> = keys
            .iter()
            .copied()
            .filter(|k| self.notices.contains_key(k) && execution_serving(&*ctx, *k))
            .collect();
        let Some(&lead) = keys.first() else { return };
        let mut n = self.notices[&lead].clone();
        n.deadline = keys.iter().map(|k| self.notices[k].deadline).fold(n.deadline, f64::min);
        let now = ctx.now();
        // Members: the planned requests whose copy has not begun. A frozen copy, or an issued one
        // whose flow has started, is never re-planned or withdrawn.
        let members: Vec<(RequestId, Item, Option<Candidate>)> = self
            .items
            .iter()
            .filter(|(r, it)| keys.contains(&it.key) && !matches!(it.state, State::Frozen { .. }) && !ctx.migration_copying(r))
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
                    let k = match self.kind {
                        HybridKind::Jit => c.density(),
                        HybridKind::Admission => {
                            let (chosen, k) = self.admission(&*ctx, &c, n.role, n.deadline, busy_at(c.src));
                            if !chosen {
                                // Its value is no longer positive (review M5): not migrated.
                                dropped.push(req.clone());
                                continue;
                            }
                            k
                        }
                        HybridKind::Oracle => -(it.rank as f64),
                    };
                    cands.push((c, k));
                }
                None => {
                    // Finished, or no longer decoding (preempted: holds no KV, cheap recompute).
                    if it.state == State::Pending {
                        self.items.remove(req);
                        let gone = Self::view(&*ctx, it.src, req).is_none();
                        if !gone && self.settled.insert((it.key, req.clone())) {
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
            probes.entry(c.src).or_insert_with(|| self.probe(&*ctx, c.src, n.role, c.bytes));
            itls.entry(c.src).or_insert_with(|| token_interval_s(&*ctx, c.src));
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
            let margin = if initial { self.p.safety_s } else { self.p.safety_s.min(pass_s).max(0.0) };
            let mut by_src: BTreeMap<WorkerRef, Vec<Candidate>> = BTreeMap::new();
            for cd in cands {
                by_src.entry(cd.src).or_default().push(cd);
            }
            let (mut kept, mut pruned, mut starts) = (Vec::new(), Vec::new(), Vec::new());
            for (w, group) in by_src {
                let (k, p, s) = prune_to_deadline_after(group, now, busy_at(w), n.deadline, margin, &itl_of, &est);
                let s = if initial { s } else { deadline_schedule_by(&k, now, n.deadline, self.p.safety_s, &itl_of, &est) };
                kept.extend(k);
                pruned.extend(p);
                starts.extend(s);
            }
            (kept, pruned, starts)
        };
        for c in pruned {
            self.unplan(ctx, &c.id, n.deadline);
        }
        // This plan supersedes the issue timers of the previous one.
        self.timers.cancel_where(|t| matches!(t, Timer::Issue { key: k, .. } if keys.contains(k)));
        let mut pending = false;
        for (c, start) in kept.into_iter().zip(starts) {
            if self.items.get(&c.id).map(|it| it.state) != Some(State::Pending) {
                continue;
            }
            if start <= now {
                self.issue(ctx, &c.id);
            } else {
                pending = true;
                let key = self.items[&c.id].key;
                self.timer(ctx, start, Timer::Issue { req: c.id.clone(), key });
            }
        }
        let replan_at = now + self.p.replan_s;
        if pending && replan_at.is_finite() && replan_at < n.deadline && !n.replan_timer {
            if let Some(ns) = self.notices.get_mut(&lead) {
                ns.replan_timer = true;
            }
            self.timer(ctx, replan_at, Timer::Replan { key: lead });
        }
    }

    /// Migrate planned `req` now to the §4.5 destination, or give it the fallback.
    fn issue(&mut self, ctx: &mut dyn Ctx, req: &RequestId) {
        let Some(it) = self.items.get(req).cloned() else { return };
        let Some(n) = self.notices.get(&it.key).cloned() else { return };
        let Some(c) = Self::refresh(&*ctx, req, &it) else {
            // Finished, or preempted (no KV: replay it now, as `plan` does).
            self.items.remove(req);
            let gone = Self::view(&*ctx, it.src, req).is_none();
            if !gone && self.settled.insert((it.key, req.clone())) {
                ctx.evict(req);
            }
            return;
        };
        let queued = link_queued(&*ctx, n.role, &self.dst_ledger(&*ctx));
        match self.pick(&*ctx, it.src, n.role, c.bytes, c.need_blocks, &queued) {
            Some(dst) => {
                let id = ctx.migrate(req, dst);
                if let Some(x) = self.items.get_mut(req) {
                    x.state = State::Issued { id, dst, bytes: c.bytes };
                }
            }
            None => {
                self.items.remove(req);
                self.fallback(ctx, it.key, req, it.src, it.max_output, n.deadline);
            }
        }
    }

    /// Bytes towards each destination worker that the flow model cannot see yet: copies issued
    /// whose flow has not started. A started flow is in the flow model's projections, so it is
    /// never charged twice.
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

    /// A migration completed onto `dst`: if `dst`'s replica is noticed (its notice came while
    /// the copy was in flight), the request joins that execution's plan.
    fn adopt(&mut self, ctx: &mut dyn Ctx, req: &RequestId, dst: WorkerRef, role: Role) -> Option<ExecutionKey> {
        // `dst`'s replica is under notice, so it is not among the healthy ones: search them all.
        let key = ctx
            .role_replicas(role)
            .into_iter()
            .find(|v| ctx.workers(v.key.replica).contains(&dst))
            .map(|v| v.key)?;
        let n = self.notices.get(&key)?.clone();
        let v = Self::view(&*ctx, dst, req)?;
        let item = Item { src: dst, key, max_output: v.max_output_tokens, rank: usize::MAX, state: State::Pending };
        if self.kind == HybridKind::Oracle {
            // The oracle's own selection: a request finishing in place by the deadline stays,
            // and one whose replay beats its copy is replayed (the fallback).
            if let Some(c) = Self::refresh(&*ctx, req, &item) {
                let busy = self.busy_of(&*ctx, std::slice::from_ref(&c), n.role);
                let (planned, _) = self.oracle_select(&*ctx, vec![c], n.role, n.deadline, &busy);
                if planned.is_empty() {
                    self.fallback(ctx, key, req, dst, v.max_output_tokens, n.deadline);
                    return None;
                }
            }
        }
        self.items.insert(req.clone(), item);
        Some(key)
    }
}

impl RecoveryPolicy for Hybrid {
    fn name(&self) -> &'static str {
        self.kind.name()
    }

    fn on_member_notice(&mut self, ctx: &mut dyn Ctx, execution: Option<ExecutionKey>, inst: InstanceId, deadline: Time) {
        self.cache.borrow_mut().clear();
        // Plan the replacement first: the plan names the execution that is still serving.
        self.r.on_member_notice(ctx, execution, inst);
        let Some(key) = execution else { return };
        if !execution_serving(&*ctx, key) {
            return;
        }
        match self.notices.get_mut(&key) {
            // Another member of a wide replica: an earlier deadline tightens the plan.
            Some(n) => {
                if deadline < n.deadline {
                    n.deadline = deadline;
                    self.replan(ctx, key);
                }
            }
            None => {
                // A packed instance's replicas are noticed one by one (`ReplicaId` order): plan
                // them together once the last serving one is in.
                let got = self.waiting.entry(inst).or_default();
                if !got.contains(&key) {
                    got.push(key);
                }
                let expected: Vec<ExecutionKey> = ctx
                    .instance_replicas(inst)
                    .into_iter()
                    .filter(|k| execution_serving(&*ctx, *k) && !self.notices.contains_key(k))
                    .collect();
                let got = &self.waiting[&inst];
                if expected.iter().all(|k| got.contains(k)) {
                    let keys = self.waiting.remove(&inst).unwrap_or_default();
                    self.on_notice_impl(ctx, &keys, deadline);
                }
            }
        }
    }

    fn on_migration(&mut self, ctx: &mut dyn Ctx, ev: &MigrationReport) {
        self.cache.borrow_mut().clear();
        let Some(it) = self.items.get(&ev.req).cloned() else { return };
        let ours = match it.state {
            State::Issued { id, .. } | State::Frozen { id } => id == ev.id,
            State::Pending => false,
        };
        if !ours {
            return;
        }
        let notice = self.notices.get(&it.key).cloned();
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
                if let (MigrationKind::Completed { .. }, Some(n)) = (ev.kind, &notice) {
                    adopted = self.adopt(ctx, &ev.req, ev.dst, n.role);
                }
            }
        }
        if let MigrationKind::Aborted { reason, .. } = ev.kind {
            let src_noticed = notice.is_some() && execution_serving(&*ctx, it.key);
            let in_engine = ctx
                .request_progress(&ev.req)
                .is_some_and(|q| q.instance.is_some() && !q.buffered_failed);
            if src_noticed && in_engine {
                match reason {
                    AbortReason::Preempted => {
                        if Self::view(&*ctx, it.src, &ev.req).is_some() && self.settled.insert((it.key, ev.req.clone())) {
                            ctx.evict(&ev.req);
                        }
                    }
                    AbortReason::NoCapacity | AbortReason::Precondition | AbortReason::DestKilled => {
                        if let Some(n) = &notice {
                            self.fallback(ctx, it.key, &ev.req, it.src, it.max_output, n.deadline);
                        }
                    }
                    _ => {}
                }
            }
        }
        self.replan(ctx, it.key);
        if let Some(k) = adopted.filter(|&k| !self.group(&*ctx, it.key).contains(&k)) {
            self.replan(ctx, k);
        }
    }

    fn on_replica_lost(&mut self, ctx: &mut dyn Ctx, lost: &ReplicaLost) {
        self.cache.borrow_mut().clear();
        resubmit_lost(ctx, lost);
        self.r.on_replica_lost(ctx, lost);
        if let Some(f) = lost.failed_execution {
            if self.notices.remove(&f).is_some() {
                self.items.retain(|_, it| it.key != f);
            }
            self.settled.retain(|(k, _)| *k != f);
            self.timers.cancel_where(|t| match t {
                Timer::Issue { key, .. } | Timer::Replan { key } => *key == f,
            });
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
        self.cache.borrow_mut().clear();
        if self.r.on_timer(ctx, tag) {
            return;
        }
        match self.timers.take(tag) {
            Some(Timer::Issue { req, key }) => {
                let live = self.notices.contains_key(&key);
                if live && self.items.get(&req).is_some_and(|it| it.state == State::Pending) {
                    self.issue(ctx, &req);
                }
            }
            Some(Timer::Replan { key }) => {
                if let Some(n) = self.notices.get_mut(&key) {
                    n.replan_timer = false;
                }
                self.replan(ctx, key);
            }
            None => {}
        }
    }
}

