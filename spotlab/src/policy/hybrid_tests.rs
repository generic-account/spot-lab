//! Unit tests of the §4.3–§4.4 policies: the pure decision pieces at their edges, and the
//! executor against a scripted [`Ctx`].

use std::collections::BTreeMap;

use spotlab_core::{
    Endpoint, InstanceSlot, InstanceView, KeyNs, LaunchOutcome, LaunchRequest, Market,
    MigrationId, PoolKey, RequestProgress,
};

use inference_lab::kv_cache::{EdgeId, FlowClass, Flows, Owner, PendingFlow};

use super::super::migrate::{deadline_schedule, handoff_estimate_s, pick_destination, prune_to_deadline_after};
use super::*;

// ---------------------------------------------------------------------------------------------
// Pure pieces

fn cand(id: &str, src: u32, n: u32, bytes: u64, value: f64) -> Candidate {
    Candidate {
        id: RequestId(id.into()),
        src: WorkerRef(src),
        context_tokens: n,
        bytes,
        need_blocks: 1,
        value_s: value,
    }
}

#[test]
fn deadline_exactly_at_the_last_start_is_kept() {
    // 1 GB/s, no growth; a 2 s copy into a window of exactly 2 s (deadline 3, safety 1).
    let est = |b: u64| b as f64 / 1e9;
    let c = vec![cand("a", 0, 1000, 2_000_000_000, 1.0)];
    let s = deadline_schedule(&c, 0.0, 3.0, 1.0, 0.0, &est);
    assert_eq!(s, vec![0.0]);
    let (kept, pruned, starts) =
        prune_to_deadline_after(c.clone(), 0.0, 0.0, 3.0, 1.0, &|_| 0.0, &|_, b| est(b));
    assert_eq!((kept.len(), pruned.len(), starts), (1, 0, vec![0.0]));
    // One nanosecond less and it is pruned.
    let (kept, pruned, _) =
        prune_to_deadline_after(c, 0.0, 0.0, 3.0 - 1e-9, 1.0, &|_| 0.0, &|_, b| est(b));
    assert_eq!((kept.len(), pruned.len()), (0, 1));
}

#[test]
fn frozen_copies_ahead_push_the_first_start_back() {
    let est = |b: u64| b as f64 / 1e9;
    let c = vec![cand("a", 0, 1000, 1_000_000_000, 2.0), cand("b", 0, 1000, 1_000_000_000, 1.0)];
    // Deadline 5, safety 1: starts 2 and 3. With the NIC busy until 2.5 the second goes.
    let (kept, pruned, starts) =
        prune_to_deadline_after(c.clone(), 0.0, 0.0, 5.0, 1.0, &|_| 0.0, &|_, b| est(b));
    assert_eq!((kept.len(), starts), (2, vec![2.0, 3.0]));
    assert!(pruned.is_empty());
    let (kept, pruned, starts) =
        prune_to_deadline_after(c, 0.0, 2.5, 5.0, 1.0, &|_| 0.0, &|_, b| est(b));
    assert_eq!((kept[0].id.0.as_str(), starts), ("a", vec![3.0]));
    assert_eq!(pruned[0].id.0, "b", "the lowest density goes first");
}

#[test]
fn p_inplace_of_a_request_finishing_before_the_deadline() {
    let s = OutputSurvival::from_lengths(vec![100, 200, 300, 400]);
    // 100 tokens committed, max 150: it ends (truncated) within 60 tokens' time.
    assert_eq!(p_inplace_of(&s, 100, 150, 0.01, 0.6), 1.0);
    // 200 tokens of time: P(L > 300 | L > 100) = 1/3 → P_inplace = 2/3.
    assert!((p_inplace_of(&s, 100, 1000, 0.01, 2.005) - 2.0 / 3.0).abs() < 1e-12);
    // Zero time left (deadline at now): only a request already at its max finishes.
    assert_eq!(p_inplace_of(&s, 100, 1000, 0.01, 0.0), 0.0);
    assert_eq!(p_inplace_of(&s, 100, 100, 0.01, 0.0), 1.0);
}

fn slo(since: f64, prefill: f64, wait: f64, est: f64, p_in: f64) -> SloInputs {
    SloInputs {
        since_commit_s: since,
        prefill_dst_s: prefill,
        queue_wait_s: wait,
        est_s: est,
        itl_s: 0.02,
        p_inplace: p_in,
    }
}

#[test]
fn delta_p_slo_edges() {
    let g = 1.0;
    // Recompute misses g, migration meets it: ΔP = 1 − P_inplace.
    assert!((delta_p_slo(&slo(0.01, 2.0, 0.0, 0.5, 0.25), g) - 0.75).abs() < 1e-12);
    // Recompute meets g too: nothing to gain.
    assert_eq!(delta_p_slo(&slo(0.01, 0.5, 0.0, 0.5, 0.0), g), 0.0);
    // The migration misses g (queue wait behind frozen copies): ΔP = −1.
    assert_eq!(delta_p_slo(&slo(0.01, 0.5, 0.6, 0.5, 0.0), g), -1.0);
    // Exactly at g counts as met.
    assert_eq!(delta_p_slo(&slo(0.0, 2.0, 0.0, 0.98, 0.0), g), 1.0);
    // A request sure to finish in place: never worth moving on SLO grounds.
    assert_eq!(delta_p_slo(&slo(0.01, 2.0, 0.0, 0.5, 1.0), g), 0.0);
    // No gap SLO (g = ∞): every path meets it.
    assert_eq!(delta_p_slo(&slo(0.01, 2.0, 0.0, 0.5, 0.0), f64::INFINITY), 0.0);
}

#[test]
fn admission_rank_by_lambda() {
    // λ = 0: pure SLO, only positive ΔP selected, ordered per byte.
    assert_eq!(admission_rank(0.0, 5.0, 100, 0.0), (false, 0.0));
    assert_eq!(admission_rank(1.0, 5.0, 100, 0.0), (true, 0.01));
    assert!(!admission_rank(-1.0, 5.0, 100, 0.0).0);
    // λ > 0 can outweigh a negative ΔP.
    assert!(admission_rank(-1.0, 5.0, 100, 0.5).0);
    // λ = ∞: pure work (migrate_all's density), every candidate with work selected.
    assert_eq!(admission_rank(-1.0, 5.0, 100, f64::INFINITY), (true, 0.05));
    assert!(!admission_rank(1.0, 0.0, 100, f64::INFINITY).0);
}

#[test]
fn oracle_plan_class_sizes() {
    assert_eq!(oracle_plans(0), vec![Vec::<usize>::new()]);
    assert_eq!(oracle_plans(2).len(), 5); // {}, 0, 01, 1, 10
    assert_eq!(oracle_plans(5).len(), 326);
    assert_eq!(oracle_plans(6).len(), 64);
    assert_eq!(oracle_plans(8).len(), 256);
    // Beyond 5 every plan keeps density order.
    assert!(oracle_plans(6).iter().all(|p| p.windows(2).all(|w| w[0] < w[1])));
}

#[test]
fn oracle_outcome_uses_true_lengths() {
    let c = |remaining, replay_gap_s| OracleCand {
        remaining,
        itl_s: 0.01,
        gpu_s: 1.0,
        replay_gap_s,
    };
    // 0 finishes in place in 1 s; 1 needs 100 s (deadline 10); a replay of 1 misses g = 0.5.
    let cands = vec![c(100, 2.0), c(10_000, 2.0)];
    let est = |_, _| 0.2;
    let none = oracle_outcome(&cands, &[], &[], &est, 0.0, 10.0, 0.5);
    assert_eq!(none, (1, 1.0));
    let mig1 = oracle_outcome(&cands, &[1], &[5.0], &est, 0.0, 10.0, 0.5);
    assert_eq!(mig1, (2, 2.0));
    // Migrating 0 too: it finishes before its start (never moves), so no change in outcome.
    let both = oracle_outcome(&cands, &[0, 1], &[4.0, 5.0], &est, 0.0, 10.0, 0.5);
    assert_eq!(both, (2, 2.0));
    // A copy slower than g misses the SLO but still saves the recompute.
    let slow = |_, _| 0.6;
    assert_eq!(oracle_outcome(&cands, &[1], &[5.0], &slow, 0.0, 10.0, 0.5), (1, 2.0));
    assert!(oracle_better(mig1, none, 0.0));
    assert!(!oracle_better(both, mig1, 0.0));
    assert!(oracle_better((1, 5.0), (2, 1.0), f64::INFINITY));
    assert!(!oracle_better((1, 5.0), (2, 1.0), 0.1));
}

// ---------------------------------------------------------------------------------------------
// Executor against a scripted Ctx

/// Instance i has workers listed in `workers[i]`; instance 0 is the noticed source.
#[derive(Default)]
struct Mock {
    now: Time,
    insts: Vec<InstanceView>,
    workers: BTreeMap<InstanceId, Vec<WorkerRef>>,
    reqs: BTreeMap<WorkerRef, Vec<RunningView>>,
    free_blocks: BTreeMap<WorkerRef, u64>,
    free_slots: BTreeMap<WorkerRef, u32>,
    /// rx rate of each destination worker, B/s.
    rate: BTreeMap<WorkerRef, f64>,
    bytes: BTreeMap<RequestId, u64>,
    targets: BTreeMap<RequestId, u32>,
    /// Prefill seconds per token.
    prefill_per_tok: f64,
    step_s: f64,
    /// GPUs per worker (`None`: unknown).
    gpus: Option<u32>,
    /// Prompt length per request (`request_progress`).
    inputs: BTreeMap<RequestId, u32>,
    /// KV bytes per token (`kv_bytes_for_tokens`).
    kv_per_tok: Option<u64>,
    /// The source NIC carries a frozen copy that `flow_estimate_s` would queue a new copy
    /// behind (edf: rate 0); `migration_after_estimate_s` leaves it out.
    nic_busy: bool,
    /// The flow model's projection (`migration_after_projection`): when the source node's tx,
    /// and each destination instance's rx, is free for a new copy (scripted by a test).
    tx_free_at: Time,
    rx_free_at: BTreeMap<InstanceId, Time>,
    /// Per source worker (its own replica queue): when it is free for a new copy.
    tx_free_w: BTreeMap<WorkerRef, Time>,
    /// Issued migrations whose flow has started (`migration_copying`).
    copying: Vec<RequestId>,
    /// A real IL flow model behind `migration_after_projection` (instead of `tx_free_at` /
    /// `rx_free_at`): each instance's (tx, rx) NIC edges; the source queue has one slot and its
    /// copies in flight are the `rec:mig:` flows.
    flows: Option<(Flows, BTreeMap<InstanceId, (EdgeId, EdgeId)>)>,
    // Recorded actions.
    migrates: Vec<(RequestId, WorkerRef)>,
    cancels: Vec<MigrationId>,
    evicts: Vec<RequestId>,
    timers: Vec<(Time, u64)>,
    next_mig: u64,
}

fn view(i: u64, noticed: Option<Time>) -> InstanceView {
    InstanceView {
        id: InstanceId(i),
        slot: InstanceSlot {
            instance: InstanceId(i),
            pool: PoolKey::new("t1", "z1", Market::Spot).unwrap(),
            key_ns: KeyNs::Active(Role::Aggregated),
            slot: i as u32,
            age_s: 0.0,
        },
        market: Market::Spot,
        state: LifecycleState::Serving,
        notice_deadline: noticed,
        standby: false,
        weights_resident: false,
        queued: 0,
        running: 0,
        kv_used_frac: 0.0,
        launched_s: 0.0,
        draining_since: None,
    }
}

fn running(id: &str, n: u32, committed: u32, last: Time) -> RunningView {
    RunningView {
        id: RequestId(id.into()),
        context_tokens: n,
        committed_output: committed,
        last_commit_t: Some(last),
        phase: Phase::Decode,
        max_output_tokens: 100_000,
        migrating: false,
    }
}

impl Mock {
    /// Source instance 0 (worker 0, noticed at `now` with `deadline`), destinations: instance
    /// 1 (workers 1, 2: one NIC) and instance 2 (worker 3); 1 GB/s each, 1 s/1000 prefill tokens.
    fn new(deadline: Time) -> Mock {
        let mut m = Mock {
            prefill_per_tok: 1e-3,
            step_s: 0.01,
            ..Mock::default()
        };
        m.insts = vec![view(0, Some(deadline)), view(1, None), view(2, None)];
        m.workers.insert(InstanceId(0), vec![WorkerRef(0)]);
        m.workers.insert(InstanceId(1), vec![WorkerRef(1), WorkerRef(2)]);
        m.workers.insert(InstanceId(2), vec![WorkerRef(3)]);
        for w in 1..=3 {
            m.free_blocks.insert(WorkerRef(w), 10_000);
            m.free_slots.insert(WorkerRef(w), 64);
            m.rate.insert(WorkerRef(w), 1e9);
        }
        m
    }

    fn add(&mut self, r: RunningView, bytes: u64) {
        self.bytes.insert(r.id.clone(), bytes);
        self.reqs.entry(WorkerRef(0)).or_default().push(r);
    }

    fn remove(&mut self, id: &str) {
        for v in self.reqs.values_mut() {
            v.retain(|r| r.id.0 != id);
        }
    }

    fn migrated(&self) -> Vec<&str> {
        self.migrates.iter().map(|m| m.0 .0.as_str()).collect()
    }

    fn evicted(&self) -> Vec<&str> {
        self.evicts.iter().map(|r| r.0.as_str()).collect()
    }

    fn worker_inst(&self, w: WorkerRef) -> Option<InstanceId> {
        self.workers.iter().find(|(_, ws)| ws.contains(&w)).map(|(i, _)| *i)
    }
}

impl Ctx for Mock {
    fn now(&self) -> Time {
        self.now
    }
    fn instances(&self) -> Vec<InstanceView> {
        self.insts.clone()
    }
    fn instance(&self, id: InstanceId) -> Option<InstanceView> {
        self.insts.iter().find(|v| v.id == id).cloned()
    }
    fn request_progress(&self, r: &RequestId) -> Option<RequestProgress> {
        let w = self.reqs.iter().find(|(_, v)| v.iter().any(|x| &x.id == r))?.0;
        Some(RequestProgress {
            id: r.clone(),
            unit: spotlab_core::UnitId(r.0.clone()),
            release_t: 0.0,
            input_tokens: self.inputs.get(r).copied().unwrap_or(0),
            committed_output_tokens: 0,
            first_token_t: None,
            attempts: 1,
            instance: self.worker_inst(*w),
            buffered_failed: false,
            last_commit_t: None,
        })
    }
    fn flow_estimate_s(&self, bytes: u64, _src: &Endpoint, dst: &Endpoint) -> Option<f64> {
        let Endpoint::Worker(d) = dst else { return None };
        if self.nic_busy {
            return Some(f64::INFINITY);
        }
        Some(bytes as f64 / self.rate.get(d)?)
    }
    fn migration_after_estimate_s(&self, bytes: u64, _src: WorkerRef, dst: WorkerRef) -> Option<f64> {
        Some(bytes as f64 / self.rate.get(&dst)?)
    }
    fn migration_after_projection(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<(Time, f64)> {
        if let Some((f, nics)) = &self.flows {
            let (tx, _) = nics[&self.worker_inst(src)?];
            let (_, rx) = nics[&self.worker_inst(dst)?];
            let p = PendingFlow {
                path: vec![tx, rx],
                bytes: bytes as f64,
                latency: 0.0,
                cap: None,
                class: FlowClass::Rec,
                deadline: None,
            };
            let a = f.project_admission(&|id| id.starts_with("rec:mig:"), 1, &[p])[0];
            return Some(crate::driver::ctx::admitted_projection(a, 0.0));
        }
        let rx = self.worker_inst(dst).and_then(|i| self.rx_free_at.get(&i)).copied();
        let txw = self.tx_free_w.get(&src).copied().unwrap_or(0.0);
        let start = self.now.max(self.tx_free_at).max(txw).max(rx.unwrap_or(0.0));
        Some((start, self.migration_after_estimate_s(bytes, src, dst)?))
    }
    fn migration_copying(&self, req: &RequestId) -> bool {
        self.copying.contains(req)
    }
    fn worker_gpus(&self, _: WorkerRef) -> Option<u32> {
        self.gpus
    }
    fn kv_bytes_for_tokens(&self, _: WorkerRef, tokens: u32) -> Option<u64> {
        self.kv_per_tok.map(|b| b * u64::from(tokens))
    }
    fn drain(&mut self, _: InstanceId) {}
    fn kill_workers(&mut self, _: InstanceId) {}
    fn terminate(&mut self, _: InstanceId) {}
    fn launch(&mut self, _: LaunchRequest) -> LaunchOutcome {
        LaunchOutcome::Unavailable { until: f64::INFINITY }
    }
    fn promote_standby(&mut self, _: InstanceId) {}
    fn resubmit(&mut self, _: &[RequestId], _: Time) {}
    fn drop_requests(&mut self, _: &[RequestId]) {}
    fn set_timer(&mut self, t: Time, tag: u64) {
        assert!(t >= self.now, "timer in the past");
        self.timers.push((t, tag));
    }
    fn note(&mut self, _: spotlab_core::PolicyNote) {}
    fn workers(&self, inst: InstanceId) -> Vec<WorkerRef> {
        self.workers.get(&inst).cloned().unwrap_or_default()
    }
    fn worker_requests(&self, w: WorkerRef) -> Vec<RunningView> {
        self.reqs.get(&w).cloned().unwrap_or_default()
    }
    fn worker_free_blocks(&self, w: WorkerRef) -> Option<u64> {
        self.free_blocks.get(&w).copied()
    }
    fn worker_free_seq_slots(&self, w: WorkerRef) -> Option<u32> {
        self.free_slots.get(&w).copied()
    }
    fn migration_blocks(&self, req: &RequestId) -> Option<u64> {
        self.bytes.get(req).map(|_| 10)
    }
    fn migration_bytes(&self, req: &RequestId) -> Option<u64> {
        self.bytes.get(req).copied()
    }
    fn prefill_estimate_s(&self, tokens: u32, _: WorkerRef) -> Option<f64> {
        Some(f64::from(tokens) * self.prefill_per_tok)
    }
    fn decode_step_estimate_s(&self, _: WorkerRef) -> Option<f64> {
        Some(self.step_s)
    }
    fn expected_commits_per_pass(&self, _: WorkerRef) -> Option<f64> {
        Some(1.0)
    }
    fn migrate(&mut self, req: &RequestId, dst: WorkerRef) -> MigrationId {
        self.migrates.push((req.clone(), dst));
        for v in self.reqs.values_mut() {
            for r in v.iter_mut().filter(|r| &r.id == req) {
                r.migrating = true;
            }
        }
        if let Some(f) = self.free_slots.get_mut(&dst) {
            *f -= 1;
        }
        self.next_mig += 1;
        MigrationId(self.next_mig - 1)
    }
    fn cancel_migration(&mut self, id: MigrationId) {
        self.cancels.push(id);
    }
    fn evict(&mut self, req: &RequestId) {
        self.evicts.push(req.clone());
    }
    fn oracle_target_output_tokens(&self, req: &RequestId) -> Option<u32> {
        self.targets.get(req).copied()
    }
}

fn policy(kind: HybridKind, p: MigrateParams, g: f64, survival: Vec<u32>) -> Hybrid {
    let inputs = PolicyInputs {
        output_survival: OutputSurvival::from_lengths(survival),
        max_gap_g_s: g,
    };
    Hybrid::new(kind, p, ReplaceAt::Kill, &inputs)
}

fn params(safety: f64) -> MigrateParams {
    MigrateParams {
        safety_s: safety,
        migration_setup_s: 0.0,
        replan_s: f64::INFINITY,
        ..MigrateParams::default()
    }
}

/// Pending timer times, ascending, to 10 ms (the schedule's one-token growth refinement).
fn times(m: &Mock) -> Vec<f64> {
    let mut ts: Vec<f64> = m.timers.iter().map(|t| (t.0 * 100.0).round() / 100.0).collect();
    ts.sort_by(f64::total_cmp);
    ts
}

/// Fire the earliest pending timer at its time.
fn fire_next(h: &mut Hybrid, m: &mut Mock) -> bool {
    m.timers.sort_by(|a, b| a.0.total_cmp(&b.0));
    if m.timers.is_empty() {
        return false;
    }
    let (t, tag) = m.timers.remove(0);
    m.now = t;
    h.on_timer(m, tag);
    true
}

#[test]
fn jit_issues_each_migration_at_its_start() {
    // Deadline 10, safety 1: copies of 2 s and 1 s end at 9 → starts 6 (a, denser) ...
    let mut m = Mock::new(10.0);
    m.step_s = 1e9; // no context growth while waiting
    m.add(running("a", 4000, 10, 0.0), 2_000_000_000); // density 4/2e9
    m.add(running("b", 1000, 10, 0.0), 1_000_000_000); // density 1/1e9
    let mut h = policy(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 10.0);
    assert!(m.migrates.is_empty(), "nothing issued before its start");
    assert_eq!(times(&m), vec![6.0, 8.0], "a: [6, 8], b: [8, 9]");
    assert!(fire_next(&mut h, &mut m));
    assert_eq!(m.migrated(), vec!["a"]);
    assert!(fire_next(&mut h, &mut m));
    assert_eq!(m.migrated(), vec!["a", "b"]);
    assert!(m.evicts.is_empty());
}

#[test]
fn jit_never_moves_a_request_that_finished_before_its_start() {
    let mut m = Mock::new(10.0);
    m.step_s = 1e9;
    m.add(running("a", 1000, 10, 0.0), 1_000_000_000);
    let mut h = policy(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 10.0);
    assert_eq!(m.timers.len(), 1);
    m.remove("a"); // completed in place
    fire_next(&mut h, &mut m);
    assert!(m.migrates.is_empty() && m.evicts.is_empty());
}

#[test]
fn jit_tight_deadline_issues_now_and_prunes_the_rest() {
    // Window 2 s (deadline 3, safety 1): a (2 s) fits starting now; b does not.
    let mut m = Mock::new(3.0);
    m.step_s = 1e9;
    m.add(running("a", 4000, 10, 0.0), 2_000_000_000);
    m.add(running("b", 1000, 10, 0.0), 1_000_000_000);
    let mut h = policy(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 3.0);
    assert_eq!(m.migrated(), vec!["a"], "start == now: issued at once");
    // b falls back: an empty survival takes it to continue → P_inplace 0 → replay now.
    assert_eq!(m.evicted(), vec!["b"]);
    assert!(m.timers.is_empty());
}

#[test]
fn zero_lead_notice_falls_back_for_everything() {
    let mut m = Mock::new(0.0);
    m.add(running("a", 1000, 10, 0.0), 1_000_000_000);
    // Every sampled length (12) exceeds its 10 committed tokens and no time is left
    // (⌊0/itl⌋ = 0 tokens): P_inplace = 0 → replayed now.
    let s = vec![12; 10];
    let mut h = policy(HybridKind::Jit, params(0.0), f64::INFINITY, s);
    h.on_notice(&mut m, InstanceId(0), 0.0);
    assert!(m.migrates.is_empty());
    assert_eq!(m.evicted(), vec!["a"]);
}

#[test]
fn zero_capacity_destinations_fall_back() {
    let mut m = Mock::new(3.0);
    m.step_s = 1e9;
    m.add(running("a", 1000, 10, 0.0), 1_000_000_000);
    for w in 1..=3 {
        m.free_blocks.insert(WorkerRef(w), 0);
    }
    let mut h = policy(HybridKind::Jit, params(0.0), f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 3.0);
    // Scheduled with a probe-less estimate (start 3 − setup... = now + 3), issued at its
    // timer, where no destination holds it: fallback.
    while fire_next(&mut h, &mut m) {}
    assert!(m.migrates.is_empty());
    assert_eq!(m.evicted(), vec!["a"]);
    // No free sequence slot behaves the same.
    let mut m = Mock::new(3.0);
    m.step_s = 1e9;
    m.add(running("a", 1000, 10, 0.0), 1_000_000_000);
    for w in 1..=3 {
        m.free_slots.insert(WorkerRef(w), 0);
    }
    let mut h = policy(HybridKind::Jit, params(0.0), f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 3.0);
    while fire_next(&mut h, &mut m) {}
    assert!(m.migrates.is_empty());
    assert_eq!(m.evicted(), vec!["a"]);
}

#[test]
fn queued_bytes_are_charged_to_every_worker_on_the_dst_link() {
    let mut m = Mock::new(100.0);
    // Instance 2's NIC is half as fast: an idle link prefers instance 1.
    m.rate.insert(WorkerRef(3), 0.5e9);
    let mut inflight = BTreeMap::new();
    let none = link_queued(&m, &inflight);
    assert!(none.is_empty());
    assert_eq!(
        pick_destination(&m, WorkerRef(0), Role::Aggregated, 1_000_000_000, 1, &none),
        Some(WorkerRef(1))
    );
    // 3 GB already heading to worker 1: worker 2 shares its NIC, so it is charged too, and the
    // slower but idle instance 2 now finishes first (2 s vs 4 s).
    inflight.insert(WorkerRef(1), 3_000_000_000);
    let q = link_queued(&m, &inflight);
    assert_eq!(q.get(&WorkerRef(2)), Some(&3_000_000_000));
    assert_eq!(q.get(&WorkerRef(3)), None);
    assert_eq!(
        pick_destination(&m, WorkerRef(0), Role::Aggregated, 1_000_000_000, 1, &q),
        Some(WorkerRef(3))
    );
    // Charging only the worker itself would wrongly pick worker 2.
    assert_eq!(
        pick_destination(&m, WorkerRef(0), Role::Aggregated, 1_000_000_000, 1, &inflight),
        Some(WorkerRef(2))
    );
}

#[test]
fn hybrid_spreads_same_callback_issues_over_dst_links() {
    // Both copies start now (window just fits two 1 s copies in sequence? no: one serial
    // schedule) — issue a, then b at its timer: b sees a's bytes on instance 1's link.
    let mut m = Mock::new(4.0);
    m.step_s = 1e9;
    m.add(running("a", 2000, 10, 0.0), 1_000_000_000);
    m.add(running("b", 1000, 10, 0.0), 1_000_000_000);
    let mut h = policy(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 4.0);
    while fire_next(&mut h, &mut m) {}
    assert_eq!(m.migrates.len(), 2);
    let i1 = |w: WorkerRef| w == WorkerRef(1) || w == WorkerRef(2);
    assert!(i1(m.migrates[0].1));
    assert_eq!(m.migrates[1].1, WorkerRef(3), "instance 1's link is loaded: {:?}", m.migrates);
}

#[test]
fn replan_withdraws_a_queued_migration_pushed_past_the_deadline() {
    let mut m = Mock::new(4.0);
    m.step_s = 1e9;
    m.add(running("a", 4000, 10, 0.0), 1_000_000_000);
    m.add(running("b", 1000, 10, 0.0), 1_000_000_000);
    let mut h = policy(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    // Window 3 s: a starts at 1, b at 2 — fire both (b queued behind a).
    h.on_notice(&mut m, InstanceId(0), 4.0);
    while fire_next(&mut h, &mut m) {}
    assert_eq!(m.migrated(), vec!["a", "b"]);
    // a froze at t = 2 (late); b's context grew to 3 GB meanwhile: even against the hard
    // deadline 4 (a re-plan spends the safety margin) its copy would start at 1 < now, so b
    // (queued, not frozen) is withdrawn and falls back.
    let a_dst = m.migrates[0].1;
    m.now = 2.0;
    m.remove("a"); // frozen: off the source's running set
    m.bytes.insert(RequestId("b".into()), 3_000_000_000);
    h.on_migration(
        &mut m,
        &MigrationReport {
            id: MigrationId(0),
            req: RequestId("a".into()),
            src: WorkerRef(0),
            dst: a_dst,
            kind: MigrationKind::Frozen { t: 2.0, bytes: 2_000_000_000, delta_bytes: 2_000_000_000 },
        },
    );
    assert_eq!(m.cancels, vec![MigrationId(1)]);
    assert_eq!(m.evicted(), vec!["b"]);
    // A stale report of an id it no longer tracks is ignored.
    h.on_migration(
        &mut m,
        &MigrationReport {
            id: MigrationId(1),
            req: RequestId("b".into()),
            src: WorkerRef(0),
            dst: WorkerRef(3),
            kind: MigrationKind::Aborted { t: 2.0, reason: AbortReason::Policy },
        },
    );
    assert_eq!(m.evicted(), vec!["b"]);
}

#[test]
fn replan_timer_reorders_with_fresh_bytes() {
    let mut m = Mock::new(20.0);
    m.step_s = 1e9;
    m.add(running("a", 1000, 10, 0.0), 1_000_000_000);
    let p = MigrateParams {
        replan_s: 2.0,
        ..params(1.0)
    };
    let mut h = policy(HybridKind::Jit, p, f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 20.0);
    // An issue timer at 18 and a re-plan at 2.
    assert_eq!(times(&m), vec![2.0, 18.0]);
    // The context grew to 4 GB by the re-plan: its start moves to 15.
    m.bytes.insert(RequestId("a".into()), 4_000_000_000);
    fire_next(&mut h, &mut m);
    assert_eq!(times(&m), vec![4.0, 15.0, 18.0]);
    // The stale timer at 18 is ignored; the one at 15 issues (re-plans keep firing until then).
    while m.migrates.is_empty() && fire_next(&mut h, &mut m) {}
    assert!((m.now - 15.0).abs() < 0.01, "{}", m.now);
    assert_eq!(m.migrated(), vec!["a"]);
    while fire_next(&mut h, &mut m) {}
    assert_eq!(m.migrates.len(), 1, "issued once");
}

#[test]
fn admission_selects_only_slo_positive_requests() {
    // g = 1 s. a: 4000-token context → recompute 4 s (misses g), copy 0.5 s (meets) → ΔP > 0.
    // b: 500 tokens → recompute 0.5 s meets g → ΔP = 0, not selected at λ = 0.
    // c: copy 2 s misses g, recompute 3 s misses: ΔP = −P_inplace ≤ 0.
    let mut m = Mock::new(30.0);
    m.add(running("a", 4000, 10, 0.0), 500_000_000);
    m.add(running("b", 500, 10, 0.0), 100_000_000);
    m.add(running("c", 3000, 10, 0.0), 2_000_000_000);
    // A survival in which a request with 10 committed ends by 20 tokens: b drains, c too...
    // except here each needs ⌊30 s/0.01⌋ tokens of time, so P_inplace = 1 for all with lengths
    // ≤ 3000. Use long lengths so P_inplace = 0 and the fallback replays.
    let s = vec![1_000_000; 4];
    let mut h = policy(HybridKind::Admission, params(1.0), 1.0, s);
    h.on_notice(&mut m, InstanceId(0), 30.0);
    while fire_next(&mut h, &mut m) {}
    assert_eq!(m.migrated(), vec!["a"]);
    let mut ev = m.evicted();
    ev.sort();
    assert_eq!(ev, vec!["b", "c"], "not chosen, P_inplace ≤ p_finish: replay now");
}

#[test]
fn admission_drains_a_request_likely_to_finish() {
    let mut m = Mock::new(30.0);
    m.add(running("a", 4000, 10, 0.0), 500_000_000);
    // Every sampled length is 20: with 10 committed it ends within 10 tokens (0.1 s).
    let mut h = policy(HybridKind::Admission, params(1.0), 1.0, vec![20; 4]);
    h.on_notice(&mut m, InstanceId(0), 30.0);
    while fire_next(&mut h, &mut m) {}
    // ΔP = P_migrate − max(P_inplace = 1, ·) = 0: not migrated, and drained (not evicted).
    assert!(m.migrates.is_empty() && m.evicts.is_empty());
}

#[test]
fn admission_lambda_inf_is_pure_work() {
    let mut m = Mock::new(30.0);
    m.add(running("b", 500, 10, 0.0), 100_000_000);
    let p = MigrateParams {
        lambda: f64::INFINITY,
        ..params(1.0)
    };
    let mut h = policy(HybridKind::Admission, p, 1.0, vec![1_000_000; 4]);
    h.on_notice(&mut m, InstanceId(0), 30.0);
    while fire_next(&mut h, &mut m) {}
    assert_eq!(m.migrated(), vec!["b"], "recompute meets g, but λ = ∞ values the work");
}

#[test]
fn oracle_skips_requests_that_finish_in_place_and_migrates_the_rest() {
    let mut m = Mock::new(10.0);
    m.add(running("short", 4000, 10, 0.0), 500_000_000);
    m.add(running("long", 4000, 10, 0.0), 500_000_000);
    m.add(running("never", 4000, 10, 0.0), 500_000_000);
    // short: 100 tokens left (1 s < 10 s): finishes in place. long: misses the deadline.
    // never: its copy would end too late for g, but its replay misses g too; λ = 0 and the
    // byte tie-break leave it unplanned → evicted (oracle fallback: it cannot finish).
    m.targets.insert(RequestId("short".into()), 110);
    m.targets.insert(RequestId("long".into()), 100_000);
    m.targets.insert(RequestId("never".into()), 100_000);
    m.rate.insert(WorkerRef(3), 1e8); // keep the probe on instance 1
    let mut h = policy(HybridKind::Oracle, params(1.0), 1.0, vec![]);
    h.on_notice(&mut m, InstanceId(0), 10.0);
    while fire_next(&mut h, &mut m) {}
    let mut mig = m.migrated();
    mig.sort();
    // Both long-running requests gain from moving (copy 0.5 s ≤ g; replay 4 s > g).
    assert_eq!(mig, vec!["long", "never"]);
    assert!(m.evicts.is_empty(), "short finishes in place: {:?}", m.evicts);
}

#[test]
fn oracle_prefers_replay_when_it_meets_g_and_saves_bytes() {
    let mut m = Mock::new(10.0);
    m.add(running("a", 500, 10, 0.0), 500_000_000);
    m.targets.insert(RequestId("a".into()), 100_000);
    // Replay: 0.5 s prefill ≤ g = 1 → SLO met either way; λ = 0 → fewer bytes: no migration.
    let mut h = policy(HybridKind::Oracle, params(1.0), 1.0, vec![]);
    h.on_notice(&mut m, InstanceId(0), 10.0);
    while fire_next(&mut h, &mut m) {}
    assert!(m.migrates.is_empty());
    assert_eq!(m.evicted(), vec!["a"], "it cannot finish by the deadline: replay now");
}

#[test]
fn hybrid_timer_tags_do_not_collide_with_replacement_retries() {
    let mut m = Mock::new(10.0);
    m.step_s = 1e9;
    m.add(running("a", 1000, 10, 0.0), 1_000_000_000);
    let mut h = policy(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 10.0);
    assert!(m.timers.iter().all(|t| t.1 & TAG_BIT != 0));
    // A replacer-space tag is not ours.
    h.on_timer(&mut m, 0);
    assert!(m.migrates.is_empty());
}

// ---------------------------------------------------------------------------------------------
// Review regressions (policy-review.md)

fn report(id: u64, req: &str, dst: WorkerRef, kind: MigrationKind) -> MigrationReport {
    MigrationReport {
        id: MigrationId(id),
        req: RequestId(req.into()),
        src: WorkerRef(0),
        dst,
        kind,
    }
}

fn set_view(m: &mut Mock, id: &str, f: impl Fn(&mut RunningView)) {
    for v in m.reqs.values_mut() {
        for r in v.iter_mut().filter(|r| r.id.0 == id) {
            f(r);
        }
    }
}

/// C2: two queued migrations aborted by the engine in one step (their dst killed); dispatching
/// the first report re-plans while the second is still `Issued`. Pruning it must not cancel a
/// migration the engine no longer has (the driver errors on that).
#[test]
fn replan_does_not_cancel_a_migration_the_engine_already_aborted() {
    let mut m = Mock::new(4.0);
    m.step_s = 1e9;
    m.add(running("a", 4000, 10, 0.0), 1_000_000_000);
    m.add(running("b", 1000, 10, 0.0), 1_000_000_000);
    let mut h = policy(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 4.0);
    while fire_next(&mut h, &mut m) {}
    assert_eq!(m.migrated(), vec!["a", "b"]);
    let dst = m.migrates[0].1;
    // Both aborted (engine side): neither is migrating any more. b grew past the window.
    set_view(&mut m, "a", |r| r.migrating = false);
    set_view(&mut m, "b", |r| r.migrating = false);
    m.bytes.insert(RequestId("b".into()), 3_000_000_000);
    m.now = 2.0;
    let k = MigrationKind::Aborted { t: 2.0, reason: AbortReason::DestKilled };
    h.on_migration(&mut m, &report(0, "a", dst, k));
    assert!(m.cancels.is_empty(), "{:?}", m.cancels);
    assert_eq!(m.evicted(), vec!["a", "b"]);
    // b's own report later is ignored.
    h.on_migration(&mut m, &report(1, "b", dst, k));
    assert_eq!(m.evicted(), vec!["a", "b"]);
}

/// C3: after a freeze the re-plan prices successors as starting once the frozen copy's final
/// flow (`delta_bytes`, not the `two_phase` total) is done — never queued behind it on the NIC
/// (`flow_estimate_s` = ∞ under edf here), which would prune everything at the first freeze.
#[test]
fn frozen_copy_holds_the_nic_only_for_its_final_flow() {
    let mut m = Mock::new(10.0);
    m.step_s = 1e9;
    m.add(running("a", 4000, 10, 0.0), 1_000_000_000);
    m.add(running("b", 1000, 10, 0.0), 1_000_000_000);
    let mut h = policy(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 10.0);
    assert_eq!(times(&m), vec![7.0, 8.0]);
    fire_next(&mut h, &mut m);
    assert_eq!(m.migrated(), vec!["a"]);
    let dst = m.migrates[0].1;
    m.remove("a");
    m.nic_busy = true;
    // two_phase: 6 GB in all, 0.9 GB after the freeze → the flow model projects the NIC busy
    // until 7.9; b starts ≈ 8.
    m.tx_free_at = 7.9;
    let k = MigrationKind::Frozen { t: 7.0, bytes: 6_000_000_000, delta_bytes: 900_000_000 };
    h.on_migration(&mut m, &report(0, "a", dst, k));
    assert!(m.evicts.is_empty(), "b pruned: {:?}", m.evicts);
    while fire_next(&mut h, &mut m) {}
    assert_eq!(m.migrated(), vec!["a", "b"]);
    assert!(m.evicts.is_empty());
}

/// M4: a re-plan keeps one decode pass of margin: a copy that would end within a pass of the
/// kill is pruned (replayed now) rather than frozen and cut.
#[test]
fn replan_prunes_a_copy_with_less_than_a_pass_of_slack() {
    let mut m = Mock::new(10.0);
    m.step_s = 0.5;
    m.add(running("a", 4000, 10, 0.0), 1_000_000_000);
    m.add(running("b", 1000, 10, 0.0), 1_000_000_000);
    let mut h = policy(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 10.0);
    fire_next(&mut h, &mut m);
    assert_eq!(m.migrated(), vec!["a"]);
    let dst = m.migrates[0].1;
    // a froze late (7.8): the NIC is busy until 8.8 (the flow model's projection); b's ~1.004 s
    // copy would end ≈ 9.8, within one pass (0.5 s) of the kill.
    m.now = 7.8;
    m.tx_free_at = 8.8;
    m.remove("a");
    let k = MigrationKind::Frozen { t: 7.8, bytes: 1_000_000_000, delta_bytes: 1_000_000_000 };
    h.on_migration(&mut m, &report(0, "a", dst, k));
    assert_eq!(m.evicted(), vec!["b"]);
    assert!(m.cancels.is_empty());
}

/// M5: `admission_hybrid` re-checks its selection on re-plans: a request whose value is no
/// longer positive (its recompute now meets g) is not migrated.
#[test]
fn admission_drops_a_request_whose_value_turned_non_positive() {
    let mut m = Mock::new(30.0);
    m.add(running("a", 4000, 10, 0.0), 500_000_000);
    let p = MigrateParams {
        replan_s: 2.0,
        ..params(1.0)
    };
    let mut h = policy(HybridKind::Admission, p, 1.0, vec![1_000_000; 4]);
    h.on_notice(&mut m, InstanceId(0), 30.0);
    assert!(m.migrates.is_empty() && m.evicts.is_empty(), "selected, pending");
    // By the re-plan at 2 the recompute is cheap (0.4 s ≤ g): ΔP = 0.
    m.prefill_per_tok = 1e-4;
    set_view(&mut m, "a", |r| r.last_commit_t = Some(2.0));
    fire_next(&mut h, &mut m);
    assert!((m.now - 2.0).abs() < 1e-9);
    assert_eq!(m.evicted(), vec!["a"]);
    while fire_next(&mut h, &mut m) {}
    assert!(m.migrates.is_empty());
}

/// M5: `ΔGPU_s` is GPU-seconds (× TP) of the recompute a migration avoids, discounted by the
/// chance of finishing in place; at λ = ∞ a sure in-place finisher is not migrated.
#[test]
fn admission_work_is_tp_gpu_seconds_net_of_finishing_in_place() {
    assert!((delta_gpu_s(2.0, 4, 0.25) - 6.0).abs() < 1e-12);
    assert_eq!(delta_gpu_s(2.0, 4, 1.0), 0.0);
    assert_eq!(delta_gpu_s(2.0, 0, 0.0), 2.0, "TP 0 reads as 1");
    let mut m = Mock::new(30.0);
    m.gpus = Some(8);
    m.add(running("a", 4000, 10, 0.0), 500_000_000);
    let p = MigrateParams {
        lambda: f64::INFINITY,
        ..params(1.0)
    };
    // Every sampled length is 20: it finishes in place (P_inplace = 1).
    let mut h = policy(HybridKind::Admission, p, 1.0, vec![20; 4]);
    h.on_notice(&mut m, InstanceId(0), 30.0);
    while fire_next(&mut h, &mut m) {}
    assert!(m.migrates.is_empty() && m.evicts.is_empty(), "drained in place");
}

/// M5: a frozen copy's issued bytes leave the dst-link ledger (the flow model sees its final
/// flow), so they are never charged twice.
#[test]
fn frozen_bytes_leave_the_link_ledger() {
    let mut m = Mock::new(4.0);
    m.step_s = 1e9;
    m.add(running("a", 2000, 10, 0.0), 1_000_000_000);
    m.add(running("b", 1000, 10, 0.0), 1_000_000_000);
    let mut h = policy(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 4.0);
    fire_next(&mut h, &mut m);
    assert_eq!(m.migrates[0].1, WorkerRef(1));
    m.remove("a");
    let k = MigrationKind::Frozen { t: 1.0, bytes: 900_000_000, delta_bytes: 900_000_000 };
    h.on_migration(&mut m, &report(0, "a", WorkerRef(1), k));
    while fire_next(&mut h, &mut m) {}
    assert_eq!(m.migrated(), vec!["a", "b"]);
    assert_eq!(m.migrates[1].1, WorkerRef(1), "not charged for a's frozen bytes: {:?}", m.migrates);
}

/// M6: a request decided on one noticed instance, moved to another and noticed there, is
/// decided again (the settled set is per instance).
#[test]
fn a_request_noticed_on_two_instances_is_decided_on_each() {
    let mut m = Mock::new(0.5);
    m.add(running("a", 1000, 10, 0.0), 1_000_000_000);
    let mut h = policy(HybridKind::Jit, params(0.0), f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 0.5);
    assert_eq!(m.evicted(), vec!["a"]);
    // Rerouted to worker 1 (instance 1), which is then noticed too.
    m.remove("a");
    m.reqs.entry(WorkerRef(1)).or_default().push(running("a", 1000, 10, 0.0));
    m.insts[1].notice_deadline = Some(0.5);
    h.on_notice(&mut m, InstanceId(1), 0.5);
    assert_eq!(m.evicted(), vec!["a", "a"]);
}

/// M3: requests that finish in place leave the oracle's search before the K = 8 cap: with 3
/// high-density finishers and 8 requests that gain from moving, all 8 move.
#[test]
fn oracle_leaves_in_place_finishers_out_of_the_k_cap() {
    let mut m = Mock::new(30.0);
    for i in 0..3 {
        let id = format!("f{i}");
        m.add(running(&id, 4000, 10, 0.0), 100_000_000);
        m.targets.insert(RequestId(id), 110);
    }
    for i in 0..8 {
        let id = format!("l{i}");
        m.add(running(&id, 4000, 10, 0.0), 500_000_000);
        m.targets.insert(RequestId(id), 100_000);
    }
    let mut h = policy(HybridKind::Oracle, params(1.0), 1.0, vec![]);
    h.on_notice(&mut m, InstanceId(0), 30.0);
    while fire_next(&mut h, &mut m) {}
    let mut mig = m.migrated();
    mig.sort();
    assert_eq!(mig, (0..8).map(|i| format!("l{i}")).collect::<Vec<_>>());
    assert!(m.evicts.is_empty(), "finishers drain: {:?}", m.evicts);
}

/// M2: the executor reads target lengths only as the oracle (a context that would answer is
/// never asked by `jit_hybrid`).
#[test]
fn non_oracle_kinds_never_use_target_lengths() {
    let mut m = Mock::new(0.5);
    m.add(running("a", 1000, 10, 0.0), 1_000_000_000);
    // The target says a finishes now; the survival says it continues: jit replays it.
    m.targets.insert(RequestId("a".into()), 10);
    let mut h = policy(HybridKind::Jit, params(0.0), f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 0.5);
    assert_eq!(m.evicted(), vec!["a"]);
    // The oracle drains it.
    let mut m = Mock::new(0.5);
    m.add(running("a", 1000, 10, 0.0), 1_000_000_000);
    m.targets.insert(RequestId("a".into()), 10);
    let mut h = policy(HybridKind::Oracle, params(0.0), f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 0.5);
    assert!(m.evicts.is_empty());
}

/// Minor: a planned request preempted (no KV) before its start is replayed now, not dropped.
#[test]
fn issue_replays_a_planned_request_preempted_before_its_start() {
    let mut m = Mock::new(10.0);
    m.step_s = 1e9;
    m.add(running("a", 1000, 10, 0.0), 1_000_000_000);
    let mut h = policy(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 10.0);
    set_view(&mut m, "a", |r| r.phase = Phase::WaitingNoKv);
    while fire_next(&mut h, &mut m) {}
    assert!(m.migrates.is_empty());
    assert_eq!(m.evicted(), vec!["a"]);
}

/// Minor: a copy completing onto an instance noticed while it was in flight joins that
/// instance's plan (here: no time left to move again → replayed).
#[test]
fn a_copy_completing_onto_a_noticed_instance_joins_its_plan() {
    let mut m = Mock::new(4.0);
    m.step_s = 1e9;
    m.add(running("a", 2000, 10, 0.0), 1_000_000_000);
    let mut h = policy(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 4.0);
    fire_next(&mut h, &mut m);
    assert_eq!(m.migrates[0].1, WorkerRef(1));
    m.now = 2.5;
    m.insts[1].notice_deadline = Some(3.0);
    h.on_notice(&mut m, InstanceId(1), 3.0);
    m.remove("a");
    m.reqs.entry(WorkerRef(1)).or_default().push(running("a", 2000, 10, 2.5));
    let k = MigrationKind::Completed { t: 2.5 };
    h.on_migration(&mut m, &report(0, "a", WorkerRef(1), k));
    assert_eq!(m.evicted(), vec!["a"]);
}

/// Minor (§4.3, P/D): a prefill-phase request on a noticed prefill instance finishes only if
/// its prefill *and* its hand-off to a decode worker end by `deadline − safety_s`.
#[test]
fn prefill_request_counts_its_handoff_before_the_deadline() {
    let mut m = Mock::new(4.0);
    m.insts[0].slot.key_ns = KeyNs::Active(Role::Prefill);
    m.insts[1].slot.key_ns = KeyNs::Active(Role::Decode);
    m.insts[2].slot.key_ns = KeyNs::Active(Role::Decode);
    m.kv_per_tok = Some(1_000_000);
    let prefill = |id: &str| RunningView {
        phase: Phase::Prefill,
        context_tokens: 0,
        ..running(id, 0, 0, 0.0)
    };
    // p: 1 s prefill + 1 s hand-off ≤ 3; q: 2 s + 2 s > 3 (2 s alone would fit).
    m.add(prefill("p"), 0);
    m.add(prefill("q"), 0);
    m.inputs.insert(RequestId("p".into()), 1000);
    m.inputs.insert(RequestId("q".into()), 2000);
    let held = m.worker_requests(WorkerRef(0));
    let mut settled = Settled::new();
    settle_unstarted(&mut m, InstanceId(0), WorkerRef(0), Role::Prefill, &held, 4.0, 1.0, &mut settled);
    assert_eq!(m.evicted(), vec!["q"]);
    // Aggregated: no hand-off, both fit.
    m.evicts.clear();
    let mut settled = Settled::new();
    settle_unstarted(&mut m, InstanceId(0), WorkerRef(0), Role::Aggregated, &held, 4.0, 1.0, &mut settled);
    assert!(m.evicts.is_empty());
}

// ---------------------------------------------------------------------------------------------
// Round-2 review regressions

/// Round 3 (M1–M3, m5): the policy keeps no NIC model of its own. After concurrent freezes the
/// first start of a re-plan is the flow model's projection: parallel capped copies done by 8.5
/// leave room for c (ends 9); the same copies serialized (9.5) do not. A freeze carries no
/// baked-in end that an abort or a transient flow could leave stale.
#[test]
fn busy_until_is_the_flow_models_projection() {
    for (free_at, evicted) in [(8.5, false), (9.5, true)] {
        let mut m = Mock::new(10.0);
        m.step_s = f64::INFINITY; // no growth
        m.add(running("a", 4000, 10, 0.0), 1_000_000_000);
        m.add(running("b", 2000, 10, 0.0), 1_000_000_000);
        m.add(running("c", 1000, 10, 0.0), 500_000_000);
        let mut h = policy(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
        h.on_notice(&mut m, InstanceId(0), 10.0);
        assert_eq!(times(&m), vec![6.5, 7.5, 8.5]);
        fire_next(&mut h, &mut m);
        fire_next(&mut h, &mut m);
        assert_eq!(m.migrated(), vec!["a", "b"]);
        let (da, db) = (m.migrates[0].1, m.migrates[1].1);
        m.remove("a");
        m.remove("b");
        m.tx_free_at = free_at;
        let fz = |t| MigrationKind::Frozen { t, bytes: 1_000_000_000, delta_bytes: 1_000_000_000 };
        h.on_migration(&mut m, &report(0, "a", da, fz(7.5)));
        h.on_migration(&mut m, &report(1, "b", db, fz(7.5)));
        assert_eq!(h.busy_until(&m, WorkerRef(0), Role::Aggregated, 500_000_000), free_at);
        assert_eq!(!m.evicts.is_empty(), evicted, "free at {free_at}: {:?}", m.evicts);
        // The flow model reports the node free (an abort, a transient flow gone): so does the
        // policy, at once.
        m.tx_free_at = 0.0;
        h.cache.borrow_mut().clear(); // a new callback
        assert_eq!(h.busy_until(&m, WorkerRef(0), Role::Aggregated, 500_000_000), m.now);
    }
}

/// Round 3 (M2, m7): destination load comes from the flow model, not from a ledger guarded by
/// an estimated end. A frozen copy's flow, and an issued copy whose flow has started
/// (`two_phase` phase 1), are off the ledger; a destination whose rx the flow model projects
/// busy loses the pick for as long as it is busy.
#[test]
fn destination_load_comes_from_the_flow_model() {
    let mut m = Mock::new(10.0);
    m.step_s = f64::INFINITY;
    m.add(running("a", 4000, 10, 0.0), 1_000_000_000);
    m.add(running("b", 2000, 10, 0.0), 1_000_000_000);
    let mut h = policy(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 10.0);
    fire_next(&mut h, &mut m);
    assert_eq!(m.migrates[0].1, WorkerRef(1));
    assert_eq!(h.dst_ledger(&m).get(&WorkerRef(1)), Some(&1_000_000_000), "no flow yet");
    m.copying.push(RequestId("a".into()));
    assert!(h.dst_ledger(&m).is_empty(), "phase 1 started: the flow model sees it");
    m.remove("a");
    let k = MigrationKind::Frozen { t: 8.0, bytes: 3_000_000_000, delta_bytes: 3_000_000_000 };
    h.on_migration(&mut m, &report(0, "a", WorkerRef(1), k));
    assert!(h.dst_ledger(&m).is_empty());
    // Instance 1's rx is projected busy until 11.5 (a's flow, however it shares the network).
    m.rx_free_at.insert(InstanceId(1), 11.5);
    let none = BTreeMap::new();
    h.cache.borrow_mut().clear();
    let pick = h.pick(&m, WorkerRef(0), Role::Aggregated, 1_000_000_000, 1, &none);
    assert_eq!(pick, Some(WorkerRef(3)), "instance 1's NIC is busy with a's copy");
    // Still running past its freeze-time estimate (8.0 + 3 s): still charged.
    m.now = 11.2;
    h.cache.borrow_mut().clear();
    let pick = h.pick(&m, WorkerRef(0), Role::Aggregated, 1_000_000_000, 1, &none);
    assert_eq!(pick, Some(WorkerRef(3)));
    m.rx_free_at.clear();
    h.cache.borrow_mut().clear();
    let pick = h.pick(&m, WorkerRef(0), Role::Aggregated, 1_000_000_000, 1, &none);
    assert_eq!(pick, Some(WorkerRef(1)), "free again");
}

/// The oracle's adoption follows its own selection: a copy landing on a noticed instance that
/// will finish there by the deadline is left in place; one whose replay meets g while a copy
/// would not is replayed (round 3, minor 6); otherwise it moves again.
#[test]
fn oracle_adopts_only_requests_that_cannot_finish_in_place() {
    for (target, slow_copy, moved, replayed) in
        [(20u32, false, false, false), (100_000, false, true, false), (100_000, true, false, true)]
    {
        let mut m = Mock::new(4.0);
        m.add(running("a", 2000, 10, 0.0), 500_000_000);
        m.targets.insert(RequestId("a".into()), 100_000);
        // g = 1.5: a replay (2 s prefill) misses it; a copy (0.5 GB, grown to ~1.1 GB by its JIT
        // start) meets it.
        let mut h = policy(HybridKind::Oracle, params(1.0), 1.5, vec![]);
        h.on_notice(&mut m, InstanceId(0), 4.0);
        while m.migrates.is_empty() && fire_next(&mut h, &mut m) {}
        assert_eq!(m.migrated(), vec!["a"]);
        let n = m.migrates.len();
        m.now = 3.0;
        m.insts[1].notice_deadline = Some(30.0);
        h.on_notice(&mut m, InstanceId(1), 30.0);
        m.remove("a");
        m.reqs.entry(WorkerRef(1)).or_default().push(running("a", 2000, 10, 3.0));
        m.targets.insert(RequestId("a".into()), target);
        if slow_copy {
            // A replay now takes 0.2 s ≤ g; the copy to instance 2 takes 2.5 s > g.
            m.prefill_per_tok = 1e-4;
            m.rate.insert(WorkerRef(3), 0.2e9);
        }
        h.on_migration(&mut m, &report(0, "a", WorkerRef(1), MigrationKind::Completed { t: 3.0 }));
        while fire_next(&mut h, &mut m) {}
        assert_eq!(m.migrates.len() > n, moved, "target {target}: {:?}", m.migrates);
        assert_eq!(!m.evicts.is_empty(), replayed, "target {target}: {:?}", m.evicts);
    }
}

/// P/D: a hand-off no decode worker can take now (every path starved, or none live) is
/// infinitely late: the prefill is evicted now, never treated as an instant hand-off.
#[test]
fn starved_or_impossible_handoff_evicts_the_prefill() {
    let setup = |m: &mut Mock| {
        m.insts[0].slot.key_ns = KeyNs::Active(Role::Prefill);
        m.insts[1].slot.key_ns = KeyNs::Active(Role::Decode);
        m.insts[2].slot.key_ns = KeyNs::Active(Role::Decode);
        m.kv_per_tok = Some(1_000);
        m.add(
            RunningView {
                phase: Phase::Prefill,
                context_tokens: 0,
                ..running("p", 0, 0, 0.0)
            },
            0,
        );
        m.inputs.insert(RequestId("p".into()), 100);
    };
    for case in ["starved", "no_decode"] {
        let mut m = Mock::new(100.0);
        setup(&mut m);
        if case == "starved" {
            m.nic_busy = true;
        } else {
            m.insts.truncate(1);
        }
        assert_eq!(handoff_estimate_s(&m, WorkerRef(0), 100), f64::INFINITY, "{case}");
        let held = m.worker_requests(WorkerRef(0));
        let mut settled = Settled::new();
        settle_unstarted(&mut m, InstanceId(0), WorkerRef(0), Role::Prefill, &held, 100.0, 1.0, &mut settled);
        assert_eq!(m.evicted(), vec!["p"], "{case}");
    }
}

/// Round 4 (M1, M2, m8): against the real IL flow model, not scripted times. Instance 0 has a
/// copy in flight to instance 2 (10 s on its NIC); another node streams into instance 1 for 50 s.
/// A 1 GB copy waits for the source queue's slot (10 s) either way, then takes 2 s into the
/// congested instance 1 but 1 s into idle instance 2: the probe (scored with real bytes) and
/// the pick choose instance 2, and the node is busy until 10.
#[test]
fn busy_until_and_pick_follow_the_real_flow_model() {
    let mut m = Mock::new(100.0);
    let mut f = Flows::new();
    let mut nics = BTreeMap::new();
    for i in 0..3 {
        let tx = f.add_edge(format!("tx{i}"), 1e9);
        let rx = f.add_edge(format!("rx{i}"), 1e9);
        nics.insert(InstanceId(i), (tx, rx));
    }
    let other = f.add_edge("tx_other", 1e9);
    f.submit("rec:mig:m0:0".into(), Owner::Migration, vec![nics[&InstanceId(0)].0, nics[&InstanceId(2)].1], 10_000_000_000, 0.0, 0.0);
    f.submit("x".into(), Owner::External, vec![other, nics[&InstanceId(1)].1], 50_000_000_000, 0.0, 0.0);
    m.flows = Some((f, nics));
    m.add(running("a", 4000, 10, 0.0), 1_000_000_000);
    let h = policy(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    let (s3, e3) = m.migration_after_projection(1_000_000_000, WorkerRef(0), WorkerRef(3)).unwrap();
    let (s1, e1) = m.migration_after_projection(1_000_000_000, WorkerRef(0), WorkerRef(1)).unwrap();
    assert!((s3 - 10.0).abs() < 1e-9 && (e3 - 1.0).abs() < 1e-9, "{s3} {e3}");
    assert!((s1 - 10.0).abs() < 1e-9 && (e1 - 2.0).abs() < 1e-9, "{s1} {e1}");
    assert_eq!(h.probe(&m, WorkerRef(0), Role::Aggregated, 1_000_000_000), Some(WorkerRef(3)));
    let none = BTreeMap::new();
    assert_eq!(h.pick(&m, WorkerRef(0), Role::Aggregated, 1_000_000_000, 1, &none), Some(WorkerRef(3)));
    assert!((h.busy_until(&m, WorkerRef(0), Role::Aggregated, 1_000_000_000) - 10.0).abs() < 1e-9);
    // The schedule's copy estimate is the flow time once started (1 s), not the queue wait.
    assert!((h.est(&m, WorkerRef(0), Some(WorkerRef(3)), 1_000_000_000) - 1.0).abs() < 1e-9);
}

/// Round 5, #1: a copy whose flow has started (`two_phase` phase 1: issued, not frozen, and no
/// event yet) is ahead of the rest in `busy_until` and is never re-planned: a re-plan neither
/// charges it twice nor withdraws it.
#[test]
fn replan_never_withdraws_a_copy_that_has_started() {
    let mut m = Mock::new(30.0);
    m.step_s = f64::INFINITY; // no growth
    m.add(running("a", 4000, 10, 0.0), 5_000_000_000);
    m.add(running("b", 1000, 10, 0.0), 2_000_000_000);
    let p = MigrateParams {
        replan_s: 2.0,
        ..params(1.0)
    };
    let mut h = policy(HybridKind::Jit, p, f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 30.0);
    // a starts at 22 (5 s), b at 27 (2 s); re-plans every 2 s.
    loop {
        m.timers.sort_by(|x, y| x.0.total_cmp(&y.0));
        if m.timers.first().is_none_or(|t| t.0 > 24.5) {
            break;
        }
        fire_next(&mut h, &mut m);
        if m.migrated() == vec!["a"] && m.copying.is_empty() {
            // Phase 1 of a runs 22..27 and holds the queue's slot.
            m.copying.push(RequestId("a".into()));
            m.tx_free_at = 27.0;
        }
    }
    assert!(m.now >= 24.0, "a re-plan ran after a started: {}", m.now);
    assert_eq!(m.migrated(), vec!["a"]);
    assert!(m.cancels.is_empty(), "{:?}", m.cancels);
    assert!(m.evicts.is_empty(), "{:?}", m.evicts);
    // b still starts after a's phase 1.
    while fire_next(&mut h, &mut m) {}
    assert_eq!(m.migrated(), vec!["a", "b"]);
}

/// Round 5, #2: each source worker (replica) has its own queue: a request on a replica whose
/// queue is free is scheduled against that queue, not against another replica's busy one, and
/// one on a busy replica falls back.
#[test]
fn busy_until_is_per_source_replica() {
    for (busy_w, kept) in [(WorkerRef(0), true), (WorkerRef(4), false)] {
        let mut m = Mock::new(5.0);
        m.step_s = f64::INFINITY;
        m.workers.insert(InstanceId(0), vec![WorkerRef(0), WorkerRef(4)]);
        m.tx_free_w.insert(busy_w, 10.0);
        m.bytes.insert(RequestId("r1".into()), 1_000_000_000);
        m.reqs.entry(WorkerRef(4)).or_default().push(running("r1", 1000, 10, 0.0));
        let mut h = policy(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
        h.on_notice(&mut m, InstanceId(0), 5.0);
        while fire_next(&mut h, &mut m) {}
        if kept {
            assert_eq!(m.migrated(), vec!["r1"], "worker 4's queue is free");
            assert!(m.evicts.is_empty());
        } else {
            assert!(m.migrated().is_empty(), "worker 4's queue is busy past the deadline");
            assert_eq!(m.evicted(), vec!["r1"]);
        }
    }
}

/// Round 5, #4: the oracle's feasibility uses the plan's own `not_before`. A transient hand-off
/// holds the source NIC until 5: of a (5 s) and b (3 s), only b fits before 10 − 1, so the oracle
/// selects b (not [a, b], which the plan would then prune to nothing).
#[test]
fn oracle_feasibility_waits_for_busy_until() {
    let mut m = Mock::new(10.0);
    m.step_s = 1e9;
    m.tx_free_at = 5.0;
    m.add(running("a", 4000, 10, 0.0), 5_000_000_000);
    m.add(running("b", 1000, 10, 0.0), 3_000_000_000);
    m.targets.insert(RequestId("a".into()), 100_000);
    m.targets.insert(RequestId("b".into()), 100_000);
    let p = MigrateParams {
        lambda: f64::INFINITY,
        ..params(1.0)
    };
    let mut h = policy(HybridKind::Oracle, p, f64::INFINITY, vec![]);
    h.on_notice(&mut m, InstanceId(0), 10.0);
    assert_eq!(m.evicted(), vec!["a"]);
    while fire_next(&mut h, &mut m) {}
    assert_eq!(m.migrated(), vec!["b"]);
}
