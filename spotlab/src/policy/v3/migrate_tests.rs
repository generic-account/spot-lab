//! `migrate_all` and the `jit_hybrid` / `admission_hybrid` / `oracle_admission` executor against
//! the scripted context. The pure decision pieces are tested with the legacy policies.
//!
//! [`MockCtx`] prices every copy at 1 GB/s (`migration_bytes` = 1000 B per context token), a
//! prefill at 0.1 ms per token and a decode pass at 20 ms; every request's value density is
//! therefore the same and candidates are ordered by request id.

use super::api::{
    AbortReason, InstanceId, LayoutId, Market, MigrationId, MigrationKind, MigrationReport, Phase,
    RecoveryPolicy, ReplicaId, ReplicaTarget, RequestId, RequestProgress, Role, RunningView,
    SlotTarget, Time, WorkerRef,
};
use super::build_v3;
use super::hybrid::{Hybrid, HybridKind};
use super::migrate::MigrateAll;
use crate::driver::doubles::{Act, MockCtx};
use crate::policy::{MigrateParams, OutputSurvival, PolicyInputs, PolicyParams, ReplaceAt};

const ROLE: Role = Role::Aggregated;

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

fn worker(m: &MockCtx, r: ReplicaId) -> WorkerRef {
    m.replicas[&r].workers[0]
}

fn put(m: &mut MockCtx, w: WorkerRef, r: RunningView) {
    m.requests.entry(w).or_default().push(r);
}

fn remove(m: &mut MockCtx, id: &str) {
    for rs in m.requests.values_mut() {
        rs.retain(|r| r.id.0 != id);
    }
}

fn set_view(m: &mut MockCtx, id: &str, f: impl Fn(&mut RunningView)) {
    for r in m.requests.values_mut().flatten().filter(|r| r.id.0 == id) {
        f(r);
    }
}

/// The request is in the engine on `inst` (what an abort's re-decision checks).
fn in_engine(m: &mut MockCtx, id: &str, inst: InstanceId, committed: u32) {
    m.progress.insert(
        RequestId(id.into()),
        RequestProgress {
            id: RequestId(id.into()),
            unit: spotlab_core::UnitId("u".into()),
            release_t: 0.0,
            input_tokens: 100,
            committed_output_tokens: committed,
            first_token_t: Some(0.0),
            attempts: 1,
            instance: Some(inst),
            buffered_failed: false,
            last_commit_t: Some(0.0),
        },
    );
}

fn migrated(m: &MockCtx) -> Vec<(String, WorkerRef)> {
    m.log
        .iter()
        .filter_map(|a| match a {
            Act::Migrate(r, d, _) => Some((r.0.clone(), *d)),
            _ => None,
        })
        .collect()
}

fn migrated_ids(m: &MockCtx) -> Vec<String> {
    migrated(m).into_iter().map(|x| x.0).collect()
}

fn evicted(m: &MockCtx) -> Vec<String> {
    m.log
        .iter()
        .filter_map(|a| match a {
            Act::Evict(r) => Some(r.0.clone()),
            _ => None,
        })
        .collect()
}

fn launches(m: &MockCtx) -> usize {
    m.slot_targets().iter().filter(|s| matches!(s, SlotTarget::Launch(_))).count()
}

fn params(safety: f64) -> MigrateParams {
    MigrateParams { safety_s: safety, migration_setup_s: 0.0, replan_s: f64::INFINITY, ..MigrateParams::default() }
}

fn inputs(g: f64, survival: Vec<u32>) -> PolicyInputs {
    PolicyInputs { output_survival: OutputSurvival::from_lengths(survival), max_gap_g_s: g }
}

fn hybrid(kind: HybridKind, p: MigrateParams, g: f64, survival: Vec<u32>) -> Hybrid {
    Hybrid::new(kind, p, ReplaceAt::Kill, &inputs(g, survival))
}

/// Pending timer times, ascending, to 10 ms (the schedule's growth refinement).
fn times(m: &MockCtx) -> Vec<f64> {
    let mut ts: Vec<f64> = m.timers.iter().map(|t| (t.0 * 100.0).round() / 100.0).collect();
    ts.sort_by(f64::total_cmp);
    ts
}

/// Fires the earliest pending timer at its time.
fn fire_next(p: &mut dyn RecoveryPolicy, m: &mut MockCtx) -> bool {
    m.timers.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    if m.timers.is_empty() {
        return false;
    }
    let (t, tag) = m.timers.remove(0);
    m.now = m.now.max(t);
    p.on_timer(m, tag);
    true
}

fn report(id: u64, req: &str, dst: WorkerRef, kind: MigrationKind) -> MigrationReport {
    MigrationReport { id: MigrationId(id), req: RequestId(req.into()), src: WorkerRef(0), dst, kind }
}

fn aborted(t: Time, reason: AbortReason) -> MigrationKind {
    MigrationKind::Aborted { t, reason }
}

// ---------------------------------------------------------------------------------------------
// migrate_all

#[test]
fn migrate_all_moves_a_noticed_replicas_decode_requests_and_replaces_it() {
    let mut m = MockCtx::new();
    let fleet = m.add_fleet(ROLE, Market::Spot, 2);
    let ((r0, i0), (r1, _)) = (fleet[0], fleet[1]);
    let (w0, w1) = (worker(&m, r0), worker(&m, r1));
    put(&mut m, w0, running("a", 1_000_000, 10, 0.0));
    put(&mut m, w0, running("b", 500_000, 10, 0.0));
    put(&mut m, w0, RunningView { phase: Phase::WaitingNoKv, ..running("q", 0, 0, 0.0) });
    put(&mut m, w1, running("x", 1000, 10, 0.0));
    let mut p = MigrateAll::new(MigrateParams::default(), ReplaceAt::Kill, &PolicyInputs::default());
    m.notice(&mut p, i0, 120.0);
    // Every decode request goes to the healthy replica's worker; the KV-less one is replayed.
    assert_eq!(migrated(&m), [("a".into(), w1), ("b".into(), w1)]);
    assert_eq!(evicted(&m), ["q"]);
    assert_eq!(launches(&m), 0, "replaced at the loss");
    m.now = 120.0;
    m.kill(&mut p, i0, &["b"]);
    assert_eq!(m.resubmitted(), ["b"]);
    let key = m.key(r0);
    let plans = m.plans();
    assert_eq!((plans.len(), plans[0].replicas[0].target), (1, ReplicaTarget::Existing(key)));
    assert_eq!(m.launched().len(), 1);
    m.activate(&mut p, r0);
}

#[test]
fn migrate_all_packed_instance_launches_once_and_each_replica_moves_its_own() {
    let mut m = MockCtx::new();
    let inst = m.add_instance(ROLE, "t1", Market::Spot, false);
    let rs: Vec<_> = (0..3).map(|_| m.add_replica(LayoutId(0), &[inst])).collect();
    let (rh, _) = m.add_fleet(ROLE, Market::Spot, 1)[0];
    let wh = worker(&m, rh);
    for (k, r) in rs.iter().enumerate() {
        let w = worker(&m, *r);
        put(&mut m, w, running(&format!("r{k}"), 1_000_000, 10, 0.0));
    }
    let p_ = MigrateParams { migration_setup_s: 0.0, ..MigrateParams::default() };
    let mut p = MigrateAll::new(p_.clone(), ReplaceAt::Notice, &PolicyInputs::default());
    // 1 s copies, 2.5 s before `deadline − safety_s`: the three replicas' copies share the
    // instance NIC, so only two fit; the third replica's request is replayed.
    m.notice(&mut p, inst, 3.5);
    assert_eq!((m.plans().len(), m.launched().len()), (3, 1), "one launch for the k notices");
    assert_eq!(migrated(&m), [("r0".into(), wh), ("r1".into(), wh)]);
    assert_eq!(evicted(&m), ["r2"]);
    // The same notice with time for all three moves them all.
    let mut m2 = MockCtx::new();
    let inst = m2.add_instance(ROLE, "t1", Market::Spot, false);
    let rs: Vec<_> = (0..3).map(|_| m2.add_replica(LayoutId(0), &[inst])).collect();
    m2.add_fleet(ROLE, Market::Spot, 1);
    for (k, r) in rs.iter().enumerate() {
        let w = worker(&m2, *r);
        put(&mut m2, w, running(&format!("r{k}"), 1_000_000, 10, 0.0));
    }
    let mut p = MigrateAll::new(p_, ReplaceAt::Kill, &PolicyInputs::default());
    m2.notice(&mut p, inst, 120.0);
    assert_eq!(migrated_ids(&m2), ["r0", "r1", "r2"]);
    // (The replacement at the loss is the shared repair's: see `v3::tests`.)
}

#[test]
fn migrate_all_falls_back_on_aborts_while_the_source_is_noticed() {
    let mut m = MockCtx::new();
    let fleet = m.add_fleet(ROLE, Market::Spot, 2);
    let ((r0, i0), (r1, _)) = (fleet[0], fleet[1]);
    let (w0, w1) = (worker(&m, r0), worker(&m, r1));
    for id in ["a", "b", "c", "d"] {
        put(&mut m, w0, running(id, 100_000, 10, 0.0));
        in_engine(&mut m, id, i0, 10);
    }
    let mut p = MigrateAll::new(MigrateParams::default(), ReplaceAt::Kill, &PolicyInputs::default());
    m.notice(&mut p, i0, 120.0);
    assert_eq!(migrated_ids(&m), ["a", "b", "c", "d"]);
    m.now = 1.0;
    // No room at the destination: §4.4 (an empty survival never finishes in place: replay).
    p.on_migration(&mut m, &report(0, "a", w1, aborted(1.0, AbortReason::NoCapacity)));
    // Preempted: holds no KV, replayed.
    p.on_migration(&mut m, &report(1, "b", w1, aborted(1.0, AbortReason::Preempted)));
    // Other reasons are not re-decided.
    p.on_migration(&mut m, &report(2, "c", w1, aborted(1.0, AbortReason::Cancelled)));
    assert_eq!(evicted(&m), ["a", "b"]);
    // A second report of a decided request changes nothing.
    p.on_migration(&mut m, &report(0, "a", w1, aborted(1.0, AbortReason::NoCapacity)));
    // After the loss the source's aborts are moot.
    m.now = 120.0;
    m.kill(&mut p, i0, &[]);
    p.on_migration(&mut m, &report(3, "d", w1, aborted(120.0, AbortReason::DestKilled)));
    assert_eq!(evicted(&m), ["a", "b"]);
}

#[test]
fn migrate_all_drains_a_request_likely_to_finish_in_place() {
    let mut m = MockCtx::new();
    let fleet = m.add_fleet(ROLE, Market::Spot, 2);
    let (r0, i0) = fleet[0];
    let w0 = worker(&m, r0);
    // A 10 GB copy cannot fit a 5 s lead; every sampled length is 20 and 10 are committed: it
    // finishes in 10 passes (0.2 s), so it is drained, not replayed.
    put(&mut m, w0, running("a", 10_000_000, 10, 0.0));
    in_engine(&mut m, "a", i0, 10);
    let mut p = MigrateAll::new(MigrateParams::default(), ReplaceAt::Kill, &inputs(f64::INFINITY, vec![20; 4]));
    m.notice(&mut p, i0, 5.0);
    assert!(migrated(&m).is_empty() && evicted(&m).is_empty());
}

// ---------------------------------------------------------------------------------------------
// jit_hybrid

/// Two replicas; the first holds `reqs`. Returns (noticed instance, healthy worker).
fn two(m: &mut MockCtx, reqs: Vec<RunningView>) -> (InstanceId, WorkerRef) {
    let fleet = m.add_fleet(ROLE, Market::Spot, 2);
    let w0 = worker(m, fleet[0].0);
    for r in reqs {
        put(m, w0, r);
    }
    (fleet[0].1, worker(m, fleet[1].0))
}

#[test]
fn jit_issues_each_migration_at_its_start() {
    let mut m = MockCtx::new();
    // Deadline 10, safety 1: copies of 2 s and 1 s end at 9 → a: [6, 8], b: [8, 9].
    let (i0, wh) = two(&mut m, vec![running("a", 2_000_000, 10, 0.0), running("b", 1_000_000, 10, 0.0)]);
    let mut h = hybrid(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    m.notice(&mut h, i0, 10.0);
    assert!(migrated(&m).is_empty(), "nothing issued before its start");
    assert_eq!(times(&m), [6.0, 8.0]);
    assert!(fire_next(&mut h, &mut m));
    assert_eq!(migrated(&m), [("a".into(), wh)]);
    assert!(fire_next(&mut h, &mut m));
    assert_eq!(migrated_ids(&m), ["a", "b"]);
    assert!(evicted(&m).is_empty());
}

#[test]
fn jit_never_moves_a_request_that_finished_before_its_start() {
    let mut m = MockCtx::new();
    let (i0, _) = two(&mut m, vec![running("a", 1_000_000, 10, 0.0)]);
    let mut h = hybrid(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    m.notice(&mut h, i0, 10.0);
    assert_eq!(m.timers.len(), 1);
    remove(&mut m, "a"); // completed in place
    fire_next(&mut h, &mut m);
    assert!(migrated(&m).is_empty() && evicted(&m).is_empty());
}

#[test]
fn jit_tight_deadline_issues_now_and_prunes_the_rest() {
    let mut m = MockCtx::new();
    // Window 2 s (deadline 3, safety 1): a (2 s) fits starting now; b does not.
    let (i0, _) = two(&mut m, vec![running("a", 2_000_000, 10, 0.0), running("b", 1_000_000, 10, 0.0)]);
    let mut h = hybrid(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    m.notice(&mut h, i0, 3.0);
    assert_eq!(migrated_ids(&m), ["a"], "start == now: issued at once");
    assert_eq!(evicted(&m), ["b"], "an empty survival never finishes in place: replay now");
    assert!(m.timers.is_empty());
}

#[test]
fn zero_lead_notice_falls_back_for_everything() {
    let mut m = MockCtx::new();
    let (i0, _) = two(&mut m, vec![running("a", 1_000_000, 10, 0.0)]);
    let mut h = hybrid(HybridKind::Jit, params(0.0), f64::INFINITY, vec![12; 10]);
    m.notice(&mut h, i0, 0.0);
    assert!(migrated(&m).is_empty());
    assert_eq!(evicted(&m), ["a"]);
}

#[test]
fn jit_replan_does_not_cancel_a_migration_the_engine_already_aborted() {
    let mut m = MockCtx::new();
    let (i0, wh) = two(&mut m, vec![running("a", 1_000_000, 10, 0.0), running("b", 1_000_000, 10, 0.0)]);
    in_engine(&mut m, "a", i0, 10);
    in_engine(&mut m, "b", i0, 10);
    let mut h = hybrid(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    m.notice(&mut h, i0, 4.0);
    while fire_next(&mut h, &mut m) {}
    assert_eq!(migrated_ids(&m), ["a", "b"]);
    // Both aborted engine-side (their destination died) and b grew past the window: the
    // re-plan at a's report prunes b without cancelling a migration the engine no longer has.
    set_view(&mut m, "b", |r| r.context_tokens = 3_000_000);
    m.now = 2.0;
    h.on_migration(&mut m, &report(0, "a", wh, aborted(2.0, AbortReason::DestKilled)));
    assert!(!m.log.iter().any(|a| matches!(a, Act::CancelMigration(_))));
    assert_eq!(evicted(&m), ["a", "b"]);
    // b's own report later is ignored.
    h.on_migration(&mut m, &report(1, "b", wh, aborted(2.0, AbortReason::DestKilled)));
    assert_eq!(evicted(&m), ["a", "b"]);
}

#[test]
fn jit_replays_a_planned_request_preempted_before_its_start() {
    let mut m = MockCtx::new();
    let (i0, _) = two(&mut m, vec![running("a", 1_000_000, 10, 0.0)]);
    let mut h = hybrid(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    m.notice(&mut h, i0, 10.0);
    set_view(&mut m, "a", |r| r.phase = Phase::WaitingNoKv);
    while fire_next(&mut h, &mut m) {}
    assert!(migrated(&m).is_empty());
    assert_eq!(evicted(&m), ["a"]);
}

#[test]
fn a_request_noticed_on_two_replicas_is_decided_on_each() {
    let mut m = MockCtx::new();
    let fleet = m.add_fleet(ROLE, Market::Spot, 3);
    let (w0, w1) = (worker(&m, fleet[0].0), worker(&m, fleet[1].0));
    put(&mut m, w0, running("a", 1_000_000, 10, 0.0));
    let mut h = hybrid(HybridKind::Jit, params(0.0), f64::INFINITY, vec![]);
    m.notice(&mut h, fleet[0].1, 0.5);
    assert_eq!(evicted(&m), ["a"]);
    // Rerouted to the second replica, which is then noticed too.
    remove(&mut m, "a");
    put(&mut m, w1, running("a", 1_000_000, 10, 0.0));
    m.notice(&mut h, fleet[1].1, 0.5);
    assert_eq!(evicted(&m), ["a", "a"]);
}

#[test]
fn a_copy_completing_onto_a_noticed_replica_joins_its_plan() {
    let mut m = MockCtx::new();
    // A third replica stays healthy: the re-plan prices the copy towards it.
    let fleet = m.add_fleet(ROLE, Market::Spot, 3);
    let (w0, w1) = (worker(&m, fleet[0].0), worker(&m, fleet[1].0));
    put(&mut m, w0, running("a", 1_000_000, 10, 0.0));
    let mut h = hybrid(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    m.notice(&mut h, fleet[0].1, 4.0);
    fire_next(&mut h, &mut m);
    assert_eq!(migrated(&m), [("a".into(), w1)]);
    m.now = 2.5;
    m.notice(&mut h, fleet[1].1, 3.0);
    remove(&mut m, "a");
    put(&mut m, w1, running("a", 1_000_000, 10, 2.5));
    h.on_migration(&mut m, &report(0, "a", w1, MigrationKind::Completed { t: 2.5 }));
    // No time left to move it again: replayed.
    assert_eq!(evicted(&m), ["a"]);
}

#[test]
fn hybrid_timers_and_repair_retries_use_disjoint_tags() {
    let mut m = MockCtx::new();
    let fleet = m.add_fleet(ROLE, Market::Spot, 3);
    let (w0, w1) = (worker(&m, fleet[0].0), worker(&m, fleet[1].0));
    put(&mut m, w0, running("a", 1_000_000, 10, 0.0));
    let mut h = hybrid(HybridKind::Jit, params(1.0), f64::INFINITY, vec![]);
    m.notice(&mut h, fleet[0].1, 10.0);
    // A lost standby's replacement is refused until 5: a repair retry beside the issue timer
    // (a refused replica launch is the driver's own retry, not a policy timer).
    let sb = m.add_instance(ROLE, "t1", Market::Spot, true);
    m.unavailable.insert(Market::Spot, 5.0);
    m.kill(&mut h, sb, &[]);
    let tags = m.timer_tags();
    assert_eq!(tags.len(), 2);
    assert!(tags.iter().any(|t| *t < 1 << 32) && tags.iter().any(|t| *t >= 1 << 32), "{tags:?}");
    while fire_next(&mut h, &mut m) {}
    assert_eq!(m.launched().len(), 1, "the retry launched");
    assert_eq!(migrated(&m), [("a".into(), w1)], "the issue timer migrated");
}

#[test]
fn hybrid_packed_instance_launches_once_and_each_replica_plans_its_own() {
    let mut m = MockCtx::new();
    let inst = m.add_instance(ROLE, "t1", Market::Spot, false);
    let rs: Vec<_> = (0..2).map(|_| m.add_replica(LayoutId(0), &[inst])).collect();
    let (rh, _) = m.add_fleet(ROLE, Market::Spot, 1)[0];
    let wh = worker(&m, rh);
    for (k, r) in rs.iter().enumerate() {
        let w = worker(&m, *r);
        put(&mut m, w, running(&format!("r{k}"), 1_000_000, 10, 0.0));
    }
    let mut h = Hybrid::new(HybridKind::Jit, params(1.0), ReplaceAt::Notice, &inputs(f64::INFINITY, vec![]));
    m.notice(&mut h, inst, 10.0);
    assert_eq!(m.launched().len(), 1, "one launch for the k notices");
    // Each replica has its own source queue: both copies are timed to end at 9.
    assert_eq!(times(&m), [8.0, 8.0]);
    while fire_next(&mut h, &mut m) {}
    assert_eq!(migrated(&m), [("r0".into(), wh), ("r1".into(), wh)]);
}

// ---------------------------------------------------------------------------------------------
// admission_hybrid

#[test]
fn admission_selects_only_slo_positive_requests() {
    // g = 1 s. a: recompute 4 s misses g, its 0.04 s copy meets it → ΔP > 0. b: recompute 0.5 s
    // meets g → ΔP = 0, not selected at λ = 0; it cannot finish in place: replayed now.
    let mut m = MockCtx::new();
    let (i0, _) = two(&mut m, vec![running("a", 40_000, 10, 0.0), running("b", 5000, 10, 0.0)]);
    let mut h = hybrid(HybridKind::Admission, params(1.0), 1.0, vec![1_000_000; 4]);
    m.notice(&mut h, i0, 30.0);
    assert_eq!(evicted(&m), ["b"]);
    while fire_next(&mut h, &mut m) {}
    assert_eq!(migrated_ids(&m), ["a"]);
}

#[test]
fn admission_drains_a_request_likely_to_finish() {
    let mut m = MockCtx::new();
    let (i0, _) = two(&mut m, vec![running("a", 40_000, 10, 0.0)]);
    // Every sampled length is 20: with 10 committed it ends within 10 tokens.
    let mut h = hybrid(HybridKind::Admission, params(1.0), 1.0, vec![20; 4]);
    m.notice(&mut h, i0, 30.0);
    while fire_next(&mut h, &mut m) {}
    assert!(migrated(&m).is_empty() && evicted(&m).is_empty(), "drained in place");
}

#[test]
fn admission_lambda_inf_is_pure_work() {
    let mut m = MockCtx::new();
    let (i0, _) = two(&mut m, vec![running("b", 5000, 10, 0.0)]);
    let p = MigrateParams { lambda: f64::INFINITY, ..params(1.0) };
    let mut h = hybrid(HybridKind::Admission, p, 1.0, vec![1_000_000; 4]);
    m.notice(&mut h, i0, 30.0);
    while fire_next(&mut h, &mut m) {}
    assert_eq!(migrated_ids(&m), ["b"], "recompute meets g, but λ = ∞ values the work");
}

// ---------------------------------------------------------------------------------------------
// oracle_admission

#[test]
fn oracle_finishes_in_place_migrates_and_replays_by_true_lengths() {
    let mut m = MockCtx::new();
    let reqs = vec![running("cheap", 5000, 10, 0.0), running("long", 40_000, 10, 0.0), running("short", 40_000, 10, 0.0)];
    let (i0, wh) = two(&mut m, reqs);
    // short: 100 tokens left (2 s < 10 s): finishes in place. long: its replay (4 s) misses g,
    // its copy meets it: moved. cheap: its replay (0.5 s) meets g as well as a copy would;
    // λ = 0 and the byte tie-break leave it unplanned, and it cannot finish: replayed now.
    m.targets.insert(RequestId("short".into()), 110);
    m.targets.insert(RequestId("long".into()), 100_000);
    m.targets.insert(RequestId("cheap".into()), 100_000);
    let mut h = hybrid(HybridKind::Oracle, params(1.0), 1.0, vec![]);
    m.notice(&mut h, i0, 10.0);
    while fire_next(&mut h, &mut m) {}
    assert_eq!(migrated(&m), [("long".into(), wh)]);
    assert_eq!(evicted(&m), ["cheap"]);
}

#[test]
fn only_the_oracle_reads_target_lengths() {
    // The target says a finishes now; the (empty) survival says it continues.
    for (kind, replayed) in [(HybridKind::Jit, true), (HybridKind::Admission, true), (HybridKind::Oracle, false)] {
        let mut m = MockCtx::new();
        let (i0, _) = two(&mut m, vec![running("a", 1_000_000, 10, 0.0)]);
        m.targets.insert(RequestId("a".into()), 10);
        let mut h = hybrid(kind, params(0.0), f64::INFINITY, vec![]);
        m.notice(&mut h, i0, 0.5);
        assert_eq!(evicted(&m).len() == 1, replayed, "{kind:?}");
    }
}

// ---------------------------------------------------------------------------------------------
// build_v3

#[test]
fn build_v3_builds_the_migration_policies() {
    // No periodic re-plan: by a re-plan at 2 s the request's gap since its last commit would
    // already miss g, and `admission_hybrid` would rightly stop valuing the copy.
    let migrate = MigrateParams { replan_s: f64::INFINITY, ..MigrateParams::default() };
    let params = PolicyParams { replace_at: Some(ReplaceAt::Notice), migrate, ..PolicyParams::default() };
    for name in ["migrate_all", "jit_hybrid", "admission_hybrid", "oracle_admission"] {
        let mut p = build_v3(name, &params, &inputs(1.0, vec![])).unwrap();
        assert_eq!(p.name(), name);
        // Replaced at the notice: one launch, one migration (its recompute misses g = 1 s).
        let mut m = MockCtx::new();
        let (i0, _) = two(&mut m, vec![running("a", 40_000, 10, 0.0)]);
        m.targets.insert(RequestId("a".into()), 100_000);
        m.notice(&mut *p, i0, 120.0);
        while fire_next(&mut *p, &mut m) {}
        assert_eq!(m.launched().len(), 1, "{name}");
        assert_eq!(migrated_ids(&m), ["a"], "{name}");
    }
}
