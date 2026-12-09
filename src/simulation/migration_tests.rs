//! SPOTLAB: patch 8 tests (docs/design/migration.md §7): decode migration
//! (begin, shell accounting, freeze, delivery, aborts, kills, cancels, the
//! per-source queue, `two_phase`), eviction, and P/D hand-off byte sizing.
//! A child module of the engine, so it can look inside workers.

use super::*;
use crate::config::{
    FabricConfig, FabricLink, HandoffBytes, HardwareConfig, LayerClass, MemoryConfig, ParallelConfig,
    Precision, WeightStream,
};
use crate::scheduler::SchedulingPolicy;

fn model() -> ModelSpec {
    ModelSpec {
        name: "test-dense".into(),
        hidden_dim: 1024,
        max_seq_len: 8192,
        attention_precision: Precision::Bf16,
        activation_bytes: 2,
        weights: vec![WeightStream {
            scale: None,
            precision: Precision::Bf16,
            active_params: 1_000_000_000,
            resident_params: 1_000_000_000,
            routing: None,
        }],
        layers: vec![LayerClass::Attention {
            count: 8,
            heads: 8,
            head_dim: 128,
            kv_heads: 8,
            kv_shared: false,
            window: 0,
            kv_precision: Precision::Bf16,
        }],
    }
}

fn scheduler(max_num_seqs: u32, kv_blocks: u64) -> SchedulerConfig {
    SchedulerConfig {
        max_num_batched_tokens: 8192,
        max_num_seqs,
        max_waiting: 0,
        enable_chunked_prefill: false,
        mix_prefill_with_decode: true,
        overlap_schedule: false,
        prefill_delayer_max_passes: 0,
        idle_pass_s: 0.0,
        long_prefill_decode_interval: 0,
        long_prefill_min_tokens: 262_144,
        long_prefill_token_threshold: 0,
        max_num_partial_prefills: 1,
        block_size: 16,
        gpu_memory_utilization: 0.9,
        kv_cache_capacity: kv_blocks * model().kv_storage_bytes(16),
        max_model_len: None,
        policy: SchedulingPolicy::FCFS,
        enable_preemption_free: false,
        enable_cascade_attention: false,
        balance_set: None,
        admission: Default::default(),
        enable_prefix_caching: true,
        handoff_bytes: Default::default(),
        pipeline: Default::default(),
        async_scheduling: None,
        async_stop: None,
    }
}

fn cluster(num_workers: u32) -> ClusterSpec {
    let mut c: ClusterSpec = toml::from_str("hardware = \"b200\"").unwrap();
    c.hardware = HardwareConfig {
        name: "test".into(),
        flops_fp4: None,
        flops_fp8: None,
        flops_bf16: Some(1e15),
        flops_fp16: Some(1e15),
        memory_bandwidth: 1e12,
        memory_capacity: 80_000_000_000,
        memory: None,
        fabric: Some(FabricConfig {
            gpus_per_node: 1,
            scale_up: FabricLink {
                bandwidth: 4e11,
                latency: 2e-6,
                in_network_reduction: false,
            },
            scale_out: None,
        }),
    };
    c.parallel = ParallelConfig::default();
    c.num_workers = num_workers;
    c.memory = MemoryConfig::default();
    c
}

/// One prefill worker and `decode` decode workers; migrations run over the
/// `link_bw` core edge between decode workers.
fn pd_with(decode: u32, link_bw: f64, sched: SchedulerConfig) -> Engine {
    let topo = DisaggTopology {
        prefill: cluster(1),
        decode: cluster(decode),
        kv_link_bw: Some(link_bw),
    };
    Engine::new(
        Topology::from_disagg(&topo, model(), sched)
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    )
}

fn pd(link_bw: f64) -> Engine {
    pd_with(2, link_bw, scheduler(16, 512))
}

fn decoders(e: &Engine) -> Vec<WorkerId> {
    e.pool_members(e.decode_pool().unwrap())
        .into_iter()
        .map(|(w, _)| w)
        .collect()
}

/// The request as its worker holds it.
fn held(e: &Engine, id: &str) -> Option<HeldRequest> {
    let w = e.request_worker(id)?;
    e.worker_requests(w)?.into_iter().find(|r| r.id == id)
}

/// Step until `id` decodes on a decode worker with at least `out` tokens.
fn decode_until(e: &mut Engine, id: &str, out: u32) -> Vec<StepOutcome> {
    let mut v = Vec::new();
    loop {
        let w = e.request_worker(id);
        if w.is_some_and(|w| decoders(e).contains(&w))
            && held(e, id).is_some_and(|h| h.output_tokens >= out && !h.prefill)
        {
            return v;
        }
        v.push(e.step().unwrap());
    }
}

fn run(e: &mut Engine) -> Vec<StepOutcome> {
    let mut out = Vec::new();
    while !e.is_idle() {
        out.push(e.step().unwrap());
    }
    out
}

fn migs(outs: &[StepOutcome]) -> Vec<MigrationEvent> {
    outs.iter().flat_map(|o| o.migrations.iter().cloned()).collect()
}

fn other(e: &Engine, w: WorkerId) -> WorkerId {
    decoders(e).into_iter().find(|&d| d != w).unwrap()
}

fn slot(e: &Engine, w: WorkerId) -> (PoolId, usize) {
    e.topology.slot_of[&w]
}

fn inbound(e: &Engine, w: WorkerId) -> usize {
    let (p, s) = slot(e, w);
    e.topology.pools[p].worker(s).scheduler.num_inbound()
}

fn free_blocks(e: &Engine, w: WorkerId) -> u64 {
    e.worker_free_blocks(w).unwrap()
}

fn committed(outs: &[StepOutcome], id: &str) -> u32 {
    outs.iter()
        .flat_map(|o| o.committed.iter())
        .filter(|c| &*c.request_id == id)
        .map(|c| c.tokens)
        .sum()
}

// ----------------------------------------------------------------------
// The mechanism end to end

/// A migrated request resumes on the destination with no recomputed token:
/// no prefill pass there, every target token produced exactly once, and
/// the pause from its last source commit to its first destination commit
/// ≈ bytes / rate + setup.
#[test]
fn stop_and_copy_resumes_without_recompute_and_pauses_bytes_over_rate() {
    let rate = 1e9;
    let mut e = pd(rate);
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
    let mut outs = decode_until(&mut e, "a", 20);
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    let shell_blocks = e.migration_blocks("a").unwrap();
    let free0 = free_blocks(&e, dst);
    e.begin_migration("a", dst, 7).unwrap();
    assert_eq!(inbound(&e, dst), 1);
    assert_eq!(free_blocks(&e, dst), free0 - shell_blocks, "reserved at once");
    let after = run(&mut e);
    outs.extend(after);
    let ev = migs(&outs);
    assert_eq!(ev.len(), 2, "{ev:?}");
    let MigrationEventKind::Frozen { t: tf, bytes, .. } = ev[0].kind else {
        panic!("{ev:?}")
    };
    let MigrationEventKind::Completed { t: tc } = ev[1].kind else {
        panic!("{ev:?}")
    };
    assert_eq!((ev[0].src, ev[0].dst, ev[0].mig_id), (src, dst, 7));
    let n_freeze_bytes = bytes as f64;
    let expect = n_freeze_bytes / rate + MigrationConfig::default().setup_s;
    assert!(((tc - tf) - expect).abs() < 1e-6, "{} vs {expect}", tc - tf);
    // Zero recompute: no prefill pass for `a` after the freeze, and each
    // output token produced once.
    let prefill_after: usize = outs
        .iter()
        .filter_map(|o| o.iteration.as_ref())
        .filter(|it| it.start_time >= tf)
        .flat_map(|it| it.progress.iter())
        .filter(|p| &*p.request_id == "a" && p.was_prefill)
        .count();
    assert_eq!(prefill_after, 0);
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    assert_eq!(done.len(), 1);
    assert_eq!(done[0].num_output_tokens, 300);
    assert_eq!(done[0].num_preemptions, 0);
    assert_eq!(done[0].worker, Some(dst.0));
    assert_eq!(committed(&outs, "a"), 300);
    // Pause: last commit at or before the freeze, first commit after it.
    let commits: Vec<f64> = outs
        .iter()
        .flat_map(|o| o.committed.iter())
        .filter(|c| &*c.request_id == "a")
        .map(|c| c.t_end)
        .collect();
    let last_src = commits.iter().copied().filter(|&t| t <= tf).fold(f64::MIN, f64::max);
    let first_dst = commits.iter().copied().filter(|&t| t > tf).fold(f64::MAX, f64::min);
    let pause = first_dst - last_src;
    assert!(pause >= expect && pause < expect + 0.05, "pause {pause} vs {expect}");
    // Nothing left behind.
    assert_eq!(inbound(&e, dst), 0);
    assert_eq!(e.migrations_in_flight(), 0);
    let total = e.topology.pools[slot(&e, src).0].worker(slot(&e, src).1).scheduler.kv_cache_manager().total_blocks() as u64;
    assert_eq!(free_blocks(&e, src), total);
    assert_eq!(free_blocks(&e, dst), total);
}

#[test]
fn begin_refuses_bad_preconditions_and_no_capacity() {
    let mut e = pd(1e9);
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
    decode_until(&mut e, "a", 5);
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    let pre = MigrationAbortReason::Precondition;
    assert_eq!(e.begin_migration("nope", dst, 1).unwrap_err().reason, pre);
    assert_eq!(e.begin_migration("a", src, 1).unwrap_err().reason, pre);
    assert_eq!(e.begin_migration("a", WorkerId(0), 1).unwrap_err().reason, pre, "prefill pool");
    // A full destination.
    let (p, s) = slot(&e, dst);
    let free = free_blocks(&e, dst) as u32;
    let mut filler = Request::new("filler".into(), 0, 0.0, free * 16, 1);
    e.topology.pools[p]
        .worker_mut(s)
        .scheduler
        .kv_cache_manager_mut()
        .allocate_blocks(&mut filler, free * 16)
        .unwrap();
    let r = e.begin_migration("a", dst, 1).unwrap_err();
    assert_eq!(r.reason, MigrationAbortReason::NoCapacity);
    assert_eq!(inbound(&e, dst), 0);
    // Draining destination.
    e.topology.pools[p]
        .worker_mut(s)
        .scheduler
        .kv_cache_manager_mut()
        .free_request(&mut filler);
    e.drain_worker(p, dst).unwrap();
    assert_eq!(e.begin_migration("a", dst, 1).unwrap_err().reason, pre);
}

// ----------------------------------------------------------------------
// Aborts before the freeze

/// A queued request finishes while it waits behind its source's head: at
/// the next boundary its migration aborts `Finished`, the shell goes, and it
/// completes on its source.
#[test]
fn a_request_finishing_before_its_freeze_aborts_finished() {
    let mut e = pd(1e8);
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 400));
    e.submit(Request::new("x".into(), 0, 0.0, 1000, 2));
    e.submit(Request::new("b".into(), 0, 0.0, 1000, 40));
    decode_until(&mut e, "b", 5);
    let src = e.request_worker("a").unwrap();
    assert_eq!(e.request_worker("b"), Some(src));
    let dst = other(&e, src);
    e.begin_migration("a", dst, 1).unwrap();
    e.begin_migration("b", dst, 2).unwrap();
    let outs = run(&mut e);
    let ev: Vec<_> = migs(&outs).into_iter().filter(|m| m.req_id == "b").collect();
    assert_eq!(ev.len(), 1, "{ev:?}");
    assert!(matches!(
        ev[0].kind,
        MigrationEventKind::Aborted { reason: MigrationAbortReason::Finished, .. }
    ));
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    let b = done.iter().find(|d| d.request_id == "b").unwrap();
    assert_eq!((b.worker, b.num_output_tokens), (Some(src.0), 40));
    assert_eq!(inbound(&e, dst), 0);
}

/// Convergence (commit at retirement): a request whose final pass is in flight still holds
/// only its retired tokens, so `begin_migration` accepts it; the pass retires it at its
/// boundary, before any freeze, and the migration aborts `Finished`. (Before the convergence
/// the pass's tokens counted at formation and `begin_migration` refused it.)
#[test]
fn a_request_whose_final_pass_is_in_flight_aborts_finished() {
    let mut e = pd(1e9);
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 21));
    decode_until(&mut e, "a", 20);
    while !e.has_batches_in_flight() {
        e.step().unwrap();
    }
    let src = e.request_worker("a").unwrap();
    e.begin_migration("a", other(&e, src), 1).unwrap();
    let outs = run(&mut e);
    let ev = migs(&outs);
    assert_eq!(ev.len(), 1, "{ev:?}");
    assert!(matches!(ev[0].kind, MigrationEventKind::Aborted { reason: MigrationAbortReason::Finished, .. }));
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    assert_eq!((done[0].worker, done[0].num_output_tokens), (Some(src.0), 21));
}

/// Preempted (its KV lost) before the freeze: aborts `Preempted`.
#[test]
fn a_request_preempted_before_its_freeze_aborts_preempted() {
    let mut e = pd(1e9);
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
    decode_until(&mut e, "a", 10);
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    e.begin_migration("a", dst, 1).unwrap();
    // Preempt it by hand, as the scheduler would.
    let (p, s) = slot(&e, src);
    let now = e.current_time();
    let sched = &mut e.topology.pools[p].worker_mut(s).scheduler;
    let mut r = sched.take_running("a").unwrap();
    sched.release_handed_off(&mut r);
    r.preempt();
    sched.add_request_at(r, now);
    let outs = run(&mut e);
    let ev = migs(&outs);
    assert!(matches!(
        ev[0].kind,
        MigrationEventKind::Aborted { reason: MigrationAbortReason::Preempted, .. }
    ), "{ev:?}");
    assert_eq!(inbound(&e, dst), 0);
    assert_eq!(outs.iter().flat_map(|o| o.completions.iter()).count(), 1);
}

/// Top-up failure at the freeze: aborts `NoCapacity`, the request keeps
/// decoding on its source. The queue (one head) makes `b` wait while `a`'s
/// slow copy runs, so `b` grows past its reservation; its destination is
/// then filled.
#[test]
fn top_up_failure_aborts_no_capacity_and_the_request_stays() {
    let mut e = pd(2e8);
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 400));
    e.submit(Request::new("x".into(), 0, 0.0, 1000, 2));
    e.submit(Request::new("b".into(), 0, 0.0, 1000, 400));
    decode_until(&mut e, "b", 2);
    decode_until(&mut e, "a", 2);
    let (wa, wb) = (e.request_worker("a").unwrap(), e.request_worker("b").unwrap());
    // Both on one source.
    let src = if wa == wb {
        wa
    } else {
        panic!("round robin put a and b on different decoders; adjust the test")
    };
    let dst = other(&e, src);
    e.begin_migration("a", dst, 1).unwrap();
    e.begin_migration("b", dst, 2).unwrap();
    // Fill dst once `a` froze (topped up) and `b` waits behind it.
    let mut outs = Vec::new();
    while e.migrations_frozen() == 0 {
        outs.push(e.step().unwrap());
    }
    let (p, s) = slot(&e, dst);
    let free = free_blocks(&e, dst) as u32;
    let mut filler = Request::new("filler".into(), 0, 0.0, free * 16, 1);
    e.topology.pools[p]
        .worker_mut(s)
        .scheduler
        .kv_cache_manager_mut()
        .allocate_blocks(&mut filler, free * 16)
        .unwrap();
    outs.extend(run(&mut e));
    let ev = migs(&outs);
    let b: Vec<_> = ev.iter().filter(|m| m.req_id == "b").collect();
    assert!(matches!(
        b[0].kind,
        MigrationEventKind::Aborted { reason: MigrationAbortReason::NoCapacity, .. }
    ), "{ev:?}");
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    let db = done.iter().find(|d| d.request_id == "b").unwrap();
    assert_eq!(db.worker, Some(src.0));
    assert_eq!(db.num_output_tokens, 400);
}

// ----------------------------------------------------------------------
// The per-source queue

/// With one head per source, the second migration freezes only after the
/// first delivered; with two heads both freeze at the first boundary.
#[test]
fn per_source_queue_limits_heads_in_flight() {
    for (cap, together) in [(Some(1), false), (Some(2), true)] {
        let mut e = pd(1e9);
        e.set_migration_config(MigrationConfig {
            max_concurrent_per_source: cap,
            ..MigrationConfig::default()
        });
        e.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
        e.submit(Request::new("x".into(), 0, 0.0, 1000, 300));
        e.submit(Request::new("b".into(), 0, 0.0, 1000, 300));
        decode_until(&mut e, "b", 2);
        decode_until(&mut e, "a", 2);
        let src = e.request_worker("a").unwrap();
        assert_eq!(e.request_worker("b"), Some(src));
        let dst = other(&e, src);
        e.begin_migration("a", dst, 1).unwrap();
        e.begin_migration("b", dst, 2).unwrap();
        assert_eq!(inbound(&e, dst), 2, "both reserved at begin");
        let ev = migs(&run(&mut e));
        let t = |id: &str, f: fn(&MigrationEventKind) -> Option<f64>| {
            ev.iter().filter(|m| m.req_id == id).find_map(|m| f(&m.kind)).unwrap()
        };
        let frozen = |k: &MigrationEventKind| match k {
            MigrationEventKind::Frozen { t, .. } => Some(*t),
            _ => None,
        };
        let completed = |k: &MigrationEventKind| match k {
            MigrationEventKind::Completed { t } => Some(*t),
            _ => None,
        };
        if together {
            assert_eq!(t("a", frozen), t("b", frozen));
        } else {
            assert!(t("b", frozen) >= t("a", completed));
        }
    }
}

// ----------------------------------------------------------------------
// Kills

#[test]
fn source_killed_before_the_freeze_fails_the_request_normally() {
    let mut e = pd(1e9);
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
    decode_until(&mut e, "a", 10);
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    e.begin_migration("a", dst, 1).unwrap();
    let d = e.decode_pool().unwrap();
    e.kill_worker(d, src).unwrap();
    assert_eq!(inbound(&e, dst), 0);
    let out = e.step().unwrap();
    assert!(matches!(
        out.migrations[0].kind,
        MigrationEventKind::Aborted { reason: MigrationAbortReason::SourceKilled, .. }
    ));
    assert_eq!(out.failed.len(), 1);
    assert_eq!(out.failed[0].reason, FailureReason::WorkerKilled);
}

/// Frozen: the flow is cancelled, the shell released, the request fails
/// with its progress (its last pass ended at or before the freeze).
#[test]
fn source_killed_after_the_freeze_fails_with_progress_kept() {
    let mut e = pd(1e8);
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
    decode_until(&mut e, "a", 10);
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    e.begin_migration("a", dst, 1).unwrap();
    let mut out_before = 0;
    while e.migrations_frozen() == 0 {
        e.step().unwrap();
    }
    if let Some(h) = held(&e, "a") {
        out_before = h.output_tokens;
    }
    let d = e.decode_pool().unwrap();
    e.kill_worker(d, src).unwrap();
    assert_eq!(inbound(&e, dst), 0);
    assert_eq!(e.migrations_in_flight(), 0);
    let out = e.step().unwrap();
    assert!(matches!(
        out.migrations[0].kind,
        MigrationEventKind::Aborted { reason: MigrationAbortReason::SourceKilled, .. }
    ));
    let f = &out.failed[0];
    assert_eq!(f.reason, FailureReason::WorkerKilled);
    assert!(f.request.num_output_tokens >= 10.max(out_before));
    assert!(f.request.kv_blocks.is_empty());
}

#[test]
fn destination_killed_before_the_freeze_leaves_the_request_alone() {
    let mut e = pd(1e9);
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
    decode_until(&mut e, "a", 10);
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    e.begin_migration("a", dst, 1).unwrap();
    let d = e.decode_pool().unwrap();
    e.kill_worker(d, dst).unwrap();
    let outs = run(&mut e);
    let ev = migs(&outs);
    assert!(matches!(
        ev[0].kind,
        MigrationEventKind::Aborted { reason: MigrationAbortReason::DestKilled, .. }
    ));
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    assert_eq!((done[0].worker, done[0].num_output_tokens), (Some(src.0), 300));
}

/// Frozen: the request returns to its source's running set, still holding
/// its source KV, and finishes there with nothing recomputed.
#[test]
fn destination_killed_while_frozen_readmits_on_the_source() {
    let mut e = pd(1e8);
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
    decode_until(&mut e, "a", 10);
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    e.begin_migration("a", dst, 1).unwrap();
    while e.migrations_frozen() == 0 {
        e.step().unwrap();
    }
    let d = e.decode_pool().unwrap();
    e.kill_worker(d, dst).unwrap();
    assert_eq!(e.request_worker("a"), Some(src));
    let outs = run(&mut e);
    assert!(matches!(
        migs(&outs)[0].kind,
        MigrationEventKind::Aborted { reason: MigrationAbortReason::DestKilled, .. }
    ));
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    assert_eq!(done.len(), 1);
    assert_eq!((done[0].worker, done[0].num_output_tokens), (Some(src.0), 300));
    assert_eq!(done[0].num_preemptions, 0);
    let prefills = outs
        .iter()
        .filter_map(|o| o.iteration.as_ref())
        .flat_map(|it| it.progress.iter())
        .filter(|p| &*p.request_id == "a" && p.was_prefill)
        .count();
    assert_eq!(prefills, 0);
}

/// Review (low): an abort after the freeze reports the bytes its flow moved
/// (billed as transfer): elapsed × rate, less than the migration's bytes.
#[test]
fn an_abort_while_frozen_reports_the_bytes_moved() {
    let rate = 1e8;
    let mut e = pd(rate);
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
    decode_until(&mut e, "a", 10);
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    e.begin_migration("a", dst, 1).unwrap();
    let mut outs: Vec<StepOutcome> = Vec::new();
    while migs(&outs).is_empty() {
        outs.push(e.step().unwrap());
    }
    let MigrationEventKind::Frozen { t: tf, bytes, .. } = migs(&outs)[0].kind else {
        panic!("{:?}", migs(&outs))
    };
    // Run a while into the copy (it takes bytes / rate), then kill the destination.
    let t_kill = tf + 0.5 * bytes as f64 / rate;
    while e.next_event_time().is_some_and(|t| t <= t_kill) {
        e.step().unwrap();
    }
    e.advance_to(t_kill);
    let d = e.decode_pool().unwrap();
    e.kill_worker(d, dst).unwrap();
    let outs = run(&mut e);
    let MigrationEventKind::Aborted { reason, moved, .. } = migs(&outs)[0].kind else {
        panic!("{:?}", migs(&outs))
    };
    assert_eq!(reason, MigrationAbortReason::DestKilled);
    let expect = (t_kill - tf - MigrationConfig::default().setup_s) * rate;
    assert!(moved > 0 && moved < bytes, "{moved} of {bytes}");
    assert!((moved as f64 - expect).abs() <= 1e-6 * bytes as f64 + 1.0, "{moved} vs {expect}");
}

/// Delivery and a destination kill at the same t: the engine's events come
/// first, so the request lands, then fails on the destination normally.
#[test]
fn completion_then_kill_at_the_same_t_fails_on_the_destination() {
    let mut e = pd(1e9);
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
    decode_until(&mut e, "a", 10);
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    e.begin_migration("a", dst, 1).unwrap();
    loop {
        let o = e.step().unwrap();
        if o
            .migrations
            .iter()
            .any(|m| matches!(m.kind, MigrationEventKind::Completed { .. }))
        {
            break;
        }
    }
    assert_eq!(e.request_worker("a"), Some(dst));
    let d = e.decode_pool().unwrap();
    e.kill_worker(d, dst).unwrap();
    let out = e.step().unwrap();
    assert!(out.migrations.is_empty());
    assert_eq!(out.failed.len(), 1);
    assert_eq!(out.failed[0].worker, Some(dst));
}

// ----------------------------------------------------------------------
// Draining, cancels, cancel_migration

/// A drained source whose last request is frozen is not retired until the
/// copy delivers; a destination holding a shell is not either.
#[test]
fn a_drained_source_is_not_retired_mid_copy() {
    let mut e = pd(1e8);
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
    decode_until(&mut e, "a", 10);
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    let d = e.decode_pool().unwrap();
    e.begin_migration("a", dst, 1).unwrap();
    e.drain_worker(d, src).unwrap();
    let mut removed_at = None;
    let mut delivered_at = None;
    while !e.is_idle() {
        let o = e.step().unwrap();
        if let Some(WorkerEvent::Removed { worker, .. }) = o.worker_event {
            assert_eq!(worker, src);
            removed_at = Some(o.time);
        }
        for m in &o.migrations {
            if let MigrationEventKind::Completed { t } = m.kind {
                delivered_at = Some(t);
            }
        }
    }
    assert!(removed_at.unwrap() >= delivered_at.unwrap());
}

#[test]
fn cancel_while_queued_aborts_and_defers_as_usual() {
    let mut e = pd(1e9);
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
    decode_until(&mut e, "a", 10);
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    e.begin_migration("a", dst, 1).unwrap();
    assert_eq!(
        e.cancel_request("a"),
        Ok(CancelOutcome::Removed(CancelLocation::Running))
    );
    assert_eq!(inbound(&e, dst), 0);
    let outs = run(&mut e);
    assert!(matches!(
        migs(&outs)[0].kind,
        MigrationEventKind::Aborted { reason: MigrationAbortReason::Cancelled, .. }
    ));
    assert!(outs.iter().any(|o| o.cancelled == ["a"]));
    assert!(outs.iter().all(|o| o.completions.is_empty()));
}

#[test]
fn cancel_while_frozen_removes_now_and_frees_both_sides() {
    let mut e = pd(1e8);
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
    decode_until(&mut e, "a", 10);
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    e.begin_migration("a", dst, 1).unwrap();
    while e.migrations_frozen() == 0 {
        e.step().unwrap();
    }
    assert_eq!(
        e.cancel_request("a"),
        Ok(CancelOutcome::Removed(CancelLocation::Migrating))
    );
    assert_eq!(e.migrations_in_flight(), 0);
    assert_eq!(e.cancelled, ["a"], "listed by the next step");
    run(&mut e);
    let total = e.topology.pools[slot(&e, src).0]
        .worker(slot(&e, src).1)
        .scheduler
        .kv_cache_manager()
        .total_blocks() as u64;
    assert_eq!(free_blocks(&e, src), total);
    assert_eq!(free_blocks(&e, dst), total);
}

#[test]
fn cancel_migration_before_the_freeze_aborts_policy_after_is_an_error() {
    let mut e = pd(1e8);
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
    decode_until(&mut e, "a", 10);
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    e.begin_migration("a", dst, 1).unwrap();
    e.cancel_migration(1).unwrap();
    assert_eq!(inbound(&e, dst), 0);
    let o = e.step().unwrap();
    assert!(matches!(
        o.migrations[0].kind,
        MigrationEventKind::Aborted { reason: MigrationAbortReason::Policy, .. }
    ));
    e.begin_migration("a", dst, 2).unwrap();
    while e.migrations_frozen() == 0 {
        e.step().unwrap();
    }
    assert!(e.cancel_migration(2).is_err());
    let outs = run(&mut e);
    assert_eq!(outs.iter().flat_map(|o| o.completions.iter()).next().unwrap().worker, Some(dst.0));
}

// ----------------------------------------------------------------------
// Shell accounting (§3.2)

#[test]
fn a_shell_counts_toward_max_num_seqs_and_admission_but_is_invisible() {
    let mut e = pd_with(2, 1e9, scheduler(1, 512));
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
    decode_until(&mut e, "a", 5);
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    e.begin_migration("a", dst, 1).unwrap();
    let (p, s) = slot(&e, dst);
    let sched = &e.topology.pools[p].worker(s).scheduler;
    // max_num_seqs = 1 is taken by the shell.
    assert_eq!(sched.seqs_held(), 1);
    assert_eq!(sched.locate("mig:a"), None);
    assert_eq!(sched.committed_working_set_blocks(), sched.kv_cache_manager().blocks_for_context(sched.inbound_tokens("a").unwrap()));
    let mut probe = Request::new("p".into(), 0, 0.0, 100, 10);
    probe.prompt_block_hashes = vec![1, 2, 3];
    assert_eq!(sched.kv_cache_manager().peek_prefix_cache(&probe).total_cached_tokens, 0);
    // Preemption-free admission counts the shell at its peak.
    let peak = sched.kv_cache_manager().blocks_for_context(1000 + 300);
    let total = sched.kv_cache_manager().total_blocks();
    let big = Request::new("big".into(), 0, 0.0, ((total - peak) as u32) * 16, 16);
    assert!(!sched.can_admit_without_preemption(&big));
}

/// Review M2: a destination at `max_num_seqs` (running + shells) refuses a
/// migration with `NoCapacity`, holding nothing; free seq slots report it.
#[test]
fn begin_refuses_a_destination_at_max_num_seqs() {
    let mut e = pd_with(3, 1e9, scheduler(1, 512));
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
    e.submit(Request::new("b".into(), 0, 0.0, 1000, 300));
    decode_until(&mut e, "a", 5);
    decode_until(&mut e, "b", 5);
    let (wa, wb) = (e.request_worker("a").unwrap(), e.request_worker("b").unwrap());
    assert_ne!(wa, wb);
    assert_eq!(e.worker_free_seq_slots(wb), Some(0));
    let free = free_blocks(&e, wb);
    let err = e.begin_migration("a", wb, 1).unwrap_err();
    assert_eq!(err.reason, MigrationAbortReason::NoCapacity, "{err}");
    assert_eq!(inbound(&e, wb), 0);
    assert_eq!(free_blocks(&e, wb), free, "nothing held");
    // The idle third decoder has its slot; a shell takes it.
    let idle = decoders(&e).into_iter().find(|&d| d != wa && d != wb).unwrap();
    assert_eq!(e.worker_free_seq_slots(idle), Some(1));
    e.begin_migration("a", idle, 2).unwrap();
    assert_eq!(e.worker_free_seq_slots(idle), Some(0));
    assert_eq!(
        e.begin_migration("b", idle, 3).unwrap_err().reason,
        MigrationAbortReason::NoCapacity
    );
}

/// A waiting request on the destination stays queued while the shell holds
/// the only `max_num_seqs` slot.
#[test]
fn a_shell_holds_back_admission_at_max_num_seqs() {
    let mut e = pd_with(2, 1e7, scheduler(1, 512));
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
    decode_until(&mut e, "a", 5);
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    e.begin_migration("a", dst, 1).unwrap();
    let (p, s) = slot(&e, dst);
    let now = e.current_time();
    let mut b = Request::new("b".into(), 0, now, 64, 4);
    b.mark_prefilled(now);
    e.topology.pools[p].worker_mut(s).scheduler.add_request_at(b, now);
    assert!(!e.topology.pools[p].worker(s).scheduler.has_prefill_work());
}

// ----------------------------------------------------------------------
// two_phase

/// Phase 1 copies the sequence while the request decodes; the freeze then
/// moves the delta: the new content blocks plus state (none here).
#[test]
fn two_phase_moves_the_delta_after_phase_one() {
    let mut e = pd(5e8);
    e.set_migration_config(MigrationConfig {
        mode: MigrationMode::TwoPhase,
        ..MigrationConfig::default()
    });
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 600));
    let mut outs = decode_until(&mut e, "a", 10);
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    let n0 = held(&e, "a").unwrap().context_tokens;
    let b0 = e.migration_bytes("a").unwrap();
    e.begin_migration("a", dst, 1).unwrap();
    outs.extend(run(&mut e));
    let ev = migs(&outs);
    let MigrationEventKind::Frozen { bytes, delta_bytes, .. } = ev[0].kind else {
        panic!("{ev:?}")
    };
    assert_eq!(bytes, b0 + delta_bytes);
    let bpb = model().kv_storage_bytes(16);
    assert_eq!(delta_bytes % bpb, 0, "whole blocks, no state for this model");
    assert!(delta_bytes < b0, "the delta is small");
    let _ = n0;
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    assert_eq!((done[0].worker, done[0].num_output_tokens), (Some(dst.0), 600));
    assert_eq!(committed(&outs, "a"), 600);
}

/// Review (low): the `two_phase` delta resends the block that was partial
/// at `n0` (phase 1 copied it before it filled): content blocks of `n` less
/// the blocks full at `n0`.
#[test]
fn two_phase_delta_resends_the_partial_block_at_n0() {
    let mut e = pd(5e8);
    e.set_migration_config(MigrationConfig {
        mode: MigrationMode::TwoPhase,
        ..MigrationConfig::default()
    });
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 600));
    decode_until(&mut e, "a", 10);
    let n0 = held(&e, "a").unwrap().context_tokens;
    assert_ne!(n0 % 16, 0, "n0 = {n0} ends mid-block");
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    e.begin_migration("a", dst, 1).unwrap();
    let mut outs = Vec::new();
    // The context at the freeze: the last seen on the source before it.
    let mut n = n0;
    while e.migrations_frozen() == 0 {
        if let Some(h) = held(&e, "a") {
            n = h.context_tokens;
        }
        outs.push(e.step().unwrap());
    }
    let MigrationEventKind::Frozen { delta_bytes, .. } = migs(&outs)[0].kind else {
        panic!("{:?}", migs(&outs))
    };
    assert!(n > n0);
    let bpb = model().kv_storage_bytes(16);
    let blocks = u64::from(n.div_ceil(16)) - u64::from(n0 / 16);
    assert_eq!(delta_bytes, blocks * bpb, "n0 {n0}, n {n}");
}

/// Finishing during phase 1 cancels its flow and aborts `Finished`.
#[test]
fn two_phase_finish_during_phase_one_aborts_finished() {
    let mut e = pd(1e7);
    e.set_migration_config(MigrationConfig {
        mode: MigrationMode::TwoPhase,
        ..MigrationConfig::default()
    });
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 15));
    decode_until(&mut e, "a", 10);
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    e.begin_migration("a", dst, 1).unwrap();
    let outs = run(&mut e);
    let ev = migs(&outs);
    assert_eq!(ev.len(), 1);
    assert!(matches!(
        ev[0].kind,
        MigrationEventKind::Aborted { reason: MigrationAbortReason::Finished, .. }
    ));
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    assert_eq!(done[0].worker, Some(src.0));
    assert!(e.memory().lock().unwrap().flow_rate("rec:mig:a:1:p1").is_none());
}

// ----------------------------------------------------------------------
// Eviction

/// A running prefill is evicted at its pass boundary: it fails `Evicted`,
/// its pass in flight never commits, and it holds nothing.
#[test]
fn evicting_a_running_prefill_is_deferred_to_its_boundary() {
    let mut e = Engine::new(
        Topology::aggregated(cluster(1), model(), scheduler(16, 512))
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    );
    e.submit(Request::new("a".into(), 0, 0.0, 2000, 10));
    // Arrival, then the prefill pass starts.
    while held(&e, "a").is_none_or(|h| !h.running) {
        e.step().unwrap();
    }
    assert_eq!(
        e.evict_request("a"),
        Ok(CancelOutcome::Removed(CancelLocation::Running))
    );
    let outs = run(&mut e);
    let failed: Vec<&FailedRequest> = outs.iter().flat_map(|o| o.failed.iter()).collect();
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0].reason, FailureReason::Evicted);
    assert_eq!(failed[0].request.num_output_tokens, 0);
    assert_eq!(committed(&outs, "a"), 0);
    assert!(outs.iter().all(|o| o.completions.is_empty()));
}

/// A waiting request is evicted at once; its failure surfaces in a report
/// step at the same t.
#[test]
fn evicting_a_waiting_request_fails_it_now() {
    let mut e = Engine::new(
        Topology::aggregated(cluster(1), model(), scheduler(1, 512))
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    );
    e.submit(Request::new("a".into(), 0, 0.0, 500, 50));
    e.submit(Request::new("b".into(), 0, 0.0, 500, 50));
    let w = e.pool_members(0)[0].0;
    let queued = |e: &Engine| {
        e.worker_requests(w)
            .unwrap()
            .into_iter()
            .find(|r| r.id == "b")
            .is_some_and(|r| !r.running)
    };
    while !queued(&e) {
        e.step().unwrap();
    }
    let t = e.current_time();
    assert_eq!(
        e.evict_request("b"),
        Ok(CancelOutcome::Removed(CancelLocation::Waiting))
    );
    assert_eq!(e.next_event_time(), Some(t));
    let o = e.step().unwrap();
    assert_eq!(o.kind, StepKind::Report);
    assert_eq!(o.failed.len(), 1);
    assert_eq!(o.failed[0].reason, FailureReason::Evicted);
}

/// Review C4: a running request being evicted (or cancelled) leaves at its
/// worker's next pass boundary, but a policy no longer sees it: evicting or
/// migrating it again would be an error.
#[test]
fn worker_requests_hide_a_request_being_evicted() {
    let mut e = Engine::new(
        Topology::aggregated(cluster(1), model(), scheduler(16, 512))
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    );
    e.submit(Request::new("a".into(), 0, 0.0, 2000, 10));
    e.submit(Request::new("b".into(), 0, 0.0, 200, 10));
    while held(&e, "a").is_none_or(|h| !h.running) {
        e.step().unwrap();
    }
    let w = e.request_worker("a").unwrap();
    let ids = |e: &Engine| -> Vec<String> { e.worker_requests(w).unwrap().into_iter().map(|r| r.id).collect() };
    assert!(ids(&e).contains(&"a".to_string()));
    assert_eq!(
        e.evict_request("a"),
        Ok(CancelOutcome::Removed(CancelLocation::Running))
    );
    assert!(!ids(&e).contains(&"a".to_string()), "{:?}", ids(&e));
    assert!(ids(&e).contains(&"b".to_string()));
    // The scheduler's cap is reported with each request; the worker's GPUs and KV bytes too.
    assert!(e.worker_requests(w).unwrap().iter().all(|r| r.max_model_len.is_none()));
    assert_eq!(e.worker_gpus(w), Some(1));
    assert!(e.worker_transfer_bytes(w, 1000).unwrap() > e.worker_transfer_bytes(w, 100).unwrap());
}

/// A request whose prefill pass is running is evicted now (convergence §2(b): its hand-off would
/// only start at the batch's retirement); one on the link is too late.
#[test]
fn evicting_a_running_prefill_removes_it_now() {
    let mut e = pd(1e9);
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 30));
    while !e.has_batches_in_flight() {
        e.step().unwrap();
    }
    // Moved expectation (conv-pipe): was `Err` (queued hand-off); the queued state is gone.
    assert_eq!(e.evict_request("a"), Ok(CancelOutcome::Removed(CancelLocation::Running)));
    while e.handoffs_in_flight() == 0 && e.next_event_time().is_some() {
        e.step().unwrap();
    }
    assert_eq!(e.handoff_stats().transfers, 0);
}

// ----------------------------------------------------------------------
// Hand-off bytes (§3.3)

/// `sequence` moves whole content blocks (padding included) plus state and
/// windows; `legacy` the model curve. For this dense model the difference
/// is the last block's padding.
#[test]
fn handoff_bytes_sequence_vs_legacy() {
    let mut got = Vec::new();
    for hb in [HandoffBytes::Legacy, HandoffBytes::Sequence] {
        let mut s = scheduler(16, 512);
        s.handoff_bytes = hb;
        let mut e = pd_with(2, 1e9, s);
        e.submit(Request::new("a".into(), 0, 0.0, 1000, 4));
        run(&mut e);
        got.push(e.handoff_stats().bytes);
    }
    let m = model();
    assert_eq!(got[0], m.kv_storage_bytes(1000));
    assert_eq!(got[1], 1000u64.div_ceil(16) * m.kv_storage_bytes(16));
}

#[test]
fn sequence_transfer_bytes_is_content_blocks_plus_windows_plus_state() {
    let e = pd(1e9);
    let w = decoders(&e)[0];
    let (p, s) = slot(&e, w);
    let mgr = e.topology.pools[p].worker(s).scheduler.kv_cache_manager();
    let n = 1000;
    assert_eq!(
        mgr.sequence_transfer_bytes(n),
        mgr.content_blocks_for_tokens(n) as u64 * mgr.bytes_per_block()
            + mgr.window_bytes_at(n)
            + mgr.per_seq_state_bytes()
    );
}

// ----------------------------------------------------------------------
// SPOTLAB: patch 16 (spec). Migration Amendment A1.

/// A speculating destination sizes the shell for `n + 1 + nextn + L_ahead`
/// positions, and the landed request's first pass is padded: `1 + nextn`
/// positions, one committed token; it still produces exactly its target.
#[test]
fn spec_a1_shell_covers_the_padded_pass_and_the_landing_is_padded() {
    let mut e = pd(1e9);
    let decode = e.decode_pool().unwrap();
    let spec = crate::config::SpeculativeConfig {
        gamma: 2,
        acceptance: crate::config::AcceptanceModel::PerPosition { a: vec![1.0, 1.0] },
        policy: crate::config::GammaPolicy::Fixed,
        measured_cost: None,
        switch: Default::default(),
        drafter: None,
    };
    e.enable_speculative_on(decode, spec, 3, 2).unwrap();
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
    let mut outs = decode_until(&mut e, "a", 20);
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    let (p, s) = slot(&e, src);
    let n = e.topology.pools[p].worker(s).scheduler.running()[0].num_computed_tokens;
    let mgr = e.topology.pools[p].worker(s).scheduler.kv_cache_manager();
    assert_eq!(
        e.migration_blocks("a").unwrap(),
        mgr.blocks_for_context(n + 1 + 2 + 2) as u64
    );
    e.begin_migration("a", dst, 1).unwrap();
    outs.extend(run(&mut e));
    let ev = migs(&outs);
    let MigrationEventKind::Frozen { t: tf, .. } = ev[0].kind else {
        panic!("{ev:?}")
    };
    let first = outs
        .iter()
        .filter_map(|o| o.iteration.as_ref())
        .filter(|it| it.start_time >= tf && it.worker_id == dst)
        .flat_map(|it| it.progress.iter())
        .find(|p| &*p.request_id == "a")
        .expect("a decodes on the destination");
    assert!(!first.was_prefill);
    assert_eq!((first.num_tokens, first.num_output), (3, 1), "padded landing");
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    assert_eq!(done[0].num_output_tokens, 300);
    assert_eq!(committed(&outs, "a"), 300);
}

/// Review M3: a speculating worker's decode estimate is its verify pass
/// (`gamma + 1` positions, plus the drafter), equal to the pass it runs, and
/// it commits `1 + a1 + a1·a2` tokens per pass in expectation; other pools
/// keep one position and one token.
#[test]
fn spec_decode_estimate_prices_the_verify_pass_and_expected_commits() {
    let mut e = pd(1e9);
    let decode = e.decode_pool().unwrap();
    let spec = crate::config::SpeculativeConfig {
        gamma: 2,
        acceptance: crate::config::AcceptanceModel::PerPosition { a: vec![0.8, 0.5] },
        policy: crate::config::GammaPolicy::Fixed,
        measured_cost: None,
        switch: Default::default(),
        drafter: None,
    };
    let mut plain = pd(1e9);
    e.enable_speculative_on(decode, spec, 3, 2).unwrap();
    for x in [&mut e, &mut plain] {
        x.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
    }
    decode_until(&mut e, "a", 20);
    decode_until(&mut plain, "a", 20);
    let w = e.request_worker("a").unwrap();
    assert!((e.expected_commits_per_pass(w).unwrap() - (1.0 + 0.8 + 0.8 * 0.5)).abs() < 1e-12);
    let pw = plain.request_worker("a").unwrap();
    assert_eq!(plain.expected_commits_per_pass(pw), Some(1.0));
    let est = e.decode_step_estimate_s(w).unwrap();
    assert!(est > plain.decode_step_estimate_s(pw).unwrap(), "a verify pass costs more");
    // The next pass of `a` (verify width 3) takes the estimate.
    let it = loop {
        let o = e.step().unwrap();
        if let Some(it) = o.iteration.filter(|it| it.worker_id == w) {
            break it;
        }
    };
    assert_eq!(it.progress[0].num_tokens, 3, "{it:?}");
    assert!((it.iteration_time - est).abs() <= 1e-3 * est, "{} vs {est}", it.iteration_time);
}

// ----------------------------------------------------------------------
// SPOTLAB: PP package 4 (docs/design/pp.md §6.3, §6.7). PP prefill → PP1
// decode over NIXL, and layer-sliced PP → PP migration. Hand-calculated:
// `model()` has 8 layers and 32,768 KV bytes per token (8 layers × K/V ×
// 8 heads × 128 × 2 B), so a 16-token block is 524,288 B; stage layers
// [5, 3] split it 327,680 / 196,608 B. Every NIC: 1e9 B/s total, `ip`
// (the hand-off protocol) 5e8 B/s, zero latency; core 1e12 B/s.

#[derive(Debug)]
struct FixedT(f64);
impl crate::compute::StepPricer for FixedT {
    fn step_time_s(&self, _: &[crate::compute::RankBatch]) -> Result<f64, String> {
        Ok(self.0)
    }
}

const PP_NIC: &str =
    "[nic]\nbandwidth = 1e9\ndefault_protocol = 'ip'\nhandoff_protocol = 'ip'\n[nic.protocols]\nip = 5e8\n";
const BLOCK_BYTES: u64 = 524_288;
const IP: f64 = 5e8;

fn nic_cluster(num_workers: u32, step_s: f64) -> ClusterSpec {
    let mut c = cluster(num_workers);
    c.hardware.memory = Some(toml::from_str(PP_NIC).unwrap());
    c.pricer = Some(std::sync::Arc::new(FixedT(step_s)));
    c
}

fn pp_timing(stages: u32, s: &SchedulerConfig) -> PpTiming {
    PpTiming {
        stages,
        depth: stages as usize,
        hop_latency_s: 0.0,
        hop_flow_cap: None,
        hop_protocol: None,
        wire_bytes_per_row: 0,
        graph_mode: crate::config::CudaGraphMode::FullAndPiecewise,
        capture_sizes: crate::config::default_capture_sizes(s.max_num_seqs, s.max_num_batched_tokens),
        split: StageSplit::Equal,
    }
}

/// PP2 prefill (traversal `t_prefill`: τ = t_prefill / 2 per stage, layers
/// [5, 3]) → one PP1 decoder (`t_decode` per pass, `decode_seqs` sequences).
fn pp_sched() -> SchedulerConfig {
    SchedulerConfig { enable_chunked_prefill: true, ..scheduler(16, 512) }
}

fn pp_pd(t_prefill: f64, t_decode: f64, decode_seqs: u32) -> Engine {
    pp_pd_with(t_prefill, t_decode, decode_seqs, |_| {})
}

/// [`pp_pd`] with the prefill scheduler edited.
fn pp_pd_with(t_prefill: f64, t_decode: f64, decode_seqs: u32, edit: impl FnOnce(&mut SchedulerConfig)) -> Engine {
    let mut ps = pp_sched();
    edit(&mut ps);
    let topo = DisaggTopology {
        prefill: nic_cluster(1, t_prefill),
        decode: nic_cluster(1, t_decode),
        kv_link_bw: Some(1e12),
    };
    let timing = pp_timing(2, &ps);
    let t = Topology::from_disagg_per_pool_with_pp(&topo, model(), ps, scheduler(decode_seqs, 512), [Some(2), None])
        .unwrap()
        .with_pp_timing(0, timing)
        .unwrap()
        .with_router(&RouterConfig::RoundRobin {});
    let mut e = Engine::new(t);
    e.set_pool_kv_layers(0, vec![5, 3]).unwrap();
    assert_eq!(e.handoff_connector(), HandoffConnector::Nixl);
    e
}

fn handoffs(outs: &[StepOutcome]) -> Vec<HandoffFlow> {
    outs.iter().flat_map(|o| o.handoffs.iter().cloned()).collect()
}

fn commits(outs: &[StepOutcome], id: &str) -> Vec<f64> {
    outs.iter()
        .flat_map(|o| o.committed.iter())
        .filter(|c| &*c.request_id == id)
        .flat_map(|c| std::iter::repeat(c.t_end).take(c.tokens as usize))
        .collect()
}

fn progress_of(outs: &[StepOutcome], id: &str, pool: PoolId) -> Vec<(f64, bool, u32, u32)> {
    outs.iter()
        .filter_map(|o| o.iteration.as_ref())
        .filter(|it| it.pool == pool)
        .flat_map(|it| {
            it.progress
                .iter()
                .filter(|p| &*p.request_id == id)
                .map(move |p| (it.end_time, p.was_prefill, p.context_tokens, p.num_tokens))
        })
        .collect()
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

/// pp.md §6.7 "Package 4 first-token fixture". B (16-token prompt, 10
/// tokens) occupies the one-sequence decoder from its delivery at
/// 2 + 524,288/5e8 until 2.001048576 + 10 × 0.5. A (64 tokens, arriving at
/// 1.0) is formed when B's batch retires at 2.0 (sync V1 blocks the loop on
/// its oldest batch), retires at 4.0 and lands at 4 + 4 × 524,288/5e8 =
/// 4.004194304, while the decoder is busy: no client token at retirement or
/// delivery, eligible but unscheduled until B finishes at 7.001048576. Its
/// first decoder pass recomputes one prompt row at offset 63 and its result
/// at 7.501048576 sets TTFT.
fn first_token_fixture(a_tokens: u32) -> (Engine, Vec<StepOutcome>) {
    let mut e = pp_pd(2.0, 0.5, 1);
    e.submit(Request::new("b".into(), 0, 0.0, 16, 10));
    e.submit(Request::new("a".into(), 0, 1.0, 64, a_tokens));
    let outs = run(&mut e);
    (e, outs)
}

#[test]
fn nixl_first_token_comes_from_the_decoder_result_with_max_tokens_one() {
    let (_, outs) = first_token_fixture(1);
    let h = handoffs(&outs);
    let ha = h.iter().find(|f| f.request_id == "a").unwrap();
    assert!(near(ha.start, 4.0), "{ha:?}");
    assert!(near(ha.end.unwrap(), 4.0 + 4.0 * BLOCK_BYTES as f64 / IP), "{ha:?}");
    // Prefill retirement and KV delivery produce no client token.
    let ca = commits(&outs, "a");
    assert_eq!(ca.len(), 1, "{ca:?}");
    let t_first = 2.0 + BLOCK_BYTES as f64 / IP + 10.0 * 0.5 + 0.5;
    assert!(near(ca[0], t_first), "{ca:?} vs {t_first}");
    // One decoder pass: one prompt row at offset L − 1 = 63.
    let pa = progress_of(&outs, "a", 1);
    assert_eq!(pa.len(), 1, "{pa:?}");
    assert!(near(pa[0].0, t_first) && pa[0].1 && pa[0].2 == 63 && pa[0].3 == 1, "{pa:?}");
    // Nothing for A ran on the decoder while B held it.
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    let a = done.iter().find(|t| t.request_id == "a").unwrap();
    assert_eq!(a.num_output_tokens, 1);
    assert!(near(a.first_token_time, t_first) && near(a.completion_time, t_first), "{a:?}");
    assert!(near(a.ttft(), t_first - 1.0));
    assert!(near(a.prefill_done_time, 4.0));
    assert!(near(a.handoff_done_time, 4.0 + 4.0 * BLOCK_BYTES as f64 / IP));
    let b = done.iter().find(|t| t.request_id == "b").unwrap();
    assert_eq!(b.num_output_tokens, 10);
    // B's first token is its own decoder recompute of row 15.
    let pb = progress_of(&outs, "b", 1);
    assert_eq!((pb[0].1, pb[0].2, pb[0].3), (true, 15, 1));
    assert!(near(b.first_token_time, 2.0 + BLOCK_BYTES as f64 / IP + 0.5));
}

/// Review r5: a P' = 1 survivor of a PP2 NIXL prefill pool (the pass
/// scheduler) replays a request that already streamed 4 tokens (prompt 61).
/// Its prefill call computes all 65 known rows as prefill and a cold decoder
/// pulls 5 blocks (the pipeline's hand-off); its internal sample never
/// reaches the client, which sees only the decoder's tokens 5 and 6.
#[test]
fn nixl_replay_on_a_p1_survivor_sends_every_known_row_and_commits_no_internal_token() {
    let ps = pp_sched();
    let topo = DisaggTopology {
        prefill: nic_cluster(1, 2.0),
        decode: nic_cluster(1, 0.5),
        kv_link_bw: Some(1e12),
    };
    let timing = pp_timing(2, &ps);
    let cap = ps.kv_cache_capacity;
    let t = Topology::from_disagg_per_pool_with_pp(&topo, model(), ps, scheduler(4, 512), [Some(2), None])
        .unwrap()
        .with_pp_timing(0, timing)
        .unwrap()
        .with_pp_variant(0, PpVariant { stages: 1, kv_cache_capacity: cap, timing: None })
        .unwrap()
        .with_router(&RouterConfig::RoundRobin {});
    let mut e = Engine::new(t);
    e.set_pool_kv_layers(0, vec![5, 3]).unwrap();
    assert_eq!(e.handoff_connector(), HandoffConnector::Nixl);
    e.kill_worker(0, WorkerId(0)).unwrap();
    e.add_worker_at(0, Placement::MemberNodes(&[1]), Some(0.0)).unwrap();
    let mut r = Request::new("r".into(), 0, 0.0, 61, 6);
    r.num_output_tokens = 4;
    r.first_token_time = Some(0.0);
    r.handoff_done_time = Some(0.0);
    e.submit(r);
    let outs = run(&mut e);
    let h = handoffs(&outs);
    assert_eq!(h.len(), 1, "{h:?}");
    assert_eq!(h[0].bytes, 5 * BLOCK_BYTES, "{h:?}");
    let pre = progress_of(&outs, "r", 0);
    assert!(pre.iter().all(|p| p.1), "every prefill-pool row is prefill: {pre:?}");
    assert_eq!(pre.iter().map(|p| p.3).sum::<u32>(), 65, "{pre:?}");
    assert_eq!(commits(&outs, "r").len(), 2, "only the decoder's tokens reach the client");
}

#[test]
fn nixl_larger_budget_streams_decoder_tokens_in_order() {
    let (_, outs) = first_token_fixture(3);
    let t_first = 2.0 + BLOCK_BYTES as f64 / IP + 10.0 * 0.5 + 0.5;
    let ca = commits(&outs, "a");
    assert_eq!(ca.len(), 3);
    for (k, t) in ca.iter().enumerate() {
        assert!(near(*t, t_first + 0.5 * k as f64), "{ca:?}");
    }
    let pa = progress_of(&outs, "a", 1);
    let shape: Vec<(bool, u32, u32)> = pa.iter().map(|p| (p.1, p.2, p.3)).collect();
    assert_eq!(shape, vec![(true, 63, 1), (false, 64, 1), (false, 65, 1)]);
}

/// Each prefill stage sends its own layers: legs [5/8, 3/8] of the bytes,
/// sharing the decoder's `ip` ingress (max-min): the transfer ends at
/// total / 5e8, not at the larger leg / 5e8.
#[test]
fn pp_handoff_legs_split_by_layers_and_share_the_decoder_ingress() {
    let mut e = pp_pd(2.0, 0.5, 4);
    e.submit(Request::new("a".into(), 0, 0.0, 64, 2));
    let outs = run(&mut e);
    let h = handoffs(&outs);
    assert_eq!(h.len(), 1);
    let f = &h[0];
    assert_eq!(f.bytes, 4 * BLOCK_BYTES);
    let legs: Vec<(usize, usize, u32, u64, u64)> =
        f.legs.iter().map(|l| (l.src_slot, l.dst_slot, l.layers, l.bytes, l.moved)).collect();
    assert_eq!(
        legs,
        vec![(0, 0, 5, 4 * 327_680, 4 * 327_680), (1, 0, 3, 4 * 196_608, 4 * 196_608)]
    );
    let (n0, n1) = (f.legs[0].src_node, f.legs[1].src_node);
    assert_ne!(n0, n1, "stage members on their own nodes");
    assert_eq!(f.legs[0].dst_node, f.legs[1].dst_node);
    assert_eq!(f.legs[0].id, "a@0>0");
    assert!(near(f.end.unwrap() - f.start, 4.0 * BLOCK_BYTES as f64 / IP), "{f:?}");
    assert_eq!(f.outcome, Some(HandoffEnd::Delivered));
    // Alone on the network: the legs share the ingress only with each other,
    // so the logical transfer's slowdown is 1 (not 8/5 against its larger
    // leg alone).
    assert!(near(f.slowdown.unwrap(), 1.0), "{f:?}");
    let est = 4.0 * BLOCK_BYTES as f64 / IP;
    // The estimate agrees on an idle network.
    let (p, d) = (WorkerId(0), WorkerId(1));
    assert!(near(e.handoff_estimate_s(p, d, 4 * BLOCK_BYTES).unwrap(), est));
}

/// Blocks the decoder already holds are not sent: the first request leaves
/// its prompt cached on the decoder; a second sharing two of its four
/// blocks moves only the other two (split 5:3); a third sharing all four
/// still moves the last block (vLLM's local hit stops at `L − 1`,
/// block-aligned) and the decoder recomputes row L − 1 before sampling.
#[test]
fn pp_handoff_skips_the_decoders_resident_prefix_but_a_full_hit_pulls_the_last_block() {
    let mut e = pp_pd(2.0, 0.5, 4);
    let with_hashes = |id: &str, at: f64, h: &[u64]| {
        let mut r = Request::new(id.into(), 0, at, 64, 1);
        r.prompt_block_hashes = h.to_vec();
        r
    };
    e.submit(with_hashes("c", 0.0, &[1, 2, 3, 4]));
    e.submit(with_hashes("d", 20.0, &[1, 2, 7, 8]));
    e.submit(with_hashes("z", 40.0, &[1, 2, 3, 4]));
    let outs = run(&mut e);
    let h = handoffs(&outs);
    let by = |id: &str| h.iter().find(|f| f.request_id == id).unwrap().clone();
    assert_eq!(by("c").bytes, 4 * BLOCK_BYTES);
    let d = by("d");
    assert_eq!(d.bytes, 2 * BLOCK_BYTES);
    assert_eq!(d.legs.iter().map(|l| l.bytes).collect::<Vec<_>>(), vec![2 * 327_680, 2 * 196_608]);
    assert!(near(d.end.unwrap() - d.start, 2.0 * BLOCK_BYTES as f64 / IP));
    // Review r3: vLLM caps the local hit at num_tokens − 1, block-aligned
    // (48 of 64), so a full hit still pulls the last block.
    let z = by("z");
    assert_eq!(z.bytes, BLOCK_BYTES);
    assert_eq!(z.legs.iter().map(|l| l.bytes).collect::<Vec<_>>(), vec![327_680, 196_608]);
    let zt = BLOCK_BYTES as f64 / IP;
    assert!(near(z.end.unwrap() - z.start, zt), "{z:?}");
    let pz = progress_of(&outs, "z", 1);
    assert_eq!((pz[0].1, pz[0].2, pz[0].3), (true, 63, 1), "{pz:?}");
    let cz = commits(&outs, "z");
    assert_eq!(cz.len(), 1);
    assert!(near(cz[0], z.start + zt + 0.5), "{cz:?} {z:?}");
}

/// A prefill replica told to drain with a hand-off still on the wire stays
/// draining (its KV is held for the transfer: `defer_block_free`) until the
/// last leg lands, then retires.
#[test]
fn a_draining_pp_prefill_replica_waits_for_its_pending_handoff() {
    let mut e = pp_pd(2.0, 0.5, 4);
    e.submit(Request::new("a".into(), 0, 0.0, 64, 2));
    let mut outs = Vec::new();
    // Up to the hand-off start (prefill retired at 2.0).
    while e.handoffs_in_flight() == 0 {
        outs.push(e.step().unwrap());
    }
    let p = WorkerId(0);
    let held = e.worker_free_blocks(p).unwrap();
    e.drain_worker(0, p).unwrap();
    assert_eq!(e.worker_state(p), Some(WorkerState::Draining));
    let total = e.topology.pools[0].worker(0).scheduler.kv_cache_manager().total_blocks() as u64;
    assert!(held < total, "the source still holds the KV");
    outs.extend(run(&mut e));
    let land = 2.0 + 4.0 * BLOCK_BYTES as f64 / IP;
    let removed: Vec<f64> = outs
        .iter()
        .filter(|o| matches!(o.kind, StepKind::WorkerRemoved))
        .map(|o| o.time)
        .collect();
    assert_eq!(removed.len(), 1, "{removed:?}");
    assert!(near(removed[0], land), "{removed:?} vs {land}");
}

/// A request killed on the prefill side with its internal token sampled
/// hands back no client output.
#[test]
fn a_prefill_kill_mid_handoff_returns_no_internal_token() {
    let mut e = pp_pd(2.0, 0.5, 4);
    e.submit(Request::new("a".into(), 0, 0.0, 64, 1));
    while e.handoffs_in_flight() == 0 {
        e.step().unwrap();
    }
    e.kill_worker(0, WorkerId(0)).unwrap();
    let o = e.step().unwrap();
    assert_eq!(o.failed.len(), 1);
    let r = &o.failed[0].request;
    assert_eq!((r.num_output_tokens, r.first_token_time, r.pd_base), (0, None, None));
    let h = handoffs(&[o]);
    assert_eq!(h[0].outcome, Some(HandoffEnd::SourceKilled));
    // Partial bytes per leg, each below its size.
    assert!(h[0].legs.iter().all(|l| l.moved <= l.bytes));
}

// --- PP → PP migration (matched PP2 → PP2 synthetic fixture) -------------

/// Two PP2 replicas (layers [5, 3]) in one pool: worker 0 on nodes 0, 1 and
/// worker 1 on nodes 2, 3. Pass time `t` (τ = t/2).
fn pp_pair(t: f64, mode: MigrationMode) -> Engine {
    let s = pp_sched();
    let timing = pp_timing(2, &s);
    let topo = Topology::aggregated_pp(nic_cluster(2, t), model(), s, 2)
        .unwrap()
        .with_pp_timing(0, timing)
        .unwrap()
        .with_router(&RouterConfig::RoundRobin {});
    let mut e = Engine::new(topo);
    e.set_pool_kv_layers(0, vec![5, 3]).unwrap();
    e.set_migration_config(MigrationConfig { mode, ..MigrationConfig::default() });
    e
}

fn pp_decode_until(e: &mut Engine, id: &str, out: u32) {
    loop {
        if held(e, id).is_some_and(|h| h.output_tokens >= out && !h.prefill) {
            return;
        }
        e.step().unwrap();
    }
}

/// Matched stages copy over P corresponding pairs (stage s → stage s), with
/// no edge in common: the copy takes max(leg)/5e8 + setup, the 5-layer leg.
#[test]
fn pp_stop_and_copy_moves_stage_pairs_in_parallel() {
    let mut e = pp_pair(0.02, MigrationMode::StopAndCopy);
    e.submit(Request::new("a".into(), 0, 0.0, 64, 200));
    pp_decode_until(&mut e, "a", 5);
    let src = e.request_worker("a").unwrap();
    let dst = if src == WorkerId(0) { WorkerId(1) } else { WorkerId(0) };
    e.begin_migration("a", dst, 1).unwrap();
    let outs = run(&mut e);
    let ev = migs(&outs);
    let (tf, bytes) = match ev[0].kind {
        MigrationEventKind::Frozen { t, bytes, .. } => (t, bytes),
        ref k => panic!("{k:?}"),
    };
    let MigrationEventKind::Completed { t: tc } = ev[1].kind else { panic!("{ev:?}") };
    let legs = &ev[1].legs;
    assert_eq!(legs.iter().map(|l| (l.src_slot, l.dst_slot)).collect::<Vec<_>>(), vec![(0, 0), (1, 1)]);
    assert_eq!(legs.iter().map(|l| l.bytes).sum::<u64>(), bytes);
    assert_eq!(legs[0].bytes * 3, legs[1].bytes * 5);
    let setup = MigrationConfig::default().setup_s;
    let expect = legs[0].bytes as f64 / IP + setup;
    assert!(((tc - tf) - expect).abs() < 1e-9, "{} vs {expect}", tc - tf);
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    assert_eq!(done[0].num_output_tokens, 200);
    assert_eq!(done[0].worker, Some(dst.0));
    assert_eq!(e.migrations_in_flight(), 0);
}

/// `two_phase`: phase 1 copies the context while the request keeps
/// decoding on its source; the delta follows the freeze; both phases are
/// layer-sliced over the same stage pairs.
#[test]
fn pp_two_phase_copies_both_phases_over_stage_pairs() {
    let mut e = pp_pair(0.02, MigrationMode::TwoPhase);
    e.submit(Request::new("a".into(), 0, 0.0, 600, 200));
    pp_decode_until(&mut e, "a", 3);
    let src = e.request_worker("a").unwrap();
    let dst = if src == WorkerId(0) { WorkerId(1) } else { WorkerId(0) };
    let n0 = held(&e, "a").unwrap();
    e.begin_migration("a", dst, 2).unwrap();
    let outs = run(&mut e);
    let ev = migs(&outs);
    let MigrationEventKind::Frozen { bytes, delta_bytes, .. } = ev[0].kind else { panic!("{ev:?}") };
    assert!(delta_bytes < bytes && delta_bytes > 0, "{ev:?} {n0:?}");
    assert!(matches!(ev[1].kind, MigrationEventKind::Completed { .. }));
    assert_eq!(ev[1].legs.iter().map(|l| l.bytes).sum::<u64>(), delta_bytes);
    assert_eq!(ev[1].legs.len(), 2);
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    assert_eq!(done[0].num_output_tokens, 200);
}

/// Step until the engine clock reaches `t` (a dummy arrival there makes the
/// event; it is dropped from the checks).
fn step_to(e: &mut Engine, t: f64, outs: &mut Vec<StepOutcome>) {
    e.submit(Request::new("tick".into(), 0, t, 1, 1));
    while e.current_time() < t {
        outs.push(e.step().unwrap());
    }
}

fn frozen_at(e: &mut Engine, outs: &mut Vec<StepOutcome>) -> (f64, u64) {
    loop {
        let o = e.step().unwrap();
        let fr = o.migrations.iter().find_map(|m| match m.kind {
            MigrationEventKind::Frozen { t, bytes, .. } => Some((t, bytes)),
            _ => None,
        });
        outs.push(o);
        if let Some(x) = fr {
            return x;
        }
    }
}

/// A failed non-first leg (the destination's stage-1 member lost, so its
/// replica is killed) aborts the whole copy: every leg is cancelled and
/// reports the bytes it moved (each leg alone on its own
/// NIC pair at 5e8, so `0.1 s × 5e8` each), the request goes back to its
/// source and finishes there, and no completion arrives later.
#[test]
fn pp_migration_aborts_when_a_non_first_leg_fails() {
    let mut e = pp_pair(0.02, MigrationMode::StopAndCopy);
    e.set_migration_config(MigrationConfig { setup_s: 0.0, ..MigrationConfig::default() });
    e.submit(Request::new("a".into(), 0, 0.0, 6400, 50));
    pp_decode_until(&mut e, "a", 3);
    let src = e.request_worker("a").unwrap();
    let dst = if src == WorkerId(0) { WorkerId(1) } else { WorkerId(0) };
    e.begin_migration("a", dst, 3).unwrap();
    let mut outs = Vec::new();
    let (tf, bytes) = frozen_at(&mut e, &mut outs);
    // Both legs need longer than 0.1 s: 3/8 of ~210 MB at 5e8 ≈ 0.16 s.
    assert!(bytes as f64 * 3.0 / 8.0 / IP > 0.15, "{bytes}");
    step_to(&mut e, tf + 0.1, &mut outs);
    e.kill_worker(0, dst).unwrap();
    outs.extend(run(&mut e));
    let ev = migs(&outs);
    let ab = ev
        .iter()
        .find(|m| matches!(m.kind, MigrationEventKind::Aborted { .. }))
        .unwrap_or_else(|| panic!("{ev:?}"));
    let MigrationEventKind::Aborted { reason, moved, .. } = ab.kind else { unreachable!() };
    assert_eq!(reason, MigrationAbortReason::DestKilled);
    assert_eq!(ab.legs.len(), 2);
    for l in &ab.legs {
        assert!(((l.moved as f64) - 0.1 * IP).abs() <= 2.0, "{:?}", ab.legs);
    }
    assert_eq!(ab.legs.iter().map(|l| l.moved).sum::<u64>(), moved);
    assert!(!ev.iter().any(|m| matches!(m.kind, MigrationEventKind::Completed { .. })));
    let done: Vec<&RequestTiming> = outs
        .iter()
        .flat_map(|o| o.completions.iter())
        .filter(|t| t.request_id == "a")
        .collect();
    assert_eq!(done.len(), 1);
    assert_eq!((done[0].num_output_tokens, done[0].worker), (50, Some(src.0)));
}

/// The same with the source's stage-1 member lost: the frozen request's KV
/// is gone, it fails (progress kept), and every leg is cancelled.
#[test]
fn pp_migration_source_loss_fails_the_frozen_request_and_cancels_every_leg() {
    let mut e = pp_pair(0.02, MigrationMode::StopAndCopy);
    e.set_migration_config(MigrationConfig { setup_s: 0.0, ..MigrationConfig::default() });
    e.submit(Request::new("a".into(), 0, 0.0, 6400, 50));
    pp_decode_until(&mut e, "a", 3);
    let src = e.request_worker("a").unwrap();
    let dst = if src == WorkerId(0) { WorkerId(1) } else { WorkerId(0) };
    e.begin_migration("a", dst, 5).unwrap();
    let mut outs = Vec::new();
    let (tf, _) = frozen_at(&mut e, &mut outs);
    step_to(&mut e, tf + 0.05, &mut outs);
    e.kill_worker(0, src).unwrap();
    let o = e.step().unwrap();
    let ab = o.migrations.iter().find(|m| m.req_id == "a").unwrap().clone();
    assert!(matches!(
        ab.kind,
        MigrationEventKind::Aborted { reason: MigrationAbortReason::SourceKilled, .. }
    ));
    assert!(ab.legs.iter().all(|l| l.moved > 0 && l.moved < l.bytes));
    let failed: Vec<&FailedRequest> = o.failed.iter().filter(|f| f.request.request_id == "a").collect();
    assert_eq!(failed.len(), 1);
    assert!(failed[0].request.num_output_tokens >= 3);
    assert_eq!(e.memory().lock().unwrap().flows().num_in_flight(), 0);
}

/// Estimates under contention, on the transport the engine submits: a
/// background flow shares the destination stage-0 node's `ip` ingress, so
/// leg 0 runs at 2.5e8 and leg 1 alone at 5e8. The estimate equals the
/// actual last-leg completion. A second copy queued behind it (one slot)
/// is projected to enter at the first's last leg and end after its own
/// legs; running it that way gives the same time.
#[test]
fn pp_kv_transfer_estimates_and_queue_projection_match_under_contention() {
    use crate::kv_cache::{KvTransferKind, KvTransferSpec};
    let e = pp_pair(0.02, MigrationMode::StopAndCopy);
    let mut g = e.memory().lock().unwrap();
    let dst_nodes = g.member_nodes(1).unwrap().to_vec();
    let bg = g.path_via(&Endpoint::Network, &Endpoint::Node(dst_nodes[0]), Some("ip")).unwrap();
    g.submit_external("wl:bg", bg, 1 << 40, None, 0.0).unwrap();
    let fl = [5u32, 3];
    let kind = KvTransferKind::Migration { setup_s: 0.0, cap_bytes_per_s: None };
    let spec = |bytes| KvTransferSpec { from: 0, from_layers: &fl, to: 1, to_layers: &fl, bytes, kind };
    let b1 = 80 * BLOCK_BYTES;
    let b2 = 16 * BLOCK_BYTES;
    let est = g.estimate_kv_transfer(&spec(b1)).unwrap();
    let hand = b1 as f64 * 5.0 / 8.0 / 2.5e8;
    assert!((est - hand).abs() < 1e-9, "{est} vs {hand}");
    let legs = g.submit_kv_transfer("m1", &spec(b1), 0.0).unwrap();
    assert_eq!(legs.iter().map(|l| (l.src_node, l.dst_node)).collect::<Vec<_>>(), vec![(0, 2), (1, 3)]);
    // Projected: m2 enters when m1's last leg lands.
    let q = g.project_kv_queue(&["m1".to_string()], 1, &[spec(b2)], 0.0).unwrap();
    let m2_hand = hand + b2 as f64 * 5.0 / 8.0 / 2.5e8;
    assert!((q[0].enter - hand).abs() < 1e-9 && (q[0].end - m2_hand).abs() < 1e-9, "{q:?}");
    // Review: a zero-byte copy waits for the slot too, completing as it
    // enters (behind m1; behind m1 then m2 when queued after m2), and
    // holds no slot (m2 behind it still enters at m1's end).
    let q = g.project_kv_queue(&["m1".to_string()], 1, &[spec(0), spec(b2)], 0.0).unwrap();
    assert!((q[0].enter - hand).abs() < 1e-9 && q[0].end == q[0].enter, "{q:?}");
    assert!((q[1].enter - hand).abs() < 1e-9 && (q[1].end - m2_hand).abs() < 1e-9, "{q:?}");
    let q = g.project_kv_queue(&["m1".to_string()], 1, &[spec(b2), spec(0)], 0.0).unwrap();
    assert!((q[1].enter - m2_hand).abs() < 1e-9 && q[1].end == q[1].enter, "{q:?}");
    // Run it: m1 reported once, at its last leg; then m2.
    let mut t = 0.0;
    let mut done_m1 = None;
    let mut reported = Vec::new();
    while done_m1.is_none() {
        t += g.next_completion_delay().unwrap();
        g.advance(t);
        if let Some(d) = g.take_completed(Owner::Migration) {
            reported.extend(d.into_iter());
            done_m1 = Some(t);
        }
    }
    assert_eq!(reported, vec!["m1".to_string()]);
    assert!((done_m1.unwrap() - hand).abs() < 1e-9);
    g.submit_kv_transfer("m2", &spec(b2), t).unwrap();
    loop {
        t += g.next_completion_delay().unwrap();
        g.advance(t);
        if g.take_completed(Owner::Migration).is_some() {
            break;
        }
    }
    assert!((t - m2_hand).abs() < 1e-9, "{t} vs {m2_hand}");
    let legs = g.take_kv_legs("m2").unwrap();
    assert!(legs.iter().all(|l| l.moved == l.bytes));
}

/// PP transfers need NICs: a route without one is rejected, not sent over
/// the template's core-only path.
#[test]
fn pp_kv_transfer_rejects_nic_off() {
    use crate::kv_cache::{KvTransferKind, KvTransferSpec};
    let s = pp_sched();
    let mut c = cluster(2);
    c.hardware.memory = None;
    let topo = Topology::aggregated_pp(c, model(), s, 2);
    let Ok(topo) = topo else { return };
    let e = Engine::new(topo);
    let g = e.memory().lock().unwrap();
    let fl = [5u32, 3];
    let spec = KvTransferSpec { from: 0, from_layers: &fl, to: 1, to_layers: &fl, bytes: 1, kind: KvTransferKind::Handoff };
    let err = g.plan_kv_transfer("x", &spec).unwrap_err();
    assert!(err.contains("NIC"), "{err}");
}

#[test]
fn layer_leg_plan_intersects_ranges_and_apportions_bytes_exactly() {
    use crate::kv_cache::layer_leg_plan;
    // PP3 → PP1, uneven.
    assert_eq!(
        layer_leg_plan(&[27, 27, 26], &[80], 80 * 7).unwrap(),
        vec![(0, 0, 27, 27 * 7), (1, 0, 27, 27 * 7), (2, 0, 26, 26 * 7)]
    );
    // Matched PP2 → PP2.
    assert_eq!(layer_leg_plan(&[5, 3], &[5, 3], 16).unwrap(), vec![(0, 0, 5, 10), (1, 1, 3, 6)]);
    // Mismatched: [0,5)+[5,8) → [0,4)+[4,8).
    assert_eq!(
        layer_leg_plan(&[5, 3], &[4, 4], 8).unwrap(),
        vec![(0, 0, 4, 4), (0, 1, 1, 1), (1, 1, 3, 3)]
    );
    // Indivisible bytes still sum exactly.
    let legs = layer_leg_plan(&[3, 3, 1], &[7], 10).unwrap();
    assert_eq!(legs.iter().map(|l| l.3).sum::<u64>(), 10);
    assert!(layer_leg_plan(&[5, 3], &[7], 1).is_err());
}

/// Review item 3: the hand-off waits for the batch carrying the final prompt
/// row to retire. A 2,049-token prompt under a 2,048-token budget runs as
/// chunks of 2,048 and 1; the request must not leave at row 2,048 (128
/// blocks) but after the second chunk retires, sending all 129 blocks.
#[test]
fn pp_handoff_waits_for_the_final_prompt_row_to_retire() {
    let mut e = pp_pd_with(2.0, 0.5, 4, |s| s.max_num_batched_tokens = 2048);
    e.submit(Request::new("a".into(), 0, 0.0, 2049, 1));
    let outs = run(&mut e);
    let h = handoffs(&outs);
    assert_eq!(h.len(), 1, "{h:?}");
    assert_eq!(h[0].bytes, 129 * BLOCK_BYTES, "{:?}", h[0]);
    // tau = 1: chunk 1 retires at 2, chunk 2 (submitted at 1) at 3.
    assert!(near(h[0].start, 3.0), "{:?}", h[0]);
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).filter(|t| t.request_id == "a").collect();
    assert_eq!(done.len(), 1);
    assert_eq!(done[0].num_output_tokens, 1);
}

fn pp_in_flight(e: &Engine, id: &str) -> u32 {
    let (p, s) = slot(e, e.request_worker(id).unwrap());
    e.topology.pools[p].worker(s).scheduler.entries_in_flight(id)
}

/// Review: phase 1 of a two-phase PP migration copies only the retired
/// frontier. Begun while a decode entry is in flight (pass 2 s; phase 1 of
/// ~5 blocks lands in milliseconds, long before it retires), the in-flight
/// row's block is not computed at copy time, so the delta at the freeze
/// resends it: at least one block.
#[test]
fn pp_two_phase_phase1_copies_only_retired_rows() {
    let mut e = pp_pair(2.0, MigrationMode::TwoPhase);
    e.set_migration_config(MigrationConfig {
        mode: MigrationMode::TwoPhase,
        setup_s: 0.0,
        ..MigrationConfig::default()
    });
    e.submit(Request::new("a".into(), 0, 0.0, 70, 50));
    pp_decode_until(&mut e, "a", 3);
    while pp_in_flight(&e, "a") == 0 {
        e.step().unwrap();
    }
    let src = e.request_worker("a").unwrap();
    let dst = if src == WorkerId(0) { WorkerId(1) } else { WorkerId(0) };
    e.begin_migration("a", dst, 7).unwrap();
    let outs = run(&mut e);
    let ev = migs(&outs);
    let MigrationEventKind::Frozen { delta_bytes, .. } = ev[0].kind else { panic!("{ev:?}") };
    assert!(delta_bytes >= BLOCK_BYTES, "{ev:?}");
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    assert_eq!(done[0].num_output_tokens, 50);
}

/// Review: a PP copy with no route for its legs (the NIC names no hand-off
/// or migration protocol) is refused at `begin_migration`, before the
/// request leaves its source; it finishes there.
#[test]
fn pp_stop_and_copy_without_a_route_is_refused_up_front() {
    let s = pp_sched();
    let timing = pp_timing(2, &s);
    let mut c = nic_cluster(2, 0.02);
    c.hardware.memory = Some(
        toml::from_str("[nic]\nbandwidth = 1e9\ndefault_protocol = 'ip'\n[nic.protocols]\nip = 5e8\n").unwrap(),
    );
    let topo = Topology::aggregated_pp(c, model(), s, 2)
        .unwrap()
        .with_pp_timing(0, timing)
        .unwrap()
        .with_router(&RouterConfig::RoundRobin {});
    let mut e = Engine::new(topo);
    e.set_pool_kv_layers(0, vec![5, 3]).unwrap();
    e.set_migration_config(MigrationConfig { mode: MigrationMode::StopAndCopy, ..MigrationConfig::default() });
    e.submit(Request::new("a".into(), 0, 0.0, 64, 20));
    pp_decode_until(&mut e, "a", 3);
    let src = e.request_worker("a").unwrap();
    let dst = if src == WorkerId(0) { WorkerId(1) } else { WorkerId(0) };
    let err = e.begin_migration("a", dst, 1).unwrap_err();
    assert_eq!(err.reason, MigrationAbortReason::Precondition);
    assert!(err.message.contains("route"), "{}", err.message);
    let outs = run(&mut e);
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    assert_eq!((done[0].num_output_tokens, done[0].worker), (20, Some(src.0)));
    assert_eq!(e.migrations_in_flight(), 0);
}

/// Review: grouped submission is atomic. Leg 1's id is taken by another
/// flow, so the transfer is refused and leg 0 is not left in flight.
#[test]
fn pp_kv_transfer_with_a_colliding_leg_submits_nothing() {
    use crate::kv_cache::{KvTransferKind, KvTransferSpec};
    let e = pp_pair(0.02, MigrationMode::StopAndCopy);
    let mut g = e.memory().lock().unwrap();
    let dst_nodes = g.member_nodes(1).unwrap().to_vec();
    let bg = g.path_via(&Endpoint::Network, &Endpoint::Node(dst_nodes[1]), Some("ip")).unwrap();
    g.submit_external("x@1>1", bg, 1 << 30, None, 0.0).unwrap();
    let fl = [5u32, 3];
    let kind = KvTransferKind::Migration { setup_s: 0.0, cap_bytes_per_s: None };
    let spec = KvTransferSpec { from: 0, from_layers: &fl, to: 1, to_layers: &fl, bytes: 8 * BLOCK_BYTES, kind };
    assert!(g.submit_kv_transfer("x", &spec, 0.0).is_err());
    assert!(!g.flows().contains("x@0>0"));
    assert!(!g.is_kv_transfer("x"));
    assert_eq!(g.flows().num_in_flight(), 1);
}

/// A 400-block hand-off (prefill retires at 2; ~0.42 s alone at 5e8), cut
/// at 2.1 by `cut`: the closed record carries both legs with the bytes they
/// moved until 2.1 (they share the decoder's 5e8 ingress, so 0.1 × 5e8 in
/// all), each short of its size.
fn pp_handoff_cut_at(cut: impl FnOnce(&mut Engine)) -> HandoffFlow {
    let mut e = pp_pd(2.0, 0.5, 4);
    e.submit(Request::new("a".into(), 0, 0.0, 6400, 4));
    let mut outs = Vec::new();
    step_to(&mut e, 2.05, &mut outs);
    assert!(e.handoff_flows_in_flight().iter().any(|f| f.request_id == "a"));
    // A driver's clock move (no event): the graph is still at 2.05.
    e.advance_to(2.1);
    cut(&mut e);
    outs.extend(run(&mut e));
    let h: Vec<HandoffFlow> = handoffs(&outs).into_iter().filter(|f| f.request_id == "a").collect();
    assert_eq!(h.len(), 1, "{h:?}");
    let f = h[0].clone();
    assert!(near(f.end.unwrap(), 2.1), "{f:?}");
    assert_eq!(f.legs.len(), 2, "{f:?}");
    assert!(f.legs.iter().all(|l| l.moved > 0 && l.moved < l.bytes), "{f:?}");
    let moved: u64 = f.legs.iter().map(|l| l.moved).sum();
    assert!(((moved as f64) - 0.1 * IP).abs() <= 2.0, "{moved} {f:?}");
    f
}

/// Review: an explicit cancel settles the legs before closing the record.
#[test]
fn pp_handoff_cancel_keeps_leg_progress() {
    let f = pp_handoff_cut_at(|e| {
        e.cancel_request("a").unwrap();
    });
    assert_eq!(f.outcome, Some(HandoffEnd::Cancelled));
}

/// Review: a kill cancels the legs at the current time, not the graph's
/// last advance (2.05 here).
#[test]
fn pp_handoff_kill_settles_legs_at_the_kill() {
    let f = pp_handoff_cut_at(|e| {
        let d = decoders(e)[0];
        let (pool, _) = slot(e, d);
        e.kill_worker(pool, d).unwrap();
    });
    assert_eq!(f.outcome, Some(HandoffEnd::DestinationKilled));
}

/// Review: the decoder holds the prefix a NIXL hand-off skips until it
/// admits the request. "c" leaves blocks [1, 2] cached on the decoder, then
/// "e" leaves [5, 6] (more recent). While "d" (prompt [1, 2, …]) is on the
/// wire, the decoder fills all but two blocks: the two least recent cached
/// blocks go. Unheld, those are d's skipped prefix; held, they are e's, and
/// d still finds [1, 2] resident when it lands.
#[test]
fn pp_handoff_holds_the_skipped_prefix_on_the_decoder() {
    let mut e = pp_pd(2.0, 0.5, 4);
    let with_hashes = |id: &str, at: f64, h: &[u64]| {
        let mut r = Request::new(id.into(), 0, at, h.len() as u32 * 16, 1);
        r.prompt_block_hashes = h.to_vec();
        r
    };
    e.submit(with_hashes("c", 0.0, &[1, 2]));
    e.submit(with_hashes("e", 10.0, &[5, 6]));
    let d_hashes: Vec<u64> = [1, 2].into_iter().chain(1000..1098).collect();
    e.submit(with_hashes("d", 20.0, &d_hashes));
    let mut outs = Vec::new();
    while !e.handoff_flows_in_flight().iter().any(|f| f.request_id == "d") {
        outs.push(e.step().unwrap());
    }
    let dec = decoders(&e)[0];
    let (p, s) = slot(&e, dec);
    let sched = &mut e.topology.pools[p].worker_mut(s).scheduler;
    let total = sched.kv_cache_manager().total_blocks() as u32;
    let filler = Request::new("filler".into(), 0, 20.0, (total - 2) * 16, 1);
    assert!(sched.reserve_inbound(&filler, (total - 2) * 16));
    assert_eq!(sched.kv_cache_manager().hbm_prefix_tokens(&d_hashes), 32, "d's prefix was evicted");
    assert_eq!(sched.kv_cache_manager().hbm_prefix_tokens(&[5, 6]), 0);
    assert!(sched.release_inbound("filler"));
    outs.extend(run(&mut e));
    let d = handoffs(&outs).into_iter().find(|f| f.request_id == "d").unwrap();
    assert_eq!(d.bytes, 98 * BLOCK_BYTES);
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).filter(|t| t.request_id == "d").collect();
    assert_eq!(done.len(), 1);
    // The hold went at admission: nothing is left pinned.
    let sched = &e.topology.pools[p].worker(s).scheduler;
    assert_eq!(sched.kv_cache_manager().num_free_blocks(), total as usize);
}

/// Cleanup w2: the legacy (non-NIXL) hand-off holds the prefix it skips
/// too. Same scenario as `pp_handoff_holds_the_skipped_prefix_on_the_decoder`
/// on a plain P/D pair with a slow link: unheld, the decoder evicted d's
/// cached [1, 2] while d was on the wire, though the transfer had skipped
/// them; held, it evicts e's [5, 6] and d lands on its resident prefix.
#[test]
fn legacy_handoff_holds_the_skipped_prefix_on_the_decoder() {
    let mut e = pd_with(1, 1e9, scheduler(16, 256));
    e.submit(hashed_req("c", 0.0, &[1, 2], 2));
    e.submit(hashed_req("e", 10.0, &[5, 6], 2));
    let d_hashes: Vec<u64> = [1, 2].into_iter().chain(1000..1098).collect();
    e.submit(hashed_req("d", 20.0, &d_hashes, 2));
    let mut outs = Vec::new();
    while !e.handoff_flows_in_flight().iter().any(|f| f.request_id == "d") {
        outs.push(e.step().unwrap());
    }
    let dec = decoders(&e)[0];
    let (p, s) = slot(&e, dec);
    let sched = &mut e.topology.pools[p].worker_mut(s).scheduler;
    let total = sched.kv_cache_manager().total_blocks() as u32;
    let filler = Request::new("filler".into(), 0, 20.0, (total - 2) * 16, 1);
    assert!(sched.reserve_inbound(&filler, (total - 2) * 16));
    assert_eq!(sched.kv_cache_manager().hbm_prefix_tokens(&d_hashes), 32, "d's prefix was evicted");
    assert_eq!(sched.kv_cache_manager().hbm_prefix_tokens(&[5, 6]), 0);
    assert!(sched.release_inbound("filler"));
    outs.extend(run(&mut e));
    let done: Vec<&RequestTiming> =
        outs.iter().flat_map(|o| o.completions.iter()).filter(|t| t.request_id == "d").collect();
    assert_eq!(done.len(), 1);
    assert_eq!(done[0].decode_cached_tokens, Some(32));
    // The hold went at admission: nothing is left pinned.
    let sched = &e.topology.pools[p].worker(s).scheduler;
    assert_eq!(sched.kv_cache_manager().num_free_blocks(), total as usize);
}

/// Review w3 A: a landed hand-off whose hold gives way before its admission
/// recomputes the skipped prefix the decoder then evicts. "c" leaves [1, 2]
/// cached on an 8-block decoder; "b" (prompt [1, 2, 3]) skips them and is on
/// the wire when "a" (a delivered context of all 8 blocks) is queued ahead
/// of it. At b's landing both wait: a cannot fit beside b's hold, nothing
/// runs, so the hold goes and a's blocks evict [1, 2]. b must then recompute
/// its prompt instead of decoding on its old frontier. Both connectors:
/// legacy (plain P/D) and NIXL (PP prefill).
#[test]
fn a_landed_handoff_recomputes_a_prefix_evicted_after_its_hold_went() {
    for nixl in [false, true] {
        let mut e = if nixl {
            pp_pd_small_decoder(2.0, 0.5, 8)
        } else {
            let mut e = pd_with(1, 1e9, scheduler(16, 8));
            e.set_handoff_connector(HandoffConnector::FirstTokenWithKv);
            e
        };
        assert_eq!(e.handoff_connector() == HandoffConnector::Nixl, nixl);
        e.submit(hashed_req("c", 0.0, &[1, 2], 2));
        e.submit(hashed_req("b", 20.0, &[1, 2, 3], 2));
        let mut outs = Vec::new();
        while !e.handoff_flows_in_flight().iter().any(|f| f.request_id == "b") {
            outs.push(e.step().unwrap());
        }
        let (p, s) = slot(&e, decoders(&e)[0]);
        let sched = &mut e.topology.pools[p].worker_mut(s).scheduler;
        let total = sched.kv_cache_manager().total_blocks() as u32;
        assert_eq!(total, 8);
        assert_eq!(sched.kv_cache_manager().hbm_prefix_tokens(&[1, 2, 3]), 32);
        // a: KV delivered for all but its last position; it needs every block.
        let mut a = Request::new("a".into(), 0, 20.0, total * 16, 1);
        a.prompt_block_hashes = (100..100 + total as u64).collect();
        a.num_computed_tokens = total * 16 - 1;
        sched.add_request_at(a, 20.0);
        outs.extend(run(&mut e));
        let b_first = outs
            .iter()
            .filter_map(|o| o.iteration.as_ref())
            .filter(|it| it.pool == p)
            .flat_map(|it| it.progress.iter())
            .find(|r| &*r.request_id == "b")
            .expect("b runs on the decoder");
        // The whole prompt is recomputed (unfixed: 1 position at 48 / 47).
        assert_eq!((b_first.context_tokens, b_first.num_tokens), (0, 48), "nixl={nixl}");
        let done = outs.iter().flat_map(|o| o.completions.iter()).filter(|t| t.request_id == "b").count();
        assert_eq!(done, 1, "nixl={nixl}");
    }
}

/// [`pp_pd`] with a `decode_blocks`-block decoder.
fn pp_pd_small_decoder(t_prefill: f64, t_decode: f64, decode_blocks: u64) -> Engine {
    let ps = pp_sched();
    let topo = DisaggTopology {
        prefill: nic_cluster(1, t_prefill),
        decode: nic_cluster(1, t_decode),
        kv_link_bw: Some(1e12),
    };
    let timing = pp_timing(2, &ps);
    let t = Topology::from_disagg_per_pool_with_pp(&topo, model(), ps, scheduler(4, decode_blocks), [Some(2), None])
        .unwrap()
        .with_pp_timing(0, timing)
        .unwrap()
        .with_router(&RouterConfig::RoundRobin {});
    let mut e = Engine::new(t);
    e.set_pool_kv_layers(0, vec![5, 3]).unwrap();
    e
}

/// Review: a completed two-phase PP copy reports its phase-1 legs on the
/// `Completed` event (they sum to the phase-1 bytes) and leaves no folded
/// completion record behind in the graph for either phase.
#[test]
fn pp_two_phase_reports_phase1_legs_and_drains_its_stats() {
    let mut e = pp_pair(0.02, MigrationMode::TwoPhase);
    e.submit(Request::new("a".into(), 0, 0.0, 600, 200));
    pp_decode_until(&mut e, "a", 3);
    let src = e.request_worker("a").unwrap();
    let dst = if src == WorkerId(0) { WorkerId(1) } else { WorkerId(0) };
    e.begin_migration("a", dst, 2).unwrap();
    let outs = run(&mut e);
    let ev = migs(&outs);
    let MigrationEventKind::Frozen { bytes, delta_bytes, .. } = ev[0].kind else { panic!("{ev:?}") };
    assert!(ev[0].phase1_legs.is_empty());
    let done = &ev[1];
    assert!(matches!(done.kind, MigrationEventKind::Completed { .. }), "{ev:?}");
    assert_eq!(done.phase1_legs.len(), 2, "{done:?}");
    assert_eq!(done.phase1_legs.iter().map(|l| l.bytes).sum::<u64>(), bytes - delta_bytes);
    assert!(done.phase1_legs.iter().all(|l| l.moved == l.bytes && l.id.contains(":p1@")));
    let mut g = e.memory().lock().unwrap();
    assert!(g.take_transfer_stat("rec:mig:a:1:p1").is_none());
    assert!(g.take_transfer_stat("rec:mig:a:1").is_none());
}

// --- Review round 3 ---------------------------------------------------------

fn hashed_req(id: &str, at: f64, h: &[u64], out: u32) -> Request {
    let mut r = Request::new(id.into(), 0, at, h.len() as u32 * 16, out);
    r.prompt_block_hashes = h.to_vec();
    r
}

fn decoder_free(e: &Engine) -> (usize, usize) {
    let (p, s) = slot(e, decoders(e)[0]);
    let m = e.topology.pools[p].worker(s).scheduler.kv_cache_manager();
    (m.num_free_blocks(), m.total_blocks())
}

/// Review r3 (a): a fully cached block-aligned prompt. vLLM's local hit is
/// capped at the token count less one, block-aligned, so the hand-off still
/// pulls the last block and the decoder holds only the first three. With
/// every other decoder block taken, the request is admitted (its last
/// block's copy is the one free block) and completes; a hold of all four
/// left it no block to write.
#[test]
fn pp_full_hit_handoff_pulls_the_last_block_and_fits_a_full_decoder() {
    let mut e = pp_pd(2.0, 0.5, 4);
    e.submit(hashed_req("c", 0.0, &[1, 2, 3, 4], 1));
    run(&mut e);
    let (p, s) = slot(&e, decoders(&e)[0]);
    let (_, total) = decoder_free(&e);
    let filler = Request::new("filler".into(), 0, 0.0, (total as u32 - 4) * 16, 1);
    assert!(e.topology.pools[p].worker_mut(s).scheduler.reserve_inbound(&filler, (total as u32 - 4) * 16));
    let t = e.current_time() + 1.0;
    e.submit(hashed_req("z", t, &[1, 2, 3, 4], 1));
    let outs = run(&mut e);
    let z = handoffs(&outs).into_iter().find(|f| f.request_id == "z").unwrap();
    assert_eq!(z.bytes, BLOCK_BYTES, "{z:?}");
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).filter(|r| r.request_id == "z").collect();
    assert_eq!(done.len(), 1);
}

/// Review r3 (c): the hold takes no fresh or auxiliary block. A model
/// with per-sequence state (one aux block per sequence) holds one cached
/// block: exactly that block leaves the free list.
#[test]
fn a_handoff_hold_takes_no_aux_block() {
    let bs = 16u32;
    let mut kv = KVCacheManager::new(64 * BLOCK_BYTES, bs, |t| t as u64 * (BLOCK_BYTES / 16), BLOCK_BYTES, true);
    let mut c = hashed_req("c", 0.0, &[7, 9], 1);
    kv.allocate_blocks(&mut c, 32).unwrap();
    kv.free_request(&mut c);
    let free = kv.num_free_blocks();
    let mut pin = hashed_req("pin:b", 0.0, &[7, 8], 1);
    assert!(kv.hold_resident_prefix(&mut pin, 16));
    assert_eq!(kv.num_free_blocks(), free - 1);
    kv.free_request(&mut pin);
    assert_eq!(kv.num_free_blocks(), free);
}

/// Review r3 (fix 3, resumed), end to end: a NIXL prefill of a request
/// carrying k = 3 outputs (prefill length P + k − 1 = 63, budget 63, 1 s
/// stages) hands off when the one-token pass through its last known token
/// retires (3), not when the 63-token chunk does (2). With depth 2 that pass
/// is already in flight at 2; the scheduler test
/// `a_resumed_nixl_prefill_is_complete_only_after_its_internal_sample`
/// covers the case with nothing in flight.
#[test]
fn pp_resumed_request_hands_off_after_its_internal_sample() {
    let mut ps = pp_sched();
    ps.max_num_batched_tokens = 63;
    let topo = DisaggTopology { prefill: nic_cluster(1, 2.0), decode: nic_cluster(1, 0.5), kv_link_bw: Some(1e12) };
    let timing = pp_timing(2, &ps);
    let t = Topology::from_disagg_per_pool_with_pp(&topo, model(), ps, scheduler(4, 512), [Some(2), None])
        .unwrap()
        .with_pp_timing(0, timing)
        .unwrap()
        .with_router(&RouterConfig::RoundRobin {});
    let mut e = Engine::new(t);
    e.set_pool_kv_layers(0, vec![5, 3]).unwrap();
    let mut r = Request::new("r".into(), 0, 0.0, 61, 10);
    r.num_output_tokens = 3;
    r.first_token_time = Some(0.0);
    e.submit(r);
    let outs = run(&mut e);
    let h = handoffs(&outs);
    assert_eq!(h.len(), 1, "{h:?}");
    assert!(near(h[0].start, 3.0), "{:?}", h[0]);
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    assert_eq!(done[0].num_output_tokens, 10);
}

/// Review r3: a source kill mid-hand-off releases the decoder's hold.
#[test]
fn pp_source_kill_releases_the_decoder_hold() {
    let mut e = pp_pd(2.0, 0.5, 4);
    e.submit(hashed_req("c", 0.0, &[1, 2, 3, 4, 5], 1));
    run(&mut e);
    let t = e.current_time() + 1.0;
    let h: Vec<u64> = [1, 2, 3, 4].into_iter().chain(100..496).collect();
    e.submit(hashed_req("d", t, &h, 4));
    let mut outs = Vec::new();
    while !e.handoff_flows_in_flight().iter().any(|f| f.request_id == "d") {
        outs.push(e.step().unwrap());
    }
    let (p, s) = slot(&e, decoders(&e)[0]);
    assert!(e.topology.pools[p].worker(s).scheduler.kv_cache_manager().num_free_blocks() < decoder_free(&e).1);
    let src = e.pool_members(0)[0].0;
    e.kill_worker(0, src).unwrap();
    outs.extend(run(&mut e));
    let d = handoffs(&outs).into_iter().find(|f| f.request_id == "d").unwrap();
    assert_eq!(d.outcome, Some(HandoffEnd::SourceKilled));
    let (free, total) = decoder_free(&e);
    assert_eq!(free, total, "no hold left");
    assert!(!e.topology.pools[p].worker_mut(s).scheduler.release_handoff_pin("d"));
}

/// Review r3: PP prefill + PP1 decoder with a detection delay. The decoder
/// is killed (detection deferred) before (`at = 1`, during the prefill) or
/// during (`at = 2.05`) a hand-off of a prompt with a held prefix; once its
/// removal is detected the request fails and nothing is left in flight.
fn pp_decoder_dead_with_detect_delay(at: f64) {
    let mut e = pp_pd(2.0, 0.5, 4);
    e.submit(hashed_req("c", 0.0, &[1, 2, 3, 4, 5], 1));
    run(&mut e);
    let t0 = e.current_time() + 1.0;
    let h: Vec<u64> = [1, 2, 3, 4].into_iter().chain(100..496).collect();
    e.submit(hashed_req("d", t0, &h, 4));
    let mut outs = Vec::new();
    step_to(&mut e, t0 + at, &mut outs);
    let dec = decoders(&e)[0];
    let pool = e.decode_pool().unwrap();
    e.kill_worker_deferred(pool, dec).unwrap();
    step_to(&mut e, t0 + 5.0, &mut outs);
    e.finish_removal(pool, dec).unwrap();
    outs.extend(run(&mut e));
    let failed: Vec<&FailedRequest> = outs.iter().flat_map(|o| o.failed.iter()).filter(|f| f.request.request_id == "d").collect();
    assert_eq!(failed.len(), 1, "{failed:?}");
    assert!(e.handoff_flows_in_flight().is_empty());
    assert_eq!(e.memory().lock().unwrap().flows().num_in_flight(), 0);
}

#[test]
fn pp_decoder_dead_before_the_handoff_with_detect_delay() {
    pp_decoder_dead_with_detect_delay(1.0);
}

#[test]
fn pp_decoder_dead_during_the_handoff_with_detect_delay() {
    pp_decoder_dead_with_detect_delay(2.05);
}

/// Review r3 (semantic merge, item 1): a PP3 prefill (layers [3, 3, 2])
/// with shrink variants of width 2 (layers [5, 3]) and 1, restarted
/// smaller on its first `width` surviving member nodes, hands a 64-token
/// prompt (4 blocks) off to the PP1 decoder by its own layout: one leg per
/// surviving member, split by its layers. Returns the hand-off.
fn shrunk_pp3_handoff(width: usize) -> HandoffFlow {
    let ps = pp_sched();
    let topo = DisaggTopology { prefill: nic_cluster(1, 2.0), decode: nic_cluster(1, 0.5), kv_link_bw: Some(1e12) };
    let kv = ps.kv_cache_capacity;
    let t = Topology::from_disagg_per_pool_with_pp(&topo, model(), ps.clone(), scheduler(4, 512), [Some(3), None])
        .unwrap()
        .with_pp_timing(0, pp_timing(3, &ps))
        .unwrap()
        .with_pp_variant(0, PpVariant { stages: 2, kv_cache_capacity: kv, timing: Some(pp_timing(2, &ps)) })
        .unwrap()
        .with_pp_variant(0, PpVariant { stages: 1, kv_cache_capacity: kv, timing: None })
        .unwrap()
        .with_router(&RouterConfig::RoundRobin {});
    let mut e = Engine::new(t);
    e.set_pool_kv_layers(0, vec![3, 3, 2]).unwrap();
    e.set_pool_kv_layers(0, vec![5, 3]).unwrap();
    // A width-1 layout is implicit; a duplicate width or other total is refused.
    assert!(e.set_pool_kv_layers(0, vec![4, 4]).is_err());
    let src = e.pool_members(0)[0].0;
    let nodes = e.memory().lock().unwrap().member_nodes(src.0 as usize).unwrap().to_vec();
    e.kill_worker(0, src).unwrap();
    let narrow = e.add_worker_at(0, Placement::MemberNodes(&nodes[..width]), Some(0.0)).unwrap();
    let dec = decoders(&e)[0];
    // Even a zero-byte estimate needs the narrow worker's own layout.
    assert!(e.handoff_estimate_s(narrow, dec, 0).is_ok());
    e.submit(hashed_req("r", 1.0, &[1, 2, 3, 4], 2));
    let outs = run(&mut e);
    let h = handoffs(&outs);
    assert_eq!(h.len(), 1, "{h:?}");
    assert_eq!(h[0].outcome, Some(HandoffEnd::Delivered));
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    assert_eq!(done.len(), 1);
    assert_eq!(done[0].num_output_tokens, 2);
    h[0].clone()
}

#[test]
fn a_prefill_shrunk_to_pp2_hands_off_by_its_own_layers() {
    let h = shrunk_pp3_handoff(2);
    assert_eq!(h.bytes, 4 * BLOCK_BYTES);
    // 4 blocks over 8 layers: [5, 3].
    assert_eq!(h.legs.iter().map(|l| (l.layers, l.bytes)).collect::<Vec<_>>(), vec![(5, 1_310_720), (3, 786_432)]);
}

/// Review r3 (semantic merge, item 2), end to end: an async V2 PP2 prefill
/// (depth 3) hands a 64-token prompt off once, at the retirement of its one
/// prompt batch (τ = 1 per stage: 2), with no extra prefill row, and the
/// PP1 decoder delivers every client token. Coverage: the scheduler test
/// `async_v2_nixl_prefill_samples_once_and_hands_off_clean` is the
/// regression (here the batch retires before a third formation).
#[test]
fn an_async_pp2_prefill_hands_off_once_after_its_prompt_batch() {
    let mut e = pp_pd_with(2.0, 0.5, 4, |c| c.pipeline.runner = Some(crate::config::PpRunner::AsyncV2));
    e.submit(hashed_req("a", 0.0, &[1, 2, 3, 4], 3));
    let outs = run(&mut e);
    let h = handoffs(&outs);
    assert_eq!(h.len(), 1, "{h:?}");
    assert!(near(h[0].start, 2.0), "{:?}", h[0]);
    let rows: Vec<u32> = progress_of(&outs, "a", 0).iter().map(|p| p.3).collect();
    assert_eq!(rows, vec![64], "prefill rows: the prompt only");
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    assert_eq!(done.len(), 1);
    assert_eq!(done[0].num_output_tokens, 3);
}

/// Review r3 (semantic merge, item 3): a stop-and-copy between a PP3
/// worker (layers [3, 3, 2]) and one restarted smaller as PP2 ([5, 3]) of
/// the same pool is split by each side's own layout: four legs over the
/// intersecting layer ranges [0,3)→0, [3,5)→0, [5,6)→1, [6,8)→1.
#[test]
fn a_migration_between_a_pp3_and_a_shrunk_pp2_worker_uses_both_layouts() {
    let s = pp_sched();
    let kv = s.kv_cache_capacity;
    let topo = Topology::aggregated_pp(nic_cluster(2, 0.02), model(), s.clone(), 3)
        .unwrap()
        .with_pp_timing(0, pp_timing(3, &s))
        .unwrap()
        .with_pp_variant(0, PpVariant { stages: 2, kv_cache_capacity: kv, timing: Some(pp_timing(2, &s)) })
        .unwrap()
        .with_router(&RouterConfig::RoundRobin {});
    let mut e = Engine::new(topo);
    e.set_pool_kv_layers(0, vec![3, 3, 2]).unwrap();
    e.set_pool_kv_layers(0, vec![5, 3]).unwrap();
    e.set_migration_config(MigrationConfig { mode: MigrationMode::StopAndCopy, ..MigrationConfig::default() });
    let gone = WorkerId(1);
    let nodes = e.memory().lock().unwrap().member_nodes(gone.0 as usize).unwrap().to_vec();
    e.kill_worker(0, gone).unwrap();
    let narrow = e.add_worker_at(0, Placement::MemberNodes(&nodes[..2]), Some(0.0)).unwrap();
    e.submit(Request::new("a".into(), 0, 0.0, 64, 200));
    pp_decode_until(&mut e, "a", 5);
    let src = e.request_worker("a").unwrap();
    let dst = if src == narrow { WorkerId(0) } else { narrow };
    e.begin_migration("a", dst, 1).unwrap();
    let outs = run(&mut e);
    let ev = migs(&outs);
    let MigrationEventKind::Frozen { bytes, .. } = ev[0].kind else { panic!("{ev:?}") };
    let MigrationEventKind::Completed { .. } = ev[1].kind else { panic!("{ev:?}") };
    let legs: Vec<u32> = ev[1].legs.iter().map(|l| l.layers).collect();
    // Either direction intersects to the same ranges.
    assert_eq!(legs, vec![3, 2, 1, 2], "{:?}", ev[1].legs);
    assert_eq!(ev[1].legs.iter().map(|l| l.bytes).sum::<u64>(), bytes);
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    assert_eq!(done[0].num_output_tokens, 200);
    assert_eq!(done[0].worker, Some(dst.0));
}

#[test]
fn a_prefill_shrunk_to_pp1_hands_off_in_one_leg() {
    let h = shrunk_pp3_handoff(1);
    assert_eq!(h.bytes, 4 * BLOCK_BYTES);
    assert_eq!(h.legs.iter().map(|l| (l.layers, l.bytes)).collect::<Vec<_>>(), vec![(8, 4 * BLOCK_BYTES)]);
}

/// Convergence stepping rule 5: under async V2 at P = 1 (`Q = 2`) a request freezes for a
/// migration only with none of its entries in flight, so the source never freezes KV of
/// uncommitted tokens: every token is produced once, and nothing of `a` commits on the source
/// after its freeze.
#[test]
fn async_p1_migration_waits_for_inflight_entries() {
    let mut s = scheduler(16, 512);
    s.pipeline.runner = Some(crate::config::PpRunner::AsyncV2);
    let mut e = pd_with(2, 1e9, s);
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 300));
    let mut outs = decode_until(&mut e, "a", 20);
    let src = e.request_worker("a").unwrap();
    let dst = other(&e, src);
    e.begin_migration("a", dst, 3).unwrap();
    let mut t_freeze = None;
    for o in run(&mut e) {
        for m in &o.migrations {
            if let MigrationEventKind::Frozen { t, .. } = m.kind {
                t_freeze = Some(t);
            }
        }
        outs.push(o);
    }
    let tf = t_freeze.expect("a froze");
    let src_after: usize = outs
        .iter()
        .filter_map(|o| o.iteration.as_ref())
        .filter(|it| it.worker_id == src && it.end_time > tf)
        .flat_map(|it| it.progress.iter())
        .filter(|p| &*p.request_id == "a")
        .count();
    assert_eq!(src_after, 0, "no entry of a retires on the source after the freeze");
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    assert_eq!(done.len(), 1);
    assert_eq!(done[0].num_output_tokens, 300);
    assert_eq!(committed(&outs, "a"), 300);
}

/// Single-stage async scheduling (`[scheduler] async_scheduling = true`) is for aggregated
/// engines: a P/D topology refuses it (either pool), as does a field conflict.
#[test]
fn async_scheduling_is_refused_on_pd_pools() {
    let mut s = scheduler(16, 512);
    s.async_scheduling = Some(true);
    let topo = DisaggTopology { prefill: cluster(1), decode: cluster(2), kv_link_bw: Some(1e9) };
    let err = Topology::from_disagg_per_pool(&topo, model(), s.clone(), scheduler(16, 512)).err().unwrap();
    assert!(err.contains("prefill pool") && err.contains("P/D"), "{err}");
    let err = Topology::from_disagg_per_pool(&topo, model(), scheduler(16, 512), s).err().unwrap();
    assert!(err.contains("decode pool") && err.contains("P/D"), "{err}");
    let mut bad = scheduler(16, 512);
    bad.async_scheduling = Some(false);
    bad.pipeline.runner = Some(crate::config::PpRunner::SyncV1);
    let err = Topology::from_disagg(&topo, model(), bad).err().unwrap();
    assert!(err.contains("exclusive"), "{err}");
}

/// One aggregated pool of `workers` single-stage workers (one per node, round robin);
/// migrations run over the nodes' NICs.
fn agg_with(workers: u32, sched: SchedulerConfig) -> Engine {
    let mut c = cluster(workers);
    c.hardware.memory = Some(toml::from_str(PP_NIC).unwrap());
    Engine::new(
        Topology::aggregated(c, model(), sched)
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    )
}

/// An aggregated async engine (two workers, `max_tokens` stop) running `a` (1000-token prompt,
/// 600 outputs) with two-phase migration.
fn async_agg_two_phase() -> Engine {
    let mut s = scheduler(16, 512);
    s.async_scheduling = Some(true);
    s.async_stop = Some(crate::config::AsyncStop::MaxTokens);
    let mut e = agg_with(2, s);
    e.set_migration_config(MigrationConfig {
        mode: MigrationMode::TwoPhase,
        ..MigrationConfig::default()
    });
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 600));
    e
}

/// `a`'s retired and scheduled frontiers on its worker (the scheduled one is advanced at
/// formation, ahead of the retired one while a batch carrying it is in flight).
fn frontiers(e: &Engine, id: &str) -> (u32, u32) {
    let (p, s) = slot(e, e.request_worker(id).unwrap());
    let w = e.topology.pools[p].worker(s);
    let r = w.scheduler.running().iter().find(|r| r.request_id == id).unwrap();
    (w.scheduler.retired_frontier(r), r.num_computed_tokens)
}

/// Step until `stop` holds for `a` as its worker holds it (decoding).
fn step_until(e: &mut Engine, stop: impl Fn(&Engine, &HeldRequest) -> bool) -> Vec<StepOutcome> {
    let mut v = Vec::new();
    loop {
        if held(e, "a").is_some_and(|h| !h.prefill && stop(e, &h)) {
            return v;
        }
        v.push(e.step().unwrap());
    }
}

/// The other worker of the aggregated pool.
fn agg_other(e: &Engine, w: WorkerId) -> WorkerId {
    e.pool_members(0).into_iter().map(|(x, _)| x).find(|&x| x != w).unwrap()
}

/// Run a begun migration of `a` to the end; checks every token commits once on the
/// destination and nothing of `a` retires on the source after its freeze. Returns the
/// freeze's `(bytes, delta_bytes)`.
fn finish_async_migration(e: &mut Engine, mut outs: Vec<StepOutcome>, src: WorkerId, dst: WorkerId) -> (u64, u64) {
    outs.extend(run(e));
    let ev = migs(&outs);
    let MigrationEventKind::Frozen { t: tf, bytes, delta_bytes, .. } = ev[0].kind else {
        panic!("{ev:?}")
    };
    let src_after = outs
        .iter()
        .filter_map(|o| o.iteration.as_ref())
        .filter(|it| it.worker_id == src && it.end_time > tf)
        .flat_map(|it| it.progress.iter())
        .filter(|p| &*p.request_id == "a")
        .count();
    assert_eq!(src_after, 0, "no entry of a retires on the source after the freeze");
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    assert_eq!((done.len(), done[0].worker, done[0].num_output_tokens), (1, Some(dst.0), 600));
    assert_eq!(committed(&outs, "a"), 600);
    (bytes, delta_bytes)
}

/// `two_phase` under single-stage async scheduling on an aggregated pool: phase 1 copies while
/// the request decodes with a batch queued behind the running one; the freeze waits for both
/// in-flight entries, so nothing of `a` retires on the source after it, the delta covers the
/// context at the freeze, and every token commits exactly once.
#[test]
fn async_p1_two_phase_migration_drains_both_queued_batches() {
    let mut e = async_agg_two_phase();
    let outs = step_until(&mut e, |_, h| h.output_tokens >= 10);
    let src = e.request_worker("a").unwrap();
    let dst = agg_other(&e, src);
    let (retired, scheduled) = frontiers(&e, "a");
    assert!(scheduled > retired, "a batch of a is in flight");
    let bpb = model().kv_storage_bytes(16);
    let phase1 = u64::from(retired.div_ceil(16)) * bpb;
    e.begin_migration("a", dst, 1).unwrap();
    let (bytes, delta_bytes) = finish_async_migration(&mut e, outs, src, dst);
    assert_eq!(bytes, phase1 + delta_bytes, "phase 1 copied the retired frontier");
    assert!(delta_bytes > 0 && delta_bytes < phase1, "a non-empty, small delta");
}

/// Review (ttft-async r2): `two_phase` begun with the retired frontier on a block boundary
/// (1008 = 63 blocks) and the scheduled one past it (a batch in flight). Phase 1 copies the
/// 63 retired blocks; the policy estimate (`migration_bytes`, the scheduled frontier, kept as
/// is so sync runs are unchanged) is exactly the straddled block more; the delta brings the
/// total to the context at the freeze.
#[test]
fn async_two_phase_from_a_block_boundary_copies_the_retired_frontier() {
    let mut e = async_agg_two_phase();
    let outs = step_until(&mut e, |e, _| {
        let (retired, scheduled) = frontiers(e, "a");
        retired == 1008 && scheduled > 1008
    });
    let bpb = model().kv_storage_bytes(16);
    let estimate = e.migration_bytes("a").unwrap();
    assert_eq!(estimate, 64 * bpb, "the scheduled frontier straddles into block 64");
    assert_eq!(held(&e, "a").unwrap().context_tokens, frontiers(&e, "a").1);
    let src = e.request_worker("a").unwrap();
    let dst = agg_other(&e, src);
    e.begin_migration("a", dst, 1).unwrap();
    let (bytes, delta_bytes) = finish_async_migration(&mut e, outs, src, dst);
    assert_eq!(bytes, 63 * bpb + delta_bytes, "phase 1 moved the 63 retired blocks");
    assert_eq!(delta_bytes % bpb, 0);
    assert!(delta_bytes >= bpb, "the delta carries block 64 at least");
}

/// Convergence §2(b): a P = 1 prefill's hand-off is emitted at the retirement of its last
/// prompt pass (`take_handoff_ready` → `start_handoff` inside the retirement step), not one
/// event later: each hand-off starts at its request's prefill retirement.
#[test]
fn p1_handoff_starts_at_the_prefill_retirement() {
    let mut e = pd(1e9);
    e.submit(Request::new("a".into(), 0, 0.0, 1000, 5));
    e.submit(Request::new("b".into(), 0, 0.01, 300, 5));
    let outs = run(&mut e);
    let h = handoffs(&outs);
    assert_eq!(h.len(), 2, "{h:?}");
    for f in &h {
        let last_prefill = progress_of(&outs, &f.request_id, e.entry_pool())
            .iter()
            .filter(|p| p.1)
            .map(|p| p.0)
            .fold(f64::MIN, f64::max);
        assert!(near(f.start, last_prefill), "{f:?} vs {last_prefill}");
    }
    let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
    assert_eq!(done.len(), 2);
}

/// WP3: explicit `HandoffConnector` (`Nixl` default vs `FirstTokenWithKv`
/// opt-in) works identically at both `P = 1` and `P = 2`, independent of `pp > 1`.
#[test]
fn nixl_vs_first_token_with_kv_at_p1_and_p2() {
    let make_engine = |p: u32, connector: HandoffConnector| -> Engine {
        let mut e = if p == 2 {
            pp_pd(2.0, 0.5, 4)
        } else {
            let topo = DisaggTopology {
                prefill: nic_cluster(1, 2.0),
                decode: nic_cluster(1, 0.5),
                kv_link_bw: Some(1e12),
            };
            Engine::new(
                Topology::from_disagg_per_pool(&topo, model(), pp_sched(), scheduler(4, 512))
                    .unwrap()
                    .with_router(&RouterConfig::RoundRobin {}),
            )
        };
        // Default connector is Nixl at every P (not keyed on pp > 1).
        assert_eq!(e.handoff_connector(), HandoffConnector::Nixl);
        e.set_handoff_connector(connector);
        assert_eq!(e.handoff_connector(), connector);
        e
    };

    for p in [1u32, 2] {
        // 1. Nixl: max_tokens = 1 and max_tokens = 3 both hand off; decoder
        // recomputes row L - 1 and emits the client's first token after delivery.
        for target_out in [1u32, 3] {
            let mut e = make_engine(p, HandoffConnector::Nixl);
            e.submit(Request::new("r".into(), 0, 0.0, 64, target_out));
            let outs = run(&mut e);
            let h = handoffs(&outs);
            assert_eq!(h.len(), 1, "P={p} Nixl out={target_out}: must hand off");
            assert_eq!(h[0].legs.len(), p as usize, "P={p} Nixl legs");
            let dec = progress_of(&outs, "r", 1);
            assert_eq!(dec.len(), target_out as usize, "P={p} Nixl dec={dec:?}");
            // First decoder pass recomputes row 63 (was_prefill = true, 1 token).
            assert_eq!((dec[0].1, dec[0].2, dec[0].3), (true, 63, 1), "P={p} Nixl dec={dec:?}");
            let cs = commits(&outs, "r");
            assert_eq!(cs.len(), target_out as usize, "P={p} Nixl commits={cs:?}");
            let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
            assert_eq!(done.len(), 1);
            let t = done[0];
            assert_eq!(t.num_output_tokens, target_out);
            assert!(
                near(t.first_token_time, t.handoff_done_time + 0.5),
                "P={p} Nixl: first_token {} vs handoff {} + 0.5",
                t.first_token_time,
                t.handoff_done_time
            );
            assert!(near(cs[0], t.first_token_time));
        }

        // 2. FirstTokenWithKv with max_tokens = 1: finishes on prefill, 0 hand-offs.
        {
            let mut e = make_engine(p, HandoffConnector::FirstTokenWithKv);
            e.submit(Request::new("r1".into(), 0, 0.0, 64, 1));
            let outs = run(&mut e);
            assert!(handoffs(&outs).is_empty(), "P={p} FirstTokenWithKv out=1: no hand-off");
            let cs = commits(&outs, "r1");
            assert_eq!(cs.len(), 1, "P={p} FirstTokenWithKv out=1 commits={cs:?}");
            let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
            assert_eq!(done.len(), 1);
            assert_eq!(done[0].num_output_tokens, 1);
            assert!(near(done[0].first_token_time, 2.0), "P={p} {:?}", done[0]);
            assert!(near(cs[0], 2.0));
        }

        // 3. FirstTokenWithKv with max_tokens = 3: first token travels with KV
        // and commits at delivery; decoder runs only 2 pure decode steps.
        {
            let mut e = make_engine(p, HandoffConnector::FirstTokenWithKv);
            e.submit(Request::new("r3".into(), 0, 0.0, 64, 3));
            let outs = run(&mut e);
            let h = handoffs(&outs);
            assert_eq!(h.len(), 1, "P={p} FirstTokenWithKv out=3");
            assert_eq!(h[0].legs.len(), p as usize);
            let dec = progress_of(&outs, "r3", 1);
            assert_eq!(dec.len(), 2, "P={p} FirstTokenWithKv dec={dec:?}");
            assert!(dec.iter().all(|d| !d.1 && d.3 == 1), "P={p} pure decode: {dec:?}");
            let cs = commits(&outs, "r3");
            assert_eq!(cs.len(), 3, "P={p} FirstTokenWithKv commits={cs:?}");
            let done: Vec<&RequestTiming> = outs.iter().flat_map(|o| o.completions.iter()).collect();
            assert_eq!(done.len(), 1);
            let t = done[0];
            assert_eq!(t.num_output_tokens, 3);
            assert!(
                near(t.first_token_time, t.handoff_done_time),
                "P={p} FirstTokenWithKv: first_token {} vs handoff {}",
                t.first_token_time,
                t.handoff_done_time
            );
            assert!(near(cs[0], t.handoff_done_time));
        }
    }
}
