//! SPOTLAB: tests for the SpotLab engine patches (arch.md §11.2): 1 (first
//! token delivery under P/D), 3 (`add_worker_at` / `join_worker_at`), 5
//! (`take_unstarted`), 4 (driver flows), 6 (`Engine::memory`), 10 (`cancel_request`) and 11
//! (committed tokens), 2 and 2b (step pricer; per-rank DP-attention
//! batches), 14 (per-pool P/D scheduler configs), 15 (hand-off flow records,
//! NIC hand-off per-flow cap), 16 (speculative decoding), 17 (read-only
//! observer accessors). A child module of
//! the engine, so it can look inside workers' queues.

use super::*;
use crate::config::{
    DisaggTopology, FabricConfig, FabricLink, HardwareConfig, LayerClass, MemoryConfig,
    ParallelConfig, Precision, WeightStream,
};
use crate::kv_cache::{ExternalEndpoint, SharingMode};
use crate::scheduler::SchedulingPolicy;
use std::collections::HashMap;

fn model() -> ModelSpec {
    ModelSpec {
        name: "test-dense".into(),
        hidden_dim: 1024,
        max_seq_len: 4096,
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

fn scheduler(max_num_seqs: u32) -> SchedulerConfig {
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
        kv_cache_capacity: 512 * model().kv_storage_bytes(16),
        max_model_len: None,
        policy: SchedulingPolicy::FCFS,
        enable_preemption_free: false,
        enable_cascade_attention: false,
        balance_set: None,
        admission: Default::default(),
        handoff_bytes: Default::default(),
        pipeline: Default::default(),
        async_scheduling: None,
        async_stop: None,
        enable_prefix_caching: true,
    }
}

/// `num_workers` one-GPU workers on nodes of `gpus_per_node` GPUs.
fn cluster(num_workers: u32, gpus_per_node: u32) -> ClusterSpec {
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
            gpus_per_node,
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

fn aggregated(num_workers: u32, gpus_per_node: u32, max_num_seqs: u32) -> Engine {
    Engine::new(
        Topology::aggregated(
            cluster(num_workers, gpus_per_node),
            model(),
            scheduler(max_num_seqs),
        )
        .unwrap()
        .with_router(&RouterConfig::RoundRobin {}),
    )
}

fn disagg(prefill: u32, decode: u32, link_bw: f64, max_num_seqs: u32) -> Engine {
    let topo = DisaggTopology {
        prefill: cluster(prefill, 1),
        decode: cluster(decode, 1),
        kv_link_bw: Some(link_bw),
    };
    Engine::new(
        Topology::from_disagg(&topo, model(), scheduler(max_num_seqs))
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    )
}

fn node(e: &Engine, w: WorkerId) -> usize {
    e.memory().lock().unwrap().node_of(w.0 as usize)
}

/// Step until idle, collecting every outcome.
fn run(e: &mut Engine) -> Vec<StepOutcome> {
    let mut out = Vec::new();
    while !e.is_idle() {
        out.push(e.step().unwrap());
    }
    out
}

fn completions(outcomes: &[StepOutcome]) -> Vec<RequestTiming> {
    let mut done: Vec<RequestTiming> = outcomes
        .iter()
        .flat_map(|o| o.completions.iter().cloned())
        .collect();
    done.sort_by(|a, b| a.request_id.cmp(&b.request_id));
    done
}

fn ids<'a>(reqs: impl IntoIterator<Item = &'a Request>) -> Vec<String> {
    reqs.into_iter().map(|r| r.request_id.clone()).collect()
}

// ----------------------------------------------------------------------
// Patch 1: first token delivery under P/D

/// A decode worker killed after the client got the first token: the
/// resubmitted request re-prefills, hands off a second time, and finishes
/// with the original first-token time and exactly its target of tokens.
#[test]
fn p1_decode_kill_keeps_the_delivered_first_token() {
    let fresh = || {
        let mut e = disagg(1, 2, 1e10, 16);
        e.set_handoff_connector(HandoffConnector::FirstTokenWithKv);
        e.submit(Request::new("a".into(), 0, 0.0, 512, 32));
        e
    };
    // Unperturbed run: when the first token reached the client.
    let mut base = fresh();
    let done = completions(&run(&mut base));
    assert_eq!(done.len(), 1);
    let (first, end) = (done[0].first_token_time, done[0].completion_time);
    let victim = WorkerId(done[0].worker.unwrap());
    assert!(first > done[0].prefill_done_time, "it travels with the KV");

    let mut e = fresh();
    let kill_at = first + (end - first) / 2.0;
    while e.next_event_time().unwrap() < kill_at {
        e.step().unwrap();
    }
    e.kill_worker(e.decode_pool().unwrap(), victim).unwrap();
    let out = e.step().unwrap();
    assert_eq!(out.failed.len(), 1);
    let failed = out.failed.into_iter().next().unwrap().request;
    let delivered = failed.num_output_tokens;
    assert!(delivered > 1 && delivered < 32, "{delivered}");
    assert_eq!(failed.first_token_time, Some(first));
    e.submit(failed);
    let outcomes = run(&mut e);
    let after: u32 = outcomes
        .iter()
        .filter_map(|o| o.iteration.as_ref())
        .flat_map(|it| it.progress.iter())
        .filter(|p| &*p.request_id == "a")
        .map(|p| p.num_output)
        .sum();
    assert_eq!(after, 32 - delivered, "no token produced twice");
    let done = completions(&outcomes);
    assert_eq!(done.len(), 1);
    assert_eq!(done[0].num_output_tokens, 32);
    assert_eq!(done[0].first_token_time, first, "not the second hand-off");
    assert!(done[0].handoff_done_time > kill_at);
}

/// A prefill worker killed while its hand-off is on the link: the first
/// token rode with that KV, so the client never got it. The request comes
/// back with no output and no first-token time; resubmitted, it delivers
/// its first token on its (first completed) hand-off.
#[test]
fn p1_prefill_kill_mid_handoff_forgets_the_undelivered_first_token() {
    let mut e = disagg(2, 1, 5e8, 16);
    e.set_handoff_connector(HandoffConnector::FirstTokenWithKv);
    e.submit(Request::new("a".into(), 0, 0.0, 512, 8));
    while e.handoffs_in_flight() == 0 {
        e.step().unwrap();
    }
    // The prefill pass is over: the token exists on the prefill side.
    let src = e.handoff_source["a"];
    assert_eq!(e.parked["a"].0.num_output_tokens, 1);
    assert!(e.parked["a"].0.first_token_time.is_some());
    let kill_at = e.current_time();
    e.kill_worker(e.entry_pool(), WorkerId(src as u32)).unwrap();
    let out = e.step().unwrap();
    assert_eq!(out.failed.len(), 1);
    let failed = &out.failed[0].request;
    assert_eq!(failed.num_output_tokens, 0);
    assert_eq!(failed.first_token_time, None);
    assert_eq!(failed.handoff_done_time, None);
    e.submit(out.failed[0].request.clone());
    let done = completions(&run(&mut e));
    assert_eq!(done.len(), 1);
    assert_eq!(done[0].num_output_tokens, 8);
    assert!(done[0].first_token_time > kill_at);
    assert_eq!(done[0].first_token_time, done[0].handoff_done_time);
}

/// No decoder takes the hand-off: the request fails without the token.
#[test]
fn p1_handoff_to_an_empty_decode_pool_hands_back_no_output() {
    let mut e = disagg(1, 1, 1e10, 16);
    let decode = e.decode_pool().unwrap();
    e.submit(Request::new("a".into(), 0, 0.0, 512, 8));
    e.drain_worker(decode, WorkerId(1)).unwrap();
    let mut failed = Vec::new();
    while !e.is_idle() {
        failed.extend(e.step().unwrap().failed);
    }
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0].reason, FailureReason::NoWorker);
    assert_eq!(failed[0].request.num_output_tokens, 0);
    assert_eq!(failed[0].request.first_token_time, None);
}

// ----------------------------------------------------------------------
// Patches 3 and 6: placement and deferred join

#[test]
fn p3_placement_fresh_node_and_existing_node() {
    let mut e = aggregated(1, 4, 16);
    assert_eq!(node(&e, WorkerId(0)), 0);
    let a = e.add_worker_at(0, Placement::FreshNode, Some(0.0)).unwrap();
    assert_eq!(node(&e, a), 1, "a fresh node, though node 0 has room");
    let b = e.add_worker_at(0, Placement::FreshNode, None).unwrap();
    assert_eq!(node(&e, b), 2);
    let c = e.add_worker_at(0, Placement::Node(1), None).unwrap();
    assert_eq!(node(&e, c), 1);
    for _ in 0..2 {
        let w = e.add_worker_at(0, Placement::Node(1), None).unwrap();
        assert_eq!(node(&e, w), 1);
    }
    let n = e.pool_members(0).len();
    assert!(
        e.add_worker_at(0, Placement::Node(1), None).is_err(),
        "full"
    );
    assert!(
        e.add_worker_at(0, Placement::Node(9), None).is_err(),
        "unused"
    );
    assert!(e.add_worker_at(3, Placement::FreshNode, None).is_err());
    assert_eq!(
        e.pool_members(0).len(),
        n,
        "a refused placement adds nothing"
    );
    // A node whose workers are all gone (its instance was killed) takes
    // nothing more, and a fresh node never reuses it.
    e.kill_worker(0, b).unwrap();
    assert!(e.add_worker_at(0, Placement::Node(2), None).is_err());
    let d = e.add_worker_at(0, Placement::FreshNode, None).unwrap();
    assert_eq!(node(&e, d), 3);
    // `Engine::memory` is the topology's graph.
    assert!(std::sync::Arc::ptr_eq(e.memory(), e.topology.memory()));
}

#[test]
fn p3_node_placement_refuses_another_pools_node() {
    let mut e = disagg(1, 1, 1e10, 16);
    let decode = e.decode_pool().unwrap();
    let (p_node, d_node) = (node(&e, WorkerId(0)), node(&e, WorkerId(1)));
    assert_ne!(p_node, d_node);
    assert!(e
        .add_worker_at(e.entry_pool(), Placement::Node(d_node), None)
        .is_err());
    // One GPU per node: the pool's own node is full too.
    assert!(e
        .add_worker_at(decode, Placement::Node(d_node), None)
        .is_err());
    // A fresh decode worker reaches the prefill pool and serves.
    let w = e
        .add_worker_at(decode, Placement::FreshNode, Some(0.0))
        .unwrap();
    e.kill_worker(decode, WorkerId(1)).unwrap();
    e.submit(Request::new("a".into(), 0, 0.0, 256, 8));
    let done = completions(&run(&mut e));
    assert_eq!(done.len(), 1);
    assert_eq!(done[0].worker, Some(w.0));
}

#[test]
fn p3_a_starting_worker_gets_no_work_until_its_deferred_join() {
    let mut e = aggregated(1, 1, 16);
    let s = e.add_worker_at(0, Placement::FreshNode, None).unwrap();
    assert_eq!(e.worker_state(s), Some(WorkerState::Starting));
    for i in 0..6 {
        e.submit(Request::new(format!("r{i}"), 0, i as f64 * 0.01, 64, 4));
    }
    let outcomes = run(&mut e);
    assert!(outcomes.iter().all(|o| o.worker_event.is_none()));
    let done = completions(&outcomes);
    assert_eq!(done.len(), 6);
    assert!(done.iter().all(|t| t.worker == Some(0)), "{done:?}");
    assert_eq!(e.worker_state(s), Some(WorkerState::Starting));
    assert!(
        e.join_worker_at(WorkerId(0), 1.0).is_err(),
        "already active"
    );
    assert!(e.join_worker_at(WorkerId(42), 1.0).is_err());

    let t = e.current_time() + 1.0;
    e.join_worker_at(s, t).unwrap();
    assert!(e.join_worker_at(s, t + 1.0).is_err(), "already scheduled");
    // `add_worker` schedules its join itself.
    let legacy = e.add_worker(0, t + 5.0).unwrap();
    assert!(e.join_worker_at(legacy, t).is_err());
    e.kill_worker(0, legacy).unwrap();

    for i in 0..4 {
        e.submit(Request::new(format!("q{i}"), 0, t + i as f64 * 0.01, 64, 4));
    }
    let outcomes = run(&mut e);
    let joined: Vec<(f64, WorkerEvent)> = outcomes
        .iter()
        .filter_map(|o| o.worker_event.map(|w| (o.time, w)))
        .filter(|(_, w)| matches!(w, WorkerEvent::Joined { .. }))
        .collect();
    assert_eq!(
        joined,
        vec![(t, WorkerEvent::Joined { pool: 0, worker: s })]
    );
    assert_eq!(e.worker_state(s), Some(WorkerState::Active));
    let done = completions(&outcomes);
    assert_eq!(done.len(), 4);
    assert!(done.iter().any(|d| d.worker == Some(s.0)), "{done:?}");
}

#[test]
fn p3_killing_a_starting_worker_is_clean() {
    let mut e = aggregated(1, 1, 16);
    let s = e.add_worker_at(0, Placement::FreshNode, None).unwrap();
    e.kill_worker(0, s).unwrap();
    assert_eq!(e.worker_state(s), None);
    let out = e.step().unwrap();
    assert_eq!(out.kind, StepKind::WorkerRemoved);
    assert_eq!(
        out.worker_event,
        Some(WorkerEvent::Removed {
            pool: 0,
            worker: s,
            killed: true,
            preemptions: 0
        })
    );
    assert!(out.failed.is_empty());
    assert!(e.is_idle());
    assert_eq!(e.current_time(), 0.0);
    assert!(e.join_worker_at(s, 1.0).is_err());
    // The pool carries on with the worker it had.
    e.submit(Request::new("a".into(), 0, 0.0, 64, 4));
    let done = completions(&run(&mut e));
    assert_eq!(done.len(), 1);
    assert_eq!(done[0].worker, Some(0));
}

// ----------------------------------------------------------------------
// Patch 5: take_unstarted

fn queue_ids(e: &Engine, pool: PoolId, slot: usize) -> (Vec<String>, Vec<String>) {
    let s = &e.topology.pools[pool].worker(slot).scheduler;
    (ids(s.running()), ids(s.waiting()))
}

#[test]
fn p5_unstarted_requests_move_and_finish_exactly_once() {
    let mut e = aggregated(2, 1, 2);
    for i in 0..12 {
        e.submit(Request::new(format!("r{i:02}"), 0, 0.0, 200, 20));
    }
    // Run until worker 1 has run a pass and still has a queue.
    loop {
        let out = e.step().unwrap();
        if out.iteration.as_ref().is_some_and(|it| it.worker == 1) {
            break;
        }
    }
    let (running, waiting) = queue_ids(&e, 0, 1);
    assert_eq!(running.len(), 2);
    assert_eq!(waiting.len(), 4);
    e.drain_worker(0, WorkerId(1)).unwrap();
    let taken = e.take_unstarted(0, WorkerId(1)).unwrap();
    assert_eq!(ids(&taken), waiting);
    for r in &taken {
        assert_eq!(r.worker, None);
        assert_eq!(r.num_computed_tokens, 0);
        assert_eq!(r.num_output_tokens, 0);
        assert!(r.kv_blocks.is_empty());
    }
    let (still_running, still_waiting) = queue_ids(&e, 0, 1);
    assert_eq!(still_running, running, "started requests are untouched");
    assert!(still_waiting.is_empty());
    assert!(e.take_unstarted(0, WorkerId(1)).unwrap().is_empty());
    assert!(e.take_unstarted(1, WorkerId(1)).is_err(), "no pool 1");

    for r in taken {
        e.submit(r);
    }
    let outcomes = run(&mut e);
    let done = completions(&outcomes);
    assert_eq!(done.len(), 12, "each exactly once");
    let by_id: HashMap<&str, &RequestTiming> =
        done.iter().map(|t| (t.request_id.as_str(), t)).collect();
    assert_eq!(by_id.len(), 12);
    for t in &done {
        assert_eq!(t.num_output_tokens, 20);
        if waiting.contains(&t.request_id) {
            assert_eq!(t.worker, Some(0));
        }
        if running.contains(&t.request_id) {
            assert_eq!(t.worker, Some(1));
        }
    }
    // Drained of what it had started, worker 1 retires.
    assert!(outcomes.iter().any(|o| o.worker_event
        == Some(WorkerEvent::Removed {
            pool: 0,
            worker: WorkerId(1),
            killed: false,
            preemptions: 0
        })));
}

#[test]
fn p5_disaggregated_takes_only_from_the_prefill_side() {
    let mut e = disagg(2, 1, 5e8, 2);
    let decode = e.decode_pool().unwrap();
    for i in 0..10 {
        e.submit(Request::new(format!("r{i}"), 0, 0.0, 512, 6));
    }
    while e.handoffs_in_flight() < 2 {
        e.step().unwrap();
    }
    let in_flight = e.handoffs_in_flight();
    let (_, waiting) = queue_ids(&e, 0, 1);
    assert!(!waiting.is_empty());
    // Nothing on a decode worker is unstarted.
    assert!(e.take_unstarted(decode, WorkerId(2)).unwrap().is_empty());
    e.drain_worker(0, WorkerId(1)).unwrap();
    let taken = e.take_unstarted(0, WorkerId(1)).unwrap();
    assert_eq!(ids(&taken), waiting);
    assert_eq!(e.handoffs_in_flight(), in_flight, "hand-offs untouched");
    for r in taken {
        e.submit(r);
    }
    let outcomes = run(&mut e);
    assert!(outcomes.iter().all(|o| o.failed.is_empty()));
    let done = completions(&outcomes);
    assert_eq!(done.len(), 10, "each exactly once");
    assert!(done.iter().all(|t| t.num_output_tokens == 6));
    assert_eq!(e.kv_cache_util(), 0.0);
}

// ----------------------------------------------------------------------
// Patch 2: external step pricer

/// Prices every pass at a fixed time and records the rank batches it saw.
#[derive(Debug)]
struct MockPricer {
    seconds: f64,
    seen: std::sync::Mutex<Vec<Vec<crate::compute::RankBatch>>>,
}

impl MockPricer {
    fn new(seconds: f64) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            seconds,
            seen: Default::default(),
        })
    }
}

impl crate::compute::StepPricer for MockPricer {
    fn step_time_s(&self, ranks: &[crate::compute::RankBatch]) -> Result<f64, String> {
        self.seen.lock().unwrap().push(ranks.to_vec());
        Ok(self.seconds)
    }
}

fn priced_cluster(pricer: Option<std::sync::Arc<MockPricer>>, num_workers: u32) -> ClusterSpec {
    let mut c = cluster(num_workers, 8);
    c.pricer = pricer.map(|p| p as std::sync::Arc<dyn crate::compute::StepPricer>);
    c
}

fn priced(pricer: Option<std::sync::Arc<MockPricer>>, num_workers: u32) -> Engine {
    Engine::new(
        Topology::aggregated(priced_cluster(pricer, num_workers), model(), scheduler(16))
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    )
}

fn iterations(outcomes: &[StepOutcome]) -> Vec<&IterationInfo> {
    outcomes
        .iter()
        .filter_map(|o| o.iteration.as_ref())
        .collect()
}

/// Every pass takes the pricer's time, also under a `time_correction`
/// (a pricer is a calibrated model), and the rank batches carry new prompt
/// tokens, then one decode row at the context including the current token.
#[test]
fn p2_pricer_time_is_the_step_time() {
    let pricer = MockPricer::new(0.25);
    let mut e = priced(Some(pricer.clone()), 1);
    e.set_time_correction(3.0, 1.0);
    e.submit(Request::new("a".into(), 0, 0.0, 512, 4));
    let outcomes = run(&mut e);
    let iters = iterations(&outcomes);
    assert_eq!(iters.len(), 4, "one prefill pass + three decodes");
    for it in &iters {
        assert_eq!(it.iteration_time, 0.25);
    }
    let done = completions(&outcomes);
    assert_eq!(done[0].first_token_time, 0.25);
    assert_eq!(done[0].completion_time, 1.0);
    let seen = pricer.seen.lock().unwrap();
    assert!(
        seen.iter().all(|ranks| ranks.len() == 1),
        "TP attention: one rank"
    );
    assert_eq!(
        seen[0][0],
        crate::compute::RankBatch {
            num_prefill_requests: 1,
            sum_prefill_tokens: 512,
            sum_prefill_kv_tokens: 0,
            ..Default::default()
        }
    );
    // After the prefill the request holds 512 positions and its first
    // token; the first decode consumes that token at context 513.
    let contexts: Vec<Vec<u32>> = seen[1..]
        .iter()
        .map(|r| r[0].decode_contexts.clone())
        .collect();
    assert_eq!(contexts, vec![vec![513], vec![514], vec![515]]);
    assert!(seen[1..]
        .iter()
        .all(|r| r[0].num_decode_requests == 1 && r[0].num_prefill_requests == 0));
}

/// Without a pricer the roofline prices steps exactly as before.
#[test]
fn p2_roofline_is_untouched_without_a_pricer() {
    let mut e = priced(None, 1);
    e.submit(Request::new("a".into(), 0, 0.0, 512, 2));
    let outcomes = run(&mut e);
    let iters = iterations(&outcomes);
    let ce = cluster(1, 8).compute_engine(model());
    assert!(!ce.prices_linearly() && ce.pricer().is_none());
    let fresh = Request::new("a".into(), 0, 0.0, 512, 2);
    let expected = ce.calculate_iteration_time(&[&fresh], &[512]);
    assert_eq!(iters[0].iteration_time, expected);
    assert!(priced_cluster(Some(MockPricer::new(1.0)), 1)
        .compute_engine(model())
        .prices_linearly());
}

/// A cache hit and earlier chunks are prefix KV, not new prefill tokens.
#[test]
fn p2_prefix_hits_and_chunks_are_prefill_kv() {
    let pricer = MockPricer::new(0.01);
    let mut sched = scheduler(16);
    sched.enable_chunked_prefill = true;
    sched.max_num_batched_tokens = 256;
    sched.long_prefill_token_threshold = 256;
    let mut e = Engine::new(
        Topology::aggregated(priced_cluster(Some(pricer.clone()), 1), model(), sched)
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    );
    // 640 tokens = 40 blocks of 16: chunks of 256, 256, 128.
    let mut a = Request::new("a".into(), 0, 0.0, 640, 1);
    a.prompt_block_hashes = (0..40).collect();
    e.submit(a);
    run(&mut e);
    let chunks: Vec<(u32, u32)> = pricer
        .seen
        .lock()
        .unwrap()
        .iter()
        .map(|r| (r[0].sum_prefill_tokens, r[0].sum_prefill_kv_tokens))
        .collect();
    assert_eq!(chunks, vec![(256, 0), (256, 256), (128, 512)]);
    // The same prompt again, after the first finished: its prefix is
    // resident, so the pass computes only what is not cached.
    pricer.seen.lock().unwrap().clear();
    let mut b = Request::new("b".into(), 0, e.current_time(), 640, 1);
    b.prompt_block_hashes = (0..40).collect();
    e.submit(b);
    let done = completions(&run(&mut e));
    let cached = done[0].num_cached_tokens;
    assert!(cached > 0 && cached < 640, "{cached}");
    let seen = pricer.seen.lock().unwrap();
    assert_eq!(seen[0][0].sum_prefill_kv_tokens, cached);
    assert_eq!(seen[0][0].sum_prefill_tokens, 640 - cached);
}

/// Workers added mid-run share the pool's pricer.
#[test]
fn p2_added_workers_use_the_pricer() {
    let pricer = MockPricer::new(0.5);
    let mut e = priced(Some(pricer.clone()), 1);
    let pool = e.entry_pool();
    let w = e
        .add_worker_at(pool, Placement::FreshNode, Some(0.0))
        .unwrap();
    e.drain_worker(pool, WorkerId(0)).unwrap();
    e.submit(Request::new("a".into(), 0, 0.0, 64, 2));
    let outcomes = run(&mut e);
    let iters = iterations(&outcomes);
    assert_eq!(iters.len(), 2);
    assert!(iters
        .iter()
        .all(|i| i.worker_id == w && i.iteration_time == 0.5));
}

/// A measured speculative table and a pricer cannot both price steps.
#[test]
fn p2_rejects_measured_cost() {
    use crate::config::{AcceptanceModel, GammaPolicy, MeasuredCostConfig, SpeculativeConfig};
    let mut e = priced(Some(MockPricer::new(0.1)), 1);
    let spec = SpeculativeConfig {
        gamma: 2,
        acceptance: AcceptanceModel::Constant { alpha: 0.5 },
        policy: GammaPolicy::GoodputBudget,
        measured_cost: Some(MeasuredCostConfig {
            path: "unused.csv".into(),
            ref_seq_len: None,
        }),
        switch: Default::default(),
        drafter: None,
    };
    let err = e.enable_speculative(spec, 1).unwrap_err();
    assert!(err.contains("mutually exclusive"), "{err}");
}

// ----------------------------------------------------------------------
// Patch 2b: per-rank batches for DP-attention replicas

/// A rank-aware pricer: each rank costs `base + per_prefill_token × new
/// prompt tokens + per_decode_row × decode rows` (an idle rank nothing),
/// and the lockstep pass the slowest rank, as AISim prices an attention-DP
/// group.
#[derive(Debug, Default)]
struct RankPricer {
    seen: std::sync::Mutex<Vec<Vec<crate::compute::RankBatch>>>,
}

impl RankPricer {
    fn rank_s(r: &crate::compute::RankBatch) -> f64 {
        if r.is_empty() {
            return 0.0;
        }
        0.01 + 1e-5 * r.sum_prefill_tokens as f64 + 1e-3 * r.num_decode_requests as f64
    }
}

impl crate::compute::StepPricer for RankPricer {
    fn step_time_s(&self, ranks: &[crate::compute::RankBatch]) -> Result<f64, String> {
        self.seen.lock().unwrap().push(ranks.to_vec());
        Ok(ranks.iter().map(Self::rank_s).fold(0.0, f64::max))
    }
}

/// A `tp`-rank DP-attention replica priced by `pricer`.
fn dp_priced(pricer: std::sync::Arc<dyn crate::compute::StepPricer>, tp: u32) -> Engine {
    let mut c = cluster(1, 8);
    c.parallel = ParallelConfig {
        tp,
        ep: 1,
        dp_attention: true,
    };
    c.pricer = Some(pricer);
    c.validate().unwrap();
    Engine::new(
        Topology::aggregated(c, model(), scheduler(16))
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    )
}

/// Each rank's batch holds only the requests that rank scheduled; every
/// rank gets an entry, idle ones empty, in one call per lockstep pass, and
/// the pass takes the pricer's time (its max over ranks), with no
/// roofline attention skew on top.
#[test]
fn p2b_dp_attention_prices_each_rank_from_its_own_batch() {
    let pricer = std::sync::Arc::new(RankPricer::default());
    let mut e = dp_priced(pricer.clone(), 2);
    // Round-robin over the ranks: a and c on rank 0, b on rank 1.
    e.submit(Request::new("a".into(), 0, 0.0, 512, 3));
    e.submit(Request::new("b".into(), 0, 0.0, 128, 3));
    e.submit(Request::new("c".into(), 0, 0.0, 256, 3));
    let outcomes = run(&mut e);
    let iters = iterations(&outcomes);
    let seen = pricer.seen.lock().unwrap();
    assert!(seen.iter().all(|ranks| ranks.len() == 2), "one entry per rank");
    // The first pass prefills every prompt on its own rank.
    assert_eq!(
        (seen[0][0].num_prefill_requests, seen[0][0].sum_prefill_tokens),
        (2, 512 + 256)
    );
    assert_eq!(
        (seen[0][1].num_prefill_requests, seen[0][1].sum_prefill_tokens),
        (1, 128)
    );
    // Then the decodes: two rows on rank 0, one on rank 1.
    assert_eq!(seen[1][0].decode_contexts, vec![513, 257]);
    assert_eq!(seen[1][1].decode_contexts, vec![129]);
    // The pass is the pricer's answer: the slowest rank, nothing added.
    assert_eq!(iters.len(), seen.len());
    for (it, ranks) in iters.iter().zip(seen.iter()) {
        let expected = ranks.iter().map(RankPricer::rank_s).fold(0.0, f64::max);
        assert_eq!(it.iteration_time, expected);
    }
    assert_eq!(iters[0].iteration_time, 0.01 + 1e-5 * 768.0);
    assert_eq!(completions(&outcomes).len(), 3);
    drop(seen);

    // One request: rank 1 idles, and is still priced as a rank.
    let pricer = std::sync::Arc::new(RankPricer::default());
    let mut e = dp_priced(pricer.clone(), 4);
    e.submit(Request::new("a".into(), 0, 0.0, 64, 2));
    run(&mut e);
    let seen = pricer.seen.lock().unwrap();
    assert!(!seen.is_empty());
    for ranks in seen.iter() {
        assert_eq!(ranks.len(), 4);
        assert!(!ranks[0].is_empty());
        assert!(ranks[1..].iter().all(|r| r.is_empty()));
    }
}

/// Under speculation the pricer's time stands: no drafter overhead and no
/// lockstep attention skew (`prices_linearly`), and the draft planner's
/// verify costs are priced per rank too.
#[test]
fn p2b_dp_attention_speculative_steps_take_the_pricer_time() {
    use crate::config::{AcceptanceModel, GammaPolicy, SpeculativeConfig};
    let pricer = MockPricer::new(0.125);
    let mut e = dp_priced(pricer.clone(), 2);
    e.enable_speculative(
        SpeculativeConfig {
            gamma: 3,
            acceptance: AcceptanceModel::Constant { alpha: 0.6 },
            // SPOTLAB: patch 16 (spec): fixed width only under a pricer.
            policy: GammaPolicy::Fixed,
            measured_cost: None,
            switch: Default::default(),
            drafter: None,
        },
        7,
    )
    .unwrap();
    for (i, prompt) in [300u32, 900, 40].iter().enumerate() {
        e.submit(Request::new(format!("r{i}"), 0, 0.0, *prompt, 24));
    }
    let outcomes = run(&mut e);
    let iters = iterations(&outcomes);
    assert!(iters.len() > 2);
    assert!(iters.iter().all(|it| it.iteration_time == 0.125));
    let seen = pricer.seen.lock().unwrap();
    assert!(seen.iter().all(|ranks| ranks.len() == 2));
    // Some pass verified drafts: decode rows beyond one per request.
    assert!(seen.iter().flatten().any(|r| {
        r.num_decode_requests as usize > r.decode_contexts.len()
    }));
}

// ----------------------------------------------------------------------
// Patch 11: committed tokens

/// Every committed report, grouped by request, in report order.
fn committed(outcomes: &[StepOutcome]) -> HashMap<String, Vec<CommittedTokens>> {
    let mut by: HashMap<String, Vec<CommittedTokens>> = HashMap::new();
    for o in outcomes {
        for c in &o.committed {
            assert!(c.t_end <= o.time + 1e-12, "reported once the pass is over");
            by.entry(c.request_id.to_string()).or_default().push(c.clone());
        }
    }
    by
}

fn sum(cs: &[CommittedTokens]) -> u32 {
    cs.iter().map(|c| c.tokens).sum()
}

/// Committed tokens add up to each request's output; the first commits at
/// its first-token time, the last at completion, in time order between.
#[test]
fn p11_committed_tokens_sum_to_the_output_and_bracket_the_request() {
    let mut e = aggregated(1, 1, 16);
    for (i, out) in [1u32, 7, 32].iter().enumerate() {
        e.submit(Request::new(
            format!("r{i}"),
            0,
            i as f64 * 0.003,
            300,
            *out,
        ));
    }
    let outcomes = run(&mut e);
    let by = committed(&outcomes);
    let done = completions(&outcomes);
    assert_eq!(done.len(), 3);
    for t in &done {
        let cs = &by[&t.request_id];
        assert_eq!(sum(cs), t.num_output_tokens, "{}", t.request_id);
        assert_eq!(cs[0].t_end, t.first_token_time);
        assert_eq!(cs.last().unwrap().t_end, t.completion_time);
        assert!(cs.windows(2).all(|w| w[0].t_end < w[1].t_end));
    }
}

/// Under an overlap scheduler the first token reaches the client a pass
/// late; it commits then.
#[test]
fn p11_overlap_first_token_commits_when_the_client_sees_it() {
    let mut sched = scheduler(16);
    sched.overlap_schedule = true;
    let mut e = Engine::new(
        Topology::aggregated(cluster(1, 1), model(), sched)
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    );
    e.submit(Request::new("a".into(), 0, 0.0, 300, 8));
    e.submit(Request::new("b".into(), 0, 0.001, 300, 8));
    let outcomes = run(&mut e);
    let by = committed(&outcomes);
    for t in completions(&outcomes) {
        let cs = &by[&t.request_id];
        assert_eq!(sum(cs), 8);
        assert_eq!(
            cs.iter().map(|c| c.t_end).fold(f64::INFINITY, f64::min),
            t.first_token_time
        );
    }
}

/// A kill rolls back the pass in flight: its tokens never commit. What
/// committed before is what the failed request carries, and after the
/// resubmission the request's commits still add up to its target.
#[test]
fn p11_a_rolled_back_pass_commits_nothing() {
    let fresh = || {
        let mut e = aggregated(2, 1, 16);
        e.submit(Request::new("a".into(), 0, 0.0, 512, 32));
        e
    };
    let mut base = fresh();
    let done = completions(&run(&mut base));
    let (first, end) = (done[0].first_token_time, done[0].completion_time);
    let victim = WorkerId(done[0].worker.unwrap());

    let mut e = fresh();
    let kill_at = first + (end - first) / 2.0;
    let mut before = Vec::new();
    while e.next_event_time().unwrap() < kill_at {
        before.push(e.step().unwrap());
    }
    // The pass now running on the victim, which the kill interrupts. (Moved, conv-pipe: an
    // iteration is reported at its retirement now, so the running pass is the next event.)
    assert!(e.has_batches_in_flight());
    let doomed = e.next_event_time().unwrap();
    assert!(doomed > e.current_time());
    e.kill_worker(0, victim).unwrap();
    let out = e.step().unwrap();
    let failed = out.failed[0].request.clone();
    before.push(out);
    let by = committed(&before);
    assert_eq!(sum(&by["a"]), failed.num_output_tokens);
    assert!(by["a"].iter().all(|c| c.t_end <= e.current_time()));

    e.submit(failed);
    let after = run(&mut e);
    let by_after = committed(&after);
    assert!(by_after["a"].iter().all(|c| c.t_end != doomed));
    assert_eq!(sum(&by["a"]) + sum(&by_after["a"]), 32);
    assert_eq!(completions(&after)[0].num_output_tokens, 32);
}

/// Under P/D the first token commits with the completed hand-off, not
/// with the prefill pass; a prefill killed mid hand-off commits nothing.
#[test]
fn p11_first_token_commits_with_the_handoff() {
    let mut e = disagg(1, 1, 1e9, 16);
    e.set_handoff_connector(HandoffConnector::FirstTokenWithKv);
    e.submit(Request::new("a".into(), 0, 0.0, 512, 16));
    let outcomes = run(&mut e);
    let done = completions(&outcomes);
    let cs = &committed(&outcomes)["a"];
    assert_eq!(cs[0].tokens, 1);
    assert_eq!(cs[0].t_end, done[0].handoff_done_time);
    assert_eq!(cs[0].t_end, done[0].first_token_time);
    assert!(cs[0].t_end > done[0].prefill_done_time);
    assert_eq!(sum(cs), 16);

    let mut e = disagg(1, 1, 5e8, 16);
    e.submit(Request::new("a".into(), 0, 0.0, 512, 16));
    let mut outcomes = Vec::new();
    while e.handoffs_in_flight() == 0 {
        outcomes.push(e.step().unwrap());
    }
    let src = e.handoff_source["a"];
    e.kill_worker(e.entry_pool(), WorkerId(src as u32)).unwrap();
    outcomes.push(e.step().unwrap());
    assert!(committed(&outcomes).is_empty());
}

// ----------------------------------------------------------------------
// Patch 10: cancel_request

/// KV blocks held (referenced or reserved) across every live worker.
fn kv_in_use(e: &Engine) -> usize {
    e.topology
        .pools
        .iter()
        .flat_map(|p| p.slots.iter().flatten())
        .map(|w| {
            let kv = w.scheduler.kv_cache_manager();
            kv.total_blocks() - kv.num_free_blocks()
        })
        .sum()
}

fn cancelled(outcomes: &[StepOutcome]) -> Vec<String> {
    outcomes.iter().flat_map(|o| o.cancelled.clone()).collect()
}

fn held(e: &Engine, id: &str) -> Option<Held> {
    e.topology
        .pools
        .iter()
        .flat_map(|p| p.slots.iter().flatten())
        .find_map(|w| w.scheduler.locate(id))
}

/// Step until `cond` holds (bounded).
fn step_until(e: &mut Engine, out: &mut Vec<StepOutcome>, cond: impl Fn(&Engine) -> bool) {
    for _ in 0..10_000 {
        if cond(e) {
            return;
        }
        out.push(e.step().unwrap());
    }
    panic!("condition never held");
}

/// A pending arrival, a waiting and a refused request go at once; unknown,
/// repeated and completed ids are errors that change nothing.
#[test]
fn p10_cancel_an_arrival_a_waiting_and_a_refused_request() {
    let mut e = aggregated(1, 1, 1);
    e.submit(Request::new("a".into(), 0, 0.0, 256, 16));
    e.submit(Request::new("b".into(), 0, 0.0, 256, 16));
    e.submit(Request::new("c".into(), 0, 5.0, 256, 16));
    // Bigger than the whole KV cache: refused at submission.
    e.submit(Request::new("huge".into(), 0, 0.0, 512 * 16 + 1, 16));
    assert_eq!(
        e.cancel_request("c"),
        Ok(CancelOutcome::Removed(CancelLocation::Arrival))
    );
    let mut out = Vec::new();
    step_until(&mut e, &mut out, |e| {
        held(e, "b") == Some(Held::Waiting) && held(e, "huge").is_some()
    });
    assert_eq!(
        e.cancel_request("b"),
        Ok(CancelOutcome::Removed(CancelLocation::Waiting))
    );
    assert_eq!(
        e.cancel_request("huge"),
        Ok(CancelOutcome::Removed(CancelLocation::Refused))
    );
    assert!(e.cancel_request("b").is_err());
    assert!(e.cancel_request("nope").is_err());
    out.extend(run(&mut e));
    let done = completions(&out);
    assert_eq!(ids_of(&done), vec!["a"]);
    assert_eq!(cancelled(&out), vec!["c", "b", "huge"]);
    assert!(e.cancel_request("a").is_err(), "completed");
    assert_eq!(kv_in_use(&e), 0);
}

fn ids_of(done: &[RequestTiming]) -> Vec<&str> {
    done.iter().map(|t| t.request_id.as_str()).collect()
}

/// A running request is removed now (convergence §2(b), vLLM free-now; moved from "at the next
/// pass boundary"): the pass in flight commits nothing for it, it never completes, its KV is freed.
#[test]
fn p10_cancel_a_running_request_now() {
    let mut e = aggregated(1, 1, 16);
    e.submit(Request::new("a".into(), 0, 0.0, 512, 32));
    e.submit(Request::new("b".into(), 0, 0.0, 512, 32));
    let mut out = Vec::new();
    while committed(&out).get("a").map_or(0, |c| sum(c)) < 3 {
        out.push(e.step().unwrap());
    }
    assert_eq!(held(&e, "a"), Some(Held::Running));
    assert_eq!(
        e.cancel_request("a"),
        Ok(CancelOutcome::Removed(CancelLocation::Running))
    );
    assert!(e.cancel_request("a").is_err(), "already cancelled");
    let rest = run(&mut e);
    assert!(!committed(&rest).contains_key("a"), "no further token");
    assert_eq!(cancelled(&rest), vec!["a"]);
    let done = completions(&rest);
    assert_eq!(ids_of(&done), vec!["b"]);
    assert_eq!(done[0].num_output_tokens, 32);
    assert_eq!(kv_in_use(&e), 0);
}

/// A kill before the boundary completes the cancellation: not failed.
#[test]
fn p10_a_kill_completes_a_deferred_cancellation() {
    let mut e = aggregated(1, 1, 16);
    e.submit(Request::new("a".into(), 0, 0.0, 512, 32));
    let mut out = Vec::new();
    step_until(&mut e, &mut out, |e| held(e, "a") == Some(Held::Running));
    out.push(e.step().unwrap());
    assert!(e.cancel_request("a").is_ok());
    e.kill_worker(0, WorkerId(0)).unwrap();
    let rest = run(&mut e);
    assert!(rest.iter().all(|o| o.failed.is_empty()));
    assert_eq!(cancelled(&rest), vec!["a"]);
    assert!(e.cancel_request("a").is_err());
}

/// On the link: the transfer is cancelled and both ends let go. With the
/// prefill pass still running: the request is dropped now (convergence
/// §2(b): cancel is free-now at every P), and no hand-off starts.
#[test]
fn p10_cancel_mid_handoff_and_with_the_handoff_queued() {
    let mut e = disagg(1, 1, 5e8, 16);
    e.submit(Request::new("a".into(), 0, 0.0, 512, 16));
    let mut out = Vec::new();
    step_until(&mut e, &mut out, |e| e.handoffs_in_flight() > 0);
    assert_eq!(
        e.cancel_request("a"),
        Ok(CancelOutcome::Removed(CancelLocation::Handoff))
    );
    assert_eq!(e.handoffs_in_flight(), 0);
    assert!(e.handoff_source.is_empty());
    out.extend(run(&mut e));
    assert!(completions(&out).is_empty());
    assert_eq!(cancelled(&out), vec!["a"]);
    assert!(committed(&out).is_empty());
    assert_eq!(kv_in_use(&e), 0);

    let mut e = disagg(1, 1, 5e8, 16);
    e.submit(Request::new("a".into(), 0, 0.0, 512, 16));
    let mut out = Vec::new();
    step_until(&mut e, &mut out, |e| e.has_batches_in_flight());
    // Moved expectation (conv-pipe): a running prefill is removed now, not deferred to a
    // queued hand-off (hand-offs start at retirement; the queued state is gone).
    assert_eq!(
        e.cancel_request("a"),
        Ok(CancelOutcome::Removed(CancelLocation::Running))
    );
    out.extend(run(&mut e));
    assert!(completions(&out).is_empty());
    assert_eq!(cancelled(&out), vec!["a"]);
    assert_eq!(e.handoff_stats().transfers, 0);
    assert!(e.handoff_source.is_empty() && e.parked.is_empty());
    assert_eq!(kv_in_use(&e), 0);
}

/// Parked on a promotion from a slow host tier: it leaves once the
/// promotion lands, before it runs.
#[test]
fn p10_cancel_a_request_parked_on_a_promotion() {
    const MEM: &str = r#"
[[stores]]
name = "host"
per = "node"
capacity = 1e12
[[links]]
name = "pcie"
from = "gpu"
to = "host"
bandwidth = 1e8
"#;
    let mut c = cluster(2, 2);
    c.hardware.memory = Some(toml::from_str(MEM).unwrap());
    c.memory = toml::from_str("tiers = [\"host\"]").unwrap();
    let mut sched = scheduler(16);
    sched.kv_cache_capacity = 8 * model().kv_storage_bytes(16);
    let mut e = Engine::new(
        Topology::aggregated(c, model(), sched)
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    );
    let req = |id: &str, t: f64, hashes: Vec<u64>| {
        let mut r = Request::new(id.into(), 0, t, hashes.len() as u32 * 16, 2);
        r.prompt_block_hashes = hashes;
        r
    };
    e.submit(req("a", 0.0, (1..=4).collect())); // worker 0
    e.submit(req("x", 0.5, (100..=103).collect())); // worker 1
    e.submit(req("c", 1.0, (200..=206).collect())); // worker 0: demotes a
    e.submit(req("b", 2.0, (1..=5).collect())); // worker 1: promotes a's prefix
    let mut out = Vec::new();
    step_until(&mut e, &mut out, |e| held(e, "b") == Some(Held::Promoting));
    assert_eq!(
        e.cancel_request("b"),
        Ok(CancelOutcome::Deferred(CancelLocation::Promoting))
    );
    out.extend(run(&mut e));
    assert_eq!(ids_of(&completions(&out)), vec!["a", "c", "x"]);
    assert_eq!(cancelled(&out), vec!["b"]);
    assert!(out
        .iter()
        .filter_map(|o| o.iteration.as_ref())
        .all(|i| i.progress.iter().all(|p| &*p.request_id != "b")));
    assert_eq!(kv_in_use(&e), 0);
}

// ----------------------------------------------------------------------
// Patch 4: driver flows

/// A node NIC of 10 GB/s each way, with sub-caps ip 3 GB/s and rdma
/// 10 GB/s; IP by default.
const NIC: &str = r#"
[nic]
bandwidth = 10e9
protocols = { ip = 3e9, rdma = 10e9 }
default_protocol = "ip"
"#;

/// An engine of `num_workers` one-GPU workers, `gpus_per_node` a node,
/// each node with the NIC above, and an object store `s3` (IP) of
/// `s3_bw` bytes/s.
fn networked(num_workers: u32, gpus_per_node: u32, s3_bw: f64) -> Engine {
    let mut c = cluster(num_workers, gpus_per_node);
    c.hardware.memory = Some(toml::from_str(NIC).unwrap());
    let e = Engine::new(
        Topology::aggregated(c, model(), scheduler(16))
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    );
    e.memory()
        .lock()
        .unwrap()
        .add_external(ExternalEndpoint {
            name: "s3".into(),
            throughput: s3_bw,
            latency: 0.0,
            protocol: Some("ip".into()),
        })
        .unwrap();
    e
}

fn rate(e: &Engine, id: &str) -> f64 {
    e.memory().lock().unwrap().flow_rate(id).unwrap()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

fn s3() -> Endpoint {
    Endpoint::External("s3".into())
}

/// Step until the engine has no event left, collecting flow completions
/// with their times.
fn flow_done(e: &mut Engine) -> Vec<(String, f64)> {
    let mut done = Vec::new();
    while e.next_event_time().is_some() {
        let o = e.step().unwrap();
        done.extend(o.flow_completions.into_iter().map(|id| (id, o.time)));
    }
    done
}

#[test]
fn p4_loads_through_a_reserved_nic_before_worker_placement() {
    let mut e = networked(1, 1, 1e12);
    let pool = e.entry_pool();
    let reserved = e.reserve_node(pool).unwrap();
    assert_eq!(reserved, 1);
    assert_eq!(e.pool_members(pool).len(), 1);

    e.submit_flow("wl:nic", s3(), Endpoint::Node(reserved), 3_000_000_000, None)
        .unwrap();
    assert_eq!(flow_done(&mut e), vec![("wl:nic".into(), 1.0)]);

    let fresh = e.add_worker_at(pool, Placement::FreshNode, None).unwrap();
    assert_eq!(node(&e, fresh), 2);
    let attached = e.add_worker_at(pool, Placement::Node(reserved), None).unwrap();
    assert_eq!(node(&e, attached), reserved);
    let g = e.memory().lock().unwrap();
    let direct = g.path(&s3(), &Endpoint::Node(reserved)).unwrap();
    let via_worker = g.path(&s3(), &Endpoint::Gpu(attached.0 as usize)).unwrap();
    assert_eq!(direct.edges, via_worker.edges);
    assert_eq!(direct.latency, via_worker.latency);
}

/// Two weight loads into GPUs of one node share its NIC's IP sub-cap: each
/// gets half. Both complete, reported by the step at their time, though
/// the engine is otherwise idle.
#[test]
fn p4_two_weight_loads_sharing_a_node_nic_halve() {
    let mut e = networked(2, 2, 1e12);
    assert_eq!(node(&e, WorkerId(0)), node(&e, WorkerId(1)));
    e.submit_flow("wl:0", s3(), Endpoint::Gpu(0), 3_000_000_000, None)
        .unwrap();
    assert!(close(rate(&e, "wl:0"), 3e9));
    assert!(close(e.next_event_time().unwrap(), 1.0));
    e.submit_flow("wl:1", s3(), Endpoint::Gpu(1), 3_000_000_000, None)
        .unwrap();
    assert!(close(rate(&e, "wl:0"), 1.5e9));
    assert!(close(rate(&e, "wl:1"), 1.5e9));
    assert!(close(e.next_event_time().unwrap(), 2.0));
    let done = flow_done(&mut e);
    assert_eq!(done.len(), 2);
    assert_eq!(done[0].0, "wl:0");
    assert_eq!(done[1].0, "wl:1");
    assert!(done.iter().all(|(_, t)| close(*t, 2.0)));
    assert!(e.is_idle());
    // On different nodes they would not contend.
    let mut e = networked(2, 1, 1e12);
    e.submit_flow("wl:0", s3(), Endpoint::Gpu(0), 1, None)
        .unwrap();
    e.submit_flow("wl:1", s3(), Endpoint::Gpu(1), 1, None)
        .unwrap();
    assert!(close(rate(&e, "wl:0"), 3e9) && close(rate(&e, "wl:1"), 3e9));
}

/// Protocols share the NIC total: an IP flow is held to its sub-cap and an
/// RDMA flow takes the rest; together they use exactly the total.
#[test]
fn p4_nic_total_and_protocol_sub_caps_conserve_capacity() {
    let mut e = networked(1, 1, 1e12);
    let path = e
        .memory()
        .lock()
        .unwrap()
        .path_via(&Endpoint::Gpu(0), &Endpoint::Network, Some("rdma"))
        .unwrap();
    let nic = e.memory().lock().unwrap().nic(0).unwrap().clone();
    assert_eq!(path.edges, vec![nic.tx.protocols["rdma"], nic.tx.total]);
    e.submit_flow("wl:ip", s3(), Endpoint::Gpu(0), 1_000_000_000, None)
        .unwrap();
    e.submit_flow_via(
        "rec:rdma",
        Endpoint::Network,
        Endpoint::Gpu(0),
        1_000_000_000,
        None,
        Some("rdma"),
    )
    .unwrap();
    let (ip, rdma) = (rate(&e, "wl:ip"), rate(&e, "rec:rdma"));
    assert!(close(ip, 3e9), "{ip}");
    assert!(close(rdma, 7e9), "{rdma}");
    assert!(close(ip + rdma, 10e9));
    // Two RDMA flows and the IP flow: max-min within the total.
    e.submit_flow_via(
        "rec:2",
        Endpoint::Network,
        Endpoint::Gpu(0),
        1_000_000_000,
        None,
        Some("rdma"),
    )
    .unwrap();
    let total = rate(&e, "wl:ip") + rate(&e, "rec:rdma") + rate(&e, "rec:2");
    assert!(close(total, 10e9), "{total}");
    assert!(close(rate(&e, "wl:ip"), 3e9));
    // The opposite direction is a separate edge.
    e.submit_flow("rec:out", Endpoint::Gpu(0), s3(), 1, None)
        .unwrap();
    assert!(close(rate(&e, "rec:out"), 3e9));
    // Unknown protocols and endpoints, and duplicate ids, are errors.
    assert!(e
        .submit_flow_via(
            "x",
            Endpoint::Network,
            Endpoint::Gpu(0),
            1,
            None,
            Some("udp")
        )
        .is_err());
    assert!(e
        .submit_flow(
            "x",
            Endpoint::External("gcs".into()),
            Endpoint::Gpu(0),
            1,
            None
        )
        .is_err());
    assert!(e.submit_flow("x", s3(), Endpoint::Gpu(7), 1, None).is_err());
    assert!(e
        .submit_flow("wl:ip", s3(), Endpoint::Gpu(0), 1, None)
        .is_err());
}

/// A scheduled capacity change reallocates: bytes before it moved at the
/// old rate, the rest at the new one.
#[test]
fn p4_set_edge_capacity_reallocates() {
    let mut e = networked(1, 1, 1e12);
    e.submit_flow("wl:0", s3(), Endpoint::Gpu(0), 9_000_000_000, None)
        .unwrap();
    assert!(close(e.next_event_time().unwrap(), 3.0));
    e.advance_to(1.0);
    let ip_rx = e.memory().lock().unwrap().nic(0).unwrap().rx.protocols["ip"];
    e.set_edge_capacity(ip_rx, 6e9).unwrap();
    // 3 GB moved by t = 1; 6 GB left at 6 GB/s.
    assert!(close(e.next_event_time().unwrap(), 2.0));
    assert!(close(rate(&e, "wl:0"), 6e9));
    let done = flow_done(&mut e);
    assert_eq!(done.len(), 1);
    assert!(close(done[0].1, 2.0));
    assert!(e.set_edge_capacity(usize::MAX, 1.0).is_err());
}

/// Cancelling a flow gives its share back; it is never reported.
#[test]
fn p4_cancel_flow_reallocates() {
    let mut e = networked(2, 2, 1e12);
    e.submit_flow("wl:a", s3(), Endpoint::Gpu(0), 3_000_000_000, None)
        .unwrap();
    e.submit_flow("wl:b", s3(), Endpoint::Gpu(1), 3_000_000_000, None)
        .unwrap();
    e.advance_to(1.0);
    e.cancel_flow("wl:a").unwrap();
    assert!(e.cancel_flow("wl:a").is_err());
    assert!(e.cancel_flow("wl:none").is_err());
    assert!(close(rate(&e, "wl:b"), 3e9));
    // 1.5 GB moved by t = 1, 1.5 GB left at 3 GB/s.
    assert!(close(e.next_event_time().unwrap(), 1.5));
    let done = flow_done(&mut e);
    assert_eq!(done.len(), 1);
    assert_eq!(done[0].0, "wl:b");
    assert!(close(done[0].1, 1.5));
    // A completed flow can be neither cancelled nor resubmitted twice at
    // once, but its id is free again.
    assert!(e.cancel_flow("wl:b").is_err());
    e.submit_flow("wl:b", s3(), Endpoint::Gpu(1), 1, None)
        .unwrap();
}

/// The object store's throughput bounds every flow out of it together; a
/// per-flow cap bounds one.
#[test]
fn p4_external_endpoint_throughput_caps_its_flows() {
    let mut e = networked(2, 1, 2e9);
    e.submit_flow("wl:0", s3(), Endpoint::Gpu(0), 1, None)
        .unwrap();
    assert!(close(rate(&e, "wl:0"), 2e9), "store-bound below the NIC");
    e.submit_flow("wl:1", s3(), Endpoint::Gpu(1), 1, None)
        .unwrap();
    assert!(close(rate(&e, "wl:0"), 1e9) && close(rate(&e, "wl:1"), 1e9));
    e.submit_flow("wl:2", s3(), Endpoint::Gpu(1), 1, Some(0.2e9))
        .unwrap();
    assert!(close(rate(&e, "wl:2"), 0.2e9));
    assert!(close(rate(&e, "wl:0"), 0.9e9) && close(rate(&e, "wl:1"), 0.9e9));
    let est = e
        .memory()
        .lock()
        .unwrap()
        .estimate_flow(&s3(), &Endpoint::Gpu(0), 1_000_000_000, None)
        .unwrap();
    // SPOTLAB: patch 7. The estimate runs the allocator with the new flow
    // added: wl:2 stays at its 0.2e9 cap and the other three share 1.8e9.
    assert!(close(est, 1e9 / (1.8e9 / 3.0)), "{est}");
}

/// Flows share the engine's clock with requests: a weight load running
/// while requests are served completes at its own time, and a flow to a
/// killed worker is the driver's to cancel.
#[test]
fn p4_flows_run_alongside_requests_and_killed_workers() {
    let mut e = networked(2, 1, 1e12);
    e.submit(Request::new("a".into(), 0, 0.0, 256, 8));
    e.submit_flow("wl:1", s3(), Endpoint::Gpu(1), 3_000_000_000, None)
        .unwrap();
    let mut flows = Vec::new();
    let mut done = Vec::new();
    while !e.is_idle() {
        let o = e.step().unwrap();
        flows.extend(o.flow_completions.iter().map(|id| (id.clone(), o.time)));
        done.extend(o.completions);
    }
    assert_eq!(done.len(), 1);
    assert_eq!(flows.len(), 1);
    assert!(close(flows[0].1, 1.0));

    let mut e = networked(2, 1, 1e12);
    let w = e.add_worker_at(0, Placement::FreshNode, None).unwrap();
    e.submit_flow(
        "wl:w",
        s3(),
        Endpoint::Gpu(w.0 as usize),
        1_000_000_000,
        None,
    )
    .unwrap();
    e.kill_worker(0, w).unwrap();
    e.cancel_flow("wl:w").unwrap();
    assert!(flow_done(&mut e).is_empty());
    assert!(e
        .submit_flow("wl:x", s3(), Endpoint::Gpu(w.0 as usize), 1, None)
        .is_err());
}

/// Opt-in: with a NIC hand-off protocol, P/D hand-offs between nodes cross
/// both NICs (sub-cap and total) and the core, sharing them with driver
/// flows; without one (every test above) their route is unchanged.
#[test]
fn p4_handoffs_cross_the_nics_when_the_nic_names_a_protocol() {
    let nic = format!("{NIC}handoff_protocol = \"rdma\"\n");
    let mut c = cluster(1, 1);
    c.hardware.memory = Some(toml::from_str(&nic).unwrap());
    let topo = DisaggTopology {
        prefill: c.clone(),
        decode: c,
        kv_link_bw: Some(1e12),
    };
    let mut e = Engine::new(
        Topology::from_disagg(&topo, model(), scheduler(16))
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    );
    {
        let mut g = e.memory().lock().unwrap();
        let (tx, rx) = (g.nic(0).unwrap().tx.clone(), g.nic(1).unwrap().rx.clone());
        let path = g.handoff_path(0, 1).unwrap();
        assert_eq!(path.edges.len(), 5);
        assert_eq!(&path.edges[..2], &[tx.protocols["rdma"], tx.total]);
        assert_eq!(&path.edges[3..], &[rx.protocols["rdma"], rx.total]);
    }
    e.submit(Request::new("a".into(), 0, 0.0, 512, 8));
    let done = completions(&run(&mut e));
    assert_eq!(done.len(), 1);
    assert_eq!(done[0].num_output_tokens, 8);
}

// ----------------------------------------------------------------------
// Patch 15: hand-off flow records and the NIC hand-off per-flow cap

/// A P/D engine (one prefill, one decode worker, one GPU per node) whose
/// NICs carry `extra` (e.g. a hand-off protocol and cap).
fn disagg_nic(extra: &str) -> Engine {
    let nic = format!("{NIC}{extra}");
    let mut c = cluster(1, 1);
    c.hardware.memory = Some(toml::from_str(&nic).unwrap());
    let topo = DisaggTopology {
        prefill: c.clone(),
        decode: c,
        kv_link_bw: Some(1e12),
    };
    Engine::new(
        Topology::from_disagg(&topo, model(), scheduler(16))
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    )
}

/// `set_worker_deadline` tags hand-offs leaving a noticed worker; under
/// `edf_within_class` the run completes and the deadline is accounted.
#[test]
fn p7_worker_deadline_tags_hand_offs_and_every_mode_runs() {
    for mode in ["max_min", "weighted", "strict_priority", "edf_within_class"] {
        let mut e = disagg_nic("handoff_protocol = \"rdma\"\n");
        e.set_flow_sharing(SharingPolicy {
            mode: SharingMode::parse(mode).unwrap(),
            ..SharingPolicy::default()
        })
        .unwrap();
        e.set_worker_deadline(0, 1e6);
        e.submit(Request::new("a".into(), 0, 0.0, 512, 8));
        e.submit(Request::new("b".into(), 0, 0.0, 256, 8));
        let outcomes = run(&mut e);
        let done = completions(&outcomes);
        assert_eq!(done.len(), 2, "{mode}");
        let s = e.flow_class_stats()[FlowClass::Handoff.idx()].1;
        assert_eq!((s.completed, s.with_deadline, s.deadline_met), (2, 2, 2), "{mode}");
        // Patch 15's hand-off records carry the deadline outcome and slowdown.
        let h = handoffs(&outcomes);
        assert_eq!(h.len(), 2, "{mode}");
        for f in &h {
            assert_eq!((f.deadline_t, f.deadline_met), (Some(1e6), Some(true)), "{f:?}");
            assert!(close(f.slack_at_completion.unwrap(), 1e6 - f.end.unwrap()));
            assert!(f.slowdown.unwrap() >= 1.0 - 1e-9, "{f:?}");
        }
    }
}

/// Driver flows report their class, deadline outcome and slowdown.
#[test]
fn p7_driver_flow_completion_records() {
    let mut e = networked(2, 1, 2e9);
    e.submit_flow("rec:a", s3(), Endpoint::Gpu(0), 1_000_000_000, None)
        .unwrap();
    e.submit_flow("wl:b", s3(), Endpoint::Gpu(1), 1_000_000_000, None)
        .unwrap();
    e.set_flow_deadline("rec:a", 0.75).unwrap();
    assert!(e.set_flow_deadline("nope", 1.0).is_err());
    let done = flow_done(&mut e);
    assert_eq!(done.len(), 2);
    let a = e.take_flow_stat("rec:a").unwrap();
    assert_eq!(a.class, FlowClass::Rec);
    // Two flows share the 2e9 store: 1 s each instead of 0.5 s alone.
    assert!(close(a.slowdown, 2.0), "{a:?}");
    assert_eq!(a.deadline_met, Some(false));
    assert!(close(a.slack_at_completion.unwrap(), -0.25));
    let b = e.take_flow_stat("wl:b").unwrap();
    assert_eq!((b.class, b.deadline_met), (FlowClass::Wl, None));
}

fn handoffs(outcomes: &[StepOutcome]) -> Vec<HandoffFlow> {
    outcomes.iter().flat_map(|o| o.handoffs.iter().cloned()).collect()
}

/// Over the NICs a hand-off runs at the source NIC's per-flow cap; its
/// flow record (start, end, bytes, outcome) is reported when it drains.
#[test]
fn p15_nic_handoff_is_capped_and_recorded() {
    let mut e = disagg_nic("handoff_protocol = \"rdma\"\nhandoff_flow_cap = 1e8\n");
    assert!(e.memory().lock().unwrap().handoff_via_nics(0, 1));
    e.submit(Request::new("a".into(), 0, 0.0, 512, 8));
    let outcomes = run(&mut e);
    let done = completions(&outcomes);
    assert_eq!(done.len(), 1);
    assert_eq!(done[0].num_output_tokens, 8);
    let h = handoffs(&outcomes);
    assert_eq!(h.len(), 1);
    let f = &h[0];
    assert_eq!((f.request_id.as_str(), f.from, f.to), ("a", 0, 1));
    assert!(f.via_nics);
    assert_eq!(f.outcome, Some(HandoffEnd::Delivered));
    assert_eq!(f.bytes, model().kv_storage_bytes(512));
    assert_eq!(f.bytes, e.handoff_stats().bytes);
    let end = f.end.unwrap();
    assert!(close(end - f.start, f.bytes as f64 / 1e8), "{f:?}");
    assert!(close(end, done[0].handoff_done_time));
    assert!(done[0].first_token_time > end, "default NIXL emits first token on decoder");
    assert!(e.handoff_flows_in_flight().is_empty());
}

/// Default behavior: without a NIC hand-off protocol the cap is ignored
/// and the hand-off keeps its template route (records are still made).
#[test]
fn p15_cap_without_handoff_protocol_changes_nothing() {
    let mut capped = disagg_nic("handoff_flow_cap = 1e3\n");
    let mut plain = disagg_nic("");
    for e in [&mut capped, &mut plain] {
        e.submit(Request::new("a".into(), 0, 0.0, 512, 8));
    }
    let (oc, op) = (run(&mut capped), run(&mut plain));
    let (hc, hp) = (handoffs(&oc), handoffs(&op));
    assert_eq!(hc.len(), 1);
    assert!(!hc[0].via_nics);
    assert_eq!(hc, hp);
    assert!(hc[0].end.unwrap() - hc[0].start < 1.0);
    assert_eq!(
        completions(&oc)[0].completion_time,
        completions(&op)[0].completion_time
    );
}

/// The source killed mid-transfer: the flow record ends `SourceKilled`
/// at the kill and the request fails without its first token.
#[test]
fn p15_source_kill_ends_the_handoff_record() {
    let mut e = disagg_nic("handoff_protocol = \"rdma\"\nhandoff_flow_cap = 1e6\n");
    e.submit(Request::new("a".into(), 0, 0.0, 512, 8));
    while e.handoffs_in_flight() == 0 {
        e.step().unwrap();
    }
    let open = e.handoff_flows_in_flight();
    assert_eq!(open.len(), 1);
    assert_eq!((open[0].end, open[0].outcome), (None, None));
    let kill_at = e.current_time();
    e.kill_worker(e.entry_pool(), WorkerId(0)).unwrap();
    let out = e.step().unwrap();
    assert_eq!(out.failed.len(), 1);
    assert_eq!(out.failed[0].request.num_output_tokens, 0);
    assert_eq!(out.handoffs.len(), 1);
    assert_eq!(out.handoffs[0].outcome, Some(HandoffEnd::SourceKilled));
    assert!(close(out.handoffs[0].end.unwrap(), kill_at));
    assert!(e.handoff_flows_in_flight().is_empty());
}

/// Hand-offs between GPUs of one node stay on the node's links even when
/// its NIC names a hand-off protocol.
#[test]
fn p15_same_node_handoff_stays_intra_node() {
    let mut c = cluster(2, 2);
    c.hardware.memory = Some(
        toml::from_str(&format!(
            "{NIC}handoff_protocol = \"rdma\"\nhandoff_flow_cap = 1e3\n\
             [[links]]\nname = \"nvlink\"\nfrom = \"gpu\"\nto = \"switch\"\nbandwidth = 4.5e11\n"
        ))
        .unwrap(),
    );
    let e = Engine::new(
        Topology::aggregated(c, model(), scheduler(16))
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    );
    let mut g = e.memory().lock().unwrap();
    assert_eq!(g.node_of(0), g.node_of(1));
    assert!(!g.handoff_via_nics(0, 1));
    let nic = g.nic(0).unwrap().clone();
    let nic_edges: Vec<_> = [&nic.tx, &nic.rx]
        .iter()
        .flat_map(|s| s.protocols.values().copied().chain([s.total]))
        .collect();
    let path = g.handoff_path(0, 1).unwrap();
    assert!(!path.edges.is_empty());
    assert!(path.edges.iter().all(|x| !nic_edges.contains(x)), "{path:?}");
}

// ----------------------------------------------------------------------
// Patch 12: a resume after preemption samples in its recompute pass

/// Decode growth over a small KV cache preempts a request. Its resume
/// recomputes every known token and samples the next one in that pass (as
/// vLLM): one recompute pass with output, no token produced twice or
/// missed, commits adding up to the output.
#[test]
fn p12_a_resume_samples_the_next_token_in_its_recompute_pass() {
    let mut sched = scheduler(16);
    sched.kv_cache_capacity = 36 * model().kv_storage_bytes(16);
    let mut e = Engine::new(
        Topology::aggregated(cluster(1, 1), model(), sched)
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    );
    e.submit(Request::new("a".into(), 0, 0.0, 256, 128));
    e.submit(Request::new("b".into(), 0, 0.0, 256, 128));
    let outcomes = run(&mut e);
    let done = completions(&outcomes);
    assert_eq!(done.len(), 2);
    let preempted: Vec<&RequestTiming> = done.iter().filter(|t| t.num_preemptions > 0).collect();
    assert!(!preempted.is_empty(), "the cache is too small for both");
    let by = committed(&outcomes);
    for t in &done {
        assert_eq!(t.num_output_tokens, 128);
        assert_eq!(sum(&by[&t.request_id]), 128, "{}", t.request_id);
        let produced: u32 = iterations(&outcomes)
            .iter()
            .flat_map(|i| i.progress.iter())
            .filter(|p| &*p.request_id == t.request_id)
            .map(|p| p.num_output)
            .sum();
        assert_eq!(produced, 128, "no token produced twice");
    }
    // The resume: a prefill pass over prompt + output that yields a token.
    let id = &preempted[0].request_id;
    let resumes: Vec<&RequestProgress> = iterations(&outcomes)
        .into_iter()
        .flat_map(|i| i.progress.iter())
        .filter(|p| *p.request_id == **id && p.was_prefill && p.num_output > 0)
        .skip(1)
        .collect();
    assert!(!resumes.is_empty(), "the recompute pass samples");
    assert!(resumes
        .iter()
        .all(|p| p.num_output == 1 && p.context_tokens + p.num_tokens > 256 + 1));
}

/// Patch 14: each P/D pool runs its own scheduler config (KV capacity and
/// batching pins), also for workers added mid-run; differing block sizes are
/// rejected (one memory graph).
#[test]
fn disagg_pools_keep_their_own_scheduler_configs() {
    let topo = DisaggTopology {
        prefill: cluster(1, 1),
        decode: cluster(1, 1),
        kv_link_bw: Some(1e10),
    };
    let mut p = scheduler(8);
    p.kv_cache_capacity = 128 * model().kv_block_bytes(16);
    let d = scheduler(32);
    let mut e = Engine::new(
        Topology::from_disagg_per_pool(&topo, model(), p.clone(), d.clone())
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    );
    let blocks = |e: &Engine, pool: usize| -> Vec<(u32, usize)> {
        e.topology.pools[pool]
            .live()
            .map(|w| {
                (
                    w.scheduler.max_num_seqs(),
                    w.scheduler.kv_cache_manager().total_blocks(),
                )
            })
            .collect()
    };
    let (p0, d0) = (blocks(&e, 0), blocks(&e, 1));
    assert_eq!(p0.len(), 1);
    assert_eq!(p0[0].0, 8);
    assert_eq!(d0[0].0, 32);
    assert!(p0[0].1 < d0[0].1, "prefill KV {p0:?} < decode KV {d0:?}");
    let w = e.add_worker_at(1, Placement::FreshNode, None).unwrap();
    let added = e.topology.pools[1]
        .live()
        .find(|x| x.id() == w)
        .map(|x| x.scheduler.max_num_seqs());
    assert_eq!(added, Some(32));
    let mut bad = d;
    bad.block_size = 32;
    assert!(Topology::from_disagg_per_pool(&topo, model(), p, bad).is_err());
}

// ----------------------------------------------------------------------
// SPOTLAB: patch 16 (spec): speculative decoding semantics
// (docs/design/specdec.md §3)

/// A pricer verifying `width` positions per decode request.
#[derive(Debug)]
struct WidthPricer {
    width: Option<u32>,
    seen: std::sync::Mutex<Vec<crate::compute::RankBatch>>,
}

impl crate::compute::StepPricer for WidthPricer {
    fn step_time_s(&self, ranks: &[crate::compute::RankBatch]) -> Result<f64, String> {
        self.seen.lock().unwrap().extend(ranks.iter().cloned());
        Ok(0.01)
    }
    fn verify_width(&self) -> Option<u32> {
        self.width
    }
}

fn spec_fixed(gamma: u32, a: Vec<f64>) -> crate::config::SpeculativeConfig {
    crate::config::SpeculativeConfig {
        gamma,
        acceptance: crate::config::AcceptanceModel::PerPosition { a },
        policy: crate::config::GammaPolicy::Fixed,
        measured_cost: None,
        switch: Default::default(),
        drafter: None,
    }
}

fn width_priced(width: Option<u32>, sched: SchedulerConfig) -> (Engine, std::sync::Arc<WidthPricer>) {
    let pricer = std::sync::Arc::new(WidthPricer {
        width,
        seen: Default::default(),
    });
    let mut c = cluster(1, 8);
    c.pricer = Some(pricer.clone() as std::sync::Arc<dyn crate::compute::StepPricer>);
    let e = Engine::new(
        Topology::aggregated(c, model(), sched)
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    );
    (e, pricer)
}

/// Setup fails unless a decode-capable pool's pricer verifies at nextn + 1
/// (1 without speculation); unpriceable speculation is rejected at enable.
#[test]
fn p16_verify_width_setup_check_and_rejections() {
    let (mut e, _) = width_priced(Some(3), scheduler(16));
    assert!(e.check_speculation_setup().is_err(), "spec off, pricer width 3");
    let err = e.enable_speculative_on(0, spec_fixed(1, vec![1.0]), 1, 1).unwrap_err();
    assert!(err.contains("verifies 3"), "{err}");
    e.enable_speculative_on(0, spec_fixed(2, vec![1.0, 1.0]), 1, 2)
        .unwrap();
    e.check_speculation_setup().unwrap();
    let (mut e, _) = width_priced(Some(1), scheduler(16));
    e.check_speculation_setup().unwrap();
    let mut adaptive = spec_fixed(2, vec![0.5, 0.5]);
    adaptive.policy = crate::config::GammaPolicy::GoodputBudget;
    assert!(e.enable_speculative_on(0, adaptive, 1, 2).unwrap_err().contains("fixed width"));
    let mut trace = spec_fixed(2, vec![0.5, 0.5]);
    trace.acceptance = crate::config::AcceptanceModel::TraceRounds {
        path: "unused.csv".into(),
    };
    assert!(e.enable_speculative_on(0, trace, 1, 2).unwrap_err().contains("TraceRounds"));
    let mut drafter = spec_fixed(2, vec![0.5, 0.5]);
    drafter.drafter = Some(crate::config::DrafterCost::Fraction { frac: 0.1 });
    assert!(e.enable_speculative_on(0, drafter, 1, 2).unwrap_err().contains("drafter"));
}

/// The width is not capped by the remaining output; the commit is. All
/// drafts accepted: 10 tokens = prefill (1) + 3 passes of 1 + 2 drafts, the
/// last pass verifying 3 positions but committing 0 + ... capped to what is
/// left. Every decode row is priced at the full width.
#[test]
fn p16_width_uncapped_commit_capped_all_accepted() {
    let (mut e, pricer) = width_priced(Some(3), scheduler(16));
    e.enable_speculative_on(0, spec_fixed(2, vec![1.0, 1.0]), 7, 2)
        .unwrap();
    e.submit(Request::new("a".into(), 0, 0.0, 100, 8));
    let out = run(&mut e);
    let its = iterations(&out);
    let dec: Vec<(u32, u32)> = its
        .iter()
        .flat_map(|i| i.progress.iter())
        .filter(|p| !p.was_prefill)
        .map(|p| (p.num_tokens, p.num_output))
        .collect();
    // 1 (prefill) + 3 + 3 + 1 (capped: one token left) = 8.
    assert_eq!(dec, vec![(3, 3), (3, 3), (3, 1)]);
    let done = completions(&out);
    assert_eq!(done[0].num_output_tokens, 8);
    let seen = pricer.seen.lock().unwrap();
    assert!(seen
        .iter()
        .filter(|r| r.num_decode_requests > 0)
        .all(|r| r.num_decode_requests == 3 && r.decode_contexts.len() == 1));
}

/// All drafts rejected: every decode pass verifies 1 + nextn and commits 1.
#[test]
fn p16_all_rejected_commits_one_per_pass() {
    let (mut e, _) = width_priced(Some(3), scheduler(16));
    e.enable_speculative_on(0, spec_fixed(2, vec![0.0, 0.0]), 7, 2)
        .unwrap();
    e.submit(Request::new("a".into(), 0, 0.0, 100, 5));
    let out = run(&mut e);
    let dec: Vec<(u32, u32)> = iterations(&out)
        .iter()
        .flat_map(|i| i.progress.iter())
        .filter(|p| !p.was_prefill)
        .map(|p| (p.num_tokens, p.num_output))
        .collect();
    assert_eq!(dec, vec![(3, 1); 4]);
}

/// vLLM's length stop truncates accepted tokens at `max_model_len`, under
/// the plain and the overlap (async) runner alike. Prompt 27 of
/// max_model_len 32 leaves room for 5 outputs: prefill (1), a full round
/// (+3), then a round that accepts 2 drafts + bonus but commits only 1.
/// Without the cap that round commits 3 (7 outputs, 34 positions). The
/// verify stays priced at its scheduled width.
#[test]
fn p16_spec_commit_capped_at_max_model_len() {
    for overlap in [false, true] {
        let mut s = scheduler(16);
        s.max_model_len = Some(32);
        s.overlap_schedule = overlap;
        let (mut e, pricer) = width_priced(Some(3), s);
        e.enable_speculative_on(0, spec_fixed(2, vec![1.0, 1.0]), 7, 2)
            .unwrap();
        e.submit(Request::new("a".into(), 0, 0.0, 27, 100));
        let out = run(&mut e);
        let dec: Vec<(u32, u32)> = iterations(&out)
            .iter()
            .flat_map(|i| i.progress.iter())
            .filter(|p| !p.was_prefill)
            .map(|p| (p.num_tokens, p.num_output))
            .collect();
        assert_eq!(dec, vec![(3, 3), (3, 1)], "overlap {overlap}");
        assert_eq!(completions(&out)[0].num_output_tokens, 5, "overlap {overlap}");
        let seen = pricer.seen.lock().unwrap();
        assert!(seen
            .iter()
            .filter(|r| r.num_decode_requests > 0)
            .all(|r| r.num_decode_requests == 3));
    }
}

/// A short token budget trims the drafts to `budget - 1`; trimmed drafts
/// cannot be accepted.
#[test]
fn p16_budget_trims_drafts() {
    let mut s = scheduler(16);
    s.max_num_batched_tokens = 2;
    s.enable_chunked_prefill = true;
    let (mut e, _) = width_priced(Some(4), s);
    e.enable_speculative_on(0, spec_fixed(3, vec![1.0, 1.0, 1.0]), 7, 3)
        .unwrap();
    e.submit(Request::new("a".into(), 0, 0.0, 4, 6));
    let out = run(&mut e);
    let dec: Vec<(u32, u32)> = iterations(&out)
        .iter()
        .flat_map(|i| i.progress.iter())
        .filter(|p| !p.was_prefill)
        .map(|p| (p.num_tokens, p.num_output))
        .collect();
    assert!(dec.iter().all(|&(w, c)| w == 2 && c <= 2), "{dec:?}");
    assert_eq!(completions(&out)[0].num_output_tokens, 6);
}

/// Acceptance is keyed by (request, output position, draft index):
/// independent of batching and repeatable; a per-position rate of 0 or 1 is
/// exact.
#[test]
fn p16_acceptance_is_position_keyed() {
    let planner = SpecPlanner::new(spec_fixed(3, vec![0.85, 0.3, 0.0]), 42).unwrap();
    let a = planner.verify_accepted("r", 17, 3, None);
    assert_eq!(a, planner.verify_accepted("r", 17, 3, None));
    assert!(a <= 2, "a_2 = 0 never accepts the third draft");
    // Trimming drafts never changes the earlier draws.
    assert_eq!(planner.verify_accepted("r", 17, 1, None), a.min(1));
    let n = 20_000u32;
    let mean = (0..n)
        .map(|i| planner.verify_accepted("r", i, 2, None) as f64)
        .sum::<f64>()
        / f64::from(n);
    let want = 0.85 + 0.85 * 0.3;
    assert!((mean - want).abs() < 0.02, "{mean} vs {want}");
    let ones = SpecPlanner::new(spec_fixed(2, vec![1.0, 1.0]), 1).unwrap();
    let zeros = SpecPlanner::new(spec_fixed(2, vec![0.0, 0.0]), 1).unwrap();
    assert!((0..100).all(|i| ones.verify_accepted("x", i, 2, None) == 2));
    assert!((0..100).all(|i| zeros.verify_accepted("x", i, 2, None) == 0));
    assert!(ones.keyed_acceptance());
}

/// Lookahead KV: a decode pass holds `computed + w + L_ahead` positions'
/// blocks; rejected positions stay held.
#[test]
fn p16_lookahead_slots_are_held() {
    let (mut e, _) = width_priced(Some(3), scheduler(16));
    e.enable_speculative_on(0, spec_fixed(2, vec![0.0, 0.0]), 7, 2)
        .unwrap();
    // 16-token blocks: prompt 28, prefill to 28 (+2 lookahead: 2 blocks);
    // the first decode pass verifies 3 positions and reserves 2 more: 33
    // positions, 3 blocks (2 without the lookahead), held although every
    // draft is rejected (computed 29).
    e.submit(Request::new("a".into(), 0, 0.0, 28, 50));
    let mut out = Vec::new();
    step_until(&mut e, &mut out, |e| {
        e.topology.pools[0]
            .worker(0)
            .scheduler
            .running()
            .first()
            .is_some_and(|r| r.num_output_tokens >= 2)
    });
    // The retirement step forms the next pass, which advances the scheduled
    // frontier: the committed (retired) frontier is the one checked.
    let s = &e.topology.pools[0].worker(0).scheduler;
    let r = &s.running()[0];
    assert_eq!(s.retired_frontier(r), 29);
    assert_eq!(r.kv_blocks.len(), 3);
}

/// A P/D decode arrival is padded: its first decode pass verifies
/// `1 + nextn` positions with no valid draft and commits 1.
#[test]
fn p16_pd_arrival_is_padded() {
    let mut e = disagg(1, 1, 1e12, 16);
    e.set_handoff_connector(HandoffConnector::FirstTokenWithKv);
    let decode = e.topology.decode_pool().unwrap();
    e.enable_speculative_on(decode, spec_fixed(2, vec![1.0, 1.0]), 3, 2)
        .unwrap();
    e.submit(Request::new("a".into(), 0, 0.0, 64, 10));
    let out = run(&mut e);
    let dec: Vec<(u32, u32)> = iterations(&out)
        .iter()
        .filter(|i| i.pool == decode)
        .flat_map(|i| i.progress.iter())
        .map(|p| (p.num_tokens, p.num_output))
        .collect();
    // Padded (3, 1), then full acceptance (3, 3) x2, then the cap.
    assert_eq!(dec[0], (3, 1), "{dec:?}");
    assert_eq!(dec[1], (3, 3), "{dec:?}");
    assert_eq!(completions(&out)[0].num_output_tokens, 10);
}

/// Preemption clears the drafts: the resume pass is a recompute prefill
/// without drafts, and the end-of-step plan then gives valid drafts.
#[test]
fn p16_resume_recomputes_without_drafts() {
    let mut r = Request::new("a".into(), 0, 0.0, 10, 20);
    r.record_generated_tokens(12, 0.0);
    r.pending_draft_len = 2;
    r.spec_pad = true;
    r.preempt();
    assert_eq!((r.pending_draft_len, r.spec_pad), (0, false));
    assert!(r.is_prefill());
}

// ----------------------------------------------------------------------
// SPOTLAB: patch 17. Read-only accessors for the run-outputs observer.

/// Every patch-17 accessor (and the router stats read beside them), called
/// the way the observer would: the current state, and the flows at now, at
/// the next event and past it.
fn observe_all(e: &Engine) -> String {
    let now = e.current_time();
    let next = e.next_event_time().unwrap_or(now);
    format!(
        "{:?} {:?} {:?} {:?} {:?} {:?}",
        e.worker_gauges(),
        e.flow_class_stats_at(now),
        e.flow_class_stats_at(next),
        e.flow_class_stats_at(next + 0.5),
        e.router_stats(),
        e.pool_router_stats(),
    )
}

/// Two NIC'd one-GPU workers on separate nodes, a KV cache small enough to
/// preempt, and an object store `s3`.
fn p17_networked_small_kv() -> Engine {
    let mut c = cluster(2, 1);
    c.hardware.memory = Some(toml::from_str(NIC).unwrap());
    let mut sched = scheduler(16);
    sched.kv_cache_capacity = 36 * model().kv_storage_bytes(16);
    let e = Engine::new(
        Topology::aggregated(c, model(), sched)
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    );
    e.memory()
        .lock()
        .unwrap()
        .add_external(ExternalEndpoint {
            name: "s3".into(),
            throughput: 1e12,
            latency: 0.0,
            protocol: Some("ip".into()),
        })
        .unwrap();
    e
}

/// The run's trace: every step's outcome and the final accounting. With
/// `kill`, the worker is killed after step 25 and a driver flow submitted.
/// With `observe`, every accessor is called before and after every step,
/// and right after the kill (stale flow rates).
fn p17_scenario(mut e: Engine, kill: Option<(PoolId, WorkerId)>, observe: bool) -> Vec<String> {
    let mut trace = Vec::new();
    let mut seen = 0usize;
    let mut peek = |e: &Engine| {
        if observe {
            seen += observe_all(e).len();
        }
    };
    let mut steps = 0;
    while e.next_event_time().is_some() {
        peek(&e);
        let o = e.step().unwrap();
        trace.push(format!("{o:?}"));
        peek(&e);
        steps += 1;
        if steps == 25 {
            if let Some((pool, w)) = kill {
                e.kill_worker(pool, w).unwrap();
                peek(&e);
                e.submit_flow("rec:1", s3(), Endpoint::Gpu(0), 2_000_000_000, None)
                    .unwrap();
                peek(&e);
            }
        }
        assert!(steps < 1_000_000);
    }
    trace.push(format!(
        "{:?} {} {:?}",
        e.flow_class_stats(),
        e.aggregate_preemptions(),
        e.handoff_stats()
    ));
    if observe {
        assert!(seen > 0);
    }
    trace
}

/// Interleaving every patch-17 accessor between steps (and between a kill
/// and the next step) leaves every `StepOutcome` and the final accounting
/// unchanged; `flow_class_stats_at(now)` at a drain equals
/// `flow_class_stats`.
#[test]
fn patch17_pure() {
    let aggregated_run = |observe: bool| {
        let mut e = p17_networked_small_kv();
        e.submit_flow("wl:0", s3(), Endpoint::Gpu(0), 3_000_000_000, None)
            .unwrap();
        e.submit_flow("wl:1", s3(), Endpoint::Gpu(1), 3_000_000_000, None)
            .unwrap();
        for i in 0..6 {
            e.submit(Request::new(format!("r{i}"), 0, i as f64 * 0.01, 256, 96));
        }
        p17_scenario(e, Some((0, WorkerId(1))), observe)
    };
    let a = aggregated_run(false);
    assert_eq!(a, aggregated_run(true));
    assert!(a.iter().any(|s| s.contains("killed: true")));
    assert!(a.iter().any(|s| s.contains("\"rec:1\"")));

    let disagg_run = |observe: bool| {
        let mut e = disagg_nic("handoff_protocol = \"rdma\"\nhandoff_flow_cap = 1e8\n");
        for i in 0..4 {
            e.submit(Request::new(format!("r{i}"), 0, i as f64 * 0.001, 512, 16));
        }
        p17_scenario(e, None, observe)
    };
    let d = disagg_run(false);
    assert_eq!(d, disagg_run(true));
    assert!(d.iter().any(|s| s.contains("handoffs: [HandoffFlow")));

    // At a drain (a driver flow call drains the flows to now)
    // `flow_class_stats_at(now)` is `flow_class_stats`, bit for bit.
    let mut e = disagg_nic("handoff_protocol = \"rdma\"\nhandoff_flow_cap = 1e8\n");
    e.submit(Request::new("a".into(), 0, 0.0, 512, 16));
    let mut mid_handoff = 0;
    while e.next_event_time().is_some() {
        e.step().unwrap();
        let ahead = e.flow_class_stats_at(e.current_time());
        e.set_worker_deadline(0, 1e6); // advance → drain_to(now)
        let stored = e.flow_class_stats().map(|(_, s)| s);
        assert_eq!(ahead, stored, "t = {}", e.current_time());
        assert_eq!(e.flow_class_stats_at(e.current_time()), stored);
        mid_handoff += e.handoffs_in_flight();
    }
    assert!(mid_handoff > 0, "probed with a hand-off on the wire");
}

/// Gauges per replica: zero and full capacity when idle; the queues and
/// KV blocks of each worker as its scheduler holds them; preemptions
/// counted; KV used / total is the engine's utilisation.
#[test]
fn patch17_worker_gauges() {
    let mut e = aggregated(2, 1, 16);
    let total = |e: &Engine, slot: usize| {
        e.topology.pools[0]
            .worker(slot)
            .scheduler
            .kv_cache_manager()
            .total_blocks() as u64
    };
    let g = e.worker_gauges();
    assert_eq!(g.len(), 2);
    for (i, g) in g.iter().enumerate() {
        assert_eq!(
            *g,
            WorkerGauge {
                leader: WorkerId(i as u32),
                pool: 0,
                running: 0,
                waiting: 0,
                inbound: 0,
                kv_used_blocks: 0,
                kv_total_blocks: total(&e, i),
                preemptions: 0,
            }
        );
    }
    // Round-robin: r0, r2 → worker 0; r1 → worker 1. 64-token prompts
    // (4 blocks of 16).
    for i in 0..3 {
        e.submit(Request::new(format!("r{i}"), 0, 0.0, 64, 4));
    }
    let mut saw_running = false;
    let mut peak = [0u32; 2];
    while e.next_event_time().is_some() {
        e.step().unwrap();
        let g = e.worker_gauges();
        let (mut used, mut cap) = (0u64, 0u64);
        for (slot, g) in g.iter().enumerate() {
            let s = &e.topology.pools[0].worker(slot).scheduler;
            assert_eq!(g.leader, WorkerId(slot as u32));
            assert_eq!(g.running as usize, s.num_running());
            assert_eq!(g.waiting as usize, s.num_waiting());
            assert_eq!(g.kv_total_blocks, total(&e, slot));
            assert_eq!(
                g.kv_used_blocks,
                g.kv_total_blocks - s.kv_cache_manager().num_free_blocks() as u64
            );
            used += g.kv_used_blocks;
            cap += g.kv_total_blocks;
        }
        assert!((used as f64 / cap as f64 - e.kv_cache_util()).abs() < 1e-12);
        if g[0].running == 2 {
            saw_running = true;
            assert!(g[0].kv_used_blocks >= 8, "{g:?}");
        }
        for (i, g) in g.iter().enumerate() {
            peak[i] = peak[i].max(g.running + g.waiting);
        }
    }
    assert!(saw_running);
    assert_eq!(peak, [2, 1]);
    assert!(e.worker_gauges().iter().all(|g| g.running + g.waiting == 0));

    // Preemptions: the patch-12 small cache (36 blocks) preempts.
    let mut sched = scheduler(16);
    sched.kv_cache_capacity = 36 * model().kv_storage_bytes(16);
    let mut e = Engine::new(
        Topology::aggregated(cluster(1, 1), model(), sched)
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    );
    e.submit(Request::new("a".into(), 0, 0.0, 256, 128));
    e.submit(Request::new("b".into(), 0, 0.0, 256, 128));
    run(&mut e);
    let g = e.worker_gauges();
    assert!(g[0].preemptions > 0);
    assert_eq!(g[0].preemptions, e.aggregate_preemptions());
    assert_eq!(g[0].kv_total_blocks, 36);
}

/// Under DP-attention one gauge stands for the replica, led by rank 0,
/// summing its ranks' queues and KV.
#[test]
fn patch17_worker_gauges_sum_over_dp_ranks() {
    let pricer = std::sync::Arc::new(RankPricer::default());
    let mut e = dp_priced(pricer, 4);
    assert_eq!(e.replica_ranks(WorkerId(0)).unwrap().len(), 4);
    for i in 0..6 {
        e.submit(Request::new(format!("r{i}"), 0, 0.0, 64, 8));
    }
    let mut checked = 0;
    while e.next_event_time().is_some() {
        e.step().unwrap();
        let g = e.worker_gauges();
        assert_eq!(g.len(), 1);
        let p = &e.topology.pools[0];
        let (mut running, mut waiting, mut used, mut cap) = (0u32, 0u32, 0u64, 0u64);
        let mut busy_ranks = 0;
        for slot in 0..4 {
            let s = &p.worker(slot).scheduler;
            running += s.num_running() as u32;
            waiting += s.num_waiting() as u32;
            busy_ranks += usize::from(s.num_running() > 0);
            let kv = s.kv_cache_manager();
            cap += kv.total_blocks() as u64;
            used += (kv.total_blocks() - kv.num_free_blocks()) as u64;
        }
        assert_eq!(g[0].leader, WorkerId(0));
        assert_eq!((g[0].running, g[0].waiting), (running, waiting));
        assert_eq!((g[0].kv_used_blocks, g[0].kv_total_blocks), (used, cap));
        checked += usize::from(busy_ranks > 1);
    }
    assert!(checked > 0, "several ranks held work at once");
}

/// `WorkerEvent::Removed` carries the replica's final preemption count,
/// killed or drained.
#[test]
fn patch17_removed_carries_final_preemptions() {
    let small = || {
        let mut sched = scheduler(16);
        sched.kv_cache_capacity = 36 * model().kv_storage_bytes(16);
        let mut e = Engine::new(
            Topology::aggregated(cluster(1, 1), model(), sched)
                .unwrap()
                .with_router(&RouterConfig::RoundRobin {}),
        );
        e.submit(Request::new("a".into(), 0, 0.0, 256, 128));
        e.submit(Request::new("b".into(), 0, 0.0, 256, 128));
        e
    };
    // Killed once it has preempted.
    let mut e = small();
    while e.worker_gauges()[0].preemptions == 0 {
        e.step().unwrap();
    }
    let n = e.worker_gauges()[0].preemptions;
    e.kill_worker(0, WorkerId(0)).unwrap();
    assert!(e.worker_gauges().is_empty());
    let o = e.step().unwrap();
    assert_eq!(
        o.worker_event,
        Some(WorkerEvent::Removed {
            pool: 0,
            worker: WorkerId(0),
            killed: true,
            preemptions: n
        })
    );
    // Drained after finishing everything.
    let mut e = small();
    run(&mut e);
    let n = e.worker_gauges()[0].preemptions;
    assert!(n > 0);
    e.drain_worker(0, WorkerId(0)).unwrap();
    let o = e.step().unwrap();
    assert_eq!(
        o.worker_event,
        Some(WorkerEvent::Removed {
            pool: 0,
            worker: WorkerId(0),
            killed: false,
            preemptions: n
        })
    );
}

// ----------------------------------------------------------------------
// Detection delay (arch §8.9): engine accessors on a dead, not yet removed replica

/// Two idle one-GPU workers; worker 0 dies in place. Of two arrivals under
/// round robin, one parks on the dead worker (it never runs) and one runs
/// on worker 1. While it is parked the engine is not idle, and the KV
/// utilization is worker 1's alone (the dead HBM is retired, so the
/// denominator is one worker, not two). A plain `kill_worker` of the dead
/// worker fails the parked request (it is not lost) and removes it.
#[test]
fn dead_replica_inbox_counts_until_a_plain_kill_reports_it() {
    let mut e = aggregated(2, 1, 16);
    e.kill_worker_deferred(0, WorkerId(0)).unwrap();
    let mut out = vec![e.step().unwrap()]; // the kill's report: nothing was held
    assert!(out[0].failed.is_empty());
    assert!(e.worker_dead(WorkerId(0)));
    e.submit(Request::new("b".into(), 0, 0.0, 512, 32));
    e.submit(Request::new("c".into(), 0, 0.0, 512, 32));
    step_until(&mut e, &mut out, |e| {
        e.dead_parked() == 1
            && (held(e, "b") == Some(Held::Running) || held(e, "c") == Some(Held::Running))
    });
    let parked = if held(&e, "b") == Some(Held::Running) { "c" } else { "b" };
    assert!(!e.is_idle());
    let w1 = e.topology.pools[0]
        .worker(1)
        .scheduler
        .kv_cache_manager()
        .utilization();
    assert!(w1 > 0.0);
    assert_eq!(e.kv_cache_util(), w1);
    // The other request finishes; only the parked one is left: not idle.
    step_until(&mut e, &mut out, |e| e.events.is_empty() && e.aggregate_running() == 0);
    assert_eq!(e.dead_parked(), 1);
    assert!(!e.is_idle());

    e.kill_worker(0, WorkerId(0)).unwrap();
    assert_eq!(e.dead_parked(), 0);
    assert!(!e.worker_dead(WorkerId(0)));
    out.extend(run(&mut e));
    let failed: Vec<String> = out
        .iter()
        .flat_map(|o| o.failed.iter().map(|f| f.request.request_id.clone()))
        .collect();
    assert_eq!(failed, vec![parked.to_string()]);
    let done: Vec<String> = completions(&out)
        .into_iter()
        .map(|c| c.request_id)
        .collect();
    assert_eq!(done.len(), 1);
    assert_ne!(done[0], parked);
}
