//! Executor tests. First, docs/design/pp.md §8.3 deterministic stage-event cases and §8.4's
//! closed-form decode (ported from the former `pp_stage.rs`), on a constant pricer (`τ = T/P`)
//! and hop times set by `λ_hop` and wire bytes. Then the convergence spec §4 executor list.
use super::*;
use crate::compute::{RankBatch, StepPricer};
use crate::config::{default_capture_sizes, Config, FabricConfig, FabricLink};
use std::sync::Arc;

#[derive(Debug)]
struct Fixed(f64);
impl StepPricer for Fixed {
    fn step_time_s(&self, _: &[RankBatch]) -> Result<f64, String> {
        Ok(self.0)
    }
}

struct Fx {
    stages: u32,
    /// The full traversal `T`; `τ = T / stages`.
    traversal_s: f64,
    hop_latency_s: f64,
    wire_bytes_per_row: u64,
    chunk: u32,
    mode: CudaGraphMode,
    split: StageSplit,
}

impl Fx {
    fn new(stages: u32, tau: f64, hop_latency_s: f64, chunk: u32) -> Self {
        Self {
            stages,
            traversal_s: tau * f64::from(stages),
            hop_latency_s,
            wire_bytes_per_row: 0,
            chunk,
            mode: CudaGraphMode::FullAndPiecewise,
            split: StageSplit::Equal,
        }
    }

    fn engine(&self) -> Engine {
        self.engine_with(|_| {})
    }

    fn engine_with(&self, edit: impl FnOnce(&mut crate::config::SchedulerConfig)) -> Engine {
        Engine::new(self.topology_with(edit))
    }

    /// This fixture's stage timing for scheduler `s`.
    fn timing(&self, s: &crate::config::SchedulerConfig) -> PpTiming {
        PpTiming {
            stages: self.stages,
            depth: s.pipeline.queue_depth(self.stages),
            hop_latency_s: self.hop_latency_s,
            hop_flow_cap: None,
            hop_protocol: None,
            wire_bytes_per_row: self.wire_bytes_per_row,
            graph_mode: self.mode,
            capture_sizes: default_capture_sizes(s.max_num_seqs, s.max_num_batched_tokens),
            split: self.split.clone(),
        }
    }

    fn topology_with(&self, edit: impl FnOnce(&mut crate::config::SchedulerConfig)) -> Topology {
        let base = Config::test_default();
        let mut cluster = base.cluster();
        cluster.hardware.fabric = Some(FabricConfig {
            gpus_per_node: 1,
            scale_up: FabricLink {
                bandwidth: 1e12,
                latency: 1e-6,
                in_network_reduction: false,
            },
            scale_out: None,
        });
        cluster.parallel.tp = 1;
        cluster.num_workers = 1;
        // NIC: 1e9 total, 5e8 on the default `ip` protocol.
        cluster.hardware.memory = Some(
            toml::from_str(
                "[nic]\nbandwidth = 1e9\ndefault_protocol = 'ip'\nhandoff_protocol = 'ip'\n[nic.protocols]\nip = 5e8\n",
            )
            .unwrap(),
        );
        cluster.pricer = Some(Arc::new(Fixed(self.traversal_s)));
        let mut s = base.scheduler.clone();
        s.max_num_batched_tokens = self.chunk;
        edit(&mut s);
        let timing = self.timing(&s);
        Topology::aggregated_pp(cluster, base.model.clone(), s, self.stages)
            .unwrap()
            .with_pp_timing(0, timing)
            .unwrap()
    }
}

#[derive(Default)]
struct Out {
    retire: Vec<f64>,
    batch: Vec<usize>,
    done: Vec<RequestTiming>,
    committed: Vec<CommittedTokens>,
}

fn run(e: &mut Engine, out: &mut Out) {
    while !e.is_idle() {
        let o = e.step().unwrap();
        if let Some(it) = o.iteration {
            out.retire.push(it.end_time);
            out.batch.push(it.batch_size);
        }
        out.done.extend(o.completions);
        out.committed.extend(o.committed);
    }
}

fn close(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9)
}

fn times(v: impl IntoIterator<Item = u32>, unit: f64) -> Vec<f64> {
    v.into_iter().map(|k| f64::from(k) * unit).collect()
}

#[test]
fn four_equal_chunks_retire_at_4_to_7_tau() {
    let mut e = Fx::new(4, 1.0, 0.0, 64).engine();
    e.submit(Request::new("p".into(), 0, 0.0, 256, 1));
    let mut out = Out::default();
    run(&mut e, &mut out);
    assert!(close(&out.retire, &times(4..=7, 1.0)), "{:?}", out.retire);
    assert_eq!(out.done.len(), 1);
    assert!((out.done[0].first_token_time - 7.0).abs() < 1e-9);
}

#[test]
fn eight_equal_chunks_retire_at_4_to_11_tau() {
    let mut e = Fx::new(4, 0.5, 0.0, 64).engine();
    e.submit(Request::new("p".into(), 0, 0.0, 512, 1));
    let mut out = Out::default();
    run(&mut e, &mut out);
    assert!(close(&out.retire, &times(4..=11, 0.5)), "{:?}", out.retire);
    assert!((out.done[0].first_token_time - 5.5).abs() < 1e-9);
}

#[test]
fn sixteen_stages_270k_prompt_retires_33_chunks_16_to_48_tau() {
    let mut e = Fx::new(16, 1.0, 0.0, 8192).engine();
    e.submit(Request::new("long".into(), 0, 0.0, 270_336, 1));
    let mut out = Out::default();
    run(&mut e, &mut out);
    assert_eq!(out.retire.len(), 33);
    assert!(close(&out.retire, &times(16..=48, 1.0)), "{:?}", out.retire);
    assert!((out.done[0].first_token_time - 48.0).abs() < 1e-9);
}

#[test]
fn link_bound_three_stages_retire_every_two_hops() {
    // τ = 0, x = 1: the middle stage alternates receive and send.
    let mut e = Fx::new(3, 0.0, 1.0, 64).engine();
    e.submit(Request::new("p".into(), 0, 0.0, 64 * 6, 1));
    let mut out = Out::default();
    run(&mut e, &mut out);
    assert!(close(&out.retire, &times([2, 4, 6, 8, 10, 12], 1.0)), "{:?}", out.retire);
}

#[test]
fn single_decode_tpot_is_p_tau_plus_hops() {
    // TPOT = P·τ + (P−1)·x.
    let mut e = Fx::new(4, 1.0, 0.25, 64).engine();
    e.submit(Request::new("d".into(), 0, 0.0, 64, 4));
    let mut out = Out::default();
    run(&mut e, &mut out);
    let step = 4.0 + 3.0 * 0.25;
    assert!(close(&out.retire, &times(1..=4, step)), "{:?}", out.retire);
    let tokens: u32 = out.committed.iter().map(|c| c.tokens).sum();
    assert_eq!(tokens, 4);
    assert!((out.done[0].completion_time - 4.0 * step).abs() < 1e-9);
}

/// pp.md §3.3 A8: under async V2 a lone request's decode is formed P
/// steps after its previous sampling entry, before that token returns,
/// and stage 0 waits for that batch's retirement (the sampled-token
/// ring): TPOT stays `P·τ + (P−1)·x`. With EOS one more decode is formed
/// and wasted; with `max_tokens` the skip rule forms none.
#[test]
fn async_v2_lone_decode_keeps_the_sync_tpot_and_wastes_one_decode_at_eos() {
    use crate::config::{AsyncStop, PpRunner};
    let step = 4.0 + 3.0 * 0.25;
    for (stop, batches) in [(None, 5u32), (Some(AsyncStop::MaxTokens), 4)] {
        let e_edit = |c: &mut crate::config::SchedulerConfig| {
            c.pipeline.runner = Some(PpRunner::AsyncV2);
            c.pipeline.async_stop = stop;
        };
        let mut e = Fx::new(4, 1.0, 0.25, 64).engine_with(e_edit);
        e.enable_pp_trace();
        e.submit(Request::new("d".into(), 0, 0.0, 64, 4));
        let mut out = Out::default();
        run(&mut e, &mut out);
        assert!(close(&out.retire, &times(1..=batches, step)), "{stop:?}: {:?}", out.retire);
        let tokens: u32 = out.committed.iter().map(|c| c.tokens).sum();
        assert_eq!(tokens, 4, "{stop:?}");
        assert!((out.done[0].completion_time - 4.0 * step).abs() < 1e-9, "{stop:?}");
        let trace = e.take_pp_trace().unwrap();
        assert_eq!(trace.pools[&(0, 4)].queue_depth, 5);
        assert_eq!(trace.pools[&(0, 4)].runner.as_deref(), Some("async_v2"));
        // Steps 1, 5, 9, ...: one decode every P = 4 steps, each formed
        // while the previous batch is in flight and tied to it by the ring.
        let steps: Vec<u64> = trace.batches.iter().map(|b| b.step.unwrap()).collect();
        assert_eq!(steps, (0..u64::from(batches)).map(|k| 1 + 4 * k).collect::<Vec<_>>());
        for (k, b) in trace.batches.iter().enumerate().skip(1) {
            assert_eq!(b.ring_dep, Some(k as u64 - 1), "{stop:?}");
            assert!(b.submit < trace.batches[k - 1].retire.unwrap(), "{stop:?}: formed early");
        }
    }
}

/// Per-pass tables (schemas §6.7.9; review r4): the async V2 preemption fixture of
/// `scheduler/pp.rs` (`async_v2_preemption_zeroes_placeholders_and_stale_tokens_still_arrive`,
/// 3 blocks of 16) run through the engine. Request b is preempted with its step-3 decode in
/// flight; that stale decode still delivers b's 2nd token, so the pass's entry for it is
/// `Stale` with `num_output` 1, and the outputs summed over every pass entry (live and not)
/// equal the tokens delivered. The EOS stop wastes a decode (`Wasted`, 0 output).
#[test]
fn async_v2_pass_entries_carry_stale_deliveries_and_wasted_rows() {
    use crate::config::PpRunner;
    use crate::kv_cache::KVCacheManager;
    use crate::scheduler::Scheduler;
    let mut e = Fx::new(2, 1.0, 0.0, 64).engine_with(|c| c.pipeline.runner = Some(PpRunner::AsyncV2));
    {
        let w = e.topology.pools[0].worker_mut(0);
        let mut c = w.scheduler.config().clone();
        c.enable_chunked_prefill = true;
        c.long_prefill_token_threshold = 0;
        c.admission = crate::config::AdmissionRule::FullSequence;
        let model = Config::test_default().model;
        let bs = c.block_size;
        let bytes = 3 * model.kv_block_bytes(bs);
        let state = model.per_sequence_state_bytes();
        let kv = KVCacheManager::new(bytes, bs, move |t| model.kv_storage_bytes(t), state, true);
        w.scheduler = Scheduler::new(c, kv);
    }
    e.submit(Request::new("a".into(), 0, 0.0, 16, 20));
    e.submit(Request::new("b".into(), 0, 0.0, 15, 3));
    let (mut out_sum, mut committed) = (0u64, 0u64);
    let mut ends = Vec::new();
    while !e.is_idle() {
        let o = e.step().unwrap();
        if let Some(it) = &o.iteration {
            out_sum += it.progress.iter().map(|p| u64::from(p.num_output)).sum::<u64>();
            for (p, k) in &it.dropped {
                out_sum += u64::from(p.num_output);
                ends.push((p.request_id.clone(), *k, p.num_output));
            }
        }
        committed += o.committed.iter().map(|c| u64::from(c.tokens)).sum::<u64>();
    }
    assert_eq!(committed, 23, "{ends:?}");
    assert_eq!(out_sum, committed, "{ends:?}");
    assert!(ends.iter().any(|(id, k, n)| &**id == "b" && *k == PassEntryEnd::Stale && *n == 1), "{ends:?}");
    assert!(ends.iter().any(|(_, k, n)| *k == PassEntryEnd::Wasted && *n == 0), "{ends:?}");
    assert!(ends.iter().all(|(_, k, _)| *k != PassEntryEnd::Cancelled), "{ends:?}");
}

/// pp.md §8.3 depth-only sensitivity: sync V1 at `Q = P + 1` keeps sync
/// eligibility; the four-chunk fill is unchanged.
#[test]
fn sync_v1_depth_p_plus_one_keeps_the_four_chunk_fill() {
    let mut e = Fx::new(4, 1.0, 0.0, 64).engine_with(|c| c.pipeline.queue_depth = Some(5));
    e.enable_pp_trace();
    e.submit(Request::new("p".into(), 0, 0.0, 256, 2));
    let mut out = Out::default();
    run(&mut e, &mut out);
    // The decode waits for the prompt's token: retires 4τ after it.
    assert!(close(&out.retire, &[4.0, 5.0, 6.0, 7.0, 11.0]), "{:?}", out.retire);
    let trace = e.take_pp_trace().unwrap();
    assert_eq!(trace.pools[&(0, 4)].queue_depth, 5);
    assert!(trace.pools[&(0, 4)].runner.is_none() && trace.batches.iter().all(|b| b.step.is_none()));
}

#[test]
fn hop_time_uses_graph_padded_wire_bytes_and_the_protocol_cap() {
    // Two BF16 tensors of width 8192: 32 KiB per row. Nine prompt rows
    // dispatch on the 16-row graph; eager sends the nine.
    let lambda = 1e-4;
    for (mode, bytes) in [
        (CudaGraphMode::FullAndPiecewise, 524_288.0),
        (CudaGraphMode::None, 294_912.0),
    ] {
        let mut fx = Fx::new(2, 1.0, lambda, 64);
        fx.wire_bytes_per_row = 2 * 8192 * 2;
        fx.mode = mode;
        let mut e = fx.engine();
        e.submit(Request::new("p".into(), 0, 0.0, 9, 1));
        let mut out = Out::default();
        run(&mut e, &mut out);
        // r_link = min(NIC total 1e9, ip sub-cap 5e8) on both ends.
        let x = lambda + bytes / 5e8;
        assert!(close(&out.retire, &[2.0 + x]), "{mode:?}: {:?}", out.retire);
    }
}

#[test]
fn timeout_in_flight_frees_kv_at_cancel_keeps_timing_and_commits_nothing() {
    let fx = Fx::new(4, 1.0, 0.0, 64);
    let mut e = fx.engine();
    e.submit(Request::new("a".into(), 0, 0.0, 256, 1));
    // Submit the four chunks at t = 0.
    while e.next_event_time() == Some(0.0) {
        e.step().unwrap();
    }
    let free_before = {
        let w = e.topology.pools[0].worker(0);
        w.scheduler.kv_cache_manager().num_free_blocks()
    };
    let removed = e.cancel_request("a").unwrap();
    assert!(matches!(removed, CancelOutcome::Removed(_)), "{removed:?}");
    // pp.md §3.3 A5: freed at cancel although batches are in flight.
    assert!(
        e.topology.pools[0].worker(0).scheduler.kv_cache_manager().num_free_blocks()
            > free_before
    );
    let mut out = Out::default();
    run(&mut e, &mut out);
    // Physical timing unchanged; nothing committed or completed.
    assert!(close(&out.retire, &times(4..=7, 1.0)), "{:?}", out.retire);
    assert!(out.committed.is_empty() && out.done.is_empty());
    let w = e.topology.pools[0].worker(0);
    assert!(w.scheduler.is_drained());
    assert!(w.scheduler.kv_cache_manager().num_free_blocks() > free_before);
    // A later request runs normally.
    e.submit(Request::new("b".into(), 0, 10.0, 64, 1));
    let mut out = Out::default();
    run(&mut e, &mut out);
    assert_eq!(out.done.len(), 1);
    assert!((out.done[0].first_token_time - 14.0).abs() < 1e-9);
}

#[test]
fn an_empty_formation_blocks_the_loop_until_the_oldest_batch_retires() {
    // pp.md §3.3 A1, P = 2, τ = 0.5. A (one chunk) submits at 0; the next
    // formation finds nothing (A waits for its token), takes an empty
    // entry and the loop blocks on A. B arrives at 0.2 and waits for A's
    // retirement at 1.0; it retires at 2.0.
    let mut e = Fx::new(2, 0.5, 0.0, 64).engine();
    e.submit(Request::new("a".into(), 0, 0.0, 64, 1));
    e.submit(Request::new("b".into(), 0, 0.2, 64, 1));
    let mut out = Out::default();
    run(&mut e, &mut out);
    let b = out.done.iter().find(|r| r.request_id == "b").unwrap();
    assert!((b.first_token_time - 2.0).abs() < 1e-9, "{b:?}");
    assert!(close(&out.retire, &[1.0, 2.0]), "{:?}", out.retire);
}

/// pp.md §6.5: a traced PP4 replica restarted at P' = 3 on its
/// survivors gets its own metadata record (P, Q, KV blocks), and its
/// batches name P = 3 (they were listed under the P = 4 record).
#[test]
fn trace_records_metadata_per_layout_after_a_shrink() {
    let fx = Fx::new(4, 1.0, 0.0, 64);
    let topo = fx.topology_with(|_| {});
    let full = topo.pools[0].spec.scheduler.kv_cache_capacity;
    let narrow = Fx::new(3, 1.0, 0.0, 64).timing(&topo.pools[0].spec.scheduler);
    let topo = topo
        .with_pp_variant(0, PpVariant { stages: 3, kv_cache_capacity: full / 2, timing: Some(narrow) })
        .unwrap();
    let mut e = Engine::new(topo);
    e.enable_pp_trace();
    e.submit(Request::new("a".into(), 0, 0.0, 128, 2));
    let mut out = Out::default();
    run(&mut e, &mut out);
    e.kill_worker(0, WorkerId(0)).unwrap();
    let w = e.add_worker_at(0, Placement::MemberNodes(&[1, 2, 3]), Some(0.0)).unwrap();
    let now = e.current_time();
    e.submit(Request::new("b".into(), 0, now, 128, 2));
    run(&mut e, &mut out);
    assert_eq!(out.done.len(), 2);
    let t = e.take_pp_trace().unwrap();
    assert_eq!(t.pools.keys().copied().collect::<Vec<_>>(), vec![(0, 3), (0, 4)]);
    let (p3, p4) = (&t.pools[&(0, 3)], &t.pools[&(0, 4)]);
    assert_eq!((p4.stages, p4.queue_depth), (4, 4));
    assert_eq!((p3.stages, p3.queue_depth), (3, 3));
    assert!(p3.kv_blocks < p4.kv_blocks, "{} vs {}", p3.kv_blocks, p4.kv_blocks);
    let by_worker = |id: usize| t.batches.iter().filter(move |b| b.worker_id == id);
    assert!(by_worker(0).count() > 0 && by_worker(0).all(|b| b.stages == 4));
    assert!(by_worker(w.0 as usize).count() > 0 && by_worker(w.0 as usize).all(|b| b.stages == 3));
}

#[test]
fn trace_records_batches_hops_and_token_times() {
    let mut fx = Fx::new(4, 1.0, 0.0, 64);
    fx.wire_bytes_per_row = 10;
    fx.mode = CudaGraphMode::None;
    let mut e = fx.engine();
    e.enable_pp_trace();
    e.submit(Request::new("p".into(), 0, 0.0, 256, 2));
    let mut out = Out::default();
    run(&mut e, &mut out);
    let t = e.take_pp_trace().unwrap();
    // Four prompt chunks and one decode.
    assert_eq!(t.batches.len(), 5);
    let b0 = &t.batches[0];
    let x = 640.0 / 5e8;
    assert_eq!((b0.submit, b0.tau), (0.0, 1.0));
    assert!((b0.retire.unwrap() - (4.0 + 3.0 * x)).abs() < 1e-12, "{b0:?}");
    assert_eq!(b0.entries, vec![("p".to_string(), 0, 0, 64)]);
    assert_eq!(b0.hops.len(), 3);
    assert_eq!(b0.hops[0].wire_bytes, 640);
    assert!(b0.hops.iter().all(|h| h.end.is_some()));
    assert_eq!(b0.computes.len(), 4);
    assert!(b0.computes.iter().enumerate().all(|(k, c)| c.stage == k && c.end.is_some()));
    assert_eq!(b0.computes[0].start, 0.0);
    let meta = &t.pools[&(0, 4)];
    assert_eq!((meta.stages, meta.queue_depth, meta.max_num_batched_tokens), (4, 4, 64));
    let r = &t.requests["p"];
    assert_eq!((r.prompt_tokens, r.output_tokens), (256, 2));
    assert_eq!(r.arrival, 0.0);
    // The last chunk queues behind earlier hops (7 + 9x); the decode's
    // one padded row hops 10 B.
    let want = [7.0 + 9.0 * x, 11.0 + 9.0 * x + 3.0 * 10.0 / 5e8];
    assert!(close(&r.token_times, &want), "{:?}", r.token_times);
    assert!(e.take_pp_trace().unwrap().batches.is_empty());
}

#[test]
fn kill_rolls_back_in_flight_batches_and_keeps_committed_tokens() {
    let mut e = Fx::new(2, 1.0, 0.0, 64).engine();
    e.submit(Request::new("d".into(), 0, 0.0, 64, 10));
    let mut out = Out::default();
    // Prefill retires at 2, decodes at 4, 6, ...: stop at t = 5 with a
    // decode step in flight.
    while e.next_event_time().is_some_and(|t| t <= 5.0) {
        let o = e.step().unwrap();
        out.committed.extend(o.committed);
    }
    let committed: u32 = out.committed.iter().map(|c| c.tokens).sum();
    assert_eq!(committed, 2);
    e.kill_worker(0, WorkerId(0)).unwrap();
    let mut failed = Vec::new();
    while !e.is_idle() {
        let o = e.step().unwrap();
        // The decode computing at the kill is reported cut, with no progress.
        assert!(o.committed.is_empty());
        assert!(o.iteration.as_ref().is_none_or(|it| it.progress.is_empty() && it.end_time == 5.0));
        failed.extend(o.failed);
    }
    assert_eq!(failed.len(), 1);
    let r = &failed[0].request;
    assert_eq!(r.num_output_tokens, committed);
    assert_eq!(r.num_computed_tokens, 0);
}

/// Detection delay (arch §8.9) on a pipelined worker: the deferred kill
/// rolls back the batch in flight as `kill_worker` does and empties the
/// pipe; the dead worker stays routable, a request routed to it parks
/// and never runs, and `finish_removal` fails it and removes the worker.
#[test]
fn deferred_kill_parks_routed_requests_until_removal() {
    let mut e = Fx::new(2, 1.0, 0.0, 64).engine();
    e.submit(Request::new("d".into(), 0, 0.0, 64, 10));
    let mut committed = 0;
    while e.next_event_time().is_some_and(|t| t <= 5.0) {
        let o = e.step().unwrap();
        committed += o.committed.iter().map(|c| c.tokens).sum::<u32>();
    }
    assert_eq!(committed, 2);
    e.kill_worker_deferred(0, WorkerId(0)).unwrap();
    assert!(e.worker_dead(WorkerId(0)));
    assert!(!e.has_batches_in_flight());
    let o = e.step().unwrap();
    assert_eq!(o.kind, StepKind::Report);
    assert_eq!(o.failed.len(), 1);
    assert_eq!(o.failed[0].request.num_output_tokens, committed);
    assert_eq!(o.failed[0].request.num_computed_tokens, 0);
    // Routed while dead: parked, nothing runs.
    e.submit(Request::new("late".into(), 0, 5.0, 64, 10));
    while e.dead_parked() == 0 {
        let o = e.step().unwrap();
        assert!(o.committed.is_empty() && o.failed.is_empty() && o.iteration.is_none());
    }
    assert!(e.next_event_time().is_none());
    assert_eq!(e.finish_removal(0, WorkerId(0)).unwrap(), 1);
    let o = e.step().unwrap();
    assert_eq!(o.kind, StepKind::WorkerRemoved);
    assert_eq!(o.failed.iter().map(|f| f.request.request_id.as_str()).collect::<Vec<_>>(), vec!["late"]);
    assert!(e.is_idle());
}

/// Review: a deferred kill of an async V2 PP worker with decode
/// placeholders and entries in flight tears down its private KV and
/// async state at the physical kill (blocks free, nothing outstanding,
/// counters kept), while it stays routable: its requests fail once at
/// the kill, resubmitted ones park and fail at removal, and replayed on
/// a replacement every request completes with its blocks free at the end.
#[test]
fn async_v2_deferred_kill_frees_private_kv_and_replays_cleanly() {
    use crate::config::PpRunner;
    let mut e = Fx::new(2, 1.0, 0.0, 64).engine_with(|c| c.pipeline.runner = Some(PpRunner::AsyncV2));
    let ids = ["a", "b", "c"];
    for id in ids {
        e.submit(Request::new(id.into(), 0, 0.0, 64, 20));
    }
    let outstanding = |e: &Engine, slot: usize| e.topology.pools[0].worker(slot).scheduler.inflight_outstanding();
    let hbm = |e: &Engine, w: WorkerId| {
        let s = e.hbm_pool_stats().remove(0).workers.into_iter().find(|s| s.worker == w.0).unwrap();
        (s.active_or_reserved_bytes, s.resident_prefix_bytes)
    };
    let mut committed = 0u32;
    while !(committed >= 6 && e.has_batches_in_flight() && outstanding(&e, 0).0 > 0) {
        let o = e.step().unwrap();
        committed += o.committed.iter().map(|c| c.tokens).sum::<u32>();
        assert!(o.failed.is_empty() && o.kind != StepKind::Report);
    }
    let (busy, _) = hbm(&e, WorkerId(0));
    assert!(busy > 0);
    assert!(outstanding(&e, 0).1 > 0);
    let preemptions = e.aggregate_preemptions();
    let written = e.kv_bytes_written();
    e.kill_worker_deferred(0, WorkerId(0)).unwrap();
    // Physical kill: KV and async state gone, worker and counters kept.
    assert!(e.worker_dead(WorkerId(0)));
    assert_eq!(hbm(&e, WorkerId(0)), (0, 0));
    let mgr = e.topology.pools[0].worker(0).scheduler.kv_cache_manager();
    assert_eq!(mgr.num_free_blocks(), mgr.total_blocks());
    assert_eq!(outstanding(&e, 0), (0, 0));
    assert!(!e.topology.pools[0].worker(0).scheduler.has_requests());
    assert_eq!((e.aggregate_preemptions(), e.kv_bytes_written()), (preemptions, written));
    let o = e.step().unwrap();
    assert_eq!(o.kind, StepKind::Report);
    let mut failed: Vec<Request> = o.failed.iter().map(|f| f.request.clone()).collect();
    failed.sort_by(|x, y| x.request_id.cmp(&y.request_id));
    assert_eq!(failed.iter().map(|r| r.request_id.as_str()).collect::<Vec<_>>(), ids);
    // Resubmitted while dead: parked, never run, blocks stay free.
    for r in &failed {
        e.submit(r.clone());
    }
    while e.dead_parked() < ids.len() {
        let o = e.step().unwrap();
        assert!(o.committed.is_empty() && o.failed.is_empty() && o.iteration.is_none());
    }
    assert_eq!(hbm(&e, WorkerId(0)), (0, 0));
    assert_eq!(e.finish_removal(0, WorkerId(0)).unwrap(), ids.len() as u64);
    let o = e.step().unwrap();
    assert_eq!(o.kind, StepKind::WorkerRemoved);
    assert_eq!(o.failed.len(), ids.len());
    let replay: Vec<Request> = o.failed.iter().map(|f| f.request.clone()).collect();
    // Replay on a replacement over the same member nodes.
    let now = e.current_time();
    let w = e.add_worker_at(0, Placement::MemberNodes(&[0, 1]), Some(now)).unwrap();
    for r in replay {
        e.submit(r);
    }
    let mut out = Out::default();
    run(&mut e, &mut out);
    let mut done: Vec<&str> = out.done.iter().map(|d| d.request_id.as_str()).collect();
    done.sort();
    assert_eq!(done, ids);
    assert_eq!(hbm(&e, w).0, 0);
    assert_eq!(e.topology.pools[0].worker(e.topology.slot_of[&w].1).scheduler.inflight_outstanding(), (0, 0));
}

#[test]
fn per_stage_times_sum_to_the_traversal_and_zero_extras_are_the_equal_split() {
    let per = |layers: Vec<u32>, extras_s: Vec<f64>| StageSplit::PerStage { layers, extras_s };
    for &t in &[1e-3, 0.2005897, 0.29794567, 5.1114782, 37.0] {
        for p in [2u32, 4, 5, 8, 16] {
            let layers = vec![80 / p; p as usize];
            // Zero extras on equal layers: bit-identical to T/P.
            let zero = per(layers.clone(), vec![0.0; p as usize]).stage_times(p, t);
            assert_eq!(zero, StageSplit::Equal.stage_times(p, t), "P={p} T={t}");
            // AISim-like extras: embedding first, lm_head last.
            let mut extras = vec![0.0; p as usize];
            extras[0] = 3e-6;
            extras[p as usize - 1] = 3.1866e-3;
            let taus = per(layers, extras.clone()).stage_times(p, t);
            assert!((taus.iter().sum::<f64>() - t).abs() < 1e-9, "P={p} T={t}");
            if t > 0.01 && p > 2 {
                assert!(taus[p as usize - 1] > taus[1] && taus[0] >= taus[1]);
            }
        }
        // vLLM's split of 80 layers over 6 stages, with extras.
        let taus = per(vec![13, 13, 13, 14, 14, 13], vec![1e-4, 0.0, 0.0, 0.0, 0.0, 3e-3]).stage_times(6, t);
        assert!((taus.iter().sum::<f64>() - t).abs() < 1e-9);
    }
    // A traversal shorter than the extras goes to the extras pro rata.
    let taus = per(vec![2, 2], vec![1.0, 3.0]).stage_times(2, 2.0);
    assert_eq!(taus, vec![0.5, 1.5]);
}

fn unequal(stages: u32) -> StageSplit {
    // T = 4: body 2.8 over equal layers, +0.2 on stage 0, +1.0 on the last.
    let mut extras_s = vec![0.0; stages as usize];
    extras_s[0] = 0.2;
    extras_s[stages as usize - 1] = 1.0;
    StageSplit::PerStage { layers: vec![20; stages as usize], extras_s }
}

#[test]
fn unequal_stages_keep_the_lone_decode_closed_form() {
    // TPOT = Σ τ_s + (P−1)·x = T + (P−1)·x whatever the split.
    let mut fx = Fx::new(4, 1.0, 0.25, 64);
    fx.split = unequal(4);
    let mut e = fx.engine();
    e.enable_pp_trace();
    e.submit(Request::new("d".into(), 0, 0.0, 64, 4));
    let mut out = Out::default();
    run(&mut e, &mut out);
    let step = 4.0 + 3.0 * 0.25;
    assert!(close(&out.retire, &times(1..=4, step)), "{:?}", out.retire);
    let trace = e.take_pp_trace().unwrap();
    let b0 = &trace.batches[0];
    let want = [0.9, 0.7, 0.7, 1.7];
    assert!(close(b0.stage_tau.as_deref().unwrap(), &want), "{:?}", b0.stage_tau);
    for c in &b0.computes {
        assert!((c.end.unwrap() - c.start - want[c.stage]).abs() < 1e-9);
    }
}

#[test]
fn unequal_stages_saturate_at_the_slowest_stage() {
    // A 12-chunk prompt keeps the pipeline full: after the fill one batch
    // retires every max τ_s = 1.7 (equal split: every T/P = 1.0).
    for (split, interval) in [(unequal(4), 1.7), (StageSplit::Equal, 1.0)] {
        let mut fx = Fx::new(4, 1.0, 0.0, 64);
        fx.split = split;
        let mut e = fx.engine();
        e.submit(Request::new("p".into(), 0, 0.0, 64 * 12, 1));
        let mut out = Out::default();
        run(&mut e, &mut out);
        assert_eq!(out.retire.len(), 12);
        assert!((out.retire[0] - 4.0).abs() < 1e-9, "{:?}", out.retire);
        for w in out.retire[1..].windows(2) {
            assert!((w[1] - w[0] - interval).abs() < 1e-9, "{:?}", out.retire);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Convergence §4: executor tests (`BatchPipe` at every P)

/// One P = 1 replica (TP 1, no PP configuration) on a constant pricer of `tau` per pass.
fn p1_topology(tau: f64, edit: impl FnOnce(&mut crate::config::SchedulerConfig)) -> Topology {
    try_p1_topology(tau, |_| {}, edit, None).unwrap()
}

/// [`p1_topology`] with a cluster edit, and as a configured PP pool of `pp` stages when set.
fn try_p1_topology(
    tau: f64,
    edit_cluster: impl FnOnce(&mut crate::config::ClusterSpec),
    edit: impl FnOnce(&mut crate::config::SchedulerConfig),
    pp: Option<u32>,
) -> Result<Topology, String> {
    let base = Config::test_default();
    let mut cluster = base.cluster();
    cluster.hardware.fabric = Some(FabricConfig {
        gpus_per_node: 1,
        scale_up: FabricLink { bandwidth: 1e12, latency: 1e-6, in_network_reduction: false },
        scale_out: None,
    });
    cluster.parallel.tp = 1;
    cluster.num_workers = 1;
    cluster.pricer = Some(Arc::new(Fixed(tau)));
    edit_cluster(&mut cluster);
    let mut s = base.scheduler.clone();
    s.max_num_batched_tokens = 64;
    edit(&mut s);
    match pp {
        None => Topology::aggregated(cluster, base.model.clone(), s),
        Some(stages) => Topology::aggregated_pp(cluster, base.model.clone(), s, stages),
    }
}

fn p1(tau: f64) -> Engine {
    Engine::new(p1_topology(tau, |_| {}))
}

fn depth(e: &Engine) -> usize {
    e.topology.pools[0].worker(0).pipe.as_ref().unwrap().config().queue_depth
}

/// `Q = 1` (sync P = 1), `P` (sync PP), `P + 1` (async V2 PP).
#[test]
fn queue_depth_is_one_p1_p_sync_pp_and_p_plus_one_async() {
    use crate::config::PpRunner;
    let e = p1(1.0);
    assert_eq!(depth(&e), 1);
    assert!(matches!(e.topology.pools[0].worker(0).pipe.as_ref().unwrap().config().timeline, Timeline::Pass));
    let e = Fx::new(4, 1.0, 0.0, 64).engine();
    assert_eq!(depth(&e), 4);
    let e = Fx::new(4, 1.0, 0.0, 64).engine_with(|c| c.pipeline.runner = Some(PpRunner::AsyncV2));
    assert_eq!(depth(&e), 5);
    assert!(matches!(
        e.topology.pools[0].worker(0).pipe.as_ref().unwrap().config().mode,
        QueueMode::AsyncV2 { .. }
    ));
}

/// `Q = 2` for async V2 at P = 1 (decision 3).
#[test]
fn queue_depth_is_two_for_async_v2_at_p1() {
    use crate::config::PpRunner;
    let e = Engine::new(p1_topology(1.0, |c| c.pipeline.runner = Some(PpRunner::AsyncV2)));
    assert_eq!(depth(&e), 2);
}

/// Perf gate (B7): at P = 1 with spin = 0, one engine event per retired pass; `IterationInfo`
/// carries one stage with `taus = [t]` when pass stages are recorded.
#[test]
fn p1_pass_events_do_not_exceed_passes_retired() {
    let mut e = p1(0.5);
    e.set_record_pass_stages(true);
    for (i, at) in [0.0, 0.1, 0.7, 2.0].into_iter().enumerate() {
        e.submit(Request::new(format!("r{i}"), 0, at, 100, 5));
    }
    let mut iters = Vec::new();
    while !e.is_idle() {
        if let Some(it) = e.step().unwrap().iteration {
            iters.push(it);
        }
    }
    let s = e.pass_event_stats();
    assert!(s.passes_retired > 0);
    assert_eq!(s.passes_retired, iters.len() as u64);
    assert!(s.pass_events <= s.passes_retired, "{s:?}");
    for it in &iters {
        let st = it.stages.as_deref().expect("P = 1 stages recorded");
        assert_eq!(st.taus, vec![it.iteration_time]);
        assert_eq!(st.compute, vec![(it.start_time, it.end_time)]);
        assert!(st.hops.is_empty());
    }
}

/// B7: a `WorkerWake` retires nothing and is not a pass event.
#[test]
fn worker_wake_is_not_counted_as_a_pass_event() {
    let mut e = p1(1.0);
    e.pipe_mut(0, 0).unwrap().wake_at = Some(0.5);
    e.push(0.5, EventKind::WorkerWake { pool: 0, worker: 0 });
    let o = e.step().unwrap();
    assert!(o.iteration.is_none());
    assert_eq!(e.pass_event_stats(), PassEventStats::default());
    assert!(e.pipe(0, 0).unwrap().wake_at.is_none());
}

/// §3.1: an arrival tied with a P = 1 retirement enters the batch formed at that time.
#[test]
fn tie_arrival_and_retire_p1() {
    let mut e = p1(1.0);
    e.submit(Request::new("a".into(), 0, 0.0, 64, 3));
    e.submit(Request::new("b".into(), 0, 1.0, 32, 1));
    let mut iters = Vec::new();
    while !e.is_idle() {
        if let Some(it) = e.step().unwrap().iteration {
            iters.push(it);
        }
    }
    assert_eq!(iters[0].end_time, 1.0);
    assert_eq!(iters[1].start_time, 1.0);
    assert_eq!(iters[1].batch_size, 2, "b (arrived at the retirement) is in the next batch");
}

/// §3.1: a retirement and a driver kill at the same `t`: the retirement commits (Phase 0)
/// before the kill (Phase 2a), and no batch forms before the kill (the fence is at `t`).
#[test]
fn tie_retire_and_kill_at_same_t() {
    let mut e = p1(1.0);
    e.submit(Request::new("a".into(), 0, 0.0, 64, 5));
    let mut committed = 0;
    // Prefill retires at 1 (first token), decodes at 2, 3, ...: stop before the retire at 3.
    while e.next_event_time().is_some_and(|t| t < 3.0) {
        committed += e.step().unwrap().committed.iter().map(|c| c.tokens).sum::<u32>();
    }
    assert_eq!(committed, 2);
    // The driver knows of a kill at 3.
    e.set_external_fence(Some(3.0));
    let o = e.step().unwrap();
    assert_eq!(o.time, 3.0);
    assert!(o.iteration.is_some());
    committed += o.committed.iter().map(|c| c.tokens).sum::<u32>();
    assert_eq!(committed, 3, "the tied retirement commits");
    assert!(e.has_pending_starts(), "the next Form waits for the fence");
    assert!(!e.has_batches_in_flight(), "no form before the kill");
    e.kill_worker(0, WorkerId(0)).unwrap();
    assert!(!e.has_pending_starts());
    e.set_external_fence(None);
    let mut failed = Vec::new();
    while !e.is_idle() {
        let o = e.step().unwrap();
        assert!(o.committed.is_empty() && o.iteration.is_none());
        failed.extend(o.failed);
    }
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0].request.num_output_tokens, 3);
}

/// §3.1: a PP hop start tied with a NIC cap change (a burst expiring in Phase 4) is released in
/// Phase 8 and prices on the cap in force after the change.
#[test]
fn tie_hop_and_nic_burst_expiry() {
    let mut fx = Fx::new(2, 1.0, 0.0, 64);
    fx.wire_bytes_per_row = 1000;
    fx.mode = CudaGraphMode::None;
    let mut e = fx.engine();
    e.submit(Request::new("p".into(), 0, 0.0, 64, 1));
    while e.next_event_time().is_some_and(|t| t < 1.0) {
        e.step().unwrap();
    }
    // Stage 0 finishes at 1; the driver has a NIC event at 1.
    e.set_external_fence(Some(1.0));
    let o = e.step().unwrap();
    assert_eq!(o.time, 1.0);
    assert!(e.has_pending_starts(), "the hop intent waits for the fence");
    let edge = {
        let g = e.topology.memory.lock().unwrap();
        let from = g.member_nodes(0).unwrap()[0];
        g.nic(from).unwrap().tx.total
    };
    // The burst expires: the sender's NIC drops to its baseline 1e8 (< the 5e8 protocol cap).
    e.set_edge_capacity(edge, 1e8).unwrap();
    while e.has_pending_starts() {
        e.flush_next_start().unwrap();
    }
    e.set_external_fence(None);
    let mut out = Out::default();
    run(&mut e, &mut out);
    let x = 64_000.0 / 1e8;
    assert!(close(&out.retire, &[2.0 + x]), "{:?}", out.retire);
}

/// Stepping rule 3: an empty Form parks the replica; it never re-queues at the same `t`.
#[test]
fn empty_form_does_not_requeue_at_same_t() {
    let mut e = p1(1.0);
    e.pipe_wake(0, 0);
    assert!(e.has_pending_starts());
    let o = e.step().unwrap();
    assert!(o.iteration.is_none());
    assert!(!e.has_pending_starts());
    assert_eq!(e.next_event_time(), None);
    assert!(e.is_idle());
    assert_eq!(e.pass_event_stats(), PassEventStats::default());
}

/// B4: a standalone engine (no driver, no fence) flushes its own pending starts in `step`.
#[test]
fn standalone_step_self_flushes_with_no_fence_set() {
    let mut e = p1(1.0);
    e.submit(Request::new("a".into(), 0, 0.0, 64, 1));
    assert_eq!(e.step().unwrap().kind, StepKind::Arrival);
    assert!(e.has_pending_starts());
    // Self-flush: the Form runs inside `step`, submitting the batch.
    e.step().unwrap();
    assert!(!e.has_pending_starts());
    assert!(e.has_batches_in_flight());
    assert_eq!(e.next_event_time(), Some(1.0));
    let o = e.step().unwrap();
    assert_eq!(o.completions.len(), 1);
    assert!(e.is_idle());
}

/// Stepping rule 4 at `Q = 2`: the boundary hooks run in every Form, with a batch still in
/// flight: a cancel takes effect at the next Form, free-now.
#[test]
fn boundary_hooks_run_at_q2_with_a_batch_in_flight() {
    use crate::config::PpRunner;
    let mut e = Engine::new(p1_topology(1.0, |c| c.pipeline.runner = Some(PpRunner::AsyncV2)));
    e.submit(Request::new("a".into(), 0, 0.0, 32, 10));
    e.submit(Request::new("b".into(), 0, 0.0, 32, 10));
    while e.next_event_time().is_some_and(|t| t < 2.5) {
        e.step().unwrap();
    }
    assert!(e.has_batches_in_flight());
    assert!(matches!(e.cancel_request("b").unwrap(), CancelOutcome::Removed(_)));
    let mut out = Out::default();
    run(&mut e, &mut out);
    assert_eq!(out.done.len(), 1);
    assert_eq!(out.done[0].request_id, "a");
    assert!(out.committed.iter().all(|c| &*c.request_id != "b" || c.t_end <= 2.5));
}

/// Decision 2 with DP-attention: spec acceptance drawn at formation, committed at retirement on
/// every rank; tokens reach the client only at pass ends and add up to the outputs.
#[test]
fn dp_attention_with_spec_commits_at_retirement() {
    let base = Config::test_default();
    let mut cluster = base.cluster();
    cluster.hardware.fabric = Some(FabricConfig {
        gpus_per_node: 8,
        scale_up: FabricLink { bandwidth: 1e12, latency: 1e-6, in_network_reduction: false },
        scale_out: None,
    });
    cluster.parallel.tp = 2;
    cluster.parallel.dp_attention = true;
    cluster.num_workers = 1;
    let mut e = Engine::new(Topology::aggregated(cluster, base.model.clone(), base.scheduler.clone()).unwrap());
    let spec: crate::config::SpeculativeConfig =
        toml::from_str("gamma = 3\n[acceptance]\nkind = \"constant\"\nalpha = 0.7\n").unwrap();
    e.enable_speculative(spec, 7).unwrap();
    for i in 0..4 {
        e.submit(Request::new(format!("r{i}"), 0, 0.0, 256, 24));
    }
    let mut ends = Vec::new();
    let mut committed = Vec::new();
    let mut done = Vec::new();
    while !e.is_idle() {
        let o = e.step().unwrap();
        if let Some(it) = &o.iteration {
            ends.push(it.end_time);
            assert!(it.progress.iter().all(|p| p.num_output <= 24));
        }
        committed.extend(o.committed);
        done.extend(o.completions);
    }
    assert_eq!(done.len(), 4);
    let total: u32 = committed.iter().map(|c| c.tokens).sum();
    assert_eq!(total, 4 * 24);
    assert!(committed.iter().all(|c| ends.iter().any(|t| (t - c.t_end).abs() < 1e-12)));
    assert!(ends.len() < 24, "speculation accepted drafts ({} passes)", ends.len());
}

/// Stepping rule 6: under SGLang `overlap_schedule` the first tokens already produced by a
/// retired batch commit at the kill.
#[test]
fn sglang_overlap_first_tokens_commit_at_a_kill() {
    let mut e = Engine::new(p1_topology(1.0, |c| c.overlap_schedule = true));
    e.submit(Request::new("a".into(), 0, 0.0, 64, 10));
    // The prefill retires at 1: its first token waits for the decode batch (ends at 2).
    let mut committed = 0;
    while e.next_event_time().is_some_and(|t| t <= 1.0) {
        committed += e.step().unwrap().committed.iter().map(|c| c.tokens).sum::<u32>();
    }
    assert_eq!(committed, 0, "deferred to the next batch's end");
    assert!(e.has_batches_in_flight());
    e.advance_to(1.5);
    e.kill_worker(0, WorkerId(0)).unwrap();
    let mut at_kill = Vec::new();
    while !e.is_idle() {
        at_kill.extend(e.step().unwrap().committed);
    }
    assert_eq!(at_kill.len(), 1, "{at_kill:?}");
    assert_eq!((at_kill[0].request_id.as_ref(), at_kill[0].tokens), ("a", 1));
    assert!((at_kill[0].t_end - 1.5).abs() < 1e-12);
}

/// Decision 3: speculative decoding is a config error with async V2 (any P) and with PP; the
/// features vLLM rejects at P > 1 stay errors.
#[test]
fn config_errors_spec_with_async_or_pp_and_pp_rejected_features() {
    use crate::config::{PpRunner, SchedulerConfig};
    let spec: crate::config::SpeculativeConfig =
        toml::from_str("gamma = 2\n[acceptance]\nkind = \"constant\"\nalpha = 0.5\n").unwrap();
    let mut e = Engine::new(p1_topology(1.0, |c| c.pipeline.runner = Some(PpRunner::AsyncV2)));
    let err = e.enable_speculative(spec.clone(), 1).unwrap_err();
    assert!(err.contains("async_v2"), "{err}");
    let mut e = Fx::new(2, 1.0, 0.0, 64).engine();
    let err = e.enable_speculative(spec, 1).unwrap_err();
    assert!(err.contains("pipeline parallelism"), "{err}");
    let fx = Fx::new(2, 1.0, 0.0, 64);
    let edits: [(&str, fn(&mut SchedulerConfig)); 3] = [
        ("preemption-free", |c| c.enable_preemption_free = true),
        ("non-FCFS", |c| c.policy = crate::scheduler::SchedulingPolicy::Priority),
        ("no chunked prefill", |c| c.enable_chunked_prefill = false),
    ];
    for (what, edit) in edits {
        let r = std::panic::catch_unwind(|| fx.topology_with(edit));
        assert!(r.is_err(), "{what} must be rejected at P > 1");
    }
}

/// `freeze_worker` / `worker_quiesced` at P = 1 and P = 2: the batches in flight retire, no new
/// batch forms, then the worker is quiesced.
#[test]
fn freeze_worker_quiesces_at_p1_and_p2() {
    for stages in [1u32, 2] {
        let mut e = if stages == 1 { p1(1.0) } else { Fx::new(2, 0.5, 0.0, 64).engine() };
        e.submit(Request::new("a".into(), 0, 0.0, 64, 20));
        while e.next_event_time().is_some_and(|t| t < 2.5) {
            e.step().unwrap();
        }
        while !e.has_batches_in_flight() {
            e.step().unwrap();
        }
        e.freeze_worker(WorkerId(0)).unwrap();
        assert!(!e.worker_quiesced(WorkerId(0)), "P={stages}: a batch is in flight");
        let mut retired = 0;
        while !e.worker_quiesced(WorkerId(0)) {
            if e.step().unwrap().iteration.is_some() {
                retired += 1;
            }
        }
        assert!(retired >= 1 && retired <= stages, "P={stages}: {retired}");
        assert!(!e.has_batches_in_flight() && !e.has_pending_starts(), "P={stages}");
    }
}

/// A kill reports the busy time cut short: the pass computing at the kill becomes a cut
/// `IterationInfo` [compute start, kill] in the kill's own step, no progress, its entries
/// dropped as `Killed`; a retired pass is not counted. P = 1 (`kill_worker`) and P = 2
/// (`kill_worker_deferred`, stage 0 computing, stage 1 not started).
#[test]
fn a_kill_reports_the_computing_pass_cut_at_the_kill() {
    // P = 1, 1 s passes: prefill [0, 1], decodes [1, 2], [2, 3]; kill at 2.5.
    let mut e = p1(1.0);
    e.set_record_pass_stages(true);
    e.submit(Request::new("a".into(), 0, 0.0, 64, 10));
    while e.next_event_time().is_some_and(|t| t < 2.5) {
        e.step().unwrap();
    }
    assert!(e.has_batches_in_flight());
    let before = e.pass_event_stats();
    e.advance_to(2.5);
    e.kill_worker(0, WorkerId(0)).unwrap();
    let o = e.step().unwrap();
    assert_eq!(o.kind, StepKind::WorkerRemoved);
    let it = o.iteration.expect("the cut pass");
    assert_eq!((it.start_time, it.end_time, it.iteration_time), (2.0, 2.5, 0.5));
    assert!(it.progress.is_empty());
    assert_eq!(it.dropped.len(), 1);
    assert_eq!((it.dropped[0].0.request_id.as_ref(), it.dropped[0].0.num_output), ("a", 0));
    assert_eq!(it.dropped[0].1, PassEntryEnd::Killed);
    assert_eq!(it.stages.as_ref().unwrap().compute, vec![(2.0, 2.5)]);
    assert_eq!(e.pass_event_stats(), before);
    while !e.is_idle() {
        assert!(e.step().unwrap().iteration.is_none());
    }

    // P = 2, tau = 1 per stage: prefill retires at 2, the decode's stage 0 computes [2, 3]; a
    // deferred kill at 2.5 reports it cut, stage 1 (not started) absent.
    let mut e = Fx::new(2, 1.0, 0.0, 64).engine();
    e.submit(Request::new("d".into(), 0, 0.0, 64, 10));
    while e.next_event_time().is_some_and(|t| t < 2.5) {
        e.step().unwrap();
    }
    assert!(e.has_batches_in_flight());
    let before = e.pass_event_stats();
    e.advance_to(2.5);
    e.kill_worker_deferred(0, WorkerId(0)).unwrap();
    let o = e.step().unwrap();
    assert_eq!(o.kind, StepKind::Report);
    let it = o.iteration.expect("the cut pass");
    assert_eq!((it.start_time, it.end_time), (2.0, 2.5));
    assert!(it.progress.is_empty());
    assert_eq!(it.dropped.iter().map(|d| d.1).collect::<Vec<_>>(), vec![PassEntryEnd::Killed]);
    let st = it.stages.as_ref().unwrap();
    assert_eq!(st.compute, vec![(2.0, 2.5)]);
    assert!(st.hops.is_empty());
    assert_eq!(e.pass_event_stats(), before);
}

// ---------------------------------------------------------------------------------------------
// Single-stage async scheduling (`[scheduler] async_scheduling = true`, P = 1, Q = 2;
// docs/design/ttft-async-scheduling.md §1–§2). Constant τ = 1 per pass, budget 64 tokens.

/// One retired pass: formation (submission), compute start and end, its live entries
/// `(request, tokens, outputs)`, and dropped entries with how they ended.
#[derive(Debug)]
struct Seen {
    formed: f64,
    start: f64,
    end: f64,
    live: Vec<(String, u32, u32)>,
    dropped: Vec<(String, PassEntryEnd)>,
}

#[derive(Debug, Default)]
struct Trace {
    passes: Vec<Seen>,
    committed: Vec<CommittedTokens>,
    done: Vec<RequestTiming>,
}

impl Trace {
    fn first_token(&self, id: &str) -> f64 {
        self.committed.iter().find(|c| &*c.request_id == id).map(|c| c.t_end).expect("a token")
    }
    fn tokens(&self, id: &str) -> u32 {
        self.committed.iter().filter(|c| &*c.request_id == id).map(|c| c.tokens).sum()
    }
    /// The first pass carrying `id`: (formed, start, end).
    fn first_pass(&self, id: &str) -> (f64, f64, f64) {
        let p = self.passes.iter().find(|p| p.live.iter().any(|e| e.0 == id)).expect("a pass");
        (p.formed, p.start, p.end)
    }
}

fn trace_run(e: &mut Engine) -> Trace {
    let mut t = Trace::default();
    while !e.is_idle() {
        let o = e.step().unwrap();
        if let Some(it) = o.iteration {
            t.passes.push(Seen {
                formed: it.submitted_time,
                start: it.start_time,
                end: it.end_time,
                live: it.progress.iter().map(|p| (p.request_id.to_string(), p.num_tokens, p.num_output)).collect(),
                dropped: it.dropped.iter().map(|(p, k)| (p.request_id.to_string(), *k)).collect(),
            });
        }
        t.committed.extend(o.committed);
        t.done.extend(o.completions);
    }
    t
}

fn p1_mode(asynch: bool, stop: Option<crate::config::AsyncStop>) -> Engine {
    Engine::new(p1_topology(1.0, |c| {
        if asynch {
            c.async_scheduling = Some(true);
            c.async_stop = stop;
        }
    }))
}

const MAX_TOKENS: Option<crate::config::AsyncStop> = Some(crate::config::AsyncStop::MaxTokens);

/// The knob resolves to the async runner at Q = 2; unset and `false` stay sync Q = 1.
#[test]
fn async_scheduling_knob_resolves_to_q2_and_sync_stays_q1() {
    use crate::config::{AsyncStop, PpRunner};
    assert_eq!(depth(&p1_mode(false, None)), 1);
    let e = p1_mode(true, None);
    assert_eq!(depth(&e), 2);
    assert_eq!(
        e.topology.pools[0].worker(0).pipe.as_ref().unwrap().config().mode,
        QueueMode::AsyncV2 { stop: AsyncStop::Eos }
    );
    let e = p1_mode(true, MAX_TOKENS);
    assert_eq!(
        e.topology.pools[0].worker(0).pipe.as_ref().unwrap().config().mode,
        QueueMode::AsyncV2 { stop: AsyncStop::MaxTokens }
    );
    let mut s = Config::test_default().scheduler;
    s.async_scheduling = Some(false);
    s.normalize_async();
    assert_eq!((s.async_scheduling, s.runner()), (None, PpRunner::SyncV1));
    s.async_scheduling = Some(true);
    s.normalize_async();
    assert_eq!((s.runner(), s.async_stop), (PpRunner::AsyncV2, Some(AsyncStop::Eos)));
    // Exclusive with the PP runner and with SGLang's overlap; a stop rule needs async.
    let mut bad = s.clone();
    bad.pipeline.runner = Some(PpRunner::SyncV1);
    assert!(bad.validate_async().is_err());
    let mut bad = s.clone();
    bad.overlap_schedule = true;
    assert!(bad.validate_async().is_err());
    let mut bad = Config::test_default().scheduler;
    bad.async_stop = MAX_TOKENS;
    assert!(bad.validate_async().is_err());
}

/// An arrival at an idle engine forms, computes and publishes its first token at once in both
/// modes. Under async the next (decode) batch forms at the same instant, on the placeholder.
#[test]
fn async_idle_arrival_is_not_delayed() {
    for asynch in [false, true] {
        let mut e = p1_mode(asynch, MAX_TOKENS);
        e.submit(Request::new("a".into(), 0, 0.0, 32, 3));
        let t = trace_run(&mut e);
        assert_eq!(t.first_pass("a"), (0.0, 0.0, 1.0), "async {asynch}");
        assert_eq!(t.first_token("a"), 1.0);
        let formed: Vec<f64> = t.passes.iter().map(|p| p.formed).collect();
        let ends: Vec<f64> = t.passes.iter().map(|p| p.end).collect();
        assert_eq!(ends, vec![1.0, 2.0, 3.0], "async {asynch}");
        // Sync forms each batch at the previous retirement; async one retirement earlier.
        assert_eq!(formed, if asynch { vec![0.0, 0.0, 1.0] } else { vec![0.0, 1.0, 2.0] }, "async {asynch}");
        assert_eq!(t.tokens("a"), 3);
    }
}

/// An arrival in mid-pass at a busy engine: sync forms it at the retirement and computes it
/// next; async has already formed the batch behind the running one, so the arrival joins the
/// one after and computes a full pass later.
#[test]
fn async_mid_pass_arrival_waits_for_the_queued_batch() {
    for (asynch, want) in [(false, (1.0, 1.0, 2.0)), (true, (1.0, 2.0, 3.0))] {
        let mut e = p1_mode(asynch, MAX_TOKENS);
        e.submit(Request::new("a".into(), 0, 0.0, 32, 10));
        e.submit(Request::new("b".into(), 0, 0.5, 16, 2));
        let t = trace_run(&mut e);
        assert_eq!(t.first_pass("b"), want, "async {asynch}");
        assert_eq!(t.first_token("b"), want.2);
        assert_eq!((t.tokens("a"), t.tokens("b")), (10, 2));
    }
}

/// An arrival exactly at a retirement is in the batch formed at that instant (vLLM polls its
/// input before scheduling); under async that batch computes after the queued one.
#[test]
fn async_arrival_at_the_exact_boundary_joins_that_formation() {
    for (asynch, want) in [(false, (1.0, 1.0, 2.0)), (true, (1.0, 2.0, 3.0))] {
        let mut e = p1_mode(asynch, MAX_TOKENS);
        e.submit(Request::new("a".into(), 0, 0.0, 32, 10));
        e.submit(Request::new("b".into(), 0, 1.0, 16, 2));
        let t = trace_run(&mut e);
        assert_eq!(t.first_pass("b"), want, "async {asynch}");
    }
}

/// A closed-loop successor that arrives when its predecessor completes. With the output cap
/// known (`max_tokens`) the scheduler skips the finishing request, the lookahead formation is
/// empty and costs no GPU time: the successor computes at once, as under sync. With an
/// unknown EOS the lookahead carries one wasted decode, which the successor waits behind.
#[test]
fn async_feedback_arrival_empty_lookahead_vs_unknown_eos() {
    use crate::config::AsyncStop;
    for (asynch, stop, want, wasted) in [
        (false, None, (2.0, 2.0, 3.0), 0),
        (true, Some(AsyncStop::MaxTokens), (2.0, 2.0, 3.0), 0),
        // a's lookahead decode is wasted (c waits behind it), and so is c's own.
        (true, Some(AsyncStop::Eos), (2.0, 3.0, 4.0), 2),
    ] {
        let mut e = p1_mode(asynch, stop);
        e.submit(Request::new("a".into(), 0, 0.0, 32, 2));
        // a's last token is published at 2 (prefill at 1, decode at 2); c arrives then.
        e.submit(Request::new("c".into(), 0, 2.0, 16, 1));
        let t = trace_run(&mut e);
        assert_eq!(t.done.iter().find(|d| d.request_id == "a").unwrap().completion_time, 2.0);
        assert_eq!(t.first_pass("c"), want, "async {asynch} {stop:?}: {:?}", t.passes);
        let w = t.passes.iter().flat_map(|p| &p.dropped).filter(|d| d.1 == PassEntryEnd::Wasted).count();
        assert_eq!(w, wasted, "async {asynch} {stop:?}: {:?}", t.passes);
        assert_eq!((t.tokens("a"), t.tokens("c")), (2, 1), "every token published once");
    }
}

/// Capped last token (`max_tokens`): no decode past the cap is formed, and the request
/// completes at the retirement of the pass that produced its last token.
#[test]
fn async_capped_last_token_wastes_nothing() {
    let mut e = p1_mode(true, MAX_TOKENS);
    e.submit(Request::new("a".into(), 0, 0.0, 32, 4));
    let t = trace_run(&mut e);
    assert!(t.passes.iter().all(|p| p.dropped.is_empty()), "{:?}", t.passes);
    assert_eq!(t.passes.len(), 4);
    assert_eq!(t.done[0].completion_time, 4.0);
    assert_eq!(t.tokens("a"), 4);
}

/// A budget-limited chunked prefill (160 tokens, 64 per pass): async forms the next chunk
/// while the previous computes (the scheduled frontier advances at formation), so the chunks
/// run back to back and the first token is no later than under sync.
#[test]
fn async_chunked_prefill_runs_its_chunks_back_to_back() {
    for asynch in [false, true] {
        let mut e = p1_mode(asynch, MAX_TOKENS);
        e.submit(Request::new("a".into(), 0, 0.0, 160, 2));
        let t = trace_run(&mut e);
        let chunks: Vec<(u32, f64, f64)> = t.passes.iter().take(3).map(|p| (p.live[0].1, p.start, p.end)).collect();
        assert_eq!(chunks, vec![(64, 0.0, 1.0), (64, 1.0, 2.0), (32, 2.0, 3.0)], "async {asynch}");
        assert_eq!(t.first_token("a"), 3.0);
    }
}

/// Running requests take the budget first: under async an arrival that finds every formation
/// filled by a running chunked prefill is first formed when one has room.
#[test]
fn async_running_first_budget_pushes_admission_back() {
    let mut e = p1_mode(true, MAX_TOKENS);
    e.submit(Request::new("a".into(), 0, 0.0, 256, 2));
    e.submit(Request::new("b".into(), 0, 0.5, 16, 1));
    let t = trace_run(&mut e);
    // a's four 64-token chunks fill the passes formed at 0, 0, 1, 2; b is first formed at 3
    // (beside a's first decode) and computes [4, 5).
    assert_eq!(t.first_pass("b"), (3.0, 4.0, 5.0), "{:?}", t.passes);
}

/// Kills of an async P = 1 replica around a retirement: in mid-pass, just before it, tied with
/// it (the retirement commits first) and just after it. `a` (64-token prefill [0, 1], decodes
/// retiring at 2, 3, ...) and `b` (16-token prompt arriving at 1.5, formed at 2 beside a's decode
/// into the batch queued behind the one computing [2, 3]). Tokens commit exactly once (retired
/// passes only); each failed request carries its committed outputs and its retired frontier
/// (the queued, never-started prefill of `b` none); the kill's report is the pass computing at
/// it, cut, with no progress (a queued batch reports nothing) and nothing stale follows; no KV
/// stays held; replayed on a replacement, every token commits once.
#[test]
fn async_kill_around_a_retirement_commits_exactly_once() {
    let hbm_held = |e: &Engine| -> u64 {
        e.hbm_pool_stats().iter().flat_map(|p| p.workers.iter()).map(|w| w.active_or_reserved_bytes).sum()
    };
    // (kill time, a's committed tokens, the cut pass's compute start and dropped requests).
    let cases: [(f64, u32, Option<(f64, &[&str])>); 4] = [
        (2.5, 2, Some((2.0, &["a"]))),
        (3.0 - 1e-6, 2, Some((2.0, &["a"]))),
        // The retirement at 3 commits first; the queued batch starts at 3, not yet computing.
        (3.0, 3, None),
        (3.0 + 1e-6, 3, Some((3.0, &["a", "b"]))),
    ];
    for (kill_at, want, cut) in cases {
        let mut e = p1_mode(true, MAX_TOKENS);
        e.submit(Request::new("a".into(), 0, 0.0, 64, 8));
        e.submit(Request::new("b".into(), 0, 1.5, 16, 2));
        let mut committed = 0;
        while e.next_event_time().is_some_and(|t| t <= kill_at) {
            let o = e.step().unwrap();
            assert!(o.committed.iter().all(|c| &*c.request_id == "a"), "kill at {kill_at}: b never retires");
            committed += o.committed.iter().map(|c| c.tokens).sum::<u32>();
        }
        assert!(e.has_batches_in_flight(), "kill at {kill_at}: a batch is in flight");
        e.advance_to(kill_at);
        e.kill_worker(0, WorkerId(0)).unwrap();
        let o = e.step().unwrap();
        assert_eq!(o.kind, StepKind::WorkerRemoved);
        assert!(o.committed.is_empty());
        match (cut, &o.iteration) {
            (None, None) => {}
            (Some((start, dropped)), Some(it)) => {
                assert_eq!((it.start_time, it.end_time), (start, kill_at), "kill at {kill_at}");
                assert!(it.progress.is_empty(), "kill at {kill_at}: a cut pass makes no progress");
                let mut ids: Vec<&str> = it.dropped.iter().map(|d| d.0.request_id.as_ref()).collect();
                ids.sort();
                assert_eq!(ids, dropped, "kill at {kill_at}");
                assert!(it.dropped.iter().all(|d| d.1 == PassEntryEnd::Killed && d.0.num_output == 0));
            }
            (want, got) => panic!("kill at {kill_at}: cut pass {want:?}, got {got:?}"),
        }
        let mut failed: Vec<Request> = o.failed.iter().map(|f| f.request.clone()).collect();
        while !e.is_idle() {
            let o = e.step().unwrap();
            assert!(o.committed.is_empty() && o.iteration.is_none(), "kill at {kill_at}: a stale report");
            failed.extend(o.failed.iter().map(|f| f.request.clone()));
        }
        assert_eq!(committed, want, "kill at {kill_at}");
        failed.sort_by(|x, y| x.request_id.cmp(&y.request_id));
        let view: Vec<(&str, u32, u32)> =
            failed.iter().map(|r| (r.request_id.as_str(), r.num_output_tokens, r.num_computed_tokens)).collect();
        // The KV is lost with the replica: in-flight batches are rewound to the retired
        // frontier and the failed requests carry no KV (the replay recomputes from zero, with
        // exactly the committed outputs as context; b, queued and never started, has none).
        assert_eq!(view, vec![("a", want, 0), ("b", 0, 0)], "kill at {kill_at}: replay context");
        assert!(!e.has_batches_in_flight());
        assert_eq!(hbm_held(&e), 0, "kill at {kill_at}: no KV held");
        // Replay on a replacement: every token commits exactly once.
        let now = e.current_time();
        e.add_worker(0, now).unwrap();
        for r in failed {
            e.submit(r);
        }
        let t = trace_run(&mut e);
        assert_eq!((committed + t.tokens("a"), t.tokens("b")), (8, 2), "kill at {kill_at}");
        assert_eq!(hbm_held(&e), 0, "kill at {kill_at}: the replacement holds no KV at the end");
    }
}

/// The driver's fence at a retirement tied with an arrival it is about to submit (the
/// retirement pops first, the arrival is submitted at the same instant): the formation waits
/// for the fence, so the arrival joins the batch formed at the retirement, exactly as when it
/// pops first (`async_arrival_at_the_exact_boundary_joins_that_formation`).
#[test]
fn async_retirement_before_a_tied_arrival_behind_an_external_fence() {
    for (asynch, want) in [(false, (1.0, 1.0, 2.0)), (true, (1.0, 2.0, 3.0))] {
        let mut e = p1_mode(asynch, MAX_TOKENS);
        e.submit(Request::new("a".into(), 0, 0.0, 32, 10));
        e.set_external_fence(Some(1.0));
        let mut t = Trace::default();
        while t.committed.is_empty() {
            let o = e.step().unwrap();
            if let Some(it) = o.iteration {
                assert_eq!(it.end_time, 1.0, "async {asynch}: the retirement at the fence");
            }
            t.committed.extend(o.committed);
        }
        assert_eq!(t.first_token("a"), 1.0, "async {asynch}: the retirement popped first");
        assert_eq!(e.current_time(), 1.0);
        assert!(e.has_pending_starts(), "async {asynch}: the formation at 1 waits for the fence");
        e.submit(Request::new("b".into(), 0, 1.0, 16, 2));
        e.set_external_fence(None);
        let t = trace_run(&mut e);
        assert_eq!(t.first_pass("b"), want, "async {asynch}: {:?}", t.passes);
        assert_eq!(t.tokens("b"), 2);
    }
}

/// A closed-loop successor submitted only after its predecessor's completion is observed
/// (`e.step()` returned it, no fence), on an engine kept busy by `d`: the formation at that
/// retirement has already been made without it. Sync forms it at the next retirement and
/// computes it at once; async forms it there too but computes it after the batch already
/// queued, one pass later (zero-turnaround phase lock, ttft-async-scheduling.md §3.2).
#[test]
fn async_closed_loop_successor_after_observed_completion_misses_the_inline_formation() {
    for (asynch, want) in [(false, (3.0, 3.0, 4.0)), (true, (3.0, 4.0, 5.0))] {
        let mut e = p1_mode(asynch, MAX_TOKENS);
        e.submit(Request::new("a".into(), 0, 0.0, 32, 2));
        e.submit(Request::new("d".into(), 0, 0.0, 16, 20));
        let mut t = Trace::default();
        let mut submitted = false;
        while !e.is_idle() {
            let o = e.step().unwrap();
            if let Some(it) = o.iteration {
                t.passes.push(Seen {
                    formed: it.submitted_time,
                    start: it.start_time,
                    end: it.end_time,
                    live: it.progress.iter().map(|p| (p.request_id.to_string(), p.num_tokens, p.num_output)).collect(),
                    dropped: it.dropped.iter().map(|(p, k)| (p.request_id.to_string(), *k)).collect(),
                });
            }
            t.committed.extend(o.committed);
            if let Some(done) = o.completions.iter().find(|c| c.request_id == "a") {
                assert_eq!(done.completion_time, 2.0, "async {asynch}");
                assert!(!submitted);
                submitted = true;
                e.submit(Request::new("c".into(), 0, done.completion_time, 16, 1));
            }
        }
        assert!(submitted);
        assert_eq!(t.first_pass("c"), want, "async {asynch}: {:?}", t.passes);
        assert_eq!((t.tokens("a"), t.tokens("c"), t.tokens("d")), (2, 1, 20));
    }
}

/// Async scheduling outside the modelled set is refused by IL itself (not only by the
/// driver): configured PP pools, DP-attention, KV memory tiers (P/D pools:
/// `migration_tests::async_scheduling_is_refused_on_pd_pools`), field conflicts (an explicit
/// `false` beside `[scheduler.pipeline]`, a pipeline `async_stop`, a stop rule without async,
/// SGLang overlap), and speculation, named by the knob that asked for async.
#[test]
fn async_scheduling_refusals_in_il() {
    use crate::config::{AsyncStop, PpRunner};
    let on = |c: &mut crate::config::SchedulerConfig| c.async_scheduling = Some(true);
    let nic = |c: &mut crate::config::ClusterSpec| {
        c.hardware.memory = Some(
            toml::from_str("[nic]\nbandwidth = 1e9\ndefault_protocol = 'ip'\n[nic.protocols]\nip = 5e8\n").unwrap(),
        );
    };
    assert!(try_p1_topology(1.0, nic, |_| {}, Some(2)).is_ok(), "a PP pool alone is fine");
    let err = try_p1_topology(1.0, nic, on, Some(2)).err().unwrap();
    assert!(err.contains("single-stage"), "{err}");
    let err = try_p1_topology(1.0, |c| c.parallel.dp_attention = true, on, None).err().unwrap();
    assert!(err.contains("DP-attention"), "{err}");
    let tiers = |c: &mut crate::config::ClusterSpec| {
        c.hardware.memory = Some(
            toml::from_str(
                "[[stores]]\nname = \"host\"\nper = \"node\"\ncapacity = 1e12\n\
                 [[links]]\nname = \"pcie\"\nfrom = \"gpu\"\nto = \"host\"\nbandwidth = 1e10\n",
            )
            .unwrap(),
        );
        c.memory = toml::from_str("tiers = [\"host\"]").unwrap();
    };
    assert!(try_p1_topology(1.0, tiers, |_| {}, None).is_ok(), "tiers alone are fine");
    let err = try_p1_topology(1.0, tiers, on, None).err().unwrap();
    assert!(err.contains("KV memory tiers"), "{err}");
    let edits: [(&str, fn(&mut crate::config::SchedulerConfig)); 5] = [
        ("exclusive", |c| {
            c.async_scheduling = Some(false);
            c.pipeline.runner = Some(PpRunner::AsyncV2);
        }),
        ("exclusive", |c| {
            c.async_scheduling = Some(false);
            c.pipeline.runner = Some(PpRunner::SyncV1);
        }),
        ("exclusive", |c| {
            c.async_scheduling = Some(true);
            c.pipeline.async_stop = Some(AsyncStop::MaxTokens);
        }),
        ("needs async_scheduling", |c| c.async_stop = Some(AsyncStop::Eos)),
        ("overlap_schedule", |c| {
            c.async_scheduling = Some(true);
            c.overlap_schedule = true;
        }),
    ];
    for (what, edit) in edits {
        let err = try_p1_topology(1.0, |_| {}, edit, None).err().unwrap();
        assert!(err.contains(what), "{what}: {err}");
    }
    let spec: crate::config::SpeculativeConfig =
        toml::from_str("gamma = 2\n[acceptance]\nkind = \"constant\"\nalpha = 0.5\n").unwrap();
    let err = p1_mode(true, None).enable_speculative(spec, 1).unwrap_err();
    assert!(err.contains("async_scheduling = true") && !err.contains("async_v2"), "{err}");
}
