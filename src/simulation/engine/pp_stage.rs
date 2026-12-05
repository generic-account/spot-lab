//! SPOTLAB: PP (docs/design/pp.md §3.2, §6.1). Stage-event timing of a
//! configured PP pool with more than one stage.
//!
//! One scheduler feeds a FIFO of at most `Q` submitted batches (`Q = P`
//! sync, `P + 1` with async scheduling). At submission a batch is priced
//! once on the pool's pp = 1 step pricer as the full traversal `T(b)` and
//! split evenly, `τ(b) = T(b)/P` per stage ("equal-stage split"). Each
//! stage runs batches in FIFO order:
//!
//! * stage 0 starts its next compute once its previous send finished;
//! * a stage holds a batch from the start of the hop into it (its posted
//!   receive) until its own outgoing hop finishes, or its compute finishes
//!   on the last stage;
//! * a hop starts when the sender has computed the batch and the receiver
//!   is free; it takes `x = λ_hop + wire_bytes / r_link`, `r_link` read from
//!   the settled NIC caps of both members when it starts and held for the
//!   send. Hop starts are intents released after the driver settles the
//!   timestamp's physical and NIC-cap events (§6.2, §8.4);
//! * the batch retires in submission order at its last-stage completion:
//!   only then do its sampled tokens commit and its FIFO slot reopen.
//!
//! The receive-side TP all-gather is zero-time (labeled for TP > 1).

use std::collections::VecDeque;

use super::*;
use crate::config::{transmitted_rows, CudaGraphMode};
use crate::scheduler::PpEntry;

/// Stage timing of a PP pool with `stages > 1` (resolved by the caller from
/// the pinned engine and the instance network).
#[derive(Debug, Clone, PartialEq)]
pub struct PpTiming {
    pub stages: u32,
    /// Batch queue depth `Q`.
    pub depth: usize,
    /// Fixed per-hop latency `λ_hop`, seconds.
    pub hop_latency_s: f64,
    /// Per-hop rate cap (single flow × streams × TP), bytes/s.
    pub hop_flow_cap: Option<f64>,
    /// NIC protocol sub-cap a hop crosses at both ends (`None`: each NIC's
    /// default protocol, else its total only).
    pub hop_protocol: Option<String>,
    /// Bytes per transmitted row across the TP ranks' slices.
    pub wire_bytes_per_row: u64,
    pub graph_mode: CudaGraphMode,
    /// Captured batch sizes, ascending.
    pub capture_sizes: Vec<u32>,
}

impl PpTiming {
    pub fn validate(&self) -> Result<(), String> {
        if self.stages < 2 || self.depth < self.stages as usize {
            return Err(format!(
                "PP timing needs at least two stages and depth >= stages (got {} / {})",
                self.stages, self.depth
            ));
        }
        if !(self.hop_latency_s.is_finite() && self.hop_latency_s >= 0.0) {
            return Err("PP hop latency must be finite and >= 0".into());
        }
        if self.hop_flow_cap.is_some_and(|c| !(c > 0.0)) {
            return Err("PP hop flow cap must be positive".into());
        }
        Ok(())
    }

    /// Wire bytes of a batch of `rows` scheduled tokens.
    pub fn wire_bytes(&self, rows: u32) -> u64 {
        u64::from(transmitted_rows(self.graph_mode, &self.capture_sizes, rows))
            * self.wire_bytes_per_row
    }
}

/// Where a submitted batch is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum At {
    /// Waiting for stage 0.
    Queued,
    Computing(usize),
    /// Computed on this stage, its hop not started (an intent may be queued).
    Computed(usize),
    /// Hop out of this stage in flight.
    Hopping(usize),
}

#[derive(Debug)]
struct Batch {
    seq: u64,
    entries: Vec<PpEntry>,
    tau: f64,
    wire_bytes: u64,
    submitted: f64,
    at: At,
    /// A hop intent for this batch is queued.
    hop_queued: bool,
    bandwidth_util: f64,
    flops_util: f64,
}

/// One PP worker's pipeline.
#[derive(Debug)]
pub(crate) struct PpPipe {
    timing: PpTiming,
    next_seq: u64,
    batches: VecDeque<Batch>,
    /// The batch holding each stage.
    holder: Vec<Option<u64>>,
    /// A batch-formation intent is queued.
    start_queued: bool,
}

impl PpPipe {
    pub(crate) fn new(timing: PpTiming) -> Self {
        let n = timing.stages as usize;
        Self {
            timing,
            next_seq: 0,
            batches: VecDeque::new(),
            holder: vec![None; n],
            start_queued: false,
        }
    }

    pub(crate) fn in_flight(&self) -> usize {
        self.batches.len()
    }

    fn batch_mut(&mut self, seq: u64) -> Option<&mut Batch> {
        self.batches.iter_mut().find(|b| b.seq == seq)
    }
}

/// A PP start released after the driver's settlement phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PpStart {
    /// Form and submit a batch on `(pool, worker)`.
    Batch(PoolId, usize),
    /// Start the hop of batch `seq` out of stage `boundary`.
    Hop {
        pool: PoolId,
        worker: usize,
        seq: u64,
        boundary: usize,
    },
}

impl PpStart {
    pub(crate) fn on(&self, pool: PoolId, worker: usize) -> bool {
        match *self {
            PpStart::Batch(p, w) | PpStart::Hop { pool: p, worker: w, .. } => p == pool && w == worker,
        }
    }
}

impl Engine {
    fn pipe(&self, pool: PoolId, slot: usize) -> Option<&PpPipe> {
        let p = &self.topology.pools[pool];
        p.is_live(slot).then(|| p.worker(slot).pp.as_ref()).flatten()
    }

    fn pipe_mut(&mut self, pool: PoolId, slot: usize) -> Option<&mut PpPipe> {
        let p = &mut self.topology.pools[pool];
        if !p.is_live(slot) {
            return None;
        }
        p.worker_mut(slot).pp.as_mut()
    }

    /// A pipelined worker was woken (arrival, retirement, KV release): queue
    /// one batch-formation intent while its FIFO has room.
    pub(super) fn pp_wake(&mut self, pool: PoolId, slot: usize) {
        let Some(pipe) = self.pipe_mut(pool, slot) else {
            return;
        };
        if pipe.start_queued || pipe.batches.len() >= pipe.timing.depth {
            return;
        }
        pipe.start_queued = true;
        self.pp_batch_starts.push_back(PpStart::Batch(pool, slot));
    }

    /// Form, price and submit one batch on a pipelined worker, then queue
    /// another formation while the FIFO has room and work was found.
    pub(super) fn pp_submit(&mut self, pool: PoolId, slot: usize) -> Vec<RequestTiming> {
        let now = self.current_time;
        let role = self.topology.role_for_pool(pool);
        let correction = self.time_correction;
        let Some(pipe) = self.pipe_mut(pool, slot) else {
            return Vec::new();
        };
        pipe.start_queued = false;
        if pipe.batches.len() >= pipe.timing.depth {
            return Vec::new();
        }
        let stages = pipe.timing.stages;
        let w = self.topology.pools[pool].worker_mut(slot);
        let formed = w.scheduler.form_pp_batch(now);
        let mut submitted = false;
        if !formed.entries.is_empty() {
            // Price the full traversal once, from the requests as they
            // stand at submission (pp = 1 artifact, stage-local TP).
            let (t, bw, fl) = {
                let running = w.scheduler.running();
                let refs: Vec<&Request> = formed.entries.iter().map(|(i, _)| &running[*i]).collect();
                let tokens: Vec<u32> = formed.entries.iter().map(|(_, e)| e.tokens).collect();
                let prefill: Vec<bool> = formed.entries.iter().map(|(_, e)| e.prefill).collect();
                let (t, _, bw, fl) = Self::price_step(
                    None,
                    &w.compute_engine,
                    &refs,
                    &tokens,
                    &prefill,
                    correction,
                    None,
                );
                (t, bw, fl)
            };
            w.scheduler.submit_pp_batch(&formed.entries, now);
            let rows: u32 = formed.entries.iter().map(|(_, e)| e.tokens).sum();
            let pipe = w.pp.as_mut().unwrap();
            let seq = pipe.next_seq;
            pipe.next_seq += 1;
            let wire_bytes = pipe.timing.wire_bytes(rows);
            pipe.batches.push_back(Batch {
                seq,
                entries: formed.entries.into_iter().map(|(_, e)| e).collect(),
                tau: t / f64::from(stages),
                wire_bytes,
                submitted: now,
                at: At::Queued,
                hop_queued: false,
                bandwidth_util: bw,
                flops_util: fl,
            });
            submitted = true;
        }
        self.flush_kv_events(pool, slot);
        let timings = self.finish_worker_requests(pool, role, now, formed.completed);
        if submitted {
            self.pp_advance(pool, slot);
            self.pp_wake(pool, slot);
        }
        timings
    }

    /// Start every compute that is ready and queue every hop that is ready.
    fn pp_advance(&mut self, pool: PoolId, slot: usize) {
        let now = self.current_time;
        let mut computes = Vec::new();
        let mut hops = Vec::new();
        let Some(pipe) = self.pipe_mut(pool, slot) else {
            return;
        };
        let last = pipe.holder.len() - 1;
        if pipe.holder[0].is_none() {
            if let Some(b) = pipe.batches.iter_mut().find(|b| b.at == At::Queued) {
                b.at = At::Computing(0);
                pipe.holder[0] = Some(b.seq);
                computes.push((b.seq, 0, now + b.tau));
            }
        }
        for b in pipe.batches.iter_mut() {
            if let At::Computed(s) = b.at {
                if s < last && !b.hop_queued && pipe.holder[s + 1].is_none() {
                    b.hop_queued = true;
                    hops.push(PpStart::Hop { pool, worker: slot, seq: b.seq, boundary: s });
                }
            }
        }
        for (seq, stage, at) in computes {
            self.push(at, EventKind::PpStageDone { pool, worker: slot, seq, stage });
        }
        self.pp_batch_starts.extend(hops);
    }

    /// Release a queued hop: price it from the NIC caps in force now.
    pub(super) fn pp_start_hop(
        &mut self,
        pool: PoolId,
        slot: usize,
        seq: u64,
        boundary: usize,
    ) -> Result<(), String> {
        let now = self.current_time;
        let Some(pipe) = self.pipe(pool, slot) else {
            return Ok(());
        };
        let Some(b) = pipe.batches.iter().find(|b| b.seq == seq) else {
            return Ok(());
        };
        if b.at != At::Computed(boundary) || pipe.holder[boundary + 1].is_some() {
            return Ok(());
        }
        let bytes = b.wire_bytes;
        let timing = pipe.timing.clone();
        let gid = self.topology.pools[pool].worker(slot).global_id;
        let rate = {
            let g = self.topology.memory.lock().unwrap();
            let nodes = g
                .member_nodes(gid)
                .ok_or_else(|| format!("PP worker {gid} has no member nodes"))?;
            let (from, to) = (nodes[boundary], nodes[boundary + 1]);
            if g.pp_node_live(from) != Some(true) || g.pp_node_live(to) != Some(true) {
                // The driver removes a worker with a dead member before any
                // start; never start a hop across one.
                return Ok(());
            }
            let edges = g.flows().edges();
            let side_cap = |nic: &crate::kv_cache::NodeNic, out: bool| -> f64 {
                let side = if out { &nic.tx } else { &nic.rx };
                let protocol = timing.hop_protocol.as_deref().or(nic.default_protocol.as_deref());
                let mut c = edges[side.total].capacity;
                if let Some(e) = protocol.and_then(|p| side.protocols.get(p)) {
                    c = c.min(edges[*e].capacity);
                }
                c
            };
            let tx = g.nic(from).ok_or_else(|| format!("node {from} has no NIC"))?;
            let rx = g.nic(to).ok_or_else(|| format!("node {to} has no NIC"))?;
            side_cap(tx, true)
                .min(side_cap(rx, false))
                .min(timing.hop_flow_cap.unwrap_or(f64::INFINITY))
        };
        if !(rate > 0.0) {
            return Err(format!("PP hop {boundary} of worker {gid}: no link rate at t={now}"));
        }
        let x = timing.hop_latency_s + bytes as f64 / rate;
        let pipe = self.pipe_mut(pool, slot).unwrap();
        pipe.holder[boundary + 1] = Some(seq);
        let b = pipe.batch_mut(seq).unwrap();
        b.at = At::Hopping(boundary);
        b.hop_queued = false;
        self.push(now + x, EventKind::PpHopDone { pool, worker: slot, seq, boundary });
        Ok(())
    }

    /// A hop finished: the sender is free, the receiver computes.
    pub(super) fn pp_hop_done(&mut self, pool: PoolId, slot: usize, seq: u64, boundary: usize) {
        let now = self.current_time;
        let Some(pipe) = self.pipe_mut(pool, slot) else {
            return;
        };
        pipe.holder[boundary] = None;
        let b = pipe.batch_mut(seq).expect("a hopping batch");
        debug_assert_eq!(b.at, At::Hopping(boundary));
        b.at = At::Computing(boundary + 1);
        let at = now + b.tau;
        self.push(at, EventKind::PpStageDone { pool, worker: slot, seq, stage: boundary + 1 });
        self.pp_advance(pool, slot);
    }

    /// A stage computed a batch: hop on, or retire it at the last stage.
    pub(super) fn pp_stage_done(
        &mut self,
        pool: PoolId,
        slot: usize,
        seq: u64,
        stage: usize,
    ) -> (Option<IterationInfo>, Vec<RequestTiming>) {
        let Some(pipe) = self.pipe_mut(pool, slot) else {
            return (None, Vec::new());
        };
        let last = pipe.holder.len() - 1;
        if stage < last {
            pipe.batch_mut(seq).expect("a computing batch").at = At::Computed(stage);
            self.pp_advance(pool, slot);
            return (None, Vec::new());
        }
        pipe.holder[last] = None;
        let head = pipe.batches.pop_front().expect("a batch in flight");
        assert_eq!(head.seq, seq, "PP batches retire in submission order");
        let out = self.pp_retire(pool, slot, head);
        self.pp_advance(pool, slot);
        out
    }

    fn pp_retire(
        &mut self,
        pool: PoolId,
        slot: usize,
        b: Batch,
    ) -> (Option<IterationInfo>, Vec<RequestTiming>) {
        let now = self.current_time;
        let role = self.topology.role_for_pool(pool);
        let w = self.topology.pools[pool].worker_mut(slot);
        let retired = w.scheduler.retire_pp_batch(&b.entries, now);
        if !retired.prefilled.is_empty() {
            w.prefilled.extend(retired.prefilled.iter().cloned());
            w.prefilled_at = now;
        }
        let worker_id = w.id();
        self.committed.extend(retired.tokens.iter().map(|(id, n)| CommittedTokens {
            request_id: id.clone(),
            tokens: *n,
            t_end: now,
        }));
        self.report_first_tokens(pool, slot);
        self.flush_kv_events(pool, slot);
        let timings = self.finish_worker_requests(pool, role, now, retired.completed);
        let progress = retired
            .progress
            .into_iter()
            .map(|(request_id, was_prefill, start, num_tokens, num_output)| RequestProgress {
                request_id,
                was_prefill,
                context_tokens: start,
                num_tokens,
                num_output,
            })
            .collect();
        let info = IterationInfo {
            pool,
            worker: slot,
            worker_id,
            start_time: b.submitted,
            end_time: now,
            iteration_time: now - b.submitted,
            batch_size: b.entries.len(),
            bandwidth_util: b.bandwidth_util,
            flops_util: b.flops_util,
            progress,
        };
        // The FIFO slot reopened and KV may have freed.
        self.pp_wake(pool, slot);
        self.check_draining();
        (Some(info), timings)
    }
}

#[cfg(test)]
mod tests {
    //! docs/design/pp.md §8.3 deterministic stage-event cases and §8.4's
    //! closed-form decode, on a constant pricer (`τ = T/P`) and hop times set
    //! by `λ_hop` and wire bytes.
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
            }
        }

        fn engine(&self) -> Engine {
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
            let timing = PpTiming {
                stages: self.stages,
                depth: self.stages as usize,
                hop_latency_s: self.hop_latency_s,
                hop_flow_cap: None,
                hop_protocol: None,
                wire_bytes_per_row: self.wire_bytes_per_row,
                graph_mode: self.mode,
                capture_sizes: default_capture_sizes(s.max_num_seqs),
            };
            let topo = Topology::aggregated_pp(cluster, base.model.clone(), s, self.stages)
                .unwrap()
                .with_pp_timing(0, timing)
                .unwrap();
            Engine::new(topo)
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
    fn timeout_in_flight_commits_nothing_keeps_timing_and_releases_pins() {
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
        // Pinned by the in-flight batches: no block freed yet.
        assert_eq!(
            e.topology.pools[0].worker(0).scheduler.kv_cache_manager().num_free_blocks(),
            free_before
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
            assert!(o.committed.is_empty() && o.iteration.is_none());
            failed.extend(o.failed);
        }
        assert_eq!(failed.len(), 1);
        let r = &failed[0].request;
        assert_eq!(r.num_output_tokens, committed);
        assert_eq!(r.num_computed_tokens, 0);
    }
}
