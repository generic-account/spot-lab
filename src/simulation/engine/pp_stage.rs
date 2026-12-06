//! SPOTLAB: PP (docs/design/pp.md §3.2, §3.3, §6.1). Stage-event timing of a
//! configured PP pool with more than one stage.
//!
//! One scheduler feeds a FIFO of at most `Q` queue entries (sync V1,
//! `Q = P`; §3.3 A0). The engine loop follows vLLM's
//! `step_with_batch_queue` (§3.3 A1): while the queue has room it forms a
//! batch; an empty formation occupies a zero-duration entry. After a real
//! formation it keeps forming while the queue has room and its oldest entry
//! is a batch in flight; otherwise it consumes the oldest entry, at once
//! for an empty one, else blocking until that batch retires. Arrivals and
//! KV releases during the block wait for the retirement. Each formation is
//! an intent released after the driver settles the timestamp. At submission a batch is priced
//! once on the pool's pp = 1 step pricer as the full traversal `T(b)` and
//! split over the stages by [`StageSplit`]: per stage (default),
//! `τ_s(b) = (n_s/L)·(T(b) − E) + e_s` with AISim's embedding on stage 0
//! and `lm_head` on the last stage as the extras `e_s` (`E = Σ e_s`, so
//! `Σ τ_s = T(b)`), or the equal-stage split `τ_s(b) = T(b)/P`. Each
//! stage runs batches in FIFO order:
//!
//! * stage 0 starts its next compute once its previous send finished;
//! * compute starts, like hop starts, are intents released after the driver
//!   settles the timestamp (§6.2): a hop completion at `t` never commits a
//!   (zero-compute) retirement ahead of a kill or timeout tied at `t`;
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
//!
//! Async V2 (`runner = "async_v2"`, pp.md §3.3 A8): `Q = P + 1`, and every
//! formation is a scheduler step. The loop schedules again after any
//! formation, empty or not, while the queue has room and the step executed
//! or requests remain (vLLM `core.py:750-758`); without requests (or
//! pending finished/aborted ids, which cost one cleanup step) it forms
//! nothing. An empty formation with nothing in flight idles unless a running
//! request only waits for its decode step. V2's sampled-token ring: every
//! step consumes a slot, so stage 0 starts step `T` only after the latest
//! unretired step `S <= T − P` retired whose batch carried a needed sampling
//! row still live at the end of formation `S + P − 1` (zero-time broadcast,
//! labeled).

use std::collections::{BTreeMap, VecDeque};

use serde::Serialize;

use super::*;
use crate::config::{transmitted_rows, CudaGraphMode};
use crate::scheduler::{PpEntry, PpEntryOutcome};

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
    /// How `T(b)` splits over the stages.
    pub split: StageSplit,
}

/// SPOTLAB: PP stage timing (pp.md §3.2). How a batch's full traversal
/// `T(b)` (the pp = 1 price) splits over the `P` stages.
#[derive(Debug, Clone, PartialEq)]
pub enum StageSplit {
    /// `τ_s(b) = T(b) / P` ("equal-stage split").
    Equal,
    /// `τ_s(b) = (n_s / L)·(T(b) − E) + e_s`, `L = Σ n_s`, `E = Σ e_s`:
    /// each stage takes its decoder layers' share of the traversal without
    /// the extras, plus its own extras (AISim's embedding on stage 0, its
    /// `lm_head` on the last stage). `Σ τ_s = T(b)`. Zero extras on equal
    /// layer counts give exactly `T(b) / P`. A traversal shorter than `E`
    /// (an injected analytic `T` only; AISim's `T(b)` contains both ops)
    /// goes to the extras pro rata and leaves the layers nothing.
    PerStage {
        /// Decoder layers per stage `n_s`, stage order.
        layers: Vec<u32>,
        /// Per-stage extras `e_s`, seconds.
        extras_s: Vec<f64>,
    },
}

impl StageSplit {
    fn validate(&self, stages: u32) -> Result<(), String> {
        if let Self::PerStage { layers, extras_s } = self {
            let n = stages as usize;
            if layers.len() != n || extras_s.len() != n {
                return Err(format!(
                    "PP per-stage timing needs {n} layer counts and {n} extras (got {} / {})",
                    layers.len(),
                    extras_s.len()
                ));
            }
            if layers.contains(&0) {
                return Err("PP per-stage timing: every stage needs at least one layer".into());
            }
            if !extras_s.iter().all(|e| e.is_finite() && *e >= 0.0) {
                return Err("PP per-stage extras must be finite and >= 0".into());
            }
        }
        Ok(())
    }

    /// The per-stage compute times `τ_s` of a batch whose full traversal is
    /// `t` seconds.
    pub fn stage_times(&self, stages: u32, t: f64) -> Vec<f64> {
        match self {
            Self::Equal => vec![t / f64::from(stages); stages as usize],
            Self::PerStage { layers, extras_s } => {
                let extras: f64 = extras_s.iter().sum();
                if t < extras {
                    return extras_s.iter().map(|e| e * (t / extras)).collect();
                }
                let body = t - extras;
                let total: u32 = layers.iter().sum();
                layers
                    .iter()
                    .zip(extras_s)
                    .map(|(&n, &e)| {
                        // n/L in lowest terms: equal layer counts give
                        // body·1/P, bit-identical to the equal split.
                        let g = gcd(n, total);
                        body * f64::from(n / g) / f64::from(total / g) + e
                    })
                    .collect()
            }
        }
    }

    /// The manifest label.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Equal => "equal-stage split",
            Self::PerStage { .. } => "per-stage (AISim layers + embedding/lm_head)",
        }
    }
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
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
        self.split.validate(self.stages)
    }

    /// Wire bytes of a batch of `rows` scheduled tokens.
    pub fn wire_bytes(&self, rows: u32) -> u64 {
        u64::from(transmitted_rows(self.graph_mode, &self.capture_sizes, rows))
            * self.wire_bytes_per_row
    }
}

/// One stage's compute of a traced batch.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PpComputeRecord {
    pub stage: usize,
    pub start: f64,
    /// `None`: the worker was removed with the compute in flight.
    pub end: Option<f64>,
}

/// One hop of a traced batch.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PpHopRecord {
    /// Out of stage `boundary` into `boundary + 1`.
    pub boundary: usize,
    pub start: f64,
    /// `None`: the worker was removed with the hop in flight.
    pub end: Option<f64>,
    pub wire_bytes: u64,
}

/// One submitted batch of the stage-event trace.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PpBatchRecord {
    pub pool: PoolId,
    /// The worker's global id (one per PP execution).
    pub worker_id: usize,
    /// The worker's stage count `P` (its layout's metadata is
    /// `PpTrace::pools[&(pool, stages)]`; a shrunk restart has fewer).
    pub stages: u32,
    pub seq: u64,
    pub submit: f64,
    /// Mean per-stage compute time `T(b) / P` (every stage's under the
    /// equal split).
    pub tau: f64,
    /// Per-stage compute times `τ_s` under the per-stage split (absent
    /// under the equal split).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stage_tau: Option<Vec<f64>>,
    /// `(request, attempt, start position, positions)` in batch order.
    pub entries: Vec<(String, u32, u32, u32)>,
    /// Async V2: the batch's scheduler step (absent under sync V1).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<u64>,
    /// Async V2: the batch (seq) whose retirement stage 0 waits for (the
    /// sampled-token ring, pp.md §3.3 A8).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ring_dep: Option<u64>,
    /// Per-stage compute intervals, in start order.
    pub computes: Vec<PpComputeRecord>,
    pub hops: Vec<PpHopRecord>,
    /// Last-stage completion; `None` if the batch was dropped (worker removed).
    pub retire: Option<f64>,
}

/// A request's client-visible token commits in the trace.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct PpRequestRecord {
    pub arrival: f64,
    /// Prompt length, tokens.
    pub prompt_tokens: u32,
    /// Output target (`max_output_tokens`).
    pub output_tokens: u32,
    pub token_times: Vec<f64>,
}

/// One traced PP pool layout's configuration (recorded at the first batch
/// of a worker with that stage count).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PpPoolMeta {
    pub pool: PoolId,
    /// Stages `P`.
    pub stages: u32,
    /// Batch queue depth `Q`.
    pub queue_depth: usize,
    pub max_num_batched_tokens: u32,
    pub max_num_scheduled_tokens: u32,
    pub long_prefill_token_threshold: u32,
    pub max_num_seqs: u32,
    pub block_size: u32,
    /// KV blocks of the tightest rank.
    pub kv_blocks: usize,
    pub hop_latency_s: f64,
    pub wire_bytes_per_row: u64,
    pub graph_mode: CudaGraphMode,
    /// Async V2: the runner (absent under sync V1).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runner: Option<String>,
}

/// The opt-in stage-event trace of every pipelined worker (pp.md §8.3 gate inputs).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct PpTrace {
    /// Keyed by `(pool, P)`: a pool whose replicas restart smaller on
    /// survivors (pp.md §6.5) has one entry per layout it ran.
    pub pools: BTreeMap<(PoolId, u32), PpPoolMeta>,
    pub batches: Vec<PpBatchRecord>,
    pub requests: BTreeMap<String, PpRequestRecord>,
}

/// Where a submitted batch is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum At {
    /// Waiting for stage 0.
    Queued,
    /// Holds this stage; its compute-start intent is queued.
    Ready(usize),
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
    /// Per-stage compute times `τ_s`.
    taus: Vec<f64>,
    wire_bytes: u64,
    submitted: f64,
    at: At,
    /// A hop intent for this batch is queued.
    hop_queued: bool,
    bandwidth_util: f64,
    flops_util: f64,
    /// Index in the engine's trace, when tracing.
    trace: Option<usize>,
    /// Per-stage compute and per-boundary hop `[start, end]` (NaN until set), reported at
    /// retirement (`IterationInfo::pp`; write-only).
    compute_log: Vec<(f64, f64)>,
    hop_log: Vec<(f64, f64)>,
    /// Async V2: the scheduler step that formed this batch (0 under sync).
    step: u64,
    /// Async V2: stage 0 starts this batch only after batch `dep` retired.
    dep: Option<u64>,
    /// Async V2: a sampling entry was live at the end of formation
    /// `step + P − 1`, so step `step + P` waits for this batch.
    ring_live: bool,
}

/// One PP worker's pipeline.
#[derive(Debug)]
pub(crate) struct PpPipe {
    timing: PpTiming,
    next_seq: u64,
    batches: VecDeque<Batch>,
    /// The batch holding each stage.
    holder: Vec<Option<u64>>,
    /// The engine loop's queue, oldest first: `Some(seq)` a batch in
    /// flight, `None` an empty formation (already done).
    slots: VecDeque<Option<u64>>,
    /// A batch-formation intent is queued.
    start_queued: bool,
    /// The loop blocks on the oldest entry, a batch in flight, until it
    /// retires.
    blocked: bool,
    /// Per-pass tables (write-only): requests that finished with entries still in flight, and
    /// how many; those entries retire as wasted (async V2).
    finished_inflight: BTreeMap<String, u32>,
    /// SPOTLAB: PP recovery (b), SpotServe-style re-shard (pp.md §6.5). No new batches form;
    /// the ones in flight run on and retire (the transaction's freeze).
    frozen: bool,
}

impl PpPipe {
    pub(crate) fn new(timing: PpTiming) -> Self {
        let n = timing.stages as usize;
        Self {
            timing,
            next_seq: 0,
            batches: VecDeque::new(),
            holder: vec![None; n],
            slots: VecDeque::new(),
            start_queued: false,
            blocked: false,
            finished_inflight: BTreeMap::new(),
            frozen: false,
        }
    }

    pub(crate) fn in_flight(&self) -> usize {
        self.batches.len()
    }

    /// SPOTLAB: detection delay (arch §8.9). A dead, still-routable worker
    /// ([`Engine::kill_worker_deferred`]) keeps its pipe but never runs
    /// again: its batches were rolled back with the kill.
    pub(crate) fn clear(&mut self) {
        *self = Self::new(self.timing.clone());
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
    /// Start stage `stage`'s compute of batch `seq`.
    Compute {
        pool: PoolId,
        worker: usize,
        seq: u64,
        stage: usize,
    },
}

impl PpStart {
    pub(crate) fn on(&self, pool: PoolId, worker: usize) -> bool {
        match *self {
            PpStart::Batch(p, w)
            | PpStart::Hop { pool: p, worker: w, .. }
            | PpStart::Compute { pool: p, worker: w, .. } => p == pool && w == worker,
        }
    }
}

impl Engine {
    /// Record every pipelined batch, hop and token commit from now on.
    pub fn enable_pp_trace(&mut self) {
        self.pp_trace.get_or_insert_with(PpTrace::default);
    }

    /// The trace recorded so far (tracing continues, from empty).
    pub fn take_pp_trace(&mut self) -> Option<PpTrace> {
        self.pp_trace.as_mut().map(std::mem::take)
    }

    /// SPOTLAB: PP recovery (b), SpotServe-style re-shard (pp.md §6.5). Stop forming batches on
    /// the pipelined PP worker `worker` (the transaction's freeze): batches already submitted run
    /// on and retire; [`Self::pp_quiesced`] turns true once none is in flight. Routing and
    /// admission are the caller's to close (the driver holds the role's submissions).
    pub fn freeze_pp_worker(&mut self, worker: WorkerId) -> Result<(), String> {
        let &(pool, slot) = self
            .topology
            .slot_of
            .get(&worker)
            .ok_or_else(|| format!("no worker {worker} in the topology"))?;
        let pipe = self
            .pipe_mut(pool, slot)
            .ok_or_else(|| format!("worker {worker} is not a live pipelined PP worker"))?;
        pipe.frozen = true;
        // Out of routing, as a drain is, but never removed gracefully: the caller retires it.
        let p = &mut self.topology.pools[pool];
        let was = p.worker(slot).state;
        for m in p.members_of(slot).to_vec() {
            p.worker_mut(m).state = super::WorkerState::Draining;
        }
        if was == super::WorkerState::Active {
            p.refresh_routing();
        }
        Ok(())
    }

    /// SPOTLAB: PP recovery (b). A live worker with stage-event timing (a pipe to freeze).
    pub fn pp_pipelined(&self, worker: WorkerId) -> bool {
        self.topology
            .slot_of
            .get(&worker)
            .is_some_and(|&(pool, slot)| self.pipe(pool, slot).is_some())
    }

    /// SPOTLAB: PP recovery (b). A frozen pipelined worker with no batch in flight.
    pub fn pp_quiesced(&self, worker: WorkerId) -> bool {
        self.topology
            .slot_of
            .get(&worker)
            .and_then(|&(pool, slot)| self.pipe(pool, slot))
            .is_some_and(|pipe| pipe.frozen && pipe.batches.is_empty())
    }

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
    /// one batch-formation intent unless the loop is blocked on its oldest
    /// batch or a formation is already queued.
    pub(super) fn pp_wake(&mut self, pool: PoolId, slot: usize) {
        let Some(pipe) = self.pipe_mut(pool, slot) else {
            return;
        };
        if pipe.start_queued || pipe.blocked || pipe.frozen || pipe.slots.len() >= pipe.timing.depth {
            return;
        }
        pipe.start_queued = true;
        self.pp_batch_starts.push_back(PpStart::Batch(pool, slot));
    }

    /// One step of the engine loop (§3.3 A1): form, price and submit a batch
    /// (or an empty entry), then queue the next formation or block on the
    /// oldest batch.
    pub(super) fn pp_submit(&mut self, pool: PoolId, slot: usize) -> Vec<RequestTiming> {
        let now = self.current_time;
        let role = self.topology.role_for_pool(pool);
        let correction = self.time_correction;
        let Some(pipe) = self.pipe_mut(pool, slot) else {
            return Vec::new();
        };
        pipe.start_queued = false;
        if pipe.blocked || pipe.frozen || pipe.slots.len() >= pipe.timing.depth {
            return Vec::new();
        }
        let stages = pipe.timing.stages;
        let tracing = self.pp_trace.is_some();
        // SPOTLAB: PP package 4. Migration heads freeze before formation.
        if !self.mig.is_empty() {
            self.migration_boundary(pool, &[slot]);
        }
        let w = self.topology.pools[pool].worker_mut(slot);
        let asynch = w.scheduler.pp_is_async();
        if asynch && !w.scheduler.pp_has_requests() {
            // A8: vLLM calls `schedule()` only with requests (no step): the
            // loop consumes its oldest entry or idles.
            let rejected = w.scheduler.pp_take_rejected();
            let timings = self.finish_worker_requests(pool, role, now, rejected);
            self.pp_next_step(pool, slot, false);
            return timings;
        }
        let formed = w.scheduler.form_pp_batch(now);
        let mut submitted = false;
        let mut record = None;
        if formed.entries.is_empty() {
            // A8: a request waiting only for its decode step becomes
            // eligible by stepping, so the async loop keeps an empty entry.
            let gated = asynch && w.scheduler.pp_any_step_gated();
            let pipe = w.pp.as_mut().unwrap();
            if pipe.batches.is_empty() && !gated {
                // Nothing in flight: the loop idles until woken.
                pipe.slots.clear();
            } else {
                pipe.slots.push_back(None);
            }
        } else {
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
            let arrivals: Vec<(String, PpRequestRecord)> = if tracing {
                let running = w.scheduler.running();
                formed
                    .entries
                    .iter()
                    .map(|(i, e)| {
                        let r = &running[*i];
                        (e.request_id.clone(), PpRequestRecord {
                            arrival: r.arrival_time,
                            prompt_tokens: r.num_prompt_tokens,
                            output_tokens: r.max_output_tokens,
                            token_times: Vec::new(),
                        })
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let meta = tracing.then(|| {
                let c = w.scheduler.config();
                let pipe = w.pp.as_ref().unwrap();
                PpPoolMeta {
                    pool,
                    stages: pipe.timing.stages,
                    queue_depth: pipe.timing.depth,
                    max_num_batched_tokens: c.max_num_batched_tokens,
                    max_num_scheduled_tokens: c
                        .pipeline
                        .max_num_scheduled_tokens
                        .unwrap_or(c.max_num_batched_tokens)
                        .min(c.max_num_batched_tokens),
                    long_prefill_token_threshold: c.long_prefill_token_threshold,
                    max_num_seqs: c.max_num_seqs,
                    block_size: c.block_size,
                    kv_blocks: w.scheduler.kv_cache_manager().total_blocks(),
                    hop_latency_s: pipe.timing.hop_latency_s,
                    wire_bytes_per_row: pipe.timing.wire_bytes_per_row,
                    graph_mode: pipe.timing.graph_mode,
                    runner: asynch.then(|| "async_v2".to_string()),
                }
            });
            w.scheduler.submit_pp_batch(&formed.entries, now);
            let rows: u32 = formed.entries.iter().map(|(_, e)| e.tokens).sum();
            let worker_id = w.global_id;
            let pipe = w.pp.as_mut().unwrap();
            let seq = pipe.next_seq;
            pipe.next_seq += 1;
            let wire_bytes = pipe.timing.wire_bytes(rows);
            let tau = t / f64::from(stages);
            let taus = pipe.timing.split.stage_times(stages, t);
            // A8: V2's sampled-token ring. Every step consumes its slot,
            // zero-row steps included, so stage 0 waits for the latest
            // unretired step S <= T − P with a live needed row.
            let dep = if asynch {
                pipe.batches
                    .iter()
                    .filter(|b| b.step + u64::from(stages) <= formed.step && b.ring_live)
                    .max_by_key(|b| b.step)
                    .map(|b| b.seq)
            } else {
                None
            };
            if tracing {
                record = Some((
                    PpBatchRecord {
                        pool,
                        worker_id,
                        stages: pipe.timing.stages,
                        seq,
                        submit: now,
                        tau,
                        stage_tau: matches!(pipe.timing.split, StageSplit::PerStage { .. })
                            .then(|| taus.clone()),
                        entries: formed
                            .entries
                            .iter()
                            .map(|(_, e)| (e.request_id.clone(), e.attempt, e.start, e.tokens))
                            .collect(),
                        step: asynch.then_some(formed.step),
                        ring_dep: dep,
                        computes: Vec::new(),
                        hops: Vec::new(),
                        retire: None,
                    },
                    arrivals,
                    meta,
                ));
            }
            pipe.slots.push_back(Some(seq));
            pipe.batches.push_back(Batch {
                seq,
                entries: formed.entries.into_iter().map(|(_, e)| e).collect(),
                taus,
                wire_bytes,
                submitted: now,
                at: At::Queued,
                hop_queued: false,
                bandwidth_util: bw,
                flops_util: fl,
                trace: None,
                compute_log: vec![(f64::NAN, f64::NAN); stages as usize],
                hop_log: vec![(f64::NAN, f64::NAN); stages as usize - 1],
                step: formed.step,
                dep,
                ring_live: false,
            });
            submitted = true;
        }
        if asynch && formed.step + 1 > u64::from(stages) {
            // A8: whether step `formed.step + 1` waits for the batch formed
            // P − 1 steps ago: frees known by the end of this formation reach
            // the workers before that step consumes its ring slot.
            let target = formed.step + 1 - u64::from(stages);
            let w = self.topology.pools[pool].worker(slot);
            let live = w
                .pp
                .as_ref()
                .unwrap()
                .batches
                .iter()
                .find(|b| b.step == target)
                .map(|b| w.scheduler.pp_any_sampler_live(&b.entries));
            if let Some(live) = live {
                let pipe = self.pipe_mut(pool, slot).unwrap();
                pipe.batches.iter_mut().find(|b| b.step == target).unwrap().ring_live = live;
            }
        }
        if let (Some((rec, arrivals, meta)), Some(trace)) = (record, self.pp_trace.as_mut()) {
            if let Some(meta) = meta {
                trace.pools.entry((pool, meta.stages)).or_insert(meta);
            }
            for (id, r) in arrivals {
                trace.requests.entry(id).or_insert(r);
            }
            trace.batches.push(rec);
            let k = trace.batches.len() - 1;
            if let Some(b) = self.pipe_mut(pool, slot).and_then(|p| p.batches.back_mut()) {
                b.trace = Some(k);
            }
        }
        self.flush_kv_events(pool, slot);
        let timings = self.finish_worker_requests(pool, role, now, formed.completed);
        if submitted {
            self.pp_advance(pool, slot);
        }
        self.pp_next_step(pool, slot, submitted);
        timings
    }

    /// After a formation: keep forming while the queue has room and its
    /// oldest entry is in flight (after a real batch only); else consume
    /// the oldest entry, at once if empty, else block on it.
    fn pp_next_step(&mut self, pool: PoolId, slot: usize, submitted: bool) {
        let (asynch, has_requests) = match self.pipe(pool, slot) {
            Some(_) => {
                let s = &self.topology.pools[pool].worker(slot).scheduler;
                (s.pp_is_async(), s.pp_has_requests())
            }
            None => return,
        };
        let Some(pipe) = self.pipe_mut(pool, slot) else {
            return;
        };
        if pipe.slots.is_empty() {
            return; // idle
        }
        let head_in_flight = matches!(pipe.slots.front(), Some(Some(_)));
        if asynch {
            // A8 (vLLM `core.py:750-767`): schedule again while the queue has
            // room and the step executed or requests remain; else consume the
            // oldest entry.
            if pipe.slots.len() < pipe.timing.depth && (submitted || has_requests) {
                self.pp_wake(pool, slot);
            } else if head_in_flight {
                pipe.blocked = true;
            } else {
                pipe.slots.pop_front();
                self.pp_wake(pool, slot);
            }
            return;
        }
        if submitted && pipe.slots.len() < pipe.timing.depth && head_in_flight {
            self.pp_wake(pool, slot);
        } else if head_in_flight {
            pipe.blocked = true;
        } else {
            pipe.slots.pop_front();
            self.pp_wake(pool, slot);
        }
    }

    /// Start every compute that is ready and queue every hop that is ready.
    fn pp_advance(&mut self, pool: PoolId, slot: usize) {
        let mut hops = Vec::new();
        let Some(pipe) = self.pipe_mut(pool, slot) else {
            return;
        };
        let last = pipe.holder.len() - 1;
        if pipe.holder[0].is_none() {
            if let Some(i) = pipe.batches.iter().position(|b| b.at == At::Queued) {
                // A8: the sampled-token ring (async V2 only; sync has no dep).
                let ready = pipe.batches[i]
                    .dep
                    .is_none_or(|d| !pipe.batches.iter().any(|x| x.seq == d));
                if ready {
                    let b = &mut pipe.batches[i];
                    b.at = At::Ready(0);
                    pipe.holder[0] = Some(b.seq);
                    hops.push(PpStart::Compute { pool, worker: slot, seq: b.seq, stage: 0 });
                }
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
        self.pp_batch_starts.extend(hops);
    }

    /// Release a queued compute start: stage `stage` computes batch `seq`
    /// for `τ_s`.
    pub(super) fn pp_start_compute(&mut self, pool: PoolId, slot: usize, seq: u64, stage: usize) {
        let now = self.current_time;
        let Some(pipe) = self.pipe_mut(pool, slot) else {
            return;
        };
        let Some(b) = pipe.batch_mut(seq) else {
            return;
        };
        if b.at != At::Ready(stage) {
            return;
        }
        b.at = At::Computing(stage);
        b.compute_log[stage].0 = now;
        let at = now + b.taus[stage];
        if let (Some(k), Some(trace)) = (b.trace, self.pp_trace.as_mut()) {
            trace.batches[k].computes.push(PpComputeRecord { stage, start: now, end: None });
        }
        self.push(at, EventKind::PpStageDone { pool, worker: slot, seq, stage });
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
        b.hop_log[boundary].0 = now;
        if let (Some(k), Some(trace)) = (b.trace, self.pp_trace.as_mut()) {
            trace.batches[k].hops.push(PpHopRecord {
                boundary,
                start: now,
                end: None,
                wire_bytes: bytes,
            });
        }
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
        b.hop_log[boundary].1 = now;
        b.at = At::Ready(boundary + 1);
        if let (Some(k), Some(trace)) = (b.trace, self.pp_trace.as_mut()) {
            if let Some(h) = trace.batches[k].hops.iter_mut().rev().find(|h| h.boundary == boundary) {
                h.end = Some(now);
            }
        }
        self.pp_batch_starts.push_back(PpStart::Compute {
            pool,
            worker: slot,
            seq,
            stage: boundary + 1,
        });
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
        let now = self.current_time;
        let Some(pipe) = self.pipe_mut(pool, slot) else {
            return (None, Vec::new());
        };
        let trace_k = pipe.batch_mut(seq).and_then(|b| b.trace);
        if let (Some(k), Some(trace)) = (trace_k, self.pp_trace.as_mut()) {
            if let Some(c) = trace.batches[k].computes.iter_mut().rev().find(|c| c.stage == stage) {
                c.end = Some(now);
            }
        }
        let pipe = self.pipe_mut(pool, slot).unwrap();
        if let Some(b) = pipe.batch_mut(seq) {
            b.compute_log[stage].1 = now;
        }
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
        let asynch = w.scheduler.pp_is_async();
        let mut retired = w.scheduler.retire_pp_batch(&b.entries, now);
        // Per-pass tables (write-only): the per-entry outcomes and the requests finished now.
        let retired_outcomes = std::mem::take(&mut retired.outcomes);
        let retired_completed: Vec<String> = retired.completed.iter().map(|r| r.request_id.clone()).collect();
        // SPOTLAB: PP package 4. A NIXL prefill replica's tokens are internal.
        Self::pd_strip_prefill_outputs(role, &mut retired);
        if !retired.prefilled.is_empty() {
            w.prefilled.extend(retired.prefilled.iter().cloned());
            w.prefilled_at = now;
        }
        let worker_id = w.id();
        // The loop consumes the retired batch's entry and steps again.
        if let Some(pipe) = w.pp.as_mut() {
            if let Some(i) = pipe.slots.iter().position(|s| *s == Some(b.seq)) {
                pipe.slots.remove(i);
            }
            pipe.blocked = false;
        }
        if let Some(trace) = self.pp_trace.as_mut() {
            if let Some(k) = b.trace {
                trace.batches[k].retire = Some(now);
            }
            for (id, n) in &retired.tokens {
                let r = trace.requests.entry(id.clone()).or_default();
                r.token_times.extend(std::iter::repeat(now).take(*n as usize));
            }
        }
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
            .collect::<Vec<RequestProgress>>();
        // Entries whose attempt was not live at retirement (schemas §6.7.9): stale (preempted in
        // flight; a sampled token may still be delivered), wasted (async V2: the request finished
        // with this entry still in flight) or cancelled.
        let mut dropped = Vec::new();
        let pipe = self.topology.pools[pool].worker_mut(slot).pp.as_mut();
        for (e, o) in b.entries.iter().zip(&retired_outcomes) {
            let (end, out) = match *o {
                PpEntryOutcome::Live => continue,
                PpEntryOutcome::Stale { delivered } => (PassEntryEnd::Stale, delivered),
                PpEntryOutcome::Gone => {
                    let wasted = pipe.as_ref().is_some_and(|p| p.finished_inflight.contains_key(&e.request_id));
                    (if wasted { PassEntryEnd::Wasted } else { PassEntryEnd::Cancelled }, 0)
                }
            };
            dropped.push((
                RequestProgress {
                    request_id: e.request_id.clone(),
                    was_prefill: e.prefill,
                    context_tokens: e.start,
                    num_tokens: e.tokens,
                    num_output: out,
                },
                end,
            ));
        }
        if let Some(p) = pipe {
            // Wasted entries consume the count; a request that finished now with later entries
            // still in flight starts one.
            for (e, o) in b.entries.iter().zip(&retired_outcomes) {
                if *o == PpEntryOutcome::Gone {
                    if let Some(n) = p.finished_inflight.get_mut(&e.request_id) {
                        *n -= 1;
                        if *n == 0 {
                            p.finished_inflight.remove(&e.request_id);
                        }
                    }
                }
            }
            for id in &retired_completed {
                let n = p.batches.iter().filter(|x| x.entries.iter().any(|e| &e.request_id == id)).count() as u32;
                if n > 0 {
                    p.finished_inflight.insert(id.clone(), n);
                }
            }
        }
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
            dropped,
            stages: Some(Box::new(PassStageTimes {
                seq: b.seq,
                step: asynch.then_some(b.step),
                taus: b.taus,
                compute: b.compute_log,
                hops: b.hop_log,
                wire_bytes: b.wire_bytes,
            })),
        };
        // SPOTLAB: PP package 4. Completed prefills leave for their hand-off;
        // migration heads freeze at this boundary.
        self.pd_hand_off_pp(pool, slot);
        if !self.mig.is_empty() {
            self.migration_boundary(pool, &[slot]);
        }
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
            let mut sch = Scheduler::new(c, kv);
            sch.enable_pp(2);
            w.scheduler = sch;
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
        assert!(ends.iter().any(|(id, k, n)| id == "b" && *k == PassEntryEnd::Stale && *n == 1), "{ends:?}");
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
            assert!(o.committed.is_empty() && o.iteration.is_none());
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
        assert!(!e.pp_batches_in_flight());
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
        let outstanding = |e: &Engine, slot: usize| e.topology.pools[0].worker(slot).scheduler.pp_outstanding();
        let hbm = |e: &Engine, w: WorkerId| {
            let s = e.hbm_pool_stats().remove(0).workers.into_iter().find(|s| s.worker == w.0).unwrap();
            (s.active_or_reserved_bytes, s.resident_prefix_bytes)
        };
        let mut committed = 0u32;
        while !(committed >= 6 && e.pp_batches_in_flight() && outstanding(&e, 0).0 > 0) {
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
        assert!(!e.topology.pools[0].worker(0).scheduler.pp_has_requests());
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
        assert_eq!(e.topology.pools[0].worker(e.topology.slot_of[&w].1).scheduler.pp_outstanding(), (0, 0));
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
}
