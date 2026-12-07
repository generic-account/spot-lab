//! Convergence spec §2(b): one batch executor ([`BatchPipe`]) per replica leader, for every pool
//! and every pipeline depth `P` (`P = 1` is the one-stage case).
//!
//! The engine loop follows vLLM V1's `step_with_batch_queue`: one scheduler feeds a FIFO of at
//! most `Q` queue entries (`Q = 1` sync `P = 1`, `2` async `P = 1`, `P` sync PP, `P + 1` async
//! V2). While the queue has room it forms a batch; an empty formation occupies a zero-duration
//! entry when batches are in flight. After a real formation it keeps forming while the queue has
//! room and its oldest entry is a batch in flight; otherwise it consumes the oldest entry, at once
//! for an empty one, else blocking until that batch retires. Outputs commit at retirement
//! (`Scheduler::retire_batch`); a kill drops in-flight batches and rewinds to the retired
//! frontier.
//!
//! Every formation ("Form") first runs the boundary hooks (`remove_cancelled`, then
//! `migration_boundary`), whether inline-chained or flushed (stepping rule 4).
//!
//! Two timelines:
//!
//! * [`Timeline::Pass`] (`P = 1`): a batch occupies the replica for its priced time `t`; its one
//!   engine event, `BatchRetire`, fires at `max(now, busy_until) + t`. Retirement chains
//!   retire → form → submit inline when no same-time engine event is queued and the external
//!   fence is past `now`; otherwise it queues a `StartIntent::Form` (stepping rules 1–3).
//! * [`Timeline::Stages`] (`P >= 2`, docs/design/pp.md §3.2, §3.3, §6.1): a batch's full
//!   traversal `T(b)`, priced once at submission on the pool's `pp = 1` pricer, splits over the
//!   stages by [`StageSplit`]. Each stage runs batches in FIFO order: stage 0 starts its next
//!   compute once its previous send finished; compute and hop starts are intents released after
//!   the driver settles the timestamp (§6.2); a stage holds a batch from the start of the hop
//!   into it until its own outgoing hop finishes (or its compute, on the last stage); a hop
//!   starts when the sender has computed the batch and the receiver is free, taking
//!   `x = λ_hop + wire_bytes / r_link` at the settled NIC caps of both members; batches retire in
//!   submission order at their last-stage completion. The receive-side TP all-gather is
//!   zero-time (labeled for TP > 1).
//!
//! Async V2 (`runner = "async_v2"`, pp.md §3.3 A8): every formation is a scheduler step. The
//! loop schedules again after any formation, empty or not, while the queue has room and the step
//! executed or requests remain; without requests it forms nothing. V2's sampled-token ring:
//! stage 0 starts step `T` only after the latest unretired step `S <= T − P` retired whose batch
//! carried a needed sampling row still live at the end of formation `S + P − 1`.
//!
//! SGLang `overlap_schedule` (`P = 1` only): the first tokens a batch produces are reported and
//! committed at the end of the next batch when one is submitted, else at once; a kill commits
//! them at the kill (stepping rule 6).

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use serde::Serialize;

use super::*;
use crate::config::{transmitted_rows, AsyncStop, CudaGraphMode};
use crate::scheduler::{BatchEntry, EntryOutcome, FormOptions, FormedBatch, RetiredBatch, SpecCommit};

// ---------------------------------------------------------------------------------------------
// §2(b) types

#[derive(Debug, Clone, PartialEq)]
pub enum Timeline {
    /// P = 1: single `EventKind::BatchRetire` per pass; zero hop/stage events.
    Pass,
    /// P >= 2: per-stage compute and inter-stage hop events.
    Stages(StageTiming),
}

/// Stage timing of a pipelined replica with `stages >= 2` (resolved by the caller from the
/// pinned engine and the instance network). Renamed from `PpTiming`; the queue depth moved to
/// [`PipeConfig::queue_depth`].
#[derive(Debug, Clone, PartialEq)]
pub struct StageTiming {
    pub stages: u32,
    /// Fixed per-hop latency `λ_hop`, seconds.
    pub hop_latency_s: f64,
    /// Per-hop rate cap (single flow × streams × TP), bytes/s.
    pub hop_flow_cap: Option<f64>,
    /// NIC protocol sub-cap a hop crosses at both ends (`None`: each NIC's default protocol,
    /// else its total only).
    pub hop_protocol: Option<String>,
    /// Bytes per transmitted row across the TP ranks' slices.
    pub wire_bytes_per_row: u64,
    pub graph_mode: CudaGraphMode,
    /// Captured batch sizes, ascending.
    pub capture_sizes: Vec<u32>,
    /// How `T(b)` splits over the stages.
    pub split: StageSplit,
}

impl StageTiming {
    pub fn validate(&self) -> Result<(), String> {
        if self.stages < 2 {
            return Err(format!("stage timing needs at least two stages (got {})", self.stages));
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
        u64::from(transmitted_rows(self.graph_mode, &self.capture_sizes, rows)) * self.wire_bytes_per_row
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueMode {
    Sync,
    AsyncV2 { stop: AsyncStop },
}

#[derive(Debug, Clone, PartialEq)]
pub struct PipeConfig {
    pub timeline: Timeline,
    /// Q = 1 (sync P=1), 2 (async P=1), P (sync PP), P+1 (async V2).
    pub queue_depth: usize,
    pub mode: QueueMode,
}

/// A start released after the driver's settlement phase (replaces `PpStart`). Executed directly
/// by [`Engine::flush_next_start`] (or `step`'s self-flush) without extra heap events.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StartIntent {
    Form { pool: PoolId, leader: usize },
    Compute { pool: PoolId, leader: usize, seq: u64, stage: usize },
    Hop { pool: PoolId, leader: usize, seq: u64, boundary: usize },
}

impl StartIntent {
    pub(crate) fn on(&self, pool: PoolId, leader: usize) -> bool {
        match *self {
            StartIntent::Form { pool: p, leader: l }
            | StartIntent::Compute { pool: p, leader: l, .. }
            | StartIntent::Hop { pool: p, leader: l, .. } => p == pool && l == leader,
        }
    }
}

/// Perf-gate counter: at P = 1, `pass_events <= passes_retired` (spin = 0).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PassEventStats {
    /// Engine events popped for batch execution (`BatchRetire`, `StageDone`, `HopDone`).
    /// `WorkerWake` events are not counted.
    pub pass_events: u64,
    /// Non-empty batches retired.
    pub passes_retired: u64,
}

/// SPOTLAB: per-pass tables (schemas §6.7.9). Stage times of one retired batch (renamed from
/// `PpPassTimes`): `P = 1` has one stage with `taus = [iter_time]`, `compute = [(start, end)]`
/// and no hops.
#[derive(Debug, Clone, PartialEq)]
pub struct PassStageTimes {
    /// Submission sequence on the worker.
    pub seq: u64,
    /// Async V2: the scheduler step that formed the batch (`None` under sync V1). Zero-row steps
    /// form no batch, so they are the gaps in the steps of a worker's passes.
    pub step: Option<u64>,
    /// Planned per-stage compute times `τ_s`.
    pub taus: Vec<f64>,
    /// Per-stage compute `[start, end]`.
    pub compute: Vec<(f64, f64)>,
    /// Per-boundary hop `[start, end]` out of stage `s`.
    pub hops: Vec<(f64, f64)>,
    /// Bytes of each hop across the TP slices.
    pub wire_bytes: u64,
}

/// Legacy name of [`PassStageTimes`].
pub type PpPassTimes = PassStageTimes;

/// Legacy stage-timing input of [`Topology::with_pp_timing`] and [`PpVariant`]: a
/// [`StageTiming`] plus its queue depth `Q` (kept so the `spotlab` crate builds unchanged; the
/// engine runs [`PipeConfig`]).
#[derive(Debug, Clone, PartialEq)]
pub struct PpTiming {
    pub stages: u32,
    /// Batch queue depth `Q`.
    pub depth: usize,
    pub hop_latency_s: f64,
    pub hop_flow_cap: Option<f64>,
    pub hop_protocol: Option<String>,
    pub wire_bytes_per_row: u64,
    pub graph_mode: CudaGraphMode,
    pub capture_sizes: Vec<u32>,
    pub split: StageSplit,
}

impl PpTiming {
    pub fn validate(&self) -> Result<(), String> {
        if self.stages < 2 || self.depth < self.stages as usize {
            return Err(format!(
                "PP timing needs at least two stages and depth >= stages (got {} / {})",
                self.stages, self.depth
            ));
        }
        self.stage_timing().validate()
    }

    /// The stage timing, without the queue depth.
    pub fn stage_timing(&self) -> StageTiming {
        StageTiming {
            stages: self.stages,
            hop_latency_s: self.hop_latency_s,
            hop_flow_cap: self.hop_flow_cap,
            hop_protocol: self.hop_protocol.clone(),
            wire_bytes_per_row: self.wire_bytes_per_row,
            graph_mode: self.graph_mode,
            capture_sizes: self.capture_sizes.clone(),
            split: self.split.clone(),
        }
    }

    /// Wire bytes of a batch of `rows` scheduled tokens.
    pub fn wire_bytes(&self, rows: u32) -> u64 {
        self.stage_timing().wire_bytes(rows)
    }
}

/// SPOTLAB: PP stage timing (pp.md §3.2). How a batch's full traversal `T(b)` (the pp = 1 price)
/// splits over the `P` stages.
#[derive(Debug, Clone, PartialEq)]
pub enum StageSplit {
    /// `τ_s(b) = T(b) / P` ("equal-stage split").
    Equal,
    /// `τ_s(b) = (n_s / L)·(T(b) − E) + e_s`, `L = Σ n_s`, `E = Σ e_s`: each stage takes its
    /// decoder layers' share of the traversal without the extras, plus its own extras (AISim's
    /// embedding on stage 0, its `lm_head` on the last stage). `Σ τ_s = T(b)`. Zero extras on
    /// equal layer counts give exactly `T(b) / P`. A traversal shorter than `E` (an injected
    /// analytic `T` only) goes to the extras pro rata and leaves the layers nothing.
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

    /// The per-stage compute times `τ_s` of a batch whose full traversal is `t` seconds.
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
                        // n/L in lowest terms: equal layer counts give body·1/P, bit-identical
                        // to the equal split.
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

// ---------------------------------------------------------------------------------------------
// Stage-event trace (pp.md §8.3 gate inputs; `Timeline::Stages` only)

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
    /// The worker's stage count `P` (its layout's metadata is `PpTrace::pools[&(pool, stages)]`).
    pub stages: u32,
    pub seq: u64,
    pub submit: f64,
    /// Mean per-stage compute time `T(b) / P`.
    pub tau: f64,
    /// Per-stage compute times `τ_s` under the per-stage split (absent under the equal split).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stage_tau: Option<Vec<f64>>,
    /// `(request, attempt, start position, positions)` in batch order.
    pub entries: Vec<(String, u32, u32, u32)>,
    /// Async V2: the batch's scheduler step (absent under sync V1).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<u64>,
    /// Async V2: the batch (seq) whose retirement stage 0 waits for (the sampled-token ring).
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

/// One traced pipelined layout's configuration (recorded at the first batch of a worker with
/// that stage count).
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

/// The opt-in stage-event trace of every pipelined worker.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct PpTrace {
    /// Keyed by `(pool, P)`: a pool whose replicas restart smaller has one entry per layout.
    pub pools: BTreeMap<(PoolId, u32), PpPoolMeta>,
    pub batches: Vec<PpBatchRecord>,
    pub requests: BTreeMap<String, PpRequestRecord>,
}

// ---------------------------------------------------------------------------------------------
// The executor

/// Where a submitted batch is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum At {
    /// Waiting for stage 0 (`Stages`), or executing / queued on the replica (`Pass`).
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
    /// Entries in member (rank) order.
    entries: Vec<BatchEntry>,
    /// One per entry when the pool speculates; empty otherwise.
    spec: Vec<SpecCommit>,
    /// Per-stage compute times `τ_s` (`Stages`; empty under `Pass`, whose one time is `tau`).
    taus: Vec<f64>,
    /// The batch's whole compute time `t`.
    tau: f64,
    wire_bytes: u64,
    /// `Pass`: when the replica starts executing it (`max(submitted, busy_until)`).
    start: f64,
    at: At,
    /// A hop intent for this batch is queued.
    hop_queued: bool,
    bandwidth_util: f64,
    flops_util: f64,
    /// Index in the engine's trace, when tracing.
    trace: Option<usize>,
    /// Per-stage compute and per-boundary hop `[start, end]` (NaN until set).
    compute_log: Vec<(f64, f64)>,
    hop_log: Vec<(f64, f64)>,
    /// Async V2: the scheduler step that formed this batch (0 under sync).
    step: u64,
    /// Async V2: stage 0 starts this batch only after batch `dep` retired.
    dep: Option<u64>,
    /// Async V2: a sampling entry was live at the end of formation `step + P − 1`.
    ring_live: bool,
    /// SGLang overlap: the previous batch's first tokens `(member, request, tokens)`, reported
    /// and committed when this batch retires.
    deferred: Vec<(usize, String, u32)>,
}

/// One replica leader's batch executor.
#[derive(Debug)]
pub(crate) struct BatchPipe {
    cfg: PipeConfig,
    next_seq: u64,
    batches: VecDeque<Batch>,
    /// `Stages`: the batch holding each stage.
    holder: Vec<Option<u64>>,
    /// The engine loop's queue, oldest first: `Some(seq)` a batch in flight, `None` an empty
    /// formation (already done).
    slots: VecDeque<Option<u64>>,
    /// A `StartIntent::Form` for this pipe is queued (or a Form is running: wakes absorbed).
    start_queued: bool,
    /// The loop blocks on the oldest entry, a batch in flight, until it retires.
    blocked: bool,
    /// No new batches form; the ones in flight run on and retire.
    frozen: bool,
    /// `Pass`: when the replica finishes its last submitted batch.
    busy_until: f64,
    /// A `WorkerWake` is armed (DP spin, preempt-only re-wake): wakes before it are absorbed.
    wake_at: Option<f64>,
    /// Per-pass tables: requests that finished with entries still in flight, and how many.
    finished_inflight: BTreeMap<String, u32>,
    /// SGLang overlap: first tokens produced by the last retired batch, waiting for the next
    /// formation `(member, request, tokens)`.
    deferred_first_tokens: Vec<(usize, String, u32)>,
}

impl BatchPipe {
    pub(crate) fn new(cfg: PipeConfig) -> Self {
        let n = match &cfg.timeline {
            Timeline::Pass => 1,
            Timeline::Stages(t) => t.stages as usize,
        };
        Self {
            cfg,
            next_seq: 0,
            batches: VecDeque::new(),
            holder: vec![None; n],
            slots: VecDeque::new(),
            start_queued: false,
            blocked: false,
            frozen: false,
            busy_until: 0.0,
            wake_at: None,
            finished_inflight: BTreeMap::new(),
            deferred_first_tokens: Vec::new(),
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn config(&self) -> &PipeConfig {
        &self.cfg
    }

    pub(crate) fn in_flight(&self) -> usize {
        self.batches.len()
    }

    pub(crate) fn is_stages(&self) -> bool {
        matches!(self.cfg.timeline, Timeline::Stages(_))
    }

    fn stages(&self) -> u32 {
        match &self.cfg.timeline {
            Timeline::Pass => 1,
            Timeline::Stages(t) => t.stages,
        }
    }

    fn asynch(&self) -> bool {
        matches!(self.cfg.mode, QueueMode::AsyncV2 { .. })
    }

    /// Whether a Form may run now (queue room, not blocked or frozen).
    fn can_form(&self) -> bool {
        !self.blocked && !self.frozen && self.slots.len() < self.cfg.queue_depth
    }

    /// Whether a wake should queue a Form.
    fn wakeable(&self) -> bool {
        !self.start_queued && self.wake_at.is_none() && self.can_form()
    }

    /// Drop every batch (a kill): the requests were rewound with the worker.
    pub(crate) fn clear(&mut self) {
        let frozen = self.frozen;
        *self = Self::new(self.cfg.clone());
        self.frozen = frozen;
    }

    fn batch_mut(&mut self, seq: u64) -> Option<&mut Batch> {
        self.batches.iter_mut().find(|b| b.seq == seq)
    }

    /// Every SGLang deferred first token, attached to a batch in flight or not.
    fn take_all_deferred(&mut self) -> Vec<(usize, String, u32)> {
        let mut out = std::mem::take(&mut self.deferred_first_tokens);
        for b in self.batches.iter_mut() {
            out.append(&mut b.deferred);
        }
        out
    }

    fn forget_deferred(&mut self, id: &str) -> Option<(usize, u32)> {
        let mut found = None;
        let mut take = |v: &mut Vec<(usize, String, u32)>| {
            if let Some(k) = v.iter().position(|(_, r, _)| r == id) {
                let (m, _, n) = v.remove(k);
                found = Some((m, n));
            }
        };
        take(&mut self.deferred_first_tokens);
        for b in self.batches.iter_mut() {
            take(&mut b.deferred);
        }
        found
    }
}

/// One formed member batch: `(member position, formed)`.
type MemberForm = (usize, FormedBatch);

/// Per-pass buffers reused across passes (perf: the P = 1 hot path allocates nothing it can
/// recycle). Each user takes what it needs with `mem::take` and puts it back cleared.
#[derive(Debug, Default)]
pub(crate) struct PassScratch {
    /// Member lists, a stack (formation and retirement may nest).
    members: Vec<Vec<usize>>,
    formed: Vec<MemberForm>,
    spare_formed: Vec<FormedBatch>,
    spare_entries: Vec<Vec<BatchEntry>>,
    retired: RetiredBatch,
    committed: Vec<(usize, Arc<str>, u32)>,
    prefilled: Vec<(usize, Arc<str>)>,
    completed: Vec<Request>,
    outcomes: Vec<EntryOutcome>,
    items: Vec<(usize, usize, u32, bool)>,
    /// Pricing's request references, parked empty between passes.
    refs: Vec<&'static Request>,
    cost_tokens: Vec<u32>,
    was_prefill: Vec<bool>,
}

/// An emptied reference buffer under another lifetime, keeping its allocation (in-place
/// collect of an empty `Vec` into a same-layout element type).
fn relifetime<'a, 'b>(mut v: Vec<&'a Request>) -> Vec<&'b Request> {
    v.clear();
    v.into_iter().map(|_| unreachable!("emptied")).collect()
}

/// A replica's member slots: one (no allocation) or a recycled list.
enum MemberList {
    One(usize),
    Many(Vec<usize>),
}

impl std::ops::Deref for MemberList {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        match self {
            MemberList::One(m) => std::slice::from_ref(m),
            MemberList::Many(v) => v,
        }
    }
}

impl Engine {
    /// `leader`'s replica members, in a recycled buffer ([`Self::put_members`] it back).
    fn take_members(&mut self, pool: PoolId, leader: usize) -> MemberList {
        match self.topology.pools[pool].members_of(leader) {
            [one] => MemberList::One(*one),
            many => {
                let mut m = self.scratch.members.pop().unwrap_or_default();
                m.clear();
                m.extend_from_slice(many);
                MemberList::Many(m)
            }
        }
    }

    fn put_members(&mut self, m: MemberList) {
        if let MemberList::Many(v) = m {
            self.scratch.members.push(v);
        }
    }
}

impl Engine {
    // -----------------------------------------------------------------------------------------
    // Public executor surface (§2(b))

    /// Stepping rule 1: the earliest pending external event time, excluding the engine's own
    /// pending starts (`None` = +∞, the default).
    pub fn set_external_fence(&mut self, t_ext: Option<f64>) {
        self.external_fence = t_ext;
    }

    /// The fence last set by [`Self::set_external_fence`].
    pub fn external_fence(&self) -> Option<f64> {
        self.external_fence
    }

    pub fn has_pending_starts(&self) -> bool {
        !self.pending_starts.is_empty()
    }

    /// Whether any live replica has a submitted batch still in flight.
    pub fn has_batches_in_flight(&self) -> bool {
        self.topology
            .pools
            .iter()
            .any(|p| p.live().any(|w| w.pipe.as_ref().is_some_and(|pp| pp.in_flight() > 0)))
    }

    /// Execute one settled [`StartIntent`] at the current time (no heap round-trip). `Ok(None)`
    /// when no start is pending; otherwise `Some(outcome)`, possibly empty.
    pub fn flush_next_start(&mut self) -> Result<Option<StepOutcome>, String> {
        if self.pending_starts.is_empty() {
            return Ok(None);
        }
        let now = self.current_time;
        self.run_next_start()?;
        Ok(Some(self.finish_step(StepOutcome::new(now, StepKind::Iteration))?))
    }

    /// Engine-event counts of the perf gate.
    pub fn pass_event_stats(&self) -> PassEventStats {
        self.pass_stats
    }

    /// Report [`IterationInfo::stages`] for `P = 1` passes too (the driver's `--passes`).
    /// Pipelined (`P >= 2`) passes always carry it.
    pub fn set_record_pass_stages(&mut self, on: bool) {
        self.record_pass_stages = on;
    }

    /// Stop forming new batches on `worker` (any P): routing closes as for a drain (the caller
    /// retires it), in-flight batches run on and retire, then [`Self::worker_quiesced`].
    pub fn freeze_worker(&mut self, worker: WorkerId) -> Result<(), String> {
        let &(pool, slot) = self
            .topology
            .slot_of
            .get(&worker)
            .ok_or_else(|| format!("no worker {worker} in the topology"))?;
        let leader = self.topology.pools[pool].leader_of(slot);
        let pipe = self
            .pipe_mut(pool, leader)
            .ok_or_else(|| format!("worker {worker} is not a live worker"))?;
        pipe.frozen = true;
        let idle = pipe.batches.is_empty();
        self.pending_starts
            .retain(|s| !matches!(s, StartIntent::Form { pool: p, leader: l } if *p == pool && *l == leader));
        if let Some(pipe) = self.pipe_mut(pool, leader) {
            pipe.start_queued = false;
        }
        if idle {
            self.flush_deferred_first_tokens(pool, leader);
        }
        let p = &mut self.topology.pools[pool];
        let was = p.worker(leader).state;
        for m in p.members_of(leader).to_vec() {
            p.worker_mut(m).state = WorkerState::Draining;
        }
        if was == WorkerState::Active {
            p.refresh_routing();
        }
        Ok(())
    }

    /// A frozen worker with no batch in flight.
    pub fn worker_quiesced(&self, worker: WorkerId) -> bool {
        self.topology.slot_of.get(&worker).is_some_and(|&(pool, slot)| {
            let leader = self.topology.pools[pool].leader_of(slot);
            self.pipe(pool, leader).is_some_and(|p| p.frozen && p.batches.is_empty())
        })
    }

    /// Record every pipelined batch, hop and token commit from now on.
    pub fn enable_pp_trace(&mut self) {
        self.pp_trace.get_or_insert_with(PpTrace::default);
    }

    /// The trace recorded so far (tracing continues, from empty).
    pub fn take_pp_trace(&mut self) -> Option<PpTrace> {
        self.pp_trace.as_mut().map(std::mem::take)
    }

    // ---- Deprecated forwarding aliases (the `spotlab` crate's PP-named calls) ----

    /// Deprecated alias of [`Self::freeze_worker`] for a pipelined worker.
    pub fn freeze_pp_worker(&mut self, worker: WorkerId) -> Result<(), String> {
        if !self.pp_pipelined(worker) {
            return Err(format!("worker {worker} is not a live pipelined PP worker"));
        }
        self.freeze_worker(worker)
    }

    /// Deprecated: a live worker with stage-event timing (`Timeline::Stages`).
    pub fn pp_pipelined(&self, worker: WorkerId) -> bool {
        self.topology.slot_of.get(&worker).is_some_and(|&(pool, slot)| {
            let leader = self.topology.pools[pool].leader_of(slot);
            self.pipe(pool, leader).is_some_and(BatchPipe::is_stages)
        })
    }

    /// Deprecated alias of [`Self::worker_quiesced`] for a pipelined worker.
    pub fn pp_quiesced(&self, worker: WorkerId) -> bool {
        self.pp_pipelined(worker) && self.worker_quiesced(worker)
    }

    /// Deprecated: whether any pipelined (`P >= 2`) worker has a batch in flight (the legacy
    /// run-end check; see [`Self::has_batches_in_flight`] for every P).
    pub fn pp_batches_in_flight(&self) -> bool {
        // Only pools whose spec (or a variant) has stage timing run `Stages` pipes.
        self.topology.pools.iter().any(|p| {
            (p.spec.pp_timing.is_some() || p.spec.pp_variants.iter().any(|v| v.timing.is_some()))
                && p.live().any(|w| w.pipe.as_ref().is_some_and(|pp| pp.is_stages() && pp.in_flight() > 0))
        })
    }

    /// Deprecated alias of [`Self::has_pending_starts`].
    pub fn pp_batch_pending(&self) -> bool {
        self.has_pending_starts()
    }

    /// Deprecated: release one pending start as a heap event at the current time (the next
    /// `step` runs it and reports what it did). Prefer [`Self::flush_next_start`].
    pub fn release_pp_batch(&mut self) {
        if self.has_pending_starts() {
            self.push(self.current_time, EventKind::FlushStart);
        }
    }

    // -----------------------------------------------------------------------------------------
    // Internals

    pub(super) fn pipe(&self, pool: PoolId, leader: usize) -> Option<&BatchPipe> {
        let p = &self.topology.pools[pool];
        p.is_live(leader).then(|| p.worker(leader).pipe.as_ref()).flatten()
    }

    pub(super) fn pipe_mut(&mut self, pool: PoolId, leader: usize) -> Option<&mut BatchPipe> {
        let p = &mut self.topology.pools[pool];
        if !p.is_live(leader) {
            return None;
        }
        p.worker_mut(leader).pipe.as_mut()
    }

    /// Stepping rule: a P = 1 retirement may chain into a formation now.
    fn inline_ok(&self) -> bool {
        let now = self.current_time;
        self.external_fence.is_none_or(|t| t > now) && self.next_queued_event_time().is_none_or(|t| t > now)
    }

    /// `step`'s self-flush condition (stepping rule 2).
    pub(super) fn self_flush_ok(&self) -> bool {
        self.has_pending_starts() && self.inline_ok()
    }

    /// Run the oldest pending start.
    pub(super) fn run_next_start(&mut self) -> Result<(), String> {
        match self.pending_starts.pop_front() {
            Some(StartIntent::Form { pool, leader }) => self.form_step(pool, leader),
            Some(StartIntent::Compute { pool, leader, seq, stage }) => {
                self.stage_start_compute(pool, leader, seq, stage);
                Ok(())
            }
            Some(StartIntent::Hop { pool, leader, seq, boundary }) => {
                self.stage_start_hop(pool, leader, seq, boundary)
            }
            None => Ok(()),
        }
    }

    /// `worker`'s replica was woken (arrival, retirement, KV release, promotion landed): queue
    /// one Form unless the loop is busy, blocked, frozen, full or already has one queued.
    pub(super) fn pipe_wake(&mut self, pool: PoolId, worker: usize) {
        let p = &self.topology.pools[pool];
        if !p.is_live(worker) || p.worker(worker).dead.is_some() {
            return;
        }
        let leader = p.leader_of(worker);
        let Some(pipe) = self.pipe_mut(pool, leader) else {
            return;
        };
        if !pipe.wakeable() {
            return;
        }
        pipe.start_queued = true;
        self.pending_starts.push_back(StartIntent::Form { pool, leader });
    }

    /// After a retirement or a `WorkerWake`: form now if the stepping rules allow it, else
    /// queue the Form.
    fn pipe_continue(&mut self, pool: PoolId, leader: usize) -> Result<(), String> {
        let inline = self.inline_ok();
        match self.pipe(pool, leader) {
            Some(p) if inline && p.wakeable() => self.form_step(pool, leader),
            Some(_) => {
                self.pipe_wake(pool, leader);
                Ok(())
            }
            None => Ok(()),
        }
    }

    /// A `WorkerWake` fired: the armed spin or re-wake is over.
    pub(super) fn worker_wake(&mut self, pool: PoolId, leader: usize) -> Result<(), String> {
        let Some(pipe) = self.pipe_mut(pool, leader) else {
            return Ok(());
        };
        pipe.wake_at = None;
        self.pipe_continue(pool, leader)
    }

    /// One Form (shared by the inline chain and the flush): boundary hooks, then form, price and
    /// submit a batch (or an empty entry), then queue the next Form or block on the oldest batch.
    pub(super) fn form_step(&mut self, pool: PoolId, leader: usize) -> Result<(), String> {
        let Some(pipe) = self.pipe_mut(pool, leader) else {
            return Ok(());
        };
        pipe.start_queued = false;
        if !pipe.can_form() {
            return Ok(());
        }
        let members = self.take_members(pool, leader);
        let mut formed = std::mem::take(&mut self.scratch.formed);
        let r = self.form_step_with(pool, leader, &members, &mut formed);
        for (_, mut f) in formed.drain(..) {
            f.entries.clear();
            f.rejected.clear();
            self.scratch.spare_formed.push(f);
        }
        self.scratch.formed = formed;
        self.put_members(members);
        r
    }

    fn form_step_with(
        &mut self,
        pool: PoolId,
        leader: usize,
        members: &[usize],
        formed: &mut Vec<MemberForm>,
    ) -> Result<(), String> {
        let now = self.current_time;
        // Stepping rule 4: boundary hooks first, in every Form. Wakes they cause are this very
        // Form (absorbed), or a second chain would run on one replica.
        if !self.cancelling.is_empty() || !self.mig.is_empty() {
            self.pipe_mut(pool, leader).unwrap().start_queued = true;
            if !self.cancelling.is_empty() {
                self.remove_cancelled(pool, members);
            }
            if !self.mig.is_empty() {
                self.migration_boundary(pool, members);
            }
            match self.pipe_mut(pool, leader) {
                Some(p) => p.start_queued = false,
                None => return Ok(()),
            }
        }
        let role = self.topology.role_for_pool(pool);
        let (stages, asynch, is_stages) = {
            let p = self.pipe(pool, leader).unwrap();
            (p.stages(), p.asynch(), p.is_stages())
        };
        let has_requests = |e: &Engine| {
            members
                .iter()
                .any(|&m| e.topology.pools[pool].worker(m).scheduler.has_requests())
        };
        if asynch && !has_requests(self) {
            // A8: vLLM calls `schedule()` only with requests (no step).
            let mut rejected = Vec::new();
            for &m in members {
                rejected.extend(self.topology.pools[pool].worker_mut(m).scheduler.take_rejected());
            }
            let t = self.finish_worker_requests(pool, role, now, rejected);
            self.completed.extend(t);
            self.pipe_next_step(pool, leader, false);
            return Ok(());
        }

        // ---- formation (every member of a DP-attention replica, in lockstep) ----
        let grouped = members.len() > 1;
        let completed_owners = if grouped {
            let mut graph = self.topology.memory.lock().unwrap();
            graph.advance(now);
            graph.owners_with_completions()
        } else {
            Vec::new()
        };
        let replica_plans =
            grouped && !self.topology.pools[pool].worker(leader).scheduler.mixes_prefill_with_decode();
        let replica = replica_plans.then(|| self.replica_step_plans(pool, leader, members));
        let (plans, spins): (&[StepPlan], bool) = match &replica {
            Some((p, s)) => (p.as_slice(), *s),
            None => (&[StepPlan::Auto], false),
        };
        let shell_preemptions = (!self.mig.is_empty() && self.mig.shells_on(pool, members))
            .then(|| self.group_preemptions(pool, members));
        let mut rejected = Vec::new();
        let mut preempted = false;
        let mut step = 0;
        for &plan in plans {
            for (k, &m) in members.iter().enumerate() {
                let mut f = self.scratch.spare_formed.pop().unwrap_or_default();
                let w = self.topology.pools[pool].worker_mut(m);
                if grouped && w.can_skip_schedule(now, &completed_owners) {
                    self.scratch.spare_formed.push(f);
                    continue;
                }
                w.scheduler.form_batch_into(now, FormOptions { plan, async_v2: asynch, stages }, &mut f);
                rejected.append(&mut f.rejected);
                preempted |= f.preempted > 0;
                step = f.step;
                if !f.entries.is_empty() {
                    for (_, e) in f.entries.iter_mut() {
                        e.rank = k as u16;
                    }
                    formed.push((k, f));
                } else {
                    self.scratch.spare_formed.push(f);
                }
            }
            if !formed.is_empty() {
                break;
            }
        }
        if let Some(before) = shell_preemptions {
            self.mig.dst_preemptions += self.group_preemptions(pool, members) - before;
        }
        if !rejected.is_empty() {
            let t = self.finish_worker_requests(pool, role, now, rejected);
            self.completed.extend(t);
        }
        for &m in members {
            self.flush_kv_events(pool, m);
        }
        // Each member's next prefetch plan fires as its own event, busy or not (as legacy armed
        // it after every scheduling pass, empty ones included).
        self.arm_prefetch(pool, members);

        if formed.is_empty() {
            if !is_stages {
                // An idle engine emits the last batch's deferred first tokens now.
                self.flush_deferred_first_tokens(pool, leader);
                let idle_pass_s = self.topology.pools[pool].worker(leader).scheduler.config().idle_pass_s;
                // Stepping rule 3: an empty Form never re-queues at `t`; a DP replica holding
                // prompts back spins, and a preempt-only Form re-wakes, through `WorkerWake`.
                let rewake = if spins && idle_pass_s > 0.0 {
                    Some(now + idle_pass_s)
                } else if preempted
                    && members.iter().any(|&m| {
                        let s = &self.topology.pools[pool].worker(m).scheduler;
                        s.num_running() > 0 || s.num_waiting() > 0
                    })
                {
                    Some(now)
                } else {
                    None
                };
                if let Some(at) = rewake {
                    let pipe = self.pipe_mut(pool, leader).unwrap();
                    if pipe.batches.is_empty() {
                        pipe.wake_at = Some(at);
                        self.push(at, EventKind::WorkerWake { pool, worker: leader });
                        return Ok(());
                    }
                }
            }
            // A8: a request waiting only for its decode step becomes eligible by stepping.
            let gated = asynch
                && members
                    .iter()
                    .any(|&m| self.topology.pools[pool].worker(m).scheduler.any_step_gated());
            let pipe = self.pipe_mut(pool, leader).unwrap();
            if pipe.batches.is_empty() && !gated {
                pipe.slots.clear();
            } else {
                pipe.slots.push_back(None);
            }
            self.pipe_ring_update(pool, leader, step);
            self.pipe_next_step(pool, leader, false);
            return Ok(());
        }

        // ---- pricing (from the requests as they stand at formation) ----
        let (t, bw, fl, spec) = self.price_formed(pool, leader, members, formed, now);
        for (k, f) in formed.iter() {
            let w = self.topology.pools[pool].worker_mut(members[*k]);
            w.scheduler.submit_batch(f, now);
        }
        let tracing = is_stages && self.pp_trace.is_some();
        let record = if tracing { Some(self.trace_record(pool, leader, formed, t, step, asynch)) } else { None };
        let mut entries = self.scratch.spare_entries.pop().unwrap_or_default();
        for (_, f) in formed.iter_mut() {
            entries.extend(f.entries.drain(..).map(|(_, e)| e));
        }
        let worker_id = self.topology.pools[pool].worker(leader).global_id;
        let pipe = self.pipe_mut(pool, leader).unwrap();
        let seq = pipe.next_seq;
        pipe.next_seq += 1;
        // `Pass`: the one stage time is `tau` (no per-batch stage vectors).
        let (taus, wire_bytes) = match &pipe.cfg.timeline {
            Timeline::Pass => (Vec::new(), 0),
            Timeline::Stages(st) => {
                let rows: u32 = entries.iter().map(|e| e.tokens).sum();
                (st.split.stage_times(stages, t), st.wire_bytes(rows))
            }
        };
        let dep = if asynch && is_stages {
            pipe.batches
                .iter()
                .filter(|b| b.step + u64::from(stages) <= step && b.ring_live)
                .max_by_key(|b| b.step)
                .map(|b| b.seq)
        } else {
            None
        };
        let start = if is_stages { now } else { now.max(pipe.busy_until) };
        let end = start + t;
        if !is_stages {
            pipe.busy_until = end;
        }
        let deferred = if is_stages { Vec::new() } else { std::mem::take(&mut pipe.deferred_first_tokens) };
        let (compute_log, hop_log) = if is_stages {
            (vec![(f64::NAN, f64::NAN); stages as usize], vec![(f64::NAN, f64::NAN); stages as usize - 1])
        } else {
            (Vec::new(), Vec::new())
        };
        pipe.slots.push_back(Some(seq));
        pipe.batches.push_back(Batch {
            seq,
            entries,
            spec,
            taus,
            tau: t,
            wire_bytes,
            start,
            at: At::Queued,
            hop_queued: false,
            bandwidth_util: bw,
            flops_util: fl,
            trace: None,
            compute_log,
            hop_log,
            step,
            dep,
            ring_live: false,
            deferred,
        });
        // SGLang overlap: the client sees the previous batch's first tokens when this one ends.
        let has_moved = self.pipe(pool, leader).and_then(|p| p.batches.back()).is_some_and(|b| !b.deferred.is_empty());
        if has_moved {
            let moved: Vec<(usize, String)> = self
                .pipe(pool, leader)
                .and_then(|p| p.batches.back())
                .map(|b| b.deferred.iter().map(|(m, id, _)| (*m, id.clone())).collect())
                .unwrap_or_default();
            for (m, id) in moved {
                self.topology.pools[pool].worker_mut(m).scheduler.defer_first_token(&id, end);
            }
        }
        if let (Some((mut rec, arrivals, meta)), Some(trace)) = (record, self.pp_trace.as_mut()) {
            rec.seq = seq;
            rec.ring_dep = dep;
            rec.worker_id = worker_id;
            trace.pools.entry((pool, meta.stages)).or_insert(meta);
            for (id, r) in arrivals {
                trace.requests.entry(id).or_insert(r);
            }
            trace.batches.push(rec);
            let k = trace.batches.len() - 1;
            if let Some(b) = self.pipe_mut(pool, leader).and_then(|p| p.batches.back_mut()) {
                b.trace = Some(k);
            }
        }
        self.pipe_ring_update(pool, leader, step);
        if is_stages {
            self.stage_advance(pool, leader);
        } else {
            self.push(end, EventKind::BatchRetire { pool, worker: leader, seq });
        }
        self.pipe_next_step(pool, leader, true);
        Ok(())
    }

    /// A8: whether step `step + 1` waits for the batch formed `P − 1` steps ago: frees known by
    /// the end of this formation reach the workers before that step consumes its ring slot.
    fn pipe_ring_update(&mut self, pool: PoolId, leader: usize, step: u64) {
        let Some(pipe) = self.pipe(pool, leader) else {
            return;
        };
        let stages = u64::from(pipe.stages());
        if !(pipe.asynch() && pipe.is_stages() && step + 1 > stages) {
            return;
        }
        let target = step + 1 - stages;
        let Some(b) = pipe.batches.iter().find(|b| b.step == target) else {
            return;
        };
        let members = self.topology.pools[pool].members_of(leader);
        let live = members
            .iter()
            .any(|&m| self.topology.pools[pool].worker(m).scheduler.any_sampler_live(&b.entries));
        let pipe = self.pipe_mut(pool, leader).unwrap();
        pipe.batches.iter_mut().find(|b| b.step == target).unwrap().ring_live = live;
    }

    /// After a Form: keep forming while the queue has room and its oldest entry is in flight
    /// (after a real batch only); else consume the oldest entry, at once if empty, else block.
    fn pipe_next_step(&mut self, pool: PoolId, leader: usize, submitted: bool) {
        let has_requests = self.topology.pools[pool]
            .members_of(leader)
            .iter()
            .any(|&m| self.topology.pools[pool].worker(m).scheduler.has_requests());
        let Some(pipe) = self.pipe_mut(pool, leader) else {
            return;
        };
        if pipe.slots.is_empty() {
            return; // idle
        }
        let head_in_flight = matches!(pipe.slots.front(), Some(Some(_)));
        let depth = pipe.cfg.queue_depth;
        if pipe.asynch() {
            // A8 (vLLM `core.py:750-767`): schedule again while the queue has room and the step
            // executed or requests remain; else consume the oldest entry.
            if pipe.slots.len() < depth && (submitted || has_requests) {
                self.pipe_wake(pool, leader);
            } else if head_in_flight {
                pipe.blocked = true;
            } else {
                pipe.slots.pop_front();
                self.pipe_wake(pool, leader);
            }
            return;
        }
        if submitted && pipe.slots.len() < depth && head_in_flight {
            self.pipe_wake(pool, leader);
        } else if head_in_flight {
            pipe.blocked = true;
        } else {
            pipe.slots.pop_front();
            self.pipe_wake(pool, leader);
        }
    }

    /// Price a formed batch: the step time (with the DP attention skew, captured-graph prefill,
    /// spec drafter overhead and width-switch stall), utilisations, and the spec-verify
    /// acceptance drawn now, keyed by position (decision 2).
    fn price_formed(
        &mut self,
        pool: PoolId,
        leader: usize,
        members: &[usize],
        formed: &[MemberForm],
        _now: f64,
    ) -> (f64, f64, f64, Vec<SpecCommit>) {
        let correction = self.time_correction;
        let grouped = members.len() > 1;
        // `(member, running idx, tokens, prefill)` per entry, in batch order.
        let mut items = std::mem::take(&mut self.scratch.items);
        let mut cost_tokens = std::mem::take(&mut self.scratch.cost_tokens);
        let mut was_prefill = std::mem::take(&mut self.scratch.was_prefill);
        items.clear();
        cost_tokens.clear();
        was_prefill.clear();
        for (k, f) in formed {
            for (i, e) in &f.entries {
                items.push((members[*k], *i, e.tokens, e.prefill));
                cost_tokens.push(e.tokens);
                was_prefill.push(e.prefill);
            }
        }
        let active_members = formed.len();
        let mut draft_widths: Vec<u32> = Vec::new();
        let mut spec_commits: Vec<SpecCommit> = Vec::new();
        let refs_buf = std::mem::take(&mut self.scratch.refs);
        let (mut iter_time, calibrated, bw_util, fl_util, refs_buf) = {
            let ws = &self.topology.pools[pool];
            let mut batch_refs: Vec<&Request> = relifetime(refs_buf);
            batch_refs.extend(items.iter().map(|&(m, idx, _, _)| &ws.worker(m).scheduler.running()[idx]));
            if let Some(spec) = &self.spec[pool] {
                for (k, f) in formed {
                    let _ = k;
                    for (j, (_, e)) in f.entries.iter().enumerate() {
                        let _ = j;
                        let mut c = SpecCommit::default();
                        if !e.prefill {
                            let n_out = ws.worker(members[*k]).scheduler.running()[f.entries[j].0].num_output_tokens;
                            draft_widths.push(e.tokens.saturating_sub(1));
                            c.accepted_drafts =
                                spec.verify_accepted(&e.request_id, n_out, e.spec.valid_drafts, e.spec.round_commits);
                        }
                        spec_commits.push(c);
                    }
                }
            }
            let ce = &ws.worker(leader).compute_engine;
            // SPOTLAB: patch 2b. A step pricer prices a DP-attention replica's pass from each
            // rank's own batch (`members` in rank order), idle ranks included.
            let rank_of: Vec<usize> = if grouped && ce.pricer().is_some() {
                items
                    .iter()
                    .map(|e| members.iter().position(|&m| m == e.0).expect("a member"))
                    .collect()
            } else {
                Vec::new()
            };
            let ranks = (!rank_of.is_empty()).then_some((rank_of.as_slice(), members.len()));
            let (mut t, calibrated, bw, fl) = Self::price_step(
                self.spec[pool].as_ref(),
                ce,
                &batch_refs,
                &cost_tokens,
                &was_prefill,
                correction,
                ranks,
            );
            if grouped && !calibrated {
                // Attention skew across the ranks: max own-GPU attention time minus the mean
                // the union pricing already charged. Empty ranks contribute zero.
                let (max, sum) = if active_members == 1 {
                    let a = ce.attention_seconds_on_one_gpu(&batch_refs, &cost_tokens);
                    (a, a)
                } else {
                    let mut max = 0.0_f64;
                    let mut sum = 0.0_f64;
                    for m in formed.iter().map(|(k, _)| members[*k]) {
                        let refs: Vec<&Request> = items
                            .iter()
                            .filter(|e| e.0 == m)
                            .map(|&(_, idx, _, _)| &ws.worker(m).scheduler.running()[idx])
                            .collect();
                        let toks: Vec<u32> = items.iter().filter(|e| e.0 == m).map(|e| e.2).collect();
                        let a = ce.attention_seconds_on_one_gpu(&refs, &toks);
                        max = max.max(a);
                        sum += a;
                    }
                    (max, sum)
                };
                let mean = sum / members.len() as f64;
                t += (max - mean).max(0.0);
            }
            // A DP replica's prefill step that a captured graph can run.
            if let Some(lin) = ce
                .linear_step_cost()
                .filter(|l| l.graph_prefill_max_tokens > 0 && ce.pricer().is_none())
            {
                if grouped && calibrated && was_prefill.iter().all(|&p| p) {
                    let per_member =
                        |m: usize| -> u32 { items.iter().filter(|e| e.0 == m).map(|e| e.2).sum() };
                    if members.iter().all(|&m| per_member(m) <= lin.graph_prefill_max_tokens) {
                        t = (t + lin.t0p_graph - lin.t0p).max(t.min(lin.t0 + lin.t0p_graph));
                    }
                }
            }
            (t, calibrated, bw, fl, relifetime(batch_refs))
        };
        self.scratch.refs = refs_buf;
        if let Some(spec) = &mut self.spec[pool] {
            let ce = &self.topology.pools[pool].worker(leader).compute_engine;
            // Drafter overhead on roofline-priced speculated steps (table- and fit-priced steps
            // already embody it).
            if !calibrated && draft_widths.iter().any(|&d| d > 0) {
                iter_time += spec.drafter_seconds(&draft_widths, ce.bf16_peak_flops(), ce.mem_bandwidth(), iter_time);
            }
            // Constrained-GatedAggregate per-switch stall.
            iter_time += spec.take_pending_switch_cost((pool, leader));
        }
        self.scratch.items = items;
        self.scratch.cost_tokens = cost_tokens;
        self.scratch.was_prefill = was_prefill;
        (iter_time, bw_util, fl_util, spec_commits)
    }

    /// The trace record of a pipelined batch being submitted (seq, ring dep and worker id are
    /// filled in by the caller).
    #[allow(clippy::type_complexity)]
    fn trace_record(
        &self,
        pool: PoolId,
        leader: usize,
        formed: &[MemberForm],
        t: f64,
        step: u64,
        asynch: bool,
    ) -> (PpBatchRecord, Vec<(String, PpRequestRecord)>, PpPoolMeta) {
        let now = self.current_time;
        let w = self.topology.pools[pool].worker(leader);
        let pipe = w.pipe.as_ref().unwrap();
        let Timeline::Stages(st) = &pipe.cfg.timeline else { unreachable!("stages only") };
        let running = w.scheduler.running();
        let all = || formed.iter().flat_map(|(_, f)| f.entries.iter());
        let arrivals = all()
            .map(|(i, e)| {
                let r = &running[*i];
                (e.request_id.to_string(), PpRequestRecord {
                    arrival: r.arrival_time,
                    prompt_tokens: r.num_prompt_tokens,
                    output_tokens: r.max_output_tokens,
                    token_times: Vec::new(),
                })
            })
            .collect();
        let c = w.scheduler.config();
        let meta = PpPoolMeta {
            pool,
            stages: st.stages,
            queue_depth: pipe.cfg.queue_depth,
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
            hop_latency_s: st.hop_latency_s,
            wire_bytes_per_row: st.wire_bytes_per_row,
            graph_mode: st.graph_mode,
            runner: asynch.then(|| "async_v2".to_string()),
        };
        let taus = st.split.stage_times(st.stages, t);
        let rec = PpBatchRecord {
            pool,
            worker_id: w.global_id,
            stages: st.stages,
            seq: 0,
            submit: now,
            tau: t / f64::from(st.stages),
            stage_tau: matches!(st.split, StageSplit::PerStage { .. }).then_some(taus),
            entries: all().map(|(_, e)| (e.request_id.to_string(), e.attempt, e.start, e.tokens)).collect(),
            step: asynch.then_some(step),
            ring_dep: None,
            computes: Vec::new(),
            hops: Vec::new(),
            retire: None,
        };
        (rec, arrivals, meta)
    }

    // -----------------------------------------------------------------------------------------
    // Retirement

    /// `Timeline::Pass`: batch `seq` of `(pool, leader)` finished now.
    pub(super) fn pass_retire(
        &mut self,
        pool: PoolId,
        leader: usize,
        seq: u64,
    ) -> Result<Option<IterationInfo>, String> {
        self.pass_stats.pass_events += 1;
        let Some(pipe) = self.pipe_mut(pool, leader) else {
            return Ok(None);
        };
        let b = pipe.batches.pop_front().expect("a batch in flight");
        assert_eq!(b.seq, seq, "batches retire in submission order");
        if let Some(i) = pipe.slots.iter().position(|s| *s == Some(seq)) {
            pipe.slots.remove(i);
        }
        pipe.blocked = false;
        let info = self.retire_common(pool, leader, b)?;
        if self.pipe(pool, leader).is_some_and(|p| p.frozen && p.batches.is_empty()) {
            self.flush_deferred_first_tokens(pool, leader);
        }
        self.pipe_continue(pool, leader)?;
        self.check_draining();
        Ok(Some(info))
    }

    /// Commit a retired batch: outputs, completions, router reports, hand-offs, next-step
    /// draft plans, batch accounting.
    fn retire_common(&mut self, pool: PoolId, leader: usize, b: Batch) -> Result<IterationInfo, String> {
        let members = self.take_members(pool, leader);
        let mut committed = std::mem::take(&mut self.scratch.committed);
        let mut prefilled = std::mem::take(&mut self.scratch.prefilled);
        let mut completed = std::mem::take(&mut self.scratch.completed);
        let mut outcomes = std::mem::take(&mut self.scratch.outcomes);
        let r = self.retire_with(pool, leader, b, &members, &mut committed, &mut prefilled, &mut completed, &mut outcomes);
        committed.clear();
        prefilled.clear();
        completed.clear();
        outcomes.clear();
        self.scratch.committed = committed;
        self.scratch.prefilled = prefilled;
        self.scratch.completed = completed;
        self.scratch.outcomes = outcomes;
        self.put_members(members);
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn retire_with(
        &mut self,
        pool: PoolId,
        leader: usize,
        b: Batch,
        members: &[usize],
        committed: &mut Vec<(usize, Arc<str>, u32)>,
        prefilled: &mut Vec<(usize, Arc<str>)>,
        completed: &mut Vec<Request>,
        outcomes: &mut Vec<EntryOutcome>,
    ) -> Result<IterationInfo, String> {
        let now = self.current_time;
        let role = self.topology.role_for_pool(pool);
        let is_stages = self.pipe(pool, leader).is_some_and(BatchPipe::is_stages);
        let asynch = self.pipe(pool, leader).is_some_and(BatchPipe::asynch);
        // SGLang overlap: the previous batch's first tokens reach the client with this one.
        for (m, id, n) in &b.deferred {
            self.commit_first_token(pool, *m, id, *n);
        }
        // Retire on every member, entries grouped by rank.
        let mut progress: Vec<RequestProgress> = Vec::with_capacity(b.entries.len());
        let mut r = std::mem::take(&mut self.scratch.retired);
        let mut i = 0;
        while i < b.entries.len() {
            let rank = b.entries[i].rank;
            let j = i + b.entries[i..].iter().take_while(|e| e.rank == rank).count();
            let m = members[rank as usize];
            let spec = if b.spec.is_empty() { &[][..] } else { &b.spec[i..j] };
            self.topology.pools[pool].worker_mut(m).scheduler.retire_batch_into(&b.entries[i..j], spec, now, &mut r);
            committed.extend(r.committed_tokens.drain(..).map(|(id, n)| (m, id, n)));
            prefilled.extend(r.prefilled.drain(..).map(|id| (m, id)));
            completed.append(&mut r.completed);
            progress.extend(r.progress.drain(..).map(|(id, was_prefill, start, tokens, out)| RequestProgress {
                request_id: id,
                was_prefill,
                context_tokens: start,
                num_tokens: tokens,
                num_output: out,
            }));
            outcomes.append(&mut r.outcomes);
            i = j;
        }
        self.scratch.retired = r;
        let finished = |id: &str| completed.iter().any(|r| r.request_id == id);
        // P/D: a prefill pool's tokens are not the client's. NIXL: internal. First-token-with-KV:
        // a finished request's commit here; the rest travel with the hand-off (an already
        // streaming request's resumed-recompute tokens ride it, patch 12).
        if matches!(role, PoolRole::DisaggPrefill) {
            if self.handoff_connector() == HandoffConnector::Nixl {
                committed.clear();
                prefilled.clear();
            } else {
                let mut carry = Vec::new();
                committed.retain(|(m, id, n)| {
                    if finished(id) {
                        return true;
                    }
                    let streaming = self.topology.pools[pool]
                        .worker(*m)
                        .scheduler
                        .running()
                        .iter()
                        .any(|r| *r.request_id == **id && r.handoff_done_time.is_some());
                    if streaming {
                        carry.push((id.to_string(), *n));
                    }
                    false
                });
                for (id, n) in carry {
                    *self.handoff_carry.entry(id).or_default() += n;
                }
                prefilled.retain(|(_, id)| finished(id));
            }
        }
        // First tokens: the router hears of them now; under an overlap scheduler an unfinished
        // request's first token waits for the next batch (stepping rule 6 on a kill).
        let overlap = !is_stages && self.topology.pools[pool].worker(leader).scheduler.overlap_schedule();
        let mut deferred = Vec::new();
        for (m, id) in prefilled.drain(..) {
            if overlap && !finished(&id) {
                if let Some(k) = committed.iter().position(|(_, c, _)| *c == id) {
                    let (_, _, n) = committed.remove(k);
                    deferred.push((m, id.to_string(), n));
                }
                continue;
            }
            let gid = self.topology.pools[pool].worker(m).id();
            self.topology.pools[pool].router.on_prefill_complete(&id, gid, now);
        }
        if !deferred.is_empty() {
            self.pipe_mut(pool, leader).unwrap().deferred_first_tokens.extend(deferred);
        }
        if let Some(trace) = self.pp_trace.as_mut().filter(|_| is_stages) {
            if let Some(k) = b.trace {
                trace.batches[k].retire = Some(now);
            }
            for (_, id, n) in committed.iter() {
                let r = trace.requests.entry(id.to_string()).or_default();
                r.token_times.extend(std::iter::repeat_n(now, *n as usize));
            }
        }
        self.committed.extend(committed.iter().map(|(_, id, n)| CommittedTokens {
            request_id: Arc::clone(id),
            tokens: *n,
            t_end: now,
        }));
        // Only another batch still in flight can carry entries of a request completed now.
        let others_in_flight = self.pipe(pool, leader).is_some_and(|p| !p.batches.is_empty());
        let retired_completed: Vec<String> = if others_in_flight {
            completed.iter().map(|r| r.request_id.clone()).collect()
        } else {
            Vec::new()
        };
        if !completed.is_empty() {
            let timings = self.finish_worker_requests(pool, role, now, std::mem::take(completed));
            self.completed.extend(timings);
        }
        // Entries whose attempt was not live at retirement (schemas §6.7.9): stale (preempted
        // in flight), wasted (async V2: finished with this entry in flight) or cancelled.
        let mut dropped = Vec::new();
        {
            let pipe = self.pipe_mut(pool, leader).unwrap();
            for (e, o) in b.entries.iter().zip(outcomes.iter()) {
                let (end, out) = match *o {
                    EntryOutcome::Live => continue,
                    EntryOutcome::Stale { delivered } => (PassEntryEnd::Stale, delivered),
                    EntryOutcome::Gone => {
                        let wasted = pipe.finished_inflight.contains_key(&*e.request_id);
                        (if wasted { PassEntryEnd::Wasted } else { PassEntryEnd::Cancelled }, 0)
                    }
                };
                dropped.push((
                    RequestProgress {
                        request_id: Arc::clone(&e.request_id),
                        was_prefill: e.prefill,
                        context_tokens: e.start,
                        num_tokens: e.tokens,
                        num_output: out,
                    },
                    end,
                ));
            }
            for (e, o) in b.entries.iter().zip(outcomes.iter()) {
                if *o == EntryOutcome::Gone {
                    if let Some(n) = pipe.finished_inflight.get_mut(&*e.request_id) {
                        *n -= 1;
                        if *n == 0 {
                            pipe.finished_inflight.remove(&*e.request_id);
                        }
                    }
                }
            }
            for id in &retired_completed {
                let n = pipe
                    .batches
                    .iter()
                    .filter(|x| x.entries.iter().any(|e| *e.request_id == **id))
                    .count() as u32;
                if n > 0 {
                    pipe.finished_inflight.insert(id.clone(), n);
                }
            }
        }
        // P/D: completed prefills leave for their hand-off now (emitted at retirement).
        if matches!(role, PoolRole::DisaggPrefill) {
            for &m in members {
                let w = self.topology.pools[pool].worker_mut(m);
                let gid = w.global_id;
                for req in w.scheduler.take_handoff_ready() {
                    self.handoff_source.insert(req.request_id.clone(), gid);
                    self.start_handoff(req)?;
                }
            }
        }
        // A chunk of a long prompt with chunks left: no DP rank prefills for the decode interval.
        let replica_plans =
            members.len() > 1 && !self.topology.pools[pool].worker(leader).scheduler.mixes_prefill_with_decode();
        if replica_plans {
            let p = &self.topology.pools[pool];
            let config = p.worker(leader).scheduler.config();
            let (interval, min) = (config.long_prefill_decode_interval, config.long_prefill_min_tokens);
            if interval > 0
                && progress.iter().any(|done| {
                    done.was_prefill
                        && members.iter().any(|&m| {
                            p.worker(m).scheduler.running().iter().any(|r| {
                                *r.request_id == *done.request_id && r.is_prefill() && r.num_prompt_tokens >= min
                            })
                        })
                })
            {
                self.topology.pools[pool].worker_mut(leader).defer_passes = interval;
            }
        }
        // Spec decode: the drafter plans the decode set's next depths now, over the committed
        // state (decision 2).
        self.plan_drafts(pool, leader, members, now);
        // Time-weighted batch accumulator.
        let batch_size = b.entries.len();
        let dt = (now - b.start).max(0.0);
        let acc = &mut self.pool_batch_acc[pool];
        acc.0 += batch_size as f64 * dt;
        acc.1 += dt;
        for &m in members {
            self.flush_kv_events(pool, m);
        }
        self.pass_stats.passes_retired += 1;
        let worker_id = self.topology.pools[pool].worker(leader).id();
        let Batch { mut entries, taus, tau, compute_log, hop_log, seq, step, wire_bytes, start, bandwidth_util, flops_util, .. } = b;
        let stages = if is_stages || self.record_pass_stages {
            let (taus, compute) = if is_stages { (taus, compute_log) } else { (vec![tau], vec![(start, now)]) };
            Some(Box::new(PassStageTimes {
                seq,
                step: asynch.then_some(step),
                taus,
                compute,
                hops: hop_log,
                wire_bytes,
            }))
        } else {
            None
        };
        // Recycle the entries buffer for the next formation.
        entries.clear();
        if self.scratch.spare_entries.len() < 8 {
            self.scratch.spare_entries.push(entries);
        }
        Ok(IterationInfo {
            pool,
            worker: leader,
            worker_id,
            start_time: start,
            end_time: now,
            iteration_time: now - start,
            batch_size,
            bandwidth_util,
            flops_util,
            progress,
            dropped,
            stages,
        })
    }

    /// Plan the decode set's next draft depths after a retirement (spec pools only). Under
    /// DP-attention the decode set is every rank's, member by member: the replica drafts and
    /// verifies them in one lockstep step.
    fn plan_drafts(&mut self, pool: PoolId, leader: usize, members: &[usize], now: f64) {
        let Some(spec) = &mut self.spec[pool] else {
            return;
        };
        let p = &self.topology.pools[pool];
        let mut dec: Vec<&Request> = Vec::new();
        let mut decode_counts = Vec::with_capacity(members.len());
        for &m in members {
            let before = dec.len();
            dec.extend(p.worker(m).scheduler.running().iter().filter(|r| !r.is_prefill() && !r.is_finished()));
            decode_counts.push(dec.len() - before);
        }
        let w = p.worker(leader);
        let kv_delta = match (spec.ref_seq_len(), spec.measured_cost()) {
            (Some(ref_len), Some(_)) => w.compute_engine.kv_read_seq_delta_seconds(&dec, ref_len),
            _ => 0.0,
        };
        let ce = &w.compute_engine;
        let mut rest = dec.as_slice();
        let part_refs: Vec<&[&Request]> = decode_counts
            .iter()
            .map(|&count| {
                let (part, others) = rest.split_at(count);
                rest = others;
                part
            })
            .collect();
        let roofline = |g: u32| lockstep_verify_seconds(ce, &part_refs, g + 1);
        let costs = PlanCosts { roofline: &roofline, kv_delta, peak: ce.bf16_peak_flops(), bw: ce.mem_bandwidth() };
        let mut draft_plans: Vec<DraftPlan> = Vec::new();
        spec.plan_into((pool, leader), &dec, &costs, now, &mut draft_plans);
        let plans: Vec<(u32, Option<u32>)> = draft_plans.iter().map(|p| (p.draft_len, Some(p.commits))).collect();
        let mut rest = plans.as_slice();
        for (&m, &count) in members.iter().zip(decode_counts.iter()) {
            let (mine, others) = rest.split_at(count);
            self.topology.pools[pool].worker_mut(m).scheduler.set_draft_plans(mine);
            rest = others;
        }
    }

    // -----------------------------------------------------------------------------------------
    // SGLang overlap first tokens

    /// Commit `id`'s deferred first token now and tell the router.
    fn commit_first_token(&mut self, pool: PoolId, member: usize, id: &str, n: u32) {
        let now = self.current_time;
        self.committed.push(CommittedTokens { request_id: Arc::from(id), tokens: n, t_end: now });
        if self.topology.pools[pool].is_live(member) {
            let gid = self.topology.pools[pool].worker(member).id();
            self.topology.pools[pool].router.on_prefill_complete(id, gid, now);
        }
    }

    /// Commit the replica's unattached deferred first tokens now (an idle engine emits them).
    pub(super) fn flush_deferred_first_tokens(&mut self, pool: PoolId, leader: usize) {
        let Some(pipe) = self.pipe_mut(pool, leader) else {
            return;
        };
        for (m, id, n) in std::mem::take(&mut pipe.deferred_first_tokens) {
            self.commit_first_token(pool, m, &id, n);
        }
    }

    /// A kill of the replica (stepping rule 6): every deferred first token, produced by a
    /// batch that retired, commits at the kill; the batches in flight are dropped.
    pub(super) fn pipe_on_kill(&mut self, pool: PoolId, leader: usize) {
        if let Some(cut) = self.cut_pass_at_kill(pool, leader) {
            self.cut_passes.push_back(cut);
        }
        let Some(pipe) = self.pipe_mut(pool, leader) else {
            return;
        };
        let deferred = pipe.take_all_deferred();
        pipe.clear();
        let now = self.current_time;
        for (_, id, n) in deferred {
            self.committed.push(CommittedTokens { request_id: id.into(), tokens: n, t_end: now });
        }
    }

    /// The replica's busy time cut short by a kill now: the batches in flight that started
    /// computing (`Pass`: the executing pass; `Stages`: every batch past its stage-0 compute
    /// start) as one `IterationInfo` from the earliest compute start to the kill, with no
    /// progress and every entry dropped as [`PassEntryEnd::Killed`]. Batches queued but not
    /// computing report nothing. Not a retired pass: `pass_event_stats` is unaffected.
    fn cut_pass_at_kill(&mut self, pool: PoolId, leader: usize) -> Option<IterationInfo> {
        let now = self.current_time;
        let record = self.record_pass_stages;
        let pipe = self.pipe(pool, leader)?;
        let is_stages = pipe.is_stages();
        let started: Vec<&Batch> = pipe
            .batches
            .iter()
            .filter(|b| {
                if is_stages {
                    b.compute_log.first().is_some_and(|c| c.0 <= now)
                } else {
                    b.start < now
                }
            })
            .collect();
        let head = *started.first()?;
        let start = if is_stages {
            started.iter().map(|b| b.compute_log[0].0).fold(f64::INFINITY, f64::min)
        } else {
            head.start
        };
        let cut = |log: &[(f64, f64)]| -> Vec<(f64, f64)> {
            log.iter()
                .filter(|c| c.0 <= now)
                .map(|&(a, e)| (a, if e.is_nan() { now } else { e.min(now) }))
                .collect()
        };
        let stages = (is_stages || record).then(|| {
            let (compute, hops) = if is_stages {
                (cut(&head.compute_log), cut(&head.hop_log))
            } else {
                (vec![(start, now)], Vec::new())
            };
            Box::new(PassStageTimes {
                seq: head.seq,
                step: (head.step > 0).then_some(head.step),
                taus: if is_stages { head.taus.clone() } else { vec![head.tau] },
                compute,
                hops,
                wire_bytes: head.wire_bytes,
            })
        });
        let dropped: Vec<(RequestProgress, PassEntryEnd)> = started
            .iter()
            .flat_map(|b| b.entries.iter())
            .map(|e| {
                (
                    RequestProgress {
                        request_id: Arc::clone(&e.request_id),
                        was_prefill: e.prefill,
                        context_tokens: e.start,
                        num_tokens: e.tokens,
                        num_output: 0,
                    },
                    PassEntryEnd::Killed,
                )
            })
            .collect();
        let batch_size = head.entries.len();
        let (bandwidth_util, flops_util) = (head.bandwidth_util, head.flops_util);
        let dt = (now - start).max(0.0);
        let acc = &mut self.pool_batch_acc[pool];
        acc.0 += batch_size as f64 * dt;
        acc.1 += dt;
        let worker_id = self.topology.pools[pool].worker(leader).id();
        Some(IterationInfo {
            pool,
            worker: leader,
            worker_id,
            start_time: start,
            end_time: now,
            iteration_time: dt,
            batch_size,
            bandwidth_util,
            flops_util,
            progress: Vec::new(),
            dropped,
            stages,
        })
    }

    /// `id` left `(pool, slot)`'s replica (cancelled, evicted): its deferred first token never
    /// commits.
    pub(super) fn pipe_forget(&mut self, pool: PoolId, slot: usize, id: &str) {
        let leader = self.topology.pools[pool].leader_of(slot);
        if let Some(pipe) = self.pipe_mut(pool, leader) {
            pipe.forget_deferred(id);
        }
    }

    /// `id` is frozen for a migration off `(pool, slot)`: its deferred first token goes out now.
    pub(super) fn pipe_release_first_token(&mut self, pool: PoolId, slot: usize, id: &str) {
        let leader = self.topology.pools[pool].leader_of(slot);
        if let Some((m, n)) = self.pipe_mut(pool, leader).and_then(|p| p.forget_deferred(id)) {
            self.commit_first_token(pool, m, id, n);
        }
    }

    // -----------------------------------------------------------------------------------------
    // Timeline::Stages

    /// Start every compute that is ready and queue every hop that is ready.
    fn stage_advance(&mut self, pool: PoolId, leader: usize) {
        let mut starts = Vec::new();
        let Some(pipe) = self.pipe_mut(pool, leader) else {
            return;
        };
        let last = pipe.holder.len() - 1;
        if pipe.holder[0].is_none() {
            if let Some(i) = pipe.batches.iter().position(|b| b.at == At::Queued) {
                // A8: the sampled-token ring (async V2 only; sync has no dep).
                let ready = pipe.batches[i].dep.is_none_or(|d| !pipe.batches.iter().any(|x| x.seq == d));
                if ready {
                    let b = &mut pipe.batches[i];
                    b.at = At::Ready(0);
                    pipe.holder[0] = Some(b.seq);
                    starts.push(StartIntent::Compute { pool, leader, seq: b.seq, stage: 0 });
                }
            }
        }
        for b in pipe.batches.iter_mut() {
            if let At::Computed(s) = b.at {
                if s < last && !b.hop_queued && pipe.holder[s + 1].is_none() {
                    b.hop_queued = true;
                    starts.push(StartIntent::Hop { pool, leader, seq: b.seq, boundary: s });
                }
            }
        }
        self.pending_starts.extend(starts);
    }

    /// A released compute start: stage `stage` computes batch `seq` for `τ_s`.
    fn stage_start_compute(&mut self, pool: PoolId, leader: usize, seq: u64, stage: usize) {
        let now = self.current_time;
        let Some(pipe) = self.pipe_mut(pool, leader) else {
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
        self.push(at, EventKind::StageDone { pool, worker: leader, seq, stage });
    }

    /// A released hop: price it from the NIC caps in force now.
    fn stage_start_hop(&mut self, pool: PoolId, leader: usize, seq: u64, boundary: usize) -> Result<(), String> {
        let now = self.current_time;
        let Some(pipe) = self.pipe(pool, leader) else {
            return Ok(());
        };
        let Some(b) = pipe.batches.iter().find(|b| b.seq == seq) else {
            return Ok(());
        };
        if b.at != At::Computed(boundary) || pipe.holder[boundary + 1].is_some() {
            return Ok(());
        }
        let bytes = b.wire_bytes;
        let Timeline::Stages(timing) = pipe.cfg.timeline.clone() else {
            return Ok(());
        };
        let gid = self.topology.pools[pool].worker(leader).global_id;
        let rate = {
            let g = self.topology.memory.lock().unwrap();
            let nodes = g.member_nodes(gid).ok_or_else(|| format!("PP worker {gid} has no member nodes"))?;
            let (from, to) = (nodes[boundary], nodes[boundary + 1]);
            if g.node_live(from) != Some(true) || g.node_live(to) != Some(true) {
                // The driver removes a worker with a dead member before any start.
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
        let pipe = self.pipe_mut(pool, leader).unwrap();
        pipe.holder[boundary + 1] = Some(seq);
        let b = pipe.batch_mut(seq).unwrap();
        b.at = At::Hopping(boundary);
        b.hop_queued = false;
        b.hop_log[boundary].0 = now;
        if let (Some(k), Some(trace)) = (b.trace, self.pp_trace.as_mut()) {
            trace.batches[k].hops.push(PpHopRecord { boundary, start: now, end: None, wire_bytes: bytes });
        }
        self.push(now + x, EventKind::HopDone { pool, worker: leader, seq, boundary });
        Ok(())
    }

    /// A hop finished: the sender is free, the receiver computes.
    pub(super) fn stage_hop_done(&mut self, pool: PoolId, leader: usize, seq: u64, boundary: usize) {
        self.pass_stats.pass_events += 1;
        let now = self.current_time;
        let Some(pipe) = self.pipe_mut(pool, leader) else {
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
        self.pending_starts.push_back(StartIntent::Compute { pool, leader, seq, stage: boundary + 1 });
        self.stage_advance(pool, leader);
    }

    /// A stage computed a batch: hop on, or retire it at the last stage.
    pub(super) fn stage_done(
        &mut self,
        pool: PoolId,
        leader: usize,
        seq: u64,
        stage: usize,
    ) -> Result<Option<IterationInfo>, String> {
        self.pass_stats.pass_events += 1;
        let now = self.current_time;
        let Some(pipe) = self.pipe_mut(pool, leader) else {
            return Ok(None);
        };
        let trace_k = pipe.batch_mut(seq).and_then(|b| b.trace);
        if let Some(b) = pipe.batch_mut(seq) {
            b.compute_log[stage].1 = now;
        }
        let last = pipe.holder.len() - 1;
        if let (Some(k), Some(trace)) = (trace_k, self.pp_trace.as_mut()) {
            if let Some(c) = trace.batches[k].computes.iter_mut().rev().find(|c| c.stage == stage) {
                c.end = Some(now);
            }
        }
        let pipe = self.pipe_mut(pool, leader).unwrap();
        if stage < last {
            pipe.batch_mut(seq).expect("a computing batch").at = At::Computed(stage);
            self.stage_advance(pool, leader);
            return Ok(None);
        }
        pipe.holder[last] = None;
        let head = pipe.batches.pop_front().expect("a batch in flight");
        assert_eq!(head.seq, seq, "PP batches retire in submission order");
        // The loop consumes the retired batch's entry and steps again.
        if let Some(i) = pipe.slots.iter().position(|s| *s == Some(seq)) {
            pipe.slots.remove(i);
        }
        pipe.blocked = false;
        let info = self.retire_common(pool, leader, head)?;
        // Migration heads freeze at this boundary (their entries retired).
        if !self.mig.is_empty() {
            self.migration_boundary(pool, &[leader]);
        }
        self.stage_advance(pool, leader);
        // The FIFO slot reopened and KV may have freed.
        self.pipe_wake(pool, leader);
        self.check_draining();
        Ok(Some(info))
    }
}

#[cfg(test)]
#[path = "pipe_tests.rs"]
mod tests;
