//! The per-replica batch pipe (docs/design/convergence.md §2b): one executor for every pipeline
//! width, with `P = 1` as the one-stage case.
//!
//! Contract types only so far: the executor itself still lives in `engine.rs` (`P = 1`) and
//! `pp_stage.rs` (`P >= 2`), behind the [`Engine`] façade methods of the same section.

use super::{PoolId, StageSplit};
use crate::config::{AsyncStop, CudaGraphMode};

/// How a batch's time on the replica is laid out.
#[derive(Debug, Clone, PartialEq)]
pub enum Timeline {
    /// `P = 1`: one `BatchRetire` event per pass; no stage or hop events.
    Pass,
    /// `P >= 2`: per-stage compute and inter-stage hop events.
    Stages(StageTiming),
}

/// Stage timing of a replica with `stages >= 2` (`PpTiming` without its queue depth, which is
/// [`PipeConfig::queue_depth`]).
#[derive(Debug, Clone, PartialEq)]
pub struct StageTiming {
    pub stages: u32,
    /// Fixed per-hop latency, seconds.
    pub hop_latency_s: f64,
    /// Per-hop rate cap (single flow × streams × TP), bytes/s.
    pub hop_flow_cap: Option<f64>,
    /// NIC protocol sub-cap a hop crosses at both ends.
    pub hop_protocol: Option<String>,
    /// Bytes per transmitted row across the TP ranks' slices.
    pub wire_bytes_per_row: u64,
    pub graph_mode: CudaGraphMode,
    /// Captured batch sizes, ascending.
    pub capture_sizes: Vec<u32>,
    pub split: StageSplit,
}

/// vLLM V1 batch-queue runner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueMode {
    Sync,
    AsyncV2 { stop: AsyncStop },
}

#[derive(Debug, Clone, PartialEq)]
pub struct PipeConfig {
    pub timeline: Timeline,
    /// `Q`: 1 (sync `P = 1`), 2 (async `P = 1`), `P` (sync PP), `P + 1` (async V2).
    pub queue_depth: usize,
    pub mode: QueueMode,
}

/// A start the engine holds until the events queued at the current time have settled
/// ([`Engine::flush_next_start`](super::Engine::flush_next_start)).
#[allow(dead_code)] // wired in with the executor
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StartIntent {
    /// Form and submit a batch on `(pool, leader)`.
    Form { pool: PoolId, leader: usize },
    /// Start stage `stage`'s compute of batch `seq`.
    Compute { pool: PoolId, leader: usize, seq: u64, stage: usize },
    /// Start the hop of batch `seq` out of stage `boundary`.
    Hop { pool: PoolId, leader: usize, seq: u64, boundary: usize },
}

/// Perf-gate counters: at `P = 1` with no spin, `pass_events <= passes_retired`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PassEventStats {
    /// Engine events popped for batch execution (`BatchRetire`, `StageDone`, `HopDone`).
    /// `WorkerWake` events are not counted.
    pub pass_events: u64,
    /// Non-empty batches retired.
    pub passes_retired: u64,
}
