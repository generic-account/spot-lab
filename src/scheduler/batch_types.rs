//! Convergence spec §2(a): the scheduler ↔ executor contract. One serving
//! path forms, submits and retires batches at every pipeline depth `P`
//! (`P = 1` is the one-stage case); commit happens at retirement.

use std::sync::Arc;

use super::scheduler::StepPlan;
use crate::request::Request;

/// Interned per-scheduler handle for O(1) attempt identity (replaces
/// `(String, u32)` map keys).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReqKey(pub u32);

/// Inline in-flight pipeline/async state on `Request` (replaces `PpState`'s
/// four HashMaps).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InflightState {
    pub key: ReqKey,
    /// Number of submitted, unretired batch entries for this attempt.
    pub entries: u16,
    /// Scheduled positions currently in flight
    /// (`retired_frontier = num_computed_tokens - tokens`).
    pub tokens: u32,
    /// Incremented on preemption while `entries > 0`; older-epoch entries
    /// retire as Stale.
    pub preempt_epoch: u32,
    /// Async V2 output placeholders (sampled tokens not yet retired).
    pub placeholders: u16,
    /// Async V2 earliest scheduler step eligible for next decode
    /// (`current_step >= next_eligible_step`).
    pub next_eligible_step: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EntrySpec {
    /// Positions past known sequence (valid drafts + spec padding).
    pub extra: u32,
    /// Draft tokens verification may accept (`<= extra`).
    pub valid_drafts: u32,
    /// TraceRounds pre-drawn commit count, if any.
    pub round_commits: Option<u32>,
}

/// One request's slice of a formed/submitted batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchEntry {
    /// 0 for single-rank / PP; DP-attention rank index otherwise.
    pub rank: u16,
    pub key: ReqKey,
    pub request_id: Arc<str>,
    pub attempt: u32,
    /// `num_computed_tokens` at formation.
    pub start: u32,
    /// Scheduled positions (verify width for spec decode).
    pub tokens: u32,
    pub prefill: bool,
    /// Reaches `known_tokens + placeholders`.
    pub samples: bool,
    /// Async V2 need-sampled mask (equals `samples` under sync).
    pub needed: bool,
    /// `preempt_epoch` at formation.
    pub epoch: u32,
    pub spec: EntrySpec,
}

impl Default for StepPlan {
    fn default() -> Self {
        StepPlan::Auto
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct FormOptions {
    /// Auto | Prefill { admit } | Decode (DP-attention lockstep).
    pub plan: StepPlan,
    pub async_v2: bool,
    /// `P` (stagger for async V2; 1 for P = 1).
    pub stages: u32,
}

#[derive(Debug, Default)]
pub struct FormedBatch {
    /// `(running_idx, BatchEntry)` in running-then-admission order. Valid
    /// until `submit_batch`.
    pub entries: Vec<(usize, BatchEntry)>,
    /// Prompt-refused requests (`refuses_prompt` or exceeds cache), reaped
    /// immediately.
    pub rejected: Vec<Request>,
    pub preempted: usize,
    /// Async V2 scheduler step number (0 under sync).
    pub step: u64,
}

/// Spec-verify acceptance outcome supplied by the executor at retirement
/// (1-to-1 with `entries`, or empty slice when speculation is disabled).
#[derive(Debug, Clone, Copy, Default)]
pub struct SpecCommit {
    pub accepted_drafts: u32,
    pub next_draft_len: u32,
    pub next_round_commits: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryOutcome {
    Live,
    Stale { delivered: u32 },
    Gone,
}

#[derive(Debug, Default)]
pub struct RetiredBatch {
    pub committed_tokens: Vec<(Arc<str>, u32)>,
    pub prefilled: Vec<Arc<str>>,
    pub completed: Vec<Request>,
    /// Per live entry: `(request_id, was_prefill, start, tokens, num_output)`.
    pub progress: Vec<(Arc<str>, bool, u32, u32, u32)>,
    pub outcomes: Vec<EntryOutcome>,
}
