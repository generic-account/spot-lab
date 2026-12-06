//! Contract types of the unified scheduler ↔ executor interface (docs/design/convergence.md
//! §2a): what `Scheduler::form_batch` → `submit_batch` → `retire_batch` exchange with the
//! per-replica batch pipe, at every pipeline width (`P = 1` is the one-stage case).
//!
//! Type definitions only. The scheduler methods that produce and consume them replace the
//! `Pp*` forms in `scheduler/pp.rs`; until then nothing here is wired in.

use std::sync::Arc;

use super::StepPlan;
use crate::request::Request;

/// Interned per-scheduler handle of one request attempt, for O(1) identity on the hot path
/// (replaces `(String, u32)` map keys).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReqKey(pub u32);

/// In-flight pipeline / async state carried inline on a `Request`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InflightState {
    pub key: ReqKey,
    /// Submitted, unretired batch entries of this attempt.
    pub entries: u16,
    /// Scheduled positions currently in flight
    /// (`retired_frontier = num_computed_tokens - tokens`).
    pub tokens: u32,
    /// Incremented on a preemption while `entries > 0`; entries of an older epoch retire as
    /// [`EntryOutcome::Stale`].
    pub preempt_epoch: u32,
    /// Async V2 output placeholders (sampled tokens not yet retired).
    pub placeholders: u16,
    /// Async V2: the earliest scheduler step eligible for this request's next decode.
    pub next_eligible_step: u64,
}

/// Speculative-decoding part of a batch entry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EntrySpec {
    /// Positions past the known sequence (valid drafts + spec padding).
    pub extra: u32,
    /// Draft tokens verification may accept (`<= extra`).
    pub valid_drafts: u32,
    /// TraceRounds pre-drawn commit count, if any.
    pub round_commits: Option<u32>,
}

/// One request's slice of a formed / submitted batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchEntry {
    /// 0 for single-rank and PP replicas; the DP-attention rank index otherwise.
    pub rank: u16,
    pub key: ReqKey,
    /// Shared with the request (a cheap clone for reports and traces).
    pub request_id: Arc<str>,
    pub attempt: u32,
    /// `num_computed_tokens` at formation.
    pub start: u32,
    /// Scheduled positions (the verify width under speculative decoding).
    pub tokens: u32,
    pub prefill: bool,
    /// The entry reaches `known_tokens + placeholders`: it samples a token.
    pub samples: bool,
    /// Async V2 need-sampled mask (equals `samples` under sync).
    pub needed: bool,
    /// The request's `preempt_epoch` at formation.
    pub epoch: u32,
    pub spec: EntrySpec,
}

/// How `Scheduler::form_batch` forms a batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FormOptions {
    /// `Auto`, or a DP-attention lockstep phase (`Prefill { admit }` / `Decode`).
    pub plan: StepPlan,
    pub async_v2: bool,
    /// Pipeline stages `P` (the async V2 stagger); 1 for `P = 1`.
    pub stages: u32,
}

impl Default for FormOptions {
    fn default() -> Self {
        Self { plan: StepPlan::Auto, async_v2: false, stages: 1 }
    }
}

/// What `Scheduler::form_batch` returns.
#[derive(Debug, Default)]
pub struct FormedBatch {
    /// `(running_idx, entry)` in running-then-admission order. The indices are valid until
    /// `submit_batch`.
    pub entries: Vec<(usize, BatchEntry)>,
    /// Requests whose prompt was refused (`refuses_prompt`, or larger than the cache).
    pub rejected: Vec<Request>,
    pub preempted: usize,
    /// Async V2 scheduler step number (0 under sync).
    pub step: u64,
}

/// Spec-verify acceptance of one entry, supplied by the executor at retirement (1-to-1 with the
/// retired entries, or an empty slice without speculation).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpecCommit {
    pub accepted_drafts: u32,
    pub next_draft_len: u32,
    pub next_round_commits: Option<u32>,
}

/// How a retired entry resolved against its request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryOutcome {
    /// The attempt is still running at the entry's epoch: its tokens commit.
    Live,
    /// The request was preempted while the entry was in flight; `delivered` is the sampled
    /// token still delivered to it (0 or 1).
    Stale { delivered: u32 },
    /// The request was cancelled or lost while the entry was in flight.
    Gone,
}

/// What `Scheduler::retire_batch` returns.
#[derive(Debug, Default)]
pub struct RetiredBatch {
    /// `(request_id, tokens committed by this batch)`.
    pub committed_tokens: Vec<(Arc<str>, u32)>,
    /// Requests whose prompt completed in this batch.
    pub prefilled: Vec<Arc<str>>,
    pub completed: Vec<Request>,
    /// Per live entry: `(request_id, was_prefill, start, tokens, num_output)`.
    pub progress: Vec<(Arc<str>, bool, u32, u32, u32)>,
    /// 1-to-1 with the retired entries.
    pub outcomes: Vec<EntryOutcome>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_the_sync_single_stage_case() {
        let o = FormOptions::default();
        assert_eq!((o.plan, o.async_v2, o.stages), (StepPlan::Auto, false, 1));
        let s = InflightState::default();
        assert_eq!((s.key, s.entries, s.tokens, s.placeholders), (ReqKey(0), 0, 0, 0));
        assert!(FormedBatch::default().entries.is_empty());
        assert!(RetiredBatch::default().outcomes.is_empty());
    }
}
