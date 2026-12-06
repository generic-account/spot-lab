//! TEMPORARY (conv-pipe, CONV-SHIM): the §2(a) scheduler ↔ executor joint contract implemented
//! over the *current* scheduler, so the executor (`engine/pipe.rs`) builds and runs before the
//! unified scheduler (conv-sched) lands. Deleted at the conv-sched merge: its inherent
//! `Scheduler` methods carry the same names and signatures and take precedence over this trait.
//!
//! * `P = 1` (no pipelined state): `form_batch` = legacy `schedule_step`, `submit_batch` does
//!   nothing, `retire_batch` = legacy `record_progress` + `reap_finished`. At sync `Q = 1` this is
//!   commit-at-retirement exactly (nothing else touches the request between form and retire).
//! * `P >= 2`: `form/submit/retire_pp_batch` with type conversion. Entries formed on this path
//!   carry [`PP_KEY`] so `submit`/`retire` know which path formed them.
//! * Async V2 at `P = 1` is not supported here ([`P1_ASYNC_V2`] = false): the engine runs such
//!   pools sync until conv-sched lands.

use std::sync::Arc;

use super::scheduler::Scheduler;
use super::{BatchEntry, EntryOutcome, EntrySpec, FormOptions, FormedBatch, PpEntry, PpEntryOutcome};
use super::{ReqKey, RetiredBatch, SpecCommit};
use crate::request::Request;

/// Marks a batch entry formed on the pipelined (`P >= 2`) path.
const PP_KEY: ReqKey = ReqKey(u32::MAX);

/// CONV-SHIM: whether `P = 1` pools may run async V2 (`Q = 2`). conv-sched supports it; the
/// legacy `schedule_step` cannot form a batch with another in flight.
pub(crate) const P1_ASYNC_V2: bool = false;

fn pp_entry(e: &BatchEntry) -> PpEntry {
    PpEntry {
        request_id: e.request_id.to_string(),
        attempt: e.attempt,
        start: e.start,
        tokens: e.tokens,
        prefill: e.prefill,
        samples: e.samples,
        needed: e.needed,
        epoch: e.epoch,
    }
}

/// The joint contract (conv-engine plan "The joint contract").
pub(crate) trait PipeContract {
    fn form_batch(&mut self, now: f64, opts: FormOptions) -> FormedBatch;
    fn submit_batch(&mut self, formed: &FormedBatch, now: f64);
    fn retire_batch(&mut self, entries: &[BatchEntry], spec_commits: &[SpecCommit], now: f64) -> RetiredBatch;
    fn cancel_running(&mut self, request_id: &str) -> Option<()>;
    fn take_handoff_ready(&mut self) -> Vec<Request>;
    fn rewind_inflight(&mut self);
    fn any_sampler_live(&self, entries: &[BatchEntry]) -> bool;
    fn has_requests(&self) -> bool;
    fn any_step_gated(&self) -> bool;
    fn take_rejected(&mut self) -> Vec<Request>;
    fn entries_in_flight(&self, request_id: &str) -> u32;
    fn retired_frontier(&self, r: &Request) -> u32;
    fn is_async_v2(&self) -> bool;
    /// CONV-SHIM only (not in the contract): async cleanup after a *waiting* request was
    /// cancelled with `cancel_request`. conv-sched's `cancel_request` does this itself.
    fn after_waiting_cancel(&mut self, r: &Request);
}

impl PipeContract for Scheduler {
    fn form_batch(&mut self, now: f64, opts: FormOptions) -> FormedBatch {
        if opts.stages > 1 {
            let f = self.form_pp_batch(now);
            let running = self.running();
            return FormedBatch {
                entries: f
                    .entries
                    .into_iter()
                    .map(|(i, e)| {
                        let r = &running[i];
                        (i, BatchEntry {
                            rank: 0,
                            key: PP_KEY,
                            request_id: Arc::from(e.request_id.as_str()),
                            attempt: e.attempt,
                            start: e.start,
                            tokens: e.tokens,
                            prefill: e.prefill,
                            samples: e.samples,
                            needed: e.needed,
                            epoch: e.epoch,
                            spec: EntrySpec { extra: 0, valid_drafts: 0, round_commits: r.pending_round_commits },
                        })
                    })
                    .collect(),
                rejected: f.completed,
                preempted: f.preempted,
                step: f.step,
            };
        }
        let d = self.schedule_step(now, opts.plan);
        let running = self.running();
        let entries = d
            .batch
            .iter()
            .map(|s| {
                let r = &running[s.idx];
                let extra = r.spec_extra.min(s.num_tokens);
                let samples = r.num_computed_tokens + s.num_tokens - extra >= r.prefill_len();
                (s.idx, BatchEntry {
                    rank: 0,
                    key: ReqKey(0),
                    request_id: Arc::from(r.request_id.as_str()),
                    attempt: r.submission_attempt,
                    start: r.num_computed_tokens,
                    tokens: s.num_tokens,
                    prefill: r.is_prefill(),
                    samples,
                    needed: samples,
                    epoch: 0,
                    spec: EntrySpec {
                        extra,
                        valid_drafts: r.spec_valid_drafts,
                        round_commits: r.pending_round_commits,
                    },
                })
            })
            .collect();
        let out = FormedBatch { entries, rejected: d.completed, preempted: d.num_preempted, step: 0 };
        self.recycle_batch(d.batch);
        out
    }

    fn submit_batch(&mut self, formed: &FormedBatch, now: f64) {
        if formed.entries.first().is_some_and(|(_, e)| e.key == PP_KEY) {
            let entries: Vec<(usize, PpEntry)> = formed.entries.iter().map(|(i, e)| (*i, pp_entry(e))).collect();
            self.submit_pp_batch(&entries, now);
        }
    }

    fn retire_batch(&mut self, entries: &[BatchEntry], spec_commits: &[SpecCommit], now: f64) -> RetiredBatch {
        if entries.first().is_some_and(|e| e.key == PP_KEY) {
            let pe: Vec<PpEntry> = entries.iter().map(pp_entry).collect();
            let r = self.retire_pp_batch(&pe, now);
            return RetiredBatch {
                committed_tokens: r.tokens.into_iter().map(|(id, n)| (Arc::from(id.as_str()), n)).collect(),
                prefilled: r.prefilled.iter().map(|id| Arc::from(id.as_str())).collect(),
                completed: r.completed,
                progress: r
                    .progress
                    .into_iter()
                    .map(|(id, p, s, t, n)| (Arc::from(id.as_str()), p, s, t, n))
                    .collect(),
                outcomes: r
                    .outcomes
                    .into_iter()
                    .map(|o| match o {
                        PpEntryOutcome::Live => EntryOutcome::Live,
                        PpEntryOutcome::Stale { delivered } => EntryOutcome::Stale { delivered },
                        PpEntryOutcome::Gone => EntryOutcome::Gone,
                    })
                    .collect(),
            };
        }
        let mut out = RetiredBatch::default();
        let max_model_len = self.config().max_model_len;
        for (j, e) in entries.iter().enumerate() {
            let Some(idx) = self
                .running()
                .iter()
                .position(|r| *r.request_id == *e.request_id && r.submission_attempt == e.attempt)
            else {
                out.outcomes.push(EntryOutcome::Gone);
                continue;
            };
            let req = &self.running()[idx];
            let extra = e.spec.extra;
            // Commit rule (decision 2): prefill advances by the chunk; a decode by its bonus
            // token plus the accepted drafts, capped at the output still to produce and at
            // `max_model_len` (a NIXL prefill call is exempt).
            let adv = if e.prefill {
                e.tokens - extra
            } else {
                let accepted = spec_commits.get(j).map_or(0, |c| c.accepted_drafts);
                let n_out = req.num_output_tokens;
                let mut target = req.target_output_tokens;
                if let (Some(m), None) = (max_model_len, req.pd_base) {
                    target = target.min(m.saturating_sub(req.num_prompt_tokens));
                }
                (e.tokens - extra + accepted).min(target.saturating_sub(n_out).max(1))
            };
            let produced = self.record_progress(idx, adv, now);
            if produced > 0 {
                out.committed_tokens.push((e.request_id.clone(), produced));
                if e.prefill {
                    out.prefilled.push(e.request_id.clone());
                }
            }
            out.progress.push((e.request_id.clone(), e.prefill, e.start, e.tokens, produced));
            out.outcomes.push(EntryOutcome::Live);
        }
        self.reap_finished(now, &mut out.completed);
        out
    }

    fn cancel_running(&mut self, request_id: &str) -> Option<()> {
        // A running request is in no transfer queue, so `now` is never read.
        let r = self.cancel_request(request_id, 0.0)?;
        self.pp_forget_cancelled(&r);
        Some(())
    }

    fn take_handoff_ready(&mut self) -> Vec<Request> {
        self.take_pp_prefill_complete()
    }

    fn rewind_inflight(&mut self) {
        // Nothing advances at submission at P = 1; P >= 2 frontiers are rewound with the
        // requests (`lose_worker`), so only the in-flight bookkeeping goes.
        self.pp_reset();
    }

    fn any_sampler_live(&self, entries: &[BatchEntry]) -> bool {
        let pe: Vec<PpEntry> = entries.iter().map(pp_entry).collect();
        self.pp_any_sampler_live(&pe)
    }

    fn has_requests(&self) -> bool {
        self.pp_has_requests()
    }

    fn any_step_gated(&self) -> bool {
        self.pp_any_step_gated()
    }

    fn take_rejected(&mut self) -> Vec<Request> {
        self.pp_take_rejected()
    }

    fn entries_in_flight(&self, request_id: &str) -> u32 {
        self.pp_entries_in_flight(request_id)
    }

    fn retired_frontier(&self, r: &Request) -> u32 {
        self.pp_retired_frontier(r)
    }

    fn is_async_v2(&self) -> bool {
        self.pp_is_async()
    }

    fn after_waiting_cancel(&mut self, r: &Request) {
        self.pp_forget_cancelled(r);
    }
}
