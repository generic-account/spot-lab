//! SPOTLAB: PP (docs/design/pp.md §2.2, §3.2, §3.3). Batch formation for a
//! pipelined replica with more than one stage: vLLM 0.32 V1's one scheduler
//! feeding a bounded FIFO of in-flight batches (sync V1, `Q = P`).
//!
//! * The scheduled frontier (`num_computed_tokens`) advances when a batch is
//!   submitted; output tokens (the committed frontier) only when it retires.
//!   Known, unscheduled prompt positions can enter the next batch while
//!   earlier chunks fly; a request whose scheduled frontier reached its
//!   known tokens waits for the sampled token (sync scheduling) and is
//!   skipped meanwhile (§3.3 A2).
//! * Each batch starts with fresh budgets: `max_num_batched_tokens` and
//!   `max_num_scheduled_tokens` (every token consumes one of each), and
//!   `long_prefill_token_threshold` caps a chunk only when positive and
//!   more than one request is running or waiting. Admitted requests count
//!   once across the pipeline against `max_num_seqs`.
//! * KV (§3.3 A3): whole-sequence admission as configured. On a running
//!   request's allocation failure the scheduler preempts the FCFS running
//!   tail, even with work in flight, and frees its blocks now. The outputs
//!   of its in-flight entries come back stale: they still deliver their
//!   sampled token but record no progress, and the request is not
//!   re-admitted until they drain. Preempting the request being grown ends
//!   the running pass; any preemption skips the waiting pass, which also
//!   stops at the first request failing the KV gate.
//! * Prefix hashes publish at schedule time (§3.3 A4), as vLLM's
//!   `allocate_slots` caches full blocks up to the scheduled frontier; hits
//!   are capped at `num_tokens − 1`, block-aligned. As vLLM's request block
//!   hasher covers generated tokens too, every full block of prompt plus
//!   delivered output is hashed (output blocks with a per-request synthetic
//!   hash): freed full output blocks join the LRU tail instead of being
//!   reused first, and a preempted request can hit its own output blocks. A later batch reads them
//!   only after the earlier batch wrote them, since every stage runs batches
//!   in FIFO order; a fenced worker discards its whole KV.
//! * Cancellation frees the blocks at once (§3.3 A5); in-flight entries
//!   keep their timing and their outputs are ignored.
//!
//! * Async V2 (`runner = "async_v2"`, §3.3 A8): every formation is one
//!   scheduler step. A request's sampling entry adds an output placeholder
//!   and makes it eligible again `P` steps later, so its next decode (the
//!   placeholder position) is formed before the sampled token returns. A
//!   request whose in-flight decode yields its length cap's last token is
//!   skipped, and positions are clipped at `max_model_len − 1`; the cap is
//!   the trace length under `async_stop = "max_tokens"` and vLLM's default
//!   `max_model_len − prompt` under EOS (default), where a stop below it
//!   wastes one decode. Preemption zeroes the placeholders; the eligible
//!   step stays. A finish or abort makes the next schedule a (possibly
//!   zero-row) cleanup step; output arrival caches full blocks up to
//!   `computed − placeholders`; the sampled-token ring needs only rows
//!   vLLM's need-sampled mask keeps.
//!
//! PP pools are HBM-only and run without speculation, DP-attention or the
//! overlap scheduler (rejected at configuration).

use std::collections::{HashMap, HashSet};

use super::*;
use crate::config::{AsyncStop, PpRunner};

/// Per-scheduler PP state.
#[derive(Debug, Default)]
pub(crate) struct PpState {
    /// In-flight entries per `(request, attempt)`.
    inflight: HashMap<(String, u32), u32>,
    /// SPOTLAB: PP package 4 (review). Positions in flight per `(request,
    /// attempt)`: the scheduled frontier less these is the retired one.
    inflight_tokens: HashMap<(String, u32), u32>,
    /// Preemptions with entries in flight per `(request, attempt)`: entries
    /// of an older epoch are stale.
    epochs: HashMap<(String, u32), u32>,
    /// Stages `P` (the async decode stagger).
    stages: u32,
    /// Async V2: scheduler steps formed so far (vLLM `current_step`).
    step: u64,
    /// Async V2 per-`(request, attempt)` state.
    asynch: HashMap<(String, u32), AsyncReq>,
    /// Async V2: finished or aborted ids not yet carried by a schedule
    /// (vLLM `finished_req_ids`; `has_requests()` counts them).
    pending_free: bool,
}

/// Async V2 state of one request attempt (pp.md §3.3 A8).
#[derive(Debug, Default, Clone, Copy)]
struct AsyncReq {
    /// vLLM `num_output_placeholders`: sampled tokens not yet returned.
    placeholders: u32,
    /// vLLM `next_decode_eligible_step`.
    next_eligible: u64,
}

/// One request's share of a submitted batch: `tokens` positions from
/// `start`, classified at submission. `samples`: the entry reaches the
/// request's known tokens, so its retirement samples the next token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PpEntry {
    pub request_id: String,
    pub attempt: u32,
    pub start: u32,
    pub tokens: u32,
    pub prefill: bool,
    pub samples: bool,
    /// Async V2: a sampling row a later step reads from the sampled-token
    /// ring (vLLM `compute_need_sampled_mask`): not a final prefill row
    /// whose token reaches the length cap. Equals `samples` under sync.
    pub needed: bool,
    /// The request's preemption epoch at formation.
    pub epoch: u32,
}

/// What [`Scheduler::form_pp_batch`] selected.
#[derive(Debug, Default)]
pub struct PpFormed {
    /// `(running index, entry)` in running order, then admissions. Indices
    /// stay valid until [`Scheduler::submit_pp_batch`].
    pub entries: Vec<(usize, PpEntry)>,
    /// Requests refused at submission (context larger than the KV cache).
    pub completed: Vec<Request>,
    pub preempted: usize,
    /// Async V2: this formation's scheduler step (0 under sync V1).
    pub step: u64,
}

/// What a batch's retirement committed.
#[derive(Debug, Default)]
pub struct PpRetired {
    /// Output tokens committed now, per request, in entry order.
    pub tokens: Vec<(String, u32)>,
    /// Requests whose prefill (or resume recompute) sampled a token now.
    pub prefilled: Vec<String>,
    /// Requests finished now, reaped with their KV freed.
    pub completed: Vec<Request>,
    /// Per live entry: `(request, was prefill, start, tokens, output)`.
    pub progress: Vec<(String, bool, u32, u32, u32)>,
    /// SPOTLAB: per-pass tables. How each entry of the batch ended, in entry order (write-only).
    pub outcomes: Vec<PpEntryOutcome>,
}

/// SPOTLAB: per-pass tables. The retirement outcome of one batch entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PpEntryOutcome {
    /// Its attempt is live: progress (and its token, if it sampled) committed.
    Live,
    /// Stale (A3): its request was preempted while the entry was in flight; `delivered` sampled
    /// tokens (0 or 1) still reached the waiting request.
    Stale { delivered: u32 },
    /// Its attempt is gone (cancelled, or finished before the entry retired): output ignored.
    Gone,
}

fn key(r: &Request) -> (String, u32) {
    (r.request_id.clone(), r.submission_attempt)
}

impl Scheduler {
    /// Make this a pipelined PP scheduler of `stages` (> 1) stages.
    pub(crate) fn enable_pp(&mut self, stages: u32) {
        self.pp = Some(PpState { stages, ..PpState::default() });
    }

    /// Whether this scheduler runs the async V2 runner (pp.md §3.3 A8).
    pub(crate) fn pp_is_async(&self) -> bool {
        self.config.pipeline.runner() == PpRunner::AsyncV2
    }

    /// vLLM `has_requests()`: anything running or waiting, or (async V2)
    /// finished/aborted ids the next schedule must carry to the workers.
    pub(crate) fn pp_has_requests(&self) -> bool {
        !self.running.is_empty()
            || !self.waiting.is_empty()
            || self.pp.as_ref().is_some_and(|pp| pp.pending_free)
    }

    /// vLLM admission (input processor), every runner and PP depth: with a
    /// serving `max_model_len`, a prompt of `max_model_len` or more is
    /// refused (pp.md §9 "Length stop at `max_model_len`").
    pub(crate) fn pp_refuses_prompt(&self, r: &Request) -> bool {
        self.config.max_model_len.is_some_and(|m| r.num_prompt_tokens >= m)
    }

    /// Positions `r` computes at most: the length stop at `max_model_len`
    /// bounds them at `max_model_len − 1`.
    pub(crate) fn pp_context_positions(&self, r: &Request) -> u32 {
        let planned = r.planned_positions();
        match self.config.max_model_len {
            Some(m) => planned.min(m.saturating_sub(1)),
            None => planned,
        }
    }

    /// Positions the scheduler plans `r` for (prompt + max output, its
    /// visible bound), capped like `pp_context_positions` by the length stop
    /// at `max_model_len − 1`: the preemption-free gate's footprint.
    pub(crate) fn peak_context_positions(&self, r: &Request) -> u32 {
        let total = r.total_tokens();
        match self.config.max_model_len {
            Some(m) => total.min(m.saturating_sub(1)),
            None => total,
        }
    }

    /// vLLM `check_stop` (sched/utils.py:114-118), every runner and PP
    /// depth: a request ends once prompt + output reaches `max_model_len`
    /// (LENGTH_CAPPED): its target becomes the tokens it has.
    /// Review r3: a NIXL prefill call (`pd_base`) is not stopped here: its
    /// one internal token is its whole budget (vLLM `max_tokens = 1`) and it
    /// hands off either way; the client's target stays for the decoder,
    /// which applies its own length limit.
    pub(crate) fn pp_length_stop(config: &SchedulerConfig, r: &mut Request) {
        if config
            .max_model_len
            .is_some_and(|m| r.num_prompt_tokens + r.num_output_tokens >= m)
            && !r.is_finished()
            && r.pd_base.is_none()
        {
            r.target_output_tokens = r.num_output_tokens;
        }
    }

    /// Async V2: a finish or abort queues its id for the next schedule.
    fn pp_mark_freed(&mut self) {
        if self.pp_is_async() {
            if let Some(pp) = self.pp.as_mut() {
                pp.pending_free = true;
            }
        }
    }

    /// A waiting request of this PP scheduler was cancelled (removed by
    /// [`Self::cancel_request`]): drop its async state and, under async V2,
    /// queue its id for a cleanup step.
    pub(crate) fn pp_forget_cancelled(&mut self, r: &Request) {
        if let Some(pp) = self.pp.as_mut() {
            pp.asynch.remove(&key(r));
        }
        self.pp_mark_freed();
    }

    /// SPOTLAB: detection delay (arch §8.9). Forget every in-flight entry
    /// and async V2 placeholder (the worker was killed); the stage count
    /// stays.
    pub(crate) fn pp_reset(&mut self) {
        if let Some(pp) = self.pp.as_mut() {
            *pp = PpState { stages: pp.stages, ..PpState::default() };
        }
    }

    /// Async V2 placeholders and in-flight entries outstanding, summed over
    /// request attempts (tests).
    #[cfg(test)]
    pub(crate) fn pp_outstanding(&self) -> (u32, u32) {
        self.pp.as_ref().map_or((0, 0), |pp| {
            (pp.asynch.values().map(|a| a.placeholders).sum(), pp.inflight.values().sum())
        })
    }

    /// Requests refused at submission, taken without forming a batch.
    pub(crate) fn pp_take_rejected(&mut self) -> Vec<Request> {
        std::mem::take(&mut self.rejected)
    }

    fn pp_async_req(&self, r: &Request) -> AsyncReq {
        self.pp
            .as_ref()
            .and_then(|p| p.asynch.get(&key(r)))
            .copied()
            .unwrap_or_default()
    }

    /// Async V2: whether a running request waits for its decode step
    /// (`current_step < next_decode_eligible_step`) after the formation at
    /// `step`, so stepping the engine alone will make it eligible.
    pub(crate) fn pp_any_step_gated(&self) -> bool {
        let Some(pp) = self.pp.as_ref() else {
            return false;
        };
        self.running
            .iter()
            .any(|r| pp.asynch.get(&key(r)).is_some_and(|a| a.next_eligible > pp.step))
    }

    /// Async V2: whether any of a batch's needed sampling rows still belongs
    /// to a live attempt (running, not preempted since): vLLM's sampled-token
    /// ring skips a step whose needed rows were all freed (pp.md §3.3 A8).
    pub(crate) fn pp_any_sampler_live(&self, entries: &[PpEntry]) -> bool {
        let running: HashSet<(&str, u32)> = self
            .running
            .iter()
            .map(|r| (r.request_id.as_str(), r.submission_attempt))
            .collect();
        entries.iter().any(|e| {
            e.needed
                && running.contains(&(e.request_id.as_str(), e.attempt))
                && self
                    .pp
                    .as_ref()
                    .map_or(0, |pp| pp.epochs.get(&(e.request_id.clone(), e.attempt)).copied().unwrap_or(0))
                    == e.epoch
        })
    }

    fn pp_inflight(&self, r: &Request) -> u32 {
        self.pp
            .as_ref()
            .and_then(|p| p.inflight.get(&key(r)))
            .copied()
            .unwrap_or(0)
    }

    /// New positions `r` may compute now: its known tokens (plus its output
    /// placeholders under async V2) past the scheduled frontier (0 once
    /// finished or, sync, awaiting a sampled token). Async V2 clips at
    /// `max_model_len − 1` (vLLM `scheduler.py:714-721`).
    fn pp_new_tokens(&self, r: &Request) -> u32 {
        if r.is_finished() {
            return 0;
        }
        let n = (Self::known_tokens(r) + self.pp_async_req(r).placeholders).saturating_sub(r.num_computed_tokens);
        match self.config.max_model_len {
            Some(m) if self.pp_is_async() => n.min(m.saturating_sub(r.num_computed_tokens + 1)),
            _ => n,
        }
    }

    /// Async V2: the request's output length cap (vLLM `max_tokens`): the
    /// trace length under `async_stop = "max_tokens"`, else vLLM's default
    /// `max_model_len − prompt` (the EOS position is the trace length, below
    /// it); never above `max_model_len − prompt` (pp.md §3.3 A8).
    fn pp_async_cap(&self, r: &Request) -> u64 {
        let room = self
            .config
            .max_model_len
            .map_or(u64::MAX, |m| u64::from(m.saturating_sub(r.num_prompt_tokens)));
        let cap = match self.config.pipeline.async_stop() {
            AsyncStop::MaxTokens => room.min(u64::from(r.max_output_tokens)),
            AsyncStop::Eos => room,
        };
        // Review r3: a NIXL prefill call samples one internal token (vLLM's
        // P/D proxy sends `max_tokens = 1`): its cap is its outputs + 1.
        match r.pd_base {
            Some(b) => cap.min(u64::from(b) + 1),
            None => cap,
        }
    }

    /// Async V2 running-pass skips (vLLM `scheduler.py:660-684`): the length
    /// skip once the in-flight decode yields the cap's last token (either
    /// stop mode), and the decode stagger.
    fn pp_async_skip(&self, r: &Request, step: u64) -> bool {
        let a = self.pp_async_req(r);
        if a.placeholders > 0
            && (u64::from(r.num_computed_tokens) + 2).saturating_sub(u64::from(a.placeholders))
                >= u64::from(r.num_prompt_tokens).saturating_add(self.pp_async_cap(r))
        {
            return true;
        }
        step < a.next_eligible
    }

    fn pp_epoch(&self, r: &Request) -> u32 {
        self.pp
            .as_ref()
            .and_then(|pp| pp.epochs.get(&key(r)).copied())
            .unwrap_or(0)
    }

    fn pp_entry(&self, r: &Request, tokens: u32) -> PpEntry {
        let prefill = r.is_prefill();
        let samples = r.num_computed_tokens + tokens >= Self::known_tokens(r) + self.pp_async_req(r).placeholders;
        // A8 need-sampled mask (vLLM pp_utils.py:38-52): a final prefill row
        // whose one token reaches the length cap is not read back.
        // Review r3: a NIXL prefill call's sampling row is its last known
        // token (its prompt in vLLM, client outputs included), whose one
        // token is its cap's last.
        let last_row = match r.pd_base {
            Some(_) => Self::known_tokens(r),
            None => r.prefill_len(),
        };
        let needed = samples
            && !(self.pp_is_async()
                && (prefill || r.pd_base.is_some())
                && u64::from(last_row) + 1
                    >= u64::from(r.num_prompt_tokens).saturating_add(self.pp_async_cap(r)));
        PpEntry {
            epoch: self.pp_epoch(r),
            request_id: r.request_id.clone(),
            attempt: r.submission_attempt,
            start: r.num_computed_tokens,
            tokens,
            prefill,
            samples,
            needed,
        }
    }

    /// The waiting request to admit next: the policy's pick, skipping
    /// preempted requests whose stale output is still in flight (A3). FCFS
    /// takes the first such request in queue order.
    fn pp_next_waiting(&self) -> Option<usize> {
        let first = self.waiting.iter().position(|r| self.pp_inflight(r) == 0)?;
        if first == 0 {
            return Some(self.select_next_waiting_request());
        }
        match self.policy {
            SchedulingPolicy::FCFS | SchedulingPolicy::Priority => Some(first),
            // Other policies only see a drained queue; with output in flight
            // they wait for it.
            _ => None,
        }
    }

    /// Form the next batch (pp.md §3.2 as amended by §3.3). Allocates KV for
    /// the selected positions but leaves the scheduled frontier where it is,
    /// so the caller can price the batch from the requests as they stand;
    /// then [`Self::submit_pp_batch`].
    pub(crate) fn form_pp_batch(&mut self, now: f64) -> PpFormed {
        let mut out = PpFormed::default();
        self.kv_cache_manager.begin_step();
        out.completed.append(&mut self.rejected);
        let batched = self.config.max_num_batched_tokens;
        let mut budget = self
            .config
            .pipeline
            .max_num_scheduled_tokens
            .unwrap_or(batched)
            .min(batched);
        let cap = self.long_prefill_cap();
        // Async V2: every formation is one scheduler step (A8).
        let asynch = self.pp_is_async();
        if asynch {
            let pp = self.pp.as_mut().expect("a PP scheduler");
            pp.step += 1;
            out.step = pp.step;
            // This step carries the finished/aborted ids (cleanup step).
            pp.pending_free = false;
        }

        // Running requests first, in order; one with nothing eligible (its
        // work in flight) is skipped (A2).
        let mut idx = 0;
        'running: while idx < self.running.len() && budget > 0 {
            Self::extend_output_hashes(&self.config, &self.kv_cache_manager, &mut self.running[idx]);
            if asynch && self.pp_async_skip(&self.running[idx], out.step) {
                idx += 1;
                continue;
            }
            let tokens = self.pp_new_tokens(&self.running[idx]).min(budget).min(cap);
            if tokens == 0 {
                idx += 1;
                continue;
            }
            loop {
                let need = self.kv_cache_manager.blocks_needed(&self.running[idx], tokens);
                // Free blocks include unreferenced cached ones, which the
                // allocation reclaims.
                if need == 0 || self.kv_cache_manager.num_free_blocks() >= need {
                    break;
                }
                // A3: preempt the FCFS tail, in flight or not (never one
                // selected in this batch: those precede `idx`).
                let tail = self.running.len() - 1;
                let mut victim = self.running.remove(tail);
                if self.pp_inflight(&victim) > 0 {
                    let k = key(&victim);
                    *self.pp.as_mut().unwrap().epochs.entry(k).or_default() += 1;
                }
                // A8: placeholders are zeroed; the eligible step stays.
                if let Some(a) = self.pp.as_mut().unwrap().asynch.get_mut(&key(&victim)) {
                    a.placeholders = 0;
                }
                self.preempt_request(&mut victim);
                self.waiting.push_front(victim);
                out.preempted += 1;
                if tail == idx {
                    // The request being grown: the running pass ends.
                    break 'running;
                }
            }
            self.kv_cache_manager
                .allocate_blocks(&mut self.running[idx], tokens)
                .expect("free-block check above guarantees allocation");
            let r = &self.running[idx];
            let before = r.num_computed_tokens;
            self.kv_cache_manager
                .publish_boundary_states(r, before, before + tokens);
            out.entries.push((idx, self.pp_entry(r, tokens)));
            budget -= tokens;
            idx += 1;
        }

        // Then admissions (FCFS), unless growth preempted. A preempted
        // request waits until its stale output drains.
        if out.preempted > 0 {
            return out;
        }
        while budget > 0 && self.seqs_held() < self.config.max_num_seqs as usize {
            let Some(pos) = self.pp_next_waiting() else {
                break;
            };
            Self::extend_output_hashes(&self.config, &self.kv_cache_manager, &mut self.waiting[pos]);
            let request = &self.waiting[pos];
            let lookup = self.kv_cache_manager.peek_prefix_cache(request);
            let known = Self::known_tokens(request);
            // A4: hits capped at num_tokens − 1, block-aligned.
            let cached = self.usable_cached_tokens(request, lookup.hbm_tokens);
            let tokens = known.saturating_sub(cached).min(budget).min(cap);
            if tokens == 0 {
                break;
            }
            let chunk_end = cached + tokens;
            let gate = match self.config.admission {
                AdmissionRule::FullSequence => chunk_end.max(known),
                AdmissionRule::FirstChunk => chunk_end,
            };
            if !self.kv_cache_manager.can_grow_to_cached(request, gate, cached) {
                break;
            }
            let mut request = self.waiting.remove(pos).unwrap();
            self.kv_cache_manager.record_prefix_lookup(&lookup);
            request.num_cached_tokens = cached;
            match request.lookup.as_mut() {
                Some(l) => l.lookups += 1,
                None => {
                    request.lookup = Some(crate::request::LookupRecord {
                        at: now,
                        hbm_tokens: cached,
                        tier_tokens: 0,
                        promote_start: None,
                        promote_land: None,
                        lookups: 1,
                    })
                }
            }
            request.num_computed_tokens = cached;
            self.kv_cache_manager.touch_boundary_state(&request, cached);
            self.kv_cache_manager
                .allocate_blocks(&mut request, tokens)
                .expect("free-block check above guarantees allocation");
            self.kv_cache_manager
                .publish_boundary_states(&request, cached, chunk_end);
            out.entries.push((self.running.len(), self.pp_entry(&request, tokens)));
            self.running.push(request);
            budget -= tokens;
        }
        out
    }

    /// Submit the formed batch: advance each request's scheduled frontier
    /// and count its entry in flight until it retires.
    pub(crate) fn submit_pp_batch(&mut self, entries: &[(usize, PpEntry)], now: f64) {
        let asynch = self.pp_is_async();
        let pp = self.pp.as_mut().expect("a PP scheduler");
        for (idx, e) in entries {
            let r = &mut self.running[*idx];
            debug_assert_eq!(r.request_id, e.request_id);
            r.num_computed_tokens += e.tokens;
            r.last_pass.get_or_insert((now, 0));
            *pp.inflight.entry((e.request_id.clone(), e.attempt)).or_default() += 1;
            *pp.inflight_tokens.entry((e.request_id.clone(), e.attempt)).or_default() += e.tokens;
            // A8: a sampling entry (not a non-final prefill chunk) adds a
            // placeholder and staggers the request's next decode by P steps.
            if asynch && e.samples {
                let a = pp.asynch.entry((e.request_id.clone(), e.attempt)).or_default();
                a.placeholders += 1;
                a.next_eligible = pp.step + u64::from(pp.stages);
            }
        }
    }

    /// Retire a batch at its final-stage completion: commit the sampled
    /// tokens and progress of live entries, deliver stale entries' sampled
    /// tokens to their preempted requests (no progress), ignore cancelled
    /// attempts' outputs, and reap finished requests.
    pub(crate) fn retire_pp_batch(&mut self, entries: &[PpEntry], now: f64) -> PpRetired {
        let mut out = PpRetired::default();
        let asynch = self.pp_is_async();
        for e in entries {
            let pp = self.pp.as_mut().expect("a PP scheduler");
            let k = (e.request_id.clone(), e.attempt);
            if let Some(n) = pp.inflight.get_mut(&k) {
                *n -= 1;
                if *n == 0 {
                    pp.inflight.remove(&k);
                }
            }
            if let Some(n) = pp.inflight_tokens.get_mut(&k) {
                *n = n.saturating_sub(e.tokens);
                if *n == 0 {
                    pp.inflight_tokens.remove(&k);
                }
            }
            let current = pp.epochs.get(&k).copied().unwrap_or(0);
            let same = |r: &Request| r.request_id == e.request_id && r.submission_attempt == e.attempt;
            if e.epoch == current {
                let Some(i) = self.running.iter().position(same) else {
                    out.outcomes.push(PpEntryOutcome::Gone);
                    continue; // cancelled
                };
                let r = &mut self.running[i];
                let mut produced = 0;
                if e.samples && !r.is_finished() {
                    if r.num_output_tokens == 0 && r.first_token_time.is_none() {
                        r.first_token_time = Some(now);
                    }
                    if let Some(a) = pp.asynch.get_mut(&k) {
                        a.placeholders = a.placeholders.saturating_sub(1);
                    }
                    r.num_output_tokens += 1;
                    Self::pp_length_stop(&self.config, r);
                    r.resuming = false;
                    produced = 1;
                    out.tokens.push((e.request_id.clone(), 1));
                    if e.prefill {
                        out.prefilled.push(e.request_id.clone());
                    }
                    if asynch {
                        // A8 output-arrival caching (vLLM async_scheduler.py:
                        // 58-77): a running request caches the full blocks of
                        // `computed − placeholders` positions, its new token
                        // hashed. Publication only: the frontier is restored.
                        let ph = pp.asynch.get(&k).map_or(0, |a| a.placeholders);
                        Self::extend_output_hashes(&self.config, &self.kv_cache_manager, r);
                        let computed = r.num_computed_tokens;
                        r.num_computed_tokens = computed.saturating_sub(ph);
                        let got = self.kv_cache_manager.allocate_blocks(r, 0);
                        r.num_computed_tokens = computed;
                        debug_assert_eq!(got, Some(0), "arrival caching allocates nothing");
                    }
                }
                r.last_pass = Some((now, produced));
                out.progress
                    .push((e.request_id.clone(), e.prefill, e.start, e.tokens, produced));
                out.outcomes.push(PpEntryOutcome::Live);
            } else if e.samples {
                // Stale (A3): the preempted request, waiting for its drain,
                // still receives the sampled token; its recompute covers it.
                let Some(i) = self.waiting.iter().position(same) else {
                    out.outcomes.push(PpEntryOutcome::Gone);
                    continue; // cancelled since
                };
                let r = &mut self.waiting[i];
                if r.is_finished() {
                    out.outcomes.push(PpEntryOutcome::Stale { delivered: 0 });
                    continue;
                }
                if r.num_output_tokens == 0 && r.first_token_time.is_none() {
                    r.first_token_time = Some(now);
                }
                r.num_output_tokens += 1;
                Self::pp_length_stop(&self.config, r);
                out.tokens.push((e.request_id.clone(), 1));
                out.outcomes.push(PpEntryOutcome::Stale { delivered: 1 });
                if r.is_finished() {
                    // Its blocks were freed at preemption.
                    let r = self.waiting.remove(i).unwrap();
                    out.completed.push(r);
                }
            } else {
                out.outcomes.push(PpEntryOutcome::Stale { delivered: 0 });
            }
        }
        self.reap_finished(now, &mut out.completed);
        if let Some(pp) = self.pp.as_mut() {
            for r in &out.completed {
                pp.asynch.remove(&key(r));
            }
        }
        if !out.completed.is_empty() {
            self.pp_mark_freed();
        }
        out
    }

    /// Cancel running `request_id` now (A5): it leaves `running` and its
    /// blocks free; outputs of its in-flight entries are ignored.
    pub(crate) fn pp_cancel_running(&mut self, request_id: &str) -> Option<()> {
        let i = self.running.iter().position(|r| r.request_id == request_id)?;
        let mut r = self.running.remove(i);
        self.kv_cache_manager.free_request(&mut r);
        self.pp_forget_cancelled(&r);
        Some(())
    }

    /// SPOTLAB: PP package 4. Entries of `request_id` (any attempt) still in
    /// flight: a request may leave the pipeline (hand-off, migration freeze)
    /// only with none.
    pub(crate) fn pp_entries_in_flight(&self, request_id: &str) -> u32 {
        self.pp.as_ref().map_or(0, |p| {
            p.inflight.iter().filter(|((id, _), _)| id == request_id).map(|(_, &n)| n).sum()
        })
    }

    /// SPOTLAB: PP package 4 (review). Running `r`'s retired frontier: the
    /// positions whose batches have completed the final stage (the scheduled
    /// frontier less its live entries in flight). KV is computed only up to
    /// here.
    pub(crate) fn pp_retired_frontier(&self, r: &Request) -> u32 {
        let flying = self
            .pp
            .as_ref()
            .and_then(|p| p.inflight_tokens.get(&key(r)))
            .copied()
            .unwrap_or(0);
        r.num_computed_tokens.saturating_sub(flying)
    }

    /// SPOTLAB: PP package 4. A disaggregated prefill replica: remove and
    /// return every running request whose prefill is complete, with no
    /// entry in flight, and which is not finished ([`Self::take_prefill_complete`]
    /// for the pipeline). They keep their blocks until the hand-off drains.
    pub(crate) fn take_pp_prefill_complete(&mut self) -> Vec<Request> {
        let mut handed = Vec::new();
        let mut i = 0;
        while i < self.running.len() {
            let r = &self.running[i];
            // The final prompt row's batch has retired (review): the retired
            // frontier, not the scheduled one, reaches the prefill length.
            // Review r3: a NIXL prefill call (`pd_base`) is complete once its
            // internal sample has retired, i.e. its pass through the last
            // known token (review r5: its prefill length is `P + k`, every
            // known token, in this and the pass path alike).
            if r.pd_sampled()
                && self.pp_retired_frontier(r) >= r.prefill_len()
                && !r.is_finished()
                && self.pp_inflight(r) == 0
            {
                let r = self.running.remove(i);
                // Review r3: it leaves this scheduler, as a finish does: its
                // async state goes and (async V2) its id rides the next
                // schedule's cleanup.
                if let Some(pp) = self.pp.as_mut() {
                    pp.asynch.remove(&key(&r));
                }
                self.pp_mark_freed();
                handed.push(r);
            } else {
                i += 1;
            }
        }
        handed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    /// A PP scheduler over the test model with `blocks` KV blocks.
    fn pp_scheduler(edit: impl FnOnce(&mut SchedulerConfig), blocks: u64) -> Scheduler {
        let mut config = Config::test_default();
        config.scheduler.enable_chunked_prefill = true;
        config.scheduler.long_prefill_token_threshold = 0;
        config.scheduler.admission = AdmissionRule::FullSequence;
        edit(&mut config.scheduler);
        let model = config.model.clone();
        let bs = config.scheduler.block_size;
        let bytes = blocks * model.kv_block_bytes(bs);
        let state = config.model.per_sequence_state_bytes();
        let kv = KVCacheManager::new(bytes, bs, move |t| model.kv_storage_bytes(t), state, true);
        let mut s = Scheduler::new(config.scheduler, kv);
        s.enable_pp(2);
        s
    }

    fn req(id: &str, prompt: u32, output: u32) -> Request {
        Request::new(id.into(), 0, 0.0, prompt, output)
    }

    fn form_submit(s: &mut Scheduler, now: f64) -> Vec<PpEntry> {
        let f = s.form_pp_batch(now);
        s.submit_pp_batch(&f.entries, now);
        f.entries.into_iter().map(|(_, e)| e).collect()
    }

    fn shape(es: &[PpEntry]) -> Vec<(&str, u32, u32)> {
        es.iter().map(|e| (e.request_id.as_str(), e.start, e.tokens)).collect()
    }

    #[test]
    fn prompt_chunks_flow_while_earlier_chunks_fly_and_decode_waits_for_its_token() {
        let mut s = pp_scheduler(|c| c.max_num_batched_tokens = 10, 1000);
        s.add_request(req("a", 25, 3));
        let b0 = form_submit(&mut s, 0.0);
        let b1 = form_submit(&mut s, 0.0);
        let b2 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b0), vec![("a", 0, 10)]);
        assert_eq!(shape(&b1), vec![("a", 10, 10)]);
        assert_eq!(shape(&b2), vec![("a", 20, 5)]);
        assert!(b2[0].samples && !b1[0].samples);
        // The prompt frontier is exhausted: nothing more until a token.
        assert!(s.form_pp_batch(0.0).entries.is_empty());
        assert!(s.retire_pp_batch(&b0, 1.0).tokens.is_empty());
        assert!(s.retire_pp_batch(&b1, 2.0).tokens.is_empty());
        let r = s.retire_pp_batch(&b2, 3.0);
        assert_eq!(r.tokens, vec![("a".to_string(), 1)]);
        assert_eq!(r.prefilled, vec!["a".to_string()]);
        assert_eq!(s.running()[0].first_token_time, Some(3.0));
        // One decode position, then wait again.
        let d = form_submit(&mut s, 3.0);
        assert_eq!(shape(&d), vec![("a", 25, 1)]);
        assert!(!d[0].prefill && d[0].samples);
        assert!(s.form_pp_batch(3.0).entries.is_empty());
        s.retire_pp_batch(&d, 4.0);
        let d = form_submit(&mut s, 4.0);
        let r = s.retire_pp_batch(&d, 5.0);
        assert_eq!(r.completed.len(), 1);
        assert_eq!(r.completed[0].num_output_tokens, 3);
    }

    fn async_scheduler(stop: Option<AsyncStop>, blocks: u64, cap: u32) -> Scheduler {
        pp_scheduler(
            |c| {
                c.max_num_batched_tokens = cap;
                c.pipeline.runner = Some(PpRunner::AsyncV2);
                c.pipeline.async_stop = stop;
            },
            blocks,
        )
    }

    /// Review r3 (semantic merge, item 2): an async V2 NIXL prefill call
    /// (`pd_base`) has a budget of its one internal token. Its final prompt
    /// row is not a needed sampler, its placeholder never schedules an extra
    /// row (step 3 would decode position 20 under the client's budget), and
    /// its hand-off drops its async state and queues the cleanup step.
    #[test]
    fn async_v2_nixl_prefill_samples_once_and_hands_off_clean() {
        let mut s = async_scheduler(None, 1000, 64);
        let mut a = req("a", 20, 5);
        a.pd_base = Some(0);
        s.add_request(a);
        let b1 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b1), vec![("a", 0, 20)]);
        assert!(b1[0].samples && !b1[0].needed);
        assert!(form_submit(&mut s, 0.0).is_empty()); // step 2: gated
        assert!(form_submit(&mut s, 0.0).is_empty(), "no extra row before the hand-off");
        s.retire_pp_batch(&b1, 1.0);
        let done = s.take_pp_prefill_complete();
        assert_eq!(done.len(), 1);
        assert_eq!((done[0].num_output_tokens, done[0].target_output_tokens), (1, 5));
        assert!(s.pp.as_ref().unwrap().asynch.is_empty(), "async state dropped");
        assert!(s.pp_has_requests(), "its id rides a cleanup step");
    }

    /// Review r3: the internal sample reaching `max_model_len` does not
    /// overwrite the client's target (the decoder owns the length limit).
    #[test]
    fn async_v2_nixl_prefill_at_max_model_len_keeps_the_client_target() {
        let mut s = async_mml(None, 1000, 64, 16);
        let mut a = req("a", 15, 3);
        a.pd_base = Some(0);
        s.add_request(a);
        let b1 = form_submit(&mut s, 0.0);
        s.retire_pp_batch(&b1, 1.0);
        let done = s.take_pp_prefill_complete();
        assert_eq!(done.len(), 1);
        assert_eq!((done[0].num_output_tokens, done[0].target_output_tokens), (1, 3));
    }

    #[test]
    fn async_v2_decodes_the_placeholder_every_p_steps_and_wastes_one_at_eos() {
        // pp.md §3.3 A8 at P = 2: step 1 prefills and samples; step 2 is
        // gated (2 < 1 + P); step 3 decodes the placeholder position before
        // token 1 returns.
        let mut s = async_scheduler(None, 1000, 16);
        s.add_request(req("a", 10, 2));
        let b1 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b1), vec![("a", 0, 10)]);
        assert!(b1[0].samples && b1[0].prefill);
        let f = s.form_pp_batch(0.0);
        assert!(f.entries.is_empty() && f.step == 2);
        assert!(s.pp_any_step_gated());
        let b3 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b3), vec![("a", 10, 1)]);
        assert!(b3[0].samples && !b3[0].prefill);
        assert_eq!(s.pp_async_req(&s.running()[0]).placeholders, 2);
        assert!(s.pp_any_sampler_live(&b1));
        let r = s.retire_pp_batch(&b1, 1.0);
        assert_eq!(r.tokens, vec![("a".to_string(), 1)]);
        assert!(s.form_pp_batch(1.0).entries.is_empty()); // step 4: gated
        // Step 5, EOS: the scheduler cannot foresee the stop; one more decode.
        let b5 = form_submit(&mut s, 1.0);
        assert_eq!(shape(&b5), vec![("a", 11, 1)]);
        let r = s.retire_pp_batch(&b3, 2.0);
        assert_eq!((r.completed.len(), r.completed[0].num_output_tokens), (1, 2));
        assert!(!s.pp_any_sampler_live(&b5));
        // The wasted decode's output is ignored.
        let r = s.retire_pp_batch(&b5, 3.0);
        assert!(r.tokens.is_empty() && r.completed.is_empty() && r.progress.is_empty());
        assert!(s.running().is_empty() && s.pp.as_ref().unwrap().asynch.is_empty());
    }

    #[test]
    fn async_v2_max_tokens_skips_once_the_in_flight_decode_yields_the_last_token() {
        // vLLM scheduler.py:660-678: computed + 2 − placeholders ≥ prompt +
        // max_tokens skips the request; nothing is wasted.
        let mut s = async_scheduler(Some(AsyncStop::MaxTokens), 1000, 16);
        s.add_request(req("a", 10, 2));
        let b1 = form_submit(&mut s, 0.0);
        assert!(form_submit(&mut s, 0.0).is_empty());
        let b3 = form_submit(&mut s, 0.0);
        s.retire_pp_batch(&b1, 1.0);
        assert!(form_submit(&mut s, 1.0).is_empty()); // step 4: gated
        assert!(form_submit(&mut s, 1.0).is_empty()); // step 5: max_tokens skip
        let r = s.retire_pp_batch(&b3, 2.0);
        assert_eq!(r.completed[0].num_output_tokens, 2);
    }

    #[test]
    fn async_v2_preemption_zeroes_placeholders_and_stale_tokens_still_arrive() {
        // Block size 16, 3 blocks. "a" (16 + 20 out) and "b" (15 + 3 out)
        // prefill together; at step 5 b's placeholder position 16 needs a
        // block: b is the FCFS tail and the request being grown, so it is
        // preempted with its step-3 decode in flight (A3 + A8).
        let mut s = async_scheduler(None, 3, 64);
        s.add_request(req("a", 16, 20));
        s.add_request(req("b", 15, 3));
        let b1 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b1), vec![("a", 0, 16), ("b", 0, 15)]);
        assert!(form_submit(&mut s, 0.0).is_empty());
        let b3 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b3), vec![("a", 16, 1), ("b", 15, 1)]);
        s.retire_pp_batch(&b1, 1.0);
        assert!(form_submit(&mut s, 1.0).is_empty());
        let f = s.form_pp_batch(1.0);
        assert_eq!(f.preempted, 1);
        assert_eq!(shape(&f.entries.iter().map(|e| e.1.clone()).collect::<Vec<_>>()), vec![("a", 17, 1)]);
        s.submit_pp_batch(&f.entries, 1.0);
        let b = &s.waiting()[0];
        assert_eq!((b.request_id.as_str(), b.num_computed_tokens, b.num_output_tokens), ("b", 0, 1));
        assert_eq!(s.pp_async_req(b).placeholders, 0);
        // b's stale decode delivers token 2 (no progress); a's live one counts.
        let r = s.retire_pp_batch(&b3, 2.0);
        assert_eq!(r.tokens, vec![("a".to_string(), 1), ("b".to_string(), 1)]);
        assert_eq!(r.progress.len(), 1);
        assert_eq!(s.waiting()[0].num_output_tokens, 2);
        assert_eq!(s.pp_async_req(&s.running()[0]).placeholders, 1);
    }

    #[test]
    fn three_prompts_share_a_ten_token_cap_and_carry_positions_over() {
        // pp.md §8.3: P = 2, cap 10, three prompts with 6 eligible tokens each.
        let mut s = pp_scheduler(|c| c.max_num_batched_tokens = 10, 1000);
        for id in ["a", "b", "c"] {
            s.add_request(req(id, 6, 4));
        }
        let b0 = form_submit(&mut s, 0.0);
        let b1 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b0), vec![("a", 0, 6), ("b", 0, 4)]);
        assert_eq!(shape(&b1), vec![("b", 4, 2), ("c", 0, 6)]);
        for b in [&b0, &b1] {
            assert!(b.iter().map(|e| e.tokens).sum::<u32>() <= 10);
        }
    }

    #[test]
    fn input_and_scheduled_caps_and_the_threshold() {
        // pp.md §8.3: isolated 20-token prompt, input cap 16, scheduled cap
        // 10, threshold 4: two 10-token chunks.
        let edit = |c: &mut SchedulerConfig| {
            c.max_num_batched_tokens = 16;
            c.pipeline.max_num_scheduled_tokens = Some(10);
            c.long_prefill_token_threshold = 4;
        };
        let mut s = pp_scheduler(edit, 1000);
        s.add_request(req("a", 20, 2));
        assert_eq!(shape(&form_submit(&mut s, 0.0)), vec![("a", 0, 10)]);
        assert_eq!(shape(&form_submit(&mut s, 0.0)), vec![("a", 10, 10)]);
        // With another request waiting, the 4-token threshold applies, and
        // both batch caps still hold.
        let mut s = pp_scheduler(edit, 1000);
        s.add_request(req("a", 20, 2));
        s.add_request(req("b", 20, 2));
        let b = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b), vec![("a", 0, 4), ("b", 0, 4)]);
        let b = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b), vec![("a", 4, 4), ("b", 4, 4)]);
    }

    #[test]
    fn kv_pressure_preempts_an_in_flight_tail_and_drains_its_stale_output() {
        // pp.md §8.3 KV-pressure row, per §3.3 A3. Block size 16, 5 blocks:
        // "a" (prompt 40, 3 blocks, spanning two in-flight batches) and "b"
        // (prompt 31 + outputs, two blocks, growing into a third).
        let mut s = pp_scheduler(|c| c.max_num_batched_tokens = 32, 5);
        assert_eq!(s.config().block_size, 16);
        s.add_request(req("b", 31, 40));
        let b = form_submit(&mut s, 0.0);
        s.retire_pp_batch(&b, 0.5);
        s.add_request(req("a", 40, 2));
        let b0 = form_submit(&mut s, 1.0);
        assert_eq!(shape(&b0), vec![("b", 31, 1), ("a", 0, 31)]);
        let b1 = form_submit(&mut s, 1.0);
        assert_eq!(shape(&b1), vec![("a", 31, 9)]);
        s.retire_pp_batch(&b0, 2.0);
        // b's position 32 needs a third block: none free. The FCFS tail "a"
        // has b1 in flight but is preempted anyway, its blocks freed now;
        // the batch admits nothing.
        s.add_request(req("c", 4, 2));
        let f = s.form_pp_batch(2.0);
        assert_eq!(f.preempted, 1);
        assert_eq!(shape(&f.entries.iter().map(|e| e.1.clone()).collect::<Vec<_>>()), vec![("b", 32, 1)]);
        s.submit_pp_batch(&f.entries, 2.0);
        let d = f.entries.into_iter().map(|e| e.1).collect::<Vec<_>>();
        assert_eq!(s.num_preemptions(), 1);
        assert_eq!(s.kv_cache_manager().num_free_blocks(), 2);
        let a = &s.waiting()[0];
        assert_eq!((a.request_id.as_str(), a.num_output_tokens, a.num_computed_tokens), ("a", 0, 0));
        // While its stale chunk flies, "a" is not re-admitted; "c" behind
        // it is (b waits for its token).
        let c = form_submit(&mut s, 2.1);
        assert_eq!(shape(&c), vec![("c", 0, 4)]);
        assert_eq!(s.waiting()[0].request_id, "a");
        // The stale chunk drains: it delivers a's sampled token, records no
        // progress, and a waits for recompute over prompt + 1.
        let r = s.retire_pp_batch(&b1, 3.0);
        assert_eq!(r.tokens, vec![("a".to_string(), 1)]);
        assert!(r.progress.is_empty() && r.prefilled.is_empty(), "{r:?}");
        let a = &s.waiting()[0];
        assert_eq!((a.num_output_tokens, a.num_computed_tokens, a.first_token_time), (1, 0, Some(3.0)));
        // Run to completion in FIFO order (depth 2): no duplicate tokens,
        // no leaked blocks.
        let mut tokens: HashMap<String, u32> = HashMap::from([("a".to_string(), 1), ("b".into(), 2)]);
        let mut done = Vec::new();
        let mut queue = std::collections::VecDeque::from([d, c]);
        let mut now = 3.0;
        for _ in 0..10_000 {
            if queue.is_empty() && s.running().is_empty() && s.waiting().is_empty() {
                break;
            }
            now += 0.1;
            if queue.len() < 2 {
                let b = form_submit(&mut s, now);
                if !b.is_empty() {
                    queue.push_back(b);
                    continue;
                }
            }
            let b = queue.pop_front().expect("progress");
            let r = s.retire_pp_batch(&b, now);
            for (id, n) in r.tokens {
                *tokens.entry(id).or_default() += n;
            }
            done.extend(r.completed);
        }
        let outputs: HashMap<_, _> = done.iter().map(|r| (r.request_id.clone(), r.num_output_tokens)).collect();
        assert_eq!(outputs, HashMap::from([("a".to_string(), 2), ("b".into(), 40), ("c".into(), 2)]));
        assert_eq!(tokens, outputs);
        assert_eq!(s.kv_cache_manager().num_free_blocks(), 5);
    }

    fn hashed(id: &str, hashes: &[u64]) -> Request {
        let mut r = req(id, 32, 2);
        r.prompt_block_hashes = hashes.to_vec();
        r
    }

    /// Two 32-token prompts sharing their first 16-token block, a 10-token
    /// chunk threshold, and an unrelated request so the threshold applies.
    fn shared_prefix_scheduler() -> Scheduler {
        let mut s = pp_scheduler(
            |c| {
                c.max_num_batched_tokens = 64;
                c.long_prefill_token_threshold = 10;
            },
            100,
        );
        assert_eq!(s.config().block_size, 16);
        s.add_request(hashed("a", &[1, 2]));
        s.add_request(hashed("c", &[7, 8]));
        s
    }

    #[test]
    fn only_full_blocks_at_the_scheduled_frontier_publish_prefixes() {
        // pp.md §3.3 A4: A's first chunk schedules positions [0, 10) of its
        // first block; the partial block stays private.
        let mut s = shared_prefix_scheduler();
        let b0 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b0), vec![("a", 0, 10), ("c", 0, 10)]);
        let b = hashed("b", &[1, 3]);
        assert_eq!(s.kv_cache_manager().peek_prefix_cache(&b).hbm_tokens, 0);
        // A's second chunk fills block 0 (frontier 20): B, admitted in the
        // same batch, hits exactly that full block.
        s.add_request(b);
        let b1 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b1), vec![("a", 10, 10), ("c", 10, 10), ("b", 16, 10)]);
        // Blocks: a 2, c 2, b 1 private + 1 shared (block 0 counted once).
        assert_eq!(s.kv_cache_manager().num_free_blocks(), 100 - 5);
    }

    #[test]
    fn a_cancelled_partial_prefix_is_never_published() {
        let mut s = shared_prefix_scheduler();
        let b0 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b0), vec![("a", 0, 10), ("c", 0, 10)]);
        // A is cancelled with its first chunk in flight: its private block
        // is freed, and nothing of it was ever published.
        assert_eq!(s.pp_cancel_running("a"), Some(()));
        assert_eq!(s.kv_cache_manager().num_free_blocks(), 100 - 1);
        let b = hashed("b", &[1, 3]);
        assert_eq!(s.kv_cache_manager().peek_prefix_cache(&b).hbm_tokens, 0);
        s.add_request(b);
        let b1 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b1), vec![("c", 10, 10), ("b", 0, 10)]);
        for b in [&b0, &b1] {
            s.retire_pp_batch(b, 1.0);
        }
        assert_eq!(s.kv_cache_manager().num_free_blocks(), 100 - 3);
    }

    /// Run everything queued to completion one batch at a time; returns the batches.
    fn drain_serial(s: &mut Scheduler, now: f64) -> Vec<Vec<PpEntry>> {
        let mut out = Vec::new();
        for k in 0..10_000 {
            if s.running().is_empty() && s.waiting().is_empty() {
                return out;
            }
            let b = form_submit(s, now + k as f64);
            assert!(!b.is_empty(), "no progress");
            s.retire_pp_batch(&b, now + k as f64 + 0.5);
            out.push(b);
        }
        panic!("did not drain");
    }

    #[test]
    fn freed_full_output_blocks_are_hashed_and_join_the_lru_tail() {
        // pp.md §3.3 A4, gate fixture fx_output_block_lru: 6 blocks of 16.
        let mut s = pp_scheduler(|c| c.max_num_batched_tokens = 64, 6);
        let with = |id: &str, prompt: u32, out: u32, hashes: &[u64]| {
            let mut r = req(id, prompt, out);
            r.prompt_block_hashes = hashes.to_vec();
            r
        };
        // V: the 32-token prefix pv (2 blocks), cached after it finishes.
        s.add_request(with("v", 32, 1, &[1, 2]));
        drain_serial(&mut s, 0.0);
        // F: 1 prompt block, a full output block and a partial one. Its full
        // output block is hashed: freed to the LRU tail, after V's blocks.
        s.add_request(with("f", 16, 18, &[3]));
        drain_serial(&mut s, 100.0);
        // N takes 3 blocks: F's unhashed partial block, the never-used block,
        // then the LRU head: V's second block.
        s.add_request(with("n", 48, 1, &[4, 5, 6]));
        drain_serial(&mut s, 200.0);
        // W (pv + 1 token) hits only V's first block.
        s.add_request(with("w", 33, 1, &[1, 2]));
        let b = drain_serial(&mut s, 300.0);
        assert_eq!(shape(&b[0]), vec![("w", 16, 17)]);
        assert_eq!(s.kv_cache_manager().num_free_blocks(), 6);
    }

    #[test]
    fn a_lost_worker_resets_the_private_split_and_the_request_replays() {
        // Codex review 2, item 1: a chunked, hashed prompt holds a private
        // partial block when its worker is lost; the resubmitted request
        // must carry no stale private count into a fresh worker.
        let mut s = shared_prefix_scheduler();
        form_submit(&mut s, 0.0);
        let mut a = s.running()[0].clone();
        assert_eq!((a.request_id.as_str(), a.kv_private), ("a", 1));
        a.lose_worker(0.5);
        let reset = (a.kv_private, a.kv_copies.len());
        // The replay on a fresh worker holds and returns exactly its blocks
        // (with a stale count its first allocation skips the path refs).
        let mut s2 = pp_scheduler(|c| c.max_num_batched_tokens = 64, 100);
        s2.add_request(a);
        let b = form_submit(&mut s2, 1.0);
        assert_eq!(s2.kv_cache_manager().num_free_blocks(), 100 - 2);
        s2.retire_pp_batch(&b, 1.5);
        drain_serial(&mut s2, 2.0);
        assert_eq!(s2.kv_cache_manager().num_free_blocks(), 100);
        assert_eq!(reset, (0, 0));
    }

    #[test]
    fn readmission_hits_surviving_output_blocks_past_the_prompt() {
        // Codex review 2, item 2 (pp.md §3.3 A4): the lookup bound is every
        // known token short of the last, so a preempted request with a full
        // output block hits it on re-admission (vLLM num_tokens − 1).
        let mut s = pp_scheduler(|c| c.max_num_batched_tokens = 64, 100);
        let mut a = req("a", 16, 40);
        a.prompt_block_hashes = vec![9];
        s.add_request(a);
        let mut now = 0.0;
        while s.running().first().is_none_or(|r| r.num_output_tokens < 20) {
            let b = form_submit(&mut s, now);
            s.retire_pp_batch(&b, now + 0.5);
            now += 1.0;
        }
        let snap = s.running()[0].clone();
        assert_eq!(snap.num_output_tokens, 20);
        assert_eq!(s.pp_cancel_running("a"), Some(()));
        // 36 known tokens: blocks 0 (prompt) and 1 (output) are full and cached.
        assert_eq!(s.kv_cache_manager().peek_prefix_cache(&snap).hbm_tokens, 32);
    }

    #[test]
    fn a_block_two_live_requests_both_computed_is_held_twice() {
        // Codex review 2, item 3: A and B share block 0 and both fill it in
        // the same batch. vLLM V1 caches B's copy as a duplicate and keeps
        // both allocations: 4 blocks (A's 0 and 1, B's copy of 0 and its 1),
        // not 3 (B sharing A's block 0).
        let mut s = pp_scheduler(
            |c| {
                c.max_num_batched_tokens = 64;
                c.long_prefill_token_threshold = 10;
            },
            100,
        );
        s.add_request(hashed("a", &[1, 2]));
        s.add_request(hashed("b", &[1, 3]));
        let b0 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b0), vec![("a", 0, 10), ("b", 0, 10)]);
        let b1 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b1), vec![("a", 10, 10), ("b", 10, 10)]);
        assert_eq!(s.kv_cache_manager().num_free_blocks(), 100 - 4);
        assert_ne!(s.running()[0].kv_copies[0], s.running()[1].kv_copies[0]);
        drain_serial(&mut s, 1.0);
        assert_eq!(s.kv_cache_manager().num_free_blocks(), 100);
    }

    #[test]
    fn a_duplicate_block_counts_against_tight_capacity() {
        // Item 3 at capacity: 3 blocks admit A and B (one block each in
        // use); A's block 1 takes the last free block, and B's duplicate of
        // block 0 needs a fourth, so B (the tail) is preempted.
        let mut s = pp_scheduler(
            |c| {
                c.max_num_batched_tokens = 64;
                c.long_prefill_token_threshold = 10;
            },
            3,
        );
        s.add_request(hashed("a", &[1, 2]));
        s.add_request(hashed("b", &[1, 3]));
        let b0 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b0), vec![("a", 0, 10), ("b", 0, 10)]);
        let f = s.form_pp_batch(0.0);
        assert_eq!(f.preempted, 1);
        s.submit_pp_batch(&f.entries, 0.0);
        let b1: Vec<PpEntry> = f.entries.into_iter().map(|(_, e)| e).collect();
        assert_eq!(shape(&b1), vec![("a", 10, 10)]);
        s.retire_pp_batch(&b0, 0.5);
        s.retire_pp_batch(&b1, 0.6);
        drain_serial(&mut s, 1.0);
        assert_eq!(s.kv_cache_manager().num_free_blocks(), 3);
    }

    #[test]
    fn cancellation_frees_kv_now_and_ignores_in_flight_outputs() {
        // pp.md §3.3 A5.
        let mut s = pp_scheduler(|c| c.max_num_batched_tokens = 16, 100);
        s.add_request(req("a", 40, 2));
        let b0 = form_submit(&mut s, 0.0);
        let b1 = form_submit(&mut s, 0.0);
        assert!(s.kv_cache_manager().num_free_blocks() < 100);
        assert_eq!(s.pp_cancel_running("a"), Some(()));
        assert_eq!(s.kv_cache_manager().num_free_blocks(), 100);
        assert!(s.is_drained());
        assert!(s.form_pp_batch(0.0).entries.is_empty());
        for b in [&b0, &b1] {
            let r = s.retire_pp_batch(b, 1.0);
            assert!(r.tokens.is_empty() && r.progress.is_empty() && r.completed.is_empty());
        }
        assert_eq!(s.kv_cache_manager().num_free_blocks(), 100);
    }

    /// Codex review of fb3b089, item 3 (pp.md §3.3 A3 + A4): `x` (no
    /// hashes, admitted first) grows across a block boundary while the FCFS
    /// tail `a` (16-token hashed prompt) has a decode in flight, so `a` is
    /// preempted with stale output. After that output drains, `a`
    /// re-admits from its surviving cached blocks. Returns `a`'s committed
    /// output tokens at re-admission and its first re-admitted entry.
    fn pp_preempt_and_readmit(x_prompt: u32, x_output: u32, blocks: u64) -> (u32, (String, u32, u32)) {
        let mut s = pp_scheduler(|c| c.max_num_batched_tokens = 64, blocks);
        s.add_request(req("x", x_prompt, x_output));
        let b0 = form_submit(&mut s, 0.0);
        let mut a = req("a", 16, 40);
        a.prompt_block_hashes = vec![9];
        s.add_request(a);
        let b1 = form_submit(&mut s, 0.0);
        let mut queue = std::collections::VecDeque::from([b0, b1]);
        let mut now = 0.0;
        let mut preempted = false;
        for _ in 0..10_000 {
            now += 0.1;
            if queue.len() < 2 {
                let f = s.form_pp_batch(now);
                preempted |= f.preempted > 0;
                s.submit_pp_batch(&f.entries, now);
                let b: Vec<PpEntry> = f.entries.into_iter().map(|(_, e)| e).collect();
                if let Some(e) = b.iter().find(|e| e.request_id == "a" && preempted) {
                    let outputs = s.running().iter().find(|r| r.request_id == "a").unwrap().num_output_tokens;
                    return (outputs, (e.request_id.clone(), e.start, e.tokens));
                }
                if !b.is_empty() {
                    queue.push_back(b);
                    continue;
                }
            }
            let b = queue.pop_front().expect("progress");
            s.retire_pp_batch(&b, now);
        }
        panic!("a was never re-admitted after a preemption");
    }

    #[test]
    fn readmission_after_a_stale_drain_schedules_past_surviving_output_blocks() {
        // 20 committed tokens (the 20th delivered by the stale entry): 36
        // known, blocks 0 (prompt) and 1 (output) survive cached, so the
        // re-admission computes positions [32, 36).
        assert_eq!(pp_preempt_and_readmit(29, 21, 6), (20, ("a".into(), 32, 4)));
        // Block-aligned known length (32): the final token is excluded from
        // the hit, so only block 0 hits and block 1 is recomputed.
        assert_eq!(pp_preempt_and_readmit(33, 18, 5), (16, ("a".into(), 16, 16)));
    }

    /// Codex review of fb3b089, item 1 (pp.md §3.3 A4): A and B each compute
    /// the same 16-token block (chunks of 10, no hit at admission), so both
    /// copies are cached, in 2 KV blocks. A is cancelled while B is live.
    fn two_copies_then_cancel_first() -> (Scheduler, Vec<Vec<PpEntry>>) {
        let mut s = pp_scheduler(
            |c| {
                c.max_num_batched_tokens = 64;
                c.long_prefill_token_threshold = 10;
            },
            2,
        );
        let mut a = req("a", 16, 1);
        a.prompt_block_hashes = vec![1];
        let mut b = req("b", 16, 1);
        b.prompt_block_hashes = vec![1];
        s.add_request(a);
        s.add_request(b);
        let b0 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b0), vec![("a", 0, 10), ("b", 0, 10)]);
        let b1 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b1), vec![("a", 10, 6), ("b", 10, 6)]);
        assert_ne!(s.running()[0].kv_copies[0], s.running()[1].kv_copies[0]);
        assert_eq!(s.kv_cache_manager().num_free_blocks(), 0);
        assert_eq!(s.pp_cancel_running("a"), Some(()));
        (s, vec![b0, b1])
    }

    #[test]
    fn a_freed_first_copy_is_free_while_a_duplicate_is_held() {
        // vLLM: A's copy (the first cached) is free once A is cancelled; B
        // holds its own. A 17-token C with that prefix hits A's free copy
        // and needs one more block for position 16: it waits.
        let (mut s, _) = two_copies_then_cancel_first();
        assert_eq!(s.kv_cache_manager().num_free_blocks(), 1);
        let mut c = req("c", 17, 1);
        c.prompt_block_hashes = vec![1];
        assert_eq!(s.kv_cache_manager().peek_prefix_cache(&c).hbm_tokens, 16);
        s.add_request(c);
        assert!(s.form_pp_batch(1.0).entries.is_empty(), "c must wait");
        assert_eq!(s.waiting()[0].request_id, "c");
        // An unrelated one-block request is admitted: it recycles A's free
        // copy (B keeps its own), and the prefix still hits.
        let (mut s, _) = two_copies_then_cancel_first();
        s.add_request(req("u", 10, 1));
        assert_eq!(shape(&form_submit(&mut s, 1.0)), vec![("u", 0, 10)]);
        let mut c = req("c", 17, 1);
        c.prompt_block_hashes = vec![1];
        assert_eq!(s.kv_cache_manager().peek_prefix_cache(&c).hbm_tokens, 16);
    }

    #[test]
    fn a_freed_duplicate_joins_the_lru_tail_not_the_head() {
        // Y's block is cached and freed first; then A and B compute copies of
        // block [1]; B (the duplicate's owner) is cancelled while A is live.
        // vLLM frees B's copy to the LRU tail, so one new block recycles Y's
        // (the LRU head), not B's copy.
        let mut s = pp_scheduler(
            |c| {
                c.max_num_batched_tokens = 64;
                c.long_prefill_token_threshold = 10;
            },
            3,
        );
        let mut y = req("y", 16, 1);
        y.prompt_block_hashes = vec![7];
        s.add_request(y);
        drain_serial(&mut s, 0.0);
        for id in ["a", "b"] {
            let mut r = req(id, 16, 1);
            r.prompt_block_hashes = vec![1];
            s.add_request(r);
        }
        form_submit(&mut s, 10.0);
        form_submit(&mut s, 10.0);
        assert_ne!(s.running()[0].kv_copies[0], s.running()[1].kv_copies[0]);
        let mut y17 = req("y17", 17, 1);
        y17.prompt_block_hashes = vec![7];
        assert_eq!(s.kv_cache_manager().peek_prefix_cache(&y17).hbm_tokens, 16);
        assert_eq!(s.pp_cancel_running("b"), Some(()));
        assert_eq!(s.kv_cache_manager().num_free_blocks(), 2);
        s.add_request(req("u", 10, 1));
        assert_eq!(shape(&form_submit(&mut s, 11.0)), vec![("u", 0, 10)]);
        assert_eq!(s.kv_cache_manager().peek_prefix_cache(&y17).hbm_tokens, 0, "Y went first");
        let mut c = req("c", 17, 1);
        c.prompt_block_hashes = vec![1];
        assert_eq!(s.kv_cache_manager().peek_prefix_cache(&c).hbm_tokens, 16);
    }

    #[test]
    fn both_copies_are_cached_and_evicted_oldest_first() {
        // After B finishes too, both copies are free cached blocks: A's
        // (freed first) is evicted first and the prefix still hits B's.
        let (mut s, inflight) = two_copies_then_cancel_first();
        for b in &inflight {
            s.retire_pp_batch(b, 0.5);
        }
        drain_serial(&mut s, 1.0);
        assert_eq!(s.kv_cache_manager().num_free_blocks(), 2);
        let mut c = req("c", 17, 1);
        c.prompt_block_hashes = vec![1];
        assert_eq!(s.kv_cache_manager().peek_prefix_cache(&c).hbm_tokens, 16);
        // One unrelated block recycles the oldest copy; the prefix survives.
        s.add_request(req("u", 10, 1));
        drain_serial(&mut s, 10.0);
        assert_eq!(s.kv_cache_manager().peek_prefix_cache(&c).hbm_tokens, 16);
        // Two more (u's unhashed block first, then the last copy): gone.
        s.add_request(req("v", 20, 1));
        drain_serial(&mut s, 20.0);
        assert_eq!(s.kv_cache_manager().peek_prefix_cache(&c).hbm_tokens, 0);
        assert_eq!(s.kv_cache_manager().num_free_blocks(), 2);
    }

    /// pp.md §9 "Length stop at `max_model_len`": vLLM's admission refusal
    /// (prompt >= max_model_len) and length stop (prompt + output reaches
    /// it) apply to every non-pipelined engine (PP1, or a P = 1 restart of a
    /// PP pool) under either runner. They had applied only to an async V2
    /// P = 1 restart; a sync engine served "a" its whole 10-token trace past
    /// max_model_len 24 and admitted "at_len".
    #[test]
    fn plain_engine_refuses_at_max_model_len_and_stops_there_under_both_runners() {
        for runner in [None, Some(PpRunner::AsyncV2)] {
            let mut config = Config::test_default();
            config.scheduler.enable_chunked_prefill = true;
            config.scheduler.long_prefill_token_threshold = 0;
            config.scheduler.admission = AdmissionRule::FullSequence;
            config.scheduler.max_num_batched_tokens = 64;
            config.scheduler.max_model_len = Some(24);
            config.scheduler.pipeline.runner = runner;
            let model = config.model.clone();
            let bs = config.scheduler.block_size;
            let bytes = 1000 * model.kv_block_bytes(bs);
            let state = config.model.per_sequence_state_bytes();
            let kv = KVCacheManager::new(bytes, bs, move |t| model.kv_storage_bytes(t), state, true);
            let mut s = Scheduler::new(config.scheduler, kv);
            s.add_request(req("at_len", 24, 1));
            s.add_request(req("a", 20, 10));
            let mut done = std::collections::BTreeMap::new();
            for step in 0..100 {
                let now = f64::from(step);
                let d = s.schedule(now);
                for r in d.completed {
                    done.insert(r.request_id.clone(), (r.rejected, r.num_output_tokens));
                }
                for e in &d.batch {
                    s.record_progress(e.idx, e.num_tokens, now + 0.5);
                }
                if done.len() == 2 {
                    break;
                }
            }
            let want: std::collections::BTreeMap<String, (bool, u32)> =
                [("a", (false, 4)), ("at_len", (true, 0))].into_iter().map(|(k, v)| (k.to_string(), v)).collect();
            assert_eq!(done, want, "runner = {runner:?}");
        }
    }

    /// Review r3 (fix 3, resumed): a NIXL prefill call of a request carrying
    /// k = 3 outputs (prompt 61: 64 known tokens, all prefill since review r5) whose first
    /// chunk ends one row short (budget 63) and retires with nothing in flight is not yet
    /// complete: its pass through the last known token (row 63) must sample
    /// first.
    #[test]
    fn a_resumed_nixl_prefill_is_complete_only_after_its_internal_sample() {
        let mut s = pp_scheduler(|c| c.max_num_batched_tokens = 63, 1000);
        let mut r = req("r", 61, 10);
        r.num_output_tokens = 3;
        r.pd_base = Some(3);
        assert_eq!(r.prefill_len(), 64); // review r5: every known token is prefill
        s.add_request(r);
        let b0 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b0), vec![("r", 0, 63)]);
        s.retire_pp_batch(&b0, 1.0);
        assert!(s.take_pp_prefill_complete().is_empty(), "complete before its sample");
        let b1 = form_submit(&mut s, 1.0);
        assert_eq!(shape(&b1), vec![("r", 63, 1)]);
        assert!(b1[0].samples && b1[0].prefill);
        s.retire_pp_batch(&b1, 2.0);
        let done = s.take_pp_prefill_complete();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].num_output_tokens, 4);
    }

    fn async_mml(stop: Option<AsyncStop>, blocks: u64, cap: u32, mml: u32) -> Scheduler {
        pp_scheduler(
            |c| {
                c.max_num_batched_tokens = cap;
                c.max_model_len = Some(mml);
                c.pipeline.runner = Some(PpRunner::AsyncV2);
                c.pipeline.async_stop = stop;
            },
            blocks,
        )
    }

    #[test]
    fn async_v2_eos_length_cap_skip_applies_at_max_model_len() {
        // pp.md §3.3 A8 (revised): under EOS the cap is max_model_len −
        // prompt = 1; the prefill token reaches it, so the placeholder decode
        // is skipped at step 3 (was: formed and wasted).
        let mut s = async_mml(None, 1000, 64, 16);
        s.add_request(req("a", 15, 1));
        let b1 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b1), vec![("a", 0, 15)]);
        assert!(b1[0].samples && !b1[0].needed); // capped final prefill row
        assert!(form_submit(&mut s, 0.0).is_empty()); // step 2: gated
        assert!(form_submit(&mut s, 0.0).is_empty()); // step 3: length skip
        let r = s.retire_pp_batch(&b1, 1.0);
        assert_eq!(r.completed.len(), 1);
    }

    #[test]
    fn async_v2_eos_wastes_one_decode_below_the_cap_and_clips_at_max_model_len() {
        // EOS at 2 of a cap of 4 (max_model_len 24, prompt 20): one wasted
        // decode. No position reaches max_model_len.
        let mut s = async_mml(None, 1000, 64, 24);
        s.add_request(req("a", 20, 2));
        let b1 = form_submit(&mut s, 0.0);
        assert!(b1[0].needed);
        form_submit(&mut s, 0.0);
        let b3 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b3), vec![("a", 20, 1)]);
        s.retire_pp_batch(&b1, 1.0);
        form_submit(&mut s, 1.0);
        let b5 = form_submit(&mut s, 1.0);
        assert_eq!(shape(&b5), vec![("a", 21, 1)]); // wasted
        assert_eq!(s.retire_pp_batch(&b3, 2.0).completed.len(), 1);
        // The clip alone: 23 known + placeholders past max_model_len − 1.
        let mut s = async_mml(None, 1000, 64, 24);
        s.add_request(req("b", 23, 1));
        let b1 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b1), vec![("b", 0, 23)]);
        // 24 known tokens at computed 20: clipped to max_model_len − 1 − 20.
        let mut r = req("c", 20, 10);
        r.num_output_tokens = 4;
        r.num_computed_tokens = 20;
        assert_eq!(s.pp_new_tokens(&r), 3);
    }

    #[test]
    fn async_v2_finish_and_cancel_queue_a_cleanup_step() {
        // vLLM has_requests(): pending finished/aborted ids count until the
        // next schedule carries them.
        let mut s = async_scheduler(Some(AsyncStop::MaxTokens), 1000, 64);
        s.add_request(req("a", 10, 1));
        let b1 = form_submit(&mut s, 0.0);
        assert!(!b1[0].needed); // its one token is the capped last one
        assert_eq!(s.retire_pp_batch(&b1, 1.0).completed.len(), 1);
        assert!(s.running().is_empty() && s.pp_has_requests());
        let f = s.form_pp_batch(1.0);
        assert!(f.entries.is_empty() && f.step == 2);
        assert!(!s.pp_has_requests());
        // A preempted (waiting) request's cancellation drops its async state.
        s.add_request(req("b", 10, 5));
        form_submit(&mut s, 2.0);
        assert!(s.pp.as_ref().unwrap().asynch.contains_key(&("b".to_string(), 0)));
        let mut b = s.running.remove(0);
        s.preempt_request(&mut b);
        s.waiting.push_front(b);
        let b = s.cancel_request("b", 2.0).unwrap();
        s.pp_forget_cancelled(&b);
        assert!(s.pp.as_ref().unwrap().asynch.is_empty());
        assert!(s.pp_has_requests());
        s.form_pp_batch(2.0);
        assert!(!s.pp_has_requests());
    }

    #[test]
    fn sync_v1_has_no_cleanup_steps() {
        let mut s = pp_scheduler(|c| c.max_num_batched_tokens = 64, 1000);
        s.add_request(req("a", 10, 1));
        let b1 = form_submit(&mut s, 0.0);
        assert!(b1[0].needed);
        s.retire_pp_batch(&b1, 1.0);
        assert!(!s.pp_has_requests());
    }

    #[test]
    fn async_v2_output_arrival_caches_the_last_full_block() {
        // pp.md §3.3 A8: prompt 16 + 17 outputs (max_tokens), block size 16.
        // Position 31 is scheduled before output 16 arrives, so schedule-time
        // publication stops at block 0, and the length skip schedules nothing
        // after it: block 1 is cached only when the last token arrives
        // (vLLM async_scheduler.py:58-77), before the request is freed.
        let mut s = async_scheduler(Some(AsyncStop::MaxTokens), 100, 64);
        let mut f = req("f", 16, 17);
        f.prompt_block_hashes = vec![9];
        s.add_request(f);
        let mut inflight: std::collections::VecDeque<Vec<PpEntry>> = Default::default();
        let mut now = 0.0;
        let probe = |s: &Scheduler| {
            let mut snap = s.running()[0].clone();
            snap.num_output_tokens = 17;
            Scheduler::extend_output_hashes(&s.config, &s.kv_cache_manager, &mut snap);
            (snap.clone(), s.kv_cache_manager().peek_prefix_cache(&snap).hbm_tokens)
        };
        for _ in 0..100 {
            let b = form_submit(&mut s, now);
            if !b.is_empty() {
                inflight.push_back(b);
            }
            // Retire the oldest batch once a second one is in flight (P = 2),
            // or when nothing more can be formed.
            if inflight.len() >= 2 || (!inflight.is_empty() && !s.pp_any_step_gated() && b_is_last(&s)) {
                now += 1.0;
                let b = inflight.pop_front().unwrap();
                let last = s.running()[0].num_output_tokens == 16 && inflight.is_empty();
                let (snap, before) = probe(&s);
                let r = s.retire_pp_batch(&b, now);
                if last {
                    assert_eq!(before, 16, "block 1 not cached before the last token");
                    assert_eq!(r.completed.len(), 1);
                    assert_eq!(s.kv_cache_manager().peek_prefix_cache(&snap).hbm_tokens, 32);
                    return;
                }
            }
        }
        panic!("f did not finish");
    }

    fn b_is_last(s: &Scheduler) -> bool {
        s.running().first().is_some_and(|r| r.num_computed_tokens >= 32)
    }

    #[test]
    fn async_v2_stops_at_max_model_len_instead_of_stalling() {
        // Codex re-review: max_model_len 32, prompt 31, 2-token trace. The
        // clip leaves no row for a second token, so the request must finish
        // at its first (vLLM check_stop, LENGTH_CAPPED), in both stop modes.
        for stop in [None, Some(AsyncStop::MaxTokens)] {
            let mut s = async_mml(stop, 100, 64, 32);
            s.add_request(req("a", 31, 2));
            let b1 = form_submit(&mut s, 0.0);
            assert_eq!(shape(&b1), vec![("a", 0, 31)]);
            assert!(!b1[0].needed);
            for _ in 0..3 {
                assert!(form_submit(&mut s, 0.0).is_empty());
            }
            let r = s.retire_pp_batch(&b1, 1.0);
            assert_eq!(r.completed.len(), 1);
            assert_eq!(r.completed[0].num_output_tokens, 1);
            assert!(s.running().is_empty() && s.pp.as_ref().unwrap().asynch.is_empty());
        }
    }

    #[test]
    fn async_v2_refuses_a_prompt_at_max_model_len_and_admits_one_that_overruns_it() {
        let mut s = async_mml(None, 100, 64, 32);
        s.add_request(req("long", 32, 1));
        // A request whose trace runs past the limit is admitted (length-capped).
        s.add_request(req("over", 20, 40));
        assert_eq!(s.pp_take_rejected().iter().map(|r| r.request_id.as_str()).collect::<Vec<_>>(), vec!["long"]);
        assert_eq!(shape(&form_submit(&mut s, 0.0)), vec![("over", 0, 20)]);
    }

    #[test]
    fn sync_v1_stops_at_max_model_len() {
        // pp.md §9: vLLM `check_stop` ends the request once prompt + output
        // reaches max_model_len under sync V1 too: prompt 31 of 32 leaves one
        // token of a 2-token trace (sync V1 used to serve both), and a prompt
        // of 32 is refused.
        let mut s = pp_scheduler(
            |c| {
                c.max_num_batched_tokens = 64;
                c.max_model_len = Some(32);
            },
            100,
        );
        s.add_request(req("a", 31, 2));
        s.add_request(req("long", 32, 1));
        assert_eq!(s.pp_take_rejected().iter().map(|r| r.request_id.as_str()).collect::<Vec<_>>(), vec!["long"]);
        let b1 = form_submit(&mut s, 0.0);
        let r = s.retire_pp_batch(&b1, 1.0);
        assert_eq!(r.completed.len(), 1);
        assert_eq!(r.completed[0].num_output_tokens, 1);
        assert!(s.running().is_empty());
        assert!(form_submit(&mut s, 1.0).is_empty());
    }
}
