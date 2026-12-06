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
//! PP pools are HBM-only and run without speculation, DP-attention or the
//! overlap scheduler (rejected at configuration).

use std::collections::HashMap;

use super::*;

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
}

fn key(r: &Request) -> (String, u32) {
    (r.request_id.clone(), r.submission_attempt)
}

impl Scheduler {
    /// Make this a pipelined (P > 1) PP scheduler.
    pub(crate) fn enable_pp(&mut self) {
        self.pp = Some(PpState::default());
    }

    fn pp_inflight(&self, r: &Request) -> u32 {
        self.pp
            .as_ref()
            .and_then(|p| p.inflight.get(&key(r)))
            .copied()
            .unwrap_or(0)
    }

    /// New positions `r` may compute now: its known tokens past the
    /// scheduled frontier (0 once finished or awaiting a sampled token).
    fn pp_new_tokens(r: &Request) -> u32 {
        if r.is_finished() {
            return 0;
        }
        Self::known_tokens(r).saturating_sub(r.num_computed_tokens)
    }

    fn pp_epoch(&self, r: &Request) -> u32 {
        self.pp
            .as_ref()
            .and_then(|pp| pp.epochs.get(&key(r)).copied())
            .unwrap_or(0)
    }

    fn pp_entry(&self, r: &Request, tokens: u32) -> PpEntry {
        PpEntry {
            epoch: self.pp_epoch(r),
            request_id: r.request_id.clone(),
            attempt: r.submission_attempt,
            start: r.num_computed_tokens,
            tokens,
            prefill: r.is_prefill(),
            samples: r.num_computed_tokens + tokens >= Self::known_tokens(r),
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

        // Running requests first, in order; one with nothing eligible (its
        // work in flight) is skipped (A2).
        let mut idx = 0;
        'running: while idx < self.running.len() && budget > 0 {
            Self::extend_output_hashes(&self.config, &self.kv_cache_manager, &mut self.running[idx]);
            let tokens = Self::pp_new_tokens(&self.running[idx]).min(budget).min(cap);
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
        let pp = self.pp.as_mut().expect("a PP scheduler");
        for (idx, e) in entries {
            let r = &mut self.running[*idx];
            debug_assert_eq!(r.request_id, e.request_id);
            r.num_computed_tokens += e.tokens;
            r.last_pass.get_or_insert((now, 0));
            *pp.inflight.entry((e.request_id.clone(), e.attempt)).or_default() += 1;
            *pp.inflight_tokens.entry((e.request_id.clone(), e.attempt)).or_default() += e.tokens;
        }
    }

    /// Retire a batch at its final-stage completion: commit the sampled
    /// tokens and progress of live entries, deliver stale entries' sampled
    /// tokens to their preempted requests (no progress), ignore cancelled
    /// attempts' outputs, and reap finished requests.
    pub(crate) fn retire_pp_batch(&mut self, entries: &[PpEntry], now: f64) -> PpRetired {
        let mut out = PpRetired::default();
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
                    continue; // cancelled
                };
                let r = &mut self.running[i];
                let mut produced = 0;
                if e.samples && !r.is_finished() {
                    if r.num_output_tokens == 0 && r.first_token_time.is_none() {
                        r.first_token_time = Some(now);
                    }
                    r.num_output_tokens += 1;
                    r.resuming = false;
                    produced = 1;
                    out.tokens.push((e.request_id.clone(), 1));
                    if e.prefill {
                        out.prefilled.push(e.request_id.clone());
                    }
                }
                r.last_pass = Some((now, produced));
                out.progress
                    .push((e.request_id.clone(), e.prefill, e.start, e.tokens, produced));
            } else if e.samples {
                // Stale (A3): the preempted request, waiting for its drain,
                // still receives the sampled token; its recompute covers it.
                let Some(i) = self.waiting.iter().position(same) else {
                    continue; // cancelled since
                };
                let r = &mut self.waiting[i];
                if r.is_finished() {
                    continue;
                }
                if r.num_output_tokens == 0 && r.first_token_time.is_none() {
                    r.first_token_time = Some(now);
                }
                r.num_output_tokens += 1;
                out.tokens.push((e.request_id.clone(), 1));
                if r.is_finished() {
                    // Its blocks were freed at preemption.
                    let r = self.waiting.remove(i).unwrap();
                    out.completed.push(r);
                }
            }
        }
        self.reap_finished(now, &mut out.completed);
        out
    }

    /// Cancel running `request_id` now (A5): it leaves `running` and its
    /// blocks free; outputs of its in-flight entries are ignored.
    pub(crate) fn pp_cancel_running(&mut self, request_id: &str) -> Option<()> {
        let i = self.running.iter().position(|r| r.request_id == request_id)?;
        let mut r = self.running.remove(i);
        self.kv_cache_manager.free_request(&mut r);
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
            // known token: a resumed request's prefill length (`P + k − 1`)
            // stops one row short of it.
            let sampled = r.pd_base.is_none_or(|b| r.num_output_tokens > b);
            if sampled
                && self.pp_retired_frontier(r) >= r.prefill_len()
                && !r.is_finished()
                && self.pp_inflight(r) == 0
            {
                handed.push(self.running.remove(i));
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
        s.enable_pp();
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

    /// Review r3 (fix 3, resumed): a NIXL prefill call of a request carrying
    /// k = 3 outputs (prompt 61: prefill length P + k − 1 = 63) whose first
    /// chunk ends exactly there and retires with nothing in flight is not yet
    /// complete: its pass through the last known token (row 63) must sample
    /// first.
    #[test]
    fn a_resumed_nixl_prefill_is_complete_only_after_its_internal_sample() {
        let mut s = pp_scheduler(|c| c.max_num_batched_tokens = 63, 1000);
        let mut r = req("r", 61, 10);
        r.num_output_tokens = 3;
        r.pd_base = Some(3);
        assert_eq!(r.prefill_len(), 63);
        s.add_request(r);
        let b0 = form_submit(&mut s, 0.0);
        assert_eq!(shape(&b0), vec![("r", 0, 63)]);
        s.retire_pp_batch(&b0, 1.0);
        assert!(s.take_pp_prefill_complete().is_empty(), "complete before its sample");
        let b1 = form_submit(&mut s, 1.0);
        assert_eq!(shape(&b1), vec![("r", 63, 1)]);
        assert!(b1[0].samples);
        s.retire_pp_batch(&b1, 2.0);
        let done = s.take_pp_prefill_complete();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].num_output_tokens, 4);
    }
}
