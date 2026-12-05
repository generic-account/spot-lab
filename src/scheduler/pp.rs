//! SPOTLAB: PP (docs/design/pp.md §2.2, §3.2). Batch formation for a
//! pipelined replica with more than one stage: vLLM 0.32 V1's one scheduler
//! feeding a bounded FIFO of in-flight batches.
//!
//! * The scheduled frontier (`num_computed_tokens`) advances when a batch is
//!   submitted; output tokens (the committed frontier) only when it retires.
//!   Known, unscheduled prompt positions can enter the next batch while
//!   earlier chunks fly; a request whose scheduled frontier reached its
//!   known tokens waits for the sampled token (sync scheduling).
//! * Each batch starts with fresh budgets: `max_num_batched_tokens` and
//!   `max_num_scheduled_tokens` (every token consumes one of each), and
//!   `long_prefill_token_threshold` caps a chunk only when positive and
//!   more than one request is running or waiting. Admitted requests count
//!   once across the pipeline against `max_num_seqs`.
//! * KV: whole-sequence admission as configured. An entry pins its request
//!   (no preemption) until it retires. On a running request's growth
//!   failure the scheduler preempts the FCFS running tail if it is unpinned
//!   and not in the batch being formed, else stops growing the batch
//!   (submitting what it selected) and admits nothing more in it; the
//!   engine retries when a retirement or release can change capacity.
//! * Prefix hashes publish at allocation, as vLLM's `allocate_slots` caches
//!   full blocks at scheduling. A later batch reads them only after the
//!   earlier batch wrote them, since every stage runs batches in FIFO
//!   order; a fenced worker discards its whole KV.
//!
//! PP pools are HBM-only and run without speculation, DP-attention or the
//! overlap scheduler (rejected at configuration).

use std::collections::HashMap;

use super::*;

/// Per-scheduler PP state.
#[derive(Debug, Default)]
pub(crate) struct PpState {
    /// In-flight entries per `(request, attempt)`.
    pins: HashMap<(String, u32), u32>,
    /// Requests cancelled while pinned: their blocks free when their last
    /// entry retires (or with the worker).
    cancelled: Vec<Request>,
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
    /// Running growth stalled on a pinned or selected tail.
    pub stalled: bool,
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

impl Scheduler {
    /// Make this a pipelined (P > 1) PP scheduler.
    pub(crate) fn enable_pp(&mut self) {
        self.pp = Some(PpState::default());
    }

    pub(crate) fn is_pp(&self) -> bool {
        self.pp.is_some()
    }

    fn pp_pins(&self, r: &Request) -> u32 {
        self.pp
            .as_ref()
            .and_then(|p| p.pins.get(&(r.request_id.clone(), r.submission_attempt)))
            .copied()
            .unwrap_or(0)
    }

    /// Requests cancelled while pinned, still holding KV.
    pub(crate) fn pp_cancelled_pinned(&self) -> usize {
        self.pp.as_ref().map_or(0, |p| p.cancelled.len())
    }

    /// New positions `r` may compute now: its known tokens past the
    /// scheduled frontier (0 once finished or awaiting a sampled token).
    fn pp_new_tokens(r: &Request) -> u32 {
        if r.is_finished() {
            return 0;
        }
        Self::known_tokens(r).saturating_sub(r.num_computed_tokens)
    }

    fn pp_entry(r: &Request, tokens: u32) -> PpEntry {
        PpEntry {
            request_id: r.request_id.clone(),
            attempt: r.submission_attempt,
            start: r.num_computed_tokens,
            tokens,
            prefill: r.is_prefill(),
            samples: r.num_computed_tokens + tokens >= Self::known_tokens(r),
        }
    }

    /// Form the next batch (pp.md §3.2). Allocates KV for the selected
    /// positions but leaves the scheduled frontier where it is, so the
    /// caller can price the batch from the requests as they stand; then
    /// [`Self::submit_pp_batch`].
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
        let threshold = self.config.long_prefill_token_threshold;
        let cap = if threshold > 0 && self.running.len() + self.waiting.len() > 1 {
            threshold
        } else {
            u32::MAX
        };

        // Running requests first, in order.
        let mut idx = 0;
        'running: while idx < self.running.len() && budget > 0 {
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
                let tail = self.running.len() - 1;
                if out.entries.iter().any(|&(i, _)| i == tail)
                    || self.pp_pins(&self.running[tail]) > 0
                {
                    out.stalled = true;
                    break 'running;
                }
                let mut victim = self.running.remove(tail);
                self.preempt_request(&mut victim);
                self.waiting.push_front(victim);
                out.preempted += 1;
                if tail == idx {
                    continue 'running;
                }
            }
            self.kv_cache_manager
                .allocate_blocks(&mut self.running[idx], tokens)
                .expect("free-block check above guarantees allocation");
            let r = &self.running[idx];
            let before = r.num_computed_tokens;
            self.kv_cache_manager
                .publish_boundary_states(r, before, before + tokens);
            out.entries.push((idx, Self::pp_entry(r, tokens)));
            budget -= tokens;
            idx += 1;
        }

        // Then admissions, unless growth preempted or stalled.
        if out.preempted > 0 || out.stalled {
            return out;
        }
        while !self.waiting.is_empty()
            && budget > 0
            && self.seqs_held() < self.config.max_num_seqs as usize
        {
            let sel = self.select_next_waiting_request();
            let request = &self.waiting[sel];
            let lookup = self.kv_cache_manager.peek_prefix_cache(request);
            let cached = self.usable_cached_tokens(request, lookup.hbm_tokens);
            let known = Self::known_tokens(request);
            let tokens = known.saturating_sub(cached).min(budget).min(cap);
            if tokens == 0 {
                break;
            }
            let chunk_end = cached + tokens;
            let gate = match self.config.admission {
                AdmissionRule::FullSequence => chunk_end.max(known),
                AdmissionRule::FirstChunk => chunk_end,
            };
            if !self.kv_cache_manager.can_grow_to(request, gate) {
                break;
            }
            let mut request = self.waiting.remove(sel).unwrap();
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
            out.entries.push((self.running.len(), Self::pp_entry(&request, tokens)));
            self.running.push(request);
            budget -= tokens;
        }
        out
    }

    /// Submit the formed batch: advance each request's scheduled frontier
    /// and pin it until its entry retires.
    pub(crate) fn submit_pp_batch(&mut self, entries: &[(usize, PpEntry)], now: f64) {
        let pp = self.pp.as_mut().expect("a PP scheduler");
        for (idx, e) in entries {
            let r = &mut self.running[*idx];
            debug_assert_eq!(r.request_id, e.request_id);
            r.num_computed_tokens += e.tokens;
            r.last_pass.get_or_insert((now, 0));
            *pp.pins.entry((e.request_id.clone(), e.attempt)).or_default() += 1;
        }
    }

    /// Retire a batch at its final-stage completion: unpin its entries,
    /// commit the sampled tokens of live attempts, release cancelled
    /// requests' KV after their last entry and reap finished requests.
    pub(crate) fn retire_pp_batch(&mut self, entries: &[PpEntry], now: f64) -> PpRetired {
        let mut out = PpRetired::default();
        for e in entries {
            let pp = self.pp.as_mut().expect("a PP scheduler");
            let key = (e.request_id.clone(), e.attempt);
            let left = match pp.pins.get_mut(&key) {
                Some(n) => {
                    *n -= 1;
                    *n
                }
                None => 0,
            };
            if left == 0 {
                pp.pins.remove(&key);
            }
            let live = self
                .running
                .iter()
                .position(|r| r.request_id == e.request_id && r.submission_attempt == e.attempt);
            if let Some(i) = live {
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
            } else if left == 0 {
                if let Some(i) = pp.cancelled.iter().position(|r| {
                    r.request_id == e.request_id && r.submission_attempt == e.attempt
                }) {
                    let mut r = pp.cancelled.remove(i);
                    self.kv_cache_manager.free_request(&mut r);
                }
            }
        }
        debug_assert!(self
            .running
            .iter()
            .all(|r| !r.is_finished() || self.pp_pins(r) == 0));
        self.reap_finished(now, &mut out.completed);
        out
    }

    /// Cancel running `request_id` now: it leaves `running` (no further
    /// scheduling, progress or tokens). `Some(true)`: its in-flight entries
    /// keep its KV until the last retires; `Some(false)`: freed now.
    pub(crate) fn pp_cancel_running(&mut self, request_id: &str) -> Option<bool> {
        let i = self.running.iter().position(|r| r.request_id == request_id)?;
        let mut r = self.running.remove(i);
        if self.pp_pins(&r) > 0 {
            self.pp.as_mut().unwrap().cancelled.push(r);
            Some(true)
        } else {
            self.kv_cache_manager.free_request(&mut r);
            Some(false)
        }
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
    fn a_pinned_tail_stalls_growth_without_preemption_or_admission() {
        // Block size 16 in the test config. 6 blocks: "a" (prompt 40, 3
        // blocks, spanning two in-flight batches) and "b" (prompt 31 + 2
        // outputs, two blocks, growing into a third).
        let mut s = pp_scheduler(|c| c.max_num_batched_tokens = 32, 5);
        let bs = s.config().block_size;
        assert_eq!(bs, 16);
        s.add_request(req("b", 31, 40));
        let b = form_submit(&mut s, 0.0);
        s.retire_pp_batch(&b, 0.5);
        // b decodes at position 31 (in its second block)...
        s.add_request(req("a", 40, 2));
        let b0 = form_submit(&mut s, 1.0);
        assert_eq!(shape(&b0), vec![("b", 31, 1), ("a", 0, 31)]);
        let b1 = form_submit(&mut s, 1.0);
        assert_eq!(shape(&b1), vec![("a", 31, 9)]);
        s.retire_pp_batch(&b0, 2.0);
        // b's next position (32) needs a fourth... sixth block: none free,
        // and the FCFS tail "a" is pinned by b1: stall, no preemption.
        s.add_request(req("c", 4, 2));
        let f = s.form_pp_batch(2.0);
        assert!(f.stalled && f.preempted == 0 && f.entries.is_empty(), "{f:?}");
        assert_eq!(s.num_waiting(), 1);
        // Both of a's chunks kept their ids, offsets and blocks.
        assert_eq!(s.running()[1].request_id, "a");
        assert_eq!(s.running()[1].num_computed_tokens, 40);
        assert_eq!(s.num_preemptions(), 0);
        // After a's last chunk retires, a is unpinned: b's growth preempts
        // it (recompute from scratch, committed output kept) and grows.
        let r = s.retire_pp_batch(&b1, 3.0);
        assert_eq!(r.tokens, vec![("a".to_string(), 1)]);
        let f = s.form_pp_batch(3.0);
        assert_eq!(f.preempted, 1);
        assert_eq!(shape(&f.entries.iter().map(|e| e.1.clone()).collect::<Vec<_>>()), vec![("b", 32, 1)]);
        s.submit_pp_batch(&f.entries, 3.0);
        let a = s.waiting().front().unwrap();
        assert_eq!((a.request_id.as_str(), a.num_output_tokens, a.num_computed_tokens), ("a", 1, 0));
        assert_eq!(s.num_preemptions(), 1);
    }

    #[test]
    fn cancelled_pinned_requests_hold_kv_until_their_last_entry_retires() {
        let mut s = pp_scheduler(|c| c.max_num_batched_tokens = 16, 100);
        s.add_request(req("a", 40, 2));
        let b0 = form_submit(&mut s, 0.0);
        let b1 = form_submit(&mut s, 0.0);
        let free = s.kv_cache_manager().num_free_blocks();
        assert_eq!(s.pp_cancel_running("a"), Some(true));
        assert!(s.form_pp_batch(0.0).entries.is_empty());
        assert_eq!(s.kv_cache_manager().num_free_blocks(), free);
        let r = s.retire_pp_batch(&b0, 1.0);
        assert!(r.tokens.is_empty() && r.progress.is_empty());
        assert_eq!(s.pp_cancelled_pinned(), 1);
        assert!(!s.is_drained());
        s.retire_pp_batch(&b1, 2.0);
        assert_eq!(s.pp_cancelled_pinned(), 0);
        assert!(s.is_drained());
        assert_eq!(s.kv_cache_manager().num_free_blocks(), 100);
    }
}
