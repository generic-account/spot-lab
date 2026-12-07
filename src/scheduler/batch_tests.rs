//! Convergence: the PP scheduler tests (formerly `pp.rs`) and the WP1 test
//! matrix, on the unified `form_batch` / `submit_batch` / `retire_batch`.

use super::*;
use crate::config::Config;
use std::collections::HashMap;
use std::ops::{Deref, DerefMut};

/// A scheduler driven at fixed formation options (P = 2 unless changed).
struct Pp {
    s: Scheduler,
    opts: FormOptions,
}

impl Deref for Pp {
    type Target = Scheduler;
    fn deref(&self) -> &Scheduler {
        &self.s
    }
}

impl DerefMut for Pp {
    fn deref_mut(&mut self) -> &mut Scheduler {
        &mut self.s
    }
}

/// A retirement with owned ids, for terse assertions.
#[derive(Debug, Default)]
struct Ret {
    tokens: Vec<(String, u32)>,
    prefilled: Vec<String>,
    completed: Vec<Request>,
    progress: Vec<(String, bool, u32, u32, u32)>,
    outcomes: Vec<EntryOutcome>,
}

impl Pp {
    fn form_pp_batch(&mut self, now: f64) -> FormedBatch {
        self.s.form_batch(now, self.opts)
    }
    fn submit_pp_batch(&mut self, entries: &[(usize, BatchEntry)], now: f64) {
        let step = if self.opts.async_v2 { self.s.step } else { 0 };
        let f = FormedBatch { entries: entries.to_vec(), step, ..FormedBatch::default() };
        self.s.submit_batch(&f, now);
    }
    fn retire_pp_batch(&mut self, b: &[BatchEntry], now: f64) -> Ret {
        let r = self.s.retire_batch(b, &[], now);
        Ret {
            tokens: r.committed_tokens.iter().map(|(id, n)| (id.to_string(), *n)).collect(),
            prefilled: r.prefilled.iter().map(|id| id.to_string()).collect(),
            completed: r.completed,
            progress: r.progress.iter().map(|(id, a, b, c, d)| (id.to_string(), *a, *b, *c, *d)).collect(),
            outcomes: r.outcomes,
        }
    }
    fn pp_cancel_running(&mut self, id: &str) -> Option<()> {
        self.s.cancel_running(id)
    }
    fn take_pp_prefill_complete(&mut self) -> Vec<Request> {
        self.s.take_handoff_ready()
    }
    fn pp_has_requests(&self) -> bool {
        self.s.has_requests()
    }
    fn pp_any_step_gated(&self) -> bool {
        self.s.any_step_gated()
    }
    fn pp_any_sampler_live(&self, b: &[BatchEntry]) -> bool {
        self.s.any_sampler_live(b)
    }
    fn pp_take_rejected(&mut self) -> Vec<Request> {
        self.s.take_rejected()
    }
}

/// A PP scheduler over the test model with `blocks` KV blocks.
fn pp_scheduler(edit: impl FnOnce(&mut SchedulerConfig), blocks: u64) -> Pp {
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
    let async_v2 = config.scheduler.pipeline.runner == Some(PpRunner::AsyncV2);
    let s = Scheduler::new(config.scheduler, kv);
    Pp { s, opts: FormOptions { plan: StepPlan::Auto, async_v2, stages: 2 } }
}

fn req(id: &str, prompt: u32, output: u32) -> Request {
    Request::new(id.into(), 0, 0.0, prompt, output)
}

fn form_submit(s: &mut Pp, now: f64) -> Vec<BatchEntry> {
    let f = s.form_pp_batch(now);
    s.submit_pp_batch(&f.entries, now);
    f.entries.into_iter().map(|(_, e)| e).collect()
}

fn shape(es: &[BatchEntry]) -> Vec<(&str, u32, u32)> {
    es.iter().map(|e| (&*e.request_id, e.start, e.tokens)).collect()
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

fn async_scheduler(stop: Option<AsyncStop>, blocks: u64, cap: u32) -> Pp {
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
    assert!(s.inflight_outstanding() == (0, 0), "async state left with it");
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
    assert_eq!(s.running()[0].inflight.placeholders, 2);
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
    assert!(s.running().is_empty() && s.inflight_outstanding() == (0, 0));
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
    assert_eq!(b.inflight.placeholders, 0);
    // b's stale decode delivers token 2 (no progress); a's live one counts.
    let r = s.retire_pp_batch(&b3, 2.0);
    assert_eq!(r.tokens, vec![("a".to_string(), 1), ("b".to_string(), 1)]);
    assert_eq!(r.progress.len(), 1);
    assert_eq!(s.waiting()[0].num_output_tokens, 2);
    assert_eq!(s.running()[0].inflight.placeholders, 1);
}

/// Review F1 (async migration strands a request): a migration head held
/// for its freeze while its decode is in flight is preempted to `waiting`
/// by another request's growth in the same formation; the migration aborts
/// and releases the hold. The release must reach the waiting request, or a
/// readmission whose chunk samples no token leaves it held (skipped by
/// every later formation) forever.
#[test]
fn async_v2_aborted_freeze_hold_reaches_a_preempted_request() {
    // Block size 16, 3 blocks. "a" (15 + 3 out) and "b" (16 + 3 out)
    // prefill together; b's step-3 decode (position 16) takes the last
    // block. b is then held for a freeze; at step 5 a's position 16 needs
    // a block and FCFS preempts b (the tail) with its decode in flight.
    let mut s = async_scheduler(None, 3, 64);
    s.add_request(req("a", 15, 3));
    s.add_request(req("b", 16, 3));
    let b1 = form_submit(&mut s, 0.0);
    assert_eq!(shape(&b1), vec![("a", 0, 15), ("b", 0, 16)]);
    assert!(form_submit(&mut s, 0.0).is_empty());
    let b3 = form_submit(&mut s, 0.0);
    assert_eq!(shape(&b3), vec![("a", 15, 1), ("b", 16, 1)]);
    s.hold_for_freeze("b");
    s.retire_pp_batch(&b1, 1.0);
    assert!(form_submit(&mut s, 1.0).is_empty()); // step 4: a gated, b held
    let f = s.form_pp_batch(1.0);
    assert_eq!(f.preempted, 1);
    assert_eq!(shape(&f.entries.iter().map(|e| e.1.clone()).collect::<Vec<_>>()), vec![("a", 16, 1)]);
    s.submit_pp_batch(&f.entries, 1.0);
    let b5: Vec<BatchEntry> = f.entries.into_iter().map(|(_, e)| e).collect();
    assert_eq!(s.waiting()[0].request_id, "b");
    assert_eq!(s.waiting()[0].inflight.next_eligible_step, FREEZE_HOLD);
    // The migration aborts (preempted): its hold goes with it.
    s.release_freeze_hold("b");
    assert_ne!(s.waiting()[0].inflight.next_eligible_step, FREEZE_HOLD);
    // A one-token budget: b's readmission chunk samples no token.
    s.s.config.max_num_batched_tokens = 1;
    let mut fly: std::collections::VecDeque<Vec<BatchEntry>> = vec![b3, b5].into();
    let mut done: Vec<(String, u32)> = Vec::new();
    let mut t = 2.0;
    for _ in 0..200 {
        if done.len() == 2 {
            break;
        }
        let b = form_submit(&mut s, t);
        if !b.is_empty() {
            fly.push_back(b);
        }
        if let Some(front) = fly.pop_front() {
            let r = s.retire_pp_batch(&front, t + 0.5);
            done.extend(r.completed.iter().map(|q| (q.request_id.clone(), q.num_output_tokens)));
        }
        t += 1.0;
    }
    done.sort();
    assert_eq!(done, vec![("a".to_string(), 3), ("b".to_string(), 3)]);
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
fn shared_prefix_scheduler() -> Pp {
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
fn drain_serial(s: &mut Pp, now: f64) -> Vec<Vec<BatchEntry>> {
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
    a.lose_worker();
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
    let b1: Vec<BatchEntry> = f.entries.into_iter().map(|(_, e)| e).collect();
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
            let b: Vec<BatchEntry> = f.entries.into_iter().map(|(_, e)| e).collect();
            if let Some(e) = b.iter().find(|e| &*e.request_id == "a" && preempted) {
                let outputs = s.running().iter().find(|r| r.request_id == "a").unwrap().num_output_tokens;
                return (outputs, (e.request_id.to_string(), e.start, e.tokens));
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
fn two_copies_then_cancel_first() -> (Pp, Vec<Vec<BatchEntry>>) {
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
            // The plain (sync, P = 1) engine: Q = 1 form → submit → retire.
            let f = s.form_batch(now, FormOptions { plan: StepPlan::Auto, async_v2: false, stages: 1 });
            for r in &f.rejected {
                done.insert(r.request_id.clone(), (r.rejected, r.num_output_tokens));
            }
            s.submit_batch(&f, now);
            let es: Vec<BatchEntry> = f.entries.into_iter().map(|(_, e)| e).collect();
            for r in s.retire_batch(&es, &[], now + 0.5).completed {
                done.insert(r.request_id.clone(), (r.rejected, r.num_output_tokens));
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

fn async_mml(stop: Option<AsyncStop>, blocks: u64, cap: u32, mml: u32) -> Pp {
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
    assert_eq!(s.row_tokens(&r, 20, u32::MAX, true, true), 3);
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
    assert_eq!(s.running()[0].inflight.placeholders, 1);
    let mut b = s.running.remove(0);
    s.preempt_request(&mut b);
    s.waiting.push_front(b);
    s.cancel_request("b", 2.0).unwrap();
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
    let mut inflight: std::collections::VecDeque<Vec<BatchEntry>> = Default::default();
    let mut now = 0.0;
    let probe = |s: &Pp| {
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

fn b_is_last(s: &Pp) -> bool {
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
        assert!(s.running().is_empty() && s.inflight_outstanding() == (0, 0));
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

/// Async V2 at P = 1 (Q = 2, stagger 1 step): the next decode is formed on
/// the placeholder while the previous pass flies; at EOS one decode is
/// wasted, as at P >= 2.
#[test]
fn async_v2_at_p1_decodes_the_placeholder_the_next_step() {
    let mut s = async_scheduler(None, 1000, 16);
    s.opts.stages = 1;
    s.add_request(req("a", 10, 3));
    let b1 = form_submit(&mut s, 0.0);
    assert_eq!(shape(&b1), vec![("a", 0, 10)]);
    assert!(b1[0].samples && b1[0].needed);
    // Step 2 is not gated at P = 1: it decodes the placeholder position.
    let b2 = form_submit(&mut s, 0.0);
    assert_eq!(shape(&b2), vec![("a", 10, 1)]);
    assert_eq!(s.running()[0].inflight.placeholders, 2);
    assert_eq!(s.entries_in_flight("a"), 2);
    // Q = 2 reached: the oldest pass retires.
    let r = s.retire_pp_batch(&b1, 1.0);
    assert_eq!(r.tokens, vec![("a".to_string(), 1)]);
    assert_eq!(s.retired_frontier(&s.running()[0]), 10);
    let b3 = form_submit(&mut s, 1.0);
    assert_eq!(shape(&b3), vec![("a", 11, 1)]);
    s.retire_pp_batch(&b2, 2.0);
    // EOS: the scheduler cannot foresee the stop; one more decode.
    let b4 = form_submit(&mut s, 2.0);
    assert_eq!(shape(&b4), vec![("a", 12, 1)]);
    let r = s.retire_pp_batch(&b3, 3.0);
    assert_eq!((r.completed.len(), r.completed[0].num_output_tokens), (1, 3));
    let r = s.retire_pp_batch(&b4, 4.0);
    assert!(r.tokens.is_empty() && r.completed.is_empty());
    assert_eq!(r.outcomes, vec![EntryOutcome::Gone]);
    assert!(s.running().is_empty() && s.inflight_outstanding() == (0, 0));
}

/// A worker kill rewinds every in-flight batch: scheduled frontiers fall
/// back to the retired frontier and nothing stays in flight (sync P = 3
/// and async P = 1).
#[test]
fn rewind_inflight_drops_scheduled_frontiers_to_the_retired_frontier() {
    let mut s = pp_scheduler(|c| c.max_num_batched_tokens = 10, 1000);
    s.opts.stages = 3;
    s.add_request(req("a", 25, 3));
    let b0 = form_submit(&mut s, 0.0);
    let _b1 = form_submit(&mut s, 0.0);
    let _b2 = form_submit(&mut s, 0.0);
    assert_eq!(s.running()[0].num_computed_tokens, 25);
    s.retire_pp_batch(&b0, 1.0);
    assert_eq!(s.entries_in_flight("a"), 2);
    s.rewind_inflight();
    let a = &s.running()[0];
    assert_eq!((a.num_computed_tokens, s.retired_frontier(a)), (10, 10));
    assert_eq!(s.entries_in_flight("a"), 0);
    assert_eq!(s.inflight_outstanding(), (0, 0));
    // Formation resumes from the retired frontier.
    assert_eq!(shape(&form_submit(&mut s, 1.0)), vec![("a", 10, 10)]);

    let mut s = async_scheduler(None, 1000, 16);
    s.opts.stages = 1;
    s.add_request(req("a", 10, 3));
    let b1 = form_submit(&mut s, 0.0);
    let _b2 = form_submit(&mut s, 0.0);
    s.retire_pp_batch(&b1, 1.0);
    s.rewind_inflight();
    let a = &s.running()[0];
    assert_eq!((a.num_computed_tokens, a.num_output_tokens), (10, 1));
    assert_eq!(s.inflight_outstanding(), (0, 0));
    // The rewound decode forms again from position 10.
    assert_eq!(shape(&form_submit(&mut s, 1.0)), vec![("a", 10, 1)]);
}

