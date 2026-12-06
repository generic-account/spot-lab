//! CONV-DELETE (whole file). The old engine's legacy pass path, kept
//! byte-for-byte as it was so the current `engine.rs` compiles unchanged and
//! so the equivalence harness can compare it against the unified
//! `Scheduler::{form_batch, submit_batch, retire_batch}`. Deleted at
//! integration together with `pp.rs` and `equivalence_tests.rs`.

use super::*;
use crate::scheduler::decision::{ScheduleDecision, ScheduledSeq};

/// Which running requests a Phase 1 pass of [`Scheduler::schedule`] serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunningPass {
    /// Every running request (mixed prefill and decode batches).
    All,
    /// Only requests still computing their prompt.
    Prefill,
    /// Only requests past their prompt.
    Decode,
}

impl RunningPass {
    fn takes(self, request: &Request) -> bool {
        match self {
            RunningPass::All => true,
            RunningPass::Prefill => request.is_prefill(),
            RunningPass::Decode => !request.is_prefill(),
        }
    }
}

impl Scheduler {
    /// SPOTLAB: patch 16 (spec). Whether `request`, admitted from
    /// `waiting` with `computed` positions resident after cache hits, is
    /// padded to `1 + nextn` positions with no valid draft (vLLM 0.32 /
    /// AISim `plan_mtp_work`): exactly one known token left, no prefill
    /// scheduled yet this pass, and something already scheduled or
    /// computed.
    fn spec_pads(
        &self,
        request: &Request,
        computed: u32,
        decision: &ScheduleDecision,
        running_scheduled: bool,
    ) -> bool {
        self.spec_nextn > 0
            && Self::known_tokens(request).saturating_sub(computed) == 1
            && (computed > 0 || running_scheduled)
            && !decision.batch.iter().any(|s| {
                let r = &self.running[s.idx];
                r.num_computed_tokens < r.num_prompt_tokens
            })
    }

    /// SPOTLAB: patch 16 (spec). Record what `running[idx]`'s pass computes
    /// past its known sequence: `extra` positions, of which `valid` are
    /// drafts verification may accept.
    fn set_spec_work(&mut self, idx: usize, extra: u32, valid: u32) {
        let r = &mut self.running[idx];
        r.spec_extra = extra;
        r.spec_valid_drafts = valid;
        r.spec_pad = false;
    }


    /// Main scheduling function, called once per iteration.
    pub fn schedule(&mut self, current_time: f64) -> ScheduleDecision {
        self.schedule_step(current_time, StepPlan::Auto)
    }

    /// [`Self::schedule`] with the step's kind fixed by the caller, as a
    /// DP-attention replica fixes it for all its ranks: `Prefill` gives the
    /// running chunked prompts their next chunk and admits waiting requests
    /// only if `admit`; `Decode` advances only requests past their prompt.
    pub fn schedule_step(&mut self, current_time: f64, plan: StepPlan) -> ScheduleDecision {
        // Promote any pending KV transfers whose deadline has passed; their
        // KV is now resident in HBM and they can be scheduled normally.
        self.promote_finished_transfers(current_time);
        // SPOTLAB: patch 13. Boundary state checkpoints published by the
        // previous step become visible to this step's lookups.
        self.kv_cache_manager.begin_step();

        let mut decision = ScheduleDecision {
            batch: std::mem::take(&mut self.spare_batch),
            ..ScheduleDecision::default()
        };
        let mut token_budget = self.config.max_num_batched_tokens;
        decision.completed.append(&mut self.rejected);

        // Phase 0: free finished requests' blocks before any new allocation.
        self.reap_finished(current_time, &mut decision.completed);
        // SPOTLAB: vLLM 0.32 applies the long-prefill threshold only when
        // there is someone to starve (legacy gate L3).
        self.prefill_cap = if self.config.enable_chunked_prefill {
            self.long_prefill_cap()
        } else {
            u32::MAX
        };

        // Prefetches due now start before admission competes for the
        // free blocks they land in.
        self.fire_due_prefetches(current_time);

        // Phase 1: schedule RUNNING requests, preempting under KV pressure.
        // Without mixed batches (SGLang) this pass forms a prefill step: the
        // running chunked prompts now, admissions below; decodes wait.
        let alternate = !self.config.mix_prefill_with_decode;
        let pass = match plan {
            StepPlan::Auto if alternate => RunningPass::Prefill,
            StepPlan::Auto => RunningPass::All,
            StepPlan::Prefill { .. } => RunningPass::Prefill,
            StepPlan::Decode => RunningPass::Decode,
        };
        self.schedule_running(current_time, &mut decision, &mut token_budget, pass);
        // SPOTLAB: patch 16 (spec). Whether a running request is scheduled
        // (padding of a waiting request needs one, or computed positions).
        let running_scheduled = !decision.batch.is_empty();
        let admit = match plan {
            StepPlan::Auto => true,
            StepPlan::Prefill { admit } => admit,
            StepPlan::Decode => false,
        };

        // HiCache best-effort storage prefetching runs only while the request
        // is genuinely queued. Once an admission slot and token budget exist,
        // stop its unfinished stage and let the normal lookup use whatever
        // closer prefix has already landed.
        if decision.num_preempted == 0
            && token_budget > 0
            && self.seqs_held() < self.config.max_num_seqs as usize
            && matches!(self.storage_prefetch, StoragePrefetchPolicy::BestEffort {})
            && !self.pending_storage.is_empty()
        {
            let mut request = self.pending_storage.remove(0);
            self.kv_cache_manager.cancel_staging(&request.request_id);
            request.ready_at = None;
            request.num_cached_tokens = 0;
            request.storage_prefetch_abandoned = true;
            self.waiting.push_front(request);
        }

        // Balance-set hysteresis: cross into the held state at the high
        // watermark, leave it only once the running working set drains below
        // the low watermark. Evaluated once per pass, before admission.
        if let Some(bs) = self.config.balance_set {
            let cap = self.kv_cache_manager.total_blocks() as f64;
            let committed = self.committed_working_set_blocks() as f64;
            if self.gated && committed < bs.low_or_high() * cap {
                self.gated = false;
            } else if !self.gated && committed >= bs.high * cap {
                self.gated = true;
            }
        }

        // Phase 2: admit WAITING requests (only if nothing was preempted:
        // preemption means KV is full, so admitting would just be preempted
        // again).
        if admit && decision.num_preempted == 0 {
            while !self.waiting.is_empty() && token_budget > 0 {
                if self.seqs_held() >= self.config.max_num_seqs as usize {
                    break;
                }

                // Balance set: hold the queue while gated, and never let an
                // admission push the running working set past the high
                // watermark. The held request keeps its arrival time, so its
                // wait is charged to its latency — the cost of not
                // overcommitting.
                if let Some(bs) = self.config.balance_set {
                    if self.gated {
                        break;
                    }
                    let cap = self.kv_cache_manager.total_blocks() as f64;
                    let committed = self.committed_working_set_blocks();
                    let need = self.kv_cache_manager.blocks_for_context(
                        self.waiting[self.select_next_waiting_request()].num_prompt_tokens,
                    );
                    // Always keep one request making progress: a working set
                    // larger than the watermark (or the whole cache) must
                    // still run alone, or it starves forever. The gate only
                    // holds a request when something is already resident.
                    if committed > 0 && committed + need > (bs.high * cap) as usize {
                        self.gated = true;
                        break;
                    }
                }

                let selected_idx = self.select_next_waiting_request();
                // SPOTLAB: A4 / L2. A resumed request's full output blocks.
                Self::extend_output_hashes(
                    &self.config,
                    &self.kv_cache_manager,
                    &mut self.waiting[selected_idx],
                );
                self.recheck_released_handoff_skip(selected_idx);
                let request = &self.waiting[selected_idx];

                if self.config.enable_preemption_free && !self.can_admit_without_preemption(request)
                {
                    break; // Can't admit without risking future preemption need
                }

                // KV for the first `num_computed_tokens` positions arrived
                // from outside this worker (a disaggregated hand-off): it is
                // resident, needs blocks, and needs no compute. A preempted
                // request never takes this path (preemption zeroes
                // `num_computed_tokens`); a request parked on a tier
                // promotion holds its reserved blocks so it doesn't either.
                if request.num_computed_tokens > 0 && request.kv_blocks.is_empty() {
                    // SPOTLAB: patch 16 (spec). A delivered request with one
                    // known token left is padded to `1 + nextn` positions,
                    // no valid draft; short of that budget, admission stops.
                    let computed = request.num_computed_tokens;
                    let pad = self.spec_pads(request, computed, &decision, running_scheduled);
                    if pad && token_budget < 1 + self.spec_nextn {
                        break;
                    }
                    let tokens_to_schedule = if pad {
                        1 + self.spec_nextn
                    } else {
                        self.tokens_to_schedule(request, token_budget)
                    };
                    if tokens_to_schedule == 0 {
                        break;
                    }
                    let extra = if pad { self.spec_nextn } else { 0 };
                    if !self.kv_cache_manager.can_reserve_to(
                        request,
                        computed + tokens_to_schedule + self.spec_lookahead,
                        computed + tokens_to_schedule,
                        computed,
                    ) {
                        if self.release_handoff_pins_when_stuck() {
                            continue;
                        }
                        break;
                    }
                    let mut request = self.waiting.remove(selected_idx).unwrap();
                    // Blocks for the transferred context plus this step.
                    // Prompt blocks this worker already holds are shared by
                    // reference (they were skipped by the transfer); the
                    // rest are fresh and publish the prompt's hashes here.
                    self.kv_cache_manager
                        .allocate_with_lookahead(
                            &mut request,
                            tokens_to_schedule,
                            self.spec_lookahead,
                            computed,
                        )
                        .expect("free-block check above guarantees allocation");
                    // SPOTLAB: PP package 4 (review). Its blocks now hold
                    // the skipped prefix: the hand-off's hold goes.
                    self.release_handoff_pin(&request.request_id);
                    // SPOTLAB: patch 13.
                    self.kv_cache_manager.publish_boundary_states(
                        &request,
                        computed,
                        computed + tokens_to_schedule - extra,
                    );
                    decision.batch.push(ScheduledSeq {
                        idx: self.running.len(),
                        num_tokens: tokens_to_schedule,
                    });
                    token_budget -= tokens_to_schedule;
                    self.running.push(request);
                    self.set_spec_work(self.running.len() - 1, extra, 0);
                    continue;
                }

                let mut lookup = self.kv_cache_manager.peek_prefix_cache(request);
                if request.storage_prefetch_abandoned {
                    self.kv_cache_manager.discard_unstaged_sources(&mut lookup);
                }
                // Fetch or recompute the tier-held part: recomputing
                // shrinks the lookup to the HBM + in-flight prefix (the
                // tier keeps its copy).
                let resident = lookup.hbm_tokens + lookup.in_flight_tokens;
                if self.recompute_instead(request, &lookup, resident) {
                    let recomputed: u32 = lookup.promote_tokens_per_tier.iter().sum();
                    self.kv_cache_manager.record_recompute(recomputed);
                    lookup.total_cached_tokens = resident;
                    lookup
                        .promote_tokens_per_tier
                        .iter_mut()
                        .for_each(|t| *t = 0);
                    lookup
                        .promote_bytes_per_tier
                        .iter_mut()
                        .for_each(|b| *b = 0);
                }
                let cached_tokens = self.usable_cached_tokens(request, lookup.total_cached_tokens);

                // HiCache stages an external-store hit into the next closer
                // store before allocating any destination HBM. Re-run the
                // lookup after the stage lands; a hierarchy with more than
                // three levels repeats this one level at a time.
                if lookup.needs_promotion() && self.kv_cache_manager.needs_staging(&lookup) {
                    let request = self.waiting.remove(selected_idx).unwrap();
                    match self.park_on_storage_stage(request, &lookup, cached_tokens, current_time)
                    {
                        StagePark::Parked => continue,
                        StagePark::Proceed(request) => {
                            self.waiting.insert(selected_idx, request);
                            // The source changed between lookup and submit.
                            // Re-run lookup rather than falling through with
                            // the stale result.
                            continue;
                        }
                        StagePark::Blocked(request) => {
                            // The destination store is full of pinned blocks
                            // (or the copy is arriving from another request's
                            // stage). A stage completion / consumption frees
                            // the room and re-runs a schedule pass, which
                            // retries this request. Do NOT `continue` here:
                            // nothing about the store can change within this
                            // pass, so re-selecting the same head spins
                            // forever.
                            self.waiting.insert(selected_idx, request);
                            break;
                        }
                        StagePark::Fallback(mut request) => {
                            // The external prefix can never be staged. Mark
                            // the prefetch abandoned so the next iteration
                            // truncates the lookup to the reachable prefix
                            // and recomputes the external suffix — a changed
                            // input, so the retry terminates.
                            request.storage_prefetch_abandoned = true;
                            self.waiting.insert(selected_idx, request);
                            continue;
                        }
                    }
                }

                // If part of the prefix lives in a slower tier (or is in
                // flight for another request), kick off / join an async
                // promotion: reserve HBM blocks for the cached portion and
                // park the request until the transfer completes. The
                // running batch is unaffected (PCIe runs in parallel with
                // HBM).
                if (lookup.needs_promotion() || lookup.needs_join()) && cached_tokens > 0 {
                    // Each request reserves its own landing blocks; blocks
                    // already in flight for a leader are shared by
                    // reference. Bytes/PCIe cost is only paid for the
                    // spillover portion; the in-flight portion is joined.
                    // Promote only what can then run: a landing that fits
                    // but leaves no room for the rest of the prompt would
                    // sit on the KV while running requests starve (and be
                    // released and re-promoted every time one grows).
                    if !self.kv_cache_manager.can_grow_to_cached(
                        request,
                        request.num_prompt_tokens,
                        cached_tokens,
                    ) {
                        // Nothing runs and nothing is in flight, so no block
                        // will free itself: the HBM is held by other waiting
                        // requests' landed promotions. Give those up (tier
                        // copies stay) from the back of the queue until this
                        // one fits — the rule the resident path applies below.
                        let need = self
                            .kv_cache_manager
                            .blocks_for_context(request.num_prompt_tokens)
                            .saturating_sub(request.kv_blocks.len() + request.aux_blocks.len());
                        if self.running.is_empty()
                            && self.pending_transfers.is_empty()
                            && self.release_waiting_kv(selected_idx, need)
                        {
                            continue;
                        }
                        if self.release_handoff_pins_when_stuck() {
                            continue;
                        }
                        break;
                    }
                    let mut request = self.waiting.remove(selected_idx).unwrap();
                    self.kv_cache_manager.record_prefix_lookup(&lookup);
                    request.num_cached_tokens = cached_tokens;
                    let tier_tokens: u32 = lookup.promote_tokens_per_tier.iter().sum();
                    match request.lookup.as_mut() {
                        Some(l) => {
                            l.lookups += 1;
                            if l.promote_start.is_none() {
                                l.promote_start = Some(current_time);
                            }
                        }
                        None => {
                            request.lookup = Some(crate::request::LookupRecord {
                                at: current_time,
                                hbm_tokens: resident.min(cached_tokens),
                                tier_tokens,
                                promote_start: Some(current_time),
                                promote_land: None,
                                lookups: 1,
                            })
                        }
                    }
                    // A request back from an earlier promotion already holds
                    // (and has computed) that prefix; reserve only the
                    // positions beyond it — a sibling on a node-shared tier
                    // may have backed more of its prompt since.
                    let beyond_held = cached_tokens.saturating_sub(request.num_computed_tokens);
                    self.kv_cache_manager
                        .reserve_blocks_for_transfer(&mut request, beyond_held)
                        .expect("blocks_needed already verified against capacity");

                    // Two paths, possibly both: start a transfer for the
                    // spillover portion, and/or join an existing one for
                    // the in-flight portion.
                    if lookup.needs_promotion() {
                        self.kv_cache_manager.start_transfer(
                            request.request_id.clone(),
                            &lookup,
                            &request.prompt_block_hashes,
                            current_time,
                        );
                    } else {
                        self.kv_cache_manager
                            .join_transfer(request.request_id.clone(), &lookup);
                    }
                    // Its ready time is projected on demand (see
                    // `earliest_pending_ready`): the memory graph's drain
                    // event wakes the worker when the transfer completes.
                    request.load_started_at = (self.load_overlap == LoadOverlap::Layerwise
                        && self.promote_fill.stages())
                    .then_some(current_time);
                    self.pending_transfers.push(request);
                    continue;
                }

                // Cached prefix already resident in HBM: skip its compute.
                // The blocks are still allocated (by reference) so the
                // request holds them for its lifetime.
                // SPOTLAB: patch 16 (spec). A fully cached prompt with one
                // known token left is padded like a delivered request.
                let pad = self.spec_pads(request, cached_tokens, &decision, running_scheduled);
                if pad && token_budget < 1 + self.spec_nextn {
                    break;
                }
                let extra = if pad { self.spec_nextn } else { 0 };
                let tokens_to_schedule = if pad {
                    1 + self.spec_nextn
                } else {
                    self.tokens_to_schedule_from(request, cached_tokens, token_budget)
                };
                if tokens_to_schedule == 0 {
                    break;
                }
                // Cached-prefix blocks held by running requests are shared by
                // reference and cost no free blocks; a promoted request already
                // holds its own. Same rule as the allocation below.
                // SPOTLAB: under `AdmissionRule::FullSequence` the whole known
                // sequence must fit before the first chunk is tested (vLLM
                // >= 0.19 `allocate_slots(full_sequence_must_fit=True)`).
                // Failing either test leaves the request waiting.
                let chunk_end = cached_tokens + tokens_to_schedule - extra;
                let gate_tokens = match self.config.admission {
                    AdmissionRule::FullSequence => chunk_end.max(Self::known_tokens(request)),
                    AdmissionRule::FirstChunk => chunk_end,
                };
                // SPOTLAB: patch 16 (spec). The pass's positions plus its
                // lookahead slots must fit (AISim `allocate_native_with_slots`;
                // a waiting request never preempts for them).
                let slot_end = cached_tokens + tokens_to_schedule + self.spec_lookahead;
                // SPOTLAB: A4. The admission hits are shared; blocks computed
                // past them that another request already published are
                // duplicates (they need blocks of their own).
                if !self
                    .kv_cache_manager
                    .can_grow_to_cached(request, gate_tokens, cached_tokens)
                    || !self.kv_cache_manager.can_reserve_to(
                        request,
                        slot_end,
                        chunk_end,
                        cached_tokens,
                    )
                {
                    // Nothing runs and nothing is in flight, so no block will
                    // free itself: the KV is held by other waiting requests'
                    // promoted prefixes. Give those up (tier copies stay)
                    // from the back of the queue until this one fits.
                    let need = self
                        .kv_cache_manager
                        .blocks_for_context(gate_tokens)
                        .saturating_sub(request.kv_blocks.len() + request.aux_blocks.len());
                    if self.running.is_empty()
                        && self.pending_transfers.is_empty()
                        && self.release_waiting_kv(selected_idx, need)
                    {
                        continue;
                    }
                    if self.release_handoff_pins_when_stuck() {
                        continue;
                    }
                    break; // Can't fit, stop scheduling new requests
                }

                let mut request = self.waiting.remove(selected_idx).unwrap();
                // A request re-admitted after a tier promotion already holds
                // its landing blocks and recorded its lookup when it parked.
                if request.kv_blocks.is_empty() {
                    self.kv_cache_manager.record_prefix_lookup(&lookup);
                }
                request.num_cached_tokens = cached_tokens;
                match request.lookup.as_mut() {
                    Some(l) => l.lookups += 1,
                    None => {
                        request.lookup = Some(crate::request::LookupRecord {
                            at: current_time,
                            hbm_tokens: cached_tokens,
                            tier_tokens: 0,
                            promote_start: None,
                            promote_land: None,
                            lookups: 1,
                        })
                    }
                }
                request.num_computed_tokens = cached_tokens;
                // SPOTLAB: patch 13. The hit resumes from the checkpoint at
                // its boundary (refreshed before the allocation can recycle
                // it); the chunk then checkpoints the boundaries it crosses.
                self.kv_cache_manager
                    .touch_boundary_state(&request, cached_tokens);
                self.kv_cache_manager
                    .allocate_with_lookahead(
                        &mut request,
                        tokens_to_schedule,
                        self.spec_lookahead,
                        cached_tokens,
                    )
                    .expect("free-block check above guarantees allocation");
                self.kv_cache_manager
                    .publish_boundary_states(&request, cached_tokens, chunk_end);

                decision.batch.push(ScheduledSeq {
                    idx: self.running.len(),
                    num_tokens: tokens_to_schedule,
                });
                token_budget -= tokens_to_schedule;
                self.running.push(request);
                self.set_spec_work(self.running.len() - 1, extra, 0);
            }
        }

        // No prefill could be formed: this step decodes.
        if plan == StepPlan::Auto && alternate && decision.batch.is_empty() {
            self.schedule_running(
                current_time,
                &mut decision,
                &mut token_budget,
                RunningPass::Decode,
            );
        }

        decision
    }

    /// Phase 1 of [`Self::schedule`]: give the running requests `pass`
    /// selects their next positions, preempting under KV pressure.
    fn schedule_running(
        &mut self,
        current_time: f64,
        decision: &mut ScheduleDecision,
        token_budget: &mut u32,
        pass: RunningPass,
    ) {
        let mut idx = 0;
        while idx < self.running.len() && *token_budget > 0 {
            if !pass.takes(&self.running[idx]) {
                idx += 1;
                continue;
            }
            // SPOTLAB: A4 / L2. Hash the request's newly full output blocks.
            Self::extend_output_hashes(
                &self.config,
                &self.kv_cache_manager,
                &mut self.running[idx],
            );
            // SPOTLAB: patch 16 (spec). A migrated request lands straight in
            // `running` (patch 8) flagged `spec_pad` (Amendment A1): its first
            // decode pass is padded to `1 + nextn` positions, no valid draft,
            // when the budget allows it.
            let r = &self.running[idx];
            let landing_pad = self.spec_nextn > 0
                && r.spec_pad
                && !r.is_prefill()
                && Self::known_tokens(r).saturating_sub(r.num_computed_tokens) == 1
                && *token_budget >= 1 + self.spec_nextn;
            let tokens_to_schedule = if landing_pad {
                1 + self.spec_nextn
            } else {
                self.tokens_to_schedule(&self.running[idx], *token_budget)
            };
            // SPOTLAB: patch 16 (spec). Lookahead slots past the pass.
            let blocks_needed = self
                .kv_cache_manager
                .blocks_needed(&self.running[idx], tokens_to_schedule + self.spec_lookahead);

            // A running request outranks the prefixes waiting requests hold
            // from earlier promotions (their tier copies stay): give those
            // up before preempting anything that has computed state.
            if blocks_needed > 0 && self.kv_cache_manager.num_free_blocks() < blocks_needed {
                self.release_waiting_kv(usize::MAX, blocks_needed);
            }
            if blocks_needed > 0 && self.kv_cache_manager.num_free_blocks() < blocks_needed {
                if self.config.enable_preemption_free {
                    // Admission control guarantees every admitted request can
                    // grow to its bound without preemption; reaching here
                    // means that projection was violated. Fall through to
                    // preemption rather than wedge the worker.
                    log::error!(
                        "preemption-free admission violated at t={current_time}: \
                         request {} needs {blocks_needed} blocks, {} free",
                        self.running[idx].request_id,
                        self.kv_cache_manager.num_free_blocks()
                    );
                }
                // Victims are restricted to positions >= idx: earlier
                // positions are already recorded in the decision by index,
                // and removing one would invalidate those indices.
                if let Some(victim) = self.select_preemption_victim(idx) {
                    let mut preempted = self.running.remove(victim);
                    self.preempt_request(&mut preempted);
                    // vLLM puts preempted requests back at the head of the
                    // waiting queue; push_back would starve them behind the
                    // whole arrival backlog.
                    self.waiting.push_front(preempted);
                    decision.num_preempted += 1;
                    // Victim was at >= idx, so recorded indices stay valid.
                    // If we preempted ourselves, running[idx] is now the
                    // next request; either way, re-evaluate at idx.
                    continue;
                }
                // Nothing left to preempt; skip this request this step.
                idx += 1;
                continue;
            }

            // SPOTLAB: A4 / L1. Allocate even with no new block: a private
            // (partial) block that fills this step joins the hashed path.
            let cached = self.running[idx].num_cached_tokens;
            self.kv_cache_manager
                .allocate_with_lookahead(
                    &mut self.running[idx],
                    tokens_to_schedule,
                    self.spec_lookahead,
                    cached,
                )
                .expect("free-block check above guarantees allocation");
            // SPOTLAB: patch 16 (spec). A decode pass verifies its bonus
            // position plus the (possibly trimmed) drafts.
            let drafts = if self.running[idx].is_prefill() {
                0
            } else {
                tokens_to_schedule.saturating_sub(1)
            };
            self.set_spec_work(idx, drafts, if landing_pad { 0 } else { drafts });
            // SPOTLAB: patch 13.
            let before = self.running[idx].num_computed_tokens;
            self.kv_cache_manager.publish_boundary_states(
                &self.running[idx],
                before,
                before + tokens_to_schedule - drafts,
            );

            decision.batch.push(ScheduledSeq {
                idx,
                num_tokens: tokens_to_schedule,
            });
            *token_budget -= tokens_to_schedule;
            idx += 1;
        }
    }

    /// Record that running request `idx` computed `num_tokens` positions in
    /// the pass ending at `time`. Returns the output tokens it generated.
    pub fn record_progress(&mut self, idx: usize, num_tokens: u32, time: f64) -> u32 {
        let request = &mut self.running[idx];
        request.load_overlap_credit = 0.0;
        let produced = request.record_generated_tokens(num_tokens, time);
        // SPOTLAB: vLLM `check_stop` at `max_model_len` (pp.md §9).
        if produced > 0 {
            Self::length_stop(&self.config, request);
        }
        request.last_pass = Some((time, produced));
        request.ran_here = true;
        produced
    }

    /// Hand back a [`ScheduleDecision::batch`] the caller has finished with,
    /// for the next pass to reuse.
    pub fn recycle_batch(&mut self, mut batch: Vec<ScheduledSeq>) {
        batch.clear();
        self.spare_batch = batch;
    }

    /// Remove and return every running request whose prefill is complete and
    /// which still has output to generate. Used by a disaggregated prefill
    /// worker to hand requests to the decode pool. The requests keep their
    /// KV blocks here: the transfer reads them, and the engine releases
    /// them with `release_handed_off` when it drains (as a P worker holds
    /// its blocks until the connector is done with them).
    pub fn take_prefill_complete(&mut self) -> Vec<Request> {
        let mut handed = Vec::new();
        let mut keep = Vec::with_capacity(self.running.len());
        for r in self.running.drain(..) {
            // SPOTLAB: review r5: the same NIXL completion as the pipeline's.
            if !r.is_prefill() && !r.is_finished() && r.pd_sampled() {
                handed.push(r);
            } else {
                keep.push(r);
            }
        }
        self.running = keep;
        handed
    }

}
