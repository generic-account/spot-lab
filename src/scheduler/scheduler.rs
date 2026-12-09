use super::batch_types::{
    BatchEntry, EntryOutcome, EntrySpec, FormOptions, FormedBatch, InflightState, ReqKey,
    RetiredBatch, SpecCommit,
};
use super::policy::SchedulingPolicy;

/// `next_eligible_step` of a request held out of formation for a migration
/// freeze ([`Scheduler::hold_for_freeze`]).
const FREEZE_HOLD: u64 = u64::MAX;
use crate::config::{
    AdmissionRule, AsyncStop, LoadOverlap, PpRunner, PrefetchPolicy, PromoteFill,
    SchedulerConfig, SourcePolicy, StoragePrefetchPolicy,
};
use std::sync::Arc;
use crate::kv_cache::manager::StageStart;
use crate::kv_cache::{KVCacheManager, PrefixCacheLookup};
use crate::request::Request;
use ordered_float::OrderedFloat;
use std::collections::VecDeque;


#[cfg(test)]
#[path = "batch_tests.rs"]
mod batch_tests;

/// What became of a request offered to the staged-read path. Every arm
/// that hands the request back must change some admission input before the
/// caller retries it, or hold it without retrying this pass — retrying on
/// unchanged state livelocks the admission loop.
enum StagePark {
    /// A stage started; the request is parked on `pending_storage`.
    Parked,
    /// Staging does not apply; continue normal admission with the request.
    Proceed(Request),
    /// Capacity-gated (or waiting on an arriving copy): hold the request
    /// in `waiting` and stop admitting until a later pass.
    Blocked(Request),
    /// The stage can never start: abandon the storage prefetch so the next
    /// pass truncates the lookup to the reachable prefix and recomputes.
    Fallback(Request),
}

/// A prefix to pull back into HBM ahead of its announced re-entry.
#[derive(Debug, Clone)]
struct PrefetchPlan {
    /// When to start it.
    fire_at: f64,
    /// The re-entry's block hashes (a prefix of the completed step's), and
    /// their local halves.
    hashes: Vec<u64>,
    local_hashes: Vec<u64>,
    tokens: u32,
    id: String,
}

/// vLLM-v1-style iteration scheduler for one worker: a waiting queue, a
/// running set, and the worker's KV cache manager. Each `schedule` call
/// reaps finished requests, grows the running set (preempting under KV
/// pressure), then admits waiting requests into the leftover token budget.
pub struct Scheduler {
    config: SchedulerConfig,

    /// Waiting queue. Preempted requests re-enter at the front.
    waiting: VecDeque<Request>,

    /// Running requests, in admission order.
    running: Vec<Request>,

    /// Requests holding HBM blocks while their KV cache is being promoted
    /// from a slower tier. They re-enter `waiting` once the transfer
    /// completes. Blocks reserved during the wait are not freed until the
    /// transfer completes.
    pending_transfers: Vec<Request>,

    /// Requests whose external-tier hit is being staged into the next closer
    /// store. They hold store capacity but no HBM.
    pending_storage: Vec<Request>,

    policy: SchedulingPolicy,

    kv_cache_manager: KVCacheManager,

    /// Total preemptions performed so far (running requests evicted under
    /// KV pressure, and waiting requests whose promoted prefix was released
    /// to unblock admission — see `release_waiting_kv`).
    num_preemptions: u64,

    /// Where a tier-held prefix comes from at admission.
    source: SourcePolicy,

    /// Roofline seconds to recompute `tokens` positions of `request`
    /// starting at position `from`, alone on the worker; set by the worker
    /// from its compute engine. Needed by `source = min_time`.
    recompute_seconds: Option<RecomputeFn>,

    /// Whether demoted prefixes are pulled back ahead of their re-entry.
    prefetch: PrefetchPolicy,
    promote_fill: PromoteFill,
    storage_prefetch: StoragePrefetchPolicy,
    load_overlap: LoadOverlap,
    /// Prefetches planned, soonest first.
    prefetch_plans: Vec<PrefetchPlan>,
    /// Prefetches in flight: synthetic requests holding the landing
    /// blocks; on completion their blocks are published and freed
    /// (hittable) instead of scheduled.
    prefetches: Vec<Request>,
    /// Synthetic outlook prefetches still moving through external stores;
    /// like demand stages, these hold no HBM yet.
    pending_prefetch_storage: Vec<Request>,
    next_prefetch_seq: u64,

    /// Requests refused at submission, handed back as completed on the
    /// next pass.
    rejected: Vec<Request>,

    /// Balance-set admission control state: `true` while admission is held
    /// because the running working set is above the high watermark, until it
    /// falls back below the low watermark (hysteresis).
    gated: bool,


    /// Convergence §2(a). Last `ReqKey` interned here (keys start at 1;
    /// `ReqKey(0)` means "not interned on this scheduler").
    next_key: u32,
    /// Async V2: scheduler steps formed so far (vLLM `current_step`).
    step: u64,
    /// Async V2: finished, aborted or handed-off ids not yet carried by a
    /// schedule (vLLM `finished_req_ids`; [`Self::has_requests`] counts them).
    pending_free: bool,
    /// Pipeline depth `P` of the last formation (the async V2 stagger).
    stages: u32,

    /// SPOTLAB: patch 8. Reservation shells of decode migrations inbound
    /// to this worker (id `mig:{req}`): they hold the KV blocks the
    /// migrated request will land in, count toward `max_num_seqs`, the
    /// balance set and preemption-free admission, and are invisible to
    /// `locate`, the prefix cache and preemption. `num_computed_tokens`
    /// is the context the shell is sized for.
    inbound: Vec<Request>,
    /// SPOTLAB: PP package 4 (review). Holds on this decoder's resident
    /// prompt prefix for inbound NIXL hand-offs that skipped it (id: the
    /// request's), from the hand-off's start to the request's admission:
    /// vLLM allocates (and so references) a decode request's blocks,
    /// prefix hits included, before it pulls.
    handoff_pins: std::collections::HashMap<String, Request>,
    /// Review w3 A: hand-offs whose hold gave way to a stuck queue, with
    /// the prefix tokens their transfer skipped. Residency is rechecked at
    /// admission: an eviction after the release (even after landing) must
    /// not let the request skip rows this decoder no longer holds.
    released_handoff_skips: std::collections::HashMap<String, u32>,
    /// SPOTLAB: patch 16 (spec). Speculation depth `nextn` (0 = off) and
    /// the lookahead KV slots every pass reserves past its scheduled
    /// positions (vLLM `num_lookahead_tokens`, AISim `slot_end`).
    spec_nextn: u32,
    spec_lookahead: u32,
    /// SPOTLAB: vLLM 0.32 `schedule()`. This step's cap on a prefill chunk:
    /// `long_prefill_token_threshold` when positive and more than one
    /// request is running or waiting, else unbounded (u32::MAX). Set once
    /// per step from [`Self::long_prefill_cap`].
    prefill_cap: u32,
}

/// Which running requests a running pass of [`Scheduler::form_batch`]
/// serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunningRows {
    /// Every running request (mixed prefill and decode batches).
    All,
    /// Only requests still computing their prompt.
    Prefill,
    /// Only requests past their prompt.
    Decode,
}

impl RunningRows {
    fn takes(self, request: &Request) -> bool {
        match self {
            RunningRows::All => true,
            RunningRows::Prefill => request.is_prefill(),
            RunningRows::Decode => !request.is_prefill(),
        }
    }
}

/// `(request, from, tokens) -> seconds`.
pub type RecomputeFn = Box<dyn Fn(&Request, u32, u32) -> f64 + Send + Sync>;

/// What kind of step [`Scheduler::schedule_step`] forms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepPlan {
    /// Decide by the scheduler's own batching rules.
    Auto,
    /// Prefill only: running chunked prompts, plus admissions if `admit`.
    Prefill { admit: bool },
    /// Decode only.
    Decode,
}


impl Scheduler {
    pub fn new(config: SchedulerConfig, kv_cache_manager: KVCacheManager) -> Self {
        Self {
            policy: config.policy,
            config,
            waiting: VecDeque::new(),
            running: Vec::new(),
            pending_transfers: Vec::new(),
            pending_storage: Vec::new(),
            kv_cache_manager,
            num_preemptions: 0,
            source: SourcePolicy::Promote {},
            recompute_seconds: None,
            prefetch: PrefetchPolicy::None {},
            promote_fill: PromoteFill::Direct,
            storage_prefetch: StoragePrefetchPolicy::WaitComplete {},
            load_overlap: LoadOverlap::None,
            prefetch_plans: Vec::new(),
            prefetches: Vec::new(),
            pending_prefetch_storage: Vec::new(),
            next_prefetch_seq: 0,
            rejected: Vec::new(),
            gated: false,
            inbound: Vec::new(),
            handoff_pins: std::collections::HashMap::new(),
            released_handoff_skips: std::collections::HashMap::new(),
            spec_nextn: 0,
            spec_lookahead: 0,
            prefill_cap: u32::MAX,
            next_key: 0,
            step: 0,
            pending_free: false,
            stages: 1,
        }
    }

    /// SPOTLAB: patch 16 (spec). Speculate `nextn` drafts per decode pass
    /// (0 = off), reserving `lookahead` KV slots past every pass.
    pub fn set_speculation(&mut self, nextn: u32, lookahead: u32) {
        self.spec_nextn = nextn;
        self.spec_lookahead = if nextn > 0 { lookahead } else { 0 };
    }

    /// Set the prefetch policy.
    pub fn with_prefetch(mut self, prefetch: PrefetchPolicy) -> Self {
        self.prefetch = prefetch;
        self
    }

    /// Configure HiCache-style staged reads and final-leg overlap.
    pub fn with_hicache(
        mut self,
        promote_fill: PromoteFill,
        storage_prefetch: StoragePrefetchPolicy,
        load_overlap: LoadOverlap,
    ) -> Self {
        self.promote_fill = promote_fill;
        self.storage_prefetch = storage_prefetch;
        self.load_overlap = load_overlap;
        self
    }

    /// A session step completed with an outlook: under `prefetch =
    /// outlook`, plan to pull its shared prefix back into HBM so it lands
    /// `lead` seconds before the re-entry, assuming the fetch path's
    /// current fair share. A plan whose start is already past is dropped
    /// (the prefix is either still in HBM or promotes on arrival).
    fn plan_prefetch(&mut self, req: &Request, now: f64) {
        let PrefetchPolicy::Outlook { lead } = self.prefetch else {
            return;
        };
        let Some(outlook) = req.outlook_at(now) else {
            return;
        };
        let block_size = self.config.block_size.max(1);
        let blocks = (outlook.shared_tokens / block_size) as usize;
        if blocks == 0 || blocks > req.prompt_block_hashes.len() {
            return;
        }
        let tokens = blocks as u32 * block_size;
        let transfer = self.kv_cache_manager.estimate_promotion_of(tokens);
        if !transfer.is_finite() {
            return;
        }
        let fire_at = outlook.next_arrival - lead - transfer;
        if fire_at <= now {
            return;
        }
        let id = format!("pf:{}:{}", req.request_id, self.next_prefetch_seq);
        self.next_prefetch_seq += 1;
        let plan = PrefetchPlan {
            fire_at,
            hashes: req.prompt_block_hashes[..blocks].to_vec(),
            local_hashes: (0..blocks).map(|i| req.local_block_hash(i)).collect(),
            tokens,
            id,
        };
        let at = self
            .prefetch_plans
            .partition_point(|p| p.fire_at <= plan.fire_at);
        self.prefetch_plans.insert(at, plan);
    }

    /// Start every prefetch plan that is due: whatever of its prefix a
    /// tier holds is promoted under a synthetic leader; a prefix still in
    /// HBM, already in flight, or gone from every tier needs nothing. A
    /// plan that can't reserve its landing blocks is dropped.
    fn fire_due_prefetches(&mut self, now: f64) {
        while self
            .prefetch_plans
            .first()
            .is_some_and(|p| p.fire_at <= now)
        {
            let plan = self.prefetch_plans.remove(0);
            // One token past the planned range so every planned block is
            // a usable prefix block (the last prompt block is never cached).
            let mut probe = Request::new(plan.id.clone(), 0, now, plan.tokens + 1, 1);
            probe.prompt_block_hashes = plan.hashes.clone();
            probe.prompt_local_block_hashes = plan.local_hashes.clone();
            let lookup = self.kv_cache_manager.peek_prefix_cache(&probe);
            if !lookup.needs_promotion() {
                continue;
            }
            let promoted: u32 = lookup.promote_tokens_per_tier.iter().sum();
            if self.start_prefetch_leg(probe, lookup, now) {
                self.kv_cache_manager.record_prefetch(promoted);
            }
        }
    }

    /// Start the next leg of a synthetic outlook prefetch. External sources
    /// stage without HBM; the first source that no longer needs staging
    /// reserves the final landing blocks and loads into HBM.
    fn start_prefetch_leg(
        &mut self,
        mut probe: Request,
        lookup: PrefixCacheLookup,
        now: f64,
    ) -> bool {
        let cached = lookup
            .total_cached_tokens
            .min(probe.num_prompt_tokens.saturating_sub(1));
        if self.kv_cache_manager.needs_staging(&lookup) {
            // A synthetic prefetch is best-effort: any denial just drops it.
            if self
                .kv_cache_manager
                .start_staging(probe.request_id.clone(), &lookup, now)
                != StageStart::Started
            {
                return false;
            }
            probe.num_cached_tokens = cached;
            self.pending_prefetch_storage.push(probe);
            return true;
        }
        let blocks_needed = self.kv_cache_manager.blocks_for_context(cached);
        if self.kv_cache_manager.num_free_blocks() < blocks_needed
            || self
                .kv_cache_manager
                .reserve_blocks_for_transfer(&mut probe, cached)
                .is_none()
        {
            return false;
        }
        probe.num_cached_tokens = cached;
        self.kv_cache_manager.start_transfer(
            probe.request_id.clone(),
            &lookup,
            &probe.prompt_block_hashes,
            now,
        );
        self.prefetches.push(probe);
        true
    }

    /// When the next prefetch plan is due, if any.
    pub fn next_prefetch_at(&self) -> Option<f64> {
        let planned = self.prefetch_plans.first().map(|p| p.fire_at);
        let deadline = self
            .pending_storage
            .iter()
            .filter_map(|r| r.ready_at)
            .min_by(f64::total_cmp);
        match (planned, deadline) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        }
    }

    /// Whether calling [`Scheduler::schedule`] can change scheduler-local
    /// state at `now`. Transfer completions live on the shared memory graph,
    /// so a caller using this to skip an idle DP-attention rank must check
    /// that worker's completion queue separately.
    pub(crate) fn has_local_work_for_schedule(&self, now: f64) -> bool {
        !self.running.is_empty()
            || !self.waiting.is_empty()
            || !self.pending_transfers.is_empty()
            || !self.pending_storage.is_empty()
            || !self.rejected.is_empty()
            || self.next_prefetch_at().is_some_and(|at| at <= now)
    }

    /// Set where a tier-held prefix comes from at admission. `min_time`
    /// needs `recompute_seconds` (the worker's roofline for a prefill
    /// chunk); without it every prefix promotes.
    pub fn with_source(
        mut self,
        source: SourcePolicy,
        recompute_seconds: Option<RecomputeFn>,
    ) -> Self {
        self.source = source;
        self.recompute_seconds = recompute_seconds;
        self
    }

    /// Fetch or recompute the tier-held part of `lookup` for `request`:
    /// under `min_time`, recompute when the roofline prefill of those
    /// tokens (from position `resident`, the HBM + in-flight prefix)
    /// beats the promotion at the fetch path's current fair share.
    fn recompute_instead(
        &self,
        request: &Request,
        lookup: &PrefixCacheLookup,
        resident: u32,
    ) -> bool {
        let SourcePolicy::MinTime {} = self.source else {
            return false;
        };
        let Some(est) = &self.recompute_seconds else {
            return false;
        };
        let promote_tokens: u32 = lookup.promote_tokens_per_tier.iter().sum();
        if promote_tokens == 0 {
            return false;
        }
        let fetch = self.kv_cache_manager.estimate_fetch(lookup);
        let recompute = est(request, resident, promote_tokens);
        recompute <= fetch
    }

    /// Forecast the usable prefix and additional fetch time for routing.
    /// A prefix in flight is not credited before it lands because the
    /// promotion can finish after this candidate's prefill would start.
    pub(crate) fn prefill_routing_prefix(&self, request: &Request) -> (u32, f64) {
        let lookup = self.kv_cache_manager.peek_prefix_cache(request);
        if lookup.needs_promotion()
            && !lookup.needs_join()
            && !self.recompute_instead(request, &lookup, lookup.hbm_tokens)
        {
            let fetch = self.kv_cache_manager.estimate_fetch(&lookup);
            if fetch.is_finite() {
                return (self.usable_cached_tokens(request, lookup.total_cached_tokens), fetch);
            }
        }
        (self.usable_cached_tokens(request, lookup.hbm_tokens), 0.0)
    }

    fn park_on_storage_stage(
        &mut self,
        mut request: Request,
        lookup: &PrefixCacheLookup,
        cached_tokens: u32,
        current_time: f64,
    ) -> StagePark {
        if !self.promote_fill.stages() || !self.kv_cache_manager.needs_staging(lookup) {
            return StagePark::Proceed(request);
        }
        match self
            .kv_cache_manager
            .start_staging(request.request_id.clone(), lookup, current_time)
        {
            StageStart::Started => {}
            // Nothing can move until a stage completion or consumption
            // frees pinned room (or lands the arriving copy). Both re-run
            // a schedule pass, which retries the request.
            StageStart::Blocked | StageStart::AlreadyStaged => {
                return StagePark::Blocked(request);
            }
            StageStart::Impossible => return StagePark::Fallback(request),
        }
        request.num_cached_tokens = cached_tokens;
        if let StoragePrefetchPolicy::Timeout { seconds } = self.storage_prefetch {
            request.ready_at.get_or_insert(current_time + seconds);
        } else {
            request.ready_at = None;
        }
        self.pending_storage.push(request);
        StagePark::Parked
    }

    /// Promote any pending KV-transfer requests whose transfer has finished
    /// back to the waiting queue so they can be scheduled normally. On
    /// promotion the request's computed-token count is bumped to the cached
    /// prefix length, mirroring vLLM's behaviour (in v1's scheduler.py:653,
    /// resumed-from-remote-KVs requests have num_computed_tokens > 0).
    ///
    /// Also advances the bandwidth-shared transfer simulation: in-flight
    /// transfers split each tier's bandwidth equally, so adding more in-flight
    /// promotions slows everyone down.
    fn promote_finished_transfers(&mut self, current_time: f64) {
        // A timeout applies to the whole staged load, not separately to each
        // storage leg. Cancel expired flows before advancing the shared graph
        // so a completion observed after its deadline cannot become usable.
        let expired: Vec<String> = self
            .pending_storage
            .iter()
            .filter(|req| {
                req.ready_at
                    .is_some_and(|deadline| deadline <= current_time)
            })
            .map(|req| req.request_id.clone())
            .collect();
        for request_id in expired {
            self.kv_cache_manager.cancel_staging(&request_id);
        }
        let completed = self.kv_cache_manager.advance_transfers(current_time);
        let mut still_pending = Vec::with_capacity(self.pending_transfers.len());
        for mut req in self.pending_transfers.drain(..) {
            if let Some(landed_blocks) = completed
                .as_ref()
                .and_then(|completed| completed.hbm.get(&req.request_id))
                .copied()
            {
                // Publish the now-resident blocks to the HBM prefix cache so
                // subsequent same-prefix requests get a clean HBM hit.
                let cached_blocks = self
                    .kv_cache_manager
                    .content_blocks_for_tokens(req.num_cached_tokens)
                    .min(landed_blocks as usize);
                let cached_blocks = self
                    .kv_cache_manager
                    .publish_transferred_blocks(&mut req, cached_blocks);
                req.num_cached_tokens =
                    (cached_blocks as u32).saturating_mul(self.kv_cache_manager.block_size());
                if self.load_overlap == LoadOverlap::Layerwise && self.promote_fill.stages() {
                    req.load_overlap_credit = req
                        .load_started_at
                        .map_or(0.0, |started| (current_time - started).max(0.0));
                }
                req.load_started_at = None;
                if let Some(l) = req.lookup.as_mut() {
                    if l.promote_land.is_none() {
                        l.promote_land = Some(current_time);
                    }
                }
                req.ready_at = None;
                req.num_computed_tokens = req.num_cached_tokens;
                // Its prefix is hot and its landing blocks are held: admit
                // it ahead of the queue rather than let it hold KV behind
                // requests that cannot fit (vLLM schedules a request whose
                // remote KV landed on the next pass).
                self.waiting.push_front(req);
            } else {
                // Its `ready_at` (the estimate made when it parked) is
                // refreshed only when the worker would otherwise idle — see
                // `earliest_pending_ready`.
                still_pending.push(req);
            }
        }
        self.pending_transfers = still_pending;

        let mut still_staging = Vec::with_capacity(self.pending_storage.len());
        for mut req in self.pending_storage.drain(..) {
            let staged = completed
                .as_ref()
                .is_some_and(|completed| completed.staged.contains(&req.request_id));
            let timed_out = matches!(self.storage_prefetch, StoragePrefetchPolicy::Timeout { .. })
                && req
                    .ready_at
                    .is_some_and(|deadline| deadline <= current_time);
            if timed_out {
                req.storage_prefetch_abandoned = true;
                req.ready_at = None;
                req.num_cached_tokens = 0;
                self.waiting.push_front(req);
            } else if staged {
                self.kv_cache_manager.accept_staging(&req.request_id);
                req.num_cached_tokens = 0;
                self.waiting.push_front(req);
            } else {
                still_staging.push(req);
            }
        }
        self.pending_storage = still_staging;

        // Outlook prefetches use the same staged path, but never become
        // runnable requests: after each store leg, start the next one or the
        // final HBM load.
        let pending_prefetch_storage = std::mem::take(&mut self.pending_prefetch_storage);
        for probe in pending_prefetch_storage {
            let staged = completed
                .as_ref()
                .is_some_and(|completed| completed.staged.contains(&probe.request_id));
            if !staged {
                self.pending_prefetch_storage.push(probe);
                continue;
            }
            self.kv_cache_manager.accept_staging(&probe.request_id);
            let lookup = self.kv_cache_manager.peek_prefix_cache(&probe);
            if !lookup.needs_promotion() {
                self.kv_cache_manager.cancel_staging(&probe.request_id);
                continue;
            }
            let request_id = probe.request_id.clone();
            if !self.start_prefetch_leg(probe, lookup, current_time) {
                self.kv_cache_manager.cancel_staging(&request_id);
            }
        }

        // Landed prefetches: publish and free (hittable, keeping their
        // outlook order); the rest wait on.
        let mut still_flying = Vec::with_capacity(self.prefetches.len());
        for mut req in self.prefetches.drain(..) {
            if let Some(landed_blocks) = completed
                .as_ref()
                .and_then(|completed| completed.hbm.get(&req.request_id))
                .copied()
            {
                let cached_blocks = self
                    .kv_cache_manager
                    .content_blocks_for_tokens(req.num_cached_tokens)
                    .min(landed_blocks as usize);
                req.num_cached_tokens =
                    (cached_blocks as u32).saturating_mul(self.kv_cache_manager.block_size());
                self.kv_cache_manager
                    .publish_transferred_blocks(&mut req, cached_blocks);
                self.kv_cache_manager.free_request(&mut req);
            } else {
                still_flying.push(req);
            }
        }
        self.prefetches = still_flying;
    }

    /// Reap requests that finished the previous pass, without admitting or
    /// running any work. PP uses this at the completion side of its fence.
    pub(crate) fn reap_finished(&mut self, now: f64, completed: &mut Vec<Request>) {
        let mut idx = 0;
        while idx < self.running.len() {
            if self.running[idx].is_finished() {
                let mut req = self.running.remove(idx);
                // Publish a session's re-entry to the cache before freeing
                // its blocks, so the outlook policies see the marks.
                let outlook = req.outlook_at(now);
                self.kv_cache_manager.set_request_outlook(&mut req, outlook);
                self.plan_prefetch(&req, now);
                self.kv_cache_manager.free_request(&mut req);
                completed.push(req);
            } else {
                idx += 1;
            }
        }
    }

    // ---- Convergence §2(a): one batch path at every pipeline depth ----
    //
    // `form_batch` → (caller prices) → `submit_batch` → … → `retire_batch`,
    // with up to `Q` submitted batches in flight (vLLM V1
    // `step_with_batch_queue`: `Q = 1` sync P = 1, `Q = 2` async P = 1,
    // `Q = P` sync PP, `Q = P + 1` async V2). Decisions fixed by the lead:
    //
    // * Commit at retirement: `form_batch` leaves `num_computed_tokens`
    //   alone, `submit_batch` advances the scheduled frontier and the
    //   in-flight counters, `retire_batch` commits outputs, first-token
    //   time, the length stop, prefill completion and async output-arrival
    //   caching, and reaps.
    // * One admission path. Its in-flight rules (skip a request whose
    //   scheduled frontier reached its known tokens + placeholders, stale
    //   epochs, async placeholders/stagger, skip waiting requests with
    //   stale output in flight) are no-ops when nothing is in flight, so at
    //   sync P = 1 (Q = 1) a formation equals the legacy `schedule_step`.
    // * Row lengths: a pipelined or async formation (`P > 1` or async V2)
    //   schedules every known token past the frontier (vLLM
    //   `num_tokens_with_spec + placeholders − num_computed`), capping every
    //   row at the long-prefill threshold and the batch at
    //   `max_num_scheduled_tokens`; sync P = 1 keeps the legacy pass rule
    //   (prefill to `prefill_len`, then `1 + draft` decode rows). They
    //   differ only for a request carrying outputs without a resume flag (a
    //   resubmission after a lost worker), which the pass path prefills one
    //   row short and then decodes. Kept for P = 1 golden stability.

    /// Whether this scheduler runs the async V2 runner: configured PP
    /// `pipeline.runner = "async_v2"` (any P), or single-stage
    /// `async_scheduling = true` (resolved by `SchedulerConfig::runner`).
    pub(crate) fn is_async_v2(&self) -> bool {
        self.config.runner() == PpRunner::AsyncV2
    }

    /// Give `r` a fresh attempt identity on this scheduler (a new `ReqKey`,
    /// nothing in flight) and refresh its shared id.
    fn intern(&mut self, r: &mut Request) {
        self.next_key += 1;
        r.inflight = InflightState {
            key: ReqKey(self.next_key),
            ..InflightState::default()
        };
        if *r.rid != *r.request_id {
            r.rid = Arc::from(r.request_id.as_str());
        }
    }

    /// Requests that reached a queue without [`Self::add_request_at`] or
    /// [`Self::readmit_running`] (tests, legacy paths) are interned lazily.
    fn ensure_interned(&mut self, idx: usize) {
        if self.running[idx].inflight.key.0 == 0 {
            let mut r = std::mem::replace(
                &mut self.running[idx],
                Request::new(String::new(), 0, 0.0, 0, 1),
            );
            self.intern(&mut r);
            self.running[idx] = r;
        }
    }

    /// Positions `r` (scheduled frontier `computed`) may compute in this
    /// formation, for a running row (see the row-length note above).
    fn row_tokens(&self, r: &Request, computed: u32, budget: u32, pipelined: bool, asynch: bool) -> u32 {
        let ph = u32::from(r.inflight.placeholders);
        if pipelined {
            if r.is_finished() {
                return 0;
            }
            let n = (Self::known_tokens(r) + ph).saturating_sub(computed);
            // Async V2 clips at `max_model_len − 1` (vLLM scheduler.py:714-721).
            let n = match self.config.max_model_len {
                Some(m) if asynch => n.min(m.saturating_sub(computed + 1)),
                _ => n,
            };
            return n.min(budget).min(self.prefill_cap);
        }
        // In-flight rule (sync scheduling): a request waits for the token
        // its in-flight entry samples. Never true at Q = 1.
        if r.inflight.entries > 0 && computed >= Self::known_tokens(r) + ph {
            return 0;
        }
        self.tokens_to_schedule_from(r, computed, budget)
    }

    /// Async V2 running-pass skips (vLLM `scheduler.py:660-684`): the length
    /// skip once the in-flight decode yields the cap's last token (either
    /// stop mode), and the decode stagger.
    fn async_skip(&self, r: &Request, step: u64) -> bool {
        let ph = u64::from(r.inflight.placeholders);
        if ph > 0
            && (u64::from(r.num_computed_tokens) + 2).saturating_sub(ph)
                >= u64::from(r.num_prompt_tokens).saturating_add(self.async_cap(r))
        {
            return true;
        }
        step < r.inflight.next_eligible_step
    }

    /// The batch entry for `r`'s `tokens` positions from its scheduled
    /// frontier.
    fn make_entry(&self, r: &Request, tokens: u32, spec: EntrySpec, asynch: bool) -> BatchEntry {
        let prefill = r.is_prefill();
        let ph = u32::from(r.inflight.placeholders);
        let samples = r.num_computed_tokens + tokens - spec.extra >= Self::known_tokens(r) + ph;
        // A8 need-sampled mask (vLLM pp_utils.py:38-52): a final prefill row
        // whose one token reaches the length cap is not read back. A NIXL
        // prefill call's sampling row is its last known token, whose one
        // token is its cap's last.
        let last_row = match r.pd_base {
            Some(_) => Self::known_tokens(r),
            None => r.prefill_len(),
        };
        let needed = samples
            && !(asynch
                && (prefill || r.pd_base.is_some())
                && u64::from(last_row) + 1
                    >= u64::from(r.num_prompt_tokens).saturating_add(self.async_cap(r)));
        BatchEntry {
            rank: 0,
            key: r.inflight.key,
            request_id: Arc::clone(&r.rid),
            attempt: r.submission_attempt,
            start: r.num_computed_tokens,
            tokens,
            prefill,
            samples,
            needed,
            epoch: r.inflight.preempt_epoch,
            spec,
        }
    }

    /// The waiting request to admit next: the policy's pick, skipping
    /// preempted requests whose stale output is still in flight (pp.md §3.3
    /// A3). With such a request queued, FCFS/priority take the first
    /// drained one in queue order; other policies wait for the drain.
    fn next_waiting(&self) -> Option<usize> {
        if self.waiting.is_empty() {
            return None;
        }
        if !self.waiting.iter().any(|r| r.inflight.entries > 0) {
            return Some(self.select_next_waiting_request());
        }
        let first = self.waiting.iter().position(|r| r.inflight.entries == 0)?;
        match self.policy {
            SchedulingPolicy::FCFS | SchedulingPolicy::Priority => Some(first),
            _ => None,
        }
    }

    /// Whether `request`, admitted from `waiting` with `computed` positions
    /// resident after cache hits, is padded to `1 + nextn` positions with no
    /// valid draft (vLLM 0.32 / AISim `plan_mtp_work`; SPOTLAB patch 16).
    fn spec_pads_in(&self, request: &Request, computed: u32, formed: &FormedBatch, running_scheduled: bool) -> bool {
        self.spec_nextn > 0
            && Self::known_tokens(request).saturating_sub(computed) == 1
            && (computed > 0 || running_scheduled)
            && !formed.entries.iter().any(|(idx, _)| {
                let r = &self.running[*idx];
                r.num_computed_tokens < r.num_prompt_tokens
            })
    }

    /// Collect landed tier/storage promotions, run preemption and
    /// admission, allocate KV blocks and publish boundary states for the
    /// next batch. Leaves `num_computed_tokens` unchanged so the caller can
    /// price the batch from the requests as they stand; then
    /// [`Self::submit_batch`].
    ///
    /// `FormedBatch::rejected` carries the prompts refused at submission
    /// and (defensively) any finished request not reaped at retirement
    /// (normally none): both complete now.
    pub(crate) fn form_batch(&mut self, current_time: f64, opts: FormOptions) -> FormedBatch {
        let mut out = FormedBatch::default();
        self.form_batch_into(current_time, opts, &mut out);
        out
    }

    /// [`Self::form_batch`] into `out` (cleared first), reusing its buffers.
    pub(crate) fn form_batch_into(&mut self, current_time: f64, opts: FormOptions, out: &mut FormedBatch) {
        out.entries.clear();
        out.rejected.clear();
        out.preempted = 0;
        out.step = 0;
        let stages = opts.stages.max(1);
        self.stages = stages;
        let asynch = opts.async_v2;
        let pipelined = stages > 1 || asynch;
        // The pass path collects landed promotions every pass; a pipeline
        // (no tiers at P > 1) only when it has tier work.
        if !pipelined
            || !self.pending_transfers.is_empty()
            || !self.pending_storage.is_empty()
            || !self.prefetches.is_empty()
        {
            self.promote_finished_transfers(current_time);
        }
        // SPOTLAB: patch 13. Boundary state checkpoints published by the
        // previous step become visible to this step's lookups.
        self.kv_cache_manager.begin_step();
        out.rejected.append(&mut self.rejected);
        self.reap_finished(current_time, &mut out.rejected);
        if asynch {
            // Every formation is one scheduler step (A8); it carries the
            // finished/aborted ids (cleanup step).
            self.step += 1;
            out.step = self.step;
            self.pending_free = false;
        }
        let batched = self.config.max_num_batched_tokens;
        let mut token_budget = if pipelined {
            self.config
                .pipeline
                .max_num_scheduled_tokens
                .unwrap_or(batched)
                .min(batched)
        } else {
            batched
        };
        // SPOTLAB: vLLM 0.32 applies the long-prefill threshold only when
        // there is someone to starve (legacy gate L3).
        self.prefill_cap = if self.config.enable_chunked_prefill {
            self.long_prefill_cap()
        } else {
            u32::MAX
        };
        // Prefetches due now start before admission competes for the free
        // blocks they land in.
        self.fire_due_prefetches(current_time);

        // Running requests first. Without mixed batches (SGLang) this pass
        // forms a prefill step: the running chunked prompts now, admissions
        // below; decodes wait.
        let alternate = !self.config.mix_prefill_with_decode;
        let rows = match opts.plan {
            StepPlan::Auto if alternate => RunningRows::Prefill,
            StepPlan::Auto => RunningRows::All,
            StepPlan::Prefill { .. } => RunningRows::Prefill,
            StepPlan::Decode => RunningRows::Decode,
        };
        self.form_running(current_time, out, &mut token_budget, rows, pipelined, asynch);
        let running_scheduled = !out.entries.is_empty();
        let admit = match opts.plan {
            StepPlan::Auto => true,
            StepPlan::Prefill { admit } => admit,
            StepPlan::Decode => false,
        };

        // HiCache best-effort storage prefetching runs only while the
        // request is genuinely queued (see the legacy pass path).
        if out.preempted == 0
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

        // Balance-set hysteresis, once per pass before admission.
        if let Some(bs) = self.config.balance_set {
            let cap = self.kv_cache_manager.total_blocks() as f64;
            let committed = self.committed_working_set_blocks() as f64;
            if self.gated && committed < bs.low_or_high() * cap {
                self.gated = false;
            } else if !self.gated && committed >= bs.high * cap {
                self.gated = true;
            }
        }

        // Admit waiting requests, unless something was preempted (KV is
        // full: an admission would just be preempted again).
        if admit && out.preempted == 0 {
            self.form_admissions(current_time, out, &mut token_budget, running_scheduled, pipelined, asynch);
        }

        // No prefill could be formed: this step decodes.
        if opts.plan == StepPlan::Auto && alternate && out.entries.is_empty() {
            self.form_running(current_time, out, &mut token_budget, RunningRows::Decode, pipelined, asynch);
        }
    }

    /// The running rows of [`Self::form_batch`]: give the running requests
    /// `rows` selects their next positions, preempting under KV pressure.
    fn form_running(
        &mut self,
        current_time: f64,
        out: &mut FormedBatch,
        token_budget: &mut u32,
        rows: RunningRows,
        pipelined: bool,
        asynch: bool,
    ) {
        let mut idx = 0;
        while idx < self.running.len() && *token_budget > 0 {
            if !rows.takes(&self.running[idx]) {
                idx += 1;
                continue;
            }
            // SPOTLAB: A4 / L2. Hash the request's newly full output blocks.
            Self::extend_output_hashes(&self.config, &self.kv_cache_manager, &mut self.running[idx]);
            if asynch && self.async_skip(&self.running[idx], out.step) {
                idx += 1;
                continue;
            }
            // SPOTLAB: patch 16 (spec). A migrated request lands straight in
            // `running` flagged `spec_pad`: its first decode pass is padded
            // to `1 + nextn` positions, no valid draft, when the budget
            // allows it.
            let r = &self.running[idx];
            let landing_pad = !pipelined
                && self.spec_nextn > 0
                && r.spec_pad
                && !r.is_prefill()
                && Self::known_tokens(r).saturating_sub(r.num_computed_tokens) == 1
                && *token_budget >= 1 + self.spec_nextn;
            let tokens = if landing_pad {
                1 + self.spec_nextn
            } else {
                self.row_tokens(r, r.num_computed_tokens, *token_budget, pipelined, asynch)
            };
            if tokens == 0 {
                idx += 1;
                continue;
            }
            // SPOTLAB: patch 16 (spec). Lookahead slots past the pass.
            let blocks_needed = self
                .kv_cache_manager
                .blocks_needed(&self.running[idx], tokens + self.spec_lookahead);
            // A running request outranks the prefixes waiting requests hold
            // from earlier promotions: give those up before preempting.
            if blocks_needed > 0 && self.kv_cache_manager.num_free_blocks() < blocks_needed {
                self.release_waiting_kv(usize::MAX, blocks_needed);
            }
            if blocks_needed > 0 && self.kv_cache_manager.num_free_blocks() < blocks_needed {
                if self.config.enable_preemption_free {
                    log::error!(
                        "preemption-free admission violated at t={current_time}: \
                         request {} needs {blocks_needed} blocks, {} free",
                        self.running[idx].request_id,
                        self.kv_cache_manager.num_free_blocks()
                    );
                }
                // Victims are at positions >= idx (earlier ones are in the
                // batch by index). pp.md §3.3 A3: a victim with entries in
                // flight is preempted anyway; its outputs come back stale
                // (`Request::preempt` moves its epoch on).
                if let Some(victim) = self.select_preemption_victim(idx) {
                    let mut preempted = self.running.remove(victim);
                    self.preempt_request(&mut preempted);
                    // vLLM puts preempted requests back at the head of the
                    // waiting queue.
                    self.waiting.push_front(preempted);
                    out.preempted += 1;
                    // Re-evaluate at idx (the next request if this one was
                    // the victim).
                    continue;
                }
                idx += 1;
                continue;
            }
            self.ensure_interned(idx);
            // SPOTLAB: A4 / L1. Allocate even with no new block: a private
            // (partial) block that fills this step joins the hashed path.
            let cached = self.running[idx].num_cached_tokens;
            self.kv_cache_manager
                .allocate_with_lookahead(&mut self.running[idx], tokens, self.spec_lookahead, cached)
                .expect("free-block check above guarantees allocation");
            // SPOTLAB: patch 16 (spec). A decode pass verifies its bonus
            // position plus the (possibly trimmed) drafts.
            let r = &mut self.running[idx];
            let drafts = if pipelined || r.is_prefill() { 0 } else { tokens - 1 };
            r.spec_pad = false;
            let spec = EntrySpec {
                extra: drafts,
                valid_drafts: if landing_pad { 0 } else { drafts },
                round_commits: r.pending_round_commits,
            };
            let r = &self.running[idx];
            let before = r.num_computed_tokens;
            // SPOTLAB: patch 13.
            self.kv_cache_manager
                .publish_boundary_states(r, before, before + tokens - drafts);
            out.entries.push((idx, self.make_entry(r, tokens, spec, asynch)));
            *token_budget -= tokens;
            idx += 1;
        }
    }

    /// The admission rows of [`Self::form_batch`].
    fn form_admissions(
        &mut self,
        current_time: f64,
        out: &mut FormedBatch,
        token_budget: &mut u32,
        running_scheduled: bool,
        pipelined: bool,
        asynch: bool,
    ) {
        while *token_budget > 0 {
            if self.seqs_held() >= self.config.max_num_seqs as usize {
                break;
            }
            let Some(selected_idx) = self.next_waiting() else {
                break;
            };
            // Balance set: hold the queue while gated, and never let an
            // admission push the running working set past the high watermark
            // (one request always runs).
            if let Some(bs) = self.config.balance_set {
                if self.gated {
                    break;
                }
                let cap = self.kv_cache_manager.total_blocks() as f64;
                let committed = self.committed_working_set_blocks();
                let need = self
                    .kv_cache_manager
                    .blocks_for_context(self.waiting[selected_idx].num_prompt_tokens);
                if committed > 0 && committed + need > (bs.high * cap) as usize {
                    self.gated = true;
                    break;
                }
            }
            // SPOTLAB: A4 / L2. A resumed request's full output blocks.
            Self::extend_output_hashes(&self.config, &self.kv_cache_manager, &mut self.waiting[selected_idx]);
            self.recheck_released_handoff_skip(selected_idx);
            let request = &self.waiting[selected_idx];

            if self.config.enable_preemption_free && !self.can_admit_without_preemption(request) {
                break; // Can't admit without risking future preemption need
            }

            // KV for the first `num_computed_tokens` positions arrived from
            // outside this worker (a disaggregated hand-off): resident,
            // needing blocks but no compute.
            if request.num_computed_tokens > 0 && request.kv_blocks.is_empty() {
                // SPOTLAB: patch 16 (spec). A delivered request with one
                // known token left is padded to `1 + nextn` positions.
                let computed = request.num_computed_tokens;
                let pad = !pipelined && self.spec_pads_in(request, computed, out, running_scheduled);
                if pad && *token_budget < 1 + self.spec_nextn {
                    break;
                }
                let tokens = if pad {
                    1 + self.spec_nextn
                } else {
                    self.row_tokens(request, computed, *token_budget, pipelined, asynch)
                };
                if tokens == 0 {
                    break;
                }
                let extra = if pad { self.spec_nextn } else { 0 };
                if !self.kv_cache_manager.can_reserve_to(
                    request,
                    computed + tokens + self.spec_lookahead,
                    computed + tokens,
                    computed,
                ) {
                    if self.release_handoff_pins_when_stuck() {
                        continue;
                    }
                    break;
                }
                let mut request = self.waiting.remove(selected_idx).unwrap();
                // Blocks for the transferred context plus this step; prompt
                // blocks held here are shared by reference.
                self.kv_cache_manager
                    .allocate_with_lookahead(&mut request, tokens, self.spec_lookahead, computed)
                    .expect("free-block check above guarantees allocation");
                // SPOTLAB: PP package 4 (review). The hand-off's hold goes.
                self.release_handoff_pin(&request.request_id);
                // SPOTLAB: patch 13.
                self.kv_cache_manager
                    .publish_boundary_states(&request, computed, computed + tokens - extra);
                self.push_admitted(out, request, tokens, extra, asynch);
                *token_budget -= tokens;
                continue;
            }

            let mut lookup = self.kv_cache_manager.peek_prefix_cache(request);
            if request.storage_prefetch_abandoned {
                self.kv_cache_manager.discard_unstaged_sources(&mut lookup);
            }
            // Fetch or recompute the tier-held part.
            let resident = lookup.hbm_tokens + lookup.in_flight_tokens;
            if self.recompute_instead(request, &lookup, resident) {
                let recomputed: u32 = lookup.promote_tokens_per_tier.iter().sum();
                self.kv_cache_manager.record_recompute(recomputed);
                lookup.total_cached_tokens = resident;
                lookup.promote_tokens_per_tier.iter_mut().for_each(|t| *t = 0);
                lookup.promote_bytes_per_tier.iter_mut().for_each(|b| *b = 0);
            }
            let cached_tokens = self.usable_cached_tokens(request, lookup.total_cached_tokens);

            // HiCache stages an external-store hit into the next closer
            // store before allocating any destination HBM.
            if lookup.needs_promotion() && self.kv_cache_manager.needs_staging(&lookup) {
                let request = self.waiting.remove(selected_idx).unwrap();
                match self.park_on_storage_stage(request, &lookup, cached_tokens, current_time) {
                    StagePark::Parked => continue,
                    StagePark::Proceed(request) => {
                        self.waiting.insert(selected_idx, request);
                        continue;
                    }
                    StagePark::Blocked(request) => {
                        // Nothing about the store changes within this pass.
                        self.waiting.insert(selected_idx, request);
                        break;
                    }
                    StagePark::Fallback(mut request) => {
                        request.storage_prefetch_abandoned = true;
                        self.waiting.insert(selected_idx, request);
                        continue;
                    }
                }
            }

            // Part of the prefix in a slower tier (or in flight for another
            // request): start or join an async promotion and park.
            if (lookup.needs_promotion() || lookup.needs_join()) && cached_tokens > 0 {
                if !self
                    .kv_cache_manager
                    .can_grow_to_cached(request, request.num_prompt_tokens, cached_tokens)
                {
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
                let beyond_held = cached_tokens.saturating_sub(request.num_computed_tokens);
                self.kv_cache_manager
                    .reserve_blocks_for_transfer(&mut request, beyond_held)
                    .expect("blocks_needed already verified against capacity");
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
                request.load_started_at = (self.load_overlap == LoadOverlap::Layerwise
                    && self.promote_fill.stages())
                .then_some(current_time);
                self.pending_transfers.push(request);
                continue;
            }

            // Cached prefix already resident in HBM: skip its compute.
            // SPOTLAB: patch 16 (spec). A fully cached prompt with one known
            // token left is padded like a delivered request.
            let pad = !pipelined && self.spec_pads_in(request, cached_tokens, out, running_scheduled);
            if pad && *token_budget < 1 + self.spec_nextn {
                break;
            }
            let extra = if pad { self.spec_nextn } else { 0 };
            let tokens = if pad {
                1 + self.spec_nextn
            } else if pipelined {
                // vLLM: every known token past the hit (A4).
                Self::known_tokens(request)
                    .saturating_sub(cached_tokens)
                    .min(*token_budget)
                    .min(self.prefill_cap)
            } else {
                self.tokens_to_schedule_from(request, cached_tokens, *token_budget)
            };
            if tokens == 0 {
                break;
            }
            // SPOTLAB: under `AdmissionRule::FullSequence` the whole known
            // sequence must fit before the first chunk is tested (vLLM
            // >= 0.19 `allocate_slots(full_sequence_must_fit=True)`).
            let chunk_end = cached_tokens + tokens - extra;
            let gate_tokens = match self.config.admission {
                AdmissionRule::FullSequence => chunk_end.max(Self::known_tokens(request)),
                AdmissionRule::FirstChunk => chunk_end,
            };
            // SPOTLAB: patch 16 (spec). The pass's positions plus its
            // lookahead slots must fit.
            let slot_end = cached_tokens + tokens + self.spec_lookahead;
            if !self
                .kv_cache_manager
                .can_grow_to_cached(request, gate_tokens, cached_tokens)
                || !self
                    .kv_cache_manager
                    .can_reserve_to(request, slot_end, chunk_end, cached_tokens)
            {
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
            // A request re-admitted after a tier promotion already recorded
            // its lookup when it parked.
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
            // SPOTLAB: patch 13.
            self.kv_cache_manager.touch_boundary_state(&request, cached_tokens);
            self.kv_cache_manager
                .allocate_with_lookahead(&mut request, tokens, self.spec_lookahead, cached_tokens)
                .expect("free-block check above guarantees allocation");
            self.kv_cache_manager
                .publish_boundary_states(&request, cached_tokens, chunk_end);
            self.push_admitted(out, request, tokens, extra, asynch);
            *token_budget -= tokens;
        }
    }

    /// Append an admitted request to `running` with its batch entry.
    fn push_admitted(&mut self, out: &mut FormedBatch, mut request: Request, tokens: u32, extra: u32, asynch: bool) {
        if request.inflight.key.0 == 0 {
            self.intern(&mut request);
        }
        request.spec_pad = false;
        let spec = EntrySpec {
            extra,
            valid_drafts: 0,
            round_commits: request.pending_round_commits,
        };
        let entry = self.make_entry(&request, tokens, spec, asynch);
        out.entries.push((self.running.len(), entry));
        self.running.push(request);
    }

    /// Standalone driver (examples, no engine): form one P = 1 batch at
    /// `now`, submit it and retire it at once (a zero-length pass). Returns
    /// the number of entries run.
    pub fn run_pass_at(&mut self, now: f64) -> usize {
        let formed = self.form_batch(now, FormOptions { stages: 1, ..Default::default() });
        self.submit_batch(&formed, now);
        let entries: Vec<BatchEntry> = formed.entries.iter().map(|(_, e)| e.clone()).collect();
        self.retire_batch(&entries, &[], now);
        entries.len()
    }

    /// Submit a formed batch: advance each request's scheduled frontier and
    /// count its entry in flight until it retires. Async V2: a sampling
    /// entry adds an output placeholder and staggers the request's next
    /// decode by `P` steps (A8).
    pub(crate) fn submit_batch(&mut self, formed: &FormedBatch, _now: f64) {
        let asynch = formed.step > 0;
        let next_eligible = self.step + u64::from(self.stages);
        for (idx, e) in &formed.entries {
            let r = &mut self.running[*idx];
            debug_assert_eq!(r.inflight.key, e.key, "submit_batch: stale running index");
            r.num_computed_tokens += e.tokens;
            r.inflight.entries += 1;
            r.inflight.tokens += e.tokens;
            r.ran_here = true;
            // The load-overlap credit was spent pricing this batch.
            r.load_overlap_credit = 0.0;
            if asynch && e.samples {
                r.inflight.placeholders += 1;
                r.inflight.next_eligible_step = next_eligible;
            }
        }
    }

    /// The running index of the attempt `key`, scanning from `hint` (entries
    /// retire in running order, so a batch costs one pass over `running`).
    fn find_running(&self, key: ReqKey, hint: &mut usize) -> Option<usize> {
        let n = self.running.len();
        let start = if *hint < n { *hint } else { 0 };
        let found = (start..n)
            .chain(0..start)
            .find(|&i| self.running[i].inflight.key == key)?;
        *hint = found + 1;
        Some(found)
    }

    /// Retire a batch at its final-stage completion (commit at retirement):
    /// commit the progress and sampled tokens of live entries (spec decode:
    /// the bonus token plus `spec_commits[j].accepted_drafts`, capped at the
    /// output left and at `max_model_len`; the rejected drafts' positions
    /// leave the scheduled frontier), deliver stale entries' sampled tokens
    /// to their preempted requests (no progress), ignore gone attempts'
    /// outputs (cancelled, finished, handed off), cache full blocks on
    /// output arrival (async V2), and reap finished requests.
    pub(crate) fn retire_batch(&mut self, entries: &[BatchEntry], spec_commits: &[SpecCommit], now: f64) -> RetiredBatch {
        let mut out = RetiredBatch::default();
        self.retire_batch_into(entries, spec_commits, now, &mut out);
        out
    }

    /// [`Self::retire_batch`], appending to `out`'s buffers (reused by the caller).
    pub(crate) fn retire_batch_into(
        &mut self,
        entries: &[BatchEntry],
        spec_commits: &[SpecCommit],
        now: f64,
        out: &mut RetiredBatch,
    ) {
        let completed_before = out.completed.len();
        out.outcomes.reserve(entries.len());
        let asynch = self.is_async_v2();
        let mut hint = 0usize;
        // Whether a live entry left its request finished (only a commit finishes a running
        // request between formations): then reap, as the next legacy pass would.
        let mut any_finished = false;
        for (j, e) in entries.iter().enumerate() {
            if let Some(i) = self.find_running(e.key, &mut hint) {
                let r = &mut self.running[i];
                r.inflight.entries = r.inflight.entries.saturating_sub(1);
                r.inflight.tokens = r.inflight.tokens.saturating_sub(e.tokens);
                if e.epoch != r.inflight.preempt_epoch {
                    // Readmission waits for stale output to drain; defensive.
                    out.outcomes.push(EntryOutcome::Stale { delivered: 0 });
                    continue;
                }
                let finished_before = r.is_finished();
                // Positions this entry retires: a prefill row its chunk (less
                // padding), a decode row its bonus token plus the accepted
                // drafts, capped at the output left (vLLM truncates at the
                // length limit; the NIXL prefill call is exempt).
                let accepted = spec_commits.get(j).map_or(0, |c| c.accepted_drafts);
                let adv = if e.prefill || (e.spec.extra == 0 && accepted == 0) {
                    e.tokens - e.spec.extra
                } else {
                    let mut target = r.target_output_tokens;
                    if let (Some(m), None) = (self.config.max_model_len, r.pd_base) {
                        target = target.min(m.saturating_sub(r.num_prompt_tokens));
                    }
                    (e.tokens - e.spec.extra + accepted)
                        .min(target.saturating_sub(r.num_output_tokens).max(1))
                        .min(e.tokens)
                };
                // vLLM `num_computed_tokens -= num_rejected` (spec decode,
                // Q = 1 only: the entry is the request's newest).
                r.num_computed_tokens -= e.tokens - adv;
                let produced = r.commit_through(e.start + adv, now);
                if e.samples && !finished_before {
                    r.inflight.placeholders = r.inflight.placeholders.saturating_sub(1);
                }
                if produced > 0 {
                    // SPOTLAB: vLLM `check_stop` at `max_model_len` (pp.md §9).
                    Self::length_stop(&self.config, r);
                    out.committed_tokens.push((Arc::clone(&e.request_id), produced));
                    if e.prefill {
                        if r.decode_fallback && r.pd_base.is_none() {
                            r.prefill_done_time = Some(now);
                        }
                        out.prefilled.push(Arc::clone(&e.request_id));
                    }
                    if asynch {
                        // A8 output-arrival caching (vLLM async_scheduler.py:
                        // 58-77): cache the full blocks of `computed −
                        // placeholders` positions, the new token hashed.
                        // Publication only: the frontier is restored.
                        let ph = u32::from(r.inflight.placeholders);
                        Self::extend_output_hashes(&self.config, &self.kv_cache_manager, r);
                        let computed = r.num_computed_tokens;
                        r.num_computed_tokens = computed.saturating_sub(ph);
                        let got = self.kv_cache_manager.allocate_blocks(r, 0);
                        r.num_computed_tokens = computed;
                        debug_assert_eq!(got, Some(0), "arrival caching allocates nothing");
                    }
                }
                any_finished |= r.is_finished();
                out.progress
                    .push((Arc::clone(&e.request_id), e.prefill, e.start, e.tokens, produced));
                out.outcomes.push(EntryOutcome::Live);
            } else if let Some(i) = self.waiting.iter().position(|r| r.inflight.key == e.key) {
                // Stale (A3): the preempted request, waiting for its drain,
                // still receives the sampled token; its recompute covers it.
                let r = &mut self.waiting[i];
                r.inflight.entries = r.inflight.entries.saturating_sub(1);
                r.inflight.tokens = r.inflight.tokens.saturating_sub(e.tokens);
                if !e.samples || r.is_finished() {
                    out.outcomes.push(EntryOutcome::Stale { delivered: 0 });
                    continue;
                }
                if r.num_output_tokens == 0 && r.first_token_time.is_none() {
                    r.first_token_time = Some(now);
                }
                r.num_output_tokens += 1;
                Self::length_stop(&self.config, r);
                out.committed_tokens.push((Arc::clone(&e.request_id), 1));
                out.outcomes.push(EntryOutcome::Stale { delivered: 1 });
                if r.is_finished() {
                    // Its blocks were freed at preemption.
                    let r = self.waiting.remove(i).unwrap();
                    out.completed.push(r);
                }
            } else {
                // Cancelled, finished or handed off: output ignored.
                out.outcomes.push(EntryOutcome::Gone);
            }
        }
        // Reap as the next legacy pass would: landed promotions first.
        if any_finished {
            if !self.pending_transfers.is_empty()
                || !self.pending_storage.is_empty()
                || !self.prefetches.is_empty()
            {
                self.promote_finished_transfers(now);
            }
            self.reap_finished(now, &mut out.completed);
        }
        if asynch && out.completed.len() > completed_before {
            self.pending_free = true;
        }
    }

    /// vLLM free-now cancellation of running `request_id` (pp.md §3.3 A5),
    /// at every P: it leaves `running` and its KV frees now; its in-flight
    /// entries retire as [`EntryOutcome::Gone`].
    pub(crate) fn cancel_running(&mut self, request_id: &str) -> Option<()> {
        let i = self.running.iter().position(|r| r.request_id == request_id)?;
        let mut r = self.running.remove(i);
        self.kv_cache_manager.free_request(&mut r);
        self.release_handoff_pin(request_id);
        self.mark_freed();
        Some(())
    }

    /// Async V2: a finish, abort or hand-off queues its id for the next
    /// schedule (a possibly zero-row cleanup step).
    fn mark_freed(&mut self) {
        if self.is_async_v2() {
            self.pending_free = true;
        }
    }

    /// Disaggregated prefill: remove and return every running request whose
    /// prefill has retired (`retired_frontier >= prefill_len`, and a NIXL
    /// prefill call has sampled its internal token), with no entry in
    /// flight, and not finished. They keep their blocks until the hand-off
    /// drains ([`Self::release_handed_off`]).
    pub(crate) fn take_handoff_ready(&mut self) -> Vec<Request> {
        let mut handed = Vec::new();
        let mut i = 0;
        while i < self.running.len() {
            let r = &self.running[i];
            if r.pd_sampled()
                && self.retired_frontier(r) >= r.prefill_len()
                && !r.is_finished()
                && r.inflight.entries == 0
            {
                handed.push(self.running.remove(i));
            } else {
                i += 1;
            }
        }
        if !handed.is_empty() {
            self.mark_freed();
        }
        handed
    }

    /// Rewind every in-flight batch on a worker kill (before
    /// [`Self::take_all_requests`]): each request's scheduled frontier
    /// drops back to its retired frontier and nothing stays in flight.
    pub(crate) fn rewind_inflight(&mut self) {
        for r in self.running.iter_mut().chain(self.waiting.iter_mut()) {
            r.num_computed_tokens = r.num_computed_tokens.saturating_sub(r.inflight.tokens);
            r.inflight = InflightState {
                key: r.inflight.key,
                ..InflightState::default()
            };
        }
        self.pending_free = false;
    }

    /// Async V2: whether any needed sampling row of `entries` still belongs
    /// to a live attempt (running, not preempted since): vLLM's sampled-
    /// token ring skips a step whose needed rows were all freed (A8).
    pub(crate) fn any_sampler_live(&self, entries: &[BatchEntry]) -> bool {
        let mut hint = 0;
        entries.iter().any(|e| {
            e.needed
                && self
                    .find_running(e.key, &mut hint)
                    .is_some_and(|i| self.running[i].inflight.preempt_epoch == e.epoch)
        })
    }

    /// vLLM `has_requests()`: anything running, queued or parked, or (async
    /// V2) finished/aborted ids the next schedule must carry.
    pub(crate) fn has_requests(&self) -> bool {
        !self.running.is_empty()
            || !self.waiting.is_empty()
            || !self.pending_transfers.is_empty()
            || !self.pending_storage.is_empty()
            || self.pending_free
    }

    /// Async V2: whether a running request waits for its decode step after
    /// the last formation, so stepping the engine alone makes it eligible.
    pub(crate) fn any_step_gated(&self) -> bool {
        self.running
            .iter()
            .any(|r| r.inflight.next_eligible_step > self.step && r.inflight.next_eligible_step != FREEZE_HOLD)
    }

    /// Async V2: keep running `request_id` out of every formation until
    /// [`Self::release_freeze_hold`], so its entries in flight drain and a
    /// migration can freeze it (convergence stepping rule 5). A no-op for
    /// the synchronous runners, which never schedule a request with an
    /// entry in flight.
    pub(crate) fn hold_for_freeze(&mut self, request_id: &str) {
        if let Some(r) = self.running.iter_mut().find(|r| r.request_id == request_id) {
            r.inflight.next_eligible_step = FREEZE_HOLD;
        }
    }

    /// Undo [`Self::hold_for_freeze`] (an aborted migration): eligible now.
    /// The request may have left `running` since the hold (preempted back
    /// to `waiting` with its decode in flight): its hold goes too, or a
    /// readmission whose chunk samples no token stays held forever.
    pub(crate) fn release_freeze_hold(&mut self, request_id: &str) {
        let step = self.step;
        for r in self
            .running
            .iter_mut()
            .chain(self.waiting.iter_mut())
            .filter(|r| r.request_id == request_id)
        {
            if r.inflight.next_eligible_step == FREEZE_HOLD {
                r.inflight.next_eligible_step = step;
            }
        }
    }

    /// Requests refused at submission, taken without forming a batch.
    pub(crate) fn take_rejected(&mut self) -> Vec<Request> {
        std::mem::take(&mut self.rejected)
    }

    /// Entries of `request_id` still in flight here (B6: a request may leave
    /// its worker, by hand-off or migration freeze, only with none).
    pub(crate) fn entries_in_flight(&self, request_id: &str) -> u32 {
        self.running
            .iter()
            .chain(self.waiting.iter())
            .filter(|r| r.request_id == request_id)
            .map(|r| u32::from(r.inflight.entries))
            .sum()
    }

    /// `r`'s retired frontier: the positions whose batches completed (the
    /// scheduled frontier less its positions in flight). KV is computed only
    /// up to here.
    pub(crate) fn retired_frontier(&self, r: &Request) -> u32 {
        r.num_computed_tokens.saturating_sub(r.inflight.tokens)
    }

    /// Async V2 placeholders and in-flight entries outstanding, summed over
    /// the queued requests (tests).
    #[cfg(test)]
    pub(crate) fn inflight_outstanding(&self) -> (u32, u32) {
        self.running.iter().chain(self.waiting.iter()).fold((0, 0), |(p, e), r| {
            (p + u32::from(r.inflight.placeholders), e + u32::from(r.inflight.entries))
        })
    }

    // ---- Length limits (vLLM input processor / `check_stop`), every P ----

    /// vLLM admission (input processor), every runner and PP depth: with a
    /// serving `max_model_len`, a prompt of `max_model_len` or more is
    /// refused (pp.md §9 "Length stop at `max_model_len`").
    pub(crate) fn refuses_prompt(&self, r: &Request) -> bool {
        self.config.max_model_len.is_some_and(|m| r.num_prompt_tokens >= m)
    }

    /// Positions `r` computes at most: the length stop at `max_model_len`
    /// bounds them at `max_model_len − 1`.
    pub(crate) fn context_positions(&self, r: &Request) -> u32 {
        let planned = r.planned_positions();
        match self.config.max_model_len {
            Some(m) => planned.min(m.saturating_sub(1)),
            None => planned,
        }
    }

    /// Positions the scheduler plans `r` for (prompt + max output, its
    /// visible bound), capped like `context_positions` by the length stop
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
    pub(crate) fn length_stop(config: &SchedulerConfig, r: &mut Request) {
        if config
            .max_model_len
            .is_some_and(|m| r.num_prompt_tokens + r.num_output_tokens >= m)
            && !r.is_finished()
            && r.pd_base.is_none()
        {
            r.target_output_tokens = r.num_output_tokens;
        }
    }

    /// Async V2: the request's output length cap (vLLM `max_tokens`): the
    /// trace length under `async_stop = "max_tokens"`, else vLLM's default
    /// `max_model_len − prompt` (the EOS position is the trace length, below
    /// it); never above `max_model_len − prompt` (pp.md §3.3 A8).
    pub(crate) fn async_cap(&self, r: &Request) -> u64 {
        let room = self
            .config
            .max_model_len
            .map_or(u64::MAX, |m| u64::from(m.saturating_sub(r.num_prompt_tokens)));
        let cap = match self.config.async_stop() {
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

    /// Release the KV held by waiting requests other than `keep` (their
    /// promoted prefixes), from the back of the queue, until at least
    /// `needed` blocks are free. Those requests recompute or re-promote
    /// later. Returns whether enough was freed.
    fn release_waiting_kv(&mut self, keep: usize, needed: usize) -> bool {
        let mut i = self.waiting.len();
        while self.kv_cache_manager.num_free_blocks() < needed && i > 0 {
            i -= 1;
            if i == keep || self.waiting[i].kv_blocks.is_empty() {
                continue;
            }
            let r = &mut self.waiting[i];
            self.kv_cache_manager.free_request(r);
            r.num_computed_tokens = 0;
            r.num_cached_tokens = 0;
            r.load_overlap_credit = 0.0;
            r.load_started_at = None;
            r.storage_prefetch_abandoned = false;
            self.num_preemptions += 1;
        }
        self.kv_cache_manager.num_free_blocks() >= needed
    }

    /// Prefix tokens whose compute can be skipped for `request`: block-aligned
    /// and short of every known token, so at least the last one is computed
    /// (a fully cached sequence still needs a forward pass for its logits).
    /// SPOTLAB: vLLM 0.32 `max_cache_hit_length = request.num_tokens - 1`,
    /// prompt plus surviving output for a resumed request (pp.md §3.3 A4;
    /// legacy gate L4). Shared with the PP path.
    pub(crate) fn usable_cached_tokens(&self, request: &Request, cached: u32) -> u32 {
        let block_size = self.config.block_size.max(1);
        let cap = Self::known_tokens(request).saturating_sub(1);
        (cached.min(cap) / block_size) * block_size
    }

    /// SPOTLAB: vLLM 0.32 `schedule()`: the long-prefill threshold caps a
    /// chunk only when positive and more than one request is running or
    /// waiting ("nobody to starve" otherwise; legacy gate L3). Requests
    /// parked on a KV load count as waiting, as vLLM keeps them in its
    /// waiting queue. Shared with the PP path.
    pub(crate) fn long_prefill_cap(&self) -> u32 {
        let threshold = self.config.long_prefill_token_threshold;
        let queued = self.running.len()
            + self.waiting.len()
            + self.pending_transfers.len()
            + self.pending_storage.len();
        if threshold > 0 && queued > 1 {
            threshold
        } else {
            u32::MAX
        }
    }

    /// Extend `r`'s block hashes over every full block of its known tokens
    /// (pp.md §3.3 A4; legacy gate L2): as vLLM's request block hasher
    /// covers generated tokens too, blocks past the workload's prompt hashes
    /// get a deterministic per-request hash, so freed full output blocks
    /// join the LRU tail and a preempted request can re-hit them. Only for
    /// requests whose prompt is fully hashed, with prefix caching on, on a
    /// worker without KV tiers below HBM (tier write-through and outlook
    /// prefetch of output blocks are not modeled). Shared with the PP path.
    pub(crate) fn extend_output_hashes(
        config: &SchedulerConfig,
        kv: &KVCacheManager,
        r: &mut Request,
    ) {
        let bs = config.block_size.max(1);
        if !config.enable_prefix_caching
            || (r.prompt_block_hashes.len() as u32) < r.num_prompt_tokens / bs
        {
            return;
        }
        let want = (Self::known_tokens(r) / bs) as usize;
        if r.prompt_block_hashes.len() >= want || kv.num_tiers() > 0 {
            return;
        }
        let id = r
            .request_id
            .bytes()
            .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
        // Blocks already held anonymously that gain a hash stay private (off
        // the hashed path) until the next allocation moves them onto it.
        let held = r.kv_blocks.len();
        let before = r.prompt_block_hashes.len();
        r.kv_private += (held.min(want) - held.min(before)) as u32;
        while r.prompt_block_hashes.len() < want {
            let k = r.prompt_block_hashes.len() as u64;
            r.prompt_block_hashes.push(splitmix64(id ^ splitmix64(k ^ 0x6f75_7470_7574)));
        }
    }

    /// Positions to compute for `request` this step under `token_budget`,
    /// given that `computed` positions are already resident. Prefill is
    /// capped at the remaining prefill (never crossing into decode) and at
    /// this step's long-prefill cap (`prefill_cap`); decode processes one bonus position
    /// plus the pending speculative draft.
    fn tokens_to_schedule_from(&self, request: &Request, computed: u32, token_budget: u32) -> u32 {
        let planned = request.planned_positions();
        if request.is_finished() || computed >= planned {
            return 0;
        }
        let mut tokens = (planned - computed).min(token_budget);
        let prefill_len = request.prefill_len();
        if computed < prefill_len {
            tokens = tokens.min(prefill_len - computed).min(self.prefill_cap);
        } else {
            // `pending_draft_len` (decided last iteration; 0 if speculation
            // is off) makes the step process `1 + draft` positions, so the
            // token budget and KV are reserved for the verify cost; a short
            // budget trims `draft`.
            // SPOTLAB: patch 16 (spec). The width is not capped by the
            // remaining output (vLLM, AISim): the commit is.
            tokens = (1 + request.pending_draft_len).min(token_budget);
        }
        tokens
    }

    /// SPOTLAB: the tokens a waiting request already knows: its prompt plus
    /// the output it generated before a preemption (vLLM's
    /// `request.num_tokens`, AISim's `sequence.len()`).
    fn known_tokens(request: &Request) -> u32 {
        request.num_prompt_tokens + request.num_output_tokens
    }

    /// Whether admitting `request` keeps every running request able to grow
    /// to its bound (prompt + max output, capped at `max_model_len − 1` by
    /// the length stop) without preemption. Conservative: assumes all
    /// sequences reach their peak simultaneously.
    pub(crate) fn can_admit_without_preemption(&self, request: &Request) -> bool {
        // SPOTLAB: patch 8. An inbound migration shell counts at its peak.
        let running_peak: usize = self
            .running
            .iter()
            .chain(&self.inbound)
            .map(|r| self.kv_cache_manager.blocks_for_context(self.peak_context_positions(r)))
            .sum();
        let new_peak = self
            .kv_cache_manager
            .blocks_for_context(self.peak_context_positions(request));
        running_peak + new_peak <= self.kv_cache_manager.total_blocks()
    }

    /// Blocks pinned by the resident working set of running requests — their
    /// current context (computed positions, at least the prompt). The
    /// balance set caps this so the recyclable remainder stays populated
    /// with recently-idle sessions' cached prefixes instead of being
    /// thrashed.
    pub(crate) fn committed_working_set_blocks(&self) -> usize {
        let running: usize = self
            .running
            .iter()
            .map(|r| {
                self.kv_cache_manager
                    .blocks_for_context(r.num_computed_tokens.max(r.num_prompt_tokens))
            })
            .sum();
        // SPOTLAB: patch 8. A shell counts at the context it is sized for.
        running
            + self
                .inbound
                .iter()
                .map(|r| self.kv_cache_manager.blocks_for_context(r.num_computed_tokens))
                .sum::<usize>()
    }

    /// SPOTLAB: patch 8. Sequences counted against `max_num_seqs`: the
    /// running set plus inbound migration shells.
    pub(crate) fn seqs_held(&self) -> usize {
        self.running.len() + self.inbound.len()
    }

    /// Index into `waiting` of the request the policy admits next.
    fn select_next_waiting_request(&self) -> usize {
        let pick = |key: &dyn Fn(&Request) -> u64, longest: bool| -> usize {
            let it = self.waiting.iter().enumerate();
            let best = if longest {
                it.max_by_key(|(_, r)| key(r))
            } else {
                it.min_by_key(|(_, r)| key(r))
            };
            best.map(|(i, _)| i).unwrap_or(0)
        };
        match self.policy {
            SchedulingPolicy::FCFS | SchedulingPolicy::Priority => 0,
            SchedulingPolicy::SIF => pick(&|r| r.num_prompt_tokens as u64, false),
            SchedulingPolicy::LIF => pick(&|r| r.num_prompt_tokens as u64, true),
            SchedulingPolicy::SOF => pick(&|r| r.max_output_tokens as u64, false),
            SchedulingPolicy::LOF => pick(&|r| r.max_output_tokens as u64, true),
            SchedulingPolicy::STF => pick(&|r| r.total_tokens() as u64, false),
            SchedulingPolicy::LTF => pick(&|r| r.total_tokens() as u64, true),
        }
    }

    /// Pick a preemption victim among running requests at positions
    /// `>= min_idx`. Positions before `min_idx` have already been scheduled
    /// this pass and recorded by index, so they must not be removed.
    fn select_preemption_victim(&self, min_idx: usize) -> Option<usize> {
        if min_idx >= self.running.len() {
            return None;
        }
        let candidates = || self.running.iter().enumerate().skip(min_idx);
        let longest = |key: &dyn Fn(&Request) -> u64| -> Option<usize> {
            candidates().max_by_key(|(_, r)| key(r)).map(|(i, _)| i)
        };
        match self.policy {
            // Preempt the most recently admitted request (vLLM's choice).
            SchedulingPolicy::FCFS => Some(self.running.len() - 1),
            // Lowest priority (highest value), latest arrival breaks ties.
            SchedulingPolicy::Priority => candidates()
                .max_by_key(|(_, r)| (r.priority, OrderedFloat(r.arrival_time)))
                .map(|(i, _)| i),
            // Length policies sacrifice the longest under memory pressure,
            // whichever end they prioritise on admission.
            SchedulingPolicy::SIF | SchedulingPolicy::LIF => {
                longest(&|r| r.num_prompt_tokens as u64)
            }
            SchedulingPolicy::SOF | SchedulingPolicy::LOF => {
                longest(&|r| (r.max_output_tokens - r.num_output_tokens) as u64)
            }
            SchedulingPolicy::STF | SchedulingPolicy::LTF => {
                longest(&|r| r.remaining_tokens() as u64)
            }
        }
    }

    /// Preempt a running request: free its KV; it recomputes on resume.
    fn preempt_request(&mut self, request: &mut Request) {
        self.num_preemptions += 1;
        self.kv_cache_manager.free_request(request);
        request.preempt();
        request.storage_prefetch_abandoned = false;
    }

    /// Add a new request to the waiting queue at the scheduler's current
    /// time. `request.arrival_time` remains the latency-accounting origin.
    pub fn add_request_at(&mut self, mut request: Request, current_time: f64) {
        self.intern(&mut request);
        // A context that can never fit in this worker's KV cache would
        // wait forever (admitted, preempted, re-queued): refuse it now.
        // SPOTLAB: patch 16 (spec): the last pass's drafts and lookahead.
        // SPOTLAB: vLLM's length stop bounds the positions at
        // max_model_len − 1, and a prompt of max_model_len or more is
        // refused (pp.md §9).
        let mut needed = self.kv_cache_manager.blocks_for_context(
            self.context_positions(&request) + self.spec_nextn + self.spec_lookahead,
        );
        // The preemption-free gate admits a request only once its capped
        // peak fits: refuse one that cannot fit even an empty worker
        // rather than leave it stuck at the head.
        if self.config.enable_preemption_free {
            needed = needed.max(
                self.kv_cache_manager
                    .blocks_for_context(self.peak_context_positions(&request)),
            );
        }
        if needed > self.kv_cache_manager.total_blocks() || self.refuses_prompt(&request) {
            request.rejected = true;
            // Review r3: a refused hand-off's hold goes with it.
            self.release_handoff_pin(&request.request_id);
            self.rejected.push(request);
            return;
        }
        let lookup = self.kv_cache_manager.peek_prefix_cache(&request);
        let resident = lookup.hbm_tokens + lookup.in_flight_tokens;
        let cached = self.usable_cached_tokens(&request, lookup.total_cached_tokens);
        if !self.recompute_instead(&request, &lookup, resident)
            && self.kv_cache_manager.needs_staging(&lookup)
        {
            match self.park_on_storage_stage(request, &lookup, cached, current_time) {
                StagePark::Parked => return,
                StagePark::Proceed(req) | StagePark::Blocked(req) => {
                    // Blocked: the destination store is full of pinned
                    // blocks; a completion frees room and admission
                    // retries it from `waiting`.
                    request = req;
                }
                StagePark::Fallback(req) => {
                    // Prefix larger than the destination store: fall back to
                    // recomputing the external suffix rather than parking
                    // forever.
                    request = req;
                    request.storage_prefetch_abandoned = true;
                }
            }
        }
        self.waiting.push_back(request);
    }

    /// Add a request whose delivery time is its declared arrival time.
    pub fn add_request(&mut self, request: Request) {
        let arrival = request.arrival_time;
        self.add_request_at(request, arrival);
    }

    /// Set the speculative draft plan for the decode set (running requests
    /// that are neither prefilling nor finished), in `running` order.
    /// `plans` must have one entry per decode request; each entry is
    /// `(draft_len, round_commits)`.
    pub fn set_draft_plans(&mut self, plans: &[(u32, Option<u32>)]) {
        let mut k = 0usize;
        for req in self.running.iter_mut() {
            if !req.is_prefill() && !req.is_finished() {
                let (draft, commits) = plans.get(k).copied().unwrap_or((0, None));
                req.pending_draft_len = draft;
                req.pending_round_commits = commits;
                k += 1;
            }
        }
        debug_assert_eq!(k, plans.len(), "one draft plan per decode request");
    }

    /// A handed-off request's transfer has drained: release the KV it held
    /// on this worker (its hashes stay hittable until recycled).
    pub fn release_handed_off(&mut self, request: &mut Request) {
        self.kv_cache_manager.free_request(request);
    }

    pub fn num_running(&self) -> usize {
        self.running.len()
    }

    /// The concurrency cap this scheduler admits up to.
    pub fn max_num_seqs(&self) -> u32 {
        self.config.max_num_seqs
    }

    /// Retune the concurrency cap on a live scheduler — the serve-mode
    /// scale up/down. Admission reads `config.max_num_seqs` on every
    /// scheduling decision, so a new value takes effect from the next
    /// iteration. Lowering it below `running.len()` never evicts anyone:
    /// the cap gates admission only, so the over-cap requests run to
    /// completion and the batch drains down to the new size.
    pub fn set_max_num_seqs(&mut self, max_num_seqs: u32) {
        self.config.max_num_seqs = max_num_seqs;
    }

    /// Waiting requests, including requests parked on a KV transfer: they
    /// are still in the system, and the engine's idle check must see them.
    pub fn num_waiting(&self) -> usize {
        self.waiting.len() + self.pending_transfers.len() + self.pending_storage.len()
    }

    pub(crate) fn has_decode_fallback_work(&self) -> bool {
        self.running
            .iter()
            .chain(&self.waiting)
            .chain(&self.pending_transfers)
            .chain(&self.pending_storage)
            .any(|request| request.decode_fallback)
    }

    /// Reserve each request's full serving context without using the trace's
    /// realized output length.
    pub(crate) fn decode_fallback_capacity(&self, appears_empty: bool) -> Option<(u32, usize)> {
        let max_len = self.config.max_model_len?;
        let context = max_len
            .saturating_sub(1)
            .saturating_add(self.spec_nextn)
            .saturating_add(self.spec_lookahead);
        let blocks = self.kv_cache_manager.blocks_for_context(context).max(1);
        let available = if appears_empty {
            self.kv_cache_manager.total_blocks()
        } else {
            self.kv_cache_manager.num_free_blocks()
        };
        let slots = (available / blocks).min(self.max_num_seqs() as usize);
        (slots != 0).then_some((max_len, slots))
    }

    /// Prompt tokens still to be prefilled on this worker: every queued or
    /// parked request's remaining prefill plus the unfinished part of every
    /// in-progress prefill. The prefill work ahead of a new arrival, for
    /// routing.
    pub fn queued_prefill_tokens(&self) -> u64 {
        let remaining = |r: &Request| r.prefill_len().saturating_sub(r.num_computed_tokens) as u64;
        self.waiting.iter().map(remaining).sum::<u64>()
            + self.pending_transfers.iter().map(remaining).sum::<u64>()
            + self.pending_storage.iter().map(remaining).sum::<u64>()
            + self
                .running
                .iter()
                .filter(|r| r.is_prefill())
                .map(remaining)
                .sum::<u64>()
    }

    /// Earliest projected ready time among requests parked on a KV
    /// transfer, under the transfers' current rates at `now`.
    pub fn earliest_pending_ready(&self, now: f64) -> Option<f64> {
        self.pending_transfers
            .iter()
            .map(|r| now + self.kv_cache_manager.estimate_remaining_time(&r.request_id))
            .chain(self.pending_storage.iter().map(|r| {
                let transfer = now + self.kv_cache_manager.estimate_remaining_time(&r.request_id);
                r.ready_at
                    .map_or(transfer, |deadline| deadline.min(transfer))
            }))
            .min_by(f64::total_cmp)
    }

    pub fn num_preemptions(&self) -> u64 {
        self.num_preemptions
    }

    pub fn running(&self) -> &[Request] {
        &self.running
    }

    /// Move a running request's first token to `time` (see
    /// [`SchedulerConfig::overlap_schedule`]). Nothing if the request is no
    /// longer running or has produced no token yet.
    pub fn defer_first_token(&mut self, request_id: &str, time: f64) {
        if let Some(req) = self.running.iter_mut().find(|r| r.request_id == request_id) {
            if req.first_token_time.is_some_and(|t| t < time) {
                req.first_token_time = Some(time);
            }
        }
    }

    pub fn overlap_schedule(&self) -> bool {
        self.config.overlap_schedule
    }

    pub fn mixes_prefill_with_decode(&self) -> bool {
        self.config.mix_prefill_with_decode
    }

    pub fn prefill_delayer_max_passes(&self) -> u32 {
        self.config.prefill_delayer_max_passes
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    /// Whether this worker has prefill to run: a prompt mid-chunk, or a
    /// waiting request with a free running slot (KV room is not checked).
    pub fn has_prefill_work(&self) -> bool {
        self.running
            .iter()
            .any(|r| r.is_prefill() && !r.is_finished())
            || (!self.waiting.is_empty() && self.seqs_held() < self.config.max_num_seqs as usize)
    }

    /// Whether this worker has a request past its prompt to decode.
    pub fn has_decode_work(&self) -> bool {
        self.running
            .iter()
            .any(|r| !r.is_prefill() && !r.is_finished())
    }

    /// Whether a prompt is mid-chunk (it runs whatever a prefill delayer says).
    pub fn has_chunk_in_progress(&self) -> bool {
        self.running
            .iter()
            .any(|r| r.is_prefill() && !r.is_finished())
    }

    /// Whether a prompt of at least `tokens` tokens is mid-chunk.
    pub fn has_chunk_of_prompt_at_least(&self, tokens: u32) -> bool {
        self.running
            .iter()
            .any(|r| r.is_prefill() && !r.is_finished() && r.num_prompt_tokens >= tokens)
    }

    /// Requests parked on an in-flight KV promotion.
    /// Blocks held by requests in each of this scheduler's queues
    /// `(running, waiting, parked, prefetches)` — for stall diagnostics.
    /// Storage-staged requests are deliberately absent: they hold no HBM.
    pub fn held_blocks_by_queue(&self) -> (usize, usize, usize, usize) {
        let n = |v: &[Request]| v.iter().map(|r| r.kv_blocks.len()).sum::<usize>();
        (
            n(&self.running),
            self.waiting.iter().map(|r| r.kv_blocks.len()).sum(),
            n(&self.pending_transfers),
            n(&self.prefetches),
        )
    }

    /// The waiting queue (admission order), excluding parked requests.
    pub fn waiting(&self) -> &VecDeque<Request> {
        &self.waiting
    }

    /// Requests parked on an external-store staging read.
    pub fn pending_storage(&self) -> &[Request] {
        &self.pending_storage
    }

    pub fn pending_transfers(&self) -> &[Request] {
        &self.pending_transfers
    }

    pub fn kv_cache_manager(&self) -> &KVCacheManager {
        &self.kv_cache_manager
    }

    pub(crate) fn kv_cache_manager_mut(&mut self) -> &mut KVCacheManager {
        &mut self.kv_cache_manager
    }

    /// Whether this worker holds no request at all: none running, queued,
    /// parked on a transfer or a stage, or refused and not yet handed back.
    pub(crate) fn is_drained(&self) -> bool {
        // SPOTLAB: patch 8. Never retired mid-copy.
        self.inbound.is_empty()
            && self.running.is_empty()
            && self.waiting.is_empty()
            && self.pending_transfers.is_empty()
            && self.pending_storage.is_empty()
            && self.rejected.is_empty()
    }

    /// Abandon every KV transfer in flight for this worker — stages its
    /// parked requests and prefetches wait on, promotions into its HBM —
    /// and drop its prefetch plans: the worker is leaving the topology.
    pub(crate) fn abandon_transfers(&mut self) {
        for r in self
            .pending_storage
            .iter()
            .chain(&self.pending_prefetch_storage)
        {
            self.kv_cache_manager.cancel_staging(&r.request_id);
        }
        self.kv_cache_manager.abandon_transfers();
        self.prefetches.clear();
        self.pending_prefetch_storage.clear();
        self.prefetch_plans.clear();
    }

    /// SPOTLAB: patch 5. Whether `request`, queued here, has not started
    /// on this worker in its current attempt (since it was last delivered):
    /// it ran no pass (`last_pass` is cleared by [`Request::lose_worker`]
    /// on every failure, and set by every pass), has no resident or
    /// computed positions, and holds no KV blocks (a waiting request that
    /// holds blocks was promoted into them). Moving it elsewhere loses
    /// nothing and duplicates nothing.
    fn is_unstarted(request: &Request) -> bool {
        !request.ran_here
            && request.num_computed_tokens == 0
            && request.kv_blocks.is_empty()
            && request.aux_blocks.is_empty()
            && !request.rejected
    }

    /// SPOTLAB: patch 5. Remove and return, in queue order, the waiting
    /// requests that have not started here (see [`Self::is_unstarted`]),
    /// so a driver can route them elsewhere. Untouched: running requests,
    /// requests parked on a KV promotion (`pending_transfers`, holding
    /// HBM) or a storage stage (`pending_storage`, holding store capacity
    /// and a transfer in flight), preempted requests waiting to resume
    /// (they ran a pass in this attempt), and refused ones. The returned
    /// requests still name this worker and keep their per-worker fields;
    /// the caller resets them (the engine uses [`Request::lose_worker`]).
    pub fn take_unstarted(&mut self) -> Vec<Request> {
        if !self.waiting.iter().any(Self::is_unstarted) {
            return Vec::new();
        }
        let mut taken = Vec::new();
        let mut keep = VecDeque::with_capacity(self.waiting.len());
        for r in self.waiting.drain(..) {
            if Self::is_unstarted(&r) {
                taken.push(r);
            } else {
                keep.push_back(r);
            }
        }
        self.waiting = keep;
        taken
    }

    /// Remove every request this worker holds, in admission order within
    /// each queue (running, waiting, parked on a transfer, parked on a
    /// stage, refused), leaving their KV where it is: the worker is being
    /// torn down with it.
    pub(crate) fn take_all_requests(&mut self) -> Vec<Request> {
        let mut out = std::mem::take(&mut self.running);
        out.extend(self.waiting.drain(..));
        out.append(&mut self.pending_transfers);
        out.append(&mut self.pending_storage);
        out.append(&mut self.rejected);
        out
    }

    /// SPOTLAB: detection delay (arch §8.9). After [`Self::take_all_requests`]
    /// on a killed worker that stays routable until detection: drop what
    /// still holds KV or batch state here (migration shells, hand-off pins,
    /// prefetches, PP in-flight and async V2 state) and let a private HBM's
    /// blocks go. Counters (preemptions, prefix-cache and HBM statistics)
    /// stay for the removal report.
    pub(crate) fn tear_down_after_kill(&mut self) {
        self.inbound.clear();
        self.handoff_pins.clear();
        self.released_handoff_skips.clear();
        self.prefetch_plans.clear();
        self.prefetches.clear();
        self.pending_prefetch_storage.clear();
        self.gated = false;
        self.step = 0;
        self.pending_free = false;
        self.kv_cache_manager.release_private_hbm();
    }

    /// SPOTLAB: patch 10. Which queue holds `request_id` here, if any.
    pub(crate) fn locate(&self, request_id: &str) -> Option<Held> {
        let is = |r: &Request| r.request_id == request_id;
        if self.waiting.iter().any(is) {
            Some(Held::Waiting)
        } else if self.running.iter().any(is) {
            Some(Held::Running)
        } else if self.pending_transfers.iter().any(is) {
            Some(Held::Promoting)
        } else if self.pending_storage.iter().any(is) {
            Some(Held::Staging)
        } else if self.rejected.iter().any(is) {
            Some(Held::Refused)
        } else {
            None
        }
    }

    /// SPOTLAB: patch 8. Inbound migration shells.
    pub fn num_inbound(&self) -> usize {
        self.inbound.len()
    }

    /// SPOTLAB: patch 8. Reserve, for the decode migration of `req`, a
    /// shell `mig:{req}` holding `blocks_for_context(tokens)` blocks here
    /// (content as an anonymous tail, plus auxiliary blocks; no hashes, so
    /// never a prefix-cache landing). `false`, nothing held, when the free
    /// blocks cannot cover it.
    pub fn reserve_inbound(&mut self, req: &Request, tokens: u32) -> bool {
        let mut shell = Request::new_with_target(
            format!("mig:{}", req.request_id),
            req.priority,
            req.arrival_time,
            req.num_prompt_tokens,
            req.max_output_tokens,
            req.max_output_tokens,
        );
        if self.kv_cache_manager.allocate_blocks(&mut shell, tokens).is_none() {
            return false;
        }
        shell.num_computed_tokens = tokens;
        self.inbound.push(shell);
        true
    }

    /// SPOTLAB: patch 8. Grow `req`'s shell to `tokens` of context.
    /// `false` (the shell unchanged) when the free blocks cannot cover it.
    pub fn top_up_inbound(&mut self, request_id: &str, tokens: u32) -> bool {
        let id = format!("mig:{request_id}");
        let Some(i) = self.inbound.iter().position(|r| r.request_id == id) else {
            return false;
        };
        let shell = &mut self.inbound[i];
        let have = shell.num_computed_tokens;
        if tokens <= have {
            return true;
        }
        if self
            .kv_cache_manager
            .allocate_blocks(shell, tokens - have)
            .is_none()
        {
            return false;
        }
        shell.num_computed_tokens = tokens;
        true
    }

    /// SPOTLAB: patch 8. Free `req`'s shell; `false` if there is none.
    pub fn release_inbound(&mut self, request_id: &str) -> bool {
        let id = format!("mig:{request_id}");
        let Some(i) = self.inbound.iter().position(|r| r.request_id == id) else {
            return false;
        };
        let mut shell = self.inbound.remove(i);
        self.kv_cache_manager.free_request(&mut shell);
        true
    }

    /// SPOTLAB: patch 8. The context `req`'s shell is sized for.
    pub fn inbound_tokens(&self, request_id: &str) -> Option<u32> {
        let id = format!("mig:{request_id}");
        self.inbound
            .iter()
            .find(|r| r.request_id == id)
            .map(|r| r.num_computed_tokens)
    }

    /// SPOTLAB: patch 8. Remove running request `request_id` (at a pass
    /// boundary: the caller's to ensure), keeping the KV it holds here.
    pub fn take_running(&mut self, request_id: &str) -> Option<Request> {
        let i = self
            .running
            .iter()
            .position(|r| r.request_id == request_id)?;
        Some(self.running.remove(i))
    }

    /// SPOTLAB: patch 8. Append `req` to the running set as it is (a
    /// migrated request landing here, or one whose migration was aborted
    /// after its freeze returning to its source with its KV). Appended, so
    /// it is the FCFS preemption victim, as on admission.
    pub fn readmit_running(&mut self, mut req: Request) {
        self.intern(&mut req);
        self.running.push(req);
    }

    /// SPOTLAB: patch 10. Remove `request_id` from this worker, releasing
    /// the KV it holds here (its hashes stay hittable, as on completion),
    /// and return it. Waiting, staging (its stage abandoned, as a timeout
    /// does) and refused requests go at any time; a running request only
    /// at a pass boundary (the caller's to ensure: its pass uses the KV).
    /// A request parked on an HBM promotion leaves once it lands: finished
    /// promotions are collected first (as the next schedule would), and
    /// one still in flight stays (`None`) — cancelling it would strand the
    /// requests joined to it.
    pub(crate) fn cancel_request(&mut self, request_id: &str, now: f64) -> Option<Request> {
        let is = |r: &Request| r.request_id == request_id;
        if self.pending_transfers.iter().any(is) {
            self.promote_finished_transfers(now);
        }
        let mut req = if let Some(i) = self.waiting.iter().position(is) {
            self.waiting.remove(i)?
        } else if let Some(i) = self.running.iter().position(is) {
            self.running.remove(i)
        } else if let Some(i) = self.pending_storage.iter().position(is) {
            self.kv_cache_manager.cancel_staging(request_id);
            self.pending_storage.remove(i)
        } else if let Some(i) = self.rejected.iter().position(is) {
            self.release_handoff_pin(request_id);
            return Some(self.rejected.remove(i));
        } else {
            return None;
        };
        self.kv_cache_manager.free_request(&mut req);
        self.release_handoff_pin(request_id);
        // Async V2: the abort rides the next schedule (cleanup step).
        self.mark_freed();
        Some(req)
    }

    /// SPOTLAB: PP package 4 (review). Hold the first `tokens` of `req`'s
    /// prompt path, resident here, for its inbound hand-off (which skips
    /// them) until its admission here. `false` (nothing held) when they
    /// cannot be held.
    pub(crate) fn pin_handoff_prefix(&mut self, req: &Request, tokens: u32) -> bool {
        if tokens == 0 {
            return true;
        }
        let mut pin = Request::new_with_target(
            format!("pin:{}", req.request_id),
            req.priority,
            req.arrival_time,
            req.num_prompt_tokens,
            1,
            1,
        );
        pin.prompt_block_hashes = req.prompt_block_hashes.clone();
        // Review r3: by reference only (no aux blocks, no hit recorded).
        if !self.kv_cache_manager.hold_resident_prefix(&mut pin, tokens) {
            return false;
        }
        pin.num_computed_tokens = tokens;
        if let Some(mut old) = self.handoff_pins.insert(req.request_id.clone(), pin) {
            self.kv_cache_manager.free_request(&mut old);
        }
        true
    }

    /// KV blocks the waiting queue will allocate on admission: each waiting
    /// request's context (`prefill_len`) less the blocks it already holds,
    /// its own or, for a delivered hand-off, its pinned prefix.
    pub fn waiting_kv_blocks(&self) -> u64 {
        self.waiting
            .iter()
            .map(|r| {
                let held = r.kv_blocks.len() + r.aux_blocks.len() + self.handoff_pin_blocks(&r.request_id);
                self.kv_cache_manager
                    .blocks_for_context(r.prefill_len())
                    .saturating_sub(held) as u64
            })
            .sum()
    }

    /// Already-held content blocks of an inbound hand-off.
    pub(crate) fn handoff_pin_blocks(&self, request_id: &str) -> usize {
        self.handoff_pins
            .get(request_id)
            .map_or(0, |pin| pin.kv_blocks.len())
    }

    /// SPOTLAB: PP package 4 (review r3). The waiting head cannot fit, and
    /// nothing runs or promotes, so no block frees itself: the hand-off
    /// holds give way (all of them), as the tier promotions' do. A hand-off
    /// whose skipped prefix is then evicted recomputes it on landing
    /// (labeled approximation; vLLM allocates before the pull instead).
    /// Returns whether any hold went.
    fn release_handoff_pins_when_stuck(&mut self) -> bool {
        if !self.running.is_empty() || !self.pending_transfers.is_empty() || self.handoff_pins.is_empty() {
            return false;
        }
        let ids: Vec<String> = self.handoff_pins.keys().cloned().collect();
        for id in ids {
            let skipped = self.handoff_pins[&id].num_computed_tokens;
            self.release_handoff_pin(&id);
            self.released_handoff_skips.insert(id, skipped);
        }
        true
    }

    /// Review w3 A: before the waiting request at `idx` is admitted, a
    /// hand-off whose hold went (`release_handoff_pins_when_stuck`) keeps
    /// only the skipped prefix still resident here; past the first missing
    /// row it recomputes (the transferred rows beyond it are dropped, as at
    /// landing in `deliver_drained`). A request left with nothing computed
    /// takes the ordinary admission path.
    fn recheck_released_handoff_skip(&mut self, idx: usize) {
        let request = &self.waiting[idx];
        if request.num_computed_tokens == 0 || !request.kv_blocks.is_empty() {
            return;
        }
        let Some(&skipped) = self.released_handoff_skips.get(&request.request_id) else {
            return;
        };
        let have = self
            .kv_cache_manager
            .hbm_prefix_tokens(&request.prompt_block_hashes)
            .min(skipped);
        if have < skipped {
            let request = &mut self.waiting[idx];
            request.num_computed_tokens = request.num_computed_tokens.min(have);
            if request.num_computed_tokens == 0 {
                let id = request.request_id.clone();
                self.released_handoff_skips.remove(&id);
            }
        }
    }

    /// SPOTLAB: PP package 4 (review). Let go of `request_id`'s hand-off
    /// hold, if any; returns whether there was one.
    pub(crate) fn release_handoff_pin(&mut self, request_id: &str) -> bool {
        self.released_handoff_skips.remove(request_id);
        match self.handoff_pins.remove(request_id) {
            Some(mut pin) => {
                self.kv_cache_manager.free_request(&mut pin);
                true
            }
            None => false,
        }
    }
}

fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// SPOTLAB: patch 10. The queue of a [`Scheduler`] a request is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Held {
    Waiting,
    Running,
    /// Parked on an HBM promotion (`pending_transfers`).
    Promoting,
    /// Parked on a storage stage (`pending_storage`).
    Staging,
    /// Refused at submission, not yet handed back.
    Refused,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    /// KV manager over the test model with `capacity` bytes.
    fn kv_manager(config: &Config, capacity: u64, prefix_caching: bool) -> KVCacheManager {
        let model = config.model.clone();
        KVCacheManager::new(
            capacity,
            config.scheduler.block_size,
            move |t| model.kv_storage_bytes(t),
            config.model.per_sequence_state_bytes(),
            prefix_caching,
        )
    }

    fn scheduler_from(config: Config, kv: KVCacheManager) -> Q1 {
        Q1::from(Scheduler::new(config.scheduler, kv))
    }

    /// Convergence: a sync P = 1 (Q = 1) driver over the unified path with
    /// the legacy test vocabulary. `schedule` forms a batch and reports the
    /// requests completed since the last pass (refused prompts first, then
    /// the previous retirement's finishers, as the legacy pass reaped them);
    /// `apply` submits the formed batch and retires it (commit at
    /// retirement: finished requests leave `running` at `apply`).
    struct Q1 {
        s: Scheduler,
        done: Vec<Request>,
        formed: Option<FormedBatch>,
    }

    /// One scheduled row, as the legacy `ScheduledSeq`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Seq {
        idx: usize,
        num_tokens: u32,
    }

    #[derive(Debug, Default)]
    struct Decision {
        batch: Vec<Seq>,
        completed: Vec<Request>,
        num_preempted: usize,
    }

    impl From<Scheduler> for Q1 {
        fn from(s: Scheduler) -> Self {
            Q1 { s, done: Vec::new(), formed: None }
        }
    }

    impl std::ops::Deref for Q1 {
        type Target = Scheduler;
        fn deref(&self) -> &Scheduler {
            &self.s
        }
    }

    impl std::ops::DerefMut for Q1 {
        fn deref_mut(&mut self) -> &mut Scheduler {
            &mut self.s
        }
    }

    impl Q1 {
        fn with_source(self, source: SourcePolicy, est: Option<RecomputeFn>) -> Self {
            Q1 { s: self.s.with_source(source, est), ..self }
        }
        fn with_hicache(self, fill: PromoteFill, policy: StoragePrefetchPolicy, overlap: LoadOverlap) -> Self {
            Q1 { s: self.s.with_hicache(fill, policy, overlap), ..self }
        }
        fn with_prefetch(self, prefetch: PrefetchPolicy) -> Self {
            Q1 { s: self.s.with_prefetch(prefetch), ..self }
        }
        fn schedule(&mut self, t: f64) -> Decision {
            self.schedule_step(t, StepPlan::Auto)
        }
        fn schedule_step(&mut self, t: f64, plan: StepPlan) -> Decision {
            let f = self.s.form_batch(t, FormOptions { plan, async_v2: false, stages: 1 });
            let mut completed = Vec::new();
            completed.extend(f.rejected.iter().cloned());
            completed.append(&mut self.done);
            let d = Decision {
                batch: f.entries.iter().map(|(idx, e)| Seq { idx: *idx, num_tokens: e.tokens }).collect(),
                completed,
                num_preempted: f.preempted,
            };
            self.formed = Some(f);
            d
        }
    }

    fn create_test_scheduler() -> Q1 {
        let config = Config::test_default();
        let kv = kv_manager(&config, config.scheduler.kv_cache_capacity, false);
        scheduler_from(config, kv)
    }

    fn create_scheduler_with_policy(policy: &str) -> Q1 {
        let mut config = Config::test_default();
        config.scheduler.policy = policy.parse().unwrap();
        let kv = kv_manager(&config, config.scheduler.kv_cache_capacity, false);
        scheduler_from(config, kv)
    }

    /// Scheduler whose KV holds exactly `blocks` blocks (test model, no
    /// prefix caching).
    fn scheduler_with_blocks(policy: &str, blocks: u64) -> Q1 {
        let mut config = Config::test_default();
        config.scheduler.policy = policy.parse().unwrap();
        let per_block = config.model.kv_storage_bytes(config.scheduler.block_size);
        let kv = kv_manager(&config, blocks * per_block, false);
        scheduler_from(config, kv)
    }

    fn create_test_request(id: &str, prompt: u32, output: u32) -> Request {
        Request::new(id.to_string(), 0, 0.0, prompt, output)
    }

    /// Apply a decision as the engine would: every batch entry computes its
    /// scheduled positions.
    fn apply(scheduler: &mut Q1, _decision: &Decision, time: f64) -> RetiredBatch {
        let f = scheduler.formed.take().expect("apply follows schedule");
        scheduler.s.submit_batch(&f, time);
        let entries: Vec<BatchEntry> = f.entries.into_iter().map(|(_, e)| e).collect();
        let r = scheduler.s.retire_batch(&entries, &[], time);
        scheduler.done.extend(r.completed.iter().cloned());
        r
    }

    fn running_ids(scheduler: &Scheduler) -> Vec<&str> {
        scheduler
            .running()
            .iter()
            .map(|r| r.request_id.as_str())
            .collect()
    }

    /// Review r5 (pp.md §6.5 / §9): a NIXL prefill call of a request with a
    /// 61-token prompt and k = 4 retained outputs, replayed on a prefill
    /// replica, hands off the same KV whether that replica is pipelined
    /// (P = 2, sync V1) or a P' = 1 restart (the pass scheduler): all 65 known
    /// positions are computed as prefill, the internal token is sampled, and
    /// a cold decoder pulls 5 blocks of 16 (the pass path stopped at row 64
    /// and sent 4). Budget 63 chunks the prompt: the last known row runs
    /// alone and is still a prefill row on both paths.
    #[test]
    fn nixl_replay_hands_off_the_same_rows_and_blocks_at_p1_and_in_the_pipeline() {
      for budget in [256u32, 63] {
        let run = |stages: u32| {
            let mut config = Config::test_default();
            config.scheduler.block_size = 16;
            config.scheduler.enable_chunked_prefill = true;
            config.scheduler.long_prefill_token_threshold = 0;
            config.scheduler.max_num_batched_tokens = budget;
            let per_block = config.model.kv_storage_bytes(16);
            let kv = kv_manager(&config, 1000 * per_block, false);
            let mut s = Scheduler::new(config.scheduler, kv);
            let mut r = create_test_request("r", 61, 10);
            r.num_output_tokens = 4;
            r.pd_base = Some(4);
            s.add_request(r);
            let (mut pre, mut all) = (0, 0);
            let mut handed = Vec::new();
            for step in 0..10 {
                let now = f64::from(step);
                let f = s.form_batch(now, FormOptions { plan: StepPlan::Auto, async_v2: false, stages });
                s.submit_batch(&f, now);
                let es: Vec<_> = f.entries.into_iter().map(|(_, e)| e).collect();
                for e in &es {
                    pre += if e.prefill { e.tokens } else { 0 };
                    all += e.tokens;
                }
                s.retire_batch(&es, &[], now + 0.5);
                handed = s.take_handoff_ready();
                if !handed.is_empty() {
                    break;
                }
            }
            assert_eq!(handed.len(), 1);
            // (prefill rows scheduled, rows scheduled, computed at hand-off,
            // outputs at hand-off, content blocks a cold decoder pulls)
            let r = &handed[0];
            (pre, all, r.num_computed_tokens, r.num_output_tokens,
             s.kv_cache_manager().content_blocks_for_tokens(r.num_computed_tokens))
        };
        // The pass path (a P' = 1 restart, or any non-PP prefill replica)
        // and the pipeline (P = 2, sync V1).
        let pass = run(1);
        let pipe = run(2);
        assert_eq!(pipe, (65, 65, 65, 5, 5), "pipeline, budget {budget}");
        assert_eq!(pass, pipe, "pass path (P' = 1) vs pipeline, budget {budget}");
      }
    }

    #[test]
    fn test_scheduler_creation() {
        let scheduler = create_test_scheduler();
        assert_eq!(scheduler.num_running(), 0);
        assert_eq!(scheduler.num_waiting(), 0);
    }

    /// SPOTLAB: patch 13. With boundary state checkpoints a prefix hit needs
    /// the state at its boundary, published by an earlier step: a request
    /// admitted in the step that computes its prefix hits nothing, one in a
    /// later step resumes at the deepest checkpoint; without checkpoints the
    /// same step already hits the content.
    #[test]
    fn boundary_state_hits_wait_for_the_publishing_step() {
        let run = |rows: u32| {
            let config = Config::test_default();
            let mut kv = kv_manager(&config, config.scheduler.kv_cache_capacity, true);
            if rows > 0 {
                kv = kv.with_boundary_state(rows, None);
            }
            let mut s = scheduler_from(config, kv);
            let mut a = create_test_request("a", 64, 4);
            a.prompt_block_hashes = vec![1, 2, 3, 4];
            let mut b = create_test_request("b", 80, 4);
            b.prompt_block_hashes = vec![1, 2, 3, 4, 5];
            s.add_request(a);
            s.add_request(b);
            let d = s.schedule(0.0);
            apply(&mut s, &d, 0.1);
            let same_step = s.running()[1].num_cached_tokens;
            let mut c = create_test_request("c", 96, 4);
            c.prompt_block_hashes = vec![1, 2, 3, 4, 5, 6];
            s.add_request(c);
            let d = s.schedule(0.1);
            apply(&mut s, &d, 0.2);
            let next_step = s.running()[2].num_cached_tokens;
            let stats = s.kv_cache_manager.boundary_state_stats();
            (same_step, next_step, stats.published, stats.restored)
        };

        // a checkpoints 16..64, b adds 80; c resumes at 80 and adds 96.
        assert_eq!(run(2), (0, 80, 6, 1));
        assert_eq!(run(0), (64, 80, 0, 0));
    }

    #[test]
    fn schedule_skip_guard_covers_every_local_mutation_source() {
        let mut scheduler = create_test_scheduler();
        assert!(!scheduler.has_local_work_for_schedule(1.0));

        scheduler
            .waiting
            .push_back(create_test_request("waiting", 16, 1));
        assert!(scheduler.has_local_work_for_schedule(1.0));
        scheduler.waiting.clear();

        scheduler
            .running
            .push(create_test_request("running", 16, 1));
        assert!(scheduler.has_local_work_for_schedule(1.0));
        scheduler.running.clear();

        scheduler
            .pending_transfers
            .push(create_test_request("parked", 16, 1));
        assert!(scheduler.has_local_work_for_schedule(1.0));
        scheduler.pending_transfers.clear();

        scheduler
            .pending_storage
            .push(create_test_request("storage", 16, 1));
        assert!(scheduler.has_local_work_for_schedule(1.0));
        scheduler.pending_storage.clear();

        scheduler
            .rejected
            .push(create_test_request("rejected", 16, 1));
        assert!(scheduler.has_local_work_for_schedule(1.0));
        scheduler.rejected.clear();

        scheduler.prefetch_plans.push(PrefetchPlan {
            fire_at: 2.0,
            hashes: vec![1],
            local_hashes: Vec::new(),
            tokens: 16,
            id: "prefetch".into(),
        });
        assert!(!scheduler.has_local_work_for_schedule(1.0));
        assert!(scheduler.has_local_work_for_schedule(2.0));
    }

    #[test]
    fn test_add_request() {
        let mut scheduler = create_test_scheduler();
        scheduler.add_request(create_test_request("req-1", 100, 50));
        assert_eq!(scheduler.num_waiting(), 1);
    }

    /// Scheduler with one private tier at `bw` bytes/s holding `prefix_hash`
    /// (demoted out of a 4-block HBM), under `source`, pricing recompute at
    /// `recompute_seconds_per_token`.
    fn tiered_scheduler(
        bw: f64,
        source: SourcePolicy,
        recompute_per_token: f64,
    ) -> (Q1, u64) {
        let config = Config::test_default();
        let block_size = config.scheduler.block_size;
        let per_block = config.model.kv_storage_bytes(block_size);
        let kv = kv_manager(&config, 4 * per_block, true).with_private_tiers(&[(
            "host_ram",
            10 * 1024 * 1024 * 1024,
            bw,
        )]);
        let est: RecomputeFn = Box::new(move |_r: &Request, _from: u32, tokens: u32| {
            tokens as f64 * recompute_per_token
        });
        let mut scheduler = scheduler_from(config, kv).with_source(source, Some(est));
        let prefix_hash = 0xCAFE_u64;
        let mgr = &mut scheduler.kv_cache_manager;
        let mut seed = create_test_request("seed", block_size, 1);
        seed.prompt_block_hashes = vec![prefix_hash];
        mgr.allocate_blocks(&mut seed, block_size).unwrap();
        mgr.free_request(&mut seed);
        let mut churn = create_test_request("churn", block_size * 4, 1);
        churn.prompt_block_hashes = vec![0xDEAD_u64, 0xDEAE, 0xDEAF, 0xDEB0];
        mgr.allocate_blocks(&mut churn, block_size * 4).unwrap();
        mgr.free_request(&mut churn);
        let mut probe = create_test_request("probe", block_size + 1, 1);
        probe.prompt_block_hashes = vec![prefix_hash];
        assert!(mgr.num_tiers() == 1 && mgr.peek_prefix_cache(&probe).needs_promotion());
        (scheduler, prefix_hash)
    }

    /// Two external tiers with one cached block in the slower tier. The
    /// stage takes one second and the final host-to-HBM leg half a second.
    fn hicache_scheduler(policy: StoragePrefetchPolicy) -> (Q1, u32, u64) {
        let config = Config::test_default();
        let block_size = config.scheduler.block_size;
        let per_block = config.model.kv_storage_bytes(block_size);
        let kv = kv_manager(&config, 4 * per_block, true).with_private_tiers(&[
            ("host_ram", 16 * per_block, 2.0 * per_block as f64),
            ("nvme", 16 * per_block, per_block as f64),
        ]);
        let scheduler = scheduler_from(config, kv).with_hicache(
            PromoteFill::Through,
            policy,
            LoadOverlap::None,
        );
        let prefix = 0xCAFE_u64;
        scheduler.kv_cache_manager.plant_in_tier_path(1, &[prefix]);
        (scheduler, block_size, prefix)
    }

    /// Three external tiers, so a deepest hit takes two store-to-store legs
    /// before its final HBM load.
    fn deep_hicache_scheduler(policy: StoragePrefetchPolicy) -> (Q1, u32, u64) {
        let config = Config::test_default();
        let block_size = config.scheduler.block_size;
        let per_block = config.model.kv_storage_bytes(block_size);
        let kv = kv_manager(&config, 4 * per_block, true).with_private_tiers(&[
            ("host_ram", 16 * per_block, 4.0 * per_block as f64),
            ("local_ssd", 16 * per_block, 2.0 * per_block as f64),
            ("remote_store", 16 * per_block, per_block as f64),
        ]);
        let scheduler = scheduler_from(config, kv).with_hicache(
            PromoteFill::Through,
            policy,
            LoadOverlap::None,
        );
        let prefix = 0xD00D_u64;
        scheduler.kv_cache_manager.plant_in_tier_path(2, &[prefix]);
        (scheduler, block_size, prefix)
    }

    #[test]
    fn hicache_stages_storage_without_reserving_hbm_then_loads_from_host() {
        let (mut scheduler, block_size, prefix) =
            hicache_scheduler(StoragePrefetchPolicy::WaitComplete {});
        let free = scheduler.kv_cache_manager.num_free_blocks();
        let mut req = create_test_request("req", 2 * block_size, 1);
        req.prompt_block_hashes = vec![prefix, 0xBEEF];
        scheduler.add_request(req);

        assert_eq!(scheduler.pending_storage.len(), 1);
        assert!(scheduler.pending_transfers.is_empty());
        assert_eq!(scheduler.kv_cache_manager.num_free_blocks(), free);
        assert_eq!(scheduler.held_blocks_by_queue(), (0, 0, 0, 0));

        let stage_done = scheduler.earliest_pending_ready(0.0).unwrap();
        assert!((stage_done - 1.0).abs() < 1e-9);
        assert!(scheduler.schedule(stage_done / 2.0).batch.is_empty());
        let decision = scheduler.schedule(stage_done + 1e-9);
        assert!(decision.batch.is_empty());
        assert!(scheduler.pending_storage.is_empty());
        assert_eq!(scheduler.pending_transfers.len(), 1);
        assert_eq!(scheduler.kv_cache_manager.num_free_blocks(), free - 1);

        let hbm_done = scheduler.earliest_pending_ready(stage_done + 1e-9).unwrap();
        assert!((hbm_done - 1.5).abs() < 1e-6);
        let decision = scheduler.schedule(hbm_done + 1e-9);
        assert_eq!(decision.batch.len(), 1);
        assert_eq!(decision.batch[0].num_tokens, block_size);
        assert_eq!(scheduler.running[0].num_computed_tokens, block_size);
    }

    #[test]
    fn hicache_best_effort_and_timeout_abandon_deeper_storage() {
        for (policy, stop_at) in [
            (StoragePrefetchPolicy::BestEffort {}, 0.0),
            // Reaping after the storage flow would otherwise have landed
            // still rejects it because the deadline expired first.
            (StoragePrefetchPolicy::Timeout { seconds: 0.25 }, 1.0),
        ] {
            let (mut scheduler, block_size, prefix) = hicache_scheduler(policy);
            let mut req = create_test_request("req", 2 * block_size, 1);
            req.prompt_block_hashes = vec![prefix, 0xBEEF];
            scheduler.add_request(req);
            assert_eq!(scheduler.pending_storage.len(), 1);

            let decision = scheduler.schedule(stop_at);
            assert!(scheduler.pending_storage.is_empty());
            assert!(scheduler.pending_transfers.is_empty());
            assert_eq!(decision.batch.len(), 1);
            assert_eq!(
                decision.batch[0].num_tokens,
                2 * block_size,
                "the incomplete storage suffix is recomputed"
            );
        }
    }

    #[test]
    fn hicache_timeout_deadline_covers_the_whole_staged_load() {
        let (mut scheduler, block_size, prefix) =
            deep_hicache_scheduler(StoragePrefetchPolicy::Timeout { seconds: 1.25 });
        let mut req = create_test_request("req", 2 * block_size, 1);
        req.prompt_block_hashes = vec![prefix, 0xBEEF];
        scheduler.add_request(req);

        scheduler.schedule(1.0 + 1e-9);
        assert_eq!(scheduler.pending_storage.len(), 1, "second leg started");
        assert_eq!(scheduler.pending_storage[0].ready_at, Some(1.25));

        let decision = scheduler.schedule(1.25);
        assert!(scheduler.pending_storage.is_empty());
        assert_eq!(decision.batch.len(), 1);
        assert_eq!(decision.batch[0].num_tokens, 2 * block_size);
    }

    #[test]
    fn hicache_late_delivery_starts_storage_at_delivery_time() {
        let (mut scheduler, block_size, prefix) =
            hicache_scheduler(StoragePrefetchPolicy::WaitComplete {});
        let mut req = create_test_request("late", 2 * block_size, 1);
        req.prompt_block_hashes = vec![prefix, 0xBEEF];
        scheduler.add_request_at(req, 10.0);

        assert_eq!(scheduler.pending_storage.len(), 1);
        assert!((scheduler.earliest_pending_ready(10.0).unwrap() - 11.0).abs() < 1e-9);
    }

    #[test]
    fn outlook_prefetch_uses_the_same_staged_path() {
        let (mut scheduler, block_size, prefix) =
            hicache_scheduler(StoragePrefetchPolicy::WaitComplete {});
        let free = scheduler.kv_cache_manager.num_free_blocks();
        scheduler.prefetch_plans.push(PrefetchPlan {
            fire_at: 0.0,
            hashes: vec![prefix],
            local_hashes: Vec::new(),
            tokens: block_size,
            id: "pf:staged".into(),
        });

        scheduler.schedule(0.0);
        assert_eq!(scheduler.pending_prefetch_storage.len(), 1);
        assert!(scheduler.prefetches.is_empty());
        assert_eq!(scheduler.kv_cache_manager.num_free_blocks(), free);

        scheduler.schedule(1.0 + 1e-9);
        assert!(scheduler.pending_prefetch_storage.is_empty());
        assert_eq!(scheduler.prefetches.len(), 1);
        assert_eq!(scheduler.kv_cache_manager.num_free_blocks(), free - 1);

        scheduler.schedule(1.5 + 2e-9);
        assert!(scheduler.prefetches.is_empty());
        assert!(scheduler.kv_cache_manager.hbm_contains(prefix));
        assert_eq!(scheduler.kv_cache_manager.num_free_blocks(), free);
        assert_eq!(
            scheduler.kv_cache_manager.prefix_cache_stats().prefetches,
            1
        );
    }

    #[test]
    fn outlook_prefetch_lands_a_demoted_prefix_before_its_re_entry() {
        use crate::config::PrefetchPolicy;
        use crate::request::SessionStep;
        let config = Config::test_default();
        let block_size = config.scheduler.block_size;
        let per_block = config.model.kv_storage_bytes(block_size);
        // 4 HBM blocks; a tier at 1 block/s so a 2-block prefix takes 2 s
        // to promote (private tier: write is free, blocks land instantly).
        let bw = per_block as f64;
        let build = |prefetch: PrefetchPolicy| {
            let kv = kv_manager(&config, 4 * per_block, true).with_private_tiers(&[(
                "host_ram",
                10 * 1024 * 1024 * 1024,
                bw,
            )]);
            scheduler_from(config.clone(), kv).with_prefetch(prefetch)
        };
        // A two-block session step whose successor arrives 10 s after it
        // completes and reuses both blocks.
        let step = |id: &str| {
            let mut r = create_test_request(id, block_size * 2, 1);
            r.prompt_block_hashes = vec![0xA1, 0xA2];
            r.session = Some(Box::new(SessionStep {
                session: 0,
                step: 0,
                gap: 0.0,
                shared_tokens: 0,
                shared_prefill_tokens: 0,
                shared_decode_tokens: 0,
                kind: None,
                parent_bytes_written: None,
                reuse_distance_bytes: None,
                parent_bytes_touched: None,
                reuse_touched_bytes: None,
                next_gap: Some(10.0),
                next_shared_tokens: block_size * 2,
            }));
            r
        };
        // Run the step to completion at t=0..1: prefill both blocks, one
        // decode token, finished.
        let mut s = build(PrefetchPolicy::Outlook { lead: 0.0 });
        s.add_request(step("a0"));
        let d = s.schedule(0.0);
        assert_eq!(d.batch.len(), 1);
        // Convergence: a0 finishes (and its session's re-entry clock
        // starts) when the pass retires, at t=1.
        apply(&mut s, &d, 1.0);
        let d = s.schedule(1.0);
        assert_eq!(d.completed.len(), 1, "a0 done at t=1");
        // Plan: re-entry at 11, transfer 2 s → fire at 9.
        assert_eq!(s.next_prefetch_at(), Some(9.0));
        // Churn pushes both blocks out to the tier (write_back).
        let mut churn = create_test_request("churn", block_size * 4, 1);
        churn.prompt_block_hashes = vec![0xC1, 0xC2, 0xC3, 0xC4];
        s.add_request(churn);
        let d = s.schedule(2.0);
        apply(&mut s, &d, 2.5);
        let d = s.schedule(3.0);
        assert_eq!(d.completed.len(), 1);
        let g = s.kv_cache_manager.memory().unwrap().0.clone();
        assert!(g.lock().unwrap().holds_hash(0, 0xA1) && g.lock().unwrap().holds_hash(0, 0xA2));
        assert!(!s.kv_cache_manager.hbm_contains(0xA1));
        // Before 9 nothing starts; at 9 the prefetch goes out.
        s.schedule(8.0);
        assert_eq!(s.kv_cache_manager.prefix_cache_stats().prefetches, 0);
        s.schedule(9.0);
        assert_eq!(s.kv_cache_manager.prefix_cache_stats().prefetches, 1);
        assert_eq!(
            s.kv_cache_manager.prefix_cache_stats().prefetch_tokens,
            u64::from(block_size) * 2
        );
        assert_eq!(s.prefetches.len(), 1);
        assert_eq!(s.next_prefetch_at(), None);
        // It lands at 11: both blocks back in HBM, free and hittable.
        s.schedule(11.0 + 1e-9);
        assert!(s.prefetches.is_empty());
        assert!(s.kv_cache_manager.hbm_contains(0xA1) && s.kv_cache_manager.hbm_contains(0xA2));
        assert_eq!(s.kv_cache_manager.num_free_blocks(), 4);
        // The re-entry hits HBM: admitted straight in with the prefix cached.
        let mut a1 = create_test_request("a1", block_size * 3, 1);
        a1.prompt_block_hashes = vec![0xA1, 0xA2, 0xA3];
        s.add_request(a1);
        let d = s.schedule(11.5);
        assert_eq!(d.batch.len(), 1);
        assert_eq!(
            d.batch[0].num_tokens, block_size,
            "only the novel block computes"
        );
        assert!(s.pending_transfers.is_empty());

        // Without prefetch the same re-entry parks on a promotion.
        let mut s = build(PrefetchPolicy::None {});
        s.add_request(step("a0"));
        let d = s.schedule(0.0);
        apply(&mut s, &d, 0.5);
        s.schedule(1.0);
        assert_eq!(s.next_prefetch_at(), None);
        let mut churn = create_test_request("churn", block_size * 4, 1);
        churn.prompt_block_hashes = vec![0xC1, 0xC2, 0xC3, 0xC4];
        s.add_request(churn);
        let d = s.schedule(2.0);
        apply(&mut s, &d, 2.5);
        s.schedule(3.0);
        s.schedule(9.0);
        let mut a1 = create_test_request("a1", block_size * 3, 1);
        a1.prompt_block_hashes = vec![0xA1, 0xA2, 0xA3];
        s.add_request(a1);
        let d = s.schedule(11.5);
        assert!(d.batch.is_empty());
        assert_eq!(s.pending_transfers.len(), 1);
    }

    #[test]
    fn a_context_larger_than_the_kv_cache_is_rejected_not_queued() {
        let config = Config::test_default();
        let block_size = config.scheduler.block_size;
        let mut s = scheduler_with_blocks("fcfs", 4);
        // 4 blocks: a prompt of 3 blocks + 1 output block fits exactly...
        s.add_request(create_test_request("fits", block_size * 3, block_size));
        assert_eq!(s.num_waiting(), 1);
        // ...one more output token would need a fifth block: refused.
        s.add_request(create_test_request(
            "too_big",
            block_size * 3,
            block_size + 2,
        ));
        assert_eq!(s.num_waiting(), 1);
        let d = s.schedule(0.0);
        assert_eq!(d.completed.len(), 1);
        assert!(d.completed[0].rejected);
        assert_eq!(d.completed[0].request_id, "too_big");
        assert_eq!(d.completed[0].num_output_tokens, 0);
        assert_eq!(d.batch.len(), 1, "the fitting request runs");
        assert!(s.schedule(1.0).completed.iter().all(|r| !r.rejected));
    }

    #[test]
    fn a_second_promotion_reserves_only_beyond_the_prefix_already_held() {
        // HBM of 4 blocks, one private tier. A request whose prompt is
        // [A, B, C] finds A in the tier, promotes it, and by the time it is
        // re-admitted B has been backed too (a sibling wrote it): the second
        // reservation must cover B only, not A again — with one other block
        // held, A's block plus B's landing block leave exactly one free.
        let config = Config::test_default();
        let bs = config.scheduler.block_size;
        let per_block = config.model.kv_storage_bytes(bs);
        let kv = kv_manager(&config, 4 * per_block, true).with_private_tiers(&[(
            "host_ram",
            10 * 1024 * 1024 * 1024,
            per_block as f64, // one block per second
        )]);
        let mut s = scheduler_from(config, kv);
        let (a, b, c) = (0xA_u64, 0xB_u64, 0xC_u64);
        {
            let mgr = &mut s.kv_cache_manager;
            let mut seed = create_test_request("seed", bs, 1);
            seed.prompt_block_hashes = vec![a];
            mgr.allocate_blocks(&mut seed, bs).unwrap();
            mgr.free_request(&mut seed);
            let mut churn = create_test_request("churn", bs * 4, 1);
            churn.prompt_block_hashes = vec![0xD1, 0xD2, 0xD3, 0xD4];
            mgr.allocate_blocks(&mut churn, bs * 4).unwrap();
            mgr.free_request(&mut churn);
            assert!(mgr.memory().unwrap().0.lock().unwrap().holds_hash(0, a));
        }
        // A one-block request that keeps decoding holds a block throughout.
        s.add_request(create_test_request("hold", 1, bs - 1));
        let mut req = create_test_request("req", bs * 3, 1);
        req.prompt_block_hashes = vec![a, b, c];
        s.add_request(req);
        let d = s.schedule(0.0);
        assert_eq!(d.batch.len(), 1, "hold runs; req parks on A's promotion");
        assert_eq!(s.pending_transfers.len(), 1);
        assert_eq!(s.pending_transfers[0].num_cached_tokens, bs);
        // B lands in the tier while A is in flight.
        s.kv_cache_manager.plant_in_tier_path(0, &[a, b]);
        // A lands: req is re-admitted, sees B in the tier, and parks again
        // — reserving one block for B (free: 4 − hold − A − B = 1).
        let ready = s.earliest_pending_ready(0.0).unwrap();
        apply(&mut s, &d, ready / 2.0);
        let d = s.schedule(ready + 1e-9);
        assert_eq!(s.pending_transfers.len(), 1);
        let r = &s.pending_transfers[0];
        assert_eq!(r.request_id, "req");
        assert_eq!(r.num_cached_tokens, 2 * bs);
        assert_eq!(r.kv_blocks.len(), 2, "A's block plus B's landing block");
        assert_eq!(s.kv_cache_manager.num_free_blocks(), 1);
        assert_eq!(d.batch.len(), 1);
    }

    #[test]
    fn a_promotion_starts_only_when_the_whole_prompt_would_fit() {
        // HBM of 3 blocks; two 3-block requests each find their first block
        // in the tier. Promoting both would park two landings that can
        // never both run; the second waits (no landing block held) until
        // the first has run.
        let config = Config::test_default();
        let bs = config.scheduler.block_size;
        let per_block = config.model.kv_storage_bytes(bs);
        let kv = kv_manager(&config, 3 * per_block, true).with_private_tiers(&[(
            "host_ram",
            10 * 1024 * 1024 * 1024,
            per_block as f64,
        )]);
        let mut s = scheduler_from(config, kv);
        s.kv_cache_manager.plant_in_tier(0, 0xA1);
        s.kv_cache_manager.plant_in_tier(0, 0xA2);
        let mut x1 = create_test_request("x1", bs * 3, 1);
        x1.prompt_block_hashes = vec![0xA1, 0xB1, 0xC1];
        let mut x2 = create_test_request("x2", bs * 3, 1);
        x2.prompt_block_hashes = vec![0xA2, 0xB2, 0xC2];
        s.add_request(x1);
        s.add_request(x2);
        let d = s.schedule(0.0);
        assert!(d.batch.is_empty());
        assert_eq!(
            s.pending_transfers.len(),
            1,
            "x1 promotes; x2 would not fit"
        );
        assert_eq!(s.pending_transfers[0].request_id, "x1");
        assert_eq!(s.waiting().len(), 1);
        assert!(s.waiting()[0].kv_blocks.is_empty());
        assert_eq!(s.kv_cache_manager.num_free_blocks(), 2);
        let ready = s.earliest_pending_ready(0.0).unwrap();
        let d = s.schedule(ready + 1e-9);
        assert_eq!(d.batch.len(), 1);
        assert_eq!(running_ids(&s), vec!["x1"]);
        assert_eq!(s.num_preemptions(), 0);
        // x1 finishes; x2 promotes its first block and runs in turn.
        apply(&mut s, &d, ready + 1.0);
        let d = s.schedule(ready + 1.5);
        assert_eq!(d.completed.len(), 1);
        assert_eq!(s.pending_transfers.len(), 1);
        assert_eq!(s.pending_transfers[0].request_id, "x2");
    }

    #[test]
    fn a_promotion_at_the_head_takes_back_kv_held_by_waiting_promotions() {
        // HBM of 4 blocks, one private tier. `run` (1-block prompt, long
        // output) is running and grows to 3 blocks; `held` (prompt [0x10, 0x11, 0x12],
        // P in the tier) promotes 0x10 while its prompt still fits, lands, and
        // waits holding its first block because the other two do not fit. Then `old`
        // returns to the head of the queue the way a preempted request does:
        // no blocks, its prefix [A] in the tier (write-through), ahead of
        // `held`. `run` completes. `old` needs 4 blocks with 3 free; nothing
        // runs and nothing is in flight, so no block will free itself: it
        // takes back `held`'s landing block and promotes, rather than stall.
        let config = Config::test_default();
        let bs = config.scheduler.block_size;
        let per_block = config.model.kv_storage_bytes(bs);
        let kv = kv_manager(&config, 4 * per_block, true).with_private_tiers(&[(
            "host_ram",
            10 * 1024 * 1024 * 1024,
            per_block as f64,
        )]);
        let mut s = scheduler_from(config, kv);
        s.kv_cache_manager.plant_in_tier(0, 0xA);
        s.kv_cache_manager.plant_in_tier(0, 0x10);
        s.add_request(create_test_request("run", 1, 3 * bs));
        let d = s.schedule(0.0);
        assert_eq!(running_ids(&s), vec!["run"]);
        apply(&mut s, &d, 0.5);
        let mut held = create_test_request("held", bs * 3, 1);
        held.prompt_block_hashes = vec![0x10, 0x11, 0x12];
        s.add_request(held);
        let d = s.schedule(1.0);
        assert_eq!(
            s.pending_transfers.len(),
            1,
            "3 free ≥ 3-block prompt: promote"
        );
        let ready = s.earliest_pending_ready(1.0).unwrap();
        let mut t = 1.0;
        let mut d = d;
        while s.kv_cache_manager.num_free_blocks() > 0 {
            apply(&mut s, &d, t);
            t += 1e-3;
            d = s.schedule(t);
            assert!(t < ready, "run fills the free blocks before 0x10 lands");
        }
        apply(&mut s, &d, ready);
        let d = s.schedule(ready + 1e-9);
        assert_eq!(s.waiting().len(), 1);
        assert_eq!(
            s.waiting()[0].kv_blocks.len(),
            1,
            "held landed its first block, cannot run"
        );
        assert_eq!(s.kv_cache_manager.num_free_blocks(), 0);
        // `old` returns to the head with no blocks and its prefix in the tier.
        let mut old = create_test_request("old", bs * 4, 1);
        old.prompt_block_hashes = vec![0xA, 0xB, 0xC, 0xD];
        old.arrival_time = 0.0;
        s.waiting.push_front(old);
        // `run` finishes its output and frees its 3 blocks.
        let mut t = ready + 1e-9;
        let mut d = d;
        while running_ids(&s) == vec!["run"] {
            apply(&mut s, &d, t);
            t += 1e-3;
            d = s.schedule(t);
            assert!(t < ready + 10.0, "run completes");
        }
        assert!(
            s.pending_transfers.iter().any(|r| r.request_id == "old"),
            "old took back held's landing block and promoted A (pending {:?}, running {:?})",
            s.pending_transfers
                .iter()
                .map(|r| r.request_id.clone())
                .collect::<Vec<_>>(),
            running_ids(&s)
        );
        assert_eq!(s.num_preemptions(), 1, "held gave up its landing block");
        // Both complete: A lands, old runs; held re-promotes or recomputes.
        let mut done = Vec::new();
        while done.len() < 2 {
            let next = match s.earliest_pending_ready(t) {
                Some(r) if r > t => r,
                _ => t + 1e-3,
            };
            apply(&mut s, &d, next);
            t = next;
            d = s.schedule(t + 1e-9);
            done.extend(d.completed.iter().map(|c| c.request_id.clone()));
            assert!(t < ready + 60.0, "no stall: done {done:?}");
        }
        assert_eq!(done.len(), 2);
    }

    #[test]
    fn a_growing_request_takes_back_kv_held_by_waiting_promotions() {
        // HBM of 4 blocks. `run` (1-block prompt, long output) is running.
        // `held` (prompt [A, B, C], A in the tier) promotes A while the
        // whole prompt still fits, then `run` grows into the free blocks;
        // when `held` lands it cannot get B and C and waits holding A's
        // block. `run` needs one more block with none free: it takes back
        // `held`'s landing block (the tier copy stays) and is not preempted.
        let config = Config::test_default();
        let bs = config.scheduler.block_size;
        let per_block = config.model.kv_storage_bytes(bs);
        let kv = kv_manager(&config, 4 * per_block, true).with_private_tiers(&[(
            "host_ram",
            10 * 1024 * 1024 * 1024,
            per_block as f64,
        )]);
        let mut s = scheduler_from(config, kv);
        s.kv_cache_manager.plant_in_tier(0, 0xA);
        s.add_request(create_test_request("run", 1, 4 * bs));
        let d = s.schedule(0.0);
        assert_eq!(running_ids(&s), vec!["run"]);
        apply(&mut s, &d, 0.5);
        let mut held = create_test_request("held", bs * 3, 1);
        held.prompt_block_hashes = vec![0xA, 0xB, 0xC];
        s.add_request(held);
        let d = s.schedule(1.0);
        assert_eq!(
            s.pending_transfers.len(),
            1,
            "3 free ≥ 3-block prompt: promote"
        );
        assert_eq!(s.kv_cache_manager.num_free_blocks(), 2);
        // `run` decodes across two block boundaries before A lands.
        let ready = s.earliest_pending_ready(1.0).unwrap();
        let mut t = 1.0;
        let mut d = d;
        while s.kv_cache_manager.num_free_blocks() > 0 {
            apply(&mut s, &d, t);
            t += 1e-3;
            d = s.schedule(t);
            assert!(t < ready, "run fills the free blocks before A lands");
        }
        assert_eq!(s.pending_transfers.len(), 1);
        // A lands: `held` cannot take B and C; it waits holding A's block.
        apply(&mut s, &d, ready);
        let mut d = s.schedule(ready + 1e-9);
        assert_eq!(s.waiting().len(), 1);
        assert_eq!(s.waiting()[0].kv_blocks.len(), 1);
        assert_eq!(s.kv_cache_manager.num_free_blocks(), 0);
        // `run` keeps decoding until it needs another block: it takes it
        // from `held` rather than preempting itself.
        let mut t = ready + 1e-9;
        for _ in 0..(bs + 1) {
            apply(&mut s, &d, t);
            t += 1e-3;
            d = s.schedule(t);
            assert_eq!(running_ids(&s), vec!["run"], "run is never preempted");
        }
        assert!(
            s.waiting()[0].kv_blocks.is_empty(),
            "held gave up its landing block"
        );
        assert_eq!(s.waiting()[0].num_computed_tokens, 0);
        assert!(s.running()[0].kv_blocks.len() >= 4);
    }

    #[test]
    fn min_time_recomputes_a_slow_fetch_and_promotes_a_fast_one() {
        let config = Config::test_default();
        let block_size = config.scheduler.block_size;
        let per_block = config.model.kv_storage_bytes(block_size) as f64;
        // Recompute at 1 ms/token: a block takes block_size ms.
        let recompute = 1e-3;
        // Slow tier: the block's bytes take 10× longer than recomputing.
        let slow = per_block / (10.0 * recompute * block_size as f64);
        let (mut s, h) = tiered_scheduler(slow, SourcePolicy::MinTime {}, recompute);
        let mut req = create_test_request("req", block_size * 2, 1);
        req.prompt_block_hashes = vec![h, 0xBEEF_u64];
        s.add_request(req);
        let d = s.schedule(0.0);
        assert_eq!(d.batch.len(), 1, "admitted straight into the batch");
        assert!(
            s.pending_transfers.is_empty(),
            "nothing parked on a transfer"
        );
        assert_eq!(
            d.batch[0].num_tokens,
            block_size * 2,
            "whole prompt recomputed"
        );
        let st = s.kv_cache_manager.prefix_cache_stats();
        assert_eq!(
            (st.recomputed, st.recomputed_tokens),
            (1, block_size as u64)
        );
        assert!(s.kv_cache_manager.num_tiers() == 1);
        // The tier keeps its copy.
        assert!(s
            .kv_cache_manager
            .memory()
            .unwrap()
            .0
            .lock()
            .unwrap()
            .holds_hash(0, h));

        // Fast tier: 10× faster than recomputing → promote as before.
        let fast = per_block * 10.0 / (recompute * block_size as f64);
        let (mut s, h) = tiered_scheduler(fast, SourcePolicy::MinTime {}, recompute);
        let mut req = create_test_request("req", block_size * 2, 1);
        req.prompt_block_hashes = vec![h, 0xBEEF_u64];
        s.add_request(req);
        let d = s.schedule(0.0);
        assert!(d.batch.is_empty());
        assert_eq!(s.pending_transfers.len(), 1);
        assert_eq!(s.kv_cache_manager.prefix_cache_stats().recomputed, 0);

        // `promote` ignores the comparison: even the slow tier is fetched.
        let (mut s, h) = tiered_scheduler(slow, SourcePolicy::Promote {}, recompute);
        let mut req = create_test_request("req", block_size * 2, 1);
        req.prompt_block_hashes = vec![h, 0xBEEF_u64];
        s.add_request(req);
        let d = s.schedule(0.0);
        assert!(d.batch.is_empty());
        assert_eq!(s.pending_transfers.len(), 1);
    }

    #[test]
    fn test_waiting_on_transfer_then_promoted() {
        let config = Config::test_default();
        let block_size = config.scheduler.block_size;
        let per_block = config.model.kv_storage_bytes(block_size);
        // Four HBM blocks, so a churn allocation can push the seeded prefix
        // out to host RAM (recycling is LRU: only a full HBM evicts).
        let kv = kv_manager(&config, 4 * per_block, true).with_private_tiers(&[(
            "host_ram",
            10 * 1024 * 1024 * 1024,
            1e9,
        )]);
        let mut scheduler = scheduler_from(config, kv);

        // Seed the host-RAM tier: allocate then free a block carrying our
        // prefix hash, then fill HBM with other content so `prefix_hash` is
        // demoted into host RAM. Free the churn again so HBM has room.
        let prefix_hash = 0xCAFE_u64;
        let mgr = &mut scheduler.kv_cache_manager;
        let mut seed = create_test_request("seed", block_size, 1);
        seed.prompt_block_hashes = vec![prefix_hash];
        mgr.allocate_blocks(&mut seed, block_size).unwrap();
        mgr.free_request(&mut seed);
        let mut churn = create_test_request("churn", block_size * 4, 1);
        churn.prompt_block_hashes = vec![0xDEAD_u64, 0xDEAE, 0xDEAF, 0xDEB0];
        mgr.allocate_blocks(&mut churn, block_size * 4).unwrap();
        mgr.free_request(&mut churn);

        // A request whose prompt starts with the prefix hash.
        let mut req = create_test_request("req", block_size * 2, 1);
        req.prompt_block_hashes = vec![prefix_hash, 0xBEEF_u64];
        scheduler.add_request(req);

        // t=0: host-RAM hit; parked in pending_transfers, not running.
        let decision = scheduler.schedule(0.0);
        assert!(decision.batch.is_empty());
        assert_eq!(scheduler.num_waiting(), 1); // parked requests count as waiting
        assert_eq!(scheduler.pending_transfers.len(), 1);
        let ready_at = scheduler.earliest_pending_ready(0.0).unwrap();
        assert!(ready_at > 0.0);

        // Before the transfer completes: still pending.
        let decision = scheduler.schedule(ready_at / 2.0);
        assert!(decision.batch.is_empty());
        assert_eq!(scheduler.pending_transfers.len(), 1);

        // After it completes, the request promotes back and runs from the
        // cached prefix.
        let decision = scheduler.schedule(ready_at + 1e-9);
        assert_eq!(scheduler.pending_transfers.len(), 0);
        assert_eq!(decision.batch.len(), 1);
        assert_eq!(scheduler.num_running(), 1);
        assert_eq!(scheduler.running()[0].num_computed_tokens, block_size);
        assert_eq!(decision.batch[0].num_tokens, block_size);
    }

    #[test]
    fn test_concurrent_same_prefix_join_one_transfer() {
        let config = Config::test_default();
        let block_size = config.scheduler.block_size;
        let per_block = config.model.kv_storage_bytes(block_size);
        // Constrained HBM so a model that didn't share the prefix block would
        // fail: one shared prefix block plus one private block per request.
        let kv = kv_manager(&config, 4 * per_block, true).with_private_tiers(&[(
            "host_ram",
            16 * per_block,
            1e9,
        )]);
        let mut scheduler = scheduler_from(config, kv);

        // Pre-warm the prefix into host RAM.
        let prefix_hash = 0xABCDu64;
        {
            let mgr = &mut scheduler.kv_cache_manager;
            let mut seed = create_test_request("seed", block_size, 1);
            seed.prompt_block_hashes = vec![prefix_hash];
            mgr.allocate_blocks(&mut seed, block_size).unwrap();
            mgr.free_request(&mut seed);
            // Fill all four HBM blocks so the seed is evicted (LRU recycles
            // the oldest free block, so only a full HBM demotes).
            let mut churn = create_test_request("churn", block_size * 4, 1);
            churn.prompt_block_hashes = vec![0xDEAD, 0xBEEF, 0xF00D, 0xFACE];
            mgr.allocate_blocks(&mut churn, block_size * 4).unwrap();
            mgr.free_request(&mut churn);
        }

        for i in 0..3 {
            let mut req = create_test_request(&format!("req-{i}"), block_size * 2, 1);
            req.prompt_block_hashes = vec![prefix_hash, 0x1000 + i as u64];
            scheduler.add_request(req);
        }

        // First tick: leader starts the transfer; followers join it and
        // reference the same landing block.
        let _ = scheduler.schedule(0.0);
        assert_eq!(scheduler.pending_transfers.len(), 3);
        // One landing block shared by reference: 4 − 1 = 3 free.
        for r in scheduler.pending_transfers.iter() {
            assert_eq!(r.kv_blocks.len(), 1);
        }
        assert_eq!(scheduler.kv_cache_manager().num_free_blocks(), 3);

        let _ = scheduler.schedule(10.0);
        assert_eq!(scheduler.pending_transfers.len(), 0);
        assert_eq!(scheduler.num_running(), 3);
        // Each request holds the shared prefix block plus its own second
        // block: 1 shared + 3 private = all four.
        assert!(scheduler.running().iter().all(|r| r.kv_blocks.len() == 2));
        assert_eq!(scheduler.kv_cache_manager().num_free_blocks(), 0);
    }

    #[test]
    fn test_hbm_prefix_hit_skips_cached_compute() {
        let config = Config::test_default();
        let bs = config.scheduler.block_size;
        let kv = kv_manager(&config, config.scheduler.kv_cache_capacity, true);
        let mut scheduler = scheduler_from(config, kv);

        let mut a = create_test_request("a", 4 * bs, 10);
        a.prompt_block_hashes = vec![1, 2, 3, 4];
        scheduler.add_request(a);
        let d = scheduler.schedule(0.0);
        assert_eq!(d.batch[0].num_tokens, 4 * bs);
        apply(&mut scheduler, &d, 1.0);

        // b shares a's first three blocks: it computes only its last block.
        let mut b = create_test_request("b", 4 * bs, 10);
        b.prompt_block_hashes = vec![1, 2, 3, 9];
        scheduler.add_request(b);
        let d = scheduler.schedule(1.0);
        let b_entry = d.batch.iter().find(|s| s.idx == 1).unwrap();
        assert_eq!(b_entry.num_tokens, bs);
        assert_eq!(scheduler.running()[1].num_computed_tokens, 3 * bs);
        assert_eq!(scheduler.running()[1].num_cached_tokens, 3 * bs);
        let stats = scheduler.kv_cache_manager().prefix_cache_stats();
        assert_eq!((stats.hits, stats.misses), (1, 1));

        // c is identical to a: a fully cached prompt still computes its
        // last block (the logits need a forward pass).
        let mut c = create_test_request("c", 4 * bs, 10);
        c.prompt_block_hashes = vec![1, 2, 3, 4];
        scheduler.add_request(c);
        let d = scheduler.schedule(2.0);
        let c_entry = d.batch.iter().find(|s| s.idx == 2).unwrap();
        assert_eq!(c_entry.num_tokens, bs);
        assert_eq!(scheduler.running()[2].num_computed_tokens, 3 * bs);
    }

    #[test]
    fn test_admission_shares_held_prefix_blocks() {
        // KV holds exactly 6 blocks. `a` (4 prompt blocks + 1 for its first
        // decode step) is running; `b` shares a's first three blocks and
        // needs one fresh block. vLLM admits it: hits on blocks a holds cost
        // nothing, and one block is free.
        let config = Config::test_default();
        let bs = config.scheduler.block_size;
        let per_block = config.model.kv_storage_bytes(bs);
        let kv = kv_manager(&config, 6 * per_block, true);
        let mut scheduler = scheduler_from(config, kv);

        let mut a = create_test_request("a", 4 * bs, 10);
        a.prompt_block_hashes = vec![1, 2, 3, 4];
        scheduler.add_request(a);
        let d = scheduler.schedule(0.0);
        apply(&mut scheduler, &d, 1.0);
        assert_eq!(scheduler.kv_cache_manager().num_free_blocks(), 2);

        let mut b = create_test_request("b", 4 * bs, 10);
        b.prompt_block_hashes = vec![1, 2, 3, 9];
        scheduler.add_request(b);
        let d = scheduler.schedule(1.0);
        assert_eq!(running_ids(&scheduler), vec!["a", "b"]);
        let b_entry = d.batch.iter().find(|s| s.idx == 1).unwrap();
        assert_eq!(b_entry.num_tokens, bs);
        assert_eq!(scheduler.kv_cache_manager().num_free_blocks(), 0);
    }

    #[test]
    fn test_schedule_single_request() {
        let mut scheduler = create_test_scheduler();
        scheduler.add_request(create_test_request("req-1", 16, 10));
        let decision = scheduler.schedule(0.0);
        assert_eq!(decision.batch.len(), 1);
        assert_eq!(decision.batch[0].num_tokens, 16);
        assert_eq!(scheduler.num_running(), 1);
        assert_eq!(scheduler.num_waiting(), 0);
    }

    #[test]
    fn test_schedule_multiple_requests() {
        let mut scheduler = create_test_scheduler();
        scheduler.add_request(create_test_request("req-1", 16, 10));
        scheduler.add_request(create_test_request("req-2", 16, 10));
        let decision = scheduler.schedule(0.0);
        assert_eq!(decision.batch.len(), 2);
        assert_eq!(scheduler.num_running(), 2);
    }

    #[test]
    fn test_prefill_then_decode_then_completion() {
        let mut scheduler = create_test_scheduler();
        scheduler.add_request(create_test_request("req-1", 16, 3));
        // Prefill pass: 16 positions, yields token 1.
        let d = scheduler.schedule(0.0);
        assert_eq!(d.batch[0].num_tokens, 16);
        apply(&mut scheduler, &d, 1.0);
        assert_eq!(scheduler.running()[0].num_output_tokens, 1);
        // Two decode passes finish it (3 tokens total).
        let d = scheduler.schedule(1.0);
        assert_eq!(d.batch[0].num_tokens, 1);
        apply(&mut scheduler, &d, 2.0);
        let d = scheduler.schedule(2.0);
        assert_eq!(d.batch[0].num_tokens, 1);
        // Convergence (commit at retirement): reaped when its last pass
        // retires, blocks freed then (the legacy pass reaped it at the next
        // pass).
        let free_before = scheduler.kv_cache_manager().num_free_blocks();
        let r = apply(&mut scheduler, &d, 3.0);
        assert_eq!(r.completed.len(), 1);
        assert!(r.completed[0].is_finished());
        assert_eq!(scheduler.num_running(), 0);
        assert!(scheduler.kv_cache_manager().num_free_blocks() > free_before);
        let d = scheduler.schedule(3.0);
        assert_eq!(d.completed.len(), 1, "reported at the next pass");
    }

    #[test]
    fn test_speculative_verify_width_and_trim() {
        let mut scheduler = create_test_scheduler();
        scheduler.add_request(create_test_request("req-1", 16, 4));
        let d = scheduler.schedule(0.0);
        apply(&mut scheduler, &d, 1.0);
        // Plan a 5-token draft: the verify width is 1 + 5, not capped by
        // the three positions still needed (SPOTLAB: patch 16 (spec): the
        // commit is capped instead).
        scheduler.set_draft_plans(&[(5, None)]);
        let d = scheduler.schedule(1.0);
        assert_eq!(d.batch[0].num_tokens, 6);
    }

    #[test]
    fn test_preemption_fcfs_takes_last() {
        let mut scheduler = create_test_scheduler();
        scheduler.add_request(create_test_request("req-1", 16, 10));
        scheduler.add_request(create_test_request("req-2", 16, 10));
        scheduler.schedule(0.0);
        assert_eq!(scheduler.select_preemption_victim(0), Some(1));
        assert_eq!(scheduler.select_preemption_victim(1), Some(1));
        assert_eq!(scheduler.select_preemption_victim(2), None);
    }

    #[test]
    fn test_preemption_recomputes_and_requeues_at_head() {
        // 6 blocks; block_size 16. a: 32-token prompt (2 blocks), b: 32
        // (2 blocks). Both at a block boundary after prefill+1 decode... use
        // 31-token prompts so the prefill pass fills two blocks exactly at
        // computed=32 after the first decode.
        let mut scheduler = scheduler_with_blocks("fcfs", 5);
        scheduler.add_request(create_test_request("a", 32, 10));
        scheduler.add_request(create_test_request("b", 32, 10));
        scheduler.add_request(create_test_request("late", 16, 10));
        let d = scheduler.schedule(0.0); // a, b prefill (4 blocks); late waits
        assert_eq!(d.batch.len(), 3); // 4 + 1 blocks fit
        apply(&mut scheduler, &d, 1.0);
        // Everyone at a block boundary needing a new block; 0 free.
        assert_eq!(scheduler.kv_cache_manager().num_free_blocks(), 0);
        let d = scheduler.schedule(1.0);
        // FCFS preempts from the end until the cursor fits: `late` (idx 2)
        // is preempted for a; then b (idx 1) needs a block, none free ->
        // preempts itself. a runs alone.
        assert_eq!(d.num_preempted, 2);
        assert_eq!(d.batch.len(), 1);
        assert_eq!(running_ids(&scheduler), vec!["a"]);
        assert_eq!(scheduler.num_preemptions(), 2);
        // Preempted requests are at the head of the waiting queue, in the
        // order they were preempted, with their KV gone but tokens kept.
        let head = scheduler.waiting.front().unwrap();
        assert_eq!(head.request_id, "b");
        assert_eq!(head.num_computed_tokens, 0);
        assert_eq!(head.num_output_tokens, 1);
        assert!(head.kv_blocks.is_empty());
        assert_eq!(head.num_preemptions, 1);
        assert!(head.is_prefill());
        // Nothing new is admitted in a pass that preempted.
        assert_eq!(scheduler.num_waiting(), 2);
    }

    #[test]
    fn test_preemption_victim_never_precedes_cursor() {
        // Regression: a length policy must not evict a request already
        // recorded in the batch (indices would shift). SIF's victim is the
        // longest prompt, which we admit first so it sits at index 0.
        let mut scheduler = scheduler_with_blocks("sif", 12);
        scheduler.add_request(create_test_request("A", 64, 100));
        let d = scheduler.schedule(0.0);
        apply(&mut scheduler, &d, 0.5);
        scheduler.add_request(create_test_request("B", 32, 100));
        scheduler.add_request(create_test_request("C", 32, 100));
        let d = scheduler.schedule(0.5);
        apply(&mut scheduler, &d, 1.0);
        assert_eq!(running_ids(&scheduler), vec!["A", "B", "C"]);
        let d = scheduler.schedule(1.0);
        apply(&mut scheduler, &d, 1.5);
        // A=66 (5 blocks), B=C=33 (3 blocks each): 11 used, 1 free.
        assert_eq!(scheduler.kv_cache_manager().num_free_blocks(), 1);
        for r in scheduler.running.iter_mut() {
            r.record_generated_tokens(15, 2.0);
        }
        // A=81, B=C=48: everyone's next position opens a new block. A takes
        // the last free one; B must preempt. SIF's longest prompt is A (idx
        // 0, already in the batch) — the victim must be chosen at >= idx 1.
        let d = scheduler.schedule(2.0);
        assert!(!running_ids(&scheduler).contains(&"C"));
        assert_eq!(running_ids(&scheduler), vec!["A", "B"]);
        let mut idxs: Vec<usize> = d.batch.iter().map(|s| s.idx).collect();
        idxs.dedup();
        assert_eq!(idxs.len(), d.batch.len(), "no duplicate batch indices");
        assert!(d.batch.iter().all(|s| s.idx < scheduler.num_running()));
        assert!(d.num_preempted >= 1);
    }

    #[test]
    fn test_sof_selection() {
        let mut scheduler = create_scheduler_with_policy("sof");
        scheduler.add_request(create_test_request("req-long", 16, 100));
        scheduler.add_request(create_test_request("req-short", 16, 10));
        scheduler.add_request(create_test_request("req-medium", 16, 50));
        let idx = scheduler.select_next_waiting_request();
        assert_eq!(scheduler.waiting[idx].max_output_tokens, 10);
    }

    #[test]
    fn test_sof_preemption() {
        let mut scheduler = create_scheduler_with_policy("sof");
        let mut req1 = create_test_request("req-1", 16, 100);
        req1.num_output_tokens = 50; // 50 remaining
        let mut req2 = create_test_request("req-2", 16, 50);
        req2.num_output_tokens = 10; // 40 remaining
        let mut req3 = create_test_request("req-3", 16, 30);
        req3.num_output_tokens = 5; // 25 remaining
        scheduler.running.extend([req1, req2, req3]);
        // Longest remaining output is preempted...
        assert_eq!(scheduler.select_preemption_victim(0), Some(0));
        // ...but only among positions at or after the cursor.
        assert_eq!(scheduler.select_preemption_victim(1), Some(1));
    }

    #[test]
    fn test_sif_selection() {
        let mut scheduler = create_scheduler_with_policy("sif");
        scheduler.add_request(create_test_request("req-long", 200, 10));
        scheduler.add_request(create_test_request("req-short", 50, 10));
        scheduler.add_request(create_test_request("req-medium", 100, 10));
        let idx = scheduler.select_next_waiting_request();
        assert_eq!(scheduler.waiting[idx].num_prompt_tokens, 50);
    }

    #[test]
    fn test_sif_preemption() {
        let mut scheduler = create_scheduler_with_policy("sif");
        scheduler.running.extend([
            create_test_request("req-1", 200, 10),
            create_test_request("req-2", 50, 10),
            create_test_request("req-3", 100, 10),
        ]);
        let victim = scheduler.select_preemption_victim(0).unwrap();
        assert_eq!(scheduler.running[victim].num_prompt_tokens, 200);
    }

    #[test]
    fn test_lif_selection() {
        let mut scheduler = create_scheduler_with_policy("lif");
        scheduler.add_request(create_test_request("req-long", 200, 10));
        scheduler.add_request(create_test_request("req-short", 50, 10));
        scheduler.add_request(create_test_request("req-medium", 100, 10));
        let idx = scheduler.select_next_waiting_request();
        assert_eq!(scheduler.waiting[idx].num_prompt_tokens, 200);
    }

    #[test]
    fn test_lif_preemption() {
        let mut scheduler = create_scheduler_with_policy("lif");
        scheduler.running.extend([
            create_test_request("req-1", 200, 10),
            create_test_request("req-2", 50, 10),
            create_test_request("req-3", 100, 10),
        ]);
        let victim = scheduler.select_preemption_victim(0).unwrap();
        assert_eq!(scheduler.running[victim].num_prompt_tokens, 200);
    }

    #[test]
    fn test_priority_selection_fifo() {
        let mut scheduler = create_scheduler_with_policy("priority");
        scheduler.add_request(create_test_request("req-1", 100, 10));
        scheduler.add_request(create_test_request("req-2", 200, 20));
        scheduler.add_request(create_test_request("req-3", 50, 5));
        assert_eq!(scheduler.select_next_waiting_request(), 0);
    }

    #[test]
    fn test_priority_preemption() {
        let mut scheduler = create_scheduler_with_policy("priority");
        let mut req1 = create_test_request("req-1", 100, 10);
        req1.priority = 0;
        req1.arrival_time = 1.0;
        let mut req2 = create_test_request("req-2", 100, 10);
        req2.priority = 5;
        req2.arrival_time = 2.0;
        let mut req3 = create_test_request("req-3", 100, 10);
        req3.priority = 2;
        req3.arrival_time = 3.0;
        scheduler.running.extend([req1, req2, req3]);
        let victim = scheduler.select_preemption_victim(0).unwrap();
        assert_eq!(scheduler.running[victim].priority, 5);
    }

    #[test]
    fn test_fcfs_selection_fifo() {
        let mut sched = create_test_scheduler();
        sched.add_request(create_test_request("req-1", 100, 10));
        sched.add_request(create_test_request("req-2", 200, 20));
        sched.add_request(create_test_request("req-3", 50, 5));
        assert_eq!(sched.select_next_waiting_request(), 0);
    }

    #[test]
    fn test_policy_selection_deterministic() {
        let mut scheduler = create_scheduler_with_policy("sjf");
        scheduler.add_request(create_test_request("req-1", 16, 100));
        scheduler.add_request(create_test_request("req-2", 16, 10));
        scheduler.add_request(create_test_request("req-3", 16, 50));
        let idx1 = scheduler.select_next_waiting_request();
        let idx2 = scheduler.select_next_waiting_request();
        assert_eq!(idx1, idx2);
        assert_eq!(scheduler.waiting[idx1].max_output_tokens, 10);
    }

    fn create_scheduler_with_preemption_free() -> Q1 {
        let mut config = Config::test_default();
        config.scheduler.enable_preemption_free = true;
        let kv = kv_manager(&config, config.scheduler.kv_cache_capacity, false);
        scheduler_from(config, kv)
    }

    /// SPOTLAB: FCFS scheduler over `blocks` KV blocks of 16 tokens, a
    /// `budget`-token step and the given admission rule.
    fn scheduler_with_admission(blocks: u64, budget: u32, rule: AdmissionRule) -> Q1 {
        let mut config = Config::test_default();
        config.scheduler.max_num_batched_tokens = budget;
        config.scheduler.admission = rule;
        let per_block = config.model.kv_storage_bytes(config.scheduler.block_size);
        let kv = kv_manager(&config, blocks * per_block, false);
        scheduler_from(config, kv)
    }

    #[test]
    fn admission_defaults_to_full_sequence_and_parses_both_rules() {
        assert_eq!(
            Config::test_default().scheduler.admission,
            AdmissionRule::FullSequence
        );
        #[derive(serde::Deserialize)]
        struct W {
            admission: AdmissionRule,
        }
        let p = |s: &str| toml::from_str::<W>(s).map(|w| w.admission);
        assert_eq!(
            p("admission = \"first_chunk\"").unwrap(),
            AdmissionRule::FirstChunk
        );
        assert_eq!(
            p("admission = \"full_sequence\"").unwrap(),
            AdmissionRule::FullSequence
        );
        assert!(p("admission = \"whole\"").is_err());
    }

    /// The two rules differ only when the first chunk fits and the whole
    /// prompt does not: 10 blocks, `a` holds 4 (64-token prompt), and `b`'s
    /// 128-token prompt needs 8 while its first 63-token chunk needs 4.
    #[test]
    fn full_sequence_holds_a_prompt_whose_first_chunk_fits() {
        for (rule, admitted) in [
            (AdmissionRule::FirstChunk, true),
            (AdmissionRule::FullSequence, false),
        ] {
            let mut s = scheduler_with_admission(10, 64, rule);
            s.add_request(create_test_request("a", 64, 20));
            let d = s.schedule(0.0);
            apply(&mut s, &d, 1.0);
            s.add_request(create_test_request("b", 128, 4));
            let d = s.schedule(1.0);
            assert_eq!(d.num_preempted, 0);
            assert_eq!(running_ids(&s).contains(&"b"), admitted, "{rule:?}");
            if admitted {
                // a decodes (1 token), b gets the rest of the budget.
                assert_eq!(d.batch.iter().map(|x| x.num_tokens).sum::<u32>(), 64);
            } else {
                assert_eq!(running_ids(&s), vec!["a"]);
                assert_eq!(s.num_waiting(), 1);
            }
        }
    }

    /// Under KV pressure the first-chunk rule admits `b`, whose next chunk
    /// then cannot be allocated, and LIFO preempts `b` itself; the
    /// full-sequence rule keeps `b` waiting until `a` finishes, with no
    /// preemption, and then runs it.
    #[test]
    fn full_sequence_avoids_the_self_preempting_prefill() {
        let run = |rule| {
            let mut s = scheduler_with_admission(10, 64, rule);
            s.add_request(create_test_request("a", 64, 40));
            s.add_request(create_test_request("b", 128, 4));
            let mut t = 0.0;
            while s.num_running() + s.num_waiting() > 0 && t < 500.0 {
                let d = s.schedule(t);
                t += 1.0;
                apply(&mut s, &d, t);
            }
            assert_eq!(s.num_running() + s.num_waiting(), 0, "{rule:?} drained");
            s.num_preemptions()
        };
        assert!(run(AdmissionRule::FirstChunk) > 0);
        assert_eq!(run(AdmissionRule::FullSequence), 0);
    }

    /// A preempted request's known sequence includes the output it generated
    /// (vLLM's `num_tokens`): with `a` holding 5 of 10 blocks, 64 prompt + 32
    /// output = 6 blocks do not fit, although its 31-token first chunk
    /// (2 blocks) does.
    #[test]
    fn full_sequence_counts_output_generated_before_a_preemption() {
        for (rule, admitted) in [
            (AdmissionRule::FirstChunk, true),
            (AdmissionRule::FullSequence, false),
        ] {
            let mut s = scheduler_with_admission(10, 32, rule);
            s.add_request(create_test_request("a", 64, 20));
            for t in 0..3 {
                let d = s.schedule(t as f64);
                apply(&mut s, &d, t as f64 + 1.0);
            }
            assert_eq!(s.kv_cache_manager().num_free_blocks(), 5);
            let mut p = create_test_request("p", 64, 40);
            p.num_output_tokens = 32;
            s.add_request(p);
            s.schedule(3.0);
            assert_eq!(running_ids(&s).contains(&"p"), admitted, "{rule:?}");
        }
    }

    #[test]
    fn test_preemption_free_admission_control() {
        let mut config = Config::test_default();
        config.scheduler.enable_preemption_free = true;
        config.scheduler.kv_cache_capacity = 100_000_000; // Small cache
        let kv = kv_manager(&config, config.scheduler.kv_cache_capacity, false);
        let mut scheduler = scheduler_from(config, kv);

        let total_blocks = scheduler.kv_cache_manager().total_blocks();
        // A request whose peak context takes 60% of the cache.
        let blocks_for_first = (total_blocks * 60) / 100;
        let tokens_for_first = blocks_for_first * 16;
        let half = tokens_for_first as u32 / 2;
        scheduler.add_request(create_test_request("req-large", half, half));
        let decision1 = scheduler.schedule(0.0);
        assert_eq!(
            decision1.batch.len(),
            1,
            "First request should be scheduled"
        );
        assert_eq!(scheduler.num_running(), 1);

        // Another 60% request is not admitted: 60% + 60% > 100%.
        scheduler.add_request(create_test_request("req-large2", half, half));
        let decision2 = scheduler.schedule(0.0);
        assert!(
            decision2.batch.iter().all(|s| s.idx == 0),
            "Second request should not be admitted"
        );
        assert_eq!(scheduler.num_running(), 1);
        assert_eq!(scheduler.num_waiting(), 1);
    }

    /// Review w3 B: the preemption-free gate plans for the same capped
    /// footprint submission accepts. Two 16-token blocks, max_model_len 32,
    /// prompt 30 / output 16: submission accepts min(46, 31) = 31 positions
    /// (2 blocks); the gate used to require 46 (3 blocks) and the head
    /// never ran, even on an empty worker.
    #[test]
    fn preemption_free_admits_a_length_capped_request_that_fits() {
        let mut config = Config::test_default();
        config.scheduler.enable_preemption_free = true;
        config.scheduler.max_model_len = Some(32);
        let per_block = config.model.kv_storage_bytes(config.scheduler.block_size);
        let kv = kv_manager(&config, 2 * per_block, false);
        let mut s = scheduler_from(config, kv);
        assert_eq!(s.kv_cache_manager().total_blocks(), 2);
        s.add_request(create_test_request("a", 30, 16));
        assert_eq!(s.num_waiting(), 1, "submission accepts the capped context");
        let d = s.schedule(0.0);
        assert_eq!(running_ids(&s), vec!["a"]);
        assert_eq!(d.batch.len(), 1);
    }

    /// Review w3 B: without a `max_model_len`, a request whose gate
    /// footprint (prompt + max output) can never fit is refused at
    /// submission instead of blocking the queue: 16 + 1 = 17 positions need
    /// 2 blocks of a 1-block cache, although its 16 computed positions fit.
    #[test]
    fn preemption_free_refuses_a_request_its_gate_can_never_admit() {
        let mut config = Config::test_default();
        config.scheduler.enable_preemption_free = true;
        let per_block = config.model.kv_storage_bytes(config.scheduler.block_size);
        let kv = kv_manager(&config, per_block, false);
        let mut s = scheduler_from(config, kv);
        assert_eq!(s.kv_cache_manager().total_blocks(), 1);
        s.add_request(create_test_request("a", 16, 1));
        assert_eq!(s.num_waiting(), 0);
        let d = s.schedule(0.0);
        assert!(d.completed.iter().any(|r| r.request_id == "a" && r.rejected));
    }

    #[test]
    fn balance_set_caps_running_working_set_and_holds_the_rest() {
        // Three 60%-of-cache requests. Under a balance set with high=0.6 the
        // running working set may not exceed 60%, so exactly one runs and the
        // rest are held in the queue (not admitted-and-preempted).
        let mut config = Config::test_default();
        config.scheduler.kv_cache_capacity = 100_000_000;
        config.scheduler.balance_set = Some(crate::config::BalanceSet {
            high: 0.6,
            low: 0.5,
        });
        let kv = kv_manager(&config, config.scheduler.kv_cache_capacity, false);
        let mut scheduler = scheduler_from(config, kv);
        let total = scheduler.kv_cache_manager().total_blocks();
        let toks = ((total * 60) / 100 * 16) as u32; // ~60% of cache as prompt
        for i in 0..3 {
            scheduler.add_request(create_test_request(&format!("r{i}"), toks, 4));
        }
        let d = scheduler.schedule(0.0);
        assert_eq!(
            d.batch.len(),
            1,
            "only one 60% request fits under the 60% cap"
        );
        assert_eq!(scheduler.num_running(), 1);
        assert_eq!(
            scheduler.num_waiting(),
            2,
            "the rest are held, not preempted"
        );
        assert_eq!(
            scheduler.num_preemptions(),
            0,
            "the gate holds, it does not evict"
        );
    }

    #[test]
    fn balance_set_still_runs_a_request_larger_than_the_watermark() {
        // A request whose prompt alone exceeds high*C must still run (alone),
        // not starve: the gate keeps one request making progress.
        let mut config = Config::test_default();
        config.scheduler.kv_cache_capacity = 100_000_000;
        config.scheduler.balance_set = Some(crate::config::BalanceSet {
            high: 0.5,
            low: 0.4,
        });
        let kv = kv_manager(&config, config.scheduler.kv_cache_capacity, false);
        let mut scheduler = scheduler_from(config, kv);
        let total = scheduler.kv_cache_manager().total_blocks();
        let toks = ((total * 80) / 100 * 16) as u32; // 80% > 50% watermark
        scheduler.add_request(create_test_request("big", toks, 4));
        let d = scheduler.schedule(0.0);
        assert_eq!(
            d.batch.len(),
            1,
            "an over-watermark request runs alone, not starves"
        );
        assert_eq!(scheduler.num_running(), 1);
    }

    #[test]
    fn balance_set_admits_when_uncapped_would_overcommit() {
        // Without the gate the same three requests admit and preempt; with a
        // generous high=0.95 gate they still admit (the gate only bites when
        // the working set is near capacity).
        let build = |bs: Option<crate::config::BalanceSet>| {
            let mut config = Config::test_default();
            config.scheduler.kv_cache_capacity = 100_000_000;
            config.scheduler.balance_set = bs;
            let kv = kv_manager(&config, config.scheduler.kv_cache_capacity, false);
            scheduler_from(config, kv)
        };
        let mut s = build(None);
        let total = s.kv_cache_manager().total_blocks();
        let toks = ((total * 20) / 100 * 16) as u32; // ~20% each: three fit
        for i in 0..3 {
            s.add_request(create_test_request(&format!("r{i}"), toks, 4));
        }
        let d = s.schedule(0.0);
        assert_eq!(
            d.batch.len(),
            3,
            "overcommit admits all three small requests"
        );

        let mut s = build(Some(crate::config::BalanceSet {
            high: 0.95,
            low: 0.9,
        }));
        for i in 0..3 {
            s.add_request(create_test_request(&format!("r{i}"), toks, 4));
        }
        let d = s.schedule(0.0);
        assert_eq!(
            d.batch.len(),
            3,
            "a generous gate still admits all three (60% < 95%)"
        );
    }

    #[test]
    fn test_preemption_free_no_preemptions() {
        let mut scheduler = create_scheduler_with_preemption_free();
        scheduler.add_request(create_test_request("req-1", 100, 50));
        scheduler.add_request(create_test_request("req-2", 100, 50));
        scheduler.add_request(create_test_request("req-3", 100, 50));

        let mut total_preemptions = 0;
        let mut time = 0.0;
        for _ in 0..100 {
            let decision = scheduler.schedule(time);
            total_preemptions += decision.num_preempted;
            apply(&mut scheduler, &decision, time);
            time += 0.01;
            if scheduler.num_running() == 0 && scheduler.num_waiting() == 0 {
                break;
            }
        }
        assert_eq!(total_preemptions, 0);
        assert_eq!(scheduler.num_preemptions(), 0);
    }

    #[test]
    fn test_preemption_free_fcfs_ordering() {
        let mut scheduler = create_scheduler_with_preemption_free();
        let mut req1 = create_test_request("req-1", 16, 10);
        req1.arrival_time = 0.0;
        let mut req2 = create_test_request("req-2", 16, 10);
        req2.arrival_time = 1.0;
        let mut req3 = create_test_request("req-3", 16, 10);
        req3.arrival_time = 2.0;
        scheduler.add_request(req1);
        scheduler.add_request(req2);
        scheduler.add_request(req3);
        let decision = scheduler.schedule(0.0);
        assert!(!decision.batch.is_empty());
        assert_eq!(scheduler.running[0].request_id, "req-1");
    }

    #[test]
    fn test_take_prefill_complete_hands_off_and_holds_kv_until_released() {
        let mut config = Config::test_default();
        config.scheduler.max_num_batched_tokens = 48;
        let kv = kv_manager(&config, config.scheduler.kv_cache_capacity, false);
        let mut scheduler = scheduler_from(config, kv);
        scheduler.add_request(create_test_request("done", 16, 5));
        scheduler.add_request(create_test_request("mid", 64, 5));
        scheduler.add_request(create_test_request("one", 16, 1));
        let d = scheduler.schedule(0.0);
        // The budget gives `mid` only part of its prefill.
        assert_eq!(d.batch.iter().map(|s| s.num_tokens).collect::<Vec<_>>(), vec![16, 32]);
        apply(&mut scheduler, &d, 1.0);
        let free_before = scheduler.kv_cache_manager().num_free_blocks();
        let handed = scheduler.take_handoff_ready();
        let ids: Vec<&str> = handed.iter().map(|r| r.request_id.as_str()).collect();
        // `done` finished prefill with output left; `mid` is still
        // prefilling (`one` was not admitted: no budget left).
        assert_eq!(ids, vec!["done"]);
        // The blocks stay allocated (the transfer reads them) until the
        // engine releases them.
        assert!(!handed[0].kv_blocks.is_empty());
        assert_eq!(scheduler.kv_cache_manager().num_free_blocks(), free_before);
        assert_eq!(running_ids(&scheduler), vec!["mid"]);
        let mut done = handed.into_iter().next().unwrap();
        scheduler.release_handed_off(&mut done);
        assert!(done.kv_blocks.is_empty());
        assert!(scheduler.kv_cache_manager().num_free_blocks() > free_before);
    }

    // SPOTLAB: patch 5.
    #[test]
    fn take_unstarted_takes_only_waiting_requests_that_never_ran_here() {
        let mut s = create_test_scheduler();
        s.add_request(create_test_request("run", 64, 4));
        let d = s.schedule(0.0);
        apply(&mut s, &d, 0.1);
        assert_eq!(running_ids(&s), vec!["run"]);
        s.add_request(create_test_request("fresh", 64, 4));
        // A preempted request waiting to resume ran a pass here.
        let mut resumed = create_test_request("resumed", 64, 4);
        resumed.ran_here = true;
        resumed.num_output_tokens = 1;
        s.waiting.push_back(resumed);
        // A waiting request holding the blocks a promotion landed in.
        let mut holding = create_test_request("holding", 64, 4);
        holding.kv_blocks.extend(2);
        holding.num_computed_tokens = 32;
        s.waiting.push_back(holding);
        // A resubmitted request (lost its worker) is unstarted again.
        let mut again = create_test_request("again", 64, 4);
        again.record_generated_tokens(64, 0.05);
        again.ran_here = true;
        again.lose_worker();
        assert_eq!(again.num_output_tokens, 1);
        s.add_request(again);
        let taken: Vec<String> = s
            .take_unstarted()
            .into_iter()
            .map(|r| r.request_id)
            .collect();
        assert_eq!(taken, vec!["fresh", "again"]);
        let waiting: Vec<&str> = s.waiting().iter().map(|r| r.request_id.as_str()).collect();
        assert_eq!(waiting, vec!["resumed", "holding"]);
        assert_eq!(running_ids(&s), vec!["run"]);
        assert!(s.take_unstarted().is_empty());
    }

    // ------------------------------------------------------------------
    // SPOTLAB: legacy vLLM 0.32 fixes (docs/design/reviews/legacy-vllm-fixes.md;
    // reproducers from docs/design/reviews/legacy-gate-result.md L1-L4).

    /// A legacy (non-pipelined) scheduler with prefix caching and chunked
    /// prefill over exactly `blocks` KV blocks of 16 tokens.
    fn legacy_cached(edit: impl FnOnce(&mut SchedulerConfig), blocks: u64) -> Q1 {
        let mut config = Config::test_default();
        config.scheduler.enable_chunked_prefill = true;
        config.scheduler.long_prefill_token_threshold = 0;
        config.scheduler.admission = AdmissionRule::FullSequence;
        edit(&mut config.scheduler);
        assert_eq!(config.scheduler.block_size, 16);
        let per_block = config.model.kv_storage_bytes(config.scheduler.block_size);
        let kv = kv_manager(&config, blocks * per_block, true);
        scheduler_from(config, kv)
    }

    fn hashed_request(id: &str, prompt: u32, output: u32, hashes: &[u64]) -> Request {
        let mut r = create_test_request(id, prompt, output);
        r.prompt_block_hashes = hashes.to_vec();
        r
    }

    /// One engine step at `t`: schedule, then compute every scheduled entry.
    fn legacy_step(s: &mut Q1, t: f64) -> Vec<(String, u32, u32)> {
        let d = s.schedule(t);
        let shape = d
            .batch
            .iter()
            .map(|e| {
                let r = &s.running()[e.idx];
                (r.request_id.clone(), r.num_computed_tokens, e.num_tokens)
            })
            .collect();
        apply(s, &d, t + 0.5);
        shape
    }

    fn legacy_drain(s: &mut Q1, t0: f64) -> Vec<Vec<(String, u32, u32)>> {
        let mut out = Vec::new();
        for k in 0..10_000 {
            if s.running().is_empty() && s.waiting().is_empty() {
                // Reap the last finishers so their blocks are freed.
                s.schedule(t0 + k as f64);
                return out;
            }
            out.push(legacy_step(s, t0 + k as f64));
        }
        panic!("did not drain");
    }

    fn sh(v: &[(&str, u32, u32)]) -> Vec<(String, u32, u32)> {
        v.iter().map(|&(a, b, c)| (a.to_string(), b, c)).collect()
    }

    #[test]
    fn legacy_l1_a_partial_prompt_block_is_not_a_prefix_hit() {
        // Gate fixture fx_prefix_partial_block: A and B share a 64-token
        // prompt, threshold 10. A's first chunk leaves block 0 partial, so
        // B (admitted in the same step) has no hit: both run in lockstep.
        let mut s = legacy_cached(
            |c| {
                c.max_num_batched_tokens = 64;
                c.long_prefill_token_threshold = 10;
            },
            1000,
        );
        s.add_request(hashed_request("A", 64, 1, &[1, 2, 3, 4]));
        s.add_request(hashed_request("B", 64, 1, &[1, 2, 3, 4]));
        assert_eq!(legacy_step(&mut s, 0.0), sh(&[("A", 0, 10), ("B", 0, 10)]));
        assert_eq!(s.running()[1].num_cached_tokens, 0);
        let rest = legacy_drain(&mut s, 1.0);
        let steps = 1 + rest.iter().filter(|b| !b.is_empty()).count();
        assert_eq!(steps, 7);
        assert_eq!(s.kv_cache_manager().num_free_blocks(), 1000);
    }

    #[test]
    fn legacy_lookahead_cannot_publish_a_session_extension_hash() {
        let mut s = legacy_cached(|c| c.max_num_batched_tokens = 64, 8);
        s.set_speculation(1, 1);
        // Two outputs: commit at retirement reaps a one-token request at
        // its prefill's retirement, before its blocks can be inspected.
        let mut a = hashed_request("A", 31, 2, &[1, 2]);
        a.session = Some(Box::new(crate::request::SessionStep {
            session: 0,
            step: 0,
            gap: 0.0,
            shared_tokens: 0,
            shared_prefill_tokens: 0,
            shared_decode_tokens: 0,
            kind: None,
            parent_bytes_written: None,
            reuse_distance_bytes: None,
            parent_bytes_touched: None,
            reuse_touched_bytes: None,
            next_gap: None,
            next_shared_tokens: 32,
        }));
        s.add_request(a);
        assert_eq!(legacy_step(&mut s, 0.0), sh(&[("A", 0, 31)]));
        assert_eq!(s.running()[0].kv_blocks.len(), 2);
        let probe = hashed_request("probe", 33, 1, &[1, 2]);
        assert_eq!(
            s.kv_cache_manager().peek_prefix_cache(&probe).hbm_tokens,
            16
        );
    }

    #[test]
    fn legacy_l1_readmission_hits_only_full_blocks() {
        // fx_kv_pressure's mechanism: B computed 47 positions when it is
        // preempted. Blocks 0 and 1 are full and cached; block 2 is not.
        let mut s = legacy_cached(|c| c.max_num_batched_tokens = 47, 1000);
        s.add_request(hashed_request("B", 64, 2, &[1, 2, 3, 4]));
        assert_eq!(legacy_step(&mut s, 0.0), sh(&[("B", 0, 47)]));
        let mut b = s.running.remove(0);
        s.preempt_request(&mut b);
        assert_eq!(s.kv_cache_manager().peek_prefix_cache(&b).hbm_tokens, 32);
        s.waiting.push_front(b);
        assert_eq!(legacy_step(&mut s, 1.0), sh(&[("B", 32, 32)]));
    }

    #[test]
    fn legacy_l3_a_lone_request_is_not_clipped_by_the_threshold() {
        // Gate fixture fx_threshold_lone: one 40-token prompt, threshold 8.
        let mut s = legacy_cached(
            |c| {
                c.max_num_batched_tokens = 64;
                c.long_prefill_token_threshold = 8;
            },
            1000,
        );
        s.add_request(create_test_request("a", 40, 2));
        assert_eq!(legacy_step(&mut s, 0.0), sh(&[("a", 0, 40)]));
        // With two requests the threshold applies to both.
        let mut s = legacy_cached(
            |c| {
                c.max_num_batched_tokens = 64;
                c.long_prefill_token_threshold = 8;
            },
            1000,
        );
        s.add_request(create_test_request("a", 40, 2));
        s.add_request(create_test_request("b", 40, 2));
        assert_eq!(legacy_step(&mut s, 0.0), sh(&[("a", 0, 8), ("b", 0, 8)]));
    }

    #[test]
    fn legacy_l2_freed_full_output_blocks_are_hashed_and_join_the_lru_tail() {
        // Gate fixture fx_output_block_lru (pp.md §9): 6 blocks of 16.
        let mut s = legacy_cached(|c| c.max_num_batched_tokens = 64, 6);
        // V: the 32-token prefix pv (2 blocks), cached after it finishes.
        s.add_request(hashed_request("v", 32, 1, &[1, 2]));
        legacy_drain(&mut s, 0.0);
        // F: 1 prompt block, a full output block and a partial one. Its
        // full output block is hashed: freed to the LRU tail, after V's.
        s.add_request(hashed_request("f", 16, 18, &[3]));
        legacy_drain(&mut s, 100.0);
        // N takes 3 blocks: F's unhashed partial block, the never-used
        // block, then the LRU head: V's second block.
        s.add_request(hashed_request("n", 48, 1, &[4, 5, 6]));
        legacy_drain(&mut s, 200.0);
        // W (pv + 1 token) hits only V's first block.
        s.add_request(hashed_request("w", 33, 1, &[1, 2]));
        let b = legacy_drain(&mut s, 300.0);
        assert_eq!(b[0], sh(&[("w", 16, 17)]));
        assert_eq!(s.kv_cache_manager().num_free_blocks(), 6);
    }

    /// Run a 16-token hashed prompt to `outputs` committed tokens, preempt
    /// it, and return the first step after re-admission.
    fn legacy_readmit_after(outputs: u32) -> Vec<(String, u32, u32)> {
        let mut s = legacy_cached(|c| c.max_num_batched_tokens = 64, 100);
        s.add_request(hashed_request("a", 16, 40, &[9]));
        let mut t = 0.0;
        while s.running().first().is_none_or(|r| r.num_output_tokens < outputs) {
            legacy_step(&mut s, t);
            t += 1.0;
        }
        let mut a = s.running.remove(0);
        s.preempt_request(&mut a);
        assert_eq!(a.num_output_tokens, outputs);
        s.waiting.push_front(a);
        legacy_step(&mut s, t)
    }

    #[test]
    fn legacy_l2_l4_readmission_hits_its_own_output_blocks_up_to_num_tokens_minus_one() {
        // A preempted request re-hits its full output blocks (L2), capped at
        // vLLM's num_tokens - 1 (L4), not prompt - 1. 36 known tokens: two
        // full blocks hit, 4 positions computed.
        assert_eq!(legacy_readmit_after(20), sh(&[("a", 32, 4)]));
        // Block-aligned known length (32): the final token is excluded, so
        // only block 0 hits and block 1 (16 positions) is recomputed.
        assert_eq!(legacy_readmit_after(16), sh(&[("a", 16, 16)]));
    }

    /// Review r3 (FCFS deadlock): B's hand-off holds a cached block that A,
    /// delivered at the queue head, needs (A's context is the whole pool).
    /// Nothing runs, so no block frees itself: the hold gives way and A is
    /// admitted; B's later landing recomputes what was evicted.
    #[test]
    fn a_handoff_hold_gives_way_to_a_stuck_queue_head() {
        let config = Config::test_default();
        let bs = config.scheduler.block_size;
        let per_block = config.model.kv_storage_bytes(bs);
        let kv = kv_manager(&config, 8 * per_block, true);
        let mut s = scheduler_from(config, kv);
        // Block [7] cached (free, unreferenced).
        let mut c = create_test_request("c", 2 * bs, 1);
        c.prompt_block_hashes = vec![7, 9];
        s.kv_cache_manager_mut().allocate_blocks(&mut c, 2 * bs).unwrap();
        s.kv_cache_manager_mut().free_request(&mut c);
        let mut b = create_test_request("b", 2 * bs, 1);
        b.prompt_block_hashes = vec![7, 8];
        assert!(s.pin_handoff_prefix(&b, bs));
        // A: delivered (context resident elsewhere), all 8 blocks.
        let mut a = create_test_request("a", 8 * bs, 1);
        a.prompt_block_hashes = (100..108).collect();
        a.num_computed_tokens = 8 * bs - 1;
        s.add_request_at(a, 0.0);
        let d = s.schedule(0.0);
        assert_eq!(d.batch.len(), 1, "A is admitted");
        assert!(!s.release_handoff_pin("b"), "B's hold went");
    }

    /// Review r3: a hand-off refused at the decoder (context over capacity)
    /// lets go of its hold.
    #[test]
    fn a_refused_handoff_lets_go_of_its_hold() {
        let config = Config::test_default();
        let bs = config.scheduler.block_size;
        let per_block = config.model.kv_storage_bytes(bs);
        let kv = kv_manager(&config, 8 * per_block, true);
        let mut s = scheduler_from(config, kv);
        let mut c = create_test_request("c", 2 * bs, 1);
        c.prompt_block_hashes = vec![7, 9];
        s.kv_cache_manager_mut().allocate_blocks(&mut c, 2 * bs).unwrap();
        s.kv_cache_manager_mut().free_request(&mut c);
        let mut b = create_test_request("b", 20 * bs, 1);
        b.prompt_block_hashes = vec![7];
        assert!(s.pin_handoff_prefix(&b, bs));
        let total = s.kv_cache_manager().total_blocks();
        assert!(s.kv_cache_manager().num_free_blocks() < total);
        s.add_request_at(b, 0.0);
        assert_eq!(s.kv_cache_manager().num_free_blocks(), total);
        assert!(!s.release_handoff_pin("b"));
    }
}
