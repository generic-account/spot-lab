# Convergence Spec v2: One Serving Path (`P = 1` as a Degenerate Pipeline)

**Status:** Owner-approved target design, ready for parallel implementation (~6–7 agents, 1–2 days).
**Base commit:** `main` at `0b56388`. All `file:line` citations refer to `0b56388` unless noted.
**Supersedes:** `origin/design-convergence:docs/design/convergence.md` (draft v1, which kept two engine runners).
**Crate roots:** `src/` = Inference Lab (`inference-lab`), `spotlab-core/src/` = shared traits/types, `spotlab/src/` = driver/policies/outputs, `tools/` & `analysis/` = Python schema/readers.

---

## 1. Target Design

One serving path runs every deployment: a single-instance replica is simply width `W = 1` (`P = 1`). Legacy and PP code paths merge across scheduler, executor, KV transport, membership runtime, loss/detection pipeline, policies, and outputs. Goldens may be re-baselined; every moved golden needs a one-line written reason (§5).

1. **One executor (`BatchPipe`) per replica leader, queue depth `Q` (vLLM V1 `step_with_batch_queue`).**
   `Q = 1` (sync `P = 1`), `Q = 2` (async `P = 1`), `Q = P` (sync PP), `Q = P + 1` (async V2). Pluggable `Timeline::Pass` (`W == 1`) vs `Timeline::Stages` (`W >= 2`). At `P = 1`, `BatchPipe` fires at most one engine event per pass (`BatchRetire`), chaining retire→form→submit inline unless a same-time external/engine event must settle first (§2b, §3.1). Deletes `PendingPass`, `settle_passes`, `defer_commit` (`src/simulation/engine.rs:1389,4216,4249`), `Request::last_pass` (`src/request/request.rs:196,478`), the PP1 fence (`engine.rs:4025-4042`), and `run_iteration_in` (`engine.rs:4350`).
2. **Commit at retirement everywhere.**
   Outputs, `first_token_time`, `length_stop`, `CommittedTokens`, reaping, P/D hand-off emission, and spec-verify acceptance all happen in `retire_batch`. A mid-pass kill drops in-flight batches and rewinds `num_computed_tokens` to the retired frontier; committed tokens never roll back.
3. **One scheduler (`src/scheduler/scheduler.rs`, absorbing `src/scheduler/pp.rs`).**
   `form_batch` → `submit_batch` → `retire_batch`. Inline `InflightState` + interned `ReqKey(u32)` on `Request` replace `PpState`'s four `HashMap<(String, u32), _>` maps (`pp.rs:60-78`) and `String` clones (`pp.rs:148`). One admission path (full-sequence gate, `max_model_len` cap, prefix pins + released-skip recheck `scheduler.rs:2051-2090`, spec padding, tiers at `P = 1`). Running-request cancellation uses vLLM's free-now, ignore-at-retirement rule (`pp.rs:673`). Features vLLM rejects with `P > 1` (spec decode, DP-attention, SGLang `overlap_schedule`, tiers, `preemption_free`, `balance_set`, non-FCFS) are config validation errors (`engine.rs:895-915`); DP-attention lockstep stays a `P = 1` formation feature.
4. **One KV transport API and explicit connector config.**
   Unify `submit_handoff`/`estimate_handoff`/`submit_migration`/`estimate_migration*`/`project_migration_queue` (`src/kv_cache/graph.rs:2768-2960`) into `submit_kv_transfer`/`estimate_kv_transfer`/`project_kv_queue` (`graph.rs:3357-3570`), single-flow = 1-leg case. `HandoffConnector` is an explicit role/engine config (`nixl` = vLLM default at every `P`; `first_token_with_kv` = SGLang/Dynamo), not keyed on `pp > 1` (`src/simulation/engine/pd.rs:111`). One `MemoryGraph` node per physical instance.
5. **Physical `Inst` vs logical `Replica` and one lifecycle.**
   `Inst` owns billing, exposure, CRN slot, `MemoryGraph` node, boot, checkpoints, resident stage, and packed GPU slices. `Replica` owns `ReplicaId`, `ExecutionKey`, width `W ≥ 1` member slots, `LayoutId`, `ReplicaState`, and `Option<WorkerId>`. Packed `P = 1` `Inst`s host `k = GPUs / TP` width-1 `Replica`s; PP `Replica`s span `P` `Inst`s; standbys are booted unassigned `Inst`s. One lifecycle (`pending → boot → member weight loads → init barrier → attach/join`) replaces ~45 `is_pp_instance` branches and `setup_pp_fleet` (`spotlab/src/driver/pp.rs:372`).
6. **One loss → detection → policy pipeline + `ControllerView`.**
   Physical settlement at `t_k` ends billing, exposure, node liveness, and all incident flows (inbound + outbound donor legs). Engine uses `kill_worker` or `kill_worker_deferred`. One per-cause `HoldSet` guards both `resubmit` and `drop_requests` (fixing `ctx.rs:505`). One `C_DETECT` queue (sole `tail_end` source, replacing `mod.rs:1069-1086`) uses one per-role `detect_s` (`pp_detect_s` is a config alias). At `t_d`, one `ReplicaLost` reaches the policy, which owns replay (default resubmits). `ControllerView` hides undetected losses.
7. **Replica-keyed `RecoveryPolicy` + one `TagAlloc`.**
   Callbacks: `on_member_notice`, `on_replica_lost`, `on_request_failed`, `on_replica_ready`, `on_replica_drained`, `on_timer`, `on_migration`, `on_action`. Actions: `reconfigure(Plan)` (absorbing standby promotion), `drain_replica`, `kill_workers`, `terminate`, `launch_standby`, `resubmit`, `drop_requests`, per-worker `migrate`/`cancel_migration`/`evict`. `vllm_restart` = `drain` + replace at `W = 1` (config alias). Port all 7 policies directly; one `TagAlloc<T>` replaces `Retries` and `TAG_BASE` bit-hacks (`pp_shrink.rs:57`, `pp_spotserve.rs:39`, `hybrid.rs:104`).
8. **One output schema (`outputs.v3`) for every run.**
   `replica_events.parquet`, `summary.replicas.<role>`, `summary.detection`, per-member `ts_replica.parquet`, and `--passes` for every `P`. Update `tools/common/outputs_schema.py` and `analysis/` readers.

### Structural Elimination of SpotServe Review Findings

| SpotServe finding | Root cause (`0b56388`) | Structural fix in v2 |
|---|---|---|
| 1. Held publication livelocks at one `t` | `pp_txn_publish` returns `Ok(false)` (`pp_reshard.rs:839`) while `activations` stays armed | `TxnPhase::HeldForDetection { blocked_by: BTreeSet<CauseId> }` disarms `due()` until detection (§2d, §3.3) |
| 2. Dead donor finishes leg & publishes before `t_d` | `cancel_load` (`mod.rs:2356`) cancels inbound loads only; `pp_txn_leg_done` (`pp_reshard.rs:829`) clears dead donor from `fence` | Kill cancels inbound + outbound (`flows_by_donor`); `TxnFence::dead_fenced` never clears dead donors |
| 3. Abort/replan loop with noticed donor | `ss_transfers` (`pp_reshard.rs:682`) checks `alive()` only; `ss_fence_broken` (`:347`) rejects noticed | Donor filter uses `inst.available()` (`alive && noticed.is_none()`), matching fence |
| 4. Deferred-kill deficit accounting | `Ctx::instances()` dropped victims at `t_k` (`ctx.rs:338`), forcing shadow maps (`pp_spotserve.rs:54`) | `ControllerView` masks undetected kills until `t_d`; shadow maps deleted (§3.3) |
| 5. Holds should be per cause | Global/role-wide `detect.holds` (`detect.rs:37`), `pp.holds` (`pp.rs:272`), `ss_undetected(role)` (`pp_reshard.rs:358`) | `HoldSet` keyed by `(CauseId, req_idx, attempt)`; `TxnFence` checks fenced instances only |
| 6. Spot refusal starves on-demand | `ensure_standbys` (`pp_spotserve.rs:162`) runs `break 'groups` on `Unavailable` | `continue 'groups` with per-`(zone, market)` `TagAlloc` retry timers |

---

## 2. Cross-Package Interfaces

To let 6–7 agents compile in parallel from hour 1, a small **WP0 contract commit** lands the shared public types below (`src/scheduler/batch_types.rs`, `src/kv_cache/transfer_types.rs`, `spotlab-core/src/{types,traits}.rs`) before WP1–WP7 branch.

### (a) Scheduler ↔ Executor (`src/request/request.rs`, `src/scheduler/batch_types.rs`, `src/scheduler/scheduler.rs`)

`Request` (`src/request/request.rs:44`) deletes `last_pass: Option<(f64, u32)>` and adds inline in-flight state:

```rust
/// Interned per-scheduler handle for O(1) attempt identity (replaces `(String, u32)` map keys).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReqKey(pub u32);

/// Inline in-flight pipeline/async state on `Request` (replaces `PpState`'s four HashMaps).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InflightState {
    pub key: ReqKey,
    /// Number of submitted, unretired batch entries for this attempt.
    pub entries: u16,
    /// Scheduled positions currently in flight (`retired_frontier = num_computed_tokens - tokens`).
    pub tokens: u32,
    /// Incremented on preemption while `entries > 0`; older-epoch entries retire as Stale.
    pub preempt_epoch: u32,
    /// Async V2 output placeholders (sampled tokens not yet retired).
    pub placeholders: u16,
    /// Async V2 earliest scheduler step eligible for next decode (`current_step >= next_eligible_step`).
    pub next_eligible_step: u64,
}
```

On `Request`:
- Add `pub(crate) inflight: InflightState;` (reset to `Default` in `lose_worker`; `preempt()` zeroes `placeholders` and keeps `entries`/`tokens`/`next_eligible_step`, bumping `preempt_epoch` if `entries > 0`).
- Remove `Request::last_pass` and `Request::record_generated_tokens` (replaced by `Scheduler::retire_batch`).
- `Request::lose_worker(&mut self)` takes no `now: f64` argument: commit-at-retirement means `num_output_tokens` and `first_token_time` hold only retired tokens; `lose_worker` simply clears `num_computed_tokens`, `inflight`, KV holds, and spec scratch.

```rust
// src/scheduler/batch_types.rs (public within crate::scheduler)

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EntrySpec {
    /// Positions past known sequence (valid drafts + spec padding).
    pub extra: u32,
    /// Draft tokens verification may accept (`<= extra`).
    pub valid_drafts: u32,
    /// TraceRounds pre-drawn commit count, if any.
    pub round_commits: Option<u32>,
}

/// One request's slice of a formed/submitted batch. Zero String allocations on hot path when
/// keyed by `key`; `request_id` is `Arc<str>` (cloned cheaply for reports/traces).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchEntry {
    pub rank: u16,              // 0 for single-rank / PP; DP-attention rank index otherwise
    pub key: ReqKey,
    pub request_id: std::sync::Arc<str>,
    pub attempt: u32,
    pub start: u32,             // num_computed_tokens at formation
    pub tokens: u32,            // scheduled positions (verify width for spec decode)
    pub prefill: bool,
    pub samples: bool,          // reaches known_tokens + placeholders
    pub needed: bool,           // async V2 need-sampled mask (equals `samples` under sync)
    pub epoch: u32,             // preempt_epoch at formation
    pub spec: EntrySpec,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct FormOptions {
    pub plan: StepPlan,         // Auto | Prefill { admit } | Decode (DP-attention lockstep)
    pub async_v2: bool,
    pub stages: u32,            // P (stagger for async V2; 1 for P = 1)
}

#[derive(Debug, Default)]
pub struct FormedBatch {
    /// `(running_idx, BatchEntry)` in running-then-admission order. Valid until `submit_batch`.
    pub entries: Vec<(usize, BatchEntry)>,
    /// Prompt-refused requests (`refuses_prompt` or exceeds cache), reaped immediately.
    pub rejected: Vec<Request>,
    pub preempted: usize,
    /// Async V2 scheduler step number (0 under sync).
    pub step: u64,
}

/// Spec-verify acceptance outcome supplied by the executor at retirement (1-to-1 with `entries`,
/// or empty slice when speculation is disabled).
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
    pub committed_tokens: Vec<(std::sync::Arc<str>, u32)>,
    pub prefilled: Vec<std::sync::Arc<str>>,
    pub completed: Vec<Request>,
    /// Per live entry: `(request_id, was_prefill, start, tokens, num_output)`.
    pub progress: Vec<(std::sync::Arc<str>, bool, u32, u32, u32)>,
    pub outcomes: Vec<EntryOutcome>,
}
```

Unified `Scheduler` methods (`src/scheduler/scheduler.rs`):

```rust
impl Scheduler {
    /// Collect landed tier/storage promotions, run preemption/admission, allocate KV blocks,
    /// publish boundary states. Leaves `num_computed_tokens` unchanged so caller can price.
    pub(crate) fn form_batch(&mut self, now: f64, opts: FormOptions) -> FormedBatch;

    /// Advance `num_computed_tokens` (scheduled frontier), increment `inflight.{entries,tokens}`,
    /// and (if async) increment `placeholders` and set `next_eligible_step`.
    pub(crate) fn submit_batch(&mut self, formed: &FormedBatch, now: f64);

    /// Commit at final-stage retirement: decrement `inflight`, resolve Live/Stale/Gone via
    /// `ReqKey` lookup (O(1) via `key_to_running: Vec<Option<usize>>` or small scan), apply
    /// `spec_commits`, run `length_stop`, output-arrival caching (async V2), and `reap_finished`.
    pub(crate) fn retire_batch(
        &mut self,
        entries: &[BatchEntry],
        spec_commits: &[SpecCommit],
        now: f64,
    ) -> RetiredBatch;

    /// vLLM free-now cancellation: removes from `running`, frees KV immediately; in-flight
    /// entries retire as `EntryOutcome::Gone`.
    pub(crate) fn cancel_running(&mut self, request_id: &str) -> Option<()>;

    /// Disagg prefill: removes running requests with `pd_sampled() && retired_frontier >= prefill_len()
    /// && !is_finished() && inflight.entries == 0`. Blocks remain held until hand-off lands.
    pub(crate) fn take_handoff_ready(&mut self) -> Vec<Request>;

    /// Rewind all in-flight state on worker kill (before `take_all_requests`): sets each request's
    /// `num_computed_tokens -= inflight.tokens`, zeroes `inflight`, clears `pending_free`.
    pub(crate) fn rewind_inflight(&mut self);

    /// Async V2: whether any needed sampling row in `entries` is still live at its epoch.
    pub(crate) fn any_sampler_live(&self, entries: &[BatchEntry]) -> bool;

    pub(crate) fn has_requests(&self) -> bool;
    pub(crate) fn any_step_gated(&self) -> bool;
    pub(crate) fn take_rejected(&mut self) -> Vec<Request>;
}
```

### (b) Engine ↔ Driver (`src/simulation/engine/pipe.rs`, `src/simulation/engine.rs`)

```rust
// src/simulation/engine/pipe.rs

#[derive(Debug, Clone, PartialEq)]
pub enum Timeline {
    /// P = 1: single `EventKind::BatchRetire` per pass; zero hop/stage events.
    Pass,
    /// P >= 2: per-stage compute and inter-stage hop events.
    Stages(StageTiming),
}

/// Renamed from `PpTiming` (`pp_stage.rs:60`); `stages >= 2`.
#[derive(Debug, Clone, PartialEq)]
pub struct StageTiming {
    pub stages: u32,
    pub hop_latency_s: f64,
    pub hop_flow_cap: Option<f64>,
    pub hop_protocol: Option<String>,
    pub wire_bytes_per_row: u64,
    pub graph_mode: CudaGraphMode,
    pub capture_sizes: Vec<u32>,
    pub split: StageSplit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueMode {
    Sync,
    AsyncV2 { stop: AsyncStop },
}

#[derive(Debug, Clone, PartialEq)]
pub struct PipeConfig {
    pub timeline: Timeline,
    /// Q = 1 (sync P=1), 2 (async P=1), P (sync PP), P+1 (async V2).
    pub queue_depth: usize,
    pub mode: QueueMode,
}

/// Replaces `PpStart` (`pp_stage.rs:387`). Executed directly by `Engine::flush_next_start`
/// without pushing extra heap events.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StartIntent {
    Form { pool: PoolId, leader: usize },
    Compute { pool: PoolId, leader: usize, seq: u64, stage: usize },
    Hop { pool: PoolId, leader: usize, seq: u64, boundary: usize },
}

/// Perf-gate counter: at P = 1, `pass_events <= passes_retired`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PassEventStats {
    /// Number of engine events popped for batch execution (`BatchRetire`, `StageDone`, `HopDone`).
    pub pass_events: u64,
    /// Number of non-empty batches retired.
    pub passes_retired: u64,
}
```

Key `Engine` methods (`src/simulation/engine.rs`):

```rust
impl Engine {
    // ---- Placement & membership (unified for W = 1 and W >= 2) ----
    /// Reserve one MemoryGraph node for a physical instance of `pool`.
    pub fn reserve_node(&mut self, pool: PoolId) -> Result<usize, String>;
    /// Mark a physical instance's node dead (retained for NIC accounting; rejects new routes/caps).
    pub fn end_node(&mut self, node: usize) -> Result<(), String>;
    /// Attach one logical replica (`W = nodes.len() >= 1`). `Placement::Nodes(&[n])` places a
    /// width-1 replica on `n` (packed up to `replicas_per_instance`); `Placement::Nodes(&[n0..nP])`
    /// places a width-P PP replica. `ready_at = None` leaves it `WorkerState::Starting`.
    pub fn add_worker_at(
        &mut self,
        pool: PoolId,
        placement: Placement<'_>,
        ready_at: Option<f64>,
    ) -> Result<WorkerId, String>;
    /// Activate a Starting worker at the driver's start fence (replaces `activate_pp_worker`).
    pub fn activate_worker(&mut self, worker: WorkerId) -> Result<(), String>;
    pub fn join_worker_at(&mut self, worker: WorkerId, t: f64) -> Result<(), String>;
    pub fn drain_worker(&mut self, pool: PoolId, worker: WorkerId) -> Result<(), String>;
    /// Stop forming new batches on `worker` (any P); in-flight batches retire, then `worker_quiesced`.
    pub fn freeze_worker(&mut self, worker: WorkerId) -> Result<(), String>;
    pub fn worker_quiesced(&self, worker: WorkerId) -> bool;

    // ---- Kills & cancellation ----
    pub fn kill_worker(&mut self, pool: PoolId, worker: WorkerId) -> Result<(), String>;
    pub fn kill_worker_deferred(&mut self, pool: PoolId, worker: WorkerId) -> Result<(), String>;
    pub fn finish_removal(&mut self, pool: PoolId, worker: WorkerId) -> Result<u64, String>;
    /// Always free-now for running requests; returns `CancelOutcome::Removed` everywhere except
    /// active HBM promotion (`Deferred(Promoting)`).
    pub fn cancel_request(&mut self, id: &str) -> Result<CancelOutcome, String>;

    // ---- Stepping & same-time fence contract ----
    /// Inform the engine of the earliest pending external event time so P = 1 `BatchRetire`
    /// knows whether it may inline-chain retire → form (when `t_ext > now`) or must yield to
    /// `pending_starts` (when `t_ext <= now`).
    pub fn set_external_fence(&mut self, t_ext: Option<f64>);
    pub fn next_queued_event_time(&self) -> Option<f64>;
    pub fn has_pending_starts(&self) -> bool;
    pub fn has_batches_in_flight(&self) -> bool;
    pub fn advance_to(&mut self, at_time: f64);
    pub fn step(&mut self) -> Result<StepOutcome, String>;
    /// Execute one settled `StartIntent` directly at `current_time` (no heap round-trip).
    /// Returns `Some(StepOutcome)` if it produced rejections/migrations/events, else `None`.
    pub fn flush_next_start(&mut self) -> Result<Option<StepOutcome>, String>;

    // ---- Diagnostics / Perf gate ----
    pub fn pass_event_stats(&self) -> PassEventStats;
    pub fn handoff_connector(&self) -> HandoffConnector;
}
```

`IterationInfo` (`engine.rs:1093`) replaces `pp: Option<Box<PpPassTimes>>` with `stages: Option<Box<PassStageTimes>>` (populated for **every** `P` when `--passes` is active: `P = 1` has 1 stage with `taus = [iter_time]`, `compute = [(start, end)]`, `hops = []`; `P >= 2` has `P` stages and `P - 1` hops). `pool_batch_acc` updates on every retired batch at every `P`.

### (c) KV Transport & Connector (`src/kv_cache/transfer_types.rs`, `src/kv_cache/graph.rs`, `src/simulation/engine/pd.rs`)

```rust
// src/kv_cache/transfer_types.rs (re-exported from crate::kv_cache)

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandoffConnector {
    /// vLLM 0.32 default at EVERY P: prefill samples an internal token, KV pulls per-stage
    /// layers, decoder recomputes the last known position and emits the client's first token.
    #[default]
    Nixl,
    /// SGLang / Dynamo opt-in: prefill's first token travels with KV and commits at delivery.
    FirstTokenWithKv,
}

// Existing types in graph.rs:354-416 kept as the SOLE KV transfer contract:
// pub enum KvTransferKind { Handoff, Migration { setup_s: f64, cap_bytes_per_s: Option<f64> } }
// pub struct KvTransferSpec<'a> { from, from_layers, to, to_layers, bytes, kind }
// pub struct KvLeg { id, src_slot, dst_slot, src_node, dst_node, layers, bytes, moved }
```

`MemoryGraph` (`src/kv_cache/graph.rs`) unifies placement and transfers:

```rust
impl MemoryGraph {
    /// Reserve one node per physical instance (replaces `reserve_pp_node` + `add_nic_node`).
    pub fn reserve_node(&mut self, pool: PoolId, nic: &NicTemplate) -> usize;
    pub fn end_node(&mut self, node: usize) -> Result<(), String>;
    pub fn node_live(&self, node: usize) -> Option<bool>;

    /// Attach a worker across `nodes` (len 1 for W = 1, packed up to `per_node`; len P for PP).
    /// Returns the allocated `WorkerId` (one graph worker per replica; DP-attention allocates `ranks`).
    pub fn attach_worker(
        &mut self,
        pool: PoolId,
        cluster: &ClusterSpec,
        nodes: &[usize],
    ) -> Result<WorkerId, String>;

    /// Unified KV transfer API (single-flow = 1-leg case when `from_layers.len() == 1 && to_layers.len() == 1`).
    /// Deletes: `submit_handoff`, `submit_migration`, `estimate_handoff`, `estimate_migration`,
    /// `estimate_migration_after_node`, `project_migration_queue`.
    pub fn submit_kv_transfer(
        &mut self,
        id: &str,
        spec: &KvTransferSpec<'_>,
        now: f64,
    ) -> Result<smallvec::SmallVec<[KvLeg; 1]>, String>;
    pub fn cancel_kv_transfer(&mut self, id: &str) -> Option<Vec<KvLeg>>;
    pub fn estimate_kv_transfer(&self, spec: &KvTransferSpec<'_>) -> Result<f64, String>;
    pub fn project_kv_queue(
        &self,
        active: &[String],
        slots: usize,
        pending: &[KvTransferSpec<'_>],
        now: f64,
    ) -> Result<Vec<Admitted>, String>;
    pub fn take_kv_legs(&mut self, id: &str) -> Option<Vec<KvLeg>>;
    pub fn take_transfer_stat(&mut self, id: &str) -> Option<FlowStat>;
}
```

**Fast path for 1-leg transfers:** When `from_layers.len() == 1 && to_layers.len() == 1`, `submit_kv_transfer` submits one flow directly with `id` (no `@0>0` allocation when unnecessary, or uniform `KvLeg` with `SmallVec<[KvLeg; 1]>`), avoiding heap churn on P = 1 P/D and migration hot paths. `Engine::handoff_connector()` reads `self.topology.handoff_connector` (explicit config from `[engine] handoff_connector`, default `Nixl`; validated against `handoff_protocol != "off"` when `Nixl` is used with `P > 1`).

### (d) `Inst` / `Replica` / Lifecycle & Runtime API (`spotlab/src/driver/instances.rs`, `spotlab/src/driver/runtime.rs`)

```rust
// spotlab/src/driver/instances.rs

/// Physical instance: unit of billing, victim exposure, CRN slot, NIC node, and boot/checkpoint state.
/// Does NOT own logical replica execution state or `is_pp` flags.
pub struct Inst {
    pub phys: PhysicalInstance,
    pub role: Role,
    pub pool_id: PoolId,
    pub node: Option<usize>,                  // 1-to-1 MemoryGraph node
    pub booted: bool,
    pub checkpoints: BTreeSet<(LayoutId, usize)>,
    pub resident_stage: Option<(LayoutId, usize)>,
    pub launched_standby: bool,
    pub standby: bool,                        // true while unassigned standby
    pub state: LifecycleState,
    /// GPU slices currently assigned to logical replicas on this instance (packed W = 1 has up to k).
    pub gpu_slices: Vec<Option<ExecutionKey>>,
    pub il_workers: Vec<u32>,                 // historical record for instances.jsonl
    pub launched_s: Time,
    pub pending_start_s: Option<Time>,
    pub running_s: Option<Time>,
    pub ready_s: Option<Time>,
    pub promoted_s: Option<Time>,
    pub promote_applied_s: Option<Time>,
    pub noticed: Option<(Time, Time)>,
    pub end: Option<(Time, EndKind)>,
    pub cause_event_id: Option<EventId>,
    pub cause_instance: Option<InstanceId>,
    pub promote_cause_instance: Option<InstanceId>,
    pub promote_cause_event_id: Option<EventId>,
    pub load: Option<ActiveLoad>,
    pub gen: u64,
    pub draining_since: Option<Time>,
    pub purpose: LaunchPurpose,
}

#[derive(Clone, Debug)]
pub struct MemberSlot {
    pub occupant: Option<InstanceId>,
    pub gpu_slots: Vec<u32>,
    pub launch_req: Option<LaunchRequest>,
    pub physical_gen: Option<u64>,
    pub retry_timer_armed: bool,
    pub loading: bool,
    pub loaded: bool,
    pub ready: bool,
}

/// Logical replica: width W >= 1 (`slots.len() == layout.width`).
pub struct Replica {
    pub id: ReplicaId,
    pub role: Role,
    pub market: Market,
    pub instance_type: String,
    pub layout: LayoutId,
    pub generation: u64,
    pub state: ReplicaState,
    pub slots: Vec<MemberSlot>,
    pub worker: Option<WorkerId>,
    pub authorized: bool,
    pub draining: bool,
    pub draining_since: Option<Time>,
    pub init_s_override: Option<f64>,
    pub in_txn: bool,
}

/// Per-layout static parameters (one unified struct for W = 1 and W >= 2).
#[derive(Clone, Debug)]
pub struct LayoutSpec {
    pub id: LayoutId,
    pub width: usize,                         // W >= 1
    pub gpus_per_member: u32,
    pub stages: Vec<WeightLoad>,              // len == width
    pub init_s: f64,                          // lifecycle.init_s (W=1) or pp_restart_s (W>=2)
    pub reload: ReloadMode,                   // RemoteAll | LocalSurvivors
    pub local_bytes_per_s: Option<f64>,
    pub deser_bytes_per_s: f64,
    pub retain_checkpoints: bool,
    pub stage_info: Vec<StageInfo>,           // layer/weight metadata (SpotServe)
}
```

`ReplicaRuntime` (`spotlab/src/driver/runtime.rs`) exposes a clean API to `Driver` and `LossPipeline`:

```rust
pub(crate) struct ReplicaRuntime {
    pub replicas: Vec<Replica>,
    pub role_epochs: BTreeMap<Role, RoleEpoch>,
    pub layouts: BTreeMap<Role, Vec<LayoutSpec>>,  // planned layout at index 0
    pub worker_to_exec: BTreeMap<WorkerId, ExecutionKey>,
    pub member_to_execs: BTreeMap<InstanceId, BTreeSet<ExecutionKey>>, // packed W=1 has k entries
    pub reservations: BTreeMap<InstanceId, Vec<MemberKey>>,
    pub flows_by_donor: BTreeMap<InstanceId, BTreeSet<String>>,        // fixes SpotServe #2
    pub pending_activations: BTreeMap<ExecutionKey, WorkerId>,
    pub txn: Option<ReshardTxn>,                                       // SpotServe role-wide txn
    pub events: Vec<ReplicaEventRec>,
}

impl Driver {
    pub(crate) fn rt_setup_fleet(&mut self, fleet: &[FleetEntry]) -> Result<(), String>;
    pub(crate) fn rt_apply_reconfigure(&mut self, id: ActionId, plan: Plan) -> Result<ActionOutcome, String>;
    pub(crate) fn rt_stage_done(&mut self, inst: InstanceId, stage: Stage, gen: u64) -> Result<(), String>;
    pub(crate) fn rt_flow_done(&mut self, fid: &str) -> Result<(), String>;
    pub(crate) fn rt_drain_replica(&mut self, key: ExecutionKey) -> Result<(), String>;
    pub(crate) fn rt_kill_replica_workers(&mut self, key: ExecutionKey) -> Result<Vec<FailedInfo>, String>;
    pub(crate) fn rt_on_member_notice(&mut self, inst: InstanceId, deadline: Time) -> Result<Vec<ExecutionKey>, String>;
    /// Cancels both inbound loads on `inst` AND outbound donor legs (`flows_by_donor`), and returns
    /// every affected `ExecutionKey` (empty for an idle standby).
    pub(crate) fn rt_cancel_incident_flows(&mut self, inst: InstanceId) -> Result<(), String>;
    pub(crate) fn rt_activate_ready(&mut self) -> Result<Vec<ExecutionKey>, String>;
    /// Re-arms a txn held in `TxnPhase::HeldForDetection` when `cause` is detected.
    pub(crate) fn rt_on_cause_detected(&mut self, cause: CauseId) -> Result<(), String>;
}
```

### (e) Loss / Detection Records & `ControllerView` (`spotlab/src/driver/loss.rs`, `spotlab/src/driver/view.rs`)

```rust
// spotlab/src/driver/loss.rs

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CauseId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HoldKey {
    pub cause: CauseId,
    pub req_idx: usize,
    pub attempt: u32,
}

#[derive(Clone, Debug)]
pub struct LostAttempt {
    pub req_idx: usize,
    pub id: RequestId,
    pub attempt: u32,
    pub worker: Option<WorkerId>,
    pub reason: FailKind,
    /// `t_k` for kill-time failures; `t_d` for window arrivals.
    pub failed_at: Time,
}

/// Snapshot of pre-kill visible state held until `detect_at` so `ControllerView` hides the loss.
#[derive(Clone, Debug)]
pub struct HiddenInstSnapshot {
    pub cause: CauseId,
    pub id: InstanceId,
    pub prev_state: LifecycleState,
    pub prev_noticed: Option<(Time, Time)>,
    pub prev_standby: bool,
    pub prev_draining_since: Option<Time>,
    pub detect_at: Time,
}

#[derive(Clone, Debug)]
pub struct HiddenReplicaSnapshot {
    pub cause: CauseId,
    pub key: ExecutionKey,
    pub prev_state: ReplicaState,
    pub prev_worker: Option<WorkerId>,
    pub prev_slots: Vec<SlotOccupancy>,
    pub prev_role_epoch: RoleEpoch,
    pub detect_at: Time,
}

#[derive(Debug)]
pub struct PendingDetection {
    pub cause: CauseId,
    pub role: Role,
    pub detect_at: Time,
    pub occurred_at: Time,
    /// Physical victims in this cause (empty for retirement-only causes).
    pub victims: Vec<PhysicalLoss>,
    /// Affected executions in `ReplicaId` order (empty for an unassigned standby loss).
    pub affected: Vec<AffectedExecution>,
    pub lead_zero: bool,
}

#[derive(Debug)]
pub struct AffectedExecution {
    pub failed_key: ExecutionKey,
    pub successor_key: ExecutionKey,
    pub dead_worker: Option<WorkerId>,       // killed via `kill_worker_deferred`
    pub kill_failures: Vec<LostAttempt>,     // ordered as returned by Engine::step
}

#[derive(Default)]
pub struct LossPipeline {
    next_cause: u64,
    /// Pending detections keyed by `(OrdF64(detect_at), CauseId)` — sole source for `C_DETECT` and `tail_end`.
    pub pending: BTreeMap<(OrdF64, CauseId), PendingDetection>,
    /// Per-cause holds respected by BOTH `Ctx::resubmit` and `Ctx::drop_requests`.
    pub holds: BTreeSet<HoldKey>,
    pub holds_by_req: BTreeMap<(usize, u32), BTreeSet<CauseId>>,
    /// Per-cause visibility masks read by `ControllerView`.
    pub hidden_insts: BTreeMap<InstanceId, HiddenInstSnapshot>,
    pub hidden_replicas: BTreeMap<ReplicaId, HiddenReplicaSnapshot>,
    pub hidden_epochs: BTreeMap<Role, Vec<(CauseId, RoleEpoch)>>,
    pub hidden_causes: BTreeSet<CauseId>,
    /// Per-role detection counters for `summary.detection`.
    pub stats_by_role: BTreeMap<Role, RoleDetectStats>,
}
```

`ControllerView<'a>` (`spotlab/src/driver/view.rs`) wraps `(&Driver, &LossPipeline)` and enforces visibility invariants for every `Ctx` read (§3.3):

```rust
pub(crate) struct ControllerView<'a> {
    d: &'a Driver,
}

impl<'a> ControllerView<'a> {
    pub fn new(d: &'a Driver) -> Self { Self { d } }
    pub fn instance_view(&self, id: InstanceId, load: &BTreeMap<u32, (u32, u32, f64)>) -> Option<InstanceView>;
    pub fn visible_instances(&self, load: &BTreeMap<u32, (u32, u32, f64)>) -> Vec<InstanceView>;
    pub fn replica_view(&self, id: ReplicaId) -> Option<ReplicaView>;
    pub fn role_replicas(&self, role: Role) -> Vec<ReplicaView>;
    pub fn role_epoch(&self, role: Role) -> RoleEpoch;
    pub fn is_inst_hidden_dead(&self, id: InstanceId) -> bool;
    pub fn hidden_causes_for_instances(&self, ids: impl IntoIterator<Item = InstanceId>) -> BTreeSet<CauseId>;
    pub fn worker_visible_live(&self, w: WorkerRef) -> bool;
}
```

### (f) `RecoveryPolicy` Trait & `Ctx` Actions (`spotlab-core/src/{types,traits}.rs`, `spotlab/src/policy/tags.rs`)

```rust
// spotlab-core/src/types.rs (unified replica-keyed types; replaces PpReplicaView, PpPlan, PpFailure, etc.)

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplicaView {
    pub key: ExecutionKey,
    pub role: Role,
    pub layout: LayoutId,
    pub market: Market,
    pub instance_type: String,
    pub state: ReplicaState,
    pub members: Vec<ReplicaMember>,
    pub slots: Vec<SlotOccupancy>,
    pub workers: Vec<WorkerRef>,              // leader worker ref(s) if Serving/Draining
    pub draining_since: Option<Time>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlotTarget {
    Vacant,
    Launch(LaunchRequest),
    KeepReservation(InstanceId),
    Use(InstanceId),
    /// Absorbs `assign_pp_standby` and `promote_standby`: promotes a booted standby `Inst`
    /// into this slot (for packed W = 1, a single `Plan` places k width-1 replicas on the same `Inst`).
    PromoteStandby(InstanceId),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub role: Role,
    pub scope: PlanScope,                     // Single | RoleWide { expected: RoleEpoch, retire: Vec<ExecutionKey> }
    pub cutover: Cutover,                     // WhenStopped | AtBatchBoundary
    pub replicas: Vec<ReplicaPlan>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LostRequest {
    pub req_idx: usize,                       // buffer index (stable replay order key)
    pub id: RequestId,
    pub attempt: u32,
    pub instance: Option<InstanceId>,
    pub reason: FailKind,
    pub failed_at: Time,                      // t_k for kill-time failures; t_d for window arrivals
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ReplicaLost {
    pub role: Role,
    /// `None` only for an unassigned standby loss (no execution affected).
    pub failed_execution: Option<ExecutionKey>,
    /// Next execution generation eligible for `reconfigure`, if `failed_execution.is_some()`.
    pub expected_repair: Option<ExecutionKey>,
    pub cause: LossCause,                     // PhysicalLoss { victims, head_lost } | Retirement(RetirementKind)
    /// Ordered `(req_idx, attempt)` replay list: kill-time attempts first, then window arrivals,
    /// in removal order.
    pub failures: Vec<LostRequest>,
    pub lead_zero: bool,
    pub occurred_at: Time,
    pub detect_at: Time,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ActionId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionError {
    Unsupported,
    InvalidPlan,
    StaleGeneration,
    StaleRoleEpoch,
    UnavailableTarget,
    Conflict,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ActionOutcome {
    Applied { keys: Vec<ExecutionKey>, transaction: Option<RoleTxnId> },
    Rejected(ActionError),
}
```

```rust
// spotlab-core/src/traits.rs

pub trait Ctx {
    fn now(&self) -> Time;

    // ---- Filtered through ControllerView ----
    fn instances(&self) -> Vec<InstanceView>;
    fn instance(&self, id: InstanceId) -> Option<InstanceView>;
    fn replica(&self, id: ReplicaId) -> Option<ReplicaView>;
    fn role_replicas(&self, role: Role) -> Vec<ReplicaView>;
    fn role_epoch(&self, role: Role) -> RoleEpoch;
    fn layouts(&self, role: Role) -> Vec<(LayoutId, usize)>;
    fn layout_stages(&self, role: Role, layout: LayoutId) -> Vec<StageInfo>;
    fn resident_stage(&self, inst: InstanceId) -> Option<(LayoutId, usize)>;
    fn replica_kv_bytes(&self, id: ReplicaId) -> u64;
    fn transaction(&self, role: Role) -> Option<RoleTxnId>;
    fn planned_placement(&self, role: Role) -> Vec<((String, Market), usize)>;
    fn request_progress(&self, r: &RequestId) -> Option<RequestProgress>;

    // ---- Network & worker queries (filtered through ControllerView) ----
    fn flow_estimate_s(&self, bytes: u64, src: &Endpoint, dst: &Endpoint) -> Option<f64>;
    fn migration_estimate_s(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<f64>;
    fn migration_after_projection(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<(Time, f64)>;
    fn migration_copying(&self, req: &RequestId) -> bool;
    fn handoff_estimate_s(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<f64>;
    fn workers(&self, id: ReplicaId) -> Vec<WorkerRef>;
    fn worker_requests(&self, w: WorkerRef) -> Vec<RunningView>;
    fn worker_free_blocks(&self, w: WorkerRef) -> Option<u64>;
    fn worker_free_seq_slots(&self, w: WorkerRef) -> Option<u32>;
    fn migration_blocks(&self, req: &RequestId) -> Option<u64>;
    fn migration_bytes(&self, req: &RequestId) -> Option<u64>;
    fn prefill_estimate_s(&self, tokens: u32, w: WorkerRef) -> Option<f64>;
    fn decode_step_estimate_s(&self, w: WorkerRef) -> Option<f64>;
    fn expected_commits_per_pass(&self, w: WorkerRef) -> Option<f64>;
    fn worker_gpus(&self, w: WorkerRef) -> Option<u32>;
    fn kv_bytes_for_tokens(&self, w: WorkerRef, tokens: u32) -> Option<u64>;
    fn oracle_target_output_tokens(&self, _req: &RequestId) -> Option<u32> { None }

    // ---- Actions ----
    /// Unified membership & standby promotion action (replaces `reconfigure_pp`, `assign_pp_standby`,
    /// `promote_standby`, and active `launch`).
    fn reconfigure(&mut self, plan: Plan) -> Result<ActionId, ActionError>;
    /// Launch an unassigned standby `Inst` (OPF, `pp_shrink`, `pp_spotserve`).
    fn launch_standby(&mut self, r: LaunchRequest) -> LaunchOutcome;
    fn drain_replica(&mut self, key: ExecutionKey);
    fn kill_workers(&mut self, key: ExecutionKey);
    fn terminate(&mut self, inst: InstanceId);
    fn resubmit(&mut self, reqs: &[RequestId], at: Time);
    fn drop_requests(&mut self, reqs: &[RequestId]);
    fn set_timer(&mut self, t: Time, tag: u64);
    fn migrate(&mut self, req: &RequestId, dst: WorkerRef) -> MigrationId;
    fn cancel_migration(&mut self, id: MigrationId);
    fn evict(&mut self, req: &RequestId);
    fn note(&mut self, n: PolicyNote);
    fn fail(&mut self, msg: String) { panic!("policy error: {msg}") }
}

pub trait RecoveryPolicy: Send {
    fn name(&self) -> &'static str;
    /// Fired when member `inst` receives a positive-lead notice (once per affected replica in
    /// `ReplicaId` order, or with `execution: None` for an unassigned standby).
    fn on_member_notice(
        &mut self,
        ctx: &mut dyn Ctx,
        execution: Option<ExecutionKey>,
        inst: InstanceId,
        deadline: Time,
    );
    /// Fired at detection for every replica loss or standby-only loss. Default: resubmit all
    /// `lost.failures` at `ctx.now()`.
    fn on_replica_lost(&mut self, ctx: &mut dyn Ctx, lost: &ReplicaLost) {
        let ids: Vec<_> = lost.failures.iter().map(|f| f.id.clone()).collect();
        if !ids.is_empty() {
            ctx.resubmit(&ids, ctx.now());
        }
    }
    /// Request-only failures with no replica loss (`NoWorker`, `Evicted`). Default: resubmit now.
    fn on_request_failed(&mut self, ctx: &mut dyn Ctx, failed: &[FailedInfo]) {
        let ids: Vec<_> = failed.iter().map(|f| f.id.clone()).collect();
        if !ids.is_empty() {
            ctx.resubmit(&ids, ctx.now());
        }
    }
    /// Fired when a replica activates (`Some(key)`) or an unassigned standby boots (`None, Some(inst)`).
    fn on_replica_ready(
        &mut self,
        _ctx: &mut dyn Ctx,
        _execution: Option<ExecutionKey>,
        _standby: Option<InstanceId>,
    ) {}
    fn on_replica_drained(&mut self, _ctx: &mut dyn Ctx, _execution: ExecutionKey) {}
    fn on_timer(&mut self, _ctx: &mut dyn Ctx, _tag: u64) {}
    fn on_migration(&mut self, _ctx: &mut dyn Ctx, _ev: &MigrationReport) {}
    fn on_action(&mut self, _ctx: &mut dyn Ctx, _id: ActionId, _outcome: &ActionOutcome) {}
    fn set_role_targets(&mut self, _targets: &BTreeMap<Role, u32>) {}
    fn probe_deferrals(&self, _role: Role) -> ProbeDeferrals { ProbeDeferrals::default() }
}
```

```rust
// spotlab/src/policy/tags.rs — shared by every policy; deletes TAG_BASE bit-hacks & Retries
pub struct TagAlloc<T> {
    next: u64,
    pending: BTreeMap<u64, T>,
}
impl<T> TagAlloc<T> {
    pub fn arm(&mut self, ctx: &mut dyn Ctx, t: Time, payload: T) -> u64;
    pub fn take(&mut self, tag: u64) -> Option<T>;
    pub fn cancel_where(&mut self, pred: impl FnMut(&T) -> bool);
}
```

### (g) Output Schema (`outputs.v3`) (`spotlab/src/driver/{outputs,record,observe,passes}.rs`, `tools/common/outputs_schema.py`, `analysis/`)

Every run — regardless of `P = 1` or `P >= 2` — writes `"schema": "outputs.v3"` in `outputs.json`.

**Rust record types (`spotlab/src/driver/outputs.rs`, `record.rs`):**

```rust
#[derive(Clone, Debug)]
pub struct ReplicaEventRec {
    pub time: Time,
    pub key: ExecutionKey,
    pub role: Role,
    pub transition: &'static str,     // "planned" | "attached" | "joined" | "drained" | "invalidated"
    pub state: ReplicaState,
    pub width: usize,
    pub layout: LayoutId,
    pub worker: Option<WorkerId>,
    pub members: Vec<InstanceId>,
    pub failure: Option<ReplicaLost>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct RoleReplicaSummary {
    pub planned_width: usize,
    pub orphaned_replica_s: f64,
    pub reconfiguring_replica_s: f64,
    pub degraded_replica_s: f64,      // serving at width < planned_width + orphaned + reconfiguring
    pub serving_replica_s_by_p: BTreeMap<usize, f64>,
    pub detect_s: f64,
    pub init_s: f64,
    pub reload: ReloadMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spotserve: Option<serde_json::Value>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct RoleDetectStats {
    pub detect_s: f64,
    pub deferred_kills: u64,
    pub routed_to_dead: u64,
    pub failed_at_detect: u64,
}
```

**Parquet tables & columns (changes from `outputs.v1`/`v2`):**
- `replica_events.parquet` (`replica_events.v1`, **always written** at every level for every role, replacing PP-only `pp_replica_events.parquet`): `t_s: f64`, `seq: u64`, `role: dict`, `replica_id: u64`, `generation: u64`, `layout_id: u64`, `transition: dict`, `state: dict`, `p: u32`, `worker: u32?`, `member_ids: list<u64>`, `causal_instance_ids: list<u64>`, `causal_event_ids: list<u64?>`, `failure_json: utf8?`.
- `ts_replica.parquet` (`ts_replica.v2`, per-member attribution): adds `replica_id: u64`, `member_slot: u16` alongside `worker: u32`, `instance: u64`. Each member of a `W >= 2` replica is registered individually with `Observer` (fixing slot-0 attribution at `pp.rs:479`); `state` reflects that member's own noticed/draining/serving state, while `running`/`waiting`/`kv_util`/`iters`/`busy_s` report the replica's execution gauges. `worker_instance(worker)` resolves stage 0 for entry/hand-off source and last stage (`W - 1`) for completion.
- `--passes` tables (**always available for every `P`**): `passes.parquet` (`passes.v2`: `pass, pool, worker, replica_id, start_s, end_s, entries, rows, seq, step?`), `pass_entries.parquet` (`pass_entries.v1`: unchanged), `pass_stages.parquet` (`pass_stages.v1`, replacing `pp_stages.parquet`: `pass, stage, stages, tau_s, compute_start_s, compute_end_s, hop_start_s?, hop_end_s?, wire_bytes?`; `P = 1` writes 1 row per pass with `hop_* = null`).

**`summary.json` additions (every run):**
- `summary.replicas`: map `role -> RoleReplicaSummary` for **every** configured role (replaces PP-only `summary.pp`).
- `summary.detection`: present whenever **any** role has `detect_s > 0`, containing aggregate `{ deferred_kills, routed_to_dead, failed_at_detect }` plus `by_role: { <role>: RoleDetectStats }`.

---

## 3. Ordering, Visibility, and Correctness Contracts

### 3.1 Same-Time Ordering Contract

At any timestamp `t`, `Driver::run` executes events in this deterministic sequence:

| Phase | Owner | What runs at `t` | Deterministic tie-break |
|---|---|---|---|
| **0. Engine completions** | `Engine::step` | Pop queued engine events (`ev.time <= t`): `WorkerKilled`/`Report` (`first = true`), `BatchRetire`, `StageDone`, `HopDone`, `FlowDrain`, `HandoffStart`, `PrefetchDue`, `WorkerJoin`, `WorkerRetire`, `Arrival`. At `P = 1`, `BatchRetire` inline-chains form→submit **iff** `external_fence > t` and `next_queued_event_time() > t`; else queues `StartIntent::Form`. | `(time, !first, seq)` (`engine.rs:1061`); flows by flow id (`:3692`); hand-offs by request id (`:5198`). |
| **1. Detections** | `LossPipeline` | Pop `PendingDetection` (`detect_at <= t`) from `C_DETECT`. Call `Engine::finish_removal` on dead workers (step kill reports), clear `ControllerView` masks, release per-cause holds, free deferred CRN slots, re-arm any txn held on `CauseId`, queue `ReplicaLost`. | `(detect_at, CauseId)`; within `CauseId`, `affected` by `ReplicaId`. |
| **2a. Deadline kills** | `Driver` | Pop `C_KILL` at `t`. Settle `Inst` physically, cancel incident flows (inbound + outbound donor), call `kill_worker`, step kill reports, record immediate loss (`lead_zero = false`). | `InstanceId` ascending. |
| **2b. Pool events** | `Driver` | Pop `EnvironmentProcess` events (`ev.t <= t`). Update `Availability`, select exposed victims, draw notice lead. Positive lead: mark noticed, push `C_KILL(t + lead)`. Zero lead: settle `Inst` + incident flows; if `detect_s > 0`, `kill_worker_deferred` + enqueue `PendingDetection(t + detect_s)`, else `kill_worker` immediate. | `EventId` ascending; victims `InstanceId` ascending. |
| **3. Notice drains & re-routes** | `ReplicaRuntime` | For live instances noticed at `t`: cancel startup stages if non-serving; else `drain_worker`, set worker deadline to `min` member deadline, `take_unstarted` → buffer. | `InstanceId`, then `ReplicaId`. |
| **4. Stages & NIC caps** | `ReplicaRuntime` | Pop `C_STAGE` (`LaunchStart`, `BootDone`, `LoadDone`, `InitDone`) and `C_NIC` (`set_edge_capacity`) at `t`. Ready replicas enter `pending_activations` (published at Phase 8). | `(time, class, key)`. |
| **5. Policy callbacks** | `Driver` | Dispatch: (5a) `on_replica_lost`, (5b) `on_request_failed`, (5c) `on_member_notice`, (5d) `on_replica_drained`, (5e) `on_replica_ready`, (5f) `on_action`. Apply queued actions after each callback; `kill_workers`/`terminate` steps kill reports and dispatches resulting `on_replica_lost` immediately. | `CauseId` / `ReplicaId` / `InstanceId` / `ActionId` ascending. |
| **6. Timers** | `Driver` | Pop `C_TIMER` at `t`, call `on_timer`. | `(time, tag)` ascending. |
| **7. Timeouts & arrivals** | `Driver` | Check `T_abandon`/`T_gap` (cancelling in-engine requests and dropping abandoned sessions). Pull releases (`release_t <= t`), submit due `Pending` requests if gate open (`Arrival` at `t`), flush `MigrationReport`s. | `(deadline, req_idx)`; `(due, seq)`. |
| **8. Start-intent fence** | `Driver` ↔ `Engine` | When `next_queued_event_time() > t` and `next_external() > t`: publish `pending_activations` / SpotServe cutover or publish (if fence intact), then drain `Engine::flush_next_start()`. | FIFO `StartIntent`; activations by `ExecutionKey`. |

**Pinning tests (WP2, WP4, WP5):** `tie_retire_and_kill_at_same_t` (retire commits before kill, no form before kill), `tie_hop_and_nic_burst_expiry` (hop reads baseline cap), `tie_arrival_and_retire_p1` (tied arrival enters formed batch), `tie_mixed_lead_loss_on_pp_replica` (one immediate `ReplicaLost`, `lead_zero = false`), `tie_timeout_while_held_for_detection` (timed-out request omitted at `t_d`), `tie_two_detections_same_t` (`(detect_at, CauseId)` order).

### 3.2 Replay Order & Request-Only Failures

- `ReplicaLost.failures: Vec<LostRequest>` carries ordered `(req_idx, attempt)` items in exact replay order: (1) kill-time failures from `fail_replica_work` (rank, then running/waiting/handoff order) filtered to `Status::HeldFailed` holding a `HoldKey` for this `CauseId`, followed by (2) window failures from `finish_removal` in `DeadInbox::requests` arrival order.
- Holds for `cause` are cleared immediately before dispatching `on_replica_lost`. Both `Ctx::resubmit` and `Ctx::drop_requests` skip/reject any request still present in `holds_by_req` for another undetected cause.
- Non-replica failures (`FailKind::NoWorker`, `FailKind::Evicted`) bypass `LossPipeline` and invoke `RecoveryPolicy::on_request_failed`.

### 3.3 Per-Cause Visibility Contract (`ControllerView`)

Visibility is keyed by `(CauseId, InstanceId, ExecutionKey, RoleEpoch)`:
- **Standby-only loss:** zero-lead kill of an unassigned standby under `detect_s > 0` creates a `PendingDetection { affected: [], victims: [inst] }` and `HiddenInstSnapshot`. At `t_d`, the mask clears, `slots.free` runs, and `on_replica_lost` fires with `failed_execution: None`.
- **Known + hidden coexistence:** a hidden loss `CauseId(1)` on instance `A` and a known loss `CauseId(2)` on instance `B` coexist cleanly. `ControllerView` masks `A` while exposing `B`; a SpotServe txn fenced on `B` aborts immediately while one fenced on `A` enters `TxnPhase::HeldForDetection { blocked_by: {CauseId(1)} }` and aborts at `t_d` without livelocking.

| Read / Action | Pre-detection behavior (`t < t_d` for hidden cause `C`) |
|---|---|
| `instances()` / `instance(id)` | Returns `HiddenInstSnapshot` (`alive`, pre-kill `state`/`notice_deadline`, zero load gauges). |
| `replica(id)` / `role_replicas(role)` | Returns `HiddenReplicaSnapshot` (pre-kill `ExecutionKey`, `ReplicaState::Serving`, pre-kill slots/workers). |
| `role_epoch(role)` | Returns oldest masked `prev_role_epoch` in `hidden_epochs[role]`. |
| `worker_requests` / `worker_free_blocks` / `worker_free_seq_slots` | Dead deferred worker reports `[]`, full free blocks, full free seq slots (`arch.md` §8.9); `hbm_pool_stats` zeroes used bytes at `kill_worker_deferred`. |
| `flow_estimate_s` / `migration_estimate_s` / `handoff_estimate_s` | `end_node` retains NIC edges for read-only estimates while rejecting flow submission; returns finite nominal estimate. |
| `reconfigure(plan)` targeting hidden-dead `Inst` | Validated against real state on apply: `Use`/`PromoteStandby` on a hidden-dead `Inst` returns `ActionError::UnavailableTarget` (never attaches onto a dead node); post-apply death holds SpotServe txn until `t_d`. |
| `drain_replica` / `kill_workers` on hidden-dead execution | No-op; does not advance `t_d`. |
| `migrate(req, dst)` to hidden-dead `dst` | Returns `MigrationId`; engine aborts with `AbortReason::DestKilled` on connect, without advancing `on_replica_lost` before `t_d`. |
| CRN slot reuse (`Slots`) | `Slots::free` defers to `t_d` for deferred kills (`inst.alive()` already excludes `inst` from victim mapping at `t_k`), preventing slot collision with visible instances during `[t_k, t_d)`. |

### 3.4 Packed Width-1 Replicas

A packed `Inst` (`k = GPUs / TP`) hosts `k` width-1 `Replica`s sharing `Inst.node` and disjoint `gpu_slices[0..k]`:
- **Notice:** marks `Inst.noticed`, drains and re-routes all `k` replicas, fires `on_member_notice` per replica in `ReplicaId` order.
- **Physical kill:** cancels `Inst`'s loads once, settles `Inst` once, kills all `k` workers, creates **one** `PendingDetection` (`CauseId`) listing all `k` `AffectedExecution`s in `ReplicaId` order. At `t_d`/`t_k`, `on_replica_lost` fires per replica in `ReplicaId` order; replacement launches one `Inst` and binds all `k` replicas onto its slices (`Launch` + `KeepReservation`).
- **Standby promotion:** one `Plan` binds all `k` width-1 replicas onto one promoted standby `Inst`.
- **Tests (WP4–WP6):** `packed_w1_kill_invalidates_all_k_replicas_under_one_cause`, `packed_w1_deferred_kill_hides_all_k_until_detect`, `packed_w1_standby_promotion_binds_k_replicas_on_one_inst`.

### 3.5 Shrunk Width-1 Replica vs Configured `P = 1` Replica

| Property | Determined by | Shrunk `P >= 2 → W = 1` | Configured `P = 1` |
|---|---|---|---|
| `HandoffConnector` | Role config (`[engine] handoff_connector`) | Role config (default `Nixl`) | Role config (default `Nixl`) |
| Hand-off pin/hold (`known - 1`, stuck-head release) | Always on | On | On |
| Executor `Timeline` & `Q` | Current `W` & `QueueMode` | `Timeline::Pass`, `Q ∈ {1, 2}` | `Timeline::Pass`, `Q ∈ {1, 2}` |
| KV capacity & `init_s` | Active `LayoutSpec` | Shrink layout | Planned layout |
| Degraded time (`summary.replicas`) & restore | `W < planned_width` | Degraded (`1 < P`), restore eligible | Full width (`1 == 1`) |

---

## 4. Work Packages for Parallel Implementation

**Day-0 prerequisite (WP0, ~30 min, coordinator):** Commit the shared type-definition files (`src/scheduler/batch_types.rs`, `src/kv_cache/transfer_types.rs`, `spotlab-core/src/{types,traits}.rs`) with minimal compile stubs so **WP1–WP7 branch in parallel and compile cleanly against identical signatures**.

| WP | Name | Owned files (exclusive) | Shared files (function-level ownership) | Provides | Consumes | Stubs/shims allowed |
|---|---|---|---|---|---|---|
| **WP1** | `sched-core` | `src/request/request.rs`, `src/scheduler/{scheduler,decision,mod}.rs`, deletes `src/scheduler/pp.rs` | None | §2(a) `form_batch`/`submit_batch`/`retire_batch`, inline `InflightState`, `ReqKey` | WP0 `batch_types.rs` | Keep temporary `schedule_step` wrapper over `form+submit+retire` so `engine.rs` compiles until WP2 merges |
| **WP2** | `engine-pipe` | NEW `src/simulation/engine/pipe.rs`, deletes `pp_stage.rs`; `src/config/{pipeline,scheduler}.rs` | `src/simulation/engine.rs`: ONLY `Worker`, `PoolSpec`, `Engine::step`, `advance_to`, `set_external_fence`, `flush_next_start`, `maybe_wake_worker`, `fail_replica_work`, `kill_worker*`, `finish_removal`, `cancel_request`, `evict_request`, `pass_event_stats`; deletes `PendingPass`, `settle_passes`, `defer_commit`, `handle_worker_ready`, `run_iteration_in` | §2(b) `BatchPipe`, `Timeline`, `StartIntent`, `PassEventStats` | WP1 §2(a), WP3 §2(c) | Compiles against WP0 `batch_types.rs` + tiny `compat_shim.rs` (deleted at Wave A merge) |
| **WP3** | `kv-transport` | `src/kv_cache/graph.rs`, `src/simulation/engine/pd.rs`, `src/simulation/engine/migration.rs` (transport calls), `spotlab/src/driver/build/network.rs` | `src/simulation/engine.rs`: ONLY `start_handoff`, `deliver_drained`, `add_worker_at`, `reserve_node`, `end_node`; `spotlab/src/driver/config.rs`: ONLY `handoff_connector` parsing/validation | §2(c) unified `submit_kv_transfer` / `estimate_kv_transfer` / `project_kv_queue`, `HandoffConnector` config, 1-node-per-inst placement | WP0 `transfer_types.rs` | Thin deprecated forwarding aliases in `graph.rs` removed at Wave A merge |
| **WP4** | `driver-runtime` | NEW `spotlab/src/driver/runtime.rs`, `spotlab/src/driver/instances.rs`, `spotlab/src/driver/reshard.rs` (from `pp_reshard.rs`), deletes `spotlab/src/driver/pp.rs`; `spotlab/src/driver/build/{fleet,mod}.rs` | `spotlab/src/driver/mod.rs`: ONLY `Driver` struct fields, `run`, `external_step`, `setup_fleet`, `process_stages`, `start_load`, `execute_load_plan`, `on_flow_done`, `cancel_load`, `apply` | §2(d) `Inst`/`Replica`, `ReplicaRuntime`, unified lifecycle, SpotServe txn fixes (#1–#3) | WP2 §2(b), WP3 §2(c), WP5 §2(e) | Stub `LossPipeline` calls via trait/module signatures from WP0 until Wave B merge |
| **WP5** | `driver-loss-view` | NEW `spotlab/src/driver/loss.rs` (deletes `detect.rs`), NEW `spotlab/src/driver/view.rs`, `spotlab/src/driver/ctx.rs`, `spotlab/src/driver/buffer.rs` | `spotlab/src/driver/mod.rs`: ONLY `process_external`, `pool_event`, `end_instance`, `tail_end`, `absorb_failures`; `spotlab/src/driver/config.rs`: ONLY `detect_s`/`pp_detect_s` alias resolution | §2(e) `LossPipeline`, `HoldSet`, `ControllerView`, ordering phases 1/2/5/7 | WP0 traits/types, WP4 `rt_*` signatures | Unit-test `LossPipeline` + `ControllerView` with mock `Inst`/`Replica` fixtures before Wave B |
| **WP6** | `policies` | NEW `spotlab/src/policy/tags.rs`, `spotlab/src/policy/{mod,opf,migrate,hybrid,pp_shrink,pp_spotserve,reshard_plan}.rs`, deletes `pp_restart.rs`; `spotlab/src/driver/doubles.rs` | `spotlab/src/driver/config.rs`: ONLY `vllm_restart` policy alias mapping | §2(f) all 7 policies ported to replica-keyed `RecoveryPolicy`, `TagAlloc`, SpotServe fixes (#4, #6) | WP0 `spotlab-core` traits/types ONLY (zero driver internals!) | Runs 100% standalone against `doubles.rs` mock `Ctx` |
| **WP7** | `outputs-analysis` | `spotlab/src/driver/{outputs,record,observe,passes}.rs`, `tools/common/outputs_schema.py`, `tools/planner/outputs.py`, `analysis/{outputs,ledger,recovery,pp_exp,pp_ladder,pp_trace}.py`, `analysis/tests/*` | None | §2(g) `outputs.v3`, `replica_events.parquet`, `summary.replicas`, `summary.detection`, per-member `ts_replica`, `--passes` for all `P`, updated Python readers | Read-only getters on `ReplicaRuntime`, `LossPipeline`, `IterationInfo` | Compiles against read-only accessor stubs until Wave B merge |

### Per-Package Test Matrix

- **WP1 (`src/scheduler/scheduler.rs`):** sync `P = 1`/`P = 3` batching; async V2 placeholders/stagger/clip/cleanup; spec padding + verify cap at `max_model_len`; preemption stale-delivery; free-now running cancel; NIXL pin + released-skip recheck; `rewind_inflight`.
- **WP2 (`src/simulation/engine/pipe.rs`):** `Q ∈ {1, 2, P, P+1}`; `Timeline::Pass` asserts `pass_events <= passes_retired`; tie tests (`tie_retire_and_kill_at_same_t`, `tie_hop_and_nic_burst_expiry`, `tie_arrival_and_retire_p1`); DP-attention + spec under commit-at-retirement; PP config validation errors; `freeze_worker`/`worker_quiesced` at `P = 1`/`2`.
- **WP3 (`graph.rs`, `pd.rs`):** 1-leg vs multi-leg `submit/estimate/project` parity; `Nixl` vs `FirstTokenWithKv` at `P = 1`/`2`; packed `k` workers on one node; `end_node` estimate-only survival.
- **WP4 (`runtime.rs`, `tests.rs`):** unified lifecycle (`W = 1`/`2`); `packed_w1_*` tests; shrunk `W = 1` keeps role connector + degraded state; `reshard_held_publish_no_livelock`, `reshard_dead_donor_cancels_outbound_leg_no_publish`, `reshard_never_picks_noticed_donor`.
- **WP5 (`loss.rs`, `tests_detect.rs`):** §3.1 ties; replay order (kill-time then window); per-cause holds in `resubmit` and `drop_requests`; `ControllerView` (standby-only loss, known + hidden coexistence, CRN slot defer); `on_request_failed` vs `on_replica_lost`.
- **WP6 (`spotlab/src/policy/`):** all 7 policies against `doubles.rs`; packed `W = 1` replacement; `pp_spotserve` spot refusal does not starve OD; `TagAlloc` uniqueness; OPF replica-aware deficits (`W >= 2`).
- **WP7 (`spotlab/tests/outputs.rs`, `analysis/tests/`):** `outputs.v3` at `P = 1`/`2`; per-member `ts_replica`; `summary.replicas` & `summary.detection`; `--passes` at `P = 1`/`2`; `load_pp_replica_events` compat alias.

---

## 5. Integration and Gates

### Integration Order

```text
WP0 (contract types, 30 min)
 ├── Wave A (IL engine):   WP1 ∥ WP3  ──► merge ──► WP2 (delete compat_shim)
 └── Wave B (SpotLab):     WP4 ∥ WP5 ∥ WP6 ∥ WP7  ──► merge onto Wave A ──► rebuild bin/spotlab-run
```

1. **Wave A:** Merge WP1 + WP3 (disjoint files), then WP2 (delete `schedule_step`/`compat_shim`), pass `cargo test -p inference-lab`.
2. **Wave B:** Merge WP6, then WP4 + WP5 (disjoint functions in `driver/mod.rs`), then WP7. Rebuild `bin/spotlab-run` via `tools/cargo_shared.sh` before E2E/golden tests.
3. **One big adversarial semantic-merge review at the end** (different model/provider from implementers), **not** per package. Focus: same-time Engine↔Driver ordering, `ControllerView` leakage, packed `W = 1` accounting, SpotServe abort/publish races.

### Gates

1. **Full test suite** (on Colab via `burst` on the hub server):
   ```bash
   tools/cargo_shared.sh build --profile sim --bin spotlab-run --bin spotlab-refstats
   tools/cargo_shared.sh test --profile sim -p inference-lab -p spotlab-core -p spotlab
   .venvs/tools/bin/python -m pytest -q tools/tests analysis/tests
   ```
2. **Explained-diff rule for goldens:** `spotlab/tests/golden.rs`, `tools/goldens/pp1_reference.json` (`pp1_reference.py check`), and the PP reference bundle (`tools/pp_reference/` / `ppn_reference.json`) may be re-baselined only with a **one-line written reason per moved golden** in `GOLDEN.json` / `RECAPTURE_REASON` (expected: commit-at-retirement on kill-spanning passes, `nixl` default on `pd`, `outputs.v3`, per-member observer attribution).
3. **P = 1 perf guard:** `ff_2h` and `lh_2h` instruction counts (`perf stat -e instructions`) within **+1%** of `main` (`0b56388`), and `Engine::pass_event_stats()` asserts `pass_events <= passes_retired` (≤ 1 engine pass event per `P = 1` pass).
4. **AISim replay consistency:** `spotlab-run --mode ff` (`tools/validation/`) within **±0.15%** of AISim native replay.

---

## 6. Deleted Code List and Expected Line Shrinkage

| Deleted file / symbol | Location (`0b56388`) | Removed | Replaced by |
|---|---|---:|---|
| `src/scheduler/pp.rs` (`PpState`, `form/submit/retire_pp_batch`, `key()`) | `pp.rs:1-1695` | ~1,695 | Unified `Scheduler::{form,submit,retire}_batch` (+~450) |
| Legacy `schedule_step` + duplicate admission/preemption | `scheduler.rs:660-1256` | ~600 | Unified `form_batch` |
| `PendingPass`, `settle_passes`, `defer_commit`, `run_iteration_in`, `handle_worker_ready`, PP1 fence, `Request::last_pass` | `engine.rs:1389,3985-4700`, `request.rs:196,478` | ~950 | `BatchPipe` + `Timeline` in `engine/pipe.rs` (+~750) |
| `src/simulation/engine/pp_stage.rs` | `pp_stage.rs:1-1709` | ~1,709 | Subsumed into `engine/pipe.rs` (tests ported) |
| Single-flow KV duplicates (`submit_handoff`, `submit_migration`, `estimate_*`, `project_migration_queue`, `attach_pp_worker`) | `graph.rs:850,2768-2980`, `migration.rs:345-465` | ~450 | Unified `submit/estimate/project_kv_*`, `attach_worker` (+~120) |
| `spotlab/src/driver/pp.rs` (parallel PP membership, `setup_pp_fleet`, 3× queues) | `driver/pp.rs:1-1987` | ~1,987 | `driver/runtime.rs` (+~750) + `driver/loss.rs` (+~350) |
| `spotlab/src/driver/detect.rs` | `driver/detect.rs:1-200` | ~200 | `driver/loss.rs` + `driver/view.rs` (+~250) |
| ~45 `is_pp_instance` branches & duplicate legacy lifecycle/setup | `driver/{mod,ctx}.rs` | ~700 | `ReplicaRuntime` & `ControllerView` calls (+~200) |
| `policy/pp_restart.rs`, embedded `legacy: Drain`, `Retries`, `TAG_BASE` hacks, shadow `undetected` maps | `spotlab/src/policy/*` | ~380 | Replica-keyed policies + `policy/tags.rs` (+~150) |
| `outputs.v1`/`v2` branching & PP-only `summary.pp` | `driver/{outputs,record}.rs` | ~180 | Single `outputs.v3` writer (+~100) |
| **Total** | | **~8,850** | **~3,120 added → net ~5,700 lines smaller** |

*(Ported unit tests move ~1-for-1.)*

---

## 7. Open Choices (Defaults Picked)

1. **`handoff_connector` default:** `nixl` at every `P` (decided); `first_token_with_kv` is explicit opt-in (SGLang/Dynamo). Re-baseline `pd` golden to `nixl` and add a `pd_sglang` fixture for `first_token_with_kv`.
2. **Output schema version:** `outputs.v3` (`replica_events.parquet`, `pass_stages.parquet`, `summary.replicas.<role>`, `summary.detection`). `analysis/outputs.py` keeps `load_pp_replica_events` as a compat alias and still reads on-disk `outputs.v2` dirs.
3. **Deferred-kill CRN slot release:** `Slots::free` runs at `t_d` (victim exposure still ends at `t_k` via `inst.alive()`), preventing slot collisions in `ControllerView` during `[t_k, t_d)`.
4. **Packed `W = 1` loss callbacks:** `on_replica_lost` fires once per affected `ExecutionKey` in `ReplicaId` order (sharing one `CauseId`), keeping `RecoveryPolicy` single-replica across all widths.
5. **`detect_s` / `pp_detect_s`:** one internal per-role `detect_s`; `pp_detect_s` is a config alias (error if both set and unequal).
6. **SGLang `overlap_schedule` at `P = 1`:** kept via a 1-slot `deferred_first_tokens` vec on `BatchPipe` (no `PendingPass`); config error at `P > 1`.
7. **`vllm_restart` alias:** resolves to unified `Drain` (full-width replace) while preserving configured name in `manifest.json`.
8. **Mixed-lead multi-member loss:** if any victim member had positive notice lead, the loss is immediate (`lead_zero = false`); only all-zero-lead losses defer by `detect_s`.
