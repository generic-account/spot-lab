# Convergence Spec v2: One Serving Path (`P = 1` as a Degenerate Pipeline)

**Status:** Implemented (on branch `converge`, Dec 2026). Owner-approved design; the deviations decided during integration are listed under "As built" below.
**Changelog:** rev. 2.1 folds in interface review round 1 (blockers B1–B8 and its notes; marked *(r1 Bn)* below) and the new package grouping (§4). The review file `convergence-review-r1.md` is deleted.
**Base commit:** `main` at `0b56388`. All `file:line` citations refer to `0b56388` unless noted.
**Supersedes:** `origin/design-convergence:docs/design/convergence.md` (draft v1, which kept two engine runners).
**Crate roots:** `src/` = Inference Lab (`inference-lab`), `spotlab-core/src/` = shared traits/types, `spotlab/src/` = driver/policies/outputs, `tools/` & `analysis/` = Python schema/readers.

## As built

Deviations from the design below, decided during integration:

- **Policies own retries.** The driver never re-launches a refused launch; the policy sees the refusal's `until` (on the `PlanTicket` or `LaunchOutcome`) and retries on its own timer (the shared repair rule: `Retry::Replica`).
- **The driver names `expected_repair` for orphaned seats.** A loss that takes a seat of a stopped (orphaned) replica yields one `ReplicaLost` per such replica (`failed_execution: None`, `expected_repair` = that replica's current key), after the reports of any executions the same cause ends (a packed neighbour that drained before its instance's kill is repaired with it); for a failed execution, `expected_repair` is its successor while that successor is still current and orphaned.
- **OPF make-before-break.** A ready standby promoted for a noticed serving replica takes over before the old execution stops; the replaced replica drains and retires and is never repaired. The policy says so with `Ctx::retire_replica`: the replica ends in the terminal state `retired` (a `replica_events` transition; a `retire_replica` `policy_action` row), releases its seats and is not counted in `summary.replicas` (it was counted as orphaned until the run's end).
- **Staged replacements load before the cutover.** A plan for a still-serving replica (`Cutover::WhenStopped`, e.g. `replace_at = "notice"`) reserves its new seats at once; a member on a separate instance boots and loads its weights then, and only the join waits for the old execution to stop (`MemberSlot::preloaded`). The cutover is a policy decision about serving; the load is a physical fact of the new instance. Load-at-authorization stays for a member whose instance still hosts a current member of the replica (a PP whole-replica restart on its survivors, pp.md §6.4).
- **Policy drains write `drain` rows.** `Ctx::drain_replica` writes one `instance_events` `drain` row per member instance when the drain starts (details `replica`, `generation`), as before convergence; the notice's own drain writes none.
- **`ts_role` replica gauges.** `replicas_starting` counts replicas being built: `reconfiguring` replicas, staged replacements not yet joined, and booting/loading standbys; `replicas_standby` counts the replicas the ready standby instances could host (planned-layout seats / width, per zone and market). Only unassigned, un-noticed standbys count: one a plan reserved (a SpotServe restore until publication) is counted by its replica, never twice. These match the pre-convergence values on the PP1 cases.
- **Concurrent loads per instance.** An instance keeps one load record per load plan: a packed seat staged on a replacement whose first member is still loading starts its own load beside it (neither is lost). Retiring a replica cancels the loads its released staged seats started.
- **Hidden kills of staged seats.** A zero-lead kill under `detect_s > 0` of an instance holding seats it does not serve (a staged replacement, a stopped replica's reservation) vacates them at once, but `ControllerView` keeps showing each as `PendingLaunch` until detection while the execution is unchanged; at detection a replica that has stopped by then is named as the repair target.
- **Retired replicas and role-wide plans.** A role-wide (re-shard) plan may not name a retired replica, and its completeness check counts only the role's live replicas.
- **`ReplaceAt::Kill` holds a noticed-alive member.** Under `replace_at = "kill"`, a repair that finds a noticed member still alive keeps it and replaces it only when the provider kill arrives.
- **`replay_hold` deleted.** Under the replica-keyed visibility no visible action can supersede the hidden successor while the hold lasts, so its test scenario cannot arise; the test was removed.
- **`tests_r3` ported.** The availability round-3 driver tests run on the replica-keyed API (`spotlab/src/driver/tests_r3.rs`). Three legacy drain-lifecycle tests have no v3 counterpart; the file ends with the reason for each. The scripted outputs-fixture policy pre-spins a standby and promotes it (make-before-break), as OPF does.
- **PP1 reference recheck (Dec 7) and recapture.** Rebuilding `b6f6362` reproduced the old reference exactly; the converged engine moved 406 artifacts. Four findings (and a fifth found while fixing them) were bugs and are fixed: (1) `nic_burst` loaded its replacement's weights only at the old replica's stop (join 80.7 s, now 59.2 s as at `b6f6362`: staged preload above); (2) `ts_role.replicas_starting` was always 0 (gauges above); (3) the replica superseded by an OPF swap was counted orphaned (`retired` above); (4) policy drains wrote no `drain` row; (5) on `drain`, a packed replica that drained before its instance's kill was never repaired because the same kill ended its neighbour's execution (`il_workers` `[4]`, now `[4,5]` as at `b6f6362`). The reference is recaptured on the fixed head (`tools/goldens/pp1_reference.json`, `EXPECTED_MOVES` empty). Every remaining class of difference against `b6f6362` (408 artifacts over the 16 cases × 3 levels) is intended:
  - **Format (every case):** manifest gains `components.handoff.{connector,kv_layers}`; new `replica_events.parquet`; `ts_replica` gains `replica_id`/`member_slot`; summary gains `replicas.<role>`; `outputs.json` schema and file sizes follow.
  - **Replica-keyed actions:** `policy_action` rows say `reconfigure`/`drain_replica`/`kill_workers` per replica (rows 1→2, 1→4, …; a repair's `launch` becomes `reconfigure`, `drain` 9→10 with both packed replicas repaired); OPF's swap adds `reconfigure` and one `retire_replica` per packed replica (`overprovision_fallback` 2→5).
  - **No pre-created workers:** a replacement's worker exists only from its join, so weight-load flows have `worker = null`, `il_workers` lists only joined workers (a replacement that never joins, as on `overprovision_fallback` and `dp_attention`, lists none) and `ts_replica` has no rows for starting replicas.
  - **Tracked drains:** a drained replica's instance shows as `inst_workers_killed` until the kill (was `inst_serving`).
  - **Commit-at-retirement:** a pass spanning a kill commits no tokens (`output_tokens` lower by one per resubmitted request on `drain`, `nic_burst`, `replay`); `replay` writes `kill_workers` per worker (`instance_events` 6→7).
  - **`pd`:** NIXL connector default and emit-at-retirement hand-offs (requests, flows and series move).
  - **Drained-run grid (fin-obs):** a run that drains before `t_end` has no k·Δ boundary after its last event, so its frozen rest is one row (fewer `ts_role`/`ts_fleet`/`ts_replica` rows; sums and time integrals unchanged).
  - **Float summation order:** last-digit changes in `busy_s` and `bill.noticed`.
---

## 1. Target Design

One serving path runs every deployment: a single-instance replica is simply width `W = 1` (`P = 1`). Legacy and PP code paths merge across scheduler, executor, KV transport, membership runtime, loss/detection pipeline, policies, and outputs. Goldens may be re-baselined; every moved golden needs a one-line written reason (§5).

1. **One executor (`BatchPipe`) per replica leader, queue depth `Q` (vLLM V1 `step_with_batch_queue`).**
   `Q = 1` (sync `P = 1`), `Q = 2` (async `P = 1`), `Q = P` (sync PP), `Q = P + 1` (async V2). Pluggable `Timeline::Pass` (`W == 1`) vs `Timeline::Stages` (`W >= 2`). At `P = 1`, `BatchPipe` fires at most one engine event per pass (`BatchRetire`), chaining retire→form→submit inline unless a same-time external/engine event must settle first (§2b, §3.1). Deletes `PendingPass`, `settle_passes`, `defer_commit` (`src/simulation/engine.rs:1389,4216,4249`), `Request::last_pass` (`src/request/request.rs:196,478`), the PP1 fence (`engine.rs:4025-4042`), and `run_iteration_in` (`engine.rs:4350`).
2. **Commit at retirement everywhere.**
   Outputs, `first_token_time`, `length_stop`, `CommittedTokens`, reaping, P/D hand-off emission, and spec-verify acceptance all happen in `retire_batch`. A mid-pass kill drops in-flight batches and rewinds `num_computed_tokens` to the retired frontier; committed tokens never roll back.
3. **One scheduler (`src/scheduler/scheduler.rs`, absorbing `src/scheduler/pp.rs`).**
   `form_batch` → `submit_batch` → `retire_batch`. Inline `InflightState` + interned `ReqKey(u32)` on `Request` replace `PpState`'s four `HashMap<(String, u32), _>` maps (`pp.rs:60-78`) and `String` clones (`pp.rs:148`). One admission path (full-sequence gate, `max_model_len` cap, prefix pins + released-skip recheck `scheduler.rs:2051-2090`, spec padding, tiers at `P = 1`). Running-request cancellation uses vLLM's free-now, ignore-at-retirement rule (`pp.rs:673`). Features vLLM rejects with `P > 1` (spec decode, DP-attention, SGLang `overlap_schedule`, tiers, `preemption_free`, `balance_set`, non-FCFS) are config validation errors (`engine.rs:895-915`); DP-attention lockstep stays a `P = 1` formation feature. Async (`Q = 2`) plus spec decode at `P = 1` is also a config error: the next draft length is unknown when the next batch forms.
4. **One KV transport API and explicit connector config.**
   Unify `submit_handoff`/`estimate_handoff`/`submit_migration`/`estimate_migration*`/`project_migration_queue` (`src/kv_cache/graph.rs:2768-2960`) into `submit_kv_transfer`/`estimate_kv_transfer`/`project_kv_queue` (`graph.rs:3357-3570`), single-flow = 1-leg case. `HandoffConnector` is an explicit role/engine config (`nixl` = vLLM default at every `P`; `first_token_with_kv` = SGLang/Dynamo), not keyed on `pp > 1` (`src/simulation/engine/pd.rs:111`). One `MemoryGraph` node per physical instance.
5. **Physical `Inst` vs logical `Replica` and one lifecycle.**
   `Inst` owns billing, exposure, CRN slot, `MemoryGraph` node, boot, checkpoints, resident stage, and packed GPU slices. `Replica` owns `ReplicaId`, `ExecutionKey`, width `W ≥ 1` member slots, `LayoutId`, `ReplicaState`, and `Option<WorkerId>`. Packed `P = 1` `Inst`s host `k = GPUs / TP` width-1 `Replica`s; PP `Replica`s span `P` `Inst`s; standbys are booted unassigned `Inst`s. One lifecycle (`pending → boot → member weight loads → init barrier → attach/join`) replaces ~45 `is_pp_instance` branches and `setup_pp_fleet` (`spotlab/src/driver/pp.rs:372`).
6. **One loss → detection → policy pipeline + `ControllerView`.**
   Physical settlement at `t_k` ends billing, exposure, node liveness, and all incident flows (inbound + outbound donor legs). Engine uses `kill_worker` or `kill_worker_deferred`. One per-cause `HoldSet` guards both `resubmit` and `drop_requests` (fixing `ctx.rs:505`). One `C_DETECT` queue (sole `tail_end` source, replacing `mod.rs:1069-1086`) uses one per-role `detect_s` (`pp_detect_s` is a config alias). At `t_d`, one `ReplicaLost` reaches the policy, which owns replay (default resubmits). `ControllerView` hides undetected losses.
7. **Replica-keyed `RecoveryPolicy` + one `TagAlloc`.**
   Callbacks: `on_member_notice`, `on_replica_lost`, `on_request_failed`, `on_replica_ready`, `on_replica_drained`, `on_timer`, `on_migration`, `on_action`. Actions: `reconfigure(Plan) -> PlanTicket` (absorbing standby promotion and active `launch`), `drain_replica`, `kill_workers`, `terminate`, `launch_standby`, `resubmit`, `drop_requests`, per-worker `migrate`/`cancel_migration`/`evict`. `vllm_restart` = `drain` + replace at `W = 1` (config alias). Port all 7 policies directly; one `TagAlloc<T>` replaces `Retries` and `TAG_BASE` bit-hacks (`pp_shrink.rs:57`, `pp_spotserve.rs:39`, `hybrid.rs:104`).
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

**WP0 is additive** *(r1 B1)*: it lands every shared type and signature below under its final name while the workspace keeps compiling and passing its tests. Nothing is deleted in WP0.

- **Legacy traits.** The pre-convergence `Ctx`/`RecoveryPolicy` and the types only they use live in `spotlab_core::legacy` (`legacy::{Ctx, RecoveryPolicy, ReplicaView, PpReplicaView, PpStandbyAssignment, PpFailure, PpFailureCause}`). The driver and the 7 policies import them from there until the Wave B merge deletes the module. WP6 adds `policy::build_v3()` beside `policy::build()`; the driver switches over at the Wave B merge.
- **New traits and types** are at the crate root of `spotlab-core` under their final names (§2f).
- **Renames** keep the old name as a re-export in `legacy` (and, for the `Pp*` type names only, at the crate root) until Wave B: `Plan` (`PpPlan`), `ActionId` (`PpActionId`), `ActionError` (`PpActionError`), `ActionOutcome` (`PpActionOutcome`), `RoleTxnId` (`PpRoleTxnId`), `StageInfo` (`PpStageInfo`), `PhysicalLoss` (`PpPhysicalLoss`), `PhysicalLossKind` (`PpPhysicalLossKind`), `RetirementKind` (`PpRetirement`), and in IL `PassStageTimes` (`PpPassTimes`). New code uses only the final names.
- **Engine façades.** `Engine` has every §2(b) method with its final signature from WP0 on. Until the engine lead's branch lands they delegate to existing code:

  | Façade | WP0 body |
  |---|---|
  | `end_node` | `end_pp_node` |
  | `activate_worker` | `activate_pp_worker` on a PP pool; a plain join of the `Starting` worker otherwise |
  | `freeze_worker` / `worker_quiesced` | `freeze_pp_worker` / `pp_quiesced` |
  | `has_pending_starts` / `has_batches_in_flight` | `pp_batch_pending` / `pp_batches_in_flight` |
  | `flush_next_start` | `None` if nothing is pending, else `release_pp_batch` then `step` |
  | `set_external_fence` | stores the value (no effect until WP2) |
  | `pass_event_stats` | zeros |
  | `handoff_connector` | derived from `pp` as today |
  | `Placement::Nodes(&[usize])` | len 1 → `Node`, len ≥ 2 → `MemberNodes` |

- **Contract files** owned by WP0 and frozen after it (changes go through the coordinator): `spotlab-core/src/{types,traits,legacy}.rs`, `spotlab/src/driver/readout.rs`, `spotlab/src/policy/tags.rs`. `src/scheduler/batch_types.rs` (engine lead) and `src/kv_cache/transfer_types.rs` (WP3) are contract files of their owners. WP0 does not touch `engine/pipe.rs` or `engine/pd.rs`: `PassEventStats` sits in `engine.rs` until the engine lead moves it into `pipe.rs`, and `transfer_types::HandoffConnector` is defined but unwired until WP3 replaces the `pd.rs` enum with it.

### (a) Scheduler ↔ Executor (`src/request/request.rs`, `src/scheduler/batch_types.rs`, `src/scheduler/scheduler.rs`)

`Request` (`src/request/request.rs:44`) deletes `last_pass: Option<(f64, u32)>` and adds inline in-flight state. `ReqKey` and `InflightState` are defined in `src/scheduler/batch_types.rs` (the engine lead's contract file):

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
- Remove `Request::last_pass`. Until WP1 removes the field, every writer outside `request.rs` goes through `Request::clear_pass_state()` (added in WP0; WP3 switches `pd.rs:246` to it), so WP1 can delete the field without touching WP3's file *(r1 B8)*.
- `Request::record_generated_tokens` stays `pub(crate)`: `retire_batch` calls it, and so do `pricer.rs:201` and `step_cost.rs:207` *(r1 B8)*.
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
    /// `WorkerWake` events are not counted.
    pub pass_events: u64,
    /// Number of non-empty batches retired.
    pub passes_retired: u64,
}
```

**`EventKind::WorkerWake`** *(r1 B7)*: `spin_until` expiries and preempt-only wakes (`engine.rs:4134-4156`) retire no batch. They are popped as their own `EventKind::WorkerWake { pool, worker }`, never as `BatchRetire`, and `pass_events` excludes them. The perf gate asserts `pass_events <= passes_retired` only for runs with spin = 0.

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
    /// `Placement::{FreshNode, Node, MemberNodes}` stay until Wave A merges; then only
    /// `FreshNode` (standalone IL) and `Nodes` remain.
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
    /// Inform the engine of the earliest pending external event time, EXCLUDING the engine's own
    /// pending starts and due activations (`None` = +inf; the default, so standalone IL never
    /// sets it). P = 1 `BatchRetire` may inline-chain retire → form when `t_ext > now`, and must
    /// queue a `StartIntent` when `t_ext <= now`. The value holds until the next call.
    pub fn set_external_fence(&mut self, t_ext: Option<f64>);
    pub fn next_queued_event_time(&self) -> Option<f64>;
    pub fn has_pending_starts(&self) -> bool;
    pub fn has_batches_in_flight(&self) -> bool;
    pub fn advance_to(&mut self, at_time: f64);
    /// Pops the next event. Before popping, `step` flushes ONE pending start itself when
    /// `next_queued_event_time() > now` (or the heap is empty) and `external_fence > now`
    /// (as today, `engine.rs:3512`), so callers that never call `flush_next_start`
    /// (`src/serve/engine.rs`, `migration_tests.rs`) cannot stall.
    pub fn step(&mut self) -> Result<StepOutcome, String>;
    /// Execute one settled `StartIntent` directly at `current_time` (no heap round-trip).
    /// `Ok(None)` when no start is pending; otherwise `Some(outcome)` (possibly empty).
    pub fn flush_next_start(&mut self) -> Result<Option<StepOutcome>, String>;

    // ---- Diagnostics / Perf gate ----
    pub fn pass_event_stats(&self) -> PassEventStats;
    pub fn handoff_connector(&self) -> HandoffConnector;
}
```

**Stepping rules** *(r1 B4, B6)*:
1. The driver calls `set_external_fence(next_external_excluding_starts)` immediately before every `engine.step()`.
2. `Engine::step` self-flushes one start under the condition above; the driver's Phase 8 (§3.1) drains the rest with `flush_next_start`.
3. An empty or preempt-only Form never re-queues itself at the same `t`: it parks the worker until its next wake (`WorkerWake`, an arrival, a landed promotion or a retire).
4. **Boundary hooks run in every Form**, inline-chained or flushed, before formation and in this order: `remove_cancelled`, then `migration_boundary` (`engine.rs:4015-4022`). At `Q >= 2` they run with batches still in flight.
5. **The migration freeze guard is unconditional**: a request freezes only when `inflight.entries == 0` (`migration.rs:824-831` checks this for PP only today). Otherwise async `P = 1` (`Q = 2`) would freeze KV of uncommitted tokens. Owned by WP2.
6. **SGLang `overlap_schedule` on a kill:** the deferred first tokens already produced commit at the kill, as `settle_passes(killed)` does today (`engine.rs:4216`). This is the one exception to "a mid-pass kill commits nothing", kept because SGLang has already streamed those tokens.

`IterationInfo` (`engine.rs:1093`) replaces `pp: Option<Box<PpPassTimes>>` with `stages: Option<Box<PassStageTimes>>` (`PassStageTimes` is `PpPassTimes` renamed, same fields; WP0 renames the type and the field; populated for **every** `P` when `--passes` is active: `P = 1` has 1 stage with `taus = [iter_time]`, `compute = [(start, end)]`, `hops = []`; `P >= 2` has `P` stages and `P - 1` hops). `pool_batch_acc` updates on every retired batch at every `P`.

### (c) KV Transport & Connector (`src/kv_cache/transfer_types.rs`, `src/kv_cache/graph.rs`, `src/simulation/engine/pd.rs`)

```rust
// src/kv_cache/transfer_types.rs (WP0 defines it; WP3 replaces the pd.rs enum with it and
// re-exports it from crate::kv_cache and crate::simulation::engine)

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
    /// Action outcomes and migration reports whose cause is hidden, delivered at that cause's
    /// `t_d` right after its `on_replica_lost` (§3.3), in issue order.
    pub held_reports: BTreeMap<CauseId, Vec<HeldReport>>,
    /// Per-role detection counters for `summary.detection`.
    pub stats_by_role: BTreeMap<Role, RoleDetectStats>,
}

#[derive(Clone, Debug)]
pub enum HeldReport {
    Action(ActionId, ActionOutcome),
    Migration(MigrationReport),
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
// WP0 adds Serialize/Deserialize to LayoutId, RoleEpoch, ActionId, RoleTxnId, StageInfo, SlotOccupancy,
// and Deserialize to the loss types below.

/// REPLACES the old `ReplicaView { id, generation, state, members }` (now `legacy::ReplicaView`;
/// its users were `Ctx::replicas(inst)`, `PpReplicaView::view`, `driver/{instances,ctx,pp,mod}.rs`).
// No `Eq`: `draining_since` is an `f64` time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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

/// What `reconfigure` returns synchronously (r1 B3). `launches` has one entry per
/// `SlotTarget::Launch` in the plan, in `(replica index, slot)` order, with the outcome
/// `can_launch` gave at call time (as `launch` did): `Launched`/`Scheduled` carry the new
/// `InstanceId`, `Unavailable { until }` lets the policy fall back or arm a retry.
/// An `Unavailable` slot stays `Vacant`; the rest of the plan still applies.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanTicket {
    pub id: ActionId,
    pub launches: Vec<(usize, usize, LaunchOutcome)>,
}

/// `PhysicalLoss` = `PpPhysicalLoss` renamed; `RetirementKind` = `PpRetirement` renamed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LossCause {
    PhysicalLoss { victims: Vec<PhysicalLoss>, head_lost: bool },
    Retirement(RetirementKind),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LostRequest {
    pub req_idx: usize,                       // buffer index (stable replay order key)
    pub id: RequestId,
    pub attempt: u32,
    pub instance: Option<InstanceId>,
    pub reason: FailKind,
    pub failed_at: Time,                      // t_k for kill-time failures; t_d for window arrivals
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplicaLost {
    pub role: Role,
    /// `None` only for an unassigned standby loss (no execution affected).
    pub failed_execution: Option<ExecutionKey>,
    /// Next execution generation eligible for `reconfigure`, if `failed_execution.is_some()`.
    pub expected_repair: Option<ExecutionKey>,
    pub cause: LossCause,
    /// Ordered `(req_idx, attempt)` replay list: kill-time attempts first, then window arrivals,
    /// in removal order.
    pub failures: Vec<LostRequest>,
    pub lead_zero: bool,
    pub occurred_at: Time,
    pub detect_at: Time,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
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
    /// Executions with a member slot on `inst`, in `ReplicaId` order (replaces `workers(inst)` /
    /// `replicas(inst)`; k entries for a packed W = 1 instance, empty for a standby). (r1 B3)
    fn instance_replicas(&self, inst: InstanceId) -> Vec<ExecutionKey>;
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
    /// Kept (`hybrid.rs:279` uses it). Default: `migration_estimate_s`. (r1 B3)
    fn migration_after_estimate_s(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<f64>;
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
    /// `promote_standby`, and active `launch`). Synchronous errors are only those decidable from
    /// the caller's own VISIBLE view (`Unsupported`, `InvalidPlan`, stale generation/epoch against
    /// the visible epoch); everything else arrives through `on_action`.
    fn reconfigure(&mut self, plan: Plan) -> Result<PlanTicket, ActionError>;
    /// Launch an unassigned standby `Inst` (OPF, `pp_shrink`, `pp_spotserve`).
    fn launch_standby(&mut self, r: LaunchRequest) -> LaunchOutcome;
    fn drain_replica(&mut self, key: ExecutionKey);
    fn kill_workers(&mut self, key: ExecutionKey);
    fn terminate(&mut self, inst: InstanceId);
    /// Both silently skip requests still held for an undetected cause (§3.2); other ids not
    /// held failed in the buffer are an Error as today.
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
    /// `ReplicaId` order, or with `execution: None` for an unassigned standby). A packed W = 1
    /// instance therefore yields k calls for one `inst`: policies dedupe launches by `inst`.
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
    pub fn new() -> Self;                 // tags from 1
    pub fn with_base(base: u64) -> Self;  // tags from `base`: disjoint ranges for several allocators
    /// Allocate a fresh tag for `payload` without arming a timer.
    pub fn alloc(&mut self, payload: T) -> u64;
    /// `alloc` + `ctx.set_timer(t, tag)`.
    pub fn arm(&mut self, ctx: &mut dyn Ctx, t: Time, payload: T) -> u64;
    pub fn take(&mut self, tag: u64) -> Option<T>;
    pub fn cancel_where(&mut self, pred: impl FnMut(&T) -> bool);
    pub fn is_empty(&self) -> bool;
}
```

A fired timer whose tag was taken or cancelled is ignored (`take` returns `None`).

### (g) Output Schema (`outputs.v3`) (`spotlab/src/driver/{outputs,record,observe,passes}.rs`, `tools/common/outputs_schema.py`, `analysis/`)

Every run — regardless of `P = 1` or `P >= 2` — writes `"schema": "outputs.v3"` in `outputs.json`.

**`RuntimeReadout`** *(r1 B1d)*: WP7 reads the runtime only through the read-only trait in `spotlab/src/driver/readout.rs` (contract file; it also holds the record types below). The driver lead implements it for `Driver`; WP7 builds and tests against a fixture implementation.

```rust
pub trait RuntimeReadout {
    /// Every configured role, in `Role` order.
    fn roles(&self) -> Vec<Role>;
    /// All replica transitions so far, in emission order.
    fn replica_events(&self) -> &[ReplicaEventRec];
    /// Time-integrated per-role replica summary over `[0, end]`.
    fn role_replica_summary(&self, role: Role, end: Time) -> RoleReplicaSummary;
    /// Per-role detection counters (`summary.detection`); roles with `detect_s == 0` included.
    fn detect_stats(&self) -> BTreeMap<Role, RoleDetectStats>;
    /// Current members of every installed replica: one row per occupied member slot.
    fn replica_members(&self) -> Vec<MemberRow>;
    /// The execution that engine worker `worker` serves or served.
    fn worker_execution(&self, worker: u32) -> Option<ExecutionKey>;
    /// The member instance of `worker` at one end of its pipeline (`First` = stage 0: entry and
    /// hand-off source; `Last` = stage W - 1: completion).
    fn worker_instance(&self, worker: u32, end: PipeEnd) -> Option<InstanceId>;
}

pub struct MemberRow { pub key: ExecutionKey, pub role: Role, pub slot: u16, pub instance: InstanceId, pub worker: Option<u32> }
pub enum PipeEnd { First, Last }
```

**Rust record types (`spotlab/src/driver/readout.rs`):**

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
| **0. Engine completions** | `Engine::step` | Pop queued engine events (`ev.time <= t`): `WorkerKilled`/`Report` (`first = true`), `BatchRetire`, `StageDone`, `HopDone`, `WorkerWake`, `FlowDrain`, `PrefetchDue`, `WorkerJoin`, `WorkerRetire`, `Arrival` (`HandoffStart` is gone: hand-offs are emitted at retirement). At `P = 1`, `BatchRetire` inline-chains form→submit **iff** `external_fence > t` and `next_queued_event_time() > t`; else queues `StartIntent::Form`. Every Form runs the boundary hooks first (§2b rule 4). | `(time, !first, seq)` (`engine.rs:1061`); flows by flow id (`:3692`); hand-offs by request id (`:5198`). |
| **1. Detections** | `LossPipeline` | Pop `PendingDetection` (`detect_at <= t`) from `C_DETECT`. Call `Engine::finish_removal` on dead workers (step kill reports), clear `ControllerView` masks, release per-cause holds, free deferred CRN slots, re-arm any txn held on `CauseId`, queue `ReplicaLost`. | `(detect_at, CauseId)`; within `CauseId`, `affected` by `ReplicaId`. |
| **2a. Deadline kills** | `Driver` | Pop `C_KILL` at `t`. Settle `Inst` physically, cancel incident flows (inbound + outbound donor), call `kill_worker`, step kill reports, record immediate loss (`lead_zero = false`). | `InstanceId` ascending. |
| **2b. Pool events** | `Driver` | Pop `EnvironmentProcess` events (`ev.t <= t`). Update `Availability`, select exposed victims, draw notice lead. Positive lead: mark noticed, push `C_KILL(t + lead)`. Zero lead: settle `Inst` + incident flows; if `detect_s > 0`, `kill_worker_deferred` + enqueue `PendingDetection(t + detect_s)`, else `kill_worker` immediate. | `EventId` ascending; victims `InstanceId` ascending. |
| **3. Notice drains & re-routes** | `ReplicaRuntime` | For live instances noticed at `t`: cancel startup stages if non-serving; else `drain_worker`, set worker deadline to `min` member deadline, `take_unstarted` → buffer. | `InstanceId`, then `ReplicaId`. |
| **4. Stages & NIC caps** | `ReplicaRuntime` | Pop `C_STAGE` (`LaunchStart`, `BootDone`, `LoadDone`, `InitDone`) and `C_NIC` (`set_edge_capacity`) at `t`. Ready replicas enter `pending_activations` (published at Phase 8). | `(time, class, key)`. |
| **5. Policy callbacks** | `Driver` | Dispatch: (5a) `on_replica_lost`, (5b) `on_request_failed`, (5c) `on_member_notice`, (5d) `on_replica_drained`, (5e) `on_replica_ready`, (5f) `on_action`. Apply queued actions after each callback; `kill_workers`/`terminate` steps kill reports and dispatches resulting `on_replica_lost` immediately. | `CauseId` / `ReplicaId` / `InstanceId` / `ActionId` ascending. |
| **6. Timers** | `Driver` | Pop `C_TIMER` at `t`, call `on_timer`. | `(time, tag)` ascending. |
| **7. Timeouts & arrivals** | `Driver` | Check `T_abandon`/`T_gap` (cancelling in-engine requests and dropping abandoned sessions). Pull releases (`release_t <= t`), submit due `Pending` requests if gate open (`Arrival` at `t`), flush `MigrationReport`s. | `(deadline, req_idx)`; `(due, seq)`. |
| **8. Start-intent fence** | `Driver` ↔ `Engine` | When `next_queued_event_time() > t` and no ext-heap / environment / source / buffer-due / timeout item is `<= t` (`next_external_excluding_starts() > t`): publish `pending_activations` / SpotServe cutover or publish (if fence intact), then call `Engine::flush_next_start()` until it returns `None` or leaves an engine event queued at `t`. | FIFO `StartIntent`; activations by `ExecutionKey`. |

**Phase 8 liveness** *(r1 B4)*. `next_external()` (the run loop's wake time) returns `now` while `has_pending_starts()` or activations are due, so the loop comes back to Phase 8. The Phase 8 guard and `set_external_fence` use `next_external_excluding_starts()`, which leaves that term out; guarding on `next_external() > t` could never be true and would livelock. A txn in `TxnPhase::HeldForDetection` is not "due".

**Phase order note.** Detections (1) run before deadline kills (2a). Today kills run first (`mod.rs:1688-1714`); the reorder is deliberate, so a loss detected at `t` is visible to the policy before a same-time kill is handled on top of it.

**Mixed-lead losses are judged per event time** (§7.8). Victims of one replica that die at the same `t` form one cause, immediate if any of them had a positive lead. Victims that die at different times are separate causes, each judged alone. An execution is reported lost once, by whichever of its causes becomes visible first: if a later immediate cause hits an execution that an earlier, still-hidden cause already killed, the later cause adopts that execution's `AffectedExecution` (kill failures and holds included) and reports it now; the earlier cause keeps only its instance masks and reports its remaining victims at its own `t_d`.

**Pinning tests (WP2, WP4, WP5):** `phase8_pending_start_flushes_without_livelock`, `empty_form_does_not_requeue_at_same_t`, `mixed_lead_at_different_times_reports_execution_once`, `tie_retire_and_kill_at_same_t` (retire commits before kill, no form before kill), `tie_hop_and_nic_burst_expiry` (hop reads baseline cap), `tie_arrival_and_retire_p1` (tied arrival enters formed batch), `tie_mixed_lead_loss_on_pp_replica` (one immediate `ReplicaLost`, `lead_zero = false`), `tie_timeout_while_held_for_detection` (timed-out request omitted at `t_d`), `tie_two_detections_same_t` (`(detect_at, CauseId)` order).

### 3.2 Replay Order & Request-Only Failures

- `ReplicaLost.failures: Vec<LostRequest>` carries ordered `(req_idx, attempt)` items in exact replay order: (1) kill-time failures from `fail_replica_work` (rank, then running/waiting/handoff order) filtered to `Status::HeldFailed` holding a `HoldKey` for this `CauseId`, followed by (2) window failures from `finish_removal` in `DeadInbox::requests` arrival order.
- Holds for `cause` are cleared immediately before dispatching `on_replica_lost`. Both `Ctx::resubmit` and `Ctx::drop_requests` **silently skip** any request still present in `holds_by_req` for another undetected cause (no error, no early replay; that cause's `ReplicaLost` replays it).
- Non-replica failures (`FailKind::NoWorker`, `FailKind::Evicted`) bypass `LossPipeline` and invoke `RecoveryPolicy::on_request_failed`.

### 3.3 Per-Cause Visibility Contract (`ControllerView`)

**No leak before `t_d`** *(r1 B5)*. Nothing a policy can observe, including what its own actions return, may reveal a hidden loss:
- Any `ActionOutcome` or `MigrationReport` whose cause is a hidden `CauseId` (a target, member, donor or destination that is hidden-dead) is held in `LossPipeline::held_reports` and delivered at that cause's `t_d`, right after its `on_replica_lost`, in issue order. With several hidden causes it waits for the latest.
- `reconfigure` validates a role-wide plan's `expected` epoch against the **visible** (masked) epoch, never the real one. A plan that is valid in the visible view is accepted (`Ok(PlanTicket)`); if it cannot apply because of a hidden loss, its `Rejected` outcome is held as above. So there is no same-`t` reject/replan loop.
- A SpotServe txn that cannot proceed because of a hidden loss sits in `TxnPhase::HeldForDetection`.

Visibility is keyed by `(CauseId, InstanceId, ExecutionKey, RoleEpoch)`:
- **Standby-only loss:** zero-lead kill of an unassigned standby under `detect_s > 0` creates a `PendingDetection { affected: [], victims: [inst] }` and `HiddenInstSnapshot`. At `t_d`, the mask clears, `slots.free` runs, and `on_replica_lost` fires with `failed_execution: None`.
- **Known + hidden coexistence:** a hidden loss `CauseId(1)` on instance `A` and a known loss `CauseId(2)` on instance `B` coexist cleanly. `ControllerView` masks `A` while exposing `B`; a SpotServe txn fenced on `B` aborts immediately while one fenced on `A` enters `TxnPhase::HeldForDetection { blocked_by: {CauseId(1)} }` and aborts at `t_d` without livelocking.

| Read / Action | Pre-detection behavior (`t < t_d` for hidden cause `C`) |
|---|---|
| `instances()` / `instance(id)` | Returns `HiddenInstSnapshot` (`alive`, pre-kill `state`/`notice_deadline`, zero load gauges). |
| `replica(id)` / `role_replicas(role)` / `instance_replicas(inst)` | Returns `HiddenReplicaSnapshot` (pre-kill `ExecutionKey`, pre-kill `prev_state` whatever it was, pre-kill slots/workers). |
| `role_epoch(role)` | Returns oldest masked `prev_role_epoch` in `hidden_epochs[role]`. |
| `worker_requests` / `worker_free_blocks` / `worker_free_seq_slots` | Dead deferred worker reports `[]`, full free blocks, full free seq slots (`arch.md` §8.9); `hbm_pool_stats` zeroes used bytes at `kill_worker_deferred`. |
| `flow_estimate_s` / `migration_estimate_s` / `handoff_estimate_s` | `end_node` retains NIC edges for read-only estimates while rejecting flow submission; returns finite nominal estimate. |
| `reconfigure(plan)` targeting hidden-dead `Inst` | Returns `Ok(PlanTicket)`. On apply it is validated against real state and never attaches onto a dead node; the `Rejected(UnavailableTarget)` outcome is held and reaches `on_action` at `t_d`, after `on_replica_lost`. Post-apply death holds a SpotServe txn until `t_d`. |
| `drain_replica` / `kill_workers` on hidden-dead execution | No-op; does not advance `t_d`. |
| `migrate(req, dst)` to hidden-dead `dst` | Returns `MigrationId`; the engine aborts with `AbortReason::DestKilled` on connect, and that report is held until `t_d` (the request keeps running on its source meanwhile). |
| CRN slot reuse (`Slots`) | `Slots::free` defers to `t_d` for deferred kills (`inst.alive()` already excludes `inst` from victim mapping at `t_k`), preventing slot collision with visible instances during `[t_k, t_d)`. |

### 3.4 Packed Width-1 Replicas

A packed `Inst` (`k = GPUs / TP`) hosts `k` width-1 `Replica`s sharing `Inst.node` and disjoint `gpu_slices[0..k]`:
- **Notice:** marks `Inst.noticed`, drains and re-routes all `k` replicas, fires `on_member_notice` per replica in `ReplicaId` order (k calls for one `Inst`; policies dedupe launches by `InstanceId`).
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

**WP0 (additive contract layer, done first):** see §2 intro. After WP0, `converge` compiles, passes the existing tests unchanged, and exposes every shared type, trait and façade below under its final name.

Five owners build in parallel on top of WP0. Leads delegate to their own subagents and integrate them.

| Owner | Packages | Owned files (exclusive) | Provides | Consumes | Shims allowed |
|---|---|---|---|---|---|
| **Engine lead** | WP1 `sched-core` + WP2 `engine-pipe` | `src/request/request.rs`, `src/scheduler/*` (deletes `pp.rs`), `src/simulation/engine.rs` except the WP3 functions, `src/simulation/engine/pipe.rs` (deletes `pp_stage.rs`), `src/simulation/engine/migration.rs` except its transport calls, `src/config/{pipeline,scheduler}.rs`, `src/simulation/{spotlab_tests,migration_tests}.rs`, `src/serve/engine.rs` | §2(a), §2(b): `form/submit/retire_batch`, `InflightState`, `BatchPipe`, `Timeline`, `StartIntent`, `WorkerWake`, `PassEventStats`, stepping rules 1–6 | `batch_types.rs`; WP3 §2(c) through the existing `graph.rs` calls | Old `pp_*` engine entry points forward to the façades until Wave B |
| **WP3** | `kv-transport` | `src/kv_cache/graph.rs`, `src/kv_cache/flows*`, `src/simulation/engine/pd.rs`, transport calls in `engine/migration.rs`, `spotlab/src/driver/build/network.rs` | §2(c): `submit/estimate/project_kv_*`, `attach_worker`, `reserve_node`/`end_node`/`node_live`, `HandoffConnector` config, one node per instance | `transfer_types.rs` | Deprecated forwarding aliases in `graph.rs` until Wave A merges |
| **Driver lead** | WP4 `driver-runtime` + WP5 `driver-loss-view` | all of `spotlab/src/driver/*` except the WP6/WP7 files: `mod.rs`, `runtime.rs` (new), `instances.rs`, `reshard.rs` (from `pp_reshard.rs`), `loss.rs` (new; deletes `detect.rs`), `view.rs` (new), `ctx.rs`, `buffer.rs`, `cp_support.rs`, `config.rs`, `config/*`, `build/{mod,fleet,engine,env,hardware,manifest,workload,avail_tests}.rs`; deletes `pp.rs` | §2(d), §2(e), §3: `Inst`/`Replica`, `ReplicaRuntime`, lifecycle, `LossPipeline`, holds, `ControllerView`, `impl Ctx`, `impl RuntimeReadout for Driver`, SpotServe fixes #1–#3, #5 | façades §2(b); new traits §2(f); `readout.rs` | Builds against the WP0 façades from hour 1; keeps `policy::build()` until WP6 merges, then switches to `build_v3()` |
| **WP6** | `policies` | `spotlab/src/policy/*` (deletes `pp_restart.rs`; `tags.rs` is a contract file), `spotlab/src/driver/doubles.rs` | §2(f): 7 policies on the replica-keyed `RecoveryPolicy`, `policy::build_v3()`, SpotServe fixes #4, #6 | `spotlab-core` traits and types only | Runs standalone against the `doubles.rs` mock `Ctx` |
| **WP7** | `outputs-analysis` | `spotlab/src/driver/{outputs,record,observe,passes}.rs`, `tools/common/outputs_schema.py`, `tools/planner/outputs.py`, `analysis/{outputs,ledger,recovery,pp_exp,pp_ladder,pp_trace}.py` | §2(g): `outputs.v3`, Python readers | `RuntimeReadout`, `IterationInfo::stages` | Builds and tests against a fixture `RuntimeReadout` |

### Function-level ownership in shared files

**`src/simulation/engine.rs`** — WP3 owns `start_handoff`, `deliver_drained`, `add_worker_at`, `add_worker_from`, `reserve_node`, `end_node`, `submit_flow*`, `cancel_flow*`, `set_edge_capacity`, `set_flow_*`, `take_flow_stat`, `flow_class_stats*`. The engine lead owns everything else, including `Worker`, `PoolSpec`, `Topology`, `EventKind`, `step`, and the façades.

**`spotlab/src/driver/config.rs`** — the driver lead owns the file. WP3 sends it the `handoff_connector` parsing/validation as a patch; WP6 sends the `vllm_restart` alias mapping. `detect_s` / `pp_detect_s` alias resolution is the driver lead's.

**`spotlab/src/driver/mod.rs`** — every item is the driver lead's. For its subagents the split is:

| Area | Items |
|---|---|
| Runtime / lifecycle (WP4) | `Driver` struct and `Driver::new`, `DriverParams`, `DriverInit`, `RoleSpec`, `FleetEntry`, `WeightLoad`, `LoadPlan`/`LoadStage`/`LoadKind`/`LoadReadiness`/`ActiveLoad`, `NicBurst`, `add_weight_source`, `setup_fleet`, `add_workers`, `register_replicas`, `instance_workers`, `worker_instance`, `role_spec`, `process_stages`, `schedule_stage`, `run_stage`, `start_running`, `nic_total_edges`, `start_load`, `execute_load_plan`, `on_flow_done`, `cancel_load`, `draw_ec_age`, `join`, `apply`, `apply_launch`, `apply_migrate`, `alloc_id`, `alloc_mig_id`, `refund_horizon` |
| Run loop / ordering (WP4) | `run`, `external_step`, `next_external` (+ new `next_external_excluding_starts`), `should_stop`, `pool_active`, `gate_open`, `ext_push`, `Ext`, `OrdF64`, `source_peek`, `dispatch`, `dispatch_dyn`, `dispatch_engine`, `engine_block_size`, `step_6a`, `queue_drained`, `tracked_drain_outstanding` |
| Loss / detection / requests (WP5) | `process_external`, `pool_event`, `end_instance`, `end_instance_as`, `kill_il_workers`, `drain_kill_reports`, `tail_end`, `absorb_failures`, `absorb_outcome`, `absorb_migration`, `flush_mig_reports`, `absorb_note`, `reroute`, `on_completion`, `set_final`, `end_request`, `time_out`, `notify`, `check_timeouts`, `pull_sources`, `flush_pending`, `submit_pending`, `KillRec`, `MigRec`, `MigStats`, `abort_reason`, `mig_stats` |
| Records read by WP7 (driver lead keeps the fields; WP7 asks for accessors) | `FlowRec`, `InstanceEvent`, `HandoffRec`, `RunOutput`, `AvailOutputs`, `EcAges`, `handoff_rec`, `handoff_flows`, `set_record_handoffs`, `set_record_passes`, `set_trace`, `tr`, `event`, `cause_of`, `consumed_pool_events`, `consumed_releases`, `instances`, `requests`, `session_records`, `instance_events`, `flows`, `ec_victim_ages`, `event_stream_line`, `rebalance_counter`, `Workload`, `SessionWorkload` |

`Action` is defined in `ctx.rs` and applied in `apply`; both are the driver lead's, so the `Driver` struct, the `loss` field and `Action` have one owner. WP7 never adds `Driver` fields: what it needs comes through `RuntimeReadout` or an accessor the driver lead adds.

### Test files

| Test file(s) | Owner |
|---|---|
| `src/scheduler/*` unit tests, `src/simulation/engine.rs` `mod tests`, `src/simulation/{spotlab_tests,migration_tests}.rs`, the `pp_stage.rs` tests (ported into `pipe.rs`), `tests/*` of `inference-lab` | Engine lead |
| `src/kv_cache/*` tests, `pd.rs` tests | WP3 |
| `spotlab/src/driver/{tests,tests_r3,tests_r4,tests_detect,handoff_tests}.rs`, `build/avail_tests.rs`, `cp_support.rs`, `spotlab/tests/{run_cli,engines_cli,cp_a4,fixed_concurrency,ids_v3,accept_ff,refstats_availability}.rs` | Driver lead |
| `spotlab/src/policy/hybrid_tests.rs` and every policy's unit tests | WP6 |
| `spotlab/tests/outputs.rs`, `spotlab/tests/golden.rs` + `spotlab/tests/golden/`, `tools/tests/*`, `analysis/tests/*`, `tools/goldens/*`, `tools/pp_reference/*` | WP7 (golden re-baselines at the Wave B merge, with reasons) |
| `spotlab-core` tests | WP0 (contract); WP6 for policy-facing additions |

### Per-Package Test Matrix

- **Engine lead, scheduler (`src/scheduler/scheduler.rs`):** sync `P = 1`/`P = 3` batching; async V2 placeholders/stagger/clip/cleanup; spec padding + verify cap at `max_model_len`; preemption stale-delivery; free-now running cancel; NIXL pin + released-skip recheck; `rewind_inflight`.
- **Engine lead, executor (`src/simulation/engine/pipe.rs`):** `Q ∈ {1, 2, P, P+1}`; `Timeline::Pass` asserts `pass_events <= passes_retired` (spin = 0); `WorkerWake` not counted; tie tests (`tie_retire_and_kill_at_same_t`, `tie_hop_and_nic_burst_expiry`, `tie_arrival_and_retire_p1`); `empty_form_does_not_requeue_at_same_t`; standalone `step` self-flush with no fence set; boundary hooks at `Q = 2`; `async_p1_migration_waits_for_inflight_entries`; DP-attention + spec under commit-at-retirement; SGLang overlap tokens commit at a kill; config errors (PP-rejected features, async + spec at `P = 1`); `freeze_worker`/`worker_quiesced` at `P = 1`/`2`.
- **WP3 (`graph.rs`, `pd.rs`):** 1-leg vs multi-leg `submit/estimate/project` parity; `Nixl` vs `FirstTokenWithKv` at `P = 1`/`2`; packed `k` workers on one node; `end_node` estimate-only survival.
- **Driver lead, runtime (`runtime.rs`, `tests.rs`):** unified lifecycle (`W = 1`/`2`); `packed_w1_*` tests; shrunk `W = 1` keeps role connector + degraded state; `phase8_pending_start_flushes_without_livelock`; `reshard_held_publish_no_livelock`, `reshard_dead_donor_cancels_outbound_leg_no_publish`, `reshard_never_picks_noticed_donor`.
- **Driver lead, loss/view (`loss.rs`, `view.rs`, `tests_detect.rs`):** §3.1 ties; replay order (kill-time then window); per-cause holds silently skipped by `resubmit` and `drop_requests`; `ControllerView` (standby-only loss, known + hidden coexistence, CRN slot defer); `hidden_target_outcome_held_until_detect`, `hidden_dest_migration_report_held_until_detect`, `role_wide_plan_validates_visible_epoch`; `on_request_failed` vs `on_replica_lost`.
- **WP6 (`spotlab/src/policy/`):** all 7 policies against `doubles.rs`; `PlanTicket` `Unavailable` fallback and retry (OPF on-demand fallback, `pp_shrink`, `pp_spotserve`); packed `W = 1` replacement with one launch for k notices; `pp_spotserve` spot refusal does not starve OD; `TagAlloc` uniqueness; OPF replica-aware deficits (`W >= 2`).
- **WP7 (`spotlab/tests/outputs.rs`, `analysis/tests/`):** `outputs.v3` at `P = 1`/`2`; per-member `ts_replica`; `summary.replicas` & `summary.detection`; `--passes` at `P = 1`/`2`; `load_pp_replica_events` compat alias.

---

## 5. Integration and Gates

### Integration Order

```text
WP0 (additive contract layer)
 ├── Wave A (IL engine):   Engine lead (WP1+WP2) ∥ WP3  ──► merge
 └── Wave B (SpotLab):     Driver lead (WP4+WP5) ∥ WP6 ∥ WP7  ──► merge onto Wave A
                           ──► delete `legacy` + old entry points ──► rebuild bin/spotlab-run
```

1. **Wave A:** Merge the engine lead's branch and WP3 (disjoint files and functions), pass `cargo test -p inference-lab`. The old `pp_*` engine entry points stay as thin forwards to the façades until Wave B.
2. **Wave B:** Merge WP6, then the driver lead's branch (which switches the driver to `policy::build_v3()` and the new traits), then WP7; then delete `spotlab_core::legacy`, the old-name re-exports and the old engine entry points. Rebuild `bin/spotlab-run` via `tools/cargo_shared.sh` before E2E/golden tests.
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
6. **SGLang `overlap_schedule` at `P = 1`:** kept via a 1-slot `deferred_first_tokens` vec on `BatchPipe` (no `PendingPass`); config error at `P > 1`. See also 10.
7. **`vllm_restart` alias:** resolves to unified `Drain` (full-width replace) while preserving configured name in `manifest.json`.
8. **Mixed-lead multi-member loss:** judged per event time. Among the victims of a replica that die at the same `t`, if any had positive notice lead the loss is immediate (`lead_zero = false`); only all-zero-lead losses defer by `detect_s`. Victims dying at different times are separate causes (§3.1).
9. **Async (`Q = 2`) + spec decode at `P = 1`:** config error.
10. **SGLang overlap first tokens on a kill:** commit at the kill, as today (§2b rule 6).
11. **`resubmit` / `drop_requests` on held requests:** silently skipped (§3.2).
