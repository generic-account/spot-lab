# Design: decode migration, migrate-vs-recompute policies, priority and deadline flows (Tier 2)

Status: folded into arch.md §8.4 (decode migration) and §8.6 (flow sharing); kept as reference. Implemented: patch 7, patch 8 + A1, `migrate_all`, `jit_hybrid`, `admission_hybrid`, `oracle_admission` (`spotlab/src/policy/hybrid.rs`; its module doc lists the readings chosen where §4.3–4.4 is ambiguous).

Status: **v3, FROZEN.**

| Review round | Findings | Disposition |
|---|---|---|
| 1 | 3 critical, 9 major | Folded into v2 |
| 2 | 2 critical, 10 major, on §3–§4 against the IL code | Replacement text folded in here |

- §5 (patch 7) was frozen in v2. Its only change since is the hand-off cap clarification.

Semantics are owned here. Type names follow §9. Expected size: patch 8 is about 500–700 LOC in IL, plus core types, driver, Ctx and policies.

## 1. Goals

1. **Mechanism (patch 8).** Move a running decode request's KV from a noticed instance to a healthy replica before the kill, so it resumes without recomputing.
2. **Policies.** Choose per request among finishing in place (drain), recomputing elsewhere now (replay), and migrating, using only observable information.
3. **Network (patch 7).** Class-aware sharing on the single flow allocator, so recovery traffic competes with inference traffic under explicit, labeled rules.

**Non-goals:** migrating mid-prefill requests (they finish or are evicted, §4.3); TP-layout conversion; migrating prefix-cache contents.

## 2. Realism anchor

- **Llumnix (OSDI'24):** multi-stage live copy between vLLM instances; downtime near-constant in sequence length, while blocking-copy and recompute baselines grow with it.
- **DéjàVu:** continuous KV streaming to a replica.
- **vLLM 0.32 NIXL:** pulls KV at block granularity after the receiver pre-allocates (P/D only; no live migration).
- **Dynamo "request migration"** = our `replay`.
- **SpotServe:** migrates KV context during re-parallelization, with just-in-time arrangement inside the grace period.

**Fidelity choice.** The default is stop-and-copy at a pass boundary, with a `two_phase` bracket (§3.4). Its biases:

- **Pessimistic on the per-request pause:** pause ≈ bytes/rate, versus Llumnix's roughly constant downtime.
- **Roughly neutral on bytes and deadline feasibility.**
- **Optimistic on control overhead:** `migration_setup_s` (default 5 ms, swept) is added as flow latency.

F4 conclusions that hinge on max-gap must hold under `two_phase`.

## 3. IL mechanism (patch 8)

### 3.1 Engine-owned migration

**`Engine::begin_migration(req_id, dst_worker, mig_id) -> Result<(), String>`.** The driver calls it when applying a policy's `Ctx::migrate` action.

- **Preconditions:**
  - `req` is a running decode request on a live worker;
  - `dst` is a different rank in the same pool whose replica is `Active` (not `Starting`/`Draining`);
  - the driver additionally rejects noticed instances (the engine has no notion of a notice).
- **Reserve at once (§3.2),** sized `blocks_for_context(n_begin + 1)` with `n_begin = num_computed_tokens` at the call. The request is marked `migrating` and enqueued on its source's migration queue (§3.4).
- **Freeze** happens at the request's next pass boundary at which it is a queue head (§3.4).
  - The hook is in `handle_worker_ready`, in this order:
    1. `remove_cancelled` (a request being cancelled aborts with `Cancelled`);
    2. freezes;
    3. `run_iteration`.
  - If the worker is idle (`!worker_busy`), `begin_migration` calls `maybe_wake_worker`, as cancel does.
  - At the freeze, the engine:
    1. If `req.is_finished()`: aborts `Finished`, releases the shell, and leaves the request for this boundary's schedule to complete.
    2. **Tops up** the shell to `blocks_for_context(n_freeze + 1)`: set `shell.num_computed_tokens = n_begin + 1`, then `allocate_blocks(shell, n_freeze − n_begin)`. On failure it aborts `NoCapacity`, releases the shell, and the request keeps decoding at the source.
    3. Removes the request from source `running` (new `Scheduler::take_running(id)`), keeping its source KV hold in the request. Emits any overlap-deferred first token (`overlap_first_tokens`/`prefilled`) now.
    4. Computes `migration_bytes(n_freeze)` (§3.3) and submits the flow: `Owner::Migration`, class `rec`, id `rec:mig:{req}:{attempt}`, path `migration_path(src, dst)` (both node NICs on the migration protocol: the hand-off protocol in P/D, the auto-resolved one for a migrating aggregated candidate; else the hand-off route), latency `migration_setup_s`, and the per-flow cap per §5 (`handoff_flow_cap`, default `"protocol"`; `None` when `"none"`).
- **Delivery** (`deliver_migrated`, in the same step as the flow drain), strictly in this order:
  1. `src.scheduler.release_handed_off(&mut req)`: frees the source hold and resets `kv_leaf`.
  2. Release the dst shell (`free_request(shell)`; remove it from `inbound`).
  3. Set `req.worker = dst`, `pending_draft_len = 0`, `pending_round_commits = None`, then `dst.kv_cache_manager_mut().allocate_blocks(&mut req, 1)`. This publishes the prompt hashes (`publish = true`); `debug_assert!` that it is `Some`.
  4. Push the request to dst `running` (appended, so it is the FCFS preemption victim, as on vLLM admission). Then `flush_kv_events` on both sides, src router `on_request_complete`, and `maybe_wake_worker` on both.
  5. Leave `handoff_done_time` untouched. Record `RecoveryMark { kind: "migrated" }` and update `r.instance`.

  **Admission cannot fail.** The shell held exactly `content_blocks_for_tokens(n+1) + aux_blocks_for_tokens(n+1)`. The request needs at most that: hits on held blocks are shared, and hits on free blocks cost no more than fresh ones. Nothing else runs between steps 2 and 3.
- **Events.** `StepOutcome.migrations: Vec<MigrationEvent { mig_id, req_id, src, dst, kind }>`, where `kind` is `Frozen { t, bytes }`, `Completed { t }` or `Aborted { t, reason }`.
- **Abort reasons:** `NoCapacity`, `Precondition`, `SourceKilled`, `DestKilled`, `Finished`, `Preempted`, `Cancelled`, `Policy`. A request preempted before its freeze holds no KV, so it aborts `Preempted` and the policy reroutes it as cheap recompute.
- **Kills.** `kill_worker` processes migrations touching the killed ranks *before* `take_all_requests`:

  | Case | What happens |
  |---|---|
  | Source killed, not yet frozen | Abort `SourceKilled`; release the shell and its router entry. The request fails through the normal kill path. |
  | Source killed, frozen | Cancel the flow, release the shell, abort `SourceKilled`, then `fail(req, WorkerKilled)`. `lose_worker` keeps progress, because `last_pass` ended at or before the freeze. |
  | Destination killed, not frozen | Abort `DestKilled`. The request is unaffected. |
  | Destination killed, frozen | Cancel the flow and abort `DestKilled`. The shell dies with the worker. The request returns to source `running` (new `Scheduler::readmit_running`, still holding its source KV) and the source is woken. The pause counts. |
  | Completion and kill at the same t | Engine events first (arch §8.2 step 1), so delivery happens first. A later dst kill fails the request on dst normally. |

- **Patch 10 interaction.** `cancel_request` checks the migration map *before* `scheduler.locate` (a frozen request is in no queue).
  - Before the freeze: `Deferred(Running)`, and the migration aborts `Cancelled`.
  - Frozen: cancel the flow, release the shell and the source hold, and return `Removed`.
- **`Engine::evict_request(id) -> Result<EvictOutcome, String>`:**

  | Where the request is | What happens |
  |---|---|
  | Waiting / Staging / Refused | Removed now (`scheduler.cancel_request` frees its KV first, because `fail()` → `lose_worker` clears KV fields without freeing them), then `fail(req, Evicted)`. A `push_first` flush event makes the driver's step at t surface it in `StepOutcome.failed`. |
  | Running / Promoting | Deferred to the pass boundary like a cancel; its in-flight tokens are dropped from `pending_passes`. |
  | QueuedHandoff / Handoff / Migrating | `Err`: too late. |

  The new `FailureReason::Evicted` maps to `spotlab_core::FailKind::Evicted`.
- **Flow bookkeeping.** `Owner::Migration` is added to the `owners_with_completions` ordering (graph.rs) and to flow byte accounting (flows.rs).

### 3.2 Reservation: shell in the dst scheduler

- **How it is created.**
  - A shell `Request`: id `mig:{req}`, empty `prompt_block_hashes`, `num_prompt_tokens`/`max_output_tokens` copied from the real request.
  - It is allocated in and **held by the dst scheduler** in a new `inbound: Vec<Request>`.
  - It is not in `running`/`waiting`, invisible to `locate()`, never a radix landing (so never joinable), and never a preemption victim.
  - `reserve_blocks_for_transfer` is **not** reused: it creates joinable landings and skips aux blocks.
- **What it counts toward** (each a one-line change with a unit test):
  - `num_free_blocks` / `kv_used_frac`: automatic.
  - `max_num_seqs`: `running.len() + inbound.len()` at every check (scheduler.rs ~620, 650, 1425).
  - Balance set: `committed_working_set_blocks` adds `blocks_for_context(n+1)` per shell.
  - Preemption-free: `can_admit_without_preemption` adds `blocks_for_context(shell.total_tokens())`, the peak.
  - Router: `WorkerSignal.running = num_running() + num_inbound()`; `router.on_routed(req, dst)` at reserve; `on_request_complete(id, dst)` on abort.
  - `is_drained()` is false while `inbound` is non-empty, so a draining dst is never retired mid-copy.
  - `holds_nothing` additionally requires that no frozen migration has its source on the replica.
- **Patch-13 models.** No `boundary_state` checkpoints move, so dst prefix hits on migrated content are cut back to the deepest checkpointed boundary (usually none). This is correct behavior.
- **Comparison with P/D hand-off.** IL's P/D hand-off does not pre-reserve (vLLM's NIXL path does). The difference is stated; hand-off reservation is T3.

### 3.3 Bytes

- **Formula.** `migration_bytes(n) = KVCacheManager::sequence_transfer_bytes(n)`, a new method: `content_blocks_for_tokens(n) × bytes_per_block + window_bytes_at(n) + per_seq_state_bytes`, using the source manager.
  - Correct for all-window models too: the content curve holds the whole footprint and `window_bytes_at ≡ 0`.
  - Patch-13 checkpoints are never transferred. The dst-resident prefix is not subtracted for migrations (conservative).
- **P/D hand-off** adopts `sequence_transfer_bytes(n) − content_blocks_for_tokens(resident) × bytes_per_block`, keeping its dst-resident prefix skip.
  - Gated by `[scheduler] handoff_bytes = "sequence" | "legacy"`, default `sequence`. Existing IL hand-off timing tests pin `legacy`.
  - The legacy formula `kv_storage_bytes(n) − kv_storage_bytes(resident)` omits state and padding and wrongly subtracts window bytes.
  - Re-run the patch-12 and DeepSeek-V4 validations; report the hand-off byte delta per model.
- **Limitations:**
  - MLA latent replication across TP ranks is not modeled, so MLA bytes are a lower bound by up to ×TP. DeepSeek-V4 results are labeled.
  - Drafter KV is excluded.

### 3.4 Per-source queue and `two_phase`

- **Queue.** The queue lives in the engine: per source replica, FIFO in `begin_migration` call order, with at most `max_concurrent_migrations_per_source` heads in flight (default **1**, swept {1, 2, 4, ∞} for `migrate_all`; the hybrid policies support 1 only, §4.3).
  - Queued entries hold their top-up-able shell from `begin` and keep decoding until they are a head.
  - Pause ≈ the request's own transfer + ≤ 1 pass.
- **`migration_mode = stop_and_copy | two_phase`.** In `two_phase`, the slot is held from phase-1 start:
  - **Phase 1:** a flow of `sequence_transfer_bytes(n0)` while the request keeps decoding.
  - **Freeze** at the first pass boundary after phase 1 drains (top-up as in §3.1).
  - **Delta:** `(content_blocks(n1) − content_blocks(n0)) × bpb + window_bytes_at(n1) + per_seq_state_bytes`. Windows and state are overwritten in place, so they are resent whole; for SWA and linear models the delta is not small, and this is labeled.
  - **Finishes during phase 1:** cancel the flow, abort `Finished`.
  - **Kills:** source killed in phase 1 is handled as "not frozen"; in phase 2 as "frozen". Destination killed in either phase follows §3.1.

## 4. Policies (`spotlab::policy`)

**Observable information only.**
- The Ctx additions in §9, plus the notice deadline and the mode-aware, capped `flow_estimate_s`.
- A **workload-level** output-length survival fitted on selection seeds, passed to the constructor: `by_name` gains a `PolicyInputs` argument.
- Target output lengths are never visible; `oracle_*` policies may read them.
- `flow_estimate_s` cannot see migrations not yet started, so a policy adds its own queued bytes on a shared dst rx link.

### 4.1 Baselines (existing)

`drain` (recompute at kill) and `replay` (recompute at notice), each with `replace_at`.

### 4.2 `migrate_all`

At notice, `migrate` every running decode request of the instance, in value-density order (§4.4 with λ = ∞) (each source replica's queue keeps that order). Prune with the §4.3 schedule, one serial schedule over all the instance's sources: they share its NIC (review M5). Pruned requests take the §4.4 drain/replay rule.

### 4.3 `jit_hybrid` (deadline-scheduled)

- **Schedule.** Order descending by value density. Set:
  - `end_K = deadline − safety_s`;
  - `start_k = end_k − est_k`, and `end_{k−1} = start_k`;
  - `est_k = flow_estimate_s(migration_bytes(n_k))` with `n_k = n_now + ⌈(start_k − now)/itl⌉`.
- **Pruning.** While `start_1 < now`, remove the lowest-density request and recompute.
- **Issuing.** `migrate` request k at `start_k` (a timer).
- **Re-planning.** At notice, on every `on_migration` event, and every `replan_s` (swept). Frozen requests are never re-planned; queued ones may be withdrawn with `cancel_migration`.
- **`safety_s`** covers one maximal pass (the freeze waits for the pass end) plus estimate error. It is swept.
- **Prefill-phase requests on a noticed instance:** if the mode-aware estimate of (prefill end + hand-off) is before the deadline, they finish. Otherwise `evict` and reroute now.
  - The first token counts only once the hand-off completes (patch 1).
  - `Engine::set_worker_deadline(w, t)` tags hand-offs leaving the noticed worker (§5).
- **KV-less waiting decode requests** on a noticed decoder are evicted and rerouted at notice.
- **As implemented (rounds 3–5).**
  - One schedule per source replica (each has its own engine queue), all sharing the deadline. Each schedule's first start may not precede that replica's `busy_until`: when its next copy would first move bytes, by the engine's admission rule (a slot frees when a copy that has begun completes), projected by the flow model from the engine's current time.
  - `est_k` = setup + the projected flow seconds once started (`Ctx::migration_after_projection`).
  - A copy that has begun (frozen, or `two_phase` phase 1 in flight or done) is never re-planned or withdrawn.
  - `oracle_admission` checks feasibility against the same per-replica `busy_until` as the plan.
- **Supported only with `max_concurrent_migrations_per_source = 1`** (`jit_hybrid`, `admission_hybrid`, `oracle_admission`). The schedules are serial per source queue, so concurrent copies sharing a NIC are not modeled. run.v2 validation rejects any other value for these policies. The planner never gives them that axis: a spec sweeping it multiplies only `migrate_all`.
- **Known limitations.**
  - The wait for the source's pass boundary before a freeze (≤ 1 pass) is not projected; `safety_s` absorbs it.
  - The `two_phase` delta is not projected: a phase-1-done copy holds its slot for 0 bytes.
  - Copies requested in the same callback are not yet visible to the flow model. Destinations are spread over them by the policy's own ledger.
  - Destination queueing is ignored in `ΔP_SLO` (§4.4).

### 4.4 `admission_hybrid` (SLO-valued)

- **Inputs:**
  - `g` = the max-gap SLO (arch §7.2);
  - `itl = decode_step_estimate_s(src) / expected_commits_per_pass(src)` (time per committed token);
  - `S(k) = P(L > committed + k | L > committed)` from the fitted survival, truncated at `max_output_tokens`;
  - `D = deadline − now`.
- **Probabilities:**
  - `P_inplace = 1 − S(⌊D/itl⌋)`. If it doesn't finish, it recomputes at the kill with gap ≈ `deadline − last_commit_t + prefill_estimate_s(context, dst)`, normally a violation.
  - `P_recompute = 1[now − last_commit_t + prefill_estimate_s(context, dst) ≤ g]`.
  - `P_migrate = 1[now − last_commit_t + queue_wait + est_r + itl ≤ g]`.
  - `ΔP_SLO = P_migrate − max(P_inplace, P_recompute)`. Dst queueing is ignored (labeled).
- **Value:** `ΔP_SLO + λ · ΔGPU_s`, with ΔGPU_s = recompute GPU-seconds avoided (pricer) and λ swept (0 = pure SLO, ∞ = pure work).
- **Selection:** greedy by `value / bytes`, scheduled as in §4.3, re-planned on every `on_migration`.
- **Not chosen:** drain if `P_inplace > p_finish` (swept), else `replay` now.
- **`oracle_admission`:**
  - Exhaustive over subsets (2^K, K ≤ 8) with per-source order fixed by value density, plus all orders for K ≤ 5 (326 plans).
  - Each plan is re-simulated at the same seed on one noticed source.
  - It is a bound within that class only.
  - The greedy gap is reported as ΔN_SLO and Δ$/SLO-unit with paired CIs.

### 4.5 Destination selection

- Among live, non-noticed replicas of the same role, minimize estimated completion time. This includes the policy's own queued bytes on the dst rx link, subject to ledger-adjusted free blocks ≥ need.
- Ties go to fewest running, then worker id.
- A destination noticed mid-transfer is reported via `on_notice`; the default lets the transfer complete.

## 5. Flow sharing (patch 7): FROZEN

- **Class of each flow:** `Owner::Handoff → handoff`, `Owner::Migration → rec`, `Owner::Worker/Write → offload`, `External` by id prefix (`wl:` / `rec:`).
- **`Engine::set_worker_deadline`** tags hand-offs leaving a noticed worker.
- **Per-flow caps:** `[network] handoff_flow_cap = "protocol" | "none"`, default `"protocol"` (realistic): hand-off and `rec` flows get the protocol's single-flow cap (× TP streams). `"none"` (uncapped per flow) is for the IL bit-identity regression and ablations.
- **Modes** (`[network] sharing`):

  | Mode | Behavior |
  |---|---|
  | `max_min` (default) | **Bit-identical** to the current allocator with `handoff_flow_cap = "none"` (regression test) |
  | `weighted` (ETS-like, two-pass) | Pass 1: per-class virtual NIC capacities `w_c/Σw × C_e`. Pass 2: max-min over the residual. Config `class_weights`. |
  | `strict_priority` | Sequential progressive filling by `class_priority` over residuals. `starved_s` reported per class. |
  | `edf_within_class` | Inside a class, sequential filling by (`deadline_t`, flow id); no deadline = +∞. |

- **Determinism:** flows are filled in sorted (class, deadline, id) order.
- **`estimate_new`** runs the active mode with a virtual flow added, honoring caps.
- **Invariants:**
  - per-edge capacity conserved;
  - every backlogged, uncapped, post-latency flow crosses a saturated edge;
  - under `weighted`, each class with demand gets at least its guaranteed share per NIC edge.
- **Realism labels:**
  - `max_min` ≈ per-flow fair TCP/DCQCN.
  - `weighted` and `strict_priority` are achievable on operator-run RoCE/InfiniBand with DCB. They are **not** available on AWS EFA/ENA, where they model an idealized application-level scheduler.
  - `edf_within_class` is always idealized.
- **Per flow:** `deadline_met`, `slack_at_completion`, slowdown.

## 6. Metrics

- **Per request:**
  - `recovery_path` ∈ {in_place, migrated, recomputed_at_notice, recomputed_at_kill, evicted_prefill};
  - `migration_queue_s` (begin → freeze);
  - `migration_pause_s` = t(first commit on dst) − t(last commit on src before the freeze);
  - SLO outcome; `recompute_gpu_s`.
- **Per run:**
  - migrations attempted / succeeded / aborted by reason; bytes migrated and aborted bytes;
  - destination preemptions while shells are held;
  - per-class flow slowdown, `starved_s`, NIC-seconds by class;
  - hand-off TTFT inflation attributable to `rec` traffic (paired against `max_min` with the same seed).
- **Offline oracle metric:** wasted migrations (requests that would have finished in place; reads target lengths).
- **Billing:** `rec` bytes are billed through `TransferPricing`.

## 7. Tests and validation

**Unit tests:**
- every invariant in §3 and §5;
- the shell counted in `max_num_seqs`, router running, the balance set and preemption-free admission;
- the shell invisible to the prefix cache and never joined;
- top-up failure → `NoCapacity`;
- two `migrate` calls in one callback to the same dst (ledger);
- completion and kill at the same t;
- abort when the request finishes or is preempted before the freeze;
- source killed before or after the freeze; dst killed while frozen → readmit;
- cancel while queued, frozen, or in flight;
- deferred evict of a running prefill; evict of a QueuedHandoff → Err;
- a drained source not retired mid-copy;
- `boundary_state` dst hits truncated;
- hand-off bytes `legacy` vs `sequence`;
- a refusal dispatched at the same t;
- `two_phase` delta bytes, plus finish during phase 1;
- sharing-mode invariants on a multi-edge topology.

**Integration:** a noticed instance with K long-context requests. Migrated requests resume with zero recomputed tokens. A bandwidth sweep shows the migrate/recompute crossover.

**Sanity checks** (order of magnitude, labeled): stop-and-copy pause vs Llumnix's blocking-copy baseline; `two_phase` vs Llumnix's near-constant downtime; throughput vs NIC line rate × transport efficiency.

## 8. Resolved questions

- **Round 1:** stop-and-copy is the default, bracketed by `two_phase`; publish to the dst prefix cache; SLO-valued admission; finish-or-evict for prefills; a per-source limit (default 1).
- **Round 2:**
  - the shell lives in the dst scheduler's `inbound`;
  - top-up at the freeze;
  - delivery order: free source, release shell, allocate;
  - hand-off bytes keep the resident skip behind a `legacy` gate;
  - the oracle is restricted;
  - ΔP_SLO is defined from the new observables.

## 9. spotlab-core and `docs/schemas.md` §7 additions (with patch 8)

- **New core types:**
  - `WorkerRef(pub u32)` (IL global rank id);
  - `MigrationId(pub u64)` (driver-allocated, sequential per run, deterministic);
  - `MigrationReport { id, req: RequestId, src: WorkerRef, dst: WorkerRef, kind: MigrationKind }`, with `MigrationKind::{Frozen{t, bytes}, Completed{t}, Aborted{t, reason: AbortReason}}`;
  - `FailKind::Evicted`.
- **`Endpoint::Worker(WorkerRef)`.** The driver maps `Endpoint::Instance(i)`/`Worker(w)` to `IlEndpoint::Gpu`.
- **`Ctx` additions** (all object-safe, deterministic, sorted):
  - `workers(inst) -> Vec<WorkerRef>`;
  - `worker_requests(w) -> Vec<RunningView { id, context_tokens, committed_output, last_commit_t: Option<Time>, phase: Phase{Prefill, Decode, WaitingNoKv}, max_output_tokens, migrating }>` (`migrating`: a migration of it is in flight; `candidates` skips those);
  - `worker_free_blocks(w)`, ledger-adjusted for `migrate` calls earlier in the same callback;
  - `worker_free_seq_slots(w)`: free `max_num_seqs` slots (running + inbound shells count), ledger-adjusted likewise; `begin_migration` refuses `NoCapacity` at 0 and §4.5 `pick_destination` skips such workers;
  - `migration_bytes(req)` at current n;
  - `prefill_estimate_s(tokens, w)`;
  - `decode_step_estimate_s(w)`: the pricer at the worker's current batch (one pass; under speculation the verify of `gamma + 1` positions plus the drafter);
  - `expected_commits_per_pass(w)`: 1, or `1 + a1 + a1·a2 + …` from the pool's acceptance; the policies' `itl` (time per committed token, for `p_inplace` and context growth) is the pass over this;
  - `migrate(req, dst) -> MigrationId` (deferred);
  - `cancel_migration(id)`: before the freeze it aborts `Policy`; after the freeze it is an Error;
  - `evict(req)` (deferred).
- **`RequestProgress` gains `last_commit_t`.**
- **`RecoveryPolicy::on_migration(&mut self, ctx, ev: &MigrationReport) {}`.**
  - Engine-produced reports are dispatched after the engine step (arch §8.2 step 1).
  - Refusals detected while applying actions (`Precondition`, `NoCapacity` at `begin`) are dispatched right after that callback's actions are applied, at the same t, before the next §8.2 step (same recursion rule as `on_failed`).
- **`by_name(name, params, inputs: &PolicyInputs)`.** `PolicyInputs` carries the fitted output-length survival.

## Amendment A1 (2026-12-02, from the speculative-decoding design v2 §3.8)

When speculative decoding is enabled on the destination pool:

- **Delivery step 3** also sets `req.spec_pad = true`, so the first destination decode is padded: zero valid drafts, commits 1.
- **Shell sizing** at begin and at top-up is `blocks_for_context(n + 1 + nextn + L_ahead)` instead of `n + 1`, so "admission cannot fail" still holds.
