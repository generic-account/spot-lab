# Design: decode migration, migrate-vs-recompute policies, priority and deadline flows (Tier 2)

Status: **v2**, revised after adversarial review round 1. That round found 3 critical and 9 major issues; all are accepted.

- §5 (patch 7, flow sharing) is **frozen**.
- §3–§4 (patch 8 and policies) await review round 2.

Semantics are owned here. Trait and format names follow `docs/schemas.md` (§7 additions in §9 below). Expected size: patch 8 is about 400–600 LOC in IL, plus driver and policy code.

## 1. Goals

1. **Mechanism (patch 8).** Move a running decode request's KV from a noticed instance to a healthy replica before the kill, so it resumes without recomputing.
2. **Policies.** Choose per request among finishing in place (drain), recomputing elsewhere now (replay), and migrating, using only observable information. Includes a deadline-scheduled just-in-time variant and an SLO-valued admission variant.
3. **Network (patch 7).** Class-aware sharing on the single flow allocator, so recovery traffic competes with inference traffic under explicit, labeled rules.

**Non-goals:**

- migrating mid-prefill requests (they finish or are evicted and rerouted, §4.3);
- TP-layout conversion beyond IL's hand-off path;
- migrating prefix-cache contents.

## 2. Realism anchor

- **Llumnix (OSDI'24)** migrates running requests between vLLM instances by multi-stage live copy. Blocks are copied while decoding continues, then there is a final short stop. Its downtime is near-constant in sequence length, while blocking-copy and recompute baselines grow with it.
- **DéjàVu** streams KV to a replica continuously, trading steady bandwidth for near-zero recovery work.
- **vLLM 0.32's NIXL connector** pulls KV at block granularity after the receiver pre-allocates blocks. That is P/D only; vLLM has no live migration.
- **Dynamo-style "request migration"** re-sends the request with its generated tokens. That is our `replay`.
- **SpotServe** migrates KV context during re-parallelization, with just-in-time arrangement inside the grace period.

**Fidelity choice.** The default is stop-and-copy at a pass boundary, with a `two_phase` bracket (§3.4). Its biases:

- **Pessimistic on the per-request pause** (max-gap/TPOT SLO): pause ≈ bytes/rate, versus Llumnix's roughly constant downtime.
- **Roughly neutral on total bytes and deadline feasibility,** because decode KV is append-only.
- **Optimistic on control overhead.** `migration_setup_s` (default 5 ms, swept) is added as flow latency.

F4 conclusions that hinge on max-gap must hold under `two_phase`.

## 3. IL mechanism (patch 8)

### 3.1 Engine-owned migration

**`Engine::begin_migration(req_id, dst_worker, mig_id) -> Result<(), String>`.** The driver calls it when applying a policy's `Ctx::migrate` action.

- **Preconditions:** `req` is a running decode request on a live worker; `dst` is a different, joined, non-draining, non-noticed worker of the same role.
- **Reserve at once (§3.2).** The request is marked `migrating`.
- **Freeze at the request's next pass boundary.** The in-flight pass **commits**; this uses the hook point patch 10 uses for deferred cancels. At that point the engine:
  1. takes the request off the source scheduler, keeping its source blocks pinned;
  2. computes `migration_bytes` at that instant;
  3. submits an **engine-owned** flow (`Owner::Migration`, class `rec`, id `rec:mig:{req}:{attempt}`) over `handoff_path(src, dst)` with the protocol's per-flow cap and `migration_setup_s` latency.

  If the source worker is idle, the freeze happens immediately.
- **Delivery.** When the flow drains, the engine delivers to dst in the same step via a new `deliver_migrated`:
  - release the placeholder;
  - run the scheduler's hand-off-style admission (`allocate_blocks` for computed tokens + 1) and push the request straight into dst `running`;
  - publish the prompt hashes to dst's prefix cache, as IL's hand-off and vLLM's `cache_blocks` after a remote KV load both do;
  - release the source blocks;
  - leave `handoff_done_time` untouched; clear `pending_draft_len`; emit any overlap-deferred first token at the freeze.

  Admission cannot fail: the released placeholder blocks are at least what is needed, and prefix hits only lower the need.
- **Events.** `StepOutcome.migrations: Vec<MigrationEvent { mig_id, req_id, kind }>`, where `kind` is `Frozen { t, bytes }`, `Completed { t }` or `Aborted { t, reason }`.
- **Abort reasons:**

  | Reason | When |
  |---|---|
  | `NoCapacity` | Destination cannot reserve |
  | `Precondition` | Checks above fail |
  | `SourceKilled` | Source dies before or during the transfer |
  | `DestKilled` | Destination dies during the transfer |
  | `Finished` | The request completed in the freezing pass |
  | `Preempted` | Preempted before the freeze; it holds no KV |
  | `Cancelled` | Patch 10 |
  | `Policy` | The policy withdrew it |

- **Kills:**
  - **Source killed:** the flow is cancelled and the placeholder released. The request fails normally (progress kept; patch 1/11/12 rules) and goes to the driver buffer.
  - **Destination killed during the transfer:** the flow is cancelled and the placeholder released. The request unfreezes at the source if alive; otherwise it fails.
  - **Completion and kill at the same t:** engine events come first, so the migration succeeds.
- **Interactions:**
  - **Retirement:** `holds_nothing` is false while a replica is the source or destination of a live migration, so drained replicas don't retire mid-copy.
  - **Patch 10:** `CancelLocation::Migrating` cancels the flow and releases the placeholder and source blocks. It returns `Removed`, or `Deferred` if the request is not yet frozen.
  - **New `Engine::evict_request(id)`:** returns a `FailedRequest { reason: Evicted }` with progress kept, routed through `fail()` so patch 1/12 rules apply. Used to reroute prefill requests and KV-less waiting decode requests at notice.

### 3.2 Reservation: placeholder

- **Shape.** Dst holds `blocks_for_context(num_computed_tokens + 1 + lookahead)` anonymous blocks, content plus aux, with no hashes.
- **How it is created.** By allocating on a hash-less shell request held in the engine's migration map, absent from `running`/`waiting`. It is **never** a radix landing, so it is not joinable.
- **What it counts toward:** `num_free_blocks`, `kv_used_frac`, the router load, one `max_num_seqs` slot, and dst's balance-set and preemption-free projections.
- **Not reused:** `reserve_blocks_for_transfer`. It creates joinable landings and skips aux blocks.
- **Patch-13 models.** No `boundary_state` checkpoints move, so dst prefix hits on migrated content are cut back to the deepest checkpointed boundary (usually none). This is correct behavior.
- **Comparison with P/D hand-off.** IL's existing hand-off path does not pre-reserve; the decoder admits on arrival. vLLM's NIXL path pre-allocates. The difference is stated, and hand-off reservation is T3.

### 3.3 Bytes

`migration_bytes(r) = content_blocks_for_tokens(n) × bytes_per_block + kv_window_bytes(n) + per_sequence_state_bytes`, with `n = num_computed_tokens` at the freeze.

- Content is counted at page granularity; windows and state exactly.
- The dst-resident prefix is not subtracted in v1 (conservative).
- Patch-13 checkpoints are never transferred.
- **The P/D hand-off adopts the same function.** It currently uses `kv_storage_bytes(n)`, which omits `per_sequence_state_bytes` and padding: a latent IL bug for linear and compressor-state models. Re-run the patch-12 and DeepSeek-V4 validations after the change.
- **Limitations:**
  - MLA latent replication across TP ranks is not modeled, so MLA bytes are a lower bound by up to ×TP. DeepSeek-V4 results are labeled.
  - Drafter KV (speculative decoding) is excluded.

### 3.4 Concurrency and the `two_phase` bracket

- **`max_concurrent_migrations_per_source`:** default **1**, swept over {1, 2, 4, ∞}. Migrations queue per source. A queued migration does **not** freeze its request; it keeps decoding until dequeued. Pause ≈ its own transfer + ≤ 1 pass. A limit of 1 matches NCCL send/recv serialized on one stream; NIXL/UCX concurrency is the engine's choice.
- **`migration_mode = stop_and_copy | two_phase`.** In `two_phase`:
  - the request keeps decoding during a flow of its current full KV;
  - then it freezes;
  - a delta flow carries the blocks produced meanwhile, and delivery follows.

  This bounds the pause bias.

## 4. Policies (`spotlab::policy`)

**Observable information only:**

- context and committed tokens, `max_output_tokens`;
- `migration_bytes`;
- the notice deadline;
- `flow_estimate_s` (mode-aware, capped);
- per-worker free blocks (ledger-adjusted);
- a pricer prefill estimate;
- a **workload-level** empirical output-length distribution fitted on selection seeds.

Target output lengths are never visible. `oracle_*` policies may read them.

### 4.1 Baselines (existing)

`drain` (recompute at kill) and `replay` (recompute at notice), each with `replace_at`.

### 4.2 `migrate_all`

At notice, enqueue every running decode request per source, in value-density order (§4.4 with λ = ∞). Requests whose estimated serial completion misses `deadline − safety_s` drop out of the queue, last first, and go to `replay` now.

### 4.3 `jit_hybrid` (deadline-scheduled arranger)

- **When it plans:** at notice, and on every `on_migration` event or re-check timer (period `replan_s`, swept).
- **Schedule:**
  - Order the selected set per source by value density (§4.4).
  - Schedule backward from `deadline − safety_s`: `start_k = start_{k+1} − est_k`, with `est_k` from `flow_estimate_s` at the per-source concurrency limit.
  - Set a timer at `start_1`.
  - Requests whose `start_k < now` drop out (last first) and drain or recompute (§4.4 rule).
- **`safety_s`** covers one maximal pass plus estimate error. It is swept, because `flow_estimate_s` is neither an upper nor a lower bound under arrivals and departures.
- **Prefill-phase requests on a noticed instance:** if the mode-aware estimate of (prefill end + hand-off) is before the deadline, they finish. Otherwise `evict_request` and reroute now.
  - The first token counts only once the hand-off completes (patch 1).
  - `Engine::set_worker_deadline(w, t)` tags hand-offs leaving the noticed worker with `deadline_t` (used by EDF, §5).
- **KV-less waiting decode requests** (preempted) on a noticed decoder are evicted and rerouted at notice.

### 4.4 `admission_hybrid` (SLO-valued)

- **Value:** `value(r) = ΔP_SLO(r) + λ · ΔGPU_s(r)`.
  - `ΔP_SLO = P(SLO met | migrate, pause = est_r) − P(SLO met | best of finish-in-place, recompute-now)`. It uses the empirical survival `P(L > remaining | committed)` and the request's remaining gap budget `g − (now − last_commit)`.
  - `ΔGPU_s` = recompute GPU-seconds avoided, from the pricer.
  - λ is a shadow price, swept: 0 = pure SLO, ∞ = pure work.
- **Selection:** greedy by `value / bytes`, scheduled serially per source as in §4.3, re-planned on every `on_migration` event.
- **Not chosen:** `replay` now, unless `P(finish before deadline) > p_finish` (swept), in which case drain.
- **`oracle_admission`:** the best static plan (subset plus per-source order fixed at notice), found by exhaustive enumeration with re-simulation at the same seed, for K ≤ 8 requests on one noticed source.
  - It is a bound **within that policy class** only.
  - It may read target output lengths.
  - The greedy gap is reported as ΔN_SLO and Δ$/SLO-unit with paired CIs.

### 4.5 Destination selection

- Among live, non-noticed replicas of the same role, minimize estimated completion time. This includes dst-rx contention from queued migrations, subject to ledger-adjusted free blocks ≥ need.
- Ties go to fewest running requests, then worker id.
- A destination noticed mid-transfer is reported via `on_notice`; the default lets the transfer complete.

## 5. Flow sharing (patch 7): FROZEN

- **Class of each flow:** `Owner::Handoff → handoff`, `Owner::Migration → rec`, `Owner::Worker/Write → offload`, `External` by id prefix (`wl:` / `rec:`).
  - Hand-off and `rec` flows get the same per-flow cap from the protocol's single-flow model.
  - `Engine::set_worker_deadline` tags hand-offs leaving a noticed worker.
- **Modes** (`[network] sharing`):

  | Mode | Behavior |
  |---|---|
  | `max_min` (default) | Must be **bit-identical** to the current allocator (regression test) |
  | `weighted` (ETS-like, two-pass) | Pass 1: progressive filling where each NIC edge is split into per-class virtual capacities `w_c/Σw × C_e`; non-NIC edges are shared. Pass 2: max-min over the residual capacity across all classes. A flow's rate = pass 1 + pass 2. Work-conserving and starvation-free. Config `class_weights`. |
  | `strict_priority` | Sequential progressive filling by class priority (`class_priority`) over residual capacities. Starvation is possible and reported (`starved_s` per class). |
  | `edf_within_class` | Inside a class, sequential filling by (`deadline_t`, flow id); no deadline = +∞. |

- **Determinism:** flows are filled in sorted (class, deadline, id) order.
- **`estimate_new`** runs the active mode's allocation with a virtual flow added, honoring caps. `Ctx::flow_estimate_s` passes the protocol cap.
- **Invariants (tests):**
  - per-edge capacity conserved;
  - every backlogged, uncapped, post-latency flow crosses a saturated edge;
  - under `weighted`, each class with demand gets at least its guaranteed share on each NIC edge;
  - `max_min` bit-identical.
- **Realism labels:**
  - `max_min` approximates per-flow fair TCP/DCQCN (ignores TCP RTT unfairness).
  - `weighted` and `strict_priority` are achievable on operator-run RoCE/InfiniBand with DCB (ETS/strict traffic classes, PFC per priority, DCQCN within a class). They are **not** available on AWS EFA/ENA, where they model an idealized, work-conserving application-level scheduler.
  - `edf_within_class` is always an idealized application-level scheduler.
- **Per flow:** `deadline_met`, `slack_at_completion`, slowdown (actual ÷ alone-on-path).

## 6. Metrics

- **Per request:**
  - `recovery_path` ∈ {in_place, migrated, recomputed_at_notice, recomputed_at_kill, evicted_prefill};
  - `migration_queue_s` (enqueue → freeze), `migration_pause_s`;
  - SLO outcome; `recompute_gpu_s`.
- **Per run:**
  - migrations attempted / succeeded / aborted by reason;
  - bytes migrated and aborted bytes;
  - wasted migrations (requests that would have finished in place);
  - destination preemptions while placeholders are held;
  - per-class flow slowdown, `starved_s`, NIC-seconds by class;
  - hand-off TTFT inflation attributable to `rec` traffic (paired against `max_min` with the same seed).
- **Billing:** `rec` bytes are billed through `TransferPricing` ($0 within one zone).

## 7. Tests and validation

**Unit tests:**

- every invariant in §3, §5;
- two `migrate` calls in one callback to the same dst (ledger);
- completion and kill at the same t;
- abort when the request finishes or is preempted before the freeze;
- cancel while queued, frozen, or in flight;
- a drained source is not retired mid-copy;
- placeholders are invisible to the prefix cache and never joined;
- dst `max_num_seqs` respected;
- `boundary_state` dst hits truncated;
- each sharing-mode invariant on a multi-edge topology (two sources, one dst rx).

**Integration:** one noticed instance with K long-context requests. Migrated requests resume with zero recomputed tokens. A bandwidth sweep shows the migrate/recompute crossover.

**Sanity checks (order of magnitude, labeled):**

- our stop-and-copy pause vs Llumnix's *blocking-copy* baseline;
- `two_phase` vs Llumnix's near-constant downtime;
- transfer throughput vs NIC line rate × transport efficiency.

## 8. Resolved questions (from round 1)

1. **Stop-and-copy:** yes, as the default, with queue-free pauses and the `two_phase` bracket.
2. **Dst prefix cache:** yes, publish. Required by IL's manager invariants and consistent with vLLM.
3. **`admission_hybrid` objective:** SLO-valued (§4.4).
4. **Prefill handling:** finish if feasible, else `evict_request`. Engine-side deadline tagging. `safety_s` includes one pass.
5. **Per-source limit:** an application-level knob, default 1, swept.

## 9. `docs/schemas.md` §7 additions (with patch 8)

- `Ctx::migrate(req, dst_worker) -> MigrationId` (deferred). Refusals arrive as `Aborted`.
- `Ctx::evict(req)`.
- `Ctx::worker_requests(w) -> Vec<RunningView { id, context_tokens, committed_output, phase, max_output_tokens }>`.
- `Ctx::worker_free_blocks(w)` (ledger-adjusted).
- `Ctx::migration_bytes(req)`.
- `Ctx::prefill_estimate_s(tokens, worker)`.
- `Endpoint::Worker(WorkerId)`.
- `RecoveryPolicy::on_migration(&mut self, ctx, ev: &MigrationEvent) {}`, dispatched after the engine step that produced the event (§8.2 step 1).
- `DriverCtx` keeps a callback-local reservation ledger.
