# Convergence spec v2: interface review (round 1)

## Convergence spec v2 review: blockers first

I read the spec at `/home/agent/workspace/spot-lab-converge/docs/design/convergence.md` and checked it against base code in `/home/agent/workspace/spot-lab`. I modified no files.

### Blockers

**B1. WP0 as written breaks the `spotlab` crate for all of Wave B.** Replacing `Ctx`/`RecoveryPolicy` in `spotlab-core/src/traits.rs:172-372` stops the driver (`ctx.rs:328`, `mod.rs:2543`) and all 7 policies from compiling. WP6 then cannot run its tests at all, because `doubles.rs` lives in the same crate. Patch §4 WP0 to be *additive*:
- (a) Move the old traits to `spotlab_core::legacy::{Ctx, RecoveryPolicy}` and point existing `use` lines at them with a mechanical sed.
- (b) Add the new traits under their final names. WP6 adds `policy::build_v3()`, and the driver switches over at the Wave B merge.
- (c) Add the engine façade methods to `engine.rs` with the final §2(b) signatures, delegating to code that already exists:
  - `end_node` → `end_pp_node` (`engine.rs:1872`)
  - `activate_worker` → `activate_pp_worker` (`:1990`)
  - `freeze_worker` / `worker_quiesced` → `freeze_pp_worker` / `pp_quiesced` (`pp_stage.rs:431,462`)
  - `has_pending_starts` → `pp_batch_pending`
  - `has_batches_in_flight` → `pp_batches_in_flight`
  - `flush_next_start` → `release_pp_batch` followed by `step`
  - `set_external_fence` → stores the value
  - `pass_event_stats` → zeros
  - `handoff_connector` → derived from `pp`
  - Add a `Placement::Nodes(&[usize])` variant (len 1 → `Node`, len ≥ 2 → `MemberNodes`; `Placement` is at `engine.rs:1404`).
- (d) Define `PassStageTimes` and a read-only `RuntimeReadout` trait for WP7.

This is about half a day, not 30 minutes.

**B2. Types used but not defined or colliding.**
- `ReplicaView` already exists in `types.rs:86` (`id`, `generation`) and backs `Ctx::replicas(inst)`. The new struct redefines it with `key`. Say "replace" and list its current users.
- Undefined: `LossCause`, `PhysicalLoss`, `RetirementKind`, `RoleTxnId`, `StageInfo`, `Placement::Nodes`, `PassStageTimes`. Say they are renames of `PpPhysicalLoss`, `PpRetirement`, `PpRoleTxnId`, `PpStageInfo`, `PpPassTimes`.
- `ReplicaView` and `ReplicaLost` derive `Serialize` (and `ReplicaView` also `Deserialize`), but `LayoutId` and `SlotOccupancy` have no serde derives (`types.rs:103,125`). WP0 must add them.

**B3. `Ctx` has no home for calls the policies make today.**
- `launch` returns `LaunchOutcome::Unavailable{until}` synchronously. OPF's on-demand fallback and retry depend on that (`opf.rs:180-215`, `pp_shrink.rs:186`, `pp_spotserve.rs:149`). `reconfigure() -> Result<ActionId, ActionError>` carries no `until` and no launched `InstanceId`s. Patch: `fn reconfigure(&mut self, plan: Plan) -> Result<PlanTicket, ActionError>`, where `PlanTicket { id: ActionId, launches: Vec<(usize /*replica idx*/, usize /*slot*/, LaunchOutcome)> }`. Evaluate `can_launch` at call time, as `launch` does now.
- `migration_after_estimate_s` was dropped (`hybrid.rs:279`).
- `workers(inst)` and `replicas(inst)` were dropped (`migrate.rs:551`, `hybrid.rs:517,880`). Add `fn instance_replicas(&self, inst: InstanceId) -> Vec<ExecutionKey>`.

**B4. Phase 8 guard can livelock (§3.1).** Pending starts get flushed today only because `pp_next_external()` returns `Some(now)` while `pp_batch_pending()` (`driver/pp.rs:1268-1276`). If `next_external()` keeps that term, the guard "`next_external() > t`" is never true. Then `external_step(t)` repeats forever and never flushes. Patch Phase 8:
> "…when `next_queued_event_time() > t` and no ext-heap/env/source/buffer-due/timeout item is ≤ t. `next_external()` returns `now` while `has_pending_starts()` or activations are due."

Also pin these three rules:
- The driver calls `set_external_fence(next_external_excluding_starts)` immediately before every `engine.step()`.
- `Engine::step()` flushes one start itself when `next_queued_event_time() > now && fence > now`, with `None` meaning +∞, as it does today (`engine.rs:3512`). Without this, standalone IL stalls: `src/serve/engine.rs:195` and `migration_tests.rs` never call `flush_next_start`.
- An empty or preempt-only Form never re-queues at the same `t`.

**B5. Hidden losses leak before `t_d` (§3.3).**
- `reconfigure(Use|PromoteStandby(hidden-dead))` returns `UnavailableTarget` synchronously, so the policy learns of the loss early.
- A `migrate` to a hidden-dead destination produces `DestKilled` reports.
- A role-wide plan with `expected = masked epoch` is rejected `StaleRoleEpoch`. `on_action` fires at the same `t`, the policy replans from the same view, and that is an abort/replan livelock (finding #3 comes back).

Patch: any action outcome or migration report whose cause is a hidden `CauseId` is held in `LossPipeline` and delivered at that cause's `t_d`, right after `on_replica_lost`. Role-wide plans validate `expected` against the *visible* epoch.

**B6. Boundary hooks and in-flight guards are not specified for Q ≥ 2 or the inline chain.**
- Today `remove_cancelled` and `migration_boundary` run before formation (`engine.rs:4015-4022`). The spec must say they run in every Form, whether inline or via `flush_next_start`.
- The migration freeze guard checks in-flight entries only for PP (`migration.rs:824-831`). Make it unconditional (`inflight.entries == 0`). Otherwise async P = 1 (Q = 2) freezes KV of uncommitted tokens.
- Assign this to WP2, not WP3.

**B7. The perf counter is ill-defined.** `spin_until` and preempt-only wakes (`engine.rs:4134-4156`) retire no batch. If they are popped as `BatchRetire`, `pass_events <= passes_retired` fails. Patch: give them their own `EventKind::WorkerWake` that the counter excludes, and assert the counter only for runs with spin = 0. Apart from that the guard is feasible. Legacy P = 1 already uses one `WorkerReady` per pass, and `Arc<str>` entries cost less than `PendingPass`'s `String` clones.

**B8. Large unowned surface.**
- `driver/mod.rs` functions with no owner: `next_external`, `should_stop`, `dispatch`/`dispatch_dyn`, `apply_launch`, `absorb_outcome`, `add_workers`, `reroute`, `join`, `run_stage`, `Driver::new`, and others.
- The `Driver` struct is owned by WP4, but WP5 needs a `loss` field and WP7 needs record fields.
- `Action` is defined in `ctx.rs` (WP5) but applied in `apply` (WP4).
- No one owns `cp_support.rs`, about 9k lines of driver tests (`tests*.rs`, `handoff_tests.rs`), `hybrid_tests.rs`, or `src/simulation/{spotlab_tests,migration_tests}.rs`.
- `record_generated_tokens` is used in `pricer.rs:201` and `step_cost.rs:207`, so keep it `pub(crate)` instead of deleting it.
- `pd.rs:246` writes `last_pass` (WP3's file vs WP1's field). WP0 should add a `clear_pass_state()` helper.

### Non-blocking notes
- §3.1 moves detections ahead of deadline kills. Today kills come first (`mod.rs:1688-1714`), so say the reorder is deliberate.
- SGLang overlap on a kill: today `settle_passes(killed)` commits the produced deferred first tokens at the kill (`engine.rs:4216`). Say whether that stays.
- Async (Q = 2) plus spec decode at P = 1: `next_draft_len` is unknown when the next batch is formed. Either make the combination a config error or use the previous draft length.
- `HiddenReplicaSnapshot` should show `prev_state`, not always `Serving`.
- `resubmit` and `drop_requests` should *silently skip* held requests, not raise an error.
- Mixed-lead loss across *different* event times is ambiguous.
- `HandoffStart` events vanish under emit-at-retire. Update the Phase 0 list.
- Policies get k `on_member_notice` calls per packed instance and must dedupe launches.

### Recommended grouping and assignment
- **WP0+ (coordinator, about half a day):** B1 façades, legacy-trait rename, B2 types.
- **Engine lead (Claude, with subagents): WP1 + WP2.** Scheduler and executor share `InflightState` and commit semantics, and splitting them serializes Wave A anyway. Subagents: port the `pp_stage` tests; port the IL test files.
- **WP3 KV transport (Gemini):** mechanical and self-contained.
- **Driver lead (Claude, with subagents): WP4 + WP5, owning all of `spotlab/src/driver/*` except the WP7 files.** Builds against the façades from hour 1. Subagents:
  - `loss.rs` + `view.rs`, unit-tested standalone;
  - `reshard.rs` port with the SpotServe fixes;
  - porting the driver tests.
- **WP6 policies (one Claude subagent, or two Gemini jobs):** one job for OPF, migrate, hybrid and `tags.rs`; one for `pp_shrink`, `pp_spotserve` and `reshard_plan`. Built against the new trait and `doubles.rs` only.
- **WP7 outputs (Gemini):** Python readers plus the Rust writer, built against `RuntimeReadout`.
- **Codex:** final semantic-merge review, focused on B4, B5 and packed W = 1.

### Critical files for implementation
- /home/agent/workspace/spot-lab/spotlab-core/src/traits.rs
- /home/agent/workspace/spot-lab/spotlab-core/src/types.rs
- /home/agent/workspace/spot-lab/src/simulation/engine.rs
- /home/agent/workspace/spot-lab/spotlab/src/driver/mod.rs
- /home/agent/workspace/spot-lab/spotlab/src/driver/pp.rs
