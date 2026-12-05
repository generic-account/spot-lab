# Adversarial review of `docs/design/pp.md` (commit 995467d)

Read-only; I edited nothing. I checked the doc against the code you listed and re-verified the AISim P2P claims at `8d4c500` (`llama.py:228-230`, `communication.rs:476-497`). The layer-split rule and the §4 memory arithmetic hold. The "removal wins" ordering matches `process_external`: kills are steps 1–2, and `process_stages` is step 4. I had no vLLM 0.32 source, so the §2 vLLM claims rest on the doc's citations plus a web check. That check supports "engine dead, external restart" as the baseline. I could not verify `ray_executor_v2.py#L472-L483` or the `max_in_flight_tokens` line. In this review "V1" means the vLLM 0.32 V1 engine.

HUB_NOTE[done]: review finished. Verdict is revise: 6 high findings, no rework needed.

## Seams in cleanup.md's last section

| Seam | Resolved? | Gap |
|---|---|---|
| Readiness barrier | Mostly. The `(ReplicaId, generation)` barrier with a bit per slot is sound. | `lc.init_s` versus `pp_restart_s` is ambiguous (M2). Standby promotion is undefined (M1). |
| Join bookkeeping (`joining` cleared via the first member) | Yes for PP. The pending join moves onto the execution. | PP1 keeps the latent bug, which is harmless. `pool_active` stops counting scheduled joins for PP only, which changes arrival-at-join-time routing (not PP1). |
| Placement history `[A,B,C]→[B]` | Yes: append-only snapshots, plus separate live and planned indexes. | `FailedInfo.instance` and request `instance` still use the first member (M5). |
| Node liveness / placement over an ordered set | Yes, and detailed. | Per-worker KV capacity and pricer overrides are not in any package's scope (M7). |
| Load plans | Yes. | None. |
| Deferred items (OPF, migration intent) | OPF is deferred. Intent is made explicit. | Legacy `Ctx` actions on PP members are not addressed (H4). |

## Event-order scenarios

- **Two losses at the same timestamp** (step 1 or 2b, then 4, then 5): this works. The first `end_instance` kills the worker. The second finds `worker_state` empty, provided dedupe is implemented as §6.2 says. The loss callback then runs once. Package 2 does test this.
- **Member init and a kill at the same timestamp:** the kill wins, because kills run before step 4. A notice at the same timestamp is also caught by the "no notice" check.
- **Member loss during load:** this works. The execution key plus `Inst.gen` discards stale stage events. Survivors' lifecycle state must be reset to idle after invalidation (M1).
- **Loss while Orphaned:** `Replica::orphan()` bumps the generation only on a state transition (`instances.rs:21-26`), so it is not enough. Superseding a Reconfiguring execution needs an unconditional bump (H4).
- **Notice then kill, and a noticed survivor:** this breaks in two places (H5).
- **Standby promotion into a PP replica:** undefined (M1).

## Findings

### HIGH

**H1. §6.5 is not SpotServe, and it breaks the AGENTS heterogeneity rule** (lines 176-181, 146).
- SpotServe picks one global configuration `(D,P,M,B)` for the whole fleet. It maps devices across all instances with Kuhn–Munkres, and it migrates KV on every reconfiguration.
- The design instead shrinks one replica to P′<P using only that replica's survivors, keeps TP fixed, and runs the degraded worker next to full-size workers in the same pool. Line 181 counts the degraded worker as a routable replica.
- That is mixed parallelism inside one role. AGENTS allows different parallelism only between roles. It is also an invented mechanism.
- On restore, in-flight requests are replayed with empty KV, which SpotServe does not do.
- *Failure scenario:* a headline "SpotServe saves X%" is really a SpotLab-defined elastic-PP policy.
- *Fix:* either relabel it "per-replica elastic PP (SpotServe-inspired)" and get an explicit owner exception, or implement a role-level global `(D,P)` reconfiguration. The cheapest faithful subset is the same-P restart that reuses survivor weights, with no P′.

**H2. The round model understates TTFT pessimism for long prompts** (lines 18, 46, 65).
- §2.2 admits "per-chunk pipelining of one prompt: U". Yet the pass caps each request at one `max_num_batched_tokens` chunk per round.
- If vLLM schedules the next chunk of the same prompt into the next micro-batch, then a prompt of n chunks takes about (n+P−1)·τ in vLLM. The round model takes n·R, roughly n·P·τ.
- A 262k prompt is 32 chunks, so the model is about 2× slower at P=2 and 4× at P=4. This hits the >262k models you chose to include and biases results against PP.
- The labeled bias of (P−1)τ/2 covers admission granularity only.
- *Fix:* decide the same-prompt chunk-pipelining question before building. Either allow a request to span micro-batches within a round, or label this bias and exclude long-prompt TTFT from headlines.

**H3. LPT partitioning is invented, and §8.3 may validate the formula against itself** (lines 46, 66, 209, 229).
- V1 forms micro-batches greedily at staggered times. Requests in flight are excluded, so groups form from arrival history and tend to stay separate.
- LPT balances them, which is optimistic for PP. Greedy formation at a round start puts all decodes in micro-batch 1, which is pessimistic. V1 sits between the two.
- The §9 example (three 6-token chunks, two 10-token batches) shows LPT breaking the per-batch cap.
- "Random micro-batch mixes" in the reference model would not test either problem.
- *Fix:* the reference model must implement V1's rules: greedy fill, in-flight exclusion and a hard per-batch cap, with request arrivals. Use the same rule inside the round model. Add a P+1 depth sensitivity (the V2 runner uses P+1). Say in advance what happens if §8.3 fails, since Option B costs 3–5 days.

**H4. The membership interface is not concrete enough to build on** (lines 150-155).
- No Rust signatures are given for the reconfigure action, `Ctx::replica(id)`, or the replica-loss callback. The default methods needed so the `Ctx` test doubles keep compiling are not given either (`traits.rs` test `RecCtx`, `policy/hybrid_tests.rs`).
- `ReplicaView` has no slot occupancy: vacant, pending launch, or attached.
- Existing per-instance `on_kill` policies would launch one replacement per lost member. The vllm_restart policy would then fill the same slots, giving duplicates.
- `kill_workers`, `drain`, `terminate` and `promote_standby` on a PP member are undefined. Today `kill_workers` sets `WorkersKilled` on that one instance only (`mod.rs:2548-2551`).
- How a new PP replica gets created from P launches is not specified, for example for scale-out.
- `orphan()` cannot express "supersede while Reconfiguring" (see the scenarios above).
- *Fix:* add a signatures section. Add `Replica::invalidate()` with an unconditional bump. Reject non-PP-aware policies on PP roles at config validation. Define the legacy actions on PP members as reject or replica-wide. Review the interface adversarially before package 2.

**H5. A noticed member blocks the restart, and notice-then-kill is under-specified** (lines 169-172, 153).
- Scenario: R=[A,B]. B gets a 120 s notice and the replica drains. Then unnoticed A is killed. The worker dies and R is orphaned.
- B is alive but noticed, so it is excluded from any plan. Its slot is not "missing", so §6.4 step 3 ("fill all missing slots") waits for B's kill, an outage of up to the full lead time.
- The alternative is `terminate`, which forfeits the refund.
- Also, a graceful drain-complete orphans the replica with no callback (`on_drained` requires `wants_drained`).
- *Fix:* allow the reconfigure action to vacate a noticed instance's slot without ending it. A noticed member should count as missing for restart. State what a drain-complete does for PP.

**H6. Scope and schedule against Dec 11** (lines 183-196).
- It is Dec 5 and the report window closes Dec 11.
- Packages 1, 3 and 4 all edit `engine.rs` and `graph.rs`. Packages 2 and 5 both edit `driver/{mod,instances,ctx}.rs`. Package 6 depends on everything. No dependency graph is given, so the claim of "independently testable" does not mean parallel.
- Package 4's first enabled matrix is PP prefill to PP1 decode with matching TP. For the §4 target models, PP1 decode does not fit, so the matrix may produce no tuple the planner can emit.
- *Fix:* declare an MVP of packages 1, 2 (`vllm_restart` only), 3 and 6, gated on §8.3. Defer packages 4 and 5. Give a dependency DAG.

### MEDIUM

**M1. Standby promotion into a PP replica is undefined.**
- `Action::Promote` clears `standby` immediately and requires state `Standby`. If the plan is invalidated mid-load, the instance is neither a standby nor a member. It can never be promoted again and is billed idle.
- Resident-weight standbys have no meaning for a stage.
- *Fix:* define assignment as a distinct action. Make the standby flag restorable, or treat these instances as "booted unassigned". Forbid `weights_resident` standbys on PP roles.

**M2. Init and lifecycle semantics.**
- §6.4.3 uses `pp_restart_s` while `run_stage` also schedules `InitDone` at `lc.init_s`. It is not stated which applies to PP members.
- A replica-level "last member deserialized" trigger is needed beyond the per-instance `LoadDone`.
- The SpotServe init cost is unspecified. The wrong default silently decides the baseline comparison.

**M3. The restart controller is invented and the baseline is optimistic or pessimistic in specific ways.**
- There is no failure-detection delay. A killed VM cuts NCCL or socket connections, so detection can take minutes. The doc's hedge is only the "60 s" default.
- Ray head-node loss differs from worker loss.
- Remote reload on survivors is pessimistic (page cache or local disk would be used). That favours the SpotServe-style policy. Either report both reload variants or put local reload in the default set.
- Regrouping survivors across replicas is excluded without being labeled.
- The text says "the deployment controller", but it is not vLLM's behaviour. Label it so in §2.6 and §6.4.

**M4. The restore cutover is unspecified** (line 181). Serving on P′ while additions boot needs the new layout on the same GPUs at cutover. It is unstated whether in-flight requests replay, as the unexpected-loss path does, or move via KV transfer. That is a large behaviour difference.

**M5. Outputs and attribution have no owner.**
- Request `instance` and `FailedInfo.instance` use the first member (`worker_instance`, `mod.rs:909-912`). The kill of member B is reported with failures attributed to A.
- New PP-only time-in-state rows need output and schema changes, and `docs/schemas.md`, ledger and `ff_rebill` readers need updating.
- Package 2 lists `observe`, `record` and `outputs` but defines no output contract. Package 6 mentions the analysis readers only for one CLI run.

**M6. The PP1 byte-identity corpus is too narrow** (line 196).
- It lists aggregated, P/D, migration and failure-free. It omits notice and drain, standby promotion, availability windows and NIC burst.
- Those are the paths `pool_event`, `reroute`, `kill_il_workers`, `absorb_outcome` and `pool_active` touch.
- *Fix:* generate the pre-change reference bundle first and include those scenarios.

**M7. Gaps in package scopes.**
- The `Topology::{aggregated, from_disagg_per_pool, build_pool}` PP path (§6.1) is in no package's file scope.
- `spotlab/src/ff.rs` is also in no scope. Failure-free sizing uses it.
- Per-worker KV capacity and pricer overrides for resized workers need an engine change that no package owns.
- Package 2 cannot execute a fixture without packages 1 and 3.

**M8. Planner search cap** (line 200). "Every feasible P up to the layer count" contradicts "declared cap (default 8)". A cap is allowed only as a static, pre-declared reduction rule, recorded in the run identity. A cap of 8 also silently drops P≥12 shapes, such as Qwen3-235B BF16 on 1-GPU instances. Declare the cap in the spec and justify it, or remove it. Include layout, fabric and flow limits in the dominance signature, which is the B4 class of bug.

### LOW

- **L1.** The §3.2 round formula's link-bound branch gives (2P−1)x where the steady-state period is P·x. It is practically irrelevant for the target configurations, because x < P·τ there. Check it in §8.3 anyway.
- **L2.** The §5.3 approximation (activations do not slow flows) understates contention precisely during SpotServe donor copies and handoffs on the same NIC. Add that to the label.
- **L3.** The citation `topology.rs:165-177` for `aggregate_memory_capacity` is stale; it is at line 75. The PP3 KV figure is about 138k by my arithmetic, against the doc's ≈142k.
- **L4.** Same-timestamp kill after a scheduled join needs a test (starting worker with a pending join). The doc handles it in prose but package 2's acceptance list does not name it.

## Checks

**Q2, realism.** Whole-replica restart is the right baseline for vLLM 0.32. Three things need labeling: the controller, the survivor-reuse default, and detection latency (M3). The SpotServe policy as written is not faithful (H1).

**Q3, packages.** Not independent in file scope and not in dependency order (H6, M7). The PP1 test corpus needs widening (M6).

**Q4, planner.** The cap contradicts "search every feasible shape" (M8). The rest is consistent. Rounding on replicas, the market-count multiply and whole-group sizing look right against `layout.py`.

**Q5, open questions.**
- The defaults are mostly sound, but the following are missing from §9:
  - the MVP cut and what happens if §8.3 fails;
  - an owner exception for mixed-P workers (H1);
  - output schema and attribution (M5);
  - failure-detection delay and head-node handling (M3);
  - local versus remote reload as the default (M3);
  - mixed OD/spot members, with a coordinator on on-demand;
  - cross-replica regrouping.
- The LPT/per-batch-cap question should be resolved before building, not deferred (H3).

VERDICT: revise