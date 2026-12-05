Draft v4 at `4a87df4` fixes the finite-wave TTFT error and the scheduled-join race. Three issues still affect the MVP’s results: the activation-hop model omits receiver readiness, same-timestamp sends can use stale NIC rates, and losing a replacement reservation can retire an execution whose members are still alive.

## Ranked findings

### High

1. **The hop model is optimistic for the pinned vLLM transport.** In §§2.2, 3.2 and 8.3, a hop can finish while the destination is still sending its preceding batch. The pinned worker waits for that outgoing send before posting its next receive, and NCCL requires a matching receive. With `P = Q = 3`, negligible compute and equal hop time `x`, the draft permits retirements at `2x, 3x, 4x, …`. With the receive fence, the middle stage alternates receiving and sending, yielding `2x, 4x, 6x, …` in the same idealized limit. The `P·x` gate therefore enforces optimistic throughput for this case. **Fix:** pin the executor and transport, require both sender compute completion and receiver readiness before the timed hop, and revise the link-bound fixture. Keep the three zero-hop fixtures. [Design §3.2], [vLLM worker]​(https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/worker/gpu_worker.py#L1195-L1245), [NCCL point-to-point semantics](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html).

2. **The outer-loop order can start a send on the old NIC rate.** §§5.3 and 8.4 require a hop starting exactly at burst expiry to use baseline bandwidth. §6.2 still drains IL events first, and `process_stages` applies `Ext::NicCap` later. If a compute completion starts a hop inline at that timestamp, it reads and holds the burst rate for the whole send. An inline refill can also submit work before a same-time kill or cutover fence. **Fix:** distinguish PP completions from PP starts. Commit due results and finished transfers first, settle physical events and cap changes, then revalidate and start eligible PP work. A timestamp-aware cap lookup can also enforce the rate rule. Exercise the tie through `Driver::run` and preserve legacy ordering. [Design §5.3], [driver loop], [NIC updates].

3. **A reservation loss can kill healthy draining work or invalidate two generations.** §§6.2 and 6.4 allow a `WhenStopped` repair reservation alongside a live execution, then use live members, reservations and donors as triggers for the same retirement rule. If `[A,B]` is draining after B’s notice and booting replacement B′ dies first, applying that rule retires `[A,B]` and replays requests that could still finish. If A dies first and B′ is rebound before a same-timestamp zero-lead kill of B′, B′ can appear under both the retained failed key and the live successor. **Fix:** distinguish dependencies of the running execution, its pending repair and a cutover transaction. A reservation-only loss vacates or retries its slot. Finalize same-timestamp causes before rebinding reservations, with one retirement per impacted original execution. Test both B′ dying alone and B′ dying in the second physical phase. [Design §6.2], [design §6.4].

### Medium

- **Retained boot needs a wake-up in both directions.** §6.4 preserves `BootDone`, but it only starts a load if repair is already authorized. If B′ boots during detection delay, or in step 4 before authorization in step 5 at the same timestamp, its sole boot event is consumed. **Fix:** latch boot completion and run the same idempotent start-load check from both `BootDone` and repair authorization. Test both orders and the tie. [Design §6.4], [current boot handling].
- **Cancellation needs a retirement rule as well as a pinning rule.** §3.2 defers freeing pinned KV and says retirement commits results. If a request times out while its final prompt chunk is in flight, ordinary retirement can emit a first token after the driver finalized the request. The current driver rejects that commit. **Fix:** mark the cancelled attempt ineligible for further scheduling and suppress token, prefix, completion and handoff publication from its outstanding entries. Keep their physical timing and release pins at retirement. Assert zero post-cancel output in §8.3. [Design §3.2], [driver commit handling].
- **Cutover abort needs storage ownership that survives teardown.** §6.5 releases staging reservations and tears down unpublished workers while also preserving recoverable staged or imported contexts. If target X has imported a full context and another donor dies, tearing down X can free the only copy the next transaction expects to use. **Fix:** before teardown, move ownership of complete, live, capacity-charged extents to a recovery record. Replay contexts whose required extents are missing. Specify that a last leg completed and safely staged in the engine phase at the deadline satisfies the dependency, unless a required read remains. Test that tie and an abort after one successful import. [Design §6.5].

## Review 2 dispositions

| Review 2 finding | Status in v4 | Reason |
|---|---|---|
| High 1 · Round TTFT | **Resolved** | §§3.2 and 8.3 retire batches individually and gate on all three deterministic waves. |
| High 2 · Scheduled join beats kill | **Resolved** | §6.2 replaces PP `WorkerJoin` with a driver-owned intent validated after physical events. §6.7 covers a non-first member and buffered work. |
| High 3 · Same-time loss record | **Partially** | The retained snapshot covers deadline and zero-lead kills, including before attachment. Rebinding and reservation-only loss still need the rules in High 3 above. |
| High 4 · Replay owner and repair key | **Resolved** | §§6.2 and 6.4 give the driver a one-shot hold per attempt, distinguish the failed and repair keys, and route engine and deferred-action failures through the PP dispatcher. |
| Medium · Budgets and KV pressure | **Resolved** | §3.2 supplies both caps, the isolated-threshold exception, stable offsets, eviction and pinning rules. §8.3 exercises them. Cancellation publication remains a separate gap. |
| Medium · Role-wide cutover | **Partially** | §6.5 defines unroutable staging and one publication point. Donor abort is triggered explicitly, but retained KV ownership remains open. |
| Medium · EP and per-rank KV | **Resolved** | §§4 and 7 define stage-local EP and replicated KV-head accounting, gate unvalidated formats, and require planner/Rust parity. |
| Low · SGLang comparison | **Resolved** | §8.5 describes the replay scheduler and retirement difference and keeps the comparison loose. |
| Disposition H2 · Overlapping prompt chunks | **Resolved** | The scheduled frontier allows disjoint chunks in flight and their retirements determine TTFT. |
| Disposition H3 · Batch formation and reference | **Resolved** | The independent reference now has explicit cap, threshold and KV-pressure behavior. The transport issue above changes what the reference should model. |
| Disposition H4 · Typed PP actions | **Resolved** | A queued ID receives one applied or rejected outcome. Expected repair generation and replay ownership are explicit. |
| Disposition H5 · Notice, drain and repair | **Partially** | §6.4 separates B’s draining attachment from B′’s reservation and fences stale callbacks. The boot-before-authorization transition is missing. |
| Disposition M4 · Atomic routing | **Resolved** | All staged targets remain unroutable until one IL operation publishes the complete role. |
| Disposition L4 · Starting-worker fixture | **Resolved** | §6.7 tests both due `InitDone` and pending activation through `Driver::run`, including a startup notice. |

[Review 2].

## Timing and PP1

The zero-hop engine is specified well enough to derive the fixtures. A replica has one scheduler and at most `Q` submitted batches. Each stage consumes them in FIFO order. Compute completion makes a hop eligible on a nonfinal stage, send completion makes input available downstream, and final-stage completion retires the batch. The implementation needs the stage or boundary index alongside the execution key and batch sequence. With `Q = P` and uniform `τ`, retirement of batch `i` occurs at `(P+i−1)τ`. Reopening slots at retirement keeps stage 0 fed. This gives **7τ**, **11τ**, and **48τ** for 4, 8, and `270,336 / 8,192 = 33` chunks respectively. TTFT is the final chunk’s retirement for the isolated, uncached, aggregated fixtures. [Stage events], [validation gate].

Price each submitted batch once with the matching AISim `pp=1` artifact, then use `T(b)/P` per stage. Build the price input from the saved offset, scheduled token count and prefill/decode classification at submission. Current `RankBatch` reads live request counters, and current IL `run_iteration_in` advances request state when scheduling a pass. Reuse the pricing and allocation logic, but keep PP’s scheduled frontier separate from committed progress. Apply `record_progress` and handoff eligibility at retirement. For plain KV, retained blocks and in-flight reservations share the tightest rank’s logical block budget. The equal-stage split is a labeled approximation. [Design §6.1], [rank pricing inputs], [IL progress update].

**PP1 is isolated by configuration.** A PP-configured role at `P=1` can use PP timing, lifecycle and v2 output. Legacy roles retain their scheduler, pricer, join ordering and identities, and legacy-only runs retain v1 bytes. The reference bundle is sufficient as an acceptance requirement. Byte identity remains to be verified after implementation. [Design §6.1], [PP1 acceptance].

## Event traces against current code

| Case | Current behavior and v4 outcome |
|---|---|
| Kill vs due `InitDone` or already-`Starting` worker | A due external `InitDone` already loses. `end_instance` ends the VM and bumps its generation before step 4 checks the stage. An already-enqueued IL `WorkerJoin` wins today: `run` steps IL on ties, the join refreshes routing, and `absorb_outcome` flushes. The v4 driver intent closes that path and also fences a startup notice. |
| Deadline A plus zero-lead B | `process_external` calls `end_instance(A)` in step 1 and `end_instance(B)` in step 2b. Today each call synchronously drains removal reports and only sees attached workers. V4’s retained dependency lookup gives both physical settlements and one failure for the original execution. Before attachment it gives the same causes, zero failed requests and full startup cancellation. Successor rebinding needs the rule in High 3 above. |
| Already-noticed B, kill A, B′ booting | Current `end_instance` has no PP repair-target rebinding. Under v4, remove B from execution dependencies, retain its billing/refund eligibility, keep B′ on its physical clock and launch only A′. B’s later kill settles the VM only. B′ must start loading exactly once even if boot finishes before detection. |
| Standby assignment rollback | Current `run_stage(InitDone)` sees `standby` and returns the VM to `Standby`. V4 explicitly bypasses this branch for assigned PP slots, consumes standby status at publication, and restores eligible standby state on rollback. The old barrier and intent are fenced, so the same live VM can be assigned again. |
| Donor loss during cutover | Current `end_instance` cancels the victim’s own load and attached workers. It has no transaction-wide donor lookup. V4 must abort through the donor index before publication. A completed transfer can remove a donor dependency only when the bytes are safely owned. After freeze, admission stays closed through replan, with each context retained or replayed once. |

[Driver event phases], [IL `WorkerJoin`], [driver join handling], [legacy `InitDone`].

## AGENTS.md and validation limits

The draft preserves role-uniform hardware and parallelism, whole-replica placement, and the disabled mixed-`P′` option. §7 searches every feasible requested shape within the stated bounds, keeps reductions static and the shape screen off by default, and separates FP8 from BF16. Preserve the existing recovery-rate and hazard equivalence checks when extending exact dominance. The restart baseline is labeled as vLLM plus an external controller. For package 5, label the combination **SpotServe-style recovery with vLLM-class inference**. The published SpotServe engine uses FasterTransformer. The §8.3 reference checks implementation consistency under shared assumptions. It supplies no independent accuracy evidence for real PP latency or costs. [AGENTS.md], [planner dominance], [SpotServe implementation](https://arxiv.org/html/2311.15566v1#S5).

**Nit:** §8.3’s threshold fixture should say “another running or waiting request,” matching §3.2 and the pinned scheduler’s count. [vLLM scheduler](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/core/sched/scheduler.py#L603-L612).

HUB_NOTE[done]: Read-only review complete. No files changed and no builds, repo tests, hub jobs or burst runs were started. I traced the Rust paths, checked the pinned vLLM source and verified the timing recurrence. AISim decomposition and PP1 byte identity remain implementation acceptance checks.

VERDICT: revise