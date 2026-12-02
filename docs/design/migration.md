# Design: decode migration, migrate-vs-recompute policies, priority and deadline flows (Tier 2)

Status: **draft for adversarial review**. Extends `arch.md` §8.4–§8.6 and §11.2 (patches 7 and 8). Semantics are owned by this document; file formats and trait names follow `docs/schemas.md`.

## 1. Goals

1. **Mechanism (patch 8).** Move a running decode request's KV state from a noticed instance to a healthy replica before the kill, so it resumes without recomputing its prompt and committed output.
2. **Policies.** Choose per request among *finish in place* (drain), *recompute elsewhere* (replay), and *migrate*, using only observable information. Includes a SpotServe-like just-in-time variant and a contention-aware admission variant (direction F).
3. **Network (patch 7).** Weighted, priority-class and deadline-aware sharing on the single flow allocator. Recovery traffic (migrations, warned hand-offs, weight loads) then competes with ordinary hand-offs under explicit, configurable rules. This is the main networking contribution: recovery evacuation traffic contending with inference traffic.

**Non-goals:**

- live (iterative pre-copy) migration — T3;
- migrating requests mid-prefill (they recompute or finish their prefill per §4.3);
- cross-model or cross-TP-layout conversion beyond what IL's hand-off path already supports;
- migrating prefix-cache contents (only running requests move).

## 2. Realism anchor

vLLM 0.32 has no built-in live migration. Llumnix (OSDI'24) and DéjàVu implement KV migration on vLLM via block-wise copying over NCCL/RDMA. Disaggregated serving (NIXL/Mooncake transfer engine) moves KV between instances with RDMA.

We model **stop-and-copy at a pass boundary**:

1. The request leaves the source's running set at the end of its current pass.
2. Its KV (content blocks + per-request state rows, per the model spec) moves as one flow.
3. It is admitted at the destination with its KV present and continues decoding.

The cost is one paused interval (transfer time + destination admission). Llumnix's iterative pre-copy would shorten the pause; that is out of scope and stated as a limitation, since our numbers are pessimistic for migration.

## 3. IL mechanism (patch 8)

### 3.1 API

- **`Engine::begin_migration(req_id, dst_worker) -> Result<MigrationId>`**
  - Precondition: `req` is running in decode on a worker of a decode-capable pool, and `dst_worker` is a different, joined, non-draining worker of the same role.
  - **Freeze:** the request stops being scheduled. If a pass containing it is in flight, it leaves at that pass's end. Its committed tokens stay committed (patch 11 semantics).
  - **Reserve** at `dst` the KV blocks + state rows it needs (computed tokens + 1 lookahead block). Reservations count against dst capacity like allocated blocks, are invisible to the prefix cache, and can be released.
  - Fails (no side effects) if dst cannot reserve.
- **`Engine::migration_bytes(req_id) -> u64`:** content KV bytes for its computed tokens + state bytes, using the model's `kv_block_bytes` / state rows, i.e. what vLLM would copy.
- **Transfer:** the driver submits a `rec:` flow `Gpu(src) → Gpu(dst)` with `migration_bytes`, over NICs (`handoff_protocol` protocol, typically rdma) or intra-node when co-located.
- **`Engine::complete_migration(mig_id)`:** on flow completion, `req` is admitted at `dst` with all computed tokens resident (no recompute), the reservation is converted, the source KV is released, and decoding continues. TPOT/max-gap capture the pause.
- **`Engine::abort_migration(mig_id, reason)`:** releases the reservation.
  - If the source is still alive, the request **unfreezes** in place.
  - If the source was killed, the request fails normally (progress kept, patch 1/11 semantics) and goes to the driver's buffer for recompute.
- **Kill semantics:**
  - **Source killed mid-transfer:** the driver cancels the flow and aborts. The request fails and is resubmitted; nothing was delivered beyond committed tokens.
  - **Destination killed mid-transfer:** abort and cancel the flow. The request unfreezes at the source if alive; the policy may retry another destination.
  - **Destination killed after completion:** an ordinary kill.
- **Prefix cache:** migrated KV is not inserted into dst's prefix cache. (vLLM-with-migration implementations differ; conservative, stated.)
- **Invariants (tests):**
  - no duplicate committed tokens;
  - bytes conserved;
  - reservations never leak (KV usage returns to baseline);
  - a frozen request is never scheduled;
  - deterministic ordering.

### 3.2 Concurrency limits

- `max_concurrent_migrations_per_source` (default unbounded; swept): real systems serialize copies per source GPU.
- Flow caps follow the NIC/protocol model (per-flow and sub-cap).

## 4. Policies (spotlab::policy)

Policies see only observable information:

- context length;
- committed tokens;
- `migration_bytes`;
- the notice deadline;
- `Ctx::flow_estimate_s` (current contention);
- destination free capacity.

They never see the target output length. Oracle variants are named `oracle_*`.

### 4.1 Baselines (existing)

- `drain` (finish in place, recompute at kill);
- `replay` (recompute at notice);
- each with `replace_at`.

### 4.2 `migrate_all`

At notice, for each running decode request (ordered by largest context first), pick the destination with the most free KV. Begin migration if `flow_estimate_s(bytes) + safety_s < deadline − now`; else drain it (recompute at kill).

### 4.3 `jit_hybrid` (SpotServe-like arranger)

- Let requests keep decoding in place.
- At `t_mig(r) = deadline − safety_s − est_transfer(r)`, re-estimated on each timer under current contention, migrate those still running.
- Requests whose recompute cost is small (context ≤ `min_migrate_tokens`, swept) are left to recompute instead, since migrating them costs more bandwidth than recomputing.
- Prefill-phase requests on a noticed instance: if est(prefill completion + handoff/transfer) < deadline, let them finish; else cancel and reroute now (deadline-aware hand-off, direction C).

### 4.4 `admission_hybrid` (direction F)

With total shared bandwidth B_eff (from estimates) and deadline T:

- Choose the set to migrate by greedy value density: avoided recompute work ÷ bytes, where avoided recompute ≈ prefill time for (context) tokens, from the pricer.
- Admit while the cumulative transfer still fits before the deadline under fair sharing, re-planned on each completion.
- The rest drain in place or recompute.
- Report the greedy gap vs an `oracle_*` bound on small cases.

### 4.5 Destination selection

- Among non-noticed decode replicas of the same role, the most free KV, then the fewest running requests.
- Reservations from concurrent migrations are respected.
- Destinations on instances sharing the source's NIC are deprioritized.

## 5. Priority and deadline flows (patch 7)

- Each flow has `class` (handoff | rec | wl | offload), `weight` (default 1) and optional `deadline_t`.
- **Allocator modes** (`[network] sharing`):
  - `max_min` (current, default);
  - `weighted` (weighted max-min by class weights; config `class_weights`);
  - `strict_priority` (classes ordered by `class_priority`; lower classes get leftover);
  - `edf_within_class` (within a class, earliest deadline first via strict sub-priority; ties are max-min).
- **Recorded per flow:** `deadline_met` and `slack_at_completion`.
- **Defaults** keep current behavior. Experiments sweep: handoff-first vs rec-first vs max-min.
- **Invariants:** capacity conserved per edge; work conserving (no idle capacity while a flow is backlogged on that edge); determinism.

## 6. Metrics added

- **Per request:** `migrated` (bool), `migration_pause_s`, `recompute_tokens_avoided`.
- **Per run:** migrations attempted / succeeded / aborted (by reason), bytes migrated, deadline misses by class, recovery traffic share of NIC-seconds.
- **F3/F4 extensions:** policy comparison including `migrate_all` / `jit_hybrid` / `admission_hybrid` across hazard, notice lead, NIC tier, workload (Mooncake vs AgentX/DeepSeek-V4, where long contexts make recompute expensive).

## 7. Validation

- **Unit:** all invariants above; abort paths; source/dest kill races; reservation accounting under preemption pressure.
- **Integration:**
  - A single noticed instance with K running long-context requests. Migrated requests resume with zero recomputed tokens. TTFT is unaffected, max-gap ≈ pause.
  - A bandwidth sweep shows the migrate/recompute crossover.
- **Sanity vs published:**
  - Llumnix-reported migration downtime scales with KV size.
  - DéjàVu streaming throughput.
  - Order of magnitude only; labeled.

## 8. Open questions for review

1. Is stop-and-copy at a pass boundary the right fidelity/cost point?
2. Should migrated KV populate the destination prefix cache?
3. Is the value density for `admission_hybrid` the right objective, given that cost is per SLO unit?
4. Are the deadline-aware hand-off rules (§4.3) consistent with the existing driver ordering (§8.2) and P/D semantics (patch 1: first token delivered with the hand-off)?
5. Is a per-source migration concurrency limit realistic (NIXL/NCCL behavior)?
