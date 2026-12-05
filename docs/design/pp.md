# Design: multi-instance replicas with pipeline parallelism (PP)

**Draft v3**, revised against [the v2 adversarial review](reviews/pp-v2-review1.md). The round model supersedes the heuristic bracket in arch.md §8.8. §6 specifies patch 9 and its driver integration. §9 records the recovery decisions for the owner.

## 1. Goal and scope

Serve models whose weights exceed one cheap instance (Llama-3.1-70B BF16/FP8, Qwen3-235B-A22B BF16/FP8, DeepSeek-V4-Flash) on **P instances per replica**. Each instance is one pipeline stage running TP = its GPU count.

- **Target shapes:** 1-GPU g6e/g7e.{2,4,8}xlarge, 4-GPU g6e.12xlarge, and 2× p5-class for the largest models.
- Every serving replica in a role uses the same parallelism and instance type. Stages own contiguous layer ranges as in vLLM.
- **Non-goals:** heterogeneous stages, per-layer placement, cross-AZ replicas (§5), intra-node PP, cross-node TP/EP, and PP combined with DP-attention, context parallelism or speculative decoding. §6.5 covers recovery extensions under the role-level constraint.

## 2. Reference semantics: vLLM 0.32 (V1 engine)

The task brief's "virtual engines" are **V0** semantics. V0 had one scheduler per virtual engine, and each scheduler took `num_gpu_blocks //= pipeline_parallel_size` ([v0.6.3 scheduler.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.6.3/vllm/core/scheduler.py)). V0 has since been removed. In 0.32 (V1):

1. **One scheduler and a bounded FIFO of batches.** `EngineCore.step_with_batch_queue` schedules while there is room, submits `execute_model(..., non_block=True)`, and consumes results in submission order. Sync scheduling with the V1 model runner gives depth `Q = P`. V2 with async scheduling gives `Q = P + 1`. The aggregate in-flight token bound is `Q × max_num_batched_tokens`, with a separate hard token cap on each batch. [Engine core](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/engine/core.py#L642-L721), [queue and token bounds](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/config/vllm.py#L545-L565).
2. **Greedy fill and token eligibility.** The scheduler visits running requests, then eligible waiting requests in scheduler order, clipping chunks to the remaining batch budget and enforcing `max_num_seqs` globally. It advances `num_computed_tokens` on submission and computes new work from the gap to `num_tokens_with_spec + num_output_placeholders`. **An in-flight chunk does not exclude its whole request.** Known, unscheduled prompt positions can enter the next batch. Once that frontier is exhausted, the request has no more work until a result supplies a token. This excludes a request with a sync decode in flight. The executor dispatches each scheduler output to the ranks. Each stage receives the preceding stage's tensors and waits for its own previous send before the next forward pass. For an isolated prompt with n similar chunks and negligible hop time, the ideal pipeline takes about `(n + P − 1)·τ`, compared with `n·P·τ` under a one-chunk restriction. [Scheduler fill](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/core/sched/scheduler.py#L619-L725), [submission accounting](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/core/sched/scheduler.py#L1497-L1516), [executor dispatch](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/executor/multiproc_executor.py#L317-L336), [PP worker](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/worker/gpu_worker.py#L1195-L1245).
3. **One logical KV space, sized by the tightest rank:** "Change the num_blocks of each worker to the smallest among all workers" (`get_kv_cache_configs`, [kv_cache_utils.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/v1/core/kv_cache_utils.py)). Each stage stores only its own layers' KV.
4. **Layer split** ([`get_pp_indices`](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/distributed/utils.py)): ⌊L/P⌋ layers per stage, with the remainder going to stages −2, −3, … (never the last); `VLLM_PP_LAYER_PARTITION` overrides it. The embedding is on stage 0; the norm and `lm_head` are on the last stage ([llama.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/model_executor/models/llama.py)).
5. **Payload.** `IntermediateTensors{hidden_states, residual}` are **two** [tokens × hidden] BF16 tensors (llama.py). Each TP rank sends 1/tp of them over NCCL, and the receiver all-gathers over its TP group ([parallel_state.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/distributed/parallel_state.py) `send_tensor_dict`).
6. **Failure.** A detected rank loss shuts down the distributed executor. SpotLab models an external controller that repairs the allocation and recreates the engine with empty KV. Detection delay, head-node handling and reload source are controller assumptions (§6.4). [Ray executor worker monitor](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/executor/ray_executor_v2.py#L445-L485).

## 3. Timing

### 3.1 What AISim offers (checked at third_party/aisim @8d4c500)

- **Model builders price the full traversal.** They emit every layer (`self._num_layers`, not L/P), plus one `P2P` op scaled by `pp_size − 1` (`python/aisim/src/aisim_core/sdk/models/llama.py:228-230`; same in `moe.py:361-363` and `deepseek_v4.py:373-375`).
- **The P2P op** is priced `(tokens·hidden·2 B / inter_node_bw + p2p_latency)` (`crates/core/src/perfmodel/operators/communication.rs:476-497`). That is **one** BF16 tensor, versus vLLM's two.
  - The link figure comes from the system YAML, e.g. L40S `inter_node_bw: 50 GB/s` per GPU, "1:1 CX7 NDR 400Gb/s" (`aisim_core/systems/l40s.yaml:18`). That is about 20–80× what a g6e.{2,4,8}xlarge ENA/EFA link delivers.
- **Replay rejects PP** except on an SGLang disaggregated prefill worker. That worker retires passes at the per-stage rate (speedup × pp) (`crates/core/src/replay/engine.rs:540-566, 760-776`).
- **So:** no vLLM PP replay, no decode PP consistency target, and the P2P term is wrong for AWS links.

### 3.2 Composition (chosen)

- **Step 1: traversal time T(b).** `AisimPricer` on a **pp = 1** spec of (model, GPU, TP = GPUs per instance, EP, precision) prices micro-batch b over all layers. That equals the pp = P spec minus its P2P op (§3.1), so nothing double-counts. The coverage probe currently skips such tuples on whole-model memory (Llama-70B L40S TP1: `compile.attempted = false`, `data/coverage/parts-aic/l40s.jsonl`), so it must apply the per-stage rule of §4.
- **Step 2: stage time** τ(b) = T(b)/P. Equal stage times omit the uneven layer split and last-stage `lm_head`. For the head alone the peak-throughput bias is bounded by (P−1)·T_lm/T (≈ 4% for Llama-70B at P = 4).
- **Step 3: hop** x(b) = λ_hop + `pp_tensors` · n_tok(b) · hidden · 2 B / r_link. n_tok is the micro-batch's scheduled tokens. `pp_tensors` = 2 is set per model TOML (DeepSeek-V4: U). λ_hop is swept over {ENA 100, EFA 30, EFA-GDR 15} µs [U].
- **Step 4: link** r_link = min(current NIC capacity from the driver's burst schedule, `single_flow_gbps[class]` × streams × tp). The × tp is there because each TP rank sends its slice. `class` is `ip_placement_group` on ENA, or EFA where the catalog has it.
- **Step 5: round.** Starting from visible arrivals at the round boundary, greedily fill up to Q batches in sequence using §2.2. Start each batch with a fresh cap `B = max_num_batched_tokens`. Clip eligible prefill work to its configured chunk limit and the remaining B before allocating KV. Advance a provisional scheduled frontier after each batch. Exclude already assigned positions and decodes awaiting sampled tokens. Later known positions of a partial prompt remain eligible. Keep whole-sequence admission, prefix caching, one KV budget and one `max_num_seqs` count. Unscheduled work carries over. Price each non-empty batch separately. Approximate the round period by the larger of the load at a sending stage (including the send fence) and the longest individual traversal. Set x = 0 for P = 1.

```
R = max( Σ_i (τ_i + x_i),  max_i ( P·τ_i + (P−1)·x_i ) )
```

- **Checks.** One non-empty batch takes one traversal. At depth P, uniform batches give `P·(τ + x)` with the send fence. This tends to `P·τ` in the compute-only limit and `P·x` in the link-only limit. This steady-state approximation can miss fill, drain and bubbles in a finite or uneven wave. Round work commits in batch order at one timestamp. A decode served every round has TPOT = R. A kill rolls back uncommitted work and KV reservations.

### 3.3 Why a round, not virtual engines or a stage pipeline

| Model | KV / scheduler | TPOT | Throughput | Cost | Verdict |
|---|---|---|---|---|---|
| arch A (bracket) | shared | wrong by P× in run 2 | bracketed | 0.5 d | Superseded |
| **M1: P IL workers as V0 virtual engines** | **KV/P each**, static routing | right | right for uniform micro-batches | ~1 d | Pessimistic exactly where small instances are KV-thin (§4), so it would bias F-results against PP. Rejected. |
| **A′: micro-batch round (this doc)** | shared, single scheduler | round-granular | uniform steady-state period, heuristic otherwise | ~3–4 d | Candidate, gated by §8.3 |
| B: stage-event pipeline (arch) | shared, single scheduler | per completed batch | stage and hop events | 3–5 d more | §8.3 failure path |

**Labeled A′ biases:**

1. **TTFT.** Boundary admission and commit can add about (P−1)·τ/2 of mean admission delay at uniform load, plus bias from grouping completions and approximating fill/drain. Include long-prompt TTFT in §8.3.
2. **Micro-batch membership.** All batches in a round see arrivals at one boundary. The stage-event reference forms batches as FIFO slots open, with real arrival times and prior batch results. This can materially change batch mix and decode service.
3. **Activations are not flows** (§5.3).

## 4. Memory

- **Per stage s** (layers L_s per §2.4):
  - W_s = Σ_{l∈s} w_l, + embedding on stage 0, + `lm_head`/norm on the last stage. Tied embeddings count on both.
  - Per GPU, the requirement is W_s/TP + workspace + one maximal unit's KV share ≤ HBM × `gpu_memory_utilization`.
  - EP inside a stage splits that stage's experts.
- **KV blocks** = min_s ⌊(HBM·util − W_s/TP − workspace) / (L_s · kv_bytes_per_layer_per_block / TP)⌋ (§2.3). PP pools set `kv_cache_capacity` explicitly. The PP1 path uses [`aggregate_memory_capacity`](../../src/config/topology.rs#L75).

**Worked numbers.**

- Assumptions:
  - L40S at 44 GiB × 0.9 = 42.5 GB;
  - workspace 2 GB [U, swept];
  - Llama-70B: 80 layers, 0.856 GB per layer FP8 / 1.71 GB BF16, BF16 embedding and lm_head of 2.1 GB each, 4 KB/token/layer BF16 KV;
  - prices are on-demand, `providers/aws.toml`.

| Shape | Max per-GPU weights | KV tokens (tightest stage) | $/h |
|---|---|---|---|
| FP8 PP2 × g6e.2xl (TP1) | 36.3 GB | ≈ 26 k (52 k with FP8 KV) | 4.48 |
| FP8 PP3 × g6e.2xl (27/27/26 layers) | 25.2 GB | ≈ 138 k | 6.73 |
| BF16 PP4 × g6e.2xl | 36.3 GB | ≈ 52 k | 8.97 |
| BF16 TP4 × PP2 on 2× g6e.12xl | 17.6 GB | ≈ 570 k | 20.99 |
| vs. BF16 TP8 on 1× g6e.48xl | 17.6 GB | ≈ 570 k | 30.13 |

- **Qwen3-235B-FP8** (≈ 235 GB): TP4 × PP2 on 2× g6e.12xl leaves about 29 GB per GPU of weights, for $20.99 vs. $30.13 for g6e.48xl.
- **DeepSeek-V4-Flash** (FP4 experts, ≈ 146 GB from the catalog's resident parameters [approx]) fits PP2 × g7e.2xl (1× 96 GB, $6.73 for both). The single-instance alternative is g7e.12xl TP2 at $8.29.
  - Its RTX PRO 6000 coverage tuples are currently `usable = false`, so it cannot run until coverage is fixed.

**Takeaway:** PP opens shapes that are **cheaper per GPU-hour** but **KV-thin at minimal P**. The tightest stage sets the shared KV capacity. Additional feasible stages can change both KV headroom and network cost (§7).

## 5. Network

### 5.1 Transport and link figures (catalog)

| Type | NIC | EFA | Notes |
|---|---|---|---|
| g6e.{2}xl | 20 Gb/s burst, then 5 Gb/s baseline after 300 s (`providers/aws.toml:116-124`) | no | ENA, NCCL socket transport |
| g6e.4xl | 20 sustained | no | |
| g6e.8xl / 16xl | 25 / 35 | EFA, no GPUDirect (`aws.toml:101`) | |
| g6e.12xl | 100 | EFA, no GPUDirect | |
| g7e.2/4xl | 50 | no | |
| g7e.8xl | 100 | EFA | |
| g7e.12/24/48xl | 400 / 800 / 1600 | EFA with GPUDirect RDMA | research C2, [AWS EFA](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/efa.html) |
| p5 | 3200 (IP 800) | EFA GDR | `aws.toml:59-69` |

- **Single-flow limits:** 5 Gb/s, or 10 Gb/s inside a **cluster placement group** (`aws.toml:40-43`). NCCL opens several sockets (`streams`, swept). EFA rates without GDR are UNKNOWN and default to the NIC total [U].

### 5.2 Magnitudes (Llama-70B, 32 KB per token per hop)

| Pass | Bytes per hop | g6e.2xl burst (2.5 GB/s) | g6e.2xl baseline (0.625 GB/s) | τ_stage (FP8 PP2) |
|---|---|---|---|---|
| Decode micro-batch of 128 | 4 MB | 1.6 ms | 6.7 ms | ≈ 52 ms (36 GB / 691 GB/s) |
| Prefill chunk of 2048 | 64 MB | 26 ms | 107 ms | ≈ 0.3–0.4 s |

- **Hops are a 3–30% tax per boundary.** Whether the NIC runs at burst or baseline decides which end applies.
- At 2.3 k tok/s × 32 KB, one activation boundary averages about 0.6 Gb/s. For g6e.2xl, the existing schedule drops to 5 Gb/s after five minutes. The real credit balance also depends on other traffic on the same NIC.
- Default to the existing burst-to-baseline schedule. Sweep sustained burst as an optimistic PP hop-rate sensitivity and record per-NIC activation bytes to audit it (§9).

### 5.3 Contention

- Price activations inline at pass start. For each adjacent pair, use the source egress and destination ingress on the selected protocol, the total NIC caps and the §3.2 flow limit. Use the slowest boundary for the round's single link rate. Use the configured capacities for the initial inline model. Keep residual-rate pricing open (§9).
- Activations are priced inline and reserve no allocator bandwidth. Label the unmodeled shared-NIC contention with concurrent handoffs and SpotServe donor copies, which can make both traffic classes optimistic. A group issues no rounds while its own members load for restart or reconfiguration.

### 5.4 Placement

- All members of a replica are in **one AZ and one cluster placement group**, drawn from the same capacity pool (type, AZ).
- EFA cannot cross AZs, and no system splits a replica across AZs (research C1).
- Placement-group insufficient-capacity errors are not modeled [U]. The member replacement is placed in the same group.

## 6. IL and driver implementation

### 6.1 Layout, physical nodes and round execution

- Resolve an ordered stage layout in `RolePlan` / `RoleSpec` (`spotlab/src/driver/build/fleet.rs`, `driver/mod.rs`). Stage index is the position in a complete `ReplicaView.members`. Keep `ReplicaMember { instance, gpu_slots }` in `spotlab-core/src/types.rs`. The resolved layout includes contiguous layer ranges, stage weight bytes, per-layer KV sizing and the tightest-stage block count (§4). Use the same inputs in planner and Rust and reject a mismatch at build time.
- Extend `Topology::aggregated`, `Topology::from_disagg_per_pool` and `Topology::build_pool` (`src/simulation/engine.rs`) with an explicit PP construction path. Keep `ParallelConfig` and `ClusterSpec::graph_workers` on the stage-local TP/EP semantics. A PP replica has one IL worker, scheduler and KV owner. Set logical `SchedulerConfig.kv_cache_capacity` to the tightest-stage block count times the logical full-model bytes per block. Get the latter from `KVCacheManager::content_curve(model, block_size)(block_size)` for plain attention. Model-specific layouts must also reserve each stage's window and per-sequence state where applicable. Keep compute bandwidth stage-local and report total GPUs (`tp × P`) through `Engine::worker_gpus`.
- Extend `MemoryGraph::build`, `push_worker` and `next_node` (`src/kv_cache/graph.rs`) to allocate and remember the ordered physical nodes of each PP worker. The graph holds one NIC per instance and keeps `node_of` as the first-member compatibility accessor. Each PP warm replica consumes P distinct node IDs, and the following pool starts after its last node. `Driver::setup_fleet` maps the existing `warm_slots` order within each role, market and placement group onto those ordered nodes. Reject incomplete groups.
- Record every PP node's owning pool and live/dead state independently of graph workers. Extend `Engine::reserve_node` and `Placement` / `Engine::add_worker_at` with ordered member-node placement and validate pool, liveness, uniqueness and GPU slots before attaching the worker. A booting member gets its NIC through `Driver::start_running` even with zero workers. A warm survivor remains live and attachable after `MemoryGraph::retire_worker`. End the node in `Driver::end_instance` after canceling incident transfers and retiring its execution. Check node liveness in the graph's `nic_leg` and in cached route callers, so both submission and estimation reject dead nodes. Keep their IDs and accounting edges append-only. Fence stale `Ext::NicCap` updates on death. PP starts with HBM-only KV. Legacy node stores and packed placements keep their current path.
- Keep one `worker_busy` pass per replica. In `Engine::run_iteration_in` and `Scheduler::schedule_step`, form the ordered batches of §3.2 before pricing. Hold a provisional frontier and KV reservations across batches, and retain each chunk's sequence offset for `Engine::price_step`, `ComputeEngine::step_cost_ranked` and `RankBatch::per_rank`. A per-worker `PpPricer` calls `AisimPricer::price_ms` on each batch and composes R. Snapshot ordered NIC capacities before pricing and release the graph lock before calling the predictor. Use the same composition in `Engine::prefill_estimate_s` and `decode_step_estimate_s`. Keep the PP1 pricer call and event ordering. Install resolved layout, KV capacity and pricer overrides per worker at warm construction and reattachment. A configured PP role retains PP membership even if a role-wide reconfiguration selects P = 1.

### 6.2 Membership, readiness and joins

#### Rust interface

Add these types and default trait methods in `spotlab-core/src/{types,traits}.rs`. `LayoutId` references a prevalidated role layout and `RoleEpoch` is the driver's version for membership transactions covering a role. The defaults preserve `RecCtx`, the hybrid policy test double and legacy policies.

```rust
struct ExecutionKey { replica: ReplicaId, generation: u64 }
enum SlotOccupancy { Vacant, PendingLaunch(InstanceId), Attached(ReplicaMember) }
enum SlotTarget { Vacant, Launch(LaunchRequest), KeepReservation(InstanceId), Use(InstanceId) }
enum ReplicaTarget { Existing(ExecutionKey), New }
enum PlanScope { Single, RoleWide { expected: RoleEpoch, retire: Vec<ExecutionKey> } }
enum Cutover { WhenStopped, AtRoundBoundary }
struct ReplicaPlan { target: ReplicaTarget, layout: LayoutId, slots: Vec<SlotTarget> }
struct PpPlan { role: Role, scope: PlanScope, cutover: Cutover, replicas: Vec<ReplicaPlan> }
struct PpStandbyAssignment { execution: ExecutionKey, slot: usize, instance: InstanceId }
struct ReplicaLoss {
    execution: ExecutionKey,
    lost: Vec<InstanceId>,
    head_lost: bool,
    failed: Vec<RequestId>,
    detect_at: Time,
}

// Ctx additions
fn replica(&self, _id: ReplicaId) -> Option<ReplicaView> { None }
fn pp_role_replicas(&self, _role: Role) -> Vec<ReplicaView> { Vec::new() }
fn pp_role_epoch(&self, _role: Role) -> Option<RoleEpoch> { None }
fn reconfigure_pp(&mut self, _plan: PpPlan) -> Result<(), PpActionError> {
    Err(PpActionError::Unsupported)
}
fn assign_pp_standby(&mut self, _assignment: PpStandbyAssignment) -> Result<(), PpActionError> {
    Err(PpActionError::Unsupported)
}

// RecoveryPolicy additions
fn supports_pp(&self, _role: Role) -> bool { false }
fn on_replica_loss(&mut self, _ctx: &mut dyn Ctx, _loss: &ReplicaLoss) {}
fn on_replica_drained(&mut self, _ctx: &mut dyn Ctx, _execution: ExecutionKey) {}
fn on_replica_ready(&mut self, _ctx: &mut dyn Ctx, _execution: ExecutionKey) {}
```

- `ReplicaView.slots: Vec<SlotOccupancy>` exposes ordered target slots independently of `members`, the last complete published placement. A boot-pending or booting instance is `PendingLaunch` until boot completes. Record the current role and target layout on the view. `DriverCtx` queues `Action::ReconfigurePp(PpPlan)` and `Action::AssignPpStandby(PpStandbyAssignment)`. `Driver::apply` validates role/epoch, generations, layout/width, market/zone, liveness, absence of notice and exclusive slot ownership before changing reservations. A stale action makes no changes. An invalid plan reports a policy error. Revalidate at cutover and join.
- A single plan can repair one group or create a fresh `ReplicaId` with `New` and P ordered `Launch` targets. Route launches through the same per-instance availability, pending and boot machinery as `Ctx::launch`. An unavailable offer leaves its target vacant under one retry key. An accepted launch reserves exactly one slot and gets a NIC at start. A new or repaired group publishes one worker after all P slots complete readiness. A role-wide plan enumerates every current group as retained, replaced or retired, can allocate new groups, and can atomically move instances between groups at cutover. Provision additions while old executions serve. At cutover fence old generations and stage the replacements, then publish only the new role layout. A physical loss or a conflicting membership change forces revalidation against the role epoch and affected execution keys.
- Keep separate reverse indexes for live attachments and planned assignments, and append-only snapshots of `(ExecutionKey, worker, layout, ordered members)`. `Ctx::replicas(inst)` includes the current and last orphaned placements. `worker_replica` resolves historical reports to the original snapshot, and `Inst.il_workers` records every attachment. If `[A, B, C]` becomes `[B]` and C is subsequently lost, the old worker retains A as its representative and C has no new live attachment.
- Add `Replica::invalidate(&mut self) -> ExecutionKey`, which returns the old key, unconditionally increments the generation and sets `Orphaned`. Keep `orphan()` for the PP1 path. Use invalidation for loss, drain retirement, or superseding any in-progress or serving generation, including a valid plan on an orphaned replica. Coalesce same-time losses for the same affected generation before bumping it. Cancel that generation's loads and join, release stale reservations and return live booted members to idle/unassigned or standby. Keep discovered valid residency separately from role assignment. Rebind still-valid retained reservations to the new generation with a fresh barrier.
- For PP, `drain(inst)` drains the member's attached execution once, stops admission and uses the earliest member deadline. `kill_workers(inst)` retires or cancels that entire execution and rolls back its uncommitted work, leaving physical instances alive and avoiding a one-member `WorkersKilled` transition. An explicit policy retirement uses the same fencing and failure path without a fabricated physical victim. `terminate(inst)` ends only that physical instance as a user termination, with user billing/refund rules, and invalidates its attached or planned execution. Reject legacy `promote_standby` on PP roles. `assign_pp_standby` reserves an alive, unnoticed, booted standby for a vacant slot, loads its stage, and consumes its standby flag only on accepted join. A canceled assignment releases the reservation and restores standby state if still eligible. Reject `weights_resident` standbys on PP roles at config validation and at runtime launch.
- Validate the resolved policy's `supports_pp(role)` before building a PP role. Keep physical `on_notice`/`on_kill` for PP telemetry and notice handling. They cannot launch a PP replacement, promote or refill a PP slot outside the typed actions. In `process_external` step 5 dispatch one `on_replica_loss` per affected execution after physical kill and failure bookkeeping, before notice callbacks. It carries sorted same-time physical victims and affected request IDs, including when the lost instance is a pending replacement or a required donor. Deduplicate replay by logical request. Fence a noticed startup in step 2 before readiness in step 4, and notify the PP policy to replan its vacant slots. §6.4 specifies when recovery work may start.

#### Readiness and join

- `Serving` starts on the accepted IL `WorkerEvent::Joined` and includes drain. `Reconfiguring` covers the active load/init/join plan. `Orphaned` retains the last placement while awaiting a viable plan. Later losses update slot occupancy and survivor inventory even if no worker remains. Keep physical notice, kill, and refund accounting per instance.
- Add a readiness barrier to `Replica` keyed by `(ReplicaId, generation)` with one required bit per member slot. Extend `LoadReadiness` and `ActiveLoad` plus the PP stage events scheduled by `schedule_stage` / consumed by `process_stages` and `run_stage` to carry the execution key, member slot and physical `Inst.gen`. Member `InitDone` sets its bit idempotently if the expected instance still occupies that slot, is alive and has received no notice. Invalidation clears the barrier, cancels the generation's loads and pending join across all members, and retires any starting worker. Late load, init and worker reports can close accounting for the old execution only. `on_flow_done` verifies both generations and the active plan's flow ID before scheduling another stage. At a same-time external kill and member init, the removal wins under the existing external event order.
- Once all required bits are set, attach the new worker and schedule one `Engine::join_worker_at`. Keep the pending join on its execution. In `Driver::absorb_outcome`, clear that entry on `Joined` or `Removed` and promote only a matching current generation. Detach using the old member list and retire any starting worker on invalidation. A kill at the scheduled join timestamp fences the join before activation. `pool_active` / `gate_open` consult actual active IL workers and flush buffered work on accepted join, then dispatch `on_replica_ready`. Update all participating timelines together. Keep physical PP1 `on_ready` ordering.

### 6.3 Member loads and transfer routes

- In `driver/build/network.rs`, keep `WeightLoad::single_member_plan` as the PP1 adapter. Add PP plan construction from the assigned stage and the policy's residency plan. `Driver::start_load` / `execute_load_plan` build one `LoadPlan` per member, with ordered `LoadStage` entries carrying bytes, source, cap and destination `Endpoint::Node(Inst.node)`. The default external plan fetches the stage's resident weight bytes through the existing streaming loader, recalculating per-client, streams and host/per-GPU deserialize limits for that stage. Keep the shared external store edge and preserve PP1 flow IDs and order. A reused stage can have zero fetches and still owes init. A peer copy debits both members' NICs and the core if configured. Enforce the destination's aggregate load/deserialize cap across concurrent legs. Invalidation uses `cancel_load` across the affected execution, including any plans that depend on a dead source. Record partial bytes once.
- Build a common layer-to-member transfer plan for PP. Intersect source and destination ownership ranges and sum the KV bytes of those layers per node pair. For P/D, subtract only the content blocks already resident at the destination, as in `Engine::start_handoff`. For migration, include the full sequence content and any supported layer-owned metadata. Compute integer bytes from tensor ownership and assert that the legs sum to the existing logical transfer size for supported formats. Start with plain attention KV and matching TP, block size and dtype across a transfer. Add hybrid/window/state formats and heterogeneous TP only with a validated connector and byte mapping.
- Extend `MemoryGraph::{handoff_path,migration_path,submit_handoff,submit_migration,estimate_handoff,estimate_migration,project_migration_queue}` for PP plans. Each pair uses its source NIC egress, the configured protocol sub-caps, the core and the destination NIC ingress. Submit the legs together to the existing allocator with their class, deadline and per-pair cap. A PP-to-PP migration with matching stages uses P corresponding pairs. A PP prefill to PP1 decode uses P sources sharing one ingress. Use the same leg set and shared-edge contention for estimates and queued projections, with completion at the last leg. Order legs by source and destination slot and give them stable child IDs of the logical transfer. A zero-byte transfer completes without NIC work. Keep single-leg PP1 routes and IDs. Reject NIC-off for enabled PP transfers.
- In IL extend `start_handoff` / `end_handoff_flow` and `src/simulation/engine/migration.rs` (`project_migration`, `start_phase1`, `freeze_migration`, `migration_flows_done`, `abort_migration`). Keep one logical request transfer, source pin and destination reservation. Finish or deliver once after every required leg, and cancel the remaining legs on a member loss or abort. Preserve existing failure and rollback semantics and report actual moved bytes per leg and one logical outcome. Use explicit transfer intent in PP via `Ctx::handoff_estimate_s` and `Ctx::migration_after_projection` in `DriverCtx`. Keep the legacy worker-to-worker inference in `flow_estimate_s` for PP1. Resolve a PP instance endpoint to its live node even before any worker joins.
- Enable PP P/D first for **vLLM NIXL** with PP on prefill and PP1 on decode. Use matching TP, plain KV and a workload that fits both roles, including the PP1 decoder. The multi-member destination path initially serves §6.5 context migration. Enable other PP decode migration combinations when supported by a named engine and connector. [vLLM 0.32 NIXL compatibility](https://docs.vllm.ai/en/v0.32.0/features/nixl_connector_compatibility/#pipeline-parallelism), [SpotServe §§3.3–4](https://arxiv.org/html/2311.15566v1#S3).

### 6.4 vLLM 0.32-class baseline — restart the whole replica

Use `vllm_restart` for the baseline. vLLM detects executor failure and shuts down (§2.6). Replacement, checkpoint selection and engine recreation are SpotLab's external-controller model.

1. On notice, drain once per execution and reroute queued work as in arch §8.4. `replace_at = "notice"` can reserve and boot ahead of time. For `"kill"`, begin repair at observed loss or graceful drain completion, whichever triggers repair first. PP drain completion comes from the matching graceful IL removal and calls `on_replica_drained` once independently of `wants_drained`. Retire the execution and discard its KV. Forced loss supersedes a queued drain callback. A replay-at-notice configuration can retire the worker immediately and start repair, with physical settlement still due at the deadline.
2. Stop serving and roll back uncommitted work at physical loss. Keep committed tokens for replay and discard the old worker's KV, including prefixes. Model `pp_detect_s` separately from restart init. With an unexpected loss, release replay and start loss-triggered repair at `detect_at`; keep provider loss, traffic cancellation and billing at the physical event time. Tag worker loss separately from Ray head loss. The baseline places the head on a surviving external coordinator. For a modeled colocated head, fence all executions it controls and wait for head reprovisioning and control-plane readiness before coordinated init. Keep that scenario labeled and require a separate head recovery input. Retain only survivors from this replica in the baseline.
3. Fill vacancies in the same role, market and placement group. **A noticed member counts as missing for repair** even while serving the drain. Reserve a replacement target immediately when policy timing allows and vacate the old assignment at cutover without terminating the physical VM. For `[A,B]` with B already noticed and A then lost, reserve replacements for both and proceed once both boot. B remains billable and eligible for its provider refund until its own kill; that kill cannot invalidate the new group.
4. After cutover and boot, load every stage of the new engine. Compare two labeled variants on identical eviction inputs. `local_survivors` reads a confirmed stage checkpoint or page cache from surviving members at a configured local rate, with host/GPU deserialize cost and remote fallback for unverified residency. `remote_all` streams all stages from the remote source. New members use the remote loader unless they have a confirmed local checkpoint. Neither baseline variant assumes GPU-resident survivor weights. An assigned booted standby follows the same stage load and init path.
5. Every member reports deserialization complete via the generation's load barrier. After the last member, schedule one coordinated init of `pp_restart_s` (rendezvous, graph capture and engine setup). The resulting member `InitDone` reports feed the join barrier. PP bypasses legacy `LoadDone → lc.init_s`; pending, boot and deserialize are charged separately. Use this stage breakdown across recovery variants. A warm preloaded fixture can model initial capacity as already ready. Defer PP OPF until it can distinguish missing slots from serving-replica deficits.

### 6.5 Recovery extensions for owner decision

**Same-P survivor-weight reuse.** Proposed first recovery extension in package 5, after the baseline MVP. Keep live stages in their original slots and reuse weights demonstrably resident under the recovery engine, then load missing stages and run coordinated init. This is a subset of survivor reuse with fixed parallelism and no cross-replica regrouping. A restart on this path replays committed tokens with fresh KV. Label the policy separately from vLLM restart and SpotServe.

**Role-wide SpotServe policy.** The paper selects one fleet configuration `(D,P,M,B)` and maps available devices to positions by Kuhn–Munkres, maximizing retained weight and KV bytes. Model this as one transaction per role, with uniform `(D,P)`, fixed stage-local TP `M`, and the configured vLLM batch policy. Choose among prevalidated layouts fitting the available fleet and original admission/context requirements. Match across old replica boundaries, enforcing whole replicas per zone, market and placement group. For multi-GPU instances match whole stage slots by summing reuse over their fixed TP ranks. Break ties by instance ID. Account for peer weight and KV transfers, checkpoint reload, staging capacity and idle billed instances. Use §3 for inference timing and label the restricted search and serialized migration/startup overlap. [SpotServe §§3–4](https://arxiv.org/html/2311.15566v1#S3), [SpotServe artifact](https://github.com/Hsword/SpotServe).

- Choose `(D,P)` using an offline service table and the recent arrival rate, following the paper's objective within the restricted search. Minimize predicted latency among configurations that can keep up, with cost then layout order breaking ties. If none can keep up, maximize throughput, with the same tie-breaks.
- On shrink or restore, provision additions while the old configuration can serve. Close role admission at cutover and freeze each old execution at its next completed round. Reserve target capacity, retain or stage transferable KV before releasing source buffers, and import each context after all its legs land. Honor the earliest relevant source departure. Gate role admission on all new groups being ready and all transfers resolved. On abrupt loss or deadline expiry, replay only contexts whose required KV could not be recovered. Use the same stateful cutover on planned restore, including when new assignments reuse the old GPUs. Keep buffers and reservations within memory limits, fence transfers by source and target execution, and replan on donor loss. The paper overlaps migration with inference and can start stages progressively. The simulator serializes cutover and labels that timing approximation.
- Reused weights skip the fetch for confirmed resident bytes. Charge remaining local handling, peer copies and checkpoint streams through per-member load plans. The last member's deserialization plus coordinated init and KV resolution gates the new role configuration. Use a separately recorded `spotserve_init_s`, initially the same elapsed budget as `pp_restart_s` for an apples-to-apples sensitivity, with a separately measured override. It represents SpotServe reconfiguration setup and does not add vLLM graph capture as another stage.

**Per-replica elastic P′** remains an owner option (§9). It would allow smaller replicas alongside full-size replicas in the same role. That is a SpotServe-inspired policy requiring an explicit mixed-parallelism exception.

### 6.6 PP outputs and attribution

- For each PP worker, keep historical execution and ordered members keyed by `worker`. Existing request `instance` and `prefill_instance` remain first-member placement fields for their respective worker snapshots. Resolve notices and losses against all members. For PP, `FailedInfo` carries the execution key and sorted causal physical instance IDs separately from the placement `instance`. Nonphysical retirements have an empty cause list. A request lost on B in `[A,B]` shows A as the placement representative and B as the physical cause. A provider event or transfer leg carries the actual affected instance and its physical event ID.
- Proposed schema for PP runs is `outputs.v2` with one extra `pp_replica_events.parquet` table at every level. Rows record time, role, replica ID, generation, transition, resulting replica state, P, nullable worker, ordered member IDs, causal instance IDs and associated event IDs. Emit planned, attached, joined, drained and invalidated transitions, including removal of an unjoined worker. Order by time and driver event sequence. `worker` on placement rows lets readers join request fields to historical members. Sum time in `Orphaned`, `Reconfiguring` and `Serving` by role, with serving time split by actual P, clipped to the observation window. A drain counts as serving until removal. Write totals to PP-only `summary.pp` and keep physical costs/refunds in the existing per-instance and transfer accounting.
- Package 2 owns the contract, `docs/schemas.md` §6.7, writers and schema/readers for the new table and summary, including validation, merge/backfill and `ledger` / `ff_rebill` handling. PP1 continues to emit v1 and existing bytes. Readers accept artifacts that predate PP and preserve historical attribution after reconfiguration. Package 6 checks planner-to-analysis integration against these readers.

### 6.7 Implementation order and acceptance

**Merge DAG:** `1 → 2 (vllm_restart) → 3 → §8.3 gate → 6 → 4 → 5`. Packages 1, 3 and 4 overlap in IL, 2 and 5 overlap in the driver, and 4 uses the planner to validate its first enabled matrix. In package 2, use the topology from 1 with injected fixed timing and explicit test KV capacity. Package 3 supplies production timing and capacity. Obtain adversarial review of §6.2 before package 2 and independent review of the integrated batch.

The MVP is aggregated PP with packages 1, 2 (`vllm_restart` only), 3 and 6. Guard PP plans and headline use on §8.3. Packages 4 and 5 follow in sequence and stay in the delivery plan. §9 records the proposed recovery ordering and the 3–5 day estimate if stage events are required.

| Package | File scope | Acceptance |
|---|---|---|
| 1. Node ownership and placement | `src/kv_cache/graph.rs`, `src/simulation/engine.rs` (`Topology::{aggregated,from_disagg_per_pool,build_pool}`, placement and node liveness) | Build warm PP2 plus a second pool with disjoint nodes. Attach after retirement on a live survivor, reject dead nodes and reject bad placement atomically. Expose the fixed-timing/explicit-KV fixture path needed by 2. |
| 2. Membership and baseline restart | `spotlab-core/src/{types,traits}.rs`, `spotlab/src/driver/{mod,instances,ctx,config,observe,record,outputs,tests}.rs`, `driver/build/{mod,fleet,network}.rs`, `spotlab/src/policy/`, `docs/schemas.md`, `tools/common/outputs_schema.py`, `tools/planner/outputs.py`, `analysis/{outputs,ledger,ff_rebill}.py` | Test simultaneous and non-first-member losses, noticed B followed by A's loss, graceful drain, standby assignment abort/reuse, availability retry, death during load/init, stale removal after reattach, and kill at the scheduled join timestamp with the worker still starting. Assert one failure set, correct attribution and bill/refunds, no duplicate launches, and no early join or open gate. Test creation from P launches and old/new output readers. |
| 3. Round timing and memory | `src/{compute,config,scheduler}/`, `src/simulation/engine.rs` (including per-worker KV/pricer overrides), `spotlab/src/{pricer,ff}.rs`, `driver/{config.rs,build/{mod,engine}.rs}` | Check uneven stages, tightest-stage capacity, max context, NIC cap changes, round rollback and §8.3. Exercise identical PP timing in run-config `failure_free` and eviction modes. Preserve flat `--mode ff` PP1 replay and give it a clear unsupported error for PP unless the replay path can use the same PP builder and validation. |
| 4. KV transport | `src/kv_cache/{graph,flows}.rs`, `src/simulation/{engine.rs,engine/migration.rs,migration_tests.rs}`, `spotlab/src/driver/{ctx,mod,config}.rs`, `driver/build/network.rs`, planner pair feasibility and run-config generation | Plan and run Llama-3.1-8B BF16 plain KV at 8k context, TP1 PP2 prefill on 2× g6e.2xlarge and TP1 PP1 decode on 1× g6e.2xlarge, with pinned L40S timing and NIXL. Both roles fit independently. The plannable matrix starts with models fitting the PP1 decoder. Use a matched PP2→PP2 synthetic fixture for migration. Check shared ingress, unequal bytes, prefix skip, both migration phases, estimates under contention and abort when a non-first leg fails. |
| 5. Recovery extensions | `spotlab/src/policy/`, `spotlab/src/driver/{mod,instances,ctx,observe,record,outputs,tests}.rs`, `driver/build/network.rs`, package 3's per-worker overrides, package 4's transport and planner policy validation | Under the proposed §9 order, test same-P resident reuse, missing-stage reload and init first. For role-wide SpotServe test cross-replica device mapping, one role layout at cutover, historical `[A,B,C] → [B]` attribution, late loss of released C, donor loss, staging limits, notice deadline and planned restore with KV landing. Include no feasible layout and recovery of contexts with missing KV. |
| 6. Planner and run integration | §7 Python files, `spotlab/src/driver/{config.rs,config/identity.rs,build/{fleet,manifest}.rs}`, `tools/tests/`, `spotlab/tests/` | Validate planner/Rust parity for high and uneven P, whole-group market counts/sizing and PP identity. Run a planned MVP candidate through the CLI and analysis readers with replacement-delay and outage measurements. |

Before package 1, capture a PP1 reference bundle for all 14 checked-in golden fixtures plus explicit notice/drain, standby promotion, availability-window and NIC burst-to-baseline paths. Include aggregated, P/D, migration and failure-free sizing. At each relevant merge run `spotlab/tests/golden.rs::golden_reproduces` and compare pre/post plan and run TOMLs, candidate/run IDs, deterministic output files and Parquet bytes at the same output levels. Apply only the documented volatile-field exclusions. This covers callers of `pool_event`, `reroute`, `kill_il_workers`, `absorb_outcome` and `pool_active`. Provider guarantee terms and the cleanup research reader's sizing-probe filter remain separate work.

## 7. Planner

- **Search.** Use `tools/planner/search3.py::enumerate_shapes` and the per-role `pp` axis (omitted means `[1]`). Require `multi_instance = "pp"` in `plan/common.py::load_spec` and `RunConfig::validate_engines` for PP shapes. Enumerate every feasible requested P through the layer count, including uneven splits and feasible P ≥ 12 for Qwen3-235B BF16 on 1-GPU instances. The experiment's requested axis and physical `max_instances` are the search bounds. For PP exact dominance include the ordered layer/weight/KV layout, stage-local TP/EP, intra-node fabric, NIC protocol and placement-group behavior, ingress/egress and single-flow caps, stream count, and burst rate and duration. Capture those resolved inputs in PP identity and retain only the predeclared static reduction rules. Keep the failure-free shape screen off by default and keep BF16 and FP8 separate.
- **Feasibility.** Extend `tools/planner/feasibility.py::{check_shape,check_role,check_pair}`, the coverage tools under `tools/coverage/` and `tools/aisim_probe/compile_spec.py`. Use §4 per-stage weights, workspace and KV, including the maximum full sequence. Require stage-local TP = GPUs per member for P > 1, valid TP heads and EP divisibility, payload width, a NIC and a supported engine/connector combination. Compile the matching AISim PP1 compute spec even when its whole-model memory check would fail. Keep PP layout feasibility distinct from PP1 artifact lookup, including worker type, precision and measured coverage. Report `measured_frac` and validate the same pins in Rust `RunConfig::validate` and `build_driver_with`. Resolve restart and re-shard layouts up front, with identical admission assumptions.
- **Counts.** Add a multi-member factory to `tools/planner/layout.py::RoleLayout` and extend `from_role` to dispatch to it for PP. Set `instances_per_replica = P` and `replicas_per_instance = 1`. Use `member_slots` to construct stage order. Keep `MarketCounts` in physical instances. Round the spot fraction on *replicas* with the current half-away rule, multiply the market counts by P and validate that each explicit active-market count forms whole groups. Standby counts are physical instances. Match Rust `build/fleet.rs::plan_roles` / `fleet_of_resolved` and retain the PP1 round-trip in `analysis/{ledger,ff_rebill}.py`.
- **Sizing and IDs.** Use `sizing.py::{sizing_units,representative,next_needed}` and `search3.py::pd_units` to size in complete allocation units. One added aggregated PP replica costs P instances. For the existing P/D replica ratio `a:b`, let `m = lcm(rpi_prefill, rpi_decode)`. Each increment adds `a × m` and `b × m` replicas and converts both through their role layouts. Apply headroom in those units and enforce `max_instances` on resulting physical counts. Use run-config `mode = "failure_free"` through the same driver as eviction runs. Extend `plan/{candidates,run_config}.py` and Rust `config/identity.rs` to record PP layout and timing, policy, detection and head recovery, reload/residency and init settings. Keep `replace_delay_s` / `refstats_key` on the physical slot exposure clock. A replacement becomes exposed when billable, so its slot-delay approximation includes elapsed time to launch, provisioning and pending. Record replica outage separately through load, init and join. Retain sizing commit and binary pins.

## 8. Validation

1. **Identity.** Use the PP1 reference bundle and comparisons in §6.7.
2. **Pricer decomposition:** for each kept tuple, T_spec(pp = P) − T_spec(pp = 1) equals AISim's P2P formula (§3.1) to 1e-9. This confirms the layer-count invariance that §3.2 relies on.
3. **Round model against stage events.** Drive an independent reference with the same request arrivals, caps, compute inputs and link rates. Simulate P FIFO compute stages and P−1 serial hops, with FIFO dispatch up to depth P and per-batch result retirement. A stage can start a batch after its input arrives and its previous outgoing send finishes. At each scheduling opportunity, implement §2.2's running-first greedy fill, hard cap and provisional prompt frontier. Skip already submitted token positions and decodes awaiting a result. A later unscheduled prompt chunk remains eligible. Commit sampled tokens only at result retirement. The reference forms batches at real queue/arrival times and prices per-resource events, with no round formula or preassigned batch mixes.

   - Cover staggered and bursty arrivals, closed-loop decode, mixed chunk sizes, and isolated prompts at 262k and above. For `P = 2`, cap 10, and three prompts with 6 tokens left each, assert no batch exceeds 10 and a partial chunk can carry over. Verify that equal-size chunks of one prompt coexist in flight while decode waits, and check the isolated-prompt `(n + P − 1)·τ` limit. Include a saturated link-bound case with `x > P·τ` and the link-only steady limit `P·x`, plus sparse fill/drain and a saturated compute-bound case.
   - Pre-register absolute relative-error gates against the reference of 10% at p50 and 25% at p95 for TTFT and per-request inter-token intervals, by applicable workload case, with a separate long-prompt TTFT stratum. Report throughput and batch occupancy alongside the gate. Repeat with queue depth `P + 1` in both models as a sensitivity, holding token-eligibility rules fixed and labeling it as depth-only.
   - Failure at depth P blocks PP configuration enablement, planner sizing and headline PP results. Keep PP1 results usable. Switch the timing package to Option B (§3.3, estimated 3–5 additional days) and rerun the gate before promoting any PP result. Package 4 and 5 designs remain in the delivery plan.
4. **Closed forms.** A closed-loop decode stream served every round has TPOT = R. The first round priced at or after `t_burst` uses the baseline rate for x.
5. **AISim consistency (approximate, labeled):** none exists for vLLM PP.
   - Compare PP prefill throughput against AISim's SGLang-PP-prefill replay (per-stage retirement) on the same tuple. The semantics differ (SGLang pipelines chunks of one prompt), so this is a loose check.
6. **Published sanity points** (ratio checks, ±25% pre-registered):

   | Source | Setup | Figures | Check |
   |---|---|---|---|
   | [Sarathi-Serve](https://arxiv.org/pdf/2403.02310) | Falcon-180B, TP4-PP2 vs. TP8 over 100 Gb/s Ethernet, A100 | TP8 decode median ≈ 2× TP4-PP2 | Direction |
   | Community (unreviewed, [LinkedIn](https://pl.linkedin.com/in/andrzej-echaust)) | A100, Qwen3-32B | PP2 ≈ 0.84× TP2 output throughput at concurrency 64 (659 vs. 781 tok/s) | Ratio |
   | [Red Hat MLPerf](https://www.redhat.com/en/blog/achieve-better-large-language-model-inference-fewer-gpus) | L40S, Llama-2-70B FP8 TP4 (non-PP) | 1,469–1,718 tok/s | Anchor for the L40S T(b) that PP inherits |

   - The first two need A100 coverage (AIC has `a100_sxm`). I found no published vLLM PP numbers on L40S [U].
   - **Recommendation:** one 1-hour measurement of Llama-70B FP8 PP2 on 2× g6e.4xl in a placement group would be worth more than all of these.

## 9. Open questions

| Owner decision | Proposed default |
|---|---|
| MVP and §8.3 failure path | Sequence 1, 2 (`vllm_restart`), 3, gate, then 6. If depth P fails, keep PP gated and spend the estimated 3–5 extra days on stage events and revalidation. Report PP1 results if PP validation is still pending at report cutoff. Packages 4 and 5 remain scheduled after the MVP. |
| Headline timing and runner | Pin vLLM 0.32 V1 sync at depth P and report the depth `P + 1` sensitivity. Keep equal stage compute with the labeled imbalance bias pending per-op evidence. |
| Hops and burst credits | Use the catalog burst-to-baseline schedule. Sweep hop latency as in §3 and show audited sustained burst as a sensitivity. Revisit the default with provider credit measurements. Before subtracting current flow occupancy, specify wake-up and repricing for saturated NICs so a frozen zero rate cannot strand a round. |
| Recovery scope and cost, owner decision pending | **(a)** Same-P restart with resident survivor weights is the proposed first package-5 deliverable. It avoids peer reshard and KV transport, still waits for missing stages, init and replay, and bills idle survivors until repair. **(b)** Role-wide global `(D,P)` reconfiguration is the proposed labeled SpotServe policy. It adds Kuhn–Munkres mapping, peer weight and KV migration on reconfigure, staging memory and coordinated role cutover. **(c)** Per-replica elastic P′ could keep more survivors serving sooner, with per-replica sizing, restore and transport cost. It is SpotServe-inspired and adds mixed parallelism within a role. |
| Mixed-P exception | Keep (c) disabled pending an explicit owner exception to `AGENTS.md`. |
| Output schema and attribution | Use PP-only `outputs.v2` with a replica event table and `summary.pp`. Keep first-member placement fields, record actual causal members separately, and update docs plus readers in package 2. |
| Failure detection and head loss | Start with `pp_detect_s = 0` as an immediate-detection lower bound. Show 5/60/300 s as uncalibrated sensitivities and measure loss-to-notification on the pinned executor. Use a surviving external Ray head for the baseline. Require a separately parameterized, labeled scenario for colocated head loss. |
| Reload and init defaults | Prefer local reload on survivors where checkpoint residency and rate are verified. Use remote fallback otherwise and report `remote_all` as a paired sensitivity. Start with `pp_restart_s = 60` after the final deserialize, with 30/120 s sensitivities. Record `spotserve_init_s` separately at the same initial budget and measure both init paths independently. |
| Mixed on-demand/spot members and coordinator | Start with same-market PP groups and a separate surviving on-demand coordinator for the baseline. Treat a mixed group with a colocated on-demand coordinator as an opt-in follow-up. Model its per-slot market, billing and correlated exposure before enabling it. |
| Cross-replica regrouping | Keep existing survivors in their original group for the baseline and (a). Enable regrouping only in (b) through the role-wide transaction, respecting market, zone and placement-group constraints. |
| Transport and policy combinations | Start with the plannable NIXL PP prefill to PP1 decode matrix in package 4. Use PP-to-PP KV transport for SpotServe reconfiguration. Use booted unassigned standbys, and defer PP OPF until replica-aware deficits are available. |
| Large-model coverage | Require model-specific stage byte accounting, intermediate tensor widths (including DeepSeek-V4 hyper-connections), and usable AISim coverage before enabling each tuple. Start validation with Llama-70B and keep intra-node PP, wide EP and CP combinations out of this release. |
