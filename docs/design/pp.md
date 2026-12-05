# Design: multi-instance replicas with pipeline parallelism (PP)

**Draft v4**, revised against both adversarial reviews. §3 adopts stage-event timing (arch.md §8.8, Option B). §6 specifies patch 9 and its driver integration. [First review](reviews/pp-v2-review1.md), [second review](reviews/pp-v3-review2.md).

## 1. Goal and scope

Serve models whose weights exceed one cheap instance (Llama-3.1-70B BF16/FP8, Qwen3-235B-A22B BF16/FP8, DeepSeek-V4-Flash) on **P instances per replica**. Each instance is one pipeline stage running TP = its GPU count.

- **Target shapes:** 1-GPU g6e/g7e.{2,4,8}xlarge, 4-GPU g6e.12xlarge, and 2× p5-class for the largest models.
- Every serving replica in a role uses the same parallelism and instance type. Stages own contiguous layer ranges as in vLLM.
- **Non-goals:** heterogeneous stages, per-layer placement, cross-AZ replicas (§5), intra-node PP, cross-node TP/EP, and PP combined with DP-attention, context parallelism or speculative decoding. §6.5 covers recovery extensions under the role-level constraint.

## 2. Reference semantics: vLLM 0.32 (V1 engine)

The task brief's "virtual engines" are **V0** semantics. V0 had one scheduler per virtual engine, and each scheduler took `num_gpu_blocks //= pipeline_parallel_size` ([v0.6.3 scheduler.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.6.3/vllm/core/scheduler.py)). V0 has since been removed. In 0.32 (V1):

1. **One scheduler and a bounded FIFO of batches.** `EngineCore.step_with_batch_queue` schedules while there is room, submits `execute_model(..., non_block=True)`, and consumes results in submission order. Sync scheduling with the V1 model runner gives depth `Q = P`. V2 with async scheduling gives `Q = P + 1`. §3.2 specifies the per-batch caps and §8.3 tests the depth change in isolation. [Engine core](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/engine/core.py#L642-L721), [queue and token bounds](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/config/vllm.py#L545-L565).
2. **Greedy fill and token eligibility.** The scheduler visits running requests, then eligible waiting requests in scheduler order, clipping chunks to the remaining batch budget and enforcing `max_num_seqs` globally. It advances `num_computed_tokens` on submission and computes new work from the gap to `num_tokens_with_spec + num_output_placeholders`. **An in-flight chunk does not exclude its whole request.** Known, unscheduled prompt positions can enter the next batch. Once that frontier is exhausted, the request has no more work until a result supplies a token. This excludes a request with a sync decode in flight. The executor dispatches each scheduler output to the ranks. Each stage receives the preceding stage's tensors and waits for its own previous send before the next forward pass. For an isolated prompt with n similar chunks and negligible hop time, the ideal pipeline takes about `(n + P − 1)·τ`, compared with `n·P·τ` under a one-chunk restriction. [Scheduler fill](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/core/sched/scheduler.py#L619-L725), [submission accounting](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/core/sched/scheduler.py#L1497-L1516), [executor dispatch](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/executor/multiproc_executor.py#L317-L336), [PP worker](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/worker/gpu_worker.py#L1195-L1245).
3. **One logical KV space, sized by the tightest rank:** "Change the num_blocks of each worker to the smallest among all workers" (`get_kv_cache_configs`, [kv_cache_utils.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/v1/core/kv_cache_utils.py)). Each stage stores only its own layers' KV.
4. **Layer split** ([`get_pp_indices`](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/distributed/utils.py)): ⌊L/P⌋ layers per stage, with the remainder going to stages −2, −3, … (never the last); `VLLM_PP_LAYER_PARTITION` overrides it. The embedding is on stage 0; the norm and `lm_head` are on the last stage ([llama.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/model_executor/models/llama.py)).
5. **Payload.** `IntermediateTensors{hidden_states, residual}` are **two** [tokens × hidden] BF16 tensors (llama.py). Each TP rank sends 1/tp of them over NCCL, and the receiver all-gathers over its TP group ([parallel_state.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/distributed/parallel_state.py) `send_tensor_dict`).
6. **Failure.** A detected rank loss shuts down the distributed executor. SpotLab models an external controller that repairs the allocation and recreates the engine with empty KV. Detection delay, head-node handling and reload source are controller assumptions (§6.4). [Ray executor worker monitor](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/executor/ray_executor_v2.py#L445-L485).

## 3. Timing

Use the **stage-event engine** for the MVP. A finite wave fills and drains the pipeline, so its batches retire at different times. For example, with four stages and four equal chunks, the batches retire at `4τ, 5τ, 6τ, 7τ`. Draft v3 committed the entire wave at `4τ`. Keeping stage state across scheduling opportunities captures both the finite-wave TTFT and arrivals between retirements.

### 3.1 What AISim offers (checked at third_party/aisim @8d4c500)

- **Model builders price the full traversal.** They emit every layer (`self._num_layers`, not L/P), plus one `P2P` op scaled by `pp_size − 1` (`python/aisim/src/aisim_core/sdk/models/llama.py:228-230`; same in `moe.py:361-363` and `deepseek_v4.py:373-375`).
- **The P2P op** is priced `(tokens·hidden·2 B / inter_node_bw + p2p_latency)` (`crates/core/src/perfmodel/operators/communication.rs:476-497`). That is **one** BF16 tensor, versus vLLM's two.
  - The link figure comes from the system YAML, e.g. L40S `inter_node_bw: 50 GB/s` per GPU, "1:1 CX7 NDR 400Gb/s" (`aisim_core/systems/l40s.yaml:18`). That is about 20–80× what a g6e.{2,4,8}xlarge ENA/EFA link delivers.
- **Replay rejects PP** except on an SGLang disaggregated prefill worker. That worker retires passes at the per-stage rate (speedup × pp) (`crates/core/src/replay/engine.rs:540-566, 760-776`).
- **So:** no vLLM PP replay, no decode PP consistency target, and the P2P term is wrong for AWS links.

### 3.2 Stage events and batch formation

- **Compute.** `AisimPricer` prices the full traversal `T(b)` of batch `b` on a `pp = 1` compute spec with the same model, GPU, stage-local TP/EP and precision. This is the PP spec's price minus AISim's P2P op (§3.1). Compile that timing tuple using §4 for physical feasibility even when the whole model would exceed one instance's HBM. Each stage takes `τ(b) = T(b)/P`. Label the equal-stage approximation, which omits layer imbalance and the last-stage `lm_head`. The head alone bounds the peak-throughput bias by `(P−1)·T_lm/T` (about 4% for Llama-70B at P = 4).
- **Hops.** At send start, price each adjacent boundary as `x(b) = λ_hop + pp_tensors × n_tok(b) × hidden × 2 B / r_link`. Use scheduled tokens for `n_tok` and the model TOML for `pp_tensors` (2 for Llama). Sweep `{ENA 100, EFA 30, EFA-GDR 15}` µs for `λ_hop` [U]. Limit `r_link` by the source egress, destination ingress and `single_flow_gbps[class] × streams × TP` in consistent units. The TP factor accounts for the rank slices. Use `ip_placement_group` on ENA and the EFA cap where available (§5.3). P = 1 has no hop.
- **Pipeline.** Keep one scheduler, one KV budget and at most Q submitted batches per PP replica. For each stage, process batches in FIFO order. A stage can begin after its input arrives and its preceding batch's outgoing send completes (preceding compute completion for the last stage). Schedule compute and send completion events carrying the execution key and batch sequence. Retire each batch in submission order at its last-stage completion, commit its results and reopen one FIFO slot. On arrivals and retirements, fill open slots from the work visible then. Leave a slot empty when no positions are eligible and retry on a relevant arrival, retirement or KV release. Fence events by generation on loss and roll back uncommitted work; preserve tokens already committed.
- **Budgets and eligibility.** Use sync V1, FCFS, chunked prefill, prefix caching and `admission = "full_sequence"`. Retain the per-GPU `vllm_default` tier for `max_num_batched_tokens` and `max_num_seqs`. Each batch starts with independent input and scheduling budgets, `max_num_batched_tokens` and `max_num_scheduled_tokens` (defaults to the input cap, with `1 ≤ scheduled ≤ input`). Each token consumes one from both. Count admitted requests once across the pipeline against `max_num_seqs` and leave `max_num_active_seqs` unset. Greedily visit running then waiting requests, enforcing both remaining budgets and context limits before allocation. Apply `long_prefill_token_threshold` only when positive and the running-plus-waiting count at batch formation exceeds one. Leave the adaptive threshold disabled. Advance a scheduled frontier on submission and a committed frontier on retirement. Unscheduled prompt positions can enter a later batch while earlier chunks fly. A sync decode waits for its sampled token. [Pinned scheduler](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/core/sched/scheduler.py#L559-L676), [budget defaults](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/core/sched/scheduler.py#L123-L138).
- **KV pressure.** Keep whole-sequence admission and charge resident and reserved blocks to the same logical capacity. Store batch entries by `(RequestId, attempt, start_offset, token_count)` with their KV reservations. An entry pins the blocks it reads or writes until retirement or fenced teardown. Publish reusable prefixes only for committed positions. Try to grow the running request first. On failure, reclaim unpinned cache blocks, then preempt from the FCFS running tail if its blocks can be freed and it has no entry in the batch being formed. Requeue a preempted request at the waiting head with committed output preserved for recompute. If the tail is pinned or already selected, stop growing the batch, submit any selected work, and retry when capacity can change. Skip waiting admissions in a batch that preempted or stalled on running KV growth. Cancellation defers freeing pinned blocks to the last referencing batch's retirement, unless execution teardown cancels all references. Label the conservative in-flight pinning rule and exercise it in §8.3.

## 4. Memory

- **Stage-local ranks.** With DP and CP disabled, pinned vLLM uses `EP = TP` on each stage when MoE EP is enabled. With EP disabled use `EP = 1` and the engine's tensor-parallel weight placement. Dense models use `EP = 1`. Apply the supported model's expert-placement constraints to each stage. [Pinned EP groups](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/distributed/parallel_state.py#L2127-L2160).
- **Plain attention.** Query heads must divide evenly over TP. For a layer with H KV heads, use `H / TP` heads per rank when `H ≥ TP` and `H % TP = 0`. When `H < TP` and `TP % H = 0`, store one head per rank with `TP / H` copies of each head. Reject other layouts. Derive rank-local KV bytes from those heads, block size, K/V dimensions and dtype. Count replicated K/V projection weights on each owning rank too. For MLA and hybrid/window/state formats use the model's pinned per-rank tensor ownership and per-sequence reservations. Require validated sizing for each format. [Pinned QKV layout](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/linear.py#L960-L982).
- **Capacity.** For each stage and rank, sum resident weights for its layers, including the embedding on stage 0 and `lm_head`/norm on the last stage. Count tied embeddings on both stages. Subtract those bytes and workspace from `HBM × gpu_memory_utilization`. For plain KV, divide the remainder by that rank's bytes per block across its layers and floor. Take the minimum block count across stages and ranks. For other supported formats apply their rank-local cache and state constraints before taking the tightest capacity. Reject layouts that cannot admit the maximum full sequence. PP uses this block count to set logical `kv_cache_capacity`. The legacy PP1 path uses [`aggregate_memory_capacity`](../../src/config/topology.rs#L75).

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

- Price each activation hop from the configured capacities effective at that hop's send start, including a burst change at that timestamp. Hold the rate for the send. Keep residual-rate pricing open (§9).
- Activation hops reserve no allocator bandwidth. Label the unmodeled shared-NIC contention with concurrent handoffs and SpotServe donor copies, which can make both traffic classes optimistic. Starting or staged groups issue no inference work.

### 5.4 Placement

- All members of a replica are in **one AZ and one cluster placement group**, drawn from the same capacity pool (type, AZ).
- EFA cannot cross AZs, and no system splits a replica across AZs (research C1).
- Placement-group insufficient-capacity errors are not modeled [U]. The member replacement is placed in the same group.

## 6. IL and driver implementation

### 6.1 Layout, physical nodes and stage execution

Select PP membership, joins and failure/replay handling by configured role (`multi_instance = "pp"`), even if an active PP layout has P = 1. Legacy roles keep the existing paths, including in a mixed P/D run. §6.6 selects the run output version from the configured roles.

- Resolve an ordered stage layout in `RolePlan` / `RoleSpec` (`spotlab/src/driver/build/fleet.rs`, `driver/mod.rs`). Stage index is the position in a complete `ReplicaView.members`. Keep `ReplicaMember { instance, gpu_slots }` in `spotlab-core/src/types.rs`. The resolved layout includes contiguous layer ranges, per-rank weight and KV bytes, and the tightest block count (§4). Use the same inputs and rank-layout rules in planner and Rust and reject a mismatch at build time.
- Extend `Topology::aggregated`, `Topology::from_disagg_per_pool` and `Topology::build_pool` (`src/simulation/engine.rs`) with an explicit PP construction path. Keep `ParallelConfig` and `ClusterSpec::graph_workers` on the stage-local TP/EP semantics. A PP replica has one IL worker, scheduler and KV owner. Set logical `SchedulerConfig.kv_cache_capacity` to the tightest-stage block count times the logical full-model bytes per block. Get the latter from `KVCacheManager::content_curve(model, block_size)(block_size)` for plain attention. Model-specific layouts must also reserve each stage's window and per-sequence state where applicable. Keep compute bandwidth stage-local and report total GPUs (`tp × P`) through `Engine::worker_gpus`.
- Extend `MemoryGraph::build`, `push_worker` and `next_node` (`src/kv_cache/graph.rs`) to allocate and remember the ordered physical nodes of each PP worker. The graph holds one NIC per instance and keeps `node_of` as the first-member compatibility accessor. Each PP warm replica consumes P distinct node IDs, and the following pool starts after its last node. `Driver::setup_fleet` maps the existing `warm_slots` order within each role, market and placement group onto those ordered nodes. Reject incomplete groups.
- Record every PP node's owning pool and live/dead state independently of graph workers. Extend `Engine::reserve_node` and `Placement` / `Engine::add_worker_at` with ordered member-node placement and validate pool, liveness, uniqueness and GPU slots before attaching the worker. A booting member gets its NIC through `Driver::start_running` even with zero workers. A warm survivor remains live and attachable after `MemoryGraph::retire_worker`. End the node in `Driver::end_instance` after canceling incident transfers and retiring its execution. Check node liveness in the graph's `nic_leg` and in cached route callers, so both submission and estimation reject dead nodes. Keep their IDs and accounting edges append-only. Fence stale `Ext::NicCap` updates on death. PP starts with HBM-only KV. Legacy node stores and packed placements keep their current path.
- Add a PP execution path in `Engine::run_iteration_in` and the scheduler with §3.2's bounded FIFO, stage/send events and stable request records. Legacy `schedule_step` entries index `running` and are valid only within one pass. Reuse its admission and KV logic where compatible with PP pinning. Use saved offsets for `Engine::price_step`, `ComputeEngine::step_cost_ranked` and `RankBatch::per_rank`. `PpPricer` prices each batch once. Release the graph lock before calling the predictor. Use the same stage and hop timing in `Engine::prefill_estimate_s` and `decode_step_estimate_s`, starting from the current stage and FIFO occupancy. Install resolved layout, KV capacity and pricer overrides per worker at warm construction and reattachment. Keep the legacy PP1 pricer call and event ordering.

### 6.2 Membership, readiness and joins

#### Rust interface

Define and export the following PP types and trait additions from `spotlab-core`. IDs below are distinct `u64` newtypes. `LayoutId` identifies a prevalidated role layout. `RoleEpoch` versions role membership and layout changes. The driver allocates monotonically increasing action and transaction IDs. The defaults preserve legacy policies and `Ctx` test doubles.

```rust
struct LayoutId(u64);
struct RoleEpoch(u64);
struct PpActionId(u64);
struct PpRoleTxnId(u64);
struct ExecutionKey { replica: ReplicaId, generation: u64 }
enum SlotOccupancy { Vacant, PendingLaunch(InstanceId), Attached(ReplicaMember) }
enum SlotTarget { Vacant, Launch(LaunchRequest), KeepReservation(InstanceId), Use(InstanceId) }
enum ReplicaTarget { Existing(ExecutionKey), New }
enum PlanScope { Single, RoleWide { expected: RoleEpoch, retire: Vec<ExecutionKey> } }
enum Cutover { WhenStopped, AtBatchBoundary }
struct ReplicaPlan { target: ReplicaTarget, layout: LayoutId, slots: Vec<SlotTarget> }
struct PpPlan { role: Role, scope: PlanScope, cutover: Cutover, replicas: Vec<ReplicaPlan> }
struct PpStandbyAssignment { execution: ExecutionKey, slot: usize, instance: InstanceId }
enum PpActionError { Unsupported, InvalidPlan, StaleGeneration, StaleRoleEpoch, Conflict }
enum PpActionOutcome {
    Applied { keys: Vec<ExecutionKey>, transaction: Option<PpRoleTxnId> },
    Rejected(PpActionError),
}
enum PpPhysicalLossKind { ProviderKill, UserTerminate }
struct PpPhysicalLoss { instance: InstanceId, event: Option<EventId>, kind: PpPhysicalLossKind }
enum PpRetirement { StartupNotice, PolicyKillWorkers, ReplayAtNotice, Reconfigure }
enum PpFailureCause {
    PhysicalLoss { victims: Vec<PpPhysicalLoss>, head_lost: bool },
    Retirement(PpRetirement),
    RequestFailure(FailKind),
}
struct PpFailure {
    role: Role,
    failed_execution: Option<ExecutionKey>,
    expected_repair: Option<ExecutionKey>,
    cause: PpFailureCause,
    failed: Vec<RequestId>,
    occurred_at: Time,
    detect_at: Time,
}

// Ctx additions
fn pp_replica(&self, _id: ReplicaId) -> Option<PpReplicaView> { None }
fn pp_role_replicas(&self, _role: Role) -> Vec<PpReplicaView> { Vec::new() }
fn pp_role_epoch(&self, _role: Role) -> Option<RoleEpoch> { None }
fn reconfigure_pp(&mut self, _plan: PpPlan) -> Result<PpActionId, PpActionError> {
    Err(PpActionError::Unsupported)
}
fn assign_pp_standby(&mut self, _assignment: PpStandbyAssignment) -> Result<PpActionId, PpActionError> {
    Err(PpActionError::Unsupported)
}

// RecoveryPolicy additions
fn supports_pp(&self, _role: Role) -> bool { false }
fn on_pp_action(&mut self, _ctx: &mut dyn Ctx, _id: PpActionId, _outcome: &PpActionOutcome) {}
fn on_pp_failure(&mut self, _ctx: &mut dyn Ctx, _failure: &PpFailure) {}
fn on_replica_drained(&mut self, _ctx: &mut dyn Ctx, _execution: ExecutionKey) {}
fn on_replica_ready(&mut self, _ctx: &mut dyn Ctx, _execution: ExecutionKey) {}
```

- `PpReplicaView` carries the legacy `ReplicaView`, role, target `LayoutId` and ordered `slots: Vec<SlotOccupancy>`. The planned slots track reservations independently of the last published members. A pending or booting instance remains `PendingLaunch` until boot completes. Keep legacy serialized views and `FailedInfo` intact and carry PP metadata separately.
- `DriverCtx` enqueues `Action::ReconfigurePp(id, plan)` and `Action::AssignPpStandby(id, assignment)`, both `Clone + Debug`. Add logging and apply arms in `dispatch_dyn` and `apply`. Returning `Ok(id)` means queued. Before changing reservations, apply validates scope, epoch, execution keys, layout/width, market/zone, liveness, notice and exclusive ownership. Every queued ID yields one `on_pp_action` result after deferred application, without callback reentry. Stale or invalid actions report `Rejected` with no reservations changed. `Applied` returns the actual target keys and transaction ID, where applicable. It means the plan was installed. Read the target slots to learn which launches were unavailable.
- A single plan can repair one group or create a fresh `ReplicaId` with `New` and P targets. Use the existing per-instance availability, pending and boot machinery. An unavailable offer leaves the slot vacant under one retry key. Each accepted launch reserves one slot and gets a NIC at start. For `WhenStopped`, provision an attached group's repair targets while it drains and leave its current execution intact until retirement. A role-wide plan enumerates every current group as retained, replaced or retired (§6.5).
- Keep reverse indexes for live attachments, planned assignments and required donors, plus append-only `(ExecutionKey, worker, layout, ordered members)` snapshots. `Ctx::replicas(inst)` includes the current and last orphaned placements. Resolve late worker reports through the original snapshot. `Replica::invalidate` unconditionally advances the generation and returns both the failed and successor keys. Cancel the old generation's execution work even if it was still loading or already orphaned. Rebind valid kept reservations to the successor and install a fresh barrier (§6.4). Keep `orphan()` for legacy roles.
- Validate `supports_pp(role)`. Keep physical `on_notice` and `on_kill` for PP, with slot reservations and launches through the typed PP actions. `drain(inst)` drains the whole attached execution once, gates admission and honors its earliest member deadline. `kill_workers(inst)` retires the whole execution and leaves the instances alive. `terminate(inst)` ends the specified instance with user billing rules and invalidates any execution that depends on it. Reject legacy standby promotion and `weights_resident` standbys on PP roles. A typed standby assignment reserves an alive, unnoticed, booted standby for a vacant slot. Use the PP load/init branch even while `standby` is true. Consume the flag on publication. On cancellation clear the reservation and readiness bit, restore eligible standby state and fence stale events.

#### Loss collection and replay ownership

- In `process_external`, collect PP effects across deadline kills (step 1) and all pool events (steps 2a/2b). On first impact, retain a timestamp-local record keyed by the original execution, including its worker if attached, live and reserved members, and required donors. Keep a reverse lookup from these dependencies until both phases end, even after live indexes detach. Look up each victim against live and retained records before mutating membership. If a notice first fences startup, retain the same record for a subsequent kill in that timestamp. Settle each physical VM and cancel its transfers once. Fence and retire the affected execution once on first impact, synchronously absorbing its removal reports into the record even when `end_instance` detaches it. A plan without a worker still collects causes, cancels all dependent startup work and advances its generation once.
- After both physical phases, sort and deduplicate causal victims by instance/event and failed request IDs by logical ID, before callbacks or activation. A physical cause takes precedence over startup retirement of the same execution at that timestamp. Keep the failed key for attribution and the successor key as `expected_repair`. Finalize one PP failure per affected execution. Physical per-instance callbacks keep their normal phase with informational failures only. Schedule detection in the driver's external event queue, ordered by detection time and failed execution. Dispatch zero-delay physical failures in step 5 before PP notice callbacks. A graceful drain without loss uses `on_replica_drained` (§6.4).
- Route PP failure reports from engine dispatch, physical removal and deferred `Terminate`/`KillWorkers` through this same dispatcher. Classify by the failed execution's configured role, or by the reporting pool for a workerless request failure. Carry an explicit physical loss, retirement or request-local cause. Request-local failures can replay immediately and request no membership repair. Legacy roles keep their existing callback and deferred-action behavior. PP reports skip legacy `on_failed`, whose default resubmits immediately.
- The driver owns a one-shot replay record per `(RequestId, attempt)` with the failed execution, cause and `detect_at`. Stamp the attempt at submission and deduplicate PP reports before mutating the request. On ingestion hold it with committed output preserved. Legacy `Ctx::resubmit` cannot claim this hold. At detection, consume the record and requeue only if the same attempt is still held. Timeouts, drops and superseded attempts consume the record without replay. Separately revalidate the expected repair key, current role membership and surviving reservations. Clear stale repair targets even when replay is still due. The baseline policy submits `Existing(expected_repair)` only for a still-current repair. Apply revalidates it again. Released requests wait at the normal admission gate for serving capacity.

#### Readiness and join

- `Serving` begins at routing publication and includes drain. `Reconfiguring` covers load/init and staged workers. `Orphaned` retains the last placement while awaiting repair. Key the readiness barrier by execution with one bit per member. PP load, deserialize and init events carry the execution key, slot and physical `Inst.gen`. `on_flow_done` also checks the current flow ID. `InitDone` sets the bit idempotently for the expected live, unnoticed slot occupant. Invalidation clears the barrier, cancels pending activation and retires any starting worker. Late reports can close old accounting only.
- For configured PP roles, attach the worker as `Starting` and queue a driver-owned activation intent `(time, execution, worker, transaction?)` in `next_external`. This replaces scheduling IL `WorkerJoin` for these workers. `Driver::run` still drains engine events due at `t` first, including inference completions and legacy `WorkerJoin`. In `process_external(t)`, process deadline kills, pool kills and startup notices, then lifecycle stages. At the end of step 4, validate due PP intents against the current execution, member generations, readiness, liveness and notices. Cancel invalid intents before routing or callbacks. Use the same fence for intents queued by stages at `t`. Role-wide targets await §6.5 publication.
- For a valid single-group intent, publish through the IL activation path, update every member timeline and the serving view, then flush buffered work and dispatch `on_replica_ready`. `pool_active` and both driver and IL routing use published workers only. Legacy PP1 keeps its current `join_worker_at`, `WorkerJoin` and `on_ready` ordering.

### 6.3 Member loads and transfer routes

- In `driver/build/network.rs`, keep `WeightLoad::single_member_plan` as the PP1 adapter. Add PP plan construction from the assigned stage and the policy's residency plan. `Driver::start_load` / `execute_load_plan` build one `LoadPlan` per member, with ordered `LoadStage` entries carrying bytes, source, cap and destination `Endpoint::Node(Inst.node)`. The default external plan fetches the stage's resident weight bytes through the existing streaming loader, recalculating per-client, streams and host/per-GPU deserialize limits for that stage. Keep the shared external store edge and preserve PP1 flow IDs and order. A reused stage can have zero fetches and still owes init. A peer copy debits both members' NICs and the core if configured. Enforce the destination's aggregate load/deserialize cap across concurrent legs. Invalidation uses `cancel_load` across the affected execution, including any plans that depend on a dead source. Record partial bytes once.
- Build a common layer-to-member transfer plan for PP. Intersect layer ownership and sum the connector's integer wire bytes per node pair. For P/D, subtract only content blocks already resident at the destination, as in `Engine::start_handoff`. For migration, include the full context and supported layer-owned metadata. Start with plain attention KV, matching TP, block size and dtype, and nonreplicated KV heads. The sum of those legs must equal the logical transfer size. Enable replicated heads, hybrid/window/state formats or heterogeneous TP only with a validated connector mapping that accounts for on-wire copies and destination rank residency.
- Extend `MemoryGraph::{handoff_path,migration_path,submit_handoff,submit_migration,estimate_handoff,estimate_migration,project_migration_queue}` for PP plans. Each pair uses its source NIC egress, the configured protocol sub-caps, the core and the destination NIC ingress. Submit the legs together to the existing allocator with their class, deadline and per-pair cap. A PP-to-PP migration with matching stages uses P corresponding pairs. A PP prefill to PP1 decode uses P sources sharing one ingress. Use the same leg set and shared-edge contention for estimates and queued projections, with completion at the last leg. Order legs by source and destination slot and give them stable child IDs of the logical transfer. A zero-byte transfer completes without NIC work. Keep single-leg PP1 routes and IDs. Reject NIC-off for enabled PP transfers.
- In IL extend `start_handoff` / `end_handoff_flow` and `src/simulation/engine/migration.rs` (`project_migration`, `start_phase1`, `freeze_migration`, `migration_flows_done`, `abort_migration`). Keep one logical request transfer, source pin and destination reservation. Finish or deliver once after every required leg, and cancel the remaining legs on a member loss or abort. Preserve existing failure and rollback semantics and report actual moved bytes per leg and one logical outcome. Use explicit transfer intent in PP via `Ctx::handoff_estimate_s` and `Ctx::migration_after_projection` in `DriverCtx`. Keep the legacy worker-to-worker inference in `flow_estimate_s` for PP1. Resolve a PP instance endpoint to its live node even before any worker joins.
- Enable PP P/D first for **vLLM NIXL** with PP on prefill and PP1 on decode. Use matching TP, plain KV and a workload that fits both roles, including the PP1 decoder. The multi-member destination path initially serves §6.5 context migration. Enable other PP decode migration combinations when supported by a named engine and connector. [vLLM 0.32 NIXL compatibility](https://docs.vllm.ai/en/v0.32.0/features/nixl_connector_compatibility/#pipeline-parallelism), [SpotServe §§3.3–4](https://arxiv.org/html/2311.15566v1#S3).

### 6.4 vLLM 0.32-class baseline — restart the whole replica

Use `vllm_restart` for the baseline. vLLM detects executor failure and shuts down (§2.6). Replacement, checkpoint selection and engine recreation are SpotLab's external-controller model.

1. On notice, drain once per execution and reroute queued work as in arch §8.4. `replace_at = "notice"` can reserve and boot ahead of time. For `"kill"`, begin repair at detected loss or graceful drain completion, whichever triggers repair first. On a matching graceful IL removal, discard the retired KV and queue a PP drain trigger independently of `wants_drained`. Keep its dependencies through the timestamp's physical phases even if IL already removed the worker. If the drain key is still current afterward, invalidate it and call `on_replica_drained` once with the successor repair key. A forced loss takes over if it arrives before that trigger. A replay-at-notice policy uses immediate retirement and the same PP dispatcher, with physical settlement still due at the deadline.
2. Stop serving and roll back uncommitted work at physical loss. Preserve committed output and discard the old worker's KV, including prefixes. Use `detect_at = loss_time + pp_detect_s` for provider loss and the current time for a known user termination or policy retirement. An already-held attempt keeps its original release time. Start loss-triggered repair at detection. Physical settlement and traffic cancellation occur at the loss time. Tag worker loss separately from Ray head loss. The baseline uses a surviving external coordinator. For a modeled colocated head, fence all executions it controls and require reprovisioning and control-plane readiness before coordinated init. Label this scenario and give it its own head recovery input. Baseline survivors stay in their original group.
3. Fill vacancies in the same role, market and placement group. Keep a noticed member's draining attachment separate from its repair target. In `[A,B]`, if B is noticed and its replacement is already pending or booting when A dies, retain that live, unnoticed reservation for B's slot and launch only A's replacement. Rebind the retained reservation to the successor generation. Physical `LaunchStart` and `BootDone` use `Inst.gen` alone and survive rebinding. `BootDone` checks current slot ownership and starts a load only after repair has been authorized for that generation. Invalidate stale drain callbacks, repair/retry timers, load/init work and activation. Preserve one-shot request replay records. Remove B from live, planned and donor indexes when detached. B stays billable and refund-eligible until its own kill, which then affects physical accounting only. If there was no valid reservation for B, fill both vacancies once.
4. After cutover and boot, load every stage of the new engine. Compare two labeled variants on identical eviction inputs. `local_survivors` reads a confirmed stage checkpoint or page cache from surviving members at a configured local rate, with host/GPU deserialize cost and remote fallback for unverified residency. `remote_all` streams all stages from the remote source. New members use the remote loader unless they have a confirmed local checkpoint. Neither baseline variant assumes GPU-resident survivor weights. An assigned booted standby follows the same stage load and init path.
5. Every member reports deserialization complete via the generation's load barrier. After the last member, schedule one coordinated init of `pp_restart_s` (rendezvous, graph capture and engine setup). The resulting member `InitDone` reports feed the join barrier. PP bypasses legacy `LoadDone → lc.init_s`. Charge pending, boot and deserialize separately. Use this stage breakdown across recovery variants. A warm preloaded fixture can model initial capacity as already ready. Defer PP OPF until it can distinguish missing slots from serving-replica deficits.

### 6.5 Recovery extensions for owner decision

**Same-P survivor-weight reuse.** Enable GPU-resident reuse only for a named, versioned recovery engine that ships this same-P mechanism and demonstrates survivor residency through restart. Record the engine and label GPU reuse separately. Until that condition is met, use the baseline's labeled `local_survivors` disk/page-cache reload with deserialize and remote fallback. Keep live stages in their original slots, load missing stages, run coordinated init and replay with fresh KV.

**Role-wide SpotServe policy.** The paper selects one fleet configuration `(D,P,M,B)` and maps available devices to positions by Kuhn–Munkres, maximizing retained weight and KV bytes. Model this as one transaction per role, with uniform `(D,P)`, fixed stage-local TP `M`, and the configured vLLM batch policy. Choose among prevalidated layouts fitting the available fleet and original admission/context requirements. Match across old replica boundaries, enforcing whole replicas per zone, market and placement group. For multi-GPU instances match whole stage slots by summing reuse over their fixed TP ranks. Break ties by instance ID. Account for peer weight and KV transfers, checkpoint reload, staging capacity and idle billed instances. Use §3 for inference timing and label the restricted search and serialized migration/startup overlap. [SpotServe §§3–4](https://arxiv.org/html/2311.15566v1#S3), [SpotServe artifact](https://github.com/Hsword/SpotServe).

- Choose `(D,P)` using an offline service table and the recent arrival rate, following the paper's objective within the restricted search. Minimize predicted latency among configurations that can keep up, with cost then layout order breaking ties. If none can keep up, maximize throughput, with the same tie-breaks.
- **Stage the role transaction.** Allow one in-flight `PpRoleTxnId` per role, bound to the accepted role epoch, source and target keys, and required donors. Use the same procedure for shrink and restore. Provision additions while the old configuration serves. At cutover withdraw old routing, stop admission and new batch submissions, let submitted batches retire and freeze their committed contexts. Reserve target capacity and retain or stage transferable KV before releasing source storage, including when the same GPUs serve as targets. Fence loads, imports and readiness by transaction and execution key. Keep each frozen request owned by the transaction until import or replay is resolved. Keep targets `Starting` and outside IL routing, handoff destination selection and driver capacity. Only explicit transaction imports can address them directly.
- **Publish once.** After all targets complete init and every context is either imported or marked for replay, revalidate the role epoch, target keys, liveness, notice state and required donor deadlines after the timestamp's physical phases (§6.2). In one IL operation validate the whole target set, activate it and refresh role routing once, then publish the driver layout and views before callbacks or submissions. Transfer imported request ownership to the targets and send replay-marked requests through the PP dispatcher. Release only records whose detection time has arrived. Reopen admission and flush work after publication. Ready callbacks observe the complete role. SpotServe overlaps migration with inference and can start stages progressively. The simulator labels its serialized cutover approximation.
- **Abort and replan.** A stale epoch, target loss/notice, or required donor loss or departure deadline before its last required transfer finishes aborts the transaction. Remove a donor dependency once all its bytes are safely staged or imported and no further reads are required. Abort cancels transaction work, tears down unpublished workers, releases target and staging reservations, and preserves valid booted or booting instances for reassignment. Before freeze, leave unaffected old workers serving. After freeze, keep admission closed until a replacement transaction publishes. Preserve recoverable staged or imported contexts as owned recovery data within capacity, and send unrecoverable contexts to the one-shot failure path. Account for partial bytes and physical costs once. Fence late events by transaction ID. Replan from live members and retained data, including the case with no feasible layout.
- Reused weights skip the fetch for confirmed resident bytes. Charge remaining local handling, peer copies and checkpoint streams through per-member load plans. The last member's deserialization plus coordinated init and KV resolution gates the new role configuration. Use a separately recorded `spotserve_init_s`, initially the same elapsed budget as `pp_restart_s` for an apples-to-apples sensitivity, with a separately measured override. It represents SpotServe reconfiguration setup and does not add vLLM graph capture as another stage.

**Per-replica elastic P′** remains an owner option (§9). It would allow smaller replicas alongside full-size replicas in the same role. That is a SpotServe-inspired policy requiring an explicit mixed-parallelism exception.

### 6.6 PP outputs and attribution

- For each PP worker, keep historical execution and ordered members keyed by `worker`. Existing `instance` and `prefill_instance` remain first-member placement fields. The PP failure record carries the failed execution, explicit cause and sorted victim/event pairs (§6.2). A request lost on B in `[A,B]` shows A as the placement representative and B as the physical cause. Nonphysical retirement has an empty physical-victim list. A provider event or transfer leg carries the actual affected instance and its event ID.
- Proposed schema for PP runs is `outputs.v2` with one extra `pp_replica_events.parquet` table at every level. Rows record time, role, replica ID, generation, transition, resulting replica state, P, nullable worker, ordered member IDs, causal instance IDs and associated event IDs. Emit planned, attached, joined, drained and invalidated transitions, including removal of an unjoined worker. Order by time and driver event sequence. `worker` on placement rows lets readers join request fields to historical members. Sum time in `Orphaned`, `Reconfiguring` and `Serving` by role, with serving time split by actual P, clipped to the observation window. A drain counts as serving until removal. Write totals to PP-only `summary.pp` and keep physical costs/refunds in the existing per-instance and transfer accounting.
- Select `outputs.v2` when any role is configured for PP, including after a change to P = 1. Emit PP-specific records only for those roles. Runs with only legacy roles emit v1 with existing bytes. Package 2 owns the contract, `docs/schemas.md` §6.7, writers and readers, including validation, merge/backfill and `ledger` / `ff_rebill`. Readers accept older artifacts and preserve historical attribution after reconfiguration. Package 6 checks planner-to-analysis integration.

### 6.7 Implementation order and acceptance

**Merge DAG:** `1 → 2 (vllm_restart) → 3 → §8.3 gate → 6 → 4 → 5`. Packages 1, 3 and 4 overlap in IL, 2 and 5 overlap in the driver, and 4 uses the planner to validate its first enabled matrix. In package 2, use the topology from 1 with injected fixed timing and explicit test KV capacity. Package 3 supplies production timing and capacity. Obtain adversarial review of §6.2 before package 2 and independent review of the integrated batch.

The MVP is aggregated PP with packages 1, 2 (`vllm_restart` only), 3 and 6. Stage events are part of package 3. Guard PP plans and headline use on §8.3. Packages 4 and 5 follow in sequence.

| Package | File scope | Acceptance |
|---|---|---|
| 1. Node ownership and placement | `src/kv_cache/graph.rs`, `src/simulation/engine.rs` (`Topology::{aggregated,from_disagg_per_pool,build_pool}`, placement and node liveness) | Build warm PP2 plus a second pool with disjoint nodes. Attach after retirement on a live survivor, reject dead nodes and reject bad placement atomically. Expose the fixed-timing/explicit-KV fixture path needed by 2. |
| 2. Membership and baseline restart | `spotlab-core/src/{types,traits}.rs`, `src/simulation/engine.rs` (PP activation), `spotlab/src/driver/{mod,instances,ctx,config,observe,record,outputs,tests}.rs`, `driver/build/{mod,fleet,network}.rs`, `spotlab/src/policy/`, `docs/schemas.md`, `tools/common/outputs_schema.py`, `tools/planner/outputs.py`, `analysis/{outputs,ledger,ff_rebill}.py` | Exercise the driver fixtures below, creation from P launches, availability retry, death during load/init, stale removal after reattach, and old/new output readers. |
| 3. Stage timing and memory | `src/{compute,config,scheduler}/`, `src/simulation/engine.rs` (including per-worker KV/pricer overrides), `spotlab/src/{pricer,ff}.rs`, `driver/{config.rs,build/{mod,engine}.rs}` | Check uneven layout, tightest-rank capacity, max context, NIC cap changes, batch rollback and §8.3. Exercise identical PP timing in run-config `failure_free` and eviction modes. Preserve flat `--mode ff` PP1 replay and reject PP on that path unless it can use the same PP builder and validation. |
| 4. KV transport | `src/kv_cache/{graph,flows}.rs`, `src/simulation/{engine.rs,engine/migration.rs,migration_tests.rs}`, `spotlab/src/driver/{ctx,mod,config}.rs`, `driver/build/network.rs`, planner pair feasibility and run-config generation | Plan and run Llama-3.1-8B BF16 plain KV at 8k context, TP1 PP2 prefill on 2× g6e.2xlarge and TP1 PP1 decode on 1× g6e.2xlarge, with pinned L40S timing and NIXL. Both roles fit independently. The plannable matrix starts with models fitting the PP1 decoder. Use a matched PP2→PP2 synthetic fixture for migration. Check shared ingress, unequal bytes, prefix skip, both migration phases, estimates under contention and abort when a non-first leg fails. |
| 5. Recovery extensions | `src/simulation/engine.rs` (atomic routing publication), `spotlab/src/policy/`, `spotlab/src/driver/{mod,instances,ctx,observe,record,outputs,tests}.rs`, `driver/build/network.rs`, packages 3–4 and planner policy validation | Test labeled same-P disk/cache reload and require a named engine fixture before enabling GPU reuse. On role-wide shrink/restore, complete one target early while another imports KV and assert no target is routable by the driver, IL or handoff until one publication exposes all targets. Test cross-replica mapping, `[A,B,C] → [B]` attribution, late loss of released C, donor loss/deadline before the last transfer, staging limits, abort cleanup and no feasible layout. |
| 6. Planner and run integration | §7 Python files, `spotlab/src/driver/{config.rs,config/identity.rs,build/{fleet,manifest}.rs}`, `tools/tests/`, `spotlab/tests/` | Validate planner/Rust parity for high and uneven P, whole-group market counts/sizing and PP identity. In PP fixtures reject MoE `TP4/EP2`, accept supported `TP4/EP4`, and accept `TP4` with two KV heads using one head per rank and two copies per head. Check the resulting rank-local bytes, capacity and rejection of nondivisible head layouts. Run an MVP candidate through the CLI and analysis readers. |

Package 2 driver fixtures:

- **Join fence (`Driver::run`).** Start PP2 `[A,B]` with buffered work and B (a non-first member) killed at `t`. Exercise both a due member `InitDone` and a worker already `Starting` with pending activation at `t`. Assert no IL activation/routing, ready callback or buffered submission to that worker. Repeat the scheduled case with a positive-lead startup notice. Assert an inference completion due at `t` commits before the kill, and a legacy PP1 join keeps its reference ordering.
- **Loss collection (`Driver::run`).** Pair A's deadline kill with B's zero-lead pool kill at `t`. Assert both physical settlements, one retirement and one generation bump, both sorted causal pairs on the original execution, one sorted request set and a single failure dispatch. Repeat during load before any worker attaches, with the same cause set, empty request set and full startup cancellation. Include loss of a reserved replacement or donor.
- **Replay and deferred actions.** With nonzero provider detection delay, assert a duplicate engine report or deferred action cannot release a held attempt early or twice. Test a standalone deferred `Terminate` with user settlement, `KillWorkers` with an empty victim list, and a request-only engine report without repair. Supersede the repair generation before detection and assert held requests replay once without a stale repair. A timed-out request stays final. Queue competing PP actions and assert one applied result and one explicit stale rejection with no duplicate reservation.
- **Drain and standby.** Notice B and start its replacement boot, then kill A. Assert the same replacement VM reaches `BootDone` and joins the repaired group, no stale drain callback or retry launches again, and B's eventual provider kill settles billing/refund only. Exercise graceful drain without a kill and aborted standby assignment followed by reuse of the same VM through the PP load/init path. Include a configured PP role running at P = 1 in PP lifecycle and output fixtures.

Before package 1, capture a PP1 reference bundle for all 14 checked-in golden fixtures plus explicit notice/drain, standby promotion, availability-window and NIC burst-to-baseline paths. Include aggregated, P/D, migration and failure-free sizing. At each relevant merge run `spotlab/tests/golden.rs::golden_reproduces` and compare pre/post plan and run TOMLs, candidate/run IDs, deterministic output files and Parquet bytes at the same output levels. Apply only the documented volatile-field exclusions. This covers callers of `pool_event`, `reroute`, `kill_il_workers`, `absorb_outcome` and `pool_active`. Provider guarantee terms and the cleanup research reader's sizing-probe filter remain separate work.

## 7. Planner

- **Search.** Use `tools/planner/search3.py::enumerate_shapes` and the per-role `pp` axis (omitted means `[1]`). Require `multi_instance = "pp"` in `plan/common.py::load_spec` and `RunConfig::validate_engines` for PP shapes. Enumerate every feasible requested P through the layer count, including uneven splits and feasible P ≥ 12 for Qwen3-235B BF16 on 1-GPU instances. The experiment's requested axis and physical `max_instances` are the search bounds. For PP exact dominance include the ordered layer/weight/KV layout, stage-local TP/EP, intra-node fabric, NIC protocol and placement-group behavior, ingress/egress and single-flow caps, stream count, and burst rate and duration. Capture those resolved inputs in PP identity and retain only the predeclared static reduction rules. Keep the failure-free shape screen off by default and keep BF16 and FP8 separate.
- **Feasibility.** In `tools/planner/feasibility.py::{check_shape,check_role,check_pair}` and Rust `RunConfig::validate` / `build_driver_with`, use §4's pinned-engine EP and rank ownership rules for configured PP roles. Require TP = GPUs per member for P > 1, stage/rank HBM fit including the maximum full sequence, payload width, a NIC and a supported engine/connector combination. Resolve and validate restart and re-shard layouts up front under the same admission settings. Extend `tools/coverage/` and `tools/aisim_probe/compile_spec.py` to compile the matching AISim PP1 compute spec even when its whole-model memory check would fail. Report `measured_frac`. Keep PP feasibility, identity and rank calculations separate from the legacy PP1 checks, IDs and artifact lookup.
- **Counts.** Add a multi-member factory to `tools/planner/layout.py::RoleLayout` and extend `from_role` to dispatch to it for PP. Set `instances_per_replica = P` and `replicas_per_instance = 1`. Use `member_slots` to construct stage order. Keep `MarketCounts` in physical instances. Round the spot fraction on *replicas* with the current half-away rule, multiply the market counts by P and validate that each explicit active-market count forms whole groups. Standby counts are physical instances. Match Rust `build/fleet.rs::plan_roles` / `fleet_of_resolved` and retain the PP1 round-trip in `analysis/{ledger,ff_rebill}.py`.
- **Sizing and IDs.** Use `sizing.py::{sizing_units,representative,next_needed}` and `search3.py::pd_units` to size in complete allocation units. One added aggregated PP replica costs P instances. For the existing P/D replica ratio `a:b`, let `m = lcm(rpi_prefill, rpi_decode)`. Each increment adds `a × m` and `b × m` replicas and converts both through their role layouts. Apply headroom in those units and enforce `max_instances` on resulting physical counts. Use run-config `mode = "failure_free"` through the same driver as eviction runs. Extend `plan/{candidates,run_config}.py` and Rust `config/identity.rs` to record PP layout and timing, resolved batch budgets and threshold, policy, detection and head recovery, reload/residency and init settings. Keep `replace_delay_s` / `refstats_key` on the physical slot exposure clock. A replacement becomes exposed when billable, so its slot-delay approximation includes elapsed time to launch, provisioning and pending. Record replica outage separately through load, init and join. Retain sizing commit and binary pins.

## 8. Validation

1. **Identity.** Use the PP1 reference bundle and comparisons in §6.7.
2. **Pricer decomposition:** for each kept tuple, T_spec(pp = P) − T_spec(pp = 1) equals AISim's P2P formula (§3.1) to 1e-9. This confirms the layer-count invariance that §3.2 relies on.
3. **Stage-event gate.** Use a standalone reference with its own scheduler and stage/send clocks, driven by the same arrivals, timing inputs and validated caps. Form batches independently at arrival/retirement opportunities using §3.2's budgets, running-first order, scheduled prompt frontier and KV-pressure rules. Compare submitted offsets and batch retirements as well as client metrics. Require the following deterministic cases before the workload gates.

   | Fixture | Required result |
   |---|---|
   | Empty pipeline, `P = Q = 4`, one prompt split into 4 equal chunks, `x = 0`, constant stage time `τ` | Retire at `(4, 5, 6, 7)τ`. TTFT is `7τ` from arrival. |
   | Same setup with 8 equal chunks | Retire at `(4, 5, 6, 7, 8, 9, 10, 11)τ`. TTFT is `11τ`. |
   | Empty pipeline, `P = Q = 16`, 270,336-token isolated prompt, 8,192-token cap, constant `τ`, `x = 0` | Retire 33 chunks from `16τ` through `48τ`. TTFT is `48τ`. |
   | `P = 2`, cap 10, three prompts with 6 eligible tokens each | Each batch stays within 10. Unscheduled prompt positions carry into a subsequent batch. |
   | Isolated 20-token prompt, input cap 16, scheduled cap 10, threshold 4 | Submit two 10-token chunks. With another eligible request present, apply the 4-token prefill threshold and respect both batch caps. |
   | KV pressure with one prompt spanning two in-flight batches and another running request needing growth | Both chunks retain their original request IDs, offsets and pinned blocks. Force the running tail to be pinned and assert growth stalls without preemption or new admission. After retirement, retry and reclaim only eligible blocks. Check preemption/recompute and cancellation without duplicate tokens or leaked reservations. |

   - Cover staggered and bursty arrivals, mixed chunk sizes, sparse fill/drain, saturated compute and link-bound workloads (`x > P·τ`), closed-loop decode and isolated prompts at 262k and above. Verify prompt overlap and decode's sampled-token dependency. In the saturated uniform link-only limit, `P` successive retirement intervals take `P·x`.
   - Require absolute relative error within 10% at p50 and 25% at p95 for TTFT and per-request inter-token intervals against the reference, by applicable workload case, with a separate long-prompt TTFT stratum. Report throughput and occupancy alongside the gate. Repeat at `Q = P + 1` as a depth-only sensitivity with the same token eligibility.
   - A failed deterministic check or workload gate at Q = P blocks PP enablement, sizing and headline results. Diagnose and fix the stage-event model, then rerun the gate. Use the legacy PP1 results if the report closes first.
4. **Closed forms.** A single dependent decode with no other work has TPOT `P·τ + (P−1)·x` for constant compute and hop times. A hop starting at or after `t_burst` uses the baseline rate.
5. **AISim consistency (approximate, labeled).** Compare PP prefill throughput loosely against AISim's SGLang PP-prefill replay on the same tuple. AISim uses SGLang's replay scheduling and per-stage retirement. The vLLM model uses §3.2's admission and FIFO result retirement.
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
| MVP and §8.3 failure path | Sequence 1, 2 (`vllm_restart`), 3 (stage events), gate, then 6. If depth P fails, keep PP gated through correction and revalidation. Report PP1 results if PP validation is still pending at report cutoff. Packages 4 and 5 follow the MVP. |
| Headline timing and runner | Pin vLLM 0.32 V1 sync at depth P and report the depth `P + 1` sensitivity. Keep equal stage compute with the labeled imbalance bias pending per-op evidence. |
| Hops and burst credits | Use the catalog burst-to-baseline schedule. Sweep hop latency as in §3 and show audited sustained burst as a sensitivity. Revisit the default with provider credit measurements. Residual-rate pricing needs a wake-up and repricing rule for hops stalled at zero available bandwidth. |
| Recovery scope and cost, owner decision pending | **(a)** Use labeled local disk/page-cache reload for same-P repair until a named engine qualifies for GPU-resident reuse. **(b)** Implement the labeled role-wide SpotServe policy with global `(D,P)`, Kuhn–Munkres mapping, peer weight and KV migration, staging memory and atomic routing publication. **(c)** Per-replica elastic P′ is a SpotServe-inspired option with its own sizing, restore and transfer costs. |
| Mixed-P exception | Keep (c) disabled pending an explicit owner exception to `AGENTS.md`. |
| Output schema and attribution | Use `outputs.v2` for runs with a configured PP role. Record PP role events and `summary.pp` separately from per-instance settlement. Update docs and readers in package 2. |
| Failure detection and head loss | Start with `pp_detect_s = 0` as an immediate-detection lower bound. Show 5/60/300 s as uncalibrated sensitivities and measure loss-to-notification on the pinned executor. Use a surviving external Ray head for the baseline. Require a separately parameterized, labeled scenario for colocated head loss. |
| Reload and init defaults | Prefer local reload on survivors where checkpoint residency and rate are verified. Use remote fallback otherwise and report `remote_all` as a paired sensitivity. Start with `pp_restart_s = 60` after the final deserialize, with 30/120 s sensitivities. Record `spotserve_init_s` separately at the same initial budget and measure both init paths independently. |
| Mixed on-demand/spot members and coordinator | Start with same-market PP groups and a separate surviving on-demand coordinator for the baseline. Treat a mixed group with a colocated on-demand coordinator as an opt-in follow-up. Model its per-slot market, billing and correlated exposure before enabling it. |
| Cross-replica regrouping | Keep existing survivors in their original group for the baseline and (a). Enable regrouping only in (b) through the role-wide transaction, respecting market, zone and placement-group constraints. |
| Transport and policy combinations | Start with the plannable NIXL PP prefill to PP1 decode matrix in package 4. Use PP-to-PP KV transport for SpotServe reconfiguration. Use booted unassigned standbys, and defer PP OPF until replica-aware deficits are available. |
| Large-model coverage | Require model-specific stage byte accounting, intermediate tensor widths (including DeepSeek-V4 hyper-connections), and usable AISim coverage before enabling each tuple. Start validation with Llama-70B and keep intra-node PP, wide EP and CP combinations out of this release. |
