# Design: multi-instance replicas with pipeline parallelism (PP)

**Draft v2 for adversarial review**, based on the Dec 5 cleanup through `b29bbdc`. The round model supersedes the heuristic bracket in arch.md §8.8. §6 specifies the implementation of patch 9 and its driver integration.

## 1. Goal and scope

Serve models whose weights exceed one cheap instance (Llama-3.1-70B BF16/FP8, Qwen3-235B-A22B-FP8, DeepSeek-V4-Flash) on **P instances per replica**. Each instance is one pipeline stage running TP = its GPU count.

- **Target shapes:** 1-GPU g6e/g7e.{2,4,8}xlarge, 4-GPU g6e.12xlarge, and 2× p5-class for the largest models.
- **Role-level only:** every stage has the same instance type and TP; layers are split the way vLLM splits them.
- **Non-goals:** heterogeneous stages, per-layer placement, cross-AZ replicas (§5), intra-node PP, cross-node TP/EP, and PP combined with DP-attention, context parallelism or speculative decoding. §6.5 covers survivor re-parallelization as an opt-in SpotServe-style policy.

## 2. Reference semantics: vLLM 0.32 (V1 engine)

The task brief's "virtual engines" are **V0** semantics. V0 had one scheduler per virtual engine, and each scheduler took `num_gpu_blocks //= pipeline_parallel_size` ([v0.6.3 scheduler.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.6.3/vllm/core/scheduler.py)). V0 has since been removed. In 0.32 (V1):

1. **One scheduler, batch queue of depth P.** `EngineCore` owns one `Scheduler` and, with `max_concurrent_batches > 1`, runs `step_with_batch_queue`: it fills the queue first and blocks on the oldest batch only when the queue is full ([core.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/v1/engine/core.py)). `max_concurrent_batches` = `pp` (sync scheduling; async is disabled under PP with the V1 runner; the V2 runner uses `pp + 1`), and `max_in_flight_tokens` = that × `max_num_batched_tokens` ([config/vllm.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/config/vllm.py)).
2. **In-flight exclusion.** `num_computed_tokens` advances at schedule time, so each request advances **one token per pipeline cycle** and the running set splits into about P disjoint micro-batches. `max_num_seqs` caps the whole running set [arch §8.8; per-chunk pipelining of one prompt: U].
3. **One logical KV space, sized by the tightest rank:** "Change the num_blocks of each worker to the smallest among all workers" (`get_kv_cache_configs`, [kv_cache_utils.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/v1/core/kv_cache_utils.py)). Each stage stores only its own layers' KV.
4. **Layer split** ([`get_pp_indices`](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/distributed/utils.py)): ⌊L/P⌋ layers per stage, with the remainder going to stages −2, −3, … (never the last); `VLLM_PP_LAYER_PARTITION` overrides it. The embedding is on stage 0; the norm and `lm_head` are on the last stage ([llama.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/model_executor/models/llama.py)).
5. **Payload.** `IntermediateTensors{hidden_states, residual}` are **two** [tokens × hidden] BF16 tensors (llama.py). Each TP rank sends 1/tp of them over NCCL, and the receiver all-gathers over its TP group ([parallel_state.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/distributed/parallel_state.py) `send_tensor_dict`).
6. **Failure.** A rank loss shuts down the distributed executor. Model the deployment controller recreating the full engine on the repaired allocation with empty KV (§6.4). [vLLM 0.32 Ray executor](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/executor/ray_executor_v2.py#L472-L483).

**Consequences:**

- Decode TPOT ≈ one full traversal: P·τ_stage + (P−1)·hop.
- Throughput is ≈ P micro-batches per cycle.
- With queue depth P (not P+1), **hop latency is not hidden**: it adds to every cycle.

## 3. Timing

### 3.1 What AISim offers (checked at third_party/aisim @8d4c500)

- **Model builders price the full traversal.** They emit every layer (`self._num_layers`, not L/P), plus one `P2P` op scaled by `pp_size − 1` (`python/aisim/src/aisim_core/sdk/models/llama.py:228-230`; same in `moe.py:361-363` and `deepseek_v4.py:373-375`).
- **The P2P op** is priced `(tokens·hidden·2 B / inter_node_bw + p2p_latency)` (`crates/core/src/perfmodel/operators/communication.rs:476-497`). That is **one** BF16 tensor, versus vLLM's two.
  - The link figure comes from the system YAML, e.g. L40S `inter_node_bw: 50 GB/s` per GPU, "1:1 CX7 NDR 400Gb/s" (`aisim_core/systems/l40s.yaml:18`). That is about 20–80× what a g6e.{2,4,8}xlarge ENA/EFA link delivers.
- **Replay rejects PP** except on an SGLang disaggregated prefill worker. That worker retires passes at the per-stage rate (speedup × pp) (`crates/core/src/replay/engine.rs:540-566, 760-776`).
- **So:** no vLLM PP replay, no decode PP consistency target, and the P2P term is wrong for AWS links.

### 3.2 Composition (chosen)

- **Step 1: traversal time T(b).** `AisimPricer` on a **pp = 1** spec of (model, GPU, TP = GPUs per instance, EP, precision) prices micro-batch b over all layers. That equals the pp = P spec minus its P2P op (§3.1), so nothing double-counts. The coverage probe currently skips such tuples on whole-model memory (Llama-70B L40S TP1: `compile.attempted = false`, `data/coverage/parts-aic/l40s.jsonl`), so it must apply the per-stage rule of §4.
- **Step 2: stage time** τ(b) = T(b)/P. This ignores `lm_head` on the last stage, a bias of at most (P−1)·T_lm/T on peak throughput (≈ 4% for Llama-70B at P = 4; OQ 3).
- **Step 3: hop** x(b) = λ_hop + `pp_tensors` · n_tok(b) · hidden · 2 B / r_link. n_tok is the micro-batch's scheduled tokens. `pp_tensors` = 2 is set per model TOML (DeepSeek-V4: U). λ_hop is swept over {ENA 100, EFA 30, EFA-GDR 15} µs [U].
- **Step 4: link** r_link = min(current NIC capacity from the driver's burst schedule, `single_flow_gbps[class]` × streams × tp). The × tp is there because each TP rank sends its slice. `class` is `ip_placement_group` on ENA, or EFA where the catalog has it.
- **Step 5: round.** IL schedules one pass under a token budget of **P × `max_num_batched_tokens`** (mirroring `max_in_flight_tokens`); the per-request chunk limit stays `max_num_batched_tokens`. The pass is split deterministically into P micro-batches (LPT by tokens, ties by request order) and priced as one round:

```
R = max( max(Σ_i τ_i, Σ_i x_i) + (P−1)·max_i x_i ,   max_i ( P·τ_i + (P−1)·x_i ) )
```

- **Checks:** uniform micro-batches give P·τ + (P−1)·x, the vLLM steady-state cycle; a single non-empty micro-batch gives one traversal; a link-bound pass is paced by the hops. Every request in the pass commits at the round end, so TPOT = R. A kill rolls back the round, which is about the P in-flight batches.

### 3.3 Why a round, not virtual engines or a stage pipeline

| Model | KV / scheduler | TPOT | Throughput | Cost | Verdict |
|---|---|---|---|---|---|
| arch A (bracket) | shared | wrong by P× in run 2 | bracketed | 0.5 d | Superseded |
| **M1: P IL workers as V0 virtual engines** | **KV/P each**, static routing | right | right for uniform micro-batches | ~1 d | Pessimistic exactly where small instances are KV-thin (§4), so it would bias F-results against PP. Rejected. |
| **A′: micro-batch round (this doc)** | shared, single scheduler (V1) | right | right for uniform micro-batches, a heuristic otherwise | ~3–4 d in total | **Chosen** |
| B: stage-rate pipeline (arch) | shared | right | exact per pass | 3–5 d more | Upgrade path if §8 fails |

**Labeled A′ biases:**

1. **TTFT.** Admission and commit happen at round boundaries rather than every τ, so mean TTFT is pessimistic by about (P−1)·τ/2 (≈ 25 ms for Llama-70B FP8 PP2).
2. **Micro-batch membership.** The split is an LPT partition, not vLLM's slot timing.
3. **Activations are not flows** (§5.3).

## 4. Memory

- **Per stage s** (layers L_s per §2.4):
  - W_s = Σ_{l∈s} w_l, + embedding on stage 0, + `lm_head`/norm on the last stage. Tied embeddings count on both.
  - Per GPU, the requirement is W_s/TP + workspace + one maximal unit's KV share ≤ HBM × `gpu_memory_utilization`.
  - EP inside a stage splits that stage's experts.
- **KV blocks** = min_s ⌊(HBM·util − W_s/TP − workspace) / (L_s · kv_bytes_per_layer_per_block / TP)⌋ (§2.3). The driver sets `kv_cache_capacity` explicitly; IL's `aggregate_memory_capacity` rule (`src/config/topology.rs:165-177`) is not used for PP pools.

**Worked numbers.**

- Assumptions:
  - L40S at 44 GiB × 0.9 = 42.5 GB;
  - workspace 2 GB [U, swept];
  - Llama-70B: 80 layers, 0.856 GB per layer FP8 / 1.71 GB BF16, BF16 embedding and lm_head of 2.1 GB each, 4 KB/token/layer BF16 KV;
  - prices are on-demand, `providers/aws.toml`.

| Shape | Max per-GPU weights | KV tokens (tightest stage) | $/h |
|---|---|---|---|
| FP8 PP2 × g6e.2xl (TP1) | 36.3 GB | ≈ 26 k (52 k with FP8 KV) | 4.48 |
| FP8 PP3 × g6e.2xl (27/27/26 layers) | 25.2 GB | ≈ 142 k | 6.73 |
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
- Activations do not reserve bandwidth or slow allocator flows. Keep that approximation labeled. A group issues no rounds while its own members are loading for a restart or re-shard.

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
- Keep one `worker_busy` pass per replica. In `Engine::run_iteration_in` and `Scheduler::schedule_step`, give PP the §3.2 round budget and retain the original per-request chunk cap and global `max_num_seqs`. Derive the deterministic LPT assignment once per PP pass and pass it through `Engine::price_step`, `ComputeEngine::step_cost_ranked` and `RankBatch::per_rank`. A per-worker `PpPricer` calls `AisimPricer::price_ms` on each non-empty batch separately, then composes R. Empty batches have zero compute and hop cost. Supply the generation's ordered NIC capacity snapshot from the engine before pricing, with no graph lock held during the predictor call. Use the same round cost in `Engine::prefill_estimate_s` and `decode_step_estimate_s`. Keep the PP1 pricer call and event ordering. A resized worker takes layout, KV capacity and pricer from its execution and keeps the same role pool and router. A degraded P′ = 1 execution still uses PP membership and recovery for its configured role.

### 6.2 Membership, readiness and joins

**One membership API.** Extend `Ctx::replicas` in `spotlab-core/src/traits.rs` with lookup by `ReplicaId` and one generation-checked reconfiguration action, implemented by `DriverCtx` and applied via `Action` in `driver/ctx.rs` and `Driver::apply` in `driver/mod.rs`. A request names the replica, expected generation, approved layout and ordered member assignments. A slot can be vacant while availability retries, assigned to a pending launch ID, or attached to a live instance. Both policies use that action. The driver owns validation, reservation, lifecycle events and IL attachment. Availability still uses `Ctx::launch` and per-instance retry keys. Validate generation, layout and slot ownership before reserving nodes. Revalidate at cutover and join. While an old worker is serving, a plan may reserve and boot additions without changing its execution or starting its barrier. Cut over on failure or at a policy-selected round boundary. Transfer only still-valid booted or pending reservations to the new generation, with a fresh barrier. Keep physical `RecoveryPolicy::on_notice` / `on_kill` and billing callbacks per instance. Add a PP-only replica-loss callback in `Driver::process_external` at step 5, after the physical kill/failure callbacks and before notices. It sees the full same-time loss set and runs once per affected replica. Loss of a pending replacement or required donor also reopens its plan, even when no worker removal report is due.

- Extend `Replica` in `driver/instances.rs` and refactor `Driver::register_replicas` into initial ID allocation and attachment of a new execution to the existing ID. Store target slots explicitly as `Option<InstanceId>` entries while vacancies remain. Keep `ReplicaView.members` as the last complete placement until publishing a complete new one. Maintain separate reverse indexes for live attachments and planned assignments, so booting targets and vacant slots cannot be mistaken for serving members. Keep append-only execution snapshots, with `worker_replica` resolving each IL leader to its generation and ordered members. `Driver::worker_instance` reads the first member of that snapshot for legacy attribution, and `Inst.il_workers` records every attachment on each member. Return current and last orphaned placements from `Ctx::replicas(inst)` using the placement index. Historical reporting uses snapshots, including for delayed removals. If R moves from `[A, B, C]` to `[B]`, old reports still attribute to A, and C's later loss cannot affect R's new execution.
- `Serving` starts at the accepted IL `WorkerEvent::Joined` and includes drain. Loss or abandonment invalidates the current execution and increments `ReplicaView.generation` once via `Replica::orphan`. `Orphaned` keeps the last placement for attribution while the policy waits. An accepted plan uses the new generation in `Reconfiguring`. Superseding an in-progress or serving execution invalidates its generation first. In `Driver::pool_event`, `reroute` and `kill_il_workers`, deduplicate IL actions by replica execution, use the earliest member deadline for drain and outgoing KV, and keep per-instance notices, kills and refunds. A loss or notice fencing startup during reconfiguration invalidates the barrier, even before an IL worker exists. Later losses while already orphaned still update the vacant slots and the survivor inventory.
- Add a readiness barrier to `Replica` keyed by `(ReplicaId, generation)` with one required bit per member slot. Extend `LoadReadiness` and `ActiveLoad` plus the PP stage events scheduled by `schedule_stage` / consumed by `process_stages` and `run_stage` to carry the execution key, member slot and physical `Inst.gen`. Member `InitDone` sets its bit idempotently if the expected instance still occupies that slot, is alive and has received no notice. Invalidation clears the barrier, cancels the generation's loads and pending join across all members, and retires any starting worker. Late load, init and worker reports can close accounting for the old execution only. `on_flow_done` verifies both generations and the active plan's flow ID before scheduling another stage. At a same-time external kill and member init, the removal wins under the existing external event order.
- Once all required bits are set, attach the new worker to the ordered nodes if it is still uncreated. `Driver::join` then schedules exactly one `Engine::join_worker_at` for PP. Store the pending join on that execution, replacing `Inst.joining` for PP. `Driver::absorb_outcome` clears the exact pending entry on `Joined` or `Removed` and promotes only a matching current generation. Remove live attachments using the old execution's member list. Before invalidating a pending join, retire its starting worker so IL cannot activate it later. `pool_active` / `gate_open` consult actual active IL workers for PP and flush buffered work from the accepted join report. Emit PP ready/serving transitions once per execution and update all participating member timelines at that join. Dispatch the PP replica-ready callback after the accepted join. Keep physical PP1 `on_ready` ordering.

### 6.3 Member loads and transfer routes

- In `driver/build/network.rs`, keep `WeightLoad::single_member_plan` as the PP1 adapter. Add PP plan construction from the assigned stage and the policy's residency plan. `Driver::start_load` / `execute_load_plan` build one `LoadPlan` per member, with ordered `LoadStage` entries carrying bytes, source, cap and destination `Endpoint::Node(Inst.node)`. The default external plan fetches the stage's resident weight bytes through the existing streaming loader, recalculating per-client, streams and host/per-GPU deserialize limits for that stage. Keep the shared external store edge and preserve PP1 flow IDs and order. A reused stage can have zero fetches and still owes init. A peer copy debits both members' NICs and the core if configured. Enforce the destination's aggregate load/deserialize cap across concurrent legs. Invalidation uses `cancel_load` across the affected execution, including any plans that depend on a dead source. Record partial bytes once.
- Build a common layer-to-member transfer plan for PP. Intersect source and destination ownership ranges and sum the KV bytes of those layers per node pair. For P/D, subtract only the content blocks already resident at the destination, as in `Engine::start_handoff`. For migration, include the full sequence content and any supported layer-owned metadata. Compute integer bytes from tensor ownership and assert that the legs sum to the existing logical transfer size for supported formats. Start with plain attention KV and matching TP, block size and dtype across a transfer. Add hybrid/window/state formats and heterogeneous TP only with a validated connector and byte mapping.
- Extend `MemoryGraph::{handoff_path,migration_path,submit_handoff,submit_migration,estimate_handoff,estimate_migration,project_migration_queue}` for PP plans. Each pair uses its source NIC egress, the configured protocol sub-caps, the core and the destination NIC ingress. Submit the legs together to the existing allocator with their class, deadline and per-pair cap. A PP-to-PP migration with matching stages uses P corresponding pairs. A PP prefill to PP1 decode uses P sources sharing one ingress. Use the same leg set and shared-edge contention for estimates and queued projections, with completion at the last leg. Order legs by source and destination slot and give them stable child IDs of the logical transfer. A zero-byte transfer completes without NIC work. Keep single-leg PP1 routes and IDs. Reject NIC-off for enabled PP transfers.
- In IL extend `start_handoff` / `end_handoff_flow` and `src/simulation/engine/migration.rs` (`project_migration`, `start_phase1`, `freeze_migration`, `migration_flows_done`, `abort_migration`). Keep one logical request transfer, source pin and destination reservation. Finish or deliver once after every required leg, and cancel the remaining legs on a member loss or abort. Preserve existing failure and rollback semantics and report actual moved bytes per leg and one logical outcome. Use explicit transfer intent in PP via `Ctx::handoff_estimate_s` and `Ctx::migration_after_projection` in `DriverCtx`. Keep the legacy worker-to-worker inference in `flow_estimate_s` for PP1. Resolve a PP instance endpoint to its live node even before any worker joins.
- Enable PP P/D first for **vLLM NIXL** with PP on prefill and PP1 on decode. The transfer planner also supports multi-member destinations for **SpotServe-style** context migration. Enable PP decode migration only under a named policy with demonstrated PP support. [vLLM 0.32 NIXL compatibility](https://docs.vllm.ai/en/v0.32.0/features/nixl_connector_compatibility/#pipeline-parallelism), [SpotServe §§3.3–4](https://arxiv.org/html/2311.15566v1#S3).

### 6.4 vLLM 0.32-class baseline — restart the whole replica

Use `vllm_restart` as the default PP membership policy.

1. On notice, drain the replica and re-route unstarted requests as in arch §8.4. `replace_at = "notice"` may provision and boot in advance. The default is `"kill"`. Provider loss and refund eligibility attach to the individual victims.
2. On first loss, retire the one IL worker if still present, roll back its uncommitted round and discard all KV, including prefix blocks. Report the logical failures once with existing committed progress and replay them through the normal buffer. Survivors remain running, billed and unavailable for admission.
3. Fill all missing slots in the same market, role and placement group. Retain survivor nodes and the order of the surviving slots. Once the old worker is gone and all selected members are booted, reload every stage from the configured checkpoint source. After the last member deserializes, run coordinated init. Use `pp_restart_s` for the elapsed init budget (including rendezvous and graph capture), then let each successful member init report feed the barrier. A measured local-checkpoint variant can substitute local reload time on survivors. No old stage worker or KV survives the restart.
4. A booted, unassigned same-market standby can fill one member slot and takes the stage load before init. Keep vacant slots reserved to one pending launch or standby each. Correlated losses refill all vacated slots without creating an extra replica. Initial PP support uses the existing drain/replay routing semantics with this replacement controller. Replay can retire the worker at notice, while the provider still kills and settles each noticed instance at its own deadline. Defer PP `overprovision_fallback` until it can account for missing slots and whole-replica serving deficits separately. Maintain per-instance billing and add PP-only time in orphaned membership and time serving at each P.

### 6.5 SpotServe-style policy — re-shard and serve on survivors

Select the opt-in `spotserve_reshard` membership policy to model the dynamic re-parallelization of the published FasterTransformer-based SpotServe system. SpotLab uses §3 timing and the vLLM-style admission model for comparison. [SpotServe §§3–5](https://arxiv.org/html/2311.15566v1#S3), [SpotServe artifact](https://github.com/Hsword/SpotServe).

- On loss, try the largest feasible P′ smaller than the failed layout using only that replica's live survivors without notices. Keep the same role, hardware, TP and EP and require coverage, all layers and the original maximum context at the new layout's KV capacity (§4). Include P′ = 1 when feasible. Pick a deterministic maximum-weight assignment of survivor nodes to ordered stage slots by resident weight bytes reused. Break ties by instance ID. If no smaller layout fits, stay orphaned and repair the last serving layout from available capacity. Continue to seek the original target once serving. The smaller layout has its own block count, round width and hop rates and serves normally once joined.
- Reuse weights already on their target nodes. Copy the remaining available shard bytes over real member NICs and reload missing ranges from the checkpoint store. In `LoadPlan`, represent both kinds of fetch and any local work explicitly. Use a deterministic transfer order that fits the per-member staging budget and releases source-only weights as their last copy completes. If staging cannot fit, rebuild from the checkpoint rather than assume free HBM. A donor disappearing invalidates dependent work. Replan from confirmed residency on live nodes, or cold reload. This models SpotServe's weight redistribution and slow fallback after unexpected loss.
- First policy package uses the unexpected-loss path and replays requests from committed tokens with empty KV. For the separately enabled grace-period path, freeze at a completed round and export admitted requests' committed KV to temporary buffers on the source nodes before retiring the old worker. Account for those buffers against staging memory and fence them by the source execution. Reserve destination blocks and sequence slots before copying. Attempt only contexts projected to land before the earliest departure, choosing the most advanced requests first with request-ID ties. Import a context once all its legs land, preserving committed tokens. Release failed reservations and replay incomplete contexts on expiry or source loss. Gate the new join on member init and resolution of these transfers. This conservative cutover models a subset of SpotServe's stateful recovery and leaves progressive startup overlap out of the timing.
- Use the same membership action for shrink and later restore. Request capacity asynchronously, keep the smaller replica serving until all required additions have booted, then switch at a round boundary. Superseded timers and loads carry the old execution key. Track missing physical slots and serving layout separately, so a degraded worker counts as a routable replica with its actual capacity. A discarded member remains billed until it ends or is used again, and its historical placement stays queryable.

### 6.6 Implementation order and acceptance

Each package is independently testable with a synthetic fixture and local targeted tests. Keep PP config gated until its required packages land. Review the interfaces before implementation and independently review the integrated batch.

| Package | File scope | Acceptance |
|---|---|---|
| 1. Node ownership and placement | `src/kv_cache/graph.rs`, `src/simulation/engine.rs` | Build warm PP2 plus a second pool with nonoverlapping nodes. Attach to a worker-free survivor, refuse a dead reserved node, and verify that retiring a worker leaves its live NIC usable. Bad placements leave no partial attachment. |
| 2. Membership and baseline restart | `spotlab-core/src/{types,traits}.rs`, `spotlab/src/driver/{mod,instances,ctx,observe,record,outputs,tests}.rs`, `driver/build/{mod,fleet,network}.rs`, `spotlab/src/policy/` | Drive a PP2 fixture with fixed timing. Lose a non-first member, lose both at one timestamp, lose a replacement during load/init, and process a stale join and stale removal after reattachment. Assert one failure set, no early join or open gate, stage bytes and correct member billing/refunds. Exercise booted standby and launch unavailability. |
| 3. Round timing and memory | `src/{compute,config,scheduler}/`, `src/simulation/engine.rs`, `spotlab/src/pricer.rs`, `driver/{config.rs,build/{mod,engine}.rs}` | Check uneven stages and the tightest-stage capacity, one admission domain, max context, deterministic micro-batches, §8 round cases, per-member NIC cap changes and rollback on a mid-round kill. Run the same layout in failure-free and eviction modes. |
| 4. KV transport | `src/kv_cache/graph.rs`, `src/simulation/{engine.rs,engine/migration.rs,migration_tests.rs}`, `src/kv_cache/flows.rs`, `spotlab/src/driver/{ctx,mod}.rs`, `driver/build/network.rs` | PP prefill → PP1 shares one ingress. PP migration uses matching member pairs in the transfer fixture. Test unequal bytes, destination prefix skip, both migration phases, estimates versus simulated contended completion, and cancellation of a non-first leg without a partial landing or leaked reservation. |
| 5. SpotServe-style recovery | `spotlab/src/policy/`, `spotlab/src/driver/{mod,instances,ctx,observe,record,outputs,tests}.rs`, `driver/build/network.rs` and package 4's KV transport interfaces | Test `[A,B,C] → [B]`, old-worker attribution to A, late loss of C, and PP1 degraded service alongside full-size workers. Test no feasible shrink, missing weights, donor loss, transfer workspace limits and expansion without an early shutdown. Test the grace-period path separately with full-context landing, deadline expiry and replay. |
| 6. Planner and run integration | §7 Python files, `spotlab/src/driver/{config.rs,config/identity.rs,build/{fleet,manifest}.rs}`, `tools/tests/`, `spotlab/tests/` | Check planner/Rust parity for uneven layouts and market counts, sizing with whole groups, PP identity and replacement-delay inputs. Run the planned candidate through the CLI and analysis readers. |

For every relevant package, require `spotlab/tests/golden.rs::golden_reproduces` and compare pre/post PP1 plan TOMLs, candidate/run IDs and Parquet bytes using the same inputs and output level. Keep PP1 event order, flow IDs, market rounding and serializers. The byte comparisons cover aggregated, P/D and PP1 migration and include a failure-free run. Provider guarantee terms and the research reader's sizing-probe filter from cleanup remain independent work.

## 7. Planner

- **Search.** Use `tools/planner/search3.py::enumerate_shapes` and the existing per-role `pp` axis (omitted means `[1]`). Allow `multi_instance = "pp"` in `plan/common.py::load_spec` and require that opt-in for PP shapes. In Rust, lift the `pp != 1` guard in `RunConfig::validate_engines` for the same opt-in after validating the layout and supported feature combinations. For PP experiments enumerate every feasible requested P up to the layer count and the declared search cap (default 8). Allow uneven splits. Retain every feasible P under the existing static rules and include stage layout and NIC/fabric behavior in any equivalence check. Keep the failure-free shape screen off by default. Keep BF16 and FP8 separate.
- **Feasibility.** Extend `tools/planner/feasibility.py::{check_shape,check_role,check_pair}`, the coverage tools under `tools/coverage/` and `tools/aisim_probe/compile_spec.py`. Use §4 per-stage weights, workspace and KV, including the maximum full sequence. Require stage-local TP = GPUs per member for P > 1, valid TP heads and EP divisibility, payload width, a NIC and a supported engine/connector combination. Compile the matching AISim PP1 compute spec even when its whole-model memory check would fail. Keep PP layout feasibility distinct from PP1 artifact lookup, including worker type, precision and measured coverage. Report `measured_frac` and validate the same pins in Rust `RunConfig::validate` and `build_driver_with`. Resolve restart and re-shard layouts up front, with identical admission assumptions.
- **Counts.** Add a multi-member factory to `tools/planner/layout.py::RoleLayout` and extend `from_role` to dispatch to it for PP. Set `instances_per_replica = P` and `replicas_per_instance = 1`. Use `member_slots` to construct stage order. Keep `MarketCounts` in physical instances. Round the spot fraction on *replicas* with the current half-away rule, multiply the market counts by P and validate that each explicit active-market count forms whole groups. Standby counts are physical instances. Match Rust `build/fleet.rs::plan_roles` / `fleet_of_resolved` and retain the PP1 round-trip in `analysis/{ledger,ff_rebill}.py`.
- **Sizing and IDs.** Use `sizing.py::{sizing_units,representative,next_needed}` and `search3.py::pd_units` to size in complete allocation units. One added aggregated PP replica costs P instances. For the existing P/D replica ratio `a:b`, let `m = lcm(rpi_prefill, rpi_decode)`. Each increment adds `a × m` and `b × m` replicas and converts both through their role layouts. Apply headroom in those units and enforce `max_instances` on resulting physical counts. Use run-config `mode = "failure_free"` for sizing through the same driver as eviction runs. Validation of the round model belongs to §8. Extend `plan/{candidates,run_config}.py` and Rust `config/identity.rs` to record PP layout, recovery policy and restart parameters. Keep `replace_delay_s` / `refstats_key` on the physical slot exposure clock. For PP, a replacement becomes exposed when billable, so its slot-delay approximation uses provisioning and pending up to that point. Record replica outage separately through load, init and join. Include the PP layout and recovery pins in PP run identity and retain the sizing commit and binary pins.

## 8. Validation

1. **Identity:** pp = 1 through the new code paths is byte-identical to today (regression).
2. **Pricer decomposition:** for each kept tuple, T_spec(pp = P) − T_spec(pp = 1) equals AISim's P2P formula (§3.1) to 1e-9. This confirms the layer-count invariance that §3.2 relies on.
3. **Round formula vs. a reference pipeline:** a ~100-line discrete-event model of P stages with vLLM's depth-P batch queue, random micro-batch mixes and hop times. Pre-registered tolerance: R within 10% at p50 and within 25% at p95 of per-request token intervals. If it fails, escalate to Option B.
4. **Closed forms:** for closed-loop decode streams, TPOT = R; the burst → baseline transition changes x exactly at t_burst.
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
| Headline timing and runner | Pin vLLM 0.32 V1, sync scheduling, depth P. Keep §3 and use it in headline results only if the reference-pipeline tolerances in §8 pass. Keep equal stage compute with the labeled final-stage bias until per-op evidence warrants another model. |
| LPT and the per-batch cap | Keep the round model for review. A 2 × 10-token round with three 6-token chunks fits the round budget but cannot fit in two 10-token batches. Include this and skewed prompt mixes in §8. Compare to the V1 reference with a hard per-batch cap. If it materially changes intervals or feasibility, agree on cap-aware admission (defer a chunk before allocating its KV) before headline use. |
| Hops and burst credits | Use the catalog burst-to-baseline schedule. Sweep hop latency as in §3 and show audited sustained burst as a sensitivity. Revisit the default with provider credit measurements. Before subtracting current flow occupancy, specify wake-up and repricing for saturated NICs so a frozen zero rate cannot strand a round. |
| vLLM restart evidence | Default `pp_restart_s = 60` after weight loading (30/120 s sensitivity). Measure the pinned executor's rendezvous, init and graph capture separately from reload. Use remote reload in the baseline until local checkpoint residence and reload time are measured. Mark restart-sensitive results accordingly. |
| SpotServe milestone | Ship post-loss survivor re-shard and committed-token replay as the first opt-in policy. Add grace-period KV recovery after per-leg abort and memory-budget tests pass. Start with validated dense-model layouts. |
| Transport and policy combinations | Enable NIXL PP prefill to PP1 decode for verified compatible KV layouts. Keep PP decode migration under SpotServe-style context switching until a named PP-capable deployment is verified. Start with same-market groups and generic booted standbys. Defer PP OPF until replica-aware deficits are available. |
| Large-model coverage | Require model-specific stage byte accounting, intermediate tensor widths (including DeepSeek-V4 hyper-connections), and usable AISim coverage before enabling each tuple. Start validation with Llama-70B and keep intra-node PP, wide EP and CP combinations out of this release. |
