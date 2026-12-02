# Design: multi-instance replicas with pipeline parallelism (PP)

Status: **draft v1 for adversarial review.** Replaces arch.md §8.8 Option A (heuristic bracket) with a V1-faithful "micro-batch round" model. Patch 9 in §11.2 is re-scoped by §4.

- **Inputs:**
  - arch.md §8.5–§8.8, §11.2;
  - docs/design/search-v3.md §3.9;
  - scratchpad `research-mtp-kvtier.md` part C;
  - scratchpad `research-sail-search.md` (audit item: PP rejected at `tools/planner/feasibility.py:85-86` and `spotlab/src/driver/config.rs:1112-1113`).

## 1. Goal and scope

Serve models whose weights exceed one cheap instance (Llama-3.1-70B BF16/FP8, Qwen3-235B-A22B-FP8, DeepSeek-V4-Flash) on **P instances per replica**. Each instance is one pipeline stage running TP = its GPU count.

- **Target shapes:** 1-GPU g6e/g7e.{2,4,8}xlarge, 4-GPU g6e.12xlarge, and 2× p5-class for the largest models.
- **Role-level only:** every stage has the same instance type and TP; layers are split the way vLLM splits them.
- **Non-goals:** heterogeneous stages, per-layer placement, cross-AZ replicas (§5), SpotServe-style re-parallelization (T3), and PP combined with DP-attention or speculative decoding (rejected in v1).

## 2. Reference semantics: vLLM 0.32 (V1 engine)

The task brief's "virtual engines" are **V0** semantics. V0 had one scheduler per virtual engine, and each scheduler took `num_gpu_blocks //= pipeline_parallel_size` ([v0.6.3 scheduler.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.6.3/vllm/core/scheduler.py)). V0 has since been removed. In 0.32 (V1):

1. **One scheduler, batch queue of depth P.** `EngineCore` owns one `Scheduler` and, with `max_concurrent_batches > 1`, runs `step_with_batch_queue`: it fills the queue first and blocks on the oldest batch only when the queue is full ([core.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/v1/engine/core.py)). `max_concurrent_batches` = `pp` (sync scheduling; async is disabled under PP with the V1 runner; the V2 runner uses `pp + 1`), and `max_in_flight_tokens` = that × `max_num_batched_tokens` ([config/vllm.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/config/vllm.py)).
2. **In-flight exclusion.** `num_computed_tokens` advances at schedule time, so each request advances **one token per pipeline cycle** and the running set splits into about P disjoint micro-batches. `max_num_seqs` caps the whole running set [arch §8.8; per-chunk pipelining of one prompt: U].
3. **One logical KV space, sized by the tightest rank:** "Change the num_blocks of each worker to the smallest among all workers" (`get_kv_cache_configs`, [kv_cache_utils.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/v1/core/kv_cache_utils.py)). Each stage stores only its own layers' KV.
4. **Layer split** ([`get_pp_indices`](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/distributed/utils.py)): ⌊L/P⌋ layers per stage, with the remainder going to stages −2, −3, … (never the last); `VLLM_PP_LAYER_PARTITION` overrides it. The embedding is on stage 0; the norm and `lm_head` are on the last stage ([llama.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/model_executor/models/llama.py)).
5. **Payload.** `IntermediateTensors{hidden_states, residual}` are **two** [tokens × hidden] BF16 tensors (llama.py). Each TP rank sends 1/tp of them over NCCL, and the receiver all-gathers over its TP group ([parallel_state.py](https://raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/distributed/parallel_state.py) `send_tensor_dict`).
6. **Failure.** No PP stage replacement exists: vLLM's elastic work resizes DP/EP only ([Elastic EP](https://vllm.ai/blog/2026-05-14-elastic-expert-parallelism)). A lost rank breaks the NCCL group, so every stage restarts and all KV is lost [U: absence of evidence; fault-tolerance RFC #30112 is open].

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

**Takeaway:** PP opens shapes that are **cheaper per GPU-hour** but **KV-thin at minimal P**. This is why the KV model must be V1's shared pool (rejecting M1) and why the planner tries P_min and P_min + 1 (§7).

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
- **Mean activation traffic is small:** about 2.3 k tok/s × 32 KB ≈ 0.6 Gb/s, far below the 5 Gb/s baseline. Real AWS burst credits would therefore stay topped up.
- arch §8.6's CORE rule ("ignore credit refill") would pin PP replicas to baseline after 5 minutes, which is **strongly pessimistic** for exactly the small-instance shapes PP is for.
- **Decision needed:**
  - Default proposed: hops use the burst rate.
  - A token-bucket audit (bytes per instance over time vs. AWS credit accrual) is recorded per run, and a run is flagged if the bucket would have emptied.
  - Pessimistic sensitivity: baseline.

### 5.3 Contention

- **Activations are priced inline, not as flows.** This keeps arch §8.6's "PP activations: not flows". The rate is frozen at pass start as:
  - the current NIC capacity,
  - minus a max-min share already taken by active driver/IL flows on that member's NIC (read through `Engine::memory()`, patch 6) [T2; CORE uses the free NIC].
- **Reverse direction:** activations do not slow other flows; at ≤ 1 Gb/s mean this is labeled. Weight loads never overlap activations, because the replica is down while any member loads.

### 5.4 Placement

- All members of a replica are in **one AZ and one cluster placement group**, drawn from the same capacity pool (type, AZ).
- EFA cannot cross AZs, and no system splits a replica across AZs (research C1).
- Placement-group insufficient-capacity errors are not modeled [U]. The member replacement is placed in the same group.

## 6. IL and driver implementation

### 6.1 How IL represents replicas today

- **`ClusterSpec`** (`src/config/topology.rs:19-43`) is a pool of `num_workers` identical replicas with `ParallelConfig{tp, ep, dp_attention}` (`src/config/parallel.rs:31-44`); `pp` does not exist.
- **A replica wider than a node** is already one graph worker on one node index that "pools their node-scoped stores" (`src/kv_cache/graph.rs:497-503, 522`). However:
  - `next_node()` returns max(node_of) + 1 (`graph.rs:615-617`), and the build loop advances `node_base` by workers, not by nodes (`graph.rs:504`). A k-node replica therefore reserves one index.
  - The NIC is ensured only for that node (`graph.rs:531-537`).
- **One batch in flight per worker:** `worker_busy` (`src/simulation/engine.rs:1038-1040`). A′ needs no change here: one round is one pass.
- **Pricer interface:** `StepPricer::step_time_s(&[RankBatch])` (`src/compute/pricer.rs:100-107`). `RankBatch::per_rank(batch, tokens, rank_of)` (`pricer.rs:58`) already splits a pass by a caller-supplied assignment (patch 2b).
- **Driver:** `Inst.workers` lists the IL replicas per instance (`spotlab/src/driver/instances.rs:31-32`); `RoleConfig.pp` exists but is rejected (`config.rs:555, 1112-1113`).

### 6.2 Patch 9 (re-scoped)

| # | Change | Size |
|---|---|---|
| 9a | `ParallelConfig.pp` (default 1). `graph_workers` GPUs = tp·pp; nodes_per_worker uses it. `validate`: pp > 1 requires `dp_attention = false`, a pricer, and `kv_cache_capacity > 0`. Fix the node-index reservation (`next_node` / `node_base` advance by nodes_per_worker). | ~40 LOC |
| 9b | With pp > 1, `ComputeEngine::step_cost_ranked` (`src/compute/engine.rs:302`) builds the P micro-batches with an LPT `rank_of` and calls the pricer with P entries. The pricer knows it is a PP pricer, so no new flag is needed. | ~40 LOC |
| 9c | `Endpoint::Member(worker, k)` plus a NIC per member, with capacities from the member's instance type. Driver weight loads target the member. P/D hand-off and migration of a PP worker use the replica's aggregate NIC = Σ members, since stages transfer their KV slices in parallel [labeled approximation]. | ~80 LOC |
| 9d [T2] | `suspend_worker(w)` / `resume_worker(w, t)`: fail requests as kill does (progress kept, patches 11/12) but keep freed prefix-cache blocks, for the `kept_prefix` flag (§6.3). | ~100 LOC |
| S1 | spotlab `PpPricer` wrapping `AisimPricer` (§3.2), a link-rate table updated by the driver at NIC-capacity events (arch §8.2 step 4), and hop audit counters. | ~150 LOC |
| S2 | Driver replica groups (§6.3) | ~300 LOC |
| S3 | `compile_spec.py`/coverage: per-stage memory filter; record `pp` in candidates. | small |

**Effort:** ≈ 3–4 d including tests, versus arch's prerequisite + A at 1–1.5 d. The extra buys V1-faithful KV and TPOT.

### 6.3 Replica groups, kills and restarts (driver)

- **Groups.** A PP replica is a `ReplicaGroup { worker, members: [InstanceId; P], stage_of }`. Each member `Inst.workers` contains the group's single IL worker, and the driver keeps an instance → (worker, k) map. arch §8.1's "exactly one IL node per instance" becomes "one IL node per replica group, one member NIC per instance".
- **Notice to any member:** `drain_worker` + `take_unstarted` on the whole replica, then `on_notice(group)`. The other members are marked `group_noticed`; they are not refund-eligible.
- **Kill of any member:**
  1. `kill_worker` on the replica. In-flight requests fail with progress kept (patches 1/11/12), and the round rolls back.
  2. Survivors become **`Orphaned`**: running, billed, not serving.
  3. **A partial replica is worthless.** The missing layers cannot be served, and re-sharding among survivors is SpotServe-style T3.
- **Restore (`pp_restore = replace_member`, the default).**
  - Launch one replacement in the same pool and placement group (availability model): boot, then a stage weight-load flow of W_s bytes on `Member(new, k)`. Meanwhile the survivors pay `pp_restart_s` (vLLM engine restart: local weight reload, init, CUDA graphs; swept 30–120 s [U]). The group is ready at max(replacement loaded + init, kill + `pp_restart_s`).
  - Then `add_worker_at(pool, FreshNode, None)` → `join_worker_at`.
  - **KV is lost** (`pp_kv_on_restore = lost`, vLLM-faithful). `kept_prefix` (patch 9d) is a labeled upper bound for a hypothetical hot-swap engine, and it also skips the survivors' re-init.
- **Alternatives:** `relaunch_group` (terminate the survivors and launch P new instances); `orphan_timeout_s` (terminate the survivors when no replacement can be launched).
- **Billing** is per instance. Orphan time is its own §7.1 bill category, "PP orphan".

### 6.4 Policies at replica granularity

| Policy | PP behavior |
|---|---|
| Drain | The replica serves until the member's kill. |
| Replay | At notice, kill the replica's IL worker. All members keep running until the provider kill (one member), or are terminated by the user (the others, at the policy's choice). |
| Overprovision/standby | Standby counts **instances**. A generic standby (same type, same placement group, booted, no weights) can replace any stage: promotion = stage weight load + restart. Stage-pinned standby (weights resident) saves the load but covers one stage; it is a parameter. `replace_at = notice` uses the 2-min notice to preload the stage, so only `pp_restart_s` remains. |
| Migration (patch 8) | Destination: another replica of the pool. Bytes are unchanged (whole-sequence KV). The path is the aggregate NIC (9c): P parallel stage-to-stage slices. |
| [T2] peer load | The same stage of another replica holds identical weights, so the stage can be loaded from that peer at the placement-group NIC rate instead of S3. |

**Failure domain:** with per-instance hazard h, a PP replica fails at ≈ P·h. Under pool-correlated bulk events its members die together. Both effects come from the existing victim mapping, applied per member slot.

## 7. Planner

- **Shape** = (instance type, `tp` = GPUs per instance when pp > 1, `pp`, `ep` | tp within a stage, precision, `kv_dtype`). `dp_attention = false` and no speculative decoding when pp > 1.
- **`pp` axis:**
  - P_min(type) = the smallest P passing §4 at `max_model_len`;
  - search pp ∈ {1 if feasible, P_min, P_min + 1}, capped at `pp_max` (default 8) and at the layer count;
  - divisibility is not required (vLLM splits unevenly).
  - A larger P is dominated: it equals more replicas at P_min with a larger failure domain, so it is pruned, as in HTDYM.
- **Feasibility:** per-stage memory and KV (§4); TP divides heads and experts divide EP; silicon coverage of (model, GPU, tp, ep, pp = 1); all members in one pool.
- **Fleet:** instances = replicas × P. N_min bisection (search-v3 §3.5) steps by P. The spot fraction applies **per replica**: all members share a market. Mixed-market replicas are excluded as unrealistic.
- **Screen** (search-v3 §3.6): add "best PP shape per size class" to the kept classes, because PP shapes trade a lower $/GPU against a P× kill rate, which only eviction runs reveal.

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

1. **A′ vs. B.** Is the round model's TTFT bias ((P−1)·τ/2) and LPT partition acceptable for headline F-results? Or must B land before PP shapes enter the headline set? Proposed: A′ for the planner and sensitivity; headline only if §8.3 passes.
2. **Burst credits (§5.2).** Burst with audit (proposed) or baseline (arch's CORE rule)? This choice flips g6e.2xl PP shapes' TTFT by up to about 25% on prefill.
3. **Stage imbalance.** Should T_lm (lm_head) be priced as a separate last-stage term from AISim's op breakdown, if the runtime exposes per-op times, instead of the labeled ≤ 4% bias?
4. **`pp_restart_s` evidence.** We need measured vLLM multi-node restart times (Ray placement-group recreate + init + CUDA graphs). Without them, the sweep range 30–120 s dominates the kill-loss results for PP shapes.
5. **Hot-swap.** Should `kept_prefix` (9d) be built at all? No engine offers it.
6. **Intra-node PP** (TP4 × PP2 inside a PCIe g6e.48xl). The same mechanism works with link = host PCIe. Is it in scope, given arch §8.8's earlier exclusion?
7. **DeepSeek-V4.** The `pp_tensors` width under hyper-connections, and EP coverage inside small stages.
8. **Runner.** With the V2 model runner (queue depth P + 1), hops are partly hidden and R loses the (P−1)·x term. Which runner do we pin?
9. **Companion:** prefill context parallelism is in docs/design/cp.md.
