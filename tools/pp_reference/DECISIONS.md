# Interpretation decisions: PP stage-event reference

This reference is built from `docs/design/pp.md` (Draft v6) and the legacy scheduler on main (`src/scheduler/scheduler.rs`), without reading the Rust PP implementation. Where pp.md was silent or ambiguous I took the reading closest to vLLM 0.32 V1 (sync scheduling, RayExecutorV2, NCCL). A divergence between the Rust implementation and this list is what the gate should surface. Each entry says whether the Rust side must match it for the gate to be meaningful.

**FLAG** marks a point where pp.md is ambiguous, or seems to differ from vLLM 0.32. The owner or the package-3 implementer should check those first.

## Stage events (pp.md §3.2 "Pipeline")

- **D1. Serial stage workers.** Each stage processes submitted batches in FIFO order, as one serial sequence `[recv b] → compute b → [send b]`.
  - Stage 0 starts its next compute only after its previous send finishes.
  - A middle stage posts its next receive only after its previous send finishes.
  - The last stage receives again after its previous compute finishes.
  - A stage cannot compute batch k+1 while it is still sending batch k. This follows pp.md literally and matches the §8.3 "middle stage alternates receive and send" fixture. Must match.
- **D2. Hop fences.** A hop on boundary i starts at the first timestamp where stage i has finished computing batch k *and* stage i+1 is idle with batch k as its next batch.
  - Sender and receiver are both occupied for the hop.
  - The receiver's compute starts exactly at the hop's end.
  - The hop is timed `x = λ + wire_bytes / r(t_start)`, and the rate at hop start is held for the whole send.
  - A rate step due at exactly the hop start applies to that hop, because settle runs before start (pp.md §6.2).
  - Receive-side TP all-gather takes zero time (pp.md §3.2).
  - Must match.
- **D3. `r_link` is an input.** The reference takes `r_link` as an already-resolved bytes/s figure (optionally a step schedule). It does not derive `min(egress, ingress, single_flow × streams × TP)`. That derivation belongs to planner/driver config, and the gate should feed both sides the same resolved figure. Wire bytes are the sum over TP rank slices: `tensors × rows × hidden × dtype_bytes`, which assumes even slices.
- **D4. Shared stage timing.** The stage time is a shared analytic function, not AISim.
  - The options are `constant` (τ given directly), `table` (T by scheduled tokens) or `affine` (T = a + b·N + c·Σctx + d·seqs), with τ = T/P.
  - The table is piecewise-linear, clamped below its first point and extended along its last segment above.
  - The reference cannot call `AisimPricer`. For the workload gate, the Rust side must therefore run the PP path with the same injected stage-time function (package 2 already has an injected fixed-timing path). The alternative is to emit `T` per batch and compare only scheduling under timing taken from the trace.
  - **FLAG:** pp.md §8.3 says "driven by the same … timing inputs" and doesn't say which. I assumed an injected function.
- **D5. Zero overheads.** Scheduler CPU time, output processing and token delivery take zero time. A token's commit time is its batch's retirement time.
- **D6. Timestamp phases.** At each timestamp (pp.md §6.2) the order is:
  1. Complete: compute and hop completions, then retirements and commits.
  2. Settle: timeouts, then arrivals.
  3. Start: batch formation, then stage-0 computes and hops.
  4. Repeat while zero-duration completions remain at that timestamp.

  So results due at a cancellation timestamp commit first, and a batch can be submitted at the same instant a retirement frees its slot.

## Batch formation (pp.md §2.2, §3.2 "Budgets and eligibility")

- **D7. Refill triggers.** By default (`engine.loop = "spec"`) the scheduler forms batches whenever the FIFO has room and an arrival, retirement or cancellation has happened. It keeps forming until the FIFO is full or a formation comes back empty.
  - **FLAG (possible vLLM divergence).** vLLM 0.32 `EngineCore.step_with_batch_queue` *blocks on the oldest in-flight future* once a `schedule()` call returns no tokens or the queue is full. It drains the input queue only between steps, so an arrival during that block waits for the head batch to retire, which adds up to about one stage traversal of TTFT at low load.
  - pp.md §3.2 says "Refill on arrivals, retirements or KV release", so the spec reading is the default. `engine.loop = "block_on_head"` models the vLLM loop instead; the test `test_block_on_head_loop_defers_arrivals_until_retirement` shows the difference.
  - Not modelled: in vLLM the empty no-work future also occupies a queue slot until it is popped.
- **D8. Two budgets.** `max_num_batched_tokens` (input) and `max_num_scheduled_tokens` are separate per-batch budgets, and every token draws one from each. The effective cap is therefore their minimum.
  - **FLAG:** as written in pp.md the input budget is redundant. If vLLM 0.32 charges something to only one of them (encoder inputs, spec tokens), that isn't modelled.
- **D9. Prefill threshold.** `long_prefill_token_threshold` applies when it is greater than 0 and `len(running) + len(waiting) > 1`, counted once at the start of batch formation, before any preemptions in that formation. It clips every request's new tokens, running or waiting; decodes are 1 token and unaffected. Cancelled and rejected requests aren't counted.
- **D10. Eligibility.** A request's eligible tokens are `prompt + committed_outputs − scheduled_frontier` (sync scheduling, so there are no output placeholders).
  - Prompt chunks become eligible as soon as earlier chunks are *submitted*.
  - A token is sampled only by the entry whose end equals the known-token count. Partial-prefill samples are discarded.
  - After a sampled token commits, the next decode becomes eligible at that retirement.
- **D11. Running pass.** Running requests are visited in admission (FCFS) order, and those with no eligible tokens are skipped. A request appears at most once per batch.
- **D12. Waiting pass.** The waiting pass is FCFS with head-of-line blocking: the first request that fails the KV gate ends the pass, as in the legacy scheduler. `max_num_seqs` counts admitted (running) requests.
- **D13. Graph dispatch.**
  - *Uniform decode* follows vLLM's rule: every entry has exactly 1 scheduled token, whatever its prefill/decode label. A 1-token prefill chunk mixed with decodes still counts as uniform.
  - `full_and_piecewise` and `piecewise` pad *any* batch of N ≤ max capture size to the smallest capture size ≥ N. `full_decode_only` pads only uniform batches. Above the largest capture size the batch runs eager with N rows.
  - One capture-size list is used for both FULL and PIECEWISE. vLLM can cap FULL decode sizes separately; that isn't modelled.
- **D14. Entry labels.** An entry is labelled `decode` when it has 1 token and starts at or past the prompt length, and `prefill` otherwise. The label only appears in traces; timing does not use it.

## KV (pp.md §3.2 "KV pressure", §4)

- **D15. Block pool.** The block pool behaves like vLLM's `BlockPool`.
  - There is a single LRU free queue. Released blocks are appended in reverse request order, so a request's tail block is evicted first.
  - Allocation pops from the head and evicts any cached hash.
  - A prefix hit on a free cached block removes it from the queue. "Free" includes reclaimable cached blocks.
- **D16. Prefix publication and hits.**
  - Full blocks are published only for *committed* positions, at retirement.
  - A hit is the longest published run from block 0, cut to the block-aligned `min(hit, known − 1)`.
  - Hit tokens count as both scheduled and committed at admission.
  - Block identity is a shared `prefix.id` for blocks wholly inside `prefix.len`; beyond that it is per request. A request's own committed blocks are therefore reusable when it is recomputed after preemption, as vLLM does.
  - When two blocks have the same hash, the first one keeps it.
- **D17. Full-sequence admission.** Admission uses `admission = "full_sequence"`: a waiting request is admitted only if `blocks_for(max(chunk_end, known)) − hits ≤ free − hits_in_free_queue`. Only the chunk's blocks are allocated, following the legacy scheduler's `FullSequence` gate.
- **D18. Growth, preemption and stall.**
  - A running request that needs `k` more blocks than are free makes the scheduler look at the FCFS running tail.
  - If the tail has no in-flight entry (it is unpinned) and has not been selected in this batch, the tail is preempted. That may be the request itself. The tail's blocks are released, its frontiers reset, its committed output kept, and it is requeued at the waiting head.
  - Otherwise formation *stalls*: the batch stops growing, whatever was selected is submitted, and no waiting admission happens. Running requests later in the order are not visited either, even ones that would need no blocks.
  - A batch that preempted or stalled admits nothing from the waiting queue.
  - **FLAG (labelled conservative rule).** vLLM 0.32 has no pinning; it would preempt a request with in-flight work. In the saturated workload this rule produces stall events, and a deeper queue (Q = P+1) cuts mean FIFO depth from 3.4 to 2.0 at equal throughput.
- **D19. Pins.** Pins are tracked per request: a request with any in-flight entry cannot be preempted. Each entry records `pinned_blocks = blocks_for(start + count)` (its read and write blocks) for the trace. This is equivalent to per-block pin counts because preemption is the only path that releases a live request's blocks.
- **D20. Cancellation (timeouts).**
  - The request leaves `running`/`waiting` immediately and its `max_num_seqs` slot is freed.
  - Its in-flight entries keep their compute and hop timing.
  - At their retirement those entries publish nothing and commit no tokens; the request's blocks are released after the last one retires.
  - Positions committed *before* the cancel stay published.
  - The P/D handoff path is out of scope (aggregated only).
- **D21. Finishing.** A request finishes at the retirement that commits its last output token. Its blocks are released in the same complete phase, before formation at that timestamp.
- **D22. Rejection.** A request with `prompt + output > max_model_len`, or whose full sequence needs more blocks than the KV capacity, is rejected at arrival. The legacy scheduler rejects contexts larger than the cache; using `prompt + output` rather than the prompt alone is my choice, and it avoids preemption livelock.

## Workloads and gate (pp.md §8.3 bullets)

- **D23. Paired per-request errors.** The gate statistic is computed on paired, per-request errors.
  - For TTFT this is `|sim − ref| / ref` per request; for ITL it is per (request, token index).
  - p50 must be ≤ 10% and p95 ≤ 25%.
  - A request or token present in one trace but missing from the other fails the stratum.
  - Long-prompt TTFT (prompt ≥ `long_prompt_tokens`, default 262,144) is a separate stratum, and non-long TTFT excludes those prompts.
  - Relative errors of the p50/p95 *distribution quantiles* are reported but not gated.
  - **FLAG:** "absolute relative error at p50/p95" could mean either; the paired reading is stricter.
- **D24. Closed loop.** A client issues its next request `think_s` after the previous one finishes, is cancelled or is rejected. The Rust side needs the same rule, or it should replay the reference's realized arrivals, which are in the `request` records.
- **D25. Workload timing.** Workload timing and link numbers in `workloads.base()` are illustrative and shared, not calibrated:
  - a Llama-70B-class affine T(b);
  - the g6e.2xlarge burst link at 2.5 GB/s with λ = 100 µs;
  - vLLM's default capture sizes up to 512.

  The `link_bound` case swaps in a fast stage on a 5 MB/s link so that x > P·τ for every batch.
- **D26. Q = P+1.** Q defaults to P. The Q = P+1 depth-only sensitivity is `workloads --Q-plus-one`, with the same eligibility rules (no async output placeholders).

## Not modelled

These are out of scope for the reference: generation fences, failures, replay attempts, handoffs, async scheduling placeholders, speculative decoding, `max_num_partial_prefills`, hybrid/MLA KV formats, stage imbalance, NIC contention and burst-credit accounting. Network rates are given as a step schedule only.
