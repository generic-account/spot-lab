# Interpretation decisions: PP stage-event reference

This reference is built from `docs/design/pp.md`, including the §3.3 amendments (commit bfd50ae), and the legacy scheduler on main (`src/scheduler/scheduler.rs`). It was written without reading the Rust PP implementation. Where pp.md was silent I took the reading closest to vLLM v0.32.0. A divergence between the Rust implementation and this list is what the gate should surface.

Source citations are to vLLM v0.32.0, as given in pp.md §3.3; `scheduler.py` is `vllm/v1/core/sched/scheduler.py`.

- **Superseded:** an entry marked *Superseded (§3.3 Ax)* reverses what the first version of this reference did.
- **FLAG:** ambiguous, or still open.

## Runner mode

- **D0. Sync V1, Q = P (§3.3 A0).** The reference models the sync V1 runner (`VLLM_USE_V2_MODEL_RUNNER=0`), which is what pp.md §2 pins and labels as non-stock. Output placeholders are not modelled. Stock 0.32 runs async V2 with `Q = P + 1`, where a decode becomes eligible again at `current_step + P`. That mode is a follow-up. `workloads --Q-plus-one` changes only the depth, with sync eligibility. It is not the async mode.

## Stage events (pp.md §3.2 "Pipeline")

- **D1. Serial stage workers.** Each stage runs `[recv b] → compute b → [send b]` serially, in FIFO order.
  - Stage 0 starts its next compute only after its previous send finishes.
  - A middle stage posts its next receive only after its previous send finishes.
  - The last stage can receive again once its previous compute finishes.
  - This matches the §8.3 "middle stage alternates receive and send" fixture.
- **D2. Hop fences and timing.**
  - A hop on boundary i starts when stage i has finished computing batch k *and* stage i+1 is idle with k as its next batch. Both stages stay occupied for the hop, and the receiver's compute starts at the hop's end.
  - Hop time is `x = λ + wire_bytes / r(t_start)`, with the rate held for the whole hop.
  - A rate step due exactly at the hop start applies to that hop, because settle runs before start (§6.2).
  - The receive-side TP all-gather takes zero time.
- **D3. Resolved link rate.** `r_link` is an input, already resolved and in bytes/s (optionally a step schedule). The `min(egress, ingress, single_flow × streams × TP)` derivation belongs to config, and both sides should be fed the same figure. Wire bytes are `tensors × rows × hidden × dtype_bytes`, summed over even TP rank slices.
- **D4. Shared stage-time function.** Stage time comes from a shared analytic function, with τ = T/P:
  - `constant`;
  - `table` (T by scheduled tokens, piecewise-linear, clamped below and extended above);
  - `affine`.

  The reference cannot call `AisimPricer`, so the Rust side must run the gate with the same injected function. **FLAG:** pp.md §8.3 says "the same … timing inputs" without naming them.
- **D5. Zero overheads.** Scheduling and output processing take no time, and a token commits at its batch's retirement. **Unverified (§3.3):** whether `RayExecutorV2` returns empty-batch futures instantly. The reference assumes it does.
- **D6. Timestamp phases.** Each timestamp runs, in order:
  1. Complete: hop and compute completions, retirements and commits.
  2. Settle: timeouts, then arrivals.
  3. Start: engine loop, then stage-0 computes, receiver computes whose inbound hop completed, and hops.

  This repeats while zero-duration completions remain at that timestamp (§6.2). *Superseded (gate review, Dec 5):* a hop completion used to start the receiver's compute inside the complete phase, so with τ = 0 a batch could retire and commit before a cancellation tied at that timestamp. A hop completion now only marks the receiver ready; its compute starts in the start phase, at the same simulation time, after timeouts settle (as the Rust engine does).

## Engine loop

- **D7. Default loop is `vllm` (§3.3 A1; `core.py:698-811`, `1547-1616`).** *Superseded (§3.3 A1).* This models `EngineCore.step_with_batch_queue`.
  1. While unblocked and requests exist (`running` or `waiting`), schedule a batch.
  2. A non-empty batch is submitted. If the queue still has room and its oldest entry is not done, schedule again.
  3. An empty schedule pushes a zero-duration queue entry (`_Empty`), which takes a FIFO slot (logged as `empty_slot`).
  4. The engine then "pops the oldest entry". An empty oldest entry is done at once, so it is popped and the loop goes back to step 1. A real batch blocks the engine until it retires. Arrivals and timeouts during the block are processed (§6.2 settle) but cannot be scheduled until that retirement.
  5. If nothing is schedulable and no real batch is in flight, vLLM would busy-spin; the reference instead idles until the next external event.

  The queue holds at most Q entries, counting empties. FIFO depth in the summary counts only real batches. `engine.loop = "refill_on_events"` keeps the pre-amendment §3.2 loop (refill on arrival, retirement or cancel; no blocking; no empty entries) as a sensitivity.

## Batch formation (pp.md §2.2, §3.2, §3.3)

- **D8. Two budgets.** `max_num_batched_tokens` and `max_num_scheduled_tokens` are separate budgets, and each token draws one from both, so the effective cap is their minimum. §3.3 confirms the two are identical without speculative decoding.
- **D9. Threshold.** `long_prefill_token_threshold` is applied when it is > 0 and `num_running + num_waiting > 1`, counted once per formation before that formation's preemptions (`schedule()`: `num_eligible_reqs = num_running + num_waiting`). It clips every request in both passes. The adaptive threshold is off.
- **D10. Eligibility and sampling.**
  - Eligible tokens are `num_tokens − scheduled_frontier`, where `num_tokens` is the prompt plus delivered output.
  - An entry samples a token only if, when it was scheduled, it reached the last known position. This mirrors the runner discarding partial-prefill samples by comparing the scheduled length with `num_tokens`.
  - A sampled token is delivered at retirement.
- **D11. Running pass (§3.3 A2; `scheduler.py:755-770`).**
  - Running requests are visited in FCFS order.
  - A request with `num_new_tokens == 0` (its work is in flight) is skipped, and later requests are still scheduled.
  - A request appears at most once per batch.
  - *Superseded:* the earlier pinned-tail stall is removed.
- **D12. Waiting pass.**
  - It runs only if no preemption happened in this formation (`scheduler.py:900`).
  - It is FCFS. The first request that fails the KV gate ends the pass.
  - A request with stale output still in flight is *skipped* (`skip_request`, then `continue`, `scheduler.py:934-938`). It keeps its place at the head, and requests behind it can still be admitted.
  - `max_num_seqs` counts running requests.
- **D13. Graph dispatch (§3.3 "Unchanged").** Let N be the scheduled tokens. Uniform decode means every entry has exactly 1 token (qlen = 1). The padded size is the smallest capture size ≥ N.
  - **FULL:** uniform decode, in mode `full_and_piecewise` or `full_decode_only`, when the padded size is ≤ `max_num_seqs · qlen`.
  - **PIECEWISE:** otherwise, in mode `full_and_piecewise` or `piecewise`, up to the max capture size.
  - **Eager:** with N rows, above the max capture size or when no mode applies. `full_decode_only` without a FULL key falls back to eager.
  - The default max capture size is `min(2·max_num_seqs·qlen, 512)`, capped at `max_num_batched_tokens`. On Blackwell it is 1024; pass `cudagraph.max_capture_size` explicitly.
  - Default capture sizes follow vLLM's list `[1, 2, 4] + range(8, 256, 8) + range(256, max+1, 16)`, filtered to the max capture size. An explicit list is filtered the same way. A single list serves both FULL and PIECEWISE.
- **D14. Entry labels.** `kind` is `decode` when an entry has 1 token and starts at or past the prompt length, and `prefill` otherwise. It is only a label. The invariant checker checks the sampled-token dependency directly: every scheduled position must be known at submit time.

## KV (pp.md §3.2 "KV pressure", §3.3 A3–A5, §4)

- **D15. Block pool (§3.3 A4).** The block pool behaves like vLLM's `BlockPool`. Allocation pops from the head of one free queue and evicts any cached hash.
  - A freed *hashed* block joins the LRU tail; a request's blocks are freed in reverse order, so its tail block is evicted first.
  - A freed *unhashed* block goes to the head and is reused first.
  - A hit on a free cached block removes it from the queue.
  - "Free" counts every unreferenced block.
- **D16. Schedule-time publication (§3.3 A4; `kv_cache_manager.py:604-616`).** *Superseded (§3.3 A4).*
  - When an entry is scheduled, full blocks up to `min(computed + scheduled, num_tokens)` are published. Another request can therefore hit blocks whose batch is still in flight, including later in the same formation.
  - Hits are capped at `num_tokens − 1` and block-aligned, and hit tokens count as computed.
  - Block identity is a shared `prefix.id` inside `prefix.len`, and per-request beyond it, so a preempted request can hit its own surviving blocks.
  - When two blocks have the same hash, the first one keeps it.
- **D17. Full-sequence admission.** A waiting request is admitted only if `blocks_for(request.num_tokens) − hits ≤ free − hits_in_free_queue`. `num_tokens` is the prompt plus delivered output, as in vLLM's `allocate_slots(..., full_sequence_must_fit=True)`. Only the chunk's blocks are allocated. (Earlier versions computed `max(chunk_end, num_tokens)`, which is the same value since `chunk_end ≤ num_tokens`. The code now uses `num_tokens` directly.)
- **D18. Preemption (§3.3 A3; `scheduler.py:771-848`, `1571-1620`).** *Superseded (§3.3 A3).*
  1. On allocation failure, preempt the FCFS tail (`running.pop()`), whether or not it has work in flight.
  2. Free the victim's blocks immediately, reset its computed tokens to 0, and requeue it at the waiting head with its delivered output kept. Its in-flight entries become *stale*: the reference bumps the request's `gen`, and entries from an older `gen` are stale.
  3. Stale entries keep their compute and hop timing. At retirement a stale entry whose schedule-time `samples` flag is set still delivers its token, and the stop check applies. This is non-drop mode: `_update_request_with_output` runs for stale output when `drop_stale_output` is false, and it is false without a KV connector.
  4. Re-admission waits until the stale count reaches zero (D12).
  5. If the victim is the request being grown, the running pass ends.
  6. Any preemption skips the waiting pass.
- **D19. No pins.** *Superseded (§3.3 A3).* There are no pins. **FLAG:** the §3.2 "KV pressure" bullet still contains "An entry pins its read and write blocks until retirement or fenced teardown", which contradicts "There are no pins" in the same bullet and in §3.3. The reference follows §3.3. vLLM defers block frees only when `defer_block_free` is set (an async KV connector, `_request_blocks_can_be_freed`). That doesn't apply to aggregated PP without a connector, but it matters for a P/D connector.
- **D20. Cancellation (§3.3 A5; `scheduler.py:2699-2744`).** *Superseded (§3.3 A5).*
  - At the timeout, the request leaves `running`/`waiting` and its blocks are freed.
  - Its in-flight entries keep their timing, and their outputs are ignored: no tokens, progress or completion.
  - Anything published at schedule time before the cancel stays cached.
  - **FLAG:** the §8.3 timeout row still says "pin release at retirement". The reference follows A5, with blocks freed at cancel.
  - Handoff paths are out of scope (aggregated only).
- **D21. Finishing.** A request finishes when a delivery reaches its output target. That delivery may come from a live or a stale entry; a preempted request can finish from waiting. Its blocks are released in the complete phase.
- **D22. Rejection and length stop (revised Dec 6, cleanup w2).** With a `max_model_len`, a request is rejected at arrival when its prompt is `max_model_len` or more, or when `min(prompt + output, max_model_len − 1)` positions exceed the KV capacity (the length stop bounds the positions at `max_model_len − 1`; review w3); a delivered token that brings prompt + output to `max_model_len` finishes it (`length_capped`; vLLM `check_stop`). This holds under both runners: the trace output is the EOS position under vLLM's default `max_tokens = max_model_len − prompt`, as the Rust side serves it. (Sync used to reject `prompt + output > max_model_len`; gate specs serve at the KV capacity, so only requests longer than it change.) Without a `max_model_len`, only the KV check applies. The legacy gate serves the reference at the legacy run's `max_seq_len`.

## Workloads and gate (pp.md §8.3 bullets)

- **D23. Gate statistic.** The gate uses paired, per-request absolute relative errors.
  - TTFT is paired per request; ITL is paired per (request, token index).
  - The thresholds are p50 ≤ 10% and p95 ≤ 25%.
  - An item missing on one side fails the stratum.
  - Long-prompt TTFT is a separate stratum.
  - Errors of the distribution quantiles are reported but not gated.
  - **FLAG:** this is the stricter reading of pp.md's wording.
- **D24. Closed loop.** A client's next request comes `think_s` after the previous one finishes, is cancelled or is rejected.
- **D25. Shared workload numbers.** Workload timing and link numbers are illustrative and shared:
  - a Llama-70B-class affine T(b);
  - 2.5 GB/s and 100 µs;
  - vLLM's default capture sizes.

  `link_bound` uses a fast stage on a 5 MB/s link, so that x > P·τ for every batch.
- **D26. Defaults.** Q defaults to P and the engine loop defaults to `vllm`. The Q = P+1 depth-only run is `workloads --Q-plus-one` (see D0).

## Legacy (P = 1) gate (`legacy_gate.py`)

- **D27. Legacy mode is a configuration, not a code path.** P = 1, Q = 1, no hops (`link_rate_Bps = null`, eager dispatch), `engine.loop = "vllm"`. With Q = 1 the engine schedules, submits, blocks until the batch retires, and schedules again: one synchronous vLLM 0.32 engine (§3.3 A1). Every scheduler rule (skip-not-stall, tail preemption, schedule-time publication, the `num_tokens − 1` hit cap, free at cancel, both budgets and the threshold) is unchanged.
- **D28. `stage_time.kind = "il_roofline"` (timing input only).** `T = max(floor_s, per_token_s · N) + per_ctx_s · Σ_e (start_e + ⌈count_e / 2⌉)`. This is IL's roofline (`src/compute/engine.rs`) for a dense BF16 model with an fp8 attention stream on hardware with `flops_fp8 = 1e30`, TP1, no fabric. The weight stream is `max(N · 2A / R, W / bw)`; the attention stream is one KV read per entry at its mean causal context. It lets the legacy path, which takes no injected timing function, price batches identically from a hardware file (`legacy_gate.py`).
- **D29. Explicit block identities (input only).** An arrival may carry `block_hashes`: one opaque identity per full prompt KV block, block 0 first. Blocks past the list use the prefix / per-request rule (D16). `legacy_gate.py` writes the identities legacy hashes (`spotlab/src/workload/blocks.rs`: source block id and offset), so prefix hits are shared on both sides, including the Mooncake trace's tree-shaped reuse. The publication and hit rules are unchanged.
- **D30. `legacy_quirks` (diagnostic only, default off).** It emulates four legacy IL behaviours that differ from vLLM 0.32. It is used to attribute legacy-gate residues, never as the reference:
  - `threshold_always`: the threshold clips prefill even when only one request is eligible (vLLM: only when `num_running + num_waiting > 1`, `scheduler.py` `schedule()`).
  - `prompt_hashes_only`: output blocks are never hashed (vLLM hashes full output blocks too).
  - `publish_partial_prompt_blocks`: every allocated prompt block is published at schedule time, full or not (vLLM caches `⌊min(computed + scheduled, num_tokens) / bs⌋` full blocks).
  - `hit_cap_prompt`: hits are capped at `prompt − 1` (vLLM: `num_tokens − 1`).

## Per-stage timing

- **D31. `stage_split` (pp.md §3.3 A7).** Optional `{"layers": [n_s], "extras_s": [e_s]}`, one entry per stage. Stage `s` computes for `tau_s = (n_s / L)·(T − E) + e_s` with `L = Σ n_s` and `E = Σ e_s`, written from the pp.md formula. When `T < E` the stage times are `T·e_s / E` (the layers get nothing; pp.md states this pro-rata rule for injected analytic traversals). Absent: every stage takes `T/P`. Batches carry `stage_tau`; `tau` stays `T/P`. The gate driver (`gate_run.py --stage-timing`) passes the same layers (from the solved layout) and extras to both sides.

## Async V2 runner

- **D32. `pipeline.runner = "async_v2"` (pp.md §3.3 A8), written from the A8 text.** `Q` defaults to (and must be) `P + 1`; `pipeline.async_stop = "eos" | "max_tokens"` (default `eos`; async only). The sync runner is unchanged, and `Q = P + 1` with `runner = "sync_v1"` is the depth-only sensitivity.
  - **Steps.** Each scheduler call (the async engine loop calls the scheduler only while requests exist or finished/aborted ids are pending) increments a step counter; batches carry `step`. A finish or cancellation sets a pending flag that the next schedule clears, so it causes one more (possibly zero-row) cleanup step (revised Dec 6, vLLM `has_requests()` counts `finished_req_ids`).
  - **Placeholders.** An entry that samples (its end reaches `known + placeholders`) adds one placeholder to its request and sets the request's eligible step to `step + P`. The running pass schedules `known + placeholders − scheduled` new positions; it skips a request while `step < eligible_step`. The waiting pass has no step gate (the A8 text and vLLM put it in the running pass only).
  - **Stops (revised Dec 6).** The length cap is `min(output, max_model_len − prompt)` under `max_tokens` and `max_model_len − prompt` (vLLM's default `max_tokens`) under `eos`, where the output length is the EOS position below it. In both modes the running pass skips a request with placeholders once `scheduled + 2 − placeholders ≥ prompt + cap`, and clips its new positions at `max_model_len − 1 − scheduled` (`max_model_len` set). A delivered token that brings prompt + output to `max_model_len` finishes the request (`length_capped` in its record; vLLM `check_stop`), and a prompt of `max_model_len` or more is rejected at arrival (both runners since D22's revision). Under `eos` a decode formed for the placeholder after the final token's decode retires after the request finished: its output is ignored and its compute, hops and KV slot are wasted (0 or 1 per request; 0 when the EOS position meets the cap).
  - **Delivery.** A live sampled token removes one placeholder; a stale one (A3) does not. Preemption zeroes the placeholders and keeps the eligible step.
  - **Engine loop.** After a schedule the loop schedules again while the queue has room and (a batch was submitted or requests remain); an empty schedule is a zero-duration entry. An empty schedule with no batch in flight and no running request waiting for its step idles (only an external event can change it). Otherwise the loop pops a leading empty entry or blocks on the head batch.
  - **Sampled-token ring (revised Dec 6).** An entry is *needed* when it samples and is not a final prefill row (start below the admission's `prefill_len` = known tokens) with `prefill_len + 1 ≥ prompt + cap` (vLLM `compute_need_sampled_mask`). At the end of step `s`, the batch of step `s + 1 − P` (if any and not yet retired) is marked live when one of its needed entries belongs to a request that is running in the same attempt (not finished, cancelled or preempted). Every step consumes a ring slot, zero-row steps included, so stage 0 starts the batch of step `T` only after the latest live unretired batch of a step `≤ T − P` retired. The trace's `ring_dep` is that batch's seq, else null. Zero-time broadcast.
  - **Output-arrival caching (revised Dec 6).** When a live sampled token arrives for a running request (the state before the arrival), the request publishes the full blocks of its first `scheduled − placeholders` positions (after the decrement), as vLLM's async scheduler does; schedule-time publication is unchanged.
  - **Not modelled** (A8): the 1 ms empty-step sleep.

## Not modelled

These are out of scope:
- generation fences and failures;
- replay attempts;
- handoffs and deferred frees with KV connectors;
- drop-mode stale output (async V2 placeholders are D32);
- speculative decoding;
- `max_num_partial_prefills`;
- MLA and hybrid KV;
- NIC contention. (Stage imbalance from layers and end-stage extras is modelled since D31.)
