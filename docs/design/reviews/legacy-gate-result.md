# Legacy (non-pipelined, "PP1") serving gate: result

**Date:** 2026-12-05.
**Branch:** `legacy-gate` (from main `19292dc`).
**Burst run:** `b60b1e5605054ba684422ad6c11d5e20`, on a fresh `spotlab-run` built from `4fa1cc2` (sha256 `156fb43b…cac4e`).
**Driver:** `tools/pp_reference/legacy_gate.py`.
**Rust changes:** none.

## Verdict

**The legacy single-instance engine behind Stage 1 passes the §8.3 gate on every workload and Stage 1 trace case:**
- 4 Mooncake slices, 8 `workloads.py` cases × 3 seeds;
- TTFT, mean ITL (TPOT) and max-gap p50 ≤ 10 % and p95 ≤ 25 %;
- identical completion counts;
- throughput within 0.8 %.

**On the real Stage 1 trace the agreement is near-exact:** TTFT error p95 ≤ 9e-4, throughput error 0.

**Two small deterministic fixtures fail.** Both expose one new legacy bug, partial prompt-block publication.

**Every residue in every case is fully attributed.** A reference that emulates four identified legacy divergences matches legacy **exactly** on all 35 burst case runs, every request and every metric. The divergences are:

| # | Divergence | Class | Who matches vLLM 0.32 | Effect on Stage 1 |
|---|---|---|---|---|
| L1 | Partially computed prompt blocks are published at schedule time | (b) Rust bug, **new** | reference | negligible (TTFT p95 ≤ 9e-4) |
| L2 | Output blocks are never hashed | (b) known, logged in pp.md §9 | reference | negligible (≤ 1e-5 on the Stage 1 trace) |
| L3 | `long_prefill_token_threshold` is applied even to a lone request | (b) Rust divergence | reference | none: every stored run has threshold 0 |
| L4 | Prefix hits are capped at `prompt − 1`, not `num_tokens − 1` | (b) latent | reference (code; see (d) below) | none observed |

There are no adapter or input mismatches (a) and no reference bugs (c) left after the adapter was fixed.

## Method

### Same inputs on both sides

`legacy_gate.py` writes both inputs from one spec:
- a reference spec at P = 1, Q = 1, no hops, `engine.loop = "vllm"` (DECISIONS.md D27): one synchronous vLLM 0.32 engine with every §3.3 rule unchanged;
- a legacy `run.v2` config: `mode = "failure_free"`, one `g6e.xlarge` TP1 replica, `admission = "full_sequence"`, prefix caching on, FCFS, chunked prefill, the case's `max_num_batched_tokens` / `max_num_seqs` / threshold and explicit `kv_blocks`, no PP keys.

Legacy runs with `spotlab-run --outputs full` and `[runs] artifacts = { requests = "full" }`.

### Timing with no Rust hook

The legacy path takes no injected timing function. `[engine.scheduler.pipeline] analytic_traversal_s` exists only on the PP branches, and `--mode ff` requires an AISim spec. Without an AISim `spec`, however, legacy prices steps with IL's roofline on the hardware file named in `[engine] hardware`.

The gate uses:
- **Model:** dense BF16 with Llama-3.1-8B shapes, `attention_precision = "fp8"`, BF16 KV.
- **Hardware:** `flops_fp8 = 1e30`, no fabric, no memory stores.

With these, the roofline (`src/compute/engine.rs` `step_cost_ranked`) reduces to a closed form:

    T(b) = max(W/bw, N·2A/R_bf16) + (kv_bytes_per_pos/bw) · Σ_entries (start + ⌈count/2⌉)

The reference gets the same closed form as `stage_time.kind = "il_roofline"` (D28).

Two profiles:
- `l40s_8b` (L40S datasheet): T ≈ max(18.6 ms, 44 µs·N) + 0.15 µs·ctx. Used for the Mooncake slices and `link_bound`.
- `slow`: T ≈ max(0.16 s, 0.8 ms·N) + 1.3 µs·ctx, the `workloads.py` scale. Used for the other synthetic cases and the fixtures.

A smoke run reproduced the closed form to the last digit: a 100-token prompt has TTFT 0.0185955 s.

### Shared prefix identity

Legacy hashes a prompt's full KV block `m` from its source block `x = blocks[m // k]` and offset `m % k` (`spotlab/src/workload/blocks.rs`). The reference gets those identities as per-arrival `block_hashes` (D29), so the Mooncake trace's tree-shaped reuse is shared identically.

### Comparison

Legacy outputs carry per-request `ttft_s`, `tpot_s` (mean ITL), `max_gap_s` and `e2e_s`, but no per-token commit times. The ITL stratum is therefore paired per request on TPOT and on max gap, not per (request, token).
- **Gated:** TTFT, long-prompt TTFT, TPOT, max gap and completion counts.
- **Reported:** e2e, throughput (output tokens / (last completion − first arrival)) and the exact-match fraction (|err| ≤ 1e-6).

A per-token pairing would need one Rust addition, not made here: commit times (or the IL patch 11 commit list) written into `requests.jsonl.zst` at `requests = "full"`.

### Attribution

`legacy_quirks` (D30) is a diagnostic-only, default-off reference option that emulates L1–L4. Each case is gated twice: against the vLLM reference (the verdict) and against the quirk reference (attribution).

### Workloads

- **Fixtures:** 8 small P = 1 cases for the §3.3 rules.
- **`workloads.py`:** all 8 cases at P = 1, seeds 0–2.
- **Stage 1 Mooncake trace:** four slices of `mooncake-conversation.c131072`, each the first 400 requests (141 s of trace) with arrivals stretched to keep every prefix relation. All on the L40S profile:

| Slice | Stretch | Batch tier (tokens / seqs) | KV blocks | Regime |
|---|---|---|---|---|
| `mooncake_small_tier` | ×8 | small (2048 / 256) | 12,000 | loaded but stable |
| `mooncake_ge70_tier` | ×8 | ge70 (8192 / 1024) | 12,000 | loaded but stable |
| `mooncake_saturated` | ×4 | small (2048 / 256) | 12,000 | overloaded |
| `mooncake_kv_tight` | ×4 | small (2048 / 256) | 9,000 | overloaded, KV-tight |

## Per-case results (burst run, seed 0; seeds 1–2 below)

Errors are the paired absolute relative error, p50 / p95. "Exact" is the fraction of requests with TTFT error ≤ 1e-6. Preemptions are the reference's.

| Case | Requests done (ref / legacy) | Preemptions | TTFT ref p50 / p95 (s) | TTFT err | TPOT err | Exact | Throughput (ref → legacy tok/s) | Gate | Quirk ref |
|---|---|---|---|---|---|---|---|---|---|
| fx_cap10_carry | 3 / 3 | 0 | 0.32 / 0.32 | 0 / 0 | 0 / 0 | 1.00 | 12.5 → 12.5 | PASS | exact |
| fx_threshold | 2 / 2 | 0 | 0.80 / 0.80 | 0 / 0 | 0 / 0 | 1.00 | 4.17 → 4.17 | PASS | exact |
| fx_prefix_partial_block | 2 / 2 | 0 | 1.12 / 1.12 | 0.14 / 0.27 | n/a | 0.00 | 1.785 → 1.785 | **FAIL (L1)** | exact |
| fx_hit_cap | 2 / 2 | 0 | 0.16 / 0.16 | 0 / 0 | n/a | 1.00 | 1.72 → 1.72 | PASS | exact |
| fx_kv_pressure | 3 / 3 | 1 | 0.62 / 0.78 | 2e-5 / 0.46 | 0 / 0 | 0.33 | 6.25 → 7.29 | **FAIL (L1)** | exact |
| fx_decode_preempt | 2 / 2 | 1 | 0.24 / 0.31 | 0 / 0 | 0 / 0 | 1.00 | 7.81 → 7.81 | PASS | exact |
| fx_output_block_lru | 4 / 4 | 0 | 0.16 / 0.16 | 0 / 6e-5 | 0 / 0 | 0.75 | 0.070 → 0.070 | PASS | exact |
| staggered | 120 / 120 | 6 | 30.0 / 65.2 | 1.0e-3 / 1.5e-3 | 2.7e-4 / 1.1e-3 | 0.38 | 47.60 → 47.62 | PASS | exact |
| bursty | 128 / 128 | 0 | 7.26 / 12.5 | 0 / 0 | 0 / 0 | 1.00 | 33.82 → 33.82 | PASS | exact |
| mixed_chunks (thr 512) | 80 / 80 | 29 | 20.5 / 40.2 | 0.047 / 0.113 | 1.2e-3 / 0.071 | 0.00 | 27.66 → 27.87 | PASS | exact |
| sparse | 20 / 20 | 0 | 3.54 / 6.15 | 0 / 0 | 0 / 0 | 1.00 | 0.180 → 0.180 | PASS | exact |
| saturated | 160 / 160 | 20 | 60.9 / 114 | 1.7e-3 / 5.2e-3 | 4.7e-3 / 0.010 | 0.49 | 156.3 → 156.9 | PASS | exact |
| link_bound (fast profile) | 40 / 40 | 0 | 0.021 / 0.034 | 0 / 0 | 0 / 0 | 1.00 | 18.89 → 18.89 | PASS | exact |
| closed_loop (session form) | 144 / 144 | 0 | 5.34 / 7.49 | 0 / 0 | 0 / 0 | 1.00 | 95.64 → 95.64 | PASS | exact |
| long_prompt (262k–400k) | 4 / 4 | 0 | 235 / 320 | 0 / 0 | 0 / 0 | 1.00 | 2.65e-4 → 2.65e-4 | PASS | exact |
| **mooncake_small_tier** | 400 / 400 | 4 | 3.79 / 22.9 | 0 / 9.0e-4 | 0 / 3.6e-5 | 0.73 | 126.9 → 126.9 | PASS | exact |
| **mooncake_ge70_tier** | 400 / 400 | 5 | 3.70 / 23.1 | 0 / 6.0e-4 | 0 / 2e-15 | 0.67 | 126.8 → 126.8 | PASS | exact |
| **mooncake_saturated** | 400 / 400 | 5 | 87.8 / 221 | 6e-6 / 3e-5 | 0 / 2.3e-5 | 0.14 | 176.2 → 176.2 | PASS | exact |
| **mooncake_kv_tight** | 400 / 400 | 7 | 130 / 304 | 6e-9 / 4e-8 | 0 / 0 | 1.00 | 158.0 → 158.0 | PASS | exact |

`fx_threshold_lone` was added after the burst run (commit `ff37229`) and checked locally against the Dec 4 binary: FAIL (L3), TTFT 0.160 s in the reference vs 0.800 s in legacy; exact against the quirk reference.

**Seeds 1–2 (8 `workloads.py` cases each):**
- All 16 PASS, and all are exact against the quirk reference.
- Worst residues: `saturated` TPOT p95 7.1e-3, `mixed_chunks` TTFT p95 1.3e-2.
- Bit-exact in all three seeds: `bursty`, `sparse`, `link_bound`, `closed_loop`, `long_prompt`.

**Pattern:** every case without preemption, threshold or partial-block prefix sharing is bit-exact. The residues appear only where L1–L3 can act.

## Mismatches

### L1 (new): partially computed prompt blocks are published at schedule time

- **Class:** (b) Rust bug.
- **Code:** `src/kv_cache/manager.rs` `allocate_inner` (≈ l.706–715): `in_path_target = content_target.max(held).min(hashed)` with `content_target = ceil((computed + new)/bs)`. The radix path is then acquired with `publish = true`. Every allocated prompt block, including the one a chunk ends inside, becomes a prefix hit for other requests at once.
- **vLLM v0.32.0:** `allocate_slots` caches `min(total_computed + num_new_tokens, request.num_tokens)` tokens, and `cache_blocks` hashes only *full* blocks (`kv_cache_manager.py`, checked against the v0.32.0 source).
- **Who is right:** the reference (D16).
- **Effect:** a hitting request treats up to `block_size − 1` (15) uncomputed positions as cached. It skips their compute and may change chunking and admission downstream. The error is optimistic.

**Reproducer `fx_prefix_partial_block`:**
- Setup: A and B, both 64-token prompts sharing a 64-token prefix, threshold 10, cap 64.
- vLLM: A's first chunk is 10 tokens, so block 0 is not full and B is admitted with 0 hits. They run in lockstep: TTFT 1.12 s for both, 7 steps.
- Legacy: B hits A's partial block 0 (16 tokens) and finishes in 5 steps (TTFT 0.80 s).

**Reproducer `fx_kv_pressure`:** B is preempted after computing 47 positions. Legacy readmits it with 48 cached tokens, block 2 being partial, where vLLM has 32. B's smaller chunk then lets C share the step, so C's TTFT is 0.30 s in legacy vs 0.62 s in the reference. Throughput error 17 % on 3 requests.

**Stage 1 trace:** L1 is the main residue. Emulating it alone raises the exact fraction of `mooncake_saturated` from 0.11 to 0.84, and output hashing (L2) explains the rest. The magnitude is ≤ 9e-4 TTFT p95 and zero throughput error.

### L2 (known): output blocks are never hashed

- **Class:** (b), logged in pp.md §9 as the owner's call.
- **Behaviour:** legacy hashes prompt blocks only. A preempted request cannot re-hit its own full output blocks and recomputes them, and freed output blocks go to the free-queue head instead of the LRU tail.
- **Who is right:** the reference; vLLM hashes full output blocks.
- **Where it shows:** only under preemption.
  - `saturated` (20 preemptions) is explained by L2 alone (exact with only this quirk).
  - `mixed_chunks` seed 0 (29 preemptions, threshold 512) has the largest residue anywhere, TTFT p95 11 %. L2 dominates; L3 and L1 make up the rest.
  - On the Stage 1 slices: ≤ 1e-5.
- `fx_output_block_lru`, the pp.md §9 reproducer, shows the effect only at 6e-5 here: with the roofline timing, W's extra 16-token recompute is in the KV term only.

### L3: the long-prefill threshold is applied to a lone request

- **Class:** (b) divergence from vLLM 0.32.
- **Code:** `src/scheduler/scheduler.rs` `tokens_to_schedule_from` (l.1219–1221) clips every prefill to `long_prefill_token_threshold` whenever the threshold is > 0.
- **vLLM v0.32.0:** `schedule()` sets the threshold to 0 unless `num_running + num_waiting > 1`, with the comment "When it is the only request there is nobody to starve" (verified in the v0.32.0 `scheduler.py`). That is the reference's D9.
- **Who is right:** the reference.
- **Reproducer `fx_threshold_lone`:** one 40-token prompt, threshold 8. vLLM takes one step (TTFT 0.160 s); legacy takes five 8-token steps (TTFT 0.800 s).
- **Masking:** compute-bound steps nearly hide it, since splitting costs only the weight-read floor and KV term. In `mixed_chunks` it shows through interactions: a later arrival finishes a step earlier.
- Legacy also clips only prefill positions, never decode; vLLM clips any `num_new_tokens`. That makes no difference without speculation.

### L4: hit cap at `prompt − 1`

- **Class:** (b), latent.
- **Code:** `usable_cached_tokens` (`scheduler.rs` ≈ l.1196) caps hits at `num_prompt_tokens − 1`.
- **vLLM:** `max_cache_hit_length = request.num_tokens − 1` (prompt plus output for a resumed request).
- **Effect:** none observed. Leaving this quirk out changes no case, because without output hashes (L2) a resumed request can never hit past its prompt anyway. It would start to matter once L2 is fixed.
- **(d) ambiguity:** vLLM's own comment says "set max_cache_hit_length to prompt_length − 1" while the code uses `num_tokens − 1`. Legacy follows the comment and the reference follows the code.

### Adapter or input (a)

None remain. Points checked while building the adapter:
- Legacy request ids are `<copy>/<id>`; the last segment is used.
- The replica is warm at t = 0 in `failure_free` mode (TTFT = one roofline step).
- No time correction or load-overlap credit applies (no memory stores).
- The closed loop maps to session form with `gap_s = think_s`, which is bit-exact.
- `long_prompt` above 262k matches with `max_seq_len = kv_blocks × 16`.

### Reference (c)

None found. The quirk-emulating reference reproduces legacy bit-for-bit across 35 case runs, so everything else in the reference's P = 1 scheduler agrees with legacy:
- FCFS running and waiting passes and both budgets;
- full-sequence admission and its first-failure break;
- tail preemption with delivered output kept, and resumption at the waiting head;
- LRU and free order;
- the `num_tokens − 1` cap on fresh prompts;
- a synchronous engine loop.

## Affected past results

- **L1:** every legacy run with prefix caching and chunked prefill. That is all Stage 1 / F1F2 (v2 and v3), first-eviction, handoff and pilot runs, and the IL-vs-AISim ff validation.
  - The error is ≤ 15 skipped positions per hit at a chunk boundary or re-admission. On the Stage 1 Mooncake slices it is ≤ 9e-4 in TTFT p95 and 0 in throughput. **No headline result is plausibly affected.**
  - The IL-vs-AISim consistency checks compare IL with itself under AISim timing, so they are unaffected as consistency checks.
- **L2:** the same runs, under preemption only. Stage 1 uses full-sequence admission, so preemption is rare (4–7 per 400 requests at overload here). Expect ≤ 1e-5 there. Heavier-preemption sensitivities (tight KV, small blocks, a threshold) could see percent-level TTFT shifts, as in `mixed_chunks`. Already logged; fixing it changes past bytes (owner's call, pp.md §9).
- **L3:** **no past results.**
  - v2 experiments use `chunk_size` only as the chunked-prefill on/off switch (`tools/planner/plan/run_config.py`).
  - v3 / Stage 1 sets no `chunk_size`, so the threshold is 0.
  - All 1,191 stored run and validation TOMLs with a scheduler section (`data/runs`, `data/validation`) have `long_prefill_token_threshold = 0` (180) or no such key.
  - It would affect any future v3 experiment that sets `chunk_size`, and IL's `max_num_partial_prefills > 1` default-threshold path.
- **L4:** none.

## Not done (per brief)

- No fixes to L1–L4. All of them live in `src/kv_cache/manager.rs` and `src/scheduler/scheduler.rs`, which are shared with the in-flight PP KV work and guarded by the PP1 byte-identity check.
- Minimal fix shapes, for whoever takes them on:
  - **L1:** publish `min(floor(min(computed + new, num_tokens)/bs), hashed)` blocks while still allocating `ceil` blocks.
  - **L3:** pass the formation's `running + waiting > 1` into `tokens_to_schedule_from`.
  - **L4:** cap at `known_tokens − 1`.
- L1, L2 and L4 change legacy bytes and so need the owner's decision and a goldens recapture.

## Reproduce

```
.venvs/tools/bin/python -m tools.pp_reference.legacy_gate --out OUT --bin bin/spotlab-run \
    --mooncake data/workloads/mooncake-conversation.c131072.jsonl
bash tools/burst/stamp.sh --allow-dirty && burst run --queue --wait --max-hours 1.5 \
    --label legacy-gate -- bash tools/pp_reference/legacy_gate_burst.sh
```

`OUT/<case>/` holds both inputs (`ref_spec.json`, `run.toml`, `workload.jsonl`, `model.toml`, `hw.toml`) and `paired.jsonl`. `OUT/report.json` holds the gate and attribution results.
