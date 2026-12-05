# PP stage-event gate: result (pp.md §8 item 3)

## Final round: `pp-integ2` (aa54fd5) + `pp-gate-final`

**Verdict: FAIL, one open Rust bug (M4).** Everything else is event-identical to the reference.

- **Runs.** Local, on `pp-gate-final` (= `pp-integ2` plus the reference and gate fixes below). The coordinator skipped the burst gate for this round, because the next Rust round will be gated on a newer branch. Burst run `f4649f91…` on aa54fd5 was cancelled for that reason.
- **Fixtures.** All 22 deterministic fixtures pass with batch-level event equality. Event equality now includes per-stage compute [start, end], which the Rust trace now records. Since the first round:
  - M1, M2 and M3 are fixed in Rust (package 3, 7503b04 and earlier);
  - five fixtures were added: `fx_output_block_filled_last`, `fx_lru_single_block_eviction`, `fx_timeout_tie_zero_tau`, `fx_output_block_lru` and `fx_timeout_at_hop_end`.
- **Workloads, seed 0, scale 1.** All 8 cases pass and are event-identical, with 0 TTFT/ITL error.
- **Workloads, seed 2 `saturated`.** Passes on statistics (TTFT error p50 2.2e-4, p95 9.3e-4; ITL 0) but has 24,879 event mismatches (12,440 before compute edges were compared). This is **M4**.
- **Reference tests:** 32 passed.
- **Q = P + 1: deferred.** pp.md §8.3 asks for a depth-only sensitivity at Q = P + 1. Rust supports only sync V1 with Q = P (`PipelineSettings::queue_depth`); stock async V2 (Q = P + 1, output placeholders) is a later mode. The driver refuses Q ≠ P specs. Rerun the sensitivity when the async mode lands.

### M4: PP re-admission caps prefix hits at the prompt (Rust bug, fix in progress)

- **Classification:** (b).
- **First divergence:** batch 285 at t = 26.6879 s, saturated seed 2. Batches 0–284 are identical.
  - Reference entry: `(r73, 336, 21)`.
  - Rust entry: `(r73, 288, 69)`.
- **History of r73** (prompt 296, output 238):
  1. Preempted at 25.37 with 60 tokens delivered.
  2. Re-admitted at 26.168 with no cache hit; recomputes `(0, 356)`, covering 22 full blocks.
  3. Preempted again at 26.303 with that chunk in flight. The stale chunk delivers token 61.
  4. Re-admitted at 26.688.
- **Hits at the 26.688 re-admission:** the reference hits 21 blocks (336 tokens; one block evicted in between). Rust hits 288, exactly the prompt's full blocks.
- **Evidence (temporary instrumentation, not committed):**
  - Right after the 26.168 allocation, Rust holds 23 blocks, has 22 block hashes and `kv_private = 0`, yet `peek_prefix_cache` already returns 288.
  - Right after the 26.303 free it returns 288 again, with only 1 block consumed by 26.644.
  - So the four output-hashed blocks are never counted as hits. Eviction and publication are not the cause.
  - Two other hypotheses were ruled out with new fixtures, which now pass on both sides:
    - `fx_output_block_filled_last`: a full output block published with no later allocation;
    - `fx_lru_single_block_eviction`: whole radix segments evicted instead of single blocks.
- **Cause** (agrees with the independent read-only analysis): the PP re-admission path caps prefix hits at the prompt instead of `num_tokens − 1`.
- **Which side matches the spec:** the reference. §3.3 A4 caps hits at `num_tokens − 1` (block-aligned), where `num_tokens` includes delivered output, and vLLM's request block hasher covers generated tokens.
- **Status:** the package-3 agent is fixing the Rust side.

### R1: reference started receiver compute in the complete phase (reference bug, fixed here)

- **Classification:** (c). Fixed on this branch as instructed.
- **Bug:** `Sim._on_hop_done` (tools/pp_reference/sim.py) started the receiver's compute inside the complete phase. With τ = 0 that compute completed in the same complete loop, so the batch retired and committed a token before a timeout tied at that timestamp settled.
- **Reproducer:** P = 2, τ = 0, `hop_latency_s = 1`, request `a` (prompt 4, output 1) with `timeout_s = 1.0`.
  - The pre-fix reference gives `finished, token_times [1.0]`.
  - Rust and the fixed reference give `cancelled, []`, with the batch still retiring at 1.0.
- **Matches §6.2:** Rust. The order is complete, then settle (timeouts), then start; §8.4 / A5 say cancelled outputs are ignored.
- **Fix:** a hop completion now only marks the receiver `recv_done`, and `_stage_starts` begins its compute in the start phase at the same time. DECISIONS.md D6 is updated.
- **Tests:** `test_zero_duration_compute_tied_with_timeout_commits_nothing` and the gate fixture `fx_timeout_tie_zero_tau`, both event-identical with Rust.

### Gate hardening (review findings, fixed here)

- **Completion stratum.** Compares *every* reference request, cancelled and zero-token ones included:
  - presence;
  - arrival time;
  - committed token count (zero included);
  - terminal status. When the simulator trace has no `status`, only finished vs not finished is compared.

  Removing a cancelled request's record, or injecting a token into a zero-token request, now fails.
- **Compute edges.** `compare_events` compares per-stage compute [start, end] whenever the simulator records it. Compute intervals the adapter derived are skipped and flagged (`compute_compared`).
- **Case selection.** `gate_run` rejects unknown case names and empty selections.
- **Tests:** `test_gate_compares_zero_token_and_cancelled_requests`, `test_compare_events_checks_recorded_compute_edges` and `test_gate_run_rejects_empty_or_unknown_case_selection`.

---

# First round (`pp-gate-run`, Dec 5)

**Run:** Dec 5, branch `pp-gate-run` (from `pp3-integ` dc5bf2a). Burst run `c1ade4d1c0184fb5bf216f60b1cae26a` (Colab, 277 s): `spotlab-run` sha256 `827b6a36…7a22da`, stamped commit `e5b2ce6`; reference tests 28 passed. Two fixtures added afterwards (`fx_output_block_lru`, and the reproducers below) were run locally with the same driver.

**Verdict: FAIL on the deterministic checks, PASS on every workload gate.**

- **Workload gates.** All 24 workload runs pass §8.3: 8 cases × seeds 0–2, scale 1. The largest paired error is 1.8% at p95 (mixed_chunks, seed 1). 18 of the 24 runs are event-identical to the reference, batch by batch.
- **Deterministic fixtures.** 16 of 19 pass. Three fail:
  - one genuine Rust bug in schedule-time prefix publication (M2, already known);
  - a trace that stops early after a cancel (M1, twice).

  A further fixture added after the burst run, `fx_output_block_lru`, exposes a second Rust divergence (M3): output blocks are not hashed. The event-level differences in the saturated, staggered and mixed_chunks runs are consistent with M3.
- **Per pp.md §8.3,** a failed deterministic check blocks PP enablement until M2 and M3 are fixed or waived. M1 is trace-only.
- **Q = P + 1:** not run. Rust hard-wires `Q = P` (`PipelineSettings::queue_depth` returns `stages`; sync V1 only), so the depth-only sensitivity is **not supported** on the Rust side. The driver refuses such specs.

## How the gate was run

`tools/pp_reference/gate_run.py` turns one reference-style spec per case into both inputs:
- `ref_spec.json`;
- `run.toml` (run.v2, `failure_free`, one aggregated PP replica, `vllm_restart`) with `workload.jsonl` and a gate model TOML.

It runs both, maps the Rust trace onto `pp_trace.v1` with `compare.adapt_spotlab()`, and compares. `tools/pp_reference/gate_burst.sh` is the burst entry point.

The shared inputs are computed once and written to both sides:

| Input | Translation |
|---|---|
| Link rate | Rust: `min(NIC total, single_flow_ip_pg × 16 streams × TP) × transport_efficiency`. Instances: g6e.4xlarge (TP1, 20 Gb/s sustained) and g6e.12xlarge (TP4, 100 Gb/s). `transport_efficiency` is solved so the rate equals the spec's: 2.5e9 B/s, or 5e6 B/s for link_bound (eff 0.002). The reference gets the same computed value. Observed hop rates in the Rust traces: 2.5e9 B/s ± 1e-6 relative. |
| Hop latency | `pp_hop_latency_us = λ·1e6`; the reference gets `us·1e-6` (100 µs for workloads). |
| Stage time | Rust takes the full traversal T and the reference takes per-stage τ. Constant: `T = τ·P`. Affine workloads: both sides get the table `[[0, base], [cap, base + per_token·cap]]`. **The `per_context_token` term (1.5e-8 s per context token) is dropped on both sides,** because Rust's analytic table depends on scheduled tokens only. The cap point is pinned because Rust clamps above the last point while the reference extrapolates. |
| KV | Rust recomputes `kv_blocks` from the layout. The driver solves `workspace_bytes` with the planner's `resolve_layout` so the tightest stage holds exactly the spec's blocks: 3250 (workloads), 35,625 (long_prompt), or the fixture values. The gate model is the Llama-3-70B TOML with `max_seq_len = blocks × 16`. Fixtures that assume `x = 0` use `hidden_dim = 1` and 8e9 parameters, so the wire term is about 6e-9 s per hop. |
| Block size | 16 on both sides (Rust hashes at ≥ 16). The KV-pressure fixture is rescaled ×4 in prompt tokens and caps (bs 4 → 16) and reproduces the same preempt / stale-drain / re-admit sequence. |
| CUDA graphs | Capture sizes are filtered to `min(2·max_num_seqs, 512, cap)` and passed explicitly to both sides; mode `full_and_piecewise` (or eager). |
| Arrivals | `workload.request.v2` at block size 16. A shared prefix maps to shared ids for its full blocks. Arrivals are sorted stably by time on both sides, as Rust requires. closed_loop uses `workload.session.v2`: one session per client starting at `i·stagger`, turns chained by `preds` with `gap_s = think_s`, and `composition = replay`. |
| Timeouts | `[timeouts] t_abandon_s` (one value for all requests). |

**Adapter (`compare.adapt_spotlab`).**
- Field mapping: `kind` → `type`; `submit`/`retire` → `submit_t`/`retire_t`; entry tuples → dicts. Rust ids `"<copy>/<id>"` → `<id>`. Rust's 1-based submission attempt → 0-based (neither is a preemption epoch).
- The Rust trace does not yet carry, so the adapter derives from the shared spec and lists in `meta.missing_fields`:
  - `meta.P`, `meta.Q`, `meta.budgets`;
  - `request.prompt`, `request.output_target`, `request.status`;
  - `batch.compute`: rebuilt from hop ends and τ. Durations are exact; the stage-0 start is inferred.

  The package-3 agent is adding these to `SPOTLAB_PP_TRACE` on `pp-pkg3`; they had not landed when this ran. Gating uses only fields that exist: entries, submit, hops, wire bytes, retire and token times.

**Gate fix (per review).** `compare.gate` used to pass an empty or unfinished simulator trace when the reference's requests had one token each, because an empty stratum counted as passed. An empty stratum now fails if anything was unmatched. A new `completion` stratum requires every reference request that committed tokens to commit the same number in the simulator, and flags requests unknown to the reference. Tests: `test_gate_fails_on_empty_or_unfinished_simulator_trace` and `test_spotlab_adapter_maps_rust_trace`.

## Deterministic fixtures (§8.3 table, §8.4)

Each fixture must give Rust == reference event by event (entries, submit, hop start/end, wire bytes, retire; tolerance 1e-9). Both must also match the pp.md closed form, with the measured wire residue `x = λ + bytes/r` where pp.md assumes `x = 0`.

| Fixture | pp.md requirement | Result |
|---|---|---|
| fx_four_chunks (P=Q=4, 4 chunks) | retire (4,5,6,7)τ, TTFT 7τ | PASS |
| fx_eight_chunks | retire 4τ…11τ, TTFT 11τ | PASS |
| fx_270k_33_chunks (P=16, 270,336 tokens, cap 8192) | 33 chunks, 16τ…48τ, TTFT 48τ | PASS |
| fx_link_bound_p3 (τ=0, x=1 s) | middle stage alternates; retire 2x, 4x, 6x; interval 2x | PASS |
| fx_wire_9rows_full_and_piecewise (Llama-70B PP2, 9 decode rows) | 16 rows, 524,288 B, `λ + B/r` | PASS |
| fx_wire_9rows_eager | 294,912 B | PASS |
| fx_cap10_carry (cap 10, three 6-token prompts) | ≤ 10 per batch, carry-over | PASS |
| fx_20tok_alone / _threshold / _input_cap_only | two 10-token chunks; 4-token threshold with two requests; cap 16 alone | PASS (3) |
| fx_kv_pressure (A3, rescaled) | tail preempted with 2 in-flight entries, stale drain, no waiting admission in that batch, re-admission after drain, no duplicate tokens | PASS |
| fx_timeout_with_follower (A5) | in-flight entries keep their timing after the cancel; no tokens | PASS |
| fx_timeout_final_chunk (A5, isolated) | retire (4,5,6,7)τ, no tokens | **FAIL (M1, trace only)** |
| fx_timeout_at_hop_end (§6.2 tie) | no token from the cancelled attempt | **FAIL (M1, trace only)**: no token committed (correct); 1 event mismatch |
| fx_prefix_partial_block (A4) | first batch [(A,0,10),(B,0,10)] | **FAIL (M2, class b)** |
| fx_output_block_lru (A4, freed-block order) | W hits 16 tokens | **FAIL (M3, class b)**, local run |
| fx_closed_form_P2/P4/P3 (§8.4) | TTFT = TPOT = Pτ + (P−1)x | PASS (3) |

## Workload gate (§8.3), burst run c1ade4d1

Columns:
- **TTFT err** and **ITL err:** paired |sim − ref| / ref at p50 / p95 (D23). The gate is p50 ≤ 10% and p95 ≤ 25%.
- **incompl:** requests failing the completion check.
- **thru:** output tokens/s, reference / Rust.
- **FIFO:** mean FIFO depth, reference / Rust.
- **busy:** the busiest stage's busy fraction, reference / Rust.
- **preempt:** the reference's preemption count.
- **events:** batch-level event comparison.

| case | seed | gate | TTFT stratum | TTFT err p50 / p95 | ITL err p50 / p95 | incompl | thru | FIFO | busy | preempt | events |
|---|---|---|---|---|---|---|---|---|---|---|---|
| staggered | 0 | PASS | ttft n=120 | 0 / 0 | n=12044 0 / 0 | 0 | 57.65 / 57.65 | 3.884 / 3.884 | 0.588 / 0.588 | 3 | equal |
| bursty | 0 | PASS | ttft n=128 | 0 / 0 | n=10414 0 / 0 | 0 | 34.53 / 34.53 | 2.349 / 2.349 | 0.538 / 0.538 | 0 | equal |
| mixed_chunks | 0 | PASS | ttft n=80 | 0 / 0 | n=5679 0 / 0 | 0 | 33.98 / 33.98 | 3.549 / 3.549 | 0.777 / 0.777 | 0 | equal |
| sparse | 0 | PASS | ttft n=20 | 0 / 0 | n=392 0 / 0 | 0 | 0.18 / 0.18 | 0.083 / 0.083 | 0.016 / 0.016 | 0 | equal |
| saturated | 0 | PASS | ttft n=160 | 3.32e-04 / 1.34e-03 | n=25885 0 / 0 | 0 | 198.53 / 198.63 | 3.932 / 3.932 | 0.737 / 0.737 | 28 | 12040 |
| link_bound | 0 | PASS | ttft n=40 | 0 / 0 | n=2327 0 / 0 | 0 | 8.67 / 8.67 | 2.219 / 2.219 | 0.001 / 0.001 | 0 | equal |
| closed_loop | 0 | PASS | ttft n=144 | 0 / 0 | n=18288 0 / 0 | 0 | 116.66 / 116.66 | 3.892 / 3.892 | 0.899 / 0.899 | 0 | equal |
| long_prompt | 0 | PASS | ttft_long n=4 | 0 / 0 | n=12 0 / 0 | 0 | 0.00 / 0.00 | 0.018 / 0.018 | 0.008 / 0.008 | 0 | equal |
| staggered | 1 | PASS | ttft n=120 | 0 / 4.52e-06 | n=12631 0 / 0 | 0 | 56.06 / 56.06 | 3.640 / 3.640 | 0.560 / 0.560 | 2 | 4598 |
| bursty | 1 | PASS | ttft n=128 | 0 / 0 | n=10051 0 / 0 | 0 | 33.67 / 33.67 | 2.310 / 2.310 | 0.528 / 0.528 | 0 | equal |
| mixed_chunks | 1 | PASS | ttft n=80 | 0 / 1.81e-02 | n=5044 0 / 5.04e-03 | 0 | 34.64 / 34.63 | 3.717 / 3.703 | 0.767 / 0.763 | 13 | 8178 |
| sparse | 1 | PASS | ttft n=20 | 0 / 0 | n=348 0 / 0 | 0 | 0.16 / 0.16 | 0.078 / 0.078 | 0.015 / 0.015 | 0 | equal |
| saturated | 1 | PASS | ttft n=160 | 0 / 1.21e-03 | n=25923 0 / 0 | 0 | 201.49 / 201.61 | 3.937 / 3.937 | 0.748 / 0.749 | 32 | 12292 |
| link_bound | 1 | PASS | ttft n=40 | 0 / 0 | n=2266 0 / 0 | 0 | 9.02 / 9.02 | 2.559 / 2.559 | 0.001 / 0.001 | 0 | equal |
| closed_loop | 1 | PASS | ttft n=144 | 0 / 0 | n=18288 0 / 0 | 0 | 116.66 / 116.66 | 3.892 / 3.892 | 0.899 / 0.899 | 0 | equal |
| long_prompt | 1 | PASS | ttft_long n=4 | 0 / 0 | n=12 0 / 0 | 0 | 0.00 / 0.00 | 0.018 / 0.018 | 0.008 / 0.008 | 0 | equal |
| staggered | 2 | PASS | ttft n=120 | 0 / 0 | n=12550 0 / 0 | 0 | 57.64 / 57.64 | 3.766 / 3.766 | 0.614 / 0.614 | 3 | equal |
| bursty | 2 | PASS | ttft n=128 | 0 / 0 | n=10159 0 / 0 | 0 | 33.63 / 33.63 | 2.392 / 2.392 | 0.549 / 0.549 | 0 | equal |
| mixed_chunks | 2 | PASS | ttft n=80 | 0 / 0 | n=5859 0 / 0 | 0 | 34.85 / 34.85 | 3.578 / 3.578 | 0.780 / 0.780 | 0 | equal |
| sparse | 2 | PASS | ttft n=20 | 0 / 0 | n=315 0 / 0 | 0 | 0.15 / 0.15 | 0.091 / 0.091 | 0.016 / 0.016 | 0 | equal |
| saturated | 2 | PASS | ttft n=160 | 7.56e-05 / 4.54e-04 | n=25297 0 / 0 | 0 | 192.60 / 192.64 | 3.960 / 3.960 | 0.749 / 0.749 | 30 | 12460 |
| link_bound | 2 | PASS | ttft n=40 | 0 / 0 | n=2231 0 / 0 | 0 | 8.03 / 8.03 | 2.046 / 2.046 | 0.001 / 0.001 | 0 | equal |
| closed_loop | 2 | PASS | ttft n=144 | 0 / 0 | n=18288 0 / 0 | 0 | 116.66 / 116.66 | 3.892 / 3.892 | 0.899 / 0.899 | 0 | equal |
| long_prompt | 2 | PASS | ttft_long n=4 | 0 / 0 | n=12 0 / 0 | 0 | 0.00 / 0.00 | 0.018 / 0.018 | 0.008 / 0.008 | 0 | equal |

**Reading.**
- Under shared assumptions the Rust engine reproduces the reference exactly wherever no preempted request is re-admitted after cached blocks were reused.
- With an analytic T that ignores context, the §8.3 tolerances (10% / 25%) cannot detect M2/M3. A cache-hit difference shifts only that request's prefill tokens, a small slice of one batch's T.
- The event comparison and the fixtures are what catch them. Keep them as the binding part of the gate.

## Mismatches

### M1: trace stops before cancelled in-flight batches retire (Rust, trace/accounting only)

- **Classification:** (b), low severity, no client-visible effect.
- **Reproducer:** `fx_timeout_final_chunk`. P = Q = 4, cap 4, τ = 1, link infinite (hidden_dim 1), one request A (16 prompt + 3 output), `t_abandon_s = 5.5`.
- **Events:**
  - Reference: batches 2 and 3 keep their hops and retire at 6.0000000448 and 7.0000000576 (A5); no tokens.
  - Rust: batch 2 shows all three hops, but `retire: null`. Batch 3 shows hops 0–1 only (hop 2 never starts) and `retire: null`. No tokens.
- With a follower request arriving at 5.6 (`fx_timeout_with_follower`), Rust is event-identical to the reference: batches 2 and 3 retire at 6 and 7, and B's batch waits behind them.
- So the physical timing is right. The run stops processing stage events once no live request remains, which leaves in-flight cancelled batches unretired in the trace. `fx_timeout_at_hop_end` shows the same thing, and Rust correctly commits no token there.
- **Matches §3.3 A5:** the reference ("in-flight entries still occupy compute and hops"). It matters only for trace completeness and end-of-run occupancy accounting.

### M2: partial KV block published at schedule time (Rust bug, already known)

- **Classification:** (b).
- **Reproducer:** `fx_prefix_partial_block`. P = 2, cap 64, `long_prefill_token_threshold = 10`. A and B each have a 64-token prompt with the same 64-token prefix, both arriving at t = 0, block size 16.
- **First batch:**
  - Reference: `[(A, 0, 10), (B, 0, 10)]`.
  - Rust: `[(A, 0, 10), (B, 16, 10)]`.

  Rust lets B hit block 0 although A's first chunk only scheduled positions 0–9. That gives 14 event mismatches; B's TTFT is 6.0 s in Rust against 8.0 s in the reference.
- **Matches §3.3 A4:** the reference. `allocate_slots` caches *full* blocks up to `min(computed + scheduled, num_tokens)` = 10, so no block is full (`kv_cache_manager.py:604-616`).

### M3: output blocks are not hashed, so freed output blocks are reused first (Rust divergence)

- **Classification:** (b).
- **Reproducer:** `fx_output_block_lru`. P = 2, cap 64, 6 KV blocks of 16, τ = 1:
  - V at t = 0: 32-token prompt, prefix `pv` (2 blocks), 1 output;
  - F at t = 100: 16-token prompt, 18 outputs (1 prompt block, 1 full output block, 1 partial);
  - N at t = 200: 48-token prompt, 1 output;
  - W at t = 300: 33-token prompt with prefix `pv`, 1 output.
- **W's entry:**
  - Reference: `(W, 16, 17)`. The admit log says `cached: 16`: N's three allocations evicted V's second block.
  - Rust: `(W, 32, 1)`, a 32-token hit. N reused F's freed full output block instead.
- **Cause:** Rust hashes prompt blocks only (`spotlab::workload::blocks::to_il_request` → `prompt_block_hashes`). A finished or preempted request's full *output* blocks are therefore freed as unhashed and go to the head of the free queue, where they are reused before older cached blocks.
- **Matches §3.3 A4 and vLLM 0.32:** the reference.
  - vLLM's request block hasher covers every full block of the token sequence, including generated tokens, and `cache_full_blocks` caches up to `num_computed_tokens`. A freed full output block is hashed and joins the LRU tail; only the partial last block goes to the head (A4: "Freed hashed blocks join the LRU tail. Freed unhashed blocks are reused first").
  - It also means a preempted request in vLLM can hit its own generated-token blocks on recompute, which Rust cannot.
- **Workload impact (consistent with M3, not individually proven):**
  - In every divergent run, batches are identical up to the first re-admission of a preempted request. Rust then finds more cached prefix than the reference:
    - saturated seed 0: r73 re-admitted at t = 25.68 with 48 cached tokens in Rust, 0 in the reference;
    - staggered seed 1: r113, 1296 vs 1280;
    - mixed_chunks seed 1: r45, 1040 vs 1024.
  - Saturated seeds 1 and 2 show the same pattern; their first divergent batches are 268 and 285.
  - The victims' scheduled frontiers (1028, 1332, 3072) were not all block-unaligned, so M2 alone does not explain these. M3's eviction-order effect does.
  - Everything after that point differs in batch composition, which accounts for the 4.6k–12.5k event mismatches. Client metrics stay within 1.8% at p95.

### Not reproduced in this gate

The hop-completion vs kill tie (the second known bug) needs generation fences and failures, which the reference does not model (DECISIONS.md, "Not modelled"). With a cancellation at the exact hop end (`fx_timeout_at_hop_end`), Rust commits no token, which is correct. The kill variant needs an eviction-mode test outside this gate.

### Spec ambiguities

None found that change results. D23's per-request pairing and the stricter "unmatched fails" reading are used as written.

## Files

- `tools/pp_reference/gate_run.py`: the driver (shared inputs, both runs, comparison, closed-form checks).
- `tools/pp_reference/gate_burst.sh`: the burst entry point.
- `tools/pp_reference/compare.py`: `adapt_spotlab()`, the completion check, and `--spec`.
- `tools/tests/test_pp_reference.py`: the gate and adapter tests (28 tests in the file).
- Burst outputs: `~/logs/burst/c1ade4d1c0184fb5bf216f60b1cae26a/tasks/*/out/gate_seed{0,1,2}/<case>/`, with `ref_spec.json`, `run.toml`, `workload.jsonl`, `ref.jsonl`, `rust_raw.jsonl`, `rust.jsonl` and `report.json`.

**Rerun:**

```
python -m tools.pp_reference.gate_run --out OUT [--cases fx_prefix_partial_block,…]
```

Or on burst:

```
bash tools/burst/stamp.sh --allow-dirty && burst run --queue --wait --max-hours 1.5 --label ppgate -- bash tools/pp_reference/gate_burst.sh
```

**Next:**
- After M2 and M3 are fixed (or M3 is waived), rerun the gate.
- After the trace fields land on `pp-pkg3`, merge them and drop the derived fields from `missing_fields`.
- Q = P + 1 waits for an async-V2 mode in Rust.
