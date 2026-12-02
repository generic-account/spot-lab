# Design: speculative decoding / MTP with AISim timing (Tier 2)

Status: folded into arch.md §8.5 ("Speculative decoding"); kept as reference. Implemented as IL patch 16.

Status: **v2, FROZEN.** Review round 1 found 4 critical and 6 major issues; all are folded in.

- **Coordinator decision (M3c):** drafter KV and weights count in capacity by default, labeled. They are off only in exact-check runs.
- **Research input:** `scratchpad/research-mtp-kvtier.md`.
- **vLLM reference:** the vendored v0.32-era scheduler and config.
- **AISim reference:** `policy.rs` (ported from vLLM v0.32.0).

## 1. Scope

Fixed-width speculation under the AISim pricer:

- **MTP** (nextn 1..3);
- **EAGLE-3** chain (LLAMA family only, because AISim prices EAGLE-3 drafters only for LLAMA);
- **n-gram.**

Rejected under a pricer, at `enable_speculative`, before any step: adaptive policies (`GoodputBudget`, `Gated*`), `TraceRounds`, tree speculation, measured cost, IL drafter models. gpt-oss EAGLE-3 is out of scope (not priceable).

## 2. Facts (verified in review)

- **IL:** acceptance models; KV reservation of `1+draft`; draft state cleared on preemption and resubmission.
- **IL with a pricer:** skips drafter overhead and verify skew. A runtime width mismatch **panics** in `step_cost_ranked`.
- **SpotLab pricer** (pricer.rs:86-91): requires rows = B·(nextn+1), which is stricter than AISim.
- **AISim pricing** (python.rs ~1471): prices every decode request at `v = nextn+1` rows whatever its scheduled width (`rank_query` uses `batch_size × verify_width` and never reads per-request widths).
- **AISim acceptance:** default rates `[0.85, 0.3, 0, …]`, zero-filled to nextn.
- **AISim's two paths:**
  - **Native MTP path:** vLLM policy, aggregated worker, non-grouped KV, no state cache. Lookahead slots `slot_end = end + nextn`; padding of waiting requests with exactly one token left.
  - **Legacy path:** all others, including **DeepSeek-V4** (state cache + sliding window) and **all P/D decode workers**. No lookahead and no padding; burst KV is reserved at emission.
- **Drafter cost:**
  - MTP: inside the compiled spec, as generation op counts × (nextn+L)/L.
  - EAGLE-3: compiled into `draft_*` ops (LLAMA family only; needs the draft `config.json`).
  - n-gram: zero, with a full round every pass (`trigger_rate = 1`).
- **Coverage:** no silicon data with nextn > 0 (all 5420 entries are nextn = 0). Speculative timing is composed from ordinary decode measurements; labeled.
- **Labels:**
  - MLA/DSA verify attention is priced conservatively as B·(k+1) full-KV reads.
  - Host-side round glue (~1.7 ms per chain round) is not modeled.
  - vLLM's per-request `input_budget − draft_slots` is modeled in neither AISim nor IL.

## 3. Semantics

1. **Config.**
   - Per candidate role, `[roles.<role>.spec] method = "mtp" | "eagle3" | "ngram"`, `nextn = k` (1..3), `acceptance = [a1..ak]` (conditional). The swept table is selected by workload class; code and agentic workloads default to n-gram candidates as well.
   - The driver maps it to IL `SpeculativeConfig { gamma: nextn, acceptance: PerPosition{a}, policy: Fixed, drafter: None, measured_cost: None }`. `Constant{α}` expands to `PerPosition`.
   - IL moves the spec planner to per pool (`Vec<Option<SpecPlanner>>`).
   - Aggregated and decode roles may speculate. The prefill role never schedules decode rows, but uses the scheme-compiled spec (EAGLE context draft ops price its prefill).
2. **Verify width and scheduling** (vLLM 0.32 / AISim native semantics).
   - **Width:** a running decode request schedules `1 + nextn` positions: the bonus token plus the `nextn` drafts proposed at the end of its previous pass. Local prefill completions, resume recomputes and decode passes all propose drafts. The width is **not** capped by remaining output; commits are capped instead (§3.5).
   - **Trimming:** when the token budget is short, drafts are **trimmed** to `budget − 1`, as IL `tokens_to_schedule_from`, AISim `plan_mtp_work` and vLLM all do. Trimmed drafts cannot be accepted and draw nothing.
   - **Padding** applies only to a request admitted from `waiting` with exactly one known token left to compute after cache hits: a P/D decode arrival, a migrated request, or a fully prefix-cached prompt. It also requires that no prefill has been scheduled yet this pass, and that some request is already scheduled or the request's computed count is > 0.
     - Such a request schedules `1 + nextn` positions with **zero valid drafts**.
     - If the budget is below `1 + nextn`, waiting admission stops for this pass (vLLM `break`; AISim `Blocked`).
     - A padded pass commits exactly 1 token and draws nothing.
     - New `Request` flag `spec_pad`, set by `deliver_to_worker` and `deliver_migrated` and consumed by the first decode schedule.
3. **Pricing.**
   - `RankBatch` keeps its meaning (`num_decode_requests` = Σ scheduled widths).
   - Under `Operations{verify_width: v}`, `AisimPricer::encode` sets `B = decode_contexts.len()`, `rows = B·v`, `kv = rows·⌊Σcontext/B⌋`. It checks only `B ≤ num_decode_requests ≤ B·v`, replacing the equality check.
   - `StepPricer` gains `fn verify_width(&self) -> Option<u32>` (default `None`). Engine setup fails unless every decode-capable pool's pricer reports `nextn+1`, or 1 when speculation is off.
   - **Drafter cost:**

     | Method | Drafter cost |
     |---|---|
     | MTP | In the compiled spec; nothing added in IL |
     | EAGLE-3 | In the compiled spec as `draft_*` ops (fc + one layer per level + reduced head; drafter prefill in context ops). LLAMA family only; other (model, eagle3) pairs are "unsupported" in coverage and not searched. |
     | n-gram | Zero. AISim prices a full round every pass; labeled, because vLLM n-gram proposes 0..k drafts and verifies narrower rounds on a miss. |

   - The P3 timing key gains `spec_method` and the draft checkpoint id next to `nextn`.
   - In P/D, both pools of a speculative candidate use the scheme-compiled spec.
4. **Acceptance sampling.**
   - Drawn at verify time.
   - Accepted count = the first `i ∈ [0, valid_drafts)` with `keyed_uniform(rep_seed, ["spec", S(request_id), U(n_out), U(i)]) ≥ a_i`, where `n_out` = `num_output_tokens` before the pass. If no such i exists, accepted = `valid_drafts`.
   - Draws depend on **token position**, not round: re-verified positions (after rollback, resume or migration) reuse their draws, and candidates with different batching agree.
   - IL gets a verbatim port of `key_hash` / `keyed_uniform` in `src/simulation/keyed.rs`, carrying the schemas §0.5 test vectors. `enable_speculative` takes the rep seed from SpotLab; the standalone IL default stays `config.workload.seed`.
   - Register the family in schemas §0.5.
   - `pending_round_commits` is unused on this path.
5. **Commits** (patch 11).
   - A decode pass computes `w` positions: `1 + valid drafts` (trimmed or padded).
   - It commits `c = min(1 + accepted, target_output_tokens − num_output_tokens)`, with `accepted ≤ valid drafts` (0 when padded).
   - `num_computed_tokens` advances by `c`. KV for rejected positions stays held (vLLM, AISim).
   - The SpotLab commit buffer is already per pass, so gap/stall accounting and TPOT ((last − first)/(n − 1)) need no change. Any future per-token ITL histogram must treat a burst as one gap.
6. **Preemption / resume** (patch 12).
   - The resume pass is a recompute prefill with no drafts; IL clears `pending_draft_len`.
   - The end-of-step plan then gives the request `nextn` **valid** drafts. It is not padded.
   - A kill mid-pass loses the whole burst (`last_pass` = (end, c)).
7. **KV.**
   - A decode or padded pass allocates `computed + w + L_ahead` tokens in one target-based `allocate_blocks` call. The extra blocks stay held across rejection.
   - `L_ahead = nextn` for MTP and EAGLE-3 (vLLM `allocate_slots(num_lookahead_tokens)`; AISim `slot_end = end + nextn`).
   - `L_ahead = 0` for n-gram, because vLLM reserves lookahead only for drafters with their own forward. AISim reserves nextn even here, so n-gram is excluded from the exact check.
   - Steady-state hold: `blocks_for(computed + 1 + 2·nextn)`.
   - **Capacity derivation (default on, labeled `drafter_kv = "counted"`):**
     - MTP: one extra attention layer's KV per token, plus the MTP module's weights.
     - EAGLE-3: AISim `draft_kv_bytes_per_sequence` and `draft_weights_bytes`.
     - `drafter_kv = "ignored"` in exact-check runs, which pin `kv_blocks` anyway.
   - DeepSeek-V4 speculative state scratch (`num_speculative_states`) is not modeled (labeled).
8. **Interactions.**
   - **P/D (patch 1):** the decode arrival enters `waiting` with `spec_pad = true`, so it is padded and commits 1, after the hand-off's first-token commit.
   - **Migration (migration.md v3, amended):**
     - Delivery step 3 also sets `spec_pad = true`.
     - The shell is sized `blocks_for_context(n + 1 + nextn + L_ahead)` at begin and at top-up, so "admission cannot fail" still holds.
     - `migration_bytes` excludes drafter KV.
     - Padding after migration is a labeled extrapolation (vLLM has no live migration).
   - **DP-attention (patch 2b):** each rank's `RankBatch` carries its own requests. The pricer widens each rank to `B_r·v`. The draft plan is per replica.

## 4. Validation

- **Exact consistency vs AISim replay** at acceptance `1,…,1` and `0,…,0`, comparing TTFT, E2E and per-pass widths to 1e-4.
  - **(a) Scheduling-exact,** on AISim's native path: Llama-3.1-8B with EAGLE-3 k=3, or a dense model with MTP nextn = 1 and 2. Run under budget pressure (chunked prefill) and KV pressure (preemption).
  - **(b) Pricing-exact,** on AISim's legacy path: DeepSeek-V4-Flash MTP nextn = 1 and 2, in a non-binding regime (`kv_blocks` ample, `max_num_batched_tokens ≥ max_num_seqs·(1+nextn) + chunk`), so trimming, lookahead and emission-time reservation never bind.
  - The implementer confirms each tuple's path by logging `native_mtp_depth.is_some()` in a probe run.
  - **Preconditions in both simulators:**
    - `async_scheduling = false`;
    - `disable_eagle_block_drop = true`, or prefix caching off;
    - fixed `kv_blocks`;
    - one compiled spec (same sha, scheme included);
    - `aic_nextn = nextn` and explicit `aic_nextn_accept_rates`;
    - IL's waiting admission counts in-flight prefills at `known + 1 + 2·nextn` tokens (AISim `inflight_footprint_blocks`, native path).
  - P/D: distributional only (AISim decode workers are legacy).
- **Distributional check** at the defaults (0.85, 0.3), with ≥ 5 seeds:
  - mean accepted per decode pass, excluding terminal and prefill passes (AISim `records_acceptance`), within 2%;
  - throughput within 2%;
  - TPOT p50/p99 distributions by KS test at α = 0.05.
- **Published sanity** (order of magnitude, labeled): DeepSeek-V3/R1 MTP-1 acceptance 0.81–0.90; Llama-3.3-70B EAGLE-3 accepted length (tree, batch 1, not directly comparable).
- **Planner:** `spec` is a per-role search axis (off; mtp-1 and mtp-2 for models with MTP heads; eagle3-3 for LLAMA with a drafter; ngram-3). Each value needs its own compiled spec and coverage entry. Acceptance is a swept sensitivity, not a searched knob.
