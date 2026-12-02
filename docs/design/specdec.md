# Design: speculative decoding / MTP with AISim timing (Tier 2)

Status: **draft v1 for adversarial review.**

- **Research input:** `scratchpad/research-mtp-kvtier.md` (2026-12-02).
- **Extends:** arch.md §8.5 (patch 2) and §8.7.

## 1. Goal and scope

Price speculative decoding faithfully under the AISim pricer, so that DeepSeek-V4 (MTP) and Llama/gpt-oss (EAGLE-3, n-gram) deployments are realistic.

- **In scope:** fixed-width speculation (MTP nextn = 1..3, EAGLE-3 chain, n-gram) with per-position acceptance.
- **Out of scope:** adaptive draft-length policies under the pricer (`GoodputBudget`, `Gated*`) and tree speculation. Both are rejected with a clear error.

## 2. Facts that constrain the design

- **IL** already has acceptance models (`Constant`, `PerPosition`, `TraceRounds`), drafter cost models, KV reservation of `1 + draft` positions, and draft-state clearing on preemption and resubmission.
- **IL with a pricer** skips its own drafter overhead and verify skew. The only hard rejection is measured cost + pricer (engine.rs:1173-1187).
- **SpotLab pricer** (pricer.rs:80-93) errors unless every decode request verifies exactly `nextn + 1` positions.
- **AISim replay:**
  - takes `aic_nextn` (1..5) and per-position conditional acceptance (default 0.85, 0.3), sampled from a seeded RNG;
  - its vLLM scheduler pads the first decode after a prefill to full width and reserves lookahead KV slots;
  - pricing scales the decode batch by `nextn + 1`;
  - MTP counts zero draft weights and zero draft KV.
- **No silicon data with nextn > 0 exists in our coverage.** Speculative step timing is therefore AISim's model composed from ordinary decode measurements, and is labeled as such.

## 3. Semantics

1. **Config.**
   - `[spec] method = "mtp" | "eagle3" | "ngram"`, `nextn = k` (1..3), `acceptance = [a1, …, ak]`. Each `a_i` is the conditional acceptance of position i given positions 1..i−1 were accepted.
   - Per role: speculation applies to decode-capable pools only.
2. **Under a pricer:**
   - Only `Fixed` draft length = nextn is allowed. Drafts are never trimmed: if the token budget cannot fit `1 + nextn`, the request is not scheduled this pass, as in vLLM, which reserves `num_spec_tokens` lookahead.
   - The first decode after a prefill, resume or hand-off is padded to full width (AISim/vLLM behavior).
3. **Pricing.** Each decode request contributes `nextn + 1` verify positions to the `RankBatch` (Operations encoding `verify_width = nextn + 1`). Drafter cost:

   | Method | Drafter cost |
   |---|---|
   | MTP | Inside AISim's step model (MTP layers); nothing is added in IL |
   | EAGLE-3 | AISim's draft scheme cost, if its Rust core exposes it; otherwise a labeled `Fraction` model. The review must determine which. |
   | n-gram | Zero compute |

4. **Acceptance sampling.** Keyed CRN draws `keyed_uniform(seed, ["spec", req, round, pos])`, so paired candidates see identical acceptance for identical (request, round). Accepted count = the first rejection index. The bonus token is always committed.
5. **Commits** (patch 11). A pass commits `accepted + 1` tokens per request, capped at `max_output_tokens`. TPOT and max-gap use per-pass commit times.
6. **Preemption / resume** (patch 12). A resume is a recompute pass with no drafts; drafts restart on the next decode.
7. **KV.** Draft KV and extra MTP-layer KV count as zero, to match AISim, with a stated limitation. The lookahead slots (`nextn` per running request) are reserved in the block budget.
8. **Interactions:**
   - **Migration:** `migration_bytes` excludes drafter state; draft state is cleared at the freeze and the first post-migration decode is padded.
   - **P/D:** prefill pools never speculate.
   - **DP-attention (patch 2b):** per-rank batches carry each rank's verify widths.

## 4. Validation

- **Exact consistency vs AISim replay** at acceptance `[1,…,1]` and `[0,…,0]` (the RNG streams can't be aligned for fractional rates), for DeepSeek-V4-Flash with MTP nextn = 1 and 2, and Llama-8B with EAGLE-3 if AISim prices it.
- **Distributional check** at the defaults (0.85, 0.3): mean accepted length, throughput and TPOT distributions within tolerance vs AISim, over 3 seeds each.
- **Published sanity**, order of magnitude and labeled: DeepSeek-V3/R1 MTP-1 acceptance 0.81–0.90; Llama-3.3-70B EAGLE-3 mean accepted length (tree, batch 1, not directly comparable); gpt-oss-120b EAGLE-3 k=3 accepted length 2.1–2.75.
- **Planner:** `spec` becomes a per-role search axis (off, mtp-1, mtp-2 for models with MTP heads; eagle3-3 where a drafter exists). Acceptance is a swept sensitivity, not a searched knob. Workload-dependent defaults: code and agentic workloads have higher acceptance.

## 5. Open questions for review

1. Does AISim's Rust core expose a drafter cost for EAGLE-3 / draft-model schemes, or only MTP via the model's own layers?
2. Should "never trim" also apply without a pricer, for consistency across timing backends?
3. Is a zero-cost MTP KV defensible? vLLM allocates KV for MTP layers: roughly one extra layer's KV per token.
4. Are CRN keys per (request, round) stable across candidates whose rounds differ, e.g. different batch composition? Acceptance draws should depend on token position, not round number: `["spec", req, committed_pos, i]`.
