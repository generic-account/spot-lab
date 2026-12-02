# Design: planner search v3 (deployment-parameter coverage)

Status: **draft v1 for adversarial review.**

- **Inputs:**
  - `scratchpad/research-sail-search.md` (Sail Research "How to deploy your model" study + planner audit, 2026-12-02);
  - arch.md §10;
  - docs/schemas.md §5.

## 1. Goal

Search every deployment parameter a real vLLM operator would set, with per-hardware coupling, while keeping the candidate count tractable **without adaptive elimination on noisy (eviction) runs**. The user has ruled that out.

## 2. Lessons taken from Sail Research's HTDYM

HTDYM (github.com/sailresearchco/htdym @3701c574) is a roofline-based search over chips × PP×TP×EP divisor splits.

- **Batch size** is derived per candidate from its own KV memory, never a global grid.
- **Pruning** uses divisors only and drops options that can never win (no EP for dense models).
- **Normalization:** per-chip and per-dollar, so machines compare directly.

We keep our engine-level simulation (continuous batching, SLOs, eviction), which HTDYM explicitly doesn't model. We adopt its coupling and pruning ideas.

## 3. Changes

### 3.1 Per-hardware engine defaults (fixes audit items 1–2)

`max_num_seqs` and `max_num_batched_tokens` are derived **per role from the GPU's memory**, following vLLM `get_batch_defaults` (arg_utils.py @71c75dbd):

| GPU memory | Examples | `max_num_batched_tokens` | `max_num_seqs` |
|---|---|---|---|
| ≥ 160 GiB | B200 | 16384 | 1024 |
| ≥ 70 GiB, not A100 | H100, H200, RTX PRO 6000 | 8192 | 1024 |
| otherwise | L40S | 2048 | 256 |

The online-serving defaults are used, and they are recorded in `candidates.parquet`.

**Optional axis** `concurrency = ["vllm_default", "kv_derived"]`. `kv_derived` = min(vLLM default, ⌊KV tokens / workload p50 request footprint⌋). It is labeled as an operator tuning choice.

### 3.2 Remove or wire no-op knobs (items 3–4)

- **`chunk_size`** maps to `long_prefill_token_threshold` / IL's chunk limit, as vLLM V1 does. The default is `max_num_batched_tokens`, with no separate threshold, matching vLLM. The spec value is honored and recorded.
- **`prefix_caching`** is honored (IL flag; default on, as in vLLM).

### 3.3 Precision as an axis (item 6)

- **Registry:** a model has `variants.{bf16, fp8, fp8dyn}`, each with its own coverage label, IL model TOML (weight bytes) and AISim spec selection.
- **New axes:** `precision` (weights) and `kv_dtype` (`auto` | `fp8`). Only combinations with coverage, and with an IL TOML for the weight size, are feasible.
- **Accuracy:** FP8 is treated as accuracy-equivalent. This is stated, with a citation for the Llama-3.1-70B FP8 evaluation deltas.

### 3.4 Per-instance-type TP and pre-fleet pruning (item 9)

- The spec allows `tp = { default = [...], "g6e.48xlarge" = [...] }`.
- In any case, (type, TP, EP, PP, precision, dp_attention) **shapes** are checked for memory and coverage feasibility **before** being multiplied by fleet axes.

### 3.5 Fleet sizing by headroom, not an absolute replica grid (item 10)

- **Minimum fleet per shape.** For each feasible shape, find the minimum instance count N_min(shape) whose failure-free run meets q_min.
  - Bisection over instances uses failure-free runs on selection seeds: about 3–4 runs per shape.
  - Failure-free runs have low variance; their CRN-paired seeds are deterministic given the seed.
- **Searched fleet sizes:** {N_min, N_min+1, N_min+2, ⌈1.25·N_min⌉, ⌈1.5·N_min⌉} instances, deduplicated. Spot headroom is the quantity that matters.
- **Out-of-range minimum:** if N_min exceeds `max_instances` (spec), the shape is infeasible for this load.
- **Provenance:** the sizing runs are recorded and reused as the failure-free reference where their config matches.

### 3.6 Shape screen on failure-free cost (S2-compatible, item 6 of Part C)

- **Screen metric:** failure-free all-spot $/SLO-unit at N_min.
- **Keep:**
  - every shape within `screen_tol` (default 30%) of the best;
  - the best shape of each **instance size class** (8-GPU, 4-GPU, 2-GPU, 1-GPU), because spot losses favor small instances;
  - the best of each **precision** and **P/D-or-not** class.
- **Never pruned** by the screen: spot fraction, standby, policy, replace_at, or any environment axis. The screen only removes hardware/parallelism shapes, and only using failure-free evidence.
- **Pre-declared:** the screen and its parameters are fixed in the spec before any eviction run. The screened-out shapes and their screen metrics are reported, so readers can see what was excluded.
- **Robustness check:** for the headline cell, one eviction run per screened-out shape that lies within 50% of the best. If any of them beats c_A, the screen is reported as having failed for that cell.

### 3.7 P/D construction (items 11–12)

- Prefill and decode shapes are screened independently, on failure-free throughput per $ for their phase.
- P/D pairs are built only from survivors × the ratio grid.
- Spot fraction is **coupled across roles** by default (`spot_fraction_coupling = "same" | "independent"`).
- The weight source is resolved **per role**.

### 3.8 Correctness fixes

- **Item 5:** the planner's KV accounting uses the IL model TOML's real per-token bytes (including compressed/MLA/state) instead of GQA-only math. Until that is fixed, DP-attention is rejected for non-GQA models.
- **Item 13:** the coverage index key includes `kv_block_size`.

### 3.9 Hooks for upcoming features

- **PP:** a `pp` axis over divisors, with multi-instance replicas, when PP lands (separate design).
- **Speculative decoding:** a `spec` per-role axis (docs/design/specdec.md).
- In both cases the shape enumeration stays divisor-only, as in HTDYM.

## 4. Expected sizes

| Case | Today | After |
|---|---|---|
| Llama-70B over p5, p5en, g6e.{12,24,48}xl, g7e.{12,24,48}xl | 396 candidates | About 18 shapes, screen of about 72 failure-free runs, then about 6 shapes × 5 sizes × fleet axes ≈ 300 candidates |
| DSV4 aggregated | 726 | About 264 (about 26 shapes with MTP before the screen) |
| DSV4 P/D | About 4.6M raw per ratio | About 800–1,100 |

## 5. Open questions for review

1. Is the screen (failure-free $/SLO-unit at N_min, within 30%, plus class bests) safe against missing the eviction-optimal shape? What shape property could make a shape that loses failure-free win under evictions? (Smaller instances lose less per eviction; larger ones get bigger refunds.) Is keeping the best per size class enough?
2. Should N_min bisection use the interactive or the relaxed SLO, or both?
3. Should `concurrency = kv_derived` be in the default search, or only a sensitivity?
4. Is FP8 accuracy-equivalence acceptable for the headline claims, or should FP8 be reported separately?
