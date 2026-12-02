# Design: planner search v3 (deployment-parameter coverage)

Status: folded into arch.md §10.2 ("Search v3"); kept as reference. Implemented (`tools/planner/search3.py`, `sizing.py`); the shape screen stays deferred.

Status: **v2, FROZEN** (coordinator read 2026-12-02).

- **Inputs:**
  - `scratchpad/research-sail-search.md` (Sail Research "How to deploy your model" study + planner audit, 2026-12-02);
  - adversarial review of draft v1 (2026-12-02; findings C1–C3, M1–M8, m1–m8);
  - arch.md §6, §7, §10;
  - docs/schemas.md §5.
- **Coordinator decisions applied (2026-12-02):**
  1. The failure-free shape screen is **deferred** (§3.6, Appendix A).
  2. schemas §5 is bumped to **`experiment.v3`** (approved); v2 specs plan unchanged.
  3. FP8 is reported separately; `fp8` (ModelOpt static) is a sensitivity variant.
  4. `concurrency = "kv_derived"` is sensitivity-only.
  5. All four tractability levers of §3.10 are adopted.
  6. P/D is built per §3.7 with static pair rules.

## 1. Goal

Search every deployment parameter a real vLLM operator would set, with per-hardware coupling, **over every feasible shape**, without adaptive elimination on noisy (eviction) runs. The user has ruled that out. Every reduction in this design is either exact (provably cannot change any reported argmin) or static and pre-declared before any failure result. None ranks candidates on eviction-run outcomes.

This design amends schemas §5 (`experiment.v2` → `experiment.v3`) and run.v2 `[candidate]` (§3.0). All new keys are optional. A v2 spec plans byte-identically to today.

## 2. Lessons taken from Sail Research's HTDYM

HTDYM (github.com/sailresearchco/htdym @3701c574) is a roofline-based search over chips × PP×TP×EP divisor splits.

- **Batch size** is derived per candidate from its own memory, never a global grid.
- **Pruning** uses divisors only and drops options that can never win (no EP for dense models).
- **Normalization:** per-chip and per-dollar, so machines compare directly.

We keep our engine-level simulation (continuous batching, SLOs, eviction), which HTDYM explicitly doesn't model. We adopt its coupling (derived scheduler limits, derived fleet sizes) and its exact pruning (divisors, coverage, memory). We do not adopt ranking-based pruning (§3.6).

## 3. Changes

### 3.0 Schema changes (experiment.v3, run.v2 `[candidate]`)

- **`experiment.v3`** adds the following. Each is optional; absent means v2 behaviour.
  - `[search].variant`
  - `[search].concurrency`
  - dict-valued `[search.<role>].tp`
  - `[search.<role>].fleet`, `max_instances`, `on_demand_base`
  - `[search].pd_pairs`, `spot_fraction_coupling`
  - `[timing]` sentinels `"vllm_default"`
  - `[runs].long_horizon.n_ref_instances`
  - new `[budget].reduction_rules` kinds (§3.10)
- **run.v2 `[candidate]`** gains two optional keys. Both are included in `candidate_id`. Both are omitted at their defaults, so existing ids are unchanged.
  - `variant = "<registry variant name>"`, omitted for the model's default variant.
  - `scheduler_profile = "kv_derived"`, omitted for `vllm_default`.

  Rust `CandidateConfig` (spotlab/src/driver/config.rs, `deny_unknown_fields`) is extended accordingly.
- **schemas §5 amendment:** "`candidate_id` hashes all `[search.*]` choices: role, instance_type, tp, ep, pp, dp_attention, replicas, spot_fraction, standby, policy, replace_at, pd_ratio, **variant, scheduler_profile**."
- **Candidate identity invariant:** any two candidates whose run configs differ outside `[environment]`/`[lifecycle]`/`[network]`/seeds must have different `candidate_key`s. `enumerate_candidates` asserts this and refuses to plan otherwise.
  - Without it, engine variants silently merge in `argmin_J`, in per-rep pooling and in `dedup_on_demand`. The model TOML and scheduler live in `[engine]`, outside the candidate hash.

### 3.1 Per-hardware engine defaults

- `[timing].max_num_seqs` and `[timing].max_batched_tokens` accept an integer (override) or `"vllm_default"`. In v3, an absent key means `"vllm_default"`.
- `"vllm_default"` applies vLLM `EngineArgs.get_batch_defaults` **at the experiment's `backend_version`**: v0.32.0 (tag 5df63a72), `vllm/engine/arg_utils.py`. Settings:
  - usage context `OPENAI_API_SERVER` (`vllm serve`; `vllm/entrypoints/cli/serve.py`);
  - `performance_mode` not `"throughput"`.
- **Tiers.** The tier is keyed by a per-GPU entry in registry `[vllm_batch_tier]`, not recomputed from the catalog's nominal HBM:

| Tier | GPUs | `max_num_batched_tokens` | `max_num_seqs` |
|---|---|---|---|
| `ge160` (device memory ≥ 160 GiB) | b200_sxm | 16384 | 1024 |
| `ge70` (≥ 70 GiB, not A100) | h100_sxm, h200_sxm, rtx_pro_6000_server | 8192 | 1024 |
| `small` | l40s | 2048 | 256 |

- **Version dependence.** The table is version-dependent:
  - The `ge160` tier exists at v0.32.0 and on main but **not** at v0.19.0, where B200 falls in `ge70`.
  - main additionally keeps GB10 (cc 12.1) in `small`.
  - The registry tier table is therefore keyed by `backend_version`.
  - With `performance_mode = "throughput"`, both values double.
- **Clamps.** vLLM's clamps are applied, and are no-ops here:
  - `max_num_batched_tokens = min(max_num_seqs · max_model_len, ·)`;
  - `max_num_seqs = min(max_num_seqs, max_num_batched_tokens)`.
- **DP-attention.** The limits apply per DP rank (vLLM: per DP engine).
- **MoE batched-DP.** vLLM sets `max_num_batched_tokens = 256` when `use_batched_dp_moe` holds: all2all `deepep_low_latency`/`nixl_ep`, EP on, DP > 1 (v0.32.0 `config/parallel.py`). A DP-attention + EP shape declaring that all2all backend gets 256.
- **Recording.** The resolved values, the tier and the vLLM version are written to `candidates.parquet` and to `[engine.scheduler]`.
- **Sensitivity axis.** `[search].concurrency = ["vllm_default", "kv_derived"]` is **sensitivity-only** (§3.12).
  - `kv_derived`: `max_num_seqs = min(vllm_default, ⌊KV tokens per replica / mean reserved footprint⌋)`.
  - The reserved footprint is input + output tokens per request, as vLLM full-sequence admission reserves them.
  - It is labeled as an operator tuning choice and written as `scheduler_profile = "kv_derived"`.
- **Effect on f1f2.** In v3, f1f2's p5 shapes go from 256 to 1024 seqs, so every config changes. The f1f2 v2 results stay valid as a v2 experiment. A v3 rerun is a new experiment name.

### 3.2 Chunking and prefix caching

- **`chunk_size`.**
  - Absent: `long_prefill_token_threshold = 0`, so the chunk equals the token budget (vLLM V1 default).
  - An integer sets IL's `long_prefill_token_threshold`. IL applies a nonzero threshold regardless of `max_num_partial_prefills` (src/scheduler/scheduler.rs:1107), as vLLM V1 does.
  - The value is recorded.
  - v3 specs that want vLLM's default must omit `chunk_size`. f1f2's `chunk_size = 2048` would change its effective chunk from 8192 to 2048.
- **`prefix_caching`** is honored (IL flag; default on, as in vLLM).

### 3.3 Engine variants (precision)

- **Candidate-level only.** run.v2 has one `[engine].model`, and P/D KV transfer needs one KV dtype, so a variant applies to both roles.
- **Axis.** `[search].variant = ["bf16", "fp8dyn"]` (headline) plus `"fp8"` (sensitivity).
- **`kv_dtype` is a property of the variant, not an axis.**
  - Coverage has no bf16-weights + FP8-KV or fp8dyn + FP8-KV tuples. AISim's coverage memory run passes only `gemm_dtype`.
  - New (weights, KV) combinations need new coverage tuples compiled with an explicit `kvcache_quant_mode`.
- **Registry fields.** Each variant in `[models.<id>.variants.<name>]` declares:
  - `checkpoint`: the HF id actually served;
  - `coverage_label` and `coverage_precision`;
  - `il_toml`: resident bytes, which are also the bytes fetched at launch (spotlab-run loads `resident_weight_bytes`, build.rs:437);
  - `kv_dtype`: as vLLM v0.32.0 resolves `--kv-cache-dtype auto` for that checkpoint (`resolve_kv_cache_dtype_string`: the checkpoint's KV quant algo, else the model dtype);
  - `lifecycle_key`.

| Variant | Checkpoint | Coverage label / precision | KV | AISim provenance | Role |
|---|---|---|---|---|---|
| `bf16` | meta-llama Llama-3.1-70B (BF16) | `llama3.1-70b` / `checkpoint` | bf16 | ~85–96% silicon | headline |
| `fp8dyn` | pre-quantized **FP8-dynamic** checkpoint (llm-compressor `FP8_DYNAMIC`: FP8 weights on disk, dynamic per-token activations, no KV scheme) | `llama3.1-70b-fp8dyn` / `fp8` | bf16 | 85–95% silicon | headline (reported separately) |
| `fp8` | `nvidia/Llama-3.1-70B-Instruct-FP8` (ModelOpt static) | `llama3.1-70b-fp8` / `checkpoint` | **fp8** (from the checkpoint) | GEMMs 50–57% analytical | **sensitivity** |

- **`fp8dyn` loading.** `fp8dyn` is the pre-quantized checkpoint, **not** online `--quantization fp8` of the BF16 repo.
  - Online quantization would fetch ~141 GB of BF16 while IL charges ~70 GB, which halves recovery time in the variant's favour.
  - Online quantization stays unsupported until spotlab-run has a `load_bytes` separate from resident bytes.
- **Coverage.** No FP8 variant has B200 coverage, so those shapes are infeasible by coverage.
- **IL TOMLs.** Each variant needs `max_seq_len = 131072`. The existing `catalog/models/llama-3-70b-fp8.toml` has 8192 and would be rejected by `workload_max_context`. Add `spotlab/configs/models/llama-3.1-70b-fp8.toml`.
- **Planner plumbing.** `ctx.model`, `il_toml` and `coverage_label` become per variant in feasibility, in `engine_section` and in `replace_delay_s`; today they are per experiment (plan.py:893, :1004–1018).
- **`init_s`** resolves by model id at the cell level (tools/planner/defaults.py), so it cannot vary per candidate. Stated assumption: **init_s is equal across variants.**
- **Accuracy.** FP8 is **not** assumed accuracy-equivalent in headline claims (§3.12). The pooled cross-variant result carries the label "assumes FP8 accuracy equivalence" and cites the checkpoint's model-card evaluation table.

### 3.4 Shapes, per-instance-type TP, exact pruning

- **TP lists.** `tp` is a list (applies to every type) or a table `{ default = [...], "<type>" = [...] }`. `keep_first = "tp"` uses the type's own list.
- **Shape definition.** shape = (instance_type, tp, ep, pp, dp_attention, variant, scheduler_profile), with shape_key = id_of(that table).
  - Shapes = ⋃_type (type × tp_list(type) × ep × dp_attention × variant × scheduler_profile).
- **Shape-level checks.** Each shape is checked by `check_role` **once, at shape level**, before any fleet/spot/policy product. These are the replica-count-independent rules:
  - TP vs heads and GPUs;
  - EP;
  - HBM fit (one max unit);
  - coverage tuple and `measured_frac` label;
  - IL hardware.

  Packing and fleet rules are applied after sizing (§3.5). `shapes.parquet` lists every shape with all rejection reasons.
- **EP.** Dense models never expand EP. MoE EP is restricted to values present in coverage (EP ∈ {1, TP} today); other divisors are not enumerated.
- **Exact dominance (the only shape-level reduction).** Drop shape s when another shape s′ has all of the following:
  - the same GPU, GPU count, TP/EP/DPA, variant and profile;
  - the same NIC and per-instance weight-source rate;
  - a lower on-demand **and** spot price;
  - the cell's `per_type_hazard_ratio` mode is `equal`.

  It is logged as `dominated_by:<shape_key>`. For the 8-type Llama case this drops nothing: g6e.12xl and g6e.24xl differ in NIC, and g7e.12/24/48xl differ in GPU count.

### 3.5 Fleet sizing by headroom

- **Unit.** Instances per role. `replicas = N · (gpus_per_instance / tp)` is derived, and the `[candidate]` role table keeps its v2 form.
- **N_min(shape, slo).** The smallest N whose **pooled** failure-free Q over the **selection** reps is ≥ q_min.
  - Pooling is the ratio of sums, exactly as `argmin_J`.
  - The runs share t_end, seeds, workload copies, pool universe and cell `ff_key` with the main plan's failure-free runs, so probes are reusable.
- **Search.**
  - One capacity probe per shape (calibrate-style throughput at a deliberately large N) gives N₀ = ⌈λ·E / X_inst⌉.
  - Then evaluate N₀−1, N₀, N₀+1 and step outward until the pass/fail boundary is bracketed. Expect 3–4 probes × n_selection seeds per shape.
  - Q is not guaranteed monotone in N: prefix-cache hit rate and routing change with N. The rule is therefore "the smallest evaluated N that passes and whose N−1 fails", recorded with every probe.
- **Every SLO from the same probes.** Each run reports n_slo for every `[[slo]]`. N_min is computed per SLO, extending the bracket downward for weaker SLOs (relaxed Q ≥ interactive Q pointwise).
  - The fleet grid is the union over SLOs of {N_min(slo) + headroom}.
  - Each candidate records the (slo, label) pairs that produced it.
- **Grid.**
  - `fleet = { mode = "headroom", headroom = ["+0", "+1", "+2"] }` everywhere.
  - `"x1.25"` and `"x1.5"` apply **at headline cells only** (§3.10).
  - Sizes are deduplicated, and labels are kept as a list column.
  - N < N_min is never searched. Failure runs cannot raise Q above the failure-free value of the same fleet; standby adds to N, it is not part of it.
- **Bounds.**
  - `max_instances` per role. If N_min > max_instances, the shape is infeasible (`fleet:n_min_exceeds_max`).
  - N_min = max_instances is flagged (no headroom above).
- **Boundary flag.** If c_F at any cell lies at its shape's largest headroom label, the report flags "c_F at headroom boundary; regret is a lower bound". The grid is never extended adaptively.
- **Mixed fleets.**
  - `spot_fraction = [0.0, 0.5, 1.0]` plus `on_demand_base = ["n_min"]`. The latter means N_min on-demand instances and the N − N_min headroom on spot (AWS ASG `OnDemandBaseCapacity` pattern).
  - v3 writes the realized `spot_fraction = spot_instances / N`. Two choices yielding the same spot count are the same fleet with one id, deduplicated.
  - At N = N_min, `on_demand_base = n_min` is the all-on-demand fleet.
- **t_end.** Fleet sizing requires a numeric `[windows].t_end_s`, or `"auto"` with an explicit `[runs].long_horizon.n_ref_instances`.
  - Auto must not depend on sizing results. Today it uses the largest spot fleet (plan.py:707), which now depends on N_min.
  - Today's rule also gives the *smallest* fleets fewer than `min_losses`, so the report shows realized losses per candidate.
- **Pool universe.** Computed from the instance types of all statically feasible shapes before sizing. It never changes with N_min or with any reduction.

### 3.6 Shape screen: DEFERRED (off by default)

- v3 searches every feasible shape.
- A failure-free screen may be added later only as follows:
  - as a pre-declared **§10.2 budget reduction rule** (failure-free evidence only). It is **not** S2: arch §10.2 S2 forbids pruning candidates dominated only failure-free;
  - with the prune-safety certificate of Appendix A;
  - never on eviction-run outcomes.
- Appendix A records the analysis for that later decision.

### 3.7 P/D construction

- **Sizing by a single scale k.** For each ratio a:b in `pd_ratio` and each statically feasible (prefill shape, decode shape) pair (block size, KV dtype and variant equal):
  - prefill instances = k·a·u_p and decode instances = k·b·u_d, where u is instances per replica group;
  - N_min(pair, ratio) = the smallest k that passes q_min failure-free (§3.5 rules);
  - headroom labels apply to k.
- **Static pair rules (no throughput ranking).** `[search].pd_pairs`:
  - `"same_type"` (default): both roles on one instance type, any TP pair;
  - or an explicit list `[{prefill = "<shape>", decode = "<shape>"}, ...]`.
- **Spot coupling.** Spot fraction and on-demand base are **coupled across roles** by default (`spot_fraction_coupling = "same"`). `"independent"` is opt-in.
- **Standby** is searched on the decode role only, unless the spec lists it for prefill.
- **Weight source** is resolved per role.
  - Today `per_instance` takes the min over roles (`defaults.py:180–188`). It becomes per-role `[network]` values in run.v2 when the roles' types differ.
- **Aggregated vs P/D.** These are cross-experiment comparisons: two specs with the same cells, seeds and pool universe, reported side by side, not a joint argmin. plan.py makes the two forms exclusive within a spec.

### 3.8 Correctness fixes

- **Non-GQA KV.** The planner's DP-attention KV accounting uses the IL model TOML's real per-token bytes (compressed/MLA/state included) instead of GQA-only math.
  - Until that lands, DP-attention is rejected for models with `has_non_attention_kv` (DSV4: all 9 DPA shapes have a vacuous fit today).
  - TP-attention fits already use AISim coverage memory and are unaffected.
- **Coverage key.** The `CoverageIndex` key is (label, gpu, backend, backend_version, precision, tp, ep, kv_block_size). Today it omits block size and version, so a 32-block entry can shadow a 16-block one.

### 3.9 Hooks for upcoming features

- **PP:** a `pp` axis over divisors, with multi-instance replicas, when PP lands (separate design).
- **Speculative decoding:** a `spec` per-candidate axis (docs/design/specdec.md); it joins the shape key.
- In both cases the shape enumeration stays divisor-only, as in HTDYM.

### 3.10 Tractability levers and budget rules

None of these levers uses eviction-run outcomes.

1. **Failure-free serving-equivalence re-billing (exact).**
   - In a failure-free run, policy, `replace_at` and spot fraction do not change serving (no notices, no kills); only the bill differs.
   - The planner plans **one** failure-free run per (shape, N, standby, `standby_weights_resident`, seed). The bill-relevant siblings (spot fraction, policy table) are listed in its meta.
   - The analysis step `ff_rebill` derives each sibling's failure-free row: instance-hours × spot or on-demand price, with OPF standby billed.
   - Acceptance test: for one sibling per shape, a real failure-free run equals the re-billed row exactly.
2. **Cell-scoped static policy reduction.**
   - The full policy × `replace_at` axis (drain/replay × kill/notice, OPF with standby: 5 tables) runs **only at `headline_cells`**.
   - Elsewhere: `{ fix_policies = ["drain@notice", "overprovision_fallback"], except = "headline" }`.
   - F1 curves for the other tables are reported at the headline hazard only.
3. **Exact shape dominance only** (§3.4).
4. **Headroom `{+0, +1, +2}` by default.** `x1.25` and `x1.5` apply at headline cells only.

**Budget and reduction rules.**
- Sizing wall time counts toward `cpu_hours`; `done_s` already counts every ok index entry.
- Reduction rules are static or cell-scoped, pre-declared, and applied only before any failure result (existing runner rule). They never rank on outcomes.
- New rule kinds:
  - `{keep_first = "headroom", n}`;
  - `{fix_policies = [...], except = "headline"}`;
  - `{fix = "variant", value}`;
  - `{drop_types = [...]}`.
- `keep_first = "replicas"` is invalid with `fleet.mode = "headroom"`; the planner refuses it.

### 3.11 Staging and provenance

This follows the `calibrate` precedent: a tool runs spotlab-run and writes a JSON that `plan()` reads.

1. **`plan --stage shapes`** writes `shapes.parquet` (all shapes, keys, reasons, dominance log). It freezes the pool universe, cells, `ff_key`s and t_end (numeric, or from `n_ref_instances`).
2. **`size`** (new subcommand) loops as follows:
   - emit failure-free probe configs through the **same `run_config`**, with the representative candidate table = the first policy table in spec order, the largest spot fraction, and standby 0;
   - execute them with `Runner._execute` into the **same `--runs` directory**, with `meta.stage = "sizing"` and `meta.shape_key`;
   - read the summaries and decide the next probes.

   It writes `sizing.json` (`spotlab.sizing.v1`) containing:
   - spec hash, `shapes.parquet` hash, spotlab/AISim/IL commits, `spotlab-run` sha256, planner options;
   - every probe: N, planner_key, run_id, Q per SLO per rep, pooled Q;
   - rule name and version, and N_min per SLO.
3. **`plan --stage main --sizing sizing.json`** refuses on any hash, commit or option mismatch.
   - It records `sizing_hash` in `plan.json`, and `n_min_<slo>`, `headroom_labels` and the realized spot count in `candidates.parquet`.
   - Re-planning from the same spec and ledger yields byte-identical outputs.
   - The ledger path is an `Options` field, persisted by `options_dict`, so the runner's budget re-plan (`reduce_if_needed`) reuses it rather than re-sizing.
4. **Reuse and meta.**
   - Probes that coincide with main failure-free configs have the same planner_key, and the runner skips them.
   - The ledger (`analysis/ledger.py`) **re-joins meta from the main `plan.jsonl` by planner_key**, not from the executing index entry.
   - It drops `stage = "sizing"` rows that are not in the main plan. Otherwise an N_min−1 probe could pass the relaxed SLO and become c_A.
5. **Determinism.** Every decision is a pure function of the failure-free outputs, which are deterministic given seeds and binaries. Any commit or binary change invalidates `sizing.json`.

### 3.12 Reporting rules

- **F2 per variant class.** c_A, c_F, regret and P(c_A ≠ c_F) are reported within `bf16` and within `fp8dyn`.
  - A pooled cross-variant result is labeled "assumes FP8 accuracy equivalence".
  - `fp8` results appear only in a sensitivity table, with `measured_frac`.
- **F1 envelopes.** For each (spot, standby, policy) class, the envelope is chosen on selection reps and evaluated on held-out reps. A min over held-out estimates is a winner's curse. The all-on-demand line uses the same procedure.
- **`kv_derived`.** Sensitivity at the headline cell over all shapes, with its own N_min. The report states whether c_A, c_F or the regret sign changes.
- **c_A at the boundary.** c_A is always the fleet that just passes on the selection seeds, so `cA_violates_qmin` on held-out seeds will be frequent. This is inherent to c_A's definition and is reported, not corrected.
- **Labels.** Every point carries `measured_frac`. First-order points are labeled. Headroom-boundary c_F is flagged (§3.5).

## 4. Expected sizes

How the table was computed (script: `/tmp/claude-1000/-home-generic-account-Documents-networks-project/7b948792-f02f-454f-a9d6-9a908c416ae2/scratchpad/scripts/count_v3.py`):
- **Shapes:** the real planner `check_role` (coverage, HBM, TP rules) on a draft v3 spec. For DSV4, EP ∈ {1, TP} and DPA is rejected (§3.8).
- **N_min is an estimate**, not measured: N_min ∝ 1 / (GPUs × relative GPU speed × 1.3 for FP8), anchored at p5 TP4 BF16 = 3 instances (pilot: TP4×6 replicas, Q 0.953).
- **Seeds and cells:** f1f2's 2+2 seeds, hazards {3, 10, 30}/day, headline h = 10.
- **Cost:** 13 horizon-h × 15 s = 195 s per run (flat; per-run cost vs fleet size is unmeasured).
- **Candidates per size:** 1 all-on-demand + 5 policy tables × (spot 0.5, spot 1.0, plus `on_demand_base = n_min` above N_min).
- **Sizing:** 4 probes × 2 seeds per shape, an upper bound (some probes are reused).
- **"Levers":** §3.10 items 1, 2 and 4. Item 3 drops nothing here.

| Case | Shapes | Candidates | Sizing runs | FF runs | LH runs | Total runs | CPU-h |
|---|---:|---:|---:|---:|---:|---:|---:|
| Llama-70B, 8 types, `bf16` + `fp8dyn` (headline), no levers | 26 | 1,454 | 208 | 5,816 | 16,260 | 22,284 | 1,207 |
| same, **with levers** | 26 | 1,454 | 208 | 792 | 8,748 | 9,748 | **528** |
| Llama-70B, 8 types, + `fp8` sensitivity, no levers | 43 | 2,425 | 344 | 9,700 | 27,120 | 37,164 | 2,013 |
| same, **with levers** | 43 | 2,425 | 344 | 1,320 | 14,544 | 16,208 | **878** |
| Llama-70B `bf16` only, no levers | 9 | 483 | 72 | 1,932 | 5,400 | 7,404 | 401 |
| same, **with levers** | 9 | 483 | 72 | 264 | 2,952 | 3,288 | **178** |
| DSV4-Flash aggregated (p5, p5en, g7e.24/48xl), no levers | 9 | 451 | 72 | 1,804 | 5,040 | 6,916 | 375 |
| same, **with levers** | 9 | 451 | 72 | 248 | 2,832 | 3,152 | **171** |

Reference: f1f2 v2 is 33 candidates, 492 runs and about 27 CPU-h.

**Reading the table.**
- The full v3 search is about 6–30× the f1f2 budget even with the levers. Long-horizon runs dominate: about 90% of runs with the levers.
- The levers halve the cost.
- Further cuts must also be static and pre-declared. Options:
  - fewer hazard cells;
  - `{fix = "variant"}` (run `fp8dyn` as a second experiment);
  - `{drop_types}`;
  - more workers;
  - the deferred screen with its certificate (Appendix A).
- The budget must be set explicitly per experiment.

Feasible shapes found:
- **Llama `bf16`:** p5 TP4/8; p5en TP2/4/8; g6e.48xl TP8; g7e.24xl TP4; g7e.48xl TP4/8.
- **`fp8dyn` adds:**
  - p5 TP2; p5en TP1;
  - g6e.12xl/24xl TP4 and g6e.48xl TP4;
  - g7e.12xl TP2, g7e.24xl TP2, g7e.48xl TP2.

  `fp8` has the same 17 shapes.
- **DSV4:** p5 TP8 EP1/8; p5en TP4 EP1/4 and TP8 EP1/8; g7e.24xl TP4 EP4; g7e.48xl TP4 EP4 and TP8 EP8.

## 5. Stated limitations and fixed choices

- **Routing policy is fixed** (`kv_aware` entry, `kv_aware_decode`).
  - vLLM in-process `--data-parallel-size` with its internal load balancer is not modeled separately from separate servers behind the router.
  - DP within an instance *is* searched: replicas per instance = GPUs / TP.
  - One routing sensitivity is planned at the headline cell.
- **Spot diversification** across instance types or AZs within a role is not searched (single zone, one type per role). This is consistent with the role-level-heterogeneity scope.
- **Autoscaling is not modeled:** fleets are static per run.
- **`gpu_memory_utilization`** is fixed at the vLLM default 0.9 (IL workspace 0.10).
- **Quantized KV** is available only through variants with coverage (§3.3).
- **PP and spec-dec** are hooks only (§3.9).
- **Admission** is fixed at vLLM ≥ 0.19 full-sequence.
- **Engine:** one per experiment.
- **`init_s`** is equal across variants (§3.3).
- **N_min in §4** is estimated; real counts come from `size`.

## 6. Resolved questions

1. **Screen safety:** deferred. Analysis and certificate are in Appendix A.
2. **N_min SLO:** every SLO from the same probes; the fleet grid is the union (§3.5).
3. **`kv_derived`:** sensitivity-only (§3.1, §3.12).
4. **FP8:** reported separately; `fp8` is a sensitivity variant (§3.3, §3.12).

## Appendix A. Failure-free shape screen: selection-bias analysis (for the deferred decision)

Notation: S = kept shapes, C_S = candidates on S, J_ff = failure-free $/SLO-unit, J_e = $/SLO-unit at cell e.

1. **c_A is preserved only under strict conditions.**
   - c_A = argmin of J_ff over selection seeds. A screen leaves c_A unchanged only if its metric uses the same runs, seeds, t_end, SLO, q_min and price basis as c_A.
   - "All-spot at N_min" satisfies this only with a uniform discount.
   - Requirement: keep the best shape under every price basis c_A or F1 uses: per-type spot prices, and all-on-demand for F1's on-demand line.
2. **For F2 this is truncation of c_F's domain, not held-out estimation bias.**
   - Held-out reps are independent of the screen and of selection, so J_ho(c_A) and J_ho(c_F) are unbiased given the chosen pair.
   - The estimand becomes R_S = J(c_A) − min_{c∈C_S} J(c). At the population level R_S ≤ R_full ≤ the oracle regret, so "regret is a lower bound" still holds.
   - At finite samples (2 selection reps), a smaller set can *raise* realized regret through less winner's curse in c_F, so per-sample ordering is not guaranteed.
3. **It is selection on a proxy of the outcome, centred on c_A.** Survivors are failure-free-close to c_A. The screen is therefore:
   - anti-conservative for "regret ≈ 0 / failure-agnostic is fine" claims;
   - anti-conservative for P(c_A ≠ c_F), which is biased down; the bootstrap also holds S fixed and ignores screen variability;
   - anti-conservative for any "the failure-aware choice switches shape or hardware" claim;
   - conservative for "regret > 0".
4. **F1.** If the all-on-demand-best shape is kept, each spot envelope over S lies above the full-space envelope. The reported break-even hazard h* is then a lower bound (spot looks no better than it is).
5. **Shape properties that make a failure-free loser win under evictions:**
   - capacity granularity: blast radius 1/N_min and headroom cost per +1 instance;
   - variance of capacity loss under `fraction` victims: the mean is size-invariant, the variance f(1−f)/N is not;
   - under the `victim = count` alternative (F7), small instances win outright;
   - integer-rounding slack at N_min, i.e. free headroom;
   - recovery duration: weight bytes / per-instance network rate, NIC per type, FP8 halving bytes;
   - KV headroom to absorb survivors' load, and the concurrency cap;
   - in-flight work lost per eviction (larger replicas lose more under replay);
   - per-type hazard and discount.

   "Best per size class" covers only the first. The minimum safe keep set is the best per **instance type** × variant class, plus the all-on-demand-best shape.
6. **Prune-safety certificate (replaces "within 30%" and "one run within 50%").**
   - **Rule.** Prune shape s at cell e only if

     J_ff,sel(s, N_min(s)) · q_min · (1 − ρ̂_e) > J_e,sel(c_F,e).

   - **ρ̂_e** is an upper bound on the share of cost that evictions can *remove*: refunds plus unbilled replacement gaps, from the kept candidates' eviction bills at e.
   - **Assumption.** N_slo,e ≤ N_slo,ff per CRN seed. This is checkable on the kept shapes.
   - **q_min factor.** It bounds J_ff growth for N > N_min.
   - **Guarantee.** When the inequality holds, the selection-step argmin over the full space provably equals c_F, so the screen has zero search gap with no eviction run on s.
   - **Shapes that fail it** get audit eviction runs on the **same selection and held-out seeds**, compared against **c_F, not c_A**. Beating c_A is expected and is not a screen failure.
   - **Report:**
     - |S| / |shapes|;
     - the certificate status per pruned shape;
     - the audit search gap with a CI;
     - regret labeled "within S";
     - the speedup vs S0, as arch §10.2 requires.
