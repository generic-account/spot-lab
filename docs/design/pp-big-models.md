# PP for big models and multi-GPU stages

**Status (2026-12-06).** Ten big-model PP shapes plan, run and match hand closed forms when failure-free with one replica. Lone requests match to within 1.2e-5. Saturated throughput matches to within 2.7%.

**Timing label.** "vLLM 0.32-class, sync V1 Q=P, per-stage split" (pp.md §3.3), with stage-local TP/EP AISim specs from `pp_coverage.json`. FP8 (`fp8dyn`, dynamic FP8 GEMMs) is a **sensitivity** and is reported separately from BF16 (AGENTS.md). Absolute numbers are vLLM 0.32-class.

**Where things live.**

| What | Path |
|---|---|
| Specs | `experiments/pp_big/*.toml`, from `make_specs.py`: one `_survey` (shapes stage), `_lone` and `_sat` per arm |
| T(b) tables | `experiments/pp_big/tb_*.json`, from `experiments/pp_ladder/aisim_tb.py`, indexed by engine spec in `tables.json` |
| Burst driver | `experiments/pp_big/burst_big.sh` |
| Checks | `python -m analysis.pp_ladder big --lone … --sat … --tables experiments/pp_big/tables.json` |

## 1. What changed to make these shapes plan and run

- **Coverage** (`tools/coverage/candidates.py`, `pp_big` purpose). Added eight stage-local PP1 tuples, all usable:
  - 405B BF16 TP8 on H100, L40S and RTX PRO 6000;
  - 405B FP8 TP8 on L40S;
  - Qwen3-235B-A22B TP8 on H100 and L40S, each at EP1 and EP8.
- **Missing spec.** The legacy H100 405B FP8-dynamic spec `fbddb818f8a72dc3` was not compiled, which blocked the p5 FP8 plan. Now compiled; the sha is verified.
- **Registry** (`tools/planner/registry.toml`). Llama-3.1-405B gets explicit `bf16` (headline) and `fp8dyn` (sensitivity) variants. There is a new engine model `spotlab/configs/models/llama-3.1-405b-fp8dyn.toml`: FP8 weights with BF16 scales and BF16 embedding and norms, about 410 GB.
- **MoE weight streams** (`qwen3-235b-a22b.toml`). Weights are split into a routed-expert stream (with `routing`) and a dense stream, totals unchanged. EP = TP needs this: `PpLayout::resolve` refuses EP > 1 without a routed stream.
- **Workloads** (`experiments/pp_ladder/make_workloads.py`):
  - `sat4k`: 4,096 requests, so 1,024-sequence tiers (H100, RTX PRO 6000) stay backlogged;
  - variants at 40,960 context for Qwen.

  The existing c131072 files are byte-identical.
- **T(b) tables** (`aisim_tb.py`):
  - new flags `--moe-tp/--moe-ep`, `--gemm-quant-mode` and `--max-batch`;
  - batch points to 1,024, with dense points at 513–576 because of the CUDA-graph step in §4;
  - the committed 70B tables reproduce bit for bit.
- **Closed forms** (`analysis/pp_ladder.py`):
  - the TP > 1 hop model, read from the run manifest (`hop_model`, `hop_x`, `transmitted_rows`);
  - per-shape feasibility (`feasibility`);
  - the multi-shape `big` command;
  - the unequal-batch saturated bound (`pipeline_batches`, `saturated_rate_batches`) and a pure-decode filter (`steady_intervals(decode_only=True)`).

  Steps 2–4 of the 70B ladder keep their original forms.

No Rust scheduler or driver code was changed.

## 2. Shapes and feasibility

From the planner `shapes` stage on the Mooncake conversation workload at the model's context: 131,072 for Llama, 40,960 for Qwen. `measured_frac` is the share of the Mooncake traffic that AISim's measured range covers, as a sweep sees it. KV tokens are per replica (all stages); the memory columns are per rank.

| Arm | Shape | Layers per stage | Weights GB/rank | KV blocks (tightest stage) | KV tokens / replica | measured_frac | On-demand $/h |
|---|---|---|---|---|---|---|---|
| 70B BF16 | g6e.12xlarge TP4 PP2 | 40,40 | 17.6 | 34,914 | 558,624 | 0.77 | 20.99 |
| 405B BF16 | p5.48xlarge TP8 PP2 | 63,63 | 50.7 | 47,622 | 761,952 | 0.74 | 110.08 |
| 405B BF16 | g7e.48xlarge TP8 PP2 | 63,63 | 50.7 | 77,581 | 1,241,296 | 0.87 | 66.29 |
| 405B BF16 | g6e.48xlarge TP8 PP3 | 42,42,42 | 34.0 | 18,961 | 303,376 | 0.85 | 90.39 |
| 405B FP8 (sens.) | p5.48xlarge TP8 PP2 | 63,63 | 25.6 | 96,257 | 1,540,112 | 0.68 | 110.08 |
| 405B FP8 (sens.) | g6e.48xlarge TP8 PP2 | 63,63 | 25.6 | 28,849 | 461,584 | 0.84 | 60.26 |
| Qwen3-235B BF16 | p5.48xlarge TP8 EP1 / EP8 PP2 | 47,47 | 29.4 | 119,144 | 1,906,304 | 0.39 / 0.41 | 110.08 |
| Qwen3-235B BF16 | g6e.48xlarge TP8 EP1 / EP8 PP2 | 47,47 | 29.4 | 28,788 | 460,608 | 0.45 / 0.46 | 60.26 |

All shapes use `gpu_memory_utilization` 0.9. The KV heads per rank are as follows:

- Llama 405B: one KV head per rank (8 heads over TP8).
- Llama 70B at TP4: two per rank.
- Qwen: one per rank with two copies (4 heads over TP8, replicated as vLLM does).

We hand-checked the 405B p5 PP2 shape: 50.73 GB/rank and 761,920 tokens, against the planner's 761,952. The difference is block rounding.

**Infeasible or excluded:**

- 405B BF16 at PP1 does not fit anywhere (weights).
- 405B BF16 on g6e.48xlarge at PP2 is infeasible: 50.7 GB/rank of weights on a 48 GB L40S. PP3 is the smallest.
- 70B on g6e.12xlarge TP4 PP1 is infeasible: 41,000 KV tokens, less than one full 126,527-token Mooncake request.
- p4d (A100) is not in the instance catalog, and AISim's A100 tables cover only vLLM 0.14. It is excluded rather than mislabeled.

## 3. Measured vs predicted (burst run `3daa4e9bc3a2402c806dddf41296a5ec`)

These runs are failure-free, with one replica and the `vllm_restart` policy.

**Lone.** Each run serves 1,024 input / 64 output tokens per request, one request at a time. The closed form is:

- TTFT = T_prefill(1024) + (P−1)·x(1024);
- TPOT = T_decode(1, ctx 1088) + (P−1)·x(1).

Here x is the hop time from the run's manifest: latency plus wire bytes over the rate. The rate is min(NIC side, flow cap). On TP > 1 the wire bytes are padded to the CUDA-graph capture size and summed over TP slices. All ten shapes pass with |rel| ≤ 1.2e-5, which is consistent with exact agreement up to float rounding.

| Shape | TTFT ms | TPOT ms | x(1024) ms | Hop |
|---|---|---|---|---|
| 70B g6e.12xlarge TP4 PP2 | 376.19 | 52.34 | 2.784 | IP 100 µs, 100 Gb/s |
| 405B p5 PP2 | 182.76 | 40.61 | 0.198 | RDMA 30 µs, 3,200 Gb/s |
| 405B g7e.48xlarge PP2 | 934.82 | 79.94 | 0.519 | IP, 1,280 Gb/s (flow cap 10 × 16 streams × TP8 binds below the NIC) |
| 405B g6e.48xlarge PP3 | 1,213.55 | 152.26 | 1.442 | IP, 400 Gb/s |
| 405B FP8 p5 PP2 (sens.) | 154.88 | 24.67 | 0.198 | RDMA |
| 405B FP8 g6e.48xlarge PP2 (sens.) | 1,079.49 | 94.45 | 1.442 | IP |
| Qwen p5 EP1 / EP8 PP2 | 52.70 / 55.79 | 9.61 / 10.75 | 0.072 | RDMA |
| Qwen g6e.48xlarge EP1 / EP8 PP2 | 290.41 / 292.12 | 14.55 / 16.19 | 0.436 | IP |

**Saturated.** Each run uses 4,096 requests of 128 input / 512 output tokens, at a mean decode context of 384. The check compares output tokens/s over steady, backlogged, **pure-decode** intervals against the bound below. The P in-flight batches are taken from each interval's `batch_mean` / `batch_max`: one batch at the maximum, and the other P−1 batches share the remaining rows. The round time is the larger of two bounds:

- the busiest stage, Σ_k (τ_s(b_k) + k_s·x(b_k));
- the dependency cycle of the slowest batch, max_k (T(b_k) + (P−1)·x(b_k)). A batch can't re-enter stage 0 before it retires.

The rate is then Σ b_k / round.

| Shape | b mean / max | Observed tok/s | Predicted tok/s | rel |
|---|---|---|---|---|
| 70B g6e.12xlarge TP4 PP2 | 128 / 134.5 | 2,498 | 2,530 | −1.3% |
| 405B p5 PP2 | 512 / 533.0 | 8,857 | 8,926 | −0.8% |
| 405B g7e.48xlarge PP2 | 512 / 530.1 | 1,929 | 1,952 | −1.2% |
| 405B g6e.48xlarge PP3 | 85.3 / 92.8 | 962 | 964 | −0.2% |
| 405B FP8 p5 PP2 (sens.) | 512 / 532.4 | 8,243 | 8,258 | −0.2% |
| 405B FP8 g6e.48xlarge PP2 (sens.) | 128 / 133.8 | 1,088 | 1,118 | −2.7% |
| Qwen p5 EP1 PP2 | 512 / 533.3 | 21,915 | 22,032 | −0.5% (3 intervals) |
| Qwen p5 EP8 PP2 | 512 / 533.3 | 22,153 | 22,255 | −0.5% (3 intervals) |
| Qwen g6e.48xlarge EP1 PP2 | 128 / 134.4 | 1,921 | 1,924 | −0.2% |
| Qwen g6e.48xlarge EP8 PP2 | 128 / 134.4 | 1,887 | 1,891 | −0.2% |

The tolerance is 10%. Observations sit at or just below the bound, as they should.

**How the saturated form got here.** The first pass used the ladder's equal-batch b / max_s(τ_s + k_s·x) over all backlogged intervals. It missed by −9% to −37%, and 6 of 10 shapes failed. Per-batch traces (`SPOTLAB_PP_TRACE`) showed two causes, neither of them a simulator bug:

1. The backlogged intervals included cohort-transition prefill bursts, which a decode bound doesn't price.
2. With 1,024-sequence tiers at PP2, the two in-flight batches alternate around 524 and 500 rows. That straddles the 512-row CUDA-graph capture limit (§4). The larger batch's own dependency cycle then sets the round.

The form was revised **after seeing the data**, as the 70B ladder's per-stage split was. It is a check of the integration, not an independent prediction.

## 4. Finding: the 512-row CUDA-graph step at 1,024-sequence tiers

AISim prices a dense decode step above vLLM's largest capture size (512) as eager. Examples:

| Model | T(512) ms | T(513) ms | Change |
|---|---|---|---|
| 405B FP8 H100 TP8 | 84.9 | 123.9 | +46% |
| 405B BF16 H100 TP8 | 100.2 | 111.8 | +12% |
| 405B RTX PRO 6000 TP8 | 484 | 510 | +5% |
| Qwen H100 EP8 | 45.4 | 45.4 | no step |

The `vllm_default` tier has 1,024 sequences on H100 and RTX PRO 6000. At PP2 that splits into about 512-row batches, and any imbalance puts one batch over the limit every round. For 405B FP8 on p5 this costs about 30% of throughput compared with balanced 512-row batches.

A real vLLM deployment does run batches above the capture size eagerly, so the mechanism is real. Its size depends on AISim's eager penalty, which we have not checked independently. This is worth raising for sweeps of these shapes, because the max_num_seqs choice interacts with PP. We report it here and do not tune it away.

## 5. Caveats

- **Extrapolation (`measured_frac`).**
  - Llama shapes: 0.68–0.87 of Mooncake traffic inside AISim's measured range.
  - Qwen at 40,960 context: about 0.39–0.46, so most of Qwen's priced traffic is extrapolated.

  Label every result with its `measured_frac`.
- **TP inside a stage.**
  - The hop carries each TP rank's slice of the hidden state.
  - The receive-side all-gather that rebuilds the full activation over NVLink/PCIe is not modeled separately. It is small next to a stage's compute, but at the shortest stage times (Qwen p5, about 5 ms per stage) it may matter more.
  - TP collectives within a stage are in AISim's T.
- **FP8 is a sensitivity.** About half of `fp8dyn` timing is analytical (AGENTS.md). Never pool it with BF16.
- **Realism.**
  - 405B FP8 fits a single p5 at PP1 (318k KV tokens). FP8 p5 PP2 is therefore a capacity choice, not a necessity.
  - Qwen BF16 (about 470 GB) also fits one p5. Its single-node comparator is blocked by the legacy planner rule `tp_not_divide_kv_heads` (4 KV heads, TP8), even though vLLM replicates KV heads, and there is no legacy BF16 tuple. Until that is fixed, Qwen p5 PP2 has no fair PP1 baseline.
  - Qwen on g6e.48xlarge needs PP2 (it does not fit one L40S node), so that is the real Qwen PP case.
- **Short Qwen p5 sat runs.** These have only 3 pure-decode intervals. The match is tight, but the sample is small.

## 6. Ready for a sweep

| Shape | Status |
|---|---|
| 405B BF16 g7e.48xlarge PP2, p5 PP2, g6e.48xlarge PP3 | Ready (headline arm) |
| 70B BF16 g6e.12xlarge TP4 PP2 | Ready |
| Qwen3-235B BF16 g6e.48xlarge TP8 EP1 / EP8 PP2 | Ready, with the low `measured_frac` label |
| 405B FP8 g6e.48xlarge PP2, p5 PP2 | Ready **as a sensitivity only**. On p5, compare against FP8 PP1. |
| Qwen3-235B BF16 p5 PP2 | Runs and validates, but **not ready for a headline comparison**. It needs the KV-head-replication fix in the legacy planner rule, plus a PP1 tuple, to give it a single-node baseline. |

The 1,024-sequence tier's 512-row step (§4) applies to every H100 and RTX PRO 6000 PP2 sweep. Decide whether to report it as is or sweep `max_num_seqs` before reading those cost comparisons.

## 7. Runs

| Burst run | Purpose |
|---|---|
| `3daa4e9bc3a2402c806dddf41296a5ec` | Ladder: 8 specs, lone + sat, commit 156193a, `spotlab-run` sha 3426d05b… |
| `e1b408c669404528aacb26df49bd09d7` | Gate at 156193a. 994 Python passed, all Rust passed, PP1 byte-identity check passed. |

The `spotlab-inputs` dataset was restaged with the new specs and workloads (a superset of the previous upload).
