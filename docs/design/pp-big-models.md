# PP for big models and multi-GPU stages

**Status (2026-12-06).** Ten big-model PP shapes plan, run and match hand checks failure-free with one replica:

- Lone requests match closed forms to within 1.2e-5.
- Saturated runs match a trace-driven event replay of the pipeline exactly (18 runs, including the `max_num_seqs = 512` sensitivity).
- Qwen3-235B now has a single-node PP1 baseline on p5. Its lone check passes. Its saturated run is KV-bound, so the decode-only check does not apply to it (§3).

**Timing label.** "vLLM 0.32-class, sync V1 Q=P, per-stage split" (pp.md §3.3), with stage-local TP/EP AISim specs from `pp_coverage.json`. FP8 (`fp8dyn`, dynamic FP8 GEMMs) is a **sensitivity** and is reported separately from BF16 (AGENTS.md). Absolute numbers are vLLM 0.32-class.

**Where things live.**

| What | Path |
|---|---|
| Specs | `experiments/pp_big/*.toml`, from `make_specs.py`: one `_survey` (shapes stage), `_lone` and `_sat` per arm, plus the Qwen PP1 and `_seq512` arms |
| T(b) tables | `experiments/pp_big/tb_*.json`, from `experiments/pp_ladder/aisim_tb.py`, indexed by engine spec in `tables.json` |
| Burst driver | `experiments/pp_big/burst_big.sh`: runs every plan, traces the saturated runs, checks lone; exits nonzero on any missing or failed run |
| Pass pricing | `experiments/pp_ladder/aisim_price_passes.py` (AISim venv) writes `pp_passes.priced.json` per run |
| Checks | `python -m analysis.pp_ladder big --lone … --sat … --tables experiments/pp_big/tables.json` |

**Workflow.**

1. Burst runs the plans and reruns each saturated PP run with `SPOTLAB_PP_TRACE`. The rerun's `requests.parquet` must equal the original's.
2. `analysis.pp_trace` compacts the trace into `pp_passes.parquet` in the run directory.
3. Locally, `aisim_price_passes.py` prices every pass with AISim. The burst environment has no AISim Python.
4. `pp_ladder big` runs the checks.

## 1. What changed to make these shapes plan and run

- **Coverage** (`tools/coverage/candidates.py`, `pp_big` purpose). Added eight stage-local PP1 tuples, all usable:
  - 405B BF16 TP8 on H100, L40S and RTX PRO 6000;
  - 405B FP8 TP8 on L40S;
  - Qwen3-235B-A22B TP8 on H100 and L40S, each at EP1 and EP8.

  The new `PP1_BASELINE` list registers the Qwen H100 TP8 EP1/EP8 tuples as PP1 baselines too. It is kept separate from `EXTRA`, whose hash is test-guarded. `tools/coverage/add_baseline.py` appends these rows to `coverage.json` `tuples` idempotently. Don't use `report.py` for this: it rebuilds the file from `parts-pin` only and drops entries.
- **Replicated KV heads** (`tools/planner/feasibility.py`, `catalog.py`).
  - The rule `tp_not_divide_kv_heads` used to reject TP > num_kv_heads. vLLM replicates KV heads when tp % num_kv_heads == 0, so the planner now allows that case.
  - Each rank then holds one KV head: `ILModel.kv_bytes_per_rank` uses max(kv_heads/tp, 1).
  - A/B of the shapes stage over every v3 spec: only the four Qwen PP1 rows changed, and only by losing this reason. p5 PP1 EP1 and EP8 are now feasible; g6e PP1 stays infeasible (weights).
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
  - invalid flags are rejected: `--moe-tp` without `--moe-ep`, EP not dividing TP, moe_tp × moe_ep ≠ TP, and a `--max-batch` value not on the grid;
  - the committed 70B tables reproduce bit for bit.
- **Closed forms** (`analysis/pp_ladder.py`):
  - the TP > 1 hop model, read from the run manifest (`hop_model`, `hop_x`, `transmitted_rows`);
  - per-shape feasibility (`feasibility`), now including PP1;
  - the multi-shape `big` command.

  Steps 2–4 of the 70B ladder keep their original forms.
- **Saturated check by trace replay** (`analysis/pp_trace.py`). This replaces an earlier interval-level bound, which used `batch_mean` / `batch_max`. That bound could not tell which batches recur, and its max(busiest stage, slowest cycle) round missed waits where sender and receiver must both be ready. Example: PP2, alternating batches with 2 ms and 1 ms per stage and 1 ms hops. Both terms give 5 ms; the true round is 6 ms, and a unit test pins this. The replay is described in §3.
- **Pure-decode filter.** It is no longer used for PP > 1.
  - It remains only for the PP1 saturated check, since non-PP pools write no pass trace.
  - It classifies by pass occupancy: an interval counts only if neither it nor either neighbour has prefill, because a pass is binned where it starts and can run into the next interval.
  - It fails on missing or null fields, and when the longest mean pass is not shorter than an interval.
  - When nothing survives the filter, it reports the result as not applicable, with the preemption count.
- **Loud failures.**
  - `burst_big.sh` checks that the number of planned TOMLs equals the number of ok runs, and exits nonzero on a worker, trace or check failure.
  - `pp_ladder big` reads runs strictly: a missing index, an empty directory or a non-ok run raises. It exits 1 unless every result passes. A not-applicable result also counts as not passing.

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
| Qwen3-235B BF16 | p5.48xlarge TP8 EP1 / EP8 **PP1** | 94 | 58.8 | — | 270,022 | 0.39 / 0.41 | 55.04 |
| Qwen3-235B BF16 | g6e.48xlarge TP8 EP1 / EP8 PP2 | 47,47 | 29.4 | 28,788 | 460,608 | 0.45 / 0.46 | 60.26 |

All shapes use `gpu_memory_utilization` 0.9. The KV heads per rank are as follows:

- Llama 405B: one KV head per rank (8 heads over TP8).
- Llama 70B at TP4: two per rank.
- Qwen: one per rank with two copies (4 heads over TP8, replicated as vLLM does). That is 48,128 B per token per rank at PP1.

We hand-checked the 405B p5 PP2 shape: 50.73 GB/rank and 761,920 tokens, against the planner's 761,952. The difference is block rounding.

The Qwen p5 PP1 KV pool comes from AISim coverage (`engine.kv_blocks`) rather than the planner's per-stage block count. It is 7× smaller than PP2's on two nodes, because one node holds all 470 GB of weights.

**Infeasible or excluded:**

- 405B BF16 at PP1 does not fit anywhere (weights).
- 405B BF16 on g6e.48xlarge at PP2 is infeasible: 50.7 GB/rank of weights on a 48 GB L40S. PP3 is the smallest.
- Qwen BF16 on g6e.48xlarge at PP1 is infeasible (weights).
- 70B on g6e.12xlarge TP4 PP1 is infeasible: 41,000 KV tokens, less than one full 126,527-token Mooncake request.
- p4d (A100) is not in the instance catalog, and AISim's A100 tables cover only vLLM 0.14. It is excluded rather than mislabeled.

## 3. Measured vs predicted (burst run `4c6c91c6da5c47a5933d795bb886b025`)

These runs are failure-free, with one replica and the `vllm_restart` policy.

**Lone.** Each run serves 1,024 input / 128 output tokens per request, one request at a time. The closed form is:

- TTFT = T_prefill(1024) + (P−1)·x(1024);
- TPOT = T_decode(1, mean decode context) + (P−1)·x(1).

Here x is the hop time from the run's manifest: latency plus wire bytes over the rate. The rate is min(NIC side, flow cap). On TP > 1 the wire bytes are padded to the CUDA-graph capture size and summed over TP slices. All twelve shapes pass with |rel| ≤ 1.2e-5, which is consistent with exact agreement up to float rounding.

| Shape | TTFT ms | TPOT ms | x(1024) ms | Hop |
|---|---|---|---|---|
| 70B g6e.12xlarge TP4 PP2 | 376.19 | 52.34 | 2.784 | IP 100 µs, 100 Gb/s |
| 405B p5 PP2 | 182.76 | 40.61 | 0.198 | RDMA 30 µs, 3,200 Gb/s |
| 405B g7e.48xlarge PP2 | 934.82 | 79.94 | 0.519 | IP, 1,280 Gb/s (flow cap 10 × 16 streams × TP8 binds below the NIC) |
| 405B g6e.48xlarge PP3 | 1,213.55 | 152.26 | 1.442 | IP, 400 Gb/s |
| 405B FP8 p5 PP2 (sens.) | 154.88 | 24.67 | 0.198 | RDMA |
| 405B FP8 g6e.48xlarge PP2 (sens.) | 1,079.49 | 94.45 | 1.442 | IP |
| Qwen p5 EP1 / EP8 PP2 | 52.70 / 55.79 | 9.61 / 10.75 | 0.072 | RDMA |
| Qwen p5 EP1 / EP8 **PP1** | 52.63 / 55.72 | 9.58 / 10.72 | — | — |
| Qwen g6e.48xlarge EP1 / EP8 PP2 | 290.41 / 292.12 | 14.55 / 16.19 | 0.436 | IP |

Qwen p5 PP2 adds only the hop to PP1's lone latency.

**Saturated: trace replay.** Each run uses 4,096 requests of 128 input / 512 output tokens.

The check rebuilds the pipeline from the run's own pass sequence. For every pass k, the traced batch composition is priced with AISim (`aisim_price_passes.py`) to get T(k). It is split per stage as τ_s = (n_s/L)(T − E) + e_s, and each hop is priced as x(k) from the wire bytes. An event replay then reruns vLLM's sync V1 Q = P semantics:

- stage 0 is FIFO;
- a stage holds a batch from the start of its inbound hop until its outbound hop ends (the last stage until compute end);
- a hop starts when the sender has finished and the receiver is free;
- batches retire in order, and a new batch is submitted when the batch that triggered it retires, plus any observed scheduler slack.

The check compares four things:

- pricing: AISim T split against the trace's `stage_tau`;
- hops;
- the replayed output rate against the observed rate over the steady backlogged window (the first and last backlogged intervals are dropped);
- drift of predicted against observed retire times.

Tolerances are 0.5% for pricing and 1% for rate and drift.

So mixed and prefill passes are priced as they occurred, and no pure-decode filter or batch-size assumption is needed. This is a check of the integration (AISim pricing → per-stage split → pipeline mechanics), not an independent prediction.

All 18 PP > 1 runs pass exactly: pricing ≤ 2.2e-16, hops ≤ 8.4e-10, rate rel 0, drift 0. No window pass had scheduler slack. "Rows" are each decode batch's p05–p95 in the window; mixed passes are 0.8–1.8% of window passes.

| Shape | max_num_seqs | Rows p05–p95 | Observed = replayed tok/s |
|---|---|---|---|
| 70B g6e.12xlarge TP4 PP2 | 256 | 121–135 | 2,251 |
| 405B p5 PP2 | 1,024 | 486–538 | 7,865 |
| 405B p5 PP2 | 512 (sens.) | 248–264 | 6,721 |
| 405B g7e.48xlarge PP2 | 1,024 | 486–538 | 1,604 |
| 405B g7e.48xlarge PP2 | 512 (sens.) | 251–261 | 1,457 |
| 405B g6e.48xlarge PP3 | 256 | 76–94 | 897 |
| 405B FP8 p5 PP2 (sens.) | 1,024 | 486–538 | 7,581 |
| 405B FP8 p5 PP2 (sens.) | 512 | 248–264 | 5,876 |
| 405B FP8 g6e.48xlarge PP2 (sens.) | 256 | 121–135 | 952 |
| Qwen p5 EP1 PP2 | 1,024 | 486–538 | 20,526 |
| Qwen p5 EP1 PP2 | 512 (sens.) | 248–264 | 12,707 |
| Qwen p5 EP8 PP2 | 1,024 | 486–538 | 20,410 |
| Qwen p5 EP8 PP2 | 512 (sens.) | 248–264 | 12,372 |
| Qwen g6e.48xlarge EP1 PP2 | 256 | 121–135 | 1,838 |
| Qwen g6e.48xlarge EP8 PP2 | 256 | 121–135 | 1,804 |

These numbers differ from the round-1 table, which used a different window (pure-decode intervals only) and a different, now removed, bound. They are window rates, not peak decode rates.

**Qwen p5 PP1 saturated: not applicable.** Non-PP pools write no pass trace, so PP1 falls back to the decode-only interval check. On this workload the 270,022-token pool is KV-bound:

- at 1,024 seqs: 3,461 (EP1) and 3,505 (EP8) preemptions in the backlogged intervals, about 210 per interval, with about 650–680 sequences running;
- at 512 seqs: 632 preemptions, about 480 running.

Every backlogged interval has re-prefill nearby, so the decode bound does not apply. The check reports `applicable: false`, which is not a pass. The observed rates are:

- 1,024 seqs: about 10.4–10.8k tok/s;
- 512 seqs: about 9.7k tok/s.

PP2 on two p5s gives about 20.4–20.5k tok/s, so it is roughly the same per instance with about 7× the KV pool. Validating PP1 saturated exactly needs a per-pass trace for non-PP pools (§5).

## 4. Finding: the 512-row CUDA-graph step and max_num_seqs

AISim prices a dense decode step above vLLM's largest capture size (512) as eager. Examples:

| Model | T(512) ms | T(513) ms | Change |
|---|---|---|---|
| 405B FP8 H100 TP8 | 84.9 | 123.9 | +46% |
| 405B BF16 H100 TP8 | 100.2 | 111.8 | +12% |
| 405B RTX PRO 6000 TP8 | 484 | 510 | +5% |
| Qwen H100 EP8 | 45.4 | 45.4 | no step |

The `vllm_default` tier has 1,024 sequences on H100 and RTX PRO 6000. At PP2 that splits into two batches of about 486–538 rows, so most rounds put one batch over the limit.

A real vLLM deployment does run batches above the capture size eagerly, so the mechanism is real. Its size depends on AISim's eager penalty, which we have not checked independently.

**Sensitivity: max_num_seqs = 512.** This keeps each PP2 batch at about 256 rows, all under the capture limit. It is **slower everywhere**, because the smaller batches lose more throughput than the eager step costs:

| Shape | 1,024 | 512 | Change |
|---|---|---|---|
| 405B p5 PP2 | 7,865 | 6,721 | −15% |
| 405B g7e.48xlarge PP2 | 1,604 | 1,457 | −9% |
| 405B FP8 p5 PP2 (sens.) | 7,581 | 5,876 | −22% |
| Qwen p5 EP1 / EP8 PP2 | 20,526 / 20,410 | 12,707 / 12,372 | −38% / −39% |

**Default kept: report the 1,024-sequence tier as is, with 512 as a sensitivity.** Sweeps of these shapes should carry the `_seq512` variant only if the analysis needs it. The specs are `experiments/pp_big/*_seq512_sat.toml`; the `max_num_seqs` override sits in the timing block.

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
  - Qwen on g6e.48xlarge needs PP2 (it does not fit one L40S node), so that is the real Qwen PP case.
  - Qwen p5 PP1 fits but is KV-bound on the saturated workload. Qwen p5 PP2 versus PP1 is mostly a KV-capacity comparison.
- **The pass trace is not a run output.**
  - The saturated check gets it by a traced rerun, verified to reproduce `requests.parquet` exactly. That reruns each saturated run once.
  - Smallest output addition: an outputs option that writes the compact `pp_passes.parquet` with each run. It should cover P = 1 pools too, which would also make the PP1 saturated check exact and retire the decode-only filter. That is a Rust driver change and was left out of this round.

## 6. Ready for a sweep

| Shape | Status |
|---|---|
| 405B BF16 g7e.48xlarge PP2, p5 PP2, g6e.48xlarge PP3 | Ready (headline arm) |
| 70B BF16 g6e.12xlarge TP4 PP2 | Ready |
| Qwen3-235B BF16 g6e.48xlarge TP8 EP1 / EP8 PP2 | Ready, with the low `measured_frac` label |
| Qwen3-235B BF16 p5 TP8 EP1 / EP8 PP2 | Ready, with the low `measured_frac` label |
| Qwen3-235B BF16 p5 TP8 EP1 / EP8 PP1 | Ready as the single-node baseline. Lone validated; saturated is KV-bound (not validated exactly). |
| 405B FP8 g6e.48xlarge PP2, p5 PP2 | Ready **as a sensitivity only**. On p5, compare against FP8 PP1. |
| `max_num_seqs = 512` variants (H100, RTX PRO 6000) | Validated; sensitivity only (§4) |

## 7. Runs

| Burst run | Purpose |
|---|---|
| `3daa4e9bc3a2402c806dddf41296a5ec` | Round 1 ladder: 8 specs, lone + sat, commit 156193a |
| `e1b408c669404528aacb26df49bd09d7` | Round 1 gate at 156193a |
| `4c6c91c6da5c47a5933d795bb886b025` | Ladder at ef32d8a: 13 plans (5 lone, 8 sat), 31 runs ok, traced reruns identical, lone checks pass |
| `63e211ef18fb4d3291d3e5f8422ce982` | Gate: 1,001 Python passed (13 skipped), all Rust passed, PP1 byte-identity check passed |

The `spotlab-inputs` dataset (sha aa6ea5ac…) was restaged with the new specs and workloads, a superset of the previous upload. Saturated passes were priced locally with the AISim venv.
