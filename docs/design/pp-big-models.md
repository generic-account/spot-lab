# PP for big models and multi-GPU stages

**Status (2026-12-06).** Ten big-model PP shapes plan, run and match hand checks failure-free with one replica:

- Lone requests match closed forms to within 1.2e-5.
- Saturated runs match an event replay derived from vLLM's sync V1 Q = P rules exactly: 19 runs, 15 PP > 1 and 4 PP1, including the `max_num_seqs = 512` sensitivity. Submit, per-stage compute, hop and retirement times agree in absolute time (≤ 1.1e-13 s), and wire bytes match the model dimensions.
- Qwen3-235B has a single-node PP1 baseline on p5. Its lone and saturated checks pass (§3).
- Runs can write per-pass tables (`spotlab-run --passes`, schemas §6.7.9) for every pool; the replay reads them directly.

**Timing label.** "vLLM 0.32-class, sync V1 Q=P, per-stage split" (pp.md §3.3), with stage-local TP/EP AISim specs from `pp_coverage.json`. FP8 (`fp8dyn`, dynamic FP8 GEMMs) is a **sensitivity** and is reported separately from BF16 (AGENTS.md). Absolute numbers are vLLM 0.32-class.

**Where things live.**

| What | Path |
|---|---|
| Specs | `experiments/pp_big/*.toml`, from `make_specs.py`: one `_survey` (shapes stage), `_lone` and `_sat` per arm, plus the Qwen PP1 and `_seq512` arms |
| T(b) tables | `experiments/pp_big/tb_*.json`, from `experiments/pp_ladder/aisim_tb.py`, indexed by engine spec in `tables.json` |
| Burst driver | `experiments/pp_big/burst_big.sh`: runs every plan (saturated ones with `--passes`), checks planned keys and lone; exits nonzero on any failed job, missing or unexpected run |
| Pass pricing | `experiments/pp_ladder/aisim_price_passes.py` (AISim venv) writes `pp_passes.priced.json` per run |
| Checks | `python -m analysis.pp_ladder big --lone … --sat … --tables experiments/pp_big/tables.json` |

**Workflow.**

1. Burst runs the plans. Saturated runs write the per-pass tables (`planner run --passes`); there is no traced rerun.
2. Locally, `aisim_price_passes.py` prices every pass with AISim. The burst environment has no AISim Python.
3. `pp_ladder big` runs the checks.

## 1. What changed to make these shapes plan and run

- **Coverage** (`tools/coverage/candidates.py`, `pp_big` purpose). Added eight stage-local PP1 tuples, all usable:
  - 405B BF16 TP8 on H100, L40S and RTX PRO 6000;
  - 405B FP8 TP8 on L40S;
  - Qwen3-235B-A22B TP8 on H100 and L40S, each at EP1 and EP8.

  The new `PP1_BASELINE` list registers the Qwen H100 TP8 EP1/EP8 tuples as PP1 baselines too. It is kept separate from `EXTRA`, whose hash is test-guarded. `tools/coverage/add_baseline.py` appends these rows to `coverage.json` `tuples` idempotently. Don't use `report.py` for this: it rebuilds the file from `parts-pin` only and drops entries.
- **Replicated KV heads** (`tools/planner/feasibility.py`, `catalog.py`, `speculation.py`).
  - The rule `tp_not_divide_kv_heads` used to reject TP > num_kv_heads. vLLM replicates KV heads when tp % num_kv_heads == 0, so the planner now allows that case.
  - Each rank then holds one KV head: `ILModel.kv_bytes_per_rank` uses max(kv_heads/tp, 1).
  - The same rule covers weights. vLLM replicates the K/V projection weights too, so the fallback memory fit uses `ILModel.weight_bytes_per_rank(tp)`: weights/tp plus the replicated K/V share, count·2·hidden·head_dim·bytes·(1 − kv_heads/tp) per rank. For Qwen at TP8 that adds 94 MiB per rank. The drafter KV of speculative decoding uses the same per-rank rule (`drafter_kv_bytes_per_rank`) instead of dividing by TP.
  - A/B of the shapes stage, main against this branch, over every v3 spec (f1f2_v3, frontier, the four pp_big surveys, pp_llama70b_v1 and its detect variant): 0 rows differ.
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
  - invalid flags are rejected: non-positive `--tp`, `--moe-tp` or `--moe-ep`, `--moe-tp` without `--moe-ep`, EP not dividing TP, moe_tp × moe_ep ≠ TP, and a `--max-batch` value not on the grid;
  - the committed 70B tables reproduce bit for bit.
- **Closed forms** (`analysis/pp_ladder.py`):
  - the TP > 1 hop model, read from the run manifest (`hop_model`, `hop_x`, `transmitted_rows`);
  - per-shape feasibility (`feasibility`), now including PP1;
  - the multi-shape `big` command.

  Steps 2–4 of the 70B ladder keep their original forms.
- **Saturated check by pass replay** (`analysis/pp_trace.py`). This replaces an earlier interval-level bound, which used `batch_mean` / `batch_max`. That bound could not tell which batches recur, and its max(busiest stage, slowest cycle) round missed waits where sender and receiver must both be ready. Example: PP2, alternating batches with 2 ms and 1 ms per stage and 1 ms hops. Both terms give 5 ms; the true round is 6 ms, and a unit test pins this. The replay is described in §3.
- **Pure-decode filter: removed.** PP1 saturated runs are checked by the same replay, so the interval filter (which could not bound the longest pass) is gone.
- **Per-pass tables** (`spotlab-run --passes`; schemas §6.7.9). `passes`, `pass_entries` and `pp_stages` for every pool, streamed while the run goes; off by default, and every other output file stays byte-identical with it on. The engine reports each retired PP pass's per-stage compute and hop times, and the entries of requests cancelled or preempted while the pass was in flight (`dropped`), on the pass's `IterationInfo`. Sweeps turn it on with `[outputs] passes = true` or `planner run --passes`. Size for a 13 h 70B fleet run (p5 TP4 × 6): 20 B/pass, about 546k passes/h, 11 MB per simulated hour, 442 MB peak RSS (368 MB without).
- **Loud failures.**
  - `burst_big.sh` takes each run job's own exit status, and checks every plan's planned keys (`check_planned_keys`): every key needs an ok run and nothing else may have run.
  - `pp_ladder` reads runs strictly in every step (big and the old steps 2–4): a missing index, an empty directory, a non-ok run, a missing planned key or an unexpected run raises. `big` exits 1 unless every result passes.

Rust changes are write-only: the per-pass output path and the stage times on `IterationInfo`. Scheduling is unchanged (PP1 byte-identity check and the CLI test that compares runs with and without `--passes`).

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

## 3. Measured vs predicted (burst run `3ab09684695a4a11813b3205b845a363`)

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

**Saturated: pass replay.** Each run uses 4,096 requests of 128 input / 512 output tokens.

The check takes only the composition and order of passes from the run (scheduler composition is checked separately by the pp_reference gate). Every time is derived from the rules. For every pass k, the recorded composition is priced with AISim (`aisim_price_passes.py`) to get T(k). It is split per stage as τ_s = (n_s/L)(T − E) + e_s, and each hop is x(k) = λ + wire(k)/rate, with wire(k) computed from the model's published hidden size (2 tensors × hidden × 2 B × rows padded to vLLM's capture sizes), not read from the manifest. An event replay then reruns vLLM's sync V1 Q = P loop:

- a formation is queued at the event the rule names: a retirement, or stage 0 freeing while the queue has room, or the next arrival when nothing is in flight; there is no observed trigger and no slack;
- a request in flight cannot be scheduled again until its pass retires, except the next chunk of a non-final prefill (vLLM V1 schedules it while the previous chunk is in flight); a formation the rule cannot make is reported as a divergence;
- stage 0 is FIFO; a stage holds a batch from the start of its inbound hop until its outbound hop ends (the last stage until compute end); a hop starts when the sender has finished and the receiver is free;
- batches retire in order.

The check compares, in absolute time with no offset removed: submit, every stage's compute start and end, every hop's start and end, and retirement (tolerance 1e-6 s each). It also checks:

- wire bytes, exactly, against the model-dimension value;
- order: report order is submission order (`pp_seq` = 0, 1, 2, …), retirement times do not decrease, retirement is the last stage's compute end, stage 0 never starts before submission;
- per request: first-token and completion times against the replayed retirements, and outputs against delivered tokens;
- pricing: AISim T split against the recorded `tau_s` (0.5%);
- the output rate over the steady backlogged window (1%).

A PP2 runner that effectively used Q = 1, a scheduler stall, a stage that ran faster than its planned τ, or wrong wire bytes all fail (unit tests in `analysis/tests/test_pp_trace.py`). This is a check of the integration (AISim pricing → per-stage split → pipeline mechanics), not an independent prediction.

All 15 PP > 1 runs pass exactly: every absolute time ≤ 1.1e-13 s, pricing ≤ 5.2e-13, wire bytes exact, observed submit never later than the rule's, rate rel 0. "Rows" are each decode batch's p05–p95 in the window; mixed passes are 0.8–1.8% of window passes.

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

**Qwen p5 PP1 saturated: checked by the same replay.** With the per-pass tables, P = 1 runs get the same rule-derived replay (Q = P = 1: a pass forms when the previous one ends, or at the next arrival when idle). All four PP1 runs pass exactly. The 270,022-token pool is KV-bound on this workload, so many window passes carry re-prefill (mixed passes 34% at 1,024 seqs, 15% at 512), which the replay prices as they occurred:

| Shape | max_num_seqs | Rows p05–p95 | Observed = replayed tok/s |
|---|---|---|---|
| Qwen p5 EP1 PP1 | 1,024 | 486–2,670 | 10,751 |
| Qwen p5 EP8 PP1 | 1,024 | 487–2,662 | 10,374 |
| Qwen p5 EP1 PP1 | 512 (sens.) | 438–639 | 9,755 |
| Qwen p5 EP8 PP1 | 512 (sens.) | 437–639 | 9,717 |

PP2 on two p5s gives about 20.4–20.5k tok/s, so it is roughly the same per instance with about 7× the KV pool.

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
- **Replay scope.** The replay checks one fixed-width sync V1 execution: one replica (one pool, one worker) and failure-free runs, since a PP batch lost with its worker never retires and is absent from the per-pass tables. It refuses, with an error, async V2 runs (`runner = "async_v2"`, or `pp_step` recorded), several workers (a replaced or re-formed replica, e.g. `pp_shrink_restart`) and width changes (`pp_stages.stages`). The Rust `PpLayout` split already replicates the K/V projections (`kv_proj · kv_heads_per_rank / kv_heads` per rank), as the planner PP path does; only the planner fallback fit and the drafter KV needed the fix.

## 6. Ready for a sweep

| Shape | Status |
|---|---|
| 405B BF16 g7e.48xlarge PP2, p5 PP2, g6e.48xlarge PP3 | Ready (headline arm) |
| 70B BF16 g6e.12xlarge TP4 PP2 | Ready |
| Qwen3-235B BF16 g6e.48xlarge TP8 EP1 / EP8 PP2 | Ready, with the low `measured_frac` label |
| Qwen3-235B BF16 p5 TP8 EP1 / EP8 PP2 | Ready, with the low `measured_frac` label |
| Qwen3-235B BF16 p5 TP8 EP1 / EP8 PP1 | Ready as the single-node baseline. Lone and saturated validated; KV-bound on the saturated workload. |
| 405B FP8 g6e.48xlarge PP2, p5 PP2 | Ready **as a sensitivity only**. On p5, compare against FP8 PP1. |
| `max_num_seqs = 512` variants (H100, RTX PRO 6000) | Validated; sensitivity only (§4) |

## 7. Runs

| Burst run | Purpose |
|---|---|
| `3daa4e9bc3a2402c806dddf41296a5ec` | Round 1 ladder: 8 specs, lone + sat, commit 156193a |
| `e1b408c669404528aacb26df49bd09d7` | Round 1 gate at 156193a |
| `4c6c91c6da5c47a5933d795bb886b025` | Ladder at ef32d8a: 13 plans (5 lone, 8 sat), 31 runs ok, traced reruns identical, lone checks pass |
| `63e211ef18fb4d3291d3e5f8422ce982` | Gate: 1,001 Python passed (13 skipped), all Rust passed, PP1 byte-identity check passed |
| `3ab09684695a4a11813b3205b845a363` | Round 3 ladder: 13 plans, every planned key ok, saturated runs with `--passes`; 12 lone and 19 saturated (15 PP > 1, 4 PP1) checks pass |
| `8fc7b65a2c3f40759be7c300baf7afdf` | Round 3 gate at c1ff06b: 1,014 Python passed (13 skipped), all Rust passed, PP1 byte-identity check passed |

The `spotlab-inputs` dataset (sha aa6ea5ac…) was restaged with the new specs and workloads, a superset of the previous upload. Saturated passes were priced locally with the AISim venv.
