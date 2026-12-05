# F1/F2 v3 research brief (Llama-3.1-70B BF16, 12 h window, 60% spot discount)

Data: 280 failure-free (ff) runs plus 689 partial failure runs (5 of 24 shards) in `data/runs/f1f2-v3/partial`. All timing is vLLM 0.32-class (AISim). TTFT is compute-only, so it is optimistic. About a third of the priced work is extrapolated (measured_frac 0.65–0.85). Everything here re-runs with `bash run_all.sh` (about 2 min of CPU; `RUNS=… FF=…` for the full phase-2 dir). Scripts: `common.py`, `phase1_deep.py`, `frontiers.py`, `phase2.py`. Tables are in `out/` and charts in `charts/`.

## Summary

- **Eviction economics show up in the SLO, not in the bill.** The failure-run cost per SLO-meeting request moves at most 0.2% from failure-free (median ratio 1.0003 / 1.0009 / 1.0017 at h = 3 / 10 / 30). Dead capacity isn't billed, and first-hour kills are refunded. What failures do change is q: median Δq is −0.05 / −0.8 / −2.8 pp, and p10 is −1.5 / −6 / −15 pp. So 19% (h=10) and 41% (h=30) of ff-feasible runs drop below q_min. F1 is therefore a feasibility cliff, not a smooth cost curve.
- **Headroom, not policy, decides robustness.** Δq ≈ −1.6 × (capacity deficit) for tight fleets (ff q ≤ 0.97), versus −0.1 to −0.3 × for fleets with ff q > 0.97. Policies differ by under 1 pp of q and under 1% of J on matched runs; drain@notice is marginally best. OPF (+1 standby) costs +10% and was never cheaper per SLO-request in 50 matched pairs, because standbys die in the same bursts (8% of all kills hit standbys).
- **The environment model produces kill cascades that may be a modelling artefact.**
  - 86% of kills hit replacement instances, 49% hit instances younger than 10 min, and 31% of replacements die before becoming ready. Spot launch availability is 1.0 with zero delay, even inside a reclaim storm.
  - The AWS first-hour refund makes this churn free: refunds are up to 32% of a run's gross bill.
  - Separately, the realized hazard depends heavily on the seed. Rep 1 sees only 0.18–0.32× the nominal losses at every h, and selection = reps {0, 1}.
- **Phase-1 plateaus are physical, given the vLLM tier defaults.** L40S (48 GB, `vllm_default` small-GPU tier: 2048-token chunks, 256 seqs) and RTX Pro miss on both TTFT (11–18%+ of requests; 33% of prompts exceed 13.3k tokens, where the SLO slope needs ≥ 6.7k prefill tok/s/replica) and TPOT (6–30% over 0.1 s, from decode stalls behind prefill chunks). H100/H200 latencies match public vLLM numbers to within ~20% (TP8 H100 ~12 ms TPOT at low batch).
- **Epoch/InferenceX-style views are partly reproducible.** Normalized to InferenceX's $1.17/GPU-h, H100 TP4 ×6 comes out at ~$0.19 per 1M processed tokens at 33 tok/s/user, and H100 TP8 ×6 at ~$0.37 at 86 tok/s/user. InferenceX reports $0.18–0.37 at 38–78 tok/s/user for Llama-3.3-70B FP8 (8k/1k). The agreement is the same order of magnitude and partly coincidental (BF16 vs FP8, and our points are load-limited, not saturated). Our data cannot produce true saturation frontiers.

## Charts

All charts are in `charts/`.

- `p1_q_vs_gpus.png`: q (interactive) vs active GPUs per shape. L40S/RTX Pro plateau far below 0.95; H100/H200 cross it at 24–32 GPUs.
- `p1_miss_decomposition.png`: largest fleet per shape. Shows the exact TPOT-miss share, bounds on the TTFT-miss share, and the total miss.
- `p1_ttft_cdf.png`, `p1_tpot_cdf.png`: merged-histogram CDFs for the best fleet per GPU, with the SLO bounds.
- `p1_ttft_p99_vs_replicas.png`: TTFT p99 flattens with replicas. The tail is set by per-replica prefill speed (GPU, TP).
- `p1_input_length_cdf.png`: workload prompt lengths (mean 12.0k, p99 85k, 35:1 input:output).
- `e1_speed_vs_throughput_per_gpu.png`: Epoch/InferenceX-style per-user speed (1/median TPOT) vs output tok/s/GPU, with a Pareto line per GPU and markers by TP.
- `e1b_speed_vs_total_tokens_per_gpu.png`: the same against input+output tok/s/GPU (more meaningful for a prefill-heavy load).
- `e2_capacity_concurrency_per_gpu.png`: Epoch IPI-style "requests per chip vs tokens/s/request", with requests in flight from Little's law. These are lower bounds, not capacity.
- `e3_cost_per_mtok_vs_speed.png`: on-demand $ per 1M output tokens vs per-user speed (spot is 0.4×).
- `e4_tpot_vs_inflight_per_replica.png`: TPOT vs requests in flight per replica (2–13). GPU/TP sets a 5–7× spread.
- `e5_ttft_vs_load_per_replica.png`: TTFT p90 vs arrival rate per replica.
- `p2_f1_breakeven.png`: F1 on partial data. Cheapest covered feasible fleet per policy family vs h, with the all-on-demand line and n reps per point.
- `p2_f2_scatter.png`: J with failures vs J failure-free for every covered candidate × h. Hollow points are pushed below q_min.
- `p2_dq_vs_losses.png`: Δq vs serving-capacity deficit, split into tight fleets and fleets with headroom, with the −1.6× guide.
- `p2_losses.png`: observed provider losses vs h × spot exposure, per run. Strongly over-dispersed.
- `p2_replacement_time.png`: launch→ready CDF per instance type. Nearly deterministic at 223 s.
- `official/report*/figures/*.png`: the repo's F1–F7 on the ff data and on the partial data (see Errors and strange things, item 9).

## Errors and strange things

Phase 1 (failure-free):

1. **Costs are exactly price × 12 h × (0.4 spot / 1.0 on-demand)**, with standby billed at the spot rate. Max relative error is 3e-16, instances.jsonl sums equal the bill, and there are no idle or startup items. *OK.*
2. **The official `ff_rebill` does not rescale `daily[].cost`.** The "Σ daily cost = window cost" invariant fails on all 1400 re-billed rows (`analysis/ff_rebill.py:rebill_row`). Harmless for ff, because the only day is partial and so CVaR is skipped. It will make F5 panel e show failures. *Small bug.*
3. **RTX Pro 6000 TP8 prefill does not scale.**
   - Evidence: the median max inter-token gap (≈ one mixed step with a full 8192-token chunk) is ~2.0 s for both TP4 and TP8. That implies ~970 vs ~500 prefill tok/s/GPU.
   - For comparison: H100 ~3.3k (≈47% MFU, plausible), H200 3.3–4.5k, and L40S ~356 with a 2048-token chunk.
   - Possible causes: the PCIe all-reduce model, or AISim RTX-Pro data. *Check before claiming anything about RTX Pro TP8* (`out/frontier_points.csv`, `implied_prefill_tps_per_gpu`).
4. **H200 TP4 ×10 implied prefill rate is 7.0k tok/s/GPU**, versus 3.3–3.8k for its neighbours. This is likely a max_gap artefact at low load (no full chunk co-scheduled), not physics. Minor.
5. **The `growing_last_quarter` flag is a coin flip** (41% of stable runs). It compares two snapshots, and the queue is ≤ 0.1% of arrivals. It is only meaningful together with the 10% rule. In-flight counts match Little's law (ratio 0.76–1.13). *OK.*
6. **Duplicate runs, beyond drain/OPF:** g7e.24xlarge TP4 and g7e.48xlarge TP4 give bit-identical ff results (same GPUs per replica, same $/GPU). That is 32 wasted ff runs (4 sizes × 2 standby settings × 4 reps). They differ only in blast radius under failures.
7. **The selection vs held-out split adds nothing in ff** (max |Δq| 0.0036, |ΔJ| ≤ 0.7%). *OK.*
8. **max_gap is in no SLO** (`max_gap_g_s` defaults to ∞), yet its median is 0.3–2.1 s. Users would see 2 s stalls on RTX Pro. Consider pre-registering g before the report.

Official pipeline:

9. **What the official pipeline produces.**
   - On ff data, `python -m analysis report` works: it gives the ff table, F4 (partial) and the key number 0.40×. F1, F2, F3 and F6 report "insufficient".
   - On partial data:
     - F1 and F2 regret are "insufficient": no candidate has complete replications on the selection reps.
     - F3 panel a works (11k loss clusters).
     - F4 is "ok" but mostly single-replication bars.
     - **F7 prints "robust = True" with 0 alternatives.** That is misleading.
   - My scripts are the fallback on partial data.
10. **No phase-2 point can be marked usable by arch §6.3.** Regime cycles are 3.9 per 12 h window (threshold 20). The planner's expected_losses (37.5 / 125 / 375) uses the largest fleet (25 instances). A 3-instance H100 fleet sees ~4.5 losses per rep at h=3 (threshold 30). Every official F1 point will be hollow.

## Phase-2 partial data: what it supports, and modelling issues

**Coverage.**
- 689 failure runs:
  - h=3: 123 runs, 94 of 166 candidates;
  - h=10: 411 runs, 300 of 490;
  - h=30: 155 runs, 114 of 166.
- Mostly one rep per (candidate, h). Only 15 / 78 / 27 candidates have both splits.
- Shards were assigned largest-cost-first, so cheap fleets are under-covered. The ff-optimal candidate itself (`af2a8294…`) has no failure run.

**What the partial data supports:**
- per-event mechanics (loss counts, replacement times, billing, cascades);
- the Δq vs deficit relation (689 matched pairs);
- matched policy contrasts (19–50 pairs).

**What it does not support:**
- a calibrated F1 envelope or an F2 regret number with CIs;
- burstiness (B) at matched hazard.

**Findings:**

- **Eviction counts vs hazard.**
  - Pooled losses / (h × spot instance-days) = 1.02 / 0.79 / 0.82 at h = 3 / 10 / 30, with no fleet-size bias.
  - The dispersion index is 16 / 21 / 56 (Poisson = 1), and 29% of h=3 runs see zero losses.
  - The environment draw is shared by rep (CRN): rep 1 sees 0.18 / 0.27 / 0.32× nominal at every h, and rep 3 sees 1.1–1.4×. With 4 reps, J at a given h is dominated by which environment draw it got.
  - **Selection (reps 0, 1) is systematically calmer than held-out (reps 2, 3).** That biases failure-aware selection toward thin fleets. More reps or longer windows are needed (see Recommendations).
- **Recovery and replacement.**
  - Launch→ready is 223.2 s for 89–97% of replacements on every type (15 s pending + 120 s boot + 28.2 s load + 60 s init), with a maximum of 251 s.
  - The 28.2 s load = 140 GB at the 40 Gbps deserialization cap, identical for TP2/4/8 and for 1–4 replicas per instance.
  - Either a 4-replica p5en loads only one copy of the weights, or the per-client cap is per replica. *Verify.* As configured, the NIC tier never affects recovery in F1/F2 (weight-source aggregate = ∞).
  - Replica-minutes lost per replica-loss: 3.4 (@notice) vs 5.5 (@kill), a 2.1 min difference, consistent with the 120 s lead.
- **Kill cascades** (the most likely modelling issue).
  - 26.7k kills; 86% hit replacements; median age at kill 10 min; 8.3k of 26.7k replacements killed before ready (37% for drain@notice, which launches into the storm at the notice).
  - Availability is "windowed" with p_available = 1.0 and pool events carry `unavailable_s = None`, so capacity is always instantly available during reclaim regimes.
  - Real AWS behaviour in a capacity crunch is mostly launch failures (InsufficientInstanceCapacity), not launch-then-kill-in-5-minutes.
  - Combined with the first-hour refund, churn costs nothing; it only adds deficit.
  - *Recommend* an availability window tied to pool events (or p_available < 1 inside high-hazard regimes) as the default, and keeping the current setting as a sensitivity.
- **Billing.**
  - All 18.2k kills at age under 1 h are fully refunded (0 exceptions), and no older kill is refunded.
  - The notice period is billed for exactly 120 s.
  - Startup is billed from `running` (pending is unbilled; median |Δ| 0.4 s).
  - Bill shares overall:

    | Item | Share of bill |
    |---|---|
    | Serving | 98.4% |
    | Standby | 2.5% (7.8% of the OPF bill) |
    | Startup | 1.0% |
    | Noticed | 0.7% |
    | Refunded | 2.5% (up to 32% in single h=30 runs) |

  - *Consistent with AWS rules as modelled.*
- **SLO impact around evictions.**
  - Only run-level data exists (no time series).
  - Median capacity deficit is 0.2% / 1.1% / 2.8% of replica-hours (p90 1.3 / 3.6 / 9.1%).
  - Δq/deficit ≈ −1.6 for fleets with ff q ≤ 0.97, versus −0.27 (q 0.97–0.99) and −0.09 (q > 0.99).
  - Example: H200 TP2 ×8 (ff q 0.70) lost half its capacity for 17 min. Relaxed-SLO q fell 8.8 pp, about 3× more requests than arrived during the outage. The backlog keeps hurting after recovery.
- **Drain vs replay vs OPF** (matched on type/TP/replicas/spot/h/rep, vs drain@notice):

  | Policy | Matched pairs | Median Δq | Median ΔJ | Share cheaper in J |
  |---|---|---|---|---|
  | drain@kill | 19 | −0.6 pp | +0.5% | 26% |
  | replay@kill | 20 | −0.8 pp | +0.7% | 35% |
  | replay@notice | 22 | −0.1 pp | +0.2% | 18% |
  | OPF | 50 | −0.2 pp | +10.0% | 0% |

  - Replay and drain differ little, because the driver stops admission at every notice for all policies. Replay then kills the workers; drain finishes in-flight work.
- **F1 / F2 on partial data (exploratory: winners picked on the same draws they are scored on; see the results audit, blocker 1, and docs/design/reviews/results-audit-fixes.md).**
  - F1: the cheapest covered spot fleet meeting q ≥ 0.95 is H100 TP4 ×6 drain@notice at h ≤ 10 (0.40× on-demand), but those draws had 0–1 losses. At h=30 it is H100 TP4 ×10 (0.64×).
  - F2 same-rep regret (`out/p2_f2_regret_same_rep.csv`): the failure-agnostic pick (cheapest ff, mostly H100 TP4 ×6) misses q in 3 of 4 reps at h=10 and in 4 of 4 at h=30.
  - The failure-aware pick costs 1.15–1.41× more at h=10 and 1.10–2.45× at h=30.
  - **This is a hypothesis, not a finding:** n is 1 per cell and coverage is uneven.
- **Implausible or to-check:**
  - kill cascades (above);
  - load time independent of replicas per instance (above);
  - 99% of `instance_events.jsonl` lines (~340 KB/run) are pool events with severities as small as 1e-77 in pools we have no instances in. That is 633 MB for 969 runs.

## Epoch AI comparison

- **Epoch Inference Performance Index** (epoch.ai/publications/inference-performance-index, v1 Nov 2026):
  - Modelled with NVIDIA AISimulate, not measured. Agentic workload: 262k cached context, 1k new prefill, speculative decoding.
  - Charts:
    - IPI bars per chip (GB300 = 1; H200 0.12; H100 ≈ 0.04);
    - capacity curves of requests per chip vs output speed (50–400 tok/s/req, log x);
    - chip-vs-chip ratios per model;
    - an InferenceX chart of tokens/s per chip vs P90 interactivity.
  - Score = area under the capacity curve.
- **"Inference economics of language models"** (Erdil/Epoch, arXiv 2506.04645): theoretical speed-vs-cost-per-token Pareto frontiers (H100) with roofline arguments.
- **Epoch inference price trends:** $/M tokens over time for fixed capability. Not hardware-level.
- **What we can recreate.**
  - We can recreate, done:
    - throughput per GPU vs per-user speed (`e1`, `e1b`);
    - requests per GPU vs tok/s/request (`e2`, the IPI analogue);
    - $/M tokens vs speed (`e3`);
    - hardware comparison at matched SLO (`p1_q_vs_gpus`).
  - We cannot recreate:
    - true capacity curves: our load is fixed at 3.4 req/s, so each point is load-limited, not the maximum concurrency at that speed;
    - an IPI score;
    - P90-interactivity curves (we only have the per-request mean TPOT, aggregated);
    - price trends.
- **How our numbers compare.**
  - H100/H200 sit at 33–110 tok/s/user with 0.3–2 requests in flight per GPU.
  - L40S 14–15 tok/s/user; RTX Pro 17–35 tok/s/user.
  - The cost comparison with InferenceX is in the Summary.
  - Absolute throughput per GPU is ~30× below decode-centric benchmarks because 97% of our tokens are prompt tokens.

## Data flexibility

**What we store:** per run, one summary.json with fixed log2 histograms for TTFT, TPOT (per-request mean), max_gap and e2e (all counted requests merged); n_slo per SLO; an itemized bill; per-pool exposure and losses; one backlog snapshot; and instances.jsonl / instance_events.jsonl (failure timelines). There are no per-request records (`artifacts.requests = "none"`) and no time series.

**Can answer:**
- quantiles and marginal shares;
- exact TPOT-miss share (constant bound);
- SLO q for the pre-registered SLOs only;
- costs and bill items;
- loss counts and timings, replacement and refund mechanics;
- capacity deficit from instance timelines;
- Little's-law mean concurrency;
- matched ff vs failure Δq.

**Cannot answer:**
- **SLOs not pre-registered.** q for any other SLO, since TTFT bounds depend on per-request input length and no joint histogram is stored. Only approximate via the official histogram-shift.
- **Exact TTFT vs TPOT miss attribution.** Only bounds are possible.
- **Latency by prompt length** or by prefix-cache hit.
- **SLO impact as a function of time since an eviction.** Neither the window around an eviction nor the backlog decay can be measured.
- **Concurrency or KV-utilization distributions.**
- **Saturation capacity.**
- **Per-replica imbalance.**
- **Within-run variance** (e.g. the daily blocks hold only one partial day).

## Recommendations

Ranked by benefit per cost. A ff run is ~2.4 min of CPU and a failure run ~2.8 min.

1. **Use same-rep (paired) comparisons and add environment reps at the headline cell before any F2 claim.** The 4 eviction draws differ 0.2–1.4× in realized hazard, and selection is the calmer pair. Run 8 reps (4 + 4) for the ~20 cheapest ff-feasible candidates at h=10: 160 runs ≈ 7.5 CPU-h. *Benefit:* a regret estimate with a CI instead of a lucky draw.
2. **Fix or bracket the availability model before the report.**
   - Run a sensitivity with launch unavailability tied to pool events (e.g. `unavailable_s` = regime duration, or p_available 0.5 in the high regime) on the same ~20 candidates × h=10 × 4 reps.
   - Cost: 80 runs ≈ 4 CPU-h plus a config change.
   - *Benefit:* tests whether the cascade artefact drives the results. It also feeds F7 directly.
3. **Add per-request sampling on a subset:** `artifacts.requests = "sample:0.05"` for the ~40 F1/F2-relevant runs, at ~+0 CPU and ~5 MB/run. *Benefit:* exact TTFT/TPOT attribution, latency by prompt length, re-scoring any new SLO, and SLO vs time-since-eviction.
4. **Add cheap summary fields in Rust** (≈ a day of work, ~0 CPU):
   - per-SLO joint fail flags (TTFT-only / TPOT-only / both);
   - TTFT histograms by input-length bucket (<4k, 4–16k, 16–64k, >64k);
   - a 5-min time series of arrivals, completions, in-flight, active replicas and n_slo;
   - occupancy histograms per replica (running seqs, KV use).
   *Benefit:* answers most of the "cannot" list without per-request files.
5. **Failure-free load sweep for real Epoch-style frontiers.**
   - Setup: 1 replica per shape (9 shapes, 7 after dropping the duplicates) × 8 arrival rates (0.02–1.5 req/s per replica, time-scaled copies of the trace, as in `tools/validation/ff_compare.py`) × 1 rep. Use a 3 h window, since the seed variance is tiny.
   - Cost: 72 runs ≈ 1 CPU-h.
   - *Benefit:* saturation capacity and tok/s/GPU-vs-tok/s/user curves comparable to Epoch IPI and InferenceX.
   - Add a 1k-input/1k-output synthetic workload variant (+72 runs ≈ 1 CPU-h) for direct comparison with InferenceX.
6. **Check the RTX Pro TP8 prefill timing and the weight-load bytes per instance.** Read the AISim per-op breakdown for one 8192-token step on g7e TP4 vs TP8, and log flow bytes for a p5en TP2 replacement. Cost: under 0.5 h analyst time and no sweep. *Benefit:* removes two possible errors from the hardware comparison and the recovery-time claims.
7. **Housekeeping.**
   - Fix `ff_rebill` daily rescaling.
   - Make F7 report "insufficient" with 0 alternatives.
   - Drop pool events that cannot affect any instance (or whose severity is below 1e-9) from `instance_events.jsonl`, which cuts ~99% of the 0.65 MB/run.
   - Dedupe g7e.24/48xlarge TP4 in ff.
   Cost is minutes each; the benefit is clean F5 and smaller data.
8. **Pre-register a max-gap bound g** (e.g. 2 s interactive) before the report. It can then be re-scored from existing histograms only as a marginal; joint scoring needs item 3 or 4.
