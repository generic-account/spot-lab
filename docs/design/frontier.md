# Load frontiers

Status (2026-12-06): **implemented** (planner load-sweep stage `tools/planner/plan/frontier.py`, `fixed_concurrency`). It is the headline view (owner decision, Dec 6). No frontier sweep has been run yet. Spec: `experiments/frontier_llama70b_bf16.toml`.

A frontier holds the model, deployment and measurement window fixed while varying offered load.
Plan every feasible shape in the declared search space using the normal planner checks and engine
defaults. Each retained fleet and recovery policy gets a load curve. Keep BF16 and FP8 results
separate and label absolute costs with the engine version, for example vLLM 0.32-class.

## Spec

A `[frontier]` table enables the stage on either experiment schema. It owns the run modes for the
stage. The other experiment sections still supply the workload, deployment search, SLOs, seeds,
lifecycle, network and provider. The measurement window uses the declared `t_warm_s` and a fixed,
numeric `t_end_s`, shared across all arms and loads.

| Key | Workload | Meaning |
|---|---|---|
| `arrival_rate_multipliers` | Request form, replay or splice | Divide every recorded `arrival_s` and the trace duration by the multiplier. A value of 2 doubles the offered request rate over a trace cycle. |
| `session_arrival_rate_multipliers` | Session form, sampled sessions or replay | Multiply the sampled session start rate, or divide replay's recorded session start offsets and duration by the multiplier. Turn dependencies, recorded intra-session timing and think times are preserved. |
| `concurrency` | Session form | Positive integers specifying how many active session slots the source should maintain. A completed or abandoned session frees its slot for another draw while admissions are open. The planner emits `[workload].fixed_concurrency = N` with `composition.op = "sessions"`. |
| `hazards` | Either | Optional positive eviction rates per instance-day. Default is an empty list. |
| `sec_per_sim_hour` | Either | Positive planning coefficient, default 15 simulator CPU seconds per simulated hour. |

The applicable multiplier grid defaults to `[0.5, 1.0, 2.0]`. If the spec lists
`concurrency`, the session rate grid defaults to omitted. An explicit session rate grid and
concurrency grid form a union of points. Session arrival rate controls session starts, while
turn releases still depend on the simulated service. Fixed concurrency and session rate
represent different load controls and should be plotted as separate families.
`spotlab-run` implements `[workload].fixed_concurrency` (schemas §5). Concurrency values must
fit a u32. `plan --allow-pending-rust` is no longer required and is accepted as a no-op.

Serving settings such as model context, lengths, prefixes and scheduler limits stay fixed with
load. The planner resolves session `rate = "calibrate"` from the existing calibration before
applying multipliers. For traced arrivals it prepares a derived JSONL and sidecar once per
non-unit multiplier. These live in `<plan>/workloads/`; keep that directory with the plan.
A unit multiplier uses the original file. For request splice, use `copies = "auto"` to cover
the same horizon including the run tail with the scaled duration. Replay is finite and may
leave the fleet idle late in the window. Use a long enough replay window in the source, or use
splice for request traces when sustained load is intended.

## Baseline, eviction arm and sizing

The baseline uses the failure-free process. Positive `hazards` add `long_horizon` runs at the listed
rates, using the fitted `regime_compound_k2` process from `[environment]`. The listed values take
precedence over `[environment].h_per_instance_day`. The shifted arm uses the same workload,
fleet, tuning, replicate and horizon as the paired baseline. All-on-demand fleets share their
failure-free results across hazards. Multiple hazards can share one baseline per otherwise
identical config. Standard long-horizon diagnostics report expected losses and regime cycles.
At a short horizon or low hazard, a point may see few losses. Choose the horizon and replicates
before the sweep and report realized losses alongside the shifted curves.

With explicit replica grids the stage needs no sizing. For headroom fleets, run the v3
`size` command once at the spec's unscaled workload, then pass its checked `sizing.json` to the
frontier plan. Use a base workload with an arrival composition that the sizing runner can
execute, including when the frontier grid contains only fixed-concurrency points. Fleet sizes
derived from the base sizing are held constant across all points. Explicit replica grids are
appropriate for comparing small fleets below the base-load SLO boundary. Normal sizing provenance,
including the raw spec hash and binary pin, applies.

Exact shape dominance, on-demand deduplication, configured failure-free re-billing and static
candidate reductions still apply. Headline scopes govern shifted arms using the listed hazard
cells. The baseline also includes candidates scoped to the headline so their failure-free curve
is available even in a baseline-only plan. Robustness alternatives and event-conditioned
injections belong to the separate F1/F2 study. A low Q, a saturated point or an unstable queue
never removes a shape or its matched shifted point from the frontier. Runner budget decisions use
the pre-declared candidate rules, with timing as the input to the budget estimate.

## Plan, outputs and analysis

```bash
SPEC=experiments/frontier_llama70b_bf16.toml
python -m tools.planner plan "$SPEC" --stage frontier --out frontier-plan
python -m tools.planner run frontier-plan --runs frontier-runs
```

For a headroom spec, precede the frontier plan with `plan --stage shapes` and
`size SPEC --out frontier-plan --runs sizing-runs`, then add
`--sizing frontier-plan/sizing.json`. Use the same calibrated input and AISim timing arguments on
each stage. For a calibrated execution, pass `--timing-dir` and `--systems` as in the search-v3
runbook. The burst wrappers accept these planner arguments unchanged. Collect and stage the
complete plan for workers, including `workloads/` and `sizing.json` when present.

Frontier execution defaults to `--outputs standard`, which provides per-request latency and
fleet time series. `full` can collect richer diagnostics. `minimal` omits the request data needed
for these curves. The output level is a runner setting and stays outside the run identity.

The stage writes `plan.json`, `plan.jsonl` and the usual per-run TOMLs. Plan lines carry
`meta.frontier` with the axis and value, and expose the value in `meta.axes` under
`frontier.<axis>`. Failure-free cell keys and shifted cell keys include the load point, and
shifted runs reference their matching baseline with `meta.ff_cell`.
Candidate and shape keys keep their normal deployment identity. The planner key hashes the
expanded simulator config, including the chosen workload file, numeric rate or fixed
concurrency. For scaled traces the filename incorporates the source and sidecar bytes and the
transformation. Reordering, extending or pruning the grid leaves keys for unchanged points
stable at the same plan path. Plans relocated by the runner preserve their recorded identity.
The `spec_hash` is the digest of the original TOML bytes, so any TOML edit changes it. A strict
headroom sizing pin therefore needs a refreshed sizing artifact after a grid edit.

Use `analysis.outputs.frontier_points` with counted request outcomes and the fleet series.
Group by candidate, load, arm and hazard before pooling replicates. Committed output tokens per
GPU-second and median per-user token/s are the headline throughput and speed measures.
Join cost over the same measurement window and report TTFT, completion or SLO attainment and
dollars per committed token. Cost per token is undefined at zero committed output. A point with
no completed requests has no per-user speed estimate. `frontier_points` also returns the window cost (`cost_usd`), `usd_per_mtok`, `usd_per_request`
and TTFT / TPOT quantiles. `python -m analysis.frontier_charts RESULTS --out FIGS` draws the
standard chart set (throughput and cost envelopes per arm, SLO-budget and phase views, eviction
penalty, anatomy, cost breakdown, latency CDFs, winning shapes) and writes tidy CSVs; its module
docstring defines every metric. For comparisons with Epoch or InferenceMAX,
align the model, precision, workload, latency statistic and GPU denominator, and show the
simulator's failure-free curve alongside its matched eviction-shifted curve. Differences in
workload construction or measurement should accompany any external numbers.

## Run count and planning cost

For a single lifecycle/network/billing setting, let `L` be the point count, `R` the sum of the
selection and held-out replicate counts, `F` the number of distinct failure-free configs per
point before replication, and `S_h` the count of eligible spot candidates at hazard `h`.
The run count is `L × R × (F + Σ_h S_h)`. In a multi-cell plan, count the unique configurations
after expanding the cells and applying the static rules. The planner reports the actual
deduplicated count and the estimate `Σ_i(t_end_s[i] / 3600) × sec_per_sim_hour / 3600` CPU-hours
in `plan.json` and prints the estimate on the CLI. The estimate includes warmup time. Sizing
probes, tail drain and changes in per-point CPU work are outside this flat cost model. Replace
the coefficient with a measurement for the workload and worker when available.

The example uses the F1/F2 Llama-3.1-70B BF16 model, Mooncake trace, AWS type grid and vLLM
scheduler settings. It uses explicit replica counts, one replicate, three load points, one
shifted hazard and a three-hour simulated horizon per run. A planning pass with the available
coverage produced 93 baseline and 93 shifted runs, or **2.325 estimated CPU-hours** at 15 seconds
per simulated hour. The magnitude of the eviction shift, the load range needed to bracket
saturation and the cost coefficient at very high load remain empirical questions.
