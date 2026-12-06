# Headline-view examples: cutoff curves vs load frontier (exploratory)

Example figures for the owner's choice of SpotLab's headline view. Nothing here is a published result. No recommendation is made. **The owner chose the frontier view as the headline on 2026-12-06**; cutoff numbers are secondary read-outs.

- **Script:** `analysis/research/headline_examples.py` (`cutoff` and `frontier` subcommands). It is read-only over run directories and changes no simulator or planner code.
- **Figures:** `docs/design/headline-examples/*.png` (2x scale).
- **Labels:** every number is *exploratory*. Absolute costs are "vLLM 0.32-class, Llama-3.1-70B BF16, AWS list prices".

## Data

**View A (cutoff).** The archived partial F1/F2 v3 sweep used by the results audit (`spot-lab-f1f2/data/runs/f1f2-v3/partial`, plan `burst_plans/f1f2-v3/plan`):
- 2,100 failure-free rows (1,820 are ff_rebill siblings);
- 1,096 of 3,288 planned long-horizon runs, hazards 3, 10 and 30 per instance-day;
- measurement window `t_warm` 3,600 s to `t_end` 46,800 s (about 12 h);
- replicates (selection and held-out) pooled as ratios of sums per (candidate, hazard).

The candidate sets differ by hazard (525 candidates failure-free; 170, 420 and 181 at h = 3, 10 and 30, all-on-demand fleets included). Cross-hazard comparisons therefore mix candidate sets. Figure (a) adds a matched failure-free line (failure-free on the same candidates as that hazard) to separate the hazard effect from the set effect.

**View B (frontier).** A new small run of `experiments/frontier_llama70b_bf16.toml` at commit 96a2afb:
- Llama-3.1-70B BF16, Mooncake conversation splice, explicit replica grid `[1, 2, 4, 8]`, 62 feasible candidates (spot and on-demand, 5 instance types, TP 1-8);
- load multipliers 0.5, 1, 2 on the recorded request rate;
- one hazard (10 per instance-day, fitted `regime_compound_k2`), 1 replicate, 3 h window (1 h warm-up);
- the plan has 186 runs, 93 failure-free and 93 shifted, with the planner's 2.325 CPU-hour estimate; the planner re-bills the 93 failure-free spot siblings, so the ledger shows 186 failure-free + 93 eviction rows;
- all 186 runs finished `ok` with default `standard` outputs; the run took 58 minutes on one standard Colab worker with 2 runner processes;
- nothing was cut. Plan estimate 2.3 CPU-hours is below the 6 CPU-hour limit.

Attainment is the interactive-SLO share of counted requests. TTFT p99 comes from the stored TTFT histogram (bucket width about 9%). Cost per request is window cost / counted requests, over the same measurement window. Evictions are drawn from a fitted bursty process, so at h = 10 over 3 h only 36 of the 93 shifted runs saw at least one loss (273 losses in total). The other 57 shifted runs saw no eviction and are, in effect, failure-free runs. Realised hazard is in the script output (`provider_losses`, `realized_hazard`).

**Pareto set in B.** Minimise cost per request, maximise attainment (or minimise TTFT p99), over all candidate x load points that are serving (attainment >= 0.5). Saturated points (an undersized fleet, TTFT at the 600 s abandonment cap) are drawn faint and excluded: otherwise the cheapest "fleet that serves nothing" would head every front. This threshold is a presentation choice made here, not a pre-declared rule.

## Figures

### A(a) `a_cutoff_headline.png`: the current single-bar headline

Cheapest feasible candidate (q >= 0.95) in dollars per SLO-meeting request against hazard, for the interactive and relaxed SLOs, with the cheapest feasible all-on-demand fleet as a dashed reference and the matched failure-free line.

| | failure-free | h = 3 | h = 10 | h = 30 | all-on-demand |
|---|---|---|---|---|---|
| interactive | 0.00565 | 0.00567 | 0.00728 | 0.00905 | 0.01414 |
| relaxed | 0.00432 | 0.00547 | 0.00547 | 0.00733 | 0.0108 |

Winners are spot p5 (H100) fleets with drain policies, except relaxed failure-free (p5en).

- **Answers well:** how much cheaper than on-demand the best spot fleet is at each hazard, and how that margin shrinks as hazard rises. One number per hazard, easy to quote.
- **Hides:**
  - how close the runner-up is: the winner flips between near-identical fleets (tied sets), so the point has no error band here;
  - the sensitivity to the 0.95 bar (see A(b));
  - fleets just below the bar. The point jumps discontinuously when a candidate crosses q_min, which is also why the h = 3 to h = 10 steps are not smooth in the interactive panel.
  - Partial data: at h = 10 only 156 candidates are feasible of the 420 present.

### A(b) `b_cutoff_qmin_curves.png`: the same headline over q_min in {0.90, 0.95, 0.99}

Three lines per panel, one per bar.

| bar (interactive) | failure-free | h = 3 | h = 10 | h = 30 |
|---|---|---|---|---|
| 0.90 | 0.00565 | 0.00567 | 0.00570 | 0.00724 |
| 0.95 | 0.00565 | 0.00567 | 0.00728 | 0.00905 |
| 0.99 | 0.00903 | 0.00903 | 0.00903 | 0.00905 |

- **Answers well:** how fragile the headline is to the choice of bar. The interactive h = 10 cost moves by 28% between 0.90 and 0.95 and by another 24% to 0.99; at 0.99 the hazard dependence nearly disappears because only the largest p5 fleets qualify at any hazard.
- **Hides / hard:**
  - the number of feasible candidates behind each point (on this data, 23 to 200 at h = 10 across the bars);
  - TTFT-threshold scaling (0.5x, 1x, 2x) is **not drawn**: it cannot be computed from stored data. The SLO TTFT limit is `a + b * input_tokens` per request, and the stored summaries hold only aggregate TTFT histograms, not per-request attainment. Doing it needs a rerun at `--outputs standard` (per-request tables) or SLO variants in the spec.
  - Three bars is still three cutoffs.

### A(b2) `b2_cutoff_vs_qmin.png`: headline cost as a continuous function of q_min

x = q_min from 0.80 to 0.995, one line per hazard (dotted verticals at 0.90, 0.95, 0.99). An extra view, not in the proposal.

- **Answers well:** where the cliffs are. Interactive h = 10 steps up right at 0.95 (0.0057 to 0.0073), so the current default sits on an edge. Relaxed costs are flat until about 0.98.
- **Hides:** the per-candidate detail and the load dimension; still staircase-shaped from a finite candidate set.

### B(c) `c_cost_vs_load.png`: cost vs offered load, failure-free

Left: fleet dollars per hour vs load (flat, one line per candidate). Right: dollars per request vs load (log).

- **Answers well:** the economics of a fixed fleet. A fleet's hourly bill does not change with load, so cost per request falls about 2x per doubling of load until saturation. The right panel shows the 60+ fleets span roughly two orders of magnitude of cost per request at the same load, and that spot fleets sit below on-demand ones of the same shape.
- **Hides:**
  - delivered quality: a cheap line may be a fleet that serves nothing. Cost per request is defined here over counted requests, including requests that missed the SLO;
  - the left panel is trivial for fixed fleets and is shown only to make that point;
  - 62 thin lines are unreadable per candidate. A figure for readers would facet or highlight a few.

### B(d) `d_quality_vs_cost.png` and `d2_quality_vs_cost_evictions.png`: quality vs cost across load

Each grey path is one candidate across the three loads (marker size = load); coloured dots are spot or on-demand fleets, and the outlined points joined by a black line are the Pareto set over serving points. Left: interactive attainment; right: TTFT p99. `d2` is the same for the eviction arm.

Failure-free Pareto set, left panel: it starts at p5 TP4 x8 at 2x load (0.0036 $/request, attainment 0.67), then p5en TP4 x8 at 2x (0.0042, 0.91), p5 TP4 x4 at 0.5x (0.0068, 0.92), p5 TP4 x8 at 1x (0.0072, 0.99), and ends with p5 or p5en TP8 x8 at 0.5x (0.027 to 0.031, 0.997). All are spot fleets.

- **Answers well:**
  - the trade-off itself, without any threshold: for example, along the front, going from 0.67 to 0.99 attainment costs about 2x per request (0.0036 to 0.0072), and the last step to 0.996 costs about 4x more (0.027);
  - which fleets are on the front at which load;
  - that a deployment's position depends on the load it faces.
- **Hides / hard:**
  - the Pareto set mixes loads, so a point at 2x and one at 0.5x are different operating conditions of different fleets. A reader must keep in mind which load each point is at;
  - TTFT p99 saturates at the 600 s abandonment cap for undersized fleets, which flattens the top of the right panel and makes it hard to compare below the knee;
  - the serving threshold (0.5) is a presentation choice;
  - one replicate; Pareto membership of near-ties may not be stable.

### B(e) `e_shifted_curves.png`: eviction-shifted curves

Failure-free (green) and eviction (vermilion) Pareto steps on the same axes. Faint dots are all points; arrows run from the failure-free to the eviction point of spot candidates on the eviction front that actually lost an instance.

- **Answers well:** how much the front moves under eviction. Here it moves modestly. The cheapest-above-0.95 candidate at 1x and 2x load is the same fleet in both arms (p5 TP8 x4 at 1x, p5 TP8 x8 at 2x); at 0.5x it changes from p5en TP2 x8 (0.0078) to p5en TP4 x8 (0.0104). Individual fleets move more: p5en TP8 x4 at 2x loses 0.80 -> 0.17 attainment, p5en TP4 x8 at 1x loses 0.99 -> 0.92.
- **Hides:**
  - only 36 of 93 shifted runs saw any eviction. The shifted curve is a mix of shifted and untouched points, and one replicate at one hazard says nothing about variance across draws;
  - cost per request of shifted points is often lower, because lost instances are not billed while they are down (p5en x8 fleets: -29% to -34%). This is real billing, but it makes the cheaper-and-worse shift easy to misread;
  - the 3 h window is short against the fitted process's regimes. The design doc asks for horizon and replicates to be chosen before the sweep, and neither was tuned here.

## A vs B, side by side

| | A. Cutoff (single bar, or curves over bars) | B. Frontier (load sweep) |
|---|---|---|
| Question | What is the cheapest deployment that meets the SLO, and how does that cost change with hazard? | What does each deployment cost and deliver as load changes, and how does evictions change that? |
| Output | One cost number per hazard and SLO (A(a)); a small family over bars (A(b)); a cost-vs-bar curve (A(b2)) | A cloud of candidate-by-load points with a Pareto set; one curve family per hazard |
| Needs a threshold | Yes: q_min, and the SLO shape. Result moves with it (see A(b)). Curves over bars reduce but do not remove the dependence | Not for the trade-off plot; the Pareto set is threshold-free. A reader still needs a quality level to pick an operating point, and attainment itself is defined by the SLO |
| Fixes | The workload; candidates are sized (headroom) by the search for the base load | The deployment; load varies. Fleet sizes come from a grid, not a search at each load |
| Failure effect shown as | Cost increase of the winner vs hazard, vs a matched failure-free line | Shift of curves and of the front; per-candidate arrows |
| Runtime on these examples | Free from the saved partial sweep (about 3,200 runs already done) | 186 runs, 2.3 CPU-hours, 58 min on one worker |
| Data coverage here | Partial; candidate sets differ by hazard; 3 hazards | Complete for its small grid; 1 hazard, 1 replicate, 3 load points |
| Strength | One quotable number; direct comparison to on-demand; already built into the analysis (tied sets, held-out ranges, evidence labels) | Shows the quality/cost trade-off and load sensitivity directly; no cutoff for the main plot; failure effect appears as a shift of the whole curve |
| Weakness | Cliffs and ties: the winner can flip across the bar; says nothing about what a fleet just below the bar delivers; one load only | Many points to read; the winner for a given requirement is not a single number; Pareto set mixes loads; saturated points need a presentation rule; fixed fleet grid, so it does not search sizes per load |
| Evidence status here | Exploratory (partial sweep); official fields would need the full sweep | Exploratory (1 replicate, 1 hazard, few losses realised); would need replicates before being cited |

The two are not exclusive: a cutoff answer is a horizontal line on B(d), and B's per-load winners above 0.95 are the cutoff view applied per load (cheapest serving candidate with attainment >= 0.95: failure-free p5en TP2 x8 at 0.5x, p5 TP8 x4 at 1x, p5 TP8 x8 at 2x, at 0.0078, 0.0072 and 0.0072 $/request).

## Reproduce

```
# cutoff, from the archived partial sweep
python -m analysis.research.headline_examples cutoff --runs <partial runs dir> --plan <f1f2 plan> --out docs/design/headline-examples
# frontier: plan (burst plan, stage frontier), run all 186 on burst with --shard 0/1, collect, then
python -m analysis.research.headline_examples frontier --runs <runs dir> --plan <frontier plan> --out docs/design/headline-examples
```

Burst runs: plan `76374b06b3e54bd68e98d75c5959e0bb`; a first run `5591288a1635446786a8b1a7e28c9ad9` used a malformed sweep file and only ran the default `test-py` task (no frontier runs); frontier runs `ed97eaacd5114483a1fa361fccd065e0`.
