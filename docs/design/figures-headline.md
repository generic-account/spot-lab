# Headline figures: design (proposal)

Status (2026-12-07): **proposal with working prototypes.** Nothing here is a result. The owner's headline remains the **load frontier** (HANDOFF §1); this document designs the figure set around it, says which data each figure needs, and what the planned sweeps already produce.

- **Prototype script:** `analysis/research/fig_prototypes.py` (read-only over run directories; no simulator or planner change).
- **Prototype PNGs (2x scale):** `docs/design/fig-prototypes/p1_*.png` to `p8_*.png`.
- **Prototype data:**
  - the archived partial F1/F2 v3 sweep (older engine, 1,096 of 3,288 eviction runs, hazards 3 / 10 / 30, 525 candidates; see `headline-examples.md`, "Data", View A);
  - the 186-run frontier example (`headline-examples.md`, View B: 1 replicate, 1 hazard, 3 h window).
  
  Every prototype carries a kicker: **EXPLORATORY** (real runs, not citable) or **SYNTHETIC: LAYOUT ONLY** (invented numbers; only `p8`).

## 0. Conventions shared by every figure

**Binding rules (AGENTS.md):**
- Absolute costs are labelled "vLLM 0.32-class, <model> <precision>, <workload>, AWS list prices" in the footer. Titles and the reading lead with relative comparisons (ratios, break-even discounts, signed savings).
- **BF16 and FP8 never share axes.** FP8 (`fp8`, ModelOpt static) gets its own copy of a figure, marked "sensitivity: timing about half analytical".
- Hypotheses stay hypotheses. "Correlated shocks are what hurt" can be the *question* in a title, never the claim.

**Encoding:**
- **Colour = market mix, everywhere:** spot `#257de0`, mixed `#00b894`, on-demand `#f47230` (dataviz reference slots 1–3, the only three that validate all-pairs under CVD; validator run, all checks pass; the contrast WARN for orange and aqua is met by legends and direct labels). Regions in phase diagrams use 28% tints of the same hues; boundaries are ink.
- **Mix definition** (from ledger columns): `aggregated_spot_fraction` = 1 → spot; = 0 with no standby → on-demand; anything else, including on-demand actives with a spot standby → mixed. P/D: the same rule per role (§8).
- Ordered quantities (hazard, replicate count) use a single blue ramp, never a second categorical hue.
- **Attainment on a "nines" scale:** y = −log10(1 − q), ticks labelled 0.5 / 0.9 / 0.95 / 0.99 / 0.995. Linear q hides everything above 0.95, which is where the decisions are.
- Frontiers are drawn as **stepped envelopes** ("post" steps: the cheapest way to reach at least that attainment), extended right to the axis edge. Dominated points are faint 9 px dots; envelope members are 30 px with a 2 px white ring.
- Points with q < 0.5 (saturated) are drawn as small triangles on the bottom edge. They are kept visible but are never frontier members (presentation rule carried over from `headline-examples.md`).
- **Seed uncertainty:** replicate bootstrap (resample a candidate's runs within each hazard; ratio-of-sums pooling), 5–95% bands. Where a cell has one replicate per candidate the band has zero width; the footer says so.
- **Cost unit:**
  - frontier figures: $ per million committed output tokens (production: `analysis.outputs.frontier_points`, `ts_fleet.committed_tokens`; the prototypes use the summary `delivered_tokens`);
  - requirement figures: $ per SLO-meeting request (F1's unit).

### The spot-discount axis is free

Prices do not feed back into the simulated dynamics: the discount is constant and price-cap kills are not built (HANDOFF §1, Provider row). So every run can be **re-billed exactly** at any discount d:

    cost(d) = cost_od + cost_other + cost_spot × (1 − d) / (1 − d_billed)

- Own runs: `cost_spot` and `cost_od` come from the per-instance bills in `instances.jsonl` (`market`, `bill.total`). On the prototype data, the split reconciles with `summary.bill.total` to 4e-12.
- ff_rebill siblings: the split is analytic, using the same price rule as `analysis/ff_rebill.py`. Standby bills count as spot (the default standby market).

**Proposal:** add `cost_spot` / `cost_od` columns to `analysis/ledger.py` (both are already computed in `fig_prototypes.market_split`).

**Caveat for the text:** real discount and hazard are correlated across pools. The diagram treats them as independent axes, as a sensitivity analysis, and must say so.

## 1. Figure list

| # | Figure | Question | Data today | Extra sweep needed |
|---|---|---|---|---|
| H1 | Load frontier (headline) | How far do evictions push the spot frontier toward on-demand, at each load? | Frontier example (1 rep, 1 hazard) | Frontier spec as planned, plus mixed fleets, 3 hazards, replicates: **~30 CPU-h** (3 h window) or **~120 CPU-h** (12 h) |
| H2 | Cost/quality Pareto by market mix | Which market mix sits on the frontier at a fixed load, with and without evictions? | F1/F2 v3 (planned) | none |
| H3 | Phase diagram: hazard × spot discount | Where does on-demand win? | F1/F2 v3 + free re-billing | none for 3 hazards; denser hazard grid **~45 CPU-h** |
| H4 | Phase diagram: hazard × q_min (break-even discount) | How strict must the SLO be, and how deep the discount, before on-demand wins? | F1/F2 v3 | as H3 |
| H5 | Phase diagram: correlated-shock severity × q_min | Do correlated shocks, not the mean hazard, move the boundary? (hypothesis test) | none | **~35 CPU-h** |
| H6 | Cost of nines | What does one more nine of attainment cost, spot vs on-demand? | F1/F2 v3 | none; optional extra headroom levels **~15 CPU-h** |
| H7 | Regret | What does choosing the fleet without modelling evictions cost? | F1/F2 v3 (selection / held-out) | none |
| H8 | Recovery policies, paired | Which recovery policy helps, at what cost, by hazard? | F1/F2 v3 (all policies at h = 10 only) | all policies at h = 3 and 30: **~65 CPU-h** (2 reps) to ~130 (4 reps) |
| H9 | P/D market split | Where does spot prefill + on-demand decode win? | none | **~15-30 CPU-h** pilot, ~120 CPU-h full |
| H10 | TTFT-bound strictness (variant of H4) | Does the answer change with the TTFT bound rather than q_min? | F1/F2 v3 at `--outputs standard` | none (post hoc from per-request tables) |

**Run-cost basis.** The archived partial sweep measured 10.4–11.1 CPU-s per simulated hour, so a 13 h F1/F2 run (12 h window plus 1 h warm-up) costs about 0.05 CPU-h. The budget note in the archive measures ~0.06 CPU-h per run, including overheads. Frontier runs (3 h) cost about 0.0125 CPU-h each at the frontier doc's 15 s per simulated hour. These are older-engine timings; the perf pass is expected to lower them. Non-headline hazards in the F1/F2 v3 plan hold 166 candidates × 4 replicates = 664 runs each (plan.jsonl counts); the headline hazard holds 1,960.

## 2. H1. Load frontier (headline). Prototype `p2_load_frontier.png`

**Question.** At each offered load, how does the cheapest way to reach a given attainment compare between spot and on-demand fleets, and how far do evictions shift the spot frontier?

**Encoding.**
- x: $ per million committed output tokens (log).
- y: interactive attainment (nines scale).
- Facets: one per load multiplier.
- Colour: market mix. On-demand frontier: one solid envelope, the same in both arms because on-demand is unaffected. Spot frontier: failure-free (solid, filled markers) and under evictions (thinner, hollow markers). Mixed frontier: green, once mixed fleets are in the spec.
- Arrows: the same fleet, failure-free → evictions, drawn only for runs that realised a loss.
- Second row (production): TTFT p99 on y, the same encoding. Alternative: the Epoch axes (per-user tok/s vs tok/s per GPU) from `analysis.outputs.frontier_points`, coloured the same way.
- Facet columns are loads. Hazards would be extra rows: h = 3 / 10 / 30, each overlaid on the shared failure-free frontier.

**Fields.**
- Ledger: `axis_frontier.arrival_rate_multiplier`, `mode`, `candidate_id`, `aggregated_spot_fraction`, `aggregated_standby`, `cost`, `n_slo__interactive`, `n_counted`, `provider_losses`, `h_declared`, `rep`.
- outputs.v3: `ts_fleet.committed_tokens`, `in_window`, `t_lo`, `t_hi`; requests `ttft_s`, `tpot_s` and `counted` for p99 and per-user speed.

**Sweep.**
- `experiments/frontier_llama70b_bf16.toml` as written gives spot and on-demand at one hazard (10), 1 replicate and a 3 h window. That is the prototype's data and too thin to cite: only 36 of 93 eviction runs saw a loss.
- Minimal citable extension:
  - `spot_fraction = [0.0, 0.5, 1.0]`;
  - `hazards = [3, 10, 30]`;
  - `n_selection = 2`, `n_heldout = 2`.
- Failure-free runs of the spot and mixed siblings are re-billed (ff_rebill), so only eviction runs grow: 3 loads × 3 hazards × (31 spot + 31 mixed) × 4 replicates ≈ 2,230 runs.
- Cost: ≈ **28 CPU-h** at the 3 h window, plus ≈ 5 CPU-h failure-free. At a 12 h window (recommended, so the regime process cycles), ≈ **120 CPU-h**.
- The window must be chosen before the sweep (`frontier.md`).

**Reading guide.** The on-demand envelope sits right of the spot envelope by about 1 / (1 − d) wherever the same shape tops both. The interesting content is where the eviction envelope bends down toward or below the on-demand one at high nines.

## 3. H2. Cost/quality Pareto by market mix. Prototype `p1_pareto_market_mix.png`

**Question.** At the trace's own load, which market mix forms the frontier, and does that change under evictions?

**Encoding.**
- x: $ per million output tokens (log); y: attainment (nines).
- Three stepped envelopes, one per mix, over faint per-configuration dots.
- Facets: failure-free | h = 10 | h = 30. Facet h = 3 when the full sweep lands.
- Panel titles carry the configuration count.

**Fields.**
- Ledger: `candidate_id`, `h_declared`, `mode`, `aggregated_spot_fraction`, `aggregated_standby`, `cost`, `delivered_tokens` (production: committed tokens), `n_slo__interactive`, `n_counted`.
- Replicates pooled as ratios of sums.

**Sweep.** F1/F2 v3 (`experiments/f1f2_v3_llama70b_bf16.toml`) already has spot fractions 0 / 0.5 / 1, standby 0 / 1 and hazards 3 / 10 / 30. **No extra runs.**

**Note for the caption.** In failure-free runs, spot and mixed fleets of one shape serve identically (ff_rebill), so their failure-free envelopes differ only by price. That is the expected 1 / (1 − d) offset and a sanity check, not a finding.

## 4. H3. Phase diagram over hazard × spot discount. Prototype `p3_phase_discount_hazard.png`

**Question.** *Under which conditions does on-demand win?* At each (hazard, discount) cell, the market mix of the cheapest fleet that meets q_min, and the break-even discount above which some spot-using fleet is cheaper.

**Encoding.**
- x: hazard (cells; failure-free, 3, 10, 30); y: spot discount 0–0.95.
- Region fill: tint of the winner's mix colour.
- Black mark per hazard cell: break-even discount d*, with a grey 5–95% replicate-bootstrap band.
- Hairline: the billed discount (0.6).
- Facets: q_min ∈ {0.90, 0.95, 0.99}. A second row can show the relaxed SLO.
- With a denser hazard grid, columns become a continuous log-hazard axis and the marks become a boundary curve with a band.

**Fields.** As H2, plus per-row `cost_spot` / `cost_od` (re-billing, §0) and `split` / `rep` for the bootstrap.

**Sweep.**
- Discount: **free** (re-billing).
- Hazard: F1/F2 v3 gives three values. A smooth boundary needs about 8 log-spaced hazards: add **1, 2, 5, 20, 50** per instance-day to `[environment].h_per_instance_day`, at the non-headline policy scope.
- Minimal version: drain@notice only, OPF off, 2 replicates. That is ~83 spot candidates × 2 = 166 runs per hazard ≈ 9 CPU-h; 5 hazards ≈ **45 CPU-h**.
- At the full non-headline scope (166 candidates × 4 replicates) it is ≈ 36 CPU-h per hazard (**180 CPU-h**).
- The reduction rules stay static (AGENTS.md). No hazard value is chosen from outcomes.

**What the prototype shows (exploratory, not citable).** At the billed 0.6 discount, spot (or mixed) is cheapest in every cell. On-demand only wins below a discount of about 0.05 (q_min 0.90) or 0.38 (q_min 0.95), and only at h = 30. Mixed fleets occupy a band of low discounts at h = 10–30.

## 5. H4. Phase diagram over hazard × q_min (break-even discount). Prototype `p4_phase_qmin_hazard.png`

**Question.** One panel that answers "how strict, and how cheap must spot be?": the minimum spot discount at which a spot-using fleet beats the cheapest on-demand fleet, over hazard and required attainment.

**Encoding.**
- x: hazard cells; y: q_min (nines, 0.80–0.995); colour: break-even discount d* on the sequential blue ramp, with the billed 0.6 marked on the colour bar.
- Orange cross-hatch: d* > billed discount, so on-demand wins at today's price. It includes "on-demand wins at any discount", drawn as the darkest step.
- Grey hatch: no on-demand fleet is feasible.
- Labels at q_min 0.90 / 0.95 / 0.99: "d* [5–95% band]".

**Fields and sweep.** As H3. This view and H3 are two projections of one table, `d*(hazard, q_min)`. Use H4 as the main-text figure and H3 in the appendix.

**Prototype reading.** The cross-hatched region appears only at the top, above about 0.994 at h = 10 and 30. That is where only the largest on-demand fleets qualify. Expect this edge to move with replicates.

## 6. H5. Correlated shocks × SLO strictness (proposed; no prototype)

**Question.** Does the boundary depend on how correlated losses are, at a fixed mean hazard? This tests the hypothesis "correlated shocks are what hurt". The figure's title must pose it as a question.

**Encoding.**
- As H4, with x = correlated-shock severity: the regime process's severity mean, i.e. the fraction of a pool killed per event; HANDOFF §2 lists severity as a sweep axis because it is unidentified by the fits.
- Mean hazard held at 10 per instance-day.
- Facet: q_min, or a single H4-style panel.

**Sweep.**
- 4 severity levels (fitted 0.01, 0.1, 0.3, 0.6) × the h = 10 spot candidates under drain@notice only (~83) × 2 replicates ≈ 664 runs ≈ **35 CPU-h**. With OPF too (166 candidates), ≈ 70 CPU-h.
- Failure-free runs are shared.
- Severity must enter as an `[environment]` axis value. If the experiment schema cannot set it today, that is a small planner change, outside this document's scope.

## 7. H6. Cost of nines. Prototype `p5_cost_of_nines.png`

**Question.** What does one more nine of attainment cost, and does the spot advantage survive at high nines?

**Encoding.**
- x: required attainment (nines); y: cheapest $ per SLO-meeting request, indexed to 1x = failure-free, any market, q_min 0.9 (log).
- Two staircase lines: any market (blue), on-demand only (orange).
- Facets: hazard.
- In-panel key: the cost multiplier from 0.90 to 0.99 for each line.

**Fields and sweep.** As H2. **No extra runs.** The candidate grid tops out near 0.995 attainment. Resolving 0.999 needs larger headroom levels, e.g. `headroom = [..., "x2"]` at the headline hazard: +~300 runs ≈ **15 CPU-h**.

**Prototype reading.** One extra nine costs about 1.6x for both lines. At h = 30 the spot line jumps to the on-demand line just under 0.995, where the curves meet.

## 8. H7. Regret of the failure-agnostic choice. Prototype `p6_regret.png`

**Question.** If you size and choose a fleet from failure-free runs, what do you pay, or miss, under evictions?

**Encoding.**
- One row per (hazard, q_min).
- Diamond at 1: the failure-aware choice.
- Circle at the failure-agnostic choice's relative cost: hollow if it misses q_min under evictions, labelled with its realised q.
- Colour: the chosen fleet's mix.
- Production variant: two columns (Δcost, Δq) instead of labels.

**Fields.** As H2 plus `split`. **Protocol (F2):** select on `split = selection`, score on `held_out`. The prototype pools splits; its footer says so.

**Sweep.** F1/F2 v3 as planned. **No extra runs.**

**Prototype reading.** Where the agnostic pick misses, it is 18–35% *cheaper* but misses q_min (q 0.88–0.94). The regret is in attainment, not dollars, so the production figure should lead with Δq.

## 9. H8. Recovery policies, paired. Prototype `p7_recovery.png`

**Question.** For the same active fleet at the same hazard, what does each recovery policy change in attainment and cost, relative to drain at the notice?

**Encoding.**
- Rows: policies. Two panels: Δ attainment (pp) and Δ $ per SLO request (%).
- Faint dot per fleet; median dot plus IQR bar; colour = hazard (blue ramp).
- n per row on the right edge.

**Fields.** Ledger `policy`, `replace_at`, `aggregated_instance_type`, `aggregated_tp`, `aggregated_replicas`, `aggregated_spot_fraction`, `aggregated_standby`, and the H2 cost fields. Pair on the active fleet; OPF pairs include the standby's cost, and the caption says so.

**Sweep.**
- F1/F2 v3 runs every policy only at the headline hazard (10); h = 3 and 30 are scoped to drain@notice + OPF (`policy_scope`).
- Comparing policies across hazard adds the other policies at 3 and 30: 1,960 − 664 = 1,296 runs per hazard at 4 replicates, so 2,592 runs ≈ **130 CPU-h**, or ≈ **65 CPU-h** at 2 replicates.
- The F3/F4 migration and network sweep (HANDOFF §3.4) is the natural home for migrate / jit_hybrid / admission_hybrid on the same layout. PP recovery options (a) / (b) / (c) wait for the SpotServe fixes.

## 10. H9. P/D market split. Prototype `p8_pd_phase_synthetic.png` (SYNTHETIC: LAYOUT ONLY)

**Question.** Where does spot prefill + on-demand decode beat all-spot and all-on-demand?

**Encoding.**
- x: hazard; y: workload input:output token ratio (log).
- Regions: the winner's per-role market split (spot/spot, spot prefill + on-demand decode, on-demand/on-demand; on-demand prefill + spot decode as a fourth class if it ever wins).
- Boundaries with bands as in H3.
- Per-role spot discounts can be re-billed independently, as in §0, per role.

**Fields.** Ledger `prefill_*` / `decode_*` candidate columns (spot_fraction, instance_type, tp, replicas), per-role bills from `instances.jsonl` (`role`, `market`), and the H2 cost and SLO fields.

**Sweep.** There is no P/D market-split experiment (HANDOFF §3: "heterogeneous P/D experiments: mechanism exists, none planned").
- Pilot: 3 workloads spanning the ratio (Mooncake conversation, AgentX 128k, a short-prompt trace) × 3 hazards × ~20 P/D shapes × 3 spot-using role splits × 2 replicates, at a 3 h window. That is ≈ 1,080 eviction runs + ~120 ff runs ≈ 15 CPU-h at the flat rate. Budget **~30 CPU-h** because P/D runs price two roles.
- 12 h windows, 4 replicates: ≈ **120 CPU-h**.
- P/D sizing probes are extra.
- Only real mechanisms: vLLM NIXL hand-off (default).

## 11. H10. TTFT-bound strictness (variant of H4)

y = TTFT-bound scale (0.5x, 1x, 2x, 4x of the interactive `a + b · input_tokens` bound) instead of q_min, at a fixed q_min.

- **Needs per-request tables:** `requests.parquet` `ttft_s`, `tpot_s`, `input_tokens`, `counted`. The F1/F2 v3 spec sets `artifacts = { requests = "none" }`, but outputs.v3 `--outputs standard` (the default) writes `requests.parquet` regardless (HANDOFF §1, Run outputs). Run the sweep at `standard`.
- Re-scoring SLOs post hoc then needs no extra simulation. The archived partial sweep lacks these tables, so there is no prototype.

## 12. What to run, in order (compute summary)

1. **F1/F2 v3 as planned** (~200 CPU-h, at `--outputs standard`). Feeds H2, H3, H4 (three hazards), H6, H7, H8 (h = 10), H10.
2. **Frontier with mixed fleets, 3 hazards, 4 replicates** (~30 CPU-h at 3 h, ~120 CPU-h at 12 h): H1.
3. **Hazard densification** for H3/H4 (~45 CPU-h minimal).
4. **Severity × q_min** for H5 (~35 CPU-h).
5. Optional:
   - policies at h = 3 / 30 for H8 (~65 CPU-h at 2 replicates);
   - extra headroom for H6 (~15 CPU-h);
   - P/D pilot for H9 (~15-30 CPU-h).

## 13. Reproduce the prototypes

```
.venvs/tools/bin/python -m analysis.research.fig_prototypes \
  --f1f2-runs <archived f1f2-v3 partial runs> --f1f2-plan <its burst plan> \
  --frontier-runs <frontier example runs> --frontier-plan <its plan> \
  --cache <scratch dir> --out docs/design/fig-prototypes [--boot 200] [--only p3,p4]
```

- Ledgers and the market split are cached in `--cache`.
- 200 bootstraps take about 2 CPU-minutes. The rest takes seconds.
