# Results-audit fixes: before/after on the saved F1/F2 v3 data (Dec 5)

These are the fixes for `results-audit-dec5.md`: 5 blockers, 4 should-fixes and 1 nit, on branch `analysis-audit-fixes`.

A second round (below, "Review of the fixes") applies the owner's decision on exact ties and an independent review of the first commit (3 high, 5 medium, 1 minor). The before/after table shows the numbers after both rounds.

**These numbers are not published.** The HANDOFF headline numbers are unchanged; the owner decides what to publish.

## Data and method

- **Inputs.**
  - Runs: the archived partial sweep `spot-lab-f1f2/data/runs/f1f2-v3/partial`, with 2,100 failure-free rows (1,820 of them ff_rebill siblings) and 1,096 of the 3,288 planned long-horizon runs, all `ok`.
  - Plan: `burst_plans/f1f2-v3/plan`.
  - The plan has cells h = 3, 10 (headline) and 30 per instance-day, with one shared failure-free cell. Each has 2 selection reps (0, 1) and 2 held-out reps (2, 3).
- **"Before"** is main at the audited commit (aaf998f) run on the same ledger.
  - The documented command passes no `--q-min` and no `--plan`, so it uses q_min 0.99.
  - Where it isolates an effect, the before column also shows the old code with `--q-min 0.95`.
- **"After"** is this branch:

  ```
  python -m analysis report <runs> --plan <plan> --out <dir>
  ```

  q_min resolves to 0.95 from the hash-checked spec `experiments/f1f2_v3_llama70b_bf16.toml`.
- **Resamples:** 200. CIs are not compared here.
- **Evidence labels.** A statistic is labelled `official` only when:
  - it has a plan join;
  - every candidate in the cell's planned universe is complete on the selection reps;
  - the chosen candidates are complete on matched held-out reps.

  Anything else is `exploratory` and carries the reason. On this archive, every F1 spot point and every F2 row is exploratory, because long-horizon coverage is incomplete. The all-on-demand reference is official.

## Before/after

| Finding | Quantity | Before | After |
|---|---|---|---|
| B2 q_min | floor used by the documented commands | 0.99 (CLI default) | **0.95** (spec `[timeouts] q_min`, hash-checked; an explicit `--q-min` that differs is recorded as `q_min_override`) |
| B2, B1 | all-on-demand reference, $ per SLO request | $0.022561 (q 0.99; candidate 1d813847) | **$0.014123** (q 0.95; 1ab20fd4; Q 0.953; 2 matched held-out reps; *official*). The old code at q 0.95 also gives $0.014123. |
| B1 F1 break-even | cheapest spot point / all-on-demand | brief: **0.40×** (h ≤ 10), **0.64×** (h = 30), from whichever runs finished, with selection and held-out reps pooled | h = 10: spot drain@notice (ccc6e410) **0.634×**; mixed drain@notice 1.138×. The other 12 h = 10 classes are undefined. **h = 3 and h = 30: undefined**, since no envelope point has complete held-out runs. All *exploratory*: at most 6 of 30–35 (spot) or 14 of 53–63 (mixed) class members are complete on selection. |
| B1 F2 premium | failure-aware vs failure-agnostic pick | brief: **1.15–1.41×** (h = 10), **1.10–2.45×** (h = 30), from same-rep selection and evaluation | **Undefined at every hazard.** The held-out runs of c_A and/or c_F are incomplete (below). |
| B1, B3 F2 regret | c_A / c_F (h = 3 / 10 / 30) | q 0.99: c_A 6eb3397d at all three; c_F none / ccc6e410 / none; regret undefined. q 0.95 (old code): c_A 845c04b1; c_F d30c264e / ccc6e410 / d4308aa1; regret undefined | c_A **845c04b1** at h = 3 and 30. At h = 10, c_A is the **tied set {845c04b1, 8502106d, af2a8294, b4291145}**: four policy siblings with identical failure-free runs, each listed with its fleet and policy, no single winner. c_F **21eb5d93 / 70087129 / aafac152**. Regret **undefined** and *exploratory*: the held-out runs of c_F (all three) and of c_A (h = 3; all four members at h = 10) are incomplete, so the min–max range over the tied pairs is undefined too, with the members named. Universe 196 / 525 / 196, of which 196 / 525 / 196 are complete on failure-free selection and 53 / 86 / 46 on long-horizon selection. |
| B4 Pareto, h = 3 | front points; held-out reps used | 11 points, **all on 1 of 2 planned reps** (q 0.95). At q 0.99: 4 points, all on 1 rep. | 16 points, **all on both planned reps**. 47 candidates complete; 154 listed as excluded with a reason, including candidates outside the planned universe. |
| B4 Pareto, h = 10 | as above | 21 points, 18 on 1 rep (q 0.95). At q 0.99: 6 points, all on 1 rep. | 14 points, all on both reps; 100 complete, 425 excluded |
| B4 Pareto, h = 30 | as above | 12 points, 11 on 1 rep (q 0.95). At q 0.99: 2 points, both on 1 rep. | 17 points, all on both reps; 51 complete, 150 excluded |
| B5 F3 recovery | serving victims re-scored | timestamp pairing on all runs | 27,937 serving victims. 833 change, of which **570** had been scored later than their causal promotion or censored (the audit's count). All 18,122 clusters are attributed `causal`. |
| B5 | censored victims | 838 (h = 3: 5.55%; h = 10: 1.52%; h = 30: 4.56%) | **508** (3.97%; 0.39%; 3.39%) |
| B5 | kill→ready median / p90 (s) | h = 3: 103.2 / 223.2; h = 10: 223.2 / 384.7; h = 30: 223.2 / 514.1 | h = 3: 103.2 / 223.2; h = 10: 223.2 / **363.2**; h = 30: 223.2 / **520.2** (censored victims excluded, as before) |
| B5 | run 00a6f4735c8430ad, victim 4 | censored | **−115.0 s** via its standby, promoted at notice |
| F3 pairing | event pairs per hazard cell | first event per `pair_id` | one record per event arm within its own cell. **No change on this archive**: it has no event-conditioned runs. |
| First-order | uncovered tail | `lower_bound` / `J_bound = "lower_bound"` | `uncovered` / `J_bound = "uncovered_mass"`, with no direction claimed. No change on this archive. |
| Sizing | probe execution errors | Q = 0 (could certify N + 1 or drop a shape) | `unresolved`; reported in sizing.json `unresolved` / `unresolved_slos` / `unresolved_units`; the main plan refuses it. **No change for v3**: all 142 probes in the archived sizing are `ok`, and all 9 units are `ok`. |
| ff_rebill | daily transfer; standby startup | transfer split in proportion to daily cost; standby startup at the active factor | transfer kept on its charged day (`ts_fleet`); per-instance-class rescale; a nonzero transfer bin that straddles a day boundary makes the split `approximate`. **No change on this archive**: all 1,820 rebilled rows (cost, startup, standby, daily) are identical, and all are still `daily_rebill = exact` (12-hour warm-start windows). |
| Variants | partition | pooled | one report / figure set per variant class (`variant-<v>/` plus an index when there are several). **No change**: the archive is BF16-only (one class). |
| Nit | HANDOFF hand-off row | 0.812 → 0.632 (unlabelled) | "failure-free Q 0.812 → 0.632; with evictions 0.654 → 0.505" |

## Notes

- **Why c_F changed at h = 10 as well (B1/B3).**
  - The old selection dropped any candidate whose *held-out* runs were missing. For example, 70087129 at h = 10 had both selection reps but no held-out reps. Which candidates the old code could choose therefore depended on which evaluation draws had finished.
  - Now a choice uses the selection reps only. A chosen candidate whose held-out runs are incomplete leaves the regret or point *undefined*, with a reason; the choice does not silently move to a different candidate.
  - At h = 3 and h = 30 the planned universe also changes the set: spot-free candidates enter and headline-only policies leave. The audit expected c_F changes at those two hazards.
- **c_A ties (owner decision, second round).**
  - Policy siblings share identical failure-free runs (ff_rebill). Whenever headline-only policies are in scope, c_A is therefore an exact tie at the headline cell.
  - An exact tie (c_A, c_F, or an F1 point) is reported as the **whole tied set**, with each member's fleet and policy and the shared selection value. No output or figure names one member as "the" choice.
  - Held-out quantities become ranges over the set: regret (min/max over pairs a ∈ c_A, f ∈ c_F, and the pair attaining each), the premium, and the break-even ratio. Each member is evaluated on its own matched held-out reps. If any member lacks complete held-out reps, the range is undefined and the members are named; the set is never shrunk.
- **A bug found during the recompute and fixed.** The first version of the completeness check let a *spot* candidate with no long-horizon rows borrow its failure-free rows; only spot-free candidates may stand in. This briefly showed spot points with premium exactly 1.000. Regression test: `test_audit_b1_spot_candidate_never_borrows_failure_free_runs`.
- **Coverage is the binding constraint.**
  - Only 46–86 of the planned candidates per cell have both long-horizon selection reps.
  - Regret and break-even need the full sweep, or at least every planned held-out run of the chosen candidates.
  - The brief's figures stay exploratory (`analysis/research/f1f2_v3_brief`: CSVs carry `evidence = exploratory`; chart titles are prefixed).

## Regression tests (each fails on aaf998f)

| Finding | Test |
|---|---|
| B1 | `analysis/tests/test_results_audit.py::test_audit_b1_envelope_chosen_on_selection_and_undefined_on_incomplete_heldout`, `::test_audit_b1_spot_candidate_never_borrows_failure_free_runs`, `::test_audit_b1_regret_needs_complete_matched_heldout`, `::test_audit_b1_brief_is_labelled_exploratory` |
| B2 | `::test_audit_b2_q_min_resolved_from_plan_and_override_recorded`, `::test_audit_b2_q_min_prefers_the_hash_checked_spec` |
| B3 | `::test_audit_b3_out_of_scope_never_c_A_and_all_on_demand_in_universe`, `::test_audit_b3_ties_go_to_the_lowest_key_and_are_reported` |
| B4 | `::test_audit_b4_pareto_excludes_incomplete_and_seed_mismatched`, `::test_audit_b4_pooled_table_never_ranks_survivors` |
| B5 | `::test_audit_b5_promotion_follows_the_recorded_cause`, `::test_audit_b5_legacy_records_fall_back_to_time_pairing_labelled` |
| F3 pairing, uncovered mass | `::test_audit_f3_each_event_paired_within_its_cell`, `::test_audit_first_order_uncovered_mass_has_no_direction` |
| Sizing | `tools/tests/test_search_v3.py::test_audit_sizing_probe_error_is_unresolved_not_q0`, `::test_audit_sizing_errors_at_the_cap_do_not_drop_the_shape` |
| ff_rebill | `::test_audit_rebill_daily_transfer_stays_on_its_day` (old: $60 / $120; new: $40 / $140), `::test_audit_rebill_standby_startup_at_the_standby_price` |
| Variants | `analysis/tests/test_results_audit.py::test_audit_variant_partition_keeps_fp8_out_of_bf16` |

## Review of the fixes (second round)

The owner's tie decision plus an independent review of bfe77c5. Python only; regression tests in `analysis/tests/test_review_fixes.py` and `tools/tests/test_search_v3.py::test_review_*`.

| Item | Before (bfe77c5) | After |
|---|---|---|
| Ties (owner) | c_A = lowest key, others in `ties_A`; ranges absent | Tied **sets** in every output: `c_A`/`c_F` are the `;`-joined set with `c_A_members` (fleet; policy), `c_A_n`; F1 `chosen` is the set with `n_tied`, `chosen_members`, `J_min`/`J_max` and the members attaining them; regret, premium and break-even are min–max ranges (`regret_min`/`regret_max`, `regret_range_status`). F2 panel (b) is P(tied sets disjoint); decision agreement in robustness means the sets overlap; a range spanning 0 has sign "mixed". Test: the 4-way tie gives a 4-member set and regret range 0–0.08; one member without held-out reps makes it undefined. |
| 1 Plan join (high) | ignored `planner_key`; a missing seed took the planned seed; env/trace checked against the cell's modal value | A row counts only if its `planner_key` is the planned key (or the sibling's `<key>+rebill:<sib>`); a missing seed is a mismatch when the plan declares one; process, hazard and trace are checked against the planned run TOML. Tests: missing seed, unplanned key, rebill key, every candidate on the same wrong trace. **No change on this archive** (every row has its key and seed; no trace runs). |
| 2 Legacy CSV report (high) | `KeyError` when a cell or variant had no complete candidate; every variant iterated for every cell | `pooled_table` has a stable schema; `pareto()` ranks only complete rows; variants are looped only where they have candidates. Tests: an all-incomplete cell; BF16 and FP8 on disjoint cells. |
| 3 Figure evidence (high) | official if any plan existed and the candidate was complete; excluded candidates drawn with surviving-rep J | `official` only for a cell in the plan whose **whole** planned universe is complete; excluded rows carry no J/Q/latency and are not drawn (nor as c_A/c_F markers); F2 provenance lists `excluded` [{cand, reason}]. Tests check the F2 sidecar and CSV. |
| 4 Break-even (medium) | ratio to the cheapest all-on-demand line of any cell | each point divides by its own failure-free cell's reference (`ref_cell`); evidence official only if both are; undefined (with reason) if that reference is missing. Test: two references. **No change on this archive** (one failure-free cell). |
| 5 Vanishing cells / partitions (medium) | a planned cell with no ok rows and a planned FP8 partition with no rows disappeared; inputs joined to the first plan found | planned failure cells without rows appear with `coverage_status = insufficient coverage`; planned variants get a stub report (`coverage.json`, index marked); inputs from different plans are refused unless `--plan` is given. |
| 6 F3 pairing (medium) | duplicates or mismatched bases dropped events silently | identical base records are deduplicated by run key; base and event must share rep, split and seed; each unpaired event is listed with its reason (`tables/unpaired_events.csv`, F3 provenance `unpaired_events`). No event-conditioned runs on this archive. |
| 7 Sizing (medium) | an ok probe with a missing/malformed summary counted as Q = 0 | `summary_problem` validates window, `n_counted` > 0 and numeric q/n_slo per SLO; such a probe is `invalid_summary (...)`, i.e. unresolved; `--retry-errors` regenerates it. **No change for v3**: the 56 archived probe summaries are all valid; all 9 units stay `ok`. |
| 8 ff_rebill day split (medium) | a charge in a bin straddling a day boundary was put on the earlier day and labelled exact | such a bin labels the split `approximate (...)` (bin width from `dt_s`, else the series' spacing). Test: t_warm 5 s, 10 s bins, charge in the bin at 86,400 s. **No change on this archive** (all 1,820 still exact). |
| Minor: brief labels | label checked in source only | every CSV the brief writes goes through `write_csv` (adds `evidence = exploratory`; 5 of 11 CSVs lacked it) and every chart through `save_labelled` (stamped EXPLORATORY); the test checks the generated outputs. |

**What changed in the numbers.** Only the presentation of the h = 10 c_A: the 4-member tied set replaces "845c04b1 (ties in `ties_A`)". Every other number in the table above is unchanged by the second round: the all-on-demand reference ($0.014123, official), the two defined h = 10 F1 points (0.634× and 1.138×, singletons), c_F at all hazards, regret undefined everywhere, and the Pareto counts (h = 3 / 10 / 30: 16 / 14 / 17 front points, 47 / 100 / 51 complete, 154 / 425 / 150 excluded). The stricter plan join excluded no additional row on this archive.

## Review of d0975d6 (third round)

- Pareto estimates and F2 panel (f) use the ledger rows that passed coverage for the relevant split and SLO. Planned runs require their declared draw metadata and a readable run TOML when one is referenced.
- F1 and both regret estimators retain exact tied sets. Held-out costs, attainment and regret use min–max ranges, and an undefined or incomplete operand invalidates the affected estimate. F1 draws tied all-on-demand references and F2 draws tied regret at matched hazards.
- Legacy CSVs retain planned cells and precision partitions through all-failed long-horizon runs. F3 excludes same-key base conflicts and pairs without verifiable draw identity. Sizing and retry validate the same required SLOs and reject non-finite windows and counts.

The `test_round3_*` cases in `analysis/tests/test_review_fixes.py` and `tools/tests/test_search_v3.py` cover these regressions.
