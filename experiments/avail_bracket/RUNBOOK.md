# Availability Stage 1 runbook

Run from the repository root after merging the availability and pricing prerequisites.
Stage 1 is a finite-horizon pilot with a 1 h warm-up and 12 costed hours.
Keep the same checkout and generated plans through collection and analysis.

## Plan

```bash
PY=.venvs/tools/bin/python
P=burst_plans/avail-bracket
R=data/runs/avail-bracket   # results moved here 2026-12-08 (gitignored)
DATA_CHECKOUT=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
STAGE=$(mktemp -d /tmp/spotlab-availability-inputs.XXXXXX)

bash tools/burst/stage_inputs.sh "$DATA_CHECKOUT/data" "$STAGE/data" \
  tools/burst/inputs.txt tools/burst/inputs-tests.txt
SPOTLAB_DATA_ROOT="$STAGE" "$PY" -m experiments.avail_bracket.plan all
"$PY" -m tools.planner budget "$P/stage1" --runs "$R/stage1"
burst data put spotlab-inputs "$STAGE/data"
```

The experiment.v3 base spec is `experiments/avail_bracket_f1f2.toml`.
Block TOMLs are overlays read by `plan.py`. The planner runs with both shapes
in every block to keep the same pool universe. The experiment assembler
retains the pre-declared fleet and policy tuples and replication ranges.
It also writes an explicit fleet-class map for P3. Each block's
`plan.jsonl` is its expected grid. `stage1` combines 1, 1-H, 1-S, 1-Br and ff.
The smoke plan uses rep 0 and the full-spot drain and OPF candidates
on both shapes. Collect those validation runs separately. The extension
can be planned ahead.

The base `spotlab-inputs` dataset supplies the v3 workload, pooled eviction
fit, timing specs, coverage and AISim systems. The fitted availability
params are in source, so an extra dataset manifest is unnecessary.
Plan against the same staged tree uploaded to Colab. P3c verifies the
digest of the entire AISim systems directory before simulation, including
files for GPU types this experiment does not use. The full local cache
and the staged subset therefore produce distinct plans. Keep the staging
directory until collection and analysis finish. The upload is content
addressed. Coordinate any update to the shared dataset with the orchestrator.
See [the burst dataset runbook](../../docs/burst.md).

## Smoke and gate

```bash
bash tools/burst/stamp.sh --allow-dirty
burst run --queue --wait --high-mem --max-hours 1 -- bash experiments/avail_bracket/worker.sh 0 0/1 8
burst run --queue --wait --max-hours 1 -- bash tools/burst/task.sh test
```

On the orchestrator, collect either completed run with
`burst collect "$RUN_ID" --outputs`. The smoke task writes `smoke-check.txt` after validating all 12 run
directories. Its event rows must collectively exercise an opened window, a
window refusal with a 180 s probe, an OPF recovery obligation and rebalance.
Every run must have fleet mix, the two costed sub-windows and the same event
stream. A V0 run has no availability coverage block or window refusals.

## Launch and collect Stage 1

After reviewing the plan and smoke evidence, submit one sweep with all five
analysis blocks. Three 8-vCPU workers give 24 potential concurrent runs.
The nominal 56.7 CPU-h is about 2.4 h at that occupancy. The 4 h cap allows
for build, execution variance and collection. The 54-run failure-free block
contains 36 selection runs for the 12 spot-bearing candidates and 18
comparator runs for the two all-on-demand candidates. P3c plans direct
failure-free runs for this availability grid.

```bash
bash tools/burst/stamp.sh
burst sweep experiments/avail_bracket/sweep.toml --queue --workers 3 --high-mem --max-hours 4
```

Set `RUN_ID` to the returned run ID and wait for completion before collection.

```bash
burst collect "$RUN_ID" --outputs
"$PY" -m tools.planner merge-runs "$R/stage1" \
  "$HOME/logs/burst/$RUN_ID"/tasks/*/out/runs --plan "$P/stage1" --allow-partial
"$PY" -m analysis availability "$R/stage1" --plan "$P/stage1" \
  --fleet-class "$P/stage1/fleet-class.json" --out "$R/report"
```

Read `availability.md` and `availability.json` in the report directory.
P3 includes 1-S and 1-Br in completeness and digest checks. Its default
effect estimates cover V½ and V2 as secondary variants. For 1-S and 1-Br
contrasts, pair on shape, configured fleet, OPF and rep. Changing the
policy keys or replacement point changes the candidate ID.

Use the planned grid when diagnosing incomplete arms. Rerun missing or
errored keys once per §6.3, using their original plans and seeds. Merge
the recovered results with the original shards before recomputing the
report. Completed-infeasible runs count as completed.

## Conditional extension

Check `.extension.extend` in `$R/report/availability.json`. Submit the
extension once if it is true. This means an evaluated P1 or P2 has a
90% CI half-width above ln(1.05), or an undefined interval with feasible
arms. Keep the base report because it freezes selection from reps 0–2.
The extension adds 192 failure arms and eight paired failure-free
comparator arms at h = 10. The h = 3 and 30 blocks retain reps 3–8.

```bash
jq -e '.extension.extend == true' "$R/report/availability.json" && \
  burst sweep experiments/avail_bracket/extension-sweep.toml --queue --workers 3 --high-mem --max-hours 2
```

After completion, set `EXT_ID` to the extension run ID.

```bash
burst collect "$EXT_ID" --outputs
"$PY" -m experiments.avail_bracket.plan with-extension
"$PY" -m tools.planner merge-runs "$R/with-extension" "$R/stage1" \
  "$HOME/logs/burst/$EXT_ID"/tasks/*/out/runs --plan "$P/with-extension" --allow-partial
"$PY" -m analysis availability "$R/with-extension" \
  --plan "$P/stage1" --plan "$P/1-ext" \
  --fleet-class "$P/with-extension/fleet-class.json" \
  --frozen "$R/report/availability.json" --out "$R/report-extended"
```
