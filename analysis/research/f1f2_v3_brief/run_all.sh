#!/usr/bin/env bash
# Re-run the whole F1/F2 v3 research pass. Light: reads summary.json / instances.jsonl only (~1-2 min).
#   bash run_all.sh                      # phase-1 ff + partial phase-2 dir
#   RUNS=data/runs/f1f2-v3/runs FF=data/runs/f1f2-v3/ff bash run_all.sh   # full phase-2 once merged
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO=${SPOTLAB_REPO:-/home/agent/workspace/spot-lab-f1f2}
PY=${PY:-/home/agent/workspace/spot-lab/.venvs/tools/bin/python}
FF=${FF:-data/runs/f1f2-v3/ff}
RUNS=${RUNS:-data/runs/f1f2-v3/partial}
PLAN=${PLAN:-burst_plans/f1f2-v3/plan}
cd "$REPO"
$PY "$HERE/phase1_deep.py" --ff "$FF" --plan "$PLAN"
$PY "$HERE/frontiers.py" --ff "$FF" --plan "$PLAN"
if [ -n "${SEPARATE_FF:-}" ] || [ "$RUNS" != "data/runs/f1f2-v3/partial" ]; then
  $PY "$HERE/phase2.py" --runs "$RUNS" --ff "$FF" --plan "$PLAN"
else
  $PY "$HERE/phase2.py" --runs "$RUNS" --plan "$PLAN"
fi
# official pipeline (writes its own report + figures)
$PY -m analysis report "$RUNS" --plan "$PLAN" --q-min 0.95 --out "$HERE/official/report_$(basename "$RUNS")" --resamples 200
