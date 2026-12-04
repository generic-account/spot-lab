#!/usr/bin/env bash
set -euo pipefail
block=$1
shard=$2
workers=$3
py="${SPOTLAB_PYTHON:-$BURST_ENV/venv/bin/python}"
# task.sh run sets up the dataset, builds the binary, and relocates plan paths.
bash tools/burst/task.sh run "burst_plans/avail-bracket/$block" \
    --shard "$shard" --workers "$workers" --mem-cap-mb 40000 --outputs standard --ignore-budget
if [[ "$block" == 0 ]]; then
    "$py" -m experiments.avail_bracket.check_smoke "$BURST_OUT/runs" \
        "burst_plans/avail-bracket/0" | tee "$BURST_OUT/smoke-check.txt"
fi
