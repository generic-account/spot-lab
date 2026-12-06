#!/usr/bin/env bash
# One burst run for the big-model PP ladder (docs/design/pp-big-models.md):
#   burst run --wait --max-hours H -- bash experiments/pp_big/burst_big.sh
# Plans the eight lone/sat specs with task.sh (which builds the binary), runs the plans
# concurrently (failure-free, one replica each; one runs dir per plan), then runs the
# closed-form checks (python -m analysis.pp_ladder big). Outputs under $BURST_OUT:
# plans/<name>/, runs_<name>/, run_<name>.log, big.json.
set -uo pipefail
cd -- "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
T="--timing-dir data/timing/specs --systems data/vendor/aisim_data_cache/systems/local-1532e7b8a25266a9-7874681bc00f --no-refstats"
python=$BURST_ENV/venv/bin/python
arms=(llama70b_bf16 llama405b_bf16 llama405b_fp8dyn qwen235b_bf16)
mkdir -p "$BURST_OUT/plans"
for a in "${arms[@]}"; do
    for k in lone sat; do
        n=${a}_$k
        bash tools/burst/task.sh plan "experiments/pp_big/$n.toml" --stage main $T || echo "PLAN FAILED $n"
        rm -rf "$BURST_OUT/plans/$n"; mv "$BURST_OUT/plan" "$BURST_OUT/plans/$n"
    done
done
for a in "${arms[@]}"; do
    for k in lone sat; do
        n=${a}_$k
        ( s=$(date +%s); "$python" -m tools.planner run "$BURST_OUT/plans/$n" --root "$PWD" --data-root "$PWD" \
            --workers 2 --outputs full --runs "$BURST_OUT/runs_$n" > "$BURST_OUT/run_$n.log" 2>&1
          echo "run $n exit $? wall $(( $(date +%s) - s )) s" ) &
    done
done
wait
lone=(); sat=()
for a in "${arms[@]}"; do lone+=("$BURST_OUT/runs_${a}_lone"); sat+=("$BURST_OUT/runs_${a}_sat"); done
"$python" -m analysis.pp_ladder big --lone "${lone[@]}" --sat "${sat[@]}" \
    --tables experiments/pp_big/tables.json > "$BURST_OUT/big.json" 2> "$BURST_OUT/big.err"
echo "pp_ladder big exit $?"
echo big done
