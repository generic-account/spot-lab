#!/usr/bin/env bash
# One burst run for the big-model PP ladder (docs/design/pp-big-models.md):
#   burst run --wait --max-hours H -- bash experiments/pp_big/burst_big.sh
# 1. Plans every lone/sat spec with task.sh (which builds the binary) and runs the plans concurrently
#    (failure-free, one replica each; one runs dir per plan). Saturated runs write the per-pass
#    tables (`planner run --passes`; schemas §6.7.9) for the pass replay.
# 2. Every planned key must have an ok run and nothing else may have run
#    (analysis.pp_ladder.check_planned_keys); each run job's own exit status counts.
# 3. Lone checks (python -m analysis.pp_ladder big --lone). The saturated checks need AISim's Python
#    model (experiments/pp_ladder/aisim_price_passes.py), which the burst env lacks: price and check
#    after collecting (docs/design/pp-big-models.md §7).
# Outputs under $BURST_OUT: plans/<name>/, runs_<name>/, run_<name>.log, big_lone.json.
# Exits nonzero when any plan, run job, key check or lone check fails.
set -uo pipefail
cd -- "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
T="--timing-dir data/timing/specs --systems data/vendor/aisim_data_cache/systems/local-1532e7b8a25266a9-7874681bc00f --no-refstats"
python=$BURST_ENV/venv/bin/python
lone=(llama70b_bf16_lone llama405b_bf16_lone llama405b_fp8dyn_lone qwen235b_bf16_lone qwen235b_bf16_pp1_lone)
sat=(llama70b_bf16_sat llama405b_bf16_sat llama405b_fp8dyn_sat qwen235b_bf16_sat qwen235b_bf16_pp1_sat
     llama405b_bf16_seq512_sat llama405b_fp8dyn_seq512_sat qwen235b_bf16_seq512_sat)
fail=0
mkdir -p "$BURST_OUT/plans"
for n in "${lone[@]}" "${sat[@]}"; do
    if ! bash tools/burst/task.sh plan "experiments/pp_big/$n.toml" --stage main $T; then
        echo "FAIL plan $n"; fail=1
    fi
    rm -rf "$BURST_OUT/plans/$n"; mv "$BURST_OUT/plan" "$BURST_OUT/plans/$n" 2>/dev/null || { echo "FAIL plan $n: no plan dir"; fail=1; }
done
declare -A pid
for n in "${lone[@]}" "${sat[@]}"; do
    extra=(); [[ " ${sat[*]} " == *" $n "* ]] && extra=(--passes)
    ( s=$(date +%s)
      "$python" -m tools.planner run "$BURST_OUT/plans/$n" --root "$PWD" --data-root "$PWD" \
          --workers 1 --outputs full "${extra[@]}" --runs "$BURST_OUT/runs_$n" > "$BURST_OUT/run_$n.log" 2>&1
      rc=$?
      echo "run $n exit $rc wall $(( $(date +%s) - s )) s"
      exit $rc ) &
    pid[$n]=$!
done
for n in "${lone[@]}" "${sat[@]}"; do
    if ! wait "${pid[$n]}"; then
        echo "FAIL run job $n (nonzero exit)"; fail=1
    fi
done
# Every planned key must be an ok run, and nothing else may have run.
for n in "${lone[@]}" "${sat[@]}"; do
    if ! "$python" -c "
import json, sys
from analysis.pp_ladder import check_planned_keys
k = check_planned_keys(sys.argv[1], sys.argv[2])
print(json.dumps({x: k[x] for x in ('planned', 'ok', 'missing', 'unexpected')}))
sys.exit(0 if k['pass'] else 1)" "$BURST_OUT/runs_$n" "$BURST_OUT/plans/$n"; then
        echo "FAIL runs $n: planned keys without an ok run, or unexpected runs"; fail=1
    else
        echo "ok runs $n"
    fi
done
lone_dirs=(); for n in "${lone[@]}"; do lone_dirs+=("$BURST_OUT/runs_$n"); done
"$python" -m analysis.pp_ladder big --lone "${lone_dirs[@]}" --tables experiments/pp_big/tables.json \
    > "$BURST_OUT/big_lone.json" 2> "$BURST_OUT/big_lone.err"
rc=$?
echo "pp_ladder big --lone exit $rc"
((rc == 0)) || fail=1
echo "big done fail=$fail"
exit $fail
