#!/usr/bin/env bash
# One burst run for the big-model PP ladder (docs/design/pp-big-models.md):
#   burst run --wait --max-hours H -- bash experiments/pp_big/burst_big.sh
# 1. Plans every lone/sat spec with task.sh (which builds the binary) and runs the plans concurrently
#    (failure-free, one replica each; one runs dir per plan).
# 2. Requires every planned run to finish ok (a missing or failed shape fails this script).
# 3. Reruns each saturated PP run with SPOTLAB_PP_TRACE and compacts the trace into its run dir
#    (python -m analysis.pp_trace trace; the rerun's requests must equal the run's).
# 4. Lone checks (python -m analysis.pp_ladder big --lone). The saturated checks need AISim's Python
#    model (experiments/pp_ladder/aisim_price_passes.py), which the burst env lacks: price and check
#    after collecting (docs/design/pp-big-models.md §7).
# Outputs under $BURST_OUT: plans/<name>/, runs_<name>/, run_<name>.log, trace_<name>.log, big_lone.json.
# Exits nonzero when any plan, run, trace or lone check fails.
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
for n in "${lone[@]}" "${sat[@]}"; do
    ( s=$(date +%s); "$python" -m tools.planner run "$BURST_OUT/plans/$n" --root "$PWD" --data-root "$PWD" \
        --workers 1 --outputs full --runs "$BURST_OUT/runs_$n" > "$BURST_OUT/run_$n.log" 2>&1
      echo "run $n exit $? wall $(( $(date +%s) - s )) s" ) &
done
wait
# Every planned run must be an ok run.
for n in "${lone[@]}" "${sat[@]}"; do
    want=$(ls "$BURST_OUT/plans/$n/runs" 2>/dev/null | grep -c '\.toml$')
    got=$("$python" -c "
import sys
from analysis import outputs as O
rt = O.runs_table(sys.argv[1])
print(int((rt['status'].astype(str) == 'ok').sum()))" "$BURST_OUT/runs_$n" 2>/dev/null || echo 0)
    if [[ "$want" -eq 0 || "$want" != "$got" ]]; then
        echo "FAIL runs $n: $got ok of $want planned"; fail=1
    else
        echo "ok runs $n: $got"
    fi
done
# Traced reruns of the saturated PP runs (PP1 runs are skipped: no pipeline).
for n in "${sat[@]}"; do
    dirs=("$BURST_OUT/runs_$n"/*/)
    if ! "$python" -m analysis.pp_trace trace --bin bin/spotlab-run --cwd "$PWD" "${dirs[@]%/}" \
        > "$BURST_OUT/trace_$n.log" 2>&1; then
        echo "FAIL trace $n"; tail -5 "$BURST_OUT/trace_$n.log"; fail=1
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
