#!/usr/bin/env bash
# One-burst-run driver for validation ladder steps 1b-5 (docs/design/pp-exp1.md §7, pp.md §6.5):
#   burst run --wait --max-hours H -- bash experiments/pp_ladder/burst_ladder.sh [SPEC_NAME ...]
# With spec names (e.g. l5_llama70b_pp6_shrink) only those are planned and run.
# Plans the five specs with task.sh (which builds the binary), runs step 1b's two direct
# spotlab-run invocations, then runs the five plans concurrently. Outputs under $BURST_OUT:
# plans/<name>/, runs_<name>/, step1/{legacy,pp1}/.
set -uo pipefail
cd -- "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
T="--timing-dir data/timing/specs --systems data/vendor/aisim_data_cache/systems/local-1532e7b8a25266a9-7874681bc00f --no-refstats"
python=$BURST_ENV/venv/bin/python
names=(l2_llama8b_lone l2_llama8b_sat l3_llama70b_pp5_lone l3_llama70b_pp5_sat l4_llama70b_pp5_kill
       l5_llama70b_pp6_shrink)
(( $# )) && names=("$@")
mkdir -p "$BURST_OUT/plans"
for n in "${names[@]}"; do
    bash tools/burst/task.sh plan "experiments/pp_ladder/$n.toml" --stage main $T || echo "PLAN FAILED $n"
    rm -rf "$BURST_OUT/plans/$n"; mv "$BURST_OUT/plan" "$BURST_OUT/plans/$n"
    if [[ $n == l2_llama8b_lone ]]; then
        # Step 1b: the TP1 (legacy) run.toml as planned, and with multi_instance = "pp" + vllm_restart.
        export SPOTLAB_COMMIT; read -r SPOTLAB_COMMIT < tools/burst/COMMIT
        export SPOTLAB_GIT_SHA=$SPOTLAB_COMMIT SPOTLAB_DATA_ROOT=$PWD
        mkdir -p "$BURST_OUT/step1"
        legacy=""
        for f in "$BURST_OUT/plans/$n"/runs/*.toml; do
            grep -q '^policy = "drain"' "$f" && ! grep -q '^pp = 2' "$f" && legacy=$f
        done
        echo "step1 legacy toml: $legacy"
        cp "$legacy" "$BURST_OUT/step1/legacy.toml"
        sed -e 's/^policy = "drain"/policy = "vllm_restart"/' -e '0,/^standby = 0/s//standby = 0\nmulti_instance = "pp"/' \
            "$legacy" > "$BURST_OUT/step1/pp1.toml"
        for v in legacy pp1; do
            bin/spotlab-run --outputs full "$BURST_OUT/step1/$v.toml" "$BURST_OUT/step1/$v" \
                > "$BURST_OUT/step1/$v.stdout" 2> "$BURST_OUT/step1/$v.stderr"
            echo "step1 $v exit $?"
        done
    fi
done
pids=()
for n in "${names[@]}"; do
    ( s=$(date +%s); "$python" -m tools.planner run "$BURST_OUT/plans/$n" --root "$PWD" --data-root "$PWD" \
        --workers 2 --outputs full --runs "$BURST_OUT/runs_$n" > "$BURST_OUT/run_$n.log" 2>&1
      echo "run $n exit $? wall $(( $(date +%s) - s )) s" ) &
    pids+=($!)
done
wait
if [[ -d $BURST_OUT/runs_l5_llama70b_pp6_shrink ]]; then
    "$python" -m analysis.pp_ladder step5 --runs "$BURST_OUT/runs_l5_llama70b_pp6_shrink" \
        --tb experiments/pp_ladder/tb_llama70b_l40s_tp1.json > "$BURST_OUT/step5.json"
    echo "step5 exit $?"
fi
echo ladder done
