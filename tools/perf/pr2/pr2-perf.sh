#!/usr/bin/env bash
# perf survey round 2 (measure only): one Colab worker.
#   burst run --wait --max-hours 2 -- bash burst_plans/pr2/pr2-perf.sh
# Phases: build -> native wall (alone) -> callgrind x5 in parallel, with the pricer-instrumented
# build, the instrumented runs and the Python planner/runner/analysis profiles beside them.
set -uo pipefail
T0=$(date +%s)
DEADLINE=$((T0 + 108 * 60))
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
here=$repo/burst_plans/pr2
out=${BURST_OUT:?}/pr2
mkdir -p "$out"
cd "$repo"
log() { echo "[$(( $(date +%s) - T0 ))s] $*" | tee -a "$out/progress.log"; }
py=$BURST_ENV/venv/bin/python
T="--timing-dir data/timing/specs --systems data/vendor/aisim_data_cache/systems/local-1532e7b8a25266a9-7874681bc00f --no-refstats"

lscpu > "$out/lscpu.txt" 2>&1; free -g > "$out/free.txt" 2>&1
log "build"
bash tools/burst/task.sh test-py --co -q tools/tests/__no_such_test__.py > "$out/build.log" 2>&1 || true
[[ -x bin/spotlab-run ]] || { log "build failed"; tail -50 "$out/build.log"; exit 1; }
cp bin/spotlab-run "$out/spotlab-run"
export SPOTLAB_COMMIT; read -r SPOTLAB_COMMIT < tools/burst/COMMIT || SPOTLAB_COMMIT=unknown
export SPOTLAB_GIT_SHA=$SPOTLAB_COMMIT SPOTLAB_DATA_ROOT=$repo
log "built $(sha256sum bin/spotlab-run | cut -c1-16) commit $SPOTLAB_COMMIT"
(apt-get update -qq && apt-get install -y -qq valgrind time) > "$out/apt.log" 2>&1
valgrind --version | tee -a "$out/progress.log"; ls -la /usr/bin/time >> "$out/progress.log" 2>&1

# --- configs
cfg=$out/cfg; mkdir -p "$cfg"
for r in ff_2h lh_2h pd_2h pp_2h; do sed "s#@ROOT@#$repo#g" "$here/pr2-$r.toml.in" > "$cfg/$r.toml"; done
sed 's/^t_end_s = 7200.0/t_end_s = 46800.0/' "$cfg/ff_2h.toml" > "$cfg/ff_13h.toml"
sed 's/^t_end_s = 7200.0/t_end_s = 46800.0/' "$cfg/lh_2h.toml" > "$cfg/lh_13h.toml"
log "plan frontier (cProfile)"
$py -m cProfile -o "$out/prof_plan_frontier.prof" -m tools.planner plan experiments/frontier_llama70b_bf16.toml \
    --out "$out/frontier-plan" --stage frontier $T > "$out/plan_frontier.log" 2>&1; log "plan frontier exit $?"
# The sweep cell: frontier long_horizon, 1.0x load, p5en.48xlarge TP2 x 4, spot 1.0.
$py - "$out/frontier-plan" "$cfg/cell_3h.toml" > "$out/cell_pick.log" 2>&1 <<'EOF'
import json, shutil, sys, tomllib
from pathlib import Path
plan = Path(sys.argv[1])
for line in (plan / "plan.jsonl").read_text().splitlines():
    r = json.loads(line)
    if r["mode"] != "long_horizon" or r["meta"]["frontier"]["value"] != 1.0:
        continue
    t = tomllib.loads((plan / r["toml"]).read_text())
    a = t["candidate"]["aggregated"]
    if (a["instance_type"], a["tp"], a["replicas"], a["spot_fraction"]) == ("p5en.48xlarge", 2, 4, 1.0):
        shutil.copy(plan / r["toml"], sys.argv[2]); print("cell", r["planner_key"]); break
EOF
cat "$out/cell_pick.log"

# --- preflight (2 simulated minutes past warm-up 0) so a config error does not cost the callgrind slot
WL="ff_2h lh_2h pd_2h pp_2h cell_3h"
ok=""
for r in $WL; do
    [[ -f $cfg/$r.toml ]] || { log "no config $r"; continue; }
    sed -e 's/^t_warm_s = .*/t_warm_s = 0.0/' -e 's/^t_end_s = .*/t_end_s = 120.0/' "$cfg/$r.toml" > "$cfg/pre_$r.toml"
    if bin/spotlab-run "$cfg/pre_$r.toml" "$out/pre_$r" > "$out/pre_$r.log" 2>&1; then ok="$ok $r"
    elif [[ $r == pp_2h ]]; then   # fallback: no replace_at for vllm_restart
        sed -i '/^replace_at = "kill"/d' "$cfg/$r.toml" "$cfg/pre_$r.toml"
        bin/spotlab-run "$cfg/pre_$r.toml" "$out/pre_$r" > "$out/pre_$r.log" 2>&1 && ok="$ok $r"
    fi
    log "preflight $r: $(tail -2 "$out/pre_$r.log" | tr '\n' ' ' | cut -c1-300)"
done
WL=$ok
log "workloads:$WL"

# --- native wall, one at a time (13 h pair together)
for r in $WL; do
    /usr/bin/time -v bin/spotlab-run "$cfg/$r.toml" "$out/run_$r" > "$out/native_$r.log" 2>&1
    log "native $r exit $? $(grep -E 'Elapsed|Maximum resident' "$out/native_$r.log" | tr -s ' ' | tr '\n' ' ')"
    cp "$out/run_$r/timing.json" "$out/timing_$r.json" 2>/dev/null
done
pair=()
for r in ff_13h lh_13h; do
    ( /usr/bin/time -v bin/spotlab-run "$cfg/$r.toml" "$out/run_$r" > "$out/native_$r.log" 2>&1
      log "native $r exit $? $(grep -E 'Elapsed|Maximum resident' "$out/native_$r.log" | tr -s ' ' | tr '\n' ' ')"
      cp "$out/run_$r/timing.json" "$out/timing_$r.json" 2>/dev/null ) &
    pair+=($!)
done
wait "${pair[@]}"

# --- callgrind, all in parallel; deadline-bounded
left=$(( DEADLINE - $(date +%s) - 12 * 60 )); (( left > 5400 )) && left=5400
log "callgrind start, timeout ${left}s"
cg_pids=()
for r in $WL; do
    ( timeout "${left}s" valgrind --tool=callgrind --cache-sim=no --dump-instr=no \
        --callgrind-out-file="$out/cg_$r.out" bin/spotlab-run "$cfg/$r.toml" "$out/cgrun_$r" > "$out/cg_$r.log" 2>&1
      log "callgrind $r exit $? $(grep -o 'Collected : [0-9]*' "$out/cg_$r.log")" ) &
    cg_pids+=($!)
done

# --- beside callgrind: pricer-instrumented build + runs (counts are load-independent)
(
    src=/tmp/spotlab-build/src
    cp "$src/spotlab/src/pricer.rs" /tmp/pr2-pricer.rs.orig
    $py -I tools/perf/pricer_instr_patch.py "$src/spotlab/src/pricer.rs"
    printf -v CARGO_ENCODED_RUSTFLAGS '%s\x1f%s\x1f%s\x1f%s' \
        "--remap-path-prefix=$src=/spotlab" \
        "--remap-path-prefix=$(readlink -f third_party/aisim)=/aisim" \
        "--remap-path-prefix=$CARGO_HOME=/cargo" \
        "--remap-path-prefix=$CARGO_TARGET_DIR=/target"
    export CARGO_ENCODED_RUSTFLAGS
    (cd "$src" && "$CARGO_HOME/bin/cargo" build --locked --profile sim -j 2 -p spotlab --bin spotlab-run) > "$out/instr_build.log" 2>&1
    rc=$?
    cp "$CARGO_TARGET_DIR/sim/spotlab-run" /tmp/pr2-spotlab-run-instr
    cp /tmp/pr2-pricer.rs.orig "$src/spotlab/src/pricer.rs"
    log "instr build exit $rc"
    if (( rc == 0 )); then
        for r in $WL ff_13h lh_13h; do
            /tmp/pr2-spotlab-run-instr "$cfg/$r.toml" "$out/instrrun_$r" > /dev/null 2> "$out/instr_$r.err"
            log "instr $r: $(grep PERFINSTR "$out/instr_$r.err" | tail -1)"
            rm -rf "$out/instrrun_$r"
        done
    fi
) &
instr_pid=$!

# --- beside callgrind: Python planner / runner / analysis
(
    for s in experiments/f1f2_v3_llama70b_bf16.toml experiments/pp_llama70b_v1.toml; do
        n=$(basename "$s" .toml)
        /usr/bin/time -f "%e s %M KB" $py -m cProfile -o "$out/prof_shapes_$n.prof" -m tools.planner plan "$s" \
            --out "$out/shapes-$n" --stage shapes $T > "$out/plan_shapes_$n.log" 2>&1
        log "plan shapes $n: $(tail -1 "$out/plan_shapes_$n.log")"
    done
    /usr/bin/time -f "%e s %M KB" $py -m tools.planner plan experiments/frontier_llama70b_bf16.toml \
        --out "$out/frontier-plan2" --stage frontier $T > "$out/plan_frontier2.log" 2>&1
    log "plan frontier (no profiler): $(tail -1 "$out/plan_frontier2.log")"
    # Runner: 3 frontier runs, one worker, profiled main process.
    s=$(date +%s)
    $py -m cProfile -o "$out/prof_runner.prof" -m tools.planner run "$out/frontier-plan" --root "$repo" --data-root "$repo" \
        --runs "$out/frontier-runs" --shard 0/62 --workers 1 > "$out/runner.log" 2>&1
    log "runner exit $? wall $(( $(date +%s) - s )) s"
    for f in "$out"/frontier-runs/*/timing.json; do echo "$f $(cat "$f")"; done > "$out/runner_timings.txt"
    s=$(date +%s)
    $py -m cProfile -o "$out/prof_report.prof" -m analysis report "$out/frontier-runs" --out "$out/frontier-report" \
        --plan "$out/frontier-plan" > "$out/report.log" 2>&1
    log "analysis report exit $? wall $(( $(date +%s) - s )) s"
    s=$(date +%s)
    $py - "$out/frontier-runs" > "$out/frontier_points.log" 2>&1 <<'EOF'
import sys, time
from pathlib import Path
t = time.time()
from analysis import outputs as O
print("import", time.time() - t)
for d in sorted(p for p in Path(sys.argv[1]).iterdir() if (p / "outputs.json").exists()):
    t = time.time()
    try:
        req = O.read_table(d, "requests") if hasattr(O, "read_table") else None
    except Exception as e:  # reader names differ across versions: report, do not fail
        print(d.name, "read error", e)
    print(d.name, "read", time.time() - t, [p.name for p in d.iterdir()][:30])
EOF
    log "outputs probe done"
    for p in "$out"/prof_*.prof; do
        $py -c "import pstats,sys; s=pstats.Stats(sys.argv[1]); s.sort_stats('cumulative').print_stats(45); s.sort_stats('tottime').print_stats(25)" \
            "$p" > "${p%.prof}.txt" 2>&1
    done
    log "python profiles done"
) &
py_pid=$!

wait "${cg_pids[@]}"
log "callgrind all done"
for r in $WL; do
    [[ -f $out/cg_$r.out ]] || continue
    callgrind_annotate --inclusive=yes "$out/cg_$r.out" 2>/dev/null | head -150 > "$out/cg_${r}_incl.txt"
    callgrind_annotate "$out/cg_$r.out" 2>/dev/null | head -80 > "$out/cg_${r}_self.txt"
    callgrind_annotate --tree=caller --inclusive=yes "$out/cg_$r.out" 2>/dev/null | gzip > "$out/cg_${r}_tree.txt.gz"
    gzip -f "$out/cg_$r.out"
done
log "annotate done"
wait $instr_pid $py_pid
# keep the artifacts small: drop run dirs' bulky tables but keep summaries/timing
for d in "$out"/run_* "$out"/cgrun_* "$out"/pre_*; do
    [[ -d $d ]] || continue
    find "$d" -name '*.parquet' -size +5M -delete
done
rm -f "$out/spotlab-run"
log "done"
