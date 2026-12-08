#!/usr/bin/env bash
# Correctness and perf gates on burst workers (one part per task):
#   suite  the full test suite (task.sh test)
#   perf   P = 1 perf: callgrind Ir of spotlab-run on the named workloads (ff_q lh_q: 20-min sim, ~5-8 min;
#          ff_2h lh_2h: full size, ~30 min each under callgrind)
#   quick  suite, then perf on ff_q lh_q (~15-20 min on one worker)
#   val    AISim consistency: IL side of the 52 request-form consistency cases (join: tools/burst/gates/README.md)
set -uo pipefail
part=${1:?part}
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)
here=$repo/tools/burst/gates
cd "$repo"
# GCE images ship without a C toolchain (Colab has one); rustc needs `cc` to link.
if ! command -v cc >/dev/null; then
    (export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -y -qq build-essential) >/tmp/cc-apt.log 2>&1 ||
        { echo "could not install a C toolchain"; tail -20 /tmp/cc-apt.log; exit 1; }
fi
case $part in
suite)
    exec bash tools/burst/task.sh test
    ;;
quick)
    # Fast gate: suite + callgrind on 20-min-sim workloads (ff_q, lh_q), one task.
    out=${BURST_OUT:?}
    bash "$0" suite - ; rc=$?
    echo "suite rc=$rc"
    [ $rc -eq 0 ] || exit $rc
    BURST_OUT="$out" bash "$0" perf "ff_q lh_q"
    ;;
perf)
    wl=${2:?workload}
    out=${BURST_OUT:?}/perf
    mkdir -p "$out"
    bash tools/burst/task.sh test-py --co -q tools/tests/__no_such_test__.py > "$out/build-new.log" 2>&1 || true
    cp bin/spotlab-run "$out/spotlab-run-new" || { echo "new build failed"; tail -50 "$out/build-new.log"; exit 1; }
    command -v valgrind >/dev/null || (apt-get update -qq && apt-get install -y -qq valgrind) > "$out/apt.log" 2>&1
    valgrind --version
    for r in $wl; do sed "s#@ROOT@#$repo#g" "$here/$r.toml.in" > "$out/$r.toml"; done
    pids=()
    for r in $wl; do
        (timeout 170m valgrind --tool=callgrind --cache-sim=no --dump-instr=no \
            --callgrind-out-file="$out/cg_new_$r.out" "$out/spotlab-run-new" "$out/$r.toml" "$out/run_new_$r" \
            > "$out/cg_new_$r.log" 2>&1; echo "new $r exit=$?") &
        pids+=($!)
    done
    wait "${pids[@]}"
    for r in $wl; do
        echo "new $r $(grep -o 'Collected : [0-9]*' "$out/cg_new_$r.log") $(grep -o 'sim [0-9.]*s' "$out/cg_new_$r.log" | tail -1)"
    done | tee "$out/summary.txt"
    rm -f "$out"/*.out
    ;;
val)
    out=${BURST_OUT:?}
    bash tools/burst/task.sh test-py --co -q tools/tests/__no_such_test__.py > "$out/build-new.log" 2>&1 || true
    grep -P '^ff\t' "$BURST_DATA/spotlab-validation/cases.tsv" | grep -v /benchmarks/ > "$out/cf-cases.tsv"
    wc -l < "$out/cf-cases.tsv"
    VALIDATION_SKIP_BUILD=1 VALIDATION_CASES="$out/cf-cases.tsv" VALIDATION_JOBS=7 \
        timeout 95m bash tools/burst/validation_recheck.sh il > "$out/validation.log" 2>&1
    echo "validation exit=$?"
    if [[ ! -f "$out/il.tar.gz" ]]; then  # timed out: pack what finished
        (cd /tmp/validation-recheck && find data/validation \( -type d -name il -o -name il.stderr.log \) -print0 |
            tar -czf "$out/il.tar.gz" --exclude 'execution-events.jsonl' --null -T -)
    fi
    awk -F'\t' '{print $3}' "$out/status.tsv" | sort | uniq -c
    ;;
*) echo "unknown part $part" >&2; exit 2 ;;
esac
