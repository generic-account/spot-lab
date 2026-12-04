#!/usr/bin/env bash
# Burst task entry point (docs/burst.md):
#
#   bash tools/burst/task.sh <subcommand> [args...]
#
#   test-py [pytest args]          pytest -q tools/tests analysis/tests
#   test-rust [cargo test args]    cargo test --profile sim -p inference-lab -p spotlab-core -p spotlab
#   test                           both suites (the merge gate), with timing reports in $BURST_OUT:
#                                  cargo-timing.html, rust-tests.log, pytest-durations.txt
#   plan SPEC [planner args]       python -m tools.planner plan ... --out $BURST_OUT/plan
#   size SPEC [planner args]       python -m tools.planner size ... --out $BURST_OUT/plan --runs $BURST_OUT/runs
#   run PLAN [runner args]         python -m tools.planner run PLAN ... --runs $BURST_OUT/runs
#   merge SRC_RUNS... [--plan P]   python -m tools.planner merge-runs $BURST_OUT/runs SRC_RUNS...
#   ff CONFIG.toml                 bin/spotlab-run --mode ff CONFIG.toml $BURST_OUT/ff
#   bench [args]                   python -m tools.bench.outputs_overhead ... --out $BURST_OUT/bench
#                                  (outputs v1 overhead; binaries given by --bin-legacy/--bin-new)
#
# Every task first (re)builds spotlab-run / spotlab-refstats from this checkout's source,
# incrementally and once per checkout per worker (see build_binaries), and writes
# $BURST_OUT/metrics.json: task, exit code, wall seconds, spotlab-run sha256, runs done.
set -euo pipefail
# Colab exports MPLBACKEND=module://matplotlib_inline.backend_inline, which matplotlib rejects outside a notebook.
export MPLBACKEND=Agg

: "${BURST_ENV:?}" "${BURST_OUT:?}" "${BURST_DATA:?}" "${CARGO_HOME:?}" "${CARGO_TARGET_DIR:?}"
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd -- "$repo"
python=${SPOTLAB_PYTHON:-$BURST_ENV/venv/bin/python}
cargo=${SPOTLAB_CARGO:-$CARGO_HOME/bin/cargo}
dataset=${SPOTLAB_DATASET:-$BURST_DATA/spotlab-inputs}
# One fixed build tree per worker: the checkout's own path changes every run (sync_tree.py).
build_root=${SPOTLAB_BUILD_ROOT:-/tmp/spotlab-build}
subcommand=${1:-}
started=$(date +%s.%N)
binary_sha256=
mkdir -p -- "$BURST_OUT"

write_metrics() {
    local status=$?
    local py=$python
    [[ -x "$py" ]] || py=python3
    "$py" - "$status" "$started" "$binary_sha256" "$subcommand" <<'PY' || true
import json, os, sys, time
from pathlib import Path

status, started, sha256, subcommand = sys.argv[1:]
out = Path(os.environ["BURST_OUT"])
runs_done = None
index = out / "runs" / "index.jsonl"
if index.is_file():
    latest = {}
    for line in index.read_text().splitlines():
        try:
            entry = json.loads(line)
            latest[entry["planner_key"]] = str(entry.get("status", ""))
        except (ValueError, KeyError, TypeError):
            continue  # a line cut by preemption must not lose the metrics
    runs_done = sum(s == "ok" or s.startswith("infeasible") for s in latest.values())
elif subcommand == "ff":
    runs_done = int(status == "0")
(out / "metrics.json").write_text(json.dumps({
    "task": os.environ.get("BURST_TASK"),
    "subcommand": subcommand,
    "exit_code": int(status),
    "wall_s": round(time.time() - float(started), 3),
    "spotlab_run_sha256": sha256 or None,
    "spotlab_commit": os.environ.get("SPOTLAB_COMMIT"),
    "runs_done": runs_done,
}, indent=1) + "\n")
PY
}
trap write_metrics EXIT

usage() {
    sed -n '2,19p' "${BASH_SOURCE[0]}" >&2
    exit 2
}

case "$subcommand" in
    test | test-py | test-rust | plan | size | run | merge | ff | bench) shift ;;
    *) usage ;;
esac

# --- provenance: the commit stamped by tools/burst/stamp.sh before packaging (no .git here)
if [[ ! -f tools/burst/COMMIT ]]; then
    echo "error: tools/burst/COMMIT missing; run tools/burst/stamp.sh before burst run/sweep" >&2
    exit 1
fi
read -r SPOTLAB_COMMIT < tools/burst/COMMIT
if [[ ! "$SPOTLAB_COMMIT" =~ ^[0-9a-f]{40}(-dirty)?$ ]]; then
    echo "error: invalid commit '$SPOTLAB_COMMIT' in tools/burst/COMMIT" >&2
    exit 1
fi
# SPOTLAB_GIT_SHA is compiled into spotlab-run (manifest commits.spotlab).
export SPOTLAB_COMMIT SPOTLAB_GIT_SHA=$SPOTLAB_COMMIT SPOTLAB_DATA_ROOT=$repo

# --- inputs: data/ -> the spotlab-inputs dataset (a subset of data/, same relative paths)
if [[ ! -d "$dataset" ]]; then
    echo "error: missing dataset $dataset (burst data put spotlab-inputs <staging dir>)" >&2
    exit 1
fi
if [[ -L data ]]; then
    [[ "$(readlink -f data)" == "$(readlink -f "$dataset")" ]] || ln -sfnT -- "$dataset" data
elif [[ -e data ]]; then
    echo "error: data/ exists in the checkout and is not a link to $dataset" >&2
    exit 1
else
    ln -sfnT -- "$dataset" data 2>/dev/null || [[ -L data ]]  # a parallel task may win the race
fi
if [[ ! -d third_party/aisim ]]; then
    mkdir -p third_party
    ln -sfnT -- "$BURST_ENV/aisim" third_party/aisim 2>/dev/null || [[ -L third_party/aisim ]]
fi

# --- build (once per checkout per worker; parallel tasks wait on the lock)
# Built with plain cargo (no sccache on workers) from a fixed mirror of the checkout, so that
# RUSTFLAGS and every embedded path are identical across runs and workers: incremental
# against the warm CARGO_TARGET_DIR, and the same source gives the same binary sha256 on
# every worker (the sha256 that sizing.json and the main plan pin).
build_binaries() {
    local src=$build_root/src
    mkdir -p -- "$build_root"
    exec 9> "$build_root.lock"
    flock 9
    if [[ -s bin/.burst-ready && -x bin/spotlab-run ]]; then
        exec 9>&-
        return
    fi
    "$python" tools/burst/sync_tree.py "$repo" "$src" \
        --exclude .git --exclude data --exclude bin --exclude third_party --exclude results \
        --exclude burst_plans --exclude .venvs --exclude target --exclude target-sim \
        --exclude target-shared --exclude .sccache --exclude node_modules
    mkdir -p -- "$src/third_party"
    ln -sfnT -- "$(readlink -f third_party/aisim)" "$src/third_party/aisim"
    ln -sfnT -- "$(readlink -f "$dataset")" "$src/data"
    printf -v CARGO_ENCODED_RUSTFLAGS '%s\x1f%s\x1f%s\x1f%s' \
        "--remap-path-prefix=$src=/spotlab" \
        "--remap-path-prefix=$(readlink -f third_party/aisim)=/aisim" \
        "--remap-path-prefix=$CARGO_HOME=/cargo" \
        "--remap-path-prefix=$CARGO_TARGET_DIR=/target"
    export CARGO_ENCODED_RUSTFLAGS
    (cd -- "$src" && "$cargo" build --locked --profile sim -p spotlab --bin spotlab-run --bin spotlab-refstats)
    mkdir -p bin
    cp -f -- "$CARGO_TARGET_DIR/sim/spotlab-run" "$CARGO_TARGET_DIR/sim/spotlab-refstats" bin/
    sha256sum bin/spotlab-run > bin/.burst-ready
    exec 9>&-
}
build_binaries
read -r binary_sha256 _ < bin/.burst-ready
echo "spotlab-run sha256: $binary_sha256 (commit $SPOTLAB_COMMIT)"

rust_tests() {
    # Same mirror and flags as the build, so tests reuse its artifacts.
    export SPOTLAB_S1_K2_KIMI_DCP2_SPEC="${SPOTLAB_S1_K2_KIMI_DCP2_SPEC:-$repo/tools/planner/cp_artifacts/kimi-k2.5.h200_sxm.tp8.dcp2.bin}"
    printf -v CARGO_ENCODED_RUSTFLAGS '%s\x1f%s\x1f%s\x1f%s' \
        "--remap-path-prefix=$build_root/src=/spotlab" \
        "--remap-path-prefix=$(readlink -f third_party/aisim)=/aisim" \
        "--remap-path-prefix=$CARGO_HOME=/cargo" \
        "--remap-path-prefix=$CARGO_TARGET_DIR=/target"
    export CARGO_ENCODED_RUSTFLAGS
    (cd -- "$build_root/src" && "$cargo" test --locked --profile sim -p inference-lab -p spotlab-core -p spotlab "$@")
}

case "$subcommand" in
    test)
        # Both suites even if the first fails; exit non-zero if either did.
        rc=0
        rust_tests --timings 2>&1 | tee "$BURST_OUT/rust-tests.log" || rc=1
        cp -f -- "$CARGO_TARGET_DIR"/cargo-timings/cargo-timing.html "$BURST_OUT/" 2>/dev/null || true
        "$python" -m pytest -q -n auto tools/tests analysis/tests --durations=40 2>&1 | tee "$BURST_OUT/pytest-durations.txt" || rc=1
        exit "$rc"
        ;;
    bench)
        "$python" -m tools.bench.outputs_overhead --out "$BURST_OUT/bench" "$@"
        ;;
    test-py)
        "$python" -m pytest -q tools/tests analysis/tests "$@"
        ;;
    test-rust)
        rust_tests "$@"
        ;;
    plan)
        "$python" -m tools.planner plan "$@" --out "$BURST_OUT/plan"
        # A main plan pins sizing.json; keep it beside the plan that is collected.
        sizing=
        while (($#)); do
            case "$1" in
                --sizing) sizing=${2:-}; shift ;;
                --sizing=*) sizing=${1#*=} ;;
            esac
            shift
        done
        if [[ -n "$sizing" && ! "$sizing" -ef "$BURST_OUT/plan/sizing.json" ]]; then
            cp -- "$sizing" "$BURST_OUT/plan/sizing.json"
        fi
        ;;
    size)
        "$python" -m tools.planner size "$@" --out "$BURST_OUT/plan" --runs "$BURST_OUT/runs"
        ;;
    run)
        # Explicit roots: always relocate into this checkout, even if the planning host's
        # paths happen to exist on this worker (a reused VM's older checkout).
        "$python" -m tools.planner run --root "$repo" --data-root "$repo" "$@" --runs "$BURST_OUT/runs"
        ;;
    merge)
        "$python" -m tools.planner merge-runs "$BURST_OUT/runs" "$@"
        ;;
    ff)
        if (($# != 1)); then
            echo "usage: $0 ff CONFIG.toml" >&2
            exit 2
        fi
        bin/spotlab-run --mode ff "$1" "$BURST_OUT/ff"
        ;;
esac
