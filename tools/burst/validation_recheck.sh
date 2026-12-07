#!/usr/bin/env bash
# Burst task: re-run the recorded timing-validation cases on this checkout.
#
#   burst run -- bash tools/burst/validation_recheck.sh [il|aisim|all]     (default all)
#
# Inputs: dataset `spotlab-validation`, staged by tools/burst/validation_recheck_stage.py
# (cases.tsv, PREFIXES, data/...). burst.toml [run].data must list it for this run.
#   il     builds spotlab-run and runs the IL side of every case -> $BURST_OUT/il.tar.gz
#   aisim  builds an AISim wheel from $BURST_ENV/aisim (pinned commit + patches A1, A4) and runs
#          AISim's native replay of every case -> $BURST_OUT/aisim.tar.gz. A failure here is
#          recorded in $BURST_OUT/aisim-setup.log and does not fail the task.
# Joins and comparisons against the recorded numbers happen on the orchestrator
# (tools/burst/validation_recheck_join.py). $BURST_OUT/status.tsv: side, case, exit code.
set -euo pipefail
: "${BURST_ENV:?}" "${BURST_OUT:?}" "${BURST_DATA:?}" "${CARGO_HOME:?}" "${CARGO_TARGET_DIR:?}"
what=${1:-all}
repo=$PWD
src=$BURST_DATA/spotlab-validation
work=${VALIDATION_WORK:-/tmp/validation-recheck}
njobs=${VALIDATION_JOBS:-6}
cases=${VALIDATION_CASES:-$src/cases.tsv}   # a subset file, for smoke tests
il_kind=${VALIDATION_IL_KIND:-}             # ff | session: run only that kind on the IL side
# Session-form configs carry t_end_s = t_sess_max_s = max_tail_s = 1e9. Since run outputs v1 the
# observer closes one series row per 10 s interval up to sim_end (~1e9 s here): >50 GB, SIGKILL.
# A finite window far past every recorded completion (max 21,283 s) leaves request timing
# unchanged (checked locally on l8-nim-h100-bf16-c1: identical requests.jsonl). 0 = keep 1e9.
finite_window=${VALIDATION_FINITE_WINDOW:-1000000.0}
export HUB_JOB=1 SPOTLAB_MAIN="$repo" SPOTLAB_TARGET_DIR="$CARGO_TARGET_DIR" PATH="$CARGO_HOME/bin:$PATH"
mkdir -p "$BURST_OUT"
[[ -f "$src/cases.tsv" ]] || { echo "error: dataset spotlab-validation missing at $src" >&2; exit 1; }

# --- a writable copy of the cases, with the staging host's paths rewritten to this worker's
rm -rf "$work"; mkdir -p "$work/data"
cp -rL "$src/data/validation" "$src/data/workloads" "$work/data/"
ln -s "$(readlink -f "$src/data/vendor")" "$work/data/vendor"
{ read -r old_stage; read -r old_repo; } < "$src/PREFIXES"
find "$work/data" -type f \( -name '*.toml' -o -name 'aisim.yaml' -o -name '*.kv.json' -o -name 'scenario.json' \) \
    -exec sed -i "s#$old_stage#$work#g; s#$old_repo#$repo#g" {} +
: > "$BURST_OUT/status.tsv"
if [[ $finite_window != 0 ]]; then
    find "$work/data/validation" -name run.toml -exec sed -i -E \
        "s/^(t_end_s|t_sess_max_s|max_tail_s) = .*/\\1 = $finite_window/" {} +
fi
# Optional: a script that edits the staged configs (run with $work as its argument), to rerun a
# corrected case without re-staging the dataset (docs/validation-recheck-dec6.md, "Refreshed").
if [[ -n "${VALIDATION_PATCH:-}" ]]; then bash "$VALIDATION_PATCH" "$work"; fi

run_il() {  # kind, case dir (relative to $work)
    local kind=$1 dir=$work/$2 rc=0
    if [[ $kind == session ]]; then
        "$repo/bin/spotlab-run" "$dir/run.toml" "$dir/il" > "$dir/il.stderr.log" 2>&1 || rc=$?
    else
        "$repo/bin/spotlab-run" --mode ff "$dir/il.toml" "$dir/il" > "$dir/il.stderr.log" 2>&1 || rc=$?
    fi
    printf 'il\t%s\t%s\n' "$2" "$rc" >> "$BURST_OUT/status.tsv"
}

run_aisim() {  # kind, case dir
    local dir=$work/$2 rc=0 telemetry=()
    if [[ -f "$dir/params.json" ]] && grep -q '"speculation"' "$dir/params.json"; then
        telemetry=(--capture-telemetry)
    fi
    "$aisim" predict -c "$dir/aisim.yaml" --stack engine --capture-per-request "${telemetry[@]}" \
        --output-dir "$dir/aisim" --overwrite --format json > /dev/null 2> "$dir/aisim.stderr.log" || rc=$?
    printf 'aisim\t%s\t%s\n' "$2" "$rc" >> "$BURST_OUT/status.tsv"
}

pool() {  # function name [kind]: one job per cases line (of that kind), $njobs at a time
    local fn=$1 only=${2:-} kind path
    while IFS=$'\t' read -r kind path; do
        [[ -z $only || $kind == "$only" ]] || continue
        while (($(jobs -rp | wc -l) >= njobs)); do wait -n || true; done
        "$fn" "$kind" "$path" &
    done < "$cases"
    wait
}

pack() {  # side: the side's outputs of every case
    (cd "$work" && find data/validation \( -type d -name "$1" -o -name "$1.stderr.log" \) -print0 |
        tar -czf "$BURST_OUT/$1.tar.gz" --exclude 'execution-events.jsonl' --null -T -)
}

if [[ $what == il || $what == all ]]; then
    if [[ -z "${VALIDATION_SKIP_BUILD:-}" ]]; then   # smoke tests bring their own bin/
        if [[ ! -d third_party/aisim ]]; then mkdir -p third_party; ln -s -- "$BURST_ENV/aisim" third_party/aisim; fi
        bash tools/cargo_shared.sh build --profile sim -p spotlab > "$BURST_OUT/build.log" 2>&1
    fi
    sha256sum bin/spotlab-run | tee "$BURST_OUT/spotlab-run.sha256"
    cp tools/burst/COMMIT "$BURST_OUT/COMMIT"
    pool run_il "$il_kind"
    pack il
    echo "IL side: $(grep -c $'^il\t.*\t0$' "$BURST_OUT/status.tsv") cases ok (kind filter: ${il_kind:-none})"
fi

# The AISim Python wheel, built from the patched checkout of the cached environment (a copy:
# the cached environment stays untouched). Run under `bash -euo pipefail` (errexit is off
# inside an `if` condition).
build_aisim='
venv=/tmp/validation-aisim-venv tree=/tmp/validation-aisim-src
sha256sum "$repo"/patches/aisim-A*.patch
rm -rf "$venv" "$tree"
command -v uv > /dev/null || python3 -m pip install -q --user uv
PATH=$HOME/.local/bin:$PATH
uv venv --python 3.12 "$venv"   # python3 -m venv fails on Colab (no ensurepip)
uv pip install --python "$venv/bin/python" maturin pip
cp -a "$(readlink -f "$BURST_ENV/aisim")" "$tree"
grep -c "SpotLab A4" "$tree/crates/core/src/perfmodel/engine/mla_a4.rs"
cd "$tree/python/aisim"
CARGO_TARGET_DIR=/tmp/validation-aisim-target CARGO_PROFILE_RELEASE_LTO=false \
    CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 "$venv/bin/maturin" build --release --out /tmp/validation-aisim-wheel
"$venv/bin/pip" install -q -c "$repo/tools/env-setup/requirements-aisim.txt" /tmp/validation-aisim-wheel/aisim-*.whl
"$venv/bin/aisim" --version
sha256sum /tmp/validation-aisim-wheel/aisim-*.whl
'

if [[ $what == aisim || $what == all ]]; then
    export AISIM_DATA_CACHE=$work/data/vendor/aisim_data_cache AISIM_DATA_OFFLINE=1
    export AISIM_OP_LATENCY_LOCAL=$AISIM_DATA_CACHE/ai-dynamo__aisim-data/c231f32bf3510fcd1addfe613d14619a79a4c24e
    unset AICONFIGURATOR_SYSTEMS_PATH
    aisim=/tmp/validation-aisim-venv/bin/aisim
    if repo=$repo bash -euo pipefail -c "$build_aisim" > "$BURST_OUT/aisim-setup.log" 2>&1; then
        tail -2 "$BURST_OUT/aisim-setup.log"
        pool run_aisim
        pack aisim
        echo "AISim side: $(grep -c $'^aisim\t.*\t0$' "$BURST_OUT/status.tsv") of $(wc -l < "$cases") cases ok"
    else
        echo "AISim wheel build failed (see aisim-setup.log); AISim side skipped" | tee "$BURST_OUT/aisim-failed"
        tail -40 "$BURST_OUT/aisim-setup.log"
    fi
fi
