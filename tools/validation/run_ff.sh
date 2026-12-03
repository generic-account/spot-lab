#!/usr/bin/env bash
# Run both sides of a failure-free consistency check for one prepared run
# directory (tools/validation/ff_compare.py prepare <dir>):
#   run_ff.sh aisim <dir>   AISim native replay -> <dir>/aisim
#   run_ff.sh il <dir>      spotlab-run --mode ff -> <dir>/il
# SPOTLAB_FF_TELEMETRY=1 adds AISim telemetry (speculative acceptance per interval).
# Env: AISim's pinned dataset (tools/coverage/README.md), offline.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROOT="${SPOTLAB_ROOT:-$REPO}"
DATA_ROOT="${SPOTLAB_DATA_ROOT:-$ROOT}"
if [[ -z "${SPOTLAB_DATA_ROOT:-}" && ! -d "$ROOT/data" ]] &&
    common="$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)"; then
  DATA_ROOT="$(dirname "$common")"
fi
export AISIM_DATA_CACHE="${AISIM_DATA_CACHE:-$DATA_ROOT/data/vendor/aisim_data_cache}"
export AISIM_DATA_OFFLINE=1
export AISIM_OP_LATENCY_LOCAL="${AISIM_OP_LATENCY_LOCAL:-$AISIM_DATA_CACHE/ai-dynamo__aisim-data/c231f32bf3510fcd1addfe613d14619a79a4c24e}"
unset AICONFIGURATOR_SYSTEMS_PATH
side="$1"; dir="$(cd "$2" && pwd)"
case "$side" in
  aisim)
    /usr/bin/time -v "$ROOT/.venvs/aisim/bin/aisim" predict -c "$dir/aisim.yaml" --stack engine \
      --capture-per-request ${SPOTLAB_FF_TELEMETRY:+--capture-telemetry} --output-dir "$dir/aisim" --overwrite --format json \
      > "$dir/aisim.stdout.json" 2> "$dir/aisim.stderr.log"
    ;;
  il)
    # Binaries come from tools/cargo_shared.sh (docs/dev.md): <worktree>/bin/.
    # SPOTLAB_FF_STEP_LOG=<path> (optional) logs every priced step.
    /usr/bin/time -v "$REPO/bin/spotlab-run" --mode ff "$dir/il.toml" "$dir/il" 2> "$dir/il.stderr.log"
    ;;
  ilrun)
    # Session-form (closed-loop) runs: spotlab-run, mode failure_free (agentx_prepare.py).
    /usr/bin/time -v "$REPO/bin/spotlab-run" "$dir/run.toml" "$dir/il" 2> "$dir/il.stderr.log"
    side=il
    ;;
  *) echo "usage: $0 aisim|il|ilrun <dir>" >&2; exit 2 ;;
esac
grep -E "Elapsed \(wall|Maximum resident" "$dir/$side.stderr.log" || true
