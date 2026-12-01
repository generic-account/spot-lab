#!/usr/bin/env bash
# Run both sides of a failure-free consistency check for one prepared run
# directory (tools/validation/ff_compare.py prepare <dir>):
#   run_ff.sh aisim <dir>   AISim native replay -> <dir>/aisim
#   run_ff.sh il <dir>      spotlab-ff           -> <dir>/il
# Env: AISim's pinned dataset (tools/coverage/README.md), offline.
set -euo pipefail
ROOT="${SPOTLAB_ROOT:-/home/generic-account/Documents/networks_project}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export AISIM_DATA_CACHE="${AISIM_DATA_CACHE:-$ROOT/data/vendor/aisim_data_cache}"
export AISIM_DATA_OFFLINE=1
export AISIM_OP_LATENCY_LOCAL="${AISIM_OP_LATENCY_LOCAL:-$AISIM_DATA_CACHE/ai-dynamo__aisim-data/c231f32bf3510fcd1addfe613d14619a79a4c24e}"
unset AICONFIGURATOR_SYSTEMS_PATH
side="$1"; dir="$(cd "$2" && pwd)"
case "$side" in
  aisim)
    /usr/bin/time -v "$ROOT/.venvs/aisim/bin/aisim" predict -c "$dir/aisim.yaml" --stack engine \
      --capture-per-request --output-dir "$dir/aisim" --overwrite --format json \
      > "$dir/aisim.stdout.json" 2> "$dir/aisim.stderr.log"
    ;;
  il)
    /usr/bin/time -v "$REPO/target/sim/spotlab-ff" "$dir/il.toml" "$dir/il" 2> "$dir/il.stderr.log"
    ;;
  *) echo "usage: $0 aisim|il <dir>" >&2; exit 2 ;;
esac
grep -E "Elapsed \(wall|Maximum resident" "$dir/$side.stderr.log" || true
