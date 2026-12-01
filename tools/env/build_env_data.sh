#!/usr/bin/env bash
# Regenerate data/env/ (pool-event files, fits, predictive check) from data/raw/.
# Usage: tools/env/build_env_data.sh <project_root> [python]
set -euo pipefail
ROOT=${1:?project root (contains data/raw)}
PY=${2:-$ROOT/.venvs/tools/bin/python}
HERE=$(cd "$(dirname "$0")/../.." && pwd)
RAW=$ROOT/data/raw
OUT=$ROOT/data/env
mkdir -p "$OUT"
cd "$HERE"
ZONES="us-east-1f us-east-2a us-west-2c"

if [[ "${SKIP_EVENTS:-0}" != 1 ]]; then
  for z in $ZONES; do
    for s in R1 R2; do
      for b in indep cluster; do
        "$PY" tools/adapters/eviction.py skypilot "$RAW/skypilot/${z}_v100_1.json" --zone "$z" \
          --semantics "$s" --binning "$b" --out "$OUT/skypilot_${z}_${s}_${b}.jsonl"
      done
    done
  done
  "$PY" tools/adapters/eviction.py spotserve "$RAW/spotserve/g4dn.csv" --out "$OUT/spotserve_g4dn_cap.jsonl"
fi

TR=()
for z in $ZONES; do
  "$PY" tools/env/fit_regime.py --trace "skypilot:$z=$RAW/skypilot/${z}_v100_1.json" --out "$OUT/fit_${z}.json"
  TR+=(--trace "skypilot:$z=$RAW/skypilot/${z}_v100_1.json")
done
"$PY" tools/env/fit_regime.py "${TR[@]}" --out "$OUT/fit_pooled.json"
"$PY" tools/env/predictive_check.py "${TR[@]}" --out "$OUT/predictive_check_loao.json"
INS=()
for z in $ZONES; do INS+=(--insample-fit "$OUT/fit_${z}.json"); done
"$PY" tools/env/predictive_check.py "${TR[@]}" "${INS[@]}" --out "$OUT/predictive_check_insample.json"
