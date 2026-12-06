#!/usr/bin/env bash
# Burst task: build spotlab-run and check PP1 byte-identity against tools/goldens/pp1_reference.json.
# Usage: burst run -- bash tools/burst/pp1ref_check.sh
set -euo pipefail
export HUB_JOB=1 SPOTLAB_MAIN="$PWD" SPOTLAB_TARGET_DIR="$CARGO_TARGET_DIR" PATH="$CARGO_HOME/bin:$PATH"
if [[ ! -d third_party/aisim ]]; then mkdir -p third_party; ln -s -- "$BURST_ENV/aisim" third_party/aisim; fi
bash tools/cargo_shared.sh build --profile sim -p spotlab > "$BURST_OUT/build.log" 2>&1
"$BURST_ENV/venv/bin/python" tools/goldens/pp1_reference.py check tools/goldens/pp1_reference.json 2>&1 | tee "$BURST_OUT/check.log"
