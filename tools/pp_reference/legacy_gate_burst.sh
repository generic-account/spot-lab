#!/usr/bin/env bash
# Legacy (P = 1) serving gate on a burst worker:
#   bash tools/burst/stamp.sh --allow-dirty && \
#   burst run --queue --wait --max-hours 1.5 --label legacy-gate -- bash tools/pp_reference/legacy_gate_burst.sh
# Builds spotlab-run from this checkout, then runs tools.pp_reference.legacy_gate (fixtures,
# workloads.py cases at seeds 0..2, Mooncake Stage 1 slices) into $BURST_OUT/gate_seed<k>/.
set -uo pipefail
export HUB_JOB=1 SPOTLAB_MAIN="$PWD" SPOTLAB_TARGET_DIR="$CARGO_TARGET_DIR" PATH="$CARGO_HOME/bin:$PATH"
[ -e third_party/aisim ] || { mkdir -p third_party && ln -s "$BURST_ENV/aisim" third_party/aisim; }
[ -e data ] || ln -s "${BURST_DATA:?}/spotlab-inputs" data
PY="$BURST_ENV/venv/bin/python"
OUT="${BURST_OUT:?}"
mkdir -p "$OUT"
start=$(date +%s)
bash tools/cargo_shared.sh build --profile sim -p spotlab > "$OUT/build.log" 2>&1 || { tail -50 "$OUT/build.log"; exit 1; }
sha256sum bin/spotlab-run > "$OUT/spotlab-run.sha256"
"$PY" -m pytest -q tools/tests/test_pp_reference.py tools/tests/test_legacy_gate.py > "$OUT/pytest.log" 2>&1; py_rc=$?
MC=data/workloads/mooncake-conversation.c131072.jsonl
rc=0
for seed in 0 1 2; do
  args=(--out "$OUT/gate_seed$seed" --seed "$seed" --bin bin/spotlab-run)
  if [ "$seed" = 0 ]; then args+=(--mooncake "$MC"); else
    args+=(--mooncake "" --cases staggered,bursty,mixed_chunks,sparse,saturated,link_bound,closed_loop,long_prompt); fi
  "$PY" -m tools.pp_reference.legacy_gate "${args[@]}" 2>&1 | tee "$OUT/gate_seed$seed.log"
  [ "${PIPESTATUS[0]}" = 0 ] || rc=1
done
# keep outputs small: drop the legacy run directories and reference traces, keep paired.jsonl
find "$OUT" -type d -name legacy_out -prune -exec rm -rf {} +
find "$OUT" -name 'ref*.jsonl' -delete
printf '{"task":"legacy-gate","pytest_rc":%s,"gate_rc":%s,"wall_s":%s}\n' "$py_rc" "$rc" "$(( $(date +%s) - start ))" > "$OUT/metrics.json"
exit 0
