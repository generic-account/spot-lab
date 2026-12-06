#!/usr/bin/env bash
# Detection-delay check (arch §8.9) on a burst worker:
#   bash tools/burst/stamp.sh --allow-dirty && \
#   burst run --queue --wait --max-hours 1 --label detect -- bash tools/recovery_reference/detect_burst.sh
# Builds spotlab-run, then
#   1. the PP1 byte-identity guard (tools/goldens/pp1_reference.py check);
#   2. zero identity: the zero-lead scenarios with an explicit `[policy] detect_s = 0.0` give the
#      same output files as without the key;
#   3. the recovery reference (tools.recovery_reference.compare) for d in {0, 5, 60}.
# Writes $BURST_OUT/{pp1.log,zero.log,rg.log,rg.json,metrics.json}.
set -uo pipefail
export HUB_JOB=1 SPOTLAB_MAIN="$PWD" SPOTLAB_TARGET_DIR="$CARGO_TARGET_DIR" PATH="$CARGO_HOME/bin:$PATH"
[ -e third_party/aisim ] || { mkdir -p third_party && ln -s "$BURST_ENV/aisim" third_party/aisim; }
PY="$BURST_ENV/venv/bin/python"
OUT="${BURST_OUT:?}"
mkdir -p "$OUT"
start=$(date +%s)
bash tools/cargo_shared.sh build --profile sim -p spotlab > "$OUT/build.log" 2>&1 || { tail -50 "$OUT/build.log"; exit 1; }
sha256sum bin/spotlab-run | tee "$OUT/spotlab-run.sha256"

"$PY" tools/goldens/pp1_reference.py check tools/goldens/pp1_reference.json > "$OUT/pp1.log" 2>&1
pp1_rc=$?
tail -20 "$OUT/pp1.log"

# The synthetic workload is generated, not committed.
"$PY" -m tools.recovery_reference.scenarios
Z="$OUT/zero"
mkdir -p "$Z"
zero_rc=0
for n in s3_kill0_drain s3rr_kill0_drain s8_post_window_refund; do
  "$PY" -c "from pathlib import Path; from tools.recovery_reference.compare import detect_variant, FIX; detect_variant(FIX / '$n.toml', 0.0, Path('$Z'))"
  bin/spotlab-run --outputs full "tools/recovery_reference/fixtures/$n.toml" "$Z/$n.a" > /dev/null 2>&1 || zero_rc=1
  bin/spotlab-run --outputs full "$Z/$n@d0.toml" "$Z/$n.b" > /dev/null 2>&1 || zero_rc=1
  for f in summary.json instances.jsonl instance_events.jsonl requests.parquet flows.parquet ts_role.parquet ts_fleet.parquet; do
    if [ -e "$Z/$n.a/$f" ] || [ -e "$Z/$n.b/$f" ]; then
      cmp -s "$Z/$n.a/$f" "$Z/$n.b/$f" && echo "same $n $f" || { echo "DIFF $n $f"; zero_rc=1; }
    fi
  done
done 2>&1 | tee "$OUT/zero.log"
grep -q '^DIFF' "$OUT/zero.log" && zero_rc=1

"$PY" -m tools.recovery_reference.compare --out "$OUT/rg" --detect-s 0 5 60 --json "$OUT/rg.json" > "$OUT/rg.log" 2>&1
rg_rc=$?
grep -E '^== |MISMATCH|request fates' "$OUT/rg.log"
# keep the artifact small: drop the run directories
rm -rf "$OUT/rg" "$Z"/*.a "$Z"/*.b
printf '{"task":"detect","pp1_rc":%s,"zero_rc":%s,"rg_rc":%s,"wall_s":%s}\n' \
  "$pp1_rc" "$zero_rc" "$rg_rc" "$(( $(date +%s) - start ))" > "$OUT/metrics.json"
exit 0
