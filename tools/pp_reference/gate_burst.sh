#!/usr/bin/env bash
# PP stage-event gate (pp.md §8 item 3) on a burst worker:
#   bash tools/burst/stamp.sh --allow-dirty && \
#   burst run --queue --wait --max-hours 1.5 --label ppgate -- bash tools/pp_reference/gate_burst.sh
# Builds spotlab-run, runs the deterministic fixtures and every §8.3 workload case
# (scale 1, seeds 0..2) through tools.pp_reference.gate_run in both runners (pp.md §3.3 A8)
# x both stage-timing modes, writes $BURST_OUT/<sync_v1|async_v2>/<per_stage|equal>/gate_seed<k>/.
set -uo pipefail
export HUB_JOB=1 SPOTLAB_MAIN="$PWD" SPOTLAB_TARGET_DIR="$CARGO_TARGET_DIR" PATH="$CARGO_HOME/bin:$PATH"
[ -e third_party/aisim ] || { mkdir -p third_party && ln -s "$BURST_ENV/aisim" third_party/aisim; }
PY="$BURST_ENV/venv/bin/python"
OUT="${BURST_OUT:?}"
mkdir -p "$OUT"
start=$(date +%s)
bash tools/cargo_shared.sh build --profile sim -p spotlab > "$OUT/build.log" 2>&1 || { tail -50 "$OUT/build.log"; exit 1; }
sha256sum bin/spotlab-run > "$OUT/spotlab-run.sha256"
"$PY" -m pytest -q tools/tests/test_pp_reference.py > "$OUT/pytest.log" 2>&1; py_rc=$?
rc=0
# both runners (pp.md §3.3 A8) x both stage-timing modes (pp.md §3.2)
for runner in sync_v1 async_v2; do
  for mode in per_stage equal; do
    for seed in 0 1 2; do
      args=(--out "$OUT/$runner/$mode/gate_seed$seed" --seed "$seed" --scale 1
            --stage-timing "$mode" --runner "$runner")
      [ "$seed" = 0 ] || args+=(--workloads-only)
      "$PY" -m tools.pp_reference.gate_run "${args[@]}" 2>&1 | tee "$OUT/${runner}_${mode}_gate_seed$seed.log"
      [ "${PIPESTATUS[0]}" = 0 ] || rc=1
    done
  done
done
# keep traces small: drop the Rust run directories (summary artifacts), keep both traces
find "$OUT" -type d -name rust_out -prune -exec rm -rf {} +
printf '{"task":"ppgate","pytest_rc":%s,"gate_rc":%s,"wall_s":%s}\n' "$py_rc" "$rc" "$(( $(date +%s) - start ))" > "$OUT/metrics.json"
exit 0
