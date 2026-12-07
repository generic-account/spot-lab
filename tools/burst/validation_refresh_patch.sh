#!/usr/bin/env bash
# VALIDATION_PATCH for tools/burst/validation_recheck.sh: corrects the two stale DSV4 cases in the
# staged copy (docs/validation-recheck-dec6.md, "Refreshed cases"). Argument: the work root.
#   d3-1rep-t600-x3-retain0: the IL model is the retain-0 state spec, matching AISim's
#     state_cache.retention_interval = 0 (it pointed at the repo TOML, which retains by default).
#   x1-agentx4-1rep, x1-agentx4-1rep-p13: kv_blocks = 28418, AISim's pool; 6914 was a workaround
#     for the fixed kv_storage_bytes capacity bug and now gives IL a quarter of AISim's KV.
set -euo pipefail
work=${1:?work root}
tup=$work/data/validation/ff-dsv4-flash-fp8-h100-vllm-tp8
spec=$tup/spec/deepseek-v4-flash-fp8.state-retain0.toml
[[ -f $spec ]] || { echo "missing $spec" >&2; exit 1; }
sed -i -E "s#^model = .*#model = \"$spec\"#" "$tup/d3-1rep-t600-x3-retain0/il.toml"
grep -q "^model = \"$spec\"" "$tup/d3-1rep-t600-x3-retain0/il.toml"
for c in x1-agentx4-1rep x1-agentx4-1rep-p13; do
    sed -i -E 's/^kv_blocks = 6914$/kv_blocks = 28418/' "$tup/$c/run.toml"
    grep -q '^kv_blocks = 28418$' "$tup/$c/run.toml"
done
echo "validation_refresh_patch: d3-retain0 model -> state-retain0; x1, x1-p13 kv_blocks -> 28418"
