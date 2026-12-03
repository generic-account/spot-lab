#!/usr/bin/env bash
# Copy the data/ paths listed in manifests into an empty staging dir, keeping their relative
# paths, for `burst data put spotlab-inputs STAGING_DIR` (docs/burst.md).
#
#   tools/burst/stage_inputs.sh DATA_DIR STAGING_DIR [MANIFEST ...]
#
# MANIFEST defaults to tools/burst/inputs.txt; add tools/burst/inputs-tests.txt for test-py.
# Symlinks are dereferenced (timing/specs/<sha>.bin are aliases), so the dataset holds plain
# files under the names the planner writes into run configs. Refuses if any path is missing.
set -euo pipefail

if (($# < 2)); then
    sed -n '2,9p' "$0" >&2
    exit 2
fi
data_dir=$1
stage_dir=$2
shift 2
manifests=("$@")
if ((${#manifests[@]} == 0)); then
    manifests=("$(dirname -- "${BASH_SOURCE[0]}")/inputs.txt")
fi

inputs=()
missing=0
for manifest in "${manifests[@]}"; do
    while read -r input _; do
        [[ -z "$input" || "$input" == \#* ]] && continue
        if [[ "$input" == /* || "$input" == *..* ]]; then
            echo "error: $manifest: not a relative data/ path: $input" >&2
            exit 1
        fi
        inputs+=("$input")
        if [[ ! -e "$data_dir/$input" ]]; then
            echo "missing input: $data_dir/$input" >&2
            missing=1
        fi
    done < "$manifest"
done
((missing == 0)) || exit 1

mkdir -p -- "$stage_dir"
if [[ -n "$(find "$stage_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "error: staging directory is not empty: $stage_dir" >&2
    exit 1
fi
for input in "${inputs[@]}"; do
    mkdir -p -- "$stage_dir/$(dirname -- "$input")"
    cp -RL -- "$data_dir/$input" "$stage_dir/$input"
done
du -sh -- "$stage_dir"
