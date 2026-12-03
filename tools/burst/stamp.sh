#!/usr/bin/env bash
# Write the checkout's commit to tools/burst/COMMIT. Run it right before every `burst run` /
# `burst sweep` (workers get no .git; tools/burst/task.sh exports SPOTLAB_COMMIT from this file,
# and sizing.json / manifests record it). COMMIT must stay untracked and NOT ignored: burst
# uploads tracked and untracked non-ignored files.
#
#   tools/burst/stamp.sh [--allow-dirty]
#
# Burst uploads tracked and untracked non-ignored files, so uncommitted changes or extra
# untracked files (outside burst_plans/ and tools/burst/COMMIT) would run under HEAD's id:
# refused unless --allow-dirty, which stamps "<sha>-dirty" (such a stamp never matches a clean
# one, so sizing.json made from it cannot be reused by a clean run).
set -euo pipefail

allow_dirty=0
if [[ $# -eq 1 && "$1" == --allow-dirty ]]; then
    allow_dirty=1
elif [[ $# -gt 0 ]]; then
    echo "usage: $0 [--allow-dirty]" >&2
    exit 2
fi

cd -- "$(git -C "$(dirname -- "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
commit=$(git rev-parse --verify HEAD)
dirty=0
if ! git diff --quiet HEAD -- . ':(exclude)tools/burst/COMMIT'; then
    if (( ! allow_dirty )); then
        echo "error: tracked files have uncommitted changes (commit them, or pass --allow-dirty)" >&2
        exit 1
    fi
    dirty=1
fi
untracked=$(git ls-files -o --exclude-standard -- . ':(exclude)burst_plans/' ':(exclude)tools/burst/COMMIT')
if [[ -n "$untracked" ]]; then
    if (( ! allow_dirty )); then
        echo "error: untracked non-ignored files would be uploaded (remove/ignore/commit them, or pass --allow-dirty):" >&2
        printf '%s\n' "$untracked" | awk 'NR <= 5 { print "  " $0 } END { if (NR > 5) printf "  ... (+%d more)\n", NR - 5 }' >&2
        exit 1
    fi
    dirty=1
fi
if (( dirty )); then
    commit+=-dirty
fi
printf '%s\n' "$commit" > tools/burst/COMMIT
if git check-ignore -q tools/burst/COMMIT; then
    echo "error: tools/burst/COMMIT is gitignored, so burst would not upload it" >&2
    exit 1
fi
echo "stamped $commit in tools/burst/COMMIT"
