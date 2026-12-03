#!/usr/bin/env bash
# Write the checkout's commit to tools/burst/COMMIT. Run it right before every `burst run` /
# `burst sweep` (workers get no .git; tools/burst/task.sh exports SPOTLAB_COMMIT from this file,
# and sizing.json / manifests record it). COMMIT must stay untracked and NOT ignored: burst
# uploads tracked and untracked non-ignored files.
#
#   tools/burst/stamp.sh [--allow-dirty]
#
# Burst uploads the working tree, so uncommitted changes to tracked files would run under
# HEAD's id: refused unless --allow-dirty, which stamps "<sha>-dirty" (such a stamp never
# matches a clean one, so sizing.json made from it cannot be reused by a clean run).
set -euo pipefail

cd -- "$(git -C "$(dirname -- "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
commit=$(git rev-parse --verify HEAD)
if ! git diff --quiet HEAD -- . ':(exclude)tools/burst/COMMIT'; then
    if [[ "${1:-}" != --allow-dirty ]]; then
        echo "error: tracked files have uncommitted changes (commit them, or pass --allow-dirty)" >&2
        exit 1
    fi
    commit+=-dirty
fi
printf '%s\n' "$commit" > tools/burst/COMMIT
if git check-ignore -q tools/burst/COMMIT; then
    echo "error: tools/burst/COMMIT is gitignored, so burst would not upload it" >&2
    exit 1
fi
echo "stamped $commit in tools/burst/COMMIT"
