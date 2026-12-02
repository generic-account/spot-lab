#!/usr/bin/env bash
# Shared Cargo build cache for all SpotLab worktrees (see docs/dev.md).
#
# Usage:  tools/cargo_shared.sh build <cargo build args...>   # locked build, binaries copied to <worktree>/bin/
#         tools/cargo_shared.sh <any other cargo subcommand> ... # cargo with the shared target dir, same lock
#
# All subcommands hold the lock; if a different worktree built last, workspace crates are cleaned first.
#
# Why: every worktree used to cold-build aisim-core + arrow/parquet (9-18 min, ~2.3 GB RAM). A shared
# CARGO_TARGET_DIR builds dependencies once. Artifacts are keyed by package id/features/profile, so
# different worktrees' versions of inference-lab/spotlab coexist without eviction. Only the unhashed
# "uplifted" binaries (target/<profile>/<bin>) are shared names, so every invocation holds a lock while it runs
# and copies this build's executables into the worktree's own bin/ - always run binaries from there.
set -euo pipefail

MAIN=/home/generic-account/Documents/networks_project
export CARGO_TARGET_DIR="${SPOTLAB_TARGET_DIR:-$MAIN/target-shared}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
WT="$(git rev-parse --show-toplevel)"

# Same real AISim path in every worktree -> identical package id -> aisim-core is built once.
if [ ! -e "$WT/third_party" ]; then ln -s "$MAIN/third_party" "$WT/third_party"; fi
mkdir -p "$CARGO_TARGET_DIR" "$WT/bin"

# Everything below runs under one lock, so the stale-artifact check, the clean, and the cargo command
# are atomic with respect to other worktrees. Workspace crates occupy the same artifact slots in every
# worktree and cargo's freshness check is mtime-based, so a worktree with OLDER sources than another
# worktree's build would silently reuse that build. To prevent it, record the worktree that last built
# (target-shared/.last_builder) and, when it differs, clean the workspace crates first.
exec flock "$CARGO_TARGET_DIR/.spotlab-build.lock" bash -c '
  set -euo pipefail
  wt="$1"; shift
  marker="$CARGO_TARGET_DIR/.last_builder"
  if [ "$(cat "$marker" 2>/dev/null || true)" != "$wt" ]; then
    echo "cargo_shared: last builder was $(cat "$marker" 2>/dev/null || echo none), now $wt; cleaning workspace crates" >&2
    cargo clean --profile sim -p inference-lab -p spotlab-core -p spotlab
  fi
  # Record before running: even a failed/partial build leaves this worktree'"'"'s artifacts behind.
  printf "%s\n" "$wt" > "$marker"
  if [ "${1:-}" != "build" ]; then
    exec cargo "$@"
  fi
  shift
  cargo build --message-format=json-render-diagnostics "$@" \
    | python3 -I -c "
import json, shutil, sys, os
dst = sys.argv[1]
for line in sys.stdin:
    try: m = json.loads(line)
    except ValueError: continue
    exe = m.get(\"executable\") if m.get(\"reason\") == \"compiler-artifact\" else None
    if exe:
        shutil.copy2(exe, os.path.join(dst, os.path.basename(exe)))
        print(\"copied\", os.path.basename(exe), \"->\", dst, file=sys.stderr)
" "$wt/bin"
' _ "$WT" "$@"
