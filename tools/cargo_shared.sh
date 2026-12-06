#!/usr/bin/env bash
# Per-worktree cargo target dirs + shared sccache (see docs/dev.md).
#
# Usage:  tools/cargo_shared.sh build <cargo build args...>   # build, binaries copied to <worktree>/bin/
#         tools/cargo_shared.sh <any other cargo subcommand> ... # cargo with the same env and RAM slots
#
# Each worktree builds into its own <worktree>/target-sim. rustc invocations go through sccache with a
# cache shared by all worktrees (<main>/.sccache), so a fresh worktree gets mostly cache hits instead of
# a 9-18 min cold build. At most 2 cargo invocations run concurrently (CPU), via two flock slot files,
# plus one reserved priority slot for CARGO_PRIORITY=1 (see below).
# If sccache is missing, falls back to the old scheme (one shared target-shared/ + global lock + clean).
set -euo pipefail

# Main checkout = parent of the shared git dir (works from the main checkout and from any git worktree).
# Override with SPOTLAB_MAIN (e.g. a checkout without .git, such as a burst worker).
if [ -n "${SPOTLAB_MAIN:-}" ]; then MAIN="$SPOTLAB_MAIN"
elif common="$(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null)"; then MAIN="$(dirname "$common")"
else MAIN="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; fi
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
WT="$(git rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd))"
SCCACHE="${SCCACHE_BIN:-$HOME/.cargo/bin/sccache}"
[ -x "$SCCACHE" ] || SCCACHE="$(command -v sccache || true)"

# Same real AISim path in every worktree -> identical package id/path -> good cache keys.
if [ -L "$MAIN/third_party" ]; then
  echo "cargo_shared: $MAIN/third_party is a symlink; it must be the real AISim checkout (rm it, then tools/fetch_aisim.sh)" >&2
  exit 1
fi
AISIM_OK=0; [ -d "$MAIN/third_party/aisim/crates/core" ] && AISIM_OK=1
[ "$AISIM_OK" = 1 ] || echo "cargo_shared: no AISim checkout in $MAIN/third_party (tools/fetch_aisim.sh); only --no-default-features builds will work" >&2
# Worktrees only: link to the main checkout's AISim. Never link the main checkout to itself.
if [ "$AISIM_OK" = 1 ] && [ "$(cd "$WT" && pwd -P)" != "$(cd "$MAIN" && pwd -P)" ] && [ ! -e "$WT/third_party" ] && [ ! -L "$WT/third_party" ]; then
  ln -s "$MAIN/third_party" "$WT/third_party"
fi
mkdir -p "$WT/bin"
# Commit compiled into spotlab-run's manifest (commits.spotlab); "-dirty" marks uncommitted tracked changes.
if [ -z "${SPOTLAB_GIT_SHA:-}" ] && sha="$(git -C "$WT" rev-parse --verify HEAD 2>/dev/null)"; then
  git -C "$WT" diff --quiet HEAD -- 2>/dev/null || sha="$sha-dirty"
  export SPOTLAB_GIT_SHA="$sha"
fi

# Inside an agent-hub job (sandboxed; the main checkout is read-only and unix sockets may be blocked):
# never touch <main>/.sccache or the slot locks. Keep a hub-provided RUSTC_WRAPPER (the hub's validated
# per-job sccache), else plain cargo. The target dir stays inside the job's worktree. The hub caps
# concurrent jobs per project, so the box-wide 2-slot lock is not needed here (docs/server.md).
IN_HUB_JOB=0
{ [ -n "${HUB_JOB:-}" ] || [ -f "$WT/.hub/job.json" ]; } && IN_HUB_JOB=1

if [ "$IN_HUB_JOB" = 1 ]; then
  MODE=hubjob
  export CARGO_TARGET_DIR="${SPOTLAB_TARGET_DIR:-$WT/target-sim}"
  export CARGO_INCREMENTAL=0
elif [ -n "$SCCACHE" ] && [ -x "$SCCACHE" ]; then
  MODE=sccache
  export CARGO_TARGET_DIR="${SPOTLAB_TARGET_DIR:-$WT/target-sim}"
  export RUSTC_WRAPPER="$SCCACHE"
  export SCCACHE_DIR="$MAIN/.sccache"
  export SCCACHE_CACHE_SIZE="30G"
  # Strip the checkout prefix from cache keys so worktrees at different paths share hits.
  export SCCACHE_BASEDIRS="${SCCACHE_BASEDIRS:-$WT}"
  export CARGO_INCREMENTAL=0
  mkdir -p "$SCCACHE_DIR/locks"
  # Server keeps the env it was started with; restart if it points at a different cache dir.
  if loc="$("$SCCACHE" --show-stats 2>/dev/null | grep -i '^Cache location' || true)" && [ -n "$loc" ]; then
    case "$loc" in *"$SCCACHE_DIR"*) ;; *)
      echo "cargo_shared: sccache server uses a different dir ($loc); restarting" >&2
      "$SCCACHE" --stop-server >/dev/null 2>&1 || true ;;
    esac
  fi
  "$SCCACHE" --start-server >/dev/null 2>&1 || true
else
  MODE=legacy
  echo "cargo_shared: WARNING sccache not found (cargo install sccache --locked); using legacy shared target-shared/ with global lock" >&2
  export CARGO_TARGET_DIR="${SPOTLAB_TARGET_DIR:-$MAIN/target-shared}"
fi
mkdir -p "$CARGO_TARGET_DIR"

# Local builds yield to everything else on a shared box: low CPU priority, idle I/O class.
# SPOTLAB_NICE=0 disables it. Heavy suites belong on burst workers (docs/server.md).
LOWPRI=()
if [ "${SPOTLAB_NICE:-10}" != 0 ]; then
  LOWPRI=(nice -n "${SPOTLAB_NICE:-10}")
  command -v ionice >/dev/null 2>&1 && LOWPRI+=(ionice -c 3)
fi
run_cargo() {  # $@ = cargo args; for "build", copies executables to $WT/bin
  if [ "${1:-}" != "build" ]; then "${LOWPRI[@]}" cargo "$@"; return; fi
  shift
  "${LOWPRI[@]}" cargo build --message-format=json-render-diagnostics "$@" \
    | python3 -I -c '
import json, shutil, sys, os
dst = sys.argv[1]
for line in sys.stdin:
    try: m = json.loads(line)
    except ValueError: continue
    exe = m.get("executable") if m.get("reason") == "compiler-artifact" else None
    if exe:
        shutil.copy2(exe, os.path.join(dst, os.path.basename(exe)))
        print("copied", os.path.basename(exe), "->", dst, file=sys.stderr)
' "$WT/bin"
}

if [ "$MODE" = hubjob ]; then
  echo "cargo_shared: hub job; plain cargo in $CARGO_TARGET_DIR (RUSTC_WRAPPER=${RUSTC_WRAPPER:-none}; no shared sccache, no slot lock)" >&2
  run_cargo "$@"
  exit
fi

if [ "$MODE" = legacy ]; then
  # Old behavior: one global lock; clean workspace crates when a different worktree built last.
  exec 9>"$CARGO_TARGET_DIR/.spotlab-build.lock"
  flock 9
  marker="$CARGO_TARGET_DIR/.last_builder"
  if [ "$(cat "$marker" 2>/dev/null || true)" != "$WT" ]; then
    echo "cargo_shared: last builder was $(cat "$marker" 2>/dev/null || echo none), now $WT; cleaning workspace crates" >&2
    cargo clean --profile sim -p inference-lab -p spotlab-core -p spotlab
  fi
  printf "%s\n" "$WT" > "$marker"
  run_cargo "$@"
  exit
fi

# 2-slot limit on concurrent cargo invocations: take the first free slot lock, else poll.
# CARGO_PRIORITY=1 (the coordinator's critical-path package only) may also take a third,
# reserved slot "P", so one build at the head of the queue never waits behind the others.
# The box is CPU-bound (8 cores); more general slots would only slow every build.
SLOT_DIR="$SCCACHE_DIR/locks"
SLOTS="0 1"; [ "${CARGO_PRIORITY:-0}" = 1 ] && SLOTS="P 0 1"
while :; do
  for i in $SLOTS; do
    exec 9>"$SLOT_DIR/slot$i.lock"
    if flock -n 9; then break 2; fi
    exec 9>&-
  done
  sleep 2
done
run_cargo "$@"
