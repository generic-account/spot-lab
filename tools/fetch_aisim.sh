#!/usr/bin/env bash
# Fetch NVIDIA AISim at the pinned commit into third_party/aisim and apply
# SpotLab patches A1 and A4 (arch.md §11.2). Idempotent: re-running on an already
# fetched and patched tree is a no-op.
#
# Env overrides:
#   AISIM_URL   clone source (default: upstream GitHub; may be a local clone)
#   AISIM_DIR   destination (default: <repo>/third_party/aisim)
set -euo pipefail

AISIM_REV=8d4c500a1c618b0259ab494a07ee4ae4a47b758b
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AISIM_URL="${AISIM_URL:-https://github.com/ai-dynamo/aisim}"
AISIM_DIR="${AISIM_DIR:-$REPO_ROOT/third_party/aisim}"
PATCHES=("$REPO_ROOT/patches/aisim-A1.patch" "$REPO_ROOT/patches/aisim-A4.patch")

if [[ ! -d "$AISIM_DIR/.git" ]]; then
    mkdir -p "$AISIM_DIR"
    git -C "$AISIM_DIR" init -q
    git -C "$AISIM_DIR" remote add origin "$AISIM_URL"
fi

head="$(git -C "$AISIM_DIR" rev-parse -q --verify HEAD || true)"
if [[ "$head" != "$AISIM_REV" ]]; then
    if [[ -n "$(git -C "$AISIM_DIR" status --porcelain 2>/dev/null)" ]]; then
        echo "error: $AISIM_DIR has local changes and is not at $AISIM_REV" >&2
        exit 1
    fi
    git -C "$AISIM_DIR" fetch -q --depth 1 origin "$AISIM_REV"
    git -C "$AISIM_DIR" -c advice.detachedHead=false checkout -q "$AISIM_REV"
fi

for patch in "${PATCHES[@]}"; do
    name="$(basename "$patch")"
    if git -C "$AISIM_DIR" apply --check "$patch" 2>/dev/null; then
        git -C "$AISIM_DIR" apply "$patch"
        echo "applied $name"
    elif git -C "$AISIM_DIR" apply --reverse --check "$patch" 2>/dev/null; then
        echo "already applied $name"
    else
        echo "error: $name neither applies nor is already applied in $AISIM_DIR" >&2
        exit 1
    fi
done

echo "aisim at $AISIM_REV (+ patches) in $AISIM_DIR"
