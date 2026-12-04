#!/usr/bin/env bash
# Fetch NVIDIA AISim at the pinned commit into third_party/aisim and apply
# SpotLab patches A1 and A4 (arch.md §11.2). Idempotent: re-running on an already
# fetched and patched tree is a no-op. A patch revision refresh restores tracked
# files, cleans untracked files, and reapplies the series in this checkout.
#
# Env overrides:
#   AISIM_URL   clone source (default: upstream GitHub; may be a local clone)
#   AISIM_DIR   destination (default: <repo>/third_party/aisim)
set -euo pipefail
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE

AISIM_REV=8d4c500a1c618b0259ab494a07ee4ae4a47b758b
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
AISIM_URL="${AISIM_URL:-https://github.com/ai-dynamo/aisim}"
AISIM_DIR="${AISIM_DIR:-$REPO_ROOT/third_party/aisim}"
PATCHES=("$REPO_ROOT/patches/aisim-A1.patch" "$REPO_ROOT/patches/aisim-A4.patch")

while [[ "$AISIM_DIR" != / && "$AISIM_DIR" == */ ]]; do
    AISIM_DIR="${AISIM_DIR%/}"
done
if [[ -L "$AISIM_DIR" ]]; then
    echo "error: AISIM_DIR is a symlink: $AISIM_DIR" >&2
    exit 1
fi

check_checkout_root() {
    local top
    top="$(git -C "$AISIM_DIR" rev-parse --show-toplevel)" || return 1
    if [[ "$top" != "$(cd "$AISIM_DIR" && pwd -P)" || "$top" == "$REPO_ROOT" ]]; then
        echo "error: refusing to modify unexpected AISim checkout: $top" >&2
        return 1
    fi
}

if [[ -d "$AISIM_DIR" && "$(cd "$AISIM_DIR" && pwd -P)" == "$REPO_ROOT" ]]; then
    echo "error: AISIM_DIR resolves to the SpotLab repository" >&2
    exit 1
fi
if [[ ! -e "$AISIM_DIR/.git" ]]; then
    mkdir -p "$AISIM_DIR"
    git -C "$AISIM_DIR" init -q
    git -C "$AISIM_DIR" remote add origin "$AISIM_URL"
fi
check_checkout_root
git_dir="$(git -C "$AISIM_DIR" rev-parse --absolute-git-dir)"

head="$(git -C "$AISIM_DIR" rev-parse -q --verify HEAD || true)"
if [[ -z "$head" && -z "$(git -C "$AISIM_DIR" status --porcelain)" ]]; then
    git -C "$AISIM_DIR" fetch -q --depth 1 origin "$AISIM_REV"
    git -C "$AISIM_DIR" -c advice.detachedHead=false checkout -q "$AISIM_REV"
elif [[ "$head" != "$AISIM_REV" ]]; then
    echo "error: $AISIM_DIR is not at $AISIM_REV" >&2
    exit 1
fi

# Keep the last successful stamp across a reset, so an interrupted refresh is retried.
stamp="$git_dir/spotlab-patches.sha256"
hashes="$(cd "$REPO_ROOT" && sha256sum "${PATCHES[@]#"$REPO_ROOT/"}")"
if [[ -f "$stamp" && "$(<"$stamp")" == "$hashes" && "$head" == "$AISIM_REV" ]]; then
    echo "aisim at $AISIM_REV (+ patches) in $AISIM_DIR"
    exit 0
fi

# Adopt an unstamped checkout if the current patches are already present or can be
# applied. Older, unstamped patch revisions need the same reset as a changed stamp.
refresh=false
if [[ -f "$stamp" ]]; then
    refresh=true
else
    for patch in "${PATCHES[@]}"; do
        if git -C "$AISIM_DIR" apply --check "$patch" 2>/dev/null; then
            git -C "$AISIM_DIR" apply "$patch"
        elif ! git -C "$AISIM_DIR" apply --reverse --check "$patch" 2>/dev/null; then
            refresh=true
            break
        fi
    done
fi

if "$refresh"; then
    check_checkout_root
    if [[ "$(git -C "$AISIM_DIR" rev-parse HEAD)" != "$AISIM_REV" ]]; then
        echo "error: refusing to reset $AISIM_DIR at an unexpected HEAD" >&2
        exit 1
    fi
    git -C "$AISIM_DIR" checkout HEAD -- . && git -C "$AISIM_DIR" clean -fdq || exit 1
    for patch in "${PATCHES[@]}"; do
        git -C "$AISIM_DIR" apply "$patch"
        echo "applied $(basename "$patch")"
    done
fi

printf '%s\n' "$hashes" > "$stamp.tmp"
mv -f -- "$stamp.tmp" "$stamp"
echo "aisim at $AISIM_REV (+ patches) in $AISIM_DIR"
