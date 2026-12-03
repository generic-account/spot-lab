#!/usr/bin/env bash
# Burst [env] setup (docs/burst.md): idempotent; fast when the cached env already has everything.
# Cached in $BURST_ENV (keyed by burst.toml [env].files): the Rust toolchain ($CARGO_HOME,
# $RUSTUP_HOME), the tools venv and the patched AISim checkout. Binaries are NOT built here:
# the Rust source changes without lockfile changes, so tools/burst/task.sh builds every run.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
: "${BURST_ENV:?}" "${CARGO_HOME:?}" "${RUSTUP_HOME:?}"

# Pinned (= the toolchain of all local timings, HANDOFF §4) so every worker builds the same binary.
rust_toolchain=1.100.1
if [[ ! -x "$CARGO_HOME/bin/rustup" ]]; then
    curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs |
        sh -s -- -y --profile minimal --default-toolchain "$rust_toolchain" --no-modify-path
fi
"$CARGO_HOME/bin/rustup" toolchain list | grep -q "^$rust_toolchain" ||
    "$CARGO_HOME/bin/rustup" toolchain install --profile minimal "$rust_toolchain"
"$CARGO_HOME/bin/rustup" default "$rust_toolchain"

venv=$BURST_ENV/venv
req=tools/env-setup/requirements-tools.txt
stamp=$venv/.requirements.sha256
want=$(sha256sum "$req" | cut -d' ' -f1)
if [[ ! -x "$venv/bin/python" || "$(cat "$stamp" 2>/dev/null)" != "$want" ]]; then
    if command -v uv >/dev/null; then
        uv venv --allow-existing --python 3.12 "$venv"
        uv pip install --python "$venv/bin/python" -r "$req"
    else
        python3 -m venv "$venv"
        "$venv/bin/pip" install -q -r "$req"
    fi
    echo "$want" > "$stamp"
fi

# Network is available in setup (not necessarily in tasks): fetch and patch AISim here.
AISIM_DIR=$BURST_ENV/aisim bash tools/fetch_aisim.sh
mkdir -p third_party
ln -sfnT -- "$BURST_ENV/aisim" third_party/aisim
# Crates into $CARGO_HOME (resolving needs the aisim-core path dependency above).
"$CARGO_HOME/bin/cargo" fetch --locked
