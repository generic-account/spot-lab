# SpotLab development conventions (agents and humans)

## Building Rust: always use the shared cache

- Use `tools/cargo_shared.sh` instead of `cargo`. All worktrees then share one target directory, `target-shared/` in the main checkout.
- **What is shared:** registry dependencies (arrow, parquet, …) and aisim-core are built once and reused.
  - aisim-core is reused because `spotlab/Cargo.toml` names it by an **absolute** path into the main checkout.
  - aisim-core's `build.rs` records `CARGO_MANIFEST_DIR` in `rerun-if-changed`, so a per-worktree path would force a rebuild of roughly 15 minutes each time a different worktree built last.
- **What is not shared:** path-dependency artifact hashes do not include the path, so the workspace crates (inference-lab, spotlab, spotlab-core) occupy the same artifact slots for every worktree. They **rebuild when a different worktree built last** (a few minutes). This is accepted.
- **Builds:** `tools/cargo_shared.sh build --profile sim -p spotlab --bin spotlab-run`.
  - It holds a lock for the duration of the build.
  - It copies the built executables to `<worktree>/bin/`.
  - **Run binaries from `<worktree>/bin/`, never from `target-shared/sim/`.** The unhashed paths there are overwritten by whichever worktree built last.
- **Tests and other subcommands:** `tools/cargo_shared.sh test --profile sim -p spotlab-core`. Cargo's own lock on the target directory serializes concurrent invocations; that is expected and protects RAM.
- **`third_party/`:** the script symlinks `third_party` to the main checkout's copy, so every worktree resolves aisim-core to the same path. Run `tools/fetch_aisim.sh` in the main checkout if it is missing.
- **Settings:** always `--profile sim` and `-j 2` (the default via `CARGO_BUILD_JOBS`). The machine has about 15 GB RAM shared with other work, and a cold aisim-core build peaks around 2.3 GB.
- **Cleanup:** `target-shared/` only grows. The coordinator prunes it occasionally with `cargo clean --profile sim` when idle.

## Python

- Tools venv: `.venvs/tools`. AISim venv: `.venvs/aisim`. Both are gitignored.
- Run scripts with `python -I`.

## Data

`data/` is gitignored and lives in the main checkout. Worktrees read and write it by absolute path: `/home/generic-account/Documents/networks_project/data/...`.
