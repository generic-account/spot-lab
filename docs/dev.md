# SpotLab development conventions (agents and humans)

## Building Rust: use tools/cargo_shared.sh (per-worktree target + shared sccache)

- Use `tools/cargo_shared.sh` instead of `cargo`. Each worktree builds into its own `<worktree>/target-sim/` (gitignored), so worktrees can never see each other's stale artifacts.
- **Compile cache:** every rustc call goes through `sccache` (`~/.cargo/bin/sccache`, `cargo install sccache --locked`) with a cache shared by all worktrees at `<main checkout>/.sccache/` (gitignored, 30 GB cap). A fresh worktree therefore gets mostly cache hits (arrow/parquet/aisim-core etc.) instead of a 9-18 min cold build. Changed crates miss and recompile, so builds are never stale.
  - The script starts the sccache server with the right env and restarts it if it was running against a different cache dir.
  - aisim-core is a path dependency named by an **absolute** path into the main checkout (`third_party/` is symlinked into each worktree), so its cache key is identical across worktrees.
- **Builds:** `tools/cargo_shared.sh build --profile sim -p spotlab --bin spotlab-run`. It copies built executables to `<worktree>/bin/`; run binaries from there.
- **Tests and other subcommands:** `tools/cargo_shared.sh test --profile sim -p spotlab-core`.
- **Concurrency:** at most 2 cargo invocations run at once across all worktrees (two flock slot files in `.sccache/locks/`); a third waits for a free slot. This protects RAM (about 15 GB shared; a cold aisim-core build peaks near 2.3 GB).
- **Settings:** always `--profile sim` and `-j 2` (default via `CARGO_BUILD_JOBS`). The sim profile has `incremental = false` (incremental builds are not cacheable by sccache).
- **Disk use:** each worktree's `target-sim/` is a full build tree (several GB). `.sccache/` is capped at 30 GB.
- **Pruning:** `rm -rf <worktree>/target-sim` for a worktree you no longer need (a rebuild is fast thanks to sccache). Inspect the cache with `~/.cargo/bin/sccache --show-stats`; `sccache --zero-stats` resets counters; deleting `.sccache/` empties the cache.
- **Fallback:** if sccache is not installed the script warns and uses the legacy scheme (shared `target-shared/`, global lock, clean on worktree switch).
- **`target-shared/` is obsolete.** The coordinator will remove it once no worktree still uses the old script. Do not use it.

## Python

- Tools venv: `.venvs/tools`. AISim venv: `.venvs/aisim`. Both are gitignored.
- Run scripts with `python -I`.

## Data

`data/` is gitignored and lives in the main checkout. Worktrees read and write it by absolute path: `/home/generic-account/Documents/networks_project/data/...`.
