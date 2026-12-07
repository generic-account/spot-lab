# SpotLab development conventions (agents and humans)

## Quick start (any machine)

Everything works from a plain checkout at any path; nothing here needs the agent hub or Colab.

- Setup: HANDOFF.md §4 (`tools/fetch_aisim.sh`, the two venvs, `data/` in the checkout).
- Build: `tools/cargo_shared.sh build --profile sim -p spotlab --bin spotlab-run --bin spotlab-refstats` (copies binaries to `bin/`). Plain `cargo build --profile sim ...` also works; then copy the binaries from `target/sim/` to `bin/` or set `SPOTLAB_RUN`.
- Sweeps run locally with `python -m tools.planner run ... --workers N` (HANDOFF.md §6).
- Optional remote layer: running on the agent-hub server, delegating through `hub`, and sweeps on Colab workers are described in `docs/server.md` and `docs/burst.md`. They add files and env overrides but change nothing in the local workflow.

## Building Rust with tools/cargo_shared.sh (recommended with parallel worktrees)

- `tools/cargo_shared.sh` wraps `cargo`; plain `cargo` works too. Each worktree builds into its own `<worktree>/target-sim/` (gitignored), so worktrees can never see each other's stale artifacts.
- **Compile cache:** every rustc call goes through `sccache` (`~/.cargo/bin/sccache`, `cargo install sccache --locked`) with a cache shared by all worktrees at `<main checkout>/.sccache/` (gitignored, 30 GB cap). The main checkout is derived from git (`--git-common-dir`; override `SPOTLAB_MAIN`), and `SCCACHE_BASEDIRS` strips the checkout prefix so worktrees at different paths share hits. A fresh worktree therefore gets mostly cache hits (arrow/parquet/aisim-core etc.) instead of a 9-18 min cold build. Changed crates miss and recompile, so builds are never stale.
  - The script starts the sccache server with the right env and restarts it if it was running against a different cache dir.
  - aisim-core is a repo-relative path dependency. The build script symlinks `third_party/` from the main checkout when it is absent in a worktree.
- **Builds:** `tools/cargo_shared.sh build --profile sim -p spotlab --bin spotlab-run`. It copies built executables to `<worktree>/bin/`; run binaries from there.
- **Tests and other subcommands:** `tools/cargo_shared.sh test --profile sim -p spotlab-core`.
- **Concurrency:** at most 2 cargo invocations run at once across all worktrees (two flock slot files in `.sccache/locks/`); a third waits for a free slot. This protects RAM (about 15 GB shared; a cold aisim-core build peaks near 2.3 GB).
- **Settings:** always `--profile sim` and `-j 2` (default via `CARGO_BUILD_JOBS`). The sim profile has `incremental = false` (incremental builds are not cacheable by sccache).
- **Disk use:** each worktree's `target-sim/` is a full build tree (several GB). `.sccache/` is capped at 30 GB.
- **Pruning:** `rm -rf <worktree>/target-sim` for a worktree you no longer need (a rebuild is fast thanks to sccache). Inspect the cache with `~/.cargo/bin/sccache --show-stats`; `sccache --zero-stats` resets counters; deleting `.sccache/` empties the cache.
- **Inside agent-hub jobs** (`$HUB_JOB` set, or `.hub/job.json` at the worktree root): the main checkout is read-only, so the script never touches `<main>/.sccache` or the slot locks. If the hub supplied a `RUSTC_WRAPPER` (its validated per-job sccache), the script keeps it. Otherwise it runs plain cargo into `<worktree>/target-sim`. The hub's per-project job cap bounds the load, and heavy builds still go to burst.
- **Fallback:** if sccache is not installed the script warns and uses the legacy scheme (shared `target-shared/`, global lock, clean on worktree switch).

## Tests and gates

- Quick local checks while iterating: `tools/cargo_shared.sh check` and targeted tests (`tools/cargo_shared.sh test --profile sim -p <crate> <filter>`, `.venvs/tools/bin/python -m pytest -q <path>`). The full commands are in AGENTS.md ("Build and run").
- **Gating a change** (full suites, callgrind instruction counts against the parent commit, AISim consistency): use the gate grids in `tools/burst/gates/` (`quick`, `qperf`, `final`, `full`; see `tools/burst/gates/README.md`). They run on burst workers (`docs/burst.md`). Without burst, run the same suites locally with the AGENTS.md commands.
- After engine changes also run the PP1 byte-identity guard and the goldens (HANDOFF.md §1, "Gates and guards").

## Python

- Tools venv: `.venvs/tools`. AISim venv: `.venvs/aisim`. Both are gitignored.
- Run scripts with `python -I`.

## Data

`data/` is gitignored. Set `SPOTLAB_DATA_ROOT` to the directory containing `data/` to override its location.
By default, tools use `data/` in the current checkout if present. Otherwise they use `data/` in the
parent of the directory returned by `git rev-parse --path-format=absolute --git-common-dir`.
If Git is unavailable or the lookup fails, tools use the current checkout. `SPOTLAB_ROOT` overrides
the source checkout location. The experiment examples use `D=data` from the checkout that holds the
data. When running them from another directory, set `D` to the shared data directory.

After copying old data, run `python3 tools/relocate_data.py --data-root . --old /path/to/old/checkout`
from the checkout containing the copied `data/`. It lists stale paths in known inputs. Add `--apply`
to rewrite those paths.

## Figures

Run both commands with the analysis Python environment from the repository root.

```sh
.venvs/tools/bin/python -m analysis figures RUNS --out FIGURES
.venvs/tools/bin/python -m analysis figures RUNS --set explore --out EXPLORE
```

The report set renders F1 break-even, F2 regret and Pareto fronts, F3 event severity,
F4 policy comparisons, F5 validation, F6 trace case studies, and F7 robustness.
Use `--only F1,F7` for a subset. F1 selects on selection replications and evaluates
the selected fleets on held-out replications.

The exploratory set renders observed throughput/GPU and cost per million committed
output tokens against median per-user speed, latency percentiles against load and
concurrency, request SLO attainment and miss reasons, notice/kill-aligned fleet
series, bill categories by role, and instance/migration recovery timelines. Use
`--filter 'cand=…'` or `--filter 'split=heldout'` to focus the plots. The observed
Pareto points depend on the supplied loads. Exploratory plots separate workload forms and
SLO definitions. FP8 variants have separate figures,
and absolute simulated costs are labeled vLLM 0.32-class.

Each figure writes a PDF, PNG, plotted-data CSV, and provenance JSON. Standard/full
outputs (v3; v1 and v2 directories still read) supply request and interval evidence. Legacy request records are
converted when available, and report estimators can still use legacy summaries.
Unavailable panels are marked insufficient. The checked-in smoke input is
`analysis/tests/fixtures/outputs_v1/runs`.
