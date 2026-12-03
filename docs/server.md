# Running SpotLab on the agent-hub server (optional)

This applies only on the always-on orchestration server where the `hub` and `burst` commands exist.
On any other machine, follow `docs/dev.md`; nothing below is required.

- **Delegation goes through the agent hub:** `hub submit` each job (the hub gives it its own worktree) and keep one background `hub watch` instead of polling. Don't create `.claude/worktrees/` by hand. Use a different provider for review than for implementation.
- Delegated agents report progress with `HUB_NOTE` lines and request compute with `burst`; they don't run heavy work in their sandbox.
- **Compute stays off this box.** It is shared with other projects:
  - **Colab (`burst`):** sweeps, sizing, calibrations and long validation runs (`docs/burst.md`), and the **full test suites**. The merge gate for a branch is one Colab task from that checkout: `tools/burst/stamp.sh --allow-dirty` (or commit first), then `burst run --wait --max-hours 1 -- bash tools/burst/task.sh test`. It runs both suites and leaves `cargo-timing.html` and `pytest-durations.txt` in its outputs.
  - **This box:** only quick development checks while editing: `tools/cargo_shared.sh check`/`build`, or one crate's or one file's tests (`-p <crate> --lib`, `pytest tools/tests/test_x.py`). `cargo_shared.sh` runs cargo at low CPU and I/O priority, with at most 2 cargo processes at a time box-wide. Don't run the full suites or simulation runs here.
- **Before merging a job's branch,** check it adds no symlinks (the hub's `finished` event lists `symlinks_added`; or `git diff --diff-filter=A --name-only main...BRANCH | xargs -r git ls-tree BRANCH | grep ^120000`).
- `data/` lives in the main checkout; worktrees find it through git (`docs/dev.md`, Data).
- **Shared infrastructure** (hub, burst, sandboxes, permissions, provider CLIs, `~/orchestrator`) is owned by the `agent-hub` session: report problems there with the job/run ID, command, exact error and what you ruled out. Don't modify or work around it.
