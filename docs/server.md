# Running SpotLab on the agent-hub server (optional)

This applies only on the always-on orchestration server where the `hub` and `burst` commands exist.
On any other machine, follow `docs/dev.md`; nothing below is required.

- **Delegation goes through the agent hub:** `hub submit` each job (the hub gives it its own worktree) and keep one background `hub watch` instead of polling. Don't create `.claude/worktrees/` by hand. Use a different provider for review than for implementation.
- Delegated agents report progress with `HUB_NOTE` lines and request compute with `burst`; they don't run heavy work in their sandbox.
- **Compute:** sweeps, sizing, calibrations and long validation runs go through `burst` (Colab by default; `docs/burst.md`). Builds and tests run on the server within the 2-slot cargo limit of `tools/cargo_shared.sh` (it protects RAM for every project on the box).
- **Before merging a job's branch,** check it adds no symlinks (the hub's `finished` event lists `symlinks_added`; or `git diff --diff-filter=A --name-only main...BRANCH | xargs -r git ls-tree BRANCH | grep ^120000`).
- `data/` lives in the main checkout; worktrees find it through git (`docs/dev.md`, Data).
- **Shared infrastructure** (hub, burst, sandboxes, permissions, provider CLIs, `~/orchestrator`) is owned by the `agent-hub` session: report problems there with the job/run ID, command, exact error and what you ruled out. Don't modify or work around it.
