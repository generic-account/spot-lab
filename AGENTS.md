# AGENTS.md: durable rules for agents working in this repo

SpotLab is a CPU-only, trace-driven simulator for the economics of LLM inference on preemptible (spot) cloud instances. It covers recovery, network contention, calibrated timing, provider economics, and Pareto/regret analysis.

- **Context:** MIT 6.5820 (Computer Networks) final project, by Gordon Lichtstein and Rui Ning. Final report window: **Dec 4–11, 2026**.
- **Start with `HANDOFF.md`.** It has the current state, open items, pending decisions and the sweep runbook.
- **Reference documents:**
  - `arch.md` (architecture);
  - `docs/schemas.md` (formats and contracts);
  - `docs/dev.md` (build conventions; any machine);
  - `docs/server.md` + `docs/burst.md` (optional: agent-hub server and Colab workers);
  - `docs/design/*.md` (detailed designs).

## How the user wants work run

1. **Coordinator role.** Act as the coordinator: plan in parallel waves, design interfaces, delegate implementation to subagents, merge and integrate, and report back. Don't write large amounts of code yourself.
   - Delegate to subagents, each in its own git worktree. Use a *different* model or provider for review than for implementation. Spot edits and minor debugging: lower effort.
   - **On the agent-hub server** (the `hub` and `burst` commands exist), follow `docs/server.md`: delegation via `hub submit` + one background `hub watch`, `HUB_NOTE` reporting, and heavy compute (sweeps, sizing, calibrations, long validation, **full test suites**) on Colab via `burst` (`docs/burst.md`); this box only gets quick development checks. Elsewhere, everything runs locally (`docs/dev.md`).
   - **Shared infrastructure there is not ours:** the hub, burst, sandboxes, permissions, provider CLIs and `~/orchestrator` belong to the `agent-hub` session. Report problems to it via SendMessage (job/run ID, command, exact error, what you ruled out), and forward subagents' `HUB_NOTE[blocked]: infra: …` notes. Don't modify or work around it. Project config (this repo, `burst.toml`, repo scripts) is ours.
2. **Adversarial review.** Every spec, schema, or non-obvious architectural decision gets reviewed by an adversarial subagent before anyone builds on it, possibly over several rounds. Integrated batches also get an independent review for semantic merge bugs; parallel branches have produced real ones.
3. **Balance.** Weigh modularity and cleanliness against getting real, validated runs soon.
4. **Executive summaries.** When asked for one, use exactly four parts: **Completed** (a list, each item with a short description), **In progress**, **What comes next**, **Questions / blockers** (say "none" if none).
5. **Git.**
   - Commit freely.
   - Pushing branches and main to `origin` (private GitHub) is allowed. No tags or releases unless the user asks. `upstream` is Doubleword Inference Lab.
   - Commit messages end with the attribution lines the session provides.
   - Never commit `Network_Project-1-1.pdf` (the proposal) or `data/` (gitignored).
   - Before merging an agent branch, check it adds no symlinks: `git diff --diff-filter=A --name-only main...BRANCH | xargs -r git ls-tree BRANCH | grep ^120000`. A committed `third_party` link once replaced the main checkout's AISim directory on merge.
6. **Credits.** The user is credit-conscious. Prefer finishing in-flight work over starting new threads. Stop idle or finished agents, including ones whose leftover shells are still running. Pause non-critical design or research agents when asked.
7. **Raise decisions; don't block on them.** Make sensible defaults, say what you chose, and let the user override.

## Scope and modeling decisions (binding unless the user changes them)

- **Realism.** Model only real-world deployments.
  - Heterogeneity is at the *role* level only: prefill vs decode may use different hardware, parallelism, pricing or recovery.
  - No mixed hardware within a role, and no per-layer sharding.
  - Planned fleets use one shape per role. After a recovery, a role may temporarily serve mixed shapes (e.g. a replica restarted smaller on its survivors behind the same router); report time spent degraded. Recovery strategies are compared options, not a fixed assumption.
  - Only model mechanisms a real engine ships (vLLM 0.32-class by default), labeled by engine.
- **vLLM semantics are the default:**
  - whole-sequence admission (`admission = "full_sequence"`);
  - per-GPU batch defaults (`vllm_default` tiers);
  - prefix caching on.
- **MoE** is in scope, with expert parallelism (EP) searched within an instance. Wide EP comes only with multi-instance PP. Attention/FFN disaggregation is out of scope.
- **Inputs are swappable, not architecture.**
  - Workloads, eviction traces, models and prices are inputs behind generic schemas.
  - The eviction process, victim mapping, availability, notice and provider/billing models are pluggable, to support sensitivity analysis. AWS is one provider implementation.
- **Timing comes from AISim's calibrated predictor** (pinned 8d4c500a + patches A1 and A4, data `aisim-data@c231f32b`, vLLM 0.32.0).
  - It is a timing model, not something we fit.
  - Consistency with AISim replay checks the integration.
  - Independent accuracy is checked against published benchmarks: about 7% median throughput error vs vLLM; TTFT is optimistic because we model compute only.
  - Label absolute costs "vLLM 0.32-class". Lead with relative comparisons.
- **Long-context extrapolation** (beyond AISim's measured range) is accepted, with a `measured_frac` label. Include >262k-context models.
- **Replacement startup is never instant.** Model pending, boot, weight load (as network flows; streaming loader) and init.
- **Search (search v3):**
  - Search every feasible shape.
  - The failure-free "shape screen" is **deferred** (off by default). The user is skeptical of it, because failure-aware and failure-agnostic choices may come out suspiciously close, and screening could bias that comparison.
  - Reduction rules are static and pre-declared, never based on eviction-run outcomes.
- **FP8 results are reported separately from BF16.** The `fp8` (ModelOpt static) variant is a sensitivity only, since its timing is about half analytical.
- **Don't overclaim.**
  - "Correlated shocks are what hurt" is a hypothesis being tested, not a finding.
  - Cross-zone deployments place whole replicas per zone; nobody splits a replica across zones.
- **Adaptive (smarter) search** is deprioritized because of noise.
- **The Python sweep/analysis API is deferred** to the analysis phase (arch.md §10 S5). The interface stays TOML specs plus the CLI.

## Build and run (see `docs/dev.md`)

- **Rust:** only via `tools/cargo_shared.sh`.
  - It uses a per-worktree `target-sim/` plus a shared sccache, at most 2 concurrent cargo builds, and `--profile sim -j 2`.
  - Binaries are copied to `<worktree>/bin/`.
- **Python:** `.venvs/tools` (planner, analysis) and `.venvs/aisim` (AISim Python, validation). Requirements are in `tools/env-setup/`.
- **Tests:**

  ```
  tools/cargo_shared.sh test --profile sim -p inference-lab -p spotlab-core -p spotlab
  .venvs/tools/bin/python -m pytest -q tools/tests analysis/tests
  ```
- **End-to-end tests** call `bin/spotlab-run`. Rebuild the binaries after merging Rust changes, or those tests fail on a stale binary.
- **Sweeps:** locally, `python -m tools.planner run` (HANDOFF.md §6); detached launches (`setsid nohup …`) may need user permission. On the hub server, sweeps go to burst workers instead (`docs/burst.md`).
