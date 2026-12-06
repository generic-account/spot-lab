# HANDOFF: SpotLab (state as of 2026-12-05; §1a is the newest)

**Read `AGENTS.md` first.** It covers the durable rules: how the user wants work run, and the binding scope and modeling decisions. This file covers goals, state, results, next steps, setup and runbooks.

## 0. Goals

SpotLab is a CPU-only, trace-driven simulator. It answers: *what does it really cost to serve LLMs on AWS spot instances, once evictions, recovery, startup time and network contention are modeled?*

- **Context:** MIT 6.5820 final project; report window **Dec 4–11, 2026**.
- **Platform:** a fork of Doubleword Inference Lab (IL, Rust discrete-event serving engine) plus NVIDIA AISim's calibrated per-step timing. Our own driver, environment, provider/billing, planner and analysis sit on top.
- **Report figures, pre-registered in `arch.md` §3:**

  | Figure | Content |
  |---|---|
  | F1 | Break-even map: cost per SLO-satisfying request vs hazard |
  | F2 | Regret of the failure-agnostic choice vs hazard and burstiness; Pareto fronts |
  | F3 | Event severity |
  | F4 | Recovery-policy comparison: drain / replay / standby / migrate; network effects |
  | F5 | Validation |
  | F6 | Real-trace case studies |
  | F7 | Robustness |

## 1. Current state

**Main is green and complete for the current batch.** Nothing is running and nothing is parked.

| Layer | State |
|---|---|
| **Engine** (`src/`, IL fork) | Patches 1–8, 10–17 and 2b; table in arch.md §11.2. P/D first-token-with-KV; StepPricer; driver-owned flows over node NICs; class-aware network sharing (`max_min` default, `weighted`, `strict_priority`, `edf_within_class`); cancel; committed tokens; vLLM preemption/resume; DeepSeek-V4 boundary state; per-pool P/D schedulers; NIC hand-off records and caps; **decode KV migration**; **speculative decoding / MTP / EAGLE-3 / n-gram**; per-rank DP-attention pricing. |
| **Timing** (`spotlab/src/pricer.rs`) | AISim predictor, pinned 8d4c500a + patch A1, data `aisim-data@c231f32b`, vLLM 0.32.0. Bit-exact against AISim's own predictor. |
| **Workloads** (`spotlab-core`, `tools/adapters`) | Mooncake open loop (splice); AgentX closed-loop sessions at 128k / 262k / 1M. |
| **Environment** (`spotlab-core/src/env`, `tools/env`) | Trace replay (SkyPilot/SpotServe), fitted regime-switching model with common shocks, pluggable victim/availability/notice models, reference statistics (`spotlab-refstats`). |
| **Provider** (`spotlab-core/src/provider`, `providers/aws.toml`) | AWS: per-second billing, 60 s minimum, first-hour refund, constant spot discount, transfer pricing, evidence-based lifecycle constants. |
| **Driver and policies** (`spotlab/src/driver`, `spotlab/src/policy`) | Drain, Replay, OverprovisionFallback × `replace_at` (kill or notice); `migrate_all`, `jit_hybrid`, `admission_hybrid`, `oracle_admission`. Per-role engines; hardware derived from the catalog. |
| **Planner** (`tools/planner`) | Search v3: shapes → sizing → main. vLLM batch tiers; precision variants; per-type TP; headroom fleets; `ff_rebill`; static reduction rules; speculation and migration axes. |
| **Run outputs v1** (`spotlab/src/driver/{observe,outputs}.rs`, `tools/planner/outputs.py`, `analysis/outputs.py`) | Parquet per-request / time-series / actions tables + `outputs.json` at `spotlab-run --outputs minimal\|standard\|full` (default `standard`; not in any id). Contract: `docs/schemas.md` §6.7, `tools/common/outputs_schema.py`. Goldens (`spotlab/tests/golden/`) guard bit-identical simulation. Planner `--outputs`, `merge-runs` level upgrade, `backfill-outputs`; overhead bench `tools/bench/outputs_overhead.py` (`docs/burst.md` §4a). |
| **Analysis** (`analysis/`) | Long-horizon and first-order estimators, regret, CVaR, Pareto, recovery time, F1–F7 figures, Markdown report, TTFT-overhead sensitivity. |

**Latest work merged:**
- independent-review fixes for migration over NICs, estimate path, seq limits, speculation-aware estimates, shared-NIC pruning, spec identity;
- the cleanup pass: `spotlab-ff` became `spotlab-run --mode ff`, one-off tools went to `tools/archive/`, `build.rs` and `plan.py` were split, and `arch.md` was condensed.

## 1a. Orchestrator state, 2026-12-05 ~17:40 UTC (newest; read before §1 and §3)

**Merged on main (pushed):**
- **Cleanup pass complete:** `docs/design/cleanup.md` (waves R/P/X/M, bugs B1–B8). Its last section lists the PP seams the reviews raised.
- **PP design v6 approved** after five adversarial rounds: `docs/design/pp.md`, reviews in `docs/design/reviews/`.
- **PP package 1** (node ownership, member placement) and **PP package 2** (replica membership, `vllm_restart` baseline, `outputs.v2` for configured PP roles). Each went through review and fix rounds and passed the full gate.
- **PP1 byte-identity guard:** `tools/goldens/pp1_reference.py check tools/goldens/pp1_reference.json`, base `b6f6362` (recaptured for the legacy vLLM fixes, docs/design/reviews/legacy-vllm-fixes.md; was `14a890f`). It covers 16 CLI fixtures at three output levels plus 18 planner TOMLs and IDs. Run it on Colab with `$BURST_ENV/venv/bin/python` after building `bin/spotlab-run`. A template script is in the orchestrator scratchpad as `refcheck.sh`: set the env, link aisim, build, then check.
- **Owner decisions (8626fd5, in AGENTS.md and pp.md):**
  - Recovery strategies are compared options: (a) full-size restart; (b) SpotServe role-wide, labeled as a research system; (c) restart smaller on survivors, a stock-vLLM mechanism.
  - Mixed shapes in a role are allowed only transiently after recovery.
  - Detection delay is tunable for all roles.
  - Stage 1 plot redo is deferred.
  - Validate PP on Llama-70B first; bigger machines and models come later.

**In flight / queued:**
1. **PP package 3** (stage-event timing, AISim pp=1 pricing at T(b)/P, per-rank KV, §8.3 gate, §8.4 NIC tie). A send_later reminder fires at 18:35 UTC to start it on Codex, branch `pp-pkg3` from main. The merge DAG is `1 → 2 → 3 → §8.3 gate → 6 → 4 → 5`.
2. **Package 6, Python planner side:** a Claude Opus subagent is working in its own worktree (search `pp` axis, EP/KV-head feasibility, whole-group sizing with the reduced-ratio LCM rule, PP identity and dominance, run-config fields). Its Rust parts wait for package 3. Review its branch before merging.
3. **Legacy detection delay** (`[policy].detect_s`, default 0): queued until package 3 merges, because it needs an engine-level deferred kill. Design:
   - `kill_worker_deferred` plus `finish_removal`: the dead worker stays routable but inert until kill + d.
   - A driver `Ext::Detect` event for zero-lead kills only.
   - In-flight requests fail at the kill but reach the policy at detection. Arrivals in the window fail at detection.
   - The router choice is a sensitivity: load-aware routers send extra traffic to the dead replica.
4. **Later:**
   - packages 4 (P/D KV transport, NIXL first token) and 5 (recovery options a, b, c);
   - a simplification pass over the new PP code;
   - bigger-model enablement;
   - deferred cleanup items: done in cleanup w2 (`pp-cleanup-w2`) except OPF counting deficits by instance, which needs replica-aware deficits through `Ctx` (a PP recovery design item; `docs/design/cleanup.md`).

**Owner decisions and queue, Dec 5 evening:**
- **Fix all legacy-vs-vLLM divergences** (approved). The legacy gate found L1–L4 (`docs/design/reviews/legacy-gate-result.md`):
  - partial-block prefix publication;
  - unhashed output blocks;
  - the long-prefill threshold applied to a lone request;
  - the hit cap at prompt−1.
  
  Apply them as one batch after the PP integration merge (same files). Re-baseline the PP1 reference and goldens deliberately, with a note. Also apply the B1 flow re-arm fix (`b1-diagnosis` branch) in that window.
- **Performance engineering, two rounds** (approved; schedule once the big chunks land and before sweeps are re-run):
  1. **Behaviour-preserving speedups.** Profile `spotlab-run` and the planner. Outputs must stay byte-identical, guarded by the PP1 reference and golden checks.
  2. **Sweep efficiency.** This may change what runs, not what a run computes:
     - reuse and caching of shared runs;
     - better sharding;
     - cheaper sizing;
     - smarter search.
     
     AGENTS.md currently deprioritizes adaptive search because of noise, and requires reduction rules to be static and pre-declared. Any smarter-search proposal must respect that, or be raised to the owner as a rule change.
- **Frontier vs fixed SLO cutoff:** decided Dec 6. The frontier view is the headline. Cutoff numbers are secondary read-outs at pre-declared bars (example graphs: `docs/design/headline-examples.md`).

**Capacity:**
- Codex's 5-hour window is the bottleneck (about 2–3 big jobs per window). Weekly use was ~44% on Dec 5.
- Antigravity pools are empty until about Dec 9 (Gemini) and Dec 11 (Claude/GPT). Never buy credits.
- **Claude implementers are now allowed** (owner, Dec 5), via Agent subagents with worktree isolation; hub `claude` is read-only. Claude weekly was at 83% on Dec 5 and resets naturally Tue Dec 8 09:00 UTC. **Tell the owner when it runs out:** they will claim a weekly reset if that is well before the natural one.

**Working rules learned this week:**
- Write hub prompts with a quoted heredoc (`<<'EOF'`).
- Commit only a patch's own paths. Never commit `tools/burst/COMMIT`.
- Codex jobs can die on the 5-hour limit (`usage_limit_reached`). Salvage the worktree's `git diff`.
- Reviews: Codex read-only at high effort. For design work, iterate review and revise until approved.

## 2. Key results and where they live (`data/`, not in git; copied to the server)

| Result | Location | Headline |
|---|---|---|
| IL vs AISim consistency | `data/validation/ff-*/` (`-recheck` = current main), `data/validation/SUMMARY.md` | Within ~0.5% (most within 0.02%) on Llama-8B, Llama-70B TP4, DSV4 plain/state, AgentX matched, Qwen3-235B DPA |
| Speculative decoding vs AISim | `data/validation/ff-llama3.1-8b-h100-vllm-tp1-spec/report.md`, `ff-dsv4-flash-fp8-h200-vllm-tp4-spec/` | 100% exact (scheduling and pricing); distributional pass |
| Independent accuracy vs published benchmarks | `data/validation/benchmarks/report.md`, `results.json` | vLLM throughput median 6.9% error; TPOT ~14%; TTFT ~40% low (compute only) |
| First eviction runs (Llama-70B, 6×p5, 12 h) | `data/runs/first-eviction{,-v2}/report.md` | Independent losses are minor; correlated whole-pool losses hurt (Q −2.5 pp, TTFT p99 240 s); replacing at the notice gives +1.5 pp Q |
| P/D hand-offs over NICs | `data/runs/handoff-sanity/` | RDMA negligible; TCP single-flow 5 Gbps dominates (failure-free Q 0.812 → 0.632; with evictions 0.654 → 0.505) |
| Environment fits | `data/env/README.md`, `fit_*.json` | Per-AZ hazards 2.3 / 9.8 / 19 per instance-day; severity unidentified, so it is a sweep axis |
| Coverage | `data/coverage/coverage.md`, `long_context.json` | AISim measured to 16k prefill / 64k decode, extrapolated beyond (labeled) |
| Demo figures | `data/figures/first-eviction/` | Pipeline demo (not a sweep) |

**Caution:** "correlated shocks are what hurt" is a hypothesis from one path, not a finding. The F1/F2 sweep tests it.

## 3. Next steps, in priority order

1. **Run the F1/F2 v3 sweep on the server** (§6). It is the first real result. Spec: `experiments/f1f2_v3_llama70b_bf16.toml`. Pick the output level (`task.sh run ... --outputs L`, `docs/burst.md` §4a); the default `standard` keeps per-request and 10 s series data for later analyses.
2. **Low-hazard / event-conditioned follow-up sweep:** cheap, and its estimator bugs are fixed.
3. **Smarter migration policies** `jit_hybrid`, `admission_hybrid`, `oracle_admission` are implemented (`docs/design/migration.md` §4; readings in `spotlab/src/policy/hybrid.rs`). Next, the **F3/F4 migration and network sweep:** migrate vs recompute vs drain across hazard, NIC tier, sharing mode, notice length; Mooncake and AgentX/DeepSeek-V4.
4. **DeepSeek-V4 aggregated sweep** (~171 CPU-h, recommended next compute). FP8-dynamic Llama as a separate later experiment.
5. **Paused designs.** These need adversarial review, then implementation:
   - **PP over small instances:** now in progress (see §1a).
     - **On the timeline (user, 2026-12-04: PP and big models are important):** SpotServe-style re-parallelization of survivors, as a recovery policy that ships with PP and with multi-instance large-model replicas, plus serving from degraded fleets. Motivation: a broken multi-instance replica leaves billed instances idle for hours, which can move average cost per request. Not needed for single-instance replicas, which current shapes are.
   - **AWS pricing accuracy** (not started): spot price history, Capacity Blocks, Savings Plans, network burst-credit token bucket (the user approved modeling it), storage and transfer.
   - **Frontier mode:** designed and implemented (`docs/design/frontier.md`; load-sweep planner stage and fixed_concurrency). Spec: `experiments/frontier_llama70b_bf16.toml`. The sweep has not been run yet. Frontiers run alongside the q_min-constrained objective (arch.md §7), which also drives headroom sizing. Frontiers are the headline (owner decision, Dec 6); the q_min objective still drives headroom sizing and gives the secondary cutoff read-outs. Run it after the Dec 5 analysis-audit fixes (`docs/design/reviews/results-audit-dec5.md`).
   - **Prefill CP:** `docs/design/cp.md`, draft. Recommendation: defer, since it only runs on Hopper and is MLA-only in vLLM.
6. **Stretch:**
   - heterogeneous P/D experiments (the mechanism exists);
   - peer weight loading;
   - KV tiers with survival semantics (needs the IL fix where a killed worker's stores keep their contents, in `retire_worker`);
   - two-zone placement.
7. **End of project:**
   - write the report;
   - rewrite `README.md` (it's still Inference Lab's), keeping upstream attribution.

## 4. Build and environment from a clean checkout

**Toolchain used here:**
- Rust stable 1.99.1 (cargo 1.99.1);
- sccache 0.20.1;
- Python 3.12.3;
- git.

**Steps:**

```bash
git clone git@github.com:generic-account/spot-lab.git && cd spot-lab
tools/fetch_aisim.sh                       # clones AISim @8d4c500a into third_party/aisim and applies patches/aisim-A1.patch
cargo install sccache --locked             # once; ~5-10 min
python3.12 -m venv .venvs/tools && .venvs/tools/bin/pip install -r tools/env-setup/requirements-tools.txt
# optional, only for validation / spec compilation:
python3.12 -m venv .venvs/aisim && .venvs/aisim/bin/pip install -r tools/env-setup/requirements-aisim.txt
.venvs/aisim/bin/pip install <aisim wheel>     # copied to ~/incoming/spot-lab/data/wheels/ (see §8), or rebuild:
#   cd third_party/aisim/python/aisim && CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 maturin build --release   (~41 min, 2.6 GB RSS)
tools/cargo_shared.sh build --profile sim -p spotlab --bin spotlab-run --bin spotlab-refstats   # binaries land in ./bin/
# then place data/ (see §8): mv ~/incoming/spot-lab/data/data ./data   (or rsync it in)
```

**About the build:**
- `tools/cargo_shared.sh` sets `CARGO_TARGET_DIR=<worktree>/target-sim`, `RUSTC_WRAPPER=sccache` with `SCCACHE_DIR=<main checkout>/.sccache` (30 G), `-j 2`, `--profile sim`, and at most 2 concurrent cargo runs. It always copies binaries to `<worktree>/bin/`.
- Run binaries from `bin/`.
- After merging Rust changes, rebuild `bin/`: the Python end-to-end tests call `bin/spotlab-run`.

**Build times on this machine** (laptop, §7):

| Build | Time |
|---|---|
| Cold, empty sccache | 8 min |
| Warm sccache, new worktree | ~5 min |
| Incremental, one crate | ~30 s |
| AISim wheel | ~41 min |

## 5. Tests, calibrations and validation

**Tests** (all green at hand-off):

```bash
tools/cargo_shared.sh test --profile sim -p inference-lab -p spotlab-core -p spotlab                # ~5-10 min on this laptop
tools/cargo_shared.sh test --profile sim -p spotlab --no-default-features                           # without AISim
.venvs/tools/bin/python -m pytest -q tools/tests analysis/tests                                      # ~3 min, ~180 tests
```

**Consistency vs AISim (validation):**
- **Tools:** `tools/validation/` (`mk_params.py`, `run_ff.sh`, `ff_compare.py prepare|join`; `bases/*.json`), with `bin/spotlab-run --mode ff <ff.toml> <out>` on the IL side and AISim replay in `.venvs/aisim` on the other.
- **Outputs:** `comparison.json` / `comparison.md`, with per-metric (IL − AISim)/AISim mean / p99 and exact-match fractions. Tolerance in use: aggregates within ~0.1–0.5%.
- **Speculative decoding:** `tools/validation/spec_dist.py` runs the distributional check.

**Other tooling:**
- **Independent benchmarks:** `tools/validation/bench/bench.py prepare|run|collect` (`points.json`).
- **Environment fitting:** `tools/env/` (outputs `data/env/fit_*.json`).
- **Coverage:** `tools/coverage/`.

**Calibration:** none to fit. Timing is AISim's predictor. The planner's `calibrate` command measures *sim wall seconds per simulated hour* for budgeting.

## 6. Experiment sweeps

- **Flow:** TOML spec (experiment.v3, `docs/schemas.md` §5.1) → planner → parallel runner → ledger → estimators → report/figures.
- **Authoritative commands:** the header of each spec. For `experiments/f1f2_v3_llama70b_bf16.toml`:

```bash
P=data/runs/f1f2-v3
python -m tools.planner plan experiments/f1f2_v3_llama70b_bf16.toml --out $P/plan --stage shapes ...   # see file header for --timing-dir/--systems
python -m tools.planner size experiments/f1f2_v3_llama70b_bf16.toml --out $P/plan --runs $P/runs ...  # writes sizing.json (pinned to commit + spotlab-run sha256)
python -m tools.planner plan experiments/f1f2_v3_llama70b_bf16.toml --out $P/plan --stage main --sizing $P/plan/sizing.json ...
setsid nohup .venvs/tools/bin/python -m tools.planner run $P/plan --runs $P/runs --workers 6 > $P/run.log 2>&1 < /dev/null &   # resumable
python -m analysis report  $P/runs --plan $P/plan --out $P/report   # Markdown + CSV (regret, f1_envelope, ...)
python -m analysis figures $P/runs --plan $P/plan --out $P/figs     # F1–F7 PDF/PNG + provenance JSON
```

- **q_min** comes from the plan's spec (`[timeouts] q_min`, 0.95 for v3), else its `sizing.json`; the CLI prints the source. An explicit `--q-min` that differs is recorded as an override in the report and figure provenance.
- **`--plan`** joins the report to the plan: selections and rankings use each cell's planned candidate universe and complete, seed-matched replications only. Results without the join, or with incomplete coverage, are labeled `exploratory`.

**Parameters:**
- Llama-3.1-70B BF16, 8 instance types giving 9 feasible shapes;
- hazards {3, 10, 30} per instance-day, headline 10;
- 2 selection + 2 held-out seeds;
- headroom {+0, +1, +2};
- policies: full axis at the headline cell, `drain@notice` and OPF elsewhere;
- ff_rebill on.

**Expected runtime:**
- ~178 CPU-h (estimate);
- ~13 simulated horizon-hours per run at ~15 s per simulated hour (pilot range 12–28 s on this laptop under load);
- about 30 h wall at 6 workers on a comparable 8-core machine.

**Run caveats:**
- Re-plan on the server: plans embed absolute paths.
- Re-size after any code change: `plan --stage main` refuses a `sizing.json` from a different commit or binary.
- Detached launches may need user permission.

**How results are compared:**
- c_A (the failure-agnostic choice) vs c_F (the failure-aware one) on held-out seeds gives **regret**.
- Break-even uses envelopes chosen on selection reps and evaluated on held-out reps.
- Everything is per variant class (BF16 vs FP8 reported separately).
- Labels: `measured_frac`, first-order vs direct, headroom-boundary flags.

## 7. Machine used for all timings here

| | |
|---|---|
| CPU | Intel Core i7-8650U (4 cores / 8 threads, 1.9 GHz base, 4.2 GHz boost) |
| RAM | 15 GiB |
| OS | Pop!_OS (Linux) |

The machine was often co-loaded, at load average 4–12, so the server's timings may be faster.

## 8. Data not in git

Copied to the server at `~/incoming/spot-lab/data/` and checked with `MANIFEST.sha256`.

| Path | Size | What | Regenerable? |
|---|---|---|---|
| `data/vendor/` | ~600 MB | AISim op-latency data cache (`aisim_data_cache`), compiled systems, EAGLE-3 draft config | Re-downloadable (pinned dataset), slow |
| `data/coverage/` | 42 MB | AISim coverage report and long-context data | Yes (`tools/coverage`, hours) |
| `data/workloads/` | 10 MB | Mooncake / AgentX lowered workloads | Yes, from `data/raw` with `tools/adapters` |
| `data/env/` | <1 MB | Eviction-model fits and stats | Yes, from `data/raw` with `tools/env` |
| `data/timing/` | small | Compiled AISim specs (`specs/<sha>.bin`) | Yes, `tools/aisim_probe/compile_spec.py` |
| `data/lifecycle/` | small | Evidence-based startup constants | Hand-curated; keep |
| `data/validation/` | ~1.7 GB | All consistency, spec and benchmark runs and reports | Yes, but hours of compute |
| `data/runs/` | ~190 MB | first-eviction, handoff-sanity, pilot, f1f2 v2 plan | Yes (compute) |
| `data/reference/` | 140 MB | AISim reference runs | Yes (compute) |
| `data/figures/` | 2 MB | Demo figures | Yes |
| `data/raw/` | ~1.8 GB | Source traces (AgentX, Mooncake, SkyPilot, SpotServe), AWS docs/prices, reviewed vLLM sources | Re-downloadable; keep |
| `.venvs/wheels/` (copied as `wheels/`) | 14 MB | AISim Python wheel + constraints | Rebuild ~41 min |

**Not copied (cheap to regenerate):**
- `target-sim/`, `.sccache/` (rebuild);
- `.venvs/` (pip install);
- `third_party/aisim` (`tools/fetch_aisim.sh`);
- `bin/` (build);
- `.claude/worktrees/` (old agent worktrees; their branches are pushed).

## 9. Known issues

- **TTFT is optimistic** (compute only). Use the `--ttft-overhead-s` sensitivity (0, 0.3).
- **Absolute costs:** ±7–20% (vLLM-class); lead with relative comparisons.
- **IL caches only prompt blocks** (output blocks aren't hashed). This gives small divergence from AISim under KV pressure.
- **Closed-loop zero-gap successors** start one step later than in AISim. Kept on purpose, since it reflects the client round-trip; labeled.
- **F1 figure** isn't yet on the selection/held-out envelope rule (the CSV is).
- **P/D weight-source rate:** one rate for both roles.
- **migrate_all output-length survival** isn't yet fitted on the selection seeds; session workloads get an empty sample.
- **MLA KV replication across TP** isn't modeled: DeepSeek-V4 migration and hand-off bytes are lower bounds.
- **sccache misses for workspace crates** in each new worktree, because the cache key includes the path (~5 min first build).
- **Pending user decisions:**
  - compute budget beyond F1/F2 v3;
  - whether to build CP (recommended: defer).

## 10. Credentials needed (names only)

- **GitHub SSH key** with push access to `generic-account/spot-lab` (private). Pushing branches and main is allowed; no tags or releases unless asked.
- **Optional:** a Hugging Face token, only to re-fetch gated model configs or draft checkpoints (the EAGLE-3 config is already in `data/vendor/eagle3`).
- **No AWS credentials:** prices and catalogs are static files (`providers/aws.toml`, `data/raw/aws*`).
