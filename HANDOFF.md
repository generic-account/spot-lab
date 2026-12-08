# HANDOFF: SpotLab (state as of 2026-12-07)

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

## 1. Current state (as of 2026-12-07)

**The simulator is done.** Main is converged and green, and everything below is merged and pushed unless it says otherwise.

- **Final gate passed on `3e79f7d`** (fin-recov): Rust and Python suites green, and AISim consistency unchanged across the 52 validation cases. The last simulator merge, fin-recov2 (`1e1c6ea`, review fixes), then passed its suite (Rust 1197, pytest 1095) with no golden moved and the PP1 guard matching.
- **Performance round 1 is complete:** R1-0, R1-1, R1-3, R1-K and R1-2 merged, per-item quick-gate measurements, each vs its own base (ff_q / lh_q Ir): R1-0 −5.8/−5.2%, R1-1 −12.5/−15.0%, R1-3 −5.9/−1.2%, R1-K −16.8/−24.0%, R1-2 −7.4/−11.1%; the combined effect was not measured (the survey's §3.3 estimate is ~1.7–2x for f1f2-style runs). A Codex review found no output change. The owner ended performance work: there is no round 2.
- **No sweep has been run on the current engine.** Sweeps and figures are next (§3).
- **Known minor risks** (accepted, not fixed):
  - Under `detect_s` > 0, a replica that stops inside the detection window can show its new execution's seat vacant before detection (arch.md §8.9, "Hidden kills of staged seats").
  - The zone grouping of the `replicas_standby` gauge has no multi-zone fixture (runs are single-zone today).

| Layer | State |
|---|---|
| **Engine** (`src/`, IL fork) | Patches 1–8, 10–17 and 2b; table in arch.md §11.2. **Converged** (merged Dec 7, `d29cf8a`; `docs/design/convergence.md` with its "As built" deviations): one batch executor per replica leader for every width (`BatchPipe` in `src/simulation/engine/pipe.rs`; P = 1 is the one-stage case, outputs commit at batch retirement) and one scheduler path. P/D hand-off connector (`[engine].handoff_connector`: `nixl` default at every width, `first_token_with_kv` opt-in); StepPricer; driver-owned flows over node NICs; class-aware network sharing (`max_min` default, `weighted`, `strict_priority`, `edf_within_class`); cancel; committed tokens; vLLM preemption/resume; DeepSeek-V4 boundary state; per-pool P/D schedulers; NIC hand-off records and caps; decode KV migration; speculative decoding / MTP / EAGLE-3 / n-gram; per-rank DP-attention pricing; multi-instance PP replicas (stage-event timing, sync V1 and async V2 runners, per-stage layer ownership and KV layouts, layered NIXL hand-off and PP→PP KV transport); deferred kills for detection delay; the vLLM 0.32 KV rules (partial-block publication, hashed output blocks, the long-prefill threshold, the hit cap, duplicate physical copies); NIC token-bucket events in `Flows` (patch 18, not wired into the driver). |
| **Timing** (`spotlab/src/pricer.rs`) | AISim predictor, pinned 8d4c500a + patches A1 and A4, data `aisim-data@c231f32b`, vLLM 0.32.0. Bit-exact against AISim's own predictor; an exact memo of non-CP passes sits in front of it (perf R1-1). A4 (MLA mixed-pass routing) is applied by `tools/fetch_aisim.sh`. Validation records: two stale DSV4 cases were refreshed on Dec 7 (`docs/validation-recheck-dec6.md`, "Refreshed cases"). |
| **Workloads** (`spotlab-core`, `tools/adapters`) | Mooncake open loop (splice); AgentX closed-loop sessions at 128k / 262k / 1M. |
| **Environment** (`spotlab-core/src/env`, `tools/env`) | Trace replay (SkyPilot/SpotServe), fitted regime-switching model with common shocks, pluggable victim/availability/notice models, reference statistics (`spotlab-refstats`). **Availability model:** trace-fitted launch-unavailability windows with a nested scale bracket, refused launches, overprovision-and-fallback obligations and rebalance (`docs/design/availability.md`; fit tool `tools/env/fit_availability.py`; analysis rules in `analysis/avail_*.py`); its round-3 driver tests run on the converged API. No availability experiment has been run. **Multi-zone:** MZ0 + C1 merged (provider transfer terms and latencies, the run.v3 multi-zone config and identity, a pure placement resolver; `docs/design/multizone.md`). Runs still place every fleet in one zone: the remaining packages (fleet wiring C2, IL zone paths C3, the environment packages C4–C6, VAL, planner and experiment) are deferred (§3). |
| **Provider and pricing** (`spotlab-core/src/provider`, `providers/aws.toml`) | **AWS is the only provider** (owner, Dec 7). Per-second billing, 60 s minimum, first-hour refund, constant spot discount, transfer pricing (multi-zone terms since MZ0), evidence-based lifecycle constants, `on_demand_guaranteed`. Merged from the pricing design: price ingestion, the provider audit, trace pricing with its clocks and kill-cause plumbing, planner start selection and the legacy dominance guard, the run.v3 input identity (ID0, `0207e9c`; `spotlab-run identity`), and token-bucket events inside IL. Not built: price-cap kills, commitments, reservations, driver wiring of buckets. The terms-only GCP / Azure / Nebius providers are deferred; their design stays in `docs/design/pricing-providers.md` Part B and `providers_audit.md`. |
| **Driver and policies** (`spotlab/src/driver`, `spotlab/src/policy`) | One replica runtime for every width (`driver/runtime.rs`, `ReplicaRuntime`), one loss → detection → policy pipeline (`driver/loss.rs`, `LossPipeline`) and `ControllerView` (`driver/view.rs`, hides undetected losses, including kills of staged seats). Replica states `serving`, `reconfiguring`, `orphaned` and the terminal `retired` (`Ctx::retire_replica`, used by OPF's make-before-break swap). Staged replacements load before the cutover; an instance keeps one weight-load record per load plan, so concurrent loads on one instance coexist. Policies are replica-keyed (`on_member_notice`, `on_replica_lost` with `ReplicaLost`, `on_replica_ready`, `on_replica_drained`, `on_timer`, `on_action`; membership changes through `reconfigure(Plan)`; built by `policy::build`): drain (alias `vllm_restart`), replay, overprovision_fallback × `replace_at` (kill or notice); `migrate_all`, `jit_hybrid`, `admission_hybrid`, `oracle_admission`. The legacy instance-keyed policies and `spotlab_core::legacy` are deleted. Per-role engines; hardware derived from the catalog. Detection delay: one `[policy].detect_s` for every role (`pp_detect_s` is an alias). **PP recovery options:** (a) `vllm_restart`, (c) `pp_shrink_restart`, (b) `pp_spotserve` (research-labelled, serialized cutover; round-3 fixes merged Dec 6, `e0d595b`). Migration, hybrid and OPF policies are width-generic and accepted on PP roles but untested there. |
| **Planner** (`tools/planner`) | Search v3: shapes → sizing → main. vLLM batch tiers; precision variants; per-type TP and PP; headroom fleets sized in whole placement groups; `ff_rebill`; static reduction rules; speculation and migration axes; frontier (load-sweep) stage; availability axes. PP feasibility covers stage memory at full `max_seq_len`, EP and KV-head rules, and stage-local coverage. |
| **PP models** (`docs/design/pp.md`, `pp-big-models.md`, `pp-exp1.md`) | Llama-70B on small instances, Llama-405B (BF16 headline, FP8 sensitivity) and Qwen3-235B (EP inside stages). Validated by the stage-event gate, the PP1 byte-identity guard, a pass replay (19 saturated runs agree exactly) and the scripted-eviction ladder. No real-hardware PP measurement yet. The first PP experiment (`pp-exp1`) has its ladder done and its sweep not run. |
| **Run outputs** (`spotlab/src/driver/{observe,outputs,passes}.rs`, `tools/planner/outputs.py`, `analysis/outputs.py`) | `outputs.v3` for every run: Parquet per-request / time-series / actions / `replica_events` tables, `summary.replicas.<role>` and (with `detect_s` > 0) `summary.detection`, plus `outputs.json`, at `spotlab-run --outputs minimal\|standard\|full` (default `standard`; not in any id). `--passes` adds per-pass tables at every width (`passes`, `pass_entries`, `pass_stages`). Analysis still reads on-disk `outputs.v1` / `outputs.v2` directories in the v3 shape. Contract: `docs/schemas.md` §6.7, `tools/common/outputs_schema.py`. Goldens (`spotlab/tests/golden/`) guard bit-identical simulation; re-baselined for the convergence (`fc0afd9`, one reason per fixture in its commit message). Planner `--outputs`, `merge-runs` level upgrade, `backfill-outputs`; overhead bench `tools/bench/outputs_overhead.py` (`docs/burst.md` §4a). |
| **Analysis** (`analysis/`) | Long-horizon and first-order estimators, regret, CVaR, Pareto, recovery time, F1–F7 figures, Markdown report, TTFT-overhead sensitivity, availability and PP analyses (`avail_*`, `pp_exp`, `pp_ladder`). Event-aligned plots carry the last level to the window end (drained runs). The headline figure set is specified in `docs/design/figures-headline.md`, with layout prototypes in `docs/design/fig-prototypes/` (merged; a proposal for the owner). |
| **Context parallelism** (`docs/design/cp.md`) | The first slice's groundwork is merged (AISim A4, Kimi-K2.5 artifacts, `cp_support` loaders, exact per-row CP pricing, DP pass reporting). The rest is parked (owner, Dec 6). |
| **Performance** (`docs/design/perf-survey.md`, `docs/design/perf-survey-r2.md`) | **Done** (owner ended perf work, Dec 7). Round 1 merged R1-0 (the convergence P = 1 regression: allocation-free pool check, one fence query per step), R1-1 (exact pass memo in front of AISim), R1-2 (request-id index on `FxHashMap`), R1-K (KV radix: inline first copy, one lookup per release, HBM residency bitset, LRU free queue) and R1-3 (observer per-event work): per-item quick-gate measurements, each vs its own base (ff_q / lh_q Ir): R1-0 −5.8/−5.2%, R1-1 −12.5/−15.0%, R1-3 −5.9/−1.2%, R1-K −16.8/−24.0%, R1-2 −7.4/−11.1%; the combined effect was not measured (the survey's §3.3 estimate is ~1.7–2x for f1f2-style runs). Every item is behaviour-preserving, guarded by the goldens and the PP1 reference; Codex found no output change. R1-9 (LTO/PGO) and round 2 are not planned. |

**Gates and guards** (only if the engine changes again):
- **Gates on burst workers:** `tools/burst/gates/README.md` (`quick`, `qperf`, `final`, `full` grids: suite, callgrind instruction counts, AISim consistency join).
- **PP1 byte-identity:** `tools/goldens/pp1_reference.py check tools/goldens/pp1_reference.json`, base `b501d60`. It covers 16 CLI fixtures at three output levels plus 18 planner TOMLs and IDs. Run it on a burst worker with `$BURST_ENV/venv/bin/python` after building `bin/spotlab-run` (on a worker, `bash tools/burst/task.sh test-py --co -q tools/tests/__no_such_test__.py` builds `bin/` without running tests). It was recaptured on Dec 7 after the convergence and the PP1 recheck fixes; every difference against the previous base `b6f6362` is attributed in `docs/design/convergence.md` "As built".
- **Goldens:** `spotlab/tests/golden.rs::golden_reproduces`.
- **PP gates:** the stage-event gate and the ladder (`docs/design/reviews/pp-gate-result.md`, `pp-exp1.md` §7).
- **AISim consistency:** the IL side of the 52 request-form validation cases (`tools/burst/validation_recheck.sh`; `docs/validation-recheck-dec6.md`).

**Owner decisions on record:**
- **Dec 7:**
  - **AWS is the only provider.** GCP, Azure and Nebius are deferred; their designs stay.
  - **Multi-zone stops after MZ0 + C1.** The rest (C2–C6, VAL, planner, experiment) is deferred, not cancelled; `docs/design/multizone.md` keeps its design.
  - **No further performance work.** Round 1 is the last.
  - **Order of work:** finishing items (done) and performance (done), then the sweeps, with the load frontier as the headline. The figure spec is `docs/design/figures-headline.md`.
- **Headline = load frontier** (Dec 6). Cutoff numbers are secondary read-outs at pre-declared bars (example graphs: `docs/design/headline-examples.md`). The q_min objective still drives headroom sizing. Keep the stage-1 (br-stage1) results.
- **Recovery strategies are compared options** (Dec 5): (a) full-size restart, (b) SpotServe-style role-wide re-shard, labeled a research system, (c) restart smaller on survivors. Mixed shapes in a role only transiently after recovery. Detection delay is tunable for all roles. Validate PP on Llama-70B first, then bigger models.
- **Age-dependent hazard** (env-spothedge change 4) is not approved.
- **Context parallelism:** slice-1 groundwork merged, the rest parked.
- **Legacy-vs-vLLM divergences fixed** (L1–L4, B1; done Dec 5–6).
- **Performance engineering before sweeps** (Dec 5; ended after round 1 on Dec 7). AGENTS.md deprioritizes adaptive search because of noise and requires reduction rules to be static and pre-declared. Any smarter-search proposal must respect that or go to the owner as a rule change.
- Stage-1 plot redo stays deferred.

**Capacity (as of Dec 5; recheck):**
- Codex's 5-hour window is the bottleneck (about 2–3 big jobs per window). Weekly use was ~44% on Dec 5.
- Antigravity pools are empty until about Dec 9 (Gemini) and Dec 11 (Claude/GPT). Never buy credits.
- **Claude implementers are allowed** (owner, Dec 5), via Agent subagents with worktree isolation; hub `claude` is read-only. Claude weekly was at 83% on Dec 5 and resets naturally Tue Dec 8 09:00 UTC. **Tell the owner when it runs out:** they will claim a weekly reset if that is well before the natural one.

**Working rules learned this week:**
- Write hub prompts with a quoted heredoc (`<<'EOF'`).
- Commit only a patch's own paths. Never commit `tools/burst/COMMIT`.
- Codex jobs can die on the 5-hour limit (`usage_limit_reached`). Salvage the worktree's `git diff`.
- Reviews: Codex read-only at high effort. For design work, iterate review and revise until approved.

## 2. Key results and where they live (`data/`, not in git; copied to the server)

| Result | Location | Headline |
|---|---|---|
| IL vs AISim consistency | `data/validation/ff-*/` (`-recheck` = rechecked on main), `data/validation/SUMMARY.md`; Dec 6 recheck and Dec 7 refresh in `docs/validation-recheck-dec6.md` | Within ~0.5% (most within 0.02%) on Llama-8B, Llama-70B TP4, DSV4 plain/state, AgentX matched, Qwen3-235B DPA; DSV4 `d3-retain0` bit-exact since the Dec 7 refresh. Known gaps: AgentX x0/x1/x3/x4 (workload lowering) |
| Speculative decoding vs AISim | `data/validation/ff-llama3.1-8b-h100-vllm-tp1-spec/report.md`, `ff-dsv4-flash-fp8-h200-vllm-tp4-spec/` | 100% exact (scheduling and pricing); distributional pass |
| Independent accuracy vs published benchmarks | `data/validation/benchmarks/report.md`, `results.json` | vLLM throughput median 6.9% error; TPOT ~14%; TTFT ~40% low (compute only) |
| First eviction runs (Llama-70B, 6×p5, 12 h) | `data/runs/first-eviction{,-v2}/report.md` | Independent losses are minor; correlated whole-pool losses hurt (Q −2.5 pp, TTFT p99 240 s); replacing at the notice gives +1.5 pp Q |
| P/D hand-offs over NICs | `data/runs/handoff-sanity/` | RDMA negligible; TCP single-flow 5 Gbps dominates (failure-free Q 0.812 → 0.632; with evictions 0.654 → 0.505) |
| Environment fits | `data/env/README.md`, `fit_*.json` | Per-AZ hazards 2.3 / 9.8 / 19 per instance-day; severity unidentified, so it is a sweep axis |
| Coverage | `data/coverage/coverage.md`, `long_context.json` | AISim measured to 16k prefill / 64k decode, extrapolated beyond (labeled) |
| Demo figures | `data/figures/first-eviction/` | Pipeline demo (not a sweep) |

**Caution:** "correlated shocks are what hurt" is a hypothesis from one path, not a finding. The F1/F2 sweep tests it.

## 3. Next steps, in priority order (owner's plan, Dec 7)

The simulator is done (§1). Finishing items and performance are closed; the owner decided on Dec 7: AWS only, multi-zone deferred after MZ0 + C1, no further performance work.

1. **Sweeps plus figures: discuss the plan with the owner first.** Sweeps run on burst workers (`docs/burst.md`); the headline is the load frontier.
   - **Figure spec:** `docs/design/figures-headline.md`, with layout prototypes in `docs/design/fig-prototypes/`.
   - **Frontier sweep:** `experiments/frontier_llama70b_bf16.toml` (`docs/design/frontier.md`). The q_min objective still drives headroom sizing and gives the secondary cutoff read-outs.
   - **F1/F2 v3 sweep** (§6): `experiments/f1f2_v3_llama70b_bf16.toml`. Pick the output level (`task.sh run ... --outputs L`, `docs/burst.md` §4a); the default `standard` keeps per-request and 10 s series data for later analyses. It tests the "correlated shocks hurt" hypothesis.
   - **Low-hazard / event-conditioned follow-up:** cheap, and its estimator bugs are fixed.
   - **F3/F4 migration and network sweep:** migrate vs recompute vs drain across hazard, NIC tier, sharing mode, notice length; Mooncake and AgentX/DeepSeek-V4. The smarter migration policies `jit_hybrid`, `admission_hybrid`, `oracle_admission` are implemented (`docs/design/migration.md` §4).
   - **PP experiment 1** (`docs/design/pp-exp1.md`; Llama-70B on cheap PP replicas vs single instances, with detection-delay sensitivity). Its ladder passed.
   - **Big-model PP arms** (`pp-big-models.md` §6 lists the ready shapes) and the **DeepSeek-V4 aggregated sweep** (~171 CPU-h). FP8-dynamic Llama is a separate later experiment.
   - **Availability:** the Stage-1 experiment (br-stage1; kept per the owner) is in `experiments/avail_bracket/` (specs, `RUNBOOK.md`, curve scripts); its results (7.3 GB, gitignored) are in `data/runs/avail-bracket/` (the runbook's `R=results/avail-bracket` points there now). The model's pre-declared runs and decision rule are in `availability.md` §6.
   - **Gates** for any engine change made along the way: `tools/burst/gates/README.md`.
2. **Real-hardware PP test on AWS.** It would give the first independent check of PP timing and recovery. Needs the owner's spend confirmation first.
3. **Then the report and README.**
   - Write the report (window Dec 4–11; the owner does not want the deadline to drive scope).
   - Rewrite `README.md` (it is still Inference Lab's), keeping upstream attribution.

**Deferred (designs kept; schedule only if the owner asks):**
- **Multi-zone after MZ0 + C1:** fleet wiring (C2) and IL zone paths (C3); the environment packages C4–C6 (regional correlation and region-coupled availability, refstats collectors, the wipe and regional fits) and their validation (VAL); the planner axis and the experiment. Design: `docs/design/multizone.md` §6, `docs/design/env-spothedge.md` §6.
- **Terms-only GCP, Azure and Nebius providers** on the run.v3 identity: `docs/design/pricing-providers.md` Part B, `providers_audit.md`.
- **AWS pricing beyond what is merged** (price-cap kills, commitments, reservations, bucket wiring): `pricing-providers.md`.
- **Prefill and decode CP:** groundwork merged, the rest parked. CP is Hopper-only and MLA-only in vLLM.
- **Stage-1 plot redo.**
- **Performance round 2** (sweep efficiency; `docs/design/perf-survey-r2.md` §4) and R1-9 (LTO/PGO): ended by the owner (Dec 7).
- **Re-parallelization and degraded fleets** beyond the SpotServe-style policy.
- **Heterogeneous P/D experiments:** the mechanism exists; no experiment planned.

**Not approved:** an age-dependent hazard (env-spothedge change 4).

## 4. Build and environment from a clean checkout

**Toolchain used here:**
- Rust stable 1.99.1 (cargo 1.99.1);
- sccache 0.20.1;
- Python 3.12.3;
- git.

**Steps:**

```bash
git clone git@github.com:generic-account/spot-lab.git && cd spot-lab
tools/fetch_aisim.sh                       # clones AISim @8d4c500a into third_party/aisim and applies patches/aisim-A1.patch and aisim-A4.patch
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
.venvs/tools/bin/python -m pytest -q tools/tests analysis/tests                                      # ~1,000 tests (Dec 6 gate: 1,014 passed, 13 skipped); heavy, so on burst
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
- **Validation records predate the Dec 5–6 KV fixes.** `data/validation/` (IL vs AISim, Dec 3–4) was rechecked on main on Dec 6 (no timing change; `docs/validation-recheck-dec6.md`) and its two stale DSV4 cases were refreshed on Dec 7. AISim's own A4 replay is still unrun (its cgroup guard fails on Colab).
- **PP has no real-hardware check** (arch.md §13). The gate, pass replay and ladder test implementation consistency, not accuracy. The `pp_spotserve` policy is research-labelled (serialized cutover).
- **PP replay scope:** it covers one fixed-width sync V1 replica in failure-free runs only (`pp-big-models.md` §5).
- **Closed-loop zero-gap successors** start one step later than in AISim. Kept on purpose, since it reflects the client round-trip; labeled.
- **F1 figure** isn't yet on the selection/held-out envelope rule (the CSV is).
- **P/D weight-source rate:** one rate for both roles.
- **migrate_all output-length survival** isn't yet fitted on the selection seeds; session workloads get an empty sample.
- **MLA KV replication across TP** isn't modeled: DeepSeek-V4 migration and hand-off bytes are lower bounds.
- **sccache misses for workspace crates** in each new worktree, because the cache key includes the path (~5 min first build).
- **Pending user decisions:**
  - spend confirmation for the real-hardware PP test on AWS;
  - compute budget beyond F1/F2 v3 and the frontier sweep;
  - whether any further AWS pricing work (price-cap kills, commitments, reservations) is wanted before the report.

## 10. Credentials needed (names only)

- **GitHub SSH key** with push access to `generic-account/spot-lab` (private). Pushing branches and main is allowed; no tags or releases unless asked.
- **Optional:** a Hugging Face token, only to re-fetch gated model configs or draft checkpoints (the EAGLE-3 config is already in `data/vendor/eagle3`).
- **No AWS credentials:** prices and catalogs are static files (`providers/aws.toml`, `data/raw/aws*`).
