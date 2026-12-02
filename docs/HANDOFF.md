# Hand-off: state as of 2026-12-02

Read `CLAUDE.md` first: it covers how the user wants work run, and the binding scope decisions. This file covers what exists, what's open, and how to run the sweeps.

## 1. What is built and validated

| Layer | State |
|---|---|
| **Engine:** Inference Lab fork (`src/`) | Patches 1–8, 10–16 and 2b (table in arch.md §11.2). P/D first-token-with-KV; StepPricer hook; driver-owned flows over node NICs (patch 4) with class-aware sharing modes (7); cancel; committed tokens; vLLM preemption/resume; DeepSeek-V4 boundary state; per-pool P/D schedulers; NIC hand-off records and caps (15); decode migration (8); speculative decoding/MTP (16); per-rank DP-attention pricing (2b). |
| **Timing:** AISim pricer | Bit-exact against AISim's predictor. IL-vs-AISim consistency within about 0.5% on Llama-8B, Llama-70B TP4, DeepSeek-V4 (plain and state, Mooncake and AgentX) and Qwen3-235B DP-attention. Speculative: scheduling-exact and pricing-exact, plus a distributional pass. |
| **Independent accuracy** | `data/validation/benchmarks/report.md`: 81 published points. vLLM throughput median error 6.9%; TPOT about 14%; TTFT about 40% low (compute only). |
| **Workloads** | Mooncake open loop (splice); AgentX closed-loop sessions (128k/262k/1M), faithful to the trace. |
| **Environment** | Trace replay (SkyPilot/SpotServe), fitted regime-switching model with common shocks, pluggable victim/availability/notice models, reference statistics. |
| **Provider** | AWS: per-second billing, 60 s minimum, first-hour refund, constant spot discount, transfer pricing (including migrated and cancelled bytes), lifecycle constants. |
| **Driver and policies** | Drain / Replay / OverprovisionFallback × `replace_at` kill or notice; `migrate_all`. Per-role engines; hardware derived from the catalog. |
| **Planner** | Search v3: shapes → sizing → main; vLLM batch tiers; precision variants; per-type TP; headroom fleets; `ff_rebill`; static reduction rules. Run with `--mode ff` for validation. |
| **Analysis** | Long-horizon and first-order estimators, regret, CVaR, Pareto, recovery time, F1–F7 figures, Markdown report, TTFT-overhead sensitivity. |

**Tests:** all green on main at hand-off (Rust: inference-lab, spotlab with and without aisim, spotlab-core; Python: tools and analysis).

**Before hand-off,** a fix batch for an independent review's findings (planner spec identity, migration flows over NICs, estimate path, seq limits, speculation-aware estimates, shared-NIC pruning) and a re-check of validation drift were merged. See the git log and that agent's notes.

## 2. Immediate next step: the F1/F2 v3 sweep (on the server)

- **Spec:** `experiments/f1f2_v3_llama70b_bf16.toml`.
- **What it covers:**
  - Llama-3.1-70B BF16;
  - 8 instance types (p5, p5en, g6e.12/24/48xl, g7e.12/24/48xl), giving 9 feasible shapes;
  - hazards {3, 10, 30}/day, headline 10;
  - 2 selection + 2 held-out seeds;
  - all levers on.
- **Budget:** about 178 CPU-h (estimate). At about 6 workers, roughly 30 h wall.
- **Run it in stages.** The command header in the experiment file is authoritative.

  ```
  python -m tools.planner plan  experiments/f1f2_v3_llama70b_bf16.toml --stage shapes --out <D>/plan ...
  python -m tools.planner size  experiments/f1f2_v3_llama70b_bf16.toml --out <D>/plan --runs <D>/runs ...   # writes sizing.json
  python -m tools.planner plan  experiments/f1f2_v3_llama70b_bf16.toml --stage main --sizing <D>/plan/sizing.json --out <D>/plan ...
  python -m tools.planner run   <D>/plan --runs <D>/runs --workers N            # detached: setsid nohup … (may need user permission)
  python -m analysis report  <D>/runs --out <D>/report
  python -m analysis figures <D>/runs --out <D>/figs
  ```

- **`sizing.json` is pinned to the commit and the `spotlab-run` binary.** Do sizing on the server with the final binary; re-size after any code change.
- **First check after launch:** every manifest has `timing_model = aisim`.
- **Workers:** with 16 GB RAM, about 0.3 GB per run worker is fine. Leave about 2.5 GB per concurrent Rust build.

## 3. Open items, in suggested order

1. **Low-hazard / event-conditioned follow-up sweep** (cheap). Its bugs are fixed (refund, victim composition).
2. **Smarter migration policies:** `jit_hybrid`, `admission_hybrid`, `oracle_admission`. Names are reserved; see design `docs/design/migration.md` §4.
3. **F3/F4 migration and network sweep:** migrate vs recompute vs drain across hazard, NIC tier, sharing mode, notice length; Mooncake and AgentX/DeepSeek-V4.
4. **Paused design work** (resume with a fresh agent from the docs):
   - **PP over small instances:** `docs/design/pp.md`, draft v1, unreviewed. The user wants this direction.
   - **Prefill context parallelism:** `docs/design/cp.md`, draft v1, unreviewed. Narrow use: vLLM prefill CP is MLA-only, SGLang needs Hopper, so it can't run on g6e. Probably defer.
   - **AWS pricing accuracy** (not started): real spot price history, Capacity Blocks, Savings Plans, network burst-credit token bucket (user approved modeling this), storage and transfer details.
   - **Frontier mode** (approved, not designed): per-shape latency–throughput–cost frontiers without evictions, plus eviction-shifted frontiers on a pre-declared subset; compare with Epoch / InferenceMAX.
5. **Stretch features:** heterogeneous P/D experiments (the mechanism exists), peer weight loading, KV tiers with survival semantics (needs the IL `retire_worker` fix: dead stores keep contents), two-zone placement.
6. **Known gaps:**
   - F1 figure not yet on the selection/held-out envelope rule (the CSV is).
   - P/D uses one weight-source rate for both roles.
   - IL caches only prompt blocks (output blocks aren't hashed), which causes small divergence from AISim under KV pressure.
   - The migrate_all output-length survival isn't yet fitted on the selection seeds.
7. **End of project:** rewrite `README.md` (it is still Inference Lab's), keeping upstream attribution (arch.md §11.3 step 9).

## 4. Pending user decisions (defaults in use)

- **Compute budget** beyond F1/F2 v3. Recommended next: DeepSeek-V4 aggregated, about 171 CPU-h. FP8-dynamic as a separate later experiment.
- **Whether to build CP at all.** Recommendation: defer.

## 5. Server setup notes

- **Clone,** then `tools/fetch_aisim.sh`.
- **Install Rust (stable) and sccache** (`cargo install sccache --locked`), then build with `tools/cargo_shared.sh build --profile sim -p spotlab --bin spotlab-run --bin spotlab-refstats`.
- **Python 3.12 virtual environments:**
  - `.venvs/tools` from `tools/env-setup/requirements-tools.txt`.
  - `.venvs/aisim` from `tools/env-setup/requirements-aisim.txt`, plus the AISim wheel. Build the wheel with `maturin build --release` in `third_party/aisim/python/aisim`, using `CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16` (about 41 min, 2.6 GB RSS). The aisim venv is only needed for validation and spec compilation, not for sweeps.
- **Data to copy** from the laptop's `data/` (gitignored), about 650 MB:
  - `vendor/` (AISim op data, 602 MB);
  - `coverage/` (42 MB);
  - `workloads/` (10 MB);
  - `env/`, `timing/`, `lifecycle/`.

  Optional: `validation/` (1.4 GB, for re-checks), `runs/` (194 MB, earlier results), `raw/` (1.8 GB, source traces, only for re-deriving inputs).
- **Paths.** Some configs and plans embed absolute paths. Re-plan on the server rather than copying plan directories.
