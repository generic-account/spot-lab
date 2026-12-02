# F1/F2 dense H100 sweep: design, budget, exclusions

Spec: `experiments/f1f2_dense_h100.toml`. Output: `data/runs/f1f2-dense-h100/` (main checkout).
Scope decided by the coordinator on 2026-12-01: **long-horizon and failure-free cells only.**

## What the sweep answers

- **F1 (break-even map).** Cost per SLO-satisfying request vs. per-instance hazard h ∈ {3, 10, 30}/day. There is one curve per spot fraction / standby / policy, plus the all-on-demand line (failure-free) and the refunded share (`refunded_share` in `long_horizon.csv`).
- **F2 (regret).** Regret of the failure-agnostic choice at each hazard.
  - c_A = argmin J over failure-free selection seeds.
  - c_F = argmin over long-horizon selection seeds.
  - Regret is measured on held-out seeds.
  - All-on-demand candidates enter c_F through their failure-free rows (`with_spot_free`).

## Fixed choices

| Item | Value |
|---|---|
| Model / engine | Llama-3.1-70B BF16, vLLM 0.32.0, AISim specs `data/timing/specs/<sha16>.bin` (kv16, SILICON, pinned c231f32b). The planner errors if a spec is missing (no roofline fallback). |
| Hardware | p5.48xlarge (8× H100), TP4, `hardware = "auto"`. TP8 excluded: in the pilot, TP8-6 has the same instance count and per-loss capacity fraction as TP4-12, but lower failure-free Q (0.989 vs 0.998). |
| Workload | Mooncake conversation, splice `copies = "auto"` (15 copies cover t_end + 1 h). |
| Windows | t_warm 1 h (= AWS refund horizon), **12 costed hours**, then 1 h simulated tail. |
| SLOs | first-eviction's pre-declared interactive (2 s + 1.5e-4 s/token, TPOT 0.1 s) and relaxed. q_min = 0.95 on interactive. |
| Environment | `regime_compound_k2`, pooled fit shape (π_T 0.099, τ_T 18 min, cycle 3.09 h), fraction victims, 120 s notice, windowed availability (always available), discount 0.6. |
| Lifecycle / network | Defaults (vLLM boot 120 s, init warm 60 s, promotion 5 s). S3-like weight source: 48 Gbps per client, no aggregate cap. |

## Candidate set (33 after planner dedup)

The grid is replicas {12, 16, 8} × spot {0, 1.0, 0.5} × standby {0, 1} × policy tables. The policy tables are drain@kill, drain@notice, replay@kill, replay@notice and OPF.

The planner removes candidates that cannot differ from one already kept. The rules are logged in `plan.json` under `reduction`:

- `standby_unused`: standby with drain or replay, or with no spot actives. These policies never promote a standby (`spotlab/src/policy/mod.rs`).
- `opf_without_standby`: with spot always available, OPF without standby is identical to drain@kill.
- `on_demand_duplicate`: an all-on-demand fleet behaves the same under every policy, so only one is kept.

What remains per fleet size:
- spot ∈ {1.0, 0.5} × {drain@kill, drain@notice, replay@kill, replay@notice, OPF with 1 standby} = 10 failure candidates;
- plus 1 all-on-demand candidate.

## Budget arithmetic

- **Runs:**
  - failure-free: 33 candidates × 4 seeds = **132**. These are shared by all hazard cells, because t_end is identical.
  - long-horizon: 30 spot candidates × 3 hazards × 4 seeds = **360**.
  - Total: **492 runs**.
- **Simulated hours per run:** 1 h warm-up + 12 h costed + 1 h tail = 14 sim-h. Total 492 × 14 = **6,888 sim-h**.
- **Pilot rate:** about 15 s per horizon-hour (table below).
- **Estimate:** 492 × 13 horizon-h × 15 s = **26.6 CPU-h**, about 9 h wall at 3 workers.
- **Runner budget:** `cpu_hours = 30`, `sec_per_sim_hour = "measured"`.
  - Pre-declared reduction rules, applied in order only while no failure result exists: drop the 8-replica fleet, then the 16-replica fleet.

### Pilot (dense baseline, 3 concurrent workers; another project's heavy job shares the 8-core box)

Rust `timing.json` wall time (CLOCK_MONOTONIC). The horizon is 14 h costed after 2 h warm-up, and each run simulates 15 h including the tail. Spec `experiments/pilot_dense_h100.toml`; data in `data/runs/pilot-dense-h100/`.

| Mode | Fleet | s / sim-h | s / horizon-h | Peak RSS | Q (interactive) |
|---|---|---:|---:|---:|---:|
| failure-free | TP4 × 6 | 14.6 | 15.7 | 300 MB | 0.953 |
| failure-free | TP4 × 12 | 13.6–13.7 | 14.5–14.7 | 304 MB | 0.998 |
| failure-free | TP8 × 6 | 11.8–20.2 | 12.7–21.6 | 306 MB | 0.989 |
| failure-free | TP8 × 12 | 23.8–24.5 | 25.5–26.2 | 314 MB | 0.999 |
| long-horizon h = 10 | TP4 × 12 (rep 1: 19 losses) | 27.6 | 29.5 | 307 MB | 0.992 |
| long-horizon h = 10 | TP4 × 12 (rep 0: 0 losses) | 27.5 | 29.4 | 304 MB | 0.998 |
| long-horizon h = 10 | TP8 × 6 (0 losses) | 25.7 | 27.6 | 306 MB | 0.989 |

How to read the rates:
- The long-horizon runs ran at load average 10–12, against 3–5 for most failure-free runs. Rep 0, with **no** losses, costs the same as rep 1 with 19 losses.
- So eviction handling itself is cheap. The roughly 2× gap is machine contention.
- **Planning rate:** r ≈ 15 s per horizon-hour on an otherwise idle machine, and 25–30 under heavy co-load.
- **Estimate:** 492 runs × 13 horizon-h × 15 = 96k s = **26.6 CPU-h**, about 9 h wall at 3 workers. Under heavy co-load the runner's measured rate pushes this over 30. The pre-declared reduction rules then drop the 8-replica fleet (−164 runs) before any long-horizon result exists.
- **RSS** is about 0.3 GB per run (no request/flow artifacts), so 3 workers need under 1 GB.

## Deliberately excluded (and why)

- **Event-conditioned / first-order cells.** The review found an EC refund over-credit and an EC victim-composition bug, which another agent is fixing.
  - Consequence 1: no hazards below 3/day. Long-horizon runs at h = 1 see about 4–6 losses per 12-h run, which is useless.
  - Consequence 2: no F5 overlap band.
  - Re-add a first-order sweep once the fixes land. That sweep can share these failure-free runs if its t_end and seeds match.
- **h = 1 and lower.** First-order territory; see the previous item.
- **The §6.3 thresholds are not met.**
  - With 2 + 2 seeds and 12 h, there are 3.9 regime cycles per run (≥ 20 required).
  - Expected losses per run are 13.5 / 45 / 135 at h = 3 / 10 / 30 for the 8-instance reference fleet (≥ 30 required).
  - The estimator flags `flag_cycles_ok` and `flag_reps_ok` will be false everywhere, and `flag_losses_ok` false at h = 3.
  - **Results are pilot-grade direct estimates.** Meeting §6.3 for this grid needs about 20 seeds × 62 h: roughly 25–30× this budget.
- **TP8, other instance types, P/D, MoE, AgentX.** Out of the brief or dominated.
- **Spot fraction 0.5 with standby.** Already covered: OPF candidates with spot 0.5 are included; standby on on-demand actives is useless.
- **Burstiness axis (F2 at matched hazard), robustness alternatives (F7), per-AZ shapes.**
  - These need further long-horizon cells. The budget does not allow them.
  - `headline_cells` is pre-declared (h = 10), so F7 can be planned later without re-planning this sweep.

## Risks

- **Variance.** Each candidate-cell has only 2 held-out seeds × 12 h. The pooled-shape bursts are about 18 min long, roughly once per 3 h, so there are only about 4 bursts per run.
  - Regret CIs (BCa, n = 2) will be wide, and P(c_A ≠ c_F) is noisy.
  - Treat the sign of the regret, not its size, as the result, and only where its CI excludes 0.
- **Refund effects.**
  - First-hour refunds can make an evicted fleet cheaper than failure-free (first-eviction: $1530 vs $1585).
  - Cost must always be read together with Q.
  - In the pooled shape, replacements are often re-killed inside a burst, so the refunded share grows with h.
- **Drain/replay standby bug (Rust, not fixed).** `Replacer` replaces a killed standby with an *active* instance (`replacement_of(&v, false, false)`).
  - It is irrelevant here: the planner drops drain/replay + standby.
- **Pilot timing contamination.** The pilot ran next to another project's job (load average 4–12), so wall time per sim-h varies about ±30%.
  - The runner re-measures as it goes and stops failure runs if the budget is exceeded. It does not reduce the candidate set once failure results exist.
- **Extrapolated timing.** Coverage silicon_min is 0.44 for prompts above the measured 16k prefill range, and measured_frac is about 0.66. Results carry the label.
