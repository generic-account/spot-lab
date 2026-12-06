# Timing-validation recheck, Dec 6

Re-run of the recorded validation cases (`data/validation/`, Dec 1–4) on main at `e0d595b`
(stamp `36de5f0-dirty`: the two recheck scripts plus one uncommitted `burst.toml` data line).
One burst run, `29a3ffa29bd4432a928d7d96ef4be076`, `spotlab-run` sha256 `d5639bb1…526cb`.

**Status: partial.** 61 of 97 cases were rechecked. The other 36 (every session-form case) hit
a simulator bug and were not run; see "Bug". AISim's own side was not re-run with patch A4.

## What was run

- Cases: every `data/validation/ff-*/<case>` with a recorded comparison (latest variant where a
  `-recheck` sibling exists), and all 36 benchmark scenarios. Configs were regenerated with the
  current harness; they equal the recorded ones except for an explicit `attention_data: 1` in
  10 `aisim.yaml` files, so the recorded AISim replays are still valid references.
- IL side: current `spotlab-run`, built on the worker against AISim `8d4c500a` + A1 + A4.
- Reference: the **recorded** AISim replay (pre-A4 wheel). Joins use the unchanged
  `ff_compare.py join` and `bench.py collect`.
- Scripts: `tools/burst/validation_recheck_stage.py` (stage inputs as dataset
  `spotlab-validation`), `validation_recheck.sh` (worker), `validation_recheck_join.py`.

## Integration check (IL vs AISim replay), request-form cases

Deltas are (IL − AISim) / AISim on TTFT / TPOT / E2E mean and E2E p99.

| Group | Cases | Recorded | Now | Verdict |
|---|---:|---|---|---|
| Llama-8B TP1, full-sequence (r1–r4) | 4 | within 0.02%; exact 1–99.7% | 0.00%; exact 1 / 61 / 100 / 96.8% | holds, tighter |
| Llama-8B TP1, no `admission` key (r1–r4) | 4 | TPOT up to +8.8% | 0.00% | moved, see 1 |
| Llama-70B TP4 (a1–a4) | 4 | within 0.02% | 0.00%; exact 69.7 / 100 / 100 / 100% | holds, tighter |
| DSV4 h100 TP8 plain (p1–p3) | 3 | within 0.04% | within 0.04%; exact 100 / 100 / 96.2% | holds |
| DSV4 h100 state mode, patched (d1, d2, d3 `-p13`) | 3 | 0.00 to −0.14% | 0.00%; exact 100% | holds |
| DSV4 state mode, pre-fix records (d1, d2, h200 e1) | 3 | −12 to −25% | 0.00%; exact 100% | moved, see 2 |
| DSV4 `d3-retain0` (pre-fix record) | 1 | −18.3 / −12.6 / −14.4 / −15.4% | +3.5 / +2.4 / +2.0 / −1.6% | moved, see 3 |
| DSV4 h200 TP4 plain (p1) | 1 | within 0.06% | 0.00%; exact 100% | holds |
| Qwen3-235B DP-attention (r1, r2) | 2 | up to −0.47% | 0.00% | holds, tighter |
| Speculative decoding, scheduling and pricing (22) | 22 | within 0.05% | within 0.03% | holds |
| Speculative decoding, n-gram seeds (distributional) | 5 | TTFT −0.82%, TPOT −3.4…+2.1% | identical | holds |

Worst aggregate delta among the cases recorded as consistent: 0.035% (DSV4 `p3`, E2E p99).
No such case is outside the recorded 0.1–0.5% tolerance.

Cases that moved by more than 1 percentage point, all explained by SpotLab changes:

1. **Llama-8B r1, r2 without an `admission` key** (TPOT +8.8% and +2.8% → 0.00%). The config is
   unchanged; the engine's default admission is now whole-sequence, which is what AISim does.
   Likely cause, from the config diff; not bisected.
2. **DSV4 state mode d1, d2, e1** (−12…−25% → 0.00%). SpotLab now charges sliding-window state
   retention in the prefix cache (the gap listed as finding 3 in `SUMMARY.md`). The `-p13`
   records had already shown this fix.
3. **DSV4 `d3-retain0`**. Its params point at the repo's `deepseek-v4-flash-fp8.toml`, which now
   carries `boundary_state = {}` (default retention), while the AISim side of this case uses
   retention interval 0. The two sides no longer describe the same engine. The matched variant
   `d3-retain0-p13` is exact. This is a stale case, not a timing change.

**Patch A4.** The IL binary prices with the A4-patched predictor and still matches the pre-A4
AISim replay exactly on the DSV4 (MLA) cases, so A4 changed no timing on these specs. This is
indirect: AISim's native replay was not re-run with A4 (the wheel build failed on the worker
because its Python has no `ensurepip`; a harness problem in `validation_recheck.sh`).

## Accuracy check (vs published benchmarks)

Only the 9 request-form scenarios (offline and Poisson) could be re-run: 13 of 81 points.

| Point | Recorded error | Now |
|---|---:|---:|
| MLPerf Llama-8B H100 offline, throughput | +2.68% | +2.68% |
| MLPerf Llama-8B H100 server, throughput / TTFT / TPOT | +0.08 / −85.96 / −17.49% | same |
| MLPerf Llama-8B L40S offline, throughput | +15.80% | +15.72% |
| MLPerf Llama-8B L40S server, throughput / TTFT / TPOT | −1.10 / −32.97 / −42.35% | same |
| TRT-LLM offline, 5 points (other engine) | −47.6 … +33.4% | −47.7 … +33.4%, largest change −0.48 pp |

No rechecked point moved by more than 1 percentage point. **The headline "about 7% median
throughput error vs vLLM" is not rechecked**: all but 4 of its points (the MLPerf rows above) are closed-loop
scenarios, which are session-form and hit the bug below.

Side note on the recorded headline: from `results.json`, the non-engine-class throughput points
give a median error of 5.6% (n = 21 or 23, depending on whether tokens/s per user counts); 6.9%
is reproduced by the 19 points whose source names vLLM. The report's "n = 21, 6.9%" group could
not be reproduced exactly.

## Bug: session-form runs with a far `t_end_s` exhaust memory

- **Symptom.** All 36 session-form cases (`spotlab-run run.toml`, mode `failure_free`: 9 AgentX,
  27 closed-loop benchmark scenarios) were killed with SIGKILL (exit 137) on the 51 GB worker
  (peak 50.6 GB, 6 at a time). A single-session case was also killed locally.
- **Repro.** Any config written by `tools/validation/agentx_prepare.py` or
  `tools/validation/bench/bench.py prepare`, for example
  `bin/spotlab-run data/validation/benchmarks/runs/l8-nim-h100-bf16-c1/run.toml out`
  (one request; `[windows] t_end_s = 1e9`). Do not run it on a shared machine.
- **Cause (from the code, not confirmed by a control run).** When the event queues empty,
  `Driver::run` sets `sim_end = max(now, tail_end())` (`spotlab/src/driver/mod.rs:1121`) and
  `tail_end()` is at least `t_end`. `obs_finish(sim_end)` (`mod.rs:1122`) calls
  `Observer::finish`, whose `close_upto` (`spotlab/src/driver/observe.rs:511-527`, called at
  `:533`) pushes one fleet, one role and one replica row per interval up to `sim_end`. At the
  default `standard` level the interval is 10 s, so `t_end_s = 1e9` gives about 1e8 rows per
  series (a fleet row alone is 72 bytes).
- **Since.** The observer arrived with run outputs v1 (`9fb1769`, Dec 3). The recorded
  session-form runs predate it. Request-form runs (`--mode ff`) do not use it.
- **Not fixed, not worked around.** Options for whoever fixes it: bound the series at the last
  event (or run-length encode idle intervals) in the observer, or have the validation harness
  write a finite `t_end_s`. `--outputs minimal` (60 s) would still allocate about 1.7e7 rows per
  series.

## To finish the recheck

1. Fix the bug above (or give the harness a finite window), then re-run the 36 session-form
   cases: this covers AgentX consistency and 68 of the 81 benchmark points.
2. Fix the wheel step in `validation_recheck.sh` (`python3 -m venv` fails on the worker; use
   `uv venv` as `setup.sh` does) and re-run `validation_recheck.sh aisim` for a direct A4 check.

Two of the three allowed burst runs are unused. The dataset `spotlab-validation` (780 MB) is
uploaded; a run needs `data = ["spotlab-inputs", "spotlab-validation"]` in `burst.toml`.
