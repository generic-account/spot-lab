# Timing-validation recheck, Dec 6

Re-run of the recorded validation cases (`data/validation/`, Dec 1–4) on main at `e0d595b`, using
the current harness. Every case was re-run: 61 consistency cases (52 request-form, 9 AgentX
session-form) and all 36 benchmark scenarios (81 points).

**Verdict: nothing moved because of a timing change.**
- Every case recorded as consistent with AISim (43 cases, within 1%) is still consistent: the
  worst delta now is 0.084% (AgentX `x2-matched-plain`).
- Every benchmark point is within 0.48 pp of its recorded error. The vLLM throughput headline
  is unchanged.
- The 8 cases that moved by more than 1 pp all moved because of SpotLab fixes that landed after
  their records, or because the case config is stale. None of them points to a timing
  regression.
- One simulator bug was found (memory blow-up with far session windows). It is reported below;
  it was fixed later (branch `fin-obs`, arch.md §6.2 "Drained run").

## Runs

| Burst run | What | Result |
|---|---|---|
| `29a3ffa29bd4432a928d7d96ef4be076` | IL side, all 97 cases | 61 ok; 36 session-form cases SIGKILLed (bug below); AISim wheel build failed (no `ensurepip`) |
| `010559ab6cc94167be66214a2e960885` | IL side, 36 session cases with a finite window; AISim native replay, all cases | 36 of 36 ok; AISim wheel built, but the replay failed on every case (see "AISim native replay") |

- Both runs used the same `spotlab-run` binary: sha256 `d5639bb1…39526cb`, built against AISim
  `8d4c500a` + A1 + A4.
- The reference is the **recorded** AISim replay (pre-A4 wheel). Joins use the unchanged
  `ff_compare.py join`, `agentx_join.py` and `bench.py collect`.
- Scripts:
  - `tools/burst/validation_recheck_stage.py` stages the inputs as the `spotlab-validation`
    dataset;
  - `validation_recheck.sh` is the worker;
  - `validation_recheck_join.py` does the joins.
- Session-form window: the worker rewrites `t_end_s`, `t_sess_max_s` and `max_tail_s` from 1e9
  to 1e6 in the staged `run.toml` files.
  - The latest recorded completion of any case is 21,283 s.
  - A local control on `l8-nim-h100-bf16-c1` gave byte-identical request timing with 1e6 and
    with the recorded output.
- The regenerated configs equal the recorded ones, except for an explicit `attention_data: 1`
  in 10 `aisim.yaml` files.

## Integration check (IL vs recorded AISim replay)

Deltas are (IL − AISim) / AISim on the TTFT / TPOT / E2E means and E2E p99.

| Group | Cases | Recorded | Now | Verdict |
|---|---:|---|---|---|
| Llama-8B TP1, full-sequence (r1–r4) | 4 | within 0.02% | 0.00% | holds |
| Llama-8B TP1, no `admission` key (r1–r4) | 4 | TPOT up to +8.8% (r1), +2.8% (r2) | 0.00% | moved, see 1 |
| Llama-70B TP4 (a1–a4) | 4 | within 0.02% | 0.00% | holds |
| DSV4 H100 TP8 plain (p1–p3) | 3 | within 0.04% | within 0.04% | holds |
| DSV4 state mode, patched records (d1, d2, d3 `-p13`) | 3 | 0.00 to −0.14% | 0.00% | holds |
| DSV4 state mode, pre-fix records (d1, d2, H200 e1) | 3 | −12 to −25% | 0.00% | moved, see 2 |
| DSV4 `d3-retain0` (pre-fix record) | 1 | −18.3 / −12.6 / −14.4 / −15.4% | +3.5 / +2.4 / +2.0 / −1.6% | moved, see 3 |
| DSV4 H200 TP4 plain (p1) | 1 | within 0.06% | 0.00% | holds |
| Qwen3-235B DP-attention (r1, r2) | 2 | up to −0.47% | 0.00% | holds |
| Speculative decoding, scheduling and pricing | 22 | within 0.05% | within 0.03% | holds |
| Speculative decoding, n-gram seeds (distributional) | 5 | TTFT −0.82%, TPOT −3.4…+2.1% | identical | holds |
| AgentX matched (x2 plain, x2 state) | 2 | within 0.02% | within 0.08% | holds |
| AgentX x0, x3 (plain, state), x4 (plain, state) | 5 | e.g. x4-state −34.5 / −16.0 / −17.2 / −5.0% | identical | holds (unchanged known gaps) |
| AgentX x1 (`x1-agentx4-1rep`) | 1 | −95.7 / −41.7 / −51.5 / −31.3% | +7.8 / +25.2 / +11.0 / +29.7% | moved, see 4 |
| AgentX x1 `-p13` | 1 | −34.4 / −15.1 / −17.2 / −5.0% | +7.8 / +25.2 / +11.0 / +29.7% | moved, see 4 |

**Why each case moved by more than 1 pp:**

1. **Llama-8B r1 and r2 with no `admission` key.** The config is unchanged. The engine's default
   admission is now whole-sequence, which is also what AISim does.
2. **DSV4 state mode d1, d2 and e1.** SpotLab now charges sliding-window state retention in the
   prefix cache: this is finding 3 in `SUMMARY.md`. The `-p13` records had already shown this
   fix.
3. **DSV4 `d3-retain0`: a stale case.**
   - Its `il_model` is the repo's `spotlab/configs/models/deepseek-v4-flash-fp8.toml`, which
     now carries `boundary_state = {}` (default retention).
   - Its AISim side uses `retention_interval = 0`. The two sides no longer describe the same
     engine.
   - The matched variant `d3-retain0-p13` uses `spec/…state-retain0.toml` and is exact.
4. **AgentX x1: a stale capacity workaround.**
   - `params.json` sets `run_kv_blocks = 6914`.
   - This worked around a driver bug recorded in `ff-dsv4-…-tp8/report.md` §2.2: capacity was
     computed as `kv_blocks × kv_storage_bytes`, which is 4.11x too large for DSV4. That made
     6914 behave like the AISim side's 28,418 blocks.
   - Main has since fixed the formula (`spotlab/src/driver/build/hardware.rs:10-11`,
     `kv_block_bytes`). IL now really gets a quarter of AISim's KV, so the prefix hit rate falls
     from 72.9% to 55.1% (AISim: 60.0%) and latency rises.
   - Local control: x1-p13 with `kv_blocks = 28418` on the current binary reproduces the
     recorded p13 comparison exactly (−34.42 / −15.08 / −17.23 / −5.02%; exact 16.76%; hit
     72.9%).
   - The non-p13 x1 record also predates the state-retention fix (as in 2).
   - Fix for the harness: set `run_kv_blocks = 28418` or drop it.

**Patch A4.**
- IL prices with the A4-patched predictor, and DSV4 uses the MLA module (`kind = "mla"`). IL
  still reproduces the pre-A4 AISim replay exactly on the DSV4 cases (exact 96–100%). So A4
  changes no timing on these legacy specs, which carry no `spotlab.mla_*` keys.
- AISim's own A4 replay could not be run (next section). The evidence is therefore indirect,
  but it is strong.

## Accuracy check (vs published benchmarks)

All 81 points were re-run, including the 27 closed-loop scenarios that hit the bug in run 1.

- **Movement:** no point moved by more than 1 pp. The largest change is 0.48 pp (a TRT-LLM
  offline point).
- **Medians I can reconstruct, recorded → now:**
  - non-engine-class throughput, n = 21: 5.62% → 5.62%;
  - throughput points whose source names vLLM, n = 18: 6.28% → 6.28%;
  - TPOT p50 (gpt-oss): +8.85% → +8.85%;
  - TTFT p50: −35.8% → −35.8%.
- **The report's headline:** "vLLM-published throughput, n = 21, median 6.9%" depends on the
  grouping inside `bench.py` / `report.md`, which `results.json` does not store. Since no point
  moved by more than 0.48 pp, no median over any grouping can have moved by more than 0.48 pp.
  The headline stands at about 7%.
- **MLPerf Llama-8B points:**
  - H100: offline +2.68%; server +0.08% (throughput), −86.0% (TTFT), −17.5% (TPOT).
  - L40S: offline +15.7%; server −1.10%, −33.0%, −42.4%.
  - All are unchanged.

## Bug: session-form runs with far windows exhaust memory (fixed later, branch `fin-obs`)

- **Symptom.** Every `spotlab-run` session-form config written by
  `tools/validation/agentx_prepare.py` or `bench/bench.py prepare` (`t_end_s` = `t_sess_max_s` =
  `max_tail_s` = 1e9) was SIGKILLed on the 51 GB worker. Locally, under `ulimit -v 6 GB`, the
  run aborts with "memory allocation of 4831838208 bytes failed".
- **Repro.**

  ```
  ulimit -v 6000000
  bin/spotlab-run data/validation/benchmarks/runs/l8-nim-h100-bf16-c1/run.toml out
  ```

  This is a one-request run. The paths in the file must first be rewritten to this checkout.
- **Cause, confirmed by bisecting the window values.**
  - For session workloads, `Driver::should_stop` (`spotlab/src/driver/mod.rs:1042-1050`) runs
    to `t_end + t_sess_max`, capped at `t_end + max_tail`.
  - `sim_end = max(now, tail_end())` (`mod.rs:1121`). `obs_finish(sim_end)` (`mod.rs:1122`)
    calls `Observer::finish`, whose `close_upto` (`spotlab/src/driver/observe.rs:511-527`, called
    at `:533`) pushes one row per series interval up to `sim_end`. That is 10 s per interval at
    the `standard` level, so about 1e8 rows per series.
  - Making only `t_end_s` finite still fails. Making `t_end_s` and either `t_sess_max_s` or
    `max_tail_s` finite (1e6) runs in under 2 s at 200 MB, with identical request records.
- **Since when.** The observer arrived with run outputs v1 (`9fb1769`, Dec 3); the recorded
  session runs predate it. `--mode ff` does not use the observer.
- **Fix options.**
  - In the observer: bound the series at the last event, or run-length encode idle intervals.
  - Or have the validation harness write finite windows.
  - `--outputs minimal` (60 s intervals) would still allocate about 1.7e7 rows per series.

## AISim native replay (direct A4 check): blocked on Colab

- **What fails.** The wheel now builds (`uv venv`; `aisim 0.15.0`, wheel sha256 `a9e3b4d8…`).
  Every replay then exits 3 with "aisim: container resource membership is outside its visible
  namespace".
- **Cause.**
  - AISim's host-resource guard, `discover_host()` → `constrain_to_cgroups()`
    (`third_party/aisim/python/aisim/src/aisim/resources.py:176`, raised at `:118-120`), runs
    unconditionally.
  - On the Colab container, the cgroup path in `/proc/self/cgroup` lies outside the cgroup
    mount root.
  - No config key skips the guard.
- **Who it belongs to.** This is AISim versus the container, not SpotLab.
- **Options to run it later:** a GCE worker; or a local run in `.venvs/aisim` (where the
  recorded replays ran), once A4 is in that environment's wheel.

## Refreshed cases (Dec 7)

Both stale cases were stale *inputs*, not simulator discrepancies. They were corrected and the IL
side was re-run on the converged engine; no GPU, vLLM or AISim run was needed (the AISim side is
the recorded replay, whose inputs did not change).

| Case | Correction | Recorded TTFT / TPOT / E2E / E2E p99 | Now | Exact | Hit AISim / IL |
|---|---|---|---|---:|---|
| `d3-1rep-t600-x3-retain0` | IL model → `spec/deepseek-v4-flash-fp8.state-retain0.toml`, matching AISim's `retention_interval = 0` | −18.3 / −12.6 / −14.4 / −15.4% | 0.00 / 0.00 / 0.00 / 0.00% | 100% | 7.3 / 7.3% |
| `x1-agentx4-1rep` | `run_kv_blocks` 6914 → 28418, AISim's pool | −95.7 / −41.7 / −51.5 / −31.3% | −34.4 / −15.1 / −17.2 / −5.0% | 16.8% | 60.0 / 72.9% |
| `x1-agentx4-1rep-p13` | the same `run_kv_blocks` correction | −34.4 / −15.1 / −17.2 / −5.0% (only through the workaround) | unchanged | 16.8% | 60.0 / 72.9% |

- **d3-retain0** is now bit-exact, like its matched control `d3-…-retain0-p13`, which was rerun
  in the same task (also 100% exact; its record, −0.12%, predates the Dec 5–6 KV fixes).
- **x1's remaining gap is a known workload-lowering difference, not a timing one**
  (`data/validation/ff-dsv4-…-tp8/report-p13.md`): AISim's weka lowering re-issues fresh hash
  ids for re-sent content, so AISim reuses fewer prefix tokens (60.0% vs 72.9%), and DSV4 state
  churn amplifies the difference. It stays listed as a known AgentX gap, with x0, x3 and x4.
- **Run:** burst `ffa612ddd2584623b58a849b6b7fb91d` (Colab), `spotlab-run` sha256 `70caf318…c5fec`,
  built from main `c7f7319` plus the ported `tests_r3` (no simulator change).
- **Records:** in `data/validation/ff-dsv4-flash-fp8-h100-vllm-tp8/<case>/`, `params.json`,
  `il.toml` / `run.toml`, `il/`, `comparison.{json,md}` and `validation.jsonl` are the refreshed
  ones; the stale files are kept next to them as `*.stale-dec7*`, and `params.json` carries a
  `refreshed` note.

**Procedure** (re-runnable; no re-staging needed):

1. `tools/burst/validation_refresh_patch.sh` holds the corrections. `validation_recheck.sh`
   applies it to its working copy of the staged cases when `VALIDATION_PATCH` names it.
2. Run the IL side of the subset on a burst worker, from a stamped checkout:

   ```
   grep -E 'd3-1rep-t600-x3-retain0|x1-agentx4-1rep' "$BURST_DATA/spotlab-validation/cases.tsv" > cases.tsv
   VALIDATION_CASES=cases.tsv VALIDATION_PATCH=tools/burst/validation_refresh_patch.sh \
       bash tools/burst/validation_recheck.sh il
   ```

   (Build `bin/spotlab-run` first, or let the script build it.)
3. Join each case with `ff_compare.py join` / `agentx_join.py` against the recorded `aisim/`
   replay, as `validation_recheck_join.py` does, after applying the same patch to the staged
   case directories.
4. For a fresh staging (`validation_recheck_stage.py`), apply the corrections to the cases'
   `params.json` instead (`il_model`, `run_kv_blocks`); the refreshed records already carry them.

## Follow-ups

1. Fix the observer bug, or give `agentx_prepare.py` and `bench.py prepare` finite windows.
2. ~~Refresh two stale cases~~: done Dec 7 (above).
3. Optional: run AISim's A4 replay where the cgroup guard passes.
