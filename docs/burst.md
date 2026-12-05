# Running sweeps on burst workers

This runbook covers how the experiment.v3 pipeline (shapes, size, main plan, runs) runs on remote **burst** workers (Google Colab, 8 vCPU / 51 GB), while planning, merging and analysis stay on the orchestration machine. The example is `experiments/f1f2_v3_llama70b_bf16.toml`.

**Files:**
- `burst.toml`: project config.
- `tools/burst/`:
  - `setup.sh`: cached environment.
  - `task.sh`: the task entry point.
  - `stamp.sh`: commit stamp.
  - `stage_inputs.sh`, `inputs.txt`, `inputs-tests.txt`: the data/ dataset.
  - `sync_tree.py`: the build mirror.
  - `f1f2_v3_ff.toml`, `f1f2_v3_main.toml`: the two sharded sweeps.

## 1. What a worker has, and what it does not

A worker receives the checkout's tracked files plus its untracked files that are not ignored. It does **not** receive `.git`, `data/`, `bin/`, `third_party/` or `.venvs/`, and the checkout lands at a different path on every run.

| Need | Where it comes from on the worker |
|---|---|
| Rust toolchain 1.100.1, tools venv, AISim @8d4c500a + A1 | `setup.sh` into `$BURST_ENV`, cached by burst. The cache key covers `Cargo.lock`, `requirements-tools.txt`, `fetch_aisim.sh`, `aisim-A1.patch` and `setup.sh`. |
| `bin/spotlab-run`, `bin/spotlab-refstats` | Built by `task.sh` at the start of every run (§3). |
| `data/` | The `spotlab-inputs` dataset: a subset of `data/` at the same relative paths. `task.sh` links `data -> $BURST_DATA/spotlab-inputs`. |
| Commit ids | `tools/burst/COMMIT`, written by `stamp.sh`. `task.sh` exports `SPOTLAB_COMMIT` from it; sizing.json and the manifests record it. |
| Plans, sizing.json | `burst_plans/` in the checkout. It is untracked and **not** ignored, so burst uploads it. Never commit it. |

`task.sh <subcommand>` runs:

| Subcommand | What it runs | Output |
|---|---|---|
| `test-py` | pytest | |
| `test-rust` | cargo test | |
| `plan`, `size` | `python -m tools.planner plan`/`size` | `$BURST_OUT/plan`; `size` also writes `$BURST_OUT/runs` |
| `run` | `python -m tools.planner run` | `$BURST_OUT/runs` |
| `merge` | `merge-runs` | `$BURST_OUT/runs` |
| `ff` | `spotlab-run --mode ff` | `$BURST_OUT/ff` |

Every task writes `$BURST_OUT/metrics.json` with these fields: `task`, `subcommand`, `exit_code`, `wall_s`, `spotlab_run_sha256`, `spotlab_commit`, `runs_done`.

**Prerequisites:** every compiled spec listed in `tools/burst/inputs.txt` exists in `data/timing/specs/` (all eight Llama-70B specs were compiled on 2026-12-03; for a new model or GPU, compile with `tools/aisim_probe/compile_spec.py` first, since `stage_inputs.sh` refuses missing inputs).

## 2. One-time: the inputs dataset

```bash
tools/burst/stage_inputs.sh data /tmp/spotlab-inputs tools/burst/inputs.txt tools/burst/inputs-tests.txt
burst data put spotlab-inputs /tmp/spotlab-inputs      # ~140 MB plus the six missing specs
```

**About the dataset:**
- `inputs.txt` lists the minimal `data/` paths for the f1f2-v3 pipeline, with what reads each one.
- The list was checked by running the shapes stage against a staging copy holding only these paths: same shapes hash as with the full `data/`.
- A relocated H100 TP4 AISim run (from an old plan made on the laptop) also ran from that staging copy.
- `stage_inputs.sh` dereferences symlinks: `timing/specs/<sha>.bin` are aliases locally and become plain files in the dataset.
- **Availability sweeps (opt-in).** `tools/burst/inputs-availability.txt` lists `env/availability/`, the `env.availability.v3` params files that specs with `[environment.unavailable]` read (the planner records their SHA-256 and `spotlab-run` verifies it). It is not in the default dataset. Add it as a further manifest argument: `tools/burst/stage_inputs.sh data /tmp/spotlab-inputs tools/burst/inputs.txt tools/burst/inputs-tests.txt tools/burst/inputs-availability.txt`, then re-upload.
- **Re-upload when an input changes.** For a new experiment, add its inputs to a manifest and re-upload.

## 3. Binaries: built every run, the same bytes on every worker

The Rust source changes without lockfile changes, so the environment cache cannot hold the binaries.

**What `task.sh` does at the start of each task:**
- It mirrors the checkout into a **fixed** directory, `/tmp/spotlab-build/src`, with `sync_tree.py`. Only changed files are rewritten, which gives them a fresh mtime.
- It runs plain `cargo build --locked --profile sim -p spotlab --bin spotlab-run --bin spotlab-refstats` there, incrementally against the warm `$CARGO_TARGET_DIR`. There is no sccache and no `tools/cargo_shared.sh` on workers.
- It copies the binaries to the checkout's `bin/`.
- It prints the binary's sha256 and writes it into `metrics.json`.

All of this happens under `flock`, once per checkout per worker. Parallel tasks wait for the first one and then reuse its `bin/`.

**Why a fixed mirror instead of building in the checkout:** the checkout path changes on every run. Building there would change three things each time:
- the `--remap-path-prefix` flags in RUSTFLAGS, which makes cargo rebuild every dependency;
- the dep-info paths, which makes cargo rebuild the workspace;
- the paths embedded in debug info, which changes the sha256.

With one fixed path, plus remaps of `$CARGO_HOME`, `$CARGO_TARGET_DIR` and the AISim checkout, the build is incremental and the same commit gives the **same binary bytes on every worker** with the same pinned toolchain.

Content-based sync also fixes mtimes: a fresh checkout's file times say nothing about the cached artifacts.

Two inputs are compiled into the binary:
- the commit (`SPOTLAB_GIT_SHA`, so manifests record it);
- the source.

**The sha therefore changes with every commit, even a docs-only one.**

## 4. The pipeline

**Run every stage of one experiment from the same commit and the same burst environment:**
- Stamp once, then `plan --stage shapes`, `size`, `plan --stage main` and every `run` shard.
- Do not commit between stages, or the stamp changes.
- Do not change a file in `[env].files`, or the toolchain may change.

`sizing.json` pins the commits and the spotlab-run sha256. `plan --stage main` refuses a `sizing.json` whose commit or binary differs, and copies the pinned sha into `plan.json`. `run` refuses a binary whose sha differs from the plan's (`BinaryMismatch`, exit code 4).

**Common flags** for the steps below:

```bash
SPEC=experiments/f1f2_v3_llama70b_bf16.toml
T="--timing-dir data/timing/specs --systems data/vendor/aisim_data_cache/systems/local-1532e7b8a25266a9-7874681bc00f --no-refstats"
```

**Steps:**

0. **Commit, then stamp.**

   ```bash
   git commit ...; tools/burst/stamp.sh
   ```

   `stamp.sh` refuses uncommitted tracked changes and untracked non-ignored files (outside `burst_plans/` and `tools/burst/COMMIT`) unless you pass `--allow-dirty`, which stamps `<sha>-dirty`.

1. **Shapes stage.** It is cheap, so it can also run locally.

   ```bash
   burst run --wait --standard -- bash tools/burst/task.sh plan $SPEC --stage shapes $T
   ```

   Read the shape table in the task log. Expect 27 shapes, 9 feasible.

2. **Size.** These are failure-free probes, so give them the whole worker.

   ```bash
   burst run --wait --max-hours 4 -- bash tools/burst/task.sh size $SPEC $T --workers 8
   burst collect RUN_ID --outputs
   mkdir -p burst_plans/f1f2-v3 && cp ~/logs/burst/RUN_ID/tasks/*/out/plan/sizing.json burst_plans/f1f2-v3/
   ```

3. **Main plan.** Run it on burst so the binary check passes.

   ```bash
   burst run --wait --standard -- bash tools/burst/task.sh plan $SPEC --stage main --sizing burst_plans/f1f2-v3/sizing.json $T
   burst collect RUN_ID --outputs
   cp -r ~/logs/burst/RUN_ID/tasks/*/out/plan burst_plans/f1f2-v3/plan
   ```

4. **Check the binary pin before the sweep.** These three values must be equal:
   - `jq -r .spotlab_run_sha256 burst_plans/f1f2-v3/sizing.json`
   - `jq -r .spotlab_run_sha256 burst_plans/f1f2-v3/plan/plan.json`
   - `spotlab_run_sha256` in the `metrics.json` of the size task and of the main-plan task

   Each task log also prints `spotlab-run sha256: ...`.

5. **Budget gate, then the sharded sweep.** The spec's `[budget]` reduction rules may only be applied:
   - from measured failure-free rates;
   - before any failure result.

   A single runner does this between its two phases. Shards cannot, so `run --shard` never reduces. Run the two phases as two sweeps instead, each with its own grid file.

   **Phase 1: failure-free runs.**

   ```bash
   tools/burst/stamp.sh    # the same commit as steps 1-3: the stamp is unchanged
   burst sweep tools/burst/f1f2_v3_ff.toml --workers 3 --max-hours 4      # run --only failure_free, 6 shards
   burst collect RUN_ID --outputs
   python -m tools.planner merge-runs data/runs/f1f2-v3/ff ~/logs/burst/RUN_ID/tasks/*/out/runs --plan burst_plans/f1f2-v3/plan --allow-partial
   python -m tools.planner budget burst_plans/f1f2-v3/plan --runs data/runs/f1f2-v3/ff
   ```

   **If the projection fits:** run phase 2 with `burst sweep tools/burst/f1f2_v3_main.toml --workers 3 --max-hours 10` (`run --only failure`, 24 shards). Each shard runs about 1 h at 8 processes; the f1f2-v3 total is ~178 CPU-h (estimate).

   **If it does not fit:** stop. Applying the reduction rules re-plans. That has to happen on burst with the pinned binary, gives new planner keys, and is a decision for the user.

   **Shards:**
   - `--shard I/N` is a pure function of `plan.jsonl`, sorted by planner key and assigned largest-cost-first with costs from `horizon_s`. A rerun after preemption therefore redoes exactly the same runs.
   - Failure runs of a candidate whose failure-free run was infeasible may still run on another shard or phase. `merge-runs` turns them into the same skipped entries a single runner writes.
   - `--max-hours` defaults to 2: set it to the expected wall time.
   - Check `burst spend` first: Colab compute units are capped.

6. **Collect and merge.** Merge all shard runs dirs (both phases) into one runs dir:

   ```bash
   python -m tools.planner merge-runs data/runs/f1f2-v3/runs ~/logs/burst/FF_RUN/tasks/*/out/runs \
       ~/logs/burst/MAIN_RUN/tasks/*/out/runs --plan burst_plans/f1f2-v3/plan
   ```

   What `merge-runs` does:
   - It takes each source's latest entry per planner key.
   - It **accepts** identical duplicates from preempted reruns. Comparison ignores wall time, `plan_dir`, `timing.json`, `stderr.log`, `relocated.toml` and the manifest's `relocated` block.
   - It **supersedes** an `error` entry with a finished one.
   - It **refuses** any other conflict and writes nothing.
   - It checks completeness and membership against the plan (`--plan`, else the existing `plan_dir` recorded in the entries, else `<out>/../plan`): extra keys always fail; missing keys fail unless `--allow-partial` downgrades them to a warning.
   - It records that plan dir as each entry's `plan_dir`.

7. **Analysis**, on the orchestrator, exactly as for a local run:

   ```bash
   python -m analysis report  data/runs/f1f2-v3/runs --out data/runs/f1f2-v3/report --plan burst_plans/f1f2-v3/plan
   python -m analysis figures data/runs/f1f2-v3/runs --out data/runs/f1f2-v3/figs --plan burst_plans/f1f2-v3/plan
   ```

   `--plan` supplies q_min (the spec's, 0.95 for v3) and the plan join (planned candidate universes, complete seed-matched replications); without it every selection is labeled exploratory.

   **Failure-free re-billing:** it reads each failure-free run's `provider.toml`, which the runner copies beside the run. The provider path in `run.toml` belongs to the worker that made the plan.

   **Event-conditioned cells:** `--analytic-rk` still opens the absolute `fit` paths in `plan.json`. This does not affect f1f2-v3, which has no event-conditioned runs.

Keep `burst_plans/f1f2-v3/` (`sizing.json` and `plan/`) with the results; for example, copy it to `data/runs/f1f2-v3/`.

## 4a. Run output levels (`--outputs`) and backfill

Run outputs v1 (`docs/schemas.md` §6.7, `docs/design/outputs.md`) adds Parquet tables and `outputs.json` to every run dir. The level is a `spotlab-run` flag, never a `run.toml` key, so it changes no id, planner key, `spec_hash` or `sizing.json` pin:

| Level | Adds (besides the always-written core files) | Intervals fleet / role / replica |
|---|---|---|
| `minimal` | `actions`, `ts_fleet`, `ts_role` | 60 / 60 / – s |
| `standard` (binary default) | + `ts_replica`, `requests`, `sessions` (closed loop) | 10 / 10 / 10 s |
| `full` | + `flows` | 1 / 1 / 10 s |

**Choosing the level for a sweep:** append `--outputs L` to `task.sh run` / `task.sh size` (passed to `python -m tools.planner run|size`). Without it the runner passes no flag, and a new binary writes `standard`. Pinned old binaries keep working. Collect with `burst collect RUN_ID --outputs` as usual. A preempted-and-rerun duplicate at a higher level supersedes the lower one when the core files agree (`tools/planner/outputs.py`).

**Backfill:** re-run finished runs at a higher level with a newer binary. The new files are installed only if the core set (summary minus the v1 keys, `instances.jsonl`, filtered `instance_events.jsonl`) reproduces:

```bash
python -m tools.planner backfill-outputs data/runs/f1f2-v3/runs --plan burst_plans/f1f2-v3/plan \
    --bin bin/spotlab-run --outputs standard --select headline      # or --keys @FILE, --dry-run
```

On burst, run it in a task with the runs dir shipped in or collected, like `merge` (`task.sh` exposes no `backfill` subcommand). `outputs.json.backfilled_from` records both binaries.

**Overhead benchmark:** `tools/bench/outputs_overhead.py` (`task.sh bench`). It runs one config with the pre-change binary (`legacy`, no flag) and with the new binary at each level, alternating, on an otherwise idle worker. The acceptance is: at `standard`, median wall ratio ≤ 1.05 and peak RSS ≤ +50 MB versus legacy, and identical simulation results. Both binaries are built locally with `tools/cargo_shared.sh` and shipped untracked in `bench-bin/` (the stamp becomes `-dirty`):

```bash
tools/burst/stamp.sh --allow-dirty
burst run --wait --max-hours 2 -- bash tools/burst/task.sh bench --config tools/bench/f1f2_v3_p5_tp4x6_h30.toml \
    --bin-legacy bench-bin/spotlab-run-legacy --bin-new bench-bin/spotlab-run --reps 5
```

The table is in the task log and in `$BURST_OUT/bench/{table.md,results.json}`.

## 5. Relocatable plans and stable run ids

**How a plan moves between hosts:**
- A plan records its roots in `plan.json` `options`:
  - `root`;
  - `data_root`;
  - `data_dir` (the resolved `data/` target);
  - `out`.
- Its run TOMLs hold absolute paths under those roots.
- On another host, `run` maps each recorded root to the local one, longest prefix first:

  | Recorded root | Local root |
  |---|---|
  | plan `out` | the plan dir given to `run` |
  | `data_dir`, `<data_root>/data` | the local `data/`, resolved |
  | `root` | `--root` |
  | `data_root` | `--data-root` |

  `--root` and `--data-root` default to the recorded root if it exists here, else this checkout and `$SPOTLAB_DATA_ROOT`. `task.sh run` always passes the worker's checkout.
- The runner writes the rewritten config to `<work>/relocated.toml` and runs `spotlab-run` on it. The plan is never edited. `spotlab-run` is unchanged.

**How the planned identity is restored.** `spotlab-run` hashes the whole parsed TOML (`run_id`) and its `environment`/`lifecycle`/`network`/`provider` sections (`env_id`), paths included. A relocated config therefore gets different ids. After the run the runner does three things:
1. It recomputes both ids of `relocated.toml` in Python with `ids.id_of`, an exact mirror of Rust's canonical JSON (`serde_json` / `zmij`) plus `key_hash`, and requires them to equal the ids Rust wrote. If they differ, the run is recorded as an `error`; nothing is guessed.
2. It sets the manifest's `run_id` and `env_id` to `ids.id_of` of the **planned** TOML, keeps the relocated ids under `manifest.relocated`, and puts the planned text back in `run.toml`. `relocated.toml` stays in the run dir as the record of what actually ran.
3. Because step 1 shows the mirror reproduces Rust exactly for this file, the restored ids are what `spotlab-run` gives the planned TOML on the planning host.

`tools/tests/test_burst.py` runs the same plan in place and after moving its roots, using the real binary when it is built: the run ids match `ids.id_of` (the planner key) and `summary.json`/`run.toml` are byte-identical.

**Budget reduction:** a relocated runner refuses to apply reduction rules itself, because re-planning would write local paths into every TOML and change every key.

## 6. Local smoke test of the burst scripts

This is how `task.sh` was checked without burst:
1. Copy `git ls-files -co --exclude-standard` into a temp dir (no `.git`).
2. Stamp, and put the main checkout's current `bin/` there with a `bin/.burst-ready` sha file, which skips the cargo build.
3. Fake `BURST_ENV`, `BURST_OUT`, `BURST_DATA`, `CARGO_HOME` and `CARGO_TARGET_DIR` as temp dirs, with `BURST_DATA/spotlab-inputs` staged by `stage_inputs.sh`.
4. Set `SPOTLAB_PYTHON=.venvs/tools/bin/python` and `SPOTLAB_BUILD_ROOT=<tmp>`.
5. Run:
   - `task.sh plan $SPEC --stage shapes $T`;
   - `task.sh run burst_plans/<plan> --shard 0/1`;
   - `task.sh merge`;
   - `task.sh test-py`.
