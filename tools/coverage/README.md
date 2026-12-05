# Step-0 coverage tooling (arch.md §4.2 P3, §11.3 step 0)

Scripts that decide which (model, GPU, backend, TP, EP) tuples SpotLab can credibly
price with AISim, and that produce the early AISim reference runs.

| File | Purpose |
|---|---|
| `candidates.py` | Candidate space (models, GPUs + AWS instance mapping, backends, TP, probe points). |
| `coverage.py` | Memory pruning, AISim compile, per-op provenance, grid envelope, mixed-step probe. One subprocess per GPU. |
| `report.py` | Merges the per-GPU parts into `coverage.json` and renders `coverage.md` (appends `coverage_notes.md`). |
| `coverage_notes.md` | Hand-written recommendations, validation summary, reference-run summary, discrepancies. |
| `reference_runs.py` | `aisim predict --stack engine --capture-per-request` runs on Mooncake and an AgentX subset. |
| `validation_points.json` | Curated published measurements (copied to `data/coverage/`). |
| `long_context.py` | ≥512k-context candidates (DeepSeek-V4-Flash-FP8, GLM-5.3-Flash, Qwen3.5-27B @1M YaRN; screened: Llama-4-Scout, MiniMax-M3, Kimi-K3): AISim KV curve at 256k/512k/1M, chunked-prefill / decode probes to 1M checked against the family's measured table grid, IL TOML KV comparison. Writes `data/coverage/parts-long/*.jsonl` and `data/coverage/long_context.json`. |
| `pp_coverage.py` | PP-stage tuples (docs/design/pp.md §7): the AISim PP1 compute spec at a stage-local TP/EP even when the whole model does not fit one instance (the memory check is recorded and relaxed to AISim's own model at `pp_size = P`, every other check kept). Targets: `candidates.PP_STAGE`. Writes `parts-pp-<mode>/*.jsonl` and `pp_coverage.json` (never `parts-pin/` or `coverage.json`); `--specs DIR` also stages the runtime specs as `<sha16>.bin`, in a pass over the parts files after evaluation (a rerun with `--specs` stages rows evaluated without it). ~25 s, <700 MB RSS for all 17 targets. |
| `long_context_report.py` | Renders `long_context.json` as the markdown tables appended to `coverage.md`. |

Long-context run (pin-mode env as below, ~4 min, <700 MB RSS):

```bash
.venvs/aisim/bin/python tools/coverage/long_context.py --out data/coverage
python3 tools/coverage/long_context_report.py data/coverage/long_context.json
```

Outputs (gitignored, main checkout): `data/coverage/{coverage.json,coverage.md,validation_points.json,parts-*/}`
and `data/reference/aisim/<tuple>/<workload>/`.

## Durable AISim venv

AISim 0.15.0 at the pinned commit `8d4c500a` was built once from source (~41 min,
see the AISim audit). The built wheel is kept outside the scratchpad so the venv can
be recreated in ~1 minute without a Rust rebuild:

```bash
# wheel + exact dependency pins (frozen from the original build venv)
ls .venvs/wheels/
#   aisim-0.15.0-cp311-abi3-manylinux_2_34_x86_64.whl   sha256 5843647c8f0bc30b...
#   aisim-constraints.txt                               (pip freeze of the build venv, minus aisim)
python3 -m venv .venvs/aisim
.venvs/aisim/bin/pip install -c .venvs/wheels/aisim-constraints.txt \
    .venvs/wheels/aisim-0.15.0-cp311-abi3-manylinux_2_34_x86_64.whl
.venvs/aisim/bin/aisim --version      # aisim 0.15.0
```

`.venvs/` is gitignored. Python 3.12.3 (system `python3`); dependencies came from the
pip cache, no system packages. If the wheel is lost, rebuild with
`maturin build --release` in `python/aisim` of the AISim checkout at `8d4c500a`
(`CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16`, ~41 min, 2.6 GB RSS).

## Op-latency data

Two sources are supported (`SPOTLAB_COVERAGE_DATA`):

- **`pin` (primary, default):** AISim's shipped pin `ai-dynamo/aisim-data@c231f32bf3510fcd1addfe613d14619a79a4c24e`
  (`aisim_core/data/op_latency_pin.json`). Downloaded once (~235 MB) into the main checkout:

  ```bash
  export AISIM_DATA_CACHE=$PWD/data/vendor/aisim_data_cache
  .venvs/aisim/bin/aisim data fetch --all
  ```

  Offline use needs the whole op-latency category (AISim verifies every manifest), then:

  ```bash
  export AISIM_DATA_CACHE=$PWD/data/vendor/aisim_data_cache AISIM_DATA_OFFLINE=1 \
         AISIM_OP_LATENCY_LOCAL=$AISIM_DATA_CACHE/ai-dynamo__aisim-data/c231f32bf3510fcd1addfe613d14619a79a4c24e
  ```

- **`aic` (secondary):** the aiconfigurator `6cd6f968` repo tables, copied to
  `data/vendor/aic_systems_6cd6f968` (99 MB). `export SPOTLAB_COVERAGE_DATA=aic
  AICONFIGURATOR_SYSTEMS_PATH=$PWD/data/vendor/aic_systems_6cd6f968 AISIM_DATA_OFFLINE=1`.
  These tables are older (vLLM 0.24.0, SGLang 0.5.14, TRT-LLM 1.3.0rc20) and lack
  several FP8 / MXFP4 tables that the pinned dataset has.

## Running

```bash
# coverage sweep (~5 min wall, <1 GB RSS per worker, 2 workers)
.venvs/aisim/bin/python tools/coverage/coverage.py --out data/coverage --parallel 2
.venvs/aisim/bin/python tools/coverage/report.py --out data/coverage
cp tools/coverage/validation_points.json data/coverage/

# reference runs (pin mode env as above)
.venvs/aisim/bin/python tools/coverage/reference_runs.py --out data/reference/aisim
```

PP-stage coverage (pin mode env as above; additive, leaves the legacy outputs alone):

```bash
.venvs/aisim/bin/python tools/coverage/pp_coverage.py --out data/coverage --specs data/timing/specs
```

`coverage.py` resumes: finished keys in `parts-<mode>/<gpu>.jsonl` are skipped.
Restrict with `--gpus` / `--models <label ...>`; `--gpus b200_sxm` adds the optional reference GPU.

## What is (not) measured

- `dispatch_kind` is `null`: it needs a Rust accessor on the compiled spec (separate Rust step, §4.2).
- Op-level compilation does not depend on `worker_type` (only FPM profiles do), so the three
  worker-type keys of a tuple share one spec hash; their provenance differs (prefill = context ops,
  decode = generation ops, aggregated = both + mixed step).
- "Compiles" is not enough: AISim compiles lazily and only fails when a query hits a
  missing table. A tuple is **usable** only if every probe point is priced; SILICON mode is
  tried first, then HYBRID.
