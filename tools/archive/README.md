# Archived one-off tooling

Scripts that produced a recorded result once and are not part of the pipeline (planner, runner,
validation harness). They are kept so the recorded "Reproduce" steps still work; git history has
their earlier paths. Nothing in `tools/planner`, `tools/tests` or the Rust crates imports them.

| Archived path | Former path | Used by | Notes |
|---|---|---|---|
| `first_eviction/gen_configs.py` | `tools/first_eviction/gen_configs.py` | `data/runs/first-eviction*/report.md` "Reproduce" | Writes the run.v2 configs of the first-eviction sanity runs. Run as `python tools/archive/first_eviction/gen_configs.py 12`. |
| `first_eviction/analyze.py` | `tools/first_eviction/analyze.py` | same | Per-run summary (cost, $/SLO-request, Q, latency, losses, refunds). |
| `aisim_probe/` (`Cargo.toml`, `src/main.rs`) | `tools/aisim_probe/` | step-0 spike (arch §11.3 step 0) | Standalone crate calling AISim's compiled timing engine from Rust (`info`/`grid`/`eval`/`bench`). Superseded by `spotlab::pricer::AisimPricer`. Excluded from the workspace; build with `cargo build --profile sim --manifest-path tools/archive/aisim_probe/Cargo.toml`. |
| `aisim_probe/compare.py` | `tools/aisim_probe/compare.py` | step-0 spike | Checked the Rust direct call against AISim's Python path. |
| `lowering_audit/agentx_lowering.py` | `tools/validation/agentx_lowering.py` | `data/validation/ff-dsv4-flash-fp8-h100-vllm-tp8/report-lowering.md` | AgentX prefix-identity audit (trace vs AISim's weka lowering vs the SpotLab adapter); `matched` builds a session file with AISim's block identity. |
| `lowering_audit/aisim-weka-lower.rs` | `spotlab/src/bin/aisim-weka-lower.rs` | same | Dumps AISim's native Weka lowering as JSONL (input of `agentx_lowering.py --aisim-dump` / `matched`). To rebuild, copy it back to `spotlab/src/bin/` and re-add its `[[bin]]` entry (`required-features = ["aisim"]`) to `spotlab/Cargo.toml`. |

`tools/aisim_probe/compile_spec.py` is **not** archived: the planner, `tools/validation/bench` and
`AisimPricer` docs use it to compile AISim specs.
