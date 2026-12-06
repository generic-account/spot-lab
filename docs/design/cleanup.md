# Simplification pass (Dec 2026)

Status (2026-12-06): **complete.** The waves and the bug list merged, and the deferred-items follow-ups landed (see the Status section at the end). A second simplification pass, converging the legacy and PP paths, is in design (`docs/design/convergence.md`, not yet on main).

This plan comes from three read-only surveys of `cc54910`: Rust, Python, and the seams for multi-instance replicas and clouds. The full reports are in the hub logs for jobs 9634bb62, f7a9481a and a52d71c8.

**Goals:**
- standardize interfaces;
- deduplicate helpers;
- retire dead paths;
- leave clean seams for PP and multi-instance replicas (with survivor re-parallelization and degraded serving), more accelerators, and more clouds.

## Rules for every package

- **Behaviour-preserving unless labeled otherwise.** Golden replay (`spotlab/tests/golden.rs`, `golden_reproduces`) must stay bit-identical. Plan TOMLs, run IDs and Parquet must stay byte-identical where a package touches them.
- **Bug fixes that change outputs** are separate small packages (list B below). They are never folded into a refactor.
- **Compatibility horizon (default, owner may override):**
  - Keep readers for old artifacts: run.v2 IDs, legacy JSONL and v2 replay fixtures. They are needed for report reproduction.
  - Delete only code with no callers, or test scaffolding living in runtime code.
- **Escalate; don't decide alone.** Complex bugs, anything that would change outputs, and rearchitecture choices go to the orchestrator as `HUB_NOTE[question]` or `HUB_NOTE[blocked]`.
- **Stay in your file scope.** If you need a file outside it, say so in a note.

## Wave 1: low risk, parallel, no output changes

| ID | Scope | Change |
|---|---|---|
| R1 | `src/simulation/keyed.rs`, `spotlab-core/src/keyhash.rs`, Cargo manifests | One keyed-randomness implementation. Keep both import paths and every key byte. |
| R2 | `spotlab/src/driver/record.rs`, `spotlab/src/driver/outputs.rs` | One ordered transfer-charge stream for summary, period bills and Parquet. Keep attribution times and float addition order. |
| R3 | `spotlab/src/kv_cache/flows.rs`, `spotlab/src/driver/{mod.rs,tests.rs}`, `spotlab/src/driver/build/hardware.rs` | Move test scaffolding out of runtime code: `WeightLoad::Fixed`, the old allocator oracle dispatch, and the test-only `resolve_hardware` wrapper. |
| P1 | `tools/common/`, `tools/adapters/`, planner `ids.py`, `sizing.py`, `plan/common.py` | Shared file-digest and sidecar-path helpers. Keep missing-file behaviour, digest widths and run.v3 framing. |
| P2 | `tools/planner/runner.py` (index reader only), `analysis/{ledger,outputs,avail_grid}.py`, `analysis/research/common.py` | One run-index parser and run-discovery and optional-file reader. A torn last line stays as it is today (fix is B7). |
| P3 | planner facade and CLI, `analysis/__main__.py`, `analysis/figures/`, `tools/burst/` benchmark, `candidates.py` dead constants | Explicit imports instead of private re-exports. Remove unused internals (`REFERENCE_GPUS`; the `--allow-pending-rust` internal field, keeping the accepted flag). Keep command spellings. |

## Wave 2: interfaces (medium or high risk; after wave 1 merges)

| ID | Scope | Change |
|---|---|---|
| R4 | `spotlab/src/driver/config{.rs,/identity.rs}`, `build/{manifest,fleet}.rs`, `spotlab-run.rs` | Resolve the run once (inputs, hardware override, market mix) and feed both identity and execution from it. Use per-version serializers, keeping the v2 and v3 float encodings. |
| R5 | `spotlab/src/ff.rs`, `build/{hardware,workload,mod}.rs`, core sidecar helpers | Failure-free mode reuses the main setup primitives. |
| P4 | `tools/coverage/`, `tools/aisim_probe/`, planner `catalog.py`, burst input manifests | One timing-coverage record format with explicit artifact references. Keep both readers during migration. |
| X1 | core `provider/`, `build/{fleet,env,hardware}.rs`, planner `catalog.py`, `legacy_pricing.py`, `plan/pricing.py`, `registry.toml` | Provider and accelerator resolution: <br>• choose billing, notice and availability implementations when the provider loads; <br>• typed launch zone; <br>• explicit accelerator, AISim-system and batch-tier mapping; <br>• Rust owns billing and pool resolution. <br>AWS behaviour stays identical. |

## Wave 3: multi-instance foundation (after wave 2)

| ID | Scope | Change |
|---|---|---|
| M1 | driver `mod.rs`, `instances.rs`, `ctx.rs`, `observe`, policies, core `types` and `traits` | A stable replica ID with ordered member placements, a generation number and a state (serving, reconfiguring or orphaned). Today's behaviour is the one-member case. Notices, billing and eviction stay per instance. Simultaneous member losses apply once per replica. |
| M2 | planner `feasibility.py`, `search3.py`, `sizing.py`, `plan/{candidates,run_config}.py`, `analysis/{ledger,ff_rebill}.py` | A per-role layout with member slots and explicit replica-to-instance counts. Packing arithmetic lives in one place. PP1 is identical to today. |
| M3 | driver `build/{mod,network}.rs`, IL `graph.rs` and engine | Load plans (stage bytes, source, destination, readiness) and NIC endpoints allocated independently of workers. Current flow IDs stay unchanged. |

PP execution, survivor re-sharding and degraded serving come after M1–M3. They are separate design-reviewed features (`pp.md`).

## List B: real bugs; each fix changes outputs and is reviewed separately

| ID | Bug |
|---|---|
| B1 | An under-packed warm fleet (two TP2 replicas on one 8-GPU node with `replicas_per_instance=1`) passes planning, then fails at warm start. |
| B2 | Failure-free mode bypasses the speculative-decoding verify-width setup check. |
| B3 | A discount-priced run on `p5e.48xlarge`, which has no on-demand price, can panic at billing. Validate reachable offers, including fallback, at build time. |
| B4 | "Exact" dominance can prune the better SKU. The signature omits intra-node fabric, single-flow and burst caps. |
| B5 | Price evidence can bind to the wrong provider when instance-type and zone strings coincide. |
| B6 | A coverage-index collision lets a PP2 row replace a PP1 row, because the key omits PP and worker type. |
| B7 | A truncated final line in the run index aborts analysis; the runner tolerates it. |
| B8 | The all-spot and all-on-demand market mix is lost in ledger candidate descriptors. |

## Decisions (defaults chosen; owner may override)

- **Compatibility:** keep the old readers (see above).
- **Provider scope:** one provider per run. Replicas are whole per zone. Rust owns billing.
- **Recovery contract:** one membership interface. The vLLM restart is the baseline; SpotServe-style re-sharding is a separately labeled policy.
- **PP timing:** round model versus stage-event engine. Decided in the PP design review, not in this pass.

## Status (Dec 5) and seams handed to the PP design

All packages above are merged (main `b29bbdc`). Golden outputs were byte-identical through M3. The M1 and M3 reviews raised these items for multi-instance replicas. Each is a PP or re-sharding design input, not a current bug:

- **Readiness:** `LoadReadiness` gates one instance. PP needs a replica-level barrier keyed by (replica ID, generation), fed by each member's init. A second loss or a re-shard must invalidate stale completions. Today the physical instance's generation fences readiness.
- **Join bookkeeping:** `joining` is set on the scheduling instance but cleared via the first member. A stale entry can keep the pool gate open with zero serving workers.
- **Placement history on re-shard:** moving replica R from `[A, B, C]` to `[B]` under the same ID must keep old workers attributed to A. A later loss of C must not kill R's new leader. Today registration always creates a new ID.
- **Node liveness:** `Endpoint::Node` can address a PP member's NIC. However, `Placement::Node` refuses to reattach once the last worker on an unreserved warm survivor retires. A reserved node also stays usable after its instance dies. Re-sharding needs physical node liveness independent of workers, placement over an ordered set of member nodes, and hand-off and migration routes across member NICs.
- **Load plans:** `LoadPlan` stages are per member today, built by a single-member adapter. PP needs per-member plan construction.
- **Still deferred:** OPF counts deficits by instance (needs replica-aware OPF; PP roles reject OPF until then).
- **Done (Dec 6):** the driver applies `[capacity] on_demand_guaranteed` (X1; reservation billing not modelled); the F1/F2 research reader drops sizing probes outside the main plan (B9); migration intent is explicit (`Ctx::migration_estimate_s`), and `flow_estimate_s` infers none.
