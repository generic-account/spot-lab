# Availability outputs fixture (docs/design/availability.md §4.0 (i), §5)

Hand-written by WP P3 from the spec and `docs/schemas.md`, before R3 existed. **R3 owns this
fixture from now on** (§4.0); P3 owns the rules that check it
(`tools/common/outputs_schema.py`: `validate_availability_blocks`, also called by
`validate_run_dir`). Tests: `analysis/tests/test_avail_schema.py`.

Files: `summary.json`, `instance_events.jsonl`, `instances.jsonl` (the three files the narrower
validator reads), plus `event_stream.txt`, the exact pre-image of `summary.event_stream.sha256`.

## Scenario

One aggregated OPF fleet, costed window [3,600, 46,800) s, `sim_end` = 46,800 s, notice lead 120 s,
probe 180 s, `subwindow_s` = 21,600 s. Pool events in `p5.48xlarge|us-east-1a|spot`:

| Event | t (s) | Window outcome | Notes |
|---|---|---|---|
| 1 | 1,800 | `opened` (u = 0.42, set = pooled) | Before t_warm: run scope only |
| 2 | 5,000 | `opened` (**u = null, set = null**) | Explicit `unavailable_s` = 600; notices instance 0 |
| 3 | 5,100 | `suppressed` (open_until_s = 5,720) | |
| 4 | 20,000 | `not_triggered` | |
| 5 | 30,000 | `not_applicable` | `cap_to` event |

Instance 0 (spot) is noticed at 5,000: the spot replacement is refused (window), on-demand
fallback 2 is accepted (`recovery … launched`, `rebalance fallback_created`). Probes at 5,180,
5,360 and 5,540 are refused; at 5,720 spot instance 3 is accepted (`prespin_started`); at its
readiness (6,000) instance 2 is drained (`committed`) and terminated on drain completion
(`drained`, 6,100). The `deficit_s` values are illustrative (zero); their semantics belong to R3/R4.

## What R3 must match

Everything below is enforced by `validate_availability_blocks` (exact key sets; extra keys fail).

1. **`pool_event` rows** carry `details.window` iff `summary.availability` is present, in the
   `WindowOutcome` serde form: `opened` = `{outcome, start_s, end1_s, end_s, d_s, u, set}` with
   `u` and `set` nullable (null for an explicit event `unavailable_s`), `suppressed` =
   `{outcome, open_until_s}`, `not_triggered` and `not_applicable` = `{outcome}`.
2. **`launch_unavailable` rows** (with availability) add `details.reason` ∈ {window, cap,
   launch_draw, od_in_spot_window}, `window_event_id` (event id or null; null for cap and
   launch_draw), `retry_at_s` (≥ the row's t_s) and `key_ns` (`active|standby:<role>`).
3. **`instances.jsonl` `purpose`** ∈ {initial, replacement, standby, fallback, rebalance} on every
   instance iff `summary.fleet_mix` is present, absent otherwise.
4. **`opf_note` rows**: `details` is the typed note, `{note: recovery, victim, phase, outcome, …}`
   with `standby` (promoted), `inst` + `market` (launched), `inst` (adopted), `at` (retry) or nothing
   (open); or `{note: rebalance, od, spot (id or null), transition, reason}` with snake_case
   transitions and reasons. P3 does not constrain the row's `instance` / `event_id` columns.
5. **`summary.availability`** = `{per_pool: {<PoolKey>: {<counter>_window, <counter>_run}}}`
   for counters events, opened, suppressed, not_triggered, not_applicable, coverage_s, refusals.
6. **`summary.fleet_mix`** = per role `{realized_spot_share (null or [0, 1]),
   od_fallback_instance_s, deficit_s, rebalance: {10 counters}, subwindows: [{k,
   realized_spot_share, od_fallback_instance_s, deficit_s}]}`. **P3 contract choice** (§5 says
   only "the same share and seconds per sub-window"): `subwindows` has one entry per
   `summary.subwindows.items` entry, and is `[]` when `subwindow_s` is unset.
7. **`summary.event_stream`** = `{version: "pool_event_stream.v1", cutoff_s = t_end, n_events,
   sha256 (64 lowercase hex)}`; the digest format is §5's (see `event_stream.txt`).
8. **`summary.subwindows`** = `{subwindow_s, items: [{k, t0_s, t1_s, cost, bill, n_counted,
   n_slo}], residual_cost}` with ⌈(t_end − t_warm)/Δ⌉ items, w_k = [t_warm + kΔ, min(t_warm +
   (k+1)Δ, t_end)), `bill` itemized like `summary.bill` (total = categories − refunded +
   transfer), `cost = bill.total`, `n_slo` keyed by every SLO name, `residual_cost = bill.total −
   Σ cost_k`, Σ n_counted = `summary.n_counted` and Σ n_slo = `summary.slo.<L>.n_slo`.
9. **Invariants 1–6** of §5, each in its declared scope. In addition (P3): for a pool the run used
   (all its `pool_event` rows are kept by `used_pools.v2`), the per-outcome counters equal the
   row counts in both scopes; window-scope counters never exceed run-scope ones;
   `refusals_window` counts window refusals with t in [t_warm, t_end). Conversely, every pool with
   `summary.per_pool.pool_events > 0` or with a window refusal has an `availability.per_pool`
   entry.
10. **Instance records follow `record.rs` / schemas.md** (not validated here; asserted by
    `test_review_m5_instances_match_record_rs`): `ended_s` is null for censored instances,
    `initiator` ∈ {provider, user, null}, `age_at_kill_s = ended_s − running_s` for provider
    kills only, concurrent instances of one pool hold distinct `slot`s, and the
    `launch_unavailable` `attempt` counts earlier `can_launch` calls of the same (pool, key_ns,
    slot). Where R3's fixture differs, record.rs and schemas.md win.
