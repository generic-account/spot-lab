# Legacy vLLM 0.32 fixes (L1–L4), duplicate KV copies, B1

**Date:** 2026-12-05.
**Branch:** `legacy-vllm-fixes` (from main `1222fb5`, merged with `origin/b1-diagnosis` `36ee7d2` and then main `e6261b3`).
**Follow-up to:** `legacy-gate-result.md` (L1–L4), `recovery-gate-result.md` + `b1/README.md` (B1), and a Codex review of the first fix commit (duplicate copies, reference `kv.py`, PP re-admission test).

## Verdict

The legacy (non-pipelined) engine now follows the same vLLM 0.32 KV rules as the PP path, through one shared code path. The legacy gate passes on every fixture with quirks **off**. B1 is fixed and the recovery gate's replay slice is exact. The PP gate stays event-identical.

The effect on past results is small:
- one golden (`kv_preemption`) moves by about 1 %;
- the PP1 reference's `nic_burst` case moves by 0.05 %;
- every other golden and the planner are unchanged.

No past result needs re-running for these fixes (see "Affected past results").

## 1. What changed

| # | Fix | Code | Regression test (fails without the fix) |
|---|---|---|---|
| L1 | Publish only **full** prompt blocks, up to `min(computed + scheduled, num_tokens)`, for every P. The PP-only `full_blocks_only` flag is gone. | `kv_cache/manager.rs` (`path_target`), `kv_cache/radix.rs` | `scheduler.rs`: `legacy_l1_a_partial_prompt_block_is_not_a_prefix_hit`, `legacy_l1_readmission_hits_only_full_blocks` |
| L2 | Hash full **output** blocks for legacy too. `extend_output_hashes` moved from `pp.rs` into `scheduler.rs` and runs for every P on HBM-only workers. Freed full blocks join the LRU tail; unhashed blocks are reused first. | `scheduler.rs`, `radix.rs` | `legacy_l2_freed_full_output_blocks_are_hashed_and_join_the_lru_tail` |
| L3 | `long_prefill_token_threshold` applies only when running + waiting > 1 (`long_prefill_cap`, shared with PP; pending transfers and storage loads count as waiting). | `scheduler.rs` (`prefill_cap`) | `legacy_l3_a_lone_request_is_not_clipped_by_the_threshold` |
| L4 | Prefix hit capped at `num_tokens − 1` (prompt + output), not `prompt − 1` (`usable_cached_tokens`, shared with PP; `peek_prefix_cache` uses the known length). | `scheduler.rs`, `manager.rs` | `legacy_l2_l4_readmission_hits_its_own_output_blocks_up_to_num_tokens_minus_one` (hit (32, 4) at 20 outputs; block-aligned (16, 16) at 16) |
| B1 | `Flows::ensure_rates` settles lazy transfers (`integrate(now)`) before `recompute_rates`, outside bucket mode. This is the patch from `b1/b1-fix-and-tests.patch`. | `kv_cache/flows.rs` | `b1_rate_change_after_lazy_advance_keeps_completion_time`, `b1_cancel_after_lazy_advance_reads_correct_delay` |
| C1 | **Duplicate copies** (vLLM `BlockHashToBlockMap`). A full block a request computed itself, whose hash is already cached, is a separate physical copy with its own identity, refcount and free-queue position. Lookups return the first copy inserted. When a copy is evicted, the hash survives in the others. | `radix.rs` (`DupSet`, extras, ghosts), `manager.rs` (`own_from`, `allocate_blocks_sharing`), `request.rs` (`kv_extras`) | `pp.rs`: `a_freed_first_copy_is_free_while_a_duplicate_is_held` (C waits; an unrelated U recycles A's copy and the prefix still hits B's), `both_copies_are_cached_and_evicted_oldest_first`, `a_freed_duplicate_joins_the_lru_tail_not_the_head` |
| C2 | Reference `tools/pp_reference/kv.py` keeps every copy per hash, in insertion order, and eviction removes only the recycled block id. | `kv.py`; new event-gate fixture `fx_duplicate_copy_survives` in `gate_run.py` | `tools/tests/test_pp_reference.py::test_kv_keeps_every_duplicate_copy_and_evicts_only_the_recycled_one`; the fixture (C starts at 16 tokens) |
| C3 | PP re-admission after a stale drain: forced preemption, stale output drained, re-admitted at (start 32, 4 tokens) with 16 prompt + 20 committed tokens, and at (16, 16) for the block-aligned known length. | test only | `pp.rs`: `readmission_after_a_stale_drain_schedules_past_surviving_output_blocks` |

L1, L2 and L4 share one code path with P > 1: `path_target`, `extend_output_hashes`, `usable_cached_tokens` and `long_prefill_cap` are used by both the legacy scheduler and `pp.rs`. The PP-only copies of these functions are deleted.

### Model of duplicate copies (radix)

The radix tree keeps a contiguous resident prefix per (node, worker), so a second physical copy cannot be a tree path. It is stored as an **extra** instead: a block id owned by the request (`kv_extras`).
- An extra is either **live** (its owner holds it) or **free** (stamped into the LRU order like any free run).
- A tree block pinned only by extra owners is a **ghost**: it is the first copy, now free, so it counts as free and is evictable, while lookups still hit it.
- `own_from` = the first block a request computed itself. Blocks resident from there on are duplicated, not shared.
- `take_free` evicts in global LRU order across runs and free extras. When a tree block with free extras reaches the head, the oldest free extra goes first, and the tree block is re-stamped as its own run. This keeps the tree prefix-closed: it approximates vLLM, which could free the tree copy first while a later copy keeps the hash. The approximation only changes which of two identical copies survives, never whether the hash survives.

### Other call sites

- **Hand-off and migration landings** (`allocate_blocks_sharing`) share the transferred context, so a landed request does not count its own transferred blocks as duplicates.
- **IL session test** (`simulator.rs`) was re-expected. The old expectations encoded L1: the prefill worker published the partial last prompt block. Now `s1.cached = ⌊200/bs⌋·bs` and `s2.cached = ⌊260/bs⌋·bs`.

- **IL integration tests re-expected:**
  - `tests/engine_seams.rs` `kv_events_carry_the_requests_local_hashes` expected every prompt block to be stored, including the 13-token partial last block (L1). It now expects a's 3 full blocks and b's 1 new full one.
  - `tests/fixed_topology_regression.rs`: four of the five bit-exact fingerprints were re-recorded. The speculative scenario is unchanged. Per-request dumps were diffed against origin/main. All 120/120 requests still complete. Cached-token totals move by −0.1 % to +5 %, with the largest gain in the disaggregated case: full blocks now survive pressure because unhashed blocks are reused first. Completion times move by ≤ 2.5 ms in three scenarios, and by −16 to +34 ms in the tiered one (38 of 120 requests changed).

## 2. Golden and reference diffs (before → after)

### `spotlab/tests/golden` (recaptured at `f099c71`)

| Fixture | Before → after |
|---|---|
| `kv_preemption` | 240/240 completed in both. TTFT mean 10.41 → 10.54 s (+1.2 %), p50 6.22 → 6.46. e2e mean 12.87 → 13.03 (+1.2 %), p50 8.78 → 9.39. TPOT mean +0.8 %. SLO-met interactive 77 → 75. `queued_at_t_end` 12 → 13. |
| all others | No metric moves. Only additive summary fields appear (`hist_by`, `occupancy`, `router`, `slo_fail`), from main's schema since the last recapture. |

`kv_preemption` is the only golden with KV pressure and repeated prefixes. It moves because duplicate copies now occupy real blocks (C1), and partial blocks no longer give free hits (L1). Both make the cache slightly less generous, which is the vLLM behavior.

### `tools/goldens/pp1_reference.json` (recaptured, `BASE_COMMIT` = `b6f6362`)

Checking the new binary against the **old** reference:

| Case | Artifacts differing | Size of the move (old → new binary) |
|---|---|---|
| `kv_preemption` | 22 | as in the golden above |
| `nic_burst` | 18 | 240/240 requests. TTFT mean 35.717 → 35.699 s (−0.05 %), e2e mean 104.80 → 104.75 s (−0.05 %), largest per-request change 0.106 s. `instances.jsonl` and `instance_events.jsonl` byte-identical. Only occupancy and request timing move. |
| other 14 fixtures | 0 | |
| planner (18 TOMLs, candidate/run IDs) | 0 | |

`nic_burst` moves because of L1/L2 (KV-utilization and waiting time shift), not B1: its instance timing is identical, and the B1 patch alone leaves the goldens byte-identical (`b1/README.md` §3). The new reference matches all 16 fixtures × 3 output levels and the 18 planner TOMLs.

## 3. Gates

Final gates ran on the merged commit `f40b1e2` (this branch plus main `e6261b3`, per-stage PP timing), in one burst run, `bf5053f2e44848cb9948a656211a32cf`. Earlier runs on `6906d7a`/`5af6994` are listed for the record.

| Gate | Command | Result |
|---|---|---|
| Full test suite | `tools/burst/task.sh test` (in run `bf5053f2…`) | **PASS**: Rust 938 passed / 0 failed (`-p inference-lab -p spotlab-core -p spotlab`); pytest 930 passed, 13 skipped |
| Legacy gate (quirks off) | `tools/pp_reference/legacy_gate_burst.sh` (same run) | **PASS, exact on all 36 case runs**: 8 fixtures (including `fx_prefix_partial_block`, `fx_kv_pressure`, `fx_threshold_lone`), 4 Mooncake Stage 1 slices, and 8 workload cases × 3 seeds. Every metric has exact = 1.00 and thr_err = 0. Before the fixes, `mooncake_saturated` was only 0.11 exact. The quirk-emulating reference now **fails** on the three fixed fixtures (min_exact 0.00 / 0.00 / 0.33) and is no longer exact on the Mooncake slices (0.11–0.70): the quirk switches are not needed. pytest_rc 0, gate_rc 0. |
| PP event gate, both stage-timing modes | `tools/pp_reference/gate_burst.sh` (same run) | **PASS**: 102/102 case lines `events=equal` across `equal` and `per_stage` modes × 3 seeds, including `fx_duplicate_copy_survives` in both modes. pytest_rc 0, gate_rc 0. |
| Recovery gate | `python -m tools.recovery_reference.compare --slices` (local, on `f40b1e2`) | Scripted scenarios: the same documented C1 (2 approximate drain fates in s5/s9/s10) and D1 (`promoted_s`) differences as before, nothing new. **Slices: `slice_r2_cluster_drain` 0 / 725 mismatches, `slice_r2_cluster_replay` 0 / 679**. The replay slice's instance-7 late load (B1) is gone. |
| `golden_reproduces`, pp1 `check`, IL lib + integration tests | local, on `f40b1e2` | pass. PP1 reference matched (16 fixtures × 3 levels, 18 planner TOMLs). IL 482 lib + 28 `engine_seams` + 5 `fixed_topology_regression`. |

Earlier burst runs:
- `a1c475701bb649fba4ebfc6faecb700a` (full tests on `6906d7a`) found the two IL integration tests that encoded L1 (§1).
- `b3246bc2b1874331b0016665f8dfd94f` (`test-rust --no-fail-fast`) confirmed those were the only Rust failures.
- `4d11f0b0821a4ba795a9ef6c528e315c` (legacy + PP gates on `6906d7a`): same verdicts as the final run.
- `e0a0e23cb1bb42b48732df28505b0c7c` failed on Colab infrastructure (nothing ran).
- `7a96f07e4493410e80e81690da464ab4` was cancelled for the main merge.

## 4. Affected past results

- **Stage 1 and other legacy-engine results** (single-instance, P = 1). The legacy gate measured the old L1/L2 divergences at TTFT p95 ≤ 9e-4 and throughput error 0 on the Stage 1 trace. L3 had no effect: every stored run uses threshold 0. L4 was never observed. Duplicate copies only matter under KV pressure with repeated prefixes (`kv_preemption`: about 1 %). No re-run is needed; a re-run would pick up the fixes automatically.
- **B1:** see `b1/README.md` §4. One late replacement in 52 on the gate slices, before t_warm and refunded. 0 of 29 in the scanned stored runs. No re-run is needed.
- **PP results:** the PP path already had L1–L4. It gains C1 (duplicate copies) and C3 (test only). The PP gate stays event-identical, and the reference now models duplicates too.

## 5. Decisions (defaults, overridable)

1. Output blocks are hashed only on HBM-only workers (`kv.num_tiers() == 0`), as on the PP path before. Tiered workers keep their existing behavior.
2. Hand-off and migration landings share their transferred context. Those blocks are not duplicates.
3. L3 counts pending transfers and storage loads as "waiting".
4. The radix stays prefix-closed. With free duplicates, the oldest free *extra* is evicted before the tree copy (§1). This is exact for whether a hash survives, and approximate for which copy survives.
5. Resident blocks in a request's own-computed region are duplicated, not counted as hits (matching vLLM's admission-time hit computation).

## 6. Files outside `src/`

- `tools/pp_reference/kv.py` and `tools/pp_reference/gate_run.py`: C2 and the new fixture, as allowed by the coordinator.
- Not touched: `pp_stage.rs`, `spotlab/src/pricer.rs`, `tools/planner/pp.py`, `tools/planner/sizing.py`, `analysis/`.

## 7. Open item

The radix change (`DupSet`, ghosts, the re-stamp in `take_free`) has had only a self-review, because this task ran without subagents. An independent review is recommended before the next sweep.

## 8. Round 2 — physical copies, publication frontier and NIC accounting

The round-1 claim about substituting copies does not hold. A hit removes the first published surviving copy from the free queue. Switching its release stamp with a duplicate's can change which unrelated hash is evicted.

Round 2 replaces `DupSet`, ghosts and stamp substitution with physical copy records. The change stays within the KV allocation and ownership path. Each copy holds its own refcount, and release queues zero-ref copies in reverse request order across both shared and independently computed blocks. A peer reader takes a ref on the same first copy as a local hit. Recycling removes only the selected copy and advances the source version even if the hash survives. The radix still indexes prefixes and tier ranges, and prefix lookup stops at the first missing hash.

Legacy scheduling passes the scheduled frontier separately from lookahead reservation and caps publication at the known sequence length (A4). A NIC capacity change settles elapsed transfers before applying the new divisor to NIC-seconds.

Five Rust regressions cover the original scenarios. The two duplicate LRU cases also run through the PP event gate, with explicit expected starting offsets. The Python reference already releases physical blocks in reverse order and retains the first surviving copy in publication order.

## 9. Round 3 — tiered promotion ownership

- Peer fetches remember the physical source copies selected at submission. If a source generation changes before completion, only the prefix whose selected copies survive can land. A surviving duplicate cannot substitute for a recycled copy.
- Each transfer owns its source pins. Peer pins carry copy IDs and store source pins carry a pin ID that survives radix splits and merges. An extension can consume an earlier transfer's destination landing tags while the earlier transfer retains and releases its own pins.
- Requests hold copy IDs for both resident and reserved blocks. A reservation keeps its ID on publication. A running request that fills a private block beside a pending landing publishes its own copy, and release walks the request's copies in reverse token order.

Three Rust regressions exercise an unpinned fetch after recycling its source, a one-block extension that drains before the three-block original fetch, and a P=1 prefill that releases its copy after a failed peer fetch recomputes the same hash.

The existing split-node partial-landing test now takes a cache hit on the first block before allocating a divergent suffix. This keeps the selected first source copy held while the second is recycled, so the test still checks a one-block landing.

The final tree passed 132 KV-cache tests, 16 PP scheduler tests, the promotion-cancellation test, and all 28 engine-seam tests. All five fixed-topology fingerprints matched exactly.

The full-suite burst (`1b1a885a9901444c9c473639a2bd4a60`) ran before the split-node test setup was corrected. Rust stopped at that test after 489 passes, before the golden comparison. Python reported 930 passes and 13 skips.

The PP event gate (`6b8a1744ef144f8c8cea726220d05c64`) matched all 106 case traces across both timing modes. Its 55 Python reference tests passed. The gate used a snapshot taken before the final tiered lookup and pin cleanup changes. The SpotLab golden comparison and standalone PP1 reference check remain outstanding.
