# B1: weight-load completion armed late after a lazy flow advance

Follow-up to `docs/design/reviews/recovery-gate-result.md` §4 (B1). Status: **root cause found, patch proposed, not applied** (src/ is being edited by another agent; apply after that merge).

## 1. Symptom

In `tools/recovery_reference/fixtures/slice_r2_cluster_replay.toml`, replacement 7's two `wl:` flows (`wl:7:2`, `wl:7:3`) should finish at 1273.81 s (1217.37 + 56.44). They finish at **1288.55 s**, 14.74 s late. `ts_fleet.nic_s_wl` shows the bytes arriving on time: the network finished the work, and only the completion event fired late. The gate first blamed the sibling cancel (instance 6 at 1241.005 s). That was a coincidence of timing, not the cause.

## 2. Root cause

The bug is in `src/kv_cache/flows.rs` (memory-graph flows). The engine wiring in `src/simulation/engine.rs` is not at fault.

1. **`Flows::advance(t)` fast path.** When no transfer completes by `t` and nothing is dirty, `advance` only moves `self.now = t`. Each transfer keeps its old `last_update` and `bytes_remaining`, so progress is lazy. This is upstream IL behavior (present since the initial commit).
2. **Setters dirty rates without settling.** `add_edge`, `mark_nic`, `set_capacity` and `cancel` (and `tag` / `set_deadline_by_origin` in non-max-min modes) set `rates_dirty` but do not settle progress to `self.now`. (`cancel_remaining` does settle.)
3. **`ensure_rates` re-arms from stale bytes.** When rates are dirty, `ensure_rates` calls `recompute_rates`, which sets `next_done_at = self.now + time_to_done(t)`, where `time_to_done` reads `bytes_remaining`. For a lazy transfer that value is stale by `self.now − last_update`. The completion is therefore armed late by `(self.now − last_update)`, times the old/new rate ratio, which is 1 when the rate is unchanged.
4. The later `integrate` call does settle bytes correctly, so the byte counters and `ts_fleet` stay right. Only the completion time (`next_done_at` → FlowDrain → `end_s` / `ready_join`) is late.

**In the slice:** instrumentation (since reverted) found exactly one stale `ensure_rates` call:
- graph now = 1255.743511, max lag = 14.738372 s;
- transfers `wl:7:2` / `wl:7:3`, last settled at 1241.005139 (the instance 6 cancel);
- the dirtying calls were `add_edge` and `mark_nic` at 1255.743511, from replacements 8–11 joining the memory graph (the notice-time launches reaching boot end).

The lag equals the 14.74 s delay exactly.

**Trigger conditions** (all needed):
- a transfer in flight whose progress is lazy, i.e. at least one fast-path `advance` since its last settle;
- then a non-settling rate-dirtying change anywhere in the graph, such as another instance's node joining (`add_edge` / `mark_nic`) or a plain `cancel`.

The delay equals the time since the last settle. It does not depend on whether the change affects the lazy transfer's rate. Common settle points are any completion, submit, or `cancel_remaining`. That is why the small scripted reproducers (s10, the k = 2 variants) missed it: in them, no node joined while a load was lazily mid-flight.

## 3. Patch

| File | Contents |
|---|---|
| `b1-fix-and-tests.patch` | the fix plus two unit tests (`git apply` on origin/main at fb13212) |
| `b1-failing-tests-only.patch` | the two tests only; both fail on unpatched main |

The fix is in `Flows::ensure_rates`. When `rates_dirty`, and not in bucket mode, it calls `self.integrate(self.now)` before `recompute_rates()`. This settles every transfer to `self.now` under its old rate first. It is a no-op when nothing is lazy (dt = 0), so runs that never hit the condition are bit-identical. The tests:

- `b1_rate_change_after_lazy_advance_keeps_completion_time`: 10 B on a 1 B/s edge, submitted at 0. The steps are `advance(4)` (fast path), `add_edge("nic2")`, `advance(5)`. The test expects a delay of 5 s and completion at t = 10. Unpatched: delay 9 s, completion at 14.
- `b1_cancel_after_lazy_advance_reads_correct_delay`: a lazy advance to 2, then `cancel` of an unrelated transfer. The test expects a delay of 3 s; unpatched reads 5 s.

**Verification** (local, with the patch applied, then reverted):
- `tools/cargo_shared.sh test --profile sim -p inference-lab`: 440/440 lib tests pass, including both new ones.
- `spotlab` golden test passes, with goldens byte-identical.
- Gate re-run (`python -m tools.recovery_reference.compare --slices`) with the patched binary: the replay slice goes from 1 mismatch (instance 7) to **0**. All scripted scenarios still agree to 1e-6.

## 4. Impact on past results

The bug has been in every SpotLab run, because the fast path is upstream. It only delays the startup completion of a weight load, never other flows' bytes.

Other flow kinds (KV hand-offs, `rec:` migration) use the same completion arming, so they can complete late in the same way. Two things should make that rarer and shorter than for weight loads:
- those transfers are short;
- they settle often, at each completion or submit.

The scan below does not cover them.

**Scan of saved outputs.** `tools/recovery_reference/b1_scan.py` flags replacements with `ready_s − running_s > boot + idle_load_s + init`. It is valid only where loads cannot contend (`aggregate_gbps = "inf"`, no legacy shared source).

| Runs | Replacements | Late |
|---|---|---|
| gate slices (drain + replay) | 52 | 1 (14.74 s, before t_warm, refunded) |
| local `data/runs` (pilot-dense-h100, handoff-sanity, first-eviction-v2 where valid): 17 runs | 23 | 0 |
| F1F2 A/B cells (§4.1), 6 runs | 6 | 0 |

`first-eviction-v2` lateness is legitimate shared-source contention (multiples of 14.111 s), not B1. Its runs predate `idle_load_s`.

Stage 1 / F1F2 run outputs are not stored on this machine (plans only), so I ran an A/B instead (§4.1).

**Cost bound.** One occurrence delays readiness by at most the time since the last settle (here 14.7 s). That startup time is billed: about $0.35 for a minute of p5 spot. Degraded or deficit time grows by the same amount. The bias is one-directional: it slightly penalizes recovery-heavy policies, through more replacements and more startups.

### 4.1 A/B on F1F2 cells (clean vs patched binary)

Three `f1f2-dense-h100` long-horizon plan cells were re-run locally. All are h = 30 /instance-day, 8 replicas, rep 0, paths rewritten to this checkout:
- `05fa909881071951`: replay@notice, 50% spot;
- `c30bb8fd8f3c13f8`: drain@notice, 50% spot;
- `1c0b5dfcc846edaf`: replay@kill, 100% spot.

Each cell ran once with the clean binary and once with the patched one (`--outputs standard`).

**Result:**
- All three pairs are identical: `summary.json` is byte-identical, and `ready_s` is equal on every instance.
- Each run had one kill and one replacement in the 13 h horizon, so the sample is small. A lone replacement cannot trigger B1, because no other node joins while its load is lazy.

**What this suggests:** B1 needs two or more replacements whose startups overlap, where one loads while another reaches boot end. In F1F2 that happens only in correlated multi-instance shocks, like the gate's cluster slice. Expected incidence is below 2% of replacements (1/52 in the shock-heavy slice; 0/29 elsewhere). Each hit costs at most tens of seconds of extra startup.

## 5. Recommendation

- Apply `b1-fix-and-tests.patch` after the in-flight `engine.rs` merge. It touches only `src/kv_cache/flows.rs`, and goldens are unchanged.
- No re-run of past results is needed for B1 alone. The bias is one-directional (against recovery-heavy policies) but tiny: below 2% of replacements, at most about 15 s of startup each.
- The next planned sweep (after the perf rounds) will pick up the fix automatically.
- If exact clean-vs-patched numbers are wanted for the report, re-run the cluster-shock cells (correlated multi-kill), not independent-hazard cells.
