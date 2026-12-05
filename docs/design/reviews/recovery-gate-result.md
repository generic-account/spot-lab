# Recovery gate: independent cross-check of spot economics and recovery

**Date:** 2026-12-05. **Branch:** `recovery-gate` (from `origin/main` 19292dc). **Binary:** `bin/spotlab-run` built from that commit (`--profile sim`).

**Verdict: PASS, with one suspected Rust bug (B1, small and rare) and two documentation gaps (D1, D2).** Billing, refunds, lifecycle timing and replacement startup agree exactly with an independent model in every scripted scenario and in two real-trace slices:
- 14 runs;
- about 2,600 compared fields;
- every per-instance bill category and every summary bill within 1e-6 relative, most bit-equal.

Request fates agree exactly wherever the reference can predict them exactly. The only request differences are the 2-of-64 cases that the reference itself flags as approximate.

No past result (Stage 1, F1/F2, first-eviction, frontier) needs to be redone for billing or recovery-path reasons. B1 can delay a replacement's readiness. It hit 1 of 52 replacements in the replay slice, outside the costed window there. Its effect on past results is bounded below.

## 1. What was built

`tools/recovery_reference/` is a small Python model. It does not import `analysis/`, `tools/planner` or any simulator code. It was written from these sources:
- docs/schemas.md §2.1, §3, §6.3, §6.5, §6.7.3, §7 (`Timeline`, `Bill`);
- arch.md §5.2, §5.3, §6.2, §8.4, §12.4;
- availability.md §3.4–3.6;
- the `[network]` doc in `driver/config.rs`;
- `providers/aws.toml`.

| File | Role |
|---|---|
| `model.py` | Fleet, scripted events, drain / replay / OPF reactions, lifecycle (pending → boot → weight load → init → ready; notice; kill), AWS billing (per-second from `running`, 60 s minimum when the end is in the window, all in-window charges refunded on a provider kill at age < 3600 s even after the window, noticed-time precedence, promotion latency billed as standby), replica-level availability, request fates |
| `config.py` | run.v2 TOML + provider + model TOML → inputs. The weight load uses the documented streaming rule with no contention: k flows per instance, each at min(per-client/k, single-flow × streams, D/k, NIC/k) |
| `scenarios.py` | Writes the scripted TOMLs and a synthetic workload (5,000 requests at 10/s; output 2,000 tokens; every 100th has 100,000, which outlives a 120 s notice) |
| `compare.py` | Runs `bin/spotlab-run --outputs full` and the reference, then compares field by field. The adapter reads only documented outputs: `instances.jsonl`, `instance_events.jsonl`, `summary.json`, `requests` / `ts_role` / `flows` parquet |

**Reproduce:**

```
python -m tools.recovery_reference.compare [--slices] [--json out.json]
```

Use `.venvs/tools` and run from a checkout with `bin/`. `--slices` needs `data/`.

**Reference inputs that are not independent:**

- **Victim selection for severities other than "fraction 1.0".** Count and trace severities depend on keyed U draws, which belong to the environment model, not the recovery path. For these the reference takes the realized victim ids from the simulator's `notice` rows. It checks that each one is exposed under its own rule, and computes everything downstream itself.
- **Request placement and timing.** These come from the failure-free run of the same fleet (`s1_no_evictions` requests table). Up to the first notice, the event run is identical to it.

## 2. Scripted scenarios

**Common setup:**
- Llama-3.1-8B on IL roofline; p5.48xlarge, TP8, 3 replicas, so 3 instances with k = 1.
- Window [0, 600) s; discount 0.6.
- Spot $22.016/h ($0.0061156/s); on-demand $55.04/h ($0.0152889/s).
- Lifecycle: pending 15 s, boot 10 s, weight load 16.06 GB at 2 GB/s = 8.03 s, init 5 s. A replacement launched at t is running at t + 15 and ready at t + 38.03.
- Warm-start instances have `running_s` = −3601 (never refund-eligible).

"Expected" below is hand-computed from those numbers. "Healthy degraded" is the time with fewer than 3 healthy (joined, un-noticed) replicas in the window. Fates are counted as **ref / sim**.

| Scenario | Expected total $ (hand) | Reference | Simulator | Key timeline (all three agree) | Healthy degraded s (ref / sim) | Request fates (ref / sim) |
|---|---|---|---|---|---|---|
| s1 no evictions (1 spot + 2 OD) | 3.669333 + 2×9.173333 = **22.016000** | 22.016000 | 22.016000 | – | 0 / 0 | – |
| s2 one kill, 120 s notice, drain@kill | 18.346667 + 220 s spot (1.345422) + replacement 235→600 (2.232178) = **21.924267** | 21.924267 | 21.924267 | notice 100, kill 220, launch 220, running 235, ready 258.03 | 158.03 / 158.03 | in_place 54/54, at_kill 10/10 |
| s2n same, drain@notice | 18.346667 + 1.345422 + 115→600 (2.966044) = **22.658133** | 22.658133 | 22.658133 | launch 100, ready 138.03 (overlaps the victim) | 38.03 / 38.03 | 54/54, 10/10 |
| s2r same, replay@notice | **22.658133** (kill_workers at notice; noticed precedence bills it as `noticed`, not `idle`) | 22.658133 | 22.658133 | kill_workers 100 | 38.03 / 38.03 | at_notice 64/64 |
| s3 zero notice | 18.346667 + 100 s (0.611556) + 2.966044 = **21.924267** | 21.924267 | 21.924267 | notice = kill = 100 | 38.03 / 38.03 | at_kill 64/64 |
| s4 two correlated kills at 100 (2 spot) | 9.173333 + 2×1.345422 + 2×2.232178 = **16.328533** | 16.328533 | 16.328533 | both replacements launch at 220, ready 258.03 | 158.03 / 158.03 | 57/57, 10/10 |
| s5 kill during the replacement's weight load (2 s notice) | victim 102 s (0.623787) + replacement 1 refunded (life 15 s; 45 s minimum top-up then a full refund of **0.366933**) + replacement 2 147→600 (2.770347) + 18.346667 = **21.740800** | 21.740800 | 21.740800 | repl. 1 launch 102, running 117, loading 127–135.03, noticed 130, killed 132, never ready; repl. 2 launch 132, ready 170.03 | 70.03 / 70.03 | in_place 17/19, at_kill 47/45 (C1) |
| s6 OPF, OD standby promoted at notice | 18.346667 + 1.345422 + standby 9.173333 (standby 0–105, serving 105–600) + spot standby replenished at kill (235→600, 2.232178) = **31.097600** | 31.097600 | 31.097600 | promote 100, joins 105; replenish launch 220, standby-ready 258.03 | 5 / 5 | 54/54, 10/10 |
| s7 OPF@notice, spot refused (1000 s window) → OD fallback | 18.346667 + 1.345422 + OD 115→600 (7.415111) = **27.107200** | 27.107200 | 27.107200 | fallback on-demand launched 100, ready 138.03 | 38.03 / 38.03 | 54/54, 10/10 |
| s8 replacement killed after t_end (700 s), age 585 s | 18.346667 + 0.611556 + replacement 115→600 (2.966044) refunded = **18.958222** | 18.958222 | 18.958222 | refund 2.966044 credited inside the window | 38.03 / 38.03 | at_kill 64/64 |
| s9 event hits the replacement while it is pending | 18.346667 + 0.623787 + 117→600 (2.953813) = **21.924267** (pending replacement not exposed) | 21.924267 | 21.924267 | event at 110 hits nobody | 40.03 / 40.03 | 17/19, 47/45 (C1) |
| s10 two replacements loading, one noticed mid-load (count-1 event) | survivor ready at 102 + 38.03 = **140.03** | 140.03 | 140.03 | the cancelled sibling's flows move 3.0 GB; the survivor is unaffected | match | 20/22, 47/45 (C1) |

**Not reached by scripted cases** (no scenario exercises them):
- the 60 s minimum on a **user** termination (only OPF rebalance terminates instances, and rebalance was not configured);
- sub-second lifetimes, so the per-second rounding rule is untested;
- cross-zone transfer charges (all scenarios are single-zone, $0).

## 3. Real slice

The slice uses the SkyPilot us-west-2c R2-cluster trace, `t_offset_s` = 1,015,755.6 s. Its window has 12 pool events, 10 of them in the costed window, at severities 0.25–0.75. The candidate is the first-eviction one:
- Llama-3.1-70B with AISim timing;
- p5.48xlarge TP4 × 12 replicas (6 instances), all spot;
- 3 costed hours, [3600, 14400) s;
- pending 15, boot 120, init 60;
- 48 Gbps per client, deser 40 Gbps, so the weight load is 56.44 s.

Fixtures: `tools/recovery_reference/fixtures/slice_r2_cluster_{drain,replay}.toml`. Each run takes about 60 s.

| | drain@kill: ref | drain@kill: sim | replay@notice: ref | replay@notice: sim |
|---|---|---|---|---|
| Instances (initial + launched) | 38 | 38 | – | – |
| Kills | 32 | 32 | – | – |
| Total cost $ | 294.878287 | 294.878287 | 287.674194 | 287.674194 |
| Refunded $ | 99.182143 | 99.182143 | 122.796579 | 122.796579 |
| Startup $ | 34.221609 | 34.221609 | 30.604605 | 30.604605 |
| Noticed $ | 18.346667 | 18.346667 | 16.145067 | 16.145067 |
| Healthy replica·s | 111,679.85 | 111,679.85 | 118,949.49 | 118,949.49 |
| Healthy degraded s | 2,890.58 | 2,890.58 | 2,056.50 | 2,056.50 |
| Down s (0 replicas) | 0 | 0 | 0 | 0 |
| Failed attempts | – | 0 | – | 175 |
| Replayed (resubmitted) | – | 0 | – | 182 (= 175 failures + 7 notice re-routes) |
| Failures not at a reference victim's kill (drain) / notice (replay) | – | 0 | – | 0 |
| Counted requests not completed | – | 0 of 48,124 | – | 0 of 48,124 |

- Every replacement's ready − launch is 251.44 s (= 15 + 120 + 56.44 + 60), except instance 7 in the replay slice (B1).
- With a 120 s notice, drain finishes every touched request in place (125 requests).
- Exact per-request fates are not predicted on the slice: after the first kill, placement diverges from the failure-free run. The rule checks above (who fails, when, and that every failure is replayed) all pass.

## 4. Findings

### B1 (b, suspected Rust bug): a weight load completes late after a sibling instance's load is cancelled

> **Update:** root cause found. The real trigger is not the cancel. `Flows::ensure_rates` re-arms completions from stale bytes after a lazy fast-path `advance`. A patch and tests are in `docs/design/reviews/b1/README.md`. The "mechanism" and "affected results" paragraphs below are superseded by that file.

In `slice_r2_cluster_replay`, replacements 6 and 7 are launched at 1082.37 s, are running at 1097.37 s, and start their `wl:` flows at 1217.37 s (2 flows each, 141.1 GB, 2.5 GB/s per flow). At 1241.005 s the trace notices instance 6. The driver's `drain` (`cancelled_startup: true`) cancels 6's flows; `moved_bytes` = 59.095 GB, correct for 23.64 s at 2.5 GB/s.

- Instance 7's flows should complete at 1217.37 + 56.44 = **1273.81 s**.
- `ts_fleet.nic_s_wl` shows the network delivering at full rate before and after the cancel, and dropping to 0 by 1275 s.
- But `flows.parquet` `end_s` and the `ready_join` of instance 7 are **1288.55 s**: 14.74 s late (slowdown 1.26).

**Effect:** readiness is delayed while the instance sits in startup billing. This instance was killed at age 3222 s and fully refunded, and the delay fell before t_warm, so this run's in-window numbers are unaffected.

**Reproducer:** `bin/spotlab-run --outputs full tools/recovery_reference/fixtures/slice_r2_cluster_replay.toml OUT`, then compare `OUT/flows.parquet` rows `wl:7:2`, `wl:7:3` with `OUT/ts_fleet.parquet` `nic_s_wl` over 1217–1290 s. It needs `data/` and is deterministic.

**What did not reproduce it:**
- the k = 1 scripted version (s10);
- a k = 2 drain variant;
- a k = 2 replay@notice variant;
- a 4-spot variant where both loading replacements were hit.

The trigger is something specific to the slice's same-instant batch at 1241 s: `kill_workers` on 4 instances, one cancelled startup, and 4 notice-time launches, with AISim timing. The mechanism probably sits in IL's flow-drain re-arm (`Engine::rearm_flows` / `arm_flow_drain` after `cancel_flow_remaining`, `src/simulation/engine.rs`). Not fixed, per the brief.

**Which side is right:** the reference (and the docs: a load finishes at bytes / rate with max-min sharing; nothing documents a completion delay). AWS has no bearing.

**Affected past results:** runs where a replacement's in-flight weight load is cancelled, through a notice or kill during startup, while another load is in flight. The pooled regime fit says 86% of kills hit replacements (availability.md §2), so this can occur in high-hazard F1/F2 and Stage 1 cells. Observed frequency is 1 of 52 replacements across the two slices, with 14.7 s of extra startup. If that rate is typical, the bias is a few seconds of degraded time and cents of startup cost per run. That is small against relative comparisons, but it is one-directional: it slightly penalizes recovery-heavy policies. I recommend a targeted Rust investigation before the final F1/F2 numbers are frozen. Re-running past results is not needed unless the root cause turns out to be broader.

### D1 (d, spec ambiguity, no impact): `instances.jsonl promoted_s` is the serving join, not the promote action

In s6, the `promote` instance event is at 100 s, while `instances.jsonl` has `promoted_s` = 105 s (100 + promotion latency), equal to the `ready_join` time.
- Billing agrees under either reading: standby until 105, serving after.
- `analysis/recovery.py` already uses `promoted_s` as "capacity returns", which is the simulator's meaning.

docs/schemas.md §6.5 only lists the field. **Recommend** documenting `promoted_s` = time the promoted standby joins serving (promote action + `promotion_latency_s`). No result is affected.

### D2 (d, spec ambiguity, resolved toward the simulator): a replacement noticed during startup never joins

A replacement noticed while still starting has its startup voided by the drain (`drain` row with `cancelled_startup: true`). It never joins and `ready_s` stays null, even if its init would finish before the kill. Examples: slice drain instance 23 (noticed 9856.29 s, init would end 9862.21 s, kill 9976.29 s); replay slice instances 6 and 29. arch §8.4 and schemas §6.5 do not say this. availability.md §3.5.4 documents "a tracked drain fences startup" only for OPF.

The simulator's behavior is the realistic one: no router sends work to a node about to be reclaimed. The reference adopted it after this classification. Billing agrees either way, because noticed precedence applies. **Recommend** one sentence in arch §8.4. No result is affected.

### C1 (c, reference approximation, by design): drain fates with a short notice

With a 2 s notice (s5, s9, s10), 2 of the 47 requests the reference predicts to fail at the kill actually finish in place. Their failure-free completion time is after the deadline, but they speed up once the victim stops admitting work. The reference flags exactly these as `approx`, and no exact prediction mismatches. This is not a simulator issue.

### A (adapter fixes during the gate, not findings)

- Warm-start instances have no `ready_join` row.
- `replicas_serving` in `ts_role` counts a drained replica only until it retires empty, so it lies between the "healthy" and "serving" integrals. It is checked as a bound.
- Notice re-routes are also logged as `resubmit`.

### Reference bug found and fixed (c)

The first reference version exposed pending instances to pool events. arch §5.2 says "Exposure starts at `running`", and the simulator follows that (s9). AWS sends interruption notices to running instances only, so the simulator and the docs agree with AWS.

## 5. AWS conformance summary (docs vs simulator)

| AWS rule (arch §12.4, `providers/aws.toml`) | Simulator | Evidence |
|---|---|---|
| Per-second billing from `running`; `pending` unbilled | ✓ | s2 (220–235 unbilled), s9 |
| 60 s minimum | ✓ on provider kill (topped up, then refunded: s5); user termination not exercised | s5 |
| Spot interrupted by EC2 in the first hour: no charge | ✓ all in-window charges refunded, including noticed time and the top-up | s5, s8, slices ($99 / $123 refunded) |
| Refund resolved after the window | ✓ | s8 (kill at 700 > t_end 600) |
| Interrupted after the first hour: per-second | ✓ (warm start at age 3601+) | s2–s4 |
| Two-minute notice billed as usage | ✓ (`noticed` category) | s2, s4, s6, s7 |
| On-demand at the list price; spot = OD × (1 − discount) | ✓ | all |
| Replacement startup never instant (pending, boot, weight-load flow, init) | ✓ exactly the documented weight-load rule | all; slices 251.44 s |

## 6. Burst use

None. All runs are local: 12 scripted runs at about 10 s each, and 2 slice runs at about 60 s each.
