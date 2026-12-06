# PP experiment 1: Llama-3.1-70B on cheap pipeline-parallel replicas vs single instances

**Status (2026-12-06):** the validation ladder has run and passed (steps 1b, 2, 3, 4 and 4b, §7; step 5's published sanity points are unverified), the PP gate passed, and the per-type `pp` planner table (§5, change 1) exists. **The sweep itself has not been run.** It waits on a settled recovery option (b) and on the timing mode the sweep will use (§6). The specs are `experiments/pp_llama70b_v1.toml` and `experiments/pp_llama70b_v1_detect.toml`. The ladder specs are under `experiments/pp_ladder/`. Analysis lives in `analysis/pp_exp.py` (sweep) and `analysis/pp_ladder.py` (ladder).

**Timing label.** Default runs: "vLLM 0.32-class, sync V1 Q=P, per-stage split" (pp.md §3.3 A7: `stage_timing = "per_stage"`, AISim embedding/lm_head extras on the end stages; manifest label "per-stage (AISim layers + embedding/lm_head)"). Runs with an explicit `stage_timing = "equal"` carry "vLLM 0.32-class, sync V1 Q=P, equal-stage split"; the equal split is optimistic by about 5–11% at P = 5–8 for small-batch decode ([stage-timing research](reviews/pp-stage-timing-research.md)) and is a sensitivity only. The analysis takes each run's resolved mode from its manifest (`pp_exp.manifest_stage_split`; historical outputs without one ran the equal split) and refuses to pool modes (`check_single_timing_mode`). Absolute costs are vLLM 0.32-class. Lead with paired relative contrasts. BF16 only; FP8 is a separate experiment.

## 1. Question and hypothesis

- **Question.** For Llama-3.1-70B BF16 on spot, how does serving with pipeline-parallel replicas over cheap 1-GPU L40S instances (g6e.2xlarge, P = 5..8) compare with fewer, larger single-instance replicas? The comparison is on cost per SLO-met request and SLO attainment, under the same workload and the same eviction traces.
- **Mechanisms that pull in opposite directions:**
  - PP uses the cheapest $/GPU-hour and spreads a replica over many small spot pools.
  - A PP replica fails when any one of its P members is evicted. Under independent losses that multiplies the replica loss rate by about P. Each restart reloads every stage and re-runs coordinated init (`vllm_restart`).
  - 1-GPU L40S members hold little KV. The tightest stage of PP5 holds about 168k tokens (one full 131k sequence plus a little), so Mooncake's long prompts make PP fleets KV-bound and large (§3).
- **Hypotheses (tested, not assumed):**
  - H1: on a paired basis, PP on g6e.2xlarge is not cheaper per SLO-met request than the best single-instance shape at the headline hazard, because KV capacity per dollar is low and P-fold exposure costs restarts.
  - H2: the replica loss amplification is below P. The hypothesis is that correlated events often hit several members of one replica, so one replica loss absorbs several instance losses. This is the "correlated shocks are what hurt" hypothesis seen from the PP side. It is a hypothesis being tested, not a finding.
  - H3: the PP vs single ranking is sensitive to detection delay (0 vs 5/60/300 s), because each loss idles P − 1 billed survivors until repair.
- **Not in scope:** recovery options (b) SpotServe and (c) restart-smaller (package 5); P/D with PP (package 4); cross-zone replicas; reduced-context variants (pp.md §9, owner decision).

## 2. Shapes (from the `plan --stage shapes` dry run, 2026-12-05)

`experiments/pp_llama70b_v1.toml`: 140 shapes, 45 statically feasible, 45 after exact dominance, 18-pool universe, 3 hazard cells.

| Arm | Shape | GPUs / replica | KV tokens / replica | measured_frac | On-demand $/h per replica |
|---|---|---|---|---|---|
| PP | g6e.2xlarge TP1 PP5 | 5 | 168,416 | 0.59 | 11.21 |
| PP | g6e.2xlarge TP1 PP6 | 6 | 288,800 | 0.59 | 13.45 |
| PP | g6e.2xlarge TP1 PP7 | 7 | 406,576 | 0.59 | 15.69 |
| PP | g6e.2xlarge TP1 PP8 | 8 | 520,144 | 0.59 | 17.94 |
| single | g6e.48xlarge TP8 | 8 | 512,619 | 0.83 | 30.13 |
| single | g7e.24xlarge TP4 | 4 | 637,955 | 0.77 | 16.57 |
| single | g7e.48xlarge TP4 / TP8 | 4 / 8 | 637,955 / 1,706,529 | 0.77 / 0.85 | 33.14 |
| single | p5.48xlarge TP4 / TP8 | 4 / 8 | 454,016 / 1,338,649 | 0.66 | 55.04 |
| single | p5en.48xlarge TP2 / TP4 / TP8 | 2 / 4 / 8 | 370,583 / 1,173,601 / 2,777,820 | 0.65–0.69 | 63.30 |

- **g6e.12xlarge TP4 is infeasible** at full context: 41,000 KV tokens is less than one 126,527-token unit (`hbm_fit:kv_one_max_unit`). The same holds for g6e.24/48xlarge TP4. The L40S single-instance comparator is therefore g6e.48xlarge TP8. g6e.2xlarge PP ≤ 4 is not requested (pp.md §9: P ≥ 5).
- **Unwanted shapes until the planner change (§5).** The per-role `pp` axis also enumerates PP over every multi-GPU type: P = 5..8 on g6e.12/24/48xlarge, g7e.12/24/48xlarge, p5 and p5en, 32 feasible shapes. Examples are 5× p5 (40 H100s) or 8× g7e.48xlarge (64 GPUs) for one 70B replica. These are not real deployments of a model that fits one node (AGENTS.md realism). They would multiply the PP arm's cost by 9.
- The single-instance set and its feasibility match F1/F2 v3 (9 feasible shapes). Its rows are comparable with that sweep, but they are not the same runs: the experiment name is part of the run id.

## 3. Fleet sizing and the KV bound (planning arithmetic, not a result)

The F1/F2 v3 workload (`mooncake-conversation.c131072`) offers about 3.4 req/s with a 12,035-token mean prompt and 343 output tokens. At that load roughly 300 requests are in flight. Without prefix sharing that needs about 3.6M KV tokens, so the estimates are:

- PP5 needs ~21 replicas (~105 instances) and PP8 ~7 replicas (~56 instances).
- g6e.48xlarge TP8 needs ~7 instances and p5en TP8 ~2.

The spec therefore raises `max_instances` from F1/F2 v3's 24 to 128. With 24 every PP shape would be sized out. Single-instance candidates are unaffected because their fleets are far below either bound. The real N_min comes from `size`. Prefix-cache hits shrink these numbers.

A cheaper-context sensitivity is out of scope for v1. It would be `mooncake-conversation.c40960` with a labeled reduced-context engine, a pp.md §9 owner decision.

## 4. Metrics, sensitivities and the analysis

**Headline metrics** (`analysis/pp_exp.py`; inputs are the ledger, `pp_replica_events.parquet`, `summary.pp` and `requests`):

| Metric | Function | Notes |
|---|---|---|
| Cost vs SLO frontier per cell | `frontier` | pooled J = Σcost/Σn_slo, Q = Σn_slo/Σn_counted; `front_all` / `front_arm` flags |
| Paired PP − best single | `paired_vs_single` | comparator = argmin J with Q ≥ q_min chosen on **selection** reps; contrasts on **held-out** reps paired by (cell, rep): ln J ratio and ΔQ with paired-delta-t CIs (`stats.paired_log_ratio_ci`, `paired_diff_ci`) |
| Per-replica downtime and restarts | `replica_episodes`, `replica_downtime` | episodes invalidated/drained → next joined; cause provider / drain / policy; censored at run end; clipped to the costed window |
| Time degraded / down | `degraded_time` | from `summary.pp`: orphaned + reconfiguring share; serving at P′ < P share (zero until restart-smaller exists) |
| Eviction exposure vs P | `eviction_exposure` | realized instance hazard, replica loss rate, amplification (≈ P if independent), victims per replica loss |
| TTFT / TPOT p50 / p99 | `latency_table` | counted completed requests, per candidate and timing label |

`python -m analysis.pp_exp report RUNS --out DIR` writes these as CSVs plus `report.md`, headed by the timing labels.

**Sensitivities:**

| Axis | Values | Where |
|---|---|---|
| `pp_detect_s` | **0** (headline, immediate-detection lower bound); 5, 60, 300 s (uncalibrated) | main spec; companion `pp_llama70b_v1_detect.toml` at h = 10 only |
| hazard (per instance-day) | 3, **10**, 30 | main spec (= F1/F2 v3) |
| `replace_at` | kill, notice | both arms (`vllm_restart` boots at notice, loads after drain) |
| market | spot 1.0; on-demand 0.0 (failure-free, re-billed) | both arms |
| headroom | +0, +1 | both arms |
| stage timing | equal split now; per-stage after the fix | label only; rerun, never pooled |

`pp_restart_s = 60` and `pp_reload = local_survivors` stay at the pp.md §9 defaults. Their 30/120 s and `remote_all` sensitivities are deferred to a follow-up.

**Pairing across the two specs.** The detect companion has the same instance list (the same 18-pool universe), workload, windows, fit and `seed_base`. Its h = 10 runs therefore replay the main spec's h = 10 eviction traces rep by rep (`rep_seed` depends only on `seed_base` and rep). Concatenate the two ledgers and pair on (`axis` hazard, `rep`). `paired_vs_single(..., by=["h"])` does this after adding an `h` column. Check before trusting the pairing: `rep_seed` and `event_stream_sha256` must match for the shared h = 10 cells.

## 5. Planner changes needed (written Dec 5; changes 1 and 3 are now made, 2 is partly made: `search3.policy_label` carries `policy_params`, a ledger `pp_detect_s` column is unverified)

1. **Per-instance-type `pp` table** (required before the sweep). This allows `[search.aggregated.pp] default = [1]`, `"g6e.2xlarge" = [5, 6, 7, 8]`, mirroring the per-type `tp` table.
   - Change `search3.pp_list` to take the instance type, and call it inside the `instance_types` loop of `enumerate_shapes`.
   - It is a pre-declared static scope rule ("PP only over 1-GPU members in v1"), not an outcome-based reduction.
   - Without it, the 32 PP×multi-GPU shapes of §2 enter the plan.
2. **Policy parameters in the identity label and ledger** (nice to have).
   - `search3.policy_label` ignores `policy_params`, so `policy_scope` / `fix_policies` cannot scope the detect sensitivities to headline cells. That is why the companion spec exists.
   - The ledger has no `pp_detect_s` column. `pp_exp.add_run_columns` reads it from each `run.toml`. Writing `policy_params` into plan meta (or ledger columns) would remove that read.
3. **Per-stage timing mode in the run config.** When the per-stage fix lands, write an explicit `stage_timing = "per_stage"` (or the extras vector) into `[roles.<role>.pp]`. `pp_exp.timing_mode` recognizes `stage_timing` / `stage_time_mode` and several extras key names. Confirm the final key name there.

## 6. Running the sweep on burst (docs/burst.md §4, HANDOFF §6)

Run only after the PP gate, ladder steps 1–5 (§7) and planner change 1. Run every stage from one stamp. Do not commit between stages.

```bash
SPEC=experiments/pp_llama70b_v1.toml
T="--timing-dir data/timing/specs --systems data/vendor/aisim_data_cache/systems/local-1532e7b8a25266a9-7874681bc00f --no-refstats"
git commit ...; tools/burst/stamp.sh
burst run --wait --standard -- bash tools/burst/task.sh plan $SPEC --stage shapes $T       # expect 13 feasible shapes with change 1
burst run --wait --max-hours 4 -- bash tools/burst/task.sh size $SPEC $T --workers 8
burst collect RUN_ID --outputs
mkdir -p burst_plans/pp-exp1 && cp ~/logs/burst/RUN_ID/tasks/*/out/plan/sizing.json burst_plans/pp-exp1/
burst run --wait --standard -- bash tools/burst/task.sh plan $SPEC --stage main --sizing burst_plans/pp-exp1/sizing.json $T
burst collect RUN_ID --outputs
cp -r ~/logs/burst/RUN_ID/tasks/*/out/plan burst_plans/pp-exp1/plan
# check the binary pin (docs/burst.md §4 step 4), then the sharded run as for F1/F2 v3:
#   task.sh run burst_plans/pp-exp1/plan --shard I/N --workers 6 --outputs standard
# merge the shards (task.sh merge), then locally:
python -m analysis.pp_exp report RUNS --out REPORT --slo interactive --q-min 0.95
```

- **Detect companion:** the same steps with `SPEC=experiments/pp_llama70b_v1_detect.toml` and `burst_plans/pp-exp1-detect/`.
- **Outputs:** `standard` (`requests` + `pp_replica_events` + time series), as the owner wants rich outputs.
- **Inputs:** the 70B L40S TP1 spec `49f728cd6b1b7f15.bin` is already in the burst dataset. Restage only for ladder step 2 (§7).

### Run count and cost estimate (before sizing; to re-estimate from measured sec/sim-hour)

Counts assume planner change 1 (13 shapes), headroom {+0, +1}, 2 selection + 2 held-out reps and ff_rebill:

| | Long-horizon runs | Failure-free + sizing (approx.) | Sim-hours (×14 per run) |
|---|---|---|---|
| Main, single arm: 9 shapes × 2 fleets × 2 `replace_at` × 3 h × 4 reps | 432 | ~140 | ~8.0k |
| Main, PP arm: 4 × 2 × 2 × 3 × 4 | 192 | ~90 | ~3.9k |
| Detect companion, PP: 4 × 2 × 2 × 3 detect × 1 h × 4 | 192 | ~70 | ~3.7k |
| **Total** | **816** | **~300** | **~15.6k** |

- **Rates:** single-instance runs at the F1/F2 pilot rate of 12–28 s per simulated hour. PP fleets are large (56–105 instances), and stage events multiply events per token, so assume 30–90 s/sim-h until measured.
- **CPU:** single arm ≈ 27–62 CPU-h; PP arms ≈ 64–190 CPU-h; total ≈ 90–250 CPU-h, central ≈ 150 CPU-h.
- **Wall:** about 20 h on one 8-vCPU burst worker, or about 5–6 h with 4 shards.
- **Without planner change 1** the PP arms grow 9× (36 PP shapes), to roughly 600–1,700 CPU-h. Do not launch the sweep in that state.

## 7. Validation ladder (run before any 70B sweep; each step gates the next)

The ladder is cheap: steps 2–4 are 8 single runs, minutes of CPU each.

- **Commands.** Plan each spec with `task.sh plan SPEC --stage main $T` (no sizing: fixed one-replica fleets), then run it with `task.sh run PLAN --workers 2 --outputs full`.
- **Closed forms** are in `analysis/pp_ladder.py`. AISim T(b) tables come from `experiments/pp_ladder/aisim_tb.py`, which prices the same ForwardPassMetrics encoding as `AisimPricer`; the committed tables are `tb_llama{8b,70b}_l40s_tp1.json`.
- **Exit code.** The CLI prints JSON per check and exits 1 on any failure.

| Step | What | Spec / data | Pass criterion |
|---|---|---|---|
| 1a. PP1 identity (exists) | Legacy outputs and IDs unchanged by PP code: `tools/goldens/pp1_reference.py check tools/goldens/pp1_reference.json` (16 CLI fixtures × 3 levels, 18 planner TOMLs; HANDOFF §1). A configured P = 1 role uses membership and v2 outputs: `driver::tests::configured_pp1_uses_membership_and_v2_output_at_every_level`; ids: `tests/ids_v3.rs::cli_identifies_run_v3_aggregated_pp1_vllm_restart`. | existing | the reference check passes byte-for-byte; the tests pass |
| 1b. PP1 = legacy results | The step-2 TP1 run config, run twice: as planned (legacy), and with `multi_instance = "pp"` added to `[candidate.aggregated]` and `[candidate] policy = "vllm_restart"`. Then `python -m analysis.pp_ladder step1 --legacy A --pp1 B` | `l2_llama8b_lone` TP1 run.toml | requests bit-equal (status, attempts, TTFT, TPOT, e2e, delivered tokens) and the same `bill.total` |
| 2. Small model, failure-free | Llama-3.1-8B BF16: TP1 on 1× g6e.2xlarge (legacy) vs PP2 on 2× g6e.2xlarge, one replica each. **Lone:** TTFT = T_prefill(1024) + (P − 1)·x_p, TPOT = T_decode(1) + (P − 1)·x_d. **Saturated:** decode rate = b / τ_max(b) per steady interval (b = `ts_replica.batch_mean`, P batches in flight), and the PP2/TP1 rate ratio. Predicted at 256 seqs: TP1 4,177 tok/s, PP2 6,041 tok/s (×1.45). `python -m analysis.pp_ladder step2 --lone L --sat S --tb experiments/pp_ladder/tb_llama8b_l40s_tp1.json` | `l2_llama8b_lone.toml`, `l2_llama8b_sat.toml` (2 + 2 runs); needs `b72f340bd4587106.bin` in the burst dataset (added to `tools/burst/inputs.txt`; restage with `stage_inputs.sh` + `burst data put`) | lone medians within **2%**; saturated rates and the ratio within **10%** |
| 3. 70B PP5 bound and closed forms | Llama-70B PP5 on 5× g6e.2xlarge. Lone: TTFT 0.634 s (AISim 0.580 + 4 × 13.5 ms hops at 20 Gbit/s burst), TPOT 0.2010 s. Saturated: steady decode rate vs b / max_s τ_s(b) from AISim T(b) and the stage split (equal now, per-stage vector after the fix: `stage_fracs`). `python -m analysis.pp_ladder step3 --lone L --sat S --tb experiments/pp_ladder/tb_llama70b_l40s_tp1.json` | `l3_llama70b_pp5_lone.toml`, `l3_llama70b_pp5_sat.toml` (1 + 1 runs) | lone within **2%**; saturated within **10%** of the bound and not above it by more than 10% |
| 4. One scripted eviction | PP5 on spot, one replica, lone workload. A scripted pool event at t = 610 s with `count = 1` and notice lead 0 kills one member while request `00000010` (released at 600 s, ~26 s long) is in flight. `vllm_restart`, detect 0, `replace_at = kill`, `remote_all`, `pp_restart_s = 60`. **Hand calculation:** down = 0 + 15 (pending) + 120 (boot) + W_s / 8.8 Gbit/s (per-GPU deserializer bound: 24.9 s for a middle stage of 27.38 GB, 26.8 s for the first or last of 29.48 GB) + 60 = **219.9 s or 221.8 s**. `python -m analysis.pp_ladder step4 --kill K --tb experiments/pp_ladder/tb_llama70b_l40s_tp1.json` | `l4_llama70b_pp5_kill.toml` (failure-free + kill run, `--outputs full`) | one provider episode starting at 610 s with one victim; downtime within **max(1 s, 1%)**; the failed set at 610 s is exactly {`00000010`} and it completes after the rejoin; no completion while down; every counted request completes |
| 4b. Restart smaller on survivors (pp.md §6.5) | Same kill as step 4. The run uses PP6 → 5, because 70B BF16 PP5 → 4 does not fit 131,072 tokens (pp.md §9). Options compared: (a) `vllm_restart` vs (c) `pp_shrink_restart` (grace 0, restore drain), with `remote_all`, detect 0 and `pp_restart_s = 60`. Survivors are past the NIC burst window (0.625 GB/s); the replacement is in it and deserializer-bound (1.1 GB/s). **Hand calculation:** (a) down = 135 + 23.96 GB / 1.1 GB/s + 60 = **216.78 s** (victim at stage 4). For (c): **shrink join** = 610 + 29.48 GB / 0.625 GB/s + 60 = **717.17 s**. **Standby ready** = 745 s. **Drain** at the end of work in flight then, 747.25 s. **Restore join** = 747.25 + 24.35 GB / 0.625 GB/s + 60 = **846.21 s**. **Serving by P:** {5: 30.08, 6: 1563.79} replica-s. **Bills:** (a) = (c). `python -m analysis.pp_ladder step5 --runs R --tb experiments/pp_ladder/tb_llama70b_l40s_tp1.json` | `l5_llama70b_pp6_shrink.toml` (2 policies × failure-free + kill; `burst_ladder.sh l5_llama70b_pp6_shrink`) | event sequence and join and drain times within 1 ms; failed set {`00000010`}, replayed after the shrink join; no completion while down; `summary.pp` serving by P and reconfiguring time equal the timeline; equal bill totals and instance counts. **Passed** (Dec 6, burst `1253c61df70240e1b7a420e1f360c859`, commit `0c6b0b7d`, per-stage timing): every check within 1 ms of the hand values above. The checker fails on a missing or failed arm. The drain check uses the P′ worker's routing times (release + `buffer_s` + `lost_s`, the final attempt's engine submission), and no routing is allowed after the standby's boot; queued work may still prefill after it. The stage weights and load rates come from the run's manifest (a shared input; the weight sizes are checked against the planner's `expect` at build, not here) |
| 5. Published sanity points | pp.md §8 item 6, where coverage allows. Red Hat MLPerf L40S Llama-2-70B FP8 TP4 1,469–1,718 tok/s anchors the L40S T(b) PP inherits (FP8; via the legacy TP4 tuple, a non-PP check). The Sarathi-Serve direction (TP8 decode ≈ 2× TP4-PP2) and the community Qwen3-32B PP2 ≈ 0.84× TP2 ratio need A100 coverage (`a100_sxm` in AIC) and are skipped until then. | ad hoc | ratios within the pre-registered **±25%**; direction for Sarathi; skipped points listed as such |
| 6. Sweep | §6 | main + detect specs | only after steps 1–5 pass under the timing mode the sweep will use |

**Notes on the ladder:**
- **Hop rate.** x uses the catalog link: min(NIC burst 20 Gbit/s, single-flow 10 Gbit/s × 16 streams × TP) plus λ = 100 µs. A 1,024-row prefill hop carries 33.5 MB (70B), so the prefill hops are 9% of the 70B lone TTFT and matter at the 2% tolerance. If the burst credit model applies, check that the lone runs stay inside the burst window (they do: ~0.2 GB per request).
- **Rows per batch.** The saturated check reads `ts_replica.batch_mean` as rows per batch. If PP replicas report per-stage passes there, the check fails loudly, which is the point.
- **After the per-stage timing fix,** rerun steps 2–4 with `stage_fracs` from the run config. The lone closed forms are unchanged (Σ τ_s = T). The saturated bound becomes b / τ_last(b). Record both results with their labels.
- **Smoke status (2026-12-05).** Burst run `a213b73ff95e49b8a84531d8517035bc` (steps 3-lone and 4, on `pp6-planner-fixes` + this work) planned and built fine, but all 3 runs were refused at config load with ``unknown field `hbm_bytes` `` in `[roles.aggregated.pp]`. That is the expected gap until the Rust fix from `pp-pkg3` merges, so we stopped there and used 1 burst run. No sec/sim-hour has been measured yet, so the cost estimate in §6 is still an extrapolation.

### Ladder run (equal-stage), 2026-12-05

Burst run `bf76cdcbceda49e8a0128d2049d7bd4b` (all of steps 1b, 2, 3, 4 in one run via `experiments/pp_ladder/burst_ladder.sh`; commit `f88323e5`, spotlab-run sha256 `ef719fcd9fb5…`; every run loaded, the `hbm_bytes` gap is closed; the five plans (8 runs) took 2–3 s of wall each, plus the two step-1b runs at 0.4 s each). Timing label: vLLM 0.32-class, sync V1 Q = P, equal-stage split, PP hops at the baseline NIC rate. `b72f340bd4587106.bin` was in the dataset.

**First pass with the committed closed forms: steps 2 and 3 failed.** All four mismatches were errors in the prediction, not in the simulator (class b); step 1b and step 4 passed unchanged. Fixes in `analysis/pp_ladder.py` and the tables:

1. *Hop rate.* Lone PP TTFT was 96.4 ms (8B PP2) and 794.9 ms (70B PP5) against 76.3 / 633.9 ms predicted. The excess equals the prefill hop at exactly 5.00 Gbit/s, not 20: initial fleets are launched at t = -3601 s (`instances.jsonl`), past the 300 s burst window, so the sim prices hops at the sustained rate (as pp.md §3.2 and §9 specify). `_link_gbps` now uses `baseline_gbps`. (The note above assumed burst; it does not apply to the initial fleet.) After the fix the lone TTFT and TPOT match to 1e-8.
2. *Saturated context.* The sat workload is 128 in / 512 out in cohorts, so the time-mean decode context is 384, not 640 (the end-of-life context; `aisim_tb.py` had labelled it a mean). `aisim_tb.py` now adds ctx 384 (tables regenerated with the same pinned AISim; existing entries reproduced bit-for-bit) and `SAT_CTX = 384` is used. TP1 saturated went from +17.5% to -5.7%.
3. *Stage-hold.* The runner holds a batch in a stage from the start of the hop into it until its own outgoing hop finishes (`pp_stage.rs` header, test `link_bound_three_stages_retire_every_two_hops`), so hops do not overlap compute: period = τ + k·x (k = 1 at the ends, 2 in the middle), not max(τ, x). `saturated_rate` implements this. This is a documented simulator semantic (no async-send overlap), not fitted; but the form was chosen after seeing PP2 at -24% and PP5 at -15% under the overlap form. Whether vLLM overlaps send with the next compute is a modeling question for the owner.

**Final results** (all from the same runs; tolerances as in the table above):

| Check | Predicted | Measured | Tol | Result |
|---|---|---|---|---|
| 1b. PP1 vs legacy (TP1, 30 requests) | requests bit-equal, same bill | requests equal, `bill.total` 1.12104 both | exact | pass |
| 2 lone TP1 TTFT / TPOT | 69.476 ms / 21.930 ms | 69.476 ms / 21.930 ms | 2% | pass |
| 2 lone PP2 TTFT / TPOT | 96.419 ms / 22.056 ms | 96.419 ms / 22.056 ms | 2% | pass |
| 2 sat TP1 (b = 255.8) | 5,204 tok/s | 4,908 tok/s (-5.7%) | 10% | pass |
| 2 sat PP2 (b = 128.0) | 5,904 tok/s | 5,316 tok/s (-9.96%) | 10% | pass, borderline |
| 2 ratio PP2/TP1 | 1.135 | 1.083 (-4.5%) | 10% | pass |
| 3 lone PP5 TTFT / TPOT | 794.9 ms / 201.21 ms | 794.9 ms / 201.21 ms | 2% | pass |
| 3 sat PP5 (b = 51.2) | 957 tok/s | 910 tok/s (-4.9%) | 10% | pass |
| 4 kill: downtime | 221.80 s (stage 4: 29.48 GB / 8.8 Gbit/s) | 221.80 s, down from 610.0 s | max(1 s, 1%) | pass |
| 4 kill: failed set / completion | {00000010}, completes after rejoin | same; 0 completions while down; all counted complete | exact | pass |

The 8B PP2 ratio the design predicted (x1.45) does not hold under these timings: with the stage-hold rule and 5 Gbit/s hops the predicted ratio is x1.13 and the measured one x1.08. This is expected, not a failure: PP2 on 2 instances buys little throughput over TP1 on 1 when a hop costs 3.4 ms of every 21.6 ms period.

Caveats: the PP2 saturated point sits at the tolerance edge (the sat run has only 5 steady 10 s intervals, 4 cohorts of 256, so the context is only roughly its time mean); the saturated checks bound prefill mixing only through the tolerance. Per-stage timing (`stage_fracs`) is not yet in; rerun steps 2-3 when it lands. *(Dec 6, async V2 runner, pp.md §3.3 A8: steps 2-3 rerun under both runners in one burst run, `419b13173a344a8593e77b1c0877b233`, commit `643896aa`, per-stage split, async stop = eos. All checks pass in both. Lone TTFT/TPOT identical across runners (8B PP2 96.419 / 22.056 ms; 70B PP5 794.92 / 201.21 ms; closed forms to 1e-6). Saturated decode rate, sync vs async: 8B PP2 5,236.8 vs 5,226.6 tok/s (-0.20%; -8.0% / -8.2% vs the bound), 70B PP5 916.71 vs 916.31 tok/s (-0.04%; -4.6% / -4.9%); TP1 4,907.6 both. As expected with zero CPU scheduling time: async's real-world gain (hiding scheduler CPU) is absent; the remaining differences are formation timing and one wasted decode per request at EOS.)*
*(Dec 5: per-stage timing landed on branch `pp-stage-timing`, pp.md §3.3 A7; `analysis.pp_ladder` reads the resolved split (layers and extras) from each run's manifest and uses `stage_times`. Predicted step-3 saturated bound at b = 51.2: 960.9 tok/s per-stage vs 956.7 equal, +0.4%, because the middle stages' 2x hop hold stays the bottleneck.)*
