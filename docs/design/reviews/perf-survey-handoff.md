# Perf survey: handoff (paused 2026-12-05)

The survey was wound down early on the coordinator's request. The full write-up is `docs/design/perf-survey.md`: measurements, the ranked round-1 and round-2 lists, rule-change flags, and the per-sweep CPU breakdown. This file summarizes it for resuming.

No code was changed. No burst runs were launched. All profiling was local plus existing burst logs.

## 1. What was measured

**Burst runs used (existing logs, `~/logs/burst/<id>`):**

| ID | Contents |
|---|---|
| `7c434418` | f1f2-v3 shapes plan |
| `3629d96e` | size: 142 probes, 3,406 s |
| `7d654627` | main plan: 3,568 runs |
| `fbbe1e59` | FF phase: 6 shards, 280 runs |
| `f9b22ae3` | main sweep: 8 of 24 shards done, 1,096 runs |
| `ffa1dcf4` | avail-stage1: 1,134 runs |
| `3ee10083` | 12 runs |

That is 2,664 `timing.json` files in total.

**Local runs:** relocated f1f2-v3 run.tomls, `ff` = fbbe1e59 run `fe3c2e89d6bd1246` and `lh` = f9b22ae3 run `30530285905d1ef5`, at 13 h and shortened to 2 h / 4 h.

**Key numbers:**

| Measurement | Result |
|---|---|
| One sweep run | ~150–190 s wall at ~250–270 sim-s/wall-s, 350–370 MiB peak RSS |
| Output writing | 0.3–0.5% of a run |
| Fixed per-run setup | 1.3 s |
| Horizon scaling | linear, ~14–20 s per simulated hour |
| Fleet size and hazard | ~no effect on wall (hazard 3/10/30: medians 146/150/147 s) |
| AISim calls per run | 19.9 M (`ff`), 15.1 M (`lh`), one per replica pass |
| AISim internal memo (4096 entries) | 8.3% hit rate |
| Unbounded exact memo | would hit 94% (`ff`) / 89% (`lh`) |
| Pricer share of wall | 29–35% |
| Planner `plan --stage main` | 99 s, of which 59 s is `tomllib` re-parsing (`load_registry` called 8,098×) |
| Planner shapes stage | 1.5 s |
| Sweep CPU (f1f2-v3, slot-hours at 8 slots / 4 cores) | ~175 total: failure runs 156 (89%), FF 11.2 (2.1 of it duplicated sizing probes), sizing 2.6 + 5.0 idle (lock-step, 35% utilization) |
| Burst overheads | setup 0.3–2.3 s; build 15–80 s per task; in-shard utilization 95–98%; host speed variance up to 1.8× between workers; an unexplained 38 GB transient memory peak on stage1 workers |

## 2. Hotspots, ranked by estimated sweep-time saving

| # | Hotspot | Share of run | Status |
|---|---|---|---|
| 1 | AISim pricing (`price_ms` → `price_rank` misses; decode-attention interpolation 22.6%) | 38% Ir; 29–35% native wall | **measured** (callgrind `ff` 2 h + native timer on `ff`/`lh` 13 h) |
| 2 | Request-ID lookups `buf.idx()` on `BTreeMap<RequestId, usize>` in `Driver::absorb_outcome` (424 M string compares per 2 h run) | ~17.7% | **measured** (`ff` 2 h) |
| 3 | `Observer::integrate` per event: `worker_gauges` Vec allocation 4.8%, SipHash `worker_state` 3.4% | 12.1% | **measured** |
| 4 | Sweep: lock-step sizing (35% utilization) + duplicated sizing probes in the FF phase | ~4% of sweep slot-hours, plus ~0.5 h critical-path wall | **measured** |
| 5 | `gate_open` → `pool_members` Vec collect per event | 4.4% | **measured** |
| 6 | `Vec` growth / realloc | 5.4% | **measured** |
| 7 | Policy-variant shared prefix (identical until first notice) | ~5% measured on partial shards, ~8–10% full plan | measured (partial) / suspected (full) |
| 8 | Eviction-run-specific costs (flows, recovery, policy) | small | **suspected**: wall equals FF and is hazard-insensitive, but the `lh` callgrind was not finished |
| 9 | Slow-host tail in sharded sweeps | up to one shard length of makespan | measured (variance), suspected (impact) |

## 3. Candidate optimizations

### Round 1: behaviour-preserving

All are gated by `pp1_reference.py check` plus `golden.rs`.

| # | Change | Gain | Effort |
|---|---|---|---|
| R1-1 | Exact memo in `AisimPricer::price_ms` (FxHashMap on the encoded query → f64; bypassed or `PassReport`-memoized for CP pricers) | −25 to −31% | S |
| R1-2 | `buf.index` → FxHashMap (point lookups only), or carry a buffer index through IL | −15 to −18% | S / M |
| R1-3 | Observer: no per-event Vec, FxHash for worker maps; keep the `+= dt` order | −7 to −10% | S |
| R1-4 | `pool_active` via iterator `any` | −4% | XS |
| R1-5 | Planner: memoize TOML / registry / provider / content-ID per (path, mtime) | main plan 99 → ~35 s | S |
| R1-6 | `with_capacity` / reuse in hot `Vec`s | −3 to −5% | S |
| R1-7 | AISim grid lookup on a sorted Vec (AISim patch) | small after R1-1 | M |
| R1-8 | Block-hash precompute | −2% | M |
| R1-9 | thin LTO / PGO | unmeasured; prove with goldens | S |

R1-1 to R1-4 together: an estimated **~2× per run** (1.8–2.5×).

### Round 2: sweep efficiency

| # | Change | Effort | Rule change? |
|---|---|---|---|
| R2-1 | Seed FF shards with the sizing runs (−2.1 slot-h) | XS | no |
| R2-2 | Asynchronous per-unit sizing (wall 0.95 → ~0.5 h) | S–M | no |
| R2-4 | Finer shards / pull queue with LPT ordering | S | no |
| R2-7 | Binary pin independent of docs-only commits | S | no |
| R2-6 | Content-addressed cross-experiment run cache | M | no |
| R2-5 | Prefix forking at first notice (−5 to −10%) | L | no |
| R2-3 | Better N0 / galloping descent | S | **[rule]**: N_min is path-dependent if Q is non-monotone |
| R2-11 | Short-horizon sizing bracket | S | **[rule]** |
| R2-8 | Fewer reps | S | **[rule]** |
| R2-9 | Sequential stopping | M | **[rule]**: adaptive, disallowed today |
| R2-10 | FF shape screen | S | **[rule]**: owner-deferred |

## 4. Not yet examined

- **Callgrind of the eviction run** (`lh` 2 h). It was started and stopped before finishing, so flows, recovery and policy hotspots are unverified.
- **P/D, PP, CP-rows and FP8/MoE configs.** Only aggregated Llama-70B BF16 was profiled. CP pricers bypass a simple memo.
- **`full` output level** (flows table) and `requests = "full"` artifacts.
- **Optimal processes per 4-core worker** (6 vs 8), and the effect of hyperthreading on throughput (only inferred from sizing vs shards).
- **The 38 GB transient worker memory peak** in avail-stage1 (`burst status ffa1dcf4` → `result.profile`).
- **AISim-internal costs** beyond the memo (kd-tree / grid interpolation detail, `Once::call` 2.6%).
- **`size` locally with the planner** (cost of probe generation itself; expected small).

## 5. How to resume

The scratchpad paths below (`$S`) belong to session `58217ccd…`; they may have been cleared. Helper scripts are committed under `tools/perf/`.

```bash
WT=<worktree>; D=<checkout with data/>
# 1. Debug-symbol build (outputs unchanged)
CARGO_PROFILE_SIM_DEBUG=line-tables-only CARGO_PROFILE_SIM_STRIP=none \
  tools/cargo_shared.sh build --profile sim -p spotlab --bin spotlab-run

# 2. Representative run.tomls: relocate burst paths, optionally shorten the horizon
sed -e "s#/content/burst/src#$WT#g" -e "s#/content/burst-data/spotlab-inputs#$D/data#g" \
  ~/logs/burst/fbbe1e59da2e4ef1a8741a2ad92c5e0e/tasks/t0000/out/runs/fe3c2e89d6bd1246/run.toml > ff.toml
sed -e "s#/content/burst/src#$WT#g" -e "s#/content/burst-data/spotlab-inputs#$D/data#g" \
  ~/logs/burst/f9b22ae3a2a740268a5b1365c523313b/tasks/t0004/out/runs/30530285905d1ef5/run.toml > lh.toml
sed "s/^t_end_s = 46800.0/t_end_s = 7200.0/" lh.toml > lh_2h.toml   # same for ff_2h.toml
# Expected sim_s at 13 h: ff 46887.2188, lh 50397.1206

# 3. Native timing
/usr/bin/time -v bin/spotlab-run ff.toml out_ff; cat out_ff/timing.json

# 4. Callgrind (perf is blocked: perf_event_paranoid=4). Valgrind without root:
mkdir vg && cd vg && apt-get download valgrind && dpkg -x valgrind_*.deb root && cd ..
V=$PWD/vg/root
VALGRIND_LIB=$V/usr/libexec/valgrind $V/usr/bin/valgrind --tool=callgrind --cache-sim=no --dump-instr=no \
  --callgrind-out-file=cg_lh2h.out bin/spotlab-run lh_2h.toml out_cg     # ~25-30 min on a loaded box
$V/usr/bin/callgrind_annotate --inclusive=yes cg_lh2h.out | head -90
$V/usr/bin/callgrind_annotate --tree=caller --inclusive=yes cg_lh2h.out > tree.txt

# 5. Pricer call / distinct-key counts (temporary patch; NEVER commit; revert after building)
python3 -I tools/perf/pricer_instr_patch.py spotlab/src/pricer.rs
tools/cargo_shared.sh build --profile sim -p spotlab --bin spotlab-run && cp bin/spotlab-run /tmp/spotlab-run-instr
git checkout spotlab/src/pricer.rs
/tmp/spotlab-run-instr ff.toml out_i 2>&1 | grep PERFINSTR | tail -1

# 6. Burst sweep timing aggregation (reads ~/logs/burst/<id>/tasks/*/out/runs/*/{timing.json,run.toml})
python3 -I tools/perf/burst_timing_agg.py 3629d96e5f5d48708cca808898cc2ad4 fbbe1e59da2e4ef1a8741a2ad92c5e0e \
  f9b22ae3a2a740268a5b1365c523313b ffa1dcf4df154d159c5603d798a8f93b > runs.csv
.venvs/tools/bin/python -I tools/perf/burst_timing_summary.py runs.csv
.venvs/tools/bin/python -I tools/perf/prefix_share.py           # policy-variant shared-prefix estimate

# 7. Planner profile (main stage needs a sizing.json matching the current commit and binary)
python -m cProfile -o plan_main.prof -m tools.planner plan experiments/f1f2_v3_llama70b_bf16.toml \
  --out P --stage main --sizing P/sizing.json --timing-dir $D/data/timing/specs \
  --systems $D/data/vendor/aisim_data_cache/systems/local-1532e7b8a25266a9-7874681bc00f --no-refstats
```
