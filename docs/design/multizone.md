# Multi-zone placement and regional eviction coupling (design, rev. 3)

Status: **draft rev. 3.** Spec only; no code changes. Rev. 3 answers the Codex review of rev. 2
(`825f619`) in **Appendix D**; Appendix C keeps the rev. 1 answers. Contracts are in Appendix A,
fitting and calibration in Appendix B.

Builds on: `docs/design/env-spothedge.md` (evidence; P1–P3, P6), `docs/design/availability.md`
(windows, OPF, paired inference §6.3), `docs/design/pricing-providers.md` §4.0 (ID0 identity,
merged in `0207e9c`), `docs/design/frontier.md`, `docs/design/search-v3.md` §4, arch.md §5.2,
§5.3, §8.4, §8.6, §10, §12. **Assumption:** the legacy/PP convergence design is not yet published.
§6 states what this design assumes about it.

## 0. Goals, scope, decisions

**Question.** How much does spreading whole replicas across zones, or across regions, reduce the
cost of correlated evictions? Today every run is single-zone (arch §13).

**Goals.**
1. **(A) Multi-zone placement.** Whole replicas over pinned AZs, possibly in several regions.
   P/D service is zonal, routing spans zones, one path contract prices and routes cross-zone
   bytes, and replacement launch policy is a compared option.
2. **(B) Three approved environment changes** (env-spothedge §6): B1 region-level ρ, B2
   region-coupled launch outages, B3 pool-wipe severity. All are **V100-informed scenario models**.
3. **(C) A pre-registered experiment.** Frontier headline. One frozen primary interaction against
   a dependence-only control, with a variance pilot, a frozen sample size and costed stages.

**Non-goals (binding).**
- No replica, PP group or P/D service group spans zones.
- **Change 4 (age-dependent hazard) is excluded.** The flat hazard is a stated limitation, and the
  sign of any bias it causes is left open.
- Multi-zone `pp_spotserve` (re-shard) is **refused in the first release**: its replenishment and
  peer/KV legs have no launch origin or path pricing yet.
- No outcome-based reductions. H-MZ is a hypothesis (§9.1).

### 0.1 Decisions for the owner (recommended default first)

| # | Question | Recommended default | Alternative / sensitivity |
|---|---|---|---|
| O1 | Prices across zones | **Equal** (headline) | Offering-covered, provenance-pinned per-AZ prices; shared fallbacks visible per pool |
| O2 | Hazard across zones | **Equal h_p** | 20× stress with the three enumerated cyclic assignments (§9.3) |
| O3 | Outage starts | **Independent Poisson** | Shock-triggered, marginals measured |
| O4 | Refusal occupancy with B2 on | **Held** via post-suppression thinning (§3.2) **if the S0 feasibility gate passes**; otherwise B2 runs **additive**, occupancy reported and labelled | Always additive |
| O5 | AWS3 tick | **195 s** | 300 s for rates and durations |
| O6 | Wipe weight in S0 | **Collector-selected w_T from the pooled excised fit** (§3.3); if unidentified, **w_T = 0.2** labelled "scenario" | Grid {0 same base, 0.2, 0.5}; per-AZ fits |
| O7 | P/D replacement | **Home-zone pinning** with zone-aware entry routing | Group relocation (later) |
| O8 | Cross-zone migration | **Same-zone only** until M6 validates cross-zone transport | `allow` in M6 |
| O9 | Weight store | **Pre-staged per region** (storage excluded) | `home_region` in M6 |
| O10 | Inter-zone capacity | **Uncapped**, protocol per-flow caps | Finite directional cap in M6, with a check that it binds |
| O11 | Ingress | **Not modelled**; TTFT server-side | — |
| O12 | Sizing | **Reuse single-zone N_min per shape only where FF equivalence passes for every reused preset** (each rotated single AZ, spread3, spread3_xreg); P/D sized per placement | Size each placement |
| O13 | ρ grid | **Static simplex**, validated per resolved pool | — |
| O14 | AZs | **Pinned AZ IDs**; single control **rotates** by rep; a **stable matched-fleet key** pairs rotations (§5) | — |
| O15 | Authorization | **S0 only** (variance pilot + main block at the frozen count, upper bound ≈ 2.4k runs, ≈ 104–245 CPU-h, §9.4); S5 is the recommended next stage, authorized separately | — |
| O16 (new) | Primary claim | "Spreading helps more under dependence" needs **either** endpoint to reject its materiality null after Holm; "on cost and attainment" needs **both** | Require both |

## 1. Evidence (labels: strong / moderate / weak)

| Claim | Source | Strength |
|---|---|---|
| Same-zone follow-on 0.84–0.97 per loss tick (N = 16) | SpotHedge AWS2, reproduced (env-spothedge §3, §4.1) | strong |
| Same-region lift median ≈ 3× (0.55–13); cross-region ≈ 1, except us-east-1 ↔ us-east-2 1.8–2.9 | AWS2/AWS3 (§4.2) | strong direction, moderate magnitude |
| ρ_region ≈ 0.5·ρ_max matches lift; no ρ matches series r or joint-empty | §5.2 | moderate |
| All AZs of a region unobtainable 2–3× independence; us-west-2 33× on tiny marginals | §4.3 | strong |
| All 9 AZs unobtainable 0.79% vs ≈ 0.22% from the regional products | §4.3 | strong (residual cross-region coupling) |
| AWS3 occupancy needed h = 641/day for us-east-1a in the rev. 1 proxy | §5.2 | strong caution on transporting B2 to h = 10 |
| 12–48% of AWS2 loss ticks take all 16 | §4.1, §5.1 | moderate (net counts, relaunching collector) |
| Zone lifetimes < 1 h to > 20 h; rare cross-region co-preemption | SkyNomad (paper) | moderate direction, weak magnitude |
| Whole-replica cross-region serving with on-demand fallback | SkyServe §4 | moderate |
| AWS cross-AZ $0.01/GB each direction | Price List API (S5) | strong |
| Same-region S3→EC2 free; cross-region at source-region rate; 5 Gbps per flow outside placement groups; no EFA across AZs | AWS docs; pin in MZ0 | moderate until pinned |
| ASG balanced-best-effort and AZ rebalancing | AWS Auto Scaling docs | strong (regional only) |

## 2. Placement model (A)

### 2.1 Zones, units, assignment

- **Zones are pinned AZ IDs.** `[environment] az_map` (name → ID) is a digested scenario input.
  `PoolKey` strings keep zone names. Every zone must offer every role's type (static check, MZ0).
- **Placement unit:** aggregated, one instance; PP, all members of a replica; P/D, one **service
  group** = the reduced `pd_ratio` (p : d) in replicas, i.e. p·m_P + d·m_D physical instances with
  m = members per replica (1 without PP).
- **Assignment** is round-robin over the ordered zones (zone i gets ⌊N/k⌋ + [i < N mod k] units).
  On-demand first, then spot, then standby. P/D groups are integral, with markets per group. Each
  unit has an immutable **home zone**.
- **Single control** rotates by rep: rep r uses the primary region's AZ (r mod 3).

### 2.2 Routing

- **Aggregated:** the role router spans zones (unchanged).
- **P/D entry:**
  - New and replayed requests go only to **eligible** zones: at least one ready, non-noticed
    prefill and one decode worker. The entry router picks a zone by load, then local workers.
  - The decoder is chosen in the prefill's zone.
  - **Race:** no local decoder at hand-off gives `NoWorker`. The request enters the buffer with
    progress and is resubmitted through entry routing; wasted prefill is counted.
  - **All zones ineligible:** arrivals and resubmissions fail `NoWorker` into the buffer. The
    driver wakes the policy (`on_service_restored`) when any zone becomes eligible, and buffered
    work is replayed then. Abandonment timeouts apply.
  - **Detection delay:** with `detect_s > 0`, an undetected dead worker still counts as eligible
    (arch §8.9). Requests routed to it fail at detection.
- **Ingress:** a global front end with no network delay (O11).

### 2.3 Replacement launch policy

| `launch` | Probe order (deduplicated, first occurrence kept) |
|---|---|
| `same_zone` (default) | [home] |
| `preferred_fallback` | [home, placement zones in declared order] |
| `any_zone` | zones by fewest **live + pending active** units of the role (standby and noticed excluded); ties: home, then declared order |

- **Origin.** `LaunchRequest.origin = {home_zone, unit_id, obligation_id}` is filled by
  `replacement_of` from the victim and kept through notice, kill, retries, standby replenishment
  and OPF obligations (fallback, rebalance).
- **Probing.** An attempt is consumed only for pools tried. Only the selected result is reserved,
  including `At(t)`. If all zones refuse: `Unavailable { until: now + probe_s }`, and the
  reopening time is never revealed.
- **OPF standby promotion:**
  - Under `same_zone`, only a standby whose current zone equals the obligation's home is eligible.
  - Under the fallback policies, standbys are eligible in probe order.
  - Unit homes are immutable. An obligation met in another zone counts as **relocation**.
  - The consumed standby's replenishment launches with the standby's own home.
- **PP:** member launches are pinned to the replica's zone. `pp_restart` and `pp_shrink` stay in
  zone. Multi-zone `pp_spotserve` is refused.
- **Realism:** `preferred_fallback` approximates ASG within a region. There is no rebalance-to-home
  in v1. Cross-region fallback assumes a controller above regional deployments (SkyServe).

### 2.4 Cross-zone traffic and the path contract

One function, `resolve_path(src, dst, service, protocol) -> Path`, is used by estimates,
admission and submission (Appendix A.2).

| Class | When | Default |
|---|---|---|
| P/D hand-off | never cross-zone | — |
| Decode migration (`rec:`) | destination in another zone | same-zone only (O8) |
| Weight load (`wl:`) | store → instance; cross-region only with `home_region` | per-region store (O9) |
| PP activations | never | — |

- **Links** are directed: AZ→AZ edges, and store(R)→region(R′) edges for regional stores.
- Cross-AZ forces IP.
- **Charge clocks are unchanged from main** (A.2): `wl:` at submission, full bytes; `rec:` at
  delivery or abort, bytes moved. A charge is in the cost window iff its charge time is in
  [t_warm, t_end).

### 2.5 Prices

`Pricing` is keyed by `PoolKey`. Headline prices are equal (O1). Price reachability covers every
pool a launch policy may reach: all placement zones × types × markets.

### 2.6 Outputs (additive, present only with a placement)

| Where | Addition |
|---|---|
| `instances.jsonl` | `home_zone`, `region`, `unit_id`, `obligation_id` |
| `summary.per_zone` | Per role: `target_units`, `ready_unit_s`, `zero_ready_s`, `target_shortfall_unit_s` (active slots vs active target; standby slots vs standby target; noticed units count live, not ready), `relocated_in_unit_s` (active + standby units whose home is elsewhere), `provider_losses`, `refusals` (by probed pool), P/D `ready_service_groups_s`; transfer by class: source zone `out`, destination zone `in` (store reads: destination `in` only) |
| `summary.per_region` | `zero_ready_s` per role, `outage_s`, `refusal_occupancy` per pool, `store_egress_usd` |
| `summary.placement` | Fleet `zero_ready_s` per role and P/D service; shortfall; relocation |
| `summary.regional_outage_digest` | SHA-256 over regional episodes with start < t_end |
| `ts_zone.parquet` (`ts_zone.v1`) | Per (interval, role, zone) on the `ts_role` grid: time-averaged live, ready, pending, target, relocated units |
| flows | `path_class`, `service`, `protocol`, `charge_t`, `charged_bytes`, `usd` |

## 3. Environment changes (B)

All are exogenous. **CRN contract:** pairing holds within a fixed environment variant, universe
and cutoff. No draw identity is claimed across variants, except the single-AZ stream reuse of
§9.1, which is exact by construction. `[environment] regions` maps zones to regions.
`[environment] region_coupling = "regional" | "independent_az"` selects the M2 arm. It applies to
B1 and B2 and is operative whenever either is on.

### 3.1 B1: region-level ρ

- **Model.** h_p = h_idio,p + ρ_g,p·h_M + ρ_r,p·h_R(p), with h_R defaulting to the maximum h_p
  of the region in the universe. Each region market has a chain, arrivals and a shared V; pool p
  receives shock j iff V_j < ρ_r,p. h_p is held by solving λ_idio,p. Keys are in A.3.
- **Chains.** `independent` (default) or `per_region`: a region's pools share the region market's
  chain. Global `shared` is refused with `regions`. `per_region` is operative even at ρ_r = 0.
- **Config.** `rho = { frac_of_max = x }`, `rho_region = { frac_of_max = y }`, with
  ρ_max,p = min(1, h_p / h_level). Validation per resolved pool: ρ_g·h_M + ρ_r·h_R ≤ h_p,
  including explicit `market_h`; zero-hazard pools get ρ = 0.
- **Grid** (static): frac_r ∈ {0, 0.25, **0.5**, 1 − frac_g}; frac_g ∈ {**0**, 0.1, 0.25}.
  0.5 is a scenario midpoint. frac_g > 0 keeps global dependence in both M2 arms (labelled).
- The resolved h_M, h_R and ρ by pool enter R and `env_id`. There is one universe per cell.

### 3.2 B2: regional launch outages

- **Model.** Per region, an exogenous schedule of episodes during which every spot pool of the
  region refuses launches (`RegionalOutage`). Outages kill nothing; per-pool windows stay.
- **Schedule.** A pure function of keys and time (A.3), generated from −7 days (burn-in) and
  queried by time. It advances without pool events or probes.
- **Starts.** Poisson proposals at μ_R, suppressed inside an open episode (`no_extend`), or the
  shock-start sensitivity.
- **Durations.** Fitted latent lognormal (B.2); `scale` stretches them, with openers decided at
  scale 1.
- **Held occupancy: the adopted process (post-suppression thinning).**
  1. Build the pool's **scale-1 accepted opener list** exactly as today's `Windowed` (trigger
     test, then `no_extend` suppression).
  2. Retain each accepted opener iff `keyed_uniform(["unavail_thin", pool, U(event_id)]) < s_p`.
     A dropped opener does **not** re-enable the later triggers it suppressed.
  3. Stretch retained openers by `scale`.

  Retained sets nest in s_p on every seeded path, so refusal occupancy (the exact union of
  window and outage intervals) is monotone and bisection is valid. This is a **different process**
  from "fewer triggers"; it is labelled, and s_p = 1 is today's process exactly.
- **Target.** u_p is the occupancy with B2 off at the same h, shape, ρ, scale and windows
  (`params_v3.json` pooled set, `reference_loss`, n_ref 4).
- **Calibration** (B.4): bisection on calibration seeds to ±0.005 absolute, then validation on
  disjoint seeds. One s_p set is used by both M2 arms.
- **Infeasible:** a_R > u_p, or a pool without windows whose target ≠ its outage occupancy.
- **S0 feasibility gate** (environment-only, before S0): measure u_p at h = 10 under the central
  environment and the fitted a_R.
  - If every S0 pool is feasible, B2 runs held.
  - If not, S0 runs B2 **additive** (s_p = 1), with occupancy reported and the label "regional
    outages add refusal occupancy". O4's default changes accordingly.
  - The gate result is written into the plan before any S0 run.

### 3.3 B3: pool-wipe severity

- **Model.** f ~ w_r·δ₁ + (1 − w_r)·Beta(m_r, c_r). A wipe is `Severity::Fraction(1.0)` with a
  `wipe` provenance flag. Its scope is the pool (type × AZ × market).
- **One mixture law everywhere:** the rate solver uses m̄_r = w_r + (1 − w_r)·m_r; Python
  `generator.py` and `model.py`, the Rust sampler (per pool and shared-shock marks), the
  reference-loss trigger diagnostic p_trig = w + (1 − w)·E[1 − (1 − f)^4], and refstats.
  Cross-language test vectors pin it.
- **Keys.** `["wipe", U(n)]` and `["shock_wipe", U(j)]`, drawn only when w > 0. With the same base
  shape, w = 0 is draw-identical.
- **Reader contract.**

  | Fit file | Model | Accepted by |
  |---|---|---|
  | `env.fit.v2` | `regime_compound_k2` | old and new (w = 0) |
  | `env.fit.v3` | `regime_compound_k2_wipe` | new only; old loader rejects the schema |
  | other combinations | — | refused |

  The run-config process name stays `regime_compound_k2` (driver dispatch, `build/env.rs:443`)
  and accepts both rows. **Override:** `[environment] shape.sev_wipe = { C, T }` (a new
  `ShapeOverrides` field beside `sev_c`, `sev_t`). Precedence: override, then fit, then 0.
  Weights must be finite and in [0, 1].
- **Fit (B.1).** The compound emission is exact for fixed exposure and regime within a bin. The
  fitter uses net drops of the previous tick's live count, and regimes switch within a bin, so the
  fit is **labelled an approximation**.
- **Collector decision rule** (B.1), before S0: simulate the AWS2 collector at each grid w and pick
  by a frozen distance. That choice overrides the likelihood winner; a flat curve means
  "unidentified", and O6's fallback applies.
- **Frozen for S0:** artifact `fit_aws2_pooled.json`, excised clock. The pooled shape and w apply
  to every spot pool, and the experiment sets h.

### 3.4 Reference statistics: four observers

`spotlab-refstats --collector` uses the shared fleet resolver (D-1). It accepts a config whose
calibration artifact is absent (`calib = "none"`, s_p = 1), so calibration can run first.

| Observer | Role |
|---|---|
| **Invariant** (fully exposed, no recovery) | analytic h_p, cluster sizes, inter-event timing, outage occupancy at scale 1 |
| **Refusal union** | exact interval union of windows and outages per pool (calibration target) |
| **AWS2 collector** | N = 16 per pool, 300 s tick; relaunch at kill + 150 s, or at refusal end, retried on the 180 s probe; a kill exactly on a tick boundary belongs to the later tick; realized live-exposure hazard; net-count statistics |
| **AWS3 probe** | one probe per pool per 195 s (300 s sensitivity), obtainable = not refused |

- `--kill-times` writes `refstats.kills.v1`.
- Calibration vs prediction is frozen in B.3. Trace uncertainty and simulated predictive intervals
  are reported separately, as diagnostics.
- The refstats **cache key** includes the resolved placement, universe and environment R
  (A.1). Today's key ignores placement (`run_config.py:135`).

### 3.5 Where fits live

| Artifact | Path | Git |
|---|---|---|
| Wipe fits | `data/env/fit_aws2_{pooled,<az>}.json` (`env.fit.v3`) | no |
| Regional fit | `data/env/regional/spothedge_aws3_v1.json` (`env.regional.v1`) | no |
| Cell calibration | `<plan>/env_calib/<calib_key>.json` (`env.regional_calib.v1`) | no |
| Fixtures | `spotlab/tests/fixtures/env/{fit_v3_wipe,regional_v1,regional_calib_v1}.json`, `tools/tests/fixtures/multizone_run_v3.toml` (A.0) | yes |
| Scripts, tables | `docs/design/multizone_fit/` | scripts yes |

## 4. Provider files

`providers/aws.toml` `[transfer]` gains `inter_region_per_gb` by source region and store→instance
terms (same-region, cross-region), pinned in MZ0. `PathClass` gains `CrossRegion`,
`StoreSameRegion` and `StoreCrossRegion`.

## 5. Configuration and identity (run.v3 only)

The sample is Appendix A.0. It is committed as a parse-tested fixture.

- **Promotion to run.v3** happens when any of these is operative:
  - a non-normalized placement;
  - `az_map`, `regions` or `region_coupling`;
  - `rho.frac_of_max` (any value);
  - `rho_region` with a non-zero fraction;
  - `regime_chain = "per_region"`;
  - `regional_outage`;
  - `shape.sev_wipe`, or an `env.fit.v3` fit;
  - `[network.inter_zone]`.

  Today promotion triggers only on pricing or `market_mix` (`run_config.py:430`).
- **Normalization** (each normal form gives the absent form's R):

  | Key | Normalizes to absent when |
  |---|---|
  | placement | one zone equal to top-level `zone` |
  | `rho_region.frac_of_max = 0` | and `regime_chain ≠ per_region` |
  | `shape.sev_wipe = {C: 0, T: 0}` | and the fit has zero wipe (or is v2) |
  | `regional_outage.scale = 0` | always (the calib reference is dropped too) |
  | `region_coupling` | B1 and B2 both absent |

  `rho.frac_of_max = x` is **not** normalized to `Value(x)`: it resolves per pool, which differs
  when h_p differ.
- **Identity layers.**
  - Rust execution and deployment identity carry the **physical** ordered zones (`candidate.v3.placement`).
  - The planner emits `meta.matched_fleet_key` = `id_of(candidate.v3 with placement replaced by
    {preset, k, launch, assign})` and `meta.preset`. Rotated singles share it, and the ledger
    pairs by it.
  - The v3 final remap (`stages.py:35`) maps rebill siblings by (provisional key, resolved
    placement, rep), so each sibling gets the candidate id of its physical placement.
- **Inputs.** `regional_outage.params` and `.calib` are kind `file` in the Rust and Python
  inventories, verified at load. Fits use `process.fit`.
- **Calibration key.** `calib_key` = `id_of(canonical_json(R_env without
  regional_outage.calib))`, plus the calibration protocol (seeds, horizon, tolerance). It is
  computable before the artifact exists, and the artifact records it.
- **Cell-level network.** `[network.inter_zone]`, `az_map`, `regions` and `region_coupling` are
  identical for every run of a cell's arm.
- **Byte-identity holds within a schema** (run.v2 untouched; run.v3 without new keys identical to
  main).

## 6. Engine and driver touch points; convergence

**Assumptions about the legacy/PP convergence** (design not yet published): one replica
abstraction with ordered member placements; one launch choke point (`reserve_launch`); one
physical node reservation path; one transfer submission path. If it differs, only the
integration packages (L*) retarget.

| ID | Location | Change | Package |
|---|---|---|---|
| D-1 | **Pure fleet resolver** used by `build/fleet.rs` (`pool_universe_of`, `warm_slots`, `set_pricing` reachability), `build/mod.rs:597`, refstats `build/env.rs:11–32` | Returns pools, unit → home zone, slots and the reachable set | C2 |
| D-2 | `ctx.rs` `reserve_launch` (:225/:239), reached by `Ctx::launch` and `pp_launch` (`pp.rs:892/943`) | `resolve_zone(origin, role, market)` per §2.3 | L2 |
| D-3 | `types.rs` `LaunchRequest`, `InstanceView` | `origin`; `home_zone`, `unit_id` | C1 (types), L2 (use) |
| D-4 | `policy/mod.rs` `replacement_of` (:202), `opf.rs` (:194–326), `pp_restart.rs`, `pp_shrink.rs`; `pp_spotserve.rs` | Origin propagation; OPF standby eligibility; refusal for multi-zone `pp_spotserve` | L2 |
| D-5 | IL `Engine::reserve_node` (`engine.rs:1854`) and its driver callers | Zone fixed at reservation | L1 |
| D-6 | `build/network.rs`, `execute_load_plan`, `apply_migrate`, `record.rs` `transfer_charges` | `resolve_path`; persisted charges | L4 |
| D-7 | `policy/migrate.rs` | `migration_scope` filter | L4 |
| D-8 | `observe.rs`, `outputs.rs`, `record.rs` | §2.6 outputs | L5 |
| D-9 | `build/env.rs` `build_environment` (:299, dispatch :443) | Region markets, coupling copies, outage source (`Composed(Windowed, RegionalOutage)`), thinning, wipe reader contract | **C4** |
| E-1 | IL `Flows` | Zone labels, directed AZ and store edges, path insertion (isolated engine feature with its own tests) | C3 |
| E-2 | IL request eligibility (entry, decoder choice at `engine.rs:4943–4947`) | Zone filter, `NoWorker` race, service-restored wakeup | L3 |

**Integration gate:**
- warm and pending nodes in several zones;
- a notice-time retry across zones;
- OPF fallback and standby promotion across zones;
- PP member replacement (restart, shrink);
- refusal of multi-zone `pp_spotserve`;
- P/D decoder loss mid-prefill and the all-zones-ineligible wakeup;
- partial transfer cancellation with charge reconciliation.

## 7. Planner

```toml
[placement]
primary_region = "us-east-1"
presets.single       = { rotate = ["us-east-1a", "us-east-1b", "us-east-1c"] }
presets.spread2      = { zones = ["us-east-1a", "us-east-1b"] }
presets.spread3      = { zones = ["us-east-1a", "us-east-1b", "us-east-1c"] }
presets.spread3_xreg = { zones = ["us-east-1a", "us-east-2a", "us-west-2a"] }
```

- **Static rules:**
  - every role needs ≥ k units;
  - the matched panel keeps N ≥ 3 for all presets;
  - zones must be offering-compatible.
- **Universe** is the union over presets, fixed per cell, and part of the cell key (h_R depends
  on it).
- **Sizing (O12).**
  - Aggregated shapes reuse single-zone N_min only after the **FF equivalence test** passes for
    every reused preset: each rotated single AZ, spread2, spread3 and spread3_xreg. Equality means
    `requests`, `ts_fleet` and bills equal outside zone fields, at N_min + 1 on 2 seeds.
  - A shape that fails is sized per placement.
  - P/D is always sized per placement.
- **`ff_rebill`:** exact with equal prices and verified equivalence. With unequal prices, siblings
  are billed from the destination-pool exposure of their assigned slots, or their FF arm runs
  directly.

## 8. Tests

- **Byte-identity gate on every merge:** goldens, the PP1 reference, run.v3 without new keys, and
  every normal form of §5.
- Unit and property tests are in A.5; diagnostics in B.3.

## 9. Experiment design (C)

### 9.1 Hypothesis and the dependence-only control

**H-MZ** (a hypothesis): spreading reduces cost per committed token more when AZs share regional
dependence than when they do not, at the same per-AZ process.

**`region_coupling = "independent_az"`:**
- Each AZ z of region R gets a **complete copy** of R's regional process, with R's resolved rates
  and parameter set: the market chain, shock arrivals, V, shock severities and wipe marks, the
  outage proposals and durations, and (shock-start) the copy's raw shocks, including shocks with
  no receiving pool.
- Under `per_region`, z's local arrivals are modulated by **its copy's** chain.
- All copies share the simulation clock and the −7 d burn-in.
- Copies are namespaced `@region:<R>@az:<az_id>`: generator bases, shock ids and mark keys (A.3).
  No id is shared between copies.
- **Single-AZ reuse.** In rep r, the rotation AZ (r mod 3) uses R's **original** stream; the other
  AZs use copies. With the same workload seed, the single arm is **byte-identical across the two
  arms** (asserted), so its term drops out of the interaction's noise.
- **Validation** (refstats, per AZ, between arms): the kill-count law per tick and per hour,
  refusal-spell lengths, kill/refusal overlap, lagged follow-on (next tick, ±5 min); and
  cross-AZ lift ≈ 1 in the control.

### 9.2 Primary contrast (frozen)

- **Panel (S0):** 4 shapes × 3 sizes (§9.4), aggregated, BF16, h = 10, 1× load, central
  environment, `same_zone`, held-out reps.
- **Rep alignment:** rep r uses `seed_base + r` for the workload and environment in all four arms
  (single and spread3 × coupled and control), rotation AZ (r mod 3), and the single-AZ reuse of §9.1.
- **Cost:** C = Σ_r costed-window `bill.total` / Σ_r in-window `ts_fleet.committed_tokens`.
- **Estimand (cost):** Δ = mean_c [log(C_single/C_spread3)_coupled − log(C_single/C_spread3)_control].
  **Positive means spreading helps more under dependence.**
- **Estimand (attainment):** Δ_Q, the same difference-in-differences on Q = n_slo / n_counted for
  SLO **`interactive`**, in percentage points.
- **Inference:**
  - For candidate c and arm a, the per-rep ratio-of-sums influence is
    φ_car = n·(cost_car/Σcost_ca − tok_car/Σtok_ca).
  - Per rep, ψ_r = mean_c Σ_a s_a·φ_car (Δ_Q likewise, with per-rep Q differences).
  - SE = sd(ψ)/√n; one-sided t with n − 1 df. This generalizes `contrast_log_ratio_ci`
    (`analysis/stats.py:193`).
- **Nulls:** H0_cost: Δ ≤ log 1.05; H0_Q: Δ_Q ≤ 2 pp. Holm over the two one-sided p-values at
  family level 0.10 (first cutoff 0.05). The claim rule is O16. 90% intervals are descriptive.
  The margins are practical thresholds (a 5% change in the ratio of placement benefits; a 2 pp
  attainment interaction), not power-derived.
- **Zero output:** candidates never leave the cost panel. If any arm of any candidate has
  Σ tok = 0, the cost endpoint is `undefined` (reported, not tested) and Holm runs on Δ_Q alone.
  Missing runs make the contrast `incomplete`.
- **Power and the frozen count.**
  - A **variance pilot** on disjoint seeds (`seed_base` 900–905, 6 reps, the four primary arms)
    estimates sd(ψ) for both endpoints. Its runs never enter inference.
  - The held-out count n is then frozen, **before any held-out run executes**, as the smallest
    n ∈ {12, 16, 20, 24} giving ≥ 80% noncentral-t power at α = 0.05 for true effects of 10%
    (cost) and 4 pp (Q).
  - If 24 is insufficient, n = 24 and the primary is labelled underpowered.
  - The review's conditional figures (≈ 45–49% power at n = 12 with SDs of 0.10 log and 4 pp)
    motivate the pilot.

### 9.3 Frozen run table

| ID | Contrast | Cells | Estimand |
|---|---|---|---|
| M1 | spread-k vs single, matched | S0 (spread3, xreg); spread2 in S2 | log cost ratio, ΔQ, descriptive |
| M2 | **Primary** | S0 | Δ, Δ_Q (§9.2) |
| M3 | spread3 vs spread3_xreg | S0, coupled | log cost ratio; labelled "also changes locations and paths" |
| M4 | `launch` arms | spread3, xreg × 3 arms, panel at N_min + 1, coupled, h = 10, 1× | Δ cost, zero-ready, relocation |
| M5 | (a) bundled central vs all-off; (b) one at a time: B1 off; B2 off (occupancy held per §3.2); w = 0 same base; frac_r {0.25, 1}; frac_g {0.1, 0.25}; outage scale {0.5, 2}; w {0.2, 0.5}; 300 s tick; shock start; per-AZ prices; hazard spread (O2: assignments A1 = (lo, mid, hi), A2 = (mid, hi, lo), A3 = (hi, lo, mid) over (az_a, az_b, az_c), factors (0.118, 0.527, 2.356)·h, one per rep cyclically) | spread3 vs single at N_min + 1 | log cost ratio per toggle; no refits |
| M6 | Network/migration | 2 shapes × {spread3, xreg} × `migrate_all` {same_zone, allow} × cap {inf, 10 Gbps/direction}; `home_region` at xreg | transfer $, migration outcomes, Δ cost |

**M6 deterministic checks** (scripted events, each separate):
1. Cross-zone EC2 migration under `allow`: class `CrossZone`, $0.02/GB.
2. Cross-region store read under `home_region`: class `StoreCrossRegion`.
3. Partial cancellation: charged bytes = bytes moved < total.
4. Finite cap: the capped flow's rate is ≤ cap and it completes later than the uncapped run.

- **Frontiers.** The matched panel gives matched-fleet curves only. The **full feasible
  frontier** comes from stage S1F: all 9 BF16 shapes, loads {0.5, 1, 2}, single and spread3,
  coupled, with a selector frozen on selection reps (lowest cost meeting q_min on `interactive`)
  and evaluated on held-out reps.
- **Secondary:** fixed-SLO cutoffs, failure-agnostic regret (placements tie failure-free, so it
  picks single), CVaR descriptive.

### 9.4 S0, pinned and costed

- **Shapes** (the F1/F2 BF16 set after its L40S drop, one per type at the smallest feasible TP):
  p5.48xl TP4, p5en.48xl TP2, g7e.24xl TP4, g7e.48xl TP4.
  - A shape not offered in all five S0 AZs is dropped before any run (MZ0).
- **Fleet:** sizes N_min + {0, 1, 2} with N ≥ 3, giving **12 candidates**, spot 1.0, policy
  `drain`, `replace_at = "notice"` (F1/F2's fixed policy).
- **Workload:** `mooncake-conversation.c131072` at the F1/F2 rate (1× load), t_end 46,800 s.
- **SLO:** `interactive`. **Outputs:** `standard`.
- **Arms:** {single, spread3, spread3_xreg} × {coupled, control} = 6.

| Item | Count | CPU-h at 12–28 s/sim-h (156–364 s/run) |
|---|---:|---:|
| Sizing (4 shapes × ≤ 4 probes × 3 selection seeds; reuse from F1/F2 where the config matches) | ≤ 48 | 2–5 |
| FF equivalence (4 shapes × 5 placements × 2 seeds) | 40 | 2–4 |
| B2 calibration and feasibility gate, B3 collector rule (environment-only) | — | ≤ 3 (measured) |
| Variance pilot (4 arms × 12 × 6) | 288 | 12–29 |
| Main LH at n = 12 / 24 (6 arms × 12 × n) | 864 / 1,728 | 37–87 / 75–175 |
| FF baselines (12 × n) | 144 / 288 | 6–15 / 12–29 |
| **S0 total, n = 12 / 24** | **1,384 / 2,392** | **≈ 62–143 / ≈ 107–245** |

- The planner prints exact deduplicated counts per category.
- Wall time is measured on one representative shape per arm before authorization.
- Later stages: S1F, S1 (loads), S2 (spread2, M4), S3 (M5), S4 (h ∈ {3, 30}), S5 (M6, ≈ 180 runs),
  S6 (P/D). Each is counted the same way and authorized separately. The naive full grid
  (≈ 70.8k runs) is not planned.

### 9.5 Labels

- "vLLM 0.32-class" (BF16 and FP8 never mixed).
- "V100-informed scenarios".
- "Flat hazard after 30 min".
- "TTFT server-side".
- "Inter-zone capacity uncapped".
- "Equal spot prices across zones".
- "Regional launch coupling absent" (B2 off) or "regional outages add refusal occupancy" (additive).
- "Global dependence retained" (frac_g > 0).
- "Wipe weight unidentified, scenario value" (if applicable).
- "Cross-region coupling at frac_g = 0 understates the all-9-AZ outage".

## 10. Work packages

**Core: pure config and core, no lifecycle; can land before convergence.**

| WP | Scope | Depends | Size |
|---|---|---|---|
| MZ0 | Pin transfer terms, latency, EFA, offerings, AZ IDs | — | S |
| C1 | run.v3 keys, validation, R, inventories, normalization, promotion, `matched_fleet_key`, A.0 fixture, `ids_v3.json` vectors; `LaunchOrigin` and view types | design approved | M |
| C2 | Pure fleet resolver (D-1), wired into build, refstats and pricing | C1 | M |
| C3 | IL Flows directed edges and `resolve_path` (E-1, A.2), isolated tests | C1 | M |
| C4 | Env core + **D-9**: B1 markets, `per_region`, coupling copies (A.3); B2 schedule and thinning; B3 mixture and reader contract; Python parity | C1 | L |
| C5 | refstats `--collector`, four observers, kills output, cache key | C2; validation needs C4 | M |
| C6 | Fits: `fit_regime.py --wipe` (B.1), `fit_regional.py` (B.2), `calibrate-env` (B.4) | C4, C5 | M |

**Integration (lifecycle; after convergence, on its boundaries).**

| WP | Scope | Depends | Size |
|---|---|---|---|
| L1 | Physical reservation zone (D-5) | C2, convergence | S–M |
| L2 | Launch origin, `resolve_zone`, OPF standby rules, PP pinning, `pp_spotserve` refusal (D-2–D-4) | L1 | M |
| L3 | P/D eligibility, race, wakeup (E-2) | L1 | M |
| L4 | Transfer submission and charges via `resolve_path`, `migration_scope` (D-6, D-7) | C3, L1 | M |
| L5 | Outputs (D-8), validators, readers | L2–L4 | S–M |
| PL | Planner axis, rotation, matched key, remap, equivalence-gated sizing, rebill | C1, L5 | M |
| VAL | B.3 diagnostics, coupling validation, S0 feasibility gate, B3 collector rule | C5, C6 | S–M |
| EXP | S0 spec, pilot, frozen n, estimators, figures | PL, VAL | M |

**Gates:**
- adversarial review of rev. 3;
- byte-identity on every merge;
- the integration gate (§6);
- semantic-merge review after the core and integration groups;
- VAL before EXP;
- owner authorization of S0.

## 11. Risks

- **Collector semantics** (net counts, relaunches) bias wipes and occupancies in unsigned directions.
- **B2 at h = 10** may be infeasible as held (the rev. 1 proxy needed h = 641). The gate decides,
  with the additive fallback.
- **w_T may be unidentified**; the scenario value is labelled.
- **Power:** the pilot may show n = 24 is insufficient; the primary is then labelled underpowered.
- **The convergence design may move seams;** only the L* packages retarget.

---

## Appendix A. Contracts

### A.0 Sample run.v3 (parse-tested fixture)

```toml
schema = "run.v3"
zone = "us-east-1a"

[environment]
az_map = { "us-east-1a" = "use1-az4", "us-east-1b" = "use1-az6", "us-east-1c" = "use1-az1" }
regions = { "us-east-1a" = "us-east-1", "us-east-1b" = "us-east-1", "us-east-1c" = "us-east-1" }
region_coupling = "regional"
regime_chain = "independent"
rho = { frac_of_max = 0.0 }
rho_region = { frac_of_max = 0.5 }
shape = { sev_wipe = { C = 0.0, T = 0.2 } }

[environment.regional_outage]
params = { path = "data/env/regional/spothedge_aws3_v1.json", sha256 = "0000000000000000000000000000000000000000000000000000000000000000" }
calib = { path = "plan/env_calib/k.json", sha256 = "0000000000000000000000000000000000000000000000000000000000000000" }
scale = 1.0
start = "poisson"

[placement]
zones = ["us-east-1a", "us-east-1b", "us-east-1c"]
launch = "same_zone"
assign = "round_robin"

[network.inter_zone]
same_region = { latency_ms = 1.0, gbps_per_direction = "inf" }
cross_region = { latency_ms = 30.0, gbps_per_direction = "inf" }
weight_store = "per_region"
migration_scope = "same_zone"
```

### A.1 Validation and R

- Zones are distinct, in `az_map` and `regions`, and offering-compatible.
- `rho_region`, `regional_outage`, `region_coupling` and `per_region` need `regions`.
  `shared` with `regions` is refused.
- `launch ≠ same_zone` with P/D is refused. Spread-k with fewer than k units is refused.
  Multi-zone `pp_spotserve` is refused.
- Every reachable cross-region path needs a price.
- R gains:
  - `environment.{az_map, regions, region_coupling, regime_chain, rho (frac form), rho_region,
    shape.sev_wipe, regional_outage{params, calib, scale, start}, resolved_markets{h_M,
    h_R by region, rho by pool}}`;
  - `candidate.placement`;
  - `network.inter_zone`.
- `env_id` takes the environment and network parts; `candidate_id` takes the physical placement.
- The refstats cache key = `id_of` over (R_env, universe, resolved placement, observer protocol).

### A.2 Path contract

- **Endpoints:** `Instance { id, zone }`, `Store { region }`. **Services:** `Ec2Ec2`, `StoreEc2`.
- **Routes:**
  - same zone: NIC → core → NIC;
  - cross-AZ: IP forced, NIC → AZ(a→b) → NIC;
  - store: per-client cap → store(R)→region(R′) edge (aggregate per direction, default inf) when
    R ≠ R′ → NIC.
- **Per-flow cap** = min(single-flow limit × streams, per-client cap, directed link cap).
- **Latency:** once per flow at setup; twice for `two_phase` migration.
- **Charges:**
  - `wl:` at submission, full bytes (as main; an S3 read cancelled early is over-charged,
    labelled);
  - `rec:` at delivery or abort, bytes moved (as main).
  - Price: `out` to the source zone or region, `in` to the destination zone.
  - The window rule is §2.4: no proration.
- **Reconciliation:** run totals and window totals separately, per class and overall:
  Σ flow `usd` = `bill.transfer` = Σ in-window `ts_fleet.transfer_usd`.

### A.3 Keys

| Stream | Key |
|---|---|
| region market base | `key_hash(rep_seed, ["envgen", "@region:<R>"])`; `regime`, `arrival`, `v` |
| coupling copy base | `key_hash(rep_seed, ["envgen", "@region:<R>@az:<az_id>"])`, same streams |
| regional shock id | `key_hash(rep_seed, ["ev", <base name>, U(j)])` with the base name of its generator |
| per-pool regional severity / wipe | `key_hash(B_p, ["rshock_sev" / "rshock_wipe", <base name>, U(j)])` |
| shared regional severity / wipe | `key_hash(B_gen, ["sev" / "wipe", U(j)])` |
| outage proposals / durations | `key_hash(B_gen, ["outage_arrival"])`, `["outage_dur", U(n)]` |
| window thinning | `["unavail_thin", pool, U(event_id)]` |
| pool event id | unchanged `["ev", pool, U(n)]`, n = merged ordinal |

All keys go in schemas §0.5 with vectors. With B1/B2 absent no generator exists, so streams are
byte-identical.

### A.4 Files

- `env.regional.v1`: `{schema, source{dataset, tick_s}, defaults{start, duration, overlap}, sets{<name>:
  {rate_per_day, lognormal{mu, sigma}, a, a_ci90, joint_spells_s, censored_s}}, region_map, fit,
  caveats}`.
- `env.regional_calib.v1`: `{schema, calib_key, protocol{seeds_cal, seeds_val, horizon_d,
  tol}, per_pool{<pool>: {s, target, achieved, achieved_val, ci90}}, infeasible[], mode: held |
  additive}`.

### A.5 Tests

| Area | Test |
|---|---|
| Identity | Promotion list; normal forms; matched key stable across rotations; remap by placement; refstats key; A.0 parses; Rust/Python parity |
| Assignment | Counts; markets; integral P/D groups with PP members; rotation |
| Launch | Origin through notice/kill/retry/OPF fallback/rebalance; standby eligibility; unique probe list; attempts for tried pools only; `At(t)`; all-refused contract; `pp_spotserve` refusal |
| P/D | Eligible-zone entry (property); local decoder; race; all-ineligible wakeup; detection delay |
| Paths | Routes, caps, latency, directed store edge; charge clocks; window boundary; reconciliation |
| B1 | h_p per grid point; cluster sizes and timing (invariant); realized live hazard (collector); `shared` refused |
| B2 | Monotone occupancy in s_p on fixed seeds; bisection convergence; validation on disjoint seeds; infeasible detection; schedule independent of probes; digest |
| B3 | Reader matrix; precedence; [0, 1] validation; mixture-law vectors (Python = Rust); h preserved; w = 0 same-base identity |
| Coupling | Single arm byte-identical across arms; per-AZ joint law (§9.1); cross-AZ lift ≈ 1 |
| FF equivalence | Every reused preset per shape |
| Integration | §6 gate |

## Appendix B. Fitting, calibration, diagnostics

### B.1 B3 wipe

- **Data:** AWS2 (us-east-2b, us-west-2a, us-west-2c; N = 16; 300 s), net drops (R2).
- **Emission:** `model.py` compound with ψ_r(0) = 1, ψ_r(k) = (1 − w_r)·E_Beta[(1 − f)^k] for
  k ≥ 1; labelled an approximation (net drops, within-bin switching).
- **Profile:** anchored base shape, frozen grid {0, 0.05, 0.1, 0.2, 0.3, 0.5}; excised and elapsed
  clocks; per AZ and pooled. An LRT only with a parametric bootstrap.
- **Collector decision rule** (frozen):
  1. For each grid w, run the AWS2 collector observer (200 seeds, trace lengths).
  2. Distance D(w) = Σ over {all-16 fraction, next-tick follow-on, multi-loss fraction} of
     ((sim median − trace)/√(trace SE² + sim SE²))², pooled over the three AZs.
  3. Choose argmin D. If every grid point is within D_min + 2, w is **unidentified** (O6 fallback).
  4. The collector choice overrides the likelihood winner.

### B.2 B2 regional fit (simulated method of moments)

- **Data:** AWS3 us-east-1 (4 AZs) and us-east-2 (2), 195 s.
- **Parameters:** μ_R and lognormal (μ_D, σ_D).
- **Moments:** joint all-AZ unobtainable fraction; joint spell median and p90; per-AZ fraction
  (local windows at the scenario's per-pool calibration).
- **Procedure:** probe observer, 200 seeds; day-block bootstrap CIs; burn-in −7 d; censoring at
  trace ends. Raw joint spells and the 300 s tick are sensitivities.

### B.3 Calibration vs prediction (frozen)

| Quantity | Observer | Role |
|---|---|---|
| Per-AZ loss rate | AWS2 collector | calibration |
| Same-region lift | AWS2 collector, AWS3 probe | scenario anchor for the ρ midpoint |
| Joint fraction, joint spells, per-AZ fraction (us-east-1, us-east-2) | AWS3 probe | calibration (B2) |
| All-16, next-tick, multi-loss | AWS2 collector | calibration (B3 rule) |
| AWS2 us-west-2 both-empty 0.334 | AWS2 collector | prediction (AWS2 reuse by B3 declared) |
| Obtainability series r; joint spell tails | AWS3 probe | prediction |
| Cross-region lift per pair (us-east-1 ↔ us-east-2 shown) | AWS3 probe | prediction |
| All-9 fraction 0.79% | AWS3 probe | prediction; frac_g sensitivity |

- **Frozen:** all same-region pairs; cross-region pairs individually; ±1 tick tolerance;
  env-spothedge §4 denominators.
- **Uncertainty:** day-block bootstrap with blocks of 1 and 3 days, shown beside the simulated
  5–95% intervals.

### B.4 B2 occupancy calibration

- **Inputs:** a config with `calib = "none"`, its `calib_key`, the target u_p from a B2-off
  environment-only run (refusal-union observer).
- **Bisection** on s_p ∈ [0, 1]:
  - calibration seeds 1001–1200, 60-day horizon after burn-in;
  - stop when |occ − u_p| ≤ 0.005 or the interval < 1e-3.
- **Validation:** seeds 2001–2100. The achieved 90% CI must contain u_p; otherwise the cell fails.
- **Infeasible:** occupancy at s_p = 0 exceeds u_p.
- **Feasibility gate (S0):** the same procedure at h = 10 for the five S0 AZs. Result `held` or
  `additive` (§3.2).
- One artifact per `calib_key`; both M2 arms read it.

## Appendix C. Answers to the Codex review of rev. 1 (`8324e83`)

| # | Answer (rev. 2) | Rev. 3 status |
|---|---|---|
| C1 identity | Accepted: v3-only, inventories, placement identity, normalization, promotion | Completed in §5, A.0, A.1 (D5) |
| C2 wipe likelihood | Accepted: compound ψ, `env.fit.v3` | Completed in §3.3, B.1 (D3) |
| C3 dependence-only M2 | Accepted: `independent_az`, signed contrast | Completed in §9.1–9.2, A.3 (D2, D4) |
| M4 B1 contract | Accepted | Copy and namespace rules in A.3 (D2) |
| M5 B2 observable | Accepted | Thinning process, gate, key (D1) |
| M6 refstats | Accepted | Four observers; collector owns live hazard (§3.4) |
| M7 replacement | Accepted | Unique probes, `any_zone` counts, standby lineage (§2.3) |
| M8 P/D | Accepted | PP group arithmetic, standby, all-ineligible (§2.1–2.3) |
| M9 route/price | Accepted | Charge clocks, store edge, M6 checks (§2.4, A.2, §9.3) |
| M10 estimands/budget | Accepted | Inference, pilot, frontier selector, S0 table (§9.2–9.4) |
| M11 touch points | Accepted | Core/integration split, D-9 owner (§6, §10) |
| m1 / m2 / m3 | Accepted | m2 counters and store attribution completed (§2.6) |
| O1–O14 | Accepted | O2, O4, O6, O7, O10, O12, O14 completed (§0.1) |

## Appendix D. Answers to the Codex review of rev. 2 (`825f619`)

| # | Finding | Answer | Where |
|---|---|---|---|
| D1 | **Critical.** B2 bisection invalid under `no_extend`; no S0 feasibility; calibration key circular | **Modified.** We adopt post-suppression thinning of the scale-1 accepted opener list (a labelled, different process; s = 1 is today's), which makes occupancy monotone so bisection is valid. The target is the exact refusal union; parameters, seeds, tolerance, horizon and no-window pools are pinned. Validation runs on disjoint seeds. One s set serves both M2 arms. `calib_key` comes from pre-calibration R. Refstats accepts `calib = "none"`. A measured S0 feasibility gate decides held vs additive | §3.2, §3.4, §5, A.4, B.4 |
| D2 | Independent-AZ control must copy the joint process | **Accepted.** Copies use the original rates and set; `per_region` copies drive local arrivals; raw shocks are kept for shock-start; ids and marks are namespaced; common clock and burn-in; outage schedule independent of events. Coupling mode is on the environment. Single-AZ stream reuse is adopted and asserted byte-identical. Within-AZ joint-law validation; frac_g > 0 labelled | §3, §9.1, A.3, A.5 |
| D3 | B3 approximation, collector rule, reader contract | **Accepted.** Labelled approximation; frozen collector decision rule overriding the likelihood winner, with an "unidentified" fallback; frozen artifact and clock; pooled-to-pool mapping; schema/model matrix; override in `environment.shape` with precedence; [0, 1] validation; one mixture law with cross-language vectors | §3.3, B.1, O6 |
| D4 | Primary inference and power | **Accepted.** Per-rep influence averaged over the panel; frozen rep alignment; committed tokens from `ts_fleet`; SLO `interactive`; zero output keeps the panel and makes the cost endpoint `undefined`; directional nulls with Holm at 0.10; claim rule O16; variance pilot on disjoint seeds; n frozen in {12…24} before held-out runs, with an underpowered label | §9.2, §9.4, O16 |
| D5 | Rotation key, FF remap, refstats key, promotion list, parseable sample | **Accepted.** Physical placement in execution identity plus `matched_fleet_key`; remap by placement and rep; refstats key extended; full promotion and normalization tables (incl. `az_map`, `rho.frac_of_max`, wipe, `per_region` at ρ_r = 0); A.0 is a parse-tested fixture | §5, A.0, A.1 |
| D6 | S0 costing incomplete | **Accepted.** Shapes, workload, rate, policy, SLO and outputs pinned; sizing, equivalence, calibration, pilot, LH and FF counted separately at 12–28 s/sim-h; equivalence for every reused preset; unequal-price rebill rule; frontier from S1F with a frozen selector; O15 reconciled (S0 only) | §7, §9.3–9.4, O15 |
| D7 | Packages vs convergence; PP re-shard; OPF standby; P/D with PP; all-ineligible | **Accepted.** Core vs integration split; convergence assumptions stated; D-9 owned by C4; multi-zone `pp_spotserve` refused; OPF standby eligibility and lineage; P/D groups in physical members; all-ineligible wakeup and detection delay; gate extended | §2, §6, §10 |
| D8 | Charge clock, window rule, store edge, distinct M6 checks | **Accepted.** Main's clocks kept per service (byte-identity) and stated; window by charge time without proration; directed store edge; store attribution; four separate deterministic checks incl. a binding cap | §2.4, A.2, §9.3 |
| D9 | Partial items (m2, O2, O12, O14, M6, M7) | **Accepted.** Counter definitions; enumerated O2 assignments; equivalence per reused preset; stable key; collector measures live hazard with frozen retry and tick rules; unique probe lists, `any_zone` counting, standby lineage | §2.3, §2.6, §3.4, §5, §7, §9.3 |

No finding was rejected. D1 is answered by choosing one of the review's two options (thinning
after building the scale-1 opener list) rather than the fixed-grid alternative.
