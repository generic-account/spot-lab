# Multi-zone placement and regional eviction coupling (design, rev. 2)

Status: **draft rev. 2.** Spec only; no code changes. Rev. 2 answers the Codex review of rev. 1
(`8324e83`: 3 critical, 8 major, 3 minor, O1–O14 comments); every finding is answered in
**Appendix C**. Detail that the front does not need is in Appendices A (contracts) and B (fits).

Builds on: `docs/design/env-spothedge.md` (evidence; recommendations P1–P3, P6),
`docs/design/availability.md` (launch windows, OPF, paired inference §6.3),
`docs/design/pricing-providers.md` (transfer terms; the ID0 identity contract of §4.0, **merged
on main in `0207e9c`**; that file's status line predates the merge), `docs/design/frontier.md`
(headline view), `docs/design/search-v3.md` §4 (counts), arch.md §5.2, §5.3, §8.4, §8.6, §10, §12.

## 0. Goals, scope, decisions

**Question.** How much does spreading whole replicas across zones, or across regions, reduce the
cost of correlated evictions? Today every run sits in one zone (arch §13).

**Goals.**
1. **(A) Multi-zone placement.** Whole replicas over a declared set of AZs, possibly in several
   regions. P/D service is zonal. Routing spans zones. Cross-zone bytes follow one path contract
   for routing, capacity and price. Replacement launch policy is a compared option.
2. **(B) Three owner-approved environment changes** (env-spothedge §6): B1 region-level ρ (P1);
   B2 region-coupled launch outages (P2); B3 a pool-wipe severity component fitted on AWS2 (P3).
   All are **V100-informed scenario models**, not predictions for H100/B200 pools.
3. **(C) A pre-registered experiment.** Frontier headline; one frozen primary interaction
   contrast with a dependence-only control; static, costed stages.

**Non-goals (binding, AGENTS.md).**
- No replica, PP group or P/D service unit is split across zones.
- **Change 4 (slow regime / age-dependent hazard, env-spothedge P4) is excluded** (not approved).
  The flat-after-30-min hazard is a stated limitation; we do not assert the sign of any bias it
  causes in policy comparisons (§9.5).
- No outcome-based reductions and no adaptive search. "Correlated shocks are what hurt" is H-MZ,
  a hypothesis (§9.1).

### 0.1 Decisions for the owner (recommended default first)

Rev. 2 adopts the review's O-table suggestions.

| # | Question | Recommended default | Alternative / sensitivity |
|---|---|---|---|
| O1 | Spot prices across zones (headline) | **Equal** across zones | Offering-covered, provenance-pinned per-AZ prices; any shared fallback visible per pool |
| O2 | Hazard across zones | **Equal h_p** | Stress: 20× geometric spread with pre-declared balanced assignments of high/low h to AZs |
| O3 | Regional outage starts (B2) | **Independent Poisson** (reference scenario) | Shock-triggered, a separate sensitivity with measured marginals |
| O4 | Per-zone refusal when B2 is on | **Hold spot-probe refusal occupancy** where feasible (calibrated, §3.2); infeasible cells rejected and listed | Additive (occupancy rises; labelled) |
| O5 | AWS3 tick | **195 s** | 300 s carried through rate and duration sensitivity |
| O6 | Wipe component | **Turbulent-only** (w_C = 0), frozen w_T grid; pooled fit as sensitivity; w = 0 on the same base shape as ablation | Per-zone fits |
| O7 | P/D replacement | **Home-zone pinning** with zone-aware entry routing | Group relocation (deferred) |
| O8 | Cross-zone KV migration | **Same-zone only** until cross-zone transport and estimates are validated; then `allow` vs `deny` in M6 | — |
| O9 | Weight store | **Pre-staged per region** (storage excluded, labelled) | `home_region` store, in M6 |
| O10 | Inter-zone capacity | **Uncapped aggregate**, protocol per-flow caps, labelled | At least one finite directional cap where traffic uses the edge (M6) |
| O11 | Client ingress | **Not modelled**; TTFT labelled server-side | Per-region ingress RTT (later) |
| O12 | Sizing | **Reuse single-zone N_min for aggregated configs that pass the FF equivalence check**; **P/D sized per placement** | Size every placement |
| O13 | ρ grid | **Static simplex frac_g + frac_r ≤ 1**, validated per resolved pool | — |
| O14 | Which AZs | **Pinned, offering-compatible AZ IDs**; the single-zone control **rotates statically** over the region's AZs by rep | First-k declared zones |
| O15 (new) | Primary sweep | **Authorize stage S0 only** (h = 10, 1× load, ≈ 1.9k runs ≈ 100 CPU-h, §9.4); later stages separately | Full grid |

## 1. Evidence (labels: strong / moderate / weak)

| Claim | Source | Strength |
|---|---|---|
| Same-zone follow-on 0.84–0.97 per loss tick (N = 16) | SpotHedge AWS2, reproduced (env-spothedge §3, §4.1) | strong |
| Same-region kill co-occurrence lift median ≈ 3× (0.55–13); cross-region median ≈ 1 (0.8–1.15), **except** us-east-1 ↔ us-east-2 1.8–2.9 | AWS2/AWS3 (§4.2) | strong (direction), moderate (magnitude) |
| ρ_region ≈ 0.5·ρ_max matches lift; no ρ matches series r or joint-empty | Model on the same footing (§5.2) | moderate |
| All AZs of a region unobtainable 2–3× independence (AWS2 us-west-2 0.334 vs 0.17; AWS3 us-east-1 0.287 vs 0.10; us-east-2 0.194 vs 0.077); us-west-2 33× on tiny marginals | §4.3 | strong |
| All 9 AZs unobtainable 0.79%; the product of the three regional joint fractions is ≈ 0.22% | §4.3; this review | strong: residual cross-region coupling exists |
| 12–48% of AWS2 loss ticks take all 16 nodes; model ≤ 13% | §4.1, §5.1 | moderate (one trace, net counts, relaunching collector) |
| Zone median gang lifetimes < 1 h to > 20 h; cross-region simultaneous preemptions rare | SkyNomad (GCP H100, paper only) | moderate (direction), weak (magnitude) |
| Whole-replica cross-region serving with on-demand fallback is deployed practice | SkyServe §4 | moderate |
| AWS cross-AZ EC2 transfer $0.01/GB each direction | Price List API (pricing-providers S5) | strong |
| Same-region S3→EC2 free; cross-region S3/EC2 at the source region's inter-region rate | AWS S3 FAQ, EC2 pricing; to pin in MZ0 | moderate until pinned |
| Per-flow 5 Gbps outside a placement group; EFA/RDMA does not cross AZs | EC2 bandwidth docs; to pin in MZ0 | moderate |
| ASG balanced-best-effort AZ distribution and AZ rebalancing | AWS Auto Scaling docs | strong (behaviour), regional only |

## 2. Placement model (A)

### 2.1 Zones, units, assignment

- **Zones are pinned AZ IDs** (`use1-az4`). The account's name ↔ ID map is a scenario input
  (`[environment] az_map`, digested). `PoolKey` strings keep zone **names** via that map, so
  existing pool strings and price tables are unchanged. A zone must offer every role's type
  (provider `zone_availability`; static check).
- **Placement unit** = the smallest thing in one zone:
  - aggregated: one instance with its `replicas_per_instance` replicas;
  - PP: all member instances of a replica;
  - P/D: one **service group**, the reduced integer `pd_ratio` (e.g. 1P:2D) of instances.
- **Static assignment.** Units go round-robin over the ordered zone list: zone i gets
  ⌊N/k⌋ + [i < N mod k]. On-demand units first from z_0, spot units continue, standby after.
  P/D groups are integral, and markets are assigned per group. Each unit gets an immutable
  **home zone**.
- **Single-zone control** rotates statically: rep r uses AZ (r mod 3) of the primary region. This
  is a pre-declared rule (O14).

### 2.2 Routing

- **Aggregated.** The role router sees every worker across zones (unchanged `kv_aware`).
- **P/D (zone-aware entry).** New and replayed requests go only to zones that have at least one
  ready, non-noticed prefill worker **and** one decode worker. A zone is chosen by the entry
  router's load metric over eligible zones, then local workers are chosen by the existing routers.
  The decoder is chosen in the prefill's zone. **Race:** if no local decoder exists at hand-off
  time, the request fails with `NoWorker`, enters the buffer with progress, and the policy
  resubmits through entry routing; the wasted prefill is counted. Hand-off estimates use the same
  eligibility. Zone-aware entry can change failure-free balance and cache hits, so P/D is sized
  per placement (O12) and enters the frontier only after that.
- **Ingress** is one global front end with no network delay (O11).

### 2.3 Replacement launch policy

Driver option `launch`; policies are unchanged except that the replacement request carries the
victim's identity.

| `launch` | Probe order |
|---|---|
| `same_zone` (default) | [home] |
| `preferred_fallback` | [home, then the placement's zones in declared order] |
| `any_zone` | Zones by fewest live units of the role (ties: home first, then declared order) |

- **Identity carried.** `LaunchRequest` gains `origin: Option<LaunchOrigin { home_zone, unit_id,
  obligation_id }>`. `replacement_of` (`policy/mod.rs:202`) fills it from the victim. It persists
  through notice, kill, retries, standby replenishment (a standby's home is its assigned zone)
  and OPF obligations, fallback and rebalance (availability.md §3.5). PP member launches are
  pinned to the replica's zone. No deficit heuristic is used.
- **Probing.** Zones are tried in order. `can_launch` runs, and an attempt is consumed, only for
  pools actually tried. Only the selected result is reserved, including `At(t)`. If every zone
  refuses, the policy gets `Unavailable { until: now + probe_s }` (same finite probe contract for
  windows and regional outages; reopening time never revealed).
- **OPF.** Spot in the probe order, then on-demand in the home zone. Rebalance back to spot keeps
  the obligation's home.
- **Realism.** `preferred_fallback` approximates ASG balanced-best-effort within a region; ASG
  then rebalances AZs, which v1 does not (no rebalance-to-home). Cross-region fallback assumes a
  controller above regional deployments, as SkyServe has. Labelled.

### 2.4 Cross-zone traffic and the path contract

One function resolves every transfer:
`resolve_path(src, dst, service, protocol) -> Path { class, edges, per_flow_cap, latency_s,
price_per_gb_out, price_per_gb_in }`. Estimates (migration planner, hand-off estimates),
admission, and actual flow submission all call it. Contract details are in Appendix A.2.

| Class | When | Default |
|---|---|---|
| P/D hand-off | never cross-zone (§2.2) | — |
| Decode migration (`rec:`) | destination in another zone | **same-zone only** (O8); `allow` in M6 |
| Weight load (`wl:`) | from the regional store; cross-region only with `home_region` | per-region store (O9) |
| PP activations | never (members share a zone) | — |

- **Endpoints** are instances (zone) or regional stores (region).
- **Inter-zone links** are **directed** zone-pair edges (default uncapped, O10; finite caps in M6).
- **Protocol.** Cross-AZ forces IP (no EFA/RDMA across AZs); per-flow caps = single-flow limit ×
  streams. Latency applies once per flow at setup (twice for `two_phase` migration).
- **Prices** (AWS): cross-AZ EC2↔EC2 $0.01/GB out of the source + $0.01/GB into the destination;
  same-region store→EC2 $0; cross-region at the source region's inter-region rate. A cross-region
  path that a run may use must have a price, or the config is refused.
- **Accounting.** Path and price are recorded at submission. Charged bytes are the bytes moved,
  at completion or cancellation, so removed endpoints stay attributable.

### 2.5 Prices

Instance prices come from `Pricing` keyed by `PoolKey`. Headline: equal across zones (O1).
Secondary: per-AZ `pool_constant` from pinned history, with `price_source = "shared_fallback"`
recorded per pool where history is missing. Price reachability (`build/fleet.rs` `set_pricing`,
today seeded from warm slots) covers **every pool a launch policy may reach**, i.e. all placement
zones × types × markets.

### 2.6 Outputs (additive; present only with a placement)

| Where | Addition |
|---|---|
| `instances.jsonl` | `home_zone`, `region`, `unit_id`, `obligation_id` (zone = current zone, already present) |
| `summary.per_zone` | Per zone and role: `target_units`, `ready_unit_s`, `zero_ready_s`, `target_shortfall_unit_s`, `relocated_in_unit_s` (units here whose home is elsewhere), `provider_losses`, `refusals` (by probed pool), and for P/D `ready_service_groups_s` (min of ready P and D in ratio); transfer bytes and dollars by class, attributed to the source zone (and to the destination for its inbound charge) |
| `summary.per_region` | `zero_ready_s` per role, `outage_s` (B2 ∩ window), `refusal_occupancy` per pool |
| `summary.placement` | Fleet-wide `zero_ready_s` per role and for P/D service; `target_shortfall_unit_s`; `relocation_unit_s` |
| `summary.regional_outage_digest` | Versioned SHA-256 over all regional episodes with start < t_end (beside `event_stream`) |
| `ts_zone.parquet` (`ts_zone.v1`) | Per (interval, role, zone) on the `ts_role` grid: time-averaged live, ready, pending and target units; relocated units |
| flows | `path_class`, `service`, `protocol`, `charged_bytes`, `usd` on `rec:` and `wl:` rows |

All sections have a costed-window value and a `_run` twin, as `summary.availability` does.

## 3. Environment changes (B)

All three are exogenous (arch §5.2). **CRN contract:** pairing holds across candidates and
placements **within a fixed environment variant, pool universe and cutoff**. No draw-identity is
claimed across environment variants: any non-zero ρ_region changes λ_idio and the event ordinals
that key victim and window draws. Regions come from the scenario:
`[environment] regions = { "<zone>" = "<region>" }`, required to cover the universe once present.

### 3.1 B1: region-level ρ

h_p = h_idio,p + ρ_g,p·h_M + ρ_r,p·h_R(p), with h_R the region market's hazard (default: max h_p
over the region's pools in the universe). Each region market has its own regime chain, arrivals
and shared uniform V; pool p receives a regional shock iff V < ρ_r,p. h_p is held fixed by
solving λ_idio,p. Keys, ordinals and severity/window keying are in Appendix A.3.

- **Chains.** `regime_chain = "independent"` (default) or the new `"per_region"` (a region's pools
  and its market share one chain). Today's `"shared"` spans all pools and therefore couples
  regions; it is **refused** when `regions` is set.
- **Config.** `rho = { frac_of_max = x }`, `rho_region = { frac_of_max = y }`, with
  ρ_max,p = min(1, h_p / h_level). Validation is per resolved pool: ρ_g·h_M + ρ_r·h_R ≤ h_p,
  including explicit `market_h` and zero-hazard pools (ρ = 0 there).
- **Grid** (static simplex, O13): frac_r ∈ {0, 0.25, **0.5**, 1 − frac_g}; frac_g ∈ {**0**, 0.1,
  0.25}. 0.5 is a **scenario midpoint**, not a fitted value.
- **Universe dependence.** The resolved h_R, h_M and per-pool ρ enter R's `environment` (so
  `env_id`). One fixed universe per cell (§7.2).
- **Tests** separate fully exposed h (analytic and long-run), realized live-exposure hazard,
  cluster-size distribution and inter-event timing (Appendix A.5).

### 3.2 B2: region-coupled launch outages

Per region, an exogenous process of **regional outages**. During an episode every spot pool of
the region refuses launches (`UnavailReason::RegionalOutage`). Outages kill nothing. Per-pool
windows (availability.md) stay alongside.

- **Starts.** Reference (O3): homogeneous Poisson proposals at rate μ_R; a proposal inside an
  open episode is suppressed (`no_extend`). Sensitivity `start = "shock"`: a regional shock opens
  an episode with probability q; its marginals are measured, never held by formula.
- **Durations.** Fitted latent regional durations (lognormal; Appendix B.2), **not** the raw joint
  spells, which mix regional episodes with overlapping local refusals. Raw joint spells are a
  sensitivity (an upper bound on regional durations).
- **Scale.** `scale` ∈ {0, 0.5, **1**, 2} multiplies durations. Openers are decided at scale 1
  and stretched, as `Windowed` does, so coverage nests.
- **Start state and censoring.** The process starts at −7 days (burn-in). Fits treat spells at
  trace ends as censored.
- **Held target (O4).** Hold each spot pool's **probe refusal occupancy** (the fraction of time a
  launch probe would be refused, from windows ∪ outages) at its value with B2 off, at the same
  hazard, severity and ρ. The knob is a per-pool **trigger thinning** s_p ∈ [0, 1] on window
  openers (an extra comparison against the existing `unavail_trigger` uniform, so openers stay
  nested). s_p is found by an **environment-only calibration** (refstats probe observer,
  bisection over seeds), not by formula, because B1 makes local windows dependent. If the outage
  occupancy alone exceeds the target (a_R > u_p), the cell is **infeasible**: rejected and listed.
- **Pinned calibration.** The planner stage `calibrate-env` writes `env.regional_calib.v1`
  (per cell: s_p, achieved occupancy and its CI), which runs read as a verified InputRef.
- **Reported outcome, not target:** fleet-empty time (depends on kills, retries and startup).

### 3.3 B3: pool-wipe severity

Per regime r, severity f ~ w_r·δ₁ + (1 − w_r)·Beta(m_r, c_r). A wipe is
`Severity::Fraction(1.0)`, which wipes the exposed pool under either victim mapper. The event
carries `wipe: true` as provenance. **Pool wipe** (type × AZ × market): other types and on-demand
are untouched. The rate solver uses the mixture mean m̄_r = w_r + (1 − w_r)·m_r, holding h fixed.

- **Keys.** `["wipe", U(n)]` (and `["shock_wipe", U(j)]`) are drawn only when w_r > 0. The Beta
  draw keeps its key, so w = 0 is draw-identical **given the same base shape**.
- **Fit files** use a new schema, **`env.fit.v3`**, model **`regime_compound_k2_wipe`**. Today's
  loader (`fit.rs` `FitV2::from_json_str`) rejects any schema other than `env.fit.v2` and any
  other model, so old binaries cannot silently drop the wipe.
- **Fit (Appendix B.1).** The compound emission is kept: ψ_r(0) = 1 and
  ψ_r(k) = (1 − w_r)·E_Beta[(1 − f)^k] for k > 0. w_T is profiled over a **frozen grid**
  {0, 0.05, 0.1, 0.2, 0.3, 0.5} with the base shape anchored. Excised and elapsed-time fits are
  compared. Any LRT uses a parametric bootstrap under w = 0. Net-tick predictions are checked under
  stated collector assumptions.
- **Sweep.** w_T ∈ {0 (same base shape), 0.2, fitted, 0.5}; the pooled fit is a sensitivity.

### 3.4 Reference statistics: three observers

`spotlab-refstats` gains a `--collector` mode that runs the environment alone over the run's
universe through the **same fleet resolution as the driver** (shared resolver, D-1). It has three
observers, each a frozen protocol:

| Observer | Use | Protocol |
|---|---|---|
| **Invariant** (fully exposed) | Tests | h_p, realized live-exposure hazard, cluster sizes, inter-event timing, outage occupancy vs analytic values |
| **AWS2 net-count collector** | Calibration and diagnostics | N = 16 per pool, 300 s tick, net counts at ticks, relaunch at kill or at window/outage end + 150 s, trace-length horizons, censoring at ends |
| **AWS3 probe observer** | Calibration and diagnostics | One probe per pool per 195 s tick (300 s sensitivity), obtainable = no window and no outage |

- `--kill-times kills.jsonl` (`refstats.kills.v1`) emits every kill:
  `{seed, t_s, pool, zone, region, event_id, shock_id?, region_shock_id?, wipe, n_killed}`, plus
  observer ticks. Statistic code is shared with `analysis/research/spothedge/stats.py`.
- **Calibration vs prediction** is frozen in Appendix B.3. Bands are **diagnostics**: trace
  uncertainty (aligned day-block resampling, block-length sensitivity) and simulated predictive
  intervals are reported separately, never merged into a pass/fail on calibrated quantities.
- **Regression target:** `spotlab/tests/fixtures/refstats_multizone.json` (few seeds, exact).

### 3.5 Where fits live

| Artifact | Path | Git |
|---|---|---|
| Wipe fits | `data/env/fit_aws2_{pooled,<az>}.json` (`env.fit.v3`) | no |
| Regional outage fit | `data/env/regional/spothedge_aws3_v1.json` (`env.regional.v1`, Appendix A.4) | no |
| Cell calibration | `<plan>/env_calib/<cell>.json` (`env.regional_calib.v1`) | no (plan artifact) |
| Fixtures | `spotlab/tests/fixtures/env/{fit_v3_wipe.json, regional_v1.json, regional_calib_v1.json}` | yes |
| Fit scripts and tables | `docs/design/multizone_fit/` (scripts, `results/`), summary in `data/env/README.md` | scripts yes |

All enter runs as verified InputRefs (§5), so a refit changes `env_id` and `run_id`.

## 4. Provider files

`providers/aws.toml` `[transfer]` gains `inter_region_per_gb` by source region and
`store_to_instance` terms (same-region, cross-region), pinned in MZ0 with source and date. GCP
and Azure get theirs where pricing-providers B1/B2 list them (labelled unverified there).
`PathClass` gains `CrossRegion`; `Path` carries the service (EC2↔EC2, store→EC2).

## 5. Configuration and identity (run.v3, ID0 on main)

**v3-only.** run.v2 refuses every new key. The planner **promotes** a run to run.v3 when any of
these is operative: a non-normalized placement, `regions`, `rho_region`, `regional_outage`,
`sev_wipe`, an `env.fit.v3` fit, or `[network.inter_zone]` (today promotion triggers only on
resolved pricing or `market_mix`, `run_config.py:430`).

```toml
[environment]
az_map  = { "us-east-1a" = "use1-az4", "us-east-1b" = "use1-az6", "us-east-1c" = "use1-az1" }
regions = { "us-east-1a" = "us-east-1", "us-east-1b" = "us-east-1", "us-east-1c" = "us-east-1" }
rho = { frac_of_max = 0.0 }
rho_region = { frac_of_max = 0.5 }
regime_chain = "independent"                       # | "per_region"
regional_outage = { params = { path = "…/spothedge_aws3_v1.json", sha256 = "…" }, scale = 1.0,
                    start = "poisson", couple = "regional",   # | "independent_az" (M2 control)
                    calib = { path = "…/env_calib/<cell>.json", sha256 = "…" } }
[environment.process.overrides]
sev_wipe_T = 0.2                                   # fit-level wipe comes from env.fit.v3

[placement]
zones = ["us-east-1a", "us-east-1b", "us-east-1c"]
launch = "same_zone"                               # | "preferred_fallback" | "any_zone"
assign = "round_robin"

[network.inter_zone]
same_region  = { latency_ms = 1.0,  gbps_per_direction = "inf" }
cross_region = { latency_ms = 30.0, gbps_per_direction = "inf" }
weight_store = "per_region"                        # | "home_region"
migration_scope = "same_zone"                      # | "allow"
```

- **Inputs.** `environment.regional_outage.params` and `.calib` are added to the Rust and Python
  input inventories (pricing-providers §4.0.1) as kind `file`, verified at load, projected by
  digest into `env_id` and `run_id`. `env.fit.v3` files use the existing `process.fit` InputRef.
- **Candidate identity.** `candidate.v3.placement = {zones (ordered), launch, assign}` enters
  `candidate_id` and R.
- **Normalization.** A one-zone placement normalizes to absent only when its zone equals the
  top-level `zone` (then `launch` and `assign` are inoperative). `sev_wipe_T = 0` normalizes to
  absent only when the fit's own wipe is zero. `rho_region.frac_of_max = 0` normalizes to absent.
- **Cell-level network.** `[network.inter_zone]`, `az_map` and `regions` are written **identically
  for every run of a multi-zone cell, single-zone control included**. Compared placements share
  them and pair within the cell.
- **Byte-identity holds within a schema:** run.v2 configs are untouched, and run.v3 configs
  without the new keys are byte-identical to current main (ids, manifests, outputs). No
  cross-version claim.
- Validation rules and the full R table are in Appendix A.1.

## 6. Engine and driver touch points (for the legacy/PP merge)

Each concern has **one owner function**, called from both paths, so the merge moves a call
rather than logic. Typed placement, physical node location, shared fleet resolution and the
environment-only collector land first (WP Z1, FR, RS).

| ID | Location | Change |
|---|---|---|
| D-1 | **Shared fleet resolution**: `build/fleet.rs` (`pool_universe_of` :189, `warm_slots` :213, `set_pricing` reachability), `build/mod.rs:597` (`DriverParams.location`), `build/env.rs:23–32` (refstats fleet) | One resolver returns pools, unit → home zone, slots and the price-reachable set; build, refstats and pricing all call it |
| D-2 | `driver/ctx.rs` `reserve_launch` (:225, pool at :239) | `resolve_zone(req.origin, role, market)` probes in policy order (§2.3); both `Ctx::launch` and `pp_launch` (`pp.rs:892`) reach it |
| D-3 | `spotlab-core/src/types.rs` `LaunchRequest`, `InstanceView` | `origin: Option<LaunchOrigin>`; views expose `home_zone`, `unit_id` |
| D-4 | `policy/mod.rs` `replacement_of` (:202), `policy/opf.rs` obligations (:194–326), `pp_restart.rs`, `pp_shrink.rs` | Copy origin from the victim; obligations keep it through fallback and rebalance; PP recovery stays inside the replica's zone (relocation without whole-replica semantics is refused) |
| D-5 | **Physical node location**: IL `Engine::reserve_node` (`src/simulation/engine.rs:1854`) and `add_worker_at(pool, FreshNode)` call sites (`driver/mod.rs` `setup_fleet` :804, `apply_launch` :2690; `pp.rs` `setup_pp_fleet` :335, `pp_reserve`) | Zone fixed at reservation, before any weight-load flow |
| D-6 | **Path contract**: `build/network.rs` (`nic_of` :93, `handoff_net` :164, load plans :10/:48), `driver/mod.rs` (`execute_load_plan` :2231, `apply_migrate` :2595), `record.rs` `transfer_charges` (:270) | Single `resolve_path`; path and charged bytes persisted at submission |
| D-7 | `policy/migrate.rs` destination set | Filter by `migration_scope`; same-zone first under `allow` |
| D-8 | `observe.rs`, `outputs.rs`, `record.rs` per-pool sections | §2.6 outputs, `regional_outage_digest` |
| D-9 | `build/env.rs` `build_environment` (:299) | Region markets, outage source (`Composed(Windowed, RegionalOutage)` behind `Availability`; event time, probe retry and coverage contract of availability.md §3.4 reused), wipe |
| E-1 | IL `Flows` (patch 19) | Node zone label; directed zone-pair edges; path insertion |
| E-2 | IL request **eligibility** where the engine builds candidate workers (entry routing; decoder choice at `engine.rs:4947`) | Zone filter for P/D entry and decoder choice; `NoWorker` race as §2.2 |

**Integration gate (one test run set):** warm and pending nodes in several zones; a notice-time
retry across zones; PP member replacement; P/D decoder loss mid-prefill; partial transfer
cancellation with charged-bytes reconciliation.

**Sequencing.** Z1, RS, EV1–EV3 and E-1/E-2 do not touch the paths the legacy/PP merge rewrites.
D-1, D-2, D-4, D-5 and D-6 do; land them after the merge, or before it with exactly one call per
path.

## 7. Planner

### 7.1 Placement axis (experiment.v3)

```toml
[placement]
primary_region = "us-east-1"
presets.single       = { zones = "rotate", over = ["us-east-1a", "us-east-1b", "us-east-1c"] }
presets.spread2      = { zones = ["us-east-1a", "us-east-1b"] }
presets.spread3      = { zones = ["us-east-1a", "us-east-1b", "us-east-1c"] }
presets.spread3_xreg = { zones = ["us-east-1a", "us-east-2a", "us-west-2a"] }
[search]
placement = ["single", "spread3", "spread3_xreg"]      # S0; spread2 in S2
launch = ["same_zone"]                                 # other arms only in the M4 block
```

- **Static rules.** A preset needs ≥ k units (P/D: groups) for every role; otherwise the candidate
  is rejected with reason `placement_units`. The **common-support panel** keeps only fleets with
  N ≥ 3 for every preset. The full feasible frontier is reported separately.
- Zones must be offering-compatible. `--zone` remains the home zone for specs without `[placement]`.

### 7.2 Universe, CRN, sizing, re-billing

- **Universe** = the union of all presets' zones × types × markets, fixed for the cell. Pool
  streams are universe-independent, but h_R is not (§3.1), so the universe is part of the cell key.
- **Sizing (O12).** Aggregated: `size` at single-zone and reuse, **only after the FF equivalence
  check** passes for that shape (single vs spread3 failure-free outputs equal outside zone fields).
  Shapes that fail are sized per placement. P/D: sized per placement.
- **`ff_rebill`** uses per-pool billed exposure from the run actually executed. With equal prices
  and verified equivalence, one FF run serves all presets.
- **Ledger columns:** `placement`, `placement_k`, `placement_regions`, `single_az`, `launch`,
  `env_arm` (`coupled` | `independent_az`), `rho_region_frac`, `rho_global_frac`, `outage_scale`,
  `wipe_w_T`, `zero_ready_s_<role>`, `region_zero_ready_s_<role>`, `target_shortfall_unit_s`,
  `relocation_unit_s`, `transfer_usd_<class>`, `regional_outage_digest`.

## 8. Tests and validation

- **Byte-identity (gate on every merge):** goldens and the PP1 reference unchanged; run.v3 configs
  without new keys byte-identical to main; each normalizing form (§5) gives the absent form's ids
  and outputs; `ids_v3.json` gains vectors for the new projections and inputs.
- **Unit and property tests:** Appendix A.5.
- **Model diagnostics:** Appendix B.3 (frozen before fitting).

## 9. Experiment design (C)

### 9.1 Hypothesis and controls

**H-MZ** (a hypothesis): spreading whole replicas reduces cost per committed token more when
zones share regional dependence than when they do not, at the same per-AZ process.

**Dependence-only control (`couple = "independent_az"`).** Every regional stream (the region
market chain, shock arrivals, shared uniform V, regional shock severities, and the regional outage
schedule) is replaced by **independent per-AZ replicas with identical parameters**, keyed
`@region:<R>@az:<zone>`. Local processes, B3, h_p, ρ fractions and per-pool trigger thinning are
unchanged. Each AZ's marginal process (kills and refusals jointly) is therefore identical in
distribution between arms. The invariant observer verifies this per AZ (§3.4). Only cross-AZ
dependence changes.

### 9.2 Primary contrast (frozen)

- **Panel:** the common-support aggregated panel (§7.1), BF16, h = 10 per instance-day, 1× load,
  central environment (frac_r 0.5, frac_g 0, outages ×1 with held occupancy, w_T fitted, equal
  prices and hazards), `same_zone`, held-out reps only.
- **Estimand:** Δ = mean over panel candidates c of
  [log(C_single,c / C_spread3,c)]_coupled − [log(C_single,c / C_spread3,c)]_independent_az,
  where C is cost per committed output token as a ratio of sums over held-out reps
  (Σ cost / Σ committed tokens, costed window). **Positive Δ = spreading helps more under
  dependence.**
- **Inference:** paired by rep within each arm; delta-method t on per-rep ratio-of-sums
  contributions (availability.md §6.3), 90% CI. **Material** only if the lower bound exceeds
  log(1.05). Held-out reps: **12** (selection 3).
- **Co-primary (attainment):** the same difference-in-differences on SLO attainment Q (percentage
  points; material at 2 pp). Holm across the two at family level 0.10.
- **Missing, infeasible, zero output.** Completeness is checked against the planned grid. A missing
  run makes the contrast `incomplete` (no estimate). A candidate with zero committed tokens summed
  over reps in any arm leaves the panel, counted and reported. FF-infeasible candidates never enter.

### 9.3 Frozen run table

| ID | Contrast | Cells (all frozen) | Estimand |
|---|---|---|---|
| M1 | spread-k vs single, matched fleets | S0 panel, both env arms; spread2 in S2 | log cost ratio and ΔQ per preset (descriptive, CI) |
| M2 | **Primary** (§9.2) | S0 | Δ, Δ_Q |
| M3 | spread3 vs spread3_xreg | S0, coupled arm | log cost ratio; labelled "also changes locations and network paths" |
| M4 | `launch` arms | spread3 and spread3_xreg × {same_zone, preferred_fallback, any_zone}, panel shapes at N_min + 1, coupled arm, h = 10, 1× | Δ cost, zero-ready time, relocation |
| M5 | Bundled and one-at-a-time | spread3 vs single at N_min + 1: (a) bundled central vs all-off (rev. 1's comparison, now a sensitivity); (b) toggles B1 off, B2 off (occupancy held), w_T = 0 on the same base shape; frac_r {0.25, 1}; frac_g {0.1, 0.25}; outage scale {0.5, 2}; w_T {0.2, 0.5}; 300 s tick; shock-start; per-AZ prices; hazard spread | log cost ratio per toggle; no refits inside toggles |
| M6 | Network and migration | 2 panel shapes, spread3 and spread3_xreg, `migrate_all` with `migration_scope` {same_zone, allow} × inter-zone cap {inf, 10 Gbps per direction}; plus `weight_store = home_region` at spread3_xreg; a check case asserts cross-zone bytes > 0 | transfer $, migration outcomes, Δ cost |

- **Optimized frontiers** (each placement's best fleet chosen on selection reps by a frozen
  selector, evaluated on held-out reps) are reported separately from matched-fleet M1–M3.
- **Secondary:** fixed-SLO cutoffs at pre-declared bars, regret of the failure-agnostic choice
  (placements tie failure-free; it picks single by convention), CVaR descriptive only (too few
  tail samples for inference).

### 9.4 Costed stages (static; each authorized separately)

Illustrative counts with a static panel of S = 6 shapes (one per type at its smallest feasible
TP) × 3 headroom sizes (N_min + {0, 1, 2}, N ≥ 3) = 18 candidates, spot-only, the spec's headline
policy, 15 reps (3 + 12), 13 h horizon at 15 s per simulated hour (195 s per run). The planner
prints exact deduplicated counts, sizing included, and a **measured** per-load cost replaces the
coefficient before authorization.

| Stage | Content | Runs | CPU-h |
|---|---|---:|---:|
| **S0** | 3 presets × 2 env arms × 18 × 15 LH + 18 × 15 FF | 1,890 | ≈ 102 |
| S1 | Loads {0.5, 2}× for S0 arms | ≈ 3,780 | ≈ 205 (+ load effect) |
| S2 | spread2 (M1) + M4 launch block | ≈ 900 | ≈ 49 |
| S3 | M5 toggles (≈ 14) × 2 presets × 6 candidates × 9 reps | ≈ 1,512 | ≈ 82 |
| S4 | h ∈ {3, 30} for S0 | ≈ 3,780 | ≈ 205 |
| S5 | M6 block | ≈ 180 | ≈ 10 |
| S6 | P/D after per-placement sizing | after sizing | — |

The review's naive grid (search-v3 LH grid × 3 loads × 4 placements × 2 arms) is ≈ 70.8k runs and
≈ 3,840 CPU-h. This staging replaces it. **Recommended: authorize S0 + S5 first** (≈ 112 CPU-h).

### 9.5 Labels (every figure)

"vLLM 0.32-class" (BF16 and FP8 never mixed); "V100-informed scenarios (2022–24
SpotHedge/SkyPilot traces)"; "flat hazard after 30 min (age dependence not modelled)";
"TTFT server-side (ingress not modelled)"; "inter-zone capacity uncapped" (unless swept); "equal
spot prices across zones"; "regional launch coupling absent" wherever B2 is off; "cross-region
coupling at frac_g = 0 understates the observed all-9-AZ outage (0.79% vs 0.22%)".

## 10. Work packages

| WP | Scope | Depends on | Size | Group |
|---|---|---|---|---|
| MZ0 | Pin transfer (EC2↔EC2, store→EC2, inter-region by source), latency, per-flow and EFA limits; AZ IDs and offerings | — | S | 1 |
| Z1 | run.v3 keys, validation, R/projections, input inventories (Rust + Python), normalization, promotion, `ids_v3.json` vectors | design approved | M | 1 |
| FR | Shared fleet resolution (D-1), typed placement, physical node zone (D-5, E-1 label only) | Z1 | M | 2 |
| RS | refstats `--collector`, three observers, `kills.jsonl`, shared stats, fixture | FR (resolver) | M | 2 |
| EV1 | B1 region markets, `per_region` chain, `independent_az` keying, manifest | Z1 | M | 2 |
| EV2 | B3: `env.fit.v3`, wipe draws, `fit_regime.py --wipe`, AWS2 fits (B.1) | Z1 | M | 2 |
| EV3 | B2: outage source, `fit_regional.py`, `env.regional.v1`, `calibrate-env`, outage digest | Z1, RS | M–L | 2 |
| NE | IL patch 19: directed zone-pair edges, path insertion, zone eligibility (E-1, E-2) | Z1 | M–L | 2 |
| DR | D-2, D-3, D-4, D-6 (path contract), D-7 | FR, NE; around the legacy/PP merge | M–L | 3 |
| OUT | D-8, validators, `analysis/outputs.py` readers | DR | S–M | 3 |
| PL | Placement axis, rotation, common support, FF-equivalence-gated sizing reuse, ff_rebill, ledger | Z1, DR | M | 3 |
| VAL | Appendix B.3 diagnostics report | EV1–EV3, RS | S–M | 3 |
| EXP | Spec, M1–M6 estimators, figures, S0 count and measured cost | PL, OUT, VAL | M | 4 |

**Gates:** adversarial review of rev. 2; the byte-identity gate on every merge; the integration
gate (§6); an independent semantic-merge review after groups 2 and 3; VAL before EXP; owner
authorization per stage. **Critical path:** Z1 → FR → NE → DR → PL → EXP.

## 11. Risks

- **Collector semantics.** AWS2 counts are net, from a relaunching collector. Wipes, empty
  fractions and lifetimes are biased in directions we cannot sign.
- **Outage ≠ kill.** B2 only refuses launches. The `start = "shock"` sensitivity partly covers
  regional events that also kill.
- **Weak identification of w_T** (B.1). The frozen grid and the w = 0 ablation bound its effect.
- **FF equivalence** may fail for some shapes (routing ties by instance order). Those shapes are
  sized per placement.
- **Infeasible held-occupancy cells** shrink the M5 grid. They are listed, not dropped silently.

---

## Appendix A. Contracts

### A.1 Validation and R

- Zones distinct, in `az_map` and `regions`, offering-compatible; `regions` covers the universe.
- `rho_region`, `regional_outage`, `couple`, `per_region` require `regions`. `regime_chain =
  "shared"` with `regions` is refused.
- `launch ≠ "same_zone"` with P/D is refused in v1 (O7). Spread-k with fewer than k units is refused.
- A run whose reachable paths include cross-region needs a price for each (service, source region).
- R gains `environment.{az_map, regions, rho_region, regime_chain, regional_outage{params,
  calib, scale, start, couple}, resolved_markets{h_M, h_R by region, rho by pool}}`,
  `candidate.placement`, `network.inter_zone`. Absent keys are omitted, and §5's normal forms apply.
  `env_id` takes the environment and network parts; `candidate_id` takes `placement`.

### A.2 Path contract

- `Endpoint = Instance { id, zone } | Store { region }`; `Service = Ec2Ec2 | StoreEc2`;
  `Protocol = Ip | Rdma`.
- `resolve_path`:
  - same instance: intra-node;
  - same zone: NIC → core → NIC, protocol as configured;
  - cross-zone: protocol forced to IP, NIC → directed link(a→b) → NIC, latency `same_region` or
    `cross_region`;
  - store: store endpoint (per-client cap) → [cross-region link if regions differ] → NIC.
- Per-flow cap = min(protocol single-flow limit × streams, per-client store cap, link cap).
- **Price**: `out` charged to the source per byte moved, `in` to the destination;
  `class ∈ {SameZone, CrossZone, CrossRegion, StoreSameRegion, StoreCrossRegion}`.
- **Persistence**: at submission the flow row gets path, class and prices; at completion or
  cancellation, `charged_bytes = moved bytes` and `usd`.
- **Reconciliation**: Σ flow `usd` = `bill.transfer` = Σ in-window `ts_fleet.transfer_usd` (by
  charge time), per class and in total.
- **Estimates** (migration deadline planner, hand-off estimate) call `resolve_path` and use its
  cap and latency.

### A.3 B1 keys and ordinals

| Stream | Key |
|---|---|
| region market base | `B_R = key_hash(rep_seed, ["envgen", "@region:<R>"])`; streams `regime`, `arrival`, `v` |
| independent-AZ replica (M2 control) | `key_hash(rep_seed, ["envgen", "@region:<R>@az:<zone>"])`, same streams |
| per-pool severity of regional shock j | `key_hash(B_p, ["rshock_sev", U(j)])`; shared mode `key_hash(B_R, ["sev", U(j)])` |
| regional shock id | `key_hash(rep_seed, ["ev", "@region:<R>", U(j)])` |
| pool event id | unchanged: `["ev", pool, U(n)]`, n = the pool's merged ordinal over idiosyncratic, global and regional events |
| window trigger/duration | pool-keyed by event id (default); with `shock_coupled`, keyed by the global or regional shock id |

- `@` names cannot collide with a `PoolKey`. The global market keeps its seeds. With ρ_region
  absent, no region generator exists, so the stream is byte-identical.
- All keys go in schemas §0.5 with test vectors.

### A.4 `env.regional.v1`

```json
{ "schema": "env.regional.v1",
  "source": { "dataset": "spothedge AWS3 = skypilot availability/1-node aws-02-15-2023", "tick_s": 195 },
  "defaults": { "start": "poisson", "duration": "lognormal", "overlap": "no_extend" },
  "sets": { "pooled": { "rate_per_day": 0.0, "lognormal": { "mu": 0.0, "sigma": 0.0 },
                        "joint_spells_s": [], "censored_s": [], "a": 0.0, "a_ci90": [0, 0] } },
  "region_map": [ { "match": "*", "set": "pooled" } ],
  "calibration": { "targets": "B.3 table", "fit": "smm", "n_sim_seeds": 200 },
  "caveats": ["V100 2023", "probe obtainability read as launch availability", "tick 195 vs 300 s"] }
```

`env.regional_calib.v1` is `{schema, cell_key, env_hash, per_pool: {<pool>: {s, occupancy_target,
occupancy_achieved, ci90}}, infeasible: [<pool>…], seeds}`.

### A.5 Tests

| Area | Test |
|---|---|
| Identity | Promotion; inventories; normal forms; `ids_v3.json` parity Rust/Python |
| Assignment | Round-robin counts; markets; integral P/D groups; PP members co-located; rotation by rep |
| Launch | Origin through notice → kill → retry → OPF fallback → rebalance; attempts only for tried pools; `At(t)` reservation; all-refused probe contract |
| P/D routing | Entry only to eligible zones (property test); decoder always local; `NoWorker` race path |
| Paths | Class, caps, latency per case; directed caps; cancellation charges; reconciliation |
| B1 | Analytic and simulated h_p per grid point (2%); realized live-exposure hazard; cluster sizes; timing; `shared` refused with regions |
| B2 | Outage occupancy vs a = μE[D]/(1 + μE[D]); calibration reaches the held occupancy within CI; infeasible detection; no kills; digest |
| B3 | m̄ and h preserved; all-N fraction rises with w; w = 0 draw-identical on the same base shape; v2 loader rejects v3 |
| Control | `independent_az` per-AZ marginals equal in distribution (invariant observer); cross-AZ lift ≈ 1 |
| FF equivalence | single vs spread3 failure-free outputs equal outside zone fields, per panel shape |
| Integration | The §6 gate |

## Appendix B. Fitting and diagnostics

### B.1 B3 wipe fit

- **Data.** AWS2 us-east-2b, us-west-2a, us-west-2c (N = 16, 300 s, ≈ 11 d each; 17/44/48 all-16
  loss ticks), R2 fraction counts.
- **Emission.** The existing compound `emission_table` (`tools/env/model.py:115`) with
  g_k = exp(−λ_r·dt·(1 − ψ_r(k))), ψ_r(0) = 1, ψ_r(k) = (1 − w_r)·E_Beta[(1 − f)^k] for k ≥ 1.
  A bin can hold zero, one or many events.
- **Procedure.**
  1. Anchor the base shape (π_T, κ, τ_T, Beta) at the pooled SkyPilot fit with h re-estimated per
     AZ. Profile w_T over the frozen grid.
  2. Repeat with the base shape free (sensitivity).
  3. Compare **excised** (m_t = 0 bins removed) vs **elapsed-time** fits (regime clock runs through
     empty bins).
  4. Predict net-tick statistics (all-N fraction, next-tick follow-on) through the AWS2 collector
     observer under relaunch delay {150, 300} s.
- **Inference.** Profile curve and grid argmax, per AZ and pooled. An LRT against w = 0 only with a
  parametric bootstrap (≥ 200 null simulations through the collector observer).
- **Output.** `env.fit.v3` with `params.severity.wipe = {C: 0, T: w}`, grid profile, both clocks,
  diagnostics. Sweep: {0 same base, 0.2, fitted, 0.5}; pooled fit as sensitivity.

### B.2 B2 regional fit (simulated method of moments)

- **Data.** AWS3 us-east-1 (4 AZs) and us-east-2 (2 AZs), 195 s tick.
- **Parameters** per set: μ_R, lognormal (μ_D, σ_D). Local windows are as fitted today, thinned
  by s_p to hold occupancy.
- **Moments.** Joint all-AZ unobtainable fraction; joint spell median and p90; per-AZ unobtainable
  fraction.
- **Fit.** Minimize the weighted distance over a grid, through the probe observer, 200 seeds; CIs
  by day-block bootstrap of the trace moments. Start at −7 d; censor spells at trace ends.
  Sensitivities: raw joint spells as durations; 300 s tick.

### B.3 Calibration vs prediction (frozen before fitting)

| Quantity | Observer | Role |
|---|---|---|
| Per-AZ h (loss rate) | AWS2 collector | calibration (all) |
| Same-region ±5 min lift | AWS2 collector (west-2 pair), AWS3 probe (transitions 1→0) | calibration of ρ midpoint only (scenario) |
| Joint all-AZ fraction, joint spells, per-AZ occupancy (us-east-1, us-east-2) | AWS3 probe | calibration (B2) |
| All-16 fraction | AWS2 collector | calibration (B3) |
| AWS2 us-west-2 both-empty (0.334) | AWS2 collector | **prediction** for B2 (AWS2 reused by B1/B3: declared) |
| Next-tick follow-on, multi-loss fraction | AWS2 collector | prediction |
| Same-region obtainability series r; joint spell distribution beyond median/p90 | AWS3 probe | prediction |
| Cross-region lift per pair, incl. us-east-1 ↔ us-east-2 | AWS3 probe | prediction (reported per pair, no pooled cutoff) |
| All-9 unobtainable (0.79%) | AWS3 probe | prediction; frac_g sensitivity |

- **Frozen details.** Pair sets: all AWS3 same-region pairs; all cross-region pairs listed
  individually. Tick tolerance ±1 tick. Denominators as env-spothedge §4. Holdouts as above.
- **Reporting.** Trace uncertainty by aligned day-block bootstrap (blocks of 1 and 3 days), and
  simulated 5–95% predictive intervals, side by side.

## Appendix C. Answers to the Codex review of rev. 1 (`8324e83`)

| # | Finding | Answer | Where |
|---|---|---|---|
| C1 | Identity premise stale; reuse ID0; inventories; placement in candidate and execution identity; normalization conditions; same-schema byte-identity; promotion; cell-level network constant | **Accepted.** v3-only, ID0 cited as merged. Outage params and calibration in both inventories with verified digests. Placement in `candidate_id` and R. Normalization only when the zone equals the top-level zone and the fit has zero wipe. Same-schema identity; promotion rule; cell-level `inter_zone`/`az_map`/`regions` identical across placements. The v2 route is not taken | §5, A.1 |
| C2 | B3 per-bin likelihood wrong; old readers drop wipe; weak identification | **Accepted.** Compound emission with ψ_r(k); `env.fit.v3` + model `regime_compound_k2_wipe` (old loader rejects both); frozen grid, anchored base, excised vs elapsed, parametric bootstrap LRT, collector checks; pooled and w = 0 same-base as defined sensitivities | §3.3, B.1 |
| C3 | M2 bundles local changes; needs dependence-only control and one frozen signed contrast | **Accepted.** `couple = "independent_az"` replicas of every regional stream incl. outages, B3 and local parameters kept, marginals verified. Primary Δ (log cost ratios, held-out, h = 10, 1×) with estimator and threshold; attainment co-primary; bundled comparison kept as M5(a) | §9.1–9.3 |
| M4 | B1 temporal/keyed contract; shared chain couples regions; ordinal rekeying; universe-dependent h_R; `frac_of_max`; validation | **Accepted.** Midpoint labelled scenario; separate tests; key table; CRN contract stated without cross-variant identity; `shared` refused with regions, `per_region` added; resolved markets in R/env_id and one universe per cell; explicit syntax and per-pool validation incl. zero-hazard and explicit `market_h` | §3, §3.1, A.3, A.5 |
| M5 | B2 fit vs held target refer to different observables; infeasibility; joint spells conflate local overlap; μ_R formula; start/censoring/retry | **Accepted.** Held target = probe refusal occupancy, environment-only calibration (not formula), infeasible cells rejected, shock-start measured only, fleet-empty an outcome; latent durations by SMM, raw spells as sensitivity; scale-1 openers kept; burn-in, censoring and probe contract specified | §3.2, B.2 |
| M6 | Bands mix calibration and prediction; observers; east-1/east-2 exception; all-9 tail | **Accepted.** Three observers; frozen calibration/prediction table; trace vs predictive intervals separate; per-pair cross-region reporting; all-9 gap labelled with frac_g sensitivity; "V100-informed scenarios"; B2-off label | §3.4, §9.5, B.3 |
| M7 | Deficit rule misplaces same_zone; carry home and obligation through lifecycle; probing contract; outputs; realism | **Accepted.** `LaunchOrigin` through notice, kill, retry, standby, OPF fallback/rebalance; PP pinned; deficit rule removed (not kept as `balanced`); attempts only for tried pools; selected-only reservation incl. `At(t)`; finite probe for outages; home vs current vs market lineage in outputs; ASG/SkyServe realism labels | §2.3, §2.6, D-3/D-4 |
| M8 | P/D needs zone-aware admission and recovery | **Accepted.** Eligible-zone entry routing, local decoder, `NoWorker` race, estimates with same eligibility, ready service-group capacity, integral groups with markets/standby, PP relocation without whole-replica semantics refused, P/D sized per placement and gated | §2.1–2.2, §7.2, E-2 |
| M9 | Placement alone cannot set route or price; directional caps; persistence; M6 cannot exercise as written | **Accepted.** Single `resolve_path` with endpoints, service and protocol for estimates, admission and submission; directed edges; IP across AZs; latency rule; charged bytes persisted at submission; prices required for all reachable cross-region paths; explicit M6 block with migration policy, home store, finite cap and a bytes-moved check | §2.4, A.2, M6 |
| M10 | Frozen estimands, common support, costed matrix; rebill; reachability; ~70k-run naive grid | **Accepted.** Frozen M1–M6 table; matched vs optimized frontiers separate; common-support panel plus full frontier; FF-equivalence-gated reuse; rebill from actual exposure; reachability covers all placement pools; ratio-of-sums delta-t with 12 held-out reps; zero-output/missing rules; Holm; CVaR descriptive; staged costs S0–S6 with S0 ≈ 1.9k runs / 102 CPU-h; measured cost before authorization | §2.5, §7, §9.2–9.4 |
| M11 | Touch points miss node reservation, PP launch, refstats fleet, outage contract, digest; D-9 unowned | **Accepted.** Zone at `reserve_node`; PP launch via `reserve_launch`; one fleet resolver shared by build, refstats and pricing; outage source reuses the availability contract; `regional_outage_digest`; integration gate; every D-item owned by a WP | §6, §10 |
| m1 | Wipe marker and naming | **Accepted.** `Fraction(1.0)` plus `wipe` provenance; "pool wipe" throughout | §3.3 |
| m2 | Drift and coverage definitions | **Accepted.** Drift split into target shortfall and relocation; attribution of refusals and dollars; `ts_zone` interval contract | §2.6 |
| m3 | Remove asserted bias direction | **Accepted.** Limitation kept, direction left open | §0 |
| O1–O14 | Review comments | **Accepted as written**: O2 balanced stress assignments; O3/O4 occupancy held where feasible; O5 300 s carried; O6 grid and pooled sensitivity; O7 pinning with zone-aware entry; O8 same-zone-only first; O9–O11 incl. a finite-cap case and server-side TTFT label; O12 P/D per placement; O13 per-pool validation; O14 pinned AZ IDs with static rotation. New O15 (authorize S0) | §0.1 |

No finding was rejected.
