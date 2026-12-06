# Multi-zone placement and regional eviction coupling (design, rev. 4)

Status: **draft rev. 4.** Spec only; no code changes. Rev. 4 applies all 6 major and 2 minor
findings from the confirmation review of rev. 3 (`99694b6`); Appendix D keeps the rev. 2 answers
and Appendix C the rev. 1 answers. Contracts are in Appendix A, fitting and calibration in
Appendix B.

Builds on: `docs/design/env-spothedge.md` (evidence; P1–P3, P6), `docs/design/availability.md`
(windows, OPF, paired inference §6.3), `docs/design/pricing-providers.md` §4.0 (ID0 identity,
merged in `0207e9c`), `docs/design/frontier.md`, `docs/design/search-v3.md` §4, arch.md §5.2,
§5.3, §8.4, §8.6, §10, §12. Coordinates with: `docs/design/convergence.md` on branch `converge`
(Convergence Spec v2, `0af7def`, unifying legacy and PP serving into one path). §6 and §10 state
which multizone packages touch convergence-rewritten files and land after convergence.

### Rev. 4 changelog (fixes from rev. 3 confirmation review)

| # | Severity | Finding | Fix in rev. 4 | Where |
|---|---|---|---|---|
| 1 | Major | `calib_key` included `region_coupling`, breaking shared calibration across M2 arms | Strip `region_coupling` and `region_coupling_reuse_az` (alongside `regional_outage.calib`) from `calib_key` | §5, B.4, A.5 |
| 2 | Major | B.4 validation had ≥ 41% false-failure rate, unpinned $u_p$ seeds/window, unclear failure fallback; B.2 omitted `us-west-2` | Tighten bisection tol to `≤ 0.001`; pin `[7 d, 67 d)` window and seeds `1001–1200` for $u_p$; validate paired $\text{occ}_{\text{val}} - u_{\text{val}}$ on `2001–2100` via Bonferroni $(1 - 0.05/\|P\|)$ CI overlapping `[-0.005, 0.005]` with `\|mean\| ≤ 0.010`; fall back to `additive` on infeasibility or validation failure; add AWS3 `us-west-2` (3 AZs) set plus `pooled` fallback | §3.2, O4, A.4, B.2–B.4 |
| 3 | Major | Single-AZ reuse lacked a config field; whole-run byte-identity impossible under `Driver::run` | Add `[environment] region_coupling_reuse_az` (projected into `R`, stripped from `calib_key`); drop whole-run byte-identity in favour of exact active-AZ stream byte-identity + stated serving/billing equivalence | §3, §5, §9.1, A.0–A.1, A.5 |
| 4 | Major | $\Delta_Q$ sign inverted/ambiguous and departed from ratio-of-sums; zero-output Holm conditionally shifted $\alpha$ | Write $\Delta_Q = 100 \cdot \text{mean}_c [(Q_{\text{spread3}} - Q_{\text{single}})_{\text{coupled}} - (Q_{\text{spread3}} - Q_{\text{single}})_{\text{control}}]$ with ratio-of-sums influence (`stats.py:229–244`); set $p_{\text{cost}} = 1.0$ inside 2-endpoint Holm on $\Sigma\text{tok} = 0$ or $\Sigma\text{cost} = 0$ | §9.2 |
| 5 | Major | `wl:` charge rule stated full bytes on cancel, contradicting `main` (`record.rs:273–290`) | Align §2.4 and A.2 to `main` (`f.start`, `f.bytes` on completion, `f.moved` on cancel, uncharged if still in flight at `sim_end`); state window vs full-run reconciliation filters (`outputs.rs:583`) | §2.4, A.2, A.5 |
| 6 | Major | C3 (`E-1`) edits `src/kv_cache/graph.rs` (convergence WP3 seam); C2 overlaps WP4; convergence status stale | Cite `origin/converge:docs/design/convergence.md` (`0af7def`); note C3 edits `graph.rs` + `flows.rs`; classify all packages touching convergence-rewritten files (C2, C3, L1–L5) to land after convergence; fix stale citations | §6, §10, §11 |
| 7 | Minor | B.1 operational gaps (base shape, per-AZ $h$, SE definitions, $w_C = 0$); ambiguous §3.4 collector retry | Pin AWS2 `w = 0` excised base shape, $w_C = 0$, collector-calibrated per-AZ $h_z$, bootstrap SE of 200-seed median (`sim SE`) and 1-day block bootstrap (`trace SE`); rewrite §3.4 collector retry unambiguously | §3.3–3.4, B.1 |
| 8 | Minor | `rep_seed` / pilot seed / $n = \max$ wording; validation-before-normalization & `fit` load in `identity.rs`; refstats key extends existing; `RegimeCompound` $t=0$ burn-in; O15 `104` vs `107` | Apply all five targeted clarifications and verify code citations against `main` (`0b56388`) | O15, §5, §9.1–9.2, A.1 |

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
| O4 | Refusal occupancy with B2 on | **Held** via post-suppression thinning (§3.2) **if the S0 feasibility gate and B.4 validation pass**; otherwise B2 runs **additive**, occupancy reported and labelled | Always additive |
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
| O15 | Authorization | **S0 only** (variance pilot + main block at the frozen count, upper bound ≈ 2.4k runs, ≈ 107–245 CPU-h, §9.4); S5 is the recommended next stage, authorized separately | — |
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
  On-demand first, then spot, then standby, as one continuing sequence (standby resumes at the
  zone after the last active unit). P/D groups are integral, with markets per group. Each
  unit has an immutable **home zone**.
  A P/D service group is scaled up to whole instances: the reduced ratio is multiplied by the
  smallest factor that makes both roles' replica counts multiples of their replicas per instance.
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
- **Charge clocks and bytes are unchanged from main** (`spotlab/src/driver/record.rs:273–290`, A.2):
  `wl:` stamped at submission (`f.start`), charging `f.bytes` on completion, `f.moved` on
  cancellation, and uncharged if still in flight at `sim_end`; `rec:` stamped at delivery (bytes)
  or abort (bytes moved). A charge enters `bill.transfer` iff its charge time is in `[t_warm, t_end)`.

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
and cutoff. No draw identity is claimed across variants, except the single-AZ active-stream reuse
of §9.1, which is exact by construction. `[environment] regions` maps zones to regions.
`[environment] region_coupling = "regional" | "independent_az"` selects the M2 arm, with optional
`region_coupling_reuse_az = { "<region>" = "<az>" }` (allowed only under `"independent_az"`,
§9.1). It applies to B1 and B2 and is operative whenever either is on.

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
- **Target.** u_p is the refusal-union occupancy on `[7 d, 67 d)` with B2 off at the same h, shape,
  ρ, scale and windows (`params_v3.json` pooled set, `reference_loss`, n_ref 4).
- **Calibration** (B.4): bisection on calibration seeds `1001–1200` to `≤ 0.001` absolute (or
  bracket `< 1e-3`), then paired validation on disjoint seeds `2001–2100`. One s_p set is used by
  both M2 arms (`calib_key` strips `region_coupling` and `region_coupling_reuse_az`, §5).
- **Infeasible:** a_R > u_p (on calibration seeds, `occ(0) > u_p`), or a pool without windows
  whose target ≠ its outage occupancy.
- **S0 feasibility gate and fallback** (environment-only, before S0): run B.4 at h = 10 for the
  five S0 AZs under the central environment and fitted regional outage sets.
  - If every S0 pool is feasible **and passes B.4 validation**, B2 runs **held** (`mode = "held"`).
  - If any pool is infeasible **or fails B.4 validation**, B2 falls back to **additive** (`mode =
    "additive"`, s_p = 1, recording `infeasible[]` / `failed_val[]` in the artifact), with realized
    occupancy reported and the label "regional outages add refusal occupancy". O4's default changes
    accordingly.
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
- **Collector decision rule** (B.1), before S0: fix $w_C = 0$, simulate the AWS2 collector at each
  grid $w_T$ and pick by a frozen distance. That choice overrides the likelihood winner; a flat
  curve means "unidentified", and O6's fallback applies.
- **Frozen for S0:** artifact `fit_aws2_pooled.json`, excised clock. The pooled shape and w apply
  to every spot pool, and the experiment sets h.

### 3.4 Reference statistics: four observers

`spotlab-refstats --collector` uses the shared fleet resolver (D-1). It accepts a config whose
calibration artifact is absent (`calib = "none"`, s_p = 1), so calibration can run first.

| Observer | Role |
|---|---|
| **Invariant** (fully exposed, no recovery) | analytic h_p, cluster sizes, inter-event timing, outage occupancy at scale 1 |
| **Refusal union** | exact interval union of windows and outages per pool (calibration target) |
| **AWS2 collector** | N = 16 per pool, 300 s tick; on kill, attempt relaunch at `t_kill` — if accepted, live at `t_kill + 150 s`; if refused, retry every 180 s (non-oracle finite probe) until accepted at `t_acc`, then live at `t_acc + 150 s`; a kill exactly on a tick boundary belongs to the later tick; realized live-exposure hazard; net-count statistics |
| **AWS3 probe** | one probe per pool per 195 s (300 s sensitivity), obtainable = not refused |

- `--kill-times` writes `refstats.kills.v1`.
- Calibration vs prediction is frozen in B.3. Trace uncertainty and simulated predictive intervals
  are reported separately, as diagnostics.
- The refstats **cache key** extends the existing key (`tools/planner/plan/run_config.py:135–145`)
  with the resolved placement, universe, environment R and observer protocol (A.1). Today's key
  ignores placement.

### 3.5 Where fits live

| Artifact | Path | Git |
|---|---|---|
| Wipe fits | `data/env/fit_aws2_{pooled,<az>}.json` (`env.fit.v3`) | no |
| Regional fit | `data/env/regional/spothedge_aws3_v1.json` (`env.regional.v1`) | no |
| Cell calibration | `<plan>/env_calib/<calib_key>.json` (`env.regional_calib.v1`) | no |
| Fixtures | `spotlab/tests/fixtures/env/{fit_v3_wipe,regional_v1,regional_calib_v1}.json`, `tools/tests/fixtures/multizone_run_v3.toml` (A.0) | yes |
| Scripts, tables | `docs/design/multizone_fit/` | scripts yes |

## 4. Provider files

`providers/aws.toml` `[transfer]` gains `inter_region_per_gb` by directed corridor
(`"<src>-><dst>"`; a `"<src>->*"` key declares a source-wide default explicitly, and an uncovered
corridor is unpriced and refused when reachable) and store→instance terms (same-region,
cross-region, keyed the same way), pinned in MZ0. `PathClass` gains `CrossRegion`,
`StoreSameRegion` and `StoreCrossRegion`.

## 5. Configuration and identity (run.v3 only)

The sample is Appendix A.0. It is committed as a parse-tested fixture.

- **Promotion to run.v3** happens when any of these is operative:
  - a non-normalized placement;
  - `az_map`, `regions`, `region_coupling` or `region_coupling_reuse_az`;
  - `rho.frac_of_max` (any value);
  - `rho_region` with a non-zero fraction;
  - `regime_chain = "per_region"`;
  - `regional_outage`;
  - `shape.sev_wipe`, or an `env.fit.v3` fit;
  - `[network.inter_zone]`.

  Today promotion triggers only on pricing or `market_mix` (`tools/planner/plan/run_config.py:435`).
- **Validation and normalization order.** Input verification and config validation run **before**
  normalization: invalid combinations (such as P/D `launch ≠ same_zone` on a 1-zone placement) are
  rejected rather than silently dropped, and `InputRef` files/digests (including
  `regional_outage.params` and `.calib`) are verified at load before `regional_outage.scale = 0`
  normalizes the block away. Inside `resolve_v3` (`spotlab/src/driver/config/identity.rs:446–453`)
  and `run_config.py`, C1 must load and parse the verified `process.fit` JSON to check the
  `env.fit.v3` / zero-wipe normalization and populate `resolved_markets`.
- **Normalization** (each normal form gives the absent form's R):

  | Key | Normalizes to absent when |
  |---|---|
  | placement | one zone equal to top-level `zone` |
  | `rho_region.frac_of_max = 0` | and `regime_chain ≠ per_region` |
  | `shape.sev_wipe = {C: 0, T: 0}` | and the fit has zero wipe (or is v2) |
  | `regional_outage.scale = 0` | always (the calib reference is dropped too, after verification) |
  | `region_coupling` | B1 and B2 both absent |
  | `region_coupling_reuse_az` | empty, or `region_coupling` absent |

  `rho.frac_of_max = x` is **not** normalized to `Value(x)`: it resolves per pool, which differs
  when h_p differ.
- **Identity layers.**
  - Rust execution and deployment identity carry the **physical** ordered zones (`candidate.v3.placement`).
  - The planner emits `meta.matched_fleet_key` = `id_of(candidate.v3 with placement replaced by
    {preset, k, launch, assign})` and `meta.preset`. Rotated singles share it, and the ledger
    pairs by it.
  - The v3 final remap (`tools/planner/plan/stages.py:33–50`) maps rebill siblings by (provisional
    key, resolved placement, rep), so each sibling gets the candidate id of its physical placement.
- **Inputs.** `regional_outage.params` and `.calib` are kind `file` in the Rust and Python
  inventories, verified at load. Fits use `process.fit`.
- **Calibration key.** `calib_key` = `id_of(canonical_json(R_env with regional_outage.calib,
  region_coupling, and region_coupling_reuse_az stripped))`, plus the calibration protocol (seeds,
  measurement window, tolerance). Stripping `region_coupling` and `region_coupling_reuse_az` guarantees
  both M2 arms (`regional` and `independent_az`) share one `calib_key` and one artifact; it is
  computable before the artifact exists, and the artifact records it.
- **Cell-level network.** `[network.inter_zone]`, `az_map`, `regions` and `region_coupling` mode
  are identical for every run of a cell's arm (`region_coupling_reuse_az` varies with the rep's
  rotated AZ `r mod 3` on the `independent_az` arm and is stripped from `calib_key`).
- **Byte-identity holds within a schema** (run.v2 untouched; run.v3 without new keys identical to
  main).
- **Provider file in R.** The provider file's content hash is part of R, so any edit to
  `providers/aws.toml` (including the MZ0 terms) changes every run.v3 `run_id` and `env_id`; this is
  accepted (no stored run.v3 results exist).
- **run.v2 carries no `[placement]`.** Rust refuses any `[placement]` on run.v2, even one that
  normalizes away; the planner drops a placement that normalizes to absent before emitting run.v2,
  so single-zone ids are unchanged. An `env.fit.v3` fit on run.v2 is refused at identify time.

## 6. Engine and driver touch points; convergence

**Coordination with `converge` (`docs/design/convergence.md`, Convergence Spec v2, `0af7def`):**
the serving core is being unified on branch `converge` into one serving path (`P = 1` as a
degenerate pipeline, WP0–WP7): one `MemoryGraph` node per physical `Inst` (`Engine::reserve_node`,
WP3/WP4), unified KV transfers (`submit_kv_transfer` / `estimate_kv_transfer` / `project_kv_queue`
in `src/kv_cache/graph.rs`, WP3), one `ReplicaRuntime` + `LossPipeline` + `ControllerView`
(WP4/WP5, deleting `spotlab/src/driver/pp.rs` and `detect.rs`), replica-keyed `RecoveryPolicy`
with `reconfigure(Plan)` / `SlotTarget::Launch(LaunchRequest)` / `PromoteStandby` /
`launch_standby` (WP0/WP6, deleting `policy/pp_restart.rs`), and unified `outputs.v3` (WP7).

Every multizone package that edits a file rewritten by convergence (**C2, C3, and L1–L5**)
**lands after convergence** against those unified seams. `main` (`0b56388`) line citations below
anchor the pre-convergence behavior alongside each row's convergence target.

| ID | Location (`main` `0b56388` → `converge` `0af7def`) | Change | Package |
|---|---|---|---|
| D-1 | **Pure fleet resolver** wired into `build/fleet.rs` (`pool_universe_of`, `warm_slots`, `set_pricing` reachability), `build/mod.rs:647–667`, refstats `build/env.rs:11–34` (`build/{fleet,mod}.rs` rewritten by convergence **WP4**) | Returns pools, unit → home zone, slots and the reachable set | **C2** (after convergence) |
| D-2 | `ctx.rs` `reserve_launch` (`:225`, `:239`), reached by `Ctx::launch` and `pp_launch` (`pp.rs:943–956`) → unified `runtime.rs` / `ctx.rs` (`reconfigure(Plan)` / `launch_standby`, **WP4/WP5**) | `resolve_zone(origin, role, market)` per §2.3 | L2 (after convergence) |
| D-3 | `spotlab-core/src/types.rs` `LaunchRequest`, `InstanceView` (rewritten by convergence **WP0**, carried inside `SlotTarget::Launch(LaunchRequest)` in `Plan`) | `origin`; `home_zone`, `unit_id` | **L2** (after convergence) |
| D-4 | `policy/mod.rs` `replacement_of` (`:217`), `opf.rs` (`:191–330`), `pp_shrink.rs`, `pp_spotserve.rs` (`pp_restart.rs` deleted by **WP6**, absorbed into unified `Drain`) | Origin propagation; OPF standby eligibility; refusal for multi-zone `pp_spotserve` | L2 (after convergence) |
| D-5 | IL `Engine::reserve_node` (`src/simulation/engine.rs:1854`, **WP3**) and its `driver/runtime.rs` callers (**WP4**) | Zone fixed at physical node reservation | L1 (after convergence) |
| D-6 | `spotlab/src/driver/build/network.rs` (**WP3**), `execute_load_plan` / `apply_migrate` (**WP4**), `record.rs` `transfer_charges` (`:273–290`, **WP7**) | `resolve_path`; persisted charges | L4 (after convergence) |
| D-7 | `spotlab/src/policy/migrate.rs` (**WP6**) | `migration_scope` filter | L4 (after convergence) |
| D-8 | `spotlab/src/driver/{observe,outputs,record}.rs` (`outputs.v3`, **WP7**) | §2.6 outputs | L5 (after convergence) |
| D-9 | `spotlab/src/driver/build/env.rs` `build_environment` (`:299`, dispatch `:443`) — disjoint from convergence | Region markets, coupling copies, outage source (`Composed(Windowed, RegionalOutage)`), thinning, wipe reader contract | **C4** (pre-convergence) |
| E-1 | IL **`src/kv_cache/graph.rs`** (`Endpoint` `:49`, `MemoryGraph` `:260`, unified `submit_kv_transfer` `:3357`, rewritten by convergence **WP3**) + `src/kv_cache/flows.rs` (`:113`) | Node zone labels, directed AZ and store edges, `resolve_path`, path insertion + isolated tests | **C3** (after convergence) |
| E-2 | IL request eligibility (entry, decoder choice at `src/simulation/engine.rs:4943–4947` / `engine/pd.rs`, **WP2/WP3**) | Zone filter, `NoWorker` race, service-restored wakeup | L3 (after convergence) |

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
- All copies share the simulation clock: Poisson `RegionalOutage` streams use the −7 d burn-in,
  while `RegimeCompound` starts at t = 0 (`spotlab-core/src/env/regime.rs:158`), so under the
  `start = "shock"` sensitivity both shocks and shock-triggered outages start at t = 0 (no
  negative-time shocks; B.4 calibration measures over `[7 d, 67 d)` so both processes burn in).
- Copies are namespaced `@region:<R>@az:<az_id>`: generator bases, shock ids and mark keys (A.3).
  No id is shared between copies.
- **Single-AZ reuse (`region_coupling_reuse_az`).** Optional config map
  `[environment] region_coupling_reuse_az = { "<region>" = "<az>" }` (allowed only when
  `region_coupling = "independent_az"`, validated that `<az>` belongs to `<region>`). Any AZ listed
  as `region_coupling_reuse_az[R]` uses R's **original** regional stream (`@region:<R>`) instead
  of a copy; all other AZs of R use copies (`@region:<R>@az:<az_id>`). In rep r, the planner sets
  `region_coupling_reuse_az = { <primary_region> = rotate[r mod 3] }`.
- **Equivalence scope across the two `single` arms (replacing whole-run byte-identity).** Because
  `single` carries the multi-AZ `pool_universe` (§7) and `Driver::run` / `pool_event`
  (`spotlab/src/driver/mod.rs:1091–1155, 1795–1831`) processes every universe pool's events into
  `summary.event_stream`, `summary.availability`, `summary.per_region`,
  `summary.regional_outage_digest`, and `instance_events.jsonl` (and `manifest.json` records
  `region_coupling` / `env_id`), whole-run byte-identity is **not** claimed. Instead, with the same
  workload seed and `region_coupling_reuse_az`, the control asserts:
  1. **Active-AZ stream byte-identity:** the active AZ's pool-event stream and regional-outage
     episodes are byte-identical between the `regional` and `independent_az` `single` arms.
  2. **Serving and billing equivalence:** active-AZ `provider_losses`, `refusals`, `n_slo`,
     `n_counted`, and `committed_tokens` match identically, and `bill.total` matches within `1e-9`
     relative tolerance (accounting for any floating-point ULP drift from unused-AZ ticks in
     `obs_tick` / `Flows::advance`). The 4-arm paired influence (§9.2) still includes both `single`
     terms verbatim, so `single` variance cancels without assuming algebraic drop-out.
- **Validation** (refstats, per AZ, between arms): the kill-count law per tick and per hour,
  refusal-spell lengths, kill/refusal overlap, lagged follow-on (next tick, ±5 min); and
  cross-AZ lift ≈ 1 in the control.

### 9.2 Primary contrast (frozen)

- **Panel (S0):** 4 shapes × 3 sizes (§9.4), aggregated, BF16, h = 10, 1× load, central
  environment, `same_zone`, held-out reps.
- **Rep alignment:** rep r uses `rep_seed(seed_base, r) = key_hash(seed_base, ["rep", r])`
  (`tools/planner/ids.py:79–81`) for the workload and environment in all four arms (single and
  spread3 × coupled and control), rotation AZ (`r mod 3`), and `region_coupling_reuse_az` (§9.1).
- **Cost:** C = Σ_r costed-window `bill.total` / Σ_r in-window `ts_fleet.committed_tokens`.
- **Estimand (cost):** Δ = mean_c [log(C_single/C_spread3)_coupled − log(C_single/C_spread3)_control].
  **Positive means spreading lowers cost more under dependence.**
- **Estimand (attainment):**
  Δ_Q = 100 · mean_c [(Q_spread3 − Q_single)_coupled − (Q_spread3 − Q_single)_control],
  in percentage points, where Q_ca = (Σ_r n_slo,car) / (Σ_r n_counted,car) for SLO **`interactive`**
  (arch.md §7.1, `analysis/stats.py:229–244`). **Positive means spreading improves attainment more
  under dependence** (aligned with right-tailed H0_Q).
- **Inference:**
  - Cost: per-rep ratio-of-sums influence φ_car = n·(cost_car/Σcost_ca − tok_car/Σtok_ca) with arm
    signs s_single,coupled = +1, s_spread3,coupled = −1, s_single,control = −1,
    s_spread3,control = +1; per rep, ψ_r = mean_c Σ_a s_a·φ_car.
  - Attainment: per-rep ratio-of-sums influence
    φ^Q_car = 100·(n_slo,car − Q_ca·n_counted,car) / mean_r(n_counted,car) (`paired_diff_ci`,
    `analysis/stats.py:229–244`) with arm signs s^Q_spread3,coupled = +1, s^Q_single,coupled = −1,
    s^Q_spread3,control = −1, s^Q_single,control = +1; per rep, ψ^Q_r = mean_c Σ_a s^Q_a·φ^Q_car.
  - For each endpoint, SE = sd(ψ)/√n; one-sided t with n − 1 df. This generalizes
    `contrast_log_ratio_ci` (`analysis/stats.py:193–221`) and `paired_diff_ci` (`:229–244`).
- **Nulls:** H0_cost: Δ ≤ log 1.05; H0_Q: Δ_Q ≤ 2 pp. Holm over the two one-sided p-values at
  family level 0.10 (first cutoff 0.05). The claim rule is O16. 90% intervals are descriptive.
  The margins are practical thresholds (a 5% change in the ratio of placement benefits; a 2 pp
  attainment interaction), not power-derived.
- **Zero output / zero cost:** candidates never leave the panel. If any arm of any candidate has
  Σ tok = 0 or Σ cost = 0 (all spot instances refunded, which yields −∞ in `analysis/stats.py:208`),
  the cost endpoint is marked `undefined` (reported, not rejected) and assigned **p_cost = 1.0**
  inside the 2-endpoint Holm procedure (preserving Δ_Q's first cutoff at 0.05 without
  outcome-conditional α inflation). Symmetrically, if any arm of any candidate has Σ n_counted = 0,
  Δ_Q is `undefined` with p_Q = 1.0 inside Holm. Missing runs make the contrast `incomplete`.
- **Power and the frozen count.**
  - A **variance pilot** on a disjoint `seed_base` (`seed_base = 900`, reps `r = 0..5`, 6 reps so
    AZ rotation `r mod 3` covers all three AZs twice, the four primary arms) estimates sd(ψ) for
    both endpoints. Its runs never enter held-out inference (which uses a separate `seed_base`).
  - The held-out count n is then frozen, **before any held-out run executes**, as
    n = max(n_cost, n_Q), the smallest n ∈ {12, 16, 20, 24} giving ≥ 80% noncentral-t power at
    α = 0.05 for true effects of 10% (cost) and 4 pp (Q).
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

Packages are partitioned by whether they touch files rewritten on branch `converge`
(`docs/design/convergence.md`, `0af7def`, WP0–WP7):

**Pre-convergence (disjoint from `converge`; can land in parallel with convergence).**

| WP | Scope | Convergence overlap | Depends | Size |
|---|---|---|---|---|
| MZ0 | Pin transfer terms, latency, EFA, offerings, AZ IDs (`providers/aws.toml`, docs) | None | — | S |
| C1 | run.v3 keys, validation, R, inventories, normalization, promotion, `matched_fleet_key`, `calib_key`, A.0 fixture, `ids_v3.json` vectors; load verified `process.fit` in `identity.rs` (`:446–453`) & `run_config.py`; pure placement-resolver helper (`build/placement.rs`) | Minor rebase only on `config.rs` (`LaunchOrigin`/`InstanceView` moved to L2 because WP0 rewrites `spotlab-core/src/types.rs`) | design approved | M |
| C4 | Env core + **D-9** (`spotlab-core/src/env/*`, `driver/build/env.rs`, `tools/env/*`): B1 markets, `per_region`, coupling copies & `region_coupling_reuse_az` (A.3); B2 schedule and thinning; B3 mixture and reader contract; Python parity | None | C1 | L |
| C5 | refstats `--collector`, four observers, kills output, cache key (`bin/spotlab-refstats.rs`, `bin/refstats/*`, `driver/build/env.rs:11–34`, `run_config.py`) | None (uses C1's pure placement-resolver helper) | C1; validation needs C4 | M |
| C6 | Fits: `fit_regime.py --wipe` (B.1), `fit_regional.py` (B.2), `calibrate-env` (B.4) | None | C4, C5 | M |
| VAL | B.3 diagnostics, coupling validation, S0 feasibility gate, B3 collector rule (environment-only) | None | C5, C6 | S–M |

**Post-convergence (touches files rewritten by `converge` WP0–WP7; lands after convergence).**

| WP | Scope | Convergence WP overwritten | Depends | Size |
|---|---|---|---|---|
| C2 | Wire pure fleet resolver (D-1) into `build/fleet.rs`, `build/mod.rs:647–667`, and pricing | **WP4** (`driver-runtime`: `build/{fleet,mod}.rs`) | C1, convergence | S–M |
| C3 | IL `src/kv_cache/graph.rs` + `flows.rs`: node zone labels, directed AZ/store edges, `resolve_path` (E-1, A.2), isolated tests | **WP3** (`kv-transport`: `src/kv_cache/graph.rs`) | C1, convergence | M |
| L1 | Physical reservation zone (D-5: `Engine::reserve_node`, `driver/runtime.rs`) | **WP2, WP3, WP4** | C2, convergence | S–M |
| L2 | `LaunchOrigin`/`InstanceView` (`spotlab-core/src/types.rs`), `resolve_zone`, OPF standby rules, PP pinning, `pp_spotserve` refusal (D-2–D-4) on `reconfigure(Plan)` + `ControllerView` | **WP0, WP4, WP5, WP6** | L1 | M |
| L3 | P/D eligibility, race, wakeup (E-2: `engine.rs`, `engine/pd.rs`) | **WP2, WP3** | L1 | M |
| L4 | Transfer submission and charges via `resolve_path`, `migration_scope` (D-6, D-7: `build/network.rs`, `runtime.rs`, `record.rs`, `policy/migrate.rs`) | **WP3, WP4, WP6, WP7** | C3, L1 | M |
| L5 | Outputs (D-8: `outputs.v3` additions in `observe.rs`, `outputs.rs`, `record.rs`), validators, readers | **WP7** (`outputs-analysis`) | L2–L4 | S–M |
| PL | Planner axis, rotation, matched key, remap, equivalence-gated sizing, rebill | Downstream of L5 | C1, L5 | M |
| EXP | S0 spec, pilot, frozen n, estimators, figures | Downstream of PL, VAL | PL, VAL | M |

**Gates:**
- rev. 4 sign-off;
- byte-identity on every merge;
- the integration gate (§6);
- semantic-merge review after the pre-convergence and post-convergence groups;
- VAL before EXP;
- owner authorization of S0.

## 11. Risks

- **Collector semantics** (net counts, relaunches) bias wipes and occupancies in unsigned directions.
- **B2 at h = 10** may be infeasible as held (the rev. 1 proxy needed h = 641). The gate decides,
  with the additive fallback (also triggered by B.4 validation failure).
- **w_T may be unidentified**; the scenario value is labelled.
- **Power:** the pilot may show n = 24 is insufficient; the primary is then labelled underpowered.
- **Convergence rebase risk:** `converge` (`0af7def`) rewrites `graph.rs`, `build/{fleet,mod}.rs`,
  `driver/*`, `policy/*`, and `outputs.v3`; sequencing C2, C3, and L1–L5 after convergence avoids
  merge conflicts while MZ0, C1, C4–C6, and VAL proceed immediately.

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
# On independent_az control runs, the planner also sets:
# region_coupling_reuse_az = { "us-east-1" = "us-east-1a" }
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
- `region_coupling_reuse_az` is allowed only when `region_coupling = "independent_az"`; each key
  must appear in `regions` values and each value must map to that region in `regions`.
- `launch ≠ same_zone` with P/D is refused. Spread-k with fewer than k units is refused.
  Multi-zone `pp_spotserve` is refused. Validation runs before normalization (§5).
- Every reachable cross-region path needs a price.
- R gains:
  - `environment.{az_map, regions, region_coupling, region_coupling_reuse_az, regime_chain,
    rho (frac form), rho_region, shape.sev_wipe, regional_outage{params, calib, scale, start},
    resolved_markets{h_M, h_R by region, rho by pool}}`;
  - `candidate.placement`;
  - `network.inter_zone`.
- `env_id` takes the environment and network parts; `candidate_id` takes the physical placement.
- The refstats cache key **extends** the existing key (`fleet`, `provider`, `zone`, `seed_base`,
  `rep`, `horizon_s`, `replace_delay_s`, optional `detect_s` in
  `tools/planner/plan/run_config.py:135–145`) with `R_env`, `pool_universe`, resolved placement,
  and observer protocol (leaving keys of runs without multizone fields unchanged).

### A.2 Path contract

- **Endpoints:** `Instance { id, zone }`, `Store { region }`. **Services:** `Ec2Ec2`, `StoreEc2`.
- **Routes:**
  - same zone: NIC → core → NIC;
  - cross-AZ: IP forced, NIC → AZ(a→b) → NIC;
  - store: per-client cap → store(R)→region(R′) edge (aggregate per direction, default inf) when
    R ≠ R′ → NIC.
- **Per-flow cap** = min(single-flow limit × streams, per-client cap, directed link cap).
- **Latency:** once per flow at setup; twice for `two_phase` migration.
- **Charges (unchanged from main, `spotlab/src/driver/record.rs:273–290`):**
  - `wl:` stamped at submission (`f.start`), charging `f.bytes` on completion (`!cancelled &&
    end.is_some()`), `f.moved.unwrap_or(0)` on cancellation (`cancelled`), and uncharged if still
    in flight at `sim_end` (`!cancelled && end.is_none()`);
  - `rec:` stamped at delivery (`bytes`) or abort (`bytes moved`).
  - Price: `out` to the source zone or region, `in` to the destination zone.
  - The window rule is §2.4: no proration.
- **Reconciliation** (per class and overall, matching `spotlab/src/driver/outputs.rs:583, 908–968`):
  - **Costed window (`charge_t ∈ [t_warm, t_end)`):** Σ in-window flow `usd` = `bill.transfer` =
    Σ in-window `ts_fleet.transfer_usd`.
  - **Full run (`charge_t < t_end`):** Σ flow `usd` (excluding in-flight unfinished `wl:`) =
    Σ `ts_fleet.transfer_usd`.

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
- `env.regional_calib.v1`: `{schema, calib_key, protocol{seeds_cal, seeds_val,
  measurement_window_d, tol_cal, tol_val, fwer_alpha}, per_pool{<pool>: {s, target_cal,
  achieved_cal, target_val, achieved_val, diff_val, ci_bonf}}, infeasible[], failed_val[],
  mode: held | additive}`.

### A.5 Tests

| Area | Test |
|---|---|
| Identity | Promotion list; validation before normalization; `InputRef` verified before dropping `scale = 0`; normal forms; `calib_key` invariant to `region_coupling` / `region_coupling_reuse_az`; matched key stable across rotations; remap by placement; refstats key extends existing; A.0 parses; Rust/Python parity |
| Assignment | Counts; markets; integral P/D groups with PP members; rotation |
| Launch | Origin through notice/kill/retry/OPF fallback/rebalance; standby eligibility; unique probe list; attempts for tried pools only; `At(t)`; all-refused contract; `pp_spotserve` refusal |
| P/D | Eligible-zone entry (property); local decoder; race; all-ineligible wakeup; detection delay |
| Paths | Routes, caps, latency, directed store edge; charge clocks (incl. cancelled `wl:` charging `f.moved` and unfinished in-flight `wl:` uncharged); window boundary; in-window and full-run reconciliation |
| B1 | h_p per grid point; cluster sizes and timing (invariant); realized live hazard (collector); `shared` refused |
| B2 | Monotone occupancy in s_p on fixed seeds; bisection convergence (`≤ 0.001`); paired validation on disjoint seeds (Bonferroni CI); infeasible and validation-failure additive fallback; schedule independent of probes; digest |
| B3 | Reader matrix; precedence; [0, 1] validation; mixture-law vectors (Python = Rust); h preserved; w = 0 same-base identity |
| Coupling | Single arm active-AZ event/outage stream byte-identical and serving/billing metrics equivalent across arms (§9.1); per-AZ joint law (§9.1); cross-AZ lift ≈ 1 |
| FF equivalence | Every reused preset per shape |
| Integration | §6 gate |

## Appendix B. Fitting, calibration, diagnostics

### B.1 B3 wipe

- **Data:** AWS2 (us-east-2b, us-west-2a, us-west-2c; N = 16; 300 s), net drops (R2).
- **Emission:** `model.py` compound with ψ_r(0) = 1, ψ_r(k) = (1 − w_r)·E_Beta[(1 − f)^k] for
  k ≥ 1; labelled an approximation (net drops, within-bin switching). **$w_C = 0$ is fixed**;
  only the turbulent-regime wipe weight $w_T$ is swept.
- **Profile:** base non-wipe shape `(q_CT, q_TC, sev_c, sev_t)` anchored to the AWS2 `w = 0`
  excised MLE fit (per AZ for per-AZ fits, pooled for `fit_aws2_pooled.json`; `data/env/fit_pooled.json`
  from AWS1 checked as a sensitivity); frozen grid $w_T \in \{0, 0.05, 0.1, 0.2, 0.3, 0.5\}$;
  excised and elapsed clocks; per AZ and pooled. An LRT only with a parametric bootstrap.
- **Collector decision rule** (frozen):
  1. At each grid $w_T$, hold each AWS2 AZ's hazard $h_z$ at its collector-calibrated realized
     live-exposure loss rate (the rate solver adjusts $\lambda_r$ via $\bar{m}_r = w_r + (1-w_r)m_r$
     so total loss rate stays fixed across $w_T$), and run the AWS2 collector observer (200 seeds,
     trace lengths).
  2. Distance $D(w_T) = \Sigma$ over {all-16 fraction, next-tick follow-on, multi-loss fraction} of
     $((\text{sim median} - \text{trace}) / \sqrt{\text{trace SE}^2 + \text{sim SE}^2})^2$,
     pooled over the three AZs, where **`sim SE`** is the bootstrap SE of the 200-seed simulated
     median (1,000 seed resamples, not per-seed SD) and **`trace SE`** is the 1-day block
     bootstrap SE of the trace statistic (1,000 resamples; 3-day block bootstrap is reported as a
     sensitivity in B.3).
  3. Choose $\arg\min D$. If every grid point is within $D_{\min} + 2$, $w_T$ is **unidentified**
     (O6 fallback: $w_T = 0.2$, labelled "scenario").
  4. The collector choice overrides the likelihood winner.

### B.2 B2 regional fit (simulated method of moments)

- **Data:** AWS3 `us-east-1` (4 AZs), `us-east-2` (2 AZs), and **`us-west-2` (3 AZs:
  `us-west-2{a,b,c}`)**, 195 s. `env.regional.v1` stores one fitted set per AWS3 region plus a
  `pooled` fallback set for regions outside AWS3; `region_map` maps each S0 region (`us-east-1`,
  `us-east-2`, `us-west-2`) to its own fitted set (caveat recorded for `us-west-2`'s small AWS3
  per-AZ marginals: 3.9% all-empty vs 0.12% independent).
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
| Joint fraction, joint spells, per-AZ fraction (us-east-1, us-east-2, us-west-2) | AWS3 probe | calibration (B2) |
| All-16, next-tick, multi-loss | AWS2 collector | calibration (B3 rule) |
| AWS2 us-west-2 both-empty 0.334 | AWS2 collector | prediction (AWS2 reuse by B3 and AWS3 us-west-2 fit declared) |
| Obtainability series r; joint spell tails | AWS3 probe | prediction |
| Cross-region lift per pair (us-east-1 ↔ us-east-2 shown) | AWS3 probe | prediction |
| All-9 fraction 0.79% | AWS3 probe | prediction; frac_g sensitivity |

- **Frozen:** all same-region pairs; cross-region pairs individually; ±1 tick tolerance;
  env-spothedge §4 denominators.
- **Uncertainty:** day-block bootstrap with blocks of 1 and 3 days, shown beside the simulated
  5–95% intervals.

### B.4 B2 occupancy calibration

- **Inputs:** a config with `calib = "none"`, its `calib_key` (computed from `R_env` with
  `regional_outage.calib`, `region_coupling`, and `region_coupling_reuse_az` stripped, §5), and
  the refusal-union observer evaluated over the pinned 60-day measurement interval **`[7 d, 67 d)`**
  (7-day forward warmup on `[0, 7 d)` so both `Windowed` — driven by `RegimeCompound` starting at
  `t = 0`, `spotlab-core/src/env/regime.rs:158` — and `RegionalOutage` reach stationarity).
- **Target estimation & bisection** on $s_p \in [0, 1]$ (calibration seeds **`1001–1200`**):
  - Estimate target $\hat{u}_{\text{cal},p}$ on seeds `1001–1200` over `[7 d, 67 d)` with B2 off
    (`regional_outage.scale = 0`).
  - Bisect $s_p \in [0, 1]$ on the same seeds `1001–1200` over `[7 d, 67 d)`; stop when
    $|\widehat{\text{occ}}_{\text{cal},p}(s_p) - \hat{u}_{\text{cal},p}| \le 0.001$ or bracket
    width $< 10^{-3}$.
- **Infeasible:** $\widehat{\text{occ}}_{\text{cal},p}(0) > \hat{u}_{\text{cal},p}$, or a pool
  without windows whose target ≠ its outage occupancy.
- **Validation** on disjoint seeds **`2001–2100`** (same `[7 d, 67 d)` window):
  - Run both B2-on (at calibrated $s_p$) and B2-off on the same validation seeds `2001–2100`,
    forming the per-seed paired difference $d_{p,i} = \text{occ}_{\text{val},p,i}(s_p) - u_{\text{val},p,i}$.
  - Pool $p$ passes iff $|\bar{d}_p| \le 0.010$ **and** the Bonferroni-adjusted paired
    $(1 - 0.05/|P|)$ t-interval (99 df; $|P|$ = number of calibrated pools in the cell) overlaps
    $[-0.005, 0.005]$. This bounds the familywise false-failure rate at $\le 5\%$ on the
    $\pm 0.005$ tolerance boundary (and $< 1\%$ under exact calibration) while catching genuine
    calibration bias.
- **Fallback on failure (S0 feasibility gate & all cells):** if every pool is feasible and passes
  validation, the artifact records `mode = "held"` with the calibrated $s_p$. If any pool is
  infeasible **or fails validation**, record the offending pools in `infeasible[]` / `failed_val[]`
  and fall back to **`mode = "additive"`** ($s_p = 1$, realized refusal occupancy reported and
  labelled "regional outages add refusal occupancy", §3.2).
- One artifact per `calib_key`; both M2 arms (`regional` and `independent_az`) read it.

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
