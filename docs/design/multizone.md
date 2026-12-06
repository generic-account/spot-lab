# Multi-zone placement and regional eviction coupling (design, rev. 1)

Status: **draft rev. 1, for adversarial review.** Spec only; no code changes.
Builds on: `docs/design/env-spothedge.md` (evidence, recommendations P1–P3, P6),
`docs/design/availability.md` (launch windows), `docs/design/pricing-providers.md` (transfer,
per-pool prices, ids §4.0), `docs/design/frontier.md` (headline view), arch.md §5.2, §5.3, §8.4,
§8.6, §10, §12.2–12.4, §12.6, §13.

## 0. Goals, scope, decisions

**Question.** How much does spreading whole replicas across zones, or across regions, reduce the
cost of correlated evictions? Today every run sits in one zone (arch §13: "One zone").

**Goals.**
1. **(A) Multi-zone placement:** fleets spread whole replicas over a declared zone set, possibly
   in several regions. The router spans zones. Cross-zone bytes go over a modelled inter-zone
   network and are priced with the provider's transfer terms. Replacement launch policy becomes a
   compared option.
2. **(B) Three owner-approved environment changes** (env-spothedge.md §6): B1 region-level ρ
   (P1); B2 region-coupled availability outages (P2); B3 a whole-pool-wipe severity component
   refit on SpotHedge AWS2 (P3).
3. **(C) A pre-registered experiment** with the frontier view as the headline.

**Non-goals (binding, AGENTS.md).**
- No replica is split across zones. A PP replica's members, and a P/D group, live in one zone.
- No mixed hardware within a role, no per-layer sharding.
- **Change 4 (slow regime / age-dependent hazard, env-spothedge P4) is excluded.** It was not
  approved. Results keep the flat-after-30-min hazard and say so (§9.4).
- No smarter-than-static placement search. No outcome-based reductions.
- "Correlated shocks are what hurt" stays a hypothesis; C tests it (§9).

### 0.1 Decisions for the owner (recommended default first)

| # | Question | Recommended default | Alternative / sensitivity |
|---|---|---|---|
| O1 | Spot prices across zones in the headline | **Equal across zones** (isolates the correlation effect) | Per-zone `pool_constant` where `prices.spot.v1` covers the zone; shared value otherwise (secondary panel) |
| O2 | Hazard across zones | **Equal h_p** | SkyNomad bracket: h_p spread geometrically over 20× across the chosen zones, same mean |
| O3 | What starts a regional outage (B2) | **Independent Poisson episodes per region** | Shock-triggered: a regional shock opens an episode with probability q |
| O4 | Per-zone marginal unavailability when B2 is on | **Held fixed**: the per-pool window trigger is scaled down so each zone's empty fraction matches the current fit | Additive (marginals rise; labelled) |
| O5 | AWS3 tick length | **195 s** (SkyPilot's stated tick; the data are byte-identical) | 300 s (the artifact's tick) |
| O6 | Wipe component (B3) | **Turbulent regime only** (w_C = 0), w_T fitted on AWS2 pooled; sweep w ∈ {0, 0.2, fitted, 0.5} | Per-zone AWS2 fits as sweep points |
| O7 | Replacement launch policy for P/D candidates | **`same_zone` only in v1** (keeps P/D groups whole) | `any_zone` for P/D moves the whole group; deferred |
| O8 | Cross-zone KV migration | **Allowed, same-zone destinations first**, priced and over the inter-zone link | `deny` sensitivity |
| O9 | Weight source in multi-region placements | **One store per region** (pre-staged copy; storage cost excluded, labelled) | `home_region`: cross-region fetch, priced and capped |
| O10 | Inter-zone network capacity | **No aggregate cap**, per-flow caps and first-byte latency only | Finite zone-pair capacity sweep |
| O11 | Client-to-replica latency | **Not modelled** (one global front end; labelled) | A constant per-region ingress RTT added to TTFT (later) |
| O12 | Sizing | **Size once, at single-zone**; reuse N_min for every placement; spread-k needs N ≥ k units | Size per placement |
| O13 | ρ grid when both levels are on | **frac_global + frac_region ≤ 1**; the stress point is frac_region = 1 − frac_global | Drop infeasible cells |
| O14 | Which zones a "spread-k" uses | **The first k declared zones** of the region (static list in the spec) | Random static draw, fixed per spec |

Each default is written into the spec, so changing one is a spec edit, not a code change.

## 1. Evidence (labels from env-spothedge.md: strong / moderate / weak)

| Claim used here | Source | Strength |
|---|---|---|
| Same-zone follow-on 0.84–0.97 per loss tick (N = 16) | SpotHedge AWS2, reproduced (env-spothedge §3, §4.1) | strong |
| Same-region kill co-occurrence lift ≈ 3× (0.55–13); cross-region ≈ 1 (0.8–1.15); us-east-1 ↔ us-east-2 1.8–2.9 | AWS2/AWS3 (§4.2) | strong (direction), moderate (magnitude) |
| ρ_region ≈ 0.5·ρ_max reproduces lift; no ρ reproduces series r or joint-empty | Model on the same footing (§5.2) | moderate |
| All zones of a region empty 2–3× independence (AWS2 us-west-2 0.334 vs 0.17; AWS3 us-east-1 0.287 vs 0.10; us-east-2 0.194 vs 0.077); us-west-2 33× on tiny marginals | §4.3 | strong |
| 9 zones in 3 regions all unobtainable 0.8% | AWS3; matches the paper's 99.2% | strong |
| 12–48% of AWS2 loss ticks take all 16 nodes; model gives ≤ 13% | §4.1, §5.1 | moderate (one trace; collector may relaunch) |
| Zone median gang lifetimes from < 1 h to > 20 h; "simultaneous cross-region preemptions rare" | SkyNomad (GCP H100, paper only, no data) | moderate (direction), weak (magnitude) |
| AWS cross-AZ transfer $0.01/GB each way ($0.02 per one-way byte) | Price List API (pricing-providers S5) | strong |
| AWS inter-region transfer, US regions | Public pricing page, typically $0.02/GB out of the source region | **unverified until pinned** (WP MZ0) |
| Inter-AZ latency "single-digit ms"; inter-region tens of ms | AWS documentation (to pin in MZ0) | moderate |
| Azure inter-AZ free; NA inter-region $0.02/GB. GCP inter-zone $0.01/GiB | pricing-providers B2/B1 | moderate / unverified |

Every trace is a 2022–24 V100 (AWS) or A100 (GCP) history. Results are labelled "environment
calibrated to 2022–24 V100 traces", never "H100 behaviour".

## 2. Placement model (A)

### 2.1 Units and assignment

- **Unit of placement.** The smallest thing that must sit in one zone:
  - aggregated role: one instance (with its `replicas_per_instance` replicas);
  - PP replica: all its member instances;
  - P/D candidate: one **P/D group**, the integer group of the candidate's `pd_ratio` (e.g. 1P:2D).
    The driver has no pairing today (`pd_ratio` is a label; the decode router picks any decoder),
    so a "group" is a placement unit only: each zone receives prefill and decode instances in the
    ratio, and the zone filter (E-3) keeps hand-offs inside the zone.
- **Static assignment.** With N units and an ordered zone list z_0..z_{k−1}, units go round-robin
  in declared order. Zone z_i gets ⌊N/k⌋ + [i < N mod k].
- **Markets.** On-demand units are placed first, round-robin from z_0. Spot units continue the
  round-robin where on-demand stopped. Standby units continue after spot. The rule is pure and
  pre-declared, so `market_mix` counts and placement never interact with run outcomes.
- **Per-zone targets.** The assignment fixes a target count per (role, zone, slot kind). Targets
  drive replacement (§2.4) and the "degraded" outputs (§2.6).
- **Single zone is a special case.** A placement with one zone and `launch = "same_zone"`
  normalizes to *absent* in R (§5.3), so it is byte-identical to today.

### 2.2 Router and traffic

- **Router spans zones.** Each role's IL router already sees every worker of the role. Nothing
  changes for aggregated roles: `kv_aware` routing, prefix caching and admission work across zones.
- **Client ingress** is one global front end with no network delay (O11). Cross-region RTT
  (tens of ms) is small against our TTFT SLOs, but it is not zero: labelled.
- **P/D hand-offs never cross zones.** The decode router filters candidates to the prefill
  worker's zone (engine change E-3, §6). With per-zone P/D groups, every hand-off has a
  same-zone decoder.
- **Cross-zone traffic classes:**

| Class | Crosses zones when | Default |
|---|---|---|
| P/D hand-off | never | — |
| Decode migration (`rec:`) | destination in another zone | same-zone first; cross-zone allowed (O8) |
| Weight load (`wl:`) | only with `weight_source = "home_region"` in another region | per-region store (O9) |
| Peer copies (future peer loading) | source in another zone | same-zone first, when the feature lands |
| PP activations | never (members share a zone) | — |

### 2.3 Inter-zone network

- **Topology.** The non-blocking core (arch §8.6) gains one **zone-pair link** per unordered pair
  of zones that both host instances. A flow between instances in zones a ≠ b crosses source
  NIC egress → link(a, b) → destination NIC ingress. Same-zone flows are unchanged.
- **Parameters** (`[network.inter_zone]`):
  - `same_region = { latency_ms = 1.0, gbps = "inf" }`;
  - `cross_region = { latency_ms = 30.0, gbps = "inf", per_flow_gbps = 5.0 }`.
  - Latency is first-byte latency added to the flow's setup. `gbps` is the link's aggregate cap
    (O10). Per-flow caps (single-flow limit × streams) still apply on every path.
- **Sharing** uses the run's `[network] sharing` mode on the link like any other edge.
- **Evidence.** Latencies are documentation-level (moderate). Aggregate inter-AZ capacity is
  unpublished: "inf" is labelled optimistic, with a finite sweep {100, 400} Gbps.

### 2.4 Replacement launch policy

A driver-level option, compared across arms. Policies do not change: they still call
`Ctx::launch(role, type, market, …)`. The driver picks the zone.

| `launch` | Zone choice at a replacement launch |
|---|---|
| `same_zone` (default) | The zone with the largest deficit (target − live − pending) for the role; ties in declared order. If its pool refuses (availability window or regional outage), the launch is `Unavailable` and the policy re-probes as today |
| `preferred_fallback` | As `same_zone`; if refused, the next zone in declared order that accepts |
| `any_zone` | Among accepting zones, the one with the fewest live + pending units of the role; ties by largest deficit, then declared order |

- **Deficit rule.** Without a victim reference in `LaunchRequest`, "same zone" is defined by
  deficits. After a kill, the victim's zone is the only zone with a deficit. This is exact for
  one loss and well-defined for several.
- **Policy override.** `LaunchRequest` gains `zone: Option<String>` (serde default `None`). Only
  a future rebalance-to-home policy sets it. No current policy changes.
- **Refusal accounting.** Probing several zones calls `can_launch` once per zone tried. Attempt
  counters are per (pool, key_ns, slot), so this is deterministic and CRN-keyed. The
  `launch_unavailable` row gains `details.zones_tried` only when a placement is present.
- **OPF.** Spot is tried in the zones the policy allows, then on-demand in the first tried zone.
  On-demand availability stays as configured (availability.md §3.5).
- **Targets after fallback.** A replacement in another zone counts toward that zone's live
  count; the home zone stays in deficit. With `any_zone`, the fleet can drift and concentrate.
  Outputs report the drift (§2.6). No automatic rebalance back in v1.
- **P/D** candidates accept `same_zone` only (O7). PP replicas follow the PP recovery option
  in force (pp.md), always within the replica's zone.

### 2.5 Prices and transfer billing

- **Instance prices** come from `Pricing` keyed by `PoolKey` (pricing-providers §A1.3 already
  plans this change). Headline: equal prices across zones (O1). Secondary: `pool_constant`
  per zone from pinned history, falling back to a shared value where the zone has no evidence
  (`price_source = "shared_fallback"` in the manifest per pool).
- **Transfer.** Each flow records its path class from its endpoints' zones and regions:
  `SameZone`, `CrossZone`, new `CrossRegion`, `Egress`. Today `record.rs:274` hard-codes
  `SameZone`.
  - AWS cross-AZ: $0.01/GB out + $0.01/GB in (`TransferPricing::cost_usd` already does this).
  - Cross-region: `inter_region_per_gb` (pricing-providers §A5), charged once, out of the source.
    Value pinned in MZ0.
- **Reconciliation** is unchanged in form: transfer lands in `ts_fleet.transfer_usd` and in
  `bill.total`.

### 2.6 Outputs (additive; present only with a placement)

| Where | Addition |
|---|---|
| `instances.jsonl` | `zone` already exists; add `region` |
| `summary.per_zone` | Per zone: `region`, per role `{target, instance_s, ready_replica_s, zero_capacity_s, below_target_s, provider_losses, refusals, launches_out_of_zone}`; `transfer_out_bytes` and `transfer_usd` by path class |
| `summary.per_region` | Per region: `zero_capacity_s` per role (no ready replica of the role in any zone of the region), `outage_s` (B2 episodes ∩ window) |
| `summary.placement` | `zero_capacity_s` per role for the whole fleet; `drift` = time-weighted L1 distance of live units from per-zone targets |
| `ts_zone.parquet` (`ts_zone.v1`, `standard` and up) | One row per (interval, role, zone): live, ready, pending, target units |
| flows | `path_class` on `rec:`, `wl:`, `handoff` rows |

All sections use the costed window [t_warm, t_end) with a `_run` twin, as `summary.availability`
does. `zero_capacity_s` counts time with zero **ready** replicas of the role.

## 3. Environment changes (B)

All three are exogenous (arch §5.2): they never read simulator state, so CRN pairing holds.
**Regions** are declared by the scenario, not parsed from zone names:
`[environment] regions = { "us-east-1a" = "us-east-1", … }`. Every zone in the pool universe
must be mapped once the table is present.

### 3.1 B1: region-level ρ

**Model.** A region market per region R, alongside the global market:

h_p = h_idio,p + ρ_g,p · h_M + ρ_r,p · h_R(p),

with h_R the region market's hazard (default: the largest h_p in the region). Each region market
has its own regime chain (or uses the shared chain when `regime_chain = "shared"`), arrivals and
one shared uniform V per shock. Pool p receives a regional shock iff V < ρ_r,p. h_p is held fixed
by solving for λ_idio,p, as today.

**Keys.** `B_R = key_hash(rep_seed, ["envgen", "@region:<R>"])` with streams `regime`, `arrival`,
`v`, and `shock_sev`. Shock ids are `key_hash(rep_seed, ["ev", "@region:<R>", U(j)])`. `@` names
cannot collide with a `PoolKey`. The global market keeps its seeds, so with ρ_region = 0 no
regional generator exists and the stream is byte-identical. Register the keys in schemas §0.5
with test vectors.

**Configuration.** ρ is given as a fraction of its maximum, as in the analysis:

```toml
[environment]
rho = { frac_of_max = 0.0 }          # global; today's Value/Max/PerPool forms stay valid
rho_region = { frac_of_max = 0.5 }   # new; absent = no region markets
```

- ρ_max,p for each level is min(1, h_p / h_level). Validation: ρ_g·h_M + ρ_r·h_R ≤ h_p.
  With frac_g + frac_r ≤ 1 and h_R ≤ h_M this always holds (O13).
- **Sweep ranges (env-spothedge P1):** frac_region ∈ {0, 0.25, **0.5**, 1 − frac_g};
  frac_global ∈ {**0**, 0.1, 0.25}. Bold marks central.
- Manifest `components.environment.markets` lists each region's h_R, κ, regime mode and the
  resolved ρ per pool.

### 3.2 B2: region-coupled availability outages

**Model.** Per region R, an exogenous alternating process of *regional outages*. During an
episode no spot pool in the region accepts launches (`UnavailReason::RegionalOutage`). Running
instances are not killed by the outage itself. The current per-pool windows (availability.md)
stay alongside.

- **Start (O3, default):** Poisson with rate μ_R per day, independent of kills.
  Sensitivity `start = "shock"`: each regional shock (B1) opens an episode with probability q.
- **Duration:** empirical, sampled from AWS3 *joint* all-zones-unobtainable spells of the region
  (pooled over regions by default), at the 195 s tick (O5). `lognormal` alternative as for windows.
- **Overlap:** a start inside an open episode is suppressed (same `no_extend` logic).
- **Scale bracket:** `scale` ∈ {0 (off), 0.5, **1**, 2} multiplies durations, as for windows.
  "Off" is labelled **optimistic for same-region spreads** (env-spothedge P2).
- **Keys:** `["regional_outage", "@region:<R>", "arrival" | "dur", U(n)]`.

**Marginals held fixed (O4).** Without care, outages add to each zone's empty fraction, which
currently matches out-of-sample (env-spothedge §5.1). With u_z the zone's fitted empty fraction
and a_R the region's outage fraction, the per-pool window trigger is scaled by s_z solving
1 − (1 − a_R)(1 − b_z(s_z)) = u_z, where b_z is the pool-window fraction at scale s_z. The planner
computes s_z from the stationary formulas and writes it into the run config. No runtime fitting.

**Fit (`tools/env/fit_regional.py`, new).** For each region with ≥ 2 zones in AWS3 (and AWS2
us-west-2 as a hold-out):
1. Compute the joint all-empty fraction J_R and the zone marginals u_z.
2. Solve a_R from J_R = a_R + (1 − a_R)·Π_z b_z with (1 − a_R)(1 − b_z) = 1 − u_z (one root;
   AWS2 us-west-2 gives a ≈ 0.32 by hand).
3. Take regional durations from the joint spells; μ_R = a_R / ((1 − a_R)·E[D]).
4. Bootstrap (block resample of days) for CIs on a_R and μ_R.

**Targets (pre-declared).** Fit on AWS3 us-east-1 and us-east-2. Validate on the joint-empty /
independent ratio 2–3, same-region obtainability series r ≈ 0.4–0.6, and AWS2 us-west-2
both-empty ≈ 0.33 (out of sample).

AWS3 us-west-2 (33× on tiny marginals) is reported, not fitted.

**Input file `env.regional.v1`** (InputRef, kind `file`, hashed into `env_id`):

```json
{ "schema": "env.regional.v1",
  "source": { "dataset": "spothedge AWS3 (= skypilot 1-node aws-02-15-2023)", "tick_s": 195 },
  "defaults": { "start": "poisson", "duration": "empirical", "overlap": "no_extend" },
  "sets": { "pooled": { "rate_per_day": 0.0, "samples_s": [], "censored_s": [],
                        "a": 0.0, "a_ci95": [0, 0], "lognormal": { "mu": 0, "sigma": 0 } } },
  "region_map": [ { "match": "*", "set": "pooled" } ],
  "targets": { "us-east-1": { "joint_empty": 0.287, "independent": 0.100 } },
  "caveats": ["V100 2023", "probe obtainability read as launch availability", "tick ambiguity"] }
```

### 3.3 B3: whole-pool-wipe severity

**Model.** Per regime r, severity f ~ w_r·δ₁ + (1 − w_r)·Beta(m_r, c_r). With fraction victims,
f = 1 takes every exposed instance of the pool. With count victims, d = all exposed. The severity
mean becomes m̄_r = w_r + (1 − w_r)·m_r, and the rate solver uses m̄_r, so h stays fixed: fewer,
larger events.

- **Keys.** The wipe decision draws `["wipe", U(n)]` (and `["shock_wipe", U(j)]`) only when
  w_r > 0. The Beta draw keeps its key, so w = 0 is byte-identical.
- **Scope.** The wipe is per *pool* (type × zone × market). One role uses one type, so it is a
  zone wipe for that role. Cross-type coupling within a zone is not modelled (no evidence).
- **Config.** `[environment.process.overrides] sev_wipe = { C = 0.0, T = 0.2 }`, a new
  `ShapeOverrides` field. Fit files may carry `params.severity.wipe`.

**Fit (`tools/env/fit_regime.py --wipe`).**
- **Data:** AWS2 (N = 16, three zones, 300 s), read as R2 fraction counts with m_t = 0 bins
  excised, exactly as the current fits.
- **Likelihood:** the existing forward algorithm. The per-bin emission becomes
  w·1[d = m_t] + (1 − w)·BetaBin(d; m_t, a_r, b_r).
- **Free parameters:** (π_T, κ, τ_T, m_T, c_T, w_T), with w_C = 0 (O6); severity in C stays at
  its floor.
- **Outputs:** per zone and pooled. Profile-likelihood 95% CI on w_T. Likelihood-ratio test
  against w = 0 (boundary: χ̄² mixture).
- **Checks against AWS2:** fraction of loss ticks taking all N (0.12–0.48 observed); next-tick
  follow-on (0.03–0.14); follow-on (0.84–0.97). All via refstats (§3.4).
- **Caveat:** moderate evidence. A single trace, and the collector may tear down and relaunch.

### 3.4 Reference statistics (`spotlab-refstats`)

The Python oracle (`analysis/research/spothedge/model_sim.py`) is not CRN-identical with Rust.
The fitted Rust process becomes the reference (env-spothedge P6).

- **New mode** `spotlab-refstats --collector <run.toml> --tick-s 300 --n 16 --horizon-s H
  --seeds a..b --kill-times <kills.jsonl> --out <stats.json>`. It runs the environment alone over
  the run's pool universe, with a keep-alive collector of N per pool (relaunch at the kill or at
  window/outage end, live 150 s later), as the analysis did.
- **`kills.jsonl`** (`refstats.kills.v1`): one row per kill
  `{seed, t_s, pool, zone, region, event_id, shock_id?, region_shock_id?, wipe, n_killed}`, plus
  per-tick live counts per pool. Off by default.
- **`stats.json`** (`refstats.multizone.v1`), median and [5%, 95%] across seeds:
  - follow-on, next-tick-only, multi-loss fraction, all-N fraction (§4.1 definitions);
  - same-region and cross-region lift ±5 min against the circular-shift null;
  - series r and hourly loss r;
  - joint-empty fraction and its ratio to the independence product;
  - per-zone empty fraction.
  Statistic code is shared with `analysis/research/spothedge/stats.py`, which reads `kills.jsonl`.
- **Regression target:** `spotlab/tests/fixtures/refstats_multizone.json`, a small committed fixture
  (few seeds) with exact values. Band agreement with the Python oracle is a validation report,
  not a test.

### 3.5 Where fits live

| Artifact | Path | In git |
|---|---|---|
| Wipe fits | `data/env/fit_aws2_<zone>.json`, `fit_aws2_pooled.json` (`env.fit.v2` + optional `params.severity.wipe`; `FitV2` ignores unknown fields, so old binaries read new files as w = 0 and must be guarded by a schema check in EV2) | no (`data/`) |
| Regional outage fit | `data/env/regional/spothedge_aws3_v1.json` (`env.regional.v1`) | no |
| Committed fixtures | `spotlab/tests/fixtures/env/{fit_wipe_v1.json, regional_v1.json}` (truncated samples, as `params_v3.json`) | yes |
| Fit report | `data/env/README.md` section "Multi-zone fits", plus `docs/design/multizone_fit/` scripts and results tables | scripts yes, data no |

Fits enter runs only through InputRefs (content ids), so a refit changes `env_id` and `run_id`.

### 3.6 Excluded: change 4

Slow regime / age-dependent hazard (env-spothedge P4) is **not approved**. The model stays
flat-hazard after about 30 min. Results note that this overstates the risk of long-lived replicas
and understates the risk of fresh replacements, which may bias launch-policy comparisons toward
policies that relaunch often.

## 4. Provider files

`providers/aws.toml` `[transfer]` gains `inter_region_per_gb` (pinned in MZ0, with source and
date); GCP and Azure get their terms where pricing-providers B1/B2 list them (labelled unverified
there). `PathClass` gains `CrossRegion`; a cross-region flow without a price is a config error.

## 5. Configuration, schema and identity

### 5.1 run.v3 only

New keys are accepted only in run.v3 (pricing-providers D8). run.v2 refuses them. Every new key is
optional, and absence means today's behaviour.

```toml
[environment]
regions = { "us-east-1a" = "us-east-1", "us-east-1b" = "us-east-1", "us-east-2a" = "us-east-2" }
rho_region = { frac_of_max = 0.5 }
regional_outage = { params = { path = "data/env/regional/spothedge_aws3_v1.json", sha256 = "…" },
                    scale = 1.0, start = "poisson", marginals = "held" }   # window_trigger_scale per zone written by the planner
[environment.process.overrides]
sev_wipe = { C = 0.0, T = 0.2 }

[placement]                         # candidate-level
zones = ["us-east-1a", "us-east-1b"]
launch = "same_zone"                # | "preferred_fallback" | "any_zone"
assign = "round_robin"              # only value in v1

[network.inter_zone]
same_region  = { latency_ms = 1.0,  gbps = "inf" }
cross_region = { latency_ms = 30.0, gbps = "inf", per_flow_gbps = 5.0 }
weight_source_scope = "per_region"  # | "home_region"
```

- `pool_universe` must contain every `placement.zones` × role type × market. The planner always
  writes it, fixed per cell (§7.2).
- The run's top-level `zone` stays the home zone, z_0 when a placement is present (it is in
  `run_id` only, not `env_id`, today).

### 5.2 Validation

- Zones in `placement.zones` are distinct and present in `regions` when `regions` is given.
- `rho_region` and `regional_outage` require `regions`.
- `launch ≠ "same_zone"` with a P/D candidate is a config error in v1 (O7).
- A cross-region placement with `weight_source_scope = "home_region"` requires `inter_region_per_gb`.
- Spread-k with fewer than k units is a config error (the planner never emits it).

### 5.3 Identity (pricing-providers §4.0)

| Key | R | Projection |
|---|---|---|
| `[placement]` | present only when it differs from single-zone `same_zone` (one zone + `same_zone` normalizes to absent) | `candidate.v3.placement` = `{zones, launch, assign}`, omitted when absent |
| `regions`, `rho_region`, `regional_outage`, `sev_wipe` | omitted when absent; `sev_wipe` with both weights 0 normalizes to absent | `env_id` |
| `[network.inter_zone]` | omitted when absent or when the placement has one zone | `env_id` |
| per-zone `window_trigger_scale` (planner-resolved) | present only with `marginals = "held"` | `env_id` |

**Byte-identity rule:** with none of the keys present, or with an explicit single-zone
placement, run.v2 and run.v3 ids, manifests and all outputs are byte-identical to the current
main (§8.1).

## 6. Engine and driver touch points (narrow, listed for the legacy/PP merge)

The coming simplification pass merges the legacy and PP paths. Every multi-zone change goes
through **one helper per concern**, called from both paths, so the merge absorbs a call site
rather than logic.

| ID | Location | Change | Legacy path | PP path |
|---|---|---|---|---|
| D-1 | `spotlab/src/driver/build/fleet.rs` `pool_universe_of` (:189), `warm_slots` (:213); the other `LaunchLocation::new(&cfg.zone)` sites `build/mod.rs:597` (`DriverParams.location`) and `build/env.rs:32` | Universe from placement zones; warm fleet assigned by §2.1 (new pure fn `assign_units(placement, units) -> Vec<ZoneId>`); `LaunchLocation` becomes per-zone | `setup_fleet` (`mod.rs:804`) | `setup_pp_fleet` (`pp.rs:335`): the group's zone |
| D-2 | `spotlab/src/driver/ctx.rs` `reserve_launch` (:225; pool resolved at :239) | New `resolve_zone(role, market, req.zone) -> ZoneChoice` implementing §2.4, called where the pool is resolved today. The only zone-choosing code | via `Ctx::launch` (:447) | `pp_launch` (`pp.rs:892`) already calls `reserve_launch`; it passes the replica's zone pinned |
| D-3 | `spotlab-core/src/types.rs` `LaunchRequest` | `zone: Option<String>`, serde default None | — | — |
| D-4 | `spotlab/src/driver/record.rs:274` | Path class from endpoint zones/regions via `path_class(a, b)` | yes | yes (same fn) |
| D-5 | `spotlab/src/driver/observe.rs`, `outputs.rs` | `per_zone`, `per_region`, `placement`, `ts_zone` (§2.6) | replica → zone map | same map from replica membership |
| D-6 | node creation (`add_worker_at(pool, FreshNode)` call sites in `driver/mod.rs` and `driver/pp.rs`) | Pass the node's zone to the engine | 1 site | 1 site |
| D-7 | `spotlab/src/policy/migrate.rs` destination ordering; `Driver::apply_migrate` (`mod.rs:2595`) records the path | Same-zone first, then by estimated completion (O8) | policy only | migration on PP roles stays rejected |
| D-9 | `spotlab/src/driver/build/network.rs` (`nic_of` :93, `handoff_net` :164, load plans :10/:48) | Weight-source endpoint per region (O9); zone-pair link parameters handed to E-1 | yes | yes |
| D-8 | `spotlab/src/driver/build/env.rs` | Build region markets, regional outage model, wipe override | — | — |
| E-1 | IL `Flows` (engine, new patch 19) | Zone label per node; zone-pair link edges; path insertion when zones differ | engine | engine |
| E-2 | IL flow submission for `rec:` and hand-offs | Path through E-1 (no API change for callers) | engine | engine |
| E-3 | IL decode router (`src/config/router.rs`, P/D routing) | Filter decoders to the prefill worker's zone label | engine | engine (PP prefill hand-off legs) |

- Core env changes (`spotlab-core/src/env/{regime.rs, availability.rs, fit.rs}`) touch no driver
  code beyond D-8.
- `UnavailReason` gains `RegionalOutage`, and `Availability` gains a region-outage source. The
  `Windowed` struct keeps its constructor. The outage model is a second `Availability`
  composed with it (`Composed(Windowed, RegionalOutage)`), so availability.md fixtures stay unchanged.
- **Identity code:** `config/identity.rs` (`semantic_config`; `zone` at :670). New optional fields use
  `#[serde(default, skip_serializing_if = "Option::is_none")]`, as `pp_hop_*` already do.
- **Sequencing.** D-2, D-5 and D-6 sit on the paths the merge rewrites. Recommended: land
  Z1 (schema), the env packages and E-1/E-3 before the merge. Land D-1/D-2/D-5/D-6 after the merge,
  or before it as the helpers above with exactly one call per path.

## 7. Planner (`tools/planner`)

### 7.1 Placement axis

```toml
[placement]                                   # experiment.v3
regions = { "us-east-1a" = "us-east-1", "us-east-1b" = "us-east-1", "us-east-1c" = "us-east-1",
            "us-east-2a" = "us-east-2", "us-west-2a" = "us-west-2" }
presets.single       = { zones = ["us-east-1a"] }
presets.spread2      = { zones = ["us-east-1a", "us-east-1b"] }
presets.spread3      = { zones = ["us-east-1a", "us-east-1b", "us-east-1c"] }
presets.spread3_xreg = { zones = ["us-east-1a", "us-east-2a", "us-west-2a"] }

[search]
placement = ["single", "spread2", "spread3", "spread3_xreg"]
launch = ["same_zone", "preferred_fallback", "any_zone"]
```

- **Static rules (pre-declared):** a preset needs ≥ k units (P/D: groups), else the candidate is
  skipped with rejection reason `placement_units`; the `launch` axis runs only at headline cells
  (like `policy_scope`), elsewhere `same_zone`; P/D candidates take `same_zone` only.
- `--zone` stays the home zone for specs without `[placement]`.

### 7.2 Pool universe and CRN

- The cell's universe is the union of all preset zones × types × markets, fixed for every
  candidate in the cell. Pool event streams are independent of the universe (regime.rs), and
  region markets depend only on the region set, so every placement sees the same events in the
  zones it uses. The `summary.event_stream` digest check (availability.md §3.8) covers this.
- `[environment].regions` is written from the spec for every run of the cell, single included,
  so B1/B2 cells share `env_id` across placements.

### 7.3 Sizing and re-billing

- **Sizing (O12):** `size` runs at single-zone. Placement changes neither failure-free serving
  for aggregated roles (no cross-zone traffic without failures) nor the warm-start fleet. N_min is
  reused for every preset. P/D: sized per group as today.
- **Check:** a test asserts that failure-free outputs of single and spread placements match, except
  for zone columns and per-zone sections (§8.2).
- **`ff_rebill`:** placements are serving-equivalent in failure-free runs. With equal prices (O1)
  one failure-free run serves all presets. With per-zone prices, the rebill uses per-pool
  constant prices (still exact for `pool_constant`).
- **Identity:** `ids.py` and `spotlab-run identity` add `placement` to `candidate.v3` only when
  non-single. Existing plan keys are unchanged.
- **Ledger columns:** `placement`, `placement_k`, `placement_regions`, `launch`,
  `zero_capacity_s_<role>`, `region_zero_capacity_s_<role>`, `drift`, `transfer_cross_zone_usd`,
  `transfer_cross_region_usd`, `rho_region_frac`, `outage_scale`, `wipe_w_T`.

## 8. Tests and validation

### 8.1 Byte-identity (gate before any merge)

- `cargo test` goldens (`spotlab/tests/golden/`) and the PP1 reference
  (`tools/goldens/pp1_reference.py check`) pass unchanged with the new keys absent.
- New fixtures compared byte-for-byte with today's outputs: run.v3 with `[placement] zones =
  [<home>]` + `same_zone`; `rho_region = { frac_of_max = 0 }`; `sev_wipe = { C = 0, T = 0 }`;
  `regional_outage.scale = 0`.
- `ids_v3.json` gains vectors: each normalizing form gives the same three ids as absent.

### 8.2 Unit and property tests

| Area | Test |
|---|---|
| Assignment | Round-robin counts; markets order; P/D group integrity; PP members share a zone |
| Launch policy | Deficit rule after one and two kills; fallback order; `any_zone` tie-breaks; refusal rows |
| Router | P/D decoder always in the prefill zone (property test over random fleets) |
| Network | Cross-zone flow crosses the link; latency added once; same-zone flows bit-identical |
| Transfer | Path classes; cross-zone $0.02/GB per one-way byte; cross-region; reconciliation to 1e-9 |
| B1 | h_p preserved for every ρ grid point (stationary formula and long-run simulation within 2%); feasibility check; key vectors |
| B2 | Stationary outage fraction a_R vs simulation; marginal held within 2% under `marginals = "held"`; no kills from outages |
| B3 | m̄ and h preserved; all-N fraction rises with w; w = 0 identical |
| Placement FF equivalence | Single vs spread3 failure-free outputs equal outside zone fields |
| CRN | Equal `event_stream` digests across presets in a cell |

### 8.3 Model validation (reports, not tests)

- refstats on fitted B1–B3 against the SpotHedge tables (env-spothedge §4–5). Pass bands:
  - same-region lift 2–3.5;
  - cross-region lift ≤ 1.3 at frac_global = 0;
  - joint-empty ratio 2–3;
  - all-N fraction within the AWS2 range;
  - per-zone empty fraction within the §5.1 band.
- Hold-out: AWS2 us-west-2 both-empty ≈ 0.33.
- Each band and its data source is written into the report before the fits are run.

## 9. Experiment design (C)

### 9.1 Question and hypothesis

"How much does spreading whole replicas across zones or regions reduce the cost of correlated
evictions?" Hypothesis H-MZ (to test, not to claim): the benefit of spreading is larger under the
correlated environment than under an independent one with the same per-pool hazard.

### 9.2 Headline: frontiers (docs/design/frontier.md)

- **Model and workload:** Llama-3.1-70B BF16 (FP8 separate), Mooncake splice, F1/F2 type grid,
  headroom fleets sized once (O12), loads {0.5, 1, 2}×.
- **Placements:** single, spread2 (same region), spread3 (same region), spread3_xreg.
- **Environment (central):** frac_region 0.5, frac_global 0, regional outages fitted ×1, wipe
  fitted, h ∈ {3, 10, 30} per instance-day, equal prices (O1) and hazards (O2).
- **Independent arm (the control for H-MZ):** frac_region = frac_global = 0, outages off, w = 0,
  same h. It isolates what correlation adds.
- **Headline figure:** for each placement, the failure-free frontier and the eviction-shifted
  frontiers under the central and independent arms (cost per committed token vs throughput per
  GPU-second and TTFT attainment).

### 9.3 Pre-registered comparisons

| ID | Contrast | Read-out |
|---|---|---|
| M1 | spread-k vs single, central env, per load and h | Δ cost per committed token and Δ SLO attainment at matched load; paired by (cell, rep) |
| M2 | M1 under central minus M1 under independent | The H-MZ interaction. "Correlation is what hurts" only if M2 is positive and its 90% CI excludes 0 at h = 10 |
| M3 | spread3 vs spread3_xreg | What regional coupling (B1 + B2) costs a same-region spread |
| M4 | `launch` policies at headline cells | Recovery time, zero-capacity time, drift, cost |
| M5 | Decomposition, one at a time around central | Separate effects of B1, B2 and B3 |
| M6 | Transfer and network | Cross-zone and cross-region dollars; migration with O8 allow vs deny |

- **One-at-a-time sensitivities** around central (static):
  - frac_region ∈ {0, 0.25, 1};
  - frac_global ∈ {0.1, 0.25};
  - outage scale ∈ {0, 0.5, 2};
  - w ∈ {0, 0.2, 0.5};
  - per-zone prices (O1 alt.);
  - SkyNomad hazard spread (O2 alt.);
  - inter-zone capacity {100, 400} Gbps;
  - outage start `shock`.
- **Secondary read-outs:** fixed-SLO cutoffs at the pre-declared q_min bars, regret of the
  failure-agnostic choice (placements tie failure-free, so it picks single by convention),
  CVaR of cost.
- **Statistics:** selection and held-out reps as in search v3. The paired difference is over CRN
  reps, with 90% bootstrap CIs. "Material" only when the CI clears 5% (availability.md §6.3 wording).
- **Run count:** L × R × (F + Σ_h S_h × P × A), with P presets and A launch arms at headline
  cells only. The planner prints the deduplicated count and CPU-hours. Budget target ≤ 300 CPU-h
  for the headline plus OAT. If over, cut the static list in this order: OAT on h = 3 and 30 →
  inter-zone capacity → spread2.

### 9.4 Labels (every figure)

"vLLM 0.32-class" (BF16 and FP8 never mixed); "environment calibrated to 2022–24 V100
SpotHedge/SkyPilot traces"; "flat hazard after 30 min"; "client ingress latency not modelled";
"inter-zone capacity unlimited" (unless swept); "equal spot prices across zones" (headline);
"regional outages off: optimistic" wherever B2 is off.

## 10. Work packages

| WP | Scope | Depends on | Size | Parallel group |
|---|---|---|---|---|
| MZ0 | Pin inter-region transfer prices (AWS, GCP, Azure), inter-AZ / inter-region latency and per-flow limits; update `providers/*.toml` notes | — | S | 1 |
| Z1 | run.v3 keys, validation, R and projections, `ids_v3.json` vectors, normalization; experiment.v3 `[placement]` parsing | design approved | M | 1 |
| EV1 | B1 region markets (`regime.rs`), keys, config, manifest; tests | Z1 (keys only) | M | 2 |
| EV2 | B3 wipe in core + `fit_regime.py --wipe` + AWS2 fits | — (core) / Z1 (override key) | M | 2 |
| EV3 | B2 outage model (`availability.rs` composed source), `fit_regional.py`, `env.regional.v1`, marginal scaling in planner | Z1 | M–L | 2 |
| RS | refstats `--collector`, `kills.jsonl`, `refstats.multizone.v1`, shared stats code, regression fixture | EV1 (for region shocks; can start on today's model) | M | 2 |
| NE | IL patch 19: zone labels, zone-pair links, decode-router zone filter (E-1…E-3) | Z1 | M–L | 2 |
| DR | Driver D-1…D-8: assignment, `resolve_zone`, path class, migration ordering, node zone | Z1, NE; after or across the legacy/PP merge (§6) | M | 3 |
| OUT | Outputs §2.6, schema validators, `analysis/outputs.py` readers | DR | S–M | 3 |
| PL | Planner axis, universe, sizing reuse, ff_rebill, ledger columns | Z1; runs against DR binaries | M | 3 |
| VAL | Model validation report (§8.3) with fitted EV1–EV3 | EV1–EV3, RS | S–M | 3 |
| EXP | Experiment spec, contrasts M1–M6 in `analysis/`, figure | PL, OUT, VAL | M | 4 |

- **Gates:** adversarial review of this design; the byte-identity gate (§8.1) on every merge;
  an independent semantic-merge review after groups 2 and 3; VAL before EXP runs.
- **Critical path:** Z1 → NE → DR → PL → EXP. The env packages run alongside and must finish
  before VAL.

## 11. Risks and open points

- **Collector semantics.** AWS2 counts are net, from a relaunching collector: wipe and empty
  fractions are biased in directions we cannot sign (moderate evidence).
- **Outage ≠ kill.** B2 only refuses launches; if real outages also kill, same-region spreads look
  too good. `start = "shock"` partly covers it.
- **Deficit-based "same zone"** differs from victim-based when two zones lose units at once;
  documented, not claimed realistic. **Drift** under `any_zone` is reported, not corrected.
- **FF equivalence** must hold for sizing reuse; if §8.2's test fails, size per preset (O12 alt.).
- Any non-zero ρ_region changes λ_idio and so every pool's events; pairing stays within a cell.
