# Pricing, providers and NIC token buckets (design, rev. 5)

Status (2026-12-06): **partly implemented; the rest is design only.** Appendices A, B and C answer the Codex reviews of rev. 1, rev. 2 and rev. 3; Appendix D answers the Gemini review of rev. 4. Rev. 4 also folds in the W0/P2 provider audit (`docs/design/providers_audit.md` §7, F1–F8). The text below is still rev. 5 and has not been revised for what was built.
- **Merged on main (checked against the code and git log):** **P1** (price ingestion; its coverage contract is schemas §3.2), **W0/P2** (provider audit), **P3a** (narrow legacy dominance guard), **P3c** (planner rebill eligibility), **ID0** (the run.v3 input identity and loader, `0207e9c`, with `spotlab-run identity`), **R1** (the pricing trait and clocks: `PoolConstant` and `Trace` runtimes, price vs instance-age clock, `kill_cause` and `refund.causes` plumbing), **P3b** (planner trace start selection) and **R2a** (IL patch 18, NIC token-bucket event rules inside `Flows`; not wired into the driver).
- **Open decisions from the audit (defaults taken, owner may override):** D-W0-1 (GCP history: not pulled; the gcloud credentials belong to agent-hub), D-W0-2 (Azure Resource Graph rows: none, no subscription), D-W0-3 (Nebius collector: not started). See Part 7, Q11–Q13.
- **Not built (design only):** R-RES (reservations and Capacity Blocks), R5a (price-cap lifecycle and price-kill causes), R3 (commitment settlement), R4 (extras and transfer paths), R5b (provider.v3 runtime and the GCP, Azure and Nebius terms TOMLs), R6 (driver wiring of the NIC bucket, `nic_burst_model`, outputs v2 for it), P4 (analysis readers), the F7-paired experiment and the provider-panel spec. The gate that held these, G-ID, is cleared by ID0's merge; the terms-only providers are next on the owner's plan (HANDOFF §3).
- **F1/F2 v3 stays on its legacy configuration** (run.v2, global `discount`, schedule burst model, raw-TOML ids). Nothing here changes those runs or their ids.
Covers the "AWS pricing accuracy" item of HANDOFF §3 and the owner's request for a provider survey.

Reads with: `AGENTS.md`, `arch.md` §5.3 / §8.6 / §12.4, `docs/schemas.md` §3, §5, §6.2, §6.7.3,
`spotlab-core/src/provider/{billing,pricing,mod}.rs`, `spotlab/src/driver/{mod.rs,build/network.rs,record.rs}`,
`src/kv_cache/flows.rs`, `tools/planner/plan/cells.py`, `analysis/ff_rebill.py`.
Sources: `docs/design/pricing-providers_sources.md` (S-numbers below).

**Evidence (rev. 1).** Every fact with an S-number was fetched or re-checked on 2026-12-03 by four research passes:
- AWS pricing;
- GCP/Azure;
- neoclouds and the NIC bucket;
- other providers and interruption evidence.

Rev. 0's `[verify]` markers are resolved. Items still unconfirmed are marked **UNVERIFIED** with what is missing. §R1 at the end lists the rev. 0 conclusions that rev. 1 changed; §R2–§R5 list what rev. 2–5 changed; Appendices A–D answer each review finding.

## 0. Decisions at a glance

| # | Decision | Default vs sensitivity |
|---|---|---|
| D1 | **Per-pool spot prices** replace the single global discount for new specs. Spot prices become a swappable input, `prices.spot.v1`: a piecewise-constant series per (type, AZ id). AWS GPU spot prices update about every 6 h and moved ±30% within November 2026 (p5 use1-az4 spot: $20.00–$37.38/h; S43). **Rev. 2: the default for new specs is `pool_constant` with the duration-weighted mean of the billed (UTC-hour) series over a pinned, fully covered calendar window.** `trace` replay (one absolute UTC start per paired rep, drawn from the admissible start set, §A1.6) is a sensitivity until the frozen F7-paired protocol (Part 6) decides whether it becomes the default. The global `discount` stays for pre-existing specs. | Default (new specs): pool_constant, duration-weighted mean. Sensitivities: trace (candidate default, decided by F7); median; global discount (legacy F1/F2 v3) |
| D2 | **Time-varying prices split billing pieces.** `Pricing` gains `next_change_after(pool, t)`, and `usage()` cuts at price changes. Provider quantization (AWS: UTC hour) lives in the `Pricing` implementation. A constant price returns `None`, which keeps the result bit-identical. | Mechanism |
| D3 | **Price never causes eviction** on AWS, GCP or Azure in the default configuration, where the max price equals on-demand. The optional user cap (`PriceCap`, §A1.5) is a full lifecycle (launch refusal, retry at the next price step, crossing events, notice not cancelled, merged simultaneous events), and the kill **cause** is carried into billing so that refund rules can depend on it. | Default: off. Sensitivity: Azure/Nebius/AWS price-eviction |
| D4 | **Commitments and reservations are two layers.** *Reservations* (Capacity Blocks, ODCR, GCP calendar mode, reserved neocloud nodes) are a **driver inventory**: launches bind to a specific reservation id, concurrent slots are enforced, and the use interval is validated against the usable reservation interval (§A2.2). *Spend/rate commitments* (Savings Plans, RIs, CUDs) settle per UTC hour: covered usage is credited at its **full list value** and the hourly budget is decremented by its **discounted** value, sequentially RI → EC2 Instance SP → Compute SP (§A3.2). **Savings Plans apply to neither spot nor Capacity Blocks** (S45, S3). | Default: none (list prices). Headline sensitivity: committed on-demand base (`purchase = "new"`, 1-yr, utilization 1.0), plus the Capacity Block market (`charge = "full_purchase"` for one-off comparisons) |
| D5 | **Storage, request and egress costs** become an opt-in `extras` bill block. It is absent at defaults, so bills and goldens stay byte-identical. Root/cache EBS is charged per instance-second; S3 GETs per weight load; egress per flow path class. | Default: off. One "all-in" sensitivity |
| D6 | **NIC token bucket** (IL patch 18): a bucket edge inside IL `Flows`, with accrual at baseline, consumption from actual moved bytes, a mode (Burst/Base) that depends only on bucket state, depletion and resume as positive-progress internal events (§C3). Each new instance starts with a full bucket. **Rev. 2: never an implicit default.** run.v2 has no key and always means the legacy schedule; run.v3 requires an explicit `nic_burst_model` whenever a burstable type is in the catalog. The planner writes `bucket` for new specs only after gates R2a and R6 pass. | New specs (after R6): bucket, D = 300 s (an assumption). Sensitivity: D = 1800 / 3600; legacy schedule |
| D7 | **Providers:** Azure, GCP and Nebius as provider files, but only as **terms-only comparisons under shared synthetic capacity scenarios**, never as hazard rankings. A provider counts as "modelled" only with a launchable region/SKU/market, pinned AISim timing support for its GPU, and a documented (or explicitly assumed) network. The capacity process is calibrated **once per scenario on a fixed reference population** (one-hour selection probability measured at event time), and pool, slot and event identities are shared across terms arms; hardware, timing and network are held fixed, or the panel is labelled a deployment comparison (§B0). GCP's preemption share is not used for ranking. CoreWeave is deferred. | Provider alternatives (F7 robustness) plus a provider panel; not headline axes |
| D8 | **Ids (rev. 3, §4.0).** Three projections frozen jointly in Rust (authoritative) and Python, with shared test vectors: `env_id` = scenario policy + verified input **content ids** (no paths); `candidate_id` = today's projection, plus a canonical market mix only when it is not legacy-equivalent; the execution id (run.v3 `run_id`) = the **complete resolved semantic config** with every input path replaced by its verified content id. New features require run.v3; run.v2 keeps its raw-TOML ids and legacy semantics unchanged. The 13 goldens stay byte-identical. | — |

## 1. Findings that constrain the design

- **Billing is already time-aware in signature only.** `Pricing::price_per_s(type, market, t)` takes `t`, but `CatalogPricing` ignores it. `AwsLinuxV1::usage` charges each piece at `rate(a) × (b − a)`, the price at the piece start, and cuts only at transitions, the notice and `refund_from`. A time-varying price would be silently mis-integrated today. D2 fixes this.
- **The top-up is priced at `running_at`** (`billing.rs` rule 2). With a time-varying price this is a modelling choice, kept on purpose: the 60 s minimum is a launch-time charge.
- **One discount for every type.** `spot = od × (1 − discount)`, with `discount` an `[environment]` scalar (default 0.6). The local snapshot `data/raw/awsprice/advisor.json` shows us-east-1 savings ranging from 50% (g6e.xlarge) and 57% (p5.48xlarge) up to 67% (p5en) and 79% (p6-b200) (S1). A single discount therefore distorts the *type ranking* in shape selection. This is the most material pricing error in the current model.
- **The spot snapshot is stale and non-monotone.** `data/raw/awsprice/spot.js` lists p5.48xlarge spot at $57.76/h in us-east-1, which is *above* today's $55.04 on-demand. The same file has $35.72 (us-east-2) and $31.30 (us-west-2). AWS documents that spot instances "launch at the current Spot price, not exceeding the On-Demand price" (S2), so the file is stale: it predates the June 2025 cut (P5 on-demand −44%, P5en −26%, effective 2025-06-01; S7). The Nov 2026 archive puts p5 us-east-1 at $20–37/h (S43). Lesson: never derive discounts from `spot.js`; use dated history (§A1.4).
- **`env_id` hashes the provider *path*, not its contents** (`manifest.rs:92`, `runner.py:298`). Editing `providers/aws.toml` changes no id. Any new price file must enter ids by digest (D8).
- **Goldens compare `manifest.json`** (minus `commits`, `il_patches`, `relocated`), `instances.jsonl` (including each `bill`), `summary.json` and the flows. All 13 use `p5.48xlarge` with `discount = 0.6`. p5's `burst` entry has `burst_s = 0`, so it is not burstable. New bill fields, manifest fields or `il_patches` entries must therefore be absent at defaults. `il_patches` is volatile and excluded from comparison, so IL patch 18 is safe.
- **Transfer is billed same-zone only** (`record.rs:554`): weight loads and migrations, $0 on AWS. Egress returns `None`. One zone per experiment (arch §2).
- **Burst today** (`driver/mod.rs:1723`): at `running_at` the NIC total edges are set to `burst_bytes_per_s`, and a `C_NIC` external event lowers them to baseline `burst_s` later. Usage is ignored. Hand-offs and migrations are engine-submitted IL flows that the driver never sees start. **A bucket that depends on usage must therefore live inside IL `Flows`, not in the driver.**
- **`ff_rebill` assumes time-invariant price ratios** (`analysis/ff_rebill.py`). Rev. 2: it stays exact only for constant per-pool prices (`discount`, `pool_constant`); for traces, commitments, reservations and extras it is disabled until a lossless rebill is validated (§4.3).

---

# Part A: AWS pricing, completed

## A0. Materiality

Reference fleet: 6 × p5.48xlarge, $55.04/h on-demand, spot ≈ $24/h at a 57% saving; 13 h horizon.
Small-type reference: g6e.xlarge, $1.861/h on-demand.

| Item | Effect on $/SLO-request | Verdict |
|---|---|---|
| Per-pool spot discount (A1) | 50–79% across GPU types (S1), so the type ranking flips: p5en vs p5 relative spot price differs by ~25% | **Material: default** |
| Time variation of the spot price within a run (A1) | GPU spot prices update about every 6 h (median gap 6.0 h for p5, Nov 2026) and move ±30% within a month; p5 spot in use1-az4 ranged $20.00–$37.38/h (S43). A 13 h run sees about 2 updates. Prices differ by AZ as well (use1-az1 spot flat at $37.38). A monthly range and an update count do **not** establish the distribution of paired 13 h cost differences or of rank reversals | **Unknown until F7.** The per-AZ *level* is material (default via `pool_constant`); the within-run *variation* is tested by the paired F7 experiment before `trace` can become the default |
| Price↔hazard correlation | Plausible (tight capacity raises both), unmeasured | Sensitivity only, via the joint trace replay of F6 |
| Commitments: SP / RI on the on-demand base (A3) | SPs give up to 72% (EC2 Instance SP) or 66% (Compute SP) off on-demand (S45). The June 2025 cut lowered SP rates for purchases after 2025-06-04 (P5 up to 45% on the 3-yr Instance SP; S7). SPs never cover spot or Capacity Blocks. With search v3's `on_demand_base = n_min`, the on-demand base is often half the fleet | **Material: headline sensitivity.** The realistic alternative to spot is committed on-demand, not list price. Per-type SP rates come from the AWS Savings Plans price list (W0 pins them; UNVERIFIED until then) |
| Capacity Blocks (A2) | **Capacity Block** rates (identical in us-east-1, us-east-2 and us-west-2 where listed): p5.48xlarge CB $47.757/h vs **on-demand** $55.04/h (−13%); p5en CB $63.158 vs on-demand $63.296 (≈ equal); p6-b200 CB $113.666 vs on-demand $113.93 (≈ equal); p5e CB $54.924 (no on-demand price; not listed in us-east-1) (S3; on-demand from `od.json` 2026-11-24). Eviction-free and prepaid | **Material: sensitivity** (new market); the guaranteed-capacity baseline |
| ODCR (A3) | On-demand price whether used or not; buys launch certainty. Matters only with `availability = windowed` refusing on-demand launches | Sensitivity only (pairs with `on_demand_guaranteed`) |
| EBS root + model cache (A4) | gp3 $0.08/GB-month, per-second with a 60 s minimum (S4): 500 GB ≈ $0.055/h, 0.1% of p5 on-demand, **3% of g6e.xlarge on-demand, ≈ 7.5% of its spot price at a 60% discount** (spot-heavy fleets must use the spot denominator) | Noise for p5, **material for 1-GPU types**; in the all-in sensitivity |
| S3 GETs for weight loads (A4) | $0.0004 per 1k GETs (Price List API, S4): 140 GB in 16 MB ranges ≈ 8.75k GETs ≈ $0.0035 per load. S3→EC2 in the same region is free | Noise |
| Intra-AZ transfer | $0 | Noise (already modelled) |
| Cross-AZ transfer (A5) | $0.01/GB charged on **each endpoint** (out of the source AZ and into the destination AZ; Price List API, S5): a one-way flow costs $0.02/GB. A one-way 1 GB/s P/D hand-off stream costs 3,600 GB/h × $0.02 ≈ $72/h, more than a p5 | Noise in one zone; **prohibitive** for splitting P/D across zones (consistent with the whole-replica-per-zone rule) |
| Internet egress (A5) | $0.09/GB for the first 10 TB after a 100 GB/month aggregate free tier (S5). Responses are ~1 kB per request: 10^6 requests × 1 kB = 1 GB ≈ **$0.09 per million requests** (not per thousand; see Appendix A, minors) | Noise. Weights pulled through a NAT gateway: $0.045/GB processing + $0.045/h (S5), ≈ $6.30 per 140 GB load. Multiply by the replacement rate: 6 instances at h = 2/day give ≈ 12 loads/day ≈ $3.2/h ≈ 2% of the $144/h spot fleet. An S3 gateway endpoint is free: **sensitivity** |
| Billing granularity, 60 s minimum, first-hour refund | Already modelled; the refund is material at high hazard (already an F7 alternative) | Keep |
| Public IPv4 ($0.005/h, S5), EKS $0.10/cluster-h, ALB/NLB $0.0225/h + LCU (S46) | IPv4: 0.27% of g6e.xlarge on-demand, ≈ 0.7% of its spot price. EKS: 5.4% of **one** $1.861/h on-demand g6e.xlarge, shared across the fleet (≈ 0.9% for 6 g6e.xlarge; ≈ 0.03% for 6 p5) | Noise for p5; small but not negligible for small 1-GPU fleets; `extras.fixed_*` for the all-in sensitivity |

**Recommended default set (rev. 2):**
- per-pool spot price, `pool_constant` = duration-weighted mean of the billed (UTC-hour) series over a pinned window;
- per-second billing, 60 s minimum, first-hour refund (cause-aware, §A1.5);
- same-zone transfer $0.

**Sensitivities, in priority order:**
1. `trace` replay (paired; F7 decides whether it becomes the default);
2. committed on-demand base (SP, `purchase = "new"`);
3. Capacity Block market (`full_purchase` and `allocated`);
4. all-in extras (EBS, NAT egress, IPv4, EKS);
5. global discount sweep (legacy, kept for continuity with F1/F2 v3);
6. ODCR.

## A1. Spot prices

### A1.1 Semantics (AWS)

- **Price setting:** "The Spot price of each instance type in each Availability Zone is set by Amazon EC2, and is adjusted gradually based on the long-term supply of and demand for Spot Instances." Spot instances "launch at the current Spot price, not exceeding the On-Demand price" (S2).
- **Observed cadence:** the Nov 2026 archive has a median of about 120 records per GPU pool per month. That is roughly one update every 6 h; about 100–110 of them change the price (S43). "Gradual" is not "constant" at a 13 h horizon.
- **Billing:** "You pay the Spot price in effect at the beginning of each UTC hour", metered per second (Spot FAQ, S44; the Codex review confirmed the FAQ wording against the primary page; P1 pins the verbatim FAQ text and the interrupted-instance billing page in the sources file). Model: `trace` with `quantize = "utc_hour"`. p(t) is the series value at the start of the UTC hour containing t, so each billed piece is cut at UTC-hour boundaries where the quantized price changes. The run needs `t0_utc` (simulation t = 0 maps to a UTC instant), chosen per paired rep as in §A1.6. The price clock is distinct from the instance-age clock (§A1.3a).
- **Max price:** the default (no max) "will never exceed the On-Demand price"; "if the Spot price rises above your maximum price, Amazon EC2 interrupts your Spot Instance" (S2). With the default, price never interrupts (D3).
- **History:** 90 days via `DescribeSpotPriceHistory` (S2). Long archive: Zenodo `ericpauley/aws-spot-price-history` (CC BY 4.0). It has monthly `.tsv.zst` files with columns `az-id instance-type product price timestamp`, all regions, 2023-02 onward. **Gap: 2026-03 to 2026-06** (S43). SkyPilot catalog git history is a fallback; whether its history is usable is UNVERIFIED (S9).

### A1.2 Input schema `prices.spot.v1` (generic, provider-agnostic)

A JSONL data file plus a meta sidecar (schemas §0.2):

```
{"pool_type":"p5.48xlarge","zone":"us-east-1a","t_s":0.0,"usd_per_hour":23.71}
```

- The sidecar holds `{schema, provider, region, source, archive_version, source_sha256, extraction_recipe, fetched, t0_utc, clock, az_map, currency:"USD", unit:"per_instance_hour", coverage}`. `clock` is the provider price clock (`utc_hour`, `day_us_pacific`, `none`, `quarter_hour`); `az_map` maps zone names to AZ ids; `coverage` lists per pool the first/last observation and the maximum gap. Both the rows file and the sidecar are digested into `env_id` (§4.0).
- Times are finite, signed seconds relative to `t0_utc`. Pre-origin observations keep their actual timestamps, including an AWS query's predecessor. This preserves lookup at the opening billing hour even when it precedes the origin. The adapter `tools/adapters/spot_prices.py` converts Zenodo files, AWS `DescribeSpotPriceHistory` JSON, SkyPilot catalog snapshots, Azure Retail Prices API exports and GCP effective intervals.
- Within each pool, timestamps strictly increase and every emitted step changes the non-negative price. P1 also writes the coverage report defined in [schemas §3.2](../schemas.md#32-price-coverage-pricescoveragev1-json).
- **Observation coverage is stored separately from the change-only rows** (rev. 3; contract as shipped by P1: `prices.coverage.v1`, [schemas §3.2](../schemas.md#32-price-coverage-pricescoveragev1-json)), because change-only rows cannot tell a continuously observed flat pool from an unobserved one. Per pool it reports coverage intervals (inclusive start, explicit `end_inclusive`), `no_predecessor` for an uncovered leading portion, and the source's `observation_semantics` (`change_only` | `poll`) and join rule (AWS history: a known price across a declared complete query window; Zenodo: regional record cadence, 24 h region-wide silence = possible hole; GCP: half-open effective intervals at US-Pacific midnight; snapshots: points). Uncovered time fails planning rather than being assumed flat (§A1.6). The coverage file is digested into `env_id` with the rows and the sidecar.

### A1.3 Pricing implementations (`spotlab-core/src/provider/pricing.rs`)

| Id | Behaviour |
|---|---|
| `discount` (today's `CatalogPricing`) | spot = od × (1 − d). Default **only for v2/v3 specs written before this design**, so the F1/F2 v3 ids are unchanged |
| `pool_constant` (**default for new specs**) | Per (type, AZ id): a statistic of the **billed** series (after provider quantization) over a pinned calendar window. Default `stat = "duration_weighted_mean"` (the control for the effect of price variation: same mean cost per hour as replaying the window end to end); `"median"` is an alternative. Resolved **by the planner** into run.v3 `[pricing] spot_usd_per_hour = { "<type>\|<az_id>" = x }`. Rust stays dumb and deterministic |
| `trace` (sensitivity; F7 decides) | Replays the series from an absolute `t0_utc` chosen **once per paired rep** for all arms and candidates (§A1.6), not from a per-arm offset. `quantize = "utc_hour"` (AWS) \| `"day_us_pacific"` (GCP) \| `"none"` (Azure) \| `"quarter_hour"` (Nebius). A missing pool or a value older than the gap limit **fails planning**; nothing is held silently. `next_change_after` returns the next quantized step |
| `scaled_trace` | `trace` × factor, for "what if prices were 20% higher" without new data |

Trait change (additive; the default returns `None`):

```rust
pub trait Pricing: Send + Sync {
    fn price_per_s(&self, instance_type: &str, m: Market, t: Time) -> f64;
    /// First time > t at which price_per_s changes; None = constant from t on.
    fn next_change_after(&self, _instance_type: &str, _m: Market, _t: Time) -> Option<Time> { None }
}
```

`AwsLinuxV1::usage` adds `next_change_after` cut points inside (lo, hi), iterated. The cut-point
buffer already falls back to the heap. With `None` the cut set is unchanged, so the result is
bit-identical (D2). `gross()` inherits the change, so `final_bill_split.v1` stays exact.

The zone dimension already exists in `PoolKey`, but `Pricing` receives only the type. Extend the
signature to take the `PoolKey` (type | zone | market), replacing (type, market) everywhere
(mechanical). Cross-zone placement (HANDOFF §3, multi-zone) then needs nothing more here.

### A1.3a Two clocks: price and instance age (rev. 2)

- **Price clock:** absolute UTC, `t_utc = t0_utc + t`, quantized by the provider rule (AWS: the price at the start of the UTC hour containing t). It decides *which rate* a billed second carries.
- **Age clock:** seconds since the instance's `running_at`. It decides the minimum charge and refund eligibility (AWS: provider kill within 3,600 s of running).
- The two never mix. Worked case (AWS, test vector): running at 09:59:40, provider capacity reclaim at 10:00:15 (35 s of life).
  - Gross: 20 s at p(09:00) + 15 s at p(10:00); the 60 s minimum tops up 25 s.
  - **Convention (stated, not a provider fact):** the minimum top-up is priced at the rate in force at `running_at`.
  - Refund: the kill is provider-initiated and within the first age-hour, so **both price pieces and the top-up** are refunded; the bill is 0.
  - User-termination counterpart (same times, user initiator): gross as above, no refund.
  - Refund resolved after the cost window: an instance alive at window end and later reclaimed within its first age-hour follows the existing censoring rule of `final_bill_split.v1`; the test pins that a price step after the window end does not change the in-window bill.
- Other providers set their own price clock (GCP: daily, US/Pacific midnight; Azure: none; Nebius: 15 min) and age-clock refund horizon (GCP 60 s; Azure Spot Plus 3,600 s; Azure Spot and Nebius none).

### A1.4 Data

- Pin one file per region and month: `data/prices/aws-us-east-1-2026-11.spot.jsonl` plus sidecar, from the Zenodo archive (S43; about 260 MB per month for all regions, filtered to our types). The sidecar records the **archive record/version id, the source file sha256, the extraction recipe** (command + filter) and the coverage report (P1).
- No AWS credentials are needed. Fallback sources: the owner runs `aws ec2 describe-spot-price-history` once (90 days), or the SkyPilot catalog history. The adapter records which source was used.
- Pools are AZ **ids** (`use1-az4`). The zone-name → AZ-id mapping is per account; it lives in the sidecar (`az_map`) and is digested, so every arm of a cell uses the same mapping.
- Zenodo ingestion declares each file's UTC window with `--archive-start` (inclusive) and `--archive-end` (exclusive). A month supplies no carried-in predecessor. Each pool's coverage begins at its first record, and a run whose opening billing boundary precedes that record needs an earlier file. Use the regional AZ map when available. Local Zones are excluded.
- Zenodo gap flags alone are not evidence of missing data. A pool can stay at a stable price while the rest of the region continues reporting. The coverage report flags regional silence over 24 h as a possible archive hole, using every regional record timestamp before the OS and instance-type filters. Coverage carries a pool's last rate within each regional record segment and resumes after a flagged hole only when that pool reports again. SkyPilot snapshots have point coverage only.
- Robustness: a second month (2026-10) as an alternative input. Out-of-period claims use **disjoint held-out calendar blocks** (§A1.6).
- `data/` stays uncommitted (AGENTS.md); the digests in `env_id` make the pinned inputs verifiable.

### A1.5 Interaction with eviction: the `PriceCap` lifecycle (rev. 3)

Default: none, since AWS does not evict on price below the on-demand cap (D3). Sensitivity: `[environment] price_cap = { max_usd_per_hour = x, market_series = { file, sha256 } }` (Azure "price or capacity", Nebius max price, AWS user max price).

- **Explicit market series.** A cap always names its own `prices.spot.v1` file with `clock = "none"` (raw provider steps), independent of the billing `[pricing]` model: a `pool_constant` bill has no steps, and `Pricing::next_change_after` is a billed-clock API that cannot see an intrahour raw crossing. The driver reads it through a separate trait, `MarketSeries::{price_at(pool, t), next_crossing(pool, t, x, direction)}`. The §A1.2 coverage rules apply to it: the planner rejects a cap whose series does not cover every referenced pool over the whole horizon (`price_cap_uncovered`).
- **Two launch gates, composed.** `launchable(pool, t) = capacity_ok(pool, t) ∧ price_ok(pool, t)`. The availability model keeps the capacity gate; the price gate is `price_at(pool, t) ≤ x`. Each gate clears only itself: a price clear never clears a capacity outage, and vice versa.
- **Fulfilment recheck.** A spot launch request is fulfilled at t only if **both** gates hold at t. Otherwise it stays pending, and its next attempt is at the earliest of the next downward price crossing and the next capacity-state change; both gates are rechecked then. If the policy launches a fallback (e.g. on-demand) for the same slot, the pending spot request is **cancelled at that instant** (deterministic: fallback issue cancels the request).
- **Cap-wide targeting.** An upward crossing creates a **price event** (handled by a separate `price_event` handler, not `pool_event`): its targets are every running spot instance of the run in that pool (one cap per spec, so all of them), independent of the capacity victim mapper and without touching the availability model. Pending spot requests in the pool simply stay blocked by the price gate.
- **One active notice per instance; precedence.** An instance has at most one effective kill deadline: `deadline = min(existing, new)`. The **kill cause is the cause of the notice that sets the effective deadline**; on equal deadlines, `capacity` wins. **Eligibility (rev. 4):** an instance under a **price** notice stays eligible for capacity victim selection (it still holds capacity); an instance under a **capacity** notice does not (today's `exposed()` rule, `driver/mod.rs:1459`, narrowed to capacity notices). So a capacity event can select a price-noticed instance, and if its deadline is earlier it moves the kill earlier and the cause becomes `capacity` (the `price_cap_precedence` golden exercises exactly this). A price event during a capacity notice targets the instance too (cap-wide) but can only move the deadline earlier; otherwise it is recorded (`also_event_ids`). A price drop never cancels a notice. **R5a tracks `has_capacity_notice` separately from the effective `kill_cause` (rev. 5):** a capacity notice whose deadline is later than an existing price deadline changes neither deadline nor cause, but sets the flag, which removes the instance from future capacity victim selection.
- **Event identities and what pairing covers (frozen).** Price events take ids from their own namespace (`price:<pool>:<k>`) and never consume capacity event ids. Capacity event ids and victim draw keys `(victim, pool, key_ns, slot, event_id)` (`victim.rs:39`) are identical with and without a cap. **The pairing claim covers the capacity input process** (event times, pools, severities, ids) and the draw keys, **not realized victim sets**: those are equal only while the eligible instance sets agree, and diverge after the first price kill, refused launch or fallback. `pairing_divergence_t` (the first time the cap arm's eligible set differs from the uncapped arm's) is computed by the **paired analysis (P4)** from both arms' instance and event logs, since a single run cannot see its paired arm; each run logs its eligible-set changes with their times, and analyses state the result (rev. 5).
- **Same instant (frozen order).** At one t: (1) capacity events (capacity gate update, notices), (2) price events (price gate update, notices), (3) precedence resolution, (4) **pending-request fulfilment, which sees both updated gates**, (5) new launch requests from policies (checked against the same gates).
- **Cause reaches billing.** `kill_cause ∈ {capacity, price, max_runtime, reservation_end, user}` is stored on the instance timeline. Refund rules list eligible causes (`refund.causes`):
  - AWS: an interruption "by Amazon EC2" for capacity **or** price is refundable in the first hour (S44); `user` is not.
  - GCP: preemption within 60 s is free (`causes = ["capacity"]`); a `max_runtime` stop is user-scheduled and **not** refundable.
  - Azure Spot Plus: **`causes = ["capacity"]` only** (S49); a price eviction is not refunded.
  - Azure Spot, Nebius: no refund.
- Exogeneity holds: prices are an input, never affected by our fleet (price-taker assumption, arch §13).

### A1.6 Replay start selection and controls (rev. 3; planner WP P3b)

- **Admissible start set.** For a cell, let H_max be the longest horizon of any arm or candidate (warm-up + window + drain) and P the set of every pool any arm or candidate references. A start t0 is **admissible** iff for every p ∈ P: (a) the whole interval [floor_clock(t0), t0 + H_max] lies inside p's covered intervals (§A1.2), and (b) p has an observation at or before floor_clock(t0). `floor_clock` is the provider's **billed price clock** boundary (AWS: UTC hour; GCP: midnight US/Pacific; Nebius: 15 min; `none`: t0 itself). The admissible set A is a finite union of intervals; starts whose horizon touches any uncovered time are removed.
- **One absolute start per paired rep.** `t0_utc = F_A⁻¹(u)`, `u = keyed_uniform(rep_seed, ["price_t0"])`, where F_A is the uniform CDF over the total length of A (intervals in time order). The same t0 applies to every arm and candidate of the rep. If |A| = 0 the cell fails planning (`price_no_admissible_start`).
- **Planning errors (not warnings):** `price_pool_missing`, `price_no_predecessor`, `price_az_unmapped`, `price_no_admissible_start`.
- **`pool_constant` uses the same coverage rules, from the billing boundary.** For a calendar window [ws, we), every referenced pool must be covered on **[floor_clock(ws), we)** and have a usable price observation at or before floor_clock(ws) (a predecessor); otherwise `price_window_uncovered` / `price_no_predecessor`. A window opening at 10:30 on an AWS pool therefore needs coverage and a price from 10:00, the hour whose price is billed. The duration-weighted mean is taken over the billed series on [ws, we).
- **Controls (labelled by what they average).** `pool_constant` (calendar) averages the billed series uniformly over calendar time in the window. The F7 decision control `pool_constant` (start-averaged) averages the billed series **uniformly over the costed window [t0 + W.start, t0 + W.end) and over the admissible start distribution**, per pool: a frozen **uniform reference exposure**. It does not weight by actual billed instance-seconds, so warm-up, eviction and replacement exposure remain part of the measured trace effect. F7 reports that residual separately: in failure-free runs, where exposure is nearly uniform, trace vs start-averaged isolates price variation (Part 6).
- **Selection information.** c_A and c_F select on the same price information. Out-of-period robustness uses disjoint calendar blocks; otherwise no out-of-period claim is made.
- **F6 (joint price–eviction replay).** Requires overlapping timestamps and aligned AZ-id identities; with today's data it is an independent overlay, labelled.

## A2. Capacity Blocks for ML

### A2.1 Semantics (AWS) (S3)

- **Supported types:** p7-rubin, p6-b300, p6-b200, p5.4xlarge, p5.48xlarge, p5e, p5en, p4d/p4de and trn. UltraServer blocks: P6e-GB200, Trn2/3, P7-VeraRubin.
- **Terms:** "a reservation duration of one to 14 days or a multiple of 7 days, up to 182 days". Start up to 8 weeks ahead; offerings can start in as little as 30 min. At most 64 instances per block and 256 across blocks.
- **Price:** "depends on available supply and demand at the time of purchase … After you've reserved a Capacity Block, the price doesn't change"; "charged up front"; "Capacity Block cancellations aren't allowed"; "There is no additional charge for unused time"; Linux OS fee $0. "Savings Plans and Reserved Instance discounts don't apply to Capacity Blocks."
- **End of block:** blocks end at 11:30 UTC. "With 30 minutes … left … any instances … begin terminating" (60 min for UltraServers), and EventBridge warns 10 min before that. The **usable interval** is therefore [start, end − 30 min] (UltraServers: end − 60 min).
- **Extensions:** in 1-day steps up to 14 days and 7-day steps up to 182 days, not guaranteed.
- **Capacity Block list rates** (us-east-1, us-east-2 and us-west-2, where listed): p5.48xlarge $47.757/h, p5en $63.158, p6-b200 $113.666. **p5e ($54.924) is absent from the N. Virginia table** (Codex review); it is priceable only in the regions whose table lists it, which P1 pins per region. The next price update is scheduled for January 2027. An older snapshot had the p5 **Capacity Block** rate at $34.608, so CB rates move between updates.
- The stored EC2 Linux On-Demand feed (`od.json`, publication 2026-11-24T23:14:17Z) lists $55.04/h for p5.48xlarge and $63.296/h for p5en.48xlarge in N. Virginia. These are the on-demand rates used for the comparisons above. [EC2 On-Demand pricing](https://aws.amazon.com/ec2/pricing/on-demand/)
- p5e has no on-demand price in our catalog; it becomes priceable through this market. p5.4xlarge (1×H100) and p6-b200 should join the catalog (§B4).

### A2.2 Model (rev. 3: reservations constrain launches; fee booking)

- **New market** `Market::CapacityBlock`. `PoolKey` canonical form `"<type>|<az_id>|capacity_block"`. It is **never an eviction pool**.
- **Driver `ReservationInventory`** (WP R-RES), shared by Capacity Blocks, ODCR, GCP calendar mode and reserved neocloud nodes:
  - Each reservation: `{ id, kind = "capacity_block" | "odcr", pool, count, start_utc, end_utc, usable_end_utc, fee }`, with `usable_end = end − 30 min` (60 for UltraServers) for Capacity Blocks and `= end` for ODCR.
  - **No generic "reserved" intent in run.v3.** A `market_mix` entry names its kind and reservation: `{ market = "capacity_block", reservation = "cb-1", count = 4 }` or `{ market = "odcr", reservation = "odcr-1", … }`. The spec-level shorthand `reserved = { kind = … }` is resolved by the planner into concrete ids before the run file is written.
  - **Slot ownership.** A slot is owned **from the moment the driver issues the launch** (the instance is pending) until that instance terminates, or until the launch fails or is cancelled. Pending launches count against capacity. **Binding is exact (rev. 4):** a launch binds a slot of the reservation id its `market_mix` entry names, never another reservation; if that id has no free slot, the launch takes the fallback even when another reservation of the same kind has one. The planner splits counts across ids when a spec uses several.
  - **Concurrent slot capacity is enforced across roles and replacements.** With one slot, a replace-at-notice policy cannot have two live or pending instances in the reservation; the second launch takes the fallback.
  - **Half-open admission.** The usable interval is **[start, usable_end)**. A launch at t binds a slot only if start ≤ t < usable_end; otherwise it goes to the fallback. The planner check requires the whole simulated use interval, from the first launch (pending, boot, warm-up) to the latest possible termination (window end + drain), to lie in [start, usable_end) (`reservation_window`). Should an instance still be alive **or pending** at usable_end (only possible if the check was bypassed), the driver terminates it there with `kill_cause = reservation_end`, provider-initiated, no refund (a pending instance was never billed), and releases its slot.
  - **Fallback** when no slot is free or t is outside the interval: `reservation_fallback = "reject" | "on_demand" | "spot"`. A fallback instance owns no slot, is priced in its own market and is reported separately.
- **Fee booking (owner: R-RES).** Reserved instances carry 0 per-instance usage; the reservation fee is the cost (no credit, no double count). The fee is booked **once per purchased reservation id**, whether or not any launch succeeds:
  - `charge = "full_purchase"` (headline for one-off comparisons): the pinned offering total (`upfront_usd`) when available, else `rate × term` labelled `estimate`. It is booked as **one row** in the `ts_fleet` interval containing max(W.start, start_utc). A purchase whose interval does not overlap the window is a planning error.
  - `charge = "allocated"`: `rate × |[start, usable_end) ∩ W|` per purchased slot, spread over the `ts_fleet` intervals by overlap, labelled "allocated slice of a prepaid deployment".
  - ODCR: on-demand rate × count over |[start, end) ∩ W|, used or not, spread by overlap.
  - The same amount appears once in `summary.bill.total` (`reservations.fee`), once in Σ `ts_fleet.cost_reservation_usd`, and in no per-instance bill.
- **Price input.** The provider file gets `[[capacity_block_price]]` per (type, region): `usd_per_instance_hour`, optional `upfront_usd` per offering, `as_of`, `source`. Prices are dynamic, so `cb_price_factor` is an experiment axis.
- **Tests:** an over-capacity replacement (one slot, replace-at-notice → fallback); exact binding (`cb-1` full, `cb-2` free, a launch naming `cb-1` → fallback); a pending launch holding the only slot; a launch issued before usable_end that is still pending at usable_end (terminated with `reservation_end`, unbilled, slot released); launches at t = start (admitted) and t = usable_end (fallback); an unused purchase (no launch succeeds: the full fee in the attribution row, Σ `ts_fleet`, the daily aggregate and `summary`); a 13 h run on a 24 h block (`full_purchase` books 24 × rate in one row; `allocated` books 13 × rate across intervals); fallback billing.

## A3. Commitments: Savings Plans, RIs, ODCR (and other providers' equivalents)

### A3.1 Semantics (AWS) (S45, S7, S8)

- **Savings Plans:** 1 or 3 years, with all, partial or no upfront payment; "save up to 72%".
  - Coverage per hour: RIs apply first, then EC2 Instance SPs, then Compute SPs. Each plan applies "to the usage with the highest savings percentage first", and "Each hour's commitment can only be used within that hour and cannot be carried over" (the unused commitment is paid).
  - **"Spot Instances are not covered by Savings Plans."** SPs do not cover Capacity Blocks either.
- **June 2025 cut:** "P5 - up to 45% reduction, P5en - up to 26%, P4d and P4de - up to 33%". It applies to on-demand from 2025-06-01 and to SP purchases after 2025-06-04. P6-B200 SPs became available (S7). Our od.json (2026-11-24) is post-cut.
- **Reserved Instances:** AWS recommends SPs over RIs. P5 RI availability is UNVERIFIED (third-party Vantage shows a 3-yr p5 "reserved" rate of $23.777/h). Model RIs only through `rate_commitment`, as a sensitivity.
- **ODCR:**
  - Billed "at the equivalent On-Demand rate whether you run instances in reserved capacity or not", per second with a 60 s minimum.
  - SPs and regional RIs apply to ODCR charges, and "Discounts are preferentially applied to instance usage before covering unused Capacity Reservations." **Rev. 3 defers this stacking** (§A3.2): ODCR settles at on-demand list, labelled as overstating ODCR cost when commitments exist.
  - Future-dated ODCRs: 5–120 days ahead, minimum commitment 14 days. P5 eligibility for future-dated ODCRs is UNVERIFIED.

### A3.2 Generic model: the commitment layer

A new trait, evaluated once per run at the end, like `bill()`. Spend and rate commitments never affect
simulation (reservations do, and live in the driver inventory of §A2.2, not here).

```rust
pub trait Commitment: Send + Sync {
    /// Fleet-level charges and credits over the costed window, from per-instance gross usage.
    fn settle(&self, instances: &[&PhysicalInstance], window: (Time, Time),
              price: &dyn Pricing, billing: &dyn BillingRules) -> CommitmentBill;
}
/// covered_credit = full list value of the covered usage; fee = in-window commitment paid.
pub struct CommitmentBill { pub fee: f64, pub covered_credit: f64, pub by_hour: Vec<(Time, f64, f64)> }
```

| Implementation | Semantics | Providers |
|---|---|---|
| (moved) slot reservations | Rev. 2: handled by the driver `ReservationInventory` (§A2.2), not by settlement | AWS Capacity Blocks, ODCR, GCP calendar mode, Azure capacity reservations, neocloud reserved nodes |
| `spend_commitment { usd_per_hour, rate_factor_by_type, eligible_markets = ["on_demand"] }` | Per UTC hour h, budget B_h = commitment $/h (discounted dollars). For each eligible usage item in order (below) with residual list value L: covered list value c = min(L, B_remaining / rf); **credit c (full list value)**; decrement B_remaining by **c × rf**. Fee = the hourly commitment, paid whether used or not. Example: $100 of usage, rf 0.6, $60 commitment → $100 − $100 + $60 = **$60** | AWS Compute SP and EC2 Instance SP, GCP flexible CUD, Azure savings plan |
| `rate_commitment { pools, count, rate_factor, size_flexible }` | Per clock hour: **c × 3,600 instance-seconds** of matching usage regardless of concurrency (size-flexible: c × 3,600 × NF(reservation size) normalized units); covered usage is credited at full list value, and c × RI rate per hour is paid regardless | AWS standard RIs, GCP resource CUDs, Azure reservations |

- **Usage items.** Settlement works on an explicit per-UTC-hour list of `UsageItem { instance_id, sku = (type, region, os, tenancy), az, market, interval, list_value }`, one per instance per hour, from `BillingRules::gross(i, [h, h+3600) ∩ W)` at the on-demand list price. Only `market = on_demand` items are eligible for any product (spot, Capacity Block and reserved instances never are, S45).
- **Product eligibility** comes from the provider file's `[[commitment_product]]`, not from a type-keyed rate alone: a standard RI matches (type, region, OS, tenancy) exactly, or (family, region, OS, tenancy) with normalization factors when `size_flexible = true`; an EC2 Instance SP matches (family, region); a Compute SP matches any on-demand EC2 item. Each product has a rate per SKU (`sp_rate_usd_per_hour`), from which rf = rate / list.
- **RI entitlement (rev. 4).** Per clock hour h and reservation r of count c (S59):
  - **Exact-size RI:** budget c × 3,600 instance-seconds; an item consumes its in-hour seconds 1:1, regardless of concurrency.
  - **Size-flexible regional Linux RI:** budget c × 3,600 × NF(r) normalized units, where NF is the AWS normalization factor of the reserved size (provider file `[[normalization_factor]]`, pinned with the RI rates); an item of size s consumes seconds × NF(s). **Items are allocated smallest eligible size first** (NF ascending), then (interval start, instance id); an item may be covered partially (the covered fraction of its seconds).
  - Example vector (R3 test): one RI with NF 16 covers two full-hour instances with NF 8 each (16 × 3,600 = 2 × 8 × 3,600). Second vector: NF 16 against one NF 8 hour and one NF 16 hour → the NF 8 hour is covered fully and half of the NF 16 hour.
  - Covered seconds are credited at full list value; the fee is c × RI rate per hour, used or not.
  - **Several matching RIs in one hour (rev. 5):** exact-size zonal RIs first, then regional size-flexible ones, then by reservation id; each consumes the usage the previous ones left.
- **Sequential allocation against residual usage** (S45): per UTC hour, RIs first, then EC2 Instance SPs, then Compute SPs, each against the list value left by the previous ones. Within a product, items are ordered by savings percentage (1 − rf) descending, then **lowest SP rate**, then SKU name, then instance id. An RI and two SPs can therefore never claim the same usage.
- **Worked vector (R3 test, `commitment_sp` golden).** Two on-demand instance-hours of $100 on-demand list each ($200). An RI covers one ($100) for a $40 fee. An EC2 Instance SP of $30/h at rf = 0.6 covers min($100, $30 / 0.6) = $50 of the other. A Compute SP of $20/h at rf = 0.8 covers min($50, $20 / 0.8) = $25. Remaining list charge $25. **Total = $40 + $30 + $20 + $25 = $115** (credits $175 against $200 of list usage, fees $90). The rev. 2 single-product vector ($100 usage, rf 0.6, $60 commitment → $60) stays as a second test.
- **UTC-hour budget and partial hours.** Hours are on the price clock (UTC). For the first and last hours that W cuts, fee, budget and RI entitlement are prorated by |h ∩ W| / 3600, and only in-window usage is eligible. Labelled approximation. Each hour's fee and credit settle into the `ts_fleet` interval containing max(h, W.start).
- **ODCR stacking is deferred.** Applying SPs/RIs to occupied and then unused ODCR slots needs slot-level usage items ordered after instance usage; until a WP takes that on, ODCR settles at on-demand list (§A2.2), labelled.
- **`cover_base` is a candidate-specific purchase scenario**, not a price. With `on_demand_base = "n_min"`, the planner sizes the commitment to the candidate's on-demand base and records the assumptions:
  - `purchase = "new"` (default for the headline sensitivity): a new 1-yr no-upfront plan; `utilization = 1.0` (0.5 is a sensitivity: the per-run-hour fee scales by 1/u).
  - `purchase = "existing_spare"`: the fee is sunk; covered usage costs 0 at the margin; reported separately.
  - The policy (`purchase`, term, utilization, sizing rule) is scenario → `env_id`; the resolved $/h is part of the resolved config → execution id (§4.0).
- Over-commit, under-commit and `"none"` are sensitivities.
- **Settlement in outputs:** commitment fee and credit are fleet-level, counted once, in `ts_fleet.cost_commitment_usd` (§4.2).

## A4. Storage and requests (opt-in `extras`)

| Charge | Model | Default |
|---|---|---|
| EBS root/cache | `ebs = { gb = 200, usd_per_gb_month = 0.08, extra_throughput_mibps = 0, usd_per_mibps_month = 0.06, extra_iops = 0, usd_per_iops_month = 0.005, lifecycle = "delete_on_termination" }` (gp3, S4; throughput is in **MiB/s**, whereas the EC2 EBS-bandwidth table in `ac.txt` is in **Mbps**). "Billed in per-second increments, with a 60-second minimum" (S4). **Volumes have their own lifecycle**, independent of VM uptime: created at launch (`pending` included), deleted at termination for `delete_on_termination`; `retain` keeps billing until an explicit cleanup (`cleanup_after_s`), which is how Nebius preemption (disks kept) accumulates volumes | off |
| Model cache volume from a snapshot | Snapshot storage $0.05/GB-month (fleet-constant). Optional Fast Snapshot Restore at $0.75 per DSU-hour per snapshot per AZ, or Provisioned Rate for Volume Initialization at $0.0036/GB (S4). The **timing** effect is in §C4 | off |
| S3 GETs | `s3_get = { usd_per_1000 = 0.0004, bytes_per_request = 16 MiB }` × weight-load bytes (S4) | off |
| Fixed per-instance-hour | `fixed_per_instance_hour` (public IPv4 $0.005, S5) | off |
| Fixed per-hour | `fixed_per_hour` (EKS $0.10, ALB/NLB $0.0225 + LCU, NAT gateway $0.045; S46, S5) | off |

All extras land in `Bill.extras: Option<Extras>` (`#[serde(skip_serializing_if = "Option::is_none")]`).
`Bill::finalize` adds `extras.total()` only when present, so bills at defaults are byte-identical.

## A5. Data transfer

- `TransferPricing` gains `egress_tiers: Option<Vec<(gb_upto, usd_per_gb)>>`, `nat_processing_per_gb: Option<f64>` and `inter_region_per_gb: Option<f64>`.
  - `cost_usd(bytes, Egress)` returns `Some` only when tiers are given. AWS tiers: $0.09/GB for the first 10 TB, then $0.085, $0.070 and $0.050 (S5); the run uses the first tier.
  - Monthly tiering is not modelled; this is a run, not a month, so the marginal tier is used and labelled.
- **Weight-source path class** becomes explicit. run.v2 `[network] weight_source.path = "same_zone"` (default) | `"cross_zone"` | `"internet_nat"`. `record.rs` uses it instead of the hard-coded `SameZone`. `internet_nat` charges `nat_processing_per_gb` (+ egress 0: ingress is free).
- **KV migration and hand-offs** stay same-zone until two-zone placement. When it lands, flows record their path class, and a cross-zone byte is charged on both endpoints ($0.01/GB out of the source AZ plus $0.01/GB into the destination AZ, i.e. $0.02/GB per one-way byte), as `TransferPricing::cost_usd` already does.

## A6. Billing granularity and refund: anything missing?

| Rule (AWS Linux) | Status |
|---|---|
| Per-second, 60 s minimum from `running`; `pending` "Not billed"; each stop/start begins a new 60 s minimum (S44) | modelled |
| Spot interrupted by AWS in the first hour: "No charge"; afterwards "Charged for the seconds used" (S44) | modelled (`provider_kill_within`) |
| Spot price applies per UTC hour | **new** (`trace`, `quantize = "utc_hour"`) |
| Spot stopped/terminated by the user: per second (no refund) | modelled (user initiator) |
| Interruption behaviour stop/hibernate: no compute charge while stopped, EBS charged | `action = "stop"` is T2; with `extras.ebs` the volume is charged while stopped. Out of scope until stop is implemented |
| Windows / SUSE per-hour | Out of scope (Linux inference) |
| Capacity Block, SP, ODCR | A2/A3 |
| A rebalance recommendation is not billing | n/a |

---

# Part B: Other providers

## B0. Provider survey for the owner (decision section)

**What you are deciding:** which providers besides AWS SpotLab implements as `provider.v3`
files. Only AWS has hazard fits (`data/env/fit_*.json`). Every other provider either replays a
public trace, uses first-party rate data, or borrows and brackets the AWS hazard.

**Grades:**
- **A**: a trace or fit we can use;
- **B**: documented semantics, but rates must be bracketed or borrowed;
- **C**: too opaque to model credibly.

Research date 2026-12-03; source keys (S-numbers) are in `pricing-providers_sources.md`.

**Two corrections to common belief:**
- **RunPod no longer sells spot.** Its FAQ says: "No. Runpod sells on-demand pods ... cannot be displaced" (S20).
- **Lambda has no interruptible tier** (S21).

| Provider | Interruption mechanism | Notice (delivery) | Price process | Billing / refund on interruption | GPUs in the interruptible tier | Rate evidence (quality) | Grade |
|---|---|---|---|---|---|---|---|
| **AWS** EC2 Spot | Capacity reclaim; price only below a user max | 120 s best effort (IMDS, EventBridge) + rebalance signal | Slowly varying, per AZ | Per-second, 60 s minimum; **free if AWS interrupts in the first hour** | H100, H200, B200, L40S, RTX PRO 6000 | Our fits from SkyPilot traces (V100-era); `skypilot-org/spot-traces` downloadable (S30); Spot Advisor buckets (S33); SkyServe correlation (S31) (medium–high) | **A** |
| **GCP** Spot VMs | Capacity reclaim; no max runtime unless set (`maxRunDuration`, 30 s–120 d); legacy preemptible: 24 h cap. DWS flex-start: queued, ≤ 7 d lease (S27) | Best-effort shutdown "up to 30 seconds", optionally preceded by a **preemption notice duration of 120 s** (create-time option; default 0) (S10) | "Spot prices can change up to once every day"; up to 91% off. A3 High in us-central1 is only ~40% off ($52.70/h spot vs $88.49/h on-demand), with a ~5× spread across regions (S10, S47) | Per-second, 1-min minimum; **"preempts … less than one minute after they are created, you are not billed"** (VM, GPU, local SSD) (S10) | A3 H100, A3 Ultra H200, A4 B200 (spot/flex/reservation only, no on-demand), G2 L4 (no AISim data; excluded, audit §3), G4 RTX PRO 6000; no L40S (S47) | **Daily preemption rate per type and zone, 30 days, plus 1-year price history** (`capacity-history`, Pre-GA). The rate is preempted ÷ *all stopped* Spot VMs, **not a hazard and not usable for ranking** (S34). SkyServe A100 correlation (S31) (medium) | **A for price, B for hazard** |
| **Azure** Spot VMs | Capacity, or price above the user max (max −1 = capacity-only); eviction = deallocate (default) or delete | Docs conflict: "up to 30 seconds" (Scheduled Events) vs "a minimum of 30 seconds" (architecture guide); `SpotRebalanceRecommendation` up to 15 min (preview) (S11; audit F5) | Retail **spot** meters: ND H100 v5 a flat 0.185 × pay-as-you-go in all 24 regions; NCv6 0.18–0.22 (S51). ND H100 v5 **spot** $18.17/h vs $98.32/h **pay-as-you-go**; H200 and GB200 spot = pay-as-you-go (S48). Resource Graph 90-day history needs a subscription (none; D-W0-2) | **Per full minute, seconds dropped** (S48); no refund (Spot). **Spot Plus (preview): no charge if evicted within 60 min for capacity; notice 30 s–2 min** (S49) | **Modellable catalog (audit F4): ND96isr_H100_v5 (8×H100) and NC RTX PRO 6000 BSE v6 (NC144lds/NC288lds_xl and `ds` variants; 1/2 GPU)**. NC H100 v5 is H100 NVL with no AISim system: not modellable | Per-hour eviction buckets (portal 7 d; Resource Graph 28 d) are a constant-hazard equivalent; GPU rows not retrievable without a subscription; population undocumented (S11, S53) | **B** until rows are pulled (audit F7), then B+ |
| **Nebius** preemptible VMs | Capacity for regular VMs **or** price above the user's optional max | **60 s SIGTERM**, then SIGKILL (S22) | **Market spot price, repriced up to every 15 min and uncapped**: above on-demand in 40 of 718 hours for B200 me-west1; the ceiling was one cent below pay-as-you-go until 2026-11-02..08 (audit F2). Public API: 30 days of history, 15-min (≤ 7 d) or hourly (S56); a 30-day hourly and a 7-day 15-min snapshot are pinned | Per-second; stopped VMs not charged for compute; volumes billed (S24) | H100, H200, B200, B300, RTX PRO 6000, L40S (S57) | None published (low) | **B** (best-documented neocloud; A for price) |
| **CoreWeave** Spot Node Pools (CKS, GA 2026-03) | Capacity reclaim; the pool auto-scales back | **Up to 7 min**: cordon + `pending-preemption` label at T0, drain at T0+2 min, SIGTERM (30 s grace), node gone by T0+7 min (S25) | Posted list price, changeable "in CoreWeave's sole discretion" (S26) | Granularity unverified; no refund terms | HGX H100/H200/B200, L40S, RTX PRO 6000 (not GB200/GB300) | None (low). The 7 min is a node-removal maximum; with the normal drain and 30 s grace the workload can be gone after ≈ 150 s | **B−, deferred** |
| **Together AI** preemptible (GA 2026-11-24) | Capacity reclaim; replacement nodes provisioned automatically | ≤ 5 min (a hard maximum, not a guarantee): cordon + event + SIGTERM; Slurm drain/requeue (S28) | Flat, ~50% of on-demand | Metered every 1–2 min | H100 SXM (others unverified) | None (low) | **B−** |
| **OCI** preemptible | Capacity reclaim → terminate | 2 min (Events service) (S29) | Fixed 50% | Reclaimed within 1 min: not charged (S29) | **Only legacy P100/V100 VM shapes; no H100+** | None | **C for us** (no relevant GPUs) |
| **Alibaba** spot | Price > bid, or inventory; optional 1 h protection period | 5 min (metadata, CloudMonitor) (S37) | Market, 10–100% of pay-as-you-go | Per-second; stop mode bills disks | GPU eligibility unverified | None | **B** |
| **Tencent** spot | Inventory only (never price) | 2 min (metadata) (S38) | Market/discount | Per-second | unverified | None | **B** |
| **DigitalOcean** spot GPU (preview) | Capacity reclaim | **≥ 2 h, by email, best effort** (S39) | DO-set; may change daily; locked per allocation | unverified | B300, MI350X/MI355X (no H100) | None | **B** |
| **Vast.ai** interruptible | Outbid, or on-demand takeover; paused, resumes later | None (S40) | Host minimum bid + user bid (auction); median interruptible only ~21% below on-demand on 2026-12-03 [secondary] | Per-second; storage billed while paused | Consumer to H100/H200/B300 | Host reliability score only | **C for us** (eviction depends on our own bid) |
| **TensorDock** spot (beta), **Hyperbolic**, **Fluidstack**, **Crusoe** (sales-only spot) | Bid / takeover / reclaim | Undocumented or conflicting | Bid or undocumented | Undocumented | Mixed | None | **C** |
| **SaladCloud** | Owner reclaim + failures; auto-reallocation | Undocumented | Fixed tiers | Not charged after disconnect | Consumer RTX only | **Published test: 100 nodes × 7 d, mean uptime 60 h, hazard falls with tenure** (S41) | A− for its fleet, but **irrelevant GPUs** |
| **SF Compute** | No mid-block eviction; an order book for time blocks | n/a | **Auction / order book**; fills and quotes via API (S42) | Per block, prepaid | H100/H200 8-GPU nodes | n/a | A for *price* (a Capacity-Block-like market) |
| **Lambda**, **RunPod** | No interruptible tier | — | Fixed | Per-second (RunPod) | H100/H200/B200/L40S/RTX PRO 6000 | — | Price points only |

**Cross-provider evidence on rates and correlation (what we can and cannot claim):**
- **Correlation is strong within (type, zone) at the minutes scale.** SkyServe: on AWS, "83–97% of the time a preemption occurs in a zone, at least one more will follow within 5 minutes"; on GCP, 34–95% within 150 s (S31). Ding-Dong Ditch: 92% of 2,635 AWS/Azure co-interruptions are within 3 min (S32). Cross-region correlation is weak. This supports our regime/common-shock environment and the F2 burstiness axis. It is still not a finding about *cost* (AGENTS.md).
- **GPU spot is far less available than CPU spot.** SkyServe measured spot GPU availability of 16.7–90.4% vs 95.6–99.9% for CPU (S31), and Advisor GPU types sit mostly in the >20% bucket (S33). Availability is not hazard: these numbers motivate scenarios, they calibrate nothing.
- **Hazard may depend on age:** a bathtub for GCP preemptible (S36); Salad's hazard falls with tenure (S41). Our environment process is age-free. Age-dependence is a candidate F7 alternative, outside this design.
- **No public per-instance trace exists for H100/H200/B200 spot on any provider.** Every current-GPU result is a regime map over hazard, as arch §13 already says.

**Narrative, ranked by value to the report:**

**Rev. 3 framing for every provider below (terms-only panel).** Provider runs are **terms-only comparisons under one shared synthetic capacity scenario**:
- **Calibration once per scenario, on a reference population**, never per provider or per candidate. **Pinned reference (rev. 4), written explicitly into the F7 provider-panel experiment spec (WP F7-spec):** SKU p5.48xlarge (AWS catalog, its AISim timing and network); 8 slots in two normalized pools `ref|z1` and `ref|z2` (4 each); provider zone aliases map onto them (AWS `use1-az4`→`ref|z1`, `use1-az6`→`ref|z2`; each other provider's two zones likewise, listed in the spec); victim mapper = the run's default victim model with every parameter written explicitly (no defaults); all slots running at t = 0 with age 0. The target is the probability that a slot is **selected by a capacity event** within one hour, measured at the event (notice-issue) time, not at the kill, so notice lengths cannot shift losses across the one-hour boundary. The calibrated process is frozen for every terms arm.
- **Shared identities across terms arms:** normalized pool names (each provider's zone labels are aliases that never enter capacity draws), slot ids, capacity event ids and capacity realizations (same process, same seed) are identical in every arm. Only the terms differ: notice, refund and its causes, billing granularity and rounding, price process, markets.
- **Hardware, timing and network are held fixed** (the AWS type, its AISim timing and its network) in the terms-only panel. A panel that uses provider-specific SKUs, timing or networks is labelled a **deployment comparison**, and only that panel needs the W0 "modelled" checklist below (launchable region/SKU/market, pinned AISim timing, documented or labelled-assumed network).

1. **Azure (implement; delete policy only).** Its portal publishes a per-hour eviction probability p; h = −24·ln(1 − p) per instance-day is the **constant-hazard equivalent** (no age dependence, per-AZ hazards or shock severity). Buckets 0–5%, 5–10%, 10–15%, 15–20% give h ∈ [0, 1.23), [1.23, 2.53), [2.53, 3.90), [3.90, 5.36)/day; **20+% has no upper end and no midpoint** (labelled assumption bracket p ∈ {0.2, 0.4, 0.6} → h ≈ {5.4, 12.3, 22.0}/day). **The GPU bucket rows are not retrievable without a subscription (D-W0-2), so the buckets are generic bracket targets, not Azure calibration.** Price default (audit F3): `pool_constant` at the current retail **spot** meter (ND H100 v5 = 0.185 × pay-as-you-go everywhere); `trace` only once Resource Graph history is pulled. Catalog (audit F4): ND96isr_H100_v5 and NC RTX PRO 6000 BSE v6 sizes; NC H100 v5 (H100 NVL) is not modellable. Notice: `lead_s = 30` default, 0 s sensitivity, citing the doc conflict (F5). Spot Plus: first-60-min refund for capacity reclaims only. Billing per full minute, rounded down (negative settlement, §B2). Deallocate is T2 stop: out of scope. **Grade B** until rows are pulled (F7).
2. **GCP (implement).** Default config: best-effort shutdown ≤ 30 s (0 s sensitivity); with the 120 s preemption notice, **120 s usable lead** (conservative), 150 s upper-bound sensitivity. First minute free (capacity preemption only). GPU Spot VMs are also preempted by default during host maintenance (audit F6). Prices are **regional**, change at most daily at **midnight US/Pacific**, from published effective intervals; A3 rates already bundle the GPUs. A3 High 1/2/4-GPU sizes are Spot/Flex-start only, and **A3 Ultra and A4 have no on-demand market**: search v3's on-demand base does not exist for them, so they run spot-only or with reservations (§A2.2). Price history is **not pulled** (D-W0-1: the available gcloud credentials belong to agent-hub, not to us); until the owner allows one read-only call per (type, region), GCP runs use the primary accelerator-optimized table as a `pool_constant` **spot** price. The preemption rate is never used to rank pools. Grade A (price, once pulled), B (hazard).
3. **Nebius (implement as the neocloud).** Best-documented neocloud interruptible tier, 60 s notice, and the one **fast, uncapped** price process. **Price default (audit F1): `trace` from the pinned public-API snapshot** (S56: clock `quarter_hour` for the 7-day 15-min file, `utc_hour` for the 30-day hourly file); the sidecar records the cap-removal date (2026-11-02..08) and points before it are excluded (F2). The posted minimum × {1, 1.5, 2, 3} is a sensitivity only, not a fallback. No collector runs (D-W0-3); 30 days suffice for paired F7 reps. Disks survive preemption, so the volume cleanup policy (§A4 `lifecycle = "retain"`, `cleanup_after_s`) is modelled. L40S 2-GPU shapes (`gpu-l40s-d`) use AISim comm data backfilled from vLLM 0.22.0 (the 0.32.0 allreduce has TP 4/8 only) and are labelled "comm backfilled" (F8). Grade B (A for price).

4. **CoreWeave (deferred).** The 7 min is a node-removal maximum: cordon at T0, drain at T0 + 2 min, 30 s grace, so the workload can be gone after ≈ 150 s. Modelling it needs the warning, the cordon and the workload deadline as separate times; deferred until a policy uses the early warning. Grade B−.
5. **Together AI (optional, after CoreWeave).** ≤ 5 min hard maximum; the same warning/deadline split applies. Grade B−.
6. **Do not implement as spot providers:**
   - Vast.ai: eviction depends on our own bid, which breaks exogeneity (arch §5).
   - OCI: no modern GPUs.
   - Crusoe, TensorDock, Hyperbolic, Fluidstack: opaque.
   - Salad: consumer GPUs.
   - Alibaba, Tencent, DigitalOcean: thin GPU match.

   Add **Lambda, RunPod and SF Compute as price points** (on-demand and order-book prices) for the F1 envelope. Azure Retail meters are **price evidence only** until W0 verifies deployment eligibility (region, quota, SKU availability).

**Recommendation (rev. 4):** implement **Azure (delete), GCP and Nebius** as terms-only provider files (shared AWS hardware, timing and network); deployment-comparison files only for the audited catalogs (Azure ND H100 v5 + NC RTX PRO 6000 v6; GCP A3 High, A3 Ultra, A4 and G4; Nebius H100/H200/B200/RTX PRO 6000/L40S); **CoreWeave deferred**; price points for Lambda, RunPod and SF Compute.
- Notice ladder: 0–30 s (GCP default, Azure) → 60 s (Nebius) → 120 s (AWS; GCP with the notice option; Azure Spot Plus up to 2 min). Refund ladder: none (Azure, Nebius) → 1 min (GCP) → 60 min (AWS, Azure Spot Plus).
- Every non-AWS hazard carries its `hazard_source` label, and claims read "same synthetic capacity, different terms", never "cloud X evicts less".

## B1. GCP provider semantics (`providers/gcp.toml`, billing rules `gcp_v1`)

| Term | Value | Model |
|---|---|---|
| Notice | Best-effort shutdown "up to 30 seconds"; optional create-time `preemptionNoticeDuration` 120 s before it (default 0) (S10) | Default config: `lead_s = 30` (sensitivity 0). With the notice option: `lead_s = 120` (conservative), 150 as an upper-bound sensitivity |
| Max runtime | Spot: none unless `maxRunDuration` / `terminationTime` (30 s–120 d); preemptible: 24 h hard cap (S10) | `max_runtime_s` (optional): a scheduled provider kill at running_at + cap with the usual notice. Preemptible only (sensitivity) |
| Termination action | STOP (default) or DELETE | DELETE only (STOP is T2, as on AWS) |
| Host maintenance; markets (audit F6) | GPU Spot VMs "are preempted by default" during host maintenance. A3 High 1/2/4-GPU: Spot/Flex-start only; **A3 Ultra and A4: no on-demand** (S54) | Maintenance preemptions are part of the capacity process (no separate model). The planner treats types without an on-demand market as spot-only or reservation-backed; candidates needing an on-demand base are infeasible for them (`no_on_demand_market`) |
| Billing | Per-second after a 1-min minimum; no charge if preempted < 1 min after creation (S10, S47) | `generic_v1 { granularity_s = 1, minimum_s = 60, refund = { kind = "provider_kill_within", horizon_s = 60, causes = ["capacity"] } }`; a `max_runtime` stop is not refundable |
| Price | "can change up to once every day"; regional; boundaries at midnight US/Pacific, possible gaps; 1-year history via `capacity-history` (S10, S34, S47) | `trace`/`pool_constant` with clock `day_us_pacific`, from published effective intervals; A3 VM rates already include GPUs (no SKU addition) |
| Commitments | Resource CUDs up to 55% (GPUs included); flexible CUDs cover only G2 (21%/43%) and G4 (16%/42%) and **exclude Spot**; no sustained-use discounts on accelerator-optimized GPUs; DWS flex-start (10 min–7 d lease, up to 53% off); DWS calendar (≤ 90 d, pay for the whole duration) (S47) | `rate_commitment`; `spend_commitment` (G2/G4 only); calendar as a `ReservationInventory` entry (§A2.2); flex-start as on-demand with a launch-wait distribution (0 or 90–7,200 s), a sensitivity |
| Network | A3 High 1.0 Tbps, A3 Mega 1.8 Tbps, A3 Ultra/A4 3.2 Tbps RDMA + 400 Gbps gVNIC; 2 Gbps/vCPU general cap; outside the VPC 3 Gbps per flow, 7 Gbps per NIC; **no burst credits** (S47) | `nic_total_gbps`, `nic_protocol_cap_gbps.rdma`, `single_flow_gbps.ip = 3` for internet paths; `burst` absent |
| Transfer | Same zone free; inter-zone $0.01/GiB (search snippet of the pricing page; UNVERIFIED on the rendered page); internet $0.12/$0.11/$0.085 per GiB by tier (S47) | `TransferPricing` |
| Weight source | GCS→VM same region free (UNVERIFIED); per-client throughput unknown → 48 Gbps default (labelled) | `weight_source_gbps` absent |

## B2. Azure provider semantics (`providers/azure.toml`, `azure_v1`)

| Term | Value | Model |
|---|---|---|
| Notice | Docs conflict: "up to 30 seconds" (Scheduled Events) vs "a minimum of 30 seconds" (architecture guide); `SpotRebalanceRecommendation` up to 15 min (preview) (S11; audit F5) | `lead_mixture { lead_s = 30 }` (default), 0 s sensitivity; the rebalance signal maps to `early_signal_s` (exists in `Notice`, unused; T2) |
| Eviction type | Capacity only (`maxPrice = -1`: "won't be evicted for pricing reasons … never be charged above the standard price"), or price-or-capacity with a max price (S11) | Capacity: the hazard process. Price: `PriceCap` (A1.5) |
| Eviction policy | Deallocate (default; disks billed, quota held) or Delete | `delete` only; deallocate is T2 stop |
| Billing | "We charge for the number of full minutes your virtual machine is running" (S48): per minute, **rounded down**, no stated minimum; no refund (Spot) | `generic_v1 { granularity_s = 60, rounding = "down", minimum_s = 0, refund = none }`. Gross accrues per second; the end settlement is **negative**: billed − gross = floor(life/60)·60 − life seconds (a 59 s lifetime settles −59 s to 0). Signed settlement is allowed by `final_bill_split.v1` |
| Spot Plus (preview) | "If Azure evicts a Spot Plus VM to reclaim capacity within the first 60 minutes, the VM's usage isn't charged"; notice 30 s–2 min; price = premium over Spot (S49) | Sensitivity provider variant `azure_spot_plus`: `refund = { kind = "provider_kill_within", horizon_s = 3600, causes = ["capacity"] }` (a price eviction is **not** refunded; §A1.5 precedence decides the cause), `lead_s ∈ {30, 120}`, price factor sweep |
| Price | Retail Prices API **spot** meters (ND H100 v5 flat 0.185 × pay-as-you-go in all regions; NCv6 0.18–0.22; S51); Resource Graph 90-day history needs a subscription (D-W0-2) | **Default `pool_constant` at the current retail spot meter** (audit F3); `trace`, `quantize = "none"`, only once Resource Graph history is pulled |
| Eviction data | Per-hour eviction probability buckets (portal, 7-day basis; Resource Graph, 28 days) (S11) | `hazard_source = "azure_bucket:28d"`; the synthetic capacity process is calibrated to the bucket's realized 1-h loss probability; bounded buckets sweep both ends, the 20+% bucket uses the labelled assumption bracket (§B0) |
| GPUs / prices (eastus, Linux) | **Catalog (audit F4): ND96isr_H100_v5** ($98.32/h pay-as-you-go, $18.17/h spot; reservations 1-yr ≈ $62.92/h, 3-yr ≈ $43.16/h) and **NC RTX PRO 6000 BSE v6** (NC144lds/NC288lds_xl and `ds` variants; S52). NC H100 v5 is H100 NVL (no AISim system: excluded). ND H200 v5 spot = pay-as-you-go (no discount) (S48) | catalog |
| Network | ND H100 v5: 8 × 400 Gb InfiniBand + 80 Gbps Ethernet; per-VM egress cap, ingress unmetered; no burst (S48) | `nic_protocol_cap_gbps = { rdma = 3200, ip = 80 }`, IP cap on egress only (a template change: separate tx/rx caps, which IL NIC edges already have) |
| Transfer | Intra-AZ and **inter-AZ free** (since 2024); inter-region NA $0.02/GB; internet $0.087/GB after 100 GB free (S48) | `TransferPricing` |

## B3. Nebius provider semantics (`providers/nebius.toml`, `nebius_v1`)

| Term | Value (S22–S24) | Model |
|---|---|---|
| Notice | 60 s SIGTERM, then SIGKILL | `lead_mixture { lead_s = 60 }` |
| Triggers | Capacity for regular VMs; spot price above the user's optional max | Hazard process, plus `PriceCap` (A1.5) when a max is set |
| Price | Market spot price; repriced up to every 15 min; uncapped since 2026-11-02..08 (above on-demand in 40/718 h for B200 me-west1); L40S flat; public API with 30 days of history (S56) | **Default `trace` from the pinned snapshot** (audit F1; clock `quarter_hour` or `utc_hour` per file); pre-removal points excluded and the date recorded in the sidecar (F2); posted minimum × {1, 1.5, 2, 3} as a sensitivity only |
| Billing | Per-second; stopped-VM compute not charged; volumes billed on provisioned size | `granularity_s = 1, minimum_s = 0, refund = none`; volumes through `extras.ebs`-style block storage with `lifecycle = "retain"` and a `cleanup_after_s` policy |
| State on preemption | VM stopped, volumes kept, no auto-restart for standalone VMs | `terminate` semantics for our fleet (a replacement is a new launch); the stopped VM is unbilled |
| GPUs | H100, H200, B200, B300, RTX PRO 6000, L40S (per-GPU prices; 8-GPU nodes for HGX) (S57) | `[[instance_type]]` per node shape; L40S 2-GPU shapes labelled "comm backfilled" (AISim l40s vLLM 0.32.0 allreduce is TP 4/8 only; audit F8) |
| Network | Egress and ingress free; per-node InfiniBand unverified | `TransferPricing` zeros; `nic_*` marked `assumed` until W0 verifies |

**CoreWeave** (deferred, S25–S26): the timeline needs three separate times, the warning/cordon (T0), the drain start (T0 + 120 s) and the workload deadline (≈ T0 + 150 s with the 30 s grace), against the node-removal maximum (T0 + 7 min). A single `lead_s = 420` would overstate the usable lead by ≈ 4.5 min. Deferred until a policy uses an early warning (`early_signal_s`, T2).

## B4. Interface changes (generic)

- **`provider.v3`** (a v2 file still loads; v3 adds optional tables):
  - `[billing]` gains `rules = "generic_v1"` and `rounding = "up" | "down"` (default `up`, today's behaviour; Azure rounds down, with a negative end settlement). `AwsLinuxV1` is renamed internally to `GenericBillingV1`, with `ID` aliases `aws_linux_v1`, `gcp_v1`, `azure_v1` and `nebius_v1`, since every surveyed provider fits (granularity, minimum, refund kind). `aws_linux_v1` remains byte-identical.
  - `refund` gains `kind = "provider_kill_within"` with any horizon (AWS 3600, GCP 60, Azure Spot Plus 3600) and `causes` (default `["capacity", "price"]`; §A1.5).
  - `[notice]` unchanged; leads per provider.
  - `[lifecycle]` gains optional `max_runtime_s`.
  - `[[instance_type]]` gains optional `assumed: [field names]`, `zone_availability`, and the bucket fields of §C3.
  - New `[[capacity_block_price]]`, `[[commitment_product]]` (`rate_factor_by_type`, terms) and `[extras_prices]`.
  - `[transfer]` gains egress tiers and NAT.
  - `[evidence] hazard_source = "fit:<file>" | "borrowed:<provider>" | "bucket:<file>"`, propagated to the manifest and the ledger (a `hazard_source` column) so figures label it.
- **GPU naming:** `gpu` must equal an AIC system name. A provider offering a GPU without AISim data (B200 `b200_sxm`, if absent from the pinned dataset) is loadable but rejected at planning (`gpu_without_timing`), exactly like an unpriced type.
- **Catalog additions for AWS** (separate small WP): p5.4xlarge (1×H100, 100 Gbps), p6-b200.48xlarge, and p5e priced via Capacity Blocks.

---

# Part C: NIC burst-credit token bucket

## C1. Semantics

AWS (S6), verbatim: "An instance receives the maximum number of network I/O credits at launch. If the instance exhausts its network I/O credits, it returns to its baseline bandwidth. A running instance earns network I/O credits whenever it uses less network bandwidth than its baseline bandwidth. ... There are separate network I/O credit buckets for inbound and outbound traffic." Instances listed with "Baseline / Burst bandwidth" (g6e.xlarge 2.5/20, g6e.2xlarge 5/20 Gbps in
`data/raw/awsdocs/ac.txt`) "have a baseline bandwidth and can use a network I/O credit mechanism to burst
beyond their baseline bandwidth on a best effort basis". The EC2 bandwidth page says bursts last
"typically from 5 to 60 minutes, depending on the instance size", and that burst is best effort "even when the instance has credits available". Only g6e.xlarge and g6e.2xlarge in our catalog are burstable; g6e.4xlarge and every g7e size have fixed bandwidth (S6, `ac.txt`).

Our model, per instance, per direction (tx and rx have separate allowances, as AWS states explicitly (S6)):

- Tokens B(t) ∈ [0, B_max] bytes. dB/dt = r_base − u(t), where u(t) is the edge's current aggregate flow rate, clamped to the bounds.
- Edge capacity C(t) = r_burst while B > 0. At B = 0, C = r_base. In the fluid model, flows that wanted more are then limited to r_base, so dB/dt = 0 (or > 0 if they use less, e.g. because they are bottlenecked elsewhere). The capacity returns to r_burst when B > 0, which happens immediately if u < r_base.
- No chattering: the capacity only *matters* when the edge is the bottleneck, which at B = 0 holds u = r_base and dB/dt = 0. Implementation rule: at B = 0 and u_at_burst ≥ r_base, capacity is r_base; otherwise r_burst. Re-evaluated at every rate recomputation.
- **Fresh bucket at launch: B = B_max.** Each new instance, including every replacement, is new hardware with a new allowance (AWS: "receives the maximum number of network I/O credits at launch", S6). Warm-start instances at t = 0 also start full; **this is an assumption** (optimistic for long-lived ones), option `initial_fill = 1.0` (default) | x.
- Sub-caps (IP/RDMA) and single-flow limits stay as they are. Only the NIC **total** edges carry buckets, matching the current schedule.

## C2. Parameters

B_max = (r_burst − r_base) × D, where D is the documented full-burst duration from full.

| Type | base / burst (Gbps) | D = 5 min | D = 60 min |
|---|---|---|---|
| g6e.xlarge | 2.5 / 20 | 17.5 × 300 = 5,250 Gbit ≈ 656 GB | 7.9 TB |
| g6e.2xlarge | 5 / 20 | 4,500 Gbit ≈ 563 GB | 6.75 TB |

- **Default: D = 300 s, a labelled assumption** (the low end of the documented 5–60 min range, as `aws.toml` uses today), per direction. AWS documents separate directional buckets, full credits at launch and best-effort burst (S6); the duration at peak is not documented per type.
- **Sensitivity:** D ∈ {300, 1800, 3600}. A per-type measured value can replace D. The best published measurement is Uta et al., NSDI 2020 (S14), on c5.xlarge: burst ~10 Gbps for "approximately ten minutes of full-speed transfer", then ~1 Gbps, refill ~1 Gbit token/s, and at the cap "transmission at the capped rate is sufficient to keep it from filling back up" (consistent with accrual = baseline − usage). That implies B_max ≈ 9 Gbps × 600 s ≈ 5,400 Gbit for c5.xlarge, about the same as our D = 300 s default for g6e.xlarge (5,250 Gbit), a numerical coincidence that **does not calibrate g6e** (different type, generation and year). No g6e/g7e measurement exists. The per-type .tb data in the Uta dataset could refine this (W0).
- **Consequence, stated up front:** a 16 GB 8B-model weight load (the only model fitting one L40S) uses ~2.4% of the default bucket. **Weight loads alone never deplete it.** The bucket matters only for sustained traffic on burstable types: P/D hand-offs (TCP, 5 Gbps single flow) and decode migrations during storms on g6e.xlarge/2xlarge. The current "burst for D from launch" schedule is therefore wrong in two ways. It *removes* burst from long-lived instances that never used it, and it *grants* burst to a hand-off-saturated instance that would have drained the bucket. The bucket is the better model; it becomes the planner's choice for new specs once gates R2a and R6 pass (D6).

## C3. Implementation: IL patch 18 (bucket edges in `Flows`; rev. 3 event rules)

**State per bucket edge:** `Bucket { level, max, base, burst, mode: Burst | Base, resume_at, lazy: (level_at, t_at, u) }`. **Mode changes only on the bucket level, only at the processing step of an instant (step 2 below), never inside `ensure_rates` and never on the allocated rate u.** Between instants, capacities are fixed (cap = `burst` in Burst, `base` in Base), so each allocation is one max-min fill and is feasible by construction.

**Processing order at an instant t (frozen; also used by projections):**
1. **Integrate** every edge to t from moved bytes: `level += base·dt − M`, clamped to [0, max], where M counts bytes credited to flows crossing the edge, including flows whose latency expired inside the interval (from that instant) and flows that completed or were cancelled inside it (up to that instant). Idle edges refill at `base`. Integration never crosses a pending boundary: see "time-moving entry points".
2. **Apply due transitions**, in edge-id order, from levels only: Burst → Base at `level = 0`; Base → Burst if `level ≥ resume_at`. An **already-due resume** (the level crossed `resume_at` while the edge was idle, or exactly at t) is applied here, with no separate event. Every transition marks rates dirty.
3. Remove completed and cancelled flows; admit new flows and flows whose latency expired at t.
4. **Allocate once** with the capacities fixed by the modes (`ensure_rates`).
5. **Next boundary** = min over: completions, latency expiries, depletions (Burst with u > base: `level / (u − base)`), resumes (Base with u < base and at least one flow on the edge: `(resume_at − level) / (base − u)`). Idle edges schedule no resume; step 2 re-evaluates them at the next instant.

Because transitions depend only on levels, and levels do not change within an instant, step 4 cannot make another transition due at the same t: there is no same-instant cascade and no iteration.

- **Time-moving entry points (rev. 4).** Every `Flows` method that moves its clock, `advance`, `drain_to`, and the `submit`, `cancel`, `set_capacity`, `set_bucket` paths that call `drain_to` today (`flows.rs:521`), goes through one internal `step_until(target)`: while the earliest boundary b (completion, latency expiry, depletion, resume) is ≤ target, integrate to b and run steps 2–5 at b; then integrate to target. A completion found at an intermediate boundary keeps its exact time and is queued for its owner (the existing per-owner queue), delivered by the next `advance`. No path integrates across a boundary with a stale allocation.
- **Live scheduling.** `next_completion_delay` returns the earliest of completion, latency expiry and **bucket boundary**, so the engine's flow wake-up (`engine.rs:3008`) lands on every rate-changing boundary.
- **Sub-tick boundaries (rev. 5).** τ = `Flows::done_eps()` (the clock resolution at the current time, ≥ 1e-12 s; `flows.rs:491`). `step_until` always steps at the exact boundary b, however close, so single-call `advance`, incremental `advance` and `project_admission_at` agree exactly. Only `next_completion_delay` floors its return at τ, so the engine never schedules a wake-up at delay 0.
- **Thresholds (rev. 4).** Depletion fires at zero bytes. At its scheduled instant the level snaps to zero to absorb clock rounding. The resume threshold is `min(max, (burst − base) × 1 s)`. A threshold of at most one byte installs a fixed base cap. After a resume, a Burst episode consumes at least `resume_at` extra bytes before depleting again. At full use this takes at least 1 s when max ≥ (burst − base) × 1 s. For smaller buckets it takes max / (burst − base), and the bucket must refill completely before resuming.
- **`advance` fast path.** The fast path (`flows.rs:294`) skips byte integration and today guards only `next_done_at`. It gains the guard `next_bucket_at > now` (earliest depletion or resume of any bucket edge). While both hold, bucket levels need no work: each bucket stores (level_at, t_at, u) and its level is a lazy linear function of time, materialized by `step_until`.
- **Invariant:** in Base mode the delivered aggregate on the edge is ≤ base at every instant (tested with several flows and a second bottleneck).
- **Projections use the same event logic.** `project_completions`, `project_admission` and `project_admission_at` (`flows.rs:902–990`; called by the migration admission path, `graph.rs:2509`) run `step_until` on a read-only copy of the flow state, bucket boundaries included, so they equal an `advance` without new arrivals: successive TX then RX depletion, latency expiries, completions that shift bottlenecks and queued admissions. **Kill-deadline admission uses these projections.** No proportional shortcut or separate bound.
- **Read-only snapshot.** `bucket_level_at(edge, t)` evaluates the lazy level without mutating state; outputs use it.
- **Replacement and NIC reuse.** `set_bucket` always installs a full (× `initial_fill`) bucket; a reused edge slot is reset. Once a bucket has been installed, latency remains outside bandwidth allocation for the life of the flow graph, including after the final bucket is removed.

- **Driver:** `start_running` calls `set_bucket` instead of `set_edge_capacity` + the `C_NIC` event when `nic_burst_model = "bucket"`. The `C_NIC` path stays for `"schedule"`.
- **Config:** run.v2 has **no** `nic_burst_model`; it always means `schedule`, **including on burstable types**. run.v3 requires the key whenever a burstable type is in the catalog. `burst_s` keeps its meaning as D, defining `max`. `bucket_initial_fill = 1.0`.
- **Tests (R2a; all must pass before R6 wiring):** **one `advance` call across ≥ 3 boundaries (TX depletion, RX depletion, resume) equals incremental `advance`s at each boundary and equals `project_admission_at` at the same clock** (completion times and per-edge levels); `submit`/`cancel`/`set_capacity` called after a boundary has passed (step_until crosses it); `next_completion_delay` returning a bucket boundary; exact zero depletion and `max ≤ 1 byte` (no bucket installed); the analytic cases of §C5.1; a shared destination RX edge carrying a weight load and a migration, with one flow completing and one cancelled exactly at depletion; the sub-tick boundary (level just above zero at an allocation); an already-due resume after idle refill; `max < (burst − base) × 1 s`; the fast path not skipping a bucket boundary (an `advance` just before and just after); NIC slot reuse; and the projection tests `project_completions_matches_the_simulation_without_arrivals` and `project_admission_at_a_later_clock_matches_an_advance_there` extended with buckets (successive TX/RX depletion, latency expiry, a bottleneck shift at a completion, queued admissions), plus a deadline case where a peak-rate estimate would admit and the projection rejects; bit-identity of every existing flows test without buckets.
- **Determinism:** buckets depend only on the flows. The goldens use p5 (not burstable), so **no golden moves**; the `legacy_g6e_schedule` fixture pins the run.v2 meaning (§4.4).

## C4. Interactions

- **Within an instance's life:** a weight load at launch draws from a full bucket, and the bucket refills while serving. A P/D prefill instance on g6e.xlarge sending hand-offs at > 2.5 Gbps sustained drains it in ~656 GB / (u − 2.5 Gbps), e.g. ~7 min at 15 Gbps. After that, hand-offs run at baseline, the TTFT effect the `handoff-sanity` run saw at 5 Gbps but now arriving *later*.
- **Across replacements:** every replacement starts full. A storm that replaces many instances gives each new one a full bucket. The storm's contention is at the weight source and shared stores, not the buckets.
- **Eviction storms with migration:** migrations from noticed instances draw on the *source's* tx bucket and the *destination's* rx bucket. A destination that has absorbed many migrations may be at baseline when the next storm hits. This is the one place the bucket plausibly changes F4 numbers, on burstable types only.
- **EBS burst** (S6, `ac.txt`): g6e.xlarge EBS 125/625 MB/s, g6e.2xlarge and g7e.2xlarge 250/625 MB/s, documented as "maximum performance for 30 minutes at least once every 24 hours, after which they revert to their baseline performance" (S6). gp3 volumes "do not use burst performance"; gp2 is a documented token bucket (5.4 M I/O credits, full at creation, refill 3 credits/GiB/s; S15), a template for the bucket schema. This matters only if weights load from EBS: 16 GB at 625 MB/s ≈ 26 s vs 128 s at 125 MB/s (the `ac.txt` EBS table is in Mbps: 1000/5000 for g6e.xlarge, 2000/5000 for g6e.2xlarge and g7e.2xlarge, i.e. 125/625 and 250/625 MB/s). A fresh volume restored from a snapshot is lazily hydrated from S3, slower still unless Fast Snapshot Restore ($0.75 per DSU-hour) or a provisioned initialization rate (100–300 MiB/s, $0.0036/GB) is paid for (S4). At 300 MiB/s a 140 GB volume takes ≈ 8 min to initialize. Model as an optional weight source `kind = "ebs"` with its own bucket (the same `Bucket`, on the weight-source client edge, B_max = (625 − 125) MB/s × 1800 s = 900 GB, so effectively "burst for the first 30 min"). Sensitivity only. The default weight source stays S3 streaming.

## C5. Validation check (proposed)

1. **Unit (IL):** analytic cases: one flow at r_burst until B = 0, then r_base; the depletion time equals B_max / (r_burst − r_base) to 1e-9; refill under idle; two flows sharing; a bottleneck elsewhere (no depletion at u < r_base).
2. **Equivalence:** with the bucket on and a single weight load at launch (≪ max), the flow timings equal the legacy schedule with `burst_s = ∞` (both burst throughout).
3. **External (optional, owner-run, a few dollars):** on one g6e.xlarge, `iperf3 -P 8` to a sustained peer for 90 min. Record the ENA `bw_out_allowance_exceeded` counter (`ethtool -S`) and the throughput every 1 s. Fit B_max and refill, and compare with D = 5–60 min. Record the result in `data/lifecycle/` with the evidence class "measured". This is the only way to replace the documented 5–60 min range with a measured D for g6e.
4. **End to end (R6):** P/D on g6e.xlarge with sustained hand-offs, a storm with migrations onto a shared destination, and replacement weight loads; check depletion times against §C2 by hand and that the reconciliation invariant holds.

---

# Part 4. Ids, outputs, planner, goldens (all parts)

## 4.0 Identity and reuse contract (rev. 5; gate G-ID)

Three projections, **frozen jointly** with the planner's reuse checks.

- **Rust is the only producer of ids and of R.** `spotlab-run identity <run.toml>` prints `{run_id, env_id, candidate_id, inputs, r}` without simulating (`r` is R itself, §4.0.2). `spotlab-run identity --batch` reads JSON lines `{"path": …}` or `{"text": …, "base": …}` on stdin and writes one result line per input line, in order, with input hashes cached per process. The planner calls it once per plan invocation, not once per run.
- **Python never re-derives defaults.** `tools/planner` does two things only: it computes input content ids (§4.0.1; needed for the resume check), and it recomputes `id_of(canonical_json(r))` from the printed `r` as a parity check, using today's `ids.py` writer. The rules of §4.0.2 keep R free of null and non-finite numbers, so that writer needs no change.
- **Shared fixture:** `spotlab/tests/fixtures/ids_v3.json`, rebuilt in rev. 5 (§4.0.5). It holds the vector definitions and expected relations, plus the framing and canonical-form vectors with their expected hashes. ID0 adds the expected id values and wires the fixture into `cargo test` and `pytest`, as `keyhash_vectors.json` is today.

### 4.0.1 Input references and content ids

In run.v3, every input is an `InputRef { path, sha256 }` written by the planner, e.g. `provider = { path = "providers/aws.toml", sha256 = "<64 hex>" }`. Every path-valued field of the v3 config struct has type `InputRef`, and the field's type fixes its **kind**:

| Kind | Content id (`sha256`: 64 lowercase hex characters) |
|---|---|
| `file` | sha256 of the file's bytes |
| `file+sidecar` | sha256 of the UTF-8 bytes `"spotlab.inputref.v1\nfile\0" + H(file) + "\nsidecar\0" + H(sidecar) + "\n"`, where H(x) is the lowercase hex sha256 of x's bytes and the sidecar is the loader's implicit `<stem>.meta.json` |
| `dir` | sha256 of the UTF-8 bytes `"spotlab.dirmanifest.v1\n"` followed by one line `relpath + "\0" + H(file) + "\n"` per regular file, the lines sorted by the UTF-8 bytes of `relpath` |

- **Framing** makes the boundary between parts unambiguous: (file "ab", sidecar "c") and (file "a", sidecar "bc") get different ids (a fixture vector).
- **Directory rules:**
  - `relpath` is relative to the directory root: `/`-separated, valid UTF-8, with no `.` or `..` component.
  - Every regular file at any depth is included, hidden files too. Directories count only through their files, so empty directories are ignored.
  - A symlink, a non-regular file or a non-UTF-8 name anywhere in the tree is an error (`input_not_regular: <relpath>`). The pinned `data/vendor/aisim_data_cache/systems` has 6,634 regular files (508 MB) and no symlinks.
- Files are hashed as bytes, with no newline or encoding normalization.
- Rust (`spotlab-core`, `sha2`) and Python (`hashlib`) implement these three functions. The fixture's `framing_vectors` (literal bytes, expected hashes) pin parity.

**Verification at load.** The loader computes the content id of every input it reads and fails on a mismatch (`input_digest_mismatch: <field>`); `spotlab-run identity` performs the same check.
- **A `dir` input is verified over its full manifest,** before the AISim engine is built (`build/engine.rs:31`). The result is cached per process by resolved path, so roles sharing one `systems` tree hash it once. The cost is about 1–2 s per run for the 508 MB tree. It is accepted, and there is **no persistent cache**: a stale cache would defeat the check.
- **Rev. 4's verifying reader is dropped.** Pinned `aisim-core` takes a `&Path` (`pricer.rs:40`) and offers no reader hook, and the full-manifest check makes the reader unnecessary.
- **Consequence:** an edit to **any** file under `systems`, opened by the pricer or not, changes the content id and therefore `run_id`. A plan made before the edit is refused at resume (`plan_stale`), and a run launched anyway fails at load.

**Referenced inputs, from the loader audit (complete for run.v2's loader as of `e44219f`; confirmed by the round-4 review):**

| Config field (v2 / v3) | Read at | Kind in v3 |
|---|---|---|
| `provider` | `build/fleet.rs:9` | file |
| `engine.model` | `build/mod.rs:111` (`load_model`) | file |
| `engine.hardware`, `engine.prefill.hardware`, `engine.decode.hardware` when the value ends in `.toml` | `build/hardware.rs:114` (`resolve_hardware`) | **migrated:** v3 splits the string into `hardware = "auto" \| "<IL catalog name>"` (a value; the catalog is code) and `hardware_file` (file). A `.toml` string in `hardware` is rejected in v3 |
| `engine.spec`, `engine.prefill.spec`, `engine.decode.spec` | `build/engine.rs:37`, `pricer.rs:48` (read as bytes) | file |
| `engine.systems`, `engine.prefill.systems`, `engine.decode.systems` | `pricer.rs:48` (a root the AISim pricer opens files under, chosen by the spec's content) | dir |
| `workload.file` | `build/workload.rs:23/81` | file+sidecar (`<stem>.meta.json`, `workload/sources/mod.rs` `meta_path`) |
| `environment.process.file` (single-file shorthand) | `build/env.rs:255`, `env/trace.rs:132` | file+sidecar (`meta_path_for`) |
| `environment.process.files[].file` (multi-file) | same | file+sidecar, one per entry, in entry order |
| `environment.process.fit` | `build/env.rs:304` | file |
| `environment.process.age_file` | `build/env.rs:73` and `:111` | file |
| `[pricing]` rows / `.meta.json` / `.coverage.json` (new) | R1 | three separate `file` refs (no implicit sidecar) |
| `price_cap.market_series` rows / meta / coverage (new) | R5a | three separate `file` refs |
| `reservations.offerings` (new) | R-RES | file |

- `[engine.prefill]` / `[engine.decode]` are the per-role override tables (`EnginePins`, `config.rs:559`).
- **`hardware` vs `hardware_file` (rev. 5).**
  - Within one table (`[engine]`, `[engine.prefill]` or `[engine.decode]`), the two keys are mutually exclusive: both set is a `config_error`.
  - Role resolution extends `EngineConfig::for_role` (`config.rs:602`). If `[engine.<role>]` sets either key, it replaces **both** inherited `[engine]` keys. Otherwise the role inherits whichever key `[engine]` sets, and if neither table sets one, it is an error.
  - R records only the per-role result: `{"auto": true}`, `{"catalog": "<name>"}` or `{"file": <InputRef>}`. An `[engine]` key that every role overrides enters no id (a fixture non-mutation).
- **Not inputs:** the environment variables `SPOTLAB_FF_STEP_LOG`, `SPOTLAB_FF_PASS_LOG`, `SPOTLAB_FF_TRACE_PREEMPT` and `INFERENCE_LAB_DUMP_AT` (diagnostic output only; ID0 tests that outputs are identical with and without them), and `SPOTLAB_TEST_*` (tests only). Code identity (binary commits, IL patches) stays out of the ids and is recorded in the manifest `commits`.
- **Closure rule.** The v3 config structs keep `deny_unknown_fields`, and any new file-valued field must be an `InputRef`. The type system therefore enforces the table; this list documents it.
- **Remaining string-path readers (ID0 scope).** Code that reads path-valued config keys as strings must accept `InputRef` tables:
  - `spotlab-refstats` (`build/env.rs:46`) and its caller `plan/run_config.py:111–117`;
  - `runner.py:700`, which copies `provider` from the executed TOML.
- **Availability v4 (future).** `environment.unavailable.params` + `params_sha256` (`plan/cells.py:138–145`) becomes one `InputRef` (kind `file`) when it reaches `config.rs`.

### 4.0.2 R and its canonical form

R is the complete resolved semantic config. One Rust function produces it, `RunConfig::resolve(&self, base) -> Resolved`, and it calls the same resolution code the build path uses, with no parallel table of defaults. After resolution, every `Option` left in `Resolved` means "absent", never "use the default".

| R part | Resolution |
|---|---|
| `schema`, `experiment`, `mode`, `rep`, `split`, `seed_base`, `zone` | serde defaults (`mode` = `failure_free`, `split` = `selection`, `rep` = `seed_base` = 0) |
| `pool_universe` | `pool_universe_of` (`build/fleet.rs:101`): when empty, the spot and on-demand pools of each role's type; deduplicated, as strings sorted by UTF-8 bytes |
| `provider` | InputRef |
| `engine` | `model` (InputRef); `router` and `decode_router` with their defaults (`kv_aware`, `kv_aware_decode`); `kv_link_bw` when set; `handoff_connector` when non-default (absent and `"nixl"` hash alike, so no pre-existing id moved); `roles.<role>` = `for_role(role)` (`config.rs:602`): hardware as above, `kv_blocks`, `spec`/`systems` InputRefs when set, and the merged scheduler parsed into IL `SchedulerConfig` and serialized with every IL default (`max_waiting` 0, `mix_prefill_with_decode` true, `overlap_schedule` false, …). ID0 derives `Serialize` for IL `SchedulerConfig` and `RouterConfig` (identity only, no behaviour change). The top-level `[engine]` per-role keys do not appear, only their per-role effect |
| `workload` | `file` (file+sidecar), `form`, `composition` with its op's defaults (splice: `random_offset = true`, `ns_mode = "per_copy"`), `fixed_concurrency` when set |
| `windows`, `slo[]`, `timeouts` | typed, defaults materialized (`tpot_max_s`, `max_gap_g_s`, `t_abandon_s`, `t_gap_s` = +∞; `q_min` = 0; `b_s_per_input_token` = 0) |
| `candidate` | the `candidate.v3` object (§4.0.3) |
| `survival_seed_base` | `[policy] survival_seed_base`, default `seed_base` (`build/workload.rs:60`). It is part of R, **not** of `candidate.v3` |
| `lifecycle`, `network`, `environment`, `runs`, `pair` | typed, with serde defaults; process inputs as InputRefs; `pair` only when present |
| later WPs: `pricing`, `price_cap`, `reservations`, `commitments`, `extras`, `t0_utc`, `nic_burst_model` | each WP adds its resolved block and runs its vectors (fixture `later_wp_vectors`) |

**Canonical form.** The writer is unchanged: `canonical_json` (`manifest.rs:12`, `ids.py`) with sorted keys, compact output and today's float format. R is serialized under five rules:
1. **InputRef** → `{"kind": "file" | "file+sidecar" | "dir", "sha256": "<hex>"}`. The path never appears in R. Input paths are the whole `NON_SEMANTIC` list.
2. **`Option::None`** → the key is omitted. R contains no JSON null. Python's `canonical_json` keeps raising on `None` as a guard.
3. **Non-finite floats:** +∞ → the string `"inf"`, −∞ → `"-inf"`. Rust applies a `serialize_with` on every `f64` of `Resolved`, and `FloatOrInf`/`CountOrInf` resolve to the same values, so a TOML `inf` literal, the string `"inf"` and an omitted infinite default all give `"inf"`. NaN is rejected at load (`config_error: <field> is NaN`). `-0.0` becomes `0.0`. A float field always serializes as a float, so TOML `90` and `90.0` both give `90.0`; an integer field always serializes as an integer.
4. **Datetimes** (`t0_utc`, later WPs) → RFC 3339 UTC strings `YYYY-MM-DDTHH:MM:SS[.fff]Z`, with the fraction only when it is non-zero.
5. **Order.** Maps are sorted by key. Lists keep file order, except declared sets, which are sorted: `pool_universe`, `market_mix` entries and (later) reservation id lists. `process.files[]` keeps entry order, conservatively, because entry order may affect event ids.

### 4.0.3 Projections

| Projection | Contains | Excludes |
|---|---|---|
| `env_id` (scenario grouping) | from R: `environment`, `lifecycle`, `network` and the `provider` InputRef (today's four sections, now resolved), plus, from later WPs: the pricing **policy** (model, stat, window id, clock) **and the cell-level resolved rates** (`pool_constant`'s `[pricing] spot_usd_per_hour` table) and the price-file InputRefs; the `price_cap` block; reservation and commitment **policy** (product, term, fallback rule); `extras`; `nic_burst_model` | paths; rep fields and `t0_utc`; **candidate-specific** resolved amounts (reserved counts, commitment purchase $/h, per-candidate fees) |
| `candidate_id` (run.v3: the **`candidate.v3` projection**) | `policy`, `replace_at`, `migrate`, `variant`, `scheduler_profile`, `pd_ratio`, `multi_instance`, `roles.<role>` = {`instance_type`, `tp`, `ep`, `pp`, `dp_attention`, `replicas`, `replicas_per_instance`, `market_mix`}, per-role `spec` labels (`manifest.rs:40`), and (later) the candidate's resolved purchases | env and rep fields, `seed_base`, `survival_seed_base` |
| execution id (run.v3 `run_id`) | `id_of(canonical_json(R))` | input paths only |

**`candidate.v3` resolution rules:**
- **`policy`** = `RunConfig::policy_name()` (`config.rs:1481`). It is one field whichever section names it; a conflict between the sections stays a config error.
- **`replace_at`** is the resolved value for `drain`, `replay`, `migrate_all`, `jit_hybrid`, `admission_hybrid` and `oracle_admission` (default `"kill"`, `policy/mod.rs:58`). It is omitted for `overprovision_fallback`, which rejects the key.
- **`migrate`** is the full resolved `MigrateParams` (`RunConfig::migrate_params`, `config.rs:1491`; defaults at `policy/migrate.rs:107`: 1, `stop_and_copy`, 0.005, 1.0, 0.5, 2.0, 0.0) for **every** policy, whether the policy reads it or not. This is conservative: an unused non-default parameter separates two candidates, but no two different candidates ever merge.
- **`replicas_per_instance`** is resolved (default: the instance type's GPUs ÷ `tp`, from the provider file).
- **`market_mix`** (per role) has entries `{slot = "active" | "standby", market, reservation?, count}`. The v2-style keys are sugar for it:
  - active spot = `round_half_away(spot_fraction × n)`, where n is the role's packed active instance count (`build/fleet.rs:49`);
  - active on-demand = n − spot;
  - standby = `{slot = "standby", market = standby_market (default "spot"), count = standby}`.
  
  Entries with a zero count are dropped, and the rest are sorted by (slot, market, reservation), with "no reservation" first. An explicit mix equal to the resolution hashes identically. Giving `market_mix` together with `spot_fraction`, `standby` or `standby_market` in one role is a `config_error`. The `slot` field is the standby discriminator that rev. 4 lacked.
- **`survival_seed_base`** is excluded. It is in R, so a change to it changes `run_id`, while a change to `seed_base` never changes `candidate_id`.

**Default equivalence vs the legacy projection.**
- **run.v3:** an omitted default and an explicit one give the same value for all three ids. v3 candidate ids therefore differ from v2 ones by design. v2 and v3 runs never share a grouping key, and analyses already refuse mixed versions (§4.2).
- **run.v2 (legacy rule, unchanged):** `run_id` = `id_of(canonical_json(raw))`, the hash of the canonicalized parsed TOML values, paths included; `env_id` comes from the four raw sections, and `candidate_id` is the raw projection. The new features are rejected in run.v2.

### 4.0.4 Planner reuse (frozen with the ids; WP ID0)

- **Plan lines (v3).** `planner_key` = the v3 `run_id`. The line records `inputs` (field path → `{kind, sha256}`, from `identity`) and the paths as planned. `add()` deduplication (`plan/stages.py:121`) is unchanged, so it merges only runs with equal R, which includes equal input contents.
- **Plan lines (v2, rev. 5).** Keys are unchanged. The planner also records `inputs` at plan time (same field table, same framing). Plans written before ID0 have no `inputs`; the last merge bullet covers them.
- **Index entries.** Every entry records the `inputs` of the plan line it ran under, **whatever its status**: `ok`, `infeasible(…)`, `skipped` or failed. For a plan without `inputs`, the entry records the content ids the runner computed at invocation start. `run_id` keeps today's meaning: the manifest id for `ok`, and `None` for skipped (`runner.py:333`) and failed or infeasible entries (`runner.py:721`).
- **`is_done(line, entry)`** (`runner.py:224`) requires `entry.inputs == line.inputs`. For `status == "ok"` on a v3 line, it also requires `entry.run_id == line.planner_key`. A non-`ok` entry with matching inputs therefore stays done, as today, and is not retried on every resume. For a plan without `inputs`, `line.inputs` is the set of content ids computed at invocation start.
- **Resume re-hash.** Before anything is skipped or launched (`runner.py:799`), every distinct input of the plan is located exactly as the launch will locate it, and checked:
  1. Apply `relocate_paths`, the mapping `_relocate` applies to the executed run.toml.
  2. Resolve a relative path against the runner's root, as the launch does.
  3. Hash it with §4.0.1, cached per invocation by resolved path.
  4. Compare the result with the line's recorded content id.
  
  Any mismatch refuses the whole plan (`plan_stale: <field> <resolved path> changed since planning; re-plan`). The same check applies to v2 lines that carry `inputs`.
- **Execution.** The executed run.v3 file carries the InputRefs, with relocated paths and the planned digests. The binary verifies them at load (§4.0.1), which catches edits between the resume check and the launch.
- **Relocation.** `_restore_identity` (`runner.py:301`) keeps today's two steps:
  1. write the planned run.toml text back into the run directory;
  2. unrelocate the paths the manifest echoes (`relocation_map`).
  
  Both stay because `merge_runs` compares `run.toml` bytes and the manifest's echoed paths (`outputs.py` `compare_core`, `:159–205`). For v3, a third step checks that the manifest `run_id` equals `planner_key`. Relocation changes only paths, which are not in R, so a mismatch is an error (`relocation_changed_id`).
- **Merge** (`merge_runs`, `runner.py:449`) has three distinct cases:
  - **A v3 re-plan after an input edit.** The keys change with the content, so the shard's keys differ from the new plan's, and today's key-set check fails (`RunMergeError`, extra or missing keys). This is the expected error; no per-entry check is reached.
  - **Matching keys, different inputs.** This happens for v2, whose keys ignore content, and for a hand-edited or tampered v3 index. Every entry, whatever its status, must have `entry.inputs == line.inputs`, and an `ok` v3 entry must also have `entry.run_id == planner_key`. A violation is `RunMergeError: stale_entry <key> <field>`.
  - **Pre-ID0 v2 plans without `inputs`.** All merged entries that resolve one field to the same path must carry the same content id; otherwise `stale_entry: inconsistent <field> across shards`. This closes the v2 sharded-merge gap: two shards executed before and after a provider edit cannot merge silently.

### 4.0.5 Vectors (`ids_v3.json`, rev. 5)

**Bases are real runs.**
- `base.pd` is `spotlab/tests/golden/fixtures/pd.toml` (a P/D golden that parses and runs today), included verbatim. Its v3 form follows by a mechanical transform: `schema = "run.v3"`, and each path becomes an InputRef. Every other field is unchanged and was checked against `RunConfig` field by field (`config.rs:349`).
- `base.ec` is the `event_conditioned` golden, the only mode that accepts `[pair]` (`manifest.rs:133`).

**Variants** are op lists on a base:
- `trace`: decode on p5en.48xlarge (spot); a multi-file `trace` process over the two committed SkyPilot traces (`spotlab-core/tests/fixtures/env/`), mapped to the prefill and decode spot pools; per-role `hardware_file` (`catalog/hardware/h100.toml`, `h200.toml`).
- `aisim`: `engine.spec` and `engine.systems` on synthetic inputs, for identity only.

**Harness.** The harness copies every input into a temporary root by its repo-relative path, materializes the synthetic inputs from literal content, and substitutes `{{content_id}}` with the §4.0.1 id of the materialized input. Each vector is a list of ops on concrete TOML paths or input files, with no placeholders, and states its expected relation to `compare_to` (default: its base) for `run_id`, `env_id` and `candidate_id`, or an expected error.

**Sections:**
- **`id0_vectors`** (ID0 must pass all of them):
  - 31 mutations: window end; an SLO threshold and the TTFT slope; mode; rep; `seed_base`; `survival_seed_base`; split; `pool_universe`; `[pair]`; a timeout; `kv_blocks`; a scheduler key; artifacts level; workload content and its sidecar; provider content; lifecycle; discount; a `hardware_file` edit; one `process.files[]` file and its sidecar; spec content; any `systems` file edit and an added file; a non-default `[policy]` parameter, an infinite `lambda` and `replace_at`; a spot/on-demand change; a standby; the trace offset.
  - 15 non-mutations: relocating every input; explicit defaults in `[policy]`, `[candidate]` (`replace_at = "kill"` under `drain`), timeouts (a TOML `inf`), IL scheduler and elsewhere; the policy name moved between sections; integer vs float spelling; key order and comments; `pool_universe` equal to its default; an explicit `market_mix` equal to the resolution; an explicit standby market equal to its default; `lambda = "inf"` vs the TOML `inf` literal; a dead `[engine].hardware`; `survival_seed_base` = `seed_base`.
  - 6 expected errors: both hardware keys; NaN; `market_mix` with `spot_fraction`; a symlink under `systems`; a wrong digest; conflicting policy names.
- **`later_wp_vectors`**: each names its owning WP and the schema section it assumes (§A1.2, §A1.5, §A1.6, §A2.2, §A3.2, §A4, §C3). These are price rows, the price `.meta.json` sidecar and coverage, a `pool_constant` rate table, `t0_utc`, `price_cap`, a reservation date, binding or fallback, a reserved count, a commitment purchase, extras and `nic_burst_model`. The owning WP runs them; ID0 does not.
- **`planner_vectors`**: stale-success reuse; a re-plan-then-merge key-set error; a matching-key `stale_entry` (tampered v3 index, and a v2 re-plan); inconsistent pre-ID0 v2 shards; reuse of a non-`ok` entry; a relocated run that merges with an unrelocated shard; a re-hash that honours relocation; dedup; batch = single.
- **`grouping_vectors`**, **`legacy_vectors`** (every run.v2 id reproduces), **`framing_vectors`** and **`canonical_vectors`**, the last two with expected hashes computed for rev. 5.

## 4.1 `env_id` / `spec_hash` (superseded by §4.0)

Rev. 1 put all of `[pricing]` and `[[commitment]]` into `env_id` and relied on "omitted at default" keys plus an opt-in `provider_digest` beside a path. Rev. 2 fixed grouping but derived the execution id from a partial projection, so runs differing only in, e.g., window end or SLO could collide. Rev. 3 hashed the complete resolved config but listed inputs incompletely and left planner reuse unchecked. §4.0 (rev. 4) enumerates the inputs from the loader and freezes the reuse checks with the ids. Rev. 5 makes it implementable: framed content ids, full-manifest directory checks, R's canonical form, the `candidate.v3` rules and a fixture built from real golden runs.

## 4.2 Outputs v1 impact (additive only)

| Artifact | Change | Present when |
|---|---|---|
| `Bill` / `summary.bill` / `instances.jsonl` `bill` | `extras: { ebs, s3_requests, fixed, egress_nat }` | `[extras]` set |
| `summary.json` | `commitment: { fee, covered_credit, by_hour_n }`, `reservations: { fee, charge, fee_basis = "offering" \| "estimate", fallback_instances }`; `bill.total` includes each once | the feature set |
| `ts_fleet` | `cost_commitment_usd` (**signed**: commitment fees − credits, in the interval containing max(hour start, W.start)); `cost_reservation_usd` (§A2.2 booking: one row at max(W.start, start_utc) for `full_purchase`, by overlap for `allocated` and ODCR); `cost_extras_fixed_usd` | the respective feature set; schema id `ts_fleet.v2` (new columns only) |
| `ts_role` | `cost_extras_usd` (per-instance extras on the `final_bill_split` usage/settlement rule). **Not included in `cost_total_usd`**, which keeps its meaning: compute net of refunds (`outputs.rs:745`) | `[extras]` set; `ts_role.v2` |
| `ts_role` | `nic_tokens_min_frac` (min over the role's burstable NICs of `bucket_level_at` / max at interval end; null without buckets). **`ts_replica` stays v1** | buckets present; `ts_role.v2` |
| `final_bill_split` | **Stays v1.** It already delegates usage to `gross`, so price steps need no new rule. Signed end settlements (Azure round-down, refunds) are already in its contract | — |
| manifest `components.provider` | `pricing`, `reservations`, `commitments`, `extras`, `hazard_source`, `input_digests` keys | run.v3 with the feature set |

- `outputs.json` `files[...].schema` carries the new ids. `tools/common/outputs_schema.py` gains the v2 tables with v1 as a column subset, so readers accept both.
- **One total, each item counted once.** `bill.total` = Σ instance usage and settlement + transfer + extras + commitment fees − commitment credits + reservation fees. The reconciliation invariant becomes Σ `cost_total_usd` (ts_role, compute only) + Σ `transfer_usd` + Σ `cost_extras_usd` (ts_role) + Σ `cost_extras_fixed_usd` + Σ `cost_commitment_usd` + Σ `cost_reservation_usd` (ts_fleet) = `bill.total`, each term once. (Rev. 1 added the commitment net on both sides.)
- **Mixed versions.** Every run's index row records its per-file schema ids. Upgrading a run to v2 tables happens only by re-execution or backfill (burst.md §4a), never by rewriting files in place. Analysis loaders refuse to concatenate v1 and v2 of one table unless the caller asks explicitly for the common v1 column subset.
- Nothing changes at legacy settings: run.v2 runs write exactly today's files.

## 4.3 Planner impact

- `plan/cells.py`:
  - a `pricing` axis (`model`, `stat`, window id); per-rep starts are not an axis (§A1.6 draws them; the rev. 1/2 `trace_offset_s` sweep is removed);
  - resolution of `pool_constant` to per-pool $/h from the pinned, fully covered window;
  - `discount` stays a valid axis only with `model = "discount"`.
- **Dominance pruning (`search3.py:303`), two guards:**
  - **P3a, narrow legacy guard (cleared to start).** `apply_dominance` runs only on a **legacy-equivalent cell**: a positive allow-list of keys, all of which are legacy (pricing absent or `discount`; market mix absent or legacy-equivalent; no `price_cap`, reservations, commitments or extras; legacy availability and launch settings; one billing rule for all types in a provider.v2 file). Any other key, including a cap, a launch constraint or SKU-specific terms on a discount cell, disables pruning (logged `dominance_disabled`). The existing proof ("one discount per cell") covers exactly the allow-listed cells.
  - Outside that list pruning stays off until a static proof covers every relevant market, pool, time and operational constraint.
- **Rebill eligibility (P3c), per resolved cell, before sibling suppression.** Today `ff_rebill_groups(spec, feasible)` is called once before the cell loop (`plan/stages.py:138`), and its map drives both sibling suppression and the emitted `ff_siblings`. P3c keeps the candidate grouping (it depends only on candidates) but applies it **per resolved cell**: inside the loop, `rep_of_cell = ff_rep if rebill_eligible(cell) else {}`, and `ff_siblings` metadata is emitted only in eligible cells. Ineligible cells plan every failure-free sibling as a real run.
  - **`rebill_eligible(cell)` is tied to the rebiller's assumptions** (`ff_rebill.py:56`: type-level on-demand rates, one scalar discount, linear per-second billing): a positive allow-list, the same predicate as P3a's `legacy_equivalent(cell)`: pricing absent or `discount`; a provider.v2 file whose billing rule is `aws_linux_v1` (rounding up, per-second) for every type and with no SKU-specific terms; markets spot/on-demand only (no `market_mix` beyond the legacy form); no `price_cap`, reservations, commitments, extras, `max_runtime_s`; legacy availability and launch settings. A `discount` cell with provider-specific rounding (e.g. Azure round-down) is ineligible.
  - **Mixed-plan test:** a spec with one legacy `discount` cell and one `trace` cell over the same candidates. Expected: the legacy cell plans one failure-free run per serving group with `ff_siblings` listing the others; the trace cell plans every sibling as its own run with no `ff_siblings`; the total run count equals the formula; no planner key is shared across the two cells.
  - `pool_constant` is **not** eligible: the current rebiller (`ff_rebill.py:56`) derives rates from type-level on-demand prices and one discount, without the AZ-level exposure. With two AZs whose old-to-new ratios differ, a role-wide or daily ratio is wrong whenever their billed exposure weights differ, and even a correct total can misallocate daily cost. Eligibility needs a rebiller that uses the actual pool assignment and exposure, proven equal to real siblings.
  - A lossless rebill (instance timelines, the pinned series and a Python port of the billing rule with shared vectors) may later extend eligibility, but only after a real sibling matches it across a price step and a daily boundary.
- `feasibility.py`: `type_has_no_price` resolves per market. A Capacity-Block-only type is feasible in the `capacity_block` market only.
- `market_mix` candidate axis (spot / on_demand / capacity_block / odcr; committed on-demand is a commitment, not a market). v3 `spot_fraction` maps to it; an explicit mix equal to that resolution hashes identically (§4.0.3).
- Robustness alternatives gain the terms-only provider panel (§B0) and `pricing = ["discount:0.6"]`.

## 4.4 Goldens

The configuration of **existing fixtures** is run.v2:
- `discount` pricing;
- no commitments, reservations or extras;
- the **legacy schedule burst model, including on burstable types** (run.v2 has no `nic_burst_model`; §C3). No fixture installs a bucket;
- ids as today: `run_id` = the hash of the canonicalized parsed TOML values (`manifest.rs:88`).

**All 13 goldens stay byte-identical** (they are run.v2). New goldens: `legacy_g6e_schedule` (run.v2, burstable g6e.xlarge, no key → schedule; pins the legacy meaning, R6), `g6e_bucket_pd` (run.v3, P/D hand-offs draining a bucket), `trace_price` (price steps inside lifetimes, the 09:59:40 refund case), `commitment_sp` (the $115 three-product vector and the $100/$60 case), `reservation_cb` (over-capacity fallback, unused purchase, 13 h on a 24 h block) and `price_cap_precedence` (a capacity notice inside a price notice, Spot Plus refund by cause).

---

# Part 5. Work packages (rev. 3 order, with gates)

Sizes: S ≤ 0.5 day, M ≈ 1 day, L ≈ 2–3 days of agent time. "R" = Rust core, "P" = Python. WPs in the same wave can run in parallel unless a dependency is listed.

| WP | Wave | Lang | Content | Depends on / gate | Size |
|---|---|---|---|---|---|
| **P1** Price data ingestion and evidence pinning — **merged** | 0 | P | adapters; rows + `.meta.json` + `.coverage.json` (schemas §3.2) | done; follow-ups per its merge note | M |
| **W0/P2** Provider evidence and launchability — **merged** | 0 | — / P | `docs/design/providers_audit.md`; F1–F8 folded into rev. 4; D-W0-1..3 open | done; AWS per-type SP/RI rates and normalization factors still open (P1 follow-up) | M |
| **P3a** Narrow legacy dominance guard — **cleared** | 0 | P | §4.3 allow-list (`legacy_equivalent(cell)`) | plan byte-identity for existing specs | S |
| **G-ID** Contract freeze | gate | — | §4.0 (inputs, content ids, R's canonical form, projections, planner reuse), §A1.2, §A1.6, §4.2; `ids_v3.json` (rev. 5); adversarial review. Round 4: all but §4.0 passed | reviewed doc + committed fixture | S |
| **ID0** Identity and loader foundation | 1 | R + P | run.v3 typed loader; `RunConfig::resolve` → R (§4.0.2; `Serialize` for IL `SchedulerConfig`/`RouterConfig`); framed content ids and full-manifest directory checks (§4.0.1); `spotlab-run identity` and `--batch`; Python hashing + parity check; planner reuse (§4.0.4); string-path readers (refstats, `run_config.py`, `runner.py:700`); `ids_v3.json` `id0_vectors`, `planner_vectors`, `framing_vectors`, `canonical_vectors`, legacy | G-ID. Prerequisite of every run.v3 producer (P3b, R1 integration, R-RES, R5a/b, R3, R4, R6) | M |
| **P3c** Planner rebill eligibility — **cleared (standalone)** | 0–1 | P | §4.3 per-resolved-cell eligibility (same predicate as P3a), applied before sibling suppression; analysis refusal | mixed-plan test; before any new-price planning (P3b) | S |
| **R1** Pricing trait and clocks | 1 | R | `PoolKey`-keyed `price_per_s`, `next_change_after`, `usage()` cuts, `PoolConstant`, `Trace` runtime; price vs age clock; **owns the `kill_cause` field and `refund.causes` plumbing** with today's producers (`capacity`, `user`). Independent clock vectors and legacy cause plumbing may start now; run.v3 integration needs ID0 | §A1.3a vectors | M |
| **R2a** IL bucket event rules — **cleared (round 4)** | 1 | R | §C3 steps 1–5, fast-path guard, projections, inside IL `Flows` (not wired) | §C3 test list; **must pass before R6** | L |
| **P3b** Planner trace start selection | 2 | P | admissible start set, coverage errors, `pool_constant` window checks, `market_mix` resolution | ID0, P3c, P1 coverage files | M |
| **R-RES** Reservation inventory, admission and fee booking | 2 | R + P | §A2.2 inventory, kinds, pending ownership, half-open admission, fallback; **owner of reservation fees** (booking + `ts_fleet.cost_reservation_usd`); planner interval check | ID0; §A2.2 tests | M |
| **R5a** Market series, price gate, price events | 2 | R | §A1.5 `MarketSeries`, gate composition, fulfilment recheck, cancellation, cap-wide targeting, precedence, event-id namespace; **adds the `price` and `max_runtime` cause producers** (on R1's plumbing) | ID0, R1; `price_cap_precedence` golden | M |
| **R3** Commitment settlement | 3 | R | usage items, eligibility, exact and size-flexible RI entitlement (smallest size first), sequential SP allocation with the rate tie-break, partial hours; ODCR stacking deferred | **ID0**, R1; the $115, $60 and two normalization-factor vectors | M |
| **R4** Extras and transfer paths | 3 | R | `Bill.extras`, EBS with its own volume lifecycle, S3 GETs, NAT, `weight_source.path`; `ts_role.cost_extras_usd` | ID0; §4.2 reconciliation | M |
| **R5b** provider.v3 runtime + TOMLs | 3 | R + P | generic billing ids, `rounding = "down"` with negative settlement, `max_runtime_s`; terms TOMLs for the terms-only panel; deployment TOMLs only for providers that passed W0 | R5a, W0/P2 | M |
| **R6** End-to-end bucket wiring and outputs | 3 | R | `set_bucket`, `nic_burst_model`, `ts_role.v2`/`ts_fleet.v2` | R2a tests green, ID0; §C5.4; goldens unchanged; new goldens | M |
| **P4** Analysis readers and checks | 4 | P | outputs_schema v2 + mixed-version refusal; reconciliation checks over the full §4.2 invariant; hazard_source labels | R3, R4, R-RES, R6 outputs | M |
| **F7-spec** Experiment specs | 4 | P | commit the F7-paired spec (cells, splits, arms, protocol constants) and the provider-panel spec (pinned reference SKU, pools, aliases, mapper parameters); record their `spec_hash` in Part 6 | before any F7 run is read | S |
| **F7-paired** Replay experiment | 4 | — | Part 6 frozen protocol | **R1 `Trace` runtime + P3b**, P3c, **F7-spec committed**, P4 readers and reconciliation checks | M |
| **G** Independent review of the integrated batch | 4 | — | semantic merge review (AGENTS.md rule 2) | last | M |

Held until G-ID: ID0 and everything that depends on it. R2a is cleared (round 4 passed §C3) against its own tests only; R6 waits for those tests.

# Part 6. Experiment plan

| Piece | Enables | Figure |
|---|---|---|
| D1 per-pool prices; **F7-paired** | Frozen protocol below. Arms: `trace` (T), start-averaged `pool_constant` (C_sa, the decision control; uniform reference exposure, §A1.6), calendar `pool_constant` (C_cal, reported only), global `discount` (reported only); same cells, candidates, reps and `t0_utc` | F1, F2 (robustness), F7 |
| Spot trace replay (F6) | Joint price–eviction replay only with overlapping timestamps and aligned AZ-id identities; with today's data it is an independent overlay, labelled | F6 |
| Commitments and reservations | "Committed on-demand base vs spot + recovery" break-even (`purchase = "new"`, 1-yr, u = 1.0; sensitivities u = 0.5 and `existing_spare`); Capacity Block as a third market line with `full_purchase` for one-off jobs and `allocated` for a prepaid deployment | F1 (headline sensitivity), new F1b |
| Extras | All-in cost on small types (g6e.xlarge, g7e.2xlarge): does the 1-GPU shape advantage survive storage and IPv4 overheads? | F7 |
| Token bucket | P/D on g6e.xlarge/2xlarge: TTFT vs time since launch under sustained hand-offs; F4 storms with migration on burstable types, bucket vs schedule vs sustained | F4 (network effects) |
| GCP / Azure / Nebius | **Terms-only:** one shared synthetic capacity scenario, calibrated once on the §B0 reference population at event time, shared pool/slot/event identities, AWS hardware/timing/network held fixed; regret and break-even along the notice ladder 0–30 s → 60 s → 120 s and the refund ladder; bracket points from Azure buckets (bounded buckets: both ends; 20+%: labelled assumption bracket) | F7, provider panel |
| Azure buckets | The only first-party eviction evidence outside AWS: annotate the F1 hazard axis with the constant-hazard equivalents of the bounded buckets (after the W0 population check) | F1 annotation |

### F7-paired protocol (frozen before any result is inspected)

The protocol is committed as an experiment file (its `spec_hash` recorded here) before any F7 run is read.

- **Cells:** the frozen F2 headline cell set (listed in the spec). Every cell counts; none is dropped after the fact.
- **Selection and evaluation.** In each arm X, the selected candidate is chosen on the **selection-split** reps priced under X by the tie rule below. Every selected candidate is evaluated on the **evaluation-split** reps priced under T. Selection and evaluation reps have different `t0_utc`.
- **Cost metric (ratio of sums).** For a candidate and a set of reps: cost = Σ cost_usd / Σ SLO-attaining requests over those reps. **Zero SLO successes** gives cost = +∞.
- **Estimand.** Per cell, with m = min over candidates of eval cost: regret_X = (eval cost of X's pick − m) / m. **Degenerate cases (frozen):** if m = +∞ (no candidate has an SLO success), regret_X = 0 and the cell is reported as degenerate (still counted); if X's pick has eval cost +∞ while m is finite, regret_X = 1 (capped, labelled); m = 0 cannot occur (every run bills instances) and is a planning-time assertion. Δ = mean over cells (equal weights) of (regret_C_sa − regret_T).
- **Resampling.** Paired bootstrap with the evaluation rep (one `t0_utc`, shared by all arms) as the unit, stratified by cell; the ratio-of-sums costs and the degenerate rules are recomputed per draw; 10,000 draws keyed by `keyed_uniform(seed_base, ["f7_boot", k])`; percentile 95% CI.
- **Top-1 tie rule (anchored to the minimum).** With m_sel = the minimum selection cost in the arm, the tied set is {c : cost(c) ≤ m_sel × 1.001}; the pick is the lowest `candidate_id` in it. If m_sel = +∞ every candidate is tied. A "top-1 change" is pick_T ≠ pick_C_sa.
- **10% denominator:** the number of cells in the frozen cell set.
- **Decision (materiality included).** Promote `trace` to the new-spec default iff (the lower 95% bound of Δ > 1 percentage point of cost) **or** (top-1 changes in ≥ 10% of cells **and** the mean eval-cost penalty of C_sa's pick in those cells, regret_C_sa − regret_T with the capped regrets above (so +∞ costs enter as 1), is ≥ 1%). Otherwise `pool_constant` (start-averaged for paired comparisons, calendar mean for new specs) stays.
- **Reported, not decisive:** T vs C_cal (level shift plus variation); T vs C_sa in failure-free runs (price variation with near-uniform exposure, the residual-exposure check of §A1.6); T vs `discount`.

---

# Part 7. Open questions (with defaults taken)

| # | Question | Default chosen |
|---|---|---|
| Q1 | What should new specs default to for spot prices? | **Rev. 2:** `pool_constant`, duration-weighted mean of the billed series over a pinned window. `trace` is a sensitivity until F7-paired decides by its pre-declared rule. `experiments/f1f2_v3_*.toml` keeps `discount` (run.v2, ids unchanged) |
| Q2 | Is the commitment a candidate axis or an environment axis? | Environment (sweep axis), resolved per candidate deterministically |
| Q3 | Capacity Block cost in a window shorter than the term? | `full_purchase` for one-off comparisons (headline); `allocated` (pro rata) labelled as a slice of a prepaid deployment |
| Q4 | Bucket size? | D = 300 s, **a labelled assumption** (the c5 measurement does not calibrate g6e); sweep 300/1800/3600; replace with a measurement if the owner runs §C5.3 |
| Q5 | Bucket full at launch for warm-start instances? | Yes (`initial_fill = 1.0`), **a labelled assumption**; 0.5 is a sensitivity |
| Q6 | Which providers to implement? | Azure (delete), GCP, Nebius, each gated on the W0 "modelled" checklist; CoreWeave deferred; price points for Lambda, RunPod, SF Compute. Owner decides (§B0) |
| Q7 | Non-AWS hazards? | Shared synthetic capacity scenarios calibrated once per scenario on the §B0 reference population (1-h selection probability at event time); Azure bounded buckets as bracket ends, 20+% as a labelled assumption bracket; GCP rate not used; always labelled `hazard_source` |
| Q8 | Make `provider_digest` mandatory? | Superseded: run.v3 replaces every input path by a verified content id in the complete resolved config (§4.0); run.v2 keeps its canonicalized-TOML ids with a planner-side content check on resume |
| Q10 | ODCR discount stacking (SP/RI on ODCR)? | Deferred; ODCR settles at on-demand list, labelled (§A3.2) |
| Q11 | D-W0-1: pull GCP 1-year price and 30-day preemption-share history? | **Not pulled** (the available gcloud credentials belong to agent-hub, AGENTS.md). With owner permission: one read-only `capacity-history` call per (type, region). Until then GCP uses the primary table as a `pool_constant` spot price |
| Q12 | D-W0-2: Azure Resource Graph eviction-rate and price rows? | None (no subscription). Azure uses generic bucket-edge targets and `pool_constant` retail spot meters; grade B. An owner subscription would settle audit F3 and F7 |
| Q13 | D-W0-3: long-running Nebius price collector? | Not started (credits; no request). The pinned 30-day snapshot suffices for paired F7 reps |
| Q9 | Model Azure deallocate and AWS stop/hibernate? | No (T2 `stop` action not implemented); delete/terminate only |

---

# R1. Rev. 1 changes (research of 2026-12-03 applied)

| # | Rev. 0 said | Rev. 1 says | Effect on a conclusion |
|---|---|---|---|
| 1 | AWS spot prices are smooth; in-run variation is noise; default `pool_constant` | Updates about every 6 h, ±30% within a month (p5 $20–37/h); billed at the start-of-UTC-hour price (S43, S44) | **Changed:** default for new specs is `trace` with UTC-hour quantization; a per-rep price offset key family is added |
| 2 | Azure eviction-rate period unknown | Per hour (portal, 7-day basis); 28 trailing days in Resource Graph (S11) | **Changed:** Azure becomes the best non-AWS hazard source (B+ → A−) and moves to first in the recommendation |
| 3 | GCP prices change at most every 30 days; GCP has a daily rate series (A−) | Prices change up to daily; the rate's denominator is all stops, not a hazard; an optional 120 s notice exists (S10, S34) | **Changed:** GCP is A for price, B+ for hazard; `quantize = "day"`; notice sensitivity 150 s |
| 4 | GCP first-minute rule uncertain | Confirmed for Spot (VM, GPU, local SSD) (S10) | Refund horizon 60 s fixed |
| 5 | Azure billing per second? | Per full minute, rounded down (S48) | New `rounding = "down"` billing option |
| 6 | Azure has no refund | True for Spot; **Spot Plus** (preview) has a first-hour refund and 30 s–2 min notice (S49) | New Azure sensitivity variant |
| 7 | Capacity Block terms and prices to verify | Confirmed terms; p5 $47.76/h (−13% vs on-demand), p5en and p6-b200 ≈ on-demand; SPs don't apply (S3) | The CB market stays a sensitivity. It is the guaranteed baseline only modestly below list on-demand |
| 8 | SPs exclude spot (believed) | Confirmed; SPs also exclude CBs; hourly, highest-savings-first, no carry-over (S45) | `spend_commitment` semantics confirmed |
| 9 | EBS throughput $0.04/MB/s-month | $0.06; per-second with a 60 s minimum confirmed (S4) | None (noise) |
| 10 | Cross-AZ $0.01 each way | Confirmed (S5) | Cross-zone P/D hand-offs are prohibitive (≈ $72/h at 1 GB/s): supports whole-replica-per-zone |
| 11 | RunPod is the neocloud (rev. 0 draft) | RunPod has no spot tier; Nebius replaces it (S20, S22) | Changed before rev. 0's commit; recorded here for completeness |

**Remaining UNVERIFIED** (none blocks a WP; each has a default):
- per-type SP rates (W0 pins them from the AWS price list);
- P5 RI and future-ODCR eligibility;
- GCP inter-zone price on the rendered page;
- GCS→VM same-region transfer being free;
- Azure bucket labels in Resource Graph;
- CoreWeave billing granularity;
- Nebius per-node InfiniBand;
- whether the SkyPilot catalog's history is a usable price series.

(Azure NCv6 GPU counts per size, listed here through rev. 4, are confirmed by S52: ¼, ½, 1 and 2 GPUs.)

---

# R2. Rev. 2 changes (Codex review of rev. 1, 2026-12-03)

| Area | Rev. 1 | Rev. 2 |
|---|---|---|
| New-spec spot price default | `trace` replay with a per-arm offset | **`pool_constant`, duration-weighted mean of the billed series**; `trace` is a sensitivity until F7-paired decides by a pre-declared rule |
| Bucket default | omitted `nic_burst_model` = bucket | run.v2 always `schedule`; run.v3 explicit; planner writes `bucket` only after R2a + R6 |
| Ids | all of `[pricing]`/`[[commitment]]` in `env_id`; opt-in `provider_digest` beside a path | §4.0: three projections, digests not paths, rep start and resolved purchases in the execution id, run.v3 projection-hashed `run_id`, shared Rust/Python vectors |
| Savings Plans | credit = C × (1 − rf) (double charge) | full list credit, budget decremented by discounted value, sequential RI → Instance SP → Compute SP |
| Reservations | post-run `slot_reservation` settlement, pro rata | driver `ReservationInventory`, slot binding, fallback, interval validation; `full_purchase` headline for one-off comparisons |
| PriceCap | crossing event only | full lifecycle; `kill_cause` carried into cause-aware refunds |
| Providers | Azure A−, GCP rate ranks pools, CoreWeave optional | terms-only comparisons on shared synthetic capacity; realized-loss calibration; Azure B+ with an open 20+% bracket; GCP rate unused; CoreWeave deferred; "modelled" checklist |
| IL bucket | allocation-dependent re-run rule | state-driven modes, positive-progress depletion/resume events, moved-byte integration, piecewise estimates |
| Outputs | commitment net counted twice; `final_bill_split.v2` | one total; `final_bill_split` stays v1; `ts_replica` stays v1; mixed-version refusal |
| ff_rebill / dominance | ∫p rebill; dominance on resolved prices | rebill only for constant prices; dominance disabled outside `discount` |
| WP order | R/P waves joined at R6/P3 | P1 and W0/P2 now; gate G-ID; reservations, PriceCap and dominance guard before settlement and runtime |

---

# Appendix A. Answers to the Codex review of rev. 1

Review: `/home/agent/logs/agent-hub/73e21f078acc41ecb87bb35c2df40966/1.reply.md`. "Accepted" means the finding is adopted as stated; "accepted, with a choice" names what rev. 2 chose where the review left it open.

## Verdict

| Review statement | Response |
|---|---|
| P1 and W0/P2 can start; hold trace pricing, commitments, provider runtime and IL patch 18 integration | Accepted. Status line and Part 5 mark P1 and W0/P2 startable now; the rest waits for gate G-ID |
| Keep F1/F2 v3 on legacy configuration | Accepted. They stay run.v2, `discount`, `schedule`, raw-TOML ids (§4.0 legacy rule) |
| Evaluate replay in paired F7 runs before making it the default | Accepted. Default changed to `pool_constant` (D1, Q1); F7-paired with a pre-declared rule decides (Part 6) |

## Critical

| # | Finding | Response | Where |
|---|---|---|---|
| C1 | SP double charge ($100 + $60 − $40 = $120) | Accepted. Credit the full list value of covered usage; decrement the hourly budget by the discounted value; the example now settles to $60 and is a test vector | A3.2, R3 tests, `commitment_sp` golden |
| C1 | Sequential allocation across SKUs and products | Accepted: RI → EC2 Instance SP → Compute SP on residual usage, savings % descending, ties by SKU name then instance id | A3.2 |
| C1 | UTC-hour budget and partial first/last hours | Accepted, with a choice: budget and fee prorated by in-window fraction; only in-window usage eligible; labelled approximation; settled in the interval containing max(h, W.start) | A3.2, §4.2 |
| C1 | `cover_base` is a purchase scenario | Accepted: `purchase = "new"` (1-yr, utilization 1.0, 0.5 sensitivity) vs `"existing_spare"` (sunk fee), reported separately; policy in `env_id`, dollars in the execution id | A3.2, §4.0 |
| C2 | Reservations must constrain launches | Accepted. Driver `ReservationInventory`: binding to a reservation id, concurrent slot enforcement across roles and replacements, `reservation_fallback` priced separately | A2.2, WP R-RES |
| C2 | Validate the whole use interval incl. warm-up | Accepted: [first launch incl. pending/boot/warm-up, window end + drain] ⊂ [start, end − 30 min] (60 for UltraServers); planner error plus driver assertion | A2.1, A2.2 |
| C2 | Pro rata books 54% for 13 h of a 24 h purchase | Accepted: `full_purchase` is the headline for one-off comparisons; `allocated` is labelled as a slice of a prepaid deployment | A2.2, Q3, Part 6 |
| C2 | p5e absent from N. Virginia; UltraServer tail | Accepted: p5e priced only where a pinned regional table lists it (P1); UltraServer usable end = end − 60 min | A2.1 |
| C3 | Per-rep offsets and per-candidate dollars in `env_id` split cells | Accepted. Rep `t0_utc` and resolved purchases move to the execution id | §4.0 |
| C3 | Raw-TOML `run_id` + digest-beside-path is relocation-unsound; same-path edits | Accepted. run.v3 `run_id` = hash of a canonical projection with digests and no paths; load-time digest verification; run.v2 unchanged, with a planner-side digest check on resume | §4.0 |
| C3 | Omitted `nic_burst_model` = bucket changes legacy runs | Accepted. run.v2 always means `schedule`; run.v3 requires the key; legacy burstable fixture added | C3, §4.4, D6 |
| C3 | Freeze projections jointly; market choice in `candidate_id`; digest sidecar (clock, AZ map) | Accepted: Rust authoritative, Python mirror, shared `ids_v3.json`; `market_mix` in `candidate_id` (v3 `spot_fraction` maps to it); sidecar sha256 in `env_id` | §4.0, A1.2 |
| C3 | Tests for relocation, same-path mutation, grouping; p5 fixtures don't exercise burst | Accepted: G-ID test list; `legacy_g6e_schedule` golden | §4.0, §4.4 |

## Major

| # | Finding | Response | Where |
|---|---|---|---|
| M4 | Price clock ≠ refund age clock; 09:59:40 → 10:00:15 case; user counterpart; post-window refund | Accepted; all three are R1 test vectors | A1.3a |
| M4 | Top-up pricing is a convention | Accepted: top-up priced at the rate in force at `running_at`, stated as a modelling convention | A1.3a |
| M4 | One absolute UTC start per paired rep from a common admissible interval | Accepted: `t0_utc = I.lo + u·len(I)` over the intersection for all arms, pools and horizons; per-arm offsets removed | A1.6 |
| M4 | Predecessor at the opening hour, coverage/gap checks, consistent AZ-ID mapping, missing/stale → fail | Accepted: four planning errors; gap limit 24 h for AWS; AZ map digested | A1.6, A1.4 |
| M4 | Duration-weighted control on the same billed series | Accepted, and promoted to the new-spec default | A1.3, D1 |
| M4 | c_A and c_F on the same selection information; disjoint held-out blocks | Accepted | A1.6 |
| M4 | F6 needs overlapping timestamps and aligned pool ids | Accepted: with current data F6 is an independent overlay, labelled | A1.6, Part 6 |
| M4 | A range and update count don't establish paired-cost distributions | Accepted: A0 verdict changed to "unknown until F7" | A0 |
| M5 | PriceCap: launch eligibility, retry, clearing, clock, notice, simultaneous events | Accepted, each defined; the trigger uses the market series, billing the billed series | A1.5 |
| M5 | Preserve cause through billing | Accepted: `kill_cause`; refund rules list eligible causes (AWS capacity+price; GCP capacity only, `max_runtime` not refundable; Azure Spot Plus capacity only) | A1.5, B1, B4 |
| M5 | GCP 120 s + ≤ 30 s best effort; 150 s is an upper bound | Accepted: 120 s default with the option, 150 s sensitivity; without it ≤ 30 s, 0 s sensitivity | B0, B1 |
| M5 | GCP prices regional, midnight Pacific, gaps; effective intervals; no GPU SKUs on bundled VM rates | Accepted | B0, B1, P1 |
| M6 | Azure −24 ln(1−p) is a constant-hazard equivalent only; check RG rows/population | Accepted: wording narrowed, W0 checks the population; Azure regraded A− → B+ | B0, B2 |
| M6 | 20+% has no midpoint | Accepted: a labelled assumption bracket p ∈ {0.2, 0.4, 0.6}; no midpoint anywhere | B0, B2, Q7 |
| M6 | Calibrate the borrowed process to realized 1-h instance loss after victim mapping | Accepted | B0, Part 6, Q7 |
| M6 | GCP stop share can reverse rankings; SkyServe availability ≠ hazard | Accepted: GCP rate dropped from ranking; SkyServe numbers motivate, never calibrate | B0 |
| M6 | Terms-only comparisons; launchable SKU, timing and network before "modelled" | Accepted: three-item checklist in W0/P2; R5b ships TOMLs only for providers that pass | B0, Part 5 |
| M6 | Azure round-down needs a negative settlement | Accepted: signed end settlement (59 s → 0) | B2, R5b tests |
| M6 | Nebius disks accumulate; check the live price page | Accepted: volume lifecycle with `retain` + `cleanup_after_s`; W0 checks `nebius.com/spot-prices` first | A4, B0, B3 |
| M6 | CoreWeave 7 min is a node maximum; workload can be gone after ≈ 150 s | Accepted: deferred until warning, cordon and deadline are separate times | B0, B3 |
| M7 | Zero-delay loop / stale burst rates | Accepted: positive-progress depletion and resume events, rates dirtied at each, immediate transition below ε | C3 rules 2–3 |
| M7 | Integrate actual moved bytes across latency expiry, completion, cancel, idle | Accepted | C3 rule 1 |
| M7 | Delivered ≤ base at zero tokens | Accepted as an invariant with a test | C3 rule 4 |
| M7 | Speculative reallocation with several empty edges needs feasibility | Accepted, with a choice: the speculative rule is removed; modes depend only on bucket state, so each event's allocation is one fill with fixed capacities and is feasible by construction; a 1 s resume hysteresis bounds the event count | C3 rules 3, 5 |
| M7 | Migration estimates and kill-deadline admission must see depletion; read-only snapshots | Accepted: piecewise estimate used by admission (labelled approximation for multi-flow shares); `bucket_level_at` | C3 rules 6–7 |
| M7 | Tests: shared RX edge, completion/cancel at depletion, NIC reuse | Accepted | C3 tests, R2a |
| M7 | D = 300 s and full warm-start credit are assumptions; c5 does not calibrate g6e | Accepted; labelled in C1, C2, Q4, Q5 | C1, C2 |
| M8 | Reconciliation double count | Accepted: one total, each item once | §4.2 |
| M8 | `final_bill_split` needs no new rule for price steps | Accepted: stays v1 | §4.2 |
| M8 | Signed fleet-only settlement contract; `ts_replica` version; mixed-version merge/backfill | Accepted: signed `ts_fleet.cost_commitment_usd`; `ts_replica` stays v1; per-run schema ids, upgrade only by re-execution/backfill, loaders refuse mixed concatenation | §4.2 |
| M8 | ∫p ratios can't rebill; rebill losslessly or disable | Accepted, with a choice: disabled outside constant prices; a lossless rebill only after a real sibling matches across a price step and a daily boundary | §4.3, P4 |
| M8 | Disable dominance pruning until proven | Accepted: disabled outside `discount` with spot/on-demand only (P3a, wave 1) | §4.3 |
| M9 | Integration gates and WP reorder | Accepted: G-ID gate; P3a before replay planning; R-RES before R3; R5a before R5b; R2a gates R6; one replay sibling before any rebill shortcut; legacy burstable fixture with the bucket golden | Part 5 |

## Minor

| Finding | Response |
|---|---|
| "A 1 kB response per request is about $0.09 per **thousand** requests, or $90 per million" | **Not accepted; the arithmetic is off by 10^3.** 1,000 requests × 1 kB = 1 MB = 0.001 GB → $0.00009 per thousand; 10^6 × 1 kB = 1 GB → **$0.09 per million**, as rev. 1 said. The A0 row now shows the arithmetic |
| 1 GB/s inter-AZ one-way already $72/h; "×2 each way" ambiguous | Accepted (same number, clearer wording): $0.01/GB on each endpoint = $0.02/GB per one-way byte → $72/h (A0, A5) |
| EKS is 5.4% of one $1.861/h instance | Accepted: rev. 1's "< 0.3%" was wrong for EKS; A0 now gives 5.4% of one instance, ≈ 0.9% for 6 g6e.xlarge |
| NAT $6.30 × replacement rate | Accepted: ≈ $3.2/h ≈ 2% of the 6 × p5 spot fleet at h = 2/day (A0) |
| EBS/IPv4 vs the spot denominator | Accepted: EBS ≈ 7.5% and IPv4 ≈ 0.7% of g6e.xlarge spot at a 60% discount (A0) |
| MB/s vs Mbps; EBS volume lifecycle independent of VM uptime | Accepted: gp3 throughput keys renamed to MiB/s; volume lifecycle (`delete_on_termination` / `retain` + cleanup) (A4) |
| S3 GET `$0.004/10k` = `$0.0004/1k` | Agreed, consistent; P1 pins the exact SKU, region and tier |
| Pin archive version, digest, recipe, coverage; primary AWS FAQ; Google primary accelerator table; Azure Retail meters as price evidence only | Accepted: sidecar fields (A1.2, A1.4), P1 pins the verbatim FAQ, GCP adapter uses the primary table (B0), Azure meters are price evidence only until W0 (B0). Sources S43, S44, S47, S48 annotated |

---

# R3. Rev. 3 changes (Codex round-2 review of rev. 2, 2026-12-03)

| Area | Rev. 2 | Rev. 3 |
|---|---|---|
| Execution id | partial projection (env, candidate, seed, t0, purchases, burst model) | complete resolved semantic config, defaults materialized, paths replaced by verified content ids; closed input list; mutation vectors |
| Legacy candidate id | `market_mix` always added | today's projection; a mix is added only when not legacy-equivalent; explicit equivalents canonicalize away |
| SP/RI settlement | savings-% order, SKU tie-break; type-keyed rates | explicit usage items; eligibility per product; RI 3,600 s per clock hour; lowest-SP-rate tie-break; $115 vector |
| ODCR | SPs "may apply" | stacking deferred; ODCR at on-demand list, labelled |
| Reservation fees | no defined booking row | once per purchased id, one in-window row (`full_purchase`) or by overlap (`allocated`, ODCR); `ts_fleet.cost_reservation_usd`; owner R-RES |
| Reservation admission | generic `reserved`; closed interval | concrete kinds and ids; slot owned from launch issue; half-open [start, usable_end) |
| Price coverage | gaps inferred from change-only rows | separate coverage file of raw observations; `observation_semantics`; admissible start set; same rules for `pool_constant` windows; `trace_offset_s` removed |
| F7 rule | CI or 10% top-1 changes | frozen protocol: exposure-matched control, estimand, weights, paired bootstrap, tie rule, denominator, 1-point materiality |
| PriceCap | crossing on `next_change_after`; merged events | explicit market series; two composed gates; fulfilment recheck and cancellation; cap-wide targeting; notice precedence; separate event-id namespace; Spot Plus capacity-only |
| Terms-only panel | per-target calibration | calibrated once per scenario on a reference population at event time; shared pool/slot/event ids; hardware, timing and network fixed, else "deployment comparison" |
| IL bucket | switching inside `ensure_rates` on u | level-only transitions at a frozen per-instant order; sub-tick rule; already-due resume; `resume_at = max` edge case; fast-path guard; projections share the event logic |
| Outputs / planner | `cost_total_usd` scope unstated; `pool_constant` rebill allowed; broad dominance guard | extras outside `cost_total_usd`; `pool_constant` not rebill-eligible, guard before sibling suppression (P3c); narrow allow-list dominance guard (P3a) |
| WP order | identity inside R6, rebill late | ID0 foundation in wave 1; P3c before P3b; R-RES owns fees; R1/R5a cause split; F7 after P4 readers; R2a tests gate R6 |

---

# Appendix B. Answers to the Codex round-2 review of rev. 2

Review: hub job `46ce6c4edd5c4a35990d61f4defcd766`. Verdict accepted: P1, W0/P2 and P3a start; G-ID stays open until this revision is reviewed. The MINOR dispute from round 1 (1 kB responses, $0.09 per million) is closed in our favour by the reviewer.

| # | Finding | Resolution | Where |
|---|---|---|---|
| C3 | Execution projection drops outcome-changing fields (mode, windows, workload, engine, SLOs, pair, pool universe, reservation dates/bindings, extras); end time or SLO could collide | run.v3 `run_id` = hash of the **complete resolved semantic config** (typed parse, serde defaults materialized, planner-resolved values present); the only exclusions are input paths, replaced by verified content ids; `NON_SEMANTIC` list closed and empty | §4.0 |
| C3 | Enumerate the referenced inputs (workload, environment, timing artifacts) | Closed table: provider, engine model/spec/systems, per-role pins, workload, eviction trace, process file/fit, age files, price rows/sidecar/coverage, cap market series, CB offerings; directory content id = sorted manifest digest | §4.0 |
| C3 | Mutation vectors for outcome-changing fields | 20 mutations (incl. window end, SLO, same-path content edits, systems-dir file, t0, reservation date) plus non-mutations, grouping and legacy vectors in `ids_v3.json` | §4.0 |
| C3 | Legacy candidate projection when `market_mix` is omitted; explicit equivalents | Omitted → today's `candidate_id` exactly; an explicit spot/on-demand mix equal to `spot_fraction` rounding canonicalizes back; other mixes add a sorted canonical `candidate.market_mix` | §4.0 |
| C3 | Describe the current run id correctly | "hash of the canonicalized parsed TOML values, paths included" | §4.0, §4.4 |
| C1 | Tie-break equal savings % by lowest SP rate | Order: savings % desc, then lowest SP rate, then SKU, then instance id | §A3.2 |
| C1 | Worked expected result for RI + two SPs | The $115 vector ($40 + $30 + $20 fees, $25 uncovered list) is an R3 test and part of the `commitment_sp` golden | §A3.2, §4.4 |
| C1 | RI entitlement over overlapping intervals; eligibility beyond type-keyed rates | Explicit usage items; per-product eligibility (exact or size-flexible RI, family/region Instance SP, any on-demand for Compute SP) with per-SKU rates; RI = c × 3,600 s per clock hour in (start, id) order (S59) | §A3.2 |
| C1 | ODCR cannot take discounts as specified | Chose to **defer** ODCR stacking: ODCR settles at on-demand list, labelled as overstating cost when commitments exist (Q10) | §A2.2, §A3.1–2 |
| C2 | Deterministic in-window attribution of the upfront fee; unused purchase and 13 h tests | Booked once per purchased id: one `ts_fleet` row at max(W.start, start) for `full_purchase` (offering total, else labelled estimate); by overlap for `allocated` and ODCR; tests check the row, Σ ts_fleet, daily aggregate and summary | §A2.2, §4.2 |
| C2 | Map `reserved` intent to Capacity Block or ODCR | No generic intent in run.v3: each mix entry names `capacity_block` or `odcr` and a reservation id; the planner resolves spec shorthand | §A2.2 |
| C2 | When a pending launch owns a slot | From launch issue until termination, failure or cancellation; pending launches count | §A2.2 |
| C2 | Half-open usable interval at replacement/fallback boundaries | Admission iff start ≤ t < usable_end, else fallback; an instance alive at usable_end is killed with `reservation_end`; tests at t = start and t = usable_end | §A2.2 |
| M4 | Change-only rows cannot show observation coverage | Separate coverage file from raw observation timestamps; `observation_semantics` recorded by P1; flat stretches without observations are uncovered | §A1.2 |
| M4 | Admissible start intervals | Starts whose full horizon touches uncovered time, or without a predecessor at the provider-clock boundary, are removed; t0 by inverse CDF over the admissible union | §A1.6 |
| M4 | Same coverage rules for the `pool_constant` window; generalize the opening boundary | `price_window_uncovered`; `floor_clock` per provider billed clock | §A1.6 |
| M4 | Remove stale `trace_offset_s` | Removed from the pricing axis | §4.3 |
| M4 | Freeze the F7 protocol (estimand, weighting, resampling unit, tie rule, 10% denominator, materiality) | Frozen protocol subsection; decision against an **exposure-matched** control (the calendar mean is reported only), 1-point materiality, committed `spec_hash` before results | Part 6 |
| M5 | Caps need an explicit market series (billed clock and `pool_constant` cannot drive crossings) | `price_cap.market_series` (raw clock) with coverage checks, read via a separate `MarketSeries` trait | §A1.5 |
| M5 | Recheck price and capacity at fulfilment; cancel a pending retry on fallback | Both gates at fulfilment; retry at the earliest gate change; fallback cancels the request | §A1.5 |
| M5 | Gate composition | `capacity_ok ∧ price_ok`; each clear affects only its own gate | §A1.5 |
| M5 | Cap-wide targeting independent of capacity victim selection | Separate `price_event` handler targeting every running spot instance of the pool; no availability effect | §A1.5 |
| M5 | Precedence between price and capacity notices | One effective deadline = min; cause of the earlier deadline, `capacity` on ties; later notices recorded; price drops never cancel | §A1.5 |
| M5 | Preserve capacity event ids for paired victim draws | Price events use their own id namespace; capacity ids and victim keys unchanged with or without a cap; the one interaction (noticed instances are not exposed) is reported | §A1.5 |
| M5 | Spot Plus capacity-only filter explicit in B2 | `causes = ["capacity"]` in the B2 row | §B2 |
| M6 | Calibrate once per scenario on a reference population | Fixed reference fleet, mapper and initial exposure; target measured at event time, not kill time; frozen across arms | §B0 |
| M6 | Share pool/slot/event identities and capacity realizations across terms arms | Normalized pools, slot ids, event ids, same process and seed; only terms differ | §B0 |
| M6 | Hold hardware, timing and network fixed, or label a deployment comparison | Terms-only panel uses the AWS type, timing and network; provider-specific panels are "deployment comparison" and need the W0 checklist | §B0 |
| M7 | Switching inside `ensure_rates` on u contradicts level-only | Transitions only in step 2 of the frozen per-instant order, from levels only | §C3 |
| M7 | Same-time and sub-tick ordering; idle refill; boundaries before advancing | Frozen steps 1–5; boundaries < τ scheduled at t + τ with bounded, labelled overdraw; idle edges re-evaluated at the next instant | §C3 |
| M7 | Already-due resume | Applied in step 2 with no separate event | §C3 |
| M7 | 1 s minimum burst fails when max < (burst − base) × 1 s | `resume_at = max` in that case; the 1 s property is claimed only otherwise; max = 0 installs no bucket | §C3 |
| M7 | `advance` fast path skips bucket boundaries | Second guard `next_bucket_at > now`; lazy linear levels; slow path at boundaries; test just before/after | §C3 |
| M7 | Deadline projection incl. `project_admission_at` | Chose **the same event logic** (no bound): projections step a read-only copy through steps 1–5; existing projection-equality tests extended with buckets | §C3 |
| M8 | Whether role extras are in `ts_role.cost_total_usd` | No: `cost_total_usd` stays compute net of refunds; extras in `cost_extras_usd`, added separately in reconciliation | §4.2 |
| M8 | `pool_constant` rebilling not exact; guard before sibling suppression | `pool_constant` made ineligible; eligibility applied in `ff_rebill_groups` (P3c) so ineligible siblings run for real; analysis refuses as a second line | §4.3 |
| M8 | Narrow legacy dominance guard | Positive allow-list of legacy keys; caps, launch constraints or SKU-specific terms disable pruning even under `discount` | §4.3 |
| M9 | Identity/loader foundation before P3b and outside R6 | New WP **ID0** in wave 1 (loader, content ids, `identity` subcommand, Python mirror, vectors) | Part 5 |
| M9 | Rebill eligibility before new-price planning | **P3c** in wave 1, a dependency of P3b | Part 5 |
| M9 | Reservation-fee owner | R-RES owns booking and `cost_reservation_usd` | Part 5, §A2.2 |
| M9 | Split cause plumbing between R1 and R5a | R1: `kill_cause` field and `refund.causes` with today's causes; R5a: `price` and `max_runtime` producers | Part 5 |
| M9 | F7 after P4 readers and reconciliation checks | Explicit dependency | Part 5 |
| M9 | R2a tests before R6 wiring | Explicit gate | Part 5, §C3 |
| Minor | §4.4 contradicts the legacy NIC contract | §4.4 now says run.v2 uses the legacy schedule, including on burstable types; no fixture installs a bucket | §4.4 |
| Minor | Describe the existing run id as a hash of canonicalized TOML values | Done | §4.0, §4.4 |

---

# R4. Rev. 4 changes (Codex round-3 review of rev. 3, W0/P2 audit, 2026-12-03)

| Area | Rev. 3 | Rev. 4 |
|---|---|---|
| Input list | hand-written; `roles.*.engine`; no hardware TOML, no multi-file traces, no implicit sidecars | audited from the loader: hardware TOMLs (migrated to `hardware_file` in v3), `[engine.prefill]`/`[engine.decode]`, `process.files[]`, workload and trace sidecars, AISim `systems` with verified opens; enforced by an `InputRef` type |
| Planner reuse | not covered | v3 planner key = v3 `run_id`; plan records input content ids; resume refuses a stale plan; `is_done` and `merge` compare `run_id` and inputs; v2 records input contents |
| Shared fixture | promised | committed: `spotlab/tests/fixtures/ids_v3.json` (definitions and relations; ID0 adds hashes) |
| Candidate id | raw legacy projection in v3 | `candidate.v3` over the resolved candidate and policy (default equivalence everywhere in v3); raw projection only in v2 |
| RI | c × 3,600 s, start order | exact-size and size-flexible budgets with normalization factors, smallest size first; two NF vectors; `rate_commitment` row fixed |
| Reservation binding | named id vs lowest free id | exact binding to the named id; pending-at-usable_end test |
| `pool_constant` window | covered from window start | covered from `floor_clock(window.start)` with a predecessor there |
| F7 | "exposure-matched" control; tie set relative; no zero handling | start-averaged control labelled as a uniform reference exposure (residual reported); tie set anchored to the minimum; ratio-of-sums cost; degenerate rules |
| PriceCap | capacity notice could not shorten a price notice | price-noticed instances stay capacity-eligible; frozen same-instant order with fulfilment after both gates; pairing claim limited to the capacity input process plus `pairing_divergence_t` |
| IL bucket | fast-path guard only | `step_until` for every time-moving entry point; boundaries wired into `next_completion_delay`; ε_B and `max ≤ 1 byte` rules; single-call vs incremental vs projection test |
| P3c | guard before suppression | per-resolved-cell application inside the loop, legacy-billing allow-list shared with P3a, mixed-plan test |
| WPs | R3 without ID0; F7 after P4 only | R3 depends on ID0; new F7-spec WP; F7 needs the R1 Trace runtime and committed specs |
| Providers (audit F1–F8) | Nebius trace if found; Azure trace; Azure B+ | Nebius default = pinned API trace; Azure default = retail spot-meter `pool_constant`; Azure catalog ND H100 v5 + NC RTX PRO 6000 v6; GCP A3 Ultra/A4 no on-demand; Azure grade B; Azure notice conflict; L40S TP 2 labelled; D-W0-1..3 open |
| Prices | some figures unlabelled | every price labelled by market (spot, on-demand, pay-as-you-go, Capacity Block, RI/SP) |
| Sources | rev. 3's RI source was S51 | renumbered **S59** (S51–S58 are the audit's) |

---

# Appendix C. Answers to the Codex round-3 review of rev. 3

Review: hub job `af0f757e7f2347dba057cd00e5277ebf` (G-ID failed at `167c187`). Coordinator additions: rebase onto main, adopt the provider audit (§7 F1–F8), renumber the RI source, label every price by market.

| # | Finding | Resolution | Where |
|---|---|---|---|
| C3 | Input list omits `engine.hardware` TOMLs and role overrides | Listed (`build/hardware.rs:114`); v3 migrates `.toml` hardware strings to `hardware_file = InputRef` and rejects them in `hardware` | §4.0 input table |
| C3 | `roles.*.engine` is wrong; the loader uses `[engine.prefill]`/`[engine.decode]` | Corrected, citing `EnginePins` (`config.rs:559`) | §4.0 |
| C3 | Multi-file `environment.process.files[].file` omitted | Listed, each with its implicit trace sidecar, in entry order | §4.0 |
| C3 | Anything else the loader reads | Audit of `config.rs` and `build/*.rs`: also the workload sidecar, trace sidecars, `fit`, `age_file` (read twice), AISim `systems` opens; env vars classified as diagnostics; closure enforced by an `InputRef` type plus `deny_unknown_fields` | §4.0 |
| C3 | Planner dedups on `id_of(cfg)` and skips completed entries by key before any digest check | Planner key = v3 `run_id`; plan lines record input content ids; resume re-hashes and refuses a stale plan; `is_done` and `merge` require matching `run_id` and inputs; the binary still verifies at load; v2 records input contents and refuses stale resume/merge | §4.0 "Planner reuse" |
| C3 | No shared fixture committed | `spotlab/tests/fixtures/ids_v3.json` committed (vector definitions and expected relations; ID0 fills hashes and wires both test suites) | fixture, §4.0 |
| C3 | Vectors: same-path hardware edit, multi-file trace edit, stale-success reuse and merge, explicit default in `[candidate]`/`[policy]` | All added, plus sidecar edits and an explicit non-default | §4.0, fixture |
| C3 | Default equivalence conflicts with the raw legacy candidate projection | Chose default equivalence for all v3 ids: `candidate.v3` hashes the resolved candidate and policy; the raw projection stays v2-only; v2 and v3 never share grouping keys | §4.0 |
| C3 | Rounding matches Rust when n is the packed active instance count | Stated (`build/fleet.rs:49`) | §4.0 |
| C1 | Size-flexible RIs: budget × NF, usage × its NF, smallest size first | Adopted with two NF vectors; exact-size RIs keep 3,600 s per count | §A3.2 |
| C1 | `rate_commitment` row still says concurrency | Fixed: "c × 3,600 instance-seconds regardless of concurrency" (× NF when size-flexible) | §A3.2 |
| C2 | Exact id vs lowest free id | Pinned **exact binding**; a full named reservation sends the launch to the fallback; test with `cb-1` full and `cb-2` free | §A2.2 |
| C2 | Pending launch reaching usable_end | Terminated at usable_end with `reservation_end`, unbilled, slot released; tested | §A2.2 |
| M4 | `pool_constant` coverage back to `floor_clock(window.start)` with a predecessor | Adopted, with the 10:30 → 10:00 example | §A1.6 |
| M4 | "Exposure-matched" control averages calendar time, not billed exposure | Chose to **label** it: start-averaged control = uniform reference exposure over the costed window and admissible starts; residual exposure effect reported via failure-free runs | §A1.6, Part 6 |
| M4 | Anchor the 0.1% tie set to the minimum | {c : cost ≤ m_sel × 1.001}, lowest `candidate_id` | Part 6 |
| M4 | Zero SLO successes; zero regret denominator | Ratio-of-sums cost (+∞ on zero successes); all-∞ cell → regret 0, reported degenerate; ∞ pick with finite minimum → regret capped at 1; m = 0 asserted impossible | Part 6 |
| M5 | Capacity selection excludes noticed instances, so the precedence path is unreachable | Price-noticed instances stay eligible for capacity selection; capacity-noticed ones do not | §A1.5 |
| M5 | Same-time fulfilment after both gates update | Frozen order: capacity events, price events, precedence, fulfilment against both updated gates, new requests | §A1.5 |
| M5 | Pairing claim: input process vs realized victim sets | Frozen to the capacity input process and draw keys; realized sets diverge after the first price-driven difference; `pairing_divergence_t` reported | §A1.5 |
| M6 | Pin reference SKU, pool mapping and mapper parameters | p5.48xlarge, two normalized pools × 4 slots, explicit zone aliases, every mapper parameter explicit, written into the F7 provider-panel spec (F7-spec WP) | §B0, Part 5 |
| M7 | Every time-moving entry point steps through intermediate bucket boundaries | `step_until(target)` behind `advance`, `drain_to`, `submit`, `cancel`, `set_capacity`, `set_bucket`; intermediate completions keep exact times and are queued | §C3 |
| M7 | Earliest boundary wired into live scheduling | `next_completion_delay` includes bucket boundaries; the engine wake-up lands on them | §C3 |
| M7 | Single-call advance vs incremental vs `project_admission_at` | Test added (≥ 3 boundaries), plus entry-point and wake-up tests | §C3 |
| M7 | 1 s guarantee vs the 1-byte threshold; max ≤ 1 byte | Exact episode bounds with ε_B; no bucket installed unless `resume_at > ε_B` | §C3 |
| M8 | P3c needs a per-resolved-cell call site | Grouping computed once, applied per cell inside the loop; `ff_siblings` only in eligible cells | §4.3 |
| M8 | Tie eligibility to the legacy billing assumptions | Positive allow-list shared with P3a (`aws_linux_v1` rounding up, type-level rates, one discount, legacy markets); a discount cell with provider rounding is ineligible | §4.3 |
| M8 | Mixed-plan test with run counts and sibling metadata | Added | §4.3 |
| M9 | ID0 in R3's dependencies | Added | Part 5 |
| M9 | F7-paired needs the R1 trace runtime and a committed spec | New F7-spec WP; F7-paired depends on R1 `Trace` + P3b, P3c, F7-spec and P4 | Part 5 |
| Minor | Round-2 minors | Closed by the reviewer; no change | — |
| Coord. | Rebase; keep P1's source entries | Rebased onto `e44219f`; P1's evidence section, audit sources S51–S58 and the P1 coverage contract (schemas §3.2) kept; rev. 3's coverage bullet restated against `prices.coverage.v1` | sources, §A1.2 |
| Coord. | Renumber the RI source | S51 → **S59** in both files | §A3.2, sources |
| Coord. | Audit F1–F8 and D-W0-1..3 | F1 Nebius trace default; F2 cap-removal date; F3 Azure retail-meter `pool_constant`; F4 Azure catalog; F5 notice conflict; F6 GCP maintenance and no on-demand for A3 Ultra/A4; F7 Azure grade B; F8 L40S TP 2 label; D-W0-1..3 as Q11–Q13 | §B0–B3, Part 7 |
| Coord. | Label every price by market | All A0, A2, B0–B2 figures labelled (CB $47.757 vs on-demand $55.04 for p5; spot vs on-demand for GCP; spot vs pay-as-you-go for Azure) | A0, A2.1, B0–B2 |

---

# R5. Rev. 5 changes (Gemini round-4 review of rev. 4, 2026-12-03)

| Area | Rev. 4 | Rev. 5 |
|---|---|---|
| Fixture | hand-written `base` that `RunConfig` rejects; placeholders; missing and unscoped vectors | bases are real goldens (`pd.toml`, `event_conditioned.toml`) plus a mechanical v3 transform; `trace` and `aisim` variants; op lists on real paths; `id0_vectors` (31 / 15 / 6) split from `later_wp_vectors` (14, each with its owning WP); planner, grouping, legacy, framing and canonical vectors |
| Directory inputs | single manifest hash, plus a verifying reader that checks only opened files | full-manifest content id verified at plan time, at resume and at load (cached per process); the verifying reader is dropped; any file edit changes `run_id` |
| Content ids | "over both (file, then sidecar)"; unframed manifest | framed `spotlab.inputref.v1` / `spotlab.dirmanifest.v1`, lowercase hex, UTF-8 byte order, regular files only, symlinks rejected |
| R | "the typed parse with every default materialized" | `RunConfig::resolve` reuses the build path's own resolution; InputRef → `{kind, sha256}`; None omitted; ±∞ → `"inf"`/`"-inf"`; NaN rejected; float/int typing; datetimes; declared sets sorted |
| `candidate.v3` | "resolved candidate and policy" | explicit rules: one policy field, policy-dependent `replace_at`, full `MigrateParams`, `market_mix` with a `slot` (standby) discriminator, `survival_seed_base` excluded |
| `env_id` | excluded "resolved $/h" | excludes only candidate-specific amounts; `pool_constant` rates, price-file refs, `extras` and `nic_burst_model` enter it |
| Hardware | `hardware_file` added | mutually exclusive with `hardware` per table; a role-level key replaces both inherited keys |
| Planner reuse | `run_id` and inputs checked on every entry; relocation reduced to an id check; v2 inputs recorded at first execution | inputs checked on every entry, `run_id` on `ok` only; relocation keeps run.toml restore and unrelocation, plus an id check; the re-hash follows `relocate_paths` and the runner root; merge separates the re-plan key-set error, matching-key `stale_entry` and pre-ID0 v2 shard consistency; v2 plans record inputs at plan time |
| Identity calls | one subprocess per run | `spotlab-run identity --batch` |
| Minors | — | Part 6 "start-averaged" wording and capped penalty; `pairing_divergence_t` computed in P4; R5a `has_capacity_notice`; τ = `Flows::done_eps()`; multi-RI order; Nebius `utc_hour`; deployment list; G2 L4 exclusion; Azure NCv6 resolved |

---

# Appendix D. Answers to the Gemini review of rev. 4

Review: hub job `f8ea186fc76f435abb4a7577636831b6` (Gemini; G-ID failed at `2d97c80`, 3 critical and 2 major findings, all in §4.0 and `ids_v3.json`; every other round-3 finding and audit item passed). Rev. 4 was already merged, so rev. 5 is based on main `084b505`.

| # | Finding | Resolution | Where |
|---|---|---|---|
| C1 | `base` fails `RunConfig`: `windows`/`slo`/`timeouts` nested in `workload`; wrong SLO and timeout fields | Base replaced by the real `pd.toml` golden (verbatim, which parses and runs today) and a mechanical v3 transform; `windows`, `[[slo]]` (`name`, `ttft.{a_s,b_s_per_input_token}`, `tpot_max_s`, `max_gap_g_s`) and `[timeouts]` sit at top level as in `config.rs:349` | fixture `bases`, §4.0.5 |
| C1 | Missing `engine.kv_blocks` and `[engine.scheduler]`; invalid `mode`, `policy.name`, `victim` | All come from the golden: `kv_blocks = 20000`, a full scheduler table, `mode = "long_horizon"`, policy `drain`, `victim = "fraction"` | fixture `bases.pd` |
| C1 | Placeholders in `explicit_default_in_policy` | Concrete defaults from `MigrateParams::default` (`policy/migrate.rs:107`): `safety_s = 1.0`, `p_finish = 0.5`, `migration_mode = "stop_and_copy"` | `id0_vectors.non_mutations` |
| C1 | `replace_at = "kill"` is policy-dependent (cited line 52) | The vector runs under `drain`, whose default is `kill` (`policy/mod.rs:65`); §4.0.3 materializes `replace_at` per policy and omits it for `overprovision_fallback` | §4.0.3, fixture |
| C1 | Claimed vectors missing (`pair`, price sidecar, omitted-vs-explicit elsewhere, reservations, extras, `price_cap`); undefined commitment schema | `pair_h_rec` on the `event_conditioned` golden (the only mode that accepts `[pair]`); `explicit_default_elsewhere`, `explicit_inf_default`, `explicit_default_il_scheduler`; price rows, `.meta.json` sidecar, coverage, `price_cap`, reservations, extras, commitments and `nic_burst_model` moved to `later_wp_vectors`, each naming its owning WP and schema section; the undefined `commitments.resolved_usd_per_hour` is dropped | fixture, §4.0.5 |
| C1 | Split ID0-scope vectors from later-WP vectors | `id0_vectors` (mutations, non-mutations, errors) vs `later_wp_vectors`; ID0 must pass only the former | fixture, Part 5 ID0 row |
| C2 | One `sha256` cannot support size or per-file checks; pinned AISim takes `&Path`; `systems_unopened_file_edit` contradicts itself | Adopted the suggested fix: full directory manifest verified at plan time and at load (before `build/engine.rs:31`, cached per process); verifying reader dropped; the vector became `systems_any_file_edit` (`run_id` changes; old plan → `plan_stale`; launch → `input_digest_mismatch`), plus `systems_file_added` and `symlink_in_systems` | §4.0.1, fixture |
| C3 | `stale_merge` unreachable: a v3 re-plan changes keys, so the key-set check fires first | Split into `replan_then_merge_v3` (expected key-set error) and matching-key `stale_entry` cases: `stale_entry_tampered_v3` and `stale_entry_v2_replan` | §4.0.4 Merge, `planner_vectors` |
| C3 | Non-`ok` entries have `run_id: None`, so the rev. 4 checks re-run them forever and break merge | `inputs` recorded and checked on **all** entries; `run_id == planner_key` checked for `ok` only; `run_id` semantics unchanged (`runner.py:333`, `:721`); vector `non_ok_entry_reused` | §4.0.4 |
| C3 | Relocation: `compare_core` compares run.toml bytes and echoed manifest paths | `_restore_identity` keeps the run.toml restore and the unrelocation, and adds a `run_id == planner_key` check (`relocation_changed_id`); vector `relocated_merge` | §4.0.4 Relocation |
| C3 | Re-hash must apply `relocate_paths` and resolve against the root | Stated as steps 1–4 of the resume re-hash; vector `rehash_honours_relocation` | §4.0.4 Resume |
| C3 | v2 sharded-merge gap | v2 plans record `inputs` at plan time (keys unchanged); merge checks `entry.inputs == line.inputs`; for pre-ID0 plans without `inputs`, all merged entries must agree per resolved path; vectors `stale_entry_v2_replan`, `v2_pre_id0_shards_inconsistent` | §4.0.4 Merge |
| M1.1 | Sidecar and manifest framing; hex case; relpath rules; symlinks | Framed formats with domain tags, lowercase hex, POSIX relpaths sorted by UTF-8 bytes, regular files only, symlinks and non-regular files rejected, empty directories ignored; `framing_vectors` with expected hashes (including a boundary-collision pair) | §4.0.1, fixture |
| M1.2 | InputRef form in R | `{"kind": …, "sha256": …}`; the path is never in R | §4.0.2 rule 1 |
| M1.3 | `None` and `+inf` (serde_json → null; `ids.py` raises) | None → key omitted; ±∞ → `"inf"`/`"-inf"` via `serialize_with`; NaN rejected; `-0.0` → `0.0`; R is emitted only by Rust, and Python only re-hashes the printed `r`, so `ids.py` stays as is; `canonical_vectors` pin the strings and `id_of` values | §4.0.2 rules 2–3, fixture |
| M1.4 | `market_mix` standby discriminator; `survival_seed_base`; `[candidate].policy` vs `[policy].name`; `replace_at` default | Entries carry `slot = "active" \| "standby"`; `survival_seed_base` is in R, not in `candidate.v3` (vectors `seed_base`, `survival_seed_base`); one `policy` field via `policy_name()`; `replace_at` per policy | §4.0.3, fixture |
| M1.5 | `pool_constant` rates vs "resolved $/h" excluded from `env_id` | `env_id` now includes the cell-level `spot_usd_per_hour` table and the price-file refs; only candidate-specific amounts are excluded; `later_wp_vectors.pool_constant_rate_table` | §4.0.3 |
| M2 | `hardware` vs `hardware_file` precedence | Mutually exclusive per table; a role-level key replaces both inherited keys; R holds the per-role result; vectors `dead_engine_hardware_removed`, `both_hardware_keys` | §4.0.1 |
| M2 | refstats, `run_config.py`, `runner.py:700` read path strings; availability v4 `params` | Listed as ID0 touchpoints; `unavailable.params` becomes an `InputRef` when it reaches `config.rs` | §4.0.1, Part 5 ID0 |
| Minor | Part 6 still says "exposure-matched"; +∞ penalty | "start-averaged"; the penalty is regret_C_sa − regret_T with capped regrets | Part 6 |
| Minor | `pairing_divergence_t` needs the paired arm | Computed in P4 paired analysis from both arms' logs | §A1.5 |
| Minor | Dual-notice eligibility | R5a keeps `has_capacity_notice` apart from `kill_cause` | §A1.5 |
| Minor | τ | τ = `Flows::done_eps()`; `step_until` exact at b; only `next_completion_delay` floors | §C3 |
| Minor | Multi-RI order | Exact-size zonal, then regional size-flexible, then reservation id | §A3.2 |
| Minor | Nebius `hour` vs `utc_hour` | `utc_hour` | §B0, §B3 |
| Minor | Deployment list omits audited shapes | Added GCP A3 Ultra, A4, G4 and Nebius RTX PRO 6000 | §B0 |
| Minor | G2 L4 without its AISim exclusion | Noted (no AISim data; audit) | §B0 |
| Minor | Azure NCv6 still UNVERIFIED | Removed from the list; S52 confirms ¼, ½, 1 and 2 GPU sizes | R1 |
| Minor | Identity batching | `spotlab-run identity --batch`; vector `identity_batch_equals_single` | §4.0, Part 5 |
| Verdict | R2a newly unblocked | Marked cleared in the header and Part 5 | header, Part 5 |
