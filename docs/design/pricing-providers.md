# Pricing, providers and NIC token buckets (design, rev. 2)

Status: **design, not implemented. Rev. 2 answers the Codex review of rev. 1 (Appendix A).**
- **May start now:** **P1** (AWS price-data ingestion and validation: adapters, coverage/gap reports, pinned archive version and digest) and **W0/P2** (provider evidence audit; no runtime provider TOMLs yet).
- **Held until gate G-ID** (the identity / trace / reconciliation contract of §4.0, reviewed): trace-pricing integration, commitments, reservations, provider runtime behaviour and IL patch 18 integration (§5).
- **F1/F2 v3 stays on its legacy configuration** (run.v2, global `discount`, schedule burst model, raw-TOML ids). Nothing here changes those runs or their ids.
Covers HANDOFF §3 item 5 ("AWS pricing accuracy") and the owner's request for a provider survey.

Reads with: `AGENTS.md`, `arch.md` §5.3 / §8.6 / §12.4, `docs/schemas.md` §3, §5, §6.2, §6.7.3,
`spotlab-core/src/provider/{billing,pricing,mod}.rs`, `spotlab/src/driver/{mod.rs,build/network.rs,record.rs}`,
`src/kv_cache/flows.rs`, `tools/planner/plan/cells.py`, `analysis/ff_rebill.py`.
Sources: `docs/design/pricing-providers_sources.md` (S-numbers below).

**Evidence (rev. 1).** Every fact with an S-number was fetched or re-checked on 2026-12-03 by four research passes:
- AWS pricing;
- GCP/Azure;
- neoclouds and the NIC bucket;
- other providers and interruption evidence.

Rev. 0's `[verify]` markers are resolved. Items still unconfirmed are marked **UNVERIFIED** with what is missing. §R1 at the end lists the rev. 0 conclusions that rev. 1 changed; §R2 lists what rev. 2 changed, and Appendix A answers each review finding.

## 0. Decisions at a glance

| # | Decision | Default vs sensitivity |
|---|---|---|
| D1 | **Per-pool spot prices** replace the single global discount for new specs. Spot prices become a swappable input, `prices.spot.v1`: a piecewise-constant series per (type, AZ id). AWS GPU spot prices update about every 6 h and moved ±30% within November 2026 (p5 use1-az4: $20.00–$37.38/h; S43). **Rev. 2: the default for new specs is `pool_constant` with the duration-weighted mean of the billed (UTC-hour) series over a pinned calendar window.** `trace` replay (one absolute UTC start per paired rep, §A1.6) is a sensitivity until the paired F7 experiment (Part 6) decides whether it becomes the default. The global `discount` stays for pre-existing specs. | Default (new specs): pool_constant, duration-weighted mean. Sensitivities: trace (candidate default, decided by F7); median; global discount (legacy F1/F2 v3) |
| D2 | **Time-varying prices split billing pieces.** `Pricing` gains `next_change_after(pool, t)`, and `usage()` cuts at price changes. Provider quantization (AWS: UTC hour) lives in the `Pricing` implementation. A constant price returns `None`, which keeps the result bit-identical. | Mechanism |
| D3 | **Price never causes eviction** on AWS, GCP or Azure in the default configuration, where the max price equals on-demand. The optional user cap (`PriceCap`, §A1.5) is a full lifecycle (launch refusal, retry at the next price step, crossing events, notice not cancelled, merged simultaneous events), and the kill **cause** is carried into billing so that refund rules can depend on it. | Default: off. Sensitivity: Azure/Nebius/AWS price-eviction |
| D4 | **Commitments and reservations are two layers.** *Reservations* (Capacity Blocks, ODCR, GCP calendar mode, reserved neocloud nodes) are a **driver inventory**: launches bind to a specific reservation id, concurrent slots are enforced, and the use interval is validated against the usable reservation interval (§A2.2). *Spend/rate commitments* (Savings Plans, RIs, CUDs) settle per UTC hour: covered usage is credited at its **full list value** and the hourly budget is decremented by its **discounted** value, sequentially RI → EC2 Instance SP → Compute SP (§A3.2). **Savings Plans apply to neither spot nor Capacity Blocks** (S45, S3). | Default: none (list prices). Headline sensitivity: committed on-demand base (`purchase = "new"`, 1-yr, utilization 1.0), plus the Capacity Block market (`charge = "full_purchase"` for one-off comparisons) |
| D5 | **Storage, request and egress costs** become an opt-in `extras` bill block. It is absent at defaults, so bills and goldens stay byte-identical. Root/cache EBS is charged per instance-second; S3 GETs per weight load; egress per flow path class. | Default: off. One "all-in" sensitivity |
| D6 | **NIC token bucket** (IL patch 18): a bucket edge inside IL `Flows`, with accrual at baseline, consumption from actual moved bytes, a mode (Burst/Base) that depends only on bucket state, depletion and resume as positive-progress internal events (§C3). Each new instance starts with a full bucket. **Rev. 2: never an implicit default.** run.v2 has no key and always means the legacy schedule; run.v3 requires an explicit `nic_burst_model` whenever a burstable type is in the catalog. The planner writes `bucket` for new specs only after gates R2a and R6 pass. | New specs (after R6): bucket, D = 300 s (an assumption). Sensitivity: D = 1800 / 3600; legacy schedule |
| D7 | **Providers:** Azure, GCP and Nebius as provider files, but only as **terms-only comparisons under shared synthetic capacity scenarios**, never as hazard rankings. A provider counts as "modelled" only with a launchable region/SKU/market, pinned AISim timing support for its GPU, and a documented (or explicitly assumed) network. Borrowed hazards are calibrated to a **realized one-hour instance-loss probability after victim mapping**. GCP's preemption share is not used for ranking. CoreWeave is deferred. | Provider alternatives (F7 robustness) plus a provider panel; not headline axes |
| D8 | **Ids (rev. 2, §4.0).** Three projections frozen jointly in Rust (authoritative) and Python, with shared test vectors: `env_id` = scenario policy + verified input **digests** (no paths); `candidate_id` adds the market mix; the execution id (run.v3 `run_id`) adds the rep's UTC start and resolved purchase quantities. New features require run.v3; run.v2 keeps its raw-TOML ids and legacy semantics unchanged. The 13 goldens stay byte-identical. | — |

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
| Time variation of the spot price within a run (A1) | GPU spot prices update about every 6 h (median gap 6.0 h for p5, Nov 2026) and move ±30% within a month; p5 in use1-az4 ranged $20.00–$37.38/h (S43). A 13 h run sees about 2 updates. Prices differ by AZ as well (use1-az1 flat at $37.38). A monthly range and an update count do **not** establish the distribution of paired 13 h cost differences or of rank reversals | **Unknown until F7.** The per-AZ *level* is material (default via `pool_constant`); the within-run *variation* is tested by the paired F7 experiment before `trace` can become the default |
| Price↔hazard correlation | Plausible (tight capacity raises both), unmeasured | Sensitivity only, via the joint trace replay of F6 |
| Commitments: SP / RI on the on-demand base (A3) | SPs give up to 72% (EC2 Instance SP) or 66% (Compute SP) off on-demand (S45). The June 2025 cut lowered SP rates for purchases after 2025-06-04 (P5 up to 45% on the 3-yr Instance SP; S7). SPs never cover spot or Capacity Blocks. With search v3's `on_demand_base = n_min`, the on-demand base is often half the fleet | **Material: headline sensitivity.** The realistic alternative to spot is committed on-demand, not list price. Per-type SP rates come from the AWS Savings Plans price list (W0 pins them; UNVERIFIED until then) |
| Capacity Blocks (A2) | Current rates are identical in us-east-1, us-east-2 and us-west-2: p5.48xlarge $47.757/h (−13% vs on-demand), p5en $63.158 (≈ on-demand), p6-b200 $113.666 (≈ on-demand $113.93), p5e $54.924 (S3). Eviction-free and prepaid | **Material: sensitivity** (new market); the guaranteed-capacity baseline |
| ODCR (A3) | On-demand price whether used or not; buys launch certainty. Matters only with `availability = windowed` refusing on-demand launches | Sensitivity only (pairs with `on_demand_guaranteed`) |
| EBS root + model cache (A4) | gp3 $0.08/GB-month, per-second with a 60 s minimum (S4): 500 GB ≈ $0.055/h, 0.1% of p5 on-demand, **3% of g6e.xlarge on-demand, ≈ 7.5% of its spot price at a 60% discount** (spot-heavy fleets must use the spot denominator) | Noise for p5, **material for 1-GPU types**; in the all-in sensitivity |
| S3 GETs for weight loads (A4) | $0.0004 per 1k GETs (Price List API, S4): 140 GB in 16 MB ranges ≈ 8.75k GETs ≈ $0.0035 per load. S3→EC2 in the same region is free | Noise |
| Intra-AZ transfer | $0 | Noise (already modelled) |
| Cross-AZ transfer (A5) | $0.01/GB charged on **each endpoint** (out of the source AZ and into the destination AZ; Price List API, S5): a one-way flow costs $0.02/GB. A one-way 1 GB/s P/D hand-off stream costs 3,600 GB/h × $0.02 ≈ $72/h, more than a p5 | Noise in one zone; **prohibitive** for splitting P/D across zones (consistent with the whole-replica-per-zone rule) |
| Internet egress (A5) | $0.09/GB for the first 10 TB after a 100 GB/month aggregate free tier (S5). Responses are ~1 kB per request: 10^6 requests × 1 kB = 1 GB ≈ **$0.09 per million requests** (not per thousand; see Appendix A, minors) | Noise. Weights pulled through a NAT gateway: $0.045/GB processing + $0.045/h (S5), ≈ $6.30 per 140 GB load. Multiply by the replacement rate: 6 instances at h = 2/day give ≈ 12 loads/day ≈ $3.2/h ≈ 2% of the $144/h spot fleet. An S3 gateway endpoint is free: **sensitivity** |
| Billing granularity, 60 s minimum, first-hour refund | Already modelled; the refund is material at high hazard (already an F7 alternative) | Keep |
| Public IPv4 ($0.005/h, S5), EKS $0.10/cluster-h, ALB/NLB $0.0225/h + LCU (S46) | IPv4: 0.27% of g6e.xlarge on-demand, ≈ 0.7% of its spot price. EKS: 5.4% of **one** $1.861/h instance, shared across the fleet (≈ 0.9% for 6 g6e.xlarge; ≈ 0.03% for 6 p5) | Noise for p5; small but not negligible for small 1-GPU fleets; `extras.fixed_*` for the all-in sensitivity |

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
(mechanical). Cross-zone placement (HANDOFF §3.6) then needs nothing more.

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

### A1.5 Interaction with eviction: the `PriceCap` lifecycle (rev. 2)

Default: none, since AWS does not evict on price below the on-demand cap (D3). Sensitivity: `[environment] price_cap = { max_usd_per_hour = x }` (Azure "price or capacity", Nebius max price, AWS user max price).

- **Trigger clock.** The cap compares against the provider's **market** series (AWS: raw spot price steps; Nebius: 15-min steps; Azure: raw meter series), not the billed quantization. Billing still uses the billed series.
- **Launch eligibility.** A spot launch in pool P at t is refused while p(P, t) > x. The request stays pending (AWS: the spot request is not fulfilled) and is retried at the first price step with p ≤ x (`next_change_after`). The policy sees an ordinary "unavailable until t′" answer and applies its existing fallback rules (e.g. on-demand).
- **Upward crossing while running.** One `PoolEvent { cause = price, severity = 1 }` for P's spot instances. Victim mapping, notice and policies run unchanged.
- **During notice.** A price drop does **not** cancel a notice (AWS and Azure commit the interruption). Replacements into P are refused until the cap clears.
- **Cap clears** (downward crossing): P becomes launchable again; no event.
- **Simultaneous events** (same t, same pool, a price crossing and a capacity event): merged into one event; victims = the union of both mappings; each victim keeps its own cause (`capacity` if the capacity mapping selected it, else `price`). Order is deterministic: (t, pool key, cause order capacity < price).
- **Cause reaches billing.** `kill_cause ∈ {capacity, price, max_runtime, user}` is stored on the instance. Refund rules list eligible causes:
  - AWS: an interruption "by Amazon EC2" for capacity **or** price is refundable in the first hour (S44); `user` is not.
  - GCP: preemption within 60 s is free; a `max_runtime` stop is user-scheduled and **not** refundable.
  - Azure Spot Plus: only a capacity reclaim within 60 min is free (S49); a price eviction is not.
  - Azure Spot, Nebius: no refund.
- Exogeneity holds: prices are an input, never affected by our fleet (price-taker assumption, arch §13).

### A1.6 Replay start selection and controls (rev. 2; planner WP P3b)

- **One absolute start per paired rep.** For a cell, the planner computes the **common admissible interval** I: the intersection over every pool referenced by any arm or candidate of [first hour boundary with a predecessor observation, last observation + gap limit] minus the longest horizon of any arm (warm-up + window + drain). It draws `t0_utc = I.lo + u·|I|` with `u = keyed_uniform(rep_seed, ["price_t0"])` (a new key family, schemas §0.5) and uses that same UTC instant for every arm and candidate of the rep. A per-arm `offset = u × (month − run_length)` is wrong, because different run lengths would map the same u to different dates.
- **Coverage checks (planning errors, not warnings):** a pool with no observation at or before the opening UTC-hour boundary (`price_no_predecessor`); a referenced pool absent from the file (`price_pool_missing`); a gap longer than the gap limit inside [t0, t0 + horizon] (`price_trace_gap`; AWS default 24 h, i.e. 4× the median cadence); an AZ-id mapping missing for a zone (`price_az_unmapped`).
- **Control:** `pool_constant` with the duration-weighted mean of the **same billed series** over the same window. Trace vs control then isolates the effect of within-run price variation.
- **Selection information.** c_A and c_F select on the same price information (both on the selection window's `pool_constant`, or both on the trace). Out-of-period robustness uses **disjoint calendar blocks** (e.g. select on days 1–14, evaluate on days 15–30); otherwise no out-of-period claim is made.
- **F6 (joint price–eviction replay).** Same pool names alone are no joint evidence. A joint replay needs overlapping timestamps and aligned AZ-id identities between the price series and the eviction trace. The SkyPilot traces do not overlap the 2026 price archive, so F6 runs only as an independent overlay, labelled as such.

## A2. Capacity Blocks for ML

### A2.1 Semantics (AWS) (S3)

- **Supported types:** p7-rubin, p6-b300, p6-b200, p5.4xlarge, p5.48xlarge, p5e, p5en, p4d/p4de and trn. UltraServer blocks: P6e-GB200, Trn2/3, P7-VeraRubin.
- **Terms:** "a reservation duration of one to 14 days or a multiple of 7 days, up to 182 days". Start up to 8 weeks ahead; offerings can start in as little as 30 min. At most 64 instances per block and 256 across blocks.
- **Price:** "depends on available supply and demand at the time of purchase … After you've reserved a Capacity Block, the price doesn't change"; "charged up front"; "Capacity Block cancellations aren't allowed"; "There is no additional charge for unused time"; Linux OS fee $0. "Savings Plans and Reserved Instance discounts don't apply to Capacity Blocks."
- **End of block:** blocks end at 11:30 UTC. "With 30 minutes … left … any instances … begin terminating" (60 min for UltraServers), and EventBridge warns 10 min before that. The **usable interval** is therefore [start, end − 30 min] (UltraServers: end − 60 min).
- **Extensions:** in 1-day steps up to 14 days and 7-day steps up to 182 days, not guaranteed.
- **Capacity Block list rates** (us-east-1, us-east-2 and us-west-2, where listed): p5.48xlarge $47.757/h, p5en $63.158, p6-b200 $113.666. **p5e ($54.924) is absent from the N. Virginia table** (Codex review); it is priceable only in the regions whose table lists it, which P1 pins per region. The next price update is scheduled for January 2027. An older snapshot had p5 at $34.608, so rates move between updates.
- The stored EC2 Linux On-Demand feed (`od.json`, publication 2026-11-24T23:14:17Z) lists $55.04/h for p5.48xlarge and $63.296/h for p5en.48xlarge in N. Virginia. These are the on-demand rates used for the comparisons above. [EC2 On-Demand pricing](https://aws.amazon.com/ec2/pricing/on-demand/)
- p5e has no on-demand price in our catalog; it becomes priceable through this market. p5.4xlarge (1×H100) and p6-b200 should join the catalog (§B4).

### A2.2 Model (rev. 2: reservations constrain launches)

- **New market** `Market::CapacityBlock`. `PoolKey` canonical form `"<type>|<az_id>|capacity_block"`. It is **never an eviction pool**.
- **Driver `ReservationInventory`** (WP R-RES), shared by Capacity Blocks, ODCR, GCP calendar mode and reserved neocloud nodes:
  - Each reservation: `{ id, pool, count, start_utc, end_utc, usable_end_utc, kind }`, with `usable_end = end − 30 min` (60 for UltraServers) for Capacity Blocks and `= end` for ODCR.
  - A launch for a role whose market is `reserved` **binds a slot of a specific reservation** (lowest id with a free slot; deterministic). The instance records `reservation_id`. The slot is released when the instance terminates, not at notice.
  - **Concurrent slot capacity is enforced across roles and replacements.** With one slot, a replace-at-notice policy cannot have two live instances in the reservation; the second launch takes the fallback.
  - **Fallback** when no slot is free: `reservation_fallback = "reject" | "on_demand" | "spot"`. A fallback instance is priced in its own market and reported separately.
  - **Interval check.** The whole simulated use interval, from the first launch (including pending, boot and warm-up) to the latest possible termination (window end plus drain), must lie inside [start, usable_end]. The planner rejects violations (`reservation_window`); the driver asserts at launch as a second line.
- **Charges.** Reserved instances carry 0 per-instance usage; the reservation fee is the cost, so there is no credit and no double count.
  - `charge = "full_purchase"`: count × rate × purchased term (≥ 24 h for Capacity Blocks). **The headline for one-off comparisons**: a 13 h run on a 24 h block pays for 24 h.
  - `charge = "allocated"`: count × rate × |W|, labelled "allocated slice of a prepaid deployment" (it assumes the rest of the term is used elsewhere at equal value; it books only 54% of the fee in the 13 h / 24 h example).
  - ODCR: billed at on-demand per reserved slot whether used or not; SPs may then apply to it (§A3.2).
- **Price input.** The provider file gets `[[capacity_block_price]]` per (type, region): `usd_per_instance_hour`, `as_of` and `source`. Prices are dynamic, so `cb_price_factor` is an experiment axis.
- **Tests:** an over-capacity replacement (one slot, replace-at-notice → fallback), a use interval crossing `usable_end`, a use interval starting before `start` (both block boundaries), fallback billing.

## A3. Commitments: Savings Plans, RIs, ODCR (and other providers' equivalents)

### A3.1 Semantics (AWS) (S45, S7, S8)

- **Savings Plans:** 1 or 3 years, with all, partial or no upfront payment; "save up to 72%".
  - Coverage per hour: RIs apply first, then EC2 Instance SPs, then Compute SPs. Each plan applies "to the usage with the highest savings percentage first", and "Each hour's commitment can only be used within that hour and cannot be carried over" (the unused commitment is paid).
  - **"Spot Instances are not covered by Savings Plans."** SPs do not cover Capacity Blocks either.
- **June 2025 cut:** "P5 - up to 45% reduction, P5en - up to 26%, P4d and P4de - up to 33%". It applies to on-demand from 2025-06-01 and to SP purchases after 2025-06-04. P6-B200 SPs became available (S7). Our od.json (2026-11-24) is post-cut.
- **Reserved Instances:** AWS recommends SPs over RIs. P5 RI availability is UNVERIFIED (third-party Vantage shows a 3-yr p5 "reserved" rate of $23.777/h). Model RIs only through `rate_commitment`, as a sensitivity.
- **ODCR:**
  - Billed "at the equivalent On-Demand rate whether you run instances in reserved capacity or not", per second with a 60 s minimum.
  - SPs and regional RIs apply to ODCR charges, and "Discounts are preferentially applied to instance usage before covering unused Capacity Reservations."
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
| `rate_commitment { pools, count, rate_factor }` | Up to `count` concurrently running matching instances per hour are covered: their list value is credited in full, and count × list rate × rf per hour is paid regardless | AWS standard RIs, GCP resource CUDs, Azure reservations |

- **Sequential allocation against residual usage** (S45): per UTC hour, RIs (`rate_commitment`) first, then EC2 Instance SPs, then Compute SPs. Each product covers the residual list value left by the previous ones, items ordered by savings percentage (1 − rf) descending, ties by SKU name then instance id. An RI and two SPs can therefore never claim the same usage.
- **Usage per item:** `BillingRules::gross(i, [h, h+3600) ∩ W)` at the on-demand list price (already exists).
- **UTC-hour budget and partial hours.** Hours are on the price clock (UTC). For the first and last hours that W cuts, fee and budget are both prorated by |h ∩ W| / 3600, and only in-window usage is eligible. This is an approximation (AWS applies a full hour's budget to a full hour's usage, and the out-of-window usage is unknown), labelled as such. Each hour's fee and credit settle into the `ts_fleet` interval containing max(h, W.start).
- **`cover_base` is a candidate-specific purchase scenario**, not a price. With `on_demand_base = "n_min"`, the planner sizes the commitment to the candidate's on-demand base and records the assumptions:
  - `purchase = "new"` (default for the headline sensitivity): a new 1-yr no-upfront plan; `utilization = 1.0` assumes the commitment is fully used year-round by this or equal-value work (0.5 is a sensitivity: the per-run-hour fee scales by 1/u).
  - `purchase = "existing_spare"`: the fee is sunk; covered usage costs 0 at the margin. This answers a different question ("we already own spare coverage") and is reported separately.
  - The policy (`purchase`, term, utilization, sizing rule) is scenario → `env_id`; the resolved $/h is per candidate → execution identity (§4.0).
- Over-commit, under-commit and `"none"` are sensitivities.
- **Settlement in outputs:** commitment fee and credit are fleet-level, not per instance; they are counted once, in `ts_fleet.cost_commitment_usd` (§4.2).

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
| **GCP** Spot VMs | Capacity reclaim; no max runtime unless set (`maxRunDuration`, 30 s–120 d); legacy preemptible: 24 h cap. DWS flex-start: queued, ≤ 7 d lease (S27) | Best-effort shutdown "up to 30 seconds", optionally preceded by a **preemption notice duration of 120 s** (create-time option; default 0) (S10) | "Spot prices can change up to once every day"; up to 91% off. A3 High in us-central1 is only ~40% off ($52.70 vs $88.49), with a ~5× spread across regions (S10, S47) | Per-second, 1-min minimum; **"preempts … less than one minute after they are created, you are not billed"** (VM, GPU, local SSD) (S10) | A3 H100, A3 Ultra H200, A4 B200 (spot/flex/reservation only, no on-demand), G2 L4, G4 RTX PRO 6000; no L40S (S47) | **Daily preemption rate per type and zone, 30 days, plus 1-year price history** (`capacity-history`, Pre-GA). The rate is preempted ÷ *all stopped* Spot VMs, **not a hazard and not usable for ranking** (S34). SkyServe A100 correlation (S31) (medium) | **A for price, B for hazard** |
| **Azure** Spot VMs | Capacity, or price above the user max (max −1 = capacity-only); eviction = deallocate (default) or delete | "30 seconds' notice"; Scheduled Events `Preempt` best effort "up to 30 seconds prior"; `SpotRebalanceRecommendation` up to 15 min (preview) (S11) | Variable by region and SKU; 90-day history in Resource Graph. ND H100 v5 spot $18.17 vs $98.32 pay-as-you-go (−81%); **H200 and GB200 spot meters at or above pay-as-you-go** (S48) | **Per full minute, seconds dropped** (S48); no refund (Spot). **Spot Plus (preview): no charge if evicted within 60 min; notice 30 s–2 min** (S49) | ND H100 v5 (8×H100), NC H100 NVL ×1/×2, NC A100 v4, NCv6 RTX PRO 6000; H200/GB200 nominal only; no L40S/B200 found | **"Eviction rates are quoted *per hour* … a 10% chance of being evicted within the next hour, based on historical eviction data of the last 7 days"** (portal); Resource Graph uses 28 trailing days (S11). A first-party *constant-hazard equivalent*; it does not identify age dependence, per-AZ hazards or shock severity. Whether Resource Graph rows match the capacity-only population is checked in W0 | **B+** (bracket from buckets) |
| **Nebius** preemptible VMs | Capacity for regular VMs **or** price above the user's optional max | **60 s SIGTERM**, then SIGKILL (S22) | **Market price, repriced up to every 15 min and uncapped (can exceed on-demand)**, since 2026-10-08 for H100/H200/B200/B300/RTX PRO 6000; L40S flat (S23) | Per-second; stopped VMs not charged for compute; volumes billed (S24) | H100, H200, B200, B300, RTX PRO 6000, L40S | None published (low) | **B** (best-documented neocloud) |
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

**Rev. 2 framing for every provider below.** Provider runs are **terms-only comparisons under shared synthetic capacity scenarios**: every provider sees the same synthetic capacity process, and only the terms differ (notice, refund, billing granularity, price process, market). The borrowed process is calibrated so that its **realized one-hour instance-loss probability after victim mapping** matches the target (an Azure bucket or a bracket point), not its raw event rate. A provider counts as **modelled** only when W0/P2 confirms (1) a launchable region/SKU/market combination, (2) pinned AISim timing support for its GPU, and (3) a documented, or explicitly assumed and labelled, network configuration.

1. **Azure (implement first; delete policy only).** Its portal publishes a per-hour eviction probability p; h = −24·ln(1 − p) per instance-day is the **constant-hazard equivalent** (it does not identify age dependence, per-AZ hazards or shock severity). The 0–5%, 5–10%, 10–15% and 15–20% buckets give h ∈ [0, 1.23), [1.23, 2.53), [2.53, 3.90) and [3.90, 5.36)/day. **The 20+% bucket has no upper end and no midpoint**: it is run as a labelled assumption bracket (p ∈ {0.2, 0.4, 0.6} → h ≈ {5.4, 12.3, 22.0}/day), never as a calibrated point. W0 confirms the actual Resource Graph rows and whether they describe the capacity-only population before any calibration. Azure also offers price eviction (`PriceCap`, §A1.5) and **Spot Plus** (first-60-min refund for capacity reclaims only; 30 s–2 min notice). Billing is per full minute, rounded **down**, which needs a negative settlement (§B2). Spot discounts exist only for H100/A100/RTX PRO 6000 sizes. Deallocate is T2 stop: out of scope. Grade B+.
2. **GCP (implement).** Default config: best-effort shutdown ≤ 30 s (0 s is the sensitivity). With the 120 s preemption notice: **120 s of usable lead** by default (conservative; the ≤ 30 s best-effort shutdown is not counted), 150 s as an upper-bound sensitivity. First minute free (refund horizon 60 s, capacity preemption only). Prices are **regional**, change at most daily at **midnight US/Pacific**, may have gaps, and come from the published effective intervals. A3 machine-type prices already bundle the GPUs; the adapter never adds GPU SKUs to bundled VM rates (Google's primary accelerator-optimized pricing table is the SKU evidence). **The GCP preemption rate is not used to rank pools**: it is a share of all stops, so a pool with more voluntary stops looks safer. Grade A (price), B (hazard).
3. **Nebius (implement as the neocloud).** Best-documented neocloud interruptible tier and the one **fast, uncapped** price process (15 min, can exceed on-demand); 60 s notice. **W0 first checks the first-party live price page `nebius.com/spot-prices` for history** before any synthetic multiplier; a collector is the fallback, `pool_constant` at the posted minimum × {1, 1.5, 2, 3} the last resort. Disks survive preemption, so repeated replacements accumulate volumes unless the volume cleanup policy (§A4 `lifecycle = "retain"`, `cleanup_after_s`) is modelled. Grade B.
4. **CoreWeave (deferred).** The 7 min is a node-removal maximum: cordon at T0, drain at T0 + 2 min, 30 s grace, so the workload can be gone after ≈ 150 s. Modelling it needs the warning, the cordon and the workload deadline as separate times; deferred until a policy uses the early warning. Grade B−.
5. **Together AI (optional, after CoreWeave).** ≤ 5 min hard maximum; the same warning/deadline split applies. Grade B−.
6. **Do not implement as spot providers:**
   - Vast.ai: eviction depends on our own bid, which breaks exogeneity (arch §5).
   - OCI: no modern GPUs.
   - Crusoe, TensorDock, Hyperbolic, Fluidstack: opaque.
   - Salad: consumer GPUs.
   - Alibaba, Tencent, DigitalOcean: thin GPU match.

   Add **Lambda, RunPod and SF Compute as price points** (on-demand and order-book prices) for the F1 envelope. Azure Retail meters are **price evidence only** until W0 verifies deployment eligibility (region, quota, SKU availability).

**Recommendation (rev. 2):** implement **Azure (delete), GCP and Nebius** as terms-only provider files, each gated on the three "modelled" checks above; **CoreWeave deferred**; price points for Lambda, RunPod and SF Compute.
- Notice ladder: 0–30 s (GCP default, Azure) → 60 s (Nebius) → 120 s (AWS; GCP with the notice option; Azure Spot Plus up to 2 min). Refund ladder: none (Azure, Nebius) → 1 min (GCP) → 60 min (AWS, Azure Spot Plus).
- Every non-AWS hazard carries its `hazard_source` label, and claims read "same synthetic capacity, different terms", never "cloud X evicts less".

## B1. GCP provider semantics (`providers/gcp.toml`, billing rules `gcp_v1`)

| Term | Value | Model |
|---|---|---|
| Notice | Best-effort shutdown "up to 30 seconds"; optional create-time `preemptionNoticeDuration` 120 s before it (default 0) (S10) | Default config: `lead_s = 30` (sensitivity 0). With the notice option: `lead_s = 120` (conservative), 150 as an upper-bound sensitivity |
| Max runtime | Spot: none unless `maxRunDuration` / `terminationTime` (30 s–120 d); preemptible: 24 h hard cap (S10) | `max_runtime_s` (optional): a scheduled provider kill at running_at + cap with the usual notice. Preemptible only (sensitivity) |
| Termination action | STOP (default) or DELETE | DELETE only (STOP is T2, as on AWS) |
| Billing | Per-second after a 1-min minimum; no charge if preempted < 1 min after creation (S10, S47) | `generic_v1 { granularity_s = 1, minimum_s = 60, refund = { kind = "provider_kill_within", horizon_s = 60, causes = ["capacity"] } }`; a `max_runtime` stop is not refundable |
| Price | "can change up to once every day"; regional; boundaries at midnight US/Pacific, possible gaps; 1-year history via `capacity-history` (S10, S34, S47) | `trace`/`pool_constant` with clock `day_us_pacific`, from published effective intervals; A3 VM rates already include GPUs (no SKU addition) |
| Commitments | Resource CUDs up to 55% (GPUs included); flexible CUDs cover only G2 (21%/43%) and G4 (16%/42%) and **exclude Spot**; no sustained-use discounts on accelerator-optimized GPUs; DWS flex-start (10 min–7 d lease, up to 53% off); DWS calendar (≤ 90 d, pay for the whole duration) (S47) | `rate_commitment`; `spend_commitment` (G2/G4 only); calendar as a `ReservationInventory` entry (§A2.2); flex-start as on-demand with a launch-wait distribution (0 or 90–7,200 s), a sensitivity |
| Network | A3 High 1.0 Tbps, A3 Mega 1.8 Tbps, A3 Ultra/A4 3.2 Tbps RDMA + 400 Gbps gVNIC; 2 Gbps/vCPU general cap; outside the VPC 3 Gbps per flow, 7 Gbps per NIC; **no burst credits** (S47) | `nic_total_gbps`, `nic_protocol_cap_gbps.rdma`, `single_flow_gbps.ip = 3` for internet paths; `burst` absent |
| Transfer | Same zone free; inter-zone $0.01/GiB (search snippet of the pricing page; UNVERIFIED on the rendered page); internet $0.12/$0.11/$0.085 per GiB by tier (S47) | `TransferPricing` |
| Weight source | GCS→VM same region free (UNVERIFIED); per-client throughput unknown → 48 Gbps default (labelled) | `weight_source_gbps` absent |

## B2. Azure provider semantics (`providers/azure.toml`, `azure_v1`)

| Term | Value | Model |
|---|---|---|
| Notice | "30 seconds' notice"; Scheduled Events best effort up to 30 s; `SpotRebalanceRecommendation` up to 15 min (preview) (S11) | `lead_mixture { lead_s = 30 }`; the rebalance signal maps to `early_signal_s` (exists in `Notice`, unused; T2) |
| Eviction type | Capacity only (`maxPrice = -1`: "won't be evicted for pricing reasons … never be charged above the standard price"), or price-or-capacity with a max price (S11) | Capacity: the hazard process. Price: `PriceCap` (A1.5) |
| Eviction policy | Deallocate (default; disks billed, quota held) or Delete | `delete` only; deallocate is T2 stop |
| Billing | "We charge for the number of full minutes your virtual machine is running" (S48): per minute, **rounded down**, no stated minimum; no refund (Spot) | `generic_v1 { granularity_s = 60, rounding = "down", minimum_s = 0, refund = none }`. Gross accrues per second; the end settlement is **negative**: billed − gross = floor(life/60)·60 − life seconds (a 59 s lifetime settles −59 s to 0). Signed settlement is allowed by `final_bill_split.v1` |
| Spot Plus (preview) | "If Azure evicts a Spot Plus VM to reclaim capacity within the first 60 minutes, the VM's usage isn't charged"; notice 30 s–2 min; price = premium over Spot (S49) | Sensitivity provider variant `azure_spot_plus`: `refund = provider_kill_within 3600`, `lead_s ∈ {30, 120}`, price factor sweep |
| Price | Variable; Retail Prices API spot meters; Resource Graph 90-day history (S11, S48) | `trace`, `quantize = "none"`, from the Resource Graph history |
| Eviction data | Per-hour eviction probability buckets (portal, 7-day basis; Resource Graph, 28 days) (S11) | `hazard_source = "azure_bucket:28d"`; the synthetic capacity process is calibrated to the bucket's realized 1-h loss probability; bounded buckets sweep both ends, the 20+% bucket uses the labelled assumption bracket (§B0) |
| GPUs / prices (eastus, Linux) | ND96isr H100 v5 $98.32 pay-as-you-go / $18.17 spot; reservations 1-yr ≈ $62.92/h, 3-yr ≈ $43.16/h; NC40ads H100 v5 $6.98 / $1.56; ND H200 v5 spot = pay-as-you-go (no discount) (S48) | catalog |
| Network | ND H100 v5: 8 × 400 Gb InfiniBand + 80 Gbps Ethernet; per-VM egress cap, ingress unmetered; no burst (S48) | `nic_protocol_cap_gbps = { rdma = 3200, ip = 80 }`, IP cap on egress only (a template change: separate tx/rx caps, which IL NIC edges already have) |
| Transfer | Intra-AZ and **inter-AZ free** (since 2024); inter-region NA $0.02/GB; internet $0.087/GB after 100 GB free (S48) | `TransferPricing` |

## B3. Nebius provider semantics (`providers/nebius.toml`, `nebius_v1`)

| Term | Value (S22–S24) | Model |
|---|---|---|
| Notice | 60 s SIGTERM, then SIGKILL | `lead_mixture { lead_s = 60 }` |
| Triggers | Capacity for regular VMs; spot price above the user's optional max | Hazard process, plus `PriceCap` (A1.5) when a max is set |
| Price | Market; repriced up to every 15 min; uncapped (can exceed on-demand); L40S flat; first-party live page `nebius.com/spot-prices` | `trace` (clock `quarter_hour`) if W0 finds history on the live page or a collector has run; otherwise `pool_constant` at the posted minimum × a sweep factor |
| Billing | Per-second; stopped-VM compute not charged; volumes billed on provisioned size | `granularity_s = 1, minimum_s = 0, refund = none`; volumes through `extras.ebs`-style block storage with `lifecycle = "retain"` and a `cleanup_after_s` policy |
| State on preemption | VM stopped, volumes kept, no auto-restart for standalone VMs | `terminate` semantics for our fleet (a replacement is a new launch); the stopped VM is unbilled |
| GPUs | H100, H200, B200, B300, RTX PRO 6000, L40S (per-GPU prices; 8-GPU nodes for HGX) | `[[instance_type]]` per node shape |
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

## C3. Implementation: IL patch 18 (bucket edges in `Flows`; rev. 2 event and allocation rules)

**State per bucket edge:** `Bucket { tokens, max, base, burst, mode: Burst | Base, resume_at_tokens }`. Mode depends **only on bucket state**, never on the allocation, so the allocation at an instant is one max-min fill with fixed capacities (cap = `burst` in Burst mode, `base` in Base mode). The rev. 1 rule "re-run the allocator with burst if unsaturated at base" is dropped: it was allocation-dependent and needed a feasibility argument across several empty edges. With state-driven modes no iteration is needed: transitions happen only at events, and each event dirties the rates.

1. **Token integration from moved bytes.** In `advance`/`drain_to` over [t, t + dt], each bucket edge integrates `M` = bytes actually credited to flows crossing it, including flows whose latency expired inside the interval (from that instant), and flows that completed or were cancelled inside it (up to that instant). `tokens += base·dt − M`, clamped to [0, max]. With no flows, M = 0 (idle refill).
2. **Depletion event (Burst → Base).** In Burst mode with edge rate u > base: `t_dep = tokens / (u − base)`. It enters `next_completion_delay` only if `t_dep ≥ ε` (one engine time tick). If `tokens < (u − base)·ε`, the transition is applied immediately inside `ensure_rates` (no zero-delay wakeup). At the event: tokens = 0, mode = Base, **rates marked dirty**, reallocated.
3. **Resume event (Base → Burst).** In Base mode, tokens grow at `base − u ≥ 0`. The edge resumes Burst when `tokens ≥ resume_at_tokens = min(max, (burst − base) × 1 s)` (hysteresis: every Burst episode lasts ≥ 1 s at full use, which bounds the event count). The resume time enters `next_completion_delay` under the same positive-progress rule; at the event the rates are marked dirty. The hysteresis is a discretization of an unknown AWS implementation, labelled; it delays at most `resume_at_tokens` bytes of burst per episode.
4. **Invariant:** in Base mode the delivered aggregate on the edge is ≤ base at every instant (tested with several flows and a second bottleneck).
5. **Multi-edge consistency.** Several bucket edges (e.g. the source TX and destination RX of a migration) transition independently at their own events; because capacities are fixed between events, one max-min fill per event is feasible by construction.
6. **Estimates.** `project_completions` and the migration-time estimate integrate piecewise: rate u until the edge's depletion time, then u × base / u_edge (proportional scaling of the flow's share at the base cap) after it. **Kill-deadline admission uses this piecewise estimate**, so a flow that would miss the deadline after depletion is not admitted on a peak-only estimate. The proportional post-depletion share is an approximation (exact for a single flow), labelled.
7. **Read-only snapshot.** `bucket_level_at(edge, t)` returns tokens extrapolated from the last integration at the current rates, clamped, without mutating state; outputs use it.
8. **Replacement and NIC reuse.** `set_bucket` always installs a full (× `initial_fill`) bucket; if IL reuses an edge slot for a replacement's NIC, the bucket is reset, never inherited.

- **Driver:** `start_running` calls `set_bucket` instead of `set_edge_capacity` + the `C_NIC` event when `nic_burst_model = "bucket"`. The `C_NIC` path stays for `"schedule"`.
- **Config:** run.v2 has **no** `nic_burst_model`; it always means `schedule` (the legacy behaviour, so legacy burstable runs keep their meaning under their ids). run.v3 requires the key whenever a burstable type is in the catalog. `burst_s` keeps its meaning as D, defining `max`. `bucket_initial_fill = 1.0`.
- **Tests (R2a):** the analytic cases of §C5.1; a shared destination RX edge carrying a weight load and a migration, with one flow completing and one cancelled exactly at depletion; the zero-delay guard (tokens just above zero at a reallocation); resume hysteresis; NIC slot reuse on replacement; piecewise estimate vs kill deadline; bit-identity of every existing flows test without buckets.
- **Determinism:** buckets depend only on the flows. The goldens use p5 (not burstable), so **no golden moves**; a new legacy burstable fixture (g6e.xlarge, run.v2, schedule) pins the legacy meaning (§4.4).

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

## 4.0 Identity contract (rev. 2; gate G-ID)

Three projections, **frozen jointly**: Rust (`spotlab/src/driver/build/manifest.rs`, authoritative) and Python (`tools/planner/runner.py`) implement the same canonical-JSON projection, checked by shared test vectors (`tests/vectors/ids_v3.json`, run by both `cargo test` and `pytest`).

| Projection | Contains | Excludes |
|---|---|---|
| `env_id` (scenario) | `[environment]`, `[lifecycle]`, `[network]` as today; `[pricing]` **policy** (model, stat, window id, clock, `price_cap`); reservation/commitment **policy** (product, term, `purchase`, utilization, sizing rule, fallback, `charge`); **input digests**: provider file sha256 (bytes), price rows sha256, sidecar sha256 (covers clock, AZ map, archive version) | paths; rep `t0_utc`; resolved $/h, counts and purchase dollars |
| `candidate_id` | today's fields + `market_mix` (market per role; when absent, the v3 `spot_fraction` maps to it so existing candidate ids are unchanged) | env and rep fields |
| execution id (run.v3 `run_id`) | env_id, candidate_id, `rep_seed`, the rep's `t0_utc`, resolved per-pool constants, resolved purchase quantities and $/h, resolved `nic_burst_model` | paths |

- **run.v3 `run_id`** is the hash of that canonical projection, not of the raw TOML bytes, so relocating inputs leaves every id unchanged, while a same-path edit of a digested file changes `env_id`.
- **Load-time verification:** a run.v3 loader hashes each referenced input and fails on a mismatch with its declared digest (`input_digest_mismatch`). A same-path provider edit can no longer change results under the old id.
- **run.v2 (legacy rule):** ids, semantics and loader unchanged (raw-TOML `run_id`, path-valued `provider`, schedule burst model). The new features (`[pricing]` other than `discount`, reservations, commitments, extras, `price_cap`, buckets) require run.v3; a run.v2 file with them is rejected. For v2 the planner records the provider file digest in its ledger at first execution and refuses to resume or merge a run whose provider digest has since changed.
- **Grouping:** reps of one cell share `env_id` and `candidate_id` (different `t0_utc`, different execution id); candidates of one cell share `env_id` even when their resolved `cover_base` dollars differ.
- **`spec_hash`** still hashes the experiment file bytes (`plan/common.py:147`), as intended.
- **Tests (G-ID):** relocation (move every input → identical ids); same-path mutation (v3: load fails; v2: resume refused); rep grouping (two reps, one env_id); candidate grouping (two candidates with different resolved purchases, one env_id); market mix changes `candidate_id`; the legacy burstable fixture (§4.4).

## 4.1 `env_id` / `spec_hash` (superseded by §4.0)

Rev. 1 put all of `[pricing]` and `[[commitment]]` into `env_id` and relied on "omitted at default" keys plus an opt-in `provider_digest` beside a path. That split cells across reps and candidates (per-rep offsets and per-candidate dollars in the grouping key) and left relocation and same-path edits unsound. §4.0 replaces it.

## 4.2 Outputs v1 impact (additive only)

| Artifact | Change | Present when |
|---|---|---|
| `Bill` / `summary.bill` / `instances.jsonl` `bill` | `extras: { ebs, s3_requests, fixed, egress_nat }` | `[extras]` set |
| `summary.json` | `commitment: { fee, covered_credit, by_hour_n }`, `reservations: { fee, charge, fallback_instances }`; `bill.total` includes fee − credit once | the feature set |
| `ts_fleet` | `cost_commitment_usd` (**signed**: fees − credits + reservation fees, assigned to the interval containing max(hour start, W.start)), `cost_extras_fixed_usd` | the respective feature set; schema id `ts_fleet.v2` (new columns only) |
| `ts_role` | `cost_extras_usd` (per-instance extras on the `final_bill_split` usage/settlement rule) | `[extras]` set; `ts_role.v2` |
| `ts_role` | `nic_tokens_min_frac` (min over the role's burstable NICs of `bucket_level_at` / max at interval end; null without buckets). **`ts_replica` stays v1** | buckets present; `ts_role.v2` |
| `final_bill_split` | **Stays v1.** It already delegates usage to `gross`, so price steps need no new rule. Signed end settlements (Azure round-down, refunds) are already in its contract | — |
| manifest `components.provider` | `pricing`, `reservations`, `commitments`, `extras`, `hazard_source`, `input_digests` keys | run.v3 with the feature set |

- `outputs.json` `files[...].schema` carries the new ids. `tools/common/outputs_schema.py` gains the v2 tables with v1 as a column subset, so readers accept both.
- **One total, each item counted once.** `bill.total` = Σ instance usage and settlement + transfer + extras + commitment fees − commitment credits + reservation fees. The reconciliation invariant becomes Σ `cost_total_usd` (ts_role) + Σ `transfer_usd` + Σ `cost_extras_usd` + Σ `cost_extras_fixed_usd` + Σ `cost_commitment_usd` (ts_fleet) = `bill.total`. (Rev. 1 added the commitment net on both sides.)
- **Mixed versions.** Every run's index row records its per-file schema ids. Upgrading a run to v2 tables happens only by re-execution or backfill (burst.md §4a), never by rewriting files in place. Analysis loaders refuse to concatenate v1 and v2 of one table unless the caller asks explicitly for the common v1 column subset.
- Nothing changes at legacy settings: run.v2 runs write exactly today's files.

## 4.3 Planner impact

- `plan/cells.py`:
  - a `pricing` axis (`model`, `stat`, `trace_offset_s` sweep);
  - resolution of `pool_constant` to per-pool $/h from the pinned file;
  - `discount` stays a valid axis only with `model = "discount"`.
- `search3.py` dominance (lower-price pruning, `search3.py:306`) is **disabled** (logged `dominance_disabled`) whenever `pricing.model ≠ "discount"` or the market mix contains anything but spot/on-demand under one discount: a cheaper spot shape can be dearer on demand, or cheaper only on average while traces cross. Re-enabling needs a static proof over every relevant market, pool, time and operational constraint. **This guard (P3a) lands before any non-discount planning.**
- `feasibility.py`: `type_has_no_price` resolves per market. A Capacity-Block-only type is feasible in the `capacity_block` market only.
- New `spot_fraction`-like candidate axis `market_mix` (spot / on_demand / capacity_block / committed on-demand). v3 `spot_fraction` maps to it, unchanged when absent.
- `analysis/ff_rebill.py` stays **enabled only for `discount` and `pool_constant`** (constant per-pool ratios, exact) with no reservations, commitments, extras or price cap. For every other cell it is **disabled** and the siblings run for real: a whole-window ∫p ratio cannot recover daily bills or different startup and standby spans. A lossless rebill (from instance timelines, the pinned series and a Python port of the billing rule with shared vectors) may replace it later, but only after one real replay sibling matches it across a price step and a daily boundary.
- Robustness alternatives gain `provider = ["gcp", "azure", "nebius"]` (provider files as F7 alternatives) and `pricing = ["discount:0.6"]`.

## 4.4 Goldens

The default AWS configuration for **existing fixtures** is:
- `discount` pricing;
- no commitments or extras;
- the bucket installed only on burstable types (none in the fixtures).

**All 13 goldens stay byte-identical** (they are run.v2). New goldens: `legacy_g6e_schedule` (run.v2, burstable g6e.xlarge, no key → schedule; pins the legacy meaning, R6), `g6e_bucket_pd` (run.v3, P/D hand-offs draining a bucket), `trace_price` (price steps inside lifetimes, the 09:59:40 refund case), `commitment_sp` (the $100/$60 case) and `reservation_cb` (over-capacity fallback).

---

# Part 5. Work packages (rev. 2 order, with gates)

Sizes: S ≤ 0.5 day, M ≈ 1 day, L ≈ 2–3 days of agent time. "R" = Rust core, "P" = Python. WPs in the same wave can run in parallel.

| WP | Wave | Lang | Content | Tests / gate | Size |
|---|---|---|---|---|---|
| **P1** Price data ingestion and validation — **may start now** | 0 | P | `prices.spot.v1` schema + adapters (Zenodo archive, `DescribeSpotPriceHistory` JSON, SkyPilot history, Azure Retail API, GCP effective intervals); pinned us-east-1 2026-11 file; sidecar with archive version, source sha256, extraction recipe, clock, AZ map; coverage/gap report; verbatim AWS FAQ and CB/SP tables pinned in sources | schema validation, step semantics, round trip, gap detection, digest stability | M |
| **W0/P2** Provider evidence audit — **may start now** | 0 | — / P | Azure Resource Graph rows and population; GCP regional price intervals and A3 bundling; Nebius live price page history; launchable region/SKU/market, AISim timing support and network per provider; per-type SP rates; p5e CB regions. **No runtime provider TOMLs** (those are R5b) | every fact cited (S-numbers); a "modelled" checklist per provider | M |
| **G-ID** Contract freeze | gate | — | §4.0 identity projections, §A1.6 trace start selection, §4.2 reconciliation, signed settlement; adversarial review | reviewed doc + `ids_v3.json` vectors | S |
| **R1** Pricing trait and clocks | 1 | R | `PoolKey`-keyed `price_per_s`, `next_change_after`, `usage()` cuts, `PoolConstant`, `Trace`; price clock vs age clock; cause-aware refund plumbing | the §A1.3a vectors (09:59:40 case, user counterpart, post-window refund), bit-identity with constant prices, Σ gross = usage | M |
| **P3a** Conservative dominance guard | 1 | P | disable pruning outside `discount` (§4.3) | plan byte-identity for existing specs; guard fires on per-pool prices | S |
| **R2a** IL bucket allocator and event rules | 1 | R | §C3 rules 1–8 inside IL `Flows` (no driver wiring) | §C3 test list, §C5.1–2, flows bit-identity without buckets | L |
| **P3b** Planner trace start selection and ids | 2 | P | §A1.6 common interval and coverage errors; §4.0 projections (Python mirror); `pool_constant` resolution; `market_mix` | `ids_v3.json` vectors shared with Rust; relocation / mutation / grouping tests | M |
| **R-RES** Reservation inventory and admission | 2 | R + P | driver `ReservationInventory`, slot binding, fallback; planner interval check | over-capacity replacement, both block boundaries, fallback billing | M |
| **R5a** PriceCap availability and cause-aware refunds | 2 | R | §A1.5 lifecycle; `kill_cause`; refund `causes` | launch refusal and retry, notice not cancelled, merged simultaneous events, per-cause refunds | M |
| **R3** Commitment settlement | 3 | R | `spend_commitment`, `rate_commitment`, sequential allocation, partial hours | the $100/$60 case, RI → Instance SP → Compute SP on shared usage, ties, partial first/last hours | M |
| **R4** Extras and transfer paths | 3 | R | `Bill.extras`, EBS with its own volume lifecycle, S3 GETs, NAT, `weight_source.path` | bills with/without extras; byte-identity at legacy settings | M |
| **R5b** provider.v3 runtime + TOMLs | 3 | R + P | generic billing ids, `rounding = "down"` with negative settlement, `max_runtime_s`; `providers/{azure,gcp,nebius}.toml` for providers that passed the W0 checklist | per-provider billing timelines (GCP 60 s refund, Azure 59 s → 0, Nebius volumes) | M |
| **R6** End-to-end bucket wiring and outputs | 3 | R | `set_bucket` at launch, `nic_burst_model`, `ts_role.v2`/`ts_fleet.v2`, run.v3 loader with digest verification | §C5.4 end to end (hand-offs, migrations, weight loads); goldens unchanged; `legacy_g6e_schedule` + new goldens; reconciliation | M |
| **P4** Analysis | 4 | P | outputs_schema v2 + mixed-version refusal; `ff_rebill` restricted per §4.3; hazard_source labels | one real replay sibling vs rebill across a price step and a daily boundary (before any rebill shortcut for trace) | M |
| **F7-paired** Replay experiment | 4 | — | Part 6 paired design; decides the new-spec default | pre-declared rule | M |
| **G** Independent review of the integrated batch | 4 | — | semantic merge review (AGENTS.md rule 2) | — | M |

Held until G-ID passes: R1 integration with the planner, P3b, R-RES, R5a/b, R3, R6. R2a may be developed against its own unit tests in wave 1 but is not wired (R6) before G-ID.

# Part 6. Experiment plan

| Piece | Enables | Figure |
|---|---|---|
| D1 per-pool prices; **F7-paired** | **Paired design:** same cells, candidates, reps and `t0_utc`; arms `trace`, `pool_constant` (duration-weighted mean of the same billed series), global `discount`. Outcomes: the distribution of paired per-rep cost differences, the frequency of top-1 shape changes, and the c_A − c_F regret change. **Pre-declared rule:** `trace` becomes the new-spec default if the paired 95% CI of the regret difference (trace vs control) excludes 0, or the top-1 shape changes in ≥ 10% of cells; otherwise `pool_constant` stays. Out-of-period claims only with disjoint calendar blocks (§A1.6) | F1, F2 (robustness), F7 |
| Spot trace replay (F6) | Joint price–eviction replay only with overlapping timestamps and aligned AZ-id identities; with today's data it is an independent overlay, labelled | F6 |
| Commitments and reservations | "Committed on-demand base vs spot + recovery" break-even (`purchase = "new"`, 1-yr, u = 1.0; sensitivities u = 0.5 and `existing_spare`); Capacity Block as a third market line with `full_purchase` for one-off jobs and `allocated` for a prepaid deployment | F1 (headline sensitivity), new F1b |
| Extras | All-in cost on small types (g6e.xlarge, g7e.2xlarge): does the 1-GPU shape advantage survive storage and IPv4 overheads? | F7 |
| Token bucket | P/D on g6e.xlarge/2xlarge: TTFT vs time since launch under sustained hand-offs; F4 storms with migration on burstable types, bucket vs schedule vs sustained | F4 (network effects) |
| GCP / Azure / Nebius | **Terms-only:** one shared synthetic capacity scenario, calibrated to a realized 1-h instance-loss probability after victim mapping; regret and break-even along the notice ladder 0–30 s → 60 s → 120 s and the refund ladder; bracket points from Azure buckets (bounded buckets: both ends; 20+%: labelled assumption bracket) | F7, provider panel |
| Azure buckets | The only first-party eviction evidence outside AWS: annotate the F1 hazard axis with the constant-hazard equivalents of the bounded buckets (after the W0 population check) | F1 annotation |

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
| Q7 | Non-AWS hazards? | Shared synthetic capacity scenarios calibrated to a realized 1-h instance-loss probability; Azure bounded buckets as bracket ends, 20+% as a labelled assumption bracket; GCP rate not used; always labelled `hazard_source` |
| Q8 | Make `provider_digest` mandatory? | Superseded: run.v3 digests every input in `env_id` and verifies at load (§4.0); run.v2 keeps its raw-TOML ids with a planner-side digest check on resume |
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
- Azure NCv6 GPU counts per size;
- CoreWeave billing granularity;
- Nebius per-node InfiniBand;
- whether the SkyPilot catalog's history is a usable price series.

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
