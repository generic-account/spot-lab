# Pricing, providers and NIC token buckets (design, rev. 1, unreviewed)

Status: **design, not implemented. Needs adversarial review (AGENTS.md rule 2) before any WP starts.**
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

Rev. 0's `[verify]` markers are resolved. Items still unconfirmed are marked **UNVERIFIED** with what is missing. §R1 at the end lists the rev. 0 conclusions that rev. 1 changed.

## 0. Decisions at a glance

| # | Decision | Default vs sensitivity |
|---|---|---|
| D1 | **Per-pool, time-varying spot prices** replace the single global discount. Spot prices become a swappable input, `prices.spot.v1`: a piecewise-constant series per (type, zone). AWS GPU spot prices update about every 6 h and moved ±30% within November 2026 (p5 use1-az4: $20.00–$37.38/h; S43). **For new specs the default is `trace` replay** of a pinned month, with a per-rep start offset shared by all candidates and arms, billed by the provider rule (AWS: the price at the start of each UTC hour, S44). The `pool_constant` window median is the control. The global `discount` stays for pre-existing specs. | Default (new specs): trace. Sensitivities: pool_constant (control); global discount (legacy F1/F2 v3) |
| D2 | **Time-varying prices split billing pieces.** `Pricing` gains `next_change_after(pool, t)`, and `usage()` cuts at price changes. Provider quantization (AWS: UTC hour) lives in the `Pricing` implementation. A constant price returns `None`, which keeps the result bit-identical. | Mechanism |
| D3 | **Price never causes eviction** on AWS, GCP or Azure in the default configuration, where the max price equals on-demand. The optional `max_price` user cap gives a price-triggered eviction *source* for Azure's "price or capacity" mode and AWS user max prices. | Default: off. Sensitivity: Azure price-eviction |
| D4 | **Commitments** are a new generic layer, separate from per-instance billing. A commitment either reserves **slots** (Capacity Blocks, ODCR, GCP DWS calendar, reserved neocloud nodes) or commits **spend** (Savings Plans, RIs/CUDs as rate discounts). Slot charges are independent of instance timelines, and the covered usage is re-priced. **Savings Plans apply to neither spot nor Capacity Blocks** (S45, S3). | Default: none (list prices). Headline sensitivity: "committed on-demand base" (SP on the on-demand base), plus the Capacity Block market (p5 $47.76/h vs on-demand $55.04/h, S3) |
| D5 | **Storage, request and egress costs** become an opt-in `extras` bill block. It is absent at defaults, so bills and goldens stay byte-identical. Root/cache EBS is charged per instance-second; S3 GETs per weight load; egress per flow path class. | Default: off. One "all-in" sensitivity |
| D6 | **NIC token bucket** (IL patch 18): a bucket edge inside IL `Flows`, with accrual at baseline, consumption at actual edge usage, capacity = burst while tokens > 0, and depletion as an exact fluid event. Each instance starts with a full bucket. **Default on** for `burst` catalog entries, because it replaces a schedule that is wrong in both directions. Goldens are unaffected, since they use only sustained p5.48xlarge. | Default: bucket, size from the "5–60 min" doc range at the low end (5 min). Sensitivity: 5 / 30 / 60 min; legacy schedule `nic_burst_model = "schedule"` |
| D7 | **Providers:** implement **Azure** (the only first-party per-hour eviction probability), **GCP** (30 s default notice, configurable to +120 s; daily prices; first-minute free) and **Nebius** (60 s notice, 15-min market price) as the neocloud; CoreWeave optional (7 min notice). Survey of every provider in §B0. Non-AWS hazards come from Azure buckets or are borrowed and bracketed from the AWS fits, always labelled with `hazard_source`. | Provider alternatives (F7 robustness) plus a provider panel; not new headline axes |
| D8 | **Ids.** New inputs enter `env_id` through run.v2 keys that are **omitted at their defaults**, plus an opt-in `provider_digest`. Manifest additions are also omitted at defaults. The 13 goldens stay byte-identical. | — |

## 1. Findings that constrain the design

- **Billing is already time-aware in signature only.** `Pricing::price_per_s(type, market, t)` takes `t`, but `CatalogPricing` ignores it. `AwsLinuxV1::usage` charges each piece at `rate(a) × (b − a)`, the price at the piece start, and cuts only at transitions, the notice and `refund_from`. A time-varying price would be silently mis-integrated today. D2 fixes this.
- **The top-up is priced at `running_at`** (`billing.rs` rule 2). With a time-varying price this is a modelling choice, kept on purpose: the 60 s minimum is a launch-time charge.
- **One discount for every type.** `spot = od × (1 − discount)`, with `discount` an `[environment]` scalar (default 0.6). The local snapshot `data/raw/awsprice/advisor.json` shows us-east-1 savings ranging from 50% (g6e.xlarge) and 57% (p5.48xlarge) up to 67% (p5en) and 79% (p6-b200) (S1). A single discount therefore distorts the *type ranking* in shape selection. This is the most material pricing error in the current model.
- **The spot snapshot is stale and non-monotone.** `data/raw/awsprice/spot.js` lists p5.48xlarge spot at $57.76/h in us-east-1, which is *above* today's $55.04 on-demand. The same file has $35.72 (us-east-2) and $31.30 (us-west-2). AWS documents that spot instances "launch at the current Spot price, not exceeding the On-Demand price" (S2), so the file is stale: it predates the June 2025 cut (P5 on-demand −44%, P5en −26%, effective 2025-06-01; S7). The Nov 2026 archive puts p5 us-east-1 at $20–37/h (S43). Lesson: never derive discounts from `spot.js`; use dated history (§A1.4).
- **`env_id` hashes the provider *path*, not its contents** (`manifest.rs:92`, `runner.py:298`). Editing `providers/aws.toml` changes no id. Any new price file must enter ids by digest (D8).
- **Goldens compare `manifest.json`** (minus `commits`, `il_patches`, `relocated`), `instances.jsonl` (including each `bill`), `summary.json` and the flows. All 13 use `p5.48xlarge` with `discount = 0.6`. p5's `burst` entry has `burst_s = 0`, so it is not burstable. New bill fields, manifest fields or `il_patches` entries must therefore be absent at defaults. `il_patches` is volatile and excluded from comparison, so IL patch 18 is safe.
- **Transfer is billed same-zone only** (`record.rs:554`): weight loads and migrations, $0 on AWS. Egress returns `None`. One zone per experiment (arch §2).
- **Burst today** (`driver/mod.rs:1723`): at `running_at` the NIC total edges are set to `burst_bytes_per_s`, and a `C_NIC` external event lowers them to baseline `burst_s` later. Usage is ignored. Hand-offs and migrations are engine-submitted IL flows that the driver never sees start. **A bucket that depends on usage must therefore live inside IL `Flows`, not in the driver.**
- **`ff_rebill` assumes time-invariant price ratios** (`analysis/ff_rebill.py`). Under D1/D2 it must use ∫ p(t) dt over the window per type and market. That is still exact, because every failure-free instance covers the same window.

---

# Part A: AWS pricing, completed

## A0. Materiality

Reference fleet: 6 × p5.48xlarge, $55.04/h on-demand, spot ≈ $24/h at a 57% saving; 13 h horizon.
Small-type reference: g6e.xlarge, $1.861/h on-demand.

| Item | Effect on $/SLO-request | Verdict |
|---|---|---|
| Per-pool spot discount (A1) | 50–79% across GPU types (S1), so the type ranking flips: p5en vs p5 relative spot price differs by ~25% | **Material: default** |
| Time variation of the spot price within a run (A1) | GPU spot prices update about every 6 h (median gap 6.0 h for p5, Nov 2026) and move ±30% within a month; p5 in use1-az4 ranged $20.00–$37.38/h (S43). A 13 h run sees about 2 updates. Prices differ by AZ as well (use1-az1 flat at $37.38) | **Material: default** (`trace`). The per-AZ level is material for zone choice |
| Price↔hazard correlation | Plausible (tight capacity raises both), unmeasured | Sensitivity only, via the joint trace replay of F6 |
| Commitments: SP / RI on the on-demand base (A3) | SPs give up to 72% (EC2 Instance SP) or 66% (Compute SP) off on-demand (S45). The June 2025 cut lowered SP rates for purchases after 2025-06-04 (P5 up to 45% on the 3-yr Instance SP; S7). SPs never cover spot or Capacity Blocks. With search v3's `on_demand_base = n_min`, the on-demand base is often half the fleet | **Material: headline sensitivity.** The realistic alternative to spot is committed on-demand, not list price. Per-type SP rates come from the AWS Savings Plans price list (W0 pins them; UNVERIFIED until then) |
| Capacity Blocks (A2) | Current rates are identical in us-east-1, us-east-2 and us-west-2: p5.48xlarge $47.757/h (−13% vs on-demand), p5en $63.158 (≈ on-demand), p6-b200 $113.666 (≈ on-demand $113.93), p5e $54.924 (S3). Eviction-free and prepaid | **Material: sensitivity** (new market); the guaranteed-capacity baseline |
| ODCR (A3) | On-demand price whether used or not; buys launch certainty. Matters only with `availability = windowed` refusing on-demand launches | Sensitivity only (pairs with `on_demand_guaranteed`) |
| EBS root + model cache (A4) | gp3 $0.08/GB-month, per-second with a 60 s minimum (S4): 500 GB ≈ $0.055/h, 0.1% of p5, **3% of g6e.xlarge** | Noise for p5, **material for 1-GPU types**; in the all-in sensitivity |
| S3 GETs for weight loads (A4) | $0.0004 per 1k GETs (Price List API, S4): 140 GB in 16 MB ranges ≈ 8.75k GETs ≈ $0.0035 per load. S3→EC2 in the same region is free | Noise |
| Intra-AZ transfer | $0 | Noise (already modelled) |
| Cross-AZ transfer (A5) | $0.01/GB in each direction (Price List API, S5), so $0.02/GB round trip. Cross-AZ P/D hand-offs at 1 GB/s would cost ≈ $72/h, more than a p5 | Noise in one zone; **prohibitive** for splitting P/D across zones (consistent with the whole-replica-per-zone rule) |
| Internet egress (A5) | $0.09/GB for the first 10 TB after a 100 GB/month aggregate free tier (S5). Responses are kB per request: ≈ $0.09 per million requests | Noise. Weights pulled through a NAT gateway: $0.045/GB processing + $0.045/h (S5), ≈ $6.30 per 140 GB load ≈ 20% of a spot p5-hour per replacement; an S3 gateway endpoint is free: **sensitivity** |
| Billing granularity, 60 s minimum, first-hour refund | Already modelled; the refund is material at high hazard (already an F7 alternative) | Keep |
| Public IPv4 ($0.005/h, S5), EKS $0.10/cluster-h, ALB/NLB $0.0225/h + LCU (S46) | Fleet-constant overheads, < 0.3% on small types | Noise; `extras.fixed_*` for the all-in sensitivity |

**Recommended default set:**
- trace-replayed per-pool spot price, billed at the UTC-hour price;
- per-second billing, 60 s minimum, first-hour refund;
- same-zone transfer $0.

**Sensitivities, in priority order:**
1. committed on-demand base (SP);
2. Capacity Block market;
3. `pool_constant` control (median of the same month);
4. all-in extras (EBS, NAT egress, IPv4);
5. global discount sweep (legacy, kept for continuity with F1/F2 v3);
6. ODCR.

## A1. Spot prices

### A1.1 Semantics (AWS)

- **Price setting:** "The Spot price of each instance type in each Availability Zone is set by Amazon EC2, and is adjusted gradually based on the long-term supply of and demand for Spot Instances." Spot instances "launch at the current Spot price, not exceeding the On-Demand price" (S2).
- **Observed cadence:** the Nov 2026 archive has a median of about 120 records per GPU pool per month. That is roughly one update every 6 h; about 100–110 of them change the price (S43). "Gradual" is not "constant" at a 13 h horizon.
- **Billing:** "You pay the Spot price in effect at the beginning of each UTC hour", metered per second (Spot FAQ, S44; read through a summarizing fetcher, so the quoted fragment is verbatim but the surrounding text may not be). Model: `trace` with `quantize = "utc_hour"`. p(t) is the series value at the start of the UTC hour containing t, so each billed piece is cut at UTC-hour boundaries where the quantized price changes. The run needs `t0_utc` (simulation t = 0 maps to a UTC instant): the series start plus the rep offset.
- **Max price:** the default (no max) "will never exceed the On-Demand price"; "if the Spot price rises above your maximum price, Amazon EC2 interrupts your Spot Instance" (S2). With the default, price never interrupts (D3).
- **History:** 90 days via `DescribeSpotPriceHistory` (S2). Long archive: Zenodo `ericpauley/aws-spot-price-history` (CC BY 4.0). It has monthly `.tsv.zst` files with columns `az-id instance-type product price timestamp`, all regions, 2023-02 onward. **Gap: 2026-03 to 2026-06** (S43). SkyPilot catalog git history is a fallback; whether its history is usable is UNVERIFIED (S9).

### A1.2 Input schema `prices.spot.v1` (generic, provider-agnostic)

A JSONL data file plus a meta sidecar (schemas §0.2):

```
{"pool_type":"p5.48xlarge","zone":"us-east-1a","t_s":0.0,"usd_per_hour":23.71}
```

- The sidecar holds `{schema, provider, region, source, fetched, t0_utc, currency:"USD", unit:"per_instance_hour"}`.
- Times are seconds relative to `t0_utc`. The adapter `tools/adapters/spot_prices.py` converts AWS `DescribeSpotPriceHistory` JSON, SkyPilot catalog snapshots, Azure Retail Prices API exports and GCP SKU snapshots.
- Validation: each pool's points are sorted and non-negative, and a step within a pool must change the value.

### A1.3 Pricing implementations (`spotlab-core/src/provider/pricing.rs`)

| Id | Behaviour |
|---|---|
| `discount` (today's `CatalogPricing`) | spot = od × (1 − d). Default **only for v2/v3 specs written before this design**, so the F1/F2 v3 ids are unchanged |
| `pool_constant` (control) | Per (type, zone): a statistic of the series over a pinned calendar window, `stat = "median"` (or `"mean"`, `"p90"`), resolved **by the planner** into run.v2 `[pricing] spot_usd_per_hour = { "<type>|<zone>" = x }`. Rust stays dumb and deterministic |
| `trace` (**new default for new specs**) | Replays the series. `offset_s` maps simulation t = 0 to a series time; the planner draws it per rep from `keyed_uniform(rep_seed, ["price_offset"])` over the pinned month minus the run length. The offset is identical for every candidate and arm of a rep (a new key family, registered in schemas §0.5). `quantize = "utc_hour"` (AWS) \| `"day"` (GCP) \| `"none"` (Nebius, Azure). Past the series end the last value is held, with a warning. `next_change_after` returns the next quantized step |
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

### A1.4 Data

- Pin one file per region and month: `data/prices/aws-us-east-1-2026-11.spot.jsonl` plus meta, from the Zenodo archive (S43; about 260 MB per month for all regions, filtered to our types).
- No AWS credentials are needed. Fallback sources: the owner runs `aws ec2 describe-spot-price-history` once (90 days), or the SkyPilot catalog history.
- The adapter records which source was used. Pools are AZ **ids** (`use1-az4`); the run's zone name maps to an AZ id per account, which the meta records.
- Robustness: a second month (2026-10) as an alternative input.

### A1.5 Interaction with eviction

- Default: none, since AWS does not evict on price (D3).
- Sensitivity `max_price` (§B2 Azure "price or capacity"): `[environment] price_eviction = { max_usd_per_hour = x }`.
  - A new environment component **`PriceCap`** emits a pool event with severity 1 for the pool's spot instances when p(t) crosses x upward.
  - These are ordinary `PoolEvent`s with `cause = "price"`, so victim mapping, notice, refund (AWS: a price interruption is provider-initiated) and every policy work unchanged.
  - Exogeneity holds: prices are an input and are never affected by our fleet (the price-taker assumption, arch §13).

## A2. Capacity Blocks for ML

### A2.1 Semantics (AWS) (S3)

- **Supported types:** p7-rubin, p6-b300, p6-b200, p5.4xlarge, p5.48xlarge, p5e, p5en, p4d/p4de and trn. UltraServer blocks: P6e-GB200, Trn2/3, P7-VeraRubin.
- **Terms:** "a reservation duration of one to 14 days or a multiple of 7 days, up to 182 days". Start up to 8 weeks ahead; offerings can start in as little as 30 min. At most 64 instances per block and 256 across blocks.
- **Price:** "depends on available supply and demand at the time of purchase … After you've reserved a Capacity Block, the price doesn't change"; "charged up front"; "Capacity Block cancellations aren't allowed"; "There is no additional charge for unused time"; Linux OS fee $0. "Savings Plans and Reserved Instance discounts don't apply to Capacity Blocks."
- **End of block:** blocks end at 11:30 UTC. "With 30 minutes … left … any instances … begin terminating" (60 min for UltraServers), and EventBridge warns 10 min before that.
- **Extensions:** in 1-day steps up to 14 days and 7-day steps up to 182 days, not guaranteed.
- **Current list rates** (identical in us-east-1, us-east-2 and us-west-2): p5.48xlarge $47.757/h, p5en $63.158, p6-b200 $113.666, p5e $54.924. The next price update is scheduled for January 2027. An older snapshot had p5 at $34.608, so rates move between updates.
- p5e has no on-demand price in our catalog; it becomes priceable through this market. p5.4xlarge (1×H100) and p6-b200 should join the catalog (§B4).

### A2.2 Model

- **New market** `Market::CapacityBlock`. `PoolKey` canonical form `"<type>|<zone>|capacity_block"`.
  - It is **never an eviction pool**: the environment process sees no events, and availability always launches within the reserved count.
  - It is billed through a **slot commitment** (A3.2), not per-instance usage: the instance's own `usage()` is charged at 0 and the slot charges the block rate for the whole block term.
- **Costed window vs block term.** A run's window (~13 h) is shorter than the 1-day minimum. Charge the block **pro rata over its term**: the block is bought regardless, and the run is a stationary slice. Each slot costs `rate × |W|` in the window, used or not. Label the result `amortized`.
  - Alternative (sensitivity): `charge = "term"` charges the whole term to the window, the right comparison for a one-off 1-day job.
- **End-of-block.** Inside the window this is irrelevant unless the window crosses `block_end − 30 min`. The planner rejects such placements (`cb_window_crosses_end`). F4-style "block expiry as a scheduled correlated loss" is a possible later experiment, not in scope.
- **Price input.** The provider file gets a `[[capacity_block_price]]` table per (type, region): `usd_per_instance_hour`, `as_of` and `source`. Capacity Block prices are dynamic, so a sweep factor `cb_price_factor` is an experiment axis.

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

A new trait, evaluated once per run at the end, like `bill()`. It never affects simulation, so the
run's dynamics and ids are unchanged except through the new keys.

```rust
pub trait Commitment: Send + Sync {
    /// Fleet-level charges and credits over the costed window, from per-instance gross usage.
    fn settle(&self, instances: &[&PhysicalInstance], window: (Time, Time),
              price: &dyn Pricing, billing: &dyn BillingRules) -> CommitmentBill;
}
pub struct CommitmentBill { pub fee: f64, pub covered_credit: f64, pub by_hour: Vec<(Time, f64, f64)> }
```

| Implementation | Semantics | Providers |
|---|---|---|
| `slot_reservation { pools, count, usd_per_slot_hour, charge = "amortized" \| "term", interruptible = false }` | fee = count × rate × \|W\| (or the term); every instance in the reserved pool consumes a slot, and its usage is credited back in full (`covered_credit` = its gross) | AWS Capacity Blocks, AWS ODCR (rate = on-demand), GCP DWS calendar mode and future reservations, Azure capacity reservations, neocloud reserved nodes |
| `spend_commitment { usd_per_hour, rate_factor_by_type, eligible_markets = ["on_demand"], period_s = 3600 }` | Per clock hour h of the window: E_h = Σ eligible on-demand gross in h at list price; covered list $ C_h = min(E_h, commit / rf), credit = C_h × (1 − rf); fee = commit per hour | AWS Compute SP and EC2 Instance SP, GCP flexible CUD, Azure savings plan |
| `rate_commitment { pools, count, rate_factor, period_s = 3600 }` | Up to `count` concurrently running eligible instances per hour are billed at rate × rf; count × rate × rf × hours is paid regardless | AWS standard RIs, GCP resource CUDs, Azure reservations |

- Per-hour coverage uses `BillingRules::gross(i, [h, h+3600) ∩ W)`, which already exists. Coverage order across types within an hour is highest-discount first; ties break by type name (deterministic).
- **Search interaction:** with `on_demand_base = "n_min"`, the planner sizes the commitment to the on-demand base (`commit = "cover_base"`). The resolved $/h is written into run.v2. Over-commit, under-commit and `"none"` are sensitivities.
- **Settlement in outputs:** commitment fee and credit are fleet-level, not per instance. Each settles hourly into the `ts_fleet` interval holding the hour start (§4).

## A4. Storage and requests (opt-in `extras`)

| Charge | Model | Default |
|---|---|---|
| EBS root/cache | `ebs = { gb = 200, usd_per_gb_month = 0.08, extra_throughput_mbps = 0, usd_per_mbps_month = 0.06, extra_iops = 0, usd_per_iops_month = 0.005 }` (gp3, S4) per instance, "billed in per-second increments, with a 60-second minimum" (S4), from volume creation (≈ launch; `pending` included) to the end | off |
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
- **KV migration and hand-offs** stay same-zone until two-zone placement. When it lands, flows record their path class, and cross-zone bytes are charged ×2 each way, as `TransferPricing::cost_usd` already does.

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
| **GCP** Spot VMs | Capacity reclaim; no max runtime unless set (`maxRunDuration`, 30 s–120 d); legacy preemptible: 24 h cap. DWS flex-start: queued, ≤ 7 d lease (S27) | Best-effort shutdown "up to 30 seconds", optionally preceded by a **preemption notice duration of 120 s** (create-time option; default 0) (S10) | "Spot prices can change up to once every day"; up to 91% off. A3 High in us-central1 is only ~40% off ($52.70 vs $88.49), with a ~5× spread across regions (S10, S47) | Per-second, 1-min minimum; **"preempts … less than one minute after they are created, you are not billed"** (VM, GPU, local SSD) (S10) | A3 H100, A3 Ultra H200, A4 B200 (spot/flex/reservation only, no on-demand), G2 L4, G4 RTX PRO 6000; no L40S (S47) | **Daily preemption rate per type and zone, 30 days, plus 1-year price history** (`capacity-history`, Pre-GA). The rate is preempted ÷ *all stopped* Spot VMs, **not a hazard** (S34). SkyServe A100 correlation (S31) (medium) | **A for price, B+ for hazard** |
| **Azure** Spot VMs | Capacity, or price above the user max (max −1 = capacity-only); eviction = deallocate (default) or delete | "30 seconds' notice"; Scheduled Events `Preempt` best effort "up to 30 seconds prior"; `SpotRebalanceRecommendation` up to 15 min (preview) (S11) | Variable by region and SKU; 90-day history in Resource Graph. ND H100 v5 spot $18.17 vs $98.32 pay-as-you-go (−81%); **H200 and GB200 spot meters at or above pay-as-you-go** (S48) | **Per full minute, seconds dropped** (S48); no refund (Spot). **Spot Plus (preview): no charge if evicted within 60 min; notice 30 s–2 min** (S49) | ND H100 v5 (8×H100), NC H100 NVL ×1/×2, NC A100 v4, NCv6 RTX PRO 6000; H200/GB200 nominal only; no L40S/B200 found | **"Eviction rates are quoted *per hour* … a 10% chance of being evicted within the next hour, based on historical eviction data of the last 7 days"** (portal); Resource Graph uses 28 trailing days (S11). This is a first-party hazard on our axis | **A−** (hazard bracket from buckets) |
| **Nebius** preemptible VMs | Capacity for regular VMs **or** price above the user's optional max | **60 s SIGTERM**, then SIGKILL (S22) | **Market price, repriced up to every 15 min and uncapped (can exceed on-demand)**, since 2026-10-08 for H100/H200/B200/B300/RTX PRO 6000; L40S flat (S23) | Per-second; stopped VMs not charged for compute; volumes billed (S24) | H100, H200, B200, B300, RTX PRO 6000, L40S | None published (low) | **B** (best-documented neocloud) |
| **CoreWeave** Spot Node Pools (CKS, GA 2026-03) | Capacity reclaim; the pool auto-scales back | **Up to 7 min**: cordon + `pending-preemption` label at T0, drain at T0+2 min, SIGTERM (30 s grace), node gone by T0+7 min (S25) | Posted list price, changeable "in CoreWeave's sole discretion" (S26) | Granularity unverified; no refund terms | HGX H100/H200/B200, L40S, RTX PRO 6000 (not GB200/GB300) | None (low) | **B−** |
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
- **GPU hazard is far above CPU hazard.** SkyServe measured spot GPU availability of 16.7–90.4% vs 95.6–99.9% for CPU, and Advisor GPU types sit mostly in the >20% bucket (S31, S33).
- **Hazard may depend on age:** a bathtub for GCP preemptible (S36); Salad's hazard falls with tenure (S41). Our environment process is age-free. Age-dependence is a candidate F7 alternative, outside this design.
- **No public per-instance trace exists for H100/H200/B200 spot on any provider.** Every current-GPU result is a regime map over hazard, as arch §13 already says.

**Narrative, ranked by value to the report:**

1. **Azure (implement first; delete policy only).** It publishes the only first-party eviction rate that converts directly to our hazard axis: a per-hour eviction probability p maps to h = −24·ln(1 − p) per instance-day. The 0–5%, 5–10%, 10–15%, 15–20% and 20+% buckets give h ∈ [0, 1.23), [1.23, 2.53), [2.53, 3.90), [3.90, 5.36) and ≥ 5.36/day. They overlap our AWS per-AZ fits (2.3, 9.8 and 19/day), and our whole low-hazard sweep (≤ 1/day) sits inside the lowest bucket. Use the 28-day Resource Graph value (`hazard_source = "azure_bucket:28d"`); the portal's 7-day value is a sensitivity. Correlation and shape are borrowed from the AWS fits. Azure also offers user-selectable price eviction (our `PriceCap`, A1.5) and **Spot Plus**, whose first-60-min refund and 30 s–2 min notice make it a natural AWS-like sensitivity. Billing is per full minute, rounded **down**, which needs a `rounding = "down"` option (§B4). Spot discounts exist only for H100/A100/RTX PRO 6000 sizes; H200 and GB200 spot carry no discount. Deallocate is T2 stop: out of scope. Grade A−.
2. **GCP (implement).** Default notice is ≤ 30 s, and an optional 120 s preemption notice makes it ≤ 150 s. Both are cheap to model, and together they span the notice range on one provider. It has a first-minute free rule (refund horizon 60 s, vs AWS's 3,600 s). Prices change at most daily (`quantize = "day"`). `capacity-history` gives a year of prices (A for price). Its preemption rate is a share of all stops, not a hazard, so hazards are borrowed from the AWS fits and bracketed ×{0.3, 1, 3}, and the GCP rate is used only to rank pools. Spot discounts on A3 are shallow in us-central1 (~40%) and vary ~5× across regions: region choice dominates. Grade A (price), B+ (hazard).
3. **Nebius (implement as the neocloud).** It has the best-documented interruptible tier of any neocloud, and it is the one provider whose price process is **fast-moving and uncapped**: repriced every 15 min, able to exceed on-demand. It exercises the `trace` price model and price-triggered eviction (with the optional max price), and its 60 s notice sits between GCP and AWS. With no rate data, the AWS hazard is borrowed and bracketed ×{0.3, 1, 3}. Nebius shows only a "from" minimum, so a price series must be collected. Until one exists, run `pool_constant` at the posted minimum × {1, 1.5, 2, 3}. Grade B.
4. **CoreWeave (optional, cheap after Nebius).** Its 7-minute cordon → drain → delete timeline is a distinctly *long* notice, the best test of whether notice-time migration closes the spot gap. A provider file on the generic billing rules is S-sized. Grade B−.
5. **Together AI (optional).** Its ≤ 5 min notice with auto-replacement is close to CoreWeave, so implement at most one of the two. Grade B−.
6. **Do not implement as spot providers:**
   - Vast.ai: eviction depends on our own bid, which breaks exogeneity (arch §5).
   - OCI: no modern GPUs.
   - Crusoe, TensorDock, Hyperbolic, Fluidstack: opaque.
   - Salad: consumer GPUs.
   - Alibaba, Tencent, DigitalOcean: thin GPU match.

   Add **Lambda, RunPod and SF Compute as price points** (on-demand and order-book prices) for the F1 envelope.

**Recommendation (unchanged set, reordered in rev. 1):** implement **Azure (delete), GCP and Nebius**, optionally CoreWeave, plus price-point entries for Lambda, RunPod and SF Compute.
- The notice ladder then spans 30 s (GCP default, Azure) → 60 s (Nebius) → 120 s (AWS; Azure Spot Plus up to 2 min) → 150 s (GCP with the 120 s option) → 7 min (CoreWeave). The refund ladder spans none (Azure, Nebius) → 1 min (GCP) → 60 min (AWS, Azure Spot Plus). Together they are the most report-relevant axes these providers add.
- Every non-AWS hazard carries its `hazard_source` label.
- Provider comparisons are stated as "same hazard, different terms", never as "cloud X evicts less".

## B1. GCP provider semantics (`providers/gcp.toml`, billing rules `gcp_v1`)

| Term | Value | Model |
|---|---|---|
| Notice | Best-effort shutdown "up to 30 seconds"; optional create-time `preemptionNoticeDuration` 120 s before it (default 0) (S10) | `lead_mixture { lead_s = 30 }`; sensitivity `lead_s = 150` |
| Max runtime | Spot: none unless `maxRunDuration` / `terminationTime` (30 s–120 d); preemptible: 24 h hard cap (S10) | `max_runtime_s` (optional): a scheduled provider kill at running_at + cap with the usual notice. Preemptible only (sensitivity) |
| Termination action | STOP (default) or DELETE | DELETE only (STOP is T2, as on AWS) |
| Billing | Per-second after a 1-min minimum; no charge if preempted < 1 min after creation (S10, S47) | `generic_v1 { granularity_s = 1, minimum_s = 60, refund = { kind = "provider_kill_within", horizon_s = 60 } }` |
| Price | "can change up to once every day"; GPU spot shallow on A3 in us-central1; 1-year history via `capacity-history` (S10, S34, S47) | `trace` with `quantize = "day"`; per-instance $/h = VM + GPU SKUs (adapter) |
| Commitments | Resource CUDs up to 55% (GPUs included); flexible CUDs cover only G2 (21%/43%) and G4 (16%/42%) and **exclude Spot**; no sustained-use discounts on accelerator-optimized GPUs; DWS flex-start (10 min–7 d lease, up to 53% off); DWS calendar (≤ 90 d, pay for the whole duration) (S47) | `rate_commitment`; `spend_commitment` (G2/G4 only); calendar as `slot_reservation`; flex-start as on-demand with a launch-wait distribution (0 or 90–7,200 s), a sensitivity |
| Network | A3 High 1.0 Tbps, A3 Mega 1.8 Tbps, A3 Ultra/A4 3.2 Tbps RDMA + 400 Gbps gVNIC; 2 Gbps/vCPU general cap; outside the VPC 3 Gbps per flow, 7 Gbps per NIC; **no burst credits** (S47) | `nic_total_gbps`, `nic_protocol_cap_gbps.rdma`, `single_flow_gbps.ip = 3` for internet paths; `burst` absent |
| Transfer | Same zone free; inter-zone $0.01/GiB (search snippet of the pricing page; UNVERIFIED on the rendered page); internet $0.12/$0.11/$0.085 per GiB by tier (S47) | `TransferPricing` |
| Weight source | GCS→VM same region free (UNVERIFIED); per-client throughput unknown → 48 Gbps default (labelled) | `weight_source_gbps` absent |

## B2. Azure provider semantics (`providers/azure.toml`, `azure_v1`)

| Term | Value | Model |
|---|---|---|
| Notice | "30 seconds' notice"; Scheduled Events best effort up to 30 s; `SpotRebalanceRecommendation` up to 15 min (preview) (S11) | `lead_mixture { lead_s = 30 }`; the rebalance signal maps to `early_signal_s` (exists in `Notice`, unused; T2) |
| Eviction type | Capacity only (`maxPrice = -1`: "won't be evicted for pricing reasons … never be charged above the standard price"), or price-or-capacity with a max price (S11) | Capacity: the hazard process. Price: `PriceCap` (A1.5) |
| Eviction policy | Deallocate (default; disks billed, quota held) or Delete | `delete` only; deallocate is T2 stop |
| Billing | "We charge for the number of full minutes your virtual machine is running" (S48): per minute, **rounded down**, no stated minimum; no refund (Spot) | `generic_v1 { granularity_s = 60, rounding = "down", minimum_s = 0, refund = none }` |
| Spot Plus (preview) | "If Azure evicts a Spot Plus VM to reclaim capacity within the first 60 minutes, the VM's usage isn't charged"; notice 30 s–2 min; price = premium over Spot (S49) | Sensitivity provider variant `azure_spot_plus`: `refund = provider_kill_within 3600`, `lead_s ∈ {30, 120}`, price factor sweep |
| Price | Variable; Retail Prices API spot meters; Resource Graph 90-day history (S11, S48) | `trace`, `quantize = "none"`, from the Resource Graph history |
| Eviction data | Per-hour eviction probability buckets (portal, 7-day basis; Resource Graph, 28 days) (S11) | `hazard_source = "azure_bucket:28d"`: h ∈ the bucket's [−24 ln(1−p_lo), −24 ln(1−p_hi)) per instance-day; sweep the bracket ends and the midpoint |
| GPUs / prices (eastus, Linux) | ND96isr H100 v5 $98.32 pay-as-you-go / $18.17 spot; reservations 1-yr ≈ $62.92/h, 3-yr ≈ $43.16/h; NC40ads H100 v5 $6.98 / $1.56; ND H200 v5 spot = pay-as-you-go (no discount) (S48) | catalog |
| Network | ND H100 v5: 8 × 400 Gb InfiniBand + 80 Gbps Ethernet; per-VM egress cap, ingress unmetered; no burst (S48) | `nic_protocol_cap_gbps = { rdma = 3200, ip = 80 }`, IP cap on egress only (a template change: separate tx/rx caps, which IL NIC edges already have) |
| Transfer | Intra-AZ and **inter-AZ free** (since 2024); inter-region NA $0.02/GB; internet $0.087/GB after 100 GB free (S48) | `TransferPricing` |

## B3. Nebius provider semantics (`providers/nebius.toml`, `nebius_v1`)

| Term | Value (S22–S24) | Model |
|---|---|---|
| Notice | 60 s SIGTERM, then SIGKILL | `lead_mixture { lead_s = 60 }` |
| Triggers | Capacity for regular VMs; spot price above the user's optional max | Hazard process, plus `PriceCap` (A1.5) when a max is set |
| Price | Market; repriced up to every 15 min; uncapped (can exceed on-demand); L40S flat | `trace` once a series is collected (collector `tools/adapters/nebius_prices.py` polls the public price page, owner-run); otherwise `pool_constant` at the posted minimum × a sweep factor |
| Billing | Per-second; stopped-VM compute not charged; volumes billed on provisioned size | `granularity_s = 1, minimum_s = 0, refund = none`; volumes through the `extras` block-storage charge |
| State on preemption | VM stopped, volumes kept, no auto-restart for standalone VMs | `terminate` semantics for our fleet (a replacement is a new launch); the stopped VM is unbilled |
| GPUs | H100, H200, B200, B300, RTX PRO 6000, L40S (per-GPU prices; 8-GPU nodes for HGX) | `[[instance_type]]` per node shape |
| Network | Egress and ingress free; per-node InfiniBand unverified | `TransferPricing` zeros; `nic_*` marked `assumed` until W0 verifies |

**CoreWeave** (optional, S25–S26):
- Notice: `lead_s = 420`, with the cordon at T0 counting as the notice.
- The drain at T0+120 s is a policy detail. Our drain starts at the notice, which slightly overstates the usable lead; the result is labelled as such.
- Generic billing rules; granularity UNVERIFIED (the old docs say per minute), defaulting to per-second with a sensitivity of 60 s; egress free.

## B4. Interface changes (generic)

- **`provider.v3`** (a v2 file still loads; v3 adds optional tables):
  - `[billing]` gains `rules = "generic_v1"` and `rounding = "up" | "down"` (default `up`, today's behaviour; Azure rounds down). `AwsLinuxV1` is renamed internally to `GenericBillingV1`, with `ID` aliases `aws_linux_v1`, `gcp_v1`, `azure_v1` and `nebius_v1`, since every surveyed provider fits (granularity, minimum, refund kind). `aws_linux_v1` remains byte-identical.
  - `refund` gains `kind = "provider_kill_within"` with any horizon (AWS 3600, GCP 60?).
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
- **Fresh bucket at launch: B = B_max.** Each new instance, including every replacement, is new hardware with a new allowance (AWS: "receives the maximum number of network I/O credits at launch", S6). Warm-start instances at t = 0 also start full, which is optimistic for long-lived ones; option `initial_fill = 1.0` (default) | x.
- Sub-caps (IP/RDMA) and single-flow limits stay as they are. Only the NIC **total** edges carry buckets, matching the current schedule.

## C2. Parameters

B_max = (r_burst − r_base) × D, where D is the documented full-burst duration from full.

| Type | base / burst (Gbps) | D = 5 min | D = 60 min |
|---|---|---|---|
| g6e.xlarge | 2.5 / 20 | 17.5 × 300 = 5,250 Gbit ≈ 656 GB | 7.9 TB |
| g6e.2xlarge | 5 / 20 | 4,500 Gbit ≈ 563 GB | 6.75 TB |

- **Default: D = 300 s** (the low end of the documented range, as `aws.toml` uses today), per direction.
- **Sensitivity:** D ∈ {300, 1800, 3600}. A per-type measured value can replace D. The best published measurement is Uta et al., NSDI 2020 (S14), on c5.xlarge: burst ~10 Gbps for "approximately ten minutes of full-speed transfer", then ~1 Gbps, refill ~1 Gbit token/s, and at the cap "transmission at the capped rate is sufficient to keep it from filling back up" (consistent with accrual = baseline − usage). That implies B_max ≈ 9 Gbps × 600 s ≈ 5,400 Gbit for c5.xlarge, about the same as our D = 300 s default for g6e.xlarge (5,250 Gbit), which supports the low-end default. No g6e/g7e measurement exists. The per-type .tb data in the Uta dataset could refine this (W0).
- **Consequence, stated up front:** a 16 GB 8B-model weight load (the only model fitting one L40S) uses ~2.4% of the default bucket. **Weight loads alone never deplete it.** The bucket matters only for sustained traffic on burstable types: P/D hand-offs (TCP, 5 Gbps single flow) and decode migrations during storms on g6e.xlarge/2xlarge. The current "burst for D from launch" schedule is therefore wrong in two ways. It *removes* burst from long-lived instances that never used it, and it *grants* burst to a hand-off-saturated instance that would have drained the bucket. The bucket is the correct default.

## C3. Implementation: IL patch 18 (bucket edges in `Flows`)

- `Edge` gains `bucket: Option<Bucket { tokens, max, base, burst }>`.
- `Flows::set_bucket(edge, Bucket)` installs one (driver at `start_running`); `clear_bucket` removes it.
- `drain_to(now)` integrates tokens per bucket edge: tokens += (base − used_rate) × dt, clamped.
- `ensure_rates`: a bucket edge with tokens > 0 has capacity = burst. With tokens = 0 it has capacity = base, and the allocator is re-run once with burst if the edge is not saturated at base.
- `next_completion_delay` returns min(next completion, next depletion = tokens / (used − base) for used > base). A depletion is an IL internal event (no driver event), so hand-offs and migrations, which the driver never sees, are covered.
- `class_stats` unchanged. New accessor `bucket_level(edge)` (read-only) for outputs.
- **Driver:** `start_running` calls `set_bucket` instead of `set_edge_capacity` + the `C_NIC` event. The `C_NIC` path is kept for `nic_burst_model = "schedule"` (legacy sensitivity).
- **Config:** run.v2 `[network] nic_burst_model = "bucket"` (the omitted default means bucket), `"schedule"`. `burst_s` keeps its meaning as D, defining B_max. `bucket_initial_fill = 1.0`.
- **Determinism:** buckets depend only on the flows, so the run stays deterministic. The goldens use p5 (`burst_s = 0`, `burst_gbps = baseline`, so no bucket is installed), and **no golden moves**. Existing unit tests of the schedule are kept under `"schedule"`.

## C4. Interactions

- **Within an instance's life:** a weight load at launch draws from a full bucket, and the bucket refills while serving. A P/D prefill instance on g6e.xlarge sending hand-offs at > 2.5 Gbps sustained drains it in ~656 GB / (u − 2.5 Gbps), e.g. ~7 min at 15 Gbps. After that, hand-offs run at baseline, the TTFT effect the `handoff-sanity` run saw at 5 Gbps but now arriving *later*.
- **Across replacements:** every replacement starts full. A storm that replaces many instances gives each new one a full bucket. The storm's contention is at the weight source and shared stores, not the buckets.
- **Eviction storms with migration:** migrations from noticed instances draw on the *source's* tx bucket and the *destination's* rx bucket. A destination that has absorbed many migrations may be at baseline when the next storm hits. This is the one place the bucket plausibly changes F4 numbers, on burstable types only.
- **EBS burst** (S6, `ac.txt`): g6e.xlarge EBS 125/625 MB/s, g6e.2xlarge and g7e.2xlarge 250/625 MB/s, documented as "maximum performance for 30 minutes at least once every 24 hours, after which they revert to their baseline performance" (S6). gp3 volumes "do not use burst performance"; gp2 is a documented token bucket (5.4 M I/O credits, full at creation, refill 3 credits/GiB/s; S15), a template for the bucket schema. This matters only if weights load from EBS: 16 GB at 625 MB/s ≈ 26 s vs 128 s at 125 MB/s (the `ac.txt` EBS table is in Mbps: 1000/5000 for g6e.xlarge, 2000/5000 for g6e.2xlarge and g7e.2xlarge, i.e. 125/625 and 250/625 MB/s). A fresh volume restored from a snapshot is lazily hydrated from S3, slower still unless Fast Snapshot Restore ($0.75 per DSU-hour) or a provisioned initialization rate (100–300 MiB/s, $0.0036/GB) is paid for (S4). At 300 MiB/s a 140 GB volume takes ≈ 8 min to initialize. Model as an optional weight source `kind = "ebs"` with its own bucket (the same `Bucket`, on the weight-source client edge, B_max = (625 − 125) MB/s × 1800 s = 900 GB, so effectively "burst for the first 30 min"). Sensitivity only. The default weight source stays S3 streaming.

## C5. Validation check (proposed)

1. **Unit (IL):** analytic cases: one flow at r_burst until B = 0, then r_base; the depletion time equals B_max / (r_burst − r_base) to 1e-9; refill under idle; two flows sharing; a bottleneck elsewhere (no depletion at u < r_base).
2. **Equivalence:** with the bucket on and a single weight load at launch, the run equals the legacy schedule with `burst_s = ∞`, byte-for-byte on flows (both burst throughout).
3. **External (optional, owner-run, a few dollars):** on one g6e.xlarge, `iperf3 -P 8` to a sustained peer for 90 min. Record the ENA `bw_out_allowance_exceeded` counter (`ethtool -S`) and the throughput every 1 s. Fit B_max and refill, and compare with D = 5–60 min. Record the result in `data/lifecycle/` with the evidence class "measured". This is the only way to replace the documented 5–60 min range with a measured D for g6e.

---

# Part 4. Ids, outputs, planner, goldens (all parts)

## 4.1 `env_id` / `spec_hash`

- `spec_hash` hashes the experiment file bytes (`plan/common.py:147`), so any new spec key changes it, as intended.
- run.v2 additions, each **omitted at its default**, so v2/v3 runs plan and hash byte-identically:
  - `[pricing]` (`model`, `spot_usd_per_hour`, `trace = { file, sha256, offset_s }`, `cb_price_factor`);
  - `[[commitment]]`;
  - `[extras]`;
  - `[network] nic_burst_model`, `bucket_initial_fill`, `weight_source.path`;
  - `[environment] price_eviction`;
  - `provider_digest` (the sha256 of the provider file bytes; written only when the spec sets `[pricing]`, or with `--provider-digest`).
- `[pricing]` and `[[commitment]]` are **env-level** (they are in `ENV_ID_SECTIONS`, added to both Rust `manifest.rs` and Python `runner.py`; an absent section contributes nothing). Prices are environment, not candidate. Commitments are arguably a candidate choice. **Decision:** the commitment *product and sizing rule* is env-level (a sweep axis), and its resolved $/h is derived per candidate but deterministic from the env plus the candidate. It is therefore not in `candidate_id`.
- **Trace files enter by content hash** (`sha256`), never by path. The same rule should eventually apply to the provider file. The `provider_digest` key above is the migration path, made mandatory in a later spec version.

## 4.2 Outputs v1 impact (additive only)

| Artifact | Change | Present when |
|---|---|---|
| `Bill` / `summary.bill` / `instances.jsonl` `bill` | `extras: { ebs, s3_requests, fixed, egress_nat }` | `[extras]` set |
| `summary.json` | `commitment: { fee, covered_credit, by_hour_n }`; `bill.total` += fee − credit | `[[commitment]]` set |
| `ts_fleet` | `cost_commitment_usd` (fee − credit, settled at hour starts), `cost_extras_fixed_usd` | the respective feature set; schema id `ts_fleet.v2` (new columns only) |
| `ts_role` | `cost_extras_usd` (per-instance extras on the `final_bill_split` usage/settlement rule) | `[extras]` set; `ts_role.v2` |
| `ts_role` / `ts_replica` | `nic_tokens_min_frac` (min over the role's burstable NICs of tokens / max at interval end; null without buckets) | burstable types present; `ts_role.v2` |
| `final_bill_split` | **v2** only when price traces are used: identical rule, but `gross` cuts at price changes. Reconciliation unchanged. The v1 label stays when prices are constant | `[pricing].model = "trace"` |
| manifest `components.provider` | `pricing`, `commitments`, `extras`, `hazard_source`, `provider_digest` keys | the feature set |

- `outputs.json` `files[...].schema` carries the new ids. `tools/common/outputs_schema.py` gains the v2 tables with v1 as a column subset, so readers accept both.
- **Nothing breaks at default settings.** The reconciliation invariant becomes: Σ `cost_total_usd` + Σ `transfer_usd` + Σ `cost_commitment_usd` + Σ extras columns = `bill.total` + commitment net.

## 4.3 Planner impact

- `plan/cells.py`:
  - a `pricing` axis (`model`, `stat`, `trace_offset_s` sweep);
  - resolution of `pool_constant` to per-pool $/h from the pinned file;
  - `discount` stays a valid axis only with `model = "discount"`.
- `search3.py` dominance (lower-price pruning, `search3.py:306`) must compare **resolved spot $/h per pool**, not on-demand. Today it assumes one discount per cell, so its static pruning would be wrong under per-pool prices. **This is a correctness fix that must land with D1.**
- `feasibility.py`: `type_has_no_price` resolves per market. A Capacity-Block-only type is feasible in the `capacity_block` market only.
- New `spot_fraction`-like candidate axis `market_mix` (spot / on_demand / capacity_block / committed on-demand). v3 `spot_fraction` maps to it, unchanged when absent.
- `analysis/ff_rebill.py`: price sums become ∫ over W of p(t) per (type, zone, market), read from the run's `[pricing]`. Commitments are re-settled per sibling, not scaled. This keeps ff_rebill exact.
- Robustness alternatives gain `provider = ["gcp", "azure", "nebius"]` (provider files as F7 alternatives) and `pricing = ["discount:0.6"]`.

## 4.4 Goldens

The default AWS configuration for **existing fixtures** is:
- `discount` pricing;
- no commitments or extras;
- the bucket installed only on burstable types (none in the fixtures).

**All 13 goldens stay byte-identical.** New goldens (WP-G2): `g6e_bucket_pd` (P/D hand-offs draining a bucket), `trace_price` (price steps inside instance lifetimes, a refund across a step) and `commitment_sp`.

---

# Part 5. Work packages

Sizes: S ≤ 0.5 day, M ≈ 1 day, L ≈ 2–3 days of agent time. "R" = Rust core, "P" = Python. WPs in the same wave can run in parallel.

| WP | Wave | Lang | Content | Tests | Size |
|---|---|---|---|---|---|
| **W0** | 0 | — | Adversarial review of this doc; pin per-type SP rates, the Azure bucket labels and the remaining UNVERIFIED items (§R1); finalize `providers/*.toml` facts | — | M |
| **R1** Pricing trait + cut points | 1 | R | `next_change_after`; `PoolKey`-keyed `price_per_s`; `usage()` cuts; `PoolConstant`, `Trace`, `ScaledTrace` | hand-computed timelines across price steps (refund across a step, top-up at `running_at`, censoring), bit-identity with constant prices, `gross` sum = usage | M |
| **R2** IL patch 18 bucket edges | 1 | R | §C3 | §C5.1–2, flows regression bit-identity without buckets | L |
| **P1** Price data adapter | 1 | P | `prices.spot.v1` schema + adapters (AWS JSON, SkyPilot catalog history, Azure Retail API), one pinned us-east-1 file | schema validation, step semantics, round trip | M |
| **P2** Provider survey → TOMLs | 1 | P | `providers/{gcp,azure,nebius}.toml` (+ optional coreweave), price-point files for Lambda/RunPod/SF Compute, `tools/env/gcp_capacity_history.py` (provider.v3), AWS catalog additions | loader tests, every fact cited in comments (S-numbers) | M |
| **R3** Commitments | 2 | R | `Commitment` trait, `slot_reservation`, `spend_commitment`, `rate_commitment`; `Market::CapacityBlock` | hourly coverage by hand, highest-discount-first ties, unused commitment, CB pro-rata | L |
| **R4** Extras + transfer paths | 2 | R | `Bill.extras`, EBS per-second, S3 GETs, NAT, `weight_source.path` | bills with/without extras; byte-identity at defaults | M |
| **R5** Generic billing ids, provider.v3 loader, `max_runtime_s`, `PriceCap` | 2 | R | §B4, A1.5 | per-provider billing timelines (GCP 60 s refund, Nebius no minimum), price-cap events deterministic | M |
| **R6** Driver wiring + outputs | 3 | R | `set_bucket` at launch, `nic_burst_model`, new ts columns, manifest keys omitted at defaults | goldens unchanged; new goldens G2; outputs reconciliation with commitments/extras | M |
| **P3** Planner | 2–3 | P | `[pricing]` resolution, `market_mix`, dominance fix on resolved prices, env-id sections, `provider_digest`, robustness provider alternatives | plan byte-identity for existing specs; per-pool dominance tests | L |
| **P4** Analysis | 3 | P | `ff_rebill` with ∫p, commitment re-settlement, outputs_schema v2, hazard_source labels in figures | ff_rebill acceptance test (one sibling real-run) with a trace price | M |
| **G** Independent review of the integrated batch | 4 | — | semantic merge review (AGENTS.md rule 2) | — | M |

Rust and Python tracks are independent until R6/P3 join on the run.v2 keys, which this doc freezes in §4.1. W0 should freeze them first.

---

# Part 6. Experiment plan

| Piece | Enables | Figure |
|---|---|---|
| D1 per-pool, time-varying prices | Re-runs F1/F2 shape selection with realistic per-AZ, per-type prices. **Check whether c_A vs c_F regret changes under trace vs pool_constant vs global discount** (cheap: `ff_rebill` with ∫p plus one held-out pass). Does price drift within a run (±30%) rival eviction losses? | F1, F2 (robustness), F7 |
| Spot trace replay | Multi-day case study with time-varying price **and** a replayed eviction trace on the same pools: is cost-per-SLO-request dominated by price drift or by evictions? | F6 |
| Commitments | "Committed on-demand base vs spot+recovery" break-even: F1 with the on-demand curve at SP rates; Capacity Block as a third market line | F1 (headline sensitivity), new F1b |
| Extras | All-in cost on small types (g6e.xlarge, g7e.2xlarge): does the 1-GPU shape advantage survive storage and IPv4 overheads? | F7 |
| Token bucket | P/D on g6e.xlarge/2xlarge: TTFT vs time since launch under sustained hand-offs; F4 storms with migration on burstable types, bucket vs schedule vs sustained | F4 (network effects) |
| GCP / Azure / Nebius (/ CoreWeave) | "Same hazard, different terms": regret and break-even along the notice ladder 30 s (GCP/Azure) → 60 s (Nebius) → 120 s + first-hour refund (AWS) → 7 min (CoreWeave); Nebius adds the fast, uncapped price process; hazard bracket ×{0.3, 1, 3} | F7, new provider panel |
| Azure buckets | The only first-party hazard evidence outside AWS: place Azure GPU sizes on the F1 hazard axis | F1 annotation |

---

# Part 7. Open questions (with defaults taken)

| # | Question | Default chosen |
|---|---|---|
| Q1 | What should new specs default to for spot prices? | `trace` (Nov 2026, per-rep offset, UTC-hour billing) for **new** specs; `pool_constant` is the control; `experiments/f1f2_v3_*.toml` keeps `discount` (ids unchanged). Compare all three in F7 |
| Q2 | Is the commitment a candidate axis or an environment axis? | Environment (sweep axis), resolved per candidate deterministically |
| Q3 | Capacity Block cost in a window shorter than the term? | Pro rata (`amortized`); `term` is a sensitivity |
| Q4 | Bucket size? | D = 300 s (the doc's lower end), sweep 300/1800/3600; replace with a measurement if the owner runs §C5.3 |
| Q5 | Bucket full at launch for warm-start instances? | Yes (`initial_fill = 1.0`); 0.5 is a sensitivity |
| Q6 | Which providers to implement? | GCP, Azure (delete), Nebius; CoreWeave optional; price points for Lambda, RunPod, SF Compute. Owner decides (§B0) |
| Q7 | Non-AWS hazards? | Borrow the AWS fits and bracket ×{0.3, 1, 3}; Azure buckets as an annotation; always labelled `hazard_source` |
| Q8 | Make `provider_digest` mandatory? | Not now (it would change every id); opt-in, mandatory from the next spec version |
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
