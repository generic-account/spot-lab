# Provider evidence audit (W0/P2)

Status: **evidence audit, 2026-12-03.** Work package W0/P2 of `pricing-providers.md` (rev. 2, Part B and Part 5).
This document holds no runtime provider TOMLs and no code; those are R5b and are built only for providers that pass the checklist below.
Sources: S-numbers are in `pricing-providers_sources.md`. S51–S58 were added by this audit; everything was fetched on 2026-12-03.

**What "modelled" means (from §B0 rev. 2).** A provider is *modelled* only if this audit confirms three things:

1. **Market:** a launchable region, GPU SKU and spot/preemptible market for a GPU we model.
2. **Timing:** pinned AISim timing support for that GPU (AISim 8d4c500a, data `aisim-data@c231f32b`, vLLM 0.32.0).
3. **Network:** a documented network configuration, or an explicit labelled assumption.

Every provider run is a **terms-only comparison under shared synthetic capacity scenarios**. Each provider gets the same synthetic capacity process, and only the terms change: notice, refund, billing granularity, price process and market. Nothing in this audit lets SpotLab say "cloud X evicts less than cloud Y".

---

## 0. Verdicts at a glance

| Provider | Verdict | Modelled GPUs (AISim system) | Notice | Refund on early interruption | Billing | Price process | Interruption-rate evidence | Grade (price / hazard) |
|---|---|---|---|---|---|---|---|---|
| **Nebius** | **Modelled** (network partly assumed) | H100 (`h100_sxm`), H200 (`h200_sxm`), B200 (`b200_sxm`), RTX PRO 6000 (`rtx_pro_6000_server`), L40S (`l40s`) | 60 s SIGTERM, then SIGKILL | None | Per second | **Market, every 15 min, uncapped (confirmed by docs and by observed prices above on-demand).** Public, unauthenticated API with 30 days of history | None published | **A− / none (borrowed)** |
| **GCP** | **Modelled** | H100 (A3 High/Mega, `h100_sxm`), H200 (A3 Ultra, `h200_sxm`), B200 (A4, `b200_sxm`), RTX PRO 6000 (G4, `rtx_pro_6000_server`) | ≤ 30 s best effort; optional 120 s notice | First minute free | Per second, 1-min minimum | Regional, changes at most daily; 1-year history via `capacity-history` (needs a GCP project; not pulled) | Daily preemption *share of stops*, zonal, 30 days (Preview; needs a project; not pulled). Not a hazard | **A (pending pull) / B** |
| **Azure** | **Modelled, delete policy** (ND H100 v5 and NC RTX PRO 6000 v6 only) | H100 SXM (ND H100 v5, `h100_sxm`), RTX PRO 6000 (NCv6 1- and 2-GPU sizes, `rtx_pro_6000_server`) | "30 seconds" (docs say "up to" and "minimum of", which conflict) | None (Spot); Spot Plus preview refunds the first 60 min | Per full minute, rounded down | Retail meter is a single current price; ND H100 v5 spot meter is a flat 18.5% of pay-as-you-go in all 24 regions; history only via Resource Graph (needs a subscription) | Per-hour eviction **buckets** (0–5 … 20+%); actual GPU rows **not pulled** (needs a subscription); population undefined in the docs | **B / B (B+ once rows are pulled)** |
| **CoreWeave** | **Deferred** (unchanged) | HGX H100/H200/B200, L40S, RTX PRO 6000 | Cordon at T0, drain at T0+2 min, 30 s grace; node removed by T0+7 min | Unverified | Unverified | Posted list price | None | B− |

**In one line:** all three candidates pass the "modelled" gate for at least one H100/H200-class and one L40S-class role. Their price and hazard evidence differ a lot. Nebius now has the best *price* evidence of any non-AWS provider, and Azure has the only first-party *hazard* evidence, but we can't read it without an Azure subscription.

---

## 1. Plain-language summary: how these clouds interrupt you, and what we can model

**What an interruption is.** On every one of these clouds, a "spot" or "preemptible" GPU is spare capacity rented cheaply. The provider can take it back when a full-price customer needs it. The three differ in four practical ways:

1. **Warning time.** Google and Azure give about 30 seconds by default, Nebius 60 seconds and AWS 120 seconds. Google can be set to give 120 seconds, and Azure's new "Spot Plus" gives up to 2 minutes. For an inference server, warning time decides whether in-flight requests can be drained or handed off, or are simply lost.
2. **What you pay for a short-lived machine.** If Google takes a machine back in its first minute, you pay nothing. Azure bills whole minutes and drops the leftover seconds, so a 59-second machine is free there too. Nebius bills every second you had it. AWS refunds the whole first hour if AWS interrupts. Azure Spot Plus (preview) refunds the first hour as well.
3. **How the price moves.** Google changes spot prices at most once a day. Azure's GPU spot meters have barely moved: the ND H100 v5 spot meter has been 18.5% of the full price in every region since late 2025 or early 2026. **Nebius is a live market.** Its price is reset up to every 15 minutes, can rise above the on-demand price (it did, briefly, in several regions in November 2026), and the full 30-day history is public.
4. **What happens to the machine.** We model only "delete on interruption" everywhere. Azure and Google can instead stop the VM and keep its disks; Nebius *always* stops it and keeps the disks. That matters for cost (kept disks are billed) but not for our fleet, since a replacement is a new launch.

**How often interruptions happen.** No provider publishes a per-instance interruption trace for modern GPUs.
- **Azure** publishes a coarse "chance of eviction in the next hour" for each VM size and region, in five buckets (0–5%, 5–10%, 10–15%, 15–20%, 20%+). A 10% hourly chance is about 2.5 evictions per instance-day if the rate were constant. The top bucket has no upper end. The docs don't say whether price-driven evictions are included, and they quote two different averaging windows (7 days in the portal, 28 days in Resource Graph). Reading the actual numbers for GPU sizes needs an Azure subscription, which we don't have.
- **Google** publishes a daily *preemption share*: of all spot VMs that stopped on a given day, the fraction Google preempted. That isn't an interruption rate: a pool where users stop many VMs themselves looks safer. It also needs a Google Cloud project to read, and Google says GPU spot VMs are always preempted during host maintenance.
- **Nebius** publishes nothing about rates. Its price series is a demand signal, not a hazard.

So SpotLab keeps one *synthetic* capacity process, calibrated so that its realized one-hour loss probability matches a target (an Azure bucket edge, or a bracket point). It runs that same process under each provider's terms. The comparison answers "how much do notice, refunds, billing and price dynamics matter?", not "which cloud is safer?".

**What we can model credibly.**
- Timing is available for H100, H200, B200 and RTX PRO 6000 on all three clouds, and for L40S on Nebius only. Google and Azure don't sell L40S; their L40S-class role is filled by RTX PRO 6000.
- Azure's popular single-GPU "NC H100 v5" uses the H100 NVL card, which AISim has no data for. It is therefore out, as are Google's L4 (G2) and A100 machines (AISim's A100 data stops at vLLM 0.14).
- Network bandwidth is documented for Google and Azure. For Nebius we know only the adapter speeds, so those figures are labelled assumptions.

---

## 2. AISim timing support (checked against the pinned data)

Checked on disk: `data/vendor/aisim_data_cache/ai-dynamo__aisim-data/c231f32bf3510fcd1addfe613d14619a79a4c24e/data/op-latency/<system>/{gemm,attention,moe,comm}/vllm/0.32.0/` and `data/vendor/aic_systems_6cd6f968/` (system YAMLs, `perf_data_reuse_manifest.yaml`, `query_versions.yaml`).

| AISim system | vLLM 0.32.0 gemm / attention / moe / comm | TP sizes in vLLM 0.32.0 allreduce data | Provider SKUs that map to it |
|---|---|---|---|
| `h100_sxm` | yes / yes / yes / yes | 2, 4, 8 | AWS p5; **Azure ND96isr_H100_v5**; **GCP a3-highgpu-{1,2,4,8}g, a3-megagpu-8g**; **Nebius gpu-h100-sxm** |
| `h200_sxm` | yes / yes / yes / yes | 2, 4, 8 | AWS p5en/p5e; Azure ND96isr_H200_v5 (no spot discount, §3); **GCP a3-ultragpu-8g**; **Nebius gpu-h200-sxm** |
| `b200_sxm` | yes / yes / yes / yes | 2, 4, 8 | GCP a4-highgpu-8g; Nebius gpu-b200-sxm(-a) |
| `b300_sxm` | yes / yes / yes / yes | (not checked) | Nebius gpu-b300-sxm |
| `l40s` | yes / yes / yes / yes | **4, 8 only** (TP 2 is served by backward fill from vLLM 0.22.0, which has 2/4/8) | AWS g6e; **Nebius gpu-l40s-a / gpu-l40s-d** |
| `rtx_pro_6000_server` | yes / yes / yes / yes | 2, 4, 8 | AWS g7e; **Azure NC*_xl_RTXPRO6000BSE_v6 (1 and 2 GPU sizes)**; **GCP g4-standard-{48,96,192,384}**; **Nebius gpu-rtx6000(-a)** |
| `h100_pcie` | **no data** (system YAML only; data dir has only `.gitkeep`) | — | Azure NC40ads/NC80adis_H100_v5 (H100 NVL 94 GB; no NVL system in AISim at all) |
| `l4` | **no data** (`.gitkeep` only) | — | GCP G2 |
| `a100_sxm` | vLLM **0.14.0 only** (`query_versions.yaml` override) | — | Azure NC A100 v4, GCP A2: not vLLM 0.32-class; excluded |

**Rules applied:**
- Fractional-GPU sizes are excluded: Azure NCv6 `NC24/36/72*` (¼ and ½ GPU) and GCP `g4-standard-{6,12,24}` (⅛ to ½ GPU). AISim times whole GPUs.
- Azure's ND H100 v5 page says "NVLINK 4.0 connectivity for communication within the VM" with "Nvidia H100 GPU (80GB)". That is the SXM part, so it maps to `h100_sxm`.
- Under §B4, a GPU without timing is loadable but rejected at planning (`gpu_without_timing`).

---

## 3. Azure

**Verdict: modelled for ND H100 v5 (8×H100) and NC RTX PRO 6000 v6 (1 and 2 GPU), delete policy only. Grade B now; B+ once the Resource Graph eviction rows are pulled.**

| Checklist item | Finding | Evidence | Status |
|---|---|---|---|
| Spot market exists for the SKU | Retail Prices API (2026-12-03, Linux, `priceType = Consumption`) has **Spot meters** for `Standard_ND96isr_H100_v5` in 24 regions, `NC144(l)ds_xl_RTXPRO6000BSE_v6` (1 GPU) and `NC288(l)ds_xl_…` (2 GPU) in 25 regions each, and `NC40ads/NC80adis_H100_v5` (H100 NVL) in 28 of 30 regions. **No L40S SKU exists on Azure**; the query for `L40S` returned nothing | S51 (local snapshot sha256 `cc7bc156…`) | Confirmed as *price evidence* |
| Launchable (region, quota, SKU restrictions) | The spot docs say Spot "can be deployed to any region, except … 21Vianet". Spot has a **separate quota pool**, and quota is raised through the standard request process. Meter presence doesn't prove the SKU is unrestricted for a given subscription; that needs `az vm list-skus --location <r> --size Standard_ND96isr_H100_v5` (restrictions) plus a spot-quota check | S11 | **UNVERIFIED** (needs an Azure subscription). Default assumption: eastus / eastus2 / westus3 are launchable, labelled `assumed` |
| GPU SKU for H100/H200-class | ND96isr_H100_v5: 8×H100 80 GB, NVLink 4.0, 8×400 Gb InfiniBand (3.2 Tbps), 96 vCPU, 1,900 GiB. eastus: **$98.32/h pay-as-you-go, $18.17/h Spot (ratio 0.185)**. The spot ratio is a flat 0.185 in all 24 regions (effective dates 2025-10-01 to 2026-01-01). **ND96isr_H200_v5: spot = pay-as-you-go ($84.80, ratio 1.00)**; only Batch "Low Priority" ($16.96) is discounted. GB200 spot = pay-as-you-go | S48, S51 | H100: confirmed. H200: market exists but **no discount**, so it is not a useful spot role (kept as a price point) |
| GPU SKU for L40S-class | NC RTX PRO 6000 BSE v6: 96 GB GDDR7 per GPU, at most 2 GPUs per VM (PCIe; no NVLink listed). `NC144lds_xl` (1 GPU) eastus $5.50 → $1.02 Spot (0.185); `NC288lds_xl` (2 GPU) $11.00 → $2.03. Ratios 0.18–0.22 across regions. The series is GA (announced first in southeastasia and westus2; meters now in 25 regions) | S52, S51 | Confirmed (substitute for L40S) |
| Excluded SKUs | NC H100 v5 (H100 NVL): no AISim data. NC A100 v4: vLLM 0.14 data only. Fractional NCv6: not whole GPUs. H200/GB200: no spot discount | §2, S51 | — |
| Notice length and mechanism | Spot overview: evicts "with 30 seconds' notice"; Scheduled Events "delivered on a best effort basis **up to** 30 seconds prior". Architecture guide: `Preempt` "at a **minimum** of 30 seconds before". These conflict; we take **30 s as a best-effort upper bound** (sensitivity 0 s). Signal: IMDS Scheduled Events `Preempt`, polled from inside the VM. Rebalance recommendation up to 15 min (Spot: "up to 15 minutes"; Spot Plus: "30 seconds – 15 minutes") | S11, S35 | Confirmed, with the wording conflict noted |
| Eviction policy | Deallocate (default; disks billed, quota held) or Delete (VM and disks deleted). We model Delete only; Deallocate is T2 stop | S11, S35 | Confirmed |
| Billing granularity | "We charge for the number of full minutes" (Linux VM pricing page): per minute, rounded down, no minimum | S48 (rev. 1 fetch; not re-fetched today) | Confirmed in rev. 1 |
| Refunds | Spot: none. **Spot Plus (preview, page dated 2026-11-05):** "If Azure evicts a Spot Plus VM to reclaim capacity within the first 60 minutes, the VM's usage isn't charged"; notice "30 seconds to 2 minutes"; runtime target "at least 60 minutes (Best Effort)"; needs feature registration and API ≥ 2026-04-01. **Spot Plus prices are not in the Retail API** ("Spot (not Spot Plus)"), only in Resource Graph | S49, S11 | Confirmed; Spot Plus price **UNVERIFIED** |
| Max price / cap | `maxPrice = -1`: "won't be evicted for pricing reasons … never be charged above the standard price". With a max price, a price rise above it evicts, with Scheduled Events up to 30 s; no automatic restart. A max price below the current price can't be launched. Changing the max price needs a deallocate | S11 | Confirmed |
| Interruption-rate evidence | Portal: "Eviction rates are quoted *per hour* … based on historical eviction data of the last 7 days." Resource Graph `SpotResources`, `type =~ 'microsoft.compute/skuspotevictionrate/location'`, `properties.evictionRate` as a string bucket ("5-10", "10-15", …), "eviction rates for the last 28 trailing days". Buckets: 0–5, 5–10, 10–15, 15–20, 20+. **The population is undefined**: no doc says whether price-driven evictions or deallocate-vs-delete are included. The only explanation is an unsourced moderator answer on Microsoft Q&A ("percentage of time … evicted in a given hour"). **The window conflicts** (7 days portal vs 28 days Resource Graph). Rows for ND H100 v5 and NCv6 were **not retrieved**: Resource Graph needs an authenticated Azure tenant, and the public Spot Advisor page shows no rates | S11, S35, S53 | **BLOCKED** (needs an Azure subscription). Calibration targets stay the bucket edges of §B0; GPU-specific buckets are unknown |
| Price history | Resource Graph `microsoft.compute/skuspotpricehistory/ostype/location`, 90 days (needs a subscription). The Retail API gives only the current meter | S11 | **BLOCKED**; flat meters suggest `pool_constant` loses little |
| Network | ND H100 v5: 8 NICs, **80,000 Mbps** aggregate Ethernet (all NICs, all destinations; "upper limits aren't guaranteed") plus 8×400 Gb InfiniBand, GPUDirect RDMA within a scale set. NCv6: `NC144*` 90,000 Mbps, `NC288*` 180,000 Mbps; no InfiniBand. Inbound not metered, outbound capped (throughput doc). No burst credits documented | S48, S52 | Documented |
| Weight source | Blob Storage per-VM throughput is not stated for these sizes | — | **Assumed** (48 Gbps default, labelled) |

**What's missing for Azure:**
1. Resource Graph eviction-rate and price-history rows for ND96isr_H100_v5 and NCv6 in the chosen regions. This needs any Azure subscription; the queries are in S11. It also needs a written statement of what population the rate covers, or failing that a labelled assumption.
2. SKU restriction and spot-quota check for one region.
3. Spot Plus prices.

Until item 1 is done, Azure runs use the §B0 bucket edges as **generic** targets, not "the ND H100 v5 bucket".

---

## 4. GCP

**Verdict: modelled for A3 High (1/2/4/8×H100), A3 Ultra (8×H200) and G4 (1/2/4/8×RTX PRO 6000). Grade A for price (once the history is pulled), B for hazard.**

| Checklist item | Finding | Evidence | Status |
|---|---|---|---|
| Spot market for H100/H200-class | **A3 High 1/2/4-GPU sizes exist *only* as Spot or Flex-start** ("you must create instances by using Spot VMs or Flex-start VMs"). A3 High 8-GPU and A3 Mega: on-demand, Spot, Flex-start, reservations. **A3 Ultra (H200) and A4 (B200): no on-demand**, only reservations, Spot or Flex-start | S54 | Confirmed |
| Zones | A3 High: us-central1-a/b/c, us-east4-a/b/c, us-east5-a, us-west1-a/b, us-west4-a (plus non-US). A3 Ultra: us-central1-b, us-east4-b, us-west1-c. G4: 17 US zones, including us-central1-b/c/f. Google: listing "isn't always available for provisioning or quota increases" | S55 | Confirmed (listing). Quota **UNVERIFIED** (spot GPU quota per region is usually requested) |
| Spot market for L40S-class | **No L40S on GCP.** G4 (RTX PRO 6000, 96 GB) offers on-demand, **Spot**, Flex-start and reservations; g4-standard-48/96/192/384 = 1/2/4/8 GPUs, PCIe P2P (no NVLink), 50/100/200/400 Gbps. G2 (L4) has Spot but no AISim data | S54 | Confirmed |
| Prices (secondary, for orientation only) | a3-highgpu-8g us-central1: $88.49 on-demand, **$52.70 Spot** (−40%); cheapest Spot region europe-north1 $9.14. a3-highgpu-1g us-central1: $11.06 / **$6.59**. g4-standard-48 us-central1: $4.50 / **$1.74**; cheapest $1.23 (us-east1, us-west1). Data dated 2026-11-29. Google's primary table renders client-side and couldn't be read. A3 Ultra spot price not found | S47 (gcloud-compute.com, secondary) | **Secondary only**; the P-adapter must use the Billing Catalog or the `capacity-history` price series |
| Notice | "The shutdown period for Spot VMs is best effort and up to 30 seconds"; the `preempted` metadata is set to TRUE first. Optional preemption notice duration 120 s (default 0); Google recommends 120 s | S10 | Confirmed |
| GPU-specific interruption | "During maintenance events, Spot VMs with GPUs are preempted by default and cannot be automatically restarted." Host maintenance is therefore a second hazard source for GPU spot | S10 | Confirmed, new. Covered by the synthetic hazard; not modelled separately |
| Eviction policy | STOP (default) or DELETE. We model DELETE | S10 | Confirmed |
| Billing / refund | Per second after a 1-min minimum; preempted within the first minute: "you are not billed" | S10, S47 | Confirmed |
| Max runtime | `maxRunDuration` / `terminationTime` optional (30 s–120 d) | S10 | Confirmed (rev. 1) |
| Max price / cap | None: no user max price on GCP Spot; prices "can change up to once every day" | S10 | Confirmed |
| Interruption-rate evidence | `gcloud beta compute advice capacity-history` (**Preview**): daily preemption rate = "Total preempted Spot VMs in a day" ÷ "Total Spot VMs that stopped running in a day", zonal, past 30 days; price history regional, past year; day boundaries at midnight Pacific. Excluded: "N1 machine types that have GPUs attached", custom types, TPUs. **A3/G4 support isn't stated either way.** Docs: preemption probability "is generally low" and varies by day and zone | S34 | **Not pulled** (needs an authenticated GCP project; see §7, decision D-W0-1). Not a hazard in any case (share of stops) |
| Network | A3 High 25/50/100/1,000 Gbps (1/2/4/8 GPU; 8-GPU uses GPUDirect-TCPX); A3 Mega 1,800 Gbps; A3 Ultra 3,600 Gbps RoCE; G4 50–400 Gbps by size; no burst credits. Egress outside the VPC: 7 Gbps per NIC, 3 Gbps per flow | S54, S47 | Documented |
| Weight source | GCS → VM throughput not documented per type | — | **Assumed** (48 Gbps default, labelled) |

**What's missing for GCP:**
1. The `capacity-history` price series (one year, regional) and preemption-share series (30 days, zonal) for a3-highgpu-{1,8}g and g4-standard-{48,96} in us-central1. This needs any GCP project with Compute enabled.
2. Spot GPU quota confirmation.
3. A3 Ultra spot price.
4. Inter-zone transfer price (still UNVERIFIED from rev. 1).

---

## 5. Nebius

**Verdict: modelled for H100 (eu-north1), H200 (eu-north1/2, eu-west1, us-central1), B200 (us-central1, me-west1), RTX PRO 6000 (us-central1, uk-south2, eu-south1) and L40S (eu-north1; flat price). Grade A− for price (a trace is feasible; history is rolling 30 days), no hazard evidence (borrowed).**

| Checklist item | Finding | Evidence | Status |
|---|---|---|---|
| Preemptible market exists | "You can run preemptible VMs on all VM platforms with GPUs" (`allowed_for_preemptibles: true`). **The public price API returned live preemptible prices** for 13 (platform, region) pools on 2026-12-03, with `effectiveTime` within the last hour for most | S22, S56 (local snapshot) | Confirmed |
| Platforms and regions (H100/H200-class) | `gpu-h100-sxm`: eu-north1 only; presets 1 or 8 GPU. `gpu-h200-sxm`: eu-north1, eu-north2, eu-west1, us-central1. `gpu-b200-sxm`: us-central1; `-a`: me-west1. 8-GPU presets are the only GPU-cluster (InfiniBand) presets | S57 | Confirmed |
| L40S-class | `gpu-l40s-a` (Intel): 1-GPU presets only, eu-north1. `gpu-l40s-d` (AMD): 1/2/4 GPU, eu-north1. "NVIDIA L40S preemptible instances are excluded from spot pricing and billed at the current flat rate" (from $0.74 Intel / $0.90 AMD per GPU-h vs on-demand from $1.55 / $1.82). `gpu-rtx6000` (us-central1) and `-a` (uk-south2, eu-south1): 1 or 8 GPU | S57, S23 | Confirmed. L40S has no entry in the spot-price API (flat) |
| Notice | "Compute sends a `SIGTERM` signal 60 seconds before stopping the VM", then `SIGKILL` | S22 | Confirmed |
| Eviction policy | Always STOP: "Compute stops the VM without deleting or restarting it"; volume data preserved; local SSDs lost; dynamic IPs lost; recovery policy `FAIL` only. Triggers: capacity ("needs resources to launch a regular VM in the same region") or price above the pricing-policy max | S22 | Confirmed. Our fleet treats it as terminate; volumes need the §A4 `retain` lifecycle |
| Billing | Billing unit "1 second"; "Computing resources of stopped VMs are not charged"; volumes charged; no minimum stated | S24 | Confirmed |
| Refunds | None documented | S22, S24 | Confirmed (absence) |
| Max price / cap | **Uncapped.** Docs: "Spot prices aren't capped and can rise above the on-demand service rates." Changelog, 2026-11-02..08: "no longer capped and can rise above regular on-demand rates", and each platform has a minimum price. **Before that, the ceiling was one cent below pay-as-you-go** (blog, update of 2026-11-02), so pre-November data is capped. A user max price stops the VM when exceeded; it isn't restarted automatically (standalone VMs) | S24, S58 | Confirmed |
| Price process (measured) | Public, unauthenticated REST API `GET https://api.nebius.cloud/billing/v1alpha1/spot-price` (current) and `…/spot-price/list-series` (history, start time within the last 30 days, 15-min steps for windows ≤ 7 days, otherwise hourly). **Pulled 2026-12-03**; see the table below | S56 | **Confirmed by measurement** |
| Interruption-rate evidence | None published | — | None (borrowed hazard) |
| Network | Adapter hardware only: InfiniBand H100/H200/B200 "400 Gbps (8× ConnectX-7)" (per GPU; GPU-cluster presets only), B300 8×800 Gbps; Ethernet adapter H100 ConnectX-6 100 Gbps, H200 BlueField-3 200 Gbps, B200/B300/RTX PRO 6000 BlueField-3 400 Gbps; L40S none listed. **No per-VM bandwidth cap is documented.** Object Storage default limit 50 GiB/s (per bucket). Egress and ingress free | S57, S58, S23 | **Assumed**: `nic_total_gbps` = adapter speed, marked `assumed` |

**Nebius spot prices, hourly last price, 2026-11-04 01:00 to 2026-12-03 22:00 UTC (718 hours), USD per GPU-hour.** On-demand from the price page (S23).

| Platform | Region | Min | Median | Mean | Max | On-demand | Hours above on-demand |
|---|---|---|---|---|---|---|---|
| gpu-h100-sxm | eu-north1 | 0.79 | 1.00 | 1.35 | 2.37 | 4.50 | 0 |
| gpu-h200-sxm | eu-north1 | 0.79 | 1.70 | 1.80 | 5.39 | 5.40 | 0 |
| gpu-h200-sxm | eu-north2 | 0.79 | 0.79 | 0.92 | 2.00 | 5.40 | 0 |
| gpu-h200-sxm | eu-west1 | 0.79 | 1.70 | 1.81 | 5.40 | 5.40 | 0 |
| gpu-h200-sxm | us-central1 | 0.79 | 1.70 | 1.97 | 5.90 | 5.40 | 2 |
| gpu-b200-sxm | us-central1 | 0.99 | 2.90 | 3.09 | 8.60 | 8.50 | 1 |
| gpu-b200-sxm-a | me-west1 | 0.99 | 3.35 | 3.85 | 11.90 | 8.50 | 40 |
| gpu-rtx6000 | us-central1 | 0.79 | 1.39 | 1.35 | 3.60 | 1.80 | 22 |
| gpu-rtx6000-a | uk-south2 | 0.79 | 1.09 | 1.15 | 3.29 | 1.80 | 23 |
| gpu-rtx6000-a | eu-south1 | 0.79 | 1.38 | 1.18 | 2.10 | 1.80 | 1 |
| gpu-b300-sxm | eu-west2 / uk-south1 / us-north1 | 0.99 / 0.99 / 1.33 | 6.10 / 4.90 / 5.59 | 6.70 / 5.76 / 6.14 | 15.00 / 15.50 / 15.30 | not on page | — |

**What the table shows:**
- **Cadence.** At 15-minute resolution over 2026-11-27..12-03, 12–31% of 15-minute steps change price, varying by pool. Hourly, H100 eu-north1 changed in 292 of 717 hours and B200 us-central1 in 541. That is far faster than AWS (≈ 6 h) or GCP (≤ daily).
- **Discount.** Mean discounts vs on-demand: H100 70%, H200 64–83%, B200 55–64%, RTX PRO 6000 25–36%.
- **Floor.** The posted "from" prices ($0.79, $0.99) are the floors, and are hit often.
- **Above on-demand.** Prices above on-demand happen, mostly for B200 me-west1 and RTX PRO 6000, which supports keeping `PriceCap` and price eviction in the Nebius model.
- **Caveats.** The window starts during the cap-removal week, so the first days may be capped. The API's `METHOD_AVG_PRICE` is documented as *not* time-weighted, so we used `METHOD_LAST_PRICE`.

**What's missing for Nebius:**
1. Interruption-rate evidence (none exists).
2. A documented per-VM network bandwidth.
3. **History is rolling 30 days**, so a trace longer than that needs a collector. Running one is cheap: a single unauthenticated GET per 15 minutes, or one `list-series` call per week at 15-minute granularity. This replaces the spec's synthetic-multiplier fallback.
4. A launch/quota test (no account).

---

## 6. CoreWeave (deferred; brief)

Unchanged from §B0 and §B3; nothing re-fetched. Spot Node Pools (CKS, GA 2026-03): cordon and `pending-preemption` label at T0, drain at T0 + 2 min, SIGTERM with 30 s grace, node removed by T0 + 7 min (S25). Prices are posted list prices changeable "in CoreWeave's sole discretion" (S26). Billing granularity and refunds are unverified, and there is no rate evidence. GPUs (HGX H100/H200/B200, L40S, RTX PRO 6000) all have AISim timing, so timing isn't what blocks it. The blocker is the three-time notice model (warning, drain, deadline), which needs `early_signal_s` (T2). It stays deferred, grade B−.

---

## 7. Corrections and additions to `pricing-providers.md`, and decisions

**Facts that change or sharpen the spec:**

| # | Spec text (rev. 2) | Audit finding | Suggested change |
|---|---|---|---|
| F1 | §B3: Nebius price `trace` "if W0 finds history on the live page or a collector has run; otherwise `pool_constant` at the posted minimum × a sweep factor" | A public, unauthenticated API gives 30 days of history at 15-minute (≤ 7 d) or hourly resolution; a 30-day hourly snapshot is pinned locally (S56) | Default Nebius price = `trace` from the pinned snapshot (clock `quarter_hour` for the 15-min file, `hour` for the 30-day file). Start a collector for longer windows. Drop the synthetic multiplier as a fallback; keep the posted minimum × {1, 1.5, 2, 3} only as a sensitivity |
| F2 | §B0: Nebius "uncapped (can exceed on-demand)" | Confirmed by docs and by data: B200 me-west1 was above on-demand in 40 of 718 hours, RTX PRO 6000 in 22–23. Before 2026-11-02..08 the ceiling was one cent below pay-as-you-go | Record the cap-removal date in the price sidecar. Exclude or flag pre-removal points |
| F3 | §B2: Azure price `trace` from Resource Graph | Retail spot meters for ND H100 v5 are a flat 0.185 × pay-as-you-go in all 24 regions (effective 2025-10 / 2026-01); NCv6 0.18–0.22; NC H100 v5 varies 0.18–0.64 (effective 2026-12-01). Resource Graph history not reachable without a subscription | Azure default = `pool_constant` at the current retail spot meter (S51); `trace` only once Resource Graph history is pulled |
| F4 | §B0/§B2: Azure "GPUs: ND H100 v5 (8×H100), NC H100 NVL ×1/×2, …" | NC H100 v5 is H100 **NVL**, which has no AISim system; not modellable. NCv6 RTX PRO 6000 (1/2 GPU) is the Azure L40S-class role. H200 and GB200 spot = pay-as-you-go | Azure catalog = ND96isr_H100_v5 + NC144lds/NC288lds_xl_RTXPRO6000BSE_v6 (and the `ds` variants) |
| F5 | §B2: Azure notice "30 seconds' notice" | The docs say both "up to 30 seconds" (Scheduled Events) and "a minimum of 30 seconds" (architecture guide) | Keep `lead_s = 30` as the default, with 0 s as the sensitivity, and cite the conflict |
| F6 | §B1: GCP terms | GPU Spot VMs "are preempted by default" during host maintenance. A3 High 1/2/4-GPU sizes are Spot/Flex-start only; A3 Ultra and A4 have no on-demand at all | Note it in the GCP provider file. For A3 Ultra/A4 the on-demand base of search v3 doesn't exist: use reservations (§A2.2) or exclude the on-demand base for those types |
| F7 | §B0: Azure grade B+ | The bucket rows for GPU SKUs aren't retrievable without a subscription; the population is undocumented; the window conflicts (7 d vs 28 d) | Grade **B until rows are pulled**, then B+. Bucket edges remain generic targets |
| F8 | — | AISim `l40s` vLLM 0.32.0 allreduce has TP 4/8 only; TP 2 falls back to vLLM 0.22.0 data | Label Nebius `gpu-l40s-d` 2-GPU shapes `measured_frac`-style as "comm backfilled". AWS g6e has no 2-GPU size, so it's unaffected |

**AWS items in the W0 row not covered here:** per-type Savings Plans rates and p5e Capacity Block regions. This pass was scoped to Azure, GCP and Nebius, so they stay open for P1 or a follow-up W0 pass.

**Decisions needed (defaults taken):**
- **D-W0-1 (GCP history).** `gcloud` exists on this box, but its credentials belong to the agent-hub / burst infrastructure, which isn't ours (AGENTS.md). Default: **not used.** With the owner's permission, one read-only `gcloud beta compute advice capacity-history` call per (type, region) would pin GCP's 1-year price and 30-day preemption-share series.
- **D-W0-2 (Azure rows).** We hold no Azure subscription. Default: Azure runs use generic bucket-edge targets and `pool_constant` retail-meter prices. If the owner has any Azure subscription, the two Resource Graph queries in S11 (eviction rate, price history) for ND96isr_H100_v5 and NC144lds_xl_RTXPRO6000BSE_v6 settle F3 and F7.
- **D-W0-3 (Nebius collector).** Default: **don't start a long-running collector** (credits, and no owner request). The pinned 30-day snapshot is enough for paired F7 reps. A collector would be a ~10-line cron job if longer windows are wanted.

**Local data pinned by this audit (gitignored `data/raw/`):**

| File | sha256 | Recipe |
|---|---|---|
| `data/raw/azureprice/retail_gpu_2026-12-03.json` (2,716 meters) | `cc7bc1562e0896380199a6ab41b57cb0ed899b23e730e1e82532963afbecf976` | `GET https://prices.azure.com/api/retail/prices` with `$filter=serviceName eq 'Virtual Machines' and priceType eq 'Consumption' and (contains(armSkuName,'H100') or …'H200' or …'L40S' or …'RTXPRO' or …'B200')`, following `NextPageLink` |
| `data/raw/nebius/spot_price_current_2026-12-03.json` | `c8b1b9e3f253afe0a066205e816b4503e0290a0a089f50926a429c62503e8acd` | `GET https://api.nebius.cloud/billing/v1alpha1/spot-price` |
| `data/raw/nebius/spot_price_series_h1_2026-11-04_2026-12-03.json` | `e2fbc7975fa0113ce95af3ffe3fb159f4807bdcbc4b82857761ca9ecc03b7e5e` | `…/spot-price/list-series` with `filters.startTime=2026-11-04T00:00:00Z`, `aggregation.granularity=GRANULARITY_HOUR_1`, `aggregation.method=METHOD_LAST_PRICE`, `pageSize=100` |
| `data/raw/nebius/spot_price_series_m15_2026-11-27_2026-12-03.json` | `9e89c5aef863ea64d701b74476b55074f5973028ffa9a1f13f49a2d2e34c99e2` | same, with `filters.startTime=2026-11-27T00:00:00Z` and `GRANULARITY_MINUTE_15` |
