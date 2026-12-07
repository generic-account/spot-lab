# Sources for `pricing-providers.md`

All fetched or re-checked 2026-12-03 (rev. 1). UNVERIFIED parts are noted per row.
[secondary] = blog, news or third party.

## Local (gitignored `data/raw/`)

| Key | Source |
|---|---|
| S1 | `data/raw/awsprice/advisor.json` (Spot Instance Advisor JSON: per-type savings `s` and interruption bucket `r`, us-east-1 Linux): p5.48xlarge s=57 r=0; p5en s=67; p6-b200 s=79; g6e.xlarge s=50; g7e.24xlarge s=73. `spot.js` (stale spot snapshot: p5.48xlarge us-east-1 $57.76, us-east-2 $35.72, us-west-2 $31.30) |
| — | `data/raw/awsdocs/ac.txt`: accelerated-computing network and EBS specs (g6e.xlarge 2.5/20 Gbps, EBS 1000/5000 Mbps; footnote text on credit bursting) |

## AWS

| Key | Source |
|---|---|
| S2 | Spot price setting and history (90 days; "not exceeding the On-Demand price"): https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/using-spot-instances-history.html ; https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/using-spot-instances.html ; max price https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-requests.html ; 2017 model https://aws.amazon.com/about-aws/whats-new/2017/11/amazon-ec2-spot-introduces-new-pricing-model-and-the-ability-to-launch-new-spot-instances-via-runinstances-api/ |
| S3 | Capacity Blocks: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-blocks.html ; https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/capacity-blocks-how.html ; https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/capacity-blocks-pricing-billing.html ; extensions https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/capacity-blocks-extend.html ; rates https://aws.amazon.com/ec2/capacityblocks/pricing/ |
| S4 | EBS pricing (gp3 $0.08/GB-mo, $0.06/MBps-mo, per-second 60 s min; FSR $0.75/DSU-h; init $0.0036/GB) https://aws.amazon.com/ebs/pricing/ ; initialization https://docs.aws.amazon.com/ebs/latest/userguide/initalize-volume.html ; S3 Price List API (GET $0.004/10k) https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonS3/current/us-east-1/index.json ; https://aws.amazon.com/s3/pricing/ |
| S5 | Data transfer Price List API (cross-AZ $0.010/GB per direction, egress $0.09/0.085/0.07/0.05) https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AWSDataTransfer/current/us-east-1/index.json ; https://aws.amazon.com/ec2/pricing/on-demand/ ; NAT $0.045/h + $0.045/GB (Ohio example; us-east-1 assumed equal, UNVERIFIED), IPv4 $0.005/h: https://aws.amazon.com/vpc/pricing/ |
| S6 | EC2 instance network bandwidth: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-network-bandwidth.html ("typically from 5 to 60 minutes"; "maximum number of network I/O credits at launch"; "separate network I/O credit buckets for inbound and outbound traffic"). Instance specs https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html (EBS footnote: "maximum performance for 30 minutes at least once every 24 hours"). API fields `BaselineBandwidthInGbps` / `PeakBandwidthInGbps`: https://docs.aws.amazon.com/AWSEC2/latest/APIReference/API_NetworkCardInfo.html. ENA allowance counters: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/monitoring-network-performance-ena.html |
| S7 | June 2025 GPU price cut: https://aws.amazon.com/about-aws/whats-new/2025/06/pricing-usage-model-ec2-instances-nvidia-gpus ; https://aws.amazon.com/blogs/aws/announcing-up-to-45-price-reduction-for-amazon-ec2-nvidia-gpu-accelerated-instances |
| S8 | ODCR billing https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/capacity-reservations-pricing-billing.html ; future-dated https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/cr-concepts.html |
| S9 | SkyPilot catalog (history usability UNVERIFIED) (git history as a price archive): https://github.com/skypilot-org/skypilot-catalog |
| S15 | EBS general purpose volumes (gp3 no burst; gp2 5.4 M credit bucket): https://docs.aws.amazon.com/ebs/latest/userguide/general-purpose.html |
| — | S3 request rate "11,000 GET/HEAD requests per second per partitioned prefix": https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html |

## GCP / Azure

| Key | Source |
|---|---|
| S10 | GCP Spot VMs (notice, first-minute rule, daily prices): https://docs.cloud.google.com/compute/docs/instances/spot ; preemptible https://docs.cloud.google.com/compute/docs/instances/preemptible ; run-time limits https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime |
| S11 | Azure Spot VMs (ms.date 2026-11-06; "Eviction rates are quoted per hour … last 7 days"; ARG 28 trailing days, 90-day prices): https://learn.microsoft.com/en-us/azure/virtual-machines/spot-vms ; Scheduled Events https://learn.microsoft.com/en-us/azure/virtual-machines/linux/scheduled-events |
| S27 | GCP DWS flex-start: https://docs.cloud.google.com/compute/docs/instances/about-flex-start-vms |
| S34 | GCP Spot preemption rate and price history (`gcloud beta compute advice capacity-history`): https://docs.cloud.google.com/compute/docs/instances/view-spot-preemption-price |
| S35 | Azure eviction-rate buckets: https://learn.microsoft.com/en-us/azure/architecture/guide/spot/spot-eviction ; https://learn.microsoft.com/azure/virtual-machines/spot-vms |

## Neoclouds and marketplaces

| Key | Source |
|---|---|
| S20 | RunPod pricing FAQ ("No. Runpod sells on-demand pods"): https://www.runpod.io/pricing ; billing https://docs.runpod.io/pods/pricing |
| S21 | Lambda pricing (no interruptible tier): https://lambda.com/pricing ; [secondary] https://www.thundercompute.com/blog/cloud-gpu-spot-instance-availability |
| S22 | Nebius preemptible VMs (60 s SIGTERM): https://docs.nebius.com/compute/virtual-machines/preemptible ; https://nebius.com/preemptible-vms |
| S23 | Nebius prices (dynamic spot from 2026-10-08; 15-min repricing; uncapped): https://nebius.com/prices |
| S24 | Nebius billing (per-second; stopped VMs not charged): https://docs.nebius.com/compute/resources/pricing |
| S25 | CoreWeave Spot Node Pools (7-min timeline): https://docs.coreweave.com/platform/capacity-plans/spot-node-pools |
| S26 | CoreWeave spot terms https://docs.coreweave.com/policies/spot-tos ; prices https://www.coreweave.com/pricing |
| S28 | Together AI preemptible compute: https://docs.together.ai/docs/preemptible-compute.md ; [secondary] https://www.unite.ai/together-ai-launches-preemptible-gpu-compute-at-half-on-demand-rates/ |
| S29 | OCI preemptible: https://docs.oracle.com/iaas/Content/Compute/Concepts/preemptible.htm |
| S37 | Alibaba spot: https://www.alibabacloud.com/help/en/ecs/spot-instance |
| S38 | Tencent spot: https://www.tencentcloud.com/document/product/213/17817 |
| S39 | DigitalOcean spot GPU: https://www.digitalocean.com/legal/gpu-spotcapacity ; https://docs.digitalocean.com/products/droplets/concepts/spot-vs-on-demand/ |
| S40 | Vast.ai rental types: https://docs.vast.ai/instances/instance-types ; https://docs.vast.ai/instances/rental-types ; [secondary] https://aliteq.com/vast-ai-interruptible-vs-on-demand.md |
| S41 | SaladCloud service performance: https://docs.salad.com/container-engine/explanation/core-concepts/service-performance.md |
| S42 | SF Compute market: https://sfcompute.com/docs/market ; https://docs.sfcompute.com/preview/orderbook.md |
| — | Crusoe spot https://docs.crusoe.ai/usage-billing/spot ; TensorDock https://docs.tensordock.com/virtual-machines/spot-instances ; Fluidstack https://docs.fluidstack.io/compute/preemptible-instances (DNS failed; snippet only) |

## Interruption evidence (papers and datasets)

| Key | Source | Quality |
|---|---|---|
| S14 | Uta et al., "Is Big Data Performance Reproducible in Modern Cloud Networks?", NSDI 2020: https://arxiv.org/abs/1912.09256 ; dataset https://research.vu.nl/en/datasets/alexandru-utacloudnetworkvariabilitydata-cloud-network-variabilit/ | high (c5, not GPU types) |
| S30 | Can't Be Late (NSDI '24) traces: https://github.com/skypilot-org/spot-traces | high; V100/K80, 2022–23 |
| S31 | SkyServe/SpotHedge (EuroSys '25): https://arxiv.org/html/2411.01438v2 | high (correlation), medium (rates) |
| S32 | Ding-Dong Ditch (IEEE CLOUD 2026): https://arxiv.org/abs/2604.16457 | high (correlation; not GPU-specific) |
| S33 | AWS Spot Instance Advisor: https://aws.amazon.com/ec2/spot/instance-advisor/ ; SpotLake archive https://registry.opendata.aws/spotlake/ | medium |
| S36 | Kadupitiya, Jadhao, Sharma (HPDC '20), GCP preemptible bathtub: https://arxiv.org/abs/1911.05160 | medium, historical |
| — | Bamboo (NSDI '23) / Oobleck (SOSP '23): https://arxiv.org/html/2309.08125 ; Parcae (NSDI '24) https://github.com/JF-D/Parcae ; SpotServe (ASPLOS '24) https://arxiv.org/html/2311.15566v1 | medium / low |
| — | [secondary] cloudonaut EC2 Network Performance Cheat Sheet (2018): https://cloudonaut.io/ec2-network-performance-cheat-sheet/ | low–medium |

## Added in rev. 1

| Key | Source |
|---|---|
| S43 | AWS spot price archive (Zenodo, CC BY 4.0; monthly .tsv.zst; gap 2026-03..06): https://github.com/ericpauley/aws-spot-price-history ; https://zenodo.org/records/14254112/latest. Nov 2026 cadence and ranges measured by the research pass from `gpu-2026-11.tsv` **Rev. 2 pinning (P1):** the sidecar must record the Zenodo record/version id, the source file sha256, the extraction recipe and a coverage/gap report; numbers above are unpinned until then. |
| S44 | Spot FAQ ("You pay the Spot price in effect at the beginning of each UTC hour"; per-second): https://aws.amazon.com/ec2/spot/faqs/ (read through a summarizing fetcher). Interrupted-instance billing: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/billing-for-interrupted-spot-instances.html ; lifecycle billing https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-lifecycle.html **Rev. 2:** the Codex review checked the UTC-hour wording against the primary FAQ (https://aws.amazon.com/ec2/faqs/) and the interrupted-instance billing page; P1 copies the verbatim text here. |
| S45 | Savings Plans: https://docs.aws.amazon.com/savingsplans/latest/userguide/what-is-savings-plans.html ; application order https://docs.aws.amazon.com/savingsplans/latest/userguide/sp-applying.html ; spot exclusion https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/using-spot-instances.html |
| S46 | EKS pricing https://aws.amazon.com/eks/pricing/ ; ELB Price List API (AWSELB us-east-1, 2026-11-25) |
| S47 | GCP: CUDs https://docs.cloud.google.com/compute/docs/instances/committed-use-discounts-overview ; SUD exclusion https://docs.cloud.google.com/compute/docs/sustained-use-discounts ; provisioning models https://docs.cloud.google.com/compute/docs/instances/provisioning-models ; calendar mode https://docs.cloud.google.com/compute/docs/instances/future-reservations-calendar-mode-overview ; GPU network https://docs.cloud.google.com/compute/docs/gpus/gpu-network-bandwidth ; https://docs.cloud.google.com/compute/docs/network-bandwidth ; egress tiers https://cloud.google.com/vpc/pricing-announce ; [secondary] per-SKU prices https://gcloud-compute.com/a3-highgpu-8g.html (2026-11-29) **Rev. 2:** SKU comparisons must use Google's primary accelerator-optimized pricing table https://cloud.google.com/products/compute/pricing/accelerator-optimized (the gcloud-compute.com page is secondary); spot price history: https://docs.cloud.google.com/compute/docs/instances/view-spot-preemption-price (regional, midnight US/Pacific boundaries). |
| S48 | Azure: Retail Prices API https://prices.azure.com/api/retail/prices ; Linux VM pricing ("full minutes") https://azure.microsoft.com/en-us/pricing/details/virtual-machines/linux/ ; ND H100 v5 https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/ndh100v5-series ; network throughput https://learn.microsoft.com/en-us/azure/virtual-network/virtual-machine-network-throughput ; data transfer https://azure.microsoft.com/en-us/pricing/details/data-transfers/ ; [secondary] inter-AZ free https://www.infoq.com/news/2024/06/azure-az-transfer-fees/ **Rev. 2:** Retail meters are price evidence only, not proof that a SKU is deployable in a region (W0 checks eligibility). |
| S49 | Azure Spot Plus (preview, 2026-11-05): https://learn.microsoft.com/en-us/azure/virtual-machines/spot-plus-public-preview-azure-compute-technical |
| S50 | Cited by the Codex review of rev. 1 (2026-12-03): Capacity Blocks usable capacity and termination https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/capacity-blocks-how.html ; CB billing https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/capacity-blocks-pricing-billing.html ; Spot requests https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-requests.html ; Nebius preemptible lifecycle https://docs.nebius.com/compute/virtual-machines/preemptible ; Nebius live spot prices https://nebius.com/spot-prices ; CoreWeave spot node pools https://docs.coreweave.com/platform/capacity-plans/spot-node-pools |

## Added by the W0/P2 provider audit (`providers_audit.md`; all accessed 2026-12-03)

| Key | Source |
|---|---|
| S51 | Azure Retail Prices API snapshot (GPU VM meters, Linux and Windows, `priceType = Consumption`; 2,716 meters): `https://prices.azure.com/api/retail/prices` with `$filter=serviceName eq 'Virtual Machines' and priceType eq 'Consumption' and (contains(armSkuName,'H100') or contains(armSkuName,'H200') or contains(armSkuName,'L40S') or contains(armSkuName,'RTXPRO') or contains(armSkuName,'B200'))`, following `NextPageLink`. Local: `data/raw/azureprice/retail_gpu_2026-12-03.json`, sha256 `cc7bc1562e0896380199a6ab41b57cb0ed899b23e730e1e82532963afbecf976`. Price evidence only (not deployability) |
| S52 | Azure NC RTX PRO 6000 BSE v6 sizes (ms.date 2026-05-11; ¼, ½, 1, 2 GPU; 22.5–180 Gbps): https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/nc-rtxpro6000-bse-v6-series |
| S53 | Microsoft Q&A, "How to interpret spotEvictionRate in Azure Resource Graph" (2023-03-28; moderator answer, unsourced): https://learn.microsoft.com/en-us/answers/questions/1193700/how-to-interpret-spotevictionrate-in-azure-resourc. Low quality; cited only to show that the population is undocumented. Also re-read: S35 architecture guide (ms.date 2025-01-28; buckets "0%-5%, 5%-10%, 10%-15%, 15%-20%, or 20+%"; `Preempt` "at a minimum of 30 seconds") and S11 (ms.date 2026-11-06; Scheduled Events "up to 30 seconds"; the Retail API covers "Spot pricing (not Spot Plus)") |
| S54 | GCP accelerator-optimized machine families (provisioning models per series; A3 High 1/2/4-GPU Spot/Flex-start only; A3 Ultra/A4 no on-demand; G4 and G2 machine types and bandwidth): https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines |
| S55 | GCP GPU regions and zones: https://docs.cloud.google.com/compute/docs/gpus/gpu-regions-zones |
| S56 | Nebius spot prices (public REST/gRPC/CLI; history ≤ 30 days; 15-min or 1-h granularity; `METHOD_AVG_PRICE` not time-weighted): https://docs.nebius.com/signup-billing/spot-prices ; API `https://api.nebius.cloud/billing/v1alpha1/spot-price` and `/spot-price/list-series` (unauthenticated). Local snapshots in `data/raw/nebius/`: `spot_price_current_2026-12-03.json` (sha256 `c8b1b9e3f253afe0a066205e816b4503e0290a0a089f50926a429c62503e8acd`), `spot_price_series_h1_2026-11-04_2026-12-03.json` (`e2fbc7975fa0113ce95af3ffe3fb159f4807bdcbc4b82857761ca9ecc03b7e5e`), `spot_price_series_m15_2026-11-27_2026-12-03.json` (`9e89c5aef863ea64d701b74476b55074f5973028ffa9a1f13f49a2d2e34c99e2`). Live page https://nebius.com/spot-prices (client-rendered; 1/7/30-day selector) |
| S57 | Nebius VM platforms and presets (regions, InfiniBand and Ethernet adapters): https://docs.nebius.com/compute/virtual-machines/types |
| S58 | Nebius changelog (spot pricing 2026-09; spot pricing for B300/B200/H200/H100/RTX PRO 6000 from 2026-10-08; prices public 2026-10-19..25; **cap removed 2026-11-02..08**): https://docs.nebius.com/changelog ; blog (2026-09-22, updated 2026-11-02; earlier ceiling one cent below pay-as-you-go removed; price floor): https://nebius.com/blog/posts/introducing-spot-pricing-for-preemptible-vms |
| S59 | Reserved Instances: how the billing benefit is applied (at most 3,600 s of instance usage per RI per clock hour; size flexibility via normalization factors): https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/apply_ri.html ; https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/reserved-instances-scope.html . Added in rev. 3 from prior knowledge of the AWS docs; **W0 pins the verbatim wording**. Codex round-2 review (hub job 46ce6c4edd5c4a35990d61f4defcd766) also cited the SP application rules (S45) and CB billing (S50). |
| — | Re-read on 2026-12-03: S22 (Nebius preemptible: STOP only, `FAIL` recovery, 60 s SIGTERM); S24 (Nebius billing: "Spot prices aren't capped and can rise above the on-demand service rates"; 1-second unit; stopped VMs' compute not charged); S23 (Nebius prices: H100 $4.50, H200 $5.40, B200 $8.50, RTX PRO 6000 $1.80 on-demand per GPU-h; preemptible from $0.79/$0.79/$0.99/$0.79; L40S flat); S10 (GCP Spot: GPU VMs "preempted by default" at maintenance; 120 s notice option); S34 (capacity-history is Preview; N1+GPU excluded); S49 (Spot Plus, ms.date 2026-11-05); S48 ND H100 v5 page (ms.date 2026-09-25; 80,000 Mbps; NVLink 4.0). [secondary] gcloud-compute.com pages for a3-highgpu-1g, a3-highgpu-8g and g4-standard-48 (data 2026-11-29), under S47 |

## Added for multi-zone MZ0 (`multizone.md` §4; accessed 2026-12-06)

| Key | Source |
|---|---|
| S60 | Inter-region data transfer (`providers/aws.toml` `[transfer] inter_region_per_gb`, `store_cross_region_per_gb`). EC2 On-Demand pricing page, section "Data Transfer" ("The pricing below is based on data transferred "in" and "out" of Amazon EC2."): https://aws.amazon.com/ec2/pricing/on-demand/ ; S3 pricing, "Data transfer" tab: https://aws.amazon.com/s3/pricing/ ; Price List API `AWSDataTransfer` offer file (S5). **Verified verbatim (S3 page worked examples):** "The data transfer charge from US East (N. Virginia) to US East (Ohio) is $0.01 per GB." (Multi-Region Access Points examples 2 and 4) and "Inter-region Data Transfer OUT from US-West (Oregon) to US-East (N. Virginia) is $0.02 per GB" (S3 Tables replication example). **UNVERIFIED:** the base inter-region table itself (the EC2 page as fetched carries only the Multipath Resilience add-on rates, "Charged in addition to the inter-Region data transfer rates above"), and the remaining corridors us-east-2 -> us-east-1 ($0.01), us-east-1 -> us-west-2, us-east-2 <-> us-west-2 and us-west-2 -> us-east-2 ($0.02 each), which follow the published pattern; the `AWSDataTransfer` offer file (S5) is the pinning source. Destination inbound is free. Inter-region and cross-AZ latencies in `[network]` are estimates, not from any AWS source. |

## P1 pricing evidence and reproduction

### AWS Spot billing (S44)

AWS's EC2 FAQ states, “You pay the Spot price in effect at the beginning of each UTC hour.”
The interrupted-instance billing table says EC2-initiated interruption in the first
instance hour incurs “No charge.” For Linux excluding SUSE, a later EC2 interruption
or a customer stop/termination is metered for seconds used.
[EC2 FAQ](https://aws.amazon.com/ec2/faqs/)
[Interrupted Spot billing](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/billing-for-interrupted-spot-instances.html)

### Capacity Blocks and Savings Plans (S3, S7, S45)

Capacity Blocks evidence for the three study regions, in USD per instance-hour,
checked 2026-12-03. “Unlisted” records absence from the regional entries in this
snapshot. [EC2 Capacity Blocks pricing](https://aws.amazon.com/ec2/capacityblocks/pricing/)

| Instance | us-east-1 | us-east-2 | us-west-2 |
|---|---:|---:|---:|
| p5.4xlarge | 5.970 | 5.970 | 5.970 |
| p5.48xlarge | 47.757 | 47.757 | 47.757 |
| p5e.48xlarge | Unlisted | 54.924 | 54.924 |
| p5en.48xlarge | 63.158 | 63.158 | 63.158 |
| p6-b200.48xlarge | 113.666 | 113.666 | 113.666 |

AWS's June 2025 announcement reports the following reductions versus its May 31
rates. These percentages are historical changes in advertised pricing. The
region-, SKU-, term-, and payment-option-specific USD rate audit is W0/P2.
[AWS GPU pricing announcement](https://aws.amazon.com/blogs/aws/announcing-up-to-45-price-reduction-for-amazon-ec2-nvidia-gpu-accelerated-instances/)

| Family | On-Demand | EC2 Instance SP 1 yr | EC2 Instance SP 3 yr | Compute SP 1 yr | Compute SP 3 yr |
|---|---:|---:|---:|---:|---:|
| P4d / P4de | 33% | 31% | 25% | 31% | — |
| P5 | 44% | — | 45% | 44% | 25% |
| P5en | 25% | — | 26% | 25% | — |

To pin a regional SP rate file for that audit, resolve the version-specific URL
from the region index, then save the offer file and hash its bytes.

```bash
sp_index=https://pricing.us-east-1.amazonaws.com/savingsPlan/v1.0/aws/AWSComputeSavingsPlan/current/region_index.json
sp_url=$(curl -fsSL "$sp_index" | jq -er '.regions["us-east-1"].versionUrl')
curl -fL "https://pricing.us-east-1.amazonaws.com${sp_url}" -o "$D/raw/awsprice/sp-us-east-1.json"
sha256sum "$D/raw/awsprice/sp-us-east-1.json"
```

[AWS Price List Bulk API](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/using-the-aws-price-list-bulk-api-fetching-price-list-files-manually.html)

### November 2026 AWS Spot pin (S43)

Run from the repository root. Set `D` to the absolute path of the main checkout's
gitignored `data/` directory. Use the immutable Zenodo **record ID** whose file
listing includes `2026-11.tsv.zst` (the `latest` link can change). Set
`FETCHED_UTC` to the actual download time. The code hashes the compressed
archive bytes and streams the decompression with `zstd`. The example pool filter
covers a subset of GPU types. Repeat `--instance-type` for the study inventory.

```bash
curl -fsSL https://zenodo.org/records/14254112/latest -o /tmp/spotlab-zenodo.html
# Inspect the file listing and set RECORD_ID to its immutable numeric record ID.
mkdir -p "$D/raw/awsprice" "$D/prices"
url="https://zenodo.org/records/${RECORD_ID}/files/2026-11.tsv.zst?download=1"
curl -fL "$url" -o "$D/raw/awsprice/2026-11.tsv.zst"
aws ec2 describe-availability-zones --region us-east-1 --output json > "$D/raw/awsprice/us-east-1.az.json"
python -m tools.adapters.spot_prices zenodo "$D/raw/awsprice/2026-11.tsv.zst" \
  "$D/prices/aws-us-east-1-2026-11.spot.jsonl" --region us-east-1 --az-prefix use1 \
  --az-map "$D/raw/awsprice/us-east-1.az.json" --archive-version "$RECORD_ID" \
  --source "$url" --fetched "$FETCHED_UTC" --t0-utc 2026-11-01T00:00:00Z \
  --archive-start 2026-11-01T00:00:00Z --archive-end 2026-12-01T00:00:00Z \
  --instance-type p5.48xlarge --instance-type p5en.48xlarge \
  --instance-type g6e.xlarge
```

The archive download itself needs no AWS credentials. Reading `.zst` inputs
requires the `zstd` executable on PATH. Use `--expect-sha256` to verify pinned
input bytes before conversion. Use a saved account AZ
map when available, or omit `--az-map` to produce an archive with AZ IDs and
an empty map. Downstream reconciliation with account-specific zone names needs
the map. The November archive pin remains pending when the original archive
bytes are unavailable. [Zenodo dataset](https://zenodo.org/records/14254112/latest)

### Other input formats

- **AWS DescribeSpotPriceHistory.** Export all pages with
  `aws ec2 describe-spot-price-history --region us-east-1 --start-time "$START" --end-time "$END" --product-descriptions Linux/UNIX --output json`.
  Use `aws-history --history-start "$START" --history-end "$END"` for an
  exhaustive query. Supply the same AWS region, AZ prefix and account map as
  above. The adapter retains the predecessor even when its relative timestamp
  is negative. [AWS Spot history documentation](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/using-spot-instances-history.html)
- **AWS Linux On-Demand.** Use `aws-od --market on-demand --location 'US East (N. Virginia)'`.
  The adapter reads the existing plain or gzip-compressed `od.json`. For a new
  snapshot use the command below and record `manifest.hawkFilePublicationDate`
  as its version. The main checkout's fixture-independent smoke test used the
  `2026-11-24T23:14:17Z` publication, whose original file SHA-256 is
  `80ee0efcf692ce552fd9dce4dd4a41cf603c2dc4f56a36dd0493c52f373a76f5`.
  [EC2 On-Demand pricing](https://aws.amazon.com/ec2/pricing/on-demand/)
- **SkyPilot.** Extract each immutable snapshot with
  `git -C "$CATALOG" show "$COMMIT:catalogs/v8/aws/vms.csv" > "$CSV"`.
  Use adapter `skypilot` with an input manifest of the form
  `{"snapshots":[{"observed_at":"2026-11-01T00:00:00Z","file":"one.csv"}]}`.
  Paths resolve relative to the manifest. Record the tracked commit(s) in
  `--archive-version`. The sidecar records each CSV filename, observation time and SHA-256 in manifest order.
  The Spot observation time is a snapshot timestamp, with point coverage.
  The On-Demand rates are regional. [SkyPilot catalog](https://github.com/skypilot-org/skypilot-catalog)
- **Azure Retail Prices.** Request VM meters with
  `curl -fsSG https://prices.azure.com/api/retail/prices --data-urlencode "\$filter=serviceName eq 'Virtual Machines' and armRegionName eq 'eastus'"`.
  Follow each `NextPageLink` and concatenate the `Items` arrays into a bare list or a single `Items` object
  before using `azure-retail`. The adapter selects hourly base Linux consumption
  meters, separating Spot and On-Demand, and reports point coverage at fetch time.
  It skips and counts matching meters whose effective start is after fetch time.
  [Azure API format](https://learn.microsoft.com/en-us/rest/api/cost-management/retail-prices/azure-retail-prices)
- **GCP.** Request one machine type with
  `gcloud beta compute advice capacity-history --provisioning-model=SPOT --machine-type=a3-highgpu-8g --region=us-central1 --types=PRICE --format=json`.
  Use the regional response with `gcp-history`. The machine rate already includes
  its GPUs. The adapter keeps the published interval endpoints, including
  UTC offset changes at the Pacific clock's DST transition.
  [GCP price history](https://docs.cloud.google.com/compute/docs/instances/view-spot-preemption-price)
  [Accelerator-optimized prices](https://cloud.google.com/products/compute/pricing/accelerator-optimized)

```bash
curl -fL --compressed \
  'https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ec2-ondemand-without-sec-sel/US%20East%20%28N.%20Virginia%29/Linux/index.json' \
  -o "$D/raw/awsprice/od.json"
```

### Output contract

The adapter writes the rows, `<rows>.meta.json` and
`<rows>.coverage.json`. On-demand snapshots use `prices.on_demand.v1` with the
same row fields. AWS Spot `zone` strings are global AZ IDs. Regional prices use
the region code as `zone`. Rows are sorted by pool and relative time and
repeat a price only when an intervening price differs.

Check the pool's `coverage[].intervals` before interpreting a step at a
requested time. Each interval has inclusive `start_s` and an explicit
`end_inclusive` flag for `end_s`. Archive records at most 24 hours apart join
into a coverage interval under the AWS cadence rule. Longer archive gaps split
coverage even when the prices on either side agree. The report flags raw
archive gaps strictly over 12 hours, including those within this cadence
limit. A lone sample gives a point interval. Complete AWS history queries
supply explicit continuous query coverage per returned pool, GCP supplies
half-open effective intervals, and snapshots supply points. A pool absent
from coverage has no observations. `span_s` runs from the opening coverage
boundary to the closing one, including any holes. `records_per_day` divides
the count of distinct source records by that span in days, and is null for
a point span.
