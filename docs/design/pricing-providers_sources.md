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
| — | Re-read on 2026-12-03: S22 (Nebius preemptible: STOP only, `FAIL` recovery, 60 s SIGTERM); S24 (Nebius billing: "Spot prices aren't capped and can rise above the on-demand service rates"; 1-second unit; stopped VMs' compute not charged); S23 (Nebius prices: H100 $4.50, H200 $5.40, B200 $8.50, RTX PRO 6000 $1.80 on-demand per GPU-h; preemptible from $0.79/$0.79/$0.99/$0.79; L40S flat); S10 (GCP Spot: GPU VMs "preempted by default" at maintenance; 120 s notice option); S34 (capacity-history is Preview; N1+GPU excluded); S49 (Spot Plus, ms.date 2026-11-05); S48 ND H100 v5 page (ms.date 2026-09-25; 80,000 Mbps; NVLink 4.0). [secondary] gcloud-compute.com pages for a3-highgpu-1g, a3-highgpu-8g and g4-standard-48 (data 2026-11-29), under S47 |
