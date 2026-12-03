# Sources for `pricing-providers.md`

Fetched 2026-12-03 unless marked [verify] (known, not re-fetched; must be checked in W0).
[secondary] = blog, news or third party.

## Local (gitignored `data/raw/`)

| Key | Source |
|---|---|
| S1 | `data/raw/awsprice/advisor.json` (Spot Instance Advisor JSON: per-type savings `s` and interruption bucket `r`, us-east-1 Linux): p5.48xlarge s=57 r=0; p5en s=67; p6-b200 s=79; g6e.xlarge s=50; g7e.24xlarge s=73. `spot.js` (stale spot snapshot: p5.48xlarge us-east-1 $57.76, us-east-2 $35.72, us-west-2 $31.30) |
| — | `data/raw/awsdocs/ac.txt`: accelerated-computing network and EBS specs (g6e.xlarge 2.5/20 Gbps, EBS 1000/5000 Mbps; footnote text on credit bursting) |

## AWS

| Key | Source |
|---|---|
| S2 | [verify] EC2 User Guide, Spot Instance pricing / how Spot works / Spot price history: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/using-spot-instances-history.html ; https://aws.amazon.com/blogs/compute/new-amazon-ec2-spot-pricing/ (2017 smoothed pricing) |
| S3 | [verify] Capacity Blocks for ML: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-blocks.html ; pricing https://aws.amazon.com/ec2/capacityblocks/pricing/ |
| S4 | [verify] EBS pricing https://aws.amazon.com/ebs/pricing/ ; S3 pricing https://aws.amazon.com/s3/pricing/ ; EBS initialization https://docs.aws.amazon.com/ebs/latest/userguide/ebs-initialize.html |
| S5 | [verify] EC2 on-demand pricing, data transfer section https://aws.amazon.com/ec2/pricing/on-demand/ ; VPC/NAT pricing https://aws.amazon.com/vpc/pricing/ ; public IPv4 charge https://aws.amazon.com/blogs/aws/new-aws-public-ipv4-address-charge-public-ip-insights/ |
| S6 | EC2 instance network bandwidth: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-network-bandwidth.html ("typically from 5 to 60 minutes"; "maximum number of network I/O credits at launch"; "separate network I/O credit buckets for inbound and outbound traffic"). Instance specs https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html (EBS footnote: "maximum performance for 30 minutes at least once every 24 hours"). API fields `BaselineBandwidthInGbps` / `PeakBandwidthInGbps`: https://docs.aws.amazon.com/AWSEC2/latest/APIReference/API_NetworkCardInfo.html. ENA allowance counters: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/monitoring-network-performance-ena.html |
| S7 | [verify] P4/P5 price reduction (June 2025): https://aws.amazon.com/about-aws/whats-new/2025/06/pricing-usage-model-ec2-instances-nvidia-gpus/ ; Savings Plans https://aws.amazon.com/savingsplans/compute-pricing/ |
| S8 | [verify] On-Demand Capacity Reservations: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-reservations.html |
| S9 | [verify] SkyPilot catalog (git history as a price archive): https://github.com/skypilot-org/skypilot-catalog |
| S15 | EBS general purpose volumes (gp3 no burst; gp2 5.4 M credit bucket): https://docs.aws.amazon.com/ebs/latest/userguide/general-purpose.html |
| — | S3 request rate "11,000 GET/HEAD requests per second per partitioned prefix": https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance.html |

## GCP / Azure

| Key | Source |
|---|---|
| S10 | [verify] GCP Spot VMs https://cloud.google.com/compute/docs/instances/spot ; preemptible https://cloud.google.com/compute/docs/instances/preemptible ; GPU pricing https://cloud.google.com/compute/gpus-pricing |
| S11 | [verify] Azure Spot VMs https://learn.microsoft.com/azure/virtual-machines/spot-vms ; Scheduled Events https://learn.microsoft.com/azure/virtual-machines/linux/scheduled-events |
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
