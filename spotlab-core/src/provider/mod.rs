//! Provider model (schemas §3, arch §5.3): `provider.v2` TOML loader, catalog, pricing, billing
//! rules and notice model.
//!
//! ```no_run
//! # use spotlab_core::provider::ProviderSpec;
//! let spec = ProviderSpec::load("providers/aws.toml").unwrap();
//! let model = spec.build(0.6).unwrap(); // spot discount 60 %
//! ```

mod billing;
mod notice;
mod pricing;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};

use crate::error::CoreError;
use crate::traits::{BillingRules, NoticeModel, Pricing};
use crate::types::{DeadlineAction, Market, PathClass, PoolKey};

pub use billing::AwsLinuxV1;
pub use notice::LeadMixture;
pub use pricing::{price_timestamp, CatalogPricing, PoolConstant, PriceClock, PriceMetadata, Trace};

/// Schema id accepted by [`ProviderSpec`].
pub const PROVIDER_SCHEMA: &str = "provider.v2";

/// Bytes per billed GB in transfer pricing. AWS bills data transfer per GB where
/// 1 GB = 2³⁰ bytes.
pub const BYTES_PER_GB: f64 = 1_073_741_824.0;

/// Location of a whole replica. A run currently uses one zone in its selected provider.
#[derive(Clone, Debug)]
pub struct LaunchLocation(String);

impl LaunchLocation {
    pub fn new(zone: impl Into<String>) -> Self {
        Self(zone.into())
    }

    pub fn pool(&self, instance_type: &str, market: Market) -> Result<PoolKey, CoreError> {
        PoolKey::new(instance_type, self.0.clone(), market)
    }
}

/// Accelerator bindings shared with the planner. Timing and scheduler selections are emitted
/// by the planner; Rust uses the IL preset when resolving `hardware = "auto"`.
#[derive(Debug, Deserialize)]
pub struct AcceleratorBinding {
    pub il_hardware: String,
    pub aisim_system: String,
    pub batch_tier: BTreeMap<String, String>,
}

pub fn accelerator_binding(gpu: &str) -> Result<Option<&'static AcceleratorBinding>, String> {
    #[derive(Deserialize)]
    struct Registry {
        accelerators: BTreeMap<String, AcceleratorBinding>,
    }
    static REGISTRY: OnceLock<Result<Registry, toml::de::Error>> = OnceLock::new();
    REGISTRY
        .get_or_init(|| toml::from_str(include_str!("../../../tools/planner/registry.toml")))
        .as_ref()
        .map(|registry| registry.accelerators.get(gpu))
        .map_err(|err| format!("accelerator registry: {err}"))
}

// ---------------------------------------------------------------------------------------------
// file format
// ---------------------------------------------------------------------------------------------

/// A whole `provider.v2` file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProviderSpec {
    pub schema: String,
    pub name: String,
    pub as_of: String,
    pub billing: BillingSpec,
    pub notice: NoticeSpec,
    pub transfer: TransferPricing,
    /// Optional `[capacity]` table (not in the §3 example; defaults apply when absent).
    #[serde(default)]
    pub capacity: CapacityTerms,
    /// Optional `[network]` provider terms (EFA cross-AZ restriction, inter-zone latency).
    #[serde(default)]
    pub network: ProviderNetworkTerms,
    /// Optional `[regions]` map of region name -> pinned AZ IDs and metadata.
    #[serde(default)]
    pub regions: BTreeMap<String, RegionSpec>,
    #[serde(rename = "instance_type")]
    pub instance_types: Vec<InstanceTypeSpec>,
}

/// `[billing]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BillingSpec {
    /// Implementation id; CORE: `aws_linux_v1`.
    pub rules: String,
    pub granularity_s: f64,
    pub minimum_s: f64,
    pub refund: RefundSpec,
}

/// Refund condition of the billing rules.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RefundSpec {
    /// A provider kill at age < `horizon_s` refunds the instance's charges.
    ProviderKillWithin {
        horizon_s: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        causes: Option<std::collections::BTreeSet<crate::types::KillCause>>,
    },
    /// Never refunded (robustness alternative).
    None,
}

impl RefundSpec {
    /// Refund horizon; 0 for `none`.
    pub fn horizon_s(&self) -> f64 {
        match self {
            RefundSpec::ProviderKillWithin { horizon_s, .. } => *horizon_s,
            RefundSpec::None => 0.0,
        }
    }
}

/// `[notice]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NoticeSpec {
    /// Implementation id; CORE: `lead_mixture`.
    pub model: String,
    pub lead_s: f64,
    #[serde(default)]
    pub p_zero: f64,
    pub action: DeadlineAction,
}

/// `[transfer]`: $/GB by path class.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransferPricing {
    pub same_zone_per_gb: f64,
    /// Charged once on each side of a cross-zone transfer.
    pub cross_zone_per_gb_each_way: f64,
    /// Inter-region EC2 transfer OUT rate ($/GB) keyed by source region (destination inbound is $0).
    #[serde(default)]
    pub inter_region_per_gb: BTreeMap<String, f64>,
    /// Optional directed inter-region EC2 overrides (`"<src>-><dst>" = $/GB`), taking precedence
    /// over `inter_region_per_gb` (e.g. AWS `us-east-1->us-east-2` discounted corridor).
    #[serde(default)]
    pub inter_region_pair_per_gb: BTreeMap<String, f64>,
    /// Object-store -> EC2 transfer rate ($/GB) within the same region (AWS S3->EC2: 0.0).
    /// Absent = unknown.
    #[serde(default)]
    pub store_same_region_per_gb: Option<f64>,
    /// Object-store -> EC2 cross-region transfer OUT rate ($/GB) keyed by source region.
    #[serde(default)]
    pub store_cross_region_per_gb: BTreeMap<String, f64>,
    /// Optional directed store->instance cross-region overrides (`"<src>-><dst>" = $/GB`).
    #[serde(default)]
    pub store_cross_region_pair_per_gb: BTreeMap<String, f64>,
}

impl TransferPricing {
    /// Inter-region EC2 transfer rate ($/GB) from `src_region` to `dst_region` (OUT from source).
    pub fn inter_region_rate(&self, src_region: &str, dst_region: &str) -> Option<f64> {
        let pair = format!("{src_region}->{dst_region}");
        self.inter_region_pair_per_gb
            .get(&pair)
            .or_else(|| self.inter_region_per_gb.get(src_region))
            .copied()
    }

    /// Store -> instance cross-region transfer rate ($/GB) from `src_region` to `dst_region`.
    pub fn store_cross_region_rate(&self, src_region: &str, dst_region: &str) -> Option<f64> {
        let pair = format!("{src_region}->{dst_region}");
        self.store_cross_region_pair_per_gb
            .get(&pair)
            .or_else(|| self.store_cross_region_per_gb.get(src_region))
            .copied()
    }

    /// Total cost of moving `bytes` over `path` without region context.
    /// `None` for `Egress` and for cross-region classes (use [`Self::cost_usd_for_regions`]).
    pub fn cost_usd(&self, bytes: u64, path: PathClass) -> Option<f64> {
        self.cost_usd_for_regions(bytes, path, None, None)
    }

    /// Total cost of moving `bytes` over `path`, using `src_region` and `dst_region` for
    /// cross-region classes.
    pub fn cost_usd_for_regions(
        &self,
        bytes: u64,
        path: PathClass,
        src_region: Option<&str>,
        dst_region: Option<&str>,
    ) -> Option<f64> {
        let gb = bytes as f64 / BYTES_PER_GB;
        match path {
            PathClass::SameZone => Some(gb * self.same_zone_per_gb),
            PathClass::CrossZone => Some(gb * 2.0 * self.cross_zone_per_gb_each_way),
            PathClass::CrossRegion => {
                let (s, d) = (src_region?, dst_region?);
                self.inter_region_rate(s, d).map(|r| gb * r)
            }
            PathClass::StoreSameRegion => self.store_same_region_per_gb.map(|r| gb * r),
            PathClass::StoreCrossRegion => {
                let (s, d) = (src_region?, dst_region?);
                self.store_cross_region_rate(s, d).map(|r| gb * r)
            }
            PathClass::Egress => None,
        }
    }
}

/// `[network]`: provider-level multi-zone networking terms (EFA scope, reference latencies).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProviderNetworkTerms {
    /// Whether RDMA/EFA traffic can cross availability zones (AWS: false).
    #[serde(default)]
    pub efa_cross_zone: bool,
    /// Reference same-region cross-AZ one-way latency, ms (optional; run config overrides).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cross_az_latency_ms: Option<f64>,
    /// Reference inter-region one-way latency by directed pair `"<src>-><dst>"`, ms.
    #[serde(default)]
    pub inter_region_latency_ms: BTreeMap<String, f64>,
}

/// `[regions.<name>]`: pinned physical AZ IDs for one region.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RegionSpec {
    #[serde(default)]
    pub az_ids: Vec<String>,
}

/// `[capacity]`: provider terms. The experiment separately selects its availability model.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CapacityTerms {
    /// Whether on-demand launches are guaranteed (AWS: no, without reservations).
    #[serde(default)]
    pub on_demand_guaranteed: bool,
}

/// Intra-node GPU fabric.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntraNode {
    Nvlink,
    Pcie,
}

/// Per-protocol NIC sub-caps (Gbps) below `nic_total_gbps`. Absent = no documented sub-cap
/// (consumers fall back to `nic_total_gbps`); for RDMA, check EFA support separately.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProtocolCaps {
    #[serde(default)]
    pub ip: Option<f64>,
    #[serde(default)]
    pub rdma: Option<f64>,
}

/// NIC burst terms for "up to" sizes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BurstTerms {
    pub baseline_gbps: f64,
    pub burst_gbps: f64,
    /// Burst duration with full credits; overridable by the experiment.
    pub burst_s: f64,
}

/// Single-flow limits (Gbps). Absent = unknown.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SingleFlowLimits {
    #[serde(default)]
    pub ip: Option<f64>,
    #[serde(default)]
    pub ip_placement_group: Option<f64>,
    #[serde(default)]
    pub ip_ena_express: Option<f64>,
    #[serde(default)]
    pub rdma: Option<f64>,
}

/// One `[[instance_type]]` entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InstanceTypeSpec {
    pub name: String,
    /// Must equal an AIC system name (e.g. `h100_sxm`).
    pub gpu: String,
    pub gpus: u32,
    pub hbm_gib_per_gpu: f64,
    pub intra_node: IntraNode,
    pub nic_total_gbps: f64,
    #[serde(default)]
    pub nic_protocol_cap_gbps: ProtocolCaps,
    /// Absent = sustained bandwidth (no burst).
    #[serde(default)]
    pub burst: Option<BurstTerms>,
    #[serde(default)]
    pub single_flow_gbps: SingleFlowLimits,
    /// Absent = no public on-demand price (e.g. capacity-block-only types); such a type cannot be
    /// priced and is rejected by [`CatalogPricing::check_priced`].
    #[serde(default)]
    pub on_demand_per_hour: Option<f64>,
    /// Per-client weight-source throughput of this type (Gbps): the measured object-store →
    /// instance rate of one instance's weight load (e.g. S3 with a tuned streaming loader).
    /// Absent = unknown (the driver's `per_client_gbps = "catalog"` then uses a 48 Gbps default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_source_gbps: Option<f64>,
    /// Regions verified to offer this instance type (absent = unchecked / unknown).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offered_regions: Option<BTreeSet<String>>,
    /// Physical AZ IDs verified to offer this instance type (absent = unchecked / unknown).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offered_az_ids: Option<BTreeSet<String>>,
}

impl InstanceTypeSpec {
    /// Static offering-compatibility check (multizone.md §2.1, A.1): if `offered_az_ids` is
    /// pinned, `az_id` must be present and listed; if `offered_regions` is pinned, `region` must
    /// be listed. Absent fields are treated as unpinned (allowed).
    pub fn is_offered_in(&self, region: &str, az_id: Option<&str>) -> bool {
        if let Some(regions) = &self.offered_regions {
            if !regions.contains(region) {
                return false;
            }
        }
        if let Some(az_ids) = &self.offered_az_ids {
            match az_id {
                Some(id) if az_ids.contains(id) => {}
                _ => return false,
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------------------------
// catalog and model
// ---------------------------------------------------------------------------------------------

/// Instance catalog keyed by type name.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Catalog {
    types: BTreeMap<String, InstanceTypeSpec>,
}

impl Catalog {
    /// Builds a catalog, rejecting duplicate names.
    pub fn new(types: impl IntoIterator<Item = InstanceTypeSpec>) -> Result<Self, CoreError> {
        let mut map = BTreeMap::new();
        for t in types {
            let name = t.name.clone();
            if map.insert(name.clone(), t).is_some() {
                return Err(CoreError::invalid(
                    "instance_type.name",
                    format!("duplicate {name:?}"),
                ));
            }
        }
        Ok(Catalog { types: map })
    }

    pub fn instance_type(&self, name: &str) -> Option<&InstanceTypeSpec> {
        self.types.get(name)
    }

    /// Instance types in name order.
    pub fn iter(&self) -> impl Iterator<Item = &InstanceTypeSpec> {
        self.types.values()
    }

    pub fn len(&self) -> usize {
        self.types.len()
    }

    pub fn is_empty(&self) -> bool {
        self.types.is_empty()
    }
}

/// Provider bundle of swappable parts, shared across rayon runs (§7). Not serde, not Clone.
pub struct ProviderModel {
    pub name: String,
    pub catalog: Arc<Catalog>,
    pub pricing: Arc<dyn Pricing>,
    pub billing: Arc<dyn BillingRules>,
    pub notice: Arc<dyn NoticeModel>,
    pub transfer: TransferPricing,
    pub capacity: CapacityTerms,
    pub network: ProviderNetworkTerms,
    pub regions: BTreeMap<String, RegionSpec>,
}

/// Validated provider terms and the implementations selected by its TOML. Run-specific
/// pricing and notice parameters are applied when constructing the provider model.
pub struct ProviderDescription {
    name: String,
    catalog: Arc<Catalog>,
    billing: Arc<dyn BillingRules>,
    notice: SelectedNotice,
    transfer: TransferPricing,
    capacity: CapacityTerms,
    network: ProviderNetworkTerms,
    regions: BTreeMap<String, RegionSpec>,
}

enum SelectedNotice {
    LeadMixture(LeadMixture),
}

impl ProviderDescription {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        ProviderSpec::read(path.as_ref())?.describe()
    }

    /// Spot price is on-demand × (1 − `spot_discount`). The notice override is (lead, p_zero).
    pub fn build(
        self,
        spot_discount: f64,
        notice_override: Option<(f64, f64)>,
    ) -> Result<(ProviderModel, f64), CoreError> {
        let pricing = CatalogPricing::new(self.catalog.clone(), spot_discount)?;
        let notice = match self.notice {
            SelectedNotice::LeadMixture(default) => match notice_override {
                None => default,
                Some((lead, p_zero)) => LeadMixture::new(lead, p_zero, DeadlineAction::Terminate)?,
            },
        };
        let lead_s = notice.lead_s();
        Ok((
            ProviderModel {
                name: self.name,
                catalog: self.catalog,
                pricing: Arc::new(pricing),
                billing: self.billing,
                notice: Arc::new(notice),
                transfer: self.transfer,
                capacity: self.capacity,
                network: self.network,
                regions: self.regions,
            },
            lead_s,
        ))
    }
}

impl std::fmt::Debug for ProviderModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderModel")
            .field("catalog", &self.catalog)
            .field("refund_horizon_s", &self.billing.refund_horizon_s())
            .field("transfer", &self.transfer)
            .field("capacity", &self.capacity)
            .finish_non_exhaustive()
    }
}

fn check_finite_nonneg(field: &str, v: f64) -> Result<(), CoreError> {
    if v.is_finite() && v >= 0.0 {
        Ok(())
    } else {
        Err(CoreError::invalid(
            field,
            format!("{v} must be finite and >= 0"),
        ))
    }
}

fn check_opt(field: &str, v: Option<f64>) -> Result<(), CoreError> {
    v.map_or(Ok(()), |v| check_finite_nonneg(field, v))
}

fn check_region_pair(field: &str, pair: &str) -> Result<(), CoreError> {
    match pair.split_once("->") {
        Some((src, dst)) if !src.is_empty() && !dst.is_empty() && !dst.contains("->") => Ok(()),
        _ => Err(CoreError::invalid(
            field,
            format!("expected \"<src>-><dst>\", got {pair:?}"),
        )),
    }
}

impl InstanceTypeSpec {
    fn validate(&self) -> Result<(), CoreError> {
        let f = |s: &str| format!("instance_type[{}].{s}", self.name);
        if self.name.is_empty() || self.name.contains('|') {
            return Err(CoreError::invalid(
                "instance_type.name",
                format!("{:?} must be non-empty without '|'", self.name),
            ));
        }
        if self.gpu.is_empty() {
            return Err(CoreError::invalid(f("gpu"), "empty"));
        }
        if self.gpus == 0 {
            return Err(CoreError::invalid(f("gpus"), "must be >= 1"));
        }
        if !(self.hbm_gib_per_gpu.is_finite() && self.hbm_gib_per_gpu > 0.0) {
            return Err(CoreError::invalid(f("hbm_gib_per_gpu"), "must be > 0"));
        }
        if !(self.nic_total_gbps.is_finite() && self.nic_total_gbps > 0.0) {
            return Err(CoreError::invalid(f("nic_total_gbps"), "must be > 0"));
        }
        check_opt(
            &f("nic_protocol_cap_gbps.ip"),
            self.nic_protocol_cap_gbps.ip,
        )?;
        check_opt(
            &f("nic_protocol_cap_gbps.rdma"),
            self.nic_protocol_cap_gbps.rdma,
        )?;
        if let Some(b) = &self.burst {
            check_finite_nonneg(&f("burst.baseline_gbps"), b.baseline_gbps)?;
            check_finite_nonneg(&f("burst.burst_gbps"), b.burst_gbps)?;
            check_finite_nonneg(&f("burst.burst_s"), b.burst_s)?;
            if b.burst_gbps < b.baseline_gbps {
                return Err(CoreError::invalid(f("burst"), "burst_gbps < baseline_gbps"));
            }
        }
        let sf = &self.single_flow_gbps;
        check_opt(&f("single_flow_gbps.ip"), sf.ip)?;
        check_opt(
            &f("single_flow_gbps.ip_placement_group"),
            sf.ip_placement_group,
        )?;
        check_opt(&f("single_flow_gbps.ip_ena_express"), sf.ip_ena_express)?;
        check_opt(&f("single_flow_gbps.rdma"), sf.rdma)?;
        check_opt(&f("on_demand_per_hour"), self.on_demand_per_hour)?;
        if let Some(w) = self.weight_source_gbps {
            if !(w.is_finite() && w > 0.0) {
                return Err(CoreError::invalid(f("weight_source_gbps"), "must be > 0"));
            }
        }
        Ok(())
    }
}

impl ProviderSpec {
    /// Parses and validates a `provider.v2` TOML document. Unknown fields are ignored; an unknown
    /// schema major version is rejected (§0.3).
    pub fn from_toml_str(s: &str) -> Result<Self, CoreError> {
        let spec = Self::parse(s)?;
        spec.validate()?;
        Ok(spec)
    }

    fn parse(s: &str) -> Result<Self, CoreError> {
        #[derive(Deserialize)]
        struct Head {
            schema: String,
        }
        let head: Head = toml::from_str(s)?;
        if head.schema != PROVIDER_SCHEMA {
            return Err(CoreError::Schema {
                expected: PROVIDER_SCHEMA,
                found: head.schema,
            });
        }
        Ok(toml::from_str(s)?)
    }

    /// Reads and parses a `provider.v2` file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        let spec = Self::read(path.as_ref())?;
        spec.validate()?;
        Ok(spec)
    }

    fn read(path: &Path) -> Result<Self, CoreError> {
        let s = std::fs::read_to_string(path).map_err(|source| CoreError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::parse(&s)
    }

    /// Validates value ranges and implementation ids.
    pub fn validate(&self) -> Result<(), CoreError> {
        self.describe().map(|_| ())
    }

    fn describe(&self) -> Result<ProviderDescription, CoreError> {
        let billing: Arc<dyn BillingRules> = match self.billing.rules.as_str() {
            AwsLinuxV1::ID => Arc::new(self.billing.aws_linux()?),
            name => {
                return Err(CoreError::UnknownImpl {
                    component: "billing.rules",
                    name: name.into(),
                })
            }
        };
        let notice = match self.notice.model.as_str() {
            LeadMixture::ID => SelectedNotice::LeadMixture(LeadMixture::new(
                self.notice.lead_s,
                self.notice.p_zero,
                self.notice.action,
            )?),
            name => {
                return Err(CoreError::UnknownImpl {
                    component: "notice.model",
                    name: name.into(),
                })
            }
        };
        check_finite_nonneg("transfer.same_zone_per_gb", self.transfer.same_zone_per_gb)?;
        check_finite_nonneg(
            "transfer.cross_zone_per_gb_each_way",
            self.transfer.cross_zone_per_gb_each_way,
        )?;
        check_opt(
            "transfer.store_same_region_per_gb",
            self.transfer.store_same_region_per_gb,
        )?;
        for (region, &rate) in &self.transfer.inter_region_per_gb {
            if region.is_empty() {
                return Err(CoreError::invalid("transfer.inter_region_per_gb", "empty region"));
            }
            check_finite_nonneg(&format!("transfer.inter_region_per_gb[{region}]"), rate)?;
        }
        for (pair, &rate) in &self.transfer.inter_region_pair_per_gb {
            check_region_pair("transfer.inter_region_pair_per_gb", pair)?;
            check_finite_nonneg(&format!("transfer.inter_region_pair_per_gb[{pair}]"), rate)?;
        }
        for (region, &rate) in &self.transfer.store_cross_region_per_gb {
            if region.is_empty() {
                return Err(CoreError::invalid(
                    "transfer.store_cross_region_per_gb",
                    "empty region",
                ));
            }
            check_finite_nonneg(
                &format!("transfer.store_cross_region_per_gb[{region}]"),
                rate,
            )?;
        }
        for (pair, &rate) in &self.transfer.store_cross_region_pair_per_gb {
            check_region_pair("transfer.store_cross_region_pair_per_gb", pair)?;
            check_finite_nonneg(
                &format!("transfer.store_cross_region_pair_per_gb[{pair}]"),
                rate,
            )?;
        }
        check_opt(
            "network.cross_az_latency_ms",
            self.network.cross_az_latency_ms,
        )?;
        for (pair, &ms) in &self.network.inter_region_latency_ms {
            check_region_pair("network.inter_region_latency_ms", pair)?;
            check_finite_nonneg(&format!("network.inter_region_latency_ms[{pair}]"), ms)?;
        }
        for (region, spec) in &self.regions {
            if region.is_empty() {
                return Err(CoreError::invalid("regions", "empty region name"));
            }
            let mut seen = BTreeSet::new();
            for id in &spec.az_ids {
                if id.is_empty() || !seen.insert(id) {
                    return Err(CoreError::invalid(
                        format!("regions.{region}.az_ids"),
                        format!("invalid or duplicate AZ id {id:?}"),
                    ));
                }
            }
        }
        for t in &self.instance_types {
            t.validate()?;
        }
        Ok(ProviderDescription {
            name: self.name.clone(),
            catalog: Arc::new(Catalog::new(self.instance_types.iter().cloned())?),
            billing,
            notice,
            transfer: self.transfer.clone(),
            capacity: self.capacity.clone(),
            network: self.network.clone(),
            regions: self.regions.clone(),
        })
    }

    /// Builds the provider model with spot price = on-demand × (1 − `spot_discount`).
    pub fn build(&self, spot_discount: f64) -> Result<ProviderModel, CoreError> {
        self.describe()?
            .build(spot_discount, None)
            .map(|(model, _)| model)
    }
}

impl BillingSpec {
    fn aws_linux(&self) -> Result<AwsLinuxV1, CoreError> {
        if !(self.granularity_s.is_finite() && self.granularity_s > 0.0) {
            return Err(CoreError::invalid("billing.granularity_s", "must be > 0"));
        }
        check_finite_nonneg("billing.minimum_s", self.minimum_s)?;
        if let RefundSpec::ProviderKillWithin { horizon_s, .. } = self.refund {
            check_finite_nonneg("billing.refund.horizon_s", horizon_s)?;
        }
        AwsLinuxV1::new(self.granularity_s, self.minimum_s, self.refund.clone())
    }
}
