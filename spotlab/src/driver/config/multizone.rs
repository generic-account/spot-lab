//! Multi-zone placement, regional coupling, regional outage and inter-zone network config types
//! (`docs/design/multizone.md` rev. 4, run.v3 only).

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use spotlab_core::env::RegimeChainMode;

use super::{Aggregate, RunConfig};

/// `[placement]`: multi-zone whole-replica placement (`multizone.md` §2.1, §2.3, A.0).
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PlacementConfig {
    pub zones: Vec<String>,
    #[serde(default)]
    pub launch: LaunchPolicy,
    #[serde(default)]
    pub assign: AssignPolicy,
}

impl PlacementConfig {
    /// §5 normalization: a 1-zone placement equal to the top-level `zone` normalizes to absent.
    pub fn is_normalized_to(&self, top_zone: &str) -> bool {
        self.zones.len() == 1 && self.zones[0] == top_zone
    }
}

/// `[placement].launch`: replacement launch zone-probing policy (`multizone.md` §2.3).
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LaunchPolicy {
    #[default]
    SameZone,
    PreferredFallback,
    AnyZone,
}

/// `[placement].assign`: initial unit-to-zone assignment policy (`multizone.md` §2.1).
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AssignPolicy {
    #[default]
    RoundRobin,
}

/// `[environment].region_coupling`: M2 experiment arm (`multizone.md` §3, §9.1).
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RegionCoupling {
    Regional,
    IndependentAz,
}

/// `[environment.regional_outage].start` (`multizone.md` §3.2, A.0).
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RegionalOutageStart {
    #[default]
    Poisson,
    Shock,
}

fn d_scale_one() -> f64 {
    1.0
}

/// `[environment.regional_outage]` (`multizone.md` §3.2, §5, A.0).
/// Paths are lowered from `InputRef`s by `parse_v3`; `calib` is `None` or `"none"` when
/// uncalibrated (`s_p = 1.0`), or a checked file path when `input_refs` holds
/// `"environment.regional_outage.calib"`.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RegionalOutageConfig {
    pub params: PathBuf,
    #[serde(default)]
    pub calib: Option<String>,
    #[serde(default = "d_scale_one")]
    pub scale: f64,
    #[serde(default)]
    pub start: RegionalOutageStart,
}

/// One directional inter-zone link tier (`same_region` or `cross_region`, `multizone.md` A.0).
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct InterZoneLink {
    pub latency_ms: f64,
    #[serde(default)]
    pub gbps_per_direction: Aggregate,
}

fn d_same_region_link() -> InterZoneLink {
    InterZoneLink {
        latency_ms: 1.0,
        gbps_per_direction: Aggregate::Inf,
    }
}

fn d_cross_region_link() -> InterZoneLink {
    InterZoneLink {
        latency_ms: 30.0,
        gbps_per_direction: Aggregate::Inf,
    }
}

/// `[network.inter_zone].weight_store` (`multizone.md` O9, §2.4, A.0).
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum WeightStoreMode {
    #[default]
    PerRegion,
    HomeRegion,
}

/// `[network.inter_zone].migration_scope` (`multizone.md` O8, §2.4, A.0).
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MigrationScope {
    #[default]
    SameZone,
    Allow,
}

/// `[network.inter_zone]` (`multizone.md` §2.4, §5, A.0).
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct InterZoneConfig {
    #[serde(default = "d_same_region_link")]
    pub same_region: InterZoneLink,
    #[serde(default = "d_cross_region_link")]
    pub cross_region: InterZoneLink,
    #[serde(default)]
    pub weight_store: WeightStoreMode,
    #[serde(default)]
    pub migration_scope: MigrationScope,
}

/// B.4 calibration protocol parameters that enter `calib_key` (`multizone.md` §5, A.4, B.4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibProtocol {
    pub seeds_cal: [u64; 2],
    pub seeds_val: [u64; 2],
    pub measurement_window_d: [f64; 2],
    pub tol_cal: f64,
    pub tol_val: f64,
    pub fwer_alpha: f64,
}

impl Default for CalibProtocol {
    fn default() -> Self {
        Self {
            seeds_cal: [1001, 1200],
            seeds_val: [2001, 2100],
            measurement_window_d: [7.0, 67.0],
            tol_cal: 0.001,
            tol_val: 0.005,
            fwer_alpha: 0.05,
        }
    }
}

/// Parsed form of `rho` or `rho_region` in `run.v3`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum RhoSpec {
    Value(f64),
    Max,
    FracOfMax(f64),
    PerPool(BTreeMap<String, f64>),
}

impl RhoSpec {
    pub(crate) fn parse(v: &toml::Value, field: &str) -> Result<Self, String> {
        match v {
            toml::Value::Float(x) => {
                check_unit_interval(field, *x)?;
                Ok(RhoSpec::Value(*x))
            }
            toml::Value::Integer(n) => {
                let x = *n as f64;
                check_unit_interval(field, x)?;
                Ok(RhoSpec::Value(x))
            }
            toml::Value::String(s) if s == "max" => Ok(RhoSpec::Max),
            toml::Value::Table(t) => {
                if let Some(frac) = t.get("frac_of_max") {
                    if t.len() != 1 {
                        return Err(format!(
                            "{field}: frac_of_max cannot be combined with other keys"
                        ));
                    }
                    let x = frac
                        .as_float()
                        .or_else(|| frac.as_integer().map(|i| i as f64))
                        .ok_or_else(|| format!("{field}.frac_of_max must be a number"))?;
                    check_unit_interval(&format!("{field}.frac_of_max"), x)?;
                    return Ok(RhoSpec::FracOfMax(x));
                }
                let mut map = BTreeMap::new();
                for (k, val) in t {
                    k.parse::<spotlab_core::PoolKey>()
                        .map_err(|e| format!("{field}.{k}: invalid pool key ({e})"))?;
                    let x = val
                        .as_float()
                        .or_else(|| val.as_integer().map(|i| i as f64))
                        .ok_or_else(|| format!("{field}.{k}: expected a number"))?;
                    check_unit_interval(&format!("{field}.{k}"), x)?;
                    map.insert(k.clone(), x);
                }
                Ok(RhoSpec::PerPool(map))
            }
            other => Err(format!(
                "{field} {other}: expected a number, \"max\", {{ frac_of_max = x }}, or a pool table"
            )),
        }
    }

    pub(crate) fn is_frac_of_max(&self) -> bool {
        matches!(self, RhoSpec::FracOfMax(_))
    }

    pub(crate) fn is_zero(&self) -> bool {
        match self {
            RhoSpec::Value(x) | RhoSpec::FracOfMax(x) => *x == 0.0,
            RhoSpec::PerPool(m) => m.values().all(|&x| x == 0.0),
            RhoSpec::Max => false,
        }
    }

    pub(crate) fn resolve_for_pool(&self, pool: &str, h_p: f64, h_level: f64) -> f64 {
        let rho_max = if h_p > 0.0 && h_level > 0.0 {
            (h_p / h_level).min(1.0)
        } else {
            0.0
        };
        match self {
            RhoSpec::Value(x) => *x,
            RhoSpec::Max => rho_max,
            RhoSpec::FracOfMax(f) => f * rho_max,
            RhoSpec::PerPool(m) => m.get(pool).copied().unwrap_or(0.0),
        }
    }
}

fn check_unit_interval(field: &str, x: f64) -> Result<(), String> {
    if x.is_finite() && (0.0..=1.0).contains(&x) {
        Ok(())
    } else {
        Err(format!("{field} {x} must be finite and in [0, 1]"))
    }
}

pub(crate) fn is_rho_frac_table(v: &toml::Value) -> bool {
    v.as_table().is_some_and(|t| t.contains_key("frac_of_max"))
}

impl RunConfig {
    /// Whether any multizone / regional / wipe run.v3-only key is present on this config.
    pub(crate) fn has_multizone_keys(&self) -> bool {
        let e = &self.environment;
        self.placement.is_some()
            || !e.az_map.is_empty()
            || !e.regions.is_empty()
            || e.region_coupling.is_some()
            || !e.region_coupling_reuse_az.is_empty()
            || e.regime_chain == Some(RegimeChainMode::PerRegion)
            || e.rho_region.is_some()
            || e.rho.as_ref().is_some_and(is_rho_frac_table)
            || e.shape.as_ref().and_then(|s| s.sev_wipe).is_some()
            || e.regional_outage.is_some()
            || self.network.inter_zone.is_some()
    }

    /// Static parse-time validation of multizone / regional / wipe keys (runs before normalization,
    /// `multizone.md` §5, A.1).
    pub(super) fn validate_multizone_static(&self) -> Result<(), String> {
        if self.schema != "run.v3" && self.has_multizone_keys() {
            return Err(
                "multizone, regional coupling, regional_outage, sev_wipe and [network.inter_zone] require run.v3"
                    .into(),
            );
        }
        let e = &self.environment;
        let roles = self.candidate.roles()?;
        let is_pd = roles.len() > 1;
        let policy = self.policy_name()?;

        if let Some(p) = &self.placement {
            if p.zones.is_empty() {
                return Err("[placement].zones must be non-empty".into());
            }
            let mut seen = BTreeSet::new();
            for z in &p.zones {
                if z.is_empty() || z.contains('|') {
                    return Err(format!("[placement].zones: invalid zone {z:?}"));
                }
                if !seen.insert(z) {
                    return Err(format!("[placement].zones: duplicate zone {z:?}"));
                }
            }
            if is_pd && p.launch != LaunchPolicy::SameZone {
                return Err("[placement]: P/D requires launch = \"same_zone\"".into());
            }
            if crate::policy::reshards(policy) && p.zones.len() > 1 {
                return Err("multi-zone pp_spotserve is not supported".into());
            }
        }

        if let Some(iz) = &self.network.inter_zone {
            for (name, link) in [
                ("same_region", &iz.same_region),
                ("cross_region", &iz.cross_region),
            ] {
                if !(link.latency_ms.is_finite() && link.latency_ms >= 0.0) {
                    return Err(format!(
                        "[network.inter_zone.{name}] latency_ms {} must be finite and >= 0",
                        link.latency_ms
                    ));
                }
            }
        }

        // az_map and regions sanity.
        let mut seen_az_ids = BTreeSet::new();
        for (zone, az_id) in &e.az_map {
            if zone.is_empty() || zone.contains('|') || az_id.is_empty() {
                return Err(format!(
                    "[environment.az_map]: invalid entry {zone:?} = {az_id:?}"
                ));
            }
            if !seen_az_ids.insert(az_id) {
                return Err(format!(
                    "[environment.az_map]: duplicate physical AZ ID {az_id:?}"
                ));
            }
        }
        for (zone, region) in &e.regions {
            if zone.is_empty() || zone.contains('|') || region.is_empty() {
                return Err(format!(
                    "[environment.regions]: invalid entry {zone:?} = {region:?}"
                ));
            }
        }

        // B1 / B2 / coupling dependence on `regions` (A.1).
        if e.rho_region.is_some() && e.regions.is_empty() {
            return Err("[environment] rho_region requires [environment] regions".into());
        }
        if e.regional_outage.is_some() && e.regions.is_empty() {
            return Err("[environment.regional_outage] requires [environment] regions".into());
        }
        if e.region_coupling.is_some() && e.regions.is_empty() {
            return Err("[environment] region_coupling requires [environment] regions".into());
        }
        if e.regime_chain == Some(RegimeChainMode::PerRegion) && e.regions.is_empty() {
            return Err(
                "[environment] regime_chain = \"per_region\" requires [environment] regions".into(),
            );
        }
        if e.regime_chain == Some(RegimeChainMode::Shared) && !e.regions.is_empty() {
            return Err(
                "[environment] regime_chain = \"shared\" is refused with [environment] regions"
                    .into(),
            );
        }

        if !e.region_coupling_reuse_az.is_empty() {
            if e.region_coupling != Some(RegionCoupling::IndependentAz) {
                return Err(
                    "[environment] region_coupling_reuse_az is allowed only when region_coupling = \"independent_az\""
                        .into(),
                );
            }
            for (reg, az) in &e.region_coupling_reuse_az {
                match e.regions.get(az) {
                    Some(mapped) if mapped == reg => {}
                    Some(mapped) => {
                        return Err(format!(
                            "[environment.region_coupling_reuse_az]: zone {az:?} maps to region {mapped:?}, not {reg:?}"
                        ));
                    }
                    None => {
                        return Err(format!(
                            "[environment.region_coupling_reuse_az]: zone {az:?} for region {reg:?} is not in [environment] regions"
                        ));
                    }
                }
            }
        }

        // Validate rho / rho_region / sev_wipe values and process ownership.
        if let Some(rho) = &e.rho {
            if is_rho_frac_table(rho) {
                RhoSpec::parse(rho, "environment.rho")?;
            }
        }
        if let Some(rr) = &e.rho_region {
            if e.process.name != "regime_compound_k2" {
                return Err(format!(
                    "[environment] rho_region requires process \"regime_compound_k2\" (got {:?})",
                    e.process.name
                ));
            }
            RhoSpec::parse(rr, "environment.rho_region")?;
        }
        if e.regime_chain == Some(RegimeChainMode::PerRegion)
            && e.process.name != "regime_compound_k2"
        {
            return Err(format!(
                "[environment] regime_chain = \"per_region\" requires process \"regime_compound_k2\" (got {:?})",
                e.process.name
            ));
        }
        if let Some(wipe) = e.shape.as_ref().and_then(|s| s.sev_wipe) {
            if e.process.name != "regime_compound_k2" {
                return Err(format!(
                    "[environment] shape.sev_wipe requires process \"regime_compound_k2\" (got {:?})",
                    e.process.name
                ));
            }
            wipe.validate("environment.shape.sev_wipe")
                .map_err(|err| err.to_string())?;
        }

        if let Some(ro) = &e.regional_outage {
            if !(ro.scale.is_finite() && ro.scale >= 0.0) {
                return Err(format!(
                    "[environment.regional_outage] scale {} must be finite and >= 0",
                    ro.scale
                ));
            }
            if e.availability == "always" {
                return Err(
                    "[environment.regional_outage] is refused with availability = \"always\"".into(),
                );
            }
            if ro.start == RegionalOutageStart::Shock && e.process.name != "regime_compound_k2" {
                return Err(format!(
                    "[environment.regional_outage] start = \"shock\" requires process \"regime_compound_k2\" (got {:?})",
                    e.process.name
                ));
            }
        }

        Ok(())
    }
}
