//! Provider, per-role packing (instances, spot / standby split), fleet and pool universe, and
//! the warm-start slots shared with `spotlab-refstats`.

use super::*;
use std::collections::BTreeSet;

use spotlab_core::provider::{PriceMetadata, ProviderDescription};

/// The provider model of a run (with the `[environment].notice` override) and its nominal
/// notice lead.
pub fn provider_of(cfg: &RunConfig, base: &Path) -> Result<(ProviderModel, f64), String> {
    let notice = cfg
        .environment
        .notice
        .as_ref()
        .map(|n| (n.lead_s, n.p_zero));
    ProviderDescription::load(resolve(base, &cfg.provider))
        .and_then(|provider| provider.build(cfg.environment.discount, notice))
        .map_err(|e| e.to_string())
}

/// One role's packing (arch §10.1).
#[derive(Clone, Debug)]
pub struct RolePlan {
    pub role: Role,
    pub ty: InstanceTypeSpec,
    pub cfg: RoleConfig,
    /// Replicas per instance.
    pub rpi: u32,
    /// Active instances, of which the first `n_spot` are spot.
    pub n_inst: u32,
    pub n_spot: u32,
    // Spot-first order within each slot also determines warm-start instance IDs.
    // Legacy standby-market errors are reported when the fleet is built.
    pub(in crate::driver) market_mix: Result<[(bool, Market, u32); 4], String>,
}

/// Packs every role of the candidate onto its instance type (see the module docs).
pub fn plan_roles(cfg: &RunConfig, catalog: &Catalog) -> Result<Vec<RolePlan>, String> {
    let mut out = Vec::new();
    for (role, rc) in cfg.candidate.roles()? {
        let ty = catalog
            .instance_type(&rc.instance_type)
            .ok_or_else(|| format!("instance type {} not in the catalog", rc.instance_type))?
            .clone();
        if rc.tp == 0 || ty.gpus % rc.tp != 0 {
            return Err(format!("tp {} must divide {} GPUs", rc.tp, ty.gpus));
        }
        let pp = cfg.role_uses_pp(rc);
        if pp && (rc.pp == 0 || rc.replicas_per_instance.is_some_and(|rpi| rpi != 1)
            || (rc.pp > 1 && rc.tp != ty.gpus))
        {
            return Err(format!("role {role}: invalid PP member packing"));
        }
        let rpi = if pp { 1 } else { rc.replicas_per_instance.unwrap_or(ty.gpus / rc.tp) };
        if rpi == 0 || rpi > ty.gpus / rc.tp || rc.replicas % rpi != 0 || rc.replicas == 0 {
            return Err(format!(
                "role {role}: {} replicas do not pack into instances of {rpi} replicas",
                rc.replicas
            ));
        }
        let width = if pp { rc.pp } else { 1 };
        let groups = rc.replicas / rpi;
        let n_inst = groups.checked_mul(width).ok_or_else(|| format!("role {role}: fleet exceeds u32"))?;
        let (n_spot, standby) = if let Some(mix) = &rc.market_mix {
            let mut active = 0u64;
            let mut spot = 0u64;
            let mut standby = (0, 0);
            let mut seen = BTreeMap::new();
            for entry in mix {
                if !matches!(entry.market.as_str(), "spot" | "on_demand")
                    || !matches!(entry.slot.as_str(), "active" | "standby")
                    || entry.reservation.is_some()
                {
                    return Err(format!("role {role}: unsupported market_mix entry {entry:?}"));
                }
                if seen.insert((&entry.slot, &entry.market, &entry.reservation), ()).is_some() {
                    return Err(format!("role {role}: duplicate market_mix entry {entry:?}"));
                }
                if entry.slot == "active" {
                    active += u64::from(entry.count);
                    if entry.market == "spot" {
                        spot += u64::from(entry.count);
                    }
                } else if entry.market == "spot" {
                    standby.0 = entry.count;
                } else {
                    standby.1 = entry.count;
                }
            }
            if active != u64::from(n_inst) {
                return Err(format!("role {role}: market_mix has {active} active instances, expected {n_inst}"));
            }
            if spot % u64::from(width) != 0 {
                return Err(format!("role {role}: active markets must each form whole PP groups"));
            }
            (spot as u32, Ok(standby))
        } else {
            let standby = standby_market(rc).map(|market| match market {
                Market::Spot => (rc.standby, 0),
                Market::OnDemand => (0, rc.standby),
            });
            if cfg.schema == "run.v3" {
                standby.as_ref().map_err(Clone::clone)?;
            }
            ((rc.spot_fraction * f64::from(groups)).round() as u32 * width, standby)
        };
        out.push(RolePlan {
            role,
            ty,
            cfg: rc.clone(),
            rpi,
            n_inst,
            n_spot,
            market_mix: standby.map(|(spot, on_demand)| [
                (false, Market::Spot, n_spot.min(n_inst)),
                (false, Market::OnDemand, n_inst.saturating_sub(n_spot)),
                (true, Market::Spot, spot),
                (true, Market::OnDemand, on_demand),
            ]),
        });
    }
    Ok(out)
}

/// The warm-start fleet of `plans`: per role, its active instances (spot first) then its
/// standby instances. Uses the current plan fields so callers can adjust packing after planning.
pub fn fleet_of(cfg: &RunConfig, plans: &[RolePlan]) -> Result<Vec<FleetEntry>, String> {
    let mut fleet = Vec::new();
    for p in plans {
        let mut append = |standby, market, count| {
            append_fleet(cfg, &mut fleet, p.role, standby, market, count);
        };
        append(false, Market::Spot, p.n_spot.min(p.n_inst));
        append(false, Market::OnDemand, p.n_inst.saturating_sub(p.n_spot));
        if let Some(mix) = &p.cfg.market_mix {
            for (name, market) in [("spot", Market::Spot), ("on_demand", Market::OnDemand)] {
                for entry in mix.iter().filter(|e| e.slot == "standby" && e.market == name) {
                    append(true, market, entry.count);
                }
            }
        } else {
            append(true, standby_market(&p.cfg)?, p.cfg.standby);
        }
    }
    Ok(fleet)
}

/// The warm-start fleet for the driver's unmodified, internally resolved plans.
pub(super) fn fleet_of_resolved(
    cfg: &RunConfig,
    plans: &[RolePlan],
) -> Result<Vec<FleetEntry>, String> {
    let mut fleet = Vec::new();
    for p in plans {
        for &(standby, market, count) in p.market_mix.as_ref().map_err(Clone::clone)? {
            append_fleet(cfg, &mut fleet, p.role, standby, market, count);
        }
    }
    Ok(fleet)
}

fn append_fleet(
    cfg: &RunConfig,
    fleet: &mut Vec<FleetEntry>,
    role: Role,
    standby: bool,
    market: Market,
    count: u32,
) {
    fleet.extend((0..count).map(|_| FleetEntry {
        role,
        market,
        standby,
        weights_resident: !standby || cfg.lifecycle.standby_weights_resident,
    }));
}

fn standby_market(cfg: &RoleConfig) -> Result<Market, String> {
    match cfg.standby_market.as_deref() {
        None | Some("spot") => Ok(Market::Spot),
        Some("on_demand") => Ok(Market::OnDemand),
        Some(m) => Err(format!("standby_market {m:?}")),
    }
}

/// The run's sorted pool universe: `pool_universe`, or the spot and on-demand pools of every
/// role's type.
pub fn pool_universe_of(cfg: &RunConfig, plans: &[RolePlan]) -> Result<Vec<PoolKey>, String> {
    let mut pool_universe: Vec<PoolKey> = if cfg.pool_universe.is_empty() {
        let location = LaunchLocation::new(&cfg.zone);
        let mut v = Vec::new();
        for p in plans {
            for m in [Market::Spot, Market::OnDemand] {
                v.push(location.pool(&p.ty.name, m).map_err(|e| e.to_string())?);
            }
        }
        v
    } else {
        cfg.pool_universe
            .iter()
            .map(|s| s.parse::<PoolKey>().map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?
    };
    pool_universe.sort();
    pool_universe.dedup();
    Ok(pool_universe)
}

/// Ids and CRN slots of the warm-start fleet, in fleet order, as [`Driver::new`] assigns them:
/// ids 0, 1, …; slot = the lowest free one of `(pool, key_ns)`. `type_of(role)` gives a role's
/// instance type; every slot gets age `age_s`.
pub fn warm_slots(
    fleet: &[FleetEntry],
    type_of: impl Fn(Role) -> Option<String>,
    location: &LaunchLocation,
    age_s: f64,
) -> Result<Vec<InstanceSlot>, String> {
    let mut next: BTreeMap<(PoolKey, KeyNs), u32> = BTreeMap::new();
    let mut out = Vec::with_capacity(fleet.len());
    for (i, f) in fleet.iter().enumerate() {
        let ty = type_of(f.role).ok_or_else(|| format!("fleet role {} has no spec", f.role))?;
        let pool = location.pool(&ty, f.market).map_err(|e| e.to_string())?;
        let ns = if f.standby {
            KeyNs::Standby(f.role)
        } else {
            KeyNs::Active(f.role)
        };
        let n = next.entry((pool.clone(), ns)).or_insert(0);
        out.push(InstanceSlot {
            instance: spotlab_core::InstanceId(i as u64),
            pool,
            key_ns: ns,
            slot: *n,
            age_s,
        });
        *n += 1;
    }
    Ok(out)
}

/// Warm-start fleet slots per pool (active and standby; all exposed to the victim mapping).
pub fn pool_counts(slots: &[InstanceSlot]) -> BTreeMap<PoolKey, u32> {
    let mut m = BTreeMap::new();
    for s in slots {
        *m.entry(s.pool.clone()).or_default() += 1;
    }
    m
}

fn load_price_metadata(path: &Path, provider: &str) -> Result<PriceMetadata, String> {
    let meta = PriceMetadata::load(path)?;
    if meta.provider != provider {
        return Err(format!(
            "price_provider_mismatch: {} has evidence for {:?} but the run uses provider {provider:?}",
            path.display(), meta.provider,
        ));
    }
    Ok(meta)
}

/// Install the resolved spot pricing policy before the driver can bill any instance.
pub(super) fn set_pricing(
    cfg: &RunConfig,
    base: &Path,
    provider: &mut ProviderModel,
    universe: &[PoolKey],
    warm_fleet: &[InstanceSlot],
    opf: Option<crate::policy::OpfParams>,
) -> Result<(), String> {
    use super::super::config::PricingConfig;
    use spotlab_core::provider::{price_timestamp, PoolConstant, Trace};
    use spotlab_core::CatalogPricing;

    let mut reachable = BTreeSet::new();
    for slot in warm_fleet {
        let pool = &slot.pool;
        reachable.insert(pool.clone());
        if let Some(opf) = opf {
            // OPF replenishes standbys on spot and may replace lost spot capacity on demand.
            if matches!(slot.key_ns, KeyNs::Standby(_)) {
                reachable.insert(PoolKey { market: Market::Spot, ..pool.clone() });
            }
            if pool.market == Market::Spot && opf.od_fallback {
                reachable.insert(PoolKey { market: Market::OnDemand, ..pool.clone() });
            }
        }
    }
    let catalog = CatalogPricing::new(provider.catalog.clone(), cfg.environment.discount)
        .map_err(|e| e.to_string())?;
    let discount = matches!(cfg.pricing, None | Some(PricingConfig::Discount));
    for pool in &reachable {
        if discount || pool.market == Market::OnDemand {
            catalog.check_pool(pool).map_err(|e| e.to_string())?;
        }
    }
    // Include reachable spot pools even when the caller supplied a narrower universe.
    let pools: BTreeSet<_> = universe
        .iter()
        .chain(&reachable)
        .filter(|pool| pool.market == Market::Spot)
        .collect();
    provider.pricing = match &cfg.pricing {
        None | Some(PricingConfig::Discount) => return Ok(()),
        Some(PricingConfig::PoolConstant { spot_usd_per_hour, meta, quantize, .. }) => {
            let az_map = if let Some(meta) = meta {
                let meta = load_price_metadata(&resolve(base, meta), &provider.name)?;
                if quantize.is_some_and(|clock| clock != meta.clock) {
                    return Err("pricing.quantize disagrees with price metadata clock".into());
                }
                meta.az_map
            } else {
                BTreeMap::new()
            };
            let price = PoolConstant::new(catalog, spot_usd_per_hour, az_map)?;
            for pool in pools {
                price.check_pool(pool)?;
            }
            Arc::new(price)
        }
        Some(PricingConfig::Trace {
            rows,
            meta,
            coverage,
            quantize,
            ..
        }) => {
            let price = Trace::load(
                catalog, &resolve(base, rows),
                load_price_metadata(&resolve(base, meta), &provider.name)?,
                &resolve(base, coverage),
                price_timestamp(cfg.t0_utc.as_deref().ok_or("trace pricing requires t0_utc")?)?,
                *quantize,
            )?;
            for pool in pools {
                price.check_pool(pool, (0.0, cfg.windows.t_end_s))?;
            }
            Arc::new(price)
        }
    };
    Ok(())
}
