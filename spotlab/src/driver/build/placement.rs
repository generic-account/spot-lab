//! Pure placement resolver (`docs/design/multizone.md` §2.1, §2.5, §6 D-1, §10 C1).
//!
//! Maps a run's `RolePlan`s and optional `[placement]` to ordered zones, logical placement units,
//! unit -> home zone assignments, warm-start physical instances with CRN slots, default pool
//! universe, and reachable pricing pools. Pure helper (no driver/engine state); wired into
//! `build/fleet.rs` in C2 and used directly by C1 identity/validation and C5 refstats.

use std::collections::{BTreeMap, BTreeSet};

use spotlab_core::provider::LaunchLocation;
use spotlab_core::{InstanceId, InstanceSlot, KeyNs, Market, PoolKey, Role};

use super::fleet::RolePlan;
use crate::driver::config::{AssignPolicy, LaunchPolicy, RunConfig};

/// One warm-start physical instance placed in a zone with its immutable unit/home metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlacedInstance {
    pub instance: InstanceId,
    pub role: Role,
    pub instance_type: String,
    pub zone: String,
    pub home_zone: String,
    pub market: Market,
    pub standby: bool,
    pub weights_resident: bool,
    pub unit_id: u32,
    pub member_idx: u32,
    pub pool: PoolKey,
    pub key_ns: KeyNs,
    pub slot: u32,
}

/// Output of the pure placement resolver (D-1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedPlacement {
    pub zones: Vec<String>,
    pub launch: LaunchPolicy,
    pub assign: AssignPolicy,
    pub target_active_units: BTreeMap<(Role, String), u32>,
    pub target_standby_units: BTreeMap<(Role, String), u32>,
    pub unit_home: BTreeMap<(Role, u32), String>,
    pub instances: Vec<PlacedInstance>,
    pub pools: Vec<PoolKey>,
    pub reachable_pools: Vec<PoolKey>,
}

impl ResolvedPlacement {
    /// Converts placed warm-start instances into CRN `InstanceSlot`s at `age_s`.
    pub fn warm_slots(&self, age_s: f64) -> Vec<InstanceSlot> {
        self.instances
            .iter()
            .map(|p| InstanceSlot {
                instance: p.instance,
                pool: p.pool.clone(),
                key_ns: p.key_ns,
                slot: p.slot,
                age_s,
            })
            .collect()
    }
}

/// Single-AZ rotation rule (`multizone.md` §2.1, §7): rep `r` uses `rotate[r % rotate.len()]`.
pub fn rotated_zone(rotate: &[String], rep: u64) -> Result<&str, String> {
    if rotate.is_empty() {
        return Err("placement rotation list must be non-empty".into());
    }
    let idx = (rep as usize) % rotate.len();
    Ok(rotate[idx].as_str())
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn lcm(a: u32, b: u32) -> u32 {
    if a == 0 || b == 0 {
        0
    } else {
        a / gcd(a, b) * b
    }
}

/// Parses and reduces `pd_ratio` (`"a:b"`) for a P/D pair and validates it against role replica
/// counts. When `pd_ratio` is absent, reduces `prefill.replicas : decode.replicas`.
pub fn pd_ratio_reduced(
    cfg: &RunConfig,
    prefill: &RolePlan,
    decode: &RolePlan,
) -> Result<(u32, u32), String> {
    let (a, b) = match cfg.candidate.pd_ratio.as_deref() {
        Some(raw) => {
            let (lhs, rhs) = raw
                .split_once(':')
                .ok_or_else(|| format!("candidate.pd_ratio {raw:?}: expected \"a:b\""))?;
            let a: u32 = lhs
                .parse()
                .map_err(|_| format!("candidate.pd_ratio {raw:?}: invalid prefill count"))?;
            let b: u32 = rhs
                .parse()
                .map_err(|_| format!("candidate.pd_ratio {raw:?}: invalid decode count"))?;
            if a == 0 || b == 0 {
                return Err(format!("candidate.pd_ratio {raw:?}: counts must be >= 1"));
            }
            let g = gcd(a, b);
            (a / g, b / g)
        }
        None => {
            let g = gcd(prefill.cfg.replicas, decode.cfg.replicas);
            (prefill.cfg.replicas / g, decode.cfg.replicas / g)
        }
    };
    if u64::from(prefill.cfg.replicas) * u64::from(b)
        != u64::from(decode.cfg.replicas) * u64::from(a)
    {
        return Err(format!(
            "P/D replicas ({}:{}) do not match reduced pd_ratio ({a}:{b})",
            prefill.cfg.replicas, decode.cfg.replicas
        ));
    }
    Ok((a, b))
}

struct SlotBuilder {
    next_id: u64,
    next_slot: BTreeMap<(PoolKey, KeyNs), u32>,
    standby_weights_resident: bool,
    instances: Vec<PlacedInstance>,
}

impl SlotBuilder {
    fn new(standby_weights_resident: bool) -> Self {
        Self {
            next_id: 0,
            next_slot: BTreeMap::new(),
            standby_weights_resident,
            instances: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        role: Role,
        instance_type: &str,
        zone: &str,
        market: Market,
        standby: bool,
        unit_id: u32,
        member_idx: u32,
    ) -> Result<(), String> {
        let pool = LaunchLocation::new(zone)
            .pool(instance_type, market)
            .map_err(|e| e.to_string())?;
        let key_ns = if standby {
            KeyNs::Standby(role)
        } else {
            KeyNs::Active(role)
        };
        let slot = self.next_slot.entry((pool.clone(), key_ns)).or_insert(0);
        let assigned_slot = *slot;
        *slot += 1;
        let id = InstanceId(self.next_id);
        self.next_id += 1;
        self.instances.push(PlacedInstance {
            instance: id,
            role,
            instance_type: instance_type.to_owned(),
            zone: zone.to_owned(),
            home_zone: zone.to_owned(),
            market,
            standby,
            weights_resident: !standby || self.standby_weights_resident,
            unit_id,
            member_idx,
            pool,
            key_ns,
            slot: assigned_slot,
        });
        Ok(())
    }
}

fn role_mix(plan: &RolePlan) -> Result<(u32, u32, u32, u32), String> {
    let mix = plan.market_mix.as_ref().map_err(Clone::clone)?;
    let (mut act_spot, mut act_od, mut sb_spot, mut sb_od) = (0u32, 0u32, 0u32, 0u32);
    for &(standby, market, count) in mix {
        match (standby, market) {
            (false, Market::Spot) => act_spot = count,
            (false, Market::OnDemand) => act_od = count,
            (true, Market::Spot) => sb_spot = count,
            (true, Market::OnDemand) => sb_od = count,
        }
    }
    Ok((act_spot, act_od, sb_spot, sb_od))
}

fn role_width(cfg: &RunConfig, plan: &RolePlan) -> u32 {
    if cfg.role_uses_pp(&plan.cfg) {
        plan.cfg.pp
    } else {
        1
    }
}

/// Pure placement resolver (`multizone.md` §2.1, §2.5, §6 D-1).
pub fn resolve_placement(cfg: &RunConfig, plans: &[RolePlan]) -> Result<ResolvedPlacement, String> {
    let (zones, launch, assign, legacy_single) = match &cfg.placement {
        None => (
            vec![cfg.zone.clone()],
            LaunchPolicy::SameZone,
            AssignPolicy::RoundRobin,
            true,
        ),
        Some(p) => {
            if p.zones.is_empty() {
                return Err("[placement].zones must be non-empty".into());
            }
            let norm = p.is_normalized_to(&cfg.zone);
            (p.zones.clone(), p.launch, p.assign, norm)
        }
    };
    let k = zones.len() as u32;
    let mut target_active_units: BTreeMap<(Role, String), u32> = BTreeMap::new();
    let mut target_standby_units: BTreeMap<(Role, String), u32> = BTreeMap::new();
    let mut unit_home: BTreeMap<(Role, u32), String> = BTreeMap::new();
    for plan in plans {
        for z in &zones {
            target_active_units.insert((plan.role, z.clone()), 0);
            target_standby_units.insert((plan.role, z.clone()), 0);
        }
    }

    let mut builder = SlotBuilder::new(cfg.lifecycle.standby_weights_resident);

    if legacy_single {
        // Legacy single-zone: keep spot-first warm-start order for CRN byte-identity with fleet.rs.
        let z = &zones[0];
        for plan in plans {
            let w = role_width(cfg, plan);
            let (act_spot, act_od, sb_spot, sb_od) = role_mix(plan)?;
            let mut uid = 0u32;
            for (standby, market, count) in [
                (false, Market::Spot, act_spot),
                (false, Market::OnDemand, act_od),
                (true, Market::Spot, sb_spot),
                (true, Market::OnDemand, sb_od),
            ] {
                let unit_size = if standby { 1 } else { w };
                let units = count / unit_size;
                for _ in 0..units {
                    unit_home.insert((plan.role, uid), z.clone());
                    if standby {
                        *target_standby_units.entry((plan.role, z.clone())).or_default() += 1;
                    } else {
                        *target_active_units.entry((plan.role, z.clone())).or_default() += 1;
                    }
                    for m in 0..unit_size {
                        builder.push(plan.role, &plan.ty.name, z, market, standby, uid, m)?;
                    }
                    uid += 1;
                }
            }
        }
    } else if plans.len() == 1 {
        let plan = &plans[0];
        let w = role_width(cfg, plan);
        let (act_spot, act_od, sb_spot, sb_od) = role_mix(plan)?;
        if act_od % w != 0 || act_spot % w != 0 {
            return Err(format!(
                "role {}: active markets must form whole placement units of width {w}",
                plan.role
            ));
        }
        if sb_od % w != 0 || sb_spot % w != 0 {
            return Err(format!(
                "role {}: standby markets must form whole placement units of width {w}",
                plan.role
            ));
        }
        let od_units = act_od / w;
        let spot_units = act_spot / w;
        let active_units = od_units + spot_units;
        if active_units < k {
            return Err(format!(
                "spread-{k} requires at least {k} active units for role {} (got {active_units})",
                plan.role
            ));
        }
        // Round-robin over ordered zones: On-Demand first, then Spot (§2.1).
        for u in 0..active_units {
            let z = &zones[(u % k) as usize];
            let market = if u < od_units {
                Market::OnDemand
            } else {
                Market::Spot
            };
            unit_home.insert((plan.role, u), z.clone());
            *target_active_units.entry((plan.role, z.clone())).or_default() += 1;
            for m in 0..w {
                builder.push(plan.role, &plan.ty.name, z, market, false, u, m)?;
            }
        }
        let sb_od_units = sb_od / w;
        let sb_spot_units = sb_spot / w;
        let standby_units = sb_od_units + sb_spot_units;
        // Standby continues the active round-robin sequence (§2.1: OD, then Spot, then standby).
        for s in 0..standby_units {
            let z = &zones[((active_units + s) % k) as usize];
            let market = if s < sb_od_units {
                Market::OnDemand
            } else {
                Market::Spot
            };
            let uid = active_units + s;
            unit_home.insert((plan.role, uid), z.clone());
            *target_standby_units.entry((plan.role, z.clone())).or_default() += 1;
            for m in 0..w {
                builder.push(plan.role, &plan.ty.name, z, market, true, uid, m)?;
            }
        }
    } else {
        // P/D: one placement unit = one minimal integral service group (§2.1).
        let p = plans
            .iter()
            .find(|pl| pl.role == Role::Prefill)
            .ok_or("P/D placement missing prefill role")?;
        let d = plans
            .iter()
            .find(|pl| pl.role == Role::Decode)
            .ok_or("P/D placement missing decode role")?;
        let (p_rep, d_rep) = pd_ratio_reduced(cfg, p, d)?;
        let p_w = role_width(cfg, p);
        let d_w = role_width(cfg, d);
        let s_p = p.rpi / gcd(p.rpi, p_rep);
        let s_d = d.rpi / gcd(d.rpi, d_rep);
        let scale = lcm(s_p, s_d);
        let p_inst_per_group = (p_rep * scale / p.rpi) * p_w;
        let d_inst_per_group = (d_rep * scale / d.rpi) * d_w;
        if p.n_inst % p_inst_per_group != 0 || d.n_inst % d_inst_per_group != 0 {
            return Err(format!(
                "P/D fleet ({} prefill, {} decode instances) is not an integral multiple of service group ({p_inst_per_group}, {d_inst_per_group})",
                p.n_inst, d.n_inst
            ));
        }
        let n_groups = p.n_inst / p_inst_per_group;
        if n_groups != d.n_inst / d_inst_per_group {
            return Err("P/D prefill and decode service group counts disagree".into());
        }
        if n_groups < k {
            return Err(format!(
                "spread-{k} requires at least {k} P/D service groups (got {n_groups})"
            ));
        }
        let (p_act_spot, p_act_od, p_sb_spot, p_sb_od) = role_mix(p)?;
        let (d_act_spot, d_act_od, d_sb_spot, d_sb_od) = role_mix(d)?;
        if p_act_od % p_inst_per_group != 0
            || p_act_spot % p_inst_per_group != 0
            || d_act_od % d_inst_per_group != 0
            || d_act_spot % d_inst_per_group != 0
        {
            return Err(format!(
                "P/D active markets must be integral per service group ({p_inst_per_group} prefill, {d_inst_per_group} decode instances/group)"
            ));
        }
        let p_od_groups = p_act_od / p_inst_per_group;
        let d_od_groups = d_act_od / d_inst_per_group;
        for g in 0..n_groups {
            let z = &zones[(g % k) as usize];
            let p_market = if g < p_od_groups {
                Market::OnDemand
            } else {
                Market::Spot
            };
            let d_market = if g < d_od_groups {
                Market::OnDemand
            } else {
                Market::Spot
            };
            unit_home.insert((Role::Prefill, g), z.clone());
            unit_home.insert((Role::Decode, g), z.clone());
            *target_active_units.entry((Role::Prefill, z.clone())).or_default() += 1;
            *target_active_units.entry((Role::Decode, z.clone())).or_default() += 1;
            for m in 0..p_inst_per_group {
                builder.push(Role::Prefill, &p.ty.name, z, p_market, false, g, m)?;
            }
            for m in 0..d_inst_per_group {
                builder.push(Role::Decode, &d.ty.name, z, d_market, false, g, m)?;
            }
        }
        // Standby per role: OD first then Spot, continuing each role's round-robin sequence
        // after its `n_groups` active units (§2.1: one sequence across classes).
        for (plan, w, sb_od, sb_spot) in [
            (p, p_w, p_sb_od, p_sb_spot),
            (d, d_w, d_sb_od, d_sb_spot),
        ] {
            if sb_od % w != 0 || sb_spot % w != 0 {
                return Err(format!(
                    "role {}: standby markets must form whole units of width {w}",
                    plan.role
                ));
            }
            let sb_od_units = sb_od / w;
            let sb_spot_units = sb_spot / w;
            for s in 0..(sb_od_units + sb_spot_units) {
                let z = &zones[((n_groups + s) % k) as usize];
                let market = if s < sb_od_units {
                    Market::OnDemand
                } else {
                    Market::Spot
                };
                let uid = n_groups + s;
                unit_home.insert((plan.role, uid), z.clone());
                *target_standby_units.entry((plan.role, z.clone())).or_default() += 1;
                for m in 0..w {
                    builder.push(plan.role, &plan.ty.name, z, market, true, uid, m)?;
                }
            }
        }
    }

    // Pool universe: explicit `cfg.pool_universe`, else all placement zones x role types x {Spot, OD}.
    let mut pools: Vec<PoolKey> = if cfg.pool_universe.is_empty() {
        let mut v = Vec::new();
        for z in &zones {
            let loc = LaunchLocation::new(z);
            for plan in plans {
                for m in [Market::Spot, Market::OnDemand] {
                    v.push(loc.pool(&plan.ty.name, m).map_err(|e| e.to_string())?);
                }
            }
        }
        v
    } else {
        cfg.pool_universe
            .iter()
            .map(|s| s.parse::<PoolKey>().map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?
    };
    pools.sort();
    pools.dedup();

    // Reachable pricing pools (§2.5): all placement zones x role types x reachable markets.
    let opf = (cfg.policy_name().ok() == Some("overprovision_fallback"))
        .then(|| cfg.opf_params().ok())
        .flatten();
    let mut reachable = BTreeSet::new();
    for plan in plans {
        let (act_spot, act_od, sb_spot, sb_od) = role_mix(plan)?;
        let mut markets = BTreeSet::new();
        if act_spot > 0 || sb_spot > 0 {
            markets.insert(Market::Spot);
        }
        if act_od > 0 || sb_od > 0 {
            markets.insert(Market::OnDemand);
        }
        if let Some(o) = opf {
            if sb_spot > 0 || sb_od > 0 {
                markets.insert(Market::Spot);
            }
            if act_spot > 0 && o.od_fallback {
                markets.insert(Market::OnDemand);
            }
        }
        for z in &zones {
            let loc = LaunchLocation::new(z);
            for &m in &markets {
                reachable.insert(loc.pool(&plan.ty.name, m).map_err(|e| e.to_string())?);
            }
        }
    }

    Ok(ResolvedPlacement {
        zones,
        launch,
        assign,
        target_active_units,
        target_standby_units,
        unit_home,
        instances: builder.instances,
        pools,
        reachable_pools: reachable.into_iter().collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::build::{plan_roles, provider_of};
    use std::path::Path;

    fn repo() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap()
    }

    fn agg_cfg(extra_cand: &str, extra_top: &str) -> RunConfig {
        let text = format!(
            r#"
schema = "run.v3"
experiment = "t"
mode = "long_horizon"
rep = 0
seed_base = 1
provider = {{ path = "providers/aws.toml", sha256 = "{h}" }}
zone = "us-east-1a"
{extra_top}

[engine]
model = {{ path = "catalog/models/llama-3.1-8b-instruct.toml", sha256 = "{h}" }}
hardware = "h100"
kv_blocks = 1000
[engine.scheduler]
policy = "fcfs"
enable_chunked_prefill = true
max_num_batched_tokens = 2048
max_num_seqs = 16
block_size = 64

[workload]
file = {{ path = "spotlab/tests/golden/fixtures/w.jsonl", sha256 = "{h}" }}
form = "request"
composition = {{ op = "replay" }}

[windows]
t_warm_s = 0
t_end_s = 60

[candidate]
{extra_cand}

[environment]
process = {{ name = "none" }}
"#,
            h = "0".repeat(64)
        );
        RunConfig::from_toml_str(&text).unwrap()
    }

    #[test]
    fn aggregated_round_robin_counts_and_markets() {
        // 5 active instances (2 OD, 3 Spot) + 2 standby (1 OD, 1 Spot) across 3 zones.
        let cfg = agg_cfg(
            r#"
policy = "overprovision_fallback"
[candidate.aggregated]
instance_type = "p5.48xlarge"
tp = 8
replicas = 5
market_mix = [
  { slot = "active", market = "on_demand", count = 2 },
  { slot = "active", market = "spot", count = 3 },
  { slot = "standby", market = "on_demand", count = 1 },
  { slot = "standby", market = "spot", count = 1 },
]
"#,
            r#"
[placement]
zones = ["us-east-1a", "us-east-1b", "us-east-1c"]
launch = "preferred_fallback"
assign = "round_robin"
"#,
        );
        let (provider, _) = provider_of(&cfg, repo()).unwrap();
        let plans = plan_roles(&cfg, &provider.catalog).unwrap();
        let res = resolve_placement(&cfg, &plans).unwrap();

        // Active targets: 2, 2, 1. Standby continues the sequence at u=5: targets 1, 0, 1.
        assert_eq!(res.target_active_units[&(Role::Aggregated, "us-east-1a".into())], 2);
        assert_eq!(res.target_active_units[&(Role::Aggregated, "us-east-1b".into())], 2);
        assert_eq!(res.target_active_units[&(Role::Aggregated, "us-east-1c".into())], 1);
        assert_eq!(res.target_standby_units[&(Role::Aggregated, "us-east-1a".into())], 1);
        assert_eq!(res.target_standby_units[&(Role::Aggregated, "us-east-1b".into())], 0);
        assert_eq!(res.target_standby_units[&(Role::Aggregated, "us-east-1c".into())], 1);

        // Active order: OD first (u=0 -> 1a, u=1 -> 1b), then Spot (u=2 -> 1c, u=3 -> 1a, u=4 -> 1b).
        let active: Vec<_> = res.instances.iter().filter(|i| !i.standby).collect();
        assert_eq!(active.len(), 5);
        assert_eq!(
            active
                .iter()
                .map(|i| (i.unit_id, i.zone.as_str(), i.market))
                .collect::<Vec<_>>(),
            vec![
                (0, "us-east-1a", Market::OnDemand),
                (1, "us-east-1b", Market::OnDemand),
                (2, "us-east-1c", Market::Spot),
                (3, "us-east-1a", Market::Spot),
                (4, "us-east-1b", Market::Spot),
            ]
        );
        // Standby order: OD first (u=5 -> 1c), then Spot (u=6 -> 1a), continuing after the active units.
        let standby: Vec<_> = res.instances.iter().filter(|i| i.standby).collect();
        assert_eq!(
            standby
                .iter()
                .map(|i| (i.unit_id, i.zone.as_str(), i.market))
                .collect::<Vec<_>>(),
            vec![
                (5, "us-east-1c", Market::OnDemand),
                (6, "us-east-1a", Market::Spot),
            ]
        );
        // 3 zones x 2 markets = 6 pools in universe and reachable.
        assert_eq!(res.pools.len(), 6);
        assert_eq!(res.reachable_pools.len(), 6);
    }

    #[test]
    fn spread_k_rejects_fewer_than_k_units() {
        let cfg = agg_cfg(
            r#"
policy = "drain"
[candidate.aggregated]
instance_type = "p5.48xlarge"
tp = 8
replicas = 2
spot_fraction = 1.0
"#,
            r#"
[placement]
zones = ["us-east-1a", "us-east-1b", "us-east-1c"]
"#,
        );
        let (provider, _) = provider_of(&cfg, repo()).unwrap();
        let plans = plan_roles(&cfg, &provider.catalog).unwrap();
        let err = resolve_placement(&cfg, &plans).unwrap_err();
        assert!(err.contains("spread-3"), "{err}");
    }

    fn pd_cfg(zones: &str, decode_extra: &str) -> RunConfig {
        let text = format!(
            r#"
schema = "run.v3"
experiment = "t"
mode = "long_horizon"
rep = 0
seed_base = 1
provider = {{ path = "providers/aws.toml", sha256 = "{h}" }}
zone = "us-east-1a"

[placement]
zones = {zones}
launch = "same_zone"

[engine]
model = {{ path = "catalog/models/llama-3.1-8b-instruct.toml", sha256 = "{h}" }}
hardware = "h100"
kv_blocks = 1000
[engine.scheduler]
policy = "fcfs"
enable_chunked_prefill = true
max_num_batched_tokens = 2048
max_num_seqs = 16
block_size = 64

[workload]
file = {{ path = "spotlab/tests/golden/fixtures/w.jsonl", sha256 = "{h}" }}
form = "request"
composition = {{ op = "replay" }}

[windows]
t_warm_s = 0
t_end_s = 60

[candidate]
policy = "vllm_restart"
pd_ratio = "1:1"
[candidate.prefill]
instance_type = "p5.48xlarge"
tp = 8
pp = 2
multi_instance = "pp"
replicas = 3
spot_fraction = 0.667
[candidate.decode]
instance_type = "p5.48xlarge"
tp = 8
replicas = 3
spot_fraction = 0.0
{decode_extra}

[roles.prefill.pp]
stage_layers = [16, 16]
vocab_size = 128256
tie_word_embeddings = false
embedding_precision = "bf16"
hbm_bytes = 85899345920
gpu_memory_utilization = 0.9
workspace_bytes = 2000000000
[roles.prefill.pp.expect]
kv_heads_per_rank = 1
kv_head_copies = 1
weight_bytes_per_rank = [10, 10]
kv_bytes_per_block_per_rank = [4, 4]
kv_blocks = 1000

[environment]
process = {{ name = "none" }}
"#,
            h = "0".repeat(64)
        );
        RunConfig::from_toml_str(&text).unwrap()
    }

    #[test]
    fn pd_integral_service_groups_with_pp_members() {
        // P/D with PP2 prefill (p=2:1 ratio, 1:1 with PP2 => 2 prefill members + 1 decode per group),
        // 3 service groups across 3 zones: prefill has 6 instances (3 replicas * PP2), decode has 3 instances.
        let cfg = pd_cfg(r#"["us-east-1a", "us-east-1b", "us-east-1c"]"#, "");
        let (provider, _) = provider_of(&cfg, repo()).unwrap();
        let plans = plan_roles(&cfg, &provider.catalog).unwrap();
        let res = resolve_placement(&cfg, &plans).unwrap();

        // 3 groups across 3 zones: each group has 2 prefill PP members + 1 decode = 3 instances (9 total).
        assert_eq!(res.instances.len(), 9);
        for z in ["us-east-1a", "us-east-1b", "us-east-1c"] {
            assert_eq!(res.target_active_units[&(Role::Prefill, z.into())], 1);
            assert_eq!(res.target_active_units[&(Role::Decode, z.into())], 1);
            let p_here: Vec<_> = res
                .instances
                .iter()
                .filter(|i| i.role == Role::Prefill && i.zone == z)
                .collect();
            let d_here: Vec<_> = res
                .instances
                .iter()
                .filter(|i| i.role == Role::Decode && i.zone == z)
                .collect();
            assert_eq!(p_here.len(), 2);
            assert_eq!(d_here.len(), 1);
            assert_eq!(p_here[0].unit_id, d_here[0].unit_id);
            assert_eq!(p_here[1].unit_id, d_here[0].unit_id);
        }
        // Group 0 (us-east-1a) prefill is OD; groups 1, 2 (1b, 1c) prefill are Spot.
        let p_markets: Vec<_> = res
            .instances
            .iter()
            .filter(|i| i.role == Role::Prefill && i.member_idx == 0)
            .map(|i| (i.zone.as_str(), i.market))
            .collect();
        assert_eq!(
            p_markets,
            vec![
                ("us-east-1a", Market::OnDemand),
                ("us-east-1b", Market::Spot),
                ("us-east-1c", Market::Spot),
            ]
        );
    }

    #[test]
    fn pd_standby_continues_round_robin_after_groups() {
        // 3 service groups over 2 zones (a, b, a); 2 decode standbys continue the sequence at
        // position 3 (b, a) rather than restarting at zone 0.
        let cfg = pd_cfg(r#"["us-east-1a", "us-east-1b"]"#, "standby = 2");
        let (provider, _) = provider_of(&cfg, repo()).unwrap();
        let plans = plan_roles(&cfg, &provider.catalog).unwrap();
        let res = resolve_placement(&cfg, &plans).unwrap();
        let groups: Vec<_> = res
            .instances
            .iter()
            .filter(|i| i.role == Role::Decode && !i.standby)
            .map(|i| (i.unit_id, i.zone.as_str()))
            .collect();
        assert_eq!(groups, vec![(0, "us-east-1a"), (1, "us-east-1b"), (2, "us-east-1a")]);
        let standby: Vec<_> = res
            .instances
            .iter()
            .filter(|i| i.standby)
            .map(|i| (i.role, i.unit_id, i.zone.as_str()))
            .collect();
        assert_eq!(
            standby,
            vec![(Role::Decode, 3, "us-east-1b"), (Role::Decode, 4, "us-east-1a")]
        );
        assert_eq!(res.target_standby_units[&(Role::Decode, "us-east-1a".into())], 1);
        assert_eq!(res.target_standby_units[&(Role::Decode, "us-east-1b".into())], 1);
    }

    #[test]
    fn rotation_cycles_by_rep() {
        let azs = vec![
            "us-east-1a".to_string(),
            "us-east-1b".to_string(),
            "us-east-1c".to_string(),
        ];
        assert_eq!(rotated_zone(&azs, 0).unwrap(), "us-east-1a");
        assert_eq!(rotated_zone(&azs, 1).unwrap(), "us-east-1b");
        assert_eq!(rotated_zone(&azs, 2).unwrap(), "us-east-1c");
        assert_eq!(rotated_zone(&azs, 3).unwrap(), "us-east-1a");
        assert!(rotated_zone(&[], 0).is_err());
    }
}
