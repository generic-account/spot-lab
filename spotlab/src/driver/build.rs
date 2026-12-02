//! Builds a [`Driver`] from a `run.v2` config, and the run's `manifest.json`.
//!
//! Packing (arch §10.1): each instance of a role hosts `GPUs / TP` replicas (or the validation
//! override `replicas_per_instance`); instances = replicas ÷ replicas-per-instance (an integer);
//! spot instances = round(spot_fraction × instances), the first ones by id; standby instances
//! come on top. IL's hardware `gpus_per_node` must equal the instance's GPUs, so IL nodes are
//! instances (`hardware = "auto"` derives it from the provider catalog: [`auto_hardware`]).
//!
//! Each role gets its own engine ([`super::config::EngineConfig::for_role`]): hardware, KV
//! capacity, scheduler and AISim pricer; P/D pools are built with
//! `Topology::from_disagg_per_pool` (IL patch 14). [`refstats`] reuses the provider, packing,
//! fleet and environment builders for `spotlab-refstats`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use inference_lab::compute::StepPricer;
use inference_lab::config::{
    ClusterSpec, DisaggTopology, FabricConfig, FabricLink, HardwareConfig, LinkTemplate,
    ModelSpec, NicTemplate, ParallelConfig, RouterConfig,
};
use inference_lab::simulation::{Engine, MigrationConfig, MigrationMode, Topology};
use serde_json::{json, Value};
use spotlab_core::workload::sources::{
    NsMode, RequestComposition, RequestFile, RequestSource, SessionComposition, SessionFile,
    SessionFormSource, Window,
};
use spotlab_core::{
    key_hash, Availability, Catalog, DeadlineAction, EnvironmentProcess, InstanceSlot,
    InstanceTypeSpec, IntraNode, KeyNs, KeyPart, LeadMixture, Market, PoolKey, ProviderModel,
    ProviderSpec, Role, VictimModel,
};

use spotlab_core::env::{
    ec_t0, AlwaysAvailable, CountVictim, EventConditioned, FitV2, FractionVictim,
    RegimeCompound, RegimeCompoundSpec, Rho, TraceFile, TraceReplay, UnavailFallback, WindowStart,
    Windowed, WindowedSpec,
};

use super::config::{resolve, RoleConfig, RunConfig};
use super::doubles::ScriptedEnvironment;
use super::{
    add_weight_source, Driver, DriverInit, DriverParams, EcAges, FleetEntry, NicBurst, RoleSpec,
    WeightLoad, Workload,
};
use crate::workload::blocks;

/// IL patches compiled into this build and used by the driver (arch §11.2).
pub const IL_PATCHES: &[u32] = &[1, 2, 3, 4, 5, 6, 10, 11, 12, 14, 15, 16];

/// Gbit/s → bytes/s.
fn gbps_to_bytes(gbps: f64) -> f64 {
    gbps * 1e9 / 8.0
}

/// What the manifest needs besides the config.
#[derive(Clone, Debug)]
pub struct BuildInfo {
    pub rep_seed: u64,
    pub pool_universe: Vec<PoolKey>,
    pub router: Value,
    pub workload: Value,
    /// Per role: the weight-load model (manifest `components.weight_load`).
    pub weight_load: Vec<Value>,
    /// Per role: the resolved engine (manifest `components.engine`).
    pub engines: Vec<Value>,
    /// Configuration warnings (manifest `warnings`), e.g. deprecated keys.
    pub warnings: Vec<String>,
    /// Resolved P/D hand-off routing (manifest `components.handoff`).
    pub handoff: Value,
    pub policy: String,
    /// Resolved environment (process parameters, declared hazards, victim, availability).
    pub environment: Value,
    /// SPOTLAB: patch 7. Flow sharing: mode, class weights / priorities, per-flow cap of
    /// hand-off and rec flows (manifest `components.flow_sharing`).
    pub flow_sharing: Value,
}

/// Rep seed (schemas §0.5): `key_hash(seed_base, ["rep", U(i)])`.
pub fn rep_seed(seed_base: u64, rep: u64) -> u64 {
    key_hash(seed_base, &[KeyPart::S("rep"), KeyPart::U(rep)])
}

/// Sorted-key JSON of a TOML value (the canonical form hashed into ids, schemas §5).
pub fn canonical_json(v: &toml::Value) -> String {
    fn conv(v: &toml::Value) -> Value {
        match v {
            toml::Value::String(s) => json!(s),
            toml::Value::Integer(i) => json!(i),
            toml::Value::Float(f) => json!(f),
            toml::Value::Boolean(b) => json!(b),
            toml::Value::Datetime(d) => json!(d.to_string()),
            toml::Value::Array(a) => Value::Array(a.iter().map(conv).collect()),
            toml::Value::Table(t) => {
                let mut m = serde_json::Map::new();
                let mut keys: Vec<_> = t.keys().collect();
                keys.sort();
                for k in keys {
                    m.insert(k.clone(), conv(&t[k]));
                }
                Value::Object(m)
            }
        }
    }
    // serde_json's default Map is a BTreeMap: keys serialize sorted.
    conv(v).to_string()
}

fn id_of(s: &str) -> String {
    format!("{:016x}", key_hash(0, &[KeyPart::S(s)]))
}

/// KV capacity of `kv_blocks` scheduler blocks of `block_size` tokens: blocks are counted in
/// [`ModelSpec::kv_block_bytes`] (the content KV of a block), the unit IL's KV manager uses.
/// `kv_storage_bytes(block_size)` would add each windowed layer's per-request window state to
/// every block and oversize capacity for sliding-window / auxiliary-state models.
pub fn kv_capacity_bytes(model: &ModelSpec, kv_blocks: u64, block_size: u32) -> u64 {
    kv_blocks * model.kv_block_bytes(block_size)
}

fn load_model(path: &Path) -> Result<ModelSpec, String> {
    let model: ModelSpec = toml::from_str(
        &std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?,
    )
    .map_err(|e| format!("{}: {e}", path.display()))?;
    model.validate()?;
    Ok(model)
}

/// Per-role AISim step pricers (absent role = IL roofline).
pub type RolePricers = BTreeMap<Role, Arc<dyn StepPricer>>;

/// The provider model of a run (with the `[environment].notice` override) and its nominal
/// notice lead.
pub fn provider_of(cfg: &RunConfig, base: &Path) -> Result<(ProviderModel, f64), String> {
    let pspec = ProviderSpec::load(resolve(base, &cfg.provider)).map_err(|e| e.to_string())?;
    let mut provider = pspec
        .build(cfg.environment.discount)
        .map_err(|e| e.to_string())?;
    let mut nominal_lead = pspec.notice.lead_s;
    if let Some(n) = &cfg.environment.notice {
        provider.notice = Arc::new(
            LeadMixture::new(n.lead_s, n.p_zero, DeadlineAction::Terminate)
                .map_err(|e| e.to_string())?,
        );
        nominal_lead = n.lead_s;
    }
    Ok((provider, nominal_lead))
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
        let rpi = rc.replicas_per_instance.unwrap_or(ty.gpus / rc.tp);
        if rpi == 0 || rpi > ty.gpus / rc.tp || rc.replicas % rpi != 0 || rc.replicas == 0 {
            return Err(format!(
                "role {role}: {} replicas do not pack into instances of {rpi} replicas",
                rc.replicas
            ));
        }
        let n_inst = rc.replicas / rpi;
        let n_spot = (rc.spot_fraction * f64::from(n_inst)).round() as u32;
        out.push(RolePlan {
            role,
            ty,
            cfg: rc.clone(),
            rpi,
            n_inst,
            n_spot,
        });
    }
    Ok(out)
}

/// The warm-start fleet of `plans`: per role, its active instances (spot first) then its
/// standby instances.
pub fn fleet_of(cfg: &RunConfig, plans: &[RolePlan]) -> Result<Vec<FleetEntry>, String> {
    let mut fleet = Vec::new();
    for p in plans {
        for j in 0..p.n_inst {
            fleet.push(FleetEntry {
                role: p.role,
                market: if j < p.n_spot { Market::Spot } else { Market::OnDemand },
                standby: false,
                weights_resident: true,
            });
        }
        let sb_market = match p.cfg.standby_market.as_deref() {
            None | Some("spot") => Market::Spot,
            Some("on_demand") => Market::OnDemand,
            Some(m) => return Err(format!("standby_market {m:?}")),
        };
        for _ in 0..p.cfg.standby {
            fleet.push(FleetEntry {
                role: p.role,
                market: sb_market,
                standby: true,
                weights_resident: cfg.lifecycle.standby_weights_resident,
            });
        }
    }
    Ok(fleet)
}

/// The run's sorted pool universe: `pool_universe`, or the spot and on-demand pools of every
/// role's type.
pub fn pool_universe_of(cfg: &RunConfig, plans: &[RolePlan]) -> Result<Vec<PoolKey>, String> {
    let mut pool_universe: Vec<PoolKey> = if cfg.pool_universe.is_empty() {
        let mut v = Vec::new();
        for p in plans {
            for m in [Market::Spot, Market::OnDemand] {
                v.push(PoolKey::new(&p.ty.name, cfg.zone.clone(), m).map_err(|e| e.to_string())?);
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

/// IL hardware catalog name of a provider-catalog GPU (an AIC system name).
pub fn il_gpu_name(gpu: &str) -> String {
    match gpu {
        "h100_sxm" => "h100".into(),
        "h200_sxm" => "h200".into(),
        "rtx_pro_6000_server" => "rtx-pro-6000".into(),
        g => g
            .trim_end_matches("_sxm")
            .trim_end_matches("_server")
            .replace('_', "-"),
    }
}

/// The IL hardware of `ty` for `hardware = "auto"` (arch §8.6): the GPU's compute spec (FLOP
/// rates, memory bandwidth, collective latencies, `[memory]` stores) from IL's catalog by GPU
/// name, with the instance's shape from the provider catalog: `gpus_per_node` = the instance's
/// GPUs, HBM = `hbm_gib_per_gpu` GiB, the scale-up fabric NVLink (the IL entry's) or PCIe (the
/// entry's GPU→PCIe link, no in-network reduction) per `intra_node`, and scale-out plus the
/// GPU→network `nic` link at each GPU's share of the instance NIC (RDMA sub-cap if given, else
/// the sustained total), scaled by `eff`. The node-shared NIC itself (sub-caps, burst) is added
/// by the driver for every hardware choice.
pub fn auto_hardware(ty: &InstanceTypeSpec, eff: f64) -> Result<HardwareConfig, String> {
    let name = il_gpu_name(&ty.gpu);
    let mut hw = inference_lab::catalog::hardware(&name)
        .map_err(|e| format!("hardware = \"auto\" for {} (GPU {}): {e}", ty.name, ty.gpu))?;
    let entry_fabric = hw
        .fabric
        .ok_or_else(|| format!("IL hardware {name:?} has no [fabric]"))?;
    hw.memory_capacity = (ty.hbm_gib_per_gpu * 1_073_741_824.0) as u64;
    let mem = hw.memory.get_or_insert_with(Default::default);
    mem.gpus_per_node = Some(ty.gpus);
    let has_nvlink =
        mem.links.iter().any(|l| l.name == "nvlink") || entry_fabric.scale_up.in_network_reduction;
    let scale_up = match ty.intra_node {
        IntraNode::Nvlink => {
            if !has_nvlink {
                return Err(format!(
                    "{}: intra_node = \"nvlink\" but IL hardware {name:?} has no NVLink",
                    ty.name
                ));
            }
            entry_fabric.scale_up
        }
        IntraNode::Pcie => FabricLink {
            bandwidth: mem
                .links
                .iter()
                .find(|l| l.from == "gpu" && l.name == "pcie")
                .map_or(entry_fabric.scale_up.bandwidth, |l| l.bandwidth),
            latency: entry_fabric.scale_up.latency,
            in_network_reduction: false,
        },
    };
    let sustained = ty
        .burst
        .as_ref()
        .map_or(ty.nic_total_gbps, |b| b.baseline_gbps.min(ty.nic_total_gbps));
    let per_gpu_nic = |gbps: f64| gbps_to_bytes(gbps) * eff / f64::from(ty.gpus);
    let out_bw = per_gpu_nic(ty.nic_protocol_cap_gbps.rdma.unwrap_or(sustained).min(sustained));
    let out_latency = entry_fabric.scale_out.map_or(2e-5, |o| o.latency);
    hw.fabric = Some(FabricConfig {
        gpus_per_node: ty.gpus,
        scale_up,
        scale_out: Some(FabricLink {
            bandwidth: out_bw,
            latency: out_latency,
            in_network_reduction: false,
        }),
    });
    let nic_link = per_gpu_nic(sustained);
    let mut has_nic_link = false;
    for l in mem.links.iter_mut().filter(|l| l.to == "network") {
        l.bandwidth = nic_link;
        has_nic_link = true;
    }
    if !has_nic_link {
        mem.links.push(LinkTemplate {
            name: "nic".into(),
            from: "gpu".into(),
            to: "network".into(),
            bandwidth: nic_link,
            latency: 0.0,
        });
    }
    hw.name = format!("{} ({} auto)", hw.name, ty.name);
    mem.validate()?;
    Ok(hw)
}

/// The IL hardware of a role: `"auto"` ([`auto_hardware`]), a path to a `HardwareConfig` TOML
/// (ends in `.toml`, resolved against `base`), or an IL catalog name. Its `gpus_per_node` must
/// equal the instance's GPUs (IL nodes are instances).
pub fn resolve_hardware(
    spec: &str,
    ty: &InstanceTypeSpec,
    base: &Path,
    eff: f64,
) -> Result<HardwareConfig, String> {
    let hw = if spec == "auto" {
        auto_hardware(ty, eff)?
    } else if spec.ends_with(".toml") {
        let path = resolve(base, Path::new(spec));
        let hw: HardwareConfig = toml::from_str(
            &std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?,
        )
        .map_err(|e| format!("{}: {e}", path.display()))?;
        if let Some(m) = &hw.memory {
            m.validate().map_err(|e| format!("{}: {e}", path.display()))?;
        }
        hw
    } else {
        inference_lab::catalog::hardware(spec)?
    };
    if hw.gpus_per_node() != ty.gpus {
        return Err(format!(
            "IL hardware {spec} has {} GPUs per node, instance type {} has {}",
            hw.gpus_per_node(),
            ty.name,
            ty.gpus
        ));
    }
    Ok(hw)
}

/// SPOTLAB: patch 16 (spec). `[roles.<role>.spec]` of `role`, validated; unknown role keys are
/// an error.
pub fn role_spec(cfg: &RunConfig, role: Role) -> Result<Option<super::config::SpecRole>, String> {
    if let Some(k) = cfg
        .roles
        .keys()
        .find(|k| !matches!(k.as_str(), "aggregated" | "prefill" | "decode"))
    {
        return Err(format!("[roles.{k}]: aggregated | prefill | decode"));
    }
    let Some(s) = cfg.roles.get(&role.to_string()).and_then(|r| r.spec.clone()) else {
        return Ok(None);
    };
    s.to_il().map_err(|e| format!("[roles.{role}.spec] {e}"))?;
    Ok(Some(s))
}

/// Builds the driver. `base` resolves relative paths; `pricers` (AISim, per role) are optional —
/// a role without one is priced by IL's roofline (bounds and tests only).
pub fn build_driver(
    cfg: &RunConfig,
    base: &Path,
    pricers: &RolePricers,
) -> Result<(Driver, BuildInfo), String> {
    let seed = rep_seed(cfg.seed_base, cfg.rep);
    let mut warnings = Vec::new();
    // ---- provider (+ experiment notice override)
    let (provider, nominal_lead) = provider_of(cfg, base)?;
    // ---- model
    let model = load_model(&resolve(base, &cfg.engine.model))?;
    // ---- roles, packing, fleet
    let plans = plan_roles(cfg, &provider.catalog)?;
    let mut clusters = Vec::new();
    let mut scheds = Vec::new();
    let mut roles = Vec::new();
    let mut weight_load = Vec::new();
    let mut engines = Vec::new();
    let eff = cfg.network.transport_efficiency;
    if !(eff > 0.0 && eff <= 1.0) {
        return Err(format!("network.transport_efficiency {eff} must lie in (0, 1]"));
    }
    if !(cfg.network.deser_gbps > 0.0) {
        return Err("network.deser_gbps must be > 0".into());
    }
    let (wsrc, wsrc_warning) = cfg.network.weight_source()?;
    warnings.extend(wsrc_warning);
    let aggregate = gbps_to_bytes(wsrc.aggregate_gbps.gbps()) * eff;
    let mut handoff = handoff_net(&cfg.network.handoff_protocol, &plans, eff)?;
    warnings.extend(handoff.warnings.iter().cloned());
    // SPOTLAB: patch 7. Flow sharing; `handoff_flow_cap = "protocol"` keeps the per-flow cap
    // patch 15 resolved for the hand-off protocol (hand-offs over the NICs, rec flows,
    // flow_estimate_s), `"none"` (default) unsets it.
    let sharing = cfg.network.sharing_policy()?;
    let flow_cap = if cfg.network.protocol_flow_cap()? {
        handoff.cap
    } else {
        None
    };
    handoff.cap = flow_cap;
    for (k, p) in plans.iter().enumerate() {
        let (role, rc, ty) = (p.role, &p.cfg, &p.ty);
        let re = cfg.engine.for_role(role)?;
        let mut sched = re.scheduler.clone();
        let b_kv = blocks::hashing_block_size(sched.block_size);
        sched.block_size = b_kv;
        sched.max_model_len = Some(model.max_seq_len);
        sched.kv_cache_capacity = kv_capacity_bytes(&model, re.kv_blocks, b_kv);
        let hardware = resolve_hardware(&re.hardware, ty, base, eff)
            .map_err(|e| format!("role {role}: {e}"))?;
        // SPOTLAB: patch 16 (spec). `[roles.<role>.spec]`, labeled in the manifest.
        let spec_role = role_spec(cfg, role)?;
        engines.push(json!({
            "role": role.to_string(), "hardware": re.hardware, "il_hardware": hardware.name,
            "gpus_per_node": hardware.gpus_per_node(), "memory_capacity": hardware.memory_capacity,
            "kv_blocks": re.kv_blocks, "spec": re.spec, "block_size": b_kv,
            "max_num_seqs": sched.max_num_seqs,
            "speculation": spec_role.as_ref().map(|s| json!({
                "method": s.method, "nextn": s.nextn, "acceptance": s.to_il().ok().map(|(c, _)| {
                    (0..c.gamma as usize).map(|d| c.acceptance.a_d(d)).collect::<Vec<_>>()
                }),
                "draft_checkpoint": s.draft_checkpoint, "drafter_kv": s.drafter_kv,
            })),
        }));
        let mut cluster = ClusterSpec {
            hardware,
            parallel: ParallelConfig {
                tp: rc.tp,
                ep: rc.ep,
                dp_attention: rc.dp_attention,
            },
            num_workers: rc.replicas,
            memory: Default::default(),
            step_cost: Default::default(),
            pricer: pricers.get(&role).cloned(),
        };
        // The instance NIC (arch §8.6) in IL's memory graph: one per node = instance.
        let (nic, nic_burst) = nic_of(ty, cfg, eff, &handoff)?;
        cluster
            .hardware
            .memory
            .get_or_insert_with(Default::default)
            .nic = Some(nic.clone());
        cluster.validate()?;
        // Weight load: ONE fetch per instance (one replica's resident weights, shared by every
        // replica on it), capped per flow by the per-client source rate and the single-flow
        // limit × parallel streams, then deserialization.
        let bytes = cluster.resident_weight_bytes(&model);
        let streams = cfg.network.parallel_streams.resolve(bytes);
        let (per_client_gbps, per_client_from) =
            wsrc.per_client_gbps.resolve(ty.weight_source_gbps);
        let per_client = gbps_to_bytes(per_client_gbps) * eff;
        let mut cap = per_client;
        if let Some(sf) = ty.single_flow_gbps.ip {
            cap = cap.min(gbps_to_bytes(sf * f64::from(streams)) * eff);
        }
        let deser_rate = gbps_to_bytes(cfg.network.deser_gbps);
        let deser_s = match cfg.network.loader.as_str() {
            // Download and host→GPU copy overlap: the load runs at min(network, deser).
            "streaming" => {
                cap = cap.min(deser_rate);
                0.0
            }
            "download_then_deser" => bytes as f64 / deser_rate,
            l => {
                return Err(format!(
                    "network.loader {l:?}: \"streaming\" or \"download_then_deser\""
                ))
            }
        };
        // An idle network at launch: the per-flow cap, the shared store, the NIC total (burst
        // rate if burstable) and its IP sub-cap.
        let nic_at_launch = nic_burst.as_ref().map_or(nic.bandwidth, |b| b.burst_bytes_per_s);
        let ip_cap = nic.protocols.get("ip").copied().unwrap_or(f64::INFINITY);
        let idle_rate = cap.min(aggregate).min(nic_at_launch).min(ip_cap);
        weight_load.push(json!({
            "role": role.to_string(), "bytes": bytes, "loader": cfg.network.loader,
            "parallel_streams": streams, "flow_cap_bytes_per_s": cap,
            "per_client_bytes_per_s": per_client, "per_client_from": per_client_from,
            // null = no shared store edge ("inf").
            "aggregate_bytes_per_s": aggregate.is_finite().then_some(aggregate),
            "nic_bytes_per_s": nic.bandwidth,
            "nic_protocols_bytes_per_s": nic.protocols,
            "nic_burst": nic_burst.as_ref().map(|b| json!({ "burst_bytes_per_s": b.burst_bytes_per_s,
                "baseline_bytes_per_s": b.baseline_bytes_per_s, "burst_s": b.burst_s })),
            "deser_s": deser_s,
            // Launch-to-loaded on an otherwise idle network (fetch + deserialization).
            "idle_load_s": bytes as f64 / idle_rate + deser_s,
        }));
        roles.push(RoleSpec {
            role,
            il_pool: k,
            instance_type: ty.name.clone(),
            replicas_per_instance: p.rpi,
            load: WeightLoad::Flow {
                bytes,
                cap_bytes_per_s: Some(cap),
                deser_s,
            },
            nic_burst,
        });
        clusters.push(cluster);
        scheds.push(sched);
    }
    let fleet = fleet_of(cfg, &plans)?;
    let b_kv = scheds[0].block_size;
    if scheds.iter().any(|s| s.block_size != b_kv) {
        return Err(format!(
            "P/D roles need one KV block size (got {:?})",
            scheds.iter().map(|s| s.block_size).collect::<Vec<_>>()
        ));
    }
    // ---- engine
    let entry_router = cfg
        .engine
        .router
        .clone()
        .unwrap_or(RouterConfig::KvAware { load_weight: 1.0 });
    let (topology, router) = if clusters.len() == 1 {
        let c = clusters.pop().unwrap();
        let s = scheds.pop().unwrap();
        (
            Topology::aggregated(c, model.clone(), s)?.with_router(&entry_router),
            json!({ "entry": format!("{entry_router:?}") }),
        )
    } else {
        let decode = clusters.pop().unwrap();
        let prefill = clusters.pop().unwrap();
        let d_sched = scheds.pop().unwrap();
        let p_sched = scheds.pop().unwrap();
        let decode_router = cfg
            .engine
            .decode_router
            .clone()
            .unwrap_or(RouterConfig::KvAwareDecode { load_weight: 1.0 });
        let topo = DisaggTopology {
            prefill,
            decode,
            kv_link_bw: cfg.engine.kv_link_bw,
        };
        (
            Topology::from_disagg_per_pool(&topo, model.clone(), p_sched, d_sched)?
                .with_routers(&entry_router, &decode_router),
            json!({ "entry": format!("{entry_router:?}"), "decode": format!("{decode_router:?}") }),
        )
    };
    let mut engine = Engine::new(topology);
    // SPOTLAB: patch 16 (spec). Aggregated and decode roles speculate (acceptance keyed by the
    // rep seed); a prefill role's spec only selects its compiled pricer. Setup fails unless
    // every decode-capable pool's pricer verifies at nextn + 1 (1 without speculation).
    for (k, p) in plans.iter().enumerate() {
        if let (Some(s), false) = (role_spec(cfg, p.role)?, p.role == Role::Prefill) {
            let (il, lookahead) = s.to_il().map_err(|e| format!("[roles.{}.spec] {e}", p.role))?;
            engine
                .enable_speculative_on(k, il, seed, lookahead)
                .map_err(|e| format!("[roles.{}.spec] {e}", p.role))?;
        }
    }
    engine.check_speculation_setup()?;
    add_weight_source(&engine, aggregate)?;
    // SPOTLAB: patch 7.
    engine.set_flow_sharing(sharing.clone())?;
    let flow_sharing = json!({
        "sharing": sharing.mode.name(),
        "class_weights": inference_lab::kv_cache::FlowClass::ALL
            .iter().map(|c| (c.name().to_string(), json!(sharing.weights[c.idx()])))
            .collect::<serde_json::Map<_, _>>(),
        "class_priority": inference_lab::kv_cache::FlowClass::ALL
            .iter().map(|c| (c.name().to_string(), json!(sharing.priority[c.idx()])))
            .collect::<serde_json::Map<_, _>>(),
        "handoff_flow_cap": cfg.network.handoff_flow_cap,
        "flow_cap_bytes_per_s": flow_cap,
    });
    // ---- workload
    let window = Window::new(cfg.windows.t_warm_s, cfg.windows.t_end_s);
    let (workload, workload_info) = if cfg.workload.form == "session" {
        session_workload(cfg, base, &model, seed, window)?
    } else {
        request_workload(cfg, base, &model, seed, window)?
    };
    let stall_g_s = cfg
        .slo
        .iter()
        .map(|l| l.max_gap_g_s)
        .filter(|g| g.is_finite())
        .fold(f64::INFINITY, f64::min);
    let ec_ages = ec_ages(cfg, base, seed)?;
    let replace_at = cfg
        .candidate
        .replace_at
        .as_deref()
        .map(str::parse::<crate::policy::ReplaceAt>)
        .transpose()?;
    let policy_name = cfg.policy_name()?.to_string();
    let migrate = cfg.migrate_params()?;
    // IL patch 8: a migrating policy configures IL's migration mechanism.
    if crate::policy::migrates(&policy_name) {
        engine.set_migration_config(MigrationConfig {
            max_concurrent_per_source: migrate
                .max_concurrent_migrations_per_source
                .map(|n| n as usize),
            mode: migrate.migration_mode.parse::<MigrationMode>()?,
            setup_s: migrate.migration_setup_s,
            flow_cap_bytes_per_s: None,
        });
    }
    let inputs = crate::policy::PolicyInputs {
        output_survival: if crate::policy::migrates(&policy_name) {
            output_survival(cfg, base, &model, window)?
        } else {
            Default::default()
        },
    };
    let policy = crate::policy::by_name(
        &policy_name,
        &crate::policy::PolicyParams {
            standby_weights_resident: cfg.lifecycle.standby_weights_resident,
            replace_at,
            migrate,
        },
        &inputs,
    )?;
    // ---- pool universe
    let pool_universe = pool_universe_of(cfg, &plans)?;
    // ---- environment (spotlab_core::env)
    let fleet_pools = pool_counts(&warm_slots(
        &fleet,
        |r| plans.iter().find(|p| p.role == r).map(|p| p.ty.name.clone()),
        &cfg.zone,
        0.0,
    )?);
    let EnvParts {
        env,
        victim,
        availability,
        info: env_info,
    } = build_environment(cfg, base, seed, nominal_lead, &pool_universe, &fleet_pools)?;
    let params = DriverParams {
        zone: cfg.zone.clone(),
        t_warm: cfg.windows.t_warm_s,
        t_end: cfg.windows.t_end_s,
        t_sess_max: cfg.windows.t_sess_max_s,
        max_tail: cfg.windows.max_tail_s,
        t_abandon: cfg.timeouts.t_abandon_s,
        t_gap: cfg.timeouts.t_gap_s,
        stall_g_s,
        lifecycle: cfg.lifecycle.clone(),
        rep_seed: seed,
        roles,
        slos: cfg.slo.clone(),
        pool_universe: pool_universe.clone(),
        b_kv,
        trace: false,
        ec_ages,
        rec_flow_cap: flow_cap,
    };
    let info = BuildInfo {
        rep_seed: seed,
        pool_universe,
        router,
        workload: workload_info,
        weight_load,
        engines,
        policy: policy_name,
        environment: env_info,
        flow_sharing,
        warnings,
        handoff: handoff.info,
    };
    let mut driver = Driver::new(DriverInit {
        params,
        engine,
        fleet,
        provider,
        env,
        victim,
        availability,
        policy,
        workload,
    })?;
    driver.set_record_handoffs(cfg.runs.artifacts.flows == "full");
    Ok((driver, info))
}

/// Per-role AISim pricers of `[engine]` (`spec` + `systems` per role; a spec file shared by
/// roles is loaded once) and the timing-model label: `"aisim"` when every role has a spec,
/// `"roofline"` when none has. Mixing is an error.
#[cfg(feature = "aisim")]
pub fn load_pricers(cfg: &RunConfig, base: &Path) -> Result<(RolePricers, String), String> {
    let mut out = RolePricers::new();
    let mut cache: BTreeMap<(PathBuf, PathBuf), Arc<dyn StepPricer>> = BTreeMap::new();
    let roles = cfg.candidate.roles()?;
    for (role, _) in &roles {
        let re = cfg.engine.for_role(*role)?;
        match (&re.spec, &re.systems) {
            (Some(spec), Some(systems)) => {
                let key = (resolve(base, spec), resolve(base, systems));
                if !cache.contains_key(&key) {
                    let p = crate::pricer::AisimPricer::from_spec_file(&key.0, &key.1)?;
                    cache.insert(key.clone(), Arc::new(p));
                }
                out.insert(*role, cache[&key].clone());
            }
            (None, None) => {}
            _ => return Err(format!("[engine] role {role} needs both spec and systems (or neither)")),
        }
    }
    label_pricers(out, roles.len())
}

/// Without the `aisim` feature: roofline only (`[engine].spec` is an error).
#[cfg(not(feature = "aisim"))]
pub fn load_pricers(cfg: &RunConfig, _base: &Path) -> Result<(RolePricers, String), String> {
    for (role, _) in cfg.candidate.roles()? {
        if cfg.engine.for_role(role)?.spec.is_some() {
            return Err("[engine].spec needs the `aisim` feature".into());
        }
    }
    Ok((RolePricers::new(), "roofline".into()))
}

#[cfg_attr(not(feature = "aisim"), allow(dead_code))]
fn label_pricers(p: RolePricers, n_roles: usize) -> Result<(RolePricers, String), String> {
    match p.len() {
        0 => Ok((p, "roofline".into())),
        n if n == n_roles => Ok((p, "aisim".into())),
        _ => Err("[engine]: either every role has an AISim spec or none has".into()),
    }
}

/// Ids and CRN slots of the warm-start fleet, in fleet order, as [`Driver::new`] assigns them:
/// ids 0, 1, …; slot = the lowest free one of `(pool, key_ns)`. `type_of(role)` gives a role's
/// instance type; every slot gets age `age_s`.
pub fn warm_slots(
    fleet: &[FleetEntry],
    type_of: impl Fn(Role) -> Option<String>,
    zone: &str,
    age_s: f64,
) -> Result<Vec<InstanceSlot>, String> {
    let mut next: BTreeMap<(PoolKey, KeyNs), u32> = BTreeMap::new();
    let mut out = Vec::with_capacity(fleet.len());
    for (i, f) in fleet.iter().enumerate() {
        let ty = type_of(f.role).ok_or_else(|| format!("fleet role {} has no spec", f.role))?;
        let pool = PoolKey::new(&ty, zone.to_string(), f.market).map_err(|e| e.to_string())?;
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

/// `spotlab-refstats` (schema `refstats.v1`): [`spotlab_core::env::reference_stats`] over the
/// run's environment process and victim model and the candidate's warm-start fleet slots (the
/// ones `spotlab-run` builds, warm-start age = refund horizon + 1 s), keyed by the rep seed.
/// Environment-only: no engine, workload or hardware is built. `raw` is the parsed run TOML
/// (`run_config_hash` = the manifest `run_id` of the same file).
pub fn refstats(
    cfg: &RunConfig,
    raw: &toml::Value,
    base: &Path,
    horizon_s: f64,
    replace_delay_s: f64,
) -> Result<Value, String> {
    let seed = rep_seed(cfg.seed_base, cfg.rep);
    let (provider, nominal_lead) = provider_of(cfg, base)?;
    let plans = plan_roles(cfg, &provider.catalog)?;
    let fleet = fleet_of(cfg, &plans)?;
    let universe = pool_universe_of(cfg, &plans)?;
    let age = provider.billing.refund_horizon_s() + 1.0;
    let slots = warm_slots(
        &fleet,
        |r| plans.iter().find(|p| p.role == r).map(|p| p.ty.name.clone()),
        &cfg.zone,
        age,
    )?;
    let EnvParts {
        mut env,
        mut victim,
        ..
    } = build_environment(cfg, base, seed, nominal_lead, &universe, &pool_counts(&slots))?;
    let st = spotlab_core::env::reference_stats(
        env.as_mut(),
        victim.as_mut(),
        &slots,
        replace_delay_s,
        horizon_s,
        seed,
    )
    .map_err(|e| e.to_string())?;
    Ok(json!({
        "schema": "refstats.v1",
        "run_config_hash": id_of(&canonical_json(raw)),
        "horizon_s": horizon_s,
        "replace_delay_s": replace_delay_s,
        "fleet": slots.iter().map(|s| json!({
            "pool": s.pool.to_string(), "key_ns": s.key_ns.to_string(), "slot": s.slot,
        })).collect::<Vec<_>>(),
        "r_k_per_s": st.r_k.iter().map(|(k, r)| (k.to_string(), json!(r))).collect::<serde_json::Map<_, _>>(),
        "age_at_kill_s": st.age_at_kill_s,
        "compositions_by_k": st.compositions.iter().map(|(k, v)| (k.to_string(), json!(v.iter().map(|c| json!({
            "composition": c.pools.iter().map(|(p, n)| (p.to_string(), json!(n))).collect::<serde_json::Map<_, _>>(),
            "count": c.count,
        })).collect::<Vec<_>>()))).collect::<serde_json::Map<_, _>>(),
        "realized_h_per_instance_day": st.realized_h.iter().map(|(p, h)| (p.to_string(), json!(h))).collect::<serde_json::Map<_, _>>(),
    }))
}

/// The NIC of `ty` as IL's node-shared `[memory.nic]` (arch §8.6), in bytes/s scaled by the
/// transport efficiency: a total edge at the sustained rate (burstable types: the baseline), and
/// IP / RDMA sub-cap edges when the catalog gives either cap (an unknown one defaults to the
/// total). Burstable types (`burst_gbps > baseline_gbps`, `burst_s > 0`; `[network].burst_s`
/// overrides the catalog duration) also get the burst terms the driver applies at launch.
///
/// With P/D hand-offs over the NICs (`handoff.protocol`), the NIC names the hand-off protocol
/// and per-flow cap, and always has both sub-caps (an unknown one at the NIC total).
fn nic_of(
    ty: &spotlab_core::InstanceTypeSpec,
    cfg: &RunConfig,
    eff: f64,
    handoff: &HandoffNet,
) -> Result<(NicTemplate, Option<NicBurst>), String> {
    let b = |g: f64| gbps_to_bytes(g) * eff;
    let burst_s = match &cfg.network.burst_s {
        None => None,
        Some(toml::Value::String(s)) if s == "catalog" => None,
        Some(toml::Value::Float(x)) => Some(*x),
        Some(toml::Value::Integer(x)) => Some(*x as f64),
        Some(v) => return Err(format!("network.burst_s {v}: a number of seconds or \"catalog\"")),
    };
    let burst = ty.burst.as_ref().and_then(|t| {
        let d = burst_s.unwrap_or(t.burst_s);
        (t.burst_gbps > t.baseline_gbps && d > 0.0).then(|| NicBurst {
            burst_bytes_per_s: b(t.burst_gbps),
            baseline_bytes_per_s: b(t.baseline_gbps),
            burst_s: d,
        })
    });
    let total = ty
        .burst
        .as_ref()
        .map_or(ty.nic_total_gbps, |t| t.baseline_gbps.min(ty.nic_total_gbps));
    let caps = &ty.nic_protocol_cap_gbps;
    let mut protocols = BTreeMap::new();
    if caps.ip.is_some() || caps.rdma.is_some() || handoff.protocol.is_some() {
        protocols.insert("ip".to_string(), b(caps.ip.unwrap_or(ty.nic_total_gbps)));
        protocols.insert("rdma".to_string(), b(caps.rdma.unwrap_or(ty.nic_total_gbps)));
    }
    let nic = NicTemplate {
        bandwidth: b(total),
        latency: 0.0,
        protocols,
        default_protocol: None,
        handoff_protocol: handoff.protocol.clone(),
        handoff_flow_cap: handoff.protocol.as_ref().and(handoff.cap),
    };
    nic.validate()?;
    Ok((nic, burst))
}

/// Resolved `[network].handoff_protocol` of a run (see the config module docs).
#[derive(Clone, Debug)]
pub struct HandoffNet {
    /// NIC protocol of P/D hand-offs; `None` = off (IL's template-link route).
    pub protocol: Option<String>,
    /// Per-flow cap of one hand-off, bytes/s (× transport efficiency); `None` = uncapped.
    pub cap: Option<f64>,
    /// Manifest `components.handoff`.
    pub info: Value,
    pub warnings: Vec<String>,
}

/// Resolves `[network].handoff_protocol` for the candidate's roles: off for an aggregated
/// candidate or `"off"`; `"auto"` = `"rdma"` when every role's type has a catalog RDMA sub-cap
/// (EFA), else `"ip"`. The per-flow cap is min over roles of TP × the per-stream limit: IP the
/// catalog single-flow limit outside a placement group; RDMA the catalog single-flow RDMA limit,
/// else the per-GPU share of the RDMA sub-cap (or NIC total).
pub fn handoff_net(requested: &str, plans: &[RolePlan], eff: f64) -> Result<HandoffNet, String> {
    let pd = plans.iter().any(|p| p.role == Role::Prefill);
    let mut warnings = Vec::new();
    let (protocol, why) = match requested {
        "off" => (None, "off".to_string()),
        _ if !pd => (None, "aggregated candidate: no hand-offs".to_string()),
        "auto" => {
            if plans.iter().all(|p| p.ty.nic_protocol_cap_gbps.rdma.is_some()) {
                (Some("rdma"), "auto: every role's type has a catalog RDMA (EFA) sub-cap".into())
            } else {
                (Some("ip"), "auto: a role's type has no catalog RDMA sub-cap".into())
            }
        }
        "ip" | "rdma" => (Some(requested), "config".to_string()),
        x => {
            return Err(format!(
                "network.handoff_protocol {x:?}: \"auto\", \"ip\", \"rdma\" or \"off\""
            ))
        }
    };
    let mut roles = Vec::new();
    let mut cap: Option<f64> = None;
    if let Some(proto) = protocol {
        for p in plans {
            let ty = &p.ty;
            let caps = &ty.nic_protocol_cap_gbps;
            let (sub_cap, per_stream, from) = if proto == "rdma" {
                if caps.rdma.is_none() {
                    warnings.push(format!(
                        "network.handoff_protocol = \"rdma\": {} has no catalog RDMA sub-cap \
                         (assumed the NIC total)",
                        ty.name
                    ));
                }
                let sub = caps.rdma.unwrap_or(ty.nic_total_gbps);
                match ty.single_flow_gbps.rdma {
                    Some(g) => (sub, Some(g), "catalog single_flow_gbps.rdma"),
                    None => (sub, Some(sub / f64::from(ty.gpus)), "per-GPU share of the RDMA sub-cap"),
                }
            } else {
                let sub = caps.ip.unwrap_or(ty.nic_total_gbps);
                match ty.single_flow_gbps.ip {
                    Some(g) => (sub, Some(g), "catalog single_flow_gbps.ip"),
                    None => (sub, None, "none (no catalog IP single-flow limit)"),
                }
            };
            let streams = p.cfg.tp;
            let role_cap = per_stream.map(|g| gbps_to_bytes(g * f64::from(streams)) * eff);
            if let Some(c) = role_cap {
                cap = Some(cap.map_or(c, |x: f64| x.min(c)));
            }
            roles.push(json!({
                "role": p.role.to_string(), "instance_type": ty.name,
                "protocol_sub_cap_bytes_per_s": gbps_to_bytes(sub_cap) * eff,
                "per_stream_gbps": per_stream, "per_stream_from": from, "streams": streams,
                "flow_cap_bytes_per_s": role_cap,
            }));
        }
    }
    let info = json!({
        "requested": requested, "resolved": protocol, "why": why,
        "flow_cap_bytes_per_s": cap, "roles": roles,
    });
    Ok(HandoffNet {
        protocol: protocol.map(str::to_string),
        cap,
        info,
        warnings,
    })
}

/// Event-conditioned runs (`process = event_conditioned`): the injected shock and the sorted
/// stationary age-at-kill sample (`age_samples_s`, or `age_file`: a JSON list or an object with
/// `age_at_kill_s`, e.g. `reference_stats` output). `None` without a sample: victims keep their
/// warm-start age (never refund-eligible).
fn ec_ages(cfg: &RunConfig, base: &Path, seed: u64) -> Result<Option<EcAges>, String> {
    let pc = &cfg.environment.process;
    if pc.name != "event_conditioned" {
        return Ok(None);
    }
    let mut ages = pc.age_samples_s.clone();
    if let Some(f) = &pc.age_file {
        let path = resolve(base, f);
        let v: Value = serde_json::from_str(
            &std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?,
        )
        .map_err(|e| format!("{}: {e}", path.display()))?;
        let list = v.get("age_at_kill_s").unwrap_or(&v);
        let list = list
            .as_array()
            .ok_or_else(|| format!("{}: expected a list of ages or age_at_kill_s", path.display()))?;
        for x in list {
            ages.push(x.as_f64().ok_or_else(|| format!("{}: age {x} is not a number", path.display()))?);
        }
    }
    if ages.is_empty() {
        return Ok(None);
    }
    if ages.iter().any(|a| !(a.is_finite() && *a >= 0.0)) {
        return Err("event_conditioned ages must be finite and >= 0".into());
    }
    ages.sort_by(f64::total_cmp);
    let k = pc.k.ok_or("event_conditioned needs process.k")?;
    Ok(Some(EcAges {
        event_id: spotlab_core::EventId(spotlab_core::env::ec_event_id(seed, k, pc.j)),
        k,
        j: pc.j,
        sorted_ages: ages,
    }))
}

/// Warm-start fleet slots per pool (active and standby; all exposed to the victim mapping).
pub fn pool_counts(slots: &[InstanceSlot]) -> BTreeMap<PoolKey, u32> {
    let mut m = BTreeMap::new();
    for s in slots {
        *m.entry(s.pool.clone()).or_default() += 1;
    }
    m
}

/// Observed victim compositions given k from the event arm's reference statistics
/// (`process.age_file` with `compositions_by_k`, refstats.v1): `(composition, count)` in file
/// order. `None` when there is no file or it carries no compositions.
fn ec_observed_compositions(
    age_file: Option<&Path>,
    base: &Path,
    k: u32,
) -> Result<Option<Vec<(BTreeMap<PoolKey, u32>, f64)>>, String> {
    let Some(f) = age_file else { return Ok(None) };
    let path = resolve(base, f);
    let v: Value = serde_json::from_str(
        &std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?,
    )
    .map_err(|e| format!("{}: {e}", path.display()))?;
    let Some(by_k) = v.get("compositions_by_k").and_then(Value::as_object) else {
        return Ok(None);
    };
    let mut out = Vec::new();
    for c in by_k.get(&k.to_string()).and_then(Value::as_array).into_iter().flatten() {
        let comp = c
            .get("composition")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("{}: composition entry {c} malformed", path.display()))?
            .iter()
            .map(|(p, n)| {
                let n = n.as_u64().ok_or_else(|| format!("{}: count {n}", path.display()))?;
                Ok((parse_pool(p)?, n as u32))
            })
            .collect::<Result<BTreeMap<_, _>, String>>()?;
        let w = c.get("count").and_then(Value::as_f64).unwrap_or(0.0);
        out.push((comp, w));
    }
    Ok(Some(out))
}

/// The environment components of a run (arch §5.2), all from `spotlab_core::env` except the
/// test-only `scripted` process.
pub struct EnvParts {
    pub env: Box<dyn EnvironmentProcess>,
    pub victim: Box<dyn VictimModel>,
    pub availability: Box<dyn Availability>,
    /// Manifest `components.process` / `components.availability`.
    pub info: Value,
}

fn parse_pool(s: &str) -> Result<PoolKey, String> {
    s.parse::<PoolKey>().map_err(|e| format!("pool {s:?}: {e}"))
}

fn to_json<T: serde::Serialize>(v: &T) -> Result<Value, String> {
    serde_json::to_value(v).map_err(|e| e.to_string())
}

/// Builds the eviction process, victim mapping and availability model of `[environment]`
/// (see the `run.v2` docs in [`super::config`]). `universe` is the run's sorted pool universe;
/// `fleet_pools` the warm-start fleet slots per pool (event-conditioned composition checks).
pub fn build_environment(
    cfg: &RunConfig,
    base: &Path,
    seed: u64,
    nominal_lead_s: f64,
    universe: &[PoolKey],
    fleet_pools: &BTreeMap<PoolKey, u32>,
) -> Result<EnvParts, String> {
    let e = &cfg.environment;
    let pc = &e.process;
    let name = pc.name.as_str();
    // Keys of one process given to another are configuration errors, not silently ignored.
    let misplaced = |keys_given: bool, owner: &str| -> Result<(), String> {
        if keys_given && name != owner {
            return Err(format!(
                "[environment]: keys of process {owner:?} given with process {name:?}"
            ));
        }
        Ok(())
    };
    misplaced(
        e.h_per_instance_day.is_some()
            || !e.h_by_pool.is_empty()
            || e.shape.is_some()
            || e.regime_chain.is_some()
            || e.rho.is_some()
            || e.market_h_per_instance_day.is_some()
            || e.shock_severity_shared
            || pc.fit.is_some(),
        "regime_compound_k2",
    )?;
    misplaced(
        pc.file.is_some()
            || !pc.pool_map.is_empty()
            || !pc.files.is_empty()
            || pc.semantics.is_some()
            || pc.binning.is_some()
            || pc.t_offset_s != 0.0,
        "trace",
    )?;
    misplaced(
        pc.k.is_some()
            || pc.j != 0
            || pc.t0_s.is_some()
            || !pc.composition.is_empty()
            || !pc.age_samples_s.is_empty()
            || pc.age_file.is_some(),
        "event_conditioned",
    )?;
    misplaced(!pc.events.is_empty(), "scripted")?;
    if let Some(r) = &e.per_type_hazard_ratio {
        if r.get("mode").and_then(|m| m.as_str()) != Some("equal") {
            return Err(format!(
                "per_type_hazard_ratio {r}: only {{ mode = \"equal\" }}; resolve other ratios \
                 into h_by_pool"
            ));
        }
    }
    let in_universe = |p: &PoolKey, what: &str| -> Result<(), String> {
        if universe.binary_search(p).is_err() {
            return Err(format!(
                "{what} pool {p} is not in the pool universe (missing pool_map entry?)"
            ));
        }
        Ok(())
    };

    let mut fit_unavail: Option<UnavailFallback> = None;
    let (env, mut pinfo): (Box<dyn EnvironmentProcess>, Value) = match name {
        "none" => (
            Box::new(ScriptedEnvironment::new(Vec::new())),
            json!({ "name": "none" }),
        ),
        "scripted" => (
            Box::new(ScriptedEnvironment::new(pc.events.clone())),
            json!({ "name": "scripted", "n_events": pc.events.len() }),
        ),
        "trace" => {
            let mut specs: Vec<(PathBuf, BTreeMap<String, String>)> = Vec::new();
            match &pc.file {
                Some(f) => specs.push((f.clone(), pc.pool_map.clone())),
                None if !pc.pool_map.is_empty() => {
                    return Err("trace: pool_map without file (use files = [...])".into())
                }
                None => {}
            }
            specs.extend(pc.files.iter().map(|f| (f.file.clone(), f.pool_map.clone())));
            if specs.is_empty() {
                return Err("trace process needs file or files".into());
            }
            let off = pc.t_offset_s;
            if !(off >= 0.0 && off.is_finite()) {
                return Err(format!("trace: t_offset_s {off} must be finite and >= 0"));
            }
            let mut loaded = Vec::new();
            let mut files = Vec::new();
            for (f, map) in specs {
                let path = resolve(base, &f);
                let mut tf = TraceFile::load(&path)
                    .map_err(|err| format!("{}: {err}", path.display()))?;
                let conv = tf.meta.conversion.clone().unwrap_or_default();
                for (want, have, what) in [
                    (&pc.semantics, &conv.semantics, "semantics"),
                    (&pc.binning, &conv.binning, "binning"),
                ] {
                    if want.is_some() && want != have {
                        return Err(format!(
                            "{}: conversion {what} {have:?} != configured {want:?}",
                            path.display()
                        ));
                    }
                }
                let n_file = tf.events.len();
                if off > 0.0 {
                    tf.events.retain(|ev| ev.t >= off);
                    for ev in &mut tf.events {
                        ev.t -= off;
                    }
                }
                let pmap = map
                    .iter()
                    .map(|(k, v)| Ok((k.clone(), parse_pool(v)?)))
                    .collect::<Result<BTreeMap<_, _>, String>>()?;
                files.push(json!({
                    "file": f, "pool_map": map, "semantics": conv.semantics,
                    "binning": conv.binning, "m_target": conv.m_target,
                    "duration_s": tf.meta.duration_s, "events_in_file": n_file,
                    "events_replayed": tf.events.len(),
                    "meta_realized_hazard_per_instance_day": tf.meta.realized_hazard_per_instance_day,
                }));
                loaded.push((tf, pmap));
            }
            let tr = TraceReplay::new(loaded).map_err(|err| err.to_string())?;
            for p in tr.pools() {
                in_universe(p, "trace")?;
            }
            (
                Box::new(tr),
                json!({ "name": "trace", "t_offset_s": off, "files": files }),
            )
        }
        "regime_compound_k2" => {
            let fp = pc
                .fit
                .as_ref()
                .ok_or("regime_compound_k2 needs process.fit (an env.fit.v2 file)")?;
            let path = resolve(base, fp);
            let fit = FitV2::load(&path).map_err(|err| format!("{}: {err}", path.display()))?;
            if fit.model != "regime_compound_k2" {
                return Err(format!("{}: model {:?}", path.display(), fit.model));
            }
            let mut spec = RegimeCompoundSpec::from_fit(
                &fit,
                universe.to_vec(),
                &e.shape.clone().unwrap_or_default(),
                e.h_per_instance_day,
            )
            .map_err(|err| err.to_string())?;
            for (k, v) in &e.h_by_pool {
                let p = parse_pool(k)?;
                in_universe(&p, "h_by_pool")?;
                spec.h_by_pool.insert(p, *v);
            }
            if let Some(m) = e.regime_chain {
                spec.regime_chain = m;
            }
            spec.rho = match &e.rho {
                None => Rho::default(),
                Some(toml::Value::Float(x)) => Rho::Value(*x),
                Some(toml::Value::Integer(x)) => Rho::Value(*x as f64),
                Some(toml::Value::String(s)) if s == "max" => Rho::Max,
                Some(toml::Value::Table(t)) => Rho::PerPool(
                    t.iter()
                        .map(|(k, v)| {
                            let x = v
                                .as_float()
                                .or_else(|| v.as_integer().map(|i| i as f64))
                                .ok_or_else(|| format!("rho.{k}: not a number"))?;
                            Ok((parse_pool(k)?, x))
                        })
                        .collect::<Result<_, String>>()?,
                ),
                Some(v) => return Err(format!("rho {v}: number, \"max\" or a pool table")),
            };
            spec.market_h_per_instance_day = e.market_h_per_instance_day;
            spec.shock_severity_shared = e.shock_severity_shared;
            let rc = RegimeCompound::new(spec.clone(), seed).map_err(|err| err.to_string())?;
            fit_unavail = Some(
                UnavailFallback::from_fit(fit.params.unavailable.as_ref())
                    .map_err(|err| err.to_string())?,
            );
            let info = json!({
                "name": "regime_compound_k2", "fit": fp, "fitted_on": fit.fitted_on,
                "h_estimate_per_instance_day_fit": fit.h_estimate_per_instance_day,
                "spec": to_json(&spec)?,
                "market_h_per_instance_day": rc.market_hazard_per_instance_day(),
            });
            (Box::new(rc), info)
        }
        "event_conditioned" => {
            let k = pc.k.ok_or("event_conditioned needs process.k")?;
            // Victim composition given k (arch §6.4; review finding 2): explicit, else drawn
            // (keyed `ec_victims`, CRN per (k, j)) from the reference statistics' observed
            // cluster compositions, else, with a single exposed spot pool, all k there.
            let (comp, comp_from): (BTreeMap<PoolKey, u32>, &str) = if !pc.composition.is_empty() {
                let c = pc
                    .composition
                    .iter()
                    .map(|(p, n)| Ok((parse_pool(p)?, *n)))
                    .collect::<Result<_, String>>()?;
                (c, "config")
            } else if let Some(opts) = ec_observed_compositions(pc.age_file.as_deref(), base, k)? {
                let c = spotlab_core::env::ec_pick_composition(seed, k, pc.j, &opts).ok_or_else(|| {
                    format!(
                        "event_conditioned k = {k}: the reference statistics observed no shock \
                         cluster with k victims"
                    )
                })?;
                (c.clone(), "refstats")
            } else {
                let spot: Vec<&PoolKey> = fleet_pools
                    .keys()
                    .filter(|p| p.market == Market::Spot)
                    .collect();
                match spot.as_slice() {
                    [p] => ([((*p).clone(), k)].into_iter().collect(), "single_spot_pool"),
                    _ => {
                        return Err(format!(
                            "event_conditioned k = {k}: the fleet has {} spot pools; give \
                             process.composition or an age_file with compositions_by_k \
                             (spotlab-refstats)",
                            spot.len()
                        ))
                    }
                }
            };
            for (p, n) in &comp {
                in_universe(p, "event_conditioned composition")?;
                if p.market != Market::Spot {
                    return Err(format!(
                        "event_conditioned composition: pool {p} is not a spot pool"
                    ));
                }
                let have = fleet_pools.get(p).copied().unwrap_or(0);
                if *n > have {
                    return Err(format!(
                        "event_conditioned composition: pool {p} has {have} exposed spot \
                         instances, fewer than its {n} victims (k = {k})"
                    ));
                }
            }
            let t0 = pc.t0_s.unwrap_or_else(|| {
                ec_t0(seed, k, pc.j, cfg.windows.t_warm_s, cfg.windows.t_end_s)
            });
            let ec = EventConditioned::new(seed, k, pc.j, t0, &comp).map_err(|err| err.to_string())?;
            let info = json!({
                "name": "event_conditioned", "k": k, "j": pc.j, "t0_s": t0,
                "event_id": spotlab_core::env::ec_event_id(seed, k, pc.j),
                "composition": comp.iter().map(|(p, n)| (p.to_string(), json!(n))).collect::<serde_json::Map<_, _>>(),
                "composition_from": comp_from,
            });
            (Box::new(ec), info)
        }
        other => return Err(format!("environment process {other:?} not supported")),
    };
    let declared: serde_json::Map<String, Value> = universe
        .iter()
        .map(|p| {
            (
                p.to_string(),
                json!(env.declared_hazard_per_instance_day(p)),
            )
        })
        .collect();
    pinfo["declared_hazard_per_instance_day"] = Value::Object(declared);

    let victim: Box<dyn VictimModel> = match e.victim.as_str() {
        "fraction" => Box::new(FractionVictim),
        "count" => Box::new(CountVictim),
        v => return Err(format!("victim model {v:?}: expected \"fraction\" or \"count\"")),
    };
    let (availability, ainfo): (Box<dyn Availability>, Value) = match e.availability.as_str() {
        "always" => {
            if e.unavailable.is_some() || e.launch.is_some() || e.availability_window_start.is_some() {
                return Err(
                    "availability \"always\" takes no unavailable / launch / availability_window_start keys"
                        .into(),
                );
            }
            (Box::new(AlwaysAvailable), json!({ "name": "always" }))
        }
        "windowed" => {
            let fallback = match &e.unavailable {
                None => UnavailFallback::None,
                Some(u) => match (u.from_fit, &u.samples_s) {
                    (true, None) => fit_unavail.clone().ok_or(
                        "unavailable.from_fit needs a regime_compound_k2 process (its fit)",
                    )?,
                    (false, Some(s)) => UnavailFallback::Empirical(s.clone()),
                    (false, None) => UnavailFallback::None,
                    (true, Some(_)) => {
                        return Err("unavailable: from_fit and samples_s are exclusive".into())
                    }
                },
            };
            let (spot, on_demand, respect_cap) = match &e.launch {
                Some(l) => (l.spot, l.on_demand, l.respect_cap),
                None => Default::default(),
            };
            let window_start = e
                .availability_window_start
                .as_deref()
                .map(str::parse::<WindowStart>)
                .transpose()?
                .unwrap_or_default();
            let spec = WindowedSpec {
                nominal_lead_s,
                window_start,
                fallback,
                spot,
                on_demand,
                respect_cap: e.launch.is_none() || respect_cap,
            };
            let w = Windowed::new(spec.clone(), seed).map_err(|err| err.to_string())?;
            (
                Box::new(w),
                json!({ "name": "windowed", "window_start": to_json(&window_start)?, "spec": to_json(&spec)? }),
            )
        }
        a => return Err(format!("availability model {a:?}: expected \"windowed\" or \"always\"")),
    };
    Ok(EnvParts {
        env,
        victim,
        availability,
        info: json!({ "process": pinfo, "availability": ainfo }),
    })
}

fn check_context(max_context: u64, model: &ModelSpec) -> Result<(), String> {
    if max_context != u64::from(model.max_seq_len) {
        return Err(format!(
            "workload max_context {max_context} != model max context {} (schemas §1.1)",
            model.max_seq_len
        ));
    }
    Ok(())
}

/// Open-loop request-form source (`replay` / `splice`).
fn request_workload(
    cfg: &RunConfig,
    base: &Path,
    model: &ModelSpec,
    seed: u64,
    window: Window,
) -> Result<(Workload, Value), String> {
    let file = RequestFile::open(&resolve(base, &cfg.workload.file)).map_err(|e| e.to_string())?;
    check_context(file.meta().max_context, model)?;
    let c = &cfg.workload.composition;
    let comp = match c.op.as_str() {
        "replay" => RequestComposition::Replay,
        "splice" => RequestComposition::Splice {
            copies: c.copies.ok_or("splice needs copies")?,
            random_offset: c.random_offset.unwrap_or(true),
            ns_mode: c
                .ns_mode
                .as_deref()
                .unwrap_or("per_copy")
                .parse::<NsMode>()
                .map_err(|e| e.to_string())?,
        },
        op => return Err(format!("composition op {op:?} not supported for the request form")),
    };
    let source = RequestSource::new(&file, &comp, seed, window).map_err(|e| e.to_string())?;
    let info = json!({ "file": cfg.workload.file, "form": "request",
        "source": file.meta().source, "composition": c.op, "offsets_s": source.offsets() });
    Ok((Workload::Open(Box::new(source)), info))
}

/// IL patch 8: the workload-level output-length survival a migration policy reads (§4): the
/// empirical distribution of output lengths of one draw of the request-form source at
/// `[policy] survival_seed_base` (default `seed_base`; the planner points it at the selection
/// split's seeds), never the run's own requests' hidden lengths. Empty for the session form
/// (the policy then takes requests to continue).
fn output_survival(
    cfg: &RunConfig,
    base: &Path,
    model: &ModelSpec,
    window: Window,
) -> Result<crate::policy::OutputSurvival, String> {
    if cfg.workload.form == "session" {
        return Ok(Default::default());
    }
    let seed_base = cfg.policy.survival_seed_base.unwrap_or(cfg.seed_base);
    let seed = key_hash(seed_base, &[KeyPart::S("survival_fit"), KeyPart::U(0)]);
    let Workload::Open(mut src) = request_workload(cfg, base, model, seed, window)?.0 else {
        unreachable!("request form")
    };
    let mut lengths = Vec::new();
    while let Some(r) = src.next() {
        lengths.push(r.output_tokens);
    }
    Ok(crate::policy::OutputSurvival::from_lengths(lengths))
}

/// Closed-loop session-form source (`sessions` with a numeric rate, or test-only `replay`).
fn session_workload(
    cfg: &RunConfig,
    base: &Path,
    model: &ModelSpec,
    seed: u64,
    window: Window,
) -> Result<(Workload, Value), String> {
    let file = Arc::new(
        SessionFile::open(&resolve(base, &cfg.workload.file)).map_err(|e| e.to_string())?,
    );
    check_context(file.meta().max_context, model)?;
    let c = &cfg.workload.composition;
    let (comp, rate) = match c.op.as_str() {
        "replay" => (SessionComposition::Replay, None),
        "sessions" => {
            let rate = match &c.rate {
                Some(toml::Value::Float(r)) => *r,
                Some(toml::Value::Integer(r)) => *r as f64,
                _ => {
                    return Err("sessions composition needs a numeric rate (the planner resolves \
                                \"calibrate\")"
                        .into())
                }
            };
            (
                SessionComposition::Sessions {
                    rate_per_s: rate,
                    horizon_s: c.horizon_s,
                },
                Some(rate),
            )
        }
        op => return Err(format!("composition op {op:?} not supported for the session form")),
    };
    let source = SessionFormSource::new(file.clone(), comp, seed, window).map_err(|e| e.to_string())?;
    let info = json!({ "file": cfg.workload.file, "form": "session",
        "source": file.meta().source, "composition": c.op, "rate_per_s": rate });
    Ok((Workload::Sessions(Box::new(source)), info))
}

/// `manifest.json` (schemas §6.2).
pub fn manifest(
    cfg: &RunConfig,
    raw: &toml::Value,
    info: &BuildInfo,
    commits: Value,
    consumed: (u64, u64),
    status: &str,
    pair: Option<&Value>,
) -> Value {
    let section = |k: &str| raw.get(k).cloned().unwrap_or(toml::Value::Table(Default::default()));
    let run_id = id_of(&canonical_json(raw));
    // IL patch 8: a [policy] table's parameters are part of the candidate (ids of runs without
    // one are unchanged).
    let candidate_id = match raw.get("policy") {
        None => id_of(&canonical_json(&section("candidate"))),
        Some(p) => {
            let mut t = toml::map::Map::new();
            t.insert("candidate".into(), section("candidate"));
            t.insert("policy".into(), p.clone());
            id_of(&canonical_json(&toml::Value::Table(t)))
        }
    };
    let mut env = toml::map::Map::new();
    for k in ["environment", "lifecycle", "network", "provider"] {
        env.insert(k.into(), section(k));
    }
    let env_id = id_of(&canonical_json(&toml::Value::Table(env)));
    let components = json!({
        "workload": info.workload,
        "process": info.environment["process"],
        "victim": cfg.environment.victim,
        "availability": info.environment["availability"],
        "provider": { "file": cfg.provider, "discount": cfg.environment.discount,
                      "notice_override": cfg.environment.notice.as_ref().map(|n| json!({"lead_s": n.lead_s, "p_zero": n.p_zero})) },
        "policy": info.policy,
        "replace_at": cfg.candidate.replace_at,
        "weight_load": info.weight_load,
        "engine": info.engines,
        "flow_sharing": info.flow_sharing,
        "handoff": info.handoff,
    });
    let mut m = json!({
        "schema": "run.v2", "run_id": run_id, "experiment": cfg.experiment,
        "candidate_id": candidate_id, "env_id": env_id, "mode": cfg.mode, "rep": cfg.rep,
        "split": cfg.split, "commits": commits, "il_patches": IL_PATCHES,
        "timing_keys": [], "router": info.router, "components": components,
        "pool_universe": info.pool_universe.iter().map(|p| p.to_string()).collect::<Vec<_>>(),
        "seeds": { "run": info.rep_seed, "seed_base": cfg.seed_base },
        "consumed": { "pool_events": consumed.0, "releases": consumed.1 },
        "status": status,
        "warnings": info.warnings,
    });
    if let Some(p) = pair {
        m["pair"] = p.clone();
    }
    m
}

/// The manifest `pair` block of an event-conditioned run (schemas §6.2), or `None` for other
/// modes. Values come from `[pair]` where given, else from the run: the arm is `event` iff the
/// process is `event_conditioned`; `k`, `t0_index` (= j) and `t0_s` from the injected shock;
/// `cost_window` = the run's costed window `[t_warm, t_end)` (the planner sets it to
/// `[t₀ − H_refund, t₀ + h_rec]`); `victim_ages_s` = the ages drawn for the shock's victims.
pub fn pair_block(cfg: &RunConfig, info: &BuildInfo, victim_ages: &[f64]) -> Result<Option<Value>, String> {
    if cfg.mode != "event_conditioned" {
        if cfg.pair.is_some() {
            return Err(format!("[pair] given in mode {:?}", cfg.mode));
        }
        return Ok(None);
    }
    let p = cfg.pair.clone().unwrap_or_default();
    let pc = &cfg.environment.process;
    let is_event = pc.name == "event_conditioned";
    let arm = p.arm.clone().unwrap_or_else(|| if is_event { "event" } else { "base" }.into());
    match (arm.as_str(), is_event) {
        ("event", true) | ("base", false) => {}
        ("event", false) => return Err("[pair].arm = \"event\" needs process event_conditioned".into()),
        ("base", true) => return Err("[pair].arm = \"base\" with an injected event".into()),
        (a, _) => return Err(format!("[pair].arm {a:?}: expected \"base\" or \"event\"")),
    }
    let proc_t0 = info.environment["process"]["t0_s"].as_f64();
    if is_event {
        let clash = |what: &str, a: Option<f64>, b: Option<f64>| match (a, b) {
            (Some(x), Some(y)) if x.total_cmp(&y) != std::cmp::Ordering::Equal => {
                Err(format!("[pair].{what} {x} != process {what} {y}"))
            }
            _ => Ok(()),
        };
        clash("k", p.k.map(f64::from), pc.k.map(f64::from))?;
        clash("t0_index", p.t0_index.map(f64::from), Some(f64::from(pc.j)))?;
        clash("t0_s", p.t0_s, proc_t0)?;
    }
    let k = p.k.or(if is_event { pc.k } else { None });
    let t0_index = p.t0_index.or(if is_event { Some(pc.j) } else { None });
    let t0 = p.t0_s.or(if is_event { proc_t0 } else { None });
    let h_rec = p.h_rec_s.or(t0.map(|t| cfg.windows.t_end_s - t));
    Ok(Some(json!({
        "pair_id": p.pair_id, "arm": arm, "k": k, "t0_s": t0, "t0_index": t0_index,
        "victim_ages_s": victim_ages, "cost_window": [cfg.windows.t_warm_s, cfg.windows.t_end_s],
        "h_rec_s": h_rec, "recovery_end_s": t0.zip(h_rec).map(|(t, h)| t + h),
    })))
}

/// `summary.json` `event` object of an event-conditioned run: this arm's data for the planner's
/// paired ΔC / Δmetrics (arch §6.4) — the pair block, the injected shock's victims, and the
/// arm's additive components over the cost window (= the run's costed window).
pub fn event_summary(pair: &Value, summary: &Value, victims: &[(spotlab_core::InstanceId, f64)]) -> Value {
    let n_slo: serde_json::Map<String, Value> = summary["slo"]
        .as_object()
        .map(|m| m.iter().map(|(k, v)| (k.clone(), v["n_slo"].clone())).collect())
        .unwrap_or_default();
    json!({
        "pair_id": pair["pair_id"], "arm": pair["arm"], "k": pair["k"], "t0_s": pair["t0_s"],
        "t0_index": pair["t0_index"], "cost_window": pair["cost_window"],
        "recovery_end_s": pair["recovery_end_s"],
        "victims": victims.iter().map(|(i, a)| json!({ "instance": i.0, "age_s": a })).collect::<Vec<_>>(),
        "cost": summary["bill"]["total"], "bill": summary["bill"],
        "n_counted": summary["n_counted"], "n_slo": n_slo,
        "completed_units": summary["completed_units"], "delivered_tokens": summary["delivered_tokens"],
        "completed_tokens": summary["completed_tokens"],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(window_layers: &str) -> ModelSpec {
        let m: ModelSpec = toml::from_str(&format!(
            r#"
name = "kv-test"
hidden_dim = 4096
max_seq_len = 131072
attention_precision = "bf16"
[[weights]]
precision = "bf16"
active_params = 8000000000
resident_params = 8000000000
[[layers]]
kind = "attention"
count = 8
heads = 32
head_dim = 128
kv_heads = 8
kv_precision = "bf16"
{window_layers}
"#
        ))
        .unwrap();
        m.validate().unwrap();
        m
    }

    fn aws() -> ProviderModel {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../providers/aws.toml");
        ProviderSpec::load(p).unwrap().build(0.6).unwrap()
    }

    /// `hardware = "auto"`: every catalog shape gets IL hardware with its GPU count, HBM, fabric
    /// kind and NIC share; g6e (L40S) and g7e (RTX PRO 6000) in all their shapes.
    #[test]
    fn auto_hardware_from_the_provider_catalog() {
        let pm = aws();
        let base = Path::new(env!("CARGO_MANIFEST_DIR"));
        for ty in pm.catalog.iter() {
            let hw = resolve_hardware("auto", ty, base, 1.0)
                .unwrap_or_else(|e| panic!("{}: {e}", ty.name));
            assert_eq!(hw.gpus_per_node(), ty.gpus, "{}", ty.name);
            let f = hw.fabric.unwrap();
            assert_eq!(f.gpus_per_node, ty.gpus);
            assert_eq!(
                hw.memory_capacity,
                (ty.hbm_gib_per_gpu * 1_073_741_824.0) as u64,
                "{}",
                ty.name
            );
            let mem = hw.memory.as_ref().unwrap();
            assert!(mem.gpu_reaches("network"), "{}", ty.name);
            match ty.intra_node {
                IntraNode::Nvlink => assert!(f.scale_up.bandwidth >= 4e11, "{}", ty.name),
                IntraNode::Pcie => {
                    assert!(!f.scale_up.in_network_reduction);
                    assert!(f.scale_up.bandwidth <= 6.4e10, "{}", ty.name);
                }
            }
        }
        let g = |n: &str| pm.catalog.instance_type(n).unwrap().clone();
        let l40s = resolve_hardware("auto", &g("g6e.12xlarge"), base, 1.0).unwrap();
        assert!(l40s.name.starts_with("L40S"), "{}", l40s.name);
        assert_eq!(l40s.flops_bf16, Some(3.6205e14));
        let f = l40s.fabric.unwrap();
        assert_eq!(f.scale_up.bandwidth, 3.2e10);
        // 100 Gbps NIC over 4 GPUs = 3.125 GB/s each.
        assert!((f.scale_out.unwrap().bandwidth - 3.125e9).abs() < 1.0);
        // g6e.xlarge is burstable: the per-GPU share is of the 2.5 Gbps baseline.
        let x = resolve_hardware("auto", &g("g6e.xlarge"), base, 0.5).unwrap();
        assert!((x.fabric.unwrap().scale_out.unwrap().bandwidth - 2.5e9 / 8.0 * 0.5).abs() < 1.0);
        let rtx = resolve_hardware("auto", &g("g7e.12xlarge"), base, 1.0).unwrap();
        assert!(rtx.name.starts_with("RTX PRO 6000"));
        assert_eq!(rtx.gpus_per_node(), 2);
        let h100 = resolve_hardware("auto", &g("p5.48xlarge"), base, 1.0).unwrap();
        assert!(h100.fabric.unwrap().scale_up.in_network_reduction);
        assert_eq!(il_gpu_name("h200_sxm"), "h200");
        assert_eq!(il_gpu_name("rtx_pro_6000_server"), "rtx-pro-6000");
        assert_eq!(il_gpu_name("l40s"), "l40s");
        // Explicit names still work and are checked against the instance's GPUs.
        assert!(resolve_hardware("h100", &g("p5.48xlarge"), base, 1.0).is_ok());
        let e = resolve_hardware("h100", &g("g6e.12xlarge"), base, 1.0).unwrap_err();
        assert!(e.contains("GPUs per node"), "{e}");
        assert!(resolve_hardware("l40s", &g("g6e.12xlarge"), base, 1.0).is_ok());
        // A path to an IL hardware TOML.
        let path = base.join("../catalog/hardware/h200.toml");
        let hw = resolve_hardware(path.to_str().unwrap(), &g("p5en.48xlarge"), base, 1.0).unwrap();
        assert_eq!(hw.name, "H200");
        assert!(resolve_hardware("nope.toml", &g("p5en.48xlarge"), base, 1.0).is_err());
        // An NVLink type on a PCIe-only GPU is inconsistent.
        let mut bad = g("g6e.12xlarge");
        bad.intra_node = IntraNode::Nvlink;
        assert!(auto_hardware(&bad, 1.0).is_err());
    }

    /// Capacity counts blocks of content KV only: sliding-window layers hold per-request window
    /// state that must not be charged to every block (the 4.1x oversizing bug).
    #[test]
    fn kv_capacity_uses_block_bytes_not_storage_bytes() {
        // Full-context only: both definitions agree (Llama-style GQA).
        let full = model("");
        let per_token = 2 * 8 * 8 * 128 * 2; // K+V · layers · kv_heads · head_dim · bf16
        assert_eq!(full.kv_block_bytes(64), 64 * per_token);
        assert_eq!(kv_capacity_bytes(&full, 1000, 64), 1000 * 64 * per_token);
        assert_eq!(full.kv_storage_bytes(64), full.kv_block_bytes(64));
        // Plus 24 sliding-window layers (window 1024): a 64-token block still holds only the 8
        // full layers' content; storage at 64 tokens would also count 24 window layers (4x).
        let swa = model(
            "[[layers]]\nkind = \"attention\"\ncount = 24\nheads = 32\nhead_dim = 128\n\
             kv_heads = 8\nwindow = 1024\nkv_precision = \"bf16\"",
        );
        assert_eq!(kv_capacity_bytes(&swa, 1000, 64), 1000 * 64 * per_token);
        assert_eq!(swa.kv_storage_bytes(64), 4 * swa.kv_block_bytes(64));
    }
}
