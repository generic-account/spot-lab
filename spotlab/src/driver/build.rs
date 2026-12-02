//! Builds a [`Driver`] from a `run.v2` config, and the run's `manifest.json`.
//!
//! Packing (arch §10.1): each instance of a role hosts `GPUs / TP` replicas (or the validation
//! override `replicas_per_instance`); instances = replicas ÷ replicas-per-instance (an integer);
//! spot instances = round(spot_fraction × instances), the first ones by id; standby instances
//! come on top. IL's hardware `gpus_per_node` must equal the instance's GPUs, so IL nodes are
//! instances.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use inference_lab::compute::StepPricer;
use inference_lab::config::{
    ClusterSpec, DisaggTopology, ModelSpec, NicTemplate, ParallelConfig, RouterConfig,
};
use inference_lab::simulation::{Engine, Topology};
use serde_json::{json, Value};
use spotlab_core::workload::sources::{
    NsMode, RequestComposition, RequestFile, RequestSource, SessionComposition, SessionFile,
    SessionFormSource, Window,
};
use spotlab_core::{
    key_hash, Availability, DeadlineAction, EnvironmentProcess, KeyPart, LeadMixture, Market,
    PoolKey, ProviderSpec, VictimModel,
};

use spotlab_core::env::{
    ec_t0, AlwaysAvailable, CountVictim, EventConditioned, FitV2, FractionVictim,
    RegimeCompound, RegimeCompoundSpec, Rho, TraceFile, TraceReplay, UnavailFallback, Windowed,
    WindowedSpec,
};

use super::config::{resolve, RunConfig};
use super::doubles::ScriptedEnvironment;
use super::{
    add_weight_source, Driver, DriverInit, DriverParams, EcAges, FleetEntry, NicBurst, RoleSpec,
    WeightLoad, Workload,
};
use crate::workload::blocks;

/// IL patches compiled into this build and used by the driver (arch §11.2).
pub const IL_PATCHES: &[u32] = &[1, 2, 3, 4, 5, 6, 10, 11, 12];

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
    pub policy: String,
    /// Resolved environment (process parameters, declared hazards, victim, availability).
    pub environment: Value,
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

/// Builds the driver. `base` resolves relative paths; `pricer` (AISim) is optional — without it
/// IL's roofline prices steps (bounds and tests only).
pub fn build_driver(
    cfg: &RunConfig,
    base: &Path,
    pricer: Option<Arc<dyn StepPricer>>,
) -> Result<(Driver, BuildInfo), String> {
    let seed = rep_seed(cfg.seed_base, cfg.rep);
    // ---- provider (+ experiment notice override)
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
    // ---- model and scheduler
    let model = load_model(&resolve(base, &cfg.engine.model))?;
    let mut sched = cfg.engine.scheduler.clone();
    let b_kv = blocks::hashing_block_size(sched.block_size);
    sched.block_size = b_kv;
    sched.max_model_len = Some(model.max_seq_len);
    sched.kv_cache_capacity = kv_capacity_bytes(&model, cfg.engine.kv_blocks, b_kv);
    // ---- roles, packing, fleet
    let roles_cfg = cfg.candidate.roles()?;
    let mut clusters = Vec::new();
    let mut roles = Vec::new();
    let mut fleet = Vec::new();
    let mut weight_load = Vec::new();
    let eff = cfg.network.transport_efficiency;
    if !(eff > 0.0 && eff <= 1.0) {
        return Err(format!("network.transport_efficiency {eff} must lie in (0, 1]"));
    }
    if !(cfg.network.weight_source_gbps > 0.0 && cfg.network.deser_gbps > 0.0) {
        return Err("network.weight_source_gbps and deser_gbps must be > 0".into());
    }
    for (k, (role, rc)) in roles_cfg.iter().enumerate() {
        let ty = provider
            .catalog
            .instance_type(&rc.instance_type)
            .ok_or_else(|| format!("instance type {} not in the catalog", rc.instance_type))?
            .clone();
        let mut cluster: ClusterSpec =
            toml::from_str(&format!("hardware = {:?}", cfg.engine.hardware))
                .map_err(|e| format!("hardware {:?}: {e}", cfg.engine.hardware))?;
        if cluster.hardware.gpus_per_node() != ty.gpus {
            return Err(format!(
                "IL hardware {} has {} GPUs per node, instance type {} has {}",
                cfg.engine.hardware,
                cluster.hardware.gpus_per_node(),
                ty.name,
                ty.gpus
            ));
        }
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
        cluster.parallel = ParallelConfig {
            tp: rc.tp,
            ep: rc.ep,
            dp_attention: false,
        };
        cluster.num_workers = rc.replicas;
        cluster.pricer = pricer.clone();
        // The instance NIC (arch §8.6) in IL's memory graph: one per node = instance.
        let (nic, nic_burst) = nic_of(&ty, cfg, eff)?;
        cluster
            .hardware
            .memory
            .get_or_insert_with(Default::default)
            .nic = Some(nic.clone());
        cluster.validate()?;
        // Weight load: ONE fetch per instance (one replica's resident weights, shared by every
        // replica on it), capped per flow by the single-flow limit × parallel streams, then
        // deserialization.
        let bytes = cluster.resident_weight_bytes(&model);
        let streams = cfg.network.parallel_streams.resolve(bytes);
        let mut cap = ty
            .single_flow_gbps
            .ip
            .map(|sf| gbps_to_bytes(sf * f64::from(streams)) * eff);
        let deser_rate = gbps_to_bytes(cfg.network.deser_gbps);
        let deser_s = match cfg.network.loader.as_str() {
            // Download and host→GPU copy overlap: the load runs at min(network, deser).
            "streaming" => {
                cap = Some(cap.map_or(deser_rate, |c| c.min(deser_rate)));
                0.0
            }
            "download_then_deser" => bytes as f64 / deser_rate,
            l => {
                return Err(format!(
                    "network.loader {l:?}: \"streaming\" or \"download_then_deser\""
                ))
            }
        };
        let source = gbps_to_bytes(cfg.network.weight_source_gbps) * eff;
        // An idle network at launch: the per-flow cap, the source, the NIC total (burst rate if
        // burstable) and its IP sub-cap.
        let nic_at_launch = nic_burst.as_ref().map_or(nic.bandwidth, |b| b.burst_bytes_per_s);
        let ip_cap = nic.protocols.get("ip").copied().unwrap_or(f64::INFINITY);
        let idle_rate = cap
            .unwrap_or(f64::INFINITY)
            .min(source)
            .min(nic_at_launch)
            .min(ip_cap);
        weight_load.push(json!({
            "role": role.to_string(), "bytes": bytes, "loader": cfg.network.loader,
            "parallel_streams": streams, "flow_cap_bytes_per_s": cap,
            "source_bytes_per_s": source, "nic_bytes_per_s": nic.bandwidth,
            "nic_protocols_bytes_per_s": nic.protocols,
            "nic_burst": nic_burst.as_ref().map(|b| json!({ "burst_bytes_per_s": b.burst_bytes_per_s,
                "baseline_bytes_per_s": b.baseline_bytes_per_s, "burst_s": b.burst_s })),
            "deser_s": deser_s,
            // Launch-to-loaded on an otherwise idle network (fetch + deserialization).
            "idle_load_s": bytes as f64 / idle_rate + deser_s,
        }));
        roles.push(RoleSpec {
            role: *role,
            il_pool: k,
            instance_type: ty.name.clone(),
            replicas_per_instance: rpi,
            load: WeightLoad::Flow {
                bytes,
                cap_bytes_per_s: cap,
                deser_s,
            },
            nic_burst,
        });
        for j in 0..n_inst {
            fleet.push(FleetEntry {
                role: *role,
                market: if j < n_spot { Market::Spot } else { Market::OnDemand },
                standby: false,
                weights_resident: true,
            });
        }
        let sb_market = match rc.standby_market.as_deref() {
            None | Some("spot") => Market::Spot,
            Some("on_demand") => Market::OnDemand,
            Some(m) => return Err(format!("standby_market {m:?}")),
        };
        for _ in 0..rc.standby {
            fleet.push(FleetEntry {
                role: *role,
                market: sb_market,
                standby: true,
                weights_resident: cfg.lifecycle.standby_weights_resident,
            });
        }
        clusters.push(cluster);
    }
    // ---- engine
    let entry_router = cfg
        .engine
        .router
        .clone()
        .unwrap_or(RouterConfig::KvAware { load_weight: 1.0 });
    let (topology, router) = if clusters.len() == 1 {
        let c = clusters.pop().unwrap();
        (
            Topology::aggregated(c, model.clone(), sched.clone())?.with_router(&entry_router),
            json!({ "entry": format!("{entry_router:?}") }),
        )
    } else {
        let decode = clusters.pop().unwrap();
        let prefill = clusters.pop().unwrap();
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
            Topology::from_disagg(&topo, model.clone(), sched.clone())?
                .with_routers(&entry_router, &decode_router),
            json!({ "entry": format!("{entry_router:?}"), "decode": format!("{decode_router:?}") }),
        )
    };
    let engine = Engine::new(topology);
    add_weight_source(
        &engine,
        gbps_to_bytes(cfg.network.weight_source_gbps) * eff,
    )?;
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
    let policy = crate::policy::by_name(
        &cfg.candidate.policy,
        cfg.lifecycle.standby_weights_resident,
        replace_at,
    )?;
    // ---- pool universe
    let mut pool_universe: Vec<PoolKey> = if cfg.pool_universe.is_empty() {
        let mut v = Vec::new();
        for r in &roles {
            for m in [Market::Spot, Market::OnDemand] {
                v.push(PoolKey::new(&r.instance_type, cfg.zone.clone(), m).map_err(|e| e.to_string())?);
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
    // ---- environment (spotlab_core::env)
    let first_spot = PoolKey::new(&roles[0].instance_type, cfg.zone.clone(), Market::Spot)
        .map_err(|e| e.to_string())?;
    let EnvParts {
        env,
        victim,
        availability,
        info: env_info,
    } = build_environment(cfg, base, seed, nominal_lead, &pool_universe, &first_spot)?;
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
    };
    let info = BuildInfo {
        rep_seed: seed,
        pool_universe,
        router,
        workload: workload_info,
        weight_load,
        policy: cfg.candidate.policy.clone(),
        environment: env_info,
    };
    let driver = Driver::new(DriverInit {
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
    Ok((driver, info))
}

/// The NIC of `ty` as IL's node-shared `[memory.nic]` (arch §8.6), in bytes/s scaled by the
/// transport efficiency: a total edge at the sustained rate (burstable types: the baseline), and
/// IP / RDMA sub-cap edges when the catalog gives either cap (an unknown one defaults to the
/// total). Burstable types (`burst_gbps > baseline_gbps`, `burst_s > 0`; `[network].burst_s`
/// overrides the catalog duration) also get the burst terms the driver applies at launch.
fn nic_of(
    ty: &spotlab_core::InstanceTypeSpec,
    cfg: &RunConfig,
    eff: f64,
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
    if caps.ip.is_some() || caps.rdma.is_some() {
        protocols.insert("ip".to_string(), b(caps.ip.unwrap_or(ty.nic_total_gbps)));
        protocols.insert("rdma".to_string(), b(caps.rdma.unwrap_or(ty.nic_total_gbps)));
    }
    let nic = NicTemplate {
        bandwidth: b(total),
        latency: 0.0,
        protocols,
        default_protocol: None,
        handoff_protocol: None,
    };
    nic.validate()?;
    Ok((nic, burst))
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
/// `first_spot` the spot pool of the first role (default event-conditioned composition).
pub fn build_environment(
    cfg: &RunConfig,
    base: &Path,
    seed: u64,
    nominal_lead_s: f64,
    universe: &[PoolKey],
    first_spot: &PoolKey,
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
            let comp: BTreeMap<PoolKey, u32> = if pc.composition.is_empty() {
                [(first_spot.clone(), k)].into_iter().collect()
            } else {
                pc.composition
                    .iter()
                    .map(|(p, n)| Ok((parse_pool(p)?, *n)))
                    .collect::<Result<_, String>>()?
            };
            for p in comp.keys() {
                in_universe(p, "event_conditioned composition")?;
            }
            let t0 = pc.t0_s.unwrap_or_else(|| {
                ec_t0(seed, k, pc.j, cfg.windows.t_warm_s, cfg.windows.t_end_s)
            });
            let ec = EventConditioned::new(seed, k, pc.j, t0, &comp).map_err(|err| err.to_string())?;
            let info = json!({
                "name": "event_conditioned", "k": k, "j": pc.j, "t0_s": t0,
                "event_id": spotlab_core::env::ec_event_id(seed, k, pc.j),
                "composition": comp.iter().map(|(p, n)| (p.to_string(), json!(n))).collect::<serde_json::Map<_, _>>(),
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
            if e.unavailable.is_some() || e.launch.is_some() {
                return Err("availability \"always\" takes no unavailable / launch keys".into());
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
            let spec = WindowedSpec {
                nominal_lead_s,
                fallback,
                spot,
                on_demand,
                respect_cap: e.launch.is_none() || respect_cap,
            };
            let w = Windowed::new(spec.clone(), seed).map_err(|err| err.to_string())?;
            (Box::new(w), json!({ "name": "windowed", "spec": to_json(&spec)? }))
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
    let candidate_id = id_of(&canonical_json(&section("candidate")));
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
