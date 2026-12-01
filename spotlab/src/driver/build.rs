//! Builds a [`Driver`] from a `run.v2` config, and the run's `manifest.json`.
//!
//! Packing (arch §10.1): each instance of a role hosts `GPUs / TP` replicas (or the validation
//! override `replicas_per_instance`); instances = replicas ÷ replicas-per-instance (an integer);
//! spot instances = round(spot_fraction × instances), the first ones by id; standby instances
//! come on top. IL's hardware `gpus_per_node` must equal the instance's GPUs, so IL nodes are
//! instances.

use std::path::Path;
use std::sync::Arc;

use inference_lab::compute::StepPricer;
use inference_lab::config::{
    ClusterSpec, DisaggTopology, ModelSpec, ParallelConfig, RouterConfig,
};
use inference_lab::simulation::{Engine, Topology};
use serde_json::{json, Value};
use spotlab_core::workload::sources::{
    NsMode, RequestComposition, RequestFile, RequestSource, SessionComposition, SessionFile,
    SessionFormSource, Window,
};
use spotlab_core::{
    key_hash, Availability, DeadlineAction, EnvironmentProcess, KeyPart, LeadMixture, Market,
    PoolKey, ProviderSpec, Role, VictimModel,
};

use super::config::{resolve, RunConfig};
use super::doubles::{AlwaysAvailable, KeyedVictim, ScriptedEnvironment, WindowedAvailability};
use super::{Driver, DriverInit, DriverParams, FleetEntry, RoleSpec, Workload};
use crate::workload::blocks;

/// IL patches compiled into this build (arch §11.2).
pub const IL_PATCHES: &[u32] = &[1, 2, 3, 5, 6];

/// What the manifest needs besides the config.
#[derive(Clone, Debug)]
pub struct BuildInfo {
    pub rep_seed: u64,
    pub pool_universe: Vec<PoolKey>,
    pub router: Value,
    pub workload: Value,
    pub load_s: Vec<(Role, f64)>,
    pub policy: String,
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
    sched.kv_cache_capacity = cfg.engine.kv_blocks * model.kv_storage_bytes(b_kv);
    // ---- roles, packing, fleet
    let roles_cfg = cfg.candidate.roles()?;
    let mut clusters = Vec::new();
    let mut roles = Vec::new();
    let mut fleet = Vec::new();
    let mut load_s = Vec::new();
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
        cluster.validate()?;
        // Weight load (until IL patch 4: a fixed duration).
        let bytes = f64::from(rpi) * cluster.resident_weight_bytes(&model) as f64;
        let mut gbps = cfg.network.weight_source_gbps;
        if let Some(sf) = ty.single_flow_gbps.ip {
            gbps = gbps.min(sf * f64::from(cfg.network.parallel_streams.max(1)));
        }
        gbps = gbps.min(ty.nic_protocol_cap_gbps.ip.unwrap_or(ty.nic_total_gbps));
        gbps *= cfg.network.transport_efficiency;
        let l = bytes * 8.0 / (gbps * 1e9) + bytes * 8.0 / (cfg.network.deser_gbps * 1e9);
        load_s.push((*role, l));
        roles.push(RoleSpec {
            role: *role,
            il_pool: k,
            instance_type: ty.name.clone(),
            replicas_per_instance: rpi,
            load_s: l,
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
    // ---- workload
    let window = Window::new(cfg.windows.t_warm_s, cfg.windows.t_end_s);
    let (workload, workload_info) = if cfg.workload.form == "session" {
        session_workload(cfg, base, &model, seed, window)?
    } else {
        request_workload(cfg, base, &model, seed, window)?
    };
    // ---- environment (INTEGRATION TODO: spotlab_core::env processes / victims / availability)
    let env: Box<dyn EnvironmentProcess> = match cfg.environment.process.name.as_str() {
        "none" => Box::new(ScriptedEnvironment::new(Vec::new())),
        "scripted" => Box::new(ScriptedEnvironment::new(cfg.environment.process.events.clone())),
        other => {
            return Err(format!(
                "environment process {other:?}: not wired yet (spotlab_core::env)"
            ))
        }
    };
    let victim: Box<dyn VictimModel> = match cfg.environment.victim.as_str() {
        "fraction" | "count" => Box::new(KeyedVictim),
        v => return Err(format!("victim model {v:?} not supported")),
    };
    let availability: Box<dyn Availability> = match cfg.environment.availability.as_str() {
        "always" => Box::new(AlwaysAvailable),
        "windowed" => Box::new(WindowedAvailability::new(nominal_lead)),
        a => return Err(format!("availability model {a:?} not supported")),
    };
    let policy = crate::policy::by_name(
        &cfg.candidate.policy,
        cfg.lifecycle.standby_weights_resident,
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
    let params = DriverParams {
        zone: cfg.zone.clone(),
        t_warm: cfg.windows.t_warm_s,
        t_end: cfg.windows.t_end_s,
        t_sess_max: cfg.windows.t_sess_max_s,
        max_tail: cfg.windows.max_tail_s,
        t_abandon: cfg.timeouts.t_abandon_s,
        t_gap: cfg.timeouts.t_gap_s,
        lifecycle: cfg.lifecycle.clone(),
        rep_seed: seed,
        roles,
        slos: cfg.slo.clone(),
        pool_universe: pool_universe.clone(),
        b_kv,
        trace: false,
    };
    let info = BuildInfo {
        rep_seed: seed,
        pool_universe,
        router,
        workload: workload_info,
        load_s,
        policy: cfg.candidate.policy.clone(),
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
        "process": cfg.environment.process.name,
        "victim": cfg.environment.victim,
        "availability": { "name": cfg.environment.availability },
        "provider": { "file": cfg.provider, "discount": cfg.environment.discount,
                      "notice_override": cfg.environment.notice.as_ref().map(|n| json!({"lead_s": n.lead_s, "p_zero": n.p_zero})) },
        "policy": info.policy,
        "weight_load_s": info.load_s.iter().map(|(r, s)| json!({"role": r.to_string(), "s": s})).collect::<Vec<_>>(),
    });
    json!({
        "schema": "run.v2", "run_id": run_id, "experiment": cfg.experiment,
        "candidate_id": candidate_id, "env_id": env_id, "mode": cfg.mode, "rep": cfg.rep,
        "split": cfg.split, "commits": commits, "il_patches": IL_PATCHES,
        "timing_keys": [], "router": info.router, "components": components,
        "pool_universe": info.pool_universe.iter().map(|p| p.to_string()).collect::<Vec<_>>(),
        "seeds": { "run": info.rep_seed, "seed_base": cfg.seed_base },
        "consumed": { "pool_events": consumed.0, "releases": consumed.1 },
        "status": status,
    })
}
