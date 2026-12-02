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

use spotlab_core::env::{
    ec_t0, AlwaysAvailable, CountVictim, EventConditioned, FitV2, FractionVictim,
    RegimeCompound, RegimeCompoundSpec, Rho, TraceFile, TraceReplay, UnavailFallback, Windowed,
    WindowedSpec,
};

use super::config::{resolve, RunConfig};
use super::doubles::ScriptedEnvironment;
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
        pc.k.is_some() || pc.j != 0 || pc.t0_s.is_some() || !pc.composition.is_empty(),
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
