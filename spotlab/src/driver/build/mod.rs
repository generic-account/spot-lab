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
    ModelSpec, NicTemplate, ParallelConfig, SchedulerConfig,
};
use inference_lab::simulation::{Engine, MigrationConfig, MigrationMode, Topology};
use serde_json::{json, Value};
use spotlab_core::provider::LaunchLocation;
use spotlab_core::workload::sources::{
    NsMode, RequestComposition, RequestFile, RequestSource, SessionComposition, SessionFile,
    SessionFormSource, Window,
};
use spotlab_core::{
    key_hash, Availability, Catalog, EnvironmentProcess, InstanceSlot, InstanceTypeSpec,
    IntraNode, KeyNs, KeyPart, Market, PoolKey, ProviderModel, Role, VictimModel,
};

use spotlab_core::env::{
    ec_t0, regime_trigger_rate_per_day, AlwaysAvailable, CountVictim, EventConditioned, FitV2,
    FractionVictim, ParamsFileV3, ParamsOverrides, RegimeCompound, RegimeCompoundSpec, Rho,
    TraceFile, TraceReplay, UnavailFallback, WindowParams, WindowStart, Windowed, WindowedSpec,
};

use self::hardware::resolve_hardware_input;
use super::config::{
    resolve, ResolvedRun, RoleConfig, RoleEngine, RunConfig, RunIdentity, RunSetup, UnavailableConfig,
};
use super::doubles::ScriptedEnvironment;
use super::{
    add_weight_source, AvailOutputs, Driver, DriverInit, DriverParams, EcAges, FleetEntry, NicBurst, PpRoleSpec, RoleSpec,
    WeightLoad, Workload,
};
use crate::workload::blocks;

mod engine;
mod env;
mod fleet;
mod hardware;
mod manifest;
mod network;
mod workload;

pub use engine::*;
pub use env::*;
pub use fleet::*;
pub use hardware::*;
pub use manifest::*;
pub use network::*;
pub(crate) use workload::open_request_file;
use workload::*;

/// Every IL patch compiled into this build (arch §11.2; `SPOTLAB: patch N` in `src/`), as
/// recorded in the run manifests (driver and `--mode ff`). There is no patch 9.
pub const IL_PATCHES: &[&str] = &[
    "1", "2", "2b", "3", "4", "5", "6", "7", "8", "10", "11", "12", "13", "14", "15", "16", "17", "18",
];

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
    /// Configuration warnings (manifest `warnings`).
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

/// Builds the driver. `base` resolves relative paths; `pricers` (AISim, per role) are optional —
/// a role without one is priced by IL's roofline (bounds and tests only).
pub fn build_driver(
    cfg: &RunConfig,
    base: &Path,
    pricers: &RolePricers,
) -> Result<(Driver, BuildInfo), String> {
    build_driver_with(cfg, base, pricers, None, None)
}

impl ResolvedRun<'_> {
    pub fn load_pricers(&self) -> Result<(RolePricers, String), String> {
        load_pricers_with(&self.cfg, self.base, Some(&self.engines))
    }

    pub fn build_driver(
        self,
        pricers: &RolePricers,
    ) -> Result<(Driver, BuildInfo, RunConfig, RunIdentity), String> {
        let (driver, info) =
            build_driver_with(&self.cfg, self.base, pricers, Some(&self.engines), self.setup)?;
        Ok((driver, info, self.cfg, self.identity))
    }
}

fn build_driver_with(
    cfg: &RunConfig,
    base: &Path,
    pricers: &RolePricers,
    engines_by_role: Option<&BTreeMap<Role, RoleEngine>>,
    setup: Option<RunSetup>,
) -> Result<(Driver, BuildInfo), String> {
    cfg.require_pp_connector(&cfg.candidate.roles()?)?;
    let seed = rep_seed(cfg.seed_base, cfg.rep);
    let mut warnings = Vec::new();
    // ---- provider (+ experiment notice override)
    let (mut provider, nominal_lead, plans, pools) = match setup {
        Some(RunSetup { provider, nominal_lead, plans, pools }) => {
            (provider, nominal_lead, Some(plans), Some(pools))
        }
        None => {
            let (provider, nominal_lead) = provider_of(cfg, base)?;
            (provider, nominal_lead, None, None)
        }
    };
    // ---- model
    let model = load_model(&resolve(base, &cfg.engine.model))?;
    // ---- roles, packing, fleet
    let plans = match plans {
        Some(plans) => plans,
        None => plan_roles(cfg, &provider.catalog)?,
    };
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
    let per_instance_deser = match cfg.network.deser_scope.as_str() {
        "per_gpu" => false,
        "per_instance" => true,
        s => {
            return Err(format!(
                "network.deser_scope {s:?}: \"per_gpu\" or \"per_instance\""
            ))
        }
    };
    let deser_host_cap = gbps_to_bytes(cfg.network.deser_gbps);
    let deser_per_gpu = gbps_to_bytes(
        cfg.network
            .deser_gbps_per_gpu
            .resolve(cfg.network.deser_gbps),
    );
    let wsrc = cfg.network.weight_source();
    let aggregate = gbps_to_bytes(wsrc.aggregate_gbps.gbps()) * eff;
    let migrates = crate::policy::migrates(cfg.policy_name()?);
    let mut handoff = handoff_net(&cfg.network.handoff_protocol, &plans, eff, migrates)?;
    warnings.extend(handoff.warnings.iter().cloned());
    // SPOTLAB: patch 7. Flow sharing; `handoff_flow_cap = "protocol"` (default) keeps the
    // per-flow cap patch 15 resolved for the hand-off (or migration) protocol (hand-offs over
    // the NICs, migration rec flows, flow_estimate_s); `"none"` unsets it.
    let sharing = cfg.network.sharing_policy()?;
    let flow_cap = if cfg.network.protocol_flow_cap()? {
        handoff.cap
    } else {
        None
    };
    handoff.cap = flow_cap;
    for (k, p) in plans.iter().enumerate() {
        let (role, rc, ty) = (p.role, &p.cfg, &p.ty);
        let re = cfg.role_engine(role, engines_by_role)?;
        let sched = size_scheduler(re.scheduler.clone(), &model, re.kv_blocks);
        let b_kv = sched.block_size;
        let hardware = resolve_hardware_input(
            &re.hardware, re.hardware_is_file(), ty, base, eff,
        )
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
            replicas_per_node: Some(p.rpi),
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
        // Weight load (arch §8.4). An instance hosts k = replicas_per_instance replicas of TP
        // GPUs each; vLLM deserializes each GPU's shard in its own worker process, so the
        // instance's deser rate is D = min(host cap, k · tp · per-GPU rate) ("per_instance"
        // sensitivity: the host cap) and it moves k full copies (one per replica).
        // - "streaming" (Run:ai: S3 → host buffer → GPU, no local disk or page cache): each of
        //   the k vLLM processes fetches its own copy, k flows of `bytes`, each capped at
        //   min(per-client ÷ k, single-flow × streams, D ÷ k); nothing follows.
        // - "download_then_deser": one fetch per instance into a shared local NVMe cache, capped
        //   at min(per-client, single-flow × streams), then k · bytes / D.
        let bytes = cluster.resident_weight_bytes(&model);
        let k_copies = f64::from(p.rpi.max(1));
        let gpus_loading = (p.rpi.max(1) * rc.tp).min(ty.gpus.max(1));
        let deser_rate = if per_instance_deser {
            deser_host_cap
        } else {
            deser_host_cap.min(f64::from(gpus_loading) * deser_per_gpu)
        };
        let streams = cfg.network.parallel_streams.resolve(bytes);
        let (per_client_gbps, per_client_from) =
            wsrc.per_client_gbps.resolve(ty.weight_source_gbps);
        let per_client = gbps_to_bytes(per_client_gbps) * eff;
        let single_flow = ty
            .single_flow_gbps
            .ip
            .map(|sf| gbps_to_bytes(sf * f64::from(streams)) * eff);
        let (fetches, mut cap, deser_s) = match cfg.network.loader.as_str() {
            // Download and host→GPU copy overlap: each flow runs at min(network, deser) shares.
            "streaming" => (p.rpi.max(1), (per_client / k_copies).min(deser_rate / k_copies), 0.0),
            "download_then_deser" => (1, per_client, k_copies * bytes as f64 / deser_rate),
            l => {
                return Err(format!(
                    "network.loader {l:?}: \"streaming\" or \"download_then_deser\""
                ))
            }
        };
        if let Some(sf) = single_flow {
            cap = cap.min(sf);
        }
        // An idle network at launch: the per-flow cap, and the fetches' equal shares of the
        // shared store, the NIC total (burst rate if burstable) and its IP sub-cap.
        let nic_at_launch = nic_burst.as_ref().map_or(nic.bandwidth, |b| b.burst_bytes_per_s);
        let ip_cap = nic.protocols.get("ip").copied().unwrap_or(f64::INFINITY);
        let idle_rate = cap.min(aggregate.min(nic_at_launch).min(ip_cap) / f64::from(fetches));
        weight_load.push(json!({
            "role": role.to_string(), "bytes": bytes, "loader": cfg.network.loader,
            "replicas_per_instance": p.rpi, "deser_bytes": k_copies * bytes as f64,
            // Flows per launch (streaming: one per replica) and the network bytes they move.
            "fetches": fetches, "fetch_bytes": f64::from(fetches) * bytes as f64,
            "deser_scope": cfg.network.deser_scope, "deser_gpus": gpus_loading,
            "deser_per_gpu_bytes_per_s": deser_per_gpu, "deser_host_cap_bytes_per_s": deser_host_cap,
            "deser_bytes_per_s": deser_rate,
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
        let load = WeightLoad::Flow { bytes, fetches, cap_bytes_per_s: Some(cap), deser_s };
        let pp = if cfg.role_uses_pp(rc) {
            if rc.pp != 1 {
                return Err(format!("role {role}: PP width > 1 requires a resolved per-stage layout from package 3"));
            }
            let policy = &cfg.policy;
            Some(PpRoleSpec {
                layout: spotlab_core::LayoutId(k as u64),
                gpus_per_member: rc.tp,
                stages: vec![load.clone()],
                detect_s: policy.pp_detect_s.unwrap_or(0.0),
                restart_s: policy.pp_restart_s.unwrap_or(60.0),
                reload: policy.pp_reload.unwrap_or_default(),
                local_bytes_per_s: policy.pp_local_reload_gbps.map(gbps_to_bytes),
                deserialize_bytes_per_s: deser_rate,
                retain_checkpoints: cfg.network.loader == "download_then_deser",
            })
        } else {
            None
        };
        roles.push(RoleSpec {
            role,
            il_pool: k,
            instance_type: ty.name.clone(),
            replicas_per_instance: p.rpi,
            load,
            nic_burst,
            pp,
        });
        clusters.push(cluster);
        scheds.push(sched);
    }
    let fleet = fleet_of_resolved(cfg, &plans)?;
    let b_kv = scheds[0].block_size;
    if scheds.iter().any(|s| s.block_size != b_kv) {
        return Err(format!(
            "P/D roles need one KV block size (got {:?})",
            scheds.iter().map(|s| s.block_size).collect::<Vec<_>>()
        ));
    }
    // ---- engine
    let entry_router = cfg.engine.entry_router();
    let (topology, router) = if clusters.len() == 1 {
        let c = clusters.pop().unwrap();
        let s = scheds.pop().unwrap();
        (
            match &roles[0].pp {
                Some(pp) => Topology::aggregated_pp(c, model.clone(), s, pp.stages.len() as u32),
                None => Topology::aggregated(c, model.clone(), s),
            }?.with_router(&entry_router),
            json!({ "entry": format!("{entry_router:?}") }),
        )
    } else {
        let decode = clusters.pop().unwrap();
        let prefill = clusters.pop().unwrap();
        let d_sched = scheds.pop().unwrap();
        let p_sched = scheds.pop().unwrap();
        let decode_router = cfg.engine.decode_router();
        let topo = DisaggTopology {
            prefill,
            decode,
            kv_link_bw: cfg.engine.kv_link_bw,
        };
        (
            Topology::from_disagg_per_pool_with_pp(
                &topo, model.clone(), p_sched, d_sched,
                std::array::from_fn(|k| roles[k].pp.as_ref().map(|pp| pp.stages.len() as u32)),
            )?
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
    let opf = cfg.opf_params()?;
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
        max_gap_g_s: stall_g_s,
    };
    let policy = crate::policy::by_name(
        &policy_name,
        &crate::policy::PolicyParams {
            standby_weights_resident: cfg.lifecycle.standby_weights_resident,
            replace_at,
            migrate,
            opf,
        },
        &inputs,
    )?;
    // ---- pool universe
    let pool_universe = match pools {
        Some(pools) => pools,
        None => pool_universe_of(cfg, &plans)?,
    };
    // ---- environment (spotlab_core::env)
    let location = LaunchLocation::new(&cfg.zone);
    let slots = warm_slots(
        &fleet,
        |r| plans.iter().find(|p| p.role == r).map(|p| p.ty.name.clone()),
        &location,
        0.0,
    )?;
    let fleet_pools = pool_counts(&slots);
    fleet::set_pricing(
        cfg,
        base,
        &mut provider,
        &pool_universe,
        &slots,
        (policy_name == "overprovision_fallback").then_some(opf),
    )?;
    let EnvParts {
        env,
        victim,
        availability,
        info: env_info,
    } = build_environment(cfg, base, seed, nominal_lead, &pool_universe, &fleet_pools)?;
    // availability.md §3.4 / §5: the refusal probe and `details.window` / `summary.availability`
    // exist only with `unavailable.params`; `[outputs]` flags select the rest.
    let with_params = cfg.environment.unavailable.as_ref().filter(|u| u.params.is_some());
    let probe_s = with_params.and_then(|u| u.probe());
    let avail_out = AvailOutputs {
        details: with_params.is_some(),
        fleet_mix: cfg.outputs.fleet_mix == Some(true),
        policy_notes: cfg.outputs.policy_notes == Some(true),
        event_digest: cfg.outputs.event_digest == Some(true),
        subwindow_s: cfg.outputs.subwindow_s,
    };
    let params = DriverParams {
        location,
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
        probe_s,
        avail_out,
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
    driver.record_kill_cause = cfg.schema == "run.v3";
    Ok((driver, info))
}

#[cfg(test)]
mod avail_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// Review (low): `IL_PATCHES` lists every patch IL's sources mark (`patch N` on a
    /// `SPOTLAB` line), and nothing else.
    #[test]
    fn il_patches_lists_every_compiled_patch() {
        fn scan(dir: &Path, out: &mut std::collections::BTreeSet<String>) {
            for e in std::fs::read_dir(dir).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    scan(&p, out);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    let text = std::fs::read_to_string(&p).unwrap();
                    for line in text.lines().filter(|l| l.contains("SPOTLAB")) {
                        for (i, _) in line.match_indices("patch ") {
                            let id: String = line[i + 6..]
                                .chars()
                                .take_while(|c| c.is_ascii_alphanumeric())
                                .collect();
                            if id.starts_with(|c: char| c.is_ascii_digit()) {
                                out.insert(id);
                            }
                        }
                    }
                }
            }
        }
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("src");
        let mut found = std::collections::BTreeSet::new();
        scan(&src, &mut found);
        let listed: std::collections::BTreeSet<String> =
            IL_PATCHES.iter().map(|s| s.to_string()).collect();
        assert_eq!(found, listed);
    }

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
        spotlab_core::ProviderSpec::load(p).unwrap().build(0.6).unwrap()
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
        assert_eq!(il_gpu_name("h200_sxm").unwrap(), "h200");
        assert_eq!(il_gpu_name("rtx_pro_6000_server").unwrap(), "rtx-pro-6000");
        assert_eq!(il_gpu_name("l40s").unwrap(), "l40s");
        assert_eq!(il_gpu_name("b300_sxm").unwrap(), "b300");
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
