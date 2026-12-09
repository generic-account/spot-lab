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
    ModelSpec, NicTemplate, ParallelConfig, PpLayout, PpLayoutInputs, SchedulerConfig,
};
use inference_lab::simulation::{Engine, MigrationConfig, MigrationMode, PpTiming, StageSplit, Topology};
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
    add_weight_source, AvailOutputs, Driver, DriverInit, DriverParams, EcAges, FleetEntry, NicBurst, PpRoleSpec, PpShrinkSpec, RoleSpec,
    WeightLoad, Workload,
};
use crate::workload::blocks;

mod engine;
mod env;
mod fleet;
mod hardware;
mod manifest;
mod network;
pub mod placement;
mod workload;

pub use engine::*;
pub use env::*;
pub use fleet::*;
pub use hardware::*;
pub use manifest::*;
pub use network::*;
pub use placement::*;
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
    /// The role pricers and the run's `timing_model` label: `aisim` or `roofline`, or
    /// `analytic` when every role is a PP pool timed by an injected
    /// `analytic_traversal_s` (`analytic+<label>` when only some are).
    pub fn load_pricers(&self) -> Result<(RolePricers, String), String> {
        let (pricers, label) = load_pricers_with(&self.cfg, self.base, Some(&self.engines))?;
        let roles = self.cfg.candidate.roles()?;
        let mut analytic = 0;
        for (role, rc) in &roles {
            let re = self.cfg.role_engine(*role, Some(&self.engines))?;
            if self.cfg.role_uses_pp(rc)
                && rc.pp > 1
                && re.scheduler.pipeline.analytic_traversal_s.is_some()
            {
                analytic += 1;
            }
        }
        let label = match analytic {
            0 => label,
            n if n == roles.len() => "analytic".into(),
            _ => format!("analytic+{label}"),
        };
        Ok((pricers, label))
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
    let pp_prefill_notice_guard_s = cfg.pp_prefill_notice_guard_s()?;
    let pp_decode_fallback = cfg.pp_decode_fallback()?;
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
    // SPOTLAB: PP. Stage timing per role (configured PP roles with width > 1).
    let mut pp_timings: Vec<Option<PpTiming>> = Vec::new();
    // SPOTLAB: PP package 4. Decoder layers per stage, per role (width > 1).
    let mut pp_stage_layers: Vec<Option<Vec<u32>>> = Vec::new();
    // SPOTLAB: PP recovery. Prevalidated narrower layouts per role (shrink policy only).
    let mut pp_variants: Vec<Vec<inference_lab::simulation::PpVariant>> = Vec::new();
    // SPOTLAB: PP package 4 (review r3). Decoder layers per stage of each of those
    // narrower layouts, per role: a worker restarted smaller hands off by its own.
    let mut pp_variant_layers: Vec<Vec<Vec<u32>>> = Vec::new();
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
    // SPOTLAB: PP recovery (b). A re-sharding aggregated candidate moves KV between nodes too:
    // its NICs name a migration protocol as a migrating candidate's do (the PP fabric path).
    let reshards = crate::policy::reshards(cfg.policy_name()?);
    let migrates = crate::policy::migrates(cfg.policy_name()?) || reshards;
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
    // One per-role detection delay (`pp_detect_s` is an alias of `detect_s`).
    let detect_s = cfg.policy.resolved_detect_s()?;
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
        let mut engine_info = json!({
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
        });
        if let Some(memory) = re.memory_metadata()? {
            engine_info["memory"] = memory;
        }
        // ttft-async-scheduling.md §6: the single-stage scheduling mode, only when opted in
        // (sync manifests stay byte-identical). Requested = effective: unsupported requests
        // are refused at validation, never downgraded.
        if re.scheduler.async_scheduling == Some(true) {
            engine_info["scheduling"] = json!({
                "mode": "async", "requested": "async", "queue_depth": 2,
                "async_stop": re.scheduler.async_stop().name(),
                "label": "vLLM 0.32-class async scheduling (max_concurrent_batches = 2): a request \
                          that misses a formation waits for the batch already queued; compute only, \
                          zero-time host launch",
            });
        }
        engines.push(engine_info);
        let mut cluster = ClusterSpec {
            hardware,
            parallel: ParallelConfig {
                tp: rc.tp,
                ep: rc.ep,
                dp_attention: rc.dp_attention,
            },
            num_workers: rc.replicas,
            replicas_per_node: Some(p.rpi),
            memory: re.memory.clone(),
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
        let (per_client_gbps, per_client_from) =
            wsrc.per_client_gbps.resolve(ty.weight_source_gbps);
        let per_client = gbps_to_bytes(per_client_gbps) * eff;
        // One member's load of `bytes` (the whole model; a PP stage's resident bytes):
        // (streams, fetches, per-flow cap, deser_s).
        let load_of = |bytes: u64| -> Result<(u32, u32, f64, f64), String> {
            let streams = cfg.network.parallel_streams.resolve(bytes);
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
            Ok((streams, fetches, cap, deser_s))
        };
        let (streams, fetches, cap, deser_s) = load_of(bytes)?;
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
        // SPOTLAB: PP package 3. Width > 1: the stage layout (pp.md §4) recomputed from the
        // model and `[roles.<role>.pp]`, checked against the planner's `expect`; per-stage
        // resident weight loads; the stage-event timing (§3.2).
        let pp_layout = if cfg.role_uses_pp(rc) && rc.pp > 1 {
            // Gate/debug: an injected analytic traversal T(b) replaces the role's pricer.
            if let Some(a) = &sched.pipeline.analytic_traversal_s {
                cluster.pricer = Some(Arc::new(a.clone()));
            }
            let (layout, timing, mut info) = pp_stage_setup(cfg, role, rc, ty, &model, &cluster, &sched, re.kv_blocks, eff)?;
            let shrinks = pp_shrink_setup(cfg, role, &model, &cluster, &sched, &layout, &timing)?;
            if !shrinks.is_empty() {
                info["shrink"] = json!(shrinks.iter().map(|(l, _, i)| {
                    let mut i = i.clone();
                    i["kv_blocks"] = json!(l.blocks);
                    i
                }).collect::<Vec<_>>());
            }
            engines.last_mut().expect("this role's engine entry")["pp"] = info;
            pp_timings.push(Some(timing));
            pp_variant_layers.push(shrinks.iter().map(|(l, _, _)| {
                l.stages.iter().map(|s| s.end_layer - s.first_layer).collect()
            }).collect());
            pp_variants.push(shrinks.iter().map(|(l, t, _)| inference_lab::simulation::PpVariant {
                stages: l.stages.len() as u32,
                kv_cache_capacity: l.kv_cache_capacity,
                timing: t.clone(),
            }).collect());
            Some((layout, shrinks))
        } else {
            pp_timings.push(None);
            pp_variants.push(Vec::new());
            pp_variant_layers.push(Vec::new());
            None
        };
        let pp = if cfg.role_uses_pp(rc) {
            let stage_loads = |layout: &PpLayout| {
                (0..layout.stages.len())
                    .map(|s| {
                        let bytes = layout.stage_weight_bytes(s);
                        let (_, fetches, cap, deser_s) = load_of(bytes)?;
                        Ok(WeightLoad::Flow { bytes, fetches, cap_bytes_per_s: Some(cap), deser_s })
                    })
                    .collect::<Result<Vec<_>, String>>()
            };
            let stages = match &pp_layout {
                Some((layout, _)) => stage_loads(layout)?,
                None => vec![load.clone()],
            };
            // Shrink layout ids: 100 x width + the planned layout's id (docs/schemas.md).
            let shrinks = match &pp_layout {
                Some((_, shrinks)) => shrinks
                    .iter()
                    .map(|(l, _, _)| Ok(PpShrinkSpec {
                        layout: spotlab_core::LayoutId(100 * l.stages.len() as u64 + k as u64),
                        stages: stage_loads(l)?,
                    }))
                    .collect::<Result<Vec<_>, String>>()?,
                None => Vec::new(),
            };
            // SPOTLAB: PP recovery (b). The re-shard reads every layout's stage layers and
            // weights, and the per-member usable HBM for its staging check.
            let reshard = match &pp_layout {
                Some((planned, narrower)) if reshards => {
                    // Review fix: no validated stage mapping for replicated KV heads yet (their
                    // physical footprint is `kv_head_copies` × the logical bytes staged).
                    if let Some(l) = std::iter::once(planned).chain(narrower.iter().map(|n| &n.0)).find(|l| l.kv_head_copies > 1) {
                        return Err(format!(
                            "role {role}: pp_spotserve does not support replicated KV heads \
                             ({} copies per head at TP {}); no validated re-shard mapping yet",
                            l.kv_head_copies, l.tp
                        ));
                    }
                    let embed = planned.embed_bytes.round() as u64;
                    let info = |l: &PpLayout| {
                        (0..l.stages.len())
                            .map(|s| spotlab_core::StageInfo {
                                layers: l.stages[s].layers(),
                                weight_bytes: l.stage_weight_bytes(s),
                                embed_bytes: if l.stages[s].embedding { embed } else { 0 },
                                head_bytes: if l.stages[s].lm_head { embed } else { 0 },
                            })
                            .collect::<Vec<_>>()
                    };
                    let mut stages_by = BTreeMap::new();
                    let mut kv_capacity = BTreeMap::new();
                    stages_by.insert(spotlab_core::LayoutId(k as u64), info(planned));
                    kv_capacity.insert(spotlab_core::LayoutId(k as u64), planned.kv_cache_capacity);
                    for (l, _, _) in narrower {
                        let id = spotlab_core::LayoutId(100 * l.stages.len() as u64 + k as u64);
                        stages_by.insert(id, info(l));
                        kv_capacity.insert(id, l.kv_cache_capacity);
                    }
                    let usable = (planned.usable_bytes_per_gpu - planned.workspace_bytes as f64).max(0.0);
                    // Review r3 (N7): one protocol and per-flow cap pair, resolved for this
                    // role's own type (both ends of a re-shard leg are in the role); the legs
                    // route over that protocol and take that cap.
                    let net = handoff_net(&cfg.network.handoff_protocol, &plans[k..=k], eff, true)?;
                    let Some(flow_protocol) = net.protocol.clone().or_else(|| net.migration_protocol.clone()) else {
                        return Err(format!(
                            "role {role}: pp_spotserve moves weights and KV between nodes and needs \
                             a NIC protocol (network.handoff_protocol must not be \"off\")"
                        ));
                    };
                    let flow_cap = if cfg.network.protocol_flow_cap()? { net.cap } else { None };
                    Some(crate::driver::PpReshardSpec {
                        init_s: cfg.policy.spotserve_init_s.or(cfg.policy.pp_restart_s).unwrap_or(60.0),
                        stages: stages_by,
                        member_capacity_bytes: Some((usable * f64::from(planned.tp)).floor() as u64),
                        kv_capacity,
                        flow_protocol: Some(flow_protocol),
                        flow_cap_bytes_per_s: flow_cap,
                    })
                }
                _ => None,
            };
            let pp_layout = pp_layout.as_ref().map(|(l, _)| l);
            pp_stage_layers.push(pp_layout.map(|l| {
                l.stages.iter().map(|s| s.end_layer - s.first_layer).collect()
            }));
            if let Some(layout) = pp_layout {
                weight_load.last_mut().expect("this role's weight load")["pp_stage_bytes"] =
                    json!((0..layout.stages.len()).map(|s| layout.stage_weight_bytes(s)).collect::<Vec<_>>());
            }
            let policy = &cfg.policy;
            Some(PpRoleSpec {
                layout: spotlab_core::LayoutId(k as u64),
                gpus_per_member: rc.tp,
                stages,
                restart_s: policy.pp_restart_s.unwrap_or(60.0),
                reload: policy.pp_reload.unwrap_or_default(),
                local_bytes_per_s: policy.pp_local_reload_gbps.map(gbps_to_bytes),
                deserialize_bytes_per_s: deser_rate,
                retain_checkpoints: cfg.network.loader == "download_then_deser",
                shrinks,
                reshard,
            })
        } else {
            pp_stage_layers.push(None);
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
            detect_s,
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
            match (&roles[0].pp, pp_timings.pop().flatten()) {
                (Some(pp), Some(timing)) => Topology::aggregated_pp(c, model.clone(), s, pp.stages.len() as u32)?
                    .with_pp_timing(0, timing),
                (Some(pp), None) => Topology::aggregated_pp(c, model.clone(), s, pp.stages.len() as u32),
                (None, _) => Topology::aggregated(c, model.clone(), s),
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
        let mut t = Topology::from_disagg_per_pool_with_pp(
            &topo, model.clone(), p_sched, d_sched,
            std::array::from_fn(|k| roles[k].pp.as_ref().map(|pp| pp.stages.len() as u32)),
        )?;
        // SPOTLAB: PP package 4. Stage timing on each configured PP pool (width > 1).
        for (k, timing) in std::mem::take(&mut pp_timings).into_iter().enumerate() {
            if let Some(timing) = timing {
                t = t.with_pp_timing(k, timing)?;
            }
        }
        (
            t.with_routers(&entry_router, &decode_router),
            json!({ "entry": format!("{entry_router:?}"), "decode": format!("{decode_router:?}") }),
        )
    };
    let mut topology = topology;
    for (k, variants) in pp_variants.into_iter().enumerate() {
        for v in variants {
            topology = topology.with_pp_variant(k, v)?;
        }
    }
    let mut engine = Engine::new(topology);
    // Both connectors use the configured layer ownership for P/D KV hand-offs.
    if roles.len() > 1 {
        engine.set_handoff_connector(cfg.engine.handoff_connector());
        for (k, layers) in pp_stage_layers.iter().enumerate() {
            if let Some(layers) = layers {
                engine.set_pool_kv_layers(k, layers.clone())?;
                // Review r3: then each narrower layout of more than one stage
                // (width 1 owns every layer on its one member).
                for v in pp_variant_layers[k].iter().filter(|v| v.len() > 1) {
                    engine.set_pool_kv_layers(k, v.clone())?;
                }
            }
        }
    }
    // SPOTLAB: PP package 3. Opt-in stage-event trace (`SPOTLAB_PP_TRACE`).
    if std::env::var_os(super::PP_TRACE_ENV).is_some() {
        engine.enable_pp_trace();
    }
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
    let policy = crate::policy::build(
        &policy_name,
        &crate::policy::PolicyParams {
            standby_weights_resident: cfg.lifecycle.standby_weights_resident,
            replace_at,
            migrate,
            opf,
            shrink: crate::policy::ShrinkParams {
                grace_s: cfg.policy.pp_shrink_grace_s.unwrap_or(0.0),
                restore: cfg.policy.pp_restore.unwrap_or_default(),
            },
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
    } = apply_capacity_terms(
        cfg,
        &provider.capacity,
        build_environment(cfg, base, seed, nominal_lead, &pool_universe, &fleet_pools)?,
    )?;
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
        pp_prefill_notice_guard_s,
        pp_prefill_notice_guard_only_if_all_at_risk: cfg.policy.pp_prefill_notice_guard_only_if_all_at_risk,
        pp_decode_fallback,
        avail_out,
    };
    handoff.info["connector"] = json!(engine.handoff_connector().name());
    handoff.info["kv_layers"] = json!(pp_stage_layers);
    if pp_variant_layers.iter().any(|v| !v.is_empty()) {
        handoff.info["kv_layer_variants"] = json!(pp_variant_layers);
    }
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

    /// Review (Codex, med): the production pricer -> split path puts the pricer's embedding on
    /// stage 0 and its `lm_head` on the last stage (a swap fails here), the manifest records
    /// both, and `equal` keeps the legacy manifest form (no `stage_split`).
    #[test]
    fn pp_stage_split_places_the_pricer_end_ops_on_the_end_stages() {
        use inference_lab::compute::{RankBatch, StageEndOps};
        use inference_lab::config::{
            PipelineSettings, PpModelInputs, PpRoleTable, Precision, StageTiming,
        };
        #[derive(Debug)]
        struct Stub;
        impl StepPricer for Stub {
            fn step_time_s(&self, _: &[RankBatch]) -> Result<f64, String> {
                Ok(1.0)
            }
            fn pp_end_ops(&self) -> Option<Result<StageEndOps, String>> {
                Some(Ok(StageEndOps { embedding_s: 0.001, lm_head_s: 0.004, source: "stub".into() }))
            }
        }
        let m = model("");
        let layout = PpLayout::resolve(
            &m,
            PpLayoutInputs {
                model: PpModelInputs {
                    vocab_size: 32_000,
                    tie_word_embeddings: false,
                    embedding_precision: Precision::Bf16,
                },
                stages: 3,
                tp: 1,
                ep: 1,
                hbm_bytes: 80 << 30,
                gpu_memory_utilization: 0.9,
                workspace_bytes: 1_000_000_000,
                block_size: 64,
                max_model_len: 4096,
            },
        )
        .unwrap();
        let layers: Vec<u32> = layout.stages.iter().map(|s| s.layers()).collect();
        assert_eq!(layers, vec![3, 3, 2]);
        let table = |timing: &str| -> PpRoleTable {
            toml::from_str(&format!(
                "stage_layers = [3, 3, 2]\nvocab_size = 32000\nhbm_bytes = 1\n\
                 gpu_memory_utilization = 0.9\nworkspace_bytes = 1\n{timing}\n[expect]\n\
                 kv_heads_per_rank = 8\nkv_head_copies = 1\nweight_bytes_per_rank = [1, 1, 1]\n\
                 kv_bytes_per_block_per_rank = [1, 1, 1]\nkv_blocks = 1\n"
            ))
            .unwrap()
        };
        let stub = Stub;
        let pl = PipelineSettings::default();
        let (split, info) =
            pp_stage_split(Role::Aggregated, &table(""), &layout, Some(&stub), &pl).unwrap();
        assert_eq!(
            split,
            StageSplit::PerStage { layers: vec![3, 3, 2], extras_s: vec![0.001, 0.0, 0.004] }
        );
        // T = 0.105: T - E = 0.1 over 8 layers -> 0.0375, 0.0375, 0.025, plus the extras.
        let taus = split.stage_times(3, 0.105);
        for (got, want) in taus.iter().zip([0.0385, 0.0375, 0.029]) {
            assert!((got - want).abs() < 1e-12, "{taus:?}");
        }
        let info = info.unwrap();
        assert_eq!(info["mode"], "per_stage");
        assert_eq!(info["label"], StageTiming::PerStage.label());
        assert_eq!(info["stage_layers"], json!([3, 3, 2]));
        assert_eq!(info["extras_s"], json!([0.001, 0.0, 0.004]));
        assert_eq!(info["extras_source"], "stub");
        assert_eq!(info["end_ops"], json!({ "embedding_s": 0.001, "lm_head_s": 0.004 }));
        // Equal: the legacy manifest (EQUAL_SPLIT_MODEL, no stage_split), whatever the pricer.
        let eq = PipelineSettings { stage_timing: Some(StageTiming::Equal), ..Default::default() };
        let eq_table = table("stage_timing = \"equal\"");
        let (split, info) =
            pp_stage_split(Role::Aggregated, &eq_table, &layout, Some(&stub), &eq).unwrap();
        assert_eq!(split, StageSplit::Equal);
        assert!(info.is_none());
        // The planner's table must agree with the resolved mode.
        let err = pp_stage_split(Role::Aggregated, &eq_table, &layout, Some(&stub), &pl).unwrap_err();
        assert!(err.contains("stage_timing"), "{err}");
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

/// SPOTLAB: PP stage timing (pp.md §3.2). The role's split of the pp = 1 traversal `T(b)` over
/// its stages and its manifest entry. `per_stage` (default): `τ_s = (n_s/L)·(T − E) + e_s` with
/// `n_s` the layout's layers and the extras `e_s` from the pricer's own embedding (stage 0) and
/// `lm_head` (last stage) ops, queried once per tuple ([`crate::pricer::AisimPricer::end_ops`]);
/// an injected analytic traversal takes `analytic_stage_extras_s` (zero when unset). `equal`:
/// `τ_s = T/P`. `[roles.<role>.pp].stage_timing`, when the planner wrote it, must agree.
fn pp_stage_split(
    role: Role,
    table: &inference_lab::config::PpRoleTable,
    layout: &PpLayout,
    pricer: Option<&dyn StepPricer>,
    pl: &inference_lab::config::PipelineSettings,
) -> Result<(StageSplit, Option<Value>), String> {
    use inference_lab::config::StageTiming;
    let mode = pl.stage_timing.unwrap_or_default();
    if let Some(want) = table.stage_timing {
        if want != mode {
            return Err(format!(
                "role {role}: [roles.{role}.pp] stage_timing = \"{}\" but [engine.scheduler.pipeline] \
                 resolves to \"{}\"",
                want.name(),
                mode.name()
            ));
        }
    }
    let p = layout.stages.len();
    if mode == StageTiming::Equal {
        // The legacy manifest form, byte-identical to the pre-per-stage builds.
        return Ok((StageSplit::Equal, None));
    }
    let layers: Vec<u32> = layout.stages.iter().map(|s| s.layers()).collect();
    let (extras_s, label, source, ops): (Vec<f64>, String, String, Value) =
        if pl.analytic_traversal_s.is_some() {
            let extras = pl.analytic_stage_extras_s.clone().unwrap_or_else(|| vec![0.0; p]);
            if extras.len() != p {
                return Err(format!(
                    "role {role}: analytic_stage_extras_s has {} values for {p} stages",
                    extras.len()
                ));
            }
            let label = "per-stage (analytic traversal + injected extras; gate/debug)".to_string();
            (extras, label, "analytic_stage_extras_s (injected; gate/debug)".into(), Value::Null)
        } else {
            match pricer.and_then(|pr| pr.pp_end_ops()) {
                Some(ops) => {
                    let ops = ops.map_err(|e| format!("role {role}: {e}"))?;
                    let mut extras = vec![0.0; p];
                    extras[0] += ops.embedding_s;
                    extras[p - 1] += ops.lm_head_s;
                    let o = json!({ "embedding_s": ops.embedding_s, "lm_head_s": ops.lm_head_s });
                    (extras, mode.label().to_string(), ops.source, o)
                }
                None => (
                    vec![0.0; p],
                    "per-stage (layers only; the pricer has no per-op breakdown)".to_string(),
                    "none: the role's pricer has no per-op breakdown (roofline); zero extras".into(),
                    Value::Null,
                ),
            }
        };
    let info = json!({
        "mode": mode.name(), "label": label,
        "tau": "tau_s = (n_s/L)(T(b) - E) + e_s, E = sum e_s (sum tau_s = T(b)); T(b) = the pp=1 traversal priced at submission",
        "stage_layers": layers, "extras_s": extras_s, "extras_source": source, "end_ops": ops,
        "sampling": "not modeled (not an AISim op)",
    });
    Ok((StageSplit::PerStage { layers, extras_s }, Some(info)))
}

/// SPOTLAB: the equal-split manifest `timing.model` string, unchanged from the MVP so that
/// `stage_timing = "equal"` manifests stay byte-identical (no `timing.stage_split` either).
pub(crate) const EQUAL_SPLIT_MODEL: &str =
    "equal-stage split: tau = T(b)/P of the pp=1 traversal priced at submission";

/// SPOTLAB: PP recovery (pp.md §6.5, §7). Resolve each `[[roles.<role>.pp.shrink]]` layout
/// from the planned layout's inputs and admission settings (the same HBM, workspace, block
/// size and `max_model_len`), check it against the planner's `expect`, and derive its stage
/// timing from the planned timing (same hops; width, depth and split of the narrower layout;
/// none at width 1, which keeps pass timing). Returns (layout, timing, manifest info).
fn pp_shrink_setup(
    cfg: &RunConfig,
    role: Role,
    model: &ModelSpec,
    cluster: &ClusterSpec,
    sched: &SchedulerConfig,
    planned: &PpLayout,
    timing: &PpTiming,
) -> Result<Vec<(PpLayout, Option<PpTiming>, Value)>, String> {
    let table = cfg.roles.get(&role.to_string()).and_then(|r| r.pp.as_ref()).expect("PP table");
    if table.shrink.is_empty() {
        return Ok(Vec::new());
    }
    if !crate::policy::reads_narrower_layouts(cfg.policy_name()?) {
        return Err(format!(
            "role {role}: [[roles.{role}.pp.shrink]] layouts need a shrink-capable policy \
             (pp_shrink_restart or pp_spotserve)"
        ));
    }
    let pl = &sched.pipeline;
    table.shrink.iter().map(|entry| {
        let width = entry.stage_layers.len() as u32;
        let sub = entry.as_table(table);
        let layout = PpLayout::resolve(
            model,
            PpLayoutInputs {
                model: sub.model_inputs(),
                stages: width,
                tp: planned.tp,
                ep: planned.ep,
                hbm_bytes: sub.hbm_bytes,
                gpu_memory_utilization: sub.gpu_memory_utilization,
                workspace_bytes: sub.workspace_bytes,
                block_size: sched.block_size,
                max_model_len: model.max_seq_len,
            },
        )
        .map_err(|e| format!("role {role}: shrink layout P' = {width}: {e}"))?;
        layout.check(&sub).map_err(|e| format!("role {role}: shrink layout P' = {width}: {e}"))?;
        let (t, split_info) = if width > 1 {
            let (split, info) = pp_stage_split(role, &sub, &layout, cluster.pricer.as_deref(), pl)?;
            (Some(PpTiming { stages: width, depth: pl.queue_depth(width), split, ..timing.clone() }), info)
        } else {
            (None, None)
        };
        let info = json!({
            "p": width,
            "stage_layers": layout.stages.iter().map(|s| s.layers()).collect::<Vec<_>>(),
            "weight_bytes_per_rank": layout.stages.iter().map(|s| s.weight_bytes_per_rank.round() as u64).collect::<Vec<_>>(),
            "stage_kv_blocks": layout.stages.iter().map(|s| s.blocks).collect::<Vec<_>>(),
            "queue_depth": t.as_ref().map(|t| t.depth),
            "stage_split": split_info,
        });
        Ok((layout, t, info))
    }).collect()
}

/// SPOTLAB: PP package 3. A configured PP role with width > 1: resolve its stage layout from
/// the model and `[roles.<role>.pp]` (pp.md §4), check it against the planner's `expect` and
/// `[engine].kv_blocks`, and build its stage-event timing (§3.2) and manifest entry.
#[allow(clippy::too_many_arguments)]
fn pp_stage_setup(
    cfg: &RunConfig,
    role: Role,
    rc: &RoleConfig,
    ty: &spotlab_core::InstanceTypeSpec,
    model: &ModelSpec,
    cluster: &ClusterSpec,
    sched: &SchedulerConfig,
    kv_blocks: u64,
    eff: f64,
) -> Result<(PpLayout, PpTiming, Value), String> {
    let table = cfg
        .roles
        .get(&role.to_string())
        .and_then(|r| r.pp.as_ref())
        .ok_or_else(|| format!("role {role}: PP width {} requires [roles.{role}.pp]", rc.pp))?;
    let layout = PpLayout::resolve(
        model,
        PpLayoutInputs {
            model: table.model_inputs(),
            stages: rc.pp,
            tp: rc.tp,
            ep: rc.ep,
            // The planner's HBM per GPU (pp.md §4), not the hardware preset.
            hbm_bytes: table.hbm_bytes,
            gpu_memory_utilization: table.gpu_memory_utilization,
            workspace_bytes: table.workspace_bytes,
            block_size: sched.block_size,
            max_model_len: model.max_seq_len,
        },
    )
    .map_err(|e| format!("role {role}: {e}"))?;
    layout.check(table).map_err(|e| format!("role {role}: {e}"))?;
    if layout.blocks != kv_blocks {
        return Err(format!(
            "role {role}: [engine] kv_blocks = {kv_blocks}, the resolved PP layout holds {} on its \
             tightest stage",
            layout.blocks
        ));
    }
    // Hops: NCCL over EFA (RDMA) when the instance has a catalog RDMA sub-cap, else sockets
    // over IP; NIC total only when the catalog has no protocol caps. Members share one cluster
    // placement group (pp.md §5.4), so IP streams take the placement-group single-flow limit.
    let caps = &ty.nic_protocol_cap_gbps;
    let protocol = if caps.rdma.is_some() {
        Some("rdma")
    } else if caps.ip.is_some() {
        Some("ip")
    } else {
        None
    };
    let latency_us = cfg
        .network
        .pp_hop_latency_us
        .unwrap_or(if protocol == Some("rdma") { 30.0 } else { 100.0 });
    let streams = cfg.network.pp_hop_streams.unwrap_or(16);
    let sf = &ty.single_flow_gbps;
    let (per_stream, per_stream_from) = match protocol {
        Some("rdma") => (sf.rdma, "catalog single_flow_gbps.rdma (none: NIC caps only) [U]"),
        _ if sf.ip_placement_group.is_some() => (sf.ip_placement_group, "catalog single_flow_gbps.ip_placement_group"),
        _ => (sf.ip, "catalog single_flow_gbps.ip"),
    };
    let flow_cap = per_stream.map(|g| gbps_to_bytes(g * f64::from(streams) * f64::from(rc.tp)) * eff);
    let pl = &sched.pipeline;
    let (split, split_info) = pp_stage_split(role, table, &layout, cluster.pricer.as_deref(), pl)?;
    // SPOTLAB: pp.md §3.3 A8. The planner records a non-default runner; absent means sync V1.
    let runner = pl.runner();
    if table.runner.unwrap_or_default() != runner {
        return Err(format!(
            "role {role}: [roles.{role}.pp] runner = \"{}\" but [engine.scheduler.pipeline] resolves to \"{}\"",
            table.runner.unwrap_or_default().name(),
            runner.name()
        ));
    }
    if let Some(stop) = table.async_stop {
        if runner != inference_lab::config::PpRunner::AsyncV2 || stop != pl.async_stop() {
            return Err(format!(
                "role {role}: [roles.{role}.pp] async_stop = \"{}\" but [engine.scheduler.pipeline] resolves to \
                 runner \"{}\", async_stop \"{}\"",
                stop.name(),
                runner.name(),
                pl.async_stop().name()
            ));
        }
    }
    let timing = PpTiming {
        stages: rc.pp,
        depth: pl.queue_depth(rc.pp),
        hop_latency_s: latency_us * 1e-6,
        hop_flow_cap: flow_cap,
        hop_protocol: protocol.map(str::to_string),
        wire_bytes_per_row: layout.wire_bytes_per_row,
        graph_mode: pl.mode(),
        capture_sizes: pl.capture_sizes(sched.max_num_seqs, sched.max_num_batched_tokens),
        split,
    };
    let info = json!({
        "stage_layers": layout.stages.iter().map(|s| s.layers()).collect::<Vec<_>>(),
        "tp": layout.tp, "ep": layout.ep,
        "kv_heads_per_rank": layout.kv_heads_per_rank, "kv_head_copies": layout.kv_head_copies,
        "weight_bytes_per_rank": layout.stages.iter().map(|s| s.weight_bytes_per_rank.round() as u64).collect::<Vec<_>>(),
        "kv_bytes_per_block_per_rank": layout.stages.iter().map(|s| s.kv_bytes_per_block_per_rank.round() as u64).collect::<Vec<_>>(),
        "stage_kv_blocks": layout.stages.iter().map(|s| s.blocks).collect::<Vec<_>>(),
        "kv_blocks": layout.blocks, "tightest_stage": layout.tightest_stage(),
        "usable_bytes_per_gpu": layout.usable_bytes_per_gpu, "workspace_bytes": layout.workspace_bytes,
        "layout_approximation": "uniform decoder layers; precision bytes (scale groups ignored); \
            non-K/V weights shard evenly over TP; norms ignored",
        "timing": {
            "model": split_info.as_ref().map_or(json!(EQUAL_SPLIT_MODEL), |i| i["label"].clone()),
            "traversal": match &pl.analytic_traversal_s {
                Some(a) => json!({ "source": "analytic (injected; gate/debug)", "seconds": a }),
                None => json!({ "source": "pricer" }),
            },
            "engine": "vLLM 0.32-class step_with_batch_queue: empty formations take \
                zero-duration slots, blocks on the oldest batch, FIFO retirement",
            "runner": pp_runner_label(pl, timing.depth),
            "queue_depth": timing.depth,
            "max_num_scheduled_tokens": pl.max_num_scheduled_tokens.unwrap_or(sched.max_num_batched_tokens),
            "cudagraph_mode": timing.graph_mode,
            "cudagraph_capture_sizes": timing.capture_sizes,
            "wire_bytes_per_row": timing.wire_bytes_per_row,
            "hop_protocol": timing.hop_protocol,
            "hop_latency_s": timing.hop_latency_s,
            "hop_streams": streams,
            "hop_per_stream_gbps": per_stream, "hop_per_stream_from": per_stream_from,
            "hop_flow_cap_bytes_per_s": timing.hop_flow_cap,
            "hop_rate": "min(sender tx, receiver rx NIC caps at hop start, flow cap), held for the send",
            "tp_allgather": if rc.tp > 1 { "receive-side TP all-gather omitted (zero-time)" } else { "n/a (TP 1)" },
        },
    });
    let mut info = info;
    if let Some(split_info) = split_info {
        info["timing"]["stage_split"] = split_info;
    }
    if runner == inference_lab::config::PpRunner::AsyncV2 {
        info["timing"]["runner_mode"] = json!(runner.name());
        info["timing"]["async_stop"] = json!(pl.async_stop().name());
        info["timing"]["sampled_token_broadcast"] =
            json!("zero-time; stage 0 starts step T after step T-P retires when T-P sampled a live request");
    }
    Ok((layout, timing, info))
}

/// SPOTLAB: the manifest `timing.runner` label (pp.md §3.3 A0, A8). The sync V1 string is
/// unchanged from the MVP so default manifests stay byte-identical.
fn pp_runner_label(pl: &inference_lab::config::PipelineSettings, depth: usize) -> String {
    use inference_lab::config::PpRunner;
    match (pl.runner(), pl.queue_depth) {
        (PpRunner::SyncV1, None) => {
            "sync V1, Q = P (VLLM_USE_V2_MODEL_RUNNER=0; stock async V2 not modeled)".to_string()
        }
        (PpRunner::SyncV1, Some(_)) => {
            format!("sync V1, Q = {depth} (depth-only sensitivity, gate/debug; VLLM_USE_V2_MODEL_RUNNER=0)")
        }
        (PpRunner::AsyncV2, _) => format!(
            "async V2, Q = P + 1 = {depth} (stock: Model Runner V2 + async scheduling; output placeholders, \
             decode every P steps, stop = {})",
            pl.async_stop().name()
        ),
    }
}
