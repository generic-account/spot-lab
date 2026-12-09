//! The single-run config `run.v2` (schemas §6.1: "the expanded single-run config").
//!
//! The planner (`tools/planner`) expands an `experiment.v3` spec (schemas §5) into one of these per
//! run: every sweep axis is a scalar here. Sections mirror §5; `[engine]` carries the IL-specific
//! pins that `spotlab-run --mode ff` reads (model TOML, IL hardware, KV capacity, AISim spec,
//! scheduler, router), so a run.v2 failure-free run and `--mode ff` can run the same configuration.
//!
//! ```toml
//! schema = "run.v2"
//! experiment = "accept"
//! mode = "failure_free"            # failure_free | long_horizon | event_conditioned
//! rep = 0
//! split = "selection"
//! seed_base = 20261201
//! provider = "providers/aws.toml"
//! zone = "us-east-1a"
//!
//! [engine]
//! model = "catalog/models/llama-3.1-8b-instruct.toml"
//! hardware = "h100"                # "auto" | IL catalog name | path to an IL hardware TOML (*.toml)
//! kv_blocks = 6000
//! spec = "…/llama3.1_8b_h100_vllm_tp1_kv64.bin"   # optional (aisim feature); absent = IL roofline
//! systems = "…/systems"
//! [engine.scheduler]                # IL SchedulerConfig
//! [engine.router]                   # optional; default kv_aware (entry) / kv_aware_decode (decode)
//! # policy = "spotweave"            # also defaults the P/D decode router to spotweave
//! # [engine.decode_router], kv_link_bw: P/D only (see below)
//!
//! [workload]
//! file = "data/workloads/x.jsonl"
//! form = "request"
//! composition = { op = "replay" }
//! # closed loop at a fixed client count (session form only; schemas §5):
//! #   form = "session", composition = { op = "sessions", horizon_s = … } (no rate),
//! #   fixed_concurrency = N   # N client slots, each restarting a session when its last ends
//!
//! [windows]
//! t_warm_s = 0
//! t_end_s = 600
//!
//! [[slo]]
//! name = "interactive"
//! ttft = { a_s = 1.0, b_s_per_input_token = 2e-5 }
//! tpot_max_s = 0.1
//! max_gap_g_s = 2.0
//!
//! [timeouts]
//! t_abandon_s = 120
//! t_gap_s = 30
//!
//! [candidate]
//! policy = "drain"                 # or give [policy] name (below); both must agree
//! replace_at = "kill"              # drain / replay / migration / overprovision_fallback: "kill" (default) | "notice"
//! variant = "fp8dyn"               # optional: planner registry engine variant (omitted = default)
//! scheduler_profile = "kv_derived"  # optional: omitted = vllm_default
//!
//! [policy]                         # optional; decode migration (docs/design/migration.md §4)
//! # detect_s = 0.0                 # any policy: router detection delay of zero-lead kills of
//! #                                #   legacy roles, s, finite >= 0 (arch §8.9); 0 = immediate
//! name = "migrate_all"             # | "jit_hybrid" | "admission_hybrid" | "oracle_admission"
//! max_concurrent_migrations_per_source = 1   # or "inf"
//! migration_mode = "stop_and_copy" # | "two_phase"
//! migration_setup_s = 0.005
//! safety_s = 1.0
//! p_finish = 0.5
//! replan_s = 2.0                   # jit/admission/oracle: periodic re-plan, s ("inf" = events only)
//! lambda = 0.0                     # admission_hybrid / oracle_admission: λ ("inf" = pure work)
//! survival_seed_base = 20261201    # output-length survival fit draw (default seed_base)
//! [candidate.aggregated]
//! instance_type = "p5.48xlarge"
//! tp = 1
//! replicas = 8
//! spot_fraction = 1.0
//! standby = 0
//!
//! [lifecycle]
//! pending_s = 0                    # launch request -> running (Pending, unbilled); default 0
//! boot_s = 120
//! init_s = 90
//! promotion_latency_s = 30
//! standby_weights_resident = true
//!
//! [network]
//! weight_source = { per_client_gbps = "catalog", aggregate_gbps = "inf" }   # the default; below
//! deser_gbps = 34.4                # host cap on an instance's deser rate (4.3 GB/s)
//! deser_gbps_per_gpu = "auto"      # or Gbps; auto = deser_gbps × 1.1/4.3 (8.8 at the default)
//! deser_scope = "per_gpu"          # | "per_instance" (sensitivity: deser_gbps per instance)
//! parallel_streams = "auto"        # or an integer; auto = ceil(model GB / 4); per-flow cap =
//!                                  # catalog single_flow_gbps.ip × streams
//! loader = "streaming"             # | "download_then_deser"
//! burst_s = "catalog"              # or seconds: burstable NICs run at burst_gbps this long
//! transport_efficiency = 1.0       # scales every network capacity
//! sharing = "max_min"              # | "weighted" | "strict_priority" | "edf_within_class"
//! class_weights = { handoff = 1, rec = 1, wl = 1, offload = 1 }      # the defaults (weighted)
//! class_priority = { handoff = 0, rec = 1, wl = 2, offload = 3 }     # the defaults (lower first)
//! handoff_flow_cap = "protocol"    # | "none": hand-off + rec flows capped per flow (realistic default;
//!                                  #   "none" only for the IL bit-identity regression / ablations)
//! handoff_protocol = "auto"        # P/D: "auto" | "ip" | "rdma" | "off" (see below)
//! pp_hop_latency_us = 100          # PP activation hop fixed latency λ_hop, µs [U, swept]; default
//!                                  #   100 (ENA/sockets) or 30 (EFA, catalog RDMA sub-cap)
//! pp_hop_streams = 16              # NCCL sockets per PP hop (per-hop cap = single-flow × streams
//!                                  #   × TP); default 16 = NCCL's AWS socket default [U, swept]
//!
//! [environment]
//! process = { name = "none" }       # failure-free; other processes below
//! victim = "fraction"               # fraction | count (spotlab_core::env)
//! availability = "windowed"         # windowed | always
//! notice = { lead_s = 120, p_zero = 0.0 }   # optional; overrides the provider [notice]
//! discount = 0.6
//!
//! [runs]
//! artifacts = { requests = "full", sessions = "none", flows = "none" }
//! ```
//!
//! ## `[engine]` per P/D role
//!
//! A P/D candidate may give `[engine.prefill]` and/or `[engine.decode]`, each with any of the
//! per-role keys `hardware`, `kv_blocks`, `spec`, `systems` and `[engine.<role>.scheduler]`. A key
//! given there overrides `[engine]`'s for that role; scheduler keys merge one by one into
//! `[engine.scheduler]`. Without the subtables `[engine]` applies to every role (backward
//! compatible). A role's `memory` table replaces the entire common memory table.
//! `model`, `router`, `decode_router` and `kv_link_bw` stay in `[engine]` (one model;
//! KV hand-off bytes follow IL's P/D path). Both roles must end with the same KV block size (one
//! memory graph). A role that changes `hardware` should also set its own `spec` (a spec is
//! inherited like any other key). Either every role has `spec` + `systems` or none (roofline).
//! Subtables with an aggregated candidate are an error.
//!
//! ```toml
//! [engine]
//! model = "catalog/models/llama-3.1-8b-instruct.toml"
//! hardware = "auto"
//! kv_blocks = 6000
//! [engine.scheduler]
//! max_num_batched_tokens = 8192
//! max_num_seqs = 64
//! block_size = 64
//! [engine.prefill]                  # p5.48xlarge (H100) prefill
//! spec = "…/llama3.1_8b_h100_vllm_tp1_kv64.bin"
//! [engine.decode]                   # p5en.48xlarge (H200) decode, more KV, larger batches
//! kv_blocks = 12000
//! spec = "…/llama3.1_8b_h200_vllm_tp1_kv64.bin"
//! scheduler = { max_num_seqs = 256 }
//! ```
//!
//! ## `[engine].hardware`
//!
//! * an IL catalog name (`"h100"`, `"h200"`, `"l40s"`, `"rtx-pro-6000"`, …) or a path ending in
//!   `.toml` to an IL `HardwareConfig` file: used as is; its `gpus_per_node` must equal the
//!   instance type's GPUs (IL nodes are instances).
//! * `"auto"`: derived per role from the provider catalog entry of the role's instance type —
//!   `gpus` (= `gpus_per_node`), `hbm_gib_per_gpu` (HBM capacity, GiB), `intra_node` (NVLink:
//!   the IL entry's scale-up fabric; PCIe: the IL entry's GPU→PCIe link bandwidth, no
//!   in-network reduction), and the NIC (scale-out and the GPU→network `nic` link at each GPU's
//!   share of the sustained NIC total, RDMA sub-cap for scale-out if given, × transport
//!   efficiency) — plus the GPU compute spec (FLOP rates, memory bandwidth, latencies, host
//!   memory stores) from IL's catalog by GPU name (`h100_sxm` → `h100`, `h200_sxm` → `h200`,
//!   `l40s` → `l40s`, `rtx_pro_6000_server` → `rtx-pro-6000`). So every g6e (1/4/8 GPU) and
//!   g7e (1/2/4/8 GPU) shape runs without a hand-written hardware TOML.
//!
//! For every hardware choice the driver adds the instance's node-shared NIC from the catalog
//! (total, IP / RDMA sub-caps, burst; arch §8.6). The manifest's `components.engine` lists each
//! role's resolved engine (hardware spec, IL hardware name, GPUs per node, HBM bytes, KV
//! blocks, AISim spec, block size).
//!
//! ## `[network].sharing` (patch 7, design migration.md §5)
//!
//! Every flow has a class: P/D hand-offs `handoff`, recovery traffic (`rec:` driver flows,
//! migrations) `rec`, weight loads (`wl:` and other driver flows) `wl`, tier promotions and
//! writes `offload`.
//!
//! * `max_min` (default): per-flow max-min fairness, bit-identical to the pre-patch-7 allocator.
//! * `weighted`: ETS-like. Each node-NIC edge is split into per-class virtual capacities
//!   `w_c/Σw × C` (Σ over all four classes; non-NIC edges shared), then the residual is shared
//!   max-min across classes. Work-conserving, starvation-free. `class_weights` (default all 1).
//! * `strict_priority`: classes filled one after another in `class_priority` order (lower
//!   first; default handoff 0, rec 1, wl 2, offload 3), max-min within a class. May starve;
//!   `starved_s` per class is reported.
//! * `edf_within_class`: classes in `class_priority` order; inside a class, flows take all they
//!   can in (`deadline_t`, id) order (no deadline = +∞). Hand-offs leaving a noticed instance
//!   carry its kill deadline.
//!
//! `handoff_flow_cap = "protocol"` (default) applies the per-flow cap that `handoff_protocol`
//! resolves (patch 15: the protocol's catalog single-flow limit; see the manifest's
//! `components.handoff`) to hand-offs over the NICs, migration `rec` flows and
//! `Ctx::flow_estimate_s`. `"none"` (IL bit-identity regression / ablations only) leaves them
//! uncapped per flow (they still cross the NICs per `handoff_protocol`).
//!
//! flows.jsonl gains `class`, `deadline_t`, `deadline_met`, `slack_at_completion` and
//! `slowdown` (actual ÷ alone-on-path at submission); summary.json gains `flows_by_class`
//! {`nic_seconds`, `starved_s`, `mean_slowdown`} per class.
//!
//! ## `[network].weight_source`
//!
//! ```toml
//! weight_source = { per_client_gbps = "catalog",   # number | "catalog" (default)
//!                   aggregate_gbps = "inf" }        # number | "inf" (default)
//! ```
//!
//! * `per_client_gbps`: cap on each instance's weight-load (`wl:`) flow. `"catalog"` reads the
//!   instance type's optional provider-catalog `weight_source_gbps`, else 48 Gbps
//!   ([`DEFAULT_WEIGHT_SOURCE_GBPS`]). Deserialization (host → GPU): each GPU's shard loads in
//!   its own vLLM worker process, so an instance with n = replicas per instance (k) × TP GPUs
//!   loading deserializes at D = min(`deser_gbps`, n × `deser_gbps_per_gpu`)
//!   (`deser_scope = "per_instance"`: D = `deser_gbps`), and moves k full copies (one per
//!   replica). With `loader = "streaming"` every replica's process fetches its own copy: k
//!   `wl:` flows per instance, each capped at min(per-client ÷ k, catalog `single_flow_gbps.ip`
//!   × parallel streams, D ÷ k); with `"download_then_deser"` one flow per instance (shared
//!   local cache), capped at min(per-client, single-flow × streams), then k · bytes / D.
//!   Network terms (per-client, single-flow) are × transport efficiency, the deser rate is
//!   not; the node NIC's total and IP sub-cap edges bound the flows further.
//! * `aggregate_gbps`: capacity of one shared store edge every `wl:` flow crosses. `"inf"` = no
//!   shared bottleneck (S3-like object store); a number models a provisioned shared store
//!   (FSx / EFS / NFS / registry), so concurrent replacements contend.
//!
//! The manifest's `components.weight_load` gives per role `per_client_bytes_per_s`,
//! `per_client_from` (`"config"` | `"catalog"` | `"default"`), `aggregate_bytes_per_s` (null =
//! `"inf"`) and `flow_cap_bytes_per_s`.
//!
//! ## `[network].handoff_protocol` (P/D KV hand-offs over the instance NICs)
//!
//! With a P/D candidate and `handoff_protocol` other than `"off"`, every KV hand-off between two
//! instances crosses the source instance's NIC egress (the protocol's sub-cap edge and the total
//! edge), the network core (`[engine].kv_link_bw` if given, else non-blocking) and the
//! destination's NIC ingress (sub-cap and total) — IL `[memory.nic] handoff_protocol` (patch 4)
//! — so hand-offs share those edges max-min with each other and with weight-load (`wl:`) flows
//! of the same instances. Hand-offs between GPUs of one instance stay on the node's links (IL
//! pools never share a node today, so P/D hand-offs always cross instances).
//!
//! * `"auto"` (default): `"rdma"` when every role's instance type has an RDMA sub-cap
//!   (`nic_protocol_cap_gbps.rdma`, i.e. EFA) in the provider catalog, else `"ip"`.
//! * `"ip"` / `"rdma"`: that protocol. A NIC whose catalog entry gives no sub-caps gets both at
//!   the NIC total (so they bind only through the total).
//! * `"off"`: hand-offs keep IL's template-link route (GPU → `nic` link → core), as before.
//!
//! Per-flow cap of one hand-off (IL patch 15 `[memory.nic] handoff_flow_cap`), × transport
//! efficiency: min over the two roles of `streams × per-stream limit`, where `streams` = the
//! role's TP (each TP rank moves its KV shard on its own connection / NIC rail) and the
//! per-stream limit is
//!
//! * `ip`: the catalog `single_flow_gbps.ip` (EC2: 5 Gbps per flow outside a cluster placement
//!   group — the conservative default; placement groups / ENA Express are not modeled here);
//!   none if the catalog has no IP single-flow limit;
//! * `rdma`: the catalog `single_flow_gbps.rdma` (p5.48xlarge: 400 Gbps = one EFA rail per
//!   GPU), else the per-GPU share of the RDMA sub-cap (or NIC total) — arch §8.6 "RDMA transfers
//!   are capped at the per-GPU share".
//!
//! Decode migrations (`rec` flows, IL patch 8) take the same route and per-flow cap: in a P/D
//! candidate the hand-off protocol; in an aggregated candidate whose policy migrates, the
//! protocol the same rule resolves (IL `[memory.nic] migration_protocol`), so migrations
//! contend with weight loads on both NICs (review H2).
//!
//! The manifest's `components.handoff` records `requested`, `resolved` (`null` = off), `why`,
//! `migration` (aggregated migrating candidates: `resolved`, `why`),
//! `flow_cap_bytes_per_s` and per role the protocol's sub-cap, per-stream limit (and its
//! source) and streams. With `[runs].artifacts.flows = "full"`, flows.jsonl also holds one line
//! per hand-off flow (class `"handoff"`; see `record.rs`).
//!
//! ## `spotlab-refstats`
//!
//! `spotlab-refstats <run.toml> --horizon-s <H> --replace-delay-s <D> --out <stats.json>` runs
//! `spotlab_core::env::reference_stats` (environment only) on this file's environment process,
//! victim model and warm-start fleet slots (as `spotlab-run` builds them) and writes
//! `{ "schema": "refstats.v1", "run_config_hash", "horizon_s", "replace_delay_s",
//! "fleet": [{ "pool", "key_ns", "slot" }], "r_k_per_s": { "1": … }, "age_at_kill_s": [...],
//! "realized_h_per_instance_day": { "<pool>": … } }`; `run_config_hash` is the manifest
//! `run_id` of the same file. See `src/bin/spotlab-refstats.rs`.
//!
//! ## `[environment]` processes (spotlab_core::env)
//!
//! Every process is instantiated over the run's `pool_universe` and keyed only by the rep seed,
//! so candidates with the same `[environment]` see identical pool events (CRN, schemas §2.3).
//! Keys belonging to a process other than the configured one are an error.
//!
//! ```toml
//! # Trace replay (TraceReplay). pool_map keys: a pool as written in the file, or a meta
//! # pool_map source key; values: simulated pools (must be in the pool universe).
//! process = { name = "trace", file = "data/env/skypilot_us-west-2c_R1_indep.jsonl",
//!             pool_map = { "skypilot:p3.2xlarge|us-west-2c" = "p5.48xlarge|us-west-2c|spot" },
//!             semantics = "R1", binning = "indep",   # optional: checked against the meta
//!             t_offset_s = 0.0 }                      # optional: replay [t_offset, …) at t − t_offset
//! # several files (at most one per simulated pool):
//! # process = { name = "trace", files = [ { file = "…", pool_map = { … } }, … ] }
//!
//! # Default model (RegimeCompound, arch §12.3) from an env.fit.v2 file plus overrides.
//! process = { name = "regime_compound_k2", fit = "data/env/fit_pooled.json" }
//! h_per_instance_day = 1.0          # every spot pool; default: the fit's h estimate
//! h_by_pool = { "p5.48xlarge|us-west-2c|spot" = 3.0 }    # optional per-pool overrides
//! shape = { pi_t = 0.1, kappa = 8.0, tau_t_s = 1100, sev_mean = 0.3,
//!           sev_c = { mean = 0.3, conc = 4 }, sev_t = { mean = 0.5, conc = 2 } }   # all optional
//! regime_chain = "independent"      # independent | shared
//! rho = 0.0                         # number | "max" | { "<pool>" = ρ }
//! market_h_per_instance_day = 2.0   # optional; default the largest spot-pool h
//! shock_severity_shared = false
//! per_type_hazard_ratio = { mode = "equal" }   # only "equal"; resolve ratios into h_by_pool
//!
//! # One injected k-victim shock (EventConditioned, arch §6.4); the paired base arm is
//! # process = "none" with the same seed_base / rep.
//! process = { name = "event_conditioned", k = 2, j = 0,
//!             t0_s = 3600.0,        # optional; default ec_t0(rep_seed, k, j, t_warm_s, t_end_s)
//!             composition = { "p5.48xlarge|us-west-2c|spot" = 2 },   # optional, see below
//!             age_file = "data/env/ref_stats.json" }   # or age_samples_s = [...]: victim refund ages
//! # Composition default: drawn (keyed "ec_victims", per (k, j)) from the age_file's
//! # compositions_by_k (spotlab-refstats' observed shock-cluster compositions); without them,
//! # k in the fleet's only spot pool (more than one spot pool is an error). A pool with fewer
//! # warm-start fleet slots than its victims is an error. The manifest records composition_from
//! # ("config" | "refstats" | "single_spot_pool").
//! # Both arms may carry [pair] (pair_id, arm, k, t0_index, t0_s, h_rec_s) for the manifest.
//!
//! # Test only: inline env.pool_events.v2 events.
//! process = { name = "scripted", events = [ { event_id = 5, t_s = 20.0, pool = "…", severity = { kind = "fraction", value = 1.0 } } ] }
//!
//! # availability = "windowed" (Windowed): windows end at t_s + the nominal notice lead + d and
//! # start at t_s (availability_window_start = "event", default) or t_s + lead ("kill").
//! availability_window_start = "event"
//! unavailable = { from_fit = true }   # duration for unavailable_s = null: the regime fit's
//!                                     # params.unavailable, or { samples_s = [...] }; absent = none
//! launch = { spot = { p_available = 1.0, delay_s = 0.0, retry_s = 60.0 },
//!            on_demand = { p_available = 1.0, delay_s = 0.0, retry_s = 60.0 },
//!            respect_cap = true }     # optional; this is the default
//! # Episode windows (docs/design/availability.md §4.1) instead of from_fit / samples_s:
//! # the env.availability.v3 file is read once, its SHA-256 checked, and that buffer parsed.
//! unavailable = { params = "<abs>/params_v3.json", params_sha256 = "<64 hex>", scale = 1.0 }
//! #   overrides (default: the file's `defaults`): trigger = "reference_loss" | "every_event" |
//! #   "auto" (trace replay -> every_event, else reference_loss), n_ref, overlap = "no_extend",
//! #   duration = "empirical" | "lognormal", parameter_set (one set for every spot pool),
//! #   shock_coupled; probe_s = 180.0 (finite, >= 1.0) | "oracle"
//! # launch.on_demand.in_spot_window = { p_available = 0.0 }   # V1-od (keys of on_demand optional)
//!
//! [policy]                         # overprovision_fallback only (availability.md §3.5.3, §4.4)
//! rebalance = "spothedge"          # "none" (default)
//! rebalance_probe_s = 180.0        # finite, >= 1.0
//! rebalance_cooldown_s = 0.0       # finite, >= 0
//! rebalance_budget_frac = 0.1      # (0, 1]
//! rebalance_drain_timeout_s = 600.0  # finite, >= 1.0
//! od_fallback = true
//!
//! [outputs]                        # optional outputs (availability.md §5); absent = legacy
//! fleet_mix = true
//! policy_notes = true
//! event_digest = true
//! subwindow_s = 21600.0            # finite, > 0
//! ```
//!
//! The manifest's `components.process` records the resolved process (files and event counts,
//! the regime spec, the injected event) and `declared_hazard_per_instance_day` per universe pool
//! (trace: the meta reference-fleet hazard; regime: the fully-exposed h; null when undeclared).

#[path = "cp_support.rs"]
pub mod cp_support;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use inference_lab::kv_cache::{FlowClass, SharingMode, SharingPolicy};
use inference_lab::config::{MemoryConfig, MemoryPolicies, RouterConfig};
use serde::Deserialize;
use spotlab_core::env::{LaunchParams, RegimeChainMode, ShapeOverrides};
use spotlab_core::{PoolEvent, Role};

mod identity;
mod multizone;
pub use identity::{
    calib_key, identify, matched_fleet_key, ContentCache, InputRef, MarketEntry, Resolved,
    ResolvedRun, RunIdentity,
};
pub use multizone::{
    AssignPolicy, CalibProtocol, InterZoneConfig, InterZoneLink, LaunchPolicy, MigrationScope,
    PlacementConfig, RegionCoupling, RegionalOutageConfig, RegionalOutageStart, WeightStoreMode,
};
pub(super) use identity::RunSetup;
#[cfg(test)]
pub(in crate::driver) use identity::without_zero_detect;

pub const RUN_SCHEMA: &str = "run.v2";

fn inf() -> f64 {
    f64::INFINITY
}
fn one() -> u32 {
    1
}
fn d_t_sess_max() -> f64 {
    3600.0
}
fn d_max_tail() -> f64 {
    7.0 * 86400.0
}
fn d_selection() -> String {
    "selection".into()
}
fn d_true() -> bool {
    true
}

/// A whole `run.v2` file.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunConfig {
    #[serde(skip)]
    pub(crate) input_refs: BTreeMap<String, InputRef>,
    pub schema: String,
    pub experiment: String,
    #[serde(default = "d_mode")]
    pub mode: String,
    #[serde(default)]
    pub rep: u64,
    #[serde(default = "d_selection")]
    pub split: String,
    #[serde(default)]
    pub seed_base: u64,
    pub provider: PathBuf,
    pub pricing: Option<PricingConfig>,
    pub t0_utc: Option<String>,
    pub zone: String,
    /// Multi-zone placement (`run.v3` only; `docs/design/multizone.md` §2.1, A.0).
    #[serde(default)]
    pub placement: Option<PlacementConfig>,
    /// Sorted set of every pool any candidate of the experiment can use (schemas §2.3). Empty =
    /// the pools of this run's candidate (spot and on-demand of each role's type).
    #[serde(default)]
    pub pool_universe: Vec<String>,
    pub engine: EngineConfig,
    pub workload: WorkloadConfig,
    pub windows: Windows,
    #[serde(default)]
    pub slo: Vec<SloConfig>,
    #[serde(default)]
    pub timeouts: Timeouts,
    pub candidate: CandidateConfig,
    /// `[policy]`: policy name and parameters (IL patch 8 migration policies).
    #[serde(default)]
    pub policy: PolicySection,
    #[serde(default)]
    pub lifecycle: Lifecycle,
    #[serde(default)]
    pub network: Network,
    #[serde(default)]
    pub environment: EnvironmentConfig,
    #[serde(default)]
    pub runs: Runs,
    /// `[outputs]`: optional availability outputs (availability.md §4.4).
    #[serde(default)]
    pub outputs: OutputsSection,
    /// Event-conditioned runs: the pair this arm belongs to (manifest `pair`, schemas §6.2).
    #[serde(default)]
    pub pair: Option<PairConfig>,
    /// SPOTLAB: patch 16 (spec). Per-role extras, keyed by role name (`aggregated` / `prefill`
    /// / `decode`): `[roles.<role>.spec]` (docs/design/specdec.md §3.1).
    #[serde(default)]
    pub roles: BTreeMap<String, RoleExtras>,
}

/// Resolved spot price policy. Paths here are the checked InputRefs lowered by the v3 loader.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
#[serde(tag = "model", rename_all = "snake_case", deny_unknown_fields)]
pub enum PricingConfig {
    Discount,
    PoolConstant {
        spot_usd_per_hour: BTreeMap<String, f64>,
        #[serde(default = "default_price_stat")]
        stat: PriceStat,
        #[serde(skip_serializing_if = "Option::is_none")]
        window_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        quantize: Option<spotlab_core::provider::PriceClock>,
        #[serde(skip_serializing_if = "Option::is_none")]
        rows: Option<PathBuf>,
        #[serde(skip_serializing_if = "Option::is_none")]
        meta: Option<PathBuf>,
        #[serde(skip_serializing_if = "Option::is_none")]
        coverage: Option<PathBuf>,
    },
    Trace {
        #[serde(skip_serializing_if = "Option::is_none")]
        window_id: Option<String>,
        rows: PathBuf,
        meta: PathBuf,
        coverage: PathBuf,
        quantize: spotlab_core::provider::PriceClock,
    },
}

#[derive(Debug, Clone, Copy, Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PriceStat {
    DurationWeightedMean,
    Median,
}

fn default_price_stat() -> PriceStat {
    PriceStat::DurationWeightedMean
}

/// `[roles.<role>]`.
#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct RoleExtras {
    #[serde(default)]
    pub spec: Option<SpecRole>,
    /// SPOTLAB: PP. `[roles.<role>.pp]` of a configured PP role with width > 1: the stage
    /// layout inputs and the planner's resolved values (docs/schemas.md §6.1), recomputed and
    /// checked at build (pp.md §4, §6.1).
    #[serde(default)]
    pub pp: Option<inference_lab::config::PpRoleTable>,
}

/// Conditional acceptance per draft position: one rate for every position (IL `Constant`,
/// expanded to per-position) or a list (zero-filled / truncated to `nextn`).
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum SpecAcceptance {
    Constant(f64),
    PerPosition(Vec<f64>),
}

/// AISim's default conditional acceptance rates (zero-filled to `nextn`).
pub const AISIM_DEFAULT_ACCEPTANCE: [f64; 2] = [0.85, 0.3];

/// `[roles.<role>.spec]`: fixed-width speculative decoding of one role (specdec.md §3).
///
/// ```toml
/// [roles.aggregated.spec]
/// method = "mtp"              # "mtp" | "eagle3" | "ngram"
/// nextn = 2                   # 1..=3
/// acceptance = [0.85, 0.3]    # conditional per position; default AISim's [0.85, 0.3, 0, …]
/// draft_checkpoint = "…"      # eagle3: the draft checkpoint id (part of the timing key)
/// drafter_kv = "counted"      # | "ignored" (exact-check runs): drafter KV/weights in capacity
/// ```
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SpecRole {
    pub method: String,
    pub nextn: u32,
    #[serde(default)]
    pub acceptance: Option<SpecAcceptance>,
    #[serde(default)]
    pub draft_checkpoint: Option<String>,
    #[serde(default = "d_counted")]
    pub drafter_kv: String,
}

fn d_counted() -> String {
    "counted".into()
}

impl SpecRole {
    /// Validate, and map to IL: `SpeculativeConfig { gamma: nextn, acceptance: PerPosition{a},
    /// policy: Fixed, drafter: None, measured_cost: None }` plus the lookahead KV slots (`nextn`
    /// for drafters with their own forward, 0 for n-gram).
    pub fn to_il(&self) -> Result<(inference_lab::config::SpeculativeConfig, u32), String> {
        use inference_lab::config::{AcceptanceModel, GammaPolicy, SpeculativeConfig};
        let lookahead = match self.method.as_str() {
            "mtp" => self.nextn,
            "eagle3" => {
                if self.draft_checkpoint.is_none() {
                    return Err("spec method \"eagle3\" needs draft_checkpoint".into());
                }
                self.nextn
            }
            "ngram" => 0,
            m => return Err(format!("spec method {m:?}: \"mtp\" | \"eagle3\" | \"ngram\"")),
        };
        if !(1..=3).contains(&self.nextn) {
            return Err(format!("spec nextn {} outside 1..=3", self.nextn));
        }
        if !matches!(self.drafter_kv.as_str(), "counted" | "ignored") {
            return Err(format!(
                "spec drafter_kv {:?}: \"counted\" | \"ignored\"",
                self.drafter_kv
            ));
        }
        let n = self.nextn as usize;
        let mut a: Vec<f64> = match &self.acceptance {
            None => AISIM_DEFAULT_ACCEPTANCE.to_vec(),
            Some(SpecAcceptance::Constant(x)) => vec![*x; n],
            Some(SpecAcceptance::PerPosition(v)) => v.clone(),
        };
        if a.iter().any(|x| !(0.0..=1.0).contains(x)) {
            return Err(format!("spec acceptance {a:?} outside [0, 1]"));
        }
        a.resize(n, 0.0);
        Ok((
            SpeculativeConfig {
                gamma: self.nextn,
                acceptance: AcceptanceModel::PerPosition { a },
                policy: GammaPolicy::Fixed,
                measured_cost: None,
                switch: Default::default(),
                drafter: None,
            },
            lookahead,
        ))
    }
}

/// `[pair]`: identity of an event-conditioned arm. Every key is optional; missing ones are
/// derived from the run (see [`super::build::pair_block`]).
#[derive(Debug, Clone, Deserialize, Default, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct PairConfig {
    #[serde(default)]
    pub pair_id: Option<String>,
    /// `"base"` | `"event"`.
    #[serde(default)]
    pub arm: Option<String>,
    #[serde(default)]
    pub k: Option<u32>,
    #[serde(default)]
    pub t0_index: Option<u32>,
    #[serde(default)]
    pub t0_s: Option<f64>,
    /// Pre-registered recovery horizon: `recovery_end_s = t0_s + h_rec_s`.
    #[serde(default)]
    pub h_rec_s: Option<f64>,
}

fn d_mode() -> String {
    "failure_free".into()
}

/// IL-specific engine configuration. `hardware`, `kv_blocks`, `spec`, `systems`, `scheduler`
/// and `memory` may be overridden by `[engine.prefill]` / `[engine.decode]`.
/// [`EngineConfig::for_role`] resolves these settings into a [`RoleEngine`].
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineConfig {
    #[serde(skip)]
    hardware_ref: Option<&'static str>,
    /// IL `ModelSpec` TOML (one model for every role).
    pub model: PathBuf,
    /// `"auto"` (derived from the provider catalog), an IL hardware catalog name, or a path to
    /// an IL `HardwareConfig` TOML (ends in `.toml`).
    #[serde(default)]
    pub hardware: Option<String>,
    /// KV capacity per replica, in scheduler blocks.
    #[serde(default)]
    pub kv_blocks: Option<u64>,
    /// Compiled AISim spec; absent = IL's roofline (labeled, for bounds and tests only).
    #[serde(default)]
    pub spec: Option<PathBuf>,
    #[serde(default)]
    pub systems: Option<PathBuf>,
    /// IL `SchedulerConfig` keys (parsed per role after merging `[engine.<role>.scheduler]`).
    #[serde(default)]
    pub scheduler: Option<toml::Table>,
    /// Selects the configured hardware's KV tiers and cache movement policies.
    #[serde(default)]
    pub memory: Option<MemoryConfig>,
    /// Entry-pool router; default `kv_aware` (arch §8.3).
    #[serde(default)]
    pub router: Option<RouterConfig>,
    /// Decode-pool router (P/D). Defaults to `spotweave` for a SpotWeave entry and
    /// to `kv_aware_decode` for other entry policies.
    #[serde(default)]
    pub decode_router: Option<RouterConfig>,
    /// P/D: capacity of the network core between pools, bytes/s.
    #[serde(default)]
    pub kv_link_bw: Option<f64>,
    /// P/D hand-off connector: `"nixl"` (default at every `P`) or
    /// `"first_token_with_kv"` (SGLang / Dynamo opt-in).
    #[serde(default)]
    pub handoff_connector: Option<inference_lab::kv_cache::HandoffConnector>,
    /// P/D: prefill-role overrides of the per-role keys.
    #[serde(default)]
    pub prefill: Option<EnginePins>,
    /// P/D: decode-role overrides of the per-role keys.
    #[serde(default)]
    pub decode: Option<EnginePins>,
}

/// `[engine.prefill]` / `[engine.decode]`: the per-role keys of `[engine]`. A key given here
/// overrides `[engine]`'s; `scheduler` keys merge key by key into `[engine.scheduler]`.
#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct EnginePins {
    #[serde(skip)]
    hardware_ref: Option<&'static str>,
    #[serde(default)]
    pub hardware: Option<String>,
    #[serde(default)]
    pub kv_blocks: Option<u64>,
    #[serde(default)]
    pub spec: Option<PathBuf>,
    #[serde(default)]
    pub systems: Option<PathBuf>,
    #[serde(default)]
    pub scheduler: Option<toml::Table>,
    /// Replaces `[engine.memory]` for this role, including with an empty table.
    #[serde(default)]
    pub memory: Option<MemoryConfig>,
}

/// The effective engine of one role.
#[derive(Debug, Clone)]
pub struct RoleEngine {
    pub hardware: String,
    pub(crate) hardware_ref: Option<&'static str>,
    pub kv_blocks: u64,
    pub spec: Option<PathBuf>,
    pub systems: Option<PathBuf>,
    pub scheduler: inference_lab::config::SchedulerConfig,
    pub memory: MemoryConfig,
}

impl RoleEngine {
    pub(super) fn hardware_is_file(&self) -> bool {
        self.hardware_ref.is_some() || self.hardware.ends_with(".toml")
    }

    pub(super) fn memory_metadata(&self) -> Result<Option<serde_json::Value>, String> {
        let policies = self.memory.policies();
        if self.memory.is_empty()
            && self.memory.capacity.is_empty()
            && policies == MemoryPolicies::default()
        {
            return Ok(None);
        }
        Ok(Some(serde_json::json!({
            "tiers": self.memory.tiers,
            "capacity": identity::typed(&self.memory.capacity, "engine.memory.capacity")?,
            "policies": identity::typed(policies, "engine.memory.policies")?,
        })))
    }
}

impl EngineConfig {
    pub(crate) fn entry_router(&self) -> RouterConfig {
        self.router.clone().unwrap_or(RouterConfig::KvAware { load_weight: 1.0 })
    }

    pub(crate) fn decode_router(&self) -> RouterConfig {
        self.decode_router.clone().unwrap_or_else(|| match &self.router {
            Some(RouterConfig::SpotWeave {}) => RouterConfig::SpotWeave {},
            // Weight 1: a token of the decoder's KV load against a token of transfer
            // (inference-lab's default).
            _ => RouterConfig::KvAwareDecode { load_weight: 1.0 },
        })
    }

    /// Effective P/D hand-off connector (`Nixl` default at every `P`;
    /// `FirstTokenWithKv` is the SGLang / Dynamo opt-in).
    pub fn handoff_connector(&self) -> inference_lab::kv_cache::HandoffConnector {
        self.handoff_connector.unwrap_or_default()
    }

    /// The effective engine of `role`. Role keys override common keys and scheduler keys merge
    /// one by one. P/D role tables require a P/D candidate.
    pub fn for_role(&self, role: Role) -> Result<RoleEngine, String> {
        let pins = match role {
            Role::Aggregated => {
                if self.prefill.is_some() || self.decode.is_some() {
                    return Err("[engine.prefill] / [engine.decode] need a P/D candidate".into());
                }
                None
            }
            Role::Prefill => self.prefill.as_ref(),
            Role::Decode => self.decode.as_ref(),
        };
        let empty = EnginePins::default();
        let pins = pins.unwrap_or(&empty);
        let (hardware, hardware_ref) = if pins.hardware.is_some() {
            (&pins.hardware, pins.hardware_ref)
        } else {
            (&self.hardware, self.hardware_ref)
        };
        let hardware = hardware.clone().ok_or_else(|| format!("[engine] role {role}: no hardware"))?;
        let kv_blocks = pins
            .kv_blocks
            .or(self.kv_blocks)
            .ok_or_else(|| format!("[engine] role {role}: no kv_blocks"))?;
        let mut sched = self.scheduler.clone().unwrap_or_default();
        for (k, v) in pins.scheduler.clone().unwrap_or_default() {
            sched.insert(k, v);
        }
        if sched.is_empty() {
            return Err(format!("[engine] role {role}: no [engine.scheduler]"));
        }
        let mut scheduler: inference_lab::config::SchedulerConfig = toml::Value::Table(sched)
            .try_into()
            .map_err(|e| format!("[engine] role {role} scheduler: {e}"))?;
        // Field checks on the knobs as written (an explicit `false` beside
        // `[scheduler.pipeline]` is refused), then one spelling per behaviour (run identity):
        // sync is unset, async carries its stop rule.
        scheduler.validate_async().map_err(|e| format!("[engine] role {role}: {e}"))?;
        scheduler.normalize_async();
        Ok(RoleEngine {
            hardware,
            hardware_ref,
            kv_blocks,
            spec: pins.spec.clone().or_else(|| self.spec.clone()),
            systems: pins.systems.clone().or_else(|| self.systems.clone()),
            scheduler,
            memory: pins
                .memory
                .as_ref()
                .or(self.memory.as_ref())
                .cloned()
                .unwrap_or_default(),
        })
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct WorkloadConfig {
    pub file: PathBuf,
    #[serde(default = "d_form")]
    pub form: String,
    #[serde(default)]
    pub composition: Composition,
    /// Session form, `op = "sessions"` without `rate`: N concurrent client slots, each starting
    /// a new session as soon as its previous one ends (schemas §5). Absent = rate/replay starts.
    #[serde(default)]
    pub fixed_concurrency: Option<u32>,
}

fn d_form() -> String {
    "request".into()
}

#[derive(Debug, Clone, Deserialize, Default, serde::Serialize)]
pub struct Composition {
    /// `replay` | `splice` (session `sessions`: not wired in spotlab-run yet).
    #[serde(default = "d_replay")]
    pub op: String,
    #[serde(default)]
    pub copies: Option<u32>,
    #[serde(default)]
    pub random_offset: Option<bool>,
    #[serde(default)]
    pub ns_mode: Option<String>,
    /// `sessions`: session start rate λ_s (1/s). `"calibrate"` must be resolved by the planner.
    #[serde(default)]
    pub rate: Option<toml::Value>,
    /// `sessions`: no session starts at or after this time (default: unbounded).
    #[serde(default)]
    pub horizon_s: Option<f64>,
}

fn d_replay() -> String {
    "replay".into()
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Windows {
    #[serde(default)]
    pub t_warm_s: f64,
    /// Numeric (the planner resolves `"auto"`).
    pub t_end_s: f64,
    #[serde(default = "d_t_sess_max")]
    pub t_sess_max_s: f64,
    /// Safety cap: the run stops at `t_end + max_tail_s` even if counted work is unresolved
    /// (that work is censored). Not part of `experiment.v2`.
    #[serde(default = "d_max_tail")]
    pub max_tail_s: f64,
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct SloConfig {
    pub name: String,
    pub ttft: TtftSlo,
    #[serde(default = "inf")]
    pub tpot_max_s: f64,
    #[serde(default = "inf")]
    pub max_gap_g_s: f64,
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct TtftSlo {
    pub a_s: f64,
    #[serde(default)]
    pub b_s_per_input_token: f64,
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Timeouts {
    #[serde(default = "inf")]
    pub t_abandon_s: f64,
    #[serde(default = "inf")]
    pub t_gap_s: f64,
    #[serde(default)]
    pub q_min: f64,
}

impl Default for Timeouts {
    fn default() -> Self {
        Timeouts {
            t_abandon_s: f64::INFINITY,
            t_gap_s: f64::INFINITY,
            q_min: 0.0,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateConfig {
    /// The policy name; may instead come from `[policy] name` (see [`RunConfig::policy_name`]).
    #[serde(default)]
    pub policy: String,
    #[serde(default)]
    pub pd_ratio: Option<String>,
    #[serde(default)]
    pub multi_instance: Option<String>,
    /// `drain` / `replay` / migration policies / `overprovision_fallback`: launch the
    /// replacement at the `"kill"` (default) or the `"notice"`.
    #[serde(default)]
    pub replace_at: Option<String>,
    /// Engine variant (planner registry `[models.<id>.variants.<name>]`, e.g. `"fp8dyn"`);
    /// identity only: the variant's model TOML is `[engine].model`. Omitted for the model's
    /// default variant, so existing candidate ids are unchanged (search-v3 §3.0).
    #[serde(default)]
    pub variant: Option<String>,
    /// Scheduler-limit profile: `"kv_derived"` (max_num_seqs capped by KV capacity); omitted for
    /// `vllm_default`. Identity only: the limits themselves are in `[engine.scheduler]`.
    #[serde(default)]
    pub scheduler_profile: Option<String>,
    #[serde(default)]
    pub aggregated: Option<RoleConfig>,
    #[serde(default)]
    pub prefill: Option<RoleConfig>,
    #[serde(default)]
    pub decode: Option<RoleConfig>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoleConfig {
    #[serde(skip)]
    pub(crate) market_mix: Option<Vec<MarketEntry>>,
    pub instance_type: String,
    #[serde(default = "one")]
    pub tp: u32,
    #[serde(default = "one")]
    pub ep: u32,
    /// Attention data-parallel over the `tp` ranks (IL `ParallelConfig`; patch 2b prices each
    /// rank from its own batch). The spec must be compiled with `attention_dp_size = tp`.
    #[serde(default)]
    pub dp_attention: bool,
    /// Overrides the candidate default for this role, including at width one.
    #[serde(default)]
    pub multi_instance: Option<String>,
    #[serde(default = "one")]
    pub pp: u32,
    /// Replicas (IL workers) of this role.
    pub replicas: u32,
    pub spot_fraction: f64,
    /// Standby instances.
    #[serde(default)]
    pub standby: u32,
    /// Market of standby instances (`spot` default).
    #[serde(default)]
    pub standby_market: Option<String>,
    /// Validation override (schemas §6.6 single-replica runs): replicas per instance, default
    /// GPUs / TP (arch §10.1 packing).
    #[serde(default)]
    pub replicas_per_instance: Option<u32>,
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Lifecycle {
    /// Provisioning delay from a launch request (or a scheduled `LaunchDecision::At`) to
    /// `running`: the instance is `Pending`, unbilled and not exposed to evictions.
    #[serde(default)]
    pub pending_s: f64,
    #[serde(default = "d_boot")]
    pub boot_s: f64,
    #[serde(default = "d_init")]
    pub init_s: f64,
    #[serde(default = "d_promo")]
    pub promotion_latency_s: f64,
    #[serde(default = "d_true")]
    pub standby_weights_resident: bool,
}

fn d_boot() -> f64 {
    120.0
}
fn d_init() -> f64 {
    90.0
}
fn d_promo() -> f64 {
    30.0
}

impl Default for Lifecycle {
    fn default() -> Self {
        Lifecycle {
            pending_s: 0.0,
            boot_s: d_boot(),
            init_s: d_init(),
            promotion_latency_s: d_promo(),
            standby_weights_resident: true,
        }
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Network {
    /// Weight source: per-client cap and optional shared-store aggregate (see [`WeightSource`]).
    #[serde(default)]
    pub weight_source: Option<WeightSource>,
    /// Host cap on an instance's aggregate deserialization (host → GPU) rate, Gbps: the most
    /// one node moves however many GPUs load (default 34.4 = 4.3 GB/s, vLLM safetensors on
    /// 8×H200; see [`DESER_CAL_HOST_CAP_GBYTES`]).
    #[serde(default = "d_deser")]
    pub deser_gbps: f64,
    /// Per-GPU deserialization rate, Gbps: vLLM loads each GPU's shard in its own worker
    /// process, so an instance with n GPUs loading moves min(`deser_gbps`, n × this). A number,
    /// or `"auto"` (default) = `deser_gbps` × [`DESER_CAL_PER_GPU_FRAC`] (the calibrated
    /// per-GPU : host-cap ratio, so a `deser_gbps` sensitivity scales both).
    #[serde(default)]
    pub deser_gbps_per_gpu: PerGpuDeser,
    /// `"per_gpu"` (default): instance deser rate = min(`deser_gbps`, GPUs loading ×
    /// per-GPU rate) | `"per_instance"` (sensitivity; the pre-fix model): every instance gets
    /// `deser_gbps` whatever its GPU count.
    #[serde(default = "d_deser_scope")]
    pub deser_scope: String,
    /// Parallel streams of a weight-load flow: an integer, or `"auto"` (default) =
    /// ceil(model GB / 4) (one stream per ~4 GB shard).
    #[serde(default = "d_streams")]
    pub parallel_streams: Streams,
    #[serde(default)]
    pub burst_s: Option<toml::Value>,
    #[serde(default = "d_eff")]
    pub transport_efficiency: f64,
    /// `"streaming"` (default; Run:ai Model Streamer: download overlaps the host→GPU copy and
    /// bypasses local disk, so each of the k vLLM processes on an instance fetches its own copy:
    /// k flows, each capped at the deserialization rate ÷ k, nothing follows) or
    /// `"download_then_deser"` (one fetch per instance into a shared local NVMe cache, then k
    /// deserializations: the sum).
    #[serde(default = "d_loader")]
    pub loader: String,
    /// SPOTLAB: patch 7. How flows share edges: `"max_min"` (default) | `"weighted"` |
    /// `"strict_priority"` | `"edf_within_class"` (design migration.md §5).
    #[serde(default = "d_sharing")]
    pub sharing: String,
    /// SPOTLAB: patch 7. `weighted`: per-class weights, keys `handoff` / `rec` / `wl` /
    /// `offload`; a class not given keeps weight 1.
    #[serde(default)]
    pub class_weights: BTreeMap<String, f64>,
    /// SPOTLAB: patch 7. `strict_priority` / `edf_within_class`: per-class priority, lower
    /// first; defaults handoff 0, rec 1, wl 2, offload 3.
    #[serde(default)]
    pub class_priority: BTreeMap<String, u32>,
    /// SPOTLAB: patch 7. `"protocol"` (default): the per-flow cap `handoff_protocol` resolves
    /// (patch 15: the protocol's catalog single-flow limit × streams × transport efficiency)
    /// binds hand-offs over the NICs, migration `rec` flows and `Ctx::flow_estimate_s` |
    /// `"none"` (regression / ablations): uncapped per flow.
    #[serde(default = "d_handoff_flow_cap")]
    pub handoff_flow_cap: String,
    /// P/D KV hand-offs between instances: `"auto"` (default; `"rdma"` when every role's
    /// instance type has an RDMA sub-cap in the provider catalog, else `"ip"`), `"ip"`, `"rdma"`
    /// (cross both instances' NICs on that protocol, with its per-flow cap), or `"off"` (IL's
    /// template-link route, the behavior before hand-offs crossed the NICs). An aggregated
    /// candidate has no hand-offs: when its policy migrates, the same rule resolves the protocol
    /// (and per-flow cap) its decode migrations take across both NICs; otherwise ignored.
    #[serde(default = "d_handoff_protocol")]
    pub handoff_protocol: String,
    /// SPOTLAB: PP. Fixed latency of one activation hop between PP stages, µs (pp.md §3.2:
    /// swept over ENA 100, EFA 30, EFA-GDR 15) [U]. Unset: 100 on the IP protocol, 30 on RDMA.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pp_hop_latency_us: Option<f64>,
    /// SPOTLAB: PP. NCCL sockets of one activation hop: its rate cap is the protocol's
    /// catalog single-flow limit × streams × TP (pp.md §3.2, §5.1). Unset: 16 [U].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pp_hop_streams: Option<u32>,
    /// Multi-zone inter-zone link & store/migration settings (`run.v3` only; `multizone.md` A.0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inter_zone: Option<InterZoneConfig>,
}

fn d_sharing() -> String {
    "max_min".into()
}

fn d_handoff_flow_cap() -> String {
    "protocol".into()
}

impl Network {
    /// SPOTLAB: patch 7. The flow-sharing policy of `sharing`, `class_weights` and
    /// `class_priority`.
    pub fn sharing_policy(&self) -> Result<SharingPolicy, String> {
        let mode = SharingMode::parse(&self.sharing).ok_or_else(|| {
            format!(
                "network.sharing {:?}: \"max_min\", \"weighted\", \"strict_priority\" or \
                 \"edf_within_class\"",
                self.sharing
            )
        })?;
        let class = |k: &str, key: &str| {
            FlowClass::parse(k).ok_or_else(|| {
                format!("network.{key}: unknown class {k:?} (handoff, rec, wl, offload)")
            })
        };
        let mut p = SharingPolicy {
            mode,
            ..SharingPolicy::default()
        };
        for (k, &w) in &self.class_weights {
            p.weights[class(k, "class_weights")?.idx()] = w;
        }
        for (k, &r) in &self.class_priority {
            p.priority[class(k, "class_priority")?.idx()] = r;
        }
        p.validate().map_err(|e| format!("network.class_weights: {e}"))?;
        Ok(p)
    }

    /// SPOTLAB: patch 7. Whether hand-off and `rec` flows get the protocol's per-flow cap.
    pub fn protocol_flow_cap(&self) -> Result<bool, String> {
        match self.handoff_flow_cap.as_str() {
            "none" => Ok(false),
            "protocol" => Ok(true),
            s => Err(format!(
                "network.handoff_flow_cap {s:?}: \"none\" or \"protocol\""
            )),
        }
    }
}

/// `[network].weight_source`: where replacement weights come from (arch §8.6 "Weight source").
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Default, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct WeightSource {
    /// Cap on each instance's weight-load flow: Gbps, or `"catalog"` (default) = the instance
    /// type's provider-catalog `weight_source_gbps`, else [`DEFAULT_WEIGHT_SOURCE_GBPS`].
    #[serde(default)]
    pub per_client_gbps: PerClient,
    /// Capacity of a shared store edge every `wl:` flow crosses: Gbps (FSx / EFS / NFS /
    /// self-hosted registry), or `"inf"` (default) = no shared edge (S3-like).
    #[serde(default)]
    pub aggregate_gbps: Aggregate,
}

/// Per-client weight-source throughput when the catalog has none (6 GB/s, the measured p5 /
/// g7e figure of `data/lifecycle/lifecycle_constants.json`).
pub const DEFAULT_WEIGHT_SOURCE_GBPS: f64 = 48.0;

/// `weight_source.per_client_gbps`.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PerClient {
    #[default]
    Catalog,
    Gbps(f64),
}

/// `weight_source.aggregate_gbps`.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Aggregate {
    #[default]
    Inf,
    Gbps(f64),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum NumOrStr {
    I(i64),
    N(f64),
    S(String),
}

fn positive(key: &str, x: f64) -> Result<f64, String> {
    if x.is_finite() && x > 0.0 {
        Ok(x)
    } else {
        Err(format!("{key} {x} must be finite and > 0"))
    }
}

impl<'de> Deserialize<'de> for PerClient {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let key = "weight_source.per_client_gbps";
        match NumOrStr::deserialize(d)? {
            NumOrStr::N(x) => positive(key, x).map(PerClient::Gbps),
            NumOrStr::I(x) => positive(key, x as f64).map(PerClient::Gbps),
            NumOrStr::S(s) if s == "catalog" => Ok(PerClient::Catalog),
            NumOrStr::S(s) => Err(format!("{key} {s:?}: a number or \"catalog\"")),
        }
        .map_err(serde::de::Error::custom)
    }
}

impl<'de> Deserialize<'de> for Aggregate {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let key = "weight_source.aggregate_gbps";
        match NumOrStr::deserialize(d)? {
            NumOrStr::N(x) if x == f64::INFINITY => Ok(Aggregate::Inf),
            NumOrStr::N(x) => positive(key, x).map(Aggregate::Gbps),
            NumOrStr::I(x) => positive(key, x as f64).map(Aggregate::Gbps),
            NumOrStr::S(s) if s == "inf" => Ok(Aggregate::Inf),
            NumOrStr::S(s) => Err(format!("{key} {s:?}: a number or \"inf\"")),
        }
        .map_err(serde::de::Error::custom)
    }
}

impl PerClient {
    /// Gbps for an instance type whose catalog entry gives `catalog_gbps`, and where it came
    /// from (`"config"`, `"catalog"`, `"default"`).
    pub fn resolve(self, catalog_gbps: Option<f64>) -> (f64, &'static str) {
        match (self, catalog_gbps) {
            (PerClient::Gbps(x), _) => (x, "config"),
            (PerClient::Catalog, Some(x)) => (x, "catalog"),
            (PerClient::Catalog, None) => (DEFAULT_WEIGHT_SOURCE_GBPS, "default"),
        }
    }
}

impl Aggregate {
    /// Gbps; `f64::INFINITY` for `"inf"`.
    pub fn gbps(self) -> f64 {
        match self {
            Aggregate::Inf => f64::INFINITY,
            Aggregate::Gbps(x) => x,
        }
    }
}

impl Network {
    /// The effective weight source (default: catalog per-client, no shared edge).
    pub fn weight_source(&self) -> WeightSource {
        self.weight_source.unwrap_or_default()
    }
}

/// `[network].parallel_streams`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Streams {
    Auto,
    N(u32),
}

impl<'de> Deserialize<'de> for Streams {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            N(u32),
            S(String),
        }
        match Raw::deserialize(d)? {
            Raw::N(0) => Err(serde::de::Error::custom("parallel_streams must be >= 1")),
            Raw::N(n) => Ok(Streams::N(n)),
            Raw::S(s) if s == "auto" => Ok(Streams::Auto),
            Raw::S(s) => Err(serde::de::Error::custom(format!(
                "parallel_streams {s:?}: an integer or \"auto\""
            ))),
        }
    }
}

impl Streams {
    /// Streams for a load of `bytes`: `Auto` = ceil(GB / 4), at least 1.
    pub fn resolve(self, bytes: u64) -> u32 {
        match self {
            Streams::N(n) => n,
            Streams::Auto => ((bytes as f64 / 1e9 / 4.0).ceil() as u32).max(1),
        }
    }
}

fn d_loader() -> String {
    "streaming".into()
}

fn d_handoff_protocol() -> String {
    "auto".into()
}

/// Deserialization calibration (vLLM 0.32-class default safetensors loader from local
/// storage; `data/lifecycle/lifecycle_constants.json` deser_GBps, InstantTensor source):
/// 1×H200 Qwen3-30B-A3B 57.4 s ≈ 1.1 GB/s; 8×H200 DeepSeek-R1 160 s ≈ 4.3 GB/s. A per-GPU
/// rate of 1.1 GB/s with a 4.3 GB/s host cap honours both points (the 8-GPU aggregate is
/// host-bound, not 8 × 1.1). GB/s.
pub const DESER_CAL_PER_GPU_GBYTES: f64 = 1.1;
pub const DESER_CAL_HOST_CAP_GBYTES: f64 = 4.3;
/// Per-GPU rate as a fraction of the host cap (`deser_gbps_per_gpu = "auto"`).
pub const DESER_CAL_PER_GPU_FRAC: f64 = DESER_CAL_PER_GPU_GBYTES / DESER_CAL_HOST_CAP_GBYTES;

fn d_deser() -> f64 {
    DESER_CAL_HOST_CAP_GBYTES * 8.0
}
fn d_deser_scope() -> String {
    "per_gpu".into()
}

/// `[network].deser_gbps_per_gpu`.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PerGpuDeser {
    #[default]
    Auto,
    Gbps(f64),
}

impl<'de> Deserialize<'de> for PerGpuDeser {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            N(f64),
            S(String),
        }
        match Raw::deserialize(d)? {
            Raw::N(x) if x > 0.0 && x.is_finite() => Ok(PerGpuDeser::Gbps(x)),
            Raw::N(x) => Err(serde::de::Error::custom(format!(
                "deser_gbps_per_gpu {x}: must be > 0"
            ))),
            Raw::S(s) if s == "auto" => Ok(PerGpuDeser::Auto),
            Raw::S(s) => Err(serde::de::Error::custom(format!(
                "deser_gbps_per_gpu {s:?}: a number or \"auto\""
            ))),
        }
    }
}

impl PerGpuDeser {
    /// Gbps per GPU given the host cap `deser_gbps`.
    pub fn resolve(self, deser_gbps: f64) -> f64 {
        match self {
            PerGpuDeser::Gbps(x) => x,
            PerGpuDeser::Auto => deser_gbps * DESER_CAL_PER_GPU_FRAC,
        }
    }
}
fn d_streams() -> Streams {
    Streams::Auto
}
fn d_eff() -> f64 {
    1.0
}

impl Default for Network {
    fn default() -> Self {
        Network {
            weight_source: None,
            deser_gbps: d_deser(),
            deser_gbps_per_gpu: PerGpuDeser::Auto,
            deser_scope: d_deser_scope(),
            parallel_streams: d_streams(),
            burst_s: None,
            transport_efficiency: d_eff(),
            loader: d_loader(),
            sharing: d_sharing(),
            class_weights: BTreeMap::new(),
            class_priority: BTreeMap::new(),
            handoff_flow_cap: d_handoff_flow_cap(),
            handoff_protocol: d_handoff_protocol(),
            pp_hop_latency_us: None,
            pp_hop_streams: None,
            inter_zone: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct EnvironmentConfig {
    #[serde(default)]
    pub process: ProcessConfig,
    /// `fraction` | `count` (spotlab_core::env victim mappings).
    #[serde(default = "d_victim")]
    pub victim: String,
    /// `windowed` | `always`.
    #[serde(default = "d_avail")]
    pub availability: String,
    /// Overrides the provider `[notice]` (schemas §5 "Notice override").
    #[serde(default)]
    pub notice: Option<NoticeOverride>,
    #[serde(default = "d_discount")]
    pub discount: f64,
    // ---- regime_compound_k2 only (an error for the other processes)
    /// Fully-exposed per-instance hazard of every spot pool; default: the fit's estimate.
    #[serde(default)]
    pub h_per_instance_day: Option<f64>,
    /// Per-pool hazard overrides (`"type|zone|spot" = h`), e.g. resolved per-type ratios.
    #[serde(default)]
    pub h_by_pool: BTreeMap<String, f64>,
    /// Shape overrides of the fit (a resolved sweep point): `pi_t`, `kappa`, `tau_t_s`,
    /// `sev_mean`, `sev_c = { mean, conc }`, `sev_t = { mean, conc }`.
    #[serde(default)]
    pub shape: Option<ShapeOverrides>,
    /// `"independent"` (default) | `"shared"`.
    #[serde(default)]
    pub regime_chain: Option<RegimeChainMode>,
    /// Common-shock coupling ρ: a number (every spot pool), `"max"`, or `{ "<pool>" = ρ }`.
    #[serde(default)]
    pub rho: Option<toml::Value>,
    #[serde(default)]
    pub market_h_per_instance_day: Option<f64>,
    #[serde(default)]
    pub shock_severity_shared: bool,
    /// Only `{ mode = "equal" }` (the default) is accepted here; other ratios are resolved by
    /// the planner into `h_by_pool`.
    #[serde(default)]
    pub per_type_hazard_ratio: Option<toml::Value>,
    // ---- availability = "windowed"
    /// Window duration for events with `unavailable_s = null`: `{ from_fit = true }` (the
    /// regime process's fit `params.unavailable`), `{ samples_s = [...] }`; absent = none.
    #[serde(default)]
    pub unavailable: Option<UnavailableConfig>,
    /// Launch draws per market and the `cap_to` rule; absent = always launch, respect caps.
    #[serde(default)]
    pub launch: Option<LaunchConfig>,
    /// Where unavailability windows open: `"event"` (default; at the pool event, so launches
    /// during the notice are refused) or `"kill"` (at t_s + the nominal lead). Recorded in the
    /// manifest's `components.availability.window_start`.
    #[serde(default)]
    pub availability_window_start: Option<String>,
    // ---- multi-zone & regional coupling (`run.v3` only; `multizone.md` §3, §5, A.0)
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub az_map: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub regions: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region_coupling: Option<RegionCoupling>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub region_coupling_reuse_az: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rho_region: Option<toml::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regional_outage: Option<RegionalOutageConfig>,
}

/// `[environment.unavailable]`: the legacy forms (`from_fit`, `samples_s`) or episode windows
/// from an `env.availability.v3` file (`params`, availability.md §4.1) with its overrides.
#[derive(Debug, Clone, Deserialize, Default, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct UnavailableConfig {
    #[serde(default)]
    pub from_fit: bool,
    #[serde(default)]
    pub samples_s: Option<Vec<f64>>,
    // ---- episode windows (availability.md §4.1); every key below needs `params`
    /// Path of the `env.availability.v3` file (relative paths resolve against spotlab-run's
    /// working directory, like every other run.v2 path; the planner writes absolute paths).
    #[serde(default)]
    pub params: Option<PathBuf>,
    /// Required with `params`: lowercase hex SHA-256 of the file's bytes.
    #[serde(default)]
    pub params_sha256: Option<String>,
    /// Bracket factor on durations; default 1.0; finite and > 0.
    #[serde(default)]
    pub scale: Option<f64>,
    /// `"reference_loss"` | `"every_event"` | `"auto"`; default: the file's `defaults.trigger`.
    #[serde(default)]
    pub trigger: Option<String>,
    #[serde(default)]
    pub n_ref: Option<u32>,
    #[serde(default)]
    pub overlap: Option<String>,
    /// `"empirical"` | `"lognormal"`; default: the file's `defaults.duration`.
    #[serde(default)]
    pub duration: Option<String>,
    /// Use this set for every spot pool (instead of the file's `pool_map`).
    #[serde(default)]
    pub parameter_set: Option<String>,
    #[serde(default)]
    pub shock_coupled: Option<bool>,
    /// Refusal probe interval (s, finite and >= 1.0) or `"oracle"`; default 180 (§3.4).
    #[serde(default)]
    pub probe_s: Option<ProbeS>,
}

/// Default refusal probe interval with `unavailable.params` (Karpenter `UnavailableOfferingsTTL`).
pub const DEFAULT_PROBE_S: f64 = 180.0;

/// `unavailable.probe_s`: seconds or `"oracle"` (regression tests only, §3.4).
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, serde::Serialize)]
#[serde(untagged)]
pub enum ProbeS {
    S(f64),
    Oracle(OracleStr),
}

/// The string `"oracle"`.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, serde::Serialize)]
pub enum OracleStr {
    #[serde(rename = "oracle")]
    Oracle,
}

impl ProbeS {
    /// `Some(s)` = probe every s seconds; `None` = the oracle (the true window end).
    pub fn seconds(self) -> Option<f64> {
        match self {
            ProbeS::S(x) => Some(x),
            ProbeS::Oracle(_) => None,
        }
    }
}

impl UnavailableConfig {
    /// Whether any episode-window key is given.
    pub fn any_params_key(&self) -> bool {
        self.params.is_some()
            || self.params_sha256.is_some()
            || self.scale.is_some()
            || self.trigger.is_some()
            || self.n_ref.is_some()
            || self.overlap.is_some()
            || self.duration.is_some()
            || self.parameter_set.is_some()
            || self.shock_coupled.is_some()
            || self.probe_s.is_some()
    }

    /// Parse-time checks of the episode-window keys (availability.md §4.1, §3.5.3).
    pub fn validate(&self) -> Result<(), String> {
        if self.params.is_none() {
            if self.any_params_key() {
                return Err("[environment.unavailable]: params_sha256, scale, trigger, n_ref, \
                            overlap, duration, parameter_set, shock_coupled and probe_s need \
                            params"
                    .into());
            }
            return Ok(());
        }
        if self.from_fit || self.samples_s.is_some() {
            return Err(
                "[environment.unavailable]: params excludes the legacy from_fit / samples_s forms"
                    .into(),
            );
        }
        match self.params_sha256.as_deref() {
            None => return Err("[environment.unavailable]: params needs params_sha256".into()),
            Some(h)
                if h.len() != 64 || !h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) =>
            {
                return Err(format!(
                    "[environment.unavailable] params_sha256 {h:?}: expected 64 lowercase hex digits"
                ))
            }
            Some(_) => {}
        }
        if let Some(x) = self.scale {
            if !(x.is_finite() && x > 0.0) {
                return Err(format!("unavailable.scale {x} must be finite and > 0"));
            }
        }
        if self.n_ref == Some(0) {
            return Err("unavailable.n_ref must be >= 1".into());
        }
        // Closed enums (the file's own defaults are checked when the file is parsed).
        if let Some(t) = &self.trigger {
            t.parse::<spotlab_core::env::TriggerChoice>().map_err(|e| e.to_string())?;
        }
        if let Some(o) = &self.overlap {
            if o != "no_extend" {
                return Err(format!("unavailable.overlap {o:?}: only \"no_extend\" is specified"));
            }
        }
        if let Some(d) = &self.duration {
            d.parse::<spotlab_core::env::DurationChoice>().map_err(|e| e.to_string())?;
        }
        if let Some(x) = self.probe_s.and_then(ProbeS::seconds) {
            if !(x.is_finite() && x >= 1.0) {
                return Err(format!(
                    "unavailable.probe_s {x} must be finite and >= 1.0 (or \"oracle\")"
                ));
            }
        }
        Ok(())
    }

    /// The resolved probe: `Some(s)` seconds, `None` = oracle; the default is
    /// [`DEFAULT_PROBE_S`]. Meaningful only with `params`.
    pub fn probe(&self) -> Option<f64> {
        match self.probe_s {
            None => Some(DEFAULT_PROBE_S),
            Some(p) => p.seconds(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct LaunchConfig {
    #[serde(default)]
    pub spot: LaunchParams,
    #[serde(default)]
    pub on_demand: OnDemandLaunch,
    #[serde(default = "d_true")]
    pub respect_cap: bool,
}

/// `launch.on_demand`: the market's launch draw (as [`LaunchParams`]; absent keys take its
/// defaults) plus the V1-od coupling `in_spot_window = { p_available }` (availability.md §3.5.3).
#[derive(Debug, Clone, Copy, Deserialize, Default, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct OnDemandLaunch {
    #[serde(default)]
    pub p_available: Option<f64>,
    #[serde(default)]
    pub delay_s: Option<f64>,
    #[serde(default)]
    pub retry_s: Option<f64>,
    #[serde(default)]
    pub in_spot_window: Option<InSpotWindow>,
}

#[derive(Debug, Clone, Copy, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct InSpotWindow {
    pub p_available: f64,
}

impl OnDemandLaunch {
    pub fn params(&self) -> LaunchParams {
        let d = LaunchParams::default();
        LaunchParams {
            p_available: self.p_available.unwrap_or(d.p_available),
            delay_s: self.delay_s.unwrap_or(d.delay_s),
            retry_s: self.retry_s.unwrap_or(d.retry_s),
        }
    }
}

fn d_victim() -> String {
    "fraction".into()
}
fn d_avail() -> String {
    "windowed".into()
}
fn d_discount() -> f64 {
    0.6
}

impl Default for EnvironmentConfig {
    fn default() -> Self {
        EnvironmentConfig {
            process: ProcessConfig::default(),
            victim: d_victim(),
            availability: d_avail(),
            notice: None,
            discount: d_discount(),
            h_per_instance_day: None,
            h_by_pool: BTreeMap::new(),
            shape: None,
            regime_chain: None,
            rho: None,
            market_h_per_instance_day: None,
            shock_severity_shared: false,
            per_type_hazard_ratio: None,
            unavailable: None,
            launch: None,
            availability_window_start: None,
            az_map: BTreeMap::new(),
            regions: BTreeMap::new(),
            region_coupling: None,
            region_coupling_reuse_az: BTreeMap::new(),
            rho_region: None,
            regional_outage: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct NoticeOverride {
    pub lead_s: f64,
    #[serde(default)]
    pub p_zero: f64,
}

/// One pool-events file of a `trace` process.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct TraceFileConfig {
    pub file: PathBuf,
    /// Trace pool (as written in the events, or a meta `pool_map` source key such as
    /// `"skypilot:p3.2xlarge|us-west-2c"`) → simulated pool.
    #[serde(default)]
    pub pool_map: BTreeMap<String, String>,
}

/// `[environment].process`.
#[derive(Debug, Clone, Deserialize, Default, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProcessConfig {
    /// `none` (failure-free), `scripted` (inline pool events, tests), `trace`,
    /// `regime_compound_k2`, `event_conditioned`.
    #[serde(default = "d_none")]
    pub name: String,
    /// `scripted`: events in `env.pool_events.v2` form.
    #[serde(default)]
    pub events: Vec<PoolEvent>,
    // ---- trace
    /// Single-file shorthand (the experiment.v2 form): `file` + `pool_map`.
    #[serde(default)]
    pub file: Option<PathBuf>,
    #[serde(default)]
    pub pool_map: BTreeMap<String, String>,
    /// Several files (at most one per simulated pool).
    #[serde(default)]
    pub files: Vec<TraceFileConfig>,
    /// If given, checked against every file's meta `conversion.semantics` / `.binning`.
    #[serde(default)]
    pub semantics: Option<String>,
    #[serde(default)]
    pub binning: Option<String>,
    /// Replay window start in trace time: events with `t_s < t_offset_s` are dropped and the
    /// rest replayed at `t_s − t_offset_s` (default 0).
    #[serde(default)]
    pub t_offset_s: f64,
    // ---- regime_compound_k2
    /// `env.fit.v2` file.
    #[serde(default)]
    pub fit: Option<PathBuf>,
    // ---- event_conditioned
    /// Victims of the injected shock.
    #[serde(default)]
    pub k: Option<u32>,
    /// t₀ draw index (keys the event id, and t₀ when `t0_s` is absent).
    #[serde(default)]
    pub j: u32,
    /// Explicit t₀; absent = `ec_t0(rep_seed, k, j, t_warm_s, t_end_s)`.
    #[serde(default)]
    pub t0_s: Option<f64>,
    /// Victims per pool (summing to k); absent = all k in the spot pool of the first role.
    #[serde(default)]
    pub composition: BTreeMap<String, u32>,
    /// Stationary age-at-kill sample the victims' refund ages are drawn from (arch §6.4,
    /// `ec_age` family); absent (with no `age_file`) = no draw (warm-start ages).
    #[serde(default)]
    pub age_samples_s: Vec<f64>,
    /// The same sample from a JSON file: a list, or an object with `age_at_kill_s`.
    #[serde(default)]
    pub age_file: Option<PathBuf>,
}

fn d_none() -> String {
    "none".into()
}

#[derive(Debug, Clone, Deserialize, Default, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Runs {
    #[serde(default)]
    pub artifacts: ArtifactsConfig,
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactsConfig {
    #[serde(default = "d_none_s")]
    pub requests: String,
    #[serde(default = "d_none_s")]
    pub sessions: String,
    #[serde(default = "d_none_s")]
    pub flows: String,
}

fn d_none_s() -> String {
    "none".into()
}

impl Default for ArtifactsConfig {
    fn default() -> Self {
        ArtifactsConfig {
            requests: d_none_s(),
            sessions: d_none_s(),
            flows: d_none_s(),
        }
    }
}

impl CandidateConfig {
    /// `(role, config)` in canonical role order.
    pub fn roles(&self) -> Result<Vec<(Role, &RoleConfig)>, String> {
        match (&self.aggregated, &self.prefill, &self.decode) {
            (Some(a), None, None) => Ok(vec![(Role::Aggregated, a)]),
            (None, Some(p), Some(d)) => Ok(vec![(Role::Prefill, p), (Role::Decode, d)]),
            _ => Err("candidate needs [candidate.aggregated] or both [candidate.prefill] and \
                      [candidate.decode]"
                .into()),
        }
    }
}

/// `replan_s` / `lambda`: a number (TOML `inf` included) or `"inf"` (the planner's form: its
/// candidate keys hold finite numbers only).
#[derive(Debug, Clone, Copy, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum FloatOrInf {
    F(f64),
    S(InfStr),
}

/// The string `"inf"`.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq)]
pub enum InfStr {
    #[serde(rename = "inf")]
    Inf,
}

impl FloatOrInf {
    pub fn get(self) -> f64 {
        match self {
            FloatOrInf::F(x) => x,
            FloatOrInf::S(InfStr::Inf) => f64::INFINITY,
        }
    }
}

/// `max_concurrent_migrations_per_source`: a count or `"inf"`.
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum CountOrInf {
    N(u32),
    S(String),
}

impl CountOrInf {
    /// `None` = unbounded.
    pub fn get(&self) -> Result<Option<u32>, String> {
        match self {
            CountOrInf::N(0) => Err("max_concurrent_migrations_per_source must be >= 1".into()),
            CountOrInf::N(n) => Ok(Some(*n)),
            CountOrInf::S(s) if s == "inf" => Ok(None),
            CountOrInf::S(s) => Err(format!(
                "max_concurrent_migrations_per_source {s:?}: expected an integer or \"inf\""
            )),
        }
    }
}

/// `[policy]` (IL patch 8; docs/design/migration.md §4): the policy name (alternative to
/// `[candidate] policy`) and migration-policy parameters; absent keys take their defaults.
#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct PolicySection {
    /// Router detection delay of zero-lead kills, s, for every role (arch §8.9; default 0).
    #[serde(default)]
    pub detect_s: Option<f64>,
    /// Alias of `detect_s` (an error if both are set and differ).
    #[serde(default)]
    pub pp_detect_s: Option<f64>,
    #[serde(default)]
    pub pp_restart_s: Option<f64>,
    #[serde(default)]
    pub pp_reload: Option<super::PpReload>,
    /// For PP prefill with notice replacement, start draining this many seconds before kill.
    #[serde(default)]
    pub pp_prefill_notice_guard_s: Option<f64>,
    /// Only use the notice guard while no unaffected Prefill replica is serving.
    #[serde(default)]
    pub pp_prefill_notice_guard_only_if_all_at_risk: bool,
    /// During a complete PP Prefill outage, allow a burst on an idle Decode replica.
    #[serde(default)]
    pub pp_decode_fallback: bool,
    #[serde(default)]
    pub pp_local_reload_gbps: Option<f64>,
    /// `pp_shrink_restart` (pp.md §6.5): seconds after an outage is first evaluated before a
    /// replica shrinks onto its survivors, unless its replacements boot first (default 0).
    #[serde(default)]
    pub pp_shrink_grace_s: Option<f64>,
    /// `pp_shrink_restart`: how the narrower engine is replaced at `P` (`drain` | `restart`).
    #[serde(default)]
    pub pp_restore: Option<crate::policy::PpRestore>,
    /// `pp_spotserve` (pp.md §6.5, option (b)): elapsed reconfiguration setup after the last
    /// member's load, recorded separately from `pp_restart_s` (default: the same budget).
    #[serde(default)]
    pub spotserve_init_s: Option<f64>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub max_concurrent_migrations_per_source: Option<CountOrInf>,
    #[serde(default)]
    pub migration_mode: Option<String>,
    #[serde(default)]
    pub migration_setup_s: Option<f64>,
    #[serde(default)]
    pub safety_s: Option<f64>,
    #[serde(default)]
    pub p_finish: Option<f64>,
    /// `jit_hybrid` / `admission_hybrid` / `oracle_admission`: periodic re-plan interval, s.
    #[serde(default)]
    pub replan_s: Option<FloatOrInf>,
    /// `admission_hybrid` / `oracle_admission`: λ of `ΔP_SLO + λ·ΔGPU_s` (`inf` = pure work).
    #[serde(default)]
    pub lambda: Option<FloatOrInf>,
    /// Seed base of the draw the output-length survival is fitted on (default `seed_base`).
    #[serde(default)]
    pub survival_seed_base: Option<u64>,
    // ---- overprovision_fallback (availability.md §3.5.3, §4.4); absent = legacy
    /// `"none"` (default) | `"spothedge"`.
    #[serde(default)]
    pub rebalance: Option<String>,
    #[serde(default)]
    pub rebalance_probe_s: Option<f64>,
    #[serde(default)]
    pub rebalance_cooldown_s: Option<f64>,
    #[serde(default)]
    pub rebalance_budget_frac: Option<f64>,
    #[serde(default)]
    pub rebalance_drain_timeout_s: Option<f64>,
    #[serde(default)]
    pub od_fallback: Option<bool>,
}

impl PolicySection {
    /// The one detection delay of every role: `detect_s`, or its alias `pp_detect_s`; an
    /// error if both are set and differ (convergence spec §7.5).
    pub fn resolved_detect_s(&self) -> Result<f64, String> {
        match (self.detect_s, self.pp_detect_s) {
            (Some(a), Some(b)) if a != b => Err(format!(
                "[policy] detect_s = {a} and its alias pp_detect_s = {b} disagree; set one"
            )),
            (a, b) => Ok(a.or(b).unwrap_or(0.0)),
        }
    }

    /// Whether any `overprovision_fallback` key is given.
    pub fn any_opf_key(&self) -> bool {
        self.rebalance.is_some()
            || self.rebalance_probe_s.is_some()
            || self.rebalance_cooldown_s.is_some()
            || self.rebalance_budget_frac.is_some()
            || self.rebalance_drain_timeout_s.is_some()
            || self.od_fallback.is_some()
    }
}

/// `[outputs]` (availability.md §4.4, §5): optional outputs; all absent = legacy outputs.
#[derive(Debug, Clone, Deserialize, Default, PartialEq, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct OutputsSection {
    /// `instances.jsonl` `purpose` and `summary.fleet_mix`.
    #[serde(default)]
    pub fleet_mix: Option<bool>,
    /// `opf_note` rows in `instance_events.jsonl`.
    #[serde(default)]
    pub policy_notes: Option<bool>,
    /// `summary.event_stream`.
    #[serde(default)]
    pub event_digest: Option<bool>,
    /// `summary.subwindows` width, s (finite and > 0).
    #[serde(default)]
    pub subwindow_s: Option<f64>,
}

impl OutputsSection {
    /// Whether any output beyond the legacy set is requested.
    pub fn any_enabled(&self) -> bool {
        self.fleet_mix == Some(true)
            || self.policy_notes == Some(true)
            || self.event_digest == Some(true)
            || self.subwindow_s.is_some()
    }
}

impl RunConfig {
    /// The policy name: `[policy] name` or `[candidate] policy` (equal if both are given).
    pub fn policy_name(&self) -> Result<&str, String> {
        match (self.policy.name.as_deref(), self.candidate.policy.as_str()) {
            (Some(a), "") => Ok(a),
            (None, "") => Err("no policy: set [candidate] policy or [policy] name".into()),
            (None, b) => Ok(b),
            (Some(a), b) if a == b => Ok(a),
            (Some(a), b) => Err(format!("[policy] name {a:?} != [candidate] policy {b:?}")),
        }
    }

    /// Migration-policy parameters with defaults applied, validated.
    pub fn migrate_params(&self) -> Result<crate::policy::MigrateParams, String> {
        let d = crate::policy::MigrateParams::default();
        let p = &self.policy;
        let m = crate::policy::MigrateParams {
            max_concurrent_migrations_per_source: match &p.max_concurrent_migrations_per_source {
                Some(c) => c.get()?,
                None => d.max_concurrent_migrations_per_source,
            },
            migration_mode: p.migration_mode.clone().unwrap_or(d.migration_mode),
            migration_setup_s: p.migration_setup_s.unwrap_or(d.migration_setup_s),
            safety_s: p.safety_s.unwrap_or(d.safety_s),
            p_finish: p.p_finish.unwrap_or(d.p_finish),
            replan_s: p.replan_s.map_or(d.replan_s, FloatOrInf::get),
            lambda: p.lambda.map_or(d.lambda, FloatOrInf::get),
        };
        m.migration_mode
            .parse::<inference_lab::simulation::MigrationMode>()?;
        for (k, v) in [("migration_setup_s", m.migration_setup_s), ("safety_s", m.safety_s)] {
            if !(v.is_finite() && v >= 0.0) {
                return Err(format!("[policy] {k} {v} must be finite and >= 0"));
            }
        }
        if !(0.0..=1.0).contains(&m.p_finish) {
            return Err(format!("[policy] p_finish {} must be in [0, 1]", m.p_finish));
        }
        if !(m.replan_s > 0.0) {
            return Err(format!("[policy] replan_s {} must be > 0 (inf = events only)", m.replan_s));
        }
        if !(m.lambda >= 0.0) {
            return Err(format!("[policy] lambda {} must be >= 0 (inf = pure work)", m.lambda));
        }
        Ok(m)
    }

    /// `overprovision_fallback` parameters with defaults applied, validated (availability.md
    /// §3.5.3 "Strictly advancing timers", §4.4). OPF keys with another policy are an error.
    pub fn opf_params(&self) -> Result<crate::policy::OpfParams, String> {
        let p = &self.policy;
        let name = self.policy_name()?;
        if p.any_opf_key() && name != "overprovision_fallback" {
            return Err(format!(
                "[policy] rebalance* / od_fallback apply to overprovision_fallback only (policy {name:?})"
            ));
        }
        let d = crate::policy::OpfParams::default();
        let rebalance = match p.rebalance.as_deref() {
            None => d.rebalance,
            Some(s) => s.parse::<crate::policy::Rebalance>()?,
        };
        let o = crate::policy::OpfParams {
            rebalance,
            rebalance_probe_s: p.rebalance_probe_s.unwrap_or(d.rebalance_probe_s),
            rebalance_cooldown_s: p.rebalance_cooldown_s.unwrap_or(d.rebalance_cooldown_s),
            rebalance_budget_frac: p.rebalance_budget_frac.unwrap_or(d.rebalance_budget_frac),
            rebalance_drain_timeout_s: p
                .rebalance_drain_timeout_s
                .unwrap_or(d.rebalance_drain_timeout_s),
            od_fallback: p.od_fallback.unwrap_or(d.od_fallback),
        };
        for (k, v) in [
            ("rebalance_probe_s", o.rebalance_probe_s),
            ("rebalance_drain_timeout_s", o.rebalance_drain_timeout_s),
        ] {
            if !(v.is_finite() && v >= 1.0) {
                return Err(format!("[policy] {k} {v} must be finite and >= 1.0"));
            }
        }
        let c = o.rebalance_cooldown_s;
        if !(c.is_finite() && c >= 0.0) {
            return Err(format!("[policy] rebalance_cooldown_s {c} must be finite and >= 0"));
        }
        let b = o.rebalance_budget_frac;
        if !(b > 0.0 && b <= 1.0) {
            return Err(format!("[policy] rebalance_budget_frac {b} must lie in (0, 1]"));
        }
        Ok(o)
    }

    pub fn from_toml_str(s: &str) -> Result<Self, String> {
        Self::parse(s).map(|(cfg, _, _)| cfg)
    }

    fn parse(s: &str) -> Result<(Self, Option<toml::Value>, BTreeMap<Role, RoleEngine>), String> {
        let raw = toml::from_str(s).map_err(|e| e.to_string())?;
        Self::parse_raw(s, raw)
    }

    fn parse_raw(
        s: &str,
        raw: toml::Value,
    ) -> Result<(Self, Option<toml::Value>, BTreeMap<Role, RoleEngine>), String> {
        if raw.get("schema").and_then(toml::Value::as_str) == Some("run.v3") {
            return (|| {
                let cfg = identity::parse_v3(raw)?;
                let engines = cfg.validate_engines()?;
                Ok((cfg, None, engines))
            })()
            .map_err(|e: String| format!("config_error: {e}"));
        }
        // Parse legacy typed configs from the text to preserve source locations in errors.
        let cfg: RunConfig = toml::from_str(s).map_err(|e| e.to_string())?;
        if cfg.schema != RUN_SCHEMA {
            return Err(format!(
                "unsupported run schema {:?} (want {RUN_SCHEMA})",
                cfg.schema
            ));
        }
        let engines = cfg.validate_engines()?;
        Ok((cfg, Some(raw), engines))
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let cfg = Self::from_toml_str(&s).map_err(|e| format!("{}: {e}", path.display()))?;
        if cfg.schema == "run.v3" {
            cfg.resolve(Path::new("."))?;
        }
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        self.validate_engines().map(|_| ())
    }

    pub(super) fn role_engine<'a>(
        &self,
        role: Role,
        engines: Option<&'a BTreeMap<Role, RoleEngine>>,
    ) -> Result<std::borrow::Cow<'a, RoleEngine>, String> {
        use std::borrow::Cow;
        match engines {
            Some(engines) => Ok(Cow::Borrowed(&engines[&role])),
            None => self.engine.for_role(role).map(Cow::Owned),
        }
    }

    pub(crate) fn role_uses_pp(&self, role: &RoleConfig) -> bool {
        role.multi_instance.as_deref().or(self.candidate.multi_instance.as_deref()) == Some("pp")
    }

    pub(super) fn pp_prefill_notice_guard_s(&self) -> Result<Option<f64>, String> {
        let Some(guard) = self.policy.pp_prefill_notice_guard_s else {
            if self.policy.pp_prefill_notice_guard_only_if_all_at_risk {
                return Err("[policy] pp_prefill_notice_guard_only_if_all_at_risk requires pp_prefill_notice_guard_s".into());
            }
            return Ok(None);
        };
        if !guard.is_finite() || guard <= 0.0 {
            return Err("[policy] pp_prefill_notice_guard_s must be finite and positive".into());
        }
        if self.policy_name()? != "vllm_restart"
            || self.candidate.replace_at.as_deref() != Some("notice")
            || !self.candidate.roles()?.iter().any(|(role, config)| {
                *role == Role::Prefill && self.role_uses_pp(config) && config.pp > 1
            })
        {
            return Err(
                "[policy] pp_prefill_notice_guard_s requires vllm_restart, replace_at = \"notice\", \
                 and a P/D prefill role with PP width > 1"
                    .into(),
            );
        }
        Ok(Some(guard))
    }

    pub(super) fn pp_decode_fallback(&self) -> Result<bool, String> {
        if !self.policy.pp_decode_fallback {
            return Ok(false);
        }
        let roles = self.candidate.roles()?;
        if self.policy_name()? != "vllm_restart"
            || self.engine.handoff_connector() != inference_lab::kv_cache::HandoffConnector::Nixl
            || !roles.iter().any(|(role, config)| {
                *role == Role::Prefill && self.role_uses_pp(config) && config.pp > 1
            })
            || !roles.iter().any(|(role, config)| {
                *role == Role::Decode && config.pp == 1 && !config.dp_attention
            })
        {
            return Err(
                "[policy] pp_decode_fallback requires vllm_restart with NIXL, PP Prefill, \
                 and PP1 Decode without DP attention"
                    .into(),
            );
        }
        Ok(true)
    }

    /// SPOTLAB: PP package 4 (pp.md §6.7). P/D with a configured PP role is supported for a PP
    /// prefill of width > 1 handing off to a non-PP decode role over NIXL (vLLM 0.32: each
    /// prefill stage sends its own layers to the decoder): the hand-off must cross the NICs
    /// (`handoff_protocol` not `"off"`); the driver's KV is plain. A PP decode role (PP→PP
    /// hand-off) is package 5.
    pub(super) fn require_pp_connector(&self, roles: &[(Role, &RoleConfig)]) -> Result<(), String> {
        if roles.len() <= 1 {
            if self.engine.handoff_connector.is_some() {
                return Err("[engine] handoff_connector requires a P/D candidate".into());
            }
            return Ok(());
        }
        if !roles.iter().any(|(_, role)| self.role_uses_pp(role)) {
            return Ok(());
        }
        for (role, rc) in roles {
            if !self.role_uses_pp(rc) {
                continue;
            }
            match role {
                Role::Prefill if rc.pp > 1 => {}
                Role::Prefill => {
                    return Err(format!(
                        "role {role}: a configured PP prefill role of width {} has no NIXL hand-off; \
                         use width > 1 or drop multi_instance = \"pp\"",
                        rc.pp
                    ))
                }
                _ => {
                    return Err(format!(
                        "role {role}: a configured PP decode role (PP→PP hand-off) is not supported yet \
                         (pp.md §6.7: PP prefill → PP1 decode only)"
                    ))
                }
            }
        }
        if self.network.handoff_protocol == "off" {
            return Err(
                "PP P/D hands off over NIXL across the instance NICs: network.handoff_protocol \
                 must not be \"off\""
                    .into(),
            );
        }
        Ok(())
    }

    fn validate_engines(&self) -> Result<BTreeMap<Role, RoleEngine>, String> {
        if self.schema != "run.v3" && (self.pricing.is_some() || self.t0_utc.is_some()) {
            return Err("[pricing] and t0_utc require run.v3".into());
        }
        self.validate_multizone_static()?;
        match &self.pricing {
            Some(PricingConfig::Trace { .. }) if self.t0_utc.is_none() => {
                return Err("trace pricing requires t0_utc".into());
            }
            Some(PricingConfig::PoolConstant {
                spot_usd_per_hour, rows, meta, coverage, ..
            }) => {
                if rows.is_some() != meta.is_some() || meta.is_some() != coverage.is_some() {
                    return Err("pool_constant pricing requires all or none of rows, meta and coverage".into());
                }
                for (key, &rate) in spot_usd_per_hour {
                    if !(rate.is_finite() && rate >= 0.0) {
                        return Err(format!(
                            "invalid spot rate {rate} for {key:?}: expected finite nonnegative USD/hour"
                        ));
                    }
                    format!("{key}|spot")
                        .parse::<spotlab_core::PoolKey>()
                        .map_err(|e| format!("invalid spot price pool key {key:?}: {e}"))?;
                }
            }
            _ => {}
        }
        let name = self.policy_name()?;
        let m = self.migrate_params()?;
        self.opf_params()?;
        if let Some(u) = &self.environment.unavailable {
            u.validate()?;
        }
        if let Some(w) = self
            .environment
            .launch
            .as_ref()
            .and_then(|l| l.on_demand.in_spot_window)
        {
            if !(0.0..=1.0).contains(&w.p_available) {
                return Err(format!(
                    "launch.on_demand.in_spot_window.p_available {} must lie in [0, 1]",
                    w.p_available
                ));
            }
        }
        if let Some(x) = self.outputs.subwindow_s {
            if !(x.is_finite() && x > 0.0) {
                return Err(format!("[outputs] subwindow_s {x} must be finite and > 0"));
            }
        }
        // The hybrid policies plan one copy at a time per source replica queue (docs/design/
        // migration.md §4): they support `max_concurrent_migrations_per_source = 1` only.
        if matches!(name, "jit_hybrid" | "admission_hybrid" | "oracle_admission")
            && m.max_concurrent_migrations_per_source != Some(1)
        {
            let v = m
                .max_concurrent_migrations_per_source
                .map_or("\"inf\"".to_string(), |n| n.to_string());
            return Err(format!(
                "[policy] {name} supports max_concurrent_migrations_per_source = 1 only (got {v}): \
                 its schedule is serial per source replica queue (docs/design/migration.md §4)"
            ));
        }
        let w = &self.windows;
        if !(w.t_warm_s.is_finite() && w.t_end_s.is_finite() && w.t_warm_s < w.t_end_s) {
            return Err("windows: need finite t_warm_s < t_end_s".into());
        }
        let lc = &self.lifecycle;
        for (k, v) in [
            ("pending_s", lc.pending_s),
            ("boot_s", lc.boot_s),
            ("init_s", lc.init_s),
            ("promotion_latency_s", lc.promotion_latency_s),
        ] {
            if !(v.is_finite() && v >= 0.0) {
                return Err(format!("lifecycle.{k} {v} must be finite and >= 0"));
            }
        }
        if self.workload.form != "request" && self.workload.form != "session" {
            return Err(format!(
                "workload.form {:?}: expected \"request\" or \"session\"",
                self.workload.form
            ));
        }
        if let Some(n) = self.workload.fixed_concurrency {
            let c = &self.workload.composition;
            if self.workload.form != "session" {
                return Err("workload.fixed_concurrency needs form = \"session\" (closed loop)".into());
            }
            if n == 0 {
                return Err("workload.fixed_concurrency must be >= 1".into());
            }
            if c.op != "sessions" {
                return Err(format!(
                    "workload.fixed_concurrency needs composition op = \"sessions\" (got {:?}): \
                     fixed-concurrency starts are mutually exclusive with replay starts",
                    c.op
                ));
            }
            if self.timeouts.t_abandon_s <= 0.0 {
                return Err("workload.fixed_concurrency with timeouts.t_abandon_s <= 0: every \
                            session would time out at its own release and refill at the same \
                            instant forever; use t_abandon_s > 0"
                    .into());
            }
            if c.rate.is_some() {
                return Err("workload.fixed_concurrency and composition.rate are mutually \
                            exclusive (session starts come from either a Poisson rate or N \
                            concurrent client slots); drop one"
                    .into());
            }
        }
        if let Some(p) = &self.candidate.scheduler_profile {
            if p != "kv_derived" {
                return Err(format!(
                    "candidate.scheduler_profile {p:?}: \"kv_derived\" or omitted (vllm_default)"
                ));
            }
        }
        if self.candidate.variant.as_deref() == Some("") {
            return Err("candidate.variant must be non-empty when given".into());
        }
        let roles = self.candidate.roles()?;
        if roles.len() == 1 && (self.engine.prefill.is_some() || self.engine.decode.is_some()) {
            return Err("[engine.prefill] / [engine.decode] need a P/D candidate".into());
        }
        let engines = roles
            .iter()
            .map(|(role, _)| Ok((*role, self.engine.for_role(*role)?)))
            .collect::<Result<BTreeMap<_, _>, String>>()?;
        // IL's memory graph shares these movement policies among tiered pools.
        if let (Some(p), Some(d)) = (engines.get(&Role::Prefill), engines.get(&Role::Decode)) {
            if !p.memory.is_empty() && !d.memory.is_empty() {
                let (p, d) = (p.memory.policies(), d.memory.policies());
                if (p.backup, p.hit_refresh, p.promote_fill)
                    != (d.backup, d.hit_refresh, d.promote_fill)
                {
                    return Err(
                        "[engine] tiered P/D roles require the same backup, hit_refresh and promote_fill policies".into()
                    );
                }
            }
        }
        let mut has_pp = false;
        for &(role, r) in &roles {
            for value in [self.candidate.multi_instance.as_deref(), r.multi_instance.as_deref()].into_iter().flatten() {
                if !matches!(value, "none" | "pp") {
                    return Err(format!("role {role}: multi_instance must be none or pp"));
                }
            }
            let pp = self.role_uses_pp(r);
            has_pp |= pp;
            if pp && !engines[&role].memory.is_empty() {
                return Err(format!("role {role}: configured PP requires HBM-only KV"));
            }
            if pp && engines[&role].scheduler.overlap_schedule {
                return Err(format!(
                    "role {role}: overlap_schedule = true is not supported for configured PP roles"
                ));
            }
            if pp && (r.dp_attention || self.roles.get(&role.to_string()).is_some_and(|r| r.spec.is_some())) {
                return Err(format!("role {role}: PP runs without DP-attention or speculation"));
            }
            if !(0.0..=1.0).contains(&r.spot_fraction) {
                return Err("spot_fraction must lie in [0, 1]".into());
            }
            if r.pp == 0 || (!pp && r.pp != 1) {
                return Err(format!("role {role}: width must be positive and PP width > 1 requires multi_instance = pp"));
            }
            // SPOTLAB: PP package 3. Width > 1 (aggregated, or a P/D prefill role under
            // package 4's `require_pp_connector`) carries `[roles.<role>.pp]`, and
            // `[engine].kv_blocks` is its tightest-stage block count.
            let table = self.roles.get(&role.to_string()).and_then(|x| x.pp.as_ref());
            if r.pp > 1 {
                let t = table.ok_or_else(|| {
                    format!("role {role}: PP width {} requires [roles.{role}.pp] (stage layout inputs and expect)", r.pp)
                })?;
                t.validate().map_err(|e| format!("role {role}: {e}"))?;
                if t.stage_layers.len() != r.pp as usize {
                    return Err(format!(
                        "role {role}: [roles.{role}.pp] stage_layers has {} stages, PP width is {}",
                        t.stage_layers.len(),
                        r.pp
                    ));
                }
                if engines[&role].kv_blocks != t.expect.kv_blocks {
                    return Err(format!(
                        "role {role}: [engine] kv_blocks = {} must equal [roles.{role}.pp.expect] kv_blocks = {} \
                         (the tightest stage's block count)",
                        engines[&role].kv_blocks, t.expect.kv_blocks
                    ));
                }
            } else if table.is_some() {
                return Err(format!("role {role}: [roles.{role}.pp] applies only to configured PP roles with width > 1"));
            }
            if r.pp <= 1 && !engines[&role].scheduler.pipeline.is_unset() {
                return Err(format!(
                    "role {role}: [scheduler.pipeline] applies only to configured PP roles with width > 1"
                ));
            }
            // ttft-async-scheduling.md §6: vLLM single-stage async scheduling, opt-in, for
            // plain aggregated engines only. Explicit requests outside that set are refused,
            // never silently run sync.
            let sched = &engines[&role].scheduler;
            sched.validate_async().map_err(|e| format!("role {role}: {e}"))?;
            if sched.async_scheduling == Some(true) {
                let why = if role != Role::Aggregated {
                    Some("P/D roles (hand-off and connector semantics are not yet modelled under async)")
                } else if pp {
                    Some("configured PP roles (set [scheduler.pipeline] runner)")
                } else if r.dp_attention {
                    Some("DP-attention")
                } else if self.roles.get(&role.to_string()).is_some_and(|x| x.spec.is_some()) {
                    Some("speculative decoding")
                } else if !engines[&role].memory.is_empty() {
                    Some("KV memory tiers")
                } else {
                    None
                };
                if let Some(why) = why {
                    return Err(format!("role {role}: async_scheduling = true is not supported with {why}"));
                }
            }
        }
        // A `[roles.<role>.pp]` table for a role the run does not have would only change ids.
        for (name, x) in &self.roles {
            if x.pp.is_some() && !roles.iter().any(|(role, _)| role.to_string() == *name) {
                return Err(format!("[roles.{name}.pp]: no role {name} in this run's candidate"));
            }
        }
        if self.network.pp_hop_latency_us.is_some_and(|l| !(l.is_finite() && l >= 0.0)) {
            return Err("[network] pp_hop_latency_us must be finite and >= 0".into());
        }
        if self.network.pp_hop_streams == Some(0) {
            return Err("[network] pp_hop_streams must be >= 1".into());
        }
        self.require_pp_connector(&roles)?;
        let pp_policy = &self.policy;
        pp_policy.resolved_detect_s()?;
        self.pp_prefill_notice_guard_s()?;
        self.pp_decode_fallback()?;
        if !has_pp && (pp_policy.pp_restart_s.is_some()
            || pp_policy.pp_reload.is_some() || pp_policy.pp_local_reload_gbps.is_some())
        {
            return Err("PP restart parameters require a configured PP role".into());
        }
        for (key, s) in [
            ("detect_s", pp_policy.detect_s),
            ("pp_detect_s", pp_policy.pp_detect_s),
            ("pp_restart_s", pp_policy.pp_restart_s),
        ] {
            if s.is_some_and(|s| !s.is_finite() || s < 0.0) {
                return Err(format!("[policy] {key} must be finite and nonnegative"));
            }
        }
        if pp_policy.pp_local_reload_gbps.is_some_and(|rate| !rate.is_finite() || rate <= 0.0) {
            return Err("[policy] pp_local_reload_gbps must be finite and positive".into());
        }
        if (pp_policy.pp_shrink_grace_s.is_some() || pp_policy.pp_restore.is_some())
            && !crate::policy::shrinks(name)
        {
            return Err("[policy] pp_shrink_grace_s and pp_restore apply only to pp_shrink_restart".into());
        }
        if pp_policy.pp_shrink_grace_s.is_some_and(|s| !s.is_finite() || s < 0.0) {
            return Err("[policy] pp_shrink_grace_s must be finite and nonnegative".into());
        }
        if pp_policy.spotserve_init_s.is_some() && !crate::policy::reshards(name) {
            return Err("[policy] spotserve_init_s applies only to pp_spotserve".into());
        }
        if pp_policy.spotserve_init_s.is_some_and(|s| !s.is_finite() || s < 0.0) {
            return Err("[policy] spotserve_init_s must be finite and nonnegative".into());
        }
        if crate::policy::reshards(name) {
            // Review fix: a run with no PP role has nothing to re-shard (the policy would
            // silently fall back to the non-PP recovery path).
            if !has_pp {
                return Err("pp_spotserve requires a configured PP role (width >= 2)".into());
            }
            // Review r3 (N7): re-shard legs cross the instance NICs on a named protocol.
            if self.network.handoff_protocol == "off" {
                return Err("pp_spotserve moves weights and KV between nodes: \
                            network.handoff_protocol must not be \"off\"".into());
            }
            // pp.md §6.5 (b): the re-shard needs a pipelined PP role (width >= 2) and its
            // prevalidated candidate layouts; P = 1 engines have no batch-boundary freeze.
            for &(role, r) in &roles {
                if self.role_uses_pp(r) && r.pp < 2 {
                    return Err(format!("role {role}: pp_spotserve needs a PP width of at least 2"));
                }
            }
        }
        for a in [
            &self.runs.artifacts.requests,
            &self.runs.artifacts.sessions,
            &self.runs.artifacts.flows,
        ] {
            if a != "none" && a != "full" {
                return Err(format!(
                    "artifacts {a:?}: only \"none\" and \"full\" are supported (sampling needs a \
                     registered key family, schemas §0.5)"
                ));
            }
        }
        Ok(engines)
    }
}

/// Resolves `p` against `base` unless absolute.
pub fn resolve(base: &Path, p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base.join(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidate_variant_and_scheduler_profile_are_optional_identity_keys() {
        let base = "policy = \"drain\"\n[aggregated]\ninstance_type = \"p5.48xlarge\"\n\
                    replicas = 2\nspot_fraction = 1.0\n";
        let c: CandidateConfig = toml::from_str(base).unwrap();
        assert!(c.variant.is_none() && c.scheduler_profile.is_none());
        let c: CandidateConfig = toml::from_str(&format!(
            "variant = \"fp8dyn\"\nscheduler_profile = \"kv_derived\"\n{base}"
        ))
        .unwrap();
        assert_eq!(c.variant.as_deref(), Some("fp8dyn"));
        assert_eq!(c.scheduler_profile.as_deref(), Some("kv_derived"));
        assert!(toml::from_str::<CandidateConfig>(&format!("variantx = \"a\"\n{base}")).is_err());
    }

    #[test]
    fn network_streams_and_loader() {
        let n: Network = toml::from_str("").unwrap();
        assert_eq!(n.parallel_streams, Streams::Auto);
        assert_eq!(n.loader, "streaming");
        // 141 GB of Llama-3.1-70B BF16 -> 36 streams; 16 GB -> 4; tiny -> 1.
        assert_eq!(Streams::Auto.resolve(141_000_000_000), 36);
        assert_eq!(Streams::Auto.resolve(16_000_000_000), 4);
        assert_eq!(Streams::Auto.resolve(1), 1);
        let n: Network = toml::from_str("parallel_streams = 16").unwrap();
        assert_eq!(n.parallel_streams.resolve(1), 16);
        assert!(toml::from_str::<Network>("parallel_streams = \"many\"").is_err());
        assert!(toml::from_str::<Network>("parallel_streams = 0").is_err());
        assert!(toml::from_str::<Network>("loader_x = 1").is_err());
    }

    /// Deserialization calibration: default host cap 4.3 GB/s, auto per-GPU 1.1 GB/s, and the
    /// auto per-GPU rate scales with a `deser_gbps` sensitivity.
    #[test]
    fn deser_per_gpu_defaults() {
        let n: Network = toml::from_str("").unwrap();
        assert_eq!(n.deser_scope, "per_gpu");
        assert!((n.deser_gbps - 34.4).abs() < 1e-9);
        let g = n.deser_gbps_per_gpu.resolve(n.deser_gbps);
        assert!((g - 8.8).abs() < 1e-9, "{g}");
        let n: Network = toml::from_str("deser_gbps = 200").unwrap();
        assert!((n.deser_gbps_per_gpu.resolve(n.deser_gbps) - 200.0 * 1.1 / 4.3).abs() < 1e-9);
        let n: Network = toml::from_str("deser_gbps_per_gpu = 4").unwrap();
        assert_eq!(n.deser_gbps_per_gpu, PerGpuDeser::Gbps(4.0));
        assert!(toml::from_str::<Network>("deser_gbps_per_gpu = 0").is_err());
        assert!(toml::from_str::<Network>("deser_gbps_per_gpu = \"fast\"").is_err());
    }

    /// SPOTLAB: patch 7. `[network] sharing`, class tables, handoff_flow_cap.
    #[test]
    fn network_flow_sharing() {
        let n: Network = toml::from_str("").unwrap();
        assert_eq!(n.sharing_policy().unwrap(), SharingPolicy::default());
        assert!(n.protocol_flow_cap().unwrap()); // default is "protocol" (realistic per-flow cap)
        let n: Network = toml::from_str(
            "sharing = \"weighted\"\nclass_weights = { rec = 3, wl = 0.5 }\n\
             class_priority = { rec = 0, handoff = 1 }\nhandoff_flow_cap = \"protocol\"",
        )
        .unwrap();
        let p = n.sharing_policy().unwrap();
        assert_eq!(p.mode, SharingMode::Weighted);
        assert_eq!(p.weights, [1.0, 3.0, 0.5, 1.0]);
        assert_eq!(p.priority, [1, 0, 2, 3]);
        assert!(n.protocol_flow_cap().unwrap());
        let bad = |s: &str| toml::from_str::<Network>(s).unwrap().sharing_policy().is_err();
        assert!(bad("sharing = \"fair\""));
        assert!(bad("class_weights = { video = 1 }"));
        assert!(bad("class_weights = { handoff = 0, rec = 0, wl = 0, offload = 0 }"));
        assert!(bad("class_priority = { gpu = 1 }"));
        let n: Network = toml::from_str("handoff_flow_cap = \"rdma\"").unwrap();
        assert!(n.protocol_flow_cap().is_err());
    }

    fn ws(s: &str) -> Result<WeightSource, String> {
        toml::from_str::<Network>(s)
            .map_err(|e| e.to_string())
            .map(|n| n.weight_source())
    }

    #[test]
    fn weight_source_forms() {
        // Default: catalog per-client, no shared edge.
        let w = ws("").unwrap();
        assert_eq!(
            w,
            WeightSource {
                per_client_gbps: PerClient::Catalog,
                aggregate_gbps: Aggregate::Inf
            }
        );
        let w = ws("weight_source = { per_client_gbps = 40, aggregate_gbps = 200.5 }").unwrap();
        assert_eq!(w.per_client_gbps, PerClient::Gbps(40.0));
        assert_eq!(w.aggregate_gbps, Aggregate::Gbps(200.5));
        let w =
            ws("weight_source = { per_client_gbps = \"catalog\", aggregate_gbps = \"inf\" }").unwrap();
        assert_eq!(w, WeightSource::default());
        let w = ws("weight_source = { aggregate_gbps = inf }").unwrap();
        assert_eq!(w.aggregate_gbps.gbps(), f64::INFINITY);
        for bad in [
            // The removed `weight_source_gbps` alias is an unknown key now.
            "weight_source_gbps = 80",
            "weight_source_gbps = 80\nweight_source = { per_client_gbps = 1 }",
            "weight_source = { per_client_gbps = \"inf\" }",
            "weight_source = { aggregate_gbps = \"catalog\" }",
            "weight_source = { per_client_gbps = 0 }",
            "weight_source = { aggregate_gbps = -1 }",
            "weight_source = { per_client = 1 }",
        ] {
            assert!(ws(bad).is_err(), "{bad}");
        }
        assert_eq!(PerClient::Catalog.resolve(Some(16.8)), (16.8, "catalog"));
        assert_eq!(
            PerClient::Catalog.resolve(None),
            (DEFAULT_WEIGHT_SOURCE_GBPS, "default")
        );
        assert_eq!(PerClient::Gbps(3.0).resolve(Some(16.8)), (3.0, "config"));
    }

    fn engine(s: &str) -> EngineConfig {
        toml::from_str(&format!("model = \"m.toml\"\n{s}")).unwrap()
    }

    const SCHED: &str = "[scheduler]\nmax_num_batched_tokens = 8192\nmax_num_seqs = 64\n\
                         block_size = 64\npolicy = \"fcfs\"\nenable_chunked_prefill = true\n";

    #[test]
    fn engine_role_subtables_override_and_merge() {
        // No subtables: [engine] applies to every role.
        let e = engine(&format!("hardware = \"h100\"\nkv_blocks = 100\n{SCHED}"));
        for r in [Role::Aggregated, Role::Prefill, Role::Decode] {
            let re = e.for_role(r).unwrap();
            assert_eq!((re.hardware.as_str(), re.kv_blocks), ("h100", 100));
            assert_eq!(re.scheduler.max_num_seqs, 64);
        }
        let e = engine(&format!(
            "hardware = \"h100\"\nkv_blocks = 100\nspec = \"a.bin\"\nsystems = \"s\"\n{SCHED}\
             [decode]\nhardware = \"h200\"\nkv_blocks = 300\nspec = \"b.bin\"\n\
             scheduler = {{ max_num_seqs = 256 }}\n"
        ));
        let p = e.for_role(Role::Prefill).unwrap();
        let d = e.for_role(Role::Decode).unwrap();
        assert_eq!((p.hardware.as_str(), p.kv_blocks), ("h100", 100));
        assert_eq!((d.hardware.as_str(), d.kv_blocks), ("h200", 300));
        assert_eq!(p.spec, Some(PathBuf::from("a.bin")));
        assert_eq!(d.spec, Some(PathBuf::from("b.bin")));
        assert_eq!(d.systems, Some(PathBuf::from("s")));
        assert_eq!((p.scheduler.max_num_seqs, d.scheduler.max_num_seqs), (64, 256));
        assert_eq!(d.scheduler.max_num_batched_tokens, 8192, "merged key by key");
        // Subtables need a P/D role; keys must resolve somewhere.
        assert!(e.for_role(Role::Aggregated).is_err());
        let e = engine(&format!("kv_blocks = 1\n{SCHED}[prefill]\nhardware = \"h100\"\n"));
        assert!(e.for_role(Role::Prefill).is_ok());
        assert!(e.for_role(Role::Decode).is_err(), "decode has no hardware");
        assert!(engine("hardware = \"h100\"\nkv_blocks = 1")
            .for_role(Role::Aggregated)
            .is_err());
        assert!(toml::from_str::<EngineConfig>("model = \"m\"\n[prefill]\nrouter = 1").is_err());
        let e = engine(&format!("hardware = \"h100\"\nkv_blocks = 1\n{SCHED}max_num_seqz = 1\n"));
        assert!(e.for_role(Role::Aggregated).is_err(), "unknown scheduler key");
    }

    /// SPOTLAB: patch 16 (spec). `[roles.<role>.spec]` maps to a fixed-width IL config.
    #[test]
    fn spec_role_maps_to_il() {
        use inference_lab::config::{AcceptanceModel, GammaPolicy};
        let r: std::collections::BTreeMap<String, RoleExtras> = toml::from_str(
            "[aggregated.spec]\nmethod = \"mtp\"\nnextn = 3\n\
             [decode.spec]\nmethod = \"ngram\"\nnextn = 2\nacceptance = 0.6\n\
             [prefill.spec]\nmethod = \"eagle3\"\nnextn = 3\nacceptance = [1.0]\n\
             draft_checkpoint = \"d\"\ndrafter_kv = \"ignored\"\n",
        )
        .unwrap();
        let (c, l) = r["aggregated"].spec.as_ref().unwrap().to_il().unwrap();
        assert_eq!((c.gamma, l, c.policy), (3, 3, GammaPolicy::Fixed));
        assert!(matches!(&c.acceptance, AcceptanceModel::PerPosition { a } if a == &vec![0.85, 0.3, 0.0]));
        assert!(c.drafter.is_none() && c.measured_cost.is_none());
        let (c, l) = r["decode"].spec.as_ref().unwrap().to_il().unwrap();
        assert_eq!(l, 0, "n-gram reserves no lookahead");
        assert!(matches!(&c.acceptance, AcceptanceModel::PerPosition { a } if a == &vec![0.6, 0.6]));
        let (c, _) = r["prefill"].spec.as_ref().unwrap().to_il().unwrap();
        assert!(matches!(&c.acceptance, AcceptanceModel::PerPosition { a } if a == &vec![1.0, 0.0, 0.0]));
        let bad = |t: &str| {
            toml::from_str::<SpecRole>(t)
                .map_err(|e| e.to_string())
                .and_then(|s| s.to_il().map(|_| ()))
                .is_err()
        };
        assert!(bad("method = \"medusa\"\nnextn = 2"));
        assert!(bad("method = \"mtp\"\nnextn = 4"));
        assert!(bad("method = \"eagle3\"\nnextn = 2"), "eagle3 needs its draft checkpoint");
        assert!(bad("method = \"mtp\"\nnextn = 2\nacceptance = [1.5]"));
        assert!(bad("method = \"mtp\"\nnextn = 2\ndrafter_kv = \"maybe\""));
    }

    #[test]
    fn engine_handoff_connector_parsing_and_default() {
        use inference_lab::kv_cache::HandoffConnector;
        let e = engine("");
        assert_eq!(e.handoff_connector, None);
        assert_eq!(e.handoff_connector(), HandoffConnector::Nixl);

        let e = engine("handoff_connector = \"nixl\"\n");
        assert_eq!(e.handoff_connector, Some(HandoffConnector::Nixl));
        assert_eq!(e.handoff_connector(), HandoffConnector::Nixl);

        let e = engine("handoff_connector = \"first_token_with_kv\"\n");
        assert_eq!(e.handoff_connector, Some(HandoffConnector::FirstTokenWithKv));
        assert_eq!(e.handoff_connector(), HandoffConnector::FirstTokenWithKv);

        assert!(toml::from_str::<EngineConfig>(
            "model = \"m.toml\"\nhandoff_connector = \"mooncake\"\n"
        )
        .is_err());
    }
}
