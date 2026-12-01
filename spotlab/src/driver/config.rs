//! The single-run config `run.v2` (schemas §6.1: "the expanded single-run config").
//!
//! The planner (not yet written) expands an `experiment.v2` spec (schemas §5) into one of these per
//! run: every sweep axis is a scalar here. Sections mirror §5; `[engine]` carries the IL-specific
//! pins that `spotlab-ff` reads (model TOML, IL hardware, KV capacity, AISim spec, scheduler,
//! router), so a failure-free `spotlab-run` and `spotlab-ff` can run the same configuration.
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
//! hardware = "h100"
//! kv_blocks = 6000
//! spec = "…/llama3.1_8b_h100_vllm_tp1_kv64.bin"   # optional (aisim feature); absent = IL roofline
//! systems = "…/systems"
//! [engine.scheduler]                # IL SchedulerConfig
//! [engine.router]                   # optional; default kv_aware (entry) / kv_aware_decode (decode)
//!
//! [workload]
//! file = "data/workloads/x.jsonl"
//! form = "request"
//! composition = { op = "replay" }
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
//! policy = "drain"
//! [candidate.aggregated]
//! instance_type = "p5.48xlarge"
//! tp = 1
//! replicas = 8
//! spot_fraction = 1.0
//! standby = 0
//!
//! [lifecycle]
//! boot_s = 120
//! init_s = 90
//! promotion_latency_s = 30
//! standby_weights_resident = true
//!
//! [network]
//! weight_source_gbps = 10
//! deser_gbps = 40
//!
//! [environment]
//! process = { name = "none" }       # or { name = "scripted", events = [ {…env.pool_events.v2…} ] }
//! victim = "fraction"
//! availability = "windowed"
//! discount = 0.6
//!
//! [runs]
//! artifacts = { requests = "full", sessions = "none", flows = "none" }
//! ```

use std::path::{Path, PathBuf};

use serde::Deserialize;
use spotlab_core::{PoolEvent, Role};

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
    pub zone: String,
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
    #[serde(default)]
    pub lifecycle: Lifecycle,
    #[serde(default)]
    pub network: Network,
    #[serde(default)]
    pub environment: EnvironmentConfig,
    #[serde(default)]
    pub runs: Runs,
}

fn d_mode() -> String {
    "failure_free".into()
}

/// IL-specific pins (the fields `spotlab-ff` reads).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineConfig {
    /// IL `ModelSpec` TOML.
    pub model: PathBuf,
    /// IL hardware catalog name (or `ClusterSpec` hardware ref).
    pub hardware: String,
    /// KV capacity per replica, in scheduler blocks.
    pub kv_blocks: u64,
    /// Compiled AISim spec; absent = IL's roofline (labeled, for bounds and tests only).
    #[serde(default)]
    pub spec: Option<PathBuf>,
    #[serde(default)]
    pub systems: Option<PathBuf>,
    pub scheduler: inference_lab::config::SchedulerConfig,
    /// Entry-pool router; default `kv_aware` (arch §8.3).
    #[serde(default)]
    pub router: Option<inference_lab::config::RouterConfig>,
    /// Decode-pool router (P/D); default `kv_aware_decode`.
    #[serde(default)]
    pub decode_router: Option<inference_lab::config::RouterConfig>,
    /// P/D: capacity of the network core between pools, bytes/s.
    #[serde(default)]
    pub kv_link_bw: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkloadConfig {
    pub file: PathBuf,
    #[serde(default = "d_form")]
    pub form: String,
    #[serde(default)]
    pub composition: Composition,
}

fn d_form() -> String {
    "request".into()
}

#[derive(Debug, Clone, Deserialize, Default)]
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

#[derive(Debug, Clone, Deserialize)]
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

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SloConfig {
    pub name: String,
    pub ttft: TtftSlo,
    #[serde(default = "inf")]
    pub tpot_max_s: f64,
    #[serde(default = "inf")]
    pub max_gap_g_s: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TtftSlo {
    pub a_s: f64,
    #[serde(default)]
    pub b_s_per_input_token: f64,
}

#[derive(Debug, Clone, Deserialize)]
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
    pub policy: String,
    #[serde(default)]
    pub pd_ratio: Option<String>,
    #[serde(default)]
    pub multi_instance: Option<String>,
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
    pub instance_type: String,
    #[serde(default = "one")]
    pub tp: u32,
    #[serde(default = "one")]
    pub ep: u32,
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

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lifecycle {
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
            boot_s: d_boot(),
            init_s: d_init(),
            promotion_latency_s: d_promo(),
            standby_weights_resident: true,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Network {
    #[serde(default = "d_wsrc")]
    pub weight_source_gbps: f64,
    #[serde(default = "d_deser")]
    pub deser_gbps: f64,
    #[serde(default = "d_streams")]
    pub parallel_streams: u32,
    #[serde(default)]
    pub burst_s: Option<toml::Value>,
    #[serde(default = "d_eff")]
    pub transport_efficiency: f64,
}

fn d_wsrc() -> f64 {
    10.0
}
fn d_deser() -> f64 {
    40.0
}
fn d_streams() -> u32 {
    8
}
fn d_eff() -> f64 {
    1.0
}

impl Default for Network {
    fn default() -> Self {
        Network {
            weight_source_gbps: d_wsrc(),
            deser_gbps: d_deser(),
            parallel_streams: d_streams(),
            burst_s: None,
            transport_efficiency: d_eff(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct EnvironmentConfig {
    #[serde(default)]
    pub process: ProcessConfig,
    #[serde(default = "d_victim")]
    pub victim: String,
    #[serde(default = "d_avail")]
    pub availability: String,
    /// Overrides the provider `[notice]` (schemas §5 "Notice override").
    #[serde(default)]
    pub notice: Option<NoticeOverride>,
    #[serde(default = "d_discount")]
    pub discount: f64,
    /// Everything else of experiment §5 `[environment]` (h, shape, rho, …), recorded in the
    /// manifest and hashed into `env_id`; consumed by `spotlab_core::env` once merged.
    #[serde(flatten)]
    pub other: std::collections::BTreeMap<String, toml::Value>,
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
            other: Default::default(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoticeOverride {
    pub lead_s: f64,
    #[serde(default)]
    pub p_zero: f64,
}

/// `[environment].process`.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct ProcessConfig {
    /// `none` (failure-free), `scripted` (inline pool events), or a `spotlab_core::env` process
    /// name (not yet merged).
    #[serde(default = "d_none")]
    pub name: String,
    /// `scripted`: events in `env.pool_events.v2` form.
    #[serde(default)]
    pub events: Vec<PoolEvent>,
    #[serde(flatten)]
    pub other: std::collections::BTreeMap<String, toml::Value>,
}

fn d_none() -> String {
    "none".into()
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Runs {
    #[serde(default)]
    pub artifacts: ArtifactsConfig,
}

#[derive(Debug, Clone, Deserialize)]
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

impl RunConfig {
    pub fn from_toml_str(s: &str) -> Result<Self, String> {
        let cfg: RunConfig = toml::from_str(s).map_err(|e| e.to_string())?;
        if cfg.schema != RUN_SCHEMA {
            return Err(format!(
                "unsupported run schema {:?} (want {RUN_SCHEMA})",
                cfg.schema
            ));
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_toml_str(&s).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn validate(&self) -> Result<(), String> {
        let w = &self.windows;
        if !(w.t_warm_s.is_finite() && w.t_end_s.is_finite() && w.t_warm_s < w.t_end_s) {
            return Err("windows: need finite t_warm_s < t_end_s".into());
        }
        if self.workload.form != "request" && self.workload.form != "session" {
            return Err(format!(
                "workload.form {:?}: expected \"request\" or \"session\"",
                self.workload.form
            ));
        }
        for (_, r) in self.candidate.roles()? {
            if !(0.0..=1.0).contains(&r.spot_fraction) {
                return Err("spot_fraction must lie in [0, 1]".into());
            }
            if r.pp != 1 {
                return Err("pp > 1 is DEFER (arch §8.8)".into());
            }
        }
        for a in [&self.runs.artifacts.requests, &self.runs.artifacts.sessions] {
            if a != "none" && a != "full" {
                return Err(format!(
                    "artifacts {a:?}: only \"none\" and \"full\" are supported (sampling needs a \
                     registered key family, schemas §0.5)"
                ));
            }
        }
        Ok(())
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
