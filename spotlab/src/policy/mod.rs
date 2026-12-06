//! CORE recovery policies (arch §8.4): [`Drain`], [`Replay`], [`OverprovisionFallback`]; and
//! the decode-migration policies [`MigrateAll`] (docs/design/migration.md §4.2, in [`migrate`])
//! and [`Hybrid`] (`jit_hybrid`, `admission_hybrid`, `oracle_admission`: §4.3–§4.4, in
//! [`hybrid`]).
//!
//! All three keep failed requests flowing with the default `on_failed` (resubmit now; the
//! driver's buffer holds them while no worker is active) and replace lost capacity. They see only
//! what [`Ctx`] exposes: no output lengths, no future events.

use std::collections::{BTreeMap, BTreeSet};

pub mod hybrid;
pub mod migrate;
mod opf;
mod pp_restart;
mod pp_shrink;
mod pp_spotserve;
pub mod reshard_plan;
pub mod tags;
pub mod v3;
pub use v3::build_v3;
pub use pp_restart::VllmRestart;
pub use pp_spotserve::PpSpotServe;
pub use pp_shrink::{PpRestore, PpShrinkRestart, ShrinkParams};
pub use hybrid::{Hybrid, HybridKind};
pub use migrate::{MigrateAll, MigrateParams, OutputSurvival, PolicyInputs};
pub use opf::OverprovisionFallback;

use spotlab_core::{
    InstanceId, InstanceView, LaunchOutcome, LaunchPurpose, LaunchRequest, RequestId, Time,
};
use spotlab_core::legacy::{Ctx, RecoveryPolicy};

/// When `Drain` and `Replay` launch the replacement of a lost instance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReplaceAt {
    /// At the provider's kill (the original behavior).
    #[default]
    Kill,
    /// At the notice, so the replacement boots and loads during the lead; a zero-lead loss is
    /// still replaced at its kill.
    Notice,
}

impl std::str::FromStr for ReplaceAt {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "kill" => Ok(ReplaceAt::Kill),
            "notice" => Ok(ReplaceAt::Notice),
            _ => Err(format!("replace_at {s:?}: expected \"kill\" or \"notice\"")),
        }
    }
}

/// `overprovision_fallback` rebalance-to-spot mode (docs/design/availability.md §3.5.3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Rebalance {
    /// An accepted on-demand fallback stays on-demand (legacy).
    #[default]
    None,
    /// Per-fallback probe, pre-spin, commit and drain (SpotHedge / Karpenter mapping).
    Spothedge,
}

impl std::str::FromStr for Rebalance {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "none" => Ok(Rebalance::None),
            "spothedge" => Ok(Rebalance::Spothedge),
            _ => Err(format!(
                "[policy] rebalance {s:?}: expected \"none\" or \"spothedge\""
            )),
        }
    }
}

/// `overprovision_fallback` parameters (run.v2 `[policy]`, availability.md §3.5.3 table, §4.4),
/// resolved and validated by `RunConfig::opf_params`. The defaults are the legacy values.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct OpfParams {
    pub rebalance: Rebalance,
    pub rebalance_probe_s: f64,
    pub rebalance_cooldown_s: f64,
    pub rebalance_budget_frac: f64,
    pub rebalance_drain_timeout_s: f64,
    pub od_fallback: bool,
}

impl Default for OpfParams {
    fn default() -> Self {
        OpfParams {
            rebalance: Rebalance::None,
            rebalance_probe_s: 180.0,
            rebalance_cooldown_s: 0.0,
            rebalance_budget_frac: 0.10,
            rebalance_drain_timeout_s: 600.0,
            od_fallback: true,
        }
    }
}

/// Construction parameters of a policy (run.v2 `[candidate]` / `[policy]`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PolicyParams {
    /// `overprovision_fallback`: replenished standbys keep weights resident.
    pub standby_weights_resident: bool,
    /// `drain` / `replay` / `migrate_all` / `overprovision_fallback`: when the replacement is
    /// launched.
    pub replace_at: Option<ReplaceAt>,
    /// The decode-migration policies (§4.2–§4.4).
    pub migrate: MigrateParams,
    /// `overprovision_fallback` (availability.md §3.5.3).
    pub opf: OpfParams,
    /// `pp_shrink_restart` (pp.md §6.5 "Restart smaller on survivors").
    pub shrink: ShrinkParams,
}

/// Builds a policy by its experiment name. `replace_at` applies to `drain`, `replay`, the
/// migration policies and `overprovision_fallback`; `inputs` carries workload-level fits (the
/// output-length survival, the max-gap SLO).
pub fn by_name(
    name: &str,
    params: &PolicyParams,
    inputs: &PolicyInputs,
) -> Result<Box<dyn RecoveryPolicy>, String> {
    let r = params.replace_at;
    match (name, r) {
        ("vllm_restart", r) => Ok(Box::new(VllmRestart::new(r.unwrap_or_default()))),
        ("pp_shrink_restart", r) => Ok(Box::new(PpShrinkRestart::new(r.unwrap_or_default(), params.shrink))),
        ("pp_spotserve", r) => Ok(Box::new(PpSpotServe::new(r.unwrap_or_default()))),
        ("drain", r) => Ok(Box::new(Drain::new(r.unwrap_or_default()))),
        ("replay", r) => Ok(Box::new(Replay::new(r.unwrap_or_default()))),
        ("migrate_all", r) => Ok(Box::new(MigrateAll::new(
            params.migrate.clone(),
            r.unwrap_or_default(),
            inputs,
        ))),
        ("overprovision_fallback", r) => Ok(Box::new(OverprovisionFallback::with_params(
            params.standby_weights_resident,
            r.unwrap_or_default(),
            params.opf,
        ))),
        ("jit_hybrid" | "admission_hybrid" | "oracle_admission", r) => {
            let kind = match name {
                "jit_hybrid" => HybridKind::Jit,
                "admission_hybrid" => HybridKind::Admission,
                _ => HybridKind::Oracle,
            };
            Ok(Box::new(Hybrid::new(
                kind,
                params.migrate.clone(),
                r.unwrap_or_default(),
                inputs,
            )))
        }
        _ => Err(format!("unknown policy {name:?}")),
    }
}

/// Whether policy `name` supports configured PP roles (pp.md §6.4–§6.5).
pub fn supports_pp(name: &str) -> bool {
    matches!(name, "vllm_restart" | "pp_shrink_restart" | "pp_spotserve")
}

/// Whether policy `name` restarts PP replicas smaller on survivors (its own parameters
/// `pp_shrink_grace_s` and `pp_restore`).
pub fn shrinks(name: &str) -> bool {
    name == "pp_shrink_restart"
}

/// Whether policy `name` reads the prevalidated narrower layouts `[[roles.<role>.pp.shrink]]`
/// (restart smaller on survivors, and the SpotServe-style re-shard's candidate widths).
pub fn reads_narrower_layouts(name: &str) -> bool {
    matches!(name, "pp_shrink_restart" | "pp_spotserve")
}

/// Whether policy `name` is the SpotServe-style role-wide re-shard (pp.md §6.5, option (b)).
pub fn reshards(name: &str) -> bool {
    name == "pp_spotserve"
}

/// Whether policy `name` migrates decode requests (the driver then configures IL's migration
/// mechanism from [`MigrateParams`]).
pub fn migrates(name: &str) -> bool {
    matches!(
        name,
        "migrate_all" | "jit_hybrid" | "admission_hybrid" | "oracle_admission"
    )
}

/// Retry delay when an availability answer carries no future `until`.
const RETRY_S: f64 = 60.0;

/// Launches retried after `Unavailable { until }`, keyed by timer tag.
#[derive(Default)]
struct Retries {
    next_tag: u64,
    pending: BTreeMap<u64, LaunchRequest>,
}

impl Retries {
    fn retry_at(&mut self, ctx: &mut dyn Ctx, req: LaunchRequest, until: Time) {
        let now = ctx.now();
        let t = if until.is_finite() && until > now {
            until
        } else {
            now + RETRY_S
        };
        let tag = self.next_tag;
        self.next_tag += 1;
        self.pending.insert(tag, req);
        ctx.set_timer(t, tag);
    }
}

/// Request for a replacement of `v` (same role, type and market).
fn replacement_of(v: &InstanceView, standby: bool, weights_resident: bool) -> LaunchRequest {
    LaunchRequest {
        role: v.slot.key_ns.role(),
        instance_type: v.slot.pool.instance_type.clone(),
        market: v.market,
        standby,
        weights_resident,
        purpose: if standby { LaunchPurpose::Standby } else { LaunchPurpose::Replacement },
    }
}

/// Launches `req`, retrying at `until` when unavailable.
fn launch_or_retry(ctx: &mut dyn Ctx, retries: &mut Retries, req: LaunchRequest) {
    if let LaunchOutcome::Unavailable { until } = ctx.launch(req.clone()) {
        retries.retry_at(ctx, req, until);
    }
}

/// One-for-one replacement of lost instances at the kill or at the notice ([`ReplaceAt`]);
/// shared by [`Drain`] and [`Replay`].
#[derive(Default)]
struct Replacer {
    at: ReplaceAt,
    retries: Retries,
    /// Noticed instances already replaced at their notice.
    replaced: BTreeSet<InstanceId>,
}

impl Replacer {
    fn replace(&mut self, ctx: &mut dyn Ctx, inst: InstanceId) {
        if let Some(v) = ctx.instance(inst) {
            // Like-for-like: a lost standby is replaced by a standby (same weight residency).
            let req = replacement_of(&v, v.standby, v.standby && v.weights_resident);
            launch_or_retry(ctx, &mut self.retries, req);
        }
    }

    fn on_notice(&mut self, ctx: &mut dyn Ctx, inst: InstanceId) {
        if self.at == ReplaceAt::Notice && self.replaced.insert(inst) {
            self.replace(ctx, inst);
        }
    }

    fn on_kill(&mut self, ctx: &mut dyn Ctx, inst: InstanceId) {
        if !self.replaced.remove(&inst) {
            self.replace(ctx, inst);
        }
    }

    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        if let Some(req) = self.retries.pending.remove(&tag) {
            launch_or_retry(ctx, &mut self.retries, req);
        }
    }
}

/// `Drain`: finish in-flight work until the kill (the driver already stopped admission and
/// re-routed unstarted requests at the notice); the remainder is replayed by the buffer. A
/// replacement is launched at the kill, or at the notice with [`ReplaceAt::Notice`].
#[derive(Default)]
pub struct Drain {
    r: Replacer,
}

impl Drain {
    pub fn new(replace_at: ReplaceAt) -> Self {
        Drain {
            r: Replacer {
                at: replace_at,
                ..Replacer::default()
            },
        }
    }
}

impl RecoveryPolicy for Drain {
    fn name(&self) -> &'static str {
        "drain"
    }
    fn on_notice(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, _deadline: Time) {
        self.r.on_notice(ctx, inst);
    }
    fn on_kill(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, _f: &[RequestId], _lz: bool) {
        self.r.on_kill(ctx, inst);
    }
    fn on_ready(&mut self, _ctx: &mut dyn Ctx, _inst: InstanceId) {}
    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        self.r.on_timer(ctx, tag);
    }
}

/// `Replay`: at the notice, kill the IL workers (not the instance) so their requests are
/// resubmitted elsewhere at once; the instance idles until the provider's kill, staying
/// provider-terminated and refund-eligible. A replacement is launched at the kill, or at the
/// notice with [`ReplaceAt::Notice`].
#[derive(Default)]
pub struct Replay {
    r: Replacer,
}

impl Replay {
    pub fn new(replace_at: ReplaceAt) -> Self {
        Replay {
            r: Replacer {
                at: replace_at,
                ..Replacer::default()
            },
        }
    }
}

impl RecoveryPolicy for Replay {
    fn name(&self) -> &'static str {
        "replay"
    }
    fn on_notice(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, _deadline: Time) {
        ctx.kill_workers(inst);
        self.r.on_notice(ctx, inst);
    }
    fn on_kill(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, _f: &[RequestId], _lz: bool) {
        self.r.on_kill(ctx, inst);
    }
    fn on_ready(&mut self, _ctx: &mut dyn Ctx, _inst: InstanceId) {}
    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        self.r.on_timer(ctx, tag);
    }
}
