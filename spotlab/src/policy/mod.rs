//! Recovery policies (convergence spec §2f; arch §8.4). Every policy is replica-keyed: it sees
//! replicas of any width through one trait, a single-instance replica being the width-1 case.
//! They see only what [`api::Ctx`] exposes: no output lengths, no future events.
//!
//! * [`Drain`] and [`Replay`] keep failed requests flowing (resubmit now; the driver's buffer
//!   holds them while no worker is active) and repair lost replicas in place ([`repair`]).
//!   `vllm_restart` is `drain` under its old name.
//! * [`OverprovisionFallback`] (availability.md §3.5.3), the decode-migration policies
//!   [`migrate::MigrateAll`] and [`hybrid::Hybrid`] (migration.md §4.2–§4.4, their pure pieces
//!   in [`decide`]), and the `P >= 2` reshaping policies [`shrink`] (restart smaller on
//!   survivors) and [`spotserve`] (role-wide re-shard, planned by [`reshard_plan`]).

pub mod api;
pub mod decide;
pub mod hybrid;
pub mod migrate;
mod opf;
pub(crate) mod repair;
pub mod reshard_plan;
pub mod shrink;
pub mod spotserve;
pub mod tags;

use api::{Ctx, ExecutionKey, InstanceId, RecoveryPolicy, ReplicaLost, Time};
use repair::{resubmit_lost, Repair};

pub use decide::{MigrateParams, OutputSurvival, PolicyInputs};
pub use opf::OverprovisionFallback;
pub use shrink::{PpRestore, ShrinkParams};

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

/// `Drain`: in-flight work runs until the loss (the driver already stopped admission and
/// re-routed unstarted requests at the notice); the remainder is replayed by the buffer and
/// the replica is repaired in place.
pub struct Drain {
    name: &'static str,
    r: Repair,
}

impl Drain {
    pub fn new(replace_at: ReplaceAt) -> Self {
        Self::named("drain", replace_at)
    }

    /// The same policy under a configured alias (`vllm_restart`).
    pub fn named(name: &'static str, replace_at: ReplaceAt) -> Self {
        Drain { name, r: Repair::new(replace_at) }
    }
}

impl RecoveryPolicy for Drain {
    fn name(&self) -> &'static str {
        self.name
    }
    fn on_member_notice(&mut self, ctx: &mut dyn Ctx, execution: Option<ExecutionKey>, inst: InstanceId, _deadline: Time) {
        self.r.on_member_notice(ctx, execution, inst);
    }
    fn on_replica_lost(&mut self, ctx: &mut dyn Ctx, lost: &ReplicaLost) {
        resubmit_lost(ctx, lost);
        self.r.on_replica_lost(ctx, lost);
    }
    fn on_replica_ready(&mut self, _ctx: &mut dyn Ctx, execution: Option<ExecutionKey>, _standby: Option<InstanceId>) {
        if let Some(key) = execution {
            self.r.on_replica_ready(key);
        }
    }
    fn on_replica_drained(&mut self, ctx: &mut dyn Ctx, execution: ExecutionKey) {
        self.r.on_replica_drained(ctx, execution);
    }
    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        self.r.on_timer(ctx, tag);
    }
}

/// `Replay`: at the notice, kill the replica's workers (not its instances) so their requests
/// are resubmitted elsewhere at once; the instances idle until the provider takes them,
/// staying provider-terminated and refund-eligible. The replica is repaired in place.
pub struct Replay {
    r: Repair,
}

impl Replay {
    pub fn new(replace_at: ReplaceAt) -> Self {
        Replay { r: Repair::new(replace_at) }
    }
}

impl RecoveryPolicy for Replay {
    fn name(&self) -> &'static str {
        "replay"
    }
    fn on_member_notice(&mut self, ctx: &mut dyn Ctx, execution: Option<ExecutionKey>, inst: InstanceId, _deadline: Time) {
        // Plan the replacement first: the plan names the execution that is still serving.
        self.r.on_member_notice(ctx, execution, inst);
        if let Some(key) = execution {
            ctx.kill_workers(key);
        }
    }
    fn on_replica_lost(&mut self, ctx: &mut dyn Ctx, lost: &ReplicaLost) {
        resubmit_lost(ctx, lost);
        self.r.on_replica_lost(ctx, lost);
    }
    fn on_replica_ready(&mut self, _ctx: &mut dyn Ctx, execution: Option<ExecutionKey>, _standby: Option<InstanceId>) {
        if let Some(key) = execution {
            self.r.on_replica_ready(key);
        }
    }
    fn on_replica_drained(&mut self, ctx: &mut dyn Ctx, execution: ExecutionKey) {
        self.r.on_replica_drained(ctx, execution);
    }
    fn on_timer(&mut self, ctx: &mut dyn Ctx, tag: u64) {
        self.r.on_timer(ctx, tag);
    }
}

/// Builds a replica-keyed policy by its experiment name. `vllm_restart` is an alias of
/// `drain`: the two differ only in the name they report.
pub fn build(
    name: &str,
    params: &PolicyParams,
    inputs: &PolicyInputs,
) -> Result<Box<dyn RecoveryPolicy>, String> {
    let at = params.replace_at.unwrap_or_default();
    match name {
        "drain" => Ok(Box::new(Drain::new(at))),
        "vllm_restart" => Ok(Box::new(Drain::named("vllm_restart", at))),
        "replay" => Ok(Box::new(Replay::new(at))),
        "overprovision_fallback" => {
            Ok(Box::new(OverprovisionFallback::new(params.standby_weights_resident, at, params.opf)))
        }
        "pp_shrink_restart" => Ok(Box::new(shrink::ShrinkRestart::new(at, params.shrink))),
        "pp_spotserve" => Ok(Box::new(spotserve::SpotServe::new(at))),
        "migrate_all" => Ok(Box::new(migrate::MigrateAll::new(params.migrate.clone(), at, inputs))),
        "jit_hybrid" | "admission_hybrid" | "oracle_admission" => {
            let kind = match name {
                "jit_hybrid" => hybrid::HybridKind::Jit,
                "admission_hybrid" => hybrid::HybridKind::Admission,
                _ => hybrid::HybridKind::Oracle,
            };
            Ok(Box::new(hybrid::Hybrid::new(kind, params.migrate.clone(), at, inputs)))
        }
        _ => Err(format!("unknown policy {name:?}")),
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod opf_tests;
#[cfg(test)]
mod pp_tests;
#[cfg(test)]
mod migrate_tests;
