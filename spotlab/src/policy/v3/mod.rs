//! Replica-keyed recovery policies (convergence spec §2f). Every policy sees replicas of any
//! width through one trait; a single-instance replica is the width-1 case.
//!
//! [`Drain`] and [`Replay`] keep failed requests flowing (resubmit now; the driver's buffer
//! holds them while no worker is active) and repair lost replicas in place ([`repair`]).
//! `vllm_restart` is `drain` under its old name.

pub mod api;
mod opf;
pub mod hybrid;
pub mod migrate;
pub(crate) mod repair;
pub mod shrink;
pub mod spotserve;

use api::{Ctx, ExecutionKey, InstanceId, RecoveryPolicy, ReplicaLost, Time};
use repair::{resubmit_lost, Repair};

pub use opf::OverprovisionFallback;

use super::{PolicyInputs, PolicyParams, ReplaceAt};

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
pub fn build_v3(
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
