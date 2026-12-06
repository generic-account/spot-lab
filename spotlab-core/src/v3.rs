//! PROVISIONAL copy of the convergence spec §2(f) policy contract (`docs/design/convergence.md`),
//! used by the replica-keyed policies until the shared contract layer lands these items at the
//! crate root. Delete this module when that happens.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::types::{
    Cutover, Endpoint, ExecutionKey, FailKind, FailedInfo, InstanceId, InstanceView, LaunchOutcome,
    LaunchRequest, LayoutId, Market, MigrationId, MigrationReport, PlanScope, PolicyNote,
    ProbeDeferrals, ReplicaId, ReplicaMember, ReplicaState, ReplicaTarget, RequestId,
    RequestProgress, Role, RoleEpoch, RunningView, SlotOccupancy, Time, WorkerRef,
};

pub use crate::types::{
    PpPhysicalLoss as PhysicalLoss, PpPhysicalLossKind as PhysicalLossKind,
    PpRetirement as RetirementKind, PpRoleTxnId as RoleTxnId, PpStageInfo as StageInfo,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplicaView {
    pub key: ExecutionKey,
    pub role: Role,
    pub layout: LayoutId,
    pub market: Market,
    pub instance_type: String,
    pub state: ReplicaState,
    pub members: Vec<ReplicaMember>,
    pub slots: Vec<SlotOccupancy>,
    /// Leader worker ref(s) if Serving/Draining.
    pub workers: Vec<WorkerRef>,
    pub draining_since: Option<Time>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlotTarget {
    Vacant,
    Launch(LaunchRequest),
    KeepReservation(InstanceId),
    Use(InstanceId),
    /// Promotes a booted standby instance into this slot.
    PromoteStandby(InstanceId),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplicaPlan {
    pub target: ReplicaTarget,
    pub layout: LayoutId,
    pub slots: Vec<SlotTarget>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub role: Role,
    pub scope: PlanScope,
    pub cutover: Cutover,
    pub replicas: Vec<ReplicaPlan>,
}

/// What `reconfigure` returns synchronously: one entry per `SlotTarget::Launch`, in
/// `(replica index, slot)` order. An `Unavailable` slot stays `Vacant`.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanTicket {
    pub id: ActionId,
    pub launches: Vec<(usize, usize, LaunchOutcome)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LossCause {
    PhysicalLoss { victims: Vec<PhysicalLoss>, head_lost: bool },
    Retirement(RetirementKind),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LostRequest {
    pub req_idx: usize,
    pub id: RequestId,
    pub attempt: u32,
    pub instance: Option<InstanceId>,
    pub reason: FailKind,
    pub failed_at: Time,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReplicaLost {
    pub role: Role,
    /// `None` only for an unassigned standby loss.
    pub failed_execution: Option<ExecutionKey>,
    pub expected_repair: Option<ExecutionKey>,
    pub cause: LossCause,
    pub failures: Vec<LostRequest>,
    pub lead_zero: bool,
    pub occurred_at: Time,
    pub detect_at: Time,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ActionId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionError {
    Unsupported,
    InvalidPlan,
    StaleGeneration,
    StaleRoleEpoch,
    UnavailableTarget,
    Conflict,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ActionOutcome {
    Applied { keys: Vec<ExecutionKey>, transaction: Option<RoleTxnId> },
    Rejected(ActionError),
}

pub trait Ctx {
    fn now(&self) -> Time;

    fn instances(&self) -> Vec<InstanceView>;
    fn instance(&self, id: InstanceId) -> Option<InstanceView>;
    fn replica(&self, id: ReplicaId) -> Option<ReplicaView>;
    fn role_replicas(&self, role: Role) -> Vec<ReplicaView>;
    fn instance_replicas(&self, inst: InstanceId) -> Vec<ExecutionKey>;
    fn role_epoch(&self, role: Role) -> RoleEpoch;
    fn layouts(&self, role: Role) -> Vec<(LayoutId, usize)>;
    fn layout_stages(&self, role: Role, layout: LayoutId) -> Vec<StageInfo>;
    fn resident_stage(&self, inst: InstanceId) -> Option<(LayoutId, usize)>;
    fn replica_kv_bytes(&self, id: ReplicaId) -> u64;
    fn transaction(&self, role: Role) -> Option<RoleTxnId>;
    fn planned_placement(&self, role: Role) -> Vec<((String, Market), usize)>;
    fn request_progress(&self, r: &RequestId) -> Option<RequestProgress>;

    fn flow_estimate_s(&self, bytes: u64, src: &Endpoint, dst: &Endpoint) -> Option<f64>;
    fn migration_estimate_s(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<f64>;
    fn migration_after_estimate_s(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<f64> {
        self.migration_estimate_s(bytes, src, dst)
    }
    fn migration_after_projection(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<(Time, f64)>;
    fn migration_copying(&self, req: &RequestId) -> bool;
    fn handoff_estimate_s(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<f64>;
    fn workers(&self, id: ReplicaId) -> Vec<WorkerRef>;
    fn worker_requests(&self, w: WorkerRef) -> Vec<RunningView>;
    fn worker_free_blocks(&self, w: WorkerRef) -> Option<u64>;
    fn worker_free_seq_slots(&self, w: WorkerRef) -> Option<u32>;
    fn migration_blocks(&self, req: &RequestId) -> Option<u64>;
    fn migration_bytes(&self, req: &RequestId) -> Option<u64>;
    fn prefill_estimate_s(&self, tokens: u32, w: WorkerRef) -> Option<f64>;
    fn decode_step_estimate_s(&self, w: WorkerRef) -> Option<f64>;
    fn expected_commits_per_pass(&self, w: WorkerRef) -> Option<f64>;
    fn worker_gpus(&self, w: WorkerRef) -> Option<u32>;
    fn kv_bytes_for_tokens(&self, w: WorkerRef, tokens: u32) -> Option<u64>;
    fn oracle_target_output_tokens(&self, _req: &RequestId) -> Option<u32> {
        None
    }

    fn reconfigure(&mut self, plan: Plan) -> Result<PlanTicket, ActionError>;
    fn launch_standby(&mut self, r: LaunchRequest) -> LaunchOutcome;
    fn drain_replica(&mut self, key: ExecutionKey);
    fn kill_workers(&mut self, key: ExecutionKey);
    fn terminate(&mut self, inst: InstanceId);
    fn resubmit(&mut self, reqs: &[RequestId], at: Time);
    fn drop_requests(&mut self, reqs: &[RequestId]);
    fn set_timer(&mut self, t: Time, tag: u64);
    fn migrate(&mut self, req: &RequestId, dst: WorkerRef) -> MigrationId;
    fn cancel_migration(&mut self, id: MigrationId);
    fn evict(&mut self, req: &RequestId);
    fn note(&mut self, n: PolicyNote);
    fn fail(&mut self, msg: String) {
        panic!("policy error: {msg}")
    }
}

pub trait RecoveryPolicy: Send {
    fn name(&self) -> &'static str;
    fn on_member_notice(
        &mut self,
        ctx: &mut dyn Ctx,
        execution: Option<ExecutionKey>,
        inst: InstanceId,
        deadline: Time,
    );
    fn on_replica_lost(&mut self, ctx: &mut dyn Ctx, lost: &ReplicaLost) {
        let ids: Vec<_> = lost.failures.iter().map(|f| f.id.clone()).collect();
        if !ids.is_empty() {
            ctx.resubmit(&ids, ctx.now());
        }
    }
    fn on_request_failed(&mut self, ctx: &mut dyn Ctx, failed: &[FailedInfo]) {
        let ids: Vec<_> = failed.iter().map(|f| f.id.clone()).collect();
        if !ids.is_empty() {
            ctx.resubmit(&ids, ctx.now());
        }
    }
    fn on_replica_ready(
        &mut self,
        _ctx: &mut dyn Ctx,
        _execution: Option<ExecutionKey>,
        _standby: Option<InstanceId>,
    ) {
    }
    fn on_replica_drained(&mut self, _ctx: &mut dyn Ctx, _execution: ExecutionKey) {}
    fn on_timer(&mut self, _ctx: &mut dyn Ctx, _tag: u64) {}
    fn on_migration(&mut self, _ctx: &mut dyn Ctx, _ev: &MigrationReport) {}
    fn on_action(&mut self, _ctx: &mut dyn Ctx, _id: ActionId, _outcome: &ActionOutcome) {}
    fn set_role_targets(&mut self, _targets: &BTreeMap<Role, u32>) {}
    fn probe_deferrals(&self, _role: Role) -> ProbeDeferrals {
        ProbeDeferrals::default()
    }
}
