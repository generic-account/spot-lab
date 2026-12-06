//! Import surface of the replica-keyed policies: the convergence contract (spec §2f) and the
//! core types they use, all from the `spotlab_core` crate root.

pub use spotlab_core::{
    AbortReason, ActionError, ActionId, ActionOutcome, Ctx, Cutover, Endpoint, EventId,
    ExecutionKey, FailKind, FailedInfo, InstanceId, InstanceSlot, InstanceView, KeyNs,
    LaunchOutcome, LaunchPurpose, LaunchRequest, LayoutId, LifecycleState, LossCause, LostRequest,
    Market, MigrationId, MigrationKind, MigrationReport, NoteReason, Phase, PhysicalLoss,
    PhysicalLossKind, Plan, PlanScope, PlanTicket, PolicyNote, PoolKey, ProbeDeferrals,
    RebalanceTransition, RecoveryOutcome, RecoveryPhase, RecoveryPolicy, ReplicaId, ReplicaLost,
    ReplicaMember, ReplicaPlan, ReplicaState, ReplicaTarget, ReplicaView, RequestId,
    RequestProgress, RetirementKind, Role, RoleEpoch, RoleTxnId, RunningView, SlotOccupancy,
    SlotTarget, StageInfo, Time, WorkerRef,
};
