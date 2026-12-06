//! INTERIM import surface of the replica-keyed policies: the convergence contract (spec §2f)
//! plus the unchanged core types. Once the shared contract layer puts these at the
//! `spotlab_core` crate root, policies import from there and this file goes away.

pub use spotlab_core::v3::*;
pub use spotlab_core::{
    AbortReason, Cutover, Endpoint, EventId, ExecutionKey, FailKind, FailedInfo, InstanceId,
    InstanceSlot, InstanceView, KeyNs, LaunchOutcome, LaunchPurpose, LaunchRequest, LayoutId,
    LifecycleState, Market, MigrationId, MigrationKind, MigrationReport, NoteReason, Phase,
    PlanScope, PolicyNote, PoolKey, ProbeDeferrals, RebalanceTransition, RecoveryOutcome,
    RecoveryPhase, ReplicaId, ReplicaMember, ReplicaState, ReplicaTarget, RequestId,
    RequestProgress, Role, RoleEpoch, RunningView, SlotOccupancy, Time, WorkerRef,
};
