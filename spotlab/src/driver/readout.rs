//! What the output writers read from the replica runtime (docs/design/convergence.md §2g).
//!
//! A contract file: the record types of `outputs.v3` that the runtime produces, and the
//! read-only [`RuntimeReadout`] trait the writers consume them through. The writers never reach
//! into runtime state directly, so they can be built and tested against a fixture.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use spotlab_core::{ExecutionKey, InstanceId, LayoutId, ReplicaLost, ReplicaState, Role, Time};

/// How a replica's members get their weights back after a restart.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReloadMode {
    /// Every member reloads from remote storage.
    RemoteAll,
    /// Surviving members reload from their local checkpoint; only replacements go remote.
    #[default]
    LocalSurvivors,
}

/// One replica transition (`replica_events.parquet`).
#[derive(Clone, Debug)]
pub struct ReplicaEventRec {
    pub time: Time,
    pub key: ExecutionKey,
    pub role: Role,
    /// `"planned"`, `"attached"`, `"joined"`, `"drained"`, `"invalidated"` or `"retired"`.
    pub transition: &'static str,
    pub state: ReplicaState,
    /// Member slots of the execution's layout (`W`).
    pub width: usize,
    pub layout: LayoutId,
    /// Engine worker (global id) of the execution, once attached.
    pub worker: Option<u32>,
    /// Occupants in slot order.
    pub members: Vec<InstanceId>,
    /// The loss that invalidated the execution (`"invalidated"` rows).
    pub failure: Option<ReplicaLost>,
}

/// Per-role replica accounting (`summary.replicas.<role>`).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct RoleReplicaSummary {
    pub planned_width: usize,
    pub orphaned_replica_s: f64,
    pub reconfiguring_replica_s: f64,
    /// Time serving below `planned_width`, plus the orphaned and reconfiguring time.
    pub degraded_replica_s: f64,
    /// Serving replica-seconds by width.
    pub serving_replica_s_by_p: BTreeMap<usize, f64>,
    pub detect_s: f64,
    pub init_s: f64,
    pub reload: ReloadMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spotserve: Option<serde_json::Value>,
}

/// Per-role detection counters (`summary.detection.by_role.<role>`).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct RoleDetectStats {
    pub detect_s: f64,
    /// Zero-lead kills whose detection was deferred by `detect_s`.
    pub deferred_kills: u64,
    /// Requests routed to a dead, undetected worker.
    pub routed_to_dead: u64,
    /// Requests failed at a detection (kill-time and window failures).
    pub failed_at_detect: u64,
}

/// One occupied member slot of an installed replica.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemberRow {
    pub key: ExecutionKey,
    pub role: Role,
    pub slot: u16,
    pub instance: InstanceId,
    /// Engine worker (global id) of the execution, once attached.
    pub worker: Option<u32>,
}

/// Which end of a replica's pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipeEnd {
    /// Stage 0: where requests enter and hand-offs leave from.
    First,
    /// Stage `W - 1`: where requests complete.
    Last,
}

/// Read-only view of the replica runtime for the output writers.
pub trait RuntimeReadout {
    /// Every configured role, in `Role` order.
    fn roles(&self) -> Vec<Role>;
    /// All replica transitions so far, in emission order.
    fn replica_events(&self) -> &[ReplicaEventRec];
    /// Time-integrated per-role replica summary over `[0, end]`.
    fn role_replica_summary(&self, role: Role, end: Time) -> RoleReplicaSummary;
    /// Per-role detection counters; roles with `detect_s == 0` are included.
    fn detect_stats(&self) -> BTreeMap<Role, RoleDetectStats>;
    /// Current members of every installed replica: one row per occupied member slot, by
    /// `(key, slot)`.
    fn replica_members(&self) -> Vec<MemberRow>;
    /// The execution that engine worker `worker` (global id) serves or served.
    fn worker_execution(&self, worker: u32) -> Option<ExecutionKey>;
    /// The member instance of `worker` at one end of its pipeline.
    fn worker_instance(&self, worker: u32, end: PipeEnd) -> Option<InstanceId>;
}
