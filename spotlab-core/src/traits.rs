//! Core traits of schemas §7 (environment, provider, workload sources, policy).
//!
//! Trait objects carry no serde. IL-dependent pieces (`to_il_request`, `StepPricer`,
//! `RankBatch`) live in IL / `spotlab`, not here.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::CoreError;
use crate::types::{
    ActionError, ActionId, ActionOutcome, Bill, CoverageTotals, Endpoint, ExecutionKey, FailedInfo,
    InstanceId, InstanceSlot, InstanceView, LaunchDecision, LaunchKey, LaunchOutcome,
    LaunchRequest, LayoutId, Market, MigrationId, MigrationReport, Notice, Outcome, Peek,
    PhysicalInstance, Plan, PlanTicket, PolicyNote, PoolEvent, PoolKey, ProbeDeferrals,
    ReplicaId, ReplicaLost, ReplicaView, RequestId, RequestProgress, Role, RoleEpoch,
    RoleTxnId, RunningView, StageInfo, Time, WindowOutcome, WorkerRef,
};
use crate::workload::Release;

// ---- environment -----------------------------------------------------------------------------

/// Exogenous event stream: a pure function of (spec, seed).
pub trait EventStream: Send {
    type Event;
    /// Time of the next event; `None` = exhausted.
    fn peek_time(&self) -> Option<Time>;
    fn next(&mut self) -> Option<Self::Event>;
}

/// Eviction process (§5.2).
pub trait EnvironmentProcess: EventStream<Event = PoolEvent> {
    fn declared_hazard_per_instance_day(&self, pool: &PoolKey) -> Option<f64>;
    /// `true` if the process reads simulator state (excluded from CRN-paired comparisons).
    fn endogenous(&self) -> bool {
        false
    }
}

/// Victim mapping (§5.2).
pub trait VictimModel: Send {
    /// `exposed` excludes already-noticed instances (driver filters), sorted by instance id.
    fn select(&mut self, ev: &PoolEvent, exposed: &[InstanceSlot], seed: u64) -> Vec<InstanceId>;
    /// Describes the CRN keying used (recorded in the manifest).
    fn crn_keys(&self) -> &'static str;
}

/// Capacity availability model (§5.2; docs/design/availability.md §4.3).
pub trait Availability: Send {
    /// Feed one pool event (in time order); reports what the model did with it.
    fn on_event(&mut self, ev: &PoolEvent) -> WindowOutcome;
    fn can_launch(&mut self, t: Time, key: &LaunchKey, live_in_pool: u32) -> LaunchDecision;
    /// Config check of one pool event against this model, for callers that know events up
    /// front (trace replays) or validate them as they arrive. Default: accepted.
    fn validate_event(&self, _ev: &PoolEvent) -> Result<(), CoreError> {
        Ok(())
    }
    /// Merged-union window coverage of `pool` in both scopes, with the run scope clipped to
    /// `[0, sim_end]`. `None` for models without episode windows (always-available, legacy
    /// windowed forms).
    fn coverage(&self, _pool: &PoolKey, _sim_end: Time) -> Option<CoverageTotals> {
        None
    }
    /// Resolved model facts for the manifest (`Null` when there are none).
    fn info(&self) -> serde_json::Value {
        serde_json::Value::Null
    }
}

/// Stationary statistics for arch §6.4, from an environment-only simulation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ReferenceStats {
    /// Shock-cluster rates by total victims k.
    pub r_k: BTreeMap<u32, f64>,
    pub age_at_kill_s: Vec<f64>,
    pub realized_h: BTreeMap<PoolKey, f64>,
    /// Observed per-pool victim compositions of the shock clusters, by total victims k, with
    /// their counts (sorted by composition). The event-conditioned victim composition given k
    /// is drawn from these (arch §6.4).
    #[serde(default)]
    pub compositions: BTreeMap<u32, Vec<ClusterComposition>>,
}

/// One observed shock-cluster composition: victims per pool and how often it occurred.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterComposition {
    pub pools: BTreeMap<PoolKey, u32>,
    pub count: u64,
}

/// Signature of [`reference_stats`] (implemented in [`crate::env::reference`]).
pub type ReferenceStatsFn = fn(
    p: &mut dyn EnvironmentProcess,
    v: &mut dyn VictimModel,
    fleet: &[InstanceSlot],
    replace_delay_s: f64,
    horizon_s: f64,
    seed: u64,
) -> Result<ReferenceStats, CoreError>;

pub use crate::env::reference::reference_stats;

// ---- provider --------------------------------------------------------------------------------

/// Price per instance-second by capacity pool; may be time-varying.
pub trait Pricing: Send + Sync {
    fn price_per_s(&self, pool: &PoolKey, t: Time) -> f64;

    /// First simulation time strictly after `t` at which the billed rate changes.
    fn next_change_after(&self, _pool: &PoolKey, _t: Time) -> Option<Time> {
        None
    }
}

/// Provider billing rules (§5.3). Pure.
pub trait BillingRules: Send + Sync {
    /// Costs time in `[window.0, window.1)`; refunds use `timeline.end` even if it lies after
    /// `window.1`.
    fn bill(&self, inst: &PhysicalInstance, window: (Time, Time), price: &dyn Pricing) -> Bill;
    /// Usage only (run outputs v1 cost attribution `final_bill_split.v1`, schemas §6.7.3): the
    /// per-category charges of the instance's billed time inside `window` (rule 1 of
    /// `aws_linux_v1`), with no minimum/granularity top-up and no refund (`refunded = 0`,
    /// `transfer = 0`). Not additive with `bill`: the settlement `bill(i, W) − Σ gross` carries
    /// the top-up, the refund and any pricing-piece difference.
    fn gross(&self, inst: &PhysicalInstance, window: (Time, Time), price: &dyn Pricing) -> Bill;
    fn refund_horizon_s(&self) -> f64;
}

/// Per provider-initiated loss: notice lead and deadline action (§5.3).
pub trait NoticeModel: Send + Sync {
    /// `seed` is the replication seed `rep_seed`.
    fn notice(&self, ev: &PoolEvent, slot: &InstanceSlot, seed: u64) -> Notice;
}

// ---- workload --------------------------------------------------------------------------------

/// Open-loop source: an exogenous stream of releases.
pub trait OpenLoopSource: EventStream<Event = Release> {}

impl<T: EventStream<Event = Release>> OpenLoopSource for T {}

/// Closed-loop source (NOT an `EventStream`): release times depend on simulated completions.
pub trait SessionSource: Send {
    fn peek(&self) -> Peek;
    fn next_release(&mut self) -> Option<Release>;
    /// `TimedOut` / `Failed` abandon the session.
    fn notify(&mut self, r: &RequestId, o: &Outcome);
}

// ---- policy ----------------------------------------------------------------------------------

/// Driver context handed to recovery policies (replica-keyed; docs/design/convergence.md §2f).
///
/// **Reads** reflect the controller's view at callback entry: a loss that is not yet detected
/// is hidden (the instance still looks alive, its replicas keep their pre-kill state, the role
/// epoch is the pre-kill one) until its detection time (convergence.md §3.3).
///
/// **Actions** are queued and applied in issue order after the callback returns, at the same t.
/// Ids (`ActionId`, launched `InstanceId`s, `MigrationId`) are allocated at the call.
///
/// `resubmit` / `drop_requests` accept ids held failed in the buffer; ids still held for an
/// undetected loss are silently skipped (that loss's `on_replica_lost` replays them); any other
/// id is an Error. Failed requests neither resubmitted nor dropped stay buffered and are subject
/// to T_abandon / T_gap. `set_timer(t < now)` is an Error.
pub trait Ctx {
    fn now(&self) -> Time;

    // ---- fleet reads ----

    /// Owned, sorted by id.
    fn instances(&self) -> Vec<InstanceView>;
    fn instance(&self, id: InstanceId) -> Option<InstanceView>;
    fn replica(&self, id: ReplicaId) -> Option<ReplicaView>;
    /// The role's installed replicas in `ReplicaId` order.
    fn role_replicas(&self, role: Role) -> Vec<ReplicaView>;
    /// Executions with a member slot on `inst`, in `ReplicaId` order: k entries for a packed
    /// W = 1 instance, empty for an unassigned standby.
    fn instance_replicas(&self, inst: InstanceId) -> Vec<ExecutionKey>;
    fn role_epoch(&self, role: Role) -> RoleEpoch;
    /// The role's prevalidated layouts with their widths, the planned layout first, then any
    /// narrower restart layouts by decreasing width.
    fn layouts(&self, role: Role) -> Vec<(LayoutId, usize)>;
    /// Per-stage decoder layers and weight bytes of one of the role's prevalidated layouts.
    fn layout_stages(&self, role: Role, layout: LayoutId) -> Vec<StageInfo>;
    /// The stage `(layout, slot)` whose weights are GPU-resident on `inst`, if any.
    fn resident_stage(&self, inst: InstanceId) -> Option<(LayoutId, usize)>;
    /// Logical bytes of the decoding contexts the serving replica `id` holds (0 otherwise).
    fn replica_kv_bytes(&self, id: ReplicaId) -> u64;
    /// The role-wide transaction in flight for `role`, if any.
    fn transaction(&self, role: Role) -> Option<RoleTxnId>;
    /// The warm fleet's replica members of `role` per (zone, market) (its planned placement).
    fn planned_placement(&self, role: Role) -> Vec<((String, Market), usize)>;
    fn request_progress(&self, r: &RequestId) -> Option<RequestProgress>;

    // ---- network and worker reads ----

    /// Seconds a generic `rec`-class flow of `bytes` from `src` to `dst` would take from now.
    fn flow_estimate_s(&self, bytes: u64, src: &Endpoint, dst: &Endpoint) -> Option<f64>;
    /// Seconds a decode-migration copy of `bytes` from `src` to `dst` would take from now,
    /// sharing the network with the flows in flight. Default: `flow_estimate_s`.
    fn migration_estimate_s(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<f64> {
        self.flow_estimate_s(bytes, &Endpoint::Worker(src), &Endpoint::Worker(dst))
    }
    /// Seconds the copy takes once started (the seconds of [`Ctx::migration_after_projection`]).
    /// Default: `migration_estimate_s`.
    fn migration_after_estimate_s(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<f64> {
        self.migration_estimate_s(bytes, src, dst)
    }
    /// Projected `(start, seconds)` of a decode-migration copy requested now, by the engine's
    /// own admission rule. Never NaN: `∞` when it never starts or ends. Default:
    /// `(now, migration_after_estimate_s)`.
    fn migration_after_projection(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<(Time, f64)> {
        Some((self.now(), self.migration_after_estimate_s(bytes, src, dst)?))
    }
    /// Whether `req`'s migration has a copy flow in flight. Default `false`.
    fn migration_copying(&self, _req: &RequestId) -> bool {
        false
    }
    /// Seconds a prefill → decode hand-off of `bytes` would take from now. Default:
    /// `flow_estimate_s`.
    fn handoff_estimate_s(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<f64> {
        self.flow_estimate_s(bytes, &Endpoint::Worker(src), &Endpoint::Worker(dst))
    }
    /// The live leader worker(s) of replica `id` (empty unless it is serving).
    fn workers(&self, id: ReplicaId) -> Vec<WorkerRef>;
    /// Requests held by worker `w` (running, then waiting), sorted by id.
    fn worker_requests(&self, w: WorkerRef) -> Vec<RunningView>;
    /// Free KV blocks of `w`, less the blocks `migrate` calls earlier in this callback reserve
    /// there; `None` for an unknown worker.
    fn worker_free_blocks(&self, w: WorkerRef) -> Option<u64>;
    /// Sequence slots `w` has free under its `max_num_seqs`, less one per `migrate` call earlier
    /// in this callback towards it; `None` for an unknown worker.
    fn worker_free_seq_slots(&self, w: WorkerRef) -> Option<u32>;
    /// Blocks a migration of `req` would reserve at its destination now.
    fn migration_blocks(&self, req: &RequestId) -> Option<u64>;
    /// Bytes a migration of `req` would move now; `None` unless it is running on a live worker.
    fn migration_bytes(&self, req: &RequestId) -> Option<u64>;
    /// Seconds to prefill `tokens` positions alone on `w` (its pricer); `None` if unknown.
    fn prefill_estimate_s(&self, tokens: u32, w: WorkerRef) -> Option<f64>;
    /// Seconds of one decode step on `w` at its current batch (its pricer).
    fn decode_step_estimate_s(&self, w: WorkerRef) -> Option<f64>;
    /// Expected tokens a decode request on `w` commits per pass (1 without speculation).
    fn expected_commits_per_pass(&self, w: WorkerRef) -> Option<f64>;
    /// GPUs of worker `w` (its replica world size); `None` if unknown.
    fn worker_gpus(&self, _w: WorkerRef) -> Option<u32> {
        None
    }
    /// Bytes a hand-off or migration of a `tokens`-token sequence from `w` sends.
    fn kv_bytes_for_tokens(&self, _w: WorkerRef, _tokens: u32) -> Option<u64> {
        None
    }
    /// ORACLE ONLY (arch §5: any oracle is named `oracle_*`): `req`'s target output length.
    fn oracle_target_output_tokens(&self, _req: &RequestId) -> Option<u32> {
        None
    }

    // ---- actions ----

    /// The one membership action: launch into slots, keep reservations, use live instances and
    /// promote standbys (replaces `reconfigure_pp`, `assign_pp_standby`, `promote_standby` and
    /// the active `launch`). `Err` only for what the caller's own visible view decides
    /// (`Unsupported`, `InvalidPlan`, a generation or role epoch stale against the VISIBLE
    /// state); every other result arrives through [`RecoveryPolicy::on_action`]. Launch
    /// availability is evaluated at the call ([`PlanTicket::launches`]).
    fn reconfigure(&mut self, plan: Plan) -> Result<PlanTicket, ActionError>;
    /// Launch an unassigned standby instance. Slot = lowest free slot in (pool, key_ns) at call
    /// time; `Unavailable` does not reserve it.
    fn launch_standby(&mut self, r: LaunchRequest) -> LaunchOutcome;
    /// Stop routing to the execution and let it finish its work (`on_replica_drained` follows).
    fn drain_replica(&mut self, key: ExecutionKey);
    /// Retire replica `id`: it is not to be repaired. Once its current execution ends (now, if
    /// it has already stopped) it becomes [`ReplicaState::Retired`], releases its reservations
    /// and leaves the role's replica accounting. Retirement does not stop a serving execution
    /// (pair it with `drain_replica` or a notice's drain).
    fn retire_replica(&mut self, id: ReplicaId);
    /// Kill the execution's engine workers; its instances stay.
    fn kill_workers(&mut self, key: ExecutionKey);
    /// User-initiated (billed; forfeits refund).
    fn terminate(&mut self, inst: InstanceId);
    fn resubmit(&mut self, reqs: &[RequestId], at: Time);
    /// Status "dropped".
    fn drop_requests(&mut self, reqs: &[RequestId]);
    fn set_timer(&mut self, t: Time, tag: u64);
    /// Migrate running decode request `req` to worker `dst` (deferred). The id is allocated now;
    /// a refusal is reported to `on_migration` right after this callback's actions are applied.
    fn migrate(&mut self, req: &RequestId, dst: WorkerRef) -> MigrationId;
    /// Withdraw migration `id` before its freeze; after the freeze an Error.
    fn cancel_migration(&mut self, id: MigrationId);
    /// Evict `req` from its worker (deferred): it fails with `FailKind::Evicted` and reaches
    /// `on_request_failed`.
    fn evict(&mut self, req: &RequestId);
    /// Typed policy note, written as an `opf_note` row when applied. Test doubles ignore it.
    fn note(&mut self, n: PolicyNote);
    /// Fail the run with a policy error. The default panics (test doubles).
    fn fail(&mut self, msg: String) {
        panic!("policy error: {msg}")
    }
}

/// Recovery policy (replica-keyed; docs/design/convergence.md §2f). One trait for every width:
/// a single-instance replica is the width-1 case.
pub trait RecoveryPolicy: Send {
    fn name(&self) -> &'static str;
    /// Member `inst` received a positive-lead notice. Called once per affected execution in
    /// `ReplicaId` order (`execution: None` for an unassigned standby), so a packed W = 1
    /// instance yields k calls for one `inst`: dedupe launches by `inst`.
    fn on_member_notice(
        &mut self,
        ctx: &mut dyn Ctx,
        execution: Option<ExecutionKey>,
        inst: InstanceId,
        deadline: Time,
    );
    /// A replica loss (or a standby-only loss) became visible: at the kill for an immediate
    /// loss, at detection for a deferred one. Default: resubmit `lost.failures` now.
    fn on_replica_lost(&mut self, ctx: &mut dyn Ctx, lost: &ReplicaLost) {
        let ids: Vec<_> = lost.failures.iter().map(|f| f.id.clone()).collect();
        if !ids.is_empty() {
            let t = ctx.now();
            ctx.resubmit(&ids, t);
        }
    }
    /// Request failures with no replica loss (`NoWorker`, `Evicted`). Default: resubmit now.
    fn on_request_failed(&mut self, ctx: &mut dyn Ctx, failed: &[FailedInfo]) {
        let ids: Vec<_> = failed.iter().map(|f| f.id.clone()).collect();
        if !ids.is_empty() {
            let t = ctx.now();
            ctx.resubmit(&ids, t);
        }
    }
    /// A replica activated (`execution: Some`, `standby: None`) or an unassigned standby
    /// finished booting (`execution: None`, `standby: Some`).
    fn on_replica_ready(
        &mut self,
        _ctx: &mut dyn Ctx,
        _execution: Option<ExecutionKey>,
        _standby: Option<InstanceId>,
    ) {
    }
    /// A policy `drain_replica` completed: the execution retired gracefully.
    fn on_replica_drained(&mut self, _ctx: &mut dyn Ctx, _execution: ExecutionKey) {}
    fn on_timer(&mut self, _ctx: &mut dyn Ctx, _tag: u64) {}
    /// A migration froze, completed or aborted. A report caused by a hidden loss is delivered
    /// at that loss's detection, after its `on_replica_lost`.
    fn on_migration(&mut self, _ctx: &mut dyn Ctx, _ev: &MigrationReport) {}
    /// The outcome of `reconfigure` call `id`. An outcome caused by a hidden loss is delivered
    /// at that loss's detection, after its `on_replica_lost`.
    fn on_action(&mut self, _ctx: &mut dyn Ctx, _id: ActionId, _outcome: &ActionOutcome) {}
    /// The fixed per-role target N_target(R) = the warm-start fleet's non-standby instances of
    /// R. Called once at construction, before any callback.
    fn set_role_targets(&mut self, _targets: &BTreeMap<Role, u32>) {}
    /// End-of-run probe-deferral counters of `role` (`summary.fleet_mix`).
    fn probe_deferrals(&self, _role: Role) -> ProbeDeferrals {
        ProbeDeferrals::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{FailKind, LossCause, LostRequest, RetirementKind};

    #[derive(Default)]
    struct RecCtx {
        resubmitted: Vec<(Vec<RequestId>, Time)>,
    }

    impl Ctx for RecCtx {
        fn now(&self) -> Time {
            42.0
        }
        fn instances(&self) -> Vec<InstanceView> {
            Vec::new()
        }
        fn instance(&self, _: InstanceId) -> Option<InstanceView> {
            None
        }
        fn replica(&self, _: ReplicaId) -> Option<ReplicaView> {
            None
        }
        fn role_replicas(&self, _: Role) -> Vec<ReplicaView> {
            Vec::new()
        }
        fn instance_replicas(&self, _: InstanceId) -> Vec<ExecutionKey> {
            Vec::new()
        }
        fn role_epoch(&self, _: Role) -> RoleEpoch {
            RoleEpoch(0)
        }
        fn layouts(&self, _: Role) -> Vec<(LayoutId, usize)> {
            Vec::new()
        }
        fn layout_stages(&self, _: Role, _: LayoutId) -> Vec<StageInfo> {
            Vec::new()
        }
        fn resident_stage(&self, _: InstanceId) -> Option<(LayoutId, usize)> {
            None
        }
        fn replica_kv_bytes(&self, _: ReplicaId) -> u64 {
            0
        }
        fn transaction(&self, _: Role) -> Option<RoleTxnId> {
            None
        }
        fn planned_placement(&self, _: Role) -> Vec<((String, Market), usize)> {
            Vec::new()
        }
        fn request_progress(&self, _: &RequestId) -> Option<RequestProgress> {
            None
        }
        fn flow_estimate_s(&self, _: u64, _: &Endpoint, _: &Endpoint) -> Option<f64> {
            Some(3.0)
        }
        fn workers(&self, _: ReplicaId) -> Vec<WorkerRef> {
            Vec::new()
        }
        fn worker_requests(&self, _: WorkerRef) -> Vec<RunningView> {
            Vec::new()
        }
        fn worker_free_blocks(&self, _: WorkerRef) -> Option<u64> {
            None
        }
        fn worker_free_seq_slots(&self, _: WorkerRef) -> Option<u32> {
            None
        }
        fn migration_blocks(&self, _: &RequestId) -> Option<u64> {
            None
        }
        fn migration_bytes(&self, _: &RequestId) -> Option<u64> {
            None
        }
        fn prefill_estimate_s(&self, _: u32, _: WorkerRef) -> Option<f64> {
            None
        }
        fn decode_step_estimate_s(&self, _: WorkerRef) -> Option<f64> {
            None
        }
        fn expected_commits_per_pass(&self, _: WorkerRef) -> Option<f64> {
            None
        }
        fn reconfigure(&mut self, _: Plan) -> Result<PlanTicket, ActionError> {
            Err(ActionError::Unsupported)
        }
        fn launch_standby(&mut self, _: LaunchRequest) -> LaunchOutcome {
            LaunchOutcome::Unavailable { until: 0.0 }
        }
        fn drain_replica(&mut self, _: ExecutionKey) {}
        fn retire_replica(&mut self, _: ReplicaId) {}
        fn kill_workers(&mut self, _: ExecutionKey) {}
        fn terminate(&mut self, _: InstanceId) {}
        fn resubmit(&mut self, reqs: &[RequestId], at: Time) {
            self.resubmitted.push((reqs.to_vec(), at));
        }
        fn drop_requests(&mut self, _: &[RequestId]) {}
        fn set_timer(&mut self, _: Time, _: u64) {}
        fn migrate(&mut self, _: &RequestId, _: WorkerRef) -> MigrationId {
            MigrationId(0)
        }
        fn cancel_migration(&mut self, _: MigrationId) {}
        fn evict(&mut self, _: &RequestId) {}
        fn note(&mut self, _: PolicyNote) {}
    }

    struct Noop;
    impl RecoveryPolicy for Noop {
        fn name(&self) -> &'static str {
            "noop"
        }
        fn on_member_notice(&mut self, _: &mut dyn Ctx, _: Option<ExecutionKey>, _: InstanceId, _: Time) {}
    }

    fn lost(failures: Vec<LostRequest>) -> ReplicaLost {
        let key = ExecutionKey { replica: ReplicaId(0), generation: 1 };
        ReplicaLost {
            role: Role::Aggregated,
            failed_execution: Some(key),
            expected_repair: Some(ExecutionKey { generation: 2, ..key }),
            cause: LossCause::Retirement(RetirementKind::PolicyKillWorkers),
            failures,
            lead_zero: false,
            occurred_at: 40.0,
            detect_at: 42.0,
        }
    }

    #[test]
    fn default_on_replica_lost_resubmits_in_replay_order() {
        let mut ctx = RecCtx::default();
        let f = |i: usize, id: &str| LostRequest {
            req_idx: i,
            id: RequestId(id.into()),
            attempt: 0,
            instance: Some(InstanceId(1)),
            reason: FailKind::WorkerKilled,
            failed_at: 40.0,
        };
        Noop.on_replica_lost(&mut ctx, &lost(vec![f(3, "0/b"), f(1, "0/a")]));
        assert_eq!(
            ctx.resubmitted,
            vec![(vec![RequestId("0/b".into()), RequestId("0/a".into())], 42.0)]
        );
        // No failures: nothing is resubmitted (not even an empty list).
        Noop.on_replica_lost(&mut ctx, &lost(Vec::new()));
        assert_eq!(ctx.resubmitted.len(), 1);
    }

    #[test]
    fn default_on_request_failed_resubmits_now() {
        let mut ctx = RecCtx::default();
        let failed = [FailedInfo {
            id: RequestId("0/a".into()),
            instance: None,
            reason: FailKind::NoWorker,
            t: 41.0,
        }];
        Noop.on_request_failed(&mut ctx, &failed);
        assert_eq!(ctx.resubmitted, vec![(vec![RequestId("0/a".into())], 42.0)]);
    }

    #[test]
    fn estimate_defaults_chain_to_flow_estimate() {
        let ctx = RecCtx::default();
        let (a, b) = (WorkerRef(0), WorkerRef(1));
        assert_eq!(ctx.migration_estimate_s(1, a, b), Some(3.0));
        assert_eq!(ctx.migration_after_estimate_s(1, a, b), Some(3.0));
        assert_eq!(ctx.migration_after_projection(1, a, b), Some((42.0, 3.0)));
        assert_eq!(ctx.handoff_estimate_s(1, a, b), Some(3.0));
    }

    #[test]
    fn loss_types_round_trip_through_serde() {
        let l = lost(Vec::new());
        let back: ReplicaLost = serde_json::from_str(&serde_json::to_string(&l).unwrap()).unwrap();
        assert_eq!(back, l);
    }
}
