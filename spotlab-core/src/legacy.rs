//! Pre-convergence policy contract (docs/design/convergence.md §2, "WP0 is additive").
//!
//! The instance-keyed [`Ctx`] / [`RecoveryPolicy`] traits and the types only they use, kept so the
//! driver and the policies compile unchanged while the replica-keyed contract in
//! [`crate::traits`] is built out. The `Pp*` names of renamed types are re-exported here. This
//! module is deleted when the driver switches to the new traits; new code must not use it.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

pub use crate::types::{
    ActionError as PpActionError, ActionId as PpActionId, ActionOutcome as PpActionOutcome,
    PhysicalLoss as PpPhysicalLoss, PhysicalLossKind as PpPhysicalLossKind, Plan as PpPlan,
    RetirementKind as PpRetirement, RoleTxnId as PpRoleTxnId, StageInfo as PpStageInfo,
};
use crate::types::{
    Endpoint, ExecutionKey, FailKind, FailedInfo, InstanceId, InstanceView, LaunchOutcome,
    LaunchRequest, LayoutId, Market, MigrationId, MigrationReport, PolicyNote, ProbeDeferrals,
    ReplicaId, ReplicaMember, ReplicaState, RequestId, RequestProgress, Role, RoleEpoch,
    RunningView, SlotOccupancy, Time, WorkerRef,
};

/// The instance-keyed replica view (`id`, `generation`); replaced by [`crate::types::ReplicaView`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplicaView {
    pub id: ReplicaId,
    /// Execution epoch. Invalidated once when this execution is orphaned.
    pub generation: u64,
    pub state: ReplicaState,
    /// Members in placement order. Today there is one member per replica.
    pub members: Vec<ReplicaMember>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PpReplicaView {
    pub view: ReplicaView,
    pub role: Role,
    pub layout: LayoutId,
    pub market: Market,
    pub instance_type: String,
    pub slots: Vec<SlotOccupancy>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PpStandbyAssignment {
    pub execution: ExecutionKey,
    pub slot: usize,
    pub instance: InstanceId,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PpFailureCause {
    PhysicalLoss { victims: Vec<PpPhysicalLoss>, head_lost: bool },
    Retirement(PpRetirement),
    RequestFailure(FailKind),
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PpFailure {
    pub role: Role,
    pub failed_execution: Option<ExecutionKey>,
    pub expected_repair: Option<ExecutionKey>,
    pub cause: PpFailureCause,
    pub failed: Vec<RequestId>,
    pub occurred_at: Time,
    pub detect_at: Time,
}

// ---- policy ----------------------------------------------------------------------------------

/// Driver context handed to recovery policies.
///
/// Reads reflect state at callback entry. Actions are queued and applied in issue order after the
/// callback returns, at the same t, before the next §8.2 ordering step. Launch ids are allocated
/// immediately, but `instance(id)` for an id launched in the same callback returns None until the
/// actions are applied.
///
/// Dispatch order at arch §8.2 step 5: for each kill at t (sorted by instance id): `on_kill`, then
/// `on_failed` with that kill's failures; then `on_notice` for live noticed instances. After any
/// callback whose applied actions include `kill_workers` or `terminate`, the driver steps the
/// engine through the push_first kill reports at t and calls `on_failed` with them (recursively;
/// terminates because a worker can be killed once).
///
/// `resubmit` / `drop_requests` accept only ids currently held failed in the buffer (otherwise
/// Error). Failed requests neither resubmitted nor dropped stay buffered and are subject to
/// T_abandon / T_gap. `set_timer(t < now)` is an Error.
///
/// `launch`: slot = lowest free slot in (pool, key_ns) at call time; `Unavailable` does not
/// reserve it; attempt = number of earlier `can_launch` calls for (pool, key_ns, slot) in this run.
/// CORE is single-zone (zone from the experiment).
pub trait Ctx {
    fn pp_replica(&self, _id: ReplicaId) -> Option<PpReplicaView> { None }
    fn pp_role_replicas(&self, _role: Role) -> Vec<PpReplicaView> { Vec::new() }
    fn pp_role_epoch(&self, _role: Role) -> Option<RoleEpoch> { None }
    /// The role's prevalidated layouts with their widths, the planned layout first, then any
    /// narrower restart layouts (pp.md §6.5 "Restart smaller on survivors") by decreasing width.
    fn pp_layouts(&self, _role: Role) -> Vec<(LayoutId, usize)> { Vec::new() }
    fn reconfigure_pp(&mut self, _plan: PpPlan) -> Result<PpActionId, PpActionError> {
        Err(PpActionError::Unsupported)
    }
    fn assign_pp_standby(&mut self, _assignment: PpStandbyAssignment) -> Result<PpActionId, PpActionError> {
        Err(PpActionError::Unsupported)
    }
    /// SPOTLAB: PP recovery (b), SpotServe-style re-shard (pp.md §6.5). Per-stage decoder
    /// layers and weight bytes of one of the role's prevalidated layouts.
    fn pp_layout_stages(&self, _role: Role, _layout: LayoutId) -> Vec<PpStageInfo> { Vec::new() }
    /// The PP stage `(layout, slot)` whose weights are GPU-resident on `inst` (its last loaded
    /// stage, kept while the instance lives), if any.
    fn pp_resident(&self, _inst: InstanceId) -> Option<(LayoutId, usize)> { None }
    /// Logical bytes of the decoding contexts the serving replica `id` holds (0 otherwise).
    fn pp_replica_kv_bytes(&self, _id: ReplicaId) -> u64 { 0 }
    /// The role-wide transaction in flight for `role`, if any.
    fn pp_transaction(&self, _role: Role) -> Option<PpRoleTxnId> { None }
    /// The warm fleet's replica members of `role` per (zone, market) (its planned placement).
    fn pp_planned_placement(&self, _role: Role) -> Vec<((String, Market), usize)> { Vec::new() }

    fn now(&self) -> Time;
    /// Owned, sorted by id.
    fn instances(&self) -> Vec<InstanceView>;
    fn instance(&self, id: InstanceId) -> Option<InstanceView>;
    /// Replicas placed on `inst`, in placement order, including orphaned placements.
    fn replicas(&self, _inst: InstanceId) -> Vec<ReplicaView> {
        Vec::new()
    }
    fn request_progress(&self, r: &RequestId) -> Option<RequestProgress>;
    /// Seconds a generic `rec`-class flow of `bytes` from `src` to `dst` would take from now. It
    /// infers no transfer intent from the endpoint kinds: a decode migration is priced by
    /// [`Ctx::migration_estimate_s`], a hand-off by [`Ctx::handoff_estimate_s`].
    fn flow_estimate_s(&self, bytes: u64, src: &Endpoint, dst: &Endpoint) -> Option<f64>;
    /// Seconds a decode-migration copy of `bytes` from worker `src` to worker `dst` would take
    /// from now, on the path, cap and source notice deadline `submit_migration` uses, sharing the
    /// network with the flows in flight. Default: `flow_estimate_s` between the two workers.
    fn migration_estimate_s(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<f64> {
        self.flow_estimate_s(bytes, &Endpoint::Worker(src), &Endpoint::Worker(dst))
    }
    fn drain(&mut self, inst: InstanceId);
    /// IL workers only; the instance stays (provider-terminated later).
    fn kill_workers(&mut self, inst: InstanceId);
    /// User-initiated (billed; forfeits refund).
    fn terminate(&mut self, inst: InstanceId);
    /// Slot freed at kill/terminate; lowest free slot reused.
    fn launch(&mut self, r: LaunchRequest) -> LaunchOutcome;
    fn promote_standby(&mut self, inst: InstanceId);
    fn resubmit(&mut self, reqs: &[RequestId], at: Time);
    /// Status "dropped".
    fn drop_requests(&mut self, reqs: &[RequestId]);
    fn set_timer(&mut self, t: Time, tag: u64);
    /// Typed OPF note (availability.md §3.5.3): buffered as `Action::Note` at the call position,
    /// written as an `opf_note` row when applied (`[outputs] policy_notes`). Call it after the
    /// actions it describes. Test doubles ignore it.
    fn note(&mut self, n: PolicyNote);
    /// Fail the run with a policy error (availability.md §3.5.3 error channel). The default panics
    /// (test doubles); the driver records `msg` and the run returns `Err("policy error: …")` after
    /// the callback.
    fn fail(&mut self, msg: String) {
        panic!("policy error: {msg}")
    }

    // ---- decode migration (IL patch 8; docs/design/migration.md §9) ----

    /// The live IL replica leaders of `inst`, sorted.
    fn workers(&self, inst: InstanceId) -> Vec<WorkerRef>;
    /// Requests held by worker `w` (running, then waiting), sorted by id.
    fn worker_requests(&self, w: WorkerRef) -> Vec<RunningView>;
    /// Free KV blocks of `w`, less the blocks `migrate` calls earlier in this callback reserve
    /// there; `None` for an unknown worker.
    fn worker_free_blocks(&self, w: WorkerRef) -> Option<u64>;
    /// Sequence slots `w` has free under its `max_num_seqs` (running requests and inbound
    /// migration shells count), less one per `migrate` call earlier in this callback towards
    /// it; `None` for an unknown worker.
    fn worker_free_seq_slots(&self, w: WorkerRef) -> Option<u32>;
    /// Blocks a migration of `req` would reserve at its destination now.
    fn migration_blocks(&self, req: &RequestId) -> Option<u64>;
    /// Bytes a migration of `req` would move now (IL `sequence_transfer_bytes` at its current
    /// context); `None` unless it is running on a live worker.
    fn migration_bytes(&self, req: &RequestId) -> Option<u64>;
    /// Seconds to prefill `tokens` positions alone on `w` (its pricer); `None` if unknown.
    fn prefill_estimate_s(&self, tokens: u32, w: WorkerRef) -> Option<f64>;
    /// Seconds of one decode step on `w` at its current batch (its pricer).
    fn decode_step_estimate_s(&self, w: WorkerRef) -> Option<f64>;
    /// Expected tokens a decode request on `w` commits per pass: 1 without speculation, else
    /// `1 + a1 + a1·a2 + …` from its pool's acceptance. Time per committed token is
    /// `decode_step_estimate_s / expected_commits_per_pass`.
    fn expected_commits_per_pass(&self, w: WorkerRef) -> Option<f64>;
    /// Migrate running decode request `req` to worker `dst` (deferred). The id is allocated now;
    /// a refusal (`Precondition`, `NoCapacity`) is reported to `on_migration` right after this
    /// callback's actions are applied, at the same t.
    fn migrate(&mut self, req: &RequestId, dst: WorkerRef) -> MigrationId;
    /// Withdraw migration `id` before its freeze (aborts `Policy`); after the freeze an Error.
    fn cancel_migration(&mut self, id: MigrationId);
    /// Evict `req` from its worker (deferred): it fails with `FailKind::Evicted` (at once, or at
    /// its worker's next pass boundary) and reaches `on_failed` to be rerouted. Too late in a
    /// hand-off or a frozen migration: an Error.
    fn evict(&mut self, req: &RequestId);
    /// ORACLE ONLY (arch §5: any oracle is named `oracle_*`): `req`'s target output length, which
    /// no realizable policy may read. Default `None` (a context without oracle access).
    fn oracle_target_output_tokens(&self, _req: &RequestId) -> Option<u32> {
        None
    }
    /// Seconds a decode-migration copy of `bytes` from `src` to `dst` takes once started: the
    /// seconds of [`Ctx::migration_after_projection`] ([`Ctx::migration_estimate_s`] would share
    /// the NIC with the copies ahead of it, or under a priority fill queue behind them). Default:
    /// `migration_estimate_s`.
    fn migration_after_estimate_s(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<f64> {
        self.migration_estimate_s(bytes, src, dst)
    }
    /// Projected `(start, seconds)` of a decode-migration copy of `bytes` from `src` to `dst`
    /// requested now, by the engine's own admission rule: it joins `src`'s replica's migration
    /// queue and gets a slot (`max_concurrent_migrations_per_source`) when the copies ahead that
    /// have begun complete (copies issued but still queued are the caller's to plan, not
    /// counted), then shares the network with every live flow, all projected forward by the
    /// flow model under the active sharing mode (per-flow caps, parallel flows, priority fills;
    /// no other arrivals). `start` (absolute) is when it first moves bytes — so a wait behind a
    /// transient higher-priority flow is counted there, once — and `seconds` its flow time from
    /// then (no setup). Never NaN: `∞` when it never starts or ends. Default:
    /// `(now, migration_after_estimate_s)` (no flow model).
    fn migration_after_projection(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<(Time, f64)> {
        Some((self.now(), self.migration_after_estimate_s(bytes, src, dst)?))
    }
    /// Whether `req`'s migration has a copy flow in flight (`two_phase` phase 1, or the final
    /// flow), visible to the flow estimates. Default `false`.
    fn migration_copying(&self, _req: &RequestId) -> bool {
        false
    }
    /// Seconds a prefill → decode hand-off of `bytes` from prefill worker `src` to decode worker
    /// `dst` would take from now, priced as the `handoff`-class flow it would be (its path, cap
    /// and the source's notice deadline), the in-flight flows projected forward (a hand-off
    /// queued behind others waits for them; `+∞` only on a dead path). Default:
    /// `flow_estimate_s`.
    fn handoff_estimate_s(&self, bytes: u64, src: WorkerRef, dst: WorkerRef) -> Option<f64> {
        self.flow_estimate_s(bytes, &Endpoint::Worker(src), &Endpoint::Worker(dst))
    }
    /// GPUs of worker `w` (its replica world size); `None` if unknown.
    fn worker_gpus(&self, _w: WorkerRef) -> Option<u32> {
        None
    }
    /// Bytes a hand-off or migration of a `tokens`-token sequence from `w` sends; `None` if
    /// unknown.
    fn kv_bytes_for_tokens(&self, _w: WorkerRef, _tokens: u32) -> Option<u64> {
        None
    }
}

/// Recovery policy (§5.5).
pub trait RecoveryPolicy: Send {
    fn supports_pp(&self, _role: Role) -> bool { false }
    fn on_pp_action(&mut self, _ctx: &mut dyn Ctx, _id: PpActionId, _outcome: &PpActionOutcome) {}
    fn on_pp_failure(&mut self, _ctx: &mut dyn Ctx, _failure: &PpFailure) {}
    fn on_replica_drained(&mut self, _ctx: &mut dyn Ctx, _execution: ExecutionKey) {}
    fn on_replica_ready(&mut self, _ctx: &mut dyn Ctx, _execution: ExecutionKey) {}

    fn name(&self) -> &'static str;
    fn on_notice(&mut self, ctx: &mut dyn Ctx, inst: InstanceId, deadline: Time);
    /// `failed` is informational; the failures arrive via `on_failed`.
    fn on_kill(
        &mut self,
        ctx: &mut dyn Ctx,
        inst: InstanceId,
        failed: &[RequestId],
        lead_zero: bool,
    );
    /// Default: resubmit every failed request now.
    fn on_failed(&mut self, ctx: &mut dyn Ctx, failed: &[FailedInfo]) {
        let ids: Vec<_> = failed.iter().map(|f| f.id.clone()).collect();
        let t = ctx.now();
        ctx.resubmit(&ids, t);
    }
    fn on_ready(&mut self, ctx: &mut dyn Ctx, inst: InstanceId);
    fn on_timer(&mut self, _ctx: &mut dyn Ctx, _tag: u64) {}
    /// A migration froze, completed or aborted. Engine-produced reports are dispatched after the
    /// engine step that produced them (arch §8.2 step 1); refusals detected while applying a
    /// callback's actions are dispatched right after those actions, at the same t.
    fn on_migration(&mut self, _ctx: &mut dyn Ctx, _ev: &MigrationReport) {}
    /// A tracked drain completed: every engine replica of `inst` retired gracefully after a
    /// policy `drain` (availability.md §3.5.4). Called only when [`Self::wants_drained`].
    fn on_drained(&mut self, _ctx: &mut dyn Ctx, _inst: InstanceId) {}
    /// Opt-in to drain-complete tracking (`on_drained`); false keeps the driver loop byte-for-byte
    /// the legacy one.
    fn wants_drained(&self) -> bool {
        false
    }
    /// End-of-run probe-deferral counters of `role` (`summary.fleet_mix`; availability.md §5).
    fn probe_deferrals(&self, _role: Role) -> ProbeDeferrals {
        ProbeDeferrals::default()
    }
    /// The fixed per-role target N_target(R) = the warm-start fleet's non-standby instances of R
    /// (both markets), exactly what `summary.fleet_mix.deficit_s` integrates against. Called once
    /// by the driver at construction, before the fleet is set up and before any callback, so a
    /// policy's budget / deficit logic uses the recorder's definition (availability.md §3.5.3).
    fn set_role_targets(&mut self, _targets: &BTreeMap<Role, u32>) {}
}

#[cfg(test)]
mod tests {
    use super::*;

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
        fn request_progress(&self, _: &RequestId) -> Option<RequestProgress> {
            None
        }
        fn flow_estimate_s(&self, _: u64, _: &Endpoint, _: &Endpoint) -> Option<f64> {
            None
        }
        fn drain(&mut self, _: InstanceId) {}
        fn kill_workers(&mut self, _: InstanceId) {}
        fn terminate(&mut self, _: InstanceId) {}
        fn launch(&mut self, _: LaunchRequest) -> LaunchOutcome {
            LaunchOutcome::Unavailable { until: 0.0 }
        }
        fn promote_standby(&mut self, _: InstanceId) {}
        fn resubmit(&mut self, reqs: &[RequestId], at: Time) {
            self.resubmitted.push((reqs.to_vec(), at));
        }
        fn drop_requests(&mut self, _: &[RequestId]) {}
        fn set_timer(&mut self, _: Time, _: u64) {}
        fn note(&mut self, _: PolicyNote) {}
        fn workers(&self, _: InstanceId) -> Vec<WorkerRef> {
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
        fn migrate(&mut self, _: &RequestId, _: WorkerRef) -> MigrationId {
            MigrationId(0)
        }
        fn cancel_migration(&mut self, _: MigrationId) {}
        fn evict(&mut self, _: &RequestId) {}
    }

    struct Noop;
    impl RecoveryPolicy for Noop {
        fn name(&self) -> &'static str {
            "noop"
        }
        fn on_notice(&mut self, _: &mut dyn Ctx, _: InstanceId, _: Time) {}
        fn on_kill(&mut self, _: &mut dyn Ctx, _: InstanceId, _: &[RequestId], _: bool) {}
        fn on_ready(&mut self, _: &mut dyn Ctx, _: InstanceId) {}
    }

    #[test]
    fn default_on_failed_resubmits_now() {
        let mut ctx = RecCtx::default();
        let failed = [
            FailedInfo {
                id: RequestId("0/a".into()),
                instance: Some(InstanceId(1)),
                reason: FailKind::WorkerKilled,
                t: 40.0,
            },
            FailedInfo {
                id: RequestId("0/b".into()),
                instance: None,
                reason: FailKind::NoWorker,
                t: 41.0,
            },
        ];
        Noop.on_failed(&mut ctx, &failed);
        assert_eq!(
            ctx.resubmitted,
            vec![(vec![RequestId("0/a".into()), RequestId("0/b".into())], 42.0)]
        );
    }
}
