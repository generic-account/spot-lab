//! `ControllerView`: per-cause masking of every controller read (convergence spec §3.3).
//!
//! Pure: it reads only the [`LossPipeline`] masks and the caller's *real* views (built by the
//! driver from `Inst`/`Replica`/engine state) and returns what the policy may see. Until a
//! hidden cause's `detect_at`:
//! * a hidden-dead instance stays listed, alive, with its pre-kill state, notice deadline,
//!   standby and drain flags, and zero load gauges;
//! * a masked replica shows its pre-loss key, `prev_state` (whatever it was), slots and worker;
//! * `role_epoch` is the oldest masked pre-advance epoch;
//! * a dead deferred worker reads as live and idle: no requests, all blocks and seq slots free.
//!
//! Replaces round 3's `ss_loss_visible_at` / `ss_stop_visible_at` / `ss_break_visible_at`
//! (`pp_reshard.rs`) and the `epoch_visible` map: the reshard fence asks
//! [`ControllerView::hidden_causes_for_instances`] instead of computing visibility times.

use std::collections::BTreeSet;

use inference_lab::simulation::WorkerId;
use spotlab_core::{InstanceId, InstanceView, ReplicaId, ReplicaState, Role, RoleEpoch, RunningView, SlotOccupancy, WorkerRef};

use super::loss::{CauseId, HiddenInstSnapshot, HiddenReplicaSnapshot, LossPipeline};
use shim::ReplicaView;

/// WP0 stand-ins (spec §2(f)). Once WP0 lands on `origin/converge`, replace each with a
/// `pub use spotlab_core::...` of the final type; nothing else changes.
pub mod shim {
    use spotlab_core::{
        ExecutionKey, LayoutId, Market, ReplicaMember, ReplicaState, Role, SlotOccupancy, Time,
        WorkerRef,
    };

    /// Final name of `PpPhysicalLoss`.
    pub type PhysicalLoss = spotlab_core::PpPhysicalLoss;
    /// Final name of `PpRetirement`.
    pub type RetirementKind = spotlab_core::PpRetirement;
    /// Final name of `PpActionId`.
    pub type ActionId = spotlab_core::PpActionId;
    /// Final name of `PpActionOutcome` (WP0 adds `ActionError::UnavailableTarget`).
    pub type ActionOutcome = spotlab_core::PpActionOutcome;

    /// Spec §2(f) `ReplicaView` (replaces the old `{ id, generation, state, members }`).
    /// WP0's version derives `Serialize`/`Deserialize`.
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
}

/// Masks controller reads by the pipeline's hidden causes. Callers pass the real views.
#[derive(Clone, Copy)]
pub(crate) struct ControllerView<'a> {
    loss: &'a LossPipeline,
}

impl<'a> ControllerView<'a> {
    pub fn new(loss: &'a LossPipeline) -> Self {
        Self { loss }
    }

    /// The oldest mask on `id`, if it is hidden-dead.
    fn inst_mask(&self, id: InstanceId) -> Option<&'a HiddenInstSnapshot> {
        self.loss.hidden_insts.get(&id).and_then(|v| v.first())
    }

    fn replica_mask(&self, id: ReplicaId) -> Option<&'a HiddenReplicaSnapshot> {
        self.loss.hidden_replicas.get(&id).and_then(|v| v.first())
    }

    /// `instance(id)`: the real view, or the pre-kill snapshot if hidden-dead.
    pub fn instance_view(&self, real: InstanceView) -> InstanceView {
        match self.inst_mask(real.id) {
            Some(s) => InstanceView {
                state: s.prev_state,
                notice_deadline: s.prev_noticed.map(|n| n.1),
                standby: s.prev_standby,
                draining_since: s.prev_draining_since,
                queued: 0,
                running: 0,
                kv_used_frac: 0.0,
                ..real
            },
            None => real,
        }
    }

    /// `instances()`: from `(real view, really alive)` of every known instance, the ones the
    /// controller sees alive (alive or hidden-dead), masked, sorted by id.
    pub fn visible_instances(
        &self,
        all: impl IntoIterator<Item = (InstanceView, bool)>,
    ) -> Vec<InstanceView> {
        let mut out: Vec<InstanceView> = all
            .into_iter()
            .filter(|(v, alive)| *alive || self.is_inst_hidden_dead(v.id))
            .map(|(v, _)| self.instance_view(v))
            .collect();
        out.sort_by_key(|v| v.id);
        out
    }

    /// `replica(id)` / `instance_replicas`: the real view, or the pre-loss snapshot.
    pub fn replica_view(&self, real: ReplicaView) -> ReplicaView {
        let Some(s) = self.replica_mask(real.key.replica) else {
            return real;
        };
        let members = s
            .prev_slots
            .iter()
            .filter_map(|o| match o {
                SlotOccupancy::Attached(m) => Some(m.clone()),
                _ => None,
            })
            .collect();
        ReplicaView {
            key: s.key,
            state: s.prev_state,
            members,
            slots: s.prev_slots.clone(),
            workers: s.prev_worker.map(|w| WorkerRef(w.0)).into_iter().collect(),
            draining_since: s.prev_draining_since,
            ..real
        }
    }

    /// `role_replicas(role)`: masked real views of `role`, `ReplicaId` order.
    pub fn role_replicas(
        &self,
        role: Role,
        reals: impl IntoIterator<Item = ReplicaView>,
    ) -> Vec<ReplicaView> {
        let mut out: Vec<ReplicaView> = reals
            .into_iter()
            .filter(|v| v.role == role)
            .map(|v| self.replica_view(v))
            .collect();
        out.sort_by_key(|v| v.key.replica);
        out
    }

    /// `role_epoch(role)`: the oldest masked pre-advance epoch, else the real one. Role-wide
    /// plans validate `expected` against this (spec §3.3).
    pub fn role_epoch(&self, role: Role, real: RoleEpoch) -> RoleEpoch {
        self.loss
            .hidden_epochs
            .get(&role)
            .and_then(|v| v.iter().map(|e| e.1).min())
            .map_or(real, |e| e.min(real))
    }

    pub fn is_inst_hidden_dead(&self, id: InstanceId) -> bool {
        self.inst_mask(id).is_some()
    }

    /// The hidden causes behind any of `ids` (e.g. a reshard fence, a plan's targets).
    pub fn hidden_causes_for_instances(
        &self,
        ids: impl IntoIterator<Item = InstanceId>,
    ) -> BTreeSet<CauseId> {
        ids.into_iter()
            .filter_map(|id| self.loss.hidden_insts.get(&id))
            .flat_map(|v| v.iter().map(|s| s.cause))
            .collect()
    }

    /// The hidden cause masking replica `id`, if any.
    pub fn hidden_cause_for_replica(&self, id: ReplicaId) -> Option<CauseId> {
        self.replica_mask(id).map(|s| s.cause)
    }

    /// Whether `w` is a dead deferred worker of a hidden cause.
    pub fn is_worker_hidden_dead(&self, w: WorkerRef) -> bool {
        self.loss.hidden_workers.contains_key(&WorkerId(w.0))
    }

    /// Whether the controller sees `w` as live: really live, or dead but hidden.
    pub fn worker_visible_live(&self, w: WorkerRef, real_live: bool) -> bool {
        real_live || self.is_worker_hidden_dead(w)
    }

    /// `worker_requests`: a hidden-dead worker holds nothing.
    pub fn worker_requests(&self, w: WorkerRef, real: Vec<RunningView>) -> Vec<RunningView> {
        if self.is_worker_hidden_dead(w) {
            Vec::new()
        } else {
            real
        }
    }

    /// `worker_free_blocks`: a hidden-dead worker reports all `capacity` blocks free.
    pub fn worker_free_blocks(&self, w: WorkerRef, real: Option<u64>, capacity: u64) -> Option<u64> {
        if self.is_worker_hidden_dead(w) {
            Some(capacity)
        } else {
            real
        }
    }

    /// `worker_free_seq_slots`: a hidden-dead worker reports all `capacity` seq slots free.
    pub fn worker_free_seq_slots(&self, w: WorkerRef, real: Option<u32>, capacity: u32) -> Option<u32> {
        if self.is_worker_hidden_dead(w) {
            Some(capacity)
        } else {
            real
        }
    }

    /// Whether a masked replica looks serving (for policies counting capacity).
    pub fn replica_visibly_serving(&self, real: &ReplicaView) -> bool {
        self.replica_mask(real.key.replica)
            .map_or(real.state, |s| s.prev_state)
            == ReplicaState::Serving
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::loss::tests::{affected, det, key, lost, victim};
    use crate::driver::loss::{HeldReport, PendingDetection};
    use spotlab_core::{
        ExecutionKey, InstanceSlot, KeyNs, LayoutId, PoolKey, LifecycleState, Market, ReplicaMember,
    };

    fn iv(id: u64, state: LifecycleState) -> InstanceView {
        InstanceView {
            id: InstanceId(id),
            slot: InstanceSlot {
                instance: InstanceId(id),
                pool: PoolKey { instance_type: "t".into(), zone: "z".into(), market: Market::Spot },
                key_ns: KeyNs::Active(Role::Aggregated),
                slot: 0,
                age_s: 0.0,
            },
            market: Market::Spot,
            state,
            notice_deadline: None,
            standby: false,
            weights_resident: true,
            queued: 3,
            running: 2,
            kv_used_frac: 0.5,
            launched_s: 0.0,
            draining_since: None,
        }
    }

    fn rv(r: usize, g: u64, state: ReplicaState, worker: Option<u32>) -> ReplicaView {
        ReplicaView {
            key: key(r, g),
            role: Role::Aggregated,
            layout: LayoutId(0),
            market: Market::Spot,
            instance_type: "t".into(),
            state,
            members: vec![],
            slots: vec![SlotOccupancy::Vacant],
            workers: worker.map(WorkerRef).into_iter().collect(),
            draining_since: None,
        }
    }

    fn member(i: u64) -> SlotOccupancy {
        SlotOccupancy::Attached(ReplicaMember { instance: InstanceId(i), gpu_slots: vec![0] })
    }

    fn inst_snap(cause: CauseId, id: u64, t_d: f64) -> HiddenInstSnapshot {
        HiddenInstSnapshot {
            cause,
            id: InstanceId(id),
            prev_state: LifecycleState::Serving,
            prev_noticed: None,
            prev_standby: false,
            prev_draining_since: None,
            detect_at: t_d,
        }
    }

    fn rep_snap(cause: CauseId, k: ExecutionKey, inst: u64, w: u32, epoch: u64, t_d: f64) -> HiddenReplicaSnapshot {
        HiddenReplicaSnapshot {
            cause,
            key: k,
            prev_state: ReplicaState::Serving,
            prev_worker: Some(WorkerId(w)),
            prev_slots: vec![member(inst)],
            prev_draining_since: None,
            prev_role_epoch: RoleEpoch(epoch),
            detect_at: t_d,
        }
    }

    /// Hidden kill of a serving W = 1 replica on instance `inst`, worker `w` (the driver's
    /// order: snapshot, mask, enqueue).
    fn hidden_kill(p: &mut LossPipeline, inst: u64, r: usize, w: u32, t: f64, t_d: f64) -> CauseId {
        let c = p.new_cause();
        p.mask_instance(inst_snap(c, inst, t + t_d));
        p.mask_replica(rep_snap(c, key(r, 0), inst, w, 0, t + t_d));
        p.mask_epoch(Role::Aggregated, c, RoleEpoch(0));
        p.enqueue(det(c, t, t_d, vec![victim(inst)], vec![affected(r, Some(w), vec![lost(r, 0, Some(w), t)])]));
        c
    }

    #[test]
    fn hidden_instance_and_replica_masked_until_detection() {
        let mut p = LossPipeline::new();
        let c = hidden_kill(&mut p, 1, 0, 10, 0.0, 5.0);
        let v = ControllerView::new(&p);
        let insts = v.visible_instances([(iv(1, LifecycleState::Ended), false), (iv(2, LifecycleState::Ended), false)]);
        assert_eq!(insts.len(), 1);
        let i = &insts[0];
        assert_eq!((i.id, i.state, i.queued, i.running, i.kv_used_frac), (InstanceId(1), LifecycleState::Serving, 0, 0, 0.0));
        assert!(v.is_inst_hidden_dead(InstanceId(1)));
        let r = v.replica_view(rv(0, 1, ReplicaState::Orphaned, None));
        assert_eq!((r.key, r.state, r.workers.clone()), (key(0, 0), ReplicaState::Serving, vec![WorkerRef(10)]));
        assert_eq!(r.members.len(), 1);
        assert!(v.worker_visible_live(WorkerRef(10), false));
        assert!(v.worker_requests(WorkerRef(10), vec![]).is_empty());
        assert_eq!(v.worker_free_blocks(WorkerRef(10), Some(3), 100), Some(100));
        assert_eq!(v.worker_free_seq_slots(WorkerRef(10), Some(1), 64), Some(64));
        assert_eq!(v.worker_free_blocks(WorkerRef(11), Some(3), 100), Some(3));
        assert_eq!(v.role_epoch(Role::Aggregated, RoleEpoch(1)), RoleEpoch(0));
        let d = p.pop_due(5.0).unwrap();
        let out = p.finish_detection(d, vec![], 0, |_, _| true);
        assert_eq!(out.cause, c);
        let v = ControllerView::new(&p);
        assert!(v.visible_instances([(iv(1, LifecycleState::Ended), false)]).is_empty());
        assert_eq!(v.replica_view(rv(0, 1, ReplicaState::Orphaned, None)).key, key(0, 1));
        assert!(!v.worker_visible_live(WorkerRef(10), false));
        assert_eq!(v.role_epoch(Role::Aggregated, RoleEpoch(1)), RoleEpoch(1));
    }

    #[test]
    fn replica_mask_keeps_prev_state() {
        let mut p = LossPipeline::new();
        let c = p.new_cause();
        let mut s = rep_snap(c, key(0, 0), 1, 3, 0, 4.0);
        s.prev_state = ReplicaState::Reconfiguring;
        s.prev_worker = None;
        p.mask_replica(s);
        let r = ControllerView::new(&p).replica_view(rv(0, 1, ReplicaState::Orphaned, None));
        assert_eq!(r.state, ReplicaState::Reconfiguring);
        assert!(r.workers.is_empty());
    }

    #[test]
    fn known_and_hidden_coexist() {
        let mut p = LossPipeline::new();
        // Hidden loss on A = 1.
        let c1 = hidden_kill(&mut p, 1, 0, 10, 0.0, 5.0);
        // Known (immediate) loss on B = 2: no masks.
        let c2 = p.new_cause();
        p.enqueue(det(c2, 1.0, 0.0, vec![victim(2)], vec![affected(1, None, vec![])]));
        let v = ControllerView::new(&p);
        let insts = v.visible_instances([(iv(1, LifecycleState::Ended), false), (iv(2, LifecycleState::Ended), false), (iv(3, LifecycleState::Serving), true)]);
        let ids: Vec<u64> = insts.iter().map(|i| i.id.0).collect();
        assert_eq!(ids, vec![1, 3]);
        // A txn fenced on B is known-broken now; one fenced on A is held on c1.
        assert!(v.hidden_causes_for_instances([InstanceId(2)]).is_empty());
        assert_eq!(v.hidden_causes_for_instances([InstanceId(1), InstanceId(2)]), BTreeSet::from([c1]));
        let reps = v.role_replicas(Role::Aggregated, [rv(1, 1, ReplicaState::Orphaned, None), rv(0, 1, ReplicaState::Orphaned, None)]);
        assert_eq!(reps.iter().map(|r| (r.key, r.state)).collect::<Vec<_>>(),
            vec![(key(0, 0), ReplicaState::Serving), (key(1, 1), ReplicaState::Orphaned)]);
        // c2 detects first (t = 1) without touching c1's masks.
        let d = p.pop_due(1.0).unwrap();
        assert_eq!(d.cause, c2);
        p.finish_detection(d, vec![], 0, |_, _| true);
        assert!(ControllerView::new(&p).is_inst_hidden_dead(InstanceId(1)));
    }

    #[test]
    fn role_epoch_oldest_masked() {
        let mut p = LossPipeline::new();
        let (c0, c1) = (p.new_cause(), p.new_cause());
        p.mask_epoch(Role::Decode, c1, RoleEpoch(4));
        p.mask_epoch(Role::Decode, c0, RoleEpoch(3));
        let v = ControllerView::new(&p);
        assert_eq!(v.role_epoch(Role::Decode, RoleEpoch(5)), RoleEpoch(3));
        assert_eq!(v.role_epoch(Role::Prefill, RoleEpoch(5)), RoleEpoch(5));
        p.unmask(c0);
        assert_eq!(ControllerView::new(&p).role_epoch(Role::Decode, RoleEpoch(5)), RoleEpoch(4));
        p.unmask(c1);
        assert_eq!(ControllerView::new(&p).role_epoch(Role::Decode, RoleEpoch(5)), RoleEpoch(5));
    }

    #[test]
    fn packed_w1_all_k_masked_until_detection() {
        let mut p = LossPipeline::new();
        let c = p.new_cause();
        p.mask_instance(inst_snap(c, 7, 3.0));
        for (r, w) in [(5, 25), (3, 23), (4, 24)] {
            p.mask_replica(rep_snap(c, key(r, 0), 7, w, 0, 3.0));
        }
        p.mask_epoch(Role::Aggregated, c, RoleEpoch(0));
        p.enqueue(PendingDetection {
            affected: vec![affected(5, Some(25), vec![]), affected(3, Some(23), vec![]), affected(4, Some(24), vec![])],
            ..det(c, 0.0, 3.0, vec![victim(7)], vec![])
        });
        let reals = || [3, 4, 5].map(|r| rv(r, 1, ReplicaState::Orphaned, None));
        let v = ControllerView::new(&p);
        assert!(v.role_replicas(Role::Aggregated, reals()).iter().all(|r| r.state == ReplicaState::Serving && r.key.generation == 0));
        assert!([23, 24, 25].iter().all(|&w| v.worker_visible_live(WorkerRef(w), false)));
        assert!(p.pop_due(2.9).is_none());
        let d = p.pop_due(3.0).unwrap();
        let out = p.finish_detection(d, vec![], 0, |_, _| true);
        assert_eq!(out.executions.iter().map(|e| e.failed_key.replica.0).collect::<Vec<_>>(), vec![3, 4, 5]);
        let v = ControllerView::new(&p);
        assert!(v.role_replicas(Role::Aggregated, reals()).iter().all(|r| r.state == ReplicaState::Orphaned));
        assert!(!v.worker_visible_live(WorkerRef(23), false));
    }

    #[test]
    fn mixed_lead_at_different_times_reports_execution_once() {
        // PP replica 0 on members A = 1 and B = 2. A dies at t = 0 with zero lead (hidden,
        // t_d = 5); B dies at t = 2 after a noticed lead (immediate).
        let mut p = LossPipeline::new();
        let c0 = hidden_kill(&mut p, 1, 0, 10, 0.0, 5.0);
        let c1 = p.new_cause();
        let adopted = p.adopt_execution(key(0, 0), c1).expect("c0 owns the execution");
        assert_eq!(adopted.kill_failures.len(), 1);
        assert!(p.held_by_other(0, 0, None));
        assert!(p.holds_for(c1, 0, 0) && !p.holds_for(c0, 0, 0));
        p.enqueue(PendingDetection { lead_zero: false, ..det(c1, 2.0, 0.0, vec![victim(2)], vec![adopted]) });
        {
            let v = ControllerView::new(&p);
            // Execution visible as lost now; A still masked as alive.
            assert_eq!(v.replica_view(rv(0, 1, ReplicaState::Orphaned, None)).key, key(0, 1));
            assert_eq!(v.role_epoch(Role::Aggregated, RoleEpoch(1)), RoleEpoch(1));
            assert!(v.is_inst_hidden_dead(InstanceId(1)));
        }
        let d = p.pop_due(2.0).unwrap();
        let out = p.finish_detection(d, vec![], 0, |_, _| true);
        assert_eq!((out.cause, out.executions.len(), out.executions[0].failures.len()), (c1, 1, 1));
        assert!(p.adopt_execution(key(0, 0), c1).is_none());
        // c0 reports only its victim at its own t_d.
        let d = p.pop_due(5.0).unwrap();
        let out = p.finish_detection(d, vec![], 0, |_, _| true);
        assert_eq!((out.cause, out.executions.len(), out.victims.len()), (c0, 0, 1));
        assert!(!ControllerView::new(&p).is_inst_hidden_dead(InstanceId(1)));
        assert!(p.holds.is_empty());
    }

    #[test]
    fn b5_report_for_hidden_target_held_until_detection() {
        use spotlab_core::{PpActionError, PpActionId, PpActionOutcome};
        let mut p = LossPipeline::new();
        hidden_kill(&mut p, 1, 0, 10, 0.0, 5.0);
        let rej = HeldReport::Action(PpActionId(1), PpActionOutcome::Rejected(PpActionError::Conflict));
        let causes = ControllerView::new(&p).hidden_causes_for_instances([InstanceId(1)]);
        assert!(p.hold_report(causes, rej.clone()).is_none());
        let d = p.pop_due(5.0).unwrap();
        let out = p.finish_detection(d, vec![], 0, |_, _| true);
        assert_eq!(out.reports, vec![rej]);
    }
}
