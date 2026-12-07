//! A scripted policy context ([`MockCtx`]) with a small fleet model, for policy unit tests.

use std::collections::{BTreeMap, BTreeSet};

use crate::policy::v3::api::{
    ActionError, ActionId, ActionOutcome, Ctx, Endpoint, ExecutionKey, FailKind, InstanceId,
    InstanceSlot, InstanceView, KeyNs, LaunchOutcome, LaunchPurpose, LaunchRequest, LayoutId,
    LifecycleState, LossCause, LostRequest, Market, MigrationId, PhysicalLoss, PhysicalLossKind,
    Plan, PlanScope, PlanTicket, PolicyNote, PoolKey, RecoveryPolicy, ReplicaId, ReplicaLost,
    ReplicaMember, ReplicaState, ReplicaTarget, ReplicaView, RequestId, RequestProgress,
    RetirementKind, Role, RoleEpoch, RoleTxnId, RunningView, SlotOccupancy, SlotTarget, StageInfo,
    Time, WorkerRef,
};

/// One action a policy took on a [`MockCtx`], in issue order.
#[derive(Clone, Debug, PartialEq)]
pub enum Act {
    Reconfigure(Plan, Result<PlanTicket, ActionError>),
    LaunchStandby(LaunchRequest, LaunchOutcome),
    /// The driver's own retry of a plan's refused `Launch` slot (no policy callback).
    DriverRetry(LaunchRequest, LaunchOutcome),
    Drain(ExecutionKey),
    KillWorkers(ExecutionKey),
    Terminate(InstanceId),
    Resubmit(Vec<RequestId>, Time),
    Drop(Vec<RequestId>),
    Migrate(RequestId, WorkerRef, MigrationId),
    CancelMigration(MigrationId),
    Evict(RequestId),
    Note(PolicyNote),
    Fail(String),
}

/// A scripted [`Ctx`]. Actions take effect at once and are recorded in [`MockCtx::log`]; the
/// test plays the driver by calling [`MockCtx::notice`], [`MockCtx::kill`],
/// [`MockCtx::activate`], [`MockCtx::fire_timers`] and friends, which update the views and
/// call the policy the way the driver would.
///
/// A plan for a serving replica is staged and replaces its slots when the execution stops; a
/// plan for a stopped replica (or a new one) applies directly. Launches of a market are
/// refused while `unavailable[market] > now`.
#[derive(Default)]
pub struct MockCtx {
    pub now: Time,
    pub insts: BTreeMap<InstanceId, InstanceView>,
    pub replicas: BTreeMap<ReplicaId, ReplicaView>,
    pub epochs: BTreeMap<Role, RoleEpoch>,
    /// Per role: prevalidated layouts, the planned one first. A role with none accepts any
    /// plan width.
    pub layouts: BTreeMap<Role, Vec<(LayoutId, Vec<StageInfo>)>>,
    pub resident: BTreeMap<InstanceId, (LayoutId, usize)>,
    pub kv_bytes: BTreeMap<ReplicaId, u64>,
    pub txn: BTreeMap<Role, RoleTxnId>,
    pub placement: BTreeMap<Role, Vec<((String, Market), usize)>>,
    /// Launch refusals by market: refused with this `until` while it lies in the future.
    pub unavailable: BTreeMap<Market, Time>,
    pub zone: String,
    pub log: Vec<Act>,
    pub timers: Vec<(Time, u64)>,
    /// Outcomes of accepted plans, for [`MockCtx::deliver_outcomes`].
    pub outcomes: Vec<(ActionId, ActionOutcome)>,
    pub requests: BTreeMap<WorkerRef, Vec<RunningView>>,
    pub progress: BTreeMap<RequestId, RequestProgress>,
    /// Target output lengths, answered to `oracle_target_output_tokens`.
    pub targets: BTreeMap<RequestId, u32>,
    staged: BTreeMap<ReplicaId, Vec<SlotOccupancy>>,
    /// Replicas a role-wide plan retired (orphaned for good, off every instance).
    retired: BTreeSet<ReplicaId>,
    /// The driver's retries of refused plan launches: `(time, replica, slot, request)`.
    pub driver_retries: Vec<(Time, ReplicaId, usize, LaunchRequest)>,
    /// The real driver's view of a stopped planned-fleet replica: its attached slots read
    /// vacant (reservations stay), while its old members still map to it for later losses.
    pub stopped_view_vacates: bool,
    /// Old members of stopped replicas (with `stopped_view_vacates`).
    orphan_on: BTreeMap<ReplicaId, BTreeSet<InstanceId>>,
    /// Standbys a plan promoted (a packed neighbour may promote the same one again).
    promoted: BTreeSet<InstanceId>,
    next_inst: u64,
    next_replica: usize,
    next_worker: u32,
    next_action: u64,
    next_mig: u64,
}

fn slot_instance(s: &SlotOccupancy) -> Option<InstanceId> {
    match s {
        SlotOccupancy::Vacant => None,
        SlotOccupancy::PendingLaunch(id) => Some(*id),
        SlotOccupancy::Attached(m) => Some(m.instance),
    }
}

fn launched_id(o: &LaunchOutcome) -> Option<InstanceId> {
    match o {
        LaunchOutcome::Launched(i) | LaunchOutcome::Scheduled { id: i, .. } => Some(*i),
        LaunchOutcome::Unavailable { .. } => None,
    }
}

impl MockCtx {
    pub fn new() -> Self {
        MockCtx { zone: "z1".into(), ..MockCtx::default() }
    }

    fn new_view(&mut self, req: &LaunchRequest, state: LifecycleState) -> InstanceId {
        let id = InstanceId(self.next_inst);
        self.next_inst += 1;
        let key_ns = if req.standby { KeyNs::Standby(req.role) } else { KeyNs::Active(req.role) };
        self.insts.insert(
            id,
            InstanceView {
                id,
                slot: InstanceSlot {
                    instance: id,
                    pool: PoolKey::new(&req.instance_type, &self.zone, req.market).unwrap(),
                    key_ns,
                    slot: id.0 as u32,
                    age_s: 0.0,
                },
                market: req.market,
                state,
                notice_deadline: None,
                standby: req.standby,
                weights_resident: req.weights_resident,
                queued: 0,
                running: 0,
                kv_used_frac: 0.0,
                launched_s: self.now,
                draining_since: None,
            },
        );
        id
    }

    /// Adds a warm instance: `Serving`, or `Standby` when `standby`.
    pub fn add_instance(&mut self, role: Role, instance_type: &str, market: Market, standby: bool) -> InstanceId {
        let req = LaunchRequest {
            role,
            instance_type: instance_type.into(),
            market,
            standby,
            weights_resident: standby,
            purpose: LaunchPurpose::Initial,
        };
        self.new_view(&req, if standby { LifecycleState::Standby } else { LifecycleState::Serving })
    }

    /// Adds a serving replica over `members` (one slot each, in order). Passing the same
    /// instance to several width-1 replicas models a packed instance.
    pub fn add_replica(&mut self, layout: LayoutId, members: &[InstanceId]) -> ReplicaId {
        let first = &self.insts[&members[0]];
        let (role, market, instance_type) =
            (first.slot.key_ns.role(), first.market, first.slot.pool.instance_type.clone());
        let id = ReplicaId(self.next_replica);
        self.next_replica += 1;
        let ms: Vec<ReplicaMember> =
            members.iter().map(|&instance| ReplicaMember { instance, gpu_slots: vec![0] }).collect();
        let worker = WorkerRef(self.next_worker);
        self.next_worker += 1;
        self.replicas.insert(
            id,
            ReplicaView {
                key: ExecutionKey { replica: id, generation: 0 },
                role,
                layout,
                market,
                instance_type,
                state: ReplicaState::Serving,
                slots: ms.iter().cloned().map(SlotOccupancy::Attached).collect(),
                members: ms,
                workers: vec![worker],
                draining_since: None,
            },
        );
        id
    }

    /// `n` warm width-1 replicas of `role`, one `t1` instance each.
    pub fn add_fleet(&mut self, role: Role, market: Market, n: usize) -> Vec<(ReplicaId, InstanceId)> {
        (0..n)
            .map(|_| {
                let i = self.add_instance(role, "t1", market, false);
                (self.add_replica(LayoutId(0), &[i]), i)
            })
            .collect()
    }

    pub fn key(&self, r: ReplicaId) -> ExecutionKey {
        self.replicas[&r].key
    }

    /// Replicas with a slot on `inst` (attached or reserved), in `ReplicaId` order.
    pub fn instance_replicas_of(&self, inst: InstanceId) -> Vec<ReplicaId> {
        self.replicas_on(inst)
    }

    fn replicas_on(&self, inst: InstanceId) -> Vec<ReplicaId> {
        self.replicas
            .values()
            .filter(|r| !self.retired.contains(&r.key.replica))
            .filter(|r| {
                r.slots.iter().any(|s| slot_instance(s) == Some(inst))
                    || (r.state == ReplicaState::Orphaned
                        && self.orphan_on.get(&r.key.replica).is_some_and(|m| m.contains(&inst)))
            })
            .map(|r| r.key.replica)
            .collect()
    }

    fn try_launch(&mut self, req: &LaunchRequest) -> LaunchOutcome {
        match self.unavailable.get(&req.market) {
            Some(&until) if until > self.now => LaunchOutcome::Unavailable { until },
            _ => LaunchOutcome::Launched(self.new_view(req, LifecycleState::Pending)),
        }
    }

    fn apply_plan(&mut self, plan: &Plan) -> Result<PlanTicket, ActionError> {
        if let PlanScope::RoleWide { expected, .. } = &plan.scope {
            if *expected != self.role_epoch(plan.role) {
                return Err(ActionError::StaleRoleEpoch);
            }
        }
        // As the driver: a single-scope plan names exactly one replica, and a promotion takes
        // a booted standby (or one already promoted, for a packed neighbour).
        if plan.scope == PlanScope::Single && plan.replicas.len() != 1 {
            return Err(ActionError::InvalidPlan);
        }
        for rp in &plan.replicas {
            for t in &rp.slots {
                if let SlotTarget::PromoteStandby(i) = t {
                    let ok = self.promoted.contains(i)
                        || self.insts.get(i).is_some_and(|v| v.standby && v.state == LifecycleState::Standby);
                    if !ok {
                        return Err(ActionError::InvalidPlan);
                    }
                }
            }
            if let ReplicaTarget::Existing(key) = rp.target {
                match self.replicas.get(&key.replica) {
                    Some(v) if v.key == key => {}
                    _ => return Err(ActionError::StaleGeneration),
                }
            }
            if self.layouts.contains_key(&plan.role)
                && rp.slots.len() != self.layout_stages(plan.role, rp.layout).len()
            {
                return Err(ActionError::InvalidPlan);
            }
        }
        let id = ActionId(self.next_action);
        self.next_action += 1;
        let mut launches = Vec::new();
        let mut keys = Vec::new();
        for (ri, rp) in plan.replicas.iter().enumerate() {
            let mut slots = Vec::new();
            let mut refused = Vec::new();
            for (si, target) in rp.slots.iter().enumerate() {
                slots.push(match target {
                    SlotTarget::Vacant => SlotOccupancy::Vacant,
                    SlotTarget::Launch(req) => {
                        let out = self.try_launch(req);
                        if let LaunchOutcome::Unavailable { until } = out {
                            refused.push((si, req.clone(), until));
                        }
                        let slot = launched_id(&out).map_or(SlotOccupancy::Vacant, SlotOccupancy::PendingLaunch);
                        launches.push((ri, si, out));
                        slot
                    }
                    SlotTarget::KeepReservation(i) => SlotOccupancy::PendingLaunch(*i),
                    SlotTarget::PromoteStandby(i) => {
                        if let Some(v) = self.insts.get_mut(i) {
                            v.standby = false;
                        }
                        self.promoted.insert(*i);
                        SlotOccupancy::PendingLaunch(*i)
                    }
                    SlotTarget::Use(i) => {
                        let attached = match rp.target {
                            ReplicaTarget::Existing(k) => self.replicas[&k.replica]
                                .slots
                                .iter()
                                .find(|s| matches!(s, SlotOccupancy::Attached(m) if m.instance == *i))
                                .cloned(),
                            ReplicaTarget::New => None,
                        };
                        attached.unwrap_or(SlotOccupancy::PendingLaunch(*i))
                    }
                });
            }
            match rp.target {
                ReplicaTarget::Existing(key) => {
                    let v = self.replicas.get_mut(&key.replica).unwrap();
                    if v.state == ReplicaState::Serving {
                        self.staged.insert(key.replica, slots);
                    } else {
                        // An orphaned execution starts rebuilding (pp.md §6.2), vacant slots
                        // and all: the driver retries their refused launches itself.
                        v.slots = slots;
                        v.layout = rp.layout;
                        v.state = ReplicaState::Reconfiguring;
                        self.orphan_on.remove(&key.replica);
                    }
                    keys.push(key);
                }
                ReplicaTarget::New => {
                    let rid = ReplicaId(self.next_replica);
                    self.next_replica += 1;
                    let first = slots.iter().find_map(slot_instance).and_then(|i| self.insts.get(&i));
                    let (market, instance_type) = first
                        .map(|v| (v.market, v.slot.pool.instance_type.clone()))
                        .unwrap_or((Market::Spot, "t1".into()));
                    let key = ExecutionKey { replica: rid, generation: 0 };
                    self.replicas.insert(
                        rid,
                        ReplicaView {
                            key,
                            role: plan.role,
                            layout: rp.layout,
                            market,
                            instance_type,
                            state: ReplicaState::Reconfiguring,
                            members: Vec::new(),
                            slots,
                            workers: Vec::new(),
                            draining_since: None,
                        },
                    );
                    keys.push(key);
                }
            }
            let replica = keys.last().unwrap().replica;
            for (si, req, until) in refused {
                let at = if until.is_finite() && until > self.now { until } else { self.now + 60.0 };
                self.driver_retries.push((at, replica, si, req));
            }
        }
        let mut transaction = None;
        if let PlanScope::RoleWide { retire, .. } = &plan.scope {
            for k in retire {
                if let Some(v) = self.replicas.get_mut(&k.replica) {
                    v.state = ReplicaState::Orphaned;
                    v.workers.clear();
                    self.retired.insert(k.replica);
                }
            }
            self.epochs.entry(plan.role).or_default().0 += 1;
            let t = RoleTxnId(id.0);
            self.txn.insert(plan.role, t);
            transaction = Some(t);
        }
        self.outcomes.push((id, ActionOutcome::Applied { keys, transaction }));
        Ok(PlanTicket { id, launches })
    }

    // ---- the driver's side of the script ----

    /// Puts `inst` under notice and tells the policy once per replica on it (`ReplicaId`
    /// order), or once with no execution for an unassigned instance.
    pub fn notice(&mut self, p: &mut dyn RecoveryPolicy, inst: InstanceId, deadline: Time) {
        self.insts.get_mut(&inst).unwrap().notice_deadline = Some(deadline);
        let on = self.replicas_on(inst);
        if on.is_empty() {
            p.on_member_notice(self, None, inst, deadline);
        }
        for r in on {
            let key = self.key(r);
            p.on_member_notice(self, Some(key), inst, deadline);
        }
    }

    fn stop(&mut self, r: ReplicaId, gone: Option<InstanceId>) -> (ExecutionKey, ExecutionKey) {
        let staged = self.staged.remove(&r);
        let v = self.replicas.get_mut(&r).unwrap();
        let failed = v.key;
        v.key.generation += 1;
        // Lost or stopped: orphaned, awaiting repair (pp.md §6.2).
        v.state = ReplicaState::Orphaned;
        v.workers.clear();
        v.draining_since = None;
        if let Some(s) = staged {
            v.slots = s;
        }
        for s in v.slots.iter_mut() {
            if gone.is_some() && slot_instance(s) == gone {
                *s = SlotOccupancy::Vacant;
            }
        }
        if self.stopped_view_vacates {
            let old = self.orphan_on.entry(r).or_default();
            for s in v.slots.iter_mut() {
                if let SlotOccupancy::Attached(m) = s {
                    old.insert(m.instance);
                    *s = SlotOccupancy::Vacant;
                }
            }
            v.members.clear();
            if let Some(g) = gone {
                old.remove(&g);
            }
        }
        (failed, v.key)
    }

    fn lost(
        &self,
        role: Role,
        keys: Option<(ExecutionKey, ExecutionKey)>,
        cause: LossCause,
        failures: &[&str],
    ) -> ReplicaLost {
        ReplicaLost {
            role,
            failed_execution: keys.map(|k| k.0),
            expected_repair: keys.map(|k| k.1),
            cause,
            failures: failures
                .iter()
                .enumerate()
                .map(|(i, id)| LostRequest {
                    req_idx: i,
                    id: RequestId((*id).into()),
                    attempt: 0,
                    instance: None,
                    reason: FailKind::WorkerKilled,
                    failed_at: self.now,
                })
                .collect(),
            lead_zero: false,
            occurred_at: self.now,
            detect_at: self.now,
        }
    }

    /// The provider takes `inst`: it ends and every replica on it stops (one
    /// `on_replica_lost` each, in `ReplicaId` order, the first carrying `failures`). An
    /// unassigned instance is reported once with no execution.
    pub fn kill(&mut self, p: &mut dyn RecoveryPolicy, inst: InstanceId, failures: &[&str]) {
        let role = {
            let v = self.insts.get_mut(&inst).unwrap();
            v.state = LifecycleState::Ended;
            v.slot.key_ns.role()
        };
        let cause = LossCause::PhysicalLoss {
            victims: vec![PhysicalLoss { instance: inst, event: None, kind: PhysicalLossKind::ProviderKill }],
            head_lost: true,
        };
        let on = self.replicas_on(inst);
        if on.is_empty() {
            let l = self.lost(role, None, cause, &[]);
            p.on_replica_lost(self, &l);
            return;
        }
        let stopped: Vec<_> = on.into_iter().map(|r| self.stop(r, Some(inst))).collect();
        for (i, keys) in stopped.into_iter().enumerate() {
            let l = self.lost(role, Some(keys), cause.clone(), if i == 0 { failures } else { &[] });
            p.on_replica_lost(self, &l);
        }
    }

    /// Applies the `kill_workers` calls logged from index `from` on: each named serving
    /// execution stops and is reported lost as a retirement.
    pub fn apply_worker_kills(&mut self, p: &mut dyn RecoveryPolicy, from: usize) {
        let keys: Vec<_> = self.log[from..]
            .iter()
            .filter_map(|a| match a {
                Act::KillWorkers(k) => Some(*k),
                _ => None,
            })
            .collect();
        for key in keys {
            let serving = self
                .replicas
                .get(&key.replica)
                .is_some_and(|v| v.key == key && v.state == ReplicaState::Serving);
            if serving {
                let role = self.replicas[&key.replica].role;
                let keys = self.stop(key.replica, None);
                let cause = LossCause::Retirement(RetirementKind::PolicyKillWorkers);
                let l = self.lost(role, Some(keys), cause, &[]);
                p.on_replica_lost(self, &l);
            }
        }
    }

    /// A drained replica stops: `on_replica_drained` with the execution that follows it.
    pub fn drained(&mut self, p: &mut dyn RecoveryPolicy, r: ReplicaId) {
        let (_, next) = self.stop(r, None);
        p.on_replica_drained(self, next);
    }

    /// Every reserved member of `r` attaches and the replica serves.
    pub fn activate(&mut self, p: &mut dyn RecoveryPolicy, r: ReplicaId) {
        let worker = WorkerRef(self.next_worker);
        self.next_worker += 1;
        let v = self.replicas.get_mut(&r).unwrap();
        assert!(v.slots.iter().all(|s| *s != SlotOccupancy::Vacant), "replica {r:?} has a vacant slot");
        for s in v.slots.iter_mut() {
            if let SlotOccupancy::PendingLaunch(i) = *s {
                *s = SlotOccupancy::Attached(ReplicaMember { instance: i, gpu_slots: vec![0] });
            }
        }
        v.members = v
            .slots
            .iter()
            .filter_map(|s| match s {
                SlotOccupancy::Attached(m) => Some(m.clone()),
                _ => None,
            })
            .collect();
        v.state = ReplicaState::Serving;
        v.workers = vec![worker];
        let key = v.key;
        for m in v.members.clone() {
            self.insts.get_mut(&m.instance).unwrap().state = LifecycleState::Serving;
        }
        p.on_replica_ready(self, Some(key), None);
    }

    /// An unassigned standby finishes booting.
    pub fn standby_ready(&mut self, p: &mut dyn RecoveryPolicy, inst: InstanceId) {
        self.insts.get_mut(&inst).unwrap().state = LifecycleState::Standby;
        p.on_replica_ready(self, None, Some(inst));
    }

    /// Advances to `until`, firing due timers in `(time, tag)` order. The driver's own launch
    /// retries due at the same time run first.
    pub fn fire_timers(&mut self, p: &mut dyn RecoveryPolicy, until: Time) {
        loop {
            self.timers.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            self.driver_retries.sort_by(|a, b| a.0.total_cmp(&b.0));
            let policy_t = self.timers.first().map(|t| t.0);
            if let Some(&(t, ..)) = self.driver_retries.first() {
                if t <= until && policy_t.is_none_or(|pt| t <= pt) {
                    let (t, r, si, req) = self.driver_retries.remove(0);
                    self.now = self.now.max(t);
                    self.driver_retry(r, si, req);
                    continue;
                }
            }
            match self.timers.first().copied() {
                Some((t, tag)) if t <= until => {
                    self.timers.remove(0);
                    self.now = self.now.max(t);
                    p.on_timer(self, tag);
                }
                _ => break,
            }
        }
        self.now = self.now.max(until);
    }

    /// Retries a refused plan launch while its execution still awaits it (a staged plan, or a
    /// replica being rebuilt); a loss in between orphans the execution and drops the retry.
    fn driver_retry(&mut self, r: ReplicaId, si: usize, req: LaunchRequest) {
        let live = self.staged.contains_key(&r)
            || self.replicas.get(&r).is_some_and(|v| v.state == ReplicaState::Reconfiguring);
        let vacant = |slots: Option<&Vec<SlotOccupancy>>| slots.and_then(|s| s.get(si)) == Some(&SlotOccupancy::Vacant);
        let slots_vacant = if self.staged.contains_key(&r) {
            vacant(self.staged.get(&r))
        } else {
            vacant(self.replicas.get(&r).map(|v| &v.slots))
        };
        if !live || !slots_vacant {
            return;
        }
        let out = self.try_launch(&req);
        self.log.push(Act::DriverRetry(req.clone(), out.clone()));
        match out {
            LaunchOutcome::Unavailable { until } => {
                let at = if until.is_finite() && until > self.now { until } else { self.now + 60.0 };
                self.driver_retries.push((at, r, si, req));
            }
            o => {
                let id = launched_id(&o).unwrap();
                let slots = match self.staged.get_mut(&r) {
                    Some(s) => s,
                    None => &mut self.replicas.get_mut(&r).unwrap().slots,
                };
                slots[si] = SlotOccupancy::PendingLaunch(id);
            }
        }
    }

    pub fn deliver_outcomes(&mut self, p: &mut dyn RecoveryPolicy) {
        for (id, o) in std::mem::take(&mut self.outcomes) {
            p.on_action(self, id, &o);
        }
    }

    // ---- log readers ----

    pub fn plans(&self) -> Vec<&Plan> {
        self.log
            .iter()
            .filter_map(|a| match a {
                Act::Reconfigure(p, _) => Some(p),
                _ => None,
            })
            .collect()
    }

    /// Every slot target of every plan issued, flattened in order.
    pub fn slot_targets(&self) -> Vec<SlotTarget> {
        self.plans().iter().flat_map(|p| p.replicas.iter().flat_map(|r| r.slots.clone())).collect()
    }

    /// Instances launched through plans or as standbys (accepted launches only).
    pub fn launched(&self) -> Vec<InstanceId> {
        let mut out = Vec::new();
        for a in &self.log {
            match a {
                Act::Reconfigure(_, Ok(t)) => out.extend(t.launches.iter().filter_map(|l| launched_id(&l.2))),
                Act::LaunchStandby(_, o) | Act::DriverRetry(_, o) => out.extend(launched_id(o)),
                _ => {}
            }
        }
        out
    }

    /// Launch attempts (accepted or refused), with the market asked for.
    pub fn launch_attempts(&self) -> Vec<(Market, bool)> {
        let mut out = Vec::new();
        for a in &self.log {
            match a {
                Act::Reconfigure(p, Ok(t)) => {
                    for (ri, si, o) in &t.launches {
                        if let SlotTarget::Launch(req) = &p.replicas[*ri].slots[*si] {
                            out.push((req.market, launched_id(o).is_some()));
                        }
                    }
                }
                Act::LaunchStandby(req, o) | Act::DriverRetry(req, o) => {
                    out.push((req.market, launched_id(o).is_some()))
                }
                _ => {}
            }
        }
        out
    }

    pub fn resubmitted(&self) -> Vec<String> {
        self.log
            .iter()
            .flat_map(|a| match a {
                Act::Resubmit(ids, _) => ids.iter().map(|r| r.0.clone()).collect(),
                _ => Vec::new(),
            })
            .collect()
    }

    pub fn timer_tags(&self) -> BTreeSet<u64> {
        self.timers.iter().map(|t| t.1).collect()
    }
}

impl Ctx for MockCtx {
    fn now(&self) -> Time {
        self.now
    }
    fn instances(&self) -> Vec<InstanceView> {
        self.insts.values().cloned().collect()
    }
    fn instance(&self, id: InstanceId) -> Option<InstanceView> {
        self.insts.get(&id).cloned()
    }
    fn replica(&self, id: ReplicaId) -> Option<ReplicaView> {
        self.replicas.get(&id).cloned()
    }
    fn role_replicas(&self, role: Role) -> Vec<ReplicaView> {
        self.replicas.values().filter(|r| r.role == role).cloned().collect()
    }
    fn instance_replicas(&self, inst: InstanceId) -> Vec<ExecutionKey> {
        self.replicas_on(inst).into_iter().map(|r| self.key(r)).collect()
    }
    fn role_epoch(&self, role: Role) -> RoleEpoch {
        self.epochs.get(&role).copied().unwrap_or_default()
    }
    fn layouts(&self, role: Role) -> Vec<(LayoutId, usize)> {
        self.layouts
            .get(&role)
            .map(|l| l.iter().map(|(id, s)| (*id, s.len())).collect())
            .unwrap_or_default()
    }
    fn layout_stages(&self, role: Role, layout: LayoutId) -> Vec<StageInfo> {
        self.layouts
            .get(&role)
            .and_then(|l| l.iter().find(|(id, _)| *id == layout))
            .map(|(_, s)| s.clone())
            .unwrap_or_default()
    }
    fn resident_stage(&self, inst: InstanceId) -> Option<(LayoutId, usize)> {
        self.resident.get(&inst).copied()
    }
    fn replica_kv_bytes(&self, id: ReplicaId) -> u64 {
        self.kv_bytes.get(&id).copied().unwrap_or(0)
    }
    fn transaction(&self, role: Role) -> Option<RoleTxnId> {
        self.txn.get(&role).copied()
    }
    fn planned_placement(&self, role: Role) -> Vec<((String, Market), usize)> {
        self.placement.get(&role).cloned().unwrap_or_default()
    }
    fn request_progress(&self, r: &RequestId) -> Option<RequestProgress> {
        self.progress.get(r).cloned()
    }
    fn flow_estimate_s(&self, bytes: u64, _: &Endpoint, _: &Endpoint) -> Option<f64> {
        Some(bytes as f64 / 1e9)
    }
    fn migration_estimate_s(&self, bytes: u64, _: WorkerRef, _: WorkerRef) -> Option<f64> {
        Some(bytes as f64 / 1e9)
    }
    fn migration_after_projection(&self, bytes: u64, _: WorkerRef, _: WorkerRef) -> Option<(Time, f64)> {
        Some((self.now, bytes as f64 / 1e9))
    }
    fn migration_copying(&self, _: &RequestId) -> bool {
        false
    }
    fn handoff_estimate_s(&self, bytes: u64, _: WorkerRef, _: WorkerRef) -> Option<f64> {
        Some(bytes as f64 / 1e9)
    }
    fn workers(&self, id: ReplicaId) -> Vec<WorkerRef> {
        self.replicas.get(&id).map(|r| r.workers.clone()).unwrap_or_default()
    }
    fn worker_requests(&self, w: WorkerRef) -> Vec<RunningView> {
        self.requests.get(&w).cloned().unwrap_or_default()
    }
    fn worker_free_blocks(&self, _: WorkerRef) -> Option<u64> {
        Some(1 << 20)
    }
    fn worker_free_seq_slots(&self, _: WorkerRef) -> Option<u32> {
        Some(64)
    }
    fn migration_blocks(&self, _: &RequestId) -> Option<u64> {
        Some(1)
    }
    fn migration_bytes(&self, req: &RequestId) -> Option<u64> {
        self.requests
            .values()
            .flatten()
            .find(|r| r.id == *req)
            .map(|r| u64::from(r.context_tokens) * 1000)
    }
    fn prefill_estimate_s(&self, tokens: u32, _: WorkerRef) -> Option<f64> {
        Some(f64::from(tokens) * 1e-4)
    }
    fn decode_step_estimate_s(&self, _: WorkerRef) -> Option<f64> {
        Some(0.02)
    }
    fn expected_commits_per_pass(&self, _: WorkerRef) -> Option<f64> {
        Some(1.0)
    }
    fn worker_gpus(&self, _: WorkerRef) -> Option<u32> {
        Some(1)
    }
    fn kv_bytes_for_tokens(&self, _: WorkerRef, tokens: u32) -> Option<u64> {
        Some(u64::from(tokens) * 1000)
    }
    fn oracle_target_output_tokens(&self, req: &RequestId) -> Option<u32> {
        self.targets.get(req).copied()
    }

    fn reconfigure(&mut self, plan: Plan) -> Result<PlanTicket, ActionError> {
        let out = self.apply_plan(&plan);
        self.log.push(Act::Reconfigure(plan, out.clone()));
        out
    }
    fn launch_standby(&mut self, r: LaunchRequest) -> LaunchOutcome {
        let out = self.try_launch(&r);
        self.log.push(Act::LaunchStandby(r, out.clone()));
        out
    }
    fn drain_replica(&mut self, key: ExecutionKey) {
        let now = self.now;
        if let Some(v) = self.replicas.get_mut(&key.replica).filter(|v| v.key == key) {
            v.draining_since = Some(now);
        }
        self.log.push(Act::Drain(key));
    }
    fn kill_workers(&mut self, key: ExecutionKey) {
        self.log.push(Act::KillWorkers(key));
    }
    fn terminate(&mut self, inst: InstanceId) {
        if let Some(v) = self.insts.get_mut(&inst) {
            v.state = LifecycleState::Ended;
        }
        self.log.push(Act::Terminate(inst));
    }
    fn resubmit(&mut self, reqs: &[RequestId], at: Time) {
        self.log.push(Act::Resubmit(reqs.to_vec(), at));
    }
    fn drop_requests(&mut self, reqs: &[RequestId]) {
        self.log.push(Act::Drop(reqs.to_vec()));
    }
    fn set_timer(&mut self, t: Time, tag: u64) {
        assert!(t >= self.now, "timer in the past");
        self.timers.push((t, tag));
    }
    fn migrate(&mut self, req: &RequestId, dst: WorkerRef) -> MigrationId {
        let id = MigrationId(self.next_mig);
        self.next_mig += 1;
        self.log.push(Act::Migrate(req.clone(), dst, id));
        id
    }
    fn cancel_migration(&mut self, id: MigrationId) {
        self.log.push(Act::CancelMigration(id));
    }
    fn evict(&mut self, req: &RequestId) {
        self.log.push(Act::Evict(req.clone()));
    }
    fn note(&mut self, n: PolicyNote) {
        self.log.push(Act::Note(n));
    }
    fn fail(&mut self, msg: String) {
        self.log.push(Act::Fail(msg));
    }
}
