//! Physical instances, their lifecycle and CRN slots, and logical replica placements
//! (arch §8.1, §8.4; schemas §7 `PhysicalInstance`).

use std::collections::{BTreeMap, BTreeSet};

use inference_lab::simulation::{PoolId, WorkerId};
use spotlab_core::{
    EventId, ExecutionKey, Initiator, InstanceId, InstanceSlot, KeyNs, LaunchPurpose, LifecycleState, Market,
    PhysicalInstance, PoolKey, ReplicaId, ReplicaState, Role, Time, Timeline,
};
use spotlab_core::legacy::{ReplicaView};

use super::ActiveLoad;

/// A logical replica and its execution state.
#[derive(Debug)]
pub(super) struct Replica {
    pub view: ReplicaView,
}

impl Replica {
    pub fn key(&self) -> ExecutionKey {
        ExecutionKey { replica: self.view.id, generation: self.view.generation }
    }

    pub fn invalidate(&mut self) -> (ExecutionKey, ExecutionKey) {
        let failed = self.key();
        self.view.state = ReplicaState::Orphaned;
        self.view.generation += 1;
        (failed, self.key())
    }

    pub fn orphan(&mut self) {
        if self.view.state != ReplicaState::Orphaned {
            self.view.state = ReplicaState::Orphaned;
            self.view.generation += 1;
        }
    }
}

/// How an instance ended (instances.jsonl `end_kind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndKind {
    ProviderKill,
    UserTerminate,
}

/// One physical instance.
#[derive(Clone, Debug)]
pub struct Inst {
    pub phys: PhysicalInstance,
    pub role: Role,
    /// IL pool of its role.
    pub pool_id: PoolId,
    /// Physical node placement, retained after its workers leave.
    pub(super) node: Option<usize>,
    /// PP boot completion survives rebinding to a successor execution.
    pub(super) booted: bool,
    /// A confirmed checkpoint for this PP layout and stage, independent of GPU residency.
    /// Confirmed local stage checkpoints `(layout, slot)` (PP reload; a survivor that
    /// reloaded a shrink layout keeps its planned-layout checkpoint too).
    pub(super) pp_checkpoint: BTreeSet<(spotlab_core::LayoutId, usize)>,
    /// GPU-resident PP stage `(layout, slot)`: the last stage this instance served, kept while
    /// it lives and cleared when a re-shard reloads it (read by `pp_spotserve` only).
    pub(super) pp_resident: Option<(spotlab_core::LayoutId, usize)>,
    /// Launched as standby (instances.jsonl `standby`).
    pub launched_standby: bool,
    /// Currently a standby (false after promotion).
    pub standby: bool,
    pub state: LifecycleState,
    /// Replica placements on this instance, in allocation order, including orphaned ones.
    pub(super) replicas: Vec<ReplicaId>,
    /// Engine attachments, retained through a startup fence until the removal report.
    pub(super) workers: Vec<WorkerId>,
    /// Every IL replica ever placed on it (instances.jsonl `il_workers`).
    pub il_workers: Vec<u32>,
    /// Workers whose join is scheduled but not yet reported.
    pub joining: BTreeSet<WorkerId>,
    pub launched_s: Time,
    /// Provisioning (`Pending`) start: the launch, or the `LaunchDecision::At` time.
    pub pending_start_s: Option<Time>,
    pub running_s: Option<Time>,
    pub ready_s: Option<Time>,
    pub promoted_s: Option<Time>,
    pub noticed: Option<(Time, Time)>,
    pub end: Option<(Time, EndKind)>,
    pub cause_event_id: Option<EventId>,
    pub cause_instance: Option<InstanceId>,
    /// Cause of the standby promotion (the instance whose loss it covers, and its event).
    pub promote_cause_instance: Option<InstanceId>,
    pub promote_cause_event_id: Option<EventId>,
    pub(super) load: Option<ActiveLoad>,
    /// Bumped to invalidate scheduled lifecycle stages (kill, notice during startup).
    pub gen: u64,
    /// Time a policy `drain` was first applied to the live instance (availability.md §3.5.4);
    /// never serialized.
    pub draining_since: Option<Time>,
    /// Time `promote_standby` was applied (`standby` cleared); `promoted_s` is the later join.
    pub promote_applied_s: Option<Time>,
    /// Why it was launched (`instances.jsonl` `purpose`, only with `[outputs] fleet_mix`).
    pub purpose: LaunchPurpose,
}

impl Inst {
    pub fn id(&self) -> InstanceId {
        self.phys.id
    }

    /// Live IL replica leaders attached to this instance, in placement order.
    /// Includes starting and draining workers until the engine removes them.
    pub fn workers(&self) -> &[WorkerId] {
        &self.workers
    }

    pub fn alive(&self) -> bool {
        self.end.is_none()
    }

    pub fn pool(&self) -> &PoolKey {
        &self.phys.slot.pool
    }

    pub fn key_ns(&self) -> KeyNs {
        self.phys.slot.key_ns
    }

    /// Billable (exposed to the victim mapping) and alive.
    pub fn exposed(&self, t: Time) -> bool {
        self.alive() && self.noticed.is_none() && self.phys.timeline.running_at.is_some_and(|r| r <= t)
    }

    pub fn set_state(&mut self, t: Time, s: LifecycleState) {
        if self.state != s {
            self.phys.timeline.push(t, s);
            self.state = s;
        }
    }

    pub fn end_at(&mut self, t: Time, kind: EndKind) {
        let init = match kind {
            EndKind::ProviderKill => Initiator::Provider,
            EndKind::UserTerminate => Initiator::User,
        };
        self.phys.timeline.push(t, LifecycleState::Ended);
        self.state = LifecycleState::Ended;
        self.phys.timeline.end = Some((t, init));
        self.phys.timeline.kill_cause = Some(match kind {
            EndKind::ProviderKill => spotlab_core::KillCause::Capacity,
            EndKind::UserTerminate => spotlab_core::KillCause::User,
        });
        self.end = Some((t, kind));
        self.gen += 1;
    }

    pub fn slot_view(&self, t: Time) -> InstanceSlot {
        let mut s = self.phys.slot.clone();
        s.age_s = self.phys.timeline.running_at.map_or(0.0, |r| t - r);
        s
    }
}

/// Parameters of a new instance.
pub struct NewInst {
    pub id: InstanceId,
    pub pool: PoolKey,
    pub key_ns: KeyNs,
    pub slot: u32,
    pub role: Role,
    pub pool_id: PoolId,
    pub market: Market,
    pub instance_type: String,
    pub standby: bool,
    pub weights_resident: bool,
    pub launched_s: Time,
    pub purpose: LaunchPurpose,
}

impl Inst {
    pub fn new(n: NewInst) -> Self {
        Inst {
            phys: PhysicalInstance {
                id: n.id,
                slot: InstanceSlot {
                    instance: n.id,
                    pool: n.pool,
                    key_ns: n.key_ns,
                    slot: n.slot,
                    age_s: 0.0,
                },
                market: n.market,
                instance_type: n.instance_type,
                weights_resident: n.weights_resident,
                timeline: Timeline::default(),
            },
            role: n.role,
            pool_id: n.pool_id,
            node: None,
            booted: false,
            pp_checkpoint: BTreeSet::new(),
            pp_resident: None,
            launched_standby: n.standby,
            standby: n.standby,
            state: LifecycleState::Pending,
            replicas: Vec::new(),
            workers: Vec::new(),
            il_workers: Vec::new(),
            joining: BTreeSet::new(),
            launched_s: n.launched_s,
            pending_start_s: None,
            running_s: None,
            ready_s: None,
            promoted_s: None,
            noticed: None,
            end: None,
            cause_event_id: None,
            cause_instance: None,
            promote_cause_instance: None,
            promote_cause_event_id: None,
            load: None,
            gen: 0,
            draining_since: None,
            promote_applied_s: None,
            purpose: n.purpose,
        }
    }
}

/// CRN slot bookkeeping: lowest free slot per `(pool, key_ns)` and launch-attempt counters.
#[derive(Default, Debug)]
pub struct Slots {
    used: BTreeMap<(PoolKey, KeyNs), BTreeSet<u32>>,
    attempts: BTreeMap<(PoolKey, KeyNs, u32), u32>,
}

impl Slots {
    pub fn lowest_free(&self, pool: &PoolKey, ns: KeyNs) -> u32 {
        let Some(set) = self.used.get(&(pool.clone(), ns)) else {
            return 0;
        };
        (0u32..).find(|s| !set.contains(s)).expect("free slot")
    }

    pub fn take(&mut self, pool: &PoolKey, ns: KeyNs, slot: u32) {
        let fresh = self.used.entry((pool.clone(), ns)).or_default().insert(slot);
        assert!(fresh, "slot {slot} of {pool} {ns} already taken");
    }

    pub fn free(&mut self, pool: &PoolKey, ns: KeyNs, slot: u32) {
        if let Some(s) = self.used.get_mut(&(pool.clone(), ns)) {
            s.remove(&slot);
        }
    }

    /// Returns the attempt index for the next `can_launch` call and counts it.
    pub fn next_attempt(&mut self, pool: &PoolKey, ns: KeyNs, slot: u32) -> u32 {
        let c = self.attempts.entry((pool.clone(), ns, slot)).or_insert(0);
        let a = *c;
        *c += 1;
        a
    }

    pub fn live_in_pool(&self, pool: &PoolKey) -> u32 {
        self.used
            .iter()
            .filter(|((p, _), _)| p == pool)
            .map(|(_, s)| s.len() as u32)
            .sum()
    }
}

/// Scheduled lifecycle stage of an instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    /// A scheduled launch (`LaunchDecision::At`) becomes running.
    LaunchStart,
    BootDone,
    LoadDone,
    InitDone,
    PromoteDone,
}
