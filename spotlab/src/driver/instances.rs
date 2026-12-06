//! Physical instances, their lifecycle and CRN slots, and logical replica placements
//! (arch §8.1, §8.4; schemas §7 `PhysicalInstance`).

use std::collections::{BTreeMap, BTreeSet};

use inference_lab::simulation::{PoolId, WorkerId};
use spotlab_core::{
    EventId, ExecutionKey, Initiator, InstanceId, InstanceSlot, KeyNs, LaunchPurpose, LaunchRequest, LayoutId,
    LifecycleState, Market, PhysicalInstance, PoolKey, ReplicaId, ReplicaMember, ReplicaState, Role,
    Time, Timeline,
};
use spotlab_core::legacy::{ReplicaView};

use super::ActiveLoad;

/// A member of a replica: `(execution, slot)`; packed width-1 replicas have slot 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct MemberKey {
    pub execution: ExecutionKey,
    pub slot: usize,
}

/// One member slot of a replica's repair plan (spec §2(d)): who fills it and how far its
/// member lifecycle (load, init) has progressed for the current execution.
#[derive(Clone, Debug, Default)]
pub(crate) struct MemberSlot {
    pub occupant: Option<InstanceId>,
    /// The launch that fills the slot (retried while refused).
    pub launch_req: Option<LaunchRequest>,
    /// The instance whose loss this launch replaces (cause attribution).
    pub launch_subject: Option<InstanceId>,
    pub physical_gen: Option<u64>,
    /// Token of the armed refusal-retry timer.
    pub retry: Option<u64>,
    pub attached: bool,
    pub loading: bool,
    pub loaded: bool,
    pub ready: bool,
}

/// Logical replica: width `W >= 1` (`slots.len()` = its layout's width). Owns the execution
/// key, the repair plan (`slots`), the serving placement (`members`) and the engine worker.
#[derive(Clone, Debug)]
pub(crate) struct Replica {
    pub id: ReplicaId,
    pub role: Role,
    pub market: Market,
    pub layout: LayoutId,
    pub generation: u64,
    pub state: ReplicaState,
    pub slots: Vec<MemberSlot>,
    /// Members of the attached (or last attached) execution, in stage order.
    pub members: Vec<ReplicaMember>,
    pub worker: Option<WorkerId>,
    /// A stopped execution authorized to restart by a plan.
    pub authorized: bool,
    pub draining: bool,
    pub draining_since: Option<Time>,
    /// Distinguishes actions queued together against the same slot plan.
    pub revision: u64,
    /// Coordinated init override (`spotserve_init_s`, a resident promotion's zero init).
    pub init_s_override: Option<f64>,
    /// Part of the role's in-flight re-shard transaction.
    pub in_txn: bool,
}

impl Replica {
    pub fn new(id: ReplicaId, role: Role, market: Market, layout: LayoutId, width: usize) -> Self {
        Replica {
            id,
            role,
            market,
            layout,
            generation: 0,
            state: ReplicaState::Orphaned,
            slots: vec![MemberSlot::default(); width],
            members: Vec::new(),
            worker: None,
            authorized: false,
            draining: false,
            draining_since: None,
            revision: 0,
            init_s_override: None,
            in_txn: false,
        }
    }

    pub fn key(&self) -> ExecutionKey {
        ExecutionKey { replica: self.id, generation: self.generation }
    }

    pub fn view(&self) -> ReplicaView {
        ReplicaView { id: self.id, generation: self.generation, state: self.state, members: self.members.clone() }
    }

    pub fn invalidate(&mut self) -> (ExecutionKey, ExecutionKey) {
        let failed = self.key();
        self.state = ReplicaState::Orphaned;
        self.generation += 1;
        (failed, self.key())
    }
}

/// Per-layout static parameters, one struct for `W = 1` and `W >= 2` (spec §2(d)).
#[derive(Clone, Debug)]
pub struct LayoutSpec {
    pub id: LayoutId,
    /// `W >= 1`.
    pub width: usize,
    pub gpus_per_member: u32,
    /// Per-member weight loads (`len == width`).
    pub stages: Vec<super::WeightLoad>,
    /// `lifecycle.init_s` (planned width-1 layouts) or `pp_restart_s`.
    pub init_s: f64,
    pub reload: super::PpReload,
    pub local_bytes_per_s: Option<f64>,
    pub deser_bytes_per_s: f64,
    pub retain_checkpoints: bool,
    /// Per-member layer and weight metadata (`pp_spotserve` re-shard); empty otherwise.
    pub stage_info: Vec<spotlab_core::PpStageInfo>,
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
    /// Confirmed local stage checkpoints `(layout, slot)`, independent of GPU residency (a
    /// survivor that reloaded a shrink layout keeps its planned-layout checkpoint too).
    pub(super) checkpoints: BTreeSet<(spotlab_core::LayoutId, usize)>,
    /// GPU-resident stage `(layout, slot)`: the last stage this instance served, kept while it
    /// lives and cleared when a re-shard reloads it.
    pub(super) resident_stage: Option<(spotlab_core::LayoutId, usize)>,
    /// Packed width-1 executions bound to this instance's disjoint GPU slices (instance-keyed
    /// roles), in slice order; `None` once a slice's replica left.
    pub(super) gpu_slices: Vec<Option<ExecutionKey>>,
    /// Launched as standby (instances.jsonl `standby`).
    pub launched_standby: bool,
    /// Currently a standby (false after promotion).
    pub standby: bool,
    pub state: LifecycleState,
    /// Every IL replica ever placed on it (instances.jsonl `il_workers`).
    pub il_workers: Vec<u32>,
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
            checkpoints: BTreeSet::new(),
            resident_stage: None,
            gpu_slices: Vec::new(),
            launched_standby: n.standby,
            standby: n.standby,
            state: LifecycleState::Pending,
            il_workers: Vec::new(),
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
}
