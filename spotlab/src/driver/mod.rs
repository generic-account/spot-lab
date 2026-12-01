//! The SpotLab driver (arch §8): clock loop and ordering (§8.2), instance manager and lifecycle
//! (§8.4), request buffer (§8.3), recovery-policy dispatch through [`Ctx`] (schemas §7),
//! billing integration (§6.2) and recorders (schemas §6).
//!
//! ```text
//! Driver::new(DriverInit) ─► run() ─► RunOutput ─► record::write_artifacts(dir, …)
//! ```
//!
//! **Clock loop.** Each turn computes `t_ext`, the earliest external event (pool events, source
//! releases, scheduled kills / lifecycle stages / timers, gated buffer submissions, T_abandon
//! checks). If the engine's next event is at or before `t_ext` it is stepped (§8.2 rule 1: engine
//! events first at equal t); otherwise the engine is advanced to `t_ext` and every external event
//! at `t_ext` is processed in the §8.2 order by [`Driver::process_external`]:
//!
//! 1. (engine events at t were already stepped);
//! 2. deadline kills at t (sorted by instance id), then pool events in `event_id` order, each in
//!    two phases: (2a) victims selected and noticed (drain = stop admission); (2b) zero-lead kills.
//!    Every kill's push_first reports are stepped at once, so its failures are in the buffer;
//! 3. notice re-routes (`take_unstarted` → buffer → resubmitted in step 7);
//! 4. ready/join lifecycle stages (and `on_ready`);
//! 5. `on_kill` + `on_failed` per kill (sorted by instance id), then `on_notice`;
//! 6. timers;
//! 7. T_abandon checks, then lazy arrivals / releases / resubmissions; re-peek.
//!
//! Policy actions are deferred and applied after each callback; actions that kill IL workers
//! trigger a recursive `on_failed` with the kill reports (schemas §7 `Ctx` doc comment).

pub mod buffer;
pub mod build;
pub mod config;
pub mod ctx;
pub mod doubles;
pub mod instances;
pub mod record;

#[cfg(test)]
mod tests;

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use inference_lab::simulation::{
    Engine, FailedRequest, FailureReason, Placement, PoolId, StepKind, StepOutcome, WorkerEvent,
    WorkerId, WorkerState,
};
use serde_json::json;
use spotlab_core::{
    Availability, EnvironmentProcess, EventId, FailKind, FailedInfo, InstanceId, KeyNs,
    LifecycleState, Market, OpenLoopSource, Outcome, Peek, PoolEvent, PoolKey, ProviderModel,
    RecoveryPolicy, RequestId, Role, SessionSource, Time, Timeline, VictimModel,
};

use spotlab_core::workload::sources::{SessionFormSource, SessionRecord};

use buffer::{Buffer, Payload, RecoveryMark, Status};
use config::{Lifecycle, SloConfig};
use ctx::{Action, DriverCtx};
use instances::{EndKind, Inst, NewInst, Slots, Stage};

/// `f64` ordered by `total_cmp` (schemas §0.1), for BTreeMap keys.
#[derive(Clone, Copy, Debug)]
pub struct OrdF64(pub f64);

impl PartialEq for OrdF64 {
    fn eq(&self, o: &Self) -> bool {
        self.0.total_cmp(&o.0) == Ordering::Equal
    }
}
impl Eq for OrdF64 {}
impl PartialOrd for OrdF64 {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for OrdF64 {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0)
    }
}

/// The workload source.
pub enum Workload {
    Open(Box<dyn OpenLoopSource>),
    Sessions(Box<dyn SessionWorkload>),
}

/// A closed-loop source that can also report per-session records (sessions.jsonl, unit
/// counting of arch §7.1).
pub trait SessionWorkload: SessionSource {
    fn records(&self) -> Vec<SessionRecord> {
        Vec::new()
    }
}

impl SessionWorkload for SessionFormSource {
    fn records(&self) -> Vec<SessionRecord> {
        self.session_records()
    }
}

/// Static description of one serving role.
#[derive(Clone, Debug)]
pub struct RoleSpec {
    pub role: Role,
    /// IL pool of this role.
    pub il_pool: PoolId,
    pub instance_type: String,
    pub replicas_per_instance: u32,
    /// Weight-load duration of one instance (all its replicas), s.
    pub load_s: f64,
}

/// One instance of the warm-start fleet.
#[derive(Clone, Debug)]
pub struct FleetEntry {
    pub role: Role,
    pub market: Market,
    pub standby: bool,
    pub weights_resident: bool,
}

/// Run parameters the loop needs.
#[derive(Clone, Debug)]
pub struct DriverParams {
    pub zone: String,
    pub t_warm: Time,
    pub t_end: Time,
    pub t_sess_max: Time,
    pub max_tail: Time,
    pub t_abandon: f64,
    pub t_gap: f64,
    pub lifecycle: Lifecycle,
    pub rep_seed: u64,
    pub roles: Vec<RoleSpec>,
    pub slos: Vec<SloConfig>,
    pub pool_universe: Vec<PoolKey>,
    /// Engine KV block size (IL scheduler `block_size`).
    pub b_kv: u32,
    /// Record an ordering trace (tests).
    pub trace: bool,
}

/// Everything [`Driver::new`] consumes.
pub struct DriverInit {
    pub params: DriverParams,
    /// Engine built with the active warm-start replicas of each role (instances packed node by
    /// node, `replicas_per_instance` per node).
    pub engine: Engine,
    pub fleet: Vec<FleetEntry>,
    pub provider: ProviderModel,
    pub env: Box<dyn EnvironmentProcess>,
    pub victim: Box<dyn VictimModel>,
    pub availability: Box<dyn Availability>,
    pub policy: Box<dyn RecoveryPolicy>,
    pub workload: Workload,
}

/// Scheduled external event.
#[derive(Clone, Debug)]
enum Ext {
    Kill(InstanceId),
    Stage {
        inst: InstanceId,
        stage: Stage,
        gen: u64,
    },
    Timer(u64),
}

const C_KILL: u8 = 0;
const C_STAGE: u8 = 1;
const C_TIMER: u8 = 2;

/// One line of instance_events.jsonl.
#[derive(Clone, Debug)]
pub struct InstanceEvent {
    pub t: Time,
    pub kind: &'static str,
    pub instance: Option<InstanceId>,
    pub event_id: Option<EventId>,
    pub details: serde_json::Value,
}

/// A kill processed at the current time, for step-5 dispatch.
struct KillRec {
    inst: InstanceId,
    failures: Vec<FailedInfo>,
    lead_zero: bool,
}

/// The driver.
pub struct Driver {
    pub(crate) p: DriverParams,
    pub(crate) engine: Engine,
    pub(crate) provider: ProviderModel,
    env: Box<dyn EnvironmentProcess>,
    victim: Box<dyn VictimModel>,
    pub(crate) avail: Box<dyn Availability>,
    policy: Option<Box<dyn RecoveryPolicy>>,
    workload: Workload,
    pub(crate) insts: BTreeMap<InstanceId, Inst>,
    pub(crate) slots: Slots,
    next_inst: u64,
    worker_inst: BTreeMap<u32, InstanceId>,
    ext: BTreeMap<(OrdF64, u8, u64, u64), Ext>,
    ext_seq: u64,
    pub(crate) buf: Buffer,
    pub(crate) events: Vec<InstanceEvent>,
    /// Pool events seen, per pool (for `per_pool.pool_events`).
    pub(crate) pool_event_times: BTreeMap<PoolKey, Vec<Time>>,
    /// Ordering trace (tests).
    pub trace: Vec<String>,
    pub(crate) now: Time,
    pub(crate) consumed_pool_events: u64,
    pub(crate) consumed_releases: u64,
    counted_unresolved: u64,
    source_done: bool,
}

/// Result of a run.
pub struct RunOutput {
    pub driver: Driver,
    pub sim_end: Time,
}

impl Driver {
    pub fn new(init: DriverInit) -> Result<Self, String> {
        let mut d = Driver {
            p: init.params,
            engine: init.engine,
            provider: init.provider,
            env: init.env,
            victim: init.victim,
            avail: init.availability,
            policy: Some(init.policy),
            workload: init.workload,
            insts: BTreeMap::new(),
            slots: Slots::default(),
            next_inst: 0,
            worker_inst: BTreeMap::new(),
            ext: BTreeMap::new(),
            ext_seq: 0,
            buf: Buffer::default(),
            events: Vec::new(),
            pool_event_times: BTreeMap::new(),
            trace: Vec::new(),
            now: 0.0,
            consumed_pool_events: 0,
            consumed_releases: 0,
            counted_unresolved: 0,
            source_done: false,
        };
        d.setup_fleet(&init.fleet)?;
        Ok(d)
    }

    pub fn consumed_pool_events(&self) -> u64 {
        self.consumed_pool_events
    }

    pub fn consumed_releases(&self) -> u64 {
        self.consumed_releases
    }

    /// Instances (ended ones included), by id.
    pub fn instances(&self) -> impl Iterator<Item = &Inst> {
        self.insts.values()
    }

    /// Logical requests in release order.
    pub fn requests(&self) -> &[buffer::LReq] {
        &self.buf.reqs
    }

    /// Per-session records of a closed-loop workload (`None` for open loop).
    pub fn session_records(&self) -> Option<Vec<SessionRecord>> {
        match &self.workload {
            Workload::Open(_) => None,
            Workload::Sessions(s) => Some(s.records()),
        }
    }

    /// instance_events.jsonl rows.
    pub fn instance_events(&self) -> &[InstanceEvent] {
        &self.events
    }

    fn role_spec(&self, role: Role) -> Option<&RoleSpec> {
        self.p.roles.iter().find(|r| r.role == role)
    }

    fn pool_key(&self, ty: &str, market: Market) -> Result<PoolKey, String> {
        PoolKey::new(ty, self.p.zone.clone(), market).map_err(|e| e.to_string())
    }

    pub(crate) fn alloc_id(&mut self) -> InstanceId {
        let id = InstanceId(self.next_inst);
        self.next_inst += 1;
        id
    }

    fn tr(&mut self, s: impl FnOnce() -> String) {
        if self.p.trace {
            self.trace.push(s());
        }
    }

    pub(crate) fn event(
        &mut self,
        kind: &'static str,
        instance: Option<InstanceId>,
        event_id: Option<EventId>,
        details: serde_json::Value,
    ) {
        self.events.push(InstanceEvent {
            t: self.now,
            kind,
            instance,
            event_id,
            details,
        });
    }

    fn refund_horizon(&self) -> f64 {
        self.provider.billing.refund_horizon_s()
    }

    // -----------------------------------------------------------------------------------------
    // warm-start fleet

    /// Creates the warm-start fleet: active instances map onto the engine's initial workers node
    /// by node; standby instances get fresh starting workers.
    fn setup_fleet(&mut self, fleet: &[FleetEntry]) -> Result<(), String> {
        let h = self.refund_horizon();
        let warm = -(h + 1.0);
        let mut by_role: BTreeMap<Role, Vec<InstanceId>> = BTreeMap::new();
        for f in fleet {
            let spec = self
                .role_spec(f.role)
                .ok_or_else(|| format!("fleet role {} has no spec", f.role))?
                .clone();
            let pool = self.pool_key(&spec.instance_type, f.market)?;
            let ns = if f.standby {
                KeyNs::Standby(f.role)
            } else {
                KeyNs::Active(f.role)
            };
            let slot = self.slots.lowest_free(&pool, ns);
            self.slots.take(&pool, ns, slot);
            let id = self.alloc_id();
            let mut inst = Inst::new(NewInst {
                id,
                pool,
                key_ns: ns,
                slot,
                role: f.role,
                pool_id: spec.il_pool,
                market: f.market,
                instance_type: spec.instance_type.clone(),
                standby: f.standby,
                weights_resident: f.weights_resident,
                launched_s: warm,
            });
            let state = if f.standby {
                LifecycleState::Standby
            } else {
                LifecycleState::Serving
            };
            inst.phys.timeline = Timeline::warm_start(h, state);
            inst.state = state;
            inst.running_s = Some(warm);
            inst.ready_s = Some(warm);
            if !f.standby {
                by_role.entry(f.role).or_default().push(id);
            }
            self.insts.insert(id, inst);
        }
        // Map initial IL workers to active instances, node by node.
        for spec in self.p.roles.clone() {
            let ids = by_role.remove(&spec.role).unwrap_or_default();
            let members = self.engine.pool_members(spec.il_pool);
            let mut by_node: BTreeMap<usize, Vec<WorkerId>> = BTreeMap::new();
            {
                let g = self.engine.memory().lock().unwrap();
                for (w, _) in &members {
                    by_node.entry(g.node_of(w.0 as usize)).or_default().push(*w);
                }
            }
            let groups: Vec<Vec<WorkerId>> = by_node.into_values().collect();
            let rpi = spec.replicas_per_instance as usize;
            if groups.len() != ids.len() || groups.iter().any(|g| g.len() != rpi) {
                return Err(format!(
                    "role {}: engine has {} workers on {} nodes {:?}, expected {} instances x {rpi} \
                     replicas (IL gpus_per_node must equal the instance's GPUs)",
                    spec.role,
                    members.len(),
                    groups.len(),
                    groups.iter().map(Vec::len).collect::<Vec<_>>(),
                    ids.len()
                ));
            }
            for (id, ws) in ids.into_iter().zip(groups) {
                for w in &ws {
                    self.worker_inst.insert(w.0, id);
                }
                let inst = self.insts.get_mut(&id).unwrap();
                inst.il_workers = ws.iter().map(|w| w.0).collect();
                inst.workers = ws;
            }
        }
        // Standby instances: starting workers on fresh nodes.
        let standby: Vec<InstanceId> = self
            .insts
            .values()
            .filter(|i| i.standby)
            .map(Inst::id)
            .collect();
        for id in standby {
            self.add_workers(id)?;
        }
        Ok(())
    }

    /// Places an instance's replicas: the first on a fresh node, the rest on its node (arch
    /// §10.1 packing). Workers stay `Starting` until joined.
    fn add_workers(&mut self, id: InstanceId) -> Result<(), String> {
        let (pool_id, role) = {
            let i = &self.insts[&id];
            (i.pool_id, i.role)
        };
        let rpi = self.role_spec(role).unwrap().replicas_per_instance;
        let mut ws = Vec::new();
        for k in 0..rpi {
            let placement = if k == 0 {
                Placement::FreshNode
            } else {
                let n = self.engine.memory().lock().unwrap().node_of(ws[0] as usize);
                Placement::Node(n)
            };
            let w = self.engine.add_worker_at(pool_id, placement, None)?;
            ws.push(w.0);
        }
        for &w in &ws {
            self.worker_inst.insert(w, id);
        }
        let inst = self.insts.get_mut(&id).unwrap();
        inst.workers = ws.iter().map(|&w| WorkerId(w)).collect();
        inst.il_workers.extend(ws);
        Ok(())
    }

    // -----------------------------------------------------------------------------------------
    // clock loop

    fn ext_push(&mut self, t: Time, class: u8, key: u64, e: Ext) {
        self.ext_seq += 1;
        self.ext.insert((OrdF64(t), class, key, self.ext_seq), e);
    }

    fn source_peek(&self) -> Option<Time> {
        match &self.workload {
            Workload::Open(s) => s.peek_time(),
            Workload::Sessions(s) => match s.peek() {
                Peek::At(t) => Some(t),
                Peek::Blocked | Peek::Exhausted => None,
            },
        }
    }

    fn next_external(&self) -> Option<Time> {
        let mut t: Option<Time> = None;
        let mut m = |x: Option<Time>| {
            if let Some(x) = x {
                t = Some(t.map_or(x, |y| spotlab_core::min_time(x, y)));
            }
        };
        m(self.env.peek_time());
        m(self.source_peek());
        m(self.ext.keys().next().map(|k| k.0 .0));
        if self.gate_open() {
            m(self.buf.next_due());
        }
        m(self.buf.next_abandon());
        t.map(|x| spotlab_core::max_time(x, self.now))
    }

    /// Whether a role's IL pool has a worker taking new work, or one whose join is scheduled
    /// (an arrival at a worker's join time is routed to it, §8.2 rule 7).
    fn pool_active(&self, pool: PoolId) -> bool {
        self.engine
            .pool_members(pool)
            .iter()
            .any(|(_, s)| *s == WorkerState::Active)
            || self
                .insts
                .values()
                .any(|i| i.pool_id == pool && !i.joining.is_empty())
    }

    /// §8.3: the buffer holds work while the entry pool or (P/D) the decode pool has no active
    /// worker.
    fn gate_open(&self) -> bool {
        self.p.roles.iter().all(|r| self.pool_active(r.il_pool))
    }

    fn should_stop(&self, t_next: Time) -> bool {
        let p = &self.p;
        if t_next > p.t_end + p.max_tail {
            return true;
        }
        let base = p.t_end + self.refund_horizon();
        match self.workload {
            Workload::Sessions(_) => t_next > base.max(p.t_end + p.t_sess_max),
            Workload::Open(_) => {
                t_next > base
                    && self.counted_unresolved == 0
                    && self.source_peek().is_none_or(|s| s >= p.t_end)
            }
        }
    }

    /// Runs to the stop condition (arch §6.2: max(t_end + refund horizon, resolution of all
    /// counted work), capped at `t_end + max_tail`).
    pub fn run(mut self) -> Result<RunOutput, String> {
        loop {
            let t_ext = self.next_external();
            let t_eng = self.engine.next_event_time();
            let t_next = match (t_ext, t_eng) {
                (None, None) => break,
                (Some(a), None) | (None, Some(a)) => a,
                (Some(a), Some(b)) => spotlab_core::min_time(a, b),
            };
            if self.should_stop(t_next) {
                break;
            }
            let engine_first = match (t_eng, t_ext) {
                (Some(te), Some(tx)) => te <= tx,
                (Some(_), None) => true,
                _ => false,
            };
            if engine_first {
                let o = self.engine.step()?;
                self.now = spotlab_core::max_time(self.now, o.time);
                self.dispatch_engine(o)?;
            } else {
                self.external_step(t_ext.expect("external time"))?;
            }
        }
        let sim_end = spotlab_core::max_time(self.now, self.p.t_end + self.refund_horizon());
        Ok(RunOutput {
            driver: self,
            sim_end,
        })
    }

    /// Advances the engine to `tx` and processes every external event at `tx`.
    pub(crate) fn external_step(&mut self, tx: Time) -> Result<(), String> {
        let t_eng = self.engine.next_event_time();
        // §8.2: advance_to past a pending engine event is a bug.
        assert!(
            t_eng.is_none_or(|te| te > tx),
            "advance_to({tx}) past pending engine event at {t_eng:?}"
        );
        self.engine.advance_to(tx);
        self.now = tx;
        self.process_external(tx)
    }

    // -----------------------------------------------------------------------------------------
    // engine outcomes

    fn dispatch_engine(&mut self, o: StepOutcome) -> Result<(), String> {
        let t = o.time;
        self.tr(|| format!("engine:{:?}@{t}", o.kind));
        let infos = self.absorb_outcome(o)?;
        if !infos.is_empty() {
            self.dispatch(None, |p, c| p.on_failed(c, &infos))?;
        }
        Ok(())
    }

    /// Records an outcome's iteration progress, completions, failures (into the buffer) and
    /// membership change. Returns the failures for the policy.
    fn absorb_outcome(&mut self, o: StepOutcome) -> Result<Vec<FailedInfo>, String> {
        if let Some(it) = &o.iteration {
            let inst = self.worker_inst.get(&it.worker_id.0).copied();
            for p in &it.progress {
                if p.num_output == 0 {
                    continue;
                }
                if let Some(i) = self.buf.idx(&p.request_id) {
                    let r = &mut self.buf.reqs[i];
                    if r.status == Status::InEngine {
                        if r.tentative_first.is_none() && r.first_token_t.is_none() {
                            r.tentative_first = Some(it.end_time);
                        }
                        r.instance = inst;
                    }
                }
            }
        }
        for c in o.completions {
            self.on_completion(c)?;
        }
        let infos = self.absorb_failures(o.failed)?;
        match o.worker_event {
            Some(WorkerEvent::Joined { worker, .. }) => {
                if let Some(&id) = self.worker_inst.get(&worker.0) {
                    if let Some(i) = self.insts.get_mut(&id) {
                        i.joining.remove(&worker);
                    }
                }
                self.tr(|| format!("joined:{}", worker.0));
                self.flush_pending()?;
            }
            Some(WorkerEvent::Removed { worker, .. }) => {
                if let Some(&id) = self.worker_inst.get(&worker.0) {
                    if let Some(i) = self.insts.get_mut(&id) {
                        i.workers.retain(|w| *w != worker);
                        i.joining.remove(&worker);
                    }
                }
            }
            None => {}
        }
        Ok(infos)
    }

    fn on_completion(&mut self, c: inference_lab::simulation::RequestTiming) -> Result<(), String> {
        let i = self
            .buf
            .idx(&c.request_id)
            .ok_or_else(|| format!("completion of unknown request {}", c.request_id))?;
        let now = self.now;
        let r = &mut self.buf.reqs[i];
        r.delivered = c.num_output_tokens;
        r.first_token_t = Some(c.first_token_time);
        r.completion_t = Some(c.completion_time);
        r.cached_per_attempt.push(c.num_cached_tokens);
        if let Some(w) = c.worker {
            r.instance = self.worker_inst.get(&w).copied();
        }
        match r.status {
            Status::InEngine if c.rejected => {
                self.set_final(i, Status::Rejected);
                self.notify(
                    i,
                    Outcome::Failed {
                        t: now,
                        reason: FailKind::Rejected,
                    },
                );
            }
            Status::InEngine => {
                self.set_final(i, Status::Completed);
                let out = c.num_output_tokens;
                self.notify(
                    i,
                    Outcome::Completed {
                        t: c.completion_time,
                        output_tokens: out,
                    },
                );
            }
            // Timed out while inside IL (no patch 10): ran to completion, recorded, status kept.
            Status::TimedOut => {}
            s => return Err(format!("completion of {} in state {s:?}", c.request_id)),
        }
        Ok(())
    }

    fn absorb_failures(&mut self, failed: Vec<FailedRequest>) -> Result<Vec<FailedInfo>, String> {
        let mut out = Vec::new();
        for f in failed {
            let id = f.request.request_id.clone();
            let i = self
                .buf
                .idx(&id)
                .ok_or_else(|| format!("failure of unknown request {id}"))?;
            let inst = f.worker.and_then(|w| self.worker_inst.get(&w.0).copied());
            let r = &mut self.buf.reqs[i];
            r.delivered = f.request.num_output_tokens;
            r.first_token_t = f.request.first_token_time;
            r.tentative_first = f.request.first_token_time;
            r.cached_per_attempt
                .push(f.request.lookup.as_ref().map_or(0, |l| l.hbm_tokens + l.tier_tokens));
            match r.status {
                Status::InEngine => {}
                // Timed out inside IL: the failure ends its last attempt; nothing to recover.
                Status::TimedOut => {
                    r.payload = Payload::None;
                    continue;
                }
                s => return Err(format!("failure of {id} in state {s:?}")),
            }
            let reason = match f.reason {
                FailureReason::WorkerKilled => FailKind::WorkerKilled,
                FailureReason::NoWorker => FailKind::NoWorker,
            };
            r.status = Status::HeldFailed;
            r.payload = Payload::Il(f.request);
            r.instance = inst;
            r.recovery.push(RecoveryMark {
                t: f.time,
                kind: "failed",
                instance: inst,
            });
            self.tr(|| format!("failed:{id}"));
            out.push(FailedInfo {
                id: RequestId(id),
                instance: inst,
                reason,
                t: f.time,
            });
        }
        Ok(out)
    }

    fn set_final(&mut self, i: usize, s: Status) {
        let (counted, status) = (self.buf.reqs[i].counted, self.buf.reqs[i].status);
        debug_assert!(!status.is_final());
        if counted {
            self.counted_unresolved -= 1;
        }
        if status == Status::Pending {
            self.buf.unschedule(i);
        }
        let r = &mut self.buf.reqs[i];
        r.status = s;
        r.payload = Payload::None;
    }

    fn notify(&mut self, i: usize, o: Outcome) {
        if let Workload::Sessions(s) = &mut self.workload {
            s.notify(&self.buf.reqs[i].id, &o);
        }
    }

    // -----------------------------------------------------------------------------------------
    // kills

    /// Kills every live IL worker of `id` (checking `worker_state` first: a worker that already
    /// drained and retired is a no-op). Returns the number of kill reports to step.
    fn kill_il_workers(&mut self, id: InstanceId) -> Result<usize, String> {
        let (pool, workers) = {
            let i = &self.insts[&id];
            (i.pool_id, i.workers.clone())
        };
        let mut n = 0;
        for w in workers {
            if self.engine.worker_state(w).is_some() {
                self.engine.kill_worker(pool, w)?;
                n += 1;
            }
        }
        let i = self.insts.get_mut(&id).unwrap();
        i.workers.clear();
        i.joining.clear();
        Ok(n)
    }

    /// Steps the engine through `n` push_first kill reports at the current time.
    fn drain_kill_reports(&mut self, n: usize) -> Result<Vec<FailedInfo>, String> {
        let mut out = Vec::new();
        for _ in 0..n {
            let o = self.engine.step()?;
            if o.kind != StepKind::WorkerRemoved || o.time.total_cmp(&self.now) != Ordering::Equal
            {
                return Err(format!(
                    "expected a kill report at {}, got {:?} at {}",
                    self.now, o.kind, o.time
                ));
            }
            self.tr(|| format!("kill_report@{}", o.time));
            out.extend(self.absorb_outcome(o)?);
        }
        Ok(out)
    }

    /// Ends an instance (provider kill or user terminate): kills its workers, records the end,
    /// frees its slot, and steps the kill reports.
    fn end_instance(&mut self, id: InstanceId, kind: EndKind) -> Result<Vec<FailedInfo>, String> {
        let n = self.kill_il_workers(id)?;
        let now = self.now;
        let (pool, ns, slot, age, cause) = {
            let i = self.insts.get_mut(&id).unwrap();
            i.end_at(now, kind);
            let age = i.phys.timeline.age_at_end();
            (
                i.pool().clone(),
                i.key_ns(),
                i.phys.slot.slot,
                age,
                i.cause_event_id,
            )
        };
        self.slots.free(&pool, ns, slot);
        let (k, ev) = match kind {
            EndKind::ProviderKill => ("kill", cause),
            EndKind::UserTerminate => ("terminate", None),
        };
        self.event(k, Some(id), ev, json!({ "age_s": age }));
        self.tr(|| format!("{k}:{}", id.0));
        self.drain_kill_reports(n)
    }

    // -----------------------------------------------------------------------------------------
    // external events (§8.2)

    pub(crate) fn process_external(&mut self, t: Time) -> Result<(), String> {
        let mut kills: Vec<KillRec> = Vec::new();
        // Deadline kills at t (scheduled by notices), sorted by instance id.
        while let Some((k, _)) = self.ext.first_key_value() {
            if k.0 .0 > t || k.1 != C_KILL {
                break;
            }
            let (_, e) = self.ext.pop_first().unwrap();
            let Ext::Kill(id) = e else { unreachable!() };
            if self.insts[&id].alive() {
                let failures = self.end_instance(id, EndKind::ProviderKill)?;
                kills.push(KillRec {
                    inst: id,
                    failures,
                    lead_zero: false,
                });
            }
        }
        // Step 2: pool events at t in event_id order, two phases each.
        let mut evs = Vec::new();
        while self.env.peek_time().is_some_and(|x| x <= t) {
            evs.push(self.env.next().expect("peeked event"));
        }
        evs.sort_by_key(|e| e.id);
        let mut noticed: Vec<InstanceId> = Vec::new();
        for ev in evs {
            self.pool_event(ev, t, &mut noticed, &mut kills)?;
        }
        // Step 3: notice re-routes.
        noticed.sort();
        for &id in &noticed {
            self.reroute(id)?;
        }
        // Step 4: ready / join stages (+ on_ready).
        self.process_stages(t)?;
        // Step 5: on_kill (+ on_failed per kill), then on_notice.
        kills.sort_by_key(|k| k.inst);
        for k in kills {
            let ids: Vec<RequestId> = k.failures.iter().map(|f| f.id.clone()).collect();
            let (inst, lz) = (k.inst, k.lead_zero);
            self.tr(|| format!("on_kill:{}", inst.0));
            self.dispatch(Some(inst), |p, c| p.on_kill(c, inst, &ids, lz))?;
            if !k.failures.is_empty() {
                let f = k.failures;
                self.tr(|| format!("on_failed:{}", f.len()));
                self.dispatch(Some(inst), |p, c| p.on_failed(c, &f))?;
            }
        }
        for id in noticed {
            let i = &self.insts[&id];
            if !i.alive() {
                continue;
            }
            let deadline = i.noticed.expect("noticed").1;
            self.tr(|| format!("on_notice:{}", id.0));
            self.dispatch(Some(id), |p, c| p.on_notice(c, id, deadline))?;
        }
        // Step 6: timers.
        while let Some((k, _)) = self.ext.first_key_value() {
            if k.0 .0 > t || k.1 != C_TIMER {
                break;
            }
            let (_, e) = self.ext.pop_first().unwrap();
            let Ext::Timer(tag) = e else { unreachable!() };
            self.tr(|| format!("timer:{tag}"));
            self.dispatch(None, |p, c| p.on_timer(c, tag))?;
        }
        // Step 7: timeouts, then lazy arrivals / releases / resubmissions.
        self.check_abandon(t);
        self.pull_sources(t)?;
        self.flush_pending()?;
        Ok(())
    }

    fn pool_event(
        &mut self,
        ev: PoolEvent,
        t: Time,
        noticed: &mut Vec<InstanceId>,
        kills: &mut Vec<KillRec>,
    ) -> Result<(), String> {
        self.consumed_pool_events += 1;
        self.avail.on_event(&ev);
        self.pool_event_times
            .entry(ev.pool.clone())
            .or_default()
            .push(t);
        self.tr(|| format!("pool_event:{}", ev.id.0));
        self.event(
            "pool_event",
            None,
            Some(ev.id),
            json!({ "pool": ev.pool.to_string(), "severity": ev.severity, "unavailable_s": ev.unavailable_s }),
        );
        // (2a) victims among exposed instances (not noticed, billable), sorted by id.
        let exposed: Vec<_> = self
            .insts
            .values()
            .filter(|i| i.pool() == &ev.pool && i.exposed(t))
            .map(|i| i.slot_view(t))
            .collect();
        if exposed.is_empty() {
            return Ok(());
        }
        let allowed: BTreeSet<InstanceId> = exposed.iter().map(|s| s.instance).collect();
        let mut victims = self.victim.select(&ev, &exposed, self.p.rep_seed);
        victims.sort();
        victims.dedup();
        let mut zero = Vec::new();
        for v in victims {
            if !allowed.contains(&v) {
                return Err(format!("victim model selected unexposed instance {v}"));
            }
            let slot = self.insts[&v].slot_view(t);
            let notice = self.provider.notice.notice(&ev, &slot, self.p.rep_seed);
            let lead = notice.lead_s.max(0.0);
            let deadline = t + lead;
            {
                let i = self.insts.get_mut(&v).unwrap();
                i.noticed = Some((t, deadline));
                i.phys.timeline.noticed = Some((t, deadline));
                i.cause_event_id = Some(ev.id);
            }
            self.event(
                "notice",
                Some(v),
                Some(ev.id),
                json!({ "lead_s": lead, "deadline_s": deadline }),
            );
            self.tr(|| format!("notice:{}", v.0));
            if lead > 0.0 {
                // Stop admission; cancel pending startup stages (weight-load flows).
                let (pool, workers, starting) = {
                    let i = self.insts.get_mut(&v).unwrap();
                    let starting = matches!(
                        i.state,
                        LifecycleState::Booting
                            | LifecycleState::LoadingWeights
                            | LifecycleState::Initializing
                            | LifecycleState::Pending
                    );
                    if starting {
                        i.gen += 1;
                    }
                    (i.pool_id, i.workers.clone(), starting)
                };
                if starting {
                    self.event("drain", Some(v), Some(ev.id), json!({ "cancelled_startup": true }));
                }
                for w in workers {
                    if matches!(
                        self.engine.worker_state(w),
                        Some(WorkerState::Active | WorkerState::Starting)
                    ) {
                        self.engine.drain_worker(pool, w)?;
                    }
                }
                self.ext_push(deadline, C_KILL, v.0, Ext::Kill(v));
                noticed.push(v);
            } else {
                zero.push(v);
            }
        }
        // (2b) zero-lead kills, with their reports stepped now.
        for v in zero {
            let failures = self.end_instance(v, EndKind::ProviderKill)?;
            kills.push(KillRec {
                inst: v,
                failures,
                lead_zero: true,
            });
        }
        Ok(())
    }

    /// Step 3: unstarted requests of a noticed instance go back through the buffer.
    fn reroute(&mut self, id: InstanceId) -> Result<(), String> {
        let (pool, workers) = {
            let i = &self.insts[&id];
            if !i.alive() {
                return Ok(());
            }
            (i.pool_id, i.workers.clone())
        };
        let now = self.now;
        for w in workers {
            if self.engine.worker_state(w).is_none() {
                continue;
            }
            for req in self.engine.take_unstarted(pool, w)? {
                let i = self
                    .buf
                    .idx(&req.request_id)
                    .ok_or_else(|| format!("re-route of unknown {}", req.request_id))?;
                let r = &mut self.buf.reqs[i];
                if r.status != Status::InEngine {
                    return Err(format!("re-route of {} in {:?}", r.id, r.status));
                }
                r.payload = Payload::Il(req);
                r.instance = None;
                r.recovery.push(RecoveryMark {
                    t: now,
                    kind: "reroute",
                    instance: Some(id),
                });
                let rid = r.id.clone();
                self.buf.schedule(i, now);
                self.tr(|| format!("reroute:{rid}"));
            }
        }
        Ok(())
    }

    /// Step 4: lifecycle stages due at or before t, then `on_ready` for instances that became
    /// ready (sorted by instance id).
    fn process_stages(&mut self, t: Time) -> Result<(), String> {
        let mut ready = Vec::new();
        loop {
            let key = self
                .ext
                .keys()
                .find(|k| k.1 == C_STAGE)
                .copied()
                .filter(|k| k.0 .0 <= t);
            let Some(key) = key else { break };
            let Ext::Stage { inst, stage, gen } = self.ext.remove(&key).unwrap() else {
                unreachable!()
            };
            let i = &self.insts[&inst];
            if !i.alive() || i.gen != gen {
                continue;
            }
            if let Some(r) = self.run_stage(inst, stage, t)? {
                ready.push(r);
            }
        }
        ready.sort();
        for id in ready {
            if self.insts[&id].alive() {
                self.tr(|| format!("on_ready:{}", id.0));
                self.dispatch(Some(id), |p, c| p.on_ready(c, id))?;
            }
        }
        Ok(())
    }

    fn schedule_stage(&mut self, id: InstanceId, stage: Stage, at: Time) {
        let gen = self.insts[&id].gen;
        self.ext_push(at, C_STAGE, id.0, Ext::Stage { inst: id, stage, gen });
    }

    /// Runs one stage; returns the instance if it became ready to serve.
    fn run_stage(
        &mut self,
        id: InstanceId,
        stage: Stage,
        t: Time,
    ) -> Result<Option<InstanceId>, String> {
        let lc = self.p.lifecycle.clone();
        let (role, standby, resident) = {
            let i = &self.insts[&id];
            (i.role, i.standby, i.phys.weights_resident)
        };
        let load_s = self.role_spec(role).unwrap().load_s;
        self.tr(|| format!("stage:{}:{stage:?}", id.0));
        match stage {
            Stage::LaunchStart => self.start_running(id, t)?,
            Stage::BootDone => {
                if standby && !resident {
                    let i = self.insts.get_mut(&id).unwrap();
                    i.set_state(t, LifecycleState::Standby);
                    i.ready_s = Some(t);
                    self.event("ready_join", Some(id), None, json!({ "standby": true }));
                } else {
                    self.insts
                        .get_mut(&id)
                        .unwrap()
                        .set_state(t, LifecycleState::LoadingWeights);
                    // INTEGRATION TODO (IL patch 4): a `wl:` flow via Engine::submit_flow; its
                    // completion replaces this fixed-duration stage.
                    self.schedule_stage(id, Stage::LoadDone, t + load_s);
                }
            }
            Stage::LoadDone => {
                self.insts
                    .get_mut(&id)
                    .unwrap()
                    .set_state(t, LifecycleState::Initializing);
                self.schedule_stage(id, Stage::InitDone, t + lc.init_s);
            }
            Stage::InitDone => {
                if standby {
                    let i = self.insts.get_mut(&id).unwrap();
                    i.set_state(t, LifecycleState::Standby);
                    i.ready_s = Some(t);
                    self.event("ready_join", Some(id), None, json!({ "standby": true }));
                } else {
                    self.join(id, t)?;
                    return Ok(Some(id));
                }
            }
            Stage::PromoteDone => {
                self.join(id, t)?;
                return Ok(Some(id));
            }
        }
        Ok(None)
    }

    fn start_running(&mut self, id: InstanceId, t: Time) -> Result<(), String> {
        {
            let i = self.insts.get_mut(&id).unwrap();
            i.running_s = Some(t);
            i.phys.timeline.running_at = Some(t);
            i.set_state(t, LifecycleState::Booting);
        }
        self.add_workers(id)?;
        let boot = self.p.lifecycle.boot_s;
        self.schedule_stage(id, Stage::BootDone, t + boot);
        Ok(())
    }

    /// Schedules the join of every replica of `id` at t; the instance serves from t.
    fn join(&mut self, id: InstanceId, t: Time) -> Result<(), String> {
        let workers = self.insts[&id].workers.clone();
        for &w in &workers {
            self.engine.join_worker_at(w, t)?;
        }
        let i = self.insts.get_mut(&id).unwrap();
        i.joining.extend(workers);
        i.set_state(t, LifecycleState::Serving);
        if i.ready_s.is_none() {
            i.ready_s = Some(t);
        }
        if i.launched_standby && i.promoted_s.is_none() && !i.standby {
            i.promoted_s = Some(t);
        }
        self.event("ready_join", Some(id), None, json!({ "standby": false }));
        Ok(())
    }

    /// Step 7a: T_abandon (from original arrival to first token; not reset by resubmission).
    fn check_abandon(&mut self, t: Time) {
        while let Some((&(OrdF64(dl), i), _)) = self.buf.abandon.first_key_value() {
            if dl > t {
                break;
            }
            self.buf.abandon.pop_first();
            if self.buf.reqs[i].status.is_final() || self.buf.has_first_token(i, dl) {
                continue;
            }
            // INTEGRATION TODO (IL patch 10): cancel_request(id) for a request inside IL; until
            // then it runs to completion and is recorded, status timed_out.
            self.set_final(i, Status::TimedOut);
            self.buf.reqs[i].timed_out_t = Some(dl);
            self.notify(i, Outcome::TimedOut { t: dl });
            let id = self.buf.reqs[i].id.clone();
            self.tr(|| format!("timed_out:{id}"));
        }
        // INTEGRATION TODO (IL patch 11): T_gap after the first token needs per-token commits
        // (StepOutcome.committed); not implemented.
    }

    /// Step 7b: releases due at or before t enter the buffer (pending at their release time).
    fn pull_sources(&mut self, t: Time) -> Result<(), String> {
        loop {
            let r = match &mut self.workload {
                Workload::Open(s) => {
                    if s.peek_time().is_some_and(|x| x <= t) {
                        s.next()
                    } else {
                        None
                    }
                }
                Workload::Sessions(s) => match s.peek() {
                    Peek::At(x) if x <= t => s.next_release(),
                    _ => None,
                },
            };
            let Some(r) = r else { break };
            self.consumed_releases += 1;
            if r.counted {
                self.counted_unresolved += 1;
            }
            let due = spotlab_core::max_time(r.t, self.now);
            self.buf.add_release(r, due, self.p.t_abandon)?;
        }
        if self.source_peek().is_none() {
            self.source_done = true;
        }
        Ok(())
    }

    /// Submits every pending request due by now, if the gate is open (lazily, at the current
    /// time; ties by (due, insertion)).
    fn flush_pending(&mut self) -> Result<(), String> {
        if !self.gate_open() {
            return Ok(());
        }
        let b_kv = self.engine_block_size();
        while let Some((&(OrdF64(due), seq), &i)) = self.buf.pending.first_key_value() {
            if due > self.now {
                break;
            }
            self.buf.pending.remove(&(OrdF64(due), seq));
            let r = &mut self.buf.reqs[i];
            debug_assert_eq!(r.status, Status::Pending);
            let req = match std::mem::replace(&mut r.payload, Payload::None) {
                Payload::Release(rel) => crate::workload::blocks::to_il_request(&rel, b_kv, rel.output_tokens)?,
                Payload::Il(q) => q,
                Payload::None => return Err(format!("{} pending without payload", r.id)),
            };
            r.status = Status::InEngine;
            r.attempts += 1;
            if r.attempts > 1 {
                r.recovery.push(RecoveryMark {
                    t: self.now,
                    kind: "resubmit",
                    instance: None,
                });
            }
            let id = r.id.clone();
            self.tr(|| format!("submit:{id}"));
            self.engine.submit(req);
        }
        Ok(())
    }

    pub(crate) fn engine_block_size(&self) -> u32 {
        self.p.b_kv
    }

    // -----------------------------------------------------------------------------------------
    // policy dispatch

    /// Runs one policy callback with a fresh [`Ctx`], applies its deferred actions in issue
    /// order, and recursively dispatches `on_failed` for the kill reports of any
    /// `kill_workers` / `terminate` among them.
    fn dispatch<F>(&mut self, subject: Option<InstanceId>, f: F) -> Result<(), String>
    where
        F: FnOnce(&mut dyn RecoveryPolicy, &mut dyn spotlab_core::Ctx),
    {
        let mut f = Some(f);
        self.dispatch_dyn(subject, &mut |p, c| (f.take().expect("called once"))(p, c))
    }

    fn dispatch_dyn(
        &mut self,
        subject: Option<InstanceId>,
        f: &mut dyn FnMut(&mut dyn RecoveryPolicy, &mut dyn spotlab_core::Ctx),
    ) -> Result<(), String> {
        let mut policy = self.policy.take().expect("policy re-entered");
        let (actions, errors) = {
            let mut ctx = DriverCtx::new(self, subject);
            f(policy.as_mut(), &mut ctx);
            ctx.finish()
        };
        self.policy = Some(policy);
        if let Some(e) = errors.into_iter().next() {
            return Err(format!("policy error: {e}"));
        }
        let failures = self.apply(actions, subject)?;
        if !failures.is_empty() {
            self.tr(|| format!("on_failed:{}", failures.len()));
            self.dispatch_dyn(subject, &mut |p, c| p.on_failed(c, &failures))?;
        }
        Ok(())
    }

    fn apply(
        &mut self,
        actions: Vec<Action>,
        subject: Option<InstanceId>,
    ) -> Result<Vec<FailedInfo>, String> {
        let mut failures = Vec::new();
        let now = self.now;
        for a in actions {
            match a {
                Action::Drain(id) => {
                    let (pool, workers) = {
                        let i = &self.insts[&id];
                        if !i.alive() {
                            continue;
                        }
                        (i.pool_id, i.workers.clone())
                    };
                    for w in workers {
                        if matches!(
                            self.engine.worker_state(w),
                            Some(WorkerState::Active | WorkerState::Starting)
                        ) {
                            self.engine.drain_worker(pool, w)?;
                        }
                    }
                    self.event("drain", Some(id), None, json!({}));
                }
                Action::KillWorkers(id) => {
                    if !self.insts[&id].alive() {
                        continue;
                    }
                    let n = self.kill_il_workers(id)?;
                    let i = self.insts.get_mut(&id).unwrap();
                    i.set_state(now, LifecycleState::WorkersKilled);
                    i.gen += 1;
                    self.event("kill_workers", Some(id), None, json!({ "workers": n }));
                    self.tr(|| format!("kill_workers:{}", id.0));
                    failures.extend(self.drain_kill_reports(n)?);
                }
                Action::Terminate(id) => {
                    if !self.insts[&id].alive() {
                        continue;
                    }
                    failures.extend(self.end_instance(id, EndKind::UserTerminate)?);
                }
                Action::Launch(l) => {
                    let spec = self.role_spec(l.role).unwrap().clone();
                    let mut inst = Inst::new(NewInst {
                        id: l.id,
                        pool: l.pool.clone(),
                        key_ns: l.key_ns,
                        slot: l.slot,
                        role: l.role,
                        pool_id: spec.il_pool,
                        market: l.market,
                        instance_type: spec.instance_type.clone(),
                        standby: l.standby,
                        weights_resident: l.weights_resident,
                        launched_s: now,
                    });
                    inst.cause_instance = subject;
                    inst.cause_event_id = subject.and_then(|s| self.insts[&s].cause_event_id);
                    self.insts.insert(l.id, inst);
                    match l.at {
                        None => {
                            self.event(
                                "launch",
                                Some(l.id),
                                None,
                                json!({ "pool": l.pool.to_string(), "slot": l.slot, "standby": l.standby }),
                            );
                            self.tr(|| format!("launch:{}", l.id.0));
                            self.start_running(l.id, now)?;
                        }
                        Some(at) => {
                            self.event(
                                "launch_scheduled",
                                Some(l.id),
                                None,
                                json!({ "pool": l.pool.to_string(), "slot": l.slot, "at_s": at }),
                            );
                            self.schedule_stage(l.id, Stage::LaunchStart, at);
                        }
                    }
                }
                Action::Promote(id) => {
                    let lat = self.p.lifecycle.promotion_latency_s;
                    let (ok, resident) = {
                        let i = &self.insts[&id];
                        (
                            i.alive() && i.standby && i.state == LifecycleState::Standby,
                            i.phys.weights_resident,
                        )
                    };
                    if !ok {
                        return Err(format!("promote_standby({id}): not a ready standby"));
                    }
                    self.insts.get_mut(&id).unwrap().standby = false;
                    self.event("promote", Some(id), None, json!({ "weights_resident": resident }));
                    self.tr(|| format!("promote:{}", id.0));
                    if resident {
                        // Promotion latency is billed as standby (timeline stays Standby).
                        self.schedule_stage(id, Stage::PromoteDone, now + lat);
                    } else {
                        let load_s = self.role_spec(self.insts[&id].role).unwrap().load_s;
                        self.insts
                            .get_mut(&id)
                            .unwrap()
                            .set_state(now, LifecycleState::LoadingWeights);
                        self.schedule_stage(id, Stage::LoadDone, now + load_s);
                    }
                }
                Action::Resubmit(idxs, at) => {
                    let at = spotlab_core::max_time(at, now);
                    for i in idxs {
                        self.buf.schedule(i, at);
                    }
                }
                Action::Drop(idxs) => {
                    for i in idxs {
                        self.set_final(i, Status::Dropped);
                        self.notify(
                            i,
                            Outcome::Failed {
                                t: now,
                                reason: FailKind::Dropped,
                            },
                        );
                    }
                }
                Action::Timer(t, tag) => {
                    self.ext_push(t, C_TIMER, 0, Ext::Timer(tag));
                }
            }
        }
        Ok(failures)
    }
}
