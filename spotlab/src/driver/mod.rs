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
//! 7. T_abandon / T_gap checks, then lazy arrivals / releases / resubmissions; re-peek.
//!
//! **Weight loading (arch §8.4, §8.6).** After boot, an instance fetches its model weights
//! (streaming: one `wl:` flow per replica process; download-then-deser: one shared fetch) from
//! the external weight source to its replicas' GPUs
//! (IL patch 4); the flows share the node NIC (total and IP sub-cap edges) and the source's
//! aggregate edge with every other flow in flight, so concurrent replacements contend.
//! Deserialization follows once all have arrived, then engine init. Burstable NICs start at their burst rate and drop
//! to the baseline `burst_s` after launch (a driver-scheduled `set_edge_capacity`, step 4). A
//! notice or kill during loading cancels the flows.
//!
//! **Tokens and timeouts (arch §7.2).** Committed tokens (IL patch 11) give each request's
//! TPOT, max inter-token gap and stall count, and drive the T_gap timeout; T_abandon / T_gap
//! timeouts and the in-flight turns of an abandoned session are cancelled inside IL (patch 10),
//! releasing their KV.
//!
//! Policy actions are deferred and applied after each callback; actions that kill IL workers
//! trigger a recursive `on_failed` with the kill reports (schemas §7 `Ctx` doc comment).

pub mod buffer;
pub mod build;
pub mod config;
pub mod ctx;
#[allow(dead_code)] // Parts serve the replica-keyed `Ctx` (Wave B).
mod loss;
mod settle;
#[allow(dead_code)] // Parts serve the replica-keyed `Ctx` (Wave B).
mod view;
pub mod doubles;
pub mod instances;
pub mod observe;
pub mod outputs;
mod callbacks;
pub mod readout;
mod passes;
mod pp_trace;
mod runtime;
pub mod record;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod handoff_tests;

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use inference_lab::kv_cache::{Endpoint as IlEndpoint, ExternalEndpoint};
use inference_lab::request::Request;
use inference_lab::simulation::engine::CancelOutcome;
use inference_lab::simulation::{
    Engine, FailedRequest, FailureReason, HandoffEnd, HandoffFlow, Placement, PoolId, StepKind, StepOutcome, WorkerEvent,
    WorkerId, WorkerState,
};
use serde_json::json;
use inference_lab::simulation::{MigrationAbortReason, MigrationEventKind};
use spotlab_core::provider::LaunchLocation;
use spotlab_core::{
    AbortReason, Availability, Ctx, EnvironmentProcess, EventId, ExecutionKey, FailKind, FailedInfo, InstanceId,
    LifecycleState, Market, MigrationId, MigrationKind, MigrationReport, OpenLoopSource, Outcome,
    Peek, PoolEvent, PoolKey, PhysicalLossKind, ProviderModel,
    ReplicaId, ReplicaMember, ReplicaState, RequestId, Role, SessionSource, SlotOccupancy, Time, Timeline, VictimModel, WindowOutcome, WorkerRef,
};
use spotlab_core::RecoveryPolicy;
use spotlab_core::{PolicyNote, RebalanceTransition};
use sha2::{Digest, Sha256};

use spotlab_core::workload::sources::{SessionFormSource, SessionRecord};

use buffer::{Buffer, Payload, RecoveryMark, Status};
use config::{Lifecycle, SloConfig};
use ctx::{Action, DriverCtx};
use instances::{EndKind, Inst, MemberKey, NewInst, Replica, Slots, Stage};
use observe::{ActionRow, MigInfo, Observer};
pub use pp_trace::{write_pp_trace, PP_TRACE_ENV};
use runtime::ReplicaRuntime;
pub use runtime::{PpReload, PpReshardSpec, PpRoleSpec, PpShrinkSpec};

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
    /// A source-side error that must fail the run (the `fixed_concurrency` churn guard).
    fn fault(&self) -> Option<String> {
        None
    }
}

impl SessionWorkload for SessionFormSource {
    fn records(&self) -> Vec<SessionRecord> {
        self.session_records()
    }
    fn fault(&self) -> Option<String> {
        SessionFormSource::fault(self).map(str::to_string)
    }
}

/// Name of the external weight-source endpoint (an object store) in IL's memory graph.
pub const WEIGHT_SOURCE: &str = "weights";

/// Adds the external weight source to `engine`'s memory graph: an aggregate throughput every
/// `wl:` flow shares, reached over IP (arch §8.6 "Weight source").
pub fn add_weight_source(engine: &Engine, throughput_bytes_per_s: f64) -> Result<(), String> {
    engine
        .memory()
        .lock()
        .unwrap()
        .add_external(ExternalEndpoint {
            name: WEIGHT_SOURCE.into(),
            throughput: throughput_bytes_per_s,
            latency: 0.0,
            protocol: Some("ip".into()),
        })
}

/// How an instance's weights are loaded (arch §8.4).
#[derive(Clone, Debug, PartialEq)]
pub enum WeightLoad {
    /// A fixed duration, no flow (driver unit tests).
    #[cfg(test)]
    Fixed { s: f64 },
    /// `fetches` `wl:` flows of `bytes` each (one replica's resident weights) from
    /// [`WEIGHT_SOURCE`] to the instance's replicas' GPUs (streaming: one per replica;
    /// download-then-deser: one shared fetch), each with an optional per-flow cap, then, once
    /// all have arrived, `deser_s` of deserialization.
    Flow {
        bytes: u64,
        fetches: u32,
        cap_bytes_per_s: Option<f64>,
        deser_s: f64,
    },
}

struct LoadPlan {
    stages: Vec<LoadStage>,
    readiness: LoadReadiness,
}

struct LoadStage {
    bytes: u64,
    src: IlEndpoint,
    dst: IlEndpoint,
    cap_bytes_per_s: Option<f64>,
    /// SPOTLAB: PP recovery (b). A re-shard leg (`wl:ss:` weights, `rec:ss:` KV) or a plain
    /// weight load.
    kind: LoadKind,
}

/// SPOTLAB: PP recovery (b). What a [`LoadStage`] moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoadKind {
    Weights,
    /// A re-shard's weight leg (peer copy or checkpoint read).
    ReshardWeights,
    /// A re-shard's KV layer slice (`rec` class).
    ReshardKv,
}

/// Deserialization (then init) of these members waits for the listed stages.
#[derive(Clone, Debug)]
struct LoadReadiness {
    /// The replica members bound to the instance this load serves (empty: a resident
    /// standby's own load).
    members: Vec<MemberKey>,
    required_stages: Vec<usize>,
    deser_s: f64,
    /// A promotion latency only: the lifecycle state stays (billed as standby).
    keep_state: bool,
}

#[derive(Clone, Debug)]
struct ActiveLoad {
    readiness: LoadReadiness,
    /// By stage index, the in-flight entry in Driver::flows.
    pending: Vec<Option<usize>>,
}

/// Burstable NIC terms of a role's instance type (arch §8.6): the node NIC's total edges run at
/// the burst rate from launch for `burst_s`, then at the baseline (bytes/s).
#[derive(Clone, Debug, PartialEq)]
pub struct NicBurst {
    pub burst_bytes_per_s: f64,
    pub baseline_bytes_per_s: f64,
    pub burst_s: f64,
}

/// Static description of one serving role.
#[derive(Clone, Debug)]
pub struct RoleSpec {
    pub role: Role,
    /// IL pool of this role.
    pub il_pool: PoolId,
    pub instance_type: String,
    pub replicas_per_instance: u32,
    pub load: WeightLoad,
    pub nic_burst: Option<NicBurst>,
    pub pp: Option<PpRoleSpec>,
    /// Router detection delay of zero-lead kills, s (arch §8.9; `[policy] detect_s`, alias
    /// `pp_detect_s`); 0 = immediate.
    pub detect_s: f64,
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
    pub location: LaunchLocation,
    pub t_warm: Time,
    pub t_end: Time,
    pub t_sess_max: Time,
    pub max_tail: Time,
    pub t_abandon: f64,
    pub t_gap: f64,
    /// Stall threshold g of `stall_count` (arch §7.2): the smallest finite `max_gap_g_s` of the
    /// SLOs; infinite = no SLO bounds the gap (`stall_count` is then null).
    pub stall_g_s: f64,
    pub lifecycle: Lifecycle,
    pub rep_seed: u64,
    pub roles: Vec<RoleSpec>,
    pub slos: Vec<SloConfig>,
    pub pool_universe: Vec<PoolKey>,
    /// Engine KV block size (IL scheduler `block_size`).
    pub b_kv: u32,
    /// Record an ordering trace (tests).
    pub trace: bool,
    /// Event-conditioned runs: the injected shock and the stationary age-at-kill sample its
    /// victims' refund ages are drawn from (schemas §0.5 `ec_age`).
    pub ec_ages: Option<EcAges>,
    /// SPOTLAB: patch 7. Per-flow cap of `rec` flows and of [`Ctx::flow_estimate_s`]
    /// (`[network] handoff_flow_cap = "protocol"`, the default: the hand-off or migration protocol's
    /// single-flow limit × streams),
    /// bytes/s; `None` = uncapped.
    pub rec_flow_cap: Option<f64>,
    /// Refusal probe interval (availability.md §3.4): `Some(s)` with `unavailable.params` (the
    /// policy sees `until = now + s`); `None` = the true window end (legacy forms, `"oracle"`).
    pub probe_s: Option<f64>,
    /// Optional headroom between starting a PP prefill drain and its first noticed member kill.
    pub pp_prefill_notice_guard_s: Option<f64>,
    pub pp_prefill_notice_guard_only_if_all_at_risk: bool,
    pub pp_decode_fallback: bool,
    /// Availability outputs (availability.md §5).
    pub avail_out: AvailOutputs,
}

/// Which availability.md §5 outputs a run writes. All off = legacy outputs.
#[derive(Clone, Debug, Default)]
pub struct AvailOutputs {
    /// `unavailable.params` set: `pool_event` `details.window` and `summary.availability`.
    pub details: bool,
    /// `[outputs] fleet_mix`: `summary.fleet_mix` and `instances.jsonl` `purpose`.
    pub fleet_mix: bool,
    /// `[outputs] policy_notes`: `opf_note` rows.
    pub policy_notes: bool,
    /// `[outputs] event_digest`: `summary.event_stream`.
    pub event_digest: bool,
    /// `[outputs] subwindow_s`: `summary.subwindows`.
    pub subwindow_s: Option<f64>,
}

/// Version of the `summary.event_stream` line format (availability.md §5).
pub const EVENT_STREAM_VERSION: &str = "pool_event_stream.v1";

/// Victim-age draws of an event-conditioned run (arch §6.4).
#[derive(Clone, Debug)]
pub struct EcAges {
    pub event_id: EventId,
    pub k: u32,
    pub j: u32,
    /// Sorted stationary age-at-kill sample, s.
    pub sorted_ages: Vec<f64>,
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
        /// The bound members a load or init stage belongs to.
        members: Vec<MemberKey>,
    },
    /// A policy timer; `subject` is the instance whose callback set it (the cause of what the
    /// timer's callback launches).
    Timer { tag: u64, subject: Option<InstanceId> },
    /// A scheduled NIC capacity change (burst end), §8.2 step 4.
    NicCap { edges: Vec<usize>, bytes_per_s: f64 },
    /// Drain a PP prefill execution in Phase 3 once its notice guard is reached.
    NoticeDrain { execution: ExecutionKey, instance: InstanceId },
}

const C_KILL: u8 = 0;
const C_STAGE: u8 = 1;
const C_TIMER: u8 = 2;
const C_NIC: u8 = 3;
const C_NOTICE_DRAIN: u8 = 4;

/// Per-pool window outcome indices of `Driver::window_outcomes`.
pub(crate) const W_OPENED: u8 = 0;
pub(crate) const W_SUPPRESSED: u8 = 1;
pub(crate) const W_NOT_TRIGGERED: u8 = 2;
pub(crate) const W_NOT_APPLICABLE: u8 = 3;

/// A driver flow (flows.jsonl, schemas §6.4).
#[derive(Clone, Debug)]
pub struct FlowRec {
    pub id: String,
    pub class: &'static str,
    pub instance: InstanceId,
    pub src: String,
    pub dst: String,
    /// IL worker at the destination, when the flow targets its GPU.
    pub worker: Option<u32>,
    pub bytes: u64,
    pub start: Time,
    pub end: Option<Time>,
    pub cancelled: bool,
    /// SPOTLAB: patch 7. Deadline (a notice's kill time) and IL's completion record (deadline
    /// met, slack, slowdown), once completed.
    pub deadline_t: Option<Time>,
    pub stat: Option<inference_lab::kv_cache::FlowStat>,
    /// Bytes moved before a cancel (billed as transfer); `None` unless cancelled.
    pub moved: Option<u64>,
}

/// One line of instance_events.jsonl.
#[derive(Clone, Debug)]
pub struct InstanceEvent {
    pub t: Time,
    pub kind: &'static str,
    pub instance: Option<InstanceId>,
    pub event_id: Option<EventId>,
    pub details: serde_json::Value,
}

/// IL patch 8: a migration begun and not yet ended.
#[derive(Clone, Debug)]
struct MigRec {
    req: usize,
    begin_t: Time,
    frozen: bool,
    bytes: u64,
    /// The request's last commit before the freeze.
    last_commit: Option<Time>,
}

/// IL patch 8: migration counters for summary.json (§6).
#[derive(Clone, Debug, Default)]
pub struct MigStats {
    /// `migrate` actions applied (refusals included).
    pub attempted: u64,
    pub succeeded: u64,
    /// Aborts and refusals, by reason.
    pub aborted: BTreeMap<&'static str, u64>,
    /// Bytes of delivered migrations.
    pub bytes_migrated: u64,
    /// Bytes of migrations aborted after their freeze.
    pub bytes_aborted: u64,
    pub evictions: u64,
    /// `(delivery time, bytes)` of each delivered migration (billed as transfer).
    pub delivered: Vec<(Time, u64)>,
    /// `(abort time, bytes moved)` of each aborted migration that moved bytes (billed as
    /// transfer, like a cancelled weight load).
    pub aborted_moved: Vec<(Time, u64)>,
}

fn abort_reason(r: MigrationAbortReason) -> AbortReason {
    match r {
        MigrationAbortReason::NoCapacity => AbortReason::NoCapacity,
        MigrationAbortReason::Precondition => AbortReason::Precondition,
        MigrationAbortReason::SourceKilled => AbortReason::SourceKilled,
        MigrationAbortReason::DestKilled => AbortReason::DestKilled,
        MigrationAbortReason::Finished => AbortReason::Finished,
        MigrationAbortReason::Preempted => AbortReason::Preempted,
        MigrationAbortReason::Cancelled => AbortReason::Cancelled,
        MigrationAbortReason::Policy => AbortReason::Policy,
    }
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
    ext: BTreeMap<(OrdF64, u8, u64, u64), Ext>,
    /// Stop at t_end when no provider kill can occur in the refund tail (see `tail_end`).
    pub(crate) skip_idle_tail: bool,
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
    /// Driver flows, in submission order, and their index by id.
    pub(crate) flows: Vec<FlowRec>,
    flow_index: BTreeMap<String, usize>,
    /// Victims of the injected event-conditioned shock and their drawn refund ages.
    pub(crate) ec_victim_ages: Vec<(InstanceId, f64)>,
    /// IL patch 8: next migration id, migrations in flight, reports awaiting `on_migration`,
    /// whether they are being dispatched, and the run's counters.
    next_mig: u64,
    migs: BTreeMap<MigrationId, MigRec>,
    mig_reports: std::collections::VecDeque<MigrationReport>,
    mig_dispatching: bool,
    pub(crate) mig_stats: MigStats,
    /// Record P/D hand-off flows (flows.jsonl `handoff` lines; `artifacts.flows = "full"`).
    record_handoffs: bool,
    record_kill_cause: bool,
    /// `spotlab-run --passes` (schemas §6.7.9): the per-pass tables, streamed while the run goes.
    /// Write-only; never changes the simulation.
    pass_sink: Option<passes::PassSink>,
    /// The closed per-pass tables' `outputs.json` `files` entries (empty without `--passes`).
    pub(crate) pass_files: Vec<(String, serde_json::Value)>,
    /// Ended P/D hand-off flows (IL patch 15), in end order, when recorded.
    pub(crate) handoff_flows: Vec<HandoffRec>,
    /// Run outputs v1 recorder: write-only, never read by the simulation (observe.rs).
    pub(crate) obs: Observer,
    // ---- availability.md §3.5.4 / §5 (WP R3)
    /// Window refusals (`launch_unavailable` reason window) per pool: refusal times.
    pub(crate) window_refusals: BTreeMap<PoolKey, Vec<Time>>,
    /// Window outcome of every consumed pool event per pool: `(t, W_*)`.
    pub(crate) window_outcomes: BTreeMap<PoolKey, Vec<(Time, u8)>>,
    /// `summary.event_stream`: SHA-256 of the consumed events with t < t_end, and their count.
    pub(crate) digest: Option<(Sha256, u64)>,
    /// N_target(R): active instances of each role in the warm-start fleet.
    pub(crate) n_target: BTreeMap<Role, u32>,
    /// `summary.fleet_mix` rebalance counts, per role, from the policy's notes.
    pub(crate) rebalance_counts: BTreeMap<Role, BTreeMap<&'static str, u64>>,
    /// Replica membership and lifecycle (spec §2(d)).
    pub(crate) rt: ReplicaRuntime,
    /// Rebalance-owned intervals `[PrespinStarted, end)` per replacement (`None` = still owned).
    pub(crate) owned: BTreeMap<InstanceId, Vec<(Time, Option<Time>)>>,
    /// Losses and their detection (spec §2(e), arch §8.9).
    pub(crate) loss: loss::LossPipeline,
    /// The driver side of settlement and detection.
    pub(crate) settle: settle::Settlement,
}

/// `summary.fleet_mix` rebalance counter of a transition (`None`: not counted).
pub(crate) fn rebalance_counter(t: RebalanceTransition) -> Option<&'static str> {
    use RebalanceTransition::*;
    Some(match t {
        PrespinStarted => "prespin_started",
        Committed => "committed",
        CommittedOdTerminated => "committed_od_terminated",
        Abandoned => "abandoned",
        Drained => "drained",
        DrainTimeout => "drain_timeouts",
        DrainInterrupted => "drain_interrupted",
        AdoptedAsRecovery => "adopted_as_recovery",
        FallbackCreated | FallbackInterrupted => return None,
    })
}

/// A P/D KV hand-off flow (flows.jsonl class `handoff`), from IL patch 15's records.
#[derive(Clone, Debug)]
pub struct HandoffRec {
    pub request: String,
    /// Source (prefill) and destination (decode) instances and IL workers.
    pub src: Option<InstanceId>,
    pub dst: Option<InstanceId>,
    pub src_worker: u32,
    pub dst_worker: u32,
    pub bytes: u64,
    /// Crossed both instances' NICs (`[network].handoff_protocol` not off).
    pub via_nics: bool,
    pub start: Time,
    pub end: Option<Time>,
    /// `delivered` | `cancelled` | `source_killed` | `destination_killed`; `None` in flight.
    pub outcome: Option<&'static str>,
    /// SPOTLAB: patch 7. Deadline of the noticed source, its outcome and slack, and slowdown
    /// (delivered hand-offs; see IL `HandoffFlow`).
    pub deadline_t: Option<Time>,
    pub deadline_met: Option<bool>,
    pub slack_at_completion: Option<f64>,
    pub slowdown: Option<f64>,
    /// SPOTLAB: PP package 4 (review). A layer-sliced (NIXL) hand-off's legs with the bytes
    /// each moved (empty for a single flow). Written only to the `SPOTLAB_PP_TRACE` trace.
    pub legs: Vec<inference_lab::kv_cache::KvLeg>,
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
            ext: BTreeMap::new(),
            skip_idle_tail: true,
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
            flows: Vec::new(),
            flow_index: BTreeMap::new(),
            ec_victim_ages: Vec::new(),
            next_mig: 0,
            migs: BTreeMap::new(),
            mig_reports: std::collections::VecDeque::new(),
            mig_dispatching: false,
            mig_stats: MigStats::default(),
            record_handoffs: false,
            record_kill_cause: false,
            pass_sink: None,
            pass_files: Vec::new(),
            handoff_flows: Vec::new(),
            obs: Observer::default(),
            window_refusals: BTreeMap::new(),
            window_outcomes: BTreeMap::new(),
            digest: None,
            n_target: BTreeMap::new(),
            rebalance_counts: BTreeMap::new(),
            rt: ReplicaRuntime::default(),
            owned: BTreeMap::new(),
            loss: loss::LossPipeline::default(),
            settle: settle::Settlement::default(),
        };
        if d.p.avail_out.event_digest {
            d.digest = Some((Sha256::new(), 0));
        }
        // OPF role targets count replicas (k per packed width-1 instance; W instances per
        // replica of a width-W role).
        let mut members: BTreeMap<Role, u32> = BTreeMap::new();
        for f in init.fleet.iter().filter(|f| !f.standby) {
            *members.entry(f.role).or_default() += 1;
        }
        for (role, n) in members {
            let spec = d.role_spec(role).ok_or_else(|| format!("fleet role {role} not configured"))?;
            let width = spec.pp.as_ref().map_or(1, |pp| pp.stages.len().max(1)) as u32;
            let k = if width == 1 { spec.replicas_per_instance as u32 } else { 1 };
            d.n_target.insert(role, n / width * k);
        }
        if let Some(p) = d.policy.as_mut() {
            p.set_role_targets(&d.n_target);
        }
        d.obs = Observer::new(observe::Level::default(), d.p.t_warm, d.p.t_end);
        d.obs.entry_pool = d
            .p
            .roles
            .iter()
            .find(|r| matches!(r.role, Role::Aggregated | Role::Prefill))
            .map(|r| r.il_pool);
        d.obs.pd = d.p.roles.iter().any(|r| r.role == Role::Prefill);
        // IL patch 8: migrations are `rec` flows, capped like the driver's (patch 7 §5).
        if let Some(cap) = d.p.rec_flow_cap {
            let mut cfg = d.engine.migration_config();
            cfg.flow_cap_bytes_per_s = Some(cap);
            d.engine.set_migration_config(cfg);
        }
        d.rt_init_roles()?;
        d.setup_fleet(&init.fleet)?;
        Ok(d)
    }

    /// Record P/D hand-off flows for flows.jsonl (off by default: one line per hand-off).
    pub fn set_record_handoffs(&mut self, on: bool) {
        self.record_handoffs = on;
    }

    /// Stream every pass into `dir` (`passes.parquet`, `pass_entries.parquet`,
    /// `pass_stages.parquet`; schemas §6.7.9), or stop recording (`None`, the default). Recording
    /// never changes the simulation.
    pub fn set_record_passes(&mut self, dir: Option<&std::path::Path>) -> Result<(), String> {
        self.pass_sink = dir.map(passes::PassSink::new).transpose()?;
        // ttft-async-scheduling.md §6: single-stage async passes carry their engine stage times
        // (compute start after the submission, the forming `step`), so `passes.step` is set
        // under async as schemas §6.7.9 documents. Sync passes stay as before.
        let asynch = (0..self.engine.num_pools())
            .any(|p| self.engine.pool_scheduler(p).is_some_and(|s| s.async_scheduling == Some(true)));
        if asynch {
            self.engine.set_record_pass_stages(dir.is_some());
        }
        Ok(())
    }

    /// Recorded hand-off flows: those that ended, in end order, then those still in flight.
    pub fn handoff_flows(&self) -> Vec<HandoffRec> {
        let mut v = self.handoff_flows.clone();
        if self.record_handoffs {
            v.extend(self.engine.handoff_flows_in_flight().iter().map(|h| self.handoff_rec(h)));
        }
        v
    }

    fn handoff_rec(&self, h: &HandoffFlow) -> HandoffRec {
        let (from, to) = (h.from as u32, h.to as u32);
        HandoffRec {
            request: h.request_id.clone(),
            src: self.worker_instance(WorkerId(from)),
            dst: self.worker_instance(WorkerId(to)),
            src_worker: from,
            dst_worker: to,
            bytes: h.bytes,
            via_nics: h.via_nics,
            start: h.start,
            end: h.end,
            outcome: h.outcome.map(|o| match o {
                HandoffEnd::Delivered => "delivered",
                HandoffEnd::Cancelled => "cancelled",
                HandoffEnd::SourceKilled => "source_killed",
                HandoffEnd::DestinationKilled => "destination_killed",
            }),
            deadline_t: h.deadline_t,
            deadline_met: h.deadline_met,
            slack_at_completion: h.slack_at_completion,
            slowdown: h.slowdown,
            legs: h.legs.clone(),
        }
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

    /// Driver flows (weight loads), in submission order.
    pub fn flows(&self) -> &[FlowRec] {
        &self.flows
    }

    /// Victims of the injected event-conditioned shock and their drawn refund ages.
    pub fn ec_victim_ages(&self) -> &[(InstanceId, f64)] {
        &self.ec_victim_ages
    }

    fn role_spec(&self, role: Role) -> Option<&RoleSpec> {
        self.p.roles.iter().find(|r| r.role == role)
    }

    /// IL patch 8: the next migration id (sequential per run).
    pub(crate) fn alloc_mig_id(&mut self) -> MigrationId {
        let id = MigrationId(self.next_mig);
        self.next_mig += 1;
        id
    }

    /// IL patch 8: migration counters.
    pub fn mig_stats(&self) -> &MigStats {
        &self.mig_stats
    }

    /// Record the ordering trace ([`Driver::trace`]) during `run` (golden tests; no effect on
    /// the simulation).
    pub fn set_trace(&mut self, on: bool) {
        self.p.trace = on;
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

    /// Cause of an action taken in a callback about `subject`: the subject instance and the pool
    /// event that noticed or killed it (`None` for a subject no event touched).
    pub(crate) fn cause_of(&self, subject: Option<InstanceId>) -> (Option<InstanceId>, Option<EventId>) {
        (subject, subject.and_then(|s| self.insts.get(&s).and_then(|i| i.cause_event_id)))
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
        // Ids and slots as `spotlab-refstats` sees them (one definition: build::warm_slots).
        let warm_slots = build::warm_slots(
            fleet,
            |r| self.role_spec(r).map(|s| s.instance_type.clone()),
            &self.p.location,
            h + 1.0,
        )?;
        for (f, ws) in fleet.iter().zip(warm_slots) {
            let spec = self.role_spec(f.role).unwrap().clone();
            let (pool, ns, slot) = (ws.pool, ws.key_ns, ws.slot);
            self.slots.take(&pool, ns, slot);
            let id = self.alloc_id();
            if id != ws.instance {
                return Err(format!("warm-start id {id} != {}", ws.instance));
            }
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
                purpose: spotlab_core::LaunchPurpose::Initial,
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
        self.rt_setup_fleet(by_role)
    }

    /// Physical attribution for existing IL reports, using the replica's first member.
    fn worker_instance(&self, worker: WorkerId) -> Option<InstanceId> {
        self.rt.worker_to_exec.get(&worker)?.members.first().map(|m| m.instance)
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

    /// The run loop's wake time: now while Phase 8 work is due (spec §3.1, review B4), else
    /// [`Self::next_external_excluding_starts`]. `run` inlines it to reuse the fence query.
    #[cfg(test)]
    fn next_external(&self) -> Option<Time> {
        if self.rt_starts_due() {
            return Some(self.now);
        }
        self.next_external_excluding_starts()
    }

    /// The earliest external event (environment, source, driver queue, buffer, timeouts,
    /// detections), leaving out the engine's own pending starts and due activations: the
    /// Phase 8 guard and the engine's external fence.
    fn next_external_excluding_starts(&self) -> Option<Time> {
        let mut t: Option<Time> = None;
        let mut m = |x: Option<Time>| {
            if let Some(x) = x {
                t = Some(t.map_or(x, |y| spotlab_core::min_time(x, y)));
            }
        };
        m(self.env.peek_time());
        m(self.source_peek());
        m(self.rt_next_external_excluding_starts());
        m(self.ext.keys().next().map(|k| k.0 .0));
        if self.gate_open() {
            // A PP entry pool submits at the start fence (Phase 8): due work there is a start.
            let due = self.buf.next_due();
            m(if self.pp_entry() { due.filter(|&d| d > self.now) } else { due });
        } else if self.p.pp_decode_fallback && self.buf.next_due().is_some_and(|d| d > self.now) {
            m(self.decode_fallback_pending().map(|(due, _, _, _)| due));
        }
        m(self.buf.next_timeout());
        t.map(|x| spotlab_core::max_time(x, self.now))
    }

    /// The entry pool is a PP role's: its pending requests submit in Phase 8.
    fn pp_entry(&self) -> bool {
        self.p.roles.iter().any(|role| role.il_pool == self.engine.entry_pool() && role.pp.is_some())
    }

    /// Buffered work a PP entry pool submits at the start fence now.
    pub(super) fn pp_entry_submit_due(&self) -> bool {
        self.pp_entry() && self.buf.next_due().is_some_and(|d| d <= self.now)
            && (self.gate_open() || self.decode_fallback_pending().is_some())
    }

    /// Find capacity for the oldest buffered request, without converting it
    /// or reading its realized output length.
    fn decode_fallback_pending(&self) -> Option<(Time, WorkerId, u32, usize)> {
        if !self.p.pp_decode_fallback || !self.pp_entry() {
            return None;
        }
        let (&(OrdF64(due), _), &i) = self.buf.pending.first_key_value()?;
        let (worker, max_len, slots) = self.engine.decode_fallback_capacity()?;
        (self.buf.reqs[i].input_tokens < max_len).then_some((due, worker, max_len, slots))
    }

    /// Whether a role's IL pool has a worker taking new work.
    fn pool_active(&self, pool: PoolId) -> bool {
        self.engine.pool_has_active(pool)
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
        let base = self.tail_end();
        // SPOTLAB: PP package 3. A cancelled request's batches still occupy compute and hops
        // (pp.md §3.3 A5): run their stage events to retirement first. Only stage-timed
        // (`P >= 2`) batches hold the run: at `P = 1` a batch is always in flight while work
        // remains, so the hold would run every open-loop run to the end of its trace.
        let pp_busy = self.engine.has_stage_batches_in_flight();
        match self.workload {
            Workload::Sessions(_) => t_next > base.max(p.t_end + p.t_sess_max) && !pp_busy,
            Workload::Open(_) => {
                t_next > base
                    && self.counted_unresolved == 0
                    && self.source_peek().is_none_or(|s| s >= p.t_end)
                    && !pp_busy
            }
        }
    }

    /// End of the refund-resolution tail: `t_end + refund horizon`, or `t_end` when no provider
    /// kill can occur in `[t_end, t_end + horizon)`: no pending (noticed) kill or detection and no
    /// environment event before `t_end + horizon` (e.g. processes `none`, `event_conditioned`
    /// once their shock has passed). Then no refund can resolve in the tail and the bills are
    /// identical without simulating it.
    fn tail_end(&self) -> Time {
        let p = &self.p;
        let full = p.t_end + self.refund_horizon();
        // A pending detection (arch §8.9) launches the replacement: the tail must reach it.
        let kill_pending = self.ext.values().any(|e| matches!(e, Ext::Kill(_))) || self.loss.has_pending();
        let env_in_tail = || self.env.peek_time().is_some_and(|t| t < full);
        let base = if self.skip_idle_tail && !kill_pending && !env_in_tail() {
            p.t_end
        } else {
            full
        };
        // A detection pending for a kill already applied (so at or before the horizon) is
        // processed even when it lands past the horizon (t_k + d > t_end + H); `max_tail` still
        // caps the run.
        base.max(self.loss_last_due())
    }

    /// Runs to the stop condition (arch §6.2: max(t_end + refund horizon, resolution of all
    /// counted work), capped at `t_end + max_tail`), or until no event can occur any more.
    pub fn run(mut self) -> Result<RunOutput, String> {
        // No event can occur any more (no arrival or release, environment event, timer, flow
        // or engine event): the state is frozen from `now` on (arch §6.2 "Drained run").
        let mut drained = false;
        // Livelock guard: external steps at one time without the clock advancing.
        let (mut last_tx, mut same_t) = (f64::NEG_INFINITY, 0u64);
        // Second guard: loop iterations of any kind (engine or external) at one time.
        let (mut last_any, mut same_any) = (f64::NEG_INFINITY, 0u64);
        loop {
            // One query per step: the wake time and the engine's external fence (no state
            // changes in between; `obs_tick` only writes the observer).
            let fence = self.next_external_excluding_starts();
            let t_ext = if self.rt_starts_due() { Some(self.now) } else { fence };
            // PP starts are released by the external phase after tie-time
            // completions, losses and notices have settled.
            let t_eng = self.engine.next_queued_event_time();
            let t_next = match (t_ext, t_eng) {
                (None, None) => {
                    drained = true;
                    break;
                }
                (Some(a), None) | (None, Some(a)) => a,
                (Some(a), Some(b)) => spotlab_core::min_time(a, b),
            };
            if self.should_stop(t_next) {
                break;
            }
            if t_next == last_any {
                same_any += 1;
                if same_any > 2_000_000 {
                    return Err(format!("driver: {same_any} steps at one time; {}", self.livelock_report(t_next)));
                }
            } else {
                (last_any, same_any) = (t_next, 0);
            }
            // Run outputs v1: sample the state on [now, t_next) and close series boundaries
            // ≤ t_next (read-only; observe.rs).
            self.obs_tick(t_next);
            let engine_first = match (t_eng, t_ext) {
                (Some(te), Some(tx)) => te <= tx,
                (Some(_), None) => true,
                _ => false,
            };
            if engine_first {
                self.engine.set_external_fence(fence);
                let o = self.engine.step()?;
                self.now = spotlab_core::max_time(self.now, o.time);
                self.dispatch_engine(o)?;
            } else {
                let tx = t_ext.expect("external time");
                if tx == last_tx {
                    same_t += 1;
                    if same_t > 100_000 {
                        return Err(self.livelock_report(tx));
                    }
                } else {
                    (last_tx, same_t) = (tx, 0);
                }
                self.external_step(tx)?;
            }
        }
        // A source fault is otherwise read only when the source is next pulled; a run whose
        // queues emptied right after the fault (e.g. the `fixed_concurrency` churn guard
        // stopping refills) must still fail.
        if let Workload::Sessions(s) = &self.workload {
            if let Some(e) = s.fault() {
                return Err(e);
            }
        }
        let sim_end = spotlab_core::max_time(self.now, self.tail_end());
        // A drained run's series stop subdividing at its last event (observe.rs `finish`).
        self.obs_finish(sim_end, drained.then_some(self.now));
        // SPOTLAB: PP package 3. Debug/gate trace of the stage-event engine.
        if let Some(path) = std::env::var_os(PP_TRACE_ENV) {
            if let Some(trace) = self.engine.take_pp_trace() {
                write_pp_trace(&trace, &self.handoff_flows(), std::path::Path::new(&path))?;
            }
        }
        if let Some(sink) = self.pass_sink.take() {
            self.pass_files = sink.close()?;
        }
        Ok(RunOutput {
            driver: self,
            sim_end,
        })
    }

    /// Advances the engine to `tx` and processes every external event at `tx`.
    pub(crate) fn external_step(&mut self, tx: Time) -> Result<(), String> {
        let t_eng = self.engine.next_queued_event_time();
        // §8.2: advance_to past a pending engine event is a bug.
        assert!(
            t_eng.is_none_or(|te| te > tx),
            "advance_to({tx}) past pending engine event at {t_eng:?}"
        );
        self.engine.advance_to(tx);
        self.now = tx;
        self.process_external(tx)?;
        // Phase 8: only once nothing else is due at tx.
        if self.engine.next_queued_event_time().is_none_or(|at| at > tx)
            && self.next_external_excluding_starts().is_none_or(|at| at > tx)
        {
            self.rt_start_fence()?;
        }
        Ok(())
    }

    /// What keeps the run loop at `t` (the livelock guard's error).
    fn livelock_report(&self, t: Time) -> String {
        format!(
            "driver livelock at t={t}: starts_due={} {} engine_pending_starts={} pp_entry_submit_due={} \
             env={:?} source={:?} buf_due={:?} gate_open={} buf_timeout={:?} \
             loss_due={:?} detected={} request_failures={} ext_head={:?} engine_next={:?}",
            self.rt_starts_due(),
            self.rt_debug_state(),
            self.engine.has_pending_starts(),
            self.pp_entry_submit_due(),
            self.env.peek_time(),
            self.source_peek(),
            self.buf.next_due(),
            self.gate_open(),
            self.buf.next_timeout(),
            self.loss_next_due(),
            self.settle.detected.len(),
            self.settle.request_failures.len(),
            self.ext.first_key_value().map(|(k, _)| (k.0 .0, k.1)),
            self.engine.next_queued_event_time(),
        )
    }

    /// `Engine::step` with the external fence set first (spec §2(b) stepping rule 1).
    fn engine_step(&mut self) -> Result<StepOutcome, String> {
        self.engine.set_external_fence(self.next_external_excluding_starts());
        self.engine.step()
    }

    // -----------------------------------------------------------------------------------------
    // engine outcomes

    fn dispatch_engine(&mut self, o: StepOutcome) -> Result<(), String> {
        let t = o.time;
        self.tr(|| format!("engine:{:?}@{t}", o.kind));
        let infos = self.absorb_outcome(o)?;
        self.dispatch_request_failed(infos)?;
        self.flush_mig_reports()
    }

    /// IL patch 8: dispatches every pending migration report to `on_migration`, in order (each
    /// callback's own refusals and kill reports join the queue; not re-entrant).
    fn flush_mig_reports(&mut self) -> Result<(), String> {
        if self.mig_dispatching {
            return Ok(());
        }
        self.mig_dispatching = true;
        let mut res = Ok(());
        while let Some(r) = self.mig_reports.pop_front() {
            // Spec §3.3 (review B5): an abort caused by a hidden loss (a dead source or
            // destination, or a request held by an undetected cause) waits for its detection.
            let causes = self.mig_hidden_causes(&r);
            let Some(r) = self.loss.hold_report(causes, loss::HeldReport::Migration(r)) else {
                continue;
            };
            let loss::HeldReport::Migration(r) = r else { unreachable!() };
            let subject = self.worker_instance(WorkerId(r.src.0));
            self.tr(|| format!("on_migration:{}:{:?}", r.id.0, r.kind));
            res = self.dispatch(subject, |p, c| p.on_migration(c, &r));
            if res.is_err() {
                break;
            }
        }
        self.mig_dispatching = false;
        res
    }

    /// The hidden causes behind an aborted migration's report: those of a dead deferred source
    /// or destination worker (or its instance), and those holding the request's failure. Empty
    /// for a non-abort or when nothing hidden is involved (`hold_report` keeps only hidden ones).
    fn mig_hidden_causes(&self, r: &MigrationReport) -> BTreeSet<loss::CauseId> {
        let mut out = BTreeSet::new();
        if !matches!(r.kind, MigrationKind::Aborted { .. }) || self.loss.hidden_causes.is_empty() {
            return out;
        }
        let view = view::ControllerView::new(&self.loss);
        for w in [r.src, r.dst] {
            if let Some(&c) = self.loss.hidden_workers.get(&WorkerId(w.0)) {
                out.insert(c);
            }
            if let Some(id) = self.worker_instance(WorkerId(w.0)) {
                out.extend(view.hidden_causes_for_instances([id]));
            }
        }
        if let Some(i) = self.buf.idx(&r.req.0) {
            out.extend(self.loss.holds_by_req.range((i, 0)..=(i, u32::MAX)).flat_map(|(_, s)| s.iter().copied()));
        }
        out
    }

    /// IL patch 8: records one engine migration event and queues its report.
    fn absorb_migration(&mut self, ev: inference_lab::simulation::MigrationEvent) -> Result<(), String> {
        let id = MigrationId(ev.mig_id);
        let rec = self
            .migs
            .get_mut(&id)
            .ok_or_else(|| format!("report of unknown migration {}", ev.mig_id))?;
        let i = rec.req;
        // Run outputs v1: actions rows repeat the `mig_begin` columns (write-only).
        let mig_row = |o: &Observer, t: f64, kind: &'static str| {
            let m = o.migs.get(&ev.mig_id);
            ActionRow {
                t,
                kind,
                instance: m.and_then(|m| m.src_inst),
                dst_instance: m.and_then(|m| m.dst_inst),
                worker: m.and_then(|m| m.dst_worker),
                req: Some(m.map_or_else(|| ev.req_id.clone(), |m| m.req.clone())),
                mig_id: Some(ev.mig_id),
                event_id: m.and_then(|m| m.event_id),
                ..Default::default()
            }
        };
        let kind = match ev.kind {
            MigrationEventKind::Frozen { t, bytes, delta_bytes } => {
                rec.frozen = true;
                rec.bytes = bytes;
                rec.last_commit = self.buf.reqs[i].last_commit_t;
                let q = t - rec.begin_t;
                self.buf.reqs[i].migration_queue_s.push(q);
                let row = ActionRow { bytes: Some(bytes), ..mig_row(&self.obs, t, "mig_frozen") };
                self.obs.actions.push(row);
                MigrationKind::Frozen { t, bytes, delta_bytes }
            }
            MigrationEventKind::Completed { t } => {
                let rec = self.migs.remove(&id).expect("present");
                let row = ActionRow { bytes: Some(rec.bytes), ..mig_row(&self.obs, t, "mig_delivered") };
                self.obs.actions.push(row);
                self.obs.migs.remove(&ev.mig_id);
                if self.buf.reqs[i].status == Status::InEngine {
                    self.buf.reqs[i].obs.set_worker(Some(self.obs.leader_of(ev.dst.0)));
                }
                self.mig_stats.succeeded += 1;
                self.mig_stats.bytes_migrated += rec.bytes;
                self.mig_stats.delivered.push((t, rec.bytes));
                let inst = self.worker_instance(ev.dst);
                let r = &mut self.buf.reqs[i];
                r.pause_from = rec.last_commit;
                r.migration_bytes.push(rec.bytes);
                if r.status == Status::InEngine {
                    r.instance = inst;
                }
                r.recovery.push(RecoveryMark {
                    t,
                    kind: "migrated",
                    instance: inst,
                });
                self.tr(|| format!("migrated:{}", ev.req_id));
                MigrationKind::Completed { t }
            }
            MigrationEventKind::Aborted { t, reason, moved } => {
                if moved > 0 {
                    self.mig_stats.aborted_moved.push((t, moved));
                }
                let rec = self.migs.remove(&id).expect("present");
                let reason = abort_reason(reason);
                let row = ActionRow {
                    bytes: Some(moved),
                    reason: Some(reason.as_str()),
                    ..mig_row(&self.obs, t, "mig_aborted")
                };
                self.obs.actions.push(row);
                self.obs.migs.remove(&ev.mig_id);
                *self.mig_stats.aborted.entry(reason.as_str()).or_default() += 1;
                if rec.frozen {
                    self.mig_stats.bytes_aborted += rec.bytes;
                    // Back on its source after its freeze: the pause counts.
                    if reason == AbortReason::DestKilled {
                        self.buf.reqs[i].pause_from = rec.last_commit;
                    }
                }
                MigrationKind::Aborted { t, reason }
            }
        };
        self.mig_reports.push_back(MigrationReport {
            id,
            req: RequestId(ev.req_id),
            src: WorkerRef(ev.src.0),
            dst: WorkerRef(ev.dst.0),
            kind,
        });
        Ok(())
    }

    /// Records an outcome's iteration progress, completions, failures (into the buffer) and
    /// membership change. Returns the failures for the policy.
    fn absorb_outcome(&mut self, o: StepOutcome) -> Result<Vec<FailedInfo>, String> {
        if let Some(it) = &o.iteration {
            let inst = self.worker_instance(it.worker_id);
            // Run outputs v1: prefill entries of entry-pool passes give the scheduling times
            // (write-only LReq.obs fields; `RequestId: Borrow<str>` makes the lookup free).
            let leader = it.worker_id.0;
            let entry = self.obs.entry_pool == Some(it.pool);
            let fallback = self.p.pp_decode_fallback && self.engine.decode_pool() == Some(it.pool);
            let pd = self.obs.pd;
            self.obs.on_pass(it);
            if self.pass_sink.is_some() {
                // WP7: passes.replica_id (outputs.v3) through the runtime readout.
                let replica = readout::RuntimeReadout::worker_execution(self.readout(), leader)
                    .map_or(u64::from(leader), |k| k.replica.0 as u64);
                self.pass_sink.as_mut().unwrap().record(it, replica)?;
            }
            for p in &it.progress {
                if p.num_output == 0 && !(p.was_prefill && (entry || fallback)) {
                    continue;
                }
                if let Some(i) = self.buf.idx(&p.request_id) {
                    let r = &mut self.buf.reqs[i];
                    if r.status == Status::InEngine {
                        let sched = p.was_prefill && (entry || (fallback && r.decode_fallback));
                        if p.num_output == 0 && !sched {
                            continue;
                        }
                        if p.num_output > 0 {
                            r.instance = inst;
                        }
                        r.obs.set_worker(Some(leader));
                        if sched && r.obs.on_sched(it.start_time, r.release_t, leader, pd) {
                            self.obs.on_admission(leader);
                        }
                    }
                }
            }
        }
        // Committed tokens first: a request's last commit precedes its completion.
        let (g, t_gap) = (self.p.stall_g_s, self.p.t_gap);
        for c in &o.committed {
            self.obs.on_commit(c.t_end, c.tokens);
            let i = self
                .buf
                .idx(&c.request_id)
                .ok_or_else(|| format!("commit of unknown request {}", c.request_id))?;
            if self.buf.reqs[i].status.is_final() {
                return Err(format!(
                    "commit of {} in final state {:?}",
                    c.request_id, self.buf.reqs[i].status
                ));
            }
            self.buf.commit(i, c.tokens, c.t_end, g, t_gap);
        }
        for c in o.completions {
            self.on_completion(c)?;
        }
        let infos = self.absorb_failures(o.failed)?;
        for id in &o.cancelled {
            let i = self
                .buf
                .idx(id)
                .ok_or_else(|| format!("cancellation of unknown request {id}"))?;
            let r = &mut self.buf.reqs[i];
            // Reported for immediate removals too; only the driver cancels, ending the request.
            if !matches!(r.status, Status::TimedOut | Status::Dropped) {
                return Err(format!("unexpected cancellation of {id} ({:?})", r.status));
            }
            r.cancel_pending = false;
        }
        for fid in &o.flow_completions {
            self.on_flow_done(fid)?;
        }
        for ev in o.migrations {
            self.absorb_migration(ev)?;
        }
        if self.record_handoffs {
            for h in &o.handoffs {
                let r = self.handoff_rec(h);
                self.handoff_flows.push(r);
            }
        }
        match o.worker_event {
            Some(WorkerEvent::Joined { .. }) => {
                self.flush_pending()?;
            }
            Some(WorkerEvent::Removed {
                worker,
                preemptions,
                killed,
                ..
            }) => {
                self.obs.on_removed(worker.0, self.now, preemptions);
                if self.rt.worker_to_exec.contains_key(&worker) {
                    self.rt_worker_removed(worker, killed);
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
        self.buf.set_gap_deadline(i, None);
        let instance = c.worker.and_then(|w| self.worker_instance(WorkerId(w)));
        let r = &mut self.buf.reqs[i];
        r.delivered = c.num_output_tokens;
        r.first_token_t = Some(c.first_token_time);
        r.completion_t = Some(c.completion_time);
        r.cached_per_attempt.push(c.num_cached_tokens);
        if c.worker.is_some() {
            r.instance = instance;
        }
        // Run outputs v1 (write-only).
        if let Some(w) = c.worker {
            r.obs.set_worker(Some(self.obs.leader_of(w)));
        }
        r.obs.on_completion(r.release_t, c.prefill_done_time, c.handoff_done_time,
                            c.decode_cached_tokens, c.num_preemptions);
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
            let inst = f.worker.and_then(|w| self.worker_instance(w));
            let role = f
                .worker
                .and_then(|w| self.rt.worker_to_exec.get(&w).map(|a| a.role))
                .or_else(|| self.p.roles.iter().find(|r| r.il_pool == f.pool).map(|r| r.role));
            let replica_role = role;
            if replica_role.is_some() && !self.loss_accept_failure(i, f.request.submission_attempt) {
                continue;
            }
            let r = &mut self.buf.reqs[i];
            r.delivered = f.request.num_output_tokens;
            r.first_token_t = f.request.first_token_time;
            r.cached_per_attempt
                .push(f.request.lookup.as_ref().map_or(0, |l| l.hbm_tokens + l.tier_tokens));
            match r.status {
                Status::InEngine => {}
                s => return Err(format!("failure of {id} in state {s:?}")),
            }
            let reason = match f.reason {
                FailureReason::WorkerKilled => FailKind::WorkerKilled,
                FailureReason::NoWorker => FailKind::NoWorker,
                FailureReason::Evicted => FailKind::Evicted,
            };
            r.status = Status::HeldFailed;
            r.payload = Payload::Il(f.request);
            r.instance = inst;
            // Run outputs v1 (write-only): the replica it was on or bound for.
            if let Some(w) = f.worker {
                r.obs.set_worker(Some(self.obs.leader_of(w.0)));
            }
            self.obs.maybe_held.insert(i);
            self.tr(|| format!("failed:{id}"));
            let lost = loss::LostAttempt {
                req_idx: i,
                id: RequestId(id.clone()),
                attempt: self.buf.reqs[i].attempts,
                worker: f.worker,
                reason,
                failed_at: f.time,
            };
            // A kill's failures belong to its loss; a request-only failure is reported now.
            let Some(lost) = self.loss_file_failure(lost) else { continue };
            if let Some(role) = replica_role {
                let key = f.worker.and_then(|w| self.rt.worker_to_exec.get(&w)).map(|a| a.key);
                self.settle.request_failures.push((role, key, lost));
                continue;
            }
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
        self.buf.set_gap_deadline(i, None);
        self.buf.clear_abandon(i);
        let now = self.now;
        let r = &mut self.buf.reqs[i];
        r.status = s;
        r.payload = Payload::None;
        r.final_t = Some(now);
    }

    /// Ends request `i` with a final `s` (timed out, dropped) wherever it is: inside IL it is
    /// cancelled (patch 10), releasing its KV — at once, or at its worker's next pass boundary
    /// (`cancel_pending` until `StepOutcome.cancelled` reports it).
    fn end_request(&mut self, i: usize, s: Status) -> Result<(), String> {
        // SPOTLAB: PP recovery (b). A context owned by a re-shard transaction is not in IL.
        if self.buf.reqs[i].status == Status::InEngine && self.rt_txn_drop_context(i) {
            self.set_final(i, s);
            let r = &mut self.buf.reqs[i];
            r.delivered = r.delivered.max(r.committed);
            return Ok(());
        }
        if self.buf.reqs[i].status == Status::InEngine {
            let id = self.buf.reqs[i].id.0.clone();
            // Run outputs v1 (read-only lookup, write-only field): where it was held.
            if let Some(w) = self.engine.request_worker(&id) {
                self.buf.reqs[i].obs.set_worker(Some(self.obs.leader_of(w.0)));
            }
            if let CancelOutcome::Deferred(_) = self.engine.cancel_request(&id)? {
                self.buf.reqs[i].cancel_pending = true;
            }
            self.tr(|| format!("cancel:{id}"));
        }
        self.set_final(i, s);
        let r = &mut self.buf.reqs[i];
        // Output the client already received counts as delivered.
        r.delivered = r.delivered.max(r.committed);
        Ok(())
    }

    /// A request timed out at `t` (T_abandon or T_gap): cancelled wherever it is; under closed
    /// loop its session is abandoned (by the source) and the session's other unfinished turns
    /// are cancelled and dropped.
    fn time_out(&mut self, i: usize, t: Time) -> Result<(), String> {
        self.end_request(i, Status::TimedOut)?;
        self.buf.reqs[i].timed_out_t = Some(t);
        self.notify(i, Outcome::TimedOut { t });
        let id = self.buf.reqs[i].id.clone();
        self.tr(|| format!("timed_out:{id}"));
        if matches!(self.workload, Workload::Sessions(_)) {
            let unit = self.buf.reqs[i].unit.clone();
            let siblings = self.buf.by_unit.get(&unit).cloned().unwrap_or_default();
            for k in siblings {
                if k == i || self.buf.reqs[k].status.is_final() {
                    continue;
                }
                self.end_request(k, Status::Dropped)?;
                self.notify(
                    k,
                    Outcome::Failed {
                        t,
                        reason: FailKind::SessionDeadline,
                    },
                );
                let sid = self.buf.reqs[k].id.clone();
                self.tr(|| format!("abandoned:{sid}"));
            }
        }
        Ok(())
    }

    fn notify(&mut self, i: usize, o: Outcome) {
        if let Workload::Sessions(s) = &mut self.workload {
            s.notify(&self.buf.reqs[i].id, &o);
        }
    }

    // -----------------------------------------------------------------------------------------
    // kills

    /// Steps the engine through `n` push_first kill reports at the current time.
    fn drain_kill_reports(&mut self, n: usize) -> Result<Vec<FailedInfo>, String> {
        let mut out = Vec::new();
        for _ in 0..n {
            let o = self.engine_step()?;
            // A deferred kill (arch §8.9) reports its failures without a removal.
            if !matches!(o.kind, StepKind::WorkerRemoved | StepKind::Report)
                || o.time.total_cmp(&self.now) != Ordering::Equal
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

    /// Ends an instance (provider kill or user terminate): invalidates what it serves, records
    /// the end, frees its slot. The loss settles into a cause at the next settlement.
    fn end_instance(&mut self, id: InstanceId, kind: EndKind) -> Result<(), String> {
        self.end_instance_as(id, kind, false)
    }

    /// [`Self::end_instance`]; with `defer`, its serving workers die in place until their
    /// detection (arch §8.9).
    fn end_instance_as(&mut self, id: InstanceId, kind: EndKind, defer: bool) -> Result<(), String> {
        let loss_kind = match kind {
            EndKind::ProviderKill => PhysicalLossKind::ProviderKill,
            EndKind::UserTerminate => PhysicalLossKind::UserTerminate,
        };
        self.rt_note_victim(id, loss_kind, defer);
        self.rt_end_instance(id, kind, defer)?;
        let now = self.now;
        let (pool, ns, slot, age, cause) = {
            let i = self.insts.get_mut(&id).unwrap();
            i.end_at(now, kind);
            let age = i.phys.timeline.age_at_end();
            (i.pool().clone(), i.key_ns(), i.phys.slot.slot, age, i.cause_event_id)
        };
        // Spec §3.3 / §7 choice 3: a deferred kill keeps its CRN slot until its cause is
        // detected (the settlement frees it now if the cause turns out immediate), so a repair
        // during `[t_k, t_d)` neither collides with it nor recycles its key.
        if !defer {
            self.slots.free(&pool, ns, slot);
        }
        let (k, ev) = match kind {
            EndKind::ProviderKill => ("kill", cause),
            EndKind::UserTerminate => ("terminate", None),
        };
        self.event(k, Some(id), ev, json!({ "age_s": age }));
        self.tr(|| format!("{k}:{}", id.0));
        Ok(())
    }

    // -----------------------------------------------------------------------------------------
    // external events (§8.2)

    pub(crate) fn process_external(&mut self, t: Time) -> Result<(), String> {
        self.rt.collecting = true;
        // Phase 1 (spec §3.1): detections due at t, in (detect_at, cause) order, before
        // deadline kills: dead deferred workers leave the router.
        self.rt_detect_due(t)?;
        // Phase 2a: deadline kills at t (scheduled by notices), sorted by instance id.
        while let Some((k, _)) = self.ext.first_key_value() {
            if k.0 .0 > t || k.1 != C_KILL {
                break;
            }
            let (_, e) = self.ext.pop_first().unwrap();
            let Ext::Kill(id) = e else { unreachable!() };
            if self.insts[&id].alive() {
                self.end_instance(id, EndKind::ProviderKill)?;
            }
        }
        // Phase 2b: pool events at t in event_id order, two phases each.
        let mut evs = Vec::new();
        while self.env.peek_time().is_some_and(|x| x <= t) {
            evs.push(self.env.next().expect("peeked event"));
        }
        evs.sort_by_key(|e| e.id);
        let mut noticed: Vec<InstanceId> = Vec::new();
        for ev in evs {
            self.pool_event(ev, t, &mut noticed)?;
        }
        self.rt_settle_losses();
        self.rt.collecting = false;
        // Phase 3: notice drains and re-routes.
        noticed.sort();
        let guard = self.p.pp_prefill_notice_guard_s.filter(|_| {
            !self.p.pp_prefill_notice_guard_only_if_all_at_risk
                || !noticed.iter().any(|id| {
                    let i = &self.insts[id];
                    i.role == Role::Prefill && i.alive()
                })
                || !self.has_unaffected_prefill()
        });
        for &id in &noticed {
            let i = &self.insts[&id];
            if !i.alive() {
                continue;
            }
            if let (Role::Prefill, Some(guard)) = (i.role, guard) {
                self.rt_schedule_prefill_notice_drain(id, guard)?;
            } else {
                self.rt_drain_instance(id)?;
                self.reroute(id, None)?;
            }
        }
        if self.p.pp_prefill_notice_guard_s.is_some() {
            self.process_notice_drains(t)?;
        }
        // Phase 4: ready / join stages (+ on_ready).
        self.process_stages(t)?;
        // Phase 5a: detected losses (on_kill, on_failed, on_pp_failure), then on_notice.
        self.loss_dispatch()?;
        for id in noticed {
            let i = &self.insts[&id];
            if !i.alive() {
                continue;
            }
            let deadline = i.noticed.expect("noticed").1;
            self.dispatch_notice(id, deadline)?;
        }
        self.rt_finish_drains()?;
        self.loss_dispatch()?;
        // Step 6: timers.
        loop {
            let k = self.ext.first_key_value().map(|(k, _)| *k).filter(|k| k.0 .0 <= t && k.1 == C_TIMER);
            let Some(k) = k else { break };
            let e = self.ext.remove(&k).unwrap();
            let Ext::Timer { tag, subject } = e else { unreachable!() };
            self.tr(|| format!("timer:{tag}"));
            self.dispatch(subject, |p, c| p.on_timer(c, tag))?;
        }
        // Step 7: timeouts, then lazy arrivals / releases / resubmissions.
        self.check_timeouts(t)?;
        self.pull_sources(t)?;
        self.flush_pending()?;
        self.flush_mig_reports()
    }

    fn pool_event(
        &mut self,
        ev: PoolEvent,
        t: Time,
        noticed: &mut Vec<InstanceId>,
    ) -> Result<(), String> {
        self.consumed_pool_events += 1;
        let window = self.avail.on_event(&ev);
        // availability.md §5 `summary.event_stream`: before any victim or used-pools logic.
        if t < self.p.t_end {
            if let Some((h, n)) = self.digest.as_mut() {
                h.update(event_stream_line(&ev, t));
                *n += 1;
            }
        }
        let w = match window {
            WindowOutcome::Opened { .. } => W_OPENED,
            WindowOutcome::Suppressed { .. } => W_SUPPRESSED,
            WindowOutcome::NotTriggered => W_NOT_TRIGGERED,
            WindowOutcome::NotApplicable => W_NOT_APPLICABLE,
        };
        self.window_outcomes.entry(ev.pool.clone()).or_default().push((t, w));
        self.pool_event_times
            .entry(ev.pool.clone())
            .or_default()
            .push(t);
        self.tr(|| format!("pool_event:{}", ev.id.0));
        let mut details =
            json!({ "pool": ev.pool.to_string(), "severity": ev.severity, "unavailable_s": ev.unavailable_s });
        if self.p.avail_out.details {
            details["window"] = serde_json::to_value(&window).expect("window json");
        }
        self.event("pool_event", None, Some(ev.id), details);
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
            self.draw_ec_age(v, ev.id);
            // IL patch 8: requests on it at its notice (recovery_path `in_place` unless moved).
            let on: BTreeSet<u32> = self.inst_workers(v).iter().map(|w| w.0).collect();
            for r in self.buf.reqs.iter_mut() {
                let on_victim = r.instance == Some(v) || r.obs.worker().is_some_and(|w| on.contains(&w));
                if r.status == Status::InEngine && on_victim {
                    r.recovery.push(RecoveryMark { t, kind: "noticed", instance: Some(v) });
                }
            }
            self.event(
                "notice",
                Some(v),
                Some(ev.id),
                json!({ "lead_s": lead, "deadline_s": deadline }),
            );
            self.tr(|| format!("notice:{}", v.0));
            if lead > 0.0 {
                self.rt_on_member_notice(v, deadline)?;
                self.ext_push(deadline, C_KILL, v.0, Ext::Kill(v));
                noticed.push(v);
            } else {
                zero.push(v);
            }
        }
        // (2b) zero-lead kills, with their reports stepped now.
        for v in zero {
            // With a detection delay (arch §8.9): the instance ends now, its workers die in
            // place, and on_kill waits for the detection.
            let defer = self.defers_kill(v);
            self.end_instance_as(v, EndKind::ProviderKill, defer)?;
        }
        Ok(())
    }

    /// Capacity visible to the controller after the whole group of notices is registered.
    fn has_unaffected_prefill(&mut self) -> bool {
        let ctx = DriverCtx::new(self, None);
        ctx.role_replicas(Role::Prefill).iter().any(|replica| {
            replica.state == ReplicaState::Serving
                && replica.draining_since.is_none()
                && !replica.workers.is_empty()
                && !replica.slots.is_empty()
                && replica.slots.iter().all(|slot| {
                    let SlotOccupancy::Attached(member) = slot else { return false };
                    // The masked replica view owns liveness. A surviving member's actual
                    // worker can already be stopped by a loss the controller has not detected.
                    ctx.instance(member.instance).is_some_and(|instance| instance.notice_deadline.is_none())
                })
        })
    }

    fn process_notice_drains(&mut self, t: Time) -> Result<(), String> {
        while let Some(key) = self.ext.keys().take_while(|k| k.0 .0 <= t)
            .find(|k| k.1 == C_NOTICE_DRAIN).copied()
        {
            let Ext::NoticeDrain { execution, instance } = self.ext.remove(&key).unwrap() else {
                unreachable!()
            };
            self.rt_run_prefill_notice_drain(execution, instance)?;
        }
        Ok(())
    }

    /// Step 3: unstarted requests of a noticed instance go back through the buffer. A
    /// delayed notice drain can target a single execution's worker.
    fn reroute(&mut self, id: InstanceId, only: Option<WorkerId>) -> Result<(), String> {
        let i = &self.insts[&id];
        if !i.alive() {
            return Ok(());
        }
        let pool = i.pool_id;
        let workers = self.inst_workers(id);
        let now = self.now;
        for w in workers {
            if only.is_some_and(|target| target != w) || self.engine.worker_state(w).is_none() {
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
                r.obs.set_worker(None);
                r.recovery.push(RecoveryMark {
                    t: now,
                    kind: "reroute",
                    instance: Some(id),
                });
                let rid = r.id.clone();
                let ev = self.insts[&id].cause_event_id;
                self.obs.actions.push(ActionRow {
                    t: now,
                    kind: "reroute",
                    instance: Some(id),
                    worker: Some(w.0),
                    req: Some(rid.0.clone()),
                    event_id: ev,
                    reason: Some("notice"),
                    ..Default::default()
                });
                self.buf.schedule(i, now);
                self.tr(|| format!("reroute:{rid}"));
            }
        }
        Ok(())
    }

    /// Records a policy note's effect on `summary.fleet_mix` (counts, rebalance ownership).
    fn absorb_note(&mut self, n: &PolicyNote) {
        let PolicyNote::Rebalance { od, spot, transition, .. } = n else { return };
        let now = self.now;
        let role = self.insts.get(od).or_else(|| spot.and_then(|r| self.insts.get(&r))).map(|i| i.role);
        if let (Some(role), Some(c)) = (role, rebalance_counter(*transition)) {
            *self.rebalance_counts.entry(role).or_default().entry(c).or_default() += 1;
        }
        let Some(r) = *spot else { return };
        match transition {
            RebalanceTransition::PrespinStarted => self.owned.entry(r).or_default().push((now, None)),
            RebalanceTransition::Committed
            | RebalanceTransition::CommittedOdTerminated
            | RebalanceTransition::Abandoned
            | RebalanceTransition::AdoptedAsRecovery => {
                if let Some(last) = self.owned.get_mut(&r).and_then(|v| v.last_mut()) {
                    if last.1.is_none() {
                        last.1 = Some(now);
                    }
                }
            }
            _ => {}
        }
    }

    /// Step 4: lifecycle stages due at or before t, then `on_ready` for instances that became
    /// ready (sorted by instance id).
    fn process_stages(&mut self, t: Time) -> Result<(), String> {
        // NIC capacity changes (burst ends).
        loop {
            let key = self
                .ext
                .keys()
                .find(|k| k.1 == C_NIC)
                .copied()
                .filter(|k| k.0 .0 <= t);
            let Some(key) = key else { break };
            let Ext::NicCap { edges, bytes_per_s } = self.ext.remove(&key).unwrap() else {
                unreachable!()
            };
            if !self.insts[&InstanceId(key.2)].alive() {
                continue;
            }
            for e in edges {
                self.engine.set_edge_capacity(e, bytes_per_s)?;
            }
            self.tr(|| format!("nic_cap:{}", key.2));
        }
        let mut ready = Vec::new();
        loop {
            let key = self
                .ext
                .keys()
                .find(|k| k.1 == C_STAGE)
                .copied()
                .filter(|k| k.0 .0 <= t);
            let Some(key) = key else { break };
            let Ext::Stage { inst, stage, gen, members } = self.ext.remove(&key).unwrap() else {
                unreachable!()
            };
            let i = &self.insts[&inst];
            if !i.alive() || i.gen != gen {
                continue;
            }
            ready.extend(self.rt_stage_done(inst, stage, &members)?);
        }
        ready.sort();
        for id in ready {
            if self.insts[&id].alive() {
                self.dispatch_standby_ready(id)?;
            }
        }
        Ok(())
    }

    fn schedule_stage(&mut self, id: InstanceId, stage: Stage, at: Time, members: Vec<MemberKey>) {
        let gen = self.insts[&id].gen;
        self.ext_push(at, C_STAGE, id.0, Ext::Stage { inst: id, stage, gen, members });
    }

    fn start_running(&mut self, id: InstanceId, t: Time) -> Result<(), String> {
        {
            let i = self.insts.get_mut(&id).unwrap();
            i.running_s = Some(t);
            i.phys.timeline.running_at = Some(t);
            i.set_state(t, LifecycleState::Booting);
        }
        let node = self.engine.reserve_node(self.insts[&id].pool_id)?;
        self.insts.get_mut(&id).unwrap().node = Some(node);
        let role = self.insts[&id].role;
        if let Some(b) = self.role_spec(role).unwrap().nic_burst.clone() {
            let edges = self.nic_total_edges(id)?;
            for &e in &edges {
                self.engine.set_edge_capacity(e, b.burst_bytes_per_s)?;
            }
            self.ext_push(
                t + b.burst_s,
                C_NIC,
                id.0,
                Ext::NicCap {
                    edges,
                    bytes_per_s: b.baseline_bytes_per_s,
                },
            );
        }
        let boot = self.p.lifecycle.boot_s;
        self.schedule_stage(id, Stage::BootDone, t + boot, Vec::new());
        Ok(())
    }

    /// The total-capacity edges (tx, rx) of the NIC of `id`'s node.
    fn nic_total_edges(&self, id: InstanceId) -> Result<Vec<usize>, String> {
        let node = self.insts[&id].node.ok_or_else(|| format!("instance {id} has no node"))?;
        let g = self.engine.memory().lock().unwrap();
        let nic = g
            .nic(node)
            .ok_or_else(|| format!("instance {id}: node {node} has no NIC ([memory.nic])"))?;
        Ok(vec![nic.tx.total, nic.rx.total])
    }

    fn execute_load_plan(&mut self, id: InstanceId, t: Time, plan: LoadPlan) -> Result<(), String> {
        let LoadPlan { stages, readiness } = plan;
        if !readiness.keep_state {
            self.insts.get_mut(&id).unwrap().set_state(t, LifecycleState::LoadingWeights);
        }
        let members = readiness.members.clone();
        let immediate = readiness.required_stages.is_empty().then(|| t + readiness.deser_s);
        let li = {
            let loads = &mut self.insts.get_mut(&id).unwrap().loads;
            loads.push(ActiveLoad { readiness, pending: vec![None; stages.len()] });
            loads.len() - 1
        };
        for (stage_index, stage) in stages.into_iter().enumerate() {
            let k = self.flows.len();
            let (class, fid) = match stage.kind {
                LoadKind::Weights => ("wl", format!("wl:{}:{k}", id.0)),
                LoadKind::ReshardWeights => ("wl", format!("wl:ss:{}:{k}", id.0)),
                LoadKind::ReshardKv => ("rec", format!("rec:ss:{}:{k}", id.0)),
            };
            let src = match &stage.src {
                IlEndpoint::External(name) => format!("external:{name}"),
                IlEndpoint::Gpu(w) => format!("worker:{w}"),
                IlEndpoint::Node(node) => format!("node:{node}"),
                IlEndpoint::Network => "network".into(),
            };
            let worker = match stage.dst {
                IlEndpoint::Gpu(w) => Some(w as u32),
                _ => None,
            };
            // A re-shard's node-to-node leg takes the PP fabric path (protocol sub-cap and core
            // edge); everything else the generic route.
            let submitted = match (stage.kind, &stage.src, &stage.dst) {
                (LoadKind::ReshardWeights | LoadKind::ReshardKv, IlEndpoint::Node(a), IlEndpoint::Node(b)) => {
                    let proto = self.reshard_flow_protocol(id);
                    self.engine.submit_pp_fabric_flow(&fid, *a, *b, stage.bytes, proto.as_deref(), stage.cap_bytes_per_s)
                }
                _ => self.engine.submit_flow(&fid, stage.src, stage.dst, stage.bytes, stage.cap_bytes_per_s),
            };
            if let Err(err) = submitted {
                self.cancel_load(id)?;
                return Err(err);
            }
            self.tr(|| format!("flow_start:{fid}"));
            self.flow_index.insert(fid.clone(), k);
            self.flows.push(FlowRec {
                id: fid,
                class,
                instance: id,
                src,
                dst: format!("instance:{}", id.0),
                worker,
                bytes: stage.bytes,
                start: t,
                end: None,
                cancelled: false,
                deadline_t: None,
                stat: None,
                moved: None,
            });
            self.insts.get_mut(&id).unwrap().loads[li].pending[stage_index] = Some(k);
        }
        if let Some(at) = immediate {
            self.schedule_stage(id, Stage::LoadDone, at, members);
        }
        Ok(())
    }

    /// A driver flow completed now: a weight load moves on to deserialization (then init).
    fn on_flow_done(&mut self, fid: &str) -> Result<(), String> {
        let k = *self
            .flow_index
            .get(fid)
            .ok_or_else(|| format!("completion of unknown flow {fid}"))?;
        if self.flows[k].end.is_some() {
            // Cancelled in the instant it completed.
            return Ok(());
        }
        self.flows[k].end = Some(self.now);
        // SPOTLAB: patch 7. IL's completion record: class, deadline, slack, slowdown.
        let stat = self.engine.take_flow_stat(fid);
        if let Some(s) = &stat {
            self.flows[k].deadline_t = s.deadline_t;
        }
        self.flows[k].stat = stat;
        let id = self.flows[k].instance;
        self.tr(|| format!("flow_done:{fid}"));
        self.rt_txn_leg_done(fid);
        self.rt_flow_done(fid);
        let i = self.insts.get_mut(&id).unwrap();
        let Some((load, stage)) = i
            .loads
            .iter_mut()
            .find_map(|l| l.pending.iter().position(|&flow| flow == Some(k)).map(|s| (l, s)))
        else {
            return Ok(());
        };
        load.pending[stage] = None;
        let readiness = &load.readiness;
        if readiness.required_stages.contains(&stage)
            && readiness.required_stages.iter().all(|&s| load.pending[s].is_none())
        {
            let t = self.now + readiness.deser_s;
            let members = readiness.members.clone();
            self.rt_finish_source_read(&members);
            self.schedule_stage(id, Stage::LoadDone, t, members);
        }
        Ok(())
    }

    /// Cancels `id`'s weight-load flows still in flight (notice or kill during loading).
    fn cancel_load(&mut self, id: InstanceId) -> Result<(), String> {
        self.cancel_loads_where(id, |_| true);
        Ok(())
    }

    /// Cancels the weight loads of `id` whose plan `f` selects (by its members), with their
    /// flows still in flight.
    fn cancel_loads_where(&mut self, id: InstanceId, f: impl Fn(&[MemberKey]) -> bool) {
        let loads = std::mem::take(&mut self.insts.get_mut(&id).unwrap().loads);
        let (gone, kept): (Vec<_>, Vec<_>) = loads.into_iter().partition(|l| f(&l.readiness.members));
        self.insts.get_mut(&id).unwrap().loads = kept;
        for k in gone.into_iter().flat_map(|l| l.pending).flatten() {
            if self.flows[k].end.is_none() {
                let fid = self.flows[k].id.clone();
                // An error means it finished in the graph and awaits its report: all bytes moved.
                let rem = self.engine.cancel_flow_remaining(&fid).unwrap_or(0.0);
                let bytes = self.flows[k].bytes;
                self.flows[k].moved = Some(bytes - (rem.round() as u64).min(bytes));
                self.flows[k].end = Some(self.now);
                self.flows[k].cancelled = true;
                self.tr(|| format!("flow_cancel:{fid}"));
            }
        }
    }

    /// Event-conditioned runs: a victim of the injected shock gets a refund age drawn from the
    /// stationary age-at-kill sample (`ec_age` family; victim index v in notice order).
    fn draw_ec_age(&mut self, v: InstanceId, ev: EventId) {
        let Some(ec) = &self.p.ec_ages else { return };
        if ec.event_id != ev {
            return;
        }
        let idx = self.ec_victim_ages.len() as u32;
        if let Some(age) =
            spotlab_core::env::ec_age(self.p.rep_seed, ec.k, ec.j, idx, &ec.sorted_ages)
        {
            self.insts.get_mut(&v).unwrap().phys.timeline.refund_age_at_kill = Some(age);
            self.ec_victim_ages.push((v, age));
        }
    }

    /// Step 7a: T_abandon (from original arrival to first token; not reset by resubmission)
    /// and T_gap (after the first token, no commit for longer than T_gap), in deadline order.
    fn check_timeouts(&mut self, t: Time) -> Result<(), String> {
        loop {
            let a = self.buf.abandon.first_key_value().map(|(k, _)| *k);
            let g = self.buf.gap.first_key_value().map(|(k, _)| *k);
            let (key, from_gap) = match (a, g) {
                (Some(a), Some(g)) if g < a => (g, true),
                (Some(a), _) => (a, false),
                (None, Some(g)) => (g, true),
                (None, None) => break,
            };
            let (OrdF64(dl), i) = key;
            if dl > t {
                break;
            }
            if from_gap {
                self.buf.gap.remove(&key);
                self.buf.reqs[i].gap_deadline = None;
            } else {
                self.buf.abandon.remove(&key);
                self.buf.reqs[i].abandon_deadline = None;
                if self.buf.has_first_token(i, dl) {
                    continue;
                }
            }
            if self.buf.reqs[i].status.is_final() {
                continue;
            }
            self.time_out(i, dl)?;
        }
        Ok(())
    }

    /// Step 7b: releases due at or before t enter the buffer (pending at their release time).
    fn pull_sources(&mut self, t: Time) -> Result<(), String> {
        if let Workload::Sessions(s) = &self.workload {
            if let Some(e) = s.fault() {
                return Err(e);
            }
        }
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
        if self.pp_entry() {
            return Ok(());
        }
        self.submit_pending()
    }

    fn submit_pending(&mut self) -> Result<(), String> {
        if !self.gate_open() {
            return Ok(());
        }
        while let Some((&(OrdF64(due), seq), &i)) = self.buf.pending.first_key_value() {
            if due > self.now {
                break;
            }
            self.buf.pending.remove(&(OrdF64(due), seq));
            let req = self.prepare_submission(i, None)?;
            self.engine.submit(req);
        }
        Ok(())
    }

    /// Runs at the PP start fence, after losses and activations have settled.
    fn submit_decode_fallback(&mut self) -> Result<(), String> {
        const MAX_BURST: usize = 8;
        let Some((due, worker, max_len, slots)) = self.decode_fallback_pending() else {
            return Ok(());
        };
        if due > self.now {
            return Ok(());
        }
        let mut requests = Vec::new();
        while requests.len() < slots.min(MAX_BURST) {
            let Some((&key, &i)) = self.buf.pending.first_key_value() else {
                break;
            };
            if key.0.0 > self.now || self.buf.reqs[i].input_tokens >= max_len {
                break;
            }
            self.buf.pending.remove(&key);
            requests.push(self.prepare_submission(i, Some(worker))?);
        }
        self.engine.submit_decode_fallback(worker, requests)
    }

    fn prepare_submission(&mut self, i: usize, fallback: Option<WorkerId>) -> Result<Request, String> {
        let b_kv = self.engine_block_size();
        let instance = fallback.and_then(|worker| self.worker_instance(worker));
        let r = &mut self.buf.reqs[i];
        debug_assert_eq!(r.status, Status::Pending);
        let mut req = match std::mem::replace(&mut r.payload, Payload::None) {
            Payload::Release(rel) => crate::workload::blocks::to_il_request(&rel, b_kv, rel.output_tokens)?,
            Payload::Il(q) => q,
            Payload::None => return Err(format!("{} pending without payload", r.id)),
        };
        r.status = Status::InEngine;
        r.decode_fallback = fallback.is_some();
        r.attempts += 1;
        req.submission_attempt = r.attempts;
        r.obs.on_submit(self.now);
        let id = r.id.clone();
        if r.attempts > 1 {
            r.recovery.push(RecoveryMark {
                t: self.now,
                kind: "resubmit",
                instance: None,
            });
            self.obs.actions.push(ActionRow {
                t: self.now,
                kind: "resubmit",
                req: Some(id.0.clone()),
                ..Default::default()
            });
        }
        if let Some(worker) = fallback {
            self.obs.actions.push(ActionRow {
                t: self.now,
                kind: "decode_fallback",
                instance,
                worker: Some(worker.0),
                req: Some(id.0.clone()),
                n: Some(u64::from(r.attempts)),
                ..Default::default()
            });
        }
        self.tr(|| format!("submit:{id}"));
        Ok(req)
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
        let pname = policy.name();
        // arch §5: only an `oracle_*` policy may read target lengths (review M2).
        let oracle = pname.starts_with("oracle_");
        let (actions, errors) = {
            let mut ctx = DriverCtx::new(self, subject).with_oracle(oracle);
            f(policy.as_mut(), &mut ctx);
            ctx.finish()
        };
        self.policy = Some(policy);
        if let Some(e) = errors.into_iter().next() {
            return Err(format!("policy error: {e}"));
        }
        #[cfg(test)]
        if pname == "overprovision_fallback" {
            for action in &actions {
                if let Action::Timer(t, tag) = action {
                    assert!(*t > self.now, "OPF armed timer {tag} at {t}, now is {}", self.now);
                }
            }
        }
        // Run outputs v1 (write-only): one `policy_action` row per action applied.
        let ev = self.cause_of(subject).1;
        for a in &actions {
            let (action, n) = match a {
                Action::Terminate(_) => ("terminate", None),
                Action::Launch(_) => ("launch", None),
                Action::Resubmit(v, _) => ("resubmit", Some(v.len() as u64)),
                Action::Drop(v) => ("drop", Some(v.len() as u64)),
                Action::Timer(..) => ("timer", None),
                Action::Migrate { .. } => ("migrate", None),
                Action::CancelMigration(_) => ("cancel_migration", None),
                Action::Evict(_) => ("evict", None),
                Action::Reconfigure(..) => ("reconfigure", None),
                Action::DrainReplica(_) => ("drain_replica", None),
                Action::KillReplica(_) => ("kill_workers", None),
                Action::RetireReplica(_) => ("retire_replica", None),
                // availability.md §3.5.3: notes are not `policy_action` rows.
                Action::Note(_) => continue,
            };
            self.obs.actions.push(ActionRow {
                t: self.now,
                kind: "policy_action",
                instance: subject,
                event_id: ev,
                n,
                policy: Some(pname),
                action: Some(action),
                ..Default::default()
            });
        }
        self.apply(actions, subject)?;
        if !self.rt.collecting {
            // Spec §3.1 Phase 5: a kill or terminate settles now and, unless hidden, reaches
            // the policy at once.
            self.rt_settle_losses();
            self.rt_detect_due(self.now)?;
            self.dispatch_detected()?;
            self.dispatch_actions()?;
        }
        // IL patch 8: refusals (and kill reports' migration aborts) at the same t.
        self.flush_mig_reports()
    }

    /// IL patch 8: applies a policy's `migrate`; a refusal is queued for `on_migration`.
    fn apply_migrate(&mut self, id: MigrationId, req: RequestId, dst: WorkerRef) -> Result<(), String> {
        let now = self.now;
        self.mig_stats.attempted += 1;
        let i = self.buf.idx(&req.0);
        let in_engine = i.is_some_and(|i| self.buf.reqs[i].status == Status::InEngine);
        let src = self
            .engine
            .request_worker(&req.0)
            .map_or(WorkerRef(u32::MAX), |w| WorkerRef(w.0));
        // The driver rejects noticed (or ended) destinations: IL knows no notices.
        let dst_ok = self
            .worker_instance(WorkerId(dst.0))
            .and_then(|id| self.insts.get(&id))
            .is_some_and(|d| d.alive() && d.noticed.is_none());
        // A destination killed by a still-hidden loss looks live to the policy (spec §3.3): the
        // copy aborts on connect as `DestKilled`, and that report is held until detection.
        let dst_hidden_dead = view::ControllerView::new(&self.loss).is_worker_hidden_dead(dst)
            || self
                .worker_instance(WorkerId(dst.0))
                .is_some_and(|id| view::ControllerView::new(&self.loss).is_inst_hidden_dead(id));
        let refused = if !in_engine {
            Some((AbortReason::Precondition, format!("{req} is not in the engine")))
        } else if dst_hidden_dead {
            Some((AbortReason::DestKilled, format!("{dst} died (not yet detected)")))
        } else if !dst_ok {
            Some((AbortReason::Precondition, format!("{dst} is on a noticed or ended instance")))
        } else {
            match self.engine.begin_migration(&req.0, WorkerId(dst.0), id.0) {
                Ok(()) => None,
                Err(e) => Some((abort_reason(e.reason), e.message)),
            }
        };
        // Run outputs v1 (write-only): source / destination of the action rows.
        let src_inst = (src.0 != u32::MAX)
            .then(|| self.obs.inst_of_leader(self.obs.leader_of(src.0)))
            .flatten();
        let dst_leader = self.obs.leader_of(dst.0);
        let dst_inst = self.obs.inst_of_leader(dst_leader);
        let event_id = src_inst.and_then(|s| self.insts.get(&s)).and_then(|s| s.cause_event_id);
        match &refused {
            None => {
                self.obs.migs.insert(
                    id.0,
                    MigInfo {
                        src_inst,
                        dst_inst,
                        dst_worker: Some(dst_leader),
                        req: req.0.clone(),
                        event_id,
                    },
                );
                self.obs.actions.push(ActionRow {
                    t: now,
                    kind: "mig_begin",
                    instance: src_inst,
                    dst_instance: dst_inst,
                    worker: Some(dst_leader),
                    req: Some(req.0.clone()),
                    mig_id: Some(id.0),
                    event_id,
                    ..Default::default()
                });
            }
            Some((reason, _)) => self.obs.actions.push(ActionRow {
                t: now,
                kind: "mig_refused",
                instance: src_inst,
                dst_instance: dst_inst,
                req: Some(req.0.clone()),
                event_id,
                reason: Some(reason.as_str()),
                ..Default::default()
            }),
        }
        match refused {
            None => {
                self.migs.insert(
                    id,
                    MigRec {
                        req: i.expect("in engine"),
                        begin_t: now,
                        frozen: false,
                        bytes: 0,
                        last_commit: None,
                    },
                );
                self.tr(|| format!("migrate:{}:{req}->{}", id.0, dst.0));
            }
            Some((reason, msg)) => {
                *self.mig_stats.aborted.entry(reason.as_str()).or_default() += 1;
                self.tr(|| format!("migrate_refused:{}:{msg}", id.0));
                self.mig_reports.push_back(MigrationReport {
                    id,
                    req,
                    src,
                    dst,
                    kind: MigrationKind::Aborted { t: now, reason },
                });
            }
        }
        Ok(())
    }

    fn apply_launch(&mut self, l: ctx::LaunchAction, subject: Option<InstanceId>) -> Result<(), String> {
        let now = self.now;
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
            purpose: l.purpose,
        });
        let (cause_inst, cause_ev) = self.cause_of(subject);
        inst.cause_instance = cause_inst;
        inst.cause_event_id = cause_ev;
        self.insts.insert(l.id, inst);
        // Provisioning: an availability delay (`At`), then `pending_s` Pending.
        let pending_start = l.at.unwrap_or(now);
        let running_at = pending_start + self.p.lifecycle.pending_s;
        self.insts.get_mut(&l.id).unwrap().pending_start_s = Some(pending_start);
        match l.at {
            None => {
                self.event(
                    "launch",
                    Some(l.id),
                    cause_ev,
                    json!({ "pool": l.pool.to_string(), "slot": l.slot, "standby": l.standby,
                            "cause_instance": cause_inst.map(|c| c.0) }),
                );
                self.tr(|| format!("launch:{}", l.id.0));
                if running_at > now {
                    self.schedule_stage(l.id, Stage::LaunchStart, running_at, Vec::new());
                } else {
                    self.start_running(l.id, now)?;
                }
            }
            Some(at) => {
                self.event(
                    "launch_scheduled",
                    Some(l.id),
                    cause_ev,
                    json!({ "pool": l.pool.to_string(), "slot": l.slot, "at_s": at,
                            "cause_instance": cause_inst.map(|c| c.0) }),
                );
                self.schedule_stage(l.id, Stage::LaunchStart, running_at, Vec::new());
            }
        }
        Ok(())
    }

    fn apply(
        &mut self,
        actions: Vec<Action>,
        subject: Option<InstanceId>,
    ) -> Result<(), String> {
        let now = self.now;
        for a in actions {
            match a {
                Action::Terminate(id) => {
                    if !self.insts[&id].alive() {
                        continue;
                    }
                    self.end_instance(id, EndKind::UserTerminate)?;
                }
                Action::Launch(l) => self.apply_launch(l, subject)?,
                Action::Reconfigure(id, plan, launches) => {
                    // `None`: the outcome is held for a hidden cause (spec §3.3, B5).
                    let old = self.rt.superseded.remove(&id);
                    if let Some(result) = self.apply_replica_plan(id, plan, launches, subject)? {
                        if let Some(old) = old {
                            self.rt.action_results.push_back((old, result.clone()));
                        }
                        self.rt.action_results.push_back((id, result));
                    }
                }
                Action::DrainReplica(key) => self.rt_policy_drain(key)?,
                Action::KillReplica(key) => self.rt_kill_execution(key)?,
                Action::RetireReplica(id) => self.rt_retire(id),
                Action::Resubmit(idxs, at) => {
                    let at = spotlab_core::max_time(at, now);
                    for i in idxs {
                        self.buf.schedule(i, at);
                    }
                }
                Action::Drop(idxs) => {
                    for i in idxs {
                        self.end_request(i, Status::Dropped)?;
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
                    self.ext_push(t, C_TIMER, 0, Ext::Timer { tag, subject });
                }
                Action::Migrate { id, req, dst } => self.apply_migrate(id, req, dst)?,
                Action::CancelMigration(id) => {
                    if !self.migs.contains_key(&id) {
                        return Err(format!("policy error: cancel_migration({}): not in flight", id.0));
                    }
                    self.engine
                        .cancel_migration(id.0)
                        .map_err(|e| format!("policy error: cancel_migration: {e}"))?;
                }
                Action::Note(n) => {
                    self.absorb_note(&n);
                    if self.p.avail_out.policy_notes {
                        let inst = match &n {
                            PolicyNote::Recovery { victim, .. } => *victim,
                            PolicyNote::Rebalance { od, .. } => *od,
                        };
                        let ev = self.cause_of(subject).1;
                        let details = serde_json::to_value(&n).expect("note json");
                        self.event("opf_note", Some(inst), ev, details);
                    }
                }
                Action::Evict(req) => {
                    let i = self
                        .buf
                        .idx(&req.0)
                        .filter(|&i| self.buf.reqs[i].status == Status::InEngine)
                        .ok_or_else(|| format!("policy error: evict({req}): not in the engine"))?;
                    // Run outputs v1 (read-only lookup): the replica it is evicted from.
                    let w = self.engine.request_worker(&req.0).map(|w| self.obs.leader_of(w.0));
                    let inst = w.and_then(|w| self.obs.inst_of_leader(w));
                    let ev = self.cause_of(subject).1;
                    self.obs.actions.push(ActionRow {
                        t: now,
                        kind: "evict_request",
                        instance: inst,
                        worker: w,
                        req: Some(req.0.clone()),
                        event_id: ev,
                        ..Default::default()
                    });
                    self.engine
                        .evict_request(&req.0)
                        .map_err(|e| format!("policy error: evict({req}): {e}"))?;
                    self.mig_stats.evictions += 1;
                    let r = &mut self.buf.reqs[i];
                    r.evicted_prefill = r.committed == 0;
                    let inst = r.instance;
                    r.recovery.push(RecoveryMark {
                        t: now,
                        kind: "evicted",
                        instance: inst,
                    });
                    self.tr(|| format!("evict:{req}"));
                }
            }
        }
        Ok(())
    }
}

/// One `summary.event_stream` line (availability.md §5, `pool_event_stream.v1`):
/// `"{pool}\t{event_id}\t{t bits:016x}\t{severity}\t{unavailable_s}\t{shock_id}\n"`, JSON values
/// in their canonical serde_json form (`null` when absent).
pub fn event_stream_line(ev: &PoolEvent, t: Time) -> String {
    let j = |v: serde_json::Result<String>| v.expect("event stream json");
    format!(
        "{}\t{}\t{:016x}\t{}\t{}\t{}\n",
        ev.pool,
        ev.id.0,
        t.to_bits(),
        j(serde_json::to_string(&ev.severity)),
        j(serde_json::to_string(&ev.unavailable_s)),
        j(serde_json::to_string(&ev.shock_id)),
    )
}
