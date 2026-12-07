//! Plain-data core types of schemas §7 that do not depend on IL.
//!
//! All derive `Clone`, `Debug`, `Serialize`, `Deserialize`. `PoolKey`, `Role`, `KeyNs` and
//! `Market` (de)serialize through their canonical `Display`/`FromStr` forms (§0.4).

use std::cmp::Ordering;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::CoreError;

// ---------------------------------------------------------------------------------------------
// time
// ---------------------------------------------------------------------------------------------

/// Simulated time in seconds (§0.1).
pub type Time = f64;

/// Total order on times (`f64::total_cmp`, §0.1).
#[inline]
pub fn cmp_time(a: Time, b: Time) -> Ordering {
    a.total_cmp(&b)
}

/// Maximum of two times under [`cmp_time`].
#[inline]
pub fn max_time(a: Time, b: Time) -> Time {
    if cmp_time(a, b) == Ordering::Less {
        b
    } else {
        a
    }
}

/// Minimum of two times under [`cmp_time`].
#[inline]
pub fn min_time(a: Time, b: Time) -> Time {
    if cmp_time(b, a) == Ordering::Less {
        b
    } else {
        a
    }
}

/// Sorts a slice of times in place under [`cmp_time`].
pub fn sort_times(ts: &mut [Time]) {
    ts.sort_by(|a, b| cmp_time(*a, *b));
}

// ---------------------------------------------------------------------------------------------
// ids
// ---------------------------------------------------------------------------------------------

/// Physical instance id (allocated by the driver, increasing in launch order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct InstanceId(pub u64);

/// Logical replica identity, allocated independently of instances and engine workers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ReplicaId(pub usize);

/// The GPU slots assigned to one member of a replica, in placement order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplicaMember {
    pub instance: InstanceId,
    pub gpu_slots: Vec<u32>,
}

/// Execution state of a logical replica. Physical instance lifecycle is tracked separately.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplicaState {
    /// Joined the engine, possibly draining.
    Serving,
    /// Has a placement and is waiting to join, including an unpromoted standby.
    Reconfiguring,
    /// Its execution ended. The last placement remains available for attribution.
    Orphaned,
    /// Its policy retired it (`Ctx::retire_replica`) and its last execution ended: it holds no
    /// placement and is never repaired or planned again (a replica superseded by a
    /// make-before-break swap). Terminal; not orphaned or degraded.
    Retired,
}

/// A logical replica as a recovery policy sees it (convergence.md §2f): width `W >= 1`, keyed by
/// its installed execution. Before detection of a hidden loss this is the pre-kill snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplicaView {
    pub key: ExecutionKey,
    pub role: Role,
    pub layout: LayoutId,
    pub market: Market,
    pub instance_type: String,
    pub state: ReplicaState,
    /// Attached members in slot order (`slots` without the vacant and pending ones).
    pub members: Vec<ReplicaMember>,
    /// One entry per member slot of the layout (`len == W`).
    pub slots: Vec<SlotOccupancy>,
    /// Leader worker ref(s) while `Serving` (possibly draining); empty otherwise.
    pub workers: Vec<WorkerRef>,
    pub draining_since: Option<Time>,
}

/// An installed or historical execution of a logical replica.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ExecutionKey {
    pub replica: ReplicaId,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct LayoutId(pub u64);
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RoleEpoch(pub u64);
/// Id of one `Ctx::reconfigure` call; its outcome arrives through `RecoveryPolicy::on_action`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ActionId(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RoleTxnId(pub u64);

/// One stage of a prevalidated layout (pp.md §6.5, SpotServe-style re-shard inputs): its
/// decoder layer count and resident weight bytes per member (all TP ranks). `embed_bytes` (stage
/// 0) and `head_bytes` (the last stage) are the parts of `weight_bytes` that are the embedding
/// and the lm_head; the rest is the stage's decoder layers, split evenly. Embedding, each decoder
/// layer and lm_head are the stable byte units a re-shard retains, copies or reloads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageInfo {
    pub layers: u32,
    pub weight_bytes: u64,
    pub embed_bytes: u64,
    pub head_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotOccupancy {
    Vacant,
    PendingLaunch(InstanceId),
    Attached(ReplicaMember),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlotTarget {
    Vacant,
    Launch(LaunchRequest),
    KeepReservation(InstanceId),
    Use(InstanceId),
    /// Promotes a booted, unassigned standby instance into this slot (convergence.md §2f;
    /// absorbs `assign_pp_standby` and `promote_standby`). For packed W = 1, one [`Plan`] places
    /// k width-1 replicas on the same instance.
    PromoteStandby(InstanceId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplicaTarget {
    Existing(ExecutionKey),
    New,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanScope {
    Single,
    RoleWide { expected: RoleEpoch, retire: Vec<ExecutionKey> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cutover {
    WhenStopped,
    AtBatchBoundary,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplicaPlan {
    pub target: ReplicaTarget,
    pub layout: LayoutId,
    pub slots: Vec<SlotTarget>,
}

/// A membership change for `Ctx::reconfigure`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub role: Role,
    pub scope: PlanScope,
    pub cutover: Cutover,
    pub replicas: Vec<ReplicaPlan>,
}

/// What `Ctx::reconfigure` returns synchronously. `launches` has one entry per
/// [`SlotTarget::Launch`] in the plan, in `(replica index, slot)` order, with the outcome
/// `can_launch` gave at call time: `Launched`/`Scheduled` carry the new instance id,
/// `Unavailable { until }` lets the policy fall back or arm a retry. An `Unavailable` slot stays
/// vacant; the rest of the plan still applies.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanTicket {
    pub id: ActionId,
    pub launches: Vec<(usize, usize, LaunchOutcome)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionError {
    Unsupported,
    InvalidPlan,
    StaleGeneration,
    StaleRoleEpoch,
    /// A `Use`/`PromoteStandby` target is not available (dead, noticed or already assigned).
    UnavailableTarget,
    Conflict,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionOutcome {
    Applied { keys: Vec<ExecutionKey>, transaction: Option<RoleTxnId> },
    Rejected(ActionError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhysicalLossKind {
    ProviderKill,
    UserTerminate,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PhysicalLoss {
    pub instance: InstanceId,
    pub event: Option<EventId>,
    pub kind: PhysicalLossKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetirementKind {
    StartupNotice,
    PolicyKillWorkers,
    ReplayAtNotice,
    Reconfigure,
}

/// Why a replica (or an unassigned standby) was lost (convergence.md §2f).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LossCause {
    PhysicalLoss { victims: Vec<PhysicalLoss>, head_lost: bool },
    Retirement(RetirementKind),
}

/// One request attempt lost with a replica, in replay order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LostRequest {
    /// Buffer index (the stable replay-order key).
    pub req_idx: usize,
    pub id: RequestId,
    pub attempt: u32,
    pub instance: Option<InstanceId>,
    pub reason: FailKind,
    /// `t_k` for kill-time failures; `t_d` for arrivals in the detection window.
    pub failed_at: Time,
}

/// A replica loss as delivered to `RecoveryPolicy::on_replica_lost` at detection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplicaLost {
    pub role: Role,
    /// `None` for an unassigned standby loss or a lost seat of a stopped (orphaned) replica (no
    /// execution affected).
    pub failed_execution: Option<ExecutionKey>,
    /// Next execution generation eligible for `reconfigure`: the failed execution's successor,
    /// or the stopped replica's current key for a lost seat; `None` for a standby loss.
    pub expected_repair: Option<ExecutionKey>,
    pub cause: LossCause,
    /// Replay list: kill-time attempts first, then window arrivals, in removal order.
    pub failures: Vec<LostRequest>,
    pub lead_zero: bool,
    pub occurred_at: Time,
    pub detect_at: Time,
}

/// Pool-event id. Generated ids exceed 2⁵³; always parsed as `u64` (§0.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EventId(pub u64);

/// Runtime request id `"<copy_or_draw_index>/<file request id>"` (§0.4).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RequestId(pub String);

/// Runtime unit id (session or open-loop request), `"<copy_or_draw_index>/<file id>"` (§0.4).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct UnitId(pub String);

/// Allocation-free lookups by `&str` in maps keyed by `RequestId` (run outputs v1, design §2.2).
/// Consistent with `Eq`/`Ord`/`Hash`, which are those of the inner `String`.
impl std::borrow::Borrow<str> for RequestId {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl RequestId {
    /// Builds `"<index>/<file_id>"`.
    pub fn new(copy_or_draw_index: u64, file_id: &str) -> Self {
        RequestId(format!("{copy_or_draw_index}/{file_id}"))
    }
}

impl UnitId {
    /// Builds `"<index>/<file_id>"`.
    pub fn new(copy_or_draw_index: u64, file_id: &str) -> Self {
        UnitId(format!("{copy_or_draw_index}/{file_id}"))
    }
}

impl fmt::Display for InstanceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}
impl fmt::Display for EventId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}
impl fmt::Display for RequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl fmt::Display for UnitId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

// ---------------------------------------------------------------------------------------------
// canonical-string enums and keys
// ---------------------------------------------------------------------------------------------

/// Implements `Serialize`/`Deserialize` through `Display`/`FromStr`.
macro_rules! serde_via_str {
    ($t:ty) => {
        impl Serialize for $t {
            fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.collect_str(self)
            }
        }
        impl<'de> Deserialize<'de> for $t {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let s = std::borrow::Cow::<'de, str>::deserialize(d)?;
                s.parse().map_err(serde::de::Error::custom)
            }
        }
    };
}

/// Capacity market of a pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Market {
    Spot,
    OnDemand,
}

impl Market {
    /// Canonical form: `spot` / `on_demand`.
    pub fn as_str(self) -> &'static str {
        match self {
            Market::Spot => "spot",
            Market::OnDemand => "on_demand",
        }
    }
}

impl fmt::Display for Market {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Market {
    type Err = CoreError;
    fn from_str(s: &str) -> Result<Self, CoreError> {
        match s {
            "spot" => Ok(Market::Spot),
            "on_demand" => Ok(Market::OnDemand),
            _ => Err(CoreError::parse(
                "Market",
                s,
                "expected \"spot\" or \"on_demand\"",
            )),
        }
    }
}
serde_via_str!(Market);

/// Serving role of an IL pool / instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Role {
    Aggregated,
    Prefill,
    Decode,
}

impl Role {
    /// Canonical form: `aggregated` / `prefill` / `decode`.
    pub fn as_str(self) -> &'static str {
        match self {
            Role::Aggregated => "aggregated",
            Role::Prefill => "prefill",
            Role::Decode => "decode",
        }
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Role {
    type Err = CoreError;
    fn from_str(s: &str) -> Result<Self, CoreError> {
        match s {
            "aggregated" => Ok(Role::Aggregated),
            "prefill" => Ok(Role::Prefill),
            "decode" => Ok(Role::Decode),
            _ => Err(CoreError::parse(
                "Role",
                s,
                "expected aggregated|prefill|decode",
            )),
        }
    }
}
serde_via_str!(Role);

/// CRN key namespace of a slot: active or standby, per role (§5.2). Standby keeps its key
/// after promotion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KeyNs {
    Active(Role),
    Standby(Role),
}

impl KeyNs {
    pub fn role(self) -> Role {
        match self {
            KeyNs::Active(r) | KeyNs::Standby(r) => r,
        }
    }

    pub fn is_standby(self) -> bool {
        matches!(self, KeyNs::Standby(_))
    }
}

impl fmt::Display for KeyNs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KeyNs::Active(r) => write!(f, "active:{r}"),
            KeyNs::Standby(r) => write!(f, "standby:{r}"),
        }
    }
}

impl FromStr for KeyNs {
    type Err = CoreError;
    fn from_str(s: &str) -> Result<Self, CoreError> {
        let (ns, role) = s.split_once(':').ok_or_else(|| {
            CoreError::parse("KeyNs", s, "expected active:<role> or standby:<role>")
        })?;
        let role: Role = role
            .parse()
            .map_err(|_| CoreError::parse("KeyNs", s, "bad role"))?;
        match ns {
            "active" => Ok(KeyNs::Active(role)),
            "standby" => Ok(KeyNs::Standby(role)),
            _ => Err(CoreError::parse(
                "KeyNs",
                s,
                "expected active:<role> or standby:<role>",
            )),
        }
    }
}
serde_via_str!(KeyNs);

/// Capacity pool: instance type × zone **name** × market. Canonical form
/// `"<instance_type>|<zone>|spot"` or `"…|on_demand"`.
///
/// Ordering (`Ord`) is the byte-wise order of the canonical string, so sorted pool lists agree
/// with Python's `sorted()` of the canonical strings. Neither `instance_type` nor `zone` may
/// contain `|` or be empty (use [`PoolKey::new`] or `FromStr` to validate).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PoolKey {
    pub instance_type: String,
    pub zone: String,
    pub market: Market,
}

impl PoolKey {
    /// Validated constructor.
    pub fn new(
        instance_type: impl Into<String>,
        zone: impl Into<String>,
        market: Market,
    ) -> Result<Self, CoreError> {
        let k = PoolKey {
            instance_type: instance_type.into(),
            zone: zone.into(),
            market,
        };
        for (what, v) in [("instance_type", &k.instance_type), ("zone", &k.zone)] {
            if v.is_empty() || v.contains('|') {
                return Err(CoreError::parse(
                    "PoolKey",
                    &k.to_string(),
                    format!("{what} must be non-empty without '|'"),
                ));
            }
        }
        Ok(k)
    }

    fn canonical_bytes(&self) -> impl Iterator<Item = u8> + '_ {
        self.instance_type
            .bytes()
            .chain(std::iter::once(b'|'))
            .chain(self.zone.bytes())
            .chain(std::iter::once(b'|'))
            .chain(self.market.as_str().bytes())
    }
}

impl Ord for PoolKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.canonical_bytes().cmp(other.canonical_bytes())
    }
}

impl PartialOrd for PoolKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for PoolKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}|{}|{}", self.instance_type, self.zone, self.market)
    }
}

impl FromStr for PoolKey {
    type Err = CoreError;
    fn from_str(s: &str) -> Result<Self, CoreError> {
        let mut it = s.split('|');
        let (Some(ty), Some(zone), Some(market), None) =
            (it.next(), it.next(), it.next(), it.next())
        else {
            return Err(CoreError::parse(
                "PoolKey",
                s,
                "expected <instance_type>|<zone>|<market>",
            ));
        };
        let market: Market = market
            .parse()
            .map_err(|_| CoreError::parse("PoolKey", s, "bad market"))?;
        PoolKey::new(ty, zone, market)
    }
}
serde_via_str!(PoolKey);

// ---------------------------------------------------------------------------------------------
// environment
// ---------------------------------------------------------------------------------------------

/// Pool-event severity (§2.1). Serialized as `{"kind": "fraction", "value": 0.25}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum Severity {
    /// Each exposed instance is hit iff U < value.
    Fraction(f64),
    /// `value` instances are hit, lowest U first.
    Count(u32),
    /// n_hit = max(0, |exposed| − value), lowest U first; exposed excludes noticed instances.
    CapTo(u32),
}

/// One pool event (file format `env.pool_events.v2`, §2.1). `t` is the reclaim (notice) epoch.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PoolEvent {
    #[serde(rename = "event_id")]
    pub id: EventId,
    #[serde(rename = "t_s")]
    pub t: Time,
    pub pool: PoolKey,
    pub severity: Severity,
    /// Unavailability duration measured from the kill time (`t + lead`).
    #[serde(default)]
    pub unavailable_s: Option<f64>,
    /// Groups the events of one common shock across pools.
    #[serde(default)]
    pub shock_id: Option<u64>,
}

/// An exposed instance as seen by the victim mapping (§5.2).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InstanceSlot {
    pub instance: InstanceId,
    pub pool: PoolKey,
    pub key_ns: KeyNs,
    pub slot: u32,
    /// Age since `running` (billing start).
    pub age_s: f64,
}

/// Keys availability draws for CRN: `["launch", pool, key_ns, U(slot), U(attempt)]`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchKey {
    pub seed: u64,
    pub pool: PoolKey,
    pub key_ns: KeyNs,
    pub slot: u32,
    pub attempt: u32,
}

/// Availability-model answer to a launch attempt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LaunchDecision {
    /// Launch now.
    Now,
    /// Launch scheduled at `t`.
    At(Time),
    /// Refused; the policy may retry or fall back after `until`. For a window refusal `until` is
    /// the true end of the merged window containing `t` (the driver may convert it to a probe
    /// time); `window_event` is the opener the refusal is attributed to (availability.md §3.3:
    /// the opener whose raw interval contains `t` with the latest end, ties lowest event id), or
    /// `None` for legacy windows, caps and draws.
    Unavailable {
        until: Time,
        reason: UnavailReason,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_event: Option<EventId>,
    },
}

/// Why an availability model refused a launch (docs/design/availability.md §4.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnavailReason {
    /// The pool is inside an unavailability window.
    Window,
    /// `cap_to` capacity cap reached.
    Cap,
    /// The keyed per-market launch-success draw failed.
    LaunchDraw,
    /// On-demand launch refused while the same type|zone spot pool is in a window
    /// (`launch.on_demand.in_spot_window`).
    OdInSpotWindow,
}

/// Duration parameter-set id of a windowed availability model (e.g. `"pooled"`).
pub type SetId = String;

/// What an availability model did with one pool event (availability.md §4.3). Serializes as the
/// `pool_event` row's `details.window` (§5): `{"outcome": "opened", "start_s", "end1_s", "end_s",
/// "d_s", "u", "set"}`, `{"outcome": "suppressed", "open_until_s"}`, `{"outcome":
/// "not_triggered"}` or `{"outcome": "not_applicable"}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum WindowOutcome {
    /// `AlwaysAvailable`, legacy windowed forms, and `cap_to` events.
    NotApplicable,
    /// The trigger draw did not fire.
    NotTriggered,
    /// Triggered while an opener is open at scale 1 (`no_extend`); `open_until` is that
    /// opener's scale-1 end.
    Suppressed {
        #[serde(rename = "open_until_s")]
        open_until: Time,
    },
    /// A new opener with raw interval `[start, end)` at the configured scale. `end1` is its
    /// scale-1 end, `d_s` the unscaled duration, `u` the duration draw and `set` the parameter
    /// set (both `None` for an explicit event `unavailable_s`).
    Opened {
        #[serde(rename = "start_s")]
        start: Time,
        #[serde(rename = "end1_s")]
        end1: Time,
        #[serde(rename = "end_s")]
        end: Time,
        d_s: f64,
        u: Option<f64>,
        set: Option<SetId>,
    },
}

/// Merged-union coverage of one pool's unavailability windows (availability.md §4.3). Openers
/// arrive with nondecreasing `start`, so only the last merged segment (`cur`) can still grow.
///
/// The window scope is fixed at construction, so closed segments are clipped to it as they
/// close. The run scope `[0, sim_end]` is only known at `totals`, and a closed segment can end
/// after `sim_end` (with `window_start = "kill"`, lead > 0 and scale > 1, a later opener's start
/// can lie beyond both the earlier segment's end and `sim_end`). Closed segments are therefore
/// kept (O(#disjoint episodes)) and clipped exactly at `totals`.
#[derive(Clone, Debug, PartialEq)]
pub struct CoverageAcc {
    /// `(t_warm, t_end)`, fixed at construction.
    costed: (Time, Time),
    /// Open merged segment `[s, e)`.
    cur: Option<(Time, Time)>,
    /// Closed segments ∩ `[t_warm, t_end)`.
    closed_window_s: f64,
    /// Closed merged segments, in order (run scope is clipped at `totals`).
    closed: Vec<(Time, Time)>,
    /// Start of the latest added interval (start-order check).
    last_start: Time,
}

/// Coverage of one pool in both scopes (`summary.availability.per_pool[pool].coverage_s_*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CoverageTotals {
    /// Merged union ∩ `[t_warm, t_end)`.
    pub coverage_s_window: f64,
    /// Merged union ∩ `[0, sim_end]`.
    pub coverage_s_run: f64,
}

fn clip_len(s: Time, e: Time, lo: Time, hi: Time) -> f64 {
    (e.min(hi) - s.max(lo)).max(0.0)
}

impl CoverageAcc {
    /// An empty accumulator for the costed window `(t_warm, t_end)`.
    pub fn new(costed: (Time, Time)) -> Self {
        CoverageAcc {
            costed,
            cur: None,
            closed_window_s: 0.0,
            closed: Vec::new(),
            last_start: f64::NEG_INFINITY,
        }
    }

    /// Add the raw interval `[start, end)`. Empty or non-finite intervals (NaN, ±∞ ends) are
    /// ignored. If `cur` is `None` or `start > cur.e`, `cur` is closed and replaced; otherwise
    /// `cur.e = max(cur.e, end)`.
    pub fn add(&mut self, start: Time, end: Time) {
        if !(start.is_finite() && end.is_finite() && end > start) {
            return;
        }
        debug_assert!(
            start >= self.last_start,
            "coverage intervals must arrive in start order ({start} < {})",
            self.last_start
        );
        self.last_start = start;
        match self.cur {
            Some((s, e)) if start <= e => self.cur = Some((s, e.max(end))),
            Some((s, e)) => {
                self.closed_window_s += clip_len(s, e, self.costed.0, self.costed.1);
                self.closed.push((s, e));
                self.cur = Some((start, end));
            }
            None => self.cur = Some((start, end)),
        }
    }

    /// Totals in both scopes. A NaN `sim_end` counts no run coverage.
    pub fn totals(&self, sim_end: Time) -> CoverageTotals {
        let hi = if sim_end.is_nan() { 0.0 } else { sim_end };
        let run = |(s, e): (Time, Time)| clip_len(s, e, 0.0, hi);
        let w = self
            .cur
            .map_or(0.0, |(s, e)| clip_len(s, e, self.costed.0, self.costed.1));
        CoverageTotals {
            coverage_s_window: self.closed_window_s + w,
            coverage_s_run: self.closed.iter().copied().map(run).sum::<f64>()
                + self.cur.map_or(0.0, run),
        }
    }
}


// ---------------------------------------------------------------------------------------------
// provider / lifecycle / billing
// ---------------------------------------------------------------------------------------------

/// Action at the notice deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeadlineAction {
    /// CORE.
    Terminate,
    /// T2; rejected in CORE.
    Stop,
}

/// Interruption notice drawn by the notice model (§5.3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Notice {
    pub lead_s: f64,
    pub action: DeadlineAction,
    /// [T2] earlier rebalance-style signal lead; `None` in CORE.
    pub early_signal_s: Option<f64>,
}

/// Who initiated the end of an instance: `Provider` iff the kill originates from the eviction
/// process (§5.3); everything else is `User`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Initiator {
    Provider,
    User,
}

/// Physical-instance lifecycle state (arch §8.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LifecycleState {
    Pending,
    Booting,
    LoadingWeights,
    Initializing,
    Standby,
    Serving,
    WorkersKilled,
    Stopped,
    Ended,
}

/// Effective cause of an instance's termination.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KillCause {
    Capacity,
    User,
}

/// Per-instance timeline; billing is a pure function of it (§7, arch §6.2).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Timeline {
    /// `(t, state)` transitions in non-decreasing time order. Before the first transition the
    /// instance is `Pending`.
    pub transitions: Vec<(Time, LifecycleState)>,
    /// Billing start. Warm-start fleet: `-(refund_horizon_s + 1)`.
    pub running_at: Option<Time>,
    /// `(notice time, deadline)`.
    pub noticed: Option<(Time, Time)>,
    /// End time and initiator; may lie after the costed window (refund resolution).
    pub end: Option<(Time, Initiator)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kill_cause: Option<KillCause>,
    /// Event-conditioned runs: overrides `end − running_at` for refund eligibility only.
    pub refund_age_at_kill: Option<f64>,
}

impl Timeline {
    /// Timeline of a warm-start instance (arch §6.2): `running_at = -(refund_horizon_s + 1)`, so it
    /// is never refund-eligible, and `state` holds from `running_at` on.
    pub fn warm_start(refund_horizon_s: f64, state: LifecycleState) -> Self {
        let t = -(refund_horizon_s + 1.0);
        Timeline {
            transitions: vec![(t, state)],
            running_at: Some(t),
            ..Timeline::default()
        }
    }

    /// Appends a transition. Panics if `t` precedes the last transition (invariant violation).
    pub fn push(&mut self, t: Time, state: LifecycleState) {
        if let Some(&(last, _)) = self.transitions.last() {
            assert!(
                cmp_time(t, last) != Ordering::Less,
                "timeline transition at {t} precedes {last}"
            );
        }
        self.transitions.push((t, state));
    }

    /// State at time `t` (the last transition at or before `t`; `Pending` before the first).
    pub fn state_at(&self, t: Time) -> LifecycleState {
        let idx = self
            .transitions
            .partition_point(|&(tt, _)| cmp_time(tt, t) != Ordering::Greater);
        if idx == 0 {
            LifecycleState::Pending
        } else {
            self.transitions[idx - 1].1
        }
    }

    /// Age used for refund eligibility: `refund_age_at_kill` if set, else `end − running_at`.
    pub fn age_at_end(&self) -> Option<f64> {
        if let Some(a) = self.refund_age_at_kill {
            return Some(a);
        }
        match (self.end, self.running_at) {
            (Some((e, _)), Some(r)) => Some(e - r),
            _ => None,
        }
    }
}

/// The unit of billing and failure.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhysicalInstance {
    pub id: InstanceId,
    pub slot: InstanceSlot,
    pub market: Market,
    pub instance_type: String,
    pub weights_resident: bool,
    pub timeline: Timeline,
}

/// Itemized bill (§7). Category fields are gross and ≥ 0, `refunded` ≥ 0, `transfer` ≥ 0 and
/// `total = serving + idle + standby + startup + noticed − refunded + transfer`. Transfer is
/// billed per flow (0 on per-instance bills; the run bill carries the flows' cost).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Bill {
    pub serving: f64,
    pub idle: f64,
    pub standby: f64,
    pub startup: f64,
    pub noticed: f64,
    pub refunded: f64,
    #[serde(default)]
    pub transfer: f64,
    pub total: f64,
}

impl Bill {
    /// Sum of the gross categories.
    pub fn gross(&self) -> f64 {
        self.serving + self.idle + self.standby + self.startup + self.noticed
    }

    /// Recomputes `total` from the categories.
    pub fn finalize(&mut self) {
        self.total = self.gross() - self.refunded + self.transfer;
    }

    /// Component-wise sum.
    pub fn add(&mut self, o: &Bill) {
        self.serving += o.serving;
        self.idle += o.idle;
        self.standby += o.standby;
        self.startup += o.startup;
        self.noticed += o.noticed;
        self.refunded += o.refunded;
        self.transfer += o.transfer;
        self.total += o.total;
    }
}

/// Network path class for transfer pricing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PathClass {
    SameZone,
    CrossZone,
    CrossRegion,
    StoreSameRegion,
    StoreCrossRegion,
    Egress,
}

// ---------------------------------------------------------------------------------------------
// workload outcomes
// ---------------------------------------------------------------------------------------------

/// Closed-loop source peek.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Peek {
    At(Time),
    /// Next release waits on an outstanding completion.
    Blocked,
    Exhausted,
}

/// Reason a request failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailKind {
    WorkerKilled,
    NoWorker,
    Rejected,
    Dropped,
    SessionDeadline,
    /// The policy evicted it (`Ctx::evict`, IL patch 8) to reroute it.
    Evicted,
}

/// Final outcome of a request, reported to a `SessionSource` via `notify`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Completed { t: Time, output_tokens: u32 },
    TimedOut { t: Time },
    Failed { t: Time, reason: FailKind },
}

// ---------------------------------------------------------------------------------------------
// policy
// ---------------------------------------------------------------------------------------------

/// Owned snapshot of an instance, as seen by a recovery policy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InstanceView {
    pub id: InstanceId,
    pub slot: InstanceSlot,
    pub market: Market,
    pub state: LifecycleState,
    pub notice_deadline: Option<Time>,
    pub standby: bool,
    pub weights_resident: bool,
    pub queued: u32,
    pub running: u32,
    pub kv_used_frac: f64,
    /// Launch time of the instance record (`Action::Launch` applied); availability.md §4.3.
    #[serde(default)]
    pub launched_s: Time,
    /// Set when a policy `drain` was applied to the live instance (availability.md §3.5.4); the
    /// provider notice path leaves it unset (see `notice_deadline`). Not serialized to outputs.
    #[serde(default)]
    pub draining_since: Option<Time>,
}

/// Why a policy launched an instance (availability.md §3.5.3 instrumentation). Travels through
/// the driver's `LaunchAction` into the instance record; `instances.jsonl` `purpose` only with
/// `[outputs] fleet_mix = true`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LaunchPurpose {
    /// Warm-start fleet (never requested by a policy).
    Initial,
    #[default]
    Replacement,
    Standby,
    Fallback,
    Rebalance,
}

impl LaunchPurpose {
    pub fn as_str(self) -> &'static str {
        match self {
            LaunchPurpose::Initial => "initial",
            LaunchPurpose::Replacement => "replacement",
            LaunchPurpose::Standby => "standby",
            LaunchPurpose::Fallback => "fallback",
            LaunchPurpose::Rebalance => "rebalance",
        }
    }
}

/// Typed OPF transition record (availability.md §3.5.3), written as an `opf_note` row of
/// `instance_events.jsonl` when `[outputs] policy_notes = true`. Serde form: `{"note": "recovery",
/// "victim", "phase", "outcome", ...outcome fields}` or `{"note": "rebalance", "od", "spot",
/// "transition", "reason"}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "note", rename_all = "snake_case")]
pub enum PolicyNote {
    Recovery {
        victim: InstanceId,
        phase: RecoveryPhase,
        #[serde(flatten)]
        outcome: RecoveryOutcome,
    },
    Rebalance {
        od: InstanceId,
        spot: Option<InstanceId>,
        transition: RebalanceTransition,
        reason: NoteReason,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecoveryPhase {
    Notice,
    Kill,
    Retry,
}

/// Recovery outcome; `Retry { at }` records the armed timer time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum RecoveryOutcome {
    Promoted { standby: InstanceId },
    Launched { inst: InstanceId, market: Market },
    Adopted { inst: InstanceId },
    Retry { at: Time },
    Open,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RebalanceTransition {
    FallbackCreated,
    PrespinStarted,
    Abandoned,
    Committed,
    CommittedOdTerminated,
    Drained,
    DrainTimeout,
    DrainInterrupted,
    FallbackInterrupted,
    AdoptedAsRecovery,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoteReason {
    None,
    Notice,
    Kill,
    Refused,
}

/// End-of-run probe-deferral counters of one role (`summary.fleet_mix.<role>.rebalance`
/// `probe_deferred_deficit` / `probe_deferred_budget`); availability.md §3.5.3 R2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbeDeferrals {
    pub deficit: u64,
    pub budget: u64,
}

/// A policy's launch request; the driver picks the pool from the experiment's zone (CORE is
/// single-zone).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchRequest {
    pub role: Role,
    pub instance_type: String,
    pub market: Market,
    pub standby: bool,
    pub weights_resident: bool,
    /// Instrumentation only (never changes driver behaviour); serde default `Replacement`.
    #[serde(default)]
    pub purpose: LaunchPurpose,
}

/// Result of `Ctx::launch`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LaunchOutcome {
    Launched(InstanceId),
    Scheduled { id: InstanceId, at: Time },
    Unavailable { until: Time },
}

/// A failed request held in the driver's buffer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FailedInfo {
    pub id: RequestId,
    pub instance: Option<InstanceId>,
    pub reason: FailKind,
    pub t: Time,
}

/// Flow endpoint (spotlab-side); mapped to IL endpoints by patch 4.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Endpoint {
    Instance(InstanceId),
    External(String),
    /// One IL worker (patch 8); mapped to its GPU.
    Worker(WorkerRef),
}

/// What a policy may observe about a request's progress (arch §5.5, §8.1 `LogicalRequest`).
///
/// Minimal by design: it never exposes the hidden target output length. Fields:
/// - `committed_output_tokens`: output tokens committed so far across attempts (patch 11 when
///   present, else completions/`FailedRequest` counts);
/// - `input_tokens`: prompt length of the current attempt;
/// - `first_token_t`: time of the first committed token, if any;
/// - `attempts`: number of submissions so far (1 = original);
/// - `instance`: instance currently holding the request, if it is inside IL;
/// - `buffered_failed`: the request is held failed in the driver's buffer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RequestProgress {
    pub id: RequestId,
    pub unit: UnitId,
    pub release_t: Time,
    pub input_tokens: u32,
    pub committed_output_tokens: u32,
    pub first_token_t: Option<Time>,
    pub attempts: u32,
    pub instance: Option<InstanceId>,
    pub buffered_failed: bool,
    /// Time of the latest committed output token, any attempt (IL patch 11).
    #[serde(default)]
    pub last_commit_t: Option<Time>,
}

// ---------------------------------------------------------------------------------------------
// decode migration (IL patch 8; docs/design/migration.md §9)
// ---------------------------------------------------------------------------------------------

/// An IL worker: its global rank id (memory-graph id).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct WorkerRef(pub u32);

impl fmt::Display for WorkerRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "w{}", self.0)
    }
}

/// A migration, allocated by the driver: sequential per run, deterministic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MigrationId(pub u64);

/// Why a migration ended without delivering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbortReason {
    NoCapacity,
    Precondition,
    SourceKilled,
    DestKilled,
    Finished,
    Preempted,
    Cancelled,
    Policy,
}

impl AbortReason {
    pub fn as_str(self) -> &'static str {
        match self {
            AbortReason::NoCapacity => "no_capacity",
            AbortReason::Precondition => "precondition",
            AbortReason::SourceKilled => "source_killed",
            AbortReason::DestKilled => "dest_killed",
            AbortReason::Finished => "finished",
            AbortReason::Preempted => "preempted",
            AbortReason::Cancelled => "cancelled",
            AbortReason::Policy => "policy",
        }
    }
}

/// What happened to a migration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MigrationKind {
    /// The request froze at `t`; `bytes` = the migration's total bytes; `delta_bytes` = the
    /// bytes of the final (post-freeze) flow (`bytes` less a `two_phase` phase 1; may be 0).
    Frozen {
        t: Time,
        bytes: u64,
        #[serde(default)]
        delta_bytes: u64,
    },
    Completed { t: Time },
    Aborted { t: Time, reason: AbortReason },
}

/// A migration event reported to `RecoveryPolicy::on_migration`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MigrationReport {
    pub id: MigrationId,
    pub req: RequestId,
    pub src: WorkerRef,
    pub dst: WorkerRef,
    pub kind: MigrationKind,
}

/// Where a request on a worker is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Computing its prompt (or recomputing after a preemption) in the running set.
    Prefill,
    /// Decoding in the running set.
    Decode,
    /// Queued without KV (waiting, never admitted or preempted).
    WaitingNoKv,
}

/// A request held by a worker, as a policy may observe it (no target length).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunningView {
    pub id: RequestId,
    /// Positions resident (the context the next pass attends).
    pub context_tokens: u32,
    /// Output tokens committed so far, all attempts.
    pub committed_output: u32,
    pub last_commit_t: Option<Time>,
    pub phase: Phase,
    /// The engine's cap on its output, as a client sees it: vLLM's default `max_tokens` =
    /// `max_model_len − prompt` (`u32::MAX` without a `max_model_len`). Never the hidden target
    /// length (review C1).
    pub max_output_tokens: u32,
    /// A migration of it is in flight (queued, copying or frozen).
    pub migrating: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn total_cmp_helpers() {
        assert_eq!(max_time(1.0, 2.0), 2.0);
        assert_eq!(min_time(1.0, 2.0), 1.0);
        assert_eq!(max_time(-0.0, 0.0).to_bits(), 0.0f64.to_bits());
        let mut v = vec![3.0, -1.0, 2.5];
        sort_times(&mut v);
        assert_eq!(v, vec![-1.0, 2.5, 3.0]);
    }

    #[test]
    fn timeline_state_at() {
        let mut tl = Timeline::default();
        tl.push(10.0, LifecycleState::Booting);
        tl.push(20.0, LifecycleState::Serving);
        assert_eq!(tl.state_at(5.0), LifecycleState::Pending);
        assert_eq!(tl.state_at(10.0), LifecycleState::Booting);
        assert_eq!(tl.state_at(19.9), LifecycleState::Booting);
        assert_eq!(tl.state_at(20.0), LifecycleState::Serving);
    }
}
