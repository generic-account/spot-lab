//! The KV memory of a topology beyond HBM, as a graph: stores and links
//! instantiated from each pool's hardware `[memory]` template per GPU, per
//! node, or once for the cluster, joined across nodes by the scale-out
//! network.
//!
//! *Vertices*: each worker's GPU (a `tp`-GPU replica, its ports pooled),
//! each node's switch, the network core, every capacity-bearing store instance and every
//! junction instance. *Edges*: directed, one each way per template link
//! instance, with a capacity in bytes/s; a store with its own throughput
//! adds an edge every transfer in or out of it crosses. Rates are max-min
//! fair over all in-flight transfers (`Flows`).
//!
//! A worker sees an ordered list of tiers, closest first: the deployment's
//! `[memory] tiers`. A `per = "gpu"` store is private to the worker (its
//! `tp` GPUs' instances pooled); a `per = "node"` store is one instance
//! shared by every worker on that node — what one worker demotes, its
//! neighbours can promote. A `per = "cluster"` store is one instance behind
//! the scale-out network and visible to every worker. Its striped bandwidth
//! caps one transfer while an aggregate edge is shared topology-wide. A
//! promotion either stages bytes one store at a time before the final GPU
//! load, or moves them directly from the source store to the worker's GPU; a
//! prefill → decode hand-off follows the shortest path from one GPU to the
//! other (through the network when they are on different nodes, with an
//! optional core capacity).
//! A `peer_hbm` tier is virtual: radix lookup selects a same-node sibling
//! whose HBM holds the next span, then the graph moves it GPU → switch → GPU
//! over the existing scale-up links. Source pins are held here for the
//! lifetime of the flow and released before the destination worker wakes.
//!
//! The graph is shared by the topology's workers behind a mutex; the
//! engine is single-threaded, so the lock only serialises.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};

use super::flows::{Admitted, EdgeId, FlowClass, FlowStat, Flows, Owner, PendingFlow, SharingPolicy};
use super::radix::{
    HbmEvicted, KvBytesFn, NodeId, Radix, RadixTier, SharedRadix, Span, TierEvicted, TierSource,
    TierSourceRange,
};
use crate::config::{
    BackupPolicy, ClusterSpec, EvictionPolicy, HitRefresh, MemoryTemplate, NicTemplate,
    PromoteFill, Scope, StoreKind, WritePolicy,
};

/// SPOTLAB: patch 4. An end of a driver-submitted flow
/// ([`MemoryGraph::path`]).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Endpoint {
    /// The scale-out network core (non-blocking).
    Network,
    /// A graph worker's GPU: its memory-graph id (the engine's
    /// `WorkerId.0`) — a whole replica, or one DP-attention rank.
    Gpu(WorkerId),
    /// A node's shared NIC, which can exist before any worker is attached.
    Node(usize),
    /// An external endpoint added with [`MemoryGraph::add_external`].
    External(String),
}

/// SPOTLAB: patch 4. An endpoint outside the instances (an object store,
/// a registry), reached from the network core.
#[derive(Debug, Clone, PartialEq)]
pub struct ExternalEndpoint {
    pub name: String,
    /// Aggregate throughput every flow out of it shares (and, separately,
    /// every flow into it), bytes/s. A per-client limit is the flow's own
    /// cap.
    pub throughput: f64,
    /// Fixed cost per flow, seconds (first-byte latency).
    pub latency: f64,
    /// NIC protocol its flows use (e.g. `ip`); `None`: the NIC's default.
    pub protocol: Option<String>,
}

/// SPOTLAB: patch 4. One direction of a node's NIC.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NicSide {
    pub total: EdgeId,
    /// Per-protocol sub-cap edges.
    pub protocols: BTreeMap<String, EdgeId>,
}

/// SPOTLAB: patch 4. A node's shared NIC: `tx` out of the node, `rx` in.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeNic {
    pub tx: NicSide,
    pub rx: NicSide,
    pub latency: f64,
    pub default_protocol: Option<String>,
    pub handoff_protocol: Option<String>,
    /// SPOTLAB: patch 15. Per-flow cap of a hand-off leaving this node
    /// over the NICs, bytes/s.
    pub handoff_flow_cap: Option<f64>,
    /// SPOTLAB: patch 8. Protocol of decode migrations leaving this node
    /// over the NICs; `None`: `handoff_protocol` (else the template route).
    pub migration_protocol: Option<String>,
}

/// SPOTLAB: patch 4. An external endpoint's edges.
#[derive(Debug, Clone)]
struct External {
    /// Flows out of it, and into it.
    egress: EdgeId,
    ingress: EdgeId,
    latency: f64,
    protocol: Option<String>,
}

pub type StoreId = usize;
pub type WorkerId = usize;
pub type VertexId = usize;

/// Physical instance node, independent of logical worker lifetimes. Hosts up
/// to `per_node` packed width-1 workers, or one stage of a PP worker.
#[derive(Debug)]
struct PhysicalNode {
    pool: usize,
    live: bool,
    workers: Vec<WorkerId>,
    pp_pool: bool,
    contributed_to_cluster_stores: bool,
}

/// Default cluster-store capacity in a topology with PP placement.
#[derive(Debug)]
struct ClusterStoreBandwidth {
    nodes: u64,
    per_node: BTreeMap<EdgeId, f64>,
}

/// One instance of a store: a capacity, an eviction policy, and byte
/// accounting. What it holds lives in the topology's [`Radix`] tree as
/// ranges per node, under this store's index.
#[derive(Debug)]
pub struct Store {
    pub name: String,
    pub scope: Scope,
    /// Node (for `Node` scope), worker (for `Gpu` scope), or zero (for the
    /// topology-wide `Cluster` scope) this instance belongs to.
    pub owner: usize,
    pub capacity_blocks: u64,
    pub vertex: VertexId,
    /// Shared throughput: the instance rate for GPU/node stores or the
    /// topology-wide aggregate rate for a cluster store.
    pub throughput_edge: Option<EdgeId>,
    /// Per-transfer cap from striping, bytes/s. This is a private edge in
    /// the flow solver rather than a shared graph edge.
    pub transfer_bandwidth: Option<f64>,
    /// Fixed cost paid by every fetch or write touching the store.
    pub latency: f64,
    pub eviction: EvictionPolicy,
    /// The store a full instance evicts into (the next tier), if any.
    pub next: Option<StoreId>,
    /// Blocks evicted for capacity.
    pub num_evictions: u64,
    /// Blocks dropped by TTL.
    pub num_expired: u64,
    /// Bytes whose write landed here.
    pub bytes_written: u64,
    /// Bytes promoted from here.
    pub bytes_read: u64,
    /// Bytes evicted or expired without ever being promoted.
    pub dead_bytes: u64,
}

/// A route through the graph: edges in order and the latency paid before
/// bytes flow.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Path {
    pub edges: Vec<EdgeId>,
    pub latency: f64,
    /// PP endpoints depend on their whole worker even if the route uses only the first NIC.
    pp_workers: [Option<WorkerId>; 2],
}

/// One worker's access to one store: the store, the path a promotion
/// from it takes into the worker's HBM, and the path a write takes out.
#[derive(Debug, Clone)]
pub struct Tier {
    /// `usize::MAX` for the virtual peer-HBM tier, which has no store.
    pub store: StoreId,
    pub kind: StoreKind,
    pub pin: bool,
    pub fetch_path: Path,
    pub write_path: Path,
}

impl Tier {
    pub fn is_peer_hbm(&self) -> bool {
        matches!(self.kind, StoreKind::PeerHbm)
    }
}

#[derive(Debug, Clone)]
enum PendingPin {
    Store {
        store: StoreId,
        id: u64,
    },
    Peer {
        worker: WorkerId,
        copies: Vec<Vec<(u64, u64)>>,
    },
}

#[derive(Debug, Clone)]
struct PendingStageFill {
    worker: WorkerId,
    request: String,
    source: StoreId,
    destination: StoreId,
    source_spans: Vec<Span>,
    entries: Vec<Span>,
}

#[derive(Debug, Clone)]
struct LandedStageFill {
    store: StoreId,
    span: Span,
    /// Set once the scheduler observes this leg before its deadline.
    accepted: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum VertexKey {
    Gpu(WorkerId),
    Switch(usize),
    Network,
    /// Store or junction: name and scope key (worker for `Gpu` scope, node
    /// for `Node` scope, zero for `Cluster` scope).
    Named(String, usize),
}

#[derive(Debug, Clone)]
struct Hop {
    to: VertexId,
    edge: EdgeId,
    latency: f64,
}

/// Why a stage submission did not start. Submission itself is the only
/// capacity check: a separate pre-check can disagree with the submit gate
/// (per-span versus whole-group need) and livelock admission on a verdict
/// the submit then refuses.
/// Ordered by severity: `Impossible` > `Blocked` > `AlreadyStaged`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum StageDenied {
    /// Every destination span is already resident or arriving; there is
    /// nothing to move. Wait for the arriving copy to land.
    AlreadyStaged,
    /// The destination store cannot take the stage without evicting
    /// pinned blocks; it fits once those clear, so retry on a later pass.
    Blocked,
    /// The stage can never start (prefix larger than the destination
    /// store, or no usable path); fall back rather than park forever.
    Impossible,
}

/// The topology's KV memory beyond HBM.
#[derive(Debug)]
pub struct MemoryGraph {
    /// The KV tree every store's ranges live in (shared with the workers'
    /// managers).
    radix: SharedRadix,
    flows: Flows,
    vertex_index: HashMap<VertexKey, VertexId>,
    adj: Vec<Vec<Hop>>,
    stores: Vec<Store>,
    /// `tiers[worker]`: that worker's tiers, closest first.
    tiers: Vec<Vec<Tier>>,
    gpu_vertex: Vec<VertexId>,
    node_of: Vec<usize>,
    pp_members: HashMap<WorkerId, Vec<usize>>,
    nodes: BTreeMap<usize, PhysicalNode>,
    dead_nic_edges: HashSet<EdgeId>,
    has_reserved_nodes: bool,
    cluster_store_bandwidth: Option<ClusterStoreBandwidth>,
    /// Hand-off core capacity between the network's ingress and egress
    /// (`DisaggTopology.kv_link_bw`).
    core_edge: Option<EdgeId>,
    handoff_paths: HashMap<(WorkerId, WorkerId), Path>,
    /// SPOTLAB: patch 8. Decode-migration routes (see [`Self::migration_path`]).
    migration_paths: HashMap<(WorkerId, WorkerId), Path>,
    /// Instantiated `(link name, from vertex)` pairs, to create node-level
    /// links once.
    made_links: HashSet<(String, VertexId)>,
    /// Per worker: when its blocks are written to its first tier, and
    /// whether HBM prefers recycling blocks a tier already holds.
    write_of: Vec<WritePolicy>,
    evict_backed_first: Vec<bool>,
    /// When a store forwards a block to the store below it: on eviction, or
    /// as soon as the block's write lands.
    backup: BackupPolicy,
    /// Whether an HBM prefix hit re-stamps the first tier's copies.
    hit_refresh: HitRefresh,
    /// Where a promotion from a lower tier is left on the way up.
    promote_fill: PromoteFill,
    /// In-flight writes: transfer id → the (destination store, span)
    /// ranges it carries that have not landed or been dropped. A batch of
    /// blocks written together moves as one transfer.
    pending_writes: HashMap<String, Vec<(StoreId, Span)>>,
    /// Demand-load stages from a lower store into the next closer store.
    /// Unlike a direct promotion these consume and populate the destination
    /// store before the request starts its final HBM load.
    pending_stage_fills: HashMap<String, PendingStageFill>,
    /// Store reads in flight, used to refresh and account only the concrete
    /// source rather than every inclusive copy of the range.
    pending_reads: HashMap<String, (StoreId, Vec<Span>)>,
    /// Store copies created by completed stage legs. Tracking whether the
    /// scheduler accepted each leg lets a timeout discard a copy that landed
    /// before another worker advanced this shared graph.
    landed_stage_fills: HashMap<String, Vec<LandedStageFill>>,
    /// Transient stage copies whose cleanup was deferred while another
    /// transfer still had the same range pinned.
    pending_buffer_cleanup: Vec<(StoreId, Span)>,
    /// Source ranges held resident until their promotion flow drains.
    pending_pins: HashMap<String, PendingPin>,
    /// Workers whose free HBM changed when a peer-source pin released.
    wake_workers: HashSet<WorkerId>,
    /// Workers removed from the topology at run time.
    retired: HashSet<WorkerId>,
    /// Stores left temporarily over capacity until the completed reader has
    /// rechecked and accounted its source.
    deferred_store_trims: HashSet<StoreId>,
    next_write_seq: u64,
    /// Promotions that had to wait for a write still arriving.
    pub write_race_waits: u64,
    /// Bytes fetched directly from a sibling worker's HBM.
    pub peer_hbm_bytes_promoted: u64,
    /// Promotions whose source no longer covered their whole landing.
    pub partial_landings: u64,
    /// SPOTLAB: patch 4. Node-shared NICs, by node; external endpoints.
    nics: BTreeMap<usize, NodeNic>,
    externals: BTreeMap<String, External>,
    /// SPOTLAB: patch 7. Deadlines of noticed workers: hand-offs leaving
    /// them are tagged with it.
    worker_deadlines: HashMap<WorkerId, f64>,
    /// SPOTLAB: PP package 4. Layer-sliced KV transfers in flight, by
    /// logical id; each leg's flow id maps to its transfer.
    kv_transfers: HashMap<String, KvTransfer>,
    /// Fast-path single-leg KV transfers in flight, submitted directly under
    /// their logical id (no `@0>0` leg flow, no `kv_leg_parent` entry).
    kv_single: HashMap<String, KvSingle>,
    kv_leg_parent: HashMap<String, String>,
    /// Logical transfers completed (last leg, or zero bytes) and not yet
    /// collected, per owner; their folded completion records.
    kv_done: HashMap<Owner, HashSet<String>>,
    kv_stats: HashMap<String, FlowStat>,
    /// Ended transfers' legs (moved bytes), until collected.
    kv_ended_legs: HashMap<String, Vec<KvLeg>>,
}


/// SPOTLAB: PP package 4 (docs/design/pp.md §6.3). What a layer-sliced KV
/// transfer between PP workers carries, which sets its flow class, NIC
/// protocol and per-leg cap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KvTransferKind {
    /// Prefill → decode hand-off: `handoff` class, owned by
    /// [`Owner::Handoff`]; each leg takes its source NIC's
    /// `handoff_protocol` and per-flow cap (`handoff_flow_cap`).
    Handoff,
    /// Context migration (decode migration, SpotServe reconfiguration):
    /// `rec` class, owned by [`Owner::Migration`]; each leg takes its source
    /// NIC's `migration_protocol` (else `handoff_protocol`), pays `setup_s`
    /// on top of the path latency and carries `cap_bytes_per_s`.
    Migration {
        setup_s: f64,
        cap_bytes_per_s: Option<f64>,
    },
}

impl KvTransferKind {
    fn owner(self) -> Owner {
        match self {
            Self::Handoff => Owner::Handoff,
            Self::Migration { .. } => Owner::Migration,
        }
    }

    fn class(self) -> FlowClass {
        match self {
            Self::Handoff => FlowClass::Handoff,
            Self::Migration { .. } => FlowClass::Rec,
        }
    }
}

/// SPOTLAB: PP package 4. One logical KV transfer between two workers whose
/// members own contiguous decoder-layer ranges: `from_layers[i]` layers on
/// `from`'s member `i` (stage order; `[L]` for a one-member worker), the same
/// for `to`. `bytes` is the logical transfer size (all layers, after any
/// prefix skip); the legs split it by layer ownership.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KvTransferSpec<'a> {
    pub from: WorkerId,
    pub from_layers: &'a [u32],
    pub to: WorkerId,
    pub to_layers: &'a [u32],
    pub bytes: u64,
    pub kind: KvTransferKind,
}

/// SPOTLAB: PP package 4. One leg of a layer-sliced KV transfer: the bytes of
/// the `layers` both `src_slot` (a member of the source) and `dst_slot` (a
/// member of the destination) own, from `src_node` to `dst_node`. `id` is the
/// leg's flow id, a stable child of the logical transfer's id.
#[derive(Debug, Clone, PartialEq)]
pub struct KvLeg {
    pub id: String,
    pub src_slot: usize,
    pub dst_slot: usize,
    pub src_node: usize,
    pub dst_node: usize,
    pub layers: u32,
    pub bytes: u64,
    /// Bytes this leg moved: `bytes` once it completed, else what it sent
    /// before a cancellation (set when the transfer ends).
    pub moved: u64,
}

/// The flow id of leg `(src slot, dst slot)` of logical transfer `id`.
pub fn kv_leg_id(id: &str, src_slot: usize, dst_slot: usize) -> String {
    format!("{id}@{src_slot}>{dst_slot}")
}

/// SPOTLAB: PP package 4. The layer-to-member plan of a transfer of `bytes`
/// from members owning `src` layers each (stage order) to members owning
/// `dst` layers each: one `(src slot, dst slot, layers, bytes)` per pair of
/// members whose contiguous layer ranges intersect, ordered by source then
/// destination slot. A leg's bytes are its layers' share of `bytes`, exactly
/// apportioned so the legs sum to `bytes` (`⌊B·b/L⌋ − ⌊B·a/L⌋` for the layer
/// range `[a, b)`; exact per-layer bytes when `L` divides `B`, as plain
/// attention KV does). Both sides must own the same number of layers.
pub fn layer_leg_plan(
    src: &[u32],
    dst: &[u32],
    bytes: u64,
) -> Result<Vec<(usize, usize, u32, u64)>, String> {
    let total: u64 = src.iter().map(|&n| u64::from(n)).sum();
    let total_dst: u64 = dst.iter().map(|&n| u64::from(n)).sum();
    if src.is_empty() || dst.is_empty() || src.contains(&0) || dst.contains(&0) {
        return Err("KV transfer plan: every member must own at least one layer".into());
    }
    if total != total_dst {
        return Err(format!(
            "KV transfer plan: source owns {total} layers, destination {total_dst}"
        ));
    }
    let at = |layer: u64| -> u64 { ((u128::from(bytes) * u128::from(layer)) / u128::from(total)) as u64 };
    let bounds = |v: &[u32]| -> Vec<u64> {
        std::iter::once(0)
            .chain(v.iter().scan(0u64, |acc, &n| {
                *acc += u64::from(n);
                Some(*acc)
            }))
            .collect()
    };
    let (sb, db) = (bounds(src), bounds(dst));
    let mut legs = Vec::new();
    for si in 0..src.len() {
        for dj in 0..dst.len() {
            let (lo, hi) = (sb[si].max(db[dj]), sb[si + 1].min(db[dj + 1]));
            if hi > lo {
                legs.push((si, dj, (hi - lo) as u32, at(hi) - at(lo)));
            }
        }
    }
    Ok(legs)
}

/// SPOTLAB: PP package 4. A layer-sliced KV transfer in flight.
#[derive(Debug, Clone)]
struct KvTransfer {
    owner: Owner,
    from: WorkerId,
    legs: Vec<KvLeg>,
    /// Legs (by index) still moving.
    left: BTreeSet<usize>,
    /// Completion records of the legs so far, folded.
    stat: Option<FlowStat>,
    /// Seconds the whole transfer would take alone at submission (its legs
    /// sharing only with each other): the folded record's `alone_s`.
    alone_s: f64,
}

/// Fast-path 1-leg KV transfer in flight (submitted directly under `id`).
#[derive(Debug, Clone)]
struct KvSingle {
    from: WorkerId,
    leg: KvLeg,
}
/// A graph shared by the topology's workers.
pub type SharedMemoryGraph = Arc<Mutex<MemoryGraph>>;

/// The id under which a worker's promotion of `request` from its tier
/// `tier` moves.
pub fn promotion_id(request: &str, tier: usize) -> String {
    format!("{request}#{tier}")
}

/// Inverse of `promotion_id`.
pub fn promotion_request(id: &str) -> &str {
    id.rsplit_once('#').map(|(r, _)| r).unwrap_or(id)
}

impl MemoryGraph {
    /// A bare graph over a tree with the given block size and KV curve.
    fn empty_with(block_size: u32, kv_bytes_at: KvBytesFn) -> Self {
        Self {
            radix: Arc::new(Mutex::new(Radix::new(block_size, kv_bytes_at))),
            flows: Flows::new(),
            vertex_index: HashMap::new(),
            adj: Vec::new(),
            stores: Vec::new(),
            tiers: Vec::new(),
            gpu_vertex: Vec::new(),
            node_of: Vec::new(),
            pp_members: HashMap::new(),
            nodes: BTreeMap::new(),
            dead_nic_edges: HashSet::new(),
            has_reserved_nodes: false,
            cluster_store_bandwidth: None,
            core_edge: None,
            handoff_paths: HashMap::new(),
            migration_paths: HashMap::new(),
            made_links: HashSet::new(),
            write_of: Vec::new(),
            evict_backed_first: Vec::new(),
            backup: BackupPolicy::default(),
            hit_refresh: HitRefresh::default(),
            promote_fill: PromoteFill::default(),
            pending_writes: HashMap::new(),
            pending_stage_fills: HashMap::new(),
            pending_reads: HashMap::new(),
            landed_stage_fills: HashMap::new(),
            pending_buffer_cleanup: Vec::new(),
            pending_pins: HashMap::new(),
            wake_workers: HashSet::new(),
            retired: HashSet::new(),
            deferred_store_trims: HashSet::new(),
            next_write_seq: 0,
            write_race_waits: 0,
            peer_hbm_bytes_promoted: 0,
            partial_landings: 0,
            nics: BTreeMap::new(),
            externals: BTreeMap::new(),
            worker_deadlines: HashMap::new(),
            kv_transfers: HashMap::new(),
            kv_single: HashMap::new(),
            kv_leg_parent: HashMap::new(),
            kv_done: HashMap::new(),
            kv_stats: HashMap::new(),
            kv_ended_legs: HashMap::new(),
        }
    }

    fn vertex(&mut self, key: VertexKey) -> VertexId {
        if let Some(&v) = self.vertex_index.get(&key) {
            return v;
        }
        let v = self.adj.len();
        self.adj.push(Vec::new());
        self.vertex_index.insert(key, v);
        v
    }

    /// One template link instance: an edge each way.
    fn link(&mut self, name: &str, a: VertexId, b: VertexId, capacity: f64, latency: f64) {
        if !self.made_links.insert((name.to_string(), a)) {
            return;
        }
        let ab = self.flows.add_edge(name.to_string(), capacity);
        let ba = self.flows.add_edge(name.to_string(), capacity);
        self.adj[a].push(Hop {
            to: b,
            edge: ab,
            latency,
        });
        self.adj[b].push(Hop {
            to: a,
            edge: ba,
            latency,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn add_store(
        &mut self,
        name: &str,
        scope: Scope,
        owner: usize,
        capacity_blocks: u64,
        throughput: Option<f64>,
        transfer_bandwidth: Option<f64>,
        latency: f64,
        eviction: EvictionPolicy,
    ) -> StoreId {
        let vertex = self.vertex(VertexKey::Named(name.to_string(), owner));
        if let Some(pos) = self.stores.iter().position(|s| s.vertex == vertex) {
            return pos;
        }
        let throughput_edge = throughput.map(|b| self.flows.add_edge(format!("{name}:store"), b));
        let rid = self
            .radix
            .lock()
            .unwrap()
            .add_store(capacity_blocks.min(u32::MAX as u64) as u32, eviction);
        debug_assert_eq!(rid, self.stores.len(), "store ids agree with the tree");
        self.stores.push(Store {
            name: name.to_string(),
            scope,
            owner,
            capacity_blocks,
            vertex,
            throughput_edge,
            transfer_bandwidth,
            latency,
            eviction,
            next: None,
            num_evictions: 0,
            num_expired: 0,
            bytes_written: 0,
            bytes_read: 0,
            dead_bytes: 0,
        });
        self.stores.len() - 1
    }

    /// Shortest hop path from `from` to `to` over the directed edges.
    fn shortest_path(&self, from: VertexId, to: VertexId) -> Option<Path> {
        if from == to {
            return Some(Path::default());
        }
        let mut prev: HashMap<VertexId, (VertexId, EdgeId, f64)> = HashMap::new();
        let mut queue = VecDeque::from([from]);
        let mut seen = HashSet::from([from]);
        while let Some(v) = queue.pop_front() {
            for h in &self.adj[v] {
                if seen.insert(h.to) {
                    prev.insert(h.to, (v, h.edge, h.latency));
                    if h.to == to {
                        let mut edges = Vec::new();
                        let mut latency = 0.0;
                        let mut cur = to;
                        while cur != from {
                            let (p, e, l) = prev[&cur];
                            edges.push(e);
                            latency += l;
                            cur = p;
                        }
                        edges.reverse();
                        return Some(Path {
                            edges,
                            latency,
                            ..Path::default()
                        });
                    }
                    queue.push_back(h.to);
                }
            }
        }
        None
    }

    /// Instantiate the topology's memory from its pools' hardware
    /// `[memory]` templates and `[memory]` selections. Workers are
    /// numbered pool by pool in `pools` order; nodes likewise (pools never
    /// share a node). `bytes_per_block` quantises store capacities;
    /// `core_bw` bounds the hand-off core (`None` = unbounded).
    pub fn build(
        pools: &[&ClusterSpec],
        block_size: u32,
        kv_bytes_at: KvBytesFn,
        core_bw: Option<f64>,
    ) -> Result<Self, String> {
        let pools: Vec<_> = pools.iter().map(|&cluster| (cluster, None)).collect();
        Self::build_with_pp(&pools, block_size, kv_bytes_at, core_bw)
    }

    /// Each configured PP pool names its physical node count per replica,
    /// including when that count is one.
    pub(crate) fn build_with_pp(
        pools: &[(&ClusterSpec, Option<u32>)],
        block_size: u32,
        kv_bytes_at: KvBytesFn,
        core_bw: Option<f64>,
    ) -> Result<Self, String> {
        let bytes_per_block = kv_bytes_at(block_size);
        let mut g = Self::empty_with(block_size, kv_bytes_at);
        g.core_edge = core_bw.map(|bw| g.flows.add_edge("core", bw));
        let has_pp = pools.iter().any(|(_, pp)| pp.is_some());
        let legacy_nodes: u64 = pools
            .iter()
            .filter(|(_, pp)| pp.is_none())
            .map(|&(cluster, _)| {
                let (workers, tp) = cluster.graph_workers();
                if has_pp {
                    let placements = workers.div_ceil(cluster.graph_workers_per_node()) as u64;
                    return placements * Self::legacy_nodes_per_placement(cluster);
                }
                if cluster.replicas_per_node.is_some() {
                    return workers.div_ceil(cluster.graph_workers_per_node()) as u64;
                }
                let gpus_per_node = cluster.hardware.gpus_per_node().max(1) as u64;
                (workers as u64 * tp as u64).div_ceil(gpus_per_node)
            })
            .sum();
        if has_pp {
            g.cluster_store_bandwidth = Some(ClusterStoreBandwidth {
                nodes: legacy_nodes,
                per_node: BTreeMap::new(),
            });
        }
        let mut node_base = 0usize;
        for (pool, &(cluster, pp)) in pools.iter().enumerate() {
            let selection = &cluster.memory;
            let policies = selection.policies();
            selection.validate(cluster.hardware.memory.as_ref())?;
            if let Some(stages) = pp {
                if stages == 0 {
                    return Err(format!("PP pool {pool} needs at least one stage"));
                }
                let tp = cluster.parallel.tp;
                let gpus = cluster.hardware.gpus_per_node();
                if tp == 0 || tp > gpus || (stages > 1 && tp != gpus) {
                    return Err(format!("PP pool {pool}: TP {tp} does not fit a stage on {gpus} GPUs"));
                }
                if cluster.parallel.dp_attention || !selection.is_empty() {
                    return Err(format!("PP pool {pool} requires HBM-only KV without DP-attention"));
                }
                let nic = cluster.hardware.memory.as_ref()
                    .and_then(|template| template.nic.as_ref())
                    .ok_or_else(|| format!("PP pool {pool} has no NIC template"))?;
                for _ in 0..cluster.num_workers {
                    let nodes: Vec<_> = (0..stages).map(|_| {
                        let node = node_base;
                        node_base += 1;
                        g.insert_node(pool, node, Some(nic), true);
                        node
                    }).collect();
                    g.attach_worker(pool, cluster, &nodes)?;
                }
                continue;
            }
            // Graph-wide policies come from the pools that have tiers; a
            // tier-less pool (a disaggregated decode pool, say) has nothing
            // to say about them.
            if !selection.tiers.is_empty() {
                g.backup = policies.backup;
                g.hit_refresh = policies.hit_refresh;
                g.promote_fill = policies.promote_fill;
            }
            // Under DP-attention every rank of a replica is its own worker
            // in the graph: one GPU, its own port into the node's stores.
            let (num_workers, _) = cluster.graph_workers();
            // Workers packed node by node. A worker wider than a node spans
            // `nodes_per_worker` nodes and pools their node-scoped stores.
            let workers_per_node = cluster.graph_workers_per_node();
            let total_nodes = g.cluster_store_bandwidth.as_ref()
                .map_or(legacy_nodes, |stores| stores.nodes)
                .max(1);
            let contributed = g.cluster_store_bandwidth.is_some();
            for i in 0..num_workers {
                let node = node_base + i / workers_per_node;
                let w = g.push_worker(cluster, node, total_nodes, bytes_per_block)?;
                g.nodes
                    .entry(node)
                    .or_insert_with(|| PhysicalNode {
                        pool,
                        live: true,
                        workers: Vec::new(),
                        pp_pool: false,
                        contributed_to_cluster_stores: contributed,
                    })
                    .workers
                    .push(w);
            }
            node_base += num_workers.div_ceil(workers_per_node).max(1);
        }
        Ok(g)
    }

    fn legacy_nodes_per_placement(cluster: &ClusterSpec) -> u64 {
        let (_, tp) = cluster.graph_workers();
        u64::from(tp.div_ceil(cluster.hardware.gpus_per_node()).max(1))
    }

    /// Add one worker of `cluster` (one graph worker: a whole replica, or
    /// one DP-attention rank) on `node`, with its GPU vertex, its stores
    /// and links from the hardware template, and its tiers. Returns its id.
    fn push_worker(
        &mut self,
        cluster: &ClusterSpec,
        node: usize,
        total_nodes: u64,
        bytes_per_block: u64,
    ) -> Result<WorkerId, String> {
        let selection = &cluster.memory;
        let policies = selection.policies();
        let (_, tp) = cluster.graph_workers();
        let nodes_per_worker = Self::legacy_nodes_per_placement(cluster);
        let w = self.push_worker_vertex(node, policies.write, policies.hbm_evict_backed_first);
        if let Some(nic) = cluster
            .hardware
            .memory
            .as_ref()
            .and_then(|t| t.nic.as_ref())
        {
            self.ensure_nic(node, nic);
        }
        if let Some(t) = cluster.hardware.memory.as_ref() {
            self.instantiate_worker(
                t,
                w,
                node,
                tp as f64,
                nodes_per_worker as f64,
                total_nodes as f64,
                bytes_per_block,
                &selection.tiers,
                &selection.capacity,
                policies.eviction,
            )?;
        }
        Ok(w)
    }

    fn push_worker_vertex(
        &mut self,
        node: usize,
        write: WritePolicy,
        evict_backed_first: bool,
    ) -> WorkerId {
        let w = self.gpu_vertex.len();
        self.node_of.push(node);
        let gv = self.vertex(VertexKey::Gpu(w));
        self.gpu_vertex.push(gv);
        self.tiers.push(Vec::new());
        self.write_of.push(write);
        self.evict_backed_first.push(evict_backed_first);
        w
    }

    /// Validate all stages before changing graph workers or node occupancy.
    pub(crate) fn validate_pp_placement(
        &self,
        pool: usize,
        stages: u32,
        nodes: &[usize],
    ) -> Result<(), String> {
        if nodes.len() != stages as usize {
            return Err(format!("PP pool {pool} needs {stages} member nodes, got {}", nodes.len()));
        }
        let mut seen = HashSet::with_capacity(nodes.len());
        for &node in nodes {
            if !seen.insert(node) {
                return Err(format!("duplicate PP member node {node}"));
            }
            let entry = self
                .nodes
                .get(&node)
                .filter(|e| e.pp_pool)
                .ok_or_else(|| format!("node {node} is not a PP node"))?;
            if entry.pool != pool {
                return Err(format!("node {node} belongs to pool {}, not pool {pool}", entry.pool));
            }
            self.check_node_live(node)?;
            if !entry.workers.is_empty() {
                return Err(format!("node {node} has no free PP stage GPU slots"));
            }
        }
        Ok(())
    }

    /// Attach a worker across `nodes` (len 1 for `W = 1`, packed up to
    /// `cluster.graph_workers_per_node()`; len `P` for PP). Validates every
    /// node before mutating the graph. Returns the allocated `WorkerId`
    /// (leader rank when DP-attention allocates `ranks` graph workers).
    pub fn attach_worker(
        &mut self,
        pool: usize,
        cluster: &ClusterSpec,
        nodes: &[usize],
    ) -> Result<WorkerId, String> {
        if nodes.is_empty() {
            return Err(format!("pool {pool}: attach_worker requires at least one node"));
        }
        let mut seen = HashSet::with_capacity(nodes.len());
        for &node in nodes {
            if !seen.insert(node) {
                return Err(format!("duplicate member node {node}"));
            }
            let entry = self
                .nodes
                .get(&node)
                .ok_or_else(|| format!("node {node} is not a reserved node"))?;
            if entry.pool != pool {
                return Err(format!(
                    "node {node} belongs to pool {}, not pool {pool}",
                    entry.pool
                ));
            }
            self.check_node_live(node)?;
        }
        if nodes.len() > 1 {
            if cluster.parallel.dp_attention || !cluster.memory.is_empty() {
                return Err(format!(
                    "pool {pool}: multi-node worker requires HBM-only KV without DP-attention"
                ));
            }
            for &node in nodes {
                if !self.nodes[&node].workers.is_empty() {
                    return Err(format!("node {node} has no free PP stage GPU slots"));
                }
            }
            return Ok(self.attach_hbm_worker_unchecked(cluster, nodes));
        }
        let node = nodes[0];
        let ranks = cluster.kv_ranks().max(1) as usize;
        let per_node = cluster.graph_workers_per_node();
        let entry = &self.nodes[&node];
        if entry.workers.len() + ranks > per_node {
            return Err(format!(
                "node {node} has {} free worker slots, the replica needs {ranks}",
                per_node.saturating_sub(entry.workers.len())
            ));
        }
        if entry.pp_pool {
            if cluster.parallel.dp_attention || !cluster.memory.is_empty() {
                return Err(format!(
                    "PP pool {pool} requires HBM-only KV without DP-attention"
                ));
            }
            return Ok(self.attach_hbm_worker_unchecked(cluster, nodes));
        }
        cluster.memory.validate(cluster.hardware.memory.as_ref())?;
        let mut leader = None;
        for _ in 0..ranks {
            let w = self.add_worker(cluster, node)?;
            leader.get_or_insert(w);
        }
        Ok(leader.expect("ranks >= 1"))
    }

    fn attach_hbm_worker_unchecked(&mut self, cluster: &ClusterSpec, nodes: &[usize]) -> WorkerId {
        let policies = cluster.memory.policies();
        let w = self.push_worker_vertex(nodes[0], policies.write, policies.hbm_evict_backed_first);
        let mut new_nodes = 0u64;
        let track_cluster = self.cluster_store_bandwidth.is_some();
        for node in nodes {
            let entry = self.nodes.get_mut(node).unwrap();
            entry.workers.push(w);
            if track_cluster && !entry.contributed_to_cluster_stores {
                entry.contributed_to_cluster_stores = true;
                new_nodes += 1;
            }
        }
        self.pp_members.insert(w, nodes.to_vec());
        // A physical member contributes from its first attachment until it ends.
        if new_nodes != 0 {
            let cur = self.cluster_store_bandwidth.as_ref().unwrap().nodes;
            self.set_cluster_store_nodes(cur + new_nodes);
        }
        w
    }

    /// Deprecated alias for [`Self::attach_worker`].
    #[allow(dead_code)]
    #[deprecated(note = "use MemoryGraph::attach_worker")]
    pub(crate) fn attach_pp_worker(&mut self, cluster: &ClusterSpec, nodes: &[usize]) -> WorkerId {
        self.attach_hbm_worker_unchecked(cluster, nodes)
    }

    fn set_cluster_store_nodes(&mut self, nodes: u64) {
        let stores = self.cluster_store_bandwidth.as_mut().unwrap();
        stores.nodes = nodes;
        for (&edge, &bandwidth) in &stores.per_node {
            self.flows.set_capacity(edge, nodes as f64 * bandwidth);
        }
    }

    /// Add a worker of `cluster` to the built topology at run time, on
    /// `node`: a node of its own pool with a free GPU, or
    /// [`Self::next_node`] for a fresh one. Its same-node siblings see it
    /// through their peer-HBM tiers from now on. A fresh node widens every
    /// cluster store whose aggregate is the default `nodes × bandwidth`,
    /// as a topology built with that node would have. Returns its id.
    pub fn add_worker(&mut self, cluster: &ClusterSpec, node: usize) -> Result<WorkerId, String> {
        self.check_node_live(node)?;
        cluster.memory.validate(cluster.hardware.memory.as_ref())?;
        let bytes_per_block = {
            let r = self.radix.lock().unwrap();
            r.kv_bytes_for_tokens(r.block_size())
        };
        if let Some(stores) = &self.cluster_store_bandwidth {
            let fresh = !self.node_of.contains(&node);
            let new_nodes = if fresh { Self::legacy_nodes_per_placement(cluster) } else { 0 };
            let total_nodes = stores.nodes + new_nodes;
            let w = self.push_worker(cluster, node, total_nodes, bytes_per_block)?;
            if let Some(entry) = self.nodes.get_mut(&node) {
                entry.workers.push(w);
                if fresh {
                    entry.contributed_to_cluster_stores = true;
                }
            }
            self.refresh_peer_tiers(node, w);
            if fresh {
                self.set_cluster_store_nodes(total_nodes);
            }
            return Ok(w);
        }
        let (fresh, total_nodes) = if self.has_reserved_nodes {
            // Only nodes with workers contribute to a new cluster store.
            let mut nodes: HashSet<_> = self.node_of.iter().copied().collect();
            let fresh = nodes.insert(node);
            (fresh, nodes.len() as u64)
        } else {
            let next_node = self.next_node();
            (node >= next_node, next_node.max(node + 1) as u64)
        };
        let stores_before = self.stores.len();
        let w = self.push_worker(cluster, node, total_nodes, bytes_per_block)?;
        if let Some(entry) = self.nodes.get_mut(&node) {
            entry.workers.push(w);
        }
        self.refresh_peer_tiers(node, w);
        if let (true, Some(t)) = (fresh, cluster.hardware.memory.as_ref()) {
            // In a graph with reservations, newly created stores already
            // include this node. Keep the legacy widening for other graphs.
            let stores_to_widen = if self.has_reserved_nodes {
                &self.stores[..stores_before]
            } else {
                &self.stores[..]
            };
            for st in &t.stores {
                let (Scope::Cluster, None, Some(bandwidth)) =
                    (st.per, st.aggregate_bandwidth, st.bandwidth)
                else {
                    continue;
                };
                let vertex = self
                    .vertex_index
                    .get(&VertexKey::Named(st.name.clone(), 0))
                    .copied();
                let edge = stores_to_widen
                    .iter()
                    .find(|s| Some(s.vertex) == vertex)
                    .and_then(|s| s.throughput_edge);
                if let Some(edge) = edge {
                    self.flows.widen(edge, bandwidth);
                }
            }
        }
        Ok(w)
    }

    /// Retire worker `w`: its HBM leaves the tree, and siblings stop seeing
    /// it as a peer-HBM source. Its transfers still in flight drain
    /// unobserved; stores keep what it wrote.
    pub fn retire_worker(&mut self, w: WorkerId) {
        if !self.retired.insert(w) {
            return;
        }
        {
            let mut r = self.radix.lock().unwrap();
            if r.has_worker(w) {
                r.retire_worker(w);
            }
        }
        self.wake_workers.remove(&w);
        if let Some(nodes) = self.pp_members.get(&w) {
            for node in nodes {
                if let Some(entry) = self.nodes.get_mut(node) {
                    entry.workers.retain(|&id| id != w);
                }
            }
            return;
        }
        if let Some(&node) = self.node_of.get(w) {
            if let Some(entry) = self.nodes.get_mut(&node) {
                entry.workers.retain(|&id| id != w);
            }
            self.refresh_peer_tiers(node, w);
        }
    }

    /// The next unallocated node index, including nodes reserved for their NIC.
    pub fn next_node(&self) -> usize {
        let last_nic = self.nics.last_key_value().map(|(&node, _)| node);
        let last_managed = self.nodes.last_key_value().map(|(&node, _)| node);
        self.node_of
            .iter()
            .copied()
            .max()
            .max(last_nic)
            .max(last_managed)
            .map_or(0, |n| n + 1)
    }

    fn insert_node(
        &mut self,
        pool: usize,
        node: usize,
        nic: Option<&NicTemplate>,
        pp_pool: bool,
    ) {
        if let Some(template) = nic {
            self.ensure_nic(node, template);
        }
        self.nodes.insert(
            node,
            PhysicalNode {
                pool,
                live: true,
                workers: Vec::new(),
                pp_pool,
                contributed_to_cluster_stores: false,
            },
        );
    }

    /// Reserve one node per physical instance of `pool` with its shared NIC
    /// (replaces `reserve_pp_node` + `add_nic_node`).
    pub fn reserve_node(&mut self, pool: usize, nic: &NicTemplate) -> usize {
        let node = self.next_node();
        self.insert_node(pool, node, Some(nic), false);
        self.has_reserved_nodes = true;
        node
    }

    /// End a physical instance's node after retiring every worker attached to
    /// it. Retains the node ID and NIC edges for read-only estimates while
    /// rejecting new placement, routes, flow submission, and capacity updates.
    pub fn end_node(&mut self, node: usize) -> Result<(), String> {
        let entry = self
            .nodes
            .get_mut(&node)
            .ok_or_else(|| format!("node {node} is not a managed node"))?;
        if !entry.workers.is_empty() {
            return Err(format!(
                "retire every worker on node {node} before ending the node"
            ));
        }
        entry.live = false;
        if std::mem::take(&mut entry.contributed_to_cluster_stores) {
            if let Some(stores) = self.cluster_store_bandwidth.as_ref() {
                let nodes = stores.nodes;
                self.set_cluster_store_nodes(nodes.saturating_sub(1));
            }
        }
        if let Some(nic) = self.nics.get(&node) {
            for side in [&nic.tx, &nic.rx] {
                self.dead_nic_edges.insert(side.total);
                self.dead_nic_edges.extend(side.protocols.values().copied());
            }
        }
        Ok(())
    }

    /// Whether managed physical `node` is live (`None` for unmanaged nodes).
    pub fn node_live(&self, node: usize) -> Option<bool> {
        self.nodes.get(&node).map(|entry| entry.live)
    }

    /// Deprecated alias for [`Self::reserve_node`].
    #[allow(dead_code)]
    #[deprecated(note = "use MemoryGraph::reserve_node")]
    pub(crate) fn add_nic_node(&mut self, template: &NicTemplate) -> usize {
        let node = self.next_node();
        self.ensure_nic(node, template);
        self.has_reserved_nodes = true;
        node
    }

    /// Deprecated alias for [`Self::reserve_node`].
    #[deprecated(note = "use MemoryGraph::reserve_node")]
    pub(crate) fn reserve_pp_node(&mut self, pool: usize, template: &NicTemplate) -> usize {
        let node = self.next_node();
        self.insert_node(pool, node, Some(template), true);
        node
    }

    /// Deprecated alias for [`Self::node_live`] (PP-managed nodes only).
    #[deprecated(note = "use MemoryGraph::node_live")]
    pub fn pp_node_live(&self, node: usize) -> Option<bool> {
        self.nodes.get(&node).filter(|e| e.pp_pool).map(|entry| entry.live)
    }

    /// Deprecated alias for [`Self::end_node`].
    #[deprecated(note = "use MemoryGraph::end_node")]
    pub(crate) fn end_pp_node(&mut self, node: usize) -> Result<(), String> {
        if !self.nodes.get(&node).is_some_and(|e| e.pp_pool) {
            return Err(format!("node {node} is not a PP node"));
        }
        self.end_node(node)
    }

    fn check_node_live(&self, node: usize) -> Result<(), String> {
        if self.node_live(node) == Some(false) {
            return Err(format!("node {node} is dead"));
        }
        Ok(())
    }

    /// Re-read the peer-HBM lookup tiers of every live worker on `node`
    /// other than `changed`, after `changed` joined or left it.
    fn refresh_peer_tiers(&mut self, node: usize, changed: WorkerId) {
        let siblings: Vec<WorkerId> = (0..self.node_of.len())
            .filter(|&w| w != changed && self.node_of[w] == node && !self.retired.contains(&w))
            .collect();
        let mut r = self.radix.lock().unwrap();
        for w in siblings {
            if r.has_worker(w) && self.tiers[w].iter().any(Tier::is_peer_hbm) {
                r.set_worker_lookup_tiers(w, self.radix_tiers_of(w));
            }
        }
    }

    /// Abandon `request`'s hand-off transfer (its decoder or its source
    /// is gone).
    pub fn cancel_handoff(&mut self, request: &str) {
        // SPOTLAB: PP package 4. A layer-sliced hand-off cancels every leg.
        if self.cancel_kv_transfer(request).is_some() {
            return;
        }
        self.flows.cancel(request);
    }

    #[allow(clippy::too_many_arguments)]
    fn instantiate_worker(
        &mut self,
        t: &MemoryTemplate,
        w: WorkerId,
        node: usize,
        gpu_mult: f64,
        node_mult: f64,
        total_nodes: f64,
        bytes_per_block: u64,
        tiers: &[String],
        capacity: &std::collections::BTreeMap<String, f64>,
        eviction: EvictionPolicy,
    ) -> Result<(), String> {
        let gv = self.gpu_vertex[w];
        // Endpoint → (vertex, instance multiplicity) for this worker.
        let resolve = |g: &mut Self, name: &str| -> Result<(VertexId, f64), String> {
            Ok(match name {
                "gpu" => (gv, gpu_mult),
                "switch" => (g.vertex(VertexKey::Switch(node)), 1.0),
                "network" => (g.vertex(VertexKey::Network), 1.0),
                other => {
                    let scope = t
                        .store(other)
                        .map(|s| s.per)
                        .or_else(|| t.junction(other).map(|j| j.per))
                        .ok_or_else(|| format!("[memory] unknown endpoint `{other}`"))?;
                    match scope {
                        Scope::Gpu => (g.vertex(VertexKey::Named(other.to_string(), w)), gpu_mult),
                        Scope::Node => (
                            g.vertex(VertexKey::Named(other.to_string(), node)),
                            node_mult,
                        ),
                        Scope::Cluster => (g.vertex(VertexKey::Named(other.to_string(), 0)), 1.0),
                    }
                }
            })
        };
        // Stores: every one the template declares, capacity from the
        // selection's override or the template.
        for st in &t.stores {
            // A shipped cluster store is an opt-in example. Leaving it out
            // of `tiers` must not add zero-use stores or edges to existing
            // simulations and their summaries.
            if matches!(st.kind, StoreKind::PeerHbm)
                || (st.per == Scope::Cluster && !tiers.iter().any(|name| name == &st.name))
            {
                continue;
            }
            let cap_bytes = capacity.get(&st.name).copied().unwrap_or(st.capacity);
            let per_instance = (cap_bytes / bytes_per_block.max(1) as f64).floor() as u64;
            let (owner, mult, throughput, transfer_bandwidth) = match st.per {
                Scope::Gpu => (w, gpu_mult, st.bandwidth.map(|b| b * gpu_mult), None),
                Scope::Node => (node, node_mult, st.bandwidth.map(|b| b * node_mult), None),
                Scope::Cluster => (
                    0,
                    1.0,
                    st.aggregate_bandwidth
                        .or_else(|| st.bandwidth.map(|b| b * total_nodes)),
                    st.bandwidth.map(|b| b * st.stripe as f64),
                ),
            };
            let stores_before = self.stores.len();
            let store = self.add_store(
                &st.name,
                st.per,
                owner,
                (per_instance as f64 * mult) as u64,
                throughput,
                transfer_bandwidth,
                st.latency,
                eviction,
            );
            if store == stores_before {
                if let (Some(stores), Scope::Cluster, None, Some(bandwidth), Some(edge)) = (
                    &mut self.cluster_store_bandwidth,
                    st.per,
                    st.aggregate_bandwidth,
                    st.bandwidth,
                    self.stores[store].throughput_edge,
                ) {
                    stores.per_node.insert(edge, bandwidth);
                }
            }
        }
        // Links: one instance per instance of `from` in this worker's scope.
        for l in &t.links {
            let inactive_cluster_store = |endpoint: &str| {
                t.store(endpoint).is_some_and(|s| {
                    s.per == Scope::Cluster && !tiers.iter().any(|name| name == endpoint)
                })
            };
            if inactive_cluster_store(&l.from) || inactive_cluster_store(&l.to) {
                continue;
            }
            let (a, mult) = resolve(self, &l.from)?;
            let (b, _) = resolve(self, &l.to)?;
            self.link(&l.name, a, b, l.bandwidth * mult, l.latency);
        }
        // Tiers, closest first, with the promotion path from each and the
        // write path into each; each store's `next` is its successor.
        let mut prev: Option<StoreId> = None;
        for name in tiers {
            let template_store = t
                .store(name)
                .ok_or_else(|| format!("[memory] tier `{name}` has no template entry"))?;
            if matches!(template_store.kind, StoreKind::PeerHbm) {
                self.tiers[w].push(Tier {
                    store: StoreId::MAX,
                    kind: StoreKind::PeerHbm,
                    pin: template_store.pins_fetches(),
                    fetch_path: Path::default(),
                    write_path: Path::default(),
                });
                continue;
            }
            let (sv, _) = resolve(self, name)?;
            let store = self
                .stores
                .iter()
                .position(|s| s.vertex == sv)
                .ok_or_else(|| format!("[memory] tier `{name}` has no store instance"))?;
            let mut fetch = self.shortest_path(sv, gv).ok_or_else(|| {
                format!("[memory] tier `{name}` is not reachable from worker {w}'s gpu")
            })?;
            let mut write = self.shortest_path(gv, sv).ok_or_else(|| {
                format!("[memory] worker {w}'s gpu cannot reach tier `{name}` to write")
            })?;
            if let Some(e) = self.stores[store].throughput_edge {
                fetch.edges.insert(0, e);
                write.edges.push(e);
            }
            fetch.latency += self.stores[store].latency;
            write.latency += self.stores[store].latency;
            if let Some(p) = prev {
                if self.stores[p].next.is_none() && p != store {
                    self.stores[p].next = Some(store);
                }
            }
            prev = Some(store);
            self.tiers[w].push(Tier {
                store,
                kind: StoreKind::Store,
                pin: template_store.pins_fetches(),
                fetch_path: fetch,
                write_path: write,
            });
        }
        Ok(())
    }

    /// A graph of `num_workers` workers on one node with the given tiers,
    /// closest first, each `(name, capacity_blocks, bandwidth, per)`: a
    /// `Gpu` store is private per worker, a `Node` store shared by all;
    /// every worker has its own link to each store. For tests and the
    /// hierarchy example. `Cluster` behaves like one topology-wide store.
    pub fn simple(num_workers: usize, tiers: &[(&str, u64, f64, Scope)]) -> Self {
        Self::simple_with(num_workers, tiers, 1, Arc::new(|t| t as u64))
    }

    /// `simple` over a tree with the given block size and KV curve.
    pub fn simple_with(
        num_workers: usize,
        tiers: &[(&str, u64, f64, Scope)],
        block_size: u32,
        kv_bytes_at: KvBytesFn,
    ) -> Self {
        let mut g = Self::empty_with(block_size, kv_bytes_at);
        for w in 0..num_workers {
            let gv = g.vertex(VertexKey::Gpu(w));
            g.gpu_vertex.push(gv);
            g.node_of.push(0);
            g.tiers.push(Vec::new());
            g.write_of.push(WritePolicy::default());
            g.evict_backed_first.push(false);
        }
        let mut prev: Vec<Option<StoreId>> = vec![None; num_workers];
        for &(name, capacity_blocks, bandwidth, per) in tiers {
            #[allow(clippy::needless_range_loop)]
            for w in 0..num_workers {
                let owner = match per {
                    Scope::Gpu => w,
                    Scope::Node => 0,
                    Scope::Cluster => 0,
                };
                let store = g.add_store(
                    name,
                    per,
                    owner,
                    capacity_blocks,
                    None,
                    None,
                    0.0,
                    EvictionPolicy::default(),
                );
                let sv = g.stores[store].vertex;
                let gv = g.gpu_vertex[w];
                g.link(&format!("{name}:link:{w}"), gv, sv, bandwidth, 0.0);
                let fetch = g.shortest_path(sv, gv).unwrap();
                let write = g.shortest_path(gv, sv).unwrap();
                if let Some(p) = prev[w] {
                    if g.stores[p].next.is_none() && p != store {
                        g.stores[p].next = Some(store);
                    }
                }
                prev[w] = Some(store);
                g.tiers[w].push(Tier {
                    store,
                    kind: StoreKind::Store,
                    pin: false,
                    fetch_path: fetch,
                    write_path: write,
                });
            }
        }
        g
    }

    /// Set every worker's write policy and every store's eviction policy
    /// (tests and examples; configs set them through `[memory]`).
    pub fn with_policies(mut self, write: WritePolicy, eviction: EvictionPolicy) -> Self {
        self.write_of.fill(write);
        let mut r = self.radix.lock().unwrap();
        for (i, st) in self.stores.iter_mut().enumerate() {
            st.eviction = eviction;
            r.set_store_eviction(i, eviction);
        }
        drop(r);
        self
    }

    /// Set when stores forward blocks to the store below (tests and examples).
    pub fn with_backup(mut self, backup: BackupPolicy) -> Self {
        self.backup = backup;
        self
    }

    /// Set whether HBM hits re-stamp the first tier (tests and examples).
    pub fn with_hit_refresh(mut self, hit_refresh: HitRefresh) -> Self {
        self.hit_refresh = hit_refresh;
        self
    }

    /// Set where promotions are left on the way up (tests and examples).
    pub fn with_promote_fill(mut self, promote_fill: PromoteFill) -> Self {
        self.promote_fill = promote_fill;
        self
    }

    /// Set every worker's HBM recycling preference (tests and examples).
    pub fn with_hbm_evict_backed_first(mut self, on: bool) -> Self {
        self.evict_backed_first.fill(on);
        self
    }

    pub fn write_policy(&self, worker: WorkerId) -> WritePolicy {
        self.write_of.get(worker).copied().unwrap_or_default()
    }

    pub fn evict_backed_first(&self, worker: WorkerId) -> bool {
        self.evict_backed_first
            .get(worker)
            .copied()
            .unwrap_or(false)
    }

    /// Private per-worker tiers (see `simple`).
    pub fn private(num_workers: usize, tiers: &[(&str, u64, f64)]) -> Self {
        let spec: Vec<_> = tiers
            .iter()
            .map(|&(n, c, b)| (n, c, b, Scope::Gpu))
            .collect();
        Self::simple(num_workers, &spec)
    }

    /// Private per-worker tiers over a tree with the given block size and
    /// KV curve (what a manager's `with_private_tiers` builds).
    pub fn private_with(
        num_workers: usize,
        tiers: &[(&str, u64, f64)],
        block_size: u32,
        kv_bytes_at: KvBytesFn,
    ) -> Self {
        let spec: Vec<_> = tiers
            .iter()
            .map(|&(n, c, b)| (n, c, b, Scope::Gpu))
            .collect();
        Self::simple_with(num_workers, &spec, block_size, kv_bytes_at)
    }

    /// The KV tree.
    pub fn radix(&self) -> SharedRadix {
        self.radix.clone()
    }

    /// The store ids of `worker`'s tiers, closest first (indices into the
    /// tree's stores, equal to indices into `stores()`).
    pub fn store_ids_of(&self, worker: WorkerId) -> Vec<StoreId> {
        self.tiers
            .get(worker)
            .map(|ts| {
                ts.iter()
                    .filter(|t| !t.is_peer_hbm())
                    .map(|t| t.store)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The radix lookup tiers of `worker`, including the sibling workers
    /// visible through a node-local peer-HBM entry.
    pub fn radix_tiers_of(&self, worker: WorkerId) -> Vec<RadixTier> {
        self.tiers[worker]
            .iter()
            .map(|t| {
                if t.is_peer_hbm() {
                    RadixTier::PeerHbm(
                        self.node_of
                            .iter()
                            .enumerate()
                            .filter(|&(w, &node)| {
                                w != worker
                                    && node == self.node_of[worker]
                                    && !self.retired.contains(&w)
                            })
                            .map(|(w, _)| w)
                            .collect(),
                    )
                } else {
                    RadixTier::Store(t.store)
                }
            })
            .collect()
    }

    /// Node-shared tiers (see `simple`).
    pub fn shared(num_workers: usize, tiers: &[(&str, u64, f64)]) -> Self {
        let spec: Vec<_> = tiers
            .iter()
            .map(|&(n, c, b)| (n, c, b, Scope::Node))
            .collect();
        Self::simple(num_workers, &spec)
    }

    pub fn shared_handle(self) -> SharedMemoryGraph {
        Arc::new(Mutex::new(self))
    }

    pub fn num_workers(&self) -> usize {
        self.tiers.len()
    }

    pub fn num_tiers(&self, worker: WorkerId) -> usize {
        self.tiers.get(worker).map_or(0, |t| t.len())
    }

    pub fn stores(&self) -> &[Store] {
        &self.stores
    }

    pub fn tiers(&self, worker: WorkerId) -> &[Tier] {
        &self.tiers[worker]
    }

    pub fn node_of(&self, worker: WorkerId) -> usize {
        self.node_of[worker]
    }

    /// Physical nodes in stage order, retained for historical worker IDs.
    /// Legacy workers expose their existing representative node only.
    pub fn member_nodes(&self, worker: WorkerId) -> Option<&[usize]> {
        if let Some(nodes) = self.pp_members.get(&worker) {
            return Some(nodes);
        }
        self.node_of.get(worker).map(std::slice::from_ref)
    }

    pub fn flows(&self) -> &Flows {
        &self.flows
    }

    /// Which of `worker`'s tiers holds any of `span` (index into
    /// `tiers(worker)`), the closest first.
    pub fn tier_holding(&self, worker: WorkerId, span: Span) -> Option<usize> {
        let r = self.radix.lock().unwrap();
        self.tiers[worker].iter().position(|t| {
            if t.is_peer_hbm() {
                self.node_of.iter().enumerate().any(|(w, &node)| {
                    w != worker
                        && node == self.node_of[worker]
                        && r.source_prefix(TierSource::PeerHbm(w), span) > 0
                })
            } else {
                r.store_holds(t.store, span)
            }
        })
    }

    /// Whether any of `worker`'s tiers holds any of `span`.
    pub fn holds(&self, worker: WorkerId, span: Span) -> bool {
        self.tier_holding(worker, span).is_some()
    }

    /// Whether any of `worker`'s tiers holds the block of `hash` (scans
    /// the tree; tests and diagnostics).
    pub fn holds_hash(&self, worker: WorkerId, hash: u64) -> bool {
        let span = self.radix.lock().unwrap().span_of_hash(hash);
        span.is_some_and(|sp| self.holds(worker, sp))
    }

    /// Whether some tier of `worker` holds `span` (resident or arriving):
    /// its HBM blocks can be dropped without a write.
    pub fn is_backed(&self, worker: WorkerId, span: Span) -> bool {
        self.holds(worker, span)
    }

    /// Fresh blocks written into `worker`'s HBM in one allocation: under
    /// `write_through` they go to the first tier as one transfer.
    pub fn produced_batch(&mut self, worker: WorkerId, spans: &[Span]) {
        if matches!(self.write_policy(worker), WritePolicy::WriteThrough {}) {
            let items: Vec<(Span, Option<f64>)> = spans.iter().map(|&s| (s, None)).collect();
            self.write_batch(worker, &items);
        }
    }

    /// HBM hits of one allocation (`(span, hits so far)`): under
    /// `selective` those on their `min_hits`-th hit go to the first tier
    /// as one transfer.
    pub fn hit_batch(&mut self, worker: WorkerId, items: &[(Span, u32)]) {
        if self.hit_refresh == HitRefresh::FirstTier && !items.is_empty() {
            if let Some(first) = self.tiers[worker].iter().find(|t| !t.is_peer_hbm()) {
                let store = first.store;
                let now = self.flows.now();
                let spans: Vec<Span> = items.iter().map(|&(s, _)| s).collect();
                self.radix.lock().unwrap().store_touched(store, &spans, now);
            }
        }
        if let WritePolicy::Selective { min_hits } = self.write_policy(worker) {
            let n = min_hits.max(1);
            let batch: Vec<(Span, Option<f64>)> = items
                .iter()
                .filter(|&&(_, hits)| hits == n)
                .map(|&(s, _)| (s, None))
                .collect();
            self.write_batch(worker, &batch);
        }
    }

    /// Regions recycled from `worker`'s HBM in one allocation; the ones the
    /// write policy keeps go to the first tier as one transfer. Under
    /// `write_back` every region is written; under `live` only those whose
    /// session announced a re-entry; under the other policies unbacked
    /// regions are dropped.
    pub fn demote_batch(&mut self, worker: WorkerId, items: &[HbmEvicted]) {
        let batch: Vec<(Span, Option<f64>)> = match self.write_policy(worker) {
            WritePolicy::WriteBack {} => items.iter().map(|e| (e.span, e.next_arrival)).collect(),
            WritePolicy::Live {} => items
                .iter()
                .filter(|e| e.next_arrival.is_some())
                .map(|e| (e.span, e.next_arrival))
                .collect(),
            _ => Vec::new(),
        };
        self.write_batch(worker, &batch);
    }

    /// One recycled region (see `demote_batch`).
    pub fn demote(&mut self, worker: WorkerId, span: Span, next_arrival: Option<f64>) {
        self.demote_batch(worker, &[HbmEvicted { span, next_arrival }]);
    }

    /// Write `span` from `worker`'s GPU into its first tier (see
    /// `write_batch`).
    pub fn write(&mut self, worker: WorkerId, span: Span, next_arrival: Option<f64>) {
        self.write_batch(worker, &[(span, next_arrival)]);
    }

    /// Write a batch of regions from `worker`'s GPU into its first tier as
    /// one transfer, skipping what any tier already holds. Every range is
    /// arriving until the transfer lands.
    pub fn write_batch(&mut self, worker: WorkerId, items: &[(Span, Option<f64>)]) {
        if items.is_empty() {
            return;
        }
        let now = self.flows.now();
        let Some(tier) = self.tiers[worker].iter().find(|t| !t.is_peer_hbm()) else {
            return;
        };
        let (store, path) = (tier.store, tier.write_path.clone());
        let transfer_bandwidth = self.stores[store].transfer_bandwidth;
        let id = format!("w:{worker}:{store}:{}", self.next_write_seq);
        self.next_write_seq += 1;
        let mut total = 0u64;
        let mut entries: Vec<(StoreId, Span)> = Vec::new();
        let mut evicted = Vec::new();
        {
            let mut r = self.radix.lock().unwrap();
            let all_tiers: Vec<StoreId> = self.tiers[worker]
                .iter()
                .filter(|t| !t.is_peer_hbm())
                .map(|t| t.store)
                .collect();
            for &(span, _) in items {
                // Skip what any tier already holds; write the rest.
                let mut missing = vec![span];
                for &s in &all_tiers {
                    missing = missing
                        .into_iter()
                        .flat_map(|m| r.store_missing(s, m))
                        .collect();
                }
                for m in missing {
                    if m.is_empty() {
                        continue;
                    }
                    total += r.span_bytes(m);
                    entries.push((store, m));
                    evicted.extend(r.store_insert(store, m, Some(id.clone()), now));
                }
            }
        }
        if entries.is_empty() {
            return;
        }
        self.pending_writes.insert(id.clone(), entries);
        self.flows.submit_capped(
            id,
            Owner::Write,
            path.edges,
            total,
            path.latency,
            transfer_bandwidth,
            now,
        );
        self.cascade_batch(store, evicted);
    }

    /// An arriving range of write `id` was dropped (evicted, expired or
    /// removed) before landing: the transfer keeps moving for the rest of
    /// its batch and is cancelled once none remain.
    fn drop_pending(&mut self, id: &str, store: StoreId, span: Span) {
        let write_empty = match self.pending_writes.get_mut(id) {
            Some(v) => {
                v.retain(|&(s, sp)| {
                    !(s == store
                        && sp.node == span.node
                        && sp.start < span.end
                        && span.start < sp.end)
                });
                v.is_empty()
            }
            None => false,
        };
        if write_empty {
            self.pending_writes.remove(id);
            self.flows.cancel(id);
        }
        if let Some(fill) = self.pending_stage_fills.get_mut(id) {
            if fill.destination != store {
                return;
            }
            fill.entries
                .retain(|sp| !(sp.node == span.node && sp.start < span.end && span.start < sp.end));
        }
    }

    /// Put `span` straight into `worker`'s tier `tier` as resident
    /// (pre-warming a store; evicts like a landing write would).
    pub fn plant(&mut self, worker: WorkerId, tier: usize, span: Span) {
        let now = self.flows.now();
        let store = self.tiers[worker][tier].store;
        let evicted = self
            .radix
            .lock()
            .unwrap()
            .store_insert(store, span, None, now);
        self.cascade_batch(store, evicted);
    }

    /// Account for regions `store` evicted; those going to the next tier
    /// move as one store → store transfer.
    fn cascade_batch(&mut self, store: StoreId, evicted: Vec<TierEvicted>) {
        if evicted.is_empty() {
            return;
        }
        let next = self.stores[store].next;
        let mut moving: Vec<TierEvicted> = Vec::new();
        let nodes: Vec<NodeId> = evicted.iter().map(|e| e.span.node).collect();
        for e in evicted {
            self.stores[store].num_evictions += e.span.len() as u64;
            self.stores[store].dead_bytes += e.dead_bytes;
            if let Some(id) = &e.write_id {
                self.drop_pending(&id.clone(), store, e.span);
            }
            if next.is_some() {
                moving.push(e);
            }
        }
        let (Some(next), false) = (next, moving.is_empty()) else {
            let mut r = self.radix.lock().unwrap();
            for n in nodes {
                r.prune_if_empty(n);
            }
            return;
        };
        let spans: Vec<Span> = moving.iter().map(|e| e.span).collect();
        self.forward_batch(store, next, &spans);
        let mut r = self.radix.lock().unwrap();
        for n in nodes {
            r.prune_if_empty(n);
        }
    }

    /// Copy `spans` (held by `store`, or just evicted from it) into `next`
    /// as one store → store transfer, skipping what `next` already holds;
    /// `next`'s own evictions cascade on.
    fn forward_batch(&mut self, store: StoreId, next: StoreId, spans: &[Span]) {
        let now = self.flows.now();
        let mut path = match self.shortest_path(self.stores[store].vertex, self.stores[next].vertex)
        {
            Some(p) => p,
            None => return,
        };
        if let Some(e) = self.stores[store].throughput_edge {
            path.edges.insert(0, e);
        }
        if let Some(e) = self.stores[next].throughput_edge {
            path.edges.push(e);
        }
        path.latency += self.stores[store].latency + self.stores[next].latency;
        let transfer_bandwidth = match (
            self.stores[store].transfer_bandwidth,
            self.stores[next].transfer_bandwidth,
        ) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let id = format!("c:{store}:{next}:{}", self.next_write_seq);
        self.next_write_seq += 1;
        let mut total = 0u64;
        let mut entries = Vec::with_capacity(spans.len());
        let mut evicted = Vec::new();
        {
            let mut r = self.radix.lock().unwrap();
            for &span in spans {
                for m in r.store_missing(next, span) {
                    total += r.span_bytes(m);
                    entries.push((next, m));
                    evicted.extend(r.store_insert(next, m, Some(id.clone()), now));
                }
            }
        }
        if entries.is_empty() {
            return;
        }
        self.pending_writes.insert(id.clone(), entries);
        self.flows.submit_capped(
            id,
            Owner::Write,
            path.edges,
            total,
            path.latency,
            transfer_bandwidth,
            now,
        );
        self.cascade_batch(next, evicted);
    }

    fn cleanup_stage_entries(&mut self, mut entries: Vec<(StoreId, Span)>) {
        entries.extend(std::mem::take(&mut self.pending_buffer_cleanup));
        let mut radix = self.radix.lock().unwrap();
        for (store, span) in entries {
            if radix.store_span_pinned(store, span) {
                self.pending_buffer_cleanup.push((store, span));
            } else {
                radix.store_remove(store, span);
                radix.prune_if_empty(span.node);
            }
        }
    }

    /// Release the destination-store pins a stage holds on `entries`
    /// (landed stage fills). This returns the copies to ordinary LRU
    /// eviction and lets a store finish any capacity trim the released
    /// pins unblocked.
    fn release_stage_pins(&mut self, entries: &[LandedStageFill]) {
        let mut by_store: BTreeMap<StoreId, Vec<Span>> = BTreeMap::new();
        for entry in entries {
            by_store.entry(entry.store).or_default().push(entry.span);
        }
        for (store, spans) in by_store {
            {
                let mut radix = self.radix.lock().unwrap();
                for &span in &spans {
                    radix.unpin_store_span(store, span);
                }
            }
            self.radix.lock().unwrap().trim_store_after_unpin(store);
        }
    }

    /// The scheduler observed the latest stage leg before its deadline.
    pub fn accept_staged_batch(&mut self, request: &str) {
        if let Some(entries) = self.landed_stage_fills.get_mut(request) {
            for entry in entries {
                entry.accepted = true;
            }
        }
    }

    /// Abandon a staged load. Buffer mode drops every intermediate copy;
    /// through mode retains earlier accepted legs but drops a late leg that
    /// landed before another worker advanced this shared graph.
    pub fn cancel_staged_batch(&mut self, request: &str) {
        let entries = self.landed_stage_fills.remove(request).unwrap_or_default();
        // Every tracked leg is untracked here: release its destination pin
        // (through retains the copy as ordinary LRU; buffer drops it).
        self.release_stage_pins(&entries);
        let dropped: Vec<_> = entries
            .into_iter()
            .filter(|entry| self.promote_fill == PromoteFill::Buffer || !entry.accepted)
            .map(|entry| (entry.store, entry.span))
            .collect();
        self.cleanup_stage_entries(dropped);
    }

    /// A request's final HBM load landed. Store-source reads were accounted
    /// when their flows drained; this releases the landed stage copies' pins
    /// (through mode keeps the intermediate copy, now plain LRU; buffer mode
    /// drops it) and ends stage tracking for the retained through copies.
    pub fn promoted_batch(&mut self, _worker: WorkerId, request: &str, _spans: &[Span]) {
        let entries = self.landed_stage_fills.remove(request).unwrap_or_default();
        // Consumed by the final HBM load: release the pins now so the copies
        // return to normal LRU eviction.
        self.release_stage_pins(&entries);
        let cleanup = if self.promote_fill == PromoteFill::Buffer {
            entries
                .into_iter()
                .map(|entry| (entry.store, entry.span))
                .collect()
        } else {
            Vec::new()
        };
        // Even a retained through completion may be the last pin blocking
        // cleanup queued by a different abandoned request.
        self.cleanup_stage_entries(cleanup);
    }

    /// Remove `span` from whichever of `worker`'s tiers hold it.
    pub fn remove(&mut self, worker: WorkerId, span: Span) {
        let stores: Vec<StoreId> = self.tiers[worker]
            .iter()
            .filter(|t| !t.is_peer_hbm())
            .map(|t| t.store)
            .collect();
        for s in stores {
            let ids = self.radix.lock().unwrap().store_remove(s, span);
            for id in ids {
                self.drop_pending(&id, s, span);
            }
        }
    }

    /// Land finished writes and drop TTL-expired ranges.
    fn settle_writes(&mut self, now: f64) {
        if let Some(completed) = self.flows.take_completed(Owner::Write) {
            let mut landed: Vec<(StoreId, Vec<Span>)> = Vec::new();
            for id in completed {
                if let Some(entries) = self.pending_writes.remove(&id) {
                    let mut r = self.radix.lock().unwrap();
                    let mut by_store: HashMap<StoreId, Vec<Span>> = HashMap::new();
                    for (store, span) in entries {
                        r.store_landed(store, &[span]);
                        self.stores[store].bytes_written += r.span_bytes(span);
                        by_store.entry(store).or_default().push(span);
                    }
                    landed.extend(by_store);
                }
            }
            // Under `on_land` every landed range is forwarded to the next
            // tier at once (HiCache's storage backup after the host DMA).
            if self.backup == BackupPolicy::OnLand {
                for (store, spans) in landed {
                    if let Some(next) = self.stores[store].next {
                        self.forward_batch(store, next, &spans);
                    }
                }
            }
        }
        for s in 0..self.stores.len() {
            let EvictionPolicy::Ttl { seconds } = self.stores[s].eviction else {
                continue;
            };
            let expired = self.radix.lock().unwrap().store_expire(s, now, seconds);
            for e in &expired {
                self.stores[s].num_expired += e.span.len() as u64;
                self.stores[s].dead_bytes += e.dead_bytes;
                if let Some(id) = &e.write_id {
                    self.drop_pending(&id.clone(), s, e.span);
                }
            }
            let mut r = self.radix.lock().unwrap();
            for e in expired {
                r.prune_if_empty(e.span.node);
            }
        }
    }

    /// Time promoting `bytes` from `worker`'s tier `tier` into its HBM
    /// would take if started now, at the fetch path's current fair share
    /// (see [`Flows::estimate_new`]).
    pub fn estimate_promotion(&self, worker: WorkerId, tier: usize, bytes: u64) -> f64 {
        let t = &self.tiers[worker][tier];
        if t.is_peer_hbm() {
            let Some(source) = self
                .node_of
                .iter()
                .enumerate()
                .find(|&(w, &node)| w != worker && node == self.node_of[worker])
                .map(|(w, _)| w)
            else {
                return f64::INFINITY;
            };
            let Some(path) = self.peer_path(source, worker) else {
                return f64::INFINITY;
            };
            return self
                .flows
                .estimate_new(&path.edges, bytes as f64, path.latency);
        }
        self.flows.estimate_new_capped(
            &t.fetch_path.edges,
            bytes as f64,
            t.fetch_path.latency,
            self.stores[t.store].transfer_bandwidth,
        )
    }

    /// Price a promotion from the concrete source selected by the radix.
    pub fn estimate_source_promotion(
        &self,
        worker: WorkerId,
        tier: usize,
        source: TierSource,
        bytes: u64,
    ) -> f64 {
        if self.can_stage_source(worker, tier, source) {
            let TierSource::Store(source_store) = source else {
                unreachable!()
            };
            let destination_tier = self.tiers[worker][..tier]
                .iter()
                .rposition(|t| !t.is_peer_hbm())
                .expect("can_stage_source found a closer store");
            let destination_store = self.tiers[worker][destination_tier].store;
            if let Some(mut path) = self.shortest_path(
                self.stores[source_store].vertex,
                self.stores[destination_store].vertex,
            ) {
                if let Some(edge) = self.stores[source_store].throughput_edge {
                    path.edges.insert(0, edge);
                }
                if let Some(edge) = self.stores[destination_store].throughput_edge {
                    path.edges.push(edge);
                }
                path.latency +=
                    self.stores[source_store].latency + self.stores[destination_store].latency;
                let cap = match (
                    self.stores[source_store].transfer_bandwidth,
                    self.stores[destination_store].transfer_bandwidth,
                ) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) | (None, Some(a)) => Some(a),
                    (None, None) => None,
                };
                let stage =
                    self.flows
                        .estimate_new_capped(&path.edges, bytes as f64, path.latency, cap);
                return stage
                    + self.estimate_source_promotion(
                        worker,
                        destination_tier,
                        TierSource::Store(destination_store),
                        bytes,
                    );
            }
            return f64::INFINITY;
        }
        let (path, transfer_bandwidth) = match source {
            TierSource::Store(store) => (
                self.tiers[worker][tier].fetch_path.clone(),
                self.stores[store].transfer_bandwidth,
            ),
            TierSource::PeerHbm(source) => match self.peer_path(source, worker) {
                Some(p) => (p, None),
                None => return f64::INFINITY,
            },
        };
        self.flows
            .estimate_new_capped(&path.edges, bytes as f64, path.latency, transfer_bandwidth)
    }

    /// Whether `source` can be staged from `tier` into the next closer real
    /// store. Peer-HBM is already an HBM source and is never staged.
    pub fn can_stage_source(&self, worker: WorkerId, tier: usize, source: TierSource) -> bool {
        self.promote_fill.stages()
            && matches!(source, TierSource::Store(_))
            && self.tiers[worker]
                .get(..tier)
                .is_some_and(|tiers| tiers.iter().any(|t| !t.is_peer_hbm()))
    }

    /// Stage a concrete store hit into the next closer real store. The
    /// destination ranges are inserted as arriving now, become resident only
    /// when the flow drains, and consume that store's real capacity. This is
    /// also the only capacity check: the returned `StageDenied` is the
    /// admission verdict, and a denial mutates nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_stage_promotion(
        &mut self,
        worker: WorkerId,
        tier: usize,
        request: &str,
        source: TierSource,
        spans: &[Span],
        now: f64,
    ) -> Result<String, StageDenied> {
        if !self.can_stage_source(worker, tier, source) {
            return Err(StageDenied::Impossible);
        }
        let TierSource::Store(source) = source else {
            return Err(StageDenied::Impossible);
        };
        let destination_tier = self.tiers[worker][..tier]
            .iter()
            .rposition(|t| !t.is_peer_hbm())
            .ok_or(StageDenied::Impossible)?;
        let destination = self.tiers[worker][destination_tier].store;
        if source == destination {
            return Err(StageDenied::Impossible);
        }

        let mut path = self
            .shortest_path(self.stores[source].vertex, self.stores[destination].vertex)
            .ok_or(StageDenied::Impossible)?;
        if let Some(edge) = self.stores[source].throughput_edge {
            path.edges.insert(0, edge);
        }
        if let Some(edge) = self.stores[destination].throughput_edge {
            path.edges.push(edge);
        }
        path.latency += self.stores[source].latency + self.stores[destination].latency;
        let transfer_bandwidth = match (
            self.stores[source].transfer_bandwidth,
            self.stores[destination].transfer_bandwidth,
        ) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let id = format!("{request}#stage:{tier}:{source}:{destination}");
        let mut total = 0u64;
        let mut entries = Vec::new();
        let mut evicted = Vec::new();
        {
            let mut radix = self.radix.lock().unwrap();
            // Collect destination blocks this stage will insert.
            let mut missing_blocks = Vec::new();
            let mut need = 0u32;
            for &span in spans {
                for missing in radix.store_missing(destination, span) {
                    if missing.is_empty() {
                        continue;
                    }
                    need += missing.len();
                    missing_blocks.push(missing);
                }
            }
            if need == 0 {
                return Err(StageDenied::AlreadyStaged);
            }
            if need as u64 > radix.store_capacity_blocks(destination) as u64 {
                return Err(StageDenied::Impossible);
            }
            // Capacity gate: a stage may only displace unpinned resident
            // blocks, never another stage's in-flight or landed (pinned)
            // blocks, nor an in-flight reader's source pin. So the store
            // can absorb at most `capacity - pinned` new blocks.
            if need as u64 > radix.store_available_for_stage(destination) {
                return Err(StageDenied::Blocked);
            }
            for missing in missing_blocks {
                total = total.saturating_add(radix.span_bytes(missing));
                entries.push(missing);
                evicted.extend(radix.store_insert(destination, missing, Some(id.clone()), now));
                // Pin the destination copy for the stage's whole lifetime
                // (in flight and after landing) so a competing stage or an
                // in-flight write cannot evict it before the request's
                // final load consumes it.
                radix.pin_store_span(destination, missing);
            }
        }
        debug_assert!(!entries.is_empty(), "need > 0 guarantees entries");
        self.pending_stage_fills.insert(
            id.clone(),
            PendingStageFill {
                worker,
                request: request.to_string(),
                source,
                destination,
                source_spans: entries.clone(),
                entries: entries.clone(),
            },
        );
        self.cascade_batch(destination, evicted);
        if !self.pending_stage_fills.contains_key(&id) {
            // The cascade tore down this stage's own arriving blocks (its
            // pins make this unreachable today). Undo the destination pins
            // so the denial leaves no state behind.
            {
                let mut radix = self.radix.lock().unwrap();
                for &span in &entries {
                    radix.unpin_store_span(destination, span);
                }
            }
            self.radix
                .lock()
                .unwrap()
                .trim_store_after_unpin(destination);
            return Err(StageDenied::Blocked);
        }

        let mut wait = 0.0_f64;
        {
            let radix = self.radix.lock().unwrap();
            for &span in spans {
                for write in radix.store_arriving(source, span) {
                    wait = wait.max(self.flows.estimate_remaining(&write));
                }
            }
        }
        if wait > 0.0 {
            self.write_race_waits += 1;
        }
        // A stage requires a stable source: unlike the legacy direct mode,
        // losing this store copy mid-flow cannot be represented as a partial
        // destination-store landing.
        let pin = self.radix.lock().unwrap().pin_store_promotion(source, spans);
        self.pending_pins.insert(
            id.clone(),
            PendingPin::Store {
                store: source,
                id: pin,
            },
        );
        self.flows.submit_capped(
            id.clone(),
            Owner::Worker(worker),
            path.edges,
            total,
            path.latency + wait,
            transfer_bandwidth,
            now,
        );
        Ok(id)
    }

    /// Cancel an in-flight storage-to-closer-tier stage. Bytes already moved
    /// remain in link accounting, but an incomplete destination range is not
    /// made resident.
    pub fn cancel_stage_promotion(&mut self, id: &str) {
        self.flows.cancel(id);
        self.pending_reads.remove(id);
        if let Some(fill) = self.pending_stage_fills.remove(id) {
            {
                let mut radix = self.radix.lock().unwrap();
                for span in &fill.entries {
                    radix.unpin_store_span(fill.destination, *span);
                }
                for span in &fill.entries {
                    radix.store_remove(fill.destination, *span);
                    radix.prune_if_empty(span.node);
                }
            }
            self.radix
                .lock()
                .unwrap()
                .trim_store_after_unpin(fill.destination);
        }
        self.release_pending_pin(id);
    }

    fn release_pending_pin(&mut self, id: &str) {
        let Some(pin) = self.pending_pins.remove(id) else {
            return;
        };
        let mut radix = self.radix.lock().unwrap();
        match pin {
            PendingPin::Peer { worker, copies } => {
                for span in copies {
                    radix.unpin_peer_source(worker, &span);
                }
                self.wake_workers.insert(worker);
            }
            PendingPin::Store { store, id } => {
                radix.unpin_store_promotion(store, id);
                self.deferred_store_trims.insert(store);
            }
        }
    }

    /// GPU source → node switch → destination GPU. Keeping the switch
    /// explicit prevents a same-node peer fetch from accidentally choosing
    /// a scale-out route with the same hop count.
    fn peer_path(&self, source: WorkerId, worker: WorkerId) -> Option<Path> {
        if source == worker || self.node_of[source] != self.node_of[worker] {
            return None;
        }
        let switch = *self
            .vertex_index
            .get(&VertexKey::Switch(self.node_of[worker]))?;
        let mut a = self.shortest_path(self.gpu_vertex[source], switch)?;
        let b = self.shortest_path(switch, self.gpu_vertex[worker])?;
        a.edges.extend(b.edges);
        a.latency += b.latency;
        Some(a)
    }

    /// Start moving `bytes` for `request` from `worker`'s tier `tier` into
    /// its HBM. The transfer's id is `promotion_id(request, tier)`. If any
    /// of `hashes` is still arriving in that store, the promotion waits for
    /// the latest of those writes before its bytes flow.
    pub fn submit_promotion(
        &mut self,
        worker: WorkerId,
        tier: usize,
        request: &str,
        bytes: u64,
        spans: &[Span],
        now: f64,
    ) {
        let source = TierSource::Store(self.tiers[worker][tier].store);
        self.submit_source_promotion(worker, tier, request, source, bytes, spans, None, now);
    }

    /// Start a promotion from the concrete store or peer worker selected by
    /// lookup. Returns the flow id; peer-HBM ids include their source so
    /// disjoint spans from different siblings can move concurrently.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_source_promotion(
        &mut self,
        worker: WorkerId,
        tier: usize,
        request: &str,
        source: TierSource,
        bytes: u64,
        spans: &[Span],
        ranges: Option<&[TierSourceRange]>,
        now: f64,
    ) -> String {
        let (path, transfer_bandwidth) = match source {
            TierSource::Store(store) => (
                self.tiers[worker][tier].fetch_path.clone(),
                self.stores[store].transfer_bandwidth,
            ),
            TierSource::PeerHbm(source_worker) => (
                self.peer_path(source_worker, worker)
                    .expect("radix only exposes peer workers on the same switched node"),
                None,
            ),
        };
        let mut wait = 0.0_f64;
        if let TierSource::Store(store) = source {
            let r = self.radix.lock().unwrap();
            for &sp in spans {
                for id in r.store_arriving(store, sp) {
                    wait = wait.max(self.flows.estimate_remaining(&id));
                }
            }
        }
        if wait > 0.0 {
            self.write_race_waits += 1;
        }
        let id = match source {
            TierSource::Store(_) => promotion_id(request, tier),
            TierSource::PeerHbm(source_worker) => {
                format!("{}@{}", promotion_id(request, tier), source_worker)
            }
        };
        if let TierSource::Store(store) = source {
            self.pending_reads
                .insert(id.clone(), (store, spans.to_vec()));
        }
        // Pin the final host-to-device source in staged modes so a transient
        // buffer cannot be reclaimed underneath another reader.
        if self.tiers[worker][tier].pin
            || (self.promote_fill.stages() && matches!(source, TierSource::Store(_)))
        {
            let mut r = self.radix.lock().unwrap();
            let pin_spans: Vec<Span> = match ranges {
                Some(ranges) => r
                    .landing_source_spans(worker, request, ranges)
                    .into_iter()
                    .filter_map(|(span_source, span)| (span_source == source).then_some(span))
                    .collect(),
                None => spans.to_vec(),
            };
            let pin = match source {
                TierSource::Store(store) => PendingPin::Store {
                    store,
                    id: r.pin_store_promotion(store, &pin_spans),
                },
                TierSource::PeerHbm(worker) => {
                    let copies = pin_spans
                        .into_iter()
                        .map(|span| {
                            let mut copies = Vec::with_capacity(span.len() as usize);
                            r.pin_peer_source(worker, span, &mut copies);
                            copies
                        })
                        .collect();
                    PendingPin::Peer { worker, copies }
                }
            };
            self.pending_pins.insert(id.clone(), pin);
        }
        if matches!(source, TierSource::PeerHbm(_)) {
            self.peer_hbm_bytes_promoted = self.peer_hbm_bytes_promoted.saturating_add(bytes);
        }
        self.flows.submit_capped(
            id.clone(),
            Owner::Worker(worker),
            path.edges,
            bytes,
            path.latency + wait,
            transfer_bandwidth,
            now,
        );
        id
    }

    /// The path a hand-off from `from` (prefill worker) to `to` (decode
    /// worker) takes: the shortest GPU-to-GPU route, through the core edge
    /// where it enters the network. Falls back to the core alone when the
    /// hardware gives the GPUs no route (no `[memory]` network links).
    pub fn handoff_path(&mut self, from: WorkerId, to: WorkerId) -> Result<Path, String> {
        self.check_route_workers(from, to, false)?;
        if let Some(p) = self.handoff_paths.get(&(from, to)) {
            return Ok(p.clone());
        }
        // SPOTLAB: patch 4. Opt-in: between nodes whose NICs name a
        // hand-off protocol, the KV crosses both NICs (and the core).
        let via = self.nic_protocol_between(from, to, |n| n.handoff_protocol.clone());
        let path = self.route_between_inner(from, to, via, false)?;
        self.handoff_paths.insert((from, to), path.clone());
        Ok(path)
    }

    /// SPOTLAB: patch 8. The protocol `pick` names on `from`'s NIC when
    /// `from` and `to` sit on different nodes that both have a shared NIC.
    fn nic_protocol_between(
        &self,
        from: WorkerId,
        to: WorkerId,
        pick: impl Fn(&NodeNic) -> Option<String>,
    ) -> Option<String> {
        let (nf, nt) = (self.node_of[from], self.node_of[to]);
        match (self.nics.get(&nf), self.nics.get(&nt)) {
            (Some(x), Some(_)) if nf != nt => pick(x),
            _ => None,
        }
    }

    /// SPOTLAB: patch 8. Protocol of a decode migration from `from` to
    /// `to` over the NICs: the source NIC's `migration_protocol`, else its
    /// `handoff_protocol`; `None`: the hand-off template route.
    pub fn migration_protocol(&self, from: WorkerId, to: WorkerId) -> Option<String> {
        self.nic_protocol_between(from, to, |n| {
            n.migration_protocol.clone().or_else(|| n.handoff_protocol.clone())
        })
    }

    /// SPOTLAB: patch 8. The path a decode migration from `from` to `to`
    /// takes: through both NICs on [`Self::migration_protocol`] (so it
    /// contends with every other flow on them), else the hand-off route.
    pub fn migration_path(&mut self, from: WorkerId, to: WorkerId) -> Result<Path, String> {
        self.check_route_workers(from, to, false)?;
        if let Some(p) = self.migration_paths.get(&(from, to)) {
            return Ok(p.clone());
        }
        let path = self.migration_route(from, to, false)?;
        self.migration_paths.insert((from, to), path.clone());
        Ok(path)
    }

    /// [`Self::migration_path`] without caching.
    fn migration_route(
        &self,
        from: WorkerId,
        to: WorkerId,
        allow_dead: bool,
    ) -> Result<Path, String> {
        self.check_route_workers(from, to, allow_dead)?;
        if let Some(p) = self.migration_paths.get(&(from, to)) {
            return Ok(p.clone());
        }
        let via = self.migration_protocol(from, to);
        self.route_between_inner(from, to, via, allow_dead)
    }

    /// GPU-to-GPU route of a hand-off or migration: across both NICs on
    /// `via` when set, else the shortest template route through the core.
    fn route_between_inner(
        &self,
        from: WorkerId,
        to: WorkerId,
        via: Option<String>,
        allow_dead: bool,
    ) -> Result<Path, String> {
        let (a, b) = (self.gpu_vertex[from], self.gpu_vertex[to]);
        let network = self.vertex_index.get(&VertexKey::Network).copied();
        let (nf, nt) = (self.node_of[from], self.node_of[to]);
        let via_nics = via;
        let path = if from == to {
            Path::default()
        } else if let Some(proto) = via_nics {
            let mut p = Path::default();
            self.nic_leg_inner(nf, Some(&proto), true, &mut p, allow_dead)?;
            p.edges.extend(self.core_edge);
            self.nic_leg_inner(nt, Some(&proto), false, &mut p, allow_dead)?;
            p
        } else {
            match self.shortest_path(a, b) {
                Some(mut p) => {
                    if let (Some(core), Some(net)) = (self.core_edge, network) {
                        if let Some(pos) = self.position_of_vertex(a, &p, net) {
                            p.edges.insert(pos, core);
                        }
                    }
                    p
                }
                None => match self.core_edge {
                    Some(core) => Path {
                        edges: vec![core],
                        latency: 0.0,
                        ..Path::default()
                    },
                    None => {
                        return Err(format!(
                            "no hand-off path from worker {from} to worker {to}: give the \
                             hardware [memory] links to \"network\" or set kv_link_bw"
                        ))
                    }
                },
            }
        };
        let pp_workers = [from, to].map(|w| self.pp_members.contains_key(&w).then_some(w));
        Ok(Path { pp_workers, ..path })
    }

    /// SPOTLAB: patch 4. Give `node` its shared NIC (once).
    fn ensure_nic(&mut self, node: usize, t: &NicTemplate) {
        if self.nics.contains_key(&node) {
            return;
        }
        let mut side = |dir: &str| {
            let total = self.flows.add_edge("node_nic", t.bandwidth);
            let protocols = t
                .protocols
                .iter()
                .map(|(p, &cap)| {
                    (
                        p.clone(),
                        self.flows.add_edge(format!("node_nic:{p}:{dir}"), cap),
                    )
                })
                .collect();
            NicSide { total, protocols }
        };
        let tx = side("tx");
        let rx = side("rx");
        // SPOTLAB: patch 7. NIC edges: per-class split under `weighted`.
        for s in [&tx, &rx] {
            self.flows.mark_nic(s.total);
            for &e in s.protocols.values() {
                self.flows.mark_nic(e);
            }
        }
        self.nics.insert(
            node,
            NodeNic {
                tx,
                rx,
                latency: t.latency,
                default_protocol: t.default_protocol.clone(),
                handoff_protocol: t.handoff_protocol.clone(),
                handoff_flow_cap: t.handoff_flow_cap,
                migration_protocol: t.migration_protocol.clone(),
            },
        );
    }

    /// SPOTLAB: patch 4. Append to `path` the crossing of `node`'s NIC, out
    /// of the node (`out`) or into it, on `protocol` (the NIC's default if
    /// `None`; a NIC with no protocols has only its total edge).
    fn nic_leg_inner(
        &self,
        node: usize,
        protocol: Option<&str>,
        out: bool,
        path: &mut Path,
        allow_dead: bool,
    ) -> Result<(), String> {
        if !allow_dead {
            self.check_node_live(node)?;
        }
        let nic = self
            .nics
            .get(&node)
            .ok_or_else(|| format!("node {node} has no NIC"))?;
        let side = if out { &nic.tx } else { &nic.rx };
        let protocol = protocol.or(nic.default_protocol.as_deref());
        if let (Some(p), false) = (protocol, side.protocols.is_empty()) {
            let e = side
                .protocols
                .get(p)
                .ok_or_else(|| format!("node {node}'s NIC has no protocol `{p}`"))?;
            path.edges.push(*e);
        }
        path.edges.push(side.total);
        path.latency += nic.latency;
        Ok(())
    }

    /// SPOTLAB: patch 4. Append the leg from `end` to the network core
    /// (`out`), or from the core to `end`.
    fn core_leg_inner(
        &self,
        end: &Endpoint,
        protocol: Option<&str>,
        out: bool,
        path: &mut Path,
        allow_dead: bool,
    ) -> Result<(), String> {
        match end {
            Endpoint::Network => Ok(()),
            Endpoint::Node(node) => self.nic_leg_inner(*node, protocol, out, path, allow_dead),
            Endpoint::External(name) => {
                let x = self
                    .externals
                    .get(name)
                    .ok_or_else(|| format!("no external endpoint `{name}`"))?;
                path.edges.push(if out { x.egress } else { x.ingress });
                path.latency += x.latency;
                Ok(())
            }
            Endpoint::Gpu(w) => {
                let w = *w;
                self.check_gpu_inner(w, allow_dead)?;
                let node = self.node_of[w];
                if self.nics.contains_key(&node) {
                    return self.nic_leg_inner(node, protocol, out, path, allow_dead);
                }
                // No shared NIC: the template's own links (a per-GPU NIC).
                let gv = self.gpu_vertex[w];
                let net = self.vertex_index.get(&VertexKey::Network).copied();
                let leg = net
                    .and_then(|n| {
                        if out {
                            self.shortest_path(gv, n)
                        } else {
                            self.shortest_path(n, gv)
                        }
                    })
                    .ok_or_else(|| format!("worker {w} has no route to the network"))?;
                path.edges.extend(leg.edges);
                path.latency += leg.latency;
                Ok(())
            }
        }
    }

    fn check_gpu(&self, w: WorkerId) -> Result<(), String> {
        self.check_gpu_inner(w, false)
    }

    fn check_gpu_inner(&self, w: WorkerId, allow_dead: bool) -> Result<(), String> {
        if w >= self.gpu_vertex.len() {
            return Err(format!("no worker {w} in the memory graph"));
        }
        if allow_dead {
            return Ok(());
        }
        if self.retired.contains(&w) {
            return Err(format!("worker {w} has left the memory graph"));
        }
        if let Some(nodes) = self.pp_members.get(&w) {
            for &node in nodes {
                self.check_node_live(node)?;
            }
        } else {
            self.check_node_live(self.node_of[w])?;
        }
        Ok(())
    }

    fn check_route_workers(
        &self,
        from: WorkerId,
        to: WorkerId,
        allow_dead: bool,
    ) -> Result<(), String> {
        self.check_gpu_inner(from, allow_dead)?;
        self.check_gpu_inner(to, allow_dead)
    }

    /// SPOTLAB: patch 4. The route of a driver flow from `src` to `dst`:
    /// between GPUs of one node the shortest route over the node's links;
    /// otherwise out of `src` to the (non-blocking) network core and on to
    /// `dst`. A GPU's leg crosses its node's shared NIC — the protocol's
    /// sub-cap edge and the total edge — or, on a node without one, the
    /// template's links to `"network"`. A node endpoint crosses its NIC
    /// directly. An external endpoint's leg is its throughput edge. The
    /// protocol is the external endpoint's, else the NIC's default.
    /// Cached GPU endpoints in PP pools depend on the worker and all its members.
    pub fn path(&self, src: &Endpoint, dst: &Endpoint) -> Result<Path, String> {
        self.path_via(src, dst, None)
    }

    /// SPOTLAB: patch 4. [`Self::path`] on an explicit NIC `protocol`.
    pub fn path_via(
        &self,
        src: &Endpoint,
        dst: &Endpoint,
        protocol: Option<&str>,
    ) -> Result<Path, String> {
        self.path_via_inner(src, dst, protocol, false)
    }

    fn path_via_inner(
        &self,
        src: &Endpoint,
        dst: &Endpoint,
        protocol: Option<&str>,
        allow_dead: bool,
    ) -> Result<Path, String> {
        let external_protocol = |e: &Endpoint| match e {
            Endpoint::External(n) => self.externals.get(n).and_then(|x| x.protocol.clone()),
            _ => None,
        };
        let protocol = protocol
            .map(str::to_string)
            .or_else(|| external_protocol(src))
            .or_else(|| external_protocol(dst));
        let protocol = protocol.as_deref();
        let pp_workers = [src, dst].map(|end| match end {
            Endpoint::Gpu(w) if self.pp_members.contains_key(w) => Some(*w),
            _ => None,
        });
        if let (Endpoint::Gpu(a), Endpoint::Gpu(b)) = (src, dst) {
            self.check_gpu_inner(*a, allow_dead)?;
            self.check_gpu_inner(*b, allow_dead)?;
            if self.node_of[*a] == self.node_of[*b] {
                return self
                    .shortest_path(self.gpu_vertex[*a], self.gpu_vertex[*b])
                    .map(|path| Path { pp_workers, ..path })
                    .ok_or_else(|| {
                        format!("no route from worker {a} to worker {b} in their node")
                    });
            }
        }
        let mut path = Path { pp_workers, ..Path::default() };
        self.core_leg_inner(src, protocol, true, &mut path, allow_dead)?;
        self.core_leg_inner(dst, protocol, false, &mut path, allow_dead)?;
        Ok(path)
    }

    /// SPOTLAB: patch 4. Add an external endpoint vertex: its throughput
    /// edges hang off the network core.
    pub fn add_external(&mut self, x: ExternalEndpoint) -> Result<(), String> {
        if self.externals.contains_key(&x.name) {
            return Err(format!("external endpoint `{}` already exists", x.name));
        }
        if !(x.throughput > 0.0) || !(x.latency >= 0.0) {
            return Err(format!(
                "external endpoint `{}` needs throughput > 0 and latency >= 0",
                x.name
            ));
        }
        let egress = self.flows.add_edge(format!("{}:out", x.name), x.throughput);
        let ingress = self.flows.add_edge(format!("{}:in", x.name), x.throughput);
        self.externals.insert(
            x.name,
            External {
                egress,
                ingress,
                latency: x.latency,
                protocol: x.protocol,
            },
        );
        Ok(())
    }

    /// SPOTLAB: patch 4. Node `node`'s shared NIC, if it has one.
    pub fn nic(&self, node: usize) -> Option<&NodeNic> {
        self.nics.get(&node)
    }

    /// SPOTLAB: patch 4. External endpoint `name`'s edges: (out of it, into
    /// it).
    pub fn external_edges(&self, name: &str) -> Option<(EdgeId, EdgeId)> {
        self.externals.get(name).map(|x| (x.egress, x.ingress))
    }

    /// SPOTLAB: patch 4. Set `edge`'s capacity (a scheduled NIC change, a
    /// burst ending), from the last advance on: advance to the time of the
    /// change first ([`crate::simulation::Engine::set_edge_capacity`] does).
    /// In-flight flows are reallocated.
    pub fn set_edge_capacity(&mut self, edge: EdgeId, bytes_per_s: f64) -> Result<(), String> {
        if edge >= self.flows.edges().len() {
            return Err(format!("no edge {edge}"));
        }
        if !(bytes_per_s >= 0.0) {
            return Err(format!("edge {edge}: capacity must be >= 0"));
        }
        self.check_nic_edge_live(edge)?;
        self.flows.set_capacity(edge, bytes_per_s);
        Ok(())
    }

    /// SPOTLAB: patch 4. Start the driver flow `id` (namespaced, e.g.
    /// `wl:…`) of `bytes` along `path`, with an optional per-flow cap, at
    /// `now`. Its completion is queued for [`Owner::External`]. An id
    /// already in flight is an error.
    pub fn submit_external(
        &mut self,
        id: &str,
        path: Path,
        bytes: u64,
        cap_bytes_per_s: Option<f64>,
        now: f64,
    ) -> Result<(), String> {
        for w in path.pp_workers.into_iter().flatten() {
            self.check_gpu(w)?;
        }
        for &edge in &path.edges {
            self.check_nic_edge_live(edge)?;
        }
        self.flows.try_submit_capped(
            id.to_string(),
            Owner::External,
            path.edges,
            bytes,
            path.latency,
            cap_bytes_per_s,
            now,
        )
    }

    fn check_nic_edge_live(&self, edge: EdgeId) -> Result<(), String> {
        if self.dead_nic_edges.contains(&edge) {
            return Err(format!("NIC edge {edge} belongs to a dead node"));
        }
        Ok(())
    }

    /// SPOTLAB: patch 4. Abandon the driver flow `id`; an error if no such
    /// driver flow is in flight.
    pub fn cancel_external(&mut self, id: &str) -> Result<(), String> {
        if self.flows.owner_of(id) != Some(Owner::External) {
            return Err(format!("no driver flow {id} in flight"));
        }
        self.flows.cancel(id);
        Ok(())
    }

    /// SPOTLAB: [`Self::cancel_external`] returning the bytes still unsent.
    pub fn cancel_external_remaining(&mut self, id: &str) -> Result<f64, String> {
        if self.flows.owner_of(id) != Some(Owner::External) {
            return Err(format!("no driver flow {id} in flight"));
        }
        Ok(self.flows.cancel_remaining(id).unwrap_or(0.0))
    }

    /// SPOTLAB: patch 4. Current rate of the in-flight flow `id`, bytes/s.
    pub fn flow_rate(&mut self, id: &str) -> Option<f64> {
        self.flows.rate_of(id)
    }

    /// SPOTLAB: patch 4. Seconds a new flow of `bytes` from `src` to `dst`
    /// would take at the share it would get now (an upper bound; exact on
    /// an idle path).
    pub fn estimate_flow(
        &self,
        src: &Endpoint,
        dst: &Endpoint,
        bytes: u64,
        cap_bytes_per_s: Option<f64>,
    ) -> Result<f64, String> {
        self.estimate_flow_as(src, dst, bytes, cap_bytes_per_s, FlowClass::Rec, None)
    }

    /// SPOTLAB: patch 7. Seconds a new flow of `class` (and `deadline`) of
    /// `bytes` from `src` to `dst` would take at the rate the active sharing
    /// mode gives it now, with the in-flight flows held fixed
    /// ([`Flows::estimate_new_alloc`]); honors `cap_bytes_per_s`.
    /// Read-only: survives [`Self::end_node`] using the retained NIC edges.
    pub fn estimate_flow_as(
        &self,
        src: &Endpoint,
        dst: &Endpoint,
        bytes: u64,
        cap_bytes_per_s: Option<f64>,
        class: FlowClass,
        deadline: Option<f64>,
    ) -> Result<f64, String> {
        let path = self.path_via_inner(src, dst, None, true)?;
        Ok(self.flows.estimate_new_alloc(
            &path.edges,
            bytes as f64,
            path.latency,
            cap_bytes_per_s,
            class,
            deadline,
        ))
    }

    /// Number of edges of `path` (walked from `start`) traversed before
    /// arriving at `vertex`; `None` if the path never visits it.
    fn position_of_vertex(&self, start: VertexId, path: &Path, vertex: VertexId) -> Option<usize> {
        let mut cur = start;
        for (i, e) in path.edges.iter().enumerate() {
            if cur == vertex {
                return Some(i);
            }
            cur = self.adj[cur].iter().find(|h| h.edge == *e)?.to;
        }
        (cur == vertex).then_some(path.edges.len())
    }

    fn uniform_layers_for(&self, from: WorkerId, to: WorkerId) -> (Vec<u32>, Vec<u32>) {
        let (sn, dn) = (self.kv_member_count(from), self.kv_member_count(to));
        (vec![dn as u32; sn], vec![sn as u32; dn])
    }

    /// Deprecated forwarding alias for [`Self::submit_kv_transfer`].
    #[deprecated(note = "use MemoryGraph::submit_kv_transfer")]
    pub fn submit_handoff(
        &mut self,
        request: &str,
        from: WorkerId,
        to: WorkerId,
        bytes: u64,
        now: f64,
    ) -> Result<(), String> {
        let (fl, tl) = self.uniform_layers_for(from, to);
        self.submit_kv_transfer(
            request,
            &KvTransferSpec {
                from,
                from_layers: &fl,
                to,
                to_layers: &tl,
                bytes,
                kind: KvTransferKind::Handoff,
            },
            now,
        )
        .map(|_| ())
    }

    /// Deprecated forwarding alias for [`Self::submit_kv_transfer`].
    #[deprecated(note = "use MemoryGraph::submit_kv_transfer")]
    #[allow(clippy::too_many_arguments)]
    pub fn submit_migration(
        &mut self,
        id: &str,
        from: WorkerId,
        to: WorkerId,
        bytes: u64,
        setup_s: f64,
        cap_bytes_per_s: Option<f64>,
        now: f64,
    ) -> Result<(), String> {
        let (fl, tl) = self.uniform_layers_for(from, to);
        self.submit_kv_transfer(
            id,
            &KvTransferSpec {
                from,
                from_layers: &fl,
                to,
                to_layers: &tl,
                bytes,
                kind: KvTransferKind::Migration {
                    setup_s,
                    cap_bytes_per_s,
                },
            },
            now,
        )
        .map(|_| ())
    }

    /// Deprecated forwarding alias for [`Self::estimate_kv_transfer`].
    #[deprecated(note = "use MemoryGraph::estimate_kv_transfer")]
    pub fn estimate_migration(
        &self,
        from: WorkerId,
        to: WorkerId,
        bytes: u64,
        cap_bytes_per_s: Option<f64>,
        _deadline: Option<f64>,
    ) -> Result<f64, String> {
        let (fl, tl) = self.uniform_layers_for(from, to);
        self.estimate_kv_transfer(&KvTransferSpec {
            from,
            from_layers: &fl,
            to,
            to_layers: &tl,
            bytes,
            kind: KvTransferKind::Migration {
                setup_s: 0.0,
                cap_bytes_per_s,
            },
        })
    }

    /// Deprecated forwarding alias for [`Self::estimate_kv_transfer`].
    #[deprecated(note = "use MemoryGraph::estimate_kv_transfer")]
    pub fn estimate_handoff(&self, from: WorkerId, to: WorkerId, bytes: u64) -> Result<f64, String> {
        let (fl, tl) = self.uniform_layers_for(from, to);
        self.estimate_kv_transfer(&KvTransferSpec {
            from,
            from_layers: &fl,
            to,
            to_layers: &tl,
            bytes,
            kind: KvTransferKind::Handoff,
        })
    }

    /// SPOTLAB: patch 8 (round 3). Projected absolute completion times of
    /// the decode-migration flows in flight leaving `from`'s node, under the
    /// current allocation run forward with no new arrivals
    /// ([`Flows::project_completions`]: per-flow caps, parallel flows,
    /// priority fills; an unbounded wait is priced uncontended).
    pub fn project_node_migrations(&self, from: WorkerId) -> Result<Vec<(String, f64)>, String> {
        self.check_gpu_inner(from, true)?;
        let node = self.node_of[from];
        Ok(self.flows.project_completions(&|o, origin| {
            o == Owner::Migration && origin.is_some_and(|w| self.node_of.get(w) == Some(&node))
        }))
    }

    /// Deprecated forwarding alias for [`Self::project_kv_queue`].
    #[deprecated(note = "use MemoryGraph::project_kv_queue")]
    pub fn project_migration_queue(
        &self,
        active: &[String],
        slots: usize,
        pending: &[(WorkerId, WorkerId, u64)],
        setup_s: f64,
        cap_bytes_per_s: Option<f64>,
        now: f64,
    ) -> Result<Vec<Admitted>, String> {
        let kind = KvTransferKind::Migration {
            setup_s,
            cap_bytes_per_s,
        };
        let specs: Vec<KvTransferSpec<'_>> = pending
            .iter()
            .map(|&(from, to, bytes)| KvTransferSpec {
                from,
                from_layers: &[1],
                to,
                to_layers: &[1],
                bytes,
                kind,
            })
            .collect();
        self.project_kv_queue(active, slots, &specs, now)
    }

    /// SPOTLAB: patch 8. Abandon decode migration flow `id`, returning the
    /// bytes it had left to send (`None` when it is not in flight).
    pub fn cancel_migration_remaining(&mut self, id: &str) -> Option<f64> {
        // SPOTLAB: PP package 4. A layer-sliced copy: the bytes its legs had left.
        if let Some(legs) = self.cancel_kv_transfer(id) {
            return Some(legs.iter().map(|l| l.bytes.saturating_sub(l.moved) as f64).sum());
        }
        if self.flows.owner_of(id) == Some(Owner::Migration) {
            self.flows.cancel_remaining(id)
        } else {
            None
        }
    }

    /// SPOTLAB: patch 8. Abandon decode migration flow `id` (no-op when it
    /// is not in flight).
    pub fn cancel_migration(&mut self, id: &str) {
        if self.cancel_kv_transfer(id).is_some() {
            return;
        }
        if self.flows.owner_of(id) == Some(Owner::Migration) {
            self.flows.cancel(id);
        }
    }

    /// SPOTLAB: patch 7. Worker `worker` must be empty by `t` (a notice):
    /// hand-offs leaving it, in flight and future, carry deadline `t` (the
    /// earliest if set twice).
    pub fn set_worker_deadline(&mut self, worker: WorkerId, t: f64) {
        let d = self.worker_deadlines.entry(worker).or_insert(t);
        *d = d.min(t);
        let d = *d;
        self.flows.set_deadline_by_origin(worker, d);
    }

    /// SPOTLAB: patch 7. The deadline set on `worker`, if noticed.
    pub fn worker_deadline(&self, worker: WorkerId) -> Option<f64> {
        self.worker_deadlines.get(&worker).copied()
    }

    /// SPOTLAB: patch 7. Set the flow-sharing policy.
    pub fn set_sharing(&mut self, sharing: SharingPolicy) -> Result<(), String> {
        self.flows.set_sharing(sharing)
    }

    /// SPOTLAB: patch 7. Tag the in-flight flow `id` with a deadline.
    pub fn set_flow_deadline(&mut self, id: &str, t: f64) -> Result<(), String> {
        if !self.flows.contains(id) {
            return Err(format!("no flow {id} in flight"));
        }
        self.flows.tag(id, None, Some(t));
        Ok(())
    }

    /// SPOTLAB: patch 7. Mutable access to the flows (completion records).
    pub fn flows_mut(&mut self) -> &mut Flows {
        &mut self.flows
    }

    /// SPOTLAB: patch 15. Whether a hand-off from `from` to `to` crosses
    /// the NICs: different nodes, both with a shared NIC, and the source's
    /// NIC names a hand-off protocol (the rule of [`Self::handoff_path`]).
    pub fn handoff_via_nics(&self, from: WorkerId, to: WorkerId) -> bool {
        let (nf, nt) = (self.node_of[from], self.node_of[to]);
        nf != nt
            && self.nics.contains_key(&nt)
            && self
                .nics
                .get(&nf)
                .is_some_and(|x| x.handoff_protocol.is_some())
    }

    /// Advance every transfer to `now`; completions are queued per owner.
    /// Writes that landed become resident; TTL-expired entries are dropped.
    pub fn advance(&mut self, now: f64) -> Vec<(Owner, String)> {
        let done = self.flows.advance(now);
        // SPOTLAB: PP package 4. Legs report through their logical transfer.
        self.absorb_kv_legs(&done);
        for (_, id) in &done {
            if let Some(fill) = self.pending_stage_fills.remove(id) {
                let mut radix = self.radix.lock().unwrap();
                let read = radix.store_promoted(fill.source, &fill.source_spans, now);
                self.stores[fill.source].bytes_read =
                    self.stores[fill.source].bytes_read.saturating_add(read);
                for &span in &fill.entries {
                    radix.store_landed(fill.destination, &[span]);
                    self.stores[fill.destination].bytes_written = self.stores[fill.destination]
                        .bytes_written
                        .saturating_add(radix.span_bytes(span));
                }
                self.landed_stage_fills
                    .entry(fill.request)
                    .or_default()
                    .extend(fill.entries.iter().map(|&span| LandedStageFill {
                        store: fill.destination,
                        span,
                        accepted: false,
                    }));
                self.wake_workers.insert(fill.worker);
            }
            if let Some((store, spans)) = self.pending_reads.remove(id) {
                let read = self
                    .radix
                    .lock()
                    .unwrap()
                    .store_promoted(store, &spans, now);
                self.stores[store].bytes_read = self.stores[store].bytes_read.saturating_add(read);
            }
            self.release_pending_pin(id);
        }
        self.settle_writes(now);
        done
    }

    pub fn take_completed(&mut self, owner: Owner) -> Option<HashSet<String>> {
        let mut completed = self.flows.take_completed(owner);
        // SPOTLAB: PP package 4. Logical layer-sliced transfers.
        if let Some(done) = self.kv_done.remove(&owner) {
            completed.get_or_insert_with(HashSet::new).extend(done);
        }
        if let Owner::Worker(worker) = owner {
            if !self.wake_workers.is_empty() && self.wake_workers.remove(&worker) {
                completed.get_or_insert_with(HashSet::new);
            }
        }
        completed
    }

    pub fn owners_with_completions(&self) -> Vec<Owner> {
        let mut owners = self.flows.owners_with_completions();
        owners.extend(self.wake_workers.iter().copied().map(Owner::Worker));
        // SPOTLAB: PP package 4.
        owners.extend(self.kv_done.iter().filter(|(_, s)| !s.is_empty()).map(|(o, _)| *o));
        owners.sort_by_key(|owner| match owner {
            Owner::Worker(w) => (0, *w),
            Owner::Handoff => (1, 0),
            Owner::Write => (2, 0),
            Owner::External => (3, 0),
            // SPOTLAB: patch 8
            Owner::Migration => (4, 0),
        });
        owners.dedup();
        owners
    }

    pub fn next_completion_delay(&mut self) -> Option<f64> {
        self.flows.next_completion_delay()
    }

    /// Projected remaining time for `request`'s promotions on `worker`,
    /// tiers taken serially.
    pub fn estimate_promotion_remaining(&mut self, worker: WorkerId, request: &str) -> f64 {
        let n = self.num_tiers(worker);
        (0..n)
            .map(|i| self.flows.estimate_remaining(&promotion_id(request, i)))
            .sum()
    }

    pub fn estimate_remaining(&mut self, id: &str) -> f64 {
        self.flows.estimate_remaining(id)
    }

    /// Apply store-capacity evictions deferred until a completed pinned
    /// reader has rechecked its source.
    pub fn settle_source_pins(&mut self) {
        let stores: Vec<_> = self.deferred_store_trims.drain().collect();
        for store in stores {
            let evicted = self.radix.lock().unwrap().trim_store_after_unpin(store);
            self.cascade_batch(store, evicted);
        }
    }

    pub fn record_partial_landing(&mut self) {
        self.partial_landings += 1;
    }

    pub fn pin_stalls(&self) -> u64 {
        self.radix.lock().unwrap().pin_stalls()
    }

    /// Per-store occupancy in blocks, by store name (summed over instances).
    pub fn occupancy_by_name(&self) -> HashMap<String, u64> {
        let r = self.radix.lock().unwrap();
        let mut out = HashMap::new();
        for (i, s) in self.stores.iter().enumerate() {
            *out.entry(s.name.clone()).or_insert(0) += r.store_held(i) as u64;
        }
        out
    }

    /// Per-store-name totals over instances: `(capacity_blocks, held
    /// blocks, bytes_written, bytes_read, dead_bytes, evictions, expired)`.
    pub fn store_totals(&self) -> Vec<(String, StoreTotals)> {
        let r = self.radix.lock().unwrap();
        let mut out: Vec<(String, StoreTotals)> = Vec::new();
        for (i, s) in self.stores.iter().enumerate() {
            let t = match out.iter_mut().find(|(n, _)| *n == s.name) {
                Some((_, t)) => t,
                None => {
                    out.push((s.name.clone(), StoreTotals::default()));
                    &mut out.last_mut().unwrap().1
                }
            };
            t.instances += 1;
            t.capacity_blocks += s.capacity_blocks;
            t.held_blocks += r.store_held(i) as u64;
            t.bytes_written += s.bytes_written;
            t.bytes_read += s.bytes_read;
            t.dead_bytes += s.dead_bytes;
            t.evictions += s.num_evictions;
            t.expired += s.num_expired;
        }
        out
    }

    /// Per-edge-name totals over instances: `(instances, capacity per
    /// instance, bytes moved)`.
    pub fn edge_totals(&self) -> Vec<(String, EdgeTotals)> {
        let mut out: Vec<(String, EdgeTotals)> = Vec::new();
        for e in self.flows.edges() {
            let t = match out.iter_mut().find(|(n, _)| *n == e.name) {
                Some((_, t)) => t,
                None => {
                    out.push((e.name.clone(), EdgeTotals::default()));
                    &mut out.last_mut().unwrap().1
                }
            };
            t.instances += 1;
            t.capacity = e.capacity;
            t.bytes_moved += e.bytes_moved;
        }
        out
    }
}

/// Totals over the instances of one store name.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StoreTotals {
    pub instances: u64,
    pub capacity_blocks: u64,
    pub held_blocks: u64,
    pub bytes_written: u64,
    pub bytes_read: u64,
    pub dead_bytes: u64,
    pub evictions: u64,
    pub expired: u64,
}

/// Totals over the instances of one edge name (both directions).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EdgeTotals {
    pub instances: u64,
    /// Capacity of one instance, bytes/s.
    pub capacity: f64,
    pub bytes_moved: f64,
}

/// SPOTLAB: PP package 4 (docs/design/pp.md §6.3). Layer-sliced KV
/// transport between workers whose members own contiguous layer ranges: a
/// PP prefill stage set to a PP1 decoder (P sources sharing one ingress), a
/// matched PP→PP migration (P corresponding pairs), and in general any
/// layer-to-member intersection (the SpotServe reconfiguration reuses it).
/// One logical transfer is reported once, at its last leg; legs are flows
/// with stable child ids ([`kv_leg_id`]) in source then destination slot
/// order, each over its source NIC egress (protocol sub-cap and total), the
/// core, and its destination NIC ingress, with the per-pair cap. A zero-byte
/// leg moves nothing and is not submitted; an all-zero transfer completes at
/// once without NIC work. Both ends need shared NICs: a PP transfer has no
/// NIC-off route.
impl MemoryGraph {
    /// Whether `w` is a multi-member (PP) worker of the graph.
    pub fn is_pp_worker(&self, w: WorkerId) -> bool {
        self.pp_members.contains_key(&w)
    }

    /// The nodes of `w`'s members in stage order (one for a PP1 worker).
    /// SPOTLAB: PP package 4 (review r3). How many member nodes `w` runs on
    /// (its actual width: a worker restarted smaller has fewer).
    pub fn kv_member_count(&self, w: WorkerId) -> usize {
        self.pp_members.get(&w).map_or(1, Vec::len)
    }

    fn kv_member_nodes(&self, w: WorkerId) -> Vec<usize> {
        match self.pp_members.get(&w) {
            Some(nodes) => nodes.clone(),
            None => vec![self.node_of[w]],
        }
    }

    /// SPOTLAB: PP recovery (b). Route and per-flow cap of a re-shard leg (a peer weight copy or
    /// a KV layer slice) from node `src` to node `dst`: the explicit PP fabric path of a PP KV
    /// migration leg (both NICs with the protocol's sub-cap edge, and the core edge), capped at
    /// `cap_bytes_per_s`. `protocol` is the one resolved with that cap (review r3, N7); `None`
    /// takes the NICs' migration, else hand-off, protocol.
    pub fn pp_fabric_route(
        &self,
        src: usize,
        dst: usize,
        protocol: Option<&str>,
        cap_bytes_per_s: Option<f64>,
    ) -> Result<(Path, Option<f64>), String> {
        let Some(proto) = protocol else {
            return self.kv_leg_route_inner(
                src,
                dst,
                KvTransferKind::Migration {
                    setup_s: 0.0,
                    cap_bytes_per_s,
                },
                false,
            );
        };
        for n in [src, dst] {
            if !self.nics.contains_key(&n) {
                return Err(format!("PP re-shard leg: node {n} has no shared NIC"));
            }
        }
        let mut path = Path::default();
        if src != dst {
            self.nic_leg_inner(src, Some(proto), true, &mut path, false)?;
            path.edges.extend(self.core_edge);
            self.nic_leg_inner(dst, Some(proto), false, &mut path, false)?;
        } else {
            self.check_node_live(src)?;
        }
        Ok((path, cap_bytes_per_s))
    }

    /// Route and per-leg cap of a multi-leg KV transfer leg from `src` to `dst` node.
    fn kv_leg_route_inner(
        &self,
        src: usize,
        dst: usize,
        kind: KvTransferKind,
        allow_dead: bool,
    ) -> Result<(Path, Option<f64>), String> {
        let nic_off = |n: usize| {
            format!(
                "PP KV transfer: node {n} has no shared NIC (PP transfers need NICs; \
                 [network] handoff_protocol \"off\" is not supported with PP)"
            )
        };
        let sn = self.nics.get(&src).ok_or_else(|| nic_off(src))?;
        if !self.nics.contains_key(&dst) {
            return Err(nic_off(dst));
        }
        let (proto, cap, setup) = match kind {
            KvTransferKind::Handoff => (sn.handoff_protocol.clone(), sn.handoff_flow_cap, 0.0),
            KvTransferKind::Migration { setup_s, cap_bytes_per_s } => (
                sn.migration_protocol.clone().or_else(|| sn.handoff_protocol.clone()),
                cap_bytes_per_s,
                setup_s.max(0.0),
            ),
        };
        let proto = proto.ok_or_else(|| {
            format!("PP KV transfer: node {src}'s NIC names no hand-off or migration protocol")
        })?;
        let mut path = Path::default();
        if src != dst {
            self.nic_leg_inner(src, Some(&proto), true, &mut path, allow_dead)?;
            path.edges.extend(self.core_edge);
            self.nic_leg_inner(dst, Some(&proto), false, &mut path, allow_dead)?;
        } else if !allow_dead {
            self.check_node_live(src)?;
        }
        path.latency += setup;
        Ok((path, cap))
    }

    /// Route and cap of a 1-leg KV transfer (`from_layers.len() == 1 && to_layers.len() == 1`).
    /// Uses node NICs when configured (matching `kv_leg_route_inner`), and falls back to the
    /// template/core route when `handoff_protocol = "off"` or on intra-node / bare graphs.
    fn kv_single_leg_route(
        &self,
        from: WorkerId,
        to: WorkerId,
        kind: KvTransferKind,
        allow_dead: bool,
    ) -> Result<(Path, Option<f64>), String> {
        match kind {
            KvTransferKind::Handoff => {
                let path = if let Some(p) = self.handoff_paths.get(&(from, to)) {
                    p.clone()
                } else {
                    let via = self.nic_protocol_between(from, to, |n| n.handoff_protocol.clone());
                    self.route_between_inner(from, to, via, allow_dead)?
                };
                let cap = self
                    .handoff_via_nics(from, to)
                    .then(|| self.nics.get(&self.node_of[from]))
                    .flatten()
                    .and_then(|n| n.handoff_flow_cap);
                Ok((path, cap))
            }
            KvTransferKind::Migration { setup_s, cap_bytes_per_s } => {
                let mut path = self.migration_route(from, to, allow_dead)?;
                path.latency += setup_s.max(0.0);
                Ok((path, cap_bytes_per_s))
            }
        }
    }

    fn plan_single_kv_transfer(
        &self,
        id: &str,
        spec: &KvTransferSpec<'_>,
        allow_dead: bool,
    ) -> Result<(KvLeg, Path, Option<f64>), String> {
        self.check_gpu_inner(spec.from, allow_dead)?;
        self.check_gpu_inner(spec.to, allow_dead)?;
        let (sn, dn) = (self.kv_member_count(spec.from), self.kv_member_count(spec.to));
        if sn != 1 || dn != 1 {
            return Err(format!(
                "KV transfer {id}: worker {} has {sn} members for 1 layer counts, worker {} has {dn} for 1",
                spec.from, spec.to
            ));
        }
        let (fl, tl) = (spec.from_layers[0], spec.to_layers[0]);
        if fl == 0 || tl == 0 {
            return Err("KV transfer plan: every member must own at least one layer".into());
        }
        if fl != tl {
            return Err(format!(
                "KV transfer plan: source owns {fl} layers, destination {tl}"
            ));
        }
        let (path, cap) = self.kv_single_leg_route(spec.from, spec.to, spec.kind, allow_dead)?;
        let leg = KvLeg {
            id: id.to_string(),
            src_slot: 0,
            dst_slot: 0,
            src_node: self.node_of[spec.from],
            dst_node: self.node_of[spec.to],
            layers: fl,
            bytes: spec.bytes,
            moved: 0,
        };
        Ok((leg, path, cap))
    }

    /// The legs of `spec` as logical transfer `id`, with their routes and
    /// caps (nothing submitted).
    pub fn plan_kv_transfer(
        &self,
        id: &str,
        spec: &KvTransferSpec<'_>,
    ) -> Result<Vec<(KvLeg, Path, Option<f64>)>, String> {
        self.plan_kv_transfer_inner(id, spec, false)
    }

    fn plan_kv_transfer_inner(
        &self,
        id: &str,
        spec: &KvTransferSpec<'_>,
        allow_dead: bool,
    ) -> Result<Vec<(KvLeg, Path, Option<f64>)>, String> {
        if spec.from_layers.len() == 1 && spec.to_layers.len() == 1 {
            return Ok(vec![self.plan_single_kv_transfer(id, spec, allow_dead)?]);
        }
        self.check_gpu_inner(spec.from, allow_dead)?;
        self.check_gpu_inner(spec.to, allow_dead)?;
        let (sn, dn) = (self.kv_member_nodes(spec.from), self.kv_member_nodes(spec.to));
        if sn.len() != spec.from_layers.len() || dn.len() != spec.to_layers.len() {
            return Err(format!(
                "KV transfer {id}: worker {} has {} members for {} layer counts, worker {} has {} for {}",
                spec.from,
                sn.len(),
                spec.from_layers.len(),
                spec.to,
                dn.len(),
                spec.to_layers.len()
            ));
        }
        layer_leg_plan(spec.from_layers, spec.to_layers, spec.bytes)?
            .into_iter()
            .map(|(i, j, layers, bytes)| {
                let (path, cap) = self.kv_leg_route_inner(sn[i], dn[j], spec.kind, allow_dead)?;
                Ok((
                    KvLeg {
                        id: kv_leg_id(id, i, j),
                        src_slot: i,
                        dst_slot: j,
                        src_node: sn[i],
                        dst_node: dn[j],
                        layers,
                        bytes,
                        moved: 0,
                    },
                    path,
                    cap,
                ))
            })
            .collect()
    }

    /// Start logical KV transfer `id` of `spec` now; returns its legs. An id
    /// already in flight (or completed and uncollected) is an error, as is
    /// a leg with no route; nothing is submitted then.
    ///
    /// Fast path: when `from_layers.len() == 1 && to_layers.len() == 1`,
    /// submits one flow directly under `id` (no `@0>0` leg allocation, no
    /// `kv_leg_parent` entry, no `group_alone_s` scratch clone).
    pub fn submit_kv_transfer(
        &mut self,
        id: &str,
        spec: &KvTransferSpec<'_>,
        now: f64,
    ) -> Result<Vec<KvLeg>, String> {
        let owner = spec.kind.owner();
        if self.kv_transfers.contains_key(id)
            || self.kv_single.contains_key(id)
            || self.kv_done.get(&owner).is_some_and(|s| s.contains(id))
            || self.flows.id_taken(id, owner)
        {
            return Err(format!("KV transfer {id} is already in flight"));
        }
        if let KvTransferKind::Migration { cap_bytes_per_s: Some(c), .. } = spec.kind {
            if !(c > 0.0) {
                return Err(format!("KV transfer {id}: rate cap must be > 0"));
            }
        }
        // Fast path for 1-leg transfers (`W = 1` P/D and migration hot path).
        if spec.from_layers.len() == 1 && spec.to_layers.len() == 1 {
            let (leg, path, cap) = self.plan_single_kv_transfer(id, spec, false)?;
            if leg.bytes > 0 && cap.is_some_and(|c| !(c > 0.0)) {
                return Err(format!(
                    "KV transfer {id}: leg {}: rate cap must be > 0",
                    leg.id
                ));
            }
            if leg.bytes == 0 {
                self.kv_ended_legs.insert(id.to_string(), vec![leg.clone()]);
                self.kv_done.entry(owner).or_default().insert(id.to_string());
            } else {
                self.flows.try_submit_capped(
                    id.to_string(),
                    owner,
                    path.edges,
                    leg.bytes,
                    path.latency,
                    cap,
                    now,
                )?;
                let deadline = self.worker_deadlines.get(&spec.from).copied();
                self.flows.tag(id, Some(spec.from), deadline);
                self.kv_single.insert(
                    id.to_string(),
                    KvSingle {
                        from: spec.from,
                        leg: leg.clone(),
                    },
                );
            }
            return Ok(vec![leg]);
        }
        let plan = self.plan_kv_transfer(id, spec)?;
        let alone_s = self.flows.group_alone_s(
            &plan
                .iter()
                .filter(|(leg, _, _)| leg.bytes > 0)
                .map(|(leg, path, cap)| PendingFlow {
                    path: path.edges.clone(),
                    bytes: leg.bytes as f64,
                    latency: path.latency,
                    cap: *cap,
                    class: spec.kind.class(),
                    deadline: None,
                })
                .collect::<Vec<_>>(),
        );
        // Validate every leg before submitting any (review): a refused leg
        // leaves nothing behind.
        if let Some((leg, _, _)) = plan
            .iter()
            .find(|(leg, _, _)| leg.bytes > 0 && (self.flows.id_taken(&leg.id, owner) || self.kv_leg_parent.contains_key(&leg.id)))
        {
            return Err(format!("KV transfer {id}: leg {} is already in flight", leg.id));
        }
        if let Some((leg, _, _)) = plan.iter().find(|(leg, _, cap)| leg.bytes > 0 && cap.is_some_and(|c| !(c > 0.0))) {
            return Err(format!("KV transfer {id}: leg {}: rate cap must be > 0", leg.id));
        }
        let deadline = self.worker_deadlines.get(&spec.from).copied();
        let mut left = BTreeSet::new();
        for (k, (leg, path, cap)) in plan.iter().enumerate() {
            if leg.bytes == 0 {
                continue;
            }
            self.flows
                .try_submit_capped(leg.id.clone(), owner, path.edges.clone(), leg.bytes, path.latency, *cap, now)?;
            self.flows.tag(&leg.id, Some(spec.from), deadline);
            self.kv_leg_parent.insert(leg.id.clone(), id.to_string());
            left.insert(k);
        }
        let legs: Vec<KvLeg> = plan.into_iter().map(|(leg, _, _)| leg).collect();
        if left.is_empty() {
            let mut ended = legs.clone();
            for l in &mut ended {
                l.moved = l.bytes;
            }
            self.kv_ended_legs.insert(id.to_string(), ended);
            self.kv_done.entry(owner).or_default().insert(id.to_string());
        } else {
            self.kv_transfers.insert(
                id.to_string(),
                KvTransfer {
                    owner,
                    from: spec.from,
                    legs: legs.clone(),
                    left,
                    stat: None,
                    alone_s,
                },
            );
        }
        Ok(legs)
    }

    /// Whether `id` is a KV transfer in flight or completed and not yet
    /// collected.
    pub fn is_kv_transfer(&self, id: &str) -> bool {
        self.kv_transfers.contains_key(id)
            || self.kv_single.contains_key(id)
            || self.kv_done.values().any(|s| s.contains(id))
    }

    /// Fold leg completions `done` (from [`Flows::advance`]) into their
    /// logical transfers: single-leg transfers record their moved bytes and
    /// leave their completion/stat directly on `Flows`; multi-leg transfers
    /// withdraw individual leg completions and queue the logical id at the
    /// last leg.
    fn absorb_kv_legs(&mut self, done: &[(Owner, String)]) {
        if self.kv_single.is_empty() && self.kv_leg_parent.is_empty() {
            return;
        }
        for (owner, leg) in done {
            if let Some(mut single) = self.kv_single.remove(leg) {
                single.leg.moved = single.leg.bytes;
                self.kv_ended_legs.insert(leg.clone(), vec![single.leg]);
                continue;
            }
            let Some(id) = self.kv_leg_parent.remove(leg) else {
                continue;
            };
            self.flows.take_completion(*owner, leg);
            let stat = self.flows.take_flow_stat(leg);
            let Some(t) = self.kv_transfers.get_mut(&id) else {
                continue;
            };
            if let Some(k) = t.legs.iter().position(|l| &l.id == leg) {
                t.left.remove(&k);
                t.legs[k].moved = t.legs[k].bytes;
            }
            if let Some(s) = stat {
                t.stat = Some(match t.stat.take() {
                    None => s,
                    Some(a) => fold_leg_stat(a, s),
                });
            }
            if t.left.is_empty() {
                let t = self.kv_transfers.remove(&id).expect("present");
                if let Some(mut s) = t.stat {
                    // Slowdown against the whole transfer alone, not each
                    // leg alone: sibling legs sharing an edge are not contention.
                    s.alone_s = t.alone_s;
                    let took = s.completed_at - s.submitted_at;
                    s.slowdown = if t.alone_s > 0.0 { took / t.alone_s } else { 1.0 };
                    self.kv_stats.insert(id.clone(), s);
                }
                self.kv_ended_legs.insert(id.clone(), t.legs);
                self.kv_done.entry(t.owner).or_default().insert(id);
            }
        }
    }

    /// Abandon logical KV transfer `id`: cancel its leg(s) still moving.
    /// Returns its legs with the bytes each moved (completed legs whole);
    /// `None` when `id` is not a KV transfer in flight or uncollected. The
    /// legs stay readable with [`Self::take_kv_legs`] until collected.
    pub fn cancel_kv_transfer(&mut self, id: &str) -> Option<Vec<KvLeg>> {
        if let Some(mut single) = self.kv_single.remove(id) {
            let left = self.flows.cancel_remaining(id).unwrap_or(0.0);
            single.leg.moved = single.leg.bytes.saturating_sub(left.round() as u64);
            let legs = vec![single.leg];
            self.kv_ended_legs.insert(id.to_string(), legs.clone());
            return Some(legs);
        }
        if let Some(mut t) = self.kv_transfers.remove(id) {
            for k in std::mem::take(&mut t.left) {
                let leg = &mut t.legs[k];
                self.kv_leg_parent.remove(&leg.id);
                let left = self.flows.cancel_remaining(&leg.id).unwrap_or(0.0);
                leg.moved = leg.bytes.saturating_sub(left.round() as u64);
            }
            self.kv_ended_legs.insert(id.to_string(), t.legs.clone());
            return Some(t.legs);
        }
        for set in self.kv_done.values_mut() {
            if set.remove(id) {
                self.kv_stats.remove(id);
                return self.kv_ended_legs.get(id).cloned();
            }
        }
        if self.flows.take_completion(Owner::Handoff, id)
            || self.flows.take_completion(Owner::Migration, id)
        {
            self.flows.take_flow_stat(id);
            return self.kv_ended_legs.get(id).cloned();
        }
        None
    }

    /// The legs of an ended transfer (completed, collected or cancelled),
    /// with their moved bytes, drained.
    pub fn take_kv_legs(&mut self, id: &str) -> Option<Vec<KvLeg>> {
        self.kv_ended_legs.remove(id)
    }

    /// Completion record of a delivered transfer `id`, drained: a
    /// layer-sliced transfer's folds its legs' (submitted at the first,
    /// completed at the last; deadline met only if every leg met it, the
    /// smallest slack, the largest slowdown); else the flow's own.
    pub fn take_transfer_stat(&mut self, id: &str) -> Option<FlowStat> {
        self.kv_stats.remove(id).or_else(|| self.flows.take_flow_stat(id))
    }

    /// Seconds logical transfer `spec` would take from now: its legs enter
    /// together and share every edge with each other and the flows in
    /// flight, which run forward with no other arrivals
    /// ([`Flows::project_group_admission_at`]); done at its last leg. Zero
    /// for a transfer with no bytes. Read-only: survives [`Self::end_node`]
    /// using the retained NIC edges.
    pub fn estimate_kv_transfer(&self, spec: &KvTransferSpec<'_>) -> Result<f64, String> {
        if spec.from_layers.len() == 1 && spec.to_layers.len() == 1 {
            let (leg, path, cap) = self.plan_single_kv_transfer("estimate", spec, true)?;
            if leg.bytes == 0 {
                return Ok(0.0);
            }
            let pending = PendingFlow {
                path: path.edges,
                bytes: leg.bytes as f64,
                latency: path.latency,
                cap,
                class: spec.kind.class(),
                deadline: self.worker_deadlines.get(&spec.from).copied(),
            };
            let a = self.flows.project_admission(&|_| false, usize::MAX, &[pending])[0];
            return Ok(if a.end.is_finite() {
                a.end - self.flows.now()
            } else {
                f64::INFINITY
            });
        }
        let legs = self.kv_pending_legs(spec, true)?;
        if legs.is_empty() {
            return Ok(0.0);
        }
        let a = self
            .flows
            .project_group_admission_at(self.flows.now(), &|_| None, usize::MAX, &[legs])[0];
        Ok(if a.end.is_finite() { a.end - self.flows.now() } else { f64::INFINITY })
    }

    fn kv_pending_legs(
        &self,
        spec: &KvTransferSpec<'_>,
        allow_dead: bool,
    ) -> Result<Vec<PendingFlow>, String> {
        let deadline = self.worker_deadlines.get(&spec.from).copied();
        Ok(self
            .plan_kv_transfer_inner("estimate", spec, allow_dead)?
            .into_iter()
            .filter(|(leg, _, _)| leg.bytes > 0)
            .map(|(leg, path, cap)| PendingFlow {
                path: path.edges,
                bytes: leg.bytes as f64,
                latency: path.latency,
                cap,
                class: spec.kind.class(),
                deadline,
            })
            .collect())
    }

    /// Projected admission of KV copies through a source queue of `slots`
    /// slots: the in-flight logical transfers `active` hold a slot each until
    /// their last leg completes; each of `pending`, in order, enters as one
    /// group once a slot frees. Requested at `now`. Read-only: survives
    /// [`Self::end_node`] using the retained NIC edges.
    pub fn project_kv_queue(
        &self,
        active: &[String],
        slots: usize,
        pending: &[KvTransferSpec<'_>],
        now: f64,
    ) -> Result<Vec<Admitted>, String> {
        // Fast path when every active and pending transfer is a non-zero 1-leg flow.
        if self.kv_leg_parent.is_empty()
            && pending
                .iter()
                .all(|s| s.from_layers.len() == 1 && s.to_layers.len() == 1 && s.bytes > 0)
        {
            let mut flows = Vec::with_capacity(pending.len());
            for s in pending {
                let (leg, path, cap) = self.plan_single_kv_transfer("estimate", s, true)?;
                flows.push(PendingFlow {
                    path: path.edges,
                    bytes: leg.bytes as f64,
                    latency: path.latency,
                    cap,
                    class: s.kind.class(),
                    deadline: self.worker_deadlines.get(&s.from).copied(),
                });
            }
            return Ok(self
                .flows
                .project_admission_at(now, &|id| active.iter().any(|a| a == id), slots, &flows));
        }
        let groups = pending
            .iter()
            .map(|s| self.kv_pending_legs(s, true))
            .collect::<Result<Vec<_>, String>>()?;
        let key_of = |flow: &str| -> Option<u64> {
            let logical = self.kv_leg_parent.get(flow).map(String::as_str).unwrap_or(flow);
            active.iter().position(|a| a == logical).map(|k| k as u64)
        };
        // A zero-byte transfer completes as it enters, once a slot frees.
        Ok(self.flows.project_group_admission_at(now, &key_of, slots, &groups))
    }

    /// The deadline-tagged source of in-flight transfer `id`'s legs.
    pub fn kv_transfer_source(&self, id: &str) -> Option<WorkerId> {
        self.kv_transfers
            .get(id)
            .map(|t| t.from)
            .or_else(|| self.kv_single.get(id).map(|s| s.from))
    }
}

/// Fold two leg completion records of one logical transfer.
fn fold_leg_stat(a: FlowStat, b: FlowStat) -> FlowStat {
    let met = match (a.deadline_met, b.deadline_met) {
        (Some(x), Some(y)) => Some(x && y),
        (x, None) => x,
        (None, y) => y,
    };
    let slack = match (a.slack_at_completion, b.slack_at_completion) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (x, None) => x,
        (None, y) => y,
    };
    FlowStat {
        class: a.class,
        deadline_t: a.deadline_t.or(b.deadline_t),
        submitted_at: a.submitted_at.min(b.submitted_at),
        completed_at: a.completed_at.max(b.completed_at),
        alone_s: a.alone_s.max(b.alone_s),
        slowdown: a.slowdown.max(b.slowdown),
        deadline_met: met,
        slack_at_completion: slack,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{HardwareConfig, MemoryConfig, MemoryTemplate, ParallelConfig};
    use crate::kv_cache::KVCacheManager;
    use crate::request::Request;

    fn hardware(memory: &str, gpus_per_node: u32) -> HardwareConfig {
        let mut m: MemoryTemplate = toml::from_str(memory).unwrap();
        m.gpus_per_node = Some(gpus_per_node);
        m.validate().unwrap();
        HardwareConfig {
            name: "test".into(),
            flops_fp4: None,
            flops_fp8: None,
            flops_bf16: Some(1e15),
            flops_fp16: Some(1e15),
            memory_bandwidth: 1e12,
            memory_capacity: 80_000_000_000,
            memory: Some(m),
            fabric: None,
        }
    }

    const MEM: &str = r#"
[[stores]]
name = "host"
per = "node"
capacity = 1000
[[stores]]
name = "local"
per = "gpu"
capacity = 100
[[stores]]
name = "nvme"
per = "node"
capacity = 10000
bandwidth = 5
[[junctions]]
name = "port"
per = "gpu"
[[links]]
name = "pcie"
from = "gpu"
to = "port"
bandwidth = 10
[[links]]
name = "port-host"
from = "port"
to = "host"
bandwidth = 1000
[[links]]
name = "port-nvme"
from = "port"
to = "nvme"
bandwidth = 1000
[[links]]
name = "c2c"
from = "gpu"
to = "local"
bandwidth = 20
[[links]]
name = "nic"
from = "gpu"
to = "network"
bandwidth = 3
"#;

    const CLUSTER_MEM: &str = r#"
gpus_per_node = 1
[[stores]]
name = "pool"
per = "cluster"
capacity = 1000
bandwidth = 10
stripe = 2
latency = 2
[[links]]
name = "nic"
from = "gpu"
to = "network"
bandwidth = 100
latency = 0.5
[[links]]
name = "core"
from = "network"
to = "pool"
bandwidth = 100
latency = 0.25
"#;

    fn cluster(tiers: &[&str], num_workers: u32, tp: u32, gpus_per_node: u32) -> ClusterSpec {
        let sel: MemoryConfig = toml::from_str(&format!(
            "tiers = [{}]",
            tiers
                .iter()
                .map(|t| format!("\"{t}\""))
                .collect::<Vec<_>>()
                .join(", ")
        ))
        .unwrap();
        ClusterSpec {
            hardware: hardware(MEM, gpus_per_node),
            parallel: ParallelConfig {
                tp,
                ep: 1,
                dp_attention: false,
            },
            num_workers,
            memory: sel,
            step_cost: Default::default(),
            replicas_per_node: None,
            pricer: None,
        }
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    /// Build with 10 bytes per block (block size 1, 10 B per token).
    fn build10(pools: &[&ClusterSpec], core: Option<f64>) -> Result<MemoryGraph, String> {
        MemoryGraph::build(pools, 1, Arc::new(|t| 10 * t as u64), core)
    }

    /// The one-block span of `hash` (a root child of its own), inserting it
    /// if new.
    fn sp(g: &MemoryGraph, hash: u64) -> Span {
        let mut r = g.radix.lock().unwrap();
        let path = r.insert(&[hash]);
        Span {
            node: path.segs[0].node,
            start: 0,
            end: 1,
        }
    }

    fn holds(g: &MemoryGraph, w: WorkerId, hash: u64) -> bool {
        g.holds(w, sp(g, hash))
    }

    fn tier_holding(g: &MemoryGraph, w: WorkerId, hash: u64) -> Option<usize> {
        g.tier_holding(w, sp(g, hash))
    }

    fn store_resident(g: &MemoryGraph, s: StoreId, hash: u64) -> bool {
        g.radix.lock().unwrap().store_resident_hash(s, hash)
    }

    fn store_contains(g: &MemoryGraph, s: StoreId, hash: u64) -> bool {
        g.radix.lock().unwrap().store_contains_hash(s, hash)
    }

    fn set_outlook(g: &MemoryGraph, hash: u64, t: Option<f64>) {
        let mut r = g.radix.lock().unwrap();
        let path = r.insert(&[hash]);
        r.set_outlook(&path, t, 1);
    }

    const PEER_MEM: &str = r#"
[[stores]]
name = "peer_hbm"
per = "node"
kind = "peer_hbm"
[[links]]
name = "nvlink"
from = "gpu"
to = "switch"
bandwidth = 900
"#;

    fn peer_managers(
        workers: u32,
        gpus_per_node: u32,
        hbm_blocks: u64,
        pin: bool,
    ) -> (SharedMemoryGraph, Vec<KVCacheManager>) {
        peer_managers_with_block_size(workers, gpus_per_node, hbm_blocks, pin, 1)
    }

    fn peer_managers_with_block_size(
        workers: u32,
        gpus_per_node: u32,
        hbm_blocks: u64,
        pin: bool,
        block_size: u32,
    ) -> (SharedMemoryGraph, Vec<KVCacheManager>) {
        let kv_bytes = move |tokens: u32| 10 * tokens.div_ceil(block_size) as u64;
        let memory = if pin {
            PEER_MEM.to_string()
        } else {
            PEER_MEM.replace("kind = \"peer_hbm\"", "kind = \"peer_hbm\"\npin = false")
        };
        let mut cluster = cluster(&[], workers, 1, gpus_per_node);
        cluster.hardware = hardware(&memory, gpus_per_node);
        cluster.memory = toml::from_str("tiers = [\"peer_hbm\"]").unwrap();
        let graph = MemoryGraph::build(&[&cluster], block_size, Arc::new(kv_bytes), None)
            .unwrap()
            .shared_handle();
        let managers = (0..workers as usize)
            .map(|worker| {
                KVCacheManager::new(hbm_blocks * 10, block_size, kv_bytes, 0, true)
                    .with_memory(graph.clone(), worker)
            })
            .collect();
        (graph, managers)
    }

    fn request(id: &str, hashes: &[u64]) -> Request {
        let mut request = Request::new(id.to_string(), 0, 0.0, hashes.len() as u32 + 1, 1);
        request.prompt_block_hashes = hashes.to_vec();
        request
    }

    #[test]
    fn peer_lookup_finds_only_a_same_node_siblings_hbm() {
        let (_graph, mut managers) = peer_managers(3, 2, 2, true);
        let mut source = request("source", &[7]);
        managers[0].allocate_blocks(&mut source, 1).unwrap();
        managers[0].free_request(&mut source);

        let probe = request("probe", &[7]);
        let same_node = managers[1].peek_prefix_cache(&probe);
        assert_eq!(same_node.total_cached_tokens, 1);
        assert_eq!(same_node.tier_spans.len(), 1);
        assert_eq!(same_node.tier_spans[0].source, TierSource::PeerHbm(0));
        assert_eq!(same_node.tier_spans[0].tier, 0);

        let other_node = managers[2].peek_prefix_cache(&probe);
        assert_eq!(other_node.total_cached_tokens, 0);
        assert!(other_node.tier_spans.is_empty());
    }

    #[test]
    fn peer_promotions_use_and_contend_on_the_source_nvlink_port() {
        let (graph, mut managers) = peer_managers(3, 4, 2, true);
        let mut source = request("source", &[1]);
        managers[0].allocate_blocks(&mut source, 1).unwrap();
        managers[0].free_request(&mut source);

        for (worker, id) in [(1usize, "a"), (2, "b")] {
            let mut req = request(id, &[1]);
            let lookup = managers[worker].peek_prefix_cache(&req);
            if worker == 1 {
                assert!(close(
                    managers[worker].estimate_fetch(&lookup),
                    10.0 / 900.0
                ));
            }
            req.num_cached_tokens = 1;
            managers[worker]
                .reserve_blocks_for_transfer(&mut req, 1)
                .unwrap();
            managers[worker].start_transfer(id.to_string(), &lookup, &[1], 0.0);
        }
        assert!(close(
            managers[1].estimate_remaining_time("a"),
            20.0 / 900.0
        ));
        assert!(close(
            managers[2].estimate_remaining_time("b"),
            20.0 / 900.0
        ));
        let g = graph.lock().unwrap();
        assert_eq!(g.peer_hbm_bytes_promoted, 20);
        let nvlink = g
            .edge_totals()
            .into_iter()
            .find(|(n, _)| n == "nvlink")
            .unwrap();
        assert_eq!(nvlink.1.capacity, 900.0);
    }

    #[test]
    fn a_pinned_peer_fetch_blocks_source_eviction_until_it_drains() {
        let (graph, mut managers) = peer_managers(2, 2, 1, true);
        let mut source = request("source", &[1]);
        managers[0].allocate_blocks(&mut source, 1).unwrap();
        managers[0].free_request(&mut source);

        let mut fetch = request("fetch", &[1]);
        let lookup = managers[1].peek_prefix_cache(&fetch);
        fetch.num_cached_tokens = 1;
        managers[1]
            .reserve_blocks_for_transfer(&mut fetch, 1)
            .unwrap();
        managers[1].start_transfer("fetch".into(), &lookup, &[1], 0.0);

        let mut replacement = request("replacement", &[9]);
        assert!(managers[0].allocate_blocks(&mut replacement, 1).is_none());
        assert!(graph.lock().unwrap().pin_stalls() > 0);

        let done = managers[1].advance_transfers(1.0).unwrap();
        assert_eq!(done.hbm.get("fetch"), Some(&1));
        assert!(managers[0].allocate_blocks(&mut replacement, 1).is_some());
    }

    #[test]
    fn a_pinned_peer_fetch_preserves_session_free_runs_during_sibling_eviction() {
        let (_graph, mut managers) = peer_managers(2, 2, 3, true);

        // A closed-loop session first frees a three-block step, then re-enters
        // and frees its shorter two-block prefix. The source HBM consequently
        // has adjacent free runs with different recency stamps.
        let mut long_step = request("long", &[1, 2, 3]);
        managers[0].allocate_blocks(&mut long_step, 3).unwrap();
        managers[0].free_request(&mut long_step);
        let mut short_step = request("short", &[1, 2]);
        managers[0].allocate_blocks(&mut short_step, 2).unwrap();
        managers[0].free_request(&mut short_step);

        // A sibling promotes the first block. The source may still recycle
        // the unpinned suffix while that fetch is in flight.
        let mut fetch = request("fetch", &[1]);
        let lookup = managers[1].peek_prefix_cache(&fetch);
        assert_eq!(lookup.total_cached_tokens, 1);
        assert_eq!(lookup.tier_spans[0].source, TierSource::PeerHbm(0));
        fetch.num_cached_tokens = 1;
        managers[1]
            .reserve_blocks_for_transfer(&mut fetch, 1)
            .unwrap();
        managers[1].start_transfer("fetch".into(), &lookup, &[1], 0.0);

        let mut first_replacement = request("replace-1", &[9]);
        managers[0]
            .allocate_blocks(&mut first_replacement, 1)
            .expect("the unpinned session suffix remains evictable");

        let done = managers[1].advance_transfers(1.0).unwrap();
        assert_eq!(done.hbm.get("fetch"), Some(&1));

        // Once the pin drains, the two remaining session blocks are both
        // ordinary eviction candidates. Their order must not retain an
        // overlapping/stale run after the first sibling eviction.
        let mut second_replacement = request("replace-2", &[10, 11]);
        managers[0]
            .allocate_blocks(&mut second_replacement, 2)
            .expect("source eviction order remains consistent after unpin");
    }

    fn start_peer_fetch(manager: &mut KVCacheManager, request: &mut Request, now: f64) {
        let lookup = manager.peek_prefix_cache(request);
        assert!(lookup.needs_promotion());
        request.num_cached_tokens = lookup.total_cached_tokens;
        manager
            .reserve_blocks_for_transfer(request, lookup.total_cached_tokens)
            .unwrap();
        manager.start_transfer(
            request.request_id.clone(),
            &lookup,
            &request.prompt_block_hashes,
            now,
        );
    }

    #[test]
    fn unpinned_peer_fetch_rejects_a_surviving_duplicate_of_its_recycled_source() {
        let (_graph, mut managers) = peer_managers(2, 2, 2, false);
        let mut first = request("first", &[1]);
        let mut duplicate = request("duplicate", &[1]);
        managers[0].allocate_blocks(&mut first, 1).unwrap();
        managers[0].allocate_blocks(&mut duplicate, 1).unwrap();
        managers[0].free_request(&mut first);

        let mut fetch = request("fetch", &[1]);
        start_peer_fetch(&mut managers[1], &mut fetch, 0.0);
        let mut replacement = request("replacement", &[9]);
        managers[0].allocate_blocks(&mut replacement, 1).unwrap();
        assert_eq!(managers[0].peek_prefix_cache(&fetch).hbm_tokens, 1);

        let done = managers[1].advance_transfers(1.0).unwrap();
        assert_eq!(done.hbm["fetch"], 0);
        assert_eq!(managers[1].publish_transferred_blocks(&mut fetch, 0), 0);
        assert_eq!(managers[1].peek_prefix_cache(&fetch).hbm_tokens, 0);
    }

    #[test]
    fn faster_peer_extension_does_not_strand_the_original_readers_pins() {
        let (_graph, mut managers) = peer_managers(2, 2, 4, true);
        let mut source = request("source", &[1, 2, 3, 4]);
        managers[0].allocate_blocks(&mut source, 4).unwrap();
        managers[0].free_request(&mut source);

        let mut original = request("original", &[1, 2, 3]);
        start_peer_fetch(&mut managers[1], &mut original, 0.0);
        assert_eq!(managers[0].num_free_blocks(), 1);
        let mut extension = request("extension", &[1, 2, 3, 4]);
        let lookup = managers[1].peek_prefix_cache(&extension);
        assert_eq!(lookup.in_flight_tokens, 3);
        assert_eq!(lookup.promote_tokens_per_tier, vec![1]);
        start_peer_fetch(&mut managers[1], &mut extension, 1.0 / 900.0);
        assert_eq!(managers[0].num_free_blocks(), 0);

        let done = managers[1].advance_transfers(25.0 / 900.0).unwrap();
        assert_eq!(done.hbm.get("original"), None);
        assert_eq!(done.hbm["extension"], 4);
        managers[1].publish_transferred_blocks(&mut extension, 4);
        assert_eq!(managers[1].peek_prefix_cache(&extension).hbm_tokens, 4);
        assert_eq!(managers[0].num_free_blocks(), 1);

        let done = managers[1].advance_transfers(1.0).unwrap();
        assert_eq!(done.hbm["original"], 3);
        managers[1].publish_transferred_blocks(&mut original, 3);
        assert_eq!(managers[0].num_free_blocks(), 4);
        let mut replacement = request("replacement", &[5, 6, 7, 8]);
        managers[0].allocate_blocks(&mut replacement, 4).unwrap();
    }

    #[test]
    fn partial_prefill_releases_its_own_copy_after_a_peer_promotion_fails() {
        let (graph, mut managers) = peer_managers_with_block_size(2, 2, 2, true, 16);
        let make = |id: &str| {
            let mut request = Request::new(id.into(), 0, 0.0, 17, 1);
            request.prompt_block_hashes = vec![1];
            request
        };
        let mut source = make("source");
        managers[0].allocate_blocks(&mut source, 16).unwrap();
        let mut running = make("running");
        managers[1].allocate_blocks(&mut running, 8).unwrap();
        running.num_computed_tokens = 8;
        assert_eq!(managers[1].peek_prefix_cache(&running).hbm_tokens, 0);
        let mut fetch = make("fetch");
        start_peer_fetch(&mut managers[1], &mut fetch, 0.0);
        managers[1].allocate_blocks(&mut running, 8).unwrap();

        graph.lock().unwrap().retire_worker(0);
        let done = managers[1].advance_transfers(1.0).unwrap();
        assert_eq!(done.hbm["fetch"], 0);
        managers[1].publish_transferred_blocks(&mut fetch, 0);
        fetch.num_cached_tokens = 0;
        managers[1].allocate_blocks(&mut fetch, 16).unwrap();
        managers[1].free_request(&mut running);
        assert_eq!(managers[1].num_free_blocks(), 1);

        let mut replacement = make("replacement");
        replacement.prompt_block_hashes = vec![9];
        managers[1].allocate_blocks(&mut replacement, 16).unwrap();
        assert_eq!(managers[1].peek_prefix_cache(&fetch).hbm_tokens, 16);
        managers[1].free_request(&mut fetch);
        assert_eq!(managers[1].num_free_blocks(), 1);
    }

    #[test]
    fn an_unpinned_evicted_source_partially_lands_and_recomputes() {
        let (graph, mut managers) = peer_managers(2, 2, 2, false);
        let mut source = request("source", &[1, 2]);
        managers[0].allocate_blocks(&mut source, 2).unwrap();
        managers[0].free_request(&mut source);

        let mut fetch = request("fetch", &[1, 2]);
        let lookup = managers[1].peek_prefix_cache(&fetch);
        assert_eq!(lookup.total_cached_tokens, 2);
        fetch.num_cached_tokens = 2;
        managers[1]
            .reserve_blocks_for_transfer(&mut fetch, 2)
            .unwrap();
        managers[1].start_transfer("fetch".into(), &lookup, &[1, 2], 0.0);

        // Reusing the first block splits the in-flight source's radix node;
        // allocating the divergent tail then evicts only its second block.
        let mut replacement = request("replacement", &[1, 9]);
        replacement.num_cached_tokens = 1;
        managers[0]
            .allocate_blocks(&mut replacement, 2)
            .expect("unpinned source is evictable while the fetch is in flight");

        let done = managers[1].advance_transfers(1.0).unwrap();
        assert_eq!(done.hbm.get("fetch"), Some(&1));
        managers[1].publish_transferred_blocks(&mut fetch, 1);
        fetch.num_cached_tokens = 1;
        fetch.num_computed_tokens = 1;
        assert_eq!(fetch.kv_blocks.len(), 1);
        assert_eq!(graph.lock().unwrap().partial_landings, 1);
        assert_eq!(managers[1].peek_prefix_cache(&fetch).hbm_tokens, 1);
        assert_eq!(
            managers[1].allocate_blocks(&mut fetch, 1),
            Some(1),
            "the missing suffix is recomputed"
        );
    }

    #[test]
    fn instantiates_per_gpu_and_per_node_stores_with_paths() {
        // 4 workers of tp=2 on 4-GPU nodes: two workers per node, two nodes.
        let c = cluster(&["local", "host", "nvme"], 4, 2, 4);
        let g = build10(&[&c], None).unwrap();
        assert_eq!(g.num_workers(), 4);
        assert_eq!(g.node_of(0), 0);
        assert_eq!(g.node_of(1), 0);
        assert_eq!(g.node_of(2), 1);
        // 4 private + 2 host + 2 nvme store instances.
        assert_eq!(g.stores().len(), 8);
        // Private: 100 bytes / 10 per block × tp 2 = 20 blocks; one hop.
        let t0 = &g.tiers(0)[0];
        assert_eq!(g.stores()[t0.store].capacity_blocks, 20);
        assert_eq!(t0.fetch_path.edges.len(), 1);
        assert_eq!(g.flows().edges()[t0.fetch_path.edges[0]].capacity, 40.0);
        // Node store: 100 blocks, shared by workers 0 and 1, not 2; two
        // hops (host → port → gpu).
        let host0 = g.tiers(0)[1].store;
        assert_eq!(g.tiers(1)[1].store, host0);
        assert_ne!(g.tiers(2)[1].store, host0);
        assert_eq!(g.stores()[host0].capacity_blocks, 100);
        assert_eq!(g.tiers(0)[1].fetch_path.edges.len(), 2);
        // The nvme path starts with the store's own throughput edge (5 per
        // node instance) and then shares the same port edge as host.
        let nv = &g.tiers(0)[2].fetch_path;
        assert_eq!(nv.edges.len(), 3);
        assert_eq!(g.flows().edges()[nv.edges[0]].capacity, 5.0);
        assert_eq!(nv.edges[2], g.tiers(0)[1].fetch_path.edges[1]);
    }

    #[test]
    fn cluster_store_is_shared_across_nodes_and_routes_over_nic_and_core() {
        let mut c = cluster(&["pool"], 4, 1, 1);
        c.hardware.memory = Some(toml::from_str(CLUSTER_MEM).unwrap());
        c.memory = toml::from_str("tiers = [\"pool\"]\n[capacity]\npool = 500").unwrap();
        let g = build10(&[&c], None).unwrap();

        assert_eq!(g.stores().len(), 1, "one store for the topology");
        assert_eq!(g.stores()[0].scope, Scope::Cluster);
        assert_eq!(g.stores()[0].owner, 0);
        assert_eq!(g.stores()[0].capacity_blocks, 50, "capacity override");
        assert_eq!(g.tiers(0)[0].store, g.tiers(3)[0].store);
        assert_ne!(g.node_of(0), g.node_of(3));

        let path = &g.tiers(3)[0].fetch_path;
        let names: Vec<&str> = path
            .edges
            .iter()
            .map(|&e| g.flows().edges()[e].name.as_str())
            .collect();
        assert_eq!(names, ["pool:store", "core", "nic"]);
        assert!(close(path.latency, 2.75), "store and link latency");
        assert_eq!(g.stores()[0].transfer_bandwidth, Some(20.0));
        assert_eq!(g.tiers(3)[0].write_path.edges.len(), 3);
        assert!(close(g.tiers(3)[0].write_path.latency, 2.75));
        // Four one-GPU nodes contribute 10 B/s each to the shared edge.
        assert_eq!(
            g.flows().edges()[g.stores()[0].throughput_edge.unwrap()].capacity,
            40.0
        );
        // One access can stripe over two bandwidth units, but no more.
        assert!(close(g.estimate_promotion(3, 0, 100), 2.75 + 5.0));
    }

    #[test]
    fn cluster_store_counts_reserved_nodes_once_when_workers_attach() {
        let mut c = cluster(&["pool"], 0, 1, 2);
        let mut template: MemoryTemplate =
            toml::from_str(&format!("{CLUSTER_MEM}\n[nic]\nbandwidth = 100")).unwrap();
        template.gpus_per_node = Some(2);
        let mut g = build10(&[], None).unwrap();
        let nic = template.nic.as_ref().unwrap();
        let first = g.add_nic_node(nic);
        let second = g.add_nic_node(nic);
        c.hardware.memory = Some(template);

        let fresh = g.next_node();
        for (node, expected) in [(second, 10.0), (first, 20.0), (first, 20.0), (fresh, 30.0)] {
            g.add_worker(&c, node).unwrap();
            let edge = g.stores()[0].throughput_edge.unwrap();
            assert_eq!(g.flows().edges()[edge].capacity, expected);
        }
    }

    #[test]
    fn mixed_cluster_store_counts_warm_and_runtime_pp_nodes_the_same() {
        let mut legacy = cluster(&["pool"], 1, 1, 1);
        legacy.hardware.memory = Some(toml::from_str(CLUSTER_MEM).unwrap());
        let mut pp = cluster(&[], 2, 1, 1);
        pp.hardware.memory = Some(toml::from_str("[nic]\nbandwidth = 100").unwrap());
        let build = |pp: &ClusterSpec| {
            MemoryGraph::build_with_pp(&[(&legacy, None), (pp, Some(2))], 1, Arc::new(|_| 10), None)
                .unwrap()
        };
        let bandwidth = |graph: &MemoryGraph| {
            graph.flows().edges()[graph.stores()[0].throughput_edge.unwrap()].capacity
        };
        let warm = build(&pp);
        pp.num_workers = 1;
        let mut runtime = build(&pp);
        let nic = pp.hardware.memory.as_ref().unwrap().nic.as_ref().unwrap();
        let a = runtime.reserve_pp_node(1, nic);
        let b = runtime.reserve_pp_node(1, nic);
        assert_eq!(bandwidth(&runtime), 30.0);
        let worker = runtime.attach_pp_worker(&pp, &[a, b]);
        assert_eq!(bandwidth(&warm), 50.0);
        assert_eq!(bandwidth(&runtime), bandwidth(&warm));

        runtime.retire_worker(worker);
        runtime.end_pp_node(b).unwrap();
        assert_eq!(bandwidth(&runtime), 40.0);
        let c = runtime.reserve_pp_node(1, nic);
        runtime.attach_pp_worker(&pp, &[a, c]);
        assert_eq!(bandwidth(&runtime), bandwidth(&warm));
    }

    #[test]
    fn cluster_stripes_are_per_transfer_and_share_the_aggregate() {
        let mut c = cluster(&["pool"], 4, 1, 1);
        c.hardware.memory = Some(toml::from_str(CLUSTER_MEM).unwrap());
        let mut g = build10(&[&c], None).unwrap();
        for w in 0..3 {
            g.submit_promotion(w, 0, &format!("p{w}"), 100, &[], 0.0);
        }
        // stripe = 2 caps each transfer at 20 B/s; three transfers also
        // share the 4-node aggregate (40 B/s), so each receives 40/3.
        for w in 0..3 {
            assert!(close(
                g.estimate_promotion_remaining(w, &format!("p{w}")),
                2.75 + 7.5
            ));
        }

        let explicit = CLUSTER_MEM.replace("stripe = 2", "stripe = 2\naggregate_bandwidth = 25");
        let mut c = cluster(&["pool"], 2, 1, 1);
        c.hardware.memory = Some(toml::from_str(&explicit).unwrap());
        let mut g = build10(&[&c], None).unwrap();
        g.submit_promotion(0, 0, "a", 100, &[], 0.0);
        g.submit_promotion(1, 0, "b", 100, &[], 0.0);
        // Each transfer could use 20, but the explicit 25 aggregate splits
        // to 12.5 under contention.
        assert!(close(g.estimate_promotion_remaining(0, "a"), 2.75 + 8.0));
        assert!(close(g.estimate_promotion_remaining(1, "b"), 10.75));
    }

    #[test]
    fn empty_selection_builds_a_bare_graph_and_missing_template_errors() {
        let g = build10(&[&cluster(&[], 2, 1, 4)], None).unwrap();
        assert_eq!(g.num_workers(), 2);
        assert_eq!(g.num_tiers(0), 0);

        let mut inactive = cluster(&[], 2, 1, 1);
        inactive.hardware.memory = Some(toml::from_str(CLUSTER_MEM).unwrap());
        let g = build10(&[&inactive], None).unwrap();
        assert!(g.stores().is_empty(), "unselected cluster store is absent");
        assert!(
            g.flows().edges().iter().all(|e| e.name == "nic"),
            "its network and throughput edges are absent too"
        );

        let mut c = cluster(&["host"], 2, 1, 4);
        c.hardware.memory = None;
        assert!(build10(&[&c], None).is_err());
    }

    #[test]
    fn shared_store_is_visible_across_workers_and_cascades() {
        let mut g = MemoryGraph::shared(2, &[("host", 2, 1.0)]);
        let (s1, s2) = (sp(&g, 1), sp(&g, 2));
        g.plant(0, 0, s1);
        g.plant(0, 0, s2);
        assert!(holds(&g, 1, 1));
        assert_eq!(tier_holding(&g, 1, 2), Some(0));
        // Third insert evicts the oldest (1) off the bottom.
        let s3 = sp(&g, 3);
        g.plant(1, 0, s3);
        assert!(!holds(&g, 0, 1));
        assert!(holds(&g, 0, 3));
        assert_eq!(g.stores()[0].num_evictions, 1);
        // Removal takes it away for everyone.
        g.remove(1, s2);
        assert!(!holds(&g, 0, 2));
    }

    #[test]
    fn private_stores_do_not_leak_between_workers() {
        let mut g = MemoryGraph::private(2, &[("local", 4, 1.0), ("host", 4, 1.0)]);
        let s7 = sp(&g, 7);
        g.plant(0, 0, s7);
        assert!(holds(&g, 0, 7));
        assert!(!holds(&g, 1, 7));
        // Cascade: fill tier 0 with 4 more, 7 falls to tier 1.
        for h in 10..14 {
            let s = sp(&g, h);
            g.plant(0, 0, s);
        }
        assert_eq!(tier_holding(&g, 0, 7), Some(1));
        assert_eq!(tier_holding(&g, 0, 13), Some(0));
    }

    #[test]
    fn promotions_share_the_port_and_the_drive() {
        // One worker, host and nvme both behind the 10-wide port; nvme's
        // drive is 5. A host promotion alone runs at 10; with an nvme
        // promotion in flight the port is split 5/5 (the drive is not
        // binding); once it completes host gets 10 back.
        let c = cluster(&["host", "nvme"], 1, 1, 4);
        let mut g = build10(&[&c], None).unwrap();
        g.submit_promotion(0, 0, "a", 100, &[], 0.0);
        assert!(close(g.estimate_promotion_remaining(0, "a"), 10.0));
        g.submit_promotion(0, 1, "b", 25, &[], 0.0);
        assert!(close(g.estimate_remaining(&promotion_id("a", 0)), 20.0));
        assert!(close(g.estimate_remaining(&promotion_id("b", 1)), 5.0));
        let done = g.advance(5.0);
        assert_eq!(done.len(), 1);
        assert_eq!(g.take_completed(Owner::Worker(0)).unwrap().len(), 1);
        // a: 75 left at 10 → 7.5 s.
        assert!(close(g.estimate_promotion_remaining(0, "a"), 7.5));
        // Two nvme promotions: the 5-wide drive binds them at 2.5 each.
        g.submit_promotion(0, 1, "c", 25, &[], 5.0);
        g.submit_promotion(0, 1, "d", 25, &[], 5.0);
        assert!(close(g.estimate_remaining(&promotion_id("c", 1)), 10.0));
        // ...and the port's remaining 5 goes to a (75 left → 15 s).
        assert!(close(g.estimate_promotion_remaining(0, "a"), 15.0));
    }

    /// One worker; tier 0 holds 2 blocks at 10 B/s, tier 1 holds 4 at 5
    /// B/s; 100 bytes per block.
    fn two_tier_private(write: WritePolicy, eviction: EvictionPolicy) -> MemoryGraph {
        MemoryGraph::private_with(
            1,
            &[("t0", 2, 10.0), ("t1", 4, 5.0)],
            1,
            Arc::new(|t| 100 * t as u64),
        )
        .with_policies(write, eviction)
    }

    #[test]
    fn write_back_writes_on_eviction_and_promotions_wait_for_arrival() {
        let mut g = two_tier_private(WritePolicy::WriteBack {}, EvictionPolicy::Fifo {});
        let (s1, s2) = (sp(&g, 1), sp(&g, 2));
        // Production writes nothing under write-back.
        g.produced_batch(0, &[s1]);
        assert!(!holds(&g, 0, 1));
        // Eviction from HBM starts a 100-byte write at 10 B/s: arriving now,
        // resident at t = 10.
        g.demote(0, s1, None);
        assert!(holds(&g, 0, 1));
        assert!(!store_resident(&g, 0, 1));
        assert!(!g.is_backed(0, s2));
        assert!(g.is_backed(0, s1));
        // A promotion of block 1 submitted at t = 4 waits the remaining 6 s
        // of the write before its own 100 bytes (10 s at 10 B/s).
        g.advance(4.0);
        g.submit_promotion(0, 0, "r", 100, &[s1], 4.0);
        assert_eq!(g.write_race_waits, 1);
        assert!(close(g.estimate_promotion_remaining(0, "r"), 6.0 + 10.0));
        g.advance(10.0);
        assert!(store_resident(&g, 0, 1));
        assert_eq!(g.stores()[0].bytes_written, 100);
        // The write's bytes moved on the write path, the promotion's on the
        // fetch path (different edges, same link).
        let done = g.advance(20.0);
        assert_eq!(done.len(), 1);
        assert_eq!(g.take_completed(Owner::Worker(0)).unwrap().len(), 1);
        // Promotion marks the range read; the tier keeps its copy.
        g.promoted_batch(0, "test", &[s1]);
        assert!(holds(&g, 0, 1));
        assert_eq!(g.stores()[0].bytes_read, 100);
        // Re-eviction of a backed block writes nothing.
        let before = g.flows().bytes_submitted_write;
        g.demote(0, s1, None);
        assert_eq!(g.flows().bytes_submitted_write, before);
    }

    #[test]
    fn a_pinned_store_source_is_skipped_by_eviction() {
        let mut g = two_tier_private(WritePolicy::WriteBack {}, EvictionPolicy::Fifo {});
        g.tiers[0][0].pin = true;
        let (s1, s2, s3) = (sp(&g, 1), sp(&g, 2), sp(&g, 3));
        g.plant(0, 0, s1);
        g.plant(0, 0, s2);
        g.submit_promotion(0, 0, "read", 100, &[s1], 0.0);

        // FIFO would choose s1; its source pin makes s2 the victim instead.
        g.plant(0, 0, s3);
        assert!(store_contains(&g, 0, 1));
        assert!(!store_contains(&g, 0, 2));
        assert!(store_contains(&g, 0, 3));
    }

    #[test]
    fn write_through_writes_on_production_and_selective_on_the_nth_hit() {
        let mut g = two_tier_private(WritePolicy::WriteThrough {}, EvictionPolicy::Fifo {});
        let s7 = sp(&g, 7);
        g.produced_batch(0, &[s7]);
        assert!(holds(&g, 0, 7));
        assert!(close(g.flows().bytes_submitted_write, 100.0));
        g.demote(0, s7, None); // already backed: nothing more
        assert!(close(g.flows().bytes_submitted_write, 100.0));

        let mut g = two_tier_private(
            WritePolicy::Selective { min_hits: 2 },
            EvictionPolicy::Fifo {},
        );
        let s7 = sp(&g, 7);
        g.produced_batch(0, &[s7]);
        g.hit_batch(0, &[(s7, 1)]);
        assert!(!holds(&g, 0, 7));
        g.hit_batch(0, &[(s7, 2)]);
        assert!(holds(&g, 0, 7));
        g.hit_batch(0, &[(s7, 3)]);
        assert!(close(g.flows().bytes_submitted_write, 100.0));
        // An unbacked block evicted under selective is dropped.
        let s8 = sp(&g, 8);
        g.demote(0, s8, None);
        assert!(!holds(&g, 0, 8));
    }

    #[test]
    fn on_land_backup_forwards_a_landed_write_to_the_next_tier_at_once() {
        // Default (on_evict): a produced block reaches tier 1 only when tier
        // 0 evicts it.
        let mut g = two_tier_private(WritePolicy::WriteThrough {}, EvictionPolicy::Fifo {});
        let s7 = sp(&g, 7);
        g.produced_batch(0, &[s7]);
        g.advance(10.0); // 100 B at 10 B/s: landed in tier 0
        assert!(store_resident(&g, 0, 7));
        assert_eq!(tier_holding(&g, 0, 7), Some(0));
        g.advance(100.0);
        assert!(!store_contains(&g, 1, 7));

        // on_land: the landing itself starts the tier 0 → tier 1 copy
        // (100 B over the 5 B/s drive: resident at 10 + 20 s), and tier 0
        // keeps its copy.
        let mut g = two_tier_private(WritePolicy::WriteThrough {}, EvictionPolicy::Fifo {})
            .with_backup(BackupPolicy::OnLand);
        let s7 = sp(&g, 7);
        g.produced_batch(0, &[s7]);
        g.advance(10.0);
        assert!(store_resident(&g, 0, 7));
        assert!(store_contains(&g, 1, 7));
        assert!(!store_resident(&g, 1, 7));
        g.advance(30.0);
        assert!(store_resident(&g, 1, 7));
        assert!(store_resident(&g, 0, 7));
        // Both tiers hold it, so its next HBM eviction writes nothing.
        assert!(close(g.flows().bytes_submitted_write, 200.0));
        g.demote(0, s7, None);
        assert!(close(g.flows().bytes_submitted_write, 200.0));
    }

    #[test]
    fn a_full_store_cascades_into_the_next_as_a_transfer_and_counts_dead_bytes() {
        let mut g = two_tier_private(WritePolicy::WriteBack {}, EvictionPolicy::Fifo {});
        // Fill tier 0 (2 blocks) then a third demotion evicts the oldest
        // into tier 1 over the store → store path (10 → gpu → 5: 5 B/s).
        for h in [1, 2] {
            let s = sp(&g, h);
            g.plant(0, 0, s);
        }
        let s3 = sp(&g, 3);
        g.demote(0, s3, None);
        assert_eq!(tier_holding(&g, 0, 1), Some(1));
        assert!(!store_resident(&g, 1, 1));
        assert_eq!(tier_holding(&g, 0, 3), Some(0));
        assert_eq!(g.stores()[0].num_evictions, 1);
        // Block 1 carries 100 bytes: lands at 20 s over the 5 B/s drive.
        g.advance(20.0);
        assert!(store_resident(&g, 1, 1));
        // Fill tier 1 (4) and push one off the bottom unread: dead bytes.
        for h in [11, 12, 13, 14] {
            let s = sp(&g, h);
            g.plant(0, 1, s);
        }
        assert!(!holds(&g, 0, 1));
        assert_eq!(g.stores()[1].dead_bytes, 100);
        assert_eq!(g.stores()[1].num_evictions, 1);
        let totals = g.store_totals();
        assert_eq!(totals[1].0, "t1");
        assert_eq!(totals[1].1.evictions, 1);
    }

    #[test]
    fn lower_tier_reads_really_stage_through_the_closer_store() {
        // Block 7 lives in tier 1 only. `through` first moves the bytes into
        // tier 0, then a separate flow loads them into HBM. Both links and
        // both stores are accounted at the time their leg lands.
        let mut g = two_tier_private(WritePolicy::WriteBack {}, EvictionPolicy::Lru {});
        let s7 = sp(&g, 7);
        g.plant(0, 1, s7);
        assert_eq!(tier_holding(&g, 0, 7), Some(1));
        let source = TierSource::Store(g.tiers[0][1].store);
        assert!(close(g.estimate_source_promotion(0, 1, source, 100), 30.0));
        let stage = g
            .submit_stage_promotion(0, 1, "through", source, &[s7], 0.0)
            .unwrap();
        assert!(!store_resident(&g, 0, 7), "destination is arriving");
        assert!(g.advance(19.0).is_empty());
        let done = g.advance(20.0);
        assert!(done.iter().any(|(_, id)| id == &stage));
        assert_eq!(tier_holding(&g, 0, 7), Some(0));
        assert!(store_contains(&g, 1, 7));
        assert_eq!(g.stores()[1].bytes_read, 100);
        assert_eq!(g.stores()[0].bytes_written, 100);

        g.submit_source_promotion(
            0,
            0,
            "through",
            TierSource::Store(g.tiers[0][0].store),
            100,
            &[s7],
            None,
            20.0,
        );
        g.advance(30.0);
        assert_eq!(g.stores()[0].bytes_read, 100);
        g.promoted_batch(0, "through", &[s7]);
        assert!(store_contains(&g, 0, 7), "through retains the host copy");

        // `direct` has no storage-to-storage stage.
        let mut d = two_tier_private(WritePolicy::WriteBack {}, EvictionPolicy::Lru {})
            .with_promote_fill(PromoteFill::Direct);
        let d7 = sp(&d, 7);
        d.plant(0, 1, d7);
        assert!(!d.can_stage_source(0, 1, TierSource::Store(d.tiers[0][1].store)));
        assert_eq!(tier_holding(&d, 0, 7), Some(1));
    }

    #[test]
    fn buffer_fill_drops_the_intermediate_copy_after_the_hbm_leg() {
        let mut g = two_tier_private(WritePolicy::WriteBack {}, EvictionPolicy::Lru {})
            .with_promote_fill(PromoteFill::Buffer);
        let s7 = sp(&g, 7);
        g.plant(0, 1, s7);
        let lower = TierSource::Store(g.tiers[0][1].store);
        g.submit_stage_promotion(0, 1, "buffer", lower, &[s7], 0.0)
            .unwrap();
        g.advance(20.0);
        assert_eq!(tier_holding(&g, 0, 7), Some(0));

        let host = TierSource::Store(g.tiers[0][0].store);
        g.submit_source_promotion(0, 0, "buffer", host, 100, &[s7], None, 20.0);
        g.advance(30.0);
        g.promoted_batch(0, "buffer", &[s7]);
        assert!(!store_contains(&g, 0, 7));
        assert!(store_contains(&g, 1, 7), "the backing copy remains");
    }

    #[test]
    fn abandoning_buffer_fill_drops_completed_intermediate_legs() {
        let mut g = two_tier_private(WritePolicy::WriteBack {}, EvictionPolicy::Lru {})
            .with_promote_fill(PromoteFill::Buffer);
        let s7 = sp(&g, 7);
        g.plant(0, 1, s7);
        let lower = TierSource::Store(g.tiers[0][1].store);
        g.submit_stage_promotion(0, 1, "buffer", lower, &[s7], 0.0)
            .unwrap();
        g.advance(20.0);
        g.accept_staged_batch("buffer");
        assert!(store_contains(&g, 0, 7));

        g.cancel_staged_batch("buffer");
        assert!(!store_contains(&g, 0, 7));
        assert!(store_contains(&g, 1, 7), "the backing copy remains");
    }

    #[test]
    fn late_through_fill_is_dropped_but_an_accepted_leg_is_retained() {
        let build = || {
            let mut g = two_tier_private(WritePolicy::WriteBack {}, EvictionPolicy::Lru {});
            let span = sp(&g, 7);
            g.plant(0, 1, span);
            let lower = TierSource::Store(g.tiers[0][1].store);
            g.submit_stage_promotion(0, 1, "through", lower, &[span], 0.0)
                .unwrap();
            g.advance(20.0);
            (g, span)
        };

        let (mut late, _) = build();
        late.cancel_staged_batch("through");
        assert_eq!(tier_holding(&late, 0, 7), Some(1));

        let (mut accepted, _) = build();
        accepted.accept_staged_batch("through");
        accepted.cancel_staged_batch("through");
        assert_eq!(tier_holding(&accepted, 0, 7), Some(0));
    }

    #[test]
    fn a_landed_stage_copy_survives_a_competing_write_until_it_is_consumed() {
        let mut g = MemoryGraph::private_with(
            1,
            &[("t0", 1, 10.0), ("t1", 4, 5.0)],
            1,
            Arc::new(|t| 100 * t as u64),
        );
        let (staged, replacement) = (sp(&g, 7), sp(&g, 8));
        g.plant(0, 1, staged);
        let source = TierSource::Store(g.tiers[0][1].store);
        let id = g
            .submit_stage_promotion(0, 1, "request", source, &[staged], 0.0)
            .unwrap();
        let done = g.advance(20.0);
        assert!(done.iter().any(|(_, completed)| completed == &id));
        assert!(store_contains(&g, 0, 7), "stage landed in the closer store");
        assert_eq!(g.stores()[1].bytes_read, 100);
        assert!(store_contains(&g, 1, 7));

        // A competing write into the same (full) store must not evict the
        // landed stage copy: it is pinned until the request consumes it.
        g.plant(0, 0, replacement);
        assert!(store_contains(&g, 0, 7), "landed stage copy survives");
    }

    #[test]
    fn concurrent_stages_into_a_full_store_serialise_rather_than_thrash() {
        // Tier 0 (capacity 1 block) is the destination host store; tier 1 is
        // the far source store. Two requests A and B both need a stage into
        // tier 0, which can hold only one of them at a time (pinned).
        let mut g = MemoryGraph::private_with(
            1,
            &[("t0", 1, 10.0), ("t1", 4, 5.0)],
            1,
            Arc::new(|t| 100 * t as u64),
        )
        .with_promote_fill(PromoteFill::Through);
        let (a, b) = (sp(&g, 7), sp(&g, 8));
        g.plant(0, 1, a);
        g.plant(0, 1, b);
        let lower = TierSource::Store(g.tiers[0][1].store);

        // A starts and pins its destination block, filling the store.
        g.submit_stage_promotion(0, 1, "A", lower, &[a], 0.0)
            .unwrap();
        assert_eq!(
            g.submit_stage_promotion(0, 1, "B", lower, &[b], 0.0),
            Err(StageDenied::Blocked),
            "B must not evict A's pinned, in-flight stage in the full store"
        );
        assert!(!store_contains(&g, 0, 8), "a denied stage inserts nothing");

        // A lands and its final HBM load consumes it, releasing the pin; now
        // B's stage fits.
        g.advance(20.0);
        let host = TierSource::Store(g.tiers[0][0].store);
        g.submit_source_promotion(0, 0, "A", host, 100, &[a], None, 20.0);
        g.advance(30.0);
        g.promoted_batch(0, "A", &[a]);
        g.submit_stage_promotion(0, 1, "B", lower, &[b], 30.0)
            .expect("the store serialises: B starts only once A has been consumed");
    }

    #[test]
    fn spans_that_fit_alone_but_not_together_are_blocked_not_started() {
        // Destination capacity 2, one block pinned by A's stage: each of B's
        // two spans fits alone (1 <= 1 available) but the whole submission
        // does not (2 > 1). The pre-fix per-span check said Fits while the
        // submit gate refused, and admission respun on the disagreement
        // forever. The submit verdict is the only check now: Blocked, and
        // nothing is inserted.
        let mut g = MemoryGraph::private_with(
            1,
            &[("t0", 2, 10.0), ("t1", 8, 5.0)],
            1,
            Arc::new(|t| 100 * t as u64),
        )
        .with_promote_fill(PromoteFill::Through);
        let (a, b1, b2) = (sp(&g, 7), sp(&g, 8), sp(&g, 9));
        g.plant(0, 1, a);
        g.plant(0, 1, b1);
        g.plant(0, 1, b2);
        let lower = TierSource::Store(g.tiers[0][1].store);
        g.submit_stage_promotion(0, 1, "A", lower, &[a], 0.0)
            .unwrap();
        assert_eq!(
            g.submit_stage_promotion(0, 1, "B", lower, &[b1, b2], 0.0),
            Err(StageDenied::Blocked),
        );
        assert!(!store_contains(&g, 0, 8));
        assert!(!store_contains(&g, 0, 9), "no partial insertion either");
    }

    #[test]
    fn a_stage_whose_copy_is_already_arriving_is_already_staged_not_started() {
        // B shares A's prefix; A's stage is in flight, so B has nothing to
        // move. The pre-fix per-span check called need == 0 Fits, the submit
        // then found nothing to insert, and admission respun on the
        // disagreement forever — with sim time frozen, since the landing
        // that would resolve it could never be processed.
        let mut g = two_tier_private(WritePolicy::WriteBack {}, EvictionPolicy::Lru {})
            .with_promote_fill(PromoteFill::Through);
        let shared = sp(&g, 7);
        g.plant(0, 1, shared);
        let lower = TierSource::Store(g.tiers[0][1].store);
        g.submit_stage_promotion(0, 1, "A", lower, &[shared], 0.0)
            .unwrap();
        assert_eq!(
            g.submit_stage_promotion(0, 1, "B", lower, &[shared], 0.0),
            Err(StageDenied::AlreadyStaged),
        );
    }

    #[test]
    fn a_stage_larger_than_the_destination_store_falls_back_not_park_for_ever() {
        // A single stage of two blocks into a one-block host store can never
        // fit: it must be reported Impossible so the scheduler falls back
        // (recompute the external suffix) instead of parking forever.
        let mut g = MemoryGraph::private_with(
            1,
            &[("t0", 1, 10.0), ("t1", 4, 5.0)],
            1,
            Arc::new(|t| 100 * t as u64),
        )
        .with_promote_fill(PromoteFill::Through);
        let (a, b) = (sp(&g, 7), sp(&g, 8));
        g.plant(0, 1, a);
        g.plant(0, 1, b);
        let lower = TierSource::Store(g.tiers[0][1].store);
        assert_eq!(
            g.submit_stage_promotion(0, 1, "request", lower, &[a, b], 0.0),
            Err(StageDenied::Impossible),
            "an oversized prefix can never fit and must fall back"
        );
    }

    #[test]
    fn hbm_hit_refreshes_first_tier_recency_under_first_tier_hit_refresh() {
        // Tier 0 holds 1 then 2 (2 newer). An HBM hit on 1 re-stamps tier
        // 0's copy, so when 3 is planted, 2 is the LRU victim and cascades;
        // nothing was read from the store for the touch.
        let mut g = two_tier_private(WritePolicy::WriteBack {}, EvictionPolicy::Lru {});
        let (s1, s2, s3) = (sp(&g, 1), sp(&g, 2), sp(&g, 3));
        g.plant(0, 0, s1);
        g.plant(0, 0, s2);
        let read_before = g.stores()[0].bytes_read;
        g.hit_batch(0, &[(s1, 1)]);
        assert_eq!(g.stores()[0].bytes_read, read_before);
        g.plant(0, 0, s3);
        assert_eq!(tier_holding(&g, 0, 1), Some(0));
        assert_eq!(tier_holding(&g, 0, 2), Some(1));

        // hit_refresh = none: the hit changes nothing and 1 is the victim.
        let mut n = two_tier_private(WritePolicy::WriteBack {}, EvictionPolicy::Lru {})
            .with_hit_refresh(HitRefresh::None);
        let (n1, n2, n3) = (sp(&n, 1), sp(&n, 2), sp(&n, 3));
        n.plant(0, 0, n1);
        n.plant(0, 0, n2);
        n.hit_batch(0, &[(n1, 1)]);
        n.plant(0, 0, n3);
        assert_eq!(tier_holding(&n, 0, 1), Some(1));
        assert_eq!(tier_holding(&n, 0, 2), Some(0));
    }

    #[test]
    fn lru_refreshes_on_promotion_and_ttl_expires_and_cancels_writes() {
        let mut g = two_tier_private(WritePolicy::WriteBack {}, EvictionPolicy::Lru {});
        let (s1, s2, s3) = (sp(&g, 1), sp(&g, 2), sp(&g, 3));
        g.plant(0, 0, s1);
        g.plant(0, 0, s2);
        // Under LRU, reading 1 makes 2 the victim.
        g.submit_promotion(0, 0, "lru", 100, &[s1], 0.0);
        g.advance(10.0);
        g.plant(0, 0, s3);
        assert!(holds(&g, 0, 1));
        assert_eq!(tier_holding(&g, 0, 2), Some(1)); // cascaded to t1
                                                     // FIFO would have evicted 1 instead.
        let mut f = two_tier_private(WritePolicy::WriteBack {}, EvictionPolicy::Fifo {});
        let (f1, f2, f3) = (sp(&f, 1), sp(&f, 2), sp(&f, 3));
        f.plant(0, 0, f1);
        f.plant(0, 0, f2);
        f.submit_promotion(0, 0, "fifo", 100, &[f1], 0.0);
        f.advance(10.0);
        f.plant(0, 0, f3);
        assert_eq!(tier_holding(&f, 0, 1), Some(1));
        assert_eq!(tier_holding(&f, 0, 2), Some(0));

        // TTL: a range untouched for > 5 s is dropped on advance, an
        // arriving write is cancelled.
        let mut t = two_tier_private(
            WritePolicy::WriteBack {},
            EvictionPolicy::Ttl { seconds: 5.0 },
        );
        let (t1, t2) = (sp(&t, 1), sp(&t, 2));
        t.plant(0, 0, t1);
        t.advance(3.0);
        t.demote(0, t2, None); // 10 s write, arriving
        assert!(holds(&t, 0, 1) && holds(&t, 0, 2));
        t.advance(6.0);
        assert!(!holds(&t, 0, 1), "expired");
        assert!(holds(&t, 0, 2), "touched at 3");
        assert_eq!(t.stores()[0].num_expired, 1);
        t.advance(9.0);
        assert!(!holds(&t, 0, 2), "expired while arriving");
        assert_eq!(t.flows().num_in_flight(), 0, "write cancelled");
    }

    #[test]
    fn outlook_eviction_drops_dead_then_farthest_and_live_writes_only_announced() {
        // Store t0 holds 2 blocks. Under `outlook` the victim is a block
        // with no re-entry announced, then the farthest re-entry.
        let mut g = two_tier_private(WritePolicy::Live {}, EvictionPolicy::Outlook {});
        let spans: Vec<Span> = (1..=6).map(|h| sp(&g, h)).collect();
        g.demote(0, spans[0], Some(50.0)); // re-entry at 50
        g.demote(0, spans[1], Some(500.0)); // re-entry at 500
        g.demote(0, spans[2], None); // trajectory over: not written at all
        assert!(holds(&g, 0, 1) && holds(&g, 0, 2));
        assert!(!holds(&g, 0, 3), "live: no announced re-entry, no write");
        // Outlook keys come from the node marks: announce them.
        set_outlook(&g, 1, Some(50.0));
        set_outlook(&g, 2, Some(500.0));
        // A third announced block: the farthest (2 @ 500) cascades to t1.
        set_outlook(&g, 4, Some(100.0));
        g.demote(0, spans[3], Some(100.0));
        assert_eq!(tier_holding(&g, 0, 1), Some(0));
        assert_eq!(tier_holding(&g, 0, 4), Some(0));
        assert_eq!(tier_holding(&g, 0, 2), Some(1));
        // The re-entry of 1 moves out past 4's: now 1 is the victim.
        set_outlook(&g, 1, Some(1000.0));
        set_outlook(&g, 5, Some(60.0));
        g.demote(0, spans[4], Some(60.0));
        assert_eq!(tier_holding(&g, 0, 1), Some(1));
        assert!(holds(&g, 0, 4) && holds(&g, 0, 5));
        // Ending 5's trajectory makes it the victim before any announced one.
        set_outlook(&g, 5, None);
        set_outlook(&g, 6, Some(60.0));
        g.demote(0, spans[5], Some(60.0));
        assert!(!store_contains(&g, 0, 5));
        assert!(holds(&g, 0, 4) && holds(&g, 0, 6));
        // write_back with outlook eviction still writes everything.
        let mut w = two_tier_private(WritePolicy::WriteBack {}, EvictionPolicy::Outlook {});
        let w3 = sp(&w, 3);
        w.demote(0, w3, None);
        assert!(holds(&w, 0, 3));
    }

    #[test]
    fn handoff_routes_through_the_network_and_the_core() {
        // Two pools of one worker each, on different nodes; nic 3 each way,
        // core 2 → the core binds.
        let p = cluster(&[], 1, 1, 4);
        let d = cluster(&[], 1, 1, 4);
        let mut g = build10(&[&p, &d], Some(2.0)).unwrap();
        let path = g.handoff_path(0, 1).unwrap();
        // gpu0 → network (nic), core, network → gpu1 (nic).
        assert_eq!(path.edges.len(), 3);
        g.submit_handoff("h", 0, 1, 20, 0.0).unwrap();
        assert!(close(g.estimate_remaining("h"), 10.0));
        // Without a core the NIC binds at 3.
        let mut g2 = build10(&[&p, &d], None).unwrap();
        g2.submit_handoff("h", 0, 1, 30, 0.0).unwrap();
        assert!(close(g2.estimate_remaining("h"), 10.0));
        // Hardware without any network link: the core alone.
        let mut bare = cluster(&[], 1, 1, 4);
        bare.hardware.memory = None;
        let mut g3 = build10(&[&bare, &bare], Some(4.0)).unwrap();
        assert_eq!(g3.handoff_path(0, 1).unwrap().edges.len(), 1);
        g3.submit_handoff("h", 0, 1, 40, 0.0).unwrap();
        assert!(close(g3.estimate_remaining("h"), 10.0));
        // And neither: an error.
        let mut g4 = build10(&[&bare, &bare], None).unwrap();
        assert!(g4.handoff_path(0, 1).is_err());
    }

    /// Round-2 review & convergence WP3: a prospective hand-off is priced as
    /// the `handoff` flow it would be, not as a `rec` (migration) flow: under
    /// strict priority a hand-off shares with an in-flight hand-off (20 s),
    /// while a projected migration waits behind it (500 s + 10 s = 510 s).
    #[test]
    fn estimate_handoff_prices_the_handoff_class() {
        let p = cluster(&[], 1, 1, 4);
        let d = cluster(&[], 1, 1, 4);
        let mut g = build10(&[&p, &d], Some(2.0)).unwrap();
        let ho = |from, to, bytes| KvTransferSpec {
            from,
            from_layers: &[1],
            to,
            to_layers: &[1],
            bytes,
            kind: KvTransferKind::Handoff,
        };
        let mig = |from, to, bytes| KvTransferSpec {
            from,
            from_layers: &[1],
            to,
            to_layers: &[1],
            bytes,
            kind: KvTransferKind::Migration {
                setup_s: 0.0,
                cap_bytes_per_s: None,
            },
        };
        // Idle: the core binds at 2 → 20 bytes in 10 s, as submit_kv_transfer would take.
        assert!(close(g.estimate_kv_transfer(&ho(0, 1, 20)).unwrap(), 10.0));
        g.submit_kv_transfer("h", &ho(0, 1, 1000), 0.0).unwrap();
        g.set_sharing(SharingPolicy {
            mode: super::super::flows::SharingMode::StrictPriority,
            ..SharingPolicy::default()
        })
        .unwrap();
        // Hand-off shares the 2 B/s core with `h` → 20 B at 1 B/s = 20 s.
        assert!(close(g.estimate_kv_transfer(&ho(0, 1, 20)).unwrap(), 20.0));
        // Migration waits behind `h` (500 s) then takes 10 s → 510 s.
        assert!(close(g.estimate_kv_transfer(&mig(0, 1, 20)).unwrap(), 510.0));
        assert!(g.estimate_kv_transfer(&ho(0, 7, 20)).is_err());
    }

    /// Round 3, M4: under `edf_within_class` a new hand-off sorts behind the
    /// in-flight one of the same deadline (rate 0 now): it is projected as a
    /// serial queue (the in-flight one's 500 s, then its own 10 s), never ∞.
    #[test]
    fn estimate_handoff_under_edf_is_a_serial_queue() {
        let p = cluster(&[], 1, 1, 4);
        let d = cluster(&[], 1, 1, 4);
        let mut g = build10(&[&p, &d], Some(2.0)).unwrap();
        let ho = |bytes| KvTransferSpec {
            from: 0,
            from_layers: &[1],
            to: 1,
            to_layers: &[1],
            bytes,
            kind: KvTransferKind::Handoff,
        };
        g.submit_kv_transfer("h", &ho(1000), 0.0).unwrap();
        g.set_sharing(SharingPolicy {
            mode: super::super::flows::SharingMode::EdfWithinClass,
            ..SharingPolicy::default()
        })
        .unwrap();
        let t = g.estimate_kv_transfer(&ho(20)).unwrap();
        assert!(close(t, 510.0), "{t}");
    }

    /// Rounds 3–4: the migration queue projection runs the source's copies
    /// forward in the flow model: with one slot a new copy starts when the
    /// copy ahead completes (projected), and a transient hand-off ahead of
    /// both under strict priority delays them instead of reading as ∞.
    #[test]
    fn migration_projection_follows_the_flow_model() {
        let p = cluster(&[], 1, 1, 4);
        let d = cluster(&[], 1, 1, 4);
        let mut g = build10(&[&p, &d], Some(2.0)).unwrap();
        let mig = |from, to, bytes| KvTransferSpec {
            from,
            from_layers: &[1],
            to,
            to_layers: &[1],
            bytes,
            kind: KvTransferKind::Migration {
                setup_s: 0.0,
                cap_bytes_per_s: None,
            },
        };
        let q = |g: &MemoryGraph, active: &[String]| {
            g.project_kv_queue(active, 1, &[mig(0, 1, 20)], g.flows.now())
                .unwrap()[0]
        };
        let a = q(&g, &[]);
        assert!(close(a.enter, 0.0) && close(a.end, 10.0), "idle: {a:?}");
        g.submit_kv_transfer("m1", &mig(0, 1, 20), 0.0).unwrap();
        let done = g.project_node_migrations(0).unwrap();
        assert_eq!(done.len(), 1);
        assert!(close(done[0].1, 10.0), "{done:?}");
        let m1 = vec!["m1".to_string()];
        let a = q(&g, &m1);
        assert!(close(a.enter, 10.0) && close(a.end, 20.0), "after m1: {a:?}");
        // Not one of the queue's: it shares the path from now.
        let a = q(&g, &[]);
        assert!(close(a.enter, 0.0) && close(a.end, 20.0), "beside m1: {a:?}");
        g.submit_kv_transfer(
            "h",
            &KvTransferSpec {
                from: 0,
                from_layers: &[1],
                to: 1,
                to_layers: &[1],
                bytes: 4,
                kind: KvTransferKind::Handoff,
            },
            0.0,
        )
        .unwrap();
        g.set_sharing(SharingPolicy {
            mode: super::super::flows::SharingMode::StrictPriority,
            ..SharingPolicy::default()
        })
        .unwrap();
        // Projected behind the 2 s hand-off and sharing with m1 (20 s): 22 s.
        assert!(close(g.estimate_kv_transfer(&mig(0, 1, 20)).unwrap(), 22.0));
        let a = q(&g, &m1);
        assert!(close(a.enter, 12.0) && close(a.end, 22.0), "behind the hand-off (2 s) and m1: {a:?}");
        assert!(g.project_kv_queue(&m1, 1, &[mig(0, 7, 20)], 0.0).is_err());
    }

    fn nic_cluster_spec(gpus_per_node: u32, tp: u32, nic_bw: f64, proto_bw: f64) -> ClusterSpec {
        let mut c = cluster(&[], 1, tp, gpus_per_node);
        let mut template: MemoryTemplate = toml::from_str(&format!(
            "[nic]\nbandwidth = {nic_bw}\nhandoff_protocol = \"ip\"\n\
             [nic.protocols]\nip = {proto_bw}\n"
        ))
        .unwrap();
        template.gpus_per_node = Some(gpus_per_node);
        template.validate().unwrap();
        c.hardware.memory = Some(template);
        c
    }

    /// WP3: one-leg fast path vs multi-leg parity for submit, estimate,
    /// project, cancel, stats, and legs under shared decoder ingress contention.
    #[test]
    fn kv_transfer_one_leg_vs_multi_leg_parity() {
        // Two graphs with the same 100 B/s decoder NIC ingress bottleneck:
        // - `one`: 1-leg prefill worker 0 ([8]) -> decode worker 1 ([8])
        // - `two`: 2-leg PP prefill worker 0 ([5, 3]) -> decode worker 1 ([8])
        let p1 = nic_cluster_spec(1, 1, 100.0, 100.0);
        let d1 = nic_cluster_spec(1, 1, 100.0, 100.0);
        let mut one = MemoryGraph::build_with_pp(
            &[(&p1, None), (&d1, None)],
            1,
            Arc::new(|t| 10 * t as u64),
            None,
        )
        .unwrap();
        let mut two = MemoryGraph::build_with_pp(
            &[(&p1, Some(2)), (&d1, None)],
            1,
            Arc::new(|t| 10 * t as u64),
            None,
        )
        .unwrap();

        // Add identical background traffic on the decoder's ingress (node 1 in `one`, node 2 in `two`).
        let bg1 = one.path_via(&Endpoint::Network, &Endpoint::Node(one.node_of(1)), Some("ip")).unwrap();
        one.submit_external("wl:bg", bg1, 1_000_000, None, 0.0).unwrap();
        let bg2 = two.path_via(&Endpoint::Network, &Endpoint::Node(two.node_of(1)), Some("ip")).unwrap();
        two.submit_external("wl:bg", bg2, 1_000_000, None, 0.0).unwrap();

        let fl1 = [8u32];
        let fl2 = [5u32, 3];
        let tl = [8u32];
        let kind_ho = KvTransferKind::Handoff;
        let kind_mig = KvTransferKind::Migration {
            setup_s: 0.25,
            cap_bytes_per_s: None,
        };
        let s1 = |bytes, kind| KvTransferSpec { from: 0, from_layers: &fl1, to: 1, to_layers: &tl, bytes, kind };
        let s2 = |bytes, kind| KvTransferSpec { from: 0, from_layers: &fl2, to: 1, to_layers: &tl, bytes, kind };

        // 1. Zero-byte and non-zero estimate parity (handoff & migration).
        assert_eq!(one.estimate_kv_transfer(&s1(0, kind_ho)).unwrap(), 0.0);
        assert_eq!(two.estimate_kv_transfer(&s2(0, kind_ho)).unwrap(), 0.0);
        let e1_ho = one.estimate_kv_transfer(&s1(800, kind_ho)).unwrap();
        let e2_ho = two.estimate_kv_transfer(&s2(800, kind_ho)).unwrap();
        // With bg on decoder ingress:
        // - 1-leg shares 100 B/s with bg (1:1 -> 50 B/s -> 16 s).
        // - 2-leg has two legs sharing 100 B/s with bg (1:1:1 -> 33.3 B/s each until the
        //   300 B leg finishes at 9 s, then 500-300=200 B left at 50 B/s -> 4 s -> 13 s).
        // So test parity on an IDLE decoder ingress (no bg) for exact numerical equality,
        // and test parity of 1-leg fast path vs 1-leg through multi-leg path on both!
        assert!(e1_ho.is_finite() && e2_ho.is_finite());

        // Exact idle-network parity between 1-leg ([8]->[8]) and 2-leg ([5,3]->[8]):
        let mut idle1 = MemoryGraph::build_with_pp(
            &[(&p1, None), (&d1, None)],
            1,
            Arc::new(|t| 10 * t as u64),
            None,
        )
        .unwrap();
        let mut idle2 = MemoryGraph::build_with_pp(
            &[(&p1, Some(2)), (&d1, None)],
            1,
            Arc::new(|t| 10 * t as u64),
            None,
        )
        .unwrap();

        for kind in [kind_ho, kind_mig] {
            let est1 = idle1.estimate_kv_transfer(&s1(800, kind)).unwrap();
            let est2 = idle2.estimate_kv_transfer(&s2(800, kind)).unwrap();
            assert!(close(est1, est2), "estimate parity for {kind:?}: {est1} vs {est2}");
        }

        // Submit + project parity (including queued 0-byte and second transfer).
        let legs1 = idle1.submit_kv_transfer("t1", &s1(800, kind_mig), 0.0).unwrap();
        let legs2 = idle2.submit_kv_transfer("t1", &s2(800, kind_mig), 0.0).unwrap();
        assert_eq!(legs1.len(), 1);
        assert_eq!(legs1[0].id, "t1", "1-leg fast path uses logical id directly");
        assert_eq!(legs2.len(), 2);
        assert_eq!(legs1.iter().map(|l| l.bytes).sum::<u64>(), 800);
        assert_eq!(legs2.iter().map(|l| l.bytes).sum::<u64>(), 800);
        assert!(idle1.is_kv_transfer("t1") && idle2.is_kv_transfer("t1"));
        assert_eq!(idle1.kv_transfer_source("t1"), Some(0));
        assert_eq!(idle2.kv_transfer_source("t1"), Some(0));

        let active = vec!["t1".to_string()];
        let q1 = idle1.project_kv_queue(&active, 1, &[s1(0, kind_mig), s1(400, kind_mig)], 0.0).unwrap();
        let q2 = idle2.project_kv_queue(&active, 1, &[s2(0, kind_mig), s2(400, kind_mig)], 0.0).unwrap();
        assert_eq!(q1.len(), 2);
        assert_eq!(q2.len(), 2);
        for i in 0..2 {
            assert!(close(q1[i].enter, q2[i].enter), "enter[{i}]: {:?} vs {:?}", q1[i], q2[i]);
            assert!(close(q1[i].end, q2[i].end), "end[{i}]: {:?} vs {:?}", q1[i], q2[i]);
        }

        // Advance both to completion and check completion time, stat, and legs parity.
        let run_done = |g: &mut MemoryGraph, owner: Owner, id: &str, start_t: f64| -> f64 {
            let mut t = start_t;
            loop {
                t += g.next_completion_delay().unwrap();
                g.advance(t);
                if let Some(done) = g.take_completed(owner) {
                    assert_eq!(done.into_iter().collect::<Vec<_>>(), vec![id.to_string()]);
                    return t;
                }
            }
        };
        let t1 = run_done(&mut idle1, Owner::Migration, "t1", 0.0);
        let t2 = run_done(&mut idle2, Owner::Migration, "t1", 0.0);
        assert!(close(t1, t2), "completion parity: {t1} vs {t2}");
        assert!(close(t1, 8.25), "800 B at 100 B/s + 0.25 s setup = 8.25 s, got {t1}");
        // Flows only records FlowStat for External and Handoff owners.
        assert!(idle1.take_transfer_stat("t1").is_none());
        assert!(idle2.take_transfer_stat("t1").is_none());
        let done_legs1 = idle1.take_kv_legs("t1").unwrap();
        let done_legs2 = idle2.take_kv_legs("t1").unwrap();
        assert_eq!(done_legs1.iter().map(|l| l.moved).sum::<u64>(), 800);
        assert_eq!(done_legs2.iter().map(|l| l.moved).sum::<u64>(), 800);

        // Handoff completion + FlowStat + legs parity.
        idle1.submit_kv_transfer("h1", &s1(800, kind_ho), t1).unwrap();
        idle2.submit_kv_transfer("h1", &s2(800, kind_ho), t2).unwrap();
        let ht1 = run_done(&mut idle1, Owner::Handoff, "h1", t1);
        let ht2 = run_done(&mut idle2, Owner::Handoff, "h1", t2);
        assert!(close(ht1, ht2), "handoff completion parity: {ht1} vs {ht2}");
        assert!(close(ht1 - t1, 8.0), "800 B at 100 B/s = 8.0 s, got {}", ht1 - t1);
        let st1 = idle1.take_transfer_stat("h1").unwrap();
        let st2 = idle2.take_transfer_stat("h1").unwrap();
        assert!(close(st1.completed_at, st2.completed_at));
        assert!(close(st1.alone_s, st2.alone_s));
        assert!(close(st1.slowdown, 1.0) && close(st2.slowdown, 1.0));
        let hlegs1 = idle1.take_kv_legs("h1").unwrap();
        let hlegs2 = idle2.take_kv_legs("h1").unwrap();
        assert_eq!(hlegs1.iter().map(|l| l.moved).sum::<u64>(), 800);
        assert_eq!(hlegs2.iter().map(|l| l.moved).sum::<u64>(), 800);

        // Mid-transfer cancel parity: after 4.25 s (4.0 s flowing after 0.25 s setup -> 400 B moved).
        idle1.submit_kv_transfer("c1", &s1(800, kind_mig), ht1).unwrap();
        idle2.submit_kv_transfer("c1", &s2(800, kind_mig), ht2).unwrap();
        idle1.advance(ht1 + 4.25);
        idle2.advance(ht2 + 4.25);
        let c1 = idle1.cancel_kv_transfer("c1").unwrap();
        let c2 = idle2.cancel_kv_transfer("c1").unwrap();
        let moved1: u64 = c1.iter().map(|l| l.moved).sum();
        let moved2: u64 = c2.iter().map(|l| l.moved).sum();
        assert_eq!(moved1, 400);
        assert_eq!(moved2, 400);
        assert_eq!(idle1.take_kv_legs("c1").unwrap(), c1);
        assert_eq!(idle2.take_kv_legs("c1").unwrap(), c2);
    }

    /// WP3: `k` packed width-1 workers share one physical instance node;
    /// capacity is enforced, retired slots can be reused, and `end_node`
    /// succeeds only after all `k` workers are retired.
    #[test]
    fn packed_k_workers_on_one_node() {
        let c = nic_cluster_spec(8, 2, 100.0, 100.0); // k = 8 / 2 = 4 workers per node
        let nic = c.hardware.memory.as_ref().unwrap().nic.as_ref().unwrap().clone();
        let mut g = MemoryGraph::build(&[], 1, Arc::new(|t| 10 * t as u64), None).unwrap();
        let node = g.reserve_node(0, &nic);
        assert_eq!(g.node_live(node), Some(true));
        assert_eq!(g.node_live(node + 1), None);

        // Wrong pool is rejected before mutating anything.
        assert!(g.attach_worker(1, &c, &[node]).is_err());
        assert_eq!(g.num_workers(), 0);

        // Attach k = 4 packed workers onto the same physical node.
        let mut ws = Vec::new();
        for _ in 0..4 {
            let w = g.attach_worker(0, &c, &[node]).unwrap();
            assert_eq!(g.node_of(w), node);
            assert_eq!(g.member_nodes(w), Some(&[node][..]));
            ws.push(w);
        }
        assert_eq!(ws, vec![0, 1, 2, 3]);
        // 5th worker exceeds the node's k = 4 slots.
        assert!(g.attach_worker(0, &c, &[node]).is_err());
        assert_eq!(g.num_workers(), 4);

        // end_node fails while any packed worker is live.
        assert!(g.end_node(node).is_err());
        for &w in &ws[..3] {
            g.retire_worker(w);
        }
        assert!(g.end_node(node).is_err(), "one worker still live on node");

        // Freed slot can accept a replacement while node is live.
        let repl = g.attach_worker(0, &c, &[node]).unwrap();
        assert_eq!(g.node_of(repl), node);

        // Retiring the last two live workers lets end_node succeed.
        g.retire_worker(ws[3]);
        g.retire_worker(repl);
        g.end_node(node).unwrap();
        assert_eq!(g.node_live(node), Some(false));
        assert!(g.attach_worker(0, &c, &[node]).unwrap_err().contains("dead"));
    }

    /// WP3: `end_node` retains NIC edges for read-only estimates while
    /// rejecting new placement, routes, flow submission, and capacity updates.
    #[test]
    fn end_node_survives_read_only_estimates_and_rejects_submissions() {
        let c = nic_cluster_spec(1, 1, 100.0, 100.0);
        let nic = c.hardware.memory.as_ref().unwrap().nic.as_ref().unwrap().clone();
        let mut g = MemoryGraph::build(&[], 1, Arc::new(|t| 10 * t as u64), None).unwrap();
        let n0 = g.reserve_node(0, &nic);
        let n1 = g.reserve_node(1, &nic);
        let w0 = g.attach_worker(0, &c, &[n0]).unwrap();
        let w1 = g.attach_worker(1, &c, &[n1]).unwrap();

        let ho = KvTransferSpec {
            from: w0,
            from_layers: &[1],
            to: w1,
            to_layers: &[1],
            bytes: 1000,
            kind: KvTransferKind::Handoff,
        };
        let mig = KvTransferSpec {
            from: w0,
            from_layers: &[1],
            to: w1,
            to_layers: &[1],
            bytes: 1000,
            kind: KvTransferKind::Migration {
                setup_s: 0.5,
                cap_bytes_per_s: None,
            },
        };

        let cached_path = g.path(&Endpoint::Network, &Endpoint::Node(n1)).unwrap();
        let base_node_est = g.estimate_flow(&Endpoint::Network, &Endpoint::Node(n1), 1000, None).unwrap();
        let base_gpu_est = g.estimate_flow(&Endpoint::Network, &Endpoint::Gpu(w1), 1000, None).unwrap();
        let base_ho_est = g.estimate_kv_transfer(&ho).unwrap();
        let base_mig_est = g.estimate_kv_transfer(&mig).unwrap();
        let base_proj = g.project_kv_queue(&[], 1, &[mig], 0.0).unwrap()[0];
        let rx_total = g.nic(n1).unwrap().rx.total;

        // Retire worker and end physical node n1.
        g.retire_worker(w1);
        g.end_node(n1).unwrap();
        assert_eq!(g.node_live(n1), Some(false));

        // Mutations and flow submissions must fail.
        assert!(g.attach_worker(1, &c, &[n1]).is_err());
        assert!(g.set_edge_capacity(rx_total, 50.0).is_err());
        assert!(g.path(&Endpoint::Network, &Endpoint::Node(n1)).is_err());
        assert!(g.path(&Endpoint::Network, &Endpoint::Gpu(w1)).is_err());
        assert!(g.submit_external("wl:dead", cached_path, 1000, None, 0.0).is_err());
        assert!(g.submit_kv_transfer("ho:dead", &ho, 0.0).is_err());
        assert!(g.submit_kv_transfer("mig:dead", &mig, 0.0).is_err());

        // Read-only estimates survive with the same finite nominal values.
        assert!(close(
            g.estimate_flow(&Endpoint::Network, &Endpoint::Node(n1), 1000, None).unwrap(),
            base_node_est
        ));
        assert!(close(
            g.estimate_flow(&Endpoint::Network, &Endpoint::Gpu(w1), 1000, None).unwrap(),
            base_gpu_est
        ));
        assert!(close(g.estimate_kv_transfer(&ho).unwrap(), base_ho_est));
        assert!(close(g.estimate_kv_transfer(&mig).unwrap(), base_mig_est));
        let dead_proj = g.project_kv_queue(&[], 1, &[mig], 0.0).unwrap()[0];
        assert!(close(dead_proj.enter, base_proj.enter) && close(dead_proj.end, base_proj.end));

        // Unknown nodes and workers still fail read-only estimates.
        assert!(g.estimate_flow(&Endpoint::Network, &Endpoint::Node(99), 1000, None).is_err());
        assert!(g.estimate_flow(&Endpoint::Network, &Endpoint::Gpu(99), 1000, None).is_err());
        let bad = KvTransferSpec { to: 99, ..ho };
        assert!(g.estimate_kv_transfer(&bad).is_err());
        assert!(g.project_kv_queue(&[], 1, &[bad], 0.0).is_err());
    }
}
