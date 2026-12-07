//! The radix indexes cumulative block hashes and tier ranges. Each worker
//! tracks its published HBM copies separately, with one refcount and free
//! order entry per copy. A prefix lookup stops at the first missing hash;
//! a later hash can remain cached after an earlier one has been evicted.

use crate::config::{EvictionPolicy, HbmEviction};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::collections::hash_map::Entry;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

pub type NodeId = u32;
pub type WorkerId = usize;
pub type StoreId = usize;
type TierRangeId = u64;

/// KV bytes of a `t`-token sequence, from the model.
pub type KvBytesFn = std::sync::Arc<dyn Fn(u32) -> u64 + Send + Sync>;

/// The tree shared by a topology's workers and its memory graph.
pub type SharedRadix = std::sync::Arc<std::sync::Mutex<Radix>>;

/// A range of one node's blocks, `[start, end)` in node-relative blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub node: NodeId,
    pub start: u32,
    pub end: u32,
}

impl Span {
    pub fn len(&self) -> u32 {
        self.end - self.start
    }
    pub fn is_empty(&self) -> bool {
        self.end <= self.start
    }
}

/// One node of a path and how much of it the path covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Seg {
    pub node: NodeId,
    /// Blocks of the node the path covers (the whole node except possibly
    /// the last segment).
    pub len: u32,
}

/// A request's KV as a path through the tree.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Path {
    pub segs: Vec<Seg>,
    /// Total blocks covered.
    pub blocks: u32,
}

/// Blocks reserved in HBM for a promotion in flight.
#[derive(Debug, Clone)]
struct Landing {
    start: u32,
    end: u32,
    leader: String,
}

/// A worker's free order entry: `(policy key, release sequence, hash, id)`.
type FreeEntry = (u64, u64, u64, u64);

/// An ordered set of free entries. Releases stamp a new, highest sequence,
/// so under a constant key (LRU) every insert lands at the end: then the
/// set is a sorted queue with lazily dropped removals (`Queue`). The first
/// insert that is not past the end (outlook re-keying) turns it into a
/// `BTreeSet` for good. Both give the same ascending order.
#[derive(Debug)]
enum FreeOrder {
    /// Sorted ascending, unique; `false` marks a removed entry. The front
    /// and back entries are always live.
    Queue {
        entries: std::collections::VecDeque<(FreeEntry, bool)>,
        live: usize,
    },
    Tree(BTreeSet<FreeEntry>),
}

impl Default for FreeOrder {
    fn default() -> Self {
        FreeOrder::Queue {
            entries: Default::default(),
            live: 0,
        }
    }
}

impl FreeOrder {
    fn len(&self) -> usize {
        match self {
            FreeOrder::Queue { live, .. } => *live,
            FreeOrder::Tree(t) => t.len(),
        }
    }

    fn clear(&mut self) {
        *self = FreeOrder::default();
    }

    fn first(&self) -> Option<FreeEntry> {
        match self {
            FreeOrder::Queue { entries, .. } => entries.front().map(|&(e, _)| e),
            FreeOrder::Tree(t) => t.first().copied(),
        }
    }

    /// Ascending live entries.
    fn iter(&self) -> Box<dyn Iterator<Item = FreeEntry> + '_> {
        match self {
            FreeOrder::Queue { entries, .. } => {
                Box::new(entries.iter().filter(|&&(_, live)| live).map(|&(e, _)| e))
            }
            FreeOrder::Tree(t) => Box::new(t.iter().copied()),
        }
    }

    fn insert(&mut self, e: FreeEntry) -> bool {
        let FreeOrder::Queue { entries, live } = self else {
            let FreeOrder::Tree(t) = self else { unreachable!() };
            return t.insert(e);
        };
        if entries.back().is_none_or(|&(b, _)| b < e) {
            entries.push_back((e, true));
            *live += 1;
            return true;
        }
        match entries.binary_search_by(|&(x, _)| x.cmp(&e)) {
            Ok(i) => {
                let was = std::mem::replace(&mut entries[i].1, true);
                *live += usize::from(!was);
                !was
            }
            Err(_) => {
                let mut t: BTreeSet<FreeEntry> =
                    entries.iter().filter(|&&(_, l)| l).map(|&(x, _)| x).collect();
                t.insert(e);
                *self = FreeOrder::Tree(t);
                true
            }
        }
    }

    fn remove(&mut self, e: &FreeEntry) -> bool {
        let FreeOrder::Queue { entries, live } = self else {
            let FreeOrder::Tree(t) = self else { unreachable!() };
            return t.remove(e);
        };
        let Ok(i) = entries.binary_search_by(|&(x, _)| x.cmp(e)) else {
            return false;
        };
        if !std::mem::replace(&mut entries[i].1, false) {
            return false;
        }
        *live -= 1;
        while entries.front().is_some_and(|&(_, l)| !l) {
            entries.pop_front();
        }
        while entries.back().is_some_and(|&(_, l)| !l) {
            entries.pop_back();
        }
        if entries.len() > 64 && entries.len() > 2 * *live {
            entries.retain(|&(_, l)| l);
        }
        true
    }

    fn pop_first(&mut self) -> Option<FreeEntry> {
        let FreeOrder::Queue { entries, live } = self else {
            let FreeOrder::Tree(t) = self else { unreachable!() };
            return t.pop_first();
        };
        let (e, _) = entries.pop_front()?;
        *live -= 1;
        while entries.front().is_some_and(|&(_, l)| !l) {
            entries.pop_front();
        }
        Some(e)
    }
}

/// A set of node positions as a bitset: ascending iteration, O(1)
/// insert/remove and word-at-a-time scans for resident runs.
#[derive(Debug, Clone, Default)]
struct PosSet {
    words: Vec<u64>,
    len: u32,
}

impl PosSet {
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn insert(&mut self, pos: u32) -> bool {
        let i = (pos / 64) as usize;
        if i >= self.words.len() {
            self.words.resize(i + 1, 0);
        }
        let bit = 1u64 << (pos % 64);
        let new = self.words[i] & bit == 0;
        self.words[i] |= bit;
        self.len += u32::from(new);
        new
    }

    fn remove(&mut self, pos: u32) -> bool {
        let Some(word) = self.words.get_mut((pos / 64) as usize) else {
            return false;
        };
        let bit = 1u64 << (pos % 64);
        let had = *word & bit != 0;
        *word &= !bit;
        self.len -= u32::from(had);
        had
    }

    /// The first position at or after `start` that is absent, capped at
    /// `limit` (`start` when `start >= limit`).
    fn run_end(&self, start: u32, limit: u32) -> u32 {
        if start >= limit {
            return start;
        }
        let mut i = (start / 64) as usize;
        // Treat the bits below `start` in its word as present.
        let mut word = self.words.get(i).copied().unwrap_or(0) | ((1u64 << (start % 64)) - 1);
        loop {
            if word != u64::MAX {
                let end = i as u32 * 64 + (!word).trailing_zeros();
                return end.min(limit);
            }
            i += 1;
            if i as u32 * 64 >= limit {
                return limit;
            }
            word = self.words.get(i).copied().unwrap_or(0);
        }
    }

    /// Ascending positions.
    fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.words.iter().enumerate().flat_map(|(i, &word)| {
            let mut rest = word;
            std::iter::from_fn(move || {
                (rest != 0).then(|| {
                    let bit = rest.trailing_zeros();
                    rest &= rest - 1;
                    i as u32 * 64 + bit
                })
            })
        })
    }

    /// Remove and return (ascending) every position at or after `k`.
    fn split_off(&mut self, k: u32) -> Vec<u32> {
        let tail: Vec<u32> = self.iter().skip_while(|&pos| pos < k).collect();
        for &pos in &tail {
            self.remove(pos);
        }
        tail
    }
}

/// One worker's view of one node.
#[derive(Debug, Clone, Default)]
struct HbmState {
    /// Published positions. Eviction can leave holes within the node.
    resident: PosSet,
    /// Request ends, used to maintain paths during radix compaction.
    refs: BTreeMap<u32, u32>,
    /// Ranges reserved for promotions in flight.
    landing: Vec<Landing>,
    /// HBM hit counts as breakpoints `(end, count)`, ascending by end.
    hits: Vec<(u32, u32)>,
}

impl HbmState {
    fn is_empty(&self) -> bool {
        self.resident.is_empty() && self.refs.is_empty() && self.landing.is_empty()
    }

    fn resident_end(&self, start: u32, limit: u32) -> u32 {
        self.resident.run_end(start, limit)
    }

    /// The landing range covering the first nonresident position, if any.
    fn landing_at(&self, at: u32) -> Option<&Landing> {
        self.landing.iter().find(|l| l.start <= at && at < l.end)
    }

    fn remove_ref(&mut self, end: u32) {
        if let Some(count) = self.refs.get_mut(&end) {
            *count -= 1;
            if *count == 0 {
                self.refs.remove(&end);
            }
        }
    }
}

/// A range a store holds of one node.
#[derive(Debug, Clone)]
struct TierRange {
    /// Stable identity in a store's eviction order. Tree compaction moves
    /// ranges between nodes, but does not change their ordering identity.
    id: TierRangeId,
    start: u32,
    end: u32,
    /// Recycling stamp: insertion order (FIFO), refreshed on promotion
    /// (LRU / TTL).
    seq: u64,
    /// Primary recycling key (outlook eviction) — 0 otherwise.
    key: u64,
    /// Last insert / promotion time (TTL).
    touched: f64,
    /// Transfer id while the write is arriving.
    arriving: Option<String>,
}

#[derive(Debug, Clone, Default)]
struct TierState {
    /// Ascending, disjoint.
    ranges: Vec<TierRange>,
    /// Positions `< read_upto` have been promoted from this store at least
    /// once (evicting them is not dead bytes).
    read_upto: u32,
}

#[derive(Debug)]
struct Node {
    parent: Option<NodeId>,
    /// Blocks before this node along its path.
    depth: u32,
    hashes: Vec<u64>,
    /// Children by their first hash (small fan-out: a linear scan beats
    /// hashing).
    children: Vec<(u64, NodeId)>,
    hbm: FxHashMap<WorkerId, HbmState>,
    tiers: FxHashMap<StoreId, TierState>,
    /// Announced re-entry: `(next_arrival, upto)` — positions `< upto`
    /// carry it.
    outlook: Option<(f64, u32)>,
    alive: bool,
}

impl Node {
    fn len(&self) -> u32 {
        self.hashes.len() as u32
    }
    fn first_hash(&self) -> Option<u64> {
        self.hashes.first().copied()
    }
    fn child(&self, first_hash: u64) -> Option<NodeId> {
        self.children
            .iter()
            .find(|&&(h, _)| h == first_hash)
            .map(|&(_, id)| id)
    }
    /// Outlook key for positions in `[start, end)`; a range straddling the
    /// outlook boundary is split by the caller.
    fn outlook_key_at(&self, p: u32) -> (u64, Option<f64>) {
        match self.outlook {
            Some((t, upto)) if p < upto => (super::free_queue::outlook_key(Some(t)), Some(t)),
            _ => (super::free_queue::outlook_key(None), None),
        }
    }
    fn outlook_boundary(&self) -> Option<u32> {
        self.outlook.map(|(_, u)| u)
    }
    fn prunable(&self) -> bool {
        self.children.is_empty()
            && self.hbm.values().all(|h| h.is_empty())
            && self.tiers.values().all(|t| t.ranges.is_empty())
    }
}

#[derive(Debug)]
struct WorkerMeta {
    total: u32,
    /// Blocks never used.
    unused: u32,
    /// Free published copies ordered by (policy key, release sequence, hash, id).
    order: FreeOrder,
    seq: u64,
    policy: HbmEviction,
    backed_first: bool,
    /// The worker's lookup tiers, closest first (set by the memory graph).
    tiers: Vec<RadixTier>,
    /// Changes whenever resident HBM is recycled, invalidating an unpinned
    /// peer source's optimistic completion check.
    source_version: u64,
    /// Number of node spans currently pinned as peer-fetch sources.
    fetch_pins: u32,
    /// SPOTLAB: patch 13. Boundary state checkpoints resident here, by the
    /// cumulative hash of the boundary's last block (see [`StateEntry`]).
    states: FxHashMap<u64, StateEntry>,
    /// Their free order, `(key, seq, hash)`: stamped from `seq` like the
    /// content copies, so recycling interleaves the two by recency.
    state_order: BTreeSet<(u64, u64, u64)>,
    /// Sum of the checkpoints' weights: free (evictable) blocks.
    state_blocks: u32,
    cached: FxHashMap<u64, CachedBlock>,
    next_copy: u64,
    landing_copies: FxHashMap<u64, BlockCopy>,
}

#[derive(Debug)]
struct CachedBlock {
    node: NodeId,
    pos: u32,
    /// In publication order. Cache hits always use the first surviving copy.
    /// Almost every block has exactly one copy, kept inline.
    copies: SmallVec<[BlockCopy; 1]>,
}

#[derive(Debug)]
struct BlockCopy {
    id: u64,
    refs: u32,
    free: Option<(u64, u64)>,
}

/// SPOTLAB: patch 13. One boundary state checkpoint in a worker's HBM:
/// `weight` blocks cached and unreferenced, recycled whole in free order
/// with the content copies (AISim's grouped state copy, vLLM's SWA tail and
/// compressor-state blocks of one boundary).
#[derive(Debug, Clone, Copy)]
struct StateEntry {
    key: u64,
    seq: u64,
    weight: u32,
    /// Scheduler step that published it; lookups in that step miss it.
    published: u64,
}

/// Order entry: `(key, seq, range id)`. The range's current tree position is
/// deliberately kept out of this tree: radix splits and merges only update
/// [`StoreMeta::locations`].
type TierOrder = BTreeSet<(u64, u64, TierRangeId)>;

#[derive(Debug)]
struct StoreMeta {
    capacity: u32,
    held: u32,
    order: TierOrder,
    locations: FxHashMap<TierRangeId, (NodeId, u32)>,
    seq: u64,
    eviction: EvictionPolicy,
    /// Exact source spans protected by in-flight promotions. A pinned
    /// store range is skipped wholesale by eviction; this can temporarily
    /// leave the store over capacity until the reader drains.
    pins: BTreeMap<(NodeId, u32, u32, u64), u32>,
    next_pin: u64,
    /// Total blocks protected by `pins`. Tracked alongside the pin map so
    /// stage admission can ask how much room a store has left without
    /// touching the LRU. A conservative sum of protected spans (overlapping
    /// pins double-count, which only nudges the gate slightly conservative).
    pinned_blocks: u32,
    /// Changes whenever held content is removed or evicted.
    source_version: u64,
}

/// A tier a worker can consult during a radix lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RadixTier {
    Store(StoreId),
    /// Candidate source workers on this worker's node, in stable order.
    PeerHbm(Vec<WorkerId>),
}

/// The concrete source selected for a cached span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TierSource {
    Store(StoreId),
    PeerHbm(WorkerId),
}

/// A contiguous cached span and the source that will serve it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TierSpan {
    pub tier: usize,
    pub span: Span,
    pub source: TierSource,
}

/// One concrete source covering an absolute range of a request prefix.
/// Absolute positions remain stable when radix nodes split or merge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TierSourceRange {
    pub source: TierSource,
    pub start: u32,
    pub end: u32,
}

/// What a worker sees of a request's prefix.
#[derive(Debug, Clone, Default)]
pub struct HbmLookup {
    pub path: Path,
    /// Blocks resident in this worker's HBM (prefix).
    pub hbm: u32,
    /// Blocks in flight for another request right after the resident
    /// prefix, and their leader.
    pub landing: u32,
    pub leader: Option<String>,
    /// Beyond HBM + landing: blocks held per tier (index into the worker's
    /// tier list) and their bytes.
    pub tier_blocks: Vec<u32>,
    pub tier_bytes: Vec<u64>,
    /// Blocks reachable in tiers, in order, with their concrete source.
    pub tier_spans: Vec<TierSpan>,
}

impl HbmLookup {
    pub fn cached(&self) -> u32 {
        self.hbm + self.landing + self.tier_blocks.iter().sum::<u32>()
    }
}

/// Allocation-light prefix view used when one routing decision probes many
/// workers. The matched [`Path`] is shared by the whole batch of lookups, and
/// routing only needs the aggregate tier prefix rather than promotion spans.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WorkerLookup {
    pub hbm: u32,
    pub landing: u32,
    pub tier: u32,
}

impl WorkerLookup {
    pub fn cached(&self) -> u32 {
        self.hbm + self.landing + self.tier
    }
}

#[derive(Default)]
struct LookupParts {
    hbm: u32,
    landing: u32,
    leader: Option<String>,
    tier: u32,
    tier_blocks: Vec<u32>,
    tier_bytes: Vec<u64>,
    tier_spans: Vec<TierSpan>,
}

/// A region a worker's HBM recycled.
#[derive(Debug, Clone)]
pub struct HbmEvicted {
    pub span: Span,
    pub next_arrival: Option<f64>,
}

/// Result of taking blocks for a request.
#[derive(Debug, Clone, Default)]
pub struct Acquired {
    /// Blocks newly made resident with content (published fresh blocks).
    pub produced: Vec<Span>,
    /// Regions recycled to make room.
    pub evicted: Vec<HbmEvicted>,
    /// Hit breakpoints touched: `(span, hit count after this hit)`.
    pub hits: Vec<(Span, u32)>,
    /// Fresh blocks (content or anonymous) allocated.
    pub fresh_blocks: u32,
    /// Free-but-cached blocks pulled back into use.
    pub hits_on_free: u32,
    /// Physical copy IDs in request order, including reserved landings.
    pub copies: Vec<u64>,
}

/// A region a store evicted or expired.
#[derive(Debug, Clone)]
pub struct TierEvicted {
    pub span: Span,
    pub write_id: Option<String>,
    /// Never promoted from the store: dead bytes.
    pub dead_bytes: u64,
    pub bytes: u64,
    pub next_arrival: Option<f64>,
}

pub struct Radix {
    nodes: Vec<Node>,
    root: NodeId,
    free_ids: Vec<NodeId>,
    workers: Vec<Option<WorkerMeta>>,
    stores: Vec<StoreMeta>,
    next_tier_range_id: TierRangeId,
    block_size: u32,
    kv_bytes_at: KvBytesFn,
    /// `kv_bytes_at(k × block_size)`, grown on demand.
    boundary_bytes: RefCell<Vec<u64>>,
    /// Capacity/eviction attempts blocked by a pinned promotion source.
    pin_stalls: u64,
    /// Current radix nodes carrying each in-flight destination landing.
    /// This keeps completion rechecks proportional to the landing path while
    /// split/merge maintenance preserves stable identities.
    landing_nodes: FxHashMap<(WorkerId, String), Vec<NodeId>>,
}

impl std::fmt::Debug for Radix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Radix")
            .field("nodes", &self.nodes.len())
            .field("workers", &self.workers.len())
            .field("stores", &self.stores.len())
            .finish()
    }
}

impl Radix {
    pub fn new(block_size: u32, kv_bytes_at: KvBytesFn) -> Self {
        let root = Node {
            parent: None,
            depth: 0,
            hashes: Vec::new(),
            children: Vec::new(),
            hbm: FxHashMap::default(),
            tiers: FxHashMap::default(),
            outlook: None,
            alive: true,
        };
        Self {
            nodes: vec![root],
            root: 0,
            free_ids: Vec::new(),
            workers: Vec::new(),
            stores: Vec::new(),
            next_tier_range_id: 0,
            block_size: block_size.max(1),
            kv_bytes_at,
            boundary_bytes: RefCell::new(vec![0]),
            pin_stalls: 0,
            landing_nodes: FxHashMap::default(),
        }
    }

    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    /// KV bytes at block boundary `k` (i.e. of `k × block_size` tokens).
    fn bytes_at_boundary(&self, k: u32) -> u64 {
        let mut b = self.boundary_bytes.borrow_mut();
        while b.len() <= k as usize {
            let n = b.len() as u32;
            b.push((self.kv_bytes_at)(n * self.block_size));
        }
        b[k as usize]
    }

    /// KV bytes of a `tokens`-token sequence.
    pub fn kv_bytes_for_tokens(&self, tokens: u32) -> u64 {
        (self.kv_bytes_at)(tokens)
    }

    /// Bytes of a span (positions absolute along its path).
    pub fn span_bytes(&self, span: Span) -> u64 {
        let d = self.nodes[span.node as usize].depth;
        self.bytes_at_boundary(d + span.end)
            .saturating_sub(self.bytes_at_boundary(d + span.start))
    }

    /// Bytes of block `[k, k+1)` along any path.
    pub fn block_bytes(&self, k: u32) -> u64 {
        self.bytes_at_boundary(k + 1)
            .saturating_sub(self.bytes_at_boundary(k))
    }

    // ------------------------------------------------------------------
    // Registration

    /// Register worker `w` with `total` HBM blocks.
    pub fn register_worker(
        &mut self,
        w: WorkerId,
        total: u32,
        policy: HbmEviction,
        backed_first: bool,
    ) {
        if self.workers.len() <= w {
            self.workers.resize_with(w + 1, || None);
        }
        self.workers[w] = Some(WorkerMeta {
            total,
            unused: total,
            order: FreeOrder::default(),
            seq: 0,
            policy,
            backed_first,
            tiers: Vec::new(),
            source_version: 0,
            fetch_pins: 0,
            states: FxHashMap::default(),
            state_order: BTreeSet::new(),
            state_blocks: 0,
            cached: FxHashMap::default(),
            next_copy: 1,
            landing_copies: FxHashMap::default(),
        });
    }

    pub fn has_worker(&self, w: WorkerId) -> bool {
        self.workers.get(w).is_some_and(|m| m.is_some())
    }

    pub fn set_worker_tiers(&mut self, w: WorkerId, tiers: Vec<StoreId>) {
        self.wm(w).tiers = tiers.into_iter().map(RadixTier::Store).collect();
    }

    pub fn set_worker_lookup_tiers(&mut self, w: WorkerId, tiers: Vec<RadixTier>) {
        self.wm(w).tiers = tiers;
    }

    pub fn worker_tiers(&self, w: WorkerId) -> &[RadixTier] {
        &self.w(w).tiers
    }

    pub fn pin_stalls(&self) -> u64 {
        self.pin_stalls
    }

    /// Generation of a promotion source. An unchanged generation proves no
    /// source block could have disappeared while a transfer was in flight.
    pub fn source_version(&self, source: TierSource) -> u64 {
        match source {
            TierSource::Store(store) => self.stores[store].source_version,
            TierSource::PeerHbm(worker) => self.w(worker).source_version,
        }
    }

    pub fn set_worker_hbm_policy(&mut self, w: WorkerId, policy: HbmEviction, backed_first: bool) {
        let m = self.wm(w);
        m.policy = policy;
        m.backed_first = backed_first;
    }

    /// Forget worker `w`'s HBM: every node drops its state for `w` (resident
    /// blocks, request and reader pins, landings) and the worker keeps a
    /// registration with no capacity, so a late reference to it — a peer
    /// promotion that was reading from it — finds nothing. Nodes left empty
    /// are pruned.
    pub fn retire_worker(&mut self, w: WorkerId) {
        let touched: Vec<NodeId> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.alive && n.hbm.contains_key(&w))
            .map(|(i, _)| i as NodeId)
            .collect();
        for &node in &touched {
            self.nodes[node as usize].hbm.remove(&w);
        }
        let m = self.wm(w);
        m.total = 0;
        m.unused = 0;
        m.order.clear();
        m.tiers.clear();
        m.fetch_pins = 0;
        m.states.clear();
        m.state_order.clear();
        m.state_blocks = 0;
        m.cached.clear();
        m.landing_copies.clear();
        m.source_version = m.source_version.wrapping_add(1);
        self.landing_nodes.retain(|(worker, _), _| *worker != w);
        for node in touched {
            self.prune_if_empty(node);
        }
    }

    /// Register a store with `capacity` blocks; returns its id.
    pub fn add_store(&mut self, capacity: u32, eviction: EvictionPolicy) -> StoreId {
        self.stores.push(StoreMeta {
            capacity,
            held: 0,
            order: BTreeSet::new(),
            locations: FxHashMap::default(),
            seq: 0,
            eviction,
            pins: BTreeMap::new(),
            next_pin: 1,
            pinned_blocks: 0,
            source_version: 0,
        });
        self.stores.len() - 1
    }

    pub fn set_store_eviction(&mut self, s: StoreId, eviction: EvictionPolicy) {
        self.stores[s].eviction = eviction;
    }

    pub fn store_held_blocks(&self, s: StoreId) -> u32 {
        self.stores[s].held
    }

    pub fn store_capacity_blocks(&self, s: StoreId) -> u32 {
        self.stores[s].capacity
    }

    /// Blocks protected in `s` (in-flight or retained stage copies and
    /// in-flight source pins): eviction and stage admission skip them.
    pub fn store_pinned_blocks(&self, s: StoreId) -> u32 {
        self.stores[s].pinned_blocks
    }

    /// Room store `s` has left for a new stage after guarding everything
    /// currently pinned: new stage blocks may only displace unpinned
    /// resident blocks, so at most `capacity - pinned_blocks` fit.
    pub fn store_available_for_stage(&self, s: StoreId) -> u64 {
        (self.stores[s].capacity).saturating_sub(self.stores[s].pinned_blocks) as u64
    }

    fn w(&self, w: WorkerId) -> &WorkerMeta {
        self.workers[w].as_ref().expect("registered worker")
    }
    fn wm(&mut self, w: WorkerId) -> &mut WorkerMeta {
        self.workers[w].as_mut().expect("registered worker")
    }

    /// Free blocks include blank slots, reclaimable content and checkpoints.
    pub fn free_blocks(&self, w: WorkerId) -> u32 {
        let m = self.w(w);
        m.unused + m.order.len() as u32 + m.state_blocks
    }

    fn hold_first_copy(&mut self, w: WorkerId, hash: u64) -> u64 {
        let m = self.wm(w);
        let block = m.cached.get_mut(&hash).expect("resident block");
        Self::hold_block(&mut m.order, block, hash)
    }

    /// Take one reference on `block`'s first copy, leaving the free order.
    fn hold_block(
        order: &mut FreeOrder,
        block: &mut CachedBlock,
        hash: u64,
    ) -> u64 {
        let copy = &mut block.copies[0];
        if let Some((key, seq)) = copy.free.take() {
            order.remove(&(key, seq, hash, copy.id));
        }
        copy.refs += 1;
        copy.id
    }

    fn release_copy(&mut self, w: WorkerId, hash: u64, id: u64) {
        assert!(self.release_held(w, hash, id), "held copy");
    }

    /// Drop one reference on published copy `id` of `hash`, entering the
    /// free order when it reaches zero. `false` (nothing changed) when `w`
    /// has no such published copy.
    fn release_held(&mut self, w: WorkerId, hash: u64, id: u64) -> bool {
        let m = self.workers[w].as_mut().expect("registered worker");
        let Some(block) = m.cached.get_mut(&hash) else {
            return false;
        };
        let (node, pos) = (block.node, block.pos);
        let Some(copy) = block.copies.iter_mut().find(|copy| copy.id == id) else {
            return false;
        };
        copy.refs = copy.refs.checked_sub(1).expect("releasing a held copy");
        if copy.refs == 0 {
            let key = if matches!(m.policy, HbmEviction::Outlook {}) {
                self.nodes[node as usize].outlook_key_at(pos).0
            } else {
                0
            };
            m.seq += 1;
            copy.free = Some((key, m.seq));
            m.order.insert((key, m.seq, hash, copy.id));
        }
        true
    }

    fn new_copy(&mut self, w: WorkerId) -> BlockCopy {
        let m = self.wm(w);
        let id = m.next_copy;
        m.next_copy += 1;
        BlockCopy {
            id,
            refs: 1,
            free: None,
        }
    }

    fn publish_copy(&mut self, w: WorkerId, node: NodeId, pos: u32, copy: BlockCopy) -> bool {
        let hash = self.nodes[node as usize].hashes[pos as usize];
        let m = self.wm(w);
        let block = m.cached.entry(hash).or_insert_with(|| CachedBlock {
            node,
            pos,
            copies: SmallVec::new(),
        });
        let first = block.copies.is_empty();
        block.copies.push(copy);
        if first {
            self.nodes[node as usize]
                .hbm
                .entry(w)
                .or_default()
                .resident
                .insert(pos);
        }
        first
    }

    // ------------------------------------------------------------------
    // SPOTLAB: patch 13. Boundary state checkpoints (HBM only).

    /// Free-order key of a checkpoint: the no-outlook key under the outlook
    /// policy, else 0 like every LRU content run.
    fn state_key(&self, w: WorkerId) -> u64 {
        match self.w(w).policy {
            HbmEviction::Outlook {} => super::free_queue::outlook_key(None),
            _ => 0,
        }
    }

    /// Cache a `weight`-block state checkpoint at boundary `hash` on worker
    /// `w`, published in scheduler step `step`, as the most recently freed
    /// entry; recycles the least recently freed blocks to make room. Skipped
    /// (`None`) when `hash` already has one or the free blocks cannot hold
    /// it, as AISim's `publish_window` skips. Returns the content evicted.
    pub fn state_publish(
        &mut self,
        w: WorkerId,
        hash: u64,
        weight: u32,
        step: u64,
    ) -> Option<Vec<HbmEvicted>> {
        if weight == 0 || self.w(w).states.contains_key(&hash) || self.free_blocks(w) < weight {
            return None;
        }
        let evicted = self.take_free(w, weight);
        let key = self.state_key(w);
        let m = self.wm(w);
        m.seq += 1;
        let seq = m.seq;
        m.states.insert(
            hash,
            StateEntry {
                key,
                seq,
                weight,
                published: step,
            },
        );
        m.state_order.insert((key, seq, hash));
        m.state_blocks += weight;
        Some(evicted)
    }

    /// Whether worker `w` holds the checkpoint at boundary `hash`, visible to
    /// a lookup in scheduler step `step` (one published in that same step is
    /// not, as in AISim's `StateCacheManager::visible`).
    pub fn state_visible(&self, w: WorkerId, hash: u64, step: u64) -> bool {
        self.w(w)
            .states
            .get(&hash)
            .is_some_and(|e| e.published < step)
    }

    /// A request resumed from the checkpoint at `hash`: it becomes the most
    /// recently used (vLLM / AISim release the restore source back to the
    /// free queue's tail).
    pub fn state_touch(&mut self, w: WorkerId, hash: u64) {
        let Some(e) = self.w(w).states.get(&hash).copied() else {
            return;
        };
        let m = self.wm(w);
        m.seq += 1;
        let seq = m.seq;
        m.state_order.remove(&(e.key, e.seq, hash));
        m.state_order.insert((e.key, seq, hash));
        m.states.get_mut(&hash).expect("checked above").seq = seq;
    }

    /// Checkpoints resident on worker `w` and their blocks.
    pub fn state_count(&self, w: WorkerId) -> (usize, u32) {
        let m = self.w(w);
        (m.states.len(), m.state_blocks)
    }

    pub fn total_blocks(&self, w: WorkerId) -> u32 {
        self.w(w).total
    }

    // ------------------------------------------------------------------
    // Paths

    /// Length of the common prefix of two cumulative-hash slices. Once a
    /// cumulative hash differs, later positions cannot match the same chain,
    /// so one last-position check and a binary search are sufficient.
    fn matching_hashes(a: &[u64], b: &[u64]) -> usize {
        let cmp = a.len().min(b.len());
        if cmp == 0 || a[0] != b[0] {
            return 0;
        }
        if a[cmp - 1] == b[cmp - 1] {
            return cmp;
        }
        let (mut lo, mut hi) = (0usize, cmp - 1);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if a[mid] == b[mid] {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        hi
    }

    /// Longest matching prefix of `hashes` in the tree, without inserting.
    /// Node segments are compared at their last covered hash (hashes are
    /// cumulative), so a mismatch inside a node is located by binary search.
    pub fn resolve(&self, hashes: &[u64]) -> Path {
        let mut path = Path::default();
        let mut cur = self.root;
        let mut pos = 0usize;
        while pos < hashes.len() {
            let Some(child) = self.nodes[cur as usize].child(hashes[pos]) else {
                break;
            };
            let node = &self.nodes[child as usize];
            let n = node.len() as usize;
            let avail = hashes.len() - pos;
            let cmp = avail.min(n);
            let matched = if hashes[pos + cmp - 1] == node.hashes[cmp - 1] {
                cmp
            } else {
                // Diverges inside: binary search the last agreeing position.
                let (mut lo, mut hi) = (0usize, cmp - 1); // hashes[pos+lo] agrees (child key), hi disagrees
                while hi - lo > 1 {
                    let mid = (lo + hi) / 2;
                    if hashes[pos + mid] == node.hashes[mid] {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                lo + 1
            };
            path.segs.push(Seg {
                node: child,
                len: matched as u32,
            });
            path.blocks += matched as u32;
            pos += matched;
            if matched < n {
                break;
            }
            cur = child;
        }
        path
    }

    /// Current radix spans reserved as `leader`'s landing in the absolute
    /// request range `[from, upto)`. Landing tags move with their ranges when
    /// radix nodes split or merge, so this is a stable alternative to keeping
    /// either node ids or a copy of a potentially very long prompt.
    fn landing_spans_between(
        &self,
        w: WorkerId,
        leader: &str,
        from: u32,
        upto: u32,
    ) -> Vec<(u32, Span)> {
        let mut spans = Vec::new();
        let key = (w, leader.to_string());
        for &node_id in self.landing_nodes.get(&key).into_iter().flatten() {
            let node = &self.nodes[node_id as usize];
            let Some(hbm) = node.hbm.get(&w) else {
                continue;
            };
            for landing in hbm.landing.iter().filter(|l| l.leader == leader) {
                let start = landing.start.max(from.saturating_sub(node.depth));
                let end = landing.end.min(upto.saturating_sub(node.depth));
                if start < end {
                    spans.push((
                        node.depth + start,
                        Span {
                            node: node_id,
                            start,
                            end,
                        },
                    ));
                }
            }
        }
        spans.sort_unstable_by_key(|(start, _)| *start);
        spans
    }

    /// Absolute end of the destination blocks actually reserved for a
    /// leader. Lookup can expose the block containing the final usable token
    /// even when an already-held block means no new landing was allocated.
    pub fn landing_end(&self, w: WorkerId, leader: &str) -> Option<u32> {
        let key = (w, leader.to_string());
        self.landing_nodes
            .get(&key)
            .into_iter()
            .flatten()
            .flat_map(|&node_id| {
                let node = &self.nodes[node_id as usize];
                node.hbm.get(&w).into_iter().flat_map(move |hbm| {
                    hbm.landing
                        .iter()
                        .filter(move |landing| landing.leader == leader)
                        .map(move |landing| node.depth + landing.end)
                })
            })
            .max()
    }

    /// Resolve source spans for the slots owned by this transfer at submission.
    /// Landing tags can move with radix splits or be consumed at publication.
    pub fn landing_source_spans(
        &self,
        w: WorkerId,
        leader: &str,
        ranges: &[TierSourceRange],
    ) -> Vec<(TierSource, Span)> {
        let Some((from, upto)) = ranges
            .first()
            .zip(ranges.last())
            .map(|(first, last)| (first.start, last.end))
        else {
            return Vec::new();
        };
        let landings = self.landing_spans_between(w, leader, from, upto);
        let mut landing_index = 0usize;
        let mut out = Vec::new();
        for range in ranges {
            let mut cursor = range.start;
            while cursor < range.end {
                while landing_index < landings.len()
                    && landings[landing_index].0 + landings[landing_index].1.len() <= cursor
                {
                    landing_index += 1;
                }
                let Some(&(absolute, span)) = landings.get(landing_index) else {
                    break;
                };
                cursor = cursor.max(absolute);
                if cursor >= range.end {
                    break;
                }
                let offset = cursor - absolute;
                let take = (span.len() - offset).min(range.end - cursor);
                out.push((
                    range.source,
                    Span {
                        start: span.start + offset,
                        end: span.start + offset + take,
                        ..span
                    },
                ));
                cursor += take;
            }
        }
        out
    }

    /// The path for `hashes`, inserting what is missing (splitting a node
    /// where the hashes diverge inside it).
    pub fn insert(&mut self, hashes: &[u64]) -> Path {
        let mut path = self.resolve(hashes);
        if path.blocks as usize == hashes.len() {
            return path;
        }
        // Where the match ended: either mid-node (split there) or at a node
        // boundary with no child for the next hash.
        let mut parent = self.root;
        if let Some(last) = path.segs.last().copied() {
            let node_len = self.nodes[last.node as usize].len();
            parent = if last.len < node_len {
                self.split(last.node, last.len);
                last.node
            } else {
                last.node
            };
        }
        let rest = &hashes[path.blocks as usize..];
        let leaf = self.new_node(Some(parent), rest.to_vec());
        self.nodes[parent as usize].children.push((rest[0], leaf));
        path.segs.push(Seg {
            node: leaf,
            len: rest.len() as u32,
        });
        path.blocks += rest.len() as u32;
        path
    }

    /// Rebuild `[0, upto)` through parent pointers from a cached request leaf.
    ///
    /// The leaf hint is valid only while its node is alive and the cumulative
    /// hash at `cached_blocks` still identifies the request. A split that moves
    /// that position or a merge that removes the child therefore fails this
    /// O(1) validation; splits above the leaf remain valid and the new parent
    /// chain is picked up here. `out` is cleared in place so live requests
    /// reuse their path allocation.
    pub(crate) fn rebuild_cached_path(
        &self,
        leaf: NodeId,
        cached_blocks: u32,
        cached_hash: u64,
        upto: u32,
        out: &mut Path,
    ) -> bool {
        let Some(node) = self.nodes.get(leaf as usize) else {
            return false;
        };
        let local_end = cached_blocks.saturating_sub(node.depth);
        if !node.alive
            || cached_blocks <= node.depth
            || local_end > node.len()
            || node.hashes[local_end as usize - 1] != cached_hash
            || upto > cached_blocks
        {
            return false;
        }

        out.segs.clear();
        out.blocks = upto;
        if upto == 0 {
            return true;
        }

        let mut cur = leaf;
        while cur != self.root && self.nodes[cur as usize].depth >= upto {
            cur = self.nodes[cur as usize]
                .parent
                .expect("non-root radix node has a parent");
        }
        while cur != self.root {
            let node = &self.nodes[cur as usize];
            debug_assert!(node.alive, "live leaf has a live parent chain");
            debug_assert!(node.depth < upto);
            out.segs.push(Seg {
                node: cur,
                len: (upto - node.depth).min(node.len()),
            });
            cur = node.parent.expect("non-root radix node has a parent");
        }
        out.segs.reverse();
        true
    }

    /// Insert `hashes` by continuing from a validated request leaf instead of
    /// resolving its full prefix from the root. The common decode-growth case
    /// extends a childless leaf in place; branches are followed or split from
    /// the cached position exactly as [`Self::insert`] would do.
    ///
    /// Returns `false` without changing the tree when the hint is stale, so the
    /// caller can fall back to a root-based insert.
    pub(crate) fn insert_from_cached(
        &mut self,
        leaf: NodeId,
        cached_blocks: u32,
        cached_hash: u64,
        hashes: &[u64],
        out: &mut Path,
    ) -> bool {
        if cached_blocks as usize > hashes.len()
            || !self.rebuild_cached_path(leaf, cached_blocks, cached_hash, cached_blocks, out)
        {
            return false;
        }
        if cached_blocks as usize == hashes.len() {
            return true;
        }

        let mut cur = leaf;
        let mut pos = cached_blocks as usize;
        loop {
            let local = pos as u32 - self.nodes[cur as usize].depth;
            let node_len = self.nodes[cur as usize].len();

            // A request may have ended part-way through a node which another
            // request already extended. Match that suffix before branching.
            if local < node_len {
                let available = (node_len - local) as usize;
                let wanted = hashes.len() - pos;
                let cmp = available.min(wanted);
                let node = &self.nodes[cur as usize];
                let node_hashes = &node.hashes[local as usize..local as usize + cmp];
                let request_hashes = &hashes[pos..pos + cmp];
                let matched = Self::matching_hashes(node_hashes, request_hashes);
                out.segs.last_mut().expect("cached path has a leaf").len += matched as u32;
                out.blocks += matched as u32;
                pos += matched;
                if pos == hashes.len() {
                    return true;
                }
                if local + (matched as u32) < node_len {
                    self.split(cur, local + matched as u32);
                    let rest = &hashes[pos..];
                    let new_leaf = self.new_node(Some(cur), rest.to_vec());
                    self.nodes[cur as usize].children.push((rest[0], new_leaf));
                    out.segs.push(Seg {
                        node: new_leaf,
                        len: rest.len() as u32,
                    });
                    out.blocks += rest.len() as u32;
                    return true;
                }
            }

            debug_assert_eq!(pos as u32, self.nodes[cur as usize].depth + node_len);
            let next = hashes[pos];
            let Some(child) = self.nodes[cur as usize].child(next) else {
                // Keep existing node boundaries for tiered demotion and
                // backed-first workers.
                let append_in_place = {
                    let node = &self.nodes[cur as usize];
                    node.children.is_empty()
                        && node.tiers.is_empty()
                        && node.hbm.keys().all(|&w| !self.w(w).backed_first)
                };
                if append_in_place {
                    let rest = &hashes[pos..];
                    self.nodes[cur as usize].hashes.extend_from_slice(rest);
                    out.segs.last_mut().expect("cached path has a leaf").len += rest.len() as u32;
                    out.blocks += rest.len() as u32;
                    return true;
                }
                let rest = &hashes[pos..];
                let new_leaf = self.new_node(Some(cur), rest.to_vec());
                self.nodes[cur as usize].children.push((rest[0], new_leaf));
                out.segs.push(Seg {
                    node: new_leaf,
                    len: rest.len() as u32,
                });
                out.blocks += rest.len() as u32;
                return true;
            };

            let child_len = self.nodes[child as usize].len() as usize;
            let cmp = child_len.min(hashes.len() - pos);
            let node_hashes = &self.nodes[child as usize].hashes[..cmp];
            let request_hashes = &hashes[pos..pos + cmp];
            let matched = Self::matching_hashes(node_hashes, request_hashes);
            debug_assert!(matched > 0, "child key matched the next hash");
            out.segs.push(Seg {
                node: child,
                len: matched as u32,
            });
            out.blocks += matched as u32;
            pos += matched;
            cur = child;
            if pos == hashes.len() {
                return true;
            }
            if matched < child_len {
                self.split(child, matched as u32);
                let rest = &hashes[pos..];
                let new_leaf = self.new_node(Some(child), rest.to_vec());
                self.nodes[child as usize]
                    .children
                    .push((rest[0], new_leaf));
                out.segs.push(Seg {
                    node: new_leaf,
                    len: rest.len() as u32,
                });
                out.blocks += rest.len() as u32;
                return true;
            }
        }
    }

    fn new_node(&mut self, parent: Option<NodeId>, hashes: Vec<u64>) -> NodeId {
        let depth = parent.map_or(0, |p| {
            let pn = &self.nodes[p as usize];
            pn.depth + pn.len()
        });
        let node = Node {
            parent,
            depth,
            hashes,
            children: Vec::new(),
            hbm: FxHashMap::default(),
            tiers: FxHashMap::default(),
            outlook: None,
            alive: true,
        };
        if let Some(id) = self.free_ids.pop() {
            self.nodes[id as usize] = node;
            id
        } else {
            self.nodes.push(node);
            (self.nodes.len() - 1) as NodeId
        }
    }

    /// Split `node` at `k` (`0 < k < len`): the node keeps `[0, k)`, a new
    /// child takes `[k, len)` with all of the node's children and the tail
    /// of every worker's and store's state.
    fn split(&mut self, node: NodeId, k: u32) -> NodeId {
        let tail_hashes = self.nodes[node as usize].hashes.split_off(k as usize);
        let children = std::mem::take(&mut self.nodes[node as usize].children);
        let tail = self.new_node(Some(node), tail_hashes);
        for (_, c) in &children {
            self.nodes[*c as usize].parent = Some(tail);
        }
        self.nodes[tail as usize].children = children;
        let first = self.nodes[tail as usize].first_hash().unwrap();
        self.nodes[node as usize].children.push((first, tail));

        // Outlook.
        if let Some((t, upto)) = self.nodes[node as usize].outlook {
            self.nodes[node as usize].outlook = Some((t, upto.min(k)));
            if upto > k {
                self.nodes[tail as usize].outlook = Some((t, upto - k));
            }
        }

        // HBM state per worker.
        let workers: Vec<WorkerId> = self.nodes[node as usize].hbm.keys().copied().collect();
        for w in workers {
            let mut head = self.nodes[node as usize].hbm.remove(&w).unwrap();
            let tail_positions = head.resident.split_off(k);
            let mut tail_state = HbmState::default();
            for pos in tail_positions {
                let hash = self.nodes[tail as usize].hashes[(pos - k) as usize];
                let block = self.wm(w).cached.get_mut(&hash).unwrap();
                block.node = tail;
                block.pos = pos - k;
                tail_state.resident.insert(pos - k);
            }
            // Refs: ends beyond k pin the whole head and continue in the tail.
            let mut head_refs = BTreeMap::new();
            for (&end, &c) in &head.refs {
                if end > k {
                    *head_refs.entry(k).or_insert(0) += c;
                    *tail_state.refs.entry(end - k).or_insert(0) += c;
                } else {
                    *head_refs.entry(end).or_insert(0) += c;
                }
            }
            head.refs = head_refs;
            let mut head_landing = Vec::new();
            for l in head.landing.drain(..) {
                if l.end <= k {
                    head_landing.push(l);
                } else if l.start >= k {
                    tail_state.landing.push(Landing {
                        start: l.start - k,
                        end: l.end - k,
                        leader: l.leader,
                    });
                } else {
                    tail_state.landing.push(Landing {
                        start: 0,
                        end: l.end - k,
                        leader: l.leader.clone(),
                    });
                    head_landing.push(Landing { end: k, ..l });
                }
            }
            head.landing = head_landing;
            let mut head_hits = Vec::new();
            for (end, c) in head.hits.drain(..) {
                if end <= k {
                    head_hits.push((end, c));
                } else {
                    // Counts are non-increasing: the head's last breakpoint
                    // takes this count up to k; the tail continues.
                    if head_hits.last().is_none_or(|&(e, _)| e < k) {
                        head_hits.push((k, c));
                    }
                    tail_state.hits.push((end - k, c));
                }
            }
            head.hits = head_hits;
            self.nodes[node as usize].hbm.insert(w, head);
            if !tail_state.is_empty() || !tail_state.hits.is_empty() {
                self.nodes[tail as usize].hbm.insert(w, tail_state);
            }
        }

        // Store state.
        let stores: Vec<StoreId> = self.nodes[node as usize].tiers.keys().copied().collect();
        for s in stores {
            let mut head = self.nodes[node as usize].tiers.remove(&s).unwrap();
            let mut tail_state = TierState {
                read_upto: head.read_upto.saturating_sub(k),
                ..Default::default()
            };
            head.read_upto = head.read_upto.min(k);
            let mut head_ranges = Vec::new();
            for r in head.ranges.drain(..) {
                if r.end <= k {
                    head_ranges.push(r);
                } else if r.start >= k {
                    let moved = TierRange {
                        start: r.start - k,
                        end: r.end - k,
                        ..r
                    };
                    self.stores[s]
                        .locations
                        .insert(moved.id, (tail, moved.start));
                    tail_state.ranges.push(moved);
                } else {
                    let new_id = self.new_tier_range_id();
                    // Preserve the old `(node, start)` tie-break for the two
                    // pieces: the lower node keeps the lower, existing id.
                    let (head_id, tail_id) = if node < tail {
                        (r.id, new_id)
                    } else {
                        (new_id, r.id)
                    };
                    let tail_range = TierRange {
                        id: tail_id,
                        start: 0,
                        end: r.end - k,
                        seq: r.seq,
                        key: r.key,
                        touched: r.touched,
                        arriving: r.arriving.clone(),
                    };
                    let head_range = TierRange {
                        id: head_id,
                        end: k,
                        ..r
                    };
                    self.stores[s]
                        .locations
                        .insert(head_range.id, (node, head_range.start));
                    self.stores[s]
                        .locations
                        .insert(tail_range.id, (tail, tail_range.start));
                    self.stores[s]
                        .order
                        .insert((tail_range.key, tail_range.seq, new_id));
                    tail_state.ranges.push(tail_range);
                    head_ranges.push(head_range);
                }
            }
            head.ranges = head_ranges;
            self.nodes[node as usize].tiers.insert(s, head);
            if !tail_state.ranges.is_empty() {
                self.nodes[tail as usize].tiers.insert(s, tail_state);
            }
            let pins: Vec<_> = self.stores[s]
                .pins
                .iter()
                .filter(|&(&(n, _, _, _), _)| n == node)
                .map(|(&key, &count)| (key, count))
                .collect();
            for ((_, start, end, id), count) in pins {
                self.stores[s].pins.remove(&(node, start, end, id));
                if start < k {
                    *self.stores[s]
                        .pins
                        .entry((node, start, end.min(k), id))
                        .or_insert(0) += count;
                }
                if end > k {
                    *self.stores[s]
                        .pins
                        .entry((tail, start.saturating_sub(k), end - k, id))
                        .or_insert(0) += count;
                }
            }
        }
        for ((w, leader), nodes) in &mut self.landing_nodes {
            if !nodes.contains(&node) {
                continue;
            }
            let head_has = self.nodes[node as usize]
                .hbm
                .get(w)
                .is_some_and(|h| h.landing.iter().any(|l| l.leader == *leader));
            let tail_has = self.nodes[tail as usize]
                .hbm
                .get(w)
                .is_some_and(|h| h.landing.iter().any(|l| l.leader == *leader));
            nodes.retain(|&id| id != node);
            if head_has {
                nodes.push(node);
            }
            if tail_has {
                nodes.push(tail);
            }
            nodes.sort_unstable();
            nodes.dedup();
        }
        tail
    }

    /// Drop `node` and its ancestors while they hold no state and no
    /// children. Callers run it after a batch that may have emptied a node
    /// is fully processed (its evicted regions written on or dropped).
    pub fn prune_if_empty(&mut self, mut node: NodeId) {
        while node != self.root
            && self.nodes[node as usize].alive
            && self.nodes[node as usize].prunable()
        {
            let n = &mut self.nodes[node as usize];
            n.alive = false;
            let parent = n.parent.unwrap();
            let first = n.first_hash();
            n.hbm.clear();
            n.tiers.clear();
            n.hashes = Vec::new();
            if let Some(h) = first {
                self.nodes[parent as usize]
                    .children
                    .retain(|&(k, _)| k != h);
            }
            self.free_ids.push(node);
            node = parent;
        }
        // The last survivor may now be a node with a single child: compact.
        if node != self.root && self.nodes[node as usize].alive {
            self.try_merge_down(node);
        }
    }

    /// Merge `node` with its only child when their state is a consistent
    /// prefix (the child's HBM/store ranges continue the node's), so a chain
    /// forked at every step compacts back into one run once the side
    /// branches are gone.
    fn try_merge_down(&mut self, node: NodeId) {
        let n = &self.nodes[node as usize];
        if n.children.len() != 1 {
            return;
        }
        let child = n.children[0].1;
        let k = n.len();
        let c = &self.nodes[child as usize];
        // Outlook compatibility.
        let outlook = match (n.outlook, c.outlook) {
            (None, None) => None,
            (Some((t, u)), None) => Some((t, u)),
            (Some((t, u)), Some((t2, u2))) if u == k && t == t2 => Some((t, k + u2)),
            _ => return,
        };
        // Endpoint references in the parent must cover the child's refs.
        let workers: Vec<WorkerId> = n.hbm.keys().chain(c.hbm.keys()).copied().collect();
        let mut workers_dedup = workers.clone();
        workers_dedup.sort_unstable();
        workers_dedup.dedup();
        for &w in &workers_dedup {
            let hp = n.hbm.get(&w);
            let hc = c.hbm.get(&w);
            let refs_at_k = hp.and_then(|h| h.refs.get(&k)).copied().unwrap_or(0);
            if let Some(hc) = hc {
                let child_refs: u32 = hc.refs.values().sum();
                if child_refs > refs_at_k {
                    return;
                }
                if !hc.landing.is_empty() && hp.is_some_and(|h| !h.landing.is_empty()) {
                    return;
                }
            }
        }
        // Store states: only require the child's ranges to be shiftable
        // (always true).
        // Commit the merge.
        let mut cn = std::mem::replace(
            &mut self.nodes[child as usize],
            Node {
                parent: None,
                depth: 0,
                hashes: Vec::new(),
                children: Vec::new(),
                hbm: FxHashMap::default(),
                tiers: FxHashMap::default(),
                outlook: None,
                alive: false,
            },
        );
        self.free_ids.push(child);
        for &(_, gc) in &cn.children {
            self.nodes[gc as usize].parent = Some(node);
        }
        for (&w, hc) in &cn.hbm {
            for pos in hc.resident.iter() {
                let block = self.wm(w).cached.get_mut(&cn.hashes[pos as usize]).unwrap();
                block.node = node;
                block.pos = k + pos;
            }
        }
        let n = &mut self.nodes[node as usize];
        n.hashes.append(&mut cn.hashes);
        n.children = std::mem::take(&mut cn.children);
        n.outlook = outlook;
        for (w, hc) in cn.hbm.drain() {
            let hp = n.hbm.entry(w).or_default();
            for pos in hc.resident.iter() {
                hp.resident.insert(k + pos);
            }
            let child_refs: u32 = hc.refs.values().sum();
            if child_refs > 0 {
                let e = hp.refs.get_mut(&k).unwrap();
                *e -= child_refs;
                if *e == 0 {
                    hp.refs.remove(&k);
                }
            }
            for (end, cnt) in hc.refs {
                *hp.refs.entry(k + end).or_insert(0) += cnt;
            }
            for l in hc.landing {
                hp.landing.push(Landing {
                    start: k + l.start,
                    end: k + l.end,
                    leader: l.leader,
                });
            }
            for (end, cnt) in hc.hits {
                if let Some(last) = hp.hits.last_mut() {
                    if last.1 == cnt {
                        last.0 = k + end;
                        continue;
                    }
                }
                hp.hits.push((k + end, cnt));
            }
        }
        for (s, tc) in cn.tiers.drain() {
            let tp = n.tiers.entry(s).or_default();
            if tc.read_upto > 0 {
                tp.read_upto = k + tc.read_upto;
            }
            for r in tc.ranges {
                let moved = TierRange {
                    start: k + r.start,
                    end: k + r.end,
                    ..r
                };
                self.stores[s]
                    .locations
                    .insert(moved.id, (node, moved.start));
                tp.ranges.push(moved);
            }
            let pins: Vec<_> = self.stores[s]
                .pins
                .iter()
                .filter(|&(&(n, _, _, _), _)| n == child)
                .map(|(&key, &count)| (key, count))
                .collect();
            for ((_, start, end, id), count) in pins {
                self.stores[s].pins.remove(&(child, start, end, id));
                *self.stores[s]
                    .pins
                    .entry((node, k + start, k + end, id))
                    .or_insert(0) += count;
            }
        }
        for nodes in self.landing_nodes.values_mut() {
            if nodes.contains(&child) {
                nodes.retain(|&id| id != child);
                nodes.push(node);
                nodes.sort_unstable();
                nodes.dedup();
            }
        }
    }

    // ------------------------------------------------------------------
    // Lookups

    /// What worker `w` holds of `hashes`: the matched path, the resident
    /// prefix, a landing range to join, and tier-held blocks beyond.
    pub fn lookup(&self, w: WorkerId, hashes: &[u64]) -> HbmLookup {
        let path = self.resolve(hashes);
        let lk = self.lookup_resolved(w, &path, true);
        HbmLookup {
            path,
            hbm: lk.hbm,
            landing: lk.landing,
            leader: lk.leader,
            tier_blocks: lk.tier_blocks,
            tier_bytes: lk.tier_bytes,
            tier_spans: lk.tier_spans,
        }
    }

    /// Resolve `hashes` once and read every worker's HBM, landing, and
    /// aggregate tier prefix from that path. Router probes do not need an
    /// owned path or per-tier promotion details for each worker.
    pub fn lookup_workers(&self, workers: &[WorkerId], hashes: &[u64]) -> Vec<WorkerLookup> {
        let path = self.resolve(hashes);
        let mut lookups = Vec::with_capacity(workers.len());
        for &w in workers {
            let lk = self.lookup_resolved(w, &path, false);
            lookups.push(WorkerLookup {
                hbm: lk.hbm,
                landing: lk.landing,
                tier: lk.tier,
            });
        }
        lookups
    }

    fn lookup_resolved(&self, w: WorkerId, path: &Path, detailed: bool) -> LookupParts {
        let tiers = &self.w(w).tiers;
        let mut lk = LookupParts::default();
        if detailed {
            lk.tier_blocks.resize(tiers.len(), 0);
            lk.tier_bytes.resize(tiers.len(), 0);
        }
        // Resident prefix, then landing.
        let mut i = 0usize;
        while i < path.segs.len() {
            let seg = path.segs[i];
            let node = &self.nodes[seg.node as usize];
            let h = node.hbm.get(&w);
            let resident = h.map_or(0, |h| h.resident_end(0, seg.len));
            lk.hbm += resident;
            if resident < seg.len {
                if let Some(h) = h {
                    if let Some(l) = h.landing_at(resident) {
                        let take = l.end.min(seg.len) - resident;
                        lk.landing += take;
                        if detailed {
                            lk.leader = Some(l.leader.clone());
                        }
                        // A landing range may continue in the next segment
                        // only if it reaches this node's end.
                        if l.end >= seg.len && take + resident == seg.len {
                            i += 1;
                            // Continue landing through following segments
                            // owned by the same leader.
                            while i < path.segs.len() {
                                let s2 = path.segs[i];
                                let n2 = &self.nodes[s2.node as usize];
                                let Some(h2) = n2.hbm.get(&w) else { break };
                                let Some(l2) = h2.landing_at(0) else { break };
                                if l2.leader != l.leader {
                                    break;
                                }
                                let take2 = l2.end.min(s2.len);
                                lk.landing += take2;
                                if take2 < s2.len {
                                    break;
                                }
                                i += 1;
                            }
                            break;
                        }
                    }
                }
                break;
            }
            i += 1;
        }
        // Tier-held blocks beyond HBM + landing, walking positions.
        if tiers.is_empty() {
            return lk;
        }
        let mut pos_total = lk.hbm + lk.landing;
        // Locate the segment/offset of pos_total.
        let mut acc = 0u32;
        let mut si = 0usize;
        while si < path.segs.len() && acc + path.segs[si].len <= pos_total {
            acc += path.segs[si].len;
            si += 1;
        }
        'outer: while si < path.segs.len() {
            let seg = path.segs[si];
            let node = &self.nodes[seg.node as usize];
            let mut off = pos_total - acc;
            while off < seg.len {
                // Nearest tier holding `off`.
                let mut found: Option<(usize, u32, TierSource)> = None;
                for (ti, tier) in tiers.iter().enumerate() {
                    match tier {
                        RadixTier::Store(s) => {
                            if let Some(ts) = node.tiers.get(s) {
                                // Ranges are sorted and disjoint: the
                                // candidate is the last one starting at or
                                // before `off`.
                                let i = ts.ranges.partition_point(|r| r.start <= off);
                                if i > 0 {
                                    let r = &ts.ranges[i - 1];
                                    if off < r.end {
                                        found =
                                            Some((ti, r.end.min(seg.len), TierSource::Store(*s)));
                                    }
                                }
                            }
                        }
                        RadixTier::PeerHbm(peers) => {
                            for &peer in peers {
                                let resident = node
                                    .hbm
                                    .get(&peer)
                                    .map_or(off, |h| h.resident_end(off, seg.len));
                                if off < resident {
                                    found = Some((ti, resident, TierSource::PeerHbm(peer)));
                                    break;
                                }
                            }
                        }
                    }
                    if found.is_some() {
                        break;
                    }
                }
                let Some((ti, end, source)) = found else {
                    break 'outer;
                };
                let span = Span {
                    node: seg.node,
                    start: off,
                    end,
                };
                lk.tier += span.len();
                if detailed {
                    lk.tier_blocks[ti] += span.len();
                    lk.tier_bytes[ti] += self.span_bytes(span);
                    lk.tier_spans.push(TierSpan {
                        tier: ti,
                        span,
                        source,
                    });
                }
                off = end;
                pos_total = acc + off;
            }
            acc += seg.len;
            si += 1;
        }
        lk
    }

    /// Blocks of `hashes` resident in worker `w`'s HBM (prefix).
    pub fn resident_prefix(&self, w: WorkerId, hashes: &[u64]) -> u32 {
        let path = self.resolve(hashes);
        self.resident_prefix_resolved(w, &path)
    }

    /// Resolve once and read the HBM-resident prefix for several workers.
    pub fn resident_prefix_workers(&self, workers: &[WorkerId], hashes: &[u64]) -> Vec<u32> {
        let path = self.resolve(hashes);
        workers
            .iter()
            .map(|&w| self.resident_prefix_resolved(w, &path))
            .collect()
    }

    fn resident_prefix_resolved(&self, w: WorkerId, path: &Path) -> u32 {
        let mut n = 0;
        for seg in &path.segs {
            let r = self.nodes[seg.node as usize]
                .hbm
                .get(&w)
                .map_or(0, |h| h.resident_end(0, seg.len));
            n += r;
            if r < seg.len {
                break;
            }
        }
        n
    }

    /// How much of `span` is still present at `source`, starting at the
    /// span's first block. Used when an unpinned promotion drains: only
    /// this surviving prefix may become resident at the destination.
    pub fn source_prefix(&self, source: TierSource, span: Span) -> u32 {
        match source {
            TierSource::PeerHbm(w) => self.nodes[span.node as usize]
                .hbm
                .get(&w)
                .map_or(0, |h| h.resident_end(span.start, span.end) - span.start),
            TierSource::Store(s) => {
                let Some(ts) = self.nodes[span.node as usize].tiers.get(&s) else {
                    return 0;
                };
                let mut pos = span.start;
                for r in &ts.ranges {
                    if r.end <= pos {
                        continue;
                    }
                    if r.start > pos || pos >= span.end {
                        break;
                    }
                    pos = pos.max(r.end.min(span.end));
                }
                pos.saturating_sub(span.start)
            }
        }
    }

    pub(crate) fn pin_store_span(&mut self, store: StoreId, span: Span) {
        let store = &mut self.stores[store];
        *store
            .pins
            .entry((span.node, span.start, span.end, 0))
            .or_insert(0) += 1;
        store.pinned_blocks += span.len();
    }

    /// A transfer owns these pins even if another request consumes
    /// its landing tags. Radix splits and merges preserve the pin ID.
    pub(crate) fn pin_store_promotion(&mut self, store: StoreId, spans: &[Span]) -> u64 {
        let store = &mut self.stores[store];
        let id = store.next_pin;
        store.next_pin += 1;
        for span in spans {
            *store
                .pins
                .entry((span.node, span.start, span.end, id))
                .or_insert(0) += 1;
            store.pinned_blocks += span.len();
        }
        id
    }

    pub(crate) fn unpin_store_promotion(&mut self, store: StoreId, id: u64) {
        let store = &mut self.stores[store];
        store.pins.retain(|&(_, start, end, pin), &mut count| {
            if pin == id {
                store.pinned_blocks -= (end - start) * count;
            }
            pin != id
        });
    }

    /// Whether an in-flight reader currently protects any of `span` in a
    /// concrete store.
    pub fn store_span_pinned(&self, s: StoreId, span: Span) -> bool {
        self.store_range_pinned(s, span.node, span.start, span.end)
    }

    pub(crate) fn unpin_store_span(&mut self, store: StoreId, span: Span) {
        let store = &mut self.stores[store];
        let key = (span.node, span.start, span.end, 0);
        if let Some(count) = store.pins.get_mut(&key) {
            *count -= 1;
            if *count == 0 {
                store.pins.remove(&key);
            }
            store.pinned_blocks -= span.len();
        }
    }

    pub fn trim_store_after_unpin(&mut self, store: StoreId) -> Vec<TierEvicted> {
        self.store_trim_capacity(store)
    }

    pub(crate) fn first_copy(&self, w: WorkerId, hash: u64) -> Option<u64> {
        self.w(w).cached.get(&hash).map(|block| block.copies[0].id)
    }

    pub(crate) fn has_copy(&self, w: WorkerId, hash: u64, id: u64) -> bool {
        self.w(w)
            .cached
            .get(&hash)
            .is_some_and(|block| block.copies.iter().any(|copy| copy.id == id))
    }

    pub(crate) fn pin_peer_source(
        &mut self,
        w: WorkerId,
        span: Span,
        copies: &mut Vec<(u64, u64)>,
    ) {
        for pos in span.start..span.end {
            let hash = self.nodes[span.node as usize].hashes[pos as usize];
            copies.push((hash, self.hold_first_copy(w, hash)));
        }
        self.wm(w).fetch_pins += span.len();
    }

    pub(crate) fn unpin_peer_source(&mut self, w: WorkerId, copies: &[(u64, u64)]) {
        if self.w(w).total == 0 {
            return;
        }
        for &(hash, id) in copies.iter().rev() {
            self.release_copy(w, hash, id);
        }
        self.wm(w).fetch_pins -= copies.len() as u32;
    }

    /// Record an allocation attempt that could have recycled blocks but is
    /// waiting for an in-flight peer-HBM reader to release them.
    pub fn note_pin_stall(&mut self, w: WorkerId, needed: u32) {
        if self.free_blocks(w) >= needed {
            return;
        }
        if self.w(w).fetch_pins > 0 {
            self.pin_stalls += 1;
        }
    }

    // ------------------------------------------------------------------
    // Acquire / release

    /// What taking `[held, upto)` of `path` on worker `w` would cost:
    /// `(fresh blocks, hits on free-but-cached blocks)` — the blocks the
    /// free set must supply. The dry run of [`Self::acquire`]'s first pass.
    pub fn acquire_cost(&self, w: WorkerId, path: &Path, held: u32, upto: u32) -> (u32, u32) {
        let (fresh, hits_on_free, _) = self.acquire_cost_owned(w, path, held, upto, u32::MAX);
        (fresh, hits_on_free)
    }

    /// Count fresh blocks, free hits and independent copies.
    pub fn acquire_cost_owned(
        &self,
        w: WorkerId,
        path: &Path,
        held: u32,
        upto: u32,
        own_from: u32,
    ) -> (u32, u32, u32) {
        let mut fresh = 0;
        let mut hits_on_free = 0;
        let mut extras = 0;
        let mut acc = 0;
        let m = self.w(w);
        for seg in &path.segs {
            let node = &self.nodes[seg.node as usize];
            for pos in held.saturating_sub(acc)..upto.saturating_sub(acc).min(seg.len) {
                let hash = node.hashes[pos as usize];
                if let Some(block) = m.cached.get(&hash) {
                    if acc + pos >= own_from {
                        extras += 1;
                    } else {
                        hits_on_free += u32::from(block.copies[0].refs == 0);
                    }
                } else if acc + pos >= own_from || !m.landing_copies.contains_key(&hash) {
                    fresh += 1;
                }
            }
            acc += seg.len;
        }
        (fresh, hits_on_free, extras)
    }

    /// Take blocks `[held, upto)` of `path` for a request on worker `w`
    /// (which already holds `[0, held)`), pinning hits and allocating fresh
    /// or landing blocks. `publish`: fresh blocks are content this request
    /// produces (resident at once); else they are reserved for `leader`'s
    /// promotion. `anon`: unhashed blocks beyond the path to allocate too.
    /// `None` if the worker cannot free enough.
    #[allow(clippy::too_many_arguments)]
    pub fn acquire(
        &mut self,
        w: WorkerId,
        path: &Path,
        held: u32,
        upto: u32,
        anon: u32,
        publish: bool,
        leader: Option<&str>,
        now_seq: bool,
    ) -> Option<Acquired> {
        self.acquire_owned(w, path, held, upto, anon, publish, leader, now_seq, u32::MAX)
    }

    /// SPOTLAB: PP package 4 (review r3). Hold the first `upto` blocks of
    /// `path` on `w` by reference, every one already resident there: no
    /// fresh or auxiliary block is taken and no hit is recorded (a hold for
    /// an inbound hand-off is not a lookup). Returns the held copies, or
    /// `None` (nothing held) unless every block is resident and the free
    /// list covers those it holds from it.
    pub fn hold_resident(&mut self, w: WorkerId, path: &Path, upto: u32) -> Option<Vec<u64>> {
        let upto = upto.min(path.blocks);
        let mut acc = 0;
        for seg in &path.segs {
            let b = upto.saturating_sub(acc).min(seg.len);
            for pos in 0..b {
                let hash = self.nodes[seg.node as usize].hashes[pos as usize];
                if !self.w(w).cached.contains_key(&hash) {
                    return None;
                }
            }
            acc += seg.len;
        }
        let (_, hits_on_free, _) = self.acquire_cost_owned(w, path, 0, upto, u32::MAX);
        if self.free_blocks(w) < hits_on_free {
            return None;
        }
        let mut copies = Vec::with_capacity(upto as usize);
        let mut acc = 0;
        for seg in &path.segs {
            let b = upto.saturating_sub(acc).min(seg.len);
            for pos in 0..b {
                let hash = self.nodes[seg.node as usize].hashes[pos as usize];
                copies.push(self.hold_first_copy(w, hash));
            }
            if b > 0 {
                let h = self.nodes[seg.node as usize].hbm.entry(w).or_default();
                *h.refs.entry(b).or_insert(0) += 1;
            }
            acc += seg.len;
        }
        Some(copies)
    }

    /// Positions at or beyond `own_from` need independent copies even
    /// when their hashes are already cached.
    #[allow(clippy::too_many_arguments)]
    pub fn acquire_owned(
        &mut self,
        w: WorkerId,
        path: &Path,
        held: u32,
        upto: u32,
        anon: u32,
        publish: bool,
        leader: Option<&str>,
        _now_seq: bool,
        own_from: u32,
    ) -> Option<Acquired> {
        let upto = upto.min(path.blocks);
        let (missing, hits_on_free, duplicates) =
            self.acquire_cost_owned(w, path, held, upto, own_from);
        let fresh = anon + missing + duplicates;
        if self.free_blocks(w) < fresh + hits_on_free {
            self.note_pin_stall(w, fresh + hits_on_free);
            return None;
        }
        let mut out = Acquired {
            fresh_blocks: fresh,
            hits_on_free,
            ..Default::default()
        };
        let mut pending = Vec::new();
        let mut hit_spans = Vec::new();
        let mut acc = 0;
        for seg in &path.segs {
            let a = held.saturating_sub(acc).min(seg.len);
            let b = upto.saturating_sub(acc).min(seg.len);
            let hashes = &self.nodes[seg.node as usize].hashes;
            let m = self.workers[w].as_mut().expect("registered worker");
            for pos in a..b {
                let hash = hashes[pos as usize];
                let shared = acc + pos < own_from;
                if let Some(block) = m.cached.get_mut(&hash).filter(|_| shared) {
                    out.copies.push(Self::hold_block(&mut m.order, block, hash));
                    Self::extend_span(&mut hit_spans, seg.node, pos);
                } else if let Some(copy) = m.landing_copies.get_mut(&hash).filter(|_| shared) {
                    copy.refs += 1;
                    out.copies.push(copy.id);
                } else {
                    pending.push((out.copies.len(), seg.node, pos));
                    out.copies.push(0);
                }
            }
            if a < b {
                let h = self.nodes[seg.node as usize].hbm.entry(w).or_default();
                if a > 0 {
                    h.remove_ref(a);
                }
                *h.refs.entry(b).or_insert(0) += 1;
            }
            acc += seg.len;
        }

        for span in hit_spans {
            let h = self.nodes[span.node as usize].hbm.get_mut(&w).unwrap();
            Self::record_hits(h, span.node, span.start, span.end, &mut out.hits);
        }
        // Protect all hits before taking free slots. Publish the new copies
        // after eviction, even if a recycled slot held the same hash.
        out.evicted = self.take_free(w, fresh);
        let mut spans = Vec::new();
        for (index, node, pos) in pending {
            let copy = self.new_copy(w);
            out.copies[index] = copy.id;
            if publish {
                if self.publish_copy(w, node, pos, copy) {
                    Self::extend_span(&mut out.produced, node, pos);
                }
            } else {
                let hash = self.nodes[node as usize].hashes[pos as usize];
                self.wm(w).landing_copies.insert(hash, copy);
                Self::extend_span(&mut spans, node, pos);
            }
        }
        if !publish {
            let leader = leader.unwrap_or("");
            for span in spans {
                self.nodes[span.node as usize]
                    .hbm
                    .get_mut(&w)
                    .unwrap()
                    .landing
                    .push(Landing {
                        start: span.start,
                        end: span.end,
                        leader: leader.to_string(),
                    });
                let nodes = self
                    .landing_nodes
                    .entry((w, leader.to_string()))
                    .or_default();
                if !nodes.contains(&span.node) {
                    nodes.push(span.node);
                }
            }
        }
        Some(out)
    }

    fn extend_span(spans: &mut Vec<Span>, node: NodeId, pos: u32) {
        if let Some(span) = spans.last_mut().filter(|s| s.node == node && s.end == pos) {
            span.end += 1;
        } else {
            spans.push(Span {
                node,
                start: pos,
                end: pos + 1,
            });
        }
    }

    fn record_hits(h: &mut HbmState, node: NodeId, a: u32, b: u32, out: &mut Vec<(Span, u32)>) {
        let old = std::mem::take(&mut h.hits);
        let mut start = 0;
        for (end, count) in old.into_iter().chain(std::iter::once((b, 0))) {
            if end <= start {
                continue;
            }
            if start < b && end > a {
                if start < a {
                    h.hits.push((a, count));
                }
                let stop = end.min(b);
                h.hits.push((stop, count + 1));
                out.push((
                    Span {
                        node,
                        start: start.max(a),
                        end: stop,
                    },
                    count + 1,
                ));
                if end > b {
                    h.hits.push((end, count));
                }
            } else {
                h.hits.push((end, count));
            }
            start = end;
        }
        h.hits.dedup_by(|later, earlier| {
            if later.1 == earlier.1 {
                earlier.0 = later.0;
                true
            } else {
                false
            }
        });
    }

    /// Blank slots precede cached copies. Outlook and backed-first keep
    /// their custom priorities over the same physical copies.
    fn take_free(&mut self, w: WorkerId, n: u32) -> Vec<HbmEvicted> {
        let mut out: Vec<HbmEvicted> = Vec::new();
        let blank = self.w(w).unused.min(n);
        self.wm(w).unused -= blank;
        let mut need = n - blank;
        while need > 0 {
            let m = self.w(w);
            let first = m.order.first();
            let content = if m.backed_first {
                m.order
                    .iter()
                    .take(16)
                    .find(|&(_, _, hash, _)| {
                        let block = &m.cached[&hash];
                        m.tiers.iter().any(|tier| match tier {
                            RadixTier::Store(store) => self.nodes[block.node as usize]
                                .tiers
                                .get(store)
                                .is_some_and(|ts| {
                                    ts.ranges
                                        .iter()
                                        .any(|r| r.start <= block.pos && block.pos < r.end)
                                }),
                            RadixTier::PeerHbm(_) => false,
                        })
                    })
                    .or(first)
            } else {
                first
            };
            if let Some(&(key, seq, hash)) = m.state_order.first() {
                if content.is_none_or(|e| (key, seq) < (e.0, e.1)) {
                    let m = self.wm(w);
                    m.state_order.remove(&(key, seq, hash));
                    let entry = m.states.remove(&hash).expect("ordered checkpoint");
                    m.state_blocks -= entry.weight;
                    let take = entry.weight.min(need);
                    m.unused += entry.weight - take;
                    need -= take;
                    continue;
                }
            }
            let entry = content.expect("checked available capacity");
            let (_, _, hash, id) = entry;
            let m = self.wm(w);
            if Some(entry) == first {
                m.order.pop_first();
            } else {
                m.order.remove(&entry);
            }
            m.source_version = m.source_version.wrapping_add(1);
            let Entry::Occupied(mut block) = m.cached.entry(hash) else {
                unreachable!("ordered copy of a cached block");
            };
            block.get_mut().copies.retain(|copy| copy.id != id);
            need -= 1;
            if !block.get().copies.is_empty() {
                continue;
            }
            let CachedBlock { node, pos, .. } = block.remove();
            let n = &mut self.nodes[node as usize];
            let h = n.hbm.get_mut(&w).unwrap();
            h.resident.remove(pos);
            if h.is_empty() {
                n.hbm.remove(&w);
            }
            let next_arrival = n.outlook_key_at(pos).1;
            if let Some(last) = out.last_mut().filter(|e| {
                e.span.node == node && e.span.start == pos + 1 && e.next_arrival == next_arrival
            }) {
                last.span.start = pos;
            } else {
                out.push(HbmEvicted {
                    span: Span {
                        node,
                        start: pos,
                        end: pos + 1,
                    },
                    next_arrival,
                });
            }
        }
        out
    }

    pub fn release_anonymous(&mut self, w: WorkerId, count: u32) {
        self.wm(w).unused += count;
    }

    #[cfg(test)]
    fn release(&mut self, w: WorkerId, path: &Path, held: u32, anon: u32) {
        let copies: Vec<_> = path
            .segs
            .iter()
            .flat_map(|seg| self.nodes[seg.node as usize].hashes[..seg.len as usize].iter())
            .take(held as usize)
            .map(|&hash| self.first_copy(w, hash).unwrap())
            .collect();
        self.release_owned(w, path, anon, &copies);
    }

    pub fn release_owned(&mut self, w: WorkerId, path: &Path, anon: u32, copies: &[u64]) {
        self.release_anonymous(w, anon);
        self.release_suffix(w, path, copies, 0);
    }

    /// Release in reverse request order. A failed landing may already have
    /// discarded the reservation, including references from other waiters.
    fn release_suffix(&mut self, w: WorkerId, path: &Path, copies: &[u64], keep: u32) {
        let mut acc = path.blocks;
        for seg in path.segs.iter().rev() {
            acc -= seg.len;
            let end = (copies.len() as u32).saturating_sub(acc).min(seg.len);
            let start = keep.saturating_sub(acc);
            if start >= end {
                continue;
            }
            for pos in (start..end).rev() {
                let hash = self.nodes[seg.node as usize].hashes[pos as usize];
                let id = copies[(acc + pos) as usize];
                if !self.release_held(w, hash, id) {
                    if let Some(copy) = self
                    .wm(w)
                    .landing_copies
                    .get_mut(&hash)
                    .filter(|copy| copy.id == id)
                    {
                        copy.refs = copy.refs.checked_sub(1).expect("releasing a held landing");
                    }
                }
            }
            let h = self.nodes[seg.node as usize].hbm.entry(w).or_default();
            h.remove_ref(end);
            if start > 0 {
                *h.refs.entry(start).or_insert(0) += 1;
            }
        }
    }

    /// Remove the landing tags for the selected physical copies and return
    /// their slots. A request can hold a resident copy beside a landing for
    /// the same hash, or share a landing started by an earlier transfer.
    fn take_landings(
        &mut self,
        w: WorkerId,
        path: &Path,
        copies: &[u64],
        from: u32,
        upto: u32,
        leader: Option<&str>,
    ) -> Vec<(NodeId, u32, BlockCopy)> {
        let mut removed = Vec::new();
        let mut offset = 0;
        for seg in &path.segs {
            if offset >= upto {
                break;
            }
            let start = from.saturating_sub(offset);
            let end = (upto - offset).min(seg.len);
            let node = &mut self.nodes[seg.node as usize];
            let worker = self.workers[w].as_mut().unwrap();
            if let Some(h) = node.hbm.get_mut(&w).filter(|h| !h.landing.is_empty()) {
                let mut remaining = Vec::new();
                for mut landing in h.landing.drain(..) {
                    let mut keep = landing.start;
                    if leader.is_none_or(|leader| leader == landing.leader) {
                        for pos in landing.start.max(start)..landing.end.min(end) {
                            let hash = node.hashes[pos as usize];
                            if worker.landing_copies[&hash].id == copies[(offset + pos) as usize] {
                                if keep < pos {
                                    remaining.push(Landing {
                                        start: keep,
                                        end: pos,
                                        leader: landing.leader.clone(),
                                    });
                                }
                                removed.push((
                                    seg.node,
                                    pos,
                                    worker.landing_copies.remove(&hash).unwrap(),
                                ));
                                keep = pos + 1;
                            }
                        }
                    }
                    if keep < landing.end {
                        landing.start = keep;
                        remaining.push(landing);
                    }
                }
                h.landing = remaining;
            }
            offset += seg.len;
        }
        removed
    }

    fn landed(&mut self, w: WorkerId, path: &Path, copies: &[u64], upto: u32) -> Vec<Span> {
        let mut made_resident = Vec::new();
        for (node, pos, mut copy) in self.take_landings(w, path, copies, 0, upto, None) {
            let id = copy.id;
            let unheld = copy.refs == 0;
            copy.refs = copy.refs.max(1);
            if self.publish_copy(w, node, pos, copy) {
                Self::extend_span(&mut made_resident, node, pos);
            }
            if unheld {
                let hash = self.nodes[node as usize].hashes[pos as usize];
                self.release_copy(w, hash, id);
            }
        }
        made_resident
    }

    /// Complete a promotion whose reservation covered `copies` but
    /// whose source only survived through `upto`. The surviving prefix is
    /// landed; the suffix reservation and this request's references to it
    /// are released as blank capacity rather than publishing stale KV.
    /// Returns the regions that became resident and the usable prefix length.
    pub fn landed_partial(
        &mut self,
        w: WorkerId,
        path: &Path,
        leader: &str,
        copies: &[u64],
        upto: u32,
    ) -> (Vec<Span>, u32) {
        let reserved = copies.len() as u32;
        let upto = path
            .segs
            .iter()
            .flat_map(|seg| self.nodes[seg.node as usize].hashes[..seg.len as usize].iter())
            .zip(copies)
            .take(upto as usize)
            .take_while(|&(&hash, &id)| {
                self.has_copy(w, hash, id)
                    || self
                        .w(w)
                        .landing_copies
                        .get(&hash)
                        .is_some_and(|copy| copy.id == id)
            })
            .count() as u32;
        let made_resident = self.landed(w, path, copies, upto);
        if upto < reserved {
            self.release_suffix(w, path, copies, upto);
            let returned = self.take_landings(w, path, copies, upto, reserved, Some(leader));
            self.release_anonymous(w, returned.len() as u32);
        }
        self.landing_nodes.remove(&(w, leader.to_string()));
        (made_resident, upto)
    }

    /// Whether worker `w` has a landing range for `leader` on `path`.
    pub fn has_landing(&self, w: WorkerId, path: &Path, leader: &str) -> bool {
        path.segs.iter().any(|seg| {
            self.nodes[seg.node as usize]
                .hbm
                .get(&w)
                .is_some_and(|h| h.landing.iter().any(|l| l.leader == leader))
        })
    }

    // ------------------------------------------------------------------
    // Outlook

    /// Announce that positions `[0, shared)` of `path` re-enter at
    /// `next_arrival` (`None`: the trajectory is over — clear marks). Free
    /// copies and store ranges of those nodes are re-keyed.
    pub fn set_outlook(&mut self, path: &Path, next_arrival: Option<f64>, shared: u32) {
        let mut acc = 0u32;
        for seg in &path.segs {
            let node_id = seg.node;
            let upto = shared.saturating_sub(acc).min(seg.len);
            let mark = next_arrival.filter(|_| upto > 0).map(|t| (t, upto));
            // Only positions this path covers are re-marked; a node's
            // outlook covers its prefix, so a shorter mark shrinks it.
            let node = &mut self.nodes[node_id as usize];
            // A `None` mark clears the node's outlook outright: the
            // trajectory is over (or the step announces nothing).
            node.outlook = mark;
            // Re-key HBM copies on every outlook-ordered worker.
            let workers: Vec<WorkerId> = self.nodes[node_id as usize].hbm.keys().copied().collect();
            for w in workers {
                if !matches!(self.w(w).policy, HbmEviction::Outlook {}) {
                    continue;
                }
                let node = &self.nodes[node_id as usize];
                let entries: Vec<_> = node.hbm[&w]
                    .resident
                    .iter()
                    .map(|pos| (node.hashes[pos as usize], node.outlook_key_at(pos).0))
                    .collect();
                let m = self.wm(w);
                for (hash, key) in entries {
                    for copy in &mut m.cached.get_mut(&hash).unwrap().copies {
                        if let Some((old, seq)) = copy.free {
                            m.order.remove(&(old, seq, hash, copy.id));
                            m.order.insert((key, seq, hash, copy.id));
                            copy.free = Some((key, seq));
                        }
                    }
                }
            }
            // Re-key store ranges.
            let stores: Vec<StoreId> = self.nodes[node_id as usize].tiers.keys().copied().collect();
            for s in stores {
                if !matches!(self.stores[s].eviction, EvictionPolicy::Outlook {}) {
                    continue;
                }
                let boundary = self.nodes[node_id as usize].outlook_boundary();
                let split_id = boundary
                    .filter(|&u| {
                        self.nodes[node_id as usize].tiers[&s]
                            .ranges
                            .iter()
                            .any(|r| r.start < u && u < r.end)
                    })
                    .map(|_| self.new_tier_range_id());
                let node = &mut self.nodes[node_id as usize];
                let (klo, khi) = (node.outlook_key_at(0).0, node.outlook_key_at(u32::MAX).0);
                let ts = node.tiers.get_mut(&s).unwrap();
                let mut ranges = Vec::with_capacity(ts.ranges.len() + 1);
                let mut removed = Vec::new();
                let mut added = Vec::new();
                let mut locations = Vec::new();
                for r in ts.ranges.drain(..) {
                    let old = (r.key, r.seq, r.id);
                    match boundary {
                        Some(u) if r.start < u && u < r.end => {
                            let a = TierRange {
                                end: u,
                                key: klo,
                                arriving: r.arriving.clone(),
                                ..r
                            };
                            let b = TierRange {
                                id: split_id.expect("one range straddles an outlook boundary"),
                                start: u,
                                key: khi,
                                ..r
                            };
                            let a_entry = (a.key, a.seq, a.id);
                            if old != a_entry {
                                removed.push(old);
                                added.push(a_entry);
                            }
                            added.push((b.key, b.seq, b.id));
                            locations.push((b.id, (node_id, b.start)));
                            ranges.push(a);
                            ranges.push(b);
                        }
                        Some(u) if r.end <= u => {
                            let a = TierRange { key: klo, ..r };
                            let new = (a.key, a.seq, a.id);
                            if old != new {
                                removed.push(old);
                                added.push(new);
                            }
                            ranges.push(a);
                        }
                        _ => {
                            let a = TierRange { key: khi, ..r };
                            let new = (a.key, a.seq, a.id);
                            if old != new {
                                removed.push(old);
                                added.push(new);
                            }
                            ranges.push(a);
                        }
                    }
                }
                ts.ranges = ranges;
                for e in removed {
                    self.stores[s].order.remove(&e);
                }
                for e in added {
                    self.stores[s].order.insert(e);
                }
                for (id, location) in locations {
                    self.stores[s].locations.insert(id, location);
                }
            }
            acc += seg.len;
        }
    }

    /// The announced re-entry at the first block of `hashes`, if any.
    pub fn outlook_of(&self, hashes: &[u64]) -> Option<f64> {
        let path = self.resolve(hashes);
        let seg = path.segs.first()?;
        let node = &self.nodes[seg.node as usize];
        node.outlook_key_at(0).1
    }

    // ------------------------------------------------------------------
    // Stores

    fn new_tier_range_id(&mut self) -> TierRangeId {
        let id = self.next_tier_range_id;
        self.next_tier_range_id = self
            .next_tier_range_id
            .checked_add(1)
            .expect("tier range id overflow");
        id
    }

    fn store_key(&self, s: StoreId, node: NodeId, p: u32) -> u64 {
        match self.stores[s].eviction {
            EvictionPolicy::Outlook {} => self.nodes[node as usize].outlook_key_at(p).0,
            _ => 0,
        }
    }

    /// Whether store `s` holds any of `span`'s positions.
    pub fn store_holds(&self, s: StoreId, span: Span) -> bool {
        self.nodes[span.node as usize]
            .tiers
            .get(&s)
            .is_some_and(|ts| {
                ts.ranges
                    .iter()
                    .any(|r| r.start < span.end && span.start < r.end)
            })
    }

    /// Sub-ranges of `span` that store `s` does not hold.
    pub fn store_missing(&self, s: StoreId, span: Span) -> Vec<Span> {
        let mut out = Vec::new();
        let mut p = span.start;
        let Some(ts) = self.nodes[span.node as usize].tiers.get(&s) else {
            return vec![span];
        };
        for r in &ts.ranges {
            if r.end <= p {
                continue;
            }
            if r.start >= span.end {
                break;
            }
            if r.start > p {
                out.push(Span {
                    node: span.node,
                    start: p,
                    end: r.start.min(span.end),
                });
            }
            p = p.max(r.end);
        }
        if p < span.end {
            out.push(Span {
                node: span.node,
                start: p,
                end: span.end,
            });
        }
        out
    }

    /// Put `span` into store `s` (`arriving`: the write's transfer id, or
    /// resident at once). Positions the store already holds are skipped.
    /// Evicts by the store's policy to stay within capacity; returns the
    /// evicted regions.
    pub fn store_insert(
        &mut self,
        s: StoreId,
        span: Span,
        arriving: Option<String>,
        now: f64,
    ) -> Vec<TierEvicted> {
        let mut evicted = Vec::new();
        if self.stores[s].capacity == 0 {
            evicted.push(TierEvicted {
                span,
                write_id: arriving,
                dead_bytes: 0,
                bytes: self.span_bytes(span),
                next_arrival: None,
            });
            return evicted;
        }
        let missing = self.store_missing(s, span);
        for m in missing {
            // Split at the outlook boundary so a range has one key.
            let boundary = self.nodes[m.node as usize].outlook_boundary();
            let pieces: Vec<Span> = match boundary {
                Some(u) if m.start < u && u < m.end => {
                    vec![Span { end: u, ..m }, Span { start: u, ..m }]
                }
                _ => vec![m],
            };
            for piece in pieces {
                let seq = {
                    let sm = &mut self.stores[s];
                    sm.seq += 1;
                    sm.seq
                };
                let id = self.new_tier_range_id();
                let key = self.store_key(s, piece.node, piece.start);
                let ts = self.nodes[piece.node as usize].tiers.entry(s).or_default();
                let r = TierRange {
                    id,
                    start: piece.start,
                    end: piece.end,
                    seq,
                    key,
                    touched: now,
                    arriving: arriving.clone(),
                };
                let at = ts.ranges.partition_point(|x| x.start < r.start);
                ts.ranges.insert(at, r);
                self.stores[s].order.insert((key, seq, id));
                self.stores[s]
                    .locations
                    .insert(id, (piece.node, piece.start));
                self.stores[s].held += piece.len();
            }
        }
        evicted.extend(self.store_trim_capacity(s));
        evicted
    }

    fn store_range_pinned(&self, s: StoreId, node: NodeId, start: u32, end: u32) -> bool {
        self.stores[s]
            .pins
            .range((node, 0, 0, 0)..(node, end, 0, 0))
            .any(|(&(_, _, b, _), &count)| count > 0 && start < b)
    }

    /// Evict until `s` meets its capacity, skipping every range protected by
    /// an in-flight reader. If all candidates are pinned, the over-capacity
    /// state is retained and completed when the last relevant pin releases.
    fn store_trim_capacity(&mut self, s: StoreId) -> Vec<TierEvicted> {
        let mut evicted = Vec::new();
        while self.stores[s].held > self.stores[s].capacity {
            let chosen = if self.stores[s].pins.is_empty() {
                self.stores[s].order.iter().next().copied()
            } else {
                self.stores[s].order.iter().copied().find(|e| {
                    let Some(&(node, start)) = self.stores[s].locations.get(&e.2) else {
                        return true;
                    };
                    let end = self.nodes[node as usize]
                        .tiers
                        .get(&s)
                        .and_then(|ts| ts.ranges.iter().find(|r| r.id == e.2))
                        .map_or(start, |r| r.end);
                    !self.store_range_pinned(s, node, start, end)
                })
            };
            let Some(e) = chosen else {
                self.pin_stalls += 1;
                break;
            };
            let excess = self.stores[s].held - self.stores[s].capacity;
            if let Some(ev) = self.store_evict_entry(s, e, excess) {
                evicted.push(ev);
            }
        }
        evicted
    }

    /// Evict up to `max` blocks from the tail of the range at order entry
    /// `e` in store `s`.
    fn store_evict_entry(
        &mut self,
        s: StoreId,
        e: (u64, u64, TierRangeId),
        max: u32,
    ) -> Option<TierEvicted> {
        let (_, _, id) = e;
        let Some(&(node_id, start)) = self.stores[s].locations.get(&id) else {
            self.stores[s].order.remove(&e);
            return None;
        };
        let Some(idx) = self.nodes[node_id as usize]
            .tiers
            .get(&s)
            .and_then(|ts| ts.ranges.iter().position(|r| r.id == id))
        else {
            self.stores[s].order.remove(&e);
            self.stores[s].locations.remove(&id);
            return None;
        };
        let node = &mut self.nodes[node_id as usize];
        let ts = node.tiers.get_mut(&s).unwrap();
        let r = ts.ranges[idx].clone();
        debug_assert_eq!(r.start, start);
        let take = (r.end - r.start).min(max.max(1));
        let ev_start = r.end - take;
        let write_id = r.arriving.clone();
        if ev_start > r.start {
            ts.ranges[idx].end = ev_start;
        } else {
            ts.ranges.remove(idx);
            self.stores[s].order.remove(&e);
            self.stores[s].locations.remove(&id);
        }
        let read_upto = ts.read_upto;
        let span = Span {
            node: node_id,
            start: ev_start,
            end: r.end,
        };
        let dead_span = Span {
            node: node_id,
            start: ev_start.max(read_upto),
            end: r.end,
        };
        self.stores[s].held -= take;
        self.stores[s].source_version = self.stores[s].source_version.wrapping_add(1);
        let bytes = self.span_bytes(span);
        let dead_bytes = if dead_span.is_empty() {
            0
        } else {
            self.span_bytes(dead_span)
        };
        let next_arrival = self.nodes[node_id as usize].outlook_key_at(ev_start).1;
        let empty = self.nodes[node_id as usize]
            .tiers
            .get(&s)
            .is_some_and(|t| t.ranges.is_empty());
        if empty {
            self.nodes[node_id as usize].tiers.remove(&s);
        }
        Some(TierEvicted {
            span,
            write_id,
            dead_bytes,
            bytes,
            next_arrival,
        })
    }

    /// The write `write_id` landed: its ranges in store `s` are resident.
    pub fn store_landed(&mut self, s: StoreId, spans: &[Span]) {
        for sp in spans {
            if let Some(ts) = self.nodes[sp.node as usize].tiers.get_mut(&s) {
                for r in &mut ts.ranges {
                    if r.start >= sp.start && r.end <= sp.end {
                        r.arriving = None;
                    }
                }
            }
        }
    }

    /// Whether any of `span` in store `s` is still arriving; returns the
    /// write ids.
    pub fn store_arriving(&self, s: StoreId, span: Span) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(ts) = self.nodes[span.node as usize].tiers.get(&s) {
            for r in &ts.ranges {
                if r.start < span.end && span.start < r.end {
                    if let Some(id) = &r.arriving {
                        out.push(id.clone());
                    }
                }
            }
        }
        out
    }

    /// `[0, upto)` of `path` was promoted from store `s`: mark read, and
    /// refresh recency under LRU / TTL (splitting a range at `upto` so the
    /// untouched tail keeps its stamp).
    pub fn store_promoted(&mut self, s: StoreId, spans: &[Span], now: f64) -> u64 {
        self.store_used(s, spans, now, true)
    }

    /// `spans` were used while resident in HBM (a prefix hit there): the
    /// store's copies are re-stamped as recently used under LRU / TTL, with
    /// nothing read from the store (a shared radix tree's host copies age
    /// with the device copies, as HiCache's do).
    pub fn store_touched(&mut self, s: StoreId, spans: &[Span], now: f64) {
        self.store_used(s, spans, now, false);
    }

    fn store_used(&mut self, s: StoreId, spans: &[Span], now: f64, count_read: bool) -> u64 {
        let refresh = !matches!(self.stores[s].eviction, EvictionPolicy::Fifo {});
        let mut read_bytes = 0u64;
        for sp in spans {
            let node_id = sp.node;
            let depth = self.nodes[node_id as usize].depth;
            let Some(ts) = self.nodes[node_id as usize].tiers.get_mut(&s) else {
                continue;
            };
            // Bytes of the held part of `sp`, and whether anything overlaps.
            let mut overlap = false;
            let mut held_ranges: Vec<(u32, u32)> = Vec::new();
            for r in &ts.ranges {
                if r.end <= sp.start || r.start >= sp.end {
                    continue;
                }
                overlap = true;
                held_ranges.push((r.start.max(sp.start), r.end.min(sp.end)));
            }
            if !overlap {
                continue;
            }
            if count_read {
                ts.read_upto = ts.read_upto.max(sp.end);
                for (a, b) in held_ranges {
                    read_bytes += self
                        .bytes_at_boundary(depth + b)
                        .saturating_sub(self.bytes_at_boundary(depth + a));
                }
            }
            if !refresh {
                continue;
            }
            // Common case: one range, wholly inside the span — re-stamp in
            // place.
            let overlapping: Vec<usize> = self.nodes[node_id as usize].tiers[&s]
                .ranges
                .iter()
                .enumerate()
                .filter(|(_, r)| r.start < sp.end && sp.start < r.end)
                .map(|(i, _)| i)
                .collect();
            if overlapping.len() == 1 {
                let i = overlapping[0];
                let r = &self.nodes[node_id as usize].tiers[&s].ranges[i];
                if r.start >= sp.start && r.end <= sp.end {
                    let old = (r.key, r.seq, r.id);
                    self.stores[s].seq += 1;
                    let seq = self.stores[s].seq;
                    let ts = self.nodes[node_id as usize].tiers.get_mut(&s).unwrap();
                    let r = &mut ts.ranges[i];
                    r.seq = seq;
                    r.touched = now;
                    let new = (r.key, r.seq, r.id);
                    self.stores[s].order.remove(&old);
                    self.stores[s].order.insert(new);
                    continue;
                }
            }
            // Splitting retains the leftmost piece's identity. Allocate ids
            // only for the additional pieces before borrowing the ranges.
            let new_id_count: usize = self.nodes[node_id as usize].tiers[&s]
                .ranges
                .iter()
                .filter(|r| r.start < sp.end && sp.start < r.end)
                .map(|r| usize::from(r.start < sp.start) + usize::from(r.end > sp.end))
                .sum();
            let mut new_ids = (0..new_id_count)
                .map(|_| self.new_tier_range_id())
                .collect::<Vec<_>>()
                .into_iter();
            let ts = self.nodes[node_id as usize].tiers.get_mut(&s).unwrap();
            let mut ranges = Vec::with_capacity(ts.ranges.len() + 1);
            let mut removed = Vec::new();
            let mut added = Vec::new();
            let mut location_add = Vec::new();
            let mut location_remove = Vec::new();
            // One stamp per promotion: the touched ranges coalesce.
            self.stores[s].seq += 1;
            let seq = self.stores[s].seq;
            for r in ts.ranges.drain(..) {
                if r.end <= sp.start || r.start >= sp.end {
                    ranges.push(r);
                    continue;
                }
                let old = (r.key, r.seq, r.id);
                if r.start < sp.start {
                    let head = TierRange {
                        end: sp.start,
                        arriving: r.arriving.clone(),
                        ..r
                    };
                    ranges.push(head);
                    let mid = TierRange {
                        id: new_ids.next().unwrap(),
                        start: sp.start,
                        end: r.end.min(sp.end),
                        seq,
                        touched: now,
                        arriving: r.arriving.clone(),
                        ..r
                    };
                    added.push((mid.key, mid.seq, mid.id));
                    location_add.push((mid.id, (node_id, mid.start)));
                    ranges.push(mid);
                    if r.end > sp.end {
                        let tail = TierRange {
                            id: new_ids.next().unwrap(),
                            start: sp.end,
                            ..r
                        };
                        added.push((tail.key, tail.seq, tail.id));
                        location_add.push((tail.id, (node_id, tail.start)));
                        ranges.push(tail);
                    }
                } else {
                    let mid = TierRange {
                        end: r.end.min(sp.end),
                        seq,
                        touched: now,
                        arriving: r.arriving.clone(),
                        ..r
                    };
                    removed.push(old);
                    added.push((mid.key, mid.seq, mid.id));
                    ranges.push(mid);
                    if r.end > sp.end {
                        let tail = TierRange {
                            id: new_ids.next().unwrap(),
                            start: sp.end,
                            ..r
                        };
                        added.push((tail.key, tail.seq, tail.id));
                        location_add.push((tail.id, (node_id, tail.start)));
                        ranges.push(tail);
                    }
                }
            }
            debug_assert!(new_ids.next().is_none());
            ranges.sort_by_key(|r| r.start);
            // Merge adjacent ranges with identical stamps.
            let mut merged: Vec<TierRange> = Vec::with_capacity(ranges.len());
            for r in ranges {
                if let Some(last) = merged.last_mut() {
                    if last.end == r.start
                        && last.seq == r.seq
                        && last.key == r.key
                        && last.arriving == r.arriving
                    {
                        let redundant = (r.key, r.seq, r.id);
                        if let Some(i) = added.iter().position(|&e| e == redundant) {
                            added.swap_remove(i);
                        } else {
                            removed.push(redundant);
                        }
                        location_add.retain(|&(id, _)| id != r.id);
                        location_remove.push(r.id);
                        last.end = r.end;
                        continue;
                    }
                }
                merged.push(r);
            }
            ts.ranges = merged;
            for e in removed {
                self.stores[s].order.remove(&e);
            }
            for e in added {
                self.stores[s].order.insert(e);
            }
            for id in location_remove {
                self.stores[s].locations.remove(&id);
            }
            for (id, location) in location_add {
                self.stores[s].locations.insert(id, location);
            }
        }
        read_bytes
    }

    /// Remove `span` from store `s` (whatever of it is held). Returns the
    /// write ids of arriving parts.
    pub fn store_remove(&mut self, s: StoreId, span: Span) -> Vec<String> {
        let mut ids = Vec::new();
        let node_id = span.node;
        let Some(ts) = self.nodes[node_id as usize].tiers.get(&s) else {
            return ids;
        };
        let split_count = ts
            .ranges
            .iter()
            .filter(|r| {
                r.start < span.end && span.start < r.end && r.start < span.start && span.end < r.end
            })
            .count();
        let mut split_ids = (0..split_count)
            .map(|_| self.new_tier_range_id())
            .collect::<Vec<_>>()
            .into_iter();
        let ts = self.nodes[node_id as usize].tiers.get_mut(&s).unwrap();
        let mut kept = Vec::new();
        let mut removed_blocks = 0u32;
        let mut order_rm = Vec::new();
        let mut order_add = Vec::new();
        let mut location_update = Vec::new();
        let mut location_remove = Vec::new();
        for r in ts.ranges.drain(..) {
            if r.end <= span.start || r.start >= span.end {
                kept.push(r);
                continue;
            }
            if let Some(id) = &r.arriving {
                ids.push(id.clone());
            }
            let cut_s = r.start.max(span.start);
            let cut_e = r.end.min(span.end);
            removed_blocks += cut_e - cut_s;
            if r.start < cut_s {
                let head = TierRange {
                    end: cut_s,
                    arriving: r.arriving.clone(),
                    ..r
                };
                kept.push(head);
                if cut_e < r.end {
                    let tail = TierRange {
                        id: split_ids.next().unwrap(),
                        start: cut_e,
                        ..r
                    };
                    order_add.push((tail.key, tail.seq, tail.id));
                    location_update.push((tail.id, (node_id, tail.start)));
                    kept.push(tail);
                }
            } else if cut_e < r.end {
                let tail = TierRange { start: cut_e, ..r };
                location_update.push((tail.id, (node_id, tail.start)));
                kept.push(tail);
            } else {
                order_rm.push((r.key, r.seq, r.id));
                location_remove.push(r.id);
            }
        }
        debug_assert!(split_ids.next().is_none());
        ts.ranges = kept;
        let empty = ts.ranges.is_empty();
        self.stores[s].held -= removed_blocks;
        if removed_blocks > 0 {
            self.stores[s].source_version = self.stores[s].source_version.wrapping_add(1);
        }
        for e in order_rm {
            self.stores[s].order.remove(&e);
        }
        for e in order_add {
            self.stores[s].order.insert(e);
        }
        for id in location_remove {
            self.stores[s].locations.remove(&id);
        }
        for (id, location) in location_update {
            self.stores[s].locations.insert(id, location);
        }
        if empty {
            self.nodes[node_id as usize].tiers.remove(&s);
        }
        self.prune_if_empty(node_id);
        ids
    }

    /// Drop ranges of store `s` untouched for more than `seconds`.
    pub fn store_expire(&mut self, s: StoreId, now: f64, seconds: f64) -> Vec<TierEvicted> {
        let mut out = Vec::new();
        while let Some(e) = self.stores[s].order.iter().next().copied() {
            let (_, _, id) = e;
            let touched = self.stores[s].locations.get(&id).and_then(|&(node_id, _)| {
                self.nodes[node_id as usize]
                    .tiers
                    .get(&s)
                    .and_then(|ts| ts.ranges.iter().find(|r| r.id == id))
                    .map(|r| r.touched)
            });
            match touched {
                Some(t) if now - t > seconds => {
                    if let Some(ev) = self.store_evict_entry(s, e, u32::MAX) {
                        out.push(ev);
                    }
                }
                Some(_) => break,
                None => {
                    self.stores[s].order.remove(&e);
                    self.stores[s].locations.remove(&id);
                }
            }
        }
        out
    }

    /// Store `s` blocks held per node (for totals).
    pub fn store_held(&self, s: StoreId) -> u32 {
        self.stores[s].held
    }

    /// Bytes store `s` holds.
    pub fn store_held_bytes(&self, s: StoreId) -> u64 {
        let mut total = 0;
        for n in &self.nodes {
            if !n.alive {
                continue;
            }
            if let Some(ts) = n.tiers.get(&s) {
                for r in &ts.ranges {
                    let d = n.depth;
                    total += self
                        .bytes_at_boundary(d + r.end)
                        .saturating_sub(self.bytes_at_boundary(d + r.start));
                }
            }
        }
        total
    }

    /// Whether the store's eviction policy orders by outlook.
    pub fn store_outlook_ordered(&self, s: StoreId) -> bool {
        matches!(self.stores[s].eviction, EvictionPolicy::Outlook {})
    }

    // ------------------------------------------------------------------
    // Diagnostics

    /// Live nodes.
    pub fn num_nodes(&self) -> usize {
        self.nodes.iter().filter(|n| n.alive).count()
    }

    /// Whether this worker has at least one cached copy of the hash.
    pub fn hbm_contains(&self, w: WorkerId, hash: u64) -> bool {
        self.w(w).cached.contains_key(&hash)
    }

    /// Whether store `s` holds the block of `hash`. Test helper.
    pub fn store_contains_hash(&self, s: StoreId, hash: u64) -> bool {
        self.nodes.iter().filter(|n| n.alive).any(|n| {
            n.hashes.iter().position(|&h| h == hash).is_some_and(|off| {
                n.tiers.get(&s).is_some_and(|ts| {
                    ts.ranges
                        .iter()
                        .any(|r| r.start <= off as u32 && (off as u32) < r.end)
                })
            })
        })
    }

    /// Whether store `s` holds the block of `hash` with its write landed.
    pub fn store_resident_hash(&self, s: StoreId, hash: u64) -> bool {
        self.nodes.iter().filter(|n| n.alive).any(|n| {
            n.hashes.iter().position(|&h| h == hash).is_some_and(|off| {
                n.tiers.get(&s).is_some_and(|ts| {
                    ts.ranges.iter().any(|r| {
                        r.start <= off as u32 && (off as u32) < r.end && r.arriving.is_none()
                    })
                })
            })
        })
    }

    /// The span of the block of `hash`, if the tree has it. Test helper.
    pub fn span_of_hash(&self, hash: u64) -> Option<Span> {
        self.nodes.iter().enumerate().find_map(|(i, n)| {
            if !n.alive {
                return None;
            }
            n.hashes.iter().position(|&h| h == hash).map(|off| Span {
                node: i as NodeId,
                start: off as u32,
                end: off as u32 + 1,
            })
        })
    }

    /// The cumulative hashes of a span's blocks.
    pub fn span_hashes(&self, span: Span) -> &[u64] {
        &self.nodes[span.node as usize].hashes[span.start as usize..span.end as usize]
    }

    /// The cumulative hash of every block resident in worker `w`'s HBM,
    /// sorted: what its prefix cache can serve right now.
    pub fn resident_hashes(&self, w: WorkerId) -> Vec<u64> {
        let mut out: Vec<u64> = self.w(w).cached.keys().copied().collect();
        out.sort_unstable();
        out
    }

    /// Physical published blocks, including independent copies.
    pub fn resident_blocks(&self, w: WorkerId) -> u32 {
        self.w(w)
            .cached
            .values()
            .map(|block| block.copies.len() as u32)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `FreeOrder` behaves as the `BTreeSet` it replaced, in queue mode
    /// (appends only) and after an out-of-order insert turns it into a tree.
    #[test]
    fn free_order_matches_btree_set() {
        for rekey_after in [usize::MAX, 5_000] {
            let mut x: u64 = 0x2545_f491_4f6c_dd1d;
            let mut next = |m: u64| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x % m
            };
            let mut order = FreeOrder::default();
            let mut reference = BTreeSet::new();
            let mut seq = 0;
            for step in 0..20_000 {
                match next(5) {
                    0 | 1 => {
                        seq += 1;
                        let key = if step >= rekey_after { next(3) } else { 0 };
                        let e = (key, seq, next(1000), seq);
                        assert_eq!(order.insert(e), reference.insert(e));
                    }
                    2 => {
                        // Remove a live entry, or a stale one.
                        let pick = reference.iter().nth(next(reference.len() as u64 + 1) as usize);
                        let e = pick.copied().unwrap_or((0, 0, 0, 0));
                        assert_eq!(order.remove(&e), reference.remove(&e));
                        if step % 3 == 0 {
                            // Re-insert a removed entry (same tuple).
                            assert_eq!(order.insert(e), reference.insert(e));
                        }
                    }
                    3 => assert_eq!(order.pop_first(), reference.pop_first()),
                    _ => {}
                }
                assert_eq!(order.len(), reference.len());
                assert_eq!(order.first(), reference.first().copied());
                assert!(order.iter().take(16).eq(reference.iter().take(16).copied()));
            }
            assert!(order.iter().eq(reference.iter().copied()));
        }
    }

    /// `PosSet` behaves as the `BTreeSet<u32>` it replaced.
    #[test]
    fn pos_set_matches_btree_set() {
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = |m: u32| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % u64::from(m)) as u32
        };
        let mut set = PosSet::default();
        let mut reference = BTreeSet::new();
        for step in 0..20_000 {
            let pos = next(300);
            match next(4) {
                0 | 1 => assert_eq!(set.insert(pos), reference.insert(pos)),
                2 => assert_eq!(set.remove(pos), reference.remove(&pos)),
                _ => {
                    let limit = pos + next(200);
                    let mut end = pos;
                    for &p in reference.range(pos..limit) {
                        if p != end {
                            break;
                        }
                        end += 1;
                    }
                    assert_eq!(set.run_end(pos, limit), end, "run_end({pos}, {limit})");
                }
            }
            if step % 997 == 0 {
                let k = next(300);
                let want: Vec<u32> = reference.split_off(&k).into_iter().collect();
                assert_eq!(set.split_off(k), want);
            }
            assert_eq!(set.is_empty(), reference.is_empty());
            assert!(set.iter().eq(reference.iter().copied()));
        }
    }

    fn radix() -> Radix {
        // 100 B per token, 16-token blocks: 1600 B per block.
        Radix::new(16, std::sync::Arc::new(|t| 100 * t as u64))
    }

    #[test]
    fn insert_resolve_and_split() {
        let mut r = radix();
        let a = r.insert(&[1, 2, 3, 4]);
        assert_eq!(a.blocks, 4);
        assert_eq!(a.segs.len(), 1);
        // Same prefix, longer: extends as a child.
        let b = r.insert(&[1, 2, 3, 4, 5, 6]);
        assert_eq!(b.blocks, 6);
        assert_eq!(b.segs.len(), 2);
        assert_eq!(b.segs[0], a.segs[0]);
        // Diverging inside the first node splits it.
        let c = r.insert(&[1, 2, 9]);
        assert_eq!(c.blocks, 3);
        assert_eq!(c.segs.len(), 2);
        assert_eq!(c.segs[0].len, 2);
        // The original path is still resolvable and unchanged in blocks.
        let a2 = r.resolve(&[1, 2, 3, 4]);
        assert_eq!(a2.blocks, 4);
        assert_eq!(a2.segs.len(), 2);
        // Partial: [1,2,3] ends mid-node.
        let p = r.resolve(&[1, 2, 3]);
        assert_eq!(p.blocks, 3);
        assert_eq!(p.segs.last().unwrap().len, 1);
        // Unknown: nothing.
        assert_eq!(r.resolve(&[7]).blocks, 0);
        assert_eq!(r.resolve(&[1, 2, 3, 4, 5, 6, 7]).blocks, 6);
    }

    #[test]
    fn cached_leaf_validation_tracks_splits_and_merges() {
        let mut r = radix();
        let base = r.insert(&[1, 2, 3, 4]);
        let base_leaf = base.segs.last().unwrap().node;
        let descendant = r.insert(&[1, 2, 3, 4, 5, 6]);
        let descendant_leaf = descendant.segs.last().unwrap().node;

        // Splitting above a descendant keeps that leaf valid: rebuilding via
        // current parents discovers the newly inserted intermediate node.
        let branch = r.insert(&[1, 2, 9]);
        let mut rebuilt = Path::default();
        assert!(r.rebuild_cached_path(descendant_leaf, 6, 6, 6, &mut rebuilt));
        assert_eq!(rebuilt, r.resolve(&[1, 2, 3, 4, 5, 6]));

        // The split moved base's old end out of its cached node.
        assert!(!r.rebuild_cached_path(base_leaf, 4, 4, 4, &mut rebuilt));
        let split_tail = r.resolve(&[1, 2, 3, 4]).segs.last().unwrap().node;

        // Removing the side branch merges that tail away. Its dead id is
        // rejected, while the descendant leaf follows the compacted parent.
        r.prune_if_empty(branch.segs.last().unwrap().node);
        assert!(!r.rebuild_cached_path(split_tail, 4, 4, 4, &mut rebuilt));
        assert!(r.rebuild_cached_path(descendant_leaf, 6, 6, 6, &mut rebuilt));
        assert_eq!(rebuilt, r.resolve(&[1, 2, 3, 4, 5, 6]));
    }

    #[test]
    fn cached_insert_extends_a_leaf_and_branches_from_a_partial_node() {
        let mut r = radix();
        let mut path = r.insert(&[1, 2]);
        let leaf = path.segs.last().unwrap().node;
        assert!(r.insert_from_cached(leaf, 2, 2, &[1, 2, 3, 4], &mut path));
        assert_eq!(path.segs.len(), 1);
        assert_eq!(path.segs[0].node, leaf);
        assert_eq!(path, r.resolve(&[1, 2, 3, 4]));

        // A request cached at the middle of that node can diverge there
        // without walking from the root; the existing suffix becomes a peer.
        let mut partial = Path::default();
        assert!(r.rebuild_cached_path(leaf, 2, 2, 2, &mut partial));
        assert!(r.insert_from_cached(leaf, 2, 2, &[1, 2, 9], &mut partial));
        assert_eq!(partial, r.resolve(&[1, 2, 9]));
        assert_eq!(r.resolve(&[1, 2, 3, 4]).blocks, 4);
    }

    #[test]
    fn cached_insert_preserves_backed_first_node_boundaries() {
        let mut r = radix();
        r.register_worker(0, 8, HbmEviction::Lru {}, true);
        let mut path = r.insert(&[1]);
        r.acquire(0, &path, 0, 1, 0, true, None, false).unwrap();
        let leaf = path.segs[0].node;

        assert!(r.insert_from_cached(leaf, 1, 1, &[1, 2], &mut path));
        assert_eq!(path.segs.len(), 2);
        assert_eq!(path.blocks, 2);
        assert_eq!(r.resolve(&[1, 2]), path);
    }

    #[test]
    fn store_range_ids_survive_radix_split_and_merge() {
        let mut r = radix();
        let s = r.add_store(8, EvictionPolicy::Fifo {});
        let path = r.insert(&[1, 2, 3, 4]);
        let original_node = path.segs[0].node;
        assert!(r
            .store_insert(
                s,
                Span {
                    node: original_node,
                    start: 0,
                    end: 4,
                },
                None,
                0.0,
            )
            .is_empty());
        let original_entry = *r.stores[s].order.first().unwrap();

        // A side branch splits the stored range. The existing order entry
        // stays byte-for-byte unchanged; only one entry is added for the new
        // physical piece, and both ids resolve through the side map.
        let branch = r.insert(&[1, 2, 9]);
        assert!(r.stores[s].order.contains(&original_entry));
        assert_eq!(r.stores[s].order.len(), 2);
        for &(key, seq, id) in &r.stores[s].order {
            let &(node, start) = r.stores[s].locations.get(&id).unwrap();
            let range = r.nodes[node as usize].tiers[&s]
                .ranges
                .iter()
                .find(|range| range.id == id)
                .unwrap();
            assert_eq!((range.key, range.seq, range.start), (key, seq, start));
        }
        let split_order = r.stores[s].order.clone();

        // Once the empty side branch dies the chain compacts again. Neither
        // order key changes; the child range's location alone moves.
        r.prune_if_empty(branch.segs.last().unwrap().node);
        let merged = r.resolve(&[1, 2, 3, 4]);
        assert_eq!(merged.segs.len(), 1);
        assert_eq!(r.stores[s].order, split_order);
        for &(_, _, id) in &r.stores[s].order {
            let &(node, start) = r.stores[s].locations.get(&id).unwrap();
            assert_eq!(node, merged.segs[0].node);
            assert!(r.nodes[node as usize].tiers[&s]
                .ranges
                .iter()
                .any(|range| range.id == id && range.start == start));
        }
    }

    #[test]
    fn peer_reader_keeps_the_first_physical_copy_pinned_after_owner_release() {
        let mut r = radix();
        r.register_worker(0, 3, HbmEviction::Lru {}, false);
        let x = r.insert(&[1]);
        let z = r.insert(&[2]);
        r.acquire(0, &x, 0, 1, 0, true, None, false).unwrap();
        let first_id = r.w(0).cached[&1].copies[0].id;
        let b = r
            .acquire_owned(0, &x, 0, 1, 0, true, None, false, 0)
            .unwrap();
        r.acquire(0, &z, 0, 1, 0, true, None, false).unwrap();

        let span = r.span_of_hash(1).unwrap();
        let source = TierSource::PeerHbm(0);
        let mut pins = Vec::new();
        r.pin_peer_source(0, span, &mut pins);
        r.release(0, &x, 1, 0); // A cancels; B owns its independent copy.
        r.release(0, &z, 1, 0);
        assert_eq!(r.free_blocks(0), 1);
        r.acquire(0, &Path::default(), 0, 0, 1, true, None, false)
            .unwrap();
        assert!(!r.hbm_contains(0, 2), "recycle Z, the only free block");
        assert_eq!(r.w(0).cached[&1].copies[0].id, first_id);
        assert_eq!(r.source_prefix(source, span), 1);

        r.unpin_peer_source(0, &pins);
        let version = r.source_version(source);
        r.acquire(0, &Path::default(), 0, 0, 1, true, None, false)
            .unwrap();
        assert_ne!(r.source_version(source), version);
        assert_eq!(r.w(0).cached[&1].copies[0].id, b.copies[0]);
    }

    #[test]
    fn hitting_first_copy_keeps_its_original_free_order_until_touched() {
        let mut r = radix();
        r.register_worker(0, 3, HbmEviction::Lru {}, false);
        let x = r.insert(&[1]);
        let z = r.insert(&[2]);
        r.acquire(0, &x, 0, 1, 0, true, None, false).unwrap();
        let first_id = r.w(0).cached[&1].copies[0].id;
        let b = r
            .acquire_owned(0, &x, 0, 1, 0, true, None, false, 0)
            .unwrap();
        r.acquire(0, &z, 0, 1, 0, true, None, false).unwrap();
        r.release(0, &x, 1, 0);
        r.release(0, &z, 1, 0);
        r.release_owned(0, &x, 0, &b.copies);

        assert_eq!(
            r.acquire(0, &x, 0, 1, 0, true, None, false)
                .unwrap()
                .hits_on_free,
            1
        );
        r.acquire(0, &Path::default(), 0, 0, 1, true, None, false)
            .unwrap();
        assert!(!r.hbm_contains(0, 2), "Z is now the oldest free block");
        let copies = &r.w(0).cached[&1].copies;
        assert_eq!(copies.len(), 2);
        assert_eq!((copies[0].id, copies[0].refs), (first_id, 1));
        assert_eq!(copies[1].id, b.copies[0]);
    }

    #[test]
    fn acquire_release_lru_recycles_tails_first() {
        let mut r = radix();
        r.register_worker(0, 6, HbmEviction::Lru {}, false);
        let a = r.insert(&[1, 2]);
        let b = r.insert(&[3, 4]);
        let c = r.insert(&[5, 6]);
        for p in [&a, &b, &c] {
            let got = r.acquire(0, p, 0, 2, 0, true, None, false).unwrap();
            assert_eq!(got.fresh_blocks, 2);
            assert_eq!(got.produced.len(), 1);
        }
        assert_eq!(r.free_blocks(0), 0);
        // Free a, then b, then c: LRU order a, b, c.
        r.release(0, &a, 2, 0);
        r.release(0, &b, 2, 0);
        r.release(0, &c, 2, 0);
        assert_eq!(r.free_blocks(0), 6);
        assert_eq!(r.resident_prefix(0, &[1, 2]), 2);
        // A hit on b pulls it out of the free set (touched).
        let got = r.acquire(0, &b, 0, 2, 0, true, None, false).unwrap();
        assert_eq!(got.hits_on_free, 2);
        assert_eq!(got.fresh_blocks, 0);
        assert_eq!(r.free_blocks(0), 4);
        // New content needing 3 blocks evicts a (oldest) fully and c's tail.
        let d = r.insert(&[7, 8, 9]);
        let got = r.acquire(0, &d, 0, 3, 0, true, None, false).unwrap();
        assert_eq!(got.fresh_blocks, 3);
        let ev: Vec<(u32, u32)> = got
            .evicted
            .iter()
            .map(|e| (e.span.start, e.span.end))
            .collect();
        assert_eq!(got.evicted[0].span.node, a.segs[0].node);
        assert_eq!(ev[0], (0, 2));
        assert_eq!(got.evicted[1].span.node, c.segs[0].node);
        assert_eq!(ev[1], (1, 2), "c's tail block, prefix survives");
        assert_eq!(r.resident_prefix(0, &[5, 6]), 1);
        assert_eq!(r.resident_prefix(0, &[1, 2]), 0);
        assert_eq!(r.free_blocks(0), 1);
    }

    #[test]
    fn stamps_are_non_increasing_along_a_chain() {
        // Parent [1,2] then child [1,2,3,4]: child frees later; the parent's
        // blocks get the child's newer stamp; the tail (3,4) is the oldest
        // only if freed earlier — here the child frees everything at once.
        let mut r = radix();
        r.register_worker(0, 8, HbmEviction::Lru {}, false);
        let p = r.insert(&[1, 2]);
        r.acquire(0, &p, 0, 2, 0, true, None, false).unwrap();
        r.release(0, &p, 2, 0);
        let c = r.insert(&[1, 2, 3, 4]);
        let got = r.acquire(0, &c, 0, 4, 0, true, None, false).unwrap();
        assert_eq!(got.hits_on_free, 2);
        assert_eq!(got.fresh_blocks, 2);
        r.release(0, &c, 4, 0);
        // 4 blocks never used remain; a 6-block request takes them and
        // evicts 2 more from the chain, tail-first: node (3,4) goes whole.
        let x = r.insert(&[9, 10, 11, 12, 13, 14]);
        let got = r.acquire(0, &x, 0, 6, 0, true, None, false).unwrap();
        let spans: Vec<(NodeId, u32, u32)> = got
            .evicted
            .iter()
            .map(|e| (e.span.node, e.span.start, e.span.end))
            .collect();
        assert_eq!(spans, vec![(c.segs[1].node, 0, 2)]);
        assert_eq!(r.resident_prefix(0, &[1, 2, 3, 4]), 2);
        // Then the head (1,2) — the child's free stamped them newer than
        // the parent's own free, but they are still the only free blocks.
        let y = r.insert(&[20, 21]);
        let got = r.acquire(0, &y, 0, 2, 0, true, None, false).unwrap();
        assert_eq!(got.evicted.len(), 1);
        assert_eq!(got.evicted[0].span.node, c.segs[0].node);
        assert_eq!(r.resident_prefix(0, &[1, 2]), 0);
    }

    #[test]
    fn stores_hold_ranges_and_evict_by_policy() {
        let mut r = radix();
        r.register_worker(0, 4, HbmEviction::Lru {}, false);
        let s = r.add_store(3, EvictionPolicy::Fifo {});
        r.set_worker_tiers(0, vec![s]);
        let a = r.insert(&[1, 2, 3, 4]);
        let node = a.segs[0].node;
        // Write the tail [2,4) first (write-back order), then [0,2).
        let ev = r.store_insert(
            s,
            Span {
                node,
                start: 2,
                end: 4,
            },
            None,
            0.0,
        );
        assert!(ev.is_empty());
        let lk = r.lookup(0, &[1, 2, 3, 4]);
        assert_eq!(lk.tier_blocks[0], 0, "a hole at 0: nothing reachable");
        let ev = r.store_insert(
            s,
            Span {
                node,
                start: 0,
                end: 2,
            },
            None,
            1.0,
        );
        // Capacity 3: the oldest range [2,4) loses its tail block.
        assert_eq!(ev.len(), 1);
        assert_eq!((ev[0].span.start, ev[0].span.end), (3, 4));
        assert_eq!(ev[0].dead_bytes, 1600);
        let lk = r.lookup(0, &[1, 2, 3, 4]);
        assert_eq!(lk.tier_blocks[0], 3);
        assert_eq!(lk.tier_bytes[0], 3 * 1600);
        assert_eq!(r.store_held(s), 3);
        // Promotion marks read; a later eviction of read blocks is not dead.
        r.store_promoted(
            s,
            &[Span {
                node,
                start: 0,
                end: 3,
            }],
            2.0,
        );
        let ev = r.store_insert(
            s,
            Span {
                node,
                start: 3,
                end: 4,
            },
            None,
            3.0,
        );
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0].dead_bytes, 0);
    }

    #[test]
    fn outlook_keys_order_dead_first_then_farthest() {
        let mut r = radix();
        r.register_worker(0, 6, HbmEviction::Outlook {}, false);
        let a = r.insert(&[1, 2]);
        let b = r.insert(&[3, 4]);
        let c = r.insert(&[5, 6]);
        for p in [&a, &b, &c] {
            r.acquire(0, p, 0, 2, 0, true, None, false).unwrap();
        }
        r.set_outlook(&a, Some(100.0), 2);
        r.set_outlook(&b, Some(10.0), 2);
        r.release(0, &a, 2, 0);
        r.release(0, &b, 2, 0);
        r.release(0, &c, 2, 0);
        let d = r.insert(&[7, 8, 9, 10, 11]);
        let got = r.acquire(0, &d, 0, 5, 0, true, None, false).unwrap();
        let order: Vec<NodeId> = got.evicted.iter().map(|e| e.span.node).collect();
        assert_eq!(order[0], c.segs[0].node, "no re-entry first");
        assert_eq!(order[1], a.segs[0].node, "farthest re-entry next");
        assert_eq!(order[2], b.segs[0].node);
        assert_eq!(got.evicted[2].span.len(), 1, "only b's tail block");
        assert_eq!(r.resident_prefix(0, &[3, 4]), 1);
    }

    #[test]
    fn a_landing_across_two_nodes_lands_whole_and_joins_are_seen() {
        let mut r = radix();
        r.register_worker(0, 8, HbmEviction::Lru {}, false);
        // Two nodes: [1,2] and child [3,4] (created by inserting a diverging
        // sibling first).
        r.insert(&[1, 2, 9]);
        let p = r.insert(&[1, 2, 3, 4]);
        assert_eq!(p.segs.len(), 2);
        let got = r.acquire(0, &p, 0, 4, 0, false, Some("L"), false).unwrap();
        assert_eq!(got.fresh_blocks, 4);
        let lk = r.lookup(0, &[1, 2, 3, 4]);
        assert_eq!((lk.hbm, lk.landing), (0, 4));
        assert_eq!(lk.leader.as_deref(), Some("L"));
        // A joiner sees the whole landing range even though it spans nodes.
        let lk2 = r.lookup(0, &[1, 2, 3, 4, 5]);
        assert_eq!((lk2.hbm, lk2.landing), (0, 4));
        r.landed(0, &p, &got.copies, 4);
        let lk = r.lookup(0, &[1, 2, 3, 4]);
        assert_eq!((lk.hbm, lk.landing), (4, 0));
        assert_eq!(r.resident_prefix(0, &[1, 2, 3, 4]), 4);
        r.release(0, &p, 4, 0);
        assert_eq!(r.free_blocks(0), 8);
    }

    #[test]
    fn multi_worker_lookup_matches_individual_views() {
        let mut r = radix();
        for w in 0..3 {
            r.register_worker(w, 8, HbmEviction::Lru {}, false);
        }
        let store = r.add_store(8, EvictionPolicy::Fifo {});
        for w in 0..3 {
            r.set_worker_tiers(w, vec![store]);
        }
        let path = r.insert(&[1, 2, 3, 4]);
        r.acquire(0, &path, 0, 4, 0, true, None, false).unwrap();
        r.acquire(1, &path, 0, 2, 0, true, None, false).unwrap();
        r.acquire(2, &path, 0, 3, 0, false, Some("landing"), false)
            .unwrap();
        r.store_insert(
            store,
            Span {
                node: path.segs[0].node,
                start: 0,
                end: 4,
            },
            None,
            0.0,
        );

        let workers = [0, 1, 2];
        let batched = r.lookup_workers(&workers, &[1, 2, 3, 4]);
        let resident = r.resident_prefix_workers(&workers, &[1, 2, 3, 4]);
        for ((&worker, summary), hbm) in workers.iter().zip(&batched).zip(resident) {
            let individual = r.lookup(worker, &[1, 2, 3, 4]);
            assert_eq!(summary.hbm, individual.hbm);
            assert_eq!(summary.landing, individual.landing);
            assert_eq!(
                summary.tier,
                individual.tier_blocks.iter().copied().sum::<u32>()
            );
            assert_eq!(summary.cached(), individual.cached());
            assert_eq!(hbm, individual.hbm);
        }
    }

    #[test]
    fn landing_then_landed_becomes_resident() {
        let mut r = radix();
        r.register_worker(0, 4, HbmEviction::Lru {}, false);
        let a = r.insert(&[1, 2, 3]);
        let got = r.acquire(0, &a, 0, 2, 0, false, Some("L"), false).unwrap();
        assert_eq!(got.fresh_blocks, 2);
        assert!(got.produced.is_empty());
        let lk = r.lookup(0, &[1, 2, 3]);
        assert_eq!((lk.hbm, lk.landing), (0, 2));
        assert_eq!(lk.leader.as_deref(), Some("L"));
        r.landed(0, &a, &got.copies, 2);
        let lk = r.lookup(0, &[1, 2, 3]);
        assert_eq!((lk.hbm, lk.landing), (2, 0));
        assert!(r.free_blocks(0) == 2);
        r.release(0, &a, 2, 0);
        assert_eq!(r.free_blocks(0), 4);
    }
}
