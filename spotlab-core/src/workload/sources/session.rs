//! Closed-loop session-form source (`workload.session.v2`, schemas §1.3, §7; arch §5.1, §7.1–7.2).
//!
//! [`SessionFile`] loads every session once (trie + compact turn table + reverse dependency
//! lists) and is shared through an `Arc` by all runs. [`SessionFormSource`] is the per-run
//! [`SessionSource`]: it activates sessions at their start times and applies the release rule
//!
//! ```text
//! r_pred   = max over p ∈ preds of (sim_completion(p) + p.gap_s)
//! r_anchor = sim_release(anchor) + anchor.offset_s
//! release  = max of the terms present; if neither: session_start + rec_arrival_s
//! ```
//!
//! **Composition `sessions`.** Draw d (d = 0, 1, …) starts at
//! `S_d = Σ_{k ≤ d} −ln(1 − U_k) / λ_s` with `U_k = keyed_uniform(rep_seed, ["session_gap", U(k)])`
//! (a Poisson process from t = 0; the first start is one gap after 0) and plays file session
//! `key_hash(rep_seed, ["session_pick", U(d)]) mod n_sessions` (drawn with replacement). Runtime
//! ids are `"<d>/<file request id>"`, unit `"<d>/<file session id>"`, namespace
//! `ns(source, d, hash_ns_key | "")`, and `counted` = `S_d ∈ [t_warm, t_end)` for every turn.
//!
//! **Composition `fixed_concurrency`** (`[workload] fixed_concurrency = N`, a closed-loop
//! client population). N client slots k = 0..N−1 each start a session at t = 0. When slot k's
//! session ends — its last turn completes, or its first abandoning outcome (`TimedOut` /
//! `Failed`) arrives — slot k immediately starts its next session at that outcome's time
//! (no think time: the session form has no session-level gap). Slot k's i-th session
//! (i = 0, 1, …) plays file session
//! `key_hash(rep_seed, ["fc_session_pick", U(k), U(i)]) mod n_sessions`, so a slot's sequence
//! of picks is the same for every N and every timing. Draw indices d are assigned in
//! activation order (slots 0..N−1 get d = 0..N−1; then each refill takes the next d); ids,
//! units, namespaces, tie order and `counted` use d exactly as under `sessions`. No session
//! starts at or after `horizon_s`: the slot then stays empty.
//!
//! **Churn guard.** A session that ends at its own start (e.g. a zero abandonment deadline, or
//! every turn rejected at release) would refill forever without the clock advancing. More than
//! [`CHURN_REFILLS_PER_SLOT`] × N refills at one timestamp stop all refills and set
//! [`SessionFormSource::fault`]; the driver then fails the run with that message.
//!
//! **Replay** (tests only): every file session once, starting at its `rec_start_offset_s`, index
//! 0 for ids and namespaces; ties fall back to file order.
//!
//! **Ties** at equal release time: (draw index — file session order under replay —, request
//! position in the session), §0.4.
//!
//! **Abandonment** (arch §7.2): a `TimedOut` / `Failed` outcome abandons the session: nothing
//! more of it is released, queued-but-unreleased turns are withdrawn, and every unreleased turn
//! is listed by [`SessionFormSource::abandoned_unreleased`]. Outcomes for turns already in flight
//! are still accepted and counted but release nothing.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{namespace, read_meta, Lines, Meta, TimeKey, Window, SESSION_SCHEMA};
use crate::error::CoreError;
use crate::keyhash::{key_hash, keyed_uniform, KeyPart};
use crate::traits::SessionSource;
use crate::types::{Outcome, Peek, RequestId, Time, UnitId};
use crate::workload::{BlockPath, Release, SessionTrie};

// ---- file form -------------------------------------------------------------------------------

#[derive(Deserialize)]
struct SessionLine {
    session: String,
    #[serde(default)]
    hash_ns_key: Option<String>,
    #[serde(default)]
    rec_start_offset_s: f64,
    block_parents: Vec<i32>,
    block_ids: Vec<u64>,
    requests: Vec<RequestLine>,
}

#[derive(Deserialize)]
struct RequestLine {
    id: String,
    #[serde(default)]
    thread: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default = "yes")]
    streaming: bool,
    input_tokens: u32,
    output_tokens: u32,
    #[serde(default)]
    leaf_block: Option<u32>,
    #[serde(default)]
    ext_leaf_block: Option<u32>,
    rec_arrival_s: f64,
    #[serde(default)]
    rec_service_s: Option<f64>,
    #[serde(default)]
    preds: Vec<PredLine>,
    #[serde(default)]
    anchor: Option<AnchorLine>,
}

fn yes() -> bool {
    true
}

#[derive(Deserialize)]
struct PredLine {
    id: String,
    gap_s: f64,
}

#[derive(Deserialize)]
struct AnchorLine {
    id: String,
    offset_s: f64,
}

// ---- loaded form -----------------------------------------------------------------------------

/// One turn, compact.
#[derive(Debug)]
struct Turn {
    id: Box<str>,
    thread: Option<u32>,
    model: Option<u32>,
    streaming: bool,
    input_tokens: u32,
    output_tokens: u32,
    leaf: Option<u32>,
    ext_leaf: Option<u32>,
    rec_arrival_s: f64,
    /// Number of dependency terms (preds + anchor) that must resolve before release.
    n_deps: u32,
}

/// A loaded session with reverse dependency lists in CSR form.
#[derive(Debug)]
struct Session {
    id: Box<str>,
    hash_ns_key: Box<str>,
    rec_start_offset_s: f64,
    rec_makespan_s: f64,
    trie: Arc<SessionTrie>,
    turns: Vec<Turn>,
    /// Turns released on completion of turn i: `on_complete[on_complete_at[i]..on_complete_at[i+1]]`
    /// as (dependent, gap_s).
    on_complete_at: Vec<u32>,
    on_complete: Vec<(u32, f64)>,
    /// Turns anchored on the release of turn i, as (dependent, offset_s).
    on_release_at: Vec<u32>,
    on_release: Vec<(u32, f64)>,
    offered_input: u64,
    offered_output: u64,
    /// Earliest root turn (no preds, no anchor): (rec_arrival_s, position), minimal in that
    /// order. The session's first release is `start + .0`.
    first_root: (f64, u32),
}

/// Mean offered tokens per file session (each split part is a session), for
/// `rate = "calibrate"` (§5).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OfferedTokens {
    pub input: f64,
    pub output: f64,
    /// `input + output`; the default calibration denominator.
    pub total: f64,
}

/// λ_s = u · X_ref / E[offered tokens per session] (§5 `rate = "calibrate"`). `x_ref` and
/// `tokens_per_session` must count the same tokens (default: input + output).
pub fn calibrated_session_rate(
    utilization: f64,
    x_ref_tokens_per_s: f64,
    tokens_per_session: f64,
) -> f64 {
    utilization * x_ref_tokens_per_s / tokens_per_session
}

/// A loaded, validated session-form file. Shared read-only (`Arc`) across runs.
#[derive(Debug)]
pub struct SessionFile {
    path: PathBuf,
    meta: Meta,
    sessions: Vec<Session>,
    /// Interned thread and model strings.
    strings: Vec<Box<str>>,
}

impl SessionFile {
    /// Loads and validates `path` (`.jsonl` or `.jsonl.zst`) and its sidecar.
    ///
    /// Validation: trie shape (parents precede children), leaf / ext-leaf in range, input path
    /// length = `ceil(input_tokens / block_size)`, ext-leaf path extends the input path, request
    /// ids unique, every pred / anchor names an earlier request of the session, gaps / offsets /
    /// recorded arrivals finite and ≥ 0.
    pub fn open(path: &Path) -> Result<Self, CoreError> {
        let meta = read_meta(path, SESSION_SCHEMA)?;
        let mut lines = Lines::open(path)?;
        let mut sessions = Vec::new();
        let mut interner: BTreeMap<String, u32> = BTreeMap::new();
        let mut strings: Vec<Box<str>> = Vec::new();
        while let Some((_, text)) = lines.next_line()? {
            let line: SessionLine = serde_json::from_str(text)
                .map_err(|e| CoreError::invalid(lines.here(), e.to_string()))?;
            let s = build_session(line, &meta, &mut interner, &mut strings)
                .map_err(|e| CoreError::invalid(lines.here(), e))?;
            sessions.push(s);
        }
        if sessions.is_empty() {
            return Err(CoreError::invalid(
                path.display().to_string(),
                "no sessions",
            ));
        }
        Ok(SessionFile {
            path: path.to_owned(),
            meta,
            sessions,
            strings,
        })
    }

    pub fn meta(&self) -> &Meta {
        &self.meta
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn n_sessions(&self) -> usize {
        self.sessions.len()
    }

    pub fn n_requests(&self) -> usize {
        self.sessions.iter().map(|s| s.turns.len()).sum()
    }

    pub fn n_trie_nodes(&self) -> usize {
        self.sessions.iter().map(|s| s.trie.len()).sum()
    }

    /// File session id of session `i` (file order).
    pub fn session_id(&self, i: usize) -> &str {
        &self.sessions[i].id
    }

    /// E[offered tokens per session] under uniform draws with replacement (= mean over the
    /// file's sessions).
    pub fn offered_tokens_per_session(&self) -> OfferedTokens {
        let n = self.sessions.len() as f64;
        let (i, o) = self.sessions.iter().fold((0u128, 0u128), |(i, o), s| {
            (i + s.offered_input as u128, o + s.offered_output as u128)
        });
        let (input, output) = (i as f64 / n, o as f64 / n);
        OfferedTokens {
            input,
            output,
            total: input + output,
        }
    }

    fn string(&self, i: Option<u32>) -> Option<String> {
        i.map(|i| self.strings[i as usize].to_string())
    }
}

fn build_session(
    line: SessionLine,
    meta: &Meta,
    interner: &mut BTreeMap<String, u32>,
    strings: &mut Vec<Box<str>>,
) -> Result<Session, String> {
    let sid = line.session.clone();
    let err = |m: String| format!("session {sid:?}: {m}");
    if !(line.rec_start_offset_s.is_finite() && line.rec_start_offset_s >= 0.0) {
        return Err(err("rec_start_offset_s must be finite and >= 0".into()));
    }
    let trie =
        SessionTrie::new(line.block_parents, line.block_ids).map_err(|e| err(e.to_string()))?;
    // Node depths (parents precede children).
    let depth = {
        let mut d = vec![0u32; trie.len()];
        for n in 0..trie.len() {
            let p = trie_parent(&trie, n);
            d[n] = if p < 0 { 1 } else { d[p as usize] + 1 };
        }
        d
    };
    let mut intern = |s: String| -> u32 {
        if let Some(&i) = interner.get(&s) {
            return i;
        }
        let i = strings.len() as u32;
        strings.push(s.clone().into_boxed_str());
        interner.insert(s, i);
        i
    };

    let n = line.requests.len();
    let mut index: BTreeMap<String, u32> = BTreeMap::new();
    let mut turns = Vec::with_capacity(n);
    let mut on_complete: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
    let mut on_release: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
    let (mut offered_input, mut offered_output) = (0u64, 0u64);
    let mut makespan = 0.0f64;
    for (k, r) in line.requests.into_iter().enumerate() {
        let k32 = k as u32;
        let rerr = |m: String| err(format!("request {:?}: {m}", r.id));
        if !(r.rec_arrival_s.is_finite() && r.rec_arrival_s >= 0.0) {
            return Err(rerr("rec_arrival_s must be finite and >= 0".into()));
        }
        let want = r.input_tokens.div_ceil(meta.block_size);
        let got = match r.leaf_block {
            None => 0,
            Some(l) if (l as usize) < trie.len() => depth[l as usize],
            Some(l) => return Err(rerr(format!("leaf_block {l} out of range"))),
        };
        if got != want {
            return Err(rerr(format!(
                "path length {got} != ceil({} / {}) = {want}",
                r.input_tokens, meta.block_size
            )));
        }
        if let Some(e) = r.ext_leaf_block {
            if e as usize >= trie.len() {
                return Err(rerr(format!("ext_leaf_block {e} out of range")));
            }
            // The ext path must extend the input path: walk up to the leaf's depth.
            let mut cur = e as i32;
            while cur >= 0 && depth[cur as usize] > got {
                cur = trie_parent(&trie, cur as usize);
            }
            let ok = match r.leaf_block {
                None => cur < 0,
                Some(l) => cur == l as i32,
            };
            if !ok || depth[e as usize] <= got {
                return Err(rerr(format!(
                    "ext_leaf_block {e} does not extend the input path"
                )));
            }
        }
        let mut n_deps = 0u32;
        for p in &r.preds {
            let Some(&j) = index.get(&p.id) else {
                return Err(rerr(format!("pred {:?} is not an earlier request", p.id)));
            };
            if !(p.gap_s.is_finite() && p.gap_s >= 0.0) {
                return Err(rerr(format!(
                    "pred gap_s {} must be finite and >= 0",
                    p.gap_s
                )));
            }
            on_complete[j as usize].push((k32, p.gap_s));
            n_deps += 1;
        }
        if let Some(a) = &r.anchor {
            let Some(&j) = index.get(&a.id) else {
                return Err(rerr(format!("anchor {:?} is not an earlier request", a.id)));
            };
            if !(a.offset_s.is_finite() && a.offset_s >= 0.0) {
                return Err(rerr(format!(
                    "anchor offset_s {} must be finite and >= 0",
                    a.offset_s
                )));
            }
            on_release[j as usize].push((k32, a.offset_s));
            n_deps += 1;
        }
        if index.insert(r.id.clone(), k32).is_some() {
            return Err(rerr("duplicate request id".into()));
        }
        offered_input += r.input_tokens as u64;
        offered_output += r.output_tokens as u64;
        makespan = makespan.max(r.rec_arrival_s + r.rec_service_s.unwrap_or(0.0).max(0.0));
        turns.push(Turn {
            id: r.id.into_boxed_str(),
            thread: r.thread.map(&mut intern),
            model: r.model.map(&mut intern),
            streaming: r.streaming,
            input_tokens: r.input_tokens,
            output_tokens: r.output_tokens,
            leaf: r.leaf_block,
            ext_leaf: r.ext_leaf_block,
            rec_arrival_s: r.rec_arrival_s,
            n_deps,
        });
    }
    let first_root = turns
        .iter()
        .enumerate()
        .filter(|(_, t)| t.n_deps == 0)
        .map(|(k, t)| (t.rec_arrival_s, k as u32))
        .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        .ok_or_else(|| err("no requests".into()))?;
    let csr = |lists: Vec<Vec<(u32, f64)>>| {
        let mut at = Vec::with_capacity(lists.len() + 1);
        let mut flat = Vec::new();
        at.push(0u32);
        for l in lists {
            flat.extend(l);
            at.push(flat.len() as u32);
        }
        flat.shrink_to_fit();
        (at, flat)
    };
    let (on_complete_at, on_complete) = csr(on_complete);
    let (on_release_at, on_release) = csr(on_release);
    Ok(Session {
        id: sid.into_boxed_str(),
        hash_ns_key: line.hash_ns_key.unwrap_or_default().into_boxed_str(),
        rec_start_offset_s: line.rec_start_offset_s,
        rec_makespan_s: makespan,
        trie: Arc::new(trie),
        turns,
        on_complete_at,
        on_complete,
        on_release_at,
        on_release,
        offered_input,
        offered_output,
        first_root,
    })
}

/// Parent of node `n` (−1 for a root).
fn trie_parent(trie: &SessionTrie, n: usize) -> i32 {
    trie.parent(n as u32)
}

// ---- composition -----------------------------------------------------------------------------

/// Closed-loop composition (§5 `[workload].composition`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SessionComposition {
    /// `op = "sessions"`: Poisson session starts at `rate_per_s` (λ_s; resolve `"calibrate"`
    /// with [`calibrated_session_rate`] first). Draws stop at `horizon_s` (no session starts at
    /// or after it); `None` = unbounded.
    Sessions {
        rate_per_s: f64,
        horizon_s: Option<Time>,
    },
    /// `[workload] fixed_concurrency = n`: n client slots, each restarting a session as soon as
    /// its previous one ends (see the module docs). No session starts at or after `horizon_s`.
    FixedConcurrency { n: u32, horizon_s: Option<Time> },
    /// Test-only replay of the session form: each file session once at `rec_start_offset_s`.
    Replay,
}

/// Session status for the recorder (arch §7.1–7.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionStatus {
    Active,
    Completed,
    Abandoned,
}

/// Per-session record (one per started draw).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SessionRecord {
    pub unit: UnitId,
    /// Draw index (0 under replay).
    pub draw: u64,
    /// File session index (file order).
    pub file_index: usize,
    pub start: Time,
    /// Session start in the counted window.
    pub counted: bool,
    pub status: SessionStatus,
    pub n_turns: u32,
    pub released: u32,
    pub completed: u32,
    /// Turns that timed out or failed (an abandoning outcome).
    pub failed: u32,
    /// Time of the latest outcome so far (session end once finished).
    pub last_outcome_t: Option<Time>,
    /// Time of the abandoning outcome.
    pub abandoned_at: Option<Time>,
    /// Recorded makespan max(rec_arrival_s + rec_service_s), for session slowdown.
    pub rec_makespan_s: f64,
    /// Turns never released because the session was abandoned (counted as failures).
    pub unreleased: Vec<RequestId>,
    /// Client slot k under `fixed_concurrency`; `None` otherwise. Not written to outputs v1
    /// (`sessions.v2` has no column for it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TurnState {
    Waiting,
    Ready,
    Released,
    Completed,
    Failed,
}

/// Runtime state of an activated session.
struct Active {
    draw: u64,
    file_index: usize,
    start: Time,
    ns: u64,
    counted: bool,
    unit: UnitId,
    state: Vec<TurnState>,
    remaining: Vec<u32>,
    term: Vec<f64>,
    released: u32,
    completed: u32,
    failed: u32,
    in_flight: u32,
    abandoned_at: Option<Time>,
    last_outcome_t: Option<Time>,
    /// `fixed_concurrency` client slot.
    client: Option<u32>,
}

/// The next session draw not yet activated.
#[derive(Clone, Copy, Debug)]
struct Pending {
    slot: u64,
    start: Time,
    file_index: usize,
}

/// `fixed_concurrency` churn guard: refills allowed per slot at one timestamp (module docs).
pub const CHURN_REFILLS_PER_SLOT: u64 = 16;

/// Queue key: (release time, ordering slot, turn position) — the §0.4 tie order.
type ReadyKey = (TimeKey, u64, u32);

/// Per-run closed-loop source over a shared [`SessionFile`]. See the module docs.
pub struct SessionFormSource {
    file: Arc<SessionFile>,
    mode: SessionComposition,
    rep_seed: u64,
    window: Window,
    pending: Option<Pending>,
    ready: BTreeSet<ReadyKey>,
    /// Activated, unfinished sessions by ordering slot.
    active: BTreeMap<u64, Active>,
    /// Finished sessions not yet drained, by slot.
    finished: BTreeMap<u64, SessionRecord>,
    /// Released turns awaiting `notify`: runtime id → (slot, position).
    in_flight: BTreeMap<RequestId, (u64, u32)>,
    /// `fixed_concurrency`: next draw index to assign.
    next_draw: u64,
    /// `fixed_concurrency`: sessions started so far per client slot (the next i).
    slot_starts: Vec<u64>,
    /// `fixed_concurrency` churn guard: time of the latest refill and refills at that time.
    churn: (f64, u64),
    fault: Option<String>,
}

impl SessionFormSource {
    pub fn new(
        file: Arc<SessionFile>,
        mode: SessionComposition,
        rep_seed: u64,
        window: Window,
    ) -> Result<Self, CoreError> {
        if let SessionComposition::Sessions { rate_per_s, .. } = mode {
            if !(rate_per_s.is_finite() && rate_per_s > 0.0) {
                return Err(CoreError::invalid(
                    "rate",
                    format!("{rate_per_s} must be finite and > 0"),
                ));
            }
        }
        let n_slots = match mode {
            SessionComposition::FixedConcurrency { n, horizon_s } => {
                if n == 0 {
                    return Err(CoreError::invalid("fixed_concurrency", "must be >= 1"));
                }
                if horizon_s.is_some_and(|h| h.is_nan()) {
                    return Err(CoreError::invalid("horizon_s", "must not be NaN"));
                }
                n as usize
            }
            _ => 0,
        };
        let mut src = SessionFormSource {
            file,
            mode,
            rep_seed,
            window,
            pending: None,
            ready: BTreeSet::new(),
            active: BTreeMap::new(),
            finished: BTreeMap::new(),
            in_flight: BTreeMap::new(),
            next_draw: 0,
            slot_starts: vec![0; n_slots],
            churn: (f64::NEG_INFINITY, 0),
            fault: None,
        };
        src.pending = src.pending_after(0, 0.0);
        for k in 0..n_slots as u32 {
            src.start_in_slot(k, 0.0);
        }
        if src.mode == SessionComposition::Replay {
            // Replay sessions are not sorted by start; activate them all (tests only).
            while src.pending.is_some() {
                src.activate_next();
            }
        }
        Ok(src)
    }

    /// Ordering slot `slot`, whose predecessor started at `prev` (0 for the first draw).
    fn pending_after(&self, slot: u64, prev: Time) -> Option<Pending> {
        match self.mode {
            SessionComposition::Replay => {
                let i = slot as usize;
                (i < self.file.sessions.len()).then(|| Pending {
                    slot,
                    start: self.file.sessions[i].rec_start_offset_s,
                    file_index: i,
                })
            }
            SessionComposition::Sessions {
                rate_per_s,
                horizon_s,
            } => {
                let u = keyed_uniform(
                    self.rep_seed,
                    &[KeyPart::S("session_gap"), KeyPart::U(slot)],
                );
                let start = prev + -(1.0 - u).ln() / rate_per_s;
                if horizon_s.is_some_and(|h| start >= h) {
                    return None;
                }
                let h = key_hash(
                    self.rep_seed,
                    &[KeyPart::S("session_pick"), KeyPart::U(slot)],
                );
                Some(Pending {
                    slot,
                    start,
                    file_index: (h % self.file.sessions.len() as u64) as usize,
                })
            }
            // Started on demand by `start_in_slot`, never pending.
            SessionComposition::FixedConcurrency { .. } => None,
        }
    }

    /// `fixed_concurrency`: client slot `k` starts its next session at `t`, unless `t` is at or
    /// after the horizon.
    fn start_in_slot(&mut self, k: u32, t: Time) {
        let SessionComposition::FixedConcurrency { horizon_s, .. } = self.mode else {
            unreachable!("start_in_slot outside fixed_concurrency")
        };
        if horizon_s.is_some_and(|h| t >= h) {
            return;
        }
        let i = self.slot_starts[k as usize];
        self.slot_starts[k as usize] += 1;
        let h = key_hash(
            self.rep_seed,
            &[KeyPart::S("fc_session_pick"), KeyPart::U(k as u64), KeyPart::U(i)],
        );
        let draw = self.next_draw;
        self.next_draw += 1;
        let p = Pending {
            slot: draw,
            start: t,
            file_index: (h % self.file.sessions.len() as u64) as usize,
        };
        self.activate(p, draw, Some(k));
    }

    /// Queue key of the pending session's first release.
    fn pending_key(&self) -> Option<ReadyKey> {
        self.pending.map(|p| {
            let (off, k) = self.file.sessions[p.file_index].first_root;
            (TimeKey(p.start + off), p.slot, k)
        })
    }

    fn activate_next(&mut self) {
        let Some(p) = self.pending else {
            return;
        };
        self.pending = self.pending_after(p.slot + 1, p.start);
        let draw = match self.mode {
            SessionComposition::Replay => 0,
            SessionComposition::Sessions { .. } | SessionComposition::FixedConcurrency { .. } => {
                p.slot
            }
        };
        self.activate(p, draw, None);
    }

    /// Activates session `p` with draw index `draw` (ids, namespace) at ordering slot `p.slot`.
    fn activate(&mut self, p: Pending, draw: u64, client: Option<u32>) {
        let s = &self.file.sessions[p.file_index];
        let ns_key = if self.file.meta.session_scoped() {
            &*s.hash_ns_key
        } else {
            ""
        };
        let n = s.turns.len();
        let mut a = Active {
            draw,
            file_index: p.file_index,
            start: p.start,
            ns: namespace(&self.file.meta.source, draw, ns_key),
            counted: self.window.contains(p.start),
            unit: UnitId::new(draw, &s.id),
            state: vec![TurnState::Waiting; n],
            remaining: s.turns.iter().map(|t| t.n_deps).collect(),
            term: vec![f64::NEG_INFINITY; n],
            released: 0,
            completed: 0,
            failed: 0,
            in_flight: 0,
            abandoned_at: None,
            last_outcome_t: None,
            client,
        };
        for (k, t) in s.turns.iter().enumerate() {
            if t.n_deps == 0 {
                let r = p.start + t.rec_arrival_s;
                a.term[k] = r;
                a.state[k] = TurnState::Ready;
                self.ready.insert((TimeKey(r), p.slot, k as u32));
            }
        }
        self.active.insert(p.slot, a);
    }

    /// Activates pending sessions whose first release precedes the queue head.
    fn settle(&mut self) {
        while let Some(pk) = self.pending_key() {
            match self.ready.first() {
                Some(&head) if head < pk => return,
                _ => self.activate_next(),
            }
        }
    }

    /// One dependency term of turn `dep` resolved at `term`.
    fn resolve(&mut self, slot: u64, dep: u32, term: f64) {
        let a = self.active.get_mut(&slot).expect("active session");
        let k = dep as usize;
        a.term[k] = a.term[k].max(term);
        a.remaining[k] -= 1;
        if a.remaining[k] == 0 && a.abandoned_at.is_none() {
            a.state[k] = TurnState::Ready;
            self.ready.insert((TimeKey(a.term[k]), slot, dep));
        }
    }

    fn make_release(&self, a: &Active, k: usize, t: Time) -> Release {
        let s = &self.file.sessions[a.file_index];
        let turn = &s.turns[k];
        Release {
            id: RequestId::new(a.draw, &turn.id),
            unit: a.unit.clone(),
            thread: self.file.string(turn.thread),
            t,
            input_tokens: turn.input_tokens,
            output_tokens: turn.output_tokens,
            model: self.file.string(turn.model),
            streaming: turn.streaming,
            blocks: BlockPath::session(
                s.trie.clone(),
                turn.leaf,
                turn.ext_leaf,
                self.file.meta.block_size,
            )
            .expect("validated at load"),
            ns: a.ns,
            counted: a.counted,
        }
    }

    /// Moves the session to `finished` once nothing more can happen to it.
    fn maybe_finish(&mut self, slot: u64) {
        let a = &self.active[&slot];
        let done = if a.abandoned_at.is_some() {
            a.in_flight == 0
        } else {
            a.completed as usize == a.state.len()
        };
        if done {
            let a = self.active.remove(&slot).expect("active");
            let rec = self.record(&a);
            self.finished.insert(slot, rec);
        }
    }

    fn record(&self, a: &Active) -> SessionRecord {
        let s = &self.file.sessions[a.file_index];
        let status = if a.abandoned_at.is_some() {
            SessionStatus::Abandoned
        } else if a.completed as usize == a.state.len() {
            SessionStatus::Completed
        } else {
            SessionStatus::Active
        };
        let unreleased = if a.abandoned_at.is_some() {
            a.state
                .iter()
                .enumerate()
                .filter(|(_, st)| matches!(st, TurnState::Waiting | TurnState::Ready))
                .map(|(k, _)| RequestId::new(a.draw, &s.turns[k].id))
                .collect()
        } else {
            Vec::new()
        };
        SessionRecord {
            unit: a.unit.clone(),
            draw: a.draw,
            file_index: a.file_index,
            start: a.start,
            counted: a.counted,
            status,
            n_turns: a.state.len() as u32,
            released: a.released,
            completed: a.completed,
            failed: a.failed,
            last_outcome_t: a.last_outcome_t,
            abandoned_at: a.abandoned_at,
            rec_makespan_s: s.rec_makespan_s,
            unreleased,
            slot: a.client,
        }
    }

    /// Records of every session started so far (finished and not drained, plus active), in
    /// ordering-slot order (= draw order; file order under replay).
    pub fn session_records(&self) -> Vec<SessionRecord> {
        let mut out = self.finished.clone();
        for (&slot, a) in &self.active {
            out.insert(slot, self.record(a));
        }
        out.into_values().collect()
    }

    /// Removes and returns the finished sessions' records, to bound memory on long runs.
    pub fn drain_finished(&mut self) -> Vec<SessionRecord> {
        std::mem::take(&mut self.finished).into_values().collect()
    }

    /// Unreleased turn ids of abandoned sessions (not yet drained), in (slot, position) order.
    /// Each counts as a failure (arch §7.2).
    pub fn abandoned_unreleased(&self) -> Vec<RequestId> {
        self.session_records()
            .into_iter()
            .flat_map(|r| r.unreleased)
            .collect()
    }

    /// Number of released turns awaiting `notify`.
    pub fn in_flight(&self) -> usize {
        self.in_flight.len()
    }

    /// Number of sessions activated and not finished.
    pub fn n_active(&self) -> usize {
        self.active.len()
    }

    /// Number of activated sessions neither finished nor abandoned (abandoned sessions may
    /// still have turns in flight). Under `fixed_concurrency` this is N until the horizon.
    pub fn n_live(&self) -> usize {
        self.active
            .values()
            .filter(|a| a.abandoned_at.is_none())
            .count()
    }

    /// Set when the `fixed_concurrency` churn guard tripped (module docs); refills have stopped
    /// and the run must fail with this message.
    pub fn fault(&self) -> Option<&str> {
        self.fault.as_deref()
    }

    /// `fixed_concurrency`: slot `k`'s session ended at `t`; refill it, unless the churn guard
    /// trips.
    fn refill(&mut self, k: u32, t: Time) {
        if self.fault.is_some() {
            return;
        }
        self.churn = if self.churn.0 == t {
            (t, self.churn.1 + 1)
        } else {
            (t, 1)
        };
        let n = self.slot_starts.len() as u64;
        if self.churn.1 > CHURN_REFILLS_PER_SLOT * n {
            self.fault = Some(format!(
                "fixed_concurrency: more than {} session refills at t = {t} s without the clock \
                 advancing (sessions end at their own start, e.g. a zero abandonment deadline or \
                 every turn rejected); refills stopped",
                CHURN_REFILLS_PER_SLOT * n
            ));
            return;
        }
        self.start_in_slot(k, t);
    }

    pub fn file(&self) -> &Arc<SessionFile> {
        &self.file
    }
}

impl SessionSource for SessionFormSource {
    /// `At(t)`: the next release (queued or the first release of the next session) is at t.
    /// `Blocked`: nothing is releasable until an in-flight turn is notified. `Exhausted`: no
    /// further releases ever.
    fn peek(&self) -> Peek {
        let head = match (self.ready.first().copied(), self.pending_key()) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        match head {
            Some(k) => Peek::At(k.0 .0),
            None if !self.in_flight.is_empty() => Peek::Blocked,
            None => Peek::Exhausted,
        }
    }

    fn next_release(&mut self) -> Option<Release> {
        self.settle();
        let (tk, slot, k) = self.ready.pop_first()?;
        let t = tk.0;
        let a = self.active.get_mut(&slot).expect("active session");
        a.state[k as usize] = TurnState::Released;
        a.released += 1;
        a.in_flight += 1;
        let rel = self.make_release(&self.active[&slot], k as usize, t);
        self.in_flight.insert(rel.id.clone(), (slot, k));
        let file = self.file.clone();
        let s = &file.sessions[self.active[&slot].file_index];
        let (lo, hi) = (
            s.on_release_at[k as usize] as usize,
            s.on_release_at[k as usize + 1] as usize,
        );
        for &(dep, offset) in &s.on_release[lo..hi] {
            self.resolve(slot, dep, t + offset);
        }
        Some(rel)
    }

    /// Unknown or already-notified ids are ignored.
    fn notify(&mut self, r: &RequestId, o: &Outcome) {
        let Some((slot, k)) = self.in_flight.remove(r) else {
            return;
        };
        let file = self.file.clone();
        let a = self
            .active
            .get_mut(&slot)
            .expect("in-flight turn of an active session");
        a.in_flight -= 1;
        let (t, ok) = match *o {
            Outcome::Completed { t, .. } => (t, true),
            Outcome::TimedOut { t } | Outcome::Failed { t, .. } => (t, false),
        };
        a.last_outcome_t = Some(a.last_outcome_t.map_or(t, |x| x.max(t)));
        // `fixed_concurrency`: the client slot whose session ends with this outcome.
        let mut ended: Option<u32> = None;
        if ok {
            a.state[k as usize] = TurnState::Completed;
            a.completed += 1;
            if a.abandoned_at.is_none() && a.completed as usize == a.state.len() {
                ended = a.client;
            }
            if a.abandoned_at.is_none() {
                let s = &file.sessions[a.file_index];
                let (lo, hi) = (
                    s.on_complete_at[k as usize] as usize,
                    s.on_complete_at[k as usize + 1] as usize,
                );
                for &(dep, gap) in &s.on_complete[lo..hi] {
                    self.resolve(slot, dep, t + gap);
                }
            }
        } else {
            a.state[k as usize] = TurnState::Failed;
            a.failed += 1;
            if a.abandoned_at.is_none() {
                ended = a.client;
                a.abandoned_at = Some(t);
                for (j, st) in a.state.iter().enumerate() {
                    if *st == TurnState::Ready {
                        self.ready.remove(&(TimeKey(a.term[j]), slot, j as u32));
                    }
                }
            }
        }
        self.maybe_finish(slot);
        if let Some(c) = ended {
            self.refill(c, t);
        }
    }
}
