//! Open-loop request-form source (`workload.request.v2`, schemas §1.2) with the `replay` and
//! `splice` compositions (§0.5 splice semantics, §5 `[workload]`).
//!
//! The file is read lazily: a [`RequestFile`] only validates it with one streaming pass, and a
//! [`RequestSource`] holds at most a few line readers open at a time (one per copy segment that
//! overlaps the current time), never the whole trace.
//!
//! **Splice.** Copy `c` is the source rotated by `o_c = keyed_uniform(rep_seed, ["splice", U(c)])
//! · D` and shifted by `c · D` (D = `meta.duration_s`): a request recorded at `a` is released at
//! `c·D + (a − o_c)` if `a ≥ o_c`, else at `c·D + (a − o_c + D)`. Each copy is read as two sorted
//! segments (`a ≥ o_c`, then `a < o_c`), and all segments are merged on the key
//! (time, copy, file line), which is the §0.4 tie rule.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;

use serde::Deserialize;

use super::{namespace, read_meta, Lines, Meta, TimeKey, Window, REQUEST_SCHEMA};
use crate::error::CoreError;
use crate::keyhash::{keyed_uniform, KeyPart};
use crate::traits::EventStream;
use crate::types::{RequestId, Time, UnitId};
use crate::workload::{BlockPath, Release, SharedNs};

/// One request line (§1.2). Unknown fields are ignored.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct RequestRecord {
    /// Zero-padded file line index.
    pub id: String,
    pub arrival_s: f64,
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub blocks: Vec<u64>,
}

/// A validated request-form file (sidecar + one streaming validation pass; no lines kept).
#[derive(Clone, Debug)]
pub struct RequestFile {
    path: PathBuf,
    meta: Meta,
    n_requests: u64,
    max_arrival_s: f64,
}

impl RequestFile {
    /// Reads the sidecar and validates every line: parseable, sorted by `arrival_s`, finite
    /// non-negative arrivals, and `len(blocks) == ceil(input_tokens / block_size)`.
    pub fn open(path: &Path) -> Result<Self, CoreError> {
        let meta = read_meta(path, REQUEST_SCHEMA)?;
        let mut lines = Lines::open(path)?;
        let mut n = 0u64;
        let mut prev = f64::NEG_INFINITY;
        while let Some((_, text)) = lines.next_line()? {
            let r: RequestRecord = serde_json::from_str(text)
                .map_err(|e| CoreError::invalid(lines.here(), e.to_string()))?;
            if !(r.arrival_s.is_finite() && r.arrival_s >= 0.0) {
                return Err(CoreError::invalid(
                    lines.here(),
                    "arrival_s must be finite and >= 0",
                ));
            }
            if r.arrival_s < prev {
                return Err(CoreError::invalid(lines.here(), "not sorted by arrival_s"));
            }
            let want = r.input_tokens.div_ceil(meta.block_size) as usize;
            if r.blocks.len() != want {
                return Err(CoreError::invalid(
                    lines.here(),
                    format!(
                        "{} blocks for {} tokens at block size {} (want {want})",
                        r.blocks.len(),
                        r.input_tokens,
                        meta.block_size
                    ),
                ));
            }
            prev = r.arrival_s;
            n += 1;
        }
        Ok(RequestFile {
            path: path.to_owned(),
            meta,
            n_requests: n,
            max_arrival_s: prev.max(0.0),
        })
    }

    pub fn meta(&self) -> &Meta {
        &self.meta
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn n_requests(&self) -> u64 {
        self.n_requests
    }

    pub fn max_arrival_s(&self) -> f64 {
        self.max_arrival_s
    }

    /// Source duration D for splice: `meta.duration_s`.
    pub fn duration_s(&self) -> f64 {
        self.meta.duration_s
    }
}

/// Splice namespace mode (§5 `ns_mode`, §1.4 "Splice sharing").
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NsMode {
    /// `"per_copy"`: a fresh namespace per copy.
    PerCopy,
    /// `"shared_prefix_ids:<id>,<id>,…"`: the listed source ids hash in copy 0's namespace.
    SharedPrefixIds(BTreeSet<u64>),
}

impl FromStr for NsMode {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, CoreError> {
        if s == "per_copy" {
            return Ok(NsMode::PerCopy);
        }
        let Some(list) = s.strip_prefix("shared_prefix_ids:") else {
            return Err(CoreError::parse(
                "ns_mode",
                s,
                "expected per_copy or shared_prefix_ids:<ids>",
            ));
        };
        let ids = list
            .split(',')
            .map(str::trim)
            .filter(|x| !x.is_empty())
            .map(|x| {
                x.parse::<u64>()
                    .map_err(|e| CoreError::parse("ns_mode", s, e.to_string()))
            })
            .collect::<Result<BTreeSet<u64>, _>>()?;
        if ids.is_empty() {
            return Err(CoreError::parse("ns_mode", s, "empty id list"));
        }
        Ok(NsMode::SharedPrefixIds(ids))
    }
}

/// Open-loop composition (§5 `[workload].composition`).
#[derive(Clone, Debug, PartialEq)]
pub enum RequestComposition {
    /// As recorded; copy index 0.
    Replay,
    /// `copies` rotated copies, copy c shifted by c·D.
    Splice {
        copies: u32,
        /// `false`: o_c = 0 for every copy.
        random_offset: bool,
        ns_mode: NsMode,
    },
}

/// One sorted segment of one copy: source lines with `lo <= a < hi`, released at `a + shift`.
struct Segment {
    copy: u32,
    ns: u64,
    shift: f64,
    lo: f64,
    hi: f64,
    /// Lower bound of this segment's release times (its key while unopened).
    t_lb: f64,
    lines: Option<Lines>,
    opened: bool,
    head: Option<(u64, Release)>,
}

type Key = (TimeKey, u32, u64, usize);

/// Open-loop source over a request-form file: an `EventStream<Event = Release>` (hence an
/// [`OpenLoopSource`](crate::OpenLoopSource)).
///
/// Releases come in (time, copy, file line) order. Runtime ids are `"<copy>/<line id>"`
/// (unit id identical), `counted` = time in the window, `streaming = true`, `thread`/`model`
/// absent.
///
/// The file was validated by [`RequestFile::open`]; an I/O or parse error while streaming (the
/// file changed underneath) panics.
pub struct RequestSource {
    path: PathBuf,
    b_in: u32,
    window: Window,
    shared: Option<Arc<SharedNs>>,
    offsets: Vec<f64>,
    segments: Vec<Segment>,
    queue: BTreeMap<Key, ()>,
}

impl RequestSource {
    /// Builds the composed stream. `rep_seed` keys the splice offsets (§0.5).
    pub fn new(
        file: &RequestFile,
        composition: &RequestComposition,
        rep_seed: u64,
        window: Window,
    ) -> Result<Self, CoreError> {
        let meta = &file.meta;
        let mut segments = Vec::new();
        let mut offsets = Vec::new();
        let mut shared = None;
        match composition {
            RequestComposition::Replay => {
                offsets.push(0.0);
                segments.push(Segment::new(
                    0,
                    namespace(&meta.source, 0, ""),
                    0.0,
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                ));
            }
            RequestComposition::Splice {
                copies,
                random_offset,
                ns_mode,
            } => {
                let d = meta.duration_s;
                if !(d.is_finite() && d > 0.0) {
                    return Err(CoreError::invalid(
                        "duration_s",
                        "splice needs a positive meta.duration_s",
                    ));
                }
                if file.max_arrival_s > d {
                    return Err(CoreError::invalid(
                        "duration_s",
                        format!("arrival {} exceeds meta.duration_s {d}", file.max_arrival_s),
                    ));
                }
                if *copies == 0 {
                    return Err(CoreError::invalid("copies", "must be >= 1"));
                }
                if let NsMode::SharedPrefixIds(ids) = ns_mode {
                    shared = Some(Arc::new(SharedNs {
                        ns: namespace(&meta.source, 0, ""),
                        ids: ids.clone(),
                    }));
                }
                for c in 0..*copies {
                    let o = if *random_offset {
                        keyed_uniform(rep_seed, &[KeyPart::S("splice"), KeyPart::U(c as u64)]) * d
                    } else {
                        0.0
                    };
                    offsets.push(o);
                    let base = c as f64 * d;
                    let ns = namespace(&meta.source, c as u64, "");
                    segments.push(Segment::new(c, ns, base - o, o, f64::INFINITY, base));
                    if o > 0.0 {
                        let s = base + d - o;
                        segments.push(Segment::new(c, ns, s, f64::NEG_INFINITY, o, s));
                    }
                }
            }
        }
        let mut src = RequestSource {
            path: file.path.clone(),
            b_in: meta.block_size,
            window,
            shared,
            offsets,
            segments,
            queue: BTreeMap::new(),
        };
        for (i, s) in src.segments.iter().enumerate() {
            src.queue.insert((TimeKey(s.t_lb), s.copy, 0, i), ());
        }
        src.settle();
        Ok(src)
    }

    /// Splice offsets o_c in seconds (one per copy; `[0.0]` for replay), for the manifest.
    pub fn offsets(&self) -> &[f64] {
        &self.offsets
    }

    /// Opens unopened segments until the queue head is a real release (or the queue is empty).
    fn settle(&mut self) {
        while let Some((&key, _)) = self.queue.first_key_value() {
            let i = key.3;
            if self.segments[i].opened {
                return;
            }
            self.queue.remove(&key);
            let seg = &mut self.segments[i];
            seg.opened = true;
            seg.lines = Some(Lines::open(&self.path).unwrap_or_else(|e| panic!("{e}")));
            self.advance(i);
        }
    }

    /// Reads segment `i`'s next release into its head and queues it.
    fn advance(&mut self, i: usize) {
        let (b_in, window) = (self.b_in, self.window);
        let shared = self.shared.clone();
        let seg = &mut self.segments[i];
        seg.head = None;
        let Some(lines) = seg.lines.as_mut() else {
            return;
        };
        loop {
            let next = lines.next_line().unwrap_or_else(|e| panic!("{e}"));
            let Some((line, text)) = next else {
                seg.lines = None;
                return;
            };
            let r: RequestRecord = serde_json::from_str(text).unwrap_or_else(|e| {
                panic!("{}: {e} (file changed after validation?)", lines.here())
            });
            if r.arrival_s < seg.lo {
                continue;
            }
            if r.arrival_s >= seg.hi {
                seg.lines = None;
                return;
            }
            let t = r.arrival_s + seg.shift;
            let mut blocks = BlockPath::request(Arc::from(r.blocks), b_in);
            if let Some(s) = &shared {
                blocks = blocks.with_shared_ns(s.clone());
            }
            let rel = Release {
                id: RequestId::new(seg.copy as u64, &r.id),
                unit: UnitId::new(seg.copy as u64, &r.id),
                thread: None,
                t,
                input_tokens: r.input_tokens,
                output_tokens: r.output_tokens,
                model: None,
                streaming: true,
                blocks,
                ns: seg.ns,
                counted: window.contains(t),
            };
            self.queue.insert((TimeKey(t), seg.copy, line, i), ());
            seg.head = Some((line, rel));
            return;
        }
    }
}

impl Segment {
    fn new(copy: u32, ns: u64, shift: f64, lo: f64, hi: f64, t_lb: f64) -> Self {
        Segment {
            copy,
            ns,
            shift,
            lo,
            hi,
            t_lb,
            lines: None,
            opened: false,
            head: None,
        }
    }
}

impl EventStream for RequestSource {
    type Event = Release;

    fn peek_time(&self) -> Option<Time> {
        self.queue.first_key_value().map(|(k, _)| k.0 .0)
    }

    fn next(&mut self) -> Option<Release> {
        let (key, ()) = self.queue.pop_first()?;
        let i = key.3;
        let (_, rel) = self.segments[i]
            .head
            .take()
            .expect("queued segment has a head");
        self.advance(i);
        self.settle();
        Some(rel)
    }
}
