//! Workload sources (schemas §1, §5 `[workload]`, §7; arch §5.1).
//!
//! - [`request`]: open-loop request form (`workload.request.v2`) as an
//!   [`EventStream<Event = Release>`](crate::EventStream), with the `replay` and `splice`
//!   compositions merged lazily in (time, copy, file line) order.
//! - [`session`]: closed-loop session form (`workload.session.v2`) as a
//!   [`SessionSource`](crate::SessionSource), with the `sessions` composition (Poisson session
//!   starts, sessions drawn with replacement) and a test-only replay mode; plus the
//!   `rate = "calibrate"` helper.
//!
//! Shared pieces here: the sidecar [`Meta`], the counted [`Window`], the runtime hash
//! [`namespace`] (§1.4) and a line reader for `.jsonl` / `.jsonl.zst` (pure-Rust zstd).

use std::cmp::Ordering;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

use serde::de::{IgnoredAny, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};

use crate::error::CoreError;
use crate::keyhash::{key_hash, KeyPart};
use crate::types::Time;

pub mod request;
pub mod session;

pub use request::{NsMode, RequestComposition, RequestFile, RequestSource};
pub use session::{
    calibrated_session_rate, OfferedTokens, SessionComposition, SessionFile, SessionFormSource,
    SessionRecord, SessionStatus, CHURN_REFILLS_PER_SLOT,
};

/// Schema string of the request form (§1.2).
pub const REQUEST_SCHEMA: &str = "workload.request.v2";
/// Schema string of the session form (§1.3).
pub const SESSION_SCHEMA: &str = "workload.session.v2";

/// Counted-arrival window `[t_warm, t_end)` (arch §6.2). `t_end` may be `f64::INFINITY`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    pub t_warm: Time,
    pub t_end: Time,
}

impl Window {
    pub fn new(t_warm: Time, t_end: Time) -> Self {
        Window { t_warm, t_end }
    }

    /// Everything counts.
    pub fn all() -> Self {
        Window {
            t_warm: f64::NEG_INFINITY,
            t_end: f64::INFINITY,
        }
    }

    pub fn contains(&self, t: Time) -> bool {
        t >= self.t_warm && t < self.t_end
    }
}

/// The sidecar fields the sources use (§1.1); unknown fields are ignored.
#[derive(Clone, Debug, Deserialize)]
pub struct Meta {
    pub schema: String,
    pub source: String,
    /// Optional provenance for the failure-free manifest.
    #[serde(skip)]
    pub source_version: Option<String>,
    pub block_size: u32,
    #[serde(default = "default_hash_scope")]
    pub hash_scope: String,
    pub max_context: u64,
    #[serde(default)]
    pub context_policy: Option<String>,
    #[serde(default)]
    pub duration_s: f64,
}

fn default_hash_scope() -> String {
    "global".into()
}

impl Meta {
    /// `hash_scope = "session"` (namespaces include the session's `hash_ns_key`).
    pub fn session_scoped(&self) -> bool {
        self.hash_scope == "session"
    }
}

/// Sidecar path of a data file: `x.jsonl` / `x.jsonl.zst` → `x.meta.json`.
pub fn meta_path(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    // Apply the legacy suffix rule to the filename only. Identity hashing applies it
    // to the full path, which differs for e.g. a trailing slash or a non-UTF-8 filename.
    path.with_file_name(crate::env::trace::meta_path_for(Path::new(name)))
}

struct SourceVersion(Option<String>);

impl<'de> Deserialize<'de> for SourceVersion {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(field_identifier, rename_all = "snake_case")]
        enum Field {
            SourceVersion,
            #[serde(other)]
            Unknown,
        }

        struct SourceVersionVisitor;

        impl<'de> Visitor<'de> for SourceVersionVisitor {
            type Value = SourceVersion;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a workload sidecar object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<SourceVersion, A::Error> {
                let mut version = None;
                while let Some(field) = map.next_key()? {
                    match field {
                        Field::SourceVersion => {
                            // The FF manifest uses the last value, and only strings are versions.
                            version = match map.next_value()? {
                                serde_json::Value::String(version) => Some(version),
                                _ => None,
                            };
                        }
                        Field::Unknown => {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                Ok(SourceVersion(version))
            }
        }

        deserializer.deserialize_map(SourceVersionVisitor)
    }
}

/// Reads and checks the sidecar of `path` (§0.3: exact major version, unknown fields ignored).
pub fn read_meta(path: &Path, expected: &'static str) -> Result<Meta, CoreError> {
    let mp = meta_path(path);
    let text = std::fs::read_to_string(&mp).map_err(|source| CoreError::Io {
        path: mp.clone(),
        source,
    })?;
    let mut meta: Meta = serde_json::from_str(&text)
        .map_err(|e| CoreError::invalid(mp.display().to_string(), e.to_string()))?;
    if meta.schema != expected {
        return Err(CoreError::Schema {
            expected,
            found: meta.schema,
        });
    }
    if meta.block_size == 0 {
        return Err(CoreError::invalid("block_size", "must be > 0"));
    }
    meta.source_version = serde_json::from_str::<SourceVersion>(&text)
        .ok()
        .and_then(|version| version.0);
    Ok(meta)
}

/// Runtime hash namespace (§1.4):
/// `key_hash(0, ["ns", meta.source, U(copy_or_draw_index), hash_ns_key_or_empty])`.
pub fn namespace(source: &str, copy_or_draw_index: u64, hash_ns_key_or_empty: &str) -> u64 {
    key_hash(
        0,
        &[
            KeyPart::S("ns"),
            KeyPart::S(source),
            KeyPart::U(copy_or_draw_index),
            KeyPart::S(hash_ns_key_or_empty),
        ],
    )
}

/// Total order on times (§0.1: `f64::total_cmp`), for ordered keys.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TimeKey(pub Time);

impl PartialEq for TimeKey {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for TimeKey {}
impl PartialOrd for TimeKey {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for TimeKey {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0)
    }
}

// ---- line reading ----------------------------------------------------------------------------

/// Largest zstd window accepted (the decoder allocates the frame's actual window, not this).
const MAX_ZSTD_WINDOW: u64 = 1 << 31;

/// Multi-frame zstd decoder over a file (pure Rust, `ruzstd`).
struct ZstdReader {
    source: BufReader<File>,
    dec: ruzstd::decoding::FrameDecoder,
}

impl ZstdReader {
    fn new(file: File) -> std::io::Result<Self> {
        let mut source = BufReader::with_capacity(1 << 16, file);
        let mut dec = ruzstd::decoding::FrameDecoder::new();
        dec.set_max_window_size(MAX_ZSTD_WINDOW);
        dec.init(&mut source).map_err(std::io::Error::other)?;
        Ok(ZstdReader { source, dec })
    }
}

impl Read for ZstdReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        use ruzstd::decoding::BlockDecodingStrategy;
        loop {
            if self.dec.can_collect() > 0 {
                return self.dec.read(buf);
            }
            if !self.dec.is_finished() {
                self.dec
                    .decode_blocks(&mut self.source, BlockDecodingStrategy::UptoBlocks(1))
                    .map_err(std::io::Error::other)?;
                continue;
            }
            // Frame done: continue with the next concatenated frame, if any.
            if self.source.fill_buf()?.is_empty() {
                return Ok(0);
            }
            self.dec
                .init(&mut self.source)
                .map_err(std::io::Error::other)?;
        }
    }
}

/// Opens `path` as buffered text lines; `.zst` files are decompressed on the fly.
pub(crate) fn open_lines(path: &Path) -> Result<Box<dyn BufRead + Send>, CoreError> {
    let io_err = |source| CoreError::Io {
        path: path.to_owned(),
        source,
    };
    let file = File::open(path).map_err(io_err)?;
    if path.extension().and_then(|e| e.to_str()) == Some("zst") {
        let z = ZstdReader::new(file).map_err(io_err)?;
        Ok(Box::new(BufReader::with_capacity(1 << 16, z)))
    } else {
        Ok(Box::new(BufReader::with_capacity(1 << 16, file)))
    }
}

/// Iterates non-empty lines as `(line index, text)`; the index counts non-empty lines from 0
/// (= "file line order" of §0.4 ties).
pub(crate) struct Lines {
    path: PathBuf,
    inner: Box<dyn BufRead + Send>,
    buf: String,
    next_index: u64,
    file_line: u64,
}

impl Lines {
    pub(crate) fn open(path: &Path) -> Result<Self, CoreError> {
        Ok(Lines {
            path: path.to_owned(),
            inner: open_lines(path)?,
            buf: String::new(),
            next_index: 0,
            file_line: 0,
        })
    }

    /// Next non-empty line (borrowed until the next call), or `None` at EOF.
    pub(crate) fn next_line(&mut self) -> Result<Option<(u64, &str)>, CoreError> {
        loop {
            self.buf.clear();
            let n = self
                .inner
                .read_line(&mut self.buf)
                .map_err(|source| CoreError::Io {
                    path: self.path.clone(),
                    source,
                })?;
            if n == 0 {
                return Ok(None);
            }
            self.file_line += 1;
            if self.buf.trim().is_empty() {
                continue;
            }
            let i = self.next_index;
            self.next_index += 1;
            return Ok(Some((i, self.buf.as_str())));
        }
    }

    /// `"<path>:<1-based physical line>"`, for error messages.
    pub(crate) fn here(&self) -> String {
        format!("{}:{}", self.path.display(), self.file_line)
    }
}
