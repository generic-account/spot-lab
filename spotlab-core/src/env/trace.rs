//! `TraceReplay`: replays `env.pool_events.v2` files (schemas §2.1).
//!
//! * Each file is read with its `<name>.meta.json` sidecar (schema checked, unknown fields
//!   ignored).
//! * A per-file `pool_map` (experiment `[environment].process.pool_map`) renames pools. Keys are
//!   either a pool as written in the file's events (`"p3.2xlarge|us-east-2a|spot"`) or a trace
//!   source pool from the meta `pool_map` (`"skypilot:p3.2xlarge|us-east-2a"`), whose meta target
//!   is then replaced. Unmapped pools keep their file value.
//! * A run may map at most one file onto each simulated pool (event ids are only unique within a
//!   file); violating this is an error.
//! * Events are dispatched in (t, event_id, pool) order; `t_s < 0` is clamped to 0.
//! * Declared hazard: the meta `realized_hazard_per_instance_day` (reference fleet of
//!   N = m_target) for every simulated pool of the file; `None` when absent (capacity series).
//!
//! `.jsonl.zst` is not supported in spotlab-core (no zstd dependency); decompress first.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::CoreError;
use crate::traits::{EnvironmentProcess, EventStream};
use crate::types::{PoolEvent, PoolKey, Time};

pub const POOL_EVENTS_SCHEMA: &str = "env.pool_events.v2";

/// Conversion block of the meta.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Conversion {
    #[serde(default)]
    pub semantics: Option<String>,
    #[serde(default)]
    pub binning: Option<String>,
    #[serde(default)]
    pub m_target: Option<u32>,
}

/// `<name>.meta.json` of a pool-events file. Unknown fields are ignored.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PoolEventsMeta {
    pub schema: String,
    #[serde(default)]
    pub source: Option<serde_json::Value>,
    #[serde(default)]
    pub time_shift_s: Option<f64>,
    #[serde(default)]
    pub conversion: Option<Conversion>,
    #[serde(default)]
    pub pool_map: BTreeMap<String, String>,
    #[serde(default)]
    pub capacity_scale: Option<f64>,
    #[serde(default)]
    pub duration_s: Option<f64>,
    #[serde(default)]
    pub clamped: Option<u64>,
    #[serde(default)]
    pub realized_hazard_per_instance_day: Option<f64>,
}

/// One pool-events file with its meta.
#[derive(Clone, Debug, PartialEq)]
pub struct TraceFile {
    pub meta: PoolEventsMeta,
    /// In file order.
    pub events: Vec<PoolEvent>,
}

/// `foo.jsonl` → `foo.meta.json`.
pub fn meta_path_for(jsonl: &Path) -> PathBuf {
    let s = jsonl.to_string_lossy();
    let base = s
        .strip_suffix(".jsonl.zst")
        .or_else(|| s.strip_suffix(".jsonl"))
        .unwrap_or(&s);
    PathBuf::from(format!("{base}.meta.json"))
}

fn read(path: &Path) -> Result<String, CoreError> {
    std::fs::read_to_string(path).map_err(|source| CoreError::Io {
        path: path.to_owned(),
        source,
    })
}

impl TraceFile {
    pub fn from_strs(jsonl: &str, meta_json: &str) -> Result<Self, CoreError> {
        let meta: PoolEventsMeta = serde_json::from_str(meta_json)
            .map_err(|e| CoreError::parse("env.pool_events.v2 meta", "", e.to_string()))?;
        if meta.schema != POOL_EVENTS_SCHEMA {
            return Err(CoreError::Schema {
                expected: POOL_EVENTS_SCHEMA,
                found: meta.schema,
            });
        }
        let mut events = Vec::new();
        for (i, line) in jsonl.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let ev: PoolEvent = serde_json::from_str(line).map_err(|e| {
                CoreError::parse(
                    "env.pool_events.v2 line",
                    line,
                    format!("line {}: {e}", i + 1),
                )
            })?;
            events.push(ev);
        }
        let mut seen = BTreeSet::new();
        for e in &events {
            if !seen.insert((e.pool.clone(), e.id)) {
                return Err(CoreError::invalid(
                    "event_id",
                    format!("duplicate event id {} in pool {}", e.id, e.pool),
                ));
            }
        }
        Ok(TraceFile { meta, events })
    }

    pub fn load(jsonl: &Path) -> Result<Self, CoreError> {
        if jsonl.to_string_lossy().ends_with(".zst") {
            return Err(CoreError::invalid(
                "trace file",
                format!(
                    "{}: .jsonl.zst is not supported in spotlab-core",
                    jsonl.display()
                ),
            ));
        }
        Self::from_strs(&read(jsonl)?, &read(&meta_path_for(jsonl))?)
    }
}

/// Replay of one or more pool-events files.
#[derive(Clone, Debug)]
pub struct TraceReplay {
    events: Vec<PoolEvent>,
    pos: usize,
    hazard: BTreeMap<PoolKey, f64>,
    pools: BTreeSet<PoolKey>,
}

impl TraceReplay {
    /// Replay `files`, each with its own `pool_map` (see module docs).
    pub fn new(files: Vec<(TraceFile, BTreeMap<String, PoolKey>)>) -> Result<Self, CoreError> {
        let mut owner: BTreeMap<PoolKey, usize> = BTreeMap::new();
        let mut events = Vec::new();
        let mut hazard = BTreeMap::new();
        for (fi, (file, map)) in files.into_iter().enumerate() {
            // Resolve source-pool keys into file-pool keys.
            let mut by_file_pool: BTreeMap<String, PoolKey> = BTreeMap::new();
            for (k, v) in &map {
                match file.meta.pool_map.get(k) {
                    Some(target) => {
                        by_file_pool.insert(target.clone(), v.clone());
                    }
                    None => {
                        by_file_pool.insert(k.clone(), v.clone());
                    }
                }
            }
            let mut file_pools = BTreeSet::new();
            for mut e in file.events {
                if let Some(p) = by_file_pool.get(&e.pool.to_string()) {
                    e.pool = p.clone();
                }
                if e.t < 0.0 {
                    e.t = 0.0;
                }
                file_pools.insert(e.pool.clone());
                events.push(e);
            }
            for p in &file_pools {
                if let Some(other) = owner.insert(p.clone(), fi) {
                    if other != fi {
                        return Err(CoreError::invalid(
                            "pool_map",
                            format!("files {other} and {fi} both map onto simulated pool {p}"),
                        ));
                    }
                }
                if let Some(h) = file.meta.realized_hazard_per_instance_day {
                    hazard.insert(p.clone(), h);
                }
            }
        }
        Ok(Self::from_events_unchecked(events, hazard))
    }

    /// Load files by path (`<name>.meta.json` next to each).
    pub fn from_paths(files: &[(PathBuf, BTreeMap<String, PoolKey>)]) -> Result<Self, CoreError> {
        let loaded = files
            .iter()
            .map(|(p, m)| Ok((TraceFile::load(p)?, m.clone())))
            .collect::<Result<Vec<_>, CoreError>>()?;
        Self::new(loaded)
    }

    /// Replay an in-memory event list with the given declared hazards.
    pub fn from_events(events: Vec<PoolEvent>, hazard: BTreeMap<PoolKey, f64>) -> Self {
        Self::from_events_unchecked(events, hazard)
    }

    fn from_events_unchecked(mut events: Vec<PoolEvent>, hazard: BTreeMap<PoolKey, f64>) -> Self {
        events.sort_by(|a, b| {
            a.t.total_cmp(&b.t)
                .then(a.id.cmp(&b.id))
                .then_with(|| a.pool.cmp(&b.pool))
        });
        let pools = events.iter().map(|e| e.pool.clone()).collect();
        TraceReplay {
            events,
            pos: 0,
            hazard,
            pools,
        }
    }

    /// All events in dispatch order.
    pub fn events(&self) -> &[PoolEvent] {
        &self.events
    }

    /// Simulated pools that receive events.
    pub fn pools(&self) -> &BTreeSet<PoolKey> {
        &self.pools
    }
}

impl EventStream for TraceReplay {
    type Event = PoolEvent;

    fn peek_time(&self) -> Option<Time> {
        self.events.get(self.pos).map(|e| e.t)
    }

    fn next(&mut self) -> Option<PoolEvent> {
        let e = self.events.get(self.pos).cloned();
        if e.is_some() {
            self.pos += 1;
        }
        e
    }
}

impl EnvironmentProcess for TraceReplay {
    fn declared_hazard_per_instance_day(&self, pool: &PoolKey) -> Option<f64> {
        self.hazard.get(pool).copied()
    }
}
