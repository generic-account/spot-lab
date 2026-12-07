//! Run outputs (docs/design/outputs.md §8; schemas §6.7; `outputs.v3`, convergence.md §2(g)):
//! level invariance, determinism, the §2.4 time-series conservation invariants,
//! `requests.parquet` vs the legacy JSON, and the v3 replica outputs of width-1 runs.
//!
//! Runs the golden fixtures (`tests/golden/fixtures/*.toml`, small and fast) both with the real
//! binary and in process. Run with `cargo test -p spotlab outputs_`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use arrow_array::{Array, ArrayRef, BooleanArray, RecordBatch, StringArray};
use arrow_schema::DataType;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::Value;
use spotlab::driver::build::{build_driver, load_pricers};
use spotlab::driver::config::RunConfig;
use spotlab::driver::observe::Level;
use spotlab::driver::record::Artifacts;
use spotlab::driver::Driver;

/// Fixtures covering: replay, kills mid-pass with drain and notice, both migration modes,
/// jit_hybrid, P/D hand-offs, closed-loop sessions, DP attention, speculative decoding, KV
/// preemption, and an event-conditioned window.
const FIXTURES: &[&str] = &[
    "replay",
    "drain",
    "drain_notice",
    "overprovision_fallback",
    "migrate_all_stop_and_copy",
    "migrate_all_two_phase",
    "jit_hybrid",
    "pd",
    "sessions",
    "dp_attention",
    "spec_decode",
    "kv_preemption",
    "event_conditioned",
];

const LEVELS: [(&str, Level); 3] =
    [("minimal", Level::Minimal), ("standard", Level::Standard), ("full", Level::Full)];

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

fn fixture_rel(name: &str) -> String {
    format!("spotlab/tests/golden/fixtures/{name}.toml")
}

fn tmp(tag: &str) -> PathBuf {
    // Unique per call: parallel tests write the same fixture at the same level.
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("spotlab-outputs-{}-{n}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The real binary at `level` (`None`: no flag) into `out`.
fn run_bin(name: &str, level: Option<&str>, out: &Path) {
    let mut c = Command::new(env!("CARGO_BIN_EXE_spotlab-run"));
    c.current_dir(repo());
    if let Some(l) = level {
        c.args(["--outputs", l]);
    }
    let o = c.arg(fixture_rel(name)).arg(out).output().unwrap();
    assert!(o.status.success(), "{name}: {}", String::from_utf8_lossy(&o.stderr));
}

/// In-process run at `level` with the ordering trace on (as `spotlab-run`, which also records
/// hand-offs at `full`).
fn run_inproc(name: &str, level: Level) -> Driver {
    let text = std::fs::read_to_string(repo().join(fixture_rel(name))).unwrap();
    let cfg = RunConfig::from_toml_str(&text).unwrap();
    let (pricers, _) = load_pricers(&cfg, &repo()).unwrap();
    let (mut d, _) = build_driver(&cfg, &repo(), &pricers).unwrap();
    d.set_outputs_level(level);
    if level == Level::Full {
        d.set_record_handoffs(true);
    }
    d.set_trace(true);
    d.run().unwrap().driver
}

// ------------------------------------------------------------------------------- parquet

struct Tab {
    batch: RecordBatch,
}

impl Tab {
    fn read(p: &Path) -> Tab {
        let f = std::fs::File::open(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        // One batch per file (the default batch is 1,024 rows; fixtures stay far below this).
        let r = ParquetRecordBatchReaderBuilder::try_new(f).unwrap().with_batch_size(1 << 20).build().unwrap();
        let batches: Vec<RecordBatch> = r.map(|b| b.unwrap()).collect();
        let schema = batches.first().map(|b| b.schema());
        let batch = match schema {
            Some(s) => arrow_select_concat(&s, &batches),
            None => {
                let f = std::fs::File::open(p).unwrap();
                let b = ParquetRecordBatchReaderBuilder::try_new(f).unwrap();
                RecordBatch::new_empty(b.schema().clone())
            }
        };
        Tab { batch }
    }
    fn len(&self) -> usize {
        self.batch.num_rows()
    }
    fn col(&self, n: &str) -> &ArrayRef {
        self.batch.column_by_name(n).unwrap_or_else(|| panic!("no column {n}"))
    }
    /// A numeric column as f64 (null → NaN).
    fn num(&self, n: &str) -> Vec<f64> {
        use arrow_array::cast::AsArray;
        use arrow_array::types::*;
        let a = self.col(n);
        macro_rules! conv {
            ($t:ty) => {
                a.as_primitive::<$t>().iter().map(|x| x.map_or(f64::NAN, |v| v as f64)).collect()
            };
        }
        match a.data_type() {
            DataType::UInt8 => conv!(UInt8Type),
            DataType::UInt16 => conv!(UInt16Type),
            DataType::UInt32 => conv!(UInt32Type),
            DataType::UInt64 => conv!(UInt64Type),
            DataType::Float32 => conv!(Float32Type),
            DataType::Float64 => conv!(Float64Type),
            t => panic!("{n}: not numeric ({t})"),
        }
    }
    fn sum(&self, n: &str) -> f64 {
        self.num(n).iter().filter(|x| !x.is_nan()).sum()
    }
    fn str(&self, n: &str) -> Vec<Option<String>> {
        let a = self.col(n).as_any().downcast_ref::<StringArray>().unwrap();
        a.iter().map(|x| x.map(str::to_string)).collect()
    }
    fn boolean(&self, n: &str) -> Vec<bool> {
        let a = self.col(n).as_any().downcast_ref::<BooleanArray>().unwrap();
        a.iter().map(|x| x.unwrap()).collect()
    }
}

/// Concatenates record batches column by column (all share `schema`).
fn arrow_select_concat(schema: &arrow_schema::SchemaRef, bs: &[RecordBatch]) -> RecordBatch {
    if bs.len() == 1 {
        return bs[0].clone();
    }
    // `read` asks for one batch of up to 2^20 rows; the fixtures never need more.
    panic!("{} batches for schema {schema:?}: extend the test reader", bs.len());
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs()).max(1.0)
}

// ------------------------------------------------------------------------------- tests

/// At every level the trace, the core files, `manifest.json` and `actions.parquet` are
/// byte-equal; so are the legacy JSON artifacts.
#[test]
fn outputs_level_invariance() {
    for name in ["replay", "drain_notice", "migrate_all_two_phase", "pd", "sessions", "dp_attention"] {
        let traces: Vec<Vec<String>> = LEVELS.iter().map(|&(_, l)| run_inproc(name, l).trace).collect();
        assert!(!traces[0].is_empty());
        assert!(traces.iter().all(|t| *t == traces[0]), "{name}: trace differs between levels");
        let dirs: Vec<PathBuf> = LEVELS
            .iter()
            .map(|&(l, _)| {
                let d = tmp(&format!("inv-{name}-{l}"));
                run_bin(name, Some(l), &d);
                d
            })
            .collect();
        let core = [
            "summary.json",
            "instances.jsonl",
            "instance_events.jsonl",
            "manifest.json",
            "run.toml",
            "actions.parquet",
            "replica_events.parquet",
            "requests.jsonl.zst",
            "sessions.jsonl.zst",
            "flows.jsonl.zst",
        ];
        for f in core {
            let b: Vec<Option<Vec<u8>>> = dirs.iter().map(|d| std::fs::read(d.join(f)).ok()).collect();
            if f.ends_with(".zst") && name == "pd" && f.starts_with("flows") {
                // `full` records P/D hand-offs; with legacy `flows = "full"` they were already on.
                let cfg = std::fs::read_to_string(repo().join(fixture_rel(name))).unwrap();
                if !cfg.contains("flows = \"full\"") {
                    continue;
                }
            }
            assert!(b.iter().all(|x| *x == b[0]), "{name}: {f} differs between levels");
            if !f.ends_with(".zst") {
                assert!(b[0].is_some(), "{name}: {f} missing");
            }
        }
        // Tables per level (schemas §6.7.1).
        let has = |d: &Path, f: &str| d.join(f).exists();
        assert!(!has(&dirs[0], "requests.parquet") && !has(&dirs[0], "ts_replica.parquet"));
        assert!(has(&dirs[1], "requests.parquet") && has(&dirs[1], "ts_replica.parquet"));
        assert!(!has(&dirs[1], "flows.parquet") && has(&dirs[2], "flows.parquet"));
        assert_eq!(has(&dirs[1], "sessions.parquet"), name == "sessions");
        for d in &dirs {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}

/// Two runs at the same level give byte-identical Parquet and `outputs.json`; no flag means
/// `standard`.
#[test]
fn outputs_deterministic() {
    for name in ["drain_notice", "migrate_all_stop_and_copy", "pd", "sessions"] {
        let a = tmp(&format!("det-{name}-a"));
        let b = tmp(&format!("det-{name}-b"));
        run_bin(name, Some("standard"), &a);
        run_bin(name, None, &b);
        let mut n = 0;
        for e in std::fs::read_dir(&a).unwrap() {
            let f = e.unwrap().file_name().into_string().unwrap();
            if f.ends_with(".parquet") || f == "outputs.json" {
                n += 1;
                assert_eq!(
                    std::fs::read(a.join(&f)).unwrap(),
                    std::fs::read(b.join(&f)).unwrap(),
                    "{name}: {f} differs between runs"
                );
            }
        }
        assert!(n >= 6, "{name}: {n} output files");
        let o: Value = serde_json::from_slice(&std::fs::read(b.join("outputs.json")).unwrap()).unwrap();
        assert_eq!(o["level"], "standard");
        let _ = std::fs::remove_dir_all(&a);
        let _ = std::fs::remove_dir_all(&b);
    }
}

/// `--outputs` is rejected with `--mode ff` and for unknown levels (exit 2).
#[test]
fn outputs_cli_errors() {
    let bin = env!("CARGO_BIN_EXE_spotlab-run");
    let o = Command::new(bin).args(["--mode", "ff", "--outputs", "full", "x.toml", "out"]).output().unwrap();
    assert_eq!(o.status.code(), Some(2));
    let o = Command::new(bin).args(["--outputs", "huge", "x.toml", "out"]).output().unwrap();
    assert_eq!(o.status.code(), Some(2));
}

struct Run {
    d: Driver,
    art: Artifacts,
    dir: PathBuf,
}

fn run_written(name: &str, level: Level) -> Run {
    let d = run_inproc(name, level);
    let dir = tmp(&format!("w-{name}-{}", level.as_str()));
    d.write_outputs(&dir, "test").unwrap();
    let art = d.artifacts_with(true, true);
    Run { d, art, dir }
}

/// §2.4 invariants on every fixture (kills mid-pass, migrations, P/D, an event-conditioned
/// window), at `full` (1 s intervals) and `minimal` (60 s).
#[test]
fn outputs_ts_conservation() {
    for name in FIXTURES {
        for level in [Level::Full, Level::Minimal] {
            let Run { d, art, dir } = run_written(name, level);
            let s = &art.summary;
            let ctx = format!("{name}@{}", level.as_str());
            let fleet = Tab::read(&dir.join("ts_fleet.parquet"));
            let role = Tab::read(&dir.join("ts_role.parquet"));
            // Grid: contiguous, starts at 0, ends at sim_end, cuts at t_warm and t_end.
            let (lo, hi) = (fleet.num("t_lo"), fleet.num("t_hi"));
            assert_eq!(lo[0], 0.0, "{ctx}");
            for k in 1..lo.len() {
                assert_eq!(lo[k], hi[k - 1], "{ctx}: grid gap");
            }
            let sim_end = d.observer().sim_end.unwrap();
            assert_eq!(*hi.last().unwrap(), sim_end, "{ctx}: last t_hi");
            let (tw, te) = (s["window"][0].as_f64().unwrap(), s["window"][1].as_f64().unwrap());
            for t in [tw, te] {
                if t > 0.0 && t < sim_end {
                    assert!(lo.contains(&t), "{ctx}: {t} is not a boundary");
                }
            }
            // Completions.
            let completed = art.requests.iter().filter(|r| r["status"] == "completed").count();
            assert_eq!(fleet.sum("completions") as usize, completed, "{ctx}: completions");
            assert_eq!(fleet.sum("arrivals") as usize, art.requests.len(), "{ctx}: arrivals");
            // Work: Σ role output tokens ≥ Σ delivered.
            let delivered: f64 =
                art.requests.iter().map(|r| r["output_tokens_delivered"].as_f64().unwrap()).sum();
            assert!(role.sum("output_tokens") >= delivered, "{ctx}: output tokens < delivered");
            // Cost: Σ in-window categories = the window bill (per category), and with
            // transfer_usd = bill.total.
            let in_w = fleet.boolean("in_window");
            let transfer: f64 =
                fleet.num("transfer_usd").iter().zip(&in_w).filter(|x| *x.1).map(|x| x.0).sum();
            let rlo = role.num("t_lo");
            let rhi = role.num("t_hi");
            let rin: Vec<bool> = rlo.iter().zip(&rhi).map(|(&a, &b)| tw <= a && b <= te).collect();
            let rsum = |c: &str| -> f64 { role.num(c).iter().zip(&rin).filter(|x| *x.1).map(|x| x.0).sum() };
            for c in ["serving", "idle", "standby", "startup", "noticed", "refunded"] {
                let want = s["bill"][c].as_f64().unwrap();
                assert!(close(rsum(&format!("cost_{c}_usd")), want, 1e-9), "{ctx}: cost {c}");
            }
            let total = rsum("cost_total_usd") + transfer;
            assert!(close(total, s["bill"]["total"].as_f64().unwrap(), 1e-9), "{ctx}: bill.total");
            assert!(close(transfer, s["bill"]["transfer"].as_f64().unwrap(), 1e-9), "{ctx}: transfer");
            // NIC seconds = flows_by_class (Δ of cumulative class stats).
            for c in ["handoff", "rec", "wl", "offload"] {
                let want = s["flows_by_class"][c]["nic_seconds"].as_f64().unwrap_or(0.0);
                assert!(close(fleet.sum(&format!("nic_s_{c}")), want, 1e-5), "{ctx}: nic {c}");
            }
            // Passes and busy time.
            let o = d.observer();
            assert!(close(role.sum("busy_s"), o.pass_time, 1e-9), "{ctx}: role busy");
            if level != Level::Minimal {
                let rep = Tab::read(&dir.join("ts_replica.parquet"));
                assert_eq!(rep.sum("iters") as u64, o.passes_seen, "{ctx}: iters");
                assert!(close(rep.sum("busy_s"), o.pass_time, 1e-5), "{ctx}: replica busy");
                assert_eq!(rep.sum("output_tokens"), role.sum("output_tokens"), "{ctx}: tokens");
                assert_eq!(rep.sum("prefill_tokens"), role.sum("prefill_tokens"), "{ctx}: prefill");
                let (a, b, busy) = (rep.num("t_lo"), rep.num("t_hi"), rep.num("busy_s"));
                for k in 0..rep.len() {
                    assert!(busy[k] <= (b[k] - a[k]) as f32 as f64 + 1e-6, "{ctx}: busy > dt");
                }
            }
            // Committed tokens: every commit is a scheduled output token.
            let committed = fleet.sum("committed_tokens");
            assert!(committed > 0.0 && committed <= role.sum("output_tokens"), "{ctx}: committed");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

/// `requests.parquet` columns equal the legacy JSON after the f32 cast; `slo_fail == 0` iff
/// `slo_ok`.
#[test]
fn outputs_requests_parquet_matches_json() {
    for name in FIXTURES {
        let Run { art, dir, .. } = run_written(name, Level::Standard);
        let t = Tab::read(&dir.join("requests.parquet"));
        assert_eq!(t.len(), art.requests.len(), "{name}: rows");
        let by_id: BTreeMap<String, &Value> =
            art.requests.iter().map(|r| (r["id"].as_str().unwrap().to_string(), r)).collect();
        let copy = t.num("copy");
        let req_id = t.str("req_id");
        let mut prev: Option<(u64, String)> = None;
        for k in 0..t.len() {
            let key = (copy[k] as u64, req_id[k].clone().unwrap());
            if let Some(p) = &prev {
                assert!(
                    (p.0, p.1.as_bytes()) < (key.0, key.1.as_bytes()),
                    "{name}: row order"
                );
            }
            prev = Some(key.clone());
            let j = by_id[&format!("{}/{}", key.0, key.1)];
            let ctx = format!("{name} {}/{}", key.0, key.1);
            assert_eq!(t.str("status")[k].as_deref(), j["status"].as_str(), "{ctx}: status");
            assert_eq!(t.str("recovery_path")[k].as_deref(), j["recovery_path"].as_str(), "{ctx}: path");
            if j["status"] == "rejected" {
                // Never reached a replica: no scheduling times, no location (schemas §6.7.2).
                for c in ["first_sched_s", "sched_s", "ttft_s", "worker", "instance"] {
                    assert!(t.num(c)[k].is_nan(), "{ctx}: rejected {c} not null");
                }
            }
            for (pc, jc) in [
                ("attempts", "attempts"),
                ("input_tokens", "input_tokens"),
                ("delivered_tokens", "output_tokens_delivered"),
            ] {
                assert_eq!(t.num(pc)[k], j[jc].as_f64().unwrap(), "{ctx}: {pc}");
            }
            for c in ["ttft_s", "tpot_s", "e2e_s", "max_gap_s"] {
                let p = t.num(c)[k];
                match j[c].as_f64() {
                    Some(v) => assert_eq!(p, v as f32 as f64, "{ctx}: {c}"),
                    None => assert!(p.is_nan(), "{ctx}: {c} should be null"),
                }
            }
            assert_eq!(t.num("release_s")[k], j["release_s"].as_f64().unwrap(), "{ctx}: release");
            if let Some(ok) = j["slo_ok_by_L"].as_object() {
                for (l, v) in ok {
                    let f = t.num(&format!("slo_fail_{l}"))[k];
                    assert_eq!(f == 0.0, v.as_bool().unwrap(), "{ctx}: slo_fail_{l}");
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// `outputs.v3` on width-1 runs (convergence.md §2(g)): the schema, `replica_events.parquet` at
/// every level, `summary.replicas` for every role (no `summary.pp`), and per-member
/// `ts_replica.v2` columns (one member, slot 0, a replica id per worker).
#[test]
fn outputs_v3_width_one() {
    for name in ["replay", "pd"] {
        for level in [Level::Minimal, Level::Standard] {
            let Run { art, dir, .. } = run_written(name, level);
            let ctx = format!("{name}@{}", level.as_str());
            let o: Value = serde_json::from_slice(&std::fs::read(dir.join("outputs.json")).unwrap()).unwrap();
            assert_eq!(o["schema"], "outputs.v3", "{ctx}");
            assert_eq!(o["files"]["replica_events.parquet"]["schema"], "replica_events.v1", "{ctx}");
            Tab::read(&dir.join("replica_events.parquet"));
            let roles: Vec<&str> = o["roles"].as_array().unwrap().iter().map(|r| r.as_str().unwrap()).collect();
            let reps = art.summary["replicas"].as_object().unwrap_or_else(|| panic!("{ctx}: no summary.replicas"));
            let mut have: Vec<&str> = reps.keys().map(String::as_str).collect();
            let mut want = roles.clone();
            have.sort();
            want.sort();
            assert_eq!(have, want, "{ctx}");
            for (role, r) in reps {
                assert_eq!(r["planned_width"], 1, "{ctx}: {role}");
            }
            assert!(art.summary.get("pp").is_none(), "{ctx}");
            assert!(art.summary.get("detection").is_none(), "{ctx}: no role delays detection");
            if level == Level::Standard {
                assert_eq!(o["files"]["ts_replica.parquet"]["schema"], "ts_replica.v2", "{ctx}");
                let ts = Tab::read(&dir.join("ts_replica.parquet"));
                assert!(ts.len() > 0, "{ctx}");
                assert!(ts.num("member_slot").iter().all(|&s| s == 0.0), "{ctx}: width-1 members are slot 0");
                let (w, id) = (ts.num("worker"), ts.num("replica_id"));
                let mut by_worker = BTreeMap::new();
                for (w, id) in w.iter().zip(&id) {
                    assert_eq!(*by_worker.entry(*w as u64).or_insert(*id), *id, "{ctx}: one replica per worker");
                }
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
