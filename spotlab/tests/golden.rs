//! Golden traces and core artifacts (docs/design/outputs.md §8 "G-golden", WP G).
//!
//! The goldens under `spotlab/tests/golden/<fixture>/` were captured from `main` *before* the
//! run-outputs recorder landed (source commit in `golden/GOLDEN.json`). Every later build must
//! reproduce them semantically; the only accepted differences are the entries of [`ALLOWED`],
//! which starts empty and grows only with the documented outputs-v1 differences of §8.
//!
//! * `golden_reproduces` (default): runs each fixture with this build's `spotlab-run` and
//!   compares it with the goldens.
//! * `golden_capture` (`#[ignore]`, run once, by `tools/goldens/capture.sh`): rewrites the
//!   goldens. Refuses a dirty or unknown commit unless `GOLDEN_ALLOW_DIRTY=1`.
//!   `GOLDEN_ONLY=<name>` verifies and preserves the other fixtures and the collection anchor.
//!
//! Per fixture, the run uses the real binary, from the repo root (fixture paths are
//! repo-relative): `summary.json`, `instances.jsonl`, `instance_events.jsonl`, `manifest.json`
//! (stored without the volatile `commits` and `il_patches`), and the legacy
//! `requests` / `sessions` / `flows` `.jsonl.zst`. The driver's ordering trace (`trace.txt.zst`,
//! iteration runs folded by [`condense_trace`]) comes from a second, in-process run of the same
//! config through the library with the trace on.
//! `timing.json` is volatile and not stored; `run.toml` must equal the fixture file.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use serde_json::{json, Value};
use spotlab::driver::build::{build_driver, fleet_of, load_pricers, plan_roles, provider_of};
use spotlab::driver::config::RunConfig;
use spotlab_core::{Market, Role};

/// The fixtures (`golden/fixtures/<name>.toml`, written by `tools/goldens/make_fixtures.py`).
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
    "avail_windows",
];

/// Legacy per-unit artifacts, stored as written (zstd).
const LEGACY_ZST: &[&str] = &["requests.jsonl.zst", "sessions.jsonl.zst", "flows.jsonl.zst"];
/// Run-dir files that are never compared.
const VOLATILE: &[&str] = &["timing.json"];
/// Manifest keys that embed the producing binary or the run's location.
const MANIFEST_VOLATILE: &[&str] = &["commits", "il_patches", "relocated"];

/// An accepted difference between the goldens and a later build (outputs.md §8).
#[allow(dead_code)]
#[derive(Debug)]
enum Allowed {
    /// `summary.json` may gain these top-level keys (outputs v1: `slo_fail`, `hist_by`,
    /// `occupancy`, `router`). Every other key must be equal.
    SummaryAddedKeys(&'static [&'static str]),
    /// `instance_events.jsonl` is compared after the D7 `used_pools.v2` filter of the goldens
    /// (see [`used_pools_filter`]).
    InstanceEventsUsedPools,
    /// Legacy requests JSON: `instance` may go from `null` to a value (DP-attention rank →
    /// leader mapping fix). Non-null values must still be equal.
    RequestsInstanceFromNull,
    /// The run dir may hold these extra files (e.g. `outputs.json`, `*.parquet`).
    ExtraFiles(&'static [&'static str]),
}

/// Expected differences, enabled by WP R (run outputs v1; outputs.md §8, schemas §6.7):
/// - `SummaryAddedKeys`: `summary.json` gains `slo_fail`, `hist_by`, `occupancy`, `router`
///   (every run) and `session_slo_fail` (closed loop). Every pre-existing key must still be
///   equal.
/// - `InstanceEventsUsedPools`: `instance_events.jsonl` is written filtered (`used_pools.v2`).
///   The fresh file must be a fixed point of the filter; the filtered goldens must equal it.
/// - `ExtraFiles`: the default (`standard`) level adds `outputs.json` and its Parquet tables.
/// - outputs.v3 (convergence.md §2(g)): `summary.replicas` on every run (and `detection` on
///   runs with a detection delay, which no golden has); `replica_events.parquet` at every level.
/// `RequestsInstanceFromNull` is NOT enabled: the rank → leader map is observer-only, so the
/// legacy `requests.jsonl` `instance` is unchanged (bit-identical simulation).
const ALLOWED: &[Allowed] = &[
    Allowed::SummaryAddedKeys(&["slo_fail", "session_slo_fail", "hist_by", "occupancy", "router", "replicas"]),
    Allowed::InstanceEventsUsedPools,
    Allowed::ExtraFiles(&[
        "outputs.json",
        "actions.parquet",
        "ts_fleet.parquet",
        "ts_role.parquet",
        "ts_replica.parquet",
        "replica_events.parquet",
        "requests.parquet",
        "sessions.parquet",
    ]),
];

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

fn golden_root() -> PathBuf {
    repo().join("spotlab/tests/golden")
}

fn fixture_path(name: &str) -> PathBuf {
    golden_root().join("fixtures").join(format!("{name}.toml"))
}

#[test]
fn fleet_of_uses_edited_prefill_plan() {
    let text = std::fs::read_to_string(fixture_path("pd")).unwrap();
    let cfg = RunConfig::from_toml_str(&text).unwrap();
    let (provider, _) = provider_of(&cfg, &repo()).unwrap();
    let mut plans = plan_roles(&cfg, &provider.catalog).unwrap();
    let prefill = plans.iter_mut().find(|p| p.role == Role::Prefill).unwrap();
    assert_eq!(prefill.n_spot, 1);
    prefill.n_spot = 0;
    prefill.cfg.spot_fraction = 0.0;

    let fleet = fleet_of(&cfg, &plans).unwrap();
    let prefill: Vec<_> = fleet
        .iter()
        .filter(|entry| entry.role == Role::Prefill)
        .collect();
    assert_eq!(prefill.len(), 1);
    assert_eq!(prefill[0].market, Market::OnDemand);
    assert!(!prefill[0].standby);
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("spotlab-golden-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Run `name` with the real binary into `out` (from the repo root) and write the in-process
/// ordering trace to `out/trace.txt`. Returns the binary's wall time, s.
fn run_fixture(name: &str, out: &Path) -> f64 {
    let rel = format!("spotlab/tests/golden/fixtures/{name}.toml");
    let t0 = Instant::now();
    let o = Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
        .current_dir(repo())
        .arg(&rel)
        .arg(out)
        .output()
        .unwrap();
    let wall = t0.elapsed().as_secs_f64();
    assert!(
        o.status.success(),
        "{name}: spotlab-run failed: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let text = std::fs::read_to_string(fixture_path(name)).unwrap();
    let cfg = RunConfig::from_toml_str(&text).unwrap();
    let (pricers, _) = load_pricers(&cfg, &repo()).unwrap();
    let (mut d, _) = build_driver(&cfg, &repo(), &pricers).unwrap();
    d.set_trace(true);
    let r = d.run().unwrap();
    assert!(!r.driver.trace.is_empty(), "{name}: empty trace");
    // The traced run is the binary's run: same releases and pool events.
    let m = json_file(&out.join("manifest.json"));
    assert_eq!(m["consumed"]["releases"], r.driver.consumed_releases(), "{name}: releases");
    assert_eq!(m["consumed"]["pool_events"], r.driver.consumed_pool_events(), "{name}: events");
    std::fs::write(out.join("trace.txt"), condense_trace(&r.driver.trace)).unwrap();
    wall
}

/// The ordering trace with each run of consecutive `engine:Iteration@t` lines (~99% of it,
/// incompressible f64 times) folded into one line: count, first and last time, and an FNV-1a
/// hash of the folded lines. Exact (up to hash collisions), and ~100× smaller.
fn condense_trace(lines: &[String]) -> String {
    const IT: &str = "engine:Iteration@";
    let mut out = String::new();
    let mut i = 0;
    while i < lines.len() {
        if !lines[i].starts_with(IT) {
            out += &lines[i];
            out.push('\n');
            i += 1;
            continue;
        }
        let j = i + lines[i..].iter().take_while(|l| l.starts_with(IT)).count();
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for l in &lines[i..j] {
            for b in l.bytes().chain(std::iter::once(b'\n')) {
                h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        out += &format!(
            "engine:Iteration x{} [{}, {}] fnv={h:016x}\n",
            j - i,
            &lines[i][IT.len()..],
            &lines[j - 1][IT.len()..]
        );
        i = j;
    }
    out
}

fn json_file(p: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())))
        .unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn strip_manifest(mut m: Value) -> Value {
    for k in MANIFEST_VOLATILE {
        m.as_object_mut().unwrap().remove(*k);
    }
    m
}

fn zstd_text(p: &Path) -> String {
    String::from_utf8(zstd::decode_all(&std::fs::read(p).unwrap()[..]).unwrap()).unwrap()
}

/// Capture `name` into `dst` (the stored golden files). Returns (wall s, bytes stored, the
/// binary's `commits.spotlab`, `il_patches`).
fn capture_one(name: &str, dst: &Path) -> (f64, u64, String, Value) {
    let out = tmp(&format!("cap-{name}"));
    let run = out.join("run");
    let wall = run_fixture(name, &run);
    let _ = std::fs::remove_dir_all(dst);
    std::fs::create_dir_all(dst).unwrap();
    for f in ["summary.json", "instances.jsonl", "instance_events.jsonl"] {
        std::fs::copy(run.join(f), dst.join(f)).unwrap();
    }
    for f in LEGACY_ZST {
        if run.join(f).exists() {
            std::fs::copy(run.join(f), dst.join(f)).unwrap();
        }
    }
    let full = json_file(&run.join("manifest.json"));
    let commit = full["commits"]["spotlab"].as_str().unwrap().to_string();
    let il_patches = full["il_patches"].clone();
    let m = strip_manifest(full);
    std::fs::write(dst.join("manifest.json"), serde_json::to_string_pretty(&m).unwrap() + "\n")
        .unwrap();
    let trace = std::fs::read(run.join("trace.txt")).unwrap();
    std::fs::write(dst.join("trace.txt.zst"), zstd::encode_all(&trace[..], 19).unwrap()).unwrap();
    let bytes = std::fs::read_dir(dst).unwrap().map(|e| e.unwrap().metadata().unwrap().len()).sum();
    let _ = std::fs::remove_dir_all(&out);
    (wall, bytes, commit, il_patches)
}

#[test]
#[ignore = "rewrites the goldens; run once via tools/goldens/capture.sh"]
fn golden_capture() {
    let root = golden_root();
    let metadata = root.join("GOLDEN.json");
    let prev = metadata.exists().then(|| json_file(&metadata));
    let only = std::env::var_os("GOLDEN_ONLY").map(|name| {
        name.into_string()
            .expect("GOLDEN_ONLY must be a UTF-8 fixture name")
    });
    let names = match only.as_deref() {
        Some(name) => {
            let index = FIXTURES
                .iter()
                .position(|&f| f == name)
                .unwrap_or_else(|| panic!("unknown GOLDEN_ONLY fixture {name:?}"));
            let previous = prev
                .as_ref()
                .expect("single-fixture capture needs GOLDEN.json");
            check_other_goldens(name, previous);
            &FIXTURES[index..=index]
        }
        None => FIXTURES,
    };

    // Stage capture before updating the checked-in files.
    let stage = tmp("capture");
    let mut fixtures = BTreeMap::new();
    let mut source = String::new();
    let mut il_patches = Value::Null;
    for &name in names {
        let (wall, bytes, commit, patches) = capture_one(name, &stage.join(name));
        let clean = !commit.ends_with("-dirty") && commit != "unknown";
        assert!(
            clean || std::env::var("GOLDEN_ALLOW_DIRTY").as_deref() == Ok("1"),
            "capture from a clean commit (binary reports {commit:?}); GOLDEN_ALLOW_DIRTY=1 overrides"
        );
        eprintln!("{name}: {wall:.2} s, {bytes} B");
        let wall = (wall * 100.0).round() / 100.0;
        fixtures.insert(
            name,
            json!({ "wall_s": wall, "bytes": bytes, "source_commit": commit }),
        );
        (source, il_patches) = (commit, patches);
    }
    if let Some(name) = only.as_deref() {
        let mut g = prev.unwrap();
        g["fixtures"][name] = fixtures.remove(name).unwrap();
        install_capture(&stage, &root, name);
        std::fs::write(metadata, serde_json::to_string_pretty(&g).unwrap() + "\n").unwrap();
        std::fs::remove_dir_all(stage).unwrap();
        return;
    }

    // Recapture history: kept across full captures.
    let mut history = prev
        .as_ref()
        .and_then(|p| p["recaptures"].as_array().cloned())
        .unwrap_or_default();
    if let Ok(reason) = std::env::var("GOLDEN_RECAPTURE_REASON") {
        let moved: Vec<String> = std::env::var("GOLDEN_RECAPTURE_MOVED")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        history.push(json!({
            "source_commit": source,
            "previous_source_commit": prev.as_ref().map(|p| p["source_commit"].clone()),
            "reason": reason,
            "moved": moved,
        }));
    }
    let g = json!({
        "schema": "golden.v1",
        "design": "docs/design/outputs.md §8 (WP G)",
        "source_commit": source,
        "il_patches": il_patches,
        "timing_model": "roofline",
        "fixtures": fixtures,
        "recaptures": history,
    });
    for &name in names {
        install_capture(&stage, &root, name);
    }
    std::fs::write(metadata, serde_json::to_string_pretty(&g).unwrap() + "\n").unwrap();
    std::fs::remove_dir_all(stage).unwrap();
}

fn install_capture(stage: &Path, root: &Path, name: &str) {
    let dst = root.join(name);
    if dst.exists() {
        std::fs::remove_dir_all(&dst).unwrap();
    }
    std::fs::rename(stage.join(name), &dst)
        .or_else(|_| -> std::io::Result<()> {
            // The temp directory and checkout can be on different filesystems.
            std::fs::create_dir(&dst)?;
            for entry in std::fs::read_dir(stage.join(name))? {
                let entry = entry?;
                std::fs::copy(entry.path(), dst.join(entry.file_name()))?;
            }
            Ok(())
        })
        .unwrap();
}

fn check_other_goldens(selected: &str, previous: &Value) {
    let repo = repo();
    let root = golden_root();
    let others = || {
        FIXTURES
            .iter()
            .copied()
            .filter(move |&name| name != selected)
    };
    for name in others() {
        assert!(
            previous["fixtures"].get(name).is_some(),
            "missing metadata for {name}"
        );
        let paths = [root.join(name), fixture_path(name)];
        let status = Command::new("git")
            .current_dir(&repo)
            .args(["status", "--porcelain", "--untracked-files=all", "--"])
            .args(&paths)
            .output()
            .unwrap();
        assert!(
            status.status.success() && status.stdout.is_empty(),
            "{name}: other fixture must be byte-identical to HEAD: {}{}",
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr)
        );

        let artifacts: BTreeSet<_> = std::fs::read_dir(&paths[0])
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .chain([paths[1].clone()])
            .collect();
        for path in artifacts {
            let relative = path.strip_prefix(&repo).unwrap().to_str().unwrap();
            let blob = Command::new("git")
                .current_dir(&repo)
                .args(["cat-file", "blob", &format!("HEAD:{relative}")])
                .output()
                .unwrap();
            assert!(
                blob.status.success() && std::fs::read(&path).unwrap() == blob.stdout,
                "{relative}: other fixture must be byte-identical to HEAD"
            );
        }
    }

    for name in others() {
        let dir = tmp(&format!("verify-{name}"));
        let fresh = dir.join("run");
        run_fixture(name, &fresh);
        let errors = compare(name, &root.join(name), &fresh);
        assert!(errors.is_empty(), "{name}: {}", errors.join("\n"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}

// ---------------------------------------------------------------------------------------------
// comparison

fn allowed(f: impl Fn(&Allowed) -> bool) -> bool {
    ALLOWED.iter().any(f)
}

/// JSON paths where `a` and `b` differ (at most a few, for the message).
fn json_diff(path: &str, a: &Value, b: &Value, out: &mut Vec<String>) {
    if out.len() >= 8 || a == b {
        return;
    }
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            let keys: BTreeSet<&String> = x.keys().chain(y.keys()).collect();
            for k in keys {
                match (x.get(k), y.get(k)) {
                    (Some(u), Some(v)) => json_diff(&format!("{path}.{k}"), u, v, out),
                    (u, v) => out.push(format!("{path}.{k}: {u:?} vs {v:?}")),
                }
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            for (i, (u, v)) in x.iter().zip(y).enumerate() {
                json_diff(&format!("{path}[{i}]"), u, v, out);
            }
        }
        _ => out.push(format!("{path}: {} vs {}", trunc(a), trunc(b))),
    }
}

fn trunc(v: &Value) -> String {
    let s = v.to_string();
    if s.len() > 200 {
        format!("{}…", &s[..200])
    } else {
        s
    }
}

fn check_json(what: &str, golden: &Value, fresh: &Value, errs: &mut Vec<String>) {
    let mut d = Vec::new();
    json_diff("", golden, fresh, &mut d);
    if !d.is_empty() {
        errs.push(format!("{what} differs (golden vs fresh): {}", d.join("; ")));
    }
}

/// D7 `used_pools.v2` (schemas §6.7; `tools/common/outputs_schema.py`): drop `pool_event` rows
/// whose `details.pool` is neither an instance's pool nor the `details.pool` of a
/// `launch_unavailable` row, unless an instance names the event as `cause_event_id` or
/// `promote_cause_event_id`. Pure over (unfiltered rows, instances), and idempotent, so it is
/// applied to the unfiltered goldens; the fresh file must be a fixed point.
fn used_pools_filter(events: &str, instances: &str) -> String {
    let insts: Vec<Value> = instances.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let rows: Vec<Value> = events.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let mut pools: BTreeSet<String> =
        insts.iter().map(|i| i["pool"].as_str().unwrap().to_string()).collect();
    for r in rows.iter().filter(|r| r["kind"] == "launch_unavailable") {
        if let Some(p) = r["details"]["pool"].as_str() {
            pools.insert(p.to_string());
        }
    }
    let refs: BTreeSet<u64> = insts
        .iter()
        .flat_map(|i| [&i["cause_event_id"], &i["promote_cause_event_id"]])
        .filter_map(Value::as_u64)
        .collect();
    events
        .lines()
        .zip(&rows)
        .filter(|(_, e)| {
            e["kind"] != "pool_event"
                || e["details"]["pool"].as_str().is_some_and(|p| pools.contains(p))
                || e["event_id"].as_u64().is_some_and(|id| refs.contains(&id))
        })
        .map(|(l, _)| format!("{l}\n"))
        .collect()
}

fn check_lines(what: &str, golden: &str, fresh: &str, requests: bool, errs: &mut Vec<String>) {
    let (g, f): (Vec<&str>, Vec<&str>) = (golden.lines().collect(), fresh.lines().collect());
    if g.len() != f.len() {
        errs.push(format!("{what}: {} lines golden, {} fresh", g.len(), f.len()));
        return;
    }
    let mut bad = 0;
    for (i, (a, b)) in g.iter().zip(&f).enumerate() {
        if a == b {
            continue;
        }
        let a: Value = serde_json::from_str(a).unwrap();
        let mut b: Value = serde_json::from_str(b).unwrap();
        if requests
            && allowed(|x| matches!(x, Allowed::RequestsInstanceFromNull))
            && a["instance"].is_null()
        {
            b["instance"] = Value::Null;
        }
        if a != b {
            bad += 1;
            if bad <= 3 {
                check_json(&format!("{what} line {}", i + 1), &a, &b, errs);
            }
        }
    }
    if bad > 3 {
        errs.push(format!("{what}: {bad} lines differ in total"));
    }
}

/// Compare a fresh run dir with the goldens of `name`; returns the differences.
fn compare(name: &str, golden: &Path, fresh: &Path) -> Vec<String> {
    let mut errs = Vec::new();
    let read = |p: PathBuf| std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    if read(fresh.join("run.toml")) != read(fixture_path(name)) {
        errs.push("run.toml differs from the fixture".into());
    }
    // instances.jsonl: bytes (as JSON lines, for a readable message).
    let (gi, fi) = (read(golden.join("instances.jsonl")), read(fresh.join("instances.jsonl")));
    if gi != fi {
        check_lines("instances.jsonl", &gi, &fi, false, &mut errs);
        if errs.is_empty() {
            errs.push("instances.jsonl: bytes differ".into());
        }
    }
    // instance_events.jsonl: bytes, after the D7 filter of the goldens if allowed.
    let (mut ge, fe) = (read(golden.join("instance_events.jsonl")), read(fresh.join("instance_events.jsonl")));
    if allowed(|x| matches!(x, Allowed::InstanceEventsUsedPools)) {
        // The fresh file is written filtered: it must already be a fixed point of the filter
        // (otherwise filtering both sides could hide a writer bug). Only the goldens are filtered.
        if used_pools_filter(&fe, &fi) != fe {
            errs.push("instance_events.jsonl: fresh file is not used_pools.v2-filtered".into());
        }
        ge = used_pools_filter(&ge, &gi);
    }
    if ge != fe {
        let n = errs.len();
        check_lines("instance_events.jsonl", &ge, &fe, false, &mut errs);
        if errs.len() == n {
            errs.push("instance_events.jsonl: bytes differ".into());
        }
    }
    // summary.json: parsed, minus allowed added keys.
    let gs = json_file(&golden.join("summary.json"));
    let mut fs = json_file(&fresh.join("summary.json"));
    for a in ALLOWED {
        if let Allowed::SummaryAddedKeys(keys) = a {
            for k in *keys {
                if gs.get(*k).is_none() {
                    fs.as_object_mut().unwrap().remove(*k);
                }
            }
        }
    }
    check_json("summary.json", &gs, &fs, &mut errs);
    // manifest.json: parsed, minus the volatile keys.
    let gm = json_file(&golden.join("manifest.json"));
    let fm = strip_manifest(json_file(&fresh.join("manifest.json")));
    check_json("manifest.json", &gm, &fm, &mut errs);
    // Legacy per-unit artifacts: decompressed JSON lines.
    for f in LEGACY_ZST {
        match (golden.join(f).exists(), fresh.join(f).exists()) {
            (false, false) => {}
            (true, true) => check_lines(
                f,
                &zstd_text(&golden.join(f)),
                &zstd_text(&fresh.join(f)),
                *f == "requests.jsonl.zst",
                &mut errs,
            ),
            (g, _) => errs.push(format!("{f}: present in golden {g}, fresh {}", !g)),
        }
    }
    // The ordering trace: every line.
    let gt = zstd_text(&golden.join("trace.txt.zst"));
    let ft = read(fresh.join("trace.txt"));
    if gt != ft {
        let (g, f): (Vec<&str>, Vec<&str>) = (gt.lines().collect(), ft.lines().collect());
        let i = g.iter().zip(&f).position(|(a, b)| a != b).unwrap_or(g.len().min(f.len()));
        errs.push(format!(
            "trace: {} lines golden, {} fresh; first difference at line {}: {:?} vs {:?}",
            g.len(),
            f.len(),
            i + 1,
            g.get(i),
            f.get(i)
        ));
    }
    // No unexpected files in the run dir.
    let known: BTreeSet<&str> = ["run.toml", "manifest.json", "summary.json", "instances.jsonl",
                                 "instance_events.jsonl", "trace.txt"]
        .into_iter()
        .chain(LEGACY_ZST.iter().copied())
        .chain(VOLATILE.iter().copied())
        .chain(ALLOWED.iter().flat_map(|a| match a {
            Allowed::ExtraFiles(f) => f.to_vec(),
            _ => vec![],
        }))
        .collect();
    for e in std::fs::read_dir(fresh).unwrap() {
        let n = e.unwrap().file_name().into_string().unwrap();
        if !known.contains(n.as_str()) {
            errs.push(format!("unexpected file {n} in the run dir"));
        }
    }
    errs
}

#[test]
fn golden_reproduces() {
    let root = golden_root();
    let g = json_file(&root.join("GOLDEN.json"));
    let listed: Vec<&str> = g["fixtures"].as_object().unwrap().keys().map(|s| s.as_str()).collect();
    let mut want: Vec<&str> = FIXTURES.to_vec();
    want.sort();
    assert_eq!(listed, want, "GOLDEN.json fixtures vs FIXTURES");
    let mut failures = Vec::new();
    for name in FIXTURES {
        let dir = tmp(&format!("cmp-{name}"));
        let fresh = dir.join("run");
        run_fixture(name, &fresh);
        let errs = compare(name, &root.join(name), &fresh);
        if errs.is_empty() {
            let _ = std::fs::remove_dir_all(&dir);
        } else {
            failures.push(format!("{name} (kept in {}):\n  {}", dir.display(), errs.join("\n  ")));
        }
    }
    assert!(
        failures.is_empty(),
        "golden mismatches (source commit {}; allowed: {ALLOWED:?}):\n{}",
        g["source_commit"],
        failures.join("\n")
    );
}
