//! `spotlab-run`: one run from a `run.v2` config (schemas §6).
//!
//! ```text
//! spotlab-run [--mode run] [--outputs minimal|standard|full] <run.toml> <out_dir>
//! spotlab-run --mode ff <ff.toml> <out_dir>
//! spotlab-run --check-cp-support <registry.toml> [match.toml]
//! ```
//!
//! `--mode ff` is the failure-free consistency runner (formerly `spotlab-ff`; flat config, see
//! `spotlab::ff`; needs the `aisim` feature). It is unrelated to run.v2 `mode = "failure_free"`.
//!
//! Writes `run.toml`, `manifest.json`, `timing.json`, `summary.json`, `instances.jsonl`,
//! `instance_events.jsonl` and, if `[runs].artifacts.requests` / `.sessions` / `.flows` =
//! `"full"`, `requests.jsonl.zst` / `sessions.jsonl.zst` / `flows.jsonl.zst`. Event-conditioned
//! runs also get the manifest `pair` block and the summary `event` object.
//!
//! Run outputs v1 (schemas §6.7): `--outputs L` (default `standard`) selects the Parquet tables
//! written after the artifacts, then `outputs.json`. The level is a CLI flag only: it never
//! enters `run.toml`, run ids or `spec_hash`, and never changes simulation results. `--outputs`
//! with `--mode ff` exits 2.
//!
//! Paths in the config are relative to the current directory. With the `aisim` feature and
//! `[engine].spec` set, steps are priced by AISim; otherwise by IL's roofline (labeled in the
//! manifest; bounds and tests only).

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use serde_json::json;
use spotlab::driver::build::{build_driver, event_summary, load_pricers, manifest, pair_block};
use spotlab::driver::config::{identify, ContentCache, RunConfig};
use spotlab::driver::observe::Level;
use spotlab::driver::record::{write_artifacts, write_json};

fn peak_rss_kib() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    s.lines()
        .find(|l| l.starts_with("VmHWM:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse().ok())
}

fn run(cfg_path: &Path, out: &Path, level: Level) -> Result<(), String> {
    let wall = Instant::now();
    let text = std::fs::read_to_string(cfg_path)
        .map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
    let cfg = RunConfig::from_toml_str(&text).map_err(|e| format!("{}: {e}", cfg_path.display()))?;
    let raw: toml::Value = toml::from_str(&text).map_err(|e| e.to_string())?;
    let base = std::env::current_dir().map_err(|e| e.to_string())?;
    let identity = if cfg.schema == "run.v3" { Some(cfg.resolve(&base)?) } else { None };
    let (pricers, timing_model) = load_pricers(&cfg, &base)?;
    let (mut driver, info) = build_driver(&cfg, &base, &pricers)?;
    driver.set_outputs_level(level);
    if level == Level::Full {
        // flows.v2 lists hand-offs. Recording them never changes the simulation.
        driver.set_record_handoffs(true);
    }
    for w in &info.warnings {
        eprintln!("warning: {w}");
    }
    let out_run = driver.run()?;
    let d = &out_run.driver;
    let with_requests = cfg.runs.artifacts.requests == "full";
    let with_sessions =
        cfg.runs.artifacts.sessions == "full" && cfg.workload.form == "session";
    let with_flows = cfg.runs.artifacts.flows == "full";
    let mut art = d.artifacts_with(with_requests, with_sessions);
    let ages: Vec<f64> = d.ec_victim_ages().iter().map(|(_, a)| *a).collect();
    let pair = pair_block(&cfg, &info, &ages)?;
    if let Some(p) = &pair {
        art.summary["event"] = event_summary(p, &art.summary, d.ec_victim_ages());
    }
    write_artifacts(out, &art, with_requests, with_sessions, with_flows)?;
    std::fs::write(out.join("run.toml"), &text).map_err(|e| e.to_string())?;
    let sha = option_env!("SPOTLAB_GIT_SHA").unwrap_or("unknown");
    let commits = json!({ "spotlab": sha });
    let mut m = manifest(
        &cfg,
        &raw,
        &info,
        commits,
        (d.consumed_pool_events(), d.consumed_releases()),
        "ok",
        pair.as_ref(),
    );
    if let Some(identity) = identity {
        m["schema"] = json!(cfg.schema);
        m["run_id"] = json!(identity.run_id);
        m["env_id"] = json!(identity.env_id);
        m["candidate_id"] = json!(identity.candidate_id);
        if let Some(pricing) = identity.r.get("pricing") {
            m["components"]["provider"]["pricing"] = pricing.clone();
            let input_digests: std::collections::BTreeMap<_, _> = identity
                .inputs
                .iter()
                .filter(|(field, _)| field.starts_with("pricing."))
                .map(|(field, input)| (field, &input["sha256"]))
                .collect();
            if !input_digests.is_empty() {
                m["components"]["provider"]["input_digests"] = json!(input_digests);
            }
        }
        if let Some(t0) = identity.r.get("t0_utc") {
            m["components"]["provider"]["t0_utc"] = t0.clone();
        }
    }
    // The timing model is a run property, not a commit: top level (analysis reads both).
    m["timing_model"] = json!(timing_model);
    write_json(&out.join("manifest.json"), &m)?;
    let t_out = Instant::now();
    d.write_outputs(out, sha)?;
    let outputs_write_s = t_out.elapsed().as_secs_f64();
    write_json(
        &out.join("timing.json"),
        &json!({ "wall_s": wall.elapsed().as_secs_f64(), "sim_s": out_run.sim_end,
                 "peak_rss_kib": peak_rss_kib(), "outputs_write_s": outputs_write_s }),
    )?;
    eprintln!(
        "{} releases, {} instances, sim {:.1}s, wall {:.1}s",
        d.consumed_releases(),
        art.instances.len(),
        out_run.sim_end,
        wall.elapsed().as_secs_f64()
    );
    Ok(())
}

const USAGE: &str =
    "usage: spotlab-run [--mode run|ff] [--outputs minimal|standard|full] <config.toml> <out_dir>";

#[cfg(feature = "aisim")]
fn run_ff(cfg: &Path, out: &Path) -> Result<(), String> {
    spotlab::ff::run(cfg, out)
}

#[cfg(not(feature = "aisim"))]
fn run_ff(_cfg: &Path, _out: &Path) -> Result<(), String> {
    Err("--mode ff needs the `aisim` feature".into())
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum IdentityRequest {
    Path(IdentityPath),
    Text(IdentityText),
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct IdentityPath {
    path: std::path::PathBuf,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct IdentityText {
    text: String,
    base: std::path::PathBuf,
}

fn identity(args: &[String]) -> Result<(), String> {
    use std::io::{BufRead, Write};

    let base = std::env::current_dir().map_err(|e| e.to_string())?;
    let mut cache = ContentCache::default();
    let read_path = |path: &Path, cache: &mut ContentCache| {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        identify(&text, &base, cache)
    };
    let [arg] = args else { return Err("usage: spotlab-run identity <run.toml> | --batch".into()); };
    if arg == "--batch" {
        let mut out = std::io::BufWriter::new(std::io::stdout().lock());
        for line in std::io::stdin().lock().lines() {
            let line = line.map_err(|e| e.to_string())?;
            let result = serde_json::from_str::<IdentityRequest>(&line)
                .map_err(|e| format!("config_error: {e}"))
                .and_then(|request| match request {
                    IdentityRequest::Path(request) => read_path(&request.path, &mut cache),
                    IdentityRequest::Text(request) => identify(&request.text, &base.join(request.base), &mut cache),
                });
            let record = match result {
                Ok(ids) => json!(ids),
                Err(error) => json!({"error": error}),
            };
            writeln!(out, "{record}").map_err(|e| e.to_string())?;
        }
        out.flush().map_err(|e| e.to_string())?;
    } else {
        let ids = read_path(Path::new(arg), &mut cache)?;
        println!("{}", json!(ids));
    }
    Ok(())
}

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|arg| arg == "identity") {
        return match identity(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("error: {error}");
                ExitCode::FAILURE
            }
        };
    }
    if let [flag, paths @ ..] = args.as_slice() {
        if flag == "--check-cp-support" {
            let (registry, observed) = match paths {
                [registry] => (Path::new(registry), None),
                [registry, observed] => (Path::new(registry), Some(Path::new(observed))),
                _ => {
                    eprintln!("usage: spotlab-run --check-cp-support <registry.toml> [match.toml]");
                    return ExitCode::from(2);
                }
            };
            return match spotlab::driver::config::cp_support::check_files(registry, observed) {
                Ok(result) => {
                    println!("{result}");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("{error}");
                    ExitCode::FAILURE
                }
            };
        }
    }
    let mut mode = "run".to_string();
    let mut outputs: Option<String> = None;
    // Leading flags, in any order; each at most once.
    loop {
        match args.first().map(String::as_str) {
            Some("--mode") if args.len() >= 2 => {
                mode = args[1].clone();
                args.drain(..2);
            }
            Some("--outputs") if args.len() >= 2 && outputs.is_none() => {
                outputs = Some(args[1].clone());
                args.drain(..2);
            }
            _ => break,
        }
    }
    let [cfg, out] = args.as_slice() else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let level = match outputs.as_deref().map(Level::parse) {
        None => Level::default(),
        Some(Ok(l)) => l,
        Some(Err(e)) => {
            eprintln!("{e}; {USAGE}");
            return ExitCode::from(2);
        }
    };
    let (cfg, out) = (Path::new(cfg), Path::new(out));
    let result = match mode.as_str() {
        "run" => run(cfg, out, level),
        "ff" if outputs.is_some() => {
            eprintln!("--outputs is not supported with --mode ff; {USAGE}");
            return ExitCode::from(2);
        }
        "ff" => run_ff(cfg, out),
        _ => {
            eprintln!("unknown mode {mode:?}; {USAGE}");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
