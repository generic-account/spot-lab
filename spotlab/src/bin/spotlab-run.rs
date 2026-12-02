//! `spotlab-run`: one run from a `run.v2` config (schemas §6).
//!
//! ```text
//! spotlab-run [--mode run] <run.toml> <out_dir>
//! spotlab-run --mode ff <ff.toml> <out_dir>
//! ```
//!
//! `--mode ff` is the failure-free consistency runner (formerly `spotlab-ff`; flat config, see
//! `spotlab::ff`; needs the `aisim` feature). It is unrelated to run.v2 `mode = "failure_free"`.
//!
//! Writes `run.toml`, `manifest.json`, `timing.json`, `summary.json`, `instances.jsonl`,
//! `instance_events.jsonl` and, if `[runs].artifacts.requests` / `.sessions` / `.flows` =
//! `"full"`, `requests.jsonl.zst` / `sessions.jsonl.zst` / `flows.jsonl.zst`. Event-conditioned
//! runs also get the manifest `pair` block and the summary `event` object.
//! Paths in the config are relative to the current directory. With the `aisim` feature and
//! `[engine].spec` set, steps are priced by AISim; otherwise by IL's roofline (labeled in the
//! manifest; bounds and tests only).

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use serde_json::json;
use spotlab::driver::build::{build_driver, event_summary, load_pricers, manifest, pair_block};
use spotlab::driver::config::RunConfig;
use spotlab::driver::record::{write_artifacts, write_json};

fn peak_rss_kib() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    s.lines()
        .find(|l| l.starts_with("VmHWM:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse().ok())
}

fn run(cfg_path: &Path, out: &Path) -> Result<(), String> {
    let wall = Instant::now();
    let text = std::fs::read_to_string(cfg_path)
        .map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
    let cfg = RunConfig::from_toml_str(&text).map_err(|e| format!("{}: {e}", cfg_path.display()))?;
    let raw: toml::Value = toml::from_str(&text).map_err(|e| e.to_string())?;
    let base = std::env::current_dir().map_err(|e| e.to_string())?;
    let (pricers, timing_model) = load_pricers(&cfg, &base)?;
    let (driver, info) = build_driver(&cfg, &base, &pricers)?;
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
    let commits = json!({ "spotlab": option_env!("SPOTLAB_GIT_SHA").unwrap_or("unknown") });
    let mut m = manifest(
        &cfg,
        &raw,
        &info,
        commits,
        (d.consumed_pool_events(), d.consumed_releases()),
        "ok",
        pair.as_ref(),
    );
    // The timing model is a run property, not a commit: top level (analysis reads both).
    m["timing_model"] = json!(timing_model);
    write_json(&out.join("manifest.json"), &m)?;
    write_json(
        &out.join("timing.json"),
        &json!({ "wall_s": wall.elapsed().as_secs_f64(), "sim_s": out_run.sim_end,
                 "peak_rss_kib": peak_rss_kib() }),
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

const USAGE: &str = "usage: spotlab-run [--mode run|ff] <config.toml> <out_dir>";

#[cfg(feature = "aisim")]
fn run_ff(cfg: &Path, out: &Path) -> Result<(), String> {
    spotlab::ff::run(cfg, out)
}

#[cfg(not(feature = "aisim"))]
fn run_ff(_cfg: &Path, _out: &Path) -> Result<(), String> {
    Err("--mode ff needs the `aisim` feature".into())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mode, rest) = match args.as_slice() {
        [flag, mode, rest @ ..] if flag == "--mode" => (mode.as_str(), rest),
        rest => ("run", rest),
    };
    let [cfg, out] = rest else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let (cfg, out) = (Path::new(cfg), Path::new(out));
    let result = match mode {
        "run" => run(cfg, out),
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
