//! `spotlab-run`: one run from a `run.v2` config (schemas §6).
//!
//! ```text
//! spotlab-run <run.toml> <out_dir>
//! ```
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
use std::sync::Arc;
use std::time::Instant;

use inference_lab::compute::StepPricer;
use serde_json::json;
use spotlab::driver::build::{build_driver, event_summary, manifest, pair_block};
use spotlab::driver::config::RunConfig;
use spotlab::driver::record::{write_artifacts, write_json};

#[cfg(feature = "aisim")]
fn pricer(cfg: &RunConfig, base: &Path) -> Result<(Option<Arc<dyn StepPricer>>, String), String> {
    match (&cfg.engine.spec, &cfg.engine.systems) {
        (Some(spec), Some(systems)) => {
            let p = spotlab::pricer::AisimPricer::from_spec_file(
                &spotlab::driver::config::resolve(base, spec),
                &spotlab::driver::config::resolve(base, systems),
            )?;
            Ok((Some(Arc::new(p)), "aisim".into()))
        }
        (None, None) => Ok((None, "roofline".into())),
        _ => Err("[engine] needs both spec and systems (or neither)".into()),
    }
}

#[cfg(not(feature = "aisim"))]
fn pricer(cfg: &RunConfig, _base: &Path) -> Result<(Option<Arc<dyn StepPricer>>, String), String> {
    if cfg.engine.spec.is_some() {
        return Err("[engine].spec needs the `aisim` feature".into());
    }
    Ok((None, "roofline".into()))
}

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
    let (pricer, timing_model) = pricer(&cfg, &base)?;
    let (driver, info) = build_driver(&cfg, &base, pricer)?;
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
    let commits = json!({ "spotlab": option_env!("SPOTLAB_GIT_SHA").unwrap_or("unknown"),
                          "timing_model": timing_model });
    let m = manifest(
        &cfg,
        &raw,
        &info,
        commits,
        (d.consumed_pool_events(), d.consumed_releases()),
        "ok",
        pair.as_ref(),
    );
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

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [cfg, out] = args.as_slice() else {
        eprintln!("usage: spotlab-run <run.toml> <out_dir>");
        return ExitCode::from(2);
    };
    match run(Path::new(cfg), Path::new(out)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
