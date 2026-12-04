//! `spotlab-refstats`: environment-only reference statistics of a run (arch §6.4, schemas §7
//! `reference_stats`).
//!
//! ```text
//! spotlab-refstats <run.toml> --horizon-s <H> --replace-delay-s <D> --out <stats.json>
//! ```
//!
//! Builds the run's environment process, victim model and the candidate's warm-start fleet
//! slots exactly as `spotlab-run` would (same rep seed, same instance ids and CRN slots, age =
//! refund horizon + 1 s at t = 0), runs `spotlab_core::env::reference_stats` over `[0, H)` with
//! killed slots relaunched after `D` seconds, and writes `refstats.v1` JSON:
//!
//! ```json
//! { "schema": "refstats.v1", "run_config_hash": "<manifest run_id of run.toml>",
//!   "horizon_s": H, "replace_delay_s": D,
//!   "fleet": [ { "pool": "p5.48xlarge|us-east-1a|spot", "key_ns": "active:aggregated", "slot": 0 }, … ],
//!   "r_k_per_s": { "1": …, "2": … },
//!   "age_at_kill_s": [ … ],
//!   "realized_h_per_instance_day": { "<pool>": … } }
//! ```
//!
//! Deterministic: the same config and arguments give byte-identical output. Paths in the config
//! are relative to the current directory. No engine, workload or timing spec is loaded.

use std::path::Path;
use std::process::ExitCode;

#[path = "refstats/availability.rs"]
mod availability;

use spotlab::driver::build::refstats;
use spotlab::driver::config::RunConfig;
use spotlab::driver::record::write_json;

const USAGE: &str =
    "usage: spotlab-refstats <run.toml> --horizon-s <H> --replace-delay-s <D> --out <stats.json>\n       spotlab-refstats --availability --out <stats.json>";

fn parse_args(args: &[String]) -> Result<(String, f64, f64, String), String> {
    let mut cfg = None;
    let (mut h, mut d, mut out) = (None, None, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = |name: &str| {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{name} needs a value"))
        };
        match a.as_str() {
            "--horizon-s" => h = Some(val(a)?),
            "--replace-delay-s" => d = Some(val(a)?),
            "--out" => out = Some(val(a)?),
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            s if cfg.is_none() => cfg = Some(s.to_string()),
            s => return Err(format!("unexpected argument {s}")),
        }
    }
    let num = |name: &str, v: Option<String>| -> Result<f64, String> {
        v.ok_or_else(|| format!("missing {name}"))?
            .parse::<f64>()
            .map_err(|e| format!("{name}: {e}"))
    };
    Ok((
        cfg.ok_or("missing <run.toml>")?,
        num("--horizon-s", h)?,
        num("--replace-delay-s", d)?,
        out.ok_or("missing --out")?,
    ))
}

fn run(args: &[String]) -> Result<(), String> {
    if args.iter().any(|arg| arg == "--availability") {
        let args: Vec<_> = args.iter().map(String::as_str).collect();
        return match args.as_slice() {
            ["--availability", "--out", out] | ["--out", out, "--availability"] => {
                availability::run(Path::new(out))
            }
            _ => Err("--availability requires only --out <stats.json>".into()),
        };
    }
    let (cfg_path, horizon_s, delay_s, out) = parse_args(args)?;
    let text =
        std::fs::read_to_string(&cfg_path).map_err(|e| format!("read {cfg_path}: {e}"))?;
    let cfg = RunConfig::from_toml_str(&text).map_err(|e| format!("{cfg_path}: {e}"))?;
    let raw: toml::Value = toml::from_str(&text).map_err(|e| e.to_string())?;
    let base = std::env::current_dir().map_err(|e| e.to_string())?;
    let v = refstats(&cfg, &raw, &base, horizon_s, delay_s)?;
    write_json(Path::new(&out), &v)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}\n{USAGE}");
            ExitCode::from(2)
        }
    }
}
