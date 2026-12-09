//! Failure-free runner, `spotlab-run --mode ff` (arch.md §9 consistency check, §10.1
//! runtime feasibility; formerly the `spotlab-ff` binary, same config and outputs). Drives IL
//! with AISim step timing over a `workload.request.v2` file and writes per-request results plus
//! a summary.
//!
//! ```text
//! spotlab-run --mode ff <ff.toml> <out_dir>
//! ```
//!
//! `ff.toml` (a flat config, not `run.v2`):
//!
//! ```toml
//! workload = "data/workloads/mooncake-conversation.c40960.jsonl"
//! t_end_s = 1200.0            # optional: only arrivals before t_end
//! model = "spotlab/configs/models/qwen3-8b.toml"   # IL ModelSpec TOML
//! hardware = "h100"           # IL catalog hardware
//! tp = 1
//! dp_attention = false        # attention data-parallel over the tp ranks (patch 2b)
//! replicas = 1
//! kv_blocks = 20000           # KV capacity per replica, in scheduler blocks
//!                             # (DP-attention: all ranks together, split evenly)
//! spec = "qwen3_8b_h100_vllm_tp1.bin"   # compiled AISim spec
//! systems = ".../aiconfigurator_core/systems"
//! [scheduler]                 # IL SchedulerConfig
//! [router]                    # IL RouterConfig (default round_robin)
//! seed = 0                    # keyed speculative acceptance draws (patch 16)
//! [roles.aggregated.spec]     # optional speculative decoding (driver config `SpecRole`)
//! ```
//!
//! `SPOTLAB_FF_PASS_LOG=<path>` (optional) logs every decode entry of every pass:
//! `end_s request width committed terminal`.
//!
//! Outputs in `<out_dir>`: `requests.jsonl` (one line per completed request,
//! in file order), `summary.json`, `manifest.json`.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use inference_lab::compute::{RankBatch, StepPricer};
use inference_lab::config::{ClusterSpec, ParallelConfig, RouterConfig, SchedulerConfig};
use inference_lab::simulation::{Engine, Topology};
use serde::Deserialize;
use serde_json::json;
use spotlab_core::workload::sources::{RequestComposition, RequestSource, Window};
use spotlab_core::EventStream;

use crate::driver::build::{load_model, open_request_file, scheduling_manifest, size_scheduler, IL_PATCHES};
use crate::driver::config::resolve;
use crate::pricer::{dispatch_name, AisimPricer};
use crate::stats::summarize;
use crate::workload::blocks;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RunConfig {
    workload: PathBuf,
    #[serde(default)]
    t_end_s: Option<f64>,
    model: PathBuf,
    hardware: String,
    #[serde(default = "one")]
    tp: u32,
    /// Attention data-parallel over the `tp` ranks (IL `ParallelConfig`),
    /// each rank priced from its own batch (patch 2b).
    #[serde(default)]
    dp_attention: bool,
    #[serde(default = "one")]
    replicas: u32,
    kv_blocks: u64,
    spec: PathBuf,
    systems: PathBuf,
    scheduler: SchedulerConfig,
    #[serde(default)]
    router: Option<RouterConfig>,
    /// Seconds of simulated time between KV-usage samples.
    #[serde(default = "default_sample_s")]
    kv_sample_s: f64,
    /// SPOTLAB: patch 16 (spec). Seed of the keyed acceptance draws.
    #[serde(default)]
    seed: u64,
    /// SPOTLAB: patch 16 (spec). `[roles.aggregated.spec]`.
    #[serde(default)]
    roles: std::collections::BTreeMap<String, crate::driver::config::RoleExtras>,
}

fn one() -> u32 {
    1
}
fn default_sample_s() -> f64 {
    1.0
}

/// Counts pricer calls and the wall time they take.
#[derive(Debug)]
struct Counting {
    inner: AisimPricer,
    calls: AtomicU64,
    nanos: AtomicU64,
    /// Diagnostic: with `SPOTLAB_FF_STEP_LOG=<path>`, one line per priced
    /// rank: `prefill_reqs prefill_tokens prefill_kv decode_reqs decode_kv
    /// decode_max_context` (for measured-grid coverage checks).
    step_log: Option<Mutex<std::io::BufWriter<std::fs::File>>>,
}

impl StepPricer for Counting {
    fn needs_prefill_rows(&self) -> bool {
        self.inner.needs_prefill_rows()
    }

    fn verify_width(&self) -> Option<u32> {
        self.inner.verify_width()
    }

    fn step_time_s(&self, ranks: &[RankBatch]) -> Result<f64, String> {
        let t = Instant::now();
        let r = self.inner.step_time_s(ranks);
        if let Some(log) = &self.step_log {
            let mut w = log.lock().expect("step log lock");
            for k in ranks {
                let max_ctx = k.decode_contexts.iter().copied().max().unwrap_or(0);
                let _ = writeln!(
                    w,
                    "{} {} {} {} {} {}",
                    k.num_prefill_requests,
                    k.sum_prefill_tokens,
                    k.sum_prefill_kv_tokens,
                    k.num_decode_requests,
                    k.sum_decode_kv_tokens,
                    max_ctx
                );
            }
        }
        self.nanos
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.calls.fetch_add(1, Ordering::Relaxed);
        r
    }
}

struct Done {
    line: usize,
    id: String,
    arrival_s: f64,
    input_tokens: u32,
    output_tokens: u32,
    cached_tokens: u32,
    first_token_s: f64,
    completion_s: f64,
    worker: Option<u32>,
    preemptions: u32,
    /// When the lookup that fixed the cached prefix ran (the last
    /// admission), and how many admissions the request went through.
    admitted_s: Option<f64>,
    admissions: u32,
}

/// The manifest's `scheduler` text: the config's `Debug` form as it was before the async knobs
/// existed (a sync engine's text is unchanged); an opted-in engine keeps them and also gets the
/// structured `scheduling` entry.
fn sync_debug(s: &SchedulerConfig) -> String {
    let text = format!("{s:?}");
    if s.async_scheduling.is_some() {
        return text;
    }
    debug_assert!(s.async_stop.is_none(), "validated: a stop rule needs async_scheduling");
    text.replacen(", async_scheduling: None, async_stop: None }", " }", 1)
}

/// Runs one `ff.toml` config into `out` (see the module docs).
pub fn run(cfg_path: &Path, out: &Path) -> Result<(), String> {
    let wall = Instant::now();
    let text = std::fs::read_to_string(cfg_path)
        .map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
    let cfg: RunConfig =
        toml::from_str(&text).map_err(|e| format!("{}: {e}", cfg_path.display()))?;
    // SPOTLAB: PP package 3. The flat consistency config runs legacy single-instance replicas
    // only; configured PP (stage layout, stage timing) goes through the run-config builder.
    if cfg.roles.get("aggregated").is_some_and(|r| r.pp.is_some()) || !cfg.scheduler.pipeline.is_unset() {
        return Err("--mode ff does not run pipeline parallelism ([roles.aggregated.pp], \
                    [scheduler.pipeline]); use a run config"
            .into());
    }
    // ttft-async-scheduling.md §2: the async knobs' field checks, on the config as written
    // (before `normalize_async` below drops an explicit `false`).
    cfg.scheduler.validate_async()?;
    // Paths are relative to the current directory.
    let base = std::env::current_dir().map_err(|e| e.to_string())?;

    let model = load_model(&resolve(&base, &cfg.model))?;
    let file = open_request_file(&resolve(&base, &cfg.workload), &model)?;
    let meta = file.meta();
    let t_end = cfg.t_end_s.unwrap_or(f64::INFINITY);

    let t_load = Instant::now();
    let aisim =
        AisimPricer::from_spec_file(&resolve(&base, &cfg.spec), &resolve(&base, &cfg.systems))?;
    let dispatch = dispatch_name(aisim.dispatch());
    let pricer = Arc::new(Counting {
        inner: aisim,
        calls: AtomicU64::new(0),
        nanos: AtomicU64::new(0),
        step_log: match std::env::var_os("SPOTLAB_FF_STEP_LOG") {
            Some(p) => Some(Mutex::new(std::io::BufWriter::new(
                std::fs::File::create(&p).map_err(|e| format!("step log: {e}"))?,
            ))),
            None => None,
        },
    });
    let load_s = t_load.elapsed().as_secs_f64();

    // ttft-async-scheduling.md §6: `[scheduler] async_scheduling` (opt-in, P = 1) is read
    // as in a run config; IL refuses it with DP-attention, KV tiers and speculation.
    let mut scheduler = cfg.scheduler.clone();
    scheduler.normalize_async();
    let sched = size_scheduler(scheduler, &model, cfg.kv_blocks);
    let b_kv = sched.block_size;

    let mut cluster: ClusterSpec = toml::from_str(&format!("hardware = {:?}", cfg.hardware))
        .map_err(|e| format!("hardware {:?}: {e}", cfg.hardware))?;
    cluster.parallel = ParallelConfig {
        tp: cfg.tp,
        ep: 1,
        dp_attention: cfg.dp_attention,
    };
    cluster.num_workers = cfg.replicas;
    cluster.pricer = Some(pricer.clone());
    cluster.validate()?;
    let router = cfg.router.clone().unwrap_or(RouterConfig::RoundRobin {});
    let mut engine = Engine::new(
        Topology::aggregated(cluster, model.clone(), sched.clone())?.with_router(&router),
    );
    // SPOTLAB: patch 16 (spec).
    if let Some(k) = cfg.roles.keys().find(|k| k.as_str() != "aggregated") {
        return Err(format!("[roles.{k}]: --mode ff runs the aggregated role only"));
    }
    let spec_role = cfg.roles.get("aggregated").and_then(|r| r.spec.clone());
    if let Some(s) = &spec_role {
        let (il, lookahead) = s.to_il().map_err(|e| format!("[roles.aggregated.spec] {e}"))?;
        engine.enable_speculative_on(0, il, cfg.seed, lookahead)?;
    }
    engine.check_speculation_setup()?;
    let mut pass_log = match std::env::var_os("SPOTLAB_FF_PASS_LOG") {
        Some(p) => Some(std::io::BufWriter::new(
            std::fs::File::create(&p).map_err(|e| format!("pass log: {e}"))?,
        )),
        None => None,
    };
    // Accepted tokens (bonus + drafts) per non-terminal decode pass.
    let (mut acc_tokens, mut acc_passes) = (0u64, 0u64);

    // Submit in file order: equal arrival times keep file order (the
    // engine breaks event ties by insertion).
    let mut source = RequestSource::new(&file, &RequestComposition::Replay, 0, Window::all())
        .map_err(|e| e.to_string())?;
    let mut line_of: HashMap<String, usize> = HashMap::new();
    let mut submitted = 0usize;
    let mut offered_in = 0u64;
    let mut offered_out = 0u64;
    while source.peek_time().is_some_and(|t| t < t_end) {
        let r = source.next().expect("peeked release");
        let req = blocks::to_il_request(&r, b_kv, r.output_tokens)?;
        // Request-form ids are zero-padded file line indices (schemas §0.4).
        let line: usize = r.id.0.rsplit('/').next().unwrap_or_default().parse()
            .map_err(|e| format!("request id {}: {e}", r.id))?;
        line_of.insert(req.request_id.clone(), line);
        offered_in += u64::from(r.input_tokens);
        offered_out += u64::from(r.output_tokens);
        engine.submit(req);
        submitted += 1;
    }

    let mut done: Vec<Done> = Vec::with_capacity(submitted);
    let mut last_emit: HashMap<std::sync::Arc<str>, f64> = HashMap::new();
    let mut itl: Vec<f64> = Vec::new();
    let mut iterations = 0u64;
    let mut busy_s = 0.0;
    let mut kv_active: Vec<f64> = Vec::new();
    let mut kv_resident: Vec<f64> = Vec::new();
    let mut next_sample = 0.0;
    let mut kv_capacity_bytes = 0u64;
    // Diagnostic: SPOTLAB_FF_TRACE_PREEMPT=1 logs every pass that preempts.
    let trace_preempt = std::env::var_os("SPOTLAB_FF_TRACE_PREEMPT").is_some();
    let mut preempted_so_far = 0u64;
    while !engine.is_idle() {
        let o = engine.step()?;
        if trace_preempt && engine.aggregate_preemptions() > preempted_so_far {
            preempted_so_far = engine.aggregate_preemptions();
            let stats = engine.hbm_pool_stats();
            let w = &stats[0].workers[0];
            let it = o.iteration.as_ref();
            eprintln!(
                "preempt t={:.3} total={} running={} waiting={} active_frac={:.4} batch={} prefill_tokens={}",
                o.time,
                preempted_so_far,
                w.running,
                w.waiting,
                w.active_or_reserved_bytes as f64 / w.capacity_bytes.max(1) as f64,
                it.map_or(0, |i| i.batch_size),
                it.map_or(0, |i| i
                    .progress
                    .iter()
                    .filter(|p| p.was_prefill)
                    .map(|p| p.num_tokens)
                    .sum::<u32>()),
            );
        }
        if let Some(it) = &o.iteration {
            iterations += 1;
            busy_s += it.iteration_time;
            let finished: std::collections::HashSet<&str> =
                o.completions.iter().map(|c| c.request_id.as_str()).collect();
            for p in it.progress.iter().filter(|p| !p.was_prefill) {
                let terminal = finished.contains(&*p.request_id);
                if !terminal {
                    acc_tokens += u64::from(p.num_output);
                    acc_passes += 1;
                }
                if let Some(log) = pass_log.as_mut() {
                    writeln!(
                        log,
                        "{:.9} {} {} {} {}",
                        it.end_time, p.request_id, p.num_tokens, p.num_output, u8::from(terminal)
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
            for p in &it.progress {
                if p.num_output == 0 {
                    continue;
                }
                if let Some(prev) = last_emit.insert(p.request_id.clone(), it.end_time) {
                    itl.push(it.end_time - prev);
                }
            }
        }
        if o.time >= next_sample {
            next_sample = o.time + cfg.kv_sample_s;
            for pool in engine.hbm_pool_stats() {
                for w in pool.workers {
                    kv_capacity_bytes = w.capacity_bytes;
                    let cap = w.capacity_bytes.max(1) as f64;
                    kv_active.push(w.active_or_reserved_bytes as f64 / cap);
                    kv_resident.push(w.resident_prefix_bytes as f64 / cap);
                }
            }
        }
        if !o.failed.is_empty() {
            return Err(format!(
                "{} requests failed in a failure-free run",
                o.failed.len()
            ));
        }
        for c in o.completions {
            last_emit.remove(c.request_id.as_str());
            let line = *line_of
                .get(&c.request_id)
                .ok_or_else(|| format!("unknown completion {}", c.request_id))?;
            if c.rejected {
                return Err(format!("request {} rejected", c.request_id));
            }
            done.push(Done {
                line,
                id: c.request_id.clone(),
                arrival_s: c.arrival_time,
                input_tokens: c.num_prompt_tokens,
                output_tokens: c.num_output_tokens,
                cached_tokens: c.num_cached_tokens,
                first_token_s: c.first_token_time,
                completion_s: c.completion_time,
                worker: c.worker,
                preemptions: c.num_preemptions,
                admitted_s: c.lookup.as_ref().map(|l| l.at),
                admissions: c.lookup.as_ref().map_or(0, |l| l.lookups),
            });
        }
    }
    let sim_s = engine.current_time();
    if let Some(log) = &pricer.step_log {
        log.lock()
            .expect("step log lock")
            .flush()
            .map_err(|e| format!("step log: {e}"))?;
    }
    done.sort_by_key(|d| d.line);
    if done.len() != submitted {
        return Err(format!("{} of {submitted} requests completed", done.len()));
    }

    std::fs::create_dir_all(out).map_err(|e| format!("mkdir {}: {e}", out.display()))?;
    let mut w = std::io::BufWriter::new(
        std::fs::File::create(out.join("requests.jsonl")).map_err(|e| e.to_string())?,
    );
    let (mut ttft, mut tpot, mut e2e) = (Vec::new(), Vec::new(), Vec::new());
    let (mut cached, mut input, mut output) = (0u64, 0u64, 0u64);
    let mut preemptions = 0u64;
    let (mut first_arrival, mut last_completion) = (f64::INFINITY, 0.0_f64);
    for d in &done {
        let t = d.first_token_s - d.arrival_s;
        let e = d.completion_s - d.arrival_s;
        let p = (d.output_tokens > 1)
            .then(|| (d.completion_s - d.first_token_s) / f64::from(d.output_tokens - 1));
        ttft.push(t);
        e2e.push(e);
        if let Some(p) = p {
            tpot.push(p);
        }
        cached += u64::from(d.cached_tokens);
        input += u64::from(d.input_tokens);
        output += u64::from(d.output_tokens);
        preemptions += u64::from(d.preemptions);
        first_arrival = first_arrival.min(d.arrival_s);
        last_completion = last_completion.max(d.completion_s);
        let rec = json!({
            "line": d.line, "id": d.id, "arrival_s": d.arrival_s,
            "input_tokens": d.input_tokens, "output_tokens": d.output_tokens,
            "cached_tokens": d.cached_tokens, "ttft_s": t, "tpot_s": p, "e2e_s": e,
            "first_token_s": d.first_token_s, "completion_s": d.completion_s,
            "worker": d.worker, "preemptions": d.preemptions,
            "last_admitted_s": d.admitted_s, "admissions": d.admissions,
        });
        writeln!(w, "{rec}").map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;

    let makespan = (last_completion - first_arrival).max(f64::MIN_POSITIVE);
    let calls = pricer.calls.load(Ordering::Relaxed);
    let wall_s = wall.elapsed().as_secs_f64();
    let summary = json!({
        "schema": "spotlab.ff_summary.v1",
        "requests": done.len(),
        "offered_input_tokens": offered_in,
        "offered_output_tokens": offered_out,
        "input_tokens": input,
        "output_tokens": output,
        "cached_tokens": cached,
        "prefix_hit_rate": cached as f64 / input.max(1) as f64,
        "ttft_s": summarize(ttft),
        "tpot_s": summarize(tpot),
        "itl_s": summarize(itl),
        "e2e_s": summarize(e2e),
        "makespan_s": makespan,
        "sim_end_s": sim_s,
        "input_throughput_tok_s": input as f64 / makespan,
        "output_throughput_tok_s": output as f64 / makespan,
        "request_throughput_rps": done.len() as f64 / makespan,
        "iterations": iterations,
        "busy_s": busy_s,
        "preemptions": preemptions,
        "kv": {
            "block_size": b_kv,
            "blocks_per_replica": cfg.kv_blocks,
            "block_bytes": model.kv_block_bytes(b_kv),
            "capacity_bytes": kv_capacity_bytes,
            "active_frac": summarize(kv_active),
            "resident_prefix_frac": summarize(kv_resident),
        },
        "pricer": {
            "dispatch": dispatch,
            "calls": calls,
            "mean_call_us": pricer.nanos.load(Ordering::Relaxed) as f64 / calls.max(1) as f64 / 1e3,
            "load_s": load_s,
        },
        "wall_s": wall_s,
        // SPOTLAB: patch 16 (spec).
        "speculation": spec_role.as_ref().map(|s| json!({
            "method": s.method, "nextn": s.nextn, "seed": cfg.seed,
            "mean_accepted_per_decode_pass": acc_tokens as f64 / acc_passes.max(1) as f64,
            "decode_passes": acc_passes,
        })),
    });
    if let Some(log) = pass_log.as_mut() {
        log.flush().map_err(|e| e.to_string())?;
    }
    std::fs::write(
        out.join("summary.json"),
        serde_json::to_string_pretty(&summary).unwrap() + "\n",
    )
    .map_err(|e| e.to_string())?;
    let mut manifest = json!({
        "schema": "spotlab.ff_manifest.v1",
        "il_patches": IL_PATCHES,
        "config": cfg_path.display().to_string(),
        "workload": cfg.workload, "workload_source": meta.source,
        "workload_source_version": meta.source_version,
        "t_end_s": cfg.t_end_s, "model": model.name, "hardware": cfg.hardware,
        "tp": cfg.tp, "dp_attention": cfg.dp_attention, "replicas": cfg.replicas, "router": format!("{router:?}"),
        "scheduler": sync_debug(&sched),
        "spec": cfg.spec, "systems": cfg.systems,
        "composition": "replay", "copy_index": 0,
    });
    if let Some(scheduling) = scheduling_manifest(&sched) {
        manifest["scheduling"] = scheduling;
    }
    std::fs::write(
        out.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap() + "\n",
    )
    .map_err(|e| e.to_string())?;
    eprintln!(
        "{} requests, sim {:.1}s, {} iterations, {} pricer calls ({:.1} us), wall {:.1}s",
        done.len(),
        sim_s,
        iterations,
        calls,
        pricer.nanos.load(Ordering::Relaxed) as f64 / calls.max(1) as f64 / 1e3,
        wall_s
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sync engine's manifest `scheduler` text is the pre-async `Debug` form (no async
    /// fields); an opted-in one keeps them, and `normalize_async` makes `false` sync.
    #[test]
    fn sync_scheduler_text_has_no_async_fields() {
        let mut s: SchedulerConfig =
            toml::from_str("max_num_batched_tokens = 8192\nmax_num_seqs = 64\npolicy = \"fcfs\"\nenable_chunked_prefill = true\nblock_size = 64\nasync_scheduling = false\n").unwrap();
        s.normalize_async();
        let text = sync_debug(&s);
        assert!(!text.contains("async_scheduling") && !text.contains("}, async_stop"), "{text}");
        assert!(text.starts_with("SchedulerConfig {") && text.ends_with("} }"), "{text}");
        assert_eq!(text, format!("{s:?}").replace(", async_scheduling: None, async_stop: None }", " }"));
        assert!(scheduling_manifest(&s).is_none());
        s.async_scheduling = Some(true);
        s.normalize_async();
        assert!(sync_debug(&s).contains("async_scheduling: Some(true), async_stop: Some(Eos) }"));
        assert_eq!(scheduling_manifest(&s).unwrap()["async_stop"], "eos");
    }
}
