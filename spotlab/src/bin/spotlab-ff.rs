//! `spotlab-ff`: failure-free runner (arch.md §9 consistency check, §10.1
//! runtime feasibility). Drives IL with AISim step timing over a
//! `workload.request.v2` file and writes per-request results plus a summary.
//!
//! ```text
//! spotlab-ff <run.toml> <out_dir>
//! ```
//!
//! `run.toml`:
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
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use inference_lab::compute::{RankBatch, StepPricer};
use inference_lab::config::{
    ClusterSpec, ModelSpec, ParallelConfig, RouterConfig, SchedulerConfig,
};
use inference_lab::simulation::{Engine, Topology};
use serde::Deserialize;
use serde_json::json;
use spotlab::pricer::{dispatch_name, AisimPricer};
use spotlab::stats::summarize;
use spotlab::workload::blocks;
use spotlab_core::workload::sources::{RequestComposition, RequestFile, RequestSource, Window};
use spotlab_core::EventStream;

/// IL patches compiled into this build (arch.md §11.2).
const IL_PATCHES: &[&str] = &["1", "2", "2b", "3", "5", "6", "16"];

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
    roles: std::collections::BTreeMap<String, spotlab::driver::config::RoleExtras>,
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

fn resolve(base: &Path, p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base.join(p)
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

fn run(cfg_path: &Path, out: &Path) -> Result<(), String> {
    let wall = Instant::now();
    let text = std::fs::read_to_string(cfg_path)
        .map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
    let cfg: RunConfig =
        toml::from_str(&text).map_err(|e| format!("{}: {e}", cfg_path.display()))?;
    // Paths are relative to the current directory.
    let base = std::env::current_dir().map_err(|e| e.to_string())?;

    let model_path = resolve(&base, &cfg.model);
    let model: ModelSpec = toml::from_str(
        &std::fs::read_to_string(&model_path)
            .map_err(|e| format!("read {}: {e}", model_path.display()))?,
    )
    .map_err(|e| format!("{}: {e}", model_path.display()))?;
    model.validate()?;

    let workload_path = resolve(&base, &cfg.workload);
    let file = RequestFile::open(&workload_path).map_err(|e| e.to_string())?;
    let meta = file.meta().clone();
    // `source_version` is not part of the core sidecar struct; read it for the manifest.
    let source_version: Option<String> = std::fs::read_to_string(
        spotlab_core::workload::sources::meta_path(&workload_path),
    )
    .ok()
    .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
    .and_then(|v| v.get("source_version").and_then(|x| x.as_str()).map(String::from));
    if meta.max_context != u64::from(model.max_seq_len) {
        return Err(format!(
            "workload max_context {} != model max context {} (schemas §1.1)",
            meta.max_context, model.max_seq_len
        ));
    }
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

    let mut sched = cfg.scheduler.clone();
    let b_kv = blocks::hashing_block_size(sched.block_size);
    sched.block_size = b_kv;
    sched.max_model_len = Some(model.max_seq_len);
    // The KV manager counts blocks of `kv_block_bytes` (content KV of a
    // block); `kv_storage_bytes` adds the sliding-window bytes and would
    // over-size capacity for windowed models (DeepSeek-V4: 4.1x).
    let kv_block_bytes = model.kv_block_bytes(b_kv);
    sched.kv_cache_capacity = cfg.kv_blocks * kv_block_bytes;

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
        return Err(format!("[roles.{k}]: spotlab-ff runs the aggregated role only"));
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
    let mut last_emit: HashMap<String, f64> = HashMap::new();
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
                let terminal = finished.contains(p.request_id.as_str());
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
            last_emit.remove(&c.request_id);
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
            "block_bytes": kv_block_bytes,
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
    let manifest = json!({
        "schema": "spotlab.ff_manifest.v1",
        "il_patches": IL_PATCHES,
        "config": cfg_path.display().to_string(),
        "workload": cfg.workload, "workload_source": meta.source,
        "workload_source_version": source_version,
        "t_end_s": cfg.t_end_s, "model": model.name, "hardware": cfg.hardware,
        "tp": cfg.tp, "dp_attention": cfg.dp_attention, "replicas": cfg.replicas, "router": format!("{router:?}"),
        "scheduler": format!("{sched:?}"),
        "spec": cfg.spec, "systems": cfg.systems,
        "composition": "replay", "copy_index": 0,
    });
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

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [cfg, out] = args.as_slice() else {
        eprintln!("usage: spotlab-ff <run.toml> <out_dir>");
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
