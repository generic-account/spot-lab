//! SpotLab step-0 spike (arch.md §8.5, §11.3): load a compiled AISim
//! `EngineSpec` and price IL-shaped batches with
//! `Engine::forward_pass_time_ms`, directly from Rust.
//!
//! ```text
//! aisim_probe info  <spec.bin> <systems_root>
//! aisim_probe grid  <spec.bin> <systems_root>
//! aisim_probe eval  <spec.bin> <systems_root> <batches.json>
//! aisim_probe bench <spec.bin> <systems_root> [calls_per_case]
//! ```
//!
//! `batches.json` is a JSON array of `[num_prefill_requests,
//! sum_prefill_tokens, sum_prefill_kv_tokens, num_decode_requests,
//! sum_decode_kv_tokens]` rows (raw single-rank FPM aggregates). `eval`
//! prints one JSON array of `{"ms": f64}` / `{"err": str}` in the same order.

use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use aisim_core::perfmodel::engine::runtime::{Engine, IterationDispatch};
use aisim_core::{ForwardPassMetrics, ScheduledRequestMetrics};

// AisimPricer shares one engine across rayon workers behind
// `Arc<dyn StepPricer>` (arch.md §8.5), so the engine must be Send + Sync.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Engine>();
};

/// Raw single-rank FPM aggregates, in `ScheduledRequestMetrics` units.
#[derive(Clone, Copy, Debug, Default)]
struct Batch {
    num_prefill: u32,
    prefill_tokens: u32,
    prefill_kv: u32,
    num_decode: u32,
    decode_kv: u32,
}

impl Batch {
    fn metrics(self) -> ForwardPassMetrics {
        ForwardPassMetrics {
            scheduled_requests: ScheduledRequestMetrics {
                num_prefill_requests: self.num_prefill,
                sum_prefill_tokens: self.prefill_tokens,
                sum_prefill_kv_tokens: self.prefill_kv,
                num_decode_requests: self.num_decode,
                sum_decode_kv_tokens: self.decode_kv,
                ..Default::default()
            },
            ..Default::default()
        }
    }
}

/// IL-side description of one rank's step, before AISim's decode-KV encoding.
#[derive(Clone, Copy, Debug)]
struct Step {
    /// Prefill chunks scheduled this step (requests, new tokens, cached prefix tokens).
    prefill: Option<(u32, u32, u32)>,
    /// Decode requests and their mean context length, including the current token.
    decode: Option<(u32, u32)>,
}

/// Encodes an IL step for `dispatch`, as AISim replay's `rank_query` does
/// (python.rs ~1443): Operations reads `B * verify_width` requests at the
/// integer mean context; WholeModel reads total past KV (`Σctx − B`).
/// The WholeModel KV-bound clamp is omitted (the probe stays below it).
fn encode(dispatch: IterationDispatch, step: Step) -> Option<Batch> {
    let mut batch = Batch::default();
    if let Some((requests, new_tokens, prefix)) = step.prefill {
        batch.num_prefill = requests;
        batch.prefill_tokens = new_tokens;
        batch.prefill_kv = prefix;
    }
    if let Some((requests, mean_ctx)) = step.decode {
        let (num, kv) = match dispatch {
            IterationDispatch::Operations { verify_width, .. } => {
                let num = requests.checked_mul(verify_width)?;
                (num, num.checked_mul(mean_ctx)?)
            }
            IterationDispatch::WholeModel { .. } => (requests, requests.checked_mul(mean_ctx)?.checked_sub(requests)?),
            IterationDispatch::Unsupported => return None,
        };
        batch.num_decode = num;
        batch.decode_kv = kv;
    }
    Some(batch)
}

fn dispatch_name(dispatch: IterationDispatch) -> String {
    match dispatch {
        IterationDispatch::Unsupported => "Unsupported".to_owned(),
        IterationDispatch::WholeModel { sd_round } => format!("WholeModel{{sd_round:{sd_round}}}"),
        IterationDispatch::Operations { verify_width, mixed } => {
            format!("Operations{{verify_width:{verify_width},mixed:{mixed}}}")
        }
    }
}

fn price(engine: &Engine, batch: Batch) -> Result<f64, String> {
    engine
        .forward_pass_time_ms(&[batch.metrics()])
        .map_err(|e| e.to_string())
}

fn load(spec: &Path, systems: &Path) -> Result<(Engine, Duration, Duration), String> {
    let bytes = std::fs::read(spec).map_err(|e| format!("read {}: {e}", spec.display()))?;
    let t0 = Instant::now();
    let engine = Engine::from_spec_bytes(&bytes, systems).map_err(|e| e.to_string())?;
    let load = t0.elapsed();
    // The perf database parses parquet tables lazily on first query.
    let t1 = Instant::now();
    let _ = price(
        &engine,
        Batch {
            num_decode: 1,
            decode_kv: 1024,
            ..Default::default()
        },
    );
    Ok((engine, load, t1.elapsed()))
}

fn cmd_info(engine: &Engine, load: Duration, first: Duration) {
    let dispatch = engine.iteration_dispatch();
    println!("dispatch            {}", dispatch_name(dispatch));
    println!("mixed_ops_supported {}", engine.mixed_ops_supported());
    println!("nextn               {}", engine.nextn());
    println!("from_spec_bytes     {:.1} ms", load.as_secs_f64() * 1e3);
    println!("first call (lazy DB){:>8.1} ms", first.as_secs_f64() * 1e3);
}

fn grid_steps() -> Vec<(String, Step)> {
    let mut steps = Vec::new();
    for &tokens in &[128u32, 512, 2048, 8192] {
        steps.push((
            format!("prefill 1x{tokens}"),
            Step {
                prefill: Some((1, tokens, 0)),
                decode: None,
            },
        ));
    }
    steps.push((
        "prefill 4x1024".into(),
        Step {
            prefill: Some((4, 4096, 0)),
            decode: None,
        },
    ));
    steps.push((
        "prefill chunk 2048 @prefix 6144".into(),
        Step {
            prefill: Some((1, 2048, 6144)),
            decode: None,
        },
    ));
    for &b in &[1u32, 8, 32, 64, 128, 256] {
        for &ctx in &[512u32, 2048, 8192] {
            steps.push((
                format!("decode B={b} ctx={ctx}"),
                Step {
                    prefill: None,
                    decode: Some((b, ctx)),
                },
            ));
        }
    }
    for &(chunk, b, ctx) in &[
        (512u32, 32u32, 2048u32),
        (2048, 64, 2048),
        (2048, 128, 4096),
        (8192, 16, 1024),
    ] {
        steps.push((
            format!("mixed chunk={chunk} + decode B={b} ctx={ctx}"),
            Step {
                prefill: Some((1, chunk, 0)),
                decode: Some((b, ctx)),
            },
        ));
    }
    steps
}

fn cmd_grid(engine: &Engine) {
    let dispatch = engine.iteration_dispatch();
    println!("{:<44} {:>36} {:>12}", "step", "fpm [np,pt,pkv,nd,dkv]", "ms");
    for (name, step) in grid_steps() {
        let Some(batch) = encode(dispatch, step) else {
            println!("{name:<44} {:>36} {:>12}", "-", "unencodable");
            continue;
        };
        let fpm = format!(
            "[{},{},{},{},{}]",
            batch.num_prefill, batch.prefill_tokens, batch.prefill_kv, batch.num_decode, batch.decode_kv
        );
        match price(engine, batch) {
            Ok(ms) => println!("{name:<44} {fpm:>36} {ms:>12.4}"),
            Err(e) => println!("{name:<44} {fpm:>36}  ERR {e}"),
        }
    }
}

fn cmd_eval(engine: &Engine, batches: &Path) -> Result<(), String> {
    let text = std::fs::read_to_string(batches).map_err(|e| format!("read {}: {e}", batches.display()))?;
    let rows: Vec<[u32; 5]> = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let out: Vec<serde_json::Value> = rows
        .into_iter()
        .map(|[np, pt, pkv, nd, dkv]| {
            let batch = Batch {
                num_prefill: np,
                prefill_tokens: pt,
                prefill_kv: pkv,
                num_decode: nd,
                decode_kv: dkv,
            };
            match price(engine, batch) {
                Ok(ms) => serde_json::json!({ "ms": ms }),
                Err(e) => serde_json::json!({ "err": e }),
            }
        })
        .collect();
    println!("{}", serde_json::Value::Array(out));
    Ok(())
}

/// Tiny deterministic xorshift so the probe needs no RNG dependency.
struct XorShift(u64);
impl XorShift {
    fn next(&mut self, lo: u32, hi: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        lo + (self.0 % u64::from(hi - lo + 1)) as u32
    }
}

fn summarize(name: &str, mut samples: Vec<f64>) {
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    let mean = samples.iter().sum::<f64>() / n as f64;
    let q = |p: f64| samples[((n - 1) as f64 * p).round() as usize];
    println!(
        "{name:<40} n={n:<6} mean={mean:>9.2}  p50={:>9.2}  p90={:>9.2}  p99={:>9.2}  max={:>9.2}  (µs)",
        q(0.5),
        q(0.9),
        q(0.99),
        samples[n - 1]
    );
}

fn cmd_bench(engine: &Engine, calls: usize) {
    let dispatch = engine.iteration_dispatch();
    let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
    // Each case draws a fresh mean context (and hence KV total) per call, so
    // the engine's exact-metrics rank memo misses as it would in IL.
    type Gen = Box<dyn Fn(&mut XorShift) -> Step>;
    let cases: Vec<(&str, Gen)> = vec![
        (
            "decode B=32 (ctx 256..8192)",
            Box::new(|r| Step {
                prefill: None,
                decode: Some((32, r.next(256, 8192))),
            }),
        ),
        (
            "decode B=128 (ctx 256..8192)",
            Box::new(|r| Step {
                prefill: None,
                decode: Some((128, r.next(256, 8192))),
            }),
        ),
        (
            "decode B=1..256 (ctx 256..8192)",
            Box::new(|r| {
                let b = r.next(1, 256);
                Step {
                    prefill: None,
                    decode: Some((b, r.next(256, 8192))),
                }
            }),
        ),
        (
            "prefill 1x(64..8192)",
            Box::new(|r| Step {
                prefill: Some((1, r.next(64, 8192), 0)),
                decode: None,
            }),
        ),
        (
            "mixed chunk 2048 + decode B=1..128",
            Box::new(|r| {
                let b = r.next(1, 128);
                Step {
                    prefill: Some((1, 2048, r.next(0, 8192))),
                    decode: Some((b, r.next(256, 8192))),
                }
            }),
        ),
    ];
    for (name, generate) in &cases {
        // Warm the case's lookup tables, then time memo-missing calls.
        for _ in 0..50 {
            if let Some(b) = encode(dispatch, generate(&mut rng)) {
                let _ = price(engine, b);
            }
        }
        let mut samples = Vec::with_capacity(calls);
        let mut errors = 0usize;
        for _ in 0..calls {
            let Some(batch) = encode(dispatch, generate(&mut rng)) else {
                continue;
            };
            let t = Instant::now();
            let r = price(engine, batch);
            samples.push(t.elapsed().as_secs_f64() * 1e6);
            errors += usize::from(r.is_err());
        }
        if samples.is_empty() {
            println!("{name:<40} unencodable for {}", dispatch_name(dispatch));
        } else {
            summarize(name, samples);
            if errors > 0 {
                println!("{:<40} {errors} calls returned errors", "");
            }
        }
    }
    // Memo-hit reference: the identical batch repeated.
    let fixed = encode(
        dispatch,
        Step {
            prefill: None,
            decode: Some((64, 2048)),
        },
    );
    if let Some(batch) = fixed {
        let samples = (0..calls)
            .map(|_| {
                let t = Instant::now();
                let _ = price(engine, batch);
                t.elapsed().as_secs_f64() * 1e6
            })
            .collect();
        summarize("decode B=64 ctx=2048 repeated (memo hit)", samples);
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let usage = "usage: aisim_probe <info|grid|eval|bench> <spec.bin> <systems_root> [batches.json|calls]";
    let [cmd, spec, systems, rest @ ..] = args else {
        return Err(usage.into());
    };
    let (engine, load_time, first) = load(Path::new(spec), Path::new(systems))?;
    match cmd.as_str() {
        "info" => {
            cmd_info(&engine, load_time, first);
            // A second engine on the same DB identity reuses parsed tables.
            let t = Instant::now();
            let (_again, l2, f2) = load(Path::new(spec), Path::new(systems))?;
            println!(
                "second engine       {:.1} ms load + {:.1} ms first call ({:.1} ms total)",
                l2.as_secs_f64() * 1e3,
                f2.as_secs_f64() * 1e3,
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        "grid" => cmd_grid(&engine),
        "eval" => cmd_eval(&engine, Path::new(rest.first().ok_or(usage)?))?,
        "bench" => {
            let calls = rest
                .first()
                .map_or(Ok(2000), |s| s.parse())
                .map_err(|e| format!("calls: {e}"))?;
            cmd_bench(&engine, calls);
        }
        _ => return Err(usage.into()),
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
