//! `spotlab-run` / `spotlab-refstats` end to end (IL roofline timing): per-role P/D engines
//! with different GPUs, `hardware = "auto"` on the g6e / g7e shapes, the weight-source
//! semantics (per-client / aggregate, removed alias), and `refstats.v1`.

use std::path::{Path, PathBuf};
use std::process::Command;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("spotlab-engines-cli-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn cleanup(dir: &Path) {
    if std::env::var_os("SPOTLAB_KEEP").is_none() {
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// 60 requests over 90 s (as in run_cli.rs).
fn write_workload(dir: &Path) -> PathBuf {
    let mut lines = String::new();
    for k in 0..60u64 {
        let input = 1000 + 37 * k as u32;
        let n = input.div_ceil(512);
        let blocks: Vec<String> = (0..n as u64)
            .map(|j| if j == 0 && k % 3 == 0 { 0 } else { 1 + 100 * k + j }.to_string())
            .collect();
        lines += &format!(
            "{{\"id\":\"{k:08}\",\"arrival_s\":{},\"input_tokens\":{input},\"output_tokens\":{},\"blocks\":[{}]}}\n",
            k as f64 * 1.5,
            50 + 13 * k,
            blocks.join(",")
        );
    }
    let path = dir.join("w.jsonl");
    std::fs::write(&path, lines).unwrap();
    std::fs::write(
        dir.join("w.meta.json"),
        r#"{"schema":"workload.request.v2","source":"synthetic","block_size":512,"hash_scope":"global",
            "max_context":131072,"context_policy":"filter_requests","duration_s":90.0}"#,
    )
    .unwrap();
    path
}

const SCHED: &str = r#"[engine.scheduler]
max_num_batched_tokens = 8192
max_num_seqs = 64
enable_chunked_prefill = true
block_size = 64
policy = "fcfs"
"#;

/// A run.v2 config: `engine` = the `[engine]` keys after `model` (plus subtables), `candidate`
/// = the role tables, `network` = `[network]` body, `env` = `[environment]` body.
fn config(dir: &Path, engine: &str, candidate: &str, network: &str, env: &str) -> PathBuf {
    let w = write_workload(dir);
    let r = repo();
    let text = format!(
        r#"
schema = "run.v2"
experiment = "engines-test"
mode = "long_horizon"
rep = 1
seed_base = 7
provider = "{prov}"
zone = "us-east-1a"

[engine]
model = "{model}"
{engine}

[workload]
file = "{w}"
composition = {{ op = "replay" }}

[windows]
t_warm_s = 0
t_end_s = 90

[[slo]]
name = "interactive"
ttft = {{ a_s = 2.0, b_s_per_input_token = 1e-4 }}
tpot_max_s = 0.1

[timeouts]
t_abandon_s = 600

[candidate]
policy = "drain"
{candidate}

[lifecycle]
boot_s = 10
init_s = 5
promotion_latency_s = 3

[network]
{network}

[runs]
artifacts = {{ requests = "full" }}

[environment]
victim = "fraction"
notice = {{ lead_s = 30 }}
discount = 0.6
{env}
"#,
        prov = r.join("providers/aws.toml").display(),
        model = r.join("catalog/models/llama-3.1-8b-instruct.toml").display(),
        w = w.display(),
    );
    let p = dir.join("run.toml");
    std::fs::write(&p, text).unwrap();
    p
}

fn run(cfg: &Path, out: &Path) {
    let o = Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
        .arg(cfg)
        .arg(out)
        .output()
        .unwrap();
    assert!(
        o.status.success(),
        "spotlab-run failed: {}",
        String::from_utf8_lossy(&o.stderr)
    );
}

fn try_run(cfg: &Path, out: &Path) -> bool {
    Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
        .arg(cfg)
        .arg(out)
        .stderr(std::process::Stdio::null())
        .status()
        .unwrap()
        .success()
}

fn json(path: &Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn jsonl(path: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

/// Every counted request completed (the e2e histogram holds all 60).
fn all_completed(out: &Path) {
    let s = json(&out.join("summary.json"));
    assert_eq!(s["n_counted"], 60);
    let total: u64 = s["hist"]["e2e"]["counts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_u64().unwrap())
        .sum();
    assert_eq!(total, 60, "every counted request completed");
}

const NO_EVENTS: &str = "availability = \"always\"\nprocess = { name = \"none\" }";

/// P/D with an H100 prefill pool (p5.48xlarge, explicit `h100`) and an H200 decode pool
/// (p5en.48xlarge, `hardware = "auto"`), each with its own KV capacity and batch cap: failure
/// free, then with one decode eviction (Drain replaces it).
#[test]
fn pd_h100_prefill_h200_decode() {
    let dir = tmp("pd");
    let engine = format!(
        "hardware = \"h100\"\nkv_blocks = 4000\n{SCHED}\
         [engine.decode]\nhardware = \"auto\"\nkv_blocks = 9000\nscheduler = {{ max_num_seqs = 128 }}\n"
    );
    let candidate = r#"[candidate.prefill]
instance_type = "p5.48xlarge"
tp = 4
replicas = 2
spot_fraction = 0.0
[candidate.decode]
instance_type = "p5en.48xlarge"
tp = 4
replicas = 4
spot_fraction = 0.5"#;
    let ff = dir.join("ff");
    run(&config(&dir, &engine, candidate, "", NO_EVENTS), &ff);
    all_completed(&ff);
    let m = json(&ff.join("manifest.json"));
    let eng = m["components"]["engine"].as_array().unwrap();
    assert_eq!(eng.len(), 2);
    assert_eq!(eng[0]["role"], "prefill");
    assert_eq!(eng[0]["il_hardware"], "H100");
    assert_eq!(eng[0]["kv_blocks"], 4000);
    assert_eq!(eng[0]["max_num_seqs"], 64);
    assert_eq!(eng[1]["role"], "decode");
    assert_eq!(eng[1]["hardware"], "auto");
    assert!(eng[1]["il_hardware"].as_str().unwrap().starts_with("H200"));
    assert_eq!(eng[1]["kv_blocks"], 9000);
    assert_eq!(eng[1]["max_num_seqs"], 128);
    assert_eq!(eng[1]["memory_capacity"], 141u64 * 1_073_741_824);
    // Requests were handed off from prefill to decode (KV over IL's P/D path).
    let reqs = {
        let raw = std::fs::read(ff.join("requests.jsonl.zst")).unwrap();
        let text = String::from_utf8(zstd::decode_all(&raw[..]).unwrap()).unwrap();
        text.lines().count()
    };
    assert_eq!(reqs, 60);

    // One eviction of the decode pool's spot instance at t = 20.
    let ev = r#"availability = "windowed"
process = { name = "scripted", events = [ { event_id = 5, t_s = 20.0, pool = "p5en.48xlarge|us-east-1a|spot", severity = { kind = "fraction", value = 1.0 } } ] }"#;
    let out = dir.join("evict");
    run(&config(&dir, &engine, candidate, "", ev), &out);
    all_completed(&out);
    let inst = jsonl(&out.join("instances.jsonl"));
    let killed: Vec<_> = inst.iter().filter(|i| i["end_kind"] == "provider_kill").collect();
    assert_eq!(killed.len(), 1);
    assert_eq!(killed[0]["pool"], "p5en.48xlarge|us-east-1a|spot");
    assert_eq!(killed[0]["role"], "decode");
    // Drain launched a decode replacement of the same type.
    assert!(inst
        .iter()
        .any(|i| i["role"] == "decode" && i["id"].as_u64().unwrap() >= 3));
    // Different block sizes across roles are rejected.
    let bad = format!("{engine}[engine.prefill]\nscheduler = {{ block_size = 128 }}\n");
    assert!(!try_run(&config(&dir, &bad, candidate, "", NO_EVENTS), &dir.join("bad")));
    // Role subtables on an aggregated candidate are rejected.
    let agg = r#"[candidate.aggregated]
instance_type = "p5.48xlarge"
tp = 4
replicas = 2
spot_fraction = 0.0"#;
    assert!(!try_run(&config(&dir, &engine, agg, "", NO_EVENTS), &dir.join("bad2")));
    cleanup(&dir);
}

/// `hardware = "auto"` runs the L40S (g6e: 1 and 4 GPUs) and RTX PRO 6000 (g7e: 1 and 2 GPUs)
/// shapes without hand-written hardware; the catalog weight source applies per type.
#[test]
fn auto_hardware_g6e_and_g7e_shapes() {
    let dir = tmp("auto");
    let engine = format!("hardware = \"auto\"\nkv_blocks = 1000\n{SCHED}");
    for (ty, tp, replicas, per_client, from) in [
        ("g6e.xlarge", 1, 1, 48.0, "default"),
        ("g6e.12xlarge", 1, 4, 40.0, "catalog"),
        ("g7e.2xlarge", 1, 1, 48.0, "default"),
        ("g7e.12xlarge", 2, 1, 48.0, "default"),
    ] {
        let candidate = format!(
            "[candidate.aggregated]\ninstance_type = \"{ty}\"\ntp = {tp}\nreplicas = {replicas}\n\
             spot_fraction = 1.0"
        );
        let out = dir.join(ty);
        run(&config(&dir, &engine, &candidate, "", NO_EVENTS), &out);
        all_completed(&out);
        let m = json(&out.join("manifest.json"));
        let wl = &m["components"]["weight_load"][0];
        assert_eq!(wl["per_client_from"], from, "{ty}");
        let pc = wl["per_client_bytes_per_s"].as_f64().unwrap();
        assert!((pc - per_client * 1e9 / 8.0).abs() < 1.0, "{ty}: {pc}");
        assert!(wl["aggregate_bytes_per_s"].is_null(), "default aggregate = inf");
        assert!(m["warnings"].as_array().unwrap().is_empty());
        let eng = &m["components"]["engine"][0];
        let gpus = if ty.starts_with("g6e.12") { 4 } else if ty == "g7e.12xlarge" { 2 } else { 1 };
        assert_eq!(eng["gpus_per_node"], gpus, "{ty}");
    }
    // An explicit name whose node size does not match the instance is rejected.
    let bad = format!("hardware = \"l40s\"\nkv_blocks = 1000\n{SCHED}");
    let c = "[candidate.aggregated]\ninstance_type = \"g6e.xlarge\"\ntp = 1\nreplicas = 1\nspot_fraction = 1.0";
    assert!(!try_run(&config(&dir, &bad, c, "", NO_EVENTS), &dir.join("bad")));
    cleanup(&dir);
}

const P5_AGG: &str = r#"[candidate.aggregated]
instance_type = "p5.48xlarge"
tp = 4
replicas = 4
spot_fraction = 0.5"#;

/// Weight source: a per-client cap with no aggregate enters the flow cap; an explicit finite
/// aggregate is a shared edge; the removed `weight_source_gbps` alias is rejected.
#[test]
fn weight_source_semantics_in_the_manifest() {
    let dir = tmp("wsrc");
    let engine = format!("hardware = \"h100\"\nkv_blocks = 4000\n{SCHED}");
    let ev = r#"availability = "windowed"
process = { name = "scripted", events = [ { event_id = 5, t_s = 20.0, pool = "p5.48xlarge|us-east-1a|spot", severity = { kind = "fraction", value = 1.0 } } ] }"#;
    let out = dir.join("per_client");
    let net = "weight_source = { per_client_gbps = 80 }\ndeser_gbps = 1000";
    run(&config(&dir, &engine, P5_AGG, net, ev), &out);
    let m = json(&out.join("manifest.json"));
    assert!(m["warnings"].as_array().unwrap().is_empty());
    let wl = &m["components"]["weight_load"][0];
    assert_eq!(wl["per_client_from"], "config");
    assert_eq!(wl["per_client_bytes_per_s"], 10e9);
    assert!(wl["aggregate_bytes_per_s"].is_null());
    // Streaming, k = 2 TP4 replicas per p5: one fetch per replica, per-flow cap =
    // min(10 GB/s per client / k, 5 Gbps x streams, 125 GB/s host-capped deser / k).
    assert_eq!(wl["replicas_per_instance"], 2);
    assert_eq!(wl["fetches"], 2);
    let streams = wl["parallel_streams"].as_f64().unwrap();
    let cap = wl["flow_cap_bytes_per_s"].as_f64().unwrap();
    assert!((cap - (10e9f64 / 2.0).min(5e9 / 8.0 * streams)).abs() < 1.0, "{cap}");

    let out = dir.join("agg");
    let net = "weight_source = { per_client_gbps = 400, aggregate_gbps = 8 }\ndeser_gbps = 1000";
    run(&config(&dir, &engine, P5_AGG, net, ev), &out);
    let m = json(&out.join("manifest.json"));
    let wl = &m["components"]["weight_load"][0];
    assert_eq!(wl["aggregate_bytes_per_s"], 1e9);
    assert_eq!(wl["per_client_bytes_per_s"], 50e9);
    // The shared 1 GB/s edge binds the replacement's load: its 2 fetches each get half, so
    // idle load = 2 x bytes / 1 GB/s.
    let bytes = wl["bytes"].as_f64().unwrap();
    assert!((wl["idle_load_s"].as_f64().unwrap() - 2.0 * bytes / 1e9).abs() < 1e-6);
    assert!(m["warnings"].as_array().unwrap().is_empty());
    let alias = "weight_source_gbps = 80\ndeser_gbps = 1000";
    assert!(!try_run(&config(&dir, &engine, P5_AGG, alias, ev), &dir.join("bad")));
    cleanup(&dir);
}

/// Deserialization is per GPU worker process, up to a host cap, and moves one full copy per
/// replica; streaming fetches one copy per replica, download-then-deser one per instance.
#[test]
fn weight_load_deserializes_per_gpu_one_copy_per_replica() {
    let dir = tmp("wl_rpi");
    let engine = format!("hardware = \"h100\"\nkv_blocks = 4000\n{SCHED}");
    let run_wl = |name: &str, tp: u32, rpi: u32, replicas: u32, net: &str| {
        let cand = format!(
            "[candidate.aggregated]\ninstance_type = \"p5.48xlarge\"\ntp = {tp}\nreplicas = {replicas}\n\
             replicas_per_instance = {rpi}\nspot_fraction = 1.0"
        );
        let out = dir.join(name);
        run(&config(&dir, &engine, &cand, net, NO_EVENTS), &out);
        let m = json(&out.join("manifest.json"));
        let wl = m["components"]["weight_load"][0].clone();
        assert_eq!(wl["replicas_per_instance"], rpi, "{name}");
        assert_eq!(wl["deser_gpus"], tp * rpi, "{name}");
        let bytes = wl["bytes"].as_f64().unwrap();
        assert!((wl["deser_bytes"].as_f64().unwrap() - f64::from(rpi) * bytes).abs() < 1.0);
        wl
    };
    let f = |wl: &serde_json::Value, k: &str| wl[k].as_f64().unwrap();
    // 64 streams x 5 Gbps and 400 Gbps per client: only deserialization binds.
    let base = "weight_source = { per_client_gbps = 400 }\nparallel_streams = 64";

    // 1. Default per-GPU rate (auto = host cap x 1.1/4.3): 8 GPUs loading are host-capped at
    // 5 GB/s whether as one TP8 replica or 4 TP2 replicas; 4 copies take 4x as long, and
    // streaming fetches one copy per replica (4 flows of the full bytes, each at D / 4).
    let net = format!("{base}\ndeser_gbps = 40");
    let tp8 = run_wl("tp8", 8, 1, 1, &net);
    let tp2 = run_wl("tp2x4", 2, 4, 4, &net);
    assert!((f(&tp8, "deser_per_gpu_bytes_per_s") - 5e9 * 1.1 / 4.3).abs() < 1.0);
    for wl in [&tp8, &tp2] {
        assert!((f(wl, "deser_bytes_per_s") - 5e9).abs() < 1.0);
    }
    assert_eq!(tp8["fetches"], 1);
    assert_eq!(tp2["fetches"], 4);
    assert!((f(&tp2, "fetch_bytes") - 4.0 * f(&tp2, "bytes")).abs() < 1.0);
    assert!((f(&tp2, "flow_cap_bytes_per_s") - 5e9 / 4.0).abs() < 1.0);
    assert!((f(&tp8, "bytes") - f(&tp2, "bytes")).abs() < 1.0);
    let r = f(&tp2, "idle_load_s") / f(&tp8, "idle_load_s");
    assert!((r - 4.0).abs() < 1e-9, "{r}");

    // 2. Per-GPU rate below the cap (0.5 GB/s/GPU, cap 5 GB/s): one TP2 replica on 2 of the 8
    // GPUs loads at 2 x 0.5 = 1 GB/s, not the whole node's rate, and as fast as each of 4 TP2
    // replicas on all 8 GPUs (same shard per GPU).
    let net = format!("{base}\ndeser_gbps = 40\ndeser_gbps_per_gpu = 4");
    let one = run_wl("tp2x1", 2, 1, 1, &net);
    let four = run_wl("tp2x4_pg", 2, 4, 4, &net);
    assert!((f(&one, "deser_bytes_per_s") - 1e9).abs() < 1.0);
    assert!((f(&four, "deser_bytes_per_s") - 4e9).abs() < 1.0);
    let r = f(&four, "idle_load_s") / f(&one, "idle_load_s");
    assert!((r - 1.0).abs() < 1e-9, "{r}");
    // The pre-fix sensitivity: every instance deserializes at the host cap.
    let net_pi = format!("{net}\ndeser_scope = \"per_instance\"");
    let pi = run_wl("tp2x1_pi", 2, 1, 1, &net_pi);
    assert!((f(&pi, "deser_bytes_per_s") - 5e9).abs() < 1.0);
    assert!((f(&one, "idle_load_s") / f(&pi, "idle_load_s") - 5.0).abs() < 1e-9);

    // 3. Download-then-deserialize (shared local cache): one fetch per instance, then the 4
    // copies at D: deser_s = 4 x bytes / D.
    let net_dd = format!("{net}\nloader = \"download_then_deser\"");
    let dd = run_wl("tp2x4_dd", 2, 4, 4, &net_dd);
    assert_eq!(dd["fetches"], 1);
    assert!((f(&dd, "fetch_bytes") - f(&dd, "bytes")).abs() < 1.0);
    assert!((f(&dd, "deser_s") - 4.0 * f(&dd, "bytes") / 4e9).abs() < 1e-6);
    cleanup(&dir);
}

fn refstats(cfg: &Path, out: &Path, h: &str, d: &str) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_spotlab-refstats"))
        .arg(cfg)
        .args(["--horizon-s", h, "--replace-delay-s", d, "--out"])
        .arg(out)
        .output()
        .unwrap()
}

/// `spotlab-refstats`: deterministic `refstats.v1` over the run's environment and the same
/// warm-start fleet slots `spotlab-run` builds.
#[test]
fn refstats_matches_the_run_fleet_and_is_deterministic() {
    let dir = tmp("refstats");
    let fit = dir.join("fit.json");
    std::fs::write(
        &fit,
        r#"{"schema":"env.fit.v2","model":"regime_compound_k2","fitted_on":["test"],
            "params":{"pi_T":0.1,"kappa":8.0,"tau_T_s":3600.0,
              "severity":{"C":{"mean":0.3,"conc":4.0},"T":{"mean":0.5,"conc":2.0}}},
            "h_estimate_per_instance_day":1.4}"#,
    )
    .unwrap();
    let env = format!(
        "availability = \"windowed\"\nprocess = {{ name = \"regime_compound_k2\", fit = \"{}\" }}\n\
         h_per_instance_day = 20.0",
        fit.display()
    );
    let engine = format!("hardware = \"h100\"\nkv_blocks = 4000\n{SCHED}");
    let cand = format!("{P5_AGG}\nstandby = 1");
    let cfg = config(&dir, &engine, &cand, "", &env);
    let (a, b) = (dir.join("a.json"), dir.join("b.json"));
    for p in [&a, &b] {
        let o = refstats(&cfg, p, "864000", "300");
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    }
    assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
    let s = json(&a);
    assert_eq!(s["schema"], "refstats.v1");
    assert_eq!(s["horizon_s"], 864000.0);
    assert_eq!(s["replace_delay_s"], 300.0);
    // The run's manifest run_id is the same config hash.
    let out = dir.join("run");
    run(&cfg, &out);
    let m = json(&out.join("manifest.json"));
    assert_eq!(s["run_config_hash"], m["run_id"]);
    // Fleet slots = the run's warm-start instances (ids 0..n), in order.
    let fleet = s["fleet"].as_array().unwrap();
    assert_eq!(fleet.len(), 3, "2 active + 1 standby");
    let inst = jsonl(&out.join("instances.jsonl"));
    for (i, f) in fleet.iter().enumerate() {
        let r = inst.iter().find(|x| x["id"] == i as u64).unwrap();
        for k in ["pool", "key_ns", "slot"] {
            assert_eq!(f[k], r[k], "slot {i} {k}");
        }
    }
    assert_eq!(fleet[2]["key_ns"], "standby:aggregated");
    // 10 days at h = 20 per instance-day on 2 spot slots: plenty of kills.
    let ages = s["age_at_kill_s"].as_array().unwrap();
    assert!(ages.len() > 50, "{}", ages.len());
    let r1 = s["r_k_per_s"]["1"].as_f64().unwrap();
    assert!(r1 > 0.0);
    let h = s["realized_h_per_instance_day"]["p5.48xlarge|us-east-1a|spot"]
        .as_f64()
        .unwrap();
    assert!(h > 5.0 && h < 60.0, "{h}");
    // Bad arguments are usage errors.
    assert!(!refstats(&cfg, &a, "-1", "300").status.success());
    let o = Command::new(env!("CARGO_BIN_EXE_spotlab-refstats"))
        .arg(&cfg)
        .output()
        .unwrap();
    assert!(!o.status.success());
    cleanup(&dir);
}
