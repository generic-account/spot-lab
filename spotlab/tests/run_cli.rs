//! `spotlab-run` end to end (IL roofline timing, no AISim): artifacts per schemas §6, and
//! determinism — the same config and seed give byte-identical artifacts except timing.json.

use std::path::{Path, PathBuf};
use std::process::Command;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

fn write_workload(dir: &Path) -> PathBuf {
    let mut lines = String::new();
    for k in 0..60u64 {
        let input = 1000 + 37 * k as u32;
        let n = input.div_ceil(512);
        // Every third request shares the first block (a system prompt).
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

const SCRIPTED_ENV: &str = r#"availability = "windowed"
process = { name = "scripted", events = [ { event_id = 5, t_s = 20.0, pool = "p5.48xlarge|us-east-1a|spot", severity = { kind = "fraction", value = 1.0 } } ] }"#;

fn config(dir: &Path, policy: &str) -> PathBuf {
    config_env(dir, policy, SCRIPTED_ENV)
}

/// `env`: the rest of `[environment]` (process, availability, process-specific keys).
fn config_env(dir: &Path, policy: &str, env: &str) -> PathBuf {
    let w = write_workload(dir);
    let r = repo();
    let text = format!(
        r#"
schema = "run.v2"
experiment = "cli-test"
mode = "long_horizon"
rep = 1
seed_base = 7
provider = "{prov}"
zone = "us-east-1a"

[engine]
model = "{model}"
hardware = "h100"
kv_blocks = 20000
[engine.scheduler]
max_num_batched_tokens = 8192
max_num_seqs = 64
enable_chunked_prefill = true
block_size = 64
policy = "fcfs"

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
policy = "{policy}"
[candidate.aggregated]
instance_type = "p5.48xlarge"
tp = 4
replicas = 4
spot_fraction = 0.5
standby = {standby}
standby_market = "on_demand"

[lifecycle]
boot_s = 10
init_s = 5
promotion_latency_s = 3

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
        standby = if policy == "overprovision_fallback" { 1 } else { 0 },
    );
    let p = dir.join("run.toml");
    std::fs::write(&p, text).unwrap();
    p
}

fn run(cfg: &Path, out: &Path) {
    let st = Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
        .arg(cfg)
        .arg(out)
        .status()
        .unwrap();
    assert!(st.success());
}

#[test]
fn cli_rejects_run_v2_pd_with_configured_pp1_prefill() {
    let dir = tmp("pd-pp1");
    let cfg = config_env(&dir, "vllm_restart", "process = { name = \"none\" }");
    let mut value: toml::Value = toml::from_str(&std::fs::read_to_string(&cfg).unwrap()).unwrap();
    let candidate = value["candidate"].as_table_mut().unwrap();
    let decode = candidate.remove("aggregated").unwrap();
    let mut prefill = decode.clone();
    prefill.as_table_mut().unwrap().insert("multi_instance".into(), "pp".into());
    candidate.insert("prefill".into(), prefill);
    candidate.insert("decode".into(), decode);
    std::fs::write(&cfg, toml::to_string(&value).unwrap()).unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
        .arg(cfg)
        .arg(dir.join("out"))
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{err}");
    assert!(err.contains("configured PP prefill role of width 1 has no NIXL hand-off"), "{err}");
}

#[test]
fn cli_rejects_overlap_scheduling_for_configured_pp1() {
    let dir = tmp("pp1-overlap");
    let cfg = config_env(&dir, "replay", "process = { name = \"none\" }");
    let legacy = std::fs::read_to_string(&cfg).unwrap().replace(
        "[engine.scheduler]",
        "[engine.scheduler]\noverlap_schedule = true",
    );
    spotlab::driver::config::RunConfig::from_toml_str(&legacy).unwrap();

    let pp = legacy
        .replace("policy = \"replay\"", "policy = \"vllm_restart\"")
        .replace("[candidate.aggregated]", "[candidate.aggregated]\nmulti_instance = \"pp\"");
    std::fs::write(&cfg, pp).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
        .arg(cfg)
        .arg(dir.join("out"))
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{err}");
    assert!(
        err.contains("role aggregated: overlap_schedule = true is not supported for configured PP roles"),
        "{err}"
    );
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("spotlab-run-cli-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn artifacts_and_determinism() {
    for policy in ["drain", "replay", "overprovision_fallback"] {
        let dir = tmp(policy);
        let cfg = config(&dir, policy);
        let (a, b) = (dir.join("a"), dir.join("b"));
        run(&cfg, &a);
        run(&cfg, &b);
        for f in [
            "run.toml",
            "manifest.json",
            "summary.json",
            "instances.jsonl",
            "instance_events.jsonl",
            "requests.jsonl.zst",
        ] {
            let x = std::fs::read(a.join(f)).unwrap();
            let y = std::fs::read(b.join(f)).unwrap();
            assert!(x == y, "{policy}: {f} differs between identical runs");
        }
        assert!(a.join("timing.json").exists());
        let s: serde_json::Value =
            serde_json::from_slice(&std::fs::read(a.join("summary.json")).unwrap()).unwrap();
        assert_eq!(s["schema"], "summary.v1");
        assert_eq!(s["n_counted"], 60);
        assert_eq!(s["hist"]["ttft"]["counts"].as_array().unwrap().len(), 213);
        let total: u64 = s["hist"]["e2e"]["counts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c.as_u64().unwrap())
            .sum();
        assert_eq!(total, 60, "{policy}: every counted request completed");
        let m: serde_json::Value =
            serde_json::from_slice(&std::fs::read(a.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(m["schema"], "run.v2");
        assert_eq!(m["consumed"]["pool_events"], 1);
        assert_eq!(m["il_patches"], serde_json::json!(spotlab::driver::build::IL_PATCHES));
        // 2 instances of 2 replicas (TP4 on 8 GPUs): instance 0 spot, killed at 50.
        let inst = std::fs::read_to_string(a.join("instances.jsonl")).unwrap();
        let first: serde_json::Value = serde_json::from_str(inst.lines().next().unwrap()).unwrap();
        assert_eq!(first["end_kind"], "provider_kill");
        assert_eq!(first["ended_s"], 50.0);
        if std::env::var_os("SPOTLAB_KEEP").is_none() {
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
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

fn input_ref(path: &Path, kind: spotlab_core::input_id::InputKind) -> String {
    let digest = spotlab_core::input_id::content_id(path, kind).unwrap();
    format!("{{ path = {path:?}, sha256 = {digest:?} }}")
}

fn pricing_v3(text: &str, dir: &Path) -> String {
    use spotlab_core::input_id::InputKind::{File, FileSidecar};

    [
        ("provider", repo().join("providers/aws.toml"), File),
        ("model", repo().join("catalog/models/llama-3.1-8b-instruct.toml"), File),
        ("file", dir.join("w.jsonl"), FileSidecar),
    ].into_iter().fold(text.replace("schema = \"run.v2\"", "schema = \"run.v3\""), |text, (key, path, kind)| {
        text.replace(&format!("{key} = {path:?}"), &format!("{key} = {}", input_ref(&path, kind)))
    })
}

#[test]
fn cleanup_b1_underpacked_warm_instances_and_replacement() {
    for (name, dp_attention, leaders) in [("tp", false, [0, 1, 2]), ("dp", true, [0, 2, 4])] {
        let dir = tmp(name);
        let cfg = config(&dir, "drain");
        let text = std::fs::read_to_string(&cfg).unwrap().replace(
            "tp = 4\nreplicas = 4",
            &format!("tp = 2\nreplicas = 2\nreplicas_per_instance = 1\ndp_attention = {dp_attention}"),
        );
        std::fs::write(&cfg, text).unwrap();
        let out = dir.join("out");
        run(&cfg, &out);
        let rows = jsonl(&out.join("instances.jsonl"));
        assert_eq!(rows.len(), 3);
        for (i, (row, leader)) in rows.iter().zip(leaders).enumerate() {
            assert_eq!(row["id"], i);
            assert_eq!(row["il_workers"], serde_json::json!([leader]));
        }
        assert_eq!(rows[0]["end_kind"], "provider_kill");
        assert_eq!(rows[0]["ended_s"], 50.0);
        // Warm instances are ready before the window opens, like instance 0.
        assert_eq!(rows[1]["ready_s"], rows[0]["ready_s"]);
        assert!(rows[1]["ready_s"].as_f64().unwrap() <= 0.0);
        assert_eq!(rows[1]["market"], "on_demand");
        assert_eq!(rows[2]["launched_s"], 50.0);
        assert_eq!(rows[2]["cause_instance"], 0);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[cfg(feature = "aisim")]
#[test]
fn cleanup_b2_both_modes_reject_mismatched_verify_width() {
    use aisim_core::perfmodel::engine::spec::EngineSpec;

    let dir = tmp("verify-width");
    let cfg = config(&dir, "drain");
    let spec = dir.join("width2.bin");
    // Setup only; no timing dataset or operation timings are needed.
    let engine = serde_json::from_value(serde_json::json!({
        "schema_version": aisim_core::ENGINE_CONFIG_SCHEMA_VERSION,
        "model_name": "MiniMaxAI/MiniMax-M2.5",
        "system_name": "h100_pcie",
        "backend": "trtllm",
        "backend_version": "estimate",
        "tp_size": 4,
        "pp_size": 1,
        "database_mode": "EMPIRICAL",
        "enable_shared_layer": false,
        "nextn": 1,
    })).unwrap();
    std::fs::write(&spec, EngineSpec::new(engine, vec![], vec![]).to_bincode().unwrap()).unwrap();
    let systems = repo().join("third_party/aisim/python/aisim/src/aisim_core/systems");
    let timing = format!("spec = {spec:?}\nsystems = {systems:?}\n");
    let text = std::fs::read_to_string(&cfg).unwrap().replace("[engine]\n", &format!("[engine]\n{timing}"));
    std::fs::write(&cfg, text).unwrap();
    let ff = dir.join("ff.toml");
    std::fs::write(&ff, format!(
        "workload = {:?}\nmodel = {:?}\nhardware = \"h100\"\ntp = 4\nkv_blocks = 20000\n\
         t_end_s = 0.0\n{timing}[scheduler]\nmax_num_batched_tokens = 8192\n\
         max_num_seqs = 64\npolicy = \"fcfs\"\nenable_chunked_prefill = true\nblock_size = 64\n",
        dir.join("w.jsonl"), repo().join("catalog/models/llama-3.1-8b-instruct.toml"),
    )).unwrap();
    for (mode, path) in [("run", cfg), ("ff", ff)] {
        let out = dir.join(mode);
        let result = Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
            .args(["--mode", mode]).args([&path, &out]).output().unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(1), "{mode}: {stderr}");
        assert!(stderr.contains("the step pricer verifies 2 positions per decode request, the pool's speculation 1"), "{mode}: {stderr}");
        assert!(!out.exists(), "{mode} wrote run artifacts");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cleanup_b3_checks_catalog_prices_for_reachable_markets() {
    let dir = tmp("unpriced");
    let cfg = config(&dir, "overprovision_fallback");
    let base = std::fs::read_to_string(&cfg).unwrap()
        .replace("p5.48xlarge", "p5e.48xlarge")
        .replace("hardware = \"h100\"", "hardware = \"auto\"")
        .replace("spot_fraction = 0.5", "spot_fraction = 1.0")
        .replace("t_s = 20.0, pool", "t_s = 20.0, unavailable_s = 30.0, pool")
        .replace("standby = 1", "standby = 0");
    let v3 = pricing_v3(&base, &dir);
    let constant = "\n[pricing]\nmodel = \"pool_constant\"\nspot_usd_per_hour = { \"p5e.48xlarge|us-east-1a\" = 10.0 }\n";
    for (name, text, market) in [
        ("discount", base.replace("overprovision_fallback", "drain"), Some("spot")),
        ("fallback", format!("{v3}{constant}"), Some("on_demand")),
        ("spot-only", format!("{v3}{constant}\n[policy]\nod_fallback = false\n"), None),
        ("on-demand", format!("{}{constant}", v3.replace("spot_fraction = 1.0", "spot_fraction = 0.0")), Some("on_demand")),
    ] {
        let out = dir.join(name);
        std::fs::write(&cfg, text).unwrap();
        let result = Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
            .arg(&cfg).arg(&out).output().unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        if let Some(market) = market {
            assert_eq!(result.status.code(), Some(1), "{name}: {stderr}");
            assert!(stderr.contains(&format!("price_pool_missing: p5e.48xlarge|us-east-1a|{market}")), "{name}: {stderr}");
            assert!(!out.exists(), "{name} wrote run artifacts");
        } else {
            assert!(result.status.success(), "{name}: {stderr}");
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cleanup_b5_rejects_mismatched_price_metadata_provider_in_both_modes() {
    use spotlab_core::input_id::InputKind::File;

    let dir = tmp("price-provider");
    let cfg = config(&dir, "drain");
    let base = std::fs::read_to_string(&cfg).unwrap().replace(
        "[engine]\n", "t0_utc = \"2026-12-04T10:00:00Z\"\n\n[engine]\n",
    );
    let base = pricing_v3(&base, &dir);
    let meta = dir.join("spot.meta.json");
    let rows = dir.join("spot.jsonl");
    let coverage = dir.join("spot.coverage.json");
    std::fs::write(&rows, r#"{"pool_type":"p5.48xlarge","zone":"us-east-1a","t_s":0,"usd_per_hour":10}"#).unwrap();
    std::fs::write(&coverage, r#"{"schema":"prices.coverage.v1","coverage":[{"pool_type":"p5.48xlarge","zone":"us-east-1a","intervals":[{"start_s":0,"end_s":90,"end_inclusive":false}]}]}"#).unwrap();
    for (model, fields) in [
        ("pool_constant", "spot_usd_per_hour = { \"p5.48xlarge|us-east-1a\" = 10.0 }\n"),
        ("trace", "quantize = \"none\"\n"),
    ] {
        for provider in ["other", "aws"] {
            std::fs::write(&meta, serde_json::json!({
                "schema": "prices.spot.v1", "provider": provider,
                "t0_utc": "2026-12-04T10:00:00Z", "clock": "none",
                "currency": "USD", "unit": "per_instance_hour",
            }).to_string()).unwrap();
            std::fs::write(&cfg, format!(
                "{base}\n[pricing]\nmodel = {model:?}\nmeta = {}\nrows = {}\ncoverage = {}\n{fields}",
                input_ref(&meta, File), input_ref(&rows, File), input_ref(&coverage, File),
            )).unwrap();
            let out = dir.join(format!("{model}-{provider}"));
            let result = Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
                .arg(&cfg).arg(&out).output().unwrap();
            let stderr = String::from_utf8_lossy(&result.stderr);
            if provider == "aws" {
                assert!(result.status.success(), "{model}: {stderr}");
            } else {
                assert_eq!(result.status.code(), Some(1), "{model}: {stderr}");
                assert!(stderr.contains("price_provider_mismatch:"), "{model}: {stderr}");
                assert!(!out.exists(), "{model} wrote run artifacts");
            }
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// `(t_s, event_id)` of the pool events and notices in instance_events.jsonl.
fn seen(out: &Path, kind: &str) -> Vec<(f64, u64)> {
    jsonl(&out.join("instance_events.jsonl"))
        .iter()
        .filter(|e| e["kind"] == kind)
        .map(|e| (e["t_s"].as_f64().unwrap(), e["event_id"].as_u64().unwrap()))
        .collect()
}

/// `process = "trace"` from a run.v2 config: pool_map (meta source key), t_offset_s window,
/// conversion check; the driver sees exactly the windowed file events.
#[test]
fn trace_process_from_config() {
    let dir = tmp("trace");
    let mut lines = String::new();
    for (n, t) in [(0u64, 10.0), (1, 100.0), (2, 130.0), (3, 135.0)] {
        lines += &format!(
            "{{\"event_id\":{n},\"t_s\":{t},\"pool\":\"src.gpu|zz|spot\",\
             \"severity\":{{\"kind\":\"count\",\"value\":1}},\"unavailable_s\":null,\"shock_id\":null}}\n"
        );
    }
    std::fs::write(dir.join("tr.jsonl"), lines).unwrap();
    std::fs::write(
        dir.join("tr.meta.json"),
        r#"{"schema":"env.pool_events.v2","time_shift_s":120.0,
            "conversion":{"semantics":"R1","binning":"indep","m_target":4},
            "pool_map":{"skypilot:src.gpu|zz":"src.gpu|zz|spot"},"duration_s":200.0,
            "realized_hazard_per_instance_day":4.5}"#,
    )
    .unwrap();
    let env = format!(
        r#"availability = "windowed"
process = {{ name = "trace", file = "{}", semantics = "R1", binning = "indep", t_offset_s = 60.0, pool_map = {{ "skypilot:src.gpu|zz" = "p5.48xlarge|us-east-1a|spot" }} }}"#,
        dir.join("tr.jsonl").display()
    );
    let cfg = config_env(&dir, "drain", &env);
    let out = dir.join("out");
    run(&cfg, &out);
    // Event 0 (t = 10) precedes the window; the rest replay at t − 60.
    assert_eq!(seen(&out, "pool_event"), vec![(40.0, 1), (70.0, 2), (75.0, 3)]);
    // One spot instance: noticed by event 1 (t = 40), killed at 70 (lead 30) before event 2 is
    // processed (no exposed instance: the Drain replacement launches in on_kill, after pool
    // events), and the replacement is billable (exposed) by event 3 at 75.
    assert_eq!(seen(&out, "notice"), vec![(40.0, 1), (75.0, 3)]);
    let m = json(&out.join("manifest.json"));
    assert_eq!(m["components"]["process"]["name"], "trace");
    assert_eq!(
        m["components"]["process"]["declared_hazard_per_instance_day"]
            ["p5.48xlarge|us-east-1a|spot"],
        4.5
    );
    assert_eq!(m["components"]["process"]["files"][0]["events_replayed"], 3);
    assert_eq!(m["components"]["availability"]["name"], "windowed");
    assert_eq!(m["consumed"]["pool_events"], 3);
    // Wrong conversion and unmapped pools are configuration errors.
    let bad = env.replace("\"R1\"", "\"R2\"");
    assert!(!try_run(&config_env(&dir, "drain", &bad), &dir.join("bad1")));
    let unmapped = env.replace("\"skypilot:src.gpu|zz\" = ", "\"skypilot:other|zz\" = ");
    assert!(!try_run(&config_env(&dir, "drain", &unmapped), &dir.join("bad2")));
    if std::env::var_os("SPOTLAB_KEEP").is_none() {
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// `regime_compound_k2` (fit + overrides) and `event_conditioned` from a run.v2 config, and
/// misplaced process keys rejected.
#[test]
fn regime_and_event_conditioned_from_config() {
    let dir = tmp("regime");
    let fit = dir.join("fit.json");
    std::fs::write(
        &fit,
        r#"{"schema":"env.fit.v2","model":"regime_compound_k2","fitted_on":["test"],
            "params":{"pi_T":0.1,"kappa":8.0,"tau_T_s":3600.0,
              "severity":{"C":{"mean":0.3,"conc":4.0},"T":{"mean":0.5,"conc":2.0}},
              "unavailable":{"dist":"empirical","samples_s":[100.0, 200.0]}},
            "h_estimate_per_instance_day":1.4}"#,
    )
    .unwrap();
    let env = format!(
        r#"availability = "windowed"
process = {{ name = "regime_compound_k2", fit = "{}" }}
h_per_instance_day = 400.0
shape = {{ sev_mean = 0.5, tau_t_s = 600.0 }}
regime_chain = "shared"
rho = "max"
per_type_hazard_ratio = {{ mode = "equal" }}
unavailable = {{ from_fit = true }}
launch = {{ spot = {{ p_available = 0.9, delay_s = 0.0, retry_s = 30.0 }} }}"#,
        fit.display()
    );
    let out = dir.join("regime");
    run(&config_env(&dir, "drain", &env), &out);
    let m = json(&out.join("manifest.json"));
    let p = &m["components"]["process"];
    assert_eq!(p["name"], "regime_compound_k2");
    let d = &p["declared_hazard_per_instance_day"];
    assert_eq!(d["p5.48xlarge|us-east-1a|spot"], 400.0);
    assert_eq!(d["p5.48xlarge|us-east-1a|on_demand"], 0.0);
    assert_eq!(p["spec"]["shape"]["tau_T_s"], 600.0);
    assert_eq!(p["spec"]["regime_chain"], "shared");
    assert_eq!(
        m["components"]["availability"]["spec"]["fallback"]["empirical"],
        serde_json::json!([100.0, 200.0])
    );
    // h = 400 / day at mean severity 0.5: ~0.8 pool events in 90 s + tail; it runs to the end.
    assert!(m["status"] == "ok");

    let ec = r#"availability = "always"
process = { name = "event_conditioned", k = 1, j = 3, t0_s = 25.0 }"#;
    let out = dir.join("ec");
    run(&config_env(&dir, "drain", ec), &out);
    let m = json(&out.join("manifest.json"));
    let id = m["components"]["process"]["event_id"].as_u64().unwrap();
    assert_eq!(seen(&out, "pool_event"), vec![(25.0, id)]);
    assert_eq!(seen(&out, "notice"), vec![(25.0, id)]);

    let misplaced = format!("{ec}\nh_per_instance_day = 1.0");
    assert!(!try_run(&config_env(&dir, "drain", &misplaced), &dir.join("bad")));
    if std::env::var_os("SPOTLAB_KEEP").is_none() {
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Review finding 2: the event-conditioned victim composition is drawn from the reference
/// statistics' observed cluster compositions (keyed per (k, j)), falls back to the fleet's only
/// spot pool, and a pool with fewer exposed spot instances than its victims is an error.
#[test]
fn event_conditioned_composition_from_refstats() {
    let dir = tmp("ec-comp");
    let spot = "p5.48xlarge|us-east-1a|spot";
    let comp = |out: &Path| {
        let m = json(&out.join("manifest.json"));
        let p = m["components"]["process"].clone();
        (p["composition"].clone(), p["composition_from"].clone())
    };
    // No refstats, one spot pool (the fleet has 1 spot + 1 on-demand instance): k there.
    let ec = r#"availability = "always"
process = { name = "event_conditioned", k = 1, j = 0, t0_s = 25.0 }"#;
    let out = dir.join("single");
    run(&config_env(&dir, "drain", ec), &out);
    assert_eq!(comp(&out), (serde_json::json!({ spot: 1 }), serde_json::json!("single_spot_pool")));

    // refstats with observed compositions for k = 1: drawn from them.
    let rs = dir.join("rs.json");
    std::fs::write(
        &rs,
        format!(
            r#"{{"schema":"refstats.v1","age_at_kill_s":[1800.0],
               "compositions_by_k":{{"1":[{{"composition":{{"{spot}":1}},"count":3}}]}}}}"#
        ),
    )
    .unwrap();
    let ec = format!(
        r#"availability = "always"
process = {{ name = "event_conditioned", k = 1, j = 0, t0_s = 25.0, age_file = "{}" }}"#,
        rs.display()
    );
    let out = dir.join("refstats");
    run(&config_env(&dir, "drain", &ec), &out);
    assert_eq!(comp(&out), (serde_json::json!({ spot: 1 }), serde_json::json!("refstats")));

    // k with no observed cluster: error.
    let ec2 = ec.replace("k = 1", "k = 2");
    assert!(!try_run(&config_env(&dir, "drain", &ec2), &dir.join("bad-k")));
    // k larger than the pool's exposed spot instances: error (no silent clipping).
    let ec3 = r#"availability = "always"
process = { name = "event_conditioned", k = 2, j = 0, t0_s = 25.0 }"#;
    assert!(!try_run(&config_env(&dir, "drain", ec3), &dir.join("bad-n")));
    // An on-demand pool in an explicit composition: error.
    let ec4 = r#"availability = "always"
process = { name = "event_conditioned", k = 1, j = 0, t0_s = 25.0, composition = { "p5.48xlarge|us-east-1a|on_demand" = 1 } }"#;
    assert!(!try_run(&config_env(&dir, "drain", ec4), &dir.join("bad-od")));
    if std::env::var_os("SPOTLAB_KEEP").is_none() {
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Review finding 3: `availability_window_start` ("event" default | "kill") is a config axis
/// recorded in the manifest; it is rejected with `availability = "always"`.
#[test]
fn availability_window_start_in_manifest() {
    let dir = tmp("wstart");
    for (extra, want) in [("", "event"), ("availability_window_start = \"kill\"", "kill"),
                          ("availability_window_start = \"event\"", "event")] {
        let out = dir.join(want).join(extra.len().to_string());
        run(&config_env(&dir, "drain", &format!("{SCRIPTED_ENV}\n{extra}")), &out);
        let m = json(&out.join("manifest.json"));
        assert_eq!(m["components"]["availability"]["window_start"], want);
        assert_eq!(m["components"]["availability"]["spec"]["window_start"], want);
        // timing_model is a top-level manifest key, not a commit.
        assert!(!m["timing_model"].is_null() && m["commits"].get("timing_model").is_none());
    }
    let bad = "availability = \"always\"\navailability_window_start = \"kill\"";
    assert!(!try_run(&config_env(&dir, "drain", bad), &dir.join("bad")));
    let bad = format!("{SCRIPTED_ENV}\navailability_window_start = \"notice\"");
    assert!(!try_run(&config_env(&dir, "drain", &bad), &dir.join("bad2")));
    if std::env::var_os("SPOTLAB_KEEP").is_none() {
        let _ = std::fs::remove_dir_all(&dir);
    }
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

/// Availability WP R2 (docs/design/availability.md §4.1, §4.4): episode windows from the params
/// fixture (sha-checked) and OPF `[policy]` keys end to end; the manifest records the episode
/// resolution and the OPF parameters only when given. The R4 options run with the refusal
/// probe and all availability outputs enabled.
#[test]
fn availability_params_and_opf_keys_in_manifest() {
    let dir = tmp("avail-r2");
    // SHA-256 of the frozen params fixture (also in tools/tests/fixtures/avail_run_v4.toml).
    const SHA: &str = "b9cb5b5f46e98c551318d875ed3d8fbc13907d8d0eb95f9946536a3a158d2310";
    let params = repo().join("spotlab/tests/fixtures/availability/params_v3.json");
    let env = |unavail: &str, policy: &str| {
        format!(
            "{SCRIPTED_ENV}\n[environment.unavailable]\nparams = \"{}\"\n{unavail}\n{policy}",
            params.display()
        )
    };
    let ok_unavail = format!("params_sha256 = \"{SHA}\"\nscale = 2.0\nprobe_s = \"oracle\"");
    let opf_keys = "[policy]\nname = \"overprovision_fallback\"\nrebalance = \"none\"\n\
                    od_fallback = true\nrebalance_cooldown_s = 900.0";
    let out = dir.join("ok");
    run(&config_env(&dir, "overprovision_fallback", &env(&ok_unavail, opf_keys)), &out);
    let m = json(&out.join("manifest.json"));
    assert_eq!(m["status"], "ok");
    let ep = &m["components"]["availability"]["episodes"];
    assert_eq!(ep["params_sha256"], SHA);
    assert_eq!(ep["scale"], 2.0);
    assert_eq!(ep["probe_s"], "oracle");
    assert_eq!(ep["resolved"]["form"], "episodes");
    assert_eq!(ep["resolved"]["pool_map"]["p5.48xlarge|us-east-1a|spot"], "pooled");
    // Scripted process: no stationary rate to resolve.
    assert_eq!(ep["trigger_rate"]["basis"], "not_available");
    let opf = &m["components"]["opf"];
    assert_eq!(opf["rebalance"], "none");
    assert_eq!(opf["rebalance_cooldown_s"], 900.0);
    assert_eq!(opf["od_fallback"], true);

    // Legacy configs gain nothing.
    let legacy = dir.join("legacy");
    run(&config(&dir, "overprovision_fallback"), &legacy);
    let m = json(&legacy.join("manifest.json"));
    assert!(m["components"].get("opf").is_none());
    assert!(m["components"]["availability"].get("episodes").is_none());

    // R4: notice replacement, spothedge and no fallback run with every availability output.
    let probe = ok_unavail.replace("probe_s = \"oracle\"", "probe_s = 180.0");
    let r4_policy = opf_keys.replace("rebalance = \"none\"", "rebalance = \"spothedge\"")
        .replace("od_fallback = true", "od_fallback = false");
    let outputs = format!(
        "{r4_policy}\n[outputs]\nfleet_mix = true\npolicy_notes = true\nevent_digest = true\nsubwindow_s = 3600.0"
    );
    let cfg = config_env(&dir, "overprovision_fallback", &env(&probe, &outputs));
    let text = std::fs::read_to_string(&cfg).unwrap()
        .replace("[candidate]\n", "[candidate]\nreplace_at = \"notice\"\n");
    std::fs::write(&cfg, text).unwrap();
    let out = dir.join("r4");
    run(&cfg, &out);
    let r4_manifest = json(&out.join("manifest.json"));
    assert_eq!(r4_manifest["components"]["opf"]["rebalance"], "spothedge");
    assert_eq!(r4_manifest["components"]["opf"]["od_fallback"], false);
    let s = json(&out.join("summary.json"));
    for k in ["availability", "fleet_mix", "event_stream", "subwindows"] {
        assert!(s.get(k).is_some(), "summary.{k} missing");
    }
    assert_eq!(s["event_stream"]["version"], "pool_event_stream.v1");
    assert!(s["fleet_mix"]["aggregated"]["rebalance"]["committed"].is_u64());
    let insts = std::fs::read_to_string(out.join("instances.jsonl")).unwrap();
    assert!(insts.lines().all(|l| l.contains("\"purpose\"")));
    let legacy_s = json(&legacy.join("summary.json"));
    for k in ["availability", "fleet_mix", "event_stream", "subwindows"] {
        assert!(legacy_s.get(k).is_none(), "legacy summary.{k}");
    }

    let bad_sha = ok_unavail.replace("b9cb", "09cb");
    let bad_cfg = config_env(&dir, "overprovision_fallback", &env(&bad_sha, opf_keys));
    assert!(!try_run(&bad_cfg, &dir.join("bad_sha")));
    if std::env::var_os("SPOTLAB_KEEP").is_none() {
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// PP package 3: a configured aggregated PP2 role (TP8 per stage on p5.48xlarge) runs end to
/// end with its `[roles.aggregated.pp]` layout check, and its stage timing is identical in a
/// failure-free run and an eviction-mode run with no events (pp.md §6.7 package 3).
fn pp2_config(dir: &Path, mode: &str) -> PathBuf {
    use inference_lab::config::{ModelSpec, PpLayout, PpLayoutInputs, PpModelInputs, Precision};
    let cfg = config_env(dir, "vllm_restart", "process = { name = \"none\" }");
    let model: ModelSpec = toml::from_str(
        &std::fs::read_to_string(repo().join("catalog/models/llama-3.1-8b-instruct.toml")).unwrap(),
    )
    .unwrap();
    // p5.48xlarge: 80 GiB per GPU (hardware = "auto" takes it from the provider catalog).
    let layout = PpLayout::resolve(
        &model,
        PpLayoutInputs {
            model: PpModelInputs {
                vocab_size: 128_256,
                tie_word_embeddings: false,
                embedding_precision: Precision::Bf16,
            },
            stages: 2,
            tp: 8,
            ep: 1,
            hbm_bytes: 80 << 30,
            gpu_memory_utilization: 0.9,
            workspace_bytes: 2_000_000_000,
            block_size: 64,
            max_model_len: model.max_seq_len,
        },
    )
    .unwrap();
    let list = |v: Vec<u64>| v.iter().map(u64::to_string).collect::<Vec<_>>().join(", ");
    let table = format!(
        "\n[roles.aggregated.pp]\nstage_layers = [16, 16]\nvocab_size = 128256\n\
         tie_word_embeddings = false\nembedding_precision = \"bf16\"\nhbm_bytes = 85899345920\n\
         gpu_memory_utilization = 0.9\nworkspace_bytes = 2000000000\n[roles.aggregated.pp.expect]\nkv_heads_per_rank = 1\n\
         kv_head_copies = 1\nweight_bytes_per_rank = [{}]\nkv_bytes_per_block_per_rank = [{}]\n\
         kv_blocks = {}\n",
        list(layout.stages.iter().map(|s| s.weight_bytes_per_rank.round() as u64).collect()),
        list(layout.stages.iter().map(|s| s.kv_bytes_per_block_per_rank.round() as u64).collect()),
        layout.blocks,
    );
    let text = std::fs::read_to_string(&cfg)
        .unwrap()
        .replace("mode = \"long_horizon\"", &format!("mode = {mode:?}"))
        .replace("hardware = \"h100\"", "hardware = \"auto\"")
        .replace("kv_blocks = 20000", &format!("kv_blocks = {}", layout.blocks))
        .replace("tp = 4\n", "tp = 8\npp = 2\nmulti_instance = \"pp\"\n")
        .replace("replicas = 4\n", "replicas = 2\n")
        + &table;
    std::fs::write(&cfg, text).unwrap();
    cfg
}

#[test]
fn cli_pp2_stage_timing_is_identical_failure_free_and_eviction_mode() {
    let mut summaries = Vec::new();
    for mode in ["failure_free", "long_horizon"] {
        let dir = tmp(&format!("pp2-{mode}"));
        let cfg = pp2_config(&dir, mode);
        let out = dir.join("out");
        let output = Command::new(env!("CARGO_BIN_EXE_spotlab-run")).arg(&cfg).arg(&out).output().unwrap();
        assert!(output.status.success(), "{mode}: {}", String::from_utf8_lossy(&output.stderr));
        let m = json(&out.join("manifest.json"));
        let pp = &m["components"]["engine"][0]["pp"];
        assert_eq!(pp["stage_layers"], serde_json::json!([16, 16]), "{m:#}");
        // Default per-stage timing (pp.md §3.3 A7); this roofline-priced role has no per-op
        // breakdown, so its extras are zero.
        assert!(pp["timing"]["model"].as_str().unwrap().starts_with("per-stage"), "{m:#}");
        assert_eq!(pp["timing"]["stage_split"]["mode"], "per_stage");
        assert_eq!(pp["timing"]["stage_split"]["extras_s"], serde_json::json!([0.0, 0.0]));
        assert_eq!(pp["timing"]["hop_protocol"], "rdma");
        assert_eq!(pp["timing"]["queue_depth"], 2);
        assert!(pp["timing"]["tp_allgather"].as_str().unwrap().contains("omitted"));
        let s = json(&out.join("summary.json"));
        assert_eq!(s["n_counted"], 60, "{mode}");
        summaries.push(s);
        if std::env::var_os("SPOTLAB_KEEP").is_none() {
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
    for h in ["ttft", "e2e", "tpot"] {
        assert_eq!(summaries[0]["hist"][h], summaries[1]["hist"][h], "{h} differs between modes");
    }
}

/// Review (Codex, med): `stage_timing = "equal"` writes the pre-per-stage manifest exactly:
/// the legacy `timing.model` string and no `timing.stage_split`.
#[test]
fn cli_pp2_equal_stage_timing_keeps_the_legacy_manifest() {
    let dir = tmp("pp2-equal");
    let cfg = pp2_config(&dir, "failure_free");
    let text = std::fs::read_to_string(&cfg).unwrap();
    std::fs::write(&cfg, text + "\n[engine.scheduler.pipeline]\nstage_timing = \"equal\"\n").unwrap();
    let out = dir.join("out");
    let output = Command::new(env!("CARGO_BIN_EXE_spotlab-run")).arg(&cfg).arg(&out).output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let m = json(&out.join("manifest.json"));
    let timing = &m["components"]["engine"][0]["pp"]["timing"];
    assert_eq!(
        timing["model"],
        "equal-stage split: tau = T(b)/P of the pp=1 traversal priced at submission",
        "{m:#}"
    );
    assert!(timing.get("stage_split").is_none(), "{m:#}");
    if std::env::var_os("SPOTLAB_KEEP").is_none() {
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// pp.md §3.3 A8: `runner = "async_v2"` resolves `Q = P + 1`, labels the manifest, and must
/// match the planner's `[roles.<role>.pp].runner` record (absent = sync V1).
#[test]
fn cli_pp2_async_v2_runner_labels_the_manifest_and_must_match_the_table() {
    let dir = tmp("pp2-async");
    let cfg = pp2_config(&dir, "failure_free");
    let text = std::fs::read_to_string(&cfg).unwrap() + "\n[engine.scheduler.pipeline]\nrunner = \"async_v2\"\n";
    std::fs::write(&cfg, &text).unwrap();
    let out = dir.join("out");
    let output = Command::new(env!("CARGO_BIN_EXE_spotlab-run")).arg(&cfg).arg(&out).output().unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("runner"), "{}", String::from_utf8_lossy(&output.stderr));
    let text = text.replace(
        "workspace_bytes = 2000000000\n[roles.aggregated.pp.expect]",
        "workspace_bytes = 2000000000\nrunner = \"async_v2\"\n[roles.aggregated.pp.expect]",
    );
    std::fs::write(&cfg, &text).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_spotlab-run")).arg(&cfg).arg(&out).output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let m = json(&out.join("manifest.json"));
    let timing = &m["components"]["engine"][0]["pp"]["timing"];
    assert_eq!(timing["queue_depth"], 3, "{m:#}");
    assert_eq!(timing["runner_mode"], "async_v2", "{m:#}");
    assert_eq!(timing["async_stop"], "eos", "{m:#}");
    assert!(timing["runner"].as_str().unwrap().starts_with("async V2, Q = P + 1 = 3"), "{m:#}");
    let s = json(&out.join("summary.json"));
    assert_eq!(s["n_counted"], 60);
    if std::env::var_os("SPOTLAB_KEEP").is_none() {
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn cli_pp2_analytic_traversal_labels_timing_and_writes_the_gate_trace() {
    let dir = tmp("pp2-analytic");
    let cfg = pp2_config(&dir, "failure_free");
    let text = std::fs::read_to_string(&cfg).unwrap();
    std::fs::write(&cfg, text + "\n[engine.scheduler.pipeline]\nanalytic_traversal_s = 0.05\n").unwrap();
    let out = dir.join("out");
    let trace = dir.join("trace.jsonl");
    let output = Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
        .env("SPOTLAB_PP_TRACE", &trace)
        .arg(&cfg)
        .arg(&out)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let m = json(&out.join("manifest.json"));
    assert_eq!(m["timing_model"], "analytic", "{m:#}");
    let pp = &m["components"]["engine"][0]["pp"];
    assert!(pp["timing"]["traversal"]["source"].as_str().unwrap().starts_with("analytic"));
    let lines: Vec<serde_json::Value> = std::fs::read_to_string(&trace)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let meta = &lines[0];
    assert_eq!(meta["kind"], "meta");
    assert_eq!((meta["P"].as_u64(), meta["Q"].as_u64()), (Some(2), Some(2)));
    let budgets = &meta["budgets"];
    assert_eq!(budgets["max_num_batched_tokens"], 8192);
    assert_eq!(budgets["max_num_scheduled_tokens"], 8192);
    assert!(budgets["long_prefill_token_threshold"].is_u64() && budgets["max_num_seqs"].is_u64());
    let batch = lines.iter().find(|l| l["kind"] == "batch").unwrap();
    assert!((batch["tau"].as_f64().unwrap() - 0.025).abs() < 1e-12);
    let compute = batch["compute"].as_array().unwrap();
    assert_eq!(compute.len(), 2);
    for c in compute {
        let (s, e) = (c[0].as_f64().unwrap(), c[1].as_f64().unwrap());
        assert!((e - s - 0.025).abs() < 1e-9, "{c}");
    }
    let req = lines.iter().find(|l| l["kind"] == "request").unwrap();
    assert!(req["prompt"].as_u64().unwrap() > 0 && req["output_target"].as_u64().unwrap() > 0);
    assert_eq!(req["token_times"].as_array().unwrap().len() as u64, req["output_target"].as_u64().unwrap());
    if std::env::var_os("SPOTLAB_KEEP").is_none() {
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// `--passes` adds `passes.parquet`, `pass_entries.parquet` and `pass_stages.parquet` (listed in `outputs.json` with
/// `"passes": true`) and changes nothing else: every other file is byte-identical to a run without
/// it (timing.json holds wall times and is skipped). Sync V1 and async V2 PP2.
#[test]
fn cli_passes_flag_adds_pass_tables_and_leaves_outputs_identical() {
    for runner in ["sync_v1", "async_v2"] {
        passes_flag_case(runner);
    }
}

fn passes_flag_case(runner: &str) {
    let dir = tmp(&format!("pp2-passes-{runner}"));
    let cfg = pp2_config(&dir, "failure_free");
    if runner == "async_v2" {
        let text = std::fs::read_to_string(&cfg).unwrap().replace(
            "workspace_bytes = 2000000000\n[roles.aggregated.pp.expect]",
            "workspace_bytes = 2000000000\nrunner = \"async_v2\"\n[roles.aggregated.pp.expect]",
        ) + "\n[engine.scheduler.pipeline]\nrunner = \"async_v2\"\n";
        std::fs::write(&cfg, text).unwrap();
    }
    let run = |out: &Path, passes: bool| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_spotlab-run"));
        if passes {
            c.arg("--passes");
        }
        let output = c.arg(&cfg).arg(out).output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    };
    let (plain, with) = (dir.join("plain"), dir.join("with"));
    run(&plain, false);
    run(&with, true);
    let names = |d: &Path| {
        let mut v: Vec<String> = std::fs::read_dir(d)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        v.sort();
        v
    };
    let mut expected = names(&plain);
    expected.extend(["passes.parquet", "pass_entries.parquet", "pass_stages.parquet"].map(String::from));
    expected.sort();
    assert_eq!(names(&with), expected);
    for n in names(&plain) {
        if n != "timing.json" && n != "outputs.json" {
            assert_eq!(std::fs::read(plain.join(&n)).unwrap(), std::fs::read(with.join(&n)).unwrap(), "{n} differs");
        }
    }
    let mut o = json(&with.join("outputs.json"));
    assert_eq!(o["passes"], true);
    let tables = [("passes.parquet", "passes.v2"), ("pass_entries.parquet", "pass_entries.v1"), ("pass_stages.parquet", "pass_stages.v1")];
    for (f, schema) in tables {
        assert_eq!(o["files"][f]["schema"], schema);
        assert!(o["files"][f]["rows"].as_u64().unwrap() > 0, "{f}");
        o["files"].as_object_mut().unwrap().remove(f);
    }
    o.as_object_mut().unwrap().remove("passes");
    assert_eq!(o, json(&plain.join("outputs.json")));
    if std::env::var_os("SPOTLAB_KEEP").is_none() {
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn cli_pp2_rejects_a_layout_that_does_not_match_expect() {
    let dir = tmp("pp2-expect");
    let cfg = pp2_config(&dir, "failure_free");
    let text = std::fs::read_to_string(&cfg).unwrap();
    // The planner's expect is off by one block (and [engine].kv_blocks follows it).
    let blocks: u64 = text.lines().find_map(|l| l.strip_prefix("kv_blocks = ")).unwrap().parse().unwrap();
    std::fs::write(&cfg, text.replace(&format!("kv_blocks = {blocks}"), &format!("kv_blocks = {}", blocks + 1))).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_spotlab-run")).arg(&cfg).arg(dir.join("out")).output().unwrap();
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{err}");
    assert!(err.contains("expect does not match the recomputed PP layout"), "{err}");
    // A PP width > 1 without the table is rejected at parse.
    let bare = text.split("\n[roles.aggregated.pp]").next().unwrap().to_string();
    let err = spotlab::driver::config::RunConfig::from_toml_str(&bare)
        .map(|_| ())
        .unwrap_err();
    assert!(err.contains("requires [roles.aggregated.pp]"), "{err}");
    // A PP table for a role the run does not have is rejected (it would only change ids).
    let pp = text.split("\n[roles.aggregated.pp]").nth(1).unwrap();
    let stray = format!("{text}\n[roles.decode.pp]{}", pp.replace("[roles.aggregated.pp.expect]", "[roles.decode.pp.expect]"));
    let err = spotlab::driver::config::RunConfig::from_toml_str(&stray)
        .map(|_| ())
        .unwrap_err();
    assert!(err.contains("[roles.decode.pp]: no role decode"), "{err}");
}

#[test]
fn cli_ff_mode_rejects_pipeline_parallelism() {
    let dir = tmp("ff-pp");
    let base = "workload = \"w.jsonl\"\nmodel = \"m.toml\"\nhardware = \"h100\"\nkv_blocks = 100\n\
                spec = \"s.bin\"\nsystems = \"sys\"\n[scheduler]\nmax_num_batched_tokens = 8192\n\
                max_num_seqs = 64\nblock_size = 64\npolicy = \"fcfs\"\nenable_chunked_prefill = true\n";
    for extra in [
        "[scheduler.pipeline]\ncudagraph_mode = \"none\"\n",
        "[roles.aggregated.pp]\nstage_layers = [16, 16]\nvocab_size = 128256\nhbm_bytes = 85899345920\n\
         gpu_memory_utilization = 0.9\nworkspace_bytes = 2000000000\n[roles.aggregated.pp.expect]\n\
         kv_heads_per_rank = 1\nkv_head_copies = 1\nweight_bytes_per_rank = [1, 1]\n\
         kv_bytes_per_block_per_rank = [1, 1]\nkv_blocks = 100\n",
    ] {
        let cfg = dir.join("ff.toml");
        std::fs::write(&cfg, format!("{base}{extra}")).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
            .args(["--mode", "ff"])
            .arg(&cfg)
            .arg(dir.join("out"))
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{err}");
        assert!(err.contains("--mode ff does not run pipeline parallelism"), "{err}");
    }
    // The async knobs' field checks run on the config as written, before any input loads.
    for (extra, want) in [
        ("async_stop = \"eos\"\n", "needs async_scheduling"),
        ("async_scheduling = false\nasync_stop = \"eos\"\n", "needs async_scheduling"),
        ("async_scheduling = true\noverlap_schedule = true\n", "overlap_schedule"),
    ] {
        let cfg = dir.join("ff.toml");
        std::fs::write(&cfg, format!("{base}{extra}")).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
            .args(["--mode", "ff"])
            .arg(&cfg)
            .arg(dir.join("out"))
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success() && err.contains(want), "{extra}: {err}");
    }
}

/// SPOTLAB: PP package 4. `pp2_config` as P/D: the PP2 role becomes the prefill role and a PP1
/// decode role (same instance type and TP, its own KV) is added; `edit` adjusts the TOML value.
fn pp2_pd_config(dir: &Path, edit: impl FnOnce(&mut toml::Value)) -> PathBuf {
    let cfg = pp2_config(dir, "failure_free");
    let mut value: toml::Value = toml::from_str(&std::fs::read_to_string(&cfg).unwrap()).unwrap();
    let candidate = value["candidate"].as_table_mut().unwrap();
    let prefill = candidate.remove("aggregated").unwrap();
    let mut decode = prefill.clone();
    let d = decode.as_table_mut().unwrap();
    d.remove("pp");
    d.remove("multi_instance");
    candidate.insert("prefill".into(), prefill);
    candidate.insert("decode".into(), decode);
    let roles = value["roles"].as_table_mut().unwrap();
    let pp = roles.remove("aggregated").unwrap();
    roles.insert("prefill".into(), pp);
    let engine = value["engine"].as_table_mut().unwrap();
    let mut decode_engine = toml::value::Table::new();
    decode_engine.insert("kv_blocks".into(), toml::Value::Integer(20000));
    engine.insert("decode".into(), toml::Value::Table(decode_engine));
    edit(&mut value);
    std::fs::write(&cfg, toml::to_string(&value).unwrap()).unwrap();
    cfg
}

fn spotlab_run(cfg: &Path, out: &Path) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_spotlab-run")).arg(cfg).arg(out).output().unwrap()
}

/// Both connectors keep the PP prefill's layer split and report the connector actually used.
#[test]
fn cli_runs_pp2_prefill_to_pp1_decode_with_each_connector() {
    for connector in ["nixl", "first_token_with_kv"] {
        let dir = tmp(&format!("pd-pp2-{connector}"));
        let cfg = pp2_pd_config(&dir, |v| {
            if connector != "nixl" {
                v["engine"].as_table_mut().unwrap().insert("handoff_connector".into(), connector.into());
            }
        });
        let out = dir.join("out");
        let output = spotlab_run(&cfg, &out);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let m = json(&out.join("manifest.json"));
        let h = &m["components"]["handoff"];
        assert_eq!(h["connector"], connector, "{m:#}");
        assert_eq!(h["kv_layers"], serde_json::json!([[16, 16], null]));
        let s = json(&out.join("summary.json"));
        assert_eq!(s["n_counted"], 60);
        assert_eq!(s["completed_units"], 60);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// A PP prefill needs the NICs (`handoff_protocol = "off"` is rejected); a configured PP decode
/// role (PP→PP hand-off) is not supported.
#[test]
fn cli_rejects_pp_pd_without_nics_or_with_a_pp_decode() {
    let dir = tmp("pd-pp2-off");
    let cfg = pp2_pd_config(&dir, |v| {
        let network = v.as_table_mut().unwrap().entry("network").or_insert(toml::Value::Table(Default::default()));
        network.as_table_mut().unwrap().insert("handoff_protocol".into(), "off".into());
    });
    let output = spotlab_run(&cfg, &dir.join("out"));
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{err}");
    assert!(err.contains("handoff_protocol must not be \"off\""), "{err}");
    let dir = tmp("pd-pp-decode");
    let cfg = pp2_pd_config(&dir, |v| {
        let d = v["candidate"]["decode"].as_table_mut().unwrap();
        d.insert("multi_instance".into(), "pp".into());
    });
    let output = spotlab_run(&cfg, &dir.join("out"));
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{err}");
    assert!(err.contains("configured PP decode role (PP→PP hand-off) is not supported"), "{err}");
}


/// `pp2_config` under `pp_spotserve`: one spot member of the spot PP2 replica dies with zero lead
/// at 20 s (`pp_detect_s = 5`); `extra` is appended (e.g. a `[network]` table).
fn pp2_spotserve_config(dir: &Path, extra: &str) -> String {
    let cfg = pp2_config(dir, "long_horizon");
    std::fs::read_to_string(&cfg)
        .unwrap()
        .replace("policy = \"vllm_restart\"", "policy = \"pp_spotserve\"")
        .replace(
            "process = { name = \"none\" }",
            "process = { name = \"scripted\", events = [ { event_id = 1, t_s = 20.0, \
             pool = \"p5.48xlarge|us-east-1a|spot\", severity = { kind = \"fraction\", value = 0.5 } } ] }",
        )
        .replace("notice = { lead_s = 30 }", "notice = { lead_s = 0 }")
        + "\n[policy]\npp_detect_s = 5.0\nspotserve_init_s = 5.0\n"
        + extra
}

/// Review r3 (N7): `pp_spotserve` moves weights and KV over the instance NICs; a run with
/// `handoff_protocol = "off"` is rejected at validation (it used to fail at the first peer leg).
#[test]
fn cli_spotserve_rejects_handoff_protocol_off() {
    let dir = tmp("pp2-spotserve-off");
    let text = pp2_spotserve_config(&dir, "\n[network]\nhandoff_protocol = \"off\"\n");
    let err = spotlab::driver::config::RunConfig::from_toml_str(&text)
        .and_then(|c| spotlab::driver::build::build_driver(&c, &dir, &Default::default()).map(|_| ()))
        .unwrap_err();
    assert!(err.contains("must not be \"off\""), "{err}");
}

/// End to end through `spotlab-run`: a PP2 role under `pp_spotserve` with a zero-lead kill.
/// The run succeeds and writes `summary.pp.aggregated.spotserve` (serialized cutover, two warm
/// replicas); the replacement restores the role by a re-shard transaction.
#[test]
fn cli_pp2_spotserve_zero_lead_kill() {
    let dir = tmp("pp2-spotserve");
    let cfg = dir.join("spotserve.toml");
    std::fs::write(&cfg, pp2_spotserve_config(&dir, "")).unwrap();
    let out = dir.join("out");
    let output = Command::new(env!("CARGO_BIN_EXE_spotlab-run")).arg(&cfg).arg(&out).output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let s = json(&out.join("summary.json"));
    let ss = &s["replicas"]["aggregated"]["spotserve"];
    eprintln!("spotserve summary: {ss:#}");
    assert_eq!(ss["cutover"], "serialized", "{ss:#}");
    assert_eq!(ss["planned_replicas"], 2, "{ss:#}");
    assert!(ss["reconfigurations"].as_u64().unwrap() >= 1, "{ss:#}");
    assert_eq!(ss["aborted"], 0, "{ss:#}");
    if std::env::var_os("SPOTLAB_KEEP").is_none() {
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// `[engine.scheduler] async_scheduling` refusals (ttft-async-scheduling.md §2): every
/// unsupported combination is a config error, never a silent sync run; field conflicts are
/// checked on the config as written (an explicit `false` beside `[scheduler.pipeline]` too).
#[test]
fn cli_config_refuses_unsupported_async_scheduling() {
    use spotlab::driver::config::RunConfig;
    let dir = tmp("async-refusals");
    let base = std::fs::read_to_string(config(&dir, "drain")).unwrap();
    let sched = |extra: &str| base.replace("[engine.scheduler]\n", &format!("[engine.scheduler]\n{extra}"));
    let on = "async_scheduling = true\n";
    RunConfig::from_toml_str(&sched(on)).unwrap();
    RunConfig::from_toml_str(&sched("async_scheduling = false\n")).unwrap();
    let pd = sched(on).replace(
        "[candidate.aggregated]\ninstance_type = \"p5.48xlarge\"\ntp = 4\nreplicas = 4\n",
        "[candidate.prefill]\ninstance_type = \"p5.48xlarge\"\ntp = 4\nreplicas = 2\nspot_fraction = 0.5\n\
         [candidate.decode]\ninstance_type = \"p5.48xlarge\"\ntp = 4\nreplicas = 2\n",
    );
    assert_ne!(pd, sched(on));
    let pp2 = std::fs::read_to_string(pp2_config(&dir, "failure_free")).unwrap();
    let cases: Vec<(&str, String, &str)> = vec![
        ("P/D", pd, "P/D roles"),
        ("PP", pp2.replace("[engine.scheduler]\n", &format!("[engine.scheduler]\n{on}")), "async_scheduling"),
        ("DP-attention", sched(on).replace("tp = 4\n", "tp = 4\ndp_attention = true\n"), "DP-attention"),
        (
            "speculation",
            sched(on) + "\n[roles.aggregated.spec]\nmethod = \"ngram\"\nnextn = 2\nacceptance = [0.6]\n",
            "speculative decoding",
        ),
        ("KV tiers", sched(on) + "\n[engine.memory]\ntiers = [\"host_dram\"]\n", "KV memory tiers"),
        ("overlap", sched(&format!("{on}overlap_schedule = true\n")), "overlap_schedule"),
        ("stop without async", sched("async_stop = \"max_tokens\"\n"), "needs async_scheduling"),
        ("stop with false", sched("async_scheduling = false\nasync_stop = \"eos\"\n"), "needs async_scheduling"),
        (
            "false + pipeline runner",
            sched("async_scheduling = false\n") + "\n[engine.scheduler.pipeline]\nrunner = \"sync_v1\"\n",
            "exclusive",
        ),
        (
            "true + pipeline async_stop",
            sched(on) + "\n[engine.scheduler.pipeline]\nasync_stop = \"max_tokens\"\n",
            "exclusive",
        ),
    ];
    for (what, text, want) in cases {
        let err = RunConfig::from_toml_str(&text).map(|_| ()).unwrap_err();
        assert!(err.contains(want), "{what}: {err}");
    }
}

/// `async_scheduling = true` end to end: the manifest's engine entry carries `scheduling`
/// (sync and explicit-`false` manifests do not, and share the run id), and `--passes` records
/// the forming `step` with each pass submitted no later than its compute start (schemas §6.7.9).
#[test]
fn cli_async_scheduling_labels_the_manifest_and_records_pass_steps() {
    use arrow_array::{Array, Float64Array, UInt64Array};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let dir = tmp("async-run");
    let cfg = config(&dir, "drain");
    let base = std::fs::read_to_string(&cfg).unwrap();
    let read = |p: &Path| {
        let r = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(p).unwrap()).unwrap().build().unwrap();
        r.map(|b| b.unwrap()).collect::<Vec<_>>()
    };
    let mut manifests = Vec::new();
    for (name, extra) in [("sync", ""), ("false", "async_scheduling = false\n"), ("async", "async_scheduling = true\n")] {
        let c = dir.join(format!("{name}.toml"));
        std::fs::write(&c, base.replace("[engine.scheduler]\n", &format!("[engine.scheduler]\n{extra}"))).unwrap();
        let out = dir.join(name);
        let st = Command::new(env!("CARGO_BIN_EXE_spotlab-run")).arg("--passes").arg(&c).arg(&out).status().unwrap();
        assert!(st.success(), "{name}");
        let m = json(&out.join("manifest.json"));
        let mut steps = (0usize, 0usize);
        let mut early = 0usize;
        let stages = read(&out.join("pass_stages.parquet"));
        let compute: Vec<f64> = stages
            .iter()
            .flat_map(|b| {
                let c = b.column_by_name("compute_start_s").unwrap().as_any().downcast_ref::<Float64Array>().unwrap();
                c.values().to_vec()
            })
            .collect();
        let mut k = 0;
        for b in read(&out.join("passes.parquet")) {
            let step = b.column_by_name("step").unwrap().as_any().downcast_ref::<UInt64Array>().unwrap();
            let start = b.column_by_name("start_s").unwrap().as_any().downcast_ref::<Float64Array>().unwrap();
            steps.0 += step.len() - step.null_count();
            steps.1 += step.len();
            for s in start.values() {
                assert!(*s <= compute[k] + 1e-12, "{name}: pass {k} submitted after its compute start");
                early += usize::from(*s < compute[k]);
                k += 1;
            }
        }
        assert_eq!(k, compute.len(), "{name}: one P = 1 stage row per pass");
        if name == "async" {
            let s = &m["components"]["engine"][0]["scheduling"];
            assert_eq!((s["mode"].as_str(), s["queue_depth"].as_u64(), s["async_stop"].as_str()), (Some("async"), Some(2), Some("eos")), "{m}");
            assert_eq!(steps.0, steps.1, "every async pass records its step");
            assert!(early > 0, "async passes are formed while the previous one computes");
        } else {
            assert!(m["components"]["engine"][0].get("scheduling").is_none(), "{name}: {m}");
            assert_eq!((steps.0, early), (0, 0), "{name}: sync passes have no step and start at submission");
        }
        manifests.push(m);
    }
    for key in ["run_id", "candidate_id", "env_id"] {
        assert_eq!(manifests[0][key], manifests[1][key], "{key}: explicit false is the default");
        assert_ne!(manifests[0][key], serde_json::Value::Null);
    }
    assert_ne!(manifests[0]["run_id"], manifests[2]["run_id"]);
    assert_eq!(manifests[0]["components"], manifests[1]["components"]);
    if std::env::var_os("SPOTLAB_KEEP").is_none() {
        let _ = std::fs::remove_dir_all(&dir);
    }
}
