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

fn config(dir: &Path, policy: &str) -> PathBuf {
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

[environment]
process = {{ name = "scripted", events = [ {{ event_id = 5, t_s = 20.0, pool = "p5.48xlarge|us-east-1a|spot", severity = {{ kind = "fraction", value = 1.0 }} }} ] }}
victim = "fraction"
availability = "windowed"
notice = {{ lead_s = 30 }}
discount = 0.6

[runs]
artifacts = {{ requests = "full" }}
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
        assert_eq!(m["il_patches"], serde_json::json!([1, 2, 3, 5, 6]));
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
