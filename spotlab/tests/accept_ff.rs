//! Acceptance: a run.v2 failure-free `spotlab-run` reproduces `spotlab-run --mode ff` per-request
//! TTFT/E2E exactly
//! on a Mooncake slice (AISim timing; same configuration, no environment events).
//!
//! Needs the `aisim` feature and the validation data (compiled spec, AIC systems, Mooncake
//! workload). Skipped (with a note) when the data is absent. Override `data/` directly with
//! `SPOTLAB_DATA` or set its parent with `SPOTLAB_DATA_ROOT`. Defaults to this checkout's
//! `data/` when present, then the main checkout's `data/`.

#![cfg(feature = "aisim")]

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Command;

use spotlab_core::workload::sources::meta_path;

#[path = "../../spotlab-core/tests/support/paths.rs"]
mod paths;

fn slice(src: &Path, dir: &Path, t_max: f64) -> PathBuf {
    let out = dir.join("slice.jsonl");
    let mut text = String::new();
    for line in BufReader::new(std::fs::File::open(src).unwrap()).lines() {
        let line = line.unwrap();
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        if v["arrival_s"].as_f64().unwrap() >= t_max {
            break;
        }
        text += &line;
        text.push('\n');
    }
    std::fs::write(&out, text).unwrap();
    let meta = meta_path(src);
    std::fs::copy(meta, dir.join("slice.meta.json")).unwrap();
    out
}

#[test]
fn failure_free_run_matches_spotlab_ff() {
    let repo = paths::repo_root(env!("CARGO_MANIFEST_DIR"));
    let data = paths::data_dir(&repo);
    let workload = data.join("workloads/mooncake-conversation.c131072.jsonl");
    if !workload.is_file() || !meta_path(&workload).is_file() {
        eprintln!("skipped: {} or its sidecar not found", workload.display());
        return;
    }
    let val = data.join("validation/ff-llama3.1-8b-h100-vllm-tp1");
    let spec = val.join("spec/llama3.1_8b_h100_vllm_tp1_kv64.bin");
    let systems = data.join("vendor/aisim_data_cache/systems/local-1532e7b8a25266a9-7874681bc00f");
    if !spec.exists() || !systems.exists() {
        eprintln!("skipped: AISim spec/systems not found");
        return;
    }
    let model = repo.join("catalog/models/llama-3.1-8b-instruct.toml");
    let dir = std::env::temp_dir().join(format!("spotlab-accept-ff-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let t_end = 600.0;
    let w = slice(&workload, &dir, t_end);
    let scheduler = r#"max_num_batched_tokens = 8192
max_num_seqs = 256
policy = "fcfs"
enable_chunked_prefill = true
mix_prefill_with_decode = true
long_prefill_token_threshold = 0
max_num_partial_prefills = 1
block_size = 64
"#;
    let ff_cfg = dir.join("il.toml");
    std::fs::write(
        &ff_cfg,
        format!(
            "workload = {w:?}\nt_end_s = {t_end:?}\nmodel = {model:?}\nhardware = \"h100\"\ntp = 1\n\
             replicas = 1\nkv_blocks = 6000\nspec = {spec:?}\nsystems = {systems:?}\n\n[scheduler]\n{scheduler}"
        ),
    )
    .unwrap();
    let run_cfg = dir.join("run.toml");
    std::fs::write(
        &run_cfg,
        format!(
            r#"schema = "run.v2"
experiment = "accept-ff"
mode = "failure_free"
provider = {prov:?}
zone = "us-east-1a"

[engine]
model = {model:?}
hardware = "h100"
kv_blocks = 6000
spec = {spec:?}
systems = {systems:?}
router = {{ policy = "round_robin" }}
[engine.scheduler]
{scheduler}
[workload]
file = {w:?}
composition = {{ op = "replay" }}

[windows]
t_warm_s = 0
t_end_s = {t_end:?}

[[slo]]
name = "interactive"
ttft = {{ a_s = 1.0, b_s_per_input_token = 2e-5 }}
tpot_max_s = 0.1

[candidate]
policy = "drain"
[candidate.aggregated]
instance_type = "p5.48xlarge"
tp = 1
replicas = 1
replicas_per_instance = 1
spot_fraction = 0.0

[environment]
process = {{ name = "none" }}

[runs]
artifacts = {{ requests = "full" }}
"#,
            prov = repo.join("providers/aws.toml"),
        ),
    )
    .unwrap();
    let ff_out = dir.join("ff");
    let run_out = dir.join("run");
    assert!(Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
        .args(["--mode", "ff"])
        .args([&ff_cfg, &ff_out])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(env!("CARGO_BIN_EXE_spotlab-run"))
        .args([&run_cfg, &run_out])
        .status()
        .unwrap()
        .success());
    let mut ff: BTreeMap<String, (f64, f64)> = BTreeMap::new();
    for line in std::fs::read_to_string(ff_out.join("requests.jsonl")).unwrap().lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        ff.insert(
            v["id"].as_str().unwrap().into(),
            (v["ttft_s"].as_f64().unwrap(), v["e2e_s"].as_f64().unwrap()),
        );
    }
    let raw = zstd::decode_all(std::fs::File::open(run_out.join("requests.jsonl.zst")).unwrap())
        .unwrap();
    let mut n = 0;
    for line in String::from_utf8(raw).unwrap().lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        let id = v["id"].as_str().unwrap();
        assert_eq!(v["status"], "completed", "{id}");
        let (ttft, e2e) = ff[id];
        assert_eq!(v["ttft_s"].as_f64().unwrap(), ttft, "{id} ttft");
        assert_eq!(v["e2e_s"].as_f64().unwrap(), e2e, "{id} e2e");
        n += 1;
    }
    assert_eq!(n, ff.len());
    assert!(n > 100, "slice too small: {n}");
    eprintln!("{n} requests: TTFT and E2E identical to spotlab-run --mode ff");
    let _ = std::fs::remove_dir_all(&dir);
}
