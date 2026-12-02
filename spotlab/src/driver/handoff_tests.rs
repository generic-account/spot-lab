//! P/D KV hand-offs over the instance NICs (`[network].handoff_protocol`, IL patch 15): built
//! in process from `run.v2` configs on a small-NIC test instance type (IL roofline timing).

use std::path::{Path, PathBuf};

use inference_lab::kv_cache::Endpoint as IlEndpoint;

use super::build::{build_driver, RolePricers};
use super::buffer::Status;
use super::config::RunConfig;
use super::instances::EndKind;
use spotlab_core::Role;
use super::{Driver, FlowRec, HandoffRec, WEIGHT_SOURCE};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("spotlab-handoff-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// One 8-GPU H100 type with a deliberately small NIC (`nic_gbps` total, both sub-caps at the
/// total, RDMA single-flow 400 Gbps so the per-flow cap does not bind).
fn provider(dir: &Path, nic_gbps: f64) -> PathBuf {
    let p = dir.join("provider.toml");
    std::fs::write(
        &p,
        format!(
            r#"
schema = "provider.v2"
name = "test"
as_of = "2026-12-01"
[billing]
rules = "aws_linux_v1"
granularity_s = 1
minimum_s = 60
refund = {{ kind = "provider_kill_within", horizon_s = 3600 }}
[notice]
model = "lead_mixture"
lead_s = 120
p_zero = 0.0
action = "terminate"
[transfer]
same_zone_per_gb = 0.0
cross_zone_per_gb_each_way = 0.01
[[instance_type]]
name = "t.pd"
gpu = "h100_sxm"
gpus = 8
hbm_gib_per_gpu = 80
intra_node = "nvlink"
nic_total_gbps = {nic_gbps:?}
nic_protocol_cap_gbps = {{ ip = {nic_gbps:?}, rdma = {nic_gbps:?} }}
single_flow_gbps = {{ ip = 5, rdma = 400 }}
on_demand_per_hour = 50.0
weight_source_gbps = 1000
"#
        ),
    )
    .unwrap();
    p
}

/// `n` requests of `input` tokens (unique blocks: no prefix reuse) every `dt` s.
fn workload(dir: &Path, n: u64, input: u32, dt: f64) -> PathBuf {
    let mut lines = String::new();
    for k in 0..n {
        let blocks: Vec<String> = (0..input.div_ceil(512) as u64)
            .map(|j| (1 + 1000 * k + j).to_string())
            .collect();
        lines += &format!(
            "{{\"id\":\"{k:08}\",\"arrival_s\":{},\"input_tokens\":{input},\"output_tokens\":32,\"blocks\":[{}]}}\n",
            k as f64 * dt,
            blocks.join(",")
        );
    }
    let w = dir.join("w.jsonl");
    std::fs::write(&w, lines).unwrap();
    std::fs::write(
        dir.join("w.meta.json"),
        format!(
            r#"{{"schema":"workload.request.v2","source":"synthetic","block_size":512,"hash_scope":"global",
            "max_context":131072,"context_policy":"filter_requests","duration_s":{}}}"#,
            n as f64 * dt
        ),
    )
    .unwrap();
    w
}

struct Setup<'a> {
    nic_gbps: f64,
    protocol: &'a str,
    n: u64,
    input: u32,
    dt: f64,
    prefill: (u32, f64),
    env: &'a str,
}

fn config(dir: &Path, s: &Setup) -> RunConfig {
    let prov = provider(dir, s.nic_gbps);
    let w = workload(dir, s.n, s.input, s.dt);
    let text = format!(
        r#"
schema = "run.v2"
experiment = "handoff-test"
mode = "long_horizon"
seed_base = 7
provider = "{prov}"
zone = "z1"
[engine]
model = "{model}"
hardware = "auto"
kv_blocks = 4000
[engine.scheduler]
max_num_batched_tokens = 16384
max_num_seqs = 64
enable_chunked_prefill = true
block_size = 64
policy = "fcfs"
[workload]
file = "{w}"
composition = {{ op = "replay" }}
[windows]
t_end_s = {t_end}
[[slo]]
name = "loose"
ttft = {{ a_s = 100.0 }}
[candidate]
policy = "drain"
[candidate.prefill]
instance_type = "t.pd"
tp = 4
replicas = {pr}
spot_fraction = {pf}
[candidate.decode]
instance_type = "t.pd"
tp = 4
replicas = 2
spot_fraction = 0.0
[lifecycle]
boot_s = 5
init_s = 5
promotion_latency_s = 1
[network]
handoff_protocol = "{proto}"
[runs]
artifacts = {{ requests = "full", flows = "full" }}
[environment]
victim = "fraction"
availability = "always"
notice = {{ lead_s = 2 }}
{env}
"#,
        prov = prov.display(),
        model = repo().join("catalog/models/llama-3.1-8b-instruct.toml").display(),
        w = w.display(),
        t_end = s.n as f64 * s.dt,
        pr = s.prefill.0,
        pf = s.prefill.1,
        proto = s.protocol,
        env = s.env,
    );
    RunConfig::from_toml_str(&text).unwrap()
}

fn build(dir: &Path, s: &Setup) -> (Driver, serde_json::Value) {
    let cfg = config(dir, s);
    let (d, info) = build_driver(&cfg, dir, &RolePricers::new()).unwrap();
    (d, info.handoff)
}

fn handoffs(d: &Driver) -> Vec<HandoffRec> {
    d.handoff_flows()
}

fn duration(h: &HandoffRec) -> f64 {
    h.end.unwrap() - h.start
}

/// Every request completed once with exactly its output (no duplicate or lost tokens).
fn all_completed_once(d: &Driver) {
    for r in d.requests() {
        assert_eq!(r.status, Status::Completed, "{} {:?}", r.id, r.status);
        assert_eq!(r.delivered, r.output_tokens, "{}", r.id);
        assert_eq!(r.committed, r.delivered, "{} committed", r.id);
        assert_eq!(r.first_commit_t, r.first_token_t, "{}", r.id);
    }
}

const NONE: &str = "process = { name = \"none\" }";

/// Failure free: hand-offs cross the NICs (auto → rdma: the type has an RDMA sub-cap), each
/// delivered once; flows.jsonl bytes equal IL's hand-off bytes. With "off" the same run keeps
/// IL's template route and the manifest records the resolved setting.
#[test]
fn pd_handoffs_over_the_nics_failure_free() {
    let dir = tmp("ff");
    let s = Setup { nic_gbps: 100.0, protocol: "auto", n: 20, input: 4000, dt: 1.0, prefill: (2, 0.0), env: NONE };
    let (d, info) = build(&dir, &s);
    assert_eq!(info["resolved"], "rdma");
    assert_eq!(info["roles"][0]["streams"], 4);
    // 400 Gbps × 4 streams.
    assert_eq!(info["flow_cap_bytes_per_s"].as_f64().unwrap(), 400e9 * 4.0 / 8.0);
    let out = d.run().unwrap();
    let d = out.driver;
    all_completed_once(&d);
    let h = handoffs(&d);
    assert_eq!(h.len(), 20);
    assert!(h.iter().all(|h| h.via_nics && h.outcome == Some("delivered")));
    assert!(h.iter().all(|h| h.src.is_some() && h.dst.is_some() && h.src != h.dst));
    let bytes: u64 = h.iter().map(|h| h.bytes).sum();
    assert_eq!(bytes, d.engine.handoff_stats().bytes);
    assert!(bytes > 0);
    // flows.jsonl lines.
    let art = d.artifacts_with(false, false);
    let lines: Vec<_> = art.flows.iter().filter(|f| f["class"] == "handoff").collect();
    assert_eq!(lines.len(), 20);
    assert_eq!(lines.iter().map(|f| f["bytes"].as_u64().unwrap()).sum::<u64>(), bytes);
    assert!(lines.iter().all(|f| f["end_s"].is_number() && f["cancelled"] == false));

    let off = Setup { protocol: "off", ..s };
    let (d, info) = build(&dir, &off);
    assert!(info["resolved"].is_null());
    let d = d.run().unwrap().driver;
    all_completed_once(&d);
    assert!(handoffs(&d).iter().all(|h| !h.via_nics));
}

/// A weight-load flow into the decode instance's NIC slows the hand-offs that cross it (they
/// share the NIC total edge max-min).
#[test]
fn handoffs_contend_with_a_weight_load_on_the_same_nic() {
    let dir = tmp("contend");
    let s = Setup { nic_gbps: 10.0, protocol: "rdma", n: 6, input: 6000, dt: 2.0, prefill: (2, 0.0), env: NONE };
    let mean = |load: bool| {
        let (mut d, _) = build(&dir, &s);
        if load {
            // One long `wl:`-style flow from the weight source into each decode GPU's NIC.
            let decode: Vec<u32> = d
                .instances()
                .filter(|i| i.role == Role::Decode)
                .flat_map(|i| i.il_workers.clone())
                .collect();
            assert_eq!(decode.len(), 2);
            let inst = d.instances().find(|i| i.role == Role::Decode).unwrap().phys.id;
            for (k, w) in decode.iter().enumerate() {
                let fid = format!("wl:test:{k}");
                let bytes = 200_000_000_000;
                d.engine
                    .submit_flow(
                        &fid,
                        IlEndpoint::External(WEIGHT_SOURCE.into()),
                        IlEndpoint::Gpu(*w as usize),
                        bytes,
                        None,
                    )
                    .unwrap();
                // Known to the driver (not any instance's load flow): its completion is a no-op.
                d.flow_index.insert(fid.clone(), d.flows.len());
                d.flows.push(FlowRec {
                    id: fid,
                    class: "wl",
                    instance: inst,
                    src: "external:test".into(),
                    dst: "instance:test".into(),
                    worker: *w,
                    bytes,
                    start: 0.0,
                    end: None,
                    cancelled: false,
                    moved: None,
                    deadline_t: None,
                    stat: None,
                });
            }
        }
        let d = d.run().unwrap().driver;
        let h = handoffs(&d);
        assert_eq!(h.len(), 6);
        assert!(h.iter().all(|h| h.outcome == Some("delivered")));
        h.iter().map(duration).sum::<f64>() / h.len() as f64
    };
    let (idle, loaded) = (mean(false), mean(true));
    assert!(loaded > 1.5 * idle, "idle {idle} s, under weight load {loaded} s");
}

/// One of two prefill instances is noticed (2 s lead) and killed: its hand-offs that drained
/// before the kill are delivered; those cut by the kill end `source_killed` and their requests
/// are resubmitted and complete exactly once (no duplicate tokens).
#[test]
fn noticed_prefill_handoffs_race_the_kill() {
    let dir = tmp("race");
    let env = "process = { name = \"scripted\", events = [ { event_id = 1, t_s = 10.0, \
               pool = \"t.pd|z1|spot\", severity = { kind = \"fraction\", value = 1.0 } } ] }";
    // A 5 Gbps NIC (0.625 GB/s) vs ~0.5 GB of KV per hand-off arriving at 5/s into one decode
    // instance: hand-offs queue on its NIC and outlast the 2 s notice window.
    let s = Setup { nic_gbps: 5.0, protocol: "ip", n: 60, input: 4000, dt: 0.2, prefill: (4, 0.5), env };
    let (d, info) = build(&dir, &s);
    assert_eq!(info["resolved"], "ip");
    let d = d.run().unwrap().driver;
    all_completed_once(&d);
    let killed = d
        .instances()
        .find_map(|i| match i.end {
            Some((t, EndKind::ProviderKill)) => {
                assert_eq!(i.role, Role::Prefill);
                Some((i.phys.id, t))
            }
            _ => None,
        })
        .expect("a prefill instance was killed");
    let h = handoffs(&d);
    let from_victim: Vec<_> = h.iter().filter(|h| h.src == Some(killed.0)).collect();
    let cut: Vec<_> = from_victim.iter().filter(|h| h.outcome == Some("source_killed")).collect();
    let delivered: Vec<_> = from_victim.iter().filter(|h| h.outcome == Some("delivered")).collect();
    assert!(!cut.is_empty(), "a hand-off was cut by the kill");
    assert!(!delivered.is_empty());
    for c in &cut {
        assert_eq!(c.end, Some(killed.1));
        // Resubmitted: the same request later hands off again from a survivor, delivered.
        assert!(h.iter().any(|x| x.request == c.request
            && x.outcome == Some("delivered")
            && x.src != Some(killed.0)
            && x.start >= killed.1));
    }
    for x in &delivered {
        assert!(x.end.unwrap() <= killed.1);
    }
    // Exactly one delivered hand-off per request.
    for r in d.requests() {
        let n = h.iter().filter(|x| x.request == r.id.0 && x.outcome == Some("delivered")).count();
        assert_eq!(n, 1, "{}", r.id);
    }
}
