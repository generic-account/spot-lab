//! P/D KV hand-offs over the instance NICs (`[network].handoff_protocol`, IL patch 15): built
//! in process from `run.v2` configs on a small-NIC test instance type (IL roofline timing).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use inference_lab::kv_cache::Endpoint as IlEndpoint;

use super::build::{build_driver, RolePricers};
use super::buffer::Status;
use super::config::{FloatOrInf, InfStr, RunConfig};
use super::instances::EndKind;
use spotlab_core::{InstanceId, Role};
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
[[instance_type]]
name = "t.ip"
gpu = "h100_sxm"
gpus = 8
hbm_gib_per_gpu = 80
intra_node = "nvlink"
nic_total_gbps = 100.0
nic_protocol_cap_gbps = {{ ip = 100.0 }}
single_flow_gbps = {{ ip = 5 }}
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
    workload_out(dir, n, input, 32, dt)
}

/// [`workload`] with `output` tokens per request.
fn workload_out(dir: &Path, n: u64, input: u32, output: u32, dt: f64) -> PathBuf {
    let mut lines = String::new();
    for k in 0..n {
        let blocks: Vec<String> = (0..input.div_ceil(512) as u64)
            .map(|j| (1 + 1000 * k + j).to_string())
            .collect();
        lines += &format!(
            "{{\"id\":\"{k:08}\",\"arrival_s\":{},\"input_tokens\":{input},\"output_tokens\":{output},\"blocks\":[{}]}}\n",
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
    RunConfig::from_toml_str(&config_text(dir, s)).unwrap()
}

/// [`config`]'s TOML text.
fn config_text(dir: &Path, s: &Setup) -> String {
    let prov = provider(dir, s.nic_gbps);
    let w = workload(dir, s.n, s.input, s.dt);
    format!(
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
    )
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
                    worker: Some(*w),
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

// ---------------------------------------------------------------------------------------------
// Decode migrations of aggregated candidates over the instance NICs (review H2, M1)

/// An aggregated `migrate_all` candidate of two TP-8 instances (one replica each; one spot, one
/// on-demand) of `ty`, `n` long requests released at once (round robin: half on the spot
/// instance), the spot pool noticed at t = 2 s with a 20 s lead.
fn agg_config(dir: &Path, ty: &str, protocol: &str, n: u64) -> RunConfig {
    agg_config_with(dir, ty, protocol, n, 8, 20.0)
}

/// [`agg_config`] with `tp` (8 / tp replicas per instance) and the notice lead.
fn agg_config_with(dir: &Path, ty: &str, protocol: &str, n: u64, tp: u32, lead: f64) -> RunConfig {
    let prov = provider(dir, 10.0);
    let w = workload_out(dir, n, 4000, 4000, 0.01);
    let replicas = 2 * 8 / tp;
    let text = format!(
        r#"
schema = "run.v2"
experiment = "migration-net-test"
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
t_end_s = 30
[[slo]]
name = "loose"
ttft = {{ a_s = 100.0 }}
[candidate]
policy = "migrate_all"
[candidate.aggregated]
instance_type = "{ty}"
tp = {tp}
replicas = {replicas}
spot_fraction = 0.5
[lifecycle]
boot_s = 5
init_s = 5
promotion_latency_s = 1
[network]
handoff_protocol = "{protocol}"
[runs]
artifacts = {{ requests = "full", flows = "full" }}
[environment]
victim = "fraction"
availability = "always"
notice = {{ lead_s = {lead:?} }}
process = {{ name = "scripted", events = [ {{ event_id = 1, t_s = 2.0, pool = "{ty}|z1|spot", severity = {{ kind = "fraction", value = 1.0 }} }} ] }}
"#,
        prov = prov.display(),
        model = repo().join("catalog/models/llama-3.1-8b-instruct.toml").display(),
        w = w.display(),
    );
    RunConfig::from_toml_str(&text).unwrap()
}

fn agg_build(dir: &Path, ty: &str, protocol: &str, n: u64) -> (Driver, serde_json::Value) {
    let cfg = agg_config(dir, ty, protocol, n);
    let (d, info) = build_driver(&cfg, dir, &RolePricers::new()).unwrap();
    (d, info.handoff)
}

/// Pauses of the migrated requests.
fn pauses(d: &Driver) -> Vec<f64> {
    d.requests().iter().flat_map(|r| r.migration_pause_s.iter().copied()).collect()
}

/// H2: an aggregated `migrate_all` run resolves a migration protocol (auto → rdma) and its
/// `rec` flows cross the node NICs (NIC-seconds > 0); with `"off"` they keep the template route.
#[test]
fn aggregated_migrations_cross_the_nics() {
    let dir = tmp("agg-mig");
    let (d, info) = agg_build(&dir, "t.pd", "auto", 8);
    assert!(info["resolved"].is_null(), "no hand-offs: {info}");
    assert_eq!(info["migration"]["resolved"], "rdma", "{info}");
    let d = d.run().unwrap().driver;
    all_completed_once(&d);
    assert!(d.mig_stats().succeeded >= 1, "{:?}", d.mig_stats());
    let a = d.artifacts(false);
    let rec = &a.summary["flows_by_class"]["rec"];
    assert!(rec["nic_seconds"].as_f64().unwrap() > 0.0, "{rec}");

    let (d, info) = agg_build(&dir, "t.pd", "off", 8);
    assert!(info["migration"]["resolved"].is_null(), "{info}");
    let d = d.run().unwrap().driver;
    assert!(d.mig_stats().succeeded >= 1);
    let a = d.artifacts(false);
    assert_eq!(a.summary["flows_by_class"]["rec"]["nic_seconds"].as_f64().unwrap(), 0.0);
}

/// H2: migration `rec` flows contend with a weight load on the destination's NIC.
#[test]
fn aggregated_migrations_contend_with_a_weight_load() {
    let dir = tmp("agg-contend");
    let mean = |load: bool| {
        let (mut d, _) = agg_build(&dir, "t.pd", "rdma", 8);
        if load {
            let od = d
                .instances()
                .find(|i| i.phys.market == spotlab_core::Market::OnDemand)
                .unwrap();
            let (inst, w) = (od.phys.id, od.il_workers[0]);
            let fid = "wl:test:0".to_string();
            let bytes = 200_000_000_000;
            d.engine
                .submit_flow(
                    &fid,
                    IlEndpoint::External(WEIGHT_SOURCE.into()),
                    IlEndpoint::Gpu(w as usize),
                    bytes,
                    None,
                )
                .unwrap();
            d.flow_index.insert(fid.clone(), d.flows.len());
            d.flows.push(FlowRec {
                id: fid,
                class: "wl",
                instance: inst,
                src: "external:test".into(),
                dst: "instance:test".into(),
                worker: Some(w),
                bytes,
                start: 0.0,
                end: None,
                cancelled: false,
                moved: None,
                deadline_t: None,
                stat: None,
            });
        }
        let d = d.run().unwrap().driver;
        let p = pauses(&d);
        assert!(!p.is_empty());
        p.iter().sum::<f64>() / p.len() as f64
    };
    let (idle, loaded) = (mean(false), mean(true));
    assert!(loaded > 1.5 * idle, "idle {idle} s, under weight load {loaded} s");
}

/// Probe for M1: at the notice, migrates the first decode request of the noticed worker to the
/// other instance, recording `Ctx::migration_estimate_s` of its bytes then; records the freeze (t,
/// bytes) and completion t.
struct EstProbe {
    log: Arc<Mutex<Vec<(String, f64, u64)>>>,
}

/// The first leader worker of the first execution with a member slot on `inst`.
fn inst_worker(ctx: &dyn spotlab_core::Ctx, inst: InstanceId) -> spotlab_core::WorkerRef {
    let key = ctx.instance_replicas(inst)[0];
    ctx.workers(key.replica)[0]
}

impl spotlab_core::RecoveryPolicy for EstProbe {
    fn name(&self) -> &'static str {
        "est_probe"
    }
    fn on_member_notice(
        &mut self,
        ctx: &mut dyn spotlab_core::Ctx,
        _: Option<spotlab_core::ExecutionKey>,
        inst: InstanceId,
        _: f64,
    ) {
        use spotlab_core::Endpoint;
        let src = inst_worker(&*ctx, inst);
        let other = ctx.instances().into_iter().find(|v| v.id != inst).unwrap().id;
        let dst = inst_worker(&*ctx, other);
        let r = ctx
            .worker_requests(src)
            .into_iter()
            .find(|r| r.phase == spotlab_core::Phase::Decode)
            .expect("a decoding request");
        let bytes = ctx.migration_bytes(&r.id).unwrap();
        let est = ctx.migration_estimate_s(bytes, src, dst).unwrap();
        self.log.lock().unwrap().push(("est".into(), est, bytes));
        // A generic flow between the two workers infers no migration intent: it is the flow
        // between their instances (each resolves to its first worker's GPU).
        let flow = |a: Endpoint, b: Endpoint| ctx.flow_estimate_s(bytes, &a, &b).unwrap();
        let w = flow(Endpoint::Worker(src), Endpoint::Worker(dst));
        let i = flow(Endpoint::Instance(inst), Endpoint::Instance(other));
        self.log.lock().unwrap().push(("flow_w".into(), w, bytes));
        self.log.lock().unwrap().push(("flow_i".into(), i, bytes));
        ctx.migrate(&r.id, dst);
    }
    fn on_migration(&mut self, _: &mut dyn spotlab_core::Ctx, ev: &spotlab_core::MigrationReport) {
        let row = match ev.kind {
            spotlab_core::MigrationKind::Frozen { t, bytes, .. } => ("frozen".into(), t, bytes),
            spotlab_core::MigrationKind::Completed { t } => ("completed".into(), t, 0),
            spotlab_core::MigrationKind::Aborted { t, .. } => ("aborted".into(), t, 0),
        };
        self.log.lock().unwrap().push(row);
    }
}

/// Runs [`EstProbe`] on `ty` and returns (estimate scaled to the frozen bytes + setup, actual
/// transfer time, frozen bytes).
fn probe_estimate(ty: &str, protocol: &str) -> (f64, f64, u64) {
    let dir = tmp(&format!("est-{ty}"));
    let (mut d, _) = agg_build(&dir, ty, protocol, 8);
    let log: Arc<Mutex<Vec<(String, f64, u64)>>> = Arc::default();
    d.policy = Some(Box::new(EstProbe { log: log.clone() }));
    let _ = d.run().unwrap();
    let log = log.lock().unwrap().clone();
    let get = |k: &str| log.iter().find(|r| r.0 == k).cloned().unwrap_or_else(|| panic!("{k}: {log:?}"));
    let (est, est_bytes) = (get("est").1, get("est").2);
    let (t0, bytes) = (get("frozen").1, get("frozen").2);
    let t1 = get("completed").1;
    // Cleanup (explicit migration intent): `flow_estimate_s` between two workers is the generic
    // flow between their instances, not a migration estimate inferred from the endpoint kinds.
    assert_eq!(get("flow_w").1, get("flow_i").1, "{log:?}");
    let setup = crate::policy::MigrateParams::default().migration_setup_s;
    // Idle path, no NIC latency: the flow time is linear in bytes.
    (setup + est * bytes as f64 / est_bytes as f64, t1 - t0, bytes)
}

/// M1: on an otherwise idle network the migration estimate equals the actual transfer time
/// within 1% (same path and cap as `submit_migration`).
#[test]
fn migration_estimate_matches_the_actual_transfer() {
    let (est, actual, bytes) = probe_estimate("t.pd", "auto");
    assert!(bytes > 0);
    assert!((est - actual).abs() <= 0.01 * actual, "estimate {est} s vs actual {actual} s");
    // The 10 Gbps NIC binds (RDMA per-flow cap 400 Gbps × 8 streams does not).
    let nic = 10e9 / 8.0;
    assert!((actual - 0.005 - bytes as f64 / nic).abs() <= 0.01 * actual, "{actual} vs {bytes} B");
}

/// H2: an IP-only type (no catalog RDMA sub-cap, like g6e) resolves `ip` under auto, and the
/// catalog IP single-flow limit × TP streams caps one migration (5 Gbps × 8 = 40 Gbps on a
/// 100 Gbps NIC).
#[test]
fn ip_single_flow_cap_applies_to_migrations() {
    let dir = tmp("agg-ip");
    let (_, info) = agg_build(&dir, "t.ip", "auto", 8);
    assert_eq!(info["migration"]["resolved"], "ip", "{info}");
    let cap = 5e9 * 8.0 / 8.0;
    assert_eq!(info["flow_cap_bytes_per_s"].as_f64().unwrap(), cap);
    let (est, actual, bytes) = probe_estimate("t.ip", "auto");
    assert!((est - actual).abs() <= 0.01 * actual, "estimate {est} s vs actual {actual} s");
    assert!((actual - 0.005 - bytes as f64 / cap).abs() <= 0.01 * actual, "{actual} vs {bytes} B");
}

/// H2 with the real catalog: g6e.12xlarge (no RDMA sub-cap) resolves `ip` under auto, with the
/// catalog 5 Gbps IP single-flow limit × TP 4 as the migration per-flow cap.
#[test]
fn g6e_aggregated_migration_resolves_ip_with_the_single_flow_cap() {
    let dir = tmp("g6e");
    let mut cfg = agg_config(&dir, "t.pd", "auto", 2);
    cfg.provider = repo().join("providers/aws.toml");
    let agg = cfg.candidate.aggregated.as_mut().unwrap();
    agg.instance_type = "g6e.12xlarge".into();
    agg.tp = 4;
    let (_, info) = build_driver(&cfg, &dir, &RolePricers::new()).unwrap();
    let info = info.handoff;
    assert_eq!(info["migration"]["resolved"], "ip", "{info}");
    assert_eq!(info["flow_cap_bytes_per_s"].as_f64().unwrap(), 5e9 * 4.0 / 8.0);
    // Not migrating: nothing resolved (aggregated runs without migration are unchanged).
    cfg.candidate.policy = "drain".into();
    let (_, info) = build_driver(&cfg, &dir, &RolePricers::new()).unwrap();
    assert!(info.handoff.get("migration").is_none() && info.handoff["flow_cap_bytes_per_s"].is_null());
}


/// Review M5: two sources (TP-4 replicas) on one noticed instance share its NIC. `migrate_all`
/// prunes against one serial schedule of their bytes on that NIC, so every migration it issues
/// lands before the kill (none is cut), and the rest take the drain / replay fallback.
#[test]
fn migrate_all_prunes_two_sources_against_the_shared_nic() {
    let dir = tmp("m5");
    let cfg = agg_config_with(&dir, "t.pd", "rdma", 16, 4, 3.0);
    let (mut d, _) = build_driver(&cfg, &dir, &RolePricers::new()).unwrap();
    let noticed: Vec<u32> = d
        .instances()
        .find(|i| i.phys.market == spotlab_core::Market::Spot)
        .unwrap()
        .il_workers
        .clone();
    assert_eq!(noticed.len(), 2, "two sources on the noticed instance");
    d.p.trace = true;
    let d = d.run().unwrap().driver;
    all_completed_once(&d);
    let m = d.mig_stats();
    assert!(m.succeeded >= 1, "{m:?}");
    assert_eq!(m.attempted, m.succeeded, "every issued migration lands before the kill: {m:?}");
    assert!(m.aborted.is_empty(), "{m:?}");
    // Some requests on the noticed instance were not migrated (pruned to fit the NIC).
    let on_noticed = d
        .requests()
        .iter()
        .filter(|r| r.recovery.iter().any(|x| x.kind == "noticed"))
        .count() as u64;
    assert!(m.succeeded < on_noticed, "{} of {on_noticed} migrated", m.succeeded);
}

/// §4.3–§4.4 through run.v2: `jit_hybrid`, `admission_hybrid` and `oracle_admission` build from
/// `[candidate] policy` + `[policy]` params, and on two sources sharing the noticed instance's
/// NIC every request still completes exactly once, every migration issued lands (none is cut
/// by the kill), and each policy reports its own name.
#[test]
fn hybrid_policies_build_from_run_config_and_conserve_requests() {
    let dir = tmp("hybrid-build");
    for name in ["jit_hybrid", "admission_hybrid", "oracle_admission"] {
        let mut cfg = agg_config_with(&dir, "t.pd", "rdma", 16, 4, 3.0);
        cfg.candidate.policy = name.into();
        cfg.policy.lambda = Some(FloatOrInf::S(InfStr::Inf));
        cfg.policy.replan_s = Some(FloatOrInf::F(0.5));
        cfg.validate().unwrap();
        let (d, info) = build_driver(&cfg, &dir, &RolePricers::new()).unwrap();
        assert_eq!(info.policy, name);
        let d = d.run().unwrap().driver;
        all_completed_once(&d);
        let m = d.mig_stats();
        assert!(m.succeeded >= 1, "{name}: {m:?}");
        assert_eq!(m.attempted, m.succeeded, "{name}: {m:?}");
    }
}

/// `[policy] replan_s` / `lambda` parse with defaults and are validated.
#[test]
fn hybrid_policy_params_validate() {
    let dir = tmp("hybrid-params");
    let mut cfg = agg_config_with(&dir, "t.pd", "rdma", 2, 8, 3.0);
    cfg.candidate.policy = "admission_hybrid".into();
    let d = crate::policy::MigrateParams::default();
    let m = cfg.migrate_params().unwrap();
    assert_eq!((m.replan_s, m.lambda), (d.replan_s, d.lambda));
    cfg.policy.lambda = Some(FloatOrInf::S(InfStr::Inf));
    cfg.policy.replan_s = Some(FloatOrInf::F(f64::INFINITY));
    let m = cfg.migrate_params().unwrap();
    assert!(m.lambda.is_infinite() && m.replan_s.is_infinite());
    cfg.policy.lambda = Some(FloatOrInf::F(-1.0));
    assert!(cfg.validate().is_err());
    cfg.policy.lambda = Some(FloatOrInf::F(f64::NAN));
    assert!(cfg.validate().is_err());
    cfg.policy.lambda = None;
    cfg.policy.replan_s = Some(FloatOrInf::F(0.0));
    assert!(cfg.validate().is_err());
    // The TOML forms: a number, TOML `inf`, or the planner's "inf".
    let p: super::config::PolicySection =
        toml::from_str("name = \"jit_hybrid\"\nreplan_s = 1.5\nlambda = inf").unwrap();
    assert_eq!((p.replan_s.unwrap().get(), p.lambda.unwrap().get()), (1.5, f64::INFINITY));
    let p: super::config::PolicySection = toml::from_str("replan_s = \"inf\"\nlambda = 2").unwrap();
    assert_eq!((p.replan_s.unwrap().get(), p.lambda.unwrap().get()), (f64::INFINITY, 2.0));
    assert!(toml::from_str::<super::config::PolicySection>("lambda = \"big\"").is_err());
}

/// Round 5, #3: the hybrid policies support one copy at a time per source queue only; any other
/// `max_concurrent_migrations_per_source` is rejected at validation (`migrate_all` takes any).
#[test]
fn hybrid_policies_reject_concurrent_copies_per_source() {
    use super::config::CountOrInf;
    let dir = tmp("hybrid-conc");
    for name in ["jit_hybrid", "admission_hybrid", "oracle_admission", "migrate_all"] {
        let mut cfg = agg_config_with(&dir, "t.pd", "rdma", 2, 8, 3.0);
        cfg.candidate.policy = name.into();
        cfg.policy.max_concurrent_migrations_per_source = Some(CountOrInf::N(1));
        cfg.validate().unwrap();
        for bad in [CountOrInf::N(2), CountOrInf::S("inf".into())] {
            cfg.policy.max_concurrent_migrations_per_source = Some(bad);
            match (name, cfg.validate()) {
                ("migrate_all", r) => r.unwrap(),
                (_, Err(e)) => assert!(e.contains("max_concurrent_migrations_per_source = 1 only"), "{e}"),
                (_, Ok(())) => panic!("{name}: accepted"),
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// availability.md §3.5.4 test 3: a P/D drain completes only after its hand-offs

/// Drains the lowest-id prefill replica at timer 1 and terminates its instance on
/// `on_replica_drained`.
struct DrainPrefill {
    log: Arc<Mutex<Vec<(InstanceId, f64)>>>,
    drained: Option<(spotlab_core::ExecutionKey, InstanceId)>,
}

impl spotlab_core::RecoveryPolicy for DrainPrefill {
    fn name(&self) -> &'static str {
        "drain_prefill"
    }
    fn on_member_notice(&mut self, _: &mut dyn spotlab_core::Ctx, _: Option<spotlab_core::ExecutionKey>, _: InstanceId, _: f64) {}
    fn on_timer(&mut self, ctx: &mut dyn spotlab_core::Ctx, _: u64) {
        let p = ctx.instances().into_iter().find(|v| v.slot.key_ns.role() == Role::Prefill).unwrap();
        // converge: drain is replica-keyed; a P/D prefill instance hosts one replica here.
        let key = ctx.instance_replicas(p.id)[0];
        self.drained = Some((key, p.id));
        ctx.drain_replica(key);
    }
    fn on_replica_drained(&mut self, ctx: &mut dyn spotlab_core::Ctx, key: spotlab_core::ExecutionKey) {
        let (k, inst) = self.drained.expect("drained only after a drain");
        assert_eq!(k.replica, key.replica);
        self.log.lock().unwrap().push((inst, ctx.now()));
        ctx.terminate(inst);
    }
}

/// A prefill instance drained while its hand-offs queue on a slow NIC: `on_drained` fires once,
/// only after every hand-off from it ended (IL retires a replica with a hand-off in flight only
/// when the hand-off completes), and every request completes once.
#[test]
fn pd_drain_completes_after_in_flight_handoffs() {
    let dir = tmp("pd_drain");
    let s = Setup { nic_gbps: 5.0, protocol: "ip", n: 60, input: 4000, dt: 0.2, prefill: (4, 0.0), env: NONE };
    let (mut d, _) = build(&dir, &s);
    let log = Arc::new(Mutex::new(Vec::new()));
    d.policy = Some(Box::new(DrainPrefill { log: log.clone(), drained: None }));
    let t_drain = 3.0;
    d.ext_push(t_drain, super::C_TIMER, 0, super::Ext::Timer { tag: 1, subject: None });
    let d = d.run().unwrap().driver;
    let log = log.lock().unwrap().clone();
    all_completed_once(&d);
    assert_eq!(log.len(), 1, "{log:?}");
    let (x, t) = log[0];
    let from_x: Vec<_> = handoffs(&d).into_iter().filter(|h| h.src == Some(x)).collect();
    assert!(
        from_x.iter().any(|h| h.start <= t_drain && h.end.is_some_and(|e| e > t_drain)),
        "a hand-off from {x} was in flight at the drain: {:?}",
        from_x.iter().map(|h| (h.start, h.end)).collect::<Vec<_>>()
    );
    let last = from_x.iter().filter_map(|h| h.end).fold(f64::NEG_INFINITY, f64::max);
    assert!(t >= last, "on_drained at {t} before the last hand-off ended at {last}");
    let i = d.instances().find(|i| i.id() == x).unwrap();
    assert_eq!(i.end, Some((t, EndKind::UserTerminate)));
}

/// arch §8.9, P/D: one spot decode instance (2 of the 4 decode replicas) is killed with zero
/// lead at 5 s and detected at 5 + 30 = 35 s. In the window the dead decoders look idle with all
/// KV free, so `kv_aware_decode` sends them hand-offs: no flow starts toward them, the prefill side
/// lets the KV go, and each such request fails at 35 s, then completes after resubmission. The
/// decode instance's life ends at 5 s.
#[test]
fn handoffs_to_a_dead_decoder_fail_at_detection() {
    let dir = tmp("detect-pd");
    let s = Setup { nic_gbps: 100.0, protocol: "rdma", n: 80, input: 4000, dt: 0.5, prefill: (2, 0.0), env: NONE };
    let base = config(&dir, &s);
    let mut cfg = base.clone();
    cfg.candidate.decode.as_mut().unwrap().replicas = 4;
    cfg.candidate.decode.as_mut().unwrap().spot_fraction = 0.5;
    cfg.policy.detect_s = Some(30.0);
    let env = r#"
victim = "fraction"
availability = "always"
notice = { lead_s = 0 }
process = { name = "scripted", events = [ { event_id = 1, t_s = 5.0, pool = "t.pd|z1|spot", severity = { kind = "fraction", value = 1.0 } } ] }
"#;
    cfg.environment = toml::from_str(env).unwrap();
    let (d, _) = build_driver(&cfg, &dir, &RolePricers::new()).unwrap();
    let d = d.run().unwrap().driver;
    let killed: Vec<_> = d
        .instances()
        .filter(|i| i.end.is_some_and(|e| e.1 == EndKind::ProviderKill))
        .map(|i| (i.id(), i.end.unwrap().0))
        .collect();
    assert_eq!(killed.len(), 1, "{killed:?}");
    let (victim, t_k) = killed[0];
    assert_eq!(t_k, 5.0);
    let det = crate::driver::outputs::detection_summary(&crate::driver::readout::RuntimeReadout::detect_stats(&d)).unwrap();
    let routed = det["routed_to_dead"].as_u64().unwrap();
    assert!(routed > 0, "{det}");
    assert_eq!(det["failed_at_detect"].as_u64().unwrap(), routed, "{det}");
    // No hand-off flow started toward the dead decoders in the window.
    assert!(handoffs(&d)
        .iter()
        .all(|h| !(h.dst == Some(victim) && h.start > t_k && h.start < 35.0)));
    // Every failure on the victim is at its kill or at its detection.
    for r in d.requests() {
        for m in r.recovery.iter().filter(|m| m.kind == "failed" && m.instance == Some(victim)) {
            assert!(m.t == 5.0 || m.t == 35.0, "{} failed at {}", r.id, m.t);
        }
    }
    let at_detect = d
        .requests()
        .iter()
        .filter(|r| r.recovery.iter().any(|m| m.kind == "failed" && m.t == 35.0))
        .count() as u64;
    assert_eq!(at_detect, routed);
    all_completed_once(&d);
}

/// `[roles.prefill.pp]` for a PP2 prefill role of `t.pd` at TP 8 (a member fills its instance) with the P' = 1 shrink layout
/// (`pp_shrink_restart`), and the prefill engine's KV blocks (its `expect`).
fn pp2_prefill_with_p1_shrink() -> (String, u64) {
    use inference_lab::config::{ModelSpec, PpLayout, PpLayoutInputs, PpModelInputs, Precision};
    let model: ModelSpec = toml::from_str(
        &std::fs::read_to_string(repo().join("catalog/models/llama-3.1-8b-instruct.toml")).unwrap(),
    )
    .unwrap();
    let layout = |stages| {
        PpLayout::resolve(
            &model,
            PpLayoutInputs {
                model: PpModelInputs {
                    vocab_size: 128_256,
                    tie_word_embeddings: false,
                    embedding_precision: Precision::Bf16,
                },
                stages,
                tp: 8,
                ep: 1,
                hbm_bytes: 80 << 30,
                gpu_memory_utilization: 0.9,
                workspace_bytes: 2_000_000_000,
                block_size: 64,
                max_model_len: model.max_seq_len,
            },
        )
        .unwrap()
    };
    let list = |v: Vec<u64>| v.iter().map(u64::to_string).collect::<Vec<_>>().join(", ");
    let expect = |l: &PpLayout| {
        format!(
            "kv_heads_per_rank = {}\nkv_head_copies = {}\nweight_bytes_per_rank = [{}]\n\
             kv_bytes_per_block_per_rank = [{}]\nkv_blocks = {}\n",
            l.kv_heads_per_rank,
            l.kv_head_copies,
            list(l.stages.iter().map(|s| s.weight_bytes_per_rank.round() as u64).collect()),
            list(l.stages.iter().map(|s| s.kv_bytes_per_block_per_rank.round() as u64).collect()),
            l.blocks,
        )
    };
    let (p2, p1) = (layout(2), layout(1));
    let table = format!(
        "\n[roles.prefill.pp]\nstage_layers = [16, 16]\nvocab_size = 128256\n\
         tie_word_embeddings = false\nembedding_precision = \"bf16\"\nhbm_bytes = 85899345920\n\
         gpu_memory_utilization = 0.9\nworkspace_bytes = 2000000000\n\
         [roles.prefill.pp.expect]\n{}[[roles.prefill.pp.shrink]]\nstage_layers = [32]\n\
         [roles.prefill.pp.shrink.expect]\n{}",
        expect(&p2),
        expect(&p1),
    );
    (table, p2.blocks)
}

fn pp_prefill_notice_guard_config(dir: &Path, env: &str) -> String {
    let s = Setup {
        nic_gbps: 100.0,
        protocol: "rdma",
        n: 60,
        input: 2000,
        dt: 0.5,
        prefill: (1, 1.0),
        env,
    };
    let (table, blocks) = pp2_prefill_with_p1_shrink();
    let (table, _) = table.split_once("[[roles.prefill.pp.shrink]]").unwrap();
    config_text(dir, &s)
        .replace("policy = \"drain\"", "policy = \"vllm_restart\"\nreplace_at = \"notice\"")
        .replace(
            "[candidate.prefill]\ninstance_type = \"t.pd\"\ntp = 4\n",
            "[candidate.prefill]\ninstance_type = \"t.pd\"\ntp = 8\npp = 2\nmulti_instance = \"pp\"\n",
        )
        .replace("notice = { lead_s = 2 }", "notice = { lead_s = 10 }")
        .replace("victim = \"fraction\"", "victim = \"count\"")
        .replace("[engine.scheduler]", &format!("[engine.prefill]\nkv_blocks = {blocks}\n[engine.scheduler]"))
        + table
}

#[test]
fn pp_prefill_notice_guard_serves_until_the_drain_fence() {
    let dir = tmp("pd-notice-guard");
    let env = "process = { name = \"scripted\", events = [ { event_id = 1, t_s = 5.0, \
               pool = \"t.pd|z1|spot\", severity = { kind = \"fraction\", value = 0.5 } } ] }";
    let text = pp_prefill_notice_guard_config(&dir, env);
    for guard in [None, Some(3.0)] {
        let mut text = text.clone();
        if let Some(guard) = guard {
            text += &format!("\n[policy]\npp_prefill_notice_guard_s = {guard}\n");
        }
        let cfg = RunConfig::from_toml_str(&text).unwrap();
        let (d, _) = build_driver(&cfg, &dir, &RolePricers::new()).unwrap();
        let old_worker = d.rt.replicas.iter().find(|r| r.role == Role::Prefill).unwrap().worker.unwrap();
        let d = d.run().unwrap().driver;
        all_completed_once(&d);
        assert!(d.instances().any(|i| i.role == Role::Prefill && i.launched_s == 5.0));
        assert!(d.instances().any(|i| i.end == Some((15.0, EndKind::ProviderKill))));
        let drains: Vec<_> = d
            .instance_events()
            .iter()
            .filter_map(|e| (e.kind == "drain").then_some(e.t))
            .collect();
        let flows = handoffs(&d);
        // The 7 s request arrives after notice. The 12 s request arrives exactly at the
        // guarded drain fence and must wait for the successor in both runs.
        let from_old = |id: &str| flows.iter().find(|h| h.request == id && h.src_worker == old_worker.0);
        assert!(from_old("0/00000024").is_none());
        let served = from_old("0/00000014");
        if guard.is_some() {
            assert_eq!(drains, [12.0, 12.0]);
            let served = served.expect("the noticed PP execution served the 7 s arrival");
            assert_eq!(served.outcome, Some("delivered"));
            assert_eq!(served.deadline_t, Some(15.0));
        } else {
            assert!(drains.is_empty());
            assert!(served.is_none());
        }
    }
}

#[test]
fn pp_prefill_notice_guard_only_if_all_at_risk_uses_visible_capacity() {
    use spotlab_core::{DeadlineAction, InstanceSlot, Notice, NoticeModel, PoolEvent, VictimModel};

    struct Targets {
        members: Vec<InstanceId>,
        hidden_first: bool,
    }

    impl VictimModel for Targets {
        fn select(&mut self, event: &PoolEvent, _: &[InstanceSlot], _: u64) -> Vec<InstanceId> {
            vec![self.members[(event.id.0 - 1) as usize]]
        }

        fn crn_keys(&self) -> &'static str {
            "fixture"
        }
    }

    impl NoticeModel for Targets {
        fn notice(&self, event: &PoolEvent, _: &InstanceSlot, _: u64) -> Notice {
            let lead_s = if self.hidden_first && event.id.0 == 1 { 0.0 } else { 10.0 };
            Notice { lead_s, action: DeadlineAction::Terminate, early_signal_s: None }
        }
    }

    let dir = tmp("pd-notice-guard-capacity");
    let event = |id| format!(
        r#"{{ event_id = {id}, t_s = 5.0, pool = "t.pd|z1|spot", severity = {{ kind = "fraction", value = 0.25 }} }}"#
    );
    let policy_option = "pp_prefill_notice_guard_only_if_all_at_risk = true\n";
    for (events, hidden_first, same_replica) in [
        (1, false, false),
        (2, false, true),
        (2, false, false),
        (2, true, false),
    ] {
        let events_text = (1..=events).map(event).collect::<Vec<_>>().join(", ");
        let env = format!("process = {{ name = \"scripted\", events = [{events_text}] }}");
        let text = pp_prefill_notice_guard_config(&dir, &env)
            .replace("multi_instance = \"pp\"\nreplicas = 1", "multi_instance = \"pp\"\nreplicas = 2")
            + "\n[policy]\n"
            + policy_option;
        assert!(RunConfig::from_toml_str(&text).unwrap_err().contains("requires pp_prefill_notice_guard_s"));
        let cfg = RunConfig::from_toml_str(&(text + "pp_prefill_notice_guard_s = 3.0\ndetect_s = 7.0\n")).unwrap();
        let (mut driver, _) = build_driver(&cfg, &dir, &RolePricers::new()).unwrap();
        let old: Vec<_> = driver.rt.replicas.iter().filter(|r| r.role == Role::Prefill)
            .map(|r| (r.worker.unwrap().0, r.members[0].instance)).collect();
        assert_eq!(old.len(), 2);
        let members: Vec<_> = if same_replica {
            driver.rt.replicas.iter().find(|r| r.role == Role::Prefill).unwrap()
                .members.iter().map(|member| member.instance).collect()
        } else {
            old.iter().map(|&(_, instance)| instance).collect()
        };
        driver.victim = Box::new(Targets { members: members.clone(), hidden_first });
        driver.provider.notice = Arc::new(Targets { members, hidden_first });
        let driver = driver.run().unwrap().driver;
        all_completed_once(&driver);

        let flows = handoffs(&driver);
        let flow = flows.iter()
            .find(|h| h.request == "0/00000014" && h.outcome == Some("delivered"))
            .expect("handoff for the 7 s release");
        let guarded_drains: Vec<_> = driver.instance_events().iter()
            .filter(|e| e.kind == "drain" && e.details.get("generation").is_some())
            .map(|e| e.t)
            .collect();
        match (events, hidden_first, same_replica) {
            (1, _, _) | (2, false, true) => {
                // Notices confined to one execution leave the other available.
                assert_eq!(flow.src_worker, old[1].0);
                assert!(flow.start < 10.0);
                assert!(guarded_drains.is_empty());
            }
            (2, false, false) => {
                // Both notices are known before either decision is made.
                assert!(old.iter().any(|&(worker, _)| flow.src_worker == worker));
                assert!(flow.start < 10.0);
                assert_eq!(flow.deadline_t, Some(15.0));
                assert_eq!(guarded_drains, [12.0; 4]);
            }
            (_, true, _) => {
                // The hidden loss still appears unaffected at the other replica's notice.
                // The visible notice drains immediately. The request waits through detection.
                assert!(guarded_drains.is_empty(), "unexpected guarded drains: {guarded_drains:?}");
                assert!(flow.start >= 12.0, "handoff before detection: {}", flow.start);
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn pp_prefill_notice_guard_reschedules_an_earlier_member_deadline() {
    use spotlab_core::{DeadlineAction, InstanceSlot, Notice, NoticeModel, PoolEvent};

    struct MemberNotices;

    impl NoticeModel for MemberNotices {
        fn notice(&self, event: &PoolEvent, _: &InstanceSlot, _: u64) -> Notice {
            Notice {
                lead_s: if event.id.0 == 1 { 10.0 } else { 5.0 },
                action: DeadlineAction::Terminate,
                early_signal_s: None,
            }
        }
    }

    let dir = tmp("pd-notice-earlier-deadline");
    let env = r#"process = { name = "scripted", events = [
        { event_id = 1, t_s = 5.0, pool = "t.pd|z1|spot", severity = { kind = "fraction", value = 0.5 } },
        { event_id = 2, t_s = 8.0, pool = "t.pd|z1|spot", severity = { kind = "fraction", value = 1.0 } }
    ] }"#;
    let text = pp_prefill_notice_guard_config(&dir, env)
        // The replacement requested at 5 s is still pending when the second member is noticed.
        .replace("[lifecycle]\n", "[lifecycle]\npending_s = 5.0\n")
        + "\n[policy]\npp_prefill_notice_guard_s = 3.0\n";
    let cfg = RunConfig::from_toml_str(&text).unwrap();
    let (mut d, _) = build_driver(&cfg, &dir, &RolePricers::new()).unwrap();
    d.provider.notice = Arc::new(MemberNotices);
    let d = d.run().unwrap().driver;
    all_completed_once(&d);
    let drains: Vec<_> = d
        .instance_events()
        .iter()
        .filter_map(|e| (e.kind == "drain" && e.details.get("generation").is_some()).then_some(e.t))
        .collect();
    // The second notice moves the cutoff from 12 s to 10 s. Only one gang drains.
    assert_eq!(drains, [10.0, 10.0]);
}

#[test]
fn decode_fallback_uses_the_pp_fence_and_stops_when_prefill_returns() {
    let dir = tmp("pd-decode-fallback");
    let s = Setup { nic_gbps: 100.0, protocol: "rdma", n: 48, input: 768, dt: 0.5, prefill: (1, 1.0), env: NONE };
    let (table, blocks) = pp2_prefill_with_p1_shrink();
    let (table, _) = table.split_once("[[roles.prefill.pp.shrink]]").unwrap();
    let env = "process = { name = \"scripted\", events = [ { event_id = 1, t_s = 5.0, pool = \"t.pd|z1|spot\", \
               severity = { kind = \"fraction\", value = 0.5 } } ] }";
    let text = config_text(&dir, &s)
        .replace("policy = \"drain\"", "policy = \"vllm_restart\"")
        .replace(
            "[candidate.prefill]\ninstance_type = \"t.pd\"\ntp = 4\n",
            "[candidate.prefill]\ninstance_type = \"t.pd\"\ntp = 8\npp = 2\nmulti_instance = \"pp\"\n",
        )
        .replace("notice = { lead_s = 2 }", "notice = { lead_s = 0 }")
        .replace("victim = \"fraction\"", "victim = \"count\"")
        .replace(NONE, env)
        .replace("[engine.scheduler]", &format!("[engine.prefill]\nkv_blocks = {blocks}\n[engine.scheduler]"))
        + table
        + "\n[policy]\npp_restart_s = 1.0\npp_decode_fallback = true\n";
    let mut cfg = RunConfig::from_toml_str(&text).unwrap();
    let (driver, _) = build_driver(&cfg, &dir, &RolePricers::new()).unwrap();
    let enabled = driver.run().unwrap().driver;
    cfg.policy.pp_decode_fallback = false;
    let (driver, _) = build_driver(&cfg, &dir, &RolePricers::new()).unwrap();
    let disabled = driver.run().unwrap().driver;
    all_completed_once(&enabled);
    all_completed_once(&disabled);
    let restored = enabled.rt.events.iter()
        .find(|event| event.width == 2 && event.transition == "joined" && event.time > 5.0)
        .expect("Prefill restored")
        .time;
    let flows = handoffs(&enabled);
    let direct: Vec<_> = enabled.obs.actions.iter().filter(|a| a.kind == "decode_fallback").collect();
    assert!(!direct.is_empty());
    assert!(disabled.obs.actions.iter().all(|a| a.kind != "decode_fallback"));
    for action in direct {
        assert!(action.t >= 5.0 && action.t < restored);
        let id = action.req.as_deref().unwrap();
        assert!(flows.iter().all(|h| h.request != id));
        let i = enabled.buf.idx(id).unwrap();
        let r = &enabled.requests()[i];
        assert!(r.first_commit_t.unwrap() < disabled.requests()[i].first_commit_t.unwrap());
        assert_eq!(r.obs.prefill_worker(), action.worker);
        assert_eq!(r.attempts, 1);
    }
    assert!(flows.iter().any(|h| h.start < 5.0 && h.outcome == Some("delivered")));
    assert!(flows.iter().any(|h| h.start >= restored && h.outcome == Some("delivered")));
}

/// Test gap (review): P/D with `pp_shrink_restart`. The one PP2 prefill replica (spot) loses a
/// member with zero lead at 5 s, restarts at P' = 1 on its survivor and keeps handing off to
/// the PP1 decoders (on demand) over NIXL until the replacement (boot 150 s) restores P = 2.
/// The manifest lists the shrink's layer split (`kv_layer_variants`); every request completes
/// exactly once.
#[test]
fn shrunk_nixl_prefill_hands_off_to_a_pp1_decoder() {
    let dir = tmp("pd-shrink");
    let s = Setup { nic_gbps: 100.0, protocol: "rdma", n: 400, input: 2000, dt: 0.5, prefill: (1, 1.0), env: NONE };
    let (table, blocks) = pp2_prefill_with_p1_shrink();
    let env = "process = { name = \"scripted\", events = [ { event_id = 1, t_s = 5.0, pool = \"t.pd|z1|spot\", \
               severity = { kind = \"fraction\", value = 0.5 } } ] }";
    let text = config_text(&dir, &s)
        .replace("policy = \"drain\"", "policy = \"pp_shrink_restart\"")
        .replace(
            "[candidate.prefill]\ninstance_type = \"t.pd\"\ntp = 4\n",
            "[candidate.prefill]\ninstance_type = \"t.pd\"\ntp = 8\npp = 2\nmulti_instance = \"pp\"\n",
        )
        .replace("notice = { lead_s = 2 }", "notice = { lead_s = 0 }")
        .replace("victim = \"fraction\"", "victim = \"count\"")
        // The replacement boots after the shrink reload (about 65 s on this NIC), so P' = 1 serves.
        .replace("boot_s = 5\n", "boot_s = 150\n")
        .replace(NONE, env)
        .replace("[engine.scheduler]", &format!("[engine.prefill]\nkv_blocks = {blocks}\n[engine.scheduler]"))
        + &table;
    let cfg = RunConfig::from_toml_str(&text).unwrap();
    let (d, info) = build_driver(&cfg, &dir, &RolePricers::new()).unwrap();
    let handoff = info.handoff;
    assert_eq!(handoff["connector"], "nixl", "{handoff:#}");
    assert_eq!(handoff["kv_layers"], serde_json::json!([[16, 16], null]));
    assert_eq!(handoff["kv_layer_variants"], serde_json::json!([[[32]], []]));
    let d = d.run().unwrap().driver;
    let killed: Vec<_> = d
        .instances()
        .filter(|i| i.end.is_some_and(|e| e.1 == EndKind::ProviderKill))
        .map(|i| i.id())
        .collect();
    assert_eq!(killed.len(), 1, "{killed:?}");
    let joined: Vec<(f64, usize)> =
        d.rt.events.iter().filter(|e| e.transition == "joined").map(|e| (e.time, e.width)).collect();
    let shrunk = joined.iter().find(|j| j.1 == 1).expect("a P' = 1 join").0;
    let restored = joined.iter().find(|j| j.1 == 2 && j.0 > shrunk).map_or(f64::INFINITY, |j| j.0);
    // The survivor hands off as a P' = 1 NIXL prefill while shrunk.
    let survivor: Vec<_> = handoffs(&d)
        .into_iter()
        .filter(|h| h.start > shrunk && h.start < restored && h.outcome == Some("delivered"))
        .collect();
    assert!(!survivor.is_empty(), "no hand-off from the shrunk replica: {joined:?}");
    assert!(survivor.iter().all(|h| h.src.is_some_and(|s| !killed.contains(&s)) && h.via_nics));
    let by_p = &d.artifacts(false).summary["replicas"]["prefill"]["serving_replica_s_by_p"];
    assert!(by_p["1"].as_f64().unwrap() > 0.0, "{by_p}");
    all_completed_once(&d);
}

/// Review (deferred kill, P/D): the PP2 prefill replica (spot) loses a member with zero lead at
/// 5 s and `pp_detect_s = 30` keeps its dead worker routable until 35 s. The PP1 decoders run
/// on their own spot type, killed at 1 s (zero lead); the one detection delay of every role
/// (converge) detects them at 31 s, so their replacements launch inside the prefill's
/// detection window. Placing a decoder validates hand-off paths from every prefill
/// worker, and the dead one has already left the memory graph: it is skipped, so the launch
/// succeeds, and every request completes exactly once.
#[test]
fn decoder_launched_while_a_pp_prefill_member_awaits_detection() {
    let dir = tmp("pd-dead-prefill");
    let s = Setup { nic_gbps: 100.0, protocol: "rdma", n: 120, input: 2000, dt: 0.5, prefill: (1, 1.0), env: NONE };
    let (table, blocks) = pp2_prefill_with_p1_shrink();
    let env = "process = { name = \"scripted\", events = [ { event_id = 1, t_s = 5.0, pool = \"t.pd|z1|spot\", \
               severity = { kind = \"fraction\", value = 0.5 } }, { event_id = 2, t_s = 1.0, \
               pool = \"t.dec|z1|spot\", severity = { kind = \"fraction\", value = 1.0 } } ] }";
    let mut text = config_text(&dir, &s)
        .replace("policy = \"drain\"", "policy = \"pp_shrink_restart\"")
        .replace(
            "[candidate.prefill]\ninstance_type = \"t.pd\"\ntp = 4\n",
            "[candidate.prefill]\ninstance_type = \"t.pd\"\ntp = 8\npp = 2\nmulti_instance = \"pp\"\n",
        )
        .replace(
            "[candidate.decode]\ninstance_type = \"t.pd\"\ntp = 4\nreplicas = 2\nspot_fraction = 0.0\n",
            "[candidate.decode]\ninstance_type = \"t.dec\"\ntp = 4\nreplicas = 2\nspot_fraction = 1.0\n",
        )
        .replace("notice = { lead_s = 0 }", "")
        .replace("notice = { lead_s = 2 }", "notice = { lead_s = 0 }")
        .replace("victim = \"fraction\"", "victim = \"count\"")
        .replace(NONE, env)
        .replace("[engine.scheduler]", &format!("[engine.prefill]\nkv_blocks = {blocks}\n[engine.scheduler]"));
    assert!(text.contains("t.dec"), "decode type not swapped");
    text += &table;
    text += "\n[policy]\npp_detect_s = 30.0\n";
    // A second spot type for the decoders, identical to t.pd.
    let prov = dir.join("provider.toml");
    let p = std::fs::read_to_string(&prov).unwrap();
    let pd = &p[p.find("[[instance_type]]\nname = \"t.pd\"").unwrap()..p.find("[[instance_type]]\nname = \"t.ip\"").unwrap()];
    std::fs::write(&prov, p.clone() + &pd.replace("\"t.pd\"", "\"t.dec\"")).unwrap();
    let cfg = RunConfig::from_toml_str(&text).unwrap();
    let (d, _) = build_driver(&cfg, &dir, &RolePricers::new()).unwrap();
    let d = d.run().unwrap().driver;
    let killed: Vec<_> = d
        .instances()
        .filter(|i| i.end.is_some_and(|e| e.1 == EndKind::ProviderKill))
        .map(|i| (i.role, i.end.unwrap().0))
        .collect();
    assert!(killed.contains(&(Role::Prefill, 5.0)), "{killed:?}");
    assert!(killed.contains(&(Role::Decode, 1.0)), "{killed:?}");
    // A decoder replacement was placed inside the prefill's detection window.
    assert!(
        d.instances().any(|i| i.role == Role::Decode && i.running_s.is_some_and(|t| t > 5.0 && t < 35.0)),
        "no decoder launched in the window"
    );
    all_completed_once(&d);
}


/// Review gap (pp_spotserve, item 9): NIXL P/D with a re-sharding PP prefill role. Two PP2
/// prefill replicas (spot, 4 instances) hand off to PP1 decoders (on demand) over NIXL while one
/// prefill member dies with zero lead at 5 s under steady traffic. Three survivors fit no more
/// than the one intact PP2 replica (P = 1 is no re-shard layout), so the role waits for the
/// replacement; the role-wide restore then freezes the healthy replica mid-traffic: its final
/// prefill batches retire at the cutover, their hand-offs deliver or replay, and two PP2
/// replicas serve again. Built through the run config, so the build's re-shard spec (byte map,
/// per-role cap, KV capacity) is exercised.
#[test]
fn spotserve_nixl_prefill_reshards_under_handoff_traffic() {
    let dir = tmp("pd-spotserve");
    let s = Setup { nic_gbps: 100.0, protocol: "rdma", n: 400, input: 2000, dt: 0.25, prefill: (2, 1.0), env: NONE };
    let (table, blocks) = pp2_prefill_with_p1_shrink();
    let env = "process = { name = \"scripted\", events = [ { event_id = 1, t_s = 5.0, pool = \"t.pd|z1|spot\", \
               severity = { kind = \"fraction\", value = 0.25 } } ] }";
    let text = config_text(&dir, &s)
        .replace("policy = \"drain\"", "policy = \"pp_spotserve\"")
        .replace(
            "[candidate.prefill]\ninstance_type = \"t.pd\"\ntp = 4\n",
            "[candidate.prefill]\ninstance_type = \"t.pd\"\ntp = 8\npp = 2\nmulti_instance = \"pp\"\n",
        )
        .replace("notice = { lead_s = 2 }", "notice = { lead_s = 0 }")
        .replace("victim = \"fraction\"", "victim = \"count\"")
        .replace(NONE, env)
        .replace("[engine.scheduler]", &format!("[engine.prefill]\nkv_blocks = {blocks}\n[engine.scheduler]"))
        + &table;
    let cfg = RunConfig::from_toml_str(&text).unwrap();
    let (d, info) = build_driver(&cfg, &dir, &RolePricers::new()).unwrap();
    assert_eq!(info.handoff["connector"], "nixl", "{:#}", info.handoff);
    let d = d.run().unwrap().driver;
    let killed = d.instances().filter(|i| i.end.is_some_and(|e| e.1 == EndKind::ProviderKill)).count();
    assert_eq!(killed, 1);
    let ss = &d.artifacts(false).summary["replicas"]["prefill"]["spotserve"];
    assert!(ss["reconfigurations"].as_u64().unwrap() >= 1, "{ss:#}");
    assert_eq!(ss["planned_replicas"], serde_json::json!(2), "{ss:#}");
    let joined: Vec<(f64, usize)> =
        d.rt.events.iter().filter(|e| e.transition == "joined").map(|e| (e.time, e.width)).collect();
    let restore = joined.iter().find(|j| j.0 > 5.0 && j.1 == 2).expect("restored at P = 2").0;
    // The healthy replica kept handing off until the restore froze it, and again after.
    let delivered: Vec<_> = handoffs(&d).into_iter().filter(|h| h.outcome == Some("delivered")).collect();
    assert!(delivered.iter().any(|h| h.start > 5.0 && h.start < restore), "{joined:?}");
    assert!(delivered.iter().any(|h| h.start > restore), "{joined:?}");
    assert!(delivered.iter().all(|h| h.via_nics));
    all_completed_once(&d);
}
