//! SPOTLAB: patch 8 (docs/design/migration.md §3.3). Hand-off bytes of a tiny
//! P/D run under `handoff_bytes = "legacy"` vs `"sequence"`, per model: one
//! prefill and one decode worker, one request per prompt length, nothing
//! resident on the decoder (so the delta is padding, windows and state).
//!
//! Run: `tools/cargo_shared.sh run --profile sim --example handoff_bytes_delta`

use inference_lab::catalog;
use inference_lab::config::{
    ClusterSpec, DisaggTopology, HandoffBytes, ModelSpec, ParallelConfig, RouterConfig,
    SchedulerConfig,
};
use inference_lab::request::Request;
use inference_lab::scheduler::SchedulingPolicy;
use inference_lab::simulation::{Engine, Topology};

fn scheduler(block_size: u32, model: &ModelSpec, hb: HandoffBytes) -> SchedulerConfig {
    SchedulerConfig {
        max_num_batched_tokens: 1 << 17,
        max_num_seqs: 8,
        max_waiting: 0,
        enable_chunked_prefill: false,
        mix_prefill_with_decode: true,
        overlap_schedule: false,
        prefill_delayer_max_passes: 0,
        idle_pass_s: 0.0,
        long_prefill_decode_interval: 0,
        long_prefill_min_tokens: 262_144,
        long_prefill_token_threshold: 0,
        max_num_partial_prefills: 1,
        block_size,
        gpu_memory_utilization: 0.9,
        kv_cache_capacity: model.kv_storage_bytes(200_000) * 2,
        max_model_len: None,
        policy: SchedulingPolicy::FCFS,
        enable_preemption_free: false,
        enable_cascade_attention: false,
        balance_set: None,
        admission: Default::default(),
        pipeline: Default::default(),
        async_scheduling: None,
        async_stop: None,
        enable_prefix_caching: true,
        handoff_bytes: hb,
    }
}

fn cluster(tp: u32, hw: &str) -> ClusterSpec {
    let mut c: ClusterSpec = toml::from_str(&format!("hardware = \"{hw}\"")).unwrap();
    c.parallel = ParallelConfig {
        tp,
        ..ParallelConfig::default()
    };
    c.num_workers = 1;
    c
}

fn handoff_bytes(model: &ModelSpec, hw: &str, tp: u32, block: u32, prompt: u32, hb: HandoffBytes) -> u64 {
    let topo = DisaggTopology {
        prefill: cluster(tp, hw),
        decode: cluster(tp, hw),
        kv_link_bw: Some(5e10),
    };
    let mut e = Engine::new(
        Topology::from_disagg(&topo, model.clone(), scheduler(block, model, hb))
            .unwrap()
            .with_router(&RouterConfig::RoundRobin {}),
    );
    e.submit(Request::new("a".into(), 0, 0.0, prompt, 2));
    while !e.is_idle() {
        e.step().unwrap();
    }
    e.handoff_stats().bytes
}

fn main() {
    println!("model,block,prompt,legacy_bytes,sequence_bytes,delta_bytes,delta_pct");
    for (name, hw, tp, block) in [("llama-3-70b", "h100", 8, 16), ("deepseek-v4-flash", "b200", 8, 64)] {
        let model = catalog::model(name).expect("catalog model");
        for prompt in [1000u32, 8000, 32000, 128000] {
            let l = handoff_bytes(&model, hw, tp, block, prompt, HandoffBytes::Legacy);
            let s = handoff_bytes(&model, hw, tp, block, prompt, HandoffBytes::Sequence);
            let d = s as i64 - l as i64;
            println!(
                "{name},{block},{prompt},{l},{s},{d},{:.2}",
                100.0 * d as f64 / l as f64
            );
        }
    }
}
